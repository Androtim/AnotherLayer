//! Stage 7 (`M6`) Closed-Loop Dynamic Resolution Scaler (`DynamicResolutionController`).
//!
//! Adjusts active rendering viewport, scissor, and UV sampling bounds smoothly across
//! `[0.50 ..= 1.00]` inside a single pre-allocated full-resolution `RGBA16F` backing
//! render target (`1280x720` default) based on live GPU frame-time headroom, with zero
//! swapchain or image reallocations and hysteresis + cooldown to prevent oscillation.

use al_core::AlError;

/// Minimum allowed DRS linear scale factor (`50%` per axis = `640x360` on `1280x720`).
pub const DRS_MIN_SCALE: f32 = 0.50;
/// Maximum allowed DRS linear scale factor (`100%` per axis = `1280x720`).
pub const DRS_MAX_SCALE: f32 = 1.00;
/// Default backing target width (`1280` pixels).
pub const DRS_DEFAULT_WIDTH: u32 = 1280;
/// Default backing target height (`720` pixels).
pub const DRS_DEFAULT_HEIGHT: u32 = 720;

/// Scale-independent configuration for [`DynamicResolutionController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrsConfig {
    /// Full-resolution backing target width in pixels (allocated once).
    pub backing_width: u32,
    /// Full-resolution backing target height in pixels (allocated once).
    pub backing_height: u32,
    /// Minimum linear scale factor (`>= 0.25`).
    pub min_scale: f32,
    /// Maximum linear scale factor (`<= 1.00`).
    pub max_scale: f32,
    /// Target frame-time budget in milliseconds (e.g. `16.666_668` for `60 Hz`).
    pub target_frame_time_ms: f32,
    /// Exponential moving average smoothing factor in `(0.0, 1.0]`.
    pub ema_alpha: f32,
    /// Utilization ratio (`smoothed_ms / target_ms`) above which scale-down engages.
    pub downscale_utilization_threshold: f32,
    /// Utilization ratio (`smoothed_ms / target_ms`) below which scale-up may engage after dwell.
    pub upscale_utilization_threshold: f32,
    /// Consecutive frames below `upscale_utilization_threshold` required before scaling up.
    pub upscale_dwell_frames: u32,
    /// Minimum frames held between consecutive scale updates.
    pub cooldown_frames: u32,
    /// Maximum linear scale decrease per adjustment step.
    pub max_step_down: f32,
    /// Maximum linear scale increase per adjustment step.
    pub max_step_up: f32,
}

impl Default for DrsConfig {
    fn default() -> Self {
        Self {
            backing_width: DRS_DEFAULT_WIDTH,
            backing_height: DRS_DEFAULT_HEIGHT,
            min_scale: DRS_MIN_SCALE,
            max_scale: DRS_MAX_SCALE,
            target_frame_time_ms: 16.666_668,
            ema_alpha: 0.35,
            downscale_utilization_threshold: 0.90,
            upscale_utilization_threshold: 0.72,
            upscale_dwell_frames: 3,
            cooldown_frames: 0,
            max_step_down: 0.05,
            max_step_up: 0.05,
        }
    }
}

impl DrsConfig {
    /// Validates backing dimensions, scale range, and hysteresis ordering.
    pub fn validate(&self) -> Result<(), AlError> {
        if self.backing_width < 16 || self.backing_height < 16 {
            return Err(AlError::invalid_input(
                "rhi::drs",
                "backing dimensions must be at least 16x16",
            ));
        }
        if !(0.25..=1.0).contains(&self.min_scale)
            || !(0.25..=1.0).contains(&self.max_scale)
            || self.min_scale > self.max_scale
        {
            return Err(AlError::invalid_input(
                "rhi::drs",
                "min_scale and max_scale must be ordered inside [0.25, 1.0]",
            ));
        }
        if !self.target_frame_time_ms.is_finite() || self.target_frame_time_ms <= 0.0 {
            return Err(AlError::invalid_input(
                "rhi::drs",
                "target_frame_time_ms must be finite and positive",
            ));
        }
        if !(0.0 < self.ema_alpha && self.ema_alpha <= 1.0) {
            return Err(AlError::invalid_input(
                "rhi::drs",
                "ema_alpha must lie in (0.0, 1.0]",
            ));
        }
        if !self.upscale_utilization_threshold.is_finite()
            || !self.downscale_utilization_threshold.is_finite()
            || !(0.0 < self.upscale_utilization_threshold
                && self.upscale_utilization_threshold < self.downscale_utilization_threshold)
        {
            return Err(AlError::invalid_input(
                "rhi::drs",
                "upscale_utilization_threshold must be finite and strictly less than downscale_utilization_threshold",
            ));
        }
        if !self.max_step_down.is_finite()
            || !self.max_step_up.is_finite()
            || self.max_step_down <= 0.0
            || self.max_step_up <= 0.0
        {
            return Err(AlError::invalid_input(
                "rhi::drs",
                "max_step_down and max_step_up must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Direction of dynamic resolution scaling on a given frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrsDirection {
    Downscaling,
    Holding,
    Upscaling,
}

impl DrsDirection {
    /// Returns a compact lowercase label for telemetry records.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Downscaling => "downscaling",
            Self::Holding => "holding",
            Self::Upscaling => "upscaling",
        }
    }
}

/// Active sub-viewport, scissor, and UV clamp coordinates inside the fixed backing target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrsViewport {
    /// Linear resolution scale factor in `[min_scale ..= max_scale]`.
    pub scale: f32,
    /// Active render width in pixels (even-aligned).
    pub active_width: u32,
    /// Active render height in pixels (even-aligned).
    pub active_height: u32,
    /// Pre-allocated backing image width in pixels.
    pub backing_width: u32,
    /// Pre-allocated backing image height in pixels.
    pub backing_height: u32,
    /// Ratio `[active_width / backing_width, active_height / backing_height]`.
    pub uv_scale: [f32; 2],
    /// Minimum half-texel UV clamp `[0.5 / backing_width, 0.5 / backing_height]`.
    pub uv_min: [f32; 2],
    /// Maximum half-texel UV clamp inside the active sub-viewport.
    pub uv_max: [f32; 2],
    /// Normalized texel size `[1.0 / backing_width, 1.0 / backing_height]`.
    pub texel_size: [f32; 2],
}

impl DrsViewport {
    /// Computes active viewport dimensions and exact UV bounds from `scale` without reallocating.
    #[must_use]
    pub fn from_scale(backing_width: u32, backing_height: u32, scale: f32) -> Self {
        let safe_bw = backing_width.max(1);
        let safe_bh = backing_height.max(1);
        let clamped_scale = if scale.is_finite() {
            scale.clamp(0.25, 1.0)
        } else {
            1.0
        };
        let raw_w = ((safe_bw as f32) * clamped_scale).round() as u32;
        let raw_h = ((safe_bh as f32) * clamped_scale).round() as u32;
        // Align to 2-pixel boundaries while staying strictly inside the backing image.
        let min_w = 2u32.min(safe_bw);
        let min_h = 2u32.min(safe_bh);
        let active_width = (raw_w & !1).clamp(min_w, safe_bw);
        let active_height = (raw_h & !1).clamp(min_h, safe_bh);
        let bw = safe_bw as f32;
        let bh = safe_bh as f32;
        let aw = active_width as f32;
        let ah = active_height as f32;
        Self {
            scale: clamped_scale,
            active_width,
            active_height,
            backing_width: safe_bw,
            backing_height: safe_bh,
            uv_scale: [aw / bw, ah / bh],
            uv_min: [0.5 / bw, 0.5 / bh],
            uv_max: [(aw - 0.5).max(0.5) / bw, (ah - 0.5).max(0.5) / bh],
            texel_size: [1.0 / bw, 1.0 / bh],
        }
    }
}

/// Per-frame telemetry emitted by [`DynamicResolutionController::update`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrsStepReport {
    pub frame_index: u64,
    pub raw_frame_time_ms: f32,
    pub smoothed_frame_time_ms: f32,
    pub utilization_ratio: f32,
    pub headroom_ratio: f32,
    pub direction: DrsDirection,
    pub viewport: DrsViewport,
    pub image_reallocations: u64,
}

/// Closed-loop dynamic resolution controller driven smoothly by live frame-time headroom.
#[derive(Debug, Clone)]
pub struct DynamicResolutionController {
    config: DrsConfig,
    initialized: bool,
    frame_index: u64,
    smoothed_frame_time_ms: f32,
    scale: f32,
    upscale_dwell: u32,
    cooldown_remaining: u32,
    image_reallocations: u64,
}

impl DynamicResolutionController {
    /// Creates a new validated controller starting at `config.max_scale` (`100%`).
    pub fn new(config: DrsConfig) -> Result<Self, AlError> {
        config.validate()?;
        Ok(Self {
            scale: config.max_scale,
            config,
            initialized: false,
            frame_index: 0,
            smoothed_frame_time_ms: 0.0,
            upscale_dwell: 0,
            cooldown_remaining: 0,
            image_reallocations: 0,
        })
    }

    /// Returns the active sub-viewport and UV clamp bounds for the current scale.
    #[must_use]
    pub fn current_viewport(&self) -> DrsViewport {
        DrsViewport::from_scale(
            self.config.backing_width,
            self.config.backing_height,
            self.scale,
        )
    }

    /// Returns the total image/swapchain reallocations performed (`0` by construction).
    #[must_use]
    pub const fn image_reallocations(&self) -> u64 {
        self.image_reallocations
    }

    /// Returns the current linear resolution scale factor.
    #[must_use]
    pub const fn current_scale(&self) -> f32 {
        self.scale
    }

    /// Ingests the latest measured GPU frame time in milliseconds and returns updated DRS state.
    pub fn update(&mut self, frame_time_ms: f32) -> Result<DrsStepReport, AlError> {
        if !frame_time_ms.is_finite() || frame_time_ms < 0.0 {
            return Err(AlError::invalid_input(
                "rhi::drs",
                "frame_time_ms must be finite and non-negative",
            ));
        }

        if !self.initialized {
            self.smoothed_frame_time_ms = frame_time_ms;
            self.initialized = true;
        } else {
            let a = self.config.ema_alpha;
            self.smoothed_frame_time_ms =
                a * frame_time_ms + (1.0 - a) * self.smoothed_frame_time_ms;
        }

        let utilization = self.smoothed_frame_time_ms / self.config.target_frame_time_ms;
        let headroom = (1.0 - utilization).max(-1.0);
        let mut direction = DrsDirection::Holding;

        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            if utilization > self.config.upscale_utilization_threshold {
                self.upscale_dwell = 0;
            }
        } else if utilization >= self.config.downscale_utilization_threshold {
            self.upscale_dwell = 0;
            let excess = (utilization - self.config.downscale_utilization_threshold).max(0.02);
            let min_step = 0.01f32.min(self.config.max_step_down);
            let step = (excess * 0.22).clamp(min_step, self.config.max_step_down);
            let mut next_scale =
                (self.scale - step).clamp(self.config.min_scale, self.config.max_scale);
            if (next_scale - self.config.min_scale).abs() < 0.005 {
                next_scale = self.config.min_scale;
            }
            if (next_scale - self.scale).abs() > 1e-5 {
                self.scale = next_scale;
                self.cooldown_remaining = self.config.cooldown_frames;
                direction = DrsDirection::Downscaling;
            }
        } else if utilization <= self.config.upscale_utilization_threshold {
            self.upscale_dwell = self.upscale_dwell.saturating_add(1);
            if self.upscale_dwell >= self.config.upscale_dwell_frames {
                let surplus = (self.config.upscale_utilization_threshold - utilization).max(0.02);
                let min_step = 0.01f32.min(self.config.max_step_up);
                let step = (surplus * 0.22).clamp(min_step, self.config.max_step_up);
                let mut next_scale =
                    (self.scale + step).clamp(self.config.min_scale, self.config.max_scale);
                if (self.config.max_scale - next_scale).abs() < 0.005 {
                    next_scale = self.config.max_scale;
                }
                if (next_scale - self.scale).abs() > 1e-5 {
                    self.scale = next_scale;
                    self.cooldown_remaining = self.config.cooldown_frames;
                    direction = DrsDirection::Upscaling;
                }
            }
        } else {
            // Inside deadband [upscale_utilization_threshold .. downscale_utilization_threshold]:
            // hold current resolution cleanly with zero chatter.
            self.upscale_dwell = 0;
        }

        let report = DrsStepReport {
            frame_index: self.frame_index,
            raw_frame_time_ms: frame_time_ms,
            smoothed_frame_time_ms: self.smoothed_frame_time_ms,
            utilization_ratio: utilization,
            headroom_ratio: headroom,
            direction,
            viewport: self.current_viewport(),
            image_reallocations: self.image_reallocations,
        };
        self.frame_index = self.frame_index.saturating_add(1);
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drs_rejects_invalid_configurations_and_negative_frame_times() {
        let bad_scale = DrsConfig {
            min_scale: 0.90,
            max_scale: 0.70,
            ..DrsConfig::default()
        };
        assert!(DynamicResolutionController::new(bad_scale).is_err());

        let bad_hyst = DrsConfig {
            upscale_utilization_threshold: 0.92,
            downscale_utilization_threshold: 0.85,
            ..DrsConfig::default()
        };
        assert!(DynamicResolutionController::new(bad_hyst).is_err());

        let mut ctrl = DynamicResolutionController::new(DrsConfig::default()).unwrap();
        assert!(ctrl.update(-1.0).is_err());
        assert!(ctrl.update(f32::NAN).is_err());
    }

    #[test]
    fn drs_scales_down_smoothly_and_recovers_back_to_full_resolution() {
        let mut ctrl = DynamicResolutionController::new(DrsConfig::default()).unwrap();
        assert_eq!(ctrl.current_viewport().active_width, 1280);
        assert_eq!(ctrl.current_viewport().active_height, 720);

        // Nominal 11.0 ms keeps 100% scale.
        for _ in 0..5 {
            let r = ctrl.update(11.0).unwrap();
            assert_eq!(r.viewport.active_width, 1280);
            assert_eq!(r.viewport.active_height, 720);
            assert_eq!(r.image_reallocations, 0);
        }

        // Sustained 21.5 ms load drives scale smoothly down to 0.50 (640x360), visiting intermediate steps.
        let mut visited_intermediate = false;
        let mut min_scale_seen = 1.0f32;
        for _ in 0..24 {
            let r = ctrl.update(21.5).unwrap();
            if r.viewport.scale > 0.55 && r.viewport.scale < 0.95 {
                visited_intermediate = true;
            }
            min_scale_seen = min_scale_seen.min(r.viewport.scale);
            assert_eq!(r.image_reallocations, 0);
        }
        assert!(visited_intermediate, "expected smooth intermediate steps");
        assert!((min_scale_seen - 0.50).abs() < 1e-4);
        assert_eq!(ctrl.current_viewport().active_width, 640);
        assert_eq!(ctrl.current_viewport().active_height, 360);

        // Once frame time drops to 7.5 ms, controller dwells then smoothly scales back up to 1280x720.
        let mut recovered_intermediate = false;
        for _ in 0..24 {
            let r = ctrl.update(7.5).unwrap();
            if r.viewport.scale > 0.55 && r.viewport.scale < 0.95 {
                recovered_intermediate = true;
            }
            assert_eq!(r.image_reallocations, 0);
        }
        assert!(recovered_intermediate, "expected smooth recovery steps");
        assert!((ctrl.current_scale() - 1.00).abs() < 1e-4);
        assert_eq!(ctrl.current_viewport().active_width, 1280);
        assert_eq!(ctrl.current_viewport().active_height, 720);
        assert_eq!(ctrl.image_reallocations(), 0);
    }

    #[test]
    fn drs_hysteresis_deadband_and_cooldown_prevent_oscillation() {
        let cfg = DrsConfig {
            cooldown_frames: 2,
            upscale_dwell_frames: 4,
            ..DrsConfig::default()
        };
        let mut ctrl = DynamicResolutionController::new(cfg).unwrap();

        // Push scale down slightly with high load.
        for _ in 0..10 {
            ctrl.update(20.0).unwrap();
        }
        let held_scale = ctrl.current_scale();
        assert!(held_scale < 0.95 && held_scale > 0.50);

        // Settle into deadband (~81% of 16.667ms = 13.5ms): scale must remain completely flat.
        for _ in 0..6 {
            ctrl.update(13.5).unwrap();
        }
        let steady_scale = ctrl.current_scale();
        for _ in 0..12 {
            let r = ctrl.update(13.5).unwrap();
            assert_eq!(r.direction, DrsDirection::Holding);
            assert!((r.viewport.scale - steady_scale).abs() < 1e-6);
        }
    }

    #[test]
    fn drs_viewport_uv_bounds_match_canonical_ratios() {
        let v100 = DrsViewport::from_scale(1280, 720, 1.00);
        assert_eq!((v100.active_width, v100.active_height), (1280, 720));
        assert!((v100.uv_scale[0] - 1.0).abs() < 1e-6);
        assert!((v100.uv_scale[1] - 1.0).abs() < 1e-6);

        let v75 = DrsViewport::from_scale(1280, 720, 0.75);
        assert_eq!((v75.active_width, v75.active_height), (960, 540));
        assert!((v75.uv_scale[0] - 0.75).abs() < 1e-6);
        assert!((v75.uv_scale[1] - 0.75).abs() < 1e-6);
        assert!(v75.uv_max[0] < 0.75);

        let v50 = DrsViewport::from_scale(1280, 720, 0.50);
        assert_eq!((v50.active_width, v50.active_height), (640, 360));
        assert!((v50.uv_scale[0] - 0.50).abs() < 1e-6);
        assert!((v50.uv_scale[1] - 0.50).abs() < 1e-6);
        assert!(v50.uv_max[0] < 0.50);
    }
}
