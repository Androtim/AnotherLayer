//! AMD FidelityFX SDK (`amd_fidelityfx_loader_xbox.dll`) runtime shim.
//!
//! Implements `ffxCreateContext`, `ffxDestroyContext`, `ffxQuery`, and `ffxDispatch`
//! lifecycle, capability queries, Halton jitter sequences, render-resolution scaling,
//! and dispatch telemetry spans grounded in the public AMD FidelityFX SDK specification.
// Spec: https://gpuopen.com/manuals/fidelityfx_sdk/

use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use std::collections::BTreeMap;
use std::time::Instant;

const FFX_DLL: &str = "amd_fidelityfx_loader_xbox.dll";
/// Maximum number of concurrent FidelityFX contexts tracked by [`FfxRuntime`].
pub const MAX_FFX_CONTEXTS: usize = 256;
/// Maximum render or output dimension accepted by FidelityFX contexts and queries.
pub const MAX_FFX_DIM: u32 = 32_768;
/// Upper bound on jitter phase counts returned by `GetJitterPhaseCount`.
pub const MAX_JITTER_PHASE_COUNT: i32 = 1024;

/// Opaque FidelityFX API context handle (`ffxContext`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FfxContextHandle(pub u64);

/// FidelityFX effect family configured during `ffxCreateContext`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfxEffectKind {
    Upscaler,
    FrameGeneration,
    Denoiser,
    Blur,
}

impl FfxEffectKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Upscaler => "upscaler",
            Self::FrameGeneration => "frame_generation",
            Self::Denoiser => "denoiser",
            Self::Blur => "blur",
        }
    }
}

/// Public FidelityFX Super Resolution quality modes (`FfxApiUpscaleQualityMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfxUpscaleQualityMode {
    NativeAA,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl FfxUpscaleQualityMode {
    #[must_use]
    pub const fn ratio(self) -> f32 {
        match self {
            Self::NativeAA => 1.0,
            Self::Quality => 1.5,
            Self::Balanced => 1.7,
            Self::Performance => 2.0,
            Self::UltraPerformance => 3.0,
        }
    }
}

/// Context creation descriptor (`ffxCreateContextDescUpscale`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FfxCreateContextDesc {
    pub effect: FfxEffectKind,
    pub max_render_width: u32,
    pub max_render_height: u32,
    pub max_upscale_width: u32,
    pub max_upscale_height: u32,
    pub hdr_input: bool,
    pub inverted_depth: bool,
}

/// Typed query request for `ffxQuery`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfxQueryRequest {
    GetProviderVersion,
    GetUpscaleRatioFromQualityMode(FfxUpscaleQualityMode),
    GetRenderResolutionFromQualityMode {
        display_width: u32,
        display_height: u32,
        quality_mode: FfxUpscaleQualityMode,
    },
    GetJitterPhaseCount {
        render_width: u32,
        display_width: u32,
    },
    GetJitterOffset {
        index: i32,
        phase_count: i32,
    },
}

/// Typed response returned by `ffxQuery`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FfxQueryResult {
    ProviderVersion {
        version_id: u64,
        major: u16,
        minor: u16,
        patch: u16,
    },
    UpscaleRatio(f32),
    RenderResolution {
        render_width: u32,
        render_height: u32,
    },
    JitterPhaseCount(i32),
    JitterOffset {
        x: f32,
        y: f32,
    },
}

/// Dispatch parameters for `ffxDispatch`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FfxDispatchDesc {
    pub render_width: u32,
    pub render_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub jitter_x: f32,
    pub jitter_y: f32,
    pub frame_time_delta_ms: f32,
    pub sharpness: f32,
    pub reset: bool,
}

#[derive(Debug, Clone)]
struct FfxContextState {
    desc: FfxCreateContextDesc,
    dispatch_count: u64,
    last_render_size: (u32, u32),
    last_output_size: (u32, u32),
}

/// Stateful FidelityFX SDK runtime managing active contexts, queries, and dispatch spans.
#[derive(Debug)]
pub struct FfxRuntime {
    next_id: u64,
    contexts: BTreeMap<FfxContextHandle, FfxContextState>,
}

impl Default for FfxRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl FfxRuntime {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            contexts: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn active_context_count(&self) -> usize {
        self.contexts.len()
    }

    /// Creates a FidelityFX context (`ffxCreateContext`).
    pub fn create_context(
        &mut self,
        desc: FfxCreateContextDesc,
        recorder: &FlightRecorder,
    ) -> Result<FfxContextHandle, AlError> {
        let start = Instant::now();
        if desc.max_render_width == 0
            || desc.max_render_height == 0
            || desc.max_upscale_width == 0
            || desc.max_upscale_height == 0
            || desc.max_render_width > MAX_FFX_DIM
            || desc.max_render_height > MAX_FFX_DIM
            || desc.max_upscale_width > MAX_FFX_DIM
            || desc.max_upscale_height > MAX_FFX_DIM
        {
            return Err(AlError::invalid_input(
                "hle::fidelityfx",
                "FidelityFX max render/upscale dimensions must be in 1..=MAX_FFX_DIM",
            ));
        }
        if self.contexts.len() >= MAX_FFX_CONTEXTS {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::fidelityfx",
                "active FidelityFX context limit reached",
            ));
        }

        let handle = FfxContextHandle(self.next_id);
        self.next_id = self.next_id.checked_add(1).ok_or_else(|| {
            AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::fidelityfx",
                "FfxContextHandle space exhausted",
            )
        })?;
        self.contexts.insert(
            handle,
            FfxContextState {
                desc,
                dispatch_count: 0,
                last_render_size: (desc.max_render_width, desc.max_render_height),
                last_output_size: (desc.max_upscale_width, desc.max_upscale_height),
            },
        );

        recorder.record_hle_call(FFX_DLL, "ffxCreateContext", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("context_handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert(
            "effect".to_owned(),
            TelemetryValue::Str(desc.effect.as_str().to_owned()),
        );
        fields.insert(
            "max_output".to_owned(),
            TelemetryValue::Str(format!(
                "{}x{}",
                desc.max_upscale_width, desc.max_upscale_height
            )),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.ffx_create_context",
            Some(start.elapsed().as_micros() as u64),
            format!(
                "ffxCreateContext({}) -> handle={} max={}x{}",
                desc.effect.as_str(),
                handle.0,
                desc.max_upscale_width,
                desc.max_upscale_height
            ),
            fields,
        );
        Ok(handle)
    }

    /// Queries FidelityFX provider capabilities, quality-mode scaling, or jitter phases (`ffxQuery`).
    pub fn query(
        &self,
        context: Option<FfxContextHandle>,
        request: FfxQueryRequest,
        recorder: &FlightRecorder,
    ) -> Result<FfxQueryResult, AlError> {
        if let Some(ctx) = context {
            if !self.contexts.contains_key(&ctx) {
                return Err(AlError::invalid_input(
                    "hle::fidelityfx",
                    format!("unknown FfxContextHandle {}", ctx.0),
                ));
            }
        }

        let result = match request {
            FfxQueryRequest::GetProviderVersion => FfxQueryResult::ProviderVersion {
                version_id: 0x0003_0001_0003,
                major: 3,
                minor: 1,
                patch: 3,
            },
            FfxQueryRequest::GetUpscaleRatioFromQualityMode(mode) => {
                FfxQueryResult::UpscaleRatio(mode.ratio())
            }
            FfxQueryRequest::GetRenderResolutionFromQualityMode {
                display_width,
                display_height,
                quality_mode,
            } => {
                if display_width == 0
                    || display_height == 0
                    || display_width > MAX_FFX_DIM
                    || display_height > MAX_FFX_DIM
                {
                    return Err(AlError::invalid_input(
                        "hle::fidelityfx",
                        "display resolution must be in 1..=MAX_FFX_DIM",
                    ));
                }
                let ratio = f64::from(quality_mode.ratio());
                let rw = (f64::from(display_width) / ratio)
                    .round()
                    .clamp(1.0, f64::from(MAX_FFX_DIM)) as u32;
                let rh = (f64::from(display_height) / ratio)
                    .round()
                    .clamp(1.0, f64::from(MAX_FFX_DIM)) as u32;
                FfxQueryResult::RenderResolution {
                    render_width: rw,
                    render_height: rh,
                }
            }
            FfxQueryRequest::GetJitterPhaseCount {
                render_width,
                display_width,
            } => {
                if render_width == 0
                    || display_width == 0
                    || render_width > MAX_FFX_DIM
                    || display_width > MAX_FFX_DIM
                {
                    return Err(AlError::invalid_input(
                        "hle::fidelityfx",
                        "render_width and display_width must be in 1..=MAX_FFX_DIM",
                    ));
                }
                // Public FSR formula: ceil(8 * (display_width / render_width)^2)
                let scale = f64::from(display_width) / f64::from(render_width);
                let count = (8.0f64 * scale * scale)
                    .ceil()
                    .clamp(8.0, f64::from(MAX_JITTER_PHASE_COUNT))
                    as i32;
                FfxQueryResult::JitterPhaseCount(count)
            }
            FfxQueryRequest::GetJitterOffset { index, phase_count } => {
                if phase_count <= 0 {
                    return Err(AlError::invalid_input(
                        "hle::fidelityfx",
                        "phase_count must be > 0",
                    ));
                }
                let idx = i64::from(index).rem_euclid(i64::from(phase_count)) + 1;
                let x = halton(idx, 2) - 0.5;
                let y = halton(idx, 3) - 0.5;
                FfxQueryResult::JitterOffset { x, y }
            }
        };

        recorder.record_hle_call(FFX_DLL, "ffxQuery", HleCallDisposition::Handled);
        Ok(result)
    }

    /// Executes a FidelityFX dispatch step (`ffxDispatch`) and emits a `FlightRecorder` span.
    pub fn dispatch(
        &mut self,
        context: FfxContextHandle,
        desc: &FfxDispatchDesc,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        let start = Instant::now();
        let state = self.contexts.get_mut(&context).ok_or_else(|| {
            AlError::invalid_input(
                "hle::fidelityfx",
                format!("unknown FfxContextHandle {}", context.0),
            )
        })?;

        if desc.render_width == 0
            || desc.render_height == 0
            || desc.output_width == 0
            || desc.output_height == 0
        {
            return Err(AlError::invalid_input(
                "hle::fidelityfx",
                "ffxDispatch dimensions must be > 0",
            ));
        }
        if desc.render_width > state.desc.max_render_width
            || desc.render_height > state.desc.max_render_height
            || desc.output_width > state.desc.max_upscale_width
            || desc.output_height > state.desc.max_upscale_height
        {
            return Err(AlError::new(
                ErrorKind::InvalidInput,
                "hle::fidelityfx",
                "ffxDispatch dimensions exceed context max render/upscale bounds",
            ));
        }

        if !desc.jitter_x.is_finite()
            || !desc.jitter_y.is_finite()
            || !desc.frame_time_delta_ms.is_finite()
            || desc.frame_time_delta_ms < 0.0
            || !desc.sharpness.is_finite()
            || !(0.0..=1.0).contains(&desc.sharpness)
        {
            return Err(AlError::invalid_input(
                "hle::fidelityfx",
                "ffxDispatch requires finite jitter/delta/sharpness, delta >= 0, sharpness in 0..=1",
            ));
        }

        state.dispatch_count = state.dispatch_count.saturating_add(1);
        state.last_render_size = (desc.render_width, desc.render_height);
        state.last_output_size = (desc.output_width, desc.output_height);
        let dispatch_num = state.dispatch_count;

        recorder.record_hle_call(FFX_DLL, "ffxDispatch", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("context_handle".to_owned(), TelemetryValue::U64(context.0));
        fields.insert(
            "dispatch_index".to_owned(),
            TelemetryValue::U64(dispatch_num),
        );
        fields.insert(
            "render_res".to_owned(),
            TelemetryValue::Str(format!("{}x{}", desc.render_width, desc.render_height)),
        );
        fields.insert(
            "output_res".to_owned(),
            TelemetryValue::Str(format!("{}x{}", desc.output_width, desc.output_height)),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.ffx_dispatch",
            Some(start.elapsed().as_micros().max(1) as u64),
            format!(
                "ffxDispatch(ctx={}, {}x{} -> {}x{}, reset={})",
                context.0,
                desc.render_width,
                desc.render_height,
                desc.output_width,
                desc.output_height,
                desc.reset
            ),
            fields,
        );
        Ok(dispatch_num)
    }

    /// Destroys a FidelityFX context (`ffxDestroyContext`).
    pub fn destroy_context(
        &mut self,
        context: FfxContextHandle,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        if self.contexts.remove(&context).is_none() {
            return Err(AlError::invalid_input(
                "hle::fidelityfx",
                format!("unknown FfxContextHandle {}", context.0),
            ));
        }
        recorder.record_hle_call(FFX_DLL, "ffxDestroyContext", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("context_handle".to_owned(), TelemetryValue::U64(context.0));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.ffx_destroy_context",
            None,
            format!("ffxDestroyContext(ctx={})", context.0),
            fields,
        );
        Ok(())
    }

    #[must_use]
    pub fn context_dispatch_count(&self, context: FfxContextHandle) -> Option<u64> {
        self.contexts.get(&context).map(|s| s.dispatch_count)
    }
}

fn halton(mut index: i64, base: i64) -> f32 {
    if base <= 1 || index <= 0 {
        return 0.0;
    }
    let mut f = 1.0f64;
    let mut result = 0.0f64;
    let inv_base = 1.0f64 / (base as f64);
    while index > 0 {
        f *= inv_base;
        result += f * ((index % base) as f64);
        index /= base;
    }
    result as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-fidelityfx",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn fidelityfx_context_query_and_dispatch_lifecycle() {
        let rec = test_recorder();
        let mut ffx = FfxRuntime::new();

        let ver = ffx
            .query(None, FfxQueryRequest::GetProviderVersion, &rec)
            .expect("version query");
        assert!(matches!(
            ver,
            FfxQueryResult::ProviderVersion { major: 3, .. }
        ));

        let res = ffx
            .query(
                None,
                FfxQueryRequest::GetRenderResolutionFromQualityMode {
                    display_width: 3840,
                    display_height: 2160,
                    quality_mode: FfxUpscaleQualityMode::Quality,
                },
                &rec,
            )
            .expect("render res query");
        assert_eq!(
            res,
            FfxQueryResult::RenderResolution {
                render_width: 2560,
                render_height: 1440
            }
        );

        let jitter_count = ffx
            .query(
                None,
                FfxQueryRequest::GetJitterPhaseCount {
                    render_width: 2560,
                    display_width: 3840,
                },
                &rec,
            )
            .expect("jitter phase count");
        assert_eq!(jitter_count, FfxQueryResult::JitterPhaseCount(18));

        let ctx = ffx
            .create_context(
                FfxCreateContextDesc {
                    effect: FfxEffectKind::Upscaler,
                    max_render_width: 2560,
                    max_render_height: 1440,
                    max_upscale_width: 3840,
                    max_upscale_height: 2160,
                    hdr_input: true,
                    inverted_depth: true,
                },
                &rec,
            )
            .expect("create context");

        let d1 = ffx
            .dispatch(
                ctx,
                &FfxDispatchDesc {
                    render_width: 2560,
                    render_height: 1440,
                    output_width: 3840,
                    output_height: 2160,
                    jitter_x: 0.0,
                    jitter_y: 0.0,
                    frame_time_delta_ms: 16.6,
                    sharpness: 0.5,
                    reset: true,
                },
                &rec,
            )
            .expect("dispatch 1");
        assert_eq!(d1, 1);
        assert_eq!(ffx.context_dispatch_count(ctx), Some(1));

        ffx.destroy_context(ctx, &rec).expect("destroy context");
        assert_eq!(ffx.active_context_count(), 0);
        assert_eq!(rec.snapshot(16).rows_lost, 0);
    }
}
