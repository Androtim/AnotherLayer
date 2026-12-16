//! Stage 9 (`M8`) Multi-Resolution (`1080p / 1440p / 4K`) `RT OFF / RT ON`
//! Performance, Frame-Pacing & VRAM Headroom Matrix (`--m8-perf-matrix`).
//!
//! Drives the 4-pass Vulkan 1.4 scene (`Shadow + Dynamic TLAS -> G-Buffer -> Hybrid RT / PCF +
//! Volumetric Light-Shaft Fog -> YCoCg TAA + ACES HDR`) across all 6 matrix cells using
//! [`DeviceCapabilityProfile`] + [`AdaptivePipelinePlan`], measuring `AVG FPS`, `1% Low`,
//! `0.1% Low`, `Jitter %`, GPU frame time (`ms`), and live `VK_EXT_memory_budget` VRAM headroom,
//! alongside [`benchmark_frame_arena_zero_alloc`] (`5,000` frames x `500` draws).

use crate::allocator::GpuResourceAllocator;
use crate::device_tuner::{AdaptivePipelinePlan, DeviceCapabilityProfile};
use crate::frame_arena::{benchmark_frame_arena_zero_alloc, FrameArenaBenchReport};
use crate::m7_full_stack::{M7FullStackConfig, M7FullStackGpuSession};
use crate::vulkan::VulkanDevice;
use crate::GraphicsDevice;
use al_bench::compute_frame_stats;
use al_core::{AlError, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;

const MIB_F64: f64 = 1024.0 * 1024.0;

/// Number of warmup frames discarded before recording per-cell timing samples.
pub const M8_MATRIX_WARMUP_FRAMES: usize = 20;
/// Number of steady-state frames measured per matrix cell (`20 + 100 = 120` total frames).
pub const M8_MATRIX_MEASURED_FRAMES: usize = 100;

/// Canonical 6-cell `(label, width, height, rt_enabled)` matrix for Stage 9 (`M8`).
pub const M8_PERF_MATRIX_CELLS: [(&str, u32, u32, bool); 6] = [
    ("1080p", 1920, 1080, false),
    ("1080p", 1920, 1080, true),
    ("1440p", 2560, 1440, false),
    ("1440p", 2560, 1440, true),
    ("4K", 3840, 2160, false),
    ("4K", 3840, 2160, true),
];

/// Performance, frame-pacing, pixel-integrity, and VRAM headroom metrics for one matrix cell.
#[derive(Debug, Clone)]
pub struct M8PerfCellReport {
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub rt_enabled: bool,
    pub warmup_frames: usize,
    pub measured_frames: usize,
    pub avg_fps: f64,
    pub p1_low_fps: f64,
    pub p01_low_fps: f64,
    pub jitter_pct: f64,
    pub gpu_mean_ms: f64,
    pub gpu_p50_ms: f64,
    pub gpu_p95_ms: f64,
    pub gpu_p99_ms: f64,
    pub vram_used_mib: f64,
    pub vram_budget_mib: f64,
    pub vram_headroom_mib: f64,
    pub shadowed_pixels: u32,
    pub rt_reflection_hits: u32,
    pub offscreen_arch_rt_hits: u32,
    pub non_zero_pixels: usize,
    pub luma_mean: f64,
    pub nan_inf_pixels: usize,
    pub fb_fnv1a_64_hex: String,
    pub fb_sha256_hex: String,
}

/// Complete Stage 9 (`M8`) Multi-Vendor Capability + 6-Cell Performance Matrix + `FrameArena` Report.
#[derive(Debug, Clone)]
pub struct M8PerfMatrixReport {
    pub profile: DeviceCapabilityProfile,
    pub plan: AdaptivePipelinePlan,
    pub frame_arena: FrameArenaBenchReport,
    pub cells: Vec<M8PerfCellReport>,
    pub capture_4k_rton_rgba8: Vec<u8>,
}

/// Executes the repeatable 6-cell `1080p / 1440p / 4K x RT OFF / RT ON` live Vulkan 1.4
/// benchmark matrix and returns full frame-pacing, GPU time, VRAM headroom, and `4K RT ON`
/// framebuffer capture data.
pub fn execute_m8_perf_matrix(
    vk_dev: &mut VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M8PerfMatrixReport, AlError> {
    let profile = DeviceCapabilityProfile::probe_live(vk_dev)?;
    let plan = AdaptivePipelinePlan::derive(&profile);
    if let Some(rec) = recorder {
        plan.record_telemetry(&profile, rec);
    }

    let frame_arena = benchmark_frame_arena_zero_alloc(5_000, 500)?;
    if frame_arena.reallocations_during_steady_state != 0 {
        return Err(AlError::new(
            al_core::ErrorKind::BackendFailure,
            "rhi::m8_perf_matrix",
            format!(
                "FrameArena leaked {} steady-state reallocations",
                frame_arena.reallocations_during_steady_state
            ),
        ));
    }

    let total_frames = M8_MATRIX_WARMUP_FRAMES + M8_MATRIX_MEASURED_FRAMES;
    let mut cells = Vec::with_capacity(M8_PERF_MATRIX_CELLS.len());
    let mut capture_4k_rton_rgba8 = Vec::new();

    for &(label, width, height, rt_enabled) in &M8_PERF_MATRIX_CELLS {
        let cfg = M7FullStackConfig {
            width,
            height,
            rt_enabled,
            enable_shader_pool: false,
            enable_drs_modulation: false,
            total_frames,
            readback_final_frame: true,
        };
        let mut session = M7FullStackGpuSession::new_with_config(vk_dev, allocator, cfg, recorder)?;
        for frame_idx in 0..total_frames {
            let elapsed_ms = (frame_idx as f64) * 16.666_668;
            let _ = session.render_frame(frame_idx, elapsed_ms, recorder)?;
        }
        let gpu_rep = session.finish(recorder)?;
        let budget = vk_dev.query_memory_budget()?;

        let measured_ms: Vec<f64> = gpu_rep
            .frame_gpu_times_us
            .iter()
            .skip(M8_MATRIX_WARMUP_FRAMES)
            .map(|&us| ((us as f64) / 1000.0).max(0.001))
            .collect();
        let stats = compute_frame_stats(&measured_ms)?;
        let jitter_pct = if stats.mean_frame_ms > 0.0 {
            (stats.std_dev_ms / stats.mean_frame_ms) * 100.0
        } else {
            0.0
        };

        if width == 3840 && height == 2160 && rt_enabled {
            capture_4k_rton_rgba8 = gpu_rep.final_fb_rgba8.clone();
        }

        let vram_used_mib = (budget.used_bytes as f64) / MIB_F64;
        let vram_budget_mib = (budget.budget_bytes as f64) / MIB_F64;
        let vram_headroom_mib =
            (budget.budget_bytes.saturating_sub(budget.used_bytes) as f64) / MIB_F64;

        let cell = M8PerfCellReport {
            label: format!("{label} {}", if rt_enabled { "RT ON" } else { "RT OFF" }),
            width,
            height,
            rt_enabled,
            warmup_frames: M8_MATRIX_WARMUP_FRAMES,
            measured_frames: measured_ms.len(),
            avg_fps: stats.mean_fps,
            p1_low_fps: stats.one_percent_low_fps,
            p01_low_fps: stats.point_one_percent_low_fps,
            jitter_pct,
            gpu_mean_ms: stats.mean_frame_ms,
            gpu_p50_ms: stats.p50_frame_ms,
            gpu_p95_ms: stats.p95_frame_ms,
            gpu_p99_ms: stats.p99_frame_ms,
            vram_used_mib,
            vram_budget_mib,
            vram_headroom_mib,
            shadowed_pixels: gpu_rep.shadowed_pixels_last_frame,
            rt_reflection_hits: gpu_rep.rt_reflection_hits_last_frame,
            offscreen_arch_rt_hits: gpu_rep.offscreen_arch_rt_hits_last_frame,
            non_zero_pixels: gpu_rep.non_zero_pixels,
            luma_mean: gpu_rep.luma_mean,
            nan_inf_pixels: gpu_rep.nan_inf_pixels,
            fb_fnv1a_64_hex: gpu_rep.fb_fnv1a_64_hex,
            fb_sha256_hex: gpu_rep.fb_sha256_hex,
        };

        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert("cell".to_owned(), TelemetryValue::Str(cell.label.clone()));
            fields.insert("width".to_owned(), TelemetryValue::U64(u64::from(width)));
            fields.insert("height".to_owned(), TelemetryValue::U64(u64::from(height)));
            fields.insert("rt_enabled".to_owned(), TelemetryValue::Bool(rt_enabled));
            fields.insert("avg_fps".to_owned(), TelemetryValue::F64(cell.avg_fps));
            fields.insert(
                "p1_low_fps".to_owned(),
                TelemetryValue::F64(cell.p1_low_fps),
            );
            fields.insert(
                "jitter_pct".to_owned(),
                TelemetryValue::F64(cell.jitter_pct),
            );
            fields.insert(
                "gpu_mean_ms".to_owned(),
                TelemetryValue::F64(cell.gpu_mean_ms),
            );
            fields.insert(
                "vram_headroom_mib".to_owned(),
                TelemetryValue::F64(cell.vram_headroom_mib),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "rhi.m8_perf_matrix_cell",
                None,
                format!(
                    "M8 Matrix [{} {}x{}]: AVG {:.2} FPS | 1% {:.2} | 0.1% {:.2} | Jitter {:.2}% | GPU {:.3} ms | Headroom {:.1} MiB",
                    cell.label,
                    width,
                    height,
                    cell.avg_fps,
                    cell.p1_low_fps,
                    cell.p01_low_fps,
                    cell.jitter_pct,
                    cell.gpu_mean_ms,
                    cell.vram_headroom_mib,
                ),
                fields,
            );
        }

        cells.push(cell);
    }

    Ok(M8PerfMatrixReport {
        profile,
        plan,
        frame_arena,
        cells,
        capture_4k_rton_rgba8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perf_matrix_defines_six_resolution_rt_cells() {
        assert_eq!(M8_PERF_MATRIX_CELLS.len(), 6);
        assert_eq!(M8_PERF_MATRIX_CELLS[0], ("1080p", 1920, 1080, false));
        assert_eq!(M8_PERF_MATRIX_CELLS[1], ("1080p", 1920, 1080, true));
        assert_eq!(M8_PERF_MATRIX_CELLS[2], ("1440p", 2560, 1440, false));
        assert_eq!(M8_PERF_MATRIX_CELLS[3], ("1440p", 2560, 1440, true));
        assert_eq!(M8_PERF_MATRIX_CELLS[4], ("4K", 3840, 2160, false));
        assert_eq!(M8_PERF_MATRIX_CELLS[5], ("4K", 3840, 2160, true));
    }

    #[test]
    fn computes_consistent_frame_stats_and_jitter() {
        let samples_ms = vec![
            1.20, 1.22, 1.19, 1.25, 1.21, 1.18, 1.24, 1.20, 1.23, 1.21, 1.19, 1.22, 1.20, 1.24,
            1.21, 1.18, 1.25, 1.20, 1.22, 1.21,
        ];
        let stats = compute_frame_stats(&samples_ms).expect("stats ok");
        let jitter_pct = (stats.std_dev_ms / stats.mean_frame_ms) * 100.0;
        assert!(stats.mean_fps > 750.0);
        assert!(stats.one_percent_low_fps <= stats.mean_fps);
        assert!(stats.point_one_percent_low_fps <= stats.one_percent_low_fps);
        assert!(jitter_pct < 3.0);
    }
}
