//! Stage 8 (`M7` Capstone) Full-Stack Integrated Torture Binary (`al-m7-full-stack`).
//!
//! Invoked directly or via `al-gpu-probe --m7-full-stack`: runs 120 synchronized frames
//! uniting Vulkan 1.4 multi-pass graphics (`Shadow + G-Buffer + VK_KHR_ray_query RT +
//! Volumetric Fog + TAA + ACES + DRS`), 48 kHz 4-voice 3D `SpatialAudioEngine` (`96,000`
//! audio frames), `FramePacer`, `AsyncShaderCompilerPool`, `MemoryGrowthWatchdog`,
//! and offline Winsock2 + VEH + TLS/FLS checks.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_rhi::{
    encode_png_rgba8, AllocatorConfig, D3D12Device, GpuResourceAllocator, GraphicsDevice,
    VulkanDevice, WatchdogVerdict, M7_FS_FRAME_COUNT,
};
use al_runtime::{run_m7_full_stack_torture, M7_FS_TOTAL_AUDIO_FRAMES};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn format_luid_hex(luid: &[u8; 8]) -> String {
    let mut s = String::with_capacity(16);
    for b in luid {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn default_out_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("progress/traces/m7-full-stack-hardware.json"))
        .unwrap_or_else(|| PathBuf::from("progress/traces/m7-full-stack-hardware.json"))
}

fn main() -> ExitCode {
    let mut out_path = default_out_path();
    let mut capture_dir: Option<PathBuf> = None;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--m7-full-stack" => {
                i += 1;
            }
            "--out" | "--output" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Missing path after --out");
                    return ExitCode::FAILURE;
                }
                out_path = PathBuf::from(&args[i]);
                i += 1;
            }
            "--capture-dir" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Missing directory after --capture-dir");
                    return ExitCode::FAILURE;
                }
                capture_dir = Some(PathBuf::from(&args[i]));
                i += 1;
            }
            "--help" | "-h" => {
                println!("Usage: al-m7-full-stack [--out <trace.json>] [--capture-dir <dir>]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument `{other}`");
                return ExitCode::FAILURE;
            }
        }
    }

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m7-full-stack-hardware",
        "AnotherLayer",
        "m7-full-stack",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::LiveHardware,
    ));

    let mut vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let report = match run_m7_full_stack_torture(&mut vk_dev, &mut alloc, &recorder) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M7 Full-Stack Torture execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m7-full-stack] `{}` {}x{} x{} frames | DRS [{:.2}..{:.2}]->final={:.2} (0 realloc={}) | RT refl={} offscreen_arch={} shadow_px={} vol_px={} | luma={:.3} std={:.3} nz_px={} | Audio 48kHz {}v frames={}/{} underrun={} clip={} nan={} peak={:.3} rms={:.3} | Pacing {:.2} FPS (1%={:.2}, 0.1%={:.2}, jitter={:.2}%) | ShaderPool {}/{} stalls={} | Watchdog={} ({:+.4} MiB/min) | HLE ws_lo={} ws_ext_blk={} veh_guard={} tls={} fls_dtor={} | gpu p50={}us p99={}us wall={}us",
        vk_dev.adapter_info().device_name,
        report.gpu.width,
        report.gpu.height,
        report.gpu.frames_rendered,
        report.gpu.drs_min_scale,
        report.gpu.drs_max_scale,
        report.gpu.drs_final_scale,
        report.gpu.drs_image_reallocations,
        report.gpu.rt_reflection_hits_last_frame,
        report.gpu.offscreen_arch_rt_hits_last_frame,
        report.gpu.shadowed_pixels_last_frame,
        report.gpu.volumetric_shaft_pixels_last_frame,
        report.gpu.luma_mean,
        report.gpu.luma_stddev,
        report.gpu.non_zero_pixels,
        report.audio_voices,
        report.audio_frames_mixed,
        report.audio_frames_drained,
        report.audio_underruns,
        report.audio_clipped_samples,
        report.audio_nan_inf_samples,
        report.audio_peak_abs,
        report.audio_rms,
        report.pacing.avg_fps,
        report.pacing.p1_low_fps,
        report.pacing.p01_low_fps,
        report.pacing.jitter_pct,
        report.gpu.shader_pool_shaders_compiled,
        report.gpu.shader_pool_cache_hits,
        report.gpu.shader_pool_draw_stalls,
        report.gpu.watchdog_verdict.as_str(),
        report.gpu.watchdog_steady_ols_mib_per_min,
        report.winsock_loopback_ok,
        report.winsock_external_blocked,
        report.veh_guard_faults_recovered,
        report.tls_roundtrip_ok,
        report.fls_destructors_invoked,
        report.gpu.gpu_frame_p50_us,
        report.gpu.gpu_frame_p99_us,
        report.total_wall_time_us,
    );

    if report.gpu.frames_rendered != M7_FS_FRAME_COUNT
        || report.gpu.drs_image_reallocations != 0
        || report.gpu.drs_min_scale > 0.80
        || (report.gpu.drs_final_scale - 1.0).abs() > 0.01
        || report.gpu.rt_reflection_hits_last_frame < 50_000
        || report.gpu.offscreen_arch_rt_hits_last_frame < 1_000
        || report.gpu.shadowed_pixels_last_frame < 20_000
        || report.gpu.volumetric_shaft_pixels_last_frame < 50_000
        || report.gpu.shader_pool_draw_stalls != 0
        || report.gpu.watchdog_verdict != WatchdogVerdict::Healthy
        || report.gpu.watchdog_steady_ols_mib_per_min.abs() > 0.01
        || report.gpu.non_zero_pixels < 800_000
        || report.gpu.luma_stddev < 0.05
        || report.gpu.nan_inf_pixels != 0
        || report.audio_frames_mixed != M7_FS_TOTAL_AUDIO_FRAMES as u64
        || report.audio_frames_drained != M7_FS_TOTAL_AUDIO_FRAMES as u64
        || report.audio_underruns != 0
        || report.audio_overruns != 0
        || report.audio_clipped_samples != 0
        || report.audio_nan_inf_samples != 0
        || report.pacing.frame_count != M7_FS_FRAME_COUNT
        || report.pacing.jitter_pct >= 5.0
        || !report.winsock_loopback_ok
        || !report.winsock_external_blocked
        || report.veh_guard_faults_recovered == 0
        || !report.veh_raise_ok
        || !report.tls_roundtrip_ok
        || report.fls_destructors_invoked == 0
    {
        eprintln!("FAIL: M7 Full-Stack Torture verification gate failed");
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(
            &report.gpu.final_fb_rgba8,
            report.gpu.width,
            report.gpu.height,
        );
        let png_path = dir.join("m7_full_stack_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M7 Full-Stack PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let snap = recorder.snapshot(64);
    assert!(
        snap.is_lossless(),
        "FlightRecorder must have rows_lost == 0"
    );

    let base_json = snap.to_summary_json();
    let without_brace = base_json
        .trim_end()
        .strip_suffix('}')
        .expect("TelemetrySnapshot ends with brace")
        .trim_end();

    let vk_info = vk_dev.adapter_info();
    let vk_budget_bytes = vk_dev
        .query_memory_budget()
        .map(|b| b.budget_bytes)
        .unwrap_or(0);

    let mut full_json = String::with_capacity(base_json.len() + 6144);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m7_full_stack\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", report.gpu.width);
    let _ = writeln!(full_json, "    \"height\": {},", report.gpu.height);
    let _ = writeln!(
        full_json,
        "    \"frames_rendered\": {},",
        report.gpu.frames_rendered
    );
    let _ = writeln!(full_json, "    \"blas_count\": {},", report.gpu.blas_count);
    let _ = writeln!(
        full_json,
        "    \"tlas_instance_count\": {},",
        report.gpu.tlas_instance_count
    );
    let _ = writeln!(
        full_json,
        "    \"shadow_map_size\": {},",
        report.gpu.shadow_map_size
    );
    let _ = writeln!(
        full_json,
        "    \"drs_min_scale\": {:.4},",
        report.gpu.drs_min_scale
    );
    let _ = writeln!(
        full_json,
        "    \"drs_max_scale\": {:.4},",
        report.gpu.drs_max_scale
    );
    let _ = writeln!(
        full_json,
        "    \"drs_final_scale\": {:.4},",
        report.gpu.drs_final_scale
    );
    let _ = writeln!(
        full_json,
        "    \"drs_image_reallocations\": {},",
        report.gpu.drs_image_reallocations
    );
    let _ = writeln!(
        full_json,
        "    \"shadowed_pixels_last_frame\": {},",
        report.gpu.shadowed_pixels_last_frame
    );
    let _ = writeln!(
        full_json,
        "    \"rt_reflection_hits_last_frame\": {},",
        report.gpu.rt_reflection_hits_last_frame
    );
    let _ = writeln!(
        full_json,
        "    \"offscreen_arch_rt_hits_last_frame\": {},",
        report.gpu.offscreen_arch_rt_hits_last_frame
    );
    let _ = writeln!(
        full_json,
        "    \"volumetric_shaft_pixels_last_frame\": {},",
        report.gpu.volumetric_shaft_pixels_last_frame
    );
    let _ = writeln!(
        full_json,
        "    \"shader_pool_shaders_compiled\": {},",
        report.gpu.shader_pool_shaders_compiled
    );
    let _ = writeln!(
        full_json,
        "    \"shader_pool_cache_hits\": {},",
        report.gpu.shader_pool_cache_hits
    );
    let _ = writeln!(
        full_json,
        "    \"shader_pool_draw_stalls\": {},",
        report.gpu.shader_pool_draw_stalls
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_verdict\": \"{}\",",
        report.gpu.watchdog_verdict.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_steady_ols_mib_per_min\": {:.6},",
        report.gpu.watchdog_steady_ols_mib_per_min
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_samples\": {},",
        report.gpu.watchdog_samples
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_frame_p50_us\": {},",
        report.gpu.gpu_frame_p50_us
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_frame_p95_us\": {},",
        report.gpu.gpu_frame_p95_us
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_frame_p99_us\": {},",
        report.gpu.gpu_frame_p99_us
    );
    let _ = writeln!(
        full_json,
        "    \"pacing_target_fps\": {},",
        report.pacing.target_fps
    );
    let _ = writeln!(
        full_json,
        "    \"pacing_avg_fps\": {:.3},",
        report.pacing.avg_fps
    );
    let _ = writeln!(
        full_json,
        "    \"pacing_p1_low_fps\": {:.3},",
        report.pacing.p1_low_fps
    );
    let _ = writeln!(
        full_json,
        "    \"pacing_p01_low_fps\": {:.3},",
        report.pacing.p01_low_fps
    );
    let _ = writeln!(
        full_json,
        "    \"pacing_jitter_pct\": {:.4},",
        report.pacing.jitter_pct
    );
    let _ = writeln!(
        full_json,
        "    \"audio_sample_rate_hz\": {},",
        report.audio_sample_rate_hz
    );
    let _ = writeln!(full_json, "    \"audio_voices\": {},", report.audio_voices);
    let _ = writeln!(
        full_json,
        "    \"audio_frames_mixed\": {},",
        report.audio_frames_mixed
    );
    let _ = writeln!(
        full_json,
        "    \"audio_frames_drained\": {},",
        report.audio_frames_drained
    );
    let _ = writeln!(
        full_json,
        "    \"audio_underruns\": {},",
        report.audio_underruns
    );
    let _ = writeln!(
        full_json,
        "    \"audio_overruns\": {},",
        report.audio_overruns
    );
    let _ = writeln!(
        full_json,
        "    \"audio_clipped_samples\": {},",
        report.audio_clipped_samples
    );
    let _ = writeln!(
        full_json,
        "    \"audio_nan_inf_samples\": {},",
        report.audio_nan_inf_samples
    );
    let _ = writeln!(
        full_json,
        "    \"audio_peak_abs\": {:.6},",
        report.audio_peak_abs
    );
    let _ = writeln!(full_json, "    \"audio_rms\": {:.6},", report.audio_rms);
    let _ = writeln!(
        full_json,
        "    \"winsock_loopback_ok\": {},",
        report.winsock_loopback_ok
    );
    let _ = writeln!(
        full_json,
        "    \"winsock_external_blocked\": {},",
        report.winsock_external_blocked
    );
    let _ = writeln!(
        full_json,
        "    \"winsock_external_error\": {},",
        report.winsock_external_error
    );
    let _ = writeln!(
        full_json,
        "    \"veh_guard_faults_recovered\": {},",
        report.veh_guard_faults_recovered
    );
    let _ = writeln!(full_json, "    \"veh_raise_ok\": {},", report.veh_raise_ok);
    let _ = writeln!(
        full_json,
        "    \"tls_roundtrip_ok\": {},",
        report.tls_roundtrip_ok
    );
    let _ = writeln!(
        full_json,
        "    \"fls_destructors_invoked\": {},",
        report.fls_destructors_invoked
    );
    let _ = writeln!(
        full_json,
        "    \"non_zero_pixels\": {},",
        report.gpu.non_zero_pixels
    );
    let _ = writeln!(full_json, "    \"luma_mean\": {:.6},", report.gpu.luma_mean);
    let _ = writeln!(
        full_json,
        "    \"luma_stddev\": {:.6},",
        report.gpu.luma_stddev
    );
    let _ = writeln!(
        full_json,
        "    \"nan_inf_pixels\": {},",
        report.gpu.nan_inf_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        report.gpu.depth_occlusion_inversions
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"{}\",",
        report.gpu.fb_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"fb_sha256\": \"{}\",",
        report.gpu.fb_sha256_hex
    );
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {}",
        report.total_wall_time_us
    );
    full_json.push_str("  },\n");
    full_json.push_str("  \"hardware_probe\": {\n");
    full_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&vk_info.device_name)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        vk_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        vk_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"api_version\": \"{}\",",
        vk_info.api_version_string()
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {vk_budget_bytes}"
    );
    full_json.push_str("    },\n");
    if let Some(d3d) = d3d_dev.as_ref() {
        let d3d_info = d3d.adapter_info();
        let d3d_caps = d3d.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
        );
        let _ = writeln!(
            full_json,
            "      \"luid_hex\": \"{}\",",
            format_luid_hex(&d3d.capabilities().adapter_luid)
        );
        let _ = writeln!(
            full_json,
            "      \"shader_model\": \"{}.{}\",",
            d3d_caps.shader_model_major, d3d_caps.shader_model_minor
        );
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": null\n");
    }
    full_json.push_str("  }\n");
    full_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }
    println!(
        "[trace] wrote M7 Full-Stack telemetry trace: {}",
        out_path.display()
    );

    ExitCode::SUCCESS
}
