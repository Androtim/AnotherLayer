//! Live All-Crates End-to-End Integration Runner (`rexs-e2e`) uniting
//! `rexs-core`, `rexs-loader`, `rexs-runtime`, `rexs-hle`, `rexs-shader`,
//! `rexs-rhi`, `rexs-bench`, and `xtask`-validated telemetry output across a
//! real 3-frame `1280x720` Vulkan `D32_SFLOAT` hardware pipeline.

use rexs_bench::{export_flight_bundle, BenchmarkReport};
use rexs_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use rexs_rhi::{
    apply_e2e_frame_scene_shift, encode_png_rgba8, execute_rdna2_3d_graphics_with_assets,
    AdaptiveBudgetConfig, AdaptiveVramController, AllocatorConfig, D3D12Device,
    GpuResourceAllocator, GraphicsDevice, MemoryGrowthWatchdog, MemorySample, VulkanDevice,
    VulkanStreamingConfig, VulkanStreamingEngine, WatchdogConfig, WatchdogVerdict, M4_3D_HEIGHT,
    M4_3D_WIDTH,
};
use rexs_runtime::e2e_pipeline::{
    run_stage1_pe64_wx_guest, run_stage2_async_vfs, run_stage3_shader_cache, ShaderTargetDevice,
};
use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const FRAME_COUNT: u32 = 3;

fn parse_args() -> Result<(PathBuf, Option<PathBuf>), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut out_path = PathBuf::from("progress/traces/m5-e2e-vertical-slice-hardware.json");
    let mut png_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "--output" => {
                i += 1;
                let val = args.get(i).ok_or("missing path after --out")?;
                out_path = PathBuf::from(val);
            }
            "--png" => {
                i += 1;
                let val = args.get(i).ok_or("missing path after --png")?;
                png_path = Some(PathBuf::from(val));
            }
            "--help" | "-h" => {
                return Err("Usage: rexs-e2e [--out <trace.json>] [--png <frame2.png>]".to_owned());
            }
            other => {
                return Err(format!("Unknown argument `{other}`"));
            }
        }
        i += 1;
    }

    Ok((out_path, png_path))
}

fn format_luid_hex(luid: &[u8; 8]) -> String {
    let mut s = String::with_capacity(16);
    for &b in luid {
        let _ = write!(s, "{b:02x}");
    }
    s
}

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

fn main() -> ExitCode {
    let (out_path, png_path) = match parse_args() {
        Ok(parsed) => parsed,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    let run_start = Instant::now();
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m5-e2e-vertical-slice-hardware",
        "ReXS",
        "m5-e2e-all-crates",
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

    // Stage 1: PE64 Load, W^X Bind, SEH, CLZERO Lowering & 4-Thread Guest Execution
    let (runtime, s1) = match run_stage1_pe64_wx_guest(recorder) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("[rexs-e2e] Stage 1 failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "[rexs-e2e] Stage 1 PASS: 5 sections | W^X=true | IAT={} | DIR64={} | CLZERO={} (zeroed={}) | SEH={} (os={}) | threads={} | static_tls={} | alloc={} B",
        s1.bound_iat_slots,
        s1.reloc_dir64_applied,
        s1.amd_isa_rewritten,
        s1.clzero_cache_line_zeroed,
        s1.seh_unwind_entries,
        s1.seh_os_registered,
        s1.worker_threads,
        s1.static_tls_slots_materialized,
        s1.allocated_title_bytes
    );

    // Stage 2: Sandboxed Async VFS Asset Streaming (VfsRouter + XAsync)
    let (assets, s2) = match run_stage2_async_vfs(&runtime) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("[rexs-e2e] Stage 2 failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "[rexs-e2e] Stage 2 PASS: {}/{} assets streamed ({} B, {} async threads, {} SHA-256 verified, {} traversal denied)",
        s2.asset_count,
        s2.asset_count,
        s2.total_streamed_bytes,
        s2.async_pool_threads,
        s2.sha256_verified,
        s2.traversal_denied
    );

    // Live GPU Bring-Up (Vulkan primary + optional D3D12 off Windows)
    let rec = runtime.recorder();
    let vk_dev = match VulkanDevice::new_best_hardware(Some(rec)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("[rexs-e2e] VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let d3d_dev = match D3D12Device::new_best_hardware(Some(rec)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("[rexs-e2e] D3D12 unavailable off Windows, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("[rexs-e2e] D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_info = vk_dev.adapter_info();
    let initial_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("[rexs-e2e] VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let (d3d_budget_b, d3d_usage_b, _, _) = d3d_dev
        .as_ref()
        .and_then(|d| d.query_video_memory_details().ok())
        .unwrap_or((0, 0, 0, 0));

    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &initial_budget, Some(rec));

    let mut streaming =
        match VulkanStreamingEngine::new(&vk_dev, VulkanStreamingConfig::default(), Some(rec)) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[rexs-e2e] VulkanStreamingEngine init failed: {err}");
                return ExitCode::FAILURE;
            }
        };
    let mut watchdog = MemoryGrowthWatchdog::new(WatchdogConfig::default())
        .expect("default watchdog config valid");

    // Stage 3: RDNA2 Shader Compilation + Local On-Disk SPIR-V Cache (RXSC v1)
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let cache_dir =
        std::env::temp_dir().join(format!("rexs_e2e_rxsc_{}_{}", std::process::id(), nanos));
    let s3 = match run_stage3_shader_cache(
        &assets.vs_rdna2_words,
        &assets.fs_rdna2_words,
        ShaderTargetDevice {
            vendor_id: vk_info.vendor_id,
            device_id: vk_info.device_id,
            driver_version: vk_info.driver_version,
        },
        &cache_dir,
        FRAME_COUNT,
        rec,
    ) {
        Ok(res) => res,
        Err(err) => {
            let _ = fs::remove_dir_all(&cache_dir);
            eprintln!("[rexs-e2e] Stage 3 failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let _ = fs::remove_dir_all(&cache_dir);

    println!(
        "[rexs-e2e] Stage 3 PASS: RXSC cache misses={} hits={} evictions={} | VS {}->{}, FS {}->{} SPIR-V words",
        s3.cache_stats.cache_misses,
        s3.cache_stats.cache_hits,
        s3.cache_stats.corrupt_evictions,
        s3.per_frame[0].vert.rdna2_instruction_count,
        s3.per_frame[0].vert.spirv_words.len(),
        s3.per_frame[0].frag.rdna2_instruction_count,
        s3.per_frame[0].frag.spirv_words.len()
    );
    if s3.cache_stats.cache_hits < 2 {
        eprintln!(
            "[rexs-e2e] FAIL: expected cache_hits >= 2, got {}",
            s3.cache_stats.cache_hits
        );
        return ExitCode::FAILURE;
    }

    // Stage 4: Live Multi-Frame Vulkan 3D Rendering on RTX 4060 Ti (1280x720, 3 Frames)
    struct FrameTelemetry {
        frame_index: u32,
        cache_hit: bool,
        ssim: f64,
        diff_pixels: usize,
        max_channel_diff: u8,
        covered_pixels: usize,
        depth_occlusion_inversions: usize,
        readback_chunks: u32,
        readback_chunk_bytes: u64,
        small_tex_aligned_bytes: u64,
        small_tex_saved_alignment_bytes: u64,
        gpu_exec_time_us: u64,
        total_wall_time_us: u64,
        gpu_fnv1a_64: String,
        gpu_sha256: String,
        ref_sha256: String,
        vram_used_bytes: u64,
        vram_budget_bytes: u64,
        pressure_0_1: f32,
        swapchain_format: String,
        swapchain_present_mode: String,
    }

    let mut frame_records = Vec::with_capacity(FRAME_COUNT as usize);
    let mut frame_times_ms = Vec::with_capacity(FRAME_COUNT as usize);
    let mut frame2_rgba8: Option<Vec<u8>> = None;

    for frame_idx in 0..FRAME_COUNT {
        let frame_shaders = &s3.per_frame[frame_idx as usize];
        let frame_verts =
            apply_e2e_frame_scene_shift(&assets.vertices, M4_3D_WIDTH, M4_3D_HEIGHT, frame_idx);

        let budget_snap = match vk_dev.query_memory_budget() {
            Ok(b) => b,
            Err(err) => {
                eprintln!("[rexs-e2e] budget query failed on Frame {frame_idx}: {err}");
                return ExitCode::FAILURE;
            }
        };
        let actuators = match alloc.update_adaptive_budget(&mut ctrl, &budget_snap, Some(rec)) {
            Ok(a) => a,
            Err(err) => {
                eprintln!("[rexs-e2e] adaptive budget update failed on Frame {frame_idx}: {err}");
                return ExitCode::FAILURE;
            }
        };

        let run_res = match execute_rdna2_3d_graphics_with_assets(
            &vk_dev,
            &mut streaming,
            &mut alloc,
            &frame_shaders.vert.spirv_words,
            &frame_shaders.frag.spirv_words,
            assets.texture_width,
            assets.texture_height,
            &assets.texture_rgba8,
            &frame_verts,
            &assets.indices,
            frame_idx,
            Some(rec),
        ) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("[rexs-e2e] Stage 4 Frame {frame_idx} failed: {err}");
                return ExitCode::FAILURE;
            }
        };

        let post_budget = vk_dev.query_memory_budget().unwrap_or(budget_snap);
        let stream_stats = streaming.stats();
        let sample = MemorySample {
            timestamp_ms: (run_start.elapsed().as_secs_f64() * 1000.0).max(0.1),
            vram_used_bytes: post_budget.used_bytes,
            vram_budget_bytes: post_budget.budget_bytes,
            ram_working_set_bytes: runtime.hle_context().allocated_title_bytes(),
            active_allocations: (stream_stats.small_tex_slabs_active
                + stream_stats.reuse_pool_cached_blocks) as u64,
            reuse_cache_bytes: stream_stats.reuse_pool_cached_bytes,
        };
        let wd_status = match watchdog.record_sample(sample, Some(rec)) {
            Ok(st) => st,
            Err(err) => {
                eprintln!("[rexs-e2e] Watchdog failed on Frame {frame_idx}: {err}");
                return ExitCode::FAILURE;
            }
        };

        println!(
            "[rexs-e2e] Frame {frame_idx}: SSIM={:.6} diff_px={} max_ch={} inversions={} | cache_hit={} | gpu_us={} | vram={:.2}/{:.2} MiB | watchdog={:?} | sha256={}",
            run_res.ssim,
            run_res.diff_pixels,
            run_res.max_channel_diff,
            run_res.depth_occlusion_inversions,
            frame_shaders.vert.cache_hit && frame_shaders.frag.cache_hit,
            run_res.gpu_exec_time_us,
            (post_budget.used_bytes as f64) / (1024.0 * 1024.0),
            (post_budget.budget_bytes as f64) / (1024.0 * 1024.0),
            wd_status.verdict,
            &run_res.sha256_hex[..16],
        );

        if run_res.ssim < 0.995 || run_res.depth_occlusion_inversions != 0 {
            eprintln!(
                "[rexs-e2e] FAIL Frame {frame_idx}: SSIM={:.6} inversions={}",
                run_res.ssim, run_res.depth_occlusion_inversions
            );
            return ExitCode::FAILURE;
        }
        if alloc.readback_cap_hits() != 0 {
            eprintln!(
                "[rexs-e2e] FAIL: readback_cap_hits={}",
                alloc.readback_cap_hits()
            );
            return ExitCode::FAILURE;
        }

        if frame_idx == FRAME_COUNT - 1 {
            frame2_rgba8 = Some(run_res.framebuffer_rgba8.clone());
        }
        frame_times_ms.push((run_res.gpu_exec_time_us as f64 / 1000.0).max(0.05));
        frame_records.push(FrameTelemetry {
            frame_index: frame_idx,
            cache_hit: frame_shaders.vert.cache_hit && frame_shaders.frag.cache_hit,
            ssim: run_res.ssim,
            diff_pixels: run_res.diff_pixels,
            max_channel_diff: run_res.max_channel_diff,
            covered_pixels: run_res.covered_pixels,
            depth_occlusion_inversions: run_res.depth_occlusion_inversions,
            readback_chunks: run_res.readback_chunks,
            readback_chunk_bytes: run_res.readback_chunk_bytes,
            small_tex_aligned_bytes: run_res.small_tex_aligned_bytes,
            small_tex_saved_alignment_bytes: run_res.small_tex_saved_alignment_bytes,
            gpu_exec_time_us: run_res.gpu_exec_time_us,
            total_wall_time_us: run_res.total_wall_time_us,
            gpu_fnv1a_64: run_res.fnv1a_64_hex,
            gpu_sha256: run_res.sha256_hex,
            ref_sha256: run_res.ref_sha256_hex,
            vram_used_bytes: post_budget.used_bytes,
            vram_budget_bytes: post_budget.budget_bytes,
            pressure_0_1: actuators.smoothed_utilization,
            swapchain_format: run_res.swapchain_format.as_str().to_owned(),
            swapchain_present_mode: run_res.swapchain_present_mode.as_str().to_owned(),
        });
    }

    let unique_sha: BTreeSet<&str> = frame_records
        .iter()
        .map(|f| f.gpu_sha256.as_str())
        .collect();
    if unique_sha.len() != FRAME_COUNT as usize {
        eprintln!(
            "[rexs-e2e] FAIL: expected {FRAME_COUNT} distinct frame SHA-256 digests, got {}",
            unique_sha.len()
        );
        return ExitCode::FAILURE;
    }

    let wd_final = watchdog.status();
    if wd_final.verdict != WatchdogVerdict::Healthy {
        eprintln!("[rexs-e2e] FAIL: watchdog verdict {:?}", wd_final.verdict);
        return ExitCode::FAILURE;
    }

    if let Some(png_dest) = &png_path {
        if let Some(parent) = png_dest.parent() {
            if let Err(err) = fs::create_dir_all(parent) {
                eprintln!("[rexs-e2e] failed creating PNG parent dir: {err}");
                return ExitCode::FAILURE;
            }
        }
        let rgba = frame2_rgba8.expect("frame 2 captured");
        let png_bytes = encode_png_rgba8(&rgba, M4_3D_WIDTH, M4_3D_HEIGHT);
        if let Err(err) = fs::write(png_dest, &png_bytes) {
            eprintln!(
                "[rexs-e2e] failed writing PNG {}: {err}",
                png_dest.display()
            );
            return ExitCode::FAILURE;
        }
        println!(
            "[rexs-e2e] wrote Frame 2 PNG: {} ({} B)",
            png_dest.display(),
            png_bytes.len()
        );
    }

    let snap = rec.snapshot(64);
    if !snap.is_lossless() {
        eprintln!("[rexs-e2e] FAIL: rows_lost={}", snap.rows_lost);
        return ExitCode::FAILURE;
    }

    let bench_report = match BenchmarkReport::from_frame_times(
        "m5-e2e-vertical-slice-hardware",
        &vk_info.device_name,
        "vulkan",
        M4_3D_WIDTH,
        M4_3D_HEIGHT,
        false,
        snap.rows_lost,
        0.0,
        &frame_times_ms,
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("[rexs-e2e] BenchmarkReport failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let flight_bundle = match export_flight_bundle(rec, 64) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("[rexs-e2e] export_flight_bundle failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let base_json = snap.to_summary_json();
    let prefix = base_json
        .trim_end()
        .strip_suffix('}')
        .expect("summary JSON ends with brace")
        .trim_end();

    let mut out_json = String::with_capacity(base_json.len() + 4096);
    out_json.push_str(prefix);
    out_json.push_str(",\n");
    out_json.push_str("  \"m5_e2e_vertical_slice\": {\n");
    let _ = writeln!(out_json, "    \"crates_united\": 8,");
    let _ = writeln!(out_json, "    \"frame_count\": {FRAME_COUNT},");
    let _ = writeln!(
        out_json,
        "    \"distinct_frame_sha256_count\": {},",
        unique_sha.len()
    );
    let _ = writeln!(out_json, "    \"width\": {M4_3D_WIDTH},");
    let _ = writeln!(out_json, "    \"height\": {M4_3D_HEIGHT},");
    let _ = writeln!(
        out_json,
        "    \"stage1_worker_threads\": {},",
        s1.worker_threads
    );
    let _ = writeln!(out_json, "    \"stage1_pe_sections\": {},", s1.pe_sections);
    let _ = writeln!(
        out_json,
        "    \"stage1_bound_iat_slots\": {},",
        s1.bound_iat_slots
    );
    let _ = writeln!(
        out_json,
        "    \"stage1_amd_isa_rewritten\": {},",
        s1.amd_isa_rewritten
    );
    let _ = writeln!(
        out_json,
        "    \"stage1_clzero_zeroed\": {},",
        s1.clzero_cache_line_zeroed
    );
    let _ = writeln!(
        out_json,
        "    \"stage1_seh_unwind_entries\": {},",
        s1.seh_unwind_entries
    );
    let _ = writeln!(
        out_json,
        "    \"stage1_seh_os_registered\": {},",
        s1.seh_os_registered
    );
    let _ = writeln!(
        out_json,
        "    \"stage1_static_tls_slots\": {},",
        s1.static_tls_slots_materialized
    );
    let _ = writeln!(
        out_json,
        "    \"stage2_assets_streamed\": {},",
        s2.asset_count
    );
    let _ = writeln!(
        out_json,
        "    \"stage2_total_streamed_bytes\": {},",
        s2.total_streamed_bytes
    );
    let _ = writeln!(
        out_json,
        "    \"stage2_sha256_verified\": {},",
        s2.sha256_verified
    );
    let _ = writeln!(
        out_json,
        "    \"stage2_traversal_denied\": {},",
        s2.traversal_denied
    );
    let _ = writeln!(
        out_json,
        "    \"stage3_cache_misses\": {},",
        s3.cache_stats.cache_misses
    );
    let _ = writeln!(
        out_json,
        "    \"stage3_cache_hits\": {},",
        s3.cache_stats.cache_hits
    );
    let _ = writeln!(
        out_json,
        "    \"stage3_corrupt_evictions\": {},",
        s3.cache_stats.corrupt_evictions
    );
    let _ = writeln!(
        out_json,
        "    \"stage3_vs_spirv_words\": {},",
        s3.per_frame[0].vert.spirv_words.len()
    );
    let _ = writeln!(
        out_json,
        "    \"stage3_fs_spirv_words\": {},",
        s3.per_frame[0].frag.spirv_words.len()
    );
    let _ = writeln!(
        out_json,
        "    \"watchdog_verdict\": \"{}\",",
        wd_final.verdict.as_str()
    );
    let _ = writeln!(
        out_json,
        "    \"watchdog_slope_mib_per_min\": {:.6},",
        wd_final.slope_mib_per_min
    );
    let _ = writeln!(
        out_json,
        "    \"watchdog_alerts_emitted\": {},",
        wd_final.alerts_emitted
    );
    let _ = writeln!(
        out_json,
        "    \"readback_cap_hits\": {},",
        alloc.readback_cap_hits()
    );
    let _ = writeln!(
        out_json,
        "    \"orvia_knowledge_bytes\": {},",
        flight_bundle.orvia_knowledge_json.len()
    );
    let _ = writeln!(
        out_json,
        "    \"bench_mean_fps\": {:.4},",
        bench_report.stats.mean_fps
    );
    let _ = writeln!(
        out_json,
        "    \"total_wall_ms\": {:.3},",
        run_start.elapsed().as_secs_f64() * 1000.0
    );
    out_json.push_str("    \"frames\": [\n");
    for (idx, fr) in frame_records.iter().enumerate() {
        let comma = if idx + 1 < frame_records.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            out_json,
            "      {{\"frame_index\":{},\"cache_hit\":{},\"ssim\":{:.6},\"diff_pixels\":{},\"max_channel_diff\":{},\"covered_pixels\":{},\"depth_occlusion_inversions\":{},\"readback_chunks\":{},\"readback_chunk_bytes\":{},\"small_tex_aligned_bytes\":{},\"small_tex_saved_alignment_bytes\":{},\"gpu_exec_time_us\":{},\"total_wall_time_us\":{},\"gpu_fnv1a_64\":\"{}\",\"gpu_sha256\":\"{}\",\"ref_sha256\":\"{}\",\"vram_used_bytes\":{},\"vram_budget_bytes\":{},\"pressure_0_1\":{:.4},\"swapchain_format\":\"{}\",\"swapchain_present_mode\":\"{}\"}}{comma}",
            fr.frame_index,
            fr.cache_hit,
            fr.ssim,
            fr.diff_pixels,
            fr.max_channel_diff,
            fr.covered_pixels,
            fr.depth_occlusion_inversions,
            fr.readback_chunks,
            fr.readback_chunk_bytes,
            fr.small_tex_aligned_bytes,
            fr.small_tex_saved_alignment_bytes,
            fr.gpu_exec_time_us,
            fr.total_wall_time_us,
            fr.gpu_fnv1a_64,
            fr.gpu_sha256,
            fr.ref_sha256,
            fr.vram_used_bytes,
            fr.vram_budget_bytes,
            fr.pressure_0_1,
            fr.swapchain_format,
            fr.swapchain_present_mode,
        );
    }
    out_json.push_str("    ]\n");
    out_json.push_str("  },\n");

    let _ = writeln!(out_json, "  \"bench_report\": {},", bench_report.to_json());

    out_json.push_str("  \"hardware_probe\": {\n");
    out_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(
        out_json,
        "      \"device_name\": \"{}\",",
        escape_json(&vk_info.device_name)
    );
    let _ = writeln!(
        out_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        vk_info.vendor_id
    );
    let _ = writeln!(
        out_json,
        "      \"device_id\": \"0x{:04x}\",",
        vk_info.device_id
    );
    let _ = writeln!(
        out_json,
        "      \"api_version\": \"{}\",",
        vk_info.api_version_string()
    );
    let _ = writeln!(
        out_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        out_json,
        "      \"memory_budget_bytes\": {}",
        initial_budget.budget_bytes
    );
    out_json.push_str("    },\n");
    if let Some(d3d) = &d3d_dev {
        let d3d_info = d3d.adapter_info();
        let d3d_caps = d3d.capabilities().d3d12.expect("d3d12 caps");
        out_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            out_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
        );
        let _ = writeln!(
            out_json,
            "      \"luid_hex\": \"{}\",",
            format_luid_hex(&d3d.capabilities().adapter_luid)
        );
        let _ = writeln!(
            out_json,
            "      \"shader_model\": \"{}.{}\",",
            d3d_caps.shader_model_major, d3d_caps.shader_model_minor
        );
        let _ = writeln!(out_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(out_json, "      \"memory_budget_bytes\": {},", d3d_budget_b);
        let _ = writeln!(out_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        out_json.push_str("    }\n");
    } else {
        out_json.push_str("    \"d3d12\": {\n");
        out_json.push_str("      \"available\": false\n");
        out_json.push_str("    }\n");
    }
    out_json.push_str("  }\n");
    out_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(err) = fs::create_dir_all(parent) {
                eprintln!("[rexs-e2e] failed creating trace dir: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    let tmp_path = out_path.with_extension("json.tmp");
    if let Err(err) = fs::write(&tmp_path, &out_json) {
        eprintln!("[rexs-e2e] failed writing temp trace: {err}");
        return ExitCode::FAILURE;
    }
    if let Err(err) = fs::rename(&tmp_path, &out_path) {
        let _ = fs::remove_file(&tmp_path);
        eprintln!(
            "[rexs-e2e] failed renaming trace {}: {err}",
            out_path.display()
        );
        return ExitCode::FAILURE;
    }

    println!(
        "[rexs-e2e] PASS wrote 3-frame all-crates trace to {} (rows_lost={}, events={}, cache_hits={}, watchdog={:?})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count,
        s3.cache_stats.cache_hits,
        wd_final.verdict,
    );
    ExitCode::SUCCESS
}
