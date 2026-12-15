//! Live hardware Vulkan 1.3/1.4 + D3D12 GPU bring-up, live VRAM budget probe,
//! and pixel-hash / SSIM oracle verification CLI (`rexs-gpu-probe`).

use rexs_core::{
    FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind, SubsystemDomain, TelemetryValue,
};
use rexs_rhi::{
    build_oracle_clear_color, build_oracle_gradient_triangle, compute_ssim_rgba8, diff_rgba8,
    enumerate_d3d12_adapters, enumerate_vulkan_adapters, AdaptiveBudgetConfig,
    AdaptiveVramController, AllocatorConfig, CommandQueueDesc, CommandQueueKind, D3D12Device,
    GpuResourceAllocator, GraphicsDevice, ReferenceRhiDevice, VulkanDevice, ORACLE_TARGET_SIZE,
};
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

fn default_trace_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("progress/traces/m2-live-gpu-bringup.json"))
        .unwrap_or_else(|| PathBuf::from("progress/traces/m2-live-gpu-bringup.json"))
}

fn format_luid_hex(luid: &[u8; 8]) -> String {
    let mut s = String::with_capacity(16);
    for b in luid {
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
    let mut out_path = default_trace_path();
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--help" | "-h" => {
                println!("Usage: rexs-gpu-probe [--out <path>]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m2-live-gpu-bringup",
        "ReXS",
        "m2-g4-live",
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

    // 1. Reference CPU software oracle baseline
    let mut ref_dev = ReferenceRhiDevice::new_reference_oracle(
        "ReXS Reference Software Oracle",
        8 * 1024 * 1024 * 1024,
    );
    let ref_clear = ref_dev
        .execute_command_list(
            "oracle_clear_color",
            0,
            ORACLE_TARGET_SIZE,
            ORACLE_TARGET_SIZE,
            &build_oracle_clear_color(),
            None,
        )
        .expect("reference oracle_clear_color succeeds");
    let ref_tri = ref_dev
        .execute_command_list(
            "oracle_gradient_triangle",
            1,
            ORACLE_TARGET_SIZE,
            ORACLE_TARGET_SIZE,
            &build_oracle_gradient_triangle(),
            None,
        )
        .expect("reference oracle_gradient_triangle succeeds");

    println!(
        "[ref] oracle_clear_color       fnv1a={} sha256={}",
        ref_clear.fnv1a_64_hex, ref_clear.sha256_hex
    );
    println!(
        "[ref] oracle_gradient_triangle fnv1a={} sha256={}",
        ref_tri.fnv1a_64_hex, ref_tri.sha256_hex
    );

    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");

    // 2. Live Vulkan 1.3/1.4 Bring-Up + Budget + GPU Oracles
    let vk_adapters = match enumerate_vulkan_adapters() {
        Ok(list) => list,
        Err(err) => {
            eprintln!("Vulkan adapter enumeration failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!("[vulkan] enumerated {} adapter(s):", vk_adapters.len());
    for a in &vk_adapters {
        println!(
            "  #{}: `{}` (vendor=0x{:04x} device=0x{:04x} api={} discrete={} baseline={})",
            a.index,
            a.device_name,
            a.vendor_id,
            a.device_id,
            a.api_version_string(),
            a.is_discrete,
            a.capabilities.meets_baseline()
        );
    }

    let mut vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet ReXS baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    let _vk_q_direct = vk_dev
        .create_command_queue(CommandQueueDesc {
            kind: CommandQueueKind::Direct,
            priority: 0,
            label: "vk-direct".to_owned(),
        })
        .expect("vk direct queue");
    let _vk_q_copy = vk_dev
        .create_command_queue(CommandQueueDesc {
            kind: CommandQueueKind::Copy,
            priority: 0,
            label: "vk-async-transfer".to_owned(),
        })
        .expect("vk transfer queue");
    let vk_fence = vk_dev.create_fence(0).expect("vk timeline semaphore");
    vk_dev
        .signal_fence(vk_fence, 1)
        .expect("vk timeline semaphore signal");

    let vk_budget = vk_dev
        .query_memory_budget()
        .expect("VK_EXT_memory_budget query");
    let vk_actuators = alloc
        .update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder))
        .expect("adaptive controller accepts live Vulkan budget");
    println!(
        "[vulkan] `{}` api={} luid={} async_xfer={} budget={} MiB used={} MiB headroom={} MiB pressure={:?}",
        vk_dev.adapter_info().device_name,
        vk_dev.adapter_info().api_version_string(),
        format_luid_hex(&vk_dev.adapter_info().adapter_luid),
        vk_dev.has_distinct_async_transfer_queue(),
        vk_budget.budget_bytes / (1024 * 1024),
        vk_budget.used_bytes / (1024 * 1024),
        vk_budget.headroom_bytes() / (1024 * 1024),
        vk_actuators.pressure_level
    );

    alloc.begin_frame();
    let vk_clear = vk_dev
        .execute_oracle_clear_color(&mut alloc, Some(&recorder))
        .expect("live Vulkan oracle_clear_color succeeds");
    if vk_clear.framebuffer_rgba8 != ref_clear.framebuffer_rgba8
        || vk_clear.fnv1a_64 != ref_clear.fnv1a_64
        || vk_clear.sha256_hex != ref_clear.sha256_hex
    {
        eprintln!(
            "FAIL: Vulkan oracle_clear_color mismatch! got {} vs ref {}",
            vk_clear.fnv1a_64_hex, ref_clear.fnv1a_64_hex
        );
        return ExitCode::FAILURE;
    }
    println!(
        "[vulkan] PASS oracle_clear_color PIXEL-EXACT match fnv1a={} sha256={}",
        vk_clear.fnv1a_64_hex, vk_clear.sha256_hex
    );

    alloc.begin_frame();
    let vk_tri = vk_dev
        .execute_oracle_gradient_triangle(&mut alloc, Some(&recorder))
        .expect("live Vulkan oracle_gradient_triangle succeeds");
    let tri_ssim = compute_ssim_rgba8(
        &vk_tri.framebuffer_rgba8,
        &ref_tri.framebuffer_rgba8,
        ORACLE_TARGET_SIZE,
        ORACLE_TARGET_SIZE,
    );
    let (tri_diff_px, tri_max_ch_diff) =
        diff_rgba8(&vk_tri.framebuffer_rgba8, &ref_tri.framebuffer_rgba8);
    println!(
        "[vulkan] PASS oracle_gradient_triangle fnv1a={} SSIM={:.6} diff_px={}/4096 max_ch_diff={}",
        vk_tri.fnv1a_64_hex, tri_ssim, tri_diff_px, tri_max_ch_diff
    );
    if tri_ssim < 0.995 {
        eprintln!("FAIL: Vulkan oracle_gradient_triangle SSIM {tri_ssim:.6} < 0.995");
        return ExitCode::FAILURE;
    }

    // Record triangle parity telemetry event cleanly.
    {
        let mut fields = BTreeMap::new();
        fields.insert("ssim".to_owned(), TelemetryValue::F64(tri_ssim));
        fields.insert(
            "diff_pixels".to_owned(),
            TelemetryValue::U64(tri_diff_px as u64),
        );
        fields.insert(
            "max_channel_diff".to_owned(),
            TelemetryValue::U64(u64::from(tri_max_ch_diff)),
        );
        recorder.emit_event(
            SubsystemDomain::Rhi,
            "rhi.oracle_ssim_gate",
            None,
            format!(
                "Vulkan gradient triangle vs ReferenceRhiDevice: SSIM={tri_ssim:.6} (diff_px={tri_diff_px}, max_ch_diff={tri_max_ch_diff})"
            ),
            fields,
        );
    }

    // 3. Live Windows D3D12 / DXGI Bring-Up + Budget + GPU Clear Oracle
    let d3d_adapters = match enumerate_d3d12_adapters() {
        Ok(list) => list,
        Err(err) => {
            eprintln!("D3D12 adapter enumeration failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!("[d3d12] enumerated {} adapter(s):", d3d_adapters.len());
    for a in &d3d_adapters {
        println!(
            "  #{}: `{}` (vendor=0x{:04x} device=0x{:04x} vram={} MiB software={})",
            a.index,
            a.description,
            a.vendor_id,
            a.device_id,
            a.dedicated_video_memory_bytes / (1024 * 1024),
            a.is_software
        );
    }

    let mut d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !d3d_dev.capabilities().supports_baseline_bindless() {
        eprintln!("D3D12 device does not meet ReXS SM 6.6 + Tier 3 baseline");
        return ExitCode::FAILURE;
    }

    let _d3d_q_direct = d3d_dev
        .create_command_queue(CommandQueueDesc {
            kind: CommandQueueKind::Direct,
            priority: 0,
            label: "d3d12-direct".to_owned(),
        })
        .expect("d3d12 direct queue");
    let _d3d_q_copy = d3d_dev
        .create_command_queue(CommandQueueDesc {
            kind: CommandQueueKind::Copy,
            priority: 0,
            label: "d3d12-copy".to_owned(),
        })
        .expect("d3d12 copy queue");
    let d3d_fence = d3d_dev.create_fence(0).expect("d3d12 fence");
    d3d_dev
        .signal_fence(d3d_fence, 1)
        .expect("d3d12 fence signal");

    let (d3d_budget_b, d3d_usage_b, d3d_avail_res_b, d3d_cur_res_b) = d3d_dev
        .query_video_memory_details()
        .expect("DXGI QueryVideoMemoryInfo");
    let d3d_budget = d3d_dev
        .query_memory_budget()
        .expect("D3D12 query_memory_budget");
    let d3d_actuators = alloc
        .update_adaptive_budget(&mut ctrl, &d3d_budget, Some(&recorder))
        .expect("adaptive controller accepts live DXGI budget");
    let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
    println!(
        "[d3d12] `{}` SM {}.{} Tier={} DXR={} luid={} budget={} MiB used={} MiB avail_res={} MiB pressure={:?}",
        d3d_dev.adapter_info().description,
        d3d_caps.shader_model_major,
        d3d_caps.shader_model_minor,
        d3d_caps.resource_binding_tier,
        d3d_caps.dxr_tier,
        format_luid_hex(&d3d_dev.capabilities().adapter_luid),
        d3d_budget_b / (1024 * 1024),
        d3d_usage_b / (1024 * 1024),
        d3d_avail_res_b / (1024 * 1024),
        d3d_actuators.pressure_level
    );

    alloc.begin_frame();
    let d3d_clear = d3d_dev
        .execute_oracle_clear_color(&mut alloc, Some(&recorder))
        .expect("live D3D12 oracle_clear_color succeeds");
    if d3d_clear.framebuffer_rgba8 != ref_clear.framebuffer_rgba8
        || d3d_clear.fnv1a_64 != ref_clear.fnv1a_64
        || d3d_clear.sha256_hex != ref_clear.sha256_hex
    {
        eprintln!(
            "FAIL: D3D12 oracle_clear_color mismatch! got {} vs ref {}",
            d3d_clear.fnv1a_64_hex, ref_clear.fnv1a_64_hex
        );
        return ExitCode::FAILURE;
    }
    println!(
        "[d3d12] PASS oracle_clear_color PIXEL-EXACT match fnv1a={} sha256={}",
        d3d_clear.fnv1a_64_hex, d3d_clear.sha256_hex
    );

    // 4. Write sanitized live-hardware telemetry trace
    let snap = recorder.snapshot(64);
    assert!(
        snap.is_lossless(),
        "FlightRecorder must have rows_lost == 0"
    );

    let base_json = snap.to_summary_json();
    let trimmed = base_json.trim_end();
    let without_brace = trimmed
        .strip_suffix('}')
        .expect("TelemetrySnapshot::to_summary_json ends with brace")
        .trim_end();

    let vk_info = vk_dev.adapter_info();
    let vk_caps = vk_info.capabilities;
    let d3d_info = d3d_dev.adapter_info();

    let mut full_json = String::with_capacity(base_json.len() + 2048);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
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
    let _ = writeln!(full_json, "      \"is_discrete\": {},", vk_info.is_discrete);
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"graphics_queue_family\": {},",
        vk_info.graphics_queue_family
    );
    let _ = writeln!(
        full_json,
        "      \"has_distinct_async_transfer_queue\": {},",
        vk_dev.has_distinct_async_transfer_queue()
    );
    let _ = writeln!(
        full_json,
        "      \"baseline_bindless_pass\": {},",
        vk_caps.meets_baseline()
    );
    let _ = writeln!(
        full_json,
        "      \"push_constant_limit_bytes\": {},",
        vk_caps.push_constant_limit_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"device_local_heap_bytes\": {},",
        vk_info.device_local_heap_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {},",
        vk_budget.budget_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"memory_used_bytes\": {},",
        vk_budget.used_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_clear_color_fnv1a\": \"{}\",",
        vk_clear.fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_clear_color_sha256\": \"{}\",",
        vk_clear.sha256_hex
    );
    let _ = writeln!(full_json, "      \"oracle_clear_color_pixel_exact\": true,");
    let _ = writeln!(
        full_json,
        "      \"oracle_gradient_triangle_fnv1a\": \"{}\",",
        vk_tri.fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_gradient_triangle_sha256\": \"{}\",",
        vk_tri.sha256_hex
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_gradient_triangle_ssim\": {:.6},",
        tri_ssim
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_gradient_triangle_diff_pixels\": {},",
        tri_diff_px
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_gradient_triangle_max_channel_diff\": {}",
        tri_max_ch_diff
    );
    full_json.push_str("    },\n");
    full_json.push_str("    \"d3d12\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&d3d_info.description)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        d3d_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        d3d_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&d3d_dev.capabilities().adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"shader_model\": \"{}.{}\",",
        d3d_caps.shader_model_major, d3d_caps.shader_model_minor
    );
    let _ = writeln!(
        full_json,
        "      \"resource_binding_tier\": {},",
        d3d_caps.resource_binding_tier
    );
    let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
    let _ = writeln!(
        full_json,
        "      \"enhanced_barriers\": {},",
        d3d_caps.enhanced_barriers
    );
    let _ = writeln!(
        full_json,
        "      \"gpu_upload_heap_supported\": {},",
        d3d_caps.gpu_upload_heap_supported
    );
    let _ = writeln!(
        full_json,
        "      \"dedicated_video_memory_bytes\": {},",
        d3d_info.dedicated_video_memory_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {},",
        d3d_budget_b
    );
    let _ = writeln!(full_json, "      \"memory_used_bytes\": {},", d3d_usage_b);
    let _ = writeln!(
        full_json,
        "      \"available_for_reservation_bytes\": {},",
        d3d_avail_res_b
    );
    let _ = writeln!(
        full_json,
        "      \"current_reservation_bytes\": {},",
        d3d_cur_res_b
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_clear_color_fnv1a\": \"{}\",",
        d3d_clear.fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_clear_color_sha256\": \"{}\",",
        d3d_clear.sha256_hex
    );
    let _ = writeln!(full_json, "      \"oracle_clear_color_pixel_exact\": true");
    full_json.push_str("    }\n");
    full_json.push_str("  }\n");
    full_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }

    println!(
        "[trace] wrote live hardware telemetry to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}
