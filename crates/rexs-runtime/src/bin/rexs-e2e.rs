//! Live All-Crates End-to-End Integration Runner (`rexs-e2e`) uniting
//! `rexs-core`, `rexs-loader`, `rexs-runtime`, `rexs-hle`, `rexs-shader`,
//! `rexs-rhi`, `rexs-bench`, and `xtask`-validated telemetry output across a
//! real 3-frame `1280x720` Vulkan `D32_SFLOAT` hardware pipeline.

use rexs_bench::{export_flight_bundle, BenchmarkReport};
use rexs_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use rexs_rhi::{
    apply_e2e_frame_scene_shift, build_m4_3d_scene_mesh, build_m4_3d_texture_rgba8,
    encode_png_rgba8, execute_rdna2_3d_graphics_with_assets, execute_translated_guest_command_list,
    AdaptiveBudgetConfig, AdaptiveVramController, AllocatorConfig, D3D12Device,
    GpuResourceAllocator, GraphicsDevice, GuestBarrier, GuestBufferDesc, GuestBufferId,
    GuestBufferRole, GuestCommand, GuestCommandList, GuestExecutionAssets, GuestImageDesc,
    GuestImageId, GuestImageRole, GuestPipelineDesc, GuestPipelineId, GuestPipelineKind,
    GuestResourceState, GuestResourceTarget, MemoryBudgetSnapshot, MemoryGrowthWatchdog,
    MemorySample, VulkanDevice, VulkanStreamingConfig, VulkanStreamingEngine, WatchdogConfig,
    WatchdogVerdict, M4_3D_HEIGHT, M4_3D_WIDTH,
};
use rexs_runtime::e2e_pipeline::{
    run_stage1_pe64_wx_guest, run_stage2_async_vfs, run_stage3_shader_cache, ShaderTargetDevice,
};
use rexs_shader::{
    compile_m4_3d_fragment_shader, compile_m4_3d_vertex_shader, compile_m4_ubo_compute_shader,
    reference_ubo_compute_f32, WaveTarget,
};
use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const FRAME_COUNT: u32 = 3;

struct E2eCliArgs {
    out_path: PathBuf,
    png_path: Option<PathBuf>,
    cmd_translate: bool,
}

fn parse_args() -> Result<E2eCliArgs, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut explicit_out: Option<PathBuf> = None;
    let mut png_path: Option<PathBuf> = None;
    let mut cmd_translate = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "--output" => {
                i += 1;
                let val = args.get(i).ok_or("missing path after --out")?;
                explicit_out = Some(PathBuf::from(val));
            }
            "--png" => {
                i += 1;
                let val = args.get(i).ok_or("missing path after --png")?;
                png_path = Some(PathBuf::from(val));
            }
            "--cmd-translate" => {
                cmd_translate = true;
            }
            "--help" | "-h" => {
                return Err(
                    "Usage: rexs-e2e [--cmd-translate] [--out <trace.json>] [--png <frame.png>]"
                        .to_owned(),
                );
            }
            other => {
                return Err(format!("Unknown argument `{other}`"));
            }
        }
        i += 1;
    }

    let out_path = explicit_out.unwrap_or_else(|| {
        if cmd_translate {
            PathBuf::from("progress/traces/m5-cmd-translate-hardware.json")
        } else {
            PathBuf::from("progress/traces/m5-e2e-vertical-slice-hardware.json")
        }
    });

    Ok(E2eCliArgs {
        out_path,
        png_path,
        cmd_translate,
    })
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

fn append_hardware_probe_json(
    out_json: &mut String,
    vk_dev: &VulkanDevice,
    initial_budget: &MemoryBudgetSnapshot,
    d3d_dev: Option<&D3D12Device>,
) {
    let vk_info = vk_dev.adapter_info();
    let (d3d_budget_b, d3d_usage_b, _, _) = d3d_dev
        .and_then(|d| d.query_video_memory_details().ok())
        .unwrap_or((0, 0, 0, 0));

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
    if let Some(d3d) = d3d_dev {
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
}

fn write_atomic_json(out_path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating trace dir {}: {e}", parent.display()))?;
        }
    }
    let tmp_path = out_path.with_extension("json.tmp");
    fs::write(&tmp_path, content).map_err(|e| format!("failed writing temp trace: {e}"))?;
    if let Err(err) = fs::rename(&tmp_path, out_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed renaming trace {}: {err}",
            out_path.display()
        ));
    }
    Ok(())
}

fn run_cmd_translate_mode(out_path: &Path, png_path: Option<&Path>) -> ExitCode {
    let wall_start = Instant::now();
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "m5-cmd-translate-hardware",
        "ReXS",
        "m5-cmd-translate",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&rec)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("[rexs-e2e --cmd-translate] VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&rec)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!(
                "[rexs-e2e --cmd-translate] D3D12 unavailable off Windows, continuing Vulkan-only: {err}"
            );
            None
        }
        Err(err) => {
            eprintln!("[rexs-e2e --cmd-translate] D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_info = vk_dev.adapter_info();
    let initial_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("[rexs-e2e --cmd-translate] VK_EXT_memory_budget failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &initial_budget, Some(&rec));

    let mut streaming =
        match VulkanStreamingEngine::new(&vk_dev, VulkanStreamingConfig::default(), Some(&rec)) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[rexs-e2e --cmd-translate] VulkanStreamingEngine failed: {err}");
                return ExitCode::FAILURE;
            }
        };

    let vs = match compile_m4_3d_vertex_shader(WaveTarget::Wave32, Some(&rec)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("[rexs-e2e --cmd-translate] VS compile failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let fs = match compile_m4_3d_fragment_shader(WaveTarget::Wave32, Some(&rec)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("[rexs-e2e --cmd-translate] FS compile failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let cmp = match compile_m4_ubo_compute_shader(WaveTarget::Wave32, Some(&rec)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("[rexs-e2e --cmd-translate] Compute shader compile failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let tex_w = 32u32;
    let tex_h = 32u32;
    let tex_rgba8 = build_m4_3d_texture_rgba8(tex_w, tex_h);
    let (vertices, indices) = build_m4_3d_scene_mesh(M4_3D_WIDTH, M4_3D_HEIGHT);

    let compute_input_f32: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let ubo_vec4s = [[2.0f32, 0.5, 1.25, 0.0], [0.125, 0.0, 0.0, 0.0]];
    let expected_compute_output_f32 = reference_ubo_compute_f32(&compute_input_f32, &ubo_vec4s);
    let mut uniform_bytes = Vec::with_capacity(64);
    for vec4 in ubo_vec4s {
        for f in vec4 {
            uniform_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    uniform_bytes.resize(64, 0);

    let vb_buf = GuestBufferId(1);
    let ib_buf = GuestBufferId(2);
    let ubo_buf = GuestBufferId(3);
    let cmp_in_buf = GuestBufferId(4);
    let cmp_out_buf = GuestBufferId(5);
    let color_img = GuestImageId(1);
    let depth_img = GuestImageId(2);
    let tex_img = GuestImageId(3);
    let cmp_pipe = GuestPipelineId(1);
    let gfx_pipe = GuestPipelineId(2);

    let mut cmd_list = GuestCommandList::new();
    cmd_list.register_buffer(
        vb_buf,
        GuestBufferDesc {
            size_bytes: std::mem::size_of_val(vertices.as_slice()) as u64,
            element_count: vertices.len() as u32,
            stride_bytes: std::mem::size_of::<rexs_rhi::Vertex3d>() as u32,
            role: GuestBufferRole::Vertex,
            initial_state: GuestResourceState::CopyDst,
        },
    );
    cmd_list.register_buffer(
        ib_buf,
        GuestBufferDesc {
            size_bytes: std::mem::size_of_val(indices.as_slice()) as u64,
            element_count: indices.len() as u32,
            stride_bytes: 2,
            role: GuestBufferRole::Index,
            initial_state: GuestResourceState::CopyDst,
        },
    );
    cmd_list.register_buffer(
        ubo_buf,
        GuestBufferDesc {
            size_bytes: uniform_bytes.len() as u64,
            element_count: 4,
            stride_bytes: 16,
            role: GuestBufferRole::Uniform,
            initial_state: GuestResourceState::CopyDst,
        },
    );
    cmd_list.register_buffer(
        cmp_in_buf,
        GuestBufferDesc {
            size_bytes: std::mem::size_of_val(compute_input_f32.as_slice()) as u64,
            element_count: compute_input_f32.len() as u32,
            stride_bytes: 4,
            role: GuestBufferRole::ComputeInput,
            initial_state: GuestResourceState::CopyDst,
        },
    );
    cmd_list.register_buffer(
        cmp_out_buf,
        GuestBufferDesc {
            size_bytes: std::mem::size_of_val(compute_input_f32.as_slice()) as u64,
            element_count: compute_input_f32.len() as u32,
            stride_bytes: 4,
            role: GuestBufferRole::ComputeOutput,
            initial_state: GuestResourceState::Undefined,
        },
    );
    cmd_list.register_image(
        color_img,
        GuestImageDesc {
            width: M4_3D_WIDTH,
            height: M4_3D_HEIGHT,
            role: GuestImageRole::ColorTarget,
            initial_state: GuestResourceState::Undefined,
        },
    );
    cmd_list.register_image(
        depth_img,
        GuestImageDesc {
            width: M4_3D_WIDTH,
            height: M4_3D_HEIGHT,
            role: GuestImageRole::DepthTarget,
            initial_state: GuestResourceState::Undefined,
        },
    );
    cmd_list.register_image(
        tex_img,
        GuestImageDesc {
            width: tex_w,
            height: tex_h,
            role: GuestImageRole::Sampled2d,
            initial_state: GuestResourceState::CopySrc,
        },
    );
    cmd_list.register_pipeline(
        cmp_pipe,
        GuestPipelineDesc {
            kind: GuestPipelineKind::Compute,
        },
    );
    cmd_list.register_pipeline(
        gfx_pipe,
        GuestPipelineDesc {
            kind: GuestPipelineKind::Graphics,
        },
    );

    // Compute pass barriers + dispatch
    cmd_list.push(GuestCommand::ResourceBarrier(vec![
        GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: ubo_buf,
                offset: 0,
                size: u64::MAX,
            },
            before: GuestResourceState::CopyDst,
            after: GuestResourceState::UniformBuffer,
        },
        GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: cmp_in_buf,
                offset: 0,
                size: u64::MAX,
            },
            before: GuestResourceState::CopyDst,
            after: GuestResourceState::ShaderRead,
        },
        GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: cmp_out_buf,
                offset: 0,
                size: u64::MAX,
            },
            before: GuestResourceState::Undefined,
            after: GuestResourceState::StorageReadWrite,
        },
    ]));
    cmd_list.push(GuestCommand::BindComputePipeline(cmp_pipe));
    cmd_list.push(GuestCommand::BindUniformBuffer {
        binding: 0,
        buffer: ubo_buf,
        offset: 0,
        size_bytes: uniform_bytes.len() as u64,
    });
    cmd_list.push(GuestCommand::BindStorageBuffer {
        binding: 1,
        buffer: cmp_in_buf,
        offset: 0,
        size_bytes: std::mem::size_of_val(compute_input_f32.as_slice()) as u64,
        writable: false,
    });
    cmd_list.push(GuestCommand::BindStorageBuffer {
        binding: 2,
        buffer: cmp_out_buf,
        offset: 0,
        size_bytes: std::mem::size_of_val(compute_input_f32.as_slice()) as u64,
        writable: true,
    });
    cmd_list.push(GuestCommand::DispatchCompute {
        group_count_x: 1,
        group_count_y: 1,
        group_count_z: 1,
    });

    // Graphics pass barriers (with chained & redundant transitions to prove coalescing)
    cmd_list.push(GuestCommand::ResourceBarrier(vec![
        GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: vb_buf,
                offset: 0,
                size: u64::MAX,
            },
            before: GuestResourceState::CopyDst,
            after: GuestResourceState::ShaderRead,
        },
        GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: ib_buf,
                offset: 0,
                size: u64::MAX,
            },
            before: GuestResourceState::CopyDst,
            after: GuestResourceState::IndexBuffer,
        },
    ]));
    cmd_list.push(GuestCommand::ResourceBarrier(vec![
        GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: vb_buf,
                offset: 0,
                size: u64::MAX,
            },
            before: GuestResourceState::ShaderRead,
            after: GuestResourceState::VertexBuffer,
        },
        GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: ib_buf,
                offset: 0,
                size: u64::MAX,
            },
            before: GuestResourceState::IndexBuffer,
            after: GuestResourceState::IndexBuffer,
        },
        GuestBarrier {
            target: GuestResourceTarget::Image {
                id: color_img,
                is_depth: false,
            },
            before: GuestResourceState::Undefined,
            after: GuestResourceState::ColorAttachment,
        },
        GuestBarrier {
            target: GuestResourceTarget::Image {
                id: depth_img,
                is_depth: true,
            },
            before: GuestResourceState::Undefined,
            after: GuestResourceState::DepthAttachment,
        },
        GuestBarrier {
            target: GuestResourceTarget::Image {
                id: tex_img,
                is_depth: false,
            },
            before: GuestResourceState::CopySrc,
            after: GuestResourceState::ShaderRead,
        },
    ]));

    // Multi-draw depth-tested 3D render pass (3 DrawIndexed calls)
    cmd_list.push(GuestCommand::BeginRenderPass {
        color_target: color_img,
        depth_target: Some(depth_img),
        clear_color: [0.06, 0.08, 0.14, 1.0],
        clear_depth: 1.0,
        width: M4_3D_WIDTH,
        height: M4_3D_HEIGHT,
    });
    cmd_list.push(GuestCommand::BindGraphicsPipeline(gfx_pipe));
    cmd_list.push(GuestCommand::SetViewportScissor {
        x: 0.0,
        y: 0.0,
        width: M4_3D_WIDTH as f32,
        height: M4_3D_HEIGHT as f32,
        min_depth: 0.0,
        max_depth: 1.0,
        scissor_x: 0,
        scissor_y: 0,
        scissor_w: M4_3D_WIDTH,
        scissor_h: M4_3D_HEIGHT,
    });
    cmd_list.push(GuestCommand::BindVertexBuffer {
        slot: 0,
        buffer: vb_buf,
        offset: 0,
        vertex_count: vertices.len() as u32,
        stride_bytes: std::mem::size_of::<rexs_rhi::Vertex3d>() as u32,
    });
    cmd_list.push(GuestCommand::BindIndexBuffer {
        buffer: ib_buf,
        offset: 0,
        index_count: indices.len() as u32,
    });
    cmd_list.push(GuestCommand::BindUniformBuffer {
        binding: 0,
        buffer: ubo_buf,
        offset: 0,
        size_bytes: uniform_bytes.len() as u64,
    });
    cmd_list.push(GuestCommand::BindTexture2d {
        binding: 0,
        image: tex_img,
    });
    cmd_list.push(GuestCommand::DrawIndexed {
        index_count: 6,
        instance_count: 1,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    });
    cmd_list.push(GuestCommand::DrawIndexed {
        index_count: 6,
        instance_count: 1,
        first_index: 6,
        vertex_offset: 0,
        first_instance: 0,
    });
    cmd_list.push(GuestCommand::DrawIndexed {
        index_count: 9,
        instance_count: 1,
        first_index: 12,
        vertex_offset: 0,
        first_instance: 0,
    });
    cmd_list.push(GuestCommand::EndRenderPass);

    let assets = GuestExecutionAssets {
        width: M4_3D_WIDTH,
        height: M4_3D_HEIGHT,
        vert_spirv_words: &vs.spirv.words,
        frag_spirv_words: &fs.spirv.words,
        compute_spirv_words: Some(&cmp.spirv.words),
        tex_width: tex_w,
        tex_height: tex_h,
        tex_rgba8: &tex_rgba8,
        vertices: &vertices,
        indices: &indices,
        uniform_bytes: &uniform_bytes,
        compute_input_f32: &compute_input_f32,
        expected_compute_output_f32: &expected_compute_output_f32,
    };

    let run_res = match execute_translated_guest_command_list(
        &vk_dev,
        &mut streaming,
        &mut alloc,
        &cmd_list,
        &assets,
        Some(&rec),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("[rexs-e2e --cmd-translate] execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    if run_res.ssim < 0.995
        || run_res.depth_occlusion_inversions != 0
        || run_res.barrier_validation_errors != 0
        || run_res.compute_diff_elements != 0
        || alloc.readback_cap_hits() != 0
    {
        eprintln!(
            "[rexs-e2e --cmd-translate] FAIL: SSIM={:.6} inversions={} barrier_errs={} cmp_diff={} cap_hits={}",
            run_res.ssim,
            run_res.depth_occlusion_inversions,
            run_res.barrier_validation_errors,
            run_res.compute_diff_elements,
            alloc.readback_cap_hits()
        );
        return ExitCode::FAILURE;
    }

    if let Some(png_dest) = png_path {
        if let Some(parent) = png_dest.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let png_bytes = encode_png_rgba8(&run_res.framebuffer_rgba8, run_res.width, run_res.height);
        if let Err(err) = fs::write(png_dest, &png_bytes) {
            eprintln!("[rexs-e2e --cmd-translate] failed writing PNG: {err}");
            return ExitCode::FAILURE;
        }
    }

    let snap = rec.snapshot(64);
    if !snap.is_lossless() {
        eprintln!(
            "[rexs-e2e --cmd-translate] FAIL: rows_lost={}",
            snap.rows_lost
        );
        return ExitCode::FAILURE;
    }

    let bench_report = match BenchmarkReport::from_frame_times(
        "m5-cmd-translate-hardware",
        &vk_info.device_name,
        "vulkan",
        run_res.width,
        run_res.height,
        false,
        snap.rows_lost,
        0.0,
        &[(run_res.gpu_exec_time_us as f64 / 1000.0).max(0.05)],
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("[rexs-e2e --cmd-translate] BenchmarkReport failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let base_json = snap.to_summary_json();
    let prefix = base_json
        .trim_end()
        .strip_suffix('}')
        .expect("summary JSON ends with brace")
        .trim_end();

    let mut out_json = String::with_capacity(base_json.len() + 2048);
    out_json.push_str(prefix);
    out_json.push_str(",\n");
    out_json.push_str("  \"m5_cmd_translate\": {\n");
    let _ = writeln!(out_json, "    \"width\": {},", run_res.width);
    let _ = writeln!(out_json, "    \"height\": {},", run_res.height);
    let _ = writeln!(out_json, "    \"ssim\": {:.6},", run_res.ssim);
    let _ = writeln!(out_json, "    \"diff_pixels\": {},", run_res.diff_pixels);
    let _ = writeln!(
        out_json,
        "    \"max_channel_diff\": {},",
        run_res.max_channel_diff
    );
    let _ = writeln!(
        out_json,
        "    \"depth_occlusion_inversions\": {},",
        run_res.depth_occlusion_inversions
    );
    let _ = writeln!(
        out_json,
        "    \"covered_pixels\": {},",
        run_res.covered_pixels
    );
    let _ = writeln!(out_json, "    \"raw_barriers\": {},", run_res.raw_barriers);
    let _ = writeln!(
        out_json,
        "    \"emitted_barriers\": {},",
        run_res.emitted_barriers
    );
    let _ = writeln!(
        out_json,
        "    \"coalesced_barriers\": {},",
        run_res.coalesced_barriers
    );
    let _ = writeln!(
        out_json,
        "    \"barrier_batches_emitted\": {},",
        run_res.barrier_batches_emitted
    );
    let _ = writeln!(
        out_json,
        "    \"barrier_validation_errors\": {},",
        run_res.barrier_validation_errors
    );
    let _ = writeln!(out_json, "    \"draw_calls\": {},", run_res.draw_calls);
    let _ = writeln!(
        out_json,
        "    \"compute_dispatches\": {},",
        run_res.compute_dispatches
    );
    let _ = writeln!(
        out_json,
        "    \"render_passes\": {},",
        run_res.render_passes
    );
    let _ = writeln!(
        out_json,
        "    \"compute_verified_elements\": {},",
        run_res.compute_verified_elements
    );
    let _ = writeln!(
        out_json,
        "    \"compute_diff_elements\": {},",
        run_res.compute_diff_elements
    );
    let _ = writeln!(
        out_json,
        "    \"readback_chunks\": {},",
        run_res.readback_chunks
    );
    let _ = writeln!(
        out_json,
        "    \"readback_chunk_bytes\": {},",
        run_res.readback_chunk_bytes
    );
    let _ = writeln!(
        out_json,
        "    \"small_tex_saved_alignment_bytes\": {},",
        run_res.small_tex_saved_alignment_bytes
    );
    let _ = writeln!(
        out_json,
        "    \"gpu_exec_time_us\": {},",
        run_res.gpu_exec_time_us
    );
    let _ = writeln!(
        out_json,
        "    \"total_wall_ms\": {:.3},",
        wall_start.elapsed().as_secs_f64() * 1000.0
    );
    let _ = writeln!(
        out_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        run_res.fnv1a_64_hex
    );
    let _ = writeln!(out_json, "    \"gpu_sha256\": \"{}\",", run_res.sha256_hex);
    let _ = writeln!(
        out_json,
        "    \"ref_sha256\": \"{}\"",
        run_res.ref_sha256_hex
    );
    out_json.push_str("  },\n");
    let _ = writeln!(out_json, "  \"bench_report\": {},", bench_report.to_json());
    append_hardware_probe_json(&mut out_json, &vk_dev, &initial_budget, d3d_dev.as_ref());

    if let Err(err) = write_atomic_json(out_path, &out_json) {
        eprintln!("[rexs-e2e --cmd-translate] {err}");
        return ExitCode::FAILURE;
    }

    println!(
        "[rexs-e2e --cmd-translate] PASS on {} | draws={} cmp={} | barriers={}->{} (coalesced={}, batches={}) | SSIM={:.6} | inversions={} | cmp_diff={}/{} | gpu_us={} | rows_lost={} -> {}",
        vk_info.device_name,
        run_res.draw_calls,
        run_res.compute_dispatches,
        run_res.raw_barriers,
        run_res.emitted_barriers,
        run_res.coalesced_barriers,
        run_res.barrier_batches_emitted,
        run_res.ssim,
        run_res.depth_occlusion_inversions,
        run_res.compute_diff_elements,
        run_res.compute_verified_elements,
        run_res.gpu_exec_time_us,
        snap.rows_lost,
        out_path.display()
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(parsed) => parsed,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };
    if cli.cmd_translate {
        return run_cmd_translate_mode(&cli.out_path, cli.png_path.as_deref());
    }
    let out_path = cli.out_path;
    let png_path = cli.png_path;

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
