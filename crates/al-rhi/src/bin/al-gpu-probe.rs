//! Live hardware Vulkan 1.3/1.4 + D3D12 GPU bring-up, live VRAM budget probe,
//! and pixel-hash / SSIM oracle verification CLI (`al-gpu-probe`).

#[path = "m2/parity.rs"]
mod parity;

use al_bench::{evaluate_abba_pairs, run_abba_benchmark, AbbaConfig, AbbaPairObservation};
use al_core::{
    FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind, SubsystemDomain, TelemetryValue,
};
use al_rhi::{
    build_upscaler_comparison_1280x720, detect_host_session_hint, downscale_rgba8_box_4x,
    encode_png_rgba8, enumerate_d3d12_adapters, enumerate_vulkan_adapters,
    enumerate_vulkan_instance_extensions, execute_m5_pm4_live, execute_m5_pso_blend_matrix,
    execute_m5_render_graph, execute_m6_async_shader_pool, execute_m6_csm_indirect,
    execute_m6_gpu_cull_hiz, execute_m6_hdr_drs, execute_m6_mrt_deferred,
    execute_m6_skinning_particles, execute_m6_taa_ibl, execute_m6_tiled_ssao,
    execute_m6_wave_ballot, execute_m7_meshlet_lod, execute_m7_rt_hybrid,
    execute_m7_shader_isa_parity, execute_m7_volumetric_ssr, execute_m8_perf_matrix,
    execute_m8_upscaler, execute_rdna2_3d_graphics, execute_rdna2_4k_rtoff, execute_rdna2_4k_rton,
    execute_rdna2_compute_alu, execute_rdna2_compute_loop, execute_rdna2_expanded_tex_branch,
    execute_rdna2_pkrtz, execute_rdna2_rayquery_triangle, execute_rdna2_ubo_compute,
    execute_rdna2_valu, negotiate_wsi_extensions, probe_display_capabilities, probe_host_wsi,
    run_all_m2_oracles, run_resize_smoke, run_swapchain_demo, AdaptiveBudgetConfig,
    AdaptiveVramController, AllocatorConfig, AsyncComputeEnduranceEngine, AsyncComputeShaders,
    CommandQueueDesc, CommandQueueKind, D3D12Device, ExternalVulkanPressure, GpuResourceAllocator,
    GraphicsDevice, M5RenderGraphShaders, M6MrtDeferredShaders, M8UpscalerPathMetrics,
    MemoryGrowthWatchdog, MemorySample, MipStreamConfig, OracleFrameOutput, Parity4kRunResult,
    PresentMode, PressureLevel, ReferenceRhiDevice, SwapchainBridge, SwapchainColorFormat,
    SwapchainConfig, SwapchainDemoConfig, SwapchainState, VendorDriverProfile, VulkanDevice,
    VulkanMipStreamPool, VulkanPlacedBlock, VulkanStreamingConfig, VulkanStreamingEngine,
    WatchdogConfig, WatchdogVerdict, WsiPlatform, WsiSessionHint,
    DEFAULT_REUSE_CACHE_CEILING_BYTES, M4_3D_HEIGHT, M4_3D_WIDTH, M4_4K_HEIGHT, M4_4K_WIDTH,
    M5_PSO_MATRIX_FRAMES, VALU_MAX_ULP,
};
use al_shader::{
    build_rdna2_ubo_compute_program, compile_m4_3d_fragment_shader, compile_m4_3d_vertex_shader,
    compile_m4_4k_rtoff_shader, compile_m4_4k_rton_shader, compile_m4_compute_alu_shader,
    compile_m4_compute_loop_shader, compile_m4_expanded_tex_branch_shader, compile_m4_pkrtz_shader,
    compile_m4_rayquery_shader, compile_m4_valu_shader, compile_m5_indirect_args_compute_shader,
    compile_m5_shadow_depth_vertex_shader, compile_m5_shadow_lit_fragment_shader,
    compile_m6_deferred_lighting_fragment_shader, compile_m6_deferred_lighting_vertex_shader,
    compile_m6_gbuffer_fragment_shader, compile_m6_gbuffer_vertex_shader,
    compile_m6_lod_probe_compute_shader, compile_m6_visibility_compute_shader,
    m4_ubo_compute_bindings, pkrtz_words_match, LocalShaderCache, ShaderCacheKeyInput, ShaderStage,
    WaveTarget, DEFAULT_COMPILER_VERSION, M4_LOOP_ITERATIONS,
};
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProbeMode {
    M2Bringup,
    M3Pressure,
    M4RayQuery,
    M4ShaderExpanded,
    M4ShaderLoops,
    M4ShaderCacheUbo,
    M4Graphics3d,
    M4Parity4k,
    M5Soak,
    M5Soak30Min,
    M5RenderGraph,
    M5PsoMatrix,
    M5Pm4Live,
    M6MrtDeferred,
    M6AsyncEndurance,
    M6AsyncShaderPool,
    M6HdrDrs,
    M6WaveBallot,
    M6CsmIndirect,
    M6GpuCullHiz,
    M6TiledSsao,
    M6SkinningParticles,
    M6TaaIbl,
    M7VolumetricSsr,
    M7RtHybrid,
    M7ShaderIsa,
    M7MeshletLod,
    M7FullStack,
    M8PerfMatrix,
    M8Upscaler,
    M8SwapchainPresent,
    Wsi,
    M4ValuParity,
    M4PkrtzParity,
}

fn resolve_soak_30min_out_path(custom_out: Option<PathBuf>) -> PathBuf {
    custom_out.unwrap_or_else(|| PathBuf::from("reports/gpu-soak.json"))
}

fn format_abs_path(path: &std::path::Path) -> String {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    if let Ok(canon) = fs::canonicalize(&abs) {
        let s = canon.to_string_lossy();
        #[cfg(windows)]
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            return stripped.to_owned();
        }
        return s.into_owned();
    }
    abs.display().to_string()
}

fn default_trace_path(mode: ProbeMode) -> PathBuf {
    if matches!(mode, ProbeMode::M5Soak30Min) {
        return resolve_soak_30min_out_path(None);
    }
    let rel = match mode {
        ProbeMode::M2Bringup => return m2_trace_path(cfg!(windows), true),
        ProbeMode::M3Pressure => "progress/traces/m3-live-vram-pressure.json",
        ProbeMode::M4RayQuery => "progress/traces/m4-shader-rayquery-hardware.json",
        ProbeMode::M4ShaderExpanded => "progress/traces/m4-shader-expanded-hardware.json",
        ProbeMode::M4ShaderLoops => "progress/traces/m4-shader-loops-hardware.json",
        ProbeMode::M4ShaderCacheUbo => "progress/traces/m4-shader-cache-ubo-hardware.json",
        ProbeMode::M4Graphics3d => "progress/traces/m4-3d-graphics-hardware.json",
        ProbeMode::M4Parity4k => "progress/traces/m4-4k-parity-hardware.json",
        ProbeMode::M5Soak => "progress/traces/m5-soak-abba-hardware.json",
        ProbeMode::M5Soak30Min => "reports/gpu-soak.json",
        ProbeMode::M5RenderGraph => "progress/traces/m5-render-graph-hardware.json",
        ProbeMode::M5PsoMatrix => "progress/traces/m5-pso-matrix-hardware.json",
        ProbeMode::M5Pm4Live => "progress/traces/m5-pm4-live-hardware.json",
        ProbeMode::M6MrtDeferred => "progress/traces/m6-mrt-deferred-hardware.json",
        ProbeMode::M6AsyncEndurance => "progress/traces/m6-async-endurance-hardware.json",
        ProbeMode::M6AsyncShaderPool => "progress/traces/m6-async-shader-pool-hardware.json",
        ProbeMode::M6HdrDrs => "progress/traces/m6-hdr-drs-hardware.json",
        ProbeMode::M6WaveBallot => "progress/traces/m6-wave-ballot-hardware.json",
        ProbeMode::M6CsmIndirect => "progress/traces/m6-csm-indirect-hardware.json",
        ProbeMode::M6GpuCullHiz => "progress/traces/m6-gpu-cull-hiz-hardware.json",
        ProbeMode::M6TiledSsao => "progress/traces/m6-tiled-ssao-hardware.json",
        ProbeMode::M6SkinningParticles => "progress/traces/m6-skinning-particles-hardware.json",
        ProbeMode::M6TaaIbl => "progress/traces/m6-taa-ibl-hardware.json",
        ProbeMode::M7VolumetricSsr => "progress/traces/m7-volumetric-ssr-hardware.json",
        ProbeMode::M7RtHybrid => "progress/traces/m7-rt-hybrid-hardware.json",
        ProbeMode::M7ShaderIsa => "progress/traces/m7-shader-isa-hardware.json",
        ProbeMode::M7MeshletLod => "progress/traces/m7-meshlet-lod-hardware.json",
        ProbeMode::M7FullStack => "progress/traces/m7-full-stack-hardware.json",
        ProbeMode::M8PerfMatrix => "progress/traces/m8-perf-matrix-hardware.json",
        ProbeMode::M8Upscaler => "progress/traces/m8-upscaler-hardware.json",
        ProbeMode::M8SwapchainPresent => "progress/traces/m8-swapchain-present-hardware.json",
        ProbeMode::M4ValuParity => "progress/traces/m4-valu-parity-hardware.json",
        ProbeMode::M4PkrtzParity => "progress/traces/m4-pkrtz-parity-hardware.json",
        ProbeMode::Wsi => "progress/traces/wsi-probe.json",
    };
    workspace_path(rel)
}

// Only a successful dual-backend run may replace the tracked default trace.
fn m2_trace_path(full: bool, passed: bool) -> PathBuf {
    workspace_path(match (full, passed) {
        (true, true) => "progress/traces/m2-live-gpu-bringup.json",
        (true, false) => "target/m2-live-failed.json",
        (false, _) => "target/m2-live-vulkan-only.json",
    })
}

fn workspace_path(rel: &str) -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join(rel))
        .unwrap_or_else(|| PathBuf::from(rel))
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

fn option_path(option: &str, value: Option<&str>) -> Result<PathBuf, String> {
    value
        .filter(|path| !path.is_empty() && !path.starts_with("--") && *path != "-h")
        .map(PathBuf::from)
        .ok_or_else(|| format!("Missing path for {option}: expected {option} <path>"))
}

fn main() -> ExitCode {
    let mut custom_out: Option<PathBuf> = None;
    let mut capture_dir: Option<PathBuf> = None;
    let mut duration_secs: Option<u64> = None;
    let mut sample_interval_secs: u64 = 60;
    let mut cycles: u32 = 6;
    let mut mode = ProbeMode::M2Bringup;
    let mut require_full = false;
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--full-parity" => {
                require_full = true;
                i += 1;
            }
            "--m3-pressure" | "--m3-vram-stress" => {
                mode = ProbeMode::M3Pressure;
                i += 1;
            }
            "--m4-rayquery" => {
                mode = ProbeMode::M4RayQuery;
                i += 1;
            }
            "--m4-shader-expanded" => {
                mode = ProbeMode::M4ShaderExpanded;
                i += 1;
            }
            "--m4-shader-loops" => {
                mode = ProbeMode::M4ShaderLoops;
                i += 1;
            }
            "--m4-shader-cache-ubo" => {
                mode = ProbeMode::M4ShaderCacheUbo;
                i += 1;
            }
            "--m4-3d-graphics" => {
                mode = ProbeMode::M4Graphics3d;
                i += 1;
            }
            "--m4-4k-parity" => {
                mode = ProbeMode::M4Parity4k;
                i += 1;
            }
            "--m5-soak" => {
                mode = ProbeMode::M5Soak;
                i += 1;
            }
            "--m4-valu-parity" => {
                mode = ProbeMode::M4ValuParity;
                i += 1;
            }
            "--m4-pkrtz-parity" => {
                mode = ProbeMode::M4PkrtzParity;
                i += 1;
            }
            "--m5-30min-soak" => {
                mode = ProbeMode::M5Soak30Min;
                i += 1;
            }
            "--m5-render-graph" => {
                mode = ProbeMode::M5RenderGraph;
                i += 1;
            }
            "--m5-pso-matrix" => {
                mode = ProbeMode::M5PsoMatrix;
                i += 1;
            }
            "--m5-pm4-live" => {
                mode = ProbeMode::M5Pm4Live;
                i += 1;
            }
            "--m6-mrt-deferred" => {
                mode = ProbeMode::M6MrtDeferred;
                i += 1;
            }
            "--m6-async-endurance" => {
                mode = ProbeMode::M6AsyncEndurance;
                i += 1;
            }
            "--m6-async-shader-pool" => {
                mode = ProbeMode::M6AsyncShaderPool;
                i += 1;
            }
            "--m6-hdr-drs" => {
                mode = ProbeMode::M6HdrDrs;
                i += 1;
            }
            "--m6-wave-ballot" => {
                mode = ProbeMode::M6WaveBallot;
                i += 1;
            }
            "--m6-csm-indirect" => {
                mode = ProbeMode::M6CsmIndirect;
                i += 1;
            }
            "--m6-gpu-cull-hiz" => {
                mode = ProbeMode::M6GpuCullHiz;
                i += 1;
            }
            "--m6-tiled-ssao" => {
                mode = ProbeMode::M6TiledSsao;
                i += 1;
            }
            "--m6-skinning-particles" => {
                mode = ProbeMode::M6SkinningParticles;
                i += 1;
            }
            "--m6-taa-ibl" => {
                mode = ProbeMode::M6TaaIbl;
                i += 1;
            }
            "--m7-volumetric-ssr" => {
                mode = ProbeMode::M7VolumetricSsr;
                i += 1;
            }
            "--m7-rt-hybrid" => {
                mode = ProbeMode::M7RtHybrid;
                i += 1;
            }
            "--m7-shader-isa" => {
                mode = ProbeMode::M7ShaderIsa;
                i += 1;
            }
            "--m7-meshlet-lod" => {
                mode = ProbeMode::M7MeshletLod;
                i += 1;
            }
            "--m7-full-stack" => {
                mode = ProbeMode::M7FullStack;
                i += 1;
            }
            "--m8-perf-matrix" => {
                mode = ProbeMode::M8PerfMatrix;
                i += 1;
            }
            "--m8-upscaler" => {
                mode = ProbeMode::M8Upscaler;
                i += 1;
            }
            "--m8-swapchain-present" => {
                mode = ProbeMode::M8SwapchainPresent;
                i += 1;
            }
            "--wsi-probe" => {
                mode = ProbeMode::Wsi;
                i += 1;
            }
            "--duration-secs" if i + 1 < args.len() => {
                match args[i + 1].parse::<u64>() {
                    Ok(v) => duration_secs = Some(v),
                    Err(err) => {
                        eprintln!("Invalid --duration-secs `{}`: {err}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--sample-interval-secs" if i + 1 < args.len() => {
                match args[i + 1].parse::<u64>() {
                    Ok(v) => sample_interval_secs = v,
                    Err(err) => {
                        eprintln!("Invalid --sample-interval-secs `{}`: {err}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--cycles" if i + 1 < args.len() => {
                match args[i + 1].parse::<u32>() {
                    Ok(v) => cycles = v,
                    Err(err) => {
                        eprintln!("Invalid --cycles `{}`: {err}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            option @ ("--capture-dir" | "--out" | "--output") => {
                match option_path(option, args.get(i + 1).map(String::as_str)) {
                    Ok(path) if option == "--capture-dir" => capture_dir = Some(path),
                    Ok(path) => custom_out = Some(path),
                    Err(err) => {
                        eprintln!("{err}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "M2 uses Vulkan on this platform and also requires D3D12 on Windows.\n\
                     Windows full check on one GPU: al-gpu-probe --full-parity --out m2-result.json\n\
                     Default M2 trace on success: {}\n\
                     Completed Windows draw comparisons that fail SSIM, RGB or alpha write target/m2-live-failed.json.\n\
                     Earlier failures, including clear mismatch, leave the default trace untouched.\n\
                     Use --out to save the result or an error report to a specific path. Check the exit code first.\n\
                     \n\
                     Usage: al-gpu-probe [--full-parity | --m3-pressure | --m4-rayquery | --m4-shader-expanded | --m4-shader-loops | --m4-shader-cache-ubo | --m4-3d-graphics | --m4-4k-parity | --m4-valu-parity | --m4-pkrtz-parity | --m5-soak | --m5-30min-soak | --m5-render-graph | --m5-pso-matrix | --m5-pm4-live | --m6-mrt-deferred | --m6-async-endurance | --m6-async-shader-pool | --m6-hdr-drs | --m6-wave-ballot | --m6-csm-indirect | --m6-gpu-cull-hiz | --m6-tiled-ssao | --m6-skinning-particles | --m6-taa-ibl | --m7-volumetric-ssr | --m7-rt-hybrid | --m7-shader-isa | --m7-meshlet-lod | --m7-full-stack | --m8-perf-matrix | --m8-upscaler | --m8-swapchain-present | --wsi-probe] [--duration-secs <u64>] [--sample-interval-secs <u64>] [--cycles <u32>] [--capture-dir <dir>] [--out|--output <path>]",
                    default_trace_path(ProbeMode::M2Bringup).display()
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    if require_full && mode != ProbeMode::M2Bringup {
        eprintln!("FAIL: --full-parity requires Windows M2 with live D3D12 and Vulkan");
        return ExitCode::FAILURE;
    }
    let explicit_out = custom_out.is_some();
    let out_path = custom_out.unwrap_or_else(|| default_trace_path(mode));
    match mode {
        ProbeMode::M3Pressure => return run_m3_pressure_soak(out_path),
        ProbeMode::M4RayQuery => return run_m4_rayquery_probe(out_path),
        ProbeMode::M4ShaderExpanded => return run_m4_shader_expanded_probe(out_path),
        ProbeMode::M4ShaderLoops => return run_m4_shader_loops_probe(out_path),
        ProbeMode::M4ShaderCacheUbo => return run_m4_shader_cache_ubo_probe(out_path),
        ProbeMode::M4Graphics3d => return run_m4_3d_graphics_probe(out_path, capture_dir),
        ProbeMode::M4Parity4k => return run_m4_4k_parity_probe(out_path, capture_dir),
        ProbeMode::M5Soak => return run_m5_soak_and_abba_probe(out_path),
        ProbeMode::M5Soak30Min => {
            return run_m5_30min_soak_probe(
                out_path,
                duration_secs.unwrap_or(1800),
                sample_interval_secs,
                cycles,
            );
        }
        ProbeMode::M5RenderGraph => {
            return run_m5_render_graph_probe(out_path, capture_dir);
        }
        ProbeMode::M5PsoMatrix => {
            return run_m5_pso_matrix_probe(out_path, capture_dir);
        }
        ProbeMode::M5Pm4Live => {
            return run_m5_pm4_live_probe(out_path, capture_dir);
        }
        ProbeMode::M6MrtDeferred => {
            return run_m6_mrt_deferred_probe(out_path, capture_dir);
        }
        ProbeMode::M6AsyncEndurance => {
            return run_m6_async_endurance_probe(
                out_path,
                duration_secs.unwrap_or(120),
                capture_dir,
            );
        }
        ProbeMode::M6AsyncShaderPool => {
            return run_m6_async_shader_pool_probe(out_path, capture_dir);
        }
        ProbeMode::M6HdrDrs => {
            return run_m6_hdr_drs_probe(out_path, capture_dir);
        }
        ProbeMode::M6WaveBallot => {
            return run_m6_wave_ballot_probe(out_path);
        }
        ProbeMode::M6CsmIndirect => {
            return run_m6_csm_indirect_probe(out_path, capture_dir);
        }
        ProbeMode::M6GpuCullHiz => {
            return run_m6_gpu_cull_hiz_probe(out_path, capture_dir);
        }
        ProbeMode::M6TiledSsao => {
            return run_m6_tiled_ssao_probe(out_path, capture_dir);
        }
        ProbeMode::M6SkinningParticles => {
            return run_m6_skinning_particles_probe(out_path, capture_dir);
        }
        ProbeMode::M6TaaIbl => {
            return run_m6_taa_ibl_probe(out_path, capture_dir);
        }
        ProbeMode::M7VolumetricSsr => {
            return run_m7_volumetric_ssr_probe(out_path, capture_dir);
        }
        ProbeMode::M7RtHybrid => {
            return run_m7_rt_hybrid_probe(out_path, capture_dir);
        }
        ProbeMode::M7ShaderIsa => {
            return run_m7_shader_isa_probe(out_path);
        }
        ProbeMode::M7MeshletLod => {
            return run_m7_meshlet_lod_probe(out_path, capture_dir);
        }
        ProbeMode::M7FullStack => {
            return run_m7_full_stack_probe(out_path, capture_dir);
        }
        ProbeMode::M8PerfMatrix => {
            return run_m8_perf_matrix_probe(out_path, capture_dir);
        }
        ProbeMode::M8Upscaler => {
            return run_m8_upscaler_probe(out_path, capture_dir);
        }
        ProbeMode::M8SwapchainPresent => {
            return run_m8_swapchain_present_probe(out_path, capture_dir);
        }
        ProbeMode::Wsi => return run_wsi_probe(out_path),
        ProbeMode::M4ValuParity => return run_m4_valu_parity_probe(out_path),
        ProbeMode::M4PkrtzParity => return run_m4_pkrtz_parity_probe(out_path),
        ProbeMode::M2Bringup => {}
    }

    match save_m2_report(explicit_out.then_some(out_path), run_m2(require_full)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("FAIL: M2 probe: {err}");
            ExitCode::FAILURE
        }
    }
}

type ProbeResult<T> = Result<T, Box<dyn std::error::Error>>;

fn scene_error(label: &'static str) -> impl FnOnce(al_core::AlError) -> String {
    move |err| format!("{label}: {err}")
}

struct M2Report {
    json: String,
    passed: bool,
    events: u64,
}

fn run_m2(require_full: bool) -> ProbeResult<M2Report> {
    if require_full && !cfg!(windows) {
        return Err("--full-parity requires Windows M2 with live D3D12 and Vulkan".into());
    }
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m2-live-gpu-bringup",
        "AnotherLayer",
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
        "AnotherLayer Reference Software Oracle",
        8 * 1024 * 1024 * 1024,
    );
    let [ref_clear, ref_tri, ref_quad]: [OracleFrameOutput; 3] =
        run_all_m2_oracles(&mut ref_dev, None)?
            .try_into()
            .map_err(|_| "expected three reference frames")?;
    for frame in [&ref_clear, &ref_tri, &ref_quad] {
        println!(
            "[ref] {} fnv1a={} sha256={}",
            frame.scene, frame.fnv1a_64_hex, frame.sha256_hex
        );
    }
    let reference = [ref_tri, ref_quad];

    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())?;

    // 2. Live Vulkan 1.3/1.4 Bring-Up + Budget + GPU Oracles
    let mut vk_adapters = enumerate_vulkan_adapters()?;
    // Keep adapter details in the diagnostic even if the caller only shares the JSON.
    let mut inventory = format!("[vulkan] enumerated {} adapter(s):\n", vk_adapters.len());
    for a in &vk_adapters {
        let _ = writeln!(
            inventory,
            "  #{}: `{}` (vendor=0x{:04x} device=0x{:04x} api={} discrete={} baseline={} luid={} valid={} node_mask={} memory_budget={}){}",
            a.index,
            a.device_name,
            a.vendor_id,
            a.device_id,
            a.api_version_string(),
            a.is_discrete,
            a.capabilities.meets_baseline(), format_luid_hex(&a.adapter_luid), a.luid_valid, a.device_node_mask,
            a.capabilities.memory_budget,
            if a.is_hardware_gpu { "" } else { " excluded: M2 requires a physical GPU" }
        );
    }

    let (mut vk_dev, d3d) = if cfg!(windows) {
        let adapters = enumerate_d3d12_adapters().map_err(|err| format!("{inventory}{err}"))?;
        for a in &adapters {
            let _ = writeln!(
                inventory,
                "[dxgi] #{} `{}` luid={} software={}",
                a.index,
                a.description,
                format_luid_hex(&a.adapter_luid),
                a.is_software
            );
        }
        vk_adapters.sort_by_key(|a| std::cmp::Reverse((a.is_discrete, a.device_local_heap_bytes)));
        let candidates = vk_adapters
            .iter()
            .filter(|a| a.is_hardware_gpu && a.capabilities.meets_baseline())
            .filter_map(|a| {
                parity::target_luid(a.luid_valid, a.adapter_luid, a.device_node_mask).ok()
            })
            .filter(|id| {
                adapters
                    .iter()
                    .any(|d| !d.is_software && d.adapter_luid == *id)
            });
        let (vk, dx) = parity::open_pair(candidates, |luid| {
            let vk = VulkanDevice::new_for_luid(luid, Some(&recorder))?;
            parity::require_budget(vk.adapter_info().capabilities.memory_budget)?;
            let dx = D3D12Device::new_for_luid(luid, Some(&recorder))?;
            parity::check_device(
                vk.adapter_info().adapter_luid,
                dx.adapter_info().adapter_luid,
                dx.capabilities().adapter_luid,
                dx.adapter_info().is_software,
            )?;
            if !dx.capabilities().supports_baseline_bindless() {
                return Err("D3D12 requires SM 6.6 and Tier 3".into());
            }
            Ok((vk, dx))
        })
        .map_err(|err| format!("{inventory}{err}"))?;
        (vk, Some(dx))
    } else {
        let vk =
            VulkanDevice::new_for_m2(Some(&recorder)).map_err(|err| format!("{inventory}{err}"))?;
        (vk, None)
    };
    print!("{inventory}");
    if !vk_dev.adapter_info().is_hardware_gpu || !vk_dev.capabilities().supports_baseline_bindless()
    {
        return Err(
            "Vulkan requires a physical GPU with baseline bindless/sync capabilities".into(),
        );
    }

    let _vk_q_direct = vk_dev.create_command_queue(CommandQueueDesc {
        kind: CommandQueueKind::Direct,
        priority: 0,
        label: "vk-direct".to_owned(),
    })?;
    let _vk_q_copy = vk_dev.create_command_queue(CommandQueueDesc {
        kind: CommandQueueKind::Copy,
        priority: 0,
        label: "vk-async-transfer".to_owned(),
    })?;
    let vk_fence = vk_dev.create_fence(0)?;
    vk_dev.signal_fence(vk_fence, 1)?;

    let vk_budget = vk_dev.query_memory_budget()?;
    let vk_actuators = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder))?;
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
    if let Some(vk_caps) = vk_dev.capabilities().vulkan.as_ref() {
        println!(
            "[vulkan] subgroup size={} (selectable {}..={}) subgroup_size_control={} wave64={}",
            vk_caps.subgroup_size,
            vk_caps.min_subgroup_size,
            vk_caps.max_subgroup_size,
            vk_caps.subgroup_size_control,
            vk_caps.supports_wave64()
        );
    }

    alloc.begin_frame();
    let vk_clear = vk_dev
        .execute_oracle_clear_color(&mut alloc, Some(&recorder))
        .map_err(scene_error("Vulkan oracle_clear_color"))?;
    parity::check_clear("Vulkan", &vk_clear, &ref_clear)?;
    println!(
        "[vulkan] PASS oracle_clear_color PIXEL-EXACT match fnv1a={} sha256={}",
        vk_clear.fnv1a_64_hex, vk_clear.sha256_hex
    );

    alloc.begin_frame();
    let vk_tri = vk_dev
        .execute_oracle_gradient_triangle(&mut alloc, Some(&recorder))
        .map_err(scene_error("Vulkan oracle_gradient_triangle"))?;
    alloc.begin_frame();
    let vk_quad = vk_dev
        .execute_oracle_textured_quad(&mut alloc, Some(&recorder))
        .map_err(scene_error("Vulkan oracle_textured_quad"))?;
    let vk = [vk_tri, vk_quad];
    let (dx, dx_json) = if let Some(device) = d3d {
        let (draws, json) = run_m2_d3d(device, &ref_clear, &recorder, &mut alloc, &mut ctrl)?;
        (Some(draws), json)
    } else {
        println!("[m2] Vulkan only: D3D12 unavailable on this platform");
        (None, "null".to_owned())
    };
    let scores = parity::compare(&reference, &vk, dx.as_ref(), cfg!(windows))?;
    for c in &scores {
        let status = if c.passed() { "PASS" } else { "FAIL" };
        let message = format!(
            "{status} {} {} SSIM={:.9} min_rgb_ssim={:.9} diff_px={} alpha_diff_pixels={} max_ch_diff={}",
            c.scene, c.pair, c.ssim, c.min_rgb_ssim, c.diff, c.alpha_diff_pixels, c.max
        );
        println!("[m2] {message}");
        let mut fields = BTreeMap::new();
        fields.insert("ssim".to_owned(), TelemetryValue::F64(c.ssim));
        fields.insert(
            "min_rgb_ssim".to_owned(),
            TelemetryValue::F64(c.min_rgb_ssim),
        );
        fields.insert("diff_pixels".to_owned(), TelemetryValue::U64(c.diff as u64));
        fields.insert(
            "alpha_diff_pixels".to_owned(),
            TelemetryValue::U64(c.alpha_diff_pixels as u64),
        );
        fields.insert(
            "max_channel_diff".to_owned(),
            TelemetryValue::U64(u64::from(c.max)),
        );
        recorder.emit_event(
            SubsystemDomain::Rhi,
            "rhi.oracle_ssim_gate",
            None,
            message,
            fields,
        );
    }
    let vk_tri = &vk[0];
    let (tri_ssim, tri_diff_px, tri_max_ch_diff) = (scores[0].ssim, scores[0].diff, scores[0].max);

    // 4. Write sanitized live-hardware telemetry trace
    let snap = recorder.snapshot(64);
    if !snap.is_lossless() {
        return Err("M2 telemetry lost events".into());
    }

    let base_json = snap.to_summary_json();
    let trimmed = base_json.trim_end();
    let without_brace = trimmed
        .strip_suffix('}')
        .ok_or("invalid telemetry JSON")?
        .trim_end();

    let vk_info = vk_dev.adapter_info();
    let vk_caps = vk_info.capabilities;

    let mut full_json = String::with_capacity(base_json.len() + 2048);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"hardware_probe\": {\n");
    full_json.push_str("    \"memory_accounting\": \"DeviceLocal and placed_reuse counters track logical allocator records only\",\n");
    full_json.push_str(
        r#"    "timing": {"source":"host wall time including fence waits","gpu_timestamps":false,"fps_mean":"1000 / mean host sample in ms (0.05 ms floor per sample)"},"#,
    );
    full_json.push('\n');
    full_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(full_json, "      \"luid_valid\": {},", vk_info.luid_valid);
    let _ = writeln!(
        full_json,
        "      \"device_node_mask\": {},",
        vk_info.device_node_mask
    );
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
    let _ = writeln!(full_json, "    \"d3d12\": {dx_json},");
    let parity = parity::report(&scores, cfg!(windows), &reference, &vk, dx.as_ref());
    let _ = writeln!(full_json, "    \"parity\": {parity}");
    full_json.push_str("  }\n");
    full_json.push_str("}\n");

    Ok(M2Report {
        json: full_json,
        passed: parity::accepted(&scores, cfg!(windows)),
        events: snap.event_count,
    })
}

// Keep the previous trace intact on short writes, sync errors or failed replacement.
// The temporary file must be on the destination filesystem for rename.
fn replace_m2_file(
    path: &std::path::Path,
    write: impl FnOnce(&mut fs::File) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let previous = match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Some(meta.permissions()),
        Ok(_) => return Err(std::io::Error::other("expected a regular M2 report file")),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(err),
    };
    let suffix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp = path.with_file_name(format!(".al-m2-{}-{suffix}.tmp", std::process::id()));
    let mut file = fs::File::create_new(&tmp)?;
    let result = (|| {
        if let Some(permissions) = previous {
            if permissions.readonly() {
                return Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied));
            }
            file.set_permissions(permissions)?;
        }
        write(&mut file)?;
        file.sync_all()
    })();
    drop(file);
    let result = result.and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn write_m2_trace(path: &std::path::Path, json: &str) -> ProbeResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "Failed to create M2 trace directory {}: {err}",
                parent.display()
            )
        })?;
    }
    // Pipes such as /dev/stdout cannot be replaced. Never rename over special files.
    let result = if fs::metadata(path).is_ok_and(|meta| !meta.is_file()) {
        fs::write(path, json)
    } else {
        replace_m2_file(path, |file| file.write_all(json.as_bytes()))
    };
    result.map_err(|err| format!("Failed to write M2 trace {}: {err}", path.display()))?;
    Ok(())
}

fn save_m2_report(requested: Option<PathBuf>, result: ProbeResult<M2Report>) -> ProbeResult<()> {
    let report = match result {
        Ok(report) => report,
        Err(err) => {
            let Some(path) = requested else {
                let path = default_trace_path(ProbeMode::M2Bringup);
                return Err(format!(
                    "{err}. No new M2 trace at {}. Ignore any previous file.",
                    path.display()
                )
                .into());
            };
            // Distinguish an aborted attempt from both live telemetry and a failed comparison.
            let diagnostic = format!(
                r#"{{"error":"{}","hardware_probe":{{"parity":{{"scope":"incomplete","full_parity_passed":false}}}}}}"#,
                escape_json(&err.to_string())
            );
            if let Err(write_err) = write_m2_trace(&path, &diagnostic) {
                return Err(format!("{err}. {write_err}. Ignore any previous file.").into());
            }
            return Err(format!("{err}. Wrote error report to {}", path.display()).into());
        }
    };
    let path = requested.unwrap_or_else(|| m2_trace_path(cfg!(windows), report.passed));
    write_m2_trace(&path, &report.json)?;
    println!(
        "[trace] wrote live hardware telemetry to {} (rows_lost=0, events={})",
        path.display(),
        report.events
    );
    if !report.passed {
        return Err(format!(
            "M2 comparisons require SSIM and min_rgb_ssim >= {} and exact alpha",
            parity::MIN_SSIM
        )
        .into());
    }
    if cfg!(windows) {
        println!("[m2] PASS full parity: six comparisons on the same GPU");
    }
    Ok(())
}

fn run_m2_d3d(
    mut d3d_dev: D3D12Device,
    ref_clear: &OracleFrameOutput,
    recorder: &FlightRecorder,
    alloc: &mut GpuResourceAllocator,
    ctrl: &mut AdaptiveVramController,
) -> ProbeResult<(parity::Draws, String)> {
    let _d3d_q_direct = d3d_dev.create_command_queue(CommandQueueDesc {
        kind: CommandQueueKind::Direct,
        priority: 0,
        label: "d3d12-direct".to_owned(),
    })?;
    let _d3d_q_copy = d3d_dev.create_command_queue(CommandQueueDesc {
        kind: CommandQueueKind::Copy,
        priority: 0,
        label: "d3d12-copy".to_owned(),
    })?;
    let d3d_fence = d3d_dev.create_fence(0)?;
    d3d_dev.signal_fence(d3d_fence, 1)?;

    let (d3d_budget, d3d_avail_res_b, d3d_cur_res_b) = d3d_dev.query_budget_with_reservations()?;
    let d3d_actuators = alloc.update_adaptive_budget(ctrl, &d3d_budget, Some(recorder))?;
    let d3d_caps = d3d_dev
        .capabilities()
        .d3d12
        .ok_or("missing D3D12 capabilities")?;
    println!(
        "[d3d12] `{}` SM {}.{} Tier={} DXR={} luid={} budget={} MiB used={} MiB avail_res={} MiB pressure={:?}",
        d3d_dev.adapter_info().description,
        d3d_caps.shader_model_major,
        d3d_caps.shader_model_minor,
        d3d_caps.resource_binding_tier,
        d3d_caps.dxr_tier,
        format_luid_hex(&d3d_dev.capabilities().adapter_luid),
        d3d_budget.budget_bytes / (1024 * 1024),
        d3d_budget.used_bytes / (1024 * 1024),
        d3d_avail_res_b / (1024 * 1024),
        d3d_actuators.pressure_level
    );

    alloc.begin_frame();
    let d3d_clear = d3d_dev
        .execute_oracle_clear_color(alloc, Some(recorder))
        .map_err(scene_error("D3D12 oracle_clear_color"))?;
    parity::check_clear("D3D12", &d3d_clear, ref_clear)?;
    println!(
        "[d3d12] PASS oracle_clear_color PIXEL-EXACT match fnv1a={} sha256={}",
        d3d_clear.fnv1a_64_hex, d3d_clear.sha256_hex
    );

    alloc.begin_frame();
    let tri = d3d_dev
        .execute_oracle_gradient_triangle(alloc, Some(recorder))
        .map_err(scene_error("D3D12 oracle_gradient_triangle"))?;
    alloc.begin_frame();
    let quad = d3d_dev
        .execute_oracle_textured_quad(alloc, Some(recorder))
        .map_err(scene_error("D3D12 oracle_textured_quad"))?;
    let d3d_info = d3d_dev.adapter_info();
    let mut full_json = String::from("{\n      \"luid_valid\": true,\n");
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
        d3d_budget.budget_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"memory_used_bytes\": {},",
        d3d_budget.used_bytes
    );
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
    full_json.push_str("    }");
    Ok(([tri, quad], full_json))
}

struct M3TickSample {
    tick: usize,
    time_ms: f64,
    frame_ms: f64,
    budget_mib: f64,
    al_workload_mib: f64,
    external_load_mib: f64,
    used_mib: f64,
    headroom_mib: f64,
    raw_utilization: f32,
    smoothed_utilization: f32,
    pressure_0_1: f32,
    reported_budget_clamp_ratio: f32,
    reuse_cap_mib: f64,
    reuse_cached_mib: f64,
    reuse_evictions: u64,
    tier: &'static str,
}

fn pressure_label(level: PressureLevel) -> &'static str {
    match level {
        PressureLevel::Nominal => "Nominal",
        PressureLevel::Elevated => "Elevated",
        PressureLevel::Critical => "Critical",
    }
}

fn sync_streaming_cache(
    engine: &mut VulkanStreamingEngine<'_>,
    slabs: &mut Vec<VulkanPlacedBlock>,
    target_bytes: u64,
    slab_bytes: u64,
    max_slabs_per_tick: usize,
    payload_chunk: &[u8],
    recorder: &FlightRecorder,
) -> Result<(), al_core::AlError> {
    let target_count = (target_bytes / slab_bytes) as usize;
    let mut changed = 0usize;
    while slabs.len() > target_count && changed < max_slabs_per_tick {
        if let Some(block) = slabs.pop() {
            engine.destroy_placed_block_now(block, Some(recorder));
            changed += 1;
        }
    }
    while slabs.len() < target_count && changed < max_slabs_per_tick {
        let block = engine.acquire_placed_buffer(slab_bytes, Some(recorder))?;
        let fence = engine.upload_buffer_async(&block, 0, payload_chunk, Some(recorder))?;
        engine.wait_fence(fence)?;
        slabs.push(block);
        changed += 1;
    }
    Ok(())
}

fn run_m3_pressure_soak(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m3-live-vram-pressure",
        "AnotherLayer",
        "m3-live-soak",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet AnotherLayer baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    // D3D12 is optional off Windows; this probe only needs Vulkan.
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("D3D12 unavailable, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut engine = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(eng) => eng,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let base_budget = match vk_dev.query_memory_budget() {
        Ok(b) if b.is_valid() => b,
        Ok(_) => {
            eprintln!("VK_EXT_memory_budget reported zero budget");
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut ctrl = match AdaptiveVramController::new(AdaptiveBudgetConfig {
        ema_alpha: 0.30,
        enter_elevated_ratio: 0.82,
        exit_elevated_ratio: 0.74,
        enter_critical_ratio: 0.92,
        exit_critical_ratio: 0.85,
        hysteresis_dwell_frames: 8,
        min_reported_budget_scale: 0.65,
    }) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("AdaptiveVramController config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Scale-invariant proportional targets (zero hardcoded VRAM capacity cliffs).
    // Account for live pre-existing system/compositor VRAM usage so the nominal
    // phase targets ~60% total utilization and leaves clean headroom (>25%) for
    // deterministic hysteresis recovery.
    let slab_bytes: u64 = 64 * 1024 * 1024;
    let desired_total_nominal = ((base_budget.budget_bytes as f64) * 0.60) as u64;
    let base_streaming_target =
        (desired_total_nominal.saturating_sub(base_budget.used_bytes) / slab_bytes).max(4)
            * slab_bytes;
    let external_step_bytes: u64 = 256 * 1024 * 1024;
    let target_pressure_util = 0.86f64;
    let min_safe_headroom_ratio = 0.10f64;
    let max_safe_total_util = 0.885f64;

    let upload_chunk = vec![0x5Au8; 64 * 1024];
    let small_tex_pixels = vec![0x7Fu8; 32 * 32 * 4];
    let mut streaming_slabs: Vec<VulkanPlacedBlock> = Vec::new();
    let mut small_tex_ring: Vec<u64> = Vec::new();

    // Pre-populate 32 MiB bounded reuse pool (16 x 2 MiB real VkDeviceMemory slabs)
    let reuse_block_bytes: u64 = 2 * 1024 * 1024;
    let mut warmup_blocks = Vec::with_capacity(16);
    for _ in 0..16 {
        let blk = match engine.acquire_placed_buffer(reuse_block_bytes, Some(&recorder)) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Reuse pool warmup failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let fence =
            match engine.upload_buffer_async(&blk, 0, &upload_chunk[..4096], Some(&recorder)) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("Reuse warmup async upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
        warmup_blocks.push((blk, fence));
    }
    for (blk, fence) in warmup_blocks {
        if let Err(err) = engine.wait_fence(fence) {
            eprintln!("Fence wait failed: {err}");
            return ExitCode::FAILURE;
        }
        if let Err(err) = engine.retire_placed_buffer(blk, fence, Some(&recorder)) {
            eprintln!("Retire warmup block failed: {err}");
            return ExitCode::FAILURE;
        }
    }

    // Populate initial streaming cache before tick 0 so Phase 1 starts at steady-state load.
    if let Err(err) = sync_streaming_cache(
        &mut engine,
        &mut streaming_slabs,
        base_streaming_target,
        slab_bytes,
        128,
        &upload_chunk,
        &recorder,
    ) {
        eprintln!("Initial streaming cache warmup failed: {err}");
        return ExitCode::FAILURE;
    }

    let mut external_pressure: Option<ExternalVulkanPressure> = None;
    let mut samples = Vec::with_capacity(60);
    let soak_start = Instant::now();
    let mut entered_pressure = false;
    let mut recovery_tick: Option<usize> = None;
    let mut peak_used_mib = 0.0f64;
    let mut peak_external_mib = 0.0f64;
    let mut min_headroom_mib = f64::MAX;
    let mut peak_pressure = 0.0f32;
    let mut peak_d3d_used_bytes = 0u64;

    let vendor_align = engine.vendor_image_alignment();
    println!(
        "[m3] `{}` live budget={} MiB | base_streaming={} MiB | vendor_img_align={} B (effective={} B) | distinct_async_xfer={}",
        vk_dev.adapter_info().device_name,
        base_budget.budget_bytes / (1024 * 1024),
        base_streaming_target / (1024 * 1024),
        vendor_align.observed_alignment_bytes,
        vendor_align.effective_alignment_bytes,
        vk_dev.has_distinct_async_transfer_queue()
    );

    let max_ticks = 140usize;
    for tick in 0..max_ticks {
        let tick_start = Instant::now();
        engine.begin_frame();

        // Phase transitions
        if tick == 15 {
            match ExternalVulkanPressure::open_best_hardware() {
                Ok(ext) => external_pressure = Some(ext),
                Err(err) => {
                    eprintln!("ExternalVulkanPressure open failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        } else if tick == 40 {
            if let Some(ext) = external_pressure.as_mut() {
                ext.release_all();
            }
            external_pressure = None;
        }

        if (15..40).contains(&tick) {
            if let Some(ext) = external_pressure.as_mut() {
                if let Err(err) = ext.step_toward_utilization(
                    target_pressure_util,
                    external_step_bytes,
                    max_safe_total_util,
                    min_safe_headroom_ratio,
                    &|| vk_dev.query_memory_budget(),
                ) {
                    eprintln!("External pressure step failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }

        // Steady async transfer streaming & 4 KiB small-texture pool cycling each tick
        let cycle_blk = match engine.acquire_placed_buffer(reuse_block_bytes, Some(&recorder)) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Tick {tick} acquire_placed_buffer failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let mut cycle_pattern = vec![0u8; 4096];
        for (idx, b) in cycle_pattern.iter_mut().enumerate() {
            *b = ((tick + idx) & 0xFF) as u8;
        }
        let upload_fence =
            match engine.upload_buffer_async(&cycle_blk, 0, &cycle_pattern, Some(&recorder)) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("Tick {tick} async upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };

        let (small_tex, tex_fence) =
            match engine.alloc_and_upload_small_texture(32, 32, &small_tex_pixels, Some(&recorder))
            {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("Tick {tick} small texture upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
        small_tex_ring.push(small_tex.id);
        if small_tex_ring.len() > 8 {
            let old_id = small_tex_ring.remove(0);
            if let Err(err) = engine.free_small_texture(old_id, Some(&recorder)) {
                eprintln!("Tick {tick} free_small_texture failed: {err}");
                return ExitCode::FAILURE;
            }
        }

        if let Err(err) = engine.wait_fence(upload_fence.max(tex_fence)) {
            eprintln!("Tick {tick} timeline wait failed: {err}");
            return ExitCode::FAILURE;
        }

        // Verify HOST_CACHED readback integrity and 4 MiB per-frame cap enforcement
        if tick % 10 == 0 {
            match engine.readback_buffer_capped(&cycle_blk, 0, 4096, Some(&recorder)) {
                Ok(rb) if rb == cycle_pattern => {}
                Ok(_) => {
                    eprintln!("Tick {tick} HOST_CACHED readback payload mismatch");
                    return ExitCode::FAILURE;
                }
                Err(err) => {
                    eprintln!("Tick {tick} HOST_CACHED readback failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if tick == 5 {
            let oversized = match engine.acquire_placed_buffer(5 * 1024 * 1024, Some(&recorder)) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("Tick {tick} oversized block alloc failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let cap_err = engine
                .readback_buffer_capped(&oversized, 0, 5 * 1024 * 1024, Some(&recorder))
                .expect_err("5 MiB readback must hit 4 MiB cap");
            if cap_err.kind() != al_core::ErrorKind::BudgetExhausted {
                eprintln!("Unexpected readback cap error: {cap_err}");
                return ExitCode::FAILURE;
            }
            engine.destroy_placed_block_now(oversized, Some(&recorder));
        }

        if let Err(err) = engine.retire_placed_buffer(cycle_blk, upload_fence, Some(&recorder)) {
            eprintln!("Tick {tick} retire_placed_buffer failed: {err}");
            return ExitCode::FAILURE;
        }

        // Poll live VK_EXT_memory_budget & drive closed-loop AdaptiveVramController
        let live_budget = match vk_dev.query_memory_budget() {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Tick {tick} query_memory_budget failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        if let Some(Ok((_, d3d_used, _, _))) =
            d3d_dev.as_ref().map(|d| d.query_video_memory_details())
        {
            peak_d3d_used_bytes = peak_d3d_used_bytes.max(d3d_used);
        }

        let actuators = match ctrl.update(&live_budget) {
            Ok(a) => a,
            Err(err) => {
                eprintln!("Tick {tick} AdaptiveVramController update failed: {err}");
                return ExitCode::FAILURE;
            }
        };

        recorder.record_vram_budget_sample(
            live_budget.budget_bytes,
            live_budget.used_bytes,
            f64::from(actuators.throttle_factor),
            f64::from(actuators.reported_budget_clamp_ratio),
        );

        if let Err(err) = engine.apply_adaptive_actuators(&actuators, &live_budget, Some(&recorder))
        {
            eprintln!("Tick {tick} apply_adaptive_actuators failed: {err}");
            return ExitCode::FAILURE;
        }

        // Smoothly scale streaming cache footprint against LIVE budget (never a stale
        // startup snapshot) so a lower post-pressure OS/driver budget still yields clean
        // headroom for hysteresis recovery to Nominal.
        let live_nominal_total = ((live_budget.budget_bytes as f64) * 0.60) as u64;
        let live_nominal_streaming =
            (live_nominal_total.saturating_sub(base_budget.used_bytes) / slab_bytes).max(4)
                * slab_bytes;
        let mut desired_streaming = (((base_streaming_target.min(live_nominal_streaming) as f64)
            * f64::from(actuators.reported_budget_clamp_ratio))
            as u64
            / slab_bytes)
            .max(4)
            * slab_bytes;
        if tick >= 48
            && external_pressure.is_none()
            && actuators.pressure_level != PressureLevel::Nominal
            && live_budget.utilization_ratio() > 0.72
        {
            // Closed-loop trim when driver/OS overhead keeps utilization above the
            // exit band even after external pressure has been freed.
            let current_streaming = (streaming_slabs.len() as u64) * slab_bytes;
            let excess_bytes = live_budget
                .used_bytes
                .saturating_sub(((live_budget.budget_bytes as f64) * 0.62) as u64);
            let trimmed =
                (current_streaming.saturating_sub(excess_bytes) / slab_bytes).max(4) * slab_bytes;
            desired_streaming = desired_streaming.min(trimmed);
        }
        let max_step = if tick >= 40 { 8 } else { 4 };
        if let Err(err) = sync_streaming_cache(
            &mut engine,
            &mut streaming_slabs,
            desired_streaming,
            slab_bytes,
            max_step,
            &upload_chunk,
            &recorder,
        ) {
            eprintln!("Tick {tick} sync_streaming_cache failed: {err}");
            return ExitCode::FAILURE;
        }

        // Sample post-actuation live budget for accurate tick telemetry
        let post_budget = vk_dev.query_memory_budget().unwrap_or(live_budget);
        let ext_bytes = external_pressure
            .as_ref()
            .map_or(0, ExternalVulkanPressure::allocated_bytes);
        let al_bytes = post_budget.used_bytes.saturating_sub(ext_bytes);

        let budget_mib = post_budget.budget_bytes as f64 / (1024.0 * 1024.0);
        let used_mib = post_budget.used_bytes as f64 / (1024.0 * 1024.0);
        let ext_mib = ext_bytes as f64 / (1024.0 * 1024.0);
        let al_mib = al_bytes as f64 / (1024.0 * 1024.0);
        let headroom_mib = post_budget.headroom_bytes() as f64 / (1024.0 * 1024.0);

        peak_used_mib = peak_used_mib.max(used_mib);
        peak_external_mib = peak_external_mib.max(ext_mib);
        min_headroom_mib = min_headroom_mib.min(headroom_mib);
        peak_pressure = peak_pressure.max(actuators.throttle_factor);

        if actuators.pressure_level != PressureLevel::Nominal {
            entered_pressure = true;
        } else if entered_pressure && tick >= 40 && recovery_tick.is_none() {
            recovery_tick = Some(tick);
        }

        let tick_us = tick_start.elapsed().as_micros().max(1) as u64;
        let frame_ms = (tick_us as f64 / 1000.0).max(0.05);
        recorder.record_frame_sample(frame_ms, tick_us, tick_us, 2, 0);

        let stats = engine.stats();
        let time_ms = soak_start.elapsed().as_secs_f64() * 1000.0;
        if tick % 10 == 0
            || tick == 15
            || tick == 25
            || tick == 39
            || tick == 40
            || recovery_tick == Some(tick)
            || tick == 59
        {
            println!(
                "  [T{tick:02}] {:?} used={:.0}/{:.0} MiB ext={:.0} MiB headroom={:.0} MiB pressure={:.2} clamp={:.2} reuse_cap={:.1} MiB cached={:.1} MiB evict={}",
                actuators.pressure_level,
                used_mib,
                budget_mib,
                ext_mib,
                headroom_mib,
                actuators.throttle_factor,
                actuators.reported_budget_clamp_ratio,
                stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
                stats.reuse_pool_cached_bytes as f64 / (1024.0 * 1024.0),
                stats.reuse_pool_evictions
            );
        }

        samples.push(M3TickSample {
            tick,
            time_ms,
            frame_ms,
            budget_mib,
            al_workload_mib: al_mib,
            external_load_mib: ext_mib,
            used_mib,
            headroom_mib,
            raw_utilization: post_budget.utilization_ratio(),
            smoothed_utilization: actuators.smoothed_utilization,
            pressure_0_1: actuators.throttle_factor,
            reported_budget_clamp_ratio: actuators.reported_budget_clamp_ratio,
            reuse_cap_mib: stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
            reuse_cached_mib: stats.reuse_pool_cached_bytes as f64 / (1024.0 * 1024.0),
            reuse_evictions: stats.reuse_pool_evictions,
            tier: pressure_label(actuators.pressure_level),
        });

        // Finish at the standard 60 ticks once pressure escalation, recovery, and
        // reuse-pool restoration have completed; otherwise allow bounded extra ticks
        // (up to max_ticks) with brief wall-clock pacing so WDDM / amdgpu TTM drivers
        // can flush deferred frees and refresh VK_EXT_memory_budget.
        if tick >= 59
            && (!entered_pressure
                || (recovery_tick.is_some()
                    && stats.reuse_pool_cap_bytes == DEFAULT_REUSE_CACHE_CEILING_BYTES))
        {
            break;
        }
        if tick >= 40
            && entered_pressure
            && (recovery_tick.is_none()
                || stats.reuse_pool_cap_bytes < DEFAULT_REUSE_CACHE_CEILING_BYTES)
            && post_budget.utilization_ratio() > 0.74
        {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    }

    // Snapshot final streaming stats before freeing test working set
    let final_stats = engine.stats();
    for id in small_tex_ring.drain(..) {
        let _ = engine.free_small_texture(id, Some(&recorder));
    }
    for blk in streaming_slabs.drain(..) {
        engine.destroy_placed_block_now(blk, Some(&recorder));
    }
    drop(external_pressure);
    drop(engine);

    let last = samples.last().expect("60 samples recorded");
    if !entered_pressure || recovery_tick.is_none() {
        eprintln!(
            "FAIL: M3 soak did not observe both pressure escalation (entered={entered_pressure}) and recovery ({recovery_tick:?})"
        );
        return ExitCode::FAILURE;
    }
    if final_stats.reuse_pool_evictions == 0
        || final_stats.readback_cap_hits == 0
        || final_stats.reuse_pool_cap_bytes != DEFAULT_REUSE_CACHE_CEILING_BYTES
    {
        eprintln!(
            "FAIL: M3 soak invariants not met (evictions={}, rb_cap_hits={}, final_reuse_cap={})",
            final_stats.reuse_pool_evictions,
            final_stats.readback_cap_hits,
            final_stats.reuse_pool_cap_bytes
        );
        return ExitCode::FAILURE;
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
    let (d3d_budget_b, d3d_usage_b, _, _) = d3d_dev
        .as_ref()
        .and_then(|d| d.query_video_memory_details().ok())
        .unwrap_or((0, 0, 0, 0));

    let mut full_json = String::with_capacity(base_json.len() + 16384);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"trace_id\": \"m3-live-vram-pressure\",\n");
    let _ = writeln!(full_json, "  \"ticks\": {},", samples.len());
    full_json.push_str("  \"summary\": {\n");
    let _ = writeln!(
        full_json,
        "    \"simulated_budget_mib\": {:.2},",
        last.budget_mib
    );
    let _ = writeln!(
        full_json,
        "    \"live_budget_mib\": {:.2},",
        last.budget_mib
    );
    let _ = writeln!(full_json, "    \"peak_vram_mib\": {:.2},", peak_used_mib);
    let _ = writeln!(
        full_json,
        "    \"peak_external_load_mib\": {:.2},",
        peak_external_mib
    );
    let _ = writeln!(
        full_json,
        "    \"min_headroom_mib\": {:.2},",
        min_headroom_mib
    );
    let _ = writeln!(
        full_json,
        "    \"peak_pressure_0_1\": {:.4},",
        peak_pressure
    );
    let _ = writeln!(
        full_json,
        "    \"recovery_tick\": {},",
        recovery_tick.unwrap_or(59)
    );
    let _ = writeln!(
        full_json,
        "    \"final_reuse_cap_mib\": {:.2}",
        last.reuse_cap_mib
    );
    full_json.push_str("  },\n");

    full_json.push_str("  \"m3_streaming\": {\n");
    let _ = writeln!(
        full_json,
        "    \"distinct_async_transfer_queue\": {},",
        final_stats.has_distinct_async_transfer_queue
    );
    let _ = writeln!(
        full_json,
        "    \"timeline_fence_completed\": {},",
        final_stats.timeline_fence_completed
    );
    let _ = writeln!(
        full_json,
        "    \"upload_ring_rebar\": {},",
        final_stats.upload_ring_rebar
    );
    let _ = writeln!(
        full_json,
        "    \"readback_is_host_cached\": {},",
        final_stats.readback_is_host_cached
    );
    let _ = writeln!(
        full_json,
        "    \"async_upload_ops\": {},",
        final_stats.async_upload_ops
    );
    let _ = writeln!(
        full_json,
        "    \"async_upload_bytes\": {},",
        final_stats.async_upload_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_count\": {},",
        final_stats.small_tex_count
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_saved_alignment_bytes\": {},",
        final_stats.small_tex_saved_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"observed_vendor_alignment_bytes\": {},",
        final_stats.observed_vendor_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"effective_small_tex_alignment_bytes\": {},",
        final_stats.effective_small_tex_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_base_cap_bytes\": {},",
        DEFAULT_REUSE_CACHE_CEILING_BYTES
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_hits\": {},",
        final_stats.reuse_pool_hits
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_misses\": {},",
        final_stats.reuse_pool_misses
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_evictions\": {},",
        final_stats.reuse_pool_evictions
    );
    let _ = writeln!(
        full_json,
        "    \"readback_bytes_total\": {},",
        final_stats.readback_bytes_total
    );
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        final_stats.readback_cap_hits
    );
    let _ = writeln!(full_json, "    \"oom_errors\": 0,");
    let _ = writeln!(full_json, "    \"device_lost_errors\": 0");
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
        "      \"memory_budget_bytes\": {},",
        base_budget.budget_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"peak_memory_used_bytes\": {}",
        (peak_used_mib * 1024.0 * 1024.0) as u64
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {},", d3d_usage_b);
        let _ = writeln!(
            full_json,
            "      \"peak_memory_used_bytes\": {}",
            peak_d3d_used_bytes
        );
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": null\n");
    }
    full_json.push_str("  },\n");

    full_json.push_str("  \"samples\": [\n");
    for (idx, s) in samples.iter().enumerate() {
        let comma = if idx + 1 < samples.len() { "," } else { "" };
        let _ = writeln!(
            full_json,
            "    {{\"tick\":{},\"time_ms\":{:.2},\"frame_ms\":{:.3},\"budget_mib\":{:.2},\"al_workload_mib\":{:.2},\"external_load_mib\":{:.2},\"used_mib\":{:.2},\"headroom_mib\":{:.2},\"raw_utilization\":{:.4},\"smoothed_utilization\":{:.4},\"pressure_0_1\":{:.4},\"reported_budget_clamp_ratio\":{:.4},\"reuse_cap_mib\":{:.2},\"reuse_cached_mib\":{:.2},\"reuse_evictions\":{},\"tier\":\"{}\"}}{}",
            s.tick,
            s.time_ms,
            s.frame_ms,
            s.budget_mib,
            s.al_workload_mib,
            s.external_load_mib,
            s.used_mib,
            s.headroom_mib,
            s.raw_utilization,
            s.smoothed_utilization,
            s.pressure_0_1,
            s.reported_budget_clamp_ratio,
            s.reuse_cap_mib,
            s.reuse_cached_mib,
            s.reuse_evictions,
            s.tier,
            comma
        );
    }
    full_json.push_str("  ]\n");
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
        "[m3] PASS wrote live 60-tick trace to {} (rows_lost={}, peak={:.0}/{:.0} MiB, min_headroom={:.0} MiB, evictions={}, recovery=T{}, vendor_align={} B)",
        out_path.display(),
        snap.rows_lost,
        peak_used_mib,
        last.budget_mib,
        min_headroom_mib,
        final_stats.reuse_pool_evictions,
        recovery_tick.unwrap_or(59),
        final_stats.observed_vendor_alignment_bytes
    );
    ExitCode::SUCCESS
}

fn run_m4_rayquery_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-shader-rayquery-hardware",
        "AnotherLayer",
        "m4-g1-live",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.supports_hardware_ray_query() {
        eprintln!(
            "Active Vulkan GPU does not support VK_KHR_ray_query + VK_KHR_acceleration_structure"
        );
        return ExitCode::FAILURE;
    }
    // D3D12 is optional off Windows; this probe only needs Vulkan.
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("D3D12 unavailable, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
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
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    // 1. Compile RDNA2 -> IR -> SPIR-V 1.5 shaders (Wave32 target for NVIDIA RTX 4060 Ti)
    let alu_shader = match compile_m4_compute_alu_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 Compute ALU compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let rq_shader = match compile_m4_rayquery_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 RayQuery compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-shader] compiled `{}` ({} RDNA2 insns -> {} SPIR-V 1.5 words) & `{}` ({} RDNA2 insns -> {} SPIR-V 1.5 words, bvh64_lowered={}, wqm_lowered={})",
        alu_shader.name,
        alu_shader.rdna2_instruction_count,
        alu_shader.spirv.words.len(),
        rq_shader.name,
        rq_shader.rdna2_instruction_count,
        rq_shader.spirv.words.len(),
        rq_shader.ir_module.telemetry.bvh64_ops_lowered,
        rq_shader.ir_module.telemetry.wqm_ops_lowered,
    );

    // 2. Execute RDNA2-compiled Compute ALU shader on RTX 4060 Ti
    let alu_input: Vec<f32> = (0..64).map(|i| 1.0 + (i as f32) * 0.5).collect();
    alloc.begin_frame();
    let alu_res = match execute_rdna2_compute_alu(
        &vk_dev,
        &mut alloc,
        &alu_shader,
        &alu_input,
        Some(&recorder),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("RDNA2 Compute ALU GPU execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !alu_res.bit_exact_match {
        eprintln!("FAIL: RDNA2 Compute ALU output mismatch vs CPU reference!");
        return ExitCode::FAILURE;
    }
    println!(
        "[m4-alu] PASS `{}` 64x f32 bit-exact match in {} us fnv1a={} sha256={}",
        vk_dev.adapter_info().device_name,
        alu_res.exec_time_us,
        alu_res.fnv1a_64_hex,
        &alu_res.sha256_hex[..16]
    );

    // 3. Execute RDNA2 IMAGE_BVH64_INTERSECT_RAY -> OpRayQueryKHR on live BLAS + TLAS
    alloc.begin_frame();
    let rq_res =
        match execute_rdna2_rayquery_triangle(&vk_dev, &mut alloc, &rq_shader, Some(&recorder)) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("RDNA2 RayQuery GPU execution failed: {err}");
                return ExitCode::FAILURE;
            }
        };
    println!(
        "[m4-rt] PASS `{}` 64x64 RayQuery hits={}/{} SSIM={:.6} diff_px={}/4096 max_ch_diff={} blas={} B tlas={} B ser={} B ({} us) fnv1a={}",
        vk_dev.adapter_info().device_name,
        rq_res.gpu_hit_pixels,
        rq_res.ref_hit_pixels,
        rq_res.ssim,
        rq_res.diff_pixels,
        rq_res.max_channel_diff,
        rq_res.blas_size_bytes,
        rq_res.tlas_size_bytes,
        rq_res.serialized_blas_copied_bytes,
        rq_res.exec_time_us,
        rq_res.fnv1a_64_hex
    );
    if rq_res.ssim < 0.990 {
        eprintln!("FAIL: RayQuery SSIM {:.6} < 0.990", rq_res.ssim);
        return ExitCode::FAILURE;
    }
    if rq_res.serialized_blas_copied_bytes == 0
        || rq_res.serialized_blas_copied_bytes != rq_res.serialized_blas_queried_bytes
        || rq_res.serialized_header_size_bytes == 0
    {
        eprintln!(
            "FAIL: AS serialization mismatch (queried={}, copied={}, header={})",
            rq_res.serialized_blas_queried_bytes,
            rq_res.serialized_blas_copied_bytes,
            rq_res.serialized_header_size_bytes
        );
        return ExitCode::FAILURE;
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

    let mut full_json = String::with_capacity(base_json.len() + 4096);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m4_shader_rayquery\": {\n");
    let _ = writeln!(full_json, "    \"wave_target\": \"wave32\",");
    let _ = writeln!(
        full_json,
        "    \"alu_rdna2_instructions\": {},",
        alu_shader.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"alu_spirv_words\": {},",
        alu_shader.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"alu_bit_exact_match\": {},",
        alu_res.bit_exact_match
    );
    let _ = writeln!(
        full_json,
        "    \"alu_fnv1a_64\": \"{}\",",
        alu_res.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"alu_sha256\": \"{}\",", alu_res.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"alu_exec_time_us\": {},",
        alu_res.exec_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"rayquery_rdna2_instructions\": {},",
        rq_shader.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"rayquery_spirv_words\": {},",
        rq_shader.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"bvh64_ops_lowered\": {},",
        rq_shader.ir_module.telemetry.bvh64_ops_lowered
    );
    let _ = writeln!(
        full_json,
        "    \"ray_query_ops_emitted\": {},",
        rq_shader.ir_module.telemetry.ray_query_ops_emitted
    );
    let _ = writeln!(
        full_json,
        "    \"wqm_ops_lowered\": {},",
        rq_shader.ir_module.telemetry.wqm_ops_lowered
    );
    let _ = writeln!(
        full_json,
        "    \"wave64_ops_lowered\": {},",
        rq_shader.ir_module.telemetry.wave64_ops_lowered
    );
    let _ = writeln!(
        full_json,
        "    \"resolution\": \"{}x{}\",",
        rq_res.width, rq_res.height
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_hit_pixels\": {},",
        rq_res.gpu_hit_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"ref_hit_pixels\": {},",
        rq_res.ref_hit_pixels
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", rq_res.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", rq_res.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        rq_res.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        rq_res.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"gpu_sha256\": \"{}\",", rq_res.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_fnv1a_64\": \"{}\",",
        rq_res.ref_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\",",
        rq_res.ref_sha256_hex
    );
    let _ = writeln!(
        full_json,
        "    \"blas_size_bytes\": {},",
        rq_res.blas_size_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"tlas_size_bytes\": {},",
        rq_res.tlas_size_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"serialized_blas_queried_bytes\": {},",
        rq_res.serialized_blas_queried_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"serialized_blas_copied_bytes\": {},",
        rq_res.serialized_blas_copied_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"serialized_header_size_bytes\": {},",
        rq_res.serialized_header_size_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"rt_exec_time_us\": {}",
        rq_res.exec_time_us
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
        "      \"ray_query_supported\": {},",
        vk_dev.supports_hardware_ray_query()
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M4 hardware RayQuery telemetry to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

fn write_4k_run_json(out: &mut String, name: &str, r: &Parity4kRunResult, comma: &str) {
    let _ = writeln!(out, "    \"{name}\": {{");
    let _ = writeln!(out, "      \"rt_enabled\": {},", r.rt_enabled);
    let _ = writeln!(out, "      \"resolution\": \"{}x{}\",", r.width, r.height);
    let _ = writeln!(out, "      \"pixel_count\": {},", r.pixel_count);
    let _ = writeln!(out, "      \"gpu_hit_pixels\": {},", r.gpu_hit_pixels);
    let _ = writeln!(out, "      \"ref_hit_pixels\": {},", r.ref_hit_pixels);
    let _ = writeln!(out, "      \"ssim\": {:.6},", r.ssim);
    let _ = writeln!(out, "      \"diff_pixels\": {},", r.diff_pixels);
    let _ = writeln!(out, "      \"max_channel_diff\": {},", r.max_channel_diff);
    let _ = writeln!(out, "      \"gpu_fnv1a_64\": \"{}\",", r.fnv1a_64_hex);
    let _ = writeln!(out, "      \"gpu_sha256\": \"{}\",", r.sha256_hex);
    let _ = writeln!(out, "      \"ref_fnv1a_64\": \"{}\",", r.ref_fnv1a_64_hex);
    let _ = writeln!(out, "      \"ref_sha256\": \"{}\",", r.ref_sha256_hex);
    let _ = writeln!(out, "      \"gpu_exec_time_us\": {},", r.gpu_exec_time_us);
    let _ = writeln!(
        out,
        "      \"gpu_exec_time_ms\": {:.3},",
        r.gpu_exec_time_us as f64 / 1000.0
    );
    let _ = writeln!(
        out,
        "      \"total_wall_time_us\": {},",
        r.total_wall_time_us
    );
    let _ = writeln!(out, "      \"readback_chunks\": {},", r.readback_chunks);
    let _ = writeln!(
        out,
        "      \"readback_chunk_bytes\": {},",
        r.readback_chunk_bytes
    );
    let _ = writeln!(out, "      \"blas_size_bytes\": {},", r.blas_size_bytes);
    let _ = writeln!(out, "      \"tlas_size_bytes\": {},", r.tlas_size_bytes);
    let _ = writeln!(
        out,
        "      \"vram_used_before_bytes\": {},",
        r.vram_used_before_bytes
    );
    let _ = writeln!(
        out,
        "      \"vram_used_peak_bytes\": {},",
        r.vram_used_peak_bytes
    );
    let _ = writeln!(out, "      \"vram_budget_bytes\": {}", r.vram_budget_bytes);
    let _ = writeln!(out, "    }}{comma}");
}

fn run_m4_4k_parity_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-4k-parity-hardware",
        "AnotherLayer",
        "m4-g2-live",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.supports_hardware_ray_query() {
        eprintln!(
            "Active Vulkan GPU does not support VK_KHR_ray_query + VK_KHR_acceleration_structure"
        );
        return ExitCode::FAILURE;
    }
    // D3D12 is optional off Windows; this probe only needs Vulkan.
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("D3D12 unavailable, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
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
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    // 1. Live Display / HDR10 / VRR Swapchain Bridge Probe + Resize Lifecycle Verification
    let disp = probe_display_capabilities(Some(&vk_dev));
    let dxgi_allow_tearing = disp
        .dxgi_probe
        .as_ref()
        .is_some_and(|p| p.allow_tearing_supported);
    let dxgi_hdr_active = disp
        .dxgi_probe
        .as_ref()
        .is_some_and(|p| p.hdr_output_active);
    let dxgi_bpc = disp.dxgi_probe.as_ref().map_or(8, |p| p.bits_per_color);
    let dxgi_max_nits = disp
        .dxgi_probe
        .as_ref()
        .map_or(80.0, |p| p.max_luminance_nits);

    let mut swapchain = SwapchainBridge::new(
        SwapchainConfig {
            width: 1920,
            height: 1080,
            image_count: 3,
            preferred_format: SwapchainColorFormat::Hdr10St2084,
            preferred_present_mode: PresentMode::ImmediateAllowTearing,
            hdr_max_luminance_nits: dxgi_max_nits.max(1000.0),
        },
        disp.capabilities.clone(),
        Some(&recorder),
    )
    .expect("swapchain bridge initializes cleanly");

    let img_idx = swapchain.acquire_next_image(0).unwrap().unwrap();
    swapchain.present(img_idx, 1).unwrap();
    swapchain
        .resize(0, 0, Ok, Some(&recorder))
        .expect("0x0 minimized resize succeeds");
    assert_eq!(swapchain.state(), SwapchainState::Minimized);
    assert_eq!(swapchain.live_handle_count(), 0);
    swapchain
        .resize(M4_4K_WIDTH, M4_4K_HEIGHT, Ok, Some(&recorder))
        .expect("3840x2160 restore resize succeeds");
    assert_eq!(swapchain.state(), SwapchainState::Active);
    assert_eq!(swapchain.live_handle_count(), 3);

    println!(
        "[swapchain] dxgi_allow_tearing={} dxgi_hdr_active={} bpc={} max_nits={:.1} vk_khr_swapchain={} vk_ext_swapchain_colorspace={} vk_khr_surface={} active_fmt={} active_present={} resizes={}",
        dxgi_allow_tearing,
        dxgi_hdr_active,
        dxgi_bpc,
        dxgi_max_nits,
        disp.vk_khr_swapchain,
        disp.vk_ext_swapchain_colorspace,
        disp.vk_khr_surface,
        swapchain.active_format().as_str(),
        swapchain.active_present_mode().as_str(),
        swapchain.resize_count()
    );

    // 2. Dynamically compile 4K RT OFF & 4K RT ON shaders from RDNA2 bytecode via al-shader
    let rtoff_shader = match compile_m4_4k_rtoff_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 4K RT OFF compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let rton_shader = match compile_m4_4k_rton_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 4K RT ON compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-4k-shader] compiled `{}` ({} RDNA2 insns -> {} SPIR-V words) & `{}` ({} RDNA2 insns -> {} SPIR-V words, bvh64_lowered={})",
        rtoff_shader.name,
        rtoff_shader.rdna2_instruction_count,
        rtoff_shader.spirv.words.len(),
        rton_shader.name,
        rton_shader.rdna2_instruction_count,
        rton_shader.spirv.words.len(),
        rton_shader.ir_module.telemetry.bvh64_ops_lowered
    );

    // 3. Execute 4K RT OFF (3840x2160) on RTX 4060 Ti
    let rtoff_res =
        match execute_rdna2_4k_rtoff(&vk_dev, &mut alloc, &rtoff_shader, Some(&recorder)) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("4K RT OFF execution failed: {err}");
                return ExitCode::FAILURE;
            }
        };
    println!(
        "[m4-4k-rtoff] PASS {}x{} ({} px) hits={}/{} SSIM={:.6} diff_px={} max_ch={} gpu_ms={:.3} wall_ms={:.3} chunks={} ({} B/chunk) vram={}/{} MiB fnv1a={}",
        rtoff_res.width,
        rtoff_res.height,
        rtoff_res.pixel_count,
        rtoff_res.gpu_hit_pixels,
        rtoff_res.ref_hit_pixels,
        rtoff_res.ssim,
        rtoff_res.diff_pixels,
        rtoff_res.max_channel_diff,
        rtoff_res.gpu_exec_time_us as f64 / 1000.0,
        rtoff_res.total_wall_time_us as f64 / 1000.0,
        rtoff_res.readback_chunks,
        rtoff_res.readback_chunk_bytes,
        rtoff_res.vram_used_peak_bytes / (1024 * 1024),
        rtoff_res.vram_budget_bytes / (1024 * 1024),
        rtoff_res.fnv1a_64_hex
    );
    if rtoff_res.ssim < 0.990 {
        eprintln!("FAIL: 4K RT OFF SSIM {:.6} < 0.990", rtoff_res.ssim);
        return ExitCode::FAILURE;
    }

    // 4. Execute 4K RT ON (3840x2160, 8,294,400 hardware rays) on RTX 4060 Ti
    let rton_res = match execute_rdna2_4k_rton(&vk_dev, &mut alloc, &rton_shader, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("4K RT ON execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "[m4-4k-rton]  PASS {}x{} ({} rays) hits={}/{} SSIM={:.6} diff_px={} max_ch={} gpu_ms={:.3} wall_ms={:.3} chunks={} ({} B/chunk) blas={} B tlas={} B vram={}/{} MiB fnv1a={}",
        rton_res.width,
        rton_res.height,
        rton_res.pixel_count,
        rton_res.gpu_hit_pixels,
        rton_res.ref_hit_pixels,
        rton_res.ssim,
        rton_res.diff_pixels,
        rton_res.max_channel_diff,
        rton_res.gpu_exec_time_us as f64 / 1000.0,
        rton_res.total_wall_time_us as f64 / 1000.0,
        rton_res.readback_chunks,
        rton_res.readback_chunk_bytes,
        rton_res.blas_size_bytes,
        rton_res.tlas_size_bytes,
        rton_res.vram_used_peak_bytes / (1024 * 1024),
        rton_res.vram_budget_bytes / (1024 * 1024),
        rton_res.fnv1a_64_hex
    );
    if rton_res.ssim < 0.990 {
        eprintln!("FAIL: 4K RT ON SSIM {:.6} < 0.990", rton_res.ssim);
        return ExitCode::FAILURE;
    }
    if alloc.readback_cap_hits() != 0 {
        eprintln!(
            "FAIL: chunked 4K readback triggered {} cap hit(s)",
            alloc.readback_cap_hits()
        );
        return ExitCode::FAILURE;
    }

    // 5. Optional 960x540 downscaled PNG visual verification captures into scratch dir only.
    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let off_960 =
            downscale_rgba8_box_4x(&rtoff_res.framebuffer_rgba8, M4_4K_WIDTH, M4_4K_HEIGHT);
        let on_960 = downscale_rgba8_box_4x(&rton_res.framebuffer_rgba8, M4_4K_WIDTH, M4_4K_HEIGHT);
        let off_png = encode_png_rgba8(&off_960, M4_4K_WIDTH / 4, M4_4K_HEIGHT / 4);
        let on_png = encode_png_rgba8(&on_960, M4_4K_WIDTH / 4, M4_4K_HEIGHT / 4);

        let off_path = dir.join("al_m4_4k_rtoff.png");
        let on_path = dir.join("al_m4_4k_rton.png");
        if let Err(err) = fs::write(&off_path, &off_png) {
            eprintln!("Failed to write {}: {err}", off_path.display());
            return ExitCode::FAILURE;
        }
        if let Err(err) = fs::write(&on_path, &on_png) {
            eprintln!("Failed to write {}: {err}", on_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 960x540 visual captures: {} ({} B) and {} ({} B)",
            off_path.display(),
            off_png.len(),
            on_path.display(),
            on_png.len()
        );
    }

    swapchain.destroy(Ok).expect("swapchain teardown succeeds");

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

    let mut full_json = String::with_capacity(base_json.len() + 4096);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"swapchain_display_probe\": {\n");
    let _ = writeln!(
        full_json,
        "    \"dxgi_allow_tearing\": {dxgi_allow_tearing},"
    );
    let _ = writeln!(
        full_json,
        "    \"dxgi_hdr_output_active\": {dxgi_hdr_active},"
    );
    let _ = writeln!(full_json, "    \"dxgi_bits_per_color\": {dxgi_bpc},");
    let _ = writeln!(
        full_json,
        "    \"dxgi_max_luminance_nits\": {dxgi_max_nits:.2},"
    );
    let _ = writeln!(
        full_json,
        "    \"vk_khr_surface\": {},",
        disp.vk_khr_surface
    );
    let _ = writeln!(
        full_json,
        "    \"vk_khr_swapchain\": {},",
        disp.vk_khr_swapchain
    );
    let _ = writeln!(
        full_json,
        "    \"vk_ext_swapchain_colorspace\": {},",
        disp.vk_ext_swapchain_colorspace
    );
    let _ = writeln!(
        full_json,
        "    \"vk_ext_hdr_metadata\": {},",
        disp.vk_ext_hdr_metadata
    );
    let _ = writeln!(
        full_json,
        "    \"negotiated_format\": \"{}\",",
        swapchain.active_format().as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"negotiated_present_mode\": \"{}\",",
        swapchain.active_present_mode().as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"resize_transitions_tested\": {}",
        swapchain.resize_count()
    );
    full_json.push_str("  },\n");

    full_json.push_str("  \"m4_4k_parity\": {\n");
    let _ = writeln!(full_json, "    \"wave_target\": \"wave32\",");
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        alloc.readback_cap_hits()
    );
    write_4k_run_json(&mut full_json, "rt_off", &rtoff_res, ",");
    write_4k_run_json(&mut full_json, "rt_on", &rton_res, "");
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
        "      \"ray_query_supported\": {},",
        vk_dev.supports_hardware_ray_query()
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M4 4K RT OFF & RT ON hardware parity trace to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

fn run_m5_soak_and_abba_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m5-soak-abba-hardware",
        "AnotherLayer",
        "m5-soak-live",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet AnotherLayer baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let wsi_caps = probe_host_wsi(Some(&vk_dev));
    let vendor_profile = VendorDriverProfile::from_adapter(
        vk_dev.adapter_info().vendor_id,
        &vk_dev.adapter_info().device_name,
    );

    let mut engine = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(eng) => eng,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let base_budget = match vk_dev.query_memory_budget() {
        Ok(b) if b.is_valid() => b,
        Ok(_) => {
            eprintln!("VK_EXT_memory_budget reported zero budget");
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut ctrl = match AdaptiveVramController::new(AdaptiveBudgetConfig {
        ema_alpha: 0.30,
        enter_elevated_ratio: 0.82,
        exit_elevated_ratio: 0.74,
        enter_critical_ratio: 0.92,
        exit_critical_ratio: 0.85,
        hysteresis_dwell_frames: 8,
        min_reported_budget_scale: 0.65,
    }) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("AdaptiveVramController config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut watchdog = match MemoryGrowthWatchdog::new(WatchdogConfig::default()) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("MemoryGrowthWatchdog config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Scale-invariant proportional targets
    let slab_bytes: u64 = 64 * 1024 * 1024;
    let base_streaming_target =
        (((base_budget.budget_bytes as f64) * 0.60) as u64 / slab_bytes).max(4) * slab_bytes;
    let external_target_bytes =
        (((base_budget.budget_bytes as f64) * 0.27) as u64 / slab_bytes).max(2) * slab_bytes;
    let external_step_bytes: u64 = 256 * 1024 * 1024;
    let min_safe_headroom_bytes: u64 = 800 * 1024 * 1024;
    let max_safe_total_util = 0.885f64;

    let upload_chunk = vec![0x5Au8; 64 * 1024];
    let small_tex_pixels = vec![0x7Fu8; 32 * 32 * 4];
    let mut streaming_slabs: Vec<VulkanPlacedBlock> = Vec::new();
    let mut small_tex_ring: Vec<u64> = Vec::new();

    // Pre-populate 32 MiB bounded reuse pool (16 x 2 MiB real VkDeviceMemory slabs)
    let reuse_block_bytes: u64 = 2 * 1024 * 1024;
    let mut warmup_blocks = Vec::with_capacity(16);
    for _ in 0..16 {
        let blk = match engine.acquire_placed_buffer(reuse_block_bytes, Some(&recorder)) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Reuse pool warmup failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let fence =
            match engine.upload_buffer_async(&blk, 0, &upload_chunk[..4096], Some(&recorder)) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("Reuse warmup async upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
        warmup_blocks.push((blk, fence));
    }
    for (blk, fence) in warmup_blocks {
        if let Err(err) = engine.wait_fence(fence) {
            eprintln!("Fence wait failed: {err}");
            return ExitCode::FAILURE;
        }
        if let Err(err) = engine.retire_placed_buffer(blk, fence, Some(&recorder)) {
            eprintln!("Retire warmup block failed: {err}");
            return ExitCode::FAILURE;
        }
    }

    if let Err(err) = sync_streaming_cache(
        &mut engine,
        &mut streaming_slabs,
        base_streaming_target,
        slab_bytes,
        128,
        &upload_chunk,
        &recorder,
    ) {
        eprintln!("Initial streaming cache warmup failed: {err}");
        return ExitCode::FAILURE;
    }

    let mut external_pressure: Option<ExternalVulkanPressure> = None;
    let total_ticks = 180usize;
    let cycle_len = 60usize;
    let mut samples = Vec::with_capacity(total_ticks);
    let soak_start = Instant::now();

    let mut cycle_entered = [false; 3];
    let mut cycle_recovery_tick: [Option<usize>; 3] = [None, None, None];
    let mut steady_baseline_vram_mib: Vec<f64> = Vec::new();
    let mut peak_used_mib = 0.0f64;
    let mut peak_external_mib = 0.0f64;
    let mut min_headroom_mib = f64::MAX;
    let mut peak_pressure = 0.0f32;
    let mut peak_d3d_used_bytes = 0u64;

    println!(
        "[m5-soak] `{}` 180-tick 3-cycle soak | wsi={} | budget={} MiB | base_streaming={} MiB",
        vk_dev.adapter_info().device_name,
        wsi_caps.platform.as_str(),
        base_budget.budget_bytes / (1024 * 1024),
        base_streaming_target / (1024 * 1024),
    );

    for tick in 0..total_ticks {
        let tick_start = Instant::now();
        engine.begin_frame();

        let cycle_idx = tick / cycle_len;
        let phase_tick = tick % cycle_len;

        // 3 consecutive external-VRAM pressure & recovery cycles:
        // [0..10) baseline, [10..35) external pressure active, [35..60) full recovery
        if phase_tick == 10 {
            match ExternalVulkanPressure::open_best_hardware() {
                Ok(ext) => external_pressure = Some(ext),
                Err(err) => {
                    eprintln!("Cycle {cycle_idx} ExternalVulkanPressure open failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        } else if phase_tick == 35 {
            if let Some(ext) = external_pressure.as_mut() {
                ext.release_all();
            }
            external_pressure = None;
        }

        if (10..35).contains(&phase_tick) {
            if let Some(ext) = external_pressure.as_mut() {
                if let Err(err) = ext.step_toward_safe(
                    external_target_bytes,
                    external_step_bytes,
                    max_safe_total_util,
                    min_safe_headroom_bytes,
                    &|| vk_dev.query_memory_budget(),
                ) {
                    eprintln!("Tick {tick} external pressure step failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }

        // Steady async transfer streaming & 4 KiB small-texture pool cycling each tick
        let cycle_blk = match engine.acquire_placed_buffer(reuse_block_bytes, Some(&recorder)) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Tick {tick} acquire_placed_buffer failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let mut cycle_pattern = vec![0u8; 4096];
        for (idx, b) in cycle_pattern.iter_mut().enumerate() {
            *b = ((tick + idx) & 0xFF) as u8;
        }
        let upload_fence =
            match engine.upload_buffer_async(&cycle_blk, 0, &cycle_pattern, Some(&recorder)) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("Tick {tick} async upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };

        let (small_tex, tex_fence) =
            match engine.alloc_and_upload_small_texture(32, 32, &small_tex_pixels, Some(&recorder))
            {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("Tick {tick} small texture upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
        small_tex_ring.push(small_tex.id);
        if small_tex_ring.len() > 8 {
            let old_id = small_tex_ring.remove(0);
            if let Err(err) = engine.free_small_texture(old_id, Some(&recorder)) {
                eprintln!("Tick {tick} free_small_texture failed: {err}");
                return ExitCode::FAILURE;
            }
        }

        if let Err(err) = engine.wait_fence(upload_fence.max(tex_fence)) {
            eprintln!("Tick {tick} timeline wait failed: {err}");
            return ExitCode::FAILURE;
        }

        if tick % 15 == 0 {
            match engine.readback_buffer_capped(&cycle_blk, 0, 4096, Some(&recorder)) {
                Ok(rb) if rb == cycle_pattern => {}
                Ok(_) => {
                    eprintln!("Tick {tick} HOST_CACHED readback payload mismatch");
                    return ExitCode::FAILURE;
                }
                Err(err) => {
                    eprintln!("Tick {tick} HOST_CACHED readback failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if tick == 5 {
            let oversized = match engine.acquire_placed_buffer(5 * 1024 * 1024, Some(&recorder)) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("Tick {tick} oversized block alloc failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let cap_err = engine
                .readback_buffer_capped(&oversized, 0, 5 * 1024 * 1024, Some(&recorder))
                .expect_err("5 MiB readback must hit 4 MiB cap");
            if cap_err.kind() != al_core::ErrorKind::BudgetExhausted {
                eprintln!("Unexpected readback cap error: {cap_err}");
                return ExitCode::FAILURE;
            }
            engine.destroy_placed_block_now(oversized, Some(&recorder));
        }

        if let Err(err) = engine.retire_placed_buffer(cycle_blk, upload_fence, Some(&recorder)) {
            eprintln!("Tick {tick} retire_placed_buffer failed: {err}");
            return ExitCode::FAILURE;
        }

        let live_budget = match vk_dev.query_memory_budget() {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Tick {tick} query_memory_budget failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        if let Ok((_, d3d_used, _, _)) = d3d_dev.query_video_memory_details() {
            peak_d3d_used_bytes = peak_d3d_used_bytes.max(d3d_used);
        }

        let actuators = match ctrl.update(&live_budget) {
            Ok(a) => a,
            Err(err) => {
                eprintln!("Tick {tick} AdaptiveVramController update failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        recorder.record_vram_budget_sample(
            live_budget.budget_bytes,
            live_budget.used_bytes,
            f64::from(actuators.throttle_factor),
            f64::from(actuators.reported_budget_clamp_ratio),
        );

        if let Err(err) = engine.apply_adaptive_actuators(&actuators, &live_budget, Some(&recorder))
        {
            eprintln!("Tick {tick} apply_adaptive_actuators failed: {err}");
            return ExitCode::FAILURE;
        }

        let desired_streaming = (((base_streaming_target as f64)
            * f64::from(actuators.reported_budget_clamp_ratio))
            as u64
            / slab_bytes)
            .max(4)
            * slab_bytes;
        let max_step = if phase_tick >= 35 { 8 } else { 4 };
        if let Err(err) = sync_streaming_cache(
            &mut engine,
            &mut streaming_slabs,
            desired_streaming,
            slab_bytes,
            max_step,
            &upload_chunk,
            &recorder,
        ) {
            eprintln!("Tick {tick} sync_streaming_cache failed: {err}");
            return ExitCode::FAILURE;
        }

        let post_budget = vk_dev.query_memory_budget().unwrap_or(live_budget);
        let ext_bytes = external_pressure
            .as_ref()
            .map_or(0, ExternalVulkanPressure::allocated_bytes);
        let al_bytes = post_budget.used_bytes.saturating_sub(ext_bytes);
        let stats = engine.stats();

        // Feed live MemoryGrowthWatchdog across 10s-cadence soak ticks (30-min virtual span)
        let active_allocs =
            (streaming_slabs.len() + small_tex_ring.len() + stats.reuse_pool_cached_blocks) as u64;
        if let Err(err) = watchdog.record_sample(
            MemorySample {
                timestamp_ms: (tick as f64) * 10_000.0,
                vram_used_bytes: post_budget.used_bytes,
                vram_budget_bytes: post_budget.budget_bytes,
                ram_working_set_bytes: (small_tex_ring.len() as u64) * 4096 + 16 * 1024 * 1024,
                active_allocations: active_allocs,
                reuse_cache_bytes: stats.reuse_pool_cached_bytes,
            },
            Some(&recorder),
        ) {
            eprintln!("Tick {tick} watchdog record_sample failed: {err}");
            return ExitCode::FAILURE;
        }

        let budget_mib = post_budget.budget_bytes as f64 / (1024.0 * 1024.0);
        let used_mib = post_budget.used_bytes as f64 / (1024.0 * 1024.0);
        let ext_mib = ext_bytes as f64 / (1024.0 * 1024.0);
        let al_mib = al_bytes as f64 / (1024.0 * 1024.0);
        let headroom_mib = post_budget.headroom_bytes() as f64 / (1024.0 * 1024.0);

        peak_used_mib = peak_used_mib.max(used_mib);
        peak_external_mib = peak_external_mib.max(ext_mib);
        min_headroom_mib = min_headroom_mib.min(headroom_mib);
        peak_pressure = peak_pressure.max(actuators.throttle_factor);

        if actuators.pressure_level != PressureLevel::Nominal {
            cycle_entered[cycle_idx] = true;
        } else if cycle_entered[cycle_idx]
            && phase_tick >= 35
            && cycle_recovery_tick[cycle_idx].is_none()
            && stats.reuse_pool_cap_bytes == DEFAULT_REUSE_CACHE_CEILING_BYTES
        {
            cycle_recovery_tick[cycle_idx] = Some(tick);
        }

        if ext_bytes == 0 && !(10..50).contains(&phase_tick) {
            steady_baseline_vram_mib.push(al_mib);
        }

        let tick_us = tick_start.elapsed().as_micros().max(1) as u64;
        let frame_ms = (tick_us as f64 / 1000.0).max(0.05);
        recorder.record_frame_sample(frame_ms, tick_us, tick_us, 2, 0);

        if phase_tick == 0
            || phase_tick == 25
            || cycle_recovery_tick[cycle_idx] == Some(tick)
            || tick == total_ticks - 1
        {
            println!(
                "  [C{}/T{:03}] {:?} used={:.0}/{:.0} MiB ext={:.0} MiB headroom={:.0} MiB reuse_cap={:.1} MiB watchdog={:?} ({:+.2} MiB/min)",
                cycle_idx + 1,
                tick,
                actuators.pressure_level,
                used_mib,
                budget_mib,
                ext_mib,
                headroom_mib,
                stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
                watchdog.status().verdict,
                watchdog.status().slope_mib_per_min
            );
        }

        samples.push(M3TickSample {
            tick,
            time_ms: soak_start.elapsed().as_secs_f64() * 1000.0,
            frame_ms,
            budget_mib,
            al_workload_mib: al_mib,
            external_load_mib: ext_mib,
            used_mib,
            headroom_mib,
            raw_utilization: post_budget.utilization_ratio(),
            smoothed_utilization: actuators.smoothed_utilization,
            pressure_0_1: actuators.throttle_factor,
            reported_budget_clamp_ratio: actuators.reported_budget_clamp_ratio,
            reuse_cap_mib: stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
            reuse_cached_mib: stats.reuse_pool_cached_bytes as f64 / (1024.0 * 1024.0),
            reuse_evictions: stats.reuse_pool_evictions,
            tier: pressure_label(actuators.pressure_level),
        });
    }

    let soak_stats = engine.stats();
    let watchdog_status = watchdog.status();
    for id in small_tex_ring.drain(..) {
        let _ = engine.free_small_texture(id, Some(&recorder));
    }
    for blk in streaming_slabs.drain(..) {
        engine.destroy_placed_block_now(blk, Some(&recorder));
    }
    drop(external_pressure);

    let recovery_cycles_completed = cycle_recovery_tick.iter().filter(|r| r.is_some()).count();
    if recovery_cycles_completed != 3 {
        eprintln!(
            "FAIL: M5 soak completed {recovery_cycles_completed}/3 recovery cycles ({cycle_recovery_tick:?})"
        );
        return ExitCode::FAILURE;
    }
    if watchdog.alerts_emitted() != 0 || watchdog_status.verdict != WatchdogVerdict::Healthy {
        eprintln!(
            "FAIL: M5 soak triggered MemoryGrowthWatchdog ({:?}, alerts={})",
            watchdog_status.verdict,
            watchdog.alerts_emitted()
        );
        return ExitCode::FAILURE;
    }

    // Compute end-of-cycle steady-state baseline drift slope (MiB/min across 30-min virtual window)
    let steady_baseline_slope_mib_per_min = if steady_baseline_vram_mib.len() >= 2 {
        let first = steady_baseline_vram_mib[0];
        let last_b = *steady_baseline_vram_mib.last().unwrap_or(&first);
        (last_b - first) / 30.0
    } else {
        0.0
    };

    // Part B: Real N=3 paired A-B-B-A GPU benchmark on RTX 4060 Ti:
    // Variant A = unpooled 64 KiB individual VkDeviceMemory allocations
    // Variant B = 4 KiB small-texture sub-allocator pool with vendor alignment guard
    let tex_batch_count = 64usize;
    let abba_pixels = vec![0xA5u8; 32 * 32 * 4];
    let shared_ctx = std::cell::RefCell::new((
        engine,
        Vec::<AbbaPairObservation>::with_capacity(3),
        [0.0f64; 4],
    ));

    let timing_cfg = AbbaConfig {
        benchmark_id: "small-tex-pool-timing".to_owned(),
        metric_name: "batch_wall_ms".to_owned(),
        metric_unit: "ms".to_owned(),
        label_a: "unpooled_64kib_alignment".to_owned(),
        label_b: "pooled_4kib_suballoc".to_owned(),
        pairs_n: 3,
        lower_is_better: true,
        min_effect_pct: 1.5,
        min_snr_over_iqr: 1.25,
    };

    let timing_abba = match run_abba_benchmark(
        timing_cfg,
        |pair_idx, slot| {
            let mut ctx = shared_ctx.borrow_mut();
            let t0 = Instant::now();
            let mut handles = Vec::with_capacity(tex_batch_count);
            for _ in 0..tex_batch_count {
                handles.push(
                    ctx.0
                        .alloc_and_upload_unpooled_texture(32, 32, &abba_pixels)?,
                );
            }
            let total_bytes: u64 = handles.iter().map(|(h, _)| h.allocated_bytes).sum();
            for (h, f) in handles {
                ctx.0.free_unpooled_texture(h, f)?;
            }
            let ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.01);
            let slot_pos = if slot == 0 { 0 } else { 3 };
            ctx.2[slot_pos] = total_bytes as f64;
            if slot == 1 {
                let obs = AbbaPairObservation {
                    pair_index: pair_idx,
                    a1: ctx.2[0],
                    b1: ctx.2[1],
                    b2: ctx.2[2],
                    a2: ctx.2[3],
                };
                ctx.1.push(obs);
            }
            Ok(ms)
        },
        |_pair_idx, slot| {
            let mut ctx = shared_ctx.borrow_mut();
            let t0 = Instant::now();
            let mut handles = Vec::with_capacity(tex_batch_count);
            for _ in 0..tex_batch_count {
                handles.push(ctx.0.alloc_and_upload_small_texture(
                    32,
                    32,
                    &abba_pixels,
                    Some(&recorder),
                )?);
            }
            let total_bytes: u64 = handles.iter().map(|(h, _)| h.aligned_bytes).sum();
            for (h, _) in handles {
                ctx.0.free_small_texture(h.id, Some(&recorder))?;
            }
            let ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.01);
            let slot_pos = if slot == 0 { 1 } else { 2 };
            ctx.2[slot_pos] = total_bytes as f64;
            Ok(ms)
        },
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("Paired ABBA timing benchmark failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let (engine, vram_pairs, _) = shared_ctx.into_inner();
    let vram_cfg = AbbaConfig {
        benchmark_id: "small-tex-pool-vram".to_owned(),
        metric_name: "aligned_vram_bytes".to_owned(),
        metric_unit: "bytes".to_owned(),
        label_a: "unpooled_64kib_alignment".to_owned(),
        label_b: "pooled_4kib_suballoc".to_owned(),
        pairs_n: 3,
        lower_is_better: true,
        min_effect_pct: 5.0,
        min_snr_over_iqr: 1.25,
    };
    let vram_abba = match evaluate_abba_pairs(vram_cfg, &vram_pairs) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("Paired ABBA VRAM evaluation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_info = vk_dev.adapter_info();
    let d3d_info = d3d_dev.adapter_info();
    let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
    let (d3d_budget_b, d3d_usage_b, _, _) =
        d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));

    let orvia_abba_json = match vram_abba.to_orvia_knowledge_json(
        "m5-soak-abba-hardware",
        "m5-soak-live",
        std::env::consts::OS,
        std::env::consts::ARCH,
        &vk_info.device_name,
    ) {
        Ok(j) => j,
        Err(err) => {
            eprintln!("ABBA OrviaKnowledge export failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    drop(engine);

    println!(
        "[m5-abba] N=3 paired ABBA (64 x 32x32 RGBA8): vram {:.0} -> {:.0} B ({:+.2}%, verdict={}) | time {:.3} -> {:.3} ms (IQR {:.3} vs {:.3} ms, {:+.2}%, verdict={})",
        vram_abba.baseline_a.median,
        vram_abba.candidate_b.median,
        vram_abba.relative_delta_pct,
        vram_abba.verdict.as_str(),
        timing_abba.baseline_a.median,
        timing_abba.candidate_b.median,
        timing_abba.baseline_a.iqr,
        timing_abba.candidate_b.iqr,
        timing_abba.relative_delta_pct,
        timing_abba.verdict.as_str(),
    );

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

    let last = samples.last().expect("180 samples recorded");
    let mut full_json = String::with_capacity(base_json.len() + 24_576);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"trace_id\": \"m5-soak-abba-hardware\",\n");
    full_json.push_str("  \"ticks\": 180,\n");
    full_json.push_str("  \"m5_soak\": {\n");
    let _ = writeln!(
        full_json,
        "    \"recovery_cycles_completed\": {recovery_cycles_completed},"
    );
    let _ = writeln!(full_json, "    \"recovery_cycles_target\": 3,");
    let _ = writeln!(
        full_json,
        "    \"cycle_recovery_ticks\": [{}, {}, {}],",
        cycle_recovery_tick[0].unwrap_or(59),
        cycle_recovery_tick[1].unwrap_or(119),
        cycle_recovery_tick[2].unwrap_or(179)
    );
    let _ = writeln!(
        full_json,
        "    \"live_budget_mib\": {:.2},",
        last.budget_mib
    );
    let _ = writeln!(full_json, "    \"peak_vram_mib\": {:.2},", peak_used_mib);
    let _ = writeln!(
        full_json,
        "    \"peak_external_load_mib\": {:.2},",
        peak_external_mib
    );
    let _ = writeln!(
        full_json,
        "    \"min_headroom_mib\": {:.2},",
        min_headroom_mib
    );
    let _ = writeln!(
        full_json,
        "    \"peak_pressure_0_1\": {:.4},",
        peak_pressure
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_verdict\": \"{}\",",
        watchdog_status.verdict.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_alerts_emitted\": {},",
        watchdog.alerts_emitted()
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_tail_slope_mib_per_min\": {:.4},",
        watchdog_status.slope_mib_per_min
    );
    let _ = writeln!(
        full_json,
        "    \"steady_state_baseline_slope_mib_per_min\": {:.4},",
        steady_baseline_slope_mib_per_min
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_evictions\": {},",
        soak_stats.reuse_pool_evictions
    );
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        soak_stats.readback_cap_hits
    );
    let _ = writeln!(full_json, "    \"oom_errors\": 0,");
    let _ = writeln!(full_json, "    \"device_lost_errors\": 0");
    full_json.push_str("  },\n");

    full_json.push_str("  \"abba_benchmark\": {\n");
    let _ = writeln!(full_json, "    \"pairs_n\": {},", timing_abba.pairs_n);
    let _ = writeln!(full_json, "    \"textures_per_run\": {tex_batch_count},");
    let _ = writeln!(
        full_json,
        "    \"vram_unpooled_64kib_median_bytes\": {:.2},",
        vram_abba.baseline_a.median
    );
    let _ = writeln!(
        full_json,
        "    \"vram_pooled_4kib_median_bytes\": {:.2},",
        vram_abba.candidate_b.median
    );
    let _ = writeln!(
        full_json,
        "    \"vram_delta_pct\": {:.4},",
        vram_abba.relative_delta_pct
    );
    let _ = writeln!(
        full_json,
        "    \"vram_verdict\": \"{}\",",
        vram_abba.verdict.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"time_unpooled_median_ms\": {:.4},",
        timing_abba.baseline_a.median
    );
    let _ = writeln!(
        full_json,
        "    \"time_unpooled_iqr_ms\": {:.4},",
        timing_abba.baseline_a.iqr
    );
    let _ = writeln!(
        full_json,
        "    \"time_pooled_median_ms\": {:.4},",
        timing_abba.candidate_b.median
    );
    let _ = writeln!(
        full_json,
        "    \"time_pooled_iqr_ms\": {:.4},",
        timing_abba.candidate_b.iqr
    );
    let _ = writeln!(
        full_json,
        "    \"time_delta_pct\": {:.4},",
        timing_abba.relative_delta_pct
    );
    let _ = writeln!(
        full_json,
        "    \"time_verdict\": \"{}\",",
        timing_abba.verdict.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"orvia_knowledge_vram\": {}",
        orvia_abba_json.trim_end()
    );
    full_json.push_str("  },\n");

    full_json.push_str("  \"wsi_probe\": {\n");
    let _ = writeln!(
        full_json,
        "    \"platform\": \"{}\",",
        wsi_caps.platform.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"vendor_small_tex_min_align_bytes\": {},",
        vendor_profile.min_small_texture_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_colorspace_enabled\": {},",
        wsi_caps.swapchain_colorspace_enabled
    );
    let _ = writeln!(
        full_json,
        "    \"hdr_metadata_enabled\": {}",
        wsi_caps.hdr_metadata_enabled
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
        "      \"memory_budget_bytes\": {}",
        base_budget.budget_bytes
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
        "      \"memory_budget_bytes\": {},",
        d3d_budget_b
    );
    let _ = writeln!(full_json, "      \"memory_used_bytes\": {},", d3d_usage_b);
    let _ = writeln!(
        full_json,
        "      \"peak_memory_used_bytes\": {}",
        peak_d3d_used_bytes
    );
    full_json.push_str("    }\n");
    full_json.push_str("  },\n");

    full_json.push_str("  \"samples\": [\n");
    for (idx, s) in samples.iter().enumerate() {
        let comma = if idx + 1 < samples.len() { "," } else { "" };
        let _ = writeln!(
            full_json,
            "    {{\"tick\":{},\"time_ms\":{:.2},\"frame_ms\":{:.3},\"budget_mib\":{:.2},\"al_workload_mib\":{:.2},\"external_load_mib\":{:.2},\"used_mib\":{:.2},\"headroom_mib\":{:.2},\"raw_utilization\":{:.4},\"smoothed_utilization\":{:.4},\"pressure_0_1\":{:.4},\"reported_budget_clamp_ratio\":{:.4},\"reuse_cap_mib\":{:.2},\"reuse_cached_mib\":{:.2},\"reuse_evictions\":{},\"tier\":\"{}\"}}{}",
            s.tick,
            s.time_ms,
            s.frame_ms,
            s.budget_mib,
            s.al_workload_mib,
            s.external_load_mib,
            s.used_mib,
            s.headroom_mib,
            s.raw_utilization,
            s.smoothed_utilization,
            s.pressure_0_1,
            s.reported_budget_clamp_ratio,
            s.reuse_cap_mib,
            s.reuse_cached_mib,
            s.reuse_evictions,
            s.tier,
            comma
        );
    }
    full_json.push_str("  ]\n");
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
        "[m5-soak] PASS wrote 180-tick 3-cycle soak + N=3 ABBA trace to {} (rows_lost={}, recoveries=3/3, watchdog={:?}, steady_slope={:+.4} MiB/min)",
        out_path.display(),
        snap.rows_lost,
        watchdog_status.verdict,
        steady_baseline_slope_mib_per_min
    );
    ExitCode::SUCCESS
}

fn run_m4_shader_expanded_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-shader-expanded-hardware",
        "AnotherLayer",
        "m4-expanded-live",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    // D3D12 is optional off Windows; this probe only needs Vulkan.
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("D3D12 unavailable, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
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
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let mut streaming = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(eng) => eng,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let compiled = match compile_m4_expanded_tex_branch_shader(WaveTarget::Wave32, Some(&recorder))
    {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Expanded RDNA2 shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-expanded] compiled `{}` ({} RDNA2 insns -> {} SPIR-V 1.5 words, blocks={}, cfg_merges={}, image_samples={})",
        compiled.name,
        compiled.rdna2_instruction_count,
        compiled.spirv.words.len(),
        compiled.ir_module.blocks.len(),
        compiled.ir_module.telemetry.cfg_merges_inserted,
        compiled.ir_module.telemetry.image_sample_ops,
    );

    alloc.begin_frame();
    let run_res = match execute_rdna2_expanded_tex_branch(
        &vk_dev,
        &mut streaming,
        &mut alloc,
        &compiled,
        Some(&recorder),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("Expanded RDNA2 shader GPU execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-expanded] PASS `{}` 64x64 (32x32 4KiB-pooled tex, saved={} B) then={} else={} SSIM={:.6} diff_px={}/4096 max_ch_diff={} ({} us) fnv1a={}",
        vk_dev.adapter_info().device_name,
        run_res.small_tex_saved_alignment_bytes,
        run_res.then_branch_pixels,
        run_res.else_branch_pixels,
        run_res.ssim,
        run_res.diff_pixels,
        run_res.max_channel_diff,
        run_res.exec_time_us,
        run_res.fnv1a_64_hex
    );

    if run_res.diff_pixels != 0 || (run_res.ssim - 1.0).abs() > 1e-6 {
        eprintln!(
            "FAIL: expanded shader pixel mismatch: diff_pixels={} ssim={:.6}",
            run_res.diff_pixels, run_res.ssim
        );
        return ExitCode::FAILURE;
    }

    drop(streaming);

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

    let mut full_json = String::with_capacity(base_json.len() + 3072);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m4_shader_expanded\": {\n");
    let _ = writeln!(full_json, "    \"wave_target\": \"wave32\",");
    let _ = writeln!(
        full_json,
        "    \"rdna2_instructions\": {},",
        compiled.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"spirv_words\": {},",
        compiled.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"ir_blocks\": {},",
        compiled.ir_module.blocks.len()
    );
    let _ = writeln!(
        full_json,
        "    \"cfg_merges_inserted\": {},",
        compiled.ir_module.telemetry.cfg_merges_inserted
    );
    let _ = writeln!(
        full_json,
        "    \"selection_merge_count\": {},",
        compiled.spirv.validation.selection_merge_count
    );
    let _ = writeln!(
        full_json,
        "    \"image_sample_ops\": {},",
        compiled.ir_module.telemetry.image_sample_ops
    );
    let _ = writeln!(
        full_json,
        "    \"wqm_ops_lowered\": {},",
        compiled.ir_module.telemetry.wqm_ops_lowered
    );
    let _ = writeln!(
        full_json,
        "    \"resolution\": \"{}x{}\",",
        run_res.width, run_res.height
    );
    let _ = writeln!(
        full_json,
        "    \"texture_resolution\": \"{}x{}\",",
        run_res.texture_width, run_res.texture_height
    );
    let _ = writeln!(
        full_json,
        "    \"then_branch_pixels\": {},",
        run_res.then_branch_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"else_branch_pixels\": {},",
        run_res.else_branch_pixels
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", run_res.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", run_res.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        run_res.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        run_res.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"gpu_sha256\": \"{}\",", run_res.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_fnv1a_64\": \"{}\",",
        run_res.ref_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\",",
        run_res.ref_sha256_hex
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_aligned_bytes\": {},",
        run_res.small_tex_aligned_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_saved_alignment_bytes\": {},",
        run_res.small_tex_saved_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"observed_vendor_alignment_bytes\": {},",
        run_res.observed_vendor_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"effective_small_tex_alignment_bytes\": {},",
        run_res.effective_small_tex_alignment_bytes
    );
    let _ = writeln!(full_json, "    \"exec_time_us\": {}", run_res.exec_time_us);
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
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M4 expanded shader hardware telemetry to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

/// `--wsi-probe`: host WSI session/extension inspection plus a scripted rapid-resize smoke run.
/// Needs no display server; with no Vulkan device it falls back to the headless path.
fn run_wsi_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "wsi-probe",
        "AnotherLayer",
        "wsi-probe-live",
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

    let env_or_unset = |k: &str| env::var(k).unwrap_or_default();
    let session = (
        env_or_unset("XDG_SESSION_TYPE"),
        env_or_unset("WAYLAND_DISPLAY"),
        env_or_unset("DISPLAY"),
    );
    println!(
        "[wsi] session: XDG_SESSION_TYPE=`{}` WAYLAND_DISPLAY=`{}` DISPLAY=`{}` hint={:?}",
        session.0,
        session.1,
        session.2,
        detect_host_session_hint()
    );

    let vk_dev = VulkanDevice::new_best_hardware(Some(&recorder)).ok();
    let inst_exts = enumerate_vulkan_instance_extensions().unwrap_or_default();
    let wsi_exts: Vec<&String> = inst_exts
        .iter()
        .filter(|e| {
            e.contains("surface") || e.contains("swapchain_colorspace") || e.contains("display")
        })
        .collect();
    println!("[wsi] host Vulkan WSI instance extensions: {wsi_exts:?}");

    let host = probe_host_wsi(vk_dev.as_ref());
    println!(
        "[wsi] negotiated platform={} fallback_used={} instance={:?} device={:?}",
        host.platform.as_str(),
        host.fallback_used,
        host.instance_extensions,
        host.device_extensions
    );

    // Headless CI fallback: no extensions and no display must negotiate `Headless`.
    let headless = negotiate_wsi_extensions(&[], false, false, WsiSessionHint::Headless);
    let mut ok = headless.platform == WsiPlatform::Headless;
    println!("[wsi] headless fallback negotiates headless: {ok}");

    let profile = match vk_dev.as_ref() {
        Some(dev) => {
            let info = dev.adapter_info();
            VendorDriverProfile::from_adapter(info.vendor_id, &info.device_name)
        }
        None => VendorDriverProfile::from_adapter(0, "headless"),
    };

    let mut platforms = vec![host.platform];
    if host.platform != WsiPlatform::Headless {
        platforms.push(WsiPlatform::Headless);
    }
    let mut runs = String::new();
    for platform in platforms {
        for scale_milli in [1250u32, 1500] {
            let report = match run_resize_smoke(platform, profile, scale_milli, Some(&recorder)) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!(
                        "[wsi] resize smoke error on {} @{scale_milli}: {err}",
                        platform.as_str()
                    );
                    return ExitCode::FAILURE;
                }
            };
            let passed = report.passed();
            ok &= passed;
            println!(
                "[wsi] resize {} scale={:.2}x: {} ({} recreates, {} swapchain resizes, final physical {}x{})",
                platform.as_str(),
                f64::from(scale_milli) / 1000.0,
                if passed { "PASS" } else { "FAIL" },
                report.recreate_count,
                report.swapchain_resizes,
                report.final_physical_extent.0,
                report.final_physical_extent.1
            );
            for (name, check_ok) in report.checks.iter().filter(|(_, c)| !*c) {
                eprintln!("[wsi]   FAILED check: {name} ({check_ok})");
            }
            if !runs.is_empty() {
                runs.push_str(",\n");
            }
            let _ = write!(
                runs,
                "    {{\"platform\": \"{}\", \"scale_milli\": {}, \"passed\": {}, \"recreate_count\": {}, \"swapchain_resizes\": {}, \"final_physical_width\": {}, \"final_physical_height\": {}}}",
                platform.as_str(),
                scale_milli,
                passed,
                report.recreate_count,
                report.swapchain_resizes,
                report.final_physical_extent.0,
                report.final_physical_extent.1
            );
        }
    }

    let snap = recorder.snapshot(64);
    ok &= snap.is_lossless();
    let ext_json = |list: &[&str]| {
        list.iter()
            .map(|e| format!("\"{}\"", escape_json(e)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let host_ext_json = wsi_exts
        .iter()
        .map(|e| format!("\"{}\"", escape_json(e)))
        .collect::<Vec<_>>()
        .join(", ");
    let json = format!(
        "{{\n  \"trace_id\": \"wsi-probe\",\n  \"passed\": {ok},\n  \"rows_lost\": {},\n  \"session\": {{\"xdg_session_type\": \"{}\", \"wayland_display\": \"{}\", \"display\": \"{}\"}},\n  \"host_wsi_instance_extensions\": [{host_ext_json}],\n  \"negotiated\": {{\"platform\": \"{}\", \"fallback_used\": {}, \"instance_extensions\": [{}], \"device_extensions\": [{}]}},\n  \"headless_fallback_ok\": {},\n  \"resize_runs\": [\n{runs}\n  ]\n}}\n",
        snap.rows_lost,
        escape_json(&session.0),
        escape_json(&session.1),
        escape_json(&session.2),
        host.platform.as_str(),
        host.fallback_used,
        ext_json(&host.instance_extensions),
        ext_json(&host.device_extensions),
        headless.platform == WsiPlatform::Headless,
    );
    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }
    println!(
        "[wsi] {} wrote {} (rows_lost={})",
        if ok { "PASS" } else { "FAIL" },
        out_path.display(),
        snap.rows_lost
    );
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// `--m4-valu-parity`: runs the RDNA2 `v_rsq_f32` / `v_sqrt_f32` / `v_min_f32` / `v_max_f32`
/// kernel on the GPU and compares with the pure-Rust reference within `VALU_MAX_ULP`.
/// Vulkan-only; needs no D3D12 device.
fn run_m4_valu_parity_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-valu-parity-hardware",
        "AnotherLayer",
        "m4-valu-live",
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
    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let compiled = match compile_m4_valu_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 VALU shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let inputs: Vec<f32> = (0..64).map(|i| 0.25 + (i as f32) * 0.5).collect();
    alloc.begin_frame();
    let run = match execute_rdna2_valu(&vk_dev, &mut alloc, &compiled, &inputs, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("RDNA2 VALU GPU execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "[m4-valu] {} `{}` {} f32s | max_ulp={} (limit {}) bit_exact={}/{} ({} us) sha256={}",
        if run.within_tolerance { "PASS" } else { "FAIL" },
        vk_dev.adapter_info().device_name,
        run.element_count,
        run.max_ulp_diff,
        VALU_MAX_ULP,
        run.bit_exact_elements,
        run.element_count,
        run.exec_time_us,
        run.sha256_hex
    );
    let snap = recorder.snapshot(64);
    if !run.within_tolerance || !snap.is_lossless() {
        eprintln!(
            "FAIL: VALU parity max_ulp={} rows_lost={}",
            run.max_ulp_diff, snap.rows_lost
        );
        return ExitCode::FAILURE;
    }
    let info = vk_dev.adapter_info();
    let json = format!(
        "{{\n  \"trace_id\": \"m4-valu-parity-hardware\",\n  \"rows_lost\": {},\n  \"m4_valu_parity\": {{\n    \"element_count\": {},\n    \"max_ulp_diff\": {},\n    \"max_ulp_limit\": {},\n    \"bit_exact_elements\": {},\n    \"gpu_sha256\": \"{}\",\n    \"exec_time_us\": {}\n  }},\n  \"hardware_probe\": {{\n    \"vulkan\": {{\"device_name\": \"{}\", \"vendor_id\": \"0x{:04x}\", \"api_version\": \"{}\"}}\n  }}\n}}\n",
        snap.rows_lost,
        run.element_count,
        run.max_ulp_diff,
        VALU_MAX_ULP,
        run.bit_exact_elements,
        run.sha256_hex,
        run.exec_time_us,
        escape_json(&info.device_name),
        info.vendor_id,
        info.api_version_string()
    );
    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }
    println!(
        "[trace] wrote M4 VALU parity telemetry to {} (rows_lost={})",
        out_path.display(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

/// `--m4-pkrtz-parity`: runs the RDNA2 `v_cvt_pkrtz_f16_f32` kernel (integer round-toward-zero
/// lowering) on the GPU over edge-case inputs and checks every packed word against an
/// independent reference. Vulkan-only; needs no D3D12 device.
fn run_m4_pkrtz_parity_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-pkrtz-parity-hardware",
        "AnotherLayer",
        "m4-pkrtz-live",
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
    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let compiled = match compile_m4_pkrtz_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 pkrtz shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    // 64 inputs: exact halves, round-down cases, half denormals / underflow, overflow, Inf, NaN, +-0.
    let mut inputs: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        1.0015,
        -1.0015,
        1.000_976_6,
        65504.0,
        65519.0,
        65520.0,
        65535.0,
        65536.0,
        1.0e9,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        2f32.powi(-14),
        2f32.powi(-15),
        2f32.powi(-24),
        2f32.powi(-24) * 1.9,
        2f32.powi(-25),
        2f32.powi(-30),
        std::f32::consts::PI,
        0.333_333_34,
        123.456,
    ];
    while inputs.len() < 64 {
        let i = inputs.len() as f32;
        inputs.push((i * 0.731_f32).sin() * 10f32.powi((inputs.len() % 9) as i32 - 4));
    }
    alloc.begin_frame();
    let run = match execute_rdna2_pkrtz(&vk_dev, &mut alloc, &compiled, &inputs, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("RDNA2 pkrtz GPU execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let pass = run.mismatched_words == 0 && run.element_count == inputs.len();
    println!(
        "[m4-pkrtz] {} `{}` {} words | mismatched={} ({} us) sha256={}",
        if pass { "PASS" } else { "FAIL" },
        vk_dev.adapter_info().device_name,
        run.element_count,
        run.mismatched_words,
        run.exec_time_us,
        run.sha256_hex
    );
    if !pass {
        for (i, ((g, r), x)) in run
            .gpu_words
            .iter()
            .zip(run.cpu_words.iter())
            .zip(inputs.iter())
            .enumerate()
        {
            if !pkrtz_words_match(*g, *r) {
                eprintln!("  [{i}] x={x:e} gpu=0x{g:08x} ref=0x{r:08x}");
            }
        }
        return ExitCode::FAILURE;
    }
    let snap = recorder.snapshot(64);
    if !snap.is_lossless() {
        eprintln!("FAIL: rows_lost={}", snap.rows_lost);
        return ExitCode::FAILURE;
    }
    let info = vk_dev.adapter_info();
    let json = format!(
        "{{\n  \"trace_id\": \"m4-pkrtz-parity-hardware\",\n  \"rows_lost\": {},\n  \"m4_pkrtz_parity\": {{\n    \"element_count\": {},\n    \"mismatched_words\": {},\n    \"gpu_sha256\": \"{}\",\n    \"exec_time_us\": {}\n  }},\n  \"hardware_probe\": {{\n    \"vulkan\": {{\"device_name\": \"{}\", \"vendor_id\": \"0x{:04x}\", \"api_version\": \"{}\"}}\n  }}\n}}\n",
        snap.rows_lost,
        run.element_count,
        run.mismatched_words,
        run.sha256_hex,
        run.exec_time_us,
        escape_json(&info.device_name),
        info.vendor_id,
        info.api_version_string()
    );
    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }
    println!(
        "[trace] wrote M4 pkrtz parity telemetry to {} (rows_lost={})",
        out_path.display(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m4_shader_loops_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-shader-loops-hardware",
        "AnotherLayer",
        "m4-loops-live",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    // D3D12 is optional off Windows; the loop probe only needs Vulkan.
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("D3D12 unavailable, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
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
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let compiled = match compile_m4_compute_loop_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 loop shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-loops] compiled `{}` ({} RDNA2 insns -> {} SPIR-V 1.5 words, blocks={}, loop_merge_count={})",
        compiled.name,
        compiled.rdna2_instruction_count,
        compiled.spirv.words.len(),
        compiled.ir_module.blocks.len(),
        compiled.spirv.validation.loop_merge_count
    );

    let inputs: Vec<f32> = (0..64).map(|idx| (idx as f32) * 0.25 + 0.5).collect();
    alloc.begin_frame();
    let run_res = match execute_rdna2_compute_loop(
        &vk_dev,
        &mut alloc,
        &compiled,
        &inputs,
        M4_LOOP_ITERATIONS,
        Some(&recorder),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("RDNA2 OpLoopMerge shader GPU execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let sha256_match = run_res.gpu_sha256_hex == run_res.ref_sha256_hex;
    println!(
        "[m4-loops] PASS `{}` {} threads x {} iters | diff_elements={} bit_exact={} sha256_match={} ({} us) sha256={}",
        vk_dev.adapter_info().device_name,
        run_res.element_count,
        run_res.iterations,
        run_res.diff_elements,
        run_res.bit_exact_match,
        sha256_match,
        run_res.exec_time_us,
        run_res.gpu_sha256_hex
    );

    if run_res.diff_elements != 0 || !run_res.bit_exact_match || !sha256_match {
        eprintln!(
            "FAIL: RDNA2 OpLoopMerge mismatch: diff_elements={} gpu_sha256={} ref_sha256={}",
            run_res.diff_elements, run_res.gpu_sha256_hex, run_res.ref_sha256_hex
        );
        return ExitCode::FAILURE;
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

    let mut full_json = String::with_capacity(base_json.len() + 3072);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m4_shader_loops\": {\n");
    let _ = writeln!(full_json, "    \"wave_target\": \"wave32\",");
    let _ = writeln!(
        full_json,
        "    \"rdna2_instructions\": {},",
        compiled.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"spirv_words\": {},",
        compiled.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"ir_blocks\": {},",
        compiled.ir_module.blocks.len()
    );
    let _ = writeln!(
        full_json,
        "    \"loop_merge_count\": {},",
        compiled.spirv.validation.loop_merge_count
    );
    let _ = writeln!(
        full_json,
        "    \"cfg_merges_inserted\": {},",
        compiled.ir_module.telemetry.cfg_merges_inserted
    );
    let _ = writeln!(
        full_json,
        "    \"element_count\": {},",
        run_res.element_count
    );
    let _ = writeln!(full_json, "    \"iterations\": {},", run_res.iterations);
    let _ = writeln!(
        full_json,
        "    \"diff_elements\": {},",
        run_res.diff_elements
    );
    let _ = writeln!(
        full_json,
        "    \"bit_exact_match\": {},",
        run_res.bit_exact_match
    );
    let _ = writeln!(full_json, "    \"sha256_match\": {sha256_match},");
    let _ = writeln!(
        full_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        run_res.gpu_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_sha256\": \"{}\",",
        run_res.gpu_sha256_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_fnv1a_64\": \"{}\",",
        run_res.ref_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\",",
        run_res.ref_sha256_hex
    );
    let _ = writeln!(full_json, "    \"exec_time_us\": {}", run_res.exec_time_us);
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
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M4 OpLoopMerge hardware telemetry to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

fn run_m4_shader_cache_ubo_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-shader-cache-ubo-hardware",
        "AnotherLayer",
        "m4-shader-cache-ubo-live",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    // D3D12 is optional off Windows so Linux/AMD users can run --m4-shader-cache-ubo directly.
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("D3D12 unavailable, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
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
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let vk_info = vk_dev.adapter_info().clone();
    let cache_dir =
        std::env::temp_dir().join(format!("al_live_shader_cache_probe_{}", std::process::id()));
    let _ = fs::remove_dir_all(&cache_dir);
    let cache = match LocalShaderCache::new(&cache_dir) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("LocalShaderCache init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let rdna2_words = build_rdna2_ubo_compute_program();
    let bindings = m4_ubo_compute_bindings();
    let key_input = ShaderCacheKeyInput {
        rdna2_words: &rdna2_words,
        stage: ShaderStage::Compute,
        wave_target: WaveTarget::Wave32,
        workgroup_size: [64, 1, 1],
        bindings: &bindings,
        stage_inputs: &[],
        compiler_version: DEFAULT_COMPILER_VERSION,
        device_vendor_id: vk_info.vendor_id,
        device_id: vk_info.device_id,
        driver_version: vk_info.driver_version,
    };

    // 1. Cold compile (miss + atomic write)
    let cold = match cache.load_or_compile("m4_rdna2_ubo_compute", &key_input, Some(&recorder)) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("Cold UBO shader compile failed: {err}");
            let _ = fs::remove_dir_all(&cache_dir);
            return ExitCode::FAILURE;
        }
    };
    // 2. Warm reload (cache hit + SHA-256 verify)
    let warm = match cache.load_or_compile("m4_rdna2_ubo_compute", &key_input, Some(&recorder)) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("Warm UBO shader reload failed: {err}");
            let _ = fs::remove_dir_all(&cache_dir);
            return ExitCode::FAILURE;
        }
    };
    // 3. Corrupt cache entry recovery (flip byte on disk -> auto-evict + clean recompile)
    if let Ok(mut raw) = fs::read(&cold.entry_path) {
        let flip_idx = raw.len().saturating_sub(40);
        raw[flip_idx] ^= 0x5A;
        if let Err(err) = fs::write(&cold.entry_path, &raw) {
            eprintln!(
                "Failed injecting test corruption into {}: {err}",
                cold.entry_path.display()
            );
            let _ = fs::remove_dir_all(&cache_dir);
            return ExitCode::FAILURE;
        }
    }
    let recovered = match cache.load_or_compile("m4_rdna2_ubo_compute", &key_input, Some(&recorder))
    {
        Ok(a) => a,
        Err(err) => {
            eprintln!("Corrupt cache recovery failed: {err}");
            let _ = fs::remove_dir_all(&cache_dir);
            return ExitCode::FAILURE;
        }
    };
    // 4. Post-recovery warm reload & fresh-instance steady-state disk reload
    let warm_post = match cache.load_or_compile("m4_rdna2_ubo_compute", &key_input, Some(&recorder))
    {
        Ok(a) => a,
        Err(err) => {
            eprintln!("Post-recovery warm reload failed: {err}");
            let _ = fs::remove_dir_all(&cache_dir);
            return ExitCode::FAILURE;
        }
    };
    let fresh_cache = match LocalShaderCache::new(&cache_dir) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("Fresh LocalShaderCache open failed: {err}");
            let _ = fs::remove_dir_all(&cache_dir);
            return ExitCode::FAILURE;
        }
    };
    let steady_warm =
        match fresh_cache.load_or_compile("m4_rdna2_ubo_compute", &key_input, Some(&recorder)) {
            Ok(a) => a,
            Err(err) => {
                eprintln!("Steady-state warm disk reload failed: {err}");
                let _ = fs::remove_dir_all(&cache_dir);
                return ExitCode::FAILURE;
            }
        };

    let sha256_cache_match = !cold.cache_hit
        && warm.cache_hit
        && !recovered.cache_hit
        && recovered.evicted_corrupt
        && warm_post.cache_hit
        && steady_warm.cache_hit
        && warm.spirv_sha256_hex == cold.spirv_sha256_hex
        && recovered.spirv_sha256_hex == cold.spirv_sha256_hex
        && steady_warm.spirv_sha256_hex == cold.spirv_sha256_hex
        && warm.spirv_words == cold.spirv_words
        && recovered.spirv_words == cold.spirv_words
        && steady_warm.spirv_words == cold.spirv_words;

    let mut cache_stats = cache.stats();
    let fresh_stats = fresh_cache.stats();
    cache_stats.cache_hits += fresh_stats.cache_hits;
    cache_stats.compile_time_saved_us = cache_stats
        .compile_time_saved_us
        .saturating_add(fresh_stats.compile_time_saved_us);
    let speedup_x = (cold.elapsed_us as f64) / (steady_warm.elapsed_us.max(1) as f64);

    println!(
        "[m4-cache-ubo] `{}` ({} RDNA2 insns -> {} SPIR-V 1.5 words) | cold={} us first_disk_warm={} us steady_warm={} us ({:.2}x) | hits={} misses={} corrupt_evictions={} saved={} us | sha256={}",
        vk_info.device_name,
        cold.rdna2_instruction_count,
        cold.spirv_words.len(),
        cold.elapsed_us,
        warm.elapsed_us,
        steady_warm.elapsed_us,
        speedup_x,
        cache_stats.cache_hits,
        cache_stats.cache_misses,
        cache_stats.corrupt_evictions,
        cache_stats.compile_time_saved_us,
        cold.spirv_sha256_hex
    );

    if !sha256_cache_match {
        eprintln!("FAIL: LocalShaderCache roundtrip / corruption recovery invariant failed");
        let _ = fs::remove_dir_all(&cache_dir);
        return ExitCode::FAILURE;
    }

    let inputs: Vec<f32> = (0..64).map(|idx| (idx as f32) * 0.25 - 4.0).collect();
    let ubo_set_0: [[f32; 4]; 4] = [
        [2.0, 0.5, 1.5, 0.0],
        [0.25, 0.0, 0.0, 0.0],
        [0.0; 4],
        [0.0; 4],
    ];
    let ubo_set_1: [[f32; 4]; 4] = [
        [-0.75, 3.25, 2.0, 0.0],
        [-1.5, 0.0, 0.0, 0.0],
        [0.0; 4],
        [0.0; 4],
    ];

    alloc.begin_frame();
    let run_res = match execute_rdna2_ubo_compute(
        &vk_dev,
        &mut alloc,
        &warm_post.spirv_words,
        &inputs,
        &[&ubo_set_0, &ubo_set_1],
        Some(&recorder),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("RDNA2 SMEM UBO GPU execution failed: {err}");
            let _ = fs::remove_dir_all(&cache_dir);
            return ExitCode::FAILURE;
        }
    };

    let _ = fs::remove_dir_all(&cache_dir);

    for p in &run_res.passes {
        println!(
            "[m4-ubo-pass-{}] PASS `{}` {} f32s | diff_elements={} bit_exact={} sha256_match={} ({} us) sha256={}",
            p.param_set_index,
            vk_info.device_name,
            p.element_count,
            p.diff_elements,
            p.bit_exact_match,
            p.sha256_match,
            p.dispatch_time_us,
            p.gpu_sha256_hex
        );
    }

    if run_res.total_diff_elements != 0 || !run_res.all_bit_exact || !run_res.all_sha256_match {
        eprintln!(
            "FAIL: RDNA2 UBO compute mismatch: diff_elements={} bit_exact={} sha256_match={}",
            run_res.total_diff_elements, run_res.all_bit_exact, run_res.all_sha256_match
        );
        return ExitCode::FAILURE;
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

    let mut full_json = String::with_capacity(base_json.len() + 4096);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m4_shader_cache_ubo\": {\n");
    let _ = writeln!(full_json, "    \"wave_target\": \"wave32\",");
    let _ = writeln!(
        full_json,
        "    \"rdna2_instructions\": {},",
        cold.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"spirv_words\": {},",
        cold.spirv_words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"uses_uniform_buffers\": {},",
        cold.validation.uses_uniform_buffers
    );
    let _ = writeln!(full_json, "    \"cold_compile_us\": {},", cold.elapsed_us);
    let _ = writeln!(
        full_json,
        "    \"first_disk_warm_load_us\": {},",
        warm.elapsed_us
    );
    let _ = writeln!(
        full_json,
        "    \"warm_load_us\": {},",
        steady_warm.elapsed_us
    );
    let _ = writeln!(full_json, "    \"speedup_x\": {:.2},", speedup_x);
    let _ = writeln!(full_json, "    \"cache_hits\": {},", cache_stats.cache_hits);
    let _ = writeln!(
        full_json,
        "    \"cache_misses\": {},",
        cache_stats.cache_misses
    );
    let _ = writeln!(
        full_json,
        "    \"corrupt_evictions\": {},",
        cache_stats.corrupt_evictions
    );
    let _ = writeln!(
        full_json,
        "    \"compile_time_saved_us\": {},",
        cache_stats.compile_time_saved_us
    );
    let _ = writeln!(
        full_json,
        "    \"spirv_sha256\": \"{}\",",
        cold.spirv_sha256_hex
    );
    let _ = writeln!(
        full_json,
        "    \"cache_sha256_match\": {sha256_cache_match},"
    );
    let _ = writeln!(
        full_json,
        "    \"diff_elements\": {},",
        run_res.total_diff_elements
    );
    let _ = writeln!(full_json, "    \"bit_exact\": {},", run_res.all_bit_exact);
    let _ = writeln!(
        full_json,
        "    \"sha256_match\": {},",
        run_res.all_sha256_match
    );
    let _ = writeln!(
        full_json,
        "    \"ubo_param_sets\": {},",
        run_res.passes.len()
    );
    full_json.push_str("    \"ubo_passes\": [\n");
    for (idx, p) in run_res.passes.iter().enumerate() {
        full_json.push_str("      {\n");
        let _ = writeln!(
            full_json,
            "        \"param_set_index\": {},",
            p.param_set_index
        );
        let _ = writeln!(full_json, "        \"element_count\": {},", p.element_count);
        let _ = writeln!(full_json, "        \"diff_elements\": {},", p.diff_elements);
        let _ = writeln!(
            full_json,
            "        \"bit_exact_match\": {},",
            p.bit_exact_match
        );
        let _ = writeln!(full_json, "        \"sha256_match\": {},", p.sha256_match);
        let _ = writeln!(
            full_json,
            "        \"gpu_fnv1a_64\": \"{}\",",
            p.gpu_fnv1a_64_hex
        );
        let _ = writeln!(
            full_json,
            "        \"gpu_sha256\": \"{}\",",
            p.gpu_sha256_hex
        );
        let _ = writeln!(
            full_json,
            "        \"ref_sha256\": \"{}\",",
            p.ref_sha256_hex
        );
        let _ = writeln!(
            full_json,
            "        \"dispatch_time_us\": {}",
            p.dispatch_time_us
        );
        if idx + 1 < run_res.passes.len() {
            full_json.push_str("      },\n");
        } else {
            full_json.push_str("      }\n");
        }
    }
    full_json.push_str("    ],\n");
    full_json.push_str("    \"exec_time_us\": ");
    let _ = writeln!(full_json, "{}", run_res.exec_time_us);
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
        "      \"driver_version\": {},",
        vk_info.driver_version
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M4 shader cache + UBO hardware telemetry to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

fn run_m5_render_graph_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m5-render-graph-hardware",
        "AnotherLayer",
        "m5-render-graph-live",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    // D3D12 is optional off Windows; this probe only needs Vulkan.
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("D3D12 unavailable, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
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
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let mut streaming = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let cmp_shader =
        match compile_m5_indirect_args_compute_shader(WaveTarget::Wave32, Some(&recorder)) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("M5 indirect-args compute shader compilation failed: {err}");
                return ExitCode::FAILURE;
            }
        };
    let shadow_vs = match compile_m5_shadow_depth_vertex_shader(WaveTarget::Wave32, Some(&recorder))
    {
        Ok(s) => s,
        Err(err) => {
            eprintln!("M5 shadow depth vertex shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let main_vs = match compile_m4_3d_vertex_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("M5 main 3D vertex shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let main_fs = match compile_m5_shadow_lit_fragment_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("M5 shadow-lit fragment shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let m5_shaders = M5RenderGraphShaders {
        compute_indirect: &cmp_shader,
        shadow_vert: &shadow_vs,
        main_vert: &main_vs,
        main_frag: &main_fs,
    };
    let run_res = match execute_m5_render_graph(
        &vk_dev,
        &mut streaming,
        &mut alloc,
        &m5_shaders,
        Some(&recorder),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M5 render graph execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m5-render-graph] PASS `{}` {}x{} (shadow {}x{}) | passes={} barriers={}->{} (coalesced={}) | indirect_draws={} | SSIM={:.6} diff_px={} max_ch={} inversions={} | shadow_px={} lit_px={} luma={:.1} vs {:.1} ({:.2}x contrast) | chunks={} gpu_us={} wall_us={}",
        vk_dev.adapter_info().device_name,
        run_res.width,
        run_res.height,
        run_res.shadow_map_size,
        run_res.shadow_map_size,
        run_res.pass_count,
        run_res.raw_barriers,
        run_res.emitted_barriers,
        run_res.coalesced_barriers,
        run_res.indirect_draw_count,
        run_res.ssim,
        run_res.diff_pixels,
        run_res.max_channel_diff,
        run_res.depth_occlusion_inversions,
        run_res.shadowed_pixel_count,
        run_res.lit_ground_pixel_count,
        run_res.shadowed_mean_luma,
        run_res.lit_ground_mean_luma,
        run_res.shadow_contrast_ratio,
        run_res.readback_chunks,
        run_res.gpu_exec_time_us,
        run_res.total_wall_time_us,
    );

    if run_res.ssim < 0.995
        || run_res.depth_occlusion_inversions != 0
        || run_res.shadowed_pixel_count < 5000
        || run_res.shadow_contrast_ratio < 2.5
        || alloc.readback_cap_hits() != 0
    {
        eprintln!(
            "FAIL: M5 render graph parity/shadow check failed (SSIM={:.6}, inversions={}, shadow_px={}, contrast={:.2}x, cap_hits={})",
            run_res.ssim,
            run_res.depth_occlusion_inversions,
            run_res.shadowed_pixel_count,
            run_res.shadow_contrast_ratio,
            alloc.readback_cap_hits()
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&run_res.framebuffer_rgba8, M4_3D_WIDTH, M4_3D_HEIGHT);
        let png_path = dir.join("m5_render_graph_shadow_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M5 shadow render-graph PNG: {} ({} B)",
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
    let mut full_json = String::with_capacity(base_json.len() + 3072);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m5_render_graph\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", run_res.width);
    let _ = writeln!(full_json, "    \"height\": {},", run_res.height);
    let _ = writeln!(
        full_json,
        "    \"shadow_map_size\": {},",
        run_res.shadow_map_size
    );
    let _ = writeln!(full_json, "    \"pass_count\": {},", run_res.pass_count);
    let _ = writeln!(full_json, "    \"raw_barriers\": {},", run_res.raw_barriers);
    let _ = writeln!(
        full_json,
        "    \"emitted_barriers\": {},",
        run_res.emitted_barriers
    );
    let _ = writeln!(
        full_json,
        "    \"coalesced_barriers\": {},",
        run_res.coalesced_barriers
    );
    let _ = writeln!(
        full_json,
        "    \"indirect_draw_count\": {},",
        run_res.indirect_draw_count
    );
    let _ = writeln!(
        full_json,
        "    \"ground_index_count\": {},",
        run_res.indirect_args_verified[0].index_count
    );
    let _ = writeln!(
        full_json,
        "    \"occluder_index_count\": {},",
        run_res.indirect_args_verified[1].index_count
    );
    let _ = writeln!(
        full_json,
        "    \"covered_pixels\": {},",
        run_res.covered_pixels
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", run_res.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", run_res.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        run_res.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        run_res.depth_occlusion_inversions
    );
    let _ = writeln!(
        full_json,
        "    \"shadowed_pixel_count\": {},",
        run_res.shadowed_pixel_count
    );
    let _ = writeln!(
        full_json,
        "    \"lit_ground_pixel_count\": {},",
        run_res.lit_ground_pixel_count
    );
    let _ = writeln!(
        full_json,
        "    \"shadowed_mean_luma\": {:.3},",
        run_res.shadowed_mean_luma
    );
    let _ = writeln!(
        full_json,
        "    \"lit_ground_mean_luma\": {:.3},",
        run_res.lit_ground_mean_luma
    );
    let _ = writeln!(
        full_json,
        "    \"shadow_contrast_ratio\": {:.3},",
        run_res.shadow_contrast_ratio
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunks\": {},",
        run_res.readback_chunks
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunk_bytes\": {},",
        run_res.readback_chunk_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        alloc.readback_cap_hits()
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_exec_time_us\": {},",
        run_res.gpu_exec_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        run_res.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        run_res.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"gpu_sha256\": \"{}\",", run_res.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_fnv1a_64\": \"{}\",",
        run_res.ref_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\"",
        run_res.ref_sha256_hex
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
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M5 render-graph hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m5_pso_matrix_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m5-pso-matrix-hardware",
        "AnotherLayer",
        "m5-pso-matrix-live",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    // Vulkan-only path: D3D12 probe is strictly optional so Linux contributors can run directly.
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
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
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let mut streaming = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vert_shader = match compile_m4_3d_vertex_shader(WaveTarget::Wave32, None) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("M5 PSO matrix vertex shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let frag_shader = match compile_m4_3d_fragment_shader(WaveTarget::Wave32, None) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("M5 PSO matrix fragment shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let run_res = match execute_m5_pso_blend_matrix(
        &vk_dev,
        &mut streaming,
        &mut alloc,
        &vert_shader,
        &frag_shader,
        M5_PSO_MATRIX_FRAMES,
        Some(&recorder),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M5 PSO matrix execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m5-pso-matrix] PASS `{}` {}x{} x {} frames | PSO misses={} hits={} ({:.2}%) | ring slots={} sets={} resets={} exhaustions={} | GPU p50={}us p95={}us p99={}us (mean {:.1}us) | SSIM={:.6} diff_px={} max_ch={} inversions={} | zones opaque={:?} alpha={:?} additive={:?} emerald={:?}",
        vk_dev.adapter_info().device_name,
        run_res.width,
        run_res.height,
        run_res.frames_rendered,
        run_res.cold_compiles,
        run_res.cache_hits,
        run_res.cache_hit_ratio * 100.0,
        run_res.pool_ring_slots,
        run_res.pool_ring_sets_allocated,
        run_res.pool_ring_resets,
        run_res.pool_ring_exhaustions,
        run_res.p50_gpu_us,
        run_res.p95_gpu_us,
        run_res.p99_gpu_us,
        run_res.mean_gpu_us,
        run_res.ssim,
        run_res.diff_pixels,
        run_res.max_channel_diff,
        run_res.depth_occlusion_inversions,
        run_res.opaque_zone_rgb,
        run_res.alpha_zone_rgb,
        run_res.additive_zone_rgb,
        run_res.occluded_emerald_rgb,
    );

    if run_res.ssim < 0.999
        || run_res.depth_occlusion_inversions != 0
        || run_res.cold_compiles != 3
        || run_res.cache_hits != 357
        || run_res.pool_ring_exhaustions != 0
        || run_res.opaque_zone_rgb == run_res.alpha_zone_rgb
        || run_res.alpha_zone_rgb == run_res.additive_zone_rgb
        || run_res.opaque_zone_rgb == run_res.additive_zone_rgb
        || alloc.readback_cap_hits() != 0
    {
        eprintln!(
            "FAIL: M5 PSO matrix check failed (SSIM={:.6}, inversions={}, misses={}, hits={}, exhaustions={}, cap_hits={})",
            run_res.ssim,
            run_res.depth_occlusion_inversions,
            run_res.cold_compiles,
            run_res.cache_hits,
            run_res.pool_ring_exhaustions,
            alloc.readback_cap_hits(),
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&run_res.framebuffer_rgba8, M4_3D_WIDTH, M4_3D_HEIGHT);
        let png_path = dir.join("m5_pso_blend_matrix_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M5 PSO blend-matrix PNG: {} ({} B)",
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
    let mut full_json = String::with_capacity(base_json.len() + 3072);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m5_pso_matrix\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", run_res.width);
    let _ = writeln!(full_json, "    \"height\": {},", run_res.height);
    let _ = writeln!(
        full_json,
        "    \"frames_rendered\": {},",
        run_res.frames_rendered
    );
    let _ = writeln!(
        full_json,
        "    \"cold_compiles\": {},",
        run_res.cold_compiles
    );
    let _ = writeln!(full_json, "    \"cache_hits\": {},", run_res.cache_hits);
    let _ = writeln!(
        full_json,
        "    \"cache_hit_pct\": {:.2},",
        run_res.cache_hit_ratio * 100.0
    );
    let _ = writeln!(
        full_json,
        "    \"pool_ring_slots\": {},",
        run_res.pool_ring_slots
    );
    let _ = writeln!(
        full_json,
        "    \"pool_ring_sets_allocated\": {},",
        run_res.pool_ring_sets_allocated
    );
    let _ = writeln!(
        full_json,
        "    \"pool_ring_resets\": {},",
        run_res.pool_ring_resets
    );
    let _ = writeln!(
        full_json,
        "    \"pool_ring_exhaustions\": {},",
        run_res.pool_ring_exhaustions
    );
    let _ = writeln!(full_json, "    \"p50_gpu_us\": {},", run_res.p50_gpu_us);
    let _ = writeln!(full_json, "    \"p95_gpu_us\": {},", run_res.p95_gpu_us);
    let _ = writeln!(full_json, "    \"p99_gpu_us\": {},", run_res.p99_gpu_us);
    let _ = writeln!(
        full_json,
        "    \"mean_gpu_us\": {:.2},",
        run_res.mean_gpu_us
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", run_res.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", run_res.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        run_res.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        run_res.depth_occlusion_inversions
    );
    let _ = writeln!(
        full_json,
        "    \"opaque_zone_rgb\": [{}, {}, {}],",
        run_res.opaque_zone_rgb[0], run_res.opaque_zone_rgb[1], run_res.opaque_zone_rgb[2]
    );
    let _ = writeln!(
        full_json,
        "    \"alpha_zone_rgb\": [{}, {}, {}],",
        run_res.alpha_zone_rgb[0], run_res.alpha_zone_rgb[1], run_res.alpha_zone_rgb[2]
    );
    let _ = writeln!(
        full_json,
        "    \"additive_zone_rgb\": [{}, {}, {}],",
        run_res.additive_zone_rgb[0], run_res.additive_zone_rgb[1], run_res.additive_zone_rgb[2]
    );
    let _ = writeln!(
        full_json,
        "    \"occluded_emerald_rgb\": [{}, {}, {}],",
        run_res.occluded_emerald_rgb[0],
        run_res.occluded_emerald_rgb[1],
        run_res.occluded_emerald_rgb[2]
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunks\": {},",
        run_res.readback_chunks
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunk_bytes\": {},",
        run_res.readback_chunk_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        alloc.readback_cap_hits()
    );
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        run_res.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        run_res.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"gpu_sha256\": \"{}\",", run_res.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_fnv1a_64\": \"{}\",",
        run_res.ref_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\"",
        run_res.ref_sha256_hex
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
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M5 PSO matrix hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m5_pm4_live_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m5-pm4-live-hardware",
        "AnotherLayer",
        "m5-pm4-live",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    // Vulkan-only path: D3D12 probe is strictly optional so Linux contributors can run directly.
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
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
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let mut streaming = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let run_res = match execute_m5_pm4_live(&vk_dev, &mut streaming, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M5 PM4 live execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m5-pm4-live] PASS `{}` {}x{} | PM4 packets={} ({} dwords, {} barriers, {} graph passes) | root={}B ({}B inline + {}B BDA@0x{:016x}, diff_dwords={}) | indirect raw={} clamped={} passed={} | SSIM={:.6} diff_px={} max_ch={} inversions={} | gpu_us={} wall_us={}",
        vk_dev.adapter_info().device_name,
        run_res.width,
        run_res.height,
        run_res.pm4_packet_count,
        run_res.pm4_dwords_consumed,
        run_res.pm4_barriers_decoded,
        run_res.pm4_render_graph_passes,
        run_res.root_total_dwords * 4,
        run_res.root_inline_bytes,
        run_res.root_spill_bytes,
        run_res.root_spill_bda_addr,
        run_res.root_diff_dwords,
        run_res.indirect_raw_draws,
        run_res.indirect_clamped_draws,
        run_res.indirect_passed_draws,
        run_res.ssim,
        run_res.diff_pixels,
        run_res.max_channel_diff,
        run_res.depth_occlusion_inversions,
        run_res.gpu_exec_time_us,
        run_res.total_wall_time_us,
    );

    if run_res.root_diff_dwords != 0
        || run_res.indirect_clamped_draws < 1
        || run_res.indirect_passed_draws != 2
        || run_res.ssim < 0.999
        || run_res.depth_occlusion_inversions != 0
        || alloc.readback_cap_hits() != 0
    {
        eprintln!(
            "FAIL: M5 PM4 live verification failed (root_diff_dwords={}, clamped={}, passed={}, SSIM={:.6}, inversions={}, cap_hits={})",
            run_res.root_diff_dwords,
            run_res.indirect_clamped_draws,
            run_res.indirect_passed_draws,
            run_res.ssim,
            run_res.depth_occlusion_inversions,
            alloc.readback_cap_hits(),
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&run_res.framebuffer_rgba8, run_res.width, run_res.height);
        let png_path = dir.join("m5_pm4_bda_preclamp_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M5 PM4+BDA+PreClamp PNG: {} ({} B)",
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
    let mut full_json = String::with_capacity(base_json.len() + 3072);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m5_pm4_live\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", run_res.width);
    let _ = writeln!(full_json, "    \"height\": {},", run_res.height);
    let _ = writeln!(
        full_json,
        "    \"pm4_packet_count\": {},",
        run_res.pm4_packet_count
    );
    let _ = writeln!(
        full_json,
        "    \"pm4_dwords_consumed\": {},",
        run_res.pm4_dwords_consumed
    );
    let _ = writeln!(
        full_json,
        "    \"pm4_barriers_decoded\": {},",
        run_res.pm4_barriers_decoded
    );
    let _ = writeln!(
        full_json,
        "    \"pm4_render_graph_passes\": {},",
        run_res.pm4_render_graph_passes
    );
    let _ = writeln!(
        full_json,
        "    \"root_total_dwords\": {},",
        run_res.root_total_dwords
    );
    let _ = writeln!(
        full_json,
        "    \"root_inline_bytes\": {},",
        run_res.root_inline_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"root_spill_bytes\": {},",
        run_res.root_spill_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"root_spill_bda_addr\": \"0x{:016x}\",",
        run_res.root_spill_bda_addr
    );
    let _ = writeln!(
        full_json,
        "    \"root_diff_dwords\": {},",
        run_res.root_diff_dwords
    );
    let _ = writeln!(
        full_json,
        "    \"indirect_raw_draws\": {},",
        run_res.indirect_raw_draws
    );
    let _ = writeln!(
        full_json,
        "    \"indirect_clamped_draws\": {},",
        run_res.indirect_clamped_draws
    );
    let _ = writeln!(
        full_json,
        "    \"indirect_passed_draws\": {},",
        run_res.indirect_passed_draws
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", run_res.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", run_res.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        run_res.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        run_res.depth_occlusion_inversions
    );
    let _ = writeln!(
        full_json,
        "    \"covered_pixels\": {},",
        run_res.covered_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunks\": {},",
        run_res.readback_chunks
    );
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        alloc.readback_cap_hits()
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_saved_alignment_bytes\": {},",
        run_res.small_tex_saved_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_exec_time_us\": {},",
        run_res.gpu_exec_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        run_res.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        run_res.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"gpu_sha256\": \"{}\",", run_res.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\"",
        run_res.ref_sha256_hex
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
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M5 PM4+BDA+PreClamp hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m6_mrt_deferred_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m6-mrt-deferred-hardware",
        "AnotherLayer",
        "m6-mrt-deferred",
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

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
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
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let wave_target = if vk_dev.adapter_info().vendor_id == 0x1002 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };

    let visibility_cs = compile_m6_visibility_compute_shader(wave_target, Some(&recorder))
        .expect("M6 visibility compute shader compiles");
    let lod_probe_cs = compile_m6_lod_probe_compute_shader(wave_target, Some(&recorder))
        .expect("M6 LOD probe compute shader compiles");
    let gbuffer_vs = compile_m6_gbuffer_vertex_shader(wave_target, Some(&recorder))
        .expect("M6 G-Buffer VS compiles");
    let gbuffer_fs = compile_m6_gbuffer_fragment_shader(wave_target, Some(&recorder))
        .expect("M6 G-Buffer MRT FS compiles");
    let lighting_vs = compile_m6_deferred_lighting_vertex_shader(wave_target, Some(&recorder))
        .expect("M6 deferred lighting VS compiles");
    let lighting_fs = compile_m6_deferred_lighting_fragment_shader(wave_target, Some(&recorder))
        .expect("M6 deferred lighting FS compiles");

    let shaders = M6MrtDeferredShaders {
        visibility_cs: &visibility_cs,
        lod_probe_cs: &lod_probe_cs,
        gbuffer_vs: &gbuffer_vs,
        gbuffer_fs: &gbuffer_fs,
        lighting_vs: &lighting_vs,
        lighting_fs: &lighting_fs,
    };

    let run_res = match execute_m6_mrt_deferred(&mut vk_dev, &mut alloc, shaders, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M6 MRT Deferred execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m6-mrt-deferred] PASS `{}` {}x{} x {} frames | ring={}/{}B (wraps={}, allocs={}) | atomic={}/{} (unique={}) | med3_max_diff={:.6} | mip0={:?} mip1={:?} distinct={} | SSIM={:.6} diff_px={} max_ch={} inversions={} motion_px={} | p50={}us p95={}us total={}us",
        vk_dev.adapter_info().device_name,
        run_res.width,
        run_res.height,
        run_res.frames_streamed,
        run_res.ring_stats.bytes_streamed_total,
        run_res.ring_stats.total_buffer_bytes,
        run_res.ring_stats.ring_wraps,
        run_res.ring_stats.allocation_count,
        run_res.atomic_counter_actual,
        run_res.atomic_counter_expected,
        run_res.atomic_tickets_unique,
        run_res.med3_max_abs_diff,
        run_res.mip0_rgba8,
        run_res.mip1_rgba8,
        run_res.mip_lods_distinct,
        run_res.ssim,
        run_res.diff_pixels,
        run_res.max_channel_diff,
        run_res.depth_occlusion_inversions,
        run_res.motion_diff_pixels,
        run_res.frame_p50_us,
        run_res.frame_p95_us,
        run_res.gpu_exec_time_us,
    );

    if run_res.atomic_counter_actual != run_res.atomic_counter_expected
        || run_res.atomic_tickets_unique != 64
        || run_res.med3_max_abs_diff > 1e-5
        || !run_res.mip_lods_distinct
        || run_res.ssim < 0.999
        || run_res.depth_occlusion_inversions != 0
        || run_res.ring_stats.allocation_count != 1
        || alloc.readback_cap_hits() != 0
    {
        eprintln!(
            "FAIL: M6 MRT Deferred verification failed (atomic={}/{}, unique={}, med3_diff={}, mip_distinct={}, SSIM={:.6}, inversions={})",
            run_res.atomic_counter_actual,
            run_res.atomic_counter_expected,
            run_res.atomic_tickets_unique,
            run_res.med3_max_abs_diff,
            run_res.mip_lods_distinct,
            run_res.ssim,
            run_res.depth_occlusion_inversions,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&run_res.framebuffer_rgba8, run_res.width, run_res.height);
        let png_path = dir.join("m6_mrt_deferred_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M6 MRT Deferred PNG: {} ({} B)",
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
    let mut full_json = String::with_capacity(base_json.len() + 3072);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m6_mrt_deferred\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", run_res.width);
    let _ = writeln!(full_json, "    \"height\": {},", run_res.height);
    let _ = writeln!(
        full_json,
        "    \"frames_streamed\": {},",
        run_res.frames_streamed
    );
    let _ = writeln!(
        full_json,
        "    \"vertex_count_per_frame\": {},",
        run_res.vertex_count_per_frame
    );
    let _ = writeln!(
        full_json,
        "    \"vertex_ring_slots\": {},",
        run_res.ring_stats.slot_count
    );
    let _ = writeln!(
        full_json,
        "    \"vertex_ring_wraps\": {},",
        run_res.ring_stats.ring_wraps
    );
    let _ = writeln!(
        full_json,
        "    \"vertex_ring_bytes_streamed\": {},",
        run_res.ring_stats.bytes_streamed_total
    );
    let _ = writeln!(
        full_json,
        "    \"vertex_ring_allocations\": {},",
        run_res.ring_stats.allocation_count
    );
    let _ = writeln!(
        full_json,
        "    \"atomic_counter_actual\": {},",
        run_res.atomic_counter_actual
    );
    let _ = writeln!(
        full_json,
        "    \"atomic_counter_expected\": {},",
        run_res.atomic_counter_expected
    );
    let _ = writeln!(
        full_json,
        "    \"atomic_tickets_unique\": {},",
        run_res.atomic_tickets_unique
    );
    let _ = writeln!(
        full_json,
        "    \"med3_max_abs_diff\": {:.6},",
        run_res.med3_max_abs_diff
    );
    let _ = writeln!(full_json, "    \"mip0_rgba8\": {:?},", run_res.mip0_rgba8);
    let _ = writeln!(full_json, "    \"mip1_rgba8\": {:?},", run_res.mip1_rgba8);
    let _ = writeln!(
        full_json,
        "    \"mip_lods_distinct\": {},",
        run_res.mip_lods_distinct
    );
    let _ = writeln!(
        full_json,
        "    \"render_graph_passes\": {},",
        run_res.render_graph_passes
    );
    let _ = writeln!(
        full_json,
        "    \"render_graph_barriers_raw\": {},",
        run_res.render_graph_barriers_raw
    );
    let _ = writeln!(
        full_json,
        "    \"render_graph_barriers_coalesced\": {},",
        run_res.render_graph_barriers_coalesced
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", run_res.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", run_res.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        run_res.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        run_res.depth_occlusion_inversions
    );
    let _ = writeln!(
        full_json,
        "    \"motion_diff_pixels\": {},",
        run_res.motion_diff_pixels
    );
    let _ = writeln!(full_json, "    \"frame_p50_us\": {},", run_res.frame_p50_us);
    let _ = writeln!(full_json, "    \"frame_p95_us\": {},", run_res.frame_p95_us);
    let _ = writeln!(
        full_json,
        "    \"gpu_exec_time_us\": {},",
        run_res.gpu_exec_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"0x{:016x}\",",
        run_res.fb_fnv1a_64
    );
    let _ = writeln!(full_json, "    \"fb_sha256\": \"{}\"", run_res.fb_sha256);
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
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M6 MRT Deferred hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

struct M6AsyncSample {
    tick: usize,
    elapsed_secs: f64,
    phase: &'static str,
    budget_mib: f64,
    used_mib: f64,
    external_mib: f64,
    headroom_mib: f64,
    pressure_0_1: f32,
    tier: &'static str,
    mip_resident_mib: f64,
    mip0_count: usize,
    frames_total: u64,
    watchdog_slope_mib_per_min: f64,
    watchdog_verdict: &'static str,
}

fn percentile_us(sorted: &[u64], num: usize, den: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (sorted.len().saturating_sub(1) * num) / den.max(1);
    sorted[idx]
}

fn run_m6_async_endurance_probe(
    out_path: PathBuf,
    duration_secs: u64,
    capture_dir: Option<PathBuf>,
) -> ExitCode {
    if duration_secs < 10 {
        eprintln!("--m6-async-endurance requires --duration-secs >= 10");
        return ExitCode::FAILURE;
    }

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m6-async-endurance-hardware",
        "AnotherLayer",
        "m6-async-endurance",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet AnotherLayer baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let mut ctrl = match AdaptiveVramController::new(AdaptiveBudgetConfig {
        ema_alpha: 0.35,
        enter_elevated_ratio: 0.82,
        exit_elevated_ratio: 0.74,
        enter_critical_ratio: 0.92,
        exit_critical_ratio: 0.85,
        hysteresis_dwell_frames: 12,
        min_reported_budget_scale: 0.65,
    }) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("AdaptiveVramController config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut full_watchdog = match MemoryGrowthWatchdog::new(WatchdogConfig::default()) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("MemoryGrowthWatchdog config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut steady_watchdog = match MemoryGrowthWatchdog::new(WatchdogConfig {
        window_capacity: 96,
        min_samples: 6,
        leak_slope_threshold_mib_per_min: 0.75,
        min_net_growth_mib: 12.0,
        required_consecutive_intervals: 4,
        max_steady_step_jump_mib: 128.0,
        min_free_reset_drop_mib: 64.0,
    }) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("Steady MemoryGrowthWatchdog config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    let wave_target = if vk_dev.adapter_info().vendor_id == 0x1002 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let visibility_cs = compile_m6_visibility_compute_shader(wave_target, Some(&recorder))
        .expect("M6 visibility compute shader compiles");
    let gbuffer_vs = compile_m6_gbuffer_vertex_shader(wave_target, Some(&recorder))
        .expect("M6 G-Buffer VS compiles");
    let gbuffer_fs = compile_m6_gbuffer_fragment_shader(wave_target, Some(&recorder))
        .expect("M6 G-Buffer MRT FS compiles");
    let lighting_vs = compile_m6_deferred_lighting_vertex_shader(wave_target, Some(&recorder))
        .expect("M6 deferred lighting VS compiles");
    let lighting_fs = compile_m6_deferred_lighting_fragment_shader(wave_target, Some(&recorder))
        .expect("M6 deferred lighting FS compiles");

    let shaders = AsyncComputeShaders {
        visibility_cs: &visibility_cs,
        gbuffer_vs: &gbuffer_vs,
        gbuffer_fs: &gbuffer_fs,
        lighting_vs: &lighting_vs,
        lighting_fs: &lighting_fs,
    };

    let frame0_verts = al_rhi::build_m6_deferred_scene_frame(M4_3D_WIDTH, M4_3D_HEIGHT, 0);
    let mut async_engine = match AsyncComputeEnduranceEngine::new(
        &vk_dev,
        M4_3D_WIDTH,
        M4_3D_HEIGHT,
        frame0_verts.len(),
        shaders,
    ) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("AsyncComputeEnduranceEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mip_cfg = MipStreamConfig::default();
    let mut mip_pool = match VulkanMipStreamPool::new(&vk_dev, mip_cfg) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("VulkanMipStreamPool init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut streaming_engine = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let post_init_budget = match vk_dev.query_memory_budget() {
        Ok(b) if b.is_valid() => b,
        Ok(_) => {
            eprintln!("VK_EXT_memory_budget reported zero budget");
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Allocate baseline streaming cache to ~58% of live budget so a 27% external
    // vkAllocateMemory surge reliably crosses Elevated (0.82) without risking OOM.
    let target_baseline_bytes = ((post_init_budget.budget_bytes as f64) * 0.58) as u64;
    let delta_bytes = target_baseline_bytes.saturating_sub(post_init_budget.used_bytes);
    let warmup_slabs = (delta_bytes / SOAK_SLAB_BYTES).max(4);
    let warmup_target = warmup_slabs * SOAK_SLAB_BYTES;
    let upload_chunk = vec![0x5Au8; 64 * 1024];
    let mut streaming_slabs: Vec<VulkanPlacedBlock> = Vec::new();
    if let Err(err) = sync_streaming_cache(
        &mut streaming_engine,
        &mut streaming_slabs,
        warmup_target,
        SOAK_SLAB_BYTES,
        warmup_slabs as usize,
        &upload_chunk,
        &recorder,
    ) {
        eprintln!("Baseline streaming warmup failed: {err}");
        return ExitCode::FAILURE;
    }

    let base_budget = vk_dev.query_memory_budget().unwrap_or(post_init_budget);
    let (surge_target_bytes, _) = soak_surge_plan(base_budget.budget_bytes, base_budget.used_bytes);

    println!(
        "[m6-async-endurance] `{}` | gfx_qf={} cmp_qf={} ({}) | duration={}s | budget={} MiB | baseline_used={} MiB | surge_target={} MiB | mip_pool={}x{}x{} ({:.1} MiB)",
        vk_dev.adapter_info().device_name,
        vk_dev.graphics_queue_family(),
        vk_dev.async_compute_queue_family(),
        vk_dev.async_compute_topology().as_str(),
        duration_secs,
        base_budget.budget_bytes / (1024 * 1024),
        base_budget.used_bytes / (1024 * 1024),
        surge_target_bytes / (1024 * 1024),
        mip_cfg.texture_count,
        mip_cfg.base_width,
        mip_cfg.mip_levels,
        mip_pool.stats().full_res_bytes as f64 / (1024.0 * 1024.0),
    );
    let _ = std::io::stdout().flush();

    let mut external_pressure: Option<ExternalVulkanPressure> = None;
    let mut samples: Vec<M6AsyncSample> = Vec::with_capacity(duration_secs as usize + 2);
    let mut frame_times_us: Vec<u64> = Vec::with_capacity((duration_secs as usize) * 65);
    let mut peak_used_mib = base_budget.used_bytes as f64 / (1024.0 * 1024.0);
    let mut peak_external_bytes = 0u64;
    let mut min_headroom_mib = base_budget.headroom_bytes() as f64 / (1024.0 * 1024.0);
    let mut peak_d3d_used_bytes = 0u64;

    let mut last_actuators = match ctrl.update(&base_budget) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("Initial AdaptiveVramController update failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let t0_mip = mip_pool.stats();
    let t0_sample = MemorySample {
        timestamp_ms: 0.0,
        vram_used_bytes: base_budget.used_bytes,
        vram_budget_bytes: base_budget.budget_bytes,
        ram_working_set_bytes: 32 * 1024 * 1024,
        active_allocations: (streaming_slabs.len() + t0_mip.texture_count) as u64,
        reuse_cache_bytes: 0,
    };
    let t0_wd = match steady_watchdog.record_sample(t0_sample, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Initial steady watchdog failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let _ = full_watchdog.record_sample(t0_sample, Some(&recorder));
    samples.push(M6AsyncSample {
        tick: 0,
        elapsed_secs: 0.0,
        phase: "baseline",
        budget_mib: base_budget.budget_bytes as f64 / (1024.0 * 1024.0),
        used_mib: base_budget.used_bytes as f64 / (1024.0 * 1024.0),
        external_mib: 0.0,
        headroom_mib: base_budget.headroom_bytes() as f64 / (1024.0 * 1024.0),
        pressure_0_1: last_actuators.throttle_factor,
        tier: pressure_label(last_actuators.pressure_level),
        mip_resident_mib: t0_mip.resident_bytes as f64 / (1024.0 * 1024.0),
        mip0_count: t0_mip.mip0_resident_count,
        frames_total: 0,
        watchdog_slope_mib_per_min: t0_wd.slope_mib_per_min,
        watchdog_verdict: t0_wd.verdict.as_str(),
    });

    let frame_period = Duration::from_nanos(16_666_667); // 60 Hz continuous cadence
    let run_start = Instant::now();
    let total_dur = Duration::from_secs(duration_secs);
    let mut frame_idx = 0u64;
    let mut ctrl_tick = 0u64;
    let mut next_sample_sec = 1u64;
    let mut last_verts = frame0_verts.clone();
    let mut last_steady_wd = t0_wd;
    let mut last_full_wd = t0_wd;

    let phase_for_elapsed = |sec: f64| -> (&'static str, bool) {
        let dur_f = duration_secs as f64;
        if sec < dur_f * 0.125 {
            ("baseline", false)
        } else if sec < dur_f * 0.300 {
            ("surge_1", true)
        } else if sec < dur_f * 0.500 {
            ("recovery_1", false)
        } else if sec < dur_f * 0.675 {
            ("surge_2", true)
        } else {
            ("recovery_2", false)
        }
    };

    loop {
        let now_elapsed = run_start.elapsed();
        if now_elapsed >= total_dur {
            break;
        }
        let elapsed_secs = now_elapsed.as_secs_f64();
        let (phase_name, is_surge) = phase_for_elapsed(elapsed_secs);

        // Manage external VRAM surge pressure
        if is_surge {
            if external_pressure.is_none() {
                match ExternalVulkanPressure::open_best_hardware() {
                    Ok(ext) => external_pressure = Some(ext),
                    Err(err) => {
                        eprintln!("ExternalVulkanPressure open failed: {err}");
                        return ExitCode::FAILURE;
                    }
                }
            }
        } else if let Some(ext) = external_pressure.as_mut() {
            ext.release_all();
            external_pressure = None;
        }

        let work_start = Instant::now();
        let scene_idx = (frame_idx % 30) as usize;
        let verts = al_rhi::build_m6_deferred_scene_frame(M4_3D_WIDTH, M4_3D_HEIGHT, scene_idx);
        if let Err(err) = async_engine.submit_frame(frame_idx, &verts) {
            eprintln!("Frame {frame_idx} AsyncComputeEnduranceEngine::submit_frame failed: {err}");
            return ExitCode::FAILURE;
        }
        last_verts = verts;

        // Every 15 frames (~250 ms at 60 Hz), sample live VRAM budget & step MipStreamManager
        if frame_idx % 15 == 0 {
            ctrl_tick += 1;
            if is_surge {
                if let Some(ext) = external_pressure.as_mut() {
                    if let Ok(live) = vk_dev.query_memory_budget() {
                        let (target, step) = soak_surge_plan(live.budget_bytes, live.used_bytes);
                        if step > 0 {
                            let _ = ext.step_toward_safe(
                                target,
                                step,
                                SOAK_MAX_UTIL,
                                SOAK_MIN_HEADROOM,
                                &|| vk_dev.query_memory_budget(),
                            );
                        }
                    }
                }
            }
            let live_budget = match vk_dev.query_memory_budget() {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("Frame {frame_idx} query_memory_budget failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
            last_actuators = match ctrl.update(&live_budget) {
                Ok(a) => a,
                Err(err) => {
                    eprintln!("Frame {frame_idx} AdaptiveVramController failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(err) = mip_pool.update(&last_actuators, ctrl_tick) {
                eprintln!("Frame {frame_idx} VulkanMipStreamPool::update failed: {err}");
                return ExitCode::FAILURE;
            }
        }

        let work_us = work_start.elapsed().as_micros().max(1) as u64;
        frame_times_us.push(work_us);
        frame_idx += 1;

        // Every ~1s record watchdog + sample telemetry
        if run_start.elapsed().as_secs() >= next_sample_sec {
            let cur_elapsed = run_start.elapsed();
            let cur_sec = cur_elapsed.as_secs_f64();
            let post_budget = vk_dev.query_memory_budget().unwrap_or(base_budget);
            let ext_bytes = external_pressure
                .as_ref()
                .map_or(0, ExternalVulkanPressure::allocated_bytes);
            peak_external_bytes = peak_external_bytes.max(ext_bytes);
            if let Some(Ok((_, d3d_used, _, _))) =
                d3d_dev.as_ref().map(|d| d.query_video_memory_details())
            {
                peak_d3d_used_bytes = peak_d3d_used_bytes.max(d3d_used);
            }
            let used_mib = post_budget.used_bytes as f64 / (1024.0 * 1024.0);
            let budget_mib = post_budget.budget_bytes as f64 / (1024.0 * 1024.0);
            let headroom_mib = post_budget.headroom_bytes() as f64 / (1024.0 * 1024.0);
            peak_used_mib = peak_used_mib.max(used_mib);
            min_headroom_mib = min_headroom_mib.min(headroom_mib);

            let mstats = mip_pool.stats();
            let rec_sample = MemorySample {
                timestamp_ms: cur_sec * 1000.0,
                vram_used_bytes: post_budget.used_bytes,
                vram_budget_bytes: post_budget.budget_bytes,
                ram_working_set_bytes: 32 * 1024 * 1024,
                active_allocations: (streaming_slabs.len() + mstats.texture_count) as u64,
                reuse_cache_bytes: 0,
            };
            if let Ok(fw) = full_watchdog.record_sample(rec_sample, Some(&recorder)) {
                last_full_wd = fw;
            }
            if ext_bytes == 0
                && last_actuators.pressure_level == PressureLevel::Nominal
                && mstats.mip0_resident_count == mip_cfg.texture_count
            {
                if let Ok(sw) = steady_watchdog.record_sample(rec_sample, Some(&recorder)) {
                    last_steady_wd = sw;
                }
            }
            recorder.record_vram_budget_sample(
                post_budget.budget_bytes,
                post_budget.used_bytes,
                f64::from(last_actuators.throttle_factor),
                f64::from(last_actuators.reported_budget_clamp_ratio),
            );
            recorder.record_frame_sample((work_us as f64) / 1000.0, work_us, work_us, 2, 0);

            let tick_num = samples.len();
            samples.push(M6AsyncSample {
                tick: tick_num,
                elapsed_secs: cur_sec,
                phase: phase_name,
                budget_mib,
                used_mib,
                external_mib: ext_bytes as f64 / (1024.0 * 1024.0),
                headroom_mib,
                pressure_0_1: last_actuators.throttle_factor,
                tier: pressure_label(last_actuators.pressure_level),
                mip_resident_mib: mstats.resident_bytes as f64 / (1024.0 * 1024.0),
                mip0_count: mstats.mip0_resident_count,
                frames_total: frame_idx,
                watchdog_slope_mib_per_min: last_steady_wd.slope_mib_per_min,
                watchdog_verdict: last_steady_wd.verdict.as_str(),
            });
            if next_sample_sec % 15 == 0
                || mstats.demoted_texture_count > 0 && next_sample_sec % 5 == 0
            {
                println!(
                    "  [T+{:03}s {:<10}] {:?} used={:.0}/{:.0} MiB ext={:.0} MiB | frames={} | mip0={}/{} resident={:.1} MiB rec={}/2 | steady_ols={:+.4} MiB/min",
                    next_sample_sec,
                    phase_name,
                    last_actuators.pressure_level,
                    used_mib,
                    budget_mib,
                    ext_bytes as f64 / (1024.0 * 1024.0),
                    frame_idx,
                    mstats.mip0_resident_count,
                    mip_cfg.texture_count,
                    mstats.resident_bytes as f64 / (1024.0 * 1024.0),
                    mstats.full_recovery_cycles_completed,
                    last_steady_wd.slope_mib_per_min,
                );
                let _ = std::io::stdout().flush();
            }
            next_sample_sec += 1;
        }

        let target_deadline = frame_period.mul_f64(frame_idx as f64);
        let now_after = run_start.elapsed();
        if now_after < target_deadline && target_deadline <= total_dur {
            std::thread::sleep(target_deadline - now_after);
        }
    }

    if let Some(ext) = external_pressure.as_mut() {
        ext.release_all();
    }
    drop(external_pressure);

    // Ensure mip pool finishes any final promotion before verification
    if let Ok(final_budget) = vk_dev.query_memory_budget() {
        if let Ok(final_act) = ctrl.update(&final_budget) {
            let _ = mip_pool.update(&final_act, ctrl_tick + 100);
        }
    }

    let verify = match async_engine.finish_and_verify(&last_verts) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("AsyncComputeEnduranceEngine::finish_and_verify failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Release warmup streaming slabs cleanly
    for blk in streaming_slabs {
        streaming_engine.destroy_placed_block_now(blk, Some(&recorder));
    }

    frame_times_us.sort_unstable();
    let frame_p50_us = percentile_us(&frame_times_us, 50, 100);
    let frame_p95_us = percentile_us(&frame_times_us, 95, 100);
    let frame_p99_us = percentile_us(&frame_times_us, 99, 100);
    let mip_stats = mip_pool.stats();

    println!(
        "[m6-async-endurance] `{}` frames={} | cmp_qf={} ({}) | compute->gfx waits={} gfx->compute waits={} depth={} | mip_recoveries={}/2 mip0={}/{} peak_evicted={:.1} MiB | atomic={}/{} unique={} med3_diff={:.6} | SSIM={:.6} inversions={} | p50={}us p95={}us p99={}us | steady_ols={:+.4} MiB/min ({:?})",
        vk_dev.adapter_info().device_name,
        verify.frames_rendered,
        vk_dev.async_compute_queue_family(),
        vk_dev.async_compute_topology().as_str(),
        verify.timeline_stats.compute_to_graphics_waits,
        verify.timeline_stats.graphics_to_compute_waits,
        verify.timeline_stats.max_in_flight_depth,
        mip_stats.full_recovery_cycles_completed,
        mip_stats.mip0_resident_count,
        mip_stats.texture_count,
        mip_stats.peak_evicted_bytes as f64 / (1024.0 * 1024.0),
        verify.atomic_counter_actual,
        64,
        verify.atomic_tickets_unique,
        verify.med3_max_abs_diff,
        verify.ssim,
        verify.depth_occlusion_inversions,
        frame_p50_us,
        frame_p95_us,
        frame_p99_us,
        last_steady_wd.slope_mib_per_min,
        last_steady_wd.verdict,
    );

    if verify.atomic_counter_actual != 64
        || verify.atomic_tickets_unique != 64
        || verify.med3_max_abs_diff > 1e-5
        || verify.ssim < 0.999
        || verify.depth_occlusion_inversions != 0
        || mip_stats.full_recovery_cycles_completed < 2
        || mip_stats.mip0_resident_count != mip_cfg.texture_count
        || last_steady_wd.verdict != WatchdogVerdict::Healthy
        || last_full_wd.verdict != WatchdogVerdict::Healthy
    {
        eprintln!(
            "FAIL: M6 Async Endurance gates failed (atomic={}/64, unique={}, med3_diff={}, SSIM={:.6}, inversions={}, mip_rec={}/2, mip0={}/{}, steady={:?}, full={:?})",
            verify.atomic_counter_actual,
            verify.atomic_tickets_unique,
            verify.med3_max_abs_diff,
            verify.ssim,
            verify.depth_occlusion_inversions,
            mip_stats.full_recovery_cycles_completed,
            mip_stats.mip0_resident_count,
            mip_cfg.texture_count,
            last_steady_wd.verdict,
            last_full_wd.verdict,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes =
            encode_png_rgba8(&verify.final_framebuffer_rgba8, M4_3D_WIDTH, M4_3D_HEIGHT);
        let png_path = dir.join("m6_async_endurance_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M6 Async Endurance PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let mut fields = BTreeMap::new();
    fields.insert(
        "frames_rendered".to_owned(),
        TelemetryValue::U64(verify.frames_rendered),
    );
    fields.insert(
        "async_compute_queue_family".to_owned(),
        TelemetryValue::U64(u64::from(vk_dev.async_compute_queue_family())),
    );
    fields.insert(
        "mip_recoveries".to_owned(),
        TelemetryValue::U64(mip_stats.full_recovery_cycles_completed),
    );
    fields.insert("ssim".to_owned(), TelemetryValue::F64(verify.ssim));
    recorder.emit_event(
        SubsystemDomain::Rhi,
        "rhi.m6_async_endurance",
        None,
        format!(
            "M6 Async Endurance ({}s, {} frames): compute_qf={} ({}) mip_recoveries={}/2 SSIM={:.6} p50={}us p95={}us p99={}us steady_ols={:+.4} MiB/min",
            duration_secs,
            verify.frames_rendered,
            vk_dev.async_compute_queue_family(),
            vk_dev.async_compute_topology().as_str(),
            mip_stats.full_recovery_cycles_completed,
            verify.ssim,
            frame_p50_us,
            frame_p95_us,
            frame_p99_us,
            last_steady_wd.slope_mib_per_min,
        ),
        fields,
    );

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
    let mut full_json = String::with_capacity(base_json.len() + 32768);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m6_async_endurance\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", M4_3D_WIDTH);
    let _ = writeln!(full_json, "    \"height\": {},", M4_3D_HEIGHT);
    let _ = writeln!(full_json, "    \"duration_secs\": {},", duration_secs);
    let _ = writeln!(
        full_json,
        "    \"frames_rendered\": {},",
        verify.frames_rendered
    );
    let _ = writeln!(
        full_json,
        "    \"graphics_queue_family\": {},",
        vk_dev.graphics_queue_family()
    );
    let _ = writeln!(
        full_json,
        "    \"async_compute_queue_family\": {},",
        vk_dev.async_compute_queue_family()
    );
    let _ = writeln!(
        full_json,
        "    \"async_compute_topology\": \"{}\",",
        vk_dev.async_compute_topology().as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"has_dedicated_async_compute_queue\": {},",
        vk_dev.has_dedicated_async_compute_queue()
    );
    let _ = writeln!(
        full_json,
        "    \"compute_to_graphics_waits\": {},",
        verify.timeline_stats.compute_to_graphics_waits
    );
    let _ = writeln!(
        full_json,
        "    \"graphics_to_compute_waits\": {},",
        verify.timeline_stats.graphics_to_compute_waits
    );
    let _ = writeln!(
        full_json,
        "    \"max_in_flight_depth\": {},",
        verify.timeline_stats.max_in_flight_depth
    );
    let _ = writeln!(
        full_json,
        "    \"mip_texture_count\": {},",
        mip_stats.texture_count
    );
    let _ = writeln!(full_json, "    \"mip_levels\": {},", mip_stats.mip_levels);
    let _ = writeln!(
        full_json,
        "    \"mip_full_res_bytes\": {},",
        mip_stats.full_res_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"mip_peak_evicted_bytes\": {},",
        mip_stats.peak_evicted_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"mip_demotions_total\": {},",
        mip_stats.demotions_total
    );
    let _ = writeln!(
        full_json,
        "    \"mip_promotions_total\": {},",
        mip_stats.promotions_total
    );
    let _ = writeln!(
        full_json,
        "    \"mip_demotion_cycles_entered\": {},",
        mip_stats.demotion_cycles_entered
    );
    let _ = writeln!(
        full_json,
        "    \"mip_full_recovery_cycles_completed\": {},",
        mip_stats.full_recovery_cycles_completed
    );
    let _ = writeln!(
        full_json,
        "    \"mip_final_mip0_resident_count\": {},",
        mip_stats.mip0_resident_count
    );
    let _ = writeln!(
        full_json,
        "    \"external_surge_target_bytes\": {},",
        surge_target_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"external_surge_peak_bytes\": {},",
        peak_external_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"peak_vram_used_mib\": {:.2},",
        peak_used_mib
    );
    let _ = writeln!(
        full_json,
        "    \"min_vram_headroom_mib\": {:.2},",
        min_headroom_mib
    );
    let _ = writeln!(
        full_json,
        "    \"atomic_counter_actual\": {},",
        verify.atomic_counter_actual
    );
    let _ = writeln!(
        full_json,
        "    \"atomic_tickets_unique\": {},",
        verify.atomic_tickets_unique
    );
    let _ = writeln!(
        full_json,
        "    \"med3_max_abs_diff\": {:.6},",
        verify.med3_max_abs_diff
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", verify.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", verify.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        verify.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        verify.depth_occlusion_inversions
    );
    let _ = writeln!(full_json, "    \"frame_p50_us\": {},", frame_p50_us);
    let _ = writeln!(full_json, "    \"frame_p95_us\": {},", frame_p95_us);
    let _ = writeln!(full_json, "    \"frame_p99_us\": {},", frame_p99_us);
    let _ = writeln!(
        full_json,
        "    \"steady_watchdog_verdict\": \"{}\",",
        last_steady_wd.verdict.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"steady_watchdog_slope_mib_per_min\": {:.4},",
        last_steady_wd.slope_mib_per_min
    );
    let _ = writeln!(
        full_json,
        "    \"full_watchdog_verdict\": \"{}\",",
        last_full_wd.verdict.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"full_watchdog_alerts\": {},",
        last_full_wd.alerts_emitted
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"{}\",",
        verify.fb_fnv1a_64
    );
    let _ = writeln!(full_json, "    \"fb_sha256\": \"{}\"", verify.fb_sha256);
    full_json.push_str("  },\n");

    full_json.push_str("  \"samples\": [\n");
    for (idx, s) in samples.iter().enumerate() {
        let comma = if idx + 1 == samples.len() { "" } else { "," };
        let _ = writeln!(
            full_json,
            "    {{\"tick\":{},\"elapsed_secs\":{:.2},\"phase\":\"{}\",\"budget_mib\":{:.2},\"used_mib\":{:.2},\"external_load_mib\":{:.2},\"headroom_mib\":{:.2},\"pressure_0_1\":{:.4},\"tier\":\"{}\",\"mip_resident_mib\":{:.2},\"mip0_count\":{},\"frames_total\":{},\"watchdog_slope_mib_per_min\":{:.4},\"watchdog_verdict\":\"{}\"}}{}",
            s.tick,
            s.elapsed_secs,
            s.phase,
            s.budget_mib,
            s.used_mib,
            s.external_mib,
            s.headroom_mib,
            s.pressure_0_1,
            s.tier,
            s.mip_resident_mib,
            s.mip0_count,
            s.frames_total,
            s.watchdog_slope_mib_per_min,
            s.watchdog_verdict,
            comma
        );
    }
    full_json.push_str("  ],\n");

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
        "      \"async_compute_queue_family\": {},",
        vk_dev.async_compute_queue_family()
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        base_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(
            full_json,
            "      \"memory_used_bytes\": {},",
            d3d_usage_b.max(peak_d3d_used_bytes)
        );
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": {\"status\": \"skipped_vulkan_only\"}\n");
    }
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
        "[trace] wrote M6 Async Endurance hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m6_async_shader_pool_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m6-async-shader-pool-hardware",
        "AnotherLayer",
        "m6-async-shader-pool",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet AnotherLayer baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let cache_dir = env::temp_dir().join(format!(
        "al_m6_async_shader_pool_cache_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&cache_dir);

    let report = match execute_m6_async_shader_pool(&vk_dev, &recorder, &cache_dir) {
        Ok(r) => r,
        Err(err) => {
            let _ = fs::remove_dir_all(&cache_dir);
            eprintln!("M6 Async Shader Pool probe failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let _ = fs::remove_dir_all(&cache_dir);

    println!(
        "[m6-async-shader-pool] `{}` frames={} ({}x{}) | workers={} shaders={} submissions={} dedup_hits={} | cold={}us warm={}us ({:.2}x, hits={}/32) | VkShaderModules={} gfx_psos={} cmp_psos={} poll_max={}us stalls={} | SSIM={:.6} inversions={} | p50={}us p95={}us p99={}us | crash_bundle={}B sanitized={}",
        vk_dev.adapter_info().device_name,
        report.frames_rendered,
        report.width,
        report.height,
        report.worker_threads,
        report.distinct_shaders,
        report.total_submissions,
        report.dedup_hits,
        report.cold_pool_wall_us,
        report.warm_pool_wall_us,
        report.warm_speedup_x,
        report.warm_cache_hits,
        report.vk_shader_modules_created,
        report.graphics_psos_promoted,
        report.compute_psos_promoted,
        report.non_blocking_poll_max_us,
        report.draw_thread_compile_stalls,
        report.ssim,
        report.depth_occlusion_inversions,
        report.frame_p50_us,
        report.frame_p95_us,
        report.frame_p99_us,
        report.crash_bundle_bytes,
        report.crash_bundle_sanitized,
    );

    if report.distinct_shaders != 32
        || report.dedup_hits < 16
        || report.warm_cache_hits != 32
        || report.warm_cache_misses != 0
        || report.warm_speedup_x <= 1.0
        || report.vk_shader_modules_created != 32
        || report.draw_thread_compile_stalls != 0
        || report.atomic_counter_actual != 64
        || report.atomic_tickets_unique != 64
        || report.med3_max_abs_diff > 1e-5
        || report.ssim < 0.999
        || report.depth_occlusion_inversions != 0
        || !report.crash_bundle_sanitized
    {
        eprintln!(
            "FAIL: M6 Async Shader Pool gates failed (shaders={}, dedup={}, warm_hits={}/32, speedup={:.2}x, mods={}, SSIM={:.6}, inv={}, crash_sanitized={})",
            report.distinct_shaders,
            report.dedup_hits,
            report.warm_cache_hits,
            report.warm_speedup_x,
            report.vk_shader_modules_created,
            report.ssim,
            report.depth_occlusion_inversions,
            report.crash_bundle_sanitized,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes =
            encode_png_rgba8(&report.final_framebuffer_rgba8, M4_3D_WIDTH, M4_3D_HEIGHT);
        let png_path = dir.join("m6_async_shader_pool_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M6 Async Shader Pool PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let mut fields = BTreeMap::new();
    fields.insert(
        "frames_rendered".to_owned(),
        TelemetryValue::U64(report.frames_rendered),
    );
    fields.insert(
        "distinct_shaders".to_owned(),
        TelemetryValue::U64(report.distinct_shaders as u64),
    );
    fields.insert(
        "dedup_hits".to_owned(),
        TelemetryValue::U64(report.dedup_hits),
    );
    fields.insert(
        "warm_speedup_x".to_owned(),
        TelemetryValue::F64(report.warm_speedup_x),
    );
    fields.insert("ssim".to_owned(), TelemetryValue::F64(report.ssim));
    recorder.emit_event(
        SubsystemDomain::Rhi,
        "rhi.m6_async_shader_pool",
        None,
        format!(
            "M6 Async Shader Pool ({} frames, {} shaders, {} workers): dedup={} cold={}us warm={}us ({:.2}x) SSIM={:.6} p50={}us p95={}us p99={}us",
            report.frames_rendered,
            report.distinct_shaders,
            report.worker_threads,
            report.dedup_hits,
            report.cold_pool_wall_us,
            report.warm_pool_wall_us,
            report.warm_speedup_x,
            report.ssim,
            report.frame_p50_us,
            report.frame_p95_us,
            report.frame_p99_us,
        ),
        fields,
    );

    let snap = recorder.snapshot(48);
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
    let mut full_json = String::with_capacity(base_json.len() + 4096);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m6_async_shader_pool\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", report.width);
    let _ = writeln!(full_json, "    \"height\": {},", report.height);
    let _ = writeln!(
        full_json,
        "    \"frames_rendered\": {},",
        report.frames_rendered
    );
    let _ = writeln!(
        full_json,
        "    \"worker_threads\": {},",
        report.worker_threads
    );
    let _ = writeln!(
        full_json,
        "    \"distinct_shaders\": {},",
        report.distinct_shaders
    );
    let _ = writeln!(
        full_json,
        "    \"total_submissions\": {},",
        report.total_submissions
    );
    let _ = writeln!(full_json, "    \"dedup_hits\": {},", report.dedup_hits);
    let _ = writeln!(
        full_json,
        "    \"cold_cache_misses\": {},",
        report.cold_cache_misses
    );
    let _ = writeln!(
        full_json,
        "    \"cold_pool_wall_us\": {},",
        report.cold_pool_wall_us
    );
    let _ = writeln!(
        full_json,
        "    \"warm_cache_hits\": {},",
        report.warm_cache_hits
    );
    let _ = writeln!(
        full_json,
        "    \"warm_cache_misses\": {},",
        report.warm_cache_misses
    );
    let _ = writeln!(
        full_json,
        "    \"warm_pool_wall_us\": {},",
        report.warm_pool_wall_us
    );
    let _ = writeln!(
        full_json,
        "    \"warm_speedup_x\": {:.4},",
        report.warm_speedup_x
    );
    let _ = writeln!(
        full_json,
        "    \"vk_shader_modules_created\": {},",
        report.vk_shader_modules_created
    );
    let _ = writeln!(
        full_json,
        "    \"graphics_psos_promoted\": {},",
        report.graphics_psos_promoted
    );
    let _ = writeln!(
        full_json,
        "    \"compute_psos_promoted\": {},",
        report.compute_psos_promoted
    );
    let _ = writeln!(
        full_json,
        "    \"non_blocking_poll_max_us\": {},",
        report.non_blocking_poll_max_us
    );
    let _ = writeln!(
        full_json,
        "    \"draw_thread_compile_stalls\": {},",
        report.draw_thread_compile_stalls
    );
    let _ = writeln!(
        full_json,
        "    \"atomic_counter_actual\": {},",
        report.atomic_counter_actual
    );
    let _ = writeln!(
        full_json,
        "    \"atomic_tickets_unique\": {},",
        report.atomic_tickets_unique
    );
    let _ = writeln!(
        full_json,
        "    \"med3_max_abs_diff\": {:.6},",
        report.med3_max_abs_diff
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", report.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", report.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        report.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        report.depth_occlusion_inversions
    );
    let _ = writeln!(full_json, "    \"frame_p50_us\": {},", report.frame_p50_us);
    let _ = writeln!(full_json, "    \"frame_p95_us\": {},", report.frame_p95_us);
    let _ = writeln!(full_json, "    \"frame_p99_us\": {},", report.frame_p99_us);
    let _ = writeln!(
        full_json,
        "    \"crash_bundle_bytes\": {},",
        report.crash_bundle_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"crash_bundle_sanitized\": {},",
        report.crash_bundle_sanitized
    );
    let _ = writeln!(
        full_json,
        "    \"crash_bundle_shader_count\": {},",
        report.crash_bundle_shader_count
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"{}\",",
        report.fb_fnv1a_64
    );
    let _ = writeln!(full_json, "    \"fb_sha256\": \"{}\"", report.fb_sha256);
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
        "      \"async_compute_queue_family\": {},",
        vk_dev.async_compute_queue_family()
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": {\"status\": \"skipped_vulkan_only\"}\n");
    }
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
        "[trace] wrote M6 Async Shader Pool hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m6_hdr_drs_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m6-hdr-drs-hardware",
        "AnotherLayer",
        "m6-hdr-drs",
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
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet AnotherLayer baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m6_hdr_drs(&mut vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M6 HDR+DRS execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m6-hdr-drs] `{}` frames={} ({}x{}) | DRS scale={:.2}->{:.2} ({}x{})->({}x{})->({}x{}) reallocs={} | peak_hdr_luma={:.3} (px>2.5={}) | bloom_halo={:.4} vs far_bg={:.5} ({:.2}x) | ldr_peak={} | SSIM@100%={:.6} (diff_px={}, max_ch={}) SSIM@50%={:.6} inv={} | p50={}us p95={}us p99={}us",
        vk_dev.adapter_info().device_name,
        report.frames_rendered,
        report.width,
        report.height,
        report.max_scale_seen,
        report.min_scale_seen,
        report.mid_active_extent.0,
        report.mid_active_extent.1,
        report.min_active_extent.0,
        report.min_active_extent.1,
        report.final_active_extent.0,
        report.final_active_extent.1,
        report.image_reallocations,
        report.peak_hdr_luminance,
        report.hdr_pixels_above_250,
        report.bloom_halo_mean_luma,
        report.bloom_far_bg_mean_luma,
        report.bloom_halo_contrast_ratio,
        report.ldr_peak_channel,
        report.ssim_final_100,
        report.diff_pixels_final_100,
        report.max_channel_diff_final_100,
        report.ssim_50pct_vs_100,
        report.depth_occlusion_inversions,
        report.frame_p50_us,
        report.frame_p95_us,
        report.frame_p99_us,
    );

    if report.frames_rendered != 60
        || report.image_reallocations != 0
        || (report.min_scale_seen - 0.50).abs() > 1e-3
        || (report.final_scale - 1.00).abs() > 1e-3
        || report.peak_hdr_luminance <= 2.5
        || report.hdr_pixels_above_250 == 0
        || report.bloom_halo_contrast_ratio < 5.0
        || report.ssim_final_100 < 0.998
        || report.depth_occlusion_inversions != 0
    {
        eprintln!(
            "FAIL: M6 HDR+DRS gates failed (frames={}, reallocs={}, min_scale={:.3}, final_scale={:.3}, peak_luma={:.3}, px>2.5={}, bloom_contrast={:.2}x, SSIM={:.6}, inv={})",
            report.frames_rendered,
            report.image_reallocations,
            report.min_scale_seen,
            report.final_scale,
            report.peak_hdr_luminance,
            report.hdr_pixels_above_250,
            report.bloom_halo_contrast_ratio,
            report.ssim_final_100,
            report.depth_occlusion_inversions,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&report.final_fb_rgba8, report.width, report.height);
        let png_path = dir.join("m6_hdr_aces_bloom_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M6 HDR ACES+Bloom PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let mut fields = BTreeMap::new();
    fields.insert(
        "frames_rendered".to_owned(),
        TelemetryValue::U64(report.frames_rendered as u64),
    );
    fields.insert(
        "image_reallocations".to_owned(),
        TelemetryValue::U64(report.image_reallocations),
    );
    fields.insert(
        "peak_hdr_luminance".to_owned(),
        TelemetryValue::F64(f64::from(report.peak_hdr_luminance)),
    );
    fields.insert(
        "bloom_halo_contrast_ratio".to_owned(),
        TelemetryValue::F64(f64::from(report.bloom_halo_contrast_ratio)),
    );
    fields.insert(
        "ssim_final_100".to_owned(),
        TelemetryValue::F64(report.ssim_final_100),
    );
    recorder.emit_event(
        SubsystemDomain::Rhi,
        "rhi.m6_hdr_drs",
        Some(report.gpu_exec_time_us as u64),
        format!(
            "M6 HDR+DRS ({} frames, reallocs={}, peak_luma={:.3}, bloom={:.2}x, SSIM={:.6}, p50={}us)",
            report.frames_rendered,
            report.image_reallocations,
            report.peak_hdr_luminance,
            report.bloom_halo_contrast_ratio,
            report.ssim_final_100,
            report.frame_p50_us,
        ),
        fields,
    );

    let snap = recorder.snapshot(48);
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
    full_json.push_str("  \"m6_hdr_drs\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", report.width);
    let _ = writeln!(full_json, "    \"height\": {},", report.height);
    let _ = writeln!(
        full_json,
        "    \"frames_rendered\": {},",
        report.frames_rendered
    );
    let _ = writeln!(
        full_json,
        "    \"image_reallocations\": {},",
        report.image_reallocations
    );
    let _ = writeln!(
        full_json,
        "    \"min_scale_seen\": {:.4},",
        report.min_scale_seen
    );
    let _ = writeln!(
        full_json,
        "    \"max_scale_seen\": {:.4},",
        report.max_scale_seen
    );
    let _ = writeln!(
        full_json,
        "    \"min_active_width\": {},",
        report.min_active_extent.0
    );
    let _ = writeln!(
        full_json,
        "    \"min_active_height\": {},",
        report.min_active_extent.1
    );
    let _ = writeln!(
        full_json,
        "    \"mid_scale_frame\": {},",
        report.mid_scale_frame
    );
    let _ = writeln!(
        full_json,
        "    \"mid_scale_value\": {:.4},",
        report.mid_scale_value
    );
    let _ = writeln!(
        full_json,
        "    \"mid_active_width\": {},",
        report.mid_active_extent.0
    );
    let _ = writeln!(
        full_json,
        "    \"mid_active_height\": {},",
        report.mid_active_extent.1
    );
    let _ = writeln!(full_json, "    \"final_scale\": {:.4},", report.final_scale);
    let _ = writeln!(
        full_json,
        "    \"final_active_width\": {},",
        report.final_active_extent.0
    );
    let _ = writeln!(
        full_json,
        "    \"final_active_height\": {},",
        report.final_active_extent.1
    );
    let _ = writeln!(
        full_json,
        "    \"peak_hdr_luminance\": {:.4},",
        report.peak_hdr_luminance
    );
    let _ = writeln!(
        full_json,
        "    \"hdr_pixels_above_250\": {},",
        report.hdr_pixels_above_250
    );
    let _ = writeln!(
        full_json,
        "    \"bloom_halo_mean_luma\": {:.6},",
        report.bloom_halo_mean_luma
    );
    let _ = writeln!(
        full_json,
        "    \"bloom_far_bg_mean_luma\": {:.6},",
        report.bloom_far_bg_mean_luma
    );
    let _ = writeln!(
        full_json,
        "    \"bloom_halo_contrast_ratio\": {:.4},",
        report.bloom_halo_contrast_ratio
    );
    let _ = writeln!(
        full_json,
        "    \"ldr_peak_channel\": {},",
        report.ldr_peak_channel
    );
    let _ = writeln!(
        full_json,
        "    \"ssim_final_100\": {:.6},",
        report.ssim_final_100
    );
    let _ = writeln!(
        full_json,
        "    \"diff_pixels_final_100\": {},",
        report.diff_pixels_final_100
    );
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff_final_100\": {},",
        report.max_channel_diff_final_100
    );
    let _ = writeln!(
        full_json,
        "    \"ssim_50pct_vs_100\": {:.6},",
        report.ssim_50pct_vs_100
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        report.depth_occlusion_inversions
    );
    let _ = writeln!(full_json, "    \"frame_p50_us\": {},", report.frame_p50_us);
    let _ = writeln!(full_json, "    \"frame_p95_us\": {},", report.frame_p95_us);
    let _ = writeln!(full_json, "    \"frame_p99_us\": {},", report.frame_p99_us);
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"0x{:016x}\",",
        report.final_fb_fnv1a_64
    );
    let _ = writeln!(
        full_json,
        "    \"fb_sha256\": \"{}\",",
        report.final_fb_sha256
    );
    full_json.push_str("    \"drs_steps\": [\n");
    for (idx, step) in report.frame_trace.iter().enumerate() {
        let comma = if idx + 1 < report.frame_trace.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            full_json,
            "      {{\"frame\": {}, \"scale\": {:.4}, \"w\": {}, \"h\": {}, \"load_ms\": {:.2}, \"gpu_us\": {}, \"reallocs\": {}}}{}",
            step.frame_index,
            step.scale,
            step.active_width,
            step.active_height,
            step.raw_load_ms,
            step.gpu_exec_us,
            step.image_reallocations,
            comma,
        );
    }
    full_json.push_str("    ]\n");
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": {\"status\": \"skipped_vulkan_only\"}\n");
    }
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
        "[trace] wrote M6 HDR+DRS hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m6_wave_ballot_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m6-wave-ballot-hardware",
        "AnotherLayer",
        "m6-wave-ballot",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet AnotherLayer baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m6_wave_ballot(&vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M6 Wave Ballot & Reduction execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m6-wave-ballot] `{}` target={} (sg={} range={}..={} ctrl={} wave64={}) | lanes={} rdna2_insns={} spirv_words={} | sg0_ballot={}/{} cnt={} sum={:.4} | sg1_ballot={} cnt={} sum={:.4} | ballot_mismatches={} bit_count_mismatches={} max_abs_diff={:.6} ({} us)",
        vk_dev.adapter_info().device_name,
        report.wave_target_label,
        report.reported_subgroup_size,
        report.min_subgroup_size,
        report.max_subgroup_size,
        report.subgroup_size_control,
        report.wave64_supported,
        report.lane_count,
        report.rdna2_instructions,
        report.spirv_words,
        report.sg0_ballot_lo_hex,
        report.sg0_ballot_hi_hex,
        report.sg0_bit_count,
        report.sg0_wave_sum,
        report.sg1_ballot_lo_hex,
        report.sg1_bit_count,
        report.sg1_wave_sum,
        report.ballot_mismatches,
        report.bit_count_mismatches,
        report.max_abs_diff,
        report.exec_time_us,
    );

    if report.ballot_mismatches != 0
        || report.bit_count_mismatches != 0
        || report.max_abs_diff > 1e-4
    {
        eprintln!(
            "FAIL: M6 Wave Ballot gates failed (ballot_mismatches={}, bit_count_mismatches={}, max_abs_diff={:.6})",
            report.ballot_mismatches, report.bit_count_mismatches, report.max_abs_diff
        );
        return ExitCode::FAILURE;
    }

    let snap = recorder.snapshot(48);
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

    let mut full_json = String::with_capacity(base_json.len() + 4096);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m6_wave_ballot\": {\n");
    let _ = writeln!(
        full_json,
        "    \"wave_target\": \"{}\",",
        escape_json(&report.wave_target_label)
    );
    let _ = writeln!(
        full_json,
        "    \"reported_subgroup_size\": {},",
        report.reported_subgroup_size
    );
    let _ = writeln!(
        full_json,
        "    \"min_subgroup_size\": {},",
        report.min_subgroup_size
    );
    let _ = writeln!(
        full_json,
        "    \"max_subgroup_size\": {},",
        report.max_subgroup_size
    );
    let _ = writeln!(
        full_json,
        "    \"subgroup_size_control\": {},",
        report.subgroup_size_control
    );
    let _ = writeln!(
        full_json,
        "    \"wave64_supported\": {},",
        report.wave64_supported
    );
    let _ = writeln!(full_json, "    \"lane_count\": {},", report.lane_count);
    let _ = writeln!(
        full_json,
        "    \"rdna2_instructions\": {},",
        report.rdna2_instructions
    );
    let _ = writeln!(full_json, "    \"spirv_words\": {},", report.spirv_words);
    let _ = writeln!(
        full_json,
        "    \"wave64_ops_lowered\": {},",
        report.wave64_ops_lowered
    );
    let _ = writeln!(full_json, "    \"threshold\": {:.4},", report.threshold);
    let _ = writeln!(
        full_json,
        "    \"ballot_mismatches\": {},",
        report.ballot_mismatches
    );
    let _ = writeln!(
        full_json,
        "    \"bit_count_mismatches\": {},",
        report.bit_count_mismatches
    );
    let _ = writeln!(
        full_json,
        "    \"max_abs_diff\": {:.6},",
        report.max_abs_diff
    );
    let _ = writeln!(
        full_json,
        "    \"sg0_ballot_lo_hex\": \"{}\",",
        report.sg0_ballot_lo_hex
    );
    let _ = writeln!(
        full_json,
        "    \"sg0_ballot_hi_hex\": \"{}\",",
        report.sg0_ballot_hi_hex
    );
    let _ = writeln!(
        full_json,
        "    \"sg0_bit_count\": {},",
        report.sg0_bit_count
    );
    let _ = writeln!(
        full_json,
        "    \"sg0_wave_sum\": {:.4},",
        report.sg0_wave_sum
    );
    let _ = writeln!(
        full_json,
        "    \"sg1_ballot_lo_hex\": \"{}\",",
        report.sg1_ballot_lo_hex
    );
    let _ = writeln!(
        full_json,
        "    \"sg1_bit_count\": {},",
        report.sg1_bit_count
    );
    let _ = writeln!(
        full_json,
        "    \"sg1_wave_sum\": {:.4},",
        report.sg1_wave_sum
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_sha256\": \"{}\",",
        report.gpu_sha256_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\",",
        report.ref_sha256_hex
    );
    let _ = writeln!(full_json, "    \"exec_time_us\": {}", report.exec_time_us);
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": {\"status\": \"skipped_vulkan_only\"}\n");
    }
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
        "[trace] wrote M6 Wave Ballot & Reduction hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m6_csm_indirect_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m6-csm-indirect-hardware",
        "AnotherLayer",
        "m6-csm-indirect",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet AnotherLayer baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m6_csm_indirect(&vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M6 CSM+PCF+Indirect execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m6-csm-indirect] `{}` {}x{} (2x{}x{} D32 + 3x3 PCF) | dev_max={:?} cap={:?} | indirect_dispatches={} clamped={} passed={} proof={}/256 canary=0x{:08x} | near_sh={}px far_sh={}px soft_pcf_edges={}px lit_ground={}px contrast={:.2}x | SSIM={:.6} (diff_px={}, max_ch={}, inv={}) | gpu={}us wall={}us",
        vk_dev.adapter_info().device_name,
        report.width,
        report.height,
        report.shadow_map_size,
        report.shadow_map_size,
        report.device_max_work_group_count,
        report.safety_clamp_limit,
        report.indirect_compute_dispatches,
        report.clamped_dispatches,
        report.passed_dispatches,
        report.proof_threads_verified,
        report.canary_tag,
        report.near_shadow_px,
        report.far_shadow_px,
        report.soft_pcf_edge_px,
        report.lit_ground_px,
        report.shadow_contrast_ratio,
        report.ssim,
        report.diff_pixels,
        report.max_channel_diff,
        report.depth_occlusion_inversions,
        report.gpu_exec_time_us,
        report.total_wall_time_us,
    );

    if report.indirect_compute_dispatches < 1
        || report.clamped_dispatches < 1
        || report.near_shadow_px == 0
        || report.far_shadow_px == 0
        || report.soft_pcf_edge_px == 0
        || report.ssim < 0.999
        || report.depth_occlusion_inversions != 0
    {
        eprintln!(
            "FAIL: M6 CSM+Indirect gates failed (indirect={}, clamped={}, near_sh={}, far_sh={}, pcf_edges={}, SSIM={:.6}, inv={})",
            report.indirect_compute_dispatches,
            report.clamped_dispatches,
            report.near_shadow_px,
            report.far_shadow_px,
            report.soft_pcf_edge_px,
            report.ssim,
            report.depth_occlusion_inversions,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&report.framebuffer_rgba8, report.width, report.height);
        let png_path = dir.join("m6_csm_pcf_indirect_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M6 CSM+PCF PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let snap = recorder.snapshot(48);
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
    full_json.push_str("  \"m6_csm_indirect\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", report.width);
    let _ = writeln!(full_json, "    \"height\": {},", report.height);
    let _ = writeln!(
        full_json,
        "    \"shadow_map_size\": {},",
        report.shadow_map_size
    );
    let _ = writeln!(
        full_json,
        "    \"cascade_count\": {},",
        report.cascade_count
    );
    let _ = writeln!(
        full_json,
        "    \"pcf_tap_count\": {},",
        report.pcf_tap_count
    );
    let _ = writeln!(
        full_json,
        "    \"split_view_z\": {:.2},",
        report.split_view_z
    );
    let _ = writeln!(
        full_json,
        "    \"device_max_work_group_count\": [{}, {}, {}],",
        report.device_max_work_group_count[0],
        report.device_max_work_group_count[1],
        report.device_max_work_group_count[2]
    );
    let _ = writeln!(
        full_json,
        "    \"safety_clamp_limit\": [{}, {}, {}],",
        report.safety_clamp_limit[0], report.safety_clamp_limit[1], report.safety_clamp_limit[2]
    );
    let _ = writeln!(
        full_json,
        "    \"raw_valid_dispatch\": [{}, {}, {}],",
        report.raw_indirect_dispatches[0].x,
        report.raw_indirect_dispatches[0].y,
        report.raw_indirect_dispatches[0].z
    );
    let _ = writeln!(
        full_json,
        "    \"raw_hostile_dispatch\": [{}, {}, {}],",
        report.raw_indirect_dispatches[1].x,
        report.raw_indirect_dispatches[1].y,
        report.raw_indirect_dispatches[1].z
    );
    let _ = writeln!(
        full_json,
        "    \"clamped_hostile_dispatch\": [{}, {}, {}],",
        report.clamped_indirect_dispatches[1].x,
        report.clamped_indirect_dispatches[1].y,
        report.clamped_indirect_dispatches[1].z
    );
    let _ = writeln!(
        full_json,
        "    \"passed_dispatches\": {},",
        report.passed_dispatches
    );
    let _ = writeln!(
        full_json,
        "    \"clamped_dispatches\": {},",
        report.clamped_dispatches
    );
    let _ = writeln!(
        full_json,
        "    \"indirect_compute_dispatches\": {},",
        report.indirect_compute_dispatches
    );
    let _ = writeln!(
        full_json,
        "    \"proof_threads_verified\": {},",
        report.proof_threads_verified
    );
    let _ = writeln!(
        full_json,
        "    \"canary_tag\": \"0x{:08x}\",",
        report.canary_tag
    );
    let _ = writeln!(full_json, "    \"pass_count\": {},", report.pass_count);
    let _ = writeln!(full_json, "    \"raw_barriers\": {},", report.raw_barriers);
    let _ = writeln!(
        full_json,
        "    \"emitted_barriers\": {},",
        report.emitted_barriers
    );
    let _ = writeln!(
        full_json,
        "    \"coalesced_barriers\": {},",
        report.coalesced_barriers
    );
    let _ = writeln!(
        full_json,
        "    \"near_cascade_px\": {},",
        report.near_cascade_px
    );
    let _ = writeln!(
        full_json,
        "    \"far_cascade_px\": {},",
        report.far_cascade_px
    );
    let _ = writeln!(
        full_json,
        "    \"near_shadow_px\": {},",
        report.near_shadow_px
    );
    let _ = writeln!(
        full_json,
        "    \"far_shadow_px\": {},",
        report.far_shadow_px
    );
    let _ = writeln!(
        full_json,
        "    \"soft_pcf_edge_px\": {},",
        report.soft_pcf_edge_px
    );
    let _ = writeln!(
        full_json,
        "    \"lit_ground_px\": {},",
        report.lit_ground_px
    );
    let _ = writeln!(
        full_json,
        "    \"shadow_contrast_ratio\": {:.4},",
        report.shadow_contrast_ratio
    );
    let _ = writeln!(
        full_json,
        "    \"covered_pixels\": {},",
        report.covered_pixels
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", report.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", report.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        report.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        report.depth_occlusion_inversions
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunks\": {},",
        report.readback_chunks
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunk_bytes\": {},",
        report.readback_chunk_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_exec_time_us\": {},",
        report.gpu_exec_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        report.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"{}\",",
        report.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"fb_sha256\": \"{}\",", report.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\"",
        report.ref_sha256_hex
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": {\"status\": \"skipped_vulkan_only\"}\n");
    }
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
        "[trace] wrote M6 CSM+PCF+Indirect hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m6_gpu_cull_hiz_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m6-gpu-cull-hiz-hardware",
        "AnotherLayer",
        "m6-gpu-cull-hiz",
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
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m6_gpu_cull_hiz(&mut vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M6 GPU Cull + Hi-Z execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m6-gpu-cull-hiz] `{}` {}x{} ({} Hi-Z mips R32_SFLOAT) | total_instances={} frustum_culled={} hiz_occluded={} surviving_drawn={} indirect_instance_count={} | ssim_vs_unculled={:.6} (diff_px={}, max_ch={}, inv={}, zero_visual_pop={}) | gpu_us={} wall_us={}",
        vk_dev.adapter_info().device_name,
        report.width,
        report.height,
        report.hiz_mip_levels,
        report.total_instances,
        report.frustum_culled,
        report.hiz_occluded,
        report.surviving_drawn,
        report.indirect_instance_count,
        report.ssim_vs_unculled,
        report.diff_pixels,
        report.max_channel_diff,
        report.depth_occlusion_inversions,
        report.zero_visual_pop,
        report.gpu_us,
        report.total_wall_time_us,
    );

    if report.total_instances < 256
        || report.frustum_culled == 0
        || report.hiz_occluded == 0
        || report.surviving_drawn == 0
        || report.indirect_instance_count != report.surviving_drawn
        || report.ssim_vs_unculled < 0.9995
        || !report.zero_visual_pop
        || report.depth_occlusion_inversions != 0
    {
        eprintln!(
            "FAIL: M6 GPU Cull + Hi-Z gates failed (total={}, frustum={}, hiz={}, surviving={}, indirect={}, ssim={:.6}, zero_pop={}, inv={})",
            report.total_instances,
            report.frustum_culled,
            report.hiz_occluded,
            report.surviving_drawn,
            report.indirect_instance_count,
            report.ssim_vs_unculled,
            report.zero_visual_pop,
            report.depth_occlusion_inversions,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&report.framebuffer_rgba8, report.width, report.height);
        let png_path = dir.join("m6_gpu_cull_hiz_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M6 GPU Cull + Hi-Z PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let snap = recorder.snapshot(48);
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
    full_json.push_str("  \"m6_gpu_cull_hiz\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", report.width);
    let _ = writeln!(full_json, "    \"height\": {},", report.height);
    let _ = writeln!(
        full_json,
        "    \"hiz_mip_levels\": {},",
        report.hiz_mip_levels
    );
    let _ = writeln!(
        full_json,
        "    \"total_instances\": {},",
        report.total_instances
    );
    let _ = writeln!(
        full_json,
        "    \"frustum_culled\": {},",
        report.frustum_culled
    );
    let _ = writeln!(full_json, "    \"hiz_occluded\": {},", report.hiz_occluded);
    let _ = writeln!(
        full_json,
        "    \"surviving_drawn\": {},",
        report.surviving_drawn
    );
    let _ = writeln!(
        full_json,
        "    \"indirect_instance_count\": {},",
        report.indirect_instance_count
    );
    let _ = writeln!(
        full_json,
        "    \"ssim_vs_unculled\": {:.6},",
        report.ssim_vs_unculled
    );
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", report.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        report.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        report.depth_occlusion_inversions
    );
    let _ = writeln!(
        full_json,
        "    \"zero_visual_pop\": {},",
        report.zero_visual_pop
    );
    let _ = writeln!(full_json, "    \"pass_count\": {},", report.pass_count);
    let _ = writeln!(full_json, "    \"raw_barriers\": {},", report.raw_barriers);
    let _ = writeln!(
        full_json,
        "    \"emitted_barriers\": {},",
        report.emitted_barriers
    );
    let _ = writeln!(
        full_json,
        "    \"coalesced_barriers\": {},",
        report.coalesced_barriers
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunks\": {},",
        report.readback_chunks
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunk_bytes\": {},",
        report.readback_chunk_bytes
    );
    let _ = writeln!(full_json, "    \"gpu_us\": {},", report.gpu_us);
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        report.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"{}\",",
        report.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"fb_sha256\": \"{}\",", report.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\"",
        report.ref_sha256_hex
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": {\"status\": \"skipped_vulkan_only\"}\n");
    }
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
        "[trace] wrote M6 GPU Cull + Hi-Z hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m6_tiled_ssao_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m6-tiled-ssao-hardware",
        "AnotherLayer",
        "m6-tiled-ssao",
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
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m6_tiled_ssao(&mut vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M6 Tiled + SSAO execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m6-tiled-ssao] `{}` {}x{} ({}x{} tiles = {}) | lights={} avg_per_tile={:.2} (min={}, max={}, zero={}) | ssao_open={:.3} ssao_crevice={:.3} contrast={:.2}x edge_bleed={:.4} | ssim_vs_unculled={:.6} (diff_px={}, max_ch={}, nan_inf={}, inv={}) | gpu_us={} wall_us={}",
        vk_dev.adapter_info().device_name,
        report.width,
        report.height,
        report.tiles_x,
        report.tiles_y,
        report.total_tiles,
        report.light_count,
        report.avg_lights_per_tile,
        report.min_lights_per_tile,
        report.max_lights_per_tile,
        report.tiles_culled_to_zero,
        report.ssao_open_mean,
        report.ssao_crevice_mean,
        report.ssao_crevice_contrast,
        report.ssao_edge_bleed_diff,
        report.ssim_vs_unculled,
        report.diff_pixels,
        report.max_channel_diff,
        report.nan_inf_pixels,
        report.depth_occlusion_inversions,
        report.gpu_us,
        report.total_wall_time_us,
    );

    if report.light_count < 64
        || report.avg_lights_per_tile >= 32.0
        || report.ssao_crevice_contrast <= 1.3
        || report.ssim_vs_unculled < 0.9995
        || report.nan_inf_pixels != 0
        || report.depth_occlusion_inversions != 0
    {
        eprintln!(
            "FAIL: M6 Tiled + SSAO gates failed (lights={}, avg={:.2}, contrast={:.2}x, ssim={:.6}, nan_inf={}, inv={})",
            report.light_count,
            report.avg_lights_per_tile,
            report.ssao_crevice_contrast,
            report.ssim_vs_unculled,
            report.nan_inf_pixels,
            report.depth_occlusion_inversions,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&report.framebuffer_rgba8, report.width, report.height);
        let png_path = dir.join("m6_tiled_ssao_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M6 Tiled + SSAO PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let snap = recorder.snapshot(48);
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
    full_json.push_str("  \"m6_tiled_ssao\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", report.width);
    let _ = writeln!(full_json, "    \"height\": {},", report.height);
    let _ = writeln!(full_json, "    \"tile_size\": {},", report.tile_size);
    let _ = writeln!(full_json, "    \"tiles_x\": {},", report.tiles_x);
    let _ = writeln!(full_json, "    \"tiles_y\": {},", report.tiles_y);
    let _ = writeln!(full_json, "    \"total_tiles\": {},", report.total_tiles);
    let _ = writeln!(full_json, "    \"light_count\": {},", report.light_count);
    let _ = writeln!(
        full_json,
        "    \"min_lights_per_tile\": {},",
        report.min_lights_per_tile
    );
    let _ = writeln!(
        full_json,
        "    \"max_lights_per_tile\": {},",
        report.max_lights_per_tile
    );
    let _ = writeln!(
        full_json,
        "    \"avg_lights_per_tile\": {:.4},",
        report.avg_lights_per_tile
    );
    let _ = writeln!(
        full_json,
        "    \"tiles_culled_to_zero\": {},",
        report.tiles_culled_to_zero
    );
    let _ = writeln!(
        full_json,
        "    \"total_tile_light_refs\": {},",
        report.total_tile_light_refs
    );
    let _ = writeln!(
        full_json,
        "    \"ssao_open_mean\": {:.4},",
        report.ssao_open_mean
    );
    let _ = writeln!(
        full_json,
        "    \"ssao_crevice_mean\": {:.4},",
        report.ssao_crevice_mean
    );
    let _ = writeln!(
        full_json,
        "    \"ssao_crevice_contrast\": {:.4},",
        report.ssao_crevice_contrast
    );
    let _ = writeln!(
        full_json,
        "    \"ssao_edge_bleed_diff\": {:.4},",
        report.ssao_edge_bleed_diff
    );
    let _ = writeln!(
        full_json,
        "    \"ssim_vs_unculled\": {:.6},",
        report.ssim_vs_unculled
    );
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", report.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        report.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"nan_inf_pixels\": {},",
        report.nan_inf_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        report.depth_occlusion_inversions
    );
    let _ = writeln!(full_json, "    \"pass_count\": {},", report.pass_count);
    let _ = writeln!(full_json, "    \"raw_barriers\": {},", report.raw_barriers);
    let _ = writeln!(
        full_json,
        "    \"emitted_barriers\": {},",
        report.emitted_barriers
    );
    let _ = writeln!(full_json, "    \"gpu_us\": {},", report.gpu_us);
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        report.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"{}\",",
        report.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"fb_sha256\": \"{}\",", report.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\"",
        report.ref_sha256_hex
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": {\"status\": \"skipped_vulkan_only\"}\n");
    }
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
        "[trace] wrote M6 Tiled + SSAO hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m6_skinning_particles_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m6-skinning-particles-hardware",
        "AnotherLayer",
        "m6-skinning-particles",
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
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m6_skinning_particles(&mut vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M6 Skinning + Particles execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m6-skinning-particles] `{}` {}x{} | bones={} verts={} tris={} frames={} | pos_err={:.7} nrm_err={:.7} oob_bones={} skin_nan={} | particles={} live_drawn={} (ind={}:{}) bounces={} respawns={} | ssim_vs_cpu={:.6} (diff_px={}, max_ch={}, nan_inf={}, inv={}) | gpu_us={} wall_us={}",
        vk_dev.adapter_info().device_name,
        report.width,
        report.height,
        report.bone_count,
        report.vertex_count,
        report.triangle_count,
        report.frames_simulated,
        report.max_pos_error,
        report.max_normal_error,
        report.oob_bone_indices,
        report.skin_nan_inf_count,
        report.particle_count,
        report.live_particles_drawn,
        report.indirect_vertex_count,
        report.indirect_instance_count,
        report.particle_bounces,
        report.particle_respawns,
        report.ssim_vs_cpu_ref,
        report.diff_pixels,
        report.max_channel_diff,
        report.nan_inf_pixels,
        report.depth_occlusion_inversions,
        report.gpu_us,
        report.total_wall_time_us,
    );

    if report.bone_count != 16
        || report.vertex_count < 2000
        || report.frames_simulated < 30
        || report.max_pos_error >= 1e-4
        || report.max_normal_error >= 1e-4
        || report.oob_bone_indices != 0
        || report.skin_nan_inf_count != 0
        || report.particle_count != 4096
        || report.live_particles_drawn == 0
        || report.live_particles_drawn >= report.particle_count as u32
        || report.indirect_vertex_count != 6
        || report.indirect_instance_count != report.live_particles_drawn
        || report.particle_bounces == 0
        || report.particle_respawns == 0
        || report.ssim_vs_cpu_ref < 0.9995
        || report.nan_inf_pixels != 0
        || report.depth_occlusion_inversions != 0
    {
        eprintln!(
            "FAIL: M6 Skinning + Particles gates failed (pos_err={:.7}, nrm_err={:.7}, oob={}, live={}, bounces={}, respawns={}, ssim={:.6}, nan_inf={}, inv={})",
            report.max_pos_error,
            report.max_normal_error,
            report.oob_bone_indices,
            report.live_particles_drawn,
            report.particle_bounces,
            report.particle_respawns,
            report.ssim_vs_cpu_ref,
            report.nan_inf_pixels,
            report.depth_occlusion_inversions,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&report.framebuffer_rgba8, report.width, report.height);
        let png_path = dir.join("m6_skinning_particles_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M6 Skinning + Particles PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let snap = recorder.snapshot(48);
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
    full_json.push_str("  \"m6_skinning_particles\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", report.width);
    let _ = writeln!(full_json, "    \"height\": {},", report.height);
    let _ = writeln!(full_json, "    \"bone_count\": {},", report.bone_count);
    let _ = writeln!(full_json, "    \"vertex_count\": {},", report.vertex_count);
    let _ = writeln!(
        full_json,
        "    \"triangle_count\": {},",
        report.triangle_count
    );
    let _ = writeln!(
        full_json,
        "    \"frames_simulated\": {},",
        report.frames_simulated
    );
    let _ = writeln!(
        full_json,
        "    \"particle_count\": {},",
        report.particle_count
    );
    let _ = writeln!(
        full_json,
        "    \"live_particles_drawn\": {},",
        report.live_particles_drawn
    );
    let _ = writeln!(
        full_json,
        "    \"indirect_vertex_count\": {},",
        report.indirect_vertex_count
    );
    let _ = writeln!(
        full_json,
        "    \"indirect_instance_count\": {},",
        report.indirect_instance_count
    );
    let _ = writeln!(
        full_json,
        "    \"particle_bounces\": {},",
        report.particle_bounces
    );
    let _ = writeln!(
        full_json,
        "    \"particle_respawns\": {},",
        report.particle_respawns
    );
    let _ = writeln!(
        full_json,
        "    \"oob_bone_indices\": {},",
        report.oob_bone_indices
    );
    let _ = writeln!(
        full_json,
        "    \"skin_nan_inf_count\": {},",
        report.skin_nan_inf_count
    );
    let _ = writeln!(
        full_json,
        "    \"max_pos_error\": {:.8},",
        report.max_pos_error
    );
    let _ = writeln!(
        full_json,
        "    \"max_normal_error\": {:.8},",
        report.max_normal_error
    );
    let _ = writeln!(
        full_json,
        "    \"particle_max_pos_error\": {:.8},",
        report.particle_max_pos_error
    );
    let _ = writeln!(
        full_json,
        "    \"ssim_vs_cpu_ref\": {:.6},",
        report.ssim_vs_cpu_ref
    );
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", report.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        report.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"nan_inf_pixels\": {},",
        report.nan_inf_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        report.depth_occlusion_inversions
    );
    let _ = writeln!(full_json, "    \"pass_count\": {},", report.pass_count);
    let _ = writeln!(full_json, "    \"raw_barriers\": {},", report.raw_barriers);
    let _ = writeln!(
        full_json,
        "    \"emitted_barriers\": {},",
        report.emitted_barriers
    );
    let _ = writeln!(full_json, "    \"gpu_us\": {},", report.gpu_us);
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        report.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"{}\",",
        report.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"fb_sha256\": \"{}\",", report.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\"",
        report.ref_sha256_hex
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": {\"status\": \"skipped_vulkan_only\"}\n");
    }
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
        "[trace] wrote M6 Skinning + Particles hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m6_taa_ibl_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m6-taa-ibl-hardware",
        "AnotherLayer",
        "m6-taa-ibl",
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
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m6_taa_ibl(&mut vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M6 TAA + IBL execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m6-taa-ibl] `{}` {}x{} | frames={} cube={}x{} ({} mips) tris={} | ssim_vs_4xssaa={:.6} (aliased={:.6} diff_px={} max_ch={}) | edge_var: {:.2} -> {:.2} (-{:.2}%) | mv_px={} max_mv={:.2} wake_ghosts={} (wake_max_ch={}) | sky_luma={:.3} spec_luma={:.3} nan_inf={} inv={} | gpu_us={} wall_us={}",
        vk_dev.adapter_info().device_name,
        report.width,
        report.height,
        report.frames_accumulated,
        report.cubemap_size,
        report.cubemap_size,
        report.cubemap_mip_levels,
        report.triangle_count,
        report.ssim_vs_4xssaa,
        report.ssim_aliased_vs_4xssaa,
        report.diff_pixels_vs_4xssaa,
        report.max_channel_diff_vs_4xssaa,
        report.aliased_edge_variance,
        report.taa_edge_variance,
        report.edge_aliasing_reduction_pct,
        report.motion_pixels_nonzero,
        report.max_motion_px,
        report.wake_ghost_pixels,
        report.wake_max_channel_diff,
        report.ibl_skybox_luma_mean,
        report.ibl_specular_luma_mean,
        report.nan_inf_pixels,
        report.depth_occlusion_inversions,
        report.gpu_us,
        report.total_wall_time_us,
    );

    if report.frames_accumulated != 16
        || report.cubemap_size < 64
        || report.cubemap_mip_levels < 5
        || report.ssim_vs_4xssaa < 0.995
        || report.edge_aliasing_reduction_pct <= 5.0
        || report.motion_pixels_nonzero == 0
        || report.wake_ghost_pixels != 0
        || report.nan_inf_pixels != 0
        || report.depth_occlusion_inversions != 0
    {
        eprintln!(
            "FAIL: M6 TAA + IBL gates failed (ssim={:.6}, edge_red={:.2}%, mv_px={}, wake_ghosts={}, nan_inf={}, inv={})",
            report.ssim_vs_4xssaa,
            report.edge_aliasing_reduction_pct,
            report.motion_pixels_nonzero,
            report.wake_ghost_pixels,
            report.nan_inf_pixels,
            report.depth_occlusion_inversions,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&report.framebuffer_rgba8, report.width, report.height);
        let png_path = dir.join("m6_taa_ibl_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M6 TAA + IBL PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let snap = recorder.snapshot(48);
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
    full_json.push_str("  \"m6_taa_ibl\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", report.width);
    let _ = writeln!(full_json, "    \"height\": {},", report.height);
    let _ = writeln!(
        full_json,
        "    \"frames_accumulated\": {},",
        report.frames_accumulated
    );
    let _ = writeln!(full_json, "    \"cubemap_size\": {},", report.cubemap_size);
    let _ = writeln!(
        full_json,
        "    \"cubemap_mip_levels\": {},",
        report.cubemap_mip_levels
    );
    let _ = writeln!(
        full_json,
        "    \"triangle_count\": {},",
        report.triangle_count
    );
    let _ = writeln!(
        full_json,
        "    \"ssim_vs_4xssaa\": {:.6},",
        report.ssim_vs_4xssaa
    );
    let _ = writeln!(
        full_json,
        "    \"ssim_aliased_vs_4xssaa\": {:.6},",
        report.ssim_aliased_vs_4xssaa
    );
    let _ = writeln!(
        full_json,
        "    \"diff_pixels_vs_4xssaa\": {},",
        report.diff_pixels_vs_4xssaa
    );
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff_vs_4xssaa\": {},",
        report.max_channel_diff_vs_4xssaa
    );
    let _ = writeln!(
        full_json,
        "    \"aliased_edge_variance\": {:.4},",
        report.aliased_edge_variance
    );
    let _ = writeln!(
        full_json,
        "    \"taa_edge_variance\": {:.4},",
        report.taa_edge_variance
    );
    let _ = writeln!(
        full_json,
        "    \"edge_aliasing_reduction_pct\": {:.4},",
        report.edge_aliasing_reduction_pct
    );
    let _ = writeln!(
        full_json,
        "    \"motion_pixels_nonzero\": {},",
        report.motion_pixels_nonzero
    );
    let _ = writeln!(
        full_json,
        "    \"max_motion_px\": {:.4},",
        report.max_motion_px
    );
    let _ = writeln!(
        full_json,
        "    \"wake_ghost_pixels\": {},",
        report.wake_ghost_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"wake_max_channel_diff\": {},",
        report.wake_max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"ibl_skybox_luma_mean\": {:.4},",
        report.ibl_skybox_luma_mean
    );
    let _ = writeln!(
        full_json,
        "    \"ibl_specular_luma_mean\": {:.4},",
        report.ibl_specular_luma_mean
    );
    let _ = writeln!(
        full_json,
        "    \"nan_inf_pixels\": {},",
        report.nan_inf_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        report.depth_occlusion_inversions
    );
    let _ = writeln!(full_json, "    \"pass_count\": {},", report.pass_count);
    let _ = writeln!(full_json, "    \"raw_barriers\": {},", report.raw_barriers);
    let _ = writeln!(
        full_json,
        "    \"emitted_barriers\": {},",
        report.emitted_barriers
    );
    let _ = writeln!(full_json, "    \"gpu_us\": {},", report.gpu_us);
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        report.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"{}\",",
        report.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"fb_sha256\": \"{}\",", report.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ssaa4x_sha256\": \"{}\"",
        report.ssaa4x_sha256_hex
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": {\"status\": \"skipped_vulkan_only\"}\n");
    }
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
        "[trace] wrote M6 TAA + IBL hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m7_volumetric_ssr_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m7-volumetric-ssr-hardware",
        "AnotherLayer",
        "m7-volumetric-ssr",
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
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m7_volumetric_ssr(&mut vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M7 Volumetric + SSR execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m7-volumetric-ssr] `{}` {}x{} | fog_steps={} ssr_steps={} tris={} | ssim_vs_oracle={:.6} (diff_px={} max_ch={}) | ssr_hits={} (oracle={}) ssr_luma={:.3} | shaft_lit={:.4} shaft_sh={:.4} contrast={:.2}x | peak_hdr={:.3} nan_inf={} inv={} | gpu_us={} wall_us={}",
        vk_dev.adapter_info().device_name,
        report.width,
        report.height,
        report.volumetric_steps,
        report.ssr_max_steps,
        report.triangle_count,
        report.ssim_vs_oracle,
        report.diff_pixels_vs_oracle,
        report.max_channel_diff_vs_oracle,
        report.ssr_hit_pixels,
        report.ssr_hit_pixels_oracle,
        report.ssr_mean_luma,
        report.volumetric_shaft_lit_luma,
        report.volumetric_shaft_shadow_luma,
        report.volumetric_shaft_contrast_ratio,
        report.peak_hdr_luma,
        report.nan_inf_pixels,
        report.depth_occlusion_inversions,
        report.gpu_us,
        report.total_wall_time_us,
    );

    if report.ssim_vs_oracle < 0.999
        || report.ssr_hit_pixels <= 40_000
        || report.volumetric_shaft_contrast_ratio < 1.5
        || report.nan_inf_pixels != 0
        || report.depth_occlusion_inversions != 0
    {
        eprintln!(
            "FAIL: M7 Volumetric + SSR gates failed (ssim={:.6}, ssr_hits={}, shaft_contrast={:.2}x, nan_inf={}, inv={})",
            report.ssim_vs_oracle,
            report.ssr_hit_pixels,
            report.volumetric_shaft_contrast_ratio,
            report.nan_inf_pixels,
            report.depth_occlusion_inversions,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&report.framebuffer_rgba8, report.width, report.height);
        let png_path = dir.join("m7_volumetric_ssr_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M7 Volumetric + SSR PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let snap = recorder.snapshot(48);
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
    full_json.push_str("  \"m7_volumetric_ssr\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", report.width);
    let _ = writeln!(full_json, "    \"height\": {},", report.height);
    let _ = writeln!(
        full_json,
        "    \"volumetric_steps\": {},",
        report.volumetric_steps
    );
    let _ = writeln!(
        full_json,
        "    \"ssr_max_steps\": {},",
        report.ssr_max_steps
    );
    let _ = writeln!(
        full_json,
        "    \"triangle_count\": {},",
        report.triangle_count
    );
    let _ = writeln!(
        full_json,
        "    \"ssr_hit_pixels\": {},",
        report.ssr_hit_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"ssr_hit_pixels_oracle\": {},",
        report.ssr_hit_pixels_oracle
    );
    let _ = writeln!(
        full_json,
        "    \"ssr_mean_luma\": {:.4},",
        report.ssr_mean_luma
    );
    let _ = writeln!(
        full_json,
        "    \"volumetric_shaft_lit_luma\": {:.4},",
        report.volumetric_shaft_lit_luma
    );
    let _ = writeln!(
        full_json,
        "    \"volumetric_shaft_shadow_luma\": {:.4},",
        report.volumetric_shaft_shadow_luma
    );
    let _ = writeln!(
        full_json,
        "    \"volumetric_shaft_contrast_ratio\": {:.4},",
        report.volumetric_shaft_contrast_ratio
    );
    let _ = writeln!(
        full_json,
        "    \"peak_hdr_luma\": {:.4},",
        report.peak_hdr_luma
    );
    let _ = writeln!(
        full_json,
        "    \"ssim_vs_oracle\": {:.6},",
        report.ssim_vs_oracle
    );
    let _ = writeln!(
        full_json,
        "    \"diff_pixels_vs_oracle\": {},",
        report.diff_pixels_vs_oracle
    );
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff_vs_oracle\": {},",
        report.max_channel_diff_vs_oracle
    );
    let _ = writeln!(
        full_json,
        "    \"nan_inf_pixels\": {},",
        report.nan_inf_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        report.depth_occlusion_inversions
    );
    let _ = writeln!(full_json, "    \"pass_count\": {},", report.pass_count);
    let _ = writeln!(full_json, "    \"raw_barriers\": {},", report.raw_barriers);
    let _ = writeln!(
        full_json,
        "    \"emitted_barriers\": {},",
        report.emitted_barriers
    );
    let _ = writeln!(full_json, "    \"gpu_us\": {},", report.gpu_us);
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        report.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"{}\",",
        report.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"fb_sha256\": \"{}\",", report.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"oracle_sha256\": \"{}\"",
        report.oracle_sha256_hex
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": {\"status\": \"skipped_vulkan_only\"}\n");
    }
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
        "[trace] wrote M7 Volumetric + SSR hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m7_rt_hybrid_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m7-rt-hybrid-hardware",
        "AnotherLayer",
        "m7-rt-hybrid",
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
    if !vk_dev.supports_hardware_ray_query() {
        eprintln!(
            "Vulkan device does not support VK_KHR_acceleration_structure / VK_KHR_ray_query"
        );
        return ExitCode::FAILURE;
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m7_rt_hybrid(&mut vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M7 RT Hybrid execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m7-rt-hybrid] `{}` {}x{} | blas={} tlas_inst={} tris={} | ssim_vs_oracle={:.6} (diff_px={} max_ch={}) | shadows_gpu={} (oracle={} contrast={:.2}x) | refl_hits_gpu={} (oracle={}) | offscreen_arch_refl_gpu={} (oracle={} primary={}) | nan_inf={} inv={} | gpu_us={} wall_us={}",
        vk_dev.adapter_info().device_name,
        report.width,
        report.height,
        report.blas_count,
        report.tlas_instance_count,
        report.total_tlas_triangles,
        report.ssim_vs_oracle,
        report.diff_pixels_vs_oracle,
        report.max_channel_diff_vs_oracle,
        report.shadowed_pixels_gpu,
        report.shadowed_pixels_oracle,
        report.shadow_contrast_ratio,
        report.reflection_hit_pixels_gpu,
        report.reflection_hit_pixels_oracle,
        report.offscreen_arch_reflection_hits_gpu,
        report.offscreen_arch_reflection_hits_oracle,
        report.offscreen_arch_primary_pixels,
        report.nan_inf_pixels,
        report.depth_occlusion_inversions,
        report.gpu_us,
        report.total_wall_time_us,
    );

    if report.ssim_vs_oracle < 0.999
        || report.shadowed_pixels_gpu < 20_000
        || report.offscreen_arch_reflection_hits_gpu < 2_000
        || report.offscreen_arch_primary_pixels != 0
        || report.nan_inf_pixels != 0
        || report.depth_occlusion_inversions != 0
    {
        eprintln!(
            "FAIL: M7 RT Hybrid gates failed (ssim={:.6}, shadows={}, arch_refl={}, arch_primary={}, nan_inf={}, inv={})",
            report.ssim_vs_oracle,
            report.shadowed_pixels_gpu,
            report.offscreen_arch_reflection_hits_gpu,
            report.offscreen_arch_primary_pixels,
            report.nan_inf_pixels,
            report.depth_occlusion_inversions,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&report.framebuffer_rgba8, report.width, report.height);
        let png_path = dir.join("m7_rt_hybrid_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M7 RT Hybrid PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let snap = recorder.snapshot(48);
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
    full_json.push_str("  \"m7_rt_hybrid\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", report.width);
    let _ = writeln!(full_json, "    \"height\": {},", report.height);
    let _ = writeln!(full_json, "    \"blas_count\": {},", report.blas_count);
    let _ = writeln!(
        full_json,
        "    \"tlas_instance_count\": {},",
        report.tlas_instance_count
    );
    let _ = writeln!(
        full_json,
        "    \"total_tlas_triangles\": {},",
        report.total_tlas_triangles
    );
    let _ = writeln!(
        full_json,
        "    \"shadowed_pixels_gpu\": {},",
        report.shadowed_pixels_gpu
    );
    let _ = writeln!(
        full_json,
        "    \"shadowed_pixels_oracle\": {},",
        report.shadowed_pixels_oracle
    );
    let _ = writeln!(
        full_json,
        "    \"shadow_contrast_ratio\": {:.4},",
        report.shadow_contrast_ratio
    );
    let _ = writeln!(
        full_json,
        "    \"reflection_hit_pixels_gpu\": {},",
        report.reflection_hit_pixels_gpu
    );
    let _ = writeln!(
        full_json,
        "    \"reflection_hit_pixels_oracle\": {},",
        report.reflection_hit_pixels_oracle
    );
    let _ = writeln!(
        full_json,
        "    \"offscreen_arch_reflection_hits_gpu\": {},",
        report.offscreen_arch_reflection_hits_gpu
    );
    let _ = writeln!(
        full_json,
        "    \"offscreen_arch_reflection_hits_oracle\": {},",
        report.offscreen_arch_reflection_hits_oracle
    );
    let _ = writeln!(
        full_json,
        "    \"offscreen_arch_primary_pixels\": {},",
        report.offscreen_arch_primary_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"ssim_vs_oracle\": {:.6},",
        report.ssim_vs_oracle
    );
    let _ = writeln!(
        full_json,
        "    \"diff_pixels_vs_oracle\": {},",
        report.diff_pixels_vs_oracle
    );
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff_vs_oracle\": {},",
        report.max_channel_diff_vs_oracle
    );
    let _ = writeln!(
        full_json,
        "    \"nan_inf_pixels\": {},",
        report.nan_inf_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        report.depth_occlusion_inversions
    );
    let _ = writeln!(full_json, "    \"pass_count\": {},", report.pass_count);
    let _ = writeln!(full_json, "    \"raw_barriers\": {},", report.raw_barriers);
    let _ = writeln!(
        full_json,
        "    \"emitted_barriers\": {},",
        report.emitted_barriers
    );
    let _ = writeln!(full_json, "    \"gpu_us\": {},", report.gpu_us);
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        report.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"{}\",",
        report.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"fb_sha256\": \"{}\",", report.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"oracle_sha256\": \"{}\"",
        report.oracle_sha256_hex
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M7 RT Hybrid hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m7_meshlet_lod_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m7-meshlet-lod-hardware",
        "AnotherLayer",
        "m7-meshlet-lod",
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

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m7_meshlet_lod(&mut vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M7 Meshlet LOD execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m7-meshlet-lod] `{}` {}x{} | objs={} meshlets={} active_lod={} (LOD0={} LOD1={} LOD2={}) | frustum_culled={} backface_culled={} surviving={} (ind_cnt={} ref_cnt={} indirect_count_api={}) | tris: lod0_base={} active_lod={} drawn={} (savings_vs_lod0={:.2}%, savings_vs_active={:.2}%) | ssim_vs_unculled={:.6} (diff_px={} max_ch={}) | nan_inf={} inv={} | gpu_us={} wall_us={}",
        vk_dev.adapter_info().device_name,
        report.width,
        report.height,
        report.object_count,
        report.total_meshlets_authored,
        report.active_lod_meshlets,
        report.lod0_clusters_active,
        report.lod1_clusters_active,
        report.lod2_clusters_active,
        report.frustum_culled_clusters,
        report.backface_culled_clusters,
        report.surviving_meshlets_drawn,
        report.indirect_draw_count,
        report.ref_indirect_draw_count,
        report.used_draw_indirect_count,
        report.all_lod0_baseline_tris,
        report.active_lod_tris,
        report.surviving_drawn_tris,
        report.triangle_savings_vs_lod0_pct,
        report.triangle_savings_vs_active_lod_pct,
        report.ssim_vs_unculled,
        report.diff_pixels_vs_unculled,
        report.max_channel_diff_vs_unculled,
        report.nan_inf_pixels,
        report.depth_occlusion_inversions,
        report.gpu_us,
        report.total_wall_time_us,
    );

    if report.object_count < 32
        || report.active_lod_meshlets < 256
        || report.lod0_clusters_active == 0
        || report.lod1_clusters_active == 0
        || report.lod2_clusters_active == 0
        || report.frustum_culled_clusters == 0
        || report.backface_culled_clusters == 0
        || report.surviving_meshlets_drawn != report.indirect_draw_count
        || report.triangle_savings_vs_lod0_pct < 40.0
        || report.triangle_savings_vs_active_lod_pct < 40.0
        || report.ssim_vs_unculled < 0.999
        || report.diff_pixels_vs_unculled != 0
        || report.nan_inf_pixels != 0
        || report.depth_occlusion_inversions != 0
    {
        eprintln!(
            "FAIL: M7 Meshlet LOD gates failed (objs={}, active={}, savings_lod0={:.2}%, savings_active={:.2}%, ssim={:.6}, diff_px={}, nan_inf={}, inv={})",
            report.object_count,
            report.active_lod_meshlets,
            report.triangle_savings_vs_lod0_pct,
            report.triangle_savings_vs_active_lod_pct,
            report.ssim_vs_unculled,
            report.diff_pixels_vs_unculled,
            report.nan_inf_pixels,
            report.depth_occlusion_inversions,
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&report.framebuffer_rgba8, report.width, report.height);
        let png_path = dir.join("m7_meshlet_lod_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 M7 Meshlet LOD PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let snap = recorder.snapshot(48);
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
    full_json.push_str("  \"m7_meshlet_lod\": {\n");
    let _ = writeln!(full_json, "    \"width\": {},", report.width);
    let _ = writeln!(full_json, "    \"height\": {},", report.height);
    let _ = writeln!(full_json, "    \"object_count\": {},", report.object_count);
    let _ = writeln!(
        full_json,
        "    \"total_meshlets_authored\": {},",
        report.total_meshlets_authored
    );
    let _ = writeln!(
        full_json,
        "    \"active_lod_meshlets\": {},",
        report.active_lod_meshlets
    );
    let _ = writeln!(
        full_json,
        "    \"lod_rejected_meshlets\": {},",
        report.lod_rejected_meshlets
    );
    let _ = writeln!(
        full_json,
        "    \"lod0_clusters_active\": {},",
        report.lod0_clusters_active
    );
    let _ = writeln!(
        full_json,
        "    \"lod1_clusters_active\": {},",
        report.lod1_clusters_active
    );
    let _ = writeln!(
        full_json,
        "    \"lod2_clusters_active\": {},",
        report.lod2_clusters_active
    );
    let _ = writeln!(
        full_json,
        "    \"frustum_culled_clusters\": {},",
        report.frustum_culled_clusters
    );
    let _ = writeln!(
        full_json,
        "    \"backface_culled_clusters\": {},",
        report.backface_culled_clusters
    );
    let _ = writeln!(
        full_json,
        "    \"surviving_meshlets_drawn\": {},",
        report.surviving_meshlets_drawn
    );
    let _ = writeln!(
        full_json,
        "    \"indirect_draw_count\": {},",
        report.indirect_draw_count
    );
    let _ = writeln!(
        full_json,
        "    \"ref_indirect_draw_count\": {},",
        report.ref_indirect_draw_count
    );
    let _ = writeln!(
        full_json,
        "    \"all_lod0_baseline_tris\": {},",
        report.all_lod0_baseline_tris
    );
    let _ = writeln!(
        full_json,
        "    \"active_lod_tris\": {},",
        report.active_lod_tris
    );
    let _ = writeln!(
        full_json,
        "    \"frustum_culled_tris\": {},",
        report.frustum_culled_tris
    );
    let _ = writeln!(
        full_json,
        "    \"backface_culled_tris\": {},",
        report.backface_culled_tris
    );
    let _ = writeln!(
        full_json,
        "    \"surviving_drawn_tris\": {},",
        report.surviving_drawn_tris
    );
    let _ = writeln!(
        full_json,
        "    \"triangle_savings_vs_lod0_pct\": {:.4},",
        report.triangle_savings_vs_lod0_pct
    );
    let _ = writeln!(
        full_json,
        "    \"triangle_savings_vs_active_lod_pct\": {:.4},",
        report.triangle_savings_vs_active_lod_pct
    );
    let _ = writeln!(
        full_json,
        "    \"used_draw_indirect_count\": {},",
        report.used_draw_indirect_count
    );
    let _ = writeln!(
        full_json,
        "    \"ssim_vs_unculled\": {:.6},",
        report.ssim_vs_unculled
    );
    let _ = writeln!(
        full_json,
        "    \"diff_pixels_vs_unculled\": {},",
        report.diff_pixels_vs_unculled
    );
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff_vs_unculled\": {},",
        report.max_channel_diff_vs_unculled
    );
    let _ = writeln!(
        full_json,
        "    \"nan_inf_pixels\": {},",
        report.nan_inf_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        report.depth_occlusion_inversions
    );
    let _ = writeln!(full_json, "    \"pass_count\": {},", report.pass_count);
    let _ = writeln!(full_json, "    \"raw_barriers\": {},", report.raw_barriers);
    let _ = writeln!(
        full_json,
        "    \"emitted_barriers\": {},",
        report.emitted_barriers
    );
    let _ = writeln!(full_json, "    \"gpu_us\": {},", report.gpu_us);
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        report.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"fb_fnv1a_64\": \"0x{:016x}\",",
        report.fb_fnv1a_64
    );
    let _ = writeln!(full_json, "    \"fb_sha256\": \"{}\",", report.fb_sha256);
    let _ = writeln!(full_json, "    \"ref_sha256\": \"{}\"", report.ref_sha256);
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M7 Meshlet LOD hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn run_m7_shader_isa_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m7-shader-isa-hardware",
        "AnotherLayer",
        "m7-shader-isa",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let res = match execute_m7_shader_isa_parity(&vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M7 Shader ISA parity failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "[m7-shader-isa] `{}` lanes={} | bitfield_mm={} frexp_ldexp_mm={} dref_mm={} gather4_mm={} total_mm={} | dref_pass={}/64 frag_dref_mod={} max_diff={:.6} ({} us)",
        vk_dev.adapter_info().device_name,
        res.lane_count,
        res.bitfield_mismatches,
        res.frexp_ldexp_mismatches,
        res.dref_mismatches,
        res.gather4_mismatches,
        res.total_mismatches,
        res.dref_pass_count,
        res.fragment_dref_module_ok,
        res.max_abs_float_diff,
        res.exec_time_us,
    );
    if res.total_mismatches != 0 || !res.fragment_dref_module_ok {
        return ExitCode::FAILURE;
    }
    let _ = out_path;
    ExitCode::SUCCESS
}

fn run_m4_3d_graphics_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-3d-graphics-hardware",
        "AnotherLayer",
        "m4-3d-graphics-live",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    // D3D12 is optional off Windows; this probe only needs Vulkan.
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("D3D12 unavailable, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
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
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let mut streaming = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vert_shader = match compile_m4_3d_vertex_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 3D vertex shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let frag_shader = match compile_m4_3d_fragment_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 3D fragment shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-3d] compiled VS `{}` ({} RDNA2 insns -> {} SPIR-V words) + FS `{}` ({} RDNA2 insns -> {} SPIR-V words, image_sample_ops={})",
        vert_shader.name,
        vert_shader.rdna2_instruction_count,
        vert_shader.spirv.words.len(),
        frag_shader.name,
        frag_shader.rdna2_instruction_count,
        frag_shader.spirv.words.len(),
        frag_shader.ir_module.telemetry.image_sample_ops
    );

    let run_res = match execute_rdna2_3d_graphics(
        &vk_dev,
        &mut streaming,
        &mut alloc,
        &vert_shader,
        &frag_shader,
        Some(&recorder),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("RDNA2 3D graphics pipeline GPU execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-3d] PASS `{}` {}x{} | verts={} indices={} covered={} | SSIM={:.6} diff_px={} max_ch={} inversions={} | chunks={} ({} B/chunk) | pooled_align={} B (saved={} B) | gpu_us={} wall_us={} | swapchain={} ({})",
        vk_dev.adapter_info().device_name,
        run_res.width,
        run_res.height,
        run_res.vertex_count,
        run_res.index_count,
        run_res.covered_pixels,
        run_res.ssim,
        run_res.diff_pixels,
        run_res.max_channel_diff,
        run_res.depth_occlusion_inversions,
        run_res.readback_chunks,
        run_res.readback_chunk_bytes,
        run_res.small_tex_aligned_bytes,
        run_res.small_tex_saved_alignment_bytes,
        run_res.gpu_exec_time_us,
        run_res.total_wall_time_us,
        run_res.swapchain_format.as_str(),
        run_res.swapchain_present_mode.as_str(),
    );

    if run_res.ssim < 0.995 || run_res.depth_occlusion_inversions != 0 {
        eprintln!(
            "FAIL: 3D graphics parity failed (SSIM={:.6}, inversions={}, diff_px={})",
            run_res.ssim, run_res.depth_occlusion_inversions, run_res.diff_pixels
        );
        return ExitCode::FAILURE;
    }
    if alloc.readback_cap_hits() != 0 {
        eprintln!(
            "FAIL: chunked 3D readback triggered {} cap hit(s)",
            alloc.readback_cap_hits()
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&run_res.framebuffer_rgba8, M4_3D_WIDTH, M4_3D_HEIGHT);
        let png_path = dir.join("m4_3d_graphics_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 3D preview PNG: {} ({} B)",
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

    let mut full_json = String::with_capacity(base_json.len() + 3072);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m4_3d_graphics\": {\n");
    let _ = writeln!(full_json, "    \"wave_target\": \"wave32\",");
    let _ = writeln!(full_json, "    \"width\": {},", run_res.width);
    let _ = writeln!(full_json, "    \"height\": {},", run_res.height);
    let _ = writeln!(full_json, "    \"depth_format\": \"VK_FORMAT_D32_SFLOAT\",");
    let _ = writeln!(
        full_json,
        "    \"depth_compare_op\": \"VK_COMPARE_OP_LESS\","
    );
    let _ = writeln!(
        full_json,
        "    \"vs_rdna2_instructions\": {},",
        vert_shader.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"vs_spirv_words\": {},",
        vert_shader.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"fs_rdna2_instructions\": {},",
        frag_shader.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"fs_spirv_words\": {},",
        frag_shader.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"image_sample_ops\": {},",
        frag_shader.ir_module.telemetry.image_sample_ops
    );
    let _ = writeln!(full_json, "    \"vertex_count\": {},", run_res.vertex_count);
    let _ = writeln!(full_json, "    \"index_count\": {},", run_res.index_count);
    let _ = writeln!(
        full_json,
        "    \"covered_pixels\": {},",
        run_res.covered_pixels
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", run_res.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", run_res.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        run_res.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        run_res.depth_occlusion_inversions
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunks\": {},",
        run_res.readback_chunks
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunk_bytes\": {},",
        run_res.readback_chunk_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        alloc.readback_cap_hits()
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_aligned_bytes\": {},",
        run_res.small_tex_aligned_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_saved_alignment_bytes\": {},",
        run_res.small_tex_saved_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"observed_vendor_alignment_bytes\": {},",
        run_res.observed_vendor_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"effective_small_tex_alignment_bytes\": {},",
        run_res.effective_small_tex_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_exec_time_us\": {},",
        run_res.gpu_exec_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        run_res.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        run_res.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"gpu_sha256\": \"{}\",", run_res.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_fnv1a_64\": \"{}\",",
        run_res.ref_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\",",
        run_res.ref_sha256_hex
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_format\": \"{}\",",
        run_res.swapchain_format.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_present_mode\": \"{}\",",
        run_res.swapchain_present_mode.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_vrr_supported\": {},",
        run_res.swapchain_vrr_supported
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_hdr_supported\": {}",
        run_res.swapchain_hdr_supported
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
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write trace {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }
    println!(
        "[trace] wrote M4 3D graphics hardware telemetry to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SoakPhase {
    Baseline,
    ExternalSurge,
    Recovery,
}

impl SoakPhase {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::ExternalSurge => "external_surge",
            Self::Recovery => "recovery",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Soak30MinSchedule {
    duration_secs: u64,
    sample_interval_secs: u64,
    cycles: u32,
    sub_tick_secs: u64,
}

impl Soak30MinSchedule {
    fn new(duration_secs: u64, sample_interval_secs: u64, cycles: u32) -> Result<Self, String> {
        if duration_secs == 0 || sample_interval_secs == 0 || cycles == 0 {
            return Err("duration_secs, sample_interval_secs, and cycles must be > 0".to_owned());
        }
        if duration_secs < sample_interval_secs {
            return Err("duration_secs must be >= sample_interval_secs".to_owned());
        }
        let sub_tick_secs = (sample_interval_secs / 6).clamp(1, 10);
        Ok(Self {
            duration_secs,
            sample_interval_secs,
            cycles,
            sub_tick_secs,
        })
    }

    fn interval_count(&self) -> usize {
        (self.duration_secs / self.sample_interval_secs) as usize
    }

    fn total_sample_count(&self) -> usize {
        self.interval_count() + 1
    }

    fn sub_ticks_per_interval(&self) -> usize {
        (self.sample_interval_secs / self.sub_tick_secs).max(1) as usize
    }

    /// Maps an elapsed interval start second into `(cycle_index, SoakPhase)`.
    /// Each 5-minute (`300s`) cycle follows: min 0-1 Baseline, min 2-3 ExternalSurge, min 4 Recovery.
    fn phase_at_second(&self, elapsed_secs: u64) -> (usize, SoakPhase) {
        let cycle_secs = (self.duration_secs / u64::from(self.cycles)).max(1);
        let cycle_idx = ((elapsed_secs / cycle_secs) as usize).min(self.cycles as usize - 1);
        let in_cycle = elapsed_secs.saturating_sub((cycle_idx as u64) * cycle_secs);
        let surge_start = (cycle_secs * 2) / 5;
        let recovery_start = (cycle_secs * 4) / 5;
        let phase = if in_cycle < surge_start {
            SoakPhase::Baseline
        } else if in_cycle < recovery_start {
            SoakPhase::ExternalSurge
        } else {
            SoakPhase::Recovery
        };
        (cycle_idx, phase)
    }
}

struct Soak30MinSample {
    tick: usize,
    elapsed_secs: f64,
    time_ms: f64,
    cycle_index: usize,
    phase: &'static str,
    frame_ms: f64,
    budget_mib: f64,
    al_workload_mib: f64,
    external_load_mib: f64,
    used_mib: f64,
    headroom_mib: f64,
    raw_utilization: f32,
    smoothed_utilization: f32,
    pressure_0_1: f32,
    reported_budget_clamp_ratio: f32,
    reuse_cap_mib: f64,
    reuse_cached_mib: f64,
    reuse_evictions: u64,
    sub_ticks_in_interval: u64,
    async_uploads_in_interval: u64,
    readbacks_in_interval: u64,
    watchdog_slope_mib_per_min: f64,
    watchdog_verdict: &'static str,
    tier: &'static str,
}

fn run_soak_gpu_subtick(
    engine: &mut VulkanStreamingEngine<'_>,
    sub_tick_idx: u64,
    reuse_block_bytes: u64,
    refill_pool: bool,
    small_tex_pixels: &[u8],
    small_tex_ring: &mut Vec<u64>,
    recorder: &FlightRecorder,
) -> Result<(u64, u64), al_core::AlError> {
    let batch_blocks = if refill_pool { 16 } else { 4 };
    let mut in_flight = Vec::with_capacity(batch_blocks);
    let mut pattern = vec![0u8; 4096];
    for (idx, b) in pattern.iter_mut().enumerate() {
        *b = ((sub_tick_idx as usize + idx) & 0xFF) as u8;
    }

    let mut uploads_done = 0u64;
    let mut max_fence = 0u64;
    for b_idx in 0..batch_blocks {
        let blk = engine.acquire_placed_buffer(reuse_block_bytes, Some(recorder))?;
        let fence = engine.upload_buffer_async(&blk, 0, &pattern, Some(recorder))?;
        uploads_done += 1;
        max_fence = max_fence.max(fence);
        if b_idx == 0 {
            in_flight.push((blk, fence, true));
        } else {
            in_flight.push((blk, fence, false));
        }
    }

    let (small_tex, tex_fence) =
        engine.alloc_and_upload_small_texture(32, 32, small_tex_pixels, Some(recorder))?;
    uploads_done += 1;
    max_fence = max_fence.max(tex_fence);
    small_tex_ring.push(small_tex.id);
    if small_tex_ring.len() > 8 {
        let old_id = small_tex_ring.remove(0);
        engine.free_small_texture(old_id, Some(recorder))?;
    }

    engine.wait_fence(max_fence)?;

    let mut readbacks_done = 0u64;
    for (blk, fence, verify_readback) in in_flight {
        if verify_readback {
            let rb = engine.readback_buffer_capped(&blk, 0, 4096, Some(recorder))?;
            if rb != pattern {
                return Err(al_core::AlError::new(
                    al_core::ErrorKind::BackendFailure,
                    "rhi::soak_30min",
                    "HOST_CACHED readback payload mismatch",
                ));
            }
            readbacks_done += 1;
        }
        engine.retire_placed_buffer(blk, fence, Some(recorder))?;
    }

    if sub_tick_idx == 1 {
        let oversized = engine.acquire_placed_buffer(5 * 1024 * 1024, Some(recorder))?;
        let cap_err = engine
            .readback_buffer_capped(&oversized, 0, 5 * 1024 * 1024, Some(recorder))
            .expect_err("5 MiB readback must hit 4 MiB cap");
        let kind = cap_err.kind();
        engine.destroy_placed_block_now(oversized, Some(recorder));
        if kind != al_core::ErrorKind::BudgetExhausted {
            return Err(al_core::AlError::new(
                al_core::ErrorKind::BackendFailure,
                "rhi::soak_30min",
                format!("unexpected readback cap error: {cap_err}"),
            ));
        }
    }

    Ok((uploads_done, readbacks_done))
}

const SOAK_SLAB_BYTES: u64 = 64 * 1024 * 1024;
const SOAK_MIN_HEADROOM: u64 = 800 * 1024 * 1024;
const SOAK_MAX_UTIL: f64 = 0.885;

/// Return the external target and next allocation size in bytes. Both standard
/// schedules have six sub-ticks per interval. Ramp in the first surge interval
/// so the controller has a second interval to observe sustained pressure.
fn soak_surge_plan(budget: u64, used: u64) -> (u64, u64) {
    let target_slabs = (budget as f64 * 0.27) as u64 / SOAK_SLAB_BYTES;
    let limit =
        ((budget as f64 * SOAK_MAX_UTIL) as u64).min(budget.saturating_sub(SOAK_MIN_HEADROOM));
    let safe_slabs = limit.saturating_sub(used) / SOAK_SLAB_BYTES;
    // Keep the original 320 MiB step on smaller devices when it fits.
    let step_slabs = target_slabs.div_ceil(6).max(5).min(safe_slabs);
    (target_slabs * SOAK_SLAB_BYTES, step_slabs * SOAK_SLAB_BYTES)
}

/// Computes the dynamic baseline streaming cache target (60% of live VRAM budget,
/// floored at 4 slabs) and corresponding slab count (`>= 1`) with no arbitrary cap.
fn compute_soak_warmup_slabs(budget_bytes: u64, slab_bytes: u64) -> (u64, usize) {
    let safe_slab = slab_bytes.max(1);
    let base_streaming_target =
        (((budget_bytes as f64) * 0.60) as u64 / safe_slab).max(4) * safe_slab;
    let base_slab_count = ((base_streaming_target / safe_slab) as usize).max(1);
    (base_streaming_target, base_slab_count)
}

/// Always persists the JSON trace to `out_path` BEFORE surfacing any gate error.
fn finalize_soak_30min_trace(
    out_path: &std::path::Path,
    full_json: &str,
    gate_result: Result<(), String>,
) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|err| format!("Failed to create trace directory: {err}"))?;
        }
    }
    fs::write(out_path, full_json)
        .map_err(|err| format!("Failed to write {}: {err}", out_path.display()))?;
    gate_result
}

fn run_m5_30min_soak_probe(
    out_path: PathBuf,
    duration_secs: u64,
    sample_interval_secs: u64,
    cycles: u32,
) -> ExitCode {
    let schedule = match Soak30MinSchedule::new(duration_secs, sample_interval_secs, cycles) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Invalid --m5-30min-soak schedule: {err}");
            return ExitCode::FAILURE;
        }
    };

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m5-30min-soak-hardware",
        "AnotherLayer",
        "m5-30min-soak-live",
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

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet AnotherLayer baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    // D3D12 is optional off Windows; the soak only needs Vulkan.
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("D3D12 unavailable, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let wsi_caps = probe_host_wsi(Some(&vk_dev));
    let vendor_profile = VendorDriverProfile::from_adapter(
        vk_dev.adapter_info().vendor_id,
        &vk_dev.adapter_info().device_name,
    );

    let mut engine = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(eng) => eng,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let base_budget = match vk_dev.query_memory_budget() {
        Ok(b) if b.is_valid() => b,
        Ok(_) => {
            eprintln!("VK_EXT_memory_budget reported zero budget");
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut ctrl = match AdaptiveVramController::new(AdaptiveBudgetConfig {
        ema_alpha: 0.40,
        enter_elevated_ratio: 0.82,
        exit_elevated_ratio: 0.74,
        enter_critical_ratio: 0.92,
        exit_critical_ratio: 0.85,
        hysteresis_dwell_frames: 3,
        min_reported_budget_scale: 0.65,
    }) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("AdaptiveVramController config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut full_watchdog = match MemoryGrowthWatchdog::new(WatchdogConfig::default()) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("MemoryGrowthWatchdog config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut steady_watchdog = match MemoryGrowthWatchdog::new(WatchdogConfig {
        window_capacity: 64,
        min_samples: 6,
        leak_slope_threshold_mib_per_min: 0.50,
        min_net_growth_mib: 12.0,
        required_consecutive_intervals: 4,
        max_steady_step_jump_mib: 128.0,
        min_free_reset_drop_mib: 64.0,
    }) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("Steady MemoryGrowthWatchdog config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    let slab_bytes = SOAK_SLAB_BYTES;
    let (base_streaming_target, base_slab_count) =
        compute_soak_warmup_slabs(base_budget.budget_bytes, slab_bytes);
    let (initial_target, _) = soak_surge_plan(base_budget.budget_bytes, base_budget.used_bytes);

    let upload_chunk = vec![0x5Au8; 64 * 1024];
    let small_tex_pixels = vec![0x7Fu8; 32 * 32 * 4];
    let mut streaming_slabs: Vec<VulkanPlacedBlock> = Vec::new();
    let mut small_tex_ring: Vec<u64> = Vec::new();
    let reuse_block_bytes: u64 = 2 * 1024 * 1024;

    // Warm up the 32 MiB bounded reuse pool and initial streaming cache.
    if let Err(err) = run_soak_gpu_subtick(
        &mut engine,
        0,
        reuse_block_bytes,
        true,
        &small_tex_pixels,
        &mut small_tex_ring,
        &recorder,
    ) {
        eprintln!("Warmup subtick failed: {err}");
        return ExitCode::FAILURE;
    }
    if let Err(err) = sync_streaming_cache(
        &mut engine,
        &mut streaming_slabs,
        base_streaming_target,
        slab_bytes,
        base_slab_count,
        &upload_chunk,
        &recorder,
    ) {
        eprintln!("Initial streaming cache warmup failed: {err}");
        return ExitCode::FAILURE;
    }

    let mut external_pressure: Option<ExternalVulkanPressure> = None;
    let mut samples = Vec::with_capacity(schedule.total_sample_count());
    let mut cycle_entered = vec![false; schedule.cycles as usize];
    let mut cycle_recovery_minute: Vec<Option<usize>> = vec![None; schedule.cycles as usize];
    let mut peak_used_mib = 0.0f64;
    let mut peak_external_mib = 0.0f64;
    let mut min_headroom_mib = f64::MAX;
    let mut peak_pressure = 0.0f32;
    let mut peak_d3d_used_bytes = 0u64;
    let mut total_readbacks = 0u64;
    let mut total_sub_ticks = 0u64;

    println!(
        "[m5-30min-soak] `{}` duration={}s interval={}s cycles={} ({} samples) | wsi={} | budget={} MiB | base_streaming={} MiB | initial_ext_target={} MiB",
        vk_dev.adapter_info().device_name,
        schedule.duration_secs,
        schedule.sample_interval_secs,
        schedule.cycles,
        schedule.total_sample_count(),
        wsi_caps.platform.as_str(),
        base_budget.budget_bytes / (1024 * 1024),
        base_streaming_target / (1024 * 1024),
        initial_target / (1024 * 1024),
    );
    let _ = std::io::stdout().flush();

    let soak_start = Instant::now();

    // Sample 0 (t = 0s baseline)
    let t0_budget = vk_dev.query_memory_budget().unwrap_or(base_budget);
    let t0_actuators = match ctrl.update(&t0_budget) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("Initial AdaptiveVramController update failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(Ok((_, d3d_used, _, _))) = d3d_dev.as_ref().map(|d| d.query_video_memory_details())
    {
        peak_d3d_used_bytes = peak_d3d_used_bytes.max(d3d_used);
    }
    let t0_stats = engine.stats();
    let t0_allocs =
        (streaming_slabs.len() + small_tex_ring.len() + t0_stats.reuse_pool_cached_blocks) as u64;
    let t0_sample = MemorySample {
        timestamp_ms: 0.0,
        vram_used_bytes: t0_budget.used_bytes,
        vram_budget_bytes: t0_budget.budget_bytes,
        ram_working_set_bytes: (small_tex_ring.len() as u64) * 4096 + 16 * 1024 * 1024,
        active_allocations: t0_allocs,
        reuse_cache_bytes: t0_stats.reuse_pool_cached_bytes,
    };
    let t0_wd = match full_watchdog.record_sample(t0_sample, Some(&recorder)) {
        Ok(st) => st,
        Err(err) => {
            eprintln!("t=0 full watchdog failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let t0_steady_wd = match steady_watchdog.record_sample(t0_sample, Some(&recorder)) {
        Ok(st) => st,
        Err(err) => {
            eprintln!("t=0 steady watchdog failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    recorder.record_vram_budget_sample(
        t0_budget.budget_bytes,
        t0_budget.used_bytes,
        f64::from(t0_actuators.throttle_factor),
        f64::from(t0_actuators.reported_budget_clamp_ratio),
    );
    recorder.record_frame_sample(0.50, 500, 500, 2, 0);

    let baseline_vram_mib = t0_budget.used_bytes as f64 / (1024.0 * 1024.0);
    let t0_budget_mib = t0_budget.budget_bytes as f64 / (1024.0 * 1024.0);
    let t0_headroom_mib = t0_budget.headroom_bytes() as f64 / (1024.0 * 1024.0);
    peak_used_mib = peak_used_mib.max(baseline_vram_mib);
    min_headroom_mib = min_headroom_mib.min(t0_headroom_mib);

    println!(
        "  [M00/{:02} C1 baseline] {:?} used={:.0}/{:.0} MiB ext=0 MiB headroom={:.0} MiB reuse_cap={:.1} MiB watchdog={:?} ({:+.2} MiB/min)",
        schedule.interval_count(),
        t0_actuators.pressure_level,
        baseline_vram_mib,
        t0_budget_mib,
        t0_headroom_mib,
        t0_stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
        t0_steady_wd.verdict,
        t0_wd.slope_mib_per_min,
    );
    let _ = std::io::stdout().flush();

    samples.push(Soak30MinSample {
        tick: 0,
        elapsed_secs: 0.0,
        time_ms: 0.0,
        cycle_index: 0,
        phase: SoakPhase::Baseline.as_str(),
        frame_ms: 0.50,
        budget_mib: t0_budget_mib,
        al_workload_mib: baseline_vram_mib,
        external_load_mib: 0.0,
        used_mib: baseline_vram_mib,
        headroom_mib: t0_headroom_mib,
        raw_utilization: t0_budget.utilization_ratio(),
        smoothed_utilization: t0_actuators.smoothed_utilization,
        pressure_0_1: t0_actuators.throttle_factor,
        reported_budget_clamp_ratio: t0_actuators.reported_budget_clamp_ratio,
        reuse_cap_mib: t0_stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
        reuse_cached_mib: t0_stats.reuse_pool_cached_bytes as f64 / (1024.0 * 1024.0),
        reuse_evictions: t0_stats.reuse_pool_evictions,
        sub_ticks_in_interval: 0,
        async_uploads_in_interval: 0,
        readbacks_in_interval: 0,
        watchdog_slope_mib_per_min: t0_steady_wd.slope_mib_per_min,
        watchdog_verdict: t0_steady_wd.verdict.as_str(),
        tier: pressure_label(t0_actuators.pressure_level),
    });

    let mut early_failure: Option<String> = None;
    let sub_ticks_per_interval = schedule.sub_ticks_per_interval();
    'soak_loop: for interval_idx in 1..=schedule.interval_count() {
        let interval_start_sec = ((interval_idx - 1) as u64) * schedule.sample_interval_secs;
        let interval_end_sec = (interval_idx as u64) * schedule.sample_interval_secs;
        let (cycle_idx, phase) = schedule.phase_at_second(interval_start_sec);

        match phase {
            SoakPhase::ExternalSurge => {
                if external_pressure.is_none() {
                    match ExternalVulkanPressure::open_best_hardware() {
                        Ok(ext) => external_pressure = Some(ext),
                        Err(err) => {
                            early_failure = Some(format!(
                                "Cycle {} ExternalVulkanPressure open failed: {err}",
                                cycle_idx + 1
                            ));
                            break 'soak_loop;
                        }
                    }
                }
            }
            SoakPhase::Baseline | SoakPhase::Recovery => {
                if let Some(ext) = external_pressure.as_mut() {
                    ext.release_all();
                }
                external_pressure = None;
            }
        }

        let mut interval_uploads = 0u64;
        let mut interval_readbacks = 0u64;
        let mut interval_sub_ticks = 0u64;
        let mut last_frame_ms = 0.05f64;
        let mut last_actuators = t0_actuators;

        for sub_idx in 0..sub_ticks_per_interval {
            total_sub_ticks += 1;
            interval_sub_ticks += 1;
            let sub_tick_start = Instant::now();
            engine.begin_frame();

            if phase == SoakPhase::ExternalSurge {
                if let Some(ext) = external_pressure.as_mut() {
                    let live = match vk_dev.query_memory_budget() {
                        Ok(b) => b,
                        Err(err) => {
                            eprintln!(
                                "Sub-tick {total_sub_ticks} external budget query failed: {err}"
                            );
                            return ExitCode::FAILURE;
                        }
                    };
                    let (target, step) = soak_surge_plan(live.budget_bytes, live.used_bytes);
                    if step > 0 {
                        if let Err(err) = ext.step_toward_safe(
                            target,
                            step,
                            SOAK_MAX_UTIL,
                            SOAK_MIN_HEADROOM,
                            &|| Ok(live),
                        ) {
                            eprintln!(
                                "Sub-tick {total_sub_ticks} external pressure step failed: {err}"
                            );
                            return ExitCode::FAILURE;
                        }
                    }
                }
            }

            let stats_before = engine.stats();
            let should_refill = phase != SoakPhase::ExternalSurge
                && stats_before.reuse_pool_cap_bytes == DEFAULT_REUSE_CACHE_CEILING_BYTES
                && stats_before.reuse_pool_cached_bytes < DEFAULT_REUSE_CACHE_CEILING_BYTES;
            match run_soak_gpu_subtick(
                &mut engine,
                total_sub_ticks,
                reuse_block_bytes,
                should_refill,
                &small_tex_pixels,
                &mut small_tex_ring,
                &recorder,
            ) {
                Ok((up, rb)) => {
                    interval_uploads += up;
                    interval_readbacks += rb;
                    total_readbacks += rb;
                }
                Err(err) => {
                    eprintln!("Sub-tick {total_sub_ticks} GPU work failed: {err}");
                    return ExitCode::FAILURE;
                }
            }

            let live_budget = match vk_dev.query_memory_budget() {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("Sub-tick {total_sub_ticks} query_memory_budget failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
            if let Some(Ok((_, d3d_used, _, _))) =
                d3d_dev.as_ref().map(|d| d.query_video_memory_details())
            {
                peak_d3d_used_bytes = peak_d3d_used_bytes.max(d3d_used);
            }

            last_actuators = match ctrl.update(&live_budget) {
                Ok(a) => a,
                Err(err) => {
                    eprintln!(
                        "Sub-tick {total_sub_ticks} AdaptiveVramController update failed: {err}"
                    );
                    return ExitCode::FAILURE;
                }
            };
            if last_actuators.pressure_level != PressureLevel::Nominal {
                cycle_entered[cycle_idx] = true;
            }

            if let Err(err) =
                engine.apply_adaptive_actuators(&last_actuators, &live_budget, Some(&recorder))
            {
                eprintln!("Sub-tick {total_sub_ticks} apply_adaptive_actuators failed: {err}");
                return ExitCode::FAILURE;
            }

            let desired_streaming = (((base_streaming_target as f64)
                * f64::from(last_actuators.reported_budget_clamp_ratio))
                as u64
                / slab_bytes)
                .max(4)
                * slab_bytes;
            let max_step = if phase == SoakPhase::Recovery {
                base_slab_count.div_ceil(4).max(10)
            } else {
                4
            };
            if let Err(err) = sync_streaming_cache(
                &mut engine,
                &mut streaming_slabs,
                desired_streaming,
                slab_bytes,
                max_step,
                &upload_chunk,
                &recorder,
            ) {
                eprintln!("Sub-tick {total_sub_ticks} sync_streaming_cache failed: {err}");
                return ExitCode::FAILURE;
            }

            let sub_us = sub_tick_start.elapsed().as_micros().max(1) as u64;
            last_frame_ms = (sub_us as f64 / 1000.0).max(0.05);

            // Pace strictly to wall-clock target inside the sample interval.
            let target_sec = if sub_idx + 1 == sub_ticks_per_interval {
                interval_end_sec
            } else {
                interval_start_sec + ((sub_idx as u64 + 1) * schedule.sub_tick_secs)
            };
            let target_elapsed = Duration::from_secs(target_sec);
            let now_elapsed = soak_start.elapsed();
            if now_elapsed < target_elapsed {
                std::thread::sleep(target_elapsed - now_elapsed);
            }
        }

        let elapsed = soak_start.elapsed();
        let elapsed_secs = elapsed.as_secs_f64();
        let time_ms = elapsed_secs * 1000.0;

        let post_budget = match vk_dev.query_memory_budget() {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Interval {interval_idx} post query_memory_budget failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let ext_bytes = external_pressure
            .as_ref()
            .map_or(0, ExternalVulkanPressure::allocated_bytes);
        let al_bytes = post_budget.used_bytes.saturating_sub(ext_bytes);
        let stats = engine.stats();

        recorder.record_vram_budget_sample(
            post_budget.budget_bytes,
            post_budget.used_bytes,
            f64::from(last_actuators.throttle_factor),
            f64::from(last_actuators.reported_budget_clamp_ratio),
        );
        let frame_us = (last_frame_ms * 1000.0).round().max(50.0) as u64;
        recorder.record_frame_sample(last_frame_ms, frame_us, frame_us, 2, 0);

        let active_allocs =
            (streaming_slabs.len() + small_tex_ring.len() + stats.reuse_pool_cached_blocks) as u64;
        let sample_rec = MemorySample {
            timestamp_ms: time_ms,
            vram_used_bytes: post_budget.used_bytes,
            vram_budget_bytes: post_budget.budget_bytes,
            ram_working_set_bytes: (small_tex_ring.len() as u64) * 4096 + 16 * 1024 * 1024,
            active_allocations: active_allocs,
            reuse_cache_bytes: stats.reuse_pool_cached_bytes,
        };
        if let Err(err) = full_watchdog.record_sample(sample_rec, Some(&recorder)) {
            early_failure = Some(format!(
                "Interval {interval_idx} full_watchdog failed: {err}"
            ));
            break 'soak_loop;
        }

        let is_steady_recovered = ext_bytes == 0
            && last_actuators.pressure_level == PressureLevel::Nominal
            && stats.reuse_pool_cap_bytes == DEFAULT_REUSE_CACHE_CEILING_BYTES
            && streaming_slabs.len() == base_slab_count;
        if is_steady_recovered {
            if let Err(err) = steady_watchdog.record_sample(sample_rec, Some(&recorder)) {
                early_failure = Some(format!(
                    "Interval {interval_idx} steady_watchdog failed: {err}"
                ));
                break 'soak_loop;
            }
            if cycle_entered[cycle_idx]
                && phase == SoakPhase::Recovery
                && cycle_recovery_minute[cycle_idx].is_none()
            {
                cycle_recovery_minute[cycle_idx] = Some(interval_idx);
            }
        }

        let budget_mib = post_budget.budget_bytes as f64 / (1024.0 * 1024.0);
        let used_mib = post_budget.used_bytes as f64 / (1024.0 * 1024.0);
        let ext_mib = ext_bytes as f64 / (1024.0 * 1024.0);
        let al_mib = al_bytes as f64 / (1024.0 * 1024.0);
        let headroom_mib = post_budget.headroom_bytes() as f64 / (1024.0 * 1024.0);

        peak_used_mib = peak_used_mib.max(used_mib);
        peak_external_mib = peak_external_mib.max(ext_mib);
        min_headroom_mib = min_headroom_mib.min(headroom_mib);
        peak_pressure = peak_pressure.max(last_actuators.throttle_factor);

        let steady_st = steady_watchdog.status();
        println!(
            "  [M{:02}/{:02} C{} {:14}] {:?} used={:.0}/{:.0} MiB ext={:.0} MiB headroom={:.0} MiB reuse_cap={:.1} MiB watchdog={:?} (steady_ols={:+.3} MiB/min)",
            interval_idx,
            schedule.interval_count(),
            cycle_idx + 1,
            phase.as_str(),
            last_actuators.pressure_level,
            used_mib,
            budget_mib,
            ext_mib,
            headroom_mib,
            stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
            steady_st.verdict,
            steady_st.slope_mib_per_min,
        );
        let _ = std::io::stdout().flush();

        samples.push(Soak30MinSample {
            tick: interval_idx,
            elapsed_secs,
            time_ms,
            cycle_index: cycle_idx + 1,
            phase: phase.as_str(),
            frame_ms: last_frame_ms,
            budget_mib,
            al_workload_mib: al_mib,
            external_load_mib: ext_mib,
            used_mib,
            headroom_mib,
            raw_utilization: post_budget.utilization_ratio(),
            smoothed_utilization: last_actuators.smoothed_utilization,
            pressure_0_1: last_actuators.throttle_factor,
            reported_budget_clamp_ratio: last_actuators.reported_budget_clamp_ratio,
            reuse_cap_mib: stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
            reuse_cached_mib: stats.reuse_pool_cached_bytes as f64 / (1024.0 * 1024.0),
            reuse_evictions: stats.reuse_pool_evictions,
            sub_ticks_in_interval: interval_sub_ticks,
            async_uploads_in_interval: interval_uploads,
            readbacks_in_interval: interval_readbacks,
            watchdog_slope_mib_per_min: steady_st.slope_mib_per_min,
            watchdog_verdict: steady_st.verdict.as_str(),
            tier: pressure_label(last_actuators.pressure_level),
        });
    }

    let total_elapsed_secs = soak_start.elapsed().as_secs_f64();
    let soak_stats = engine.stats();
    let full_wd_status = full_watchdog.status();
    let steady_wd_status = steady_watchdog.status();

    for id in small_tex_ring.drain(..) {
        let _ = engine.free_small_texture(id, Some(&recorder));
    }
    for blk in streaming_slabs.drain(..) {
        engine.destroy_placed_block_now(blk, Some(&recorder));
    }
    drop(external_pressure);

    let recovery_cycles_completed = cycle_recovery_minute.iter().filter(|r| r.is_some()).count();
    let gate_result: Result<(), String> = if let Some(err) = early_failure {
        Err(err)
    } else if recovery_cycles_completed != schedule.cycles as usize {
        Err(format!(
            "30-min soak completed {recovery_cycles_completed}/{} recovery cycles ({cycle_recovery_minute:?})",
            schedule.cycles
        ))
    } else if full_watchdog.alerts_emitted() != 0
        || steady_watchdog.alerts_emitted() != 0
        || full_wd_status.verdict != WatchdogVerdict::Healthy
        || steady_wd_status.verdict != WatchdogVerdict::Healthy
    {
        Err(format!(
            "30-min soak triggered MemoryGrowthWatchdog (full={:?}/{}, steady={:?}/{})",
            full_wd_status.verdict,
            full_watchdog.alerts_emitted(),
            steady_wd_status.verdict,
            steady_watchdog.alerts_emitted(),
        ))
    } else if steady_wd_status.slope_mib_per_min.abs() > 0.50 {
        Err(format!(
            "steady-state OLS slope {:.4} MiB/min exceeds 0.50 MiB/min limit",
            steady_wd_status.slope_mib_per_min
        ))
    } else {
        Ok(())
    };

    let vk_info = vk_dev.adapter_info();
    let (d3d_budget_b, d3d_usage_b, _, _) = d3d_dev
        .as_ref()
        .and_then(|d| d.query_video_memory_details().ok())
        .unwrap_or((0, 0, 0, 0));
    drop(engine);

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

    let last = samples.last().expect("at least baseline sample recorded");
    let recovery_minutes_list: Vec<String> = cycle_recovery_minute
        .iter()
        .map(|m| m.map_or_else(|| "null".to_owned(), |v| v.to_string()))
        .collect();
    let last_recovery_tick = cycle_recovery_minute.last().and_then(|v| *v).unwrap_or(0);

    let mut full_json = String::with_capacity(base_json.len() + 16_384);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"trace_id\": \"m5-30min-soak-hardware\",\n");
    let _ = writeln!(full_json, "  \"ticks\": {},", samples.len());
    full_json.push_str("  \"summary\": {\n");
    let _ = writeln!(
        full_json,
        "    \"live_budget_mib\": {:.2},",
        last.budget_mib
    );
    let _ = writeln!(full_json, "    \"peak_vram_mib\": {:.2},", peak_used_mib);
    let _ = writeln!(
        full_json,
        "    \"min_headroom_mib\": {:.2},",
        min_headroom_mib
    );
    let _ = writeln!(full_json, "    \"recovery_tick\": {last_recovery_tick},");
    let _ = writeln!(
        full_json,
        "    \"duration_secs\": {:.2},",
        total_elapsed_secs
    );
    let _ = writeln!(
        full_json,
        "    \"sample_interval_secs\": {},",
        schedule.sample_interval_secs
    );
    let _ = writeln!(full_json, "    \"cycles\": {}", schedule.cycles);
    full_json.push_str("  },\n");

    full_json.push_str("  \"m5_30min_soak\": {\n");
    let _ = writeln!(
        full_json,
        "    \"duration_secs\": {:.2},",
        total_elapsed_secs
    );
    let _ = writeln!(
        full_json,
        "    \"target_duration_secs\": {},",
        schedule.duration_secs
    );
    let _ = writeln!(
        full_json,
        "    \"sample_interval_secs\": {},",
        schedule.sample_interval_secs
    );
    let _ = writeln!(full_json, "    \"sample_count\": {},", samples.len());
    let _ = writeln!(full_json, "    \"sub_ticks_executed\": {total_sub_ticks},");
    let _ = writeln!(
        full_json,
        "    \"recovery_cycles_completed\": {recovery_cycles_completed},"
    );
    let _ = writeln!(
        full_json,
        "    \"recovery_cycles_target\": {},",
        schedule.cycles
    );
    let _ = writeln!(
        full_json,
        "    \"cycle_recovery_minutes\": [{}],",
        recovery_minutes_list.join(", ")
    );
    let _ = writeln!(
        full_json,
        "    \"live_budget_mib\": {:.2},",
        last.budget_mib
    );
    let _ = writeln!(
        full_json,
        "    \"baseline_vram_mib\": {:.2},",
        baseline_vram_mib
    );
    let _ = writeln!(full_json, "    \"peak_vram_mib\": {:.2},", peak_used_mib);
    let _ = writeln!(
        full_json,
        "    \"peak_external_load_mib\": {:.2},",
        peak_external_mib
    );
    let _ = writeln!(
        full_json,
        "    \"min_headroom_mib\": {:.2},",
        min_headroom_mib
    );
    let _ = writeln!(
        full_json,
        "    \"peak_pressure_0_1\": {:.4},",
        peak_pressure
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_verdict\": \"{}\",",
        steady_wd_status.verdict.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_alerts_emitted\": {},",
        full_watchdog.alerts_emitted() + steady_watchdog.alerts_emitted()
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_full_series_slope_mib_per_min\": {:.4},",
        full_wd_status.slope_mib_per_min
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_steady_state_ols_slope_mib_per_min\": {:.4},",
        steady_wd_status.slope_mib_per_min
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_steady_state_samples\": {},",
        steady_wd_status.total_samples
    );
    let _ = writeln!(
        full_json,
        "    \"async_upload_ops\": {},",
        soak_stats.async_upload_ops
    );
    let _ = writeln!(
        full_json,
        "    \"dma_upload_bytes\": {},",
        soak_stats.async_upload_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"dma_readback_bytes\": {},",
        soak_stats.readback_bytes_total
    );
    let _ = writeln!(
        full_json,
        "    \"readback_verifications\": {total_readbacks},"
    );
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        soak_stats.readback_cap_hits
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_pool_hits\": {},",
        soak_stats.small_tex_count
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_saved_alignment_bytes\": {},",
        soak_stats.small_tex_saved_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"placed_reuse_hits\": {},",
        soak_stats.reuse_pool_hits
    );
    let _ = writeln!(
        full_json,
        "    \"placed_reuse_misses\": {},",
        soak_stats.reuse_pool_misses
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_evictions\": {},",
        soak_stats.reuse_pool_evictions
    );
    let _ = writeln!(
        full_json,
        "    \"timeline_fences_completed\": {},",
        soak_stats.timeline_fence_completed
    );
    let _ = writeln!(full_json, "    \"oom_errors\": 0,");
    let _ = writeln!(full_json, "    \"device_lost_errors\": 0");
    full_json.push_str("  },\n");

    full_json.push_str("  \"wsi_probe\": {\n");
    let _ = writeln!(
        full_json,
        "    \"platform\": \"{}\",",
        wsi_caps.platform.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"vendor_small_tex_min_align_bytes\": {},",
        vendor_profile.min_small_texture_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_colorspace_enabled\": {},",
        wsi_caps.swapchain_colorspace_enabled
    );
    let _ = writeln!(
        full_json,
        "    \"hdr_metadata_enabled\": {}",
        wsi_caps.hdr_metadata_enabled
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
        "      \"memory_budget_bytes\": {}",
        base_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {},", d3d_usage_b);
        let _ = writeln!(
            full_json,
            "      \"peak_memory_used_bytes\": {}",
            peak_d3d_used_bytes
        );
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": null\n");
    }
    full_json.push_str("  },\n");

    full_json.push_str("  \"samples\": [\n");
    for (idx, s) in samples.iter().enumerate() {
        let comma = if idx + 1 < samples.len() { "," } else { "" };
        let _ = writeln!(
            full_json,
            "    {{\"tick\":{},\"minute\":{},\"elapsed_secs\":{:.2},\"time_ms\":{:.2},\"cycle_index\":{},\"phase\":\"{}\",\"frame_ms\":{:.3},\"budget_mib\":{:.2},\"al_workload_mib\":{:.2},\"external_load_mib\":{:.2},\"used_mib\":{:.2},\"headroom_mib\":{:.2},\"raw_utilization\":{:.4},\"smoothed_utilization\":{:.4},\"pressure_0_1\":{:.4},\"reported_budget_clamp_ratio\":{:.4},\"reuse_cap_mib\":{:.2},\"reuse_cached_mib\":{:.2},\"reuse_evictions\":{},\"sub_ticks_in_interval\":{},\"async_uploads_in_interval\":{},\"readbacks_in_interval\":{},\"watchdog_slope_mib_per_min\":{:.4},\"watchdog_verdict\":\"{}\",\"tier\":\"{}\"}}{}",
            s.tick,
            s.tick,
            s.elapsed_secs,
            s.time_ms,
            s.cycle_index,
            s.phase,
            s.frame_ms,
            s.budget_mib,
            s.al_workload_mib,
            s.external_load_mib,
            s.used_mib,
            s.headroom_mib,
            s.raw_utilization,
            s.smoothed_utilization,
            s.pressure_0_1,
            s.reported_budget_clamp_ratio,
            s.reuse_cap_mib,
            s.reuse_cached_mib,
            s.reuse_evictions,
            s.sub_ticks_in_interval,
            s.async_uploads_in_interval,
            s.readbacks_in_interval,
            s.watchdog_slope_mib_per_min,
            s.watchdog_verdict,
            s.tier,
            comma
        );
    }
    full_json.push_str("  ]\n");
    full_json.push_str("}\n");

    let finalize_res = finalize_soak_30min_trace(&out_path, &full_json, gate_result);
    let abs_saved = format_abs_path(&out_path);
    if let Err(err) = finalize_res {
        eprintln!("FAIL: {err}");
        eprintln!("Saved soak trace to: {abs_saved}");
        return ExitCode::FAILURE;
    }

    println!(
        "[m5-30min-soak] PASS wrote {}-sample ({:.1}s) {}-cycle trace to {} (rows_lost={}, recoveries={}/{}, steady_ols={:+.4} MiB/min, watchdog={:?})",
        samples.len(),
        total_elapsed_secs,
        schedule.cycles,
        abs_saved,
        snap.rows_lost,
        recovery_cycles_completed,
        schedule.cycles,
        steady_wd_status.slope_mib_per_min,
        steady_wd_status.verdict,
    );
    println!("Saved soak trace to: {abs_saved}");
    ExitCode::SUCCESS
}

fn run_m7_full_stack_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let mut forwarded_args = vec!["--out".to_owned(), out_path.to_string_lossy().into_owned()];
    if let Some(dir) = &capture_dir {
        forwarded_args.push("--capture-dir".to_owned());
        forwarded_args.push(dir.to_string_lossy().into_owned());
    }

    let sibling_name = if cfg!(windows) {
        "al-m7-full-stack.exe"
    } else {
        "al-m7-full-stack"
    };
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            let sibling = parent.join(sibling_name);
            if sibling.is_file() {
                return match std::process::Command::new(&sibling)
                    .args(&forwarded_args)
                    .status()
                {
                    Ok(st) if st.success() => ExitCode::SUCCESS,
                    Ok(_) => ExitCode::FAILURE,
                    Err(err) => {
                        eprintln!("Failed to execute {}: {err}", sibling.display());
                        ExitCode::FAILURE
                    }
                };
            }
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ws_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .unwrap_or(&manifest_dir);
    let cargo_bin = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut cmd = std::process::Command::new(cargo_bin);
    cmd.current_dir(ws_root).arg("run");
    if !cfg!(debug_assertions) {
        cmd.arg("--release");
    }
    cmd.args(["-p", "al-runtime", "--bin", "al-m7-full-stack", "--"])
        .args(&forwarded_args);

    match cmd.status() {
        Ok(st) if st.success() => ExitCode::SUCCESS,
        Ok(_) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("Failed to invoke al-m7-full-stack via cargo: {err}");
            ExitCode::FAILURE
        }
    }
}

#[allow(clippy::too_many_lines)]
fn run_m8_perf_matrix_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m8-perf-matrix-hardware",
        "AnotherLayer",
        "m8-perf-matrix",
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

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m8_perf_matrix(&mut vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M8 Perf Matrix execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m8-tuner] `{}` | sg={} -> {:?} (pref={}) | ubo_align={}B push={}B | queue={} | tex_align={}B ({}) | rt={}",
        report.profile.device_name,
        report.profile.subgroup_size,
        report.plan.wave_target,
        report.plan.preferred_subgroup_size,
        report.plan.ubo_offset_alignment_bytes,
        report.plan.inline_push_constant_budget_bytes,
        report.plan.async_compute_policy.as_str(),
        report.profile.small_texture_alignment_bytes,
        report.plan.small_texture_pool_mode.as_str(),
        report.plan.rt_execution_mode.as_str(),
    );
    println!(
        "[m8-frame-arena] 3-slot ring | {}f x {} draws = {} draws | steady_reallocs={} | cap={} B | encode={:.2} us/frame",
        report.frame_arena.measured_frames,
        report.frame_arena.draws_per_frame,
        report.frame_arena.total_draws_encoded,
        report.frame_arena.reallocations_during_steady_state,
        report.frame_arena.heap_capacity_after_bytes,
        report.frame_arena.encode_us_per_frame,
    );
    for c in &report.cells {
        println!(
            "[m8-perf-matrix] {:<14} ({}x{}) | AVG={:>7.2} FPS | 1%={:>7.2} | 0.1%={:>7.2} | Jitter={:>5.2}% | GPU={:>6.3} ms (p50={:.3} p99={:.3}) | Headroom={:.1} MiB | shadow_px={} rt_refl={} arch={}",
            c.label,
            c.width,
            c.height,
            c.avg_fps,
            c.p1_low_fps,
            c.p01_low_fps,
            c.jitter_pct,
            c.gpu_mean_ms,
            c.gpu_p50_ms,
            c.gpu_p99_ms,
            c.vram_headroom_mib,
            c.shadowed_pixels,
            c.rt_reflection_hits,
            c.offscreen_arch_rt_hits,
        );
    }

    if report.cells.len() != 6
        || report.frame_arena.reallocations_during_steady_state != 0
        || report.cells.iter().any(|c| {
            c.nan_inf_pixels != 0
                || c.non_zero_pixels == 0
                || !c.avg_fps.is_finite()
                || c.avg_fps <= 0.0
        })
    {
        eprintln!("FAIL: M8 Perf Matrix integrity gates failed");
        return ExitCode::FAILURE;
    }

    if let Some(cell_4k_rton) = report
        .cells
        .iter()
        .find(|c| c.width == 3840 && c.rt_enabled)
    {
        if cell_4k_rton.rt_reflection_hits == 0 || cell_4k_rton.offscreen_arch_rt_hits == 0 {
            eprintln!("FAIL: 4K RT ON cell missing hardware RT hits");
            return ExitCode::FAILURE;
        }
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&report.capture_4k_rton_rgba8, 3840, 2160);
        let png_path = dir.join("m8_4k_perf_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 3840x2160 4K RT ON PNG: {} ({} B)",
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

    let mut full_json = String::with_capacity(base_json.len() + 12288);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m8_perf_matrix\": {\n");
    full_json.push_str("    \"device_profile\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&report.profile.device_name)
    );
    let _ = writeln!(
        full_json,
        "      \"subgroup_size\": {},",
        report.profile.subgroup_size
    );
    let _ = writeln!(
        full_json,
        "      \"min_subgroup_size\": {},",
        report.profile.min_subgroup_size
    );
    let _ = writeln!(
        full_json,
        "      \"max_subgroup_size\": {},",
        report.profile.max_subgroup_size
    );
    let _ = writeln!(
        full_json,
        "      \"subgroup_size_control\": {},",
        report.profile.subgroup_size_control
    );
    let _ = writeln!(
        full_json,
        "      \"min_uniform_buffer_offset_alignment\": {},",
        report.profile.min_uniform_buffer_offset_alignment
    );
    let _ = writeln!(
        full_json,
        "      \"max_push_constants_size\": {},",
        report.profile.max_push_constants_size
    );
    let _ = writeln!(
        full_json,
        "      \"async_compute_topology\": \"{}\",",
        report.profile.async_compute_topology.as_str()
    );
    let _ = writeln!(
        full_json,
        "      \"ray_query_supported\": {},",
        report.profile.ray_query_supported
    );
    let _ = writeln!(
        full_json,
        "      \"small_texture_alignment_bytes\": {}",
        report.profile.small_texture_alignment_bytes
    );
    full_json.push_str("    },\n");
    full_json.push_str("    \"adaptive_plan\": {\n");
    let _ = writeln!(
        full_json,
        "      \"wave_target\": \"{}\",",
        if matches!(report.plan.wave_target, WaveTarget::Wave64) {
            "wave64"
        } else {
            "wave32"
        }
    );
    let _ = writeln!(
        full_json,
        "      \"preferred_subgroup_size\": {},",
        report.plan.preferred_subgroup_size
    );
    let _ = writeln!(
        full_json,
        "      \"cull_workgroup_size\": {},",
        report.plan.cull_workgroup_size
    );
    let _ = writeln!(
        full_json,
        "      \"tile_dim_2d\": [{}, {}],",
        report.plan.tile_dim_2d[0], report.plan.tile_dim_2d[1]
    );
    let _ = writeln!(
        full_json,
        "      \"ubo_offset_alignment_bytes\": {},",
        report.plan.ubo_offset_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"inline_push_constant_budget_bytes\": {},",
        report.plan.inline_push_constant_budget_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"async_compute_policy\": \"{}\",",
        report.plan.async_compute_policy.as_str()
    );
    let _ = writeln!(
        full_json,
        "      \"small_texture_pool_mode\": \"{}\",",
        report.plan.small_texture_pool_mode.as_str()
    );
    let _ = writeln!(
        full_json,
        "      \"rt_execution_mode\": \"{}\",",
        report.plan.rt_execution_mode.as_str()
    );
    let _ = writeln!(
        full_json,
        "      \"frames_in_flight\": {}",
        report.plan.frames_in_flight
    );
    full_json.push_str("    },\n");
    full_json.push_str("    \"frame_arena\": {\n");
    let _ = writeln!(full_json, "      \"ring_slots\": 3,");
    let _ = writeln!(
        full_json,
        "      \"measured_frames\": {},",
        report.frame_arena.measured_frames
    );
    let _ = writeln!(
        full_json,
        "      \"draws_per_frame\": {},",
        report.frame_arena.draws_per_frame
    );
    let _ = writeln!(
        full_json,
        "      \"total_draws_encoded\": {},",
        report.frame_arena.total_draws_encoded
    );
    let _ = writeln!(
        full_json,
        "      \"heap_capacity_bytes\": {},",
        report.frame_arena.heap_capacity_after_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"reallocations_during_steady_state\": {},",
        report.frame_arena.reallocations_during_steady_state
    );
    let _ = writeln!(
        full_json,
        "      \"encode_us_per_frame\": {:.3}",
        report.frame_arena.encode_us_per_frame
    );
    full_json.push_str("    },\n");
    full_json.push_str("    \"cells\": [\n");
    for (idx, c) in report.cells.iter().enumerate() {
        full_json.push_str("      {\n");
        let _ = writeln!(
            full_json,
            "        \"label\": \"{}\",",
            escape_json(&c.label)
        );
        let _ = writeln!(full_json, "        \"width\": {},", c.width);
        let _ = writeln!(full_json, "        \"height\": {},", c.height);
        let _ = writeln!(full_json, "        \"rt_enabled\": {},", c.rt_enabled);
        let _ = writeln!(full_json, "        \"warmup_frames\": {},", c.warmup_frames);
        let _ = writeln!(
            full_json,
            "        \"measured_frames\": {},",
            c.measured_frames
        );
        let _ = writeln!(full_json, "        \"avg_fps\": {:.2},", c.avg_fps);
        let _ = writeln!(full_json, "        \"p1_low_fps\": {:.2},", c.p1_low_fps);
        let _ = writeln!(full_json, "        \"p01_low_fps\": {:.2},", c.p01_low_fps);
        let _ = writeln!(full_json, "        \"jitter_pct\": {:.3},", c.jitter_pct);
        let _ = writeln!(full_json, "        \"gpu_mean_ms\": {:.4},", c.gpu_mean_ms);
        let _ = writeln!(full_json, "        \"gpu_p50_ms\": {:.4},", c.gpu_p50_ms);
        let _ = writeln!(full_json, "        \"gpu_p95_ms\": {:.4},", c.gpu_p95_ms);
        let _ = writeln!(full_json, "        \"gpu_p99_ms\": {:.4},", c.gpu_p99_ms);
        let _ = writeln!(
            full_json,
            "        \"vram_used_mib\": {:.2},",
            c.vram_used_mib
        );
        let _ = writeln!(
            full_json,
            "        \"vram_budget_mib\": {:.2},",
            c.vram_budget_mib
        );
        let _ = writeln!(
            full_json,
            "        \"vram_headroom_mib\": {:.2},",
            c.vram_headroom_mib
        );
        let _ = writeln!(
            full_json,
            "        \"shadowed_pixels\": {},",
            c.shadowed_pixels
        );
        let _ = writeln!(
            full_json,
            "        \"rt_reflection_hits\": {},",
            c.rt_reflection_hits
        );
        let _ = writeln!(
            full_json,
            "        \"offscreen_arch_rt_hits\": {},",
            c.offscreen_arch_rt_hits
        );
        let _ = writeln!(
            full_json,
            "        \"non_zero_pixels\": {},",
            c.non_zero_pixels
        );
        let _ = writeln!(full_json, "        \"luma_mean\": {:.6},", c.luma_mean);
        let _ = writeln!(
            full_json,
            "        \"nan_inf_pixels\": {},",
            c.nan_inf_pixels
        );
        let _ = writeln!(
            full_json,
            "        \"fb_fnv1a_64\": \"{}\",",
            c.fb_fnv1a_64_hex
        );
        let _ = writeln!(full_json, "        \"fb_sha256\": \"{}\"", c.fb_sha256_hex);
        if idx + 1 == report.cells.len() {
            full_json.push_str("      }\n");
        } else {
            full_json.push_str("      },\n");
        }
    }
    full_json.push_str("    ]\n");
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M8 Perf Matrix hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

fn write_m8_upscaler_path_json(full_json: &mut String, name: &str, m: &M8UpscalerPathMetrics) {
    let _ = writeln!(full_json, "    \"{name}\": {{");
    let _ = writeln!(full_json, "      \"label\": \"{}\",", escape_json(&m.label));
    let _ = writeln!(full_json, "      \"render_width\": {},", m.render_width);
    let _ = writeln!(full_json, "      \"render_height\": {},", m.render_height);
    let _ = writeln!(full_json, "      \"output_width\": {},", m.output_width);
    let _ = writeln!(full_json, "      \"output_height\": {},", m.output_height);
    let _ = writeln!(full_json, "      \"warmup_frames\": {},", m.warmup_frames);
    let _ = writeln!(
        full_json,
        "      \"measured_frames\": {},",
        m.measured_frames
    );
    let _ = writeln!(full_json, "      \"avg_fps\": {:.2},", m.avg_fps);
    let _ = writeln!(full_json, "      \"p1_low_fps\": {:.2},", m.p1_low_fps);
    let _ = writeln!(full_json, "      \"p01_low_fps\": {:.2},", m.p01_low_fps);
    let _ = writeln!(full_json, "      \"jitter_pct\": {:.3},", m.jitter_pct);
    let _ = writeln!(full_json, "      \"gpu_mean_ms\": {:.4},", m.gpu_mean_ms);
    let _ = writeln!(full_json, "      \"gpu_p50_ms\": {:.4},", m.gpu_p50_ms);
    let _ = writeln!(full_json, "      \"gpu_p95_ms\": {:.4},", m.gpu_p95_ms);
    let _ = writeln!(full_json, "      \"gpu_p99_ms\": {:.4},", m.gpu_p99_ms);
    let _ = writeln!(
        full_json,
        "      \"easu_pass_mean_ms\": {:.4},",
        m.easu_pass_mean_ms
    );
    let _ = writeln!(
        full_json,
        "      \"rcas_pass_mean_ms\": {:.4},",
        m.rcas_pass_mean_ms
    );
    let _ = writeln!(
        full_json,
        "      \"vram_used_mib\": {:.2},",
        m.vram_used_mib
    );
    let _ = writeln!(
        full_json,
        "      \"vram_budget_mib\": {:.2},",
        m.vram_budget_mib
    );
    let _ = writeln!(
        full_json,
        "      \"vram_headroom_mib\": {:.2},",
        m.vram_headroom_mib
    );
    let _ = writeln!(
        full_json,
        "      \"shadowed_pixels\": {},",
        m.shadowed_pixels
    );
    let _ = writeln!(
        full_json,
        "      \"rt_reflection_hits\": {},",
        m.rt_reflection_hits
    );
    let _ = writeln!(
        full_json,
        "      \"offscreen_arch_rt_hits\": {},",
        m.offscreen_arch_rt_hits
    );
    let _ = writeln!(
        full_json,
        "      \"non_zero_pixels\": {},",
        m.non_zero_pixels
    );
    let _ = writeln!(full_json, "      \"luma_mean\": {:.6},", m.luma_mean);
    let _ = writeln!(full_json, "      \"nan_inf_pixels\": {},", m.nan_inf_pixels);
    let _ = writeln!(
        full_json,
        "      \"fb_fnv1a_64\": \"{}\",",
        m.fb_fnv1a_64_hex
    );
    let _ = writeln!(full_json, "      \"fb_sha256\": \"{}\"", m.fb_sha256_hex);
    full_json.push_str("    },\n");
}

#[allow(clippy::too_many_lines)]
fn run_m8_upscaler_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m8-upscaler-hardware",
        "AnotherLayer",
        "m8-upscaler",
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

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let report = match execute_m8_upscaler(&mut vk_dev, &mut alloc, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("M8 Upscaler execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m8-upscaler] Native 4K (3840x2160 RT ON): AVG={:.2} FPS | 1%={:.2} | GPU={:.3} ms (p50={:.3} p99={:.3}) | Headroom={:.1} MiB",
        report.native_4k.avg_fps,
        report.native_4k.p1_low_fps,
        report.native_4k.gpu_mean_ms,
        report.native_4k.gpu_p50_ms,
        report.native_4k.gpu_p99_ms,
        report.native_4k.vram_headroom_mib,
    );
    println!(
        "[m8-upscaler] Quality 1440p->4K (EASU+RCAS): AVG={:.2} FPS | 1%={:.2} | GPU={:.3} ms (EASU={:.3}ms RCAS={:.3}ms) | Speedup={:.2}x (+{:.1}%) | SSIM={:.6} | PSNR={:.2} dB | MAD={:.2}",
        report.quality_upscaled.avg_fps,
        report.quality_upscaled.p1_low_fps,
        report.quality_upscaled.gpu_mean_ms,
        report.quality_upscaled.easu_pass_mean_ms,
        report.quality_upscaled.rcas_pass_mean_ms,
        report.speedup_vs_native_4k,
        report.fps_gain_pct,
        report.ssim_vs_native_4k,
        report.psnr_db_vs_native_4k,
        report.mean_abs_channel_diff,
    );

    if report.native_4k.nan_inf_pixels != 0
        || report.quality_upscaled.nan_inf_pixels != 0
        || report.quality_upscaled.non_zero_pixels == 0
        || report.speedup_vs_native_4k < 1.5
        || report.ssim_vs_native_4k < 0.985
    {
        eprintln!(
            "FAIL: M8 Upscaler gates failed (speedup={:.3}x req>=1.5x, ssim={:.6} req>=0.985)",
            report.speedup_vs_native_4k, report.ssim_vs_native_4k
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let side_by_side = build_upscaler_comparison_1280x720(
            &report.native_4k_rgba8,
            &report.upscaled_4k_rgba8,
            3840,
            2160,
        );
        let png_bytes = encode_png_rgba8(&side_by_side, 1280, 720);
        let png_path = dir.join("m8_upscaler_4k_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 side-by-side 4K upscaler PNG: {} ({} B)",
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

    let mut full_json = String::with_capacity(base_json.len() + 8192);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m8_upscaler\": {\n");
    let _ = writeln!(
        full_json,
        "    \"device_name\": \"{}\",",
        escape_json(&report.profile.device_name)
    );
    let _ = writeln!(
        full_json,
        "    \"wave_target\": \"{}\",",
        if matches!(report.plan.wave_target, WaveTarget::Wave64) {
            "wave64"
        } else {
            "wave32"
        }
    );
    let _ = writeln!(
        full_json,
        "    \"rcas_sharpness\": {:.3},",
        report.rcas_sharpness
    );
    let _ = writeln!(
        full_json,
        "    \"speedup_vs_native_4k\": {:.4},",
        report.speedup_vs_native_4k
    );
    let _ = writeln!(
        full_json,
        "    \"fps_gain_pct\": {:.2},",
        report.fps_gain_pct
    );
    let _ = writeln!(
        full_json,
        "    \"ssim_vs_native_4k\": {:.6},",
        report.ssim_vs_native_4k
    );
    let _ = writeln!(
        full_json,
        "    \"psnr_db_vs_native_4k\": {:.2},",
        report.psnr_db_vs_native_4k
    );
    let _ = writeln!(
        full_json,
        "    \"mean_abs_channel_diff\": {:.4},",
        report.mean_abs_channel_diff
    );
    write_m8_upscaler_path_json(&mut full_json, "native_4k", &report.native_4k);
    write_m8_upscaler_path_json(&mut full_json, "quality_upscaled", &report.quality_upscaled);
    if full_json.ends_with(",\n") {
        full_json.truncate(full_json.len() - 2);
        full_json.push('\n');
    }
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M8 Upscaler hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_lines)]
fn run_m8_swapchain_present_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m8-swapchain-present-hardware",
        "AnotherLayer",
        "m8-swapchain-present",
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

    let vk_dev = match VulkanDevice::new_best_hardware_wsi(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice (WSI) bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(&recorder)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let temp_png = std::env::temp_dir().join(format!(
        "al_m8_swapchain_present_{}.png",
        std::process::id()
    ));
    let (png_path, cleanup_temp) = match &capture_dir {
        Some(dir) => {
            if let Err(err) = fs::create_dir_all(dir) {
                eprintln!("Failed to create capture dir {}: {err}", dir.display());
                return ExitCode::FAILURE;
            }
            (dir.join("m8_swapchain_present_rtx4060ti.png"), false)
        }
        None => (temp_png.clone(), true),
    };

    let cfg = SwapchainDemoConfig {
        title: "AnotherLayer — M8 Live Vulkan Swapchain Verification".to_owned(),
        width: 1280,
        height: 720,
        demo_frames: Some(75),
        preferred_present_mode: PresentMode::Mailbox,
        target_fps: Some(60),
        pacer_warmup_frames: 15,
        simulated_resize_sequence: vec![(4, 960, 540), (10, 1280, 720)],
        capture_png_path: Some(png_path.clone()),
        force_headless: false,
    };

    let report = match run_swapchain_demo(&vk_dev, &cfg, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            if cleanup_temp {
                let _ = fs::remove_file(&temp_png);
            }
            eprintln!("M8 Swapchain Present demo failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    if cleanup_temp {
        let _ = fs::remove_file(&temp_png);
    } else {
        println!(
            "[capture] wrote {}x{} swapchain capture PNG: {} (sha256={}, non_black_px={})",
            report.final_extent.0,
            report.final_extent.1,
            png_path.display(),
            report.captured_png_sha256.as_deref().unwrap_or("none"),
            report.captured_non_black_pixels
        );
    }

    let (pacer_avg_fps, pacer_1pct, pacer_01pct, pacer_jitter_pct, pacer_frames) =
        match report.pacer_stats {
            Some(st) => (
                st.avg_fps,
                st.p1_low_fps,
                st.p01_low_fps,
                st.jitter_pct,
                st.frame_count,
            ),
            None => (0.0, 0.0, 0.0, 100.0, 0),
        };

    println!(
        "[m8-swapchain-present] platform={} (headless={}) | device=`{}` | fmt={} mode={} imgs={} in_flight={} | presented={} | resizes={} recreates={} ood/subopt={} | final={}x{} | FramePacer AVG={:.2} FPS 1%={:.2} jitter={:.3}% | GPU mean={:.1}us p50={:.1}us p99={:.1}us | non_black_px={} | clean_shutdown={}",
        report.wsi_platform.as_str(),
        report.is_headless_fallback,
        report.device_name,
        report.swapchain_format,
        report.present_mode_selected.as_str(),
        report.swapchain_image_count,
        report.frames_in_flight,
        report.frames_presented,
        report.resize_events_observed,
        report.swapchain_recreate_count,
        report.out_of_date_or_suboptimal_count,
        report.final_extent.0,
        report.final_extent.1,
        pacer_avg_fps,
        pacer_1pct,
        pacer_jitter_pct,
        report.gpu_frame_mean_us,
        report.gpu_frame_p50_us,
        report.gpu_frame_p99_us,
        report.captured_non_black_pixels,
        report.clean_shutdown
    );

    if report.frames_presented != 75
        || pacer_frames != 60
        || report.swapchain_recreate_count < 2
        || report.final_extent != (1280, 720)
        || pacer_jitter_pct >= 4.0
        || report.captured_non_black_pixels < 50_000
        || !report.clean_shutdown
    {
        eprintln!(
            "FAIL: M8 Swapchain Present gates failed (presented={}, paced={}, recreates={}, extent={:?}, jitter={:.3}%, non_black={})",
            report.frames_presented,
            pacer_frames,
            report.swapchain_recreate_count,
            report.final_extent,
            pacer_jitter_pct,
            report.captured_non_black_pixels
        );
        return ExitCode::FAILURE;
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

    let mut full_json = String::with_capacity(base_json.len() + 4096);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m8_swapchain_present\": {\n");
    let _ = writeln!(
        full_json,
        "    \"device_name\": \"{}\",",
        escape_json(&report.device_name)
    );
    let _ = writeln!(
        full_json,
        "    \"api_version\": \"{}\",",
        escape_json(&report.api_version)
    );
    let _ = writeln!(
        full_json,
        "    \"wsi_platform\": \"{}\",",
        report.wsi_platform.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"is_headless_fallback\": {},",
        report.is_headless_fallback
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_vk_format\": {},",
        report.swapchain_format
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_color_space\": {},",
        report.swapchain_color_space
    );
    let _ = writeln!(
        full_json,
        "    \"present_mode\": \"{}\",",
        report.present_mode_selected.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_image_count\": {},",
        report.swapchain_image_count
    );
    let _ = writeln!(
        full_json,
        "    \"frames_in_flight\": {},",
        report.frames_in_flight
    );
    let _ = writeln!(
        full_json,
        "    \"frames_presented\": {},",
        report.frames_presented
    );
    let _ = writeln!(full_json, "    \"paced_steady_frames\": {},", pacer_frames);
    let _ = writeln!(
        full_json,
        "    \"resize_events_observed\": {},",
        report.resize_events_observed
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_recreate_count\": {},",
        report.swapchain_recreate_count
    );
    let _ = writeln!(
        full_json,
        "    \"out_of_date_or_suboptimal_count\": {},",
        report.out_of_date_or_suboptimal_count
    );
    let _ = writeln!(full_json, "    \"final_width\": {},", report.final_extent.0);
    let _ = writeln!(
        full_json,
        "    \"final_height\": {},",
        report.final_extent.1
    );
    let _ = writeln!(full_json, "    \"avg_fps\": {:.2},", pacer_avg_fps);
    let _ = writeln!(full_json, "    \"p1_low_fps\": {:.2},", pacer_1pct);
    let _ = writeln!(full_json, "    \"p01_low_fps\": {:.2},", pacer_01pct);
    let _ = writeln!(full_json, "    \"jitter_pct\": {:.3},", pacer_jitter_pct);
    let _ = writeln!(
        full_json,
        "    \"gpu_frame_mean_us\": {:.2},",
        report.gpu_frame_mean_us
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_frame_p50_us\": {:.2},",
        report.gpu_frame_p50_us
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_frame_p99_us\": {:.2},",
        report.gpu_frame_p99_us
    );
    let _ = writeln!(
        full_json,
        "    \"captured_non_black_pixels\": {},",
        report.captured_non_black_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"captured_png_sha256\": \"{}\",",
        report.captured_png_sha256.as_deref().unwrap_or("")
    );
    let _ = writeln!(
        full_json,
        "    \"clean_shutdown\": {}",
        report.clean_shutdown
    );
    full_json.push_str("  },\n");
    full_json.push_str("  \"hardware\": {\n");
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
        "      \"memory_budget_bytes\": {}",
        vk_budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        let (d3d_budget_b, d3d_usage_b, _, _) =
            d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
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
        "[trace] wrote M8 Swapchain Present hardware telemetry to {} ({} B, rows_lost={})",
        out_path.display(),
        full_json.len(),
        snap.rows_lost
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_full_m2_runs_default_to_the_tracked_trace() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest.parent().unwrap().parent().unwrap();
        assert_eq!(
            m2_trace_path(true, true),
            root.join("progress/traces/m2-live-gpu-bringup.json")
        );
        assert_eq!(
            m2_trace_path(true, false),
            root.join("target/m2-live-failed.json")
        );
        for passed in [true, false] {
            assert_eq!(
                m2_trace_path(false, passed),
                root.join("target/m2-live-vulkan-only.json")
            );
        }
        assert_eq!(
            default_trace_path(ProbeMode::M2Bringup),
            m2_trace_path(cfg!(windows), true)
        );
        assert_eq!(
            default_trace_path(ProbeMode::M6HdrDrs),
            root.join("progress/traces/m6-hdr-drs-hardware.json")
        );
    }

    #[test]
    fn aborted_m2_marks_an_explicit_report_as_incomplete() {
        let path = env::temp_dir().join(format!(
            "al-m2-report-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let previous = r#"{"full_parity_passed":true}"#;
        fs::write(&path, previous).unwrap();
        let short = replace_m2_file(&path, |file| {
            file.write_all(b"partial")?;
            Err(std::io::Error::other("injected write failure"))
        });
        assert!(short.is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), previous);
        let err = save_m2_report(Some(path.clone()), Err("shader \"error\"\n".into())).unwrap_err();
        let diagnostic = fs::read_to_string(&path).unwrap();
        let failed = M2Report {
            json: "{\"measured\":true}".into(),
            passed: false,
            events: 3,
        };
        let rejected = save_m2_report(Some(path.clone()), Ok(failed));
        let measured = fs::read_to_string(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(rejected.is_err());
        assert_eq!(measured, r#"{"measured":true}"#);
        assert!(err.to_string().contains(&path.display().to_string()));
        assert!(diagnostic.contains(r#""scope":"incomplete""#));
        assert!(diagnostic.contains(r#""full_parity_passed":false"#));
        assert!(diagnostic.contains(r#""error":"shader \"error\"\n""#));
        let err = save_m2_report(None, Err("no suitable GPU".into())).unwrap_err();
        assert!(err.to_string().contains("No new M2 trace"));
    }

    #[test]
    fn path_options_require_a_value_and_leave_flags_unconsumed() {
        for option in ["--out", "--output", "--capture-dir"] {
            for value in [
                None,
                Some(""),
                Some("--full-parity"),
                Some("--out"),
                Some("-h"),
            ] {
                let err = option_path(option, value).unwrap_err();
                assert!(err.contains(&format!("{option} <path>")));
            }
            let path = "./--my trace.json";
            assert_eq!(
                option_path(option, Some(path)).unwrap(),
                PathBuf::from(path)
            );
        }
    }

    #[test]
    fn scene_failures_keep_the_backend_scene_and_original_diagnostic() {
        for label in [
            "D3D12 oracle_textured_quad",
            "Vulkan oracle_gradient_triangle",
        ] {
            let err = al_core::AlError::invalid_input("readback", "missing pixels");
            let expected = format!("{label}: {err}");
            assert_eq!(scene_error(label)(err), expected);
        }
    }

    const MIB: u64 = 1024 * 1024;

    #[test]
    fn surge_scales_to_large_live_budgets_in_six_steps() {
        for budget_mib in [6747, 8192, 10452, 12288, 16384, 24576, 31419, 32768] {
            let budget = budget_mib * MIB;
            let base = (budget * 60 / 100 / SOAK_SLAB_BYTES) * SOAK_SLAB_BYTES + 64 * MIB;
            let mut external = 0;
            for _ in 0..6 {
                let (target, step) = soak_surge_plan(budget, base + external);
                assert_eq!(
                    target,
                    budget * 27 / 100 / SOAK_SLAB_BYTES * SOAK_SLAB_BYTES
                );
                external += step.min(target - external);
                assert!((base + external) * 1000 <= budget * 885);
                assert!(budget - base - external >= 800 * MIB);
            }
            assert!((base + external) * 100 >= budget * 82, "{budget_mib} MiB");
        }
    }

    #[test]
    fn surge_respects_tight_or_shrinking_budgets() {
        assert_eq!(soak_surge_plan(0, 0), (0, 0));
        assert_eq!(soak_surge_plan(4096 * MIB, 3296 * MIB).1, 0);
        assert_eq!(soak_surge_plan(4096 * MIB, 3200 * MIB).1, 64 * MIB);
        assert_eq!(soak_surge_plan(8192 * MIB, 7300 * MIB).1, 0);
        assert_eq!(soak_surge_plan(8192 * MIB, 9000 * MIB).1, 0);
        let (large, _) = soak_surge_plan(16384 * MIB, 9600 * MIB);
        let (small, step) = soak_surge_plan(8192 * MIB, 9600 * MIB);
        assert!(small < large);
        assert_eq!(step, 0);
    }

    #[test]
    fn soak_30min_schedule_and_watchdog_slope_stay_healthy() {
        let sched = Soak30MinSchedule::new(1800, 60, 6).expect("valid default schedule");
        assert_eq!(sched.interval_count(), 30);
        assert_eq!(sched.total_sample_count(), 31);
        assert_eq!(sched.sub_ticks_per_interval(), 6);

        // Verify 6 cycles of (min 0-1 Baseline, min 2-3 ExternalSurge, min 4 Recovery).
        for cycle in 0..6u64 {
            let base = cycle * 300;
            assert_eq!(
                sched.phase_at_second(base),
                (cycle as usize, SoakPhase::Baseline)
            );
            assert_eq!(
                sched.phase_at_second(base + 60),
                (cycle as usize, SoakPhase::Baseline)
            );
            assert_eq!(
                sched.phase_at_second(base + 120),
                (cycle as usize, SoakPhase::ExternalSurge)
            );
            assert_eq!(
                sched.phase_at_second(base + 180),
                (cycle as usize, SoakPhase::ExternalSurge)
            );
            assert_eq!(
                sched.phase_at_second(base + 240),
                (cycle as usize, SoakPhase::Recovery)
            );
        }

        // Feed a 31-sample steady-state series spanning 30 minutes with +/- 2 MiB jitter
        // into MemoryGrowthWatchdog without sleeping and verify near-zero OLS drift slope.
        let mut wd = MemoryGrowthWatchdog::new(WatchdogConfig {
            window_capacity: 64,
            min_samples: 6,
            leak_slope_threshold_mib_per_min: 0.50,
            min_net_growth_mib: 12.0,
            required_consecutive_intervals: 4,
            max_steady_step_jump_mib: 128.0,
            min_free_reset_drop_mib: 64.0,
        })
        .expect("watchdog config valid");

        const MIB: u64 = 1024 * 1024;
        for min in 0..=30u64 {
            let jitter = if min % 2 == 0 { 2 } else { 0 };
            let st = wd
                .record_sample(
                    MemorySample {
                        timestamp_ms: (min as f64) * 60_000.0,
                        vram_used_bytes: (4366 + jitter) * MIB,
                        vram_budget_bytes: 7181 * MIB,
                        ram_working_set_bytes: 16 * MIB,
                        active_allocations: 80,
                        reuse_cache_bytes: 32 * MIB,
                    },
                    None,
                )
                .expect("sample valid");
            assert_eq!(st.verdict, WatchdogVerdict::Healthy);
        }
        assert!(wd.status().slope_mib_per_min.abs() < 0.05);
        assert_eq!(wd.alerts_emitted(), 0);
    }

    #[test]
    fn soak_warmup_slabs_scale_for_8gb_12gb_32gb_budgets() {
        let (t8, s8) = compute_soak_warmup_slabs(8192 * MIB, SOAK_SLAB_BYTES);
        assert_eq!(s8, 76);
        assert_eq!(t8, 76 * SOAK_SLAB_BYTES);

        let (t12, s12) = compute_soak_warmup_slabs(12288 * MIB, SOAK_SLAB_BYTES);
        assert_eq!(s12, 115);
        assert_eq!(t12, 115 * SOAK_SLAB_BYTES);

        // 32 GB GPU must exceed the old 128-slab cap (307 * 64 MiB = 19,648 MiB).
        let (t32, s32) = compute_soak_warmup_slabs(32768 * MIB, SOAK_SLAB_BYTES);
        assert_eq!(s32, 307);
        assert!(s32 > 128);
        assert_eq!(t32, 307 * SOAK_SLAB_BYTES);

        // Tiny budget still clamps cleanly to minimum 4 slabs (>= 1).
        let (t0, s0) = compute_soak_warmup_slabs(0, SOAK_SLAB_BYTES);
        assert_eq!(s0, 4);
        assert_eq!(t0, 4 * SOAK_SLAB_BYTES);
    }

    #[test]
    fn soak_trace_always_written_before_gate_error() {
        let temp_dir =
            std::env::temp_dir().join(format!("al_soak_trace_fail_test_{}", std::process::id()));
        let trace_path = temp_dir.join("failed-soak.json");
        let payload = "{\"trace_id\":\"m5-30min-soak-hardware\",\"ok\":false}\n";

        let res = finalize_soak_30min_trace(
            &trace_path,
            payload,
            Err("simulated recovery gate failure".to_owned()),
        );
        assert!(res.is_err());
        let written = fs::read_to_string(&trace_path).expect("trace must exist on disk");
        assert_eq!(written, payload);

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn soak_30min_defaults_to_reports_dir_and_honors_explicit_out() {
        assert_eq!(
            default_trace_path(ProbeMode::M5Soak30Min),
            PathBuf::from("reports/gpu-soak.json")
        );
        assert_eq!(
            resolve_soak_30min_out_path(None),
            PathBuf::from("reports/gpu-soak.json")
        );
        assert_eq!(
            resolve_soak_30min_out_path(Some(PathBuf::from("custom/my-soak.json"))),
            PathBuf::from("custom/my-soak.json")
        );

        let temp_dir = std::env::temp_dir().join(format!(
            "al_soak_default_parent_test_{}",
            std::process::id()
        ));
        let nested = temp_dir.join("reports").join("gpu-soak.json");
        finalize_soak_30min_trace(&nested, "{\"ok\":true}\n", Ok(())).expect("creates parent dirs");
        assert!(nested.is_file());
        let _ = fs::remove_dir_all(&temp_dir);
    }
}
