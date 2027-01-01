//! Unified user-facing AnotherLayer CLI diagnostics, self-test, and read-only PE64
//! inspection entrypoint (`al-run`).
//!
//! Commands:
//! - `al-run --doctor`: prints host CPU features, Vulkan/D3D12 capabilities,
//!   Wave32/Wave64 subgroup support, live VRAM budget, and zero-external-crate health.
//! - `al-run --self-test`: runs PE64 W^X + 8-thread VMem/Heap stress + sandboxed VFS +
//!   CrashDiagnosticBundle sanity verification.
//! - `al-run --compat-report`: outputs a path-sanitized JSON + plain-English
//!   hardware/driver/Vulkan/WaveSize/VRAM/audio/input readiness report for community testing.
//! - `al-run --inspect <pe64-path>`: strictly read-only inspection of PE64 sections,
//!   imports, `.reloc`, static TLS, and `.pdata` AMD-only ISA sites without executing.

use al_core::plugin_abi::{
    AlHostServices, PluginPolicy, AL_LOG_DEBUG, AL_LOG_ERROR, AL_LOG_INFO, AL_LOG_WARN,
};
use al_core::{
    build_info, sanitize_crash_text, sanitize_label, CrashDiagnosticBundle, FaultContext,
    FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind,
};
use al_hle::{
    audit_imports, discover_gamepads, open_default_audio_sink, run_vmem_concurrent_stress,
    InputRuntime, SeekOrigin, VfsRouter, Win32XInputPoller,
};
use al_loader::{
    parse_base_relocations, parse_static_tls, rewrite_amd_isa_in_mapped_image, scan_pdata_amd_isa,
    Pe64Image, IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_EXCEPTION,
    IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use al_rhi::D3D12Device;
use al_rhi::{
    run_swapchain_demo, AdaptivePipelinePlan, DeviceCapabilityProfile, GraphicsDevice, PresentMode,
    SwapchainDemoConfig, VulkanDevice,
};
use al_runtime::plugin_loader::{
    discover_manifests, PluginLoadConfig, PluginLoadReport, PluginRegistry, DEFAULT_PLUGINS_DIR,
};
use al_runtime::{
    bind_and_prepare_pe64, execute_external_pe64_file_with_plugins, inspect_external_pe64_file,
    inspect_prewarm_manifest, path_has_parent_traversal, pe_arch_diagnostic,
    redact_and_sanitize_diagnostic, run_d3d12_com_pipeline, run_dxgi_window_self_test,
    run_full_com_pipeline, run_pe64_boot_pipeline, validate_cli_path, validate_plugin_id_arg,
    ExternalExecConfig, PageProtection, RuntimeBindConfig, RuntimeHostOptions, RuntimeHostSession,
};
use al_shader::{WaveTarget, SHADER_CACHE_VERSION};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const HELP_TEXT: &str = "\
AnotherLayer Unified Runtime CLI (al-run)

Usage:
  al-run --quick-test [--no-save]              Run compat check + 300-frame live window; save reports/hardware-report.md + reports/demo-capture.png
  al-run --full-test [--no-save]               Run --quick-test + 30-min GPU soak; save reports/hardware-report.md + reports/demo-capture.png + reports/gpu-soak.json
  al-run --doctor                              Inspect host CPU, Vulkan/D3D12, Wave32/Wave64 & VRAM budget
  al-run --compat-report [--json] [--out <p>] [--no-save]
                                               Print & save path-sanitized readiness report (default: reports/compat-report.txt)
  al-run --demo-window [--demo-frames <N>] [--capture <p>] [--out <p>] [--no-save]
                                               Open live OS window + Vulkan swapchain loop (default: reports/demo-window.txt + reports/demo-capture.png)
  al-run --self-test                           Run PE64 W^X + 8-thread VMem stress + VFS + crash-bundle checks
  al-run --self-test-pe64 [--out <p>] [--no-gpu]
                                               Execute 8-section PE64 binary through Win64/HLE -> GPU/audio/input
  al-run --self-test-d3d12-com [--out <p>] [--png <p>] [--no-gpu]
                                               Execute PE64 binary calling real D3D12/DXGI COM vtables -> Vulkan 1.4
  al-run --self-test-full-com [--out <p>] [--png <p>] [--no-gpu]
                                               Execute PE64 binary calling D3D12 (DXBC->SPIR-V+ALSC v2) + XAudio2 + GameInput COM vtables
  al-run --self-test-dxgi-window [--out <p>] [--png <p>] [--no-gpu]
                                               Execute 68+ live OS windowed DXGI->Vulkan 1.4 swapchain frames (SM6 DXIL + placed heap + ResizeBuffers)
  al-run --inspect <pe64-path>                 Read-only PE64 header, section, import, .reloc & .pdata ISA audit
  al-run --prewarm-info <path.alpw>            Validate and inspect an ALPW pipeline warm-up manifest (read-only)
  al-run --enable-plugins [--plugins-dir <dir>] [--plugins-strict]
                                               Scan and load optional plugins dir (upscalers, overlays, input, diagnostics; disabled by default)
  al-run --list-plugins [--enable-plugins] [--plugins-dir <dir>]
                                               Report opt-in plugin policy or list validated plugins/<id>/plugin.json manifests
  al-run --plugin-info <id> --enable-plugins [--plugins-dir <dir>]
                                               Inspect one validated plugin manifest by id (read-only)
  al-run --prewarm-manifest <path.alpw>        Load and queue cached pipeline keys from an ALPW warm-up manifest at startup
  al-run --exec <path.exe> [--inspect-only] [--guest-args \"...\"] [--trace-out <json>] [--capture <png>] [--max-frames <N>] [--no-gpu] [--host-dx]
                                               Inspect or execute a real compiled external PE64 binary
  al-run --help | -h                           Print this help message

Optional Host Modifiers (standalone or combined with --exec / --self-test* / --doctor):
  --enable-plugins                             Enable opt-in plugin discovery and loading (default dir: ./plugins; disabled by default)
  --plugins-dir <dir>                          Override plugin scan directory (requires --enable-plugins)
  --plugins-strict                             Fail fast if any enabled plugin fails validation, SHA-256 check, or init (requires --enable-plugins)
  --plugins-allow-override                     Allow ABI v2 IMPORT_OVERRIDE plugins to override built-in HLE exports (default: off; requires --enable-plugins)
  --prewarm-manifest <path.alpw>               Load and validate an ALPW pipeline warm-up manifest at startup";

#[derive(Debug, Clone, PartialEq, Eq)]
enum CliCommand {
    Help,
    Doctor,
    CompatReport {
        json_only: bool,
        out_path: Option<PathBuf>,
        no_save: bool,
    },
    DemoWindow {
        demo_frames: Option<u64>,
        width: u32,
        height: u32,
        present_mode: PresentMode,
        fps: Option<u32>,
        capture_path: Option<PathBuf>,
        out_path: Option<PathBuf>,
        no_save: bool,
    },
    QuickTest {
        demo_frames: u64,
        width: u32,
        height: u32,
        present_mode: PresentMode,
        fps: Option<u32>,
        capture_path: Option<PathBuf>,
        out_path: Option<PathBuf>,
        no_save: bool,
    },
    FullTest {
        demo_frames: u64,
        width: u32,
        height: u32,
        present_mode: PresentMode,
        fps: Option<u32>,
        capture_path: Option<PathBuf>,
        out_path: Option<PathBuf>,
        no_save: bool,
    },
    SelfTest,
    SelfTestPe64 {
        live_gpu: bool,
        out_path: Option<PathBuf>,
    },
    SelfTestD3d12Com {
        live_gpu: bool,
        out_path: Option<PathBuf>,
        png_path: Option<PathBuf>,
    },
    SelfTestFullCom {
        live_gpu: bool,
        out_path: Option<PathBuf>,
        png_path: Option<PathBuf>,
    },
    SelfTestDxgiWindow {
        live_gpu: bool,
        out_path: Option<PathBuf>,
        png_path: Option<PathBuf>,
    },
    Inspect(PathBuf),
    PrewarmInfo(PathBuf),
    ListPlugins,
    PluginInfo(String),
    HostTools,
    Exec {
        path: PathBuf,
        inspect_only: bool,
        guest_args: Option<String>,
        live_gpu: bool,
        host_dx: bool,
        json_only: bool,
        out_path: Option<PathBuf>,
        capture_path: Option<PathBuf>,
        max_frames: Option<u64>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedCli {
    command: CliCommand,
    host_options: RuntimeHostOptions,
    plugins_strict: bool,
    plugins_allow_override: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_cli_args_from<I, S>(args: I) -> Result<CliCommand, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    parse_cli_with_host_options_from(args).map(|parsed| parsed.command)
}

fn parse_cli_with_host_options_from<I, S>(args: I) -> Result<ParsedCli, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let collected: Vec<String> = args.into_iter().map(|s| s.as_ref().to_owned()).collect();
    if collected.is_empty() {
        return Ok(ParsedCli {
            command: CliCommand::Help,
            host_options: RuntimeHostOptions::default(),
            plugins_strict: false,
            plugins_allow_override: false,
        });
    }

    let mut i = 0usize;
    let mut cmd: Option<CliCommand> = None;
    let mut json_only = false;
    let mut out_path: Option<PathBuf> = None;
    let mut png_path: Option<PathBuf> = None;
    let mut demo_frames: Option<u64> = None;
    let mut demo_width: u32 = 1280;
    let mut demo_height: u32 = 720;
    let mut demo_present_mode = PresentMode::Mailbox;
    let mut demo_fps: Option<u32> = Some(60);
    let mut capture_path: Option<PathBuf> = None;
    let mut has_demo_opts = false;
    let mut live_gpu = true;
    let mut no_save = false;
    let mut inspect_only = false;
    let mut guest_args: Option<String> = None;
    let mut host_dx = false;
    let mut max_frames: Option<u64> = None;
    let mut enable_plugins = false;
    let mut plugins_strict = false;
    let mut plugins_allow_override = false;
    let mut plugins_dir: Option<PathBuf> = None;
    let mut prewarm_manifest: Option<PathBuf> = None;

    while i < collected.len() {
        match collected[i].as_str() {
            "-h" | "--help" => {
                return Ok(ParsedCli {
                    command: CliCommand::Help,
                    host_options: RuntimeHostOptions::default(),
                    plugins_strict: false,
                    plugins_allow_override: false,
                });
            }
            "--doctor" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::Doctor);
                i += 1;
            }
            "--compat-report" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::CompatReport {
                    json_only: false,
                    out_path: None,
                    no_save: false,
                });
                i += 1;
            }
            "--demo-window" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::DemoWindow {
                    demo_frames: None,
                    width: 1280,
                    height: 720,
                    present_mode: PresentMode::Mailbox,
                    fps: Some(60),
                    capture_path: None,
                    out_path: None,
                    no_save: false,
                });
                i += 1;
            }
            "--quick-test" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::QuickTest {
                    demo_frames: 300,
                    width: 1280,
                    height: 720,
                    present_mode: PresentMode::Mailbox,
                    fps: Some(60),
                    capture_path: None,
                    out_path: None,
                    no_save: false,
                });
                i += 1;
            }
            "--full-test" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::FullTest {
                    demo_frames: 300,
                    width: 1280,
                    height: 720,
                    present_mode: PresentMode::Mailbox,
                    fps: Some(60),
                    capture_path: None,
                    out_path: None,
                    no_save: false,
                });
                i += 1;
            }
            "--no-save" => {
                no_save = true;
                i += 1;
            }
            "--demo-frames" => {
                let v = collected
                    .get(i + 1)
                    .ok_or_else(|| "--demo-frames requires a <u64> argument".to_owned())?;
                let parsed = v
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --demo-frames `{v}`: {e}"))?;
                demo_frames = Some(parsed.max(1));
                has_demo_opts = true;
                i += 2;
            }
            "--width" => {
                let v = collected
                    .get(i + 1)
                    .ok_or_else(|| "--width requires a <u32> argument".to_owned())?;
                demo_width = v
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --width `{v}`: {e}"))?
                    .clamp(64, 16_384);
                has_demo_opts = true;
                i += 2;
            }
            "--height" => {
                let v = collected
                    .get(i + 1)
                    .ok_or_else(|| "--height requires a <u32> argument".to_owned())?;
                demo_height = v
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --height `{v}`: {e}"))?
                    .clamp(64, 16_384);
                has_demo_opts = true;
                i += 2;
            }
            "--present-mode" => {
                let v = collected
                    .get(i + 1)
                    .ok_or_else(|| "--present-mode requires fifo|mailbox|immediate".to_owned())?;
                demo_present_mode = match v.to_ascii_lowercase().as_str() {
                    "fifo" => PresentMode::Fifo,
                    "mailbox" => PresentMode::Mailbox,
                    "immediate" => PresentMode::ImmediateAllowTearing,
                    other => {
                        return Err(format!(
                            "unknown --present-mode `{other}` (expected fifo, mailbox, or immediate)"
                        ));
                    }
                };
                has_demo_opts = true;
                i += 2;
            }
            "--fps" => {
                let v = collected
                    .get(i + 1)
                    .ok_or_else(|| "--fps requires a <u32> argument (0 for uncapped)".to_owned())?;
                let parsed = v
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --fps `{v}`: {e}"))?;
                demo_fps = if parsed == 0 { None } else { Some(parsed) };
                has_demo_opts = true;
                i += 2;
            }
            "--capture" => {
                let p = collected
                    .get(i + 1)
                    .ok_or_else(|| "--capture requires a <path> argument".to_owned())?;
                capture_path = Some(validate_cli_path("--capture", p)?);
                i += 2;
            }
            "--json" => {
                json_only = true;
                i += 1;
            }
            "--out" | "--output" | "--trace-out" => {
                let flag = collected[i].as_str();
                let p = collected
                    .get(i + 1)
                    .ok_or_else(|| format!("{flag} requires a <path> argument"))?;
                out_path = Some(validate_cli_path(flag, p)?);
                i += 2;
            }
            "--png" => {
                let p = collected
                    .get(i + 1)
                    .ok_or_else(|| "--png requires a <path> argument".to_owned())?;
                png_path = Some(validate_cli_path("--png", p)?);
                i += 2;
            }
            "--no-gpu" => {
                live_gpu = false;
                i += 1;
            }
            "--self-test" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::SelfTest);
                i += 1;
            }
            "--self-test-pe64" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::SelfTestPe64 {
                    live_gpu: true,
                    out_path: None,
                });
                i += 1;
            }
            "--self-test-d3d12-com" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::SelfTestD3d12Com {
                    live_gpu: true,
                    out_path: None,
                    png_path: None,
                });
                i += 1;
            }
            "--self-test-full-com" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::SelfTestFullCom {
                    live_gpu: true,
                    out_path: None,
                    png_path: None,
                });
                i += 1;
            }
            "--self-test-dxgi-window" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::SelfTestDxgiWindow {
                    live_gpu: true,
                    out_path: None,
                    png_path: None,
                });
                i += 1;
            }
            "--inspect" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                let p = collected
                    .get(i + 1)
                    .ok_or_else(|| "--inspect requires a <pe64-path> argument".to_owned())?;
                cmd = Some(CliCommand::Inspect(validate_cli_path("--inspect", p)?));
                i += 2;
            }
            "--exec" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                let p = collected
                    .get(i + 1)
                    .ok_or_else(|| "--exec requires a <path.exe> argument".to_owned())?;
                cmd = Some(CliCommand::Exec {
                    path: validate_cli_path("--exec", p)?,
                    inspect_only: false,
                    guest_args: None,
                    live_gpu: true,
                    host_dx: false,
                    json_only: false,
                    out_path: None,
                    capture_path: None,
                    max_frames: None,
                });
                i += 2;
            }
            "--inspect-only" => {
                inspect_only = true;
                i += 1;
            }
            "--guest-args" => {
                let raw = collected
                    .get(i + 1)
                    .ok_or_else(|| "--guest-args requires an argument string".to_owned())?;
                guest_args = Some(raw.clone());
                i += 2;
            }
            "--host-dx" => {
                host_dx = true;
                i += 1;
            }
            "--max-frames" => {
                let v = collected
                    .get(i + 1)
                    .ok_or_else(|| "--max-frames requires a <u64> argument".to_owned())?;
                let parsed = v
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --max-frames `{v}`: {e}"))?;
                max_frames = Some(parsed.max(1));
                i += 2;
            }
            "--enable-plugins" => {
                enable_plugins = true;
                i += 1;
            }
            "--plugins-strict" => {
                plugins_strict = true;
                i += 1;
            }
            "--plugins-allow-override" => {
                plugins_allow_override = true;
                i += 1;
            }
            "--list-plugins" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::ListPlugins);
                i += 1;
            }
            "--plugin-info" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                let id = collected
                    .get(i + 1)
                    .ok_or_else(|| "--plugin-info requires a <plugin-id> argument".to_owned())?;
                cmd = Some(CliCommand::PluginInfo(validate_plugin_id_arg(id)?));
                i += 2;
            }
            "--plugins-dir" => {
                let p = collected
                    .get(i + 1)
                    .ok_or_else(|| "--plugins-dir requires a <dir> argument".to_owned())?;
                plugins_dir = Some(validate_cli_path("--plugins-dir", p)?);
                i += 2;
            }
            "--prewarm-manifest" => {
                let p = collected
                    .get(i + 1)
                    .ok_or_else(|| "--prewarm-manifest requires a <path> argument".to_owned())?;
                prewarm_manifest = Some(validate_cli_path("--prewarm-manifest", p)?);
                i += 2;
            }
            "--prewarm-info" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                let p = collected
                    .get(i + 1)
                    .ok_or_else(|| "--prewarm-info requires a <path> argument".to_owned())?;
                cmd = Some(CliCommand::PrewarmInfo(validate_cli_path(
                    "--prewarm-info",
                    p,
                )?));
                i += 2;
            }
            other => return Err(format!("unknown argument `{other}`\n\n{HELP_TEXT}")),
        }
    }

    if !enable_plugins && plugins_dir.is_some() {
        return Err(
            "--plugins-dir requires --enable-plugins (plugins are disabled by default)".to_owned(),
        );
    }
    if !enable_plugins && plugins_strict {
        return Err(
            "--plugins-strict requires --enable-plugins (plugins are disabled by default)"
                .to_owned(),
        );
    }
    if !enable_plugins && plugins_allow_override {
        return Err(
            "--plugins-allow-override requires --enable-plugins (plugins are disabled by default)"
                .to_owned(),
        );
    }
    if enable_plugins {
        if let Some(ref dir) = plugins_dir {
            if path_has_parent_traversal(dir) {
                return Err(
                    "--plugins-dir must not contain '..' parent-directory traversal".to_owned(),
                );
            }
        }
    }
    if matches!(cmd, Some(CliCommand::PluginInfo(_))) && !enable_plugins {
        return Err(
            "--plugin-info requires --enable-plugins (plugins are disabled by default)".to_owned(),
        );
    }

    let host_options = RuntimeHostOptions {
        enable_plugins,
        plugins_dir,
        prewarm_manifest,
        prewarm_save_on_shutdown: false,
    };

    if cmd.is_none() && host_options.any_active() {
        cmd = Some(CliCommand::HostTools);
    }

    if matches!(
        cmd,
        Some(CliCommand::Inspect(_)) | Some(CliCommand::PrewarmInfo(_))
    ) && (host_options.any_active() || plugins_strict)
    {
        return Err(
            "--enable-plugins and --prewarm-manifest cannot be combined with --inspect or --prewarm-info"
                .to_owned(),
        );
    }

    let has_exec_opts = inspect_only || guest_args.is_some() || host_dx || max_frames.is_some();

    let resolved_cmd = match cmd {
        Some(CliCommand::CompatReport { .. }) => {
            if has_demo_opts || capture_path.is_some() {
                Err("--demo-frames/--width/--height/--present-mode/--fps/--capture require --demo-window".to_owned())
            } else if has_exec_opts {
                Err(
                    "--inspect-only, --guest-args, --host-dx, and --max-frames require --exec"
                        .to_owned(),
                )
            } else {
                Ok(CliCommand::CompatReport {
                    json_only,
                    out_path,
                    no_save,
                })
            }
        }
        Some(CliCommand::DemoWindow { .. }) => {
            if json_only {
                Err(
                    "--json is only supported with --compat-report or --exec --inspect-only"
                        .to_owned(),
                )
            } else if has_exec_opts {
                Err(
                    "--inspect-only, --guest-args, --host-dx, and --max-frames require --exec"
                        .to_owned(),
                )
            } else {
                Ok(CliCommand::DemoWindow {
                    demo_frames,
                    width: demo_width,
                    height: demo_height,
                    present_mode: demo_present_mode,
                    fps: demo_fps,
                    capture_path,
                    out_path,
                    no_save,
                })
            }
        }
        Some(CliCommand::QuickTest { .. }) => {
            if json_only || png_path.is_some() {
                Err("--json and --png are not valid with --quick-test".to_owned())
            } else if has_exec_opts {
                Err(
                    "--inspect-only, --guest-args, --host-dx, and --max-frames require --exec"
                        .to_owned(),
                )
            } else {
                Ok(CliCommand::QuickTest {
                    demo_frames: demo_frames.unwrap_or(300),
                    width: demo_width,
                    height: demo_height,
                    present_mode: demo_present_mode,
                    fps: demo_fps,
                    capture_path,
                    out_path,
                    no_save,
                })
            }
        }
        Some(CliCommand::FullTest { .. }) => {
            if json_only || png_path.is_some() {
                Err("--json and --png are not valid with --full-test".to_owned())
            } else if has_exec_opts {
                Err(
                    "--inspect-only, --guest-args, --host-dx, and --max-frames require --exec"
                        .to_owned(),
                )
            } else {
                Ok(CliCommand::FullTest {
                    demo_frames: demo_frames.unwrap_or(300),
                    width: demo_width,
                    height: demo_height,
                    present_mode: demo_present_mode,
                    fps: demo_fps,
                    capture_path,
                    out_path,
                    no_save,
                })
            }
        }
        Some(CliCommand::SelfTestPe64 { .. }) => {
            if json_only {
                Err(
                    "--json is only supported with --compat-report or --exec --inspect-only"
                        .to_owned(),
                )
            } else if png_path.is_some() {
                Err(
                    "--png is only supported with --self-test-d3d12-com, --self-test-full-com, or --self-test-dxgi-window"
                        .to_owned(),
                )
            } else if has_demo_opts || capture_path.is_some() {
                Err("--demo-frames/--width/--height/--present-mode/--fps/--capture require --demo-window".to_owned())
            } else if has_exec_opts {
                Err(
                    "--inspect-only, --guest-args, --host-dx, and --max-frames require --exec"
                        .to_owned(),
                )
            } else {
                Ok(CliCommand::SelfTestPe64 { live_gpu, out_path })
            }
        }
        Some(CliCommand::SelfTestD3d12Com { .. }) => {
            if json_only {
                Err(
                    "--json is only supported with --compat-report or --exec --inspect-only"
                        .to_owned(),
                )
            } else if has_demo_opts || capture_path.is_some() {
                Err("--demo-frames/--width/--height/--present-mode/--fps/--capture require --demo-window".to_owned())
            } else if has_exec_opts {
                Err(
                    "--inspect-only, --guest-args, --host-dx, and --max-frames require --exec"
                        .to_owned(),
                )
            } else {
                Ok(CliCommand::SelfTestD3d12Com {
                    live_gpu,
                    out_path,
                    png_path,
                })
            }
        }
        Some(CliCommand::SelfTestFullCom { .. }) => {
            if json_only {
                Err(
                    "--json is only supported with --compat-report or --exec --inspect-only"
                        .to_owned(),
                )
            } else if has_demo_opts || capture_path.is_some() {
                Err("--demo-frames/--width/--height/--present-mode/--fps/--capture require --demo-window".to_owned())
            } else if has_exec_opts {
                Err(
                    "--inspect-only, --guest-args, --host-dx, and --max-frames require --exec"
                        .to_owned(),
                )
            } else {
                Ok(CliCommand::SelfTestFullCom {
                    live_gpu,
                    out_path,
                    png_path,
                })
            }
        }
        Some(CliCommand::SelfTestDxgiWindow { .. }) => {
            if json_only {
                Err(
                    "--json is only supported with --compat-report or --exec --inspect-only"
                        .to_owned(),
                )
            } else if has_demo_opts || capture_path.is_some() {
                Err("--demo-frames/--width/--height/--present-mode/--fps/--capture require --demo-window".to_owned())
            } else if has_exec_opts {
                Err(
                    "--inspect-only, --guest-args, --host-dx, and --max-frames require --exec"
                        .to_owned(),
                )
            } else {
                Ok(CliCommand::SelfTestDxgiWindow {
                    live_gpu,
                    out_path,
                    png_path,
                })
            }
        }
        Some(CliCommand::Exec { path, .. }) => {
            if png_path.is_some() {
                Err(
                    "--png is only supported with --self-test-d3d12-com, --self-test-full-com, or --self-test-dxgi-window (use --capture with --exec)"
                        .to_owned(),
                )
            } else if has_demo_opts {
                Err(
                    "--demo-frames/--width/--height/--present-mode/--fps require --demo-window"
                        .to_owned(),
                )
            } else if inspect_only && (capture_path.is_some() || max_frames.is_some()) {
                Err("--capture and --max-frames cannot be combined with --inspect-only".to_owned())
            } else if json_only && !inspect_only {
                Err("--json with --exec requires --inspect-only (use --trace-out for execution JSON)".to_owned())
            } else {
                Ok(CliCommand::Exec {
                    path,
                    inspect_only,
                    guest_args,
                    live_gpu,
                    host_dx,
                    json_only,
                    out_path,
                    capture_path,
                    max_frames,
                })
            }
        }
        Some(other) => {
            if json_only || out_path.is_some() || png_path.is_some() || !live_gpu || no_save {
                Err(
                    "--json, --out, --png, --no-gpu, and --no-save are not valid with this command"
                        .to_owned(),
                )
            } else if has_demo_opts || capture_path.is_some() {
                Err("--demo-frames/--width/--height/--present-mode/--fps/--capture require --demo-window".to_owned())
            } else if has_exec_opts {
                Err(
                    "--inspect-only, --guest-args, --host-dx, and --max-frames require --exec"
                        .to_owned(),
                )
            } else {
                Ok(other)
            }
        }
        None => Err(HELP_TEXT.to_owned()),
    }?;

    Ok(ParsedCli {
        command: resolved_cmd,
        host_options,
        plugins_strict,
        plugins_allow_override,
    })
}

fn detect_host_cpu_features() -> HostCpuFeatures {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let sse4_2 = std::is_x86_feature_detected!("sse4.2");
        let avx = std::is_x86_feature_detected!("avx");
        let avx2 = std::is_x86_feature_detected!("avx2");
        let xsave = std::is_x86_feature_detected!("xsave");
        #[cfg(target_arch = "x86_64")]
        let (sse4a_supported, clzero_supported) = {
            let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
            let sse4a = if max_ext >= 0x8000_0001 {
                (std::arch::x86_64::__cpuid(0x8000_0001).ecx & (1 << 6)) != 0
            } else {
                false
            };
            let clzero = if max_ext >= 0x8000_0008 {
                (std::arch::x86_64::__cpuid_count(0x8000_0008, 0).ebx & 1) != 0
            } else {
                false
            };
            (sse4a, clzero)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (sse4a_supported, clzero_supported) = (false, false);

        HostCpuFeatures {
            sse4_2,
            avx,
            avx2,
            xsave,
            sse4a_supported,
            clzero_supported,
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        HostCpuFeatures::default()
    }
}

fn count_external_crates_in_lockfile() -> Option<usize> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lock_path = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("Cargo.lock"))
        .filter(|p| p.is_file())
        .or_else(|| {
            let cwd_lock = PathBuf::from("Cargo.lock");
            cwd_lock.is_file().then_some(cwd_lock)
        })?;
    let text = fs::read_to_string(lock_path).ok()?;
    let ext_count = text
        .lines()
        .filter(|line| line.trim_start().starts_with("source = "))
        .count();
    Some(ext_count)
}

fn run_doctor() -> ExitCode {
    let info = build_info();
    let cpu = detect_host_cpu_features();
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "al-run-doctor",
        "AnotherLayer",
        "doctor",
        cpu,
        false,
        RunKind::SyntheticUnitHarness,
    ));

    println!("AnotherLayer Runtime Doctor");
    println!(
        "  Build: {} v{} ({}/{}, {})",
        info.crate_name, info.crate_version, info.target_os, info.target_arch, info.profile
    );
    match count_external_crates_in_lockfile() {
        Some(ext) => println!(
            "  Dependencies: external_crates={ext} (zero-external-crate stdlib policy: {})",
            if ext == 0 { "OK" } else { "VIOLATION" }
        ),
        None => {
            println!("  Dependencies: zero-external-crate stdlib build (Cargo.lock not in cwd)")
        }
    }
    println!(
        "  Host CPU: sse4.2={} avx={} avx2={} xsave={} sse4a={} clzero={} needs_isa_rewrite={}",
        cpu.sse4_2,
        cpu.avx,
        cpu.avx2,
        cpu.xsave,
        cpu.sse4a_supported,
        cpu.clzero_supported,
        cpu.needs_isa_rewrite()
    );

    match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(vk_dev) => {
            let adapter = vk_dev.adapter_info();
            let vk_caps = vk_dev.capabilities().vulkan;
            println!(
                "  Vulkan: `{}` (vendor=0x{:04x} device=0x{:04x} api={})",
                adapter.device_name,
                adapter.vendor_id,
                adapter.device_id,
                adapter.api_version_string()
            );
            if let Some(c) = vk_caps {
                println!(
                    "    Subgroups: size={} range={}..={} size_control={} wave64_supported={} baseline_bindless={} ray_query={}",
                    c.subgroup_size,
                    c.min_subgroup_size,
                    c.max_subgroup_size,
                    c.subgroup_size_control,
                    c.supports_wave64(),
                    c.meets_baseline(),
                    c.ray_query
                );
            }
            if let Ok(b) = vk_dev.query_memory_budget() {
                let headroom = b.budget_bytes.saturating_sub(b.used_bytes);
                println!(
                    "    VRAM Budget (VK_EXT_memory_budget): used={:.2} MiB / budget={:.2} MiB (headroom={:.2} MiB)",
                    b.used_bytes as f64 / (1024.0 * 1024.0),
                    b.budget_bytes as f64 / (1024.0 * 1024.0),
                    headroom as f64 / (1024.0 * 1024.0),
                );
            }
        }
        Err(err) => {
            println!("  Vulkan: unavailable ({err})");
        }
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(d3d_dev) => {
            let info = d3d_dev.adapter_info();
            let d3d_caps = d3d_dev.capabilities().d3d12;
            let (budget_b, used_b, _, _) =
                d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
            if let Some(c) = d3d_caps {
                println!(
                    "  DirectX 12: `{}` (SM {}.{}, DXR Tier {}, resource_binding_tier={})",
                    info.description,
                    c.shader_model_major,
                    c.shader_model_minor,
                    c.dxr_tier,
                    c.resource_binding_tier
                );
            } else {
                println!("  DirectX 12: `{}`", info.description);
            }
            println!(
                "    DXGI VRAM: used={:.2} MiB / budget={:.2} MiB",
                used_b as f64 / (1024.0 * 1024.0),
                budget_b as f64 / (1024.0 * 1024.0)
            );
        }
        Err(err) => {
            println!("  DirectX 12: unavailable ({err})");
        }
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        println!("  DirectX 12: skipped (Vulkan-only non-Windows target)");
    }

    let snap = recorder.snapshot(16);
    println!("  Telemetry: rows_lost={}", snap.rows_lost);
    if snap.rows_lost == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn escape_json_str(s: &str) -> String {
    let clean = sanitize_crash_text(s);
    let mut out = String::with_capacity(clean.len() + 8);
    for ch in clean.chars() {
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

struct CompatReportOutput {
    plain_english: String,
    json: String,
    rows_lost: u64,
}

#[allow(clippy::too_many_lines)]
fn build_compat_report() -> CompatReportOutput {
    let info = build_info();
    let cpu = detect_host_cpu_features();
    let ext_crates = count_external_crates_in_lockfile();
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "al-run-compat-report",
        "AnotherLayer",
        "compat-report",
        cpu,
        false,
        RunKind::SyntheticUnitHarness,
    ));

    // Audio readiness (48 kHz stereo WASAPI on Windows or CaptureAudioSink fallback)
    let mut audio_sink = open_default_audio_sink();
    let silence = [0.0f32; 960]; // 480 stereo frames (10 ms)
    let audio_write_ok = audio_sink.write_stereo_f32(&silence).is_ok();
    let audio_backend = audio_sink.backend_name();
    let audio_rate_hz = audio_sink.sample_rate_hz();
    let audio_channels = audio_sink.channels();

    // Input readiness (Win32 XInput + Linux evdev sysfs discovery)
    let input_rt = InputRuntime::new();
    let xinput_poller = Win32XInputPoller::open_or_stub();
    let xinput_summary = xinput_poller.poll_into(&input_rt);
    let evdev_pads = discover_gamepads();
    let evdev_names: Vec<String> = evdev_pads
        .iter()
        .map(|p| sanitize_crash_text(&p.name))
        .collect();

    let mut plain = String::with_capacity(2048);
    let _ = writeln!(plain, "AnotherLayer Compatibility & Readiness Report");
    let _ = writeln!(
        plain,
        "  Build: {} v{} ({}/{}, {}) | External Crates: {}",
        info.crate_name,
        info.crate_version,
        info.target_os,
        info.target_arch,
        info.profile,
        ext_crates.map_or_else(|| "0 (stdlib-only)".to_owned(), |c| c.to_string())
    );
    let _ = writeln!(
        plain,
        "  CPU: sse4.2={} avx={} avx2={} xsave={} | AMD ISA rewrite needed: {}",
        cpu.sse4_2,
        cpu.avx,
        cpu.avx2,
        cpu.xsave,
        if cpu.needs_isa_rewrite() {
            "yes (automatic .pdata rewrite active)"
        } else {
            "no (native AMD ISA)"
        }
    );

    let mut vk_json = String::from("    \"available\": false,\n");
    let mut readiness_status = "DEGRADED_HEADLESS";
    let mut readiness_note =
        "No live Vulkan 1.4 hardware GPU detected; running headless/CPU subsystems only."
            .to_owned();

    match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(vk_dev) => {
            let adapter = vk_dev.adapter_info();
            let vk_caps = vk_dev.capabilities().vulkan;
            let profile = DeviceCapabilityProfile::probe_live(&vk_dev).ok();
            let plan = profile.as_ref().map(AdaptivePipelinePlan::derive);
            let budget = vk_dev.query_memory_budget().ok();

            let baseline_ok = vk_caps.is_some_and(|c| c.meets_baseline());
            let ray_query_ok = vk_caps.is_some_and(|c| c.ray_query);
            let wave_label = plan.as_ref().map_or("unknown", |p| {
                if matches!(p.wave_target, WaveTarget::Wave64) {
                    "Wave64"
                } else {
                    "Wave32"
                }
            });

            if baseline_ok {
                readiness_status = "READY";
                readiness_note = format!(
                    "GPU `{}` passes Vulkan {} baseline ({}, {} RT) with {} audio and {} input ready.",
                    sanitize_crash_text(&adapter.device_name),
                    adapter.api_version_string(),
                    wave_label,
                    if ray_query_ok { "hardware ray_query" } else { "compute/PCF fallback" },
                    audio_backend,
                    if cfg!(windows) { xinput_summary.library_name } else { "evdev" }
                );
            } else {
                readiness_status = "UNSUPPORTED_GPU";
                readiness_note = format!(
                    "GPU `{}` does not meet Vulkan 1.3/1.4 bindless+timeline baseline.",
                    sanitize_crash_text(&adapter.device_name)
                );
            }

            let _ = writeln!(
                plain,
                "  GPU (Vulkan {}): `{}` (vendor=0x{:04x} device=0x{:04x} driver={})",
                adapter.api_version_string(),
                sanitize_crash_text(&adapter.device_name),
                adapter.vendor_id,
                adapter.device_id,
                adapter.driver_version
            );
            if let Some(c) = vk_caps {
                let _ = writeln!(
                    plain,
                    "  Wave & Limits: subgroup={} (range {}..{}, size_control={}, wave64={}) | baseline={} | ray_query={}",
                    c.subgroup_size,
                    c.min_subgroup_size,
                    c.max_subgroup_size,
                    c.subgroup_size_control,
                    c.supports_wave64(),
                    c.meets_baseline(),
                    c.ray_query
                );
            }
            if let (Some(prof), Some(pl)) = (&profile, &plan) {
                let _ = writeln!(
                    plain,
                    "  Adaptive Plan: {} (pref_sg={}) | ubo_align={}B | push={}B | queue={} | tex={} | rt={}",
                    wave_label,
                    pl.preferred_subgroup_size,
                    pl.ubo_offset_alignment_bytes,
                    pl.inline_push_constant_budget_bytes,
                    pl.async_compute_policy.as_str(),
                    pl.small_texture_pool_mode.as_str(),
                    pl.rt_execution_mode.as_str()
                );
                let _ = prof;
            }
            if let Some(b) = budget {
                let used_mib = b.used_bytes as f64 / (1024.0 * 1024.0);
                let budget_mib = b.budget_bytes as f64 / (1024.0 * 1024.0);
                let headroom_mib =
                    b.budget_bytes.saturating_sub(b.used_bytes) as f64 / (1024.0 * 1024.0);
                let _ = writeln!(
                    plain,
                    "  VRAM Budget: used={used_mib:.1} MiB / budget={budget_mib:.1} MiB (headroom={headroom_mib:.1} MiB)"
                );
            }

            vk_json.clear();
            vk_json.push_str("    \"available\": true,\n");
            let _ = writeln!(
                vk_json,
                "    \"device_name\": \"{}\",",
                escape_json_str(&adapter.device_name)
            );
            let _ = writeln!(
                vk_json,
                "    \"vendor_id\": \"0x{:04x}\",",
                adapter.vendor_id
            );
            let _ = writeln!(
                vk_json,
                "    \"device_id\": \"0x{:04x}\",",
                adapter.device_id
            );
            let _ = writeln!(
                vk_json,
                "    \"driver_version\": {},",
                adapter.driver_version
            );
            let _ = writeln!(
                vk_json,
                "    \"api_version\": \"{}\",",
                escape_json_str(&adapter.api_version_string())
            );
            if let Some(c) = vk_caps {
                let _ = writeln!(vk_json, "    \"subgroup_size\": {},", c.subgroup_size);
                let _ = writeln!(
                    vk_json,
                    "    \"min_subgroup_size\": {},",
                    c.min_subgroup_size
                );
                let _ = writeln!(
                    vk_json,
                    "    \"max_subgroup_size\": {},",
                    c.max_subgroup_size
                );
                let _ = writeln!(
                    vk_json,
                    "    \"subgroup_size_control\": {},",
                    c.subgroup_size_control
                );
                let _ = writeln!(vk_json, "    \"supports_wave64\": {},", c.supports_wave64());
                let _ = writeln!(vk_json, "    \"meets_baseline\": {},", c.meets_baseline());
                let _ = writeln!(vk_json, "    \"ray_query\": {},", c.ray_query);
            }
            if let Some(pl) = plan {
                let _ = writeln!(vk_json, "    \"wave_target\": \"{wave_label}\",");
                let _ = writeln!(
                    vk_json,
                    "    \"ubo_offset_alignment_bytes\": {},",
                    pl.ubo_offset_alignment_bytes
                );
                let _ = writeln!(
                    vk_json,
                    "    \"inline_push_constant_budget_bytes\": {},",
                    pl.inline_push_constant_budget_bytes
                );
                let _ = writeln!(
                    vk_json,
                    "    \"async_compute_policy\": \"{}\",",
                    pl.async_compute_policy.as_str()
                );
                let _ = writeln!(
                    vk_json,
                    "    \"small_texture_pool_mode\": \"{}\",",
                    pl.small_texture_pool_mode.as_str()
                );
                let _ = writeln!(
                    vk_json,
                    "    \"rt_execution_mode\": \"{}\",",
                    pl.rt_execution_mode.as_str()
                );
            }
            if let Some(b) = budget {
                let used_mib = b.used_bytes as f64 / (1024.0 * 1024.0);
                let budget_mib = b.budget_bytes as f64 / (1024.0 * 1024.0);
                let headroom_mib =
                    b.budget_bytes.saturating_sub(b.used_bytes) as f64 / (1024.0 * 1024.0);
                let _ = writeln!(vk_json, "    \"vram_used_mib\": {used_mib:.2},");
                let _ = writeln!(vk_json, "    \"vram_budget_mib\": {budget_mib:.2},");
                let _ = writeln!(vk_json, "    \"vram_headroom_mib\": {headroom_mib:.2}");
            } else {
                let _ = writeln!(vk_json, "    \"vram_budget_mib\": null");
            }
        }
        Err(err) => {
            let clean_err = escape_json_str(&format!("{err}"));
            let _ = writeln!(plain, "  GPU (Vulkan): unavailable ({clean_err})");
            let _ = writeln!(vk_json, "    \"error\": \"{clean_err}\"");
        }
    }

    #[allow(unused_mut)]
    let mut d3d_json = String::from("null");
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(d3d_dev) => {
            let d_info = d3d_dev.adapter_info();
            let d_caps = d3d_dev.capabilities().d3d12;
            let (budget_b, used_b, _, _) =
                d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
            let sm = d_caps.map_or_else(
                || "unknown".to_owned(),
                |c| format!("{}.{}", c.shader_model_major, c.shader_model_minor),
            );
            let dxr = d_caps.map_or(0, |c| c.dxr_tier);
            let _ = writeln!(
                plain,
                "  DirectX 12: `{}` (SM {sm}, DXR Tier {dxr}, DXGI {:.1}/{:.1} MiB)",
                sanitize_crash_text(&d_info.description),
                used_b as f64 / (1024.0 * 1024.0),
                budget_b as f64 / (1024.0 * 1024.0)
            );
            d3d_json = format!(
                "{{\"device_name\":\"{}\",\"shader_model\":\"{sm}\",\"dxr_tier\":{dxr},\"dxgi_used_mib\":{:.2},\"dxgi_budget_mib\":{:.2}}}",
                escape_json_str(&d_info.description),
                used_b as f64 / (1024.0 * 1024.0),
                budget_b as f64 / (1024.0 * 1024.0)
            );
        }
        Err(err) => {
            let _ = writeln!(
                plain,
                "  DirectX 12: unavailable ({})",
                sanitize_crash_text(&format!("{err}"))
            );
        }
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        let _ = writeln!(
            plain,
            "  DirectX 12: skipped (Vulkan-only non-Windows target)"
        );
    }

    let _ = writeln!(
        plain,
        "  Audio: backend={audio_backend} | {audio_rate_hz} Hz {audio_channels}ch | smoke_write_ok={audio_write_ok}"
    );
    let _ = writeln!(
        plain,
        "  Input: xinput_dll={} connected_slots={} | linux_evdev_gamepads={}",
        xinput_summary.library_name,
        xinput_summary.connected_slots,
        evdev_names.len()
    );
    let _ = writeln!(
        plain,
        "  Shader Cache: ALSC v{SHADER_CACHE_VERSION} (ALZ1 pure-std compression + CRC32 + SHA-256)"
    );
    let _ = writeln!(plain, "  Verdict: {readiness_status} -- {readiness_note}");

    let snap = recorder.snapshot(32);
    let mut json = String::with_capacity(2048);
    json.push_str("{\n");
    json.push_str("  \"schema_version\": 1,\n");
    json.push_str("  \"report_kind\": \"anotherlayer_compat_report\",\n");
    let _ = writeln!(json, "  \"readiness_status\": \"{readiness_status}\",");
    let _ = writeln!(
        json,
        "  \"readiness_summary\": \"{}\",",
        escape_json_str(&readiness_note)
    );
    json.push_str("  \"build\": {\n");
    let _ = writeln!(
        json,
        "    \"crate_name\": \"{}\",",
        escape_json_str(info.crate_name)
    );
    let _ = writeln!(
        json,
        "    \"crate_version\": \"{}\",",
        escape_json_str(info.crate_version)
    );
    let _ = writeln!(
        json,
        "    \"target_os\": \"{}\",",
        escape_json_str(info.target_os)
    );
    let _ = writeln!(
        json,
        "    \"target_arch\": \"{}\",",
        escape_json_str(info.target_arch)
    );
    let _ = writeln!(
        json,
        "    \"profile\": \"{}\",",
        escape_json_str(info.profile)
    );
    let _ = writeln!(json, "    \"external_crates\": {}", ext_crates.unwrap_or(0));
    json.push_str("  },\n");
    json.push_str("  \"cpu\": {\n");
    let _ = writeln!(json, "    \"sse4_2\": {},", cpu.sse4_2);
    let _ = writeln!(json, "    \"avx\": {},", cpu.avx);
    let _ = writeln!(json, "    \"avx2\": {},", cpu.avx2);
    let _ = writeln!(json, "    \"xsave\": {},", cpu.xsave);
    let _ = writeln!(json, "    \"sse4a\": {},", cpu.sse4a_supported);
    let _ = writeln!(json, "    \"clzero\": {},", cpu.clzero_supported);
    let _ = writeln!(
        json,
        "    \"needs_isa_rewrite\": {}",
        cpu.needs_isa_rewrite()
    );
    json.push_str("  },\n");
    json.push_str("  \"vulkan\": {\n");
    json.push_str(&vk_json);
    json.push_str("  },\n");
    let _ = writeln!(json, "  \"d3d12\": {d3d_json},");
    json.push_str("  \"audio\": {\n");
    let _ = writeln!(json, "    \"backend\": \"{audio_backend}\",");
    let _ = writeln!(json, "    \"sample_rate_hz\": {audio_rate_hz},");
    let _ = writeln!(json, "    \"channels\": {audio_channels},");
    let _ = writeln!(json, "    \"smoke_write_ok\": {audio_write_ok}");
    json.push_str("  },\n");
    json.push_str("  \"input\": {\n");
    let _ = writeln!(
        json,
        "    \"xinput_library\": \"{}\",",
        xinput_summary.library_name
    );
    let _ = writeln!(
        json,
        "    \"xinput_connected_slots\": {},",
        xinput_summary.connected_slots
    );
    let _ = writeln!(
        json,
        "    \"xinput_connected_mask\": {},",
        xinput_summary.connected_mask
    );
    let evdev_json: Vec<String> = evdev_names
        .iter()
        .map(|n| format!("\"{}\"", escape_json_str(n)))
        .collect();
    let _ = writeln!(
        json,
        "    \"linux_evdev_gamepads\": [{}]",
        evdev_json.join(", ")
    );
    json.push_str("  },\n");
    json.push_str("  \"shader_cache\": {\n");
    let _ = writeln!(json, "    \"alsc_version\": {SHADER_CACHE_VERSION},");
    let _ = writeln!(json, "    \"compression\": \"ALZ1_lane4\",");
    let _ = writeln!(json, "    \"integrity\": \"CRC32+SHA256\"");
    json.push_str("  },\n");
    let _ = writeln!(json, "  \"telemetry_rows_lost\": {}", snap.rows_lost);
    json.push_str("}\n");

    CompatReportOutput {
        plain_english: plain,
        json,
        rows_lost: snap.rows_lost,
    }
}

fn resolve_abs_path(path: &Path) -> String {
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

fn format_report_relative_path_with_base(path: &Path, base_dir: Option<&Path>) -> String {
    let normalize_sep = |raw: &str| {
        raw.replace('\\', "/")
            .trim_start_matches("./")
            .trim_end_matches('/')
            .to_owned()
    };
    let looks_absolute = |norm: &str| {
        norm.starts_with('/')
            || (norm.len() >= 2
                && norm.as_bytes()[0].is_ascii_alphabetic()
                && norm.as_bytes()[1] == b':')
    };

    let norm_path = path.to_string_lossy().replace('\\', "/");
    let norm_path_trimmed = norm_path.trim_start_matches("//?/");

    if let Some(base) = base_dir {
        if let Ok(rel) = path.strip_prefix(base) {
            let s = normalize_sep(&rel.to_string_lossy());
            if !s.is_empty() {
                return s;
            }
        }
        let norm_base_raw = base.to_string_lossy().replace('\\', "/");
        let norm_base = norm_base_raw
            .trim_start_matches("//?/")
            .trim_end_matches('/');
        if let Some(rest) = norm_path_trimmed.strip_prefix(norm_base) {
            if let Some(rel) = rest.strip_prefix('/') {
                let s = normalize_sep(rel);
                if !s.is_empty() {
                    return s;
                }
            }
        }
        if let (Ok(canon_path), Ok(canon_base)) = (fs::canonicalize(path), fs::canonicalize(base)) {
            if let Ok(rel) = canon_path.strip_prefix(&canon_base) {
                let s = normalize_sep(&rel.to_string_lossy());
                if !s.is_empty() {
                    return s;
                }
            }
        }
    }

    if !path.is_absolute() && !looks_absolute(norm_path_trimmed) {
        let rel = normalize_sep(norm_path_trimmed);
        if !rel.is_empty() {
            return rel;
        }
    }

    // Never embed absolute home/user paths into shareable reports when outside cwd.
    norm_path_trimmed
        .rsplit('/')
        .find(|seg| !seg.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| normalize_sep(norm_path_trimmed))
}

fn format_report_relative_path(path: &Path) -> String {
    let cwd = env::current_dir().ok();
    format_report_relative_path_with_base(path, cwd.as_deref())
}

fn write_report_file(path: &Path, content: &str) -> Result<String, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|err| format!("failed creating {}: {err}", parent.display()))?;
        }
    }
    fs::write(path, content).map_err(|err| format!("failed writing {}: {err}", path.display()))?;
    Ok(resolve_abs_path(path))
}

fn resolve_compat_report_path(out_path: Option<&Path>, no_save: bool) -> Option<PathBuf> {
    if no_save {
        None
    } else {
        Some(
            out_path
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("reports/compat-report.txt")),
        )
    }
}

fn resolve_demo_window_paths(
    out_path: Option<&Path>,
    capture_path: Option<&Path>,
    no_save: bool,
) -> (Option<PathBuf>, Option<PathBuf>) {
    if no_save {
        (None, None)
    } else {
        (
            Some(
                out_path
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("reports/demo-window.txt")),
            ),
            Some(
                capture_path
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("reports/demo-capture.png")),
            ),
        )
    }
}

fn resolve_quick_test_paths(
    out_path: Option<&Path>,
    capture_path: Option<&Path>,
    no_save: bool,
) -> (Option<PathBuf>, Option<PathBuf>) {
    if no_save {
        (None, None)
    } else {
        (
            Some(
                out_path
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("reports/hardware-report.md")),
            ),
            Some(
                capture_path
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("reports/demo-capture.png")),
            ),
        )
    }
}

fn run_compat_report(
    json_only: bool,
    out_path: Option<&Path>,
    no_save: bool,
    plugins: Option<&PluginRegistry>,
) -> ExitCode {
    let started = Instant::now();
    let report = build_compat_report();
    dispatch_completed_frames(plugins, 0, started.elapsed().as_micros() as u64);
    let formatted_text = format!(
        "{}--- COMPAT REPORT JSON ---\n{}--- END COMPAT REPORT JSON ---\n",
        report.plain_english, report.json
    );
    let mut saved_abs: Option<String> = None;
    if let Some(p) = resolve_compat_report_path(out_path, no_save) {
        let is_json_ext = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        let body = if json_only || is_json_ext {
            &report.json
        } else {
            &formatted_text
        };
        match write_report_file(&p, body) {
            Ok(abs) => saved_abs = Some(abs),
            Err(err) => {
                eprintln!("al-run --compat-report: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    if json_only {
        print!("{}", report.json);
        if let Some(abs) = saved_abs {
            eprintln!("Saved report to: {abs}");
        }
    } else {
        print!("{formatted_text}");
        if let Some(abs) = saved_abs {
            println!("Saved report to: {abs}");
        }
    }
    if report.rows_lost == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SelfTestSummary {
    pe64_wx_verified: bool,
    pe64_entry_ret: u64,
    vmem_threads: usize,
    vmem_cycles: u64,
    vmem_rwx_rejections: u64,
    vmem_overlaps: usize,
    vfs_traversal_blocked: bool,
    crash_bundle_bytes: usize,
    rows_lost: u64,
}

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

fn build_self_test_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0xE00];
    let preferred_base: u64 = 0x0000_0001_4000_0000;

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let e_lfanew = 0x80usize;
    write_u32(&mut img, 0x3C, e_lfanew as u32);
    write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

    let coff_off = e_lfanew + 4;
    write_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff_off + 2, 5);
    write_u16(&mut img, coff_off + 16, 240);
    write_u16(&mut img, coff_off + 18, 0x0022);

    let opt_off = coff_off + 20;
    write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    img[opt_off + 2] = 14;
    write_u32(&mut img, opt_off + 4, 0x200);
    write_u32(&mut img, opt_off + 16, 0x1000);
    write_u64(&mut img, opt_off + 24, preferred_base);
    write_u32(&mut img, opt_off + 32, 0x1000);
    write_u32(&mut img, opt_off + 36, 0x200);
    write_u32(&mut img, opt_off + 56, 0x6000);
    write_u32(&mut img, opt_off + 60, 0x400);
    write_u16(&mut img, opt_off + 68, 3);
    write_u32(&mut img, opt_off + 108, 16);

    let dir_base = opt_off + 112;
    write_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_IMPORT * 8,
        0x2000,
    );
    write_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4,
        40,
    );
    write_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8,
        0x3000,
    );
    write_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4,
        12,
    );
    write_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8,
        0x4000,
    );
    write_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4,
        12,
    );
    write_u32(&mut img, dir_base + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x2100);
    write_u32(&mut img, dir_base + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);

    let sec_base = opt_off + 240;
    let sections_spec = [
        (
            *b".text\0\0\0",
            0x200u32,
            0x1000u32,
            0x200u32,
            0x400u32,
            0x6000_0020u32,
        ),
        (*b".rdata\0\0", 0x200, 0x2000, 0x200, 0x600, 0x4000_0040),
        (*b".pdata\0\0", 0x00C, 0x3000, 0x200, 0x800, 0x4000_0040),
        (*b".reloc\0\0", 0x00C, 0x4000, 0x200, 0xA00, 0x4200_0040),
        (*b".data\0\0\0", 0x200, 0x5000, 0x200, 0xC00, 0xC000_0040),
    ];
    for (i, (name, vsize, va, rsize, ptr, chars)) in sections_spec.iter().enumerate() {
        let off = sec_base + i * 40;
        img[off..off + 8].copy_from_slice(name);
        write_u32(&mut img, off + 8, *vsize);
        write_u32(&mut img, off + 12, *va);
        write_u32(&mut img, off + 16, *rsize);
        write_u32(&mut img, off + 20, *ptr);
        write_u32(&mut img, off + 36, *chars);
    }

    img[0x400..0x600].fill(0xCC);
    let mut code = Vec::new();
    code.push(0x53);
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x20]);
    let disp_data_ptr: i32 = 0x5040 - 0x100C;
    code.extend_from_slice(&[0x48, 0x8B, 0x05]);
    code.extend_from_slice(&disp_data_ptr.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x01, 0xFC]); // clzero
    let disp_iat0: i32 = 0x2080 - 0x1015;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp_iat0.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x89, 0xC3]);
    code.push(0xB9);
    code.extend_from_slice(&0x2000u32.to_le_bytes());
    code.push(0xBA);
    code.extend_from_slice(&0x1000u32.to_le_bytes());
    code.extend_from_slice(&[0x41, 0xB8]);
    code.extend_from_slice(&0x42u32.to_le_bytes());
    let disp_iat1: i32 = 0x2088 - 0x102E;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp_iat1.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x01, 0xD8]);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]);
    img[0x400..0x400 + code.len()].copy_from_slice(&code);

    write_u32(&mut img, 0x600, 0x2040);
    write_u32(&mut img, 0x600 + 12, 0x2060);
    write_u32(&mut img, 0x600 + 16, 0x2080);
    write_u64(&mut img, 0x640, 0x20A0);
    write_u64(&mut img, 0x648, 0x20C0);
    write_u64(&mut img, 0x650, 0);
    img[0x660..0x671].copy_from_slice(b"xgameruntime.dll\0");
    write_u16(&mut img, 0x6A0, 1);
    img[0x6A2..0x6B7].copy_from_slice(b"XSystemGetDeviceType\0");
    write_u16(&mut img, 0x6C0, 2);
    img[0x6C2..0x6CC].copy_from_slice(b"XMemAlloc\0");

    write_u64(&mut img, 0x700, preferred_base + 0x2150);
    write_u64(&mut img, 0x708, preferred_base + 0x2160);
    write_u64(&mut img, 0x710, preferred_base + 0x5050);
    write_u64(&mut img, 0x718, preferred_base + 0x2170);
    write_u32(&mut img, 0x720, 32);
    write_u32(&mut img, 0x724, 0x0050_0000);
    img[0x750..0x760].copy_from_slice(b"AL_TLS_INIT\0\0\0\0\0");
    write_u64(&mut img, 0x770, preferred_base + 0x1000);
    write_u64(&mut img, 0x778, 0);

    write_u32(&mut img, 0x800, 0x1000);
    write_u32(&mut img, 0x804, 0x1037);
    write_u32(&mut img, 0x808, 0x21A0);

    write_u32(&mut img, 0xA00, 0x5000);
    write_u32(&mut img, 0xA04, 12);
    write_u16(&mut img, 0xA08, (10u16 << 12) | 0x040);
    write_u16(&mut img, 0xA0A, 0);

    img[0xC00..0xC40].fill(0xAA);
    write_u64(&mut img, 0xC40, preferred_base + 0x5000);

    img
}

fn execute_self_test_suite() -> Result<SelfTestSummary, String> {
    let cpu = detect_host_cpu_features();
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "al-run-self-test",
        "AnotherLayer",
        "self-test",
        cpu,
        false,
        RunKind::SyntheticUnitHarness,
    ));

    // 1. PE64 W^X + .reloc + .pdata CLZERO rewrite + HLE IAT dispatch
    let pe_bytes = build_self_test_pe64();
    #[allow(unused_mut)]
    let mut runtime = bind_and_prepare_pe64(&pe_bytes, RuntimeBindConfig::default(), recorder)
        .map_err(|e| format!("PE64 W^X bind failed: {e}"))?;
    if !runtime.mapped.is_wx_finalized() || runtime.mapped.as_mut_slice().is_ok() {
        return Err("PE64 W^X enforcement check failed".to_owned());
    }
    let text_prot = runtime
        .mapped
        .section_protections()
        .iter()
        .find(|s| s.name == ".text")
        .map(|s| s.protection);
    if text_prot != Some(PageProtection::ExecuteRead) {
        return Err(format!("expected .text ExecuteRead, got {text_prot:?}"));
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let pe64_entry_ret = runtime
        .execute_entry_point()
        .map_err(|e| format!("PE64 entry execution failed: {e}"))?;
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let pe64_entry_ret = {
        let dev_code = runtime
            .invoke_iat_symbol("XSystemGetDeviceType", 0, 0, 0, 0)
            .map_err(|e| format!("IAT dispatch failed: {e}"))?;
        let alloc_addr = runtime
            .invoke_iat_symbol("XMemAlloc", 0x2000, 0x1000, 0x42, 0)
            .map_err(|e| format!("IAT dispatch failed: {e}"))?;
        alloc_addr + dev_code
    };
    if pe64_entry_ret != 0x0000_0100_0000_0006 {
        return Err(format!(
            "unexpected PE64 self-test return 0x{pe64_entry_ret:016x}"
        ));
    }

    // 2. 8-thread GuestVmemManager stress test (4,400 cycles)
    let vmem_report = run_vmem_concurrent_stress(8, 550, Some(runtime.recorder()))
        .map_err(|e| format!("VMem 8-thread stress failed: {e}"))?;
    if vmem_report.overlapping_regions != 0
        || vmem_report.leaked_heap_allocations != 0
        || vmem_report.leaked_heap_bytes != 0
        || vmem_report.rwx_rejections != vmem_report.rwx_attempts
    {
        return Err("VMem 8-thread stress reported leaks, overlaps, or RWX bypass".to_owned());
    }

    // 3. Sandboxed VFS check + traversal block
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_root =
        env::temp_dir().join(format!("al_run_selftest_{}_{}", std::process::id(), nonce));
    fs::create_dir_all(&tmp_root).map_err(|e| format!("temp VFS mkdir failed: {e}"))?;
    let payload = b"LAYER__VFS_OK_0123456789";
    fs::write(tmp_root.join("probe.bin"), payload)
        .map_err(|e| format!("temp VFS write failed: {e}"))?;

    let vfs_res = (|| -> Result<bool, String> {
        let next_id = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1));
        let vfs = VfsRouter::new(next_id);
        vfs.mount_root("T:", &tmp_root)
            .map_err(|e| format!("{e}"))?;
        let h = vfs
            .create_file("T:\\probe.bin", false, runtime.recorder())
            .map_err(|e| format!("{e}"))?;
        let _ = vfs
            .set_file_pointer_ex(h, 7, SeekOrigin::Begin, runtime.recorder())
            .map_err(|e| format!("{e}"))?;
        let tail = vfs
            .read_file(h, 6, runtime.recorder())
            .map_err(|e| format!("{e}"))?;
        if tail != b"VFS_OK" {
            return Err("VFS read/seek mismatch".to_owned());
        }
        if !vfs.close_handle(h, runtime.recorder()) {
            return Err("VFS close_handle returned false".to_owned());
        }
        let blocked = vfs
            .create_file("T:\\..\\escape.bin", false, runtime.recorder())
            .is_err();
        Ok(blocked)
    })();
    let _ = fs::remove_dir_all(&tmp_root);
    let vfs_traversal_blocked = vfs_res?;
    if !vfs_traversal_blocked {
        return Err("VFS failed to block path traversal".to_owned());
    }

    // 4. CrashDiagnosticBundle sanity & path sanitization check
    let snap = runtime.recorder().snapshot(32);
    let fault = FaultContext::new(
        0xC000_0005,
        "STATUS_ACCESS_VIOLATION",
        0x0000_0200_0000_1000,
        0x1000,
        0x0000_0001_4000_1000,
        r"C:\Users\PrivateUser\Desktop\local_build\synthetic_guest.exe",
        1,
        r"Self-test synthetic fault check for D:\SecretWorkspace\guest.pdb",
    );
    let bundle = CrashDiagnosticBundle::builder(&snap, fault)
        .with_build_label("al-run-self-test")
        .build();
    let json = bundle.to_json();
    if json.contains("PrivateUser") || json.contains("SecretWorkspace") || snap.rows_lost != 0 {
        return Err("CrashDiagnosticBundle sanitization or rows_lost check failed".to_owned());
    }

    Ok(SelfTestSummary {
        pe64_wx_verified: true,
        pe64_entry_ret,
        vmem_threads: vmem_report.threads,
        vmem_cycles: vmem_report.total_cycles,
        vmem_rwx_rejections: vmem_report.rwx_rejections,
        vmem_overlaps: vmem_report.overlapping_regions,
        vfs_traversal_blocked,
        crash_bundle_bytes: json.len(),
        rows_lost: snap.rows_lost,
    })
}

fn run_self_test() -> ExitCode {
    match execute_self_test_suite() {
        Ok(s) => {
            println!("AnotherLayer Self-Test: PASS");
            println!(
                "  [1/4] PE64 W^X + .reloc + CLZERO + IAT: OK (ret=0x{:016x}, wx_finalized={})",
                s.pe64_entry_ret, s.pe64_wx_verified
            );
            println!(
                "  [2/4] VMem & Heap {}-thread stress: OK ({} cycles, {} overlaps, {}/{} RWX blocked, 0 leaks)",
                s.vmem_threads,
                s.vmem_cycles,
                s.vmem_overlaps,
                s.vmem_rwx_rejections,
                s.vmem_rwx_rejections
            );
            println!(
                "  [3/4] Sandboxed VFS mount/read/seek + traversal block: OK (blocked={})",
                s.vfs_traversal_blocked
            );
            println!(
                "  [4/4] Sanitized CrashDiagnosticBundle: OK ({} B, 0 private paths, rows_lost={})",
                s.crash_bundle_bytes, s.rows_lost
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("AnotherLayer Self-Test FAILED: {err}");
            ExitCode::FAILURE
        }
    }
}

fn format_section_rwx(characteristics: u32) -> String {
    let r = if (characteristics & 0x4000_0000) != 0 {
        'R'
    } else {
        '-'
    };
    let w = if (characteristics & 0x8000_0000) != 0 {
        'W'
    } else {
        '-'
    };
    let x = if (characteristics & 0x2000_0000) != 0 {
        'X'
    } else {
        '-'
    };
    format!("{r}{w}{x}")
}

fn run_inspect(path: &Path) -> ExitCode {
    let safe_name = sanitize_label(&path.to_string_lossy());
    if path.is_dir() {
        eprintln!("al-run --inspect: `{safe_name}` is a directory, expected a PE64 file");
        return ExitCode::FAILURE;
    }
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(err) => {
            eprintln!(
                "al-run --inspect: failed to read `{safe_name}`: {}",
                redact_and_sanitize_diagnostic(&err.to_string())
            );
            return ExitCode::FAILURE;
        }
    };
    if let Some(arch_msg) = pe_arch_diagnostic(&bytes) {
        eprintln!("al-run --inspect: PE64 parse error for `{safe_name}`: {arch_msg}");
        return ExitCode::FAILURE;
    }
    let pe = match Pe64Image::parse(&bytes) {
        Ok(pe) => pe,
        Err(err) => {
            eprintln!(
                "al-run --inspect: PE64 parse error for `{safe_name}`: {}",
                redact_and_sanitize_diagnostic(&err.to_string())
            );
            return ExitCode::FAILURE;
        }
    };

    let mut recorder = FlightRecorder::new(ProvenanceMetadata::new(
        format!("al-run-inspect-{safe_name}"),
        "AnotherLayer",
        "inspect-readonly",
        detect_host_cpu_features(),
        false,
        RunKind::LocalBinaryRecon,
    ));
    recorder.record_pe_sections_mapped(
        pe.sections.len() as u64,
        u64::from(pe.optional.size_of_image),
    );

    let relocs = match parse_base_relocations(&bytes, &pe) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("al-run --inspect: .reloc parse error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let tls_plan = match parse_static_tls(&bytes, &pe, Some(&recorder)) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("al-run --inspect: .tls parse error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let pdata_scan = match scan_pdata_amd_isa(&bytes, &pe, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("al-run --inspect: .pdata scan error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut dummy_buf = Vec::new();
    let rewrite_plan =
        match rewrite_amd_isa_in_mapped_image(&mut dummy_buf, &pdata_scan, None, Some(&recorder)) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("al-run --inspect: ISA rewrite planner error: {err}");
                return ExitCode::FAILURE;
            }
        };
    let hle_audit = audit_imports(&pe, &mut recorder);
    let snap = recorder.snapshot(64);

    println!("AnotherLayer Read-Only PE64 Inspection: {safe_name}");
    println!(
        "  Headers: ImageBase=0x{:016x} EntryPoint=0x{:08x} SizeOfImage=0x{:x} Sections={}",
        pe.optional.image_base,
        pe.optional.address_of_entry_point,
        pe.optional.size_of_image,
        pe.sections.len()
    );
    println!("  Sections:");
    for sec in &pe.sections {
        println!(
            "    {:<8} VA=0x{:08x} VSize=0x{:08x} RawPtr=0x{:08x} RawSize=0x{:08x} Prot={}",
            sec.name,
            sec.virtual_address,
            sec.virtual_size,
            sec.pointer_to_raw_data,
            sec.size_of_raw_data,
            format_section_rwx(sec.characteristics)
        );
    }
    println!(
        "  Imports: {} DLLs, {} symbols (native_forward={} hle_implemented={} hle_stubbed={} unsupported={} covered={:.1}%)",
        hle_audit.dll_count,
        hle_audit.total_imports,
        hle_audit.native_forward,
        hle_audit.hle_implemented,
        hle_audit.hle_stubbed,
        hle_audit.unsupported,
        hle_audit.covered_ratio() * 100.0
    );
    println!(
        "  Relocs: {} blocks, {} total entries",
        relocs.blocks.len(),
        relocs.total_entries
    );
    println!(
        "  Static TLS: {}",
        match &tls_plan {
            Some(t) => format!(
                "{} B template + {} B zero-fill ({} callbacks)",
                t.template_data.len(),
                t.zero_fill_bytes,
                t.callback_rvas.len()
            ),
            None => "none".to_owned(),
        }
    );
    println!(
        "  .pdata AMD-Only ISA: {} functions, {} decoded insns, {} sites (clzero={} extrq={} insertq={} monitorx={} mwaitx={}), rewrite_plan_sites={} rows_lost={}",
        pdata_scan.runtime_functions.len(),
        pdata_scan.instructions_decoded,
        pdata_scan.detected_sites.len(),
        snap.loader.clzero_detected,
        snap.loader.extrq_detected,
        snap.loader.insertq_detected,
        snap.loader.monitorx_detected,
        snap.loader.mwaitx_detected,
        rewrite_plan.sites.len(),
        snap.rows_lost
    );

    ExitCode::SUCCESS
}

struct DemoWindowOutcome {
    report: al_rhi::SwapchainDemoReport,
    summary_text: String,
    rows_lost: u64,
    saved_capture_abs: Option<String>,
    saved_capture_rel: Option<String>,
}

fn execute_demo_window(
    demo_frames: Option<u64>,
    width: u32,
    height: u32,
    present_mode: PresentMode,
    fps: Option<u32>,
    capture_path: Option<PathBuf>,
) -> Result<DemoWindowOutcome, String> {
    let cpu = detect_host_cpu_features();
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "al-run-demo-window",
        "AnotherLayer",
        "demo-window",
        cpu,
        false,
        RunKind::LiveHardware,
    ));

    let vk_dev = VulkanDevice::new_best_hardware_wsi(Some(&recorder))
        .map_err(|err| format!("AnotherLayer demo-window failed to initialize Vulkan: {err}"))?;

    let cfg = SwapchainDemoConfig {
        title: "AnotherLayer — Live Vulkan Swapchain Demo (Esc to close)".to_owned(),
        width,
        height,
        demo_frames,
        preferred_present_mode: present_mode,
        target_fps: fps,
        pacer_warmup_frames: 0,
        simulated_resize_sequence: Vec::new(),
        capture_png_path: capture_path.clone(),
        force_headless: false,
    };

    let rep = run_swapchain_demo(&vk_dev, &cfg, Some(&recorder))
        .map_err(|err| format!("AnotherLayer demo-window failed: {err}"))?;
    let snap = recorder.snapshot(16);
    let mut summary = String::with_capacity(512);
    let _ = writeln!(summary, "AnotherLayer Live Vulkan Swapchain Demo");
    let _ = writeln!(
        summary,
        "  GPU: `{}` (Vulkan {})",
        rep.device_name, rep.api_version
    );
    let _ = writeln!(
        summary,
        "  WSI: {} (headless_fallback={}) | Format={} | PresentMode={} | SwapchainImages={} | InFlight={}",
        rep.wsi_platform.as_str(),
        rep.is_headless_fallback,
        rep.swapchain_format,
        rep.present_mode_selected.as_str(),
        rep.swapchain_image_count,
        rep.frames_in_flight
    );
    let _ = writeln!(
        summary,
        "  Result: {} frames presented | final={}x{} | resizes={} | recreates={} | ood/subopt={} | GPU mean={:.1} us (p50={:.1} us, p99={:.1} us) | rows_lost={} | clean_shutdown={}",
        rep.frames_presented,
        rep.final_extent.0,
        rep.final_extent.1,
        rep.resize_events_observed,
        rep.swapchain_recreate_count,
        rep.out_of_date_or_suboptimal_count,
        rep.gpu_frame_mean_us,
        rep.gpu_frame_p50_us,
        rep.gpu_frame_p99_us,
        snap.rows_lost,
        rep.clean_shutdown
    );
    if let Some(st) = rep.pacer_stats {
        let _ = writeln!(
            summary,
            "  FramePacer ({} FPS target): AVG={:.2} FPS | 1% Low={:.2} | 0.1% Low={:.2} | Jitter={:.3}%",
            st.target_fps, st.avg_fps, st.p1_low_fps, st.p01_low_fps, st.jitter_pct
        );
    }
    let (saved_capture_abs, saved_capture_rel) = if let (Some(path), Some(sha)) =
        (capture_path.as_ref(), rep.captured_png_sha256.as_ref())
    {
        let abs = resolve_abs_path(path);
        let rel = format_report_relative_path(path);
        let _ = writeln!(
            summary,
            "  Capture: {} (sha256={}, non_black_px={})",
            rel, sha, rep.captured_non_black_pixels
        );
        (Some(abs), Some(rel))
    } else {
        (None, None)
    };

    Ok(DemoWindowOutcome {
        report: rep,
        summary_text: summary,
        rows_lost: snap.rows_lost,
        saved_capture_abs,
        saved_capture_rel,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_demo_window(
    demo_frames: Option<u64>,
    width: u32,
    height: u32,
    present_mode: PresentMode,
    fps: Option<u32>,
    capture_path: Option<PathBuf>,
    out_path: Option<PathBuf>,
    no_save: bool,
    plugins: Option<&PluginRegistry>,
) -> ExitCode {
    let (summary_path, resolved_capture_path) =
        resolve_demo_window_paths(out_path.as_deref(), capture_path.as_deref(), no_save);
    match execute_demo_window(
        demo_frames,
        width,
        height,
        present_mode,
        fps,
        resolved_capture_path,
    ) {
        Ok(outcome) => {
            dispatch_completed_frames(
                plugins,
                outcome.report.frames_presented,
                outcome.report.gpu_frame_mean_us.max(0.0) as u64,
            );
            print!("{}", outcome.summary_text);
            if let Some(p) = summary_path {
                match write_report_file(&p, &outcome.summary_text) {
                    Ok(abs) => println!("Saved summary to: {abs}"),
                    Err(err) => {
                        eprintln!("al-run --demo-window: {err}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            if let Some(cap_abs) = outcome.saved_capture_abs {
                println!("Saved screenshot to: {cap_abs}");
            }
            if outcome.rows_lost == 0 && outcome.report.clean_shutdown {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

fn extract_json_field_raw<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":");
    let idx = json.find(&needle)?;
    let rest = json[idx + needle.len()..].trim_start();
    if let Some(after_quote) = rest.strip_prefix('"') {
        let end = after_quote.find('"')?;
        Some(&after_quote[..end])
    } else {
        let end = rest.find([',', '\n', '}', ']']).unwrap_or(rest.len());
        Some(rest[..end].trim())
    }
}

fn format_hardware_report_markdown(
    compat: &CompatReportOutput,
    demo: &DemoWindowOutcome,
    capture_rel: Option<&str>,
    soak_section: Option<&str>,
) -> String {
    let mut md = String::with_capacity(4096);
    let _ = writeln!(md, "# AnotherLayer Hardware Verification Report\n");
    let _ = writeln!(
        md,
        "## 1. Compatibility & System Readiness (`--compat-report`)\n"
    );
    let _ = writeln!(md, "```text");
    md.push_str(&compat.plain_english);
    let _ = writeln!(md, "```\n");

    let rep = &demo.report;
    let _ = writeln!(
        md,
        "## 2. Live Swapchain Window (`--demo-window --demo-frames {}`)\n",
        rep.frames_presented
    );
    let _ = writeln!(md, "| Metric | Value |");
    let _ = writeln!(md, "| :--- | :--- |");
    let _ = writeln!(
        md,
        "| GPU | `{}` (Vulkan {}) |",
        rep.device_name, rep.api_version
    );
    let _ = writeln!(
        md,
        "| WSI Platform | `{}` (headless_fallback={}) |",
        rep.wsi_platform.as_str(),
        rep.is_headless_fallback
    );
    let _ = writeln!(
        md,
        "| PresentMode / Images | `{}` / {} images ({} in-flight) |",
        rep.present_mode_selected.as_str(),
        rep.swapchain_image_count,
        rep.frames_in_flight
    );
    let _ = writeln!(
        md,
        "| Resolution / Frames | {}x{} / {} presented (recreates={}, ood/subopt={}) |",
        rep.final_extent.0,
        rep.final_extent.1,
        rep.frames_presented,
        rep.swapchain_recreate_count,
        rep.out_of_date_or_suboptimal_count
    );
    let _ = writeln!(
        md,
        "| GPU Frame Time | mean={:.1} us, p50={:.1} us, p99={:.1} us |",
        rep.gpu_frame_mean_us, rep.gpu_frame_p50_us, rep.gpu_frame_p99_us
    );
    if let Some(st) = rep.pacer_stats {
        let _ = writeln!(
            md,
            "| FramePacer ({} FPS) | AVG={:.2} FPS, 1% Low={:.2}, 0.1% Low={:.2}, Jitter={:.3}% |",
            st.target_fps, st.avg_fps, st.p1_low_fps, st.p01_low_fps, st.jitter_pct
        );
    }
    if let Some(sha) = &rep.captured_png_sha256 {
        let _ = writeln!(
            md,
            "| Screenshot | `{}` (`{}`, non_black_px={}) |",
            capture_rel.unwrap_or("reports/demo-capture.png"),
            sha,
            rep.captured_non_black_pixels
        );
    }
    let _ = writeln!(
        md,
        "| Integrity | rows_lost={}, clean_shutdown={} |\n",
        demo.rows_lost, rep.clean_shutdown
    );

    if let Some(soak_md) = soak_section {
        md.push_str(soak_md);
        md.push('\n');
    }

    let _ = writeln!(md, "<details>");
    let _ = writeln!(md, "<summary>Raw --compat-report JSON</summary>\n");
    let _ = writeln!(md, "```json");
    md.push_str(&compat.json);
    let _ = writeln!(md, "```");
    let _ = writeln!(md, "</details>");
    md
}

fn format_soak_markdown_section(soak_json: &str, soak_rel: Option<&str>) -> String {
    let mut md = String::with_capacity(1024);
    let _ = writeln!(md, "## 3. 30-Minute Endurance Soak (`--m5-30min-soak`)\n");
    let _ = writeln!(md, "| Metric | Value |");
    let _ = writeln!(md, "| :--- | :--- |");
    if let (Some(done), Some(target)) = (
        extract_json_field_raw(soak_json, "recovery_cycles_completed"),
        extract_json_field_raw(soak_json, "recovery_cycles_target"),
    ) {
        let _ = writeln!(md, "| Recovery Cycles | {done} / {target} |");
    }
    if let Some(dur) = extract_json_field_raw(soak_json, "duration_secs") {
        let _ = writeln!(md, "| Duration | {dur} s |");
    }
    if let (Some(budget), Some(peak), Some(headroom)) = (
        extract_json_field_raw(soak_json, "live_budget_mib"),
        extract_json_field_raw(soak_json, "peak_vram_mib"),
        extract_json_field_raw(soak_json, "min_headroom_mib"),
    ) {
        let _ = writeln!(
            md,
            "| VRAM (Budget / Peak / Min Headroom) | {budget} MiB / {peak} MiB / {headroom} MiB |"
        );
    }
    if let (Some(slope), Some(verdict)) = (
        extract_json_field_raw(soak_json, "watchdog_steady_state_ols_slope_mib_per_min"),
        extract_json_field_raw(soak_json, "watchdog_verdict"),
    ) {
        let _ = writeln!(
            md,
            "| Leak Watchdog | `{verdict}` ({slope} MiB/min steady OLS) |"
        );
    }
    if let (Some(hits), Some(saved_bytes)) = (
        extract_json_field_raw(soak_json, "small_tex_pool_hits"),
        extract_json_field_raw(soak_json, "small_tex_saved_alignment_bytes"),
    ) {
        let saved_mib = saved_bytes
            .parse::<f64>()
            .map_or(0.0, |b| b / (1024.0 * 1024.0));
        let _ = writeln!(
            md,
            "| 4 KiB Small-Tex Pool | {hits} hits ({saved_mib:.2} MiB saved) |"
        );
    }
    if let (Some(oom), Some(lost)) = (
        extract_json_field_raw(soak_json, "oom_errors"),
        extract_json_field_raw(soak_json, "rows_lost"),
    ) {
        let _ = writeln!(
            md,
            "| Errors / Telemetry | oom_errors={oom}, rows_lost={lost} |"
        );
    }
    if let Some(path) = soak_rel {
        let _ = writeln!(md, "| Trace File | `{path}` |");
    }
    md
}

fn build_gpu_probe_soak_command(soak_out: &Path) -> Command {
    let sibling_name = if cfg!(windows) {
        "al-gpu-probe.exe"
    } else {
        "al-gpu-probe"
    };
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            let sibling = parent.join(sibling_name);
            if sibling.is_file() {
                let mut cmd = Command::new(sibling);
                cmd.arg("--m5-30min-soak").arg("--out").arg(soak_out);
                return cmd;
            }
        }
    }
    let cargo_bin = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let mut cmd = Command::new(cargo_bin);
    cmd.args([
        "run",
        "--release",
        "-p",
        "al-rhi",
        "--bin",
        "al-gpu-probe",
        "--",
        "--m5-30min-soak",
        "--out",
    ])
    .arg(soak_out);
    cmd
}

fn format_quick_test_step2_completion_line(
    steps: u8,
    frames_presented: u64,
    gpu_mean_us: f64,
    report_rel: Option<&str>,
    ok: bool,
) -> String {
    let status = if ok { "PASS" } else { "FAIL" };
    match report_rel {
        Some(rel) => format!(
            "[2/{steps}] {status}: {frames_presented} frames presented (GPU mean {gpu_mean_us:.1} us) - report written to {rel}"
        ),
        None => format!(
            "[2/{steps}] {status}: {frames_presented} frames presented (GPU mean {gpu_mean_us:.1} us)"
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_quick_or_full_test(
    full_test: bool,
    demo_frames: u64,
    width: u32,
    height: u32,
    present_mode: PresentMode,
    fps: Option<u32>,
    capture_path: Option<PathBuf>,
    out_path: Option<PathBuf>,
    no_save: bool,
    plugins: Option<&PluginRegistry>,
) -> ExitCode {
    let label = if full_test {
        "--full-test"
    } else {
        "--quick-test"
    };
    let steps = if full_test { 3u8 } else { 2u8 };
    println!("[1/{steps}] Running compatibility readiness check (--compat-report)...");
    let compat = build_compat_report();
    print!("{}", compat.plain_english);
    let _ = io::stdout().flush();

    println!(
        "[2/{steps}] Running {demo_frames}-frame live Vulkan swapchain check (--demo-window)..."
    );
    let _ = io::stdout().flush();
    let (report_path, resolved_capture_path) =
        resolve_quick_test_paths(out_path.as_deref(), capture_path.as_deref(), no_save);
    let demo = match execute_demo_window(
        Some(demo_frames),
        width,
        height,
        present_mode,
        fps,
        resolved_capture_path,
    ) {
        Ok(outcome) => outcome,
        Err(err) => {
            eprintln!("al-run {label}: {err}");
            return ExitCode::FAILURE;
        }
    };
    dispatch_completed_frames(
        plugins,
        demo.report.frames_presented,
        demo.report.gpu_frame_mean_us.max(0.0) as u64,
    );
    print!("{}", demo.summary_text);
    let _ = io::stdout().flush();

    let mut soak_section: Option<String> = None;
    let mut soak_saved_abs: Option<String> = None;
    let soak_saved_rel: Option<String>;
    let mut soak_ok = true;
    if full_test {
        println!("[3/3] Running 30-minute endurance soak (al-gpu-probe --m5-30min-soak)...");
        let _ = io::stdout().flush();
        let temp_soak =
            env::temp_dir().join(format!("al_full_test_soak_{}.json", std::process::id()));
        let soak_target = if no_save {
            temp_soak.clone()
        } else {
            PathBuf::from("reports/gpu-soak.json")
        };
        let status = build_gpu_probe_soak_command(&soak_target).status();
        match status {
            Ok(st) if st.success() => {
                if !no_save {
                    soak_saved_abs = Some(resolve_abs_path(&soak_target));
                }
                soak_saved_rel = (!no_save).then(|| format_report_relative_path(&soak_target));
                if let Ok(json_text) = fs::read_to_string(&soak_target) {
                    soak_section = Some(format_soak_markdown_section(
                        &json_text,
                        soak_saved_rel.as_deref(),
                    ));
                }
            }
            Ok(st) => {
                soak_ok = false;
                eprintln!("al-run --full-test: al-gpu-probe exited with status {st}");
                if let Ok(json_text) = fs::read_to_string(&soak_target) {
                    if !no_save {
                        soak_saved_abs = Some(resolve_abs_path(&soak_target));
                    }
                    soak_saved_rel = (!no_save).then(|| format_report_relative_path(&soak_target));
                    soak_section = Some(format_soak_markdown_section(
                        &json_text,
                        soak_saved_rel.as_deref(),
                    ));
                }
            }
            Err(err) => {
                soak_ok = false;
                eprintln!("al-run --full-test: failed launching al-gpu-probe: {err}");
            }
        }
        if no_save {
            let _ = fs::remove_file(&temp_soak);
        }
    }

    let md = format_hardware_report_markdown(
        &compat,
        &demo,
        demo.saved_capture_rel.as_deref(),
        soak_section.as_deref(),
    );

    let mut report_saved_abs: Option<String> = None;
    let mut report_saved_rel: Option<String> = None;
    if let Some(p) = report_path {
        match write_report_file(&p, &md) {
            Ok(abs) => {
                report_saved_abs = Some(abs);
                report_saved_rel = Some(format_report_relative_path(&p));
            }
            Err(err) => {
                eprintln!("al-run {label}: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let step2_ok = demo.rows_lost == 0 && demo.report.clean_shutdown;
    println!(
        "{}",
        format_quick_test_step2_completion_line(
            steps,
            demo.report.frames_presented,
            demo.report.gpu_frame_mean_us,
            report_saved_rel.as_deref(),
            step2_ok,
        )
    );

    if !no_save {
        println!();
        println!(
            "{} Complete! Upload these files when sharing hardware test results:",
            if full_test { "Full-Test" } else { "Quick-Test" }
        );
        if let Some(abs) = &report_saved_abs {
            println!("  Saved report to:     {abs}");
        }
        if let Some(abs) = &demo.saved_capture_abs {
            println!("  Saved screenshot to: {abs}");
        }
        if let Some(abs) = &soak_saved_abs {
            println!("  Saved soak trace to: {abs}");
        }
    }
    println!("Done!");
    let _ = io::stdout().flush();

    if compat.rows_lost == 0 && step2_ok && soak_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_self_test_pe64(live_gpu: bool, out_path: Option<&Path>) -> ExitCode {
    match run_pe64_boot_pipeline(live_gpu) {
        Ok(out) => {
            let r = &out.report;
            println!(
                "[self-test-pe64] PASS | sections={} | ASLR 0x{:016x} -> 0x{:016x} (delta={}, relocs={})",
                r.section_count, r.preferred_base, r.actual_base, r.reloc_delta, r.relocs_applied
            );
            println!(
                "  TLS callbacks executed={} cookie_ok={} | .pdata unwind_found={} | delay-load .didat patched=0x{:x} ({})",
                r.tls_callbacks_executed,
                r.tls_cookie_verified,
                r.pdata_entry_found,
                r.delay_load_resolved_addr,
                r.delay_load_verified
            );
            println!(
                "  NativeWin64={} exit_code={} | pid={} sys_page={} cpus={} rng_ok={} d3d12_dev={} xa2={} gi={} | unresolved_imports={} wx_violations={} mem_leaks={}",
                r.native_executed,
                r.guest_exit_code,
                r.guest_pid,
                r.guest_system_page_size,
                r.guest_system_cpus,
                r.guest_rng_entropy_nonzero,
                r.guest_d3d12_device_handle,
                r.guest_xaudio2_handle,
                r.guest_gameinput_handle,
                r.unsupported_imports,
                r.wx_violations,
                r.xmem_leaked_bytes
            );
            println!(
                "  LiveGPU={} ({} Vk {}) {}x{} SSIM={:.6} depth_inv={} gpu_us={} | SpatialAudio {} frames rms={:.4} peak={:.4} underruns={} | Input slots={} | rows_lost={} wall={} us",
                r.live_gpu_executed,
                r.gpu_device_name,
                r.vk_api_version,
                r.gpu_width,
                r.gpu_height,
                r.gpu_ssim,
                r.gpu_depth_inversions,
                r.gpu_time_us,
                r.audio_frames_mixed,
                r.audio_rms,
                r.audio_peak_abs,
                r.audio_underruns,
                r.xinput_slots_polled,
                r.rows_lost,
                r.wall_time_us
            );
            if let Some(path) = out_path {
                if let Some(parent) = path.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = fs::create_dir_all(parent);
                    }
                }
                if let Err(err) = fs::write(path, out.to_trace_json()) {
                    eprintln!(
                        "AnotherLayer self-test-pe64 failed writing `{}`: {err}",
                        path.display()
                    );
                    return ExitCode::FAILURE;
                }
                println!("  Trace written: {}", path.display());
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("[self-test-pe64] FAIL: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_self_test_d3d12_com(
    live_gpu: bool,
    out_path: Option<&Path>,
    png_path: Option<&Path>,
) -> ExitCode {
    match run_d3d12_com_pipeline(live_gpu, png_path) {
        Ok(out) => {
            let r = &out.report;
            println!(
                "[self-test-d3d12-com] PASS | exit_code={} | abi={} | relocs={} (delta={}) | imports={} | wx_violations={}",
                r.exit_code,
                r.guest_abi,
                r.relocs_applied,
                r.reloc_delta,
                r.total_bound_imports,
                r.wx_violations
            );
            println!(
                "  COM objects: created={} released={} leaked={} | adapter=\"{}\" vram_budget={} GiB",
                r.total_com_created,
                r.total_com_released,
                r.live_com_objects,
                r.adapter_name,
                r.queried_vram_budget_bytes / (1024 * 1024 * 1024)
            );
            println!(
                "  LiveGPU={} ({} Vk {} {}) {}x{} | draws={} barriers={} cmd_lists={} resizes={} presents={} fence_signals={} | SSIM={:.6} val_errs={} time={:.3}ms | rows_lost={}",
                r.live_gpu_backed,
                r.gpu_device_name,
                r.vk_api_version,
                r.shader_wave_mode,
                r.width,
                r.height,
                r.draws_executed,
                r.barriers_translated,
                r.command_lists_executed,
                r.resize_count,
                r.present_count,
                r.fence_signals,
                r.gpu_ssim,
                r.validation_errors,
                r.render_time_ms,
                r.rows_lost
            );
            if let Some(p) = r.png_saved_path.as_deref() {
                println!("  Rendered PNG written: {p}");
            }
            if let Some(path) = out_path {
                if let Some(parent) = path.parent() {
                    if !parent.as_os_str().is_empty() {
                        if let Err(err) = fs::create_dir_all(parent) {
                            eprintln!(
                                "[self-test-d3d12-com] failed to create parent directory: {err}"
                            );
                            return ExitCode::FAILURE;
                        }
                    }
                }
                if let Err(err) = fs::write(path, out.to_trace_json()) {
                    eprintln!("[self-test-d3d12-com] failed to write trace file: {err}");
                    return ExitCode::FAILURE;
                }
                println!("  Trace JSON written: {}", path.display());
            }
            if r.exit_code == 0
                && r.live_com_objects == 0
                && r.validation_errors == 0
                && r.rows_lost == 0
                && r.gpu_ssim >= 0.995
            {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            eprintln!("[self-test-d3d12-com] FAIL: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_self_test_full_com(
    live_gpu: bool,
    out_path: Option<&Path>,
    png_path: Option<&Path>,
) -> ExitCode {
    match run_full_com_pipeline(live_gpu) {
        Ok(out) => {
            let r = &out.report;
            println!(
                "[self-test-full-com] PASS | exit_code={} | abi={} | relocs={} (delta={}) | wx_violations={}",
                r.exit_code, r.guest_abi, r.relocs_applied, r.reloc_delta, r.wx_violations
            );
            println!(
                "  D3D12+DXBC: {} ({}x{}) | DXBC lowered={} (ALSC v2 miss={} hit={}) | draws={} SSIM={:.6} val_err={} gpu_us={} | D3D12 live_com={}",
                r.gpu_device_name,
                r.width,
                r.height,
                r.dxbc_shaders_lowered,
                r.dxbc_cache_misses,
                r.dxbc_cache_hits,
                r.draws_executed,
                r.ssim,
                r.validation_errors,
                r.gpu_time_us,
                r.d3d12_live_com_objects
            );
            println!(
                "  XAudio2+GameInput: {} Hz samples_played={} underruns={} rms=({:.4},{:.4}) | GI ord#1={} kind=0x{:x} buttons=0x{:x} RT={:.2} | AudioInput live_com={} | rows_lost={} wall={} us",
                r.audio_sample_rate_hz,
                r.audio_samples_played,
                r.audio_underruns,
                r.audio_rms_left,
                r.audio_rms_right,
                r.gameinput_ordinal_1_resolved,
                r.gameinput_kind,
                r.gameinput_buttons,
                r.gameinput_right_trigger,
                r.audio_input_live_com_objects,
                r.rows_lost,
                r.wall_time_us
            );
            if let Some(path) = png_path {
                if let Err(err) = out.write_png(path) {
                    eprintln!("[self-test-full-com] failed to write PNG: {err}");
                    return ExitCode::FAILURE;
                }
                println!("  PNG render written: {}", path.display());
            }
            if let Some(path) = out_path {
                if let Some(parent) = path.parent() {
                    if let Err(err) = std::fs::create_dir_all(parent) {
                        eprintln!("[self-test-full-com] failed to create parent directory: {err}");
                        return ExitCode::FAILURE;
                    }
                }
                if let Err(err) = std::fs::write(path, out.to_trace_json()) {
                    eprintln!("[self-test-full-com] failed to write trace file: {err}");
                    return ExitCode::FAILURE;
                }
                println!("  Trace JSON written: {}", path.display());
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("[self-test-full-com] FAIL: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_self_test_dxgi_window(
    live_gpu: bool,
    out_path: Option<&Path>,
    png_path: Option<&Path>,
) -> ExitCode {
    match run_dxgi_window_self_test(live_gpu) {
        Ok(out) => {
            let r = &out.report;
            println!(
                "[self-test-dxgi-window] PASS | {} (Vk {}) | wsi={} headless={} | {}x{} ({}, {})",
                r.gpu_device_name,
                r.vulkan_api_version,
                r.wsi_platform,
                r.is_headless_fallback,
                r.width,
                r.height,
                r.swapchain_format,
                r.present_mode,
            );
            println!(
                "  Frames: presented={} com_presents={} | resizes={} zero_min_survivals={} recreates={} | blits={} gfx_fallback={}",
                r.frames_presented,
                r.total_com_presents,
                r.resize_events,
                r.zero_extent_resize_survivals,
                r.swapchain_recreate_count,
                r.blit_count,
                r.graphics_fallback_count,
            );
            println!(
                "  SM6 DXIL: lowered={} alsc_miss={} alsc_hit={} | placed_bound={} fallback={} | cross_queue_signals={} completed={} | val_err={} runtime_err={} live_com={} | fg_px={} non_black={} wall={} us",
                r.dxil_shaders_lowered,
                r.dxil_cache_misses,
                r.dxil_cache_hits,
                r.placed_heap_bound_count,
                r.placed_heap_fallback_count,
                r.cross_queue_fence_signals,
                r.cross_queue_fence_completed,
                r.validation_errors,
                r.runtime_errors,
                r.live_com_objects,
                r.capture_foreground_pixels,
                r.capture_non_black_pixels,
                r.wall_time_us,
            );
            if let Some(path) = png_path {
                if let Err(err) = out.write_png(path) {
                    eprintln!("[self-test-dxgi-window] failed to write PNG: {err}");
                    return ExitCode::FAILURE;
                }
                println!("  PNG render written: {}", path.display());
            }
            if let Some(path) = out_path {
                if let Some(parent) = path.parent() {
                    if !parent.as_os_str().is_empty() {
                        if let Err(err) = fs::create_dir_all(parent) {
                            eprintln!(
                                "[self-test-dxgi-window] failed to create parent directory: {err}"
                            );
                            return ExitCode::FAILURE;
                        }
                    }
                }
                if let Err(err) = fs::write(path, out.to_trace_json()) {
                    eprintln!("[self-test-dxgi-window] failed to write trace file: {err}");
                    return ExitCode::FAILURE;
                }
                println!("  Trace JSON written: {}", path.display());
            }
            let live_ok = if r.live_gpu {
                r.frames_presented >= 64
                    && r.zero_extent_resize_survivals >= 1
                    && r.swapchain_recreate_count >= 2
                    && r.placed_heap_bound_count > 0
                    && r.placed_heap_fallback_count == 0
                    && r.capture_foreground_pixels >= 10_000
                    && r.capture_non_black_pixels > 0
            } else {
                true
            };
            if live_ok
                && r.dxil_shaders_lowered >= 4
                && r.dxil_cache_hits >= 2
                && r.cross_queue_fence_signals >= 69
                && r.validation_errors == 0
                && r.runtime_errors == 0
                && r.live_com_objects == 0
            {
                ExitCode::SUCCESS
            } else {
                eprintln!("[self-test-dxgi-window] post-condition assertion failed");
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            eprintln!("[self-test-dxgi-window] FAIL: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Splits a `--guest-args` string into argument tokens, supporting shell-style
/// single/double quotes and Windows/shell backslash escapes before quotes.
fn split_guest_args(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_double = false;
    let mut in_single = false;
    let mut has_token = false;
    let mut chars = raw.chars().peekable();

    while let Some(c) = chars.next() {
        if in_single {
            if c == '\'' {
                in_single = false;
            } else {
                cur.push(c);
            }
            has_token = true;
            continue;
        }

        match c {
            '\\' => {
                let mut slashes = 1usize;
                while chars.peek() == Some(&'\\') {
                    let _ = chars.next();
                    slashes += 1;
                }
                match chars.peek().copied() {
                    Some('"') => {
                        for _ in 0..(slashes / 2) {
                            cur.push('\\');
                        }
                        if slashes % 2 == 1 {
                            cur.push('"');
                        } else {
                            in_double = !in_double;
                        }
                        let _ = chars.next();
                        has_token = true;
                    }
                    Some('\'') if !in_double => {
                        for _ in 0..(slashes / 2) {
                            cur.push('\\');
                        }
                        if slashes % 2 == 1 {
                            cur.push('\'');
                        } else {
                            in_single = true;
                        }
                        let _ = chars.next();
                        has_token = true;
                    }
                    _ => {
                        for _ in 0..slashes {
                            cur.push('\\');
                        }
                        has_token = true;
                    }
                }
            }
            '"' => {
                in_double = !in_double;
                has_token = true;
            }
            '\'' if !in_double => {
                in_single = true;
                has_token = true;
            }
            c if c.is_whitespace() && !in_double => {
                if has_token {
                    out.push(std::mem::take(&mut cur));
                    has_token = false;
                }
            }
            other => {
                cur.push(other);
                has_token = true;
            }
        }
    }

    if has_token {
        out.push(cur);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_exec(
    path: &Path,
    inspect_only: bool,
    guest_args_raw: Option<&str>,
    live_gpu: bool,
    host_dx: bool,
    json_only: bool,
    out_path: Option<&Path>,
    capture_path: Option<&Path>,
    max_frames: Option<u64>,
    plugins: Option<Arc<PluginRegistry>>,
) -> ExitCode {
    if path.is_dir() {
        let safe_name = sanitize_label(&path.to_string_lossy());
        let prefix = if inspect_only {
            "[exec --inspect-only]"
        } else {
            "[exec]"
        };
        eprintln!("{prefix} FAIL: `{safe_name}` is a directory, expected a PE64 executable file");
        return ExitCode::FAILURE;
    }
    if inspect_only {
        match inspect_external_pe64_file(path, host_dx) {
            Ok(insp) => {
                let json = insp.to_json();
                if let Some(trace_path) = out_path {
                    if let Some(parent) = trace_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            if let Err(err) = fs::create_dir_all(parent) {
                                eprintln!(
                                    "[exec --inspect-only] failed creating parent directory: {}",
                                    redact_and_sanitize_diagnostic(&err.to_string())
                                );
                                return ExitCode::FAILURE;
                            }
                        }
                    }
                    if let Err(err) = fs::write(trace_path, &json) {
                        eprintln!(
                            "[exec --inspect-only] failed writing JSON report: {}",
                            redact_and_sanitize_diagnostic(&err.to_string())
                        );
                        return ExitCode::FAILURE;
                    }
                }
                if json_only {
                    print!("{json}");
                } else {
                    print!("{}", insp.format_summary());
                    if let Some(trace_path) = out_path {
                        println!("  Inspection JSON written: {}", trace_path.display());
                    }
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!(
                    "[exec --inspect-only] FAIL: {}",
                    redact_and_sanitize_diagnostic(&err.to_string())
                );
                ExitCode::FAILURE
            }
        }
    } else {
        let guest_args = guest_args_raw.map(split_guest_args).unwrap_or_default();
        let config = ExternalExecConfig {
            guest_args,
            live_gpu,
            host_dx_passthrough: host_dx,
            max_present_frames: max_frames,
            capture_present_png: capture_path.map(Path::to_path_buf),
        };
        match execute_external_pe64_file_with_plugins(path, &config, plugins.clone()) {
            Ok(report) => {
                let completed_frames = report
                    .swapchain_metrics
                    .as_ref()
                    .map_or(0, |sc| sc.frames_presented)
                    .max(report.total_com_presents);
                let frame_dt_us = report
                    .wall_time_us
                    .checked_div(completed_frames)
                    .unwrap_or(report.wall_time_us)
                    .max(1);
                dispatch_completed_frames(plugins.as_deref(), completed_frames, frame_dt_us);
                let i = &report.inspection;
                let plugin_suffix = if report.plugin_provided_imports > 0 {
                    format!(" | plugin_imports={}", report.plugin_provided_imports)
                } else {
                    String::new()
                };
                println!(
                    "[exec] {} | host_dx_passthrough={} | exit_code={} ({}) | base=0x{:016x} (pref=0x{:016x}, delta={}) | relocs={} | wx_violations={}{}",
                    i.binary_name,
                    report.host_dx_passthrough,
                    report.guest_exit_code,
                    report.exit_intercepted_via,
                    report.actual_base,
                    report.preferred_base,
                    report.reloc_delta,
                    report.relocs_applied,
                    report.wx_violations,
                    plugin_suffix
                );
                println!(
                    "  Loader/SEH: sections={} reloc_blocks={} tls_callbacks={} seh_entries={} amd_rewritten={} | imports={} (hle={} host={} unresolved={})",
                    i.sections.len(),
                    i.reloc_blocks,
                    report.tls_callbacks_executed,
                    report.seh_unwind_entries,
                    report.amd_isa_rewritten,
                    i.total_imports,
                    i.hle_intercepted_imports,
                    i.host_forwarded_imports,
                    i.unresolved_imports
                );
                println!(
                    "  Telemetry: hle_calls={} hle_errors={} host_calls={} dyn_load={} dyn_proc={} | GPU={} ({}) | rows_lost={} live_com_leaked={} wall={:.2}ms",
                    report.hle_calls_recorded,
                    report.snapshot.hle.error_count,
                    report.host_forwarded_calls_recorded,
                    report.dynamic_load_library_calls,
                    report.dynamic_get_proc_address_calls,
                    report.gpu_device_name,
                    report.vk_api_version,
                    report.rows_lost,
                    report.live_com_objects_leaked,
                    report.wall_time_us as f64 / 1000.0
                );
                if let Some(ref cache) = report.exec_cache_stats {
                    println!(
                        "  Cache:     alsc_hits={} alsc_misses={} spirv_hits={} spirv_misses={} | pso_compiled={} vk_pipe_cache_loaded={} ({} B) vk_pipe_cache_flushed={} B corrupt_evictions={}",
                        report.dxbc_cache_hits,
                        report.dxbc_cache_misses,
                        cache.spirv_cache_hits,
                        cache.spirv_cache_misses,
                        cache.pipelines_compiled,
                        cache.pipeline_cache_loaded_from_disk,
                        cache.pipeline_cache_loaded_bytes,
                        cache.pipeline_cache_flushed_bytes,
                        cache.corrupt_evictions,
                    );
                }
                if let Some(ref sc) = report.swapchain_metrics {
                    println!(
                        "  Windowed Swapchain: wsi={:?} headless_fallback={} {}x{} fmt=VK_FORMAT_{} mode={:?} images={} presented={} (com_presents={}) recreates={} blits={} quad_fallbacks={} live_com_leaked={}",
                        sc.wsi_platform,
                        sc.is_headless_fallback,
                        sc.width,
                        sc.height,
                        sc.swapchain_format,
                        sc.present_mode,
                        sc.swapchain_image_count,
                        sc.frames_presented,
                        report.total_com_presents,
                        sc.swapchain_recreate_count,
                        sc.blit_count,
                        sc.graphics_fallback_count,
                        report.live_com_objects_leaked
                    );
                }
                if let (Some(cap_p), Some((cw, ch)), Some(ref sha)) = (
                    capture_path,
                    report.captured_png_dimensions,
                    &report.captured_png_sha256,
                ) {
                    println!(
                        "  Capture PNG written: {} ({}x{}, non_black_px={}, sha256={})",
                        cap_p.display(),
                        cw,
                        ch,
                        report.captured_non_black_pixels,
                        sha
                    );
                }
                if !report.per_dll_call_counts.is_empty() {
                    let breakdown = report
                        .per_dll_call_counts
                        .iter()
                        .map(|(dll, cnt)| format!("{dll}={cnt}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    println!("  Per-DLL tracked calls: {breakdown}");
                }
                if let Some(trace_path) = out_path {
                    if let Some(parent) = trace_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            if let Err(err) = fs::create_dir_all(parent) {
                                eprintln!("[exec] failed creating trace parent directory: {err}");
                                return ExitCode::FAILURE;
                            }
                        }
                    }
                    if let Err(err) = fs::write(trace_path, report.to_trace_json()) {
                        eprintln!("[exec] failed writing trace JSON: {err}");
                        return ExitCode::FAILURE;
                    }
                    println!("  Trace JSON written: {}", trace_path.display());
                }
                if let Some(failure_summary) = report.format_failure_summary() {
                    eprintln!("[exec] {failure_summary}");
                }
                if report.guest_exit_code == 0 {
                    ExitCode::SUCCESS
                } else if report.guest_exit_code <= 255 {
                    ExitCode::from(report.guest_exit_code as u8)
                } else {
                    ExitCode::FAILURE
                }
            }
            Err(err) => {
                eprintln!(
                    "[exec] FAIL: {}",
                    redact_and_sanitize_diagnostic(&err.to_string())
                );
                ExitCode::FAILURE
            }
        }
    }
}

fn run_prewarm_info(path: &Path) -> ExitCode {
    match inspect_prewarm_manifest(path) {
        Ok(summary) => {
            println!("{}", summary.format_summary());
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!(
                "al-run --prewarm-info: {}",
                redact_and_sanitize_diagnostic(&err.to_string())
            );
            ExitCode::FAILURE
        }
    }
}

fn format_list_plugins_output(options: &RuntimeHostOptions) -> Result<String, String> {
    let policy = if options.enable_plugins {
        PluginPolicy::opt_in_default()
    } else {
        PluginPolicy::disabled()
    };
    let dir = options
        .plugins_dir
        .as_deref()
        .unwrap_or_else(|| Path::new(DEFAULT_PLUGINS_DIR));
    let report = discover_manifests(dir, &policy).map_err(|err| format!("{err}"))?;
    Ok(report.format_listing())
}

fn run_list_plugins(options: &RuntimeHostOptions) -> ExitCode {
    match format_list_plugins_output(options) {
        Ok(listing) => {
            println!("{listing}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!(
                "al-run --list-plugins: {}",
                redact_and_sanitize_diagnostic(&err)
            );
            ExitCode::FAILURE
        }
    }
}

fn format_plugin_info_output(options: &RuntimeHostOptions, id: &str) -> Result<String, String> {
    if !options.enable_plugins {
        return Err(
            "plugins are disabled by default policy (pass --enable-plugins to inspect plugins/)"
                .to_owned(),
        );
    }
    let dir = options
        .plugins_dir
        .as_deref()
        .unwrap_or_else(|| Path::new(DEFAULT_PLUGINS_DIR));
    let report =
        discover_manifests(dir, &PluginPolicy::opt_in_default()).map_err(|err| format!("{err}"))?;

    if let Some(item) = report.discovered.iter().find(|p| p.manifest.id == id) {
        let mut out = String::new();
        let _ = writeln!(out, "Plugin Info: {} [ready]", item.manifest.id);
        let _ = writeln!(out, "  Name:         {}", item.manifest.name);
        let _ = writeln!(out, "  Version:      {}", item.manifest.version);
        let _ = writeln!(out, "  ABI Version:  v{}", item.manifest.abi_version);
        let _ = writeln!(out, "  Capabilities: {}", item.manifest.capabilities);
        let _ = writeln!(
            out,
            "  Library:      {} ({} B)",
            item.manifest.entry_library, item.library_bytes
        );
        let _ = writeln!(
            out,
            "  SHA-256:      {}",
            item.manifest.sha256.as_deref().unwrap_or("none (optional)")
        );
        let _ = writeln!(out, "  Enabled:      {}", item.manifest.enabled);
        return Ok(out.trim_end().to_owned());
    }

    if let Some(skipped) = report.skipped_disabled.iter().find(|m| m.id == id) {
        return Ok(format!(
            "Plugin Info: {} [disabled]\n  Name:         {}\n  Version:      {}\n  ABI Version:  v{}\n  Capabilities: {}\n  Library:      {}\n  Enabled:      false",
            skipped.id,
            skipped.name,
            skipped.version,
            skipped.abi_version,
            skipped.capabilities,
            skipped.entry_library
        ));
    }

    if let Some(rej) = report.rejected.iter().find(|r| r.dir_name == id) {
        return Err(format!("plugin `{id}` was rejected: {}", rej.reason));
    }

    Err(format!("plugin `{id}` not found under {}", dir.display()))
}

fn run_plugin_info(options: &RuntimeHostOptions, id: &str) -> ExitCode {
    match format_plugin_info_output(options, id) {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!(
                "al-run --plugin-info: {}",
                redact_and_sanitize_diagnostic(&err)
            );
            ExitCode::FAILURE
        }
    }
}

fn plugin_log_level_label(level: u32) -> &'static str {
    match level {
        AL_LOG_ERROR => "ERROR",
        AL_LOG_WARN => "WARN",
        AL_LOG_INFO => "INFO",
        AL_LOG_DEBUG => "DEBUG",
        _ => "LOG",
    }
}

fn write_plugin_log(level: u32, message_utf8: *const std::ffi::c_char, force_stderr: bool) {
    if message_utf8.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: Plugin guarantees NUL-terminated UTF-8 pointer for duration of `log_fn`.
        let msg = unsafe { std::ffi::CStr::from_ptr(message_utf8) }.to_string_lossy();
        let label = plugin_log_level_label(level);
        if force_stderr || level == AL_LOG_ERROR || level == AL_LOG_WARN {
            let mut err = io::stderr().lock();
            let _ = writeln!(err, "[plugin:{label}] {msg}");
        } else {
            let mut out = io::stdout().lock();
            let _ = writeln!(out, "[plugin:{label}] {msg}");
        }
    }));
}

unsafe extern "C" fn plugin_host_log_stdout(level: u32, message_utf8: *const std::ffi::c_char) {
    write_plugin_log(level, message_utf8, false);
}

unsafe extern "C" fn plugin_host_log_stderr(level: u32, message_utf8: *const std::ffi::c_char) {
    write_plugin_log(level, message_utf8, true);
}

const HOST_VERSION_CSTR: &std::ffi::CStr = match std::ffi::CStr::from_bytes_with_nul(
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes(),
) {
    Ok(s) => s,
    Err(_) => c"0.1.0",
};

struct LivePluginSession {
    registry: Arc<PluginRegistry>,
    report: PluginLoadReport,
}

fn start_live_plugins(
    options: &RuntimeHostOptions,
    strict: bool,
    allow_override: bool,
    json_stdout: bool,
) -> Result<Option<LivePluginSession>, String> {
    if !options.enable_plugins {
        return Ok(None);
    }

    let dir = options
        .plugins_dir
        .as_deref()
        .unwrap_or_else(|| Path::new(DEFAULT_PLUGINS_DIR));
    let log_fn = if json_stdout {
        plugin_host_log_stderr
    } else {
        plugin_host_log_stdout
    };
    let host_services = AlHostServices::new(HOST_VERSION_CSTR, Some(log_fn));
    let load_config = PluginLoadConfig::opt_in_default()
        .with_require_sha256(strict)
        .with_allow_import_override(allow_override);

    let (mut registry, report) =
        match PluginRegistry::discover_and_load_with_config(dir, &load_config, host_services) {
            Ok(pair) => pair,
            Err(err) => {
                if strict {
                    return Err(format!("plugin startup failed: {err}"));
                }
                eprintln!("[plugins] warning: {err}");
                return Ok(None);
            }
        };

    let summary = report.format_summary(&registry);
    if json_stdout {
        eprintln!("{summary}");
    } else {
        println!("{summary}");
    }

    for rej in &report.rejected {
        eprintln!(
            "[plugins] warning: skipped `{}`: {}",
            rej.dir_name, rej.reason
        );
    }

    if strict && !report.rejected.is_empty() {
        let count = report.rejected.len();
        registry.shutdown_all();
        return Err(format!(
            "--plugins-strict rejected {count} failed plugin(s) under {}",
            dir.display()
        ));
    }

    Ok(Some(LivePluginSession {
        registry: Arc::new(registry),
        report,
    }))
}

fn dispatch_completed_frames(
    plugins: Option<&PluginRegistry>,
    frames_presented: u64,
    mean_frame_us: u64,
) {
    let Some(registry) = plugins else {
        return;
    };
    let frame_dt = mean_frame_us.max(1);
    if frames_presented == 0 {
        registry.dispatch_frame_end(0, frame_dt);
    } else {
        for frame_idx in 1..=frames_presented {
            registry.dispatch_frame_end(frame_idx, frame_dt);
        }
    }
}

fn main() -> ExitCode {
    let parsed = match parse_cli_with_host_options_from(env::args().skip(1)) {
        Ok(parsed) => parsed,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    match parsed.command {
        CliCommand::Help => {
            println!("{HELP_TEXT}");
            return ExitCode::SUCCESS;
        }
        CliCommand::PrewarmInfo(ref path) => {
            return run_prewarm_info(path);
        }
        CliCommand::ListPlugins => {
            return run_list_plugins(&parsed.host_options);
        }
        CliCommand::PluginInfo(ref id) => {
            return run_plugin_info(&parsed.host_options, id);
        }
        _ => {}
    }

    let json_stdout = matches!(
        parsed.command,
        CliCommand::CompatReport {
            json_only: true,
            ..
        } | CliCommand::Exec {
            inspect_only: true,
            json_only: true,
            ..
        }
    );

    let prewarm_only_options = RuntimeHostOptions {
        enable_plugins: false,
        plugins_dir: None,
        prewarm_manifest: parsed.host_options.prewarm_manifest.clone(),
        prewarm_save_on_shutdown: parsed.host_options.prewarm_save_on_shutdown,
    };

    let host_session = match RuntimeHostSession::start(&prewarm_only_options) {
        Ok(session) => session,
        Err(err) => {
            eprintln!("al-run host startup failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if prewarm_only_options.any_active() {
        let banner = host_session.format_startup_banner();
        if !banner.is_empty() {
            if json_stdout {
                eprintln!("{banner}");
            } else {
                println!("{banner}");
            }
        }
    }

    let mut live_plugins = match start_live_plugins(
        &parsed.host_options,
        parsed.plugins_strict,
        parsed.plugins_allow_override,
        json_stdout,
    ) {
        Ok(session) => session,
        Err(err) => {
            eprintln!("al-run {err}");
            let _ = host_session.finish();
            return ExitCode::FAILURE;
        }
    };
    let plugins_ref = live_plugins
        .as_ref()
        .map(|session| session.registry.as_ref());
    let plugins_arc = live_plugins
        .as_ref()
        .map(|session| Arc::clone(&session.registry));

    let exit_code = match parsed.command {
        CliCommand::Help
        | CliCommand::PrewarmInfo(_)
        | CliCommand::ListPlugins
        | CliCommand::PluginInfo(_) => unreachable!(),
        CliCommand::HostTools => ExitCode::SUCCESS,
        CliCommand::Doctor => run_doctor(),
        CliCommand::CompatReport {
            json_only,
            out_path,
            no_save,
        } => run_compat_report(json_only, out_path.as_deref(), no_save, plugins_ref),
        CliCommand::DemoWindow {
            demo_frames,
            width,
            height,
            present_mode,
            fps,
            capture_path,
            out_path,
            no_save,
        } => run_demo_window(
            demo_frames,
            width,
            height,
            present_mode,
            fps,
            capture_path,
            out_path,
            no_save,
            plugins_ref,
        ),
        CliCommand::QuickTest {
            demo_frames,
            width,
            height,
            present_mode,
            fps,
            capture_path,
            out_path,
            no_save,
        } => run_quick_or_full_test(
            false,
            demo_frames,
            width,
            height,
            present_mode,
            fps,
            capture_path,
            out_path,
            no_save,
            plugins_ref,
        ),
        CliCommand::FullTest {
            demo_frames,
            width,
            height,
            present_mode,
            fps,
            capture_path,
            out_path,
            no_save,
        } => run_quick_or_full_test(
            true,
            demo_frames,
            width,
            height,
            present_mode,
            fps,
            capture_path,
            out_path,
            no_save,
            plugins_ref,
        ),
        CliCommand::SelfTest => run_self_test(),
        CliCommand::SelfTestPe64 { live_gpu, out_path } => {
            run_self_test_pe64(live_gpu, out_path.as_deref())
        }
        CliCommand::SelfTestD3d12Com {
            live_gpu,
            out_path,
            png_path,
        } => run_self_test_d3d12_com(live_gpu, out_path.as_deref(), png_path.as_deref()),
        CliCommand::SelfTestFullCom {
            live_gpu,
            out_path,
            png_path,
        } => run_self_test_full_com(live_gpu, out_path.as_deref(), png_path.as_deref()),
        CliCommand::SelfTestDxgiWindow {
            live_gpu,
            out_path,
            png_path,
        } => run_self_test_dxgi_window(live_gpu, out_path.as_deref(), png_path.as_deref()),
        CliCommand::Inspect(path) => run_inspect(&path),
        CliCommand::Exec {
            path,
            inspect_only,
            guest_args,
            live_gpu,
            host_dx,
            json_only,
            out_path,
            capture_path,
            max_frames,
        } => run_exec(
            &path,
            inspect_only,
            guest_args.as_deref(),
            live_gpu,
            host_dx,
            json_only,
            out_path.as_deref(),
            capture_path.as_deref(),
            max_frames,
            plugins_arc,
        ),
    };

    if let Some(ref mut session) = live_plugins {
        let _ = session.report.enabled;
        if let Some(reg) = Arc::get_mut(&mut session.registry) {
            reg.shutdown_all();
        }
    }

    match host_session.finish() {
        Ok(shutdown) => {
            if let Some(summary) = shutdown.format_summary() {
                if json_stdout {
                    eprintln!("{summary}");
                } else {
                    println!("{summary}");
                }
            }
            exit_code
        }
        Err(err) => {
            eprintln!("al-run host shutdown failed: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_help_doctor_self_test_and_inspect_arguments() {
        assert_eq!(
            parse_cli_args_from::<[&str; 0], &str>([]).unwrap(),
            CliCommand::Help
        );
        assert_eq!(parse_cli_args_from(["--help"]).unwrap(), CliCommand::Help);
        assert_eq!(parse_cli_args_from(["-h"]).unwrap(), CliCommand::Help);
        assert_eq!(
            parse_cli_args_from(["--doctor"]).unwrap(),
            CliCommand::Doctor
        );
        assert_eq!(
            parse_cli_args_from(["--compat-report"]).unwrap(),
            CliCommand::CompatReport {
                json_only: false,
                out_path: None,
                no_save: false,
            }
        );
        assert_eq!(
            parse_cli_args_from(["--compat-report", "--no-save"]).unwrap(),
            CliCommand::CompatReport {
                json_only: false,
                out_path: None,
                no_save: true,
            }
        );
        assert_eq!(
            parse_cli_args_from(["--compat-report", "--json", "--out", "compat.json"]).unwrap(),
            CliCommand::CompatReport {
                json_only: true,
                out_path: Some(PathBuf::from("compat.json")),
                no_save: false,
            }
        );
        assert_eq!(
            parse_cli_args_from([
                "--demo-window",
                "--demo-frames",
                "60",
                "--width",
                "1600",
                "--height",
                "900",
                "--present-mode",
                "fifo",
                "--fps",
                "0"
            ])
            .unwrap(),
            CliCommand::DemoWindow {
                demo_frames: Some(60),
                width: 1600,
                height: 900,
                present_mode: PresentMode::Fifo,
                fps: None,
                capture_path: None,
                out_path: None,
                no_save: false,
            }
        );
        assert_eq!(
            parse_cli_args_from(["--quick-test"]).unwrap(),
            CliCommand::QuickTest {
                demo_frames: 300,
                width: 1280,
                height: 720,
                present_mode: PresentMode::Mailbox,
                fps: Some(60),
                capture_path: None,
                out_path: None,
                no_save: false,
            }
        );
        assert_eq!(
            parse_cli_args_from(["--full-test", "--no-save"]).unwrap(),
            CliCommand::FullTest {
                demo_frames: 300,
                width: 1280,
                height: 720,
                present_mode: PresentMode::Mailbox,
                fps: Some(60),
                capture_path: None,
                out_path: None,
                no_save: true,
            }
        );
        assert!(parse_cli_args_from(["--demo-frames", "60"]).is_err());
        assert!(parse_cli_args_from(["--doctor", "--json"]).is_err());
        assert_eq!(
            parse_cli_args_from(["--self-test"]).unwrap(),
            CliCommand::SelfTest
        );
        assert_eq!(
            parse_cli_args_from(["--self-test-pe64", "--no-gpu", "--out", "boot.json"]).unwrap(),
            CliCommand::SelfTestPe64 {
                live_gpu: false,
                out_path: Some(PathBuf::from("boot.json")),
            }
        );
        assert_eq!(
            parse_cli_args_from([
                "--self-test-d3d12-com",
                "--no-gpu",
                "--out",
                "com.json",
                "--png",
                "com.png",
            ])
            .unwrap(),
            CliCommand::SelfTestD3d12Com {
                live_gpu: false,
                out_path: Some(PathBuf::from("com.json")),
                png_path: Some(PathBuf::from("com.png")),
            }
        );
        assert_eq!(
            parse_cli_args_from([
                "--self-test-full-com",
                "--no-gpu",
                "--out",
                "full.json",
                "--png",
                "full.png",
            ])
            .unwrap(),
            CliCommand::SelfTestFullCom {
                live_gpu: false,
                out_path: Some(PathBuf::from("full.json")),
                png_path: Some(PathBuf::from("full.png")),
            }
        );
        assert_eq!(
            parse_cli_args_from([
                "--self-test-dxgi-window",
                "--no-gpu",
                "--out",
                "win.json",
                "--png",
                "win.png",
            ])
            .unwrap(),
            CliCommand::SelfTestDxgiWindow {
                live_gpu: false,
                out_path: Some(PathBuf::from("win.json")),
                png_path: Some(PathBuf::from("win.png")),
            }
        );
        assert!(parse_cli_args_from(["--self-test-pe64", "--png", "bad.png"]).is_err());
        assert_eq!(
            parse_cli_args_from(["--inspect", "sample.exe"]).unwrap(),
            CliCommand::Inspect(PathBuf::from("sample.exe"))
        );
        assert!(parse_cli_args_from(["--inspect"]).is_err());
        assert_eq!(
            parse_cli_args_from([
                "--exec",
                "app.exe",
                "--guest-args",
                "--auto --out r.json",
                "--trace-out",
                "trace.json",
                "--capture",
                "frame.png",
                "--max-frames",
                "60",
                "--no-gpu",
                "--host-dx"
            ])
            .unwrap(),
            CliCommand::Exec {
                path: PathBuf::from("app.exe"),
                inspect_only: false,
                guest_args: Some("--auto --out r.json".to_owned()),
                live_gpu: false,
                host_dx: true,
                json_only: false,
                out_path: Some(PathBuf::from("trace.json")),
                capture_path: Some(PathBuf::from("frame.png")),
                max_frames: Some(60),
            }
        );
        assert_eq!(
            parse_cli_args_from(["--exec", "app.exe", "--inspect-only", "--json"]).unwrap(),
            CliCommand::Exec {
                path: PathBuf::from("app.exe"),
                inspect_only: true,
                guest_args: None,
                live_gpu: true,
                host_dx: false,
                json_only: true,
                out_path: None,
                capture_path: None,
                max_frames: None,
            }
        );
        assert!(parse_cli_args_from(["--exec"]).is_err());
        assert!(parse_cli_args_from(["--doctor", "--inspect-only"]).is_err());
        assert!(parse_cli_args_from(["--exec", "app.exe", "--json"]).is_err());
        assert!(parse_cli_args_from(["--unknown-flag"]).is_err());
        assert!(parse_cli_args_from(["--doctor", "--self-test"]).is_err());
    }

    #[test]
    fn parses_opt_in_plugin_and_prewarm_manifest_cli_flags() {
        let default_doctor = parse_cli_with_host_options_from(["--doctor"]).unwrap();
        assert_eq!(default_doctor.command, CliCommand::Doctor);
        assert_eq!(default_doctor.host_options, RuntimeHostOptions::default());
        assert!(!default_doctor.host_options.enable_plugins);

        let plugins_only = parse_cli_with_host_options_from(["--enable-plugins"]).unwrap();
        assert_eq!(plugins_only.command, CliCommand::HostTools);
        assert!(plugins_only.host_options.enable_plugins);
        assert_eq!(plugins_only.host_options.plugins_dir, None);
        assert_eq!(plugins_only.host_options.prewarm_manifest, None);

        let plugins_custom = parse_cli_with_host_options_from([
            "--enable-plugins",
            "--plugins-dir",
            "custom_plugins",
            "--prewarm-manifest",
            "cache.alpw",
        ])
        .unwrap();
        assert_eq!(plugins_custom.command, CliCommand::HostTools);
        assert_eq!(
            plugins_custom.host_options,
            RuntimeHostOptions {
                enable_plugins: true,
                plugins_dir: Some(PathBuf::from("custom_plugins")),
                prewarm_manifest: Some(PathBuf::from("cache.alpw")),
                prewarm_save_on_shutdown: false,
            }
        );

        let exec_with_host = parse_cli_with_host_options_from([
            "--exec",
            "app.exe",
            "--no-gpu",
            "--enable-plugins",
            "--plugins-dir",
            "ext_plugins",
            "--prewarm-manifest",
            "app.alpw",
        ])
        .unwrap();
        assert!(matches!(exec_with_host.command, CliCommand::Exec { .. }));
        assert!(exec_with_host.host_options.enable_plugins);
        assert_eq!(
            exec_with_host.host_options.plugins_dir,
            Some(PathBuf::from("ext_plugins"))
        );
        assert_eq!(
            exec_with_host.host_options.prewarm_manifest,
            Some(PathBuf::from("app.alpw"))
        );

        let prewarm_info =
            parse_cli_with_host_options_from(["--prewarm-info", "app.alpw"]).unwrap();
        assert_eq!(
            prewarm_info.command,
            CliCommand::PrewarmInfo(PathBuf::from("app.alpw"))
        );

        assert!(parse_cli_with_host_options_from(["--plugins-dir", "p"]).is_err());
        assert!(parse_cli_with_host_options_from(["--enable-plugins", "--plugins-dir"]).is_err());
        assert!(parse_cli_with_host_options_from(["--prewarm-manifest"]).is_err());
        assert!(parse_cli_with_host_options_from(["--prewarm-info"]).is_err());
        assert!(parse_cli_with_host_options_from(["--prewarm-info", "--doctor"]).is_err());
        assert!(
            parse_cli_with_host_options_from(["--inspect", "a.exe", "--enable-plugins"]).is_err()
        );
        assert!(
            parse_cli_with_host_options_from(["--prewarm-info", "a.alpw", "--enable-plugins"])
                .is_err()
        );

        assert!(HELP_TEXT.contains("--enable-plugins"));
        assert!(HELP_TEXT.contains("--plugins-dir"));
        assert!(HELP_TEXT.contains("--plugins-strict"));
        assert!(HELP_TEXT.contains("--list-plugins"));
        assert!(HELP_TEXT.contains("--plugin-info"));
        assert!(HELP_TEXT.contains("--prewarm-manifest"));
        assert!(HELP_TEXT.contains("--prewarm-info"));
        assert!(HELP_TEXT.contains("upscalers, overlays, input, diagnostics"));

        assert!(parse_cli_with_host_options_from(["--plugins-strict"]).is_err());
        assert!(parse_cli_with_host_options_from(["--plugin-info", "sample-telemetry"]).is_err());
        assert!(parse_cli_with_host_options_from(["--enable-plugins", "--plugin-info"]).is_err());
        assert!(parse_cli_with_host_options_from([
            "--inspect",
            "a.exe",
            "--enable-plugins",
            "--plugins-strict"
        ])
        .is_err());

        let strict_compat = parse_cli_with_host_options_from([
            "--compat-report",
            "--enable-plugins",
            "--plugins-strict",
        ])
        .unwrap();
        assert!(strict_compat.host_options.enable_plugins);
        assert!(strict_compat.plugins_strict);

        let plugin_info = parse_cli_with_host_options_from([
            "--enable-plugins",
            "--plugins-dir",
            "custom_plugins",
            "--plugin-info",
            "sample-telemetry",
        ])
        .unwrap();
        assert_eq!(
            plugin_info.command,
            CliCommand::PluginInfo("sample-telemetry".to_owned())
        );
        assert!(plugin_info.host_options.enable_plugins);

        let list_disabled = parse_cli_with_host_options_from(["--list-plugins"]).unwrap();
        assert_eq!(list_disabled.command, CliCommand::ListPlugins);
        assert!(!list_disabled.host_options.enable_plugins);

        let list_enabled = parse_cli_with_host_options_from([
            "--enable-plugins",
            "--plugins-dir",
            "custom_plugins",
            "--list-plugins",
        ])
        .unwrap();
        assert_eq!(list_enabled.command, CliCommand::ListPlugins);
        assert!(list_enabled.host_options.enable_plugins);
        assert_eq!(
            list_enabled.host_options.plugins_dir,
            Some(PathBuf::from("custom_plugins"))
        );

        let disabled_listing = format_list_plugins_output(&RuntimeHostOptions::default()).unwrap();
        assert!(disabled_listing.contains("disabled by default"));
    }

    #[test]
    fn disabled_by_default_performs_zero_plugin_fs_access() {
        let traversal_opts = RuntimeHostOptions {
            enable_plugins: false,
            plugins_dir: Some(PathBuf::from("../should_never_be_inspected")),
            prewarm_manifest: None,
            prewarm_save_on_shutdown: false,
        };
        assert!(
            start_live_plugins(&traversal_opts, false, false, false)
                .expect("disabled mode skips FS validation")
                .is_none(),
            "disabled plugins must never touch filesystem or load registry"
        );
        assert!(start_live_plugins(&traversal_opts, true, false, false)
            .expect("disabled mode ignores strict flag when plugins disabled")
            .is_none());
        dispatch_completed_frames(None, 300, 16_667);
    }

    #[test]
    fn live_plugins_non_strict_warns_and_strict_fails_fast_with_reverse_shutdown() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = env::temp_dir().join(format!(
            "al_run_live_plugins_test_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::create_dir_all(&root).unwrap();

        let ext = if cfg!(windows) { "dll" } else { "so" };
        let marker_log = root.join("lifecycle.log");
        let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned());

        let build_plugin = |dir_name: &str, id: &str, caps_json: &str| -> PathBuf {
            let dir = root.join(dir_name);
            fs::create_dir_all(&dir).unwrap();
            let lib_name = if cfg!(windows) {
                format!("{id}.{ext}")
            } else {
                format!("lib{id}.{ext}")
            };
            let lib_path = dir.join(&lib_name);
            let src_path = dir.join("plug.rs");
            let escaped_log = marker_log.to_string_lossy().replace('\\', "\\\\");
            let src = format!(
                r#"
#![allow(improper_ctypes_definitions)]
use std::ffi::c_char;
use std::fs::OpenOptions;
use std::io::Write;

#[repr(C)]
pub struct AlHostServices {{
    pub abi_version: u32,
    pub struct_size: u32,
    pub host_version: *const c_char,
    pub log_fn: Option<unsafe extern "C" fn(u32, *const c_char)>,
    pub reserved: [usize; 4],
}}

#[repr(C)]
pub struct AlPluginInfo {{
    pub abi_version: u32,
    pub magic: u32,
    pub struct_size: u32,
    pub capabilities: u32,
    pub name: *const c_char,
    pub version: *const c_char,
    pub author: *const c_char,
    pub license: *const c_char,
}}

#[repr(C)]
pub struct AlPluginVtable {{
    pub struct_size: u32,
    pub init: Option<unsafe extern "C" fn(*const AlHostServices) -> i32>,
    pub shutdown: Option<unsafe extern "C" fn()>,
    pub on_frame_end: Option<unsafe extern "C" fn(u64, u64)>,
    pub poll_input: Option<unsafe extern "C" fn() -> i32>,
}}

fn append_event(ev: &str) {{
    let mut f = OpenOptions::new().create(true).append(true).open("{escaped_log}").unwrap();
    let _ = writeln!(f, "{id}:{{ev}}");
}}

unsafe extern "C" fn p_init(_host: *const AlHostServices) -> i32 {{
    append_event("init");
    0
}}

unsafe extern "C" fn p_shutdown() {{
    append_event("shutdown");
}}

unsafe extern "C" fn p_frame_end(frame: u64, _dt: u64) {{
    append_event(&format!("frame:{{frame}}"));
}}

#[no_mangle]
pub unsafe extern "C" fn al_plugin_describe_v1(
    out_info: *mut AlPluginInfo,
    out_vtable: *mut AlPluginVtable,
) -> i32 {{
    unsafe {{
        *out_info = AlPluginInfo {{
            abi_version: 1,
            magic: 0x414C_5047,
            struct_size: std::mem::size_of::<AlPluginInfo>() as u32,
            capabilities: 0b1000,
            name: b"{id}\0".as_ptr().cast(),
            version: b"1.0.0\0".as_ptr().cast(),
            author: b"Test\0".as_ptr().cast(),
            license: b"MIT\0".as_ptr().cast(),
        }};
        *out_vtable = AlPluginVtable {{
            struct_size: std::mem::size_of::<AlPluginVtable>() as u32,
            init: Some(p_init),
            shutdown: Some(p_shutdown),
            on_frame_end: Some(p_frame_end),
            poll_input: None,
        }};
    }}
    0
}}
"#
            );
            fs::write(&src_path, src).unwrap();
            let out = Command::new(&rustc)
                .args(["--edition", "2021", "--crate-type", "cdylib", "-O"])
                .arg(&src_path)
                .arg("-o")
                .arg(&lib_path)
                .output()
                .expect("compile test plugin");
            assert!(
                out.status.success(),
                "rustc failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let _ = fs::remove_file(&src_path);
            let sha = al_core::hash::sha256_hex(&fs::read(&lib_path).unwrap());
            fs::write(
                dir.join("plugin.json"),
                format!(
                    r#"{{"id":"{id}","name":"{id}","version":"1.0.0","abi_version":1,"entry_library":"{lib_name}","capabilities":{caps_json},"sha256":"{sha}"}}"#
                ),
            )
            .unwrap();
            lib_path
        };

        let _lib1 = build_plugin("01-alpha", "alpha", r#"["telemetry"]"#);
        let _lib2 = build_plugin("02-beta", "beta", r#"["telemetry"]"#);

        // Add a broken third plugin (SHA-256 mismatch) to verify strict vs non-strict behavior.
        let bad_dir = root.join("03-badsha");
        fs::create_dir_all(&bad_dir).unwrap();
        let bad_lib = format!("bad.{ext}");
        fs::write(bad_dir.join(&bad_lib), b"corrupted").unwrap();
        fs::write(
            bad_dir.join("plugin.json"),
            format!(
                r#"{{"id":"badsha","name":"Bad","version":"1.0.0","abi_version":1,"entry_library":"{bad_lib}","capabilities":["telemetry"],"sha256":"{}"}}"#,
                "0".repeat(64)
            ),
        )
        .unwrap();

        let opts = RuntimeHostOptions {
            enable_plugins: true,
            plugins_dir: Some(root.clone()),
            prewarm_manifest: None,
            prewarm_save_on_shutdown: false,
        };

        let info_text = format_plugin_info_output(&opts, "alpha").unwrap();
        assert!(info_text.contains("Plugin Info: alpha [ready]"));
        assert!(format_plugin_info_output(&opts, "03-badsha").is_err());

        // Non-strict mode skips badsha cleanly, dispatches frame_end, and shuts down in reverse order.
        let mut session = start_live_plugins(&opts, false, false, false)
            .expect("non-strict startup succeeds despite rejected plugin")
            .expect("live plugin session active");
        assert_eq!(session.registry.len(), 2);
        assert_eq!(session.report.rejected.len(), 1);
        dispatch_completed_frames(Some(session.registry.as_ref()), 2, 16_000);
        if let Some(reg) = Arc::get_mut(&mut session.registry) {
            reg.shutdown_all();
        }
        drop(session);

        let events = fs::read_to_string(&marker_log).unwrap();
        let lines: Vec<&str> = events.lines().collect();
        assert_eq!(
            lines,
            vec![
                "alpha:init",
                "beta:init",
                "alpha:frame:1",
                "beta:frame:1",
                "alpha:frame:2",
                "beta:frame:2",
                "beta:shutdown",
                "alpha:shutdown",
            ]
        );

        // Strict mode fails fast AND cleanly shuts down already-initialized plugins in reverse order.
        let _ = fs::remove_file(&marker_log);
        let strict_err = match start_live_plugins(&opts, true, false, false) {
            Ok(_) => panic!("strict mode must reject failed plugins"),
            Err(err) => err,
        };
        assert!(strict_err.contains("--plugins-strict"));
        let strict_events = fs::read_to_string(&marker_log).unwrap();
        let strict_lines: Vec<&str> = strict_events.lines().collect();
        assert_eq!(
            strict_lines,
            vec!["alpha:init", "beta:init", "beta:shutdown", "alpha:shutdown"]
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn compat_report_generates_sanitized_json_and_plain_english_summary() {
        let escaped = escape_json_str(r"Driver error in C:\Users\PrivatePerson\AppData\foo.dll");
        assert!(!escaped.contains("PrivatePerson"));
        assert!(!escaped.contains(r"C:\Users"));

        let report = build_compat_report();
        assert_eq!(report.rows_lost, 0);
        assert!(report
            .plain_english
            .contains("AnotherLayer Compatibility & Readiness Report"));
        assert!(report
            .json
            .contains("\"report_kind\": \"anotherlayer_compat_report\""));
        assert!(report.json.contains("\"alsc_version\": 2"));
        assert!(!report.json.contains(r"C:\Users"));
        assert!(!report.json.contains("/home/"));
    }

    #[test]
    fn self_test_suite_passes_end_to_end() {
        let summary = execute_self_test_suite().expect("al-run --self-test passes");
        assert!(summary.pe64_wx_verified);
        assert_eq!(summary.pe64_entry_ret, 0x0000_0100_0000_0006);
        assert_eq!(summary.vmem_threads, 8);
        assert_eq!(summary.vmem_cycles, 4400);
        assert_eq!(summary.vmem_overlaps, 0);
        assert!(summary.vfs_traversal_blocked);
        assert!(summary.crash_bundle_bytes > 200);
        assert_eq!(summary.rows_lost, 0);
    }

    #[test]
    fn default_report_paths_and_no_save_behave_cross_platform() {
        assert_eq!(
            resolve_compat_report_path(None, false),
            Some(PathBuf::from("reports/compat-report.txt"))
        );
        assert_eq!(
            resolve_compat_report_path(Some(Path::new("custom/out.txt")), false),
            Some(PathBuf::from("custom/out.txt"))
        );
        assert_eq!(
            resolve_compat_report_path(Some(Path::new("custom/out.txt")), true),
            None
        );

        assert_eq!(
            resolve_demo_window_paths(None, None, false),
            (
                Some(PathBuf::from("reports/demo-window.txt")),
                Some(PathBuf::from("reports/demo-capture.png")),
            )
        );
        assert_eq!(
            resolve_demo_window_paths(
                Some(Path::new("custom/win.txt")),
                Some(Path::new("custom/cap.png")),
                false
            ),
            (
                Some(PathBuf::from("custom/win.txt")),
                Some(PathBuf::from("custom/cap.png")),
            )
        );
        assert_eq!(
            resolve_demo_window_paths(None, Some(Path::new("custom/cap.png")), true),
            (None, None)
        );

        assert_eq!(
            resolve_quick_test_paths(None, None, false),
            (
                Some(PathBuf::from("reports/hardware-report.md")),
                Some(PathBuf::from("reports/demo-capture.png")),
            )
        );
        assert_eq!(resolve_quick_test_paths(None, None, true), (None, None));

        // Verify nested parent directory creation when saving a report.
        let temp_dir =
            env::temp_dir().join(format!("al_run_report_path_test_{}", std::process::id()));
        let report_file = temp_dir.join("reports").join("compat-report.txt");
        let saved_abs = write_report_file(&report_file, "ok\n").expect("writes report");
        assert!(report_file.is_file());
        assert!(!saved_abs.is_empty());
        assert!(!saved_abs.starts_with(r"\\?\"));
        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn hardware_report_markdown_emits_relative_paths_without_usernames() {
        assert_eq!(
            format_report_relative_path_with_base(
                Path::new("reports/demo-capture.png"),
                Some(Path::new("/home/tester/AnotherLayer")),
            ),
            "reports/demo-capture.png"
        );
        assert_eq!(
            format_report_relative_path_with_base(
                Path::new("./reports/gpu-soak.json"),
                Some(Path::new("/home/tester/AnotherLayer")),
            ),
            "reports/gpu-soak.json"
        );
        assert_eq!(
            format_report_relative_path_with_base(
                Path::new("/home/tester/AnotherLayer/reports/demo-capture.png"),
                Some(Path::new("/home/tester/AnotherLayer")),
            ),
            "reports/demo-capture.png"
        );
        assert_eq!(
            format_report_relative_path_with_base(
                Path::new("/home/tester/outside/my-capture.png"),
                Some(Path::new("/home/tester/AnotherLayer")),
            ),
            "my-capture.png"
        );
        assert_eq!(
            format_report_relative_path_with_base(
                Path::new(r"C:\Users\PrivatePerson\AnotherLayer\reports\demo-capture.png"),
                Some(Path::new(r"C:\Users\PrivatePerson\AnotherLayer")),
            ),
            "reports/demo-capture.png"
        );
        assert_eq!(
            format_report_relative_path_with_base(
                Path::new(r"C:\Users\PrivatePerson\Desktop\outside.png"),
                Some(Path::new(r"C:\Users\PrivatePerson\AnotherLayer")),
            ),
            "outside.png"
        );

        let soak_md = format_soak_markdown_section(
            r#"{"recovery_cycles_completed":1,"recovery_cycles_target":1,"oom_errors":0,"rows_lost":0}"#,
            Some("reports/gpu-soak.json"),
        );
        assert!(soak_md.contains("| Trace File | `reports/gpu-soak.json` |"));
        assert!(!soak_md.contains("/home/"));
        assert!(!soak_md.contains(r"C:\Users\"));
    }

    #[test]
    fn guest_args_splitter_preserves_quotes_escapes_and_unquoted_args() {
        assert!(split_guest_args("").is_empty());
        assert!(split_guest_args("   \t\n ").is_empty());
        assert_eq!(
            split_guest_args("--auto --out r.json"),
            vec!["--auto", "--out", "r.json"]
        );
        assert_eq!(
            split_guest_args(r#"-csv -c "SELECT 40 + 2 AS answer""#),
            vec!["-csv", "-c", "SELECT 40 + 2 AS answer"]
        );
        assert_eq!(
            split_guest_args(r#"-csv -c 'SELECT 40 + 2 AS answer'"#),
            vec!["-csv", "-c", "SELECT 40 + 2 AS answer"]
        );
        assert_eq!(
            split_guest_args(r#"-c "SELECT 'hello world' AS s""#),
            vec!["-c", "SELECT 'hello world' AS s"]
        );
        assert_eq!(
            split_guest_args(r#"-c 'SELECT "col" FROM t'"#),
            vec!["-c", r#"SELECT "col" FROM t"#]
        );
        assert_eq!(
            split_guest_args(r#"-c "SELECT \"hi\" AS s""#),
            vec!["-c", r#"SELECT "hi" AS s"#]
        );
        assert_eq!(
            split_guest_args(r#"--out "D:\Out Dir\report.json" --dir "D:\Out Dir\\" --no-gpu"#),
            vec![
                "--out",
                r"D:\Out Dir\report.json",
                "--dir",
                r"D:\Out Dir\",
                "--no-gpu",
            ]
        );
        assert_eq!(
            split_guest_args(r#"--empty "" --next '' --flag="a b""#),
            vec!["--empty", "", "--next", "", "--flag=a b"]
        );
    }

    #[test]
    fn al_run_cli_and_guest_args_fuzz_hardening_under_one_second() {
        let start = std::time::Instant::now();
        let mut seed = 0x0151_A1B0_C2D3_E4F5u64;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        // 1. Fuzz split_guest_args with adversarial quotes, backslash runs, UTF-8, NULs, and whitespace.
        let arg_frags = [
            "\"",
            "'",
            "\\",
            "\\\\",
            "\\\"",
            "\\'",
            " ",
            "\t",
            "\r",
            "\n",
            "\u{00A0}",
            "--flag=",
            "C:\\Users\\Alice\\",
            "🦀",
            "\0",
            "arg",
        ];
        for i in 0..2000 {
            let count = 1 + (next_u64() as usize % 16);
            let mut raw = String::new();
            for _ in 0..count {
                if (next_u64() & 3) == 0 {
                    raw.push(((next_u64() & 0x7F) as u8) as char);
                } else {
                    raw.push_str(arg_frags[next_u64() as usize % arg_frags.len()]);
                }
            }
            if i == 0 {
                raw = "\\".repeat(4096);
            }
            let tokens = split_guest_args(&raw);
            let total_bytes: usize = tokens.iter().map(String::len).sum();
            assert!(total_bytes <= raw.len());
        }

        // Targeted unclosed-quote & trailing-backslash edge cases.
        assert_eq!(split_guest_args(r#""unclosed arg"#), vec!["unclosed arg"]);
        assert_eq!(
            split_guest_args(r"'unclosed single"),
            vec!["unclosed single"]
        );
        assert_eq!(split_guest_args(r"trailing\"), vec![r"trailing\"]);
        assert_eq!(split_guest_args(r#"\\\""#), vec![r#"\""#]);
        assert_eq!(split_guest_args(r"\\\'"), vec![r"\'"]);

        // 2. Fuzz parse_cli_with_host_options_from across valid/invalid flag permutations.
        let cli_tokens = [
            "--help",
            "-h",
            "--doctor",
            "--compat-report",
            "--demo-window",
            "--quick-test",
            "--full-test",
            "--self-test",
            "--inspect",
            "--exec",
            "--inspect-only",
            "--guest-args",
            "--host-dx",
            "--max-frames",
            "--demo-frames",
            "--width",
            "--height",
            "--present-mode",
            "--fps",
            "--capture",
            "--out",
            "--png",
            "--json",
            "--no-gpu",
            "--no-save",
            "--enable-plugins",
            "--plugins-dir",
            "--list-plugins",
            "--prewarm-manifest",
            "--prewarm-info",
            "0",
            "4294967296",
            "-1",
            "fifo",
            "invalid_mode",
            "app.exe",
            "C:\\Users\\Alice\\file.json",
            "-badpath",
            "",
        ];
        for _ in 0..1000 {
            let argc = next_u64() as usize % 8;
            let mut argv = Vec::with_capacity(argc);
            for _ in 0..argc {
                argv.push(cli_tokens[next_u64() as usize % cli_tokens.len()]);
            }
            let _ = parse_cli_with_host_options_from(&argv);
        }

        // 3. Fuzz extract_json_field_raw, format_soak_markdown_section, escape_json_str, and path scrubbing.
        let json_frags = [
            "{",
            "}",
            ":",
            ",",
            "\"",
            "recovery_cycles_completed",
            "small_tex_saved_alignment_bytes",
            "1e500",
            "NaN",
            "🦀",
            "\n",
            "\\",
        ];
        for _ in 0..600 {
            let count = 1 + (next_u64() as usize % 12);
            let mut s = String::new();
            for _ in 0..count {
                s.push_str(json_frags[next_u64() as usize % json_frags.len()]);
            }
            let _ = extract_json_field_raw(&s, "recovery_cycles_completed");
            let _ = format_soak_markdown_section(&s, Some("reports/soak.json"));
            let esc = escape_json_str(&s);
            assert!(!esc.contains('\n'));
            let rel = format_report_relative_path_with_base(
                Path::new(&s),
                Some(Path::new("/home/tester/AnotherLayer")),
            );
            assert!(!rel.contains('\\'));
        }

        assert!(
            start.elapsed().as_secs_f64() < 1.0,
            "al_run_cli_and_guest_args_fuzz_hardening exceeded 1.0s: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn quick_test_step2_completion_line_is_clear_and_ascii() {
        let pass_saved = format_quick_test_step2_completion_line(
            2,
            300,
            412.34,
            Some("reports/hardware-report.md"),
            true,
        );
        assert_eq!(
            pass_saved,
            "[2/2] PASS: 300 frames presented (GPU mean 412.3 us) - report written to reports/hardware-report.md"
        );
        assert!(!pass_saved.contains('\u{2014}'));

        let fail_nosave = format_quick_test_step2_completion_line(3, 12, 99.0, None, false);
        assert_eq!(
            fail_nosave,
            "[2/3] FAIL: 12 frames presented (GPU mean 99.0 us)"
        );
    }
}
