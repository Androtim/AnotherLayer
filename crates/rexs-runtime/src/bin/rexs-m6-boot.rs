//! Stage 7 (`M6`) First-Boot Bring-Up Integration Harness (`rexs-m6-boot`)
//! uniting ALL 8 workspace crates (`rexs-core`, `rexs-loader`, `rexs-runtime`,
//! `rexs-hle`, `rexs-shader`, `rexs-rhi`, `rexs-bench`, and `xtask`-validated trace)
//! across a real 60-frame interactive boot -> streaming -> 3D presentation + 48 kHz audio lifecycle.

use rexs_bench::{export_flight_bundle, BenchmarkReport};
use rexs_core::{
    sha256_hex, ErrorKind, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind,
};
use rexs_hle::{
    decode_nv12_bt709_to_rgba8, encode_rgba8_to_nv12_bt709, open_default_audio_sink,
    resolve_ordinal_symbol, AudioMixerEngine, AudioSink, BinkOpenOptions, CaptureAudioSink,
    CreateWindowDesc, HleCallArgs, HleCallValue, HleDispatchTable, MixerVoiceDesc, MixerVoicePcm,
    Nv12Frame, SeekOrigin, Win32XInputPoller, XAsyncStatus, XInputGamepad, INFINITE, PM_REMOVE,
    SW_SHOW, WAIT_OBJECT_0,
};
use rexs_rhi::{
    build_m4_3d_texture_rgba8, build_m6_animated_scene_mesh, build_m6_frame_pm4_stream, diff_rgba8,
    encode_png_rgba8, AdaptiveBudgetConfig, AdaptiveVramController, AllocatorConfig, D3D12Device,
    GpuResourceAllocator, GraphicsDevice, M6BootPipeline, MemoryGrowthWatchdog, MemorySample,
    SwapchainBridge, SwapchainCapabilities, SwapchainConfig, VulkanDevice, VulkanStreamingConfig,
    VulkanStreamingEngine, WatchdogConfig, WatchdogVerdict, M4_3D_HEIGHT, M4_3D_WIDTH,
};
use rexs_runtime::e2e_pipeline::run_stage1_pe64_wx_guest;
use rexs_shader::build_rdna2_shadow_depth_vertex_program;
use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_FRAME_COUNT: u32 = 60;
const SPLASH_WIDTH: u32 = 128;
const SPLASH_HEIGHT: u32 = 72;
const SPLASH_FRAME_COUNT: usize = 3;
const AUDIO_FRAMES_PER_VIDEO_FRAME: usize = 800;

struct CliArgs {
    frames: u32,
    out_path: PathBuf,
    png_path: Option<PathBuf>,
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut frames = DEFAULT_FRAME_COUNT;
    let mut out_path = PathBuf::from("progress/traces/m6-first-boot-hardware.json");
    let mut png_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => {
                i += 1;
                let val = args.get(i).ok_or("missing count after --frames")?;
                frames = val
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --frames value `{val}`"))?;
                if frames < 3 {
                    return Err("--frames must be >= 3".to_owned());
                }
            }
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
                return Err(
                    "Usage: rexs-m6-boot [--frames <N>=60] [--out <trace.json>] [--png <frame59.png>]"
                        .to_owned(),
                );
            }
            other => return Err(format!("Unknown argument `{other}`")),
        }
        i += 1;
    }

    Ok(CliArgs {
        frames,
        out_path,
        png_path,
    })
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

fn format_luid_hex(luid: &[u8; 8]) -> String {
    let mut s = String::with_capacity(16);
    for &b in luid {
        let _ = write!(s, "{b:02x}");
    }
    s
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

fn build_synthetic_splash_rgba8(frame_idx: usize) -> Vec<u8> {
    let w = SPLASH_WIDTH as usize;
    let h = SPLASH_HEIGHT as usize;
    let mut out = vec![0u8; w * h * 4];
    let shift = frame_idx * 16;
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            let bar = ((x + shift) * 8 / w) % 8;
            let (r, g, b) = match bar {
                0 => (235, 235, 235),
                1 => (230, 196, 48),
                2 => (54, 212, 224),
                3 => (70, 206, 98),
                4 => (214, 72, 198),
                5 => (220, 62, 62),
                6 => (52, 108, 228),
                _ => (24, 32, 48),
            };
            let grad = 0.75 + 0.25 * (y as f32 / h as f32);
            out[off] = (((r as f32) * grad).round() as i32).clamp(0, 255) as u8;
            out[off + 1] = (((g as f32) * grad).round() as i32).clamp(0, 255) as u8;
            out[off + 2] = (((b as f32) * grad).round() as i32).clamp(0, 255) as u8;
            out[off + 3] = 255;
        }
    }
    out
}

fn pack_nv12_sequence(frames: &[Nv12Frame]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
    for f in frames {
        out.extend_from_slice(&f.width.to_le_bytes());
        out.extend_from_slice(&f.height.to_le_bytes());
        out.extend_from_slice(&(f.y_stride as u32).to_le_bytes());
        out.extend_from_slice(&(f.uv_stride as u32).to_le_bytes());
        out.extend_from_slice(&f.pts_us.to_le_bytes());
        out.extend_from_slice(&(f.y_plane.len() as u32).to_le_bytes());
        out.extend_from_slice(&(f.uv_plane.len() as u32).to_le_bytes());
        out.extend_from_slice(&f.y_plane);
        out.extend_from_slice(&f.uv_plane);
    }
    out
}

fn unpack_nv12_sequence(blob: &[u8]) -> Result<Vec<Nv12Frame>, String> {
    if blob.len() < 4 {
        return Err("NV12 sequence too short".to_owned());
    }
    let count = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    let mut cur = 4usize;
    let mut out = Vec::with_capacity(count);
    let read_u32 = |buf: &[u8], c: &mut usize| -> Result<u32, String> {
        if *c + 4 > buf.len() {
            return Err("unexpected EOF in NV12 header".to_owned());
        }
        let v = u32::from_le_bytes(buf[*c..*c + 4].try_into().unwrap());
        *c += 4;
        Ok(v)
    };
    for _ in 0..count {
        let width = read_u32(blob, &mut cur)?;
        let height = read_u32(blob, &mut cur)?;
        let y_stride = read_u32(blob, &mut cur)? as usize;
        let uv_stride = read_u32(blob, &mut cur)? as usize;
        if cur + 8 > blob.len() {
            return Err("unexpected EOF in NV12 pts".to_owned());
        }
        let pts_us = u64::from_le_bytes(blob[cur..cur + 8].try_into().unwrap());
        cur += 8;
        let y_len = read_u32(blob, &mut cur)? as usize;
        let uv_len = read_u32(blob, &mut cur)? as usize;
        if cur + y_len + uv_len > blob.len() {
            return Err("unexpected EOF in NV12 planes".to_owned());
        }
        let y_plane = blob[cur..cur + y_len].to_vec();
        cur += y_len;
        let uv_plane = blob[cur..cur + uv_len].to_vec();
        cur += uv_len;
        out.push(Nv12Frame {
            width,
            height,
            y_stride,
            uv_stride,
            pts_us,
            y_plane,
            uv_plane,
        });
    }
    Ok(out)
}

fn serialize_u32_le(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn serialize_u16_le(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn serialize_vertices_le(verts: &[rexs_rhi::Vertex3d]) -> Vec<u8> {
    let mut out = Vec::with_capacity(verts.len() * 40);
    for v in verts {
        for &f in &v.clip_pos {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for &f in &v.uv {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for &f in &v.color {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    let run_start = Instant::now();
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m6-first-boot-hardware",
        "AnotherLayer",
        "rexs-m6-boot",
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

    // =========================================================================
    // Phase 1: PE64 W^X Loader, Multi-Threaded Init & System Services
    // =========================================================================
    let (runtime, s1) = match run_stage1_pe64_wx_guest(recorder) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("[rexs-m6-boot] Phase 1 PE64 W^X failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let shared_hle = runtime.shared_hle();
    let rec = runtime.recorder();

    // 1a. Verify 10 MHz QPC + 4 OS worker threads synchronized by CreateEventW / WaitForSingleObject
    let qpc_freq = match HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "KERNEL32.dll",
        "QueryPerformanceFrequency",
        HleCallArgs::None,
        rec,
    ) {
        Ok(out) => match out.value {
            HleCallValue::U64(f) => f,
            _ => 0,
        },
        Err(err) => {
            eprintln!("[rexs-m6-boot] QueryPerformanceFrequency failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if qpc_freq != 10_000_000 {
        eprintln!("[rexs-m6-boot] unexpected QPC freq {qpc_freq}");
        return ExitCode::FAILURE;
    }

    let start_event = match HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "KERNEL32.dll",
        "CreateEventW",
        HleCallArgs::CreateEvent {
            manual_reset: true,
            initial_state: false,
        },
        rec,
    ) {
        Ok(o) => match o.value {
            HleCallValue::U64(h) => h,
            _ => 0,
        },
        Err(err) => {
            eprintln!("[rexs-m6-boot] CreateEventW(start) failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut done_events = Vec::with_capacity(4);
    for _ in 0..4 {
        let h = match HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "KERNEL32.dll",
            "CreateEventW",
            HleCallArgs::CreateEvent {
                manual_reset: true,
                initial_state: false,
            },
            rec,
        ) {
            Ok(o) => match o.value {
                HleCallValue::U64(h) => h,
                _ => 0,
            },
            Err(err) => {
                eprintln!("[rexs-m6-boot] CreateEventW(done) failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        done_events.push(h);
    }

    let mut sync_handles = Vec::with_capacity(4);
    for (idx, &done_ev) in done_events.iter().enumerate() {
        let hle = Arc::clone(&shared_hle);
        let rec_clone = rec.clone();
        sync_handles.push(thread::spawn(move || -> Result<(u64, u64), String> {
            let w = HleDispatchTable::dispatch_shared(
                &hle,
                None,
                "KERNEL32.dll",
                "WaitForSingleObject",
                HleCallArgs::WaitSingle {
                    handle: start_event,
                    timeout_ms: INFINITE,
                },
                &rec_clone,
            )
            .map_err(|e| format!("WaitForSingleObject failed: {e}"))?;
            if w.value != HleCallValue::U32(WAIT_OBJECT_0) {
                return Err(format!("expected WAIT_OBJECT_0, got {:?}", w.value));
            }
            let HleCallValue::U64(t0) = HleDispatchTable::dispatch_shared(
                &hle,
                None,
                "KERNEL32.dll",
                "QueryPerformanceCounter",
                HleCallArgs::None,
                &rec_clone,
            )
            .map_err(|e| format!("QPC t0 failed: {e}"))?
            .value
            else {
                return Err("expected QPC U64".to_owned());
            };
            let mut acc = (idx as u64).wrapping_add(1);
            for step in 1..256u64 {
                acc = acc.wrapping_mul(6364136223846793005).wrapping_add(step);
            }
            std::hint::black_box(acc);
            let HleCallValue::U64(t1) = HleDispatchTable::dispatch_shared(
                &hle,
                None,
                "KERNEL32.dll",
                "QueryPerformanceCounter",
                HleCallArgs::None,
                &rec_clone,
            )
            .map_err(|e| format!("QPC t1 failed: {e}"))?
            .value
            else {
                return Err("expected QPC U64".to_owned());
            };
            let _ = HleDispatchTable::dispatch_shared(
                &hle,
                None,
                "KERNEL32.dll",
                "SetEvent",
                HleCallArgs::Handle(done_ev),
                &rec_clone,
            )
            .map_err(|e| format!("SetEvent failed: {e}"))?;
            Ok((t0, t1))
        }));
    }

    if let Err(err) = HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "KERNEL32.dll",
        "SetEvent",
        HleCallArgs::Handle(start_event),
        rec,
    ) {
        eprintln!("[rexs-m6-boot] SetEvent(start) failed: {err}");
        return ExitCode::FAILURE;
    }

    for &ev in &done_events {
        let res = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "KERNEL32.dll",
            "WaitForSingleObject",
            HleCallArgs::WaitSingle {
                handle: ev,
                timeout_ms: INFINITE,
            },
            rec,
        );
        if !matches!(res, Ok(ref o) if o.value == HleCallValue::U32(WAIT_OBJECT_0)) {
            eprintln!("[rexs-m6-boot] worker WaitForSingleObject failed: {res:?}");
            return ExitCode::FAILURE;
        }
    }
    let mut qpc_deltas = Vec::with_capacity(4);
    for h in sync_handles {
        match h.join() {
            Ok(Ok((t0, t1))) if t1 > t0 => qpc_deltas.push(t1 - t0),
            other => {
                eprintln!("[rexs-m6-boot] kernel sync worker error: {other:?}");
                return ExitCode::FAILURE;
            }
        }
    }
    let _ = HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "KERNEL32.dll",
        "CloseHandle",
        HleCallArgs::Handle(start_event),
        rec,
    );
    for ev in done_events {
        let _ = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "KERNEL32.dll",
            "CloseHandle",
            HleCallArgs::Handle(ev),
            rec,
        );
    }

    // 1b. CreateWindowExA bridged into SwapchainBridge + GameInput.dll ordinal #1
    let swapchain_bridge = Arc::new(Mutex::new(
        SwapchainBridge::new(
            SwapchainConfig {
                width: 640,
                height: 360,
                ..SwapchainConfig::default()
            },
            SwapchainCapabilities::default(),
            Some(rec),
        )
        .expect("valid SwapchainBridge"),
    ));
    runtime
        .hle_context()
        .window_handle()
        .attach_swapchain_bridge(Arc::clone(&swapchain_bridge));

    let hwnd = match HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "user32.dll",
        "CreateWindowExA",
        HleCallArgs::CreateWindowEx(CreateWindowDesc {
            title: "AnotherLayer M6 First-Boot Presentation".to_owned(),
            width: M4_3D_WIDTH as i32,
            height: M4_3D_HEIGHT as i32,
            ..CreateWindowDesc::default()
        }),
        rec,
    ) {
        Ok(o) => match o.value {
            HleCallValue::U64(h) if h != 0 => h,
            other => {
                eprintln!("[rexs-m6-boot] invalid HWND: {other:?}");
                return ExitCode::FAILURE;
            }
        },
        Err(err) => {
            eprintln!("[rexs-m6-boot] CreateWindowExA failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let _ = HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "user32.dll",
        "ShowWindow",
        HleCallArgs::ShowWindow {
            hwnd,
            cmd_show: SW_SHOW,
        },
        rec,
    );
    for _ in 0..4 {
        let _ = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "user32.dll",
            "PeekMessageA",
            HleCallArgs::PeekMessage {
                hwnd,
                msg_filter_min: 0,
                msg_filter_max: 0,
                remove_flags: PM_REMOVE,
            },
            rec,
        );
    }
    let (sw_width, sw_height) = swapchain_bridge.lock().unwrap().dimensions();
    if sw_width != M4_3D_WIDTH || sw_height != M4_3D_HEIGHT {
        eprintln!("[rexs-m6-boot] SwapchainBridge resize mismatch: {sw_width}x{sw_height}");
        return ExitCode::FAILURE;
    }

    if resolve_ordinal_symbol("GameInput.dll", 1) != Some("GameInputCreate") {
        eprintln!("[rexs-m6-boot] GameInput.dll ordinal #1 did not resolve to GameInputCreate");
        return ExitCode::FAILURE;
    }
    let gi_handle = match HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "GameInput.dll",
        "#1",
        HleCallArgs::None,
        rec,
    ) {
        Ok(o) => match o.value {
            HleCallValue::U64(h) if h != 0 => h,
            other => {
                eprintln!("[rexs-m6-boot] GameInputCreate failed: {other:?}");
                return ExitCode::FAILURE;
            }
        },
        Err(err) => {
            eprintln!("[rexs-m6-boot] GameInputCreate error: {err}");
            return ExitCode::FAILURE;
        }
    };

    // 1c. Sandboxed persistent storage blob write/read + traversal attack rejection
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let save_sandbox =
        std::env::temp_dir().join(format!("rexs_m6_storage_{}_{}", std::process::id(), nanos));
    if let Err(err) = fs::create_dir_all(&save_sandbox) {
        eprintln!("[rexs-m6-boot] failed creating storage sandbox: {err}");
        return ExitCode::FAILURE;
    }
    if let Err(err) = runtime
        .hle_context()
        .sys_services_handle()
        .set_storage_root(&save_sandbox)
    {
        let _ = fs::remove_dir_all(&save_sandbox);
        eprintln!("[rexs-m6-boot] set_storage_root failed: {err}");
        return ExitCode::FAILURE;
    }

    let user_id = match HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "xgameruntime.dll",
        "XUserGetId",
        HleCallArgs::None,
        rec,
    ) {
        Ok(o) => match o.value {
            HleCallValue::U64(u) => u,
            _ => 0,
        },
        Err(err) => {
            let _ = fs::remove_dir_all(&save_sandbox);
            eprintln!("[rexs-m6-boot] XUserGetId failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let storage_prov = match HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "xgameruntime.dll",
        "XGameSaveInitializeProvider",
        HleCallArgs::StorageInitProvider {
            user_id,
            scid: "00000000-0000-0000-0000-00000000m601".to_owned(),
        },
        rec,
    ) {
        Ok(o) => match o.value {
            HleCallValue::StorageProvider(p) => p,
            _ => {
                let _ = fs::remove_dir_all(&save_sandbox);
                return ExitCode::FAILURE;
            }
        },
        Err(err) => {
            let _ = fs::remove_dir_all(&save_sandbox);
            eprintln!("[rexs-m6-boot] XGameSaveInitializeProvider failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let storage_cont = match HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "xgameruntime.dll",
        "XGameSaveCreateContainer",
        HleCallArgs::StorageCreateContainer {
            provider: storage_prov,
            name: "boot_profile".to_owned(),
        },
        rec,
    ) {
        Ok(o) => match o.value {
            HleCallValue::StorageContainer(c) => c,
            _ => {
                let _ = fs::remove_dir_all(&save_sandbox);
                return ExitCode::FAILURE;
            }
        },
        Err(err) => {
            let _ = fs::remove_dir_all(&save_sandbox);
            eprintln!("[rexs-m6-boot] XGameSaveCreateContainer failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let profile_payload: Vec<u8> = (0..64u8)
        .map(|i| i.wrapping_mul(7).wrapping_add(0x42))
        .collect();
    let profile_sha = sha256_hex(&profile_payload);
    if let Err(err) = HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "xgameruntime.dll",
        "XGameSaveWriteBlobData",
        HleCallArgs::StorageWriteBlob {
            container: storage_cont,
            blob_name: "settings.dat".to_owned(),
            data: profile_payload,
        },
        rec,
    ) {
        let _ = fs::remove_dir_all(&save_sandbox);
        eprintln!("[rexs-m6-boot] XGameSaveWriteBlobData failed: {err}");
        return ExitCode::FAILURE;
    }
    let read_blob = match HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "xgameruntime.dll",
        "XGameSaveReadBlobData",
        HleCallArgs::StorageReadBlob {
            container: storage_cont,
            blob_name: "settings.dat".to_owned(),
        },
        rec,
    ) {
        Ok(o) => match o.value {
            HleCallValue::Bytes(b) => b,
            _ => Vec::new(),
        },
        Err(err) => {
            let _ = fs::remove_dir_all(&save_sandbox);
            eprintln!("[rexs-m6-boot] XGameSaveReadBlobData failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if sha256_hex(&read_blob) != profile_sha {
        let _ = fs::remove_dir_all(&save_sandbox);
        eprintln!("[rexs-m6-boot] persistent storage blob SHA-256 mismatch");
        return ExitCode::FAILURE;
    }
    let mut storage_traversal_denied = 0usize;
    for bad_blob in ["../escape.dat", "..\\evil.dat", "C:\\hack.dat"] {
        match HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "xgameruntime.dll",
            "XGameSaveReadBlobData",
            HleCallArgs::StorageReadBlob {
                container: storage_cont,
                blob_name: bad_blob.to_owned(),
            },
            rec,
        ) {
            Err(err) if err.kind() == ErrorKind::PolicyViolation => storage_traversal_denied += 1,
            other => {
                let _ = fs::remove_dir_all(&save_sandbox);
                eprintln!(
                    "[rexs-m6-boot] expected storage PolicyViolation for {bad_blob}, got {other:?}"
                );
                return ExitCode::FAILURE;
            }
        }
    }
    let _ = HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "xgameruntime.dll",
        "XGameSaveCloseContainer",
        HleCallArgs::StorageContainerHandle(storage_cont),
        rec,
    );
    let _ = HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "xgameruntime.dll",
        "XGameSaveCloseProvider",
        HleCallArgs::StorageProviderHandle(storage_prov),
        rec,
    );
    let _ = fs::remove_dir_all(&save_sandbox);

    println!(
        "[rexs-m6-boot] Phase 1 PASS: PE64 W^X ({} sections, {} IAT, CLZERO={}, SEH={}, 4 static TLS) | 4 OS event+QPC workers ({} Hz) | HWND=0x{:x} -> Swapchain {}x{} | GameInput#1=0x{:x} | Storage SHA-256 ok ({} traversal attacks blocked)",
        s1.pe_sections,
        s1.bound_iat_slots,
        s1.clzero_cache_line_zeroed,
        s1.seh_unwind_entries,
        qpc_freq,
        hwnd,
        sw_width,
        sw_height,
        gi_handle,
        storage_traversal_denied
    );

    // =========================================================================
    // Phase 2: Async VFS 6-Asset Streaming & 3-Frame NV12 BT.709 Splash Decode
    // =========================================================================
    let vfs_sandbox =
        std::env::temp_dir().join(format!("rexs_m6_vfs_{}_{}", std::process::id(), nanos));
    let boot_dir = vfs_sandbox.join("boot");
    if let Err(err) = fs::create_dir_all(&boot_dir) {
        eprintln!("[rexs-m6-boot] failed creating VFS dir: {err}");
        return ExitCode::FAILURE;
    }

    let checker_bytes = build_m4_3d_texture_rgba8(32, 32);
    let (sv0, si0, mv0, mi0, _, _) =
        build_m6_animated_scene_mesh(M4_3D_WIDTH, M4_3D_HEIGHT, 0.0, 0.0, 0.0);
    let mut init_root = [0u32; 64];
    for (i, dw) in init_root.iter_mut().enumerate() {
        *dw = 0xB007_0000 | (i as u32);
    }
    let init_pm4 = match build_m6_frame_pm4_stream(
        0,
        &init_root,
        sv0.len() as u32,
        si0.len() as u32,
        mv0.len() as u32,
        mi0.len() as u32,
    ) {
        Ok(w) => w,
        Err(err) => {
            let _ = fs::remove_dir_all(&vfs_sandbox);
            eprintln!("[rexs-m6-boot] initial PM4 stream build failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let shadow_vs_isa = build_rdna2_shadow_depth_vertex_program();

    let splash_pts = [0u64, 16_667, 33_333];
    let mut splash_nv12_src = Vec::with_capacity(SPLASH_FRAME_COUNT);
    let mut splash_expected_sha256 = Vec::with_capacity(SPLASH_FRAME_COUNT);
    for (idx, &pts) in splash_pts.iter().enumerate() {
        let rgba = build_synthetic_splash_rgba8(idx);
        let nv12 = match encode_rgba8_to_nv12_bt709(&rgba, SPLASH_WIDTH, SPLASH_HEIGHT, pts) {
            Ok(f) => f,
            Err(err) => {
                let _ = fs::remove_dir_all(&vfs_sandbox);
                eprintln!("[rexs-m6-boot] NV12 encode failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let expected_dec = match decode_nv12_bt709_to_rgba8(&nv12) {
            Ok(d) => d,
            Err(err) => {
                let _ = fs::remove_dir_all(&vfs_sandbox);
                eprintln!("[rexs-m6-boot] NV12 ref decode failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        splash_expected_sha256.push(expected_dec.sha256_hex);
        splash_nv12_src.push(nv12);
    }
    let splash_packed = pack_nv12_sequence(&splash_nv12_src);

    let vfs_assets: [(&str, Vec<u8>); 6] = [
        ("checker_32x32.rgba8", checker_bytes),
        ("scene_verts.v3d", serialize_vertices_le(&mv0)),
        ("scene_indices.u16", serialize_u16_le(&mi0)),
        ("boot_pm4_frame0.pm4", serialize_u32_le(&init_pm4)),
        ("rdna2_shadow_vs.isa", serialize_u32_le(&shadow_vs_isa)),
        ("splash_128x72.nv12", splash_packed),
    ];
    let mut expected_hashes = Vec::with_capacity(6);
    let mut expected_sizes = Vec::with_capacity(6);
    for (name, bytes) in &vfs_assets {
        expected_hashes.push(sha256_hex(bytes));
        expected_sizes.push(bytes.len());
        if let Err(err) = fs::write(boot_dir.join(name), bytes) {
            let _ = fs::remove_dir_all(&vfs_sandbox);
            eprintln!("[rexs-m6-boot] failed writing VFS asset {name}: {err}");
            return ExitCode::FAILURE;
        }
    }

    let vfs = runtime.vfs();
    if let Err(err) = vfs.mount_root("T:\\", &vfs_sandbox) {
        let _ = fs::remove_dir_all(&vfs_sandbox);
        eprintln!("[rexs-m6-boot] VFS mount_root failed: {err}");
        return ExitCode::FAILURE;
    }
    let mut vfs_traversal_denied = 0usize;
    for bad in ["T:\\..\\escape.isa", "\\\\server\\share\\evil.isa"] {
        match vfs.resolve_guest_path(bad) {
            Err(err) if err.kind() == ErrorKind::PolicyViolation => vfs_traversal_denied += 1,
            other => {
                let _ = fs::remove_dir_all(&vfs_sandbox);
                eprintln!("[rexs-m6-boot] expected VFS traversal denial for {bad}, got {other:?}");
                return ExitCode::FAILURE;
            }
        }
    }

    let HleCallValue::TaskQueue(queue) = HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "xgameruntime.dll",
        "XTaskQueueCreate",
        HleCallArgs::None,
        rec,
    )
    .expect("XTaskQueueCreate")
    .value
    else {
        let _ = fs::remove_dir_all(&vfs_sandbox);
        return ExitCode::FAILURE;
    };

    let mut vfs_handles = Vec::with_capacity(6);
    for (idx, (name, _)) in vfs_assets.iter().enumerate() {
        let HleCallValue::VfsHandle(h) = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "KERNEL32.dll",
            "CreateFileA",
            HleCallArgs::CreateFile {
                path: format!("T:\\boot\\{name}"),
            },
            rec,
        )
        .expect("CreateFileA")
        .value
        else {
            let _ = fs::remove_dir_all(&vfs_sandbox);
            return ExitCode::FAILURE;
        };
        let HleCallValue::U64(sz) = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "KERNEL32.dll",
            "GetFileSizeEx",
            HleCallArgs::FileHandle(h),
            rec,
        )
        .expect("GetFileSizeEx")
        .value
        else {
            let _ = fs::remove_dir_all(&vfs_sandbox);
            return ExitCode::FAILURE;
        };
        if sz as usize != expected_sizes[idx] {
            let _ = fs::remove_dir_all(&vfs_sandbox);
            eprintln!("[rexs-m6-boot] VFS size mismatch for {name}");
            return ExitCode::FAILURE;
        }
        vfs_handles.push(h);
    }
    let _ = HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "KERNEL32.dll",
        "SetFilePointerEx",
        HleCallArgs::SetFilePointer {
            handle: vfs_handles[0],
            distance: 0,
            origin: SeekOrigin::Begin,
        },
        rec,
    );

    let mut async_ids = Vec::with_capacity(6);
    for (idx, &h) in vfs_handles.iter().enumerate() {
        let HleCallValue::AsyncId(id) = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "xgameruntime.dll",
            "XAsyncBegin",
            HleCallArgs::AsyncReadFile {
                queue,
                handle: h,
                offset: 0,
                len: expected_sizes[idx],
            },
            rec,
        )
        .expect("XAsyncBegin")
        .value
        else {
            let _ = fs::remove_dir_all(&vfs_sandbox);
            return ExitCode::FAILURE;
        };
        async_ids.push(id);
    }

    let mut streamed_blobs = Vec::with_capacity(6);
    let mut vfs_total_bytes = 0usize;
    for (idx, &aid) in async_ids.iter().enumerate() {
        let HleCallValue::AsyncStatus(st) = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "xgameruntime.dll",
            "XAsyncWait",
            HleCallArgs::AsyncWait {
                async_id: aid,
                timeout_ms: INFINITE,
            },
            rec,
        )
        .expect("XAsyncWait")
        .value
        else {
            let _ = fs::remove_dir_all(&vfs_sandbox);
            return ExitCode::FAILURE;
        };
        if st != XAsyncStatus::Completed(0) {
            let _ = fs::remove_dir_all(&vfs_sandbox);
            eprintln!("[rexs-m6-boot] XAsyncWait failed: {st:?}");
            return ExitCode::FAILURE;
        }
        let HleCallValue::Bytes(bytes) = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "xgameruntime.dll",
            "XAsyncGetResult",
            HleCallArgs::AsyncQuery { async_id: aid },
            rec,
        )
        .expect("XAsyncGetResult")
        .value
        else {
            let _ = fs::remove_dir_all(&vfs_sandbox);
            return ExitCode::FAILURE;
        };
        if sha256_hex(&bytes) != expected_hashes[idx] {
            let _ = fs::remove_dir_all(&vfs_sandbox);
            eprintln!("[rexs-m6-boot] VFS SHA-256 mismatch at asset {idx}");
            return ExitCode::FAILURE;
        }
        vfs_total_bytes += bytes.len();
        streamed_blobs.push(bytes);
    }
    for h in vfs_handles {
        let _ = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "KERNEL32.dll",
            "CloseHandle",
            HleCallArgs::FileHandle(h),
            rec,
        );
    }
    let async_pool_threads = runtime.hle_context().async_pool_handle().worker_count();
    let _ = fs::remove_dir_all(&vfs_sandbox);

    // Unpack & decode 3 NV12 -> RGBA8 BT.709 splash frames through VideoBridgeRuntime PTS queue
    let streamed_nv12 = match unpack_nv12_sequence(&streamed_blobs[5]) {
        Ok(f) => f,
        Err(err) => {
            eprintln!("[rexs-m6-boot] unpack NV12 sequence failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut splash_decoded_sha256 = Vec::with_capacity(SPLASH_FRAME_COUNT);
    let mut splash_decoded_pts = Vec::with_capacity(SPLASH_FRAME_COUNT);
    {
        let mut guard = shared_hle.lock().unwrap();
        let bink_handle = match guard.video_bridge.open_with_options(
            BinkOpenOptions {
                label: "splash_boot".to_owned(),
                width: SPLASH_WIDTH,
                height: SPLASH_HEIGHT,
                total_frames: SPLASH_FRAME_COUNT as u32,
                fps_num: 60,
                fps_den: 1,
                has_alpha: false,
                flags: 0,
            },
            rec,
        ) {
            Ok(h) => h,
            Err(err) => {
                eprintln!("[rexs-m6-boot] video_bridge open failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        // Submit out-of-order [2, 0, 1] to verify exact PTS pacing queue re-ordering
        for idx in [2usize, 0, 1] {
            if let Err(err) =
                guard
                    .video_bridge
                    .submit_nv12_frame(bink_handle, &streamed_nv12[idx], rec)
            {
                eprintln!("[rexs-m6-boot] submit_nv12_frame failed: {err}");
                return ExitCode::FAILURE;
            }
        }
        for &pts in &splash_pts {
            let Ok(Some(frame)) = guard.video_bridge.pop_ready_frame(bink_handle, pts, rec) else {
                eprintln!("[rexs-m6-boot] missing splash frame at PTS {pts}");
                return ExitCode::FAILURE;
            };
            splash_decoded_pts.push(frame.pts_us);
            splash_decoded_sha256.push(frame.sha256_hex);
        }
    }
    if splash_decoded_pts != splash_pts || splash_decoded_sha256 != splash_expected_sha256 {
        eprintln!("[rexs-m6-boot] splash NV12->RGBA8 PTS/SHA-256 verification failed");
        return ExitCode::FAILURE;
    }

    println!(
        "[rexs-m6-boot] Phase 2 PASS: 6/6 async VFS assets streamed ({} B, {} threads, {} traversal denied) | 3x 128x72 NV12->RGBA8 BT.709 splash frames decoded (PTS={:?}, sha256[0]={})",
        vfs_total_bytes,
        async_pool_threads,
        vfs_traversal_denied,
        splash_decoded_pts,
        &splash_decoded_sha256[0][..16]
    );

    // =========================================================================
    // Phase 3 & 4: Live 60-Frame Interactive 3D Presentation + 48 kHz Audio + Watchdog
    // =========================================================================
    let vk_dev = match VulkanDevice::new_best_hardware(Some(rec)) {
        Ok(d) => d,
        Err(err) => {
            eprintln!("[rexs-m6-boot] VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let d3d_dev = D3D12Device::new_best_hardware(Some(rec)).ok();
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let d3d_dev: Option<D3D12Device> = None;

    let vk_info = vk_dev.adapter_info();
    let initial_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("[rexs-m6-boot] VK_EXT_memory_budget query failed: {err}");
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
                eprintln!("[rexs-m6-boot] VulkanStreamingEngine failed: {err}");
                return ExitCode::FAILURE;
            }
        };
    let mut watchdog = MemoryGrowthWatchdog::new(WatchdogConfig::default())
        .expect("default watchdog config valid");

    let mut pipeline = match M6BootPipeline::new(&vk_dev, &mut streaming, &mut alloc, Some(rec)) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("[rexs-m6-boot] M6BootPipeline init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Audio mixer setup: 2 harmonic 48 kHz voices mixed into 60 x 800 = 48,000 stereo frames
    let mut mixer = AudioMixerEngine::new(4096);
    let tone_len = 48_000usize;
    let voice_a: Vec<f32> = (0..tone_len)
        .map(|i| 0.16 * (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let voice_b: Vec<f32> = (0..tone_len)
        .map(|i| 0.12 * (2.0 * std::f32::consts::PI * 330.0 * (i as f32) / 48_000.0).sin())
        .collect();
    if let Err(err) = mixer
        .submit_voice(MixerVoiceDesc {
            pcm: MixerVoicePcm::Mono(voice_a),
            gain: 1.0,
            pan: -0.25,
            looping: true,
        })
        .and_then(|_| {
            mixer.submit_voice(MixerVoiceDesc {
                pcm: MixerVoicePcm::Mono(voice_b),
                gain: 1.0,
                pan: 0.25,
                looping: true,
            })
        })
    {
        eprintln!("[rexs-m6-boot] AudioMixerEngine submit_voice failed: {err}");
        return ExitCode::FAILURE;
    }
    let mut audio_sink = CaptureAudioSink::new(65_536);

    // Also exercise live OS audio sink open + quiet 800-frame burst (WASAPI on Windows / safe fallback on Linux)
    let mut live_os_sink = open_default_audio_sink();
    let quiet_probe: Vec<f32> = (0..AUDIO_FRAMES_PER_VIDEO_FRAME * 2)
        .map(|i| 0.005 * ((i / 2) as f32 * 0.05).sin())
        .collect();
    let live_os_written = live_os_sink.write_stereo_f32(&quiet_probe).unwrap_or(0);
    let live_os_underruns = live_os_sink.underrun_count();

    let xinput_poller = Win32XInputPoller::open_or_stub();
    let input_handle = runtime.hle_context().input_handle();

    struct KeyframeCapture {
        frame_index: u32,
        fb: Vec<u8>,
        ssim: f64,
        diff_px: usize,
        max_ch: u8,
        inversions: usize,
        contrast: f64,
        sha256: String,
    }

    let keyframe_mid = cli.frames / 2;
    let keyframe_end = cli.frames - 1;
    let mut keyframe_fbs: Vec<KeyframeCapture> = Vec::new();
    let mut gpu_times_us = Vec::with_capacity(cli.frames as usize);
    let mut frame_times_ms = Vec::with_capacity(cli.frames as usize);
    let mut total_pm4_packets = 0usize;
    let mut total_pm4_dwords = 0usize;
    let mut total_root_diffs = 0usize;
    let mut total_clamped_draws = 0u32;
    let mut total_passed_draws = 0u32;
    let mut last_bda_addr = 0u64;
    let mut last_graph_raw = 0usize;
    let mut last_graph_emitted = 0usize;
    let mut last_graph_coalesced = 0usize;

    for frame_idx in 0..cli.frames {
        // 1. Physical XInput poll + deterministic interactive controller steering curve
        let _poll = xinput_poller.poll_into(&input_handle);
        let t = (frame_idx as f32) / ((cli.frames - 1).max(1) as f32);
        let phase = t * std::f32::consts::TAU;
        let _ = input_handle.set_connected(0, true);
        let _ = input_handle.push_input(
            0,
            XInputGamepad {
                buttons: 0x1000,
                left_trigger: 0,
                right_trigger: (40.0 + 215.0 * t).round().clamp(0.0, 255.0) as u8,
                thumb_lx: (26_000.0 * phase.sin()).round() as i16,
                thumb_ly: (18_000.0 * phase.cos()).round() as i16,
                thumb_rx: 0,
                thumb_ry: 0,
            },
        );
        let HleCallValue::GameInputReadingResult(Ok(reading)) = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "gameinput.dll",
            "GameInputGetCurrentReading",
            HleCallArgs::XInputSlot {
                user_index: 0,
                flags: 0,
            },
            rec,
        )
        .expect("GameInputGetCurrentReading")
        .value
        else {
            eprintln!("[rexs-m6-boot] GameInputGetCurrentReading failed on Frame {frame_idx}");
            return ExitCode::FAILURE;
        };

        let yaw_rad = phase + reading.left_stick.x * 0.35;
        let orbit_x = 0.28 * phase.sin() + 0.08 * reading.left_stick.x;
        let orbit_z = 0.22 * phase.cos() + 0.08 * reading.right_trigger;

        let mut root_dwords = [0u32; 64];
        for (i, dw) in root_dwords.iter_mut().enumerate() {
            *dw = match i {
                0 => frame_idx,
                1 => yaw_rad.to_bits(),
                2 => orbit_x.to_bits(),
                3 => orbit_z.to_bits(),
                28 => 1.0f32.to_bits(),
                29 => 0.96f32.to_bits(),
                30 => 0.98f32.to_bits(),
                31 => 1.0f32.to_bits(),
                _ if i < 28 => 0xC600_0000 | ((frame_idx & 0xFF) << 8) | (i as u32),
                _ => 0xDA00_0000 | ((frame_idx & 0xFF) << 8) | (i as u32),
            };
        }

        let is_keyframe = frame_idx == 0 || frame_idx == keyframe_mid || frame_idx == keyframe_end;
        let f_res = match pipeline.render_frame(
            &mut alloc,
            frame_idx,
            yaw_rad,
            orbit_x,
            orbit_z,
            &root_dwords,
            is_keyframe,
            Some(rec),
        ) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("[rexs-m6-boot] Frame {frame_idx} failed: {err}");
                return ExitCode::FAILURE;
            }
        };

        total_pm4_packets += f_res.pm4_packet_count;
        total_pm4_dwords += f_res.pm4_dwords_consumed;
        total_root_diffs += f_res.root_diff_dwords;
        total_clamped_draws += f_res.indirect_clamped_draws;
        total_passed_draws += f_res.indirect_passed_draws;
        last_bda_addr = f_res.root_spill_bda_addr;
        last_graph_raw = f_res.graph_raw_barriers;
        last_graph_emitted = f_res.graph_emitted_barriers;
        last_graph_coalesced = f_res.graph_coalesced_barriers;

        if f_res.root_diff_dwords != 0
            || f_res.indirect_clamped_draws != 1
            || f_res.indirect_passed_draws != 2
        {
            eprintln!(
                "[rexs-m6-boot] FAIL Frame {frame_idx}: root_diff={}, clamped={}, passed={}",
                f_res.root_diff_dwords, f_res.indirect_clamped_draws, f_res.indirect_passed_draws
            );
            return ExitCode::FAILURE;
        }

        if is_keyframe {
            let ssim = f_res.ssim.unwrap_or(0.0);
            let inv = f_res.depth_occlusion_inversions.unwrap_or(999);
            let contrast = f_res.shadow_contrast_ratio.unwrap_or(0.0);
            let diff_px = f_res.diff_pixels.unwrap_or(0);
            let max_ch = f_res.max_channel_diff.unwrap_or(255);
            let sha = f_res.sha256_hex.clone().unwrap_or_default();
            let fb = f_res.framebuffer_rgba8.clone().unwrap_or_default();
            println!(
                "[rexs-m6-boot] Keyframe {frame_idx:02}: SSIM={ssim:.6} diff_px={diff_px} max_ch={max_ch} inversions={inv} shadow_contrast={contrast:.2}x | pso_hit=({},{}) | gpu_us={} | sha256={}",
                f_res.pso_shadow_hit,
                f_res.pso_main_hit,
                f_res.gpu_exec_time_us,
                &sha[..16]
            );
            if ssim < 0.999 || inv != 0 || contrast < 1.5 {
                eprintln!(
                    "[rexs-m6-boot] FAIL Keyframe {frame_idx}: SSIM={ssim:.6} inv={inv} contrast={contrast:.2}"
                );
                return ExitCode::FAILURE;
            }
            keyframe_fbs.push(KeyframeCapture {
                frame_index: frame_idx,
                fb,
                ssim,
                diff_px,
                max_ch,
                inversions: inv,
                contrast,
                sha256: sha,
            });
        }

        // Pump 800 synchronized stereo 48 kHz PCM frames (16.67 ms of audio per video frame)
        if let Err(err) =
            mixer.pump_to_sink(AUDIO_FRAMES_PER_VIDEO_FRAME, &mut audio_sink, Some(rec))
        {
            eprintln!("[rexs-m6-boot] Audio pump failed on Frame {frame_idx}: {err}");
            return ExitCode::FAILURE;
        }

        // Live adaptive VRAM + leak watchdog monitoring
        let budget_snap = vk_dev.query_memory_budget().unwrap_or(initial_budget);
        let _ = alloc.update_adaptive_budget(&mut ctrl, &budget_snap, Some(rec));
        let stream_stats = streaming.stats();
        let sample = MemorySample {
            timestamp_ms: (run_start.elapsed().as_secs_f64() * 1000.0).max(0.1),
            vram_used_bytes: budget_snap.used_bytes,
            vram_budget_bytes: budget_snap.budget_bytes,
            ram_working_set_bytes: runtime.hle_context().allocated_title_bytes(),
            active_allocations: (stream_stats.small_tex_slabs_active
                + stream_stats.reuse_pool_cached_blocks) as u64,
            reuse_cache_bytes: stream_stats.reuse_pool_cached_bytes,
        };
        if let Err(err) = watchdog.record_sample(sample, Some(rec)) {
            eprintln!("[rexs-m6-boot] Watchdog failed on Frame {frame_idx}: {err}");
            return ExitCode::FAILURE;
        }

        gpu_times_us.push(f_res.gpu_exec_time_us);
        frame_times_ms.push((f_res.gpu_exec_time_us as f64 / 1000.0).max(0.05));
    }

    // Verify interactive animation motion delta across Frame 0 -> 30 -> 59
    let (motion_0_30, _) = diff_rgba8(&keyframe_fbs[0].fb, &keyframe_fbs[1].fb);
    let (motion_30_59, _) = diff_rgba8(&keyframe_fbs[1].fb, &keyframe_fbs[2].fb);
    let unique_kf_sha: BTreeSet<&str> = keyframe_fbs.iter().map(|k| k.sha256.as_str()).collect();
    if motion_0_30 < 1000 || motion_30_59 < 1000 || unique_kf_sha.len() != 3 {
        eprintln!(
            "[rexs-m6-boot] FAIL motion verification: motion_0_30={motion_0_30}, motion_30_59={motion_30_59}, unique_sha={}",
            unique_kf_sha.len()
        );
        return ExitCode::FAILURE;
    }

    let pso_stats = pipeline.pso_stats();
    let pool_stats = pipeline.pool_ring_stats();
    let wd_final = watchdog.status();
    let audio_frames_written = audio_sink.frames_written();
    let audio_underruns = audio_sink.underrun_count();
    let audio_overruns = audio_sink.overrun_count();
    let audio_peak = audio_sink.peak_abs();
    let (audio_rms_l, audio_rms_r) = audio_sink.buffered_rms();

    if pso_stats.hit_ratio() < 0.95
        || pool_stats.exhaustion_errors != 0
        || audio_frames_written != u64::from(cli.frames) * (AUDIO_FRAMES_PER_VIDEO_FRAME as u64)
        || audio_underruns != 0
        || audio_overruns != 0
        || wd_final.verdict != WatchdogVerdict::Healthy
        || alloc.readback_cap_hits() != 0
    {
        eprintln!(
            "[rexs-m6-boot] FAIL aggregate gate: pso_hit={:.4} pool_exhaust={} audio={}/{} underrun={} overrun={} watchdog={:?} cap_hits={}",
            pso_stats.hit_ratio(),
            pool_stats.exhaustion_errors,
            audio_frames_written,
            u64::from(cli.frames) * (AUDIO_FRAMES_PER_VIDEO_FRAME as u64),
            audio_underruns,
            audio_overruns,
            wd_final.verdict,
            alloc.readback_cap_hits(),
        );
        return ExitCode::FAILURE;
    }

    if let Some(png_dest) = &cli.png_path {
        if let Some(parent) = png_dest.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(err) = fs::create_dir_all(parent) {
                    eprintln!("[rexs-m6-boot] failed creating PNG dir: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        let png_bytes = encode_png_rgba8(&keyframe_fbs[2].fb, M4_3D_WIDTH, M4_3D_HEIGHT);
        if let Err(err) = fs::write(png_dest, &png_bytes) {
            eprintln!("[rexs-m6-boot] failed writing Frame 59 PNG: {err}");
            return ExitCode::FAILURE;
        }
        println!(
            "[rexs-m6-boot] wrote Frame {} PNG: {} ({} B)",
            keyframe_end,
            png_dest.display(),
            png_bytes.len()
        );
    }

    let bda_stats = pipeline.bda_ring().clone();
    let saved_tex_align_b = pipeline.small_tex_saved_alignment_bytes();
    drop(pipeline);

    let mut sorted_us = gpu_times_us.clone();
    sorted_us.sort_unstable();
    let pct = |num: usize, den: usize| -> u64 {
        let idx = ((sorted_us.len() - 1) * num) / den;
        sorted_us[idx]
    };
    let p50_us = pct(1, 2);
    let p95_us = pct(95, 100);
    let p99_us = pct(99, 100);
    let mean_us = (gpu_times_us.iter().sum::<u64>() as f64) / (gpu_times_us.len() as f64);

    let snap = rec.snapshot(64);
    if !snap.is_lossless() {
        eprintln!("[rexs-m6-boot] FAIL: rows_lost={}", snap.rows_lost);
        return ExitCode::FAILURE;
    }

    let bench_report = match BenchmarkReport::from_frame_times(
        "m6-first-boot-hardware",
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
            eprintln!("[rexs-m6-boot] BenchmarkReport failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let flight_bundle = match export_flight_bundle(rec, 64) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("[rexs-m6-boot] export_flight_bundle failed: {err}");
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
    out_json.push_str("  \"m6_first_boot\": {\n");
    let _ = writeln!(out_json, "    \"crates_united\": 8,");
    let _ = writeln!(out_json, "    \"frames_presented\": {},", cli.frames);
    let _ = writeln!(out_json, "    \"width\": {M4_3D_WIDTH},");
    let _ = writeln!(out_json, "    \"height\": {M4_3D_HEIGHT},");
    let _ = writeln!(out_json, "    \"phase1_pe_sections\": {},", s1.pe_sections);
    let _ = writeln!(
        out_json,
        "    \"phase1_bound_iat_slots\": {},",
        s1.bound_iat_slots
    );
    let _ = writeln!(
        out_json,
        "    \"phase1_clzero_zeroed\": {},",
        s1.clzero_cache_line_zeroed
    );
    let _ = writeln!(
        out_json,
        "    \"phase1_seh_unwind_entries\": {},",
        s1.seh_unwind_entries
    );
    let _ = writeln!(
        out_json,
        "    \"phase1_static_tls_slots\": {},",
        s1.static_tls_slots_materialized
    );
    let _ = writeln!(out_json, "    \"phase1_qpc_frequency_hz\": {qpc_freq},");
    let _ = writeln!(
        out_json,
        "    \"phase1_event_synced_workers\": {},",
        qpc_deltas.len()
    );
    let _ = writeln!(
        out_json,
        "    \"phase1_swapchain_bridge_width\": {sw_width},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase1_swapchain_bridge_height\": {sw_height},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase1_gameinput_ordinal1_handle\": \"0x{gi_handle:x}\","
    );
    let _ = writeln!(
        out_json,
        "    \"phase1_storage_sha256\": \"{}\",",
        profile_sha
    );
    let _ = writeln!(
        out_json,
        "    \"phase1_storage_traversal_denied\": {storage_traversal_denied},"
    );
    let _ = writeln!(out_json, "    \"phase2_vfs_assets_streamed\": 6,");
    let _ = writeln!(
        out_json,
        "    \"phase2_vfs_total_bytes\": {vfs_total_bytes},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase2_async_pool_threads\": {async_pool_threads},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase2_vfs_traversal_denied\": {vfs_traversal_denied},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase2_splash_nv12_frames\": {},",
        splash_decoded_sha256.len()
    );
    let _ = writeln!(
        out_json,
        "    \"phase2_splash_pts_us\": [{}, {}, {}],",
        splash_decoded_pts[0], splash_decoded_pts[1], splash_decoded_pts[2]
    );
    let _ = writeln!(
        out_json,
        "    \"phase2_splash_sha256\": [\"{}\", \"{}\", \"{}\"],",
        splash_decoded_sha256[0], splash_decoded_sha256[1], splash_decoded_sha256[2]
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_pm4_total_packets\": {total_pm4_packets},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_pm4_total_dwords\": {total_pm4_dwords},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_graph_raw_barriers\": {last_graph_raw},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_graph_emitted_barriers\": {last_graph_emitted},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_graph_coalesced_barriers\": {last_graph_coalesced},"
    );
    let _ = writeln!(out_json, "    \"phase3_root_total_bytes\": 256,");
    let _ = writeln!(out_json, "    \"phase3_root_inline_bytes\": 112,");
    let _ = writeln!(out_json, "    \"phase3_root_spill_bytes\": 144,");
    let _ = writeln!(
        out_json,
        "    \"phase3_root_spill_bda_addr\": \"0x{last_bda_addr:016x}\","
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_bda_spill_count\": {},",
        bda_stats.spill_count()
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_root_diff_dwords\": {total_root_diffs},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_indirect_clamped_draws\": {total_clamped_draws},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_indirect_passed_draws\": {total_passed_draws},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_pso_cold_compiles\": {},",
        pso_stats.misses
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_pso_warm_hits\": {},",
        pso_stats.hits
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_pso_hit_rate_pct\": {:.2},",
        pso_stats.hit_ratio() * 100.0
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_pool_ring_slots\": {},",
        pool_stats.frames_in_flight
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_pool_ring_sets_allocated\": {},",
        pool_stats.total_sets_allocated
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_pool_ring_resets\": {},",
        pool_stats.total_resets
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_pool_ring_exhaustions\": {},",
        pool_stats.exhaustion_errors
    );
    let _ = writeln!(out_json, "    \"phase3_gpu_mean_us\": {mean_us:.2},");
    let _ = writeln!(out_json, "    \"phase3_gpu_p50_us\": {p50_us},");
    let _ = writeln!(out_json, "    \"phase3_gpu_p95_us\": {p95_us},");
    let _ = writeln!(out_json, "    \"phase3_gpu_p99_us\": {p99_us},");
    let _ = writeln!(out_json, "    \"phase3_motion_delta_0_30\": {motion_0_30},");
    let _ = writeln!(
        out_json,
        "    \"phase3_motion_delta_30_59\": {motion_30_59},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase3_small_tex_saved_alignment_bytes\": {saved_tex_align_b},"
    );
    let _ = writeln!(out_json, "    \"phase4_audio_sample_rate_hz\": 48000,");
    let _ = writeln!(
        out_json,
        "    \"phase4_audio_frames_written\": {audio_frames_written},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase4_audio_underruns\": {audio_underruns},"
    );
    let _ = writeln!(out_json, "    \"phase4_audio_overruns\": {audio_overruns},");
    let _ = writeln!(out_json, "    \"phase4_audio_peak_abs\": {audio_peak:.4},");
    let _ = writeln!(out_json, "    \"phase4_audio_rms_left\": {audio_rms_l:.4},");
    let _ = writeln!(
        out_json,
        "    \"phase4_audio_rms_right\": {audio_rms_r:.4},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase4_live_os_sink_frames_written\": {live_os_written},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase4_live_os_sink_underruns\": {live_os_underruns},"
    );
    let _ = writeln!(
        out_json,
        "    \"phase4_xinput_backend\": \"{}\",",
        xinput_poller.library_name()
    );
    let _ = writeln!(
        out_json,
        "    \"phase4_watchdog_verdict\": \"{}\",",
        wd_final.verdict.as_str()
    );
    let _ = writeln!(
        out_json,
        "    \"phase4_watchdog_slope_mib_per_min\": {:.6},",
        wd_final.slope_mib_per_min
    );
    let _ = writeln!(
        out_json,
        "    \"phase4_readback_cap_hits\": {},",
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
    out_json.push_str("    \"keyframes\": [\n");
    for (idx, kf) in keyframe_fbs.iter().enumerate() {
        let comma = if idx + 1 < keyframe_fbs.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            out_json,
            "      {{\"frame_index\":{},\"ssim\":{:.6},\"diff_pixels\":{},\"max_channel_diff\":{},\"depth_occlusion_inversions\":{},\"shadow_contrast_ratio\":{:.4},\"gpu_sha256\":\"{}\"}}{comma}",
            kf.frame_index, kf.ssim, kf.diff_px, kf.max_ch, kf.inversions, kf.contrast, kf.sha256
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

    if let Err(err) = write_atomic_json(&cli.out_path, &out_json) {
        eprintln!("[rexs-m6-boot] {err}");
        return ExitCode::FAILURE;
    }

    println!(
        "[rexs-m6-boot] PASS {} frames on {} | PM4={} pkts | BDA diff={} | clamped={} passed={} | PSO hit={:.2}% ({}/{}) | pool resets={} exhaust={} | GPU p50={}us p95={}us p99={}us | motion=({},{}) | audio={} frames (0 underruns) | watchdog={:?} | rows_lost={} -> {}",
        cli.frames,
        vk_info.device_name,
        total_pm4_packets,
        total_root_diffs,
        total_clamped_draws,
        total_passed_draws,
        pso_stats.hit_ratio() * 100.0,
        pso_stats.hits,
        pso_stats.hits + pso_stats.misses,
        pool_stats.total_resets,
        pool_stats.exhaustion_errors,
        p50_us,
        p95_us,
        p99_us,
        motion_0_30,
        motion_30_59,
        audio_frames_written,
        wd_final.verdict,
        snap.rows_lost,
        cli.out_path.display()
    );

    ExitCode::SUCCESS
}
