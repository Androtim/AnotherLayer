//! Unified user-facing AnotherLayer CLI diagnostics, self-test, and read-only PE64
//! inspection entrypoint (`rexs-run`).
//!
//! Commands:
//! - `rexs-run --doctor`: prints host CPU features, Vulkan/D3D12 capabilities,
//!   Wave32/Wave64 subgroup support, live VRAM budget, and zero-external-crate health.
//! - `rexs-run --self-test`: runs PE64 W^X + 8-thread VMem/Heap stress + sandboxed VFS +
//!   CrashDiagnosticBundle sanity verification.
//! - `rexs-run --inspect <pe64-path>`: strictly read-only inspection of PE64 sections,
//!   imports, `.reloc`, static TLS, and `.pdata` AMD-only ISA sites without executing.

use rexs_core::{
    build_info, sanitize_label, CrashDiagnosticBundle, FaultContext, FlightRecorder,
    HostCpuFeatures, ProvenanceMetadata, RunKind,
};
use rexs_hle::{audit_imports, run_vmem_concurrent_stress, SeekOrigin, VfsRouter};
use rexs_loader::{
    parse_base_relocations, parse_static_tls, rewrite_amd_isa_in_mapped_image, scan_pdata_amd_isa,
    Pe64Image, IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_EXCEPTION,
    IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use rexs_rhi::D3D12Device;
use rexs_rhi::{GraphicsDevice, VulkanDevice};
use rexs_runtime::{bind_and_prepare_pe64, PageProtection, RuntimeBindConfig};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

const HELP_TEXT: &str = "\
AnotherLayer Unified Runtime CLI (rexs-run)

Usage:
  rexs-run --doctor              Inspect host CPU, Vulkan/D3D12, Wave32/Wave64 & VRAM budget
  rexs-run --self-test           Run PE64 W^X + 8-thread VMem stress + VFS + crash-bundle checks
  rexs-run --inspect <pe64-path> Read-only PE64 header, section, import, .reloc & .pdata ISA audit
  rexs-run --help | -h           Print this help message";

#[derive(Debug, Clone, PartialEq, Eq)]
enum CliCommand {
    Help,
    Doctor,
    SelfTest,
    Inspect(PathBuf),
}

fn parse_cli_args_from<I, S>(args: I) -> Result<CliCommand, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let collected: Vec<String> = args.into_iter().map(|s| s.as_ref().to_owned()).collect();
    if collected.is_empty() || collected.iter().any(|a| a == "-h" || a == "--help") {
        return Ok(CliCommand::Help);
    }

    let mut i = 0usize;
    let mut cmd: Option<CliCommand> = None;
    while i < collected.len() {
        match collected[i].as_str() {
            "--doctor" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::Doctor);
                i += 1;
            }
            "--self-test" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                cmd = Some(CliCommand::SelfTest);
                i += 1;
            }
            "--inspect" => {
                if cmd.is_some() {
                    return Err("specify only one command mode".to_owned());
                }
                let p = collected
                    .get(i + 1)
                    .ok_or_else(|| "--inspect requires a <pe64-path> argument".to_owned())?;
                if p.starts_with('-') {
                    return Err(format!("--inspect expected a file path, got `{p}`"));
                }
                cmd = Some(CliCommand::Inspect(PathBuf::from(p)));
                i += 2;
            }
            other => return Err(format!("unknown argument `{other}`\n\n{HELP_TEXT}")),
        }
    }

    cmd.ok_or_else(|| HELP_TEXT.to_owned())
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
        "rexs-run-doctor",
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
    img[0x750..0x760].copy_from_slice(b"REXS_TLS_INIT\0\0\0");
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
        "rexs-run-self-test",
        "ReXS",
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
    let tmp_root = env::temp_dir().join(format!(
        "rexs_run_selftest_{}_{}",
        std::process::id(),
        nonce
    ));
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
        .with_build_label("rexs-run-self-test")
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
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("rexs-run --inspect: failed to read `{safe_name}`: {err}");
            return ExitCode::FAILURE;
        }
    };
    let pe = match Pe64Image::parse(&bytes) {
        Ok(pe) => pe,
        Err(err) => {
            eprintln!("rexs-run --inspect: PE64 parse error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut recorder = FlightRecorder::new(ProvenanceMetadata::new(
        format!("rexs-run-inspect-{safe_name}"),
        "ReXS",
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
            eprintln!("rexs-run --inspect: .reloc parse error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let tls_plan = match parse_static_tls(&bytes, &pe, Some(&recorder)) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("rexs-run --inspect: .tls parse error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let pdata_scan = match scan_pdata_amd_isa(&bytes, &pe, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("rexs-run --inspect: .pdata scan error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut dummy_buf = Vec::new();
    let rewrite_plan =
        match rewrite_amd_isa_in_mapped_image(&mut dummy_buf, &pdata_scan, None, Some(&recorder)) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("rexs-run --inspect: ISA rewrite planner error: {err}");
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

fn main() -> ExitCode {
    match parse_cli_args_from(env::args().skip(1)) {
        Ok(CliCommand::Help) => {
            println!("{HELP_TEXT}");
            ExitCode::SUCCESS
        }
        Ok(CliCommand::Doctor) => run_doctor(),
        Ok(CliCommand::SelfTest) => run_self_test(),
        Ok(CliCommand::Inspect(path)) => run_inspect(&path),
        Err(msg) => {
            eprintln!("{msg}");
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
            parse_cli_args_from(["--self-test"]).unwrap(),
            CliCommand::SelfTest
        );
        assert_eq!(
            parse_cli_args_from(["--inspect", "sample.exe"]).unwrap(),
            CliCommand::Inspect(PathBuf::from("sample.exe"))
        );
        assert!(parse_cli_args_from(["--inspect"]).is_err());
        assert!(parse_cli_args_from(["--unknown-flag"]).is_err());
        assert!(parse_cli_args_from(["--doctor", "--self-test"]).is_err());
    }

    #[test]
    fn self_test_suite_passes_end_to_end() {
        let summary = execute_self_test_suite().expect("rexs-run --self-test passes");
        assert!(summary.pe64_wx_verified);
        assert_eq!(summary.pe64_entry_ret, 0x0000_0100_0000_0006);
        assert_eq!(summary.vmem_threads, 8);
        assert_eq!(summary.vmem_cycles, 4400);
        assert_eq!(summary.vmem_overlaps, 0);
        assert!(summary.vfs_traversal_blocked);
        assert!(summary.crash_bundle_bytes > 200);
        assert_eq!(summary.rows_lost, 0);
    }
}
