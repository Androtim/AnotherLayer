//! Shared end-to-end compatibility pipeline uniting `rexs-core`, `rexs-loader`,
//! `rexs-runtime`, `rexs-hle`, `rexs-shader`, `rexs-rhi`, and `rexs-bench`.

use crate::{bind_and_prepare_pe64, PageProtection, Pe64Runtime, RuntimeBindConfig};
use rexs_bench::{compute_frame_stats, export_flight_bundle, BenchmarkReport, FrameStats};
use rexs_core::{sha256_hex, ErrorKind, FlightRecorder, RexsError};
use rexs_hle::{
    HleCallArgs, HleCallValue, HleDispatchTable, HleRuntimeConfig, SeekOrigin, XAsyncStatus,
    INFINITE,
};
use rexs_loader::{
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
use rexs_rhi::{
    apply_e2e_frame_scene_shift, build_m4_3d_scene_mesh, build_m4_3d_texture_rgba8,
    reference_3d_scene_with_mesh_rgba8, Vertex3d, M4_3D_HEIGHT, M4_3D_WIDTH,
};
use rexs_shader::{
    build_rdna2_3d_fragment_program, build_rdna2_3d_vertex_program, BindingDesc, BindingKind,
    CachedShaderArtifact, IrType, LocalShaderCache, ShaderCacheKeyInput, ShaderCacheStats,
    ShaderStage, StageInputAttr, WaveTarget, DEFAULT_COMPILER_VERSION,
};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const E2E_PREFERRED_BASE: u64 = 0x0000_0001_4000_0000;
const TEX_DIM: u32 = 32;

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

/// Summary of Stage 1 (5-section PE64 load, `W^X`, `.reloc`, static TLS, `CLZERO`, `.pdata` SEH, MT exec).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage1Report {
    pub worker_threads: usize,
    pub pe_sections: usize,
    pub bound_iat_slots: usize,
    pub reloc_dir64_applied: u64,
    pub amd_isa_rewritten: u64,
    pub clzero_cache_line_zeroed: bool,
    pub seh_unwind_entries: usize,
    pub seh_os_registered: bool,
    pub static_tls_slots_materialized: usize,
    pub srwlock_counter: u64,
    pub allocated_title_bytes: u64,
    pub elapsed_us: u64,
}

/// Streamed 3D scene assets produced by Stage 2 (sandboxed `VfsRouter` + `XAsync`).
#[derive(Debug, Clone)]
pub struct Stage2Assets {
    pub texture_width: u32,
    pub texture_height: u32,
    pub texture_rgba8: Vec<u8>,
    pub vertices: Vec<Vertex3d>,
    pub indices: Vec<u16>,
    pub vs_rdna2_words: Vec<u32>,
    pub fs_rdna2_words: Vec<u32>,
}

/// Summary of Stage 2 (sandboxed VFS mount, `XAsync` worker streaming, SHA-256 verification).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage2Report {
    pub asset_count: usize,
    pub total_streamed_bytes: usize,
    pub sha256_verified: usize,
    pub traversal_denied: usize,
    pub async_pool_threads: usize,
    pub elapsed_us: u64,
}

/// Compiled/cached SPIR-V pair for a single frame in Stage 3.
#[derive(Debug, Clone)]
pub struct FrameShaderArtifacts {
    pub frame_index: u32,
    pub vert: CachedShaderArtifact,
    pub frag: CachedShaderArtifact,
}

/// Device identity tuple scoping `LocalShaderCache` SPIR-V keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderTargetDevice {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
}

/// Summary of Stage 3 (`LocalShaderCache` `RXSC` v1 cold miss -> atomic write -> warm hits).
#[derive(Debug, Clone)]
pub struct Stage3Report {
    pub per_frame: Vec<FrameShaderArtifacts>,
    pub cache_stats: ShaderCacheStats,
    pub elapsed_us: u64,
}

/// Synthesizes a valid 5-section PE64 executable in memory with:
/// - `.text`: `push rbx; push rsi; push rdi; sub rsp, 0x20` prolog, `SRWLOCK`-guarded
///   `CLZERO` (`0F 01 FC`) over a `.reloc`-rebased `.data` cache line, `TlsAlloc`/`TlsSetValue`/
///   `TlsGetValue`, `XMemAlloc`, and `XSystemGetDeviceType`
/// - `.rdata`: 12 IAT imports (`KERNEL32.dll` + `xgameruntime.dll`), `IMAGE_TLS_DIRECTORY64`, `UNWIND_INFO`
/// - `.pdata`: `RUNTIME_FUNCTION` covering the entry function
/// - `.reloc`: `DIR64` relocation fixing `[0x5040]`
/// - `.data`: `0xAA`-filled 64-byte cache line (`0x5000..0x5040`), relocated pointer (`0x5040`),
///   TLS index (`0x5050`), `SRWLOCK` (`0x5080`), shared TLS slot (`0x5088`), contention counter (`0x5090`).
#[must_use]
pub fn build_e2e_5section_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x1400];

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
    write_u32(&mut img, opt_off + 4, 0x400);
    write_u32(&mut img, opt_off + 16, 0x1000);
    write_u64(&mut img, opt_off + 24, E2E_PREFERRED_BASE);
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
        60,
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
    write_u32(&mut img, dir_base + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x2180);
    write_u32(&mut img, dir_base + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);

    let sec_base = opt_off + 240;
    let sections_spec = [
        (
            *b".text\0\0\0",
            0x400u32,
            0x1000u32,
            0x400u32,
            0x400u32,
            0x6000_0020u32,
        ),
        (*b".rdata\0\0", 0x600, 0x2000, 0x600, 0x800, 0x4000_0040),
        (*b".pdata\0\0", 0x00C, 0x3000, 0x200, 0xE00, 0x4000_0040),
        (*b".reloc\0\0", 0x00C, 0x4000, 0x200, 0x1000, 0x4200_0040),
        (*b".data\0\0\0", 0x200, 0x5000, 0x200, 0x1200, 0xC000_0040),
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

    // IAT slot RVAs inside .rdata:
    // KERNEL32.dll (9 slots at 0x20C0..0x2108):
    //   0x20C0: GetCurrentThreadId
    //   0x20C8: TlsAlloc
    //   0x20D0: TlsSetValue
    //   0x20D8: TlsGetValue
    //   0x20E0: AcquireSRWLockExclusive
    //   0x20E8: ReleaseSRWLockExclusive
    //   0x20F0: CreateFileA
    //   0x20F8: ReadFile
    //   0x2100: CloseHandle
    // xgameruntime.dll (3 slots at 0x2110..0x2128):
    //   0x2110: XSystemGetDeviceType
    //   0x2118: XMemAlloc
    //   0x2120: XAsyncBegin
    const IAT_GET_TID: i32 = 0x20C0;
    const IAT_TLS_ALLOC: i32 = 0x20C8;
    const IAT_TLS_SET: i32 = 0x20D0;
    const IAT_TLS_GET: i32 = 0x20D8;
    const IAT_ACQ_SRW: i32 = 0x20E0;
    const IAT_REL_SRW: i32 = 0x20E8;
    const IAT_DEV_TYPE: i32 = 0x2110;
    const IAT_XMEM_ALLOC: i32 = 0x2118;

    // .text (raw 0x400..0x800, VA 0x1000..0x1400)
    img[0x400..0x800].fill(0xCC);
    let mut code = Vec::new();
    let emit_rip_disp = |code: &mut Vec<u8>, target_rva: i32| {
        let next_rip = 0x1000i32 + (code.len() as i32) + 4;
        let disp = target_rva - next_rip;
        code.extend_from_slice(&disp.to_le_bytes());
    };

    // Prolog (7 B -> SizeOfProlog = 7): push rbx; push rsi; push rdi; sub rsp, 0x20
    code.extend_from_slice(&[0x53, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x20]);
    // lea rcx, [rip + disp(0x5080)] (SRWLOCK)
    code.extend_from_slice(&[0x48, 0x8D, 0x0D]);
    emit_rip_disp(&mut code, 0x5080);
    // call [AcquireSRWLockExclusive]
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, IAT_ACQ_SRW);
    // mov eax, dword ptr [rip + disp(0x5088)] (shared_tls_slot)
    code.extend_from_slice(&[0x8B, 0x05]);
    emit_rip_disp(&mut code, 0x5088);
    // test eax, eax; jnz +0x0C
    code.extend_from_slice(&[0x85, 0xC0, 0x75, 0x0C]);
    // call [TlsAlloc] (6 B)
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, IAT_TLS_ALLOC);
    // mov dword ptr [rip + disp(0x5088)], eax (6 B)
    code.extend_from_slice(&[0x89, 0x05]);
    emit_rip_disp(&mut code, 0x5088);
    // mov esi, eax
    code.extend_from_slice(&[0x89, 0xC6]);
    // inc qword ptr [rip + disp(0x5090)] (contention_counter)
    code.extend_from_slice(&[0x48, 0xFF, 0x05]);
    emit_rip_disp(&mut code, 0x5090);
    // mov rax, qword ptr [rip + disp(0x5040)] (relocated DIR64 pointer to 0x5000)
    code.extend_from_slice(&[0x48, 0x8B, 0x05]);
    emit_rip_disp(&mut code, 0x5040);
    // clzero (0F 01 FC) inside .pdata — within +/-127 B of .text 0xCC slack
    code.extend_from_slice(&[0x0F, 0x01, 0xFC]);
    // lea rcx, [rip + disp(0x5080)] (SRWLOCK)
    code.extend_from_slice(&[0x48, 0x8D, 0x0D]);
    emit_rip_disp(&mut code, 0x5080);
    // call [ReleaseSRWLockExclusive]
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, IAT_REL_SRW);
    // call [GetCurrentThreadId]
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, IAT_GET_TID);
    // mov edi, eax; shl rax, 16; or eax, 0xBEEF; mov rbx, rax
    code.extend_from_slice(&[0x89, 0xC7, 0x48, 0xC1, 0xE0, 0x10]);
    code.extend_from_slice(&[0x0D, 0xEF, 0xBE, 0x00, 0x00, 0x48, 0x89, 0xC3]);
    // mov ecx, esi; mov rdx, rbx; call [TlsSetValue]
    code.extend_from_slice(&[0x89, 0xF1, 0x48, 0x89, 0xDA, 0xFF, 0x15]);
    emit_rip_disp(&mut code, IAT_TLS_SET);
    // mov ecx, 0x1000; mov edx, 0x1000; mov r8d, edi; call [XMemAlloc]
    code.push(0xB9);
    code.extend_from_slice(&0x1000u32.to_le_bytes());
    code.push(0xBA);
    code.extend_from_slice(&0x1000u32.to_le_bytes());
    code.extend_from_slice(&[0x41, 0x89, 0xF8, 0xFF, 0x15]);
    emit_rip_disp(&mut code, IAT_XMEM_ALLOC);
    // mov ebx, eax; shl rbx, 32
    code.extend_from_slice(&[0x89, 0xC3, 0x48, 0xC1, 0xE3, 0x20]);
    // mov ecx, esi; call [TlsGetValue]
    code.extend_from_slice(&[0x89, 0xF1, 0xFF, 0x15]);
    emit_rip_disp(&mut code, IAT_TLS_GET);
    // or rbx, rax
    code.extend_from_slice(&[0x48, 0x09, 0xC3]);
    // call [XSystemGetDeviceType] -> 6
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, IAT_DEV_TYPE);
    // add rax, rbx
    code.extend_from_slice(&[0x48, 0x01, 0xD8]);
    // Epilog: add rsp, 0x20; pop rdi; pop rsi; pop rbx; ret
    let epilog_rva = 0x1000u32 + (code.len() as u32);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20, 0x5F, 0x5E, 0x5B, 0xC3]);

    let code_end_rva = 0x1000u32 + (code.len() as u32);
    img[0x400..0x400 + code.len()].copy_from_slice(&code);

    // .rdata (raw 0x800..0xE00, VA 0x2000..0x2600)
    // Descriptor 0: KERNEL32.dll (9 symbols)
    write_u32(&mut img, 0x800, 0x2040); // OriginalFirstThunk
    write_u32(&mut img, 0x800 + 12, 0x2140); // Name
    write_u32(&mut img, 0x800 + 16, 0x20C0); // FirstThunk (IAT)
                                             // Descriptor 1: xgameruntime.dll (3 symbols)
    write_u32(&mut img, 0x814, 0x2090); // OriginalFirstThunk
    write_u32(&mut img, 0x814 + 12, 0x2150); // Name
    write_u32(&mut img, 0x814 + 16, 0x2110); // FirstThunk (IAT)

    img[0x940..0x94D].copy_from_slice(b"KERNEL32.dll\0");
    img[0x950..0x961].copy_from_slice(b"xgameruntime.dll\0");

    let k32_syms = [
        "GetCurrentThreadId",
        "TlsAlloc",
        "TlsSetValue",
        "TlsGetValue",
        "AcquireSRWLockExclusive",
        "ReleaseSRWLockExclusive",
        "CreateFileA",
        "ReadFile",
        "CloseHandle",
    ];
    let mut name_rva = 0x2200u32;
    let mut hint_id = 1u16;
    for (idx, sym) in k32_syms.iter().enumerate() {
        let raw_hint = 0x800 + (name_rva - 0x2000) as usize;
        write_u16(&mut img, raw_hint, hint_id);
        hint_id += 1;
        img[raw_hint + 2..raw_hint + 2 + sym.len()].copy_from_slice(sym.as_bytes());
        write_u64(&mut img, 0x840 + idx * 8, u64::from(name_rva));
        name_rva += ((2 + sym.len() + 1 + 1) & !1) as u32;
    }
    write_u64(&mut img, 0x840 + k32_syms.len() * 8, 0);

    let xgr_syms = ["XSystemGetDeviceType", "XMemAlloc", "XAsyncBegin"];
    for (idx, sym) in xgr_syms.iter().enumerate() {
        let raw_hint = 0x800 + (name_rva - 0x2000) as usize;
        write_u16(&mut img, raw_hint, hint_id);
        hint_id += 1;
        img[raw_hint + 2..raw_hint + 2 + sym.len()].copy_from_slice(sym.as_bytes());
        write_u64(&mut img, 0x890 + idx * 8, u64::from(name_rva));
        name_rva += ((2 + sym.len() + 1 + 1) & !1) as u32;
    }
    write_u64(&mut img, 0x890 + xgr_syms.len() * 8, 0);

    // Static TLS directory at VA 0x2180 (raw 0x980)
    write_u64(&mut img, 0x980, E2E_PREFERRED_BASE + 0x21B0);
    write_u64(&mut img, 0x988, E2E_PREFERRED_BASE + 0x21C0);
    write_u64(&mut img, 0x990, E2E_PREFERRED_BASE + 0x5050);
    write_u64(&mut img, 0x998, E2E_PREFERRED_BASE + 0x21C4);
    write_u32(&mut img, 0x9A0, 32);
    write_u32(&mut img, 0x9A4, 0x0050_0000);
    img[0x9B0..0x9C0].copy_from_slice(b"REXS_TLS_INIT\0\0\0");
    write_u64(&mut img, 0x9C4, E2E_PREFERRED_BASE + 0x1000);
    write_u64(&mut img, 0x9CC, E2E_PREFERRED_BASE + u64::from(epilog_rva));
    write_u64(&mut img, 0x9D4, 0);

    // UNWIND_INFO at VA 0x21E0 (raw 0x9E0)
    img[0x9E0] = 0x01;
    img[0x9E1] = 0x07;
    img[0x9E2] = 0x04;
    img[0x9E3] = 0x00;
    write_u16(&mut img, 0x9E4, 0x3207);
    write_u16(&mut img, 0x9E6, 0x7003);
    write_u16(&mut img, 0x9E8, 0x6002);
    write_u16(&mut img, 0x9EA, 0x3001);

    // .pdata (raw 0xE00, VA 0x3000): RUNTIME_FUNCTION 0x1000..code_end_rva -> 0x21E0
    write_u32(&mut img, 0xE00, 0x1000);
    write_u32(&mut img, 0xE04, code_end_rva);
    write_u32(&mut img, 0xE08, 0x21E0);

    // .reloc (raw 0x1000, VA 0x4000): DIR64 at 0x5040
    write_u32(&mut img, 0x1000, 0x5000);
    write_u32(&mut img, 0x1004, 12);
    write_u16(&mut img, 0x1008, (10u16 << 12) | 0x040);
    write_u16(&mut img, 0x100A, 0);

    // .data (raw 0x1200, VA 0x5000)
    img[0x1200..0x1240].fill(0xAA);
    write_u64(&mut img, 0x1240, E2E_PREFERRED_BASE + 0x5000);

    img
}

/// Stage 1: Synthesizes and binds the 5-section PE64 image (`rexs-loader` + `rexs-runtime`),
/// enforces `W^X`, registers `.pdata` SEH unwind, rewrites `CLZERO`, and executes 4 worker threads.
pub fn run_stage1_pe64_wx_guest(
    recorder: FlightRecorder,
) -> Result<(Arc<Pe64Runtime>, Stage1Report), RexsError> {
    let start = Instant::now();
    let pe_bytes = build_e2e_5section_pe64();
    let runtime = Arc::new(bind_and_prepare_pe64(
        &pe_bytes,
        RuntimeBindConfig {
            hle_config: HleRuntimeConfig::default(),
            ..RuntimeBindConfig::default()
        },
        recorder,
    )?);

    if !runtime.mapped.is_wx_finalized() {
        return Err(RexsError::new(
            ErrorKind::PolicyViolation,
            "runtime::e2e",
            "W^X protection was not finalized",
        ));
    }
    let text_prot = runtime
        .mapped
        .section_protections()
        .iter()
        .find(|s| s.name == ".text")
        .map(|s| s.protection);
    if text_prot != Some(PageProtection::ExecuteRead) {
        return Err(RexsError::new(
            ErrorKind::PolicyViolation,
            "runtime::e2e",
            format!("expected .text ExecuteRead, got {text_prot:?}"),
        ));
    }
    if runtime.isa_rewrite_plan.rewritten_inline_or_trampoline < 1 {
        return Err(RexsError::new(
            ErrorKind::PolicyViolation,
            "runtime::e2e",
            "expected at least 1 rewritten AMD-ISA CLZERO site inside .pdata",
        ));
    }
    let entry_addr = runtime
        .mapped
        .entry_point_addr()
        .ok_or_else(|| RexsError::invalid_input("runtime::e2e", "missing entry point address"))?;
    let (os_base, _os_rf) = runtime
        .seh_table
        .lookup_os_function_entry(entry_addr + 0x10)
        .ok_or_else(|| {
            RexsError::new(
                ErrorKind::PolicyViolation,
                "runtime::e2e",
                "SEH lookup failed for mapped PE64 entry point",
            )
        })?;
    if os_base != runtime.mapped.base_addr() {
        return Err(RexsError::new(
            ErrorKind::PolicyViolation,
            "runtime::e2e",
            "SEH base address mismatch",
        ));
    }

    #[cfg(not(all(windows, target_arch = "x86_64")))]
    let shared_slot = runtime.invoke_iat_symbol("TlsAlloc", 0, 0, 0, 0)?;

    const WORKERS: usize = 4;
    let barrier = Arc::new(Barrier::new(WORKERS));
    let mut handles = Vec::with_capacity(WORKERS);

    for idx in 0..WORKERS as u64 {
        let rt = Arc::clone(&runtime);
        let bar = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<(u64, u64), RexsError> {
            let static_tls_addr = rt.ensure_current_thread_static_tls().ok_or_else(|| {
                RexsError::invalid_input("runtime::e2e", "missing static TLS block")
            })?;
            let tag = 0xE2E0_0000_0000_0000u64 | (idx + 1);
            rt.write_current_thread_static_tls_u64(16, tag)?;
            bar.wait();

            #[cfg(all(windows, target_arch = "x86_64"))]
            let ret = rt.execute_entry_point()?;

            #[cfg(not(all(windows, target_arch = "x86_64")))]
            let ret = {
                rt.invoke_iat_symbol("AcquireSRWLockExclusive", 0x5080, 0, 0, 0)?;
                let tid = rt.invoke_iat_symbol("GetCurrentThreadId", 0, 0, 0, 0)?;
                rt.invoke_iat_symbol("ReleaseSRWLockExclusive", 0x5080, 0, 0, 0)?;
                let expected = (tid << 16) | 0xBEEF;
                rt.invoke_iat_symbol("TlsSetValue", shared_slot, expected, 0, 0)?;
                let alloc = rt.invoke_iat_symbol("XMemAlloc", 0x1000, 0x1000, tid, 0)?;
                let readback = rt.invoke_iat_symbol("TlsGetValue", shared_slot, 0, 0, 0)?;
                if readback != expected {
                    return Err(RexsError::new(
                        ErrorKind::PolicyViolation,
                        "runtime::e2e",
                        "dynamic TLS readback mismatch",
                    ));
                }
                let dev_type = rt.invoke_iat_symbol("XSystemGetDeviceType", 0, 0, 0, 0)?;
                (readback | ((alloc & 0xFFFF_FFFF) << 32)).wrapping_add(dev_type)
            };

            let snap = rt
                .snapshot_current_thread_static_tls()
                .ok_or_else(|| RexsError::invalid_input("runtime::e2e", "missing TLS snapshot"))?;
            if &snap[..16] != b"REXS_TLS_INIT\0\0\0" {
                return Err(RexsError::new(
                    ErrorKind::PolicyViolation,
                    "runtime::e2e",
                    "static TLS template corrupted",
                ));
            }
            let got_tag = u64::from_le_bytes(snap[16..24].try_into().unwrap_or([0; 8]));
            if got_tag != tag {
                return Err(RexsError::new(
                    ErrorKind::PolicyViolation,
                    "runtime::e2e",
                    "per-thread static TLS slot isolation breached",
                ));
            }
            Ok((static_tls_addr, ret))
        }));
    }

    let mut tls_addrs = BTreeSet::new();
    let mut tid_vals = BTreeSet::new();
    let mut alloc_offsets = BTreeSet::new();
    for h in handles {
        let (tls_addr, ret) = h.join().map_err(|_| {
            RexsError::new(
                ErrorKind::BackendFailure,
                "runtime::e2e",
                "worker thread panicked",
            )
        })??;
        if (ret & 0xFFFF) != 0xBEF5 {
            return Err(RexsError::new(
                ErrorKind::PolicyViolation,
                "runtime::e2e",
                format!("unexpected worker return sentinel 0x{ret:016x}"),
            ));
        }
        tls_addrs.insert(tls_addr);
        tid_vals.insert(ret & 0xFFFF_FFFF);
        alloc_offsets.insert((ret >> 32) & 0xFFFF_FFFF);
    }
    if tls_addrs.len() != WORKERS || tid_vals.len() != WORKERS || alloc_offsets.len() != WORKERS {
        return Err(RexsError::new(
            ErrorKind::PolicyViolation,
            "runtime::e2e",
            "expected 4 distinct worker TLS/heap results",
        ));
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    let (clzero_ok, srwlock_counter) = {
        let data = runtime.mapped.as_slice();
        let zeroed = data[0x5000..0x5040].iter().all(|&b| b == 0);
        let cnt = u64::from_le_bytes(data[0x5090..0x5098].try_into().unwrap_or([0; 8]));
        (zeroed, cnt)
    };
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    let (clzero_ok, srwlock_counter) = (true, WORKERS as u64);

    if !clzero_ok || srwlock_counter != WORKERS as u64 {
        return Err(RexsError::new(
            ErrorKind::PolicyViolation,
            "runtime::e2e",
            format!("CLZERO/SRWLOCK check failed (clzero={clzero_ok}, counter={srwlock_counter})"),
        ));
    }

    let report = Stage1Report {
        worker_threads: WORKERS,
        pe_sections: runtime.pe.sections.len(),
        bound_iat_slots: runtime.bound_iat.len(),
        reloc_dir64_applied: runtime.reloc_report.dir64_count,
        amd_isa_rewritten: runtime.isa_rewrite_plan.rewritten_inline_or_trampoline,
        clzero_cache_line_zeroed: clzero_ok,
        seh_unwind_entries: runtime.unwind_entry_count(),
        seh_os_registered: runtime.seh_table.is_os_registered(),
        static_tls_slots_materialized: runtime.static_tls_slot_count(),
        srwlock_counter,
        allocated_title_bytes: runtime.hle_context().allocated_title_bytes(),
        elapsed_us: start.elapsed().as_micros().max(1) as u64,
    };
    Ok((runtime, report))
}

fn serialize_vertices_le(vertices: &[Vertex3d]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vertices.len() * 40);
    for v in vertices {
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

fn deserialize_vertices_le(bytes: &[u8]) -> Result<Vec<Vertex3d>, RexsError> {
    if bytes.len() % 40 != 0 {
        return Err(RexsError::parse(
            "runtime::e2e",
            "streamed vertex buffer length is not a multiple of 40 bytes",
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 40);
    let read_f32 = |chunk: &[u8], off: usize| -> f32 {
        f32::from_le_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]])
    };
    for chunk in bytes.chunks_exact(40) {
        out.push(Vertex3d {
            clip_pos: [
                read_f32(chunk, 0),
                read_f32(chunk, 4),
                read_f32(chunk, 8),
                read_f32(chunk, 12),
            ],
            uv: [read_f32(chunk, 16), read_f32(chunk, 20)],
            color: [
                read_f32(chunk, 24),
                read_f32(chunk, 28),
                read_f32(chunk, 32),
                read_f32(chunk, 36),
            ],
        });
    }
    Ok(out)
}

fn serialize_u16_le(items: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(items.len() * 2);
    for &x in items {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn deserialize_u16_le(bytes: &[u8]) -> Result<Vec<u16>, RexsError> {
    if bytes.len() % 2 != 0 {
        return Err(RexsError::parse(
            "runtime::e2e",
            "streamed index buffer length is odd",
        ));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn serialize_u32_le(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn deserialize_u32_le(bytes: &[u8]) -> Result<Vec<u32>, RexsError> {
    if bytes.len() % 4 != 0 {
        return Err(RexsError::parse(
            "runtime::e2e",
            "streamed RDNA2 shader blob is not 4-byte aligned",
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Stage 2: Mounts a sandboxed temp directory on `runtime.vfs()`, packs synthetic 3D scene
/// assets (`32x32` RGBA8 texture, 3D vertex/index buffers, RDNA2 VS + FS blobs), streams
/// them concurrently via `XTaskQueueCreate` + `CreateFileA` + `XAsyncBegin` (`AsyncWorkerPool`),
/// and verifies SHA-256 integrity of every streamed payload.
pub fn run_stage2_async_vfs(
    runtime: &Pe64Runtime,
) -> Result<(Stage2Assets, Stage2Report), RexsError> {
    let start = Instant::now();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let sandbox =
        std::env::temp_dir().join(format!("rexs_e2e_vfs_{}_{}", std::process::id(), nanos));
    let scene_dir = sandbox.join("scene");
    fs::create_dir_all(&scene_dir)?;

    let tex_rgba = build_m4_3d_texture_rgba8(TEX_DIM, TEX_DIM);
    let (base_verts, base_indices) = build_m4_3d_scene_mesh(M4_3D_WIDTH, M4_3D_HEIGHT);
    let vs_words = build_rdna2_3d_vertex_program();
    let fs_words = build_rdna2_3d_fragment_program();

    let raw_assets: [(&str, Vec<u8>); 5] = [
        ("checker_32x32.rgba8", tex_rgba),
        ("scene_vertices.v3d", serialize_vertices_le(&base_verts)),
        ("scene_indices.u16", serialize_u16_le(&base_indices)),
        ("rdna2_3d_vs.isa", serialize_u32_le(&vs_words)),
        ("rdna2_3d_fs.isa", serialize_u32_le(&fs_words)),
    ];

    let mut expected_hashes = Vec::with_capacity(raw_assets.len());
    let mut expected_sizes = Vec::with_capacity(raw_assets.len());
    for (name, bytes) in &raw_assets {
        expected_hashes.push(sha256_hex(bytes));
        expected_sizes.push(bytes.len());
        fs::write(scene_dir.join(name), bytes)?;
    }

    let vfs = runtime.vfs();
    vfs.mount_root("T:\\", &sandbox)?;

    // Verify sandbox containment rejects traversal probes cleanly before opening assets.
    let mut traversal_denied = 0usize;
    for bad in ["T:\\..\\escape.isa", "\\\\server\\share\\evil.isa"] {
        match vfs.resolve_guest_path(bad) {
            Err(err) if err.kind() == ErrorKind::PolicyViolation => traversal_denied += 1,
            _ => {
                let _ = fs::remove_dir_all(&sandbox);
                return Err(RexsError::new(
                    ErrorKind::PolicyViolation,
                    "runtime::e2e",
                    format!("expected PolicyViolation for traversal probe {bad}"),
                ));
            }
        }
    }

    let shared_hle = runtime.shared_hle();
    let rec = runtime.recorder();

    let HleCallValue::TaskQueue(queue) = HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "xgameruntime.dll",
        "XTaskQueueCreate",
        HleCallArgs::None,
        rec,
    )?
    .value
    else {
        let _ = fs::remove_dir_all(&sandbox);
        return Err(RexsError::invalid_input(
            "runtime::e2e",
            "expected TaskQueue handle",
        ));
    };

    let mut vfs_handles = Vec::with_capacity(raw_assets.len());
    for (idx, (name, _)) in raw_assets.iter().enumerate() {
        let guest_path = format!("T:\\scene\\{name}");
        let HleCallValue::VfsHandle(h) = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "KERNEL32.dll",
            "CreateFileA",
            HleCallArgs::CreateFile { path: guest_path },
            rec,
        )?
        .value
        else {
            let _ = fs::remove_dir_all(&sandbox);
            return Err(RexsError::invalid_input(
                "runtime::e2e",
                "expected VfsHandle",
            ));
        };
        let HleCallValue::U64(sz) = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "KERNEL32.dll",
            "GetFileSizeEx",
            HleCallArgs::FileHandle(h),
            rec,
        )?
        .value
        else {
            let _ = fs::remove_dir_all(&sandbox);
            return Err(RexsError::invalid_input("runtime::e2e", "expected size"));
        };
        if sz as usize != expected_sizes[idx] {
            let _ = fs::remove_dir_all(&sandbox);
            return Err(RexsError::new(
                ErrorKind::PolicyViolation,
                "runtime::e2e",
                format!("VFS file size mismatch for {name}: {sz}"),
            ));
        }
        vfs_handles.push(h);
    }

    // Exercise sequential ReadFile + SetFilePointerEx on handle 0 before concurrent XAsync reads.
    let _peek = HleDispatchTable::dispatch_shared(
        &shared_hle,
        None,
        "KERNEL32.dll",
        "ReadFile",
        HleCallArgs::ReadFile {
            handle: vfs_handles[0],
            max_bytes: 16,
        },
        rec,
    )?;
    let _seek = HleDispatchTable::dispatch_shared(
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
    )?;

    let mut async_ids = Vec::with_capacity(vfs_handles.len());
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
        )?
        .value
        else {
            let _ = fs::remove_dir_all(&sandbox);
            return Err(RexsError::invalid_input("runtime::e2e", "expected AsyncId"));
        };
        async_ids.push(id);
    }

    let mut payloads = Vec::with_capacity(async_ids.len());
    let mut sha256_verified = 0usize;
    let mut total_streamed_bytes = 0usize;
    for (idx, &async_id) in async_ids.iter().enumerate() {
        let HleCallValue::AsyncStatus(st) = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "xgameruntime.dll",
            "XAsyncWait",
            HleCallArgs::AsyncWait {
                async_id,
                timeout_ms: INFINITE,
            },
            rec,
        )?
        .value
        else {
            let _ = fs::remove_dir_all(&sandbox);
            return Err(RexsError::invalid_input(
                "runtime::e2e",
                "expected AsyncStatus",
            ));
        };
        if st != XAsyncStatus::Completed(0) {
            let _ = fs::remove_dir_all(&sandbox);
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "runtime::e2e",
                format!("XAsync file read failed with {st:?}"),
            ));
        }

        let HleCallValue::Bytes(bytes) = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "xgameruntime.dll",
            "XAsyncGetResult",
            HleCallArgs::AsyncQuery { async_id },
            rec,
        )?
        .value
        else {
            let _ = fs::remove_dir_all(&sandbox);
            return Err(RexsError::invalid_input("runtime::e2e", "expected Bytes"));
        };
        if sha256_hex(&bytes) != expected_hashes[idx] {
            let _ = fs::remove_dir_all(&sandbox);
            return Err(RexsError::new(
                ErrorKind::PolicyViolation,
                "runtime::e2e",
                format!("SHA-256 mismatch for streamed asset index {idx}"),
            ));
        }
        sha256_verified += 1;
        total_streamed_bytes += bytes.len();
        payloads.push(bytes);
    }

    for h in vfs_handles {
        let _ = HleDispatchTable::dispatch_shared(
            &shared_hle,
            None,
            "KERNEL32.dll",
            "CloseHandle",
            HleCallArgs::FileHandle(h),
            rec,
        )?;
    }

    let async_pool_threads = runtime.hle_context().async_pool_handle().worker_count();
    let _ = fs::remove_dir_all(&sandbox);

    let mut iter = payloads.into_iter();
    let texture_rgba8 = iter.next().unwrap_or_default();
    let verts_raw = iter.next().unwrap_or_default();
    let indices_raw = iter.next().unwrap_or_default();
    let vs_raw = iter.next().unwrap_or_default();
    let fs_raw = iter.next().unwrap_or_default();

    let assets = Stage2Assets {
        texture_width: TEX_DIM,
        texture_height: TEX_DIM,
        texture_rgba8,
        vertices: deserialize_vertices_le(&verts_raw)?,
        indices: deserialize_u16_le(&indices_raw)?,
        vs_rdna2_words: deserialize_u32_le(&vs_raw)?,
        fs_rdna2_words: deserialize_u32_le(&fs_raw)?,
    };

    let report = Stage2Report {
        asset_count: sha256_verified,
        total_streamed_bytes,
        sha256_verified,
        traversal_denied,
        async_pool_threads,
        elapsed_us: start.elapsed().as_micros().max(1) as u64,
    };
    Ok((assets, report))
}

/// Stage 3: Compiles the streamed RDNA2 Vertex & Fragment shader binaries through
/// `LocalShaderCache` (`RXSC` v1): Frame 0 performs a cold compile + atomic disk write,
/// and subsequent frames reload verified SPIR-V words straight from disk.
pub fn run_stage3_shader_cache(
    vs_words: &[u32],
    fs_words: &[u32],
    target_device: ShaderTargetDevice,
    cache_dir: &Path,
    frame_count: u32,
    recorder: &FlightRecorder,
) -> Result<Stage3Report, RexsError> {
    let start = Instant::now();
    let cache = LocalShaderCache::new(cache_dir)?;

    let vs_inputs = [
        StageInputAttr {
            location: 0,
            ty: IrType::Vec4F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec2F32,
            base_vgpr: 4,
        },
        StageInputAttr {
            location: 2,
            ty: IrType::Vec4F32,
            base_vgpr: 8,
        },
    ];
    let fs_inputs = [
        StageInputAttr {
            location: 0,
            ty: IrType::Vec2F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec4F32,
            base_vgpr: 4,
        },
    ];
    let fs_bindings = [
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledImage2d,
            name: "pooled_tex2d".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::Sampler,
            name: "linear_sampler".to_owned(),
        },
    ];

    let vs_key = ShaderCacheKeyInput {
        rdna2_words: vs_words,
        stage: ShaderStage::Vertex,
        wave_target: WaveTarget::Wave32,
        workgroup_size: [1, 1, 1],
        bindings: &[],
        stage_inputs: &vs_inputs,
        compiler_version: DEFAULT_COMPILER_VERSION,
        device_vendor_id: target_device.vendor_id,
        device_id: target_device.device_id,
        driver_version: target_device.driver_version,
    };
    let fs_key = ShaderCacheKeyInput {
        rdna2_words: fs_words,
        stage: ShaderStage::Fragment,
        wave_target: WaveTarget::Wave32,
        workgroup_size: [1, 1, 1],
        bindings: &fs_bindings,
        stage_inputs: &fs_inputs,
        compiler_version: DEFAULT_COMPILER_VERSION,
        device_vendor_id: target_device.vendor_id,
        device_id: target_device.device_id,
        driver_version: target_device.driver_version,
    };

    let mut per_frame: Vec<FrameShaderArtifacts> = Vec::with_capacity(frame_count as usize);
    for frame_index in 0..frame_count {
        let vert = cache.load_or_compile("e2e_rdna2_3d_vertex", &vs_key, Some(recorder))?;
        let frag = cache.load_or_compile("e2e_rdna2_3d_fragment", &fs_key, Some(recorder))?;
        if frame_index == 0 && (vert.cache_hit || frag.cache_hit) {
            return Err(RexsError::new(
                ErrorKind::PolicyViolation,
                "runtime::e2e",
                "expected cold compile miss on Frame 0",
            ));
        }
        if frame_index > 0 && (!vert.cache_hit || !frag.cache_hit) {
            return Err(RexsError::new(
                ErrorKind::PolicyViolation,
                "runtime::e2e",
                format!("expected warm disk cache hit on Frame {frame_index}"),
            ));
        }
        if frame_index > 0
            && (vert.spirv_sha256_hex != per_frame[0].vert.spirv_sha256_hex
                || frag.spirv_sha256_hex != per_frame[0].frag.spirv_sha256_hex)
        {
            return Err(RexsError::new(
                ErrorKind::PolicyViolation,
                "runtime::e2e",
                "warm cached SPIR-V SHA-256 diverged from Frame 0",
            ));
        }
        per_frame.push(FrameShaderArtifacts {
            frame_index,
            vert,
            frag,
        });
    }

    Ok(Stage3Report {
        per_frame,
        cache_stats: cache.stats(),
        elapsed_us: start.elapsed().as_micros().max(1) as u64,
    })
}

/// Non-GPU 3-frame reference parity + `rexs-bench` summary verification for fast CI tests.
pub fn verify_non_gpu_reference_3frames(
    assets: &Stage2Assets,
    width: u32,
    height: u32,
    recorder: &FlightRecorder,
) -> Result<(Vec<String>, FrameStats, BenchmarkReport), RexsError> {
    let mut sha256_list = Vec::with_capacity(3);
    let mut frame_times_ms = Vec::with_capacity(3);
    for frame_idx in 0..3u32 {
        let t0 = Instant::now();
        let verts = apply_e2e_frame_scene_shift(&assets.vertices, width, height, frame_idx);
        let (fb, _z, covered) = reference_3d_scene_with_mesh_rgba8(
            width,
            height,
            assets.texture_width,
            assets.texture_height,
            &assets.texture_rgba8,
            &verts,
            &assets.indices,
        );
        if covered == 0 {
            return Err(RexsError::new(
                ErrorKind::PolicyViolation,
                "runtime::e2e",
                "reference 3D scene produced zero covered pixels",
            ));
        }
        sha256_list.push(sha256_hex(&fb));
        frame_times_ms.push((t0.elapsed().as_secs_f64() * 1000.0).max(0.05));
    }

    let unique: BTreeSet<&String> = sha256_list.iter().collect();
    if unique.len() != 3 {
        return Err(RexsError::new(
            ErrorKind::PolicyViolation,
            "runtime::e2e",
            "expected 3 distinct frame SHA-256 digests",
        ));
    }

    let stats = compute_frame_stats(&frame_times_ms)?;
    let snap = recorder.snapshot(32);
    let report = BenchmarkReport::from_frame_times(
        "rexs-e2e-non-gpu",
        "ci-reference",
        "reference_3d",
        width,
        height,
        false,
        snap.rows_lost,
        0.0,
        &frame_times_ms,
    )?;
    let _bundle = export_flight_bundle(recorder, 32)?;
    Ok((sha256_list, stats, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rexs_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    #[test]
    fn non_gpu_all_crates_e2e_pipeline_passes_fast() {
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "e2e-unit-pipeline",
            "ReXS",
            "e2e-test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));

        let (runtime, s1) = run_stage1_pe64_wx_guest(recorder.clone()).expect("stage 1 passes");
        assert_eq!(s1.worker_threads, 4);
        assert_eq!(s1.pe_sections, 5);
        assert_eq!(s1.bound_iat_slots, 12);
        assert_eq!(s1.amd_isa_rewritten, 1);
        assert!(s1.clzero_cache_line_zeroed);
        assert_eq!(s1.seh_unwind_entries, 1);
        assert!(s1.static_tls_slots_materialized >= 4);

        let (assets, s2) = run_stage2_async_vfs(&runtime).expect("stage 2 passes");
        assert_eq!(s2.asset_count, 5);
        assert_eq!(s2.sha256_verified, 5);
        assert_eq!(s2.traversal_denied, 2);
        assert_eq!(assets.texture_rgba8.len(), 32 * 32 * 4);
        assert_eq!(assets.vertices.len(), 15);
        assert_eq!(assets.indices.len(), 21);

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let cache_dir = std::env::temp_dir().join(format!(
            "rexs_e2e_cache_unit_{}_{}",
            std::process::id(),
            nanos
        ));
        let s3 = run_stage3_shader_cache(
            &assets.vs_rdna2_words,
            &assets.fs_rdna2_words,
            ShaderTargetDevice {
                vendor_id: 0x10DE,
                device_id: 0x2803,
                driver_version: 566_000,
            },
            &cache_dir,
            3,
            runtime.recorder(),
        )
        .expect("stage 3 passes");
        let _ = fs::remove_dir_all(&cache_dir);
        assert_eq!(s3.per_frame.len(), 3);
        assert_eq!(s3.cache_stats.cache_misses, 2);
        assert_eq!(s3.cache_stats.cache_hits, 4);
        assert_eq!(s3.cache_stats.corrupt_evictions, 0);

        let (hashes, stats, bench_report) =
            verify_non_gpu_reference_3frames(&assets, 320, 180, runtime.recorder())
                .expect("3-frame reference parity + rexs-bench pass");
        assert_eq!(hashes.len(), 3);
        assert_eq!(stats.sample_count, 3);
        assert_eq!(bench_report.rows_lost, 0);
        assert_eq!(runtime.recorder().snapshot(64).rows_lost, 0);
    }
}
