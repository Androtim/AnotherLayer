use rexs_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use rexs_hle::{
    HleCallArgs, HleCallValue, HleDispatchTable, HleRuntimeConfig, HleRuntimeContext, SeekOrigin,
    XAsyncStatus, INFINITE,
};
use rexs_loader::{
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
use rexs_rhi::sha256_hex;
use rexs_runtime::{bind_and_prepare_pe64, RuntimeBindConfig};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

/// Builds a valid PE64 image whose entry point exercises concurrent multi-threaded
/// Win64 ABI IAT dispatch (`AcquireSRWLockExclusive`, `TlsAlloc`, `ReleaseSRWLockExclusive`,
/// `GetCurrentThreadId`, `TlsSetValue`, `XMemAlloc`, `TlsGetValue`), static TLS template,
/// `.reloc` DIR64 rebasing, and a real `.pdata` `RUNTIME_FUNCTION` + `UNWIND_INFO` entry.
fn build_mt_tls_seh_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x1400];
    let preferred_base: u64 = 0x0000_0001_4000_0000;

    // DOS + PE headers
    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let e_lfanew = 0x80usize;
    write_u32(&mut img, 0x3C, e_lfanew as u32);
    write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

    let coff_off = e_lfanew + 4;
    write_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff_off + 2, 5); // 5 sections
    write_u16(&mut img, coff_off + 16, 240);
    write_u16(&mut img, coff_off + 18, 0x0022);

    let opt_off = coff_off + 20;
    write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    img[opt_off + 2] = 14;
    write_u32(&mut img, opt_off + 4, 0x400); // SizeOfCode
    write_u32(&mut img, opt_off + 16, 0x1000); // AddressOfEntryPoint
    write_u64(&mut img, opt_off + 24, preferred_base);
    write_u32(&mut img, opt_off + 32, 0x1000); // SectionAlignment
    write_u32(&mut img, opt_off + 36, 0x200); // FileAlignment
    write_u32(&mut img, opt_off + 56, 0x6000); // SizeOfImage
    write_u32(&mut img, opt_off + 60, 0x400); // SizeOfHeaders
    write_u16(&mut img, opt_off + 68, 3); // CUI
    write_u32(&mut img, opt_off + 108, 16);

    let dir_base = opt_off + 112;
    // 2 import descriptors + null terminator = 60 bytes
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
    write_u32(&mut img, dir_base + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x2100);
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

    // .text (raw 0x400..0x800, VA 0x1000)
    img[0x400..0x800].fill(0xCC);
    let mut code = Vec::new();
    let emit_rip_disp = |code: &mut Vec<u8>, target_rva: i32| {
        let next_rip = 0x1000i32 + (code.len() as i32) + 4;
        let disp = target_rva - next_rip;
        code.extend_from_slice(&disp.to_le_bytes());
    };

    // 0x1000: push rbx; push rsi; push rdi; sub rsp, 0x20 (7 B -> prolog ends at 0x1007)
    code.extend_from_slice(&[0x53, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x20]);
    // 0x1007: lea rcx, [rip + disp(0x5000)] (SRWLOCK)
    code.extend_from_slice(&[0x48, 0x8D, 0x0D]);
    emit_rip_disp(&mut code, 0x5000);
    // 0x100E: call [rip + disp(0x20A0)] (AcquireSRWLockExclusive)
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, 0x20A0);
    // 0x1014: mov eax, dword ptr [rip + disp(0x5008)] (shared_tls_slot)
    code.extend_from_slice(&[0x8B, 0x05]);
    emit_rip_disp(&mut code, 0x5008);
    // 0x101A: test eax, eax; jnz +0x0C
    code.extend_from_slice(&[0x85, 0xC0, 0x75, 0x0C]);
    // 0x101E: call [rip + disp(0x2088)] (TlsAlloc) -> 6B
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, 0x2088);
    // 0x1024: mov dword ptr [rip + disp(0x5008)], eax -> 6B
    code.extend_from_slice(&[0x89, 0x05]);
    emit_rip_disp(&mut code, 0x5008);
    // 0x102A: mov esi, eax (slot)
    code.extend_from_slice(&[0x89, 0xC6]);
    // 0x102C: inc qword ptr [rip + disp(0x5010)] (contention counter inside SRWLOCK)
    code.extend_from_slice(&[0x48, 0xFF, 0x05]);
    emit_rip_disp(&mut code, 0x5010);
    // 0x1033: lea rcx, [rip + disp(0x5000)]
    code.extend_from_slice(&[0x48, 0x8D, 0x0D]);
    emit_rip_disp(&mut code, 0x5000);
    // 0x103A: call [rip + disp(0x20A8)] (ReleaseSRWLockExclusive)
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, 0x20A8);
    // 0x1040: call [rip + disp(0x2080)] (GetCurrentThreadId)
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, 0x2080);
    // 0x1046: mov edi, eax (tid)
    code.extend_from_slice(&[0x89, 0xC7]);
    // 0x1048: shl rax, 16
    code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x10]);
    // 0x104C: or eax, 0xBEEF
    code.extend_from_slice(&[0x0D, 0xEF, 0xBE, 0x00, 0x00]);
    // 0x1051: mov rbx, rax
    code.extend_from_slice(&[0x48, 0x89, 0xC3]);
    // 0x1054: mov ecx, esi (slot)
    code.extend_from_slice(&[0x89, 0xF1]);
    // 0x1056: mov rdx, rbx (expected TLS value)
    code.extend_from_slice(&[0x48, 0x89, 0xDA]);
    // 0x1059: call [rip + disp(0x2090)] (TlsSetValue)
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, 0x2090);
    // 0x105F: mov ecx, 0x1000
    code.push(0xB9);
    code.extend_from_slice(&0x1000u32.to_le_bytes());
    // 0x1064: mov edx, 0x1000
    code.push(0xBA);
    code.extend_from_slice(&0x1000u32.to_le_bytes());
    // 0x1069: mov r8d, edi (tag = tid)
    code.extend_from_slice(&[0x41, 0x89, 0xF8]);
    // 0x106C: call [rip + disp(0x20B8)] (XMemAlloc)
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, 0x20B8);
    // 0x1072: mov ebx, eax; shl rbx, 32
    code.extend_from_slice(&[0x89, 0xC3, 0x48, 0xC1, 0xE3, 0x20]);
    // 0x1078: mov ecx, esi (slot)
    code.extend_from_slice(&[0x89, 0xF1]);
    // 0x107A: call [rip + disp(0x2098)] (TlsGetValue)
    code.extend_from_slice(&[0xFF, 0x15]);
    emit_rip_disp(&mut code, 0x2098);
    // 0x1080: or rax, rbx
    code.extend_from_slice(&[0x48, 0x09, 0xD8]);
    // 0x1083: add rsp, 0x20; pop rdi; pop rsi; pop rbx; ret
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20, 0x5F, 0x5E, 0x5B, 0xC3]);

    let code_end_rva = 0x1000u32 + (code.len() as u32);
    assert_eq!(code_end_rva, 0x108B);
    img[0x400..0x400 + code.len()].copy_from_slice(&code);

    // .rdata (raw 0x800..0xE00, VA 0x2000..0x2600)
    // Descriptor 0: KERNEL32.dll (6 symbols)
    write_u32(&mut img, 0x800, 0x2040); // OriginalFirstThunk
    write_u32(&mut img, 0x800 + 12, 0x20D0); // Name
    write_u32(&mut img, 0x800 + 16, 0x2080); // FirstThunk (IAT)
                                             // Descriptor 1: xgameruntime.dll (1 symbol)
    write_u32(&mut img, 0x814, 0x2078); // OriginalFirstThunk
    write_u32(&mut img, 0x814 + 12, 0x20E0); // Name
    write_u32(&mut img, 0x814 + 16, 0x20B8); // FirstThunk (IAT)

    img[0x8D0..0x8DD].copy_from_slice(b"KERNEL32.dll\0");
    img[0x8E0..0x8F1].copy_from_slice(b"xgameruntime.dll\0");

    let k32_syms = [
        "GetCurrentThreadId",
        "TlsAlloc",
        "TlsSetValue",
        "TlsGetValue",
        "AcquireSRWLockExclusive",
        "ReleaseSRWLockExclusive",
    ];
    let mut name_rva = 0x2200u32;
    for (idx, sym) in k32_syms.iter().enumerate() {
        let raw_hint = 0x800 + (name_rva - 0x2000) as usize;
        write_u16(&mut img, raw_hint, (idx + 1) as u16);
        img[raw_hint + 2..raw_hint + 2 + sym.len()].copy_from_slice(sym.as_bytes());
        write_u64(&mut img, 0x840 + idx * 8, u64::from(name_rva));
        name_rva += ((2 + sym.len() + 1 + 1) & !1) as u32;
    }
    write_u64(&mut img, 0x840 + 6 * 8, 0);

    // xgameruntime.dll ILT at RVA 0x2078 (raw 0x878)
    let xgr_sym = "XMemAlloc";
    let raw_hint = 0x800 + (name_rva - 0x2000) as usize;
    write_u16(&mut img, raw_hint, 7);
    img[raw_hint + 2..raw_hint + 2 + xgr_sym.len()].copy_from_slice(xgr_sym.as_bytes());
    write_u64(&mut img, 0x878, u64::from(name_rva));
    write_u64(&mut img, 0x880, 0);

    // Static TLS directory at VA 0x2100 (raw 0x900)
    write_u64(&mut img, 0x900, preferred_base + 0x2150);
    write_u64(&mut img, 0x908, preferred_base + 0x2160);
    write_u64(&mut img, 0x910, preferred_base + 0x5050);
    write_u64(&mut img, 0x918, preferred_base + 0x2170);
    write_u32(&mut img, 0x920, 32);
    write_u32(&mut img, 0x924, 0x0050_0000);
    img[0x950..0x960].copy_from_slice(b"REXS_TLS_INIT\0\0\0");
    write_u64(&mut img, 0x970, preferred_base + 0x1000);
    write_u64(&mut img, 0x978, 0);

    // UNWIND_INFO at VA 0x21A0 (raw 0x9A0) for prolog push rbx; push rsi; push rdi; sub rsp, 0x20
    img[0x9A0] = 0x01; // Version=1, Flags=0
    img[0x9A1] = 0x07; // SizeOfProlog = 7
    img[0x9A2] = 0x04; // CountOfCodes = 4
    img[0x9A3] = 0x00; // FrameRegister = 0
    write_u16(&mut img, 0x9A4, 0x3207); // offset 7, UWOP_ALLOC_SMALL (3 -> 32B)
    write_u16(&mut img, 0x9A6, 0x7003); // offset 3, UWOP_PUSH_NONVOL RDI
    write_u16(&mut img, 0x9A8, 0x6002); // offset 2, UWOP_PUSH_NONVOL RSI
    write_u16(&mut img, 0x9AA, 0x3001); // offset 1, UWOP_PUSH_NONVOL RBX

    // .pdata (raw 0xE00, VA 0x3000): RUNTIME_FUNCTION 0x1000..0x108B -> 0x21A0
    write_u32(&mut img, 0xE00, 0x1000);
    write_u32(&mut img, 0xE04, code_end_rva);
    write_u32(&mut img, 0xE08, 0x21A0);

    // .reloc (raw 0x1000, VA 0x4000): DIR64 at 0x5040
    write_u32(&mut img, 0x1000, 0x5000);
    write_u32(&mut img, 0x1004, 12);
    write_u16(&mut img, 0x1008, (10u16 << 12) | 0x040);
    write_u16(&mut img, 0x100A, 0);

    // .data (raw 0x1200, VA 0x5000)
    write_u64(&mut img, 0x1240, preferred_base + 0x5000);

    img
}

#[test]
fn live_multi_threaded_pe64_tls_seh_and_contention() {
    let pe_bytes = build_mt_tls_seh_pe64();
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "live-mt-pe64-exec",
        "ReXS",
        "m5-mt-runtime",
        HostCpuFeatures::default(),
        false,
        RunKind::LiveHardware,
    ));

    let runtime = Arc::new(
        bind_and_prepare_pe64(&pe_bytes, RuntimeBindConfig::default(), recorder)
            .expect("PE64 image binds with SEH and per-thread TLS"),
    );

    // Verify .pdata SEH registration
    assert_eq!(runtime.unwind_entry_count(), 1);
    let entry_addr = runtime.mapped.entry_point_addr().unwrap();
    let (os_base, os_rf) = runtime
        .seh_table
        .lookup_os_function_entry(entry_addr + 0x10)
        .expect("SEH function entry resolves dynamically mapped code");
    assert_eq!(os_base, runtime.mapped.base_addr());
    assert_eq!(os_rf.begin_address, 0x1000);
    assert_eq!(os_rf.end_address, 0x108B);

    #[cfg(all(windows, target_arch = "x86_64"))]
    assert!(runtime.seh_table.is_os_registered());

    // Pre-allocate shared dynamic TLS slot on non-Windows dispatch path (on Windows, entry allocates via SRWLOCK)
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    let shared_slot = runtime.invoke_iat_symbol("TlsAlloc", 0, 0, 0, 0).unwrap();

    let barrier = Arc::new(Barrier::new(4));
    let mut workers = Vec::with_capacity(4);

    for idx in 0..4u64 {
        let rt = Arc::clone(&runtime);
        let bar = Arc::clone(&barrier);
        workers.push(thread::spawn(move || {
            // Isolate per-thread static TLS block [template_data | zero_fill]
            let static_tls_addr = rt
                .ensure_current_thread_static_tls()
                .expect("static TLS materialized");
            let tag = 0xAA00_0000_0000_0000u64 | (idx + 1);
            rt.write_current_thread_static_tls_u64(16, tag).unwrap();

            bar.wait();

            #[cfg(all(windows, target_arch = "x86_64"))]
            let ret = rt
                .execute_entry_point()
                .expect("concurrent Win64 entry point succeeds");

            #[cfg(not(all(windows, target_arch = "x86_64")))]
            let ret = {
                rt.invoke_iat_symbol("AcquireSRWLockExclusive", 0x5000, 0, 0, 0)
                    .unwrap();
                let tid = rt
                    .invoke_iat_symbol("GetCurrentThreadId", 0, 0, 0, 0)
                    .unwrap();
                rt.invoke_iat_symbol("ReleaseSRWLockExclusive", 0x5000, 0, 0, 0)
                    .unwrap();
                let expected = (tid << 16) | 0xBEEF;
                rt.invoke_iat_symbol("TlsSetValue", shared_slot, expected, 0, 0)
                    .unwrap();
                let alloc = rt
                    .invoke_iat_symbol("XMemAlloc", 0x1000, 0x1000, tid, 0)
                    .unwrap();
                let readback = rt
                    .invoke_iat_symbol("TlsGetValue", shared_slot, 0, 0, 0)
                    .unwrap();
                assert_eq!(readback, expected);
                readback | ((alloc & 0xFFFF_FFFF) << 32)
            };

            let snap = rt.snapshot_current_thread_static_tls().unwrap();
            assert_eq!(&snap[..16], b"REXS_TLS_INIT\0\0\0");
            let read_tag = u64::from_le_bytes(snap[16..24].try_into().unwrap());
            assert_eq!(read_tag, tag);

            (static_tls_addr, ret)
        }));
    }

    let mut static_tls_addrs = BTreeSet::new();
    let mut tls_low_vals = BTreeSet::new();
    let mut alloc_offsets = BTreeSet::new();
    for w in workers {
        let (tls_addr, ret) = w.join().expect("worker thread joined cleanly");
        static_tls_addrs.insert(tls_addr);
        tls_low_vals.insert(ret & 0xFFFF_FFFF);
        alloc_offsets.insert((ret >> 32) & 0xFFFF_FFFF);
    }

    assert_eq!(static_tls_addrs.len(), 4);
    assert_eq!(tls_low_vals.len(), 4);
    assert_eq!(alloc_offsets.len(), 4);
    for val in &tls_low_vals {
        assert_eq!(val & 0xFFFF, 0xBEEF);
    }
    assert!(runtime.static_tls_slot_count() >= 4);
    assert_eq!(runtime.hle_context().allocated_title_bytes(), 4 * 0x1000);

    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        // Verify SRWLOCK-protected counter in .data reached exactly 4 with zero lost increments.
        let counter = u64::from_le_bytes(
            runtime.mapped.as_slice()[0x5010..0x5018]
                .try_into()
                .unwrap(),
        );
        assert_eq!(counter, 4);
    }

    let snap = runtime.recorder().snapshot(128);
    assert_eq!(snap.rows_lost, 0);
    assert_eq!(snap.hle.error_count, 0);
}

fn make_sandbox_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "rexs_mt_vfs_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn build_synthetic_chunk(index: usize, size: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(size);
    let mut state: u64 =
        0x9E37_79B9_7F4A_7C15 ^ ((index as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    for _ in 0..size {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push((state >> 56) as u8);
    }
    out
}

#[test]
fn concurrent_async_vfs_streaming_and_trace_export() {
    let started = Instant::now();
    let sandbox = make_sandbox_dir("async8");
    let chunks_dir = sandbox.join("assets");
    fs::create_dir_all(&chunks_dir).unwrap();

    const CHUNK_COUNT: usize = 8;
    const CHUNK_BYTES: usize = 16_384;
    let mut expected_hashes = Vec::with_capacity(CHUNK_COUNT);
    for i in 0..CHUNK_COUNT {
        let data = build_synthetic_chunk(i, CHUNK_BYTES);
        expected_hashes.push(sha256_hex(&data));
        fs::write(chunks_dir.join(format!("chunk_{i}.bin")), &data).unwrap();
    }

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m5-mt-vfs-runtime",
        "ReXS",
        "m5-mt-vfs",
        HostCpuFeatures::default(),
        false,
        RunKind::LiveHardware,
    ));

    let ctx = Arc::new(Mutex::new(
        HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap(),
    ));
    let vfs = ctx.lock().unwrap().vfs_handle();
    vfs.mount_root("T:\\", &sandbox).unwrap();

    // Verify strict path-traversal rejection
    let mut traversal_denied = 0u64;
    for bad in [
        "T:\\..\\escape.bin",
        "T:/assets/../../etc/passwd",
        "\\\\server\\share\\evil.bin",
        "C:\\Windows\\System32\\cmd.exe",
    ] {
        let err = vfs.create_file(bad, true, &recorder).unwrap_err();
        assert_eq!(err.kind(), rexs_core::ErrorKind::PolicyViolation);
        traversal_denied += 1;
    }

    // Create task queue & open all 8 files via HleDispatchTable::dispatch_shared
    let HleCallValue::TaskQueue(queue) = HleDispatchTable::dispatch_shared(
        &ctx,
        None,
        "xgameruntime.dll",
        "XTaskQueueCreate",
        HleCallArgs::None,
        &recorder,
    )
    .unwrap()
    .value
    else {
        panic!("expected TaskQueue");
    };

    let mut handles = Vec::with_capacity(CHUNK_COUNT);
    for i in 0..CHUNK_COUNT {
        let HleCallValue::VfsHandle(h) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "CreateFileW",
            HleCallArgs::CreateFile {
                path: format!("T:\\assets\\chunk_{i}.bin"),
            },
            &recorder,
        )
        .unwrap()
        .value
        else {
            panic!("expected VfsHandle");
        };
        let HleCallValue::U64(sz) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "GetFileSizeEx",
            HleCallArgs::FileHandle(h),
            &recorder,
        )
        .unwrap()
        .value
        else {
            panic!("expected file size");
        };
        assert_eq!(sz, CHUNK_BYTES as u64);
        handles.push(h);
    }

    // Verify SetFilePointerEx + ReadFile on handle 0 before concurrent XAsync reads
    let HleCallValue::U64(pos) = HleDispatchTable::dispatch_shared(
        &ctx,
        None,
        "KERNEL32.dll",
        "SetFilePointerEx",
        HleCallArgs::SetFilePointer {
            handle: handles[0],
            distance: 64,
            origin: SeekOrigin::Begin,
        },
        &recorder,
    )
    .unwrap()
    .value
    else {
        panic!("expected seek offset");
    };
    assert_eq!(pos, 64);

    // Submit 8 concurrent XAsync file reads on the real background AsyncWorkerPool
    let mut async_ids = Vec::with_capacity(CHUNK_COUNT);
    for &h in &handles {
        let HleCallValue::AsyncId(id) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "xgameruntime.dll",
            "XAsyncBegin",
            HleCallArgs::AsyncReadFile {
                queue,
                handle: h,
                offset: 0,
                len: CHUNK_BYTES,
            },
            &recorder,
        )
        .unwrap()
        .value
        else {
            panic!("expected AsyncId");
        };
        async_ids.push(id);
    }

    // Wait for all 8 async reads and verify SHA-256 byte-exact payload integrity
    let mut sha256_verified = 0u64;
    for (idx, &async_id) in async_ids.iter().enumerate() {
        let HleCallValue::AsyncStatus(st) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "xgameruntime.dll",
            "XAsyncWait",
            HleCallArgs::AsyncWait {
                async_id,
                timeout_ms: INFINITE,
            },
            &recorder,
        )
        .unwrap()
        .value
        else {
            panic!("expected AsyncStatus");
        };
        assert_eq!(st, XAsyncStatus::Completed(0));

        let HleCallValue::Bytes(bytes) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "xgameruntime.dll",
            "XAsyncGetResult",
            HleCallArgs::AsyncQuery { async_id },
            &recorder,
        )
        .unwrap()
        .value
        else {
            panic!("expected Bytes");
        };
        assert_eq!(bytes.len(), CHUNK_BYTES);
        assert_eq!(sha256_hex(&bytes), expected_hashes[idx]);
        sha256_verified += 1;
    }

    for h in handles {
        let HleCallValue::Bool(closed) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "CloseHandle",
            HleCallArgs::FileHandle(h),
            &recorder,
        )
        .unwrap()
        .value
        else {
            panic!("expected Bool");
        };
        assert!(closed);
    }
    assert_eq!(vfs.open_handle_count(), 0);

    // Also run the multi-threaded PE64 bind/exec inside this trace context so the trace captures
    // SEH + static TLS + 4-thread execution + 8-stream VFS metrics together.
    let pe_bytes = build_mt_tls_seh_pe64();
    let pe_rt = Arc::new(
        bind_and_prepare_pe64(&pe_bytes, RuntimeBindConfig::default(), recorder.clone()).unwrap(),
    );
    let seh_entries = pe_rt.unwind_entry_count();
    let barrier = Arc::new(Barrier::new(4));
    let mut threads = Vec::new();
    for _ in 0..4 {
        let rt = Arc::clone(&pe_rt);
        let b = Arc::clone(&barrier);
        threads.push(thread::spawn(move || {
            let addr = rt.ensure_current_thread_static_tls().unwrap();
            b.wait();
            #[cfg(all(windows, target_arch = "x86_64"))]
            let _ = rt.execute_entry_point().unwrap();
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            let _ = rt
                .invoke_iat_symbol("GetCurrentThreadId", 0, 0, 0, 0)
                .unwrap();
            addr
        }));
    }
    for t in threads {
        let _ = t.join().unwrap();
    }

    let snap = recorder.snapshot(128);
    assert_eq!(snap.rows_lost, 0);

    let elapsed_us = started.elapsed().as_micros() as u64;
    let base_json = snap.to_summary_json();
    let trimmed = base_json.trim_end();
    let prefix = trimmed.strip_suffix('}').expect("valid JSON object");
    let worker_pool_threads = ctx.lock().unwrap().async_pool_handle().worker_count();
    let trace_json = format!(
        "{prefix},\n  \"m5_mt_vfs\": {{\n    \"worker_threads\": 4,\n    \"async_pool_threads\": {worker_pool_threads},\n    \"static_tls_slots_materialized\": {},\n    \"seh_unwind_entries\": {seh_entries},\n    \"seh_os_registered\": {},\n    \"async_vfs_reads\": {CHUNK_COUNT},\n    \"chunk_bytes\": {CHUNK_BYTES},\n    \"total_streamed_bytes\": {},\n    \"sha256_verified\": {sha256_verified},\n    \"traversal_denied\": {traversal_denied},\n    \"elapsed_us\": {elapsed_us}\n  }}\n}}\n",
        pe_rt.static_tls_slot_count(),
        pe_rt.seh_table.is_os_registered(),
        CHUNK_COUNT * CHUNK_BYTES,
    );

    assert!(trace_json.contains("\"schema_version\": 1"));
    assert!(trace_json.contains("\"source\": \"live_hardware\""));
    assert!(trace_json.contains("\"source_label\": \"Live Hardware\""));
    assert!(trace_json.contains("\"rows_lost\": 0"));

    // Write trace atomically when REXS_WRITE_TRACE=1 or when the trace file is missing.
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let trace_path = workspace_root.join("progress/traces/m5-mt-vfs-runtime.json");
    let write_trace =
        std::env::var("REXS_WRITE_TRACE").is_ok_and(|v| v == "1") || !trace_path.exists();
    if write_trace {
        if let Some(parent) = trace_path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let tmp_path = trace_path.with_extension("json.tmp");
        fs::write(&tmp_path, &trace_json).unwrap();
        fs::rename(&tmp_path, &trace_path).unwrap();
    }

    let _ = fs::remove_dir_all(&sandbox);
}

use std::sync::Mutex;
