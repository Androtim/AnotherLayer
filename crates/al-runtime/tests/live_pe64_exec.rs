use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_loader::{
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
use al_runtime::{bind_and_prepare_pe64, PageProtection, RuntimeBindConfig};

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

/// Synthesizes a minimal valid PE64 executable in memory containing:
/// - `.text` (`VA 0x1000`): real x86-64 code using relocated pointer, `CLZERO` (`0F 01 FC`),
///   and two indirect `CALL [rip + disp32]` IAT calls (`XSystemGetDeviceType`, `XMemAlloc`),
///   plus `0xCC` slack for `.pdata` relay + lowering stub.
/// - `.rdata` (`VA 0x2000`): Import Directory (`xgameruntime.dll`), IAT (`0x2080`),
///   and `IMAGE_TLS_DIRECTORY64` (`0x2100`) with template + 2 callback RVAs.
/// - `.pdata` (`VA 0x3000`): `RUNTIME_FUNCTION` covering entry function (`0x1000..0x1037`).
/// - `.reloc` (`VA 0x4000`): `DIR64` relocation fixing `.data` pointer at `RVA 0x5040`.
/// - `.data` (`VA 0x5000`): `0xAA`-filled 64-byte cache line target + relocated pointer + TLS index slot.
fn build_live_exec_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0xE00];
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
    write_u32(&mut img, opt_off + 4, 0x200); // SizeOfCode
    write_u32(&mut img, opt_off + 16, 0x1000); // AddressOfEntryPoint
    write_u64(&mut img, opt_off + 24, preferred_base);
    write_u32(&mut img, opt_off + 32, 0x1000); // SectionAlignment
    write_u32(&mut img, opt_off + 36, 0x200); // FileAlignment
    write_u32(&mut img, opt_off + 56, 0x6000); // SizeOfImage
    write_u32(&mut img, opt_off + 60, 0x400); // SizeOfHeaders
    write_u16(&mut img, opt_off + 68, 3); // CUI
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

    // .text (raw 0x400, VA 0x1000): pre-fill with 0xCC for relay/stub slack
    img[0x400..0x600].fill(0xCC);
    let mut code = Vec::new();
    // 0x1000: push rbx (1 B)
    code.push(0x53);
    // 0x1001: sub rsp, 0x20 (4 B)
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x20]);
    // 0x1005: mov rax, qword ptr [rip + disp32] -> RVA 0x5040 (7 B, next RIP = 0x100C)
    let disp_data_ptr: i32 = 0x5040 - 0x100C;
    code.extend_from_slice(&[0x48, 0x8B, 0x05]);
    code.extend_from_slice(&disp_data_ptr.to_le_bytes());
    // 0x100C: clzero (3 B, AMD-only -> eagerly rewritten before RX lock!)
    code.extend_from_slice(&[0x0F, 0x01, 0xFC]);
    // 0x100F: call qword ptr [rip + disp32] -> IAT[0] XSystemGetDeviceType at 0x2080 (next RIP = 0x1015)
    let disp_iat0: i32 = 0x2080 - 0x1015;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp_iat0.to_le_bytes());
    // 0x1015: mov rbx, rax (3 B)
    code.extend_from_slice(&[0x48, 0x89, 0xC3]);
    // 0x1018: mov ecx, 0x2000 (5 B)
    code.push(0xB9);
    code.extend_from_slice(&0x2000u32.to_le_bytes());
    // 0x101D: mov edx, 0x1000 (5 B)
    code.push(0xBA);
    code.extend_from_slice(&0x1000u32.to_le_bytes());
    // 0x1022: mov r8d, 0x42 (6 B)
    code.extend_from_slice(&[0x41, 0xB8]);
    code.extend_from_slice(&0x42u32.to_le_bytes());
    // 0x1028: call qword ptr [rip + disp32] -> IAT[1] XMemAlloc at 0x2088 (next RIP = 0x102E)
    let disp_iat1: i32 = 0x2088 - 0x102E;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp_iat1.to_le_bytes());
    // 0x102E: add rax, rbx (3 B)
    code.extend_from_slice(&[0x48, 0x01, 0xD8]);
    // 0x1031: add rsp, 0x20; pop rbx; ret (6 B) -> ends at 0x1037
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]);
    assert_eq!(code.len(), 0x37);
    img[0x400..0x400 + code.len()].copy_from_slice(&code);

    // .rdata (raw 0x600, VA 0x2000)
    write_u32(&mut img, 0x600, 0x2040); // OriginalFirstThunk
    write_u32(&mut img, 0x600 + 12, 0x2060); // Name
    write_u32(&mut img, 0x600 + 16, 0x2080); // FirstThunk (IAT)
                                             // ILT at 0x2040 (raw 0x640)
    write_u64(&mut img, 0x640, 0x20A0);
    write_u64(&mut img, 0x648, 0x20C0);
    write_u64(&mut img, 0x650, 0);
    // DLL name at 0x2060 (raw 0x660)
    img[0x660..0x671].copy_from_slice(b"xgameruntime.dll\0");
    // Hint/Name entries
    write_u16(&mut img, 0x6A0, 1);
    img[0x6A2..0x6B7].copy_from_slice(b"XSystemGetDeviceType\0");
    write_u16(&mut img, 0x6C0, 2);
    img[0x6C2..0x6CC].copy_from_slice(b"XMemAlloc\0");

    // Static TLS directory at VA 0x2100 (raw 0x700)
    write_u64(&mut img, 0x700, preferred_base + 0x2150);
    write_u64(&mut img, 0x708, preferred_base + 0x2160);
    write_u64(&mut img, 0x710, preferred_base + 0x5050); // AddressOfIndex in .data
    write_u64(&mut img, 0x718, preferred_base + 0x2170);
    write_u32(&mut img, 0x720, 32); // SizeOfZeroFill
    write_u32(&mut img, 0x724, 0x0050_0000); // 16-byte align
    img[0x750..0x760].copy_from_slice(b"AL_TLS_INIT\0\0\0\0\0");
    write_u64(&mut img, 0x770, preferred_base + 0x1000);
    write_u64(&mut img, 0x778, preferred_base + 0x1031);
    write_u64(&mut img, 0x780, 0);

    // .pdata (raw 0x800, VA 0x3000): RUNTIME_FUNCTION 0x1000..0x1037
    write_u32(&mut img, 0x800, 0x1000);
    write_u32(&mut img, 0x804, 0x1037);
    write_u32(&mut img, 0x808, 0x21A0);

    // .reloc (raw 0xA00, VA 0x4000): page 0x5000, size 12, DIR64 at 0x040 + ABSOLUTE pad
    write_u32(&mut img, 0xA00, 0x5000);
    write_u32(&mut img, 0xA04, 12);
    write_u16(&mut img, 0xA08, (10u16 << 12) | 0x040);
    write_u16(&mut img, 0xA0A, 0);

    // .data (raw 0xC00, VA 0x5000): 64-byte cache line filled with 0xAA, plus pointer at 0x5040
    img[0xC00..0xC40].fill(0xAA);
    write_u64(&mut img, 0xC40, preferred_base + 0x5000);

    img
}

#[test]
fn maps_relocates_patches_binds_wx_and_executes_pe64_end_to_end() {
    let pe_bytes = build_live_exec_pe64();
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "live-pe64-exec",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));

    let mut runtime = bind_and_prepare_pe64(&pe_bytes, RuntimeBindConfig::default(), recorder)
        .expect("PE64 image binds and enforces W^X cleanly");

    // Verify W^X page protections: .text = RX, .rdata/.pdata/.reloc = R, .data = RW (never RWX).
    assert!(runtime.mapped.is_wx_finalized());
    assert!(runtime.mapped.as_mut_slice().is_err());
    let text_prot = runtime
        .mapped
        .section_protections()
        .iter()
        .find(|s| s.name == ".text")
        .unwrap();
    assert_eq!(text_prot.protection, PageProtection::ExecuteRead);
    let data_prot = runtime
        .mapped
        .section_protections()
        .iter()
        .find(|s| s.name == ".data")
        .unwrap();
    assert_eq!(data_prot.protection, PageProtection::ReadWrite);

    // Verify .reloc rebased the DIR64 pointer at RVA 0x5040 to actual_base + 0x5000.
    assert_eq!(runtime.reloc_report.dir64_count, 1);
    assert_ne!(runtime.reloc_report.delta, 0);
    let mapped_ro = runtime.mapped.as_slice();
    let relocated_ptr = u64::from_le_bytes(mapped_ro[0x5040..0x5048].try_into().unwrap());
    assert_eq!(relocated_ptr, runtime.mapped.base_addr() + 0x5000);

    // Verify static TLS template, zero-fill, and callbacks.
    let tls = runtime.tls.as_ref().expect("static TLS bound");
    assert_eq!(tls.template_bytes, b"AL_TLS_INIT\0\0\0\0\0");
    assert_eq!(tls.zero_fill_bytes, 32);
    assert_eq!(tls.thread_slot_bytes, 48);
    assert_eq!(tls.callback_rvas, vec![0x1000, 0x1031]);

    // Verify eager .pdata AMD-ISA patching of CLZERO.
    assert_eq!(runtime.pdata_scan.detected_sites.len(), 1);
    assert_eq!(runtime.isa_rewrite_plan.rewritten_inline_or_trampoline, 1);

    // Verify IAT slots bound.
    assert_eq!(runtime.bound_iat.len(), 2);
    assert_eq!(runtime.bound_iat[0].symbol_name, "XSystemGetDeviceType");
    assert_eq!(runtime.bound_iat[1].symbol_name, "XMemAlloc");

    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        // Execute the mapped x86-64 entry point natively!
        // Returns XMemAlloc(0x2000, 0x1000, 0x42) + XSystemGetDeviceType()
        // = 0x0000_0100_0000_0000 + 6 = 0x0000_0100_0000_0006.
        let ret = runtime
            .execute_entry_point()
            .expect("native Win64 entry point executes cleanly");
        assert_eq!(ret, 0x0000_0100_0000_0006);

        let report = runtime.report(true, ret);
        assert!(report.wx_finalized);
        assert_eq!(report.bound_iat_slots, 2);
        assert_eq!(report.tls_callbacks_count, 2);
        assert_eq!(report.amd_isa_rewritten, 1);
        assert!(report.native_executed);
        assert_eq!(report.entry_return_value, 0x0000_0100_0000_0006);

        // Confirm the lowered CLZERO stub zeroed the 64-byte cache line in .data (0x5000..0x5040).
        let post_slice = runtime.mapped.as_slice();
        assert!(
            post_slice[0x5000..0x5040].iter().all(|&b| b == 0),
            "CLZERO lowering stub must zero 64-byte cache line at RVA 0x5000"
        );
    }

    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        // On Linux/headless CI, verify IAT dispatch directly through the bound slots.
        let dev_code = runtime
            .invoke_iat_symbol("XSystemGetDeviceType", 0, 0, 0, 0)
            .expect("IAT dispatch for XSystemGetDeviceType succeeds");
        assert_eq!(dev_code, 6);
        let alloc_addr = runtime
            .invoke_iat_symbol("XMemAlloc", 0x2000, 0x1000, 0x42, 0)
            .expect("IAT dispatch for XMemAlloc succeeds");
        assert_eq!(alloc_addr, 0x0000_0100_0000_0000);
    }

    assert_eq!(runtime.hle_context().allocated_title_bytes(), 0x2000);

    let snap = runtime.recorder().snapshot(32);
    assert_eq!(snap.rows_lost, 0);
    assert_eq!(snap.loader.ud_traps_unhandled, 0);
    assert_eq!(snap.loader.amd_isa_rewritten_total, 1);
    assert_eq!(snap.loader.base_relocs_dir64, 1);
    assert_eq!(snap.loader.static_tls_template_bytes, 16);
    assert_eq!(snap.loader.static_tls_zero_fill_bytes, 32);
    assert!(snap
        .hle
        .per_symbol_calls
        .contains_key("xgameruntime.dll!XSystemGetDeviceType"));
    assert!(snap
        .hle
        .per_symbol_calls
        .contains_key("xgameruntime.dll!XMemAlloc"));
}
