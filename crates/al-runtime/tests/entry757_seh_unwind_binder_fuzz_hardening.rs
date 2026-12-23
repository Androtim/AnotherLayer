#![forbid(unsafe_code)]
//! Entry #757: Deterministic CPU-only 3x 1,000-case fuzz and security-boundary hardening
//! suite for Windows x64 SEH/unwind (`seh_unwind.rs`, `seh_unwind_ex.rs`, `seh_dispatch.rs`)
//! and PE64 runtime binding (`binder.rs`).
//!
//! Strictly CPU-only, offline, and zero-external-crate (`SplitMix64` PRNG):
//! 1. 1,000 `.pdata` / `UNWIND_INFO` / indirect-hop / `UNW_FLAG_CHAININFO` unwind cases
//! 2. 1,000 `SehDispatcher` / `RtlUnwindEx` / `SCOPE_TABLE` / `__C_specific_handler` cases
//! 3. 1,000 PE64 `bind_and_prepare_pe64` import / ordinal / `.reloc` / `.tls` / RVA cases

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_loader::{
    RuntimeFunction, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE,
};
use al_runtime::binder::{bind_and_prepare_pe64, PerThreadStaticTls, RuntimeBindConfig};
use al_runtime::seh_dispatch::{
    c_specific_handler_dispatch, c_specific_handler_unwind, read_captured_context_snapshot,
    rtl_capture_context, CScopeEntry, CScopeTable, CaptureContextSnapshot, ExceptionDisposition,
    GuestMemAccess, RtlUnwindExStopReason, SafeGuestMemory, ScopeFilterOutcome,
    ScopeTerminationOutcome, SehDispatcher, Win64DispatcherContext, Win64ExceptionRecord,
    EXCEPTION_COLLIDED_UNWIND, EXCEPTION_TARGET_UNWIND, EXCEPTION_UNWINDING,
    MAX_DYNAMIC_FUNCTION_ENTRIES, MAX_SCOPE_TABLE_ENTRIES, MAX_VALID_USER_ADDR,
    MIN_VALID_GUEST_ADDR, WIN64_CONTEXT_SIZE,
};
use al_runtime::seh_unwind::{
    unwind_stack_trace, virtual_unwind_step, FunctionTableRegistry, GuestMemoryMap, UnwindContext,
    MAX_UNWIND_TRACE_FRAMES, UNW_FLAG_CHAININFO, UNW_FLAG_EHANDLER, UNW_FLAG_NHANDLER,
    UNW_FLAG_UHANDLER, UWOP_ALLOC_LARGE, UWOP_ALLOC_SMALL, UWOP_EPILOG, UWOP_PUSH_MACHFRAME,
    UWOP_PUSH_NONVOL, UWOP_SAVE_NONVOL, UWOP_SAVE_NONVOL_FAR, UWOP_SAVE_XMM128,
    UWOP_SAVE_XMM128_FAR, UWOP_SET_FPREG, UWOP_SPARE_CODE,
};
use al_runtime::seh_unwind_ex::MAX_UNWIND_EX_FRAMES_HARD_CAP;

/// Deterministic 64-bit `SplitMix64` PRNG (zero external crates).
#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }

    fn mutate_bytes(&mut self, seed: &[u8]) -> Vec<u8> {
        if seed.is_empty() {
            return Vec::new();
        }
        let mut out = seed.to_vec();
        let ops = 1 + self.next_usize(6);
        for _ in 0..ops {
            if out.is_empty() {
                break;
            }
            match self.next_usize(6) {
                0 => {
                    let idx = self.next_usize(out.len());
                    out[idx] ^= 1u8 << self.next_usize(8);
                }
                1 if out.len() >= 4 => {
                    let poisons = [
                        0u32,
                        1,
                        0xFFFF,
                        0x7FFF_FFFF,
                        0x8000_0000,
                        0xFFFF_FFF8,
                        0xFFFF_FFFF,
                    ];
                    let off = self.next_usize(out.len() - 3);
                    let val = poisons[self.next_usize(poisons.len())];
                    out[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                2 if out.len() >= 8 => {
                    let poisons = [
                        0u64,
                        0xFFFF,
                        0x7FFF_FFFF_FFFF_FFFF,
                        0xFFFF_FFFF_FFFF_FFF8,
                        u64::MAX,
                    ];
                    let off = self.next_usize(out.len() - 7);
                    let val = poisons[self.next_usize(poisons.len())];
                    out[off..off + 8].copy_from_slice(&val.to_le_bytes());
                }
                3 => {
                    let new_len = self.next_usize(out.len());
                    out.truncate(new_len);
                }
                4 => {
                    let extra = 1 + self.next_usize(24);
                    for _ in 0..extra {
                        out.push(self.next_u8());
                    }
                }
                _ => {
                    let idx = self.next_usize(out.len());
                    out[idx] = self.next_u8();
                }
            }
        }
        out
    }
}

fn encode_uw_word(code_offset: u8, op: u8, op_info: u8) -> [u8; 2] {
    [code_offset, (op & 0x0F) | ((op_info & 0x0F) << 4)]
}

#[allow(clippy::too_many_arguments)]
fn build_unwind_info(
    version: u8,
    flags: u8,
    size_of_prolog: u8,
    frame_reg: u8,
    frame_off: u8,
    slots: &[[u8; 2]],
    handler_rva: Option<u32>,
    chained: Option<RuntimeFunction>,
) -> Vec<u8> {
    let count = u8::try_from(slots.len()).unwrap_or(u8::MAX);
    let mut out = vec![
        (version & 0x07) | ((flags & 0x1F) << 3),
        size_of_prolog,
        count,
        (frame_reg & 0x0F) | ((frame_off & 0x0F) << 4),
    ];
    for s in slots.iter().take(usize::from(count)) {
        out.extend_from_slice(s);
    }
    if usize::from(count) % 2 != 0 && (handler_rva.is_some() || chained.is_some()) {
        out.extend_from_slice(&[0u8, 0u8]);
    }
    if let Some(h) = handler_rva {
        out.extend_from_slice(&h.to_le_bytes());
    } else if let Some(rf) = chained {
        out.extend_from_slice(&rf.begin_rva.to_le_bytes());
        out.extend_from_slice(&rf.end_rva.to_le_bytes());
        out.extend_from_slice(&rf.unwind_info_rva.to_le_bytes());
    }
    out
}

fn write_u16_le(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32_le(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64_le(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

#[derive(Clone, Copy)]
struct SyntheticPeOptions {
    include_imports: bool,
    include_relocs: bool,
    include_tls: bool,
    include_pdata: bool,
    first_thunk_rva_override: Option<u32>,
}

/// Builds a compact, structurally valid PE64 image for binder hardening & fuzzing.
fn build_synthetic_pe64(opts: SyntheticPeOptions) -> Vec<u8> {
    // Sections:
    //   .text  VA 0x1000, file 0x0400, size 0x0200 (RX)
    //   .rdata VA 0x2000, file 0x0600, size 0x0400 (RO) - imports/IAT/TLS dir
    //   .pdata VA 0x3000, file 0x0A00, size 0x0200 (RO)
    //   .reloc VA 0x4000, file 0x0C00, size 0x0200 (RO)
    let pe_off = 0x80usize;
    let opt_size = 0xF0usize;
    let num_sections = 4u16;
    let total_size = 0x0E00usize;
    let mut img = vec![0u8; total_size];

    // DOS header
    write_u16_le(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32_le(&mut img, 0x3C, pe_off as u32);

    // NT signature + COFF header
    write_u32_le(&mut img, pe_off, IMAGE_NT_SIGNATURE);
    let coff = pe_off + 4;
    write_u16_le(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16_le(&mut img, coff + 2, num_sections);
    write_u16_le(&mut img, coff + 16, opt_size as u16);
    write_u16_le(&mut img, coff + 18, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    // Optional Header PE32+
    let opt = coff + 20;
    write_u16_le(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32_le(&mut img, opt + 16, 0x1000); // AddressOfEntryPoint
    write_u32_le(&mut img, opt + 20, 0x1000); // BaseOfCode
    write_u64_le(&mut img, opt + 24, 0x0000_0001_4000_0000); // ImageBase
    write_u32_le(&mut img, opt + 32, 0x1000); // SectionAlignment
    write_u32_le(&mut img, opt + 36, 0x0200); // FileAlignment
    write_u32_le(&mut img, opt + 56, 0x5000); // SizeOfImage
    write_u32_le(&mut img, opt + 60, 0x0400); // SizeOfHeaders
    write_u16_le(&mut img, opt + 68, 3); // Windows CUI
    write_u16_le(&mut img, opt + 70, 0x0160); // HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT
    write_u32_le(&mut img, opt + 108, 16); // NumberOfRvaAndSizes

    let dd = opt + 112;

    // .text: ret (0xC3) + 0xCC padding
    let text_file = 0x0400usize;
    img[text_file] = 0xB8; // mov eax, 42
    write_u32_le(&mut img, text_file + 1, 42);
    img[text_file + 5] = 0xC3; // ret
    img[text_file + 16..text_file + 0x200].fill(0xCC);
    // A target u64 at .text + 0x08 for base relocation
    write_u64_le(&mut img, text_file + 0x08, 0x0000_0001_4000_1000);

    // .rdata at VA 0x2000 / file 0x0600
    let rdata_file = 0x0600usize;
    let rdata_va = 0x2000u32;

    if opts.include_imports {
        // Import directory at +0x00 (2 descriptors: 1 active + 1 null = 40 bytes)
        let ilt_rva = rdata_va + 0x40;
        let iat_rva = opts.first_thunk_rva_override.unwrap_or(rdata_va + 0x60);
        let dll_name_rva = rdata_va + 0x80;
        let hint_name_rva = rdata_va + 0xA0;

        write_u32_le(&mut img, dd + 8, rdata_va); // Import Table RVA
        write_u32_le(&mut img, dd + 12, 40); // Import Table Size

        // IMAGE_IMPORT_DESCRIPTOR[0]
        write_u32_le(&mut img, rdata_file, ilt_rva); // OriginalFirstThunk
        write_u32_le(&mut img, rdata_file + 12, dll_name_rva); // Name
        write_u32_le(&mut img, rdata_file + 16, iat_rva); // FirstThunk

        // ILT: [hint_name_rva, ordinal #115, 0]
        write_u64_le(&mut img, rdata_file + 0x40, u64::from(hint_name_rva));
        write_u64_le(&mut img, rdata_file + 0x48, (1u64 << 63) | 115u64);
        write_u64_le(&mut img, rdata_file + 0x50, 0);

        // IAT mirror (only if in bounds)
        if iat_rva == rdata_va + 0x60 {
            write_u64_le(&mut img, rdata_file + 0x60, u64::from(hint_name_rva));
            write_u64_le(&mut img, rdata_file + 0x68, (1u64 << 63) | 115u64);
            write_u64_le(&mut img, rdata_file + 0x70, 0);
        }

        // DLL name: "kernel32.dll\0"
        let dll = b"kernel32.dll\0";
        img[rdata_file + 0x80..rdata_file + 0x80 + dll.len()].copy_from_slice(dll);

        // Hint/Name: hint=0, "GetCurrentThreadId\0"
        let sym = b"GetCurrentThreadId\0";
        write_u16_le(&mut img, rdata_file + 0xA0, 0);
        img[rdata_file + 0xA2..rdata_file + 0xA2 + sym.len()].copy_from_slice(sym);
    }

    if opts.include_tls {
        // TLS directory at .rdata + 0x100 (40 bytes)
        let tls_off = rdata_file + 0x100;
        let tls_rva = rdata_va + 0x100;
        let raw_start = 0x0000_0001_4000_2140u64;
        let raw_end = 0x0000_0001_4000_2150u64;
        let idx_va = 0x0000_0001_4000_2160u64;
        let cbs_va = 0x0000_0001_4000_2170u64;
        write_u32_le(&mut img, dd + 9 * 8, tls_rva);
        write_u32_le(&mut img, dd + 9 * 8 + 4, 40);
        write_u64_le(&mut img, tls_off, raw_start);
        write_u64_le(&mut img, tls_off + 8, raw_end);
        write_u64_le(&mut img, tls_off + 16, idx_va);
        write_u64_le(&mut img, tls_off + 24, cbs_va);
        write_u32_le(&mut img, tls_off + 32, 16); // SizeOfZeroFill
                                                  // Template data (16 bytes)
        img[rdata_file + 0x140..rdata_file + 0x150].fill(0x5A);
        // Callbacks: [entry_point_va, 0]
        write_u64_le(&mut img, rdata_file + 0x170, 0x0000_0001_4000_1000);
        write_u64_le(&mut img, rdata_file + 0x178, 0);
    }

    if opts.include_pdata {
        let pdata_file = 0x0A00usize;
        let pdata_va = 0x3000u32;
        write_u32_le(&mut img, dd + 3 * 8, pdata_va);
        write_u32_le(&mut img, dd + 3 * 8 + 4, 12);
        // RUNTIME_FUNCTION: [0x1000, 0x1006, 0x2200]
        write_u32_le(&mut img, pdata_file, 0x1000);
        write_u32_le(&mut img, pdata_file + 4, 0x1006);
        write_u32_le(&mut img, pdata_file + 8, 0x2200);
        // Minimal UNWIND_INFO at .rdata + 0x200 (VA 0x2200)
        img[rdata_file + 0x200] = 1; // version=1, flags=0
        img[rdata_file + 0x201] = 0; // prolog=0
        img[rdata_file + 0x202] = 0; // count=0
        img[rdata_file + 0x203] = 0; // frame=0
    }

    if opts.include_relocs {
        let reloc_file = 0x0C00usize;
        let reloc_va = 0x4000u32;
        write_u32_le(&mut img, dd + 5 * 8, reloc_va);
        write_u32_le(&mut img, dd + 5 * 8 + 4, 12);
        // Base relocation block: PageRVA=0x1000, BlockSize=12, Entry0=(DIR64=10 << 12 | 0x008), Entry1=0
        write_u32_le(&mut img, reloc_file, 0x1000);
        write_u32_le(&mut img, reloc_file + 4, 12);
        write_u16_le(&mut img, reloc_file + 8, (10u16 << 12) | 0x0008);
        write_u16_le(&mut img, reloc_file + 10, 0);
    }

    // Section headers
    let sec_off = opt + opt_size;
    let sections: [([u8; 8], u32, u32, u32, u32, u32); 4] = [
        (*b".text\0\0\0", 0x0200, 0x1000, 0x0200, 0x0400, 0x6000_0020),
        (*b".rdata\0\0", 0x0400, 0x2000, 0x0400, 0x0600, 0x4000_0040),
        (*b".pdata\0\0", 0x0200, 0x3000, 0x0200, 0x0A00, 0x4000_0040),
        (*b".reloc\0\0", 0x0200, 0x4000, 0x0200, 0x0C00, 0x4200_0040),
    ];
    for (i, (name, vsize, va, rsize, rptr, chars)) in sections.iter().enumerate() {
        let off = sec_off + i * 40;
        img[off..off + 8].copy_from_slice(name);
        write_u32_le(&mut img, off + 8, *vsize);
        write_u32_le(&mut img, off + 12, *va);
        write_u32_le(&mut img, off + 16, *rsize);
        write_u32_le(&mut img, off + 20, *rptr);
        write_u32_le(&mut img, off + 36, *chars);
    }

    img
}

#[test]
fn entry757_seh_unwind_1000_case_pdata_unwind_info_chain_fuzz_hardening() {
    let base = 0x0000_0001_4000_0000u64;

    // --- Targeted Regression 1: RSP overflow & atomic ctx preservation ---
    {
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x4000);
        // UWOP_ALLOC_LARGE (op_info=1, operand=0x1000) with RSP = u64::MAX - 0x100
        let op = encode_uw_word(4, UWOP_ALLOC_LARGE, 1);
        let lo = 0x1000u16.to_le_bytes();
        let hi = 0u16.to_le_bytes();
        let uw = build_unwind_info(1, UNW_FLAG_NHANDLER, 8, 0, 0, &[op, lo, hi], None, None);
        assert!(mem.write_bytes(base + 0x2000, &uw));

        let rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1100,
            unwind_info_rva: 0x2000,
        };
        let initial = UnwindContext {
            rip: base + 0x1020,
            rsp: u64::MAX - 0x100,
            rbx: 0x1234_5678,
            ..Default::default()
        };
        let mut ctx = initial;
        assert!(virtual_unwind_step(&mem, base, rf, &mut ctx).is_err());
        assert_eq!(ctx, initial, "failed unwind step must not mutate context");
    }

    // --- Targeted Regression 2: Frame pointer underflow ---
    {
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x4000);
        let uw = build_unwind_info(
            1,
            UNW_FLAG_NHANDLER,
            8,
            5, // RBP
            4, // frame_offset * 16 = 64
            &[encode_uw_word(4, UWOP_SET_FPREG, 0)],
            None,
            None,
        );
        assert!(mem.write_bytes(base + 0x2000, &uw));
        let rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1100,
            unwind_info_rva: 0x2000,
        };
        let initial = UnwindContext {
            rip: base + 0x1020,
            rsp: 0x0000_0000_0010_0000,
            rbp: 0x10, // < 64 => underflow
            ..Default::default()
        };
        let mut ctx = initial;
        assert!(virtual_unwind_step(&mem, base, rf, &mut ctx).is_err());
        assert_eq!(ctx, initial);
    }

    // --- Targeted Regression 3: Indirect hop depth > 16 and CHAININFO cycle ---
    {
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x8000);
        // Chain 20 indirect bit-0 hops (exceeds MAX_INDIRECTION_DEPTH = 16)
        for i in 0..20u32 {
            let off = 0x2000 + i * 16;
            let next_rva = (0x2000 + (i + 1) * 16) | 1;
            let mut raw = [0u8; 12];
            raw[0..4].copy_from_slice(&0x1000u32.to_le_bytes());
            raw[4..8].copy_from_slice(&0x1100u32.to_le_bytes());
            raw[8..12].copy_from_slice(&next_rva.to_le_bytes());
            assert!(mem.write_bytes(base + u64::from(off), &raw));
        }
        let rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1100,
            unwind_info_rva: 0x2000 | 1,
        };
        let mut ctx = UnwindContext {
            rip: base + 0x1020,
            rsp: base + 0x6000,
            ..Default::default()
        };
        assert!(virtual_unwind_step(&mem, base, rf, &mut ctx).is_err());

        // Self-chained UNW_FLAG_CHAININFO cycle
        let self_rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1100,
            unwind_info_rva: 0x3000,
        };
        let cyc = build_unwind_info(1, UNW_FLAG_CHAININFO, 4, 0, 0, &[], None, Some(self_rf));
        assert!(mem.write_bytes(base + 0x3000, &cyc));
        assert!(virtual_unwind_step(&mem, base, self_rf, &mut ctx).is_err());
    }

    // --- Targeted Regression 4: FunctionTableRegistry overflow filtering & max_frames cap ---
    {
        let mut reg = FunctionTableRegistry::new();
        let accepted = reg.register_image_table(
            u64::MAX - 0x100,
            0,
            &[RuntimeFunction {
                begin_rva: 0x10,
                end_rva: 0x200, // overflows u64
                unwind_info_rva: 0x20,
            }],
        );
        assert_eq!(accepted, 0);

        // Self-advancing stack with max_frames = usize::MAX must stop at MAX_UNWIND_TRACE_FRAMES.
        let stack_base = 0x0000_0000_2000_0000u64;
        let stack_size = (MAX_UNWIND_TRACE_FRAMES + 16) * 8;
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x4000);
        mem.map_region(stack_base, stack_size);
        let uw = build_unwind_info(1, UNW_FLAG_NHANDLER, 0, 0, 0, &[], None, None);
        assert!(mem.write_bytes(base + 0x2000, &uw));
        for i in 0..(MAX_UNWIND_TRACE_FRAMES + 8) {
            assert!(mem.write_u64(stack_base + (i as u64) * 8, base + 0x1004));
        }
        let mut reg2 = FunctionTableRegistry::new();
        reg2.register_image_table(
            base,
            0x4000,
            &[RuntimeFunction {
                begin_rva: 0x1000,
                end_rva: 0x1100,
                unwind_info_rva: 0x2000,
            }],
        );
        let trace = unwind_stack_trace(
            &reg2,
            &mem,
            &UnwindContext {
                rip: base + 0x1004,
                rsp: stack_base,
                ..Default::default()
            },
            usize::MAX,
        )
        .expect("trace completes cleanly under hard cap");
        assert_eq!(trace.frames.len(), MAX_UNWIND_TRACE_FRAMES);
    }

    // --- 1,000-case deterministic SplitMix64 structured + mutated fuzz loop ---
    let mut rng = SplitMix64::new(0x0757_5E40_0001_0001);
    let ops = [
        UWOP_PUSH_NONVOL,
        UWOP_ALLOC_LARGE,
        UWOP_ALLOC_SMALL,
        UWOP_SET_FPREG,
        UWOP_SAVE_NONVOL,
        UWOP_SAVE_NONVOL_FAR,
        UWOP_EPILOG,
        UWOP_SPARE_CODE,
        UWOP_SAVE_XMM128,
        UWOP_SAVE_XMM128_FAR,
        UWOP_PUSH_MACHFRAME,
        11,
        15,
    ];
    let mut ok_steps = 0usize;
    let mut err_steps = 0usize;

    for case in 0..1_000usize {
        let mut mem = GuestMemoryMap::new();
        let img_base = if case % 17 == 0 {
            u64::MAX - (rng.next_u64() & 0xFFFF)
        } else {
            0x0000_0001_4000_0000 + ((case as u64) & 0xF) * 0x10_0000
        };
        let stack_base = 0x0000_0000_1000_0000u64;
        mem.map_region(img_base, 0x4000);
        mem.map_region(stack_base, 0x2000);

        let mut stack_noise = vec![0u8; 0x2000];
        rng.fill_bytes(&mut stack_noise);
        let _ = mem.write_bytes(stack_base, &stack_noise);

        let mut raw_uw = if case % 3 == 0 {
            // Pure mutated bytes
            let mut buf = vec![0u8; 4 + rng.next_usize(128)];
            rng.fill_bytes(&mut buf);
            buf
        } else {
            let n_ops = rng.next_usize(8);
            let mut slots = Vec::new();
            for _ in 0..n_ops {
                let op = ops[rng.next_usize(ops.len())];
                let off = rng.next_u8();
                let info = rng.next_u8() & 0x0F;
                slots.push(encode_uw_word(off, op, info));
                if matches!(op, UWOP_SAVE_NONVOL | UWOP_SAVE_XMM128 | UWOP_ALLOC_LARGE) {
                    slots.push(rng.next_u16().to_le_bytes());
                    if op == UWOP_ALLOC_LARGE && (info & 1) == 1 {
                        slots.push(rng.next_u16().to_le_bytes());
                    }
                } else if matches!(op, UWOP_SAVE_NONVOL_FAR | UWOP_SAVE_XMM128_FAR) {
                    slots.push(rng.next_u16().to_le_bytes());
                    slots.push(rng.next_u16().to_le_bytes());
                }
            }
            let flags = match rng.next_usize(5) {
                0 => UNW_FLAG_NHANDLER,
                1 => UNW_FLAG_EHANDLER,
                2 => UNW_FLAG_UHANDLER,
                3 => UNW_FLAG_CHAININFO,
                _ => rng.next_u8() & 0x1F,
            };
            let handler = if (flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER)) != 0
                && (flags & UNW_FLAG_CHAININFO) == 0
            {
                Some(0x1800)
            } else {
                None
            };
            let chained = if (flags & UNW_FLAG_CHAININFO) != 0 {
                Some(RuntimeFunction {
                    begin_rva: 0x1000,
                    end_rva: 0x1200,
                    unwind_info_rva: if rng.next_usize(2) == 0 {
                        0x2000
                    } else {
                        0x2400
                    },
                })
            } else {
                None
            };
            let built = build_unwind_info(
                if rng.next_usize(8) == 0 {
                    rng.next_u8() & 0x07
                } else {
                    1
                },
                flags,
                rng.next_u8(),
                if rng.next_usize(4) == 0 {
                    rng.next_u8() & 0x0F
                } else {
                    0
                },
                rng.next_u8() & 0x0F,
                &slots,
                handler,
                chained,
            );
            if case % 5 == 0 {
                rng.mutate_bytes(&built)
            } else {
                built
            }
        };
        if raw_uw.len() > 0x300 {
            raw_uw.truncate(0x300);
        }
        let _ = mem.write_bytes(img_base.wrapping_add(0x2000), &raw_uw);

        // Secondary chained target at 0x2400
        let leaf_uw = build_unwind_info(1, UNW_FLAG_NHANDLER, 0, 0, 0, &[], None, None);
        let _ = mem.write_bytes(img_base.wrapping_add(0x2400), &leaf_uw);

        let rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1200,
            unwind_info_rva: if case % 11 == 0 { 0x2000 | 1 } else { 0x2000 },
        };

        let mut reg = FunctionTableRegistry::new();
        let _ = reg.register_image_table(img_base, 0x4000, &[rf]);
        let _ = reg.lookup(img_base.wrapping_add(0x1040));

        let initial_rsp = match case % 7 {
            0 => u64::MAX - (rng.next_u64() & 0x3F),
            1 => rng.next_u64() & 0x7F,
            _ => stack_base + 0x400 + (rng.next_u64() & 0x1F8),
        };
        let initial_ctx = UnwindContext {
            rip: img_base.wrapping_add(0x1000 + (rng.next_u64() & 0x1FF)),
            rsp: initial_rsp,
            rbp: if case % 9 == 0 {
                rng.next_u64() & 0x3F
            } else {
                stack_base + 0x500
            },
            ..Default::default()
        };
        let mut ctx = initial_ctx;
        match virtual_unwind_step(&mem, img_base, rf, &mut ctx) {
            Ok(_) => ok_steps += 1,
            Err(_) => {
                err_steps += 1;
                assert_eq!(
                    ctx, initial_ctx,
                    "case {case}: failed virtual_unwind_step mutated context"
                );
            }
        }

        if case % 10 == 0 {
            let _ = unwind_stack_trace(&reg, &mem, &initial_ctx, 32);
        }
    }

    assert!(ok_steps + err_steps == 1_000);
    assert!(ok_steps > 0 && err_steps > 0);
}

#[test]
fn entry757_seh_dispatch_unwind_ex_1000_case_scope_table_fuzz_hardening() {
    // --- Targeted Regression 1: SafeGuestMemory::can_write zero-alloc OOM guard ---
    {
        let mut raw = GuestMemoryMap::new();
        raw.map_region(0x0000_0001_0000_0000, 0x1000);
        let mem = SafeGuestMemory::new(raw);
        assert!(mem.can_write(0x0000_0001_0000_0000, 0x1000));
        assert!(!mem.can_write(0x0000_0001_0000_0000, usize::MAX));
        assert!(!mem.can_write(0x0000_0001_0000_0000, 1usize << 40));
        assert!(!mem.can_write(u64::MAX - 8, 32));
    }

    // --- Targeted Regression 2: rtl_add_function_table rejects huge unmapped count with 0 OOM ---
    {
        let disp = SehDispatcher::new();
        let mem = SafeGuestMemory::new(GuestMemoryMap::new());
        assert!(!disp.rtl_add_function_table(
            &mem,
            0x0000_0001_4000_0000,
            MAX_DYNAMIC_FUNCTION_ENTRIES,
            0x0000_0001_4000_0000,
        ));
        assert!(!disp.rtl_add_function_table(&mem, 0x100, 1, 0x0000_0001_4000_0000));
        assert!(!disp.rtl_add_function_table(&mem, MAX_VALID_USER_ADDR, 1, 0x0000_0001_4000_0000,));
    }

    // --- Targeted Regression 3: Non-canonical & low pointer rejection ---
    {
        let mut raw = GuestMemoryMap::new();
        raw.map_region(0x1000, 0x2000); // Below MIN_VALID_GUEST_ADDR
        raw.map_region(MAX_VALID_USER_ADDR, 0x2000); // Non-canonical
        let mem = SafeGuestMemory::new(raw);
        let snap = CaptureContextSnapshot::default();
        assert!(!rtl_capture_context(&mem, 0x1000, &snap));
        assert!(!rtl_capture_context(&mem, MAX_VALID_USER_ADDR, &snap));
        assert!(read_captured_context_snapshot(&mem, 0x1000).is_none());
        assert!(read_captured_context_snapshot(&mem, MAX_VALID_USER_ADDR).is_none());

        let rec = Win64ExceptionRecord::new(0xC000_0005, 0, 0x0000_0001_4000_1000, &[]);
        assert!(!rec.write_to_guest(&mem, 0x1000));
        assert!(!rec.write_to_guest(&mem, MAX_VALID_USER_ADDR));
        assert!(Win64ExceptionRecord::read_from_guest(&mem, 0x1000).is_none());
        assert!(Win64ExceptionRecord::read_from_guest(&mem, MAX_VALID_USER_ADDR).is_none());

        let disp = SehDispatcher::new();
        let rep = disp.rtl_unwind_ex(&mem, 0, 0, 0, 0, MAX_VALID_USER_ADDR, 0, |_| {
            ExceptionDisposition::ExceptionContinueSearch
        });
        assert_eq!(rep.stop_reason, RtlUnwindExStopReason::InvalidPointer);
    }

    // --- Targeted Regression 4: __C_specific_handler skips sentinel handler==1 in unwind pass
    //     and rejects non-canonical filter/jump_target/term VAs ---
    {
        let base = 0x0000_0001_4000_0000u64;
        let scope_addr = base + 0x3000;
        let table = CScopeTable {
            entries: vec![
                CScopeEntry {
                    begin_address: 0x1000,
                    end_address: 0x1100,
                    handler_address: 1, // sentinel invalid for __finally
                    jump_target: 0,
                },
                CScopeEntry {
                    begin_address: 0x1000,
                    end_address: 0x1100,
                    handler_address: 0x2000,
                    jump_target: 0,
                },
            ],
        };
        let mut raw = GuestMemoryMap::new();
        raw.map_region(base, 0x5000);
        assert!(raw.write_bytes(scope_addr, &table.to_bytes()));
        let mem = SafeGuestMemory::new(raw);

        let exc = Win64ExceptionRecord::new(0xC000_0005, EXCEPTION_UNWINDING, base + 0x1020, &[]);
        let mut dc = Win64DispatcherContext {
            control_pc: base + 0x1020,
            image_base: base,
            handler_data: scope_addr,
            ..Default::default()
        };
        let mut called = Vec::new();
        let disp = c_specific_handler_unwind(&mem, &exc, 0x5000_0000, &mut dc, |va, _, _, _, _| {
            called.push(va);
            ScopeTerminationOutcome::Completed
        });
        assert_eq!(disp, ExceptionDisposition::ExceptionContinueSearch);
        assert_eq!(called, vec![base + 0x2000]);
    }

    // --- Targeted Regression 5: rtl_unwind_ex_with_limit hard cap on collided unwinds ---
    {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_2000_0000u64;
        let ctx_addr = 0x0000_0000_3000_0000u64;
        let mut raw = GuestMemoryMap::new();
        raw.map_region(base, 0x4000);
        raw.map_region(stack_base, 0x2000);
        raw.map_region(ctx_addr, 0x1000);
        let uw = build_unwind_info(1, UNW_FLAG_UHANDLER, 0, 0, 0, &[], Some(0x2800), None);
        assert!(raw.write_bytes(base + 0x2000, &uw));
        assert!(raw.write_u64(stack_base + 0x400, 0));
        let mem = SafeGuestMemory::new(raw);
        let disp = SehDispatcher::new();
        disp.register_image_pdata(
            base,
            0x4000,
            &[RuntimeFunction {
                begin_rva: 0x1000,
                end_rva: 0x1100,
                unwind_info_rva: 0x2000,
            }],
        );
        let snap = CaptureContextSnapshot::from_unwind_context(UnwindContext {
            rip: base + 0x1010,
            rsp: stack_base + 0x400,
            ..Default::default()
        });
        assert!(disp.rtl_capture_context(&mem, ctx_addr, &snap));

        let rep = disp.rtl_unwind_ex_with_limit(&mem, 0, 0, 0, 0, ctx_addr, 0, usize::MAX, |_| {
            ExceptionDisposition::ExceptionCollidedUnwind
        });
        assert_eq!(rep.stop_reason, RtlUnwindExStopReason::MaxDepthReached);
        assert!(rep.collided_unwinds <= MAX_UNWIND_EX_FRAMES_HARD_CAP);
    }

    // --- 1,000-case deterministic SplitMix64 structured + mutated fuzz loop ---
    let mut rng = SplitMix64::new(0x0757_5E40_0002_0002);
    let mut scope_parsed = 0usize;
    let mut unwind_completed = 0usize;

    for case in 0..1_000usize {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_2000_0000u64;
        let scratch_base = 0x0000_0000_3000_0000u64;
        let mut raw = GuestMemoryMap::new();
        raw.map_region(base, 0x6000);
        raw.map_region(stack_base, 0x2000);
        raw.map_region(scratch_base, 0x4000);

        // Build mutated or structured SCOPE_TABLE at base + 0x4000
        let scope_addr = base + 0x4000;
        let scope_bytes = if case % 4 == 0 {
            let mut b = vec![0u8; 4 + rng.next_usize(128)];
            rng.fill_bytes(&mut b);
            if case % 8 == 0 && b.len() >= 4 {
                let bad_cnt = MAX_SCOPE_TABLE_ENTRIES.saturating_add(1 + rng.next_u32() % 100);
                b[0..4].copy_from_slice(&bad_cnt.to_le_bytes());
            }
            b
        } else {
            let n = rng.next_usize(8);
            let mut entries = Vec::with_capacity(n);
            for _ in 0..n {
                let begin = 0x1000 + (rng.next_u32() & 0xFF);
                let end = begin.saturating_add(rng.next_u32() & 0x1FF);
                let handler = match rng.next_usize(5) {
                    0 => 0,
                    1 => 1,
                    2 => u32::MAX,
                    _ => 0x2000 + (rng.next_u32() & 0x7FF),
                };
                let jump = match rng.next_usize(4) {
                    0 => 0,
                    1 => u32::MAX,
                    _ => 0x1100 + (rng.next_u32() & 0xFF),
                };
                entries.push(CScopeEntry {
                    begin_address: begin,
                    end_address: end,
                    handler_address: handler,
                    jump_target: jump,
                });
            }
            let bytes = CScopeTable { entries }.to_bytes();
            if case % 5 == 0 {
                rng.mutate_bytes(&bytes)
            } else {
                bytes
            }
        };
        let _ = raw.write_bytes(scope_addr, &scope_bytes[..scope_bytes.len().min(0x1800)]);

        // Write a simple UNWIND_INFO at base + 0x2000
        let uw = build_unwind_info(
            1,
            if case % 2 == 0 {
                UNW_FLAG_UHANDLER
            } else {
                UNW_FLAG_EHANDLER
            },
            0,
            0,
            0,
            &[],
            Some(0x2800),
            None,
        );
        let _ = raw.write_bytes(base + 0x2000, &uw);

        // Populate stack return addresses
        let ret_va = if case % 3 == 0 { 0 } else { base + 0x1050 };
        let _ = raw.write_u64(stack_base + 0x400, ret_va);
        let _ = raw.write_u64(stack_base + 0x408, 0);

        let mem = SafeGuestMemory::new(raw);

        // 1. Fuzz CScopeTable::read_from_guest & c_specific_handler_dispatch
        let probe_scope_addr = match case % 11 {
            0 => 0,
            1 => MIN_VALID_GUEST_ADDR - 4,
            2 => MAX_VALID_USER_ADDR - 2,
            _ => scope_addr,
        };
        if CScopeTable::read_from_guest(&mem, probe_scope_addr).is_ok() {
            scope_parsed += 1;
        }

        let exc_flags = match case % 5 {
            0 => 0,
            1 => EXCEPTION_UNWINDING,
            2 => EXCEPTION_UNWINDING | EXCEPTION_TARGET_UNWIND,
            3 => EXCEPTION_UNWINDING | EXCEPTION_COLLIDED_UNWIND,
            _ => rng.next_u32(),
        };
        let exc = Win64ExceptionRecord::new(0xC000_0005, exc_flags, base + 0x1020, &[1, 2]);
        let mut dc = Win64DispatcherContext {
            control_pc: base + 0x1000 + (rng.next_u64() & 0x1FF),
            image_base: if case % 19 == 0 {
                MAX_VALID_USER_ADDR - 0x100
            } else {
                base
            },
            target_ip: if case % 3 == 0 { base + 0x1120 } else { 0 },
            handler_data: probe_scope_addr,
            scope_index: if case % 13 == 0 { rng.next_u32() } else { 0 },
            ..Default::default()
        };
        let filter_choice = rng.next_usize(4);
        let term_choice = rng.next_usize(3);
        let _ = c_specific_handler_dispatch(
            &mem,
            &exc,
            stack_base + 0x400,
            &mut dc,
            |va, _, _, _| {
                assert!((MIN_VALID_GUEST_ADDR..MAX_VALID_USER_ADDR).contains(&va));
                match filter_choice {
                    0 => ScopeFilterOutcome::ContinueExecution,
                    1 => ScopeFilterOutcome::ContinueSearch,
                    2 => ScopeFilterOutcome::ExecuteHandler,
                    _ => ScopeFilterOutcome::NestedException,
                }
            },
            |va, _, _, _, _| {
                assert!((MIN_VALID_GUEST_ADDR..MAX_VALID_USER_ADDR).contains(&va));
                match term_choice {
                    0 => ScopeTerminationOutcome::Completed,
                    1 => ScopeTerminationOutcome::CollidedUnwind,
                    _ => ScopeTerminationOutcome::NestedException,
                }
            },
        );

        // 2. Fuzz SehDispatcher lifecycle & rtl_unwind_ex_with_limit
        let disp = SehDispatcher::new();
        disp.register_image_pdata(
            base,
            0x6000,
            &[RuntimeFunction {
                begin_rva: 0x1000,
                end_rva: 0x1200,
                unwind_info_rva: 0x2000,
            }],
        );
        let ctx_addr = scratch_base + 0x100;
        let exc_addr = scratch_base + 0x800;
        let hist_addr = scratch_base + 0x900;
        let snap = CaptureContextSnapshot::from_unwind_context(UnwindContext {
            rip: base + 0x1010,
            rsp: stack_base + 0x400,
            ..Default::default()
        });
        assert!(disp.rtl_capture_context(&mem, ctx_addr, &snap));
        assert!(exc.write_to_guest(&mem, exc_addr));

        let mut cb_calls = 0usize;
        let rep = disp.rtl_unwind_ex_with_limit(
            &mem,
            if case % 4 == 0 { stack_base + 0x400 } else { 0 },
            base + 0x1080,
            if case % 6 == 0 { exc_addr } else { 0 },
            0x42,
            ctx_addr,
            if case % 5 == 0 { hist_addr } else { 0 },
            16,
            |inv| {
                cb_calls += 1;
                if cb_calls > 4 {
                    return ExceptionDisposition::ExceptionContinueSearch;
                }
                match case % 6 {
                    0 => ExceptionDisposition::ExceptionContinueSearch,
                    1 => {
                        inv.dispatcher.control_pc = base + 0x1040;
                        ExceptionDisposition::ExceptionCollidedUnwind
                    }
                    2 => ExceptionDisposition::ExceptionContinueExecution,
                    3 => ExceptionDisposition::ExceptionNestedException,
                    _ => c_specific_handler_unwind(
                        &mem,
                        inv.exception_record,
                        inv.establisher_frame,
                        inv.dispatcher,
                        |_, _, _, _, _| ScopeTerminationOutcome::Completed,
                    ),
                }
            },
        );
        assert!(rep.frames_unwound <= 16);
        unwind_completed += 1;

        // Also exercise rtl_virtual_unwind with mutated/out-of-bounds pointers
        let _ = disp.rtl_virtual_unwind(
            &mem,
            u32::from(UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER),
            base,
            base + 0x1010,
            if case % 7 == 0 {
                MAX_VALID_USER_ADDR
            } else {
                scratch_base + 0xB00
            },
            if case % 9 == 0 { 0x100 } else { ctx_addr },
            scratch_base + 0xC00,
            scratch_base + 0xC10,
        );
    }

    assert!(scope_parsed > 0);
    assert_eq!(unwind_completed, 1_000);
}

fn test_recorder() -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        "entry757-fuzz",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

#[test]
fn entry757_pe64_binder_1000_case_import_reloc_rva_fuzz_hardening() {
    // --- Targeted Regression 1: Valid synthetic PE64 with imports + relocs + tls + pdata ---
    {
        let pe_bytes = build_synthetic_pe64(SyntheticPeOptions {
            include_imports: true,
            include_relocs: true,
            include_tls: true,
            include_pdata: true,
            first_thunk_rva_override: None,
        });
        let rt = bind_and_prepare_pe64(&pe_bytes, RuntimeBindConfig::default(), test_recorder())
            .expect("valid synthetic PE64 binds cleanly");
        let rep = rt.report(false, 0);
        assert!(rep.wx_finalized);
        assert_eq!(rep.bound_iat_slots, 2);
        assert_eq!(rep.tls_callbacks_count, 1);
        assert_eq!(rep.unwind_entry_count, 1);
        assert!(rt
            .invoke_iat_symbol("GetCurrentThreadId", 0, 0, 0, 0)
            .is_ok());
    }

    // --- Targeted Regression 2: IAT FirstThunk RVA overflow near u32::MAX ---
    {
        let pe_bytes = build_synthetic_pe64(SyntheticPeOptions {
            include_imports: true,
            include_relocs: false,
            include_tls: false,
            include_pdata: false,
            first_thunk_rva_override: Some(u32::MAX - 4),
        });
        let res = bind_and_prepare_pe64(&pe_bytes, RuntimeBindConfig::default(), test_recorder());
        assert!(
            res.is_err(),
            "overflowing FirstThunk RVA must return Err without panic"
        );
    }

    // --- Targeted Regression 3: PerThreadStaticTls offset overflow & OOB guard ---
    {
        let tls = PerThreadStaticTls::new(vec![1, 2, 3, 4, 5, 6, 7, 8], 16);
        assert!(tls.write_current_thread_u64(0, 0xCAFE_BABE).is_ok());
        assert!(tls.write_current_thread_u64(usize::MAX - 4, 1).is_err());
        assert!(tls.write_current_thread_u64(20, 1).is_err());
        assert_eq!(tls.slot_count(), 1);
    }

    // --- 1,000-case deterministic SplitMix64 structured + mutated PE64 binder fuzz loop ---
    let seeds = [
        build_synthetic_pe64(SyntheticPeOptions {
            include_imports: false,
            include_relocs: false,
            include_tls: false,
            include_pdata: false,
            first_thunk_rva_override: None,
        }),
        build_synthetic_pe64(SyntheticPeOptions {
            include_imports: true,
            include_relocs: false,
            include_tls: false,
            include_pdata: false,
            first_thunk_rva_override: None,
        }),
        build_synthetic_pe64(SyntheticPeOptions {
            include_imports: true,
            include_relocs: true,
            include_tls: false,
            include_pdata: false,
            first_thunk_rva_override: None,
        }),
        build_synthetic_pe64(SyntheticPeOptions {
            include_imports: true,
            include_relocs: true,
            include_tls: true,
            include_pdata: true,
            first_thunk_rva_override: None,
        }),
    ];

    let mut rng = SplitMix64::new(0x0757_B14D_0003_0003);
    let mut ok_binds = 0usize;
    let mut err_binds = 0usize;

    for case in 0..1_000usize {
        let mut pe_bytes = if case % 10 == 0 {
            // Pure random garbage buffer
            let mut buf = vec![0u8; rng.next_usize(1024)];
            rng.fill_bytes(&mut buf);
            buf
        } else {
            let base_seed = &seeds[case % seeds.len()];
            let mut mutated = rng.mutate_bytes(base_seed);
            // Structured targeted mutations in key PE64 headers/tables
            if mutated.len() >= 0x0E00 {
                match case % 7 {
                    0 => {
                        // Mutate import FirstThunk RVA to poison values
                        let poisons = [0u32, 0xFFFF_FFF8, 0xFFFF_FFFF, 0x0000_4FFC, 0x7FFF_0000];
                        write_u32_le(
                            &mut mutated,
                            0x0600 + 16,
                            poisons[rng.next_usize(poisons.len())],
                        );
                    }
                    1 => {
                        // Mutate .reloc block size and entry
                        write_u32_le(&mut mutated, 0x0C00 + 4, rng.next_u32());
                        write_u16_le(&mut mutated, 0x0C00 + 8, rng.next_u16());
                    }
                    2 => {
                        // Mutate .tls directory callback / zero-fill / raw range
                        write_u64_le(&mut mutated, 0x0700, rng.next_u64());
                        write_u64_le(&mut mutated, 0x0708, rng.next_u64());
                        write_u32_le(&mut mutated, 0x0720, rng.next_u32());
                    }
                    3 => {
                        // Mutate .pdata RUNTIME_FUNCTION entry
                        write_u32_le(&mut mutated, 0x0A00, rng.next_u32());
                        write_u32_le(&mut mutated, 0x0A04, rng.next_u32());
                        write_u32_le(&mut mutated, 0x0A08, rng.next_u32());
                    }
                    4 => {
                        // Mutate SizeOfImage / section virtual sizes
                        write_u32_le(&mut mutated, 0x80 + 24 + 56, rng.next_u32());
                    }
                    _ => {}
                }
            }
            mutated
        };

        // Keep mutated images compact so 1,000 cases run quickly on CPU.
        if pe_bytes.len() > 8192 {
            pe_bytes.truncate(8192);
        }

        let cfg = RuntimeBindConfig {
            trampoline_cursor_rva: if case % 11 == 0 {
                Some(rng.next_u32())
            } else {
                None
            },
            tls_index: (case as u32) & 0xF,
            rhi_device: None,
            ..RuntimeBindConfig::default()
        };

        match bind_and_prepare_pe64(&pe_bytes, cfg, test_recorder()) {
            Ok(mut rt) => {
                ok_binds += 1;
                let _ = rt.report(false, 0);
                // Calling delay import resolver with random RVAs must never panic.
                let _ = rt.resolve_delay_import_rva(rng.next_u32());
            }
            Err(_) => {
                err_binds += 1;
            }
        }
    }

    assert_eq!(ok_binds + err_binds, 1_000);
    assert!(
        err_binds > 0,
        "mutated PE64 inputs must exercise error paths"
    );
    let _ = WIN64_CONTEXT_SIZE;
}
