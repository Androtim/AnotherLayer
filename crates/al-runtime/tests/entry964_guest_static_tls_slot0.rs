//! Entry #964 regression E2E test: PE64 static TLS Slot-0 (`local-exec`) redirection.
//!
//! Real-world MSVC/Clang PE64 `.exe` binaries emit BOTH `_tls_index`-indexed lookups
//! (`mov eax, [_tls_index]; mov rdx, gs:[0x58]; mov rax, [rdx + rax*8]`) AND hardcoded
//! Slot-0 lookups (`mov reg, gs:[0x58]; mov reg, [reg]`) because Windows always assigns
//! TLS index 0 to a process's main executable.
//!
//! This test builds a synthetic PE64 executable with an 8 KiB static TLS block (far larger
//! than a host runner's 8-byte `slot[0]`), exercises both access forms across multiple GPRs
//! (including `r12` and `mov rax, gs:[moffs64]`) plus a non-`.pdata` leaf helper on both the
//! main thread and a `CreateThread`-spawned worker thread, and verifies:
//! - zero heap corruption (`0xC0000374`) on exit
//! - both `_tls_index`-indexed and hardcoded Slot-0 accesses see the exact same per-thread block
//! - worker threads get a fresh, isolated 8 KiB block initialized from the guest `.tls` template
//! - host `std::thread_local!` remains completely intact.

use al_loader::{
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE,
    IMAGE_DLLCHARACTERISTICS_NX_COMPAT, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE, IMAGE_SCN_CNT_CODE,
    IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
};
use al_runtime::{execute_external_pe64_bytes, ExternalExecConfig};
use std::cell::Cell;

const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
const TLS_TEMPLATE_BYTES: usize = 512;
const TLS_ZERO_FILL_BYTES: u32 = 7680; // Total = 8,192 bytes (8 KiB)
const TEMPLATE_MAGIC_0: u64 = 0xCAFE_BABE_1122_3344;
const TEMPLATE_MAGIC_504: u64 = 0xDEAD_BEEF_5566_7788;
const MAIN_WRITE_MAGIC_1: u64 = 0x1111_2222_3333_4444;
const MAIN_WRITE_MAGIC_2: u64 = 0x5555_6666_7777_8888;
const WORKER_WRITE_MAGIC_1: u64 = 0xAAAA_BBBB_CCCC_DDDD;
const WORKER_WRITE_MAGIC_2: u64 = 0x9999_8888_7777_6666;
const EXPECTED_EXIT_CODE: u32 = 964;

thread_local! {
    static HOST_TLS_SENTINEL: Cell<u64> = const { Cell::new(0x0F0E_0D0C_0B0A_0908) };
}

fn write_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn write_cstr(buf: &mut [u8], off: usize, s: &str) {
    buf[off..off + s.len()].copy_from_slice(s.as_bytes());
    buf[off + s.len()] = 0;
}

struct X64Asm<'a> {
    buf: &'a mut [u8],
    raw_base: usize,
    rva_base: u32,
    cursor: usize,
}

impl<'a> X64Asm<'a> {
    fn new(buf: &'a mut [u8], raw_base: usize, rva_base: u32) -> Self {
        Self {
            buf,
            raw_base,
            rva_base,
            cursor: 0,
        }
    }

    fn current_rva(&self) -> u32 {
        self.rva_base + self.cursor as u32
    }

    fn emit(&mut self, bytes: &[u8]) {
        let start = self.raw_base + self.cursor;
        self.buf[start..start + bytes.len()].copy_from_slice(bytes);
        self.cursor += bytes.len();
    }

    fn emit_rip_disp32(&mut self, prefix: &[u8], target_rva: u32) {
        self.emit(prefix);
        let next_rva = i64::from(self.current_rva()) + 4;
        let disp = i32::try_from(i64::from(target_rva) - next_rva).expect("RIP disp32 in range");
        self.emit(&disp.to_le_bytes());
    }

    fn emit_call_rel32(&mut self, target_rva: u32) {
        self.emit(&[0xE8]);
        let next_rva = i64::from(self.current_rva()) + 4;
        let disp = i32::try_from(i64::from(target_rva) - next_rva).expect("CALL rel32 in range");
        self.emit(&disp.to_le_bytes());
    }
}

/// Builds a relocatable PE64 executable with an 8 KiB static TLS block, `.pdata` covering
/// `main` and `worker_proc`, plus a non-`.pdata` leaf helper `read_tls_qword_slot0_leaf`,
/// verifying both `_tls_index`-indexed and hardcoded Slot-0 accesses on main + worker threads.
fn build_slot0_tls_pe64() -> Vec<u8> {
    // Layout (FileAlignment == SectionAlignment == 0x1000 so file offset == RVA):
    // 0x0000: PE headers
    // 0x1000: .text   (RX, 0x1000)
    // 0x2000: .rdata  (R,  0x1000) - imports, IMAGE_TLS_DIRECTORY64, TLS template (512 B)
    // 0x3000: .data   (RW, 0x1000) - _tls_index, scratch storage
    // 0x4000: .pdata  (R,  0x1000) - RUNTIME_FUNCTION entries for main & worker (leaf omitted!)
    // 0x5000: .reloc  (R,  0x1000) - DIR64 relocations for IMAGE_TLS_DIRECTORY64
    let mut img = vec![0u8; 0x6000];
    let nt_off = 0x80usize;
    let coff_off = nt_off + 4;
    let opt_off = coff_off + 20;
    let opt_size = 240usize;
    let sec_off = opt_off + opt_size;

    let text_rva = 0x1000u32;
    let rdata_rva = 0x2000u32;
    let data_rva = 0x3000u32;
    let pdata_rva = 0x4000u32;
    let reloc_rva = 0x5000u32;

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, nt_off as u32);
    write_u32(&mut img, nt_off, IMAGE_NT_SIGNATURE);
    write_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff_off + 2, 5); // 5 sections
    write_u16(&mut img, coff_off + 16, opt_size as u16);
    write_u16(&mut img, coff_off + 18, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt_off + 16, text_rva); // AddressOfEntryPoint
    write_u64(&mut img, opt_off + 24, IMAGE_BASE);
    write_u32(&mut img, opt_off + 32, 0x1000); // SectionAlignment
    write_u32(&mut img, opt_off + 36, 0x1000); // FileAlignment
    write_u16(&mut img, opt_off + 40, 6);
    write_u16(&mut img, opt_off + 48, 6);
    write_u32(&mut img, opt_off + 56, 0x6000); // SizeOfImage
    write_u32(&mut img, opt_off + 60, 0x400); // SizeOfHeaders
    write_u16(&mut img, opt_off + 68, 3); // CUI
    write_u16(
        &mut img,
        opt_off + 70,
        IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE | IMAGE_DLLCHARACTERISTICS_NX_COMPAT,
    );
    write_u32(&mut img, opt_off + 108, 16);

    // .rdata layout
    let idata_rva = rdata_rva;
    let ilt_rva = rdata_rva + 0x40;
    let iat_rva = rdata_rva + 0x80;
    let dll_name_rva = rdata_rva + 0xC0;
    let hn_base_rva = rdata_rva + 0xE0;
    let tls_dir_rva = rdata_rva + 0x200;
    let tls_template_rva = rdata_rva + 0x300;
    let tls_index_rva = data_rva + 0x10;
    let worker_tid_rva = data_rva + 0x20;
    let worker_exit_rva = data_rva + 0x28;

    // Imports from KERNEL32.dll:
    // [0] CreateThread
    // [1] WaitForSingleObject
    // [2] GetExitCodeThread
    // [3] CloseHandle
    let imports = [
        "CreateThread",
        "WaitForSingleObject",
        "GetExitCodeThread",
        "CloseHandle",
    ];
    write_u32(&mut img, idata_rva as usize, ilt_rva);
    write_u32(&mut img, idata_rva as usize + 12, dll_name_rva);
    write_u32(&mut img, idata_rva as usize + 16, iat_rva);
    write_cstr(&mut img, dll_name_rva as usize, "KERNEL32.dll");

    let mut hn_cur = hn_base_rva;
    for (idx, name) in imports.iter().enumerate() {
        write_u64(&mut img, ilt_rva as usize + idx * 8, u64::from(hn_cur));
        write_u64(&mut img, iat_rva as usize + idx * 8, u64::from(hn_cur));
        write_u16(&mut img, hn_cur as usize, 0);
        write_cstr(&mut img, hn_cur as usize + 2, name);
        hn_cur = (hn_cur + 2 + name.len() as u32 + 2) & !1;
    }

    let iat_create_thread = iat_rva;
    let iat_wait = iat_rva + 8;
    let iat_get_exit = iat_rva + 16;
    let iat_close = iat_rva + 24;

    // IMAGE_TLS_DIRECTORY64 (40 bytes)
    write_u64(
        &mut img,
        tls_dir_rva as usize,
        IMAGE_BASE + u64::from(tls_template_rva),
    );
    write_u64(
        &mut img,
        tls_dir_rva as usize + 8,
        IMAGE_BASE + u64::from(tls_template_rva) + TLS_TEMPLATE_BYTES as u64,
    );
    write_u64(
        &mut img,
        tls_dir_rva as usize + 16,
        IMAGE_BASE + u64::from(tls_index_rva),
    );
    write_u64(&mut img, tls_dir_rva as usize + 24, 0); // no callbacks
    write_u32(&mut img, tls_dir_rva as usize + 32, TLS_ZERO_FILL_BYTES);
    write_u32(&mut img, tls_dir_rva as usize + 36, 0x0050_0000); // ALIGN_16BYTES

    // TLS template sentinel qwords at offset 0 and offset 504
    write_u64(&mut img, tls_template_rva as usize, TEMPLATE_MAGIC_0);
    write_u64(
        &mut img,
        tls_template_rva as usize + 504,
        TEMPLATE_MAGIC_504,
    );

    // .reloc block for IMAGE_TLS_DIRECTORY64's 3 VA fields (offsets 0x200, 0x208, 0x210 in 0x2000)
    write_u32(&mut img, reloc_rva as usize, rdata_rva);
    write_u32(&mut img, reloc_rva as usize + 4, 16); // header (8) + 4 entries (8)
    write_u16(&mut img, reloc_rva as usize + 8, 0xA000 | 0x200);
    write_u16(&mut img, reloc_rva as usize + 10, 0xA000 | 0x208);
    write_u16(&mut img, reloc_rva as usize + 12, 0xA000 | 0x210);
    write_u16(&mut img, reloc_rva as usize + 14, 0x0000); // padding

    // Data directories
    let dd = opt_off + 112;
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, idata_rva);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8,
        pdata_rva,
    );
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 24); // 2 RUNTIME_FUNCTIONs
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8,
        reloc_rva,
    );
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 16);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, tls_dir_rva);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);

    // Section headers
    let secs: [(&[u8; 8], u32, u32); 5] = [
        (
            b".text\0\0\0",
            text_rva,
            IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
        ),
        (
            b".rdata\0\0",
            rdata_rva,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
        ),
        (
            b".data\0\0\0",
            data_rva,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
        ),
        (
            b".pdata\0\0",
            pdata_rva,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
        ),
        (
            b".reloc\0\0",
            reloc_rva,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
        ),
    ];
    for (idx, (name, rva, chars)) in secs.iter().enumerate() {
        let off = sec_off + idx * 40;
        img[off..off + 8].copy_from_slice(*name);
        write_u32(&mut img, off + 8, 0x1000); // VirtualSize
        write_u32(&mut img, off + 12, *rva);
        write_u32(&mut img, off + 16, 0x1000); // SizeOfRawData
        write_u32(&mut img, off + 20, *rva); // PointerToRawData
        write_u32(&mut img, off + 36, *chars);
    }

    // Code layout inside .text (RVA 0x1000):
    //   0x1000: main()                     (in .pdata)
    //   0x1200: worker_proc(lpParam)       (in .pdata)
    //   0x1400: leaf_read_slot0_qword(rcx) (INTENTIONALLY omitted from .pdata!)
    let worker_rva = text_rva + 0x200;
    let leaf_rva = text_rva + 0x400;

    // 1. Non-.pdata leaf helper at 0x1400:
    //    uint64_t leaf_read_slot0_qword(uint64_t byte_offset /* rcx */)
    //    Uses Form-2 `mov rax, gs:[moffs64 0x58]` + hardcoded `[rax]`.
    {
        let mut asm = X64Asm::new(&mut img, leaf_rva as usize, leaf_rva);
        // mov rax, gs:[0x58] (11-byte moffs64 encoding)
        asm.emit(&[
            0x65, 0x48, 0xA1, 0x58, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]);
        asm.emit(&[0x48, 0x8B, 0x00]); // mov rax, [rax]
        asm.emit(&[0x48, 0x8B, 0x04, 0x08]); // mov rax, [rax + rcx]
        asm.emit(&[0xC3]); // ret
    }

    // 2. worker_proc at 0x1200 (covered by .pdata):
    //    Verifies fresh template via BOTH hardcoded Slot-0 (using r12!) and _tls_index,
    //    writes WORKER_WRITE_MAGIC_1 at +0x0FF0 via hardcoded Slot-0,
    //    writes WORKER_WRITE_MAGIC_2 at +0x1FF0 via _tls_index,
    //    reads both back via the opposite form + leaf helper, returns 77 on success (or error code).
    let worker_end_rva = {
        let mut asm = X64Asm::new(&mut img, worker_rva as usize, worker_rva);
        asm.emit(&[0x41, 0x54]); // push r12
        asm.emit(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 0x20 (16-byte aligned)

        // r12 = *(gs:[0x58]) (hardcoded Slot-0 via r12)
        asm.emit(&[0x65, 0x4C, 0x8B, 0x24, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov r12, gs:[0x58]
        asm.emit(&[0x4D, 0x8B, 0x24, 0x24]); // mov r12, [r12]

        // rdx = gs:[0x58][_tls_index] (_tls_index-indexed)
        asm.emit_rip_disp32(&[0x8B, 0x05], tls_index_rva); // mov eax, [_tls_index]
        asm.emit(&[0x65, 0x48, 0x8B, 0x14, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov rdx, gs:[0x58]
        asm.emit(&[0x48, 0x8B, 0x14, 0xC2]); // mov rdx, [rdx + rax*8]

        // Verify r12 == rdx (both point to the exact same per-thread block!)
        asm.emit(&[0x4C, 0x39, 0xE2]); // cmp rdx, r12
        asm.emit(&[0x74, 0x0C]); // je +12 (5 B mov eax + 7 B epilogue)
        asm.emit(&[0xB8, 10, 0, 0, 0]); // mov eax, 10
        asm.emit(&[0x48, 0x83, 0xC4, 0x20, 0x41, 0x5C, 0xC3]); // epilogue

        // Verify fresh template magic at [r12 + 0] and [rdx + 504], and zero at [r12 + 0x1FF0]
        asm.emit(&[0x48, 0xB8]);
        asm.emit(&TEMPLATE_MAGIC_0.to_le_bytes()); // mov rax, TEMPLATE_MAGIC_0
        asm.emit(&[0x49, 0x39, 0x04, 0x24]); // cmp [r12], rax
        asm.emit(&[0x74, 0x0C]);
        asm.emit(&[0xB8, 11, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x20, 0x41, 0x5C, 0xC3]);

        asm.emit(&[0x48, 0xB8]);
        asm.emit(&TEMPLATE_MAGIC_504.to_le_bytes()); // mov rax, TEMPLATE_MAGIC_504
        asm.emit(&[0x48, 0x39, 0x82, 0xF8, 0x01, 0x00, 0x00]); // cmp [rdx + 504], rax
        asm.emit(&[0x74, 0x0C]);
        asm.emit(&[0xB8, 12, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x20, 0x41, 0x5C, 0xC3]);

        asm.emit(&[0x49, 0x83, 0xBC, 0x24, 0xF0, 0x1F, 0x00, 0x00, 0x00]); // cmp qword ptr [r12 + 0x1FF0], 0
        asm.emit(&[0x74, 0x0C]);
        asm.emit(&[0xB8, 13, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x20, 0x41, 0x5C, 0xC3]);

        // Write WORKER_WRITE_MAGIC_1 at [r12 + 0x0FF0] (hardcoded Slot-0)
        // and WORKER_WRITE_MAGIC_2 at [rdx + 0x1FF0] (_tls_index-indexed)
        asm.emit(&[0x48, 0xB8]);
        asm.emit(&WORKER_WRITE_MAGIC_1.to_le_bytes());
        asm.emit(&[0x49, 0x89, 0x84, 0x24, 0xF0, 0x0F, 0x00, 0x00]); // mov [r12 + 0x0FF0], rax

        asm.emit(&[0x48, 0xB8]);
        asm.emit(&WORKER_WRITE_MAGIC_2.to_le_bytes());
        asm.emit(&[0x48, 0x89, 0x82, 0xF0, 0x1F, 0x00, 0x00]); // mov [rdx + 0x1FF0], rax

        // Read back offset 0x1FF0 via non-.pdata leaf helper (Slot-0 moffs64)
        asm.emit(&[0xB9, 0xF0, 0x1F, 0x00, 0x00]); // mov ecx, 0x1FF0
        asm.emit_call_rel32(leaf_rva);
        asm.emit(&[0x48, 0xB9]);
        asm.emit(&WORKER_WRITE_MAGIC_2.to_le_bytes());
        asm.emit(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
        asm.emit(&[0x74, 0x0C]);
        asm.emit(&[0xB8, 14, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x20, 0x41, 0x5C, 0xC3]);

        // Success: return 77
        asm.emit(&[0xB8, 77, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x20, 0x41, 0x5C, 0xC3]);
        asm.current_rva()
    };

    // 3. main() at 0x1000 (covered by .pdata):
    //    - Verifies hardcoded Slot-0 (r12) == _tls_index-indexed (rdx)
    //    - Verifies template magic + zero tail at +0x1FF0
    //    - Writes MAIN_WRITE_MAGIC_1 at +0x0FF0 (hardcoded Slot-0) and MAIN_WRITE_MAGIC_2 at +0x1FF0 (_tls_index)
    //    - Spawns worker_proc via CreateThread, waits, checks worker exit code == 77, closes handle
    //    - Re-verifies main thread's +0x0FF0 and +0x1FF0 via leaf helper and _tls_index (untouched by worker!)
    //    - Returns EXPECTED_EXIT_CODE (964)
    let main_end_rva = {
        let mut asm = X64Asm::new(&mut img, text_rva as usize, text_rva);
        asm.emit(&[0x53]); // push rbx (saves thread handle)
        asm.emit(&[0x41, 0x54]); // push r12
        asm.emit(&[0x48, 0x83, 0xEC, 0x38]); // sub rsp, 0x38 (16-byte aligned + 6 args)

        // r12 = *(gs:[0x58])
        asm.emit(&[0x65, 0x4C, 0x8B, 0x24, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov r12, gs:[0x58]
        asm.emit(&[0x4D, 0x8B, 0x24, 0x24]); // mov r12, [r12]

        // rdx = gs:[0x58][_tls_index]
        asm.emit_rip_disp32(&[0x8B, 0x05], tls_index_rva); // mov eax, [_tls_index]
        asm.emit(&[0x65, 0x48, 0x8B, 0x14, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov rdx, gs:[0x58]
        asm.emit(&[0x48, 0x8B, 0x14, 0xC2]); // mov rdx, [rdx + rax*8]

        // Verify r12 == rdx
        asm.emit(&[0x4C, 0x39, 0xE2]);
        asm.emit(&[0x74, 0x0D]); // je +13 (5 B mov eax + 8 B epilogue)
        asm.emit(&[0xB8, 1, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x38, 0x41, 0x5C, 0x5B, 0xC3]);

        // Verify template magic at [r12 + 0] and [rdx + 504]
        asm.emit(&[0x48, 0xB8]);
        asm.emit(&TEMPLATE_MAGIC_0.to_le_bytes());
        asm.emit(&[0x49, 0x39, 0x04, 0x24]);
        asm.emit(&[0x74, 0x0D]);
        asm.emit(&[0xB8, 2, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x38, 0x41, 0x5C, 0x5B, 0xC3]);

        asm.emit(&[0x48, 0xB8]);
        asm.emit(&TEMPLATE_MAGIC_504.to_le_bytes());
        asm.emit(&[0x48, 0x39, 0x82, 0xF8, 0x01, 0x00, 0x00]);
        asm.emit(&[0x74, 0x0D]);
        asm.emit(&[0xB8, 3, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x38, 0x41, 0x5C, 0x5B, 0xC3]);

        // Write MAIN_WRITE_MAGIC_1 at [r12 + 0x0FF0] (hardcoded Slot-0)
        // and MAIN_WRITE_MAGIC_2 at [rdx + 0x1FF0] (_tls_index-indexed)
        asm.emit(&[0x48, 0xB8]);
        asm.emit(&MAIN_WRITE_MAGIC_1.to_le_bytes());
        asm.emit(&[0x49, 0x89, 0x84, 0x24, 0xF0, 0x0F, 0x00, 0x00]);

        asm.emit(&[0x48, 0xB8]);
        asm.emit(&MAIN_WRITE_MAGIC_2.to_le_bytes());
        asm.emit(&[0x48, 0x89, 0x82, 0xF0, 0x1F, 0x00, 0x00]);

        // CreateThread(NULL, 0, worker_proc, NULL, 0, &worker_tid)
        asm.emit(&[0x31, 0xC9]); // xor ecx, ecx
        asm.emit(&[0x31, 0xD2]); // xor edx, edx
        asm.emit_rip_disp32(&[0x4C, 0x8D, 0x05], worker_rva); // lea r8, [rip + worker_rva]
        asm.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
        asm.emit(&[0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // mov dword ptr [rsp+0x20], 0
        asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], worker_tid_rva); // lea rax, [rip + worker_tid]
        asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x28]); // mov [rsp+0x28], rax
        asm.emit_rip_disp32(&[0xFF, 0x15], iat_create_thread); // call [CreateThread]
        asm.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax
        asm.emit(&[0x48, 0x85, 0xDB]); // test rbx, rbx
        asm.emit(&[0x75, 0x0D]);
        asm.emit(&[0xB8, 4, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x38, 0x41, 0x5C, 0x5B, 0xC3]);

        // WaitForSingleObject(rbx, INFINITE)
        asm.emit(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
        asm.emit(&[0xBA, 0xFF, 0xFF, 0xFF, 0xFF]); // mov edx, 0xFFFFFFFF
        asm.emit_rip_disp32(&[0xFF, 0x15], iat_wait);

        // GetExitCodeThread(rbx, &worker_exit)
        asm.emit(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
        asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], worker_exit_rva); // lea rdx, [rip + worker_exit]
        asm.emit_rip_disp32(&[0xFF, 0x15], iat_get_exit);

        // CloseHandle(rbx)
        asm.emit(&[0x48, 0x89, 0xD9]);
        asm.emit_rip_disp32(&[0xFF, 0x15], iat_close);

        // Check worker_exit == 77
        asm.emit_rip_disp32(&[0x8B, 0x05], worker_exit_rva); // mov eax, [worker_exit]
        asm.emit(&[0x83, 0xF8, 77]); // cmp eax, 77
        asm.emit(&[0x74, 0x0D]);
        asm.emit(&[0xB8, 5, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x38, 0x41, 0x5C, 0x5B, 0xC3]);

        // Re-verify main thread's +0x0FF0 via leaf helper (moffs64 Slot-0) == MAIN_WRITE_MAGIC_1
        asm.emit(&[0xB9, 0xF0, 0x0F, 0x00, 0x00]); // mov ecx, 0x0FF0
        asm.emit_call_rel32(leaf_rva);
        asm.emit(&[0x48, 0xB9]);
        asm.emit(&MAIN_WRITE_MAGIC_1.to_le_bytes());
        asm.emit(&[0x48, 0x39, 0xC8]);
        asm.emit(&[0x74, 0x0D]);
        asm.emit(&[0xB8, 6, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x38, 0x41, 0x5C, 0x5B, 0xC3]);

        // Re-verify main thread's +0x1FF0 via _tls_index == MAIN_WRITE_MAGIC_2
        asm.emit_rip_disp32(&[0x8B, 0x05], tls_index_rva);
        asm.emit(&[0x65, 0x48, 0x8B, 0x14, 0x25, 0x58, 0x00, 0x00, 0x00]);
        asm.emit(&[0x48, 0x8B, 0x14, 0xC2]);
        asm.emit(&[0x48, 0xB8]);
        asm.emit(&MAIN_WRITE_MAGIC_2.to_le_bytes());
        asm.emit(&[0x48, 0x39, 0x82, 0xF0, 0x1F, 0x00, 0x00]);
        asm.emit(&[0x74, 0x0D]);
        asm.emit(&[0xB8, 7, 0, 0, 0]);
        asm.emit(&[0x48, 0x83, 0xC4, 0x38, 0x41, 0x5C, 0x5B, 0xC3]);

        // Success: return 964
        asm.emit(&[0xB8]);
        asm.emit(&EXPECTED_EXIT_CODE.to_le_bytes());
        asm.emit(&[0x48, 0x83, 0xC4, 0x38, 0x41, 0x5C, 0x5B, 0xC3]);
        asm.current_rva()
    };

    // .pdata entries: main() and worker_proc() ONLY (leaf_read_slot0_qword intentionally omitted)
    write_u32(&mut img, pdata_rva as usize, text_rva);
    write_u32(&mut img, pdata_rva as usize + 4, main_end_rva);
    write_u32(&mut img, pdata_rva as usize + 8, pdata_rva + 0x100);

    write_u32(&mut img, pdata_rva as usize + 12, worker_rva);
    write_u32(&mut img, pdata_rva as usize + 16, worker_end_rva);
    write_u32(&mut img, pdata_rva as usize + 20, pdata_rva + 0x100);

    // Minimal valid UNWIND_INFO v1 header at pdata_rva + 0x100
    img[pdata_rva as usize + 0x100] = 0x01; // Version 1, flags 0

    img
}

#[test]
fn entry964_guest_static_tls_slot0_and_tls_index_share_8kib_block_on_main_and_worker_threads() {
    let pe_bytes = build_slot0_tls_pe64();
    let cfg = ExternalExecConfig {
        live_gpu: false,
        host_dx_passthrough: false,
        ..ExternalExecConfig::default()
    };

    let expected_host_sentinel = 0x1357_9BDF_2468_ACE0u64;
    HOST_TLS_SENTINEL.with(|c| c.set(expected_host_sentinel));

    // Run multiple back-to-back executions to catch any heap corruption on thread/DLL teardown.
    for run in 0..3 {
        let res = execute_external_pe64_bytes(
            &pe_bytes,
            "entry964_tls_slot0.exe",
            r"C:\Program Files\AnotherLayer\entry964_tls_slot0.exe",
            &cfg,
        );
        #[cfg(any(
            all(windows, target_arch = "x86_64"),
            all(target_os = "linux", target_arch = "x86_64")
        ))]
        {
            let rep = res.unwrap_or_else(|e| panic!("run {run} failed: {e}"));
            assert!(rep.native_executed);
            assert_eq!(
                rep.guest_exit_code, EXPECTED_EXIT_CODE,
                "run {run}: guest returned error code {} instead of {EXPECTED_EXIT_CODE}",
                rep.guest_exit_code
            );
            assert_eq!(rep.exit_intercepted_via, "EntryReturn");
            assert_eq!(rep.wx_violations, 0);
        }
        #[cfg(not(any(
            all(windows, target_arch = "x86_64"),
            all(target_os = "linux", target_arch = "x86_64")
        )))]
        {
            assert!(res.is_err());
        }

        // Host std::thread_local! must remain completely intact.
        HOST_TLS_SENTINEL.with(|c| {
            assert_eq!(
                c.get(),
                expected_host_sentinel,
                "host std::thread_local! was corrupted on run {run}"
            );
        });
    }
}
