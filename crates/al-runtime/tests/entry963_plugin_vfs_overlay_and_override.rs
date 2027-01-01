//! Entry #963 end-to-end integration tests: Generic Plugin ABI v2 `VFS_OVERLAY`
//! (transparent guest file-open redirection without modifying original files) and opt-in
//! `IMPORT_OVERRIDE` (`--plugins-allow-override` / `PluginLoadConfig::allow_import_override`)
//! across both Windows and Linux PE64 execution.

use al_core::hash::sha256_hex;
use al_core::plugin_abi::{
    AlHostServices, AlPluginCapabilities, AL_PLUGIN_ABI_V2, AL_PLUGIN_MAGIC,
};
use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::VfsRouter;
use al_loader::{
    IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE, IMAGE_SCN_CNT_CODE, IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
};
use al_runtime::plugin_loader::{PluginLoadConfig, PluginRegistry};
use al_runtime::{
    execute_external_pe64_bytes, execute_external_pe64_bytes_with_plugins, ExternalExecConfig,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

const OVERRIDE_SENTINEL_PID: u32 = 0x1337_004D;

fn write_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("al_entry963_{tag}_{}_{}", std::process::id(), n));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn lib_filename(stem: &str) -> String {
    if cfg!(windows) {
        format!("{stem}.dll")
    } else {
        format!("lib{stem}.so")
    }
}

fn rustc_program() -> String {
    std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned())
}

fn compile_cdylib(src_path: &Path, lib_path: &Path) {
    let out = Command::new(rustc_program())
        .arg("--crate-type=cdylib")
        .arg("-C")
        .arg("opt-level=0")
        .arg("-o")
        .arg(lib_path)
        .arg(src_path)
        .output()
        .expect("spawn rustc for plugin cdylib");
    assert!(
        out.status.success(),
        "rustc failed compiling plugin:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

/// Builds a minimal valid PE64 executable that opens `file_path` via `CreateFileA`,
/// reads 4 bytes via `ReadFile`, closes the handle via `CloseHandle`, and exits with
/// `buf[0]` as the exit code (or `99` on open/read failure).
fn build_file_reader_pe64(file_path: &str) -> Vec<u8> {
    let mut img = vec![0u8; 0x3000];
    let nt_off = 0x80usize;
    let coff_off = nt_off + 4;
    let opt_off = coff_off + 20;
    let opt_size = 240usize;
    let sec_off = opt_off + opt_size;

    let text_rva = 0x1000u32;
    let text_raw = 0x400usize;
    let rdata_rva = 0x2000u32;
    let rdata_raw = 0x800usize;

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, nt_off as u32);
    write_u32(&mut img, nt_off, IMAGE_NT_SIGNATURE);
    write_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff_off + 2, 2);
    write_u16(&mut img, coff_off + 16, opt_size as u16);
    write_u16(&mut img, coff_off + 18, 0x0022);

    write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt_off + 16, text_rva);
    write_u64(&mut img, opt_off + 24, 0x0000_0001_4000_0000);
    write_u32(&mut img, opt_off + 32, 0x1000);
    write_u32(&mut img, opt_off + 36, 0x200);
    write_u32(&mut img, opt_off + 56, 0x3000);
    write_u32(&mut img, opt_off + 60, 0x400);
    write_u16(&mut img, opt_off + 68, 3);
    write_u16(&mut img, opt_off + 70, 0x8160);
    write_u32(&mut img, opt_off + 108, 16);

    let syms = ["CreateFileA", "ReadFile", "CloseHandle", "ExitProcess"];
    let mut cursor = rdata_raw;
    let desc_table_rva = rdata_rva + (cursor - rdata_raw) as u32;
    let desc_table_bytes = 2 * 20;
    cursor += desc_table_bytes;

    let ilt_rva = rdata_rva + (cursor - rdata_raw) as u32;
    let ilt_off = cursor;
    cursor += (syms.len() + 1) * 8;

    let iat_rva = rdata_rva + (cursor - rdata_raw) as u32;
    let iat_off = cursor;
    cursor += (syms.len() + 1) * 8;

    let dll_name = "kernel32.dll";
    let dll_name_rva = rdata_rva + (cursor - rdata_raw) as u32;
    img[cursor..cursor + dll_name.len()].copy_from_slice(dll_name.as_bytes());
    cursor += dll_name.len() + 1;
    if cursor % 2 != 0 {
        cursor += 1;
    }

    for (idx, sym) in syms.iter().enumerate() {
        let hn_rva = rdata_rva + (cursor - rdata_raw) as u32;
        write_u16(&mut img, cursor, 0);
        cursor += 2;
        img[cursor..cursor + sym.len()].copy_from_slice(sym.as_bytes());
        cursor += sym.len() + 1;
        if cursor % 2 != 0 {
            cursor += 1;
        }
        write_u64(&mut img, ilt_off + idx * 8, u64::from(hn_rva));
        write_u64(&mut img, iat_off + idx * 8, u64::from(hn_rva));
    }

    // Store NUL-terminated path string in .rdata.
    let path_rva = rdata_rva + (cursor - rdata_raw) as u32;
    img[cursor..cursor + file_path.len()].copy_from_slice(file_path.as_bytes());
    cursor += file_path.len() + 1;
    assert!(cursor < rdata_raw + 0x7F0, "path fits in .rdata");

    let d_off = rdata_raw;
    write_u32(&mut img, d_off, ilt_rva);
    write_u32(&mut img, d_off + 12, dll_name_rva);
    write_u32(&mut img, d_off + 16, iat_rva);

    write_u32(&mut img, opt_off + 112 + 8, desc_table_rva);
    write_u32(&mut img, opt_off + 112 + 12, desc_table_bytes as u32);

    let iat_create_file = iat_rva;
    let iat_read_file = iat_rva + 8;
    let iat_close_handle = iat_rva + 16;
    let iat_exit_process = iat_rva + 24;

    // Emit PIC Win64 machine code:
    //   sub rsp, 0x58
    //   lea rcx, [rip + disp_path]
    //   mov edx, 0x80000000          ; GENERIC_READ
    //   mov r8d, 1                   ; FILE_SHARE_READ
    //   xor r9d, r9d                 ; lpSecurityAttributes = NULL
    //   mov dword ptr [rsp+0x20], 3  ; OPEN_EXISTING
    //   mov dword ptr [rsp+0x28], 0x80 ; FILE_ATTRIBUTE_NORMAL
    //   mov qword ptr [rsp+0x30], 0  ; hTemplateFile = NULL
    //   call [rip + iat_create_file]
    //   cmp rax, -1
    //   je fail_label
    //   mov rbx, rax                 ; save handle
    //   mov dword ptr [rsp+0x40], 0  ; read_buf
    //   mov dword ptr [rsp+0x48], 0  ; bytes_read
    //   mov rcx, rbx
    //   lea rdx, [rsp+0x40]
    //   mov r8d, 4
    //   lea r9, [rsp+0x48]
    //   mov qword ptr [rsp+0x20], 0  ; lpOverlapped = NULL
    //   call [rip + iat_read_file]
    //   test eax, eax
    //   jz fail_label
    //   mov rcx, rbx
    //   call [rip + iat_close_handle]
    //   movzx ecx, byte ptr [rsp+0x40]
    //   call [rip + iat_exit_process]
    // fail_label:
    //   mov ecx, 99
    //   call [rip + iat_exit_process]
    //   add rsp, 0x58
    //   ret
    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x58]); // sub rsp, 0x58

    // lea rcx, [rip + disp_path]
    let next_rip = text_rva + (code.len() as u32) + 7;
    let disp_path = (path_rva as i32) - (next_rip as i32);
    code.extend_from_slice(&[0x48, 0x8D, 0x0D]);
    code.extend_from_slice(&disp_path.to_le_bytes());

    code.extend_from_slice(&[0xBA, 0x00, 0x00, 0x00, 0x80]); // mov edx, 0x80000000
    code.extend_from_slice(&[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]); // mov r8d, 1
    code.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x20, 0x03, 0x00, 0x00, 0x00]); // [rsp+0x20] = 3
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x28, 0x80, 0x00, 0x00, 0x00]); // [rsp+0x28] = 0x80
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00]); // [rsp+0x30] = 0

    let next_rip = text_rva + (code.len() as u32) + 6;
    let disp_cf = (iat_create_file as i32) - (next_rip as i32);
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp_cf.to_le_bytes());

    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF]); // cmp rax, -1
    let je_fail1_patch = code.len() + 2;
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // je fail_label

    code.extend_from_slice(&[0x48, 0x89, 0xC3]); // mov rbx, rax
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x40, 0x00, 0x00, 0x00, 0x00]); // [rsp+0x40] = 0
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x48, 0x00, 0x00, 0x00, 0x00]); // [rsp+0x48] = 0
    code.extend_from_slice(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x40]); // lea rdx, [rsp+0x40]
    code.extend_from_slice(&[0x41, 0xB8, 0x04, 0x00, 0x00, 0x00]); // mov r8d, 4
    code.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x48]); // lea r9, [rsp+0x48]
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // [rsp+0x20] = 0

    let next_rip = text_rva + (code.len() as u32) + 6;
    let disp_rf = (iat_read_file as i32) - (next_rip as i32);
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp_rf.to_le_bytes());

    code.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
    let je_fail2_patch = code.len() + 2;
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // jz fail_label

    code.extend_from_slice(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
    let next_rip = text_rva + (code.len() as u32) + 6;
    let disp_ch = (iat_close_handle as i32) - (next_rip as i32);
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp_ch.to_le_bytes());

    code.extend_from_slice(&[0x0F, 0xB6, 0x4C, 0x24, 0x40]); // movzx ecx, byte ptr [rsp+0x40]
    let next_rip = text_rva + (code.len() as u32) + 6;
    let disp_ex1 = (iat_exit_process as i32) - (next_rip as i32);
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp_ex1.to_le_bytes());

    let fail_label = code.len();
    let rel1 = (fail_label as i32) - ((je_fail1_patch + 4) as i32);
    code[je_fail1_patch..je_fail1_patch + 4].copy_from_slice(&rel1.to_le_bytes());
    let rel2 = (fail_label as i32) - ((je_fail2_patch + 4) as i32);
    code[je_fail2_patch..je_fail2_patch + 4].copy_from_slice(&rel2.to_le_bytes());

    code.extend_from_slice(&[0xB9, 99, 0, 0, 0]); // mov ecx, 99
    let next_rip = text_rva + (code.len() as u32) + 6;
    let disp_ex2 = (iat_exit_process as i32) - (next_rip as i32);
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp_ex2.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x58, 0xC3]);

    img[text_raw..text_raw + code.len()].copy_from_slice(&code);

    img[sec_off..sec_off + 5].copy_from_slice(b".text");
    write_u32(&mut img, sec_off + 8, 0x200);
    write_u32(&mut img, sec_off + 12, text_rva);
    write_u32(&mut img, sec_off + 16, 0x400);
    write_u32(&mut img, sec_off + 20, text_raw as u32);
    write_u32(
        &mut img,
        sec_off + 36,
        IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
    );

    let s1 = sec_off + 40;
    img[s1..s1 + 6].copy_from_slice(b".rdata");
    write_u32(&mut img, s1 + 8, 0x800);
    write_u32(&mut img, s1 + 12, rdata_rva);
    write_u32(&mut img, s1 + 16, 0x800);
    write_u32(&mut img, s1 + 20, rdata_raw as u32);
    write_u32(
        &mut img,
        s1 + 36,
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    );

    img
}

/// Builds a minimal valid PE64 executable that checks BOTH:
/// 1. Static IAT call to `kernel32.dll!GetCurrentProcessId()`
/// 2. Dynamic `GetModuleHandleA("kernel32.dll")` + `GetProcAddress(h, "GetCurrentProcessId")()`
///
/// Exits with `77` when BOTH return `OVERRIDE_SENTINEL_PID`, `11` when neither returns it
/// (normal built-in behavior), or `99` on unexpected mismatch.
fn build_override_probe_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x3000];
    let nt_off = 0x80usize;
    let coff_off = nt_off + 4;
    let opt_off = coff_off + 20;
    let opt_size = 240usize;
    let sec_off = opt_off + opt_size;

    let text_rva = 0x1000u32;
    let text_raw = 0x400usize;
    let rdata_rva = 0x2000u32;
    let rdata_raw = 0x800usize;

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, nt_off as u32);
    write_u32(&mut img, nt_off, IMAGE_NT_SIGNATURE);
    write_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff_off + 2, 2);
    write_u16(&mut img, coff_off + 16, opt_size as u16);
    write_u16(&mut img, coff_off + 18, 0x0022);

    write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt_off + 16, text_rva);
    write_u64(&mut img, opt_off + 24, 0x0000_0001_4000_0000);
    write_u32(&mut img, opt_off + 32, 0x1000);
    write_u32(&mut img, opt_off + 36, 0x200);
    write_u32(&mut img, opt_off + 56, 0x3000);
    write_u32(&mut img, opt_off + 60, 0x400);
    write_u16(&mut img, opt_off + 68, 3);
    write_u16(&mut img, opt_off + 70, 0x8160);
    write_u32(&mut img, opt_off + 108, 16);

    let syms = [
        "GetCurrentProcessId",
        "GetModuleHandleA",
        "GetProcAddress",
        "ExitProcess",
    ];
    let mut cursor = rdata_raw;
    let desc_table_rva = rdata_rva + (cursor - rdata_raw) as u32;
    let desc_table_bytes = 2 * 20;
    cursor += desc_table_bytes;

    let ilt_rva = rdata_rva + (cursor - rdata_raw) as u32;
    let ilt_off = cursor;
    cursor += (syms.len() + 1) * 8;

    let iat_rva = rdata_rva + (cursor - rdata_raw) as u32;
    let iat_off = cursor;
    cursor += (syms.len() + 1) * 8;

    let dll_name = "kernel32.dll";
    let dll_name_rva = rdata_rva + (cursor - rdata_raw) as u32;
    img[cursor..cursor + dll_name.len()].copy_from_slice(dll_name.as_bytes());
    cursor += dll_name.len() + 1;
    if cursor % 2 != 0 {
        cursor += 1;
    }

    let mut sym_name_rvas = Vec::new();
    for (idx, sym) in syms.iter().enumerate() {
        let hn_rva = rdata_rva + (cursor - rdata_raw) as u32;
        write_u16(&mut img, cursor, 0);
        cursor += 2;
        let str_rva = rdata_rva + (cursor - rdata_raw) as u32;
        sym_name_rvas.push(str_rva);
        img[cursor..cursor + sym.len()].copy_from_slice(sym.as_bytes());
        cursor += sym.len() + 1;
        if cursor % 2 != 0 {
            cursor += 1;
        }
        write_u64(&mut img, ilt_off + idx * 8, u64::from(hn_rva));
        write_u64(&mut img, iat_off + idx * 8, u64::from(hn_rva));
    }

    let d_off = rdata_raw;
    write_u32(&mut img, d_off, ilt_rva);
    write_u32(&mut img, d_off + 12, dll_name_rva);
    write_u32(&mut img, d_off + 16, iat_rva);

    write_u32(&mut img, opt_off + 112 + 8, desc_table_rva);
    write_u32(&mut img, opt_off + 112 + 12, desc_table_bytes as u32);

    let iat_get_pid = iat_rva;
    let iat_get_mod = iat_rva + 8;
    let iat_get_proc = iat_rva + 16;
    let iat_exit = iat_rva + 24;
    let str_get_pid = sym_name_rvas[0];

    // Emit PIC Win64 machine code:
    //   sub rsp, 0x38
    //   call [rip + iat_get_pid]
    //   mov ebx, eax                 ; static_pid
    //   lea rcx, [rip + dll_name_rva]
    //   call [rip + iat_get_mod]
    //   test rax, rax
    //   jz mismatch_label
    //   mov rcx, rax
    //   lea rdx, [rip + str_get_pid]
    //   call [rip + iat_get_proc]
    //   test rax, rax
    //   jz mismatch_label
    //   call rax                     ; dyn_pid
    //   mov esi, eax
    //   cmp ebx, OVERRIDE_SENTINEL_PID
    //   jne check_builtin
    //   cmp esi, OVERRIDE_SENTINEL_PID
    //   jne mismatch_label
    //   mov ecx, 77
    //   call [rip + iat_exit]
    // check_builtin:
    //   cmp esi, OVERRIDE_SENTINEL_PID
    //   je mismatch_label
    //   mov ecx, 11
    //   call [rip + iat_exit]
    // mismatch_label:
    //   mov ecx, 99
    //   call [rip + iat_exit]
    //   add rsp, 0x38
    //   ret
    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x38]);

    let next_rip = text_rva + (code.len() as u32) + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((iat_get_pid as i32) - (next_rip as i32)).to_le_bytes());
    code.extend_from_slice(&[0x89, 0xC3]); // mov ebx, eax

    let next_rip = text_rva + (code.len() as u32) + 7;
    code.extend_from_slice(&[0x48, 0x8D, 0x0D]);
    code.extend_from_slice(&((dll_name_rva as i32) - (next_rip as i32)).to_le_bytes());
    let next_rip = text_rva + (code.len() as u32) + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((iat_get_mod as i32) - (next_rip as i32)).to_le_bytes());
    code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
    let jz_m1 = code.len() + 2;
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);

    code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
    let next_rip = text_rva + (code.len() as u32) + 7;
    code.extend_from_slice(&[0x48, 0x8D, 0x15]);
    code.extend_from_slice(&((str_get_pid as i32) - (next_rip as i32)).to_le_bytes());
    let next_rip = text_rva + (code.len() as u32) + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((iat_get_proc as i32) - (next_rip as i32)).to_le_bytes());
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    let jz_m2 = code.len() + 2;
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);

    code.extend_from_slice(&[0xFF, 0xD0]); // call rax
    code.extend_from_slice(&[0x89, 0xC6]); // mov esi, eax

    code.extend_from_slice(&[0x81, 0xFB]); // cmp ebx, imm32
    code.extend_from_slice(&OVERRIDE_SENTINEL_PID.to_le_bytes());
    let jne_builtin = code.len() + 2;
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);

    code.extend_from_slice(&[0x81, 0xFE]); // cmp esi, imm32
    code.extend_from_slice(&OVERRIDE_SENTINEL_PID.to_le_bytes());
    let jne_m3 = code.len() + 2;
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);

    code.extend_from_slice(&[0xB9, 77, 0, 0, 0]);
    let next_rip = text_rva + (code.len() as u32) + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((iat_exit as i32) - (next_rip as i32)).to_le_bytes());

    let check_builtin = code.len();
    let rel_bi = (check_builtin as i32) - ((jne_builtin + 4) as i32);
    code[jne_builtin..jne_builtin + 4].copy_from_slice(&rel_bi.to_le_bytes());

    code.extend_from_slice(&[0x81, 0xFE]); // cmp esi, imm32
    code.extend_from_slice(&OVERRIDE_SENTINEL_PID.to_le_bytes());
    let je_m4 = code.len() + 2;
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);

    code.extend_from_slice(&[0xB9, 11, 0, 0, 0]);
    let next_rip = text_rva + (code.len() as u32) + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((iat_exit as i32) - (next_rip as i32)).to_le_bytes());

    let mismatch_label = code.len();
    for patch in [jz_m1, jz_m2, jne_m3, je_m4] {
        let rel = (mismatch_label as i32) - ((patch + 4) as i32);
        code[patch..patch + 4].copy_from_slice(&rel.to_le_bytes());
    }

    code.extend_from_slice(&[0xB9, 99, 0, 0, 0]);
    let next_rip = text_rva + (code.len() as u32) + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((iat_exit as i32) - (next_rip as i32)).to_le_bytes());
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x38, 0xC3]);

    img[text_raw..text_raw + code.len()].copy_from_slice(&code);

    img[sec_off..sec_off + 5].copy_from_slice(b".text");
    write_u32(&mut img, sec_off + 8, 0x200);
    write_u32(&mut img, sec_off + 12, text_rva);
    write_u32(&mut img, sec_off + 16, 0x400);
    write_u32(&mut img, sec_off + 20, text_raw as u32);
    write_u32(
        &mut img,
        sec_off + 36,
        IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
    );

    let s1 = sec_off + 40;
    img[s1..s1 + 6].copy_from_slice(b".rdata");
    write_u32(&mut img, s1 + 8, 0x600);
    write_u32(&mut img, s1 + 12, rdata_rva);
    write_u32(&mut img, s1 + 16, 0x800);
    write_u32(&mut img, s1 + 20, rdata_raw as u32);
    write_u32(
        &mut img,
        s1 + 36,
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    );

    img
}

/// Compiles a real ABI v2 `VFS_OVERLAY` plugin redirecting any guest path ending in
/// `orig_data.bin` to `mod_target_path`.
fn compile_v2_vfs_overlay_plugin(
    plugins_root: &Path,
    dir_name: &str,
    id: &str,
    mod_target_path: &Path,
) -> PathBuf {
    let dir = plugins_root.join(dir_name);
    fs::create_dir_all(&dir).expect("create vfs overlay plugin dir");
    let lib_name = lib_filename(id);
    let lib_path = dir.join(&lib_name);
    let src_path = dir.join("vfs_overlay_plugin.rs");
    let escaped_target = mod_target_path.to_string_lossy().replace('\\', "\\\\");
    let caps_bits = AlPluginCapabilities::VFS_OVERLAY.bits();

    let src = format!(
        r#"
#![allow(improper_ctypes_definitions)]
use std::ffi::{{c_char, c_void}};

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
pub struct AlPluginVtableV2 {{
    pub struct_size: u32,
    pub init: Option<unsafe extern "C" fn(*const AlHostServices) -> i32>,
    pub shutdown: Option<unsafe extern "C" fn()>,
    pub on_frame_end: Option<unsafe extern "C" fn(u64, u64)>,
    pub poll_input: Option<unsafe extern "C" fn() -> i32>,
    pub resolve_import: Option<
        unsafe extern "C" fn(*const u8, usize, *const u8, usize, u16) -> *const c_void,
    >,
    pub on_guest_start: Option<unsafe extern "C" fn(u64, u64) -> i32>,
    pub on_guest_exit: Option<unsafe extern "C" fn(i32)>,
    pub resolve_vfs_path: Option<
        unsafe extern "C" fn(*const u8, usize, *mut u8, usize) -> usize,
    >,
}}

unsafe extern "C" fn plugin_resolve_vfs_path(
    guest_ptr: *const u8,
    guest_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
) -> usize {{
    if guest_ptr.is_null() || guest_len == 0 {{
        return 0;
    }}
    let raw = unsafe {{ std::slice::from_raw_parts(guest_ptr, guest_len) }};
    let Ok(guest_str) = std::str::from_utf8(raw) else {{
        return 0;
    }};
    let norm = guest_str.replace('\\', "/").to_ascii_lowercase();
    if !norm.ends_with("orig_data.bin") {{
        return 0;
    }}
    let target = "{escaped_target}";
    let bytes = target.as_bytes();
    if bytes.len() <= out_cap && !out_ptr.is_null() {{
        unsafe {{
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_ptr, bytes.len());
        }}
    }}
    bytes.len()
}}

#[no_mangle]
pub unsafe extern "C" fn al_plugin_describe_v2(
    out_info: *mut AlPluginInfo,
    out_vtable: *mut AlPluginVtableV2,
) -> i32 {{
    if out_info.is_null() || out_vtable.is_null() {{
        return -1;
    }}
    unsafe {{
        *out_info = AlPluginInfo {{
            abi_version: {AL_PLUGIN_ABI_V2},
            magic: {AL_PLUGIN_MAGIC},
            struct_size: std::mem::size_of::<AlPluginInfo>() as u32,
            capabilities: {caps_bits},
            name: b"Sample VFS Overlay Mod\0".as_ptr().cast::<c_char>(),
            version: b"1.0.0\0".as_ptr().cast::<c_char>(),
            author: b"AnotherLayer Test\0".as_ptr().cast::<c_char>(),
            license: b"MIT\0".as_ptr().cast::<c_char>(),
        }};
        *out_vtable = AlPluginVtableV2 {{
            struct_size: std::mem::size_of::<AlPluginVtableV2>() as u32,
            init: None,
            shutdown: None,
            on_frame_end: None,
            poll_input: None,
            resolve_import: None,
            on_guest_start: None,
            on_guest_exit: None,
            resolve_vfs_path: Some(plugin_resolve_vfs_path),
        }};
    }}
    0
}}
"#
    );

    fs::write(&src_path, src).expect("write vfs overlay plugin source");
    compile_cdylib(&src_path, &lib_path);

    let sha = sha256_hex(&fs::read(&lib_path).expect("read compiled vfs plugin"));
    let manifest = format!(
        r#"{{
            "id": "{id}",
            "name": "Sample VFS Overlay Mod",
            "version": "1.0.0",
            "abi_version": 2,
            "entry_library": "{lib_name}",
            "capabilities": ["vfs_overlay"],
            "sha256": "{sha}",
            "enabled": true
        }}"#
    );
    fs::write(dir.join("plugin.json"), manifest).expect("write vfs overlay plugin.json");
    lib_path
}

/// Compiles a real ABI v2 `IMPORT_PROVIDER` + `IMPORT_OVERRIDE` plugin that overrides
/// `kernel32.dll!GetCurrentProcessId` to return `OVERRIDE_SENTINEL_PID`, and also provides
/// a custom fallback symbol `al_sample_mod.dll!ModValue`.
fn compile_v2_import_override_plugin(plugins_root: &Path, dir_name: &str, id: &str) -> PathBuf {
    let dir = plugins_root.join(dir_name);
    fs::create_dir_all(&dir).expect("create import override plugin dir");
    let lib_name = lib_filename(id);
    let lib_path = dir.join(&lib_name);
    let src_path = dir.join("import_override_plugin.rs");
    let caps_bits =
        (AlPluginCapabilities::IMPORT_PROVIDER | AlPluginCapabilities::IMPORT_OVERRIDE).bits();

    let src = format!(
        r#"
#![allow(improper_ctypes_definitions)]
use std::ffi::{{c_char, c_void}};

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
pub struct AlPluginVtableV2 {{
    pub struct_size: u32,
    pub init: Option<unsafe extern "C" fn(*const AlHostServices) -> i32>,
    pub shutdown: Option<unsafe extern "C" fn()>,
    pub on_frame_end: Option<unsafe extern "C" fn(u64, u64)>,
    pub poll_input: Option<unsafe extern "C" fn() -> i32>,
    pub resolve_import: Option<
        unsafe extern "C" fn(*const u8, usize, *const u8, usize, u16) -> *const c_void,
    >,
    pub on_guest_start: Option<unsafe extern "C" fn(u64, u64) -> i32>,
    pub on_guest_exit: Option<unsafe extern "C" fn(i32)>,
    pub resolve_vfs_path: Option<
        unsafe extern "C" fn(*const u8, usize, *mut u8, usize) -> usize,
    >,
}}

unsafe extern "win64" fn override_get_current_process_id() -> u32 {{
    {OVERRIDE_SENTINEL_PID}
}}

unsafe extern "win64" fn custom_mod_value() -> u32 {{
    5
}}

unsafe extern "C" fn plugin_resolve_import(
    dll_utf8: *const u8,
    dll_len: usize,
    sym_utf8: *const u8,
    sym_len: usize,
    _ordinal: u16,
) -> *const c_void {{
    if dll_utf8.is_null() || dll_len == 0 {{
        return std::ptr::null();
    }}
    let dll = std::str::from_utf8(unsafe {{ std::slice::from_raw_parts(dll_utf8, dll_len) }})
        .unwrap_or("");
    let sym = if sym_utf8.is_null() || sym_len == 0 {{
        ""
    }} else {{
        std::str::from_utf8(unsafe {{ std::slice::from_raw_parts(sym_utf8, sym_len) }})
            .unwrap_or("")
    }};
    if dll.eq_ignore_ascii_case("kernel32.dll") && sym == "GetCurrentProcessId" {{
        return override_get_current_process_id as *const () as *const c_void;
    }}
    if dll.eq_ignore_ascii_case("al_sample_mod.dll") && sym == "ModValue" {{
        return custom_mod_value as *const () as *const c_void;
    }}
    std::ptr::null()
}}

#[no_mangle]
pub unsafe extern "C" fn al_plugin_describe_v2(
    out_info: *mut AlPluginInfo,
    out_vtable: *mut AlPluginVtableV2,
) -> i32 {{
    if out_info.is_null() || out_vtable.is_null() {{
        return -1;
    }}
    unsafe {{
        *out_info = AlPluginInfo {{
            abi_version: {AL_PLUGIN_ABI_V2},
            magic: {AL_PLUGIN_MAGIC},
            struct_size: std::mem::size_of::<AlPluginInfo>() as u32,
            capabilities: {caps_bits},
            name: b"Sample Import Override Mod\0".as_ptr().cast::<c_char>(),
            version: b"1.0.0\0".as_ptr().cast::<c_char>(),
            author: b"AnotherLayer Test\0".as_ptr().cast::<c_char>(),
            license: b"MIT\0".as_ptr().cast::<c_char>(),
        }};
        *out_vtable = AlPluginVtableV2 {{
            struct_size: std::mem::size_of::<AlPluginVtableV2>() as u32,
            init: None,
            shutdown: None,
            on_frame_end: None,
            poll_input: None,
            resolve_import: Some(plugin_resolve_import),
            on_guest_start: None,
            on_guest_exit: None,
            resolve_vfs_path: None,
        }};
    }}
    0
}}
"#
    );

    fs::write(&src_path, src).expect("write import override plugin source");
    compile_cdylib(&src_path, &lib_path);

    let sha = sha256_hex(&fs::read(&lib_path).expect("read compiled override plugin"));
    let manifest = format!(
        r#"{{
            "id": "{id}",
            "name": "Sample Import Override Mod",
            "version": "1.0.0",
            "abi_version": 2,
            "entry_library": "{lib_name}",
            "capabilities": ["import_provider", "import_override"],
            "sha256": "{sha}",
            "enabled": true
        }}"#
    );
    fs::write(dir.join("plugin.json"), manifest).expect("write import override plugin.json");
    lib_path
}

#[test]
fn entry963_vfs_overlay_redirects_guest_file_read_without_modifying_original() {
    let tmp = TempDir::new("vfs_overlay");
    let data_dir = tmp.path().join("data");
    let mod_dir = tmp.path().join("mods");
    let plugins_dir = tmp.path().join("plugins");
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&mod_dir).unwrap();
    fs::create_dir_all(&plugins_dir).unwrap();

    let orig_path = data_dir.join("orig_data.bin");
    let mod_path = mod_dir.join("mod_data.bin");
    fs::write(&orig_path, [11u8, 22, 33, 44]).unwrap();
    fs::write(&mod_path, [77u8, 88, 99, 100, 101, 102]).unwrap();

    compile_v2_vfs_overlay_plugin(&plugins_dir, "01_vfs_mod", "vfs_mod", &mod_path);

    let pe_bytes = build_file_reader_pe64(&orig_path.to_string_lossy());
    let cfg = ExternalExecConfig {
        live_gpu: false,
        ..ExternalExecConfig::default()
    };

    // 1. Without plugins: guest reads the original file -> exit code 11.
    let baseline = execute_external_pe64_bytes(&pe_bytes, "vfs_reader.exe", "vfs_reader.exe", &cfg)
        .expect("baseline PE64 file reader must succeed");
    assert_eq!(baseline.guest_exit_code, 11);

    // 2. With VFS_OVERLAY plugin: guest transparently reads the modded file -> exit code 77.
    let load_cfg = PluginLoadConfig::opt_in_default().with_require_sha256(true);
    let (registry, report) = PluginRegistry::discover_and_load_with_config(
        &plugins_dir,
        &load_cfg,
        AlHostServices::default(),
    )
    .expect("load vfs overlay plugin");
    assert!(
        report.rejected.is_empty(),
        "rejected: {:?}",
        report.rejected
    );
    assert_eq!(registry.vfs_overlay_count(), 1);
    assert!(registry.has_vfs_overlays());

    let reg_arc = Arc::new(registry);
    let overlaid = execute_external_pe64_bytes_with_plugins(
        &pe_bytes,
        "vfs_reader.exe",
        "vfs_reader.exe",
        &cfg,
        Some(Arc::clone(&reg_arc)),
    )
    .expect("VFS_OVERLAY PE64 file reader must succeed");
    assert_eq!(overlaid.guest_exit_code, 77);

    // Original file on disk must remain 100% unmodified.
    assert_eq!(fs::read(&orig_path).unwrap(), vec![11u8, 22, 33, 44]);

    // 3. Direct al-hle VfsRouter verification (backs DirectStorage OpenFile, GetFileAttributes, FindFirstFile).
    let vfs = VfsRouter::new(Arc::new(AtomicU64::new(0x1000)));
    vfs.mount_root("T:\\", &data_dir).unwrap();
    vfs.set_overlay_resolver(reg_arc.vfs_overlay_resolver());
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry963-vfs",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let fh = vfs.create_file("T:\\orig_data.bin", true, &rec).unwrap();
    let bytes = vfs.read_file(fh, 16, &rec).unwrap();
    assert_eq!(bytes, vec![77u8, 88, 99, 100, 101, 102]);
    assert!(vfs.close_handle(fh, &rec));

    let attrs = vfs
        .get_file_attributes_ex("T:\\orig_data.bin", true, &rec)
        .unwrap();
    assert_eq!(attrs.file_size, 6);

    let (find_h, first) = vfs
        .find_first_file("T:\\orig_data.bin", true, &rec)
        .unwrap()
        .expect("find_first_file should match redirected file");
    assert_eq!(first.file_name, "orig_data.bin");
    assert_eq!(first.file_size, 6);
    assert!(vfs.find_close(find_h, &rec));
}

#[test]
fn entry963_import_override_requires_opt_in_and_replaces_builtin_export() {
    let tmp = TempDir::new("import_override");
    let plugins_dir = tmp.path().join("plugins");
    fs::create_dir_all(&plugins_dir).unwrap();
    compile_v2_import_override_plugin(&plugins_dir, "01_override", "override_mod");

    let pe_bytes = build_override_probe_pe64();
    let cfg = ExternalExecConfig {
        live_gpu: false,
        ..ExternalExecConfig::default()
    };

    // 1. Default (allow_import_override = false): built-in GetCurrentProcessId wins for
    //    BOTH static IAT and dynamic GetProcAddress -> exit code 11.
    let cfg_default = PluginLoadConfig::opt_in_default().with_require_sha256(true);
    assert!(!cfg_default.allow_import_override);
    let (reg_default, rep_default) = PluginRegistry::discover_and_load_with_config(
        &plugins_dir,
        &cfg_default,
        AlHostServices::default(),
    )
    .expect("load plugin with default override=off");
    assert!(rep_default.rejected.is_empty());
    assert!(!reg_default.allow_import_override());
    assert!(!reg_default.has_import_overrides());
    assert!(
        reg_default
            .resolve_import_override("kernel32.dll", Some("GetCurrentProcessId"), 0)
            .is_none(),
        "resolve_import_override must return None when allow_import_override is false"
    );
    // Normal IMPORT_PROVIDER fallback for unresolved custom exports still works.
    assert!(reg_default
        .resolve_import("al_sample_mod.dll", Some("ModValue"), 0)
        .is_some());

    let run_default = execute_external_pe64_bytes_with_plugins(
        &pe_bytes,
        "override_probe.exe",
        "override_probe.exe",
        &cfg,
        Some(Arc::new(reg_default)),
    )
    .expect("probe PE64 must run with override=off");
    assert_eq!(run_default.guest_exit_code, 11);

    // 2. Opt-in (allow_import_override = true): plugin overrides built-in GetCurrentProcessId
    //    for BOTH static IAT and dynamic GetProcAddress -> exit code 77.
    let cfg_override = PluginLoadConfig::opt_in_default()
        .with_require_sha256(true)
        .with_allow_import_override(true);
    let (reg_override, rep_override) = PluginRegistry::discover_and_load_with_config(
        &plugins_dir,
        &cfg_override,
        AlHostServices::default(),
    )
    .expect("load plugin with override=on");
    assert!(rep_override.rejected.is_empty());
    assert!(reg_override.allow_import_override());
    assert!(reg_override.has_import_overrides());

    let run_override = execute_external_pe64_bytes_with_plugins(
        &pe_bytes,
        "override_probe.exe",
        "override_probe.exe",
        &cfg,
        Some(Arc::new(reg_override)),
    )
    .expect("probe PE64 must run with override=on");
    assert_eq!(run_override.guest_exit_code, 77);
    assert!(run_override.plugin_provided_imports >= 1);
}

#[test]
fn entry963_cli_plugins_allow_override_flag_e2e() {
    let tmp = TempDir::new("cli_override");
    let plugins_dir = tmp.path().join("plugins");
    fs::create_dir_all(&plugins_dir).unwrap();
    compile_v2_import_override_plugin(&plugins_dir, "01_cli_override", "cli_override_mod");

    let exe_path = tmp.path().join("override_probe.exe");
    fs::write(&exe_path, build_override_probe_pe64()).unwrap();

    let bin = env!("CARGO_BIN_EXE_al-run");

    // 1. Passing --plugins-allow-override without --enable-plugins must fail cleanly.
    let bad = Command::new(bin)
        .arg("--plugins-allow-override")
        .output()
        .expect("run al-run without --enable-plugins");
    assert!(!bad.status.success());
    let bad_stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        bad_stderr.contains("--enable-plugins"),
        "expected --enable-plugins hint, got: {bad_stderr}"
    );

    // 2. Without --plugins-allow-override: built-in GetCurrentProcessId wins -> exit_code=11.
    let out_off = Command::new(bin)
        .arg("--exec")
        .arg(&exe_path)
        .arg("--no-gpu")
        .arg("--enable-plugins")
        .arg("--plugins-dir")
        .arg(&plugins_dir)
        .arg("--plugins-strict")
        .output()
        .expect("run al-run with override off");
    let stdout_off = String::from_utf8_lossy(&out_off.stdout);
    assert!(
        stdout_off.contains("import_override(off)"),
        "expected import_override(off) in CLI output, got:\n{stdout_off}"
    );
    assert!(
        stdout_off.contains("exit_code=11"),
        "expected exit_code=11 when override is off, got:\n{stdout_off}"
    );

    // 3. With --plugins-allow-override: plugin override wins -> exit_code=77 & plugin_imports=1.
    let out_on = Command::new(bin)
        .arg("--exec")
        .arg(&exe_path)
        .arg("--no-gpu")
        .arg("--enable-plugins")
        .arg("--plugins-dir")
        .arg(&plugins_dir)
        .arg("--plugins-strict")
        .arg("--plugins-allow-override")
        .output()
        .expect("run al-run with override on");
    let stdout_on = String::from_utf8_lossy(&out_on.stdout);
    assert!(
        stdout_on.contains("import_override(on)"),
        "expected import_override(on) in CLI output, got:\n{stdout_on}"
    );
    assert!(
        stdout_on.contains("exit_code=77"),
        "expected exit_code=77 when override is on, got:\n{stdout_on}"
    );
    assert!(
        stdout_on.contains("plugin_imports=1"),
        "expected plugin_imports=1 in CLI summary, got:\n{stdout_on}"
    );
}
