//! Entry #966 end-to-end integration tests: Generic Plugin ABI v2
//! `AlHostServices::resolve_builtin_import` allowing `IMPORT_OVERRIDE` proxy/wrapper plugins
//! to resolve and chain to underlying built-in HLE exports without re-entering plugin overrides,
//! while preserving exact 56-byte `AlHostServices` ABI compatibility on 64-bit targets.

use al_core::hash::sha256_hex;
use al_core::plugin_abi::{
    AlHostServices, AlPluginCapabilities, AL_PLUGIN_ABI_V2, AL_PLUGIN_MAGIC,
};
use al_loader::{
    IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE, IMAGE_SCN_CNT_CODE, IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
};
use al_runtime::external_exec::resolve_builtin_import_addr;
use al_runtime::plugin_loader::{host_resolve_builtin_import, PluginLoadConfig, PluginRegistry};
use al_runtime::{execute_external_pe64_bytes_with_plugins, ExternalExecConfig};
use std::fs;
use std::mem::{offset_of, size_of};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const CHAIN_XOR_MASK: u32 = 0x5A5A;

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
            std::env::temp_dir().join(format!("al_entry966_{tag}_{}_{}", std::process::id(), n));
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

/// Builds a minimal valid PE64 executable that calls `kernel32.dll!GetCurrentProcessId()`
/// and passes its return value to `kernel32.dll!ExitProcess(pid)`.
fn build_pid_guest_pe64() -> Vec<u8> {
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

    let syms = ["GetCurrentProcessId", "ExitProcess"];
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

    write_u32(&mut img, rdata_raw, ilt_rva);
    write_u32(&mut img, rdata_raw + 12, dll_name_rva);
    write_u32(&mut img, rdata_raw + 16, iat_rva);

    write_u32(&mut img, opt_off + 112 + 8, desc_table_rva);
    write_u32(&mut img, opt_off + 112 + 12, desc_table_bytes as u32);

    let iat_get_pid = iat_rva;
    let iat_exit = iat_rva + 8;

    // PIC Win64 machine code:
    //   sub rsp, 0x28
    //   call [rip + iat_get_pid]
    //   mov ecx, eax
    //   call [rip + iat_exit]
    //   add rsp, 0x28
    //   ret
    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);

    let next_rip = text_rva + (code.len() as u32) + 6;
    let disp_pid = (iat_get_pid as i32) - (next_rip as i32);
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp_pid.to_le_bytes());

    code.extend_from_slice(&[0x89, 0xC1]); // mov ecx, eax

    let next_rip = text_rva + (code.len() as u32) + 6;
    let disp_exit = (iat_exit as i32) - (next_rip as i32);
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp_exit.to_le_bytes());

    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);

    img[text_raw..text_raw + code.len()].copy_from_slice(&code);

    // Section 0: .text
    let s0 = sec_off;
    img[s0..s0 + 5].copy_from_slice(b".text");
    write_u32(&mut img, s0 + 8, 0x1000);
    write_u32(&mut img, s0 + 12, text_rva);
    write_u32(&mut img, s0 + 16, 0x400);
    write_u32(&mut img, s0 + 20, text_raw as u32);
    write_u32(
        &mut img,
        s0 + 36,
        IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
    );

    // Section 1: .rdata
    let s1 = sec_off + 40;
    img[s1..s1 + 6].copy_from_slice(b".rdata");
    write_u32(&mut img, s1 + 8, 0x1000);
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

fn build_chaining_override_plugin(
    plugins_root: &Path,
    plugin_id: &str,
    status_file: &Path,
) -> PathBuf {
    let dir = plugins_root.join(plugin_id);
    fs::create_dir_all(&dir).expect("create plugin dir");
    let lib_name = lib_filename(&plugin_id.replace('-', "_"));
    let lib_path = dir.join(&lib_name);
    let src_path = dir.join("plugin.rs");
    let escaped_status = status_file
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");

    let src = format!(
        r#"
#![allow(improper_ctypes_definitions)]
use std::ffi::{{c_char, c_void}};
use std::fs;
use std::sync::atomic::{{AtomicUsize, Ordering}};

type AlHostResolveBuiltinImportFn = unsafe extern "C" fn(
    dll_utf8: *const u8,
    dll_len: usize,
    sym_utf8: *const u8,
    sym_len: usize,
) -> *const c_void;

#[repr(C)]
pub struct AlHostServices {{
    pub abi_version: u32,
    pub struct_size: u32,
    pub host_version: *const c_char,
    pub log_fn: Option<unsafe extern "C" fn(u32, *const c_char)>,
    pub resolve_builtin_import: Option<AlHostResolveBuiltinImportFn>,
    pub reserved: [usize; 3],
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

const MAGIC: u32 = {magic};
const ABI_V2: u32 = {abi_v2};
const CAPS: u32 = {caps};
const MASK: u32 = {mask};

static HOST_RESOLVER_PTR: AtomicUsize = AtomicUsize::new(0);
static OVERRIDE_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn override_get_current_process_id() -> u32 {{
    let call_num = OVERRIDE_CALLS.fetch_add(1, Ordering::SeqCst);
    if call_num > 4 {{
        // Guard against any accidental recursion.
        return 0xDEAD_BEEF;
    }}
    let resolver_addr = HOST_RESOLVER_PTR.load(Ordering::Acquire);
    if resolver_addr == 0 {{
        return 0xBAD0_0001;
    }}
    let resolve_fn: AlHostResolveBuiltinImportFn = std::mem::transmute(resolver_addr);
    let dll = b"kernel32.dll";
    let sym = b"GetCurrentProcessId";
    let builtin_ptr = resolve_fn(dll.as_ptr(), dll.len(), sym.as_ptr(), sym.len());
    if builtin_ptr.is_null() {{
        return 0xBAD0_0002;
    }}
    if (builtin_ptr as usize) == (override_get_current_process_id as *const () as usize) {{
        return 0xBAD0_0003;
    }}
    let builtin_fn: unsafe extern "win64" fn() -> u32 = std::mem::transmute(builtin_ptr);
    let real_pid = builtin_fn();
    real_pid ^ MASK
}}

unsafe extern "C" fn p_init(host: *const AlHostServices) -> i32 {{
    if host.is_null() {{
        return -1;
    }}
    let host_ref = &*host;
    let Some(resolve_fn) = host_ref.resolve_builtin_import else {{
        return -2;
    }};
    HOST_RESOLVER_PTR.store(resolve_fn as usize, Ordering::Release);

    let pid_ptr = resolve_fn(
        b"kernel32.dll".as_ptr(),
        b"kernel32.dll".len(),
        b"GetCurrentProcessId".as_ptr(),
        b"GetCurrentProcessId".len(),
    ) as usize;
    let d3d12_ptr = resolve_fn(
        b"d3d12.dll".as_ptr(),
        b"d3d12.dll".len(),
        b"D3D12CreateDevice".as_ptr(),
        b"D3D12CreateDevice".len(),
    ) as usize;
    let dxgi_ptr = resolve_fn(
        b"dxgi.dll".as_ptr(),
        b"dxgi.dll".len(),
        b"CreateDXGIFactory1".as_ptr(),
        b"CreateDXGIFactory1".len(),
    ) as usize;

    // Invalid / boundary inputs must all return null without panicking.
    let bad_utf8: [u8; 2] = [0xFF, 0xFE];
    let long_dll = [b'a'; 257];
    let long_sym = [b'b'; 513];
    let nul_dll = b"kernel32\0.dll";
    let invalid_all_null =
        resolve_fn(std::ptr::null(), 12, b"GetCurrentProcessId".as_ptr(), 19).is_null()
        && resolve_fn(b"kernel32.dll".as_ptr(), 12, std::ptr::null(), 19).is_null()
        && resolve_fn(b"kernel32.dll".as_ptr(), 0, b"GetCurrentProcessId".as_ptr(), 19).is_null()
        && resolve_fn(b"kernel32.dll".as_ptr(), 12, b"GetCurrentProcessId".as_ptr(), 0).is_null()
        && resolve_fn(long_dll.as_ptr(), long_dll.len(), b"Foo".as_ptr(), 3).is_null()
        && resolve_fn(b"kernel32.dll".as_ptr(), 12, long_sym.as_ptr(), long_sym.len()).is_null()
        && resolve_fn(bad_utf8.as_ptr(), bad_utf8.len(), b"Foo".as_ptr(), 3).is_null()
        && resolve_fn(b"kernel32.dll".as_ptr(), 12, bad_utf8.as_ptr(), bad_utf8.len()).is_null()
        && resolve_fn(nul_dll.as_ptr(), nul_dll.len(), b"GetCurrentProcessId".as_ptr(), 19).is_null()
        && resolve_fn(b"nonexistent_entry966.dll".as_ptr(), 24, b"NoSuchSym".as_ptr(), 9).is_null()
        && resolve_fn(b"kernel32.dll".as_ptr(), 12, b"DefinitelyMissingExport966".as_ptr(), 26).is_null();

    let override_ptr = override_get_current_process_id as *const () as usize;
    let report = format!(
        "pid_ptr={{pid_ptr}}\nd3d12_ptr={{d3d12_ptr}}\ndxgi_ptr={{dxgi_ptr}}\noverride_ptr={{override_ptr}}\ninvalid_all_null={{invalid_all_null}}\n"
    );
    let _ = fs::write("{escaped_status}", report);
    0
}}

unsafe extern "C" fn p_resolve_import(
    dll_utf8: *const u8,
    dll_len: usize,
    sym_utf8: *const u8,
    sym_len: usize,
    _ordinal: u16,
) -> *const c_void {{
    if dll_utf8.is_null() || sym_utf8.is_null() || dll_len == 0 || sym_len == 0 {{
        return std::ptr::null();
    }}
    let dll = std::slice::from_raw_parts(dll_utf8, dll_len);
    let sym = std::slice::from_raw_parts(sym_utf8, sym_len);
    let Ok(dll_s) = std::str::from_utf8(dll) else {{ return std::ptr::null(); }};
    let Ok(sym_s) = std::str::from_utf8(sym) else {{ return std::ptr::null(); }};
    if dll_s.eq_ignore_ascii_case("kernel32.dll") && sym_s == "GetCurrentProcessId" {{
        return override_get_current_process_id as *const () as *const c_void;
    }}
    std::ptr::null()
}}

#[no_mangle]
pub unsafe extern "C" fn al_plugin_describe_v2(
    out_info: *mut AlPluginInfo,
    out_vtable: *mut AlPluginVtableV2,
) -> i32 {{
    *out_info = AlPluginInfo {{
        abi_version: ABI_V2,
        magic: MAGIC,
        struct_size: std::mem::size_of::<AlPluginInfo>() as u32,
        capabilities: CAPS,
        name: b"Chaining Override Plugin\0".as_ptr().cast(),
        version: b"2.0.0\0".as_ptr().cast(),
        author: b"AnotherLayer Tests\0".as_ptr().cast(),
        license: b"MIT\0".as_ptr().cast(),
    }};
    *out_vtable = AlPluginVtableV2 {{
        struct_size: std::mem::size_of::<AlPluginVtableV2>() as u32,
        init: Some(p_init),
        shutdown: None,
        on_frame_end: None,
        poll_input: None,
        resolve_import: Some(p_resolve_import),
        on_guest_start: None,
        on_guest_exit: None,
        resolve_vfs_path: None,
    }};
    0
}}
"#,
        magic = AL_PLUGIN_MAGIC,
        abi_v2 = AL_PLUGIN_ABI_V2,
        caps =
            (AlPluginCapabilities::IMPORT_PROVIDER | AlPluginCapabilities::IMPORT_OVERRIDE).bits(),
        mask = CHAIN_XOR_MASK,
        escaped_status = escaped_status,
    );

    fs::write(&src_path, src).expect("write plugin source");
    compile_cdylib(&src_path, &lib_path);
    let digest = sha256_hex(&fs::read(&lib_path).expect("read compiled plugin"));
    let manifest = format!(
        r#"{{
  "id": "{plugin_id}",
  "name": "Chaining Override Plugin",
  "version": "2.0.0",
  "author": "AnotherLayer Tests",
  "license": "MIT",
  "abi_version": 2,
  "entry_library": "{lib_name}",
  "sha256": "{digest}",
  "enabled": true,
  "capabilities": ["import_provider", "import_override"]
}}"#
    );
    fs::write(dir.join("plugin.json"), manifest).expect("write plugin.json");
    lib_path
}

#[test]
fn al_host_services_abi_layout_is_56_bytes_on_64bit() {
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(size_of::<AlHostServices>(), 56);
        assert_eq!(offset_of!(AlHostServices, resolve_builtin_import), 24);
        assert_eq!(offset_of!(AlHostServices, reserved), 32);
    }

    let host = AlHostServices::new_v2(c"0.1.0", None)
        .with_resolve_builtin_import(Some(host_resolve_builtin_import));
    assert_eq!(host.abi_version, AL_PLUGIN_ABI_V2);
    assert_eq!(host.struct_size as usize, size_of::<AlHostServices>());
    assert!(host.resolve_builtin_import.is_some());
    assert_eq!(host.reserved, [0; 3]);
}

#[test]
fn e2e_import_override_plugin_chains_to_builtin_without_reentry() {
    let tmp = TempDir::new("resolve_builtin_chain");
    let plugins_root = tmp.path().join("plugins");
    fs::create_dir_all(&plugins_root).expect("create plugins root");
    let status_file = tmp.path().join("plugin_status.txt");

    build_chaining_override_plugin(&plugins_root, "chain-override", &status_file);

    let load_cfg = PluginLoadConfig::opt_in_default()
        .with_require_sha256(true)
        .with_allow_import_override(true);
    let (registry, load_report) = PluginRegistry::discover_and_load_with_config(
        &plugins_root,
        &load_cfg,
        AlHostServices::default(),
    )
    .expect("discover_and_load_with_config");
    assert!(
        load_report.rejected.is_empty(),
        "unexpected rejected plugins: {:?}",
        load_report.rejected
    );
    assert_eq!(registry.len(), 1);
    assert!(registry.has_import_overrides());

    // Inspect values captured during plugin `init(host)`.
    let status_text = fs::read_to_string(&status_file).expect("read plugin status report");
    let mut pid_ptr = 0usize;
    let mut d3d12_ptr = 0usize;
    let mut dxgi_ptr = 0usize;
    let mut override_ptr = 0usize;
    let mut invalid_all_null = false;
    for line in status_text.lines() {
        if let Some(v) = line.strip_prefix("pid_ptr=") {
            pid_ptr = v.parse().expect("parse pid_ptr");
        } else if let Some(v) = line.strip_prefix("d3d12_ptr=") {
            d3d12_ptr = v.parse().expect("parse d3d12_ptr");
        } else if let Some(v) = line.strip_prefix("dxgi_ptr=") {
            dxgi_ptr = v.parse().expect("parse dxgi_ptr");
        } else if let Some(v) = line.strip_prefix("override_ptr=") {
            override_ptr = v.parse().expect("parse override_ptr");
        } else if let Some(v) = line.strip_prefix("invalid_all_null=") {
            invalid_all_null = v.parse().expect("parse invalid_all_null");
        }
    }

    assert!(
        invalid_all_null,
        "all null/oversized/invalid-UTF-8/missing queries must return null"
    );
    assert_ne!(pid_ptr, 0, "kernel32.dll!GetCurrentProcessId must resolve");
    assert_ne!(
        pid_ptr, override_ptr,
        "resolve_builtin_import must bypass plugin IMPORT_OVERRIDE"
    );
    assert_eq!(
        pid_ptr as u64,
        resolve_builtin_import_addr("kernel32.dll", "GetCurrentProcessId")
            .expect("built-in GetCurrentProcessId address"),
        "resolve_builtin_import must match built-in kernel32.dll!GetCurrentProcessId"
    );
    assert_ne!(d3d12_ptr, 0, "d3d12.dll!D3D12CreateDevice must resolve");
    assert_eq!(
        d3d12_ptr as u64,
        resolve_builtin_import_addr("d3d12.dll", "D3D12CreateDevice")
            .expect("built-in D3D12CreateDevice address"),
        "resolve_builtin_import must match built-in d3d12.dll!D3D12CreateDevice"
    );
    assert_ne!(dxgi_ptr, 0, "dxgi.dll!CreateDXGIFactory1 must resolve");
    assert_eq!(
        dxgi_ptr as u64,
        resolve_builtin_import_addr("dxgi.dll", "CreateDXGIFactory1")
            .expect("built-in CreateDXGIFactory1 address"),
        "resolve_builtin_import must match built-in dxgi.dll!CreateDXGIFactory1"
    );

    // Execute a real PE64 guest that calls `kernel32.dll!GetCurrentProcessId()` -> `ExitProcess`.
    // The IMPORT_OVERRIDE plugin intercepts the call, calls `host.resolve_builtin_import` live,
    // invokes the real built-in `GetCurrentProcessId`, and returns `real_pid ^ CHAIN_XOR_MASK`.
    let pe_bytes = build_pid_guest_pe64();
    let registry = Arc::new(registry);
    let exec_cfg = ExternalExecConfig {
        live_gpu: false,
        ..ExternalExecConfig::default()
    };
    let report = execute_external_pe64_bytes_with_plugins(
        &pe_bytes,
        "entry966_guest.exe",
        "entry966_guest.exe",
        &exec_cfg,
        Some(Arc::clone(&registry)),
    )
    .expect("execute guest with chaining IMPORT_OVERRIDE plugin");

    let expected_pid = std::process::id() ^ CHAIN_XOR_MASK;
    assert_eq!(
        report.guest_exit_code, expected_pid,
        "guest must observe chained built-in GetCurrentProcessId ^ 0x5A5A without recursion"
    );

    // Drop the registry and confirm the callback safely returns null once no registry is active.
    drop(registry);
    // SAFETY: Valid static byte slices; returns null when no active PluginRegistry is registered.
    let after_drop = unsafe {
        host_resolve_builtin_import(
            b"d3d12.dll".as_ptr(),
            b"d3d12.dll".len(),
            b"D3D12CreateDevice".as_ptr(),
            b"D3D12CreateDevice".len(),
        )
    };
    assert!(
        after_drop.is_null(),
        "host_resolve_builtin_import must return null after all PluginRegistry instances drop"
    );
}
