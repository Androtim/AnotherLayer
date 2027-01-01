//! Entry #962 end-to-end integration tests: Generic Plugin ABI v2 (`IMPORT_PROVIDER` +
//! `RUNTIME_EXT` guest lifecycle hooks) compiled as a real `.dll`/`.so` and wired into
//! PE64 execution on both Windows and Linux, alongside ABI v1 backward compatibility.

use al_core::hash::sha256_hex;
use al_core::plugin_abi::{
    AlHostServices, AlPluginCapabilities, PluginPolicy, AL_PLUGIN_ABI_V1, AL_PLUGIN_ABI_V2,
    AL_PLUGIN_MAGIC,
};
use al_loader::{
    IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE, IMAGE_SCN_CNT_CODE, IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
};
use al_runtime::plugin_loader::PluginRegistry;
use al_runtime::{
    execute_external_pe64_bytes, execute_external_pe64_bytes_with_plugins, ExternalExecConfig,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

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
            std::env::temp_dir().join(format!("al_entry962_{tag}_{}_{}", std::process::id(), n));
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

/// Builds a minimal valid PE64 executable that calls:
///   `res = al_sample_ext.dll!AlSampleAdd(a, b)`
///   `kernel32.dll!ExitProcess(res as u32)`
fn build_sample_ext_pe64(a: u32, b: u32) -> Vec<u8> {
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
    write_u16(&mut img, coff_off + 2, 2); // .text + .rdata
    write_u16(&mut img, coff_off + 16, opt_size as u16);
    write_u16(&mut img, coff_off + 18, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt_off + 16, text_rva); // AddressOfEntryPoint
    write_u64(&mut img, opt_off + 24, 0x0000_0001_4000_0000); // ImageBase
    write_u32(&mut img, opt_off + 32, 0x1000); // SectionAlignment
    write_u32(&mut img, opt_off + 36, 0x200); // FileAlignment
    write_u32(&mut img, opt_off + 56, 0x3000); // SizeOfImage
    write_u32(&mut img, opt_off + 60, 0x400); // SizeOfHeaders
    write_u16(&mut img, opt_off + 68, 3); // Console subsystem
    write_u16(&mut img, opt_off + 70, 0x8160); // NX + HIGH_ENTROPY + DYNAMIC_BASE
    write_u32(&mut img, opt_off + 108, 16); // NumberOfRvaAndSizes

    let import_specs: &[(&str, &[&str])] = &[
        ("al_sample_ext.dll", &["AlSampleAdd"]),
        ("kernel32.dll", &["ExitProcess"]),
    ];

    let mut cursor = rdata_raw;
    let desc_table_rva = rdata_rva + (cursor - rdata_raw) as u32;
    let desc_table_bytes = (import_specs.len() + 1) * 20;
    cursor += desc_table_bytes;

    let mut iat_rvas = Vec::with_capacity(import_specs.len());
    let mut ilt_rvas = Vec::with_capacity(import_specs.len());
    let mut dll_name_rvas = Vec::with_capacity(import_specs.len());

    for (dll, syms) in import_specs {
        let ilt_rva = rdata_rva + (cursor - rdata_raw) as u32;
        let ilt_off = cursor;
        cursor += (syms.len() + 1) * 8;

        let iat_rva = rdata_rva + (cursor - rdata_raw) as u32;
        let iat_off = cursor;
        cursor += (syms.len() + 1) * 8;

        let name_rva = rdata_rva + (cursor - rdata_raw) as u32;
        img[cursor..cursor + dll.len()].copy_from_slice(dll.as_bytes());
        cursor += dll.len() + 1;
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

        ilt_rvas.push(ilt_rva);
        iat_rvas.push(iat_rva);
        dll_name_rvas.push(name_rva);
    }

    for idx in 0..import_specs.len() {
        let d_off = rdata_raw + idx * 20;
        write_u32(&mut img, d_off, ilt_rvas[idx]);
        write_u32(&mut img, d_off + 12, dll_name_rvas[idx]);
        write_u32(&mut img, d_off + 16, iat_rvas[idx]);
    }

    // DataDirectory[1] = Import Table.
    write_u32(&mut img, opt_off + 112 + 8, desc_table_rva);
    write_u32(&mut img, opt_off + 112 + 12, desc_table_bytes as u32);

    // Emit PIC Win64 machine code in .text:
    //   sub rsp, 0x28
    //   mov ecx, a
    //   mov edx, b
    //   call qword ptr [rip + disp_add]
    //   mov ecx, eax
    //   call qword ptr [rip + disp_exit]
    //   add rsp, 0x28
    //   ret
    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    code.push(0xB9); // mov ecx, imm32
    code.extend_from_slice(&a.to_le_bytes());
    code.push(0xBA); // mov edx, imm32
    code.extend_from_slice(&b.to_le_bytes());
    let next_rip_add = text_rva + (code.len() as u32) + 6;
    let disp_add = (iat_rvas[0] as i32) - (next_rip_add as i32);
    code.extend_from_slice(&[0xFF, 0x15]); // call [rip + disp32]
    code.extend_from_slice(&disp_add.to_le_bytes());
    code.extend_from_slice(&[0x89, 0xC1]); // mov ecx, eax
    let next_rip_exit = text_rva + (code.len() as u32) + 6;
    let disp_exit = (iat_rvas[1] as i32) - (next_rip_exit as i32);
    code.extend_from_slice(&[0xFF, 0x15]); // call [rip + disp32]
    code.extend_from_slice(&disp_exit.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 0x28; ret

    img[text_raw..text_raw + code.len()].copy_from_slice(&code);

    // Section 0: .text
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

    // Section 1: .rdata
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

/// Compiles a real ABI v2 `IMPORT_PROVIDER` + `RUNTIME_EXT` shared library exporting
/// `al_plugin_describe_v2`, providing `al_sample_ext.dll!AlSampleAdd` (Win64 ABI),
/// and recording lifecycle events to `marker_log`.
fn compile_v2_import_provider_plugin(
    plugins_root: &Path,
    dir_name: &str,
    id: &str,
    marker_log: &Path,
) -> PathBuf {
    let dir = plugins_root.join(dir_name);
    fs::create_dir_all(&dir).expect("create v2 plugin dir");
    let lib_name = lib_filename(id);
    let lib_path = dir.join(&lib_name);
    let src_path = dir.join("plugin_v2_src.rs");
    let escaped_log = marker_log.to_string_lossy().replace('\\', "\\\\");
    let caps_bits =
        (AlPluginCapabilities::IMPORT_PROVIDER | AlPluginCapabilities::RUNTIME_EXT).bits();

    let src = format!(
        r#"
#![allow(improper_ctypes_definitions)]
use std::ffi::{{c_char, c_void}};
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
}}

fn record(line: &str) {{
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open("{escaped_log}")
        .expect("open marker log");
    let _ = writeln!(f, "{id}:{{line}}");
}}

unsafe extern "win64" fn sample_add(a: u64, b: u64) -> u64 {{
    a.wrapping_add(b)
}}

unsafe extern "C" fn plugin_init(host: *const AlHostServices) -> i32 {{
    if host.is_null() {{
        return -1;
    }}
    let h = unsafe {{ &*host }};
    if h.abi_version != {AL_PLUGIN_ABI_V2} {{
        return -2;
    }}
    record("init:v2");
    0
}}

unsafe extern "C" fn plugin_shutdown() {{
    record("shutdown");
}}

unsafe extern "C" fn plugin_resolve_import(
    dll_utf8: *const u8,
    dll_len: usize,
    sym_utf8: *const u8,
    sym_len: usize,
    ordinal: u16,
) -> *const c_void {{
    if dll_utf8.is_null() || dll_len == 0 {{
        return std::ptr::null();
    }}
    let dll = unsafe {{ std::slice::from_raw_parts(dll_utf8, dll_len) }};
    let Ok(dll_str) = std::str::from_utf8(dll) else {{
        return std::ptr::null();
    }};
    if !dll_str.eq_ignore_ascii_case("al_sample_ext.dll") {{
        return std::ptr::null();
    }}
    if sym_len == 0 {{
        if ordinal == 0 || ordinal == 1 {{
            return sample_add as *const () as *const c_void;
        }}
        return std::ptr::null();
    }}
    if sym_utf8.is_null() {{
        return std::ptr::null();
    }}
    let sym = unsafe {{ std::slice::from_raw_parts(sym_utf8, sym_len) }};
    if sym == b"AlSampleAdd" {{
        record("resolve:al_sample_ext.dll!AlSampleAdd");
        return sample_add as *const () as *const c_void;
    }}
    std::ptr::null()
}}

unsafe extern "C" fn plugin_on_guest_start(image_base: u64, image_size: u64) -> i32 {{
    if image_base == 0 || image_size == 0 {{
        return -1;
    }}
    record("guest_start");
    0
}}

unsafe extern "C" fn plugin_on_guest_exit(exit_code: i32) {{
    record(&format!("guest_exit:{{exit_code}}"));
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
            name: b"Sample Import Provider\0".as_ptr().cast(),
            version: b"2.0.0\0".as_ptr().cast(),
            author: b"AnotherLayer Test\0".as_ptr().cast(),
            license: b"MIT\0".as_ptr().cast(),
        }};
        *out_vtable = AlPluginVtableV2 {{
            struct_size: std::mem::size_of::<AlPluginVtableV2>() as u32,
            init: Some(plugin_init),
            shutdown: Some(plugin_shutdown),
            on_frame_end: None,
            poll_input: None,
            resolve_import: Some(plugin_resolve_import),
            on_guest_start: Some(plugin_on_guest_start),
            on_guest_exit: Some(plugin_on_guest_exit),
        }};
    }}
    0
}}
"#
    );

    fs::write(&src_path, src).expect("write v2 plugin source");
    let out = Command::new(rustc_program())
        .args(["--edition", "2021", "--crate-type", "cdylib", "-O"])
        .arg(&src_path)
        .arg("-o")
        .arg(&lib_path)
        .output()
        .expect("invoke rustc for v2 plugin");
    assert!(
        out.status.success(),
        "rustc v2 plugin failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = fs::remove_file(&src_path);

    let sha = sha256_hex(&fs::read(&lib_path).expect("read compiled v2 plugin"));
    fs::write(
        dir.join("plugin.json"),
        format!(
            r#"{{"id":"{id}","name":"Sample Import Provider","version":"2.0.0","abi_version":2,"entry_library":"{lib_name}","capabilities":["import_provider","runtime_ext"],"sha256":"{sha}"}}"#
        ),
    )
    .expect("write v2 plugin.json");

    lib_path
}

/// Compiles a minimal ABI v1 plugin exporting `al_plugin_describe_v1` to verify full
/// backward compatibility alongside ABI v2 plugins.
fn compile_v1_compat_plugin(
    plugins_root: &Path,
    dir_name: &str,
    id: &str,
    marker_log: &Path,
) -> PathBuf {
    let dir = plugins_root.join(dir_name);
    fs::create_dir_all(&dir).expect("create v1 plugin dir");
    let lib_name = lib_filename(id);
    let lib_path = dir.join(&lib_name);
    let src_path = dir.join("plugin_v1_src.rs");
    let escaped_log = marker_log.to_string_lossy().replace('\\', "\\\\");
    let caps_bits = AlPluginCapabilities::TELEMETRY.bits();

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

fn record(line: &str) {{
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open("{escaped_log}")
        .expect("open marker log");
    let _ = writeln!(f, "{id}:{{line}}");
}}

unsafe extern "C" fn plugin_init(host: *const AlHostServices) -> i32 {{
    if host.is_null() {{
        return -1;
    }}
    let h = unsafe {{ &*host }};
    if h.abi_version != {AL_PLUGIN_ABI_V1} {{
        return -2;
    }}
    record("init:v1");
    0
}}

unsafe extern "C" fn plugin_shutdown() {{
    record("shutdown");
}}

#[no_mangle]
pub unsafe extern "C" fn al_plugin_describe_v1(
    out_info: *mut AlPluginInfo,
    out_vtable: *mut AlPluginVtable,
) -> i32 {{
    if out_info.is_null() || out_vtable.is_null() {{
        return -1;
    }}
    unsafe {{
        *out_info = AlPluginInfo {{
            abi_version: {AL_PLUGIN_ABI_V1},
            magic: {AL_PLUGIN_MAGIC},
            struct_size: std::mem::size_of::<AlPluginInfo>() as u32,
            capabilities: {caps_bits},
            name: b"Compat V1 Telemetry\0".as_ptr().cast(),
            version: b"1.0.0\0".as_ptr().cast(),
            author: b"AnotherLayer Test\0".as_ptr().cast(),
            license: b"MIT\0".as_ptr().cast(),
        }};
        *out_vtable = AlPluginVtable {{
            struct_size: std::mem::size_of::<AlPluginVtable>() as u32,
            init: Some(plugin_init),
            shutdown: Some(plugin_shutdown),
            on_frame_end: None,
            poll_input: None,
        }};
    }}
    0
}}
"#
    );

    fs::write(&src_path, src).expect("write v1 plugin source");
    let out = Command::new(rustc_program())
        .args(["--edition", "2021", "--crate-type", "cdylib", "-O"])
        .arg(&src_path)
        .arg("-o")
        .arg(&lib_path)
        .output()
        .expect("invoke rustc for v1 plugin");
    assert!(
        out.status.success(),
        "rustc v1 plugin failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = fs::remove_file(&src_path);

    let sha = sha256_hex(&fs::read(&lib_path).expect("read compiled v1 plugin"));
    fs::write(
        dir.join("plugin.json"),
        format!(
            r#"{{"id":"{id}","name":"Compat V1 Telemetry","version":"1.0.0","abi_version":1,"entry_library":"{lib_name}","capabilities":["telemetry"],"sha256":"{sha}"}}"#
        ),
    )
    .expect("write v1 plugin.json");

    lib_path
}

#[test]
fn pe64_guest_fails_without_plugins_and_succeeds_with_abi_v2_import_provider() {
    let temp = TempDir::new("e2e");
    let plugins_dir = temp.path().join("plugins");
    fs::create_dir_all(&plugins_dir).expect("create plugins dir");
    let marker_log = temp.path().join("lifecycle.log");

    // Compile both an ABI v1 plugin and an ABI v2 IMPORT_PROVIDER plugin into the same dir.
    let _v1_lib = compile_v1_compat_plugin(&plugins_dir, "01-compat-v1", "compat_v1", &marker_log);
    let _v2_lib =
        compile_v2_import_provider_plugin(&plugins_dir, "02-sample-ext", "sample_ext", &marker_log);

    // Build synthetic PE64 importing al_sample_ext.dll!AlSampleAdd(17, 25) -> ExitProcess(42).
    let pe_bytes = build_sample_ext_pe64(17, 25);
    let cfg = ExternalExecConfig {
        live_gpu: false,
        ..ExternalExecConfig::default()
    };

    // 1. Without plugins: must fail cleanly with unresolved PE64 imports error.
    let err = execute_external_pe64_bytes(
        &pe_bytes,
        "sample_ext_guest.exe",
        "sample_ext_guest.exe",
        &cfg,
    )
    .expect_err("PE64 importing al_sample_ext.dll!AlSampleAdd must fail without plugins");
    let err_msg = err.to_string();
    assert!(
        err_msg.contains("al_sample_ext.dll") && err_msg.contains("AlSampleAdd"),
        "expected unresolved import message for al_sample_ext.dll!AlSampleAdd, got: {err_msg}"
    );

    // 2. With opt-in strict SHA-256 policy: load v1 + v2 plugins and execute PE64 guest.
    let policy = PluginPolicy::opt_in_default().with_require_sha256(true);
    let (registry, load_report) =
        PluginRegistry::discover_and_load(&plugins_dir, &policy, AlHostServices::default())
            .expect("discover_and_load v1 + v2 plugins");
    assert!(
        load_report.rejected.is_empty(),
        "unexpected rejected plugins: {:?}",
        load_report.rejected
    );
    assert_eq!(registry.len(), 2);
    assert_eq!(registry.import_provider_count(), 1);
    assert!(registry.has_import_providers());

    let registry = Arc::new(registry);
    let report = execute_external_pe64_bytes_with_plugins(
        &pe_bytes,
        "sample_ext_guest.exe",
        "sample_ext_guest.exe",
        &cfg,
        Some(Arc::clone(&registry)),
    )
    .expect("PE64 guest must succeed with ABI v2 IMPORT_PROVIDER plugin");

    assert_eq!(report.guest_exit_code, 42);
    assert_eq!(report.exit_intercepted_via, "ExitProcess");
    assert_eq!(report.plugin_provided_imports, 1);
    assert_eq!(report.wx_violations, 0);

    // Unload plugins cleanly (reverse order shutdown) and verify full lifecycle sequence.
    drop(registry);

    let events = fs::read_to_string(&marker_log).expect("read lifecycle marker log");
    let lines: Vec<&str> = events.lines().collect();
    assert_eq!(
        lines,
        vec![
            "compat_v1:init:v1",
            "sample_ext:init:v2",
            "sample_ext:resolve:al_sample_ext.dll!AlSampleAdd",
            "sample_ext:guest_start",
            "sample_ext:guest_exit:42",
            "sample_ext:shutdown",
            "compat_v1:shutdown",
        ]
    );
}

#[test]
fn al_run_cli_exec_with_enable_plugins_resolves_v2_import_provider() {
    let temp = TempDir::new("cli");
    let plugins_dir = temp.path().join("plugins");
    fs::create_dir_all(&plugins_dir).expect("create plugins dir");
    let marker_log = temp.path().join("cli_lifecycle.log");

    let _v2_lib =
        compile_v2_import_provider_plugin(&plugins_dir, "01-sample-ext", "sample_ext", &marker_log);

    let pe_path = temp.path().join("sample_ext_cli.exe");
    fs::write(&pe_path, build_sample_ext_pe64(19, 23)).expect("write synthetic PE64");

    let al_run = env!("CARGO_BIN_EXE_al-run");

    // 1. Without --enable-plugins: fails with unresolved PE64 import.
    let no_plug = Command::new(al_run)
        .args(["--exec", pe_path.to_str().unwrap(), "--no-gpu"])
        .output()
        .expect("run al-run without plugins");
    assert!(
        !no_plug.status.success(),
        "al-run without --enable-plugins must fail"
    );
    let stderr_no = String::from_utf8_lossy(&no_plug.stderr);
    assert!(
        stderr_no.contains("al_sample_ext.dll") && stderr_no.contains("AlSampleAdd"),
        "expected unresolved import diagnostic, stderr: {stderr_no}"
    );

    // 2. With --enable-plugins --plugins-dir --plugins-strict: succeeds with exit code 42!
    let with_plug = Command::new(al_run)
        .args([
            "--exec",
            pe_path.to_str().unwrap(),
            "--no-gpu",
            "--enable-plugins",
            "--plugins-dir",
            plugins_dir.to_str().unwrap(),
            "--plugins-strict",
        ])
        .output()
        .expect("run al-run with ABI v2 plugin");
    let stdout = String::from_utf8_lossy(&with_plug.stdout);
    let stderr = String::from_utf8_lossy(&with_plug.stderr);
    assert_eq!(
        with_plug.status.code(),
        Some(42),
        "expected guest exit code 42; stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("plugin_imports=1"),
        "expected `plugin_imports=1` in [exec] summary; stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("1 import_provider"),
        "expected import_provider count in plugin summary; stdout:\n{stdout}"
    );

    let events = fs::read_to_string(&marker_log).expect("read CLI lifecycle log");
    let lines: Vec<&str> = events.lines().collect();
    assert_eq!(
        lines,
        vec![
            "sample_ext:init:v2",
            "sample_ext:resolve:al_sample_ext.dll!AlSampleAdd",
            "sample_ext:guest_start",
            "sample_ext:guest_exit:42",
            "sample_ext:shutdown",
        ]
    );
}
