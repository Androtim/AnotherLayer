//! Entry #326 integration tests: actionable PE arch rejection, deduplicated missing-import
//! summaries, `.pdata`-annotated unhandled fault diagnostics, and plugin manifest/CLI hardening.

use al_core::plugin_abi::{PluginPolicy, MAX_PLUGIN_MANIFEST_BYTES};
use al_loader::{
    RuntimeFunction, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_FILE_MACHINE_ARM64,
    IMAGE_FILE_MACHINE_I386, IMAGE_NT_OPTIONAL_HDR32_MAGIC, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE, IMAGE_SCN_CNT_CODE, IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
};
use al_runtime::diagnostics::{
    linux_signal_name, win64_exception_name, GuestFaultDiagnostic, PdataFunctionRange,
    EXCEPTION_ILLEGAL_INSTRUCTION,
};
use al_runtime::plugin_loader::{discover_manifests, ManifestRejectionReason};
use al_runtime::{
    execute_external_pe64_bytes, inspect_external_pe64_bytes, ExternalExecConfig, SehUnwindTable,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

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
            std::env::temp_dir().join(format!("al_entry326_{tag}_{}_{}", std::process::id(), n));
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

fn build_stub_pe_with_machine(machine: u16, opt_magic: u16) -> Vec<u8> {
    let mut img = vec![0u8; 0x200];
    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, 0x40);
    write_u32(&mut img, 0x40, IMAGE_NT_SIGNATURE);
    write_u16(&mut img, 0x44, machine);
    write_u16(&mut img, 0x44 + 16, 240);
    let opt = 0x44 + 20;
    write_u16(&mut img, opt, opt_magic);
    img
}

/// Builds a minimal valid PE64 executable with a single `.text` section, optional `.pdata`
/// entry covering `[0x1000..0x1000 + code.len())`, and optional duplicate missing imports.
fn build_minimal_pe64(
    code: &[u8],
    include_pdata: bool,
    import_specs: &[(&str, &[&str])],
) -> Vec<u8> {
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
    let num_sections = if include_pdata { 3u16 } else { 2u16 };

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, nt_off as u32);
    write_u32(&mut img, nt_off, IMAGE_NT_SIGNATURE);
    write_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff_off + 2, num_sections);
    write_u16(&mut img, coff_off + 16, opt_size as u16);
    write_u16(&mut img, coff_off + 18, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt_off + 16, text_rva); // AddressOfEntryPoint
    write_u64(&mut img, opt_off + 24, 0x0000_0001_4000_0000); // ImageBase
    write_u32(&mut img, opt_off + 32, 0x1000); // SectionAlignment
    write_u32(&mut img, opt_off + 36, 0x200); // FileAlignment
    write_u32(&mut img, opt_off + 56, 0x4000); // SizeOfImage
    write_u32(&mut img, opt_off + 60, 0x400); // SizeOfHeaders
    write_u16(&mut img, opt_off + 68, 3); // Console subsystem
    write_u16(&mut img, opt_off + 70, 0x8160); // NX + HIGH_ENTROPY + DYNAMIC_BASE
    write_u32(&mut img, opt_off + 108, 16); // NumberOfRvaAndSizes

    // Copy .text code.
    img[text_raw..text_raw + code.len()].copy_from_slice(code);

    // Build import table inside .rdata (if requested).
    if !import_specs.is_empty() {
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
    }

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

    // Section 2: .pdata (optional)
    if include_pdata {
        let pdata_rva = 0x3000u32;
        let pdata_raw = 0x1000usize;
        let unwind_rva = 0x2500u32;
        let unwind_raw = rdata_raw + 0x500;
        // Minimal valid UNWIND_INFO header (version=1, flags=0, prolog=0, count=0).
        img[unwind_raw] = 0x01;
        // Single RUNTIME_FUNCTION covering [text_rva .. text_rva + max(code.len(), 16)).
        let fn_end = text_rva + (code.len().max(16) as u32);
        write_u32(&mut img, pdata_raw, text_rva);
        write_u32(&mut img, pdata_raw + 4, fn_end);
        write_u32(&mut img, pdata_raw + 8, unwind_rva);

        // DataDirectory[3] = Exception Table (.pdata).
        write_u32(&mut img, opt_off + 112 + 3 * 8, pdata_rva);
        write_u32(&mut img, opt_off + 112 + 3 * 8 + 4, 12);

        let s2 = sec_off + 80;
        img[s2..s2 + 6].copy_from_slice(b".pdata");
        write_u32(&mut img, s2 + 8, 0x200);
        write_u32(&mut img, s2 + 12, pdata_rva);
        write_u32(&mut img, s2 + 16, 0x200);
        write_u32(&mut img, s2 + 20, pdata_raw as u32);
        write_u32(
            &mut img,
            s2 + 36,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
        );
    }

    img
}

#[test]
fn rejects_32bit_x86_and_arm64_pe_with_actionable_diagnostics() {
    let pe32 = build_stub_pe_with_machine(IMAGE_FILE_MACHINE_I386, IMAGE_NT_OPTIONAL_HDR32_MAGIC);
    let err = inspect_external_pe64_bytes(&pe32, "legacy32.exe", false).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("32-bit x86"), "unexpected error: {msg}");
    assert!(msg.contains("0x014c"), "unexpected error: {msg}");
    assert!(msg.contains("0x8664"), "unexpected error: {msg}");

    let arm64 = build_stub_pe_with_machine(IMAGE_FILE_MACHINE_ARM64, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    let err = execute_external_pe64_bytes(
        &arm64,
        "arm64.exe",
        r"C:\arm64.exe",
        &ExternalExecConfig::default(),
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("ARM64"), "unexpected error: {msg}");
    assert!(msg.contains("0xaa64"), "unexpected error: {msg}");
}

#[test]
fn inspection_deduplicates_missing_imports_and_reports_pdata_fault_format() {
    let pe = build_minimal_pe64(
        &[0x31, 0xC0, 0xC3],
        true,
        &[
            ("missing_alpha.dll", &["AlphaMissing", "AlphaMissing"]),
            ("MISSING_ALPHA.DLL", &["AlphaMissing"]),
            ("missing_beta.dll", &["BetaMissing"]),
        ],
    );
    let insp = inspect_external_pe64_bytes(&pe, "missing_test.exe", false).unwrap();
    assert_eq!(insp.total_imports, 4);
    assert_eq!(
        insp.linux_unresolved_symbols.len(),
        2,
        "expected deduplicated unresolved symbols, got {:?}",
        insp.linux_unresolved_symbols
    );
    let summary = insp.missing_import_summary();
    assert_eq!(summary.by_dll.len(), 2);
    let text = summary.format_text();
    assert!(text.contains("missing_alpha.dll: AlphaMissing"));
    assert!(text.contains("missing_beta.dll: BetaMissing"));

    // Verify Entry #321 SehUnwindTable lookup integrates cleanly with GuestFaultDiagnostic.
    let base = 0x0000_0001_4000_0000u64;
    let table = SehUnwindTable::register(
        base,
        &[RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1040,
            unwind_info_rva: 0x2500,
        }],
        None,
    )
    .unwrap();
    let fault_rip = base + 0x1002;
    let pdata_hit = table
        .lookup_function_entry(fault_rip)
        .map(PdataFunctionRange::from)
        .expect(".pdata lookup should hit");
    let diag = GuestFaultDiagnostic {
        exception_code: EXCEPTION_ILLEGAL_INSTRUCTION,
        exception_name: win64_exception_name(EXCEPTION_ILLEGAL_INSTRUCTION).to_owned(),
        signal_name: Some(linux_signal_name(4).to_owned()),
        access_kind: None,
        module_name: Some("missing_test.exe".to_owned()),
        module_base: Some(base),
        module_rva: Some(fault_rip - base),
        pdata_function: Some(pdata_hit),
        rip: fault_rip,
        rsp: Some(0x7FFF_0000_1000),
        rbp: Some(0x7FFF_0000_1040),
        fault_addr: Some(fault_rip),
        thread_id: Some(7),
        delay_load_hint: None,
    };
    let rendered = diag.format_text();
    assert!(rendered.contains("EXCEPTION_ILLEGAL_INSTRUCTION"));
    assert!(rendered.contains("missing_test.exe+0x1002"));
    assert!(rendered.contains("[0x00001000..0x00001040) unwind_info=0x00002500"));
    assert!(!rendered.contains('\u{2014}'));
}

#[test]
fn plugin_loader_rejects_malformed_manifests_and_traversal_paths() {
    let temp = TempDir::new("plugins");
    let root = temp.path();
    let policy = PluginPolicy::opt_in_default();

    // 1. Disabled-by-default skips traversal root without touching filesystem.
    let disabled = discover_manifests(Path::new("../never_touched"), &PluginPolicy::disabled())
        .expect("disabled discovery must succeed");
    assert!(!disabled.enabled);

    // 2. Empty and traversal root paths are rejected.
    assert!(discover_manifests(Path::new(""), &policy).is_err());
    assert!(discover_manifests(Path::new("   "), &policy).is_err());
    assert!(discover_manifests(Path::new("../escape"), &policy).is_err());

    // 3. Invalid UTF-8 plugin.json.
    let bad_utf8_dir = root.join("bad-utf8");
    fs::create_dir_all(&bad_utf8_dir).unwrap();
    fs::write(bad_utf8_dir.join("plugin.json"), [0xFF, 0xFE, 0xFD]).unwrap();

    // 4. UTF-8 BOM plugin.json.
    let bom_dir = root.join("bom-manifest");
    fs::create_dir_all(&bom_dir).unwrap();
    fs::write(
        bom_dir.join("plugin.json"),
        "\u{FEFF}{\"id\":\"bom\",\"name\":\"BOM\",\"version\":\"1.0.0\",\"abi_version\":1,\"entry_library\":\"lib.so\",\"capabilities\":[\"telemetry\"]}",
    )
    .unwrap();

    // 5. Empty plugin.json.
    let empty_dir = root.join("empty-manifest");
    fs::create_dir_all(&empty_dir).unwrap();
    fs::write(empty_dir.join("plugin.json"), "   \n  ").unwrap();

    // 6. Malformed truncated JSON.
    let bad_json_dir = root.join("bad-json");
    fs::create_dir_all(&bad_json_dir).unwrap();
    fs::write(bad_json_dir.join("plugin.json"), "{\"id\":\"broken\"").unwrap();

    // 7. Oversized plugin.json.
    let huge_dir = root.join("huge-manifest");
    fs::create_dir_all(&huge_dir).unwrap();
    let huge_payload = " ".repeat((MAX_PLUGIN_MANIFEST_BYTES as usize) + 64);
    fs::write(huge_dir.join("plugin.json"), huge_payload).unwrap();

    // 8. entry_library traversal attempt.
    let trav_dir = root.join("trav-lib");
    fs::create_dir_all(&trav_dir).unwrap();
    fs::write(
        trav_dir.join("plugin.json"),
        "{\"id\":\"trav-lib\",\"name\":\"Trav\",\"version\":\"1.0.0\",\"abi_version\":1,\"entry_library\":\"../evil.so\",\"capabilities\":[\"telemetry\"]}",
    )
    .unwrap();

    let report = discover_manifests(root, &policy).expect("scan should return report");
    assert_eq!(report.discovered.len(), 0);
    assert_eq!(report.rejected.len(), 6);

    let find_reason = |name: &str| {
        report
            .rejected
            .iter()
            .find(|r| r.dir_name == name)
            .map(|r| r.reason.to_string())
            .unwrap_or_default()
    };
    assert!(
        find_reason("bad-utf8").contains("not valid UTF-8"),
        "got: {}",
        find_reason("bad-utf8")
    );
    assert!(
        find_reason("bom-manifest").contains("BOM"),
        "got: {}",
        find_reason("bom-manifest")
    );
    assert!(
        find_reason("empty-manifest").contains("empty"),
        "got: {}",
        find_reason("empty-manifest")
    );
    assert!(
        !find_reason("bad-json").is_empty(),
        "bad-json must be rejected"
    );
    assert!(
        find_reason("huge-manifest").contains("byte limit"),
        "got: {}",
        find_reason("huge-manifest")
    );
    let trav_reason = report
        .rejected
        .iter()
        .find(|r| r.dir_name == "trav-lib")
        .expect("trav-lib must be rejected");
    assert!(matches!(
        trav_reason.reason,
        ManifestRejectionReason::OutsidePluginsRoot | ManifestRejectionReason::InvalidManifest(_)
    ));
}

#[test]
fn al_run_cli_enforces_diagnostics_path_guards_and_json_contract() {
    let bin = env!("CARGO_BIN_EXE_al-run");
    let temp = TempDir::new("cli");

    let pe32_path = temp.path().join("legacy32.exe");
    fs::write(
        &pe32_path,
        build_stub_pe_with_machine(IMAGE_FILE_MACHINE_I386, IMAGE_NT_OPTIONAL_HDR32_MAGIC),
    )
    .unwrap();

    // --inspect on 32-bit PE gives clear architecture rejection.
    let out = Command::new(bin)
        .args(["--inspect", pe32_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("32-bit x86"), "stderr: {stderr}");

    // --exec on directory fails cleanly with non-zero exit code.
    let out = Command::new(bin)
        .args(["--exec", temp.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("is a directory"), "stderr: {stderr}");

    // --plugins-dir traversal rejected cleanly.
    let out = Command::new(bin)
        .args([
            "--enable-plugins",
            "--plugins-dir",
            "../escape",
            "--list-plugins",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("traversal"), "stderr: {stderr}");

    // --plugin-info traversal rejected cleanly.
    let out = Command::new(bin)
        .args(["--enable-plugins", "--plugin-info", "../bad"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("invalid plugin id"), "stderr: {stderr}");

    // --exec --inspect-only --json preserves pure JSON stdout contract.
    let valid_pe_path = temp.path().join("valid64.exe");
    fs::write(
        &valid_pe_path,
        build_minimal_pe64(&[0x31, 0xC0, 0xC3], true, &[]),
    )
    .unwrap();
    let out = Command::new(bin)
        .args([
            "--exec",
            valid_pe_path.to_str().unwrap(),
            "--inspect-only",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let trimmed = stdout.trim();
    assert!(
        trimmed.starts_with('{') && trimmed.ends_with('}'),
        "stdout: {stdout}"
    );
    assert!(trimmed.contains("\"report_kind\": \"anotherlayer_external_pe64_inspection\""));
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux_live_ud2_fault_populates_pdata_annotated_fault_diagnostic() {
    // `ud2` (0x0F 0x0B) at entry RVA 0x1000 triggers SIGILL -> EXCEPTION_ILLEGAL_INSTRUCTION.
    let pe = build_minimal_pe64(&[0x0F, 0x0B, 0xC3], true, &[]);
    let cfg = ExternalExecConfig {
        live_gpu: false,
        ..ExternalExecConfig::default()
    };
    let report = execute_external_pe64_bytes(&pe, "ud2_crash.exe", r"C:\Apps\ud2_crash.exe", &cfg)
        .expect("fault should be caught and returned as structured SignalFault report");
    assert_eq!(report.exit_intercepted_via, "SignalFault");
    let diag = report
        .fault_diagnostic
        .as_ref()
        .expect("fault_diagnostic must be populated on SignalFault");
    assert_eq!(diag.exception_code, EXCEPTION_ILLEGAL_INSTRUCTION);
    assert_eq!(diag.signal_name.as_deref(), Some("SIGILL"));
    assert_eq!(diag.module_name.as_deref(), Some("ud2_crash.exe"));
    assert_eq!(diag.module_rva, Some(0x1000));
    let pdata = diag
        .pdata_function
        .expect("fault inside .pdata entry must annotate function range");
    assert_eq!(pdata.begin_rva, 0x1000);
    assert!(pdata.end_rva >= 0x1010);

    let trace_json = report.to_trace_json();
    assert!(trace_json.contains("\"fault_diagnostic\":"));
    assert!(trace_json.contains("\"module\":\"ud2_crash.exe\""));
    assert!(trace_json.contains("\"module_rva\":\"0x1000\""));
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux_live_exec_deduplicates_unresolved_import_error() {
    let pe = build_minimal_pe64(
        &[0x31, 0xC0, 0xC3],
        false,
        &[
            ("nope_one.dll", &["NopeFn", "NopeFn"]),
            ("NOPE_ONE.DLL", &["NopeFn"]),
            ("nope_two.dll", &["OtherFn"]),
        ],
    );
    let cfg = ExternalExecConfig {
        live_gpu: false,
        ..ExternalExecConfig::default()
    };
    let err =
        execute_external_pe64_bytes(&pe, "missing_exec.exe", r"C:\Apps\missing_exec.exe", &cfg)
            .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("2 unique unresolved PE64 import(s)"),
        "got: {msg}"
    );
    assert!(msg.contains("4 total references"), "got: {msg}");
    assert!(msg.contains("across 2 DLL(s)"), "got: {msg}");
    assert!(msg.contains("NopeFn"), "got: {msg}");
    assert!(msg.contains("OtherFn"), "got: {msg}");
}
