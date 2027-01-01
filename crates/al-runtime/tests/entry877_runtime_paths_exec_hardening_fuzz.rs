#![forbid(unsafe_code)]
//! Entry #877: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-runtime`
//! Guest-Execution, CLI Arguments, Path Translation, PE64/SEH Unwind, and Diagnostics
//! Serialization surfaces.
//!
//! Strictly CPU-only, offline, zero external crates (`SplitMix64` PRNG).

use al_loader::RuntimeFunction;
use al_runtime::diagnostics::{
    access_kind_label, linux_signal_name, path_has_parent_traversal, pe_arch_diagnostic,
    redact_and_sanitize_diagnostic, validate_cli_path, validate_plugin_id_arg,
    win64_exception_name, GuestFaultDiagnostic, MissingImportSummary, PdataFunctionRange,
    EXCEPTION_ACCESS_VIOLATION,
};
use al_runtime::external_exec::{
    inspect_external_pe64_bytes, parse_guest_args_string, sanitize_vmem_protect,
};
use al_runtime::pe64_boot::build_realistic_boot_pe64;
use al_runtime::seh::SehUnwindTable;
use al_runtime::seh_dispatch::{CScopeTable, CaptureContextSnapshot, WIN64_CONTEXT_SIZE};
use al_runtime::seh_unwind::{FunctionTableRegistry, GuestMemoryMap, UnwindContext};
use std::path::Path;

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

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn next_string(&mut self, max_len: usize) -> String {
        const ALPHABET: &[u8] =
            b"abcXYZ0123/\\.\0\"' \t\r\n-=:&;TOKEN=SECRET_123..\\\\?\\UNC\\srv\\share";
        let len = self.next_usize(max_len + 1);
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            let b = ALPHABET[self.next_usize(ALPHABET.len())];
            out.push(b as char);
        }
        out
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
}

#[test]
fn entry877_diagnostics_backslash_traversal_sanitization_and_cli_path_bounds() {
    // Bug 5.1: Backslash traversal must be caught on both Linux and Windows.
    assert!(path_has_parent_traversal(Path::new(r"..\plugins")));
    assert!(path_has_parent_traversal(Path::new(r"a\..\b")));
    assert!(path_has_parent_traversal(Path::new(r"foo/bar\..\baz")));
    assert!(!path_has_parent_traversal(Path::new(r"a\b\file..txt")));

    // Bug 5.2: GuestFaultDiagnostic::format_text must sanitize module/exception/access fields.
    let diag = GuestFaultDiagnostic {
        exception_code: EXCEPTION_ACCESS_VIOLATION,
        exception_name: "EXCEPTION_ACCESS_VIOLATION API_KEY=topsecret999".to_owned(),
        signal_name: Some("SIGSEGV TOKEN=leak_me".to_owned()),
        access_kind: Some("read PASSWORD=hunter2".to_owned()),
        module_name: Some(r"C:\Users\alice\SECRET=my_secret_val\app.exe".to_owned()),
        module_base: Some(0x0001_4000_0000),
        module_rva: Some(0x1000),
        pdata_function: Some(PdataFunctionRange {
            begin_rva: 0x1000,
            end_rva: 0x1100,
            unwind_info_rva: 0x2000,
        }),
        rip: 0x0001_4000_1000,
        rsp: Some(0x7FFF_0000_1000),
        rbp: None,
        fault_addr: Some(0x8),
        thread_id: Some(1),
        delay_load_hint: Some("ACCESS_KEY=xyz987 missing.dll!Foo".to_owned()),
    };
    let txt = diag.format_text();
    assert!(!txt.contains("topsecret999"));
    assert!(!txt.contains("leak_me"));
    assert!(!txt.contains("hunter2"));
    assert!(!txt.contains("my_secret_val"));
    assert!(!txt.contains("xyz987"));
    let json = diag.to_json();
    assert!(!json.contains("topsecret999"));
    assert!(!json.contains("my_secret_val"));

    // Bug 5.3: validate_cli_path rejects control chars and >32 KiB paths.
    assert!(validate_cli_path("--exec", "demo\n.exe").is_err());
    assert!(validate_cli_path("--exec", "demo\r.exe").is_err());
    assert!(validate_cli_path("--exec", "demo\x1b.exe").is_err());
    let oversized = "a".repeat(33_000);
    assert!(validate_cli_path("--exec", &oversized).is_err());
    assert!(validate_cli_path("--exec", "valid_app.exe").is_ok());
}

#[test]
fn entry877_parse_guest_args_nul_strip_and_cap_and_json_redaction() {
    // Bug 6.1: Interior NUL bytes stripped and token count capped at 4096.
    let nul_parsed = parse_guest_args_string("--flag foo\0bar \"quoted\0val\"");
    assert_eq!(nul_parsed, vec!["--flag", "foobar", "quotedval"]);
    assert!(nul_parsed.iter().all(|a| !a.contains('\0')));

    let mut huge_args = String::with_capacity(20_000);
    for _ in 0..5_000 {
        huge_args.push_str("a ");
    }
    let capped = parse_guest_args_string(&huge_args);
    assert_eq!(capped.len(), 4_096);

    // Bug 6.2: ExternalPe64Inspection::to_json redacts secrets in binary_name.
    let pe = build_realistic_boot_pe64();
    let inspection = inspect_external_pe64_bytes(&pe, "app_TOKEN=supersecret42.exe", false)
        .expect("inspect realistic boot pe64");
    let json = inspection.to_json();
    assert!(!json.contains("supersecret42"));
    assert!(json.contains("[REDACTED]"));
}

#[test]
fn entry877_seh_unwind_table_and_pdata_bounds() {
    let base = u64::MAX - 0x1000;
    let funcs = vec![
        // Valid entry within u64 space
        RuntimeFunction {
            begin_rva: 0x100,
            end_rva: 0x200,
            unwind_info_rva: 0x300,
        },
        // Inverted range (must be filtered)
        RuntimeFunction {
            begin_rva: 0x400,
            end_rva: 0x300,
            unwind_info_rva: 0x500,
        },
        // End RVA overflows u64::MAX (must be filtered)
        RuntimeFunction {
            begin_rva: 0x800,
            end_rva: 0x2000,
            unwind_info_rva: 0x900,
        },
    ];
    let table = SehUnwindTable::register(base, &funcs, None).expect("register seh table");
    assert_eq!(table.unwind_entry_count(), 1);
    assert!(table.lookup_function_entry(base + 0x150).is_some());
    assert!(table.lookup_function_entry(base + 0x200).is_none());
    assert!(table.lookup_function_entry(0).is_none());
}

#[test]
fn fuzz_1000_cli_args_paths_and_diagnostics_1mib_stack() {
    run_on_1mib_stack("fuzz_877_cli_diag", || {
        let mut rng = SplitMix64::new(0x0877_C110_0000_0003);
        for _ in 0..1000usize {
            let s = rng.next_string(96);
            let args = parse_guest_args_string(&s);
            assert!(args.len() <= 4_096);
            for a in &args {
                assert!(!a.contains('\0'));
            }

            let _ = validate_cli_path("--exec", &s);
            let _ = path_has_parent_traversal(Path::new(&s));
            let _ = validate_plugin_id_arg(&s);
            let _ = pe_arch_diagnostic(s.as_bytes());
            let _ = sanitize_vmem_protect(rng.next_u32());

            let raw_imports = vec![s.clone(), format!("kernel32.dll!{s}")];
            let summary = MissingImportSummary::from_raw_entries(&raw_imports)
                .with_delay_load_failures(&raw_imports);
            let _ = summary.format_compact();
            let _ = summary.format_text();

            let diag = GuestFaultDiagnostic {
                exception_code: rng.next_u32(),
                exception_name: win64_exception_name(rng.next_u32()).to_owned(),
                signal_name: Some(linux_signal_name(rng.next_u32() as i32).to_owned()),
                access_kind: access_kind_label(rng.next_u64() % 10).map(str::to_owned),
                module_name: Some(s.clone()),
                module_base: Some(rng.next_u64()),
                module_rva: Some(rng.next_u64()),
                pdata_function: None,
                rip: rng.next_u64(),
                rsp: Some(rng.next_u64()),
                rbp: Some(rng.next_u64()),
                fault_addr: Some(rng.next_u64()),
                thread_id: Some(rng.next_u32()),
                delay_load_hint: Some(s),
            };
            let _ = diag.format_text();
            let json = diag.to_json();
            assert!(json.starts_with('{') && json.ends_with('}'));
            let _ = redact_and_sanitize_diagnostic(&json);
        }
    });
}

#[test]
fn fuzz_1000_pe64_inspect_seh_unwind_and_scope_table_1mib_stack() {
    run_on_1mib_stack("fuzz_877_pe_seh", || {
        let mut rng = SplitMix64::new(0x0877_5E40_0000_0004);
        let base_pe = build_realistic_boot_pe64();
        let mut raw_ctx = [0u8; WIN64_CONTEXT_SIZE];

        for case_idx in 0..1000usize {
            // 1. Mutate realistic PE64 bytes and run inspect_external_pe64_bytes
            if case_idx % 5 == 0 {
                let mut mutated = base_pe.clone();
                let edits = 1 + rng.next_usize(4);
                for _ in 0..edits {
                    let idx = rng.next_usize(mutated.len());
                    mutated[idx] ^= (rng.next_u32() as u8).max(1);
                }
                let _ = inspect_external_pe64_bytes(&mutated, "fuzz.exe", false);
            } else {
                let mut junk = [0u8; 96];
                for b in &mut junk {
                    *b = rng.next_u32() as u8;
                }
                let cut = rng.next_usize(junk.len() + 1);
                let _ = inspect_external_pe64_bytes(&junk[..cut], "junk.exe", false);
            }

            // 2. Fuzz SehUnwindTable and FunctionTableRegistry
            let mut reg = FunctionTableRegistry::new();
            let n = rng.next_usize(8);
            let mut funcs = Vec::with_capacity(n);
            for _ in 0..n {
                funcs.push(RuntimeFunction {
                    begin_rva: rng.next_u32(),
                    end_rva: rng.next_u32(),
                    unwind_info_rva: rng.next_u32(),
                });
            }
            let base = rng.next_u64();
            let _ = SehUnwindTable::register(base, &funcs, None);
            let _ = reg.register_image_table(base, rng.next_u64(), &funcs);
            let _ = reg.lookup(rng.next_u64());

            // 3. Fuzz CaptureContextSnapshot roundtrip
            let snap = CaptureContextSnapshot::from_unwind_context(UnwindContext {
                rip: rng.next_u64(),
                rsp: rng.next_u64(),
                rbp: rng.next_u64(),
                eflags: rng.next_u32(),
                ..UnwindContext::default()
            });
            snap.populate_context_bytes(&mut raw_ctx);
            let (_flags, decoded) = CaptureContextSnapshot::from_context_bytes(&raw_ctx);
            assert_eq!(decoded.unwind.rip, snap.unwind.rip);

            // 4. Fuzz CScopeTable::parse with arbitrary guest memory
            let mut mem = GuestMemoryMap::new();
            let mut table_bytes = [0u8; 64];
            for b in &mut table_bytes {
                *b = rng.next_u32() as u8;
            }
            let addr = 0x1000_0000u64;
            mem.map_bytes(addr, &table_bytes);
            let _ = CScopeTable::read_from_guest(&mem, addr);
        }
    });
}
