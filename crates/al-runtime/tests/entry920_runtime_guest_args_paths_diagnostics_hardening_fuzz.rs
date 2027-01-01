//! Entry #920: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-runtime` guest-args parsing, CLI path/plugin-id validation, PE architecture
//! diagnostics, missing-import summaries, and crash/fault redaction bounds.

use al_runtime::{
    access_kind_label, dedupe_sorted_symbols, linux_signal_name, parse_guest_args_string,
    path_has_parent_traversal, pe_arch_diagnostic, redact_and_sanitize_diagnostic,
    validate_cli_path, validate_plugin_id_arg, win64_exception_name, GuestFaultDiagnostic,
    MissingImportSummary, PdataFunctionRange,
};
use std::path::Path;

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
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
fn guest_args_quoting_nul_stripping_and_token_cap() {
    run_on_1mib_stack("entry920-rt-guest-args", || {
        // Basic quoting, escaped quotes, empty quoted token, and NUL byte stripping.
        assert_eq!(parse_guest_args_string(""), Vec::<String>::new());
        assert_eq!(parse_guest_args_string("   \t\r\n  "), Vec::<String>::new());
        assert_eq!(
            parse_guest_args_string(r#"--flag "hello \"world\"" "" a\0b"#),
            vec!["--flag", "hello \"world\"", "", r"a\0b"]
        );
        assert_eq!(
            parse_guest_args_string("foo\0bar \"baz\0qux\""),
            vec!["foobar", "bazqux"]
        );
        // Unclosed quote does not panic and yields the remaining token cleanly.
        assert_eq!(
            parse_guest_args_string("--cfg \"unclosed value"),
            vec!["--cfg", "unclosed value"]
        );

        // Token flood exceeding MAX_GUEST_ARGS (4,096) is capped deterministically.
        let flood = "x ".repeat(5_000);
        let parsed = parse_guest_args_string(&flood);
        assert_eq!(parsed.len(), 4_096);
    });
}

#[test]
fn cli_path_traversal_and_plugin_id_bounds() {
    run_on_1mib_stack("entry920-rt-paths", || {
        // Empty, whitespace, NUL, control chars, leading dash, and > 32,767 byte paths rejected.
        assert!(validate_cli_path("--exec", "").is_err());
        assert!(validate_cli_path("--exec", "   ").is_err());
        assert!(validate_cli_path("--exec", "bad\0path.exe").is_err());
        assert!(validate_cli_path("--exec", "bad\npath.exe").is_err());
        assert!(validate_cli_path("--exec", "bad\x1bpath.exe").is_err());
        assert!(validate_cli_path("--exec", "--flag").is_err());
        assert!(validate_cli_path("--exec", "  -flag").is_err());
        let giant_path = "a".repeat(32_768);
        assert!(validate_cli_path("--exec", &giant_path).is_err());
        let max_ok = "a".repeat(32_767);
        assert!(validate_cli_path("--exec", &max_ok).is_ok());

        // Parent traversal detected across POSIX and Windows separators.
        assert!(path_has_parent_traversal(Path::new("..")));
        assert!(path_has_parent_traversal(Path::new("../secret")));
        assert!(path_has_parent_traversal(Path::new(r"a\..\b")));
        assert!(path_has_parent_traversal(Path::new(r"plugins\..\..\etc")));
        assert!(!path_has_parent_traversal(Path::new("./plugins/sample")));
        assert!(!path_has_parent_traversal(Path::new("a..b/c..d")));

        // Plugin ID rejects separators, colons, dots, whitespace, control chars, and > 128 bytes.
        assert!(validate_plugin_id_arg("").is_err());
        assert!(validate_plugin_id_arg(".").is_err());
        assert!(validate_plugin_id_arg("..").is_err());
        assert!(validate_plugin_id_arg("a/b").is_err());
        assert!(validate_plugin_id_arg(r"a\b").is_err());
        assert!(validate_plugin_id_arg("C:foo").is_err());
        assert!(validate_plugin_id_arg("foo\0bar").is_err());
        assert!(validate_plugin_id_arg("foo\tbar").is_err());
        assert!(validate_plugin_id_arg("-opt").is_err());
        assert!(validate_plugin_id_arg(&"p".repeat(129)).is_err());
        assert_eq!(validate_plugin_id_arg(&"p".repeat(128)).unwrap().len(), 128);
    });
}

#[test]
fn pe_arch_and_fault_diagnostics_redaction_bounds() {
    run_on_1mib_stack("entry920-rt-diag", || {
        // PE header with overflowing e_lfanew = u32::MAX must not panic.
        let mut bad_lfanew = vec![0u8; 128];
        bad_lfanew[0..2].copy_from_slice(b"MZ");
        bad_lfanew[0x3C..0x40].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(pe_arch_diagnostic(&bad_lfanew).is_none());

        // Truncated non-MZ / ELF / Mach-O / ZIP headers.
        assert!(pe_arch_diagnostic(&[]).is_some());
        assert!(pe_arch_diagnostic(b"\x7fELF").is_some());
        assert!(pe_arch_diagnostic(&0xFEED_FACFu32.to_be_bytes()).is_some());
        assert!(pe_arch_diagnostic(b"PK\x03\x04").is_some());

        // Secret redaction & JSON escaping across control chars and host paths.
        let dirty = "API_KEY=secret123&PASSWORD=hunter2;TOKEN=tok999 \"quote\" \\slash\n\t\x07";
        let redacted = redact_and_sanitize_diagnostic(dirty);
        assert!(!redacted.contains("secret123"));
        assert!(!redacted.contains("hunter2"));
        assert!(!redacted.contains("tok999"));
        assert!(redacted.contains("API_KEY=[REDACTED]"));
        assert!(redacted.contains("PASSWORD=[REDACTED]"));
        assert!(redacted.contains("TOKEN=[REDACTED]"));

        let diag = GuestFaultDiagnostic {
            exception_code: 0xC000_0005,
            exception_name: win64_exception_name(0xC000_0005).to_owned(),
            signal_name: Some(linux_signal_name(11).to_owned()),
            access_kind: access_kind_label(8).map(str::to_owned),
            module_name: Some("mod\"bad\\\n.dll".to_owned()),
            module_base: Some(0x1_4000_0000),
            module_rva: Some(0x2000),
            pdata_function: Some(PdataFunctionRange {
                begin_rva: 0x1F00,
                end_rva: 0x2100,
                unwind_info_rva: 0x5000,
            }),
            rip: 0x1_4000_2000,
            rsp: Some(0x7FFF_0000),
            rbp: None,
            fault_addr: Some(0x0018),
            thread_id: Some(7),
            delay_load_hint: Some(dirty.to_owned()),
        };
        let text = diag.format_text();
        let json = diag.to_json();
        assert!(!text.contains("secret123"));
        assert!(!json.contains("secret123"));
        assert!(!text.contains('\u{2014}'));
        assert!(!json.contains('\u{2014}'));
        assert!(json.starts_with('{') && json.ends_with('}'));

        // MissingImportSummary deduplicates case-insensitively and ignores blanks.
        let summary = MissingImportSummary::from_raw_entries(&[
            "".to_owned(),
            "   ".to_owned(),
            "KERNEL32.dll!Foo".to_owned(),
            "kernel32.dll!foo".to_owned(),
            "no_bang_symbol".to_owned(),
        ])
        .with_delay_load_failures(&["d3d12.dll!Bar".to_owned(), "D3D12.DLL!bar".to_owned()]);
        assert_eq!(summary.unique_entries.len(), 2);
        assert_eq!(summary.delay_load_failures.len(), 1);
        assert!(!summary.is_empty());
        assert!(!summary.format_compact().is_empty());
        assert!(!summary.format_text().is_empty());
        assert_eq!(
            dedupe_sorted_symbols(&["A!x".to_owned(), "a!X".to_owned()]).len(),
            1
        );
    });
}

#[test]
fn fuzz_1000_cases_runtime_args_paths_diagnostics_on_1mib_stack() {
    run_on_1mib_stack("entry920-rt-fuzz-1000", || {
        let mut rng = XorShift64(0xE920_0920_A100_0002);
        const ALPHABET: &[u8] = b"abcXYZ0123456789 _-\"\\/:;=&.\t\n\0!#";

        for case in 0..1_000u64 {
            let len = rng.next_usize(192);
            let mut s = String::with_capacity(len);
            for _ in 0..len {
                let b = ALPHABET[rng.next_usize(ALPHABET.len())];
                s.push(b as char);
            }

            // 1. parse_guest_args_string never panics and strips all NULs.
            let tokens = parse_guest_args_string(&s);
            assert!(tokens.len() <= 4_096);
            for tok in &tokens {
                assert!(!tok.contains('\0'));
            }

            // 2. Path & plugin-id validators never panic and reject bad inputs cleanly.
            let _ = validate_cli_path("--exec", &s);
            let _ = path_has_parent_traversal(Path::new(&s));
            if let Ok(pid) = validate_plugin_id_arg(&s) {
                assert!(pid.len() <= 128);
                assert!(!pid.contains('/'));
                assert!(!pid.contains('\\'));
                assert!(!pid.contains(".."));
                assert!(!pid.contains('\0'));
            }

            // 3. PE architecture detector on arbitrary bytes never panics.
            let pe_len = rng.next_usize(256);
            let mut bytes = vec![0u8; pe_len];
            for b in &mut bytes {
                *b = rng.next_u32() as u8;
            }
            if pe_len >= 64 && rng.next_usize(3) == 0 {
                bytes[0] = b'M';
                bytes[1] = b'Z';
            }
            let _ = pe_arch_diagnostic(&bytes);

            // 4. Diagnostics & redaction never panic and produce balanced JSON.
            let _ = redact_and_sanitize_diagnostic(&s);
            let raw_imports = vec![
                format!("KERNEL32.dll!{s}"),
                format!("user32.dll!Sym{case}"),
                s.clone(),
            ];
            let summary = MissingImportSummary::from_raw_entries(&raw_imports)
                .with_delay_load_failures(&[s.clone()]);
            let _ = summary.format_compact();
            let _ = summary.format_text();

            let diag = GuestFaultDiagnostic {
                exception_code: rng.next_u32(),
                exception_name: win64_exception_name(rng.next_u32()).to_owned(),
                signal_name: Some(linux_signal_name((rng.next_u32() % 20) as i32).to_owned()),
                access_kind: access_kind_label(rng.next_u64() % 10).map(str::to_owned),
                module_name: Some(s.clone()),
                module_base: Some(rng.next_u64()),
                module_rva: Some(rng.next_u64() & 0xFFFF_FFFF),
                pdata_function: if (case & 1) == 0 {
                    Some(PdataFunctionRange {
                        begin_rva: rng.next_u32(),
                        end_rva: rng.next_u32(),
                        unwind_info_rva: rng.next_u32(),
                    })
                } else {
                    None
                },
                rip: rng.next_u64(),
                rsp: Some(rng.next_u64()),
                rbp: Some(rng.next_u64()),
                fault_addr: Some(rng.next_u64()),
                thread_id: Some(rng.next_u32()),
                delay_load_hint: Some(format!("SECRET={s}")),
            };
            let text = diag.format_text();
            let json = diag.to_json();
            assert!(!text.is_empty());
            assert!(json.starts_with('{') && json.ends_with('}'));
        }
    });
}
