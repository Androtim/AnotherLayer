#![forbid(unsafe_code)]
//! Entry #727: Targeted edge-case regression tests and a deterministic 1,000-case fuzz harness
//! for `al-core` (`crash_report`, `telemetry`, `plugin_abi`, `plugins`, and `hash`).

use al_core::plugin_abi::{PluginManifest, MAX_PLUGIN_MANIFEST_BYTES};
use al_core::{
    sanitize_crash_text, sanitize_label, sanitize_path_or_label, sha256, sha256_hex,
    CompiledShaderHashEntry, CrashDiagnosticBundle, ErrorKind, FaultContext, FlightRecorder,
    HardwareProbeSummary, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind,
    SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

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

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn next_f64_edge(&mut self) -> f64 {
        match self.next_usize(12) {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => -42.5,
            6 => f64::MIN_POSITIVE,
            7 => 1e-320,
            8 => f64::MAX,
            9 => f64::MIN,
            10 => 1e-5,
            _ => 0.25 + ((self.next_u64() % 100_000) as f64) * 0.001,
        }
    }

    fn adversarial_text(&mut self, max_len: usize) -> String {
        const FRAGS: &[&str] = &[
            r"C:\Users\alice\private\mod.dll",
            r"D:\Secret\Docs\a.bin",
            r"\\server\share\x.dll",
            r"error:C:\Users\bob\bad.dll",
            r"path:/HOME/carol/app.so",
            r"file:///C:/Users/dave/cache.alsc",
            r"AppData\Local\Temp\s.spv",
            r#""C:\Users\eve\My Folder\item.dll""#,
            "\"   \"",
            "''",
            "\\",
            "\\\\",
            "\0",
            "\n",
            "\r",
            "\t",
            "\x08",
            "\x0c",
            "\x1b",
            "\"",
            "'",
            "=",
            ":",
            "/",
            "..",
            "unit",
            "\u{2603}",
            "\u{1F600}",
        ];
        let parts = 1 + self.next_usize(8);
        let mut out = String::new();
        for i in 0..parts {
            if out.len() >= max_len {
                break;
            }
            if i > 0 && self.next_usize(3) == 0 {
                out.push(' ');
            }
            out.push_str(FRAGS[self.next_usize(FRAGS.len())]);
        }
        let mut cut = out.len().min(max_len);
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }
}

fn make_recorder(run_id: &str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        run_id,
        "AnotherLayer",
        "entry727-test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

#[test]
fn entry727_core_targeted_edge_fixes() {
    // 1. Whitespace-only quoted labels normalize to "unnamed".
    assert_eq!(sanitize_path_or_label("\"   \""), "unnamed");
    assert_eq!(sanitize_path_or_label("  '\t\n'  "), "unnamed");

    // 2. Colon-prefixed Windows and POSIX host paths are redacted without breaking drive letters.
    let scrubbed = sanitize_crash_text(
        r"error:D:\Private\Vault\mod.dll file:/opt/private/lib.so uri=file:///home/bob/a.spv",
    );
    assert!(!scrubbed.contains("Private"), "scrubbed={scrubbed}");
    assert!(!scrubbed.contains("Vault"), "scrubbed={scrubbed}");
    assert!(!scrubbed.contains("private"), "scrubbed={scrubbed}");
    assert!(!scrubbed.contains("bob"), "scrubbed={scrubbed}");
    assert!(
        scrubbed.contains("error:<redacted>/mod.dll"),
        "scrubbed={scrubbed}"
    );
    assert!(
        scrubbed.contains("file:<redacted>/lib.so"),
        "scrubbed={scrubbed}"
    );
    assert!(scrubbed.contains("<redacted>/a.spv"), "scrubbed={scrubbed}");

    // 3. Negative zero pressure is normalized to +0.0 on CrashDiagnosticBundle.
    let rec = make_recorder("neg-zero-pressure");
    rec.record_vram_budget_sample(8 * 1024 * 1024 * 1024, 0, -0.0, -0.0);
    rec.record_va_fault(0x1000, r"fault at C:\USERS\Alice\AppData\Local\bad.bin");
    let snap = rec.snapshot(8);
    let fault = FaultContext::new(0x1, "FAULT", 0x10, 0x20, 0x30, "mod.dll", 1, "detail");
    let bundle = CrashDiagnosticBundle::builder(&snap, fault).build();
    assert!(!bundle.pressure_0_1.is_sign_negative());
    assert_eq!(bundle.pressure_0_1, 0.0);

    // 4. Case-insensitive path sanitization in FlightRecorder::record_va_fault and JSONL export.
    let jsonl = rec.to_jsonl();
    assert!(!jsonl.contains("Alice"), "jsonl leaked user: {jsonl}");
    assert!(!jsonl.contains("AppData"), "jsonl leaked AppData: {jsonl}");
    assert!(jsonl.contains("bad.bin"), "jsonl dropped basename: {jsonl}");

    // 5. plugin.json rejects trailing backslash and escaped control bytes cleanly without panicking.
    for bad in [
        "{\"id\":\"a\",\"name\":\"a\\",
        "{\"id\":\"a\",\"name\":\"a\\\x01b\"}",
        "{\"id\":\"a\",\"name\":\"a\nb\"}",
        "{\"id\":\"a\",\"id\":\"b\"}",
    ] {
        assert!(
            PluginManifest::parse_str(bad).is_err(),
            "must reject: {bad:?}"
        );
    }

    // 6. PluginManifest::from_file enforces MAX_PLUGIN_MANIFEST_BYTES cap.
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "al_entry727_oversized_manifest_{}_{seq}.json",
        std::process::id()
    ));
    let oversized = vec![b' '; (MAX_PLUGIN_MANIFEST_BYTES as usize) + 16];
    fs::write(&path, oversized).expect("write oversized manifest");
    let err = PluginManifest::from_file(&path).expect_err("oversized manifest must fail");
    let _ = fs::remove_file(&path);
    assert_eq!(err.kind(), ErrorKind::PolicyViolation);

    // 7. Extreme HLE call symbol length works with checked_add path and stays lossless.
    let long_sym = "Z".repeat(512);
    rec.record_hle_call(
        r"/HOME/carol/libdemo.dll",
        &long_sym,
        HleCallDisposition::Handled,
    );
    let snap2 = rec.snapshot(8);
    assert_eq!(snap2.rows_lost, 0);
    assert_eq!(snap2.hle.import_calls_handled, 1);
    let expected_key = format!("libdemo.dll!{long_sym}");
    assert_eq!(snap2.hle.per_symbol_calls[&expected_key].handled, 1);
}

#[test]
fn entry727_core_deterministic_1000_fuzz_cases() {
    let mut rng = SplitMix64::new(0x0727_C04E_F022_0001);

    for i in 0..1_000usize {
        let run_id = rng.adversarial_text(64);
        let msg = rng.adversarial_text(96);
        let key = rng.adversarial_text(32);
        let val_s = rng.adversarial_text(64);
        let f_sample = rng.next_f64_edge();
        let pressure = rng.next_f64_edge();
        let clamp_ratio = rng.next_f64_edge();

        // Fuzz sanitizer helpers.
        let lbl = sanitize_label(&msg);
        assert!(!lbl.is_empty());
        let pol = sanitize_path_or_label(&msg);
        assert!(!pol.is_empty());
        let scrubbed = sanitize_crash_text(&msg);
        assert!(scrubbed.len() <= msg.len().saturating_mul(4).saturating_add(64));

        // Fuzz SHA-256 across varying lengths.
        let hash_len = rng.next_usize(140);
        let mut raw_bytes = vec![0u8; hash_len];
        rng.fill_bytes(&mut raw_bytes);
        let d1 = sha256(&raw_bytes);
        let d2 = sha256(&raw_bytes);
        assert_eq!(d1, d2);
        let hex = sha256_hex(&raw_bytes);
        assert_eq!(hex.len(), 64);

        // Fuzz PluginManifest parser.
        let _ = PluginManifest::parse_str(&msg);
        if i % 4 == 0 {
            let crafted = format!(
                r#"{{"id":"p{i}","name":"{}","version":"1.0","abi_version":1,"entry_library":"p.dll","capabilities":["telemetry"]}}"#,
                val_s.replace('\\', "\\\\").replace('"', "\\\"")
            );
            let _ = PluginManifest::parse_str(&crafted);
        }

        // Fuzz FlightRecorder + CrashDiagnosticBundle exports.
        let rec = make_recorder(&run_id);
        let budget = rng.next_u64();
        let usage = rng.next_u64();
        rec.record_vram_budget_sample(budget, usage, pressure, clamp_ratio);
        rec.record_memory_alloc(TelemetryMemoryClass::DeviceLocal, rng.next_u64());
        rec.record_memory_free(TelemetryMemoryClass::DeviceLocal, rng.next_u64());
        rec.record_frame_sample(f_sample, rng.next_u64(), rng.next_u64(), 1, 0);
        rec.record_va_fault(rng.next_u64(), &msg);
        rec.record_hle_call(
            &key,
            &val_s,
            match i % 3 {
                0 => HleCallDisposition::Handled,
                1 => HleCallDisposition::Stubbed,
                _ => HleCallDisposition::Unhandled,
            },
        );

        let mut fields = BTreeMap::new();
        fields.insert(key.clone(), TelemetryValue::Str(val_s.clone()));
        fields.insert("num".to_owned(), TelemetryValue::F64(f_sample));
        rec.emit_event(
            SubsystemDomain::Rhi,
            &key,
            (i % 2 == 0).then(|| rng.next_u64()),
            &msg,
            fields,
        );

        let snap = rec.snapshot(8);
        assert_eq!(snap.rows_lost, 0);
        let jsonl = rec.to_jsonl();
        assert_eq!(jsonl.lines().count(), snap.event_count as usize);
        assert!(!jsonl.contains("NaN"));
        assert!(!jsonl.contains("Infinity"));

        let summary = snap.to_summary_json();
        assert!(!summary.contains("NaN"));
        assert!(!summary.contains("Infinity"));

        let knowledge = snap.to_orvia_knowledge_record_json();
        assert!(!knowledge.contains("NaN"));
        assert!(!knowledge.contains("Infinity"));

        if i % 5 == 0 {
            let fault = FaultContext::new(
                i as u32,
                &key,
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                &msg,
                i as u64,
                &val_s,
            );
            let bundle = CrashDiagnosticBundle::builder(&snap, fault)
                .with_build_label(&run_id)
                .with_hardware_probe(HardwareProbeSummary {
                    backend: "vulkan".to_owned(),
                    device_name: val_s.clone(),
                    ..HardwareProbeSummary::default()
                })
                .with_shader_hashes(vec![CompiledShaderHashEntry {
                    shader_name: msg,
                    stage: "Compute".to_owned(),
                    key_sha256: hex.clone(),
                    spirv_sha256: hex,
                    cache_hit: i % 2 == 0,
                    elapsed_us: rng.next_u64(),
                }])
                .with_max_events(4)
                .build();
            assert!(!bundle.pressure_0_1.is_sign_negative());
            assert!((0.0..=1.0).contains(&bundle.pressure_0_1));
            let bundle_json = bundle.to_json();
            assert!(!bundle_json.contains("NaN"));
            assert!(!bundle_json.contains("Infinity"));
            assert!(bundle_json.len() < 128 * 1024);
        }
    }
}
