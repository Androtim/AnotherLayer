//! Entry #883: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-core`
//! Serialization, Plugin Manifests/Descriptors, Telemetry, Crash Reports & Hashing.

use al_core::crash_report::{
    sanitize_crash_text, sanitize_path_or_label, CompiledShaderHashEntry, CrashDiagnosticBundle,
    FaultContext, HardwareProbeSummary,
};
use al_core::hash::{sha256, sha256_hex};
use al_core::plugin_abi::{
    verify_bytes_sha256, PluginManifest, MAX_PLUGIN_INFO_STRING_BYTES, MAX_PLUGIN_MANIFEST_BYTES,
};
use al_core::plugins::{
    discover_candidates, validate_descriptor, PluginCapability, PluginDescriptor, PluginPolicy,
    AL_PLUGIN_ABI_V1, AL_PLUGIN_MAGIC,
};
use al_core::telemetry::{
    sanitize_label, FlightRecorder, HleCallDisposition, ProvenanceMetadata, RunKind,
    SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use al_core::{ErrorKind, HostCpuFeatures};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

const FUZZ_CASES: usize = 1_000;
const TIGHT_STACK_BYTES: usize = 1024 * 1024; // 1 MiB

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0xD1B5_4A32_D192_ED03
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = (self.next_u64() & 0xFF) as u8;
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(f)
        .expect("spawn 1 MiB stack worker");
    handle.join().expect("1 MiB stack worker must not panic");
}

#[test]
fn entry883_plugins_backslash_traversal_and_manifest_bounds() {
    // 1. Backslash parent traversal must be rejected on both Windows and Linux.
    let policy = PluginPolicy::opt_in_default();
    for bad_dir in [
        "..\\plugins",
        "plugins\\..\\outside",
        "../plugins",
        "plugins/../outside",
    ] {
        let err = discover_candidates(Path::new(bad_dir), &policy)
            .expect_err("must reject parent traversal in plugins_dir");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);
    }

    // 2. PluginManifest::parse_str must enforce MAX_PLUGIN_MANIFEST_BYTES.
    let mut oversized = String::from(r#"{"id":"x","name":""#);
    oversized.extend(std::iter::repeat_n(
        'A',
        (MAX_PLUGIN_MANIFEST_BYTES as usize) + 32,
    ));
    oversized.push_str(
        r#"","version":"1.0","abi_version":1,"entry_library":"x.so","capabilities":["overlay"]}"#,
    );
    let err = PluginManifest::parse_str(&oversized)
        .expect_err("must reject manifest exceeding MAX_PLUGIN_MANIFEST_BYTES");
    assert_eq!(err.kind(), ErrorKind::PolicyViolation);

    // 3. PluginManifest::parse_str must enforce MAX_PLUGIN_INFO_STRING_BYTES on string fields.
    let long_name = "N".repeat(MAX_PLUGIN_INFO_STRING_BYTES + 1);
    let json = format!(
        r#"{{"id":"x","name":"{long_name}","version":"1.0","abi_version":1,"entry_library":"x.so","capabilities":["overlay"]}}"#
    );
    let err = PluginManifest::parse_str(&json)
        .expect_err("must reject field exceeding MAX_PLUGIN_INFO_STRING_BYTES");
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
fn entry883_telemetry_and_crash_report_json_and_path_sanitization() {
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry883-test",
        "AnotherLayer",
        "local",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let mut fields = BTreeMap::new();
    fields.insert(
        "note".to_owned(),
        TelemetryValue::Str("ctrl\u{007f}sep\u{2028}para\u{2029}".to_owned()),
    );
    rec.emit_event(
        SubsystemDomain::Hle,
        "test.ctrl",
        Some(10),
        "Loaded /opt/secret/vault/mod.so and ~/private/key.bin and \\secret\\dir\\a.dll",
        fields,
    );

    let jsonl = rec.to_jsonl();
    assert!(!jsonl.contains("/opt/secret/vault"));
    assert!(!jsonl.contains("~/private"));
    assert!(!jsonl.contains("\\secret\\dir"));
    assert!(jsonl.contains("\\u007f"));
    assert!(jsonl.contains("\\u2028"));
    assert!(jsonl.contains("\\u2029"));

    let snap = rec.snapshot(8);
    let summary = snap.to_summary_json();
    assert!(!summary.contains("/opt/secret/vault"));
    assert!(summary.contains("\\u007f"));
    assert!(summary.contains("\\u2028"));
    assert!(summary.contains("\\u2029"));

    // Crash report home-relative path redaction (`~/` and `~\`).
    let clean_tilde_posix = sanitize_crash_text("opened ~/secret_dir/wallet.dat failed");
    assert!(!clean_tilde_posix.contains("secret_dir"));
    assert!(clean_tilde_posix.contains("<redacted>/wallet.dat"));

    let clean_tilde_win = sanitize_path_or_label(r"~\private\config.ini");
    assert!(!clean_tilde_win.contains("private"));
    assert_eq!(clean_tilde_win, "<redacted>/config.ini");
}

#[test]
fn fuzz_1000_plugin_manifest_descriptor_and_sha256_1mib_stack() {
    run_on_1mib_stack("entry883_core_plugin_fuzz_1mib", || {
        let start = Instant::now();
        let mut rng = XorShift64::new(0x8830_0003_1234_5678u64);
        let mut buf = Vec::with_capacity(512);

        for case in 0..FUZZ_CASES {
            let len = rng.next_usize(384);
            buf.resize(len, 0);
            rng.fill_bytes(&mut buf);

            let text = String::from_utf8_lossy(&buf);
            let _ = PluginManifest::parse_str(&text);

            // Also fuzz JSON-shaped manifests with crafted fields.
            if case % 4 == 0 {
                let crafted = format!(
                    r#"{{"id":"{}","name":"{}","version":"1.0","abi_version":{},"entry_library":"{}","capabilities":["overlay"]}}"#,
                    text.chars()
                        .take(16)
                        .filter(|c| c.is_ascii_alphanumeric())
                        .collect::<String>(),
                    text.chars()
                        .take(32)
                        .filter(|c| *c != '"' && *c != '\\' && !c.is_control())
                        .collect::<String>(),
                    rng.next_u64() % 4,
                    text.chars()
                        .take(20)
                        .filter(|c| *c != '"' && *c != '\\' && !c.is_control())
                        .collect::<String>(),
                );
                let _ = PluginManifest::parse_str(&crafted);
            }

            // Fuzz raw PluginDescriptor validation.
            let mut name_arr = [0u8; 64];
            let mut ver_arr = [0u8; 32];
            let mut lic_arr = [0u8; 32];
            rng.fill_bytes(&mut name_arr);
            rng.fill_bytes(&mut ver_arr);
            rng.fill_bytes(&mut lic_arr);
            let raw_desc = PluginDescriptor {
                magic: if case % 2 == 0 {
                    AL_PLUGIN_MAGIC
                } else {
                    rng.next_u64() as u32
                },
                abi_version: if case % 3 == 0 {
                    AL_PLUGIN_ABI_V1
                } else {
                    rng.next_u64() as u32
                },
                struct_size: std::mem::size_of::<PluginDescriptor>() as u32,
                capabilities: rng.next_u64() as u32,
                name: name_arr,
                version: ver_arr,
                license: lic_arr,
                init: None,
                shutdown: None,
            };
            let _ = validate_descriptor(&raw_desc);
            let _ = PluginDescriptor::new_v1(
                &text,
                "1.0.0",
                "MIT",
                PluginCapability::from_bits_truncate(rng.next_u64() as u32),
                None,
                None,
            );

            // Fuzz SHA-256 and verification.
            let digest = sha256(&buf);
            let hex = sha256_hex(&buf);
            assert_eq!(digest.len(), 32);
            assert_eq!(hex.len(), 64);
            assert!(verify_bytes_sha256(&buf, &hex).is_ok());
            let _ = verify_bytes_sha256(&buf, &text);
        }

        assert!(
            start.elapsed().as_secs_f64() < 4.0,
            "Core plugin/hash 1,000-case fuzzer exceeded 4s budget: {:?}",
            start.elapsed()
        );
    });
}

#[test]
fn fuzz_1000_telemetry_flight_recorder_and_crash_bundle_1mib_stack() {
    run_on_1mib_stack("entry883_core_telemetry_fuzz_1mib", || {
        let start = Instant::now();
        let mut rng = XorShift64::new(0x8830_0004_9876_5432u64);
        let mut buf = Vec::with_capacity(256);

        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "fuzz-run",
            "AnotherLayer",
            "entry883",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));

        for case in 0..FUZZ_CASES {
            let len = rng.next_usize(192);
            buf.resize(len, 0);
            rng.fill_bytes(&mut buf);
            let text = String::from_utf8_lossy(&buf);

            let clean_crash = sanitize_crash_text(&text);
            assert!(clean_crash.len() <= al_core::MAX_CRASH_TEXT_BYTES);
            let clean_path = sanitize_path_or_label(&text);
            assert!(clean_path.len() <= al_core::MAX_CRASH_LABEL_BYTES);
            let _ = sanitize_label(&text);

            let mut fields = BTreeMap::new();
            fields.insert(
                "k".to_owned(),
                TelemetryValue::Str(text.clone().into_owned()),
            );
            fields.insert(
                "f".to_owned(),
                TelemetryValue::F64(f64::from_bits(rng.next_u64())),
            );
            rec.emit_event(
                SubsystemDomain::Hle,
                text.chars().take(24).collect::<String>(),
                Some(rng.next_u64()),
                text.as_ref(),
                fields,
            );
            rec.record_memory_alloc(TelemetryMemoryClass::Upload, rng.next_u64() % 4096);
            rec.record_vram_budget_sample(
                rng.next_u64(),
                rng.next_u64(),
                f64::from_bits(rng.next_u64()),
                f64::from_bits(rng.next_u64()),
            );
            rec.record_hle_call(
                &text.chars().take(16).collect::<String>(),
                "Sym",
                HleCallDisposition::Handled,
            );

            if case % 25 == 0 {
                let snap = rec.snapshot(8);
                let _ = snap.to_summary_json();
                let _ = snap.to_orvia_knowledge_record_json();
                let fault = FaultContext::new(
                    rng.next_u64() as u32,
                    text.as_ref(),
                    rng.next_u64(),
                    rng.next_u64(),
                    rng.next_u64(),
                    text.as_ref(),
                    rng.next_u64(),
                    text.as_ref(),
                );
                let bundle = CrashDiagnosticBundle::builder(&snap, fault)
                    .with_hardware_probe(HardwareProbeSummary {
                        backend: text.clone().into_owned(),
                        ..HardwareProbeSummary::default()
                    })
                    .with_shader_hashes(vec![CompiledShaderHashEntry {
                        shader_name: text.clone().into_owned(),
                        stage: "Compute".to_owned(),
                        key_sha256: "00".to_owned(),
                        spirv_sha256: "11".to_owned(),
                        cache_hit: false,
                        elapsed_us: 1,
                    }])
                    .with_max_events(4)
                    .build();
                let json = bundle.to_json();
                assert!(json.starts_with('{'));
            }
        }

        assert!(
            start.elapsed().as_secs_f64() < 4.0,
            "Core telemetry/crash 1,000-case fuzzer exceeded 4s budget: {:?}",
            start.elapsed()
        );
    });
}
