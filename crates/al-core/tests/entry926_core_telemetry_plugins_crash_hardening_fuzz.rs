//! Entry #926: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-core` telemetry, crash-report redaction/caps, and plugin ABI descriptor validation.

use al_core::plugins::{
    validate_descriptor, PluginCapability, PluginDescriptor, PluginPolicy, PluginRegistry,
    AL_PLUGIN_ABI_V1, AL_PLUGIN_LICENSE_MAX, AL_PLUGIN_MAGIC, AL_PLUGIN_NAME_MAX,
    AL_PLUGIN_VERSION_MAX,
};
use al_core::{
    sanitize_crash_text, sanitize_path_or_label, CompiledShaderHashEntry, CrashDiagnosticBundle,
    FaultContext, FlightRecorder, HardwareProbeSummary, HleCallDisposition, HostCpuFeatures,
    ProvenanceMetadata, RunKind, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
    MAX_CRASH_BUNDLE_EVENTS, MAX_CRASH_BUNDLE_SHADERS, MAX_CRASH_LABEL_BYTES, MAX_CRASH_TEXT_BYTES,
};
use std::collections::BTreeMap;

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
fn telemetry_and_crash_bundle_extreme_values_and_redaction_caps() {
    run_on_1mib_stack("entry926-core-telemetry-crash", || {
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "entry926\x00\n\"run",
            "AnotherLayer",
            "entry926",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));

        // Extreme non-finite floats and overflowing counters must never produce invalid JSON or panic.
        rec.record_vram_budget_sample(u64::MAX, u64::MAX, f64::NAN, f64::INFINITY);
        rec.record_vram_budget_sample(1024, 2048, f64::NEG_INFINITY, -5.0);
        rec.record_frame_sample(f64::NAN, 1, 1, 1, 0);
        rec.record_frame_sample(f64::INFINITY, 1, 1, 1, 0);
        rec.record_frame_sample(-16.6, 1, 1, 1, 0);
        rec.record_frame_sample(0.0, 1, 1, 1, 0);
        rec.record_frame_sample(16.6667, 100, 200, 1, 0);
        rec.record_memory_alloc(TelemetryMemoryClass::DeviceLocal, u64::MAX);
        rec.record_memory_alloc(TelemetryMemoryClass::DeviceLocal, u64::MAX);
        rec.record_memory_free(TelemetryMemoryClass::DeviceLocal, u64::MAX);
        rec.record_hle_call("kernel32.dll", "VirtualAlloc", HleCallDisposition::Handled);

        // Emit more events than MAX_CRASH_BUNDLE_EVENTS to verify hard cap.
        for i in 0..(MAX_CRASH_BUNDLE_EVENTS + 32) {
            let mut fields = BTreeMap::new();
            fields.insert("nan".to_owned(), TelemetryValue::F64(f64::NAN));
            fields.insert(
                "host".to_owned(),
                TelemetryValue::Str(r"C:\Users\alice\secret\app.exe".to_owned()),
            );
            rec.emit_event(
                SubsystemDomain::Hle,
                "test.ev",
                Some(i as u64),
                r"failed loading C:\Users\alice\secret\mod.dll",
                fields,
            );
        }

        assert_eq!(rec.rows_lost(), 0);
        let snap = rec.snapshot(MAX_CRASH_BUNDLE_EVENTS + 64);
        let summary = snap.to_summary_json();
        let knowledge = snap.to_orvia_knowledge_record_json();
        assert!(summary.starts_with('{') && summary.ends_with("}\n"));
        assert!(knowledge.starts_with('{') && knowledge.ends_with("}\n"));
        assert!(!summary.contains("NaN") && !summary.contains("inf"));
        assert!(!knowledge.contains("NaN") && !knowledge.contains("inf"));

        let shaders: Vec<CompiledShaderHashEntry> = (0..(MAX_CRASH_BUNDLE_SHADERS + 20))
            .map(|i| CompiledShaderHashEntry {
                shader_name: format!(r"C:\Users\alice\shaders\s{i}.hlsl"),
                stage: "ps".to_owned(),
                key_sha256: "00".repeat(32),
                spirv_sha256: "11".repeat(32),
                cache_hit: true,
                elapsed_us: i as u64,
            })
            .collect();

        let bundle = CrashDiagnosticBundle::builder(
            &snap,
            FaultContext::new(
                0xC000_0005,
                "ACCESS_VIOLATION",
                0x10,
                0x20,
                0x30,
                r"C:\Users\alice\app\demo.exe",
                1,
                r"fault at C:\Users\alice\secret\file.bin",
            ),
        )
        .with_hardware_probe(HardwareProbeSummary::default())
        .with_shader_hashes(shaders)
        .with_max_events(usize::MAX)
        .build();

        assert_eq!(bundle.recent_events.len(), MAX_CRASH_BUNDLE_EVENTS);
        assert_eq!(bundle.last_compiled_shaders.len(), MAX_CRASH_BUNDLE_SHADERS);
        let json = bundle.to_json();
        assert!(!json.contains("alice"));
        assert!(!json.contains("NaN"));
    });
}

#[test]
fn plugin_descriptor_validation_and_disabled_policy_bounds() {
    run_on_1mib_stack("entry926-core-plugins", || {
        // Default disabled registry must reject registration.
        let mut disabled = PluginRegistry::disabled();
        let valid = PluginDescriptor::new_v1(
            "sample",
            "1.0.0",
            "MIT",
            PluginCapability::DIAGNOSTICS,
            None,
            None,
        )
        .unwrap();
        assert!(disabled.register_descriptor(&valid).is_err());

        // Corrupted magic / ABI / struct_size / capability bits / missing NUL / control chars.
        let mut bad_magic = valid;
        bad_magic.magic ^= 1;
        assert!(validate_descriptor(&bad_magic).is_err());

        let mut bad_abi = valid;
        bad_abi.abi_version = AL_PLUGIN_ABI_V1 + 1;
        assert!(validate_descriptor(&bad_abi).is_err());

        let mut bad_size = valid;
        bad_size.struct_size = 0;
        assert!(validate_descriptor(&bad_size).is_err());

        let mut bad_caps = valid;
        bad_caps.capabilities = u32::MAX;
        assert!(validate_descriptor(&bad_caps).is_err());

        let mut non_nul_name = valid;
        non_nul_name.name = [b'x'; AL_PLUGIN_NAME_MAX];
        let bounded = validate_descriptor(&non_nul_name).expect("fixed-width buffer bounded");
        assert_eq!(bounded.name().len(), AL_PLUGIN_NAME_MAX);

        let mut empty_name = valid;
        empty_name.name = [0u8; AL_PLUGIN_NAME_MAX];
        assert!(validate_descriptor(&empty_name).is_err());

        let mut bad_utf8_ver = valid;
        bad_utf8_ver.version = [0u8; AL_PLUGIN_VERSION_MAX];
        bad_utf8_ver.version[0] = 0xFF;
        assert!(validate_descriptor(&bad_utf8_ver).is_err());

        let mut ctrl_license = valid;
        ctrl_license.license = [0u8; AL_PLUGIN_LICENSE_MAX];
        ctrl_license.license[0] = 0x07;
        assert!(validate_descriptor(&ctrl_license).is_err());

        // Valid descriptor registers cleanly under opt-in policy.
        let mut reg = PluginRegistry::new(PluginPolicy::opt_in_default());
        assert!(reg.register_descriptor(&valid).is_ok());
        assert_eq!(reg.len(), 1);
    });
}

#[test]
fn fuzz_1000_cases_core_crash_sanitizers_and_plugin_descriptors_on_1mib_stack() {
    run_on_1mib_stack("entry926-core-fuzz-1000", || {
        let mut rng = XorShift64(0xE926_0926_C0DE_0003);
        const CHARS: &[u8] = b"abcXYZ0123:/\\.\"'= \t\n\x07~_-";

        for _ in 0..1_000u64 {
            let len = rng.next_usize(300);
            let mut s = String::with_capacity(len);
            for _ in 0..len {
                s.push(CHARS[rng.next_usize(CHARS.len())] as char);
            }
            let clean_text = sanitize_crash_text(&s);
            assert!(clean_text.len() <= MAX_CRASH_TEXT_BYTES);
            let clean_label = sanitize_path_or_label(&s);
            assert!(clean_label.len() <= MAX_CRASH_LABEL_BYTES);

            // Fuzz raw PluginDescriptor fields.
            let mut name = [0u8; AL_PLUGIN_NAME_MAX];
            let mut version = [0u8; AL_PLUGIN_VERSION_MAX];
            let mut license = [0u8; AL_PLUGIN_LICENSE_MAX];
            for b in name.iter_mut().take(rng.next_usize(AL_PLUGIN_NAME_MAX)) {
                *b = rng.next_u32() as u8;
            }
            for b in version
                .iter_mut()
                .take(rng.next_usize(AL_PLUGIN_VERSION_MAX))
            {
                *b = rng.next_u32() as u8;
            }
            for b in license
                .iter_mut()
                .take(rng.next_usize(AL_PLUGIN_LICENSE_MAX))
            {
                *b = rng.next_u32() as u8;
            }
            let desc = PluginDescriptor {
                magic: if rng.next_usize(2) == 0 {
                    AL_PLUGIN_MAGIC
                } else {
                    rng.next_u32()
                },
                abi_version: if rng.next_usize(2) == 0 {
                    AL_PLUGIN_ABI_V1
                } else {
                    rng.next_u32()
                },
                struct_size: if rng.next_usize(2) == 0 {
                    std::mem::size_of::<PluginDescriptor>() as u32
                } else {
                    rng.next_u32()
                },
                capabilities: rng.next_u32(),
                name,
                version,
                license,
                init: None,
                shutdown: None,
            };
            let _ = validate_descriptor(&desc);
        }
    });
}
