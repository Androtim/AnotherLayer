//! Deterministic CPU-only mutation, path-traversal, and boundary hardening suite for `al-core`.
//!
//! Exercises `al_core::plugins` (sandbox canonicalization, traversal, NT/device prefixes,
//! null bytes, oversized paths, symlinks/junctions, C-ABI `PluginDescriptor` validation),
//! `al_core::telemetry` (`FlightRecorder` high-volume lossless capture, tail slicing, JSON/JSONL
//! escaping, adaptive VRAM signal clamping under NaN/Inf/0/u64::MAX), `al_core::crash_report`
//! path scrubbing, and `al_core::hash` SHA-256 boundary properties using a zero-dependency
//! `splitmix64` PRNG.

use al_core::plugins::{
    discover_candidates, scan_directory, validate_candidate, validate_descriptor, PluginCapability,
    PluginDescriptor, PluginPolicy, PluginRegistry, RejectionReason, AL_PLUGIN_LICENSE_MAX,
    AL_PLUGIN_NAME_MAX, AL_PLUGIN_VERSION_MAX, NATIVE_PLUGIN_EXTENSION,
};
use al_core::{
    sanitize_crash_text, sanitize_label, sanitize_path_or_label, sha256, sha256_hex, AlError,
    CompiledShaderHashEntry, CrashDiagnosticBundle, ErrorKind, FaultContext, FlightRecorder,
    HardwareProbeSummary, HostCpuFeatures, ProvenanceMetadata, RunKind, SubsystemDomain,
    TelemetryMemoryClass, TelemetryValue,
};
use std::collections::BTreeMap;
use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Deterministic 64-bit `splitmix64` PRNG for reproducible fuzzing.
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

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }

    fn random_adversarial_string(&mut self, max_len: usize) -> String {
        const FRAGMENTS: &[&str] = &[
            "..",
            "/",
            "\\",
            "\\\\?\\",
            "\\\\.\\",
            "\\\\server\\share\\",
            "C:\\",
            "C:/",
            "D:",
            "/Users/alice/",
            "/home/bob/",
            "\\Users\\alice\\",
            "AppData\\Local\\",
            "\0",
            "\n",
            "\r",
            "\t",
            "\"",
            "'",
            "(",
            ")",
            "[",
            "]",
            "{",
            "}",
            "=",
            "plugin.dll",
            "plugin.so",
            "NUL",
            "CON",
            "../",
            "..\\",
            "%2e%2e",
            "alpha",
            " ",
        ];
        let count = 1 + self.next_usize(8);
        let mut out = String::new();
        for _ in 0..count {
            if out.len() >= max_len {
                break;
            }
            if self.next_usize(4) == 0 {
                let b = (self.next_u64() & 0x7F) as u8;
                out.push(b as char);
            } else {
                let frag = FRAGMENTS[self.next_usize(FRAGMENTS.len())];
                out.push_str(frag);
            }
        }
        let mut cut = out.len().min(max_len);
        while !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("al_core_fuzz_{tag}_{pid}_{seq}"));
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
        #[cfg(windows)]
        {
            if let Ok(entries) = fs::read_dir(&self.path) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if let Ok(meta) = fs::symlink_metadata(&p) {
                        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
                        use std::os::windows::fs::MetadataExt as _;
                        let is_reparse = meta.file_type().is_symlink()
                            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
                        if is_reparse && p.is_dir() {
                            let _ = fs::remove_dir(&p);
                        }
                    }
                }
            }
        }
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn test_provenance(run_id: &str) -> ProvenanceMetadata {
    ProvenanceMetadata::new(
        run_id,
        "AnotherLayer",
        "entry136-fuzz",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::SyntheticUnitHarness,
    )
}

#[test]
fn plugin_path_traversal_nt_prefixes_nulls_and_huge_paths_never_escape_or_panic() {
    let sandbox = TempDir::new("sandbox");
    let plugins_dir = sandbox.path().join("plugins");
    let outside_dir = sandbox.path().join("outside");
    fs::create_dir_all(&plugins_dir).expect("create plugins dir");
    fs::create_dir_all(&outside_dir).expect("create outside dir");

    let valid_plugin = plugins_dir.join(format!("good.{NATIVE_PLUGIN_EXTENSION}"));
    let outside_plugin = outside_dir.join(format!("evil.{NATIVE_PLUGIN_EXTENSION}"));
    fs::write(&valid_plugin, b"VALID_STUB_BYTES").expect("write valid stub");
    fs::write(&outside_plugin, b"OUTSIDE_STUB_BYTES").expect("write outside stub");

    let policy = PluginPolicy::opt_in_default();

    // Direct valid child succeeds.
    let ok = validate_candidate(
        &plugins_dir,
        Path::new(&format!("good.{NATIVE_PLUGIN_EXTENSION}")),
        &policy,
    )
    .expect("direct valid child must succeed");
    assert_eq!(ok.file_name, format!("good.{NATIVE_PLUGIN_EXTENSION}"));

    // Classic and Windows-specific traversal / prefix / device / null / huge paths.
    let huge_rel = format!("{}.{NATIVE_PLUGIN_EXTENSION}", "a".repeat(8192));
    let huge_nested = format!("{}evil.{NATIVE_PLUGIN_EXTENSION}", "sub/".repeat(256));
    let verbatim_traversal = format!(
        r"\\?\{}\..\outside\evil.{NATIVE_PLUGIN_EXTENSION}",
        plugins_dir.display()
    );
    let verbatim_outside = format!(r"\\?\{}", outside_plugin.display());

    let mut hostile_candidates: Vec<String> = vec![
        format!("../outside/evil.{NATIVE_PLUGIN_EXTENSION}"),
        format!("..\\outside\\evil.{NATIVE_PLUGIN_EXTENSION}"),
        format!("sub/../good.{NATIVE_PLUGIN_EXTENSION}"),
        format!("./../outside/evil.{NATIVE_PLUGIN_EXTENSION}"),
        format!("sub/../../outside/evil.{NATIVE_PLUGIN_EXTENSION}"),
        verbatim_traversal,
        verbatim_outside,
        r"\\.\NUL".to_owned(),
        format!(r"\\.\{}", outside_plugin.display()),
        r"\\.\pipe\anotherlayer_fuzz_pipe".to_owned(),
        r"\\?\Volume{00000000-0000-0000-0000-000000000000}\evil.dll".to_owned(),
        r"\\server\share\evil.dll".to_owned(),
        "//server/share/evil.so".to_owned(),
        format!("C:good.{NATIVE_PLUGIN_EXTENSION}"),
        format!("Z:\\nonexistent\\evil.{NATIVE_PLUGIN_EXTENSION}"),
        format!("\\evil.{NATIVE_PLUGIN_EXTENSION}"),
        format!("/etc/evil.{NATIVE_PLUGIN_EXTENSION}"),
        format!("bad\0name.{NATIVE_PLUGIN_EXTENSION}"),
        "\0".to_owned(),
        format!("good.{NATIVE_PLUGIN_EXTENSION}\0.txt"),
        String::new(),
        ".".to_owned(),
        "..".to_owned(),
        huge_rel,
        huge_nested,
        outside_plugin.to_string_lossy().into_owned(),
    ];

    let mut rng = SplitMix64::new(0x1360_CAFE_0001);
    for _ in 0..300 {
        hostile_candidates.push(rng.random_adversarial_string(512));
    }

    let mut registry = PluginRegistry::new(policy.clone());
    for raw in &hostile_candidates {
        let cand_path = Path::new(raw);
        let res = validate_candidate(&plugins_dir, cand_path, &policy);
        assert!(
            res.is_err(),
            "hostile candidate path {raw:?} must be rejected"
        );
        let load_res = registry.load_dynamic(&plugins_dir, cand_path);
        assert!(
            load_res.is_err(),
            "load_dynamic on hostile candidate {raw:?} must fail"
        );
    }

    // Hostile plugins_dir arguments must also never panic and never return outside candidates.
    let hostile_dirs: Vec<String> = vec![
        format!("{}\\..\\outside", plugins_dir.display()),
        format!("{}/../outside", plugins_dir.display()),
        format!(r"\\?\{}\..\outside", plugins_dir.display()),
        r"\\.\NUL".to_owned(),
        r"\\.\pipe\nonexistent_al_dir".to_owned(),
        "bad\0dir".to_owned(),
        "X".repeat(16_384),
        "C:relative_dir".to_owned(),
    ];
    for raw_dir in &hostile_dirs {
        let p = Path::new(raw_dir);
        let _ = discover_candidates(p, &policy);
        let _ = scan_directory(p, &policy);
    }

    // Verify verbatim traversal specifically returns PolicyViolation rather than slipping past.
    let trav_err = validate_candidate(
        &plugins_dir,
        Path::new(&format!(
            r"\\?\{}\..\outside\evil.{NATIVE_PLUGIN_EXTENSION}",
            plugins_dir.display()
        )),
        &policy,
    )
    .expect_err("verbatim '..' traversal must fail");
    assert_eq!(trav_err.kind(), ErrorKind::PolicyViolation);

    // Ensure symlink / junction rejections remain strict under scan_directory + validate_candidate.
    #[cfg(unix)]
    {
        let link_file = plugins_dir.join(format!("link.{NATIVE_PLUGIN_EXTENSION}"));
        std::os::unix::fs::symlink(&outside_plugin, &link_file).expect("create file symlink");
        let report = scan_directory(&plugins_dir, &policy).expect("scan succeeds");
        assert!(report
            .rejected
            .iter()
            .any(|r| r.reason == RejectionReason::Symlink));
        assert!(validate_candidate(&plugins_dir, &link_file, &policy).is_err());
    }
    #[cfg(windows)]
    {
        let junction = plugins_dir.join("junction_dir");
        let status = std::process::Command::new("cmd")
            .arg("/C")
            .arg("mklink")
            .arg("/J")
            .arg(&junction)
            .arg(&outside_dir)
            .status()
            .expect("invoke mklink /J");
        if status.success() {
            let report = scan_directory(&plugins_dir, &policy).expect("scan succeeds");
            assert!(report
                .rejected
                .iter()
                .any(|r| r.reason == RejectionReason::Symlink));
            let via_junction = junction.join(format!("evil.{NATIVE_PLUGIN_EXTENSION}"));
            assert!(validate_candidate(&plugins_dir, &via_junction, &policy).is_err());
        }
    }
}

#[test]
fn plugin_descriptor_mutation_fuzzing_never_panics() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1360_BEEF_0002);

    let base = PluginDescriptor::new_v1(
        "fuzz-plugin",
        "1.2.3",
        "MIT",
        PluginCapability::DIAGNOSTICS | PluginCapability::OVERLAY,
        None,
        None,
    )
    .expect("valid base descriptor");
    assert!(validate_descriptor(&base).is_ok());

    let mut reg = PluginRegistry::new(PluginPolicy::opt_in_default());
    assert!(reg.register_descriptor(&base).is_ok());
    // Duplicate registration must be rejected cleanly.
    assert!(reg.register_descriptor(&base).is_err());

    // Boundary construction checks for new_v1.
    let max_name = "n".repeat(AL_PLUGIN_NAME_MAX - 1);
    let over_name = "n".repeat(AL_PLUGIN_NAME_MAX);
    assert!(
        PluginDescriptor::new_v1(&max_name, "1", "MIT", PluginCapability::EMPTY, None, None)
            .is_ok()
    );
    assert!(
        PluginDescriptor::new_v1(&over_name, "1", "MIT", PluginCapability::EMPTY, None, None)
            .is_err()
    );
    assert!(
        PluginDescriptor::new_v1("   ", "1", "MIT", PluginCapability::EMPTY, None, None).is_err()
    );
    assert!(
        PluginDescriptor::new_v1("bad\nname", "1", "MIT", PluginCapability::EMPTY, None, None)
            .is_err()
    );
    assert!(
        PluginDescriptor::new_v1("bad\0name", "1", "MIT", PluginCapability::EMPTY, None, None)
            .is_err()
    );

    // 2,000 deterministic mutations across every field of PluginDescriptor.
    let struct_sizes = [
        0u32,
        1,
        size_of::<PluginDescriptor>() as u32 - 1,
        size_of::<PluginDescriptor>() as u32,
        size_of::<PluginDescriptor>() as u32 + 1,
        u32::MAX,
    ];
    for iter in 0..2_000 {
        let mut desc = base;
        match iter % 7 {
            0 => desc.magic = rng.next_u32(),
            1 => desc.abi_version = if iter % 14 == 1 { 0 } else { rng.next_u32() },
            2 => desc.struct_size = struct_sizes[rng.next_usize(struct_sizes.len())],
            3 => desc.capabilities = rng.next_u32(),
            4 => rng.fill_bytes(&mut desc.name),
            5 => rng.fill_bytes(&mut desc.version),
            _ => rng.fill_bytes(&mut desc.license),
        }
        // Randomly leave some strings valid with invalid UTF-8 after NUL, or no NUL at all.
        if iter % 11 == 0 {
            desc.name = [b'x'; AL_PLUGIN_NAME_MAX];
            desc.version = [b'1'; AL_PLUGIN_VERSION_MAX];
            desc.license = [b'M'; AL_PLUGIN_LICENSE_MAX];
        } else if iter % 13 == 0 {
            desc.name[0..4].copy_from_slice(b"ok\0\xFF");
            desc.name[4] = 0xFE;
        }
        let _ = validate_descriptor(&desc);
    }

    assert!(
        start.elapsed().as_secs_f64() < 2.0,
        "plugin descriptor fuzz test took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn flight_recorder_and_vram_telemetry_handle_nan_inf_zero_and_u64_max() {
    let rec = FlightRecorder::new(test_provenance(r"\\?\C:\Users\alice\run_136"));

    // Extreme VRAM budget samples: NaN, +/-Inf, 0, u64::MAX, usage > budget.
    let weird_samples = [
        (0u64, 0u64, f64::NAN, f64::NAN),
        (0u64, u64::MAX, f64::INFINITY, f64::NEG_INFINITY),
        (u64::MAX, 0u64, -10.0, 42.0),
        (u64::MAX, u64::MAX, 0.5, 0.75),
        (1u64, u64::MAX, f64::MIN_POSITIVE, -f64::NAN),
    ];
    for (budget, usage, pressure, clamp) in weird_samples {
        rec.record_vram_budget_sample(budget, usage, pressure, clamp);
        let snap = rec.snapshot(4);
        assert!(
            snap.memory.pressure_0_1.is_finite() && (0.0..=1.0).contains(&snap.memory.pressure_0_1),
            "pressure_0_1 must remain finite in [0, 1], got {}",
            snap.memory.pressure_0_1
        );
        assert!(
            snap.memory.reported_budget_clamp_ratio.is_finite()
                && (0.0..=1.0).contains(&snap.memory.reported_budget_clamp_ratio),
            "reported_budget_clamp_ratio must remain finite in [0, 1], got {}",
            snap.memory.reported_budget_clamp_ratio
        );
        assert_eq!(
            snap.memory.vram_headroom_bytes,
            budget.saturating_sub(usage)
        );

        let summary = snap.to_summary_json();
        assert!(
            !summary.contains("NaN"),
            "summary JSON leaked NaN:\n{summary}"
        );
        assert!(
            !summary.contains("inf"),
            "summary JSON leaked inf:\n{summary}"
        );
        let orvia = snap.to_orvia_knowledge_record_json();
        assert!(!orvia.contains("NaN"));
        assert!(!orvia.contains("inf"));
    }

    // Extreme memory class & DMA & VA saturating arithmetic.
    for class in TelemetryMemoryClass::ALL {
        rec.record_memory_alloc(class, u64::MAX);
        rec.record_memory_alloc(class, u64::MAX);
        rec.record_memory_free(class, 1024);
        rec.record_memory_free(class, u64::MAX);
        rec.record_memory_free(class, u64::MAX);
    }
    rec.record_dma_transfer(u64::MAX, u64::MAX, true);
    rec.record_dma_transfer(u64::MAX, u64::MAX, true);
    rec.record_pool_reuse(u64::MAX, u64::MAX, u64::MAX, u64::MAX);
    rec.record_pool_reuse(u64::MAX, u64::MAX, u64::MAX, u64::MAX);
    rec.record_va_map(
        u64::MAX,
        u64::MAX,
        TelemetryMemoryClass::DeviceLocal,
        7,
        u64::MAX,
    );
    rec.record_va_unmap(u64::MAX, u64::MAX, u64::MAX);
    rec.record_va_dirty_flush(u64::MAX, u64::MAX, u64::MAX);

    // Extreme frame timing samples including NaN, Inf, <=0, and f64::MAX sum overflow.
    for ms in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -5.0] {
        rec.record_frame_sample(ms, 10, 20, 1, 0);
    }
    assert_eq!(rec.snapshot(0).rhi.frame_count, 0);

    rec.record_frame_sample(f64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX);
    rec.record_frame_sample(f64::MAX, 1, 1, 1, 1);
    let snap = rec.snapshot(8);
    assert_eq!(snap.rhi.frame_count, 2);
    assert!(snap.rhi.mean_ms.is_finite());
    let summary = snap.to_summary_json();
    assert!(!summary.contains("NaN"));
    assert!(!summary.contains(": inf"));
    assert!(!summary.contains(": -inf"));
}

#[test]
fn flight_recorder_high_volume_events_tail_slicing_and_json_fuzzing() {
    let start = Instant::now();
    let rec = FlightRecorder::new(test_provenance("entry136-ring-tail"));
    let mut rng = SplitMix64::new(0x1360_F116_0003);

    const TOTAL_EVENTS: usize = 4096;
    let domains = [
        SubsystemDomain::Loader,
        SubsystemDomain::Memory,
        SubsystemDomain::Rhi,
        SubsystemDomain::Hle,
        SubsystemDomain::Provenance,
    ];

    for i in 0..TOTAL_EVENTS {
        let mut fields = BTreeMap::new();
        fields.insert(
            rng.random_adversarial_string(32),
            TelemetryValue::Str(rng.random_adversarial_string(64)),
        );
        fields.insert(
            "float_val".to_owned(),
            TelemetryValue::F64(match i % 5 {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                3 => -0.0,
                _ => 16.667,
            }),
        );
        fields.insert("u64_val".to_owned(), TelemetryValue::U64(rng.next_u64()));
        fields.insert(
            "i64_val".to_owned(),
            TelemetryValue::I64(rng.next_u64() as i64),
        );
        fields.insert("bool_val".to_owned(), TelemetryValue::Bool((i & 1) == 0));

        let msg = if i % 4 == 0 {
            format!(
                "Loaded {} from {}",
                r"\\?\C:\Users\secret_user\bin\test.dll", r"\\server\share\private\data.bin"
            )
        } else {
            rng.random_adversarial_string(96)
        };
        let seq = rec.emit_event(
            domains[i % domains.len()],
            rng.random_adversarial_string(24),
            if i % 2 == 0 {
                Some(rng.next_u64())
            } else {
                None
            },
            msg,
            fields,
        );
        assert_eq!(seq, (i + 1) as u64);
    }

    assert_eq!(rec.rows_lost(), 0);
    for tail_cap in [
        0usize,
        1,
        16,
        64,
        TOTAL_EVENTS - 1,
        TOTAL_EVENTS,
        usize::MAX,
    ] {
        let snap = rec.snapshot(tail_cap);
        assert_eq!(snap.event_count, TOTAL_EVENTS as u64);
        assert_eq!(snap.recent_events.len(), tail_cap.min(TOTAL_EVENTS));
        if let (Some(first), Some(last)) = (snap.recent_events.first(), snap.recent_events.last()) {
            assert!(first.seq <= last.seq);
            assert_eq!(last.seq, TOTAL_EVENTS as u64);
        }
    }

    let jsonl = rec.to_jsonl();
    let lines: Vec<&str> = jsonl.lines().collect();
    assert_eq!(lines.len(), TOTAL_EVENTS);
    for line in &lines {
        assert!(line.starts_with('{') && line.ends_with('}'));
        assert!(!line.contains('\r'));
    }
    for (idx, ev) in rec.events().iter().enumerate() {
        if idx % 4 == 0 {
            assert!(!ev.message.contains("secret_user"));
            assert!(!ev.message.contains("server"));
            assert!(ev.message.contains("test.dll"));
            assert!(ev.message.contains("data.bin"));
        }
    }

    // Also verify CrashDiagnosticBundle handles NaN pressure + adversarial strings cleanly.
    let mut snap = rec.snapshot(32);
    snap.memory.pressure_0_1 = f64::NAN;
    let bundle = CrashDiagnosticBundle::builder(
        &snap,
        FaultContext::new(
            0xC000_0005,
            "ACCESS_VIOLATION\n\"test\"",
            0xDEAD_BEEF,
            0x1234,
            0xCAFE_BABE,
            r"\\?\C:\Users\alice_fault_user\mod\test.dll",
            1,
            r"Fault at C:/Users/alice_fault_user/dir/a.bin and \\server\share\b.bin",
        ),
    )
    .with_hardware_probe(HardwareProbeSummary {
        backend: "Vulkan".to_owned(),
        device_name: "CPU\tFuzz\0Device".to_owned(),
        ..Default::default()
    })
    .with_shader_hashes(vec![CompiledShaderHashEntry {
        shader_name: r"C:\Users\bob_shader_user\shaders\vs.dxbc".to_owned(),
        stage: "VS".to_owned(),
        key_sha256: "00".repeat(32),
        spirv_sha256: "11".repeat(32),
        cache_hit: true,
        elapsed_us: 42,
    }])
    .with_max_events(usize::MAX)
    .build();

    let crash_json = bundle.to_json();
    assert!(!crash_json.contains("NaN"));
    assert!(!crash_json.contains("alice_fault_user"));
    assert!(!crash_json.contains("bob_shader_user"));
    assert!(!crash_json.contains("secret_user"));

    assert!(
        start.elapsed().as_secs_f64() < 2.0,
        "flight recorder fuzz test took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn path_sanitization_and_sha256_fuzzing() {
    let mut rng = SplitMix64::new(0x1360_5A25_0004);

    // Known NIST FIPS 180-4 empty vector.
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    // Block-boundary lengths (55, 56, 63, 64, 65, 128) + determinism.
    for len in [
        0usize, 1, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 513,
    ] {
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);
        let d1 = sha256(&buf);
        let d2 = sha256(&buf);
        assert_eq!(d1, d2);
        assert_eq!(sha256_hex(&buf).len(), 64);
    }

    // 1,000 adversarial strings through sanitize_label, sanitize_path_or_label, sanitize_crash_text.
    for _ in 0..1_000 {
        let s = rng.random_adversarial_string(128);
        let l = sanitize_label(&s);
        assert!(!l.is_empty());
        let p = sanitize_path_or_label(&s);
        assert!(!p.is_empty());
        let _ = sanitize_crash_text(&s);
    }

    // Explicit private path cases.
    assert_eq!(sanitize_label(r"\\?\C:\Users\alice\bin\app.exe"), "app.exe");
    assert_eq!(
        sanitize_path_or_label(r"\\server\share\private\mod.dll"),
        "<redacted>/mod.dll"
    );
    let scrubbed = sanitize_crash_text(
        r#"err path="C:/Users/alice/app.exe" unc=\\server\share\a.bin posix=/home/bob/b.so"#,
    );
    assert!(!scrubbed.contains("alice"));
    assert!(!scrubbed.contains("bob"));
    assert!(!scrubbed.contains("server"));

    let err = AlError::invalid_input("core::fuzz", "ok");
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
fn entry330_core_overflow_extreme_timestamps_and_2500_manifest_fuzz_cases() {
    use al_core::plugin_abi::PluginManifest;
    use al_core::{AmdIsaInstruction, TelemetryEvent};

    // 1. Extreme timestamps (0 and u64::MAX) serialize cleanly as valid JSONL lines.
    for ts in [0u64, 1, u64::MAX - 1, u64::MAX] {
        let mut fields = BTreeMap::new();
        fields.insert("neg_zero".to_owned(), TelemetryValue::F64(-0.0));
        fields.insert("f64_max".to_owned(), TelemetryValue::F64(f64::MAX));
        fields.insert(
            "f64_tiny".to_owned(),
            TelemetryValue::F64(f64::MIN_POSITIVE),
        );
        fields.insert("nan_sample".to_owned(), TelemetryValue::F64(f64::NAN));
        fields.insert(
            "overflow_sample".to_owned(),
            TelemetryValue::F64(f64::INFINITY),
        );
        let ev = TelemetryEvent {
            seq: ts,
            timestamp_ns: ts,
            thread_tag: ts,
            domain: SubsystemDomain::Rhi,
            kind: "entry330.extreme_ts".to_owned(),
            duration_us: Some(ts),
            message: "timestamp boundary check".to_owned(),
            fields,
        };
        let line = ev.to_json_line();
        assert!(line.contains(&format!("\"timestamp_ns\":{ts}")));
        assert!(!line.contains("-0.000000"));
        assert!(!line.contains("NaN"));
        assert!(!line.contains("inf"));
        assert!(line.contains("\"overflow_sample\":null"));
        assert!(line.contains("\"nan_sample\":null"));
        assert!(
            line.len() < 512,
            "extreme f64 blew up JSONL line: {}",
            line.len()
        );
    }

    // 2. recompute_rhi_pacing with n=150 including multiple f64::MAX samples must not overflow tail sum.
    let rec = FlightRecorder::new(test_provenance("entry330-rhi-tail-overflow"));
    for _ in 0..146 {
        rec.record_frame_sample(16.6, 100, 100, 1, 0);
    }
    for _ in 0..4 {
        rec.record_frame_sample(f64::MAX, 100, 100, 1, 0);
    }
    // Extreme static TLS sizes (u64::MAX + u64::MAX) must saturate rather than panic.
    rec.record_static_tls(u64::MAX, u64::MAX, u64::MAX);
    rec.record_amd_isa_site(AmdIsaInstruction::Clzero, 0, 3, true, "stub");
    let snap = rec.snapshot(8);
    assert_eq!(snap.rhi.frame_count, 150);
    assert!(snap.rhi.mean_ms.is_finite());
    assert!(snap.rhi.fps_1pct_low.is_finite());
    assert!(snap.rhi.fps_0_1pct_low.is_finite());
    assert!(snap.rhi.fps_1pct_low > 0.0);
    let summary = snap.to_summary_json();
    assert!(!summary.contains("NaN"));
    assert!(!summary.contains("inf"));
    assert!(summary.len() < 8192);
    let orvia = snap.to_orvia_knowledge_record_json();
    assert!(!orvia.contains("NaN"));
    assert!(!orvia.contains("inf"));

    // 3. Subnormal frame duration that overflows 1000.0 / ms to Inf sanitizes cleanly to 0.0.
    let sub_rec = FlightRecorder::new(test_provenance("entry330-subnormal"));
    sub_rec.record_frame_sample(1e-308, 1, 1, 1, 0);
    let sub_snap = sub_rec.snapshot(0);
    assert!(sub_snap.rhi.fps_mean.is_finite());
    assert!(sub_snap.rhi.fps_1pct_low.is_finite());
    assert!(sub_snap.rhi.fps_0_1pct_low.is_finite());

    // 4. CrashDiagnosticBundle with extreme finite pressure & f64::MAX stays compact and NaN/Inf-free.
    let mut extreme_snap = snap;
    extreme_snap.memory.pressure_0_1 = f64::MAX;
    let bundle = CrashDiagnosticBundle::builder(
        &extreme_snap,
        FaultContext::new(
            0xC000_0005,
            "AV",
            u64::MAX,
            0,
            u64::MAX,
            "mod.dll",
            0,
            "extreme",
        ),
    )
    .build();
    let crash_json = bundle.to_json();
    assert!(!crash_json.contains("NaN"));
    assert!(!crash_json.contains("inf"));
    assert!(crash_json.len() < 8192);

    // 5. Reject non-finite JSON numbers in PluginManifest::parse_str.
    assert!(PluginManifest::parse_str(r#"{"schema_version":1,"id":"a","extra":1e500}"#).is_err());

    // 6. 2,500 deterministic malformed JSON fuzz cases against PluginManifest::parse_str.
    let mut rng = SplitMix64::new(0x0330_C02E_F022_2500);
    let base_manifest = r#"{"id":"fuzz-plugin","name":"Fuzz Plugin","version":"1.0.0","abi_version":1,"entry_library":"fuzz.dll","capabilities":["telemetry"],"enabled":true}"#;
    let valid = PluginManifest::parse_str(base_manifest);
    assert!(valid.is_ok());
    let base_bytes = base_manifest.as_bytes();
    for i in 0..2_500usize {
        let candidate = if (i % 3) == 0 {
            rng.random_adversarial_string(192)
        } else {
            let mut b = base_bytes.to_vec();
            let ops = 1 + rng.next_usize(4);
            for _ in 0..ops {
                if b.is_empty() {
                    break;
                }
                match rng.next_usize(4) {
                    0 => {
                        let idx = rng.next_usize(b.len());
                        b[idx] = (rng.next_u64() & 0x7F) as u8;
                    }
                    1 => {
                        let idx = rng.next_usize(b.len());
                        b.remove(idx);
                    }
                    2 => {
                        let new_len = rng.next_usize(b.len());
                        b.truncate(new_len);
                    }
                    _ => {
                        let idx = rng.next_usize(b.len());
                        let toks: &[&[u8]] = &[
                            b"1e500",
                            b"NaN",
                            b"Infinity",
                            b"\\uD800",
                            b"\\u0000",
                            b"null",
                            b"[[[[",
                            b"\"a\":1,\"a\":2",
                            b"18446744073709551616",
                        ];
                        let t = toks[rng.next_usize(toks.len())];
                        b.splice(idx..idx, t.iter().copied());
                    }
                }
            }
            String::from_utf8_lossy(&b).into_owned()
        };
        let _ = PluginManifest::parse_str(&candidate);
    }
}
