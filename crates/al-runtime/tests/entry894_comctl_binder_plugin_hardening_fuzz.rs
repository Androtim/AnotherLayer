//! Entry #894: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-runtime` export forwarder cycles, plugin loader containment, and PE64 binder.

use al_core::plugin_abi::{AlHostServices, AlPluginCapabilities, PluginManifest, PluginPolicy};
use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_loader::debug_exports::{ExportDirectory, ExportEntry, ExportTarget, ForwardedSymbol};
use al_runtime::binder::{bind_and_prepare_pe64, PerThreadStaticTls, RuntimeBindConfig};
use al_runtime::export_forwarder::{
    build_synthetic_hle_forward_dirs, resolve_runtime_export, resolve_runtime_export_detailed,
    ExportLookupStart, ExportResolveError, ExportResolveFailure, GuestModuleExportRecord,
    HleExportLookup,
};
use al_runtime::plugin_loader::{
    discover_manifests, DiscoveredPlugin, ManifestRejectionReason, PluginRegistry,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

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

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("al_entry894_{prefix}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct MockHleLookup;

impl HleExportLookup for MockHleLookup {
    fn has_synthetic_dll(&self, canonical_dll: &str) -> bool {
        matches!(
            canonical_dll,
            "kernel32.dll" | "kernelbase.dll" | "ntdll.dll" | "ws2_32.dll"
        )
    }

    fn lookup_pre_emitted_thunk(&self, _canonical_dll: &str, _symbol_name: &str) -> Option<u64> {
        None
    }

    fn lookup_direct_export(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
        if canonical_dll == "ntdll.dll" && symbol_name == "RtlEnterCriticalSection" {
            Some(0x7000_1000)
        } else {
            None
        }
    }
}

fn make_guest_module(
    name: &str,
    base_addr: u64,
    image_size: u64,
    entries: Vec<ExportEntry>,
) -> Arc<GuestModuleExportRecord> {
    Arc::new(GuestModuleExportRecord {
        base_addr,
        image_size,
        module_name: name.to_owned(),
        exports: Some(ExportDirectory {
            characteristics: 0,
            time_date_stamp: 0,
            major_version: 0,
            minor_version: 0,
            dll_name: name.to_owned(),
            ordinal_base: 1,
            number_of_functions: entries.len() as u32,
            number_of_names: entries.len() as u32,
            entries,
        }),
    })
}

#[test]
fn export_forwarder_rejects_cycles_depth_overflow_and_invalid_rvas() {
    let synth = build_synthetic_hle_forward_dirs();

    // 1. Two-DLL cycle: dllA!fn -> dllB!fn -> dllA!fn
    let mod_a = make_guest_module(
        "dlla.dll",
        0x1000_0000,
        0x1_0000,
        vec![ExportEntry {
            ordinal: 1,
            name: Some("Bounce".to_owned()),
            aliases: Vec::new(),
            target: ExportTarget::Forwarded {
                dll: "dllb.dll".to_owned(),
                symbol: ForwardedSymbol::Name("Bounce".to_owned()),
            },
        }],
    );
    let mod_b = make_guest_module(
        "dllb.dll",
        0x2000_0000,
        0x1_0000,
        vec![ExportEntry {
            ordinal: 1,
            name: Some("Bounce".to_owned()),
            aliases: Vec::new(),
            target: ExportTarget::Forwarded {
                dll: "dlla.dll".to_owned(),
                symbol: ForwardedSymbol::Name("Bounce".to_owned()),
            },
        }],
    );
    let mods = vec![Arc::clone(&mod_a), Arc::clone(&mod_b)];
    assert_eq!(
        resolve_runtime_export(
            ExportLookupStart::Guest(&mod_a),
            &ForwardedSymbol::Name("Bounce".to_owned()),
            &mods,
            &synth,
            &MockHleLookup,
        ),
        Err(ExportResolveFailure::CycleDetected)
    );

    // 2. Chain deeper than MAX_EXPORT_FORWARD_DEPTH (16 hops) -> DepthExceeded.
    let mut deep_mods = Vec::new();
    for i in 0..20usize {
        let target = if i + 1 < 20 {
            ExportTarget::Forwarded {
                dll: format!("hop{}.dll", i + 1),
                symbol: ForwardedSymbol::Name("Go".to_owned()),
            }
        } else {
            ExportTarget::LocalRva(0x1000)
        };
        deep_mods.push(make_guest_module(
            &format!("hop{i}.dll"),
            0x3000_0000 + (i as u64) * 0x1_0000,
            0x1_0000,
            vec![ExportEntry {
                ordinal: 1,
                name: Some("Go".to_owned()),
                aliases: Vec::new(),
                target,
            }],
        ));
    }
    assert_eq!(
        resolve_runtime_export(
            ExportLookupStart::Guest(&deep_mods[0]),
            &ForwardedSymbol::Name("Go".to_owned()),
            &deep_mods,
            &synth,
            &MockHleLookup,
        ),
        Err(ExportResolveFailure::DepthExceeded)
    );

    // 3. Invalid RVAs: rva == 0, rva >= image_size, and base_addr + rva overflow.
    let bad_rva_mod = make_guest_module(
        "badrva.dll",
        u64::MAX - 0x100,
        0x1_0000,
        vec![
            ExportEntry {
                ordinal: 1,
                name: Some("ZeroRva".to_owned()),
                aliases: Vec::new(),
                target: ExportTarget::LocalRva(0),
            },
            ExportEntry {
                ordinal: 2,
                name: Some("OobRva".to_owned()),
                aliases: Vec::new(),
                target: ExportTarget::LocalRva(0x1_0000),
            },
            ExportEntry {
                ordinal: 3,
                name: Some("OverflowRva".to_owned()),
                aliases: Vec::new(),
                target: ExportTarget::LocalRva(0x1000),
            },
        ],
    );
    let bad_list = vec![Arc::clone(&bad_rva_mod)];
    for sym in ["ZeroRva", "OobRva", "OverflowRva"] {
        assert_eq!(
            resolve_runtime_export_detailed(
                ExportLookupStart::Guest(&bad_rva_mod),
                &ForwardedSymbol::Name(sym.to_owned()),
                &bad_list,
                &synth,
                &MockHleLookup,
            ),
            Err(ExportResolveError::InvalidRva)
        );
    }
}

#[test]
fn plugin_loader_rejects_crafted_plugin_dir_traversal_backslash_and_deep_json() {
    let tmp = TempDirGuard::new("plugins");
    let root = tmp.0.join("plugins");
    fs::create_dir_all(&root).unwrap();

    // 1. Backslash traversal in entry_library must be rejected on ALL platforms (incl. Linux).
    let backslash_dir = root.join("backslash_escape");
    fs::create_dir_all(&backslash_dir).unwrap();
    fs::write(
        backslash_dir.join("plugin.json"),
        r#"{
            "id": "backslash-escape",
            "name": "Backslash Escape",
            "version": "1.0.0",
            "abi_version": 1,
            "entry_library": "..\\evil.so",
            "capabilities": ["telemetry"],
            "enabled": true
        }"#,
    )
    .unwrap();

    // 2. Deeply nested JSON manifest must be rejected without overflowing a 1 MiB stack.
    let deep_dir = root.join("deep_json");
    fs::create_dir_all(&deep_dir).unwrap();
    let mut deep_json = String::new();
    for _ in 0..128 {
        deep_json.push('[');
    }
    for _ in 0..128 {
        deep_json.push(']');
    }
    fs::write(deep_dir.join("plugin.json"), &deep_json).unwrap();

    let policy = PluginPolicy {
        enabled: true,
        allowed_capabilities: AlPluginCapabilities::ALL,
        ..PluginPolicy::default()
    };

    let report = discover_manifests(&root, &policy).expect("discover manifests");
    assert!(report.discovered.is_empty());
    assert_eq!(report.rejected.len(), 2);
    assert!(report.rejected.iter().any(|r| {
        r.dir_name == "backslash_escape"
            && matches!(
                r.reason,
                ManifestRejectionReason::OutsidePluginsRoot
                    | ManifestRejectionReason::InvalidManifest(_)
            )
    }));
    assert!(report.rejected.iter().any(|r| {
        r.dir_name == "deep_json" && matches!(r.reason, ManifestRejectionReason::InvalidManifest(_))
    }));

    // 3. Crafted DiscoveredPlugin with `..` in `plugin_dir` must be rejected by load_discovered.
    let outside_file = tmp.0.join("fake_plugin.so");
    fs::write(&outside_file, b"not-a-real-binary").unwrap();
    let valid_manifest = PluginManifest::parse_str(
        r#"{
            "id": "crafted-dir",
            "name": "Crafted Dir",
            "version": "1.0.0",
            "abi_version": 1,
            "entry_library": "fake_plugin.so",
            "capabilities": ["telemetry"],
            "enabled": true
        }"#,
    )
    .expect("valid manifest");
    let crafted = DiscoveredPlugin {
        dir_name: "crafted".to_owned(),
        plugin_dir: root.join(".."),
        library_path: outside_file.clone(),
        library_bytes: 17,
        manifest: valid_manifest,
    };
    let mut reg = PluginRegistry::with_host_services(AlHostServices::default());
    let err = reg
        .load_discovered(&crafted, &policy)
        .expect_err("crafted plugin_dir with '..' must be rejected");
    assert!(err.message().contains("outside plugins root"));
}

fn make_recorder() -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        "entry894",
        "AnotherLayer",
        "entry894",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

#[test]
fn binder_rejects_malformed_pe_overflows_and_static_tls_bounds() {
    let recorder = make_recorder();
    assert!(bind_and_prepare_pe64(&[], RuntimeBindConfig::default(), recorder.clone()).is_err());
    assert!(bind_and_prepare_pe64(
        &[0x4D, 0x5A, 0x90, 0x00],
        RuntimeBindConfig::default(),
        recorder
    )
    .is_err());

    let tls = PerThreadStaticTls::new(vec![0xAA; 16], 16);
    assert_ne!(tls.ensure_current_thread_slot(), 0);
    assert!(tls
        .write_current_thread_u64(0, 0x1122_3344_5566_7788)
        .is_ok());
    assert!(tls.write_current_thread_u64(usize::MAX, 1).is_err());
    assert!(tls.write_current_thread_u64(usize::MAX - 3, 1).is_err());
    assert!(tls.write_current_thread_u64(28, 1).is_err());
    assert!(tls.release_current_thread_slot());
}

#[test]
fn fuzz_export_forwarder_and_binder_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry894-fwd-binder-fuzz", || {
        let mut rng = XorShift64(0xE894_1020_4657_4431);
        let synth = build_synthetic_hle_forward_dirs();
        let recorder = make_recorder();

        for case in 0..1_000usize {
            let n_mods = (rng.next_usize(6) + 1).max(2);
            let mut mods = Vec::with_capacity(n_mods);
            for m in 0..n_mods {
                let mut entries = Vec::new();
                for e in 0..3u32 {
                    let target = match rng.next_usize(5) {
                        0 => ExportTarget::LocalRva(if (rng.next_u32() & 3) == 0 {
                            0
                        } else {
                            rng.next_u32() % 0x2_0000
                        }),
                        1 => ExportTarget::Forwarded {
                            dll: format!("m{}.dll", rng.next_usize(n_mods)),
                            symbol: ForwardedSymbol::Name(format!("F{}", rng.next_usize(3))),
                        },
                        2 => ExportTarget::Forwarded {
                            dll: format!("m{}.dll", rng.next_usize(n_mods)),
                            symbol: ForwardedSymbol::Ordinal((rng.next_usize(4) + 1) as u16),
                        },
                        3 => ExportTarget::Forwarded {
                            dll: "kernel32.dll".to_owned(),
                            symbol: ForwardedSymbol::Name("EnterCriticalSection".to_owned()),
                        },
                        _ => ExportTarget::Forwarded {
                            dll: "..\\..\\missing.dll.".to_owned(),
                            symbol: ForwardedSymbol::Name("Nope".to_owned()),
                        },
                    };
                    entries.push(ExportEntry {
                        ordinal: e + 1,
                        name: Some(format!("F{e}")),
                        aliases: Vec::new(),
                        target,
                    });
                }
                let base = if (case + m) % 13 == 0 {
                    u64::MAX - 0x400
                } else {
                    0x1000_0000 + (m as u64) * 0x10_0000
                };
                mods.push(make_guest_module(
                    &format!("m{m}.dll"),
                    base,
                    0x1_0000,
                    entries,
                ));
            }

            let sym = if (rng.next_u32() & 1) == 0 {
                ForwardedSymbol::Name(format!("F{}", rng.next_usize(4)))
            } else {
                ForwardedSymbol::Ordinal((rng.next_usize(5) + 1) as u16)
            };
            let _ = resolve_runtime_export(
                ExportLookupStart::Guest(&mods[0]),
                &sym,
                &mods,
                &synth,
                &MockHleLookup,
            );

            // Also exercise synthetic forwarder starting point + malformed PE bytes in binder.
            if (case & 3) == 0 {
                let mut pe = vec![0u8; rng.next_usize(256)];
                for b in &mut pe {
                    *b = rng.next_u32() as u8;
                }
                if pe.len() >= 2 && (rng.next_u32() & 1) == 0 {
                    pe[0] = b'M';
                    pe[1] = b'Z';
                }
                let _ = bind_and_prepare_pe64(&pe, RuntimeBindConfig::default(), recorder.clone());
            }
        }
    });
}

#[test]
fn fuzz_plugin_loader_and_manifest_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry894-plugin-fuzz", || {
        let mut rng = XorShift64(0xE894_1020_504C_474E);
        let tmp = TempDirGuard::new("fuzz_plugins");
        let root = tmp.0.join("plugins");
        fs::create_dir_all(&root).unwrap();

        let policy = PluginPolicy {
            enabled: true,
            allowed_capabilities: AlPluginCapabilities::ALL,
            ..PluginPolicy::default()
        };

        let bad_libs: &[&str] = &[
            "../evil.so",
            "..\\evil.dll",
            "sub/evil.so",
            "sub\\evil.so",
            "/etc/passwd",
            "C:\\Windows\\System32\\kernel32.dll",
            "a\0b.so",
            "",
            "   ",
            "ok.so",
        ];

        for case in 0..1_000usize {
            let payload = match case % 5 {
                0 => {
                    let lib = bad_libs[rng.next_usize(bad_libs.len())];
                    format!(
                        r#"{{"id":"p-{case}","name":"P","version":"1.0","abi_version":1,"entry_library":"{lib}","capabilities":["telemetry"],"enabled":true}}"#
                    )
                }
                1 => {
                    let depth = rng.next_usize(96) + 1;
                    let mut s = String::with_capacity(depth * 2);
                    for _ in 0..depth {
                        s.push(if (rng.next_u32() & 1) == 0 { '[' } else { '{' });
                    }
                    for _ in 0..depth {
                        s.push(']');
                    }
                    s
                }
                2 => {
                    let len = rng.next_usize(128);
                    let mut s = String::with_capacity(len);
                    for _ in 0..len {
                        let ch = (0x20u8 + (rng.next_u32() % 95) as u8) as char;
                        s.push(ch);
                    }
                    s
                }
                3 => {
                    let cap = rng.next_u32();
                    format!(
                        r#"{{"id":"dup","name":"N","version":"1","abi_version":{cap},"entry_library":"lib.so","capabilities":["unknown_{cap}"],"enabled":true}}"#
                    )
                }
                _ => {
                    format!(
                        "\u{FEFF}{{\"id\":\"bom-{case}\",\"name\":\"B\",\"version\":\"1\",\"abi_version\":1,\"entry_library\":\"a.so\"}}"
                    )
                }
            };
            let _ = PluginManifest::parse_str(&payload);

            // Periodically exercise full filesystem discovery with fuzzed manifests.
            if case % 50 == 0 {
                let sub = root.join(format!("slot_{}", case % 4));
                let _ = fs::create_dir_all(&sub);
                let _ = fs::write(sub.join("plugin.json"), payload.as_bytes());
                let rep = discover_manifests(&root, &policy).expect("discover_manifests");
                assert!(rep.discovered.is_empty());
            }
        }

        // Verify empty map/synthetic forwarder map never panics.
        let empty_synth: BTreeMap<String, ExportDirectory> = BTreeMap::new();
        assert_eq!(
            resolve_runtime_export(
                ExportLookupStart::SyntheticHle("nonexistent.dll"),
                &ForwardedSymbol::Name("Missing".to_owned()),
                &[],
                &empty_synth,
                &MockHleLookup,
            ),
            Err(ExportResolveFailure::NotFound)
        );
    });
}
