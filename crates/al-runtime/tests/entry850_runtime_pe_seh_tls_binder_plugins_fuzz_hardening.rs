#![forbid(unsafe_code)]
//! Entry #850: M13/M15 Runtime Hardening regression suite and 4x 1,000-case deterministic
//! fuzz harnesses for `al-runtime` (`seh`, `seh_unwind`, `seh_unwind_ex`, `seh_dispatch`,
//! `mapper`, `binder`, `export_forwarder`, `module_lifecycle`, `plugin_host`, `plugin_loader`,
//! `diagnostics`, and `frame_pacer`).
//!
//! Strictly CPU-only, offline, zero external crates (`SplitMix64` PRNG):
//! 1. `fuzz_1000_seh_unwind_and_dispatch_tables` (1,000 cases)
//! 2. `fuzz_1000_pe64_mapper_binder_forwarder_lifecycle` (1,000 cases)
//! 3. `fuzz_1000_guest_tls_and_plugin_host_loader` (1,000 cases)
//! 4. `fuzz_1000_diagnostics_and_frame_pacer` (1,000 cases)

use al_core::plugin_abi::{
    AlHostServices, AlPluginCapabilities, PluginManifest, PluginPolicy as AbiPluginPolicy,
    PLUGIN_MANIFEST_FILE_NAME,
};
use al_core::{ErrorKind, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_loader::debug_exports::{ExportDirectory, ExportEntry, ExportTarget, ForwardedSymbol};
use al_loader::{
    Pe64Image, RuntimeFunction, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
use al_runtime::binder::{
    bind_and_prepare_pe64, PerThreadStaticTls, RuntimeBindConfig, MAX_STATIC_TLS_THREAD_SLOTS,
};
use al_runtime::diagnostics::{
    access_kind_label, dedupe_sorted_symbols, linux_signal_name, path_has_parent_traversal,
    pe_arch_diagnostic, redact_and_sanitize_diagnostic, validate_cli_path, validate_plugin_id_arg,
    win64_exception_name, GuestFaultDiagnostic, MissingImportSummary, PdataFunctionRange,
};
use al_runtime::export_forwarder::{
    build_synthetic_hle_forward_dirs, find_guest_module, resolve_runtime_export_detailed,
    ExportLookupStart, GuestModuleExportRecord, HleExportLookup,
};
use al_runtime::frame_pacer::{FramePaceTarget, FramePacer};
use al_runtime::mapper::{
    ExecutableThunkArena, MappedPe64Image, PageProtection, MAX_THUNK_ARENA_SIZE,
};
use al_runtime::module_lifecycle::{
    normalize_module_query, ModuleImageSpec, ModuleLifecycleError, ModuleLifecycleRegistry,
    MAX_MODULE_IMPORT_DEPTH,
};
use al_runtime::pe64_boot::build_realistic_boot_pe64;
use al_runtime::plugin_host::{PluginHost, PluginHostConfig, RuntimeHostOptions};
use al_runtime::plugin_loader::{
    discover_manifests, DiscoveredPlugin, ManifestRejectionReason, PluginRegistry,
};
use al_runtime::seh::{SehUnwindTable, MAX_SEH_TABLE_ENTRIES};
use al_runtime::seh_dispatch::{
    c_specific_handler_dispatch, CScopeTable, CaptureContextSnapshot, ExceptionDisposition,
    SafeGuestMemory, ScopeFilterOutcome, ScopeTerminationOutcome, SehDispatcher,
    Win64DispatcherContext, Win64ExceptionRecord, EXCEPTION_UNWINDING, MAX_SCOPE_TABLE_ENTRIES,
    MAX_VALID_USER_ADDR, MIN_VALID_GUEST_ADDR, WIN64_CONTEXT_SIZE,
};
use al_runtime::seh_unwind::{
    unwind_stack_trace, virtual_unwind_step, FunctionTableRegistry, GuestMemoryMap, UnwindContext,
    UNW_FLAG_CHAININFO, UNW_FLAG_EHANDLER, UNW_FLAG_NHANDLER, UNW_FLAG_UHANDLER, UWOP_ALLOC_LARGE,
    UWOP_ALLOC_SMALL, UWOP_PUSH_MACHFRAME, UWOP_PUSH_NONVOL, UWOP_SAVE_NONVOL, UWOP_SAVE_XMM128,
    UWOP_SET_FPREG,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Deterministic 64-bit `SplitMix64` PRNG (zero external crates).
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

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }

    fn mutate_bytes(&mut self, seed: &[u8]) -> Vec<u8> {
        if seed.is_empty() {
            return Vec::new();
        }
        let mut out = seed.to_vec();
        let ops = 1 + self.next_usize(6);
        for _ in 0..ops {
            if out.is_empty() {
                break;
            }
            match self.next_usize(5) {
                0 => {
                    let idx = self.next_usize(out.len());
                    out[idx] ^= 1u8 << self.next_usize(8);
                }
                1 if out.len() >= 4 => {
                    let poisons = [
                        0u32,
                        1,
                        0xFFFF,
                        0x7FFF_FFFF,
                        0x8000_0000,
                        0xFFFF_FFF8,
                        u32::MAX,
                    ];
                    let off = self.next_usize(out.len() - 3);
                    let v = poisons[self.next_usize(poisons.len())];
                    out[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
                2 if out.len() >= 8 => {
                    let poisons = [0u64, 0xFFFF, 0x7FFF_FFFF_FFFF_FFFF, u64::MAX];
                    let off = self.next_usize(out.len() - 7);
                    let v = poisons[self.next_usize(poisons.len())];
                    out[off..off + 8].copy_from_slice(&v.to_le_bytes());
                }
                3 => {
                    let new_len = self.next_usize(out.len() + 1);
                    out.truncate(new_len);
                }
                _ => {
                    let idx = self.next_usize(out.len());
                    out[idx] = self.next_u8();
                }
            }
        }
        out
    }

    fn ascii_string(&mut self, max_len: usize) -> String {
        const ALPHABET: &[u8] =
            b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-/\\:;=& \t\n\r\"'";
        let len = self.next_usize(max_len + 1);
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            s.push(ALPHABET[self.next_usize(ALPHABET.len())] as char);
        }
        s
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("al_entry850_{tag}_{}_{}", std::process::id(), n));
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

fn make_recorder(tag: &str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        tag,
        "AnotherLayer",
        "entry850-fuzz",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

fn write_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// Builds a minimal valid PE64 with customizable section headers for mapper/binder regression tests.
fn build_two_section_pe64(
    sec0: (&[u8], u32, u32, u32, u32, u32),
    sec1: (&[u8], u32, u32, u32, u32, u32),
    size_of_image: u32,
) -> Vec<u8> {
    let mut pe = vec![0u8; 0x800];
    write_u16(&mut pe, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut pe, 0x3C, 0x80);
    write_u32(&mut pe, 0x80, IMAGE_NT_SIGNATURE);
    let coff = 0x84;
    write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut pe, coff + 2, 2);
    write_u16(&mut pe, coff + 16, 240);
    write_u16(&mut pe, coff + 18, 0x0022);
    let opt = coff + 20;
    write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut pe, opt + 16, 0x1000);
    write_u64(&mut pe, opt + 24, 0x0000_0001_4000_0000);
    write_u32(&mut pe, opt + 32, 0x1000);
    write_u32(&mut pe, opt + 36, 0x200);
    write_u32(&mut pe, opt + 56, size_of_image);
    write_u32(&mut pe, opt + 60, 0x400);
    write_u16(&mut pe, opt + 68, 3);
    write_u32(&mut pe, opt + 108, 16);

    for (idx, (name, vsize, rva, raw_sz, raw_ptr, chars)) in [sec0, sec1].into_iter().enumerate() {
        let s = opt + 240 + idx * 40;
        let n = name.len().min(8);
        pe[s..s + n].copy_from_slice(&name[..n]);
        write_u32(&mut pe, s + 8, vsize);
        write_u32(&mut pe, s + 12, rva);
        write_u32(&mut pe, s + 16, raw_sz);
        write_u32(&mut pe, s + 20, raw_ptr);
        write_u32(&mut pe, s + 36, chars);
    }
    pe[0x400] = 0xC3;
    pe
}

struct StubHleLookup {
    dlls: BTreeSet<String>,
}

impl StubHleLookup {
    fn new() -> Self {
        let mut dlls = BTreeSet::new();
        for d in [
            "kernel32.dll",
            "kernelbase.dll",
            "ntdll.dll",
            "ws2_32.dll",
            "wsock32.dll",
            "user32.dll",
        ] {
            dlls.insert(d.to_owned());
        }
        Self { dlls }
    }
}

impl HleExportLookup for StubHleLookup {
    fn has_synthetic_dll(&self, canonical_dll: &str) -> bool {
        self.dlls.contains(canonical_dll)
    }

    fn lookup_pre_emitted_thunk(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
        if canonical_dll == "kernel32.dll" && symbol_name == "GetCurrentProcessId" {
            Some(0x7FFF_1000)
        } else {
            None
        }
    }

    fn lookup_direct_export(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
        if canonical_dll == "ntdll.dll" && symbol_name == "RtlEnterCriticalSection" {
            Some(0x7FFF_2000)
        } else {
            None
        }
    }
}

// ============================================================================
// Targeted Regression Tests
// ============================================================================

#[test]
fn regression_seh_table_overflow_dedup_and_scope_probe() {
    // 1. SehUnwindTable rejects unwind_info_rva overflow and sorts duplicate-begin wider ranges last.
    let near_max_base = u64::MAX - 0x20;
    let overflow_funcs = [RuntimeFunction {
        begin_rva: 0x04,
        end_rva: 0x10,
        unwind_info_rva: 0x100, // overflows near_max_base + 0x100
    }];
    let table_ov = SehUnwindTable::register(near_max_base, &overflow_funcs, None)
        .expect("register filters overflowing unwind_info_rva");
    assert_eq!(table_ov.unwind_entry_count(), 0);

    let base = 0x0000_0200_0000_0000u64;
    let dup_funcs = [
        RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1080,
            unwind_info_rva: 0x2000,
        },
        RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1020,
            unwind_info_rva: 0x2000,
        },
        RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1080,
            unwind_info_rva: 0x2000,
        },
    ];
    let table = SehUnwindTable::register(base, &dup_funcs, None).expect("register valid table");
    // Exact duplicate deduplicated, and wider range [0x1000..0x1080) is not shadowed by [0x1000..0x1020).
    assert_eq!(table.unwind_entry_count(), 2);
    let hit = table
        .lookup_function_entry(base + 0x1050)
        .expect("wider range must remain reachable");
    assert_eq!(hit.end_address, 0x1080);
    const { assert!(MAX_SEH_TABLE_ENTRIES >= 1_000_000) };

    // 2. CScopeTable::read_from_guest probes last entry before allocating large buffers.
    let mut map = GuestMemoryMap::new();
    let scope_addr = 0x0000_0200_1000_0000u64;
    map.map_region(scope_addr, 64);
    assert!(map.write_u32(scope_addr, MAX_SCOPE_TABLE_ENTRIES));
    assert!(
        CScopeTable::read_from_guest(&map, scope_addr).is_err(),
        "truncated MAX_SCOPE_TABLE_ENTRIES table must fail fast on probe"
    );
}

#[test]
fn regression_pe64_mapper_binder_forwarder_lifecycle_hardening() {
    // 1. ExecutableThunkArena rejects usize::MAX and sizes above MAX_THUNK_ARENA_SIZE.
    assert!(ExecutableThunkArena::new(usize::MAX).is_err());
    assert!(ExecutableThunkArena::new(MAX_THUNK_ARENA_SIZE + 1).is_err());
    let arena = ExecutableThunkArena::new(4096).expect("valid 4 KiB arena");
    assert_ne!(arena.base_addr(), 0);

    // 2. MappedPe64Image rejects out-of-bounds .bss (size_of_raw_data == 0) section.
    let oob_bss = build_two_section_pe64(
        (b".text", 0x200, 0x1000, 0x200, 0x400, 0x6000_0020),
        (b".bss", 0x1000, 0x9000, 0, 0, 0xC000_0080),
        0x3000,
    );
    let pe_oob = Pe64Image::parse(&oob_bss).expect("parse PE with oob bss");
    assert!(MappedPe64Image::map_from_pe(&oob_bss, &pe_oob, None).is_err());

    // 3. MappedPe64Image::writable_section_mut_slice blocks writes when a later RX section
    // shares a 4 KiB page with an earlier RW section after W^X finalization.
    let shared_page = build_two_section_pe64(
        (b".data", 0x200, 0x1000, 0x200, 0x400, 0xC000_0040), // RW on page 0x1000
        (b".text", 0x200, 0x1400, 0x200, 0x600, 0x6000_0020), // RX overrides page 0x1000
        0x3000,
    );
    let pe_shared = Pe64Image::parse(&shared_page).expect("parse shared-page PE");
    let mut mapped_shared =
        MappedPe64Image::map_from_pe(&shared_page, &pe_shared, None).expect("map shared-page PE");
    mapped_shared
        .finalize_wx_protections(None)
        .expect("finalize W^X");
    let err = mapped_shared
        .writable_section_mut_slice(0x1000, 16)
        .expect_err("overridden RX page must reject writable_section_mut_slice");
    assert_eq!(err.kind(), ErrorKind::PolicyViolation);
    assert_eq!(
        PageProtection::from_section_characteristics(0xE000_0020),
        PageProtection::ExecuteRead
    );

    // 4. bind_and_prepare_pe64 rejects huge static TLS zero-fill (> 64 MiB) without OOM.
    let mut tls_pe = build_realistic_boot_pe64();
    // `.tls` raw data is at file offset 0x2000; `SizeOfZeroFill` is at +0x20.
    write_u32(&mut tls_pe, 0x2020, u32::MAX);
    let bind_err = match bind_and_prepare_pe64(
        &tls_pe,
        RuntimeBindConfig::default(),
        make_recorder("entry850-tls-oom"),
    ) {
        Ok(_) => panic!("4 GiB static TLS zero-fill must be rejected"),
        Err(err) => err,
    };
    assert_eq!(bind_err.kind(), ErrorKind::ParseError);

    // 5. find_guest_module does not match empty-named guest record on "\\" or "/".
    let empty_rec = Arc::new(GuestModuleExportRecord {
        base_addr: 0x7000_1000,
        image_size: 0x1000,
        module_name: String::new(),
        exports: None,
    });
    assert!(find_guest_module(&[Arc::clone(&empty_rec)], "\\").is_none());
    assert!(find_guest_module(&[empty_rec], "/").is_none());

    // 6. ModuleLifecycleRegistry rejects base_addr == 0 and bounds deep dependency chains.
    let mut reg = ModuleLifecycleRegistry::new();
    let zero_err = reg
        .load_library(
            "zero.dll",
            |_| {
                Some(ModuleImageSpec {
                    base_addr: 0,
                    image_size: 0x1000,
                    module_name: "zero.dll".to_owned(),
                    guest_path: "zero.dll".to_owned(),
                    is_primary_exe: false,
                    is_dll: true,
                    dont_resolve: false,
                    imports: Vec::new(),
                    exports: None,
                    pdata: Vec::new(),
                })
            },
            |_, _, _| true,
        )
        .expect_err("base_addr == 0 must be rejected");
    assert_eq!(zero_err, ModuleLifecycleError::InvalidHandle);

    let deep_err = reg
        .load_library(
            "chain_0.dll",
            |name| {
                let idx_str = name.trim_start_matches("chain_").trim_end_matches(".dll");
                let idx: usize = idx_str.parse().ok()?;
                Some(ModuleImageSpec {
                    base_addr: 0x1_0000_0000 + ((idx as u64 + 1) * 0x1_0000),
                    image_size: 0x1_0000,
                    module_name: format!("chain_{idx}.dll"),
                    guest_path: format!("chain_{idx}.dll"),
                    is_primary_exe: false,
                    is_dll: true,
                    dont_resolve: false,
                    imports: vec![format!("chain_{}.dll", idx + 1)],
                    exports: None,
                    pdata: Vec::new(),
                })
            },
            |_, _, _| true,
        )
        .expect_err("chain deeper than MAX_MODULE_IMPORT_DEPTH must fail cleanly");
    assert!(matches!(
        deep_err,
        ModuleLifecycleError::DllInitFailed { .. }
    ));
    assert_eq!(
        reg.loaded_count(),
        0,
        "failed deep load must roll back cleanly"
    );
    const { assert!(MAX_MODULE_IMPORT_DEPTH >= 64) };
}

#[test]
fn regression_tls_slots_plugin_loader_and_diagnostics_hardening() {
    // 1. PerThreadStaticTls try_ensure + release lifecycle.
    let tls = PerThreadStaticTls::new(vec![0x11, 0x22, 0x33, 0x44], 60);
    let slot_va = tls
        .try_ensure_current_thread_slot()
        .expect("allocate current thread slot");
    assert_ne!(slot_va, 0);
    assert_eq!(tls.slot_count(), 1);
    assert!(tls
        .write_current_thread_u64(0, 0xAABB_CCDD_1122_3344)
        .is_ok());
    assert!(tls.write_current_thread_u64(usize::MAX - 2, 1).is_err());
    assert!(tls.release_current_thread_slot());
    assert_eq!(tls.slot_count(), 0);
    assert!(!tls.release_current_thread_slot());
    const { assert!(MAX_STATIC_TLS_THREAD_SLOTS >= 1024) };

    // 2. PluginRegistry::load_discovered blocks disallowed capabilities, outside-root, and empty libs.
    let dir = TempDir::new("plugin_sandbox");
    let plug_dir = dir.path().join("plug_a");
    let outside_dir = dir.path().join("outside");
    fs::create_dir_all(&plug_dir).unwrap();
    fs::create_dir_all(&outside_dir).unwrap();
    let outside_lib = outside_dir.join("escape.dll");
    fs::write(&outside_lib, [0x90u8; 64]).unwrap();

    // Manifest with Windows drive-relative entry_library (`C:evil.dll`) must be rejected by discover_manifests.
    fs::write(
        plug_dir.join(PLUGIN_MANIFEST_FILE_NAME),
        r#"{"id":"drive-esc","name":"DriveEsc","version":"1.0","abi_version":1,"entry_library":"C:evil.dll","capabilities":["overlay"]}"#,
    )
    .unwrap();
    let disc = discover_manifests(dir.path(), &AbiPluginPolicy::opt_in_default())
        .expect("discover_manifests succeeds");
    assert!(disc.discovered.is_empty());
    assert!(disc.rejected.iter().any(|r| matches!(
        r.reason,
        ManifestRejectionReason::OutsidePluginsRoot | ManifestRejectionReason::InvalidManifest(_)
    )));

    // Direct load_discovered with crafted DiscoveredPlugin pointing outside plugin_dir must fail.
    let mut reg = PluginRegistry::with_host_services(AlHostServices::default());
    let crafted = DiscoveredPlugin {
        dir_name: "plug_a".to_owned(),
        plugin_dir: plug_dir.clone(),
        library_path: outside_lib,
        library_bytes: 64,
        manifest: PluginManifest {
            id: "crafted-escape".to_owned(),
            name: "Crafted".to_owned(),
            version: "1.0.0".to_owned(),
            abi_version: 1,
            entry_library: "escape.dll".to_owned(),
            capabilities: AlPluginCapabilities::OVERLAY,
            sha256: None,
            enabled: true,
        },
    };
    let policy = AbiPluginPolicy::opt_in_default()
        .with_allowed_capabilities(AlPluginCapabilities::TELEMETRY);
    assert!(
        reg.load_discovered(&crafted, &policy).is_err(),
        "disallowed capability must be rejected before touching library"
    );
    let allow_all = AbiPluginPolicy::opt_in_default();
    assert!(
        reg.load_discovered(&crafted, &allow_all).is_err(),
        "library outside plugin_dir must be rejected before dlopen/LoadLibraryW"
    );

    // 3. Diagnostics multi-delimiter secret redaction & CLI validation hardening.
    let multi = "ok=1\nAPI_KEY=supersecret99\tfoo=2&AUTH_TOKEN=tok42;PASSWORD=pw77";
    let redacted = redact_and_sanitize_diagnostic(multi);
    assert!(!redacted.contains("supersecret99"));
    assert!(!redacted.contains("tok42"));
    assert!(!redacted.contains("pw77"));
    assert!(redacted.contains("API_KEY=[REDACTED]"));
    assert!(redacted.contains("AUTH_TOKEN=[REDACTED]"));
    assert!(redacted.contains("PASSWORD=[REDACTED]"));

    assert!(validate_cli_path("--exec", "  --sneaky").is_err());
    assert!(validate_plugin_id_arg(".").is_err());
    assert!(validate_plugin_id_arg("foo:bar").is_err());
    assert_eq!(validate_plugin_id_arg("valid_id-1").unwrap(), "valid_id-1");
}

// ============================================================================
// 4x 1,000-Case Deterministic Fuzz Harnesses
// ============================================================================

#[test]
fn fuzz_1000_seh_unwind_and_dispatch_tables() {
    let mut rng = SplitMix64::new(0x8500_0001_5E40_F001);
    let disp = SehDispatcher::new();

    for case in 0..1_000usize {
        let base = if case % 11 == 0 {
            u64::MAX - u64::from(rng.next_u8())
        } else {
            0x0000_0001_4000_0000u64.wrapping_add(u64::from(rng.next_u32() & 0x0FFF_F000))
        };

        // 1. Fuzz SehUnwindTable::register + lookup_function_entry
        let entry_count = rng.next_usize(12);
        let mut funcs = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            let b = rng.next_u32() & 0xFFFF;
            let e = b.wrapping_add(rng.next_u32() & 0x0FFF);
            let u = rng.next_u32() & 0xFFFF;
            funcs.push(RuntimeFunction {
                begin_rva: b,
                end_rva: e,
                unwind_info_rva: u,
            });
        }
        if let Ok(tbl) = SehUnwindTable::register(base, &funcs, None) {
            let probe_pc = base.wrapping_add(u64::from(rng.next_u32() & 0xFFFF));
            let _ = tbl.lookup_function_entry(probe_pc);
        }

        // 2. Fuzz FunctionTableRegistry + virtual_unwind_step + unwind_stack_trace
        let mut reg = FunctionTableRegistry::new();
        let img_base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_00A0_0000u64;
        let mut raw_mem = GuestMemoryMap::new();
        raw_mem.map_region(img_base, 0x4000);
        raw_mem.map_region(stack_base, 0x2000);

        // Randomize UNWIND_INFO bytes and stack words.
        let mut uw_bytes = [0u8; 64];
        rng.fill_bytes(&mut uw_bytes);
        let valid_flags = [
            UNW_FLAG_NHANDLER,
            UNW_FLAG_EHANDLER,
            UNW_FLAG_UHANDLER,
            UNW_FLAG_CHAININFO,
        ];
        let valid_ops = [
            UWOP_PUSH_NONVOL,
            UWOP_ALLOC_LARGE,
            UWOP_ALLOC_SMALL,
            UWOP_SET_FPREG,
            UWOP_SAVE_NONVOL,
            UWOP_SAVE_XMM128,
            UWOP_PUSH_MACHFRAME,
        ];
        if case % 2 == 0 {
            let fl = valid_flags[rng.next_usize(valid_flags.len())];
            uw_bytes[0] = 1 | (fl << 3);
            uw_bytes[1] = rng.next_u8() & 0x3F;
            uw_bytes[2] = (rng.next_u8() % 6) + 1;
            uw_bytes[3] = rng.next_u8() & 0x7F;
            for slot in 0..usize::from(uw_bytes[2]) {
                let off = 4 + slot * 2;
                if off + 1 < uw_bytes.len() {
                    uw_bytes[off] = rng.next_u8() & 0x3F;
                    let op = valid_ops[rng.next_usize(valid_ops.len())];
                    uw_bytes[off + 1] = (op & 0x0F) | ((rng.next_u8() & 0x0F) << 4);
                }
            }
        }
        let _ = raw_mem.write_bytes(img_base + 0x2000, &uw_bytes);

        let rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1200,
            unwind_info_rva: if case % 7 == 0 { 0x2001 } else { 0x2000 },
        };
        let _ = reg.register_image_table(img_base, 0x4000, &[rf]);
        let mut ctx = UnwindContext {
            rip: img_base + 0x1000 + u64::from(rng.next_u8()),
            rsp: stack_base + 0x400 + u64::from(rng.next_u8() & 0xF8),
            rbp: stack_base + 0x480,
            ..Default::default()
        };
        let _ = virtual_unwind_step(&raw_mem, img_base, rf, &mut ctx);
        let _ = unwind_stack_trace(&reg, &raw_mem, &ctx, 8);

        // 3. Fuzz SehDispatcher + CScopeTable + c_specific_handler_dispatch
        let scope_addr = img_base + 0x3000;
        let scope_count = if case % 5 == 0 {
            MAX_SCOPE_TABLE_ENTRIES.wrapping_add(rng.next_u32() & 0xFF)
        } else {
            rng.next_u32() % 6
        };
        let _ = raw_mem.write_u32(scope_addr, scope_count);
        for i in 0..6u32 {
            let off = scope_addr + 4 + u64::from(i) * 16;
            let b = 0x1000 + (rng.next_u32() & 0x7F);
            let e = b + (rng.next_u32() & 0xFF);
            let _ = raw_mem.write_u32(off, b);
            let _ = raw_mem.write_u32(off + 4, e);
            let _ = raw_mem.write_u32(off + 8, rng.next_u32() & 0x3FFF);
            let _ = raw_mem.write_u32(off + 12, rng.next_u32() & 0x3FFF);
        }
        let _ = CScopeTable::read_from_guest(&raw_mem, scope_addr);

        let mem = SafeGuestMemory::new(raw_mem);
        let exc = Win64ExceptionRecord::new(
            0xC000_0005,
            if case % 2 == 0 {
                0
            } else {
                EXCEPTION_UNWINDING
            },
            img_base + 0x1040,
            &[],
        );
        let mut dc = Win64DispatcherContext {
            control_pc: img_base + 0x1040,
            image_base: img_base,
            handler_data: scope_addr,
            target_ip: img_base + 0x1080,
            ..Default::default()
        };
        let _ = c_specific_handler_dispatch(
            &mem,
            &exc,
            stack_base + 0x400,
            &mut dc,
            |_, _, _, _| ScopeFilterOutcome::ContinueSearch,
            |_, _, _, _, _| ScopeTerminationOutcome::Completed,
        );

        let ctx_addr = stack_base + 0x800;
        let snap = CaptureContextSnapshot::from_unwind_context(ctx);
        let _ = disp.rtl_capture_context(&mem, ctx_addr, &snap);
        let _ = disp.rtl_unwind_ex_with_limit(
            &mem,
            stack_base + 0x600,
            img_base + 0x1090,
            0,
            42,
            ctx_addr,
            0,
            4,
            |_| ExceptionDisposition::ExceptionContinueSearch,
        );
        let _ = disp.rtl_add_function_table(&mem, MIN_VALID_GUEST_ADDR, 0, img_base);
        let _ = disp.rtl_delete_function_table(MIN_VALID_GUEST_ADDR);
        const { assert!(MAX_VALID_USER_ADDR > MIN_VALID_GUEST_ADDR) };
        assert_eq!(WIN64_CONTEXT_SIZE, 1232);
    }
}

#[test]
fn fuzz_1000_pe64_mapper_binder_forwarder_lifecycle() {
    let mut rng = SplitMix64::new(0x8500_0002_B1D0_F002);
    let seed_pe = build_realistic_boot_pe64();
    let hle = StubHleLookup::new();
    let synth_fwds = build_synthetic_hle_forward_dirs();

    for case in 0..1_000usize {
        // 1. Mutated PE64 -> parse -> map_from_pe -> finalize_wx -> writable_section_mut_slice
        let mutated = if case % 4 == 0 {
            let len = rng.next_usize(1024);
            let mut raw = vec![0u8; len];
            rng.fill_bytes(&mut raw);
            raw
        } else {
            rng.mutate_bytes(&seed_pe)
        };
        if let Ok(pe) = Pe64Image::parse(&mutated) {
            if pe.optional.size_of_image <= 4 * 1024 * 1024 {
                if let Ok(mut mapped) = MappedPe64Image::map_from_pe(&mutated, &pe, None) {
                    let _ = mapped.finalize_wx_protections(None);
                    let rva = rng.next_u32() & 0xFFFF;
                    let len = rng.next_usize(256);
                    let _ = mapped.writable_section_mut_slice(rva, len);
                }
            }
        }

        // Exercise bind_and_prepare_pe64 on a subset of mutated PE64s (keeps runtime fast).
        if case % 10 == 0 {
            let mut tls_mut = seed_pe.clone();
            if case % 20 == 0 {
                let off = 0x2000 + rng.next_usize(0x40);
                tls_mut[off] ^= rng.next_u8();
            } else {
                let _ = IMAGE_DIRECTORY_ENTRY_TLS;
                tls_mut = rng.mutate_bytes(&seed_pe);
            }
            let _ = bind_and_prepare_pe64(
                &tls_mut,
                RuntimeBindConfig::default(),
                make_recorder("entry850-pe-fuzz"),
            );
        }

        // 2. ExecutableThunkArena edge sizes
        let req = match case % 5 {
            0 => usize::MAX,
            1 => MAX_THUNK_ARENA_SIZE + 1,
            2 => 0,
            _ => 4096,
        };
        if let Ok(mut arena) = ExecutableThunkArena::new(req) {
            let _ = arena.emit_stub(&[0xC3]);
            let _ = arena.finalize_rx();
            assert!(arena.emit_stub(&[0xC3]).is_err());
        }

        // 3. Export forwarder random graph (with cycles, ordinals, empty names)
        let mod_count = 1 + rng.next_usize(4);
        let mut guests = Vec::with_capacity(mod_count);
        for m in 0..mod_count {
            let next_m = rng.next_usize(mod_count + 1);
            let target = match rng.next_usize(4) {
                0 => ExportTarget::LocalRva(rng.next_u32() & 0x3FFF),
                1 => ExportTarget::Forwarded {
                    dll: format!("mod_{next_m}.dll"),
                    symbol: ForwardedSymbol::Name("Fn".to_owned()),
                },
                2 => ExportTarget::Forwarded {
                    dll: "kernel32.dll".to_owned(),
                    symbol: ForwardedSymbol::Name("EnterCriticalSection".to_owned()),
                },
                _ => ExportTarget::Forwarded {
                    dll: format!("mod_{next_m}.dll"),
                    symbol: ForwardedSymbol::Ordinal((rng.next_u32() % 4) as u16),
                },
            };
            guests.push(Arc::new(GuestModuleExportRecord {
                base_addr: 0x7000_0000 + (m as u64) * 0x10_0000,
                image_size: 0x4000,
                module_name: if case % 13 == 0 && m == 0 {
                    String::new()
                } else {
                    format!("mod_{m}.dll")
                },
                exports: Some(ExportDirectory {
                    characteristics: 0,
                    time_date_stamp: 0,
                    major_version: 0,
                    minor_version: 0,
                    dll_name: format!("mod_{m}.dll"),
                    ordinal_base: 1,
                    number_of_functions: 1,
                    number_of_names: 1,
                    entries: vec![ExportEntry {
                        ordinal: 1,
                        name: Some("Fn".to_owned()),
                        aliases: Vec::new(),
                        target,
                    }],
                }),
            }));
        }
        let _ = resolve_runtime_export_detailed(
            ExportLookupStart::Guest(&guests[0]),
            &ForwardedSymbol::Name("Fn".to_owned()),
            &guests,
            &synth_fwds,
            &hle,
        );
        let _ = find_guest_module(&guests, &rng.ascii_string(24));

        // 4. ModuleLifecycleRegistry random cyclic/failing/diamond graphs
        let mut lc = ModuleLifecycleRegistry::new();
        let query = rng.ascii_string(32);
        let _ = normalize_module_query(&query);
        let n_nodes = 1 + rng.next_usize(5);
        let mut specs: BTreeMap<String, ModuleImageSpec> = BTreeMap::new();
        for i in 0..n_nodes {
            let mut imps = Vec::new();
            let imp_n = rng.next_usize(3);
            for _ in 0..imp_n {
                imps.push(format!("dll_{}.dll", rng.next_usize(n_nodes + 1)));
            }
            specs.insert(
                format!("dll_{i}.dll"),
                ModuleImageSpec {
                    base_addr: if case % 17 == 0 && i == 0 {
                        0
                    } else {
                        0x2_0000_0000 + ((i as u64) + 1) * 0x1_0000
                    },
                    image_size: 0x1_0000,
                    module_name: format!("dll_{i}.dll"),
                    guest_path: format!("C:\\app\\dll_{i}.dll"),
                    is_primary_exe: false,
                    is_dll: true,
                    dont_resolve: false,
                    imports: imps,
                    exports: None,
                    pdata: vec![RuntimeFunction {
                        begin_rva: 0x1000,
                        end_rva: 0x1080,
                        unwind_info_rva: 0x2000,
                    }],
                },
            );
        }
        let fail_attach = case % 3 == 0;
        let load_res = lc.load_library(
            "dll_0.dll",
            |name| specs.get(&name.to_ascii_lowercase()).cloned(),
            |_, _, _| !fail_attach,
        );
        if let Ok(base) = load_res {
            let _ = lc.free_library(base, |_, _, _| {});
        }
        lc.detach_all(|_, _, _| {});
    }
}

#[test]
fn fuzz_1000_guest_tls_and_plugin_host_loader() {
    let mut rng = SplitMix64::new(0x8500_0003_7150_F003);
    let sandbox = TempDir::new("fuzz_plugins");

    for case in 0..1_000usize {
        // 1. PerThreadStaticTls with arbitrary template sizes, zero-fills, offsets, and release
        let tmpl_len = rng.next_usize(128);
        let mut tmpl = vec![0u8; tmpl_len];
        rng.fill_bytes(&mut tmpl);
        let zf = if case % 9 == 0 {
            u32::MAX
        } else {
            rng.next_u32() & 0x3FF
        };
        let tls = PerThreadStaticTls::new(tmpl, zf);
        if zf <= 0x3FF {
            let va = tls
                .try_ensure_current_thread_slot()
                .expect("slot allocates cleanly");
            assert_ne!(va, 0);
            let off = match case % 4 {
                0 => usize::MAX,
                1 => usize::MAX - 4,
                2 => 0,
                _ => rng.next_usize(2048),
            };
            let _ = tls.write_current_thread_u64(off, rng.next_u64());
            let _ = tls.snapshot_current_thread_slot();
            assert!(tls.release_current_thread_slot());
            assert_eq!(tls.slot_count(), 0);
        }

        // 2. PluginHost disabled-by-default invariants + RuntimeHostOptions
        let raw_dir = rng.ascii_string(24);
        let opts = RuntimeHostOptions {
            enable_plugins: false,
            plugins_dir: Some(PathBuf::from(&raw_dir)),
            prewarm_manifest: None,
            prewarm_save_on_shutdown: false,
        };
        let cfg = opts.to_plugin_config();
        assert!(!cfg.is_enabled());
        assert!(!cfg.auto_load_dynamic);
        let mut host = PluginHost::new(PluginHostConfig::disabled());
        assert!(host.scan().is_err());

        // 3. PluginManifest::parse_str + discover_manifests / load_discovered on fuzzed manifests
        let fuzz_json = if case % 3 == 0 {
            rng.ascii_string(96)
        } else {
            let entry_lib = match case % 5 {
                0 => "../escape.dll".to_owned(),
                1 => "C:drive_rel.dll".to_owned(),
                2 => "bad\0name.dll".to_owned(),
                3 => "/etc/passwd".to_owned(),
                _ => format!("lib_{}.dll", rng.next_u8()),
            };
            format!(
                r#"{{"id":"p{}","name":"P","version":"1.0","abi_version":{},"entry_library":"{}","capabilities":["overlay"]}}"#,
                case,
                rng.next_u8() % 3,
                entry_lib.replace('\0', "\\u0000")
            )
        };
        let _ = PluginManifest::parse_str(&fuzz_json);

        // Run real filesystem discover_manifests on a bounded rotating set of 32 subdirectories
        // so 1,000 iterations stay fast while exercising real path/containment checks.
        if case < 32 {
            let pdir = sandbox.path().join(format!("sub_{case}"));
            let _ = fs::create_dir_all(&pdir);
            let _ = fs::write(pdir.join(PLUGIN_MANIFEST_FILE_NAME), fuzz_json.as_bytes());
            let _ = discover_manifests(sandbox.path(), &AbiPluginPolicy::opt_in_default());
        }
    }

    // Final disabled discovery must never touch disk or error.
    let disabled = discover_manifests(sandbox.path(), &AbiPluginPolicy::disabled())
        .expect("disabled discovery succeeds");
    assert!(!disabled.enabled);
    assert!(disabled.discovered.is_empty());
}

#[test]
fn fuzz_1000_diagnostics_and_frame_pacer() {
    let mut rng = SplitMix64::new(0x8500_0004_D1A6_F004);
    let mut pacer = FramePacer::with_max_history(FramePaceTarget::Fps60, 64);

    for case in 0..1_000usize {
        // 1. Fuzz pe_arch_diagnostic with arbitrary headers/lengths
        let len = rng.next_usize(160);
        let mut bytes = vec![0u8; len];
        rng.fill_bytes(&mut bytes);
        if len >= 64 && case % 2 == 0 {
            bytes[0..2].copy_from_slice(&IMAGE_DOS_SIGNATURE.to_le_bytes());
            let nt_off = (rng.next_u32() & 0x7F).max(0x40);
            bytes[0x3C..0x40].copy_from_slice(&nt_off.to_le_bytes());
        }
        let _ = pe_arch_diagnostic(&bytes);

        // 2. Fuzz GuestFaultDiagnostic text + JSON serialization and secret redaction
        let s1 = rng.ascii_string(48);
        let secret = format!("sEcReT_{}", rng.next_u32());
        let sep = match case % 4 {
            0 => "\n",
            1 => "\t",
            2 => "&",
            _ => ";",
        };
        let hint = format!("{s1}{sep}API_TOKEN={secret}{sep}ok=1");
        let redacted = redact_and_sanitize_diagnostic(&hint);
        assert!(
            !redacted.contains(&secret),
            "secret leaked across separator {sep:?}: {redacted}"
        );

        let diag = GuestFaultDiagnostic {
            exception_code: rng.next_u32(),
            exception_name: win64_exception_name(rng.next_u32()).to_owned(),
            signal_name: Some(linux_signal_name(rng.next_u8() as i32).to_owned()),
            access_kind: access_kind_label(rng.next_u64() % 10).map(str::to_owned),
            module_name: Some(s1.clone()),
            module_base: Some(rng.next_u64()),
            module_rva: Some(rng.next_u64()),
            pdata_function: (case % 2 == 0).then(|| PdataFunctionRange {
                begin_rva: rng.next_u32(),
                end_rva: rng.next_u32(),
                unwind_info_rva: rng.next_u32(),
            }),
            rip: rng.next_u64(),
            rsp: Some(rng.next_u64()),
            rbp: Some(rng.next_u64()),
            fault_addr: Some(rng.next_u64()),
            thread_id: Some(rng.next_u32()),
            delay_load_hint: Some(hint),
        };
        let text = diag.format_text();
        let json = diag.to_json();
        assert!(!text.contains(&secret));
        assert!(!json.contains(&secret));
        assert!(json.starts_with('{') && json.ends_with('}'));

        // 3. Fuzz MissingImportSummary & CLI validators
        let raw_imports = vec![
            format!("KERNEL32.dll!{}", rng.ascii_string(16)),
            format!("kernel32.dll!{}", rng.ascii_string(16)),
            rng.ascii_string(24),
        ];
        let summary = MissingImportSummary::from_raw_entries(&raw_imports)
            .with_delay_load_failures(&raw_imports);
        let _ = summary.format_compact();
        let _ = summary.format_text();
        let _ = dedupe_sorted_symbols(&raw_imports);

        let cli_s = rng.ascii_string(24);
        let _ = validate_cli_path("--exec", &cli_s);
        let _ = validate_plugin_id_arg(&cli_s);
        let _ = path_has_parent_traversal(Path::new(&cli_s));

        // 4. Fuzz FramePacer deterministically (zero sleeping)
        let target = match case % 5 {
            0 => FramePaceTarget::Fps30,
            1 => FramePaceTarget::Fps60,
            2 => FramePaceTarget::Fps120,
            3 => FramePaceTarget::CustomFps(0),
            _ => FramePaceTarget::CustomFps(rng.next_u32()),
        };
        if case % 50 == 0 {
            pacer.set_target(target);
            pacer.set_max_history_samples(rng.next_usize(128));
            pacer.set_hardware_paced(case % 100 == 0);
        }
        let dt = FramePacer::safe_monotonic_delta_ns(rng.next_u64(), rng.next_u64());
        let _ = pacer.adapt_spin_margin_from_wake(case % 2 == 0, dt);
        let frame_ns = match case % 6 {
            0 => 0,
            1 => 1,
            2 => u64::MAX,
            3 => 500_000_000, // modal stall (> 250 ms)
            _ => 4_000_000 + (rng.next_u64() % 30_000_000),
        };
        let sample = pacer.record_frame_delta_ns(
            frame_ns,
            rng.next_u64() % 20_000_000,
            rng.next_u64() % 5_000_000,
            rng.next_u64() % 2_000_000,
        );
        assert!(sample.frametime_ms.is_finite());
        assert!(pacer.spin_margin_ns() >= 400_000 && pacer.spin_margin_ns() <= 4_000_000);
        if case % 200 == 199 {
            pacer.reset();
            assert_eq!(pacer.frame_index(), 0);
        }
    }
}
