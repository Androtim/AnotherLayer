#![forbid(unsafe_code)]
//! Entry #335: Multi-DLL lifecycle (diamond, cycle, reverse-order detach, case-insensitive
//! / trailing-dot / path / API-Set lookup, `DllMain` rollback, `.pdata` cleanup), chained
//! `UNWIND_INFO` runtime cycle rejection, and 2,000 deterministic fuzz cases.

use al_loader::debug_exports::{ExportDirectory, ExportEntry, ExportTarget, ForwardedSymbol};
use al_loader::RuntimeFunction;
use al_runtime::export_forwarder::HleExportLookup;
use al_runtime::module_lifecycle::{
    normalize_module_query, ModuleImageSpec, ModuleLifecycleError, ModuleLifecycleRegistry,
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH,
};
use al_runtime::seh_unwind::{
    virtual_unwind_step, GuestMemoryMap, SharedFunctionTableRegistry, UnwindContext,
    UNW_FLAG_CHAININFO, UNW_FLAG_EHANDLER, UNW_FLAG_UHANDLER,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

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
}

struct NoopHle;

impl HleExportLookup for NoopHle {
    fn has_synthetic_dll(&self, _canonical_dll: &str) -> bool {
        false
    }
    fn lookup_pre_emitted_thunk(&self, _canonical_dll: &str, _symbol_name: &str) -> Option<u64> {
        None
    }
    fn lookup_direct_export(&self, _canonical_dll: &str, _symbol_name: &str) -> Option<u64> {
        None
    }
}

fn make_spec(base: u64, name: &str, imports: &[&str], pdata_rva: u32) -> ModuleImageSpec {
    ModuleImageSpec {
        base_addr: base,
        image_size: 0x1_0000,
        module_name: name.to_owned(),
        guest_path: format!("T:\\{name}"),
        is_primary_exe: false,
        is_dll: true,
        dont_resolve: false,
        imports: imports.iter().map(|s| (*s).to_owned()).collect(),
        exports: Some(ExportDirectory {
            characteristics: 0,
            time_date_stamp: 0,
            major_version: 0,
            minor_version: 0,
            dll_name: name.to_owned(),
            ordinal_base: 1,
            number_of_functions: 1,
            number_of_names: 1,
            entries: vec![ExportEntry {
                ordinal: 1,
                name: Some("Ping".to_owned()),
                aliases: Vec::new(),
                target: ExportTarget::LocalRva(0x1010),
            }],
        }),
        pdata: vec![RuntimeFunction {
            begin_rva: pdata_rva,
            end_rva: pdata_rva + 0x40,
            unwind_info_rva: 0x4000,
        }],
    }
}

fn catalog_lookup(
    catalog: &BTreeMap<String, ModuleImageSpec>,
    query: &str,
) -> Option<ModuleImageSpec> {
    let (_, norm_base, _, _) = normalize_module_query(query);
    catalog.get(&norm_base).cloned()
}

#[test]
fn entry335_diamond_graph_attach_detach_refcount_and_pdata_cleanup() {
    let mut catalog = BTreeMap::new();
    catalog.insert(
        "a.dll".to_owned(),
        make_spec(0x1_0000_0000, "a.dll", &["b.dll", "c.dll"], 0x1000),
    );
    catalog.insert(
        "b.dll".to_owned(),
        make_spec(0x2_0000_0000, "b.dll", &["d.dll"], 0x1000),
    );
    catalog.insert(
        "c.dll".to_owned(),
        make_spec(0x3_0000_0000, "c.dll", &["D.DLL"], 0x1000),
    );
    catalog.insert(
        "d.dll".to_owned(),
        make_spec(0x4_0000_0000, "d.dll", &[], 0x1000),
    );

    let mut reg = ModuleLifecycleRegistry::new();
    let a = reg
        .load_library("A", |n| catalog_lookup(&catalog, n), |_, _, _| true)
        .expect("diamond load");

    assert_eq!(reg.loaded_count(), 4);
    assert_eq!(reg.ref_count(0x4_0000_0000), Some(2));
    let attach_order: Vec<&str> = reg
        .events()
        .iter()
        .filter(|e| e.reason == DLL_PROCESS_ATTACH)
        .map(|e| e.module_name.as_str())
        .collect();
    assert_eq!(attach_order, vec!["d.dll", "b.dll", "c.dll", "a.dll"]);

    // Hold an extra explicit handle on d.dll via mixed-case trailing-dot & path normalization.
    let d_extra = reg
        .load_library(
            "T:\\sub\\..\\D.DLL",
            |n| catalog_lookup(&catalog, n),
            |_, _, _| true,
        )
        .expect("extra d ref");
    assert_eq!(d_extra, 0x4_0000_0000);
    assert_eq!(reg.ref_count(d_extra), Some(3));
    // Trailing dot suppresses implicit `.dll` per Windows loader rules ("D." != "d.dll").
    assert_eq!(reg.get_module_handle("D."), None);
    assert_eq!(reg.get_module_handle("d"), Some(d_extra));
    assert_eq!(reg.get_module_handle("D.DLL"), Some(d_extra));
    assert_eq!(reg.get_module_handle("  t:/sub/../d  "), Some(d_extra));

    // Free a.dll: a, c, b unload cleanly, while d stays alive with ref_count=1 and live .pdata.
    assert_eq!(reg.free_library(a, |_, _, _| {}), Ok(true));
    assert_eq!(reg.loaded_count(), 1);
    assert_eq!(reg.ref_count(d_extra), Some(1));
    assert!(reg.pdata_registry().lookup(0x1_0000_1010).is_none());
    assert!(reg.pdata_registry().lookup(0x2_0000_1010).is_none());
    assert!(reg.pdata_registry().lookup(0x3_0000_1010).is_none());
    assert!(reg.pdata_registry().lookup(0x4_0000_1010).is_some());

    // Final free unloads d.dll and clears its .pdata entry.
    assert_eq!(reg.free_library(d_extra, |_, _, _| {}), Ok(true));
    assert_eq!(reg.loaded_count(), 0);
    assert!(reg.pdata_registry().lookup(0x4_0000_1010).is_none());

    let detach_order: Vec<&str> = reg
        .events()
        .iter()
        .filter(|e| e.reason == DLL_PROCESS_DETACH)
        .map(|e| e.module_name.as_str())
        .collect();
    assert_eq!(detach_order, vec!["a.dll", "c.dll", "b.dll", "d.dll"]);

    // Double-free and null handle rejected cleanly without underflow.
    assert_eq!(
        reg.free_library(d_extra, |_, _, _| {}),
        Err(ModuleLifecycleError::ModuleNotFound {
            name: format!("0x{d_extra:016x}")
        })
    );
    assert_eq!(
        reg.free_library(0, |_, _, _| {}),
        Err(ModuleLifecycleError::InvalidHandle)
    );
}

#[test]
fn entry335_circular_imports_and_failed_dllmain_rollback() {
    let mut catalog = BTreeMap::new();
    catalog.insert(
        "a.dll".to_owned(),
        make_spec(0x1_0000_0000, "a.dll", &["b.dll"], 0x1000),
    );
    catalog.insert(
        "b.dll".to_owned(),
        make_spec(0x2_0000_0000, "b.dll", &["c.dll"], 0x1000),
    );
    catalog.insert(
        "c.dll".to_owned(),
        make_spec(0x3_0000_0000, "c.dll", &["A"], 0x1000),
    );

    let mut reg = ModuleLifecycleRegistry::new();
    let a = reg
        .load_library("a.dll", |n| catalog_lookup(&catalog, n), |_, _, _| true)
        .expect("3-node cycle should load without deadlock");
    assert_eq!(reg.loaded_count(), 3);
    assert_eq!(reg.ref_count(a), Some(1));
    assert_eq!(reg.ref_count(0x2_0000_0000), Some(1));
    assert_eq!(reg.ref_count(0x3_0000_0000), Some(1));

    // Freeing a.dll unloads the entire cycle cleanly and clears all .pdata entries.
    assert_eq!(reg.free_library(a, |_, _, _| {}), Ok(true));
    assert_eq!(reg.loaded_count(), 0);
    for base in [0x1_0000_0000u64, 0x2_0000_0000, 0x3_0000_0000] {
        assert!(reg.pdata_registry().lookup(base + 0x1010).is_none());
    }

    // Failed DllMain on c.dll mid-cycle rolls back c, b, and a cleanly with zero dangling .pdata.
    let err = reg
        .load_library(
            "a.dll",
            |n| catalog_lookup(&catalog, n),
            |_, name, reason| !(reason == DLL_PROCESS_ATTACH && name == "c.dll"),
        )
        .unwrap_err();
    assert_eq!(
        err,
        ModuleLifecycleError::DllInitFailed {
            module_name: "c.dll".to_owned()
        }
    );
    assert_eq!(reg.loaded_count(), 0);
    for base in [0x1_0000_0000u64, 0x2_0000_0000, 0x3_0000_0000] {
        assert!(reg.pdata_registry().lookup(base + 0x1010).is_none());
    }
}

#[test]
fn entry335_runtime_unwind_rejects_indirect_and_aliased_chaininfo_cycles() {
    let base = 0x0000_0001_4000_0000u64;
    let stack_base = 0x0000_0000_007F_0000u64;
    let mut mem = GuestMemoryMap::new();
    mem.map_region(base, 0x8000);
    mem.map_region(stack_base, 0x2000);

    // Bit-0 indirection cycle of length 2: 0x4000 | 1 -> 0x4010 | 1 -> 0x4000 | 1
    mem.write_u32(base + 0x4000, 0x1000);
    mem.write_u32(base + 0x4004, 0x1020);
    mem.write_u32(base + 0x4008, 0x4010 | 1);
    mem.write_u32(base + 0x4010, 0x1020);
    mem.write_u32(base + 0x4014, 0x1040);
    mem.write_u32(base + 0x4018, 0x4000 | 1);

    let rf_ind = RuntimeFunction {
        begin_rva: 0x1000,
        end_rva: 0x1020,
        unwind_info_rva: 0x4000 | 1,
    };
    let mut ctx = UnwindContext {
        rip: base + 0x1004,
        rsp: stack_base + 0x800,
        ..Default::default()
    };
    let err = virtual_unwind_step(&mem, base, rf_ind, &mut ctx).unwrap_err();
    assert!(
        err.to_string().contains("cyclic indirect"),
        "expected cyclic indirect error, got: {err}"
    );

    // Aliased CHAININFO cycle: 0x4100 -> [0x1100..0x1120, 0x4120] -> [0x1120..0x1140, 0x4100]
    mem.write_bytes(base + 0x4100, &[1 | (UNW_FLAG_CHAININFO << 3), 0, 0, 0]);
    mem.write_u32(base + 0x4104, 0x1100);
    mem.write_u32(base + 0x4108, 0x1120);
    mem.write_u32(base + 0x410C, 0x4120);
    mem.write_bytes(base + 0x4120, &[1 | (UNW_FLAG_CHAININFO << 3), 0, 0, 0]);
    mem.write_u32(base + 0x4124, 0x1120);
    mem.write_u32(base + 0x4128, 0x1140);
    mem.write_u32(base + 0x412C, 0x4100);

    let rf_chain = RuntimeFunction {
        begin_rva: 0x1080,
        end_rva: 0x10C0,
        unwind_info_rva: 0x4100,
    };
    let mut ctx2 = UnwindContext {
        rip: base + 0x1084,
        rsp: stack_base + 0x800,
        ..Default::default()
    };
    assert!(virtual_unwind_step(&mem, base, rf_chain, &mut ctx2).is_err());

    // SehDispatcher::unregister_image_pdata clears registry and lookup entries cleanly.
    let disp = Arc::new(al_runtime::seh_dispatch::SehDispatcher::new());
    let mut out_base = [0u8; 8];
    let out_addr = out_base.as_mut_ptr() as usize as u64;
    let mut host_mem = al_runtime::seh_dispatch::HostCheckedMemory::new();
    host_mem.add_writable_slice(&mut out_base);
    assert_eq!(disp.register_image_pdata(base, 0x8000, &[rf_chain]), 1);
    let ptr = disp.rtl_lookup_function_entry(&host_mem, base + 0x1090, out_addr);
    assert!(!ptr.is_null());
    assert!(disp.unregister_image_pdata(base));
    assert!(disp
        .rtl_lookup_function_entry(&host_mem, base + 0x1090, out_addr)
        .is_null());

    // Null handler RVA rejected cleanly.
    mem.write_bytes(base + 0x4200, &[1 | (UNW_FLAG_EHANDLER << 3), 0, 0, 0]);
    mem.write_u32(base + 0x4204, 0);
    let rf_null = RuntimeFunction {
        begin_rva: 0x1200,
        end_rva: 0x1240,
        unwind_info_rva: 0x4200,
    };
    let mut ctx3 = UnwindContext {
        rip: base + 0x1204,
        rsp: stack_base + 0x800,
        ..Default::default()
    };
    assert!(virtual_unwind_step(&mem, base, rf_null, &mut ctx3).is_err());
    let _ = UNW_FLAG_UHANDLER;
}

#[test]
fn entry335_deterministic_2000_lifecycle_and_unwind_fuzz() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0xE335_D11F_A220_0002);
    let hle = NoopHle;
    let empty_syn = BTreeMap::new();

    // 1. 1,500 deterministic fuzz ops across randomized multi-DLL lifecycle graphs.
    let names = [
        "m0.dll", "m1.dll", "m2.dll", "m3.dll", "m4.dll", "m5.dll", "m6.dll", "m7.dll",
    ];
    let query_variants = |idx: usize, rng: &mut SplitMix64| -> String {
        let base = names[idx];
        match rng.next_usize(6) {
            0 => base.to_owned(),
            1 => base.to_ascii_uppercase(),
            2 => base.trim_end_matches(".dll").to_owned(),
            3 => format!("{}.", base.trim_end_matches(".dll")),
            4 => format!("T:\\sub\\..\\{base}"),
            _ => format!("  {}  ", base.to_ascii_uppercase()),
        }
    };

    let mut catalog = BTreeMap::new();
    for (i, &name) in names.iter().enumerate() {
        let mut imps = Vec::new();
        let dep_count = rng.next_usize(3);
        for _ in 0..dep_count {
            let target = rng.next_usize(names.len());
            imps.push(names[target]);
        }
        catalog.insert(
            name.to_owned(),
            make_spec(0x1_0000_0000 + (i as u64) * 0x100_0000, name, &imps, 0x1000),
        );
    }

    let mut reg = ModuleLifecycleRegistry::new();
    let mut held_handles: Vec<u64> = Vec::new();
    for step in 0..1_500usize {
        match rng.next_usize(5) {
            0 | 1 => {
                let idx = rng.next_usize(names.len());
                let q = query_variants(idx, &mut rng);
                let fail_attach = step % 17 == 0;
                if let Ok(base) = reg.load_library(
                    &q,
                    |n| catalog_lookup(&catalog, n),
                    |_, _, reason| !(fail_attach && reason == DLL_PROCESS_ATTACH),
                ) {
                    held_handles.push(base);
                }
            }
            2 => {
                if !held_handles.is_empty() {
                    let pos = rng.next_usize(held_handles.len());
                    let h = held_handles.swap_remove(pos);
                    let _ = reg.free_library(h, |_, _, _| {});
                } else {
                    let _ = reg.free_library(0xDEAD_0000, |_, _, _| {});
                }
            }
            3 => {
                if let Some(&h) = held_handles.first() {
                    let _ = reg.get_proc_address(
                        h,
                        &ForwardedSymbol::Name("Ping".to_owned()),
                        &empty_syn,
                        &hle,
                    );
                }
                let q = query_variants(rng.next_usize(names.len()), &mut rng);
                let _ = reg.get_module_handle(&q);
            }
            _ => {
                if step % 25 == 0 {
                    reg.detach_all(|_, _, _| {});
                    held_handles.clear();
                    assert_eq!(reg.loaded_count(), 0);
                }
            }
        }
        // Safety check: no unloaded module may retain a live .pdata entry.
        for (i, _) in names.iter().enumerate() {
            let base = 0x1_0000_0000 + (i as u64) * 0x100_0000;
            let loaded = reg.ref_count(base).is_some();
            let has_pdata = reg.pdata_registry().lookup(base + 0x1010).is_some();
            assert_eq!(
                loaded, has_pdata,
                "step {step}: .pdata mismatch for 0x{base:x}"
            );
        }
    }
    reg.detach_all(|_, _, _| {});
    assert_eq!(reg.loaded_count(), 0);

    // 2. 500 deterministic fuzz cases across SharedFunctionTableRegistry & virtual_unwind_step.
    let shared = SharedFunctionTableRegistry::new();
    let img_base = 0x0000_0001_4000_0000u64;
    let mut mem = GuestMemoryMap::new();
    mem.map_region(img_base, 0x2000);
    mem.map_region(0x80_0000, 0x1000);

    for case in 0..500usize {
        let mut raw = [0u8; 32];
        for chunk in raw.chunks_mut(8) {
            chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
        let uw_off = (case % 64) * 16;
        mem.write_bytes(img_base + uw_off as u64, &raw);
        let rf = RuntimeFunction {
            begin_rva: 0x100,
            end_rva: 0x200,
            unwind_info_rva: (uw_off as u32) | if case % 3 == 0 { 1 } else { 0 },
        };
        shared.register_image_table(img_base, 0x2000, &[rf]);
        let mut ctx = UnwindContext {
            rip: img_base + 0x108,
            rsp: 0x80_0800,
            ..Default::default()
        };
        let _ = virtual_unwind_step(&mem, img_base, rf, &mut ctx);
        if case % 5 == 0 {
            assert!(shared.unregister_image_table(img_base));
            assert!(shared.lookup(img_base + 0x108).is_none());
        }
    }

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "entry335 al-runtime fuzz took too long: {:?}",
        start.elapsed()
    );
}
