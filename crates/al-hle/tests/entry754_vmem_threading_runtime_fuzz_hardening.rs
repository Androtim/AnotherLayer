//! Entry #754 (M13): Core HLE OS kernel-emulation & security-boundary fuzz hardening.
//!
//! 3x 1,000-case deterministic `SplitMix64` fuzz harnesses (3,000 total structured + mutated cases,
//! zero external crates) covering:
//! 1. `vmem.rs`: W^X enforcement, section-aliasing bypass defense, checked address/size arithmetic,
//!    OOM caps, placeholder split/replace/coalesce, and heap slab integrity.
//! 2. `threading.rs`: sync/handle lifecycle, `MAXIMUM_WAIT_OBJECTS` bounds, `Instant` timeout
//!    overflow protection, O(1) semaphore release, fiber ownership preservation, NUL-safe thread
//!    names, and stale/invalid handle resilience.
//! 3. `runtime.rs`: `XMemAlloc` alignment/VA overflow protection, defense-in-depth VFS path-escape
//!    sanitization, dispatch payload/handle bounds, and `dispatch` / `dispatch_shared` robustness.

use al_core::{ErrorKind, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::runtime::{
    validate_sandbox_guest_path, HleCallArgs, HleCallOutcome, HleCallValue, HleDispatchTable,
    HleRuntimeConfig, HleRuntimeContext, MAX_DISPATCH_RANDOM_BYTES, MAX_XASYNC_PAYLOAD_BYTES,
    MAX_XMEM_ALIGNMENT,
};
use al_hle::threading::{
    ThreadingRuntime, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CREATE_WAITABLE_TIMER_MANUAL_RESET,
    INIT_ONCE_ASYNC, INIT_ONCE_CHECK_ONLY, INIT_ONCE_INIT_FAILED, MAXIMUM_WAIT_OBJECTS,
    MAX_THREAD_DESCRIPTION_BYTES, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use al_hle::vfs::{SeekOrigin, VfsHandle, MAX_VFS_PATH_LEN};
use al_hle::vmem::{
    FileMappingHandle, GuestMemoryFault, GuestVmemManager, HeapHandle, MemAddressRequirements,
    MemExtendedParameter, GUEST_ALLOC_GRANULARITY, GUEST_PAGE_SIZE, HEAP_CREATE_ENABLE_EXECUTE,
    HEAP_ZERO_MEMORY, MAX_FILE_MAPPING_BYTES, MAX_HEAP_SLAB_BYTES, MAX_VIRTUAL_ALLOC_BYTES,
    MEM_COMMIT, MEM_DECOMMIT, MEM_FREE, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_EXECUTE, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY,
    PAGE_READWRITE, SEC_COMMIT, SEC_RESERVE,
};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

fn test_recorder(name: &str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        name,
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

#[test]
fn entry754_vmem_1000_case_wx_alloc_protect_mapping_heap_fuzz_hardening() {
    let vm = GuestVmemManager::new();
    let base_regions = vm.stats().active_regions;

    // --- Targeted regression checks ---
    // 1. OOM-bomb size caps on VirtualAlloc, HeapCreate, HeapAlloc, HeapReAlloc, CreateFileMapping2.
    assert_eq!(
        vm.virtual_alloc(
            None,
            MAX_VIRTUAL_ALLOC_BYTES + GUEST_PAGE_SIZE,
            MEM_RESERVE,
            PAGE_NOACCESS
        )
        .unwrap_err()
        .kind(),
        ErrorKind::BudgetExhausted
    );
    assert_eq!(
        vm.heap_create(0, MAX_HEAP_SLAB_BYTES + GUEST_ALLOC_GRANULARITY, 0)
            .unwrap_err()
            .kind(),
        ErrorKind::BudgetExhausted
    );
    let proc_heap = vm.get_process_heap();
    assert_eq!(
        vm.heap_alloc(proc_heap, 0, MAX_HEAP_SLAB_BYTES + 16)
            .unwrap_err()
            .kind(),
        ErrorKind::BudgetExhausted
    );
    let small_ptr = vm.heap_alloc(proc_heap, HEAP_ZERO_MEMORY, 64).unwrap();
    assert_eq!(
        vm.heap_realloc(proc_heap, 0, small_ptr, MAX_HEAP_SLAB_BYTES + 16)
            .unwrap_err()
            .kind(),
        ErrorKind::BudgetExhausted
    );
    assert!(vm.heap_free(proc_heap, 0, small_ptr).unwrap());
    assert_eq!(
        vm.create_file_mapping2(PAGE_READWRITE | SEC_COMMIT, MAX_FILE_MAPPING_BYTES + 1, &[])
            .unwrap_err()
            .kind(),
        ErrorKind::BudgetExhausted
    );

    // 2. read_guest_bytes_fault_aware must validate address before allocating output buffer.
    let huge_read = vm.read_guest_bytes_fault_aware(0x0000_DEAD_BEEF_0000, usize::MAX / 2);
    assert!(matches!(
        huge_read,
        Err(GuestMemoryFault::InvalidAddress {
            is_write: false,
            ..
        })
    ));

    // 3. W^X aliasing defense across CreateFileMapping2 + MapViewOfFile3 + VirtualProtect.
    let rw_sec = vm
        .create_file_mapping2(PAGE_READWRITE | SEC_COMMIT, GUEST_ALLOC_GRANULARITY, &[])
        .unwrap();
    assert_eq!(
        vm.map_view_of_file3(rw_sec, None, 0, 0, 0, PAGE_EXECUTE_READ, &[])
            .unwrap_err()
            .kind(),
        ErrorKind::PolicyViolation
    );
    let rw_view = vm
        .map_view_of_file3(rw_sec, None, 0, 0, 0, PAGE_READWRITE, &[])
        .unwrap();
    // Cannot upgrade a writable section view to executable via VirtualProtect.
    assert_eq!(
        vm.virtual_protect(rw_view, GUEST_PAGE_SIZE, PAGE_EXECUTE_READ)
            .unwrap_err()
            .kind(),
        ErrorKind::PolicyViolation
    );
    // Cannot bypass UnmapViewOfFile by calling VirtualFree(MEM_RELEASE) on an active view.
    assert_eq!(
        vm.virtual_free(rw_view, 0, MEM_RELEASE).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    vm.unmap_view_of_file(rw_view, 0).unwrap();
    assert!(vm.close_file_mapping(rw_sec));

    // Read-only section cannot be upgraded to writable via VirtualProtect.
    let ro_sec = vm
        .create_file_mapping2(PAGE_READONLY | SEC_COMMIT, GUEST_ALLOC_GRANULARITY, &[])
        .unwrap();
    let ro_view = vm
        .map_view_of_file3(ro_sec, None, 0, 0, 0, PAGE_READONLY, &[])
        .unwrap();
    assert_eq!(
        vm.virtual_protect(ro_view, GUEST_PAGE_SIZE, PAGE_READWRITE)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    vm.unmap_view_of_file(ro_view, 0).unwrap();
    assert!(vm.close_file_mapping(ro_sec));

    // Executable section cannot be mapped writable or upgraded to writable.
    let rx_sec = vm
        .create_file_mapping2(PAGE_EXECUTE_READ | SEC_COMMIT, GUEST_ALLOC_GRANULARITY, &[])
        .unwrap();
    assert_eq!(
        vm.map_view_of_file3(rx_sec, None, 0, 0, 0, PAGE_READWRITE, &[])
            .unwrap_err()
            .kind(),
        ErrorKind::PolicyViolation
    );
    let rx_view = vm
        .map_view_of_file3(rx_sec, None, 0, 0, 0, PAGE_EXECUTE_READ, &[])
        .unwrap();
    assert_eq!(
        vm.virtual_protect(rx_view, GUEST_PAGE_SIZE, PAGE_READWRITE)
            .unwrap_err()
            .kind(),
        ErrorKind::PolicyViolation
    );
    vm.unmap_view_of_file(rx_view, 0).unwrap();
    assert!(vm.close_file_mapping(rx_sec));

    // 4. Unknown high protection bits, conflicting placeholder flags, misaligned placeholder,
    //    extreme alignment overflow, and partial view MEM_PRESERVE_PLACEHOLDER restore.
    assert_eq!(
        vm.virtual_alloc(None, GUEST_PAGE_SIZE, MEM_RESERVE | MEM_COMMIT, 0xFFFF_0004)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        vm.virtual_alloc2(
            None,
            GUEST_ALLOC_GRANULARITY,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER | MEM_REPLACE_PLACEHOLDER,
            PAGE_NOACCESS,
            &[],
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        vm.virtual_alloc2(
            None,
            GUEST_PAGE_SIZE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            &[],
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        vm.virtual_alloc2(
            None,
            GUEST_ALLOC_GRANULARITY,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
            &[MemExtendedParameter::AddressRequirements(
                MemAddressRequirements {
                    lowest_starting_address: 0,
                    highest_ending_address: 0,
                    alignment: 1u64 << 63,
                }
            )],
        )
        .unwrap_err()
        .kind(),
        ErrorKind::BudgetExhausted
    );

    let ph_partial = vm
        .virtual_alloc2(
            None,
            GUEST_ALLOC_GRANULARITY,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            &[],
        )
        .unwrap();
    let sec_small = vm
        .create_file_mapping2(PAGE_READWRITE | SEC_COMMIT, GUEST_PAGE_SIZE * 2, &[])
        .unwrap();
    let v_partial = vm
        .map_view_of_file3(
            sec_small,
            Some(ph_partial),
            0,
            GUEST_PAGE_SIZE,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            &[],
        )
        .unwrap();
    vm.unmap_view_of_file(v_partial, MEM_PRESERVE_PLACEHOLDER)
        .unwrap();
    let q_restored = vm.virtual_query(ph_partial + GUEST_PAGE_SIZE * 4).unwrap();
    assert_eq!(q_restored.allocation_base, ph_partial);
    assert_eq!(q_restored.state, MEM_RESERVE);
    vm.virtual_free(ph_partial, 0, MEM_RELEASE).unwrap();
    assert!(vm.close_file_mapping(sec_small));

    // --- 1,000-case deterministic SplitMix64 fuzz sequence ---
    let mut rng = SplitMix64::new(0x0754_564D_454D_0001);
    let mut live_regions: Vec<(u64, u64)> = Vec::new();
    let mut live_sections: Vec<FileMappingHandle> = Vec::new();
    let mut live_views: Vec<u64> = Vec::new();
    let mut live_heaps: Vec<(HeapHandle, Vec<u64>)> = Vec::new();

    for case_idx in 0..1_000usize {
        let op = rng.next_usize(12);
        match op {
            0 => {
                // VirtualAlloc with valid, RWX, guard, zero, or huge/overflowing inputs.
                let size = match rng.next_usize(7) {
                    0 => 0,
                    1 => u64::MAX - 0x100,
                    2 => MAX_VIRTUAL_ALLOC_BYTES + GUEST_PAGE_SIZE,
                    _ => ((rng.next_u64() % 8) + 1) * GUEST_PAGE_SIZE,
                };
                let alloc_type = match rng.next_usize(6) {
                    0 => MEM_RESERVE,
                    1 => MEM_RESERVE | MEM_COMMIT,
                    2 => MEM_COMMIT,
                    3 => MEM_RELEASE,
                    4 => MEM_DECOMMIT,
                    _ => 0,
                };
                let prot = match rng.next_usize(9) {
                    0 => PAGE_NOACCESS,
                    1 => PAGE_READONLY,
                    2 => PAGE_READWRITE,
                    3 => PAGE_EXECUTE,
                    4 => PAGE_EXECUTE_READ,
                    5 => PAGE_EXECUTE_READWRITE,
                    6 => PAGE_EXECUTE_WRITECOPY,
                    7 => PAGE_READWRITE | PAGE_GUARD,
                    _ => 0xFFFF_0004,
                };
                let req_addr = if rng.next_usize(5) == 0 {
                    Some(u64::MAX - 0x2000)
                } else {
                    None
                };
                match vm.virtual_alloc(req_addr, size, alloc_type, prot) {
                    Ok(base) => {
                        assert_ne!(prot & 0xFF, PAGE_EXECUTE_READWRITE);
                        assert_ne!(prot & 0xFF, PAGE_EXECUTE_WRITECOPY);
                        live_regions.push((base, size.max(GUEST_PAGE_SIZE)));
                    }
                    Err(err) => {
                        if matches!(prot & 0xFF, PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
                            && (prot & !0x7FF) == 0
                        {
                            assert_eq!(err.kind(), ErrorKind::PolicyViolation);
                        }
                    }
                }
            }
            1 => {
                // VirtualProtect on live or arbitrary address.
                let (addr, sz) = if !live_regions.is_empty() && rng.next_usize(4) != 0 {
                    live_regions[rng.next_usize(live_regions.len())]
                } else {
                    (rng.next_u64(), rng.next_u64() % (GUEST_PAGE_SIZE * 4))
                };
                let prot = match rng.next_usize(8) {
                    0 => PAGE_READONLY,
                    1 => PAGE_READWRITE,
                    2 => PAGE_EXECUTE_READ,
                    3 => PAGE_NOACCESS,
                    4 => PAGE_READWRITE | PAGE_GUARD,
                    5 => PAGE_EXECUTE_READWRITE,
                    6 => PAGE_EXECUTE_WRITECOPY,
                    _ => PAGE_NOACCESS | PAGE_GUARD,
                };
                let res = vm.virtual_protect(addr, sz, prot);
                if matches!(prot & 0xFF, PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY) {
                    assert_eq!(res.unwrap_err().kind(), ErrorKind::PolicyViolation);
                }
            }
            2 => {
                // VirtualQuery on live, near-max, or random address.
                let addr = if !live_regions.is_empty() && rng.next_usize(2) == 0 {
                    live_regions[rng.next_usize(live_regions.len())].0
                } else if rng.next_usize(2) == 0 {
                    u64::MAX - (rng.next_u64() % 4096)
                } else {
                    rng.next_u64() & 0x0000_07FF_FFFF_FFFF
                };
                let mbi = vm.virtual_query(addr).expect("VirtualQuery never fails");
                assert!(mbi.region_size >= GUEST_PAGE_SIZE);
                assert!(
                    mbi.state == MEM_FREE || mbi.state == MEM_RESERVE || mbi.state == MEM_COMMIT
                );
            }
            3 => {
                // Write/read fault-aware on live or bogus addresses.
                if !live_regions.is_empty() && rng.next_usize(3) != 0 {
                    let (base, _) = live_regions[rng.next_usize(live_regions.len())];
                    let payload = [(case_idx & 0xFF) as u8; 16];
                    let _ = vm.write_guest_bytes_fault_aware(base, &payload);
                    let _ = vm.read_guest_bytes_fault_aware(base, 16);
                } else {
                    let bad_addr = rng.next_u64();
                    let _ = vm.read_guest_bytes_fault_aware(bad_addr, 1024 * 1024 * 1024);
                    let _ = vm.write_guest_bytes_fault_aware(bad_addr, &[1, 2, 3, 4]);
                }
            }
            4 => {
                // Commit or decommit on a live region.
                if !live_regions.is_empty() {
                    let (base, sz) = live_regions[rng.next_usize(live_regions.len())];
                    if rng.next_usize(2) == 0 {
                        let _ = vm.virtual_alloc(Some(base), sz, MEM_COMMIT, PAGE_READWRITE);
                    } else {
                        let _ = vm.virtual_free(base, sz, MEM_DECOMMIT);
                    }
                }
            }
            5 => {
                // Release a live region or attempt invalid/double release.
                if !live_regions.is_empty() && rng.next_usize(3) != 0 {
                    let idx = rng.next_usize(live_regions.len());
                    let (base, _) = live_regions.swap_remove(idx);
                    let _ = vm.virtual_free(base, 0, MEM_RELEASE);
                    assert!(vm.virtual_free(base, 0, MEM_RELEASE).is_err());
                } else {
                    let _ = vm.virtual_free(rng.next_u64(), rng.next_u64() % 8192, MEM_RELEASE);
                }
            }
            6 => {
                // CreateFileMapping2 with valid, RWX, or oversized requests.
                if live_sections.len() < 16 {
                    let prot = match rng.next_usize(5) {
                        0 => PAGE_READWRITE | SEC_COMMIT,
                        1 => PAGE_READONLY | SEC_COMMIT,
                        2 => PAGE_EXECUTE_READ | SEC_COMMIT,
                        3 => PAGE_READWRITE | SEC_RESERVE,
                        _ => PAGE_EXECUTE_READWRITE | SEC_COMMIT,
                    };
                    let max_sz = if rng.next_usize(5) == 0 {
                        MAX_FILE_MAPPING_BYTES + GUEST_PAGE_SIZE
                    } else {
                        GUEST_ALLOC_GRANULARITY
                    };
                    if let Ok(h) = vm.create_file_mapping2(prot, max_sz, &[]) {
                        assert_ne!(prot & 0xFF, PAGE_EXECUTE_READWRITE);
                        live_sections.push(h);
                    }
                }
            }
            7 => {
                // MapViewOfFile3 with valid, W^X-violating, or misaligned offsets.
                if !live_sections.is_empty() && live_views.len() < 16 {
                    let sec = live_sections[rng.next_usize(live_sections.len())];
                    let off = if rng.next_usize(4) == 0 { 4096 } else { 0 };
                    let prot = match rng.next_usize(4) {
                        0 => PAGE_READWRITE,
                        1 => PAGE_READONLY,
                        2 => PAGE_EXECUTE_READ,
                        _ => PAGE_EXECUTE_READWRITE,
                    };
                    if let Ok(v) = vm.map_view_of_file3(sec, None, off, 0, 0, prot, &[]) {
                        live_views.push(v);
                    }
                }
            }
            8 => {
                // UnmapViewOfFile or close section.
                if !live_views.is_empty() {
                    let idx = rng.next_usize(live_views.len());
                    let v = live_views.swap_remove(idx);
                    vm.unmap_view_of_file(v, 0).expect("unmap valid view");
                } else if !live_sections.is_empty() {
                    let idx = rng.next_usize(live_sections.len());
                    let s = live_sections.swap_remove(idx);
                    assert!(vm.close_file_mapping(s));
                }
            }
            9 => {
                // HeapCreate (valid or W^X executable rejection).
                if live_heaps.len() < 8 {
                    let opts = if rng.next_usize(4) == 0 {
                        HEAP_CREATE_ENABLE_EXECUTE
                    } else {
                        0
                    };
                    match vm.heap_create(opts, GUEST_ALLOC_GRANULARITY, 0) {
                        Ok(h) => {
                            assert_eq!(opts & HEAP_CREATE_ENABLE_EXECUTE, 0);
                            live_heaps.push((h, Vec::new()));
                        }
                        Err(e) => {
                            if opts & HEAP_CREATE_ENABLE_EXECUTE != 0 {
                                assert_eq!(e.kind(), ErrorKind::PolicyViolation);
                            }
                        }
                    }
                }
            }
            10 => {
                // HeapAlloc / HeapReAlloc / HeapFree on private heap or bogus handle.
                if !live_heaps.is_empty() {
                    let h_idx = rng.next_usize(live_heaps.len());
                    let h = live_heaps[h_idx].0;
                    if live_heaps[h_idx].1.len() < 8 && rng.next_usize(2) == 0 {
                        let req = (rng.next_u64() % 1024) + 1;
                        if let Ok(p) = vm.heap_alloc(h, HEAP_ZERO_MEMORY, req) {
                            live_heaps[h_idx].1.push(p);
                        }
                    } else if let Some(p) = live_heaps[h_idx].1.pop() {
                        if rng.next_usize(2) == 0 {
                            let new_sz = (rng.next_u64() % 2048) + 1;
                            let np = vm.heap_realloc(h, HEAP_ZERO_MEMORY, p, new_sz).unwrap();
                            vm.heap_free(h, 0, np).unwrap();
                        } else {
                            vm.heap_free(h, 0, p).unwrap();
                        }
                    }
                } else {
                    assert!(vm.heap_alloc(HeapHandle(0xDEAD), 0, 32).is_err());
                }
            }
            _ => {
                // HeapDestroy on private heap or attempt to destroy default process heap.
                if !live_heaps.is_empty() && rng.next_usize(3) == 0 {
                    let idx = rng.next_usize(live_heaps.len());
                    let (h, _) = live_heaps.swap_remove(idx);
                    assert!(vm.heap_destroy(h).unwrap());
                } else {
                    assert!(vm.heap_destroy(proc_heap).is_err());
                }
            }
        }
    }

    // Clean teardown and leak/overlap audit.
    for v in live_views {
        vm.unmap_view_of_file(v, 0).unwrap();
    }
    for s in live_sections {
        assert!(vm.close_file_mapping(s));
    }
    for (h, _) in live_heaps {
        assert!(vm.heap_destroy(h).unwrap());
    }
    for (base, _) in live_regions {
        vm.virtual_free(base, 0, MEM_RELEASE).unwrap();
    }
    let stats = vm.stats();
    assert_eq!(stats.overlapping_regions_found, 0);
    assert_eq!(stats.active_regions, base_regions);
    assert_eq!(stats.active_heap_allocations, 0);
    assert!(stats.rwx_rejections > 0);
}

#[test]
fn entry754_threading_1000_case_sync_handles_timers_fibers_fuzz_hardening() {
    let rt = Arc::new(ThreadingRuntime::default());
    let rec = test_recorder("entry754-threading-fuzz");

    // --- Targeted regression checks ---
    // 1. SetWaitableTimer with extreme i64::MIN and i64::MAX must never panic on Instant overflow.
    let tm = rt.create_waitable_timer_ex(CREATE_WAITABLE_TIMER_MANUAL_RESET, &rec);
    assert!(rt.set_waitable_timer(tm, i64::MIN, 0, &rec).unwrap());
    assert!(rt.set_waitable_timer(tm, i64::MAX, 0, &rec).unwrap());
    assert!(rt.set_waitable_timer(tm, -1, 0, &rec).unwrap());
    assert!(rt.cancel_waitable_timer(tm, &rec));
    assert!(rt.set_waitable_timer(tm, 0, -5, &rec).is_err());
    assert!(rt.close_handle(tm, &rec));

    // 2. WaitForMultipleObjects rejects > MAXIMUM_WAIT_OBJECTS (64) without WAIT_ABANDONED/WAIT_TIMEOUT collision.
    let ev = rt.create_event(true, true, &rec);
    let too_many = vec![ev; MAXIMUM_WAIT_OBJECTS + 1];
    assert_eq!(
        rt.wait_for_multiple_objects(&too_many, false, 0, &rec),
        WAIT_FAILED
    );
    let collision_258 = vec![ev; 258];
    assert_eq!(
        rt.wait_for_multiple_objects(&collision_258, false, 0, &rec),
        WAIT_FAILED
    );
    assert_eq!(
        rt.wait_for_multiple_objects(&[], false, 0, &rec),
        WAIT_FAILED
    );
    assert!(rt.close_handle(ev, &rec));

    // 3. ReleaseSemaphore with i32::MAX must complete in O(1) without hanging.
    let big_sem = rt.create_semaphore(0, i32::MAX, &rec).unwrap();
    let t0 = Instant::now();
    assert_eq!(rt.release_semaphore(big_sem, i32::MAX, &rec).unwrap(), 0);
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "ReleaseSemaphore(i32::MAX) took too long: {:?}",
        t0.elapsed()
    );
    assert!(rt.release_semaphore(big_sem, 1, &rec).is_err());
    assert!(rt.close_handle(big_sem, &rec));

    // 4. SwitchToFiber failure must preserve current fiber ownership.
    let main_fiber = rt.convert_thread_to_fiber_ex(0x1234, 0, &rec).unwrap();
    assert!(rt.switch_to_fiber(0xBAD_F1BE, &rec).is_err());
    let rt_other = Arc::clone(&rt);
    let rec_other = rec.clone();
    let other_try = std::thread::spawn(move || rt_other.switch_to_fiber(main_fiber, &rec_other))
        .join()
        .unwrap();
    assert!(
        other_try.is_err(),
        "failed SwitchToFiber must not release ownership of current fiber"
    );
    assert!(rt.delete_fiber(main_fiber, &rec));

    // 5. spawn_thread with embedded NUL byte must not panic.
    let (th_nul, _) = rt
        .spawn_thread("worker\0evil", Box::new(|| 77), &rec)
        .unwrap();
    assert_eq!(
        rt.wait_for_single_object(th_nul, 2_000, &rec),
        WAIT_OBJECT_0
    );
    assert_eq!(rt.thread_exit_code(th_nul), Some(77));
    assert!(rt.close_handle(th_nul, &rec));

    // 6. Oversized thread description is cleanly bounded.
    let giant_desc = "A".repeat(MAX_THREAD_DESCRIPTION_BYTES * 4);
    rt.set_thread_description(u64::MAX - 1, giant_desc, &rec)
        .unwrap();
    let stored = rt.get_thread_description(u64::MAX - 1, &rec).unwrap();
    assert_eq!(stored.len(), MAX_THREAD_DESCRIPTION_BYTES);

    // 7. InitOnce waiter wakes cleanly on signal_process_exit.
    let rt_exit = Arc::new(ThreadingRuntime::default());
    let once_addr = 0x5555_0000u64;
    let b = rt_exit
        .init_once_begin_initialize(once_addr, 0, &rec)
        .unwrap();
    assert!(b.pending);
    let rt_exit_c = Arc::clone(&rt_exit);
    let rec_c = rec.clone();
    let j = std::thread::spawn(move || {
        rt_exit_c
            .init_once_begin_initialize(once_addr, 0, &rec_c)
            .unwrap()
    });
    std::thread::sleep(Duration::from_millis(15));
    rt_exit.signal_process_exit();
    let woken_res = j.join().unwrap();
    assert!(!woken_res.succeeded && !woken_res.pending);

    // --- 1,000-case deterministic SplitMix64 fuzz sequence ---
    let mut rng = SplitMix64::new(0x0754_5448_5244_0002);
    let mut live_events: Vec<u64> = Vec::new();
    let mut live_sems: Vec<u64> = Vec::new();
    let mut live_mutexes: Vec<u64> = Vec::new();
    let mut live_timers: Vec<u64> = Vec::new();
    let mut live_tls: Vec<u32> = Vec::new();
    let mut live_fls: Vec<u32> = Vec::new();
    let mut live_fibers: Vec<u64> = Vec::new();

    for case_idx in 0..1_000usize {
        let op = rng.next_usize(12);
        match op {
            0 => {
                // Event create/set/reset/wait(0)/close.
                if live_events.len() < 24 && rng.next_usize(2) == 0 {
                    let h = rt.create_event(rng.next_usize(2) == 0, rng.next_usize(2) == 0, &rec);
                    assert_ne!(h, 0);
                    live_events.push(h);
                } else if !live_events.is_empty() {
                    let h = live_events[rng.next_usize(live_events.len())];
                    match rng.next_usize(3) {
                        0 => assert!(rt.set_event(h, &rec)),
                        1 => assert!(rt.reset_event(h, &rec)),
                        _ => {
                            let w = rt.wait_for_single_object(h, 0, &rec);
                            assert!(w == WAIT_OBJECT_0 || w == WAIT_TIMEOUT);
                        }
                    }
                }
            }
            1 => {
                // Semaphore create/release/wait(0) including invalid counts.
                if live_sems.len() < 16 && rng.next_usize(2) == 0 {
                    let max_c = match rng.next_usize(5) {
                        0 => 0,
                        1 => -10,
                        2 => i32::MAX,
                        _ => ((rng.next_u64() % 8) + 1) as i32,
                    };
                    let init_c = if max_c > 0 {
                        (rng.next_u64() % (max_c as u64).min(8)) as i32
                    } else {
                        0
                    };
                    if let Ok(h) = rt.create_semaphore(init_c, max_c, &rec) {
                        live_sems.push(h);
                    }
                } else if !live_sems.is_empty() {
                    let h = live_sems[rng.next_usize(live_sems.len())];
                    let rel = match rng.next_usize(4) {
                        0 => 0,
                        1 => -1,
                        2 => i32::MAX,
                        _ => 1,
                    };
                    let _ = rt.release_semaphore(h, rel, &rec);
                    let _ = rt.wait_for_single_object(h, 0, &rec);
                }
            }
            2 => {
                // Mutex create/open/wait(0)/release including named & unnamed.
                if live_mutexes.len() < 16 && rng.next_usize(2) == 0 {
                    let name_opt = if rng.next_usize(3) == 0 {
                        Some(format!("Local\\FuzzMtx{}", rng.next_usize(4)))
                    } else {
                        None
                    };
                    let (h, _) = rt.create_mutex(rng.next_usize(2) == 0, name_opt.as_deref(), &rec);
                    assert_ne!(h, 0);
                    live_mutexes.push(h);
                } else if !live_mutexes.is_empty() {
                    let h = live_mutexes[rng.next_usize(live_mutexes.len())];
                    if rng.next_usize(2) == 0 {
                        let _ = rt.wait_for_single_object(h, 0, &rec);
                    } else {
                        let _ = rt.release_mutex(h, &rec);
                    }
                }
            }
            3 => {
                // Waitable timer create/set(extreme due times)/cancel/wait(0).
                if live_timers.len() < 8 && rng.next_usize(2) == 0 {
                    let flags = if rng.next_usize(2) == 0 {
                        CREATE_WAITABLE_TIMER_MANUAL_RESET
                    } else {
                        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
                    };
                    live_timers.push(rt.create_waitable_timer_ex(flags, &rec));
                } else if !live_timers.is_empty() {
                    let h = live_timers[rng.next_usize(live_timers.len())];
                    let due = match rng.next_usize(5) {
                        0 => i64::MIN,
                        1 => i64::MAX,
                        2 => 0,
                        3 => -50_000_000,
                        _ => 1,
                    };
                    let period = if rng.next_usize(5) == 0 { -1 } else { 0 };
                    let _ = rt.set_waitable_timer(h, due, period, &rec);
                    if rng.next_usize(2) == 0 {
                        let _ = rt.cancel_waitable_timer(h, &rec);
                    }
                    let _ = rt.wait_for_single_object(h, 0, &rec);
                }
            }
            4 => {
                // WaitForMultipleObjects with valid subsets, stale handles, or >64 handles.
                let mut batch = Vec::new();
                if rng.next_usize(6) == 0 {
                    batch.resize(MAXIMUM_WAIT_OBJECTS + 5, 0x9999_9999);
                } else {
                    for &h in live_events.iter().take(2) {
                        batch.push(h);
                    }
                    for &h in live_sems.iter().take(2) {
                        batch.push(h);
                    }
                    if rng.next_usize(3) == 0 {
                        batch.push(0xDEAD_BEEF_0000 + case_idx as u64);
                    }
                }
                let wait_all = rng.next_usize(2) == 0;
                let w = rt.wait_for_multiple_objects(&batch, wait_all, 0, &rec);
                if batch.is_empty() || batch.len() > MAXIMUM_WAIT_OBJECTS {
                    assert_eq!(w, WAIT_FAILED);
                }
            }
            5 => {
                // DuplicateHandle & CloseHandle lifecycle + stale-handle checks.
                let pool_pick = rng.next_usize(4);
                let closed = match pool_pick {
                    0 if !live_events.is_empty() => {
                        let h = live_events.swap_remove(rng.next_usize(live_events.len()));
                        if let Some(dup) = rt.duplicate_handle(h, &rec) {
                            live_events.push(dup);
                        }
                        Some(h)
                    }
                    1 if !live_sems.is_empty() => {
                        Some(live_sems.swap_remove(rng.next_usize(live_sems.len())))
                    }
                    2 if !live_mutexes.is_empty() => {
                        Some(live_mutexes.swap_remove(rng.next_usize(live_mutexes.len())))
                    }
                    3 if !live_timers.is_empty() => {
                        Some(live_timers.swap_remove(rng.next_usize(live_timers.len())))
                    }
                    _ => None,
                };
                if let Some(h) = closed {
                    assert!(rt.close_handle(h, &rec));
                    assert!(!rt.close_handle(h, &rec));
                    assert_eq!(rt.wait_for_single_object(h, 0, &rec), WAIT_FAILED);
                } else {
                    let stale = rng.next_u64() | (1u64 << 62);
                    assert!(!rt.close_handle(stale, &rec));
                    assert_eq!(rt.wait_for_single_object(stale, 0, &rec), WAIT_FAILED);
                }
            }
            6 => {
                // SRWLock non-blocking acquire/release + no-op releases on random addresses.
                let addr = 0x1000_0000 + ((rng.next_u64() % 16) * 8);
                match rng.next_usize(4) {
                    0 => {
                        if rt.try_acquire_srw_lock_exclusive(addr, &rec) {
                            rt.release_srw_lock_exclusive(addr, &rec);
                        }
                    }
                    1 => {
                        if rt.try_acquire_srw_lock_shared(addr, &rec) {
                            rt.release_srw_lock_shared(addr, &rec);
                        }
                    }
                    2 => rt.release_srw_lock_exclusive(rng.next_u64(), &rec),
                    _ => rt.release_srw_lock_shared(rng.next_u64(), &rec),
                }
            }
            7 => {
                // ConditionVariable wakes on random/unused addresses.
                let cv_addr = rng.next_u64();
                if rng.next_usize(2) == 0 {
                    rt.wake_condition_variable(cv_addr, &rec);
                } else {
                    rt.wake_all_condition_variable(cv_addr, &rec);
                }
            }
            8 => {
                // InitOnce check-only, invalid flag combo, async begin/complete.
                let addr = 0x2000_0000 + ((rng.next_u64() % 16) * 8);
                match rng.next_usize(4) {
                    0 => {
                        let err = rt.init_once_begin_initialize(
                            addr,
                            INIT_ONCE_CHECK_ONLY | INIT_ONCE_ASYNC,
                            &rec,
                        );
                        assert!(err.is_err());
                    }
                    1 => {
                        let _ = rt
                            .init_once_begin_initialize(rng.next_u64(), INIT_ONCE_CHECK_ONLY, &rec)
                            .unwrap();
                    }
                    2 => {
                        let res = rt
                            .init_once_begin_initialize(addr, INIT_ONCE_ASYNC, &rec)
                            .unwrap();
                        if res.pending {
                            let _ = rt.init_once_complete(addr, INIT_ONCE_ASYNC, 0xCAFE, &rec);
                        }
                    }
                    _ => {
                        let _ =
                            rt.init_once_complete(rng.next_u64(), INIT_ONCE_INIT_FAILED, 0, &rec);
                    }
                }
            }
            9 => {
                // TLS / FLS alloc, set, get, free, plus reserved slot 0 & OOB checks.
                if live_tls.len() < 16 && rng.next_usize(2) == 0 {
                    let s = rt.tls_alloc(&rec);
                    assert!(rt.tls_set_value(s, case_idx as u64, &rec));
                    assert_eq!(rt.tls_get_value(s, &rec), case_idx as u64);
                    live_tls.push(s);
                } else if let Some(s) = live_tls.pop() {
                    assert!(rt.tls_free(s, &rec));
                }
                if live_fls.len() < 16 && rng.next_usize(2) == 0 {
                    let s = rt.fls_alloc(None, &rec);
                    assert!(rt.fls_set_value(s, (case_idx as u64) + 1, &rec));
                    live_fls.push(s);
                } else if let Some(s) = live_fls.pop() {
                    assert!(rt.fls_free(s, &rec));
                }
                assert!(!rt.tls_free(0, &rec));
                assert!(!rt.fls_free(0, &rec));
            }
            10 => {
                // Cooperative fiber table fuzzing.
                if live_fibers.len() < 8 && rng.next_usize(2) == 0 {
                    let f =
                        rt.create_fiber_ex(4096, 16384, 0, 0x1_4000_0000, case_idx as u64, &rec);
                    live_fibers.push(f);
                } else if !live_fibers.is_empty() {
                    let f = live_fibers[rng.next_usize(live_fibers.len())];
                    let _ = rt.switch_to_fiber(f, &rec);
                    if rng.next_usize(3) == 0 {
                        let idx = live_fibers.iter().position(|&x| x == f).unwrap();
                        live_fibers.swap_remove(idx);
                        assert!(rt.delete_fiber(f, &rec));
                    }
                }
            }
            _ => {
                // Thread description & WaitOnAddress invalid size / zero-timeout checks.
                let _ = rt.get_thread_description(rng.next_u64(), &rec);
                let bad_sizes = [0usize, 3, 5, 7, 9];
                let bad_len = bad_sizes[rng.next_usize(bad_sizes.len())];
                let buf = vec![0u8; bad_len];
                assert!(!rt.wait_on_address_with_reader(0x4000, &buf, 0, |_, _| true, &rec));
            }
        }
    }

    // Clean teardown.
    for h in live_events {
        assert!(rt.close_handle(h, &rec));
    }
    for h in live_sems {
        assert!(rt.close_handle(h, &rec));
    }
    for h in live_mutexes {
        assert!(rt.close_handle(h, &rec));
    }
    for h in live_timers {
        assert!(rt.close_handle(h, &rec));
    }
    for s in live_tls {
        assert!(rt.tls_free(s, &rec));
    }
    for s in live_fls {
        assert!(rt.fls_free(s, &rec));
    }
    for f in live_fibers {
        assert!(rt.delete_fiber(f, &rec));
    }
    assert_eq!(rt.active_tls_slot_count(), 0);
}

#[test]
fn entry754_runtime_1000_case_vfs_path_escape_xmem_dispatch_fuzz_hardening() {
    let rec = test_recorder("entry754-runtime-fuzz");
    let mut ctx = HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap();

    // Set up an isolated temporary sandbox directory mounted at `T:\`.
    let sandbox_dir =
        std::env::temp_dir().join(format!("al_entry754_vfs_sandbox_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sandbox_dir);
    std::fs::create_dir_all(sandbox_dir.join("assets")).unwrap();
    std::fs::write(
        sandbox_dir.join("assets").join("hello.bin"),
        b"AnotherLayer754",
    )
    .unwrap();
    ctx.vfs.mount_root("T:\\", &sandbox_dir).unwrap();

    // --- Targeted regression checks ---
    // 1. XMemAlloc alignment overflow & VA exhaustion must never panic.
    assert_eq!(
        ctx.xmem_alloc(4096, u64::MAX, 0, &rec).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ctx.xmem_alloc(4096, (1u64 << 63) + 1, 0, &rec)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ctx.xmem_alloc(4096, MAX_XMEM_ALIGNMENT + 1, 0, &rec)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ctx.xmem_alloc(u64::MAX, 4096, 0, &rec).unwrap_err().kind(),
        ErrorKind::BudgetExhausted
    );
    assert_eq!(
        ctx.xmem_alloc(0, 4096, 0, &rec).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // 2. VFS path-escape vectors rejected by validate_sandbox_guest_path & HleDispatchTable.
    let escape_vectors = [
        "",
        "T:\\assets\\hello.bin\0.txt",
        "T:\\assets\\\x01bad",
        "\\\\?\\C:\\Windows\\System32\\cmd.exe",
        "\\\\.\\PhysicalDrive0",
        "\\??\\C:\\Windows\\win.ini",
        "//evil-server/share/file",
        "\\/evil-server/share/file",
        "/\\evil-server/share/file",
        "T:\\assets\\..\\..\\Windows\\win.ini",
        "T:\\assets\\...\\secret",
        "T:\\assets\\.. \\secret",
        "T:assets\\hello.bin",
        "T:\\assets\\hello.bin:hidden_stream",
        "C:\\Windows\\System32\\ntdll.dll",
    ];
    for payload in escape_vectors {
        if !payload.starts_with("C:\\") {
            assert_eq!(
                validate_sandbox_guest_path(payload).unwrap_err().kind(),
                ErrorKind::PolicyViolation,
                "validate_sandbox_guest_path should reject `{payload:?}`"
            );
        }
        let open_err = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "KERNEL32.dll",
            "CreateFileW",
            HleCallArgs::CreateFile {
                path: payload.to_owned(),
            },
            &rec,
        )
        .unwrap_err();
        assert_eq!(
            open_err.kind(),
            ErrorKind::PolicyViolation,
            "CreateFileW should reject `{payload:?}`"
        );
        let attr_err = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "KERNEL32.dll",
            "GetFileAttributesExW",
            HleCallArgs::PathQuery {
                path: payload.to_owned(),
            },
            &rec,
        )
        .unwrap_err();
        assert_eq!(attr_err.kind(), ErrorKind::PolicyViolation);
    }
    let oversized_path = format!("T:\\{}", "a".repeat(MAX_VFS_PATH_LEN + 1));
    assert_eq!(
        validate_sandbox_guest_path(&oversized_path)
            .unwrap_err()
            .kind(),
        ErrorKind::PolicyViolation
    );

    // 3. Oversized dispatch payload / read / random requests rejected with BudgetExhausted.
    assert_eq!(
        HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "KERNEL32.dll",
            "ReadFile",
            HleCallArgs::ReadFile {
                handle: VfsHandle(999),
                max_bytes: MAX_XASYNC_PAYLOAD_BYTES + 1,
            },
            &rec,
        )
        .unwrap_err()
        .kind(),
        ErrorKind::BudgetExhausted
    );
    assert_eq!(
        HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "bcrypt.dll",
            "BCryptGenRandom",
            HleCallArgs::RandomBytesLen(MAX_DISPATCH_RANDOM_BYTES + 1),
            &rec,
        )
        .unwrap_err()
        .kind(),
        ErrorKind::BudgetExhausted
    );
    let q_id = ctx.xtask_queue_create(&rec);
    assert_eq!(
        ctx.xasync_begin_file_read(q_id, VfsHandle(1), 0, MAX_XASYNC_PAYLOAD_BYTES + 1, &rec)
            .unwrap_err()
            .kind(),
        ErrorKind::BudgetExhausted
    );

    // --- 1,000-case deterministic SplitMix64 fuzz sequence ---
    let mut rng = SplitMix64::new(0x0754_5255_4E54_0003);
    let mut xmem_live: Vec<u64> = Vec::new();
    let mut vfs_live: Vec<VfsHandle> = Vec::new();
    let mut async_live = Vec::new();
    let shared_ctx = Arc::new(Mutex::new(ctx));

    let bad_path_parts = [
        "..",
        "...",
        ".. ",
        "\\..\\",
        "//server/share",
        "\\\\?\\C:\\",
        "\\??\\C:\\",
        "T:rel",
        "hello.bin:ads",
        "\0",
        "\x07",
        "CON",
        "NUL",
    ];

    for case_idx in 0..1_000usize {
        let op = rng.next_usize(10);
        match op {
            0 => {
                // Mutated VFS escape path fuzzing via CreateFileW/A, FindFirstFileW, GetFileAttributesW.
                let prefix = match rng.next_usize(5) {
                    0 => "T:\\assets\\",
                    1 => "T:/",
                    2 => "\\\\?\\",
                    3 => "C:\\",
                    _ => "",
                };
                let p1 = bad_path_parts[rng.next_usize(bad_path_parts.len())];
                let p2 = bad_path_parts[rng.next_usize(bad_path_parts.len())];
                let path = format!("{prefix}{p1}/{p2}");
                let sym = match rng.next_usize(4) {
                    0 => "CreateFileW",
                    1 => "CreateFileA",
                    2 => "FindFirstFileW",
                    _ => "GetFileAttributesExW",
                };
                let args = if sym.starts_with("CreateFile") {
                    HleCallArgs::CreateFile { path }
                } else {
                    HleCallArgs::PathQuery { path }
                };
                let res = HleDispatchTable::dispatch_shared(
                    &shared_ctx,
                    None,
                    "KERNEL32.dll",
                    sym,
                    args,
                    &rec,
                );
                assert!(res.is_err(), "escape payload must be rejected for {sym}");
            }
            1 => {
                // Valid sandboxed VFS open -> size -> seek -> read -> close cycle.
                if vfs_live.len() < 8 {
                    let out = HleDispatchTable::dispatch_shared(
                        &shared_ctx,
                        None,
                        "KERNEL32.dll",
                        "CreateFileW",
                        HleCallArgs::CreateFile {
                            path: "T:\\assets\\hello.bin".to_owned(),
                        },
                        &rec,
                    )
                    .unwrap();
                    if let HleCallValue::VfsHandle(h) = out.value {
                        let _ = HleDispatchTable::dispatch_shared(
                            &shared_ctx,
                            None,
                            "KERNEL32.dll",
                            "SetFilePointerEx",
                            HleCallArgs::SetFilePointer {
                                handle: h,
                                distance: 0,
                                origin: SeekOrigin::Begin,
                            },
                            &rec,
                        )
                        .unwrap();
                        let read_out = HleDispatchTable::dispatch_shared(
                            &shared_ctx,
                            None,
                            "KERNEL32.dll",
                            "ReadFile",
                            HleCallArgs::ReadFile {
                                handle: h,
                                max_bytes: 64,
                            },
                            &rec,
                        )
                        .unwrap();
                        assert_eq!(
                            read_out.value,
                            HleCallValue::Bytes(b"AnotherLayer754".to_vec())
                        );
                        vfs_live.push(h);
                    }
                } else if let Some(h) = vfs_live.pop() {
                    let closed = HleDispatchTable::dispatch_shared(
                        &shared_ctx,
                        None,
                        "KERNEL32.dll",
                        "CloseHandle",
                        HleCallArgs::FileHandle(h),
                        &rec,
                    )
                    .unwrap();
                    assert_eq!(closed.value, HleCallValue::Bool(true));
                }
            }
            2 => {
                // XMemAlloc / XMemFree with valid, zero, huge alignment, or huge size.
                let size = match rng.next_usize(5) {
                    0 => 0,
                    1 => u64::MAX,
                    _ => ((rng.next_u64() % 16) + 1) * 4096,
                };
                let align = match rng.next_usize(5) {
                    0 => u64::MAX,
                    1 => (1u64 << 63) + 1,
                    2 => MAX_XMEM_ALIGNMENT + 4096,
                    _ => 4096,
                };
                let res = HleDispatchTable::dispatch_shared(
                    &shared_ctx,
                    None,
                    "xgameruntime.dll",
                    "XMemAlloc",
                    HleCallArgs::Alloc {
                        size,
                        alignment: align,
                        tag: case_idx as u64,
                    },
                    &rec,
                );
                if let Ok(out) = res {
                    if let HleCallValue::U64(va) = out.value {
                        xmem_live.push(va);
                    }
                }
                if xmem_live.len() > 12 {
                    let va = xmem_live.swap_remove(rng.next_usize(xmem_live.len()));
                    let _ = HleDispatchTable::dispatch_shared(
                        &shared_ctx,
                        None,
                        "xgameruntime.dll",
                        "XMemFree",
                        HleCallArgs::Free { addr: va },
                        &rec,
                    )
                    .unwrap();
                }
            }
            3 => {
                // XAsyncBegin / XTaskQueueDispatch / XAsyncWait / XAsyncGetResult.
                if async_live.len() < 12 {
                    if let Ok(out) = HleDispatchTable::dispatch_shared(
                        &shared_ctx,
                        None,
                        "xgameruntime.dll",
                        "XAsyncBegin",
                        HleCallArgs::AsyncBegin {
                            queue: q_id,
                            label: format!("job-{case_idx}"),
                            payload: vec![(case_idx & 0xFF) as u8; 8],
                        },
                        &rec,
                    ) {
                        if let HleCallValue::AsyncId(id) = out.value {
                            async_live.push(id);
                        }
                    }
                } else {
                    let _ = HleDispatchTable::dispatch_shared(
                        &shared_ctx,
                        None,
                        "xgameruntime.dll",
                        "XTaskQueueDispatch",
                        HleCallArgs::TaskQueueDispatch {
                            queue: q_id,
                            max_items: 4,
                        },
                        &rec,
                    );
                    if let Some(id) = async_live.pop() {
                        let _ = HleDispatchTable::dispatch_shared(
                            &shared_ctx,
                            None,
                            "xgameruntime.dll",
                            "XAsyncWait",
                            HleCallArgs::AsyncWait {
                                async_id: id,
                                timeout_ms: 0,
                            },
                            &rec,
                        );
                        let _ = HleDispatchTable::dispatch_shared(
                            &shared_ctx,
                            None,
                            "xgameruntime.dll",
                            "XAsyncGetResult",
                            HleCallArgs::AsyncQuery { async_id: id },
                            &rec,
                        );
                    }
                }
            }
            4 => {
                // VMem dispatch (including RWX probe and invalid args).
                let prot = if rng.next_usize(3) == 0 {
                    PAGE_EXECUTE_READWRITE
                } else {
                    PAGE_READWRITE
                };
                let res = HleDispatchTable::dispatch_shared(
                    &shared_ctx,
                    None,
                    "KERNEL32.dll",
                    "VirtualAlloc",
                    HleCallArgs::VirtualAlloc {
                        addr: 0,
                        size: GUEST_PAGE_SIZE,
                        alloc_type: MEM_RESERVE | MEM_COMMIT,
                        protect: prot,
                    },
                    &rec,
                );
                if prot == PAGE_EXECUTE_READWRITE {
                    assert_eq!(res.unwrap_err().kind(), ErrorKind::PolicyViolation);
                } else if let Ok(HleCallOutcome {
                    value: HleCallValue::U64(va),
                    ..
                }) = res
                {
                    let _ = HleDispatchTable::dispatch_shared(
                        &shared_ctx,
                        None,
                        "KERNEL32.dll",
                        "VirtualFree",
                        HleCallArgs::Free { addr: va },
                        &rec,
                    )
                    .unwrap();
                }
            }
            5 => {
                // CloseHandle on bogus/stale handles.
                let stale = rng.next_u64() | (1u64 << 61);
                let out = HleDispatchTable::dispatch_shared(
                    &shared_ctx,
                    None,
                    "KERNEL32.dll",
                    "CloseHandle",
                    HleCallArgs::Handle(stale),
                    &rec,
                )
                .unwrap();
                assert_eq!(out.value, HleCallValue::Bool(false));
            }
            6 => {
                // Mismatched HleCallArgs across symbols must return InvalidInput, never panic.
                let syms = [
                    "XMemFree",
                    "ReadFile",
                    "SetFilePointerEx",
                    "WaitForSingleObject",
                    "WaitForMultipleObjects",
                    "SetWaitableTimer",
                    "FlsFree",
                    "VirtualProtect",
                ];
                let sym = syms[rng.next_usize(syms.len())];
                let err = HleDispatchTable::dispatch_shared(
                    &shared_ctx,
                    None,
                    "KERNEL32.dll",
                    sym,
                    HleCallArgs::None,
                    &rec,
                )
                .unwrap_err();
                assert_eq!(err.kind(), ErrorKind::InvalidInput);
            }
            7 => {
                // BCryptGenRandom small & oversized requests.
                let len = if rng.next_usize(4) == 0 {
                    MAX_DISPATCH_RANDOM_BYTES + 1
                } else {
                    rng.next_usize(64)
                };
                let res = HleDispatchTable::dispatch_shared(
                    &shared_ctx,
                    None,
                    "bcrypt.dll",
                    "BCryptGenRandom",
                    HleCallArgs::RandomBytesLen(len),
                    &rec,
                );
                if len > MAX_DISPATCH_RANDOM_BYTES {
                    assert_eq!(res.unwrap_err().kind(), ErrorKind::BudgetExhausted);
                } else {
                    assert!(res.is_ok());
                }
            }
            8 => {
                // Valid FindFirstFileW + FindNextFileW + FindClose cycle.
                let found = HleDispatchTable::dispatch_shared(
                    &shared_ctx,
                    None,
                    "KERNEL32.dll",
                    "FindFirstFileW",
                    HleCallArgs::PathQuery {
                        path: "T:\\assets\\*".to_owned(),
                    },
                    &rec,
                )
                .unwrap();
                if let HleCallValue::FindFirstResult(Some((fh, _))) = found.value {
                    let _ = HleDispatchTable::dispatch_shared(
                        &shared_ctx,
                        None,
                        "KERNEL32.dll",
                        "FindNextFileW",
                        HleCallArgs::FindHandle(fh),
                        &rec,
                    )
                    .unwrap();
                    let closed = HleDispatchTable::dispatch_shared(
                        &shared_ctx,
                        None,
                        "KERNEL32.dll",
                        "FindClose",
                        HleCallArgs::FindHandle(fh),
                        &rec,
                    )
                    .unwrap();
                    assert_eq!(closed.value, HleCallValue::Bool(true));
                }
            }
            _ => {
                // XMemQueryTitleMemory & system time/counter queries.
                let _ = HleDispatchTable::dispatch_shared(
                    &shared_ctx,
                    None,
                    "xgameruntime.dll",
                    "XMemQueryTitleMemory",
                    HleCallArgs::None,
                    &rec,
                )
                .unwrap();
            }
        }
    }

    // Clean teardown.
    for h in vfs_live {
        let _ = HleDispatchTable::dispatch_shared(
            &shared_ctx,
            None,
            "KERNEL32.dll",
            "CloseHandle",
            HleCallArgs::FileHandle(h),
            &rec,
        )
        .unwrap();
    }
    for va in xmem_live {
        let _ = HleDispatchTable::dispatch_shared(
            &shared_ctx,
            None,
            "xgameruntime.dll",
            "XMemFree",
            HleCallArgs::Free { addr: va },
            &rec,
        )
        .unwrap();
    }
    let _ = std::fs::remove_dir_all(&sandbox_dir);
}
