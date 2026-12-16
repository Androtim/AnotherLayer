//! Deterministic zero-allocation proof for `FrameArena` across 5,000 simulated 500-draw frames.
//!
//! Uses a pure-`std` `#[global_allocator]` wrapper around `std::alloc::System` to verify that
//! literally zero `alloc()` or `realloc()` calls occur during steady-state command translation.

use al_rhi::{
    benchmark_frame_arena_zero_alloc, build_simulated_draw_command_list,
    translate_guest_commands_into_slot, FrameArena, FRAME_ARENA_SLOTS,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static REALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[test]
fn proves_zero_heap_allocations_across_5000_frames_of_500_draws() {
    let list = build_simulated_draw_command_list(500);
    let arena = FrameArena::new();

    // Warm up all 3 ring-buffer slots so backing vectors reach steady-state capacity.
    for _ in 0..FRAME_ARENA_SLOTS {
        let mut slot = arena.acquire_next_slot().expect("warmup slot acquired");
        let rep =
            translate_guest_commands_into_slot(&list, &mut slot).expect("warmup translate ok");
        assert_eq!(rep.draws_emitted, 500);
    }

    let cap_before = arena.total_heap_capacity_bytes();
    let reallocs_before = arena.total_reallocation_count();
    assert!(cap_before > 0);

    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    let t0 = Instant::now();
    let mut total_draws = 0u64;
    let mut total_barriers = 0u64;
    for _ in 0..5_000 {
        let mut slot = arena.acquire_next_slot().expect("steady slot acquired");
        let rep =
            translate_guest_commands_into_slot(&list, &mut slot).expect("steady translate ok");
        total_draws += rep.draws_emitted as u64;
        total_barriers += rep.coalesced_barriers as u64;
    }
    let elapsed_us = t0.elapsed().as_micros();

    TRACKING.store(false, Ordering::SeqCst);

    let alloc_calls = ALLOC_CALLS.load(Ordering::SeqCst);
    let realloc_calls = REALLOC_CALLS.load(Ordering::SeqCst);
    let alloc_bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    let cap_after = arena.total_heap_capacity_bytes();
    let reallocs_after = arena.total_reallocation_count();

    assert_eq!(total_draws, 5_000 * 500);
    assert!(total_barriers > 0);
    assert_eq!(
        alloc_calls, 0,
        "expected 0 heap alloc() calls across 5,000 frames, observed {alloc_calls}"
    );
    assert_eq!(
        realloc_calls, 0,
        "expected 0 heap realloc() calls across 5,000 frames, observed {realloc_calls}"
    );
    assert_eq!(alloc_bytes, 0);
    assert_eq!(cap_before, cap_after);
    assert_eq!(reallocs_before, reallocs_after);

    let us_per_frame = (elapsed_us as f64) / 5_000.0;
    println!(
        "FrameArena 5000f x 500 draws: alloc_calls={alloc_calls} realloc_calls={realloc_calls} \
         cap_bytes={cap_after} total_us={elapsed_us} encode_us_per_frame={us_per_frame:.2}"
    );

    let bench = benchmark_frame_arena_zero_alloc(5_000, 500).expect("bench ok");
    assert_eq!(bench.reallocations_during_steady_state, 0);
    assert_eq!(
        bench.heap_capacity_before_bytes,
        bench.heap_capacity_after_bytes
    );
}
