# Entry #655: M15 `al-rhi` Dual-Adapter Verification for RT/DSV Resize Churn, Multi-Arg `ExecuteIndirect` Dispatch, and 3-Queue Timeline Ping-Pong

## Summary

Added `crates/al-rhi/tests/entry655_resize_churn_indirect_dispatch_and_3queue_stress.rs` and two focused non-WSI `crates/al-rhi/src/d3d12_vk_exec/` fixes, verified on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **10-Step Rapid RT/DSV Resize and Format Churn:** Cycles across `64x64`, `1920x1080`, `320x180`, and `1280x720` with `RGBA8_UNORM`, `RGBA16_FLOAT`, and `D32_FLOAT` targets. Each step draws a near center quad (`z = 0.25`) before a far fullscreen quad (`z = 0.75`) under active `LESS` depth testing, reads back all 4 corners and the center pixel, destroys the previous step's targets, and checks `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on teardown.
2. **Multi-Argument `ExecuteIndirect` `Dispatch` (`SetRootConstants` + `Dispatch`) with UAV Append Counter:** Added `D3d12ExecIndirectArg::Dispatch` (12 bytes) and compute-side `record_execute_indirect_compute` support in `crates/al-rhi/src/d3d12_vk_exec/` (`types.rs`, `mod.rs`, `indirect.rs`, `submit.rs`) with descriptor budget, barrier, and render-pass break handling. Drives 4 padded-stride (`32`-byte) compute records from one indirect buffer updating inline root constants (`slot_offset`, `tag`, `count`) and writing to both an `RWStructuredBuffer<uint4>` and an `AppendStructuredBuffer<uint4>` with hidden UAV counter. Verified full pass (`4/4` dispatches, counter `24`, all 32 slots including 8 untouched sentinels, and full appended set) plus GPU `count_buf_id` clamping (`2/4` dispatches, counter `11`) with zero leaks.
3. **32-Wave 3-Queue (`Copy` -> `Compute` -> `Graphics`) Timeline-Fence Ping-Pong Stress:** Uploads fresh per-wave texture/buffer/constant payloads on `Copy`, transforms them on `Compute`, samples into an offscreen RT on `Direct`, and reads back every 8th wave plus the final wave (waves `7`, `15`, `23`, `31`) with exact pixel and buffer checks across 32 waves (`final_fence=100`, zero leaks).

## Bug Fixed

During WSL Lavapipe verification, `test_entry655_32wave_3queue_timeline_pingpong_stress` caught a timeline-semaphore signaling race (`fence_completed_value` returned `seq - 1` immediately after `wait_all_pending_submissions()` in 2 of 6 runs: `67 != 68` and `83 != 84`). In `crates/al-rhi/src/d3d12_vk_exec/submit.rs`, `submit_ready_op_parts` placed `exec_tracker_sems[queue_slot]` before user fences in `pSignalSemaphores`, so drivers that signal entries sequentially rather than atomically (such as Mesa Lavapipe) could wake `wait_all_pending_submissions()` before the user fence value became visible.

- Reordered `signal_pairs` in both inline and heap fallback paths of `submit_ready_op_parts` so user fences signal before `exec_tracker_sems[queue_slot]`.
- Updated `wait_all_pending_submissions()` to also verify and wait on any submitted user fence in `self.fences` whose counter value is still below `last_submitted`.
- Confirmed fixed with 10/10 consecutive stress runs passing on WSL Lavapipe.

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry655_resize_churn_indirect_dispatch_and_3queue_stress -- --nocapture`: 3 passed, 0 failed (1.43s); `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all 3 tests.
  - `cargo test -p al-rhi --lib -q`: 304 passed, 0 failed (61.47s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry655_resize_churn_indirect_dispatch_and_3queue_stress -- --nocapture`: 3 passed, 0 failed (1.70s); zero leaks on all 3 tests.
  - 10 consecutive runs of `test_entry655_32wave_3queue_timeline_pingpong_stress`: 10/10 passed.
  - `xtask policy`: PASS (1259 files scanned).
  - `xtask devlog-check`: PASS (48 progress/trace files validated).
