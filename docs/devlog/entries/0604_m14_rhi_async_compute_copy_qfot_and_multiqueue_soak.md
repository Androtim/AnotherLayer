# Entry 0604: M14/M15 `al-rhi` Live Multi-Queue Async Compute + Transfer QFOT & Timeline-Semaphore Stress

## Summary
Added a dual-adapter live GPU integration test suite in `crates/al-rhi/tests/entry604_multiqueue_qfot_and_timeline_soak.rs` exercising a full 3-queue (`Copy` -> `Compute` -> `Direct` -> `Copy` readback) producer-consumer chain with timeline semaphores, out-of-order deferred wait resolution, and a 32-frame dynamic-payload soak. Running the new test live on the RTX 4060 Ti caught and helped fix three real multi-queue bugs in `crates/al-rhi/src/d3d12_vk_exec/`.

## Root Causes & Fixes
1. **Cross-queue timeline + QFOT FIFO deadlock (`submit.rs`):**
   - `submit_or_defer_parts` and `submit_or_defer_op` previously only deferred out-of-order submissions when `vk_queue_is_shared(queue)` was true (such as Mesa Lavapipe).
   - On dedicated multi-queue hardware (RTX 4060 Ti, where Direct, Compute, and Copy use distinct `VkQueue` handles), submitting `Direct` (waiting on an unsubmitted timeline value `v2`) sent the wait directly to the hardware queue. When `Compute` (waiting on `v1`, signaling `v2`) later emitted a QFOT release onto `Direct`, that release queued behind the blocked `Direct` batch, causing a permanent two-queue deadlock.
   - Fix: defer out-of-order batches whenever the target queue already has deferred work or any wait fence value has not yet been submitted, on all adapters.
2. **Out-of-order image layout and ownership mutation (`mod.rs`, `submit.rs`):**
   - Deferring after `record_commands` still mutated tracked image layouts and queue ownership in submission order rather than timeline execution order. On `out_of_order_deferred_wait_resolution`, `Direct` transitioned `RES_TEX_UAV` before `Compute` ran, producing `[0, 0, 0, 0]` instead of `[218, 186, 208, 255]`.
   - Fix: added `unrecorded_commands: Option<Vec<D3d12ExecCommand>>` on `DeferredQueueOp` and deferred unrecorded batches in `execute_batch_on_queue_slices` (when `readback_targets.is_empty() && !sync_wait`). `flush_ready_deferred_submits` records and submits each batch once its wait fences have been submitted, keeping image layouts, buffer hazards, and QFOT releases in true producer-to-consumer order.
3. **Subresource QFOT release offset (`barriers.rs`, `submit.rs`):**
   - `PendingImageQfot` previously omitted `base_mip_level` and `base_array_layer`, and `submit_qfot_releases` hardcoded both to `0`.
   - Fix: stored `base_mip_level` and `base_array_layer` in `PendingImageQfot` and forwarded both fields into the release barrier subresource range.

## Verification
- **Windows RTX 4060 Ti** (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo test -p al-rhi --test entry604_multiqueue_qfot_and_timeline_soak`: 3 passed, 0 failed in 6.83s (bit-exact 16/16 pixels and 16/16 `u32` buffer words; teardown `tracked_bytes=0`, `active_slabs=0`, `pending_res_destroys=0`, `pending_submits=0`, `deferred_shared_submits=0`).
  - `cargo test -p al-rhi --lib -q`: 303 passed, 0 failed in 54.18s.
- **WSL Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry604_multiqueue_qfot_and_timeline_soak`: 3 passed, 0 failed in 0.32s (bit-exact 16/16 pixels and 16/16 `u32` buffer words; teardown all zeros).
  - `cargo test -p al-rhi --lib -q`: 357 passed, 0 failed, 1 ignored in 5.23s.
