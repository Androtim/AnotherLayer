# Entry 0555: Process-Resident Linux WSI Libraries, `entry526` Audit, and Pipeline Cache Lock Hygiene

Date: 2026-12-22
Branch: `entry555-rhi-wsi-resident-dlopen-and-pipeline-cache-hygiene` (base `88a3db4`)

## Summary

Entry #555 follows up on the out-of-scope note in Entry #554 and contributor reports on PR #93:
1. Kept Linux dynamic client libraries (`libxcb.so.1`, `libwayland-client.so.0`, and `libxkbcommon.so.0`) loaded for the lifetime of the process using `OnceLock` singletons, matching `VULKAN_LOADER` in `vulkan.rs`, instead of calling `dlclose` on every window or keyboard teardown.
2. Audited `entry526`'s 3-queue (`COPY` -> `COMPUTE` -> `DIRECT`) timeline-fence indirect stress test and queue submission paths for any ordering bug, queue-family assumption mismatch, or tight wait timeout.
3. Audited Vulkan pipeline cache load/save/merge paths in `crates/al-rhi/src/d3d12_vk_exec/` for atomic writes and lock discipline, and narrowed `merge_vk_pipeline_cache_blobs` so it no longer holds the `cache_stats` mutex during driver calls.

## Changes Made

### 1. Process-Resident Linux WSI Client Libraries (`wsi_presenter.rs`, `xkb.rs`)
- In `crates/al-rhi/src/wsi_presenter.rs`:
  - `XcbFns` (`libxcb.so.1`) and `WaylandFns` (`libwayland-client.so.0`) now derive `Clone, Copy`, implement `Send + Sync`, remove `impl Drop`, and cache their loaded symbol table and library handle in `static XCB_FNS` / `static WAYLAND_FNS` (`OnceLock<Option<...>>`).
  - `dlclose` is only called if symbol resolution fails during the single one-time initialization (matching `VulkanLoader::open` in `crates/al-rhi/src/vulkan.rs`).
  - Renamed `lib` fields to `_lib` to satisfy `clippy -D warnings` cleanly.
  - Per-window teardown (`XcbWindow::drop` calling `destroy_window`, `flush`, `disconnect`; `WaylandWindow::drop` calling `cleanup_proxies` including `display_flush` and `display_disconnect`) is unchanged, so OS display connections are still closed cleanly without unloading shared X11/Wayland TLS or racing with Vulkan WSI driver internals.
- In `crates/al-rhi/src/wsi_presenter/os_window/xkb.rs`:
  - `xkb::Library` now derives `Clone, Copy`, implements `Send + Sync`, removes `impl Drop`, and caches `libxkbcommon.so.0` in a process-lifetime `OnceLock<Option<Library>>`.
- Added two headless-safe Linux unit tests verifying handle and function-pointer reuse across repeated open/drop cycles:
  - `wsi_presenter::os_window::linux_wsi_client_library_handles_are_process_resident_and_reused`
  - `wsi_presenter::os_window::xkb::xkb_library_handle_is_process_resident_and_reused`

### 2. `entry526` 3-Queue Timeline-Fence Audit
- Audited `crates/al-rhi/tests/entry526_bitfield_deriv_special_float_and_multiqueue_gpu_e2e.rs`, `crates/al-rhi/src/d3d12_vk_exec/submit.rs`, `crates/al-rhi/src/d3d12_vk_exec/memory.rs`, and `crates/al-rhi/src/d3d12_vk_exec/mod.rs`.
- `queue_family_indices` deduplicates distinct `graphics`, `async_compute`, and `transfer` queue families, creates a dedicated `transfer_command_pool` when transfer uses its own family, and switches resources to `VK_SHARING_MODE_CONCURRENT` when more than one family is active.
- `vkWaitSemaphores` in `VulkanDevice::wait_timeline_semaphore` and `D3d12ExecFenceWaiter::wait` uses `u64::MAX` (no tight timeout).
- Frame timeline values increase strictly (`3f+1` COPY -> `3f+2` COMPUTE -> `3f+3` DIRECT), `RING_SLOTS = 4` waits on `info.gfx_tv` before reusing a slot's resources or timestamp query indices, and `submit_or_defer_op` sees updated `last_submitted` immediately after each submission.
- No synchronization bug was found in `entry526` or `submit.rs`; all test assertions were left untouched.

### 3. Pipeline Cache Atomic Writes & Lock Hygiene (`d3d12_vk_exec/mod.rs`, `cache.rs`)
- Confirmed `ExecDiskCache::save_pipeline_cache_atomic` uses `write_atomic` (unique temp file via `create_new(true)`, `write_all`, `flush`, `sync_all`, then atomic `fs::rename` with temp cleanup on error).
- Confirmed `load_pipeline_cache` and `create_vk_pipeline_cache` validate ALPC magic/SHA-256/device key and Vulkan `VkPipelineCacheHeaderVersionOne`, evicting corrupt or mismatched blobs and falling back to an empty cache cleanly.
- Confirmed `flush_pipeline_cache` extracts cache data and writes to disk without holding `cache_stats`, locking only afterward to record `pipeline_cache_flushed_bytes`.
- Updated `D3d12VkExecutor::merge_vk_pipeline_cache_blobs` in `crates/al-rhi/src/d3d12_vk_exec/mod.rs` to accumulate `corrupt_evictions` and `pipeline_cache_loaded_bytes` into a local `ExecCacheStats` delta and merge them under `self.lock_cache_stats()` only after `import_vk_pipeline_cache_blobs` returns, so the mutex is no longer held across driver `vkCreatePipelineCache` / `vkMergePipelineCaches` calls.
- Existing unit tests in `cache.rs` already cover atomic round-trip/overwrite, UUID/driver mismatch invalidation, corrupt blob fallback, header validation, and live export/import/merge parity.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`)**:
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors).
  - `cargo test -p al-rhi --lib -j 2`: PASS (`302 passed; 0 failed`).
  - `entry526` on live RTX 4060 Ti: 5/5 consecutive PASS (`0.66s`, `0.67s`, `0.73s`, `0.68s`, `0.77s`).
  - `cargo run -p xtask -- policy`: PASS.
  - `cargo run -p xtask -- devlog-check`: PASS.
- **WSL (`1.98.1-x86_64-unknown-linux-gnu`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`)**:
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors).
  - New WSI handle-reuse tests (`linux_wsi_client_library_handles_are_process_resident_and_reused` and `xkb_library_handle_is_process_resident_and_reused`): 2/2 PASS (`0.00s`).
  - Full `al-rhi --lib`: 338/339 passed; `d3d12_vk_exec::memory::tests::resolution_switch_dedicated_rt_cycles_reclaim_vram_without_growth_or_budget_collapse` failed on llvmpipe residual memory tolerance (unrelated pre-existing failure outside this scope).
  - `entry526` on Mesa Lavapipe: 5/5 consecutive PASS (`0.22s`, `0.21s`, `0.21s`, `0.20s`, `0.21s`).
- **Scope & lockfile**: Only `crates/al-rhi/` and this devlog entry were modified; `Cargo.toml` and `Cargo.lock` are untouched (0 external crates).
