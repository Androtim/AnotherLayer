# Entry 0554: Fix Parallel `al-hle` `d3d12_com::tests::` SIGSEGV & Parallel Test Thread-Safety Audit

Date: 2026-12-21
Branch: `entry554-fix-parallel-d3d12-com-test-sigsegv` (base `372de52`)

## Summary

Entry #554 follows up on contributor `@Duty188`'s report on PR #93 that `cargo test -p al-hle --lib d3d12_com::tests::` crashed with SIGSEGV when run in parallel on bare-metal Linux (Rust 1.98.1) while passing all 33 tests with `--test-threads=1`. We audited `crates/al-hle/src/d3d12_com.rs`, `d3d12_com_tests.rs`, `d3d11_com.rs`, `dcomp_com.rs`, `dstorage_com.rs`, `d2d1_com.rs`, `xaudio2_com.rs`, `d3d12_agility.rs`, and the remaining `win64_os_ext` test modules, fixed three concrete thread-safety and memory-safety hazards inside `crates/al-hle/`, documented an out-of-scope `dlopen`/`dlclose` finding in `crates/al-rhi/src/wsi_presenter.rs`, added an 8-thread regression test, and verified zero failures across WSL and Windows.

## Root Causes Found & Fixed

1. **Unsynchronized parallel live-Vulkan and WSI tests in `d3d12_com_tests.rs`**
   - Three tests inside `d3d12_com::tests::` opened real `VulkanDevice` instances and tore down devices/swapchains simultaneously with no test lock:
     - `com_dxil_pso_placed_heap_cross_queue_fences_and_swapchain_resize_zero_leak` (`VulkanDevice::new_best_hardware_wsi`)
     - `live_d3d12_com_timestamp_queries_return_real_vulkan_gpu_timing` (`VulkanDevice::new_best_hardware_wsi`)
     - `entry479_dxgi_srgb_swapchain_format_opt_in` (`VulkanDevice::new_best_hardware`)
   - On bare-metal Linux with hardware Vulkan drivers and X11/Wayland client libraries, running instance/device/swapchain creation and teardown concurrently can trigger SIGSEGV inside the driver or loader (WSL uses Lavapipe, where 30 normal runs and 20 `MALLOC_PERTURB_=170` runs completed without crashing, matching why the race only showed up reliably on `@Duty188`'s bare-metal setup).
   - Concurrent live-Vulkan bridges also overwrote the process-global `LAST_ACTIVE_BRIDGE` slot in `d3d12_com.rs`.
   - **Fix**: Added `lock_vulkan_for_test()` (`#[cfg(test)]`) in `crates/al-hle/src/d3d12_com.rs` and acquired it in all three live-Vulkan tests in `crates/al-hle/src/d3d12_com_tests.rs`.

2. **Cross-type reference creation before magic validation in COM `valid_obj` helpers**
   - All four `IDXGIFactory::CreateSwapChain*` entrypoints in `d3d12_com.rs` pass `p_device` (which in D3D12 callers and tests is a `*mut GuestComObject`) into `d3d11_com::weak_state_from_com_ptr`.
   - `d3d11_com::valid_obj` (and the matching helpers in `d3d12_com.rs`, `dcomp_com.rs`, and `dstorage_com.rs`) immediately constructed `&*ptr` before checking `magic` or pointer alignment. Because `D3d11ComObject` is larger than `GuestComObject`, forming `&D3d11ComObject` over a `GuestComObject` was invalid undefined behavior.
   - **Fix**: Updated `valid_obj` in `d3d12_com.rs`, `d3d11_com.rs`, `dcomp_com.rs`, and `dstorage_com.rs` to verify non-null, minimum address (`>= 0x10000`), and `is_aligned()`, then read `magic` via `ptr::read_unaligned(ptr::addr_of!((*ptr).magic))` before forming any `&T` reference. Also updated `d3d12_com::iunknown_release_impl` to manipulate `ref_count` through a raw pointer (with an explicit `prev == 0` underflow guard) so no shared `&GuestComObject` reference overlaps `Box::from_raw(this)`.

3. **Remaining `win64_os_ext` tests mutating `default_os_ext()` without `GLOBAL_OS_EXT_TEST_LOCK`**
   - Auditing the rest of `al-hle` found `cli_batch21_ext.rs`, `cli_batch22_ext.rs`, `gui_apps_batch8.rs` (`ini_profile_roundtrip_update_enumerate_and_delete` swapping the global VFS via `attach_vfs`), `win64_os_ext/mfplat.rs` (missing `lock_global_os_ext_for_test()` before `MF_GLOBAL_TEST_LOCK`), and `godot_batch4.rs` (`set_errno`, `standalone_winsock`, `co_initialize_ex`/`co_uninitialize`, `task_mem_alloc`) mutating shared global state without holding `lock_global_os_ext_for_test()`.
   - **Fix**: Added `lock_global_os_ext_for_test()` to each of those tests (strictly before `MF_GLOBAL_TEST_LOCK` in `mfplat.rs` to match existing lock order).
   - `d2d1_com.rs` (`hwnd_frames`, `last_hwnd_frame_slot`) and `xaudio2_com.rs` (`live_engines`) store owned snapshots/`Arc` values behind mutexes and did not expose raw pointers outside their locks.

## Follow-Up Note Outside Scope (`crates/al-rhi/`)

- While inspecting live-Vulkan teardown paths, we observed that `crates/al-rhi/src/wsi_presenter.rs` calls `dlopen` and `dlclose` on `libxcb.so.1` and `libwayland-client.so.0` per presenter lifecycle (unlike `VULKAN_LOADER` in `vulkan.rs`, which keeps its handle open for the process lifetime). Because this entry strictly scopes changes to `crates/al-hle/`, we left `crates/al-rhi/` untouched; keeping those OS client libraries resident in a follow-up `al-rhi` entry is recommended for bare-metal Linux robustness.

## Regression Test Added

- `d3d12_com::tests::entry554_parallel_com_objects_and_swapchain_cross_type_safe`:
  - Checks that `d3d11_com::weak_state_from_com_ptr` cleanly returns `None` for a `GuestComObject`, null pointers, and unaligned pointers.
  - Checks that `valid_obj` and `iunknown_release_impl` safely reject null and unaligned pointers.
  - Spawns 8 worker threads concurrently creating, QueryInterface-ing, AddRef-ing, calling `CreateSwapChainForHwnd`, allocating/mapping/unmapping committed buffers, recording/executing command lists, signaling fences, and releasing COM objects on both a shared `D3D12ComBridge` and independent per-thread bridges, verifying zero leaked COM objects (`live_com_objects == 0` and `total_com_created == total_com_released`).

## Verification

- **WSL (`1.98.1-x86_64-unknown-linux-gnu`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`)**:
  - Baseline repro loop (before fix, Lavapipe): 30/30 normal parallel runs and 20/20 `MALLOC_PERTURB_=170` parallel runs of `d3d12_com::tests:: --test-threads=16` passed; 10/10 full `al-hle --lib --test-threads=16` runs passed.
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors).
  - 20 consecutive parallel runs of `d3d12_com::tests:: --test-threads=16`: 20/20 PASS (`fail=0`, `segv=0`).
  - 5 consecutive parallel runs of full `cargo test -p al-hle --lib`: 5/5 PASS (`1026 passed; 0 failed; 1 ignored`, `fail=0`, `segv=0`).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`)**:
  - 5 consecutive parallel runs of `cargo test -p al-hle --lib d3d12_com::tests::`: 5/5 PASS (`34 passed; 0 failed`).
- **Scope & lockfile**: Only `crates/al-hle/` and this devlog entry were modified; `Cargo.lock` remains untouched at 0 external crates.
