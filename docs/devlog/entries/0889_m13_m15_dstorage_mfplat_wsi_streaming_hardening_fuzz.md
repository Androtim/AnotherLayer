# Entry #889: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-hle` DirectStorage/MediaFoundation/Direct2D/Input and `al-rhi` WSI/Swapchain/Pointer/Keyboard/Streaming CPU Surfaces

**Date:** 2027-01-01
**Branch:** `entry889-m13-m15-dstorage-mfplat-wsi-streaming-hardening-fuzz`
**Milestone:** M13 / M15 (deep defensive hardening across `al-hle` DirectStorage, MediaFoundation Ogg/FLAC/MP4/AVI/EBML/ADTS/ADPCM, Direct2D, and XInput ABI surfaces plus `al-rhi` pure-CPU WSI, swapchain, pointer, keyboard, root-spill, and streaming budget state machines, backed by 8 targeted regression tests and 4x 1,000-case 1 MiB stack fuzz harnesses)

## Summary

Audited and hardened 9 confirmed bugs across 7 modules in `al-hle` and `al-rhi` covering untrusted input, arithmetic overflow, OOM bombs, NaN/Inf telemetry resilience, unbounded event queues, and Win64 guest ABI pointer validation not previously covered by Entries #848, #849, #850, #854, #863, #871, #877, and #883:

1. **`crates/al-rhi/src/wsi.rs` (2 bugs fixed):**
   - Fixed `u64` overflow and silent `u32` wrap-to-zero truncation in `WsiSurfaceController::physical_pixel_extent` when Wayland logical extents and `scale_milli` are large (for example `0x4000_0000` at `4000` milli-scale previously wrapped to `0` and falsely parked the swapchain as `Minimized`). Scaled pixel dimensions are now computed in `u128` and clamped cleanly to `u32::MAX`.
   - Fixed `WsiSurfaceController::queue_resize` so a Wayland scale-factor change with identical logical dimensions still coalesces a pending resize instead of returning `WsiResizeAction::NoChange`.

2. **`crates/al-rhi/src/swapchain.rs` (1 bug fixed):**
   - Added `MAX_SWAPCHAIN_IMAGE_COUNT` (`16`, matching `DXGI_MAX_SWAP_CHAIN_BUFFERS`) and rejected `image_count > MAX_SWAPCHAIN_IMAGE_COUNT` in `SwapchainBridge::new`, eliminating an OOM/hang bomb from untrusted `u32::MAX` backbuffer counts. Also switched `generation` and `next_handle_id` increments to `saturating_add(1)`.

3. **`crates/al-rhi/src/vulkan_streaming.rs` (2 bugs fixed):**
   - Fixed an out-of-bounds slice panic (`start > end`) in `SmallTexDeviceSlab::free_range` when `offset` exceeds the slab length, and replaced unchecked additions in `SmallTexDeviceSlab::find_best_aligned_run` with `checked_add` to prevent `usize` overflow on extreme alignments.
   - Fixed `NaN`/`Inf` collapse in `smoothstep` and `apply_adaptive_actuators` (where `f64::NAN.clamp(0.0, 1.0)` returned `NaN` and zeroed `effective_reuse_cap_bytes`, evicting the entire reuse pool on a single bad telemetry sample). Extracted pure-CPU `compute_adaptive_reuse_cap_bytes` with explicit finite guards so it is directly unit-tested and fuzzed without a GPU.

4. **`crates/al-rhi/src/wsi_presenter.rs` (1 bug fixed):**
   - Bounded `MouseState::pending` to `MAX_PENDING_MOUSE_EVENTS` (`4096`), coalescing consecutive `WM_MOUSEMOVE` events at the tail or dropping the oldest entry so a non-polling window cannot trigger unbounded heap growth under pointer floods. Also routed Wayland 24.8 `MouseState::motion` through `set_position_px` for consistent `i16::MIN..=i16::MAX` clamping.

5. **`crates/al-hle/src/win64_os_ext/xinput_ext.rs` (1 bug fixed):**
   - Added upper canonical user-space address bounds (`MAX_VALID_GUEST_PTR = 0x0000_7FFF_FFFF_FFFF` on `x86_64`) and `checked_add(size_of::<T>())` range validation to `is_valid_guest_ptr` / `is_valid_guest_mut_ptr`, plus full byte-span range checks in `write_audio_id_out`, preventing kernel-space or non-canonical guest pointers from bypassing validation.

6. **`crates/al-hle/src/mfplat_ogg_flac.rs` (1 bug fixed):**
   - Fixed silent `u64` truncation/wraparound when computing `duration_100ns` from untrusted 64-bit Ogg Opus granule positions (and FLAC `total_samples`) in `parse_ogg`, `parse_flac`, and `parse_ogg_flac_stream` by clamping with `.min(u128::from(u64::MAX)) as u64`.

7. **`crates/al-hle/src/d2d1_com.rs` (2 bugs fixed):**
   - Fixed `D2d1Matrix3x2F::is_invertible` so it delegates directly to `self.invert().is_some()`, eliminating disagreements on `NaN`/`Inf` translations or overflow-scale matrices.
   - Added `size_of::<T>()` and full source byte-span range validation to `is_valid_ptr`, `is_valid_mut_ptr`, and `PixelSurface::copy_from_memory`, and added `!is_finite()` early-return guards in `f32_to_u8`, `blend_pixel_premul`, and `blend_pixel_premul_cov` so `NaN` alpha/coverage cannot corrupt render-target pixels.

## New Regression & 4x 1,000-Case 1 MiB Stack Fuzz Suite

Added 12 integration tests (8 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses running on explicit `1 MiB` thread stacks with zero panics and `0.03s` combined runtime) plus a unit regression check in `vulkan_streaming.rs`:

- `crates/al-hle/tests/entry889_dstorage_mfplat_input_hardening_fuzz.rs`:
  - `regression_xinput_ext_rejects_non_canonical_and_kernel_guest_pointers`
  - `regression_ogg_opus_huge_granule_saturates_duration_without_wrapping`
  - `regression_d2d1_matrix_is_invertible_matches_invert_for_nan_and_overflow`
  - `regression_dstorage_gdeflate_and_factory_pointer_guards`
  - `fuzz_1000_dstorage_gdeflate_and_mfplat_containers_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_1000_d2d1_matrix_input_xinput_abi_on_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-rhi/tests/entry889_wsi_streaming_cpu_hardening_fuzz.rs`:
  - `regression_wsi_wayland_physical_extent_clamps_without_u64_overflow_or_zero_wrap`
  - `regression_swapchain_bridge_rejects_image_count_oom_bomb`
  - `regression_streaming_adaptive_reuse_cap_survives_nan_actuators`
  - `regression_mouse_state_pending_queue_stays_bounded_under_flood`
  - `fuzz_1000_wsi_swapchain_and_streaming_budget_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_1000_x11_pointer_mouse_state_and_keyboard_on_1mib_stack` (1,000 cases, 1 MiB stack)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-hle -p al-rhi --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry889_dstorage_mfplat_input_hardening_fuzz -j 3`: PASS (6/6, 0.02s).
  - `cargo test -p al-rhi --test entry889_wsi_streaming_cpu_hardening_fuzz -j 3`: PASS (6/6, 0.01s).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `unset RUST_MIN_STACK`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle -p al-rhi --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --lib --test entry889_dstorage_mfplat_input_hardening_fuzz -j 3`: PASS (1,343/1,343 unit + 6/6 Entry #889).
  - `cargo test -p al-rhi --lib --test entry889_wsi_streaming_cpu_hardening_fuzz -j 3`: PASS (363/363 unit [1 ignored] + 6/6 Entry #889, 6.45s + 0.01s).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check`: PASS.
