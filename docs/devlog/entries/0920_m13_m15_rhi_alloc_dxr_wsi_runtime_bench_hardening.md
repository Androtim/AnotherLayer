# Entry #920: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-rhi` Allocator/DXR-SBT/WSI-Input/Streaming, `al-runtime` Guest-Args/Diagnostics, and `al-bench` Metrics/CLI Bounds

**Date:** 2027-01-01
**Branch:** `feat/entry920-m13-m15-rhi-alloc-dxr-wsi-runtime-bench-hardening`
**Milestone:** M13 / M15 (defensive hardening across `al-rhi` GPU allocator/DMA, DXR SBT & RT shader-group validation, WSI resize & X11/XCB pointer translation, and Vulkan streaming bounds, plus `al-runtime` guest-args/CLI path/diagnostics and `al-bench` frame-time/ABBA/FramePacer/JSON parsers, backed by 11 regression and 3x 1,000-case 1 MiB stack fuzz tests)

## Summary

Audited and hardened live implementation files across `crates/al-rhi/src/`, `crates/al-runtime/src/`, and `crates/al-bench/src/`, fixing real integer overflow panics, OOM allocation bombs, stale DMA handle acceptance, non-finite float propagation, and missing upper bounds directly in `src/`:

1. **`crates/al-rhi/src/allocator.rs` (Stale/forged DMA handle validation, NaN-safe smoothstep, and ceiling clamp):**
   - Verified in `GpuResourceAllocator::submit_dma_upload` and `submit_readback` that both the DMA buffer handle and placed resource handle are currently live with matching `memory_class` and byte lengths, rejecting freed, double-freed, or forged handles cleanly.
   - Guarded `smoothstep` against `NaN`/`Inf` inputs and clamped `effective_reuse_cap_bytes` with `.min(self.config.reuse_cache_ceiling_bytes)` so `f64` rounding near `u64::MAX - 1` can never exceed the configured ceiling.

2. **`crates/al-rhi/src/d3d12_vk_exec/rt.rs` (SBT `u64` overflow checks, TLAS instance OOM cap, prebuild align overflow fix, and RT shader-group validation):**
   - Replaced wrapping address math in `SbtRegionLayout::to_vk_region` and `map_sbt_region_to_vk` with checked addition + range-end validation (returning a zeroed region on `u64` overflow), and added `device_address.checked_add(final_size)` rejection in `map_sbt_region_to_vk_aligned`.
   - Fixed a `u64` overflow panic in `query_rt_as_prebuild_info_geoms_with_flags` (`v.div_ceil(256) * 256` near `u64::MAX`) by using `align_up_u64(v, 256)` and saturating fallback arithmetic.
   - Added `MAX_TLAS_INSTANCES` (`4,194,304`, matching the `256 MiB` SBT buffer safety cap) before host-side TLAS instance buffer allocation in `record_build_raytracing_as_ex` to block `u32::MAX` OOM bombs.
   - Hardened `build_rt_shader_group_descs` with `MAX_RT_SHADER_STAGES` / `MAX_RT_HIT_GROUPS` (`65,536`) caps, empty `export_name` rejection, and duplicate export detection.

3. **`crates/al-rhi/src/wsi.rs` (Wayland fractional-scale smoke extent clamping):**
   - Updated `run_resize_smoke` expected physical extent calculation to use `u128` clamped to `u32::MAX` (matching `WsiSurfaceController::physical_pixel_extent`) so extreme `scale_milli` values never truncate `u64 as u32`.

4. **`crates/al-rhi/src/vulkan_streaming.rs` (Config validation, RGBA8 dimension overflow fix, and checked DMA/readback bounds):**
   - Added `VulkanStreamingConfig::validate()` (`MAX_STREAMING_RING_BYTES = 1 GiB`, `MAX_SMALL_TEX_SLAB_BYTES = 64 MiB`, `MAX_READBACK_CAP_BYTES = 256 MiB`) and invoked it at the start of `VulkanStreamingEngine::new` to prevent zero-size or oversized Vulkan allocations.
   - Fixed `u64::from(width) * u64::from(height) * 4` overflow panics in `alloc_and_upload_small_texture` and `alloc_and_upload_unpooled_texture` using `checked_mul`.
   - Replaced `saturating_add` bounds checks in `upload_buffer_async` and `readback_buffer_capped` with `checked_add` so `u64::MAX` offset/length pairs cannot silently pass bounds or readback cap checks, and guarded `stage_upload_bytes` cursor advancement with `saturating_add`.

5. **`crates/al-runtime/src/diagnostics.rs` & `crates/al-runtime/src/external_exec.rs` (Plugin ID length bound and Win32 command-line NUL stripping):**
   - Added `MAX_PLUGIN_ID_BYTES` (`128`) enforcement in `validate_plugin_id_arg`.
   - Stripped interior `'\0'` bytes in `append_win32_quoted_arg` so raw `ExternalExecConfig::guest_args` entries containing NULs cannot truncate subsequent Win32 command-line arguments.

6. **`crates/al-bench/src/abba.rs` (`exact_median_and_quartiles` non-finite filtering):**
   - Filtered out `NaN`/`Inf` samples before sorting and hinge selection in `exact_median_and_quartiles` so callers passing non-finite slices always receive finite Tukey hinges (or `(0.0, 0.0, 0.0, 0.0)` when no finite values exist).

## New Regression & 3x 1,000-Case 1 MiB Stack Fuzz Suite

Added 11 integration tests (8 targeted adversarial regression tests + 3x 1,000-case deterministic fuzz harnesses running inside explicit `std::thread::Builder::new().stack_size(1024 * 1024)` threads with `RUST_MIN_STACK` unset):

- `crates/al-rhi/tests/entry920_rhi_alloc_dxr_wsi_streaming_hardening_fuzz.rs`:
  - `allocator_bounds_double_free_stale_dma_and_ceiling_clamp`
  - `dxr_sbt_overflow_alignment_and_shader_group_bounds`
  - `wsi_pointer_and_streaming_config_bounds`
  - `fuzz_1000_cases_rhi_alloc_dxr_wsi_streaming_on_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-runtime/tests/entry920_runtime_guest_args_paths_diagnostics_hardening_fuzz.rs`:
  - `guest_args_quoting_nul_stripping_and_token_cap`
  - `cli_path_traversal_and_plugin_id_bounds`
  - `pe_arch_and_fault_diagnostics_redaction_bounds`
  - `fuzz_1000_cases_runtime_args_paths_diagnostics_on_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-bench/tests/entry920_bench_metrics_abba_pacer_json_hardening_fuzz.rs`:
  - `frame_stats_and_json_parser_adversarial_bounds`
  - `abba_median_quartiles_and_frame_pacer_bounds`
  - `fuzz_1000_cases_bench_stats_abba_pacer_json_on_1mib_stack` (1,000 cases, 1 MiB stack)

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `unset RUST_MIN_STACK`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-rhi --lib --test "entry920*" -j 3`: PASS (364 unit + 4/4 Entry #920).
  - `cargo test -p al-runtime --lib -j 3 -- --test-threads=1` and `cargo test -p al-runtime --test "entry920*" -j 3`: PASS (291 unit passed, 1 hardware-ignored + 4/4 Entry #920).
  - `cargo test -p al-bench --all-targets -j 3`: PASS (14 unit + 19 integration including 3/3 Entry #920).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-rhi -p al-runtime -p al-bench --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-rhi --test "entry920*" -j 3`: PASS (4/4).
  - `cargo test -p al-runtime --test "entry920*" -j 3`: PASS (4/4).
  - `cargo test -p al-bench --test "entry920*" -j 3`: PASS (3/3).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
