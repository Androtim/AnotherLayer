# Entry #849: M13 Hardening Batch D - `al-rhi` CPU-Only Core Allocator, Barriers, Render Graph, PM4, PSO Cache, Mip Streamer, DRS, and Watchdog Fuzz Suite

**Date:** 2026-12-24
**Branch:** `entry849-m13-harden-al-rhi-cpu-alloc-barriers-graph-pm4-fuzz`
**Milestone:** M13 (deep security, arithmetic overflow, alignment, bounds, and accounting hardening across the 12 CPU-only `al-rhi` core subsystems, backed by targeted regression tests and 4x 1,000-case deterministic CPU-only fuzz harnesses)

## Summary

Hardening fixes landed across all 12 targeted CPU-only `al-rhi` modules (with zero Vulkan/GPU changes):

1. **`crates/al-rhi/src/gpu_va.rs`:**
   - Validated `offset_in_resource.checked_add(size_bytes - 1)` before committing any L2 page-table entries in `GpuVaPageTable::map_range`, making overflow rejection 100% atomic (preventing partial commits and leaked L2 tables) and preventing `mapping.offset_in_resource + page_offset` overflow panics in `translate()`.
   - Rejected `PageFlags::DIRTY` on non-host-shared memory classes (`Upload`, `Readback`, `TransientAliased` without `HOST_SHARED`) so `map_range` stays consistent with `PageMapping::supports_dirty_tracking()`.
   - Switched `translate()` resource offset addition to `saturating_add`.

2. **`crates/al-rhi/src/allocator.rs`:**
   - Promoted internal `cached_reuse_bytes` accounting to `u128` (clamping to `u64::MAX` on the getter) so caching multiple `1 << 63` size-bucket allocations can never saturate and drift when later evicted or reused.
   - Replaced `saturating_add` with `checked_add` in `GpuResourceAllocator::submit_readback` so `per_frame_readback_cap_bytes == u64::MAX` cannot be bypassed by `u64` wraparound.
   - Clamped `start_block` in `SmallTexSlab::free_blocks` against `self.occupied.len()`.

3. **`crates/al-rhi/src/root_spill.rs`:**
   - Validated `base_bda.checked_add(capacity_bytes)` in `RootSpillRing::new` so `self.base_bda + ring_offset` can never overflow `u64` or wrap to a null GPU address.
   - Moved `self.total_allocations += 1` in `RootSpillRing::allocate_and_stage` after payload capacity validation so rejected oversized spills do not cause accounting drift (`total_allocations == inline_fast_path_count + spill_count`).

4. **`crates/al-rhi/src/frame_arena.rs`:**
   - Added `MAX_ARENA_RESOURCE_ID` (`65_536`) validation in `translate_guest_commands_into_slot` so huge or sparse guest resource IDs return `AlError::invalid_input` instead of triggering unbounded OOM `Vec::resize` allocations.
   - Dropped redundant non-UAV `A -> B -> A` self-barriers during `pending_barriers` coalescing.

5. **`crates/al-rhi/src/drs.rs`:**
   - Required finite values for `upscale_utilization_threshold`, `downscale_utilization_threshold`, `max_step_down`, and `max_step_up` in `DrsConfig::validate`.
   - Fixed an `f32::clamp` panic in `DynamicResolutionController::update` whenever `max_step_down < 0.01` or `max_step_up < 0.01`.
   - Hardened `DrsViewport::from_scale` against zero/1-pixel backing dimensions (preventing `Ord::clamp(2, 0)` panics and division-by-zero) and non-finite `scale` values.

6. **`crates/al-rhi/src/watchdog.rs`:**
   - Validated `max_steady_step_jump_mib`, `min_free_reset_drop_mib` (finite and non-negative), and `window_capacity <= 1_000_000` in `WatchdogConfig::validate`.
   - Moved `self.total_samples` increment in `MemoryGrowthWatchdog::record_sample` after the monotonic timestamp check so rejected out-of-order samples do not drift sample counts.
   - Hardened `ols_slope_mib_per_min` against non-finite numerator/denominator/quotient on extreme timestamps.

7. **`crates/al-rhi/src/mip_streamer.rs`:**
   - Replaced unchecked right-shifts `min_dim >> (self.mip_levels - 1)` in `MipStreamConfig::validate` and `base_width >> mip_level` / `base_height >> mip_level` in `mip_level_bytes` with `checked_shr(...).unwrap_or(0)`, preventing debug shift-overflow panics and release-mode mod-32 wrap bypasses when `mip_levels >= 33`.
   - Used `saturating_mul` in `mip_level_bytes` and `compute_stats_snapshot`.

8. **`crates/al-rhi/src/pm4.rs`:**
   - Replaced `reg_off.wrapping_add(idx as u16)` in `decode_pm4_stream` (`SetContextReg`) with checked `u16` addition so a multi-word write starting near `0xFFFF` returns an error instead of silently wrapping into valid context registers like `0x0200`.

9. **`crates/al-rhi/src/cmd_translate.rs`:**
   - Replaced `saturating_add` bounds checks with `checked_add` (and `checked_mul`) across `ResourceBarrier`, `BindVertexBuffer`, `BindIndexBuffer`, `BindUniformBuffer`, `BindStorageBuffer`, `DrawIndexedIndirect`, and `DispatchIndirect`, eliminating `u64::MAX` overflow bypasses, and checked `offset > desc.size_bytes` even when `size == u64::MAX`.
   - Required all `SetViewportScissor` floating-point parameters (`x`, `y`, `width`, `height`, `min_depth`, `max_depth`) to be finite.
   - Used `saturating_add` on `draw_call_count` and `u32::try_from` in `preclamp_indirect_draw_args_cpu`.

10. **`crates/al-rhi/src/pso_cache.rs`:**
    - Used `u128` addition in `PsoCacheStats::hit_ratio` to avoid `u64` overflow.
    - Replaced `saturating_add` with `checked_add` in `DescriptorPoolRing::allocate_from_active` and `AdaptiveDescriptorPoolManager::allocate_with_recovery`, preventing `u32` overflow bypasses and panics when `max_sets` / `max_total_sets_per_frame == u32::MAX`.
    - Computed frame slot modulo in `u64` before casting to `usize`.

11. **`crates/al-rhi/src/render_graph.rs`:**
    - Guarded `width.max(1)` and `height.max(1)` in `build_m6_animated_scene_mesh` to prevent division-by-zero `NaN` vertices.
    - Replaced direct vertex slice indexing with `.get(...)` in `reference_m5_render_graph_scene_rgba8` so out-of-bounds triangle indices cannot panic.

12. **`crates/al-rhi/src/enhanced_barriers.rs`:**
    - Switched `TranslationDiagnostics` `u32` counters to `saturating_add(1)` so long-running barrier translators cannot wrap `u32`.

## New Regression & 4x 1,000-Case CPU-Only Fuzz Suite

Added 8 strictly CPU-only integration tests (4 targeted regression suites + 4x 1,000-case deterministic fuzz harnesses, 4,000+ adversarial cases with zero panics and zero GPU device creation) in `crates/al-rhi/tests/entry849_rhi_cpu_alloc_barriers_graph_pm4_fuzz_hardening.rs`:

- `regression_gpu_va_allocator_frame_arena_root_spill`
- `regression_render_graph_enhanced_barriers_cmd_translate`
- `regression_pm4_and_pso_cache_hardening`
- `regression_mip_streamer_drs_watchdog_hardening`
- `fuzz_1000_va_allocator_frame_arena_root_spill` (1,000/1,000 ok)
- `fuzz_1000_render_graph_barriers_cmd_translate` (1,000/1,000 ok)
- `fuzz_1000_pm4_and_pso_cache_deserialization` (1,000/1,000 ok)
- `fuzz_1000_mip_streamer_drs_watchdog` (1,000/1,000 ok)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot5`):**
  - `cargo test -p al-rhi --test entry849_rhi_cpu_alloc_barriers_graph_pm4_fuzz_hardening -j 6 -- --nocapture`: PASS (8/8).
  - `cargo test -p al-rhi --lib -j 6 -- gpu_va:: render_graph:: pm4:: frame_arena:: cmd_translate:: enhanced_barriers:: pso_cache:: allocator:: root_spill:: mip_streamer:: drs:: watchdog:: --skip live_vulkan`: PASS (60/60).
  - `cargo clippy -p al-rhi --lib --test entry849_rhi_cpu_alloc_barriers_graph_pm4_fuzz_hardening -j 6 -- -D warnings`: PASS.
- **WSL (`/home/androtim/al-cache/target-wsl-slot5`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo test -p al-rhi --test entry849_rhi_cpu_alloc_barriers_graph_pm4_fuzz_hardening -j 6 -- --nocapture`: PASS (8/8).
  - `cargo test -p al-rhi --lib -j 6 -- gpu_va:: render_graph:: pm4:: frame_arena:: cmd_translate:: enhanced_barriers:: pso_cache:: allocator:: root_spill:: mip_streamer:: drs:: watchdog:: --skip live_vulkan`: PASS (60/60).
  - `cargo clippy -p al-rhi --lib --test entry849_rhi_cpu_alloc_barriers_graph_pm4_fuzz_hardening -j 6 -- -D warnings`: PASS.
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-849`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-849`: PASS.
