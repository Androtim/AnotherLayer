# Entry #412: Per-Subresource EnhancedBarriers Layout Tracking and Live HLSL Multiview / PerPrimitiveEXT / Wave GPU E2E

- Date: 2026-12-20
- Branch: `entry412-rhi-hlsl-multiview-perprim-wave-subres-barriers` (base `fefaf6f`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0412_rhi_hlsl_multiview_perprim_wave_subres_barriers_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Hardened per-subresource `VkImageLayout` tracking across `EnhancedBarriers` and legacy `ResourceBarrier` paths in `crates/al-rhi/src/d3d12_vk_exec/` using a zero-allocation uniform fast path that splits per `(layer, mip)` only when partial transitions diverge and coalesces back once all subresources match. Added a 4-test live GPU E2E suite verifying unmodified HLSL `PerPrimitiveEXT` Mesh-to-Pixel, pure HLSL `SV_ViewID` multiview (including `ms_6_5` on hardware), SM 6.x Wave intrinsics across `cs_6_5` / `ms_6_5` / `as_6_5 -> ms_6_5` / DXR `lib_6_5`, and partial 4-mip x 2-slice `EnhancedBarriers` ping-pong on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**.

## Per-Subresource Layout Tracking (`crates/al-rhi`)

1. **Split/coalesce layout state (`memory.rs`, `descriptors.rs`, `mod.rs`, `submit.rs`)**:
   - Added `subresource_layouts: Vec<u32>` on `GpuImageRes` alongside `current_layout: u32`, indexed as `layer * mip_levels + mip`. Uniform resources keep `subresource_layouts` empty for zero-allocation O(1) transitions.
   - Added `is_split`, `is_uniform_layout`, `resolve_subrange_bounds`, `subresource_layout`, `uniform_layout_in_range`, `set_whole_layout`, `set_subresource_range_layout`, and `collect_layout_runs` on `GpuImageRes`.
   - `set_subresource_range_layout` splits only when a partial range differs from `current_layout`, ignores no-op partial transitions, and coalesces back to the uniform fast path when all entries converge.
   - `collect_layout_runs` emits contiguous `(base_mip, level_count, base_layer, layer_count, layout)` runs and merges adjacent layers with matching uniform runs.
   - Updated SRV descriptor creation in `descriptors.rs` to resolve layout per bound view subrange via `srv_image_layout_for_subrange`.
   - Updated `submit.rs` auto-transition checks, discard, and depth clear guards plus `mod.rs` present QFOT check to use `is_uniform_layout` / `set_whole_layout`.
2. **Barrier expansion and ordering (`barriers.rs`)**:
   - Replaced whole-image-only tracking in `prepare_enhanced_barriers`, `flush_translated_barrier_batch`, and `emit_translated_barrier_batch` with `expand_and_update_enhanced_image_barriers`.
   - Partial barriers now update only their exact `(mip, layer)` entries in order so chained barriers within a single `EnhancedBarriers` batch see updated `old_layout` values, while whole-image barriers spanning diverged subresources split into per-run `VkImageMemoryBarrier2` entries with each run's true `old_layout` before coalescing back.
   - Preserved `pending_write_stage2` / `pending_write_access2` across partial barriers until a full-image barrier clears them, preventing lost write hazards on sibling subresources.
   - Updated `transition_image_layout_for_queue`, `transition_image_layout`, `queue_image_transition_into_batch`, and `queue_legacy_barrier_into_batch` to emit accurate per-run barriers when an image is split.
   - Added 2 unit tests: `entry412_subresource_layout_split_coalesce_and_runs` and `entry412_expand_enhanced_barriers_splits_tracks_and_preserves_pending_writes`.

## New Live GPU E2E Suite

Added [entry412_hlsl_multiview_perprim_wave_subres_barriers_gpu_e2e.rs](../../../crates/al-rhi/tests/entry412_hlsl_multiview_perprim_wave_subres_barriers_gpu_e2e.rs) (4 tests, zero hand-coded SPIR-V):

1. `entry412_hlsl_per_primitive_ext_mesh_to_ps_gpu_e2e`: Compiles unmodified HLSL `ms_6_5` + `ps_6_5` with both vertex attributes (`uv`, `vtag`) and custom `PerPrimitiveEXT` primitive attributes (`tint`, `mat_id`) across two quads (4 triangles) and verifies exact readback on both RTX 4060 Ti and Lavapipe.
2. `entry412_hlsl_sv_view_id_multiview_and_mesh_gpu_e2e`: Compiles unmodified HLSL `vs_6_5` + `ps_6_5` reading `SV_ViewID` in both stages (plus `ms_6_5` reading `SV_ViewID` where `supports_multiview_mesh_shader()` is true) with `view_mask = 0b1111`, sparse `0b0101` (sentinel preserved on untouched slices), and `ExecuteBundle`.
3. `entry412_sm6_wave_intrinsics_cs_ms_as_dxr_gpu_e2e`: Compiles unmodified HLSL exercising `WaveActiveAllEqual`, `WaveActiveCountBits`, `WavePrefixProduct`, `WaveActiveSum`, and `WaveActiveBallot` across `cs_6_5`, `ms_6_5`, `as_6_5 -> ms_6_5`, and DXR `lib_6_5`, dynamically verified against each adapter's live subgroup width (`wsize=32` on RTX 4060 Ti, `wsize=8` on Lavapipe).
4. `entry412_per_subresource_enhanced_barriers_ping_pong_gpu_e2e`: Exercises a 4-mip x 2-slice 2D array texture with independent per-mip/per-slice `EnhancedBarriers` transitions across UAV write, SRV read -> UAV write (`mip 0` to `mip 1` on slice 0), render-target clear (`mip 0` slice 1), overwrite transfer (`mip 2` slice 1), preserved markers on untouched subresources, and a final split + whole-image `ALL_SUBRESOURCES` convergence pass, asserting bit-exact RGBA8 readback on all 8 subresources across both rounds.

## Verification

- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `mesh=true`, `task=true`, `mv=true`, `mv_mesh=true`, `rt_pipe=true`, Windows GNU `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):
  - `al-rhi` barrier unit tests: **30 passed, 0 failed** (0.39s)
  - `entry412_`: **4 passed, 0 failed, 0 ignored** (1.80s)
  - `entry411_`: **4 passed, 0 failed, 0 ignored** (1.03s)
  - `entry408_`: **4 passed, 0 failed, 0 ignored** (0.59s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true`, `task=true`, `mv=true`, `mv_mesh=false`, `rt_pipe=true`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`):
  - `entry412_`: **4 passed, 0 failed, 0 ignored** (0.65s)
  - `entry411_`: **4 passed, 0 failed, 0 ignored** (0.22s)
  - `entry408_`: **4 passed, 0 failed, 0 ignored** (0.19s)
- Formatting, lint, and policy checks:
  - `cargo fmt -p al-rhi -- --check`: PASS
  - `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
  - Policy check: zero em dashes, zero banned words/identifiers, and strictly scoped to `crates/al-rhi/**` and `docs/devlog/entries/0412_*.md`.
