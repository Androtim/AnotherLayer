# Entry #697: Fix `vulkan_3d.rs` Overflow Panic and Dual-Adapter Stencil Ref, Clip Distance, and FP16 Bilinear UAV Tests

**Date:** 2026-12-23
**Branch:** `entry697-m14-rhi-fix-rerun-vulkan3d-overflow-and-stencil-clip-fp16`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84 and fixes the Entry #692 `rerun.exe` panic)

## Summary

- **Fixed `crates/al-rhi/src/vulkan_3d.rs:622:28` (`attempt to multiply with overflow`) uncovered during Entry #692 `AL_HEADLESS=1 rerun.exe` startup:**
  - Root cause: `reference_3d_scene_with_clear_and_mesh_rgba8` snapped projected screen-space coordinates to `i64` (`SUB = 256`) and evaluated the signed area and 2D edge equations (`(qx2 - qx1) * (cy - qy1) - (qy2 - qy1) * (cx - qx1)`) using unchecked `i64` arithmetic without validating `clip_pos[3]`, finiteness, coordinate range, or index bounds. Extreme screen-space coordinates overflowed `i64` at line 622 column 28.
  - Fix: promoted subpixel coordinates and edge evaluation to `i128` with `checked_sub`, `checked_mul`, `checked_neg`, and `checked_add`, guarded `clip_pos[3] != 0.0`, `inv_w.is_finite()`, `z.is_finite()`, `MAX_COORD_PX = 1.0e12`, vertex index bounds, and bounding-box clamping via `div_euclid(SUB)`. Also audited and hardened nearby multiplications and index math in `build_m4_3d_texture_rgba8`, `sample_texture_bilinear_repeat` (zero-size guard, `rem_euclid(1.0)` repeat wrap, checked byte offset, `wrapping_add(1)`), `check_depth_occlusion_inversions` (tiny-target guard `w < 5 || h < 5` and checked offset math), and `execute_rdna2_3d_graphics_with_assets` (checked `fb_bytes`, `chunk_bytes`, `this_bytes`, and SPIR-V `code_size`). Kept full Rust 1.80.0 MSRV compatibility.
  - Regression unit test added: `reference_3d_scene_handles_extreme_and_invalid_coordinates_without_overflow`, verifying a huge Y-down CCW triangle (`1e8` clip-space coordinates) rasterizes cleanly without overflow, and degenerate/huge/zero-`w`/tiny-`w`/NaN/Inf/out-of-bounds inputs skip cleanly without panicking.
- **Note on Entry #692 `rerun.exe` WSL repro:** The cached binary was located at `/mnt/d/AnotherLayer-cache/wsl-test-apps/w107_692/apps/rerun/rerun.exe`. Running `AL_HEADLESS=1` with the pre-existing `target-wsl-slot2/debug/al-run --no-gpu` started the relay server and logged `libEGL warning: failed to open /dev/dri/renderD128: Permission denied`, then waited until the timeout (`10s` and `20s`) without reproducing the panic within that window.
- **Added Dual-Adapter Integration Test (`crates/al-rhi/tests/entry697_stencil_ref_clip_distance_and_fp16_storage.rs`)** verified on both NVIDIA GeForce RTX 4060 Ti and WSL Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`):
  1. **Dynamic `OMSetStencilRef` + `INCR_SAT` Multi-Pass Stencil Masking (`test_entry697_dynamic_stencil_ref_incr_sat_multipass`):** Drew 3 overlapping pixel-aligned quads onto a `64x64` `D24_UNORM_S8_UINT` depth-stencil target (auto-promoted to `D32_FLOAT_S8X24_UINT` when needed) with `ALWAYS` / `INCR_SAT` (`color_write_mask = 0`), then bound a single `EQUAL` / `KEEP` color PSO and issued 3 fullscreen draws with dynamic `SetStencilRef(1)`, `(2)`, `(3)` outputting red, green, and blue. Exact match across all 4,096 pixels (`counts=[2048, 1280, 512, 256]`, `max_diff=0`).
  2. **User Clip Plane (`test_entry697_user_clip_distance_diagonal`):** Drew a fullscreen quad with `SV_ClipDistance0 = pos.x + pos.y` onto a `64x64` `R8G8B8A8_UNORM` target cleared to `[15, 25, 35, 255]`, confirming `shaderClipDistance`, SPIR-V `ClipDistance` capability and `BuiltIn ClipDistance` decoration. All pixels strictly inside the kept half-plane (`clip > 0.15`) matched `[240, 120, 40, 255]` (`kept=1770`, `max_diff=0`) and all pixels strictly inside the clipped half-plane (`clip < -0.15`) remained `[15, 25, 35, 255]` (`clipped=1770`, `max_diff=0`).
  3. **FP16/FP32 Bilinear `SampleLevel` -> `RWTexture2D<float4>` UAV Compute Verification (`test_entry697_fp16_bilinear_samplelevel_to_uav`):** Uploaded a `4x4` `R16G16B16A16_FLOAT` texture with distinct exact dyadic IEEE-754 half-float values, ran a compute shader sampling fractional coordinates (`0.0`, `0.25`, `0.50`, `0.75`) via linear `SampleLevel` into a `12x12` `R32G32B32A32_FLOAT` `RWTexture2D<float4>`, and verified all 576 scalar outputs against the CPU bilinear reference (`max_err=0.000000`, well below `2e-3`).
  4. **Zero-Leak Teardown:** Every test asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/src/vulkan_3d.rs`
- `crates/al-rhi/tests/entry697_stencil_ref_clip_distance_and_fp16_storage.rs`
- `docs/devlog/entries/0697_m14_rhi_fix_rerun_vulkan3d_overflow_and_stencil_clip_fp16.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `test_entry697_dynamic_stencil_ref_incr_sat_multipass` | PASS (`counts=[2048, 1280, 512, 256]`, `max_diff=0`) | PASS (`counts=[2048, 1280, 512, 256]`, `max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `test_entry697_user_clip_distance_diagonal` | PASS (`kept=1770`, `clipped=1770`, `max_diff=0`) | PASS (`kept=1770`, `clipped=1770`, `max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `test_entry697_fp16_bilinear_samplelevel_to_uav` | PASS (`checked=576`, `max_err=0.000000`) | PASS (`checked=576`, `max_err=0.000000`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`):
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only).
  - `cargo test -p al-rhi --test entry697_stencil_ref_clip_distance_and_fp16_storage -- --nocapture`: passed (`3 passed; 0 failed; 0 ignored; 1.19s`).
  - `cargo test -p al-rhi --lib -q`: passed (`307 passed; 0 failed; 0 ignored; 57.80s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`0` warnings).
  - `cargo test -p al-rhi --test entry697_stencil_ref_clip_distance_and_fp16_storage -- --nocapture`: passed (`3 passed; 0 failed; 0 ignored; 0.25s`).
  - `cargo run -p xtask -- policy`: `PASS (1319 files scanned under /mnt/d/AnotherLayer-wt-697)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-697)`.
