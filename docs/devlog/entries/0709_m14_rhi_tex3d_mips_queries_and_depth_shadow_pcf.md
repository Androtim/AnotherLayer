# Entry #709: M14 `al-rhi` Dual-Adapter Verification for `Texture3D` Multi-Mip Sampling, Pipeline Statistics and Timestamp Queries, and `R32_TYPELESS` Depth-to-SRV Shadow PCF

**Date:** 2026-12-23
**Branch:** `entry709-m14-rhi-tex3d-mips-queries-and-depth-shadow-pcf`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry709_tex3d_mips_queries_and_depth_shadow_pcf.rs` verifying three D3D12-to-Vulkan graphics and query paths directly on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests passed on both adapters on the first run with zero leaks and zero production bugs surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry709_tex3d_multimip_upload_and_sample_level_dual_adapter`:** Created an `8x8x4` `R8G8B8A8_UNORM` 3D volume texture with 2 mip levels (mip 0 `8x8x4`, mip 1 `4x4x2`), uploaded distinct solid RGBA colors per Z slice for both mip levels via `CopyBufferToTexture` (multi-slice `depth=4` and `depth=2` transfers), transitioned to `PIXEL_SHADER_RESOURCE`, and sampled every Z slice across both `lod = 0.0` and `lod = 1.0` via `Texture3D::SampleLevel` into a `32x16` target. All `512/512` pixels matched exact expected colors on both adapters with zero cross-slice bleed.
2. **`entry709_pipeline_stats_and_timestamps_dual_adapter`:** Recorded a Direct graphics draw of 4 non-overlapping `16x16` quads (8 triangles, 24 vertices) bracketed by `D3D12_QUERY_TYPE_PIPELINE_STATISTICS` and `D3D12_QUERY_TYPE_TIMESTAMP` queries, followed by a compute dispatch (`2x1x1` groups of `[numthreads(8, 4, 1)]` = 64 invocations) bracketed by a second pair of stats and timestamp queries. Resolved both heaps via `ResolveQueryData` into readback buffers and verified rendered quad pixels, compute output words (`1..=64`), exact counters (`IAVertices=24`, `IAPrimitives=8`, `VSInvocations=24`, `PSInvocations=1024`, `CSInvocations=64`), `timestamp_frequency(Direct) = 1_000_000_000 Hz`, and monotonic `end_ts >= start_ts` on both adapters.
3. **`entry709_r32_typeless_depth_to_srv_sample_cmp_pcf_dual_adapter`:** Created an `R32_TYPELESS` `32x32` depth texture (`is_depth=true`), cleared it to `1.0`, rendered a left-half blocker quad at `z = 0.25` via a `D32_FLOAT` DSV, transitioned `DEPTH_WRITE -> PIXEL_SHADER_RESOURCE`, and sampled it in a second pass via an `R32_FLOAT` SRV with a linear `SamplerComparisonState` (`LESS_EQUAL`) at reference depth `z_ref = 0.5`. Verified shadowed left half (`0`), lit right half (`255`), and smooth PCF interpolation across the `x=15|16` blocker seam (`127/255` on RTX 4060 Ti, `128/255` on Lavapipe).
4. **Zero-Leak Teardown:** Every test asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry709_tex3d_mips_queries_and_depth_shadow_pcf.rs`
- `docs/devlog/entries/0709_m14_rhi_tex3d_mips_queries_and_depth_shadow_pcf.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry709_tex3d_multimip_upload_and_sample_level_dual_adapter` | PASS (`512/512 px exact`) | PASS (`512/512 px exact`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry709_pipeline_stats_and_timestamps_dual_adapter` | PASS (`IAV=24 IAP=8 VS=24 PS=1024 CS=64`, `freq=1GHz`, `gfx_dt=7392`, `cs_dt=7168`) | PASS (`IAV=24 IAP=8 VS=24 PS=1024 CS=64`, `freq=1GHz`, `gfx_dt=33004924`, `cs_dt=399005`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry709_r32_typeless_depth_to_srv_sample_cmp_pcf_dual_adapter` | PASS (`left=0`, `right=255`, `seam_pcf=127/255`) | PASS (`left=0`, `right=255`, `seam_pcf=128/255`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo test -p al-rhi --test entry709_tex3d_mips_queries_and_depth_shadow_pcf -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (3.15s).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (1m 52s; exFAT hard-link fallback notices only).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry709_tex3d_mips_queries_and_depth_shadow_pcf -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (0.68s).
  - `cargo fmt --all -- --check`: passed (after fixing one line wrap in the new test file).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (2m 47s).
  - `cargo run -p xtask -- policy`: `PASS (1335 files scanned under /mnt/d/AnotherLayer-wt-709)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-709)`.
