# Entry #447: Live RTX 4060 Ti and WSL Lavapipe GPU E2E for Binary DXIL RayQuery, MSAA/Coverage/Conservative Depth, Multi-Mip EnhancedBarriers, and 64-Bit QueryHeap Offsets

- Date: 2026-12-21
- Branch: `entry447-rhi-dxil-rayquery-msaa-coverage-depth-async-compute-gpu-e2e` (base `3ae3d96`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0447_rhi_dxil_rayquery_msaa_coverage_depth_async_compute_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched; zero `crates/al-rhi/src` fixes needed)

## Summary

Added a 4-test live GPU E2E suite in [entry447_dxil_rayquery_msaa_coverage_depth_async_compute_gpu_e2e.rs](../../../crates/al-rhi/tests/entry447_dxil_rayquery_msaa_coverage_depth_async_compute_gpu_e2e.rs) verifying Entry #446's binary DXIL SM 6.5 inline `RayQuery` lowering (`cs_6_5`, `ps_6_5`, and `ms_6_5`), `Texture2DMS` / `Texture2DMSArray` `Load` + `GetDimensions`, `SV_Coverage` input/output masking, conservative depth outputs (`SV_DepthGreaterEqual` / `SV_DepthLessEqual`), a graphics-to-compute-to-graphics 4-mip `EnhancedBarriers` downsample chain, and 64-bit `QueryHeap` resolves at non-zero offsets inside a single sentinel-guarded readback buffer. All 4 `entry447_` tests and all 4 `entry444_` tests passed on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**.

## Tests Added

1. `entry447_binary_dxil_rayquery_cs65_ps65_ms65_gpu_e2e`:
   - Builds live 2-geometry BLAS (geometry 0 opaque square `[0,2]x[0,2]` at `z = 2.0`, geometry 1 non-opaque triangle `[3,5]x[0,2]` at `z = 1.0`) and 2-instance TLAS (`customId = 42` at identity, `customId = 99` translated `+10.0` in X).
   - Drives binary DXIL SM 6.5 containers exercising all 14 Entry #446 RayQuery intrinsics across `cs_6_5` (opaque hits on instance 0 prim 0, instance 0 prim 1, instance 1 prim 0; non-opaque commit; non-opaque abort; miss), `ps_6_5` (non-opaque commit with UAV and `SV_Target0` readback), and `ms_6_5` (mesh shader emitting a valid fullscreen triangle via `storeVertexOutput` opcode `171`, `setMeshOutputCounts`, and `emitIndices`, checking both UAV ray results and rasterized RTV output).
   - Gated cleanly on `supports_hardware_ray_query()` and `supports_mesh_shader()`.
   - Guards `Committed*` intersection queries behind `CommittedStatus == 1` per the `VK_KHR_ray_query` spec, preventing a null-intersection dereference SIGSEGV on Mesa Lavapipe during misses and aborted non-opaque rays.

2. `entry447_msaa_load_getdims_coverage_conservative_depth_gpu_e2e`:
   - Renders distinct per-sample colors into 4x MSAA `Texture2D` (`4x4`) and 2-layer `Texture2DArray` (`4x4x2`) targets using `SV_SampleIndex`, then reads them back in `cs_6_6` via `GetDimensions` and `Load(coord, sampleIndex[, constOffset])`, verifying exact dimensions and per-sample/per-layer/per-offset RGBA8 values.
   - Verifies `SV_Coverage` input (`0xF` union via `InterlockedOr` so `llvmpipe` diagonal `x == y` split invocations combine cleanly, matching `entry405_`) and output `SampleMask` masking off specific 4x MSAA samples (clear red, write green with `0x5`, write blue with `0x8` -> `[green, red, green, blue]`).
   - Verifies `SV_DepthGreaterEqual` and `SV_DepthLessEqual` conservative depth outputs against a cleared `D32_FLOAT` (`0.5`) depth target with `LESS` reject/accept probes on individual pixels (`0.7` rejected, `0.4` stored and bracketed by `0.35`/`0.45`, `0.45` rejected against `0.4`, `0.25` stored and bracketed by `0.20`/`0.30`).

3. `entry447_multimip_render_enhanced_barrier_compute_downsample_sample_gpu_e2e`:
   - Renders 4 distinct quadrant colors to mip 0 (`16x16`) on a 4-mip `RGBA8_UNORM` texture, transitions each mip via per-mip `EnhancedBarriers` (`RENDER_TARGET -> SHADER_RESOURCE`, `UNDEFINED -> UNORDERED_ACCESS`, `UNORDERED_ACCESS -> SHADER_RESOURCE`), downsamples `0 -> 1 -> 2 -> 3` in compute using a 2x2 box filter, transitions to `PIXEL_SHADING`, and samples all 4 mip levels in `ps_6_6` with both `SampleLevel` and `SampleGrad` (plus direct mip 3 `CopyTextureToBuffer` verification).

4. `entry447_queryheap_64bit_nonzero_offsets_single_buffer_gpu_e2e`:
   - Pre-fills a 512-byte readback buffer with `0xA5` sentinels and resolves all 4 query types into non-overlapping non-zero offsets: `OCCLUSION` at `16`, `BINARY_OCCLUSION` at `48`, `TIMESTAMP` at `80`, and `PIPELINE_STATISTICS` (visible + occluded slots) at `128`.
   - Verifies visible `128` vs occluded `0` occlusion counts, binary occlusion `> 0` vs `0`, monotonic nonzero timestamps (`t0 <= t1 <= t2` and `t2 > t0`), exact `IAVertices`/`IAPrimitives`/`VSInvocations`/`PSInvocations` counters, and untouched `0xA5` sentinels in every prefix, gap, and suffix byte range.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `rq=true`, `mesh=true`, `stats=true`, `ts_bits=64`):
  - `entry447_`: **4 passed, 0 failed, 0 ignored** (0.87s; `t=[1797809722829747328, 1797809722829758464, 1797809722829760512]`, `elapsed=0.013184ms`, `stats_vis=[6, 2, 6, 0, 0, 2, 2, 128, 0, 0, 0]`, `stats_hid=[6, 2, 6, 0, 0, 2, 2, 0, 0, 0, 0]`)
  - `entry444_`: **4 passed, 0 failed, 0 ignored** (0.74s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `rq=true`, `mesh=true`, `stats=true`, `ts_bits=64`):
  - `entry447_`: **4 passed, 0 failed, 0 ignored** (0.36s; `t=[5018875479900, 5018879925583, 5018880643636]`, `elapsed=5.163736ms`, `stats_vis=[6, 2, 6, 0, 0, 2, 2, 128, 0, 0, 0]`, `stats_hid=[6, 2, 6, 0, 0, 2, 2, 0, 0, 0, 0]`)
  - `entry444_`: **4 passed, 0 failed, 0 ignored** (0.44s)
