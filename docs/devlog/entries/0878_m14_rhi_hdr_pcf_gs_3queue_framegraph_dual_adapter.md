# Entry #878: M14 `al-rhi` Dual-Adapter HDR Bloom + ACES Tone-Map Chain, Shadow Map PCF `SampleCmpLevelZero`, Geometry Shader Billboard Expansion, and 3-Queue Timeline Frame Graph E2E

**Date:** 2027-01-01
**Branch:** `entry878-m14-rhi-hdr-pcf-gs-3queue-framegraph-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry878_hdr_pcf_gs_3queue_framegraph_dual_adapter.rs` verifying four end-to-end D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **HDR `R16G16B16A16_FLOAT` Render -> Bright-Pass Threshold + `2x` Downsample Bloom -> ACES Filmic Tone-Map (`entry878_hdr_bloom_aces_tonemap_chain_dual_adapter`):**
   - Renders super-bright emissive geometry (`> 4.0` radiance) and mid-tone (`0.5`) geometry over dark ambient clear into a `64x64` `R16G16B16A16_FLOAT` HDR render target.
   - Dispatches a compute shader (`cs_5_0`) computing a `2x` downsampled bright-pass threshold (`> 1.0`) plus `3x3` box-filter blur into a `32x32` `R16G16B16A16_FLOAT` bloom `RWTexture2D` (`StorageImage`).
   - Composites the HDR buffer with the bilinearly upsampled bloom halo and applies Narkowicz ACES filmic tone-mapping into a `64x64` `R8G8B8A8_UNORM` target.
   - Confirms visible halo bleed outside emissive borders (`[203, 168, 95, 255]` vs unbloomed `[157, 126, 95, 255]`), smooth HDR compression on the emissive core (`[252, 243, 157, 255]`), `4096/4096` pixel parity (`<= 1 LSB`) against CPU reference, and zero-leak teardown.

2. **Depth-Only Shadow Pass (`D32_FLOAT`/`R32_TYPELESS` and `D24_UNORM_S8_UINT`/`R24G8_TYPELESS`) -> Hardware PCF `SampleCmpLevelZero` Receiver Pass (`entry878_shadow_map_pcf_sample_cmp_level_zero_dual_adapter`):**
   - Renders a depth-only occluder quad (`ps_spirv: None`, `num_rts: 0`) at `z = 0.40` into a `64x64` shadow map cleared to `1.0`.
   - Transitions `DEPTH_WRITE -> PIXEL_SHADER_RESOURCE` and samples the shadow map with a hardware comparison sampler (`D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT`, `LESS_EQUAL`) via `SampleCmpLevelZero`.
   - Exercises both `R32_TYPELESS`/`D32_FLOAT`/`R32_FLOAT` and `R24G8_TYPELESS`/`D24_UNORM_S8_UINT`/`R24_UNORM_X8_TYPELESS` depth formats and verifies `4096/4096` pixel parity (`<= 1 LSB`) across all `3007` lit, `961` shadowed, `124` soft penumbra edge (`0.5`), and `4` soft penumbra corner (`0.75`) pixels, plus zero-leak teardown.

3. **Geometry Shader (`gs_5_0`) Point-to-Quad Billboard Expansion (`entry878_geometry_shader_billboard_expansion_dual_adapter`):**
   - Submits 4 point vertices (`D3D_PRIMITIVE_TOPOLOGY_POINTLIST`) carrying center position, RGBA color, and NDC half-extents.
   - Expands each point into a 4-vertex (2-triangle) colored billboard quad in `gs_5_0` via `TriangleStream::Append` + `RestartStrip`.
   - Verifies `4096/4096` pixel parity (`1024` billboard pixels across 4 `16x16` quads + background) and zero-leak teardown (skipping cleanly if an adapter lacks `geometryShader`).

4. **3-Queue Timeline Frame Graph (`Copy` -> `Compute` -> `Direct`) (`entry878_three_queue_timeline_frame_graph_dual_adapter`):**
   - Chains three queue batches via monotonic `VK_KHR_timeline_semaphore` waits and signals:
     - `Copy` queue uploads a `64x64` albedo texture and lighting config buffer, signaling value `1`.
     - `Compute` queue waits on `1` and writes a `64x64` procedural hash-noise + radial point-light lightmap into an `R16G16B16A16_FLOAT` `RWTexture2D`, signaling value `2`.
     - `Direct` queue waits on `2`, composites albedo and lightmap into a `64x64` `R8G8B8A8_UNORM` target, and copies to readback, signaling value `3`.
   - Verifies completed timeline fence value `3`, `4096/4096` pixel parity (`<= 1 LSB`) against CPU reference, and zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry878_hdr_pcf_gs_3queue_framegraph_dual_adapter.rs`
- `docs/devlog/entries/0878_m14_rhi_hdr_pcf_gs_3queue_framegraph_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry878_hdr_bloom_aces_tonemap_chain_dual_adapter` | PASS (`pixels=4096/4096, max_diff=1 LSB`) | PASS (`pixels=4096/4096, max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry878_shadow_map_pcf_sample_cmp_level_zero_dual_adapter` | PASS (`D32_FLOAT` + `D24_UNORM_S8_UINT`, `4096/4096`, `max_diff=1 LSB`) | PASS (`D32_FLOAT` + `D24_UNORM_S8_UINT`, `4096/4096`, `max_diff=0 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry878_geometry_shader_billboard_expansion_dual_adapter` | PASS (`pixels=4096/4096, billboards=1024 px, max_diff=1 LSB`) | PASS (`pixels=4096/4096, billboards=1024 px, max_diff=0 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry878_three_queue_timeline_frame_graph_dual_adapter` | PASS (`fence=3, pixels=4096/4096, max_diff=1 LSB`) | PASS (`fence=3, pixels=4096/4096, max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry878_hdr_pcf_gs_3queue_framegraph_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.80s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry878_hdr_pcf_gs_3queue_framegraph_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.60s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-878`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-878`: passed.
