# Entry #870: M14 `al-rhi` Dual-Adapter Timestamp/Occlusion Queries, Bindless Descriptor Arrays + Root Constants, Mip-Biased/Anisotropic Samplers, and Depth Bias + Conservative Depth E2E

**Date:** 2027-01-01
**Branch:** `entry870-m14-rhi-bindless-queries-depthbias-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry870_bindless_queries_depthbias_dual_adapter.rs` verifying four D3D12-on-Vulkan rendering and query pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with capability-gated graceful skipping for headless CI and strict zero-leak teardown verification:

1. **GPU Timestamp + Binary/Exact Occlusion Queries (`entry870_timestamp_and_occlusion_queries_dual_adapter`):**
   - Brackets a non-trivial compute workload (`64x64` `cs_5_0` hash loop) and a depth-tested graphics pass with paired `D3D12_QUERY_TYPE_TIMESTAMP` `EndQuery` markers (`0` and `1`).
   - Executes exact `D3D12_QUERY_TYPE_OCCLUSION` queries on a visible `24x24` quad (`576` samples) vs a depth-occluded `24x24` quad (`0` samples), and `D3D12_QUERY_TYPE_BINARY_OCCLUSION` queries on a visible `16x16` quad (`1`) vs a depth-occluded `16x16` quad (`0`).
   - Resolves all queries into readback buffers via `ResolveQueryData` and verifies monotonic timestamps (`end >= start`, valid `GetTimestampFrequency`), exact occlusion counts (`occ=(576, 0)`), exact binary occlusion flags (`bin=(1, 0)`), `4096/4096` compute output parity, `4096/4096` render-target pixel parity, query heap destruction, and zero-leak teardown.

2. **Bindless Dynamic Texture Array Indexing + 32-bit Root Constants (`entry870_bindless_texture_array_and_root_constants_dual_adapter`):**
   - Uploads 4 distinct `16x16` `R8G8B8A8_UNORM` textures with deterministic per-texel patterns and binds them through a single `Texture2D<float4> g_textures[4] : register(t0)` descriptor array (`D3d12ExecResolvedBinding::DescriptorArray`).
   - Issues 4 quadrant draws in one render pass, changing only the 32-bit root constants (`InlineConstants`: texture index + RGB tint) per draw while keeping the texture array binding fixed.
   - Verifies exact `4096/4096` pixel parity across all 4 quadrants and strict zero-leak teardown on both adapters.

3. **Mipmapped Texture Sampling with Explicit LOD / Mip Bias + Anisotropic/Clamp/Mirror/Border Samplers (`entry870_mip_lod_bias_and_sampler_address_modes_dual_adapter`):**
   - Uploads a 4-level color-coded mipchain (`64x64` red, `32x32` green, `16x16` blue, `8x8` yellow) via `CopyBufferToTexture` (`dst_mip = 0..4`).
   - Verifies both explicit `SampleLevel(g_samp, uv, lod)` (`lod = 0.0, 1.0, 2.0, 3.0`) on the top half and implicit `Sample(g_samp, uv)` with `D3D12_FILTER_ANISOTROPIC` (`max_anisotropy = 8`) and `mip_lod_bias = 0.0, 1.0, 2.0, 3.0` on the bottom half (`4096/4096` exact mip parity).
   - Samples a `4x4` 4-quadrant texture over `UV in [-0.5, 1.5]` across 4 quadrants covering `CLAMP`, `WRAP`, `MIRROR`, and `BORDER` (opaque white border) address modes (`4096/4096` exact pixel parity) and verifies strict zero-leak teardown.

4. **Depth Bias (`DepthBias` + `SlopeScaledDepthBias` + `DepthBiasClamp` + `SetDepthBias`) + Conservative Depth (`SV_DepthGreaterEqual` / `SV_DepthLessEqual`) (`entry870_depth_bias_and_conservative_depth_dual_adapter`):**
   - Renders a sloped base plane (`z` from `0.40` to `0.60`) and 3 coplanar overlapping decals: negative PSO-baked bias (`depth_bias = -10000`, `slope_scaled_depth_bias = -2.0`, `depth_bias_clamp = -0.05`, wins cleanly without acne), positive PSO-baked bias (`+10000`, `+2.0`, `+0.05`, cleanly rejected), and dynamic `SetDepthBias` negative override on a zero-bias PSO (wins cleanly).
   - Compiles HLSL pixel shaders outputting `SV_DepthGreaterEqual` and `SV_DepthLessEqual`, asserts SPIR-V `OpExecutionMode DepthGreater` (`14`) and `OpExecutionMode DepthLess` (`15`), and verifies passing vs failing conservative depth writes against a `z = 0.50` reference plane (`4096/4096` exact pixel parity) plus strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry870_bindless_queries_depthbias_dual_adapter.rs`
- `docs/devlog/entries/0870_m14_rhi_bindless_queries_depthbias_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry870_timestamp_and_occlusion_queries_dual_adapter` | PASS (`delta=11168ns, occ=(576, 0), bin=(1, 0), cs=4096/4096, pixels=4096/4096`) | PASS (`delta=22585455ns, occ=(576, 0), bin=(1, 0), cs=4096/4096, pixels=4096/4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry870_bindless_texture_array_and_root_constants_dual_adapter` | PASS (`pixels=4096/4096`) | PASS (`pixels=4096/4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry870_mip_lod_bias_and_sampler_address_modes_dual_adapter` | PASS (`mip_pixels=4096/4096, addr_pixels=4096/4096, aniso=true`) | PASS (`mip_pixels=4096/4096, addr_pixels=4096/4096, aniso=true`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry870_depth_bias_and_conservative_depth_dual_adapter` | PASS (`pixels=4096/4096, neg_decal=384, dyn_decal=384, ge_pass=288, le_pass=288, clamp=true`) | PASS (`pixels=4096/4096, neg_decal=384, dyn_decal=384, ge_pass=288, le_pass=288, clamp=true`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry870_bindless_queries_depthbias_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.72s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry870_bindless_queries_depthbias_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.89s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-870`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-870`: passed.
