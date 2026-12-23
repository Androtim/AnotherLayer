# Entry #739: M14 `al-rhi` Dual-Adapter Amplification + Mesh Shaders, Two-Sided Stencil + D32S8 + SV_Depth + Selective DSV Clears, and UAV Clears + Texture1D/1DArray

**Date:** 2026-12-23
**Branch:** `entry739-m14-rhi-as-ms-stencil-d32s8-uavclear-1d`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry739_as_ms_stencil_d32s8_and_uavclear_1d.rs` verifying three D3D12-to-Vulkan execution paths on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests executed (no skips) and passed on both adapters with zero teardown leaks and no defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry739_as_ms_ps_payload_culling_dual_adapter`:**
   - Compiled `as_6_5` + `ms_6_5` + `ps_6_5` via `al-shader` (`AS_SPIRV_BINDING_OFFSET` for Amplification Shader cbuffer bindings, `PS_SPIRV_BINDING_OFFSET` for Pixel Shader).
   - Ran 8-thread parallel culling in the Amplification Shader over 8 candidate meshlets in a 4x2 grid (5 visible, 3 culled), compacted the surviving meshlets into a non-trivial `MeshletPayload` struct (`bounds`, `colors`, `meshlet_ids`, `surviving_count`), and dispatched `DispatchMesh(s_payload.surviving_count, 1, 1, s_payload)`.
   - Consumed the payload in the Mesh Shader to emit quads and forwarded both colors and `nointerpolation uint meshlet_id` to the Pixel Shader (encoded into alpha).
   - Verified all `4096/4096` pixels on both RTX 4060 Ti and Lavapipe (`2560` surviving pixels with exact RGB + ID-encoded alpha, `1536` culled pixels retaining exact clear color `[16, 24, 48, 255]`).
2. **`entry739_d32s8_two_sided_stencil_selective_clear_and_sv_depth`:**
   - **Two-Sided Stencil + Dynamic `OMSetStencilRef`:** Cleared a `64x64` `D32_FLOAT_S8X24_UINT` target to `(depth=1.0, stencil=10)`, rendered front-facing quads with `FrontFace INCR_SAT` and back-facing quads with `BackFace DECR_SAT` and `BackFace REPLACE` (`SetStencilRef(0x2A)`), producing 4 distinct quadrant stencil values (`0x0C`, `0x07`, `0x0B`, `0x2A`). Switched `SetStencilRef` dynamically inside a single render pass to verify all `4096/4096` pixels.
   - **Selective Depth-Only Clear + PS `SV_Depth` Export:** Executed `ClearDsv` with `D3D12_CLEAR_FLAG_DEPTH` only (`depth=0.8`, `stencil=0xFF` ignored), ran a Pixel Shader exporting `SV_Depth` (`0.25` on the left half passing `< 0.8`, `0.95` on the right half failing `< 0.8` leaving `0.8`), and verified both exported depths and preserved quadrant stencils across all `4096/4096` pixels.
   - **Selective Stencil-Only Clear:** Executed `ClearDsv` with `D3D12_CLEAR_FLAG_STENCIL` only (`depth=0.0` ignored, `stencil=0x55`) and verified both the updated `0x55` stencil and the preserved `0.25` / `0.8` depths across all `4096/4096` pixels.
3. **`entry739_uav_clear_uint_float_and_tex1d_1darray_srv_uav`:**
   - **GPU `ClearUnorderedAccessViewUint` / `ClearUnorderedAccessViewFloat`:** Verified `FillBuffer` on uint (uniform `0xDEADBEEF` + non-uniform 16-byte `uint4`) and float4 buffer UAVs (`128/128` words bit-exact), plus `ClearTextureRegion` full and sub-box uint4/float4 clears on `Texture2D` (`512/512` texels) and 4-slice `Texture2DArray` (`512/512` texels).
   - **`Texture1D` / `Texture1DArray` UAV Read-Write + SRV Sampling:** Cleared `Texture1D` (`16` texels) and `Texture1DArray` (`16x4` texels) via `ClearTextureRegion`, performed in-place read-modify-write in a `cs_6_0` compute shader (`RWTexture1D<float4>` + `RWTexture1DArray<float4>`), transitioned both to `PIXEL_SHADER_RESOURCE`, and sampled them in a `ps_6_0` Pixel Shader (1D LUT lookup on top half, 4-slice array lookup on bottom half). Verified all `2048/2048` RGBA32F pixels on both adapters.
4. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs = 0`, `resident_bytes = 0`, `pending_res = 0`, `pending_slabs = 0`, `tracked = 0`, and `recycled = (0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry739_as_ms_stencil_d32s8_and_uavclear_1d.rs`
- `docs/devlog/entries/0739_m14_rhi_as_ms_stencil_d32s8_uavclear_1d.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry739_as_ms_ps_payload_culling_dual_adapter` | PASS (`mesh=true task=true`, `2560` surviving + `1536` culled = `4096/4096`) | PASS (`mesh=true task=true`, `2560` surviving + `1536` culled = `4096/4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry739_d32s8_two_sided_stencil_selective_clear_and_sv_depth` | PASS (`stage1=4096/4096`, `stage2=4096/4096`, `stage3=4096/4096`) | PASS (`stage1=4096/4096`, `stage2=4096/4096`, `stage3=4096/4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry739_uav_clear_uint_float_and_tex1d_1darray_srv_uav` | PASS (`bufs=128/128`, `tex2d=512/512`, `tex2darr=512/512`, `tex1d+1darr=2048/2048`) | PASS (`bufs=128/128`, `tex2d=512/512`, `tex2darr=512/512`, `tex1d+1darr=2048/2048`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry739_as_ms_stencil_d32s8_and_uavclear_1d -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry739_as_ms_stencil_d32s8_and_uavclear_1d -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-739`: passed.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-739`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry739_as_ms_stencil_d32s8_and_uavclear_1d -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry739_as_ms_stencil_d32s8_and_uavclear_1d -- --nocapture --test-threads=1`: 3 passed, 0 failed.
