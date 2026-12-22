# Entry 607: M12 D3D12 Root Signature 1.1, Direct Root Descriptors, Indexed ExecuteIndirect, and D3D11 Dual-RT Independent Blend & Rasterizer Depth

## Goal

Build and run two standalone Win64 C++ verification apps (compiled with Zig 0.15.2 and Windows SDK `fxc.exe` under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w86_607`) to test real-world D3D12 and D3D11 features end-to-end on AnotherLayer with CPU readback checks and visual PNG capture:

1. `d3d12_rootsig11_indirect_app.exe`:
   - `D3D12SerializeVersionedRootSignature` (`D3D_ROOT_SIGNATURE_VERSION_1_1`) for both compute and graphics root signatures.
   - Direct root descriptors: `SetComputeRootUnorderedAccessView` writing a 16-element `RWStructuredBuffer<uint4>` (64 `uint`s), `SetGraphicsRootConstantBufferView` adding a tint offset, and `SetGraphicsRootShaderResourceView` reading a `StructuredBuffer<float4>`.
   - `CreateCommandSignature` (`D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED`) and `ExecuteIndirect` drawing from a GPU `DEFAULT` argument buffer populated via `CopyBufferRegion` with an `R16_UINT` index buffer, including both a 2-draw batch (`BaseVertexLocation` `0` and `4`) and a second call with a non-zero `ArgumentBufferOffset` and a GPU `CountBuffer` set to `1`.
2. `d3d11_independent_blend_raster_app.exe`:
   - Dual render targets (`RT0` and `RT1`) with `IndependentBlendEnable = TRUE`: `RT0` uses `SRC_ALPHA / INV_SRC_ALPHA` blending while `RT1` overwrites opaquely (`BlendEnable = FALSE`) in the same draw call, followed by a second MRT draw testing independent `RenderTargetWriteMask` (`R`-only on `RT0` vs `ALL` on `RT1`).
   - `D3D11_RASTERIZER_DESC` with `ScissorEnable = TRUE` (`RSSetScissorRects`).
   - `D3D11_CULL_BACK` vs `D3D11_CULL_FRONT` (`FrontCounterClockwise = FALSE`) verifying CW front-facing and CCW back-facing triangle acceptance and rejection.
   - `DepthBias` with coplanar quads at `z = 0.5` under `D3D11_COMPARISON_LESS` (negative bias pulled closer and drawn orange, positive bias pushed back and rejected).

## Results

Both apps passed every CPU readback and visual check on the first pass (after correcting the D3D11 test's expected alpha value for `SrcBlendAlpha = ONE, DestBlendAlpha = ZERO` and opaque overwrite), with zero bugs found in `crates/al-hle/src/d3d12_com.rs` or `crates/al-hle/src/d3d11_com.rs` and zero code changes needed.

### D3D12 Suite (`d3d12_rootsig11_indirect_app.exe`)

- `SUMMARY: passed=6 failed=0`, `exit_code=0`, `hle_calls=64`, `hle_errors=0`, `unresolved=0`, `live_com_leaked=0`, `GPU=llvmpipe (LLVM 21.1.8, 256 bits) (1.4.335)`, `wall=1001.85ms`.
- `[A]` Compute Root Signature 1.1 + `SetComputeRootUnorderedAccessView`: `64/64` `uint` values matched exactly.
- `[B1]` Graphics Root Signature 1.1 CBV + SRV + `ExecuteIndirect` draw 0 (top-left): `got=(255,0,64,255) exp=(255,0,64,255)`.
- `[B2]` Graphics Root Signature 1.1 CBV + SRV + `ExecuteIndirect` draw 1 (top-right): `got=(0,255,64,255) exp=(0,255,64,255)`.
- `[B3]` `ExecuteIndirect` with non-zero `ArgumentBufferOffset` and `CountBuffer=1` draw 2 (bottom-left yellow): `got=(255,255,64,255) exp=(255,255,64,255)`.
- `[B4]` `ExecuteIndirect` with `CountBuffer=1` skipped draw 3 (bottom-right stays clear): `got=(16,24,40,255) exp=(16,24,40,255)`.
- `[B5]` Background clear pixel: `got=(16,24,40,255) exp=(16,24,40,255)`.
- Visual capture (`d3d12_rootsig11_indirect.png`, `512x512`) confirmed the crimson, mint-green, and yellow quads on the dark blue-slate background with the bottom-right corner cleanly empty.

### D3D11 Suite (`d3d11_independent_blend_raster_app.exe`)

- `SUMMARY: passed=10 failed=0`, `exit_code=0`, `hle_calls=147`, `hle_errors=0`, `unresolved=0`, `live_com_leaked=0`, `GPU=llvmpipe (LLVM 21.1.8, 256 bits) (1.4.335)`, `wall=3805.74ms`.
- `[A1]` MRT-2 `IndependentBlendEnable` `RT0` (alpha blended): `got=(128,0,127,128) exp=(128,0,128,128)`.
- `[A2]` MRT-2 `IndependentBlendEnable` `RT1` (opaque overwrite): `got=(255,0,0,128) exp=(255,0,0,128)`.
- `[A3]` MRT-2 `IndependentBlendEnable` `RT0` `WriteMask=R`: `got=(0,0,127,128) exp=(0,0,127,128)`.
- `[A4]` MRT-2 `IndependentBlendEnable` `RT1` `WriteMask=ALL`: `got=(0,255,0,255) exp=(0,255,0,255)`.
- `[B1]` Scissor inside green: `got=(0,255,0,255) exp=(0,255,0,255)`.
- `[B2]` Scissor outside stays blue: `got=(0,0,255,255) exp=(0,0,255,255)`.
- `[C1]` `CULL_BACK` accepts CW yellow, rejects CCW cyan: `got=(255,255,0,255) exp=(255,255,0,255)`.
- `[C2]` `CULL_FRONT` rejects CW magenta, accepts CCW white: `got=(255,255,255,255) exp=(255,255,255,255)`.
- `[D1]` Negative `DepthBias` pulls closer (orange): `got=(255,166,0,255) exp=(255,166,0,255)`.
- `[D2]` Positive `DepthBias` pushed back (stays gray): `got=(79,79,79,255) exp=(79,79,79,255)`.
- Visual capture (`d3d11_independent_blend_raster.png`, `512x512`) confirmed the purple blended left half, dark navy write-masked strip, green scissor rectangle, yellow and white culled triangles, and orange vs gray depth-biased quads.

## Files Touched

- Only `docs/devlog/entries/0607_m12_d3d12_rootsig11_indirect_and_d3d11_blend_raster.md` was added; no runtime or HLE source edits were required.
- Test apps, compiled shaders, logs, and PNG captures are stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w86_607/`.
