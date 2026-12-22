# Entry 0611: M14/M15 `al-rhi` Live GPU E2E: VRS, Conservative Rasterization, Layered Rendering, and Dynamic State

## Summary
Added a dual-adapter live GPU integration test suite in `crates/al-rhi/tests/entry611_vrs_conservative_layered_dynamic.rs` covering three D3D12 hardware feature areas in `al-rhi`:
1. **Dynamic blend factor and stencil reference across one PSO (`OMSetBlendFactor` and `OMSetStencilRef`):** Pre-fills a `D24_UNORM_S8_UINT` stencil buffer with `1` on the left half and `2` on the right half (color writes masked). Reuses a single graphics PSO across two consecutive draws with different dynamic state: `StencilRef = 1` with `BlendFactor = [0.25, 0.5, 0.75, 1.0]` shades only the left half, and `StencilRef = 2` with `BlendFactor = [0.75, 0.25, 0.5, 1.0]` shades only the right half.
2. **Layered rendering to a 2D texture array (`ArraySize = 3`):** Renders distinct solid red, green, and blue colors into slices `0`, `1`, and `2` both via per-slice RTV binds and via a single-pass vertex shader emitting `SV_RenderTargetArrayIndex` (when `shaderOutputLayer` is supported), then reads back and verifies exact RGBA values for every slice.
3. **Variable Rate Shading (`RSSetShadingRate` `1x1` vs `2x2`) and Conservative Rasterization (`Off` vs `On`):** Queries live adapter capabilities (`supports_fragment_shading_rate`, `supports_conservative_rasterization`, `supports_pipeline_statistics_query`). Compares `1x1` and `2x2` shading-rate passes (including fragment shader invocation counters) and draws a 0.2-pixel-tall sub-pixel triangle between pixel centers under standard and conservative rasterization, checking real hardware coverage on capable adapters and clean fallback elsewhere, with zero leaked resources, slabs, or bytes on teardown.

## Adapter Finding
- No bugs were found in `crates/al-rhi/`; all three feature areas worked out of the box on both adapters with zero resource, slab, or byte leaks on teardown.
- On NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`), both `VK_KHR_fragment_shading_rate` and `VK_EXT_conservative_rasterization` are active: switching `RSSetShadingRate` from `1x1` to `2x2` cut `PSInvocations` from `16384` to `4160`, and conservative rasterization lit `90` pixels for the sub-pixel triangle compared to `0` under standard rasterization.
- On WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`), neither `VK_KHR_fragment_shading_rate` nor `VK_EXT_conservative_rasterization` is advertised; both paths fell back cleanly with exact color output, `PSInvocations = 16384` for both passes, `0` lit pixels for the sub-pixel triangle, and zero errors.

## Verification
- **Windows RTX 4060 Ti** (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo test -p al-rhi --test entry611_vrs_conservative_layered_dynamic -- --nocapture`: 3 passed, 0 failed in 1.47s (`left=[64, 127, 191, 255]`, `right=[191, 64, 127, 255]`; per-slice RTV and `SV_RenderTargetArrayIndex` slices `[255, 0, 0, 255]`, `[0, 255, 0, 255]`, `[0, 0, 255, 255]`; `ps_1x1=16384`, `ps_2x2=4160`; `std_lit=0`, `cons_lit=90`; teardown all zeros).
  - `cargo test -p al-rhi --lib -q`: 303 passed, 0 failed in 58.06s.
- **WSL Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry611_vrs_conservative_layered_dynamic -- --nocapture`: 3 passed, 0 failed in 0.22s (`left=[64, 128, 191, 255]`, `right=[191, 64, 128, 255]`; per-slice RTV and `SV_RenderTargetArrayIndex` slices `[255, 0, 0, 255]`, `[0, 255, 0, 255]`, `[0, 0, 255, 255]`; `ps_1x1=16384`, `ps_2x2=16384`; `std_lit=0`, `cons_lit=0`; teardown all zeros).
  - `cargo test -p al-rhi --lib -q`: 357 passed, 0 failed, 1 ignored in 10.17s.
