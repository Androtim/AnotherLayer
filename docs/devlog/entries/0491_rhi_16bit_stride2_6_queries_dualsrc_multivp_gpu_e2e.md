# Entry #491: Live GPU E2E Verification for SM5 16-Bit Stride 2/6 Atomics, Combined Queries, Dual-Source Blend / Logic Ops / A2C, and Multi-Viewport / Layered RT Array

**Date:** 2026-12-21
**Branch:** `entry491-rhi-16bit-stride2-6-queries-dualsrc-multivp-gpu-e2e` (base `d4e50a8`)
**Scope:** `crates/al-rhi/tests/entry491_16bit_stride2_6_queries_dualsrc_multivp_gpu_e2e.rs`, `docs/devlog/entries/0491_rhi_16bit_stride2_6_queries_dualsrc_multivp_gpu_e2e.md` (zero changes to `crates/al-rhi/src/`, `Cargo.toml`, `Cargo.lock`, `al-shader`, `al-hle`, `al-runtime`, `al-loader`, or `xtask`).

## Summary

Added a 4-test live GPU E2E suite verifying four major `al-rhi` rendering and compute paths end-to-end on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`)**, alongside the Entry #489 regression suite. All four tests passed on both adapters with zero `al-rhi` source fixes required.

## Tests Added (`crates/al-rhi/tests/entry491_16bit_stride2_6_queries_dualsrc_multivp_gpu_e2e.rs`)

1. **`entry491_sm5_16bit_stride2_and_stride6_subword_atomic_gpu_e2e`**
   - Compiles Entry #488's SM5-routed `cs_6_6` HLSL shader with 2-byte structured strides (`uint16_t`, `int16_t`, `float16_t`) and 6-byte stride (`float16_t3`) for both `StructuredBuffer` SRVs and `RWStructuredBuffer` UAVs.
   - Asserts exact DXBC byte strides (`2, 2, 2, 6` for SRV and UAV), confirms zero `OpCapability Float16` / `Int16` leakage, and confirms `OpAtomicAnd` (6) and `OpAtomicOr` (6) are emitted for sub-word writes.
   - Runs 128 parallel GPU threads (`2 x 64`) simultaneously mutating adjacent 16-bit halves inside shared 32-bit words (including cross-word `float16_t3` boundaries where element `i`'s `.z` shares a 32-bit word with element `i+1`'s `.x`).
   - Verifies bit-exact readbacks for all 128 elements (including `-0.0`, `65504.0`, `-32768`, `32767`, and `0.0625`) and confirms 8 trailing `0xDEAD_BEEF` guard words remain untouched.

2. **`entry491_occlusion_pipeline_stats_and_timestamp_queries_gpu_e2e`**
   - Executes `D3D12_QUERY_TYPE_OCCLUSION`, `D3D12_QUERY_TYPE_BINARY_OCCLUSION`, `D3D12_QUERY_TYPE_PIPELINE_STATISTICS`, and `D3D12_QUERY_TYPE_TIMESTAMP` (`BeginQuery` / `EndQuery` / `ResolveQueryData`) in one combined batch over a 64x64 `R8G8B8A8_UNORM` + `D32_FLOAT` target.
   - Draws a 32x32 depth blocker at `z = 0.2`, then wraps a visible 32x32 quad (`z = 0.5`) and a fully occluded 32x32 quad (`z = 0.5`) with all four query types.
   - Asserts exact visible vs occluded counts (`occ=(1024, 0)`, `bin=(1024, 0)`), exact IA/VS counts (`6, 2, 6`), `ps_invocations` (`1024` visible vs `0` occluded), and monotonic non-zero GPU timestamps (`t0 <= t1 <= t2`).

3. **`entry491_dual_source_blend_logic_op_and_alpha_to_coverage_gpu_e2e`**
   - **Dual-source blending:** `SRC1_COLOR` / `INV_SRC1_COLOR` and `SRC1_ALPHA` / `INV_SRC1_ALPHA` over `R8G8B8A8_UNORM` with `src0 = (0.8, 0.6, 0.2, 0.8)`, `src1 = (0.5, 0.25, 0.75, 0.5)`, and `dst = (0.2, 0.4, 0.8, 0.4)` (expected `[128, 115, 89, 153]`, tol `2`).
   - **Output-merger logic ops:** `D3d12ExecLogicOp::Xor` followed by `D3d12ExecLogicOp::And` on both `R8G8B8A8_UNORM` and `R8G8B8A8_UINT` targets cleared to `[0x55, 0xAA, 0x33, 0xCC]`, asserting exact byte-wise outputs `[0x5A, 0x5A, 0x66, 0x66]` (XOR) and `[0x5A, 0x0A, 0x60, 0x24]` (AND).
   - **4x MSAA `AlphaToCoverageEnable`:** Draws four horizontal alpha bands (`0.0, 0.25, 0.5, 1.0`) in solid red over black, resolves to 1x, and verifies strictly increasing sample coverage (`0 < r1 < r2 < 255`).

4. **`entry491_multi_viewport_scissor_and_layered_rtarray_gpu_e2e`**
   - **Multi-viewport + independent multi-scissor:** Single `DrawInstanced(3, 1)` with a Geometry Shader (`gs_5_0`) writing `SV_ViewportArrayIndex` `0..3` into 4 quadrant viewports with 4 inset scissor rects (`4px` border on each side). Verifies exact distinct colors (red, green, blue, yellow) in all 4 quadrant centers and untouched clear black `[0, 0, 0, 255]` in all 4 scissor borders.
   - **Layered `Texture2DArray` rendering:** Single `DrawInstanced(3, 1)` with a Geometry Shader writing `SV_RenderTargetArrayIndex` `0..3` into a 4-slice `R8G8B8A8_UNORM` `Texture2DArray` cleared to 4 distinct per-slice background colors (cyan, magenta, gray, black). Verifies exact foreground and untouched background colors in all 4 slices.

## Note During Test Authoring

- On the first RTX 4060 Ti run, Tests 1, 2, and 4 passed immediately, while Test 3's `R8G8B8A8_UINT` clear passed `f32::from_bits(0x55)` instead of `0x55u8 as f32`. Because `clear_color_value_for_vk_format` in `crates/al-rhi/src/d3d12_vk_exec/ffi.rs` converts `ClearRtv`'s `[f32; 4]` via float-to-uint conversion, the subnormal float clamped to `0`. Switching the test clear value to `[0x55u8 as f32, 0xAAu8 as f32, 0x33u8 as f32, 0xCCu8 as f32]` produced exact `[0x5A, 0x5A, 0x66, 0x66]` and `[0x5A, 0x0A, 0x60, 0x24]` readbacks on both adapters.

## Verification Results

### Static Checks & API Compatibility
- `cargo fmt -p al-rhi -- --check` (Windows `1.98.1-x86_64-pc-windows-gnu`): PASS (`FMT_EXIT=0`)
- `cargo clippy -p al-rhi --tests -- -D warnings` (Windows `1.98.1-x86_64-pc-windows-gnu`): PASS (`WIN_CLIPPY_EXIT=0`, 0 warnings; ran prior to 4 whitespace-only `rustfmt` line wraps)
- `cargo clippy -p al-rhi --tests -- -D warnings` (WSL `rustc 1.100.1`, after `rustfmt`): PASS (0 warnings, 17.56s)
- `cargo check -p al-hle` (WSL `rustc 1.100.1`): PASS (28.59s)

### Live NVIDIA GeForce RTX 4060 Ti
- `entry491_`: **4/4 PASS** (11.60s)
  - Test 1 (`sm5_16bit_stride2_6`): PASS (`count=128 atomic_and=6 atomic_or=6`)
  - Test 2 (`queries_all`): PASS (`occ=(1024,0) bin=(1024,0) pstats_vis_ps=1024 pstats_hid_ps=0 ts=(1797838344464357376,1797838344464362496,1797838344464367616) freq_hz=1000000000`)
  - Test 3 (`dualsrc_logicop_a2c`): PASS (`dual_src=[127, 115, 89, 153]`, UNORM+UINT XOR/AND exact, `a2c=(0,64,127,255)`)
  - Test 4 (`multivp_rtarray`): PASS (4 viewports + 4 scissors exact, 4 slices distinct fg+bg exact)
- `entry489_` regression: **4/4 PASS** (0.94s)

### Live WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`)
- `entry491_`: **4/4 PASS** (0.35s)
  - Test 1 (`sm5_16bit_stride2_6`): PASS (`count=128 atomic_and=6 atomic_or=6`)
  - Test 2 (`queries_all`): PASS (`occ=(1024,0) bin=(1024,0) pstats_vis_ps=1024 pstats_hid_ps=0 ts=(33795657394723,33795669948940,33795683720273) freq_hz=1000000000`)
  - Test 3 (`dualsrc_logicop_a2c`): PASS (`dual_src=[127, 114, 89, 153]`, UNORM+UINT XOR/AND exact, `a2c=(0,64,128,255)`)
  - Test 4 (`multivp_rtarray`): PASS (4 viewports + 4 scissors exact, 4 slices distinct fg+bg exact)
- `entry489_` regression: **4/4 PASS** (0.30s)
