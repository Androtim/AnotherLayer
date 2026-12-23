# Entry 0750: M14 `al-shader` Real DXC SM6.5/SM6.6 Graphics & Compute Stage Audit (`hs_6_5`, `ds_6_5`, `gs_6_5`, `ps_6_5`, `cs_6_6`)

**Date:** 2026-12-23
**Branch:** `entry750-m14-al-shader-dxil-hs-ds-gs-ps-cs66-dxc`
**Milestone:** M14 (real Microsoft DXC SM6.5/SM6.6 graphics and compute pipeline lowering verified against Khronos `spirv-val`)

## Summary

Compiled 10 real HLSL SM6.5 and SM6.6 graphics and compute shaders (`hs_6_5`, `ds_6_5`, `gs_6_5`, `ps_6_5`, `cs_6_6`) using official Microsoft `dxc.exe` (`1.10.2611.19`). Lowered every binary `.dxil` fixture to SPIR-V 1.5 and verified all 10 modules against both internal `validate_spirv` and Khronos `spirv-val.exe --target-env vulkan1.3` (`v2026.6-dev`) plus `spirv-dis.exe`.

The real DXC binary audit uncovered and fixed seven production lowering, bitcode-decoding, and validation bugs in `crates/al-shader/src/dxil.rs`.

## What Was Fixed & Added

### `crates/al-shader/src/dxil.rs`
- **LLVM 3.7 `FUNC_CODE_INST_CMPXCHG` (code 46) bitcode decoding:** Real `dxc.exe` emits record code `46` (`FUNC_CODE_INST_CMPXCHG`) for `cmpxchg` instructions on `groupshared` memory (both 32-bit and 64-bit), whereas `dxil.rs` previously mapped `35/36/37` instead of `36` (`FENCE`), `37` (`CMPXCHG_OLD`), and `46` (`CMPXCHG`). Skipping code `46` caused value-ID drift on all subsequent relative-ID operands in the function, breaking `dx.op.barrier` and atomics right after `InterlockedCompareExchange` on `groupshared` arrays. Updated the function code table and added `read_val_type_pair` parsing for code `46`.
- **Sentinel `start_col = -1` (`u32::MAX`) overflow in `DXOP_LOAD_INPUT` / `DXOP_STORE_OUTPUT`:** Special system-value signature elements (`SV_Barycentrics`, `SV_Coverage`, `SV_DepthGreaterEqual`, `SV_StencilRef`, etc.) carry `start_col = -1` (`u32::MAX`) in DXIL signature metadata. Computing `(s.start_col + col).min(3)` panicked with integer overflow in debug builds when reading `SV_Barycentrics` components `1`/`2`. Guarded `s.start_col < 4` before adding `col`.
- **`TessellationControl` (`hs_6_5`) `OpControlBarrier` memory scope (`VUID-StandaloneSpirv-ExecutionModel-07320`):** Hull shader patch-constant barrier previously emitted `OpControlBarrier(Workgroup, Workgroup, AcquireRelease|WorkgroupMemory)`, which Khronos `spirv-val` rejects in `TessellationControl` under the `GLSL450` memory model. Updated TCS barriers to emit `OpControlBarrier(Workgroup, Invocation, None)`.
- **Fragment `BuiltIn SampleId` / `BuiltIn PrimitiveId` `Flat` decoration (`VUID-StandaloneSpirv-Flat-04744`):** Integer fragment built-in inputs `SampleId` and `PrimitiveId` now carry `OpDecorate Flat`, matching Vulkan SPIR-V requirements.
- **`dx.op.innerCoverage` (opcode 92) -> `BuiltIn FullyCoveredEXT`:** Added `DXOP_INNER_COVERAGE`, `Capability FragmentFullyCoveredEXT` (`5265`), `SPV_EXT_fragment_fully_covered`, and `BuiltIn FullyCoveredEXT` (`5264`) so `SV_InnerCoverage` loads the real hardware coverage boolean instead of folding to `0`.
- **Geometry shader system-value inputs, packed scalar outputs, and `SV_PrimitiveID` output:** Skipped sentinel `start_row == u32::MAX` inputs during generic `Location` variable creation (eliminating bogus `Location 4294967295` variables), stored scalar built-in outputs (`SV_RenderTargetArrayIndex`, `SV_ViewportArrayIndex`, and GS `SV_PrimitiveID`) at component `0` of their shadow vectors regardless of packed signature column, and added `BuiltIn PrimitiveId` output variable support for GS.
- **Multi-stream Geometry shader `OpDecorate Stream N`:** Parsed DXIL signature tag `0` (`OutputStream`) into `DxilSigElem::stream`, keyed multi-stream output locations by `(stream, start_row)`, and emitted `OpDecorate Stream N` on non-zero stream outputs.

## New Real DXC Fixtures & Integration Tests

Added 10 compact real Microsoft `dxc.exe` binary `.dxil` fixtures (3.8 to 6.5 KiB each) under `crates/al-shader/tests/fixtures/entry750/` and integration tests in `crates/al-shader/tests/entry750_dxil_hs_ds_gs_ps_cs66_dxc.rs`:
- `hs_6_5_tri.dxil` / `ds_6_5_tri.dxil`: triangle domain hull + domain shaders (`fractional_odd`, `triangle_cw`, `SV_TessFactor[3]`, `SV_InsideTessFactor`, `SV_OutputControlPointID`, `SV_PrimitiveID`, `SV_DomainLocation`).
- `hs_6_5_quad.dxil` / `ds_6_5_quad.dxil`: quad domain hull + domain shaders (`fractional_even`, `triangle_ccw`, `SV_TessFactor[4]`, `SV_InsideTessFactor[2]`, `SV_DomainLocation`).
- `gs_6_5_layered.dxil`: instanced (`[instance(2)]`) triangle-to-triangle multi-strip GS with `SV_GSInstanceID`, `SV_PrimitiveID` (in + out), `SV_RenderTargetArrayIndex`, and `SV_ViewportArrayIndex`.
- `gs_6_5_multistream.dxil`: dual-stream `PointStream` GS exercising `EmitStream`, `CutStream`, `Capability GeometryStreams`, and `OpDecorate Stream 1`.
- `ps_6_5_eval_depth_ge.dxil`: `SV_Coverage` (in + out), `SV_StencilRef`, `SV_DepthGreaterEqual`, `SV_Barycentrics`, `EvaluateAttributeCentroid`, `EvaluateAttributeAtSample`, `EvaluateAttributeSnapped`, `SampleBias`, `SampleGrad`, `SampleCmpLevelZero`, and `CalculateLevelOfDetail`.
- `ps_6_5_inner_cov_depth_le.dxil`: `SV_InnerCoverage`, `SV_DepthLessEqual`, `SV_SampleIndex`, `SV_IsFrontFace`, and `CalculateLevelOfDetailUnclamped`.
- `cs_6_6_atomics_packed.dxil`: 32-bit and 64-bit `InterlockedAdd/Min/Max/And/Or/Xor/Exchange/CompareExchange` on `RWByteAddressBuffer`, `RWStructuredBuffer`, and `groupshared` arrays, plus `GroupMemoryBarrierWithGroupSync`, `DeviceMemoryBarrier`, `AllMemoryBarrierWithGroupSync`, and SM6.6 packed math (`pack_clamp_s8/u8`, `unpack_s8s32/u8u32`, `dot4add_i8packed/u8packed`).
- `cs_6_6_derivatives.dxil`: SM6.6 compute shader derivatives (`ddx_fine`, `ddy_fine`, `ddx_coarse`, `ddy_coarse`, `Sample`, `CalculateLevelOfDetail`) with `SPV_KHR_compute_shader_derivatives` and `DerivativeGroupQuadsKHR`.

## Verification

- **Khronos `spirv-val.exe --target-env vulkan1.3` (`v2026.6-dev`):** PASS (exit 0 on all 10 emitted `.spv` modules, 0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader -j 2`: PASS.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-750`: PASS.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-750`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader -j 2`: PASS.
