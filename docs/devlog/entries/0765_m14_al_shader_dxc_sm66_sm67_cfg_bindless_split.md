# Entry #765: M14 `al-shader` Real DXC SM6.6/SM6.7 Bindless, Compute Derivs, CFG Audit & `dxil.rs` Split

**Date:** 2026-12-23
**Branch:** `entry765-m14-al-shader-dxc-sm66-sm67-cfg-bindless-split`
**Milestone:** M14 (modular split of `dxil.rs` below 820 KiB plus real Microsoft DXC SM6.6/SM6.7 bindless, compute derivatives, barycentric vertex attribute pulling, SM6.7 `SampleCmpLevel` / `QuadAny` / `QuadAll`, and `-O3`/`-Od` complex CFG audit verified against Khronos `spirv-val`)

## Summary

1. **Modular `dxil.rs` split (`crates/al-shader/src/dxil_parse.rs`, `crates/al-shader/src/dxil_bindings.rs`):** Extracted two cohesive submodules out of `crates/al-shader/src/dxil.rs` (previously ~917.5 KiB on Windows CRLF, approaching `xtask`'s 1 MiB source-file cap) with zero behavioral regressions:
   - `dxil_parse.rs` (~101.7 KiB): LLVM 3.7 IR data types, bitcode block decoders (`TYPE_BLOCK`, `CONSTANTS_BLOCK`, `VALUE_SYMTAB_BLOCK`, `METADATA_BLOCK`, `FUNCTION_BLOCK`), `!dx.entryPoints` / `!dx.resources` / signature parsers, and `parse_dxil_module` / `parse_dxil_module_for_entry`.
   - `dxil_bindings.rs` (~57.0 KiB): resource slot resolution, `DxilBindingPlan`, `collect_dxil_bindings`, SM6.6 bindless descriptor-heap usage analysis (`BindlessHeapResKind`, `BindlessUsageInfo`), `extract_dxil_spirv_bindings_and_wg`, and `extract_dxil_bitcode_slice`.
   - `dxil.rs` dropped from ~917.5 KiB to ~749.7 KiB on Windows CRLF (well below the 820 KiB target and 1 MiB policy limit).

2. **Real Microsoft DXC SM6.6/SM6.7 + Khronos `spirv-val` + `spv_opt` audit:** Authored and compiled 10 real HLSL SM6.6 and SM6.7 shaders (`cs_6_6`, `ps_6_6`, `cs_6_7`, `ps_6_7`, including both `-O3` and `-Od` builds for complex structured control flow) using official Microsoft `dxc.exe` (`v1.10.2611`). Translated every real `.dxil` fixture through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted SPIR-V module, and validated all 20 SPIR-V modules (10 raw + 10 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

The audit exposed and fixed three real translator gaps in `dxil.rs` and `dxil_consts.rs`:
1. **SM6.7 `DXOP_SAMPLE_CMP_LEVEL` (`224`, `SampleCmpLevel`) (`crates/al-shader/src/dxil.rs`, `crates/al-shader/src/dxil_consts.rs`):** `dx.op.sampleCmpLevel` was previously unimplemented and silently fell through to the unknown-opcode fallback returning `0.0`. Added `DXOP_SAMPLE_CMP_LEVEL = 224` (with name inference and `spec_audit_dxop_table` registration) and wired it to emit `OpImageSampleDrefExplicitLod` (or `OpImageSparseSampleDrefExplicitLod` for sparse residency) using the explicit `lod` operand (`args[11]`).
2. **SM6.6 compute shader implicit-LOD sampling under `DerivativeGroupQuadsKHR` (`crates/al-shader/src/dxil.rs`):** `DXOP_SAMPLE` and `DXOP_SAMPLE_BIAS` previously checked `self.module.stage != ShaderStage::Fragment` and unconditionally downgraded compute-stage `Sample` / `SampleBias` to `OpImageSampleExplicitLod`, discarding quad derivatives even when `SPV_KHR_compute_shader_derivatives` (`DerivativeGroupQuadsKHR`) was active. Updated pre-scan to enable `uses_compute_derivs` for quad-aligned (`numthreads` X and Y multiples of 2) compute/mesh/amplification shaders using `DXOP_SAMPLE`, `DXOP_SAMPLE_BIAS`, `DXOP_SAMPLE_CMP`, or `DXOP_CALCULATE_LOD`, and updated sampling lowering to emit real `OpImageSampleImplicitLod` when `uses_compute_derivs` is active.
3. **SM6.1+ `DXOP_ATTRIBUTE_AT_VERTEX` (`137`, `GetAttributeAtVertex`) + `PerVertexKHR` (`crates/al-shader/src/dxil.rs`, `crates/al-shader/src/dxil_consts.rs`):** `dx.op.attributeAtVertex` was previously unimplemented and returned `0.0`. Added `DXOP_ATTRIBUTE_AT_VERTEX = 137` and `DEC_PER_VERTEX_KHR = 5285`, tracked per-vertex fragment input locations in the pre-scan pass, emitted `SPV_KHR_fragment_shader_barycentric` + `FragmentBarycentricKHR` + `OpTypeArray %v4f32 3` `Input` variables decorated with `PerVertexKHR` (replacing conflicting `Flat` decorations), and lowered `GetAttributeAtVertex` via clamped `OpAccessChain` + `OpLoad` + `OpCompositeExtract`.

## New Real DXC Fixtures & Integration Tests

Added 10 compact real Microsoft `dxc.exe` binary `.dxil` fixtures (4.6 to 6.2 KiB each) under `crates/al-shader/tests/fixtures/entry765/` and deterministic structural plus `spirv-val` integration tests in `crates/al-shader/tests/entry765_dxc_sm66_sm67_cfg_bindless_audit.rs`:

- `cs_6_6_bindless_mixed.dxil`: SM6.6 `ResourceDescriptorHeap` + `SamplerDescriptorHeap` mixed multi-type dynamic indexing (`Texture2D`, `RWTexture2D`, `StructuredBuffer`, `ByteAddressBuffer`, `ConstantBuffer`, `SamplerState`) in compute with `NonUniformResourceIndex`.
- `ps_6_6_bindless_mixed.dxil`: SM6.6 `ResourceDescriptorHeap` + `SamplerDescriptorHeap` mixed multi-type dynamic indexing in pixel shader with implicit-LOD `Sample`, `NonUniformResourceIndex`, and `RWTexture2D` side-effect write.
- `cs_6_6_compute_derivs.dxil`: SM6.6 `[WaveSize(32)]` + `[numthreads(8,8,1)]` compute shader derivatives (`ddx`, `ddy`, `fwidth`, `Sample`, `SampleBias`, `CalculateLevelOfDetail`, `CalculateLevelOfDetailUnclamped`).
- `ps_6_6_bary_helper.dxil`: SM6.6 pixel shader `SV_Barycentrics`, `GetAttributeAtVertex` on `nointerpolation` vertex attributes (`COLOR0`, `NORMAL0`), `IsHelperLane()`, and `WaveActiveCountBits`.
- `cs_6_7_quad_wave_rawbuf.dxil`: SM6.7 `QuadAny`, `QuadAll`, `WaveActiveCountBits`, `RWTexture2DArray<uint>` & `RWTexture3D<uint>` atomics (`InterlockedAdd`, `InterlockedMax`, `InterlockedCompareExchange`), and vectorized `ByteAddressBuffer.Load4` / `RWByteAddressBuffer.Store4` / `Load<float4>` / `Store<float4>`.
- `ps_6_7_samplecmplevel_quad.dxil`: SM6.7 `SampleCmpLevel` across `Texture2D`, `Texture2DArray`, and `TextureCube`, plus `QuadAny`, `QuadAll`, `WaveActiveCountBits`, and `RWTexture2DArray<uint>` atomic updates.
- `cs_6_6_cfg_complex_o3.dxil` & `cs_6_6_cfg_complex_od.dxil`: Complex compute CFG compiled with both `-O3` and `-Od` (nested `switch` with fallthrough and `default`, nested loops with `break`/`continue`, `[noinline]` and inlined helper functions with early `return`, and diverging phi merges).
- `ps_6_6_cfg_discard_o3.dxil` & `ps_6_6_cfg_discard_od.dxil`: Complex pixel shader CFG compiled with both `-O3` and `-Od` (nested `switch`, loop `break`/`continue`, `[noinline]` early `return`, `discard`/`demote`, and `IsHelperLane()`).

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 20 SPIR-V modules (10 raw + 10 post-opt) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry765_dxc_sm66_sm67_cfg_bindless_audit -j 2 -- --nocapture`: PASS (8/8).
  - `cargo test -p al-shader --lib dxil -j 2`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-765`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-765`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry765_dxc_sm66_sm67_cfg_bindless_audit -j 2 -- --nocapture`: PASS (8/8).
  - `cargo test -p al-shader --lib dxil -j 2`: PASS.
