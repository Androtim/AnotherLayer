# Entry 0756: M14 `al-shader` Real DXC SM6.5/SM6.6 Resource/View Matrix & `spv_opt` Soundness Audit

**Date:** 2026-12-23
**Branch:** `entry756-m14-al-shader-dxc-resources-spv-opt-audit`
**Milestone:** M14 (real Microsoft DXC SM6.5/SM6.6 complete resource/view matrix and `spv_opt` soundness audit verified against Khronos `spirv-val`)

## Summary

Compiled 7 new real HLSL SM6.5 and SM6.6 shaders (`ps_6_5` and `cs_6_6`) with official Microsoft `dxc.exe` covering the full D3D12 resource, view, sampling, residency, counter, and non-uniform indexing matrix, and audited both raw lowering and `optimize_spirv_with_stats` across all 45 real DXC shader entry points from Entries #731, #735, #742, #750, and #756 (90 SPIR-V modules total, pre-opt and post-opt).

Every single one of the 90 SPIR-V modules passed internal `validate_spirv` and external Khronos `spirv-val.exe --target-env vulkan1.3` (`v2026.6-dev`) with 0 failures, and every module was confirmed parsed and processed by `spv_opt` (`stats.insts_before > 0`).

The audit uncovered and fixed four real production bugs across `dxil.rs` and `spv_opt.rs`, and extracted `dxil_consts.rs` to keep `dxil.rs` well under the 950 KiB source file limit.

## What Was Fixed & Added

### `crates/al-shader/src/spv_opt.rs`
- **Multi-stream Geometry shader opcodes (`OpEmitStreamVertex` / `OpEndStreamPrimitive`):** `spv_opt.rs` previously recognized `OpEmitVertex` (218) and `OpEndPrimitive` (219) but omitted `OpEmitStreamVertex` (220) and `OpEndStreamPrimitive` (221) in `SpvInst::visit_used_ids`. As a result, `SpvModule::parse` returned `None` and silently skipped optimization on multi-stream geometry shaders such as `gs_6_5_multistream.dxil`. Added both opcodes so all 45/45 real DXC shader entry points are parsed and optimized cleanly.

### `crates/al-shader/src/dxil.rs` & `crates/al-shader/src/dxil_consts.rs`
- **Dynamic and `NonUniformResourceIndex` descriptor arrays for CBVs, SRV/UAV buffers, and UAV textures:** `decode_register_handle_and_resource` previously only created descriptor-array handles for SRV textures (`TextureArrayHandle`), silently collapsing dynamically indexed or `NonUniformResourceIndex` arrays of `ConstantBuffer<T>[]`, `Buffer<T>[]`, `ByteAddressBuffer[]`, `StructuredBuffer<T>[]`, `RWBuffer<T>[]`, `RWByteAddressBuffer[]`, and `RWTexture2D<T>[]` onto scalar base register 0 and dropping the dynamic index and `NonUniform` decorations. Added `CbvArrayHandle`, `BufferArrayHandle`, and UAV `TextureArrayHandle` support with `OpTypeRuntimeArray`, `SPV_EXT_descriptor_indexing`, `ShaderNonUniform`, `RuntimeDescriptorArray`, per-class `*ArrayDynamicIndexing` / `*ArrayNonUniformIndexing` capabilities, and `OpDecorate NonUniform` on dynamic access chains.
- **`TypedBuffer` (`Buffer<T>` / `RWBuffer<T>`) element stride and `GetDimensions`:** `!dx.resources` entries for typed buffers (`shape == 10`) do not carry an explicit structured-buffer stride tag, so `dxil.rs` defaulted their stride to 4 bytes (1 word). Multi-component typed buffers such as `Buffer<float4>`, `Buffer<uint4>`, and `RWBuffer<uint4>` therefore indexed overlapping `idx + 0..3` words instead of `idx * 4 + 0..3` and reported 4x too many elements from `GetDimensions`. Derived the element byte stride from the LLVM resource global type in `parse_dxil_resources_node` (and from `ResourceProperties` word 1 in `DXOP_ANNOTATE_HANDLE` for bindless typed buffers), fixing both element addressing and `GetDimensions` element counts.
- **`CheckAccessFullyMapped` on non-sparse buffer loads:** `DXOP_BUFFER_LOAD` / `DXOP_RAW_BUFFER_LOAD` lowered onto Vulkan `StorageBuffer` previously returned an implicit `0` status word into `DXOP_CHECK_ACCESS_FULLY_MAPPED`, which emitted `OpImageSparseTexelsResident %bool %uint_0` (undefined on GPUs where resident codes are non-zero). Added `DxilLoweredVal::NonSparseResidencyStatus` as slot 4 of buffer load results so `CheckAccessFullyMapped` folds to `OpConstantTrue` for non-sparse storage buffer loads while preserving real `OpImageSparse*` + `OpImageSparseTexelsResident` for sparse texture operations.
- **Submodule extraction (`dxil_consts.rs`):** Moved the LLVM 3.7 bitcode, DXIL opcode, and SPIR-V 1.5 constant tables out of `dxil.rs` into `crates/al-shader/src/dxil_consts.rs` so `dxil.rs` remains comfortably under 950 KiB.

## New Real DXC Fixtures & Integration Tests

Added 7 compact real Microsoft `dxc.exe` binary `.dxil` fixtures (5.3 to 8.4 KiB each) under `crates/al-shader/tests/fixtures/entry756/` and integration tests in `crates/al-shader/tests/entry756_dxc_resources_and_spv_opt_audit.rs`:
- `ps_6_5_tex1d_3d_cube.dxil`: `Texture1D`, `Texture1DArray`, `Texture3D`, `TextureCube`, `TextureCubeArray` with `GetDimensions`, `SampleLevel`, `Load`, `SampleCmp`, and `SampleCmpLevelZero`.
- `ps_6_5_msaa_gather_cmp.dxil`: `Texture2DMS` and `Texture2DMSArray` (`GetDimensions`, `Load(pos, sampleIdx)`, `GetSamplePosition`) plus `GatherCmp` / `GatherCmpRed` with offsets on 2D, 2DArray, Cube, and CubeArray.
- `ps_6_5_sparse_residency.dxil`: `CheckAccessFullyMapped` across sparse `Sample`, `SampleLevel`, `Load`, `Gather`, `SampleCmp`, and `GatherCmp`.
- `cs_6_6_typed_raw_buffers.dxil`: `Buffer<float4>`, `Buffer<uint4>`, `RWBuffer<uint4>`, `ByteAddressBuffer`, and `RWByteAddressBuffer` (`GetDimensions`, `Load`/`Load2`/`Load4`, `Store`/`Store2`/`Store4`).
- `cs_6_6_append_consume_counter.dxil`: `ConsumeStructuredBuffer`, `AppendStructuredBuffer`, and `RWStructuredBuffer` with `GetDimensions`, `Consume`, `Append`, `IncrementCounter`, and `DecrementCounter`.
- `cs_6_6_nonuniform_resources.dxil`: `NonUniformResourceIndex` across unbounded `ConstantBuffer<T>[]`, `Buffer<float4>[]`, `ByteAddressBuffer[]`, `StructuredBuffer<float4>[]`, `RWBuffer<uint4>[]`, `RWByteAddressBuffer[]`, and `RWTexture2D<float4>[]`.
- `cs_6_6_rwtex_1d_3d_dims.dxil`: `RWTexture1D`, `RWTexture1DArray`, `RWTexture2DArray`, and `RWTexture3D` (`GetDimensions` + read/write) plus buffer residency checks.
- `entry756_spv_opt_soundness_audit_all_dxc_fixtures`: runs lowering, `validate_spirv`, `optimize_spirv_with_stats`, and post-opt `validate_spirv` (asserting `stats.insts_before > 0`) across all 38 pre-existing real DXC shader entry points from Entries #731, #735, #742, and #750.

## Verification

- **Khronos `spirv-val.exe --target-env vulkan1.3` (`v2026.6-dev`):** PASS (90/90 modules: 45 raw + 45 post-opt across Entries #731, #735, #742, #750, and #756, 0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader -j 2`: PASS.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-756`: PASS.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-756`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader -j 2`: PASS.
