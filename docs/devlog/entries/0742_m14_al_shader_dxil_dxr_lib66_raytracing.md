# Entry 0742: M14 `al-shader` Real DXC DXR 1.0/1.1 `lib_6_5`/`lib_6_6` Raytracing Pipeline Coverage

**Date:** 2026-12-23
**Branch:** `entry742-m14-al-shader-dxil-dxr-lib66-raytracing`
**Milestone:** M14 (real Microsoft DXC DXR `lib_6_5` / `lib_6_6` raytracing pipeline lowering and Khronos `spirv-val` verification)

## Summary

Compiled 4 real HLSL DXR 1.0/1.1 shader libraries (14 exported entry points across all 6 raytracing pipeline stages: `RayGeneration`, `ClosestHit`, `AnyHit`, `Miss`, `Intersection`, and `Callable`) using official Microsoft `dxc.exe` (`-T lib_6_5` and `-T lib_6_6`). Lowered every exported entry point to SPIR-V 1.5 and verified all 14 modules against both internal `validate_spirv` and Khronos `spirv-val.exe --target-env vulkan1.3` (`v2026.6-dev`) plus `spirv-dis.exe`.

The real DXC binary audit uncovered and fixed four production lowering and validation bugs across `dxil.rs`, `dxil_cfg.rs`, and `spirv.rs`.

## What Was Fixed & Added

### `crates/al-shader/src/dxil.rs`
- **SM6.6 `lib_6_*` bitcast resource global unwrapping (`parse_dxil_resources_node`):** Microsoft `dxc.exe -T lib_6_6` stores global resource handles as `%dx.types.Handle` and wraps their `!dx.resources` global reference in a constant `bitcast` (`CST_CODE_CE_CAST`). Previously `parse_dxil_resources_node` recorded the `ConstExprCast` value ID instead of the underlying `GlobalVar` ID, causing `load` + `dx.op.createHandleForLib` + `dx.op.annotateHandle` chains on static TLAS/UAV globals to fail handle resolution (`traceRay: unresolved acceleration structure handle`). `parse_dxil_resources_node` now unwraps `ConstExprCast` / `ConstExprGep` wrappers to the underlying global variable ID.
- **`IntersectionKHR` `RayTmaxKHR` `Volatile` decoration:** Khronos `spirv-val` (`VUID-StandaloneSpirv-VulkanMemoryModel-04678`) requires variables decorated with `BuiltIn RayTmaxKHR` in `IntersectionKHR` shaders to also carry `OpDecorate Volatile` when `VulkanMemoryModel` is not enabled, because `OpReportIntersectionKHR` can update `RayTmaxKHR` mid-shader. `DxilSpirvCtx` now emits `OpDecorate Volatile` on `RayTmaxKHR` in `ShaderStage::Intersection`.
- **Local SBT CBV byte size (`ShaderRecordBufferKHR`):** In `!dx.resources`, field 6 of a CBV record holds the constant buffer byte size rather than a resource shape. Previously `stride_bytes` remained hardcoded to 4 bytes for CBVs, sizing `ShaderRecordBufferKHR` arrays to `[1 x v4uint]` (16 bytes) and failing bounds validation on any local root signature CBV larger than 16 bytes. `parse_dxil_resources_node` now propagates field 6 into `stride_bytes` for CBVs so `ShaderRecordBufferKHR` allocates the exact number of `v4uint` rows.

### `crates/al-shader/src/dxil_cfg.rs`
- **Structured selection merge exits in forward-DAG lowering (`emit_single_forward_item_body`):** Inside `ForwardBlockTerm::CondBr`, `ForwardBlockTerm::Switch`, and multi-exit `ForwardItem::Loop` switches, branch arms previously emitted `OpBranch next_check_lbl` directly, bypassing the selection's `OpSelectionMerge ml` block and leaving `ml` unreachable (which `spirv-val` rejected on two-hit intersection shaders with early `return` after `ReportHit`). Branch arms now branch to `ml`, which then branches to `next_check_lbl`.

### `crates/al-shader/src/spirv.rs` & `crates/al-shader/src/hlsl/dx12u_spirv.rs`
- **Internal validator parity for `VUID-StandaloneSpirv-VulkanMemoryModel-04678`:** `validate_spirv` now tracks `Capability::VulkanMemoryModel` and `Decoration::Volatile` and rejects `IntersectionKHR` modules that declare `BuiltIn RayTmaxKHR` without `Volatile` when `VulkanMemoryModel` is absent.
- **HLSL frontend `IntersectionKHR` `RayTmaxKHR` `Volatile` fix:** The new internal validator check also caught the same missing `Volatile` decoration in `crates/al-shader/src/hlsl/dx12u_spirv.rs` (`ensure_builtin_input`), which now decorates `RayTmaxKHR` with `Volatile` in `ShaderStage::Intersection`.

## New Real DXC Fixtures & Integration Tests

Added 4 compact real Microsoft `dxc.exe` binary `.dxil` library fixtures (3.9 to 7.5 KiB each, 14 exported shaders total) under `crates/al-shader/tests/fixtures/entry742/` and integration tests in `crates/al-shader/tests/entry742_dxil_dxr_lib66_raytracing.rs`:
- `dxr_lib66_pipeline.dxil` (`lib_6_6`): 5 stages (`RayGenMain`, `ClosestHitMain`, `AnyHitMain`, `MissMain`, `CallableMain`) covering `DispatchRaysIndex`, `DispatchRaysDimensions`, `TraceRay` (primary + recursive shadow), `CallShader`, `HitKind`, `WorldRayOrigin`/`Direction`, `ObjectRayOrigin`/`Direction`, `ObjectToWorld3x4`, `WorldToObject3x4`, `InstanceID`, `InstanceIndex`, `PrimitiveIndex`, `GeometryIndex`, `RayFlags`, `RayTMin`, `RayTCurrent`, `BuiltInTriangleIntersectionAttributes`, `IgnoreHit`, and `AcceptHitAndEndSearch`.
- `dxr_lib65_procedural.dxil` (`lib_6_5`): 3 stages (`IntersectSphere`, `ClosestHitProc`, `AnyHitProc`) covering `ReportHit` with a custom `SphereAttr` intersection attribute struct, `Volatile` `RayTmaxKHR`, and custom-attribute consumption in `ClosestHit` and `AnyHit`.
- `dxr_lib66_bindless_sbt.dxil` (`lib_6_6`): 3 stages (`RayGenBindless`, `ClosestHitSbt`, `CallableTint`) covering 32-byte local root signature CBVs lowered to `ShaderRecordBufferKHR` alongside SM6.6 bindless `ResourceDescriptorHeap[NonUniformResourceIndex(...)]` acceleration structures and UAVs.
- `dxr_lib66_advanced.dxil` (`lib_6_6`): 3 stages (`RayGenMultiPayload`, `ClosestHit4x3AndShadow`, `IntersectTwoHit`) covering multiple distinct `RayPayloadKHR` and `CallableDataKHR` structs (Locations 0 and 1), `ObjectToWorld4x3`/`WorldToObject4x3`, and multi-`ReportHit` intersection with early return.

## Verification

- **Khronos `spirv-val.exe --target-env vulkan1.3` (`v2026.6-dev`):** PASS (exit 0 on all 14 emitted `.spv` modules, 0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader -j 2`: PASS.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-742`: PASS.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-742`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader -j 2`: PASS.
