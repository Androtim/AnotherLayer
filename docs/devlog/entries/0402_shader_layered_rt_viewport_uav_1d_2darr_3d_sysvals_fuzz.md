# Entry 0402: Layered RT/Viewport Sysvals, Texture1DArray/CubeArray Dref, RWTexture 1D/1DArray/2DArray/3D, and 2,640 Fuzz Cases

Date: 2026-12-20
Branch: `entry402-shader-layered-rt-viewport-uav-1d-2darr-3d-sysvals-fuzz` (base `46efc1b`)

## Summary

Completed pure-Rust HLSL and SM5-to-SPIR-V parity work in `crates/al-shader` for `Texture1DArray`, `TextureCubeArray.SampleCmpLevelZero`, typed storage images (`RWTexture1D`, `RWTexture1DArray`, `RWTexture2DArray`, `RWTexture3D`) including typed loads, stores, swizzle read-modify-write, `GetDimensions`, and `Interlocked*` atomics, layered rendering and pixel shader system values (`SV_RenderTargetArrayIndex`, `SV_ViewportArrayIndex`, `SV_IsFrontFace`, `SV_Coverage`), and nested `clip()` control flow. Added 9 targeted and fuzz tests including 2,640 deterministic fuzz cases validated pre-opt, post-opt, and double-opt with `validate_spirv` (0 panics).

Only `crates/al-shader/**` and this devlog were modified (0 external crates added).

## Changes

1. **`Texture1DArray` and `TextureCubeArray.SampleCmpLevelZero` (`hlsl/ast.rs`, `parser.rs`, `lower.rs`, `intrinsics.rs`)**
   - Added `Ty::Texture1DArray(Box<Ty>)` across the AST, handle classification, parser, bindless key table, slot/`sym_id` allocation, `OP_DCL_RESOURCE` (SM5 dim code `7`), `RDEF` (dimension `3`), type inference, and `eval_method_call`.
   - Enabled `Sample`, `SampleLevel`, `SampleBias`, `SampleGrad` (fixed 1-component `float` gradients instead of 2-component coordinates), `SampleCmp`, `SampleCmpLevelZero`, `CalculateLevelOfDetail`, `CalculateLevelOfDetailUnclamped` (1-component coord), `GetDimensions` (basic and mip overload), and `Load(int3(x, slice, mip))` (including optional constant 1D offset and residency status).
   - Added `off_comps = 1` for `Texture1D` and `Texture1DArray` in `emit_texture_sample` (matching `Sm5ResDim::offset_comps` and `const_ivec_global`).
   - Verified `TextureCubeArray.SampleCmpLevelZero` preserves `Dim=Cube`, `Arrayed=1`, `OpCapability SampledCubeArray`, 4-component float coordinate vector `(dir.xyz, layer)`, scalar f32 Dref, and `Lod` (`0x2`) operand layout in `OpImageSampleDrefExplicitLod`.

2. **`RWTexture1D`, `RWTexture1DArray`, `RWTexture2DArray`, and `RWTexture3D` (`hlsl/ast.rs`, `parser.rs`, `lower.rs`, `intrinsics.rs`, `dx12u_spirv.rs`)**
   - Added `RwTexture1D`, `RwTexture1DArray`, `RwTexture2DArray`, and `RwTexture3D` across the AST, parser, lowerer (`rw_tex_info` mapping element type, coordinate width, SM5 dim codes `2`/`7`/`3`/`8`/`5`, and RDEF dim codes `2`/`3`/`4`/`5`/`8`), type inference, `eval_index`, `resolve_lvalue`, `load_lvalue`, `store_lvalue`, and `eval_method_call` (`Load`, `GetDimensions`).
   - Fixed a coordinate-swizzle bug in `lower.rs` where `LValue::UavTyped` hardcoded `[0, 1, 0, 0]`, dropping `.z` on `RWTexture2DArray` and `RWTexture3D` reads, writes, and swizzle read-modify-write paths. Added `coord_comps: u8` and `uav_coord_swz` to preserve exact `.x`, `.xy`, or `.xyz` swizzles.
   - Verified all 9 `Interlocked*` ops (`Add`, `Min`, `Max`, `And`, `Or`, `Xor`, `Exchange`, `CompareExchange`, `CompareStore`) on both `uint` (`ImageFormat::R32ui`) and `int` (`ImageFormat::R32i`) typed UAVs across all new dimensions with `OpImageTexelPointer` and signed/unsigned atomic opcodes.
   - Generalized `dx12u_spirv.rs` (`ResourceBindingInfo::RwTexture`, `LValue::ImageElem`, and `t_image` with `arrayed`) to support all 5 `RWTexture*` dimensions in mesh/amplification/DXR stages, emitting `OpCapability Image1D` strictly for 1D storage images.
   - Added swizzle read-modify-write (`u[coord].xy = val`) support on `LValue::ImageElem` in `dx12u_spirv.rs` (caught by fuzz case `fuzz_402_rwtex_19`), implemented with `OpImageRead`, `OpCompositeInsert`, and `OpImageWrite`.

3. **Layered rendering & pixel shader system values (`sm5_spirv.rs`, `hlsl/dx12u_spirv.rs`, `tests/entry376_*.rs`)**
   - Emitted SPIR-V 1.5 core `OpCapability ShaderLayer` (`69`) strictly when `SV_RenderTargetArrayIndex` is output from VS/DS/MS, and `OpCapability ShaderViewportIndex` (`70`) strictly when `SV_ViewportArrayIndex` is output from VS/DS/MS. GS continues to use `Geometry` and `MultiViewport` without emitting `ShaderLayer` or `ShaderViewportIndex`.
   - Added `SV_RenderTargetArrayIndex` (`BuiltIn Layer`, `PerPrimitiveEXT`) and `SV_ViewportArrayIndex` (`BuiltIn ViewportIndex`, `PerPrimitiveEXT`) handling for mesh shader `primitives[]` outputs in `dx12u_spirv.rs`.
   - Fixed duplicate `OpTypeArray u32[1]` emission in `sm5_spirv.rs` when a pixel shader uses both `SV_Coverage` input and `SV_Coverage` output by sharing a single cached array type ID.
   - Verified `SV_IsFrontFace` (`Input bool BuiltIn FrontFacing`) conversions to `bool` and `uint`, and confirmed `clip()` inside deeply nested `if`/`else`/`for` loops survives `spv_opt` pre-opt, post-opt, and double-opt cleanly.
   - Updated the negative validator test in `entry376_hlsl_rayquery_clipdist_lod_sysvals_fuzz.rs` so stripping `CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT` also strips core `ShaderLayer` (`69`) and `ShaderViewportIndex` (`70`).

4. **Tests & 2,640 deterministic fuzz cases (`crates/al-shader/tests/entry402_layered_rt_uav_1d_2darr_3d_sysvals_fuzz.rs`)**
   - Targeted tests covering `Texture1DArray`, `TextureCubeArray.SampleCmpLevelZero` operand layout, `RWTexture1D`/`1DArray`/`2DArray`/`3D` load/store/swizzle RMW/`GetDimensions` (compute and mesh), `Interlocked*` uint/int atomics, strict per-stage capability gating across VS/GS/DS/MS/PS, `SV_IsFrontFace` + `SV_Coverage` input/output deduplication, and nested `clip()` CFG survival.
   - 2,640 deterministic fuzz cases (480 `Texture1DArray`, 360 `TextureCubeArray`, 720 `RWTexture*` read/write/atomics/mesh, 480 layered RT/viewport across VS/GS/MS/PS, 600 `SV_IsFrontFace` + `SV_Coverage` + nested `clip()`), all wrapped in `catch_unwind` (0 panics) and validated pre-opt, post-opt, and double-opt with `validate_spirv`.

## Verification

Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`.

- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --no-fail-fast`: PASS (`439` passed: `287` unit + `152` integration across `23` binaries, `0` failed, `0` ignored; `entry402_layered_rt_uav_1d_2darr_3d_sysvals_fuzz`: `9 passed`, `0 failed`, `5.29s`)
