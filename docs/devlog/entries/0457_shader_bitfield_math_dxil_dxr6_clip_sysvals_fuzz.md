# Entry #457: Bitfield/Math Intrinsic Parity, Binary DXIL DXR6 Hardening, Clip/Sysval Audit, and 2,640 Fuzz Cases

- Date: 2026-12-21
- Branch: `entry457-shader-dx12u-bitfield-rcp-sincos-dxil-sm66-raytracing-fuzz` (base `c216f4f`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0457_shader_bitfield_math_dxil_dxr6_clip_sysvals_fuzz.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Closed HLSL bitfield and math intrinsic gaps across the SM5 (`intrinsics.rs`, `lower.rs`, `sm5_spirv.rs`) and direct DX12U (`dx12u_spirv.rs`) pipelines for scalar and 2/3/4 vector types in `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`. Hardened binary DXIL `lib_6_5` ray-tracing lowering (`dxil.rs`) across all 6 DXR stages with explicit validation, pointer `bitcast` forwarding, and root `OpVariable` enforcement for multi-field payload, attribute, and callable structs. Audited `clip(x)` / `discard`, `[earlydepthstencil]`, `SV_IsFrontFace`, `SV_SampleIndex`, and `SV_PrimitiveID` (PS, GS, MS), fixing missing stage guards and per-primitive `SV_PrimitiveID` built-in lowering in mesh shaders. Added [entry457_bitfield_math_dxil_dxr6_clip_sysvals_fuzz.rs](../../../crates/al-shader/tests/entry457_bitfield_math_dxil_dxr6_clip_sysvals_fuzz.rs) with 2,640 deterministic fuzz cases.

## Changes

1. **HLSL bitfield and math intrinsic parity (`intrinsics.rs`, `lower.rs`, `sm5_spirv.rs`, `dx12u_spirv.rs`)**:
   - Added `bfi(width, offset, insert, base)`, `ibfe(width, offset, base)`, and `ubfe(width, offset, base)` to `intrinsics.rs` (emitting existing SM5 `OP_BFI`, `OP_IBFE`, `OP_UBFE`) and `dx12u_spirv.rs` (emitting `OpBitFieldInsert`, `OpBitFieldSExtract`, `OpBitFieldUExtract` with 5-bit width/offset masks, `min(w, 32 - o)`, and `w == 0` guards).
   - Added `sincos`, `modf`, `frexp` (`GLSL.std.450::FrexpStruct`), and `ldexp` (`GLSL.std.450::Ldexp`) to `dx12u_spirv.rs` for scalar and 2/3/4 vector types (including `double` preservation on `modf`, `frexp`, and `ldexp`).
   - Extended `f16tof32` and `f32tof16` in `dx12u_spirv.rs` from scalar-only to scalar and 2/3/4 vector types, masking low 16 bits (`& 0xFFFF`) on `f32tof16` for exact parity with `sm5_spirv.rs`.
   - Fixed `mad` in `dx12u_spirv.rs` to preserve `int` / `uint` scalar and vector types via `OpIMul` + `OpIAdd` instead of promoting integers to float `GLSL::Fma`.
   - Added `bfi`, `ibfe`, `ubfe`, `f16tof32`, `f32tof16`, `modf`, `frexp`, and `ldexp` type inference entries in `lower.rs`.
   - Verified parity across `firstbithigh`, `firstbitlow`, `countbits`, `reversebits`, `bfi`, `ibfe`, `ubfe`, `mad`, `fma`, `rcp`, `sincos`, `modf`, `frexp`, `ldexp`, `f16tof32`, `f32tof16`, `asfloat`, `asint`, and `asuint` for scalar and `vec2`/`vec3`/`vec4` across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`.

2. **Binary DXIL `lib_6_5` DXR6 hardening (`dxil.rs`)**:
   - Forwarded `DxilLoweredVal::Ptr` through LLVM `bitcast` (`op = 11`) and `addrspacecast` (`op = 12`) in `IrInstruction::Cast` so multi-field payload, attribute, and callable struct pointers keep their storage class and element type across casts.
   - Added `rt_var_roots` tracking across `OpVariable` creation and `lower_gep_chain` so `OpTraceRayKHR` and `OpExecuteCallableKHR` always receive a root `OpVariable` ID even if passed a derived pointer.
   - Replaced fixed 8-hop `gep_roots` walks in `setup_interface_and_resources` with cycle-safe `visited` loops, and unwrapped `gep_roots` for `hit_attr_pointee` when `reportHit` receives a cast pointer.
   - Hardened `DXOP_OBJECT_TO_WORLD` / `DXOP_WORLD_TO_OBJECT` to validate stage (`Intersection | AnyHit | ClosestHit`), `args.len() >= 3`, and constant `row < 3` / `col < 4`.
   - Replaced silent drops in `DXOP_TRACE_RAY`, `DXOP_REPORT_HIT`, and `DXOP_CALL_SHADER` with explicit `AlError::parse` errors for missing arguments, unresolved AS handles/bindings, unresolved payload/callable/attribute pointers, invalid storage classes, missing `HitAttributeKHR` outputs, and attribute type mismatches.

3. **SM5 and DX12U `clip` / `discard`, `[earlydepthstencil]`, and system-value audit (`lower.rs`, `sm5_spirv.rs`, `dx12u_spirv.rs`)**:
   - Added Pixel-stage validation (`X3020`) on `Stmt::Discard` in `lower.rs` and replaced the silent no-op on `Stmt::Discard` in `dx12u_spirv.rs` with an `X3020` error; added `X3020` rejection for `clip()` in `dx12u_spirv.rs`.
   - Fixed `SV_PrimitiveID` in `ms_6_5` per-primitive outputs (`dx12u_spirv.rs`) to emit `BuiltIn PrimitiveId` with `PerPrimitiveEXT` (and `Capability Geometry`) instead of falling through to a generic `Location` variable.
   - Added `SV_PrimitiveID` signature recognition in `sm5_spirv.rs` for Fragment inputs and Geometry outputs so raw DXBC containers with signature-only declarations also lower correctly.
   - Verified `[earlydepthstencil]` (`EarlyFragmentTests` + `X3692` conflict check with `SV_Depth`), `clip(scalar/vec)`, `discard`, `SV_IsFrontFace` (`FrontFacing`), `SV_SampleIndex` (`SampleId` + `SampleRateShading`), and `SV_PrimitiveID` (`PrimitiveId` + `Flat` in PS).

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- Tests added in `entry457_bitfield_math_dxil_dxr6_clip_sysvals_fuzz.rs`:
  - `entry457_hlsl_bitfield_and_math_parity_all_5_stages` (all 19 intrinsics across scalar/`vec2`/`vec3`/`vec4` in `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`; semantic opcode assertions; pre-opt, post-opt, double-opt idempotent)
  - `entry457_binary_dxil_lib_6_5_dxr6_multi_field_and_hardening` (all 6 DXR stages with multi-field `Payload`/`Attr`/`CallData`, pointer `bitcast` forwarding, root `OpVariable` verification, dynamic `ignoreHit`/`acceptHitAndEndSearch` branches, and 8 negative hardening checks)
  - `entry457_clip_discard_earlydepthstencil_sysvals_parity_and_guards` (`ps_6_6`, `gs_5_0`, `ms_6_5` positive checks plus 5 negative `X3020` / `X3692` stage-guard checks)
  - `entry457_deterministic_fuzz_2640_cases` (528 cases per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: **527 passed, 0 failed, 0 ignored** (523 existing + 4 new Entry #457 tests including 2,640 fuzz cases)
- Policy and em dash scan on diff, new test, and devlog: 0 hits.
