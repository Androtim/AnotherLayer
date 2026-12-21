# Entry #551: SPIR-V Scalar/Image/Stage Capability Validation, `OpVariable` Initializer Hygiene, 16/64-Bit Audit, and 2,640-Case Fuzz Suite

Date: 2026-12-21
Branch: `entry551-shader-validator-caps-varinit-64bit-fuzz` (base `7e92f17`)

## Summary

Strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` with two Khronos `spirv-val` rule groups, audited 64-bit and 16-bit scalar/vector lowering across `hlsl/lower.rs`, `hlsl/dx12u_spirv.rs`, and `hlsl/intrinsics.rs`, fixed four real codegen/lowering bugs plus one SM5 `WaveMultiPrefix*` 16-bit gap, and added the `entry551_validator_caps_varinit_64bit_fuzz` integration test suite (including 2,640 deterministic multi-stage fuzz cases).

## 1. Validator Hardening (`crates/al-shader/src/spirv.rs`)

### Rule A: Scalar Width, Image Dim, and Stage Capability Consistency
- Verified exact Khronos `spirv.core.grammar.json` capability IDs before wiring checks:
  - `Float16 = 9`, `Float64 = 10`, `Int64 = 11`, `Int16 = 22`, `Int8 = 39`.
  - `ImageCubeArray = 34`, `SampledCubeArray = 45`, `SampledBuffer = 46`, `ImageBuffer = 47`.
  - Note: corrected the swapped/offset capability IDs in the task brief so validator constants match `dxil.rs` and the Khronos SPIR-V specification (`ImageCubeArray` is 34, `SampledCubeArray` is 45, `SampledBuffer` is 46, and `ImageBuffer` is 47; 37 is `SampledRect`, 42 is `MinLod`, and 44 is `Sampled1D`).
  - 16-bit storage capabilities: `StorageBuffer16BitAccess = 4433`, `UniformAndStorageBuffer16BitAccess = 4434`, `StoragePushConstant16 = 4435`, `StorageInputOutput16 = 4436`.
  - 8-bit storage capabilities: `StorageBuffer8BitAccess = 4448`, `UniformAndStorageBuffer8BitAccess = 4449`, `StoragePushConstant8 = 4450`.
- Enforced:
  - `OpTypeFloat 64` requires `Float64` (10); `OpTypeInt 64` requires `Int64` (11).
  - `OpTypeFloat 16` requires `Float16` (9) or any 16-bit storage capability (`4433..=4436`); `OpTypeInt 16` requires `Int16` (22) or any 16-bit storage capability (`4433..=4436`).
  - `OpTypeInt 8` requires `Int8` (39) or any 8-bit storage capability (`4448..=4450`).
  - Non-storage 16-bit and 8-bit integer `OpConstant`/`OpSpecConstant` declarations still require `Int16` (22) or `Int8` (39) respectively, matching Khronos `spirv-val` and preserving `entry296_validate_spirv_enforces_16bit_caps_converts_and_bitcast_widths`.
  - `OpTypeImage` with `Dim::Cube` (3) and `Arrayed=1` requires `SampledCubeArray` (45) or `ImageCubeArray` (34); `Dim::Buffer` (5) requires `SampledBuffer` (46) or `ImageBuffer` (47).
  - `OpKill` (252) and `OpTerminateInvocation` (4416) take 0 operands and are only valid inside functions reachable exclusively from `Fragment` entry points (tracked via `fn_callees` call-graph reachability from `entry_points`, catching non-`Fragment` callers even in multi-entry modules).

### Rule B: `OpVariable` Initializer and Derivative/Implicit-LOD Stage Hygiene
- `OpVariable` (59) now enforces 3 or 4 operands (`at least 3 operands and at most 4` to keep `entry505` diagnostic compatibility). When an `Initializer` operand is present:
  - Rejected on `StorageClass::Input` (1).
  - Must reference a declared constant (`const_ids`).
  - Constant type must exactly match the variable's pointee type.
- Added `OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD` (93) handling in instruction parsing, coord checks, operand-mask checks, SSA use tracking, and error reporting.
- Per-entry-point call-graph reachability check rejects `OpDPdx*`/`OpDPdy*`/`OpFwidth*` (207..=215) and `OpImageSampleImplicitLod` (87), `OpImageSampleDrefImplicitLod` (89), `OpImageSampleProjImplicitLod` (91), and `OpImageSampleProjDrefImplicitLod` (93) when reachable from any entry point other than `Fragment`, unless a compute/mesh/task entry point declares `SPV_KHR_compute_shader_derivatives`, `ComputeDerivativeGroupQuadsKHR`/`LinearKHR`, and matching per-entry-point `DerivativeGroupQuadsKHR`/`LinearKHR` execution mode.

## 2. 16-Bit and 64-Bit Audit Fixes

- **`crates/al-shader/src/hlsl/dx12u_spirv.rs`:**
  - Matrix element-wise `Div`/`Rem` checked `out_elem == ScalarTy::Int || out_elem == ScalarTy::Int16` without `ScalarTy::Int64`, causing signed `int64_t` matrix division/remainder to emit `OP_U_DIV`/`OP_U_MOD` instead of `OP_S_DIV`/`OP_S_MOD`. Fixed.
  - `emit_wave_multi_prefix_scalar` omitted `ScalarTy::Float16` from `is_float` and `init_id`, which would emit integer ops and a `u32` constant for `float16_t`. Added `ScalarTy::Float16` with `const_f16_bits(0x3C00)` / `const_f16_bits(0x0000)`.
  - `WaveMultiPrefixBitAnd`/`Or`/`Xor` omitted `ScalarTy::Float16` from the floating-point rejection check. Added `ScalarTy::Float16`.
- **`crates/al-shader/src/hlsl/lower.rs`:**
  - `convert_scalar_lane` and `narrow_int16_reg` allocated temp register `p` for `OP_F32TOF16` / `OP_F16TOF32` without calling `self.free_regs(&[p])`. Added the missing frees.
  - `UnaryOp::BitNot` only processed `v.regs[0]` and returned `vec![dst]`, dropping the second register of `int64_t3`/`int64_t4`/`uint64_t3`/`uint64_t4` vectors. Updated to iterate across all registers using `f64_reg_mask` for 64-bit scalars.
  - Made `narrow_int16_reg` `pub(super)` for reuse by `hlsl/intrinsics.rs`.
- **`crates/al-shader/src/hlsl/intrinsics.rs`:**
  - Enabled `float16_t`, `min16float`, `int16_t`/`min16int`, and `uint16_t`/`min16uint` in SM5 `WaveMultiPrefix*` lowering, followed by `l.narrow_int16_reg(sk, dst, wmask)`.

## 3. Tests Added (`crates/al-shader/tests/entry551_validator_caps_varinit_64bit_fuzz.rs`)

- `rule_a_scalar_width_capabilities`: positive/negative coverage for `Float64`, `Int64`, `Float16`, `Int16`, `Int8`, 16-bit and 8-bit storage caps (`4433..=4436`, `4448..=4450`), `PushConstant` block with `i16`+`i8`, and rejection of non-storage `i16`/`i8` constants without `Int16`/`Int8`.
- `rule_a_image_dim_capabilities`: positive/negative coverage for `Dim::Cube`+`Arrayed=1` (`SampledCubeArray`/`ImageCubeArray`) and `Dim::Buffer` (`SampledBuffer`/`ImageBuffer`).
- `rule_a_kill_and_terminate_invocation_stage_hygiene`: `OpKill` and `OpTerminateInvocation` accepted in `Fragment`, rejected in `Compute`, and rejected in a helper reachable from `Compute` in a multi-entry module.
- `rule_b_opvariable_initializer_hygiene`: positive `Private` initializer, negative type mismatch, negative non-constant initializer, negative initializer on `StorageClass::Input`.
- `rule_b_deriv_and_implicit_lod_stage_hygiene`: `OpDPdx`/`OpFwidth` (including `Compute` with `DerivativeGroupQuadsKHR`) and opcodes `87`, `89`, `91`, `93` in `Fragment`, `Compute`, and `Vertex`.
- `cross_stage_64bit_and_16bit_scalar_vector_ops`: cross-stage `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5` coverage for `int64_t`, `uint64_t`, `double`, `float16_t`, `min16float`, `min16int`, `min16uint`, `WaveMultiPrefixSum(float16_t, ...)`, plus SM5 `cs_5_0` `~uint64_t4`.
- `entry551_fuzz_2640_multi_stage_64bit_16bit_cases`: 2,640 deterministic cases (528 each for `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## 4. Verification

All commands ran strictly CPU-only inside `D:\AnotherLayer-wt-551` with `CARGO_TARGET_DIR="D:\AnotherLayer-cache\target-shader"` (Windows GNU) and `CARGO_TARGET_DIR="$HOME/.cache/al-wsl-shader"` (WSL Rust `1.100.1`):

- Full `al-shader` suite initial sweep under Rules A & B: exposed only `entry296` (non-storage 16-bit integer constants without `Int16`) and `entry505` (`OpVariable` error string check), plus `entry551`'s SM5 `WaveMultiPrefixSum(float16_t)` test case; zero regressions in emitters, optimizer, DXBC, DXIL, or any existing fuzz suite.
- After fixing those 3 items:
  - `cargo +1.98.1-x86_64-pc-windows-gnu fmt -p al-shader -- --check`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --lib`: 293 passed, 0 failed.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --test entry505_validator_func_vars_image_coords_fuzz`: 5 passed, 0 failed.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --test entry551_validator_caps_varinit_64bit_fuzz`: 7 passed, 0 failed (including all 2,640 fuzz cases).
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 1 passed, 0 failed.
  - `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings).
  - WSL Rust `1.100.1` `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS (0 warnings).
