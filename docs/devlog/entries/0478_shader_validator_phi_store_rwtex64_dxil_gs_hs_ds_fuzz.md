# Entry #478: Strict `OpStore`/`OpLoad`/`OpPhi`/`OpFunctionCall` Validator, SM 6.6 64-Bit `RWTexture` Atomics, Binary DXIL `gs_6_5`/`hs_6_5`/`ds_6_5` Hardening, and 2,640 Fuzz Cases

- Date: 2026-12-21
- Branch: `entry478-shader-validator-phi-store-rwtex64-dxil-gs-hs-ds-fuzz` (base `feb7e26`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0478_shader_validator_phi_store_rwtex64_dxil_gs_hs_ds_fuzz.md` only (`Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched; zero external crates; strictly CPU-only on Windows)

## Summary

Strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` with strict type and target checks for `OpStore`, `OpLoad`, `OpPhi`, and `OpFunctionCall`. Running the full `al-shader` suite immediately exposed two real lowering bugs, both fixed: a typed `RWBuffer` `OpLoad` image-format mismatch in `dx12u_spirv.rs` (`RGBA32*` vs `R32*`), and an un-indexed `OpLoad` of arrayed Hull/Domain `Sm5RegType::Input` variables in `sm5_spirv.rs`. Implemented and verified SM 6.6 64-bit integer atomics on `RWTexture1D`/`RWTexture2D`/`RWTexture3D` (`uint64_t` and `int64_t`, all 9 atomic operations) across DX12U HLSL (`dx12u_spirv.rs`), SM5/SM6 HLSL (`lower.rs`, `intrinsics.rs`, `sm5_spirv.rs`), and binary DXIL (`dxil.rs`), emitting `OpCapability Int64ImageEXT`, `OpCapability Int64Atomics`, `OpCapability Int64`, `SPV_EXT_shader_image_int64`, `R64ui`/`R64i` image formats, and `OpImageTexelPointer`. Hardened binary DXIL `gs_6_5`, `hs_6_5`, and `ds_6_5` lowering for dynamic row/vertex indices, multi-row patch constants, Hull-stage `loadPatchConstant` (`SC_OUTPUT`), and `SV_GSInstanceID`/`SV_PrimitiveID` signature inputs. Added [entry478_validator_phi_store_rwtex64_dxil_gs_hs_ds_fuzz.rs](../../../crates/al-shader/tests/entry478_validator_phi_store_rwtex64_dxil_gs_hs_ds_fuzz.rs) with 2,640 deterministic fuzz cases.

## Changes

1. **Hardened `validate_spirv` (`crates/al-shader/src/spirv.rs`)**:
   - `OpStore` / `OpLoad`: require a known `OpTypePointer` operand whose pointee type matches the stored value type (`OpStore`) or result type (`OpLoad`), rejecting non-pointer operands, unknown pointer/value IDs, and pointee mismatches.
   - `OpPhi`: require placement inside a block, even `(value, block)` pair operand layout, every incoming block label defined in the same function (`fn_label_refs`), and every incoming value type matching the `OpPhi` result type (`PhiCheck`, checked post-loop so forward-referenced loop back-edges validate cleanly).
   - `OpFunctionCall`: require a declared `OpFunction` callee, valid `OpTypeFunction`, matching return type, matching argument count, and matching per-argument types.
   - Added missing value-producing opcodes (`OpTranspose`, `OpSMod`, `OpFMod`, `OpVectorTimesScalar`, `OpMatrixTimesScalar`, `OpVectorTimesMatrix`, `OpMatrixTimesVector`, `OpMatrixTimesMatrix`, `OpOuterProduct`, `OpDot`, `OpAny`, `OpAll`, `OpFwidth*`) to `result_id` / `id_types` tracking.
   - Fixed real lowering bugs exposed by these checks:
     - `crates/al-shader/src/hlsl/dx12u_spirv.rs`: added `rw_image_format_for_dim` so `DIM_BUFFER` `LValue::ImageElem` loads/stores match `RWBuffer` declarations (`RGBA32UI`/`RGBA32I`/`RGBA32F`, fixing `entry419` `OpLoad` mismatches).
     - `crates/al-shader/src/sm5_spirv.rs`: extended `ensure_input_loaded` arrayed-input indexing from `ShaderStage::Geometry` to `Geometry | Hull | Domain` (fixing `entry473` `fxc_hs_quad_distinct` un-indexed `OpLoad` on `in_loc_vars`).

2. **SM 6.6 64-Bit `RWTexture` Atomics**:
   - **`crates/al-shader/src/hlsl/dx12u_spirv.rs`**: added `CAP_INT64_IMAGE_EXT` (5016), `IMAGE_FORMAT_R64UI` (40), and `IMAGE_FORMAT_R64I` (41); emitted `Int64`, `Int64ImageEXT`, and `SPV_EXT_shader_image_int64` in `t_image_ms` for `R64ui`/`R64i`; mapped scalar `Uint64`/`Int64` in `rw_image_format`; allowed `ScalarTy::Int64 | ScalarTy::Uint64` on typed UAV `LValue::ImageElem` atomics.
   - **`crates/al-shader/src/hlsl/lower.rs`**: mapped `ScalarTy::Int64` -> `3` (`SINT`) and `ScalarTy::Uint64` -> `4` (`UINT`) in `sm5_res_ret_info` so `dcl_uav_typed` preserves signedness for `int64_t` vs `uint64_t` textures (fixing missing `R64i` on `cs_6_6`/`ps_6_6`).
   - **`crates/al-shader/src/hlsl/intrinsics.rs`**: allowed `ScalarTy::Int64 | ScalarTy::Uint64` on typed UAV `Interlocked*` / `Interlocked*64` targets.
   - **`crates/al-shader/src/sm5_spirv.rs`**: tracked `atomic64_uav_imgs` and `atomic64_uav_img_arrays`; emitted `R64i`/`R64ui`, `Int64ImageEXT`, `SPV_EXT_shader_image_int64`, and `t_i64`/`t_u64` component types in `get_image_type`; extended `resolve_atomic64_ptr` to emit `OpImageTexelPointer` on typed UAV images/arrays and return the matching 64-bit element type so `OpAtomic*` result/operand types match pointee types.
   - **`crates/al-shader/src/dxil.rs`**: added `CAP_INT64_IMAGE_EXT` and `IMAGE_FORMAT_R32I`/`R32UI`/`R64UI`/`R64I`; extended `elem_comp_ty` to handle DXIL `ComponentType` `6` (`i64`) and `7` (`u64`); tracked per-UAV `is_i64_atomic` during pre-scan; selected `R64i`/`R64ui` for 64-bit atomic UAV images; emitted `Int64`, `Int64ImageEXT`, and `SPV_EXT_shader_image_int64` in `get_image_type`.

3. **Binary DXIL `gs_6_5` / `hs_6_5` / `ds_6_5` Hardening (`crates/al-shader/src/dxil.rs`)**:
   - Allocated all rows (`0..pc.rows.max(1)`) for multi-row `hs_out_patch_vars` and `ds_in_patch_vars` declarations.
   - Hardened `DXOP_LOAD_INPUT` for GS/HS/DS: respected constant `row`, added dynamic `row` `OpIEqual`/`OpSelect` selection across multi-row inputs, clamped dynamic vertex/control-point index with `GLSL_U_MIN`, and supported `SV_GSInstanceID` and `SV_PrimitiveID` signature inputs (plus allocating `in_invocation_id`/`in_primitive_id` when declared in GS input signatures).
   - Hardened `DXOP_STORE_OUTPUT`: respected constant `row` and added guarded `OpSelectionMerge`/`OpBranchConditional` stores for dynamic multi-row Hull outputs.
   - Hardened `DXOP_LOAD_PATCH_CONSTANT`: used `SC_OUTPUT` and `hs_out_patch_vars` in Hull stage (`SC_INPUT` and `ds_in_patch_vars` in Domain stage), clamped dynamic `row` indices for `SV_TessFactor` (`0..=3`) and `SV_InsideTessFactor` (`0..=1`), and added dynamic `OpIEqual`/`OpSelect` dispatch for multi-row user patch constants.
   - Hardened `DXOP_STORE_PATCH_CONSTANT`: clamped dynamic `row` indices for `SV_TessFactor` (`0..=3`) and `SV_InsideTessFactor` (`0..=1`), and added guarded `OpSelectionMerge`/`OpBranchConditional` stores for multi-row user patch constants.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- New tests in `crates/al-shader/tests/entry478_validator_phi_store_rwtex64_dxil_gs_hs_ds_fuzz.rs`:
  - `entry478_validate_spirv_store_load_phi_and_fncall_strict`: PASS (12 negative + combined positive loop-header `OpPhi` / `OpStore` / `OpLoad` / `OpFunctionCall` cases).
  - `entry478_hlsl_rwtexture64_atomics_all_9_ops_across_stages`: PASS (`cs_6_6`, `ps_6_6`, `ms_6_5`, `lib_6_5` across `RWTexture1D`/`2D`/`3D` `uint64_t` and `int64_t`, all 9 atomics plus `*64` variants, verifying `Int64ImageEXT`, `Int64Atomics`, `Int64`, `SPV_EXT_shader_image_int64`, `R64ui`/`R64i`, `OpImageTexelPointer`, double-opt idempotent).
  - `entry478_binary_dxil_rwtexture64_atomics_cs_and_ps`: PASS (`cs_6_6` and `ps_6_6` binary DXIL `atomicBinOp.i64` opcodes `0..=8` and `atomicCompareExchange.i64` on 1D/2D/3D `u64`/`i64` UAV textures).
  - `entry478_binary_dxil_gs65_hs65_ds65_hardening`: PASS (`gs_6_5` multi-stream `emitStream`/`cutStream`/`emitThenCutStream` with branching + `phi`, `SV_GSInstanceID`/`SV_PrimitiveID`, dynamic-row/vertex `loadInput`; `hs_6_5` and `ds_6_5` dynamic-row `SV_TessFactor`/`SV_InsideTessFactor`/multi-row patch constants, Hull-stage `loadPatchConstant`, `validate_tessellation_spirv`, double-opt idempotent).
  - `entry478_deterministic_fuzz_2640_cases`: PASS (528 cases per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors; fixed `PhiCheck` type complexity and `% 2 != 0` / `% 4 != 0` for MSRV 1.80 compatibility)
- Test results: 548/549 existing tests passed in full run before the 1-line `sm5_spirv.rs::ensure_input_loaded` fix (sole failure was `entry473_fxc_real_hs5_ds5_tri_quad_uniform_distinct_join_icb_compile_and_validate`); after the fix, `entry473` (4/4), `entry478` (5/5), `entry350`, and `entry426` all passed cleanly (**554/554** across 47 suites).
- Policy token (word and substring) and em/en dash scan across all added lines, new test, and devlog: 0 hits.
