# Entry #505: SPIR-V Function `OpVariable` Placement, Image Coordinate/Dref Validation, Coordinate Hardening, and 2,640-Case Fuzz Verification

## Summary

Strengthened `validate_spirv` in `crates/al-shader/src/spirv.rs` with two Khronos `spirv-val` rules: (A) Function-scope `OpVariable` placement in the entry block before any non-`OpVariable` instruction (ignoring `OpLine`/`OpNoLine`) plus `OpVariable` result `OpTypePointer` storage class matching, and (B) coordinate dimensionality, scalar/vector element type, `Proj` +1 component, and scalar float `Dref` validation across `OpImageSampleImplicitLod`, `OpImageSampleExplicitLod`, `OpImageSampleDrefImplicitLod`, `OpImageSampleDrefExplicitLod`, `OpImageSampleProjImplicitLod`, `OpImageSampleProjExplicitLod`, `OpImageFetch`, `OpImageRead`, and `OpImageWrite`.

The new `OpImageWrite` coordinate element type rule immediately caught a real bug in `entry502_deterministic_fuzz_2640_cases`: a shadowed local `float2x2 p` was passed into `gOut[p] = acc;`, and `coerce_val` in `crates/al-shader/src/hlsl/dx12u_spirv.rs` silently passed the matrix through to `OpImageWrite` instead of rejecting it. Fixed that with strict `coerce_image_coord` (`X3017`) checks in DX12U, fixed the shadowed variable in `entry502`, hardened `dxil.rs` `get_image_type` / `build_tex_coord_int` for `Buffer` (`shape=10`, `Dim=Buffer`) and `CubeArray` (`shape=9`, 4 comps), and hardened SM5 `int_coord_mask` / `build_int_coord` for `TexCubeArray`. Added positive/negative validator tests, cross-stage SM5/DX12U/binary-DXIL parity tests, and 2,640 deterministic multi-stage fuzz cases.

## What Changed

### 1. SPIR-V Validator Rules A and B (`crates/al-shader/src/spirv.rs`)
- Added opcode constants with spec-audit assertions: `OP_LINE` (8), `OP_NO_LINE` (317), `OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD` (91), `OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD` (92), `OP_IMAGE_FETCH` (95), `OP_IMAGE_DREF_GATHER` (97), `OP_IMAGE_READ` (98), `OP_IMAGE_WRITE` (99), and `OP_IMAGE` (100).
- Added result ID tracking and image operand mask checks for `OpImageSampleProjImplicitLod` (91), `OpImageSampleProjExplicitLod` (92), and result ID tracking for `OpImage` (100).
- **Rule A (Function `OpVariable` placement and pointer storage class):**
  - Requires at least 3 operands on `OpVariable` (`ResultType`, `ResultId`, `StorageClass`).
  - Tracks per-function `fn_block_index` and `fn_entry_saw_non_var` (marking true on any instruction in block 1 other than `OpLabel`, `OpVariable`, `OpLine`, or `OpNoLine`).
  - Rejects `StorageClass::Function` (7) variables outside a function, outside a block, in a non-entry block, or after any non-`OpVariable` instruction in the entry block.
  - Rejects non-`Function` `OpVariable` instructions inside functions.
  - Verifies post-loop that every `OpVariable`'s result type is an `OpTypePointer` whose storage class matches the `OpVariable`'s storage class.
- **Rule B (Image coordinate dimensionality and `Dref` type):**
  - Tracks `OpTypeImage` `(Dim, Arrayed, SampledType)` and `OpTypeSampledImage` `(ImageType)`.
  - Checks `OpImageSampleImplicitLod`, `OpImageSampleExplicitLod`, `OpImageSampleDrefImplicitLod`, `OpImageSampleDrefExplicitLod`, `OpImageSampleProjImplicitLod`, `OpImageSampleProjExplicitLod`, `OpImageFetch`, `OpImageRead`, and `OpImageWrite`.
  - Requires `OpTypeSampledImage` for `OpImageSample*` and direct `OpTypeImage` for `OpImageFetch`/`OpImageRead`/`OpImageWrite`.
  - Computes expected coordinate components from `Dim` (`1D`=1, `Buffer`=1, `2D`/`Rect`/`SubpassData`=2, `3D`/`Cube`=3), `+1` if `Arrayed=1`, `+1` if `Proj`.
  - Requires floating-point scalar/vector coordinates for `OpImageSample*`, integer scalar/vector coordinates for `OpImageFetch`/`OpImageRead`/`OpImageWrite`, and scalar `OpTypeFloat` for `Dref` operands.

### 2. Lowering Fixes and Audits
- **`crates/al-shader/src/hlsl/dx12u_spirv.rs`:** Added `coerce_image_coord` (returning `X3017` when `vec_elem_ty(&v.ty).is_none()`) and wired it into `RwTexture[]`, `Buffer[]`, `RWBuffer[]`, `Texture.Load`, `Texture2DMS.Load`, `RwTexture.Load`, `Buffer.Load`, `Texture.Sample*` UV, and `SampleCmp*` `Dref` coercion paths so matrices and structs cannot silently leak into SPIR-V image instructions.
- **`crates/al-shader/src/dxil.rs`:** Added `CAP_SAMPLED_BUFFER` (46) and `CAP_IMAGE_BUFFER` (47) (with spec-audit assertions), extended `get_image_type` to map `shape=10` to `Dim=Buffer` (5) instead of silently collapsing to `Dim=2D`, and extended `build_tex_coord_int` to handle 4-component coordinates for `shape=9` (`CubeArray`).
- **`crates/al-shader/src/sm5_spirv.rs`:** Updated `int_coord_mask` and `build_int_coord` for `Sm5ResDim::TexCubeArray` (`0xF`, `t_v4i32`) so all texture dimensions match exact component counts.
- **`crates/al-shader/tests/entry502_validator_matrix_const_math_intrinsics_fuzz.rs`:** Renamed shadowed `uint2 p` to `uint2 px` in `RayGenMain` of `entry502_deterministic_fuzz_2640_cases` (which previously collided with `float2x2 p = mul(gM24, gM42);`).

### 3. Tests and Fuzzing (`crates/al-shader/tests/entry505_validator_func_vars_image_coords_fuzz.rs`)
- `entry505_validator_func_vars_placement_and_storage_class_pos_and_neg`: positive checks for entry-block `Function` `OpVariable`s with `OpLine`/`OpNoLine`, plus 9 negative checks covering placement after `OpNop`, non-entry blocks, branch blocks, module scope, non-`Function` inside a function, mismatched pointer storage classes (function and module scope), non-pointer result types, and truncated operands.
- `entry505_validator_image_coords_and_dref_pos_and_neg`: positive checks across `1D`/`1DArray`/`2D`/`2DArray`/`3D`/`Cube`/`CubeArray`/`Buffer`/`Rect`/`SubpassData` for implicit/explicit/dref/proj sampling, fetch, read, and write; plus 22 negative checks covering wrong counts, wrong element types, raw `OpTypeImage` in `OpImageSample*`, vector/int `Dref`, and truncated operands.
- `entry505_sm5_and_dx12u_all_texture_dims_and_local_vars_parity`: exercises `Texture1D`, `Texture1DArray`, `Texture2D`, `Texture2DArray`, `Texture3D`, `TextureCube`, `TextureCubeArray`, `Buffer`, `RWTexture1D/2D/2DArray/3D`, and `RWBuffer` across `Sample`/`SampleLevel`/`SampleBias`/`SampleGrad`/`SampleCmp`/`SampleCmpLevelZero`/`Load` with local variables inside loops/branches on `ps_5_0`, `ps_6_6`, `cs_5_0`, and `cs_6_6`, plus DX12U `X3017` rejection of `gOut[float2x2]`.
- `entry505_binary_dxil_tex3d_and_buffer_image_fetch`: synthetic LLVM 3.7 binary DXIL `cs_6_0` test verifying `shape=4` (`Texture3D` -> `Dim=3D`) `dx.op.textureLoad` (`OpImageFetch`) and `dx.op.rawBufferStore` validate and double-opt idempotently.
- `entry505_deterministic_fuzz_2640_cases`: 2,640 deterministic cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Exposed Bug Verified Fixed
- Before the fix, `entry502_deterministic_fuzz_2640_cases` failed on `e502_fuzz_lib_6_5_0` with `OpImageWrite coordinate %147 component type %40 must be OpTypeInt` because `uint2 p` was shadowed by `float2x2 p` and `dx12u_spirv.rs` `coerce_val` silently passed the matrix through. After adding `coerce_image_coord` and renaming `px` in `entry502`, all 7 `entry502` tests (including all 2,640 fuzz cases) passed.

## Verification
- `cargo +1.98.1-x86_64-pc-windows-gnu fmt -p al-shader -- --check`: passed.
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-shader --tests -- -D warnings`: passed (0 warnings).
- WSL `rustc 1.100.1 (20ddd0171 2026-11-25)` `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: passed (0 warnings).
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly --quiet`: 1 passed, 0 failed.
- Full `al-shader` suite (`cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --quiet`): 593 passed, 0 failed across 56 targets (55 unit/integration targets plus doc-tests; 594 total including `al-rhi`).
- `entry505_validator_func_vars_image_coords_fuzz`: 5 passed, 0 failed (including all 2,640 fuzz cases, finished in 8.73s in full run).
- `entry502_validator_matrix_const_math_intrinsics_fuzz`: 7 passed, 0 failed (including all 2,640 fuzz cases, finished in 16.33s in full run).
