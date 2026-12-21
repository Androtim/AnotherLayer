# Entry #481: SM5 HS Split Control-Point Interface Fix, Non-DX12U 16-Bit std430 Strides, Strict CFG/Return Validator, and 2,640 Fuzz Cases

- Date: 2026-12-21
- Branch: `entry481-shader-hs-split-cp-16bit-lower-stride-cfg-validator-fuzz` (base `ca7370e`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0481_shader_hs_split_cp_16bit_lower_stride_cfg_validator_fuzz.md` only (`Cargo.toml`, `Cargo.lock`, `al-rhi`, `al-hle`, `al-runtime`, `al-loader`, and `xtask` untouched; zero external crates added)

## Summary

Resolved the three shader compiler and validator items surfaced by Entries #476, #477, and #480, and verified the full `al-shader` crate with 2,640 new deterministic fuzz cases plus strict CFG and return validation.

### 1. SM5 `hs_5_0` / `ds_5_0` Split Control-Point Interface Fix (`crates/al-shader/src/sm5_spirv.rs`)

- Inspected the real `fxc.exe` DXBC binaries from `d3d11_iso_tess.exe` (`vs_t.h`, `hs_t.h`, `ds_t.h`, `ps_t.h`).
- Found the exact root cause of the mismatched Hull Shader interface: inside `hs_control_point_phase`, `fxc.exe` encodes `dcl_input v[4][0].xyz` and `mov o0.xyz, v[r0.x + 0][0].xyzx` using `Sm5RegType::Input` (2-D `[control_point, register]`), not `Sm5RegType::InputControlPoint`.
- `DclInput`, `DclInputSgv`, `DclInputSiv`, `read_src_comp_lane`, and `write_back_src_lane_cache` only checked `ShaderStage::Geometry` for 2-D `Sm5RegType::Input` operands and missed `ShaderStage::Hull`. As a result, `dcl_input v[4][0].xyz` registered `input_regs[4]` (emitting a spurious `Input Location = 4 vec4[4]` variable that the vertex shader never wrote), and `mov o0.xyz, v[r0.x + 0][0].xyzx` ignored `r0.x` and always loaded control point 0.
- Fixed all five sites to handle `ShaderStage::Hull` with 2-D `Sm5RegType::Input` operands:
  - `DclInput`, `DclInputSgv`, and `DclInputSiv` now extract `op.indices[1]` (the register number) for both Geometry and Hull stages.
  - `read_src_comp_lane` now lowers 2-D Hull `Sm5RegType::Input` reads via `resolve_cp_index_id` (supporting dynamic `rel_index` clamped to `in_cp_arr_len`) directly against `in_pos_var` / `in_loc_vars`.
  - `write_back_src_lane_cache` skips caching for 2-D Hull `Sm5RegType::Input` reads and relative-indexed inputs.
- Fixed `DclOutput` / `DclOutputSiv` / `DclOutputSgv` mask accumulation to replace `op.write_mask.max(0xF)` with `if op.write_mask == 0 { 0xF } else { op.write_mask & 0xF }`, so split-mask declarations (`o0.xyz` + `o0.w`) accumulate their exact component masks into one coherent `vec4[N]` output per register with a unique `Location` decoration.
- Verified on the real `hs_t.dxbc` binary: `hs_t` dropped from 612 words with bogus `Input Location = 4` to 601 words with only `Input Location = 0 vec4[4]` and `Output Location = 0 vec4[4]`, matching `vs_t` and `ds_t` cleanly, with dynamic `Pointer Input f32` indexing driven by `InvocationId`.

### 2. Non-DX12U HLSL `lower.rs` 16-Bit `std430` Strides (`crates/al-shader/src/hlsl/lower.rs`, `crates/al-shader/src/hlsl/intrinsics.rs`)

- Updated `byte_size_for`, `compute_byte_size`, `compute_scalar_align`, and the struct layout builder in `crates/al-shader/src/hlsl/lower.rs` so 16-bit scalars, vectors, arrays, and structs match `dx12u_spirv.rs::std430_size_align` while preserving all existing 32-bit and 64-bit layouts:
  - `float16_t` / `int16_t` / `uint16_t`: size `2`, align `2`
  - `float16_t2` / `int16_t2` / `uint16_t2`: size `4`, align `4`
  - `float16_t3` / `int16_t3` / `uint16_t3`: size `6`, align `8` (array element stride rounded to `8`)
  - `float16_t4` / `int16_t4` / `uint16_t4`: size `8`, align `8`
  - Struct layouts start at `struct_align = 2` (rather than `4`), allow minimum `stride_bytes = 2` for non-empty structs, and compute field array size via `compute_byte_size(&field_ty, &struct_layouts)`.
- Changed structured buffer declaration and `GetDimensions` minimum stride clamps from `.max(4)` to `.max(2)` in `lower.rs` and `intrinsics.rs` so 2-byte scalar 16-bit buffers emit exact DXBC stride `2`.
- Confirmed `compile_hlsl_to_spirv` across `cs_6_6`, `ps_6_6`, and `vs_6_6` no longer emits the bogus `ArrayStride = 16` for `StructuredBuffer<float16_t4>` (Entry #476 follow-up), while keeping SM5 32-bit register lowering free of `Float16` / `Int16` capabilities (matching Entry #468).

### 3. Strict CFG & Return Validation (`crates/al-shader/src/spirv.rs`)

- Added `OP_RETURN_VALUE` (254), `void_types` tracking, and enclosing function return-type tracking in `validate_spirv`.
- Enforced:
  - `OpBranch`: requires exactly 1 operand and target must be a declared `OpLabel` in the same function.
  - `OpBranchConditional`: requires 3 or 5 operands, condition operand must have `OpTypeBool`, and both true/false targets must be declared `OpLabel` IDs in the same function.
  - `OpSwitch`: requires at least 2 operands, selector operand must have `OpTypeInt`, tail word count must match the selector literal width (2 words per case for <=32-bit, 3 words per case for 64-bit), and default + every case target must be declared `OpLabel` IDs in the same function.
  - `OpReturn` / `OpReturnValue`: `OpReturn` requires 0 operands and an `OpTypeVoid` enclosing function; `OpReturnValue` terminates its block, requires 1 operand, rejects `OpTypeVoid` functions, and enforces exact return value type equality.
- The new strict `OpReturn` check caught one invalid synthetic helper in `crates/al-shader/tests/entry478_validator_phi_store_rwtex64_dxil_gs_hs_ds_fuzz.rs` (a helper returning `f32` emitted `OpReturn` instead of `OpReturnValue`); updated line 612 to emit `OpReturnValue` with the existing `f32` constant ID `9`.

### 4. New Tests & 2,640 Deterministic Fuzz Cases

File: [entry481_hs_split_cp_16bit_lower_stride_cfg_validator_fuzz.rs](../../../crates/al-shader/tests/entry481_hs_split_cp_16bit_lower_stride_cfg_validator_fuzz.rs)

- `entry481_hs_split_cp_output_and_ds_partial_input_interface`: tests split-mask `hs_5_0` outputs (`o0.xyz` + `o0.w` for both `Output` and `OutputControlPoint` declarations), 2-D `dcl_input v[4][0].xyz`, dynamic `v[r0.x + 0][0]` indexing, and paired `ds_5_0` `vicp[4][0].xy` input (verifying unique Location 0, `f32x4[4]` types, `validate_spirv`, and double-opt idempotence).
- `entry481_non_dx12u_hlsl_16bit_std430_strides`: verifies exact DXBC `DclResourceStructured` strides across `cs_6_6`, `ps_6_6`, and `vs_6_6` (`2`, `4`, `6`, `8`, `16`, `32`), verifies zero bogus `ArrayStride = 16` on `float16_t4` with no `Float16`/`Int16` SM5 caps, and verifies DX12U `ms_6_5` / `as_6_5` / `lib_6_5` retain exact `ArrayStride` `2`, `4`, `8`.
- `entry481_validator_cfg_and_return_unit_tests`: 12 positive and negative cases covering `OpBranch`, `OpBranchConditional`, 32-bit/64-bit `OpSwitch`, `OpReturn`, and `OpReturnValue`.
- `entry481_deterministic_fuzz_2640_cases`: 2,640 deterministic fuzz cases (528 per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`) checking pre-opt validity, post-opt validity, double-opt idempotence, and 0 panics.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`, CPU-only)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: PASS (49 test suites, **558 passed, 0 failed, 0 ignored**)
- Policy token and em/en dash scan across all modified and new files: 0 hits
