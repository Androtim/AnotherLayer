# Entry #426: SM 6.6 8-bit Pack/Unpack, ConstantBuffer<T> Struct Arrays, DXIL GS/HS/DS Hardening, and 2,640-Case Fuzz Suite

- Date: 2026-12-20
- Branch: `entry426-shader-cbuf-arrays-sm66-pack-dxil-gs-tess-fuzz` (base `4c5fa3f`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0426_shader_cbuf_arrays_sm66_pack_dxil_gs_tess_fuzz.md` only (0 external crates; `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Added portable SM 6.6 8-bit pack/unpack intrinsics across both the SM5/SM6 lowering path and `dx12u_spirv.rs` with zero vendor extensions, aligned `ConstantBuffer<T>` and `cbuffer` struct array packing and helper-parameter passing across both backends, hardened binary DXIL `gs_6_5`, `hs_6_5`, and `ds_6_5` lowering, and verified all eight shader stages with a 2,640-case deterministic fuzz suite.

## Changes

1. **SM 6.6 8-bit pack/unpack and bit-op parity (`hlsl/intrinsics.rs`, `hlsl/lower.rs`, `hlsl/dx12u_spirv.rs`)**:
   - Implemented `unpack_s8s32`, `unpack_u8u32`, `unpack_s8s16`, `unpack_u8u16`, `pack_s8`, `pack_u8`, `pack_clamp_s8`, and `pack_clamp_u8` using portable shifts, masks, and signed clamping (no `SPV_KHR_integer_dot_product` or vendor extensions required).
   - Added return-type inference in `hlsl/lower.rs` for all eight packed intrinsics plus `countbits`, `reversebits`, `firstbitlow`, and `firstbithigh`.
   - Fixed `firstbitlow` and `firstbithigh` in `hlsl/dx12u_spirv.rs` to validate argument count and bitcast signed `FindILsb`/`FindSMsb` outputs to `uint`/`uintN` so return types match HLSL and `intrinsics.rs`.
   - Verified SM5 DXBC `Ubfe`, `Ibfe`, and `Bfi` lowering to `OpBitFieldUExtract`, `OpBitFieldSExtract`, and `OpBitFieldInsert` on live UAV input/output.

2. **`ConstantBuffer<T>` and `cbuffer` struct array indexing and 16-byte packing (`hlsl/lower.rs`, `hlsl/dx12u_spirv.rs`)**:
   - Fixed `load_from_cb_dyn` in `hlsl/lower.rs` to advance to the next `vec4` slot when `comp > 0` before descending into a nested struct inside a dynamic constant buffer load.
   - Added `ConstantBuffer<T>` parameter aliasing (with save/restore across nested calls) in `eval_user_call` and `eval_struct_method_impl` in `hlsl/lower.rs` so passing `ConstantBuffer<T>` to helper functions and chained helpers works cleanly.
   - Added `StructLayout` (`None`, `Uniform`, `Storage`) in `hlsl/dx12u_spirv.rs` so `SC_UNIFORM` structs and arrays use 16-byte `std140` strides and alignment instead of `std430` layout.
   - Added `Ty::ConstantBuffer(elem)` lowering in `emit_resources` (both struct and single-value variants), shared `used_b` slot tracking between `cbuffer` and `ConstantBuffer<T>` to prevent binding collisions, honored `packoffset`, decorated matrix and matrix-array members with `MatrixStride 16` plus `RowMajor`/`ColMajor`, and fixed `std140_size_align` for row-major matrices.
   - Added `expr_rooted_in_buffer_resource` fast path in `emit_expr` (`ExprKind::Member`) so `cb.lights[idx].pos` lowers directly via `OpAccessChain` and `OpLoad`.

3. **Binary DXIL `gs_6_5`, `hs_6_5`, and `ds_6_5` audit and hardening (`dxil.rs`, `dxil_mesh_sm66_tests.rs`)**:
   - Fixed `DXOP_LOAD_OUTPUT_CONTROL_POINT` in `dxil.rs` to resolve `sig_id` against `self.module.outputs` when executing in Hull stage (previously always searched `self.module.inputs`).
   - Guarded `DXOP_EMIT_STREAM`, `DXOP_CUT_STREAM`, and `DXOP_EMIT_THEN_CUT_STREAM` to `ShaderStage::Geometry` and clamped stream indices to `0..=3`.
   - Suppressed `VertexOrderCw`/`VertexOrderCcw` execution modes on `IsoLines` Domain shaders when `out_prim != 1`.
   - Bitcast fallback zeroes in `DXOP_DOMAIN_LOCATION`, `DXOP_OUTPUT_CONTROL_POINT_ID`, `DXOP_GS_INSTANCE_ID`, `DXOP_LOAD_OUTPUT_CONTROL_POINT`, and `DXOP_LOAD_PATCH_CONSTANT` to the instruction return type.
   - Added binary LLVM bitcode unit test `entry426_binary_dxil_gs65_hs65_ds65_parity` covering multi-stream `gs_6_5`, `hs_6_5` and `ds_6_5` across `IsoLines`, `Triangles`, and `Quads`, and a `cs_6_5` negative stage guard, validated pre-opt, post-opt, and double-opt.

4. **Integration tests and 2,640-case fuzz suite (`crates/al-shader/tests/entry426_cbuf_arrays_sm66_pack_dxil_gs_tess_fuzz.rs`)**:
   - `entry426_sm66_pack_unpack_and_bitops_parity_all_targets`: tests all 8 pack/unpack intrinsics plus signed/unsigned/vector bit ops across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` with zero vendor extensions.
   - `entry426_dxbc_bfi_bfe_spirv_parity`: tests live SM5 DXBC `Ubfe`/`Ibfe`/`Bfi` lowering and SPIR-V validation.
   - `entry426_cbuffer_struct_arrays_packing_and_helper_params`: tests dynamic struct arrays, nested structs after scalars, `float[4]`, matrices, `packoffset(c90)`, non-colliding auto `bN` slots, and chained `ConstantBuffer<T>` helper calls across all 5 targets.
   - `entry426_hlsl_gs_hs_ds_capability_gating`: verifies `gs_6_5`, `hs_6_5`, and `ds_6_5` capability gating and pack/unpack/bit-op compilation.
   - `entry426_fuzz_2640_cases_all_8_stages`: runs 2,640 deterministic cases (330 per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`, `gs_6_5`, `hs_6_5`, and `ds_6_5`), validating pre-opt, post-opt, double-opt, and strict capability gating with 0 panics.

## Verification

- Toolchain: `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader` (CPU-only, no GPU tests run)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader`: PASS (485 passed, 0 failed, 0 ignored; 293 unit tests + 192 integration tests across 31 integration test binaries, including 2,640 deterministic fuzz cases)
- Policy check: zero em dashes, zero banned identifiers, and only `crates/al-shader/**` and `docs/devlog/entries/0426_*.md` modified.
