# Entry #430: SampleBias/SampleGrad/LOD Parity, Static Const Struct/Matrix LUTs, Control-Flow Hardening, and SPIR-V Optimizer Audit

- Date: 2026-12-20
- Branch: `entry430-shader-samplegrad-lod-static-const-spvopt-fuzz` (base `00d41c0`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0430_shader_samplegrad_lod_static_const_spvopt_fuzz.md` only (0 external crates; `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Completed `SampleBias`, `SampleGrad` (with optional texel offset and `clamp`/`MinLod` arguments), `CalculateLevelOfDetail`, and `CalculateLevelOfDetailUnclamped` parity across both `hlsl/intrinsics.rs` + `sm5_spirv.rs` and `hlsl/dx12u_spirv.rs` for all six texture families (`Texture1D`, `Texture2D`, `Texture2DArray`, `Texture3D`, `TextureCube`, `TextureCubeArray`). Fixed `static const` non-integer globals and nested/flat brace initializers for struct and matrix array LUTs in `dx12u_spirv.rs`, verified `switch` fallthrough, negative signed cases, nested `break`/`continue` loops, and HLSL flow-control attributes across both backends, hardened `spv_opt.rs` on 64-bit constants, `OpAtomicFAddEXT`, and `OpDecorateId`, and added a 2,640-case deterministic fuzz suite covering six stages.

## Changes

1. **SampleBias, SampleGrad, CalculateLevelOfDetail, and CalculateLevelOfDetailUnclamped parity (`hlsl/intrinsics.rs`, `sm5_spirv.rs`, `hlsl/dx12u_spirv.rs`)**:
   - Enabled `CalculateLevelOfDetail` and `CalculateLevelOfDetailUnclamped` on `Ty::Texture1D` in `hlsl/intrinsics.rs` (previously missing while the other five texture types supported them).
   - Fixed optional `clamp` argument handling in `emit_texture_sample` for `Sample`, `SampleBias`, and `SampleGrad` across both offset-capable textures (`1D`, `2D`, `2DArray`, `3D`) and `Cube`/`CubeArray` (where the `clamp` parameter sits directly after the UV/gradients instead of raising a false texel-offset error).
   - Hardened `Sm5Opcode::SampleB` and `Sm5Opcode::SampleC` in `sm5_spirv.rs` to fall back to `OpImageSampleExplicitLod` / `OpImageSampleDrefExplicitLod` outside Fragment shaders (matching `SparseSampleB`/`SparseSampleC`).
   - Added full `Sample`, `SampleBias`, `SampleGrad`, `SampleCmp`, `CalculateLevelOfDetail` (`OpImageQueryLod .x`), and `CalculateLevelOfDetailUnclamped` (`OpImageQueryLod .y`) lowering in `hlsl/dx12u_spirv.rs`, including `const_ivec_offset_id`, `CAP_MIN_LOD`, ascending SPIR-V `ImageOperands` ordering, and `GLSL.std.450 FMax` clamping when explicit `Lod` is used on non-pixel stages (never combining `MinLod` with `Lod`).

2. **Static const struct/matrix LUTs and switch/loop hardening (`hlsl/dx12u_spirv.rs`)**:
   - Updated the `static_globals` filter in `hlsl/dx12u_spirv.rs` so only scalar integer/bool constants folded into `const_eval_ints` are skipped; `static const` floats, vectors, matrices, structs, and arrays are emitted as initialized function-scoped locals.
   - Added `collect_init_scalars`, `collect_flat_init_vals`, `push_val_to_flat_scalars`, and `construct_from_flat_scalars` so `construct_from_list` handles nested row lists (`{ {1,0,0}, {0,1,0}, {0,0,1} }`), flat brace lists, partial lists, and constructor lists for struct and matrix arrays.
   - Added `ExprKind::Cast` handling in `eval_const_i64_expr`.
   - Verified `switch` fallthrough, negative signed `case` labels, mid-switch `default:`, nested `break`/`continue` loops, and `[unroll]`/`[unroll(N)]`/`[loop]`/`[branch]`/`[flatten]` attributes across both backends.

3. **SPIR-V optimizer hardening audit (`spv_opt.rs`)**:
   - Recorded `id_types` for all `OP_CONSTANT` declarations with `ops.len() >= 3` (including 64-bit `f64`/`i64`/`u64` constants with `ops.len() == 4`), enabling accurate type checks and `OpCompositeExtract` folding on 64-bit constant composites without truncating them to 32 bits.
   - Added `OP_ATOMIC_F_ADD_EXT` to `is_local_memory_barrier_or_call` so `local_store_to_load_forward` treats float atomics as memory barriers.
   - Updated `OP_DECORATE_ID` handling in `visit_used_ids_mut` and `compact_module` so secondary `<id>` operands (such as `CounterBuffer`) are kept alive and remapped during compaction.

4. **Integration tests and 2,640-case fuzz suite (`crates/al-shader/tests/entry430_samplegrad_lod_static_const_spvopt_fuzz.rs`)**:
   - `ps_sample_bias_grad_lod_all_six_texture_types`: verifies `SampleBias`, `SampleGrad` (with offset/clamp), `CalculateLevelOfDetail`, and `CalculateLevelOfDetailUnclamped` on all six texture types across `ps_5_0` and `ps_6_6`, checking `Bias`, `ImageQuery`, and `OpImageQueryLod`.
   - `sample_grad_all_six_textures_across_dx12u_and_vs_cs_stages`: verifies `SampleGrad` across `vs_6_5`, `cs_6_6`, `ms_6_5`, and `lib_6_5`, plus `SampleBias` with `MinLod` clamping in `ms_6_5`.
   - `calculate_lod_rejected_in_non_pixel_stages`: verifies `X3020` errors for `CalculateLevelOfDetail*` in `cs_6_6` and `ms_6_5`.
   - `static_const_struct_matrix_luts_and_switch_loop_hardening_both_backends`: tests Poisson tap struct arrays (nested and flat init), cube-face matrix arrays with dynamic indexing, non-array `static const` vectors/matrices, negative switch cases with fallthrough, mid-switch `default:`, nested `break`/`continue`, and `[unroll]`/`[loop]`/`[branch]`/`[flatten]` across `ps_5_0`, `ps_6_6`, and `ms_6_5`.
   - `spv_opt_preserves_f64_i64_constants_and_folds_dvec2_extract`: verifies 64-bit `OpConstant` type tracking, `dvec2` extract folding, `f64`/`i64` preservation, and double-opt idempotency.
   - `spv_opt_preserves_image_texel_pointer_atomic_fadd_and_decorate_id`: verifies dead `OpImageTexelPointer` elimination, live `OpImageTexelPointer` + `OpAtomicIAdd` + `OpAtomicFAddEXT` preservation, and `OpDecorateId` (`CounterBuffer`) compaction.
   - `spv_opt_preserves_per_primitive_multiview_and_wavemultiprefix_loops`: verifies `PerPrimitiveEXT`, `BuiltIn ViewIndex`, and `WaveMultiPrefixSum` loops survive optimization.
   - `fuzz_2640_samplegrad_lod_static_const_switch_across_six_stages`: runs 2,640 deterministic cases (440 per stage across `vs_6_5`, `ps_6_6`, `cs_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`), validating pre-opt, post-opt, and strict double-opt idempotency with 0 panics.

## Verification

- Toolchain: `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader` (CPU-only, no GPU tests run)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader`: PASS (493 passed, 0 failed, 0 ignored; 293 unit tests + 200 integration tests across 32 integration test binaries, including 2,640 deterministic fuzz cases)
- Scope check: only `crates/al-shader/**` and `docs/devlog/entries/0430_shader_samplegrad_lod_static_const_spvopt_fuzz.md` modified.
