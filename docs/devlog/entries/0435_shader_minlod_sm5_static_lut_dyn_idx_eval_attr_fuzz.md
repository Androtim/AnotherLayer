# Entry #435: SM5/DXBC MinLOD Forwarding, Static Const LUT Dynamic Indexing Fix, MSAA Sample Query and Attribute Parity, and 2,640 Fuzz Cases

- Date: 2026-12-20
- Branch: `entry435-shader-minlod-sm5-static-lut-dyn-idx-eval-attr-fuzz` (base `1529a18`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0435_shader_minlod_sm5_static_lut_dyn_idx_eval_attr_fuzz.md` only (0 external crates; `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Resolved both Entry #431 follow-up findings inside `crates/al-shader`, completed MSAA sample query and fragment attribute evaluation parity across `lower.rs`/`sm5_spirv.rs` and `dx12u_spirv.rs`, and added [entry435_minlod_sm5_static_lut_dyn_idx_eval_attr_fuzz.rs](../../../crates/al-shader/tests/entry435_minlod_sm5_static_lut_dyn_idx_eval_attr_fuzz.rs) with CPU SPIR-V evaluation parity and 2,640 deterministic fuzz cases.

## Changes

1. **Entry #431 Finding 1: SM5/DXBC `MinLOD`/`clamp` forwarding (`dxbc.rs`, `sm5_emit.rs`, `intrinsics.rs`, `sm5_spirv.rs`)**:
   - Added internal opcode control flag `SM5_SAMPLE_CTRL_MIN_LOD` (`1 << 14`) and `Sm5Instruction::sample_min_lod_operand(base_operands)` in `dxbc.rs` to mark a trailing scalar float `min_lod` operand on `sample`, `sample_b`, `sample_d`, `sample_c`, and their `sparse_sample*` counterparts without affecting standard D3D10/D3D11 sample tokens.
   - Updated `intrinsics.rs::emit_texture_sample` so `Sample`, `SampleBias`, `SampleGrad`, and `SampleCmp` (normal and sparse residency variants) retain and forward the optional `clamp` argument instead of discarding it.
   - Updated `sm5_spirv.rs` to add `CAP_MIN_LOD` (42), `IMAGE_OPERAND_MIN_LOD` (0x80), and strict `uses_min_lod` capability gating, matching `dx12u_spirv.rs`:
     - `SampleGrad` / `SparseSampleD`: emits `IMAGE_OPERAND_GRAD [| CONST_OFFSET] [| MIN_LOD]` + `CAP_MIN_LOD` on all stages.
     - `Sample` / `SampleBias` / `SampleCmp` (and sparse forms): emits `IMAGE_OPERAND_MIN_LOD` + `CAP_MIN_LOD` in ascending SPIR-V bit order on fragment shaders, and falls back to `GLSL.std.450 FMax` clamping explicit LOD on non-fragment stages (never combining `LOD` with `MIN_LOD`, and omitting `CAP_MIN_LOD` when no `MinLod` operand is emitted).
   - **Follow-up note for `crates/al-rhi`**: Entry #431's `cs_6_6` Test 1 pinned slots `3, 7, 10, 16, 18, 23` to unclamped results while this clamp argument was dropped. With this fix in place, those 6 slots now reflect true `MinLOD` clamping (matching `ms_6_5` and `lib_6_5`), so the next `al-rhi` pass should update those 6 expectations to exact clamped mip values.

2. **Entry #431 Finding 2: Dynamic indexing of `static const` struct/matrix/nested array LUTs (`lower.rs`)**:
   - Root cause: in `lower.rs::eval_init_from_cursor`, the nested-brace unwrap check ran even on the top-level composite call from `eval_init` (which had already stripped the outer braces of the array/matrix/struct initializer). For any array with nested braces (such as `kTapsNested[4]` and `kBasis[3]`), element 0's inner `{ ... }` was mistakenly unwrapped as the initializer for the entire array, leaving elements `1..N` zero-initialized while flat initializers (`kTapsFlat[2]`) succeeded.
   - Fixed by threading `allow_unwrap_nested: bool` into `eval_init_from_cursor` (`false` at top level from `eval_init` and immediately after unwrapping one nested brace layer; `true` for recursive child elements, matrix rows, and struct fields).
   - Verified with a CPU SPIR-V interpreter in `entry435_finding2_static_lut_switch_cpu_eval_parity`: `cs_6_6` and `ps_6_6` now match `eval_lut_switch_cpu_ref` bit-exact pre-opt and post-opt across all tested parameter sets (including Entry #431's exact `params=[-1, 2, 1, 1]` returning `[16.0, 1.0, 6, 6]`), plus nested struct-of-struct arrays and mixed nested/flat `float3x3` arrays.

3. **MSAA sample query and fragment attribute evaluation parity (`dxbc.rs`, `sm5_emit.rs`, `lower.rs`, `intrinsics.rs`, `sm5_spirv.rs`, `dx12u_spirv.rs`)**:
   - Added `SM5_OP_SAMPLE_INFO` (`0x6F`), `Sm5Opcode::SampleInfo`, `REG_RASTERIZER` (`14`), `Sm5RegType::Rasterizer`, and `Op::rasterizer()` in `dxbc.rs`/`sm5_emit.rs`.
   - Shared standard D3D11/D3D12 2x/4x/8x/16x MSAA sample offset tables (`MSAA_STANDARD_POS_*`) between `sm5_spirv.rs` and `dx12u_spirv.rs`, and implemented `GetRenderTargetSampleCount()` and `GetRenderTargetSamplePosition(idx)` using `OpSpecConstant` (`SpecId = 0`, default `1`), matching `dxil.rs`.
   - Added `Texture2DMS.GetSamplePosition(idx)` and `Texture2DMSArray.GetSamplePosition(idx)` in `dx12u_spirv.rs` (`CAP_IMAGE_QUERY` + `OpImageQuerySamples`).
   - Added pixel-stage-only checks for `EvaluateAttributeAtCentroid`, `EvaluateAttributeAtSample`, and `EvaluateAttributeSnapped` in `intrinsics.rs` and `dx12u_spirv.rs`, and tightened `uses_eval_ops` in `sm5_spirv.rs` so `CAP_INTERPOLATION_FUNCTION` and `CAP_SAMPLE_RATE_SHADING` are emitted strictly when fragment input interpolation ops are lowered.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- Tests added in `entry435_minlod_sm5_static_lut_dyn_idx_eval_attr_fuzz.rs`:
  - `entry435_finding1_sm5_minlod_clamp_sample_bias_grad_cmp_and_sparse` (fragment normal + sparse `Sample`/`SampleBias`/`SampleGrad`/`SampleCmp`, Entry #431 `cs_6_6` slots `3, 7, 10, 16, 18, 23`, constant-folded `[2.0, 1.5, 1.25]` explicit LOD checks, dynamic `GLSL.std.450 FMax` fallback checks, strict `CAP_MIN_LOD` gating)
  - `entry435_finding2_static_lut_switch_cpu_eval_parity` (CPU SPIR-V interpreter bit-exact parity across pre-opt and post-opt `cs_6_6`/`ps_6_6` for Entry #431 `EvalLutSwitch`, nested struct-of-struct arrays, and mixed nested/flat `float3x3` arrays)
  - `entry435_msaa_sample_queries_and_eval_attr_parity` (`Texture2DMS`/`2DMSArray.GetSamplePosition`, `GetRenderTargetSampleCount`, `GetRenderTargetSamplePosition`, `EvaluateAttribute*`, and negative non-fragment gating across `vs_6_5`, `ps_6_6`, `cs_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`)
  - `entry435_deterministic_fuzz_2640_cases` (440 cases per stage across `vs_6_5`, `ps_6_6`, `cs_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`; validated pre-opt, post-opt, double-opt idempotent, 0 panics)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: **502 passed, 0 failed, 0 ignored** (35 test binaries + 0 doctests)
