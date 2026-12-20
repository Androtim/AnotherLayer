# Entry #407: HLSL Entry-Point Out/InOut Parameters, Non-Square Matrix Hardening, Projective Sampling, Min16Float/Half, and 2,640 Fuzz Cases

- Date: 2026-12-20
- Branch: `entry407-shader-entry-out-params-nonsquare-mul-half-fuzz` (base `454bd74`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0407_shader_entry_out_params_nonsquare_mul_half_fuzz.md` only (0 external crates; `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Resolved Entry #405's follow-up finding in the pure-Rust HLSL compiler so entry-point `out` and `inout` parameters route to output signatures and registers across PS, VS, GS, HS, and DS, hardened non-square matrix operations and cbuffer packing, added legacy projective sampling (`tex2Dproj`, `tex3Dproj`, `texCUBEproj`), fixed templated `vector<T, N>` / `matrix<T, R, C>` cast and constructor parsing for `min16float`/`half`, and added a 2,640-case deterministic fuzz suite validated pre-opt, post-opt, and double-opt with `validate_spirv`.

## Changes

1. **Entry-point `out` and `inout` parameter lowering (`crates/al-shader/src/hlsl/lower.rs`)**:
   - Added `EntryOutParam` and `Lowerer::entry_out_params` (keeping `entry_outputs` dedicated to the return value so mixed return + `out`/`inout` signatures work cleanly).
   - Extracted `emit_val_to_sig_fields` and added `emit_entry_out_param_writes`, invoked before every entry-point `OP_RET` (including early `return;` statements inside branches and fallthrough returns).
   - Updated `prog_stage` (PS/VS) so `ParamDir::Out` parameters are flattened only into `osgn_elems` with zero-initialized local temps (fixing `out uint covOut : SV_Coverage` previously being treated as input `vCoverage`), `ParamDir::InOut` parameters are flattened into both `isgn_elems` and `osgn_elems`, `entry_input_regs` tracks only input-backed parameters, and `[earlydepthstencil]` checks the full `osgn_elems` including `out float depth : SV_Depth` / `SV_DepthGreaterEqual` / `SV_DepthLessEqual`.
   - Extended `flatten_sig_type` so `SV_TargetN` (`sysval == 64`) always maps to register `N` (preserving reversed declaration order such as `out float4 rt1 : SV_Target1, out float4 rt0 : SV_Target0`) and increments indices for `SV_Target` arrays.
   - Added non-stream `out`/`inout` handling in GS (`stage_code == 2`, preserving `PointStream`/`LineStream`/`TriangleStream`), HS (`stage_code == 3`, both control-point phase and `patchconstantfunc`), and DS (`stage_code == 4`).

2. **Non-square matrix hardening (`crates/al-shader/src/hlsl/lower.rs`, `crates/al-shader/src/hlsl/intrinsics.rs`)**:
   - Updated `emit_mul_intrinsic` scalar-times-matrix fallback to mask each row to `(1 << cols) - 1` instead of writing unused lanes.
   - Tightened `eval_init_from_cursor` so direct matrix cast fast-path triggers only for a single matching or larger matrix initializer (preventing failures on multi-argument constructors such as `float4x4(m3x4, float4(...))`).
   - Updated `load_from_cb_dyn` to return `row_major: true` in register value types after loading/transposing and to advance `Ty::Array` strides via `pack_cbuffer_ty` so arrays of structs with non-square `column_major` matrices match cbuffer layout.
   - Added `transpose` and hardened `mul` dimension/promotion checks in `infer_expr_ty`.

3. **Legacy projective sampling and `min16float`/`half` parsing (`crates/al-shader/src/hlsl/intrinsics.rs`, `crates/al-shader/src/hlsl/parser.rs`)**:
   - Added `tex2Dproj`, `tex3Dproj`, and `texCUBEproj` via `Mode::Proj` in `eval_legacy_tex_sample`, dividing `.xy`/`.xyz` by `.w` using `OP_DIV` before emitting `OP_SAMPLE`.
   - Added `vector<T, N>` and `matrix<T, R, C>` recognition in `try_parse_cast` and `parse_primary` and switched their dimension expressions from `parse_expr()` to `parse_add()` so closing `>` is not consumed as a comparison operator.

4. **Tests and fuzzing (`crates/al-shader/tests/entry407_entry_out_params_nonsquare_mul_half_fuzz.rs`)**:
   - Added 7 targeted tests covering PS `out`/`inout` `SV_Coverage`, `SV_Depth`, `SV_DepthGreaterEqual`, `SV_DepthLessEqual`, `SV_TargetN` (including reversed order), struct out params with early returns, mixed return + out params, `[earlydepthstencil]` + `out SV_Depth` (`X3692`), VS/GS/HS/DS `out`/`inout` params, all 6 non-square matrix shapes (`float2x3`, `float3x2`, `float2x4`, `float4x2`, `float3x4`, `float4x3`) across `mul`/`transpose`/indexing/casts/`row_major`/`column_major` cbuffer and `StructuredBuffer` layouts (`RDEF` size 640 bytes), `ConstantBuffer<T>` array access, `tex2Dproj`/`tex3Dproj`/`texCUBEproj` (`OpFDiv` + `OpImageSampleImplicitLod` + `X3013`/`X3017` errors), and `min16float`/`half` vector/matrix arithmetic, casts, and `f32tof16`/`f16tof32`.
   - Added `fuzz_2640_entry_out_params_nonsquare_mul_half_cases`: 2,640 deterministic cases (660 per family) validated pre-opt, post-opt, and double-opt with `validate_spirv` (0 panics).

## Verification

Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`.

- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --test entry407_entry_out_params_nonsquare_mul_half_fuzz`: **8 passed, 0 failed** (7.31s; includes 2,640 fuzz cases)
- Full `cargo test -p al-shader -- --quiet`: **447 passed, 0 failed, 0 ignored** (287 unit tests + 160 integration/fuzz tests across 25 binaries)
