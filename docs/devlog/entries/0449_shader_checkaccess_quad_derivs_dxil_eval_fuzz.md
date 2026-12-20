# Entry #449: `CheckAccessFullyMapped` on DX12U Stages, SM 6.6 Quad and Derivative Parity, Binary DXIL Hardening, and 2,640 Fuzz Cases

- Date: 2026-12-21
- Branch: `entry449-shader-dx12u-checkaccess-mesh-derivatives-dxil-sm66-waves-fuzz` (base `3ae3d96`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0449_shader_checkaccess_quad_derivs_dxil_eval_fuzz.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Closed Entry #444's follow-up by implementing `CheckAccessFullyMapped(uint status)` directly in `dx12u_spirv.rs` so `ms_6_5`, `as_6_5`, and `lib_6_5` match `sm5_spirv.rs` without `X3004`. Added full SM 6.6 quad (`QuadSwapX`, `QuadSwapY`, `QuadSwapDiagonal` alongside `QuadReadLaneAt` and `QuadReadAcross*`) and derivative (`ddx`, `ddy`, `ddx_coarse`, `ddy_coarse`, `ddx_fine`, `ddy_fine`, `fwidth`) parity across `ps_6_6`, `cs_6_6`, and `ms_6_5` with strict `GroupNonUniformQuad` and `DerivativeControl` capability gating. Hardened binary DXIL bitcode translation for `dx.op.quadOp`, `dx.op.quadReadLaneAt`, `dx.op.checkAccessFullyMapped`, `dx.op.texture2DMSGetSamplePosition`, and `dx.op.evalCentroid` / `evalSampleIndex` / `evalSnapped` (including multi-row input lookup and arity/stage checks), and added [entry449_checkaccess_quad_derivs_dxil_eval_fuzz.rs](../../../crates/al-shader/tests/entry449_checkaccess_quad_derivs_dxil_eval_fuzz.rs) with 2,640 deterministic fuzz cases.

## Changes

1. **`CheckAccessFullyMapped` in `dx12u_spirv.rs`**:
   - Added `OP_IMAGE_SPARSE_TEXELS_RESIDENT` (316) and lowered `CheckAccessFullyMapped(uint status)` to `OpCapability SparseResidency` + `OpImageSparseTexelsResident` returning `bool`, with `X3013` arity validation.
   - Removes the `X3004` gap on `ms_6_5`, `as_6_5`, and `lib_6_5` flagged by Entry #444.

2. **SM 6.6 Quad and Derivative parity (`lower.rs`, `intrinsics.rs`, `sm5_spirv.rs`, `dx12u_spirv.rs`)**:
   - Added `QuadSwapX`, `QuadSwapY`, and `QuadSwapDiagonal` aliases in `lower.rs`, `intrinsics.rs`, and `dx12u_spirv.rs` alongside `QuadReadLaneAt` and `QuadReadAcross*`, gated strictly on `OpCapability GroupNonUniform` and `OpCapability GroupNonUniformQuad`.
   - Added `ddx_coarse`, `ddy_coarse`, `ddx_fine`, `ddy_fine`, and `fwidth` to `lower.rs` type inference.
   - Enabled SM 6.x compute derivatives in `intrinsics.rs` (instead of returning zero) and tracked `uses_deriv_ops` in `sm5_spirv.rs` so `cs_6_6` emits `OpExtension "SPV_KHR_compute_shader_derivatives"`, `OpCapability ComputeDerivativeGroupQuadsKHR` (5288), and `OpExecutionMode DerivativeGroupQuadsKHR` (5289) only when derivatives are actually used.
   - Implemented `ddx`, `ddy`, `ddx_coarse`, `ddy_coarse`, `ddx_fine`, `ddy_fine`, and `fwidth` in `dx12u_spirv.rs` for `ms_6_5` / `as_6_5` with `SPV_KHR_compute_shader_derivatives` and `DerivativeGroupQuadsKHR`: plain `ddx`/`ddy`/`fwidth` emit core `OpDPdx`/`OpDPdy`/`OpFwidth` without `DerivativeControl`, while `*_coarse`/`*_fine` emit `OpDPdxCoarse`/`OpDPdyCoarse`/`OpDPdxFine`/`OpDPdyFine` with `OpCapability DerivativeControl` (51). Rejects RT stages (`lib_6_5`) with `X3500` and `double` inputs with `X3017`.

3. **Binary DXIL container hardening (`dxil.rs`)**:
   - Registered all rows (`0..inp.rows.max(1)`) in `in_loc_vars` during input setup so multi-row attributes resolve each location cleanly.
   - Fixed `DXOP_EVAL_CENTROID`, `DXOP_EVAL_SAMPLE_INDEX`, and `DXOP_EVAL_SNAPPED` to honor `args[2]` (`rowIndex` -> `start_row + row`), reject non-pixel stages, and validate minimum argument counts (`4`, `5`, and `6`).
   - Hardened `DXOP_QUAD_OP`, `DXOP_QUAD_READ_LANE_AT`, and `DXOP_CHECK_ACCESS_FULLY_MAPPED` to validate argument counts and require a constant `dx.op.quadOp` direction in `0..=2` instead of silently defaulting missing or non-constant operands to `0`.
   - Verified `DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION` matches the shared D3D11/D3D12 standard sample tables and emits `OpCapability ImageQuery` + `OpImageQuerySamples`.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- Tests added in `entry449_checkaccess_quad_derivs_dxil_eval_fuzz.rs`:
  - `entry449_checkaccess_fully_mapped_parity_all_stages` (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5` sparse gather + `CheckAccessFullyMapped`, plus `X3013` arity checks)
  - `entry449_sm66_quad_intrinsics_and_strict_cap_gating` (all 7 quad intrinsics across all 5 stages + negative gating checks on baselines)
  - `entry449_derivatives_ps66_cs66_ms65_and_strict_cap_gating` (all 7 derivative intrinsics across `ps_6_6`, `cs_6_6`, `ms_6_5`; strict `DerivativeControl` gating; `X3500` on `lib_6_5`; `X3017` on `double`)
  - `entry449_binary_dxil_quad_checkaccess_msaa_eval_hardening` (binary DXIL containers for `quadOp` + `quadReadLaneAt` + sparse `textureGather` + `checkAccessFullyMapped`, `texture2DMSGetSamplePosition` + multi-row `eval*`, and 6 negative validation cases)
  - `entry449_deterministic_fuzz_2640_cases` (528 cases per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: **519 passed, 0 failed, 0 ignored** (39 test binaries + 0 doctests)
