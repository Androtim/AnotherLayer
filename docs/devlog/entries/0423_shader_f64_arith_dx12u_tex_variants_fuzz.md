# Entry #423: Exact IEEE-754 f64 Arithmetic, DX12U Texture Variant Parity, and 2,640-Case Fuzz Suite

- Date: 2026-12-20
- Branch: `entry423-shader-f64-arith-dx12u-tex-variants-fuzz` (base `cd8dd7c`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0423_shader_f64_arith_dx12u_tex_variants_fuzz.md` only (0 external crates; `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Fixed the live RTX 4060 Ti `ScalarTy::Double` arithmetic bug uncovered in Entry #421 across the SM5/SM6 HLSL lowering path (`lower.rs`, `intrinsics.rs`, `dxbc.rs`, `sm5_spirv.rs`), closed matching `double` intrinsic gaps in `dx12u_spirv.rs`, and completed `Texture1D`, `Texture1DArray`, `Texture2DArray`, `Texture3D`, `TextureCube`, `TextureCubeArray`, `Texture2DMS`, `Texture2DMSArray`, `RWTexture1D`, `RWTexture1DArray`, `RWTexture2DArray`, and `RWTexture3D` parity in `dx12u_spirv.rs` with strict capability gating and `OpImageTexelPointer` atomics.

## Changes

1. **Exact IEEE-754 `f64` arithmetic, comparisons, ternary, and math intrinsics (`dxbc.rs`, `sm5_spirv.rs`, `hlsl/lower.rs`, `hlsl/intrinsics.rs`, `hlsl/dx12u_spirv.rs`)**:
   - Added internal SM5/SM6 extension opcodes `0x380..=0x395` (`Dadd`, `Dsub`, `Dmul`, `Ddiv`, `Drem`, `Dneg`, `Deq`, `Dne`, `Dlt`, `Dle`, `Dge`, `Dgt`, `Dfma`, `Dmin`, `Dmax`, `Dabs`, `Drcp`, `Dsqrt`, `Dfloor`, `Dceil`, `Dtrunc`, `Dfrac`) in `dxbc.rs` and lowered them in `sm5_spirv.rs` using `ensure_f64_type()` and `ensure_v2u32_type()` (keeping pure `double` shaders free of `OpCapability Int64`).
   - Added `OP_F_SUB` (131), `OP_F_ORD_GREATER_THAN` (186), and `OP_F_ORD_LESS_THAN_EQUAL` (188) to `sm5_spirv.rs` along with opcode spec assertions.
   - Added `f64_reg_mask` in `hlsl/lower.rs` and replaced the 32-bit integer fallthroughs in `eval_binary`, `eval_assign` (`+=`, `-=`, `*=`, `/=`, `%=`), `eval_unary` (negation and multi-register `++`/`--`), and `eval_ternary` / `eval_ternary_typed` (vector bool condition swizzles `[0, 0, 1, 1]` and `[2, 2, 3, 3]` for 64-bit vectors).
   - Fixed `double` vector comparison lowering in `eval_binary` to use vector element count (rather than 32-bit slot count from `ty_lanes`) so `double2`, `double3`, and `double4` comparisons pack cleanly into one bool register.
   - Wired `ScalarTy::Double` in `hlsl/intrinsics.rs` for `abs`, `min`, `max`, `clamp`, `mad`, `fma`, `rcp`, `sqrt`, `floor`, `ceil`, `trunc`, and `frac`.
   - Aligned `hlsl/dx12u_spirv.rs` so `abs`, `min`, `max`, `clamp`, `rcp`, `mad`, `fma`, `sqrt`, `rsqrt`, `floor`, `ceil`, `round`, `trunc`, `frac`, and `sign` preserve `ScalarTy::Double` instead of falling through to integer GLSL ops or down-casting to `float`, and updated `BinaryOp::Ne` on `ScalarTy::Double` to emit `OP_F_UNORD_NOT_EQUAL`.

2. **DX12U texture and `RWTexture` variant parity with strict capability gating (`hlsl/dx12u_spirv.rs`)**:
   - Extended `SpvBuilder::t_image_ms` (keyed including `ms`) to emit `Sampled1D` (43), `Image1D` (44), `SampledCubeArray` (45), `ImageCubeArray` (34), and `ImageMSArray` (48) strictly when an image type actually requires each capability.
   - Replaced `ResourceBindingInfo::Texture2D` with general `ResourceBindingInfo::Texture { var_id, elem_ty, dim, arrayed, ms }` covering `Texture1D`, `Texture1DArray`, `Texture2D`, `Texture2DArray`, `Texture3D`, `TextureCube`, `TextureCubeArray`, `Texture2DMS`, and `Texture2DMSArray` in `ms_6_5`, `as_6_5`, and `lib_6_5` shaders.
   - Added `SampleLevel`, `SampleCmpLevelZero`, `Load` (including multisample `IMAGE_OPERAND_SAMPLE`), `Gather`/`GatherRed`/`GatherGreen`/`GatherBlue`/`GatherAlpha`, `GatherCmp*`, and `GetDimensions` (with mip/levels for non-MS and `OpImageQuerySize` + `OpImageQuerySamples` for MS) on all texture variants.
   - Added `rw_image_format` (`R32UI`/`R32I`/`R32F` for scalar `RWTexture*` and `RGBA32UI`/`RGBA32I`/`RGBA32F` for vectors), `RWTexture*.Load(coord)`, and `Interlocked*` atomics on `LValue::ImageElem` via `OpImageTexelPointer` (`StorageClass::Image = 11`).

3. **Integration tests and 2,640-case fuzz suite (`crates/al-shader/tests/entry423_f64_arith_dx12u_tex_variants_fuzz.rs`)**:
   - `entry423_f64_entry421_repros_and_scalar_arith_sm5_sm6`: verifies both Entry #421 repros (`double(1.5) + double(-10.0) + double(3.0)` and `uint64_t(double(16) + double(8) * 0.25) + 21`), all scalar `double` ops/compares/ternary/intrinsics, and strict `Float64`/`Int64` gating.
   - `entry423_f64_vectors_double2_double3_double4_sm5_sm6_and_dx12u`: verifies `double2`, `double3`, and `double4` across SM5/SM6 (`cs_6_6`) and DX12U (`ms_6_5`) with `f64`-typed arithmetic, negation, comparisons, and GLSL extended ops.
   - `entry423_dx12u_tex_variants_ms_as_dxr_and_cap_gating`: verifies all texture and `RWTexture` variants, `SampleLevel`, `SampleCmpLevelZero`, `Load`, `Gather*`, `GatherCmp`, `GetDimensions`, `OpImageTexelPointer` atomics, and strict isolation of `Sampled1D`, `Image1D`, `SampledCubeArray`, `ImageCubeArray`, and `ImageMSArray`.
   - `entry423_fuzz_2640_f64_arith_dx12u_tex_variants`: runs 2,640 deterministic cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`), validating pre-opt, post-opt, double-opt, and optimizer idempotence with 0 panics.

## Verification

- Toolchain: `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader` (CPU-only, no GPU tests run)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader`: PASS (479 passed, 0 failed, 0 ignored; 292 unit tests + 187 integration tests across 30 integration test binaries including 2,640 deterministic fuzz cases)
- Policy check: zero em dashes, zero banned identifiers, and only `crates/al-shader/**` and `docs/devlog/entries/0423_*.md` modified.
