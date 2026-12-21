# Entry #473: Real `fxc.exe` SM5 `hs_5_0` Tessellation Lowering, DX12U 16-Bit `std430` Strides, and 2,640 Fuzz Cases

- Date: 2026-12-21
- Branch: `entry473-shader-fxc-hs5-tess-dx12u-std430-16bit-stride-fuzz` (base `bba155e`)
- Scope: `crates/al-shader/src/sm5_spirv.rs`, `crates/al-shader/src/tessellation.rs`, `crates/al-shader/src/hlsl/dx12u_spirv.rs`, `crates/al-shader/tests/entry473_fxc_hs5_tess_16bit_std430_stride_fuzz.rs`, and `docs/devlog/entries/0473_shader_fxc_hs5_tess_16bit_std430_stride_fuzz.md` only (`Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched; zero external crates; strictly CPU-only on Windows).

## Summary

Closes both follow-up shader findings flagged in Entries #469 and #470:

1. **Real Microsoft `fxc.exe` `hs_5_0` + `ds_5_0` tessellation lowering (closes Entry #470 gap):**
   - Verified real Windows SDK `fxc.exe` output across triangle and quad domains (omitted `hs_control_point_phase` pass-through, `vForkInstanceID`-indexed `o[r0.x + 0].x` / `o[r0.x + 4].x` stores, distinct edge/inside factors, `hs_join_phase` reading `vpc#` and `vpc[r0.x + k].x`, `dcl_immediateConstantBuffer` (`icb`) loads, extra user patch-constant outputs, and matching `ds_5_0` shaders).
   - Fixed `crates/al-shader/src/sm5_spirv.rs`:
     - Implemented dynamic relative-indexed patch-constant output stores (`o[r0.x + base].x`) and reads (`o[r0.x + base].x`, `vpc[r0.x + base].x`) via structured `OpIEqual` + `OpSelect` dispatch across `o_patch_vars` (and `ds_patch_const_in_regs`/`ds_in_patch_vars` in Domain shaders).
     - Fixed `Hull` `hs_join_phase` reads of `Sm5RegType::InputPatchConstant` (`vpc#`) to read from `o_patch_vars` instead of empty Domain-shader input tables.
     - Replaced single-slot `tess_factor_outer_idx` / `tess_factor_inner_idx` tracking with per-component `tess_factor_comps: [Option<(bool, u32)>; 4]` mapped directly from `D3D10_SB_NAME` (`11..=22`) and `op.write_mask`, plus `has_non_tess_patch_output` / `has_non_tess_patch_input` flags so split/packed declarations (such as `o0.xyz` edges + `o0.w` inside, or non-zero component offsets) extract the exact component indices into `gl_TessLevelOuter` / `gl_TessLevelInner` without creating bogus `Location Patch` variables.
     - Deferred `emit_hs_patch_outputs` until after all fork/join patch phases complete (while still flushing on early conditional `ret` or missing phase exit label) so earlier phases do not overwrite later-phase outputs with zeros.
   - Updated `crates/al-shader/src/tessellation.rs` so `parse_sm5_hull_metadata` and `parse_sm5_domain_metadata` also walk nested `rel_index` operands when tracking system-value register reads.

2. **Exact 16-bit `std430` storage sizing in DX12U compiler (closes Entry #469 gap):**
   - Updated `crates/al-shader/src/hlsl/dx12u_spirv.rs::std430_size_align` so `Float16`, `Int16`, and `Uint16` scalars return `(2, 2)`, 2-component vectors return `(4, 4)`, 3-component vectors return `(6, 8)`, 4-component vectors return `(8, 8)`, and 16-bit-only structs use natural 2-byte minimum alignment (keeping empty structs at `(4, 4)`).
   - Lowered minimum storage array stride clamping at storage buffer and fixed-array emission sites from `.max(4)` to `.max(2)` so scalar `float16_t` / `int16_t` / `uint16_t` arrays emit `ArrayStride = 2`, `vec2` emits `4`, and `vec3`/`vec4` emit `8`.

3. **New integration test suite ([entry473_fxc_hs5_tess_16bit_std430_stride_fuzz.rs](../../../crates/al-shader/tests/entry473_fxc_hs5_tess_16bit_std430_stride_fuzz.rs)):**
   - `entry473_fxc_real_hs5_ds5_tri_quad_uniform_distinct_join_icb_compile_and_validate`: Tests 10 unmodified real `fxc.exe` `hs_5_0` / `ds_5_0` DXBC binaries with `validate_spirv`, `validate_tessellation_spirv`, double-opt idempotency, and checks for exact stored `TessLevelOuter` / `TessLevelInner` indices, `OpControlBarrier`, `OpLoopMerge`, `OpSelect` dynamic dispatch, `icb` `OpConstantComposite` initializer, and user `Location 4 Patch` outputs.
   - `entry473_split_o0_xyz_and_o0_w_packed_tess_factors`: Tests split `o0.xyz` / `o0.w` tri factors, packed `o0.xyzw` + non-zero-offset `o1.yz` quad factors, and paired `vpc0.xyz` / `vpc0.w` DS inputs.
   - `entry473_dx12u_16bit_std430_array_strides_all_dx12u_stages`: Verifies exact `ArrayStride` decorations across `ms_6_5`, `as_6_5`, and `lib_6_5` (`float16_t4` = `8`, `int16_t2`/`uint16_t2` = `4`, `float16_t3` = `8`, `float16_t` = `2`, `S16One` = `2`, `S16Pair` = `4`, `S16Nested` = `32`) plus exact 16-bit capability isolation.
   - `entry473_deterministic_fuzz_2640_cases`: Runs 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` (528 per stage; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

## Verification

- Windows toolchain: `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`, strictly CPU-only)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: PASS (**549 passed, 0 failed, 0 ignored** across 46 test suites, including all 4 new `entry473` tests and 2,640 fuzz cases)
- Policy token and em/en dash scan across all modified and new files: 0 hits.
