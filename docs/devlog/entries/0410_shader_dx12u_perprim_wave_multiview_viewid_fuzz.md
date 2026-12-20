# Entry #410: PerPrimitiveEXT Mesh-to-Pixel Locations, Multiview SV_ViewID, and Full 20-Intrinsic Wave Parity

- Date: 2026-12-20
- Branch: `entry410-shader-dx12u-perprim-wave-multiview-viewid-fuzz` (base `8d2056c`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0410_shader_dx12u_perprim_wave_multiview_viewid_fuzz.md` only (0 external crates; `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Resolved Entry #408's follow-up item for non-builtin `PerPrimitiveEXT` Mesh-to-Pixel attributes, added Multiview `SV_ViewID` (`BuiltIn ViewIndex = 4440`, `OpCapability MultiView = 4439`) across VS, HS, DS, GS, PS, and MS (plus DXIL `dx.op.viewID`), and brought all 20 SM 6.x Wave intrinsics to parity across both the direct DX12 Ultimate backend (`ms_6_5`, `as_6_5`, `lib_6_5`) and the SM5/SM6 DXBC-to-SPIR-V backend (`vs/hs/ds/gs/ps/cs`).

## Changes

1. **Non-builtin `PerPrimitiveEXT` Mesh (`ms_6_5`) to Pixel (`ps_6_5`) interface (`dx12u_spirv.rs`, `ast.rs`, `parser.rs`, `hlsl/mod.rs`, `lower.rs`, `sm5_spirv.rs`, `spirv.rs`)**:
   - Split `setup_mesh_entry` into two passes so all `Vertices` (plus `Payload` and `Indices`) allocate first and `next_prim_loc` starts strictly at `next_vert_loc`. Non-builtin `PrimOut` fields never collide with `VertOut` Location slots, even when `out primitives` is declared before `out vertices`.
   - Added `sm_major` to `ShaderTarget` so `ps_6_*` behavior stays isolated from SM5 (`ps_5_0` / `ps_5_1`).
   - Added `is_per_primitive` parsing for `perprimitive` / `PerPrimitive` qualifiers and `[PerPrimitive]` attributes on struct fields and parameters, plus SM6-only recognition of `nointerpolation` fields with `PRIM*` / `PERPRIM*` semantics.
   - Passed `PerPrimitiveEXT` through an internal SM5 token marker (`8` in `DclInputPs` bits 14:11) into `sm5_spirv.rs`, emitting `PerPrimitiveEXT` + `Flat` and capability-gating `MeshShadingEXT` + `SPV_EXT_mesh_shader`.
   - Extended `validate_spirv` to require `MeshShadingEXT` and `SPV_EXT_mesh_shader` when `PerPrimitiveEXT` is used.
   - Updated `entry404_compute_struct_sysval_nested_io_fuzz.rs` (`ms_out.get(&0)` -> `ms_out.get(&3)`) to match the collision-free Location assignment.

2. **Multiview `SV_ViewID` (`BuiltIn ViewIndex = 4440`, `OpCapability MultiView = 4439`) (`lower.rs`, `sm5_spirv.rs`, `dx12u_spirv.rs`, `dxil.rs`, `spirv.rs`)**:
   - Mapped `SV_ViewID` to `sysval = 27` (matching DXIL `SemanticKind::ViewID = 27`) across VS, HS (control-point and patch-constant functions), DS, GS, and PS in `lower.rs`, and lowered `DclInputSgv`/`DclInputPsSgv` (`sv == 27`) to a signed 32-bit `Input` variable decorated with `BuiltIn ViewIndex` (plus `Flat` in Fragment), bitcast to `u32`, and strictly gated on `OpCapability MultiView`.
   - Added `SV_VIEWID` handling in `dx12u_spirv.rs` for `ms_6_x` standalone parameters and nested structs with `OpCapability MultiView` strictly gated on usage.
   - Updated `DXOP_VIEW_ID` (opcode 138) in `dxil.rs` to declare and load `BuiltIn ViewIndex` (replacing the previous constant `0`) with `OpCapability MultiView` gated on usage.
   - Extended `validate_spirv` to reject `BuiltIn ViewIndex` without `OpCapability MultiView`.

3. **Full 20 SM 6.x Wave intrinsics parity (`dx12u_spirv.rs`, `intrinsics.rs`, `lower.rs`, `dxbc.rs`, `sm5_emit.rs`, `sm5_spirv.rs`)**:
   - Added all 20 Wave intrinsics to `dx12u_spirv.rs` (for `ms_6_5`, `as_6_5`, and `lib_6_5` DXR stages): `WaveGetLaneIndex`, `WaveGetLaneCount`, `WaveIsFirstLane`, `WaveActiveAllTrue`, `WaveActiveAnyTrue`, `WaveActiveAllEqual` (scalar and vector), `WaveActiveBallot`, `WaveActiveCountBits`, `WaveActiveSum`, `WaveActiveProduct`, `WaveActiveMin`, `WaveActiveMax`, `WaveActiveBitAnd`, `WaveActiveBitOr`, `WaveActiveBitXor`, `WavePrefixSum`, `WavePrefixProduct`, `WavePrefixCountBits`, `WaveReadLaneFirst`, and `WaveReadLaneAt`.
   - Added the 3 missing intrinsics (`WaveActiveAllEqual`, `WaveActiveCountBits`, `WavePrefixProduct`) across `intrinsics.rs`, `lower.rs`, `dxbc.rs` (`0x31C..=0x31F`), `sm5_emit.rs`, and `sm5_spirv.rs`.
   - Strictly gated `GroupNonUniform`, `GroupNonUniformVote`, `GroupNonUniformArithmetic`, `GroupNonUniformBallot`, and `GroupNonUniformShuffle` on actual opcode usage.

4. **Tests & 2,640 deterministic fuzz cases (`crates/al-shader/tests/entry410_dx12u_perprim_wave_multiview_fuzz.rs`)**:
   - Added 3 targeted suites covering disjoint `MeshEXT` vertex/primitive Locations (including reversed parameter order), `ps_6_5` `PerPrimitiveEXT` + `ps_5_0` isolation + negative validator check, `SV_ViewID` across all 6 stages (VS, HS, DS, GS, PS, MS) with strict gating and negative validator check, and all 20 Wave intrinsics across `ms_6_5`, `as_6_5`, `lib_6_5`, and `cs_6_5` with per-capability gating checks.
   - Added `entry410_fuzz_2640_perprim_wave_multiview` exercising 2,640 deterministic cases across `ms_6_5`, `ps_6_5`, `as_6_5`, `lib_6_5`, `vs_6_5`, `hs_6_5`, `ds_6_5`, and `gs_6_5`, validated pre-opt, post-opt, and double-opt with `validate_spirv` (0 panics).

## Verification

- Toolchain: `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader`: PASS (457 passed, 0 failed, 0 ignored; 287 unit tests + 170 integration tests across 26 binaries including 2,640 deterministic fuzz cases)
- Policy check: zero em dashes, zero banned words, and only `crates/al-shader/**` and `docs/devlog/entries/0410_*.md` modified.
