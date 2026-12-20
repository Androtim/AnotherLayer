# Entry 0404: Native HLSL Struct-Parameter System-Value Lowering, Nested Struct I/O, and 2,640 Fuzz Cases

Date: 2026-12-20
Branch: `entry404-shader-compute-struct-sysval-params-nested-io-fuzz` (base `f8a7baf`)

## Summary

Added native HLSL entry-point struct-parameter system-value semantic lowering across `cs_*`, `ms_*`, and `as_*`, plus recursive nested struct input/output lowering across `vs_*`, `ps_*`, `gs_*`, and `ms_*`. This removes the compiler gap that previously required Entry #401's temporary `flatten_compute_input_struct_params` workaround for SPIRV-Cross compute shaders (such as `instancing-compute-sapp` and `computeboids-sapp`). Added 6 targeted and fuzz tests including 2,640 deterministic fuzz cases validated pre-opt, post-opt, and double-opt with `validate_spirv` (0 panics).

Only `crates/al-shader/**` and this devlog were modified (0 external crates added).

## Changes

1. **Compute (`cs_*`) struct-parameter system-value lowering (`crates/al-shader/src/hlsl/lower.rs`)**
   - Added recursive `lower_compute_sysval_type` to flatten struct, nested struct, and scalar/vector entry-point parameters carrying `SV_DispatchThreadID`, `SV_GroupID`, `SV_GroupThreadID`, and `SV_GroupIndex` (case-insensitive).
   - Deduplicated `OP_DCL_INPUT` declarations per system register (`Reg::ThreadId`, `Reg::ThreadGroupId`, `Reg::ThreadIdInGroup`, `Reg::ThreadIdInGroupFlattened`) while still moving each field into its own temp register so duplicate semantics across multiple struct and scalar parameters never alias or re-declare builtins.
   - Verified empty struct parameters compile cleanly with 0 declarations, and the exact SPIRV-Cross pattern (`static uint3 gl_GlobalInvocationID; struct SPIRV_Cross_Input { uint3 gl_GlobalInvocationID : SV_DispatchThreadID; }; void comp_main() { ... } void main(SPIRV_Cross_Input stage_input) { ... }`) compiles directly without any preprocessor rewrite.
   - Added structured `X3502` diagnostics (no panics) reporting exact nested field paths (for example `o.inner.nope`) when a compute struct parameter has a missing semantic, a non-system-value or wrong-stage semantic, or an unsupported field type (such as arrays or matrices).

2. **Recursive nested struct outputs across VS, PS, GS, HS, and DS (`crates/al-shader/src/hlsl/lower.rs`)**
   - Added `resolve_sig_path_reg` and updated `emit_return_value_writes` to walk arbitrary `SigField.path` depth across nested structs, structs containing arrays (such as `SV_ClipDistance`), arrays of structs, and nested `SV_Depth` / `SV_Target*` / `SV_RenderTargetArrayIndex` / `SV_ViewportArrayIndex` outputs.
   - Previously `emit_return_value_writes` only resolved a single struct level (plus one optional array index). The recursive walker now matches `flatten_sig_type` and DXC/FXC declaration order at every nesting depth across VS/PS returns and GS `Stream.Append` calls.

3. **Mesh (`ms_6_x`) and Amplification (`as_6_x`) struct-parameter sysvals and nested outputs (`crates/al-shader/src/hlsl/dx12u_spirv.rs`)**
   - Added `eval_entry_sysval_value` and updated `bind_entry_sysval_params` so `ms_6_x` and `as_6_x` entry points accept flat or nested struct parameters carrying `SV_DispatchThreadID`, `SV_GroupID`, `SV_GroupThreadID`, and `SV_GroupIndex` (constructing composite SPIR-V values via `OP_COMPOSITE_CONSTRUCT`, or `OP_CONSTANT_NULL` for empty structs), and emit structured `X3502` errors for missing/unsupported semantics or unsupported field types while leaving DXR payload/attribute parameters untouched.
   - Added `FlatMeshField` and `flatten_mesh_struct_fields`, replaced `MeshFieldOut.name` with `path: Vec<String>` (removing the now-unused `src_ty`), and extended `LValue::MeshOutElem` with `path: Vec<String>` so mesh vertex and primitive outputs flatten nested structs in exact declaration/Location order and support leaf writes (`verts[i].attr.uv = ...`), sub-struct writes (`verts[i].attr = a`), and full-struct writes (`verts[i] = v`).

4. **Tests & 2,640 deterministic fuzz cases (`crates/al-shader/tests/entry404_compute_struct_sysval_nested_io_fuzz.rs`)**
   - `spirv_cross_instancing_compute_and_computeboids_native`: exact unmodified `sokol-shdc`/SPIRV-Cross compute shader patterns for `instancing-compute-sapp` and `computeboids-sapp`.
   - `compute_multi_struct_scalar_nested_and_dedup`: empty struct, 3-level nested structs, mixed struct + scalar params, duplicate builtins deduplicated to 1 each.
   - `compute_invalid_struct_params_return_x3502`: missing field semantic, non-SV semantic, wrong-stage `SV_Position`, nested missing semantic (path check), array/matrix fields, and unannotated scalar param.
   - `nested_structs_vs_ps_gs_io_and_location_order`: verifies exact DXBC `ISGN`/`OSGN` registers and masks plus SPIR-V `Location` keys for 3-level VS/PS/GS nested structs, `SV_ClipDistance` arrays, `EvaluateAttributeAtCentroid`, nested `SV_Depth`, GS layered RT/viewport outputs, and inherited nested structs with brace-init returns.
   - `mesh_and_amplification_struct_sysvals_and_nested_outputs`: `ms_6_5`/`as_6_5` nested struct sysvals, whole/sub/leaf mesh vertex and primitive writes, `Location`/`Flat`/`PerPrimitiveEXT` checks, and `X3502` negative diagnostics.
   - `entry404_fuzz_2640_deterministic_cases`: 2,640 cases (600 compute struct-sysval, 300 compute `X3502` negative diagnostics, 600 VS nested I/O, 480 PS nested I/O, 240 GS nested I/O, 420 MS/AS struct-sysval and nested output), all wrapped in `catch_unwind` (0 panics) and validated pre-opt, post-opt, and double-opt with `validate_spirv`.

## Verification

Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`.

- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --no-fail-fast`: PASS (`445` passed: `287` unit + `158` integration across `24` test binaries, `0` failed, `0` ignored; `entry404_compute_struct_sysval_nested_io_fuzz`: `6 passed`, `0 failed`, `5.13s`)

## Follow-Up (Outside Scope of `al-shader` Worktree)

- `flatten_compute_input_struct_params` in `crates/al-hle/src/d3dcompiler.rs` can now be retired in a dedicated `al-hle` follow-up commit and re-verified against `instancing-compute-sapp` and `computeboids-sapp`.
