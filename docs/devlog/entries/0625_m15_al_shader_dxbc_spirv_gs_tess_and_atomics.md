# Entry 625: M15 `al-shader` DXBC-to-SPIR-V Validation for Geometry, Tessellation, Compute Atomics, and Malformed Inputs

## Summary

Audited the DXBC-to-SPIR-V lowering paths in `crates/al-shader/src/` (outside `src/hlsl/`) and added an integration test suite at [`crates/al-shader/tests/entry625_dxbc_spirv_stages_and_atomics.rs`](../../../crates/al-shader/tests/entry625_dxbc_spirv_stages_and_atomics.rs). All geometry, hull, domain, and compute shader paths lowered cleanly to valid SPIR-V 1.5 with zero source changes required, and all 2,500 deterministic adversarial DXBC and SPIR-V fuzz cases completed with zero panics.

## What Was Audited and Verified

1. **Geometry Shader (`gs_5_0`) Modes, Emission, and Built-ins**
   - Covered all 5 input primitives (`point`, `line`, `triangle`, `lineadj`, `triangleadj`) paired with all 3 output topologies (`pointlist`, `linestrip`, `trianglestrip`), `maxvertexcount`, `gs_instance_count`, `emit`/`cut`/`emit_then_cut`, and `SV_RenderTargetArrayIndex` (`BuiltIn Layer`) plus `SV_ViewportArrayIndex` (`BuiltIn ViewportIndex`).
   - Verified `Capability Geometry`, `Capability MultiViewport`, execution modes, `OpEmitVertex`, `OpEndPrimitive`, and built-in decorations across all 15 combinations with `validate_spirv`.

2. **Tessellation Shaders (`hs_5_0` and `ds_5_0`)**
   - Hull shaders verified `OutputVertices` control point counts, patch-constant phases, `SV_TessFactor` (`BuiltIn TessLevelOuter`), `SV_InsideTessFactor` (`BuiltIn TessLevelInner`), and `Capability Tessellation`.
   - Domain shaders verified `Isolines`, `Triangles`, and `Quads` domains, `SpacingEqual`, `SpacingFractionalOdd`, and `SpacingFractionalEven` partitioning, `PointMode`, `VertexOrderCw`, and `VertexOrderCcw` output primitives, and `SV_DomainLocation` (`BuiltIn TessCoord`).

3. **Compute Shaders (`cs_5_0`) Workgroup Memory, Barriers, Atomics, and Raw/Structured Buffers**
   - Verified `dcl_tgsm_raw` and `dcl_tgsm_structured` emit `Workgroup` array variables, `sync_g` emits `OpMemoryBarrier`, and `sync_g_t` / `sync_uglobal_t` emit `OpControlBarrier`.
   - Verified `imm_atomic_iadd`, `imm_atomic_imin`, `imm_atomic_imax`, `imm_atomic_umin`, `imm_atomic_umax`, `imm_atomic_exch`, `imm_atomic_cmp_exch`, `atomic_iadd`, and `atomic_cmp_store` across raw/structured UAVs and TGSM, along with `ld_raw`, `store_raw`, `ld_structured`, and `store_structured`.
   - Audited `atomic_cmp_store` / `imm_atomic_cmp_exch` operand ordering against SPIR-V `OpAtomicCompareExchange` (`Value`, `Comparator`) and TGSM `saturating_mul` allocation sizing; both checked out cleanly.

4. **Deterministic Adversarial Fuzzing (2,500 Cases)**
   - Ran 1,600 mutated/truncated DXBC containers across `SHEX`, `SHDR`, `ISGN`, `OSGN`, and `RDEF` chunks through `parse_dxbc_container`, `lower_dxbc_to_spirv`, and `validate_spirv`.
   - Ran 900 mutated/truncated SPIR-V modules derived from valid GS/HS/DS/CS/VS/PS seeds through `validate_spirv`.
   - Confirmed 0 panics and clean `Err(...)` rejections on malformed inputs.

## Notes

- `spirv-val` is not installed in the WSL environment, so SPIR-V validation used the crate's built-in `al_shader::spirv::validate_spirv`.
- No files in `crates/al-shader/src/hlsl/`, `crates/al-hle/`, `crates/al-runtime/`, `crates/al-rhi/`, `crates/al-loader/`, `Cargo.toml`, or `Cargo.lock` were modified.
