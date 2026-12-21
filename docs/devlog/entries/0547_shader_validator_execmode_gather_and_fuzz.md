# Entry 0547: `al-shader` ExecutionMode Stage Rules, Image Gather/Fetch/Read/Write Validator Hygiene, Gather/Sample Audit, and Fuzz Suite

Date: 2026-12-21
Branch: `entry547-shader-validator-execmode-gather-and-fuzz` (base `a00922e`)

## Summary

Entry #547 strengthens `validate_spirv` in `crates/al-shader/src/spirv.rs` with two Khronos `spirv-val` hygiene rule groups (Rule A for `OpExecutionMode` / `OpExecutionModeId` target and stage consistency; Rule B for `OpImageGather`, `OpImageDrefGather`, `OpImageFetch`, `OpImageRead`, and `OpImageWrite` operand and result hygiene), audits `Gather*`, `GatherCmp*`, `SampleGrad`, and `SampleBias` across SM5/SM6 (`crates/al-shader/src/hlsl/intrinsics.rs`) and DX12U (`crates/al-shader/src/hlsl/dx12u_spirv.rs`), fixes `GatherCmp*` on integer textures and `Gather*` coordinate coercion, and adds a dedicated test and 2,640-case deterministic multi-stage fuzz suite.

## 1. Validator Rule A: `OpExecutionMode` / `OpExecutionModeId` Target and Stage Consistency

- Added `EXEC_MODEL_KERNEL` (6), `EXEC_MODEL_TASK_NV` (5267), `EXEC_MODEL_MESH_NV` (5268), `EXEC_MODE_INVOCATIONS` (0), `EXEC_MODE_ORIGIN_LOWER_LEFT` (8), and `EXEC_MODE_DEPTH_UNCHANGED` (16) constants.
- Required at least 2 operands for both `OpExecutionMode` (16) and `OpExecutionModeId` (331), and validated `Invocations` (0) carries a positive invocation count operand (`ops.len() >= 3 && ops[2] > 0`).
- Recorded every `OpExecutionMode` / `OpExecutionModeId` instruction in `pending_exec_mode_checks` and validated in a deferred pass against `entry_point_models` (built from all declared `OpEntryPoint` instructions):
  - Target ID must be a declared `OpEntryPoint` function ID (rejecting helper functions and non-function IDs).
  - `LocalSize` (17) / `LocalSizeId` (38): only on `GLCompute` (5), `Kernel` (6), `TaskEXT` (5364), `MeshEXT` (5365), `TaskNV` (5267), and `MeshNV` (5268).
  - `OriginUpperLeft` (7), `OriginLowerLeft` (8), `EarlyFragmentTests` (9), `DepthReplacing` (12), `DepthGreater` (14), `DepthLess` (15), and `DepthUnchanged` (16): only on `Fragment` (4).
  - `Invocations` (0): only on `Geometry` (3).
  - `OutputVertices` (26): only on `Geometry` (3), `TessellationControl` (1), `MeshEXT` (5365), and `MeshNV` (5268).
- Replaced the previous global `has_early_fragment_tests` check against the last seen `execution_model` with the per-entry-point check above so multi-entry-point modules (for example, Vertex + Fragment with `EarlyFragmentTests` on Fragment) validate accurately.

Zero emitter, optimizer, or existing test fixture issues were triggered across the entire `al-shader` suite or `al-rhi::cmd_translate::tests::pm4_bda_and_preclamp_spirv_modules_validate_cleanly`.

## 2. Validator Rule B: Image Gather, Fetch, Read, and Write Hygiene

- Extended `ImageCoordCheck` with `res_ty: Option<u32>` and `comp_id: Option<u32>`, and enqueued `OP_IMAGE_GATHER` (96) and `OP_IMAGE_DREF_GATHER` (97) with arity `>= 5`.
- **`OpImageGather` (96):** requires `OpTypeSampledImage` operand, `Dim` in `{2D, Cube, Rect}`, floating-point vector `Coordinate` matching image dimensionality (scalar forbidden), scalar `OpTypeInt` `Component`, and a 4-component vector result matching the underlying image's `SampledType`.
- **`OpImageDrefGather` (97):** requires `OpTypeSampledImage` operand, `Dim` in `{2D, Cube, Rect}`, floating-point vector `Coordinate` matching image dimensionality, scalar `OpTypeFloat` `Dref`, and a 4-component vector result matching the underlying image's `SampledType`.
- **`OpImageFetch` (95):** explicitly rejects `OpTypeSampledImage` (must be `OpTypeImage`), rejects storage images (`Sampled == 2`), and enforces integer coordinates matching image dimensionality.
- **`OpImageRead` (98) / `OpImageWrite` (99):** explicitly reject `OpTypeSampledImage` (must be `OpTypeImage`) and enforce integer coordinates matching image dimensionality.

## 3. Gather / SampleGrad / SampleBias Audit (`hlsl/intrinsics.rs`, `hlsl/dx12u_spirv.rs`)

Audited `Gather`, `GatherRed`, `GatherGreen`, `GatherBlue`, `GatherAlpha`, `GatherCmp`, `GatherCmpRed`, `SampleGrad`, and `SampleBias` across SM5/SM6 (`intrinsics.rs` -> `sm5_spirv.rs`) and DX12U (`dx12u_spirv.rs`).

Two real bugs were fixed:
1. **`GatherCmp*` on integer textures (`intrinsics.rs` and `dx12u_spirv.rs`):** Both backends previously allowed `GatherCmp*` on integer textures (such as `Texture2D<uint4>` or `Texture2D<int4>`) and emitted `OpImageDrefGather` with a `vec4<f32>` result type on an integer `OpTypeImage`, violating SPIR-V's matching `SampledType` rule. Both paths now reject non-float texture element types with `X3020`.
2. **`Gather*` coordinate coercion (`dx12u_spirv.rs`):** `Gather*` previously called `self.coerce_val` instead of `self.coerce_image_coord` (unlike `Sample*`). Updated to `self.coerce_image_coord` so non-numeric/struct coordinates are rejected cleanly with `X3017`.

## 4. Tests and Fuzz Suite (`crates/al-shader/tests/entry547_validator_execmode_gather_and_fuzz.rs`)

- **Rule A positive and negative tests:** validates `GLCompute` with `LocalSizeId`, all fragment-only modes on `Fragment`, `Geometry` with `Invocations=4`, `TessellationControl`, `MeshEXT`, `TaskEXT`, and a multi-entry-point VS+FS module with `EarlyFragmentTests` on FS. Rejects `OpExecutionMode` / `OpExecutionModeId` on helper or non-function IDs, `< 2` operands, `LocalSize` / `LocalSizeId` on `Fragment`, zero `LocalSize` dims, fragment-only modes on `GLCompute`, `Invocations` on `Fragment` or with `0` on `Geometry`, and `OutputVertices` on `Vertex` or with `0` on `Geometry`.
- **Rule B positive and negative tests:** validates `OpImageGather`, `OpImageDrefGather`, `OpImageFetch` (`Sampled=1`), `OpImageRead` (`Sampled=2`), and `OpImageWrite` (`Sampled=2`). Rejects `OpImageGather` on `OpTypeImage`, float `Component`, `vec2` result, and `1D` scalar coord; rejects `OpImageDrefGather` with int `Dref` and `vec2` result; rejects `OpImageFetch` on `OpTypeSampledImage` and storage image (`Sampled=2`); rejects `OpImageRead` and `OpImageWrite` on `OpTypeSampledImage`.
- **Cross-stage `Gather*` + `GatherCmp*` + `SampleGrad` + `SampleBias` test:** exercises `Texture2D` (float/uint/int), `Texture2DArray`, `TextureCube`, `TextureCubeArray`, and `Texture3D` (including offsets, 4-offset gather overload, and `min_lod` clamps) across `cs_5_0`, `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`, asserting pre-opt valid, post-opt valid, and double-opt byte-for-byte idempotent. Also verifies `GatherCmp*` on `Texture2D<uint4>` / `Texture2D<int4>` fails cleanly with `X3020` on `cs_6_6` and `ms_6_5`.
- **2,640-case deterministic fuzz suite:** 528 cases each across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` exercising `Gather*`, `GatherCmp*`, `SampleGrad`, and `SampleBias` across float/uint/int textures, offsets, clamps, and branches, asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent, and zero panics.

## Verification Summary

- **Windows GNU (`rustc 1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`):**
  - Full `cargo test -p al-shader` + `cargo test -p al-rhi --lib pm4_bda_and_preclamp_spirv_modules_validate_cleanly`: 69 test binaries (68 `al-shader` including doc-tests + 1 `al-rhi`), 660 passed, 0 failed (before the syntax-only `clippy::collapsible_match` guard collapse in `spirv.rs`).
  - `cargo test -p al-shader --test entry547_validator_execmode_gather_and_fuzz`: 4 passed, 0 failed (`10.49s`, including all 2,640 fuzz cases, re-run after formatting and clippy fixes).
  - `cargo fmt -p al-shader -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 code warnings, `2.46s`).
- **WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-shader`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS (0 warnings, `5.95s`).

## Scope and Files Changed

- `crates/al-shader/src/spirv.rs` (modified)
- `crates/al-shader/src/hlsl/dx12u_spirv.rs` (modified)
- `crates/al-shader/src/hlsl/intrinsics.rs` (modified)
- `crates/al-shader/tests/entry547_validator_execmode_gather_and_fuzz.rs` (added)
- `docs/devlog/entries/0547_shader_validator_execmode_gather_and_fuzz.md` (added)

`crates/al-rhi/`, `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.
