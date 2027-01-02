# Entry #977: Propagate RDNA2 Vertex-Index SSA Membership Across `V_ADD_NC_U32` / `V_MOV_B32`

**Date:** 2027-01-02
**Branch:** `fix/entry977-vs-vertex-index-val-propagation`
**Milestone:** RDNA2 Shader Lifting & Vertex-Fetch Binding Resolution

## Root Cause

RDNA2 vertex shaders commonly add a scalar base-vertex offset (such as an SGPR `s2`) to the incoming `VertexIndex` in `v0` using `V_ADD_NC_U32 v0, s2, v0` before issuing `MUBUF` and `MTBUF` vertex attribute loads.

In `crates/al-shader/src/ir.rs`, the lifter previously tracked only a single `vs_vertex_index_val: Option<ValueId>` seeded with `IrOp::VertexIndex`. When `V_ADD_NC_U32` wrote a new `ValueId` back into `state.vgpr_val[0]`, every exact `vs_vertex_index_val == Some(...)` check (`is_vs_vertex_fetch_mem`, `MUBUF` stride multiplication, and `lift_mtbuf`) evaluated to `false`. As a result, `"alr2_vs_vb0"` was never emitted, `active_vb_views[0]` was never bound, vertex indices were not scaled by the vertex stride, and vertex fetches fell through to `binding 0`.

Additionally, in `lift_mtbuf`, `is_undeclared_vs_fetch` was checked before `is_vs_vertex_fetch && has_alr2_bindings(module)`, which could route a vertex fetch with a user-data SGPR descriptor away from `"alr2_vs_vb0"`.

## Fix

1. **Propagate vertex-index SSA membership (`crates/al-shader/src/ir.rs`):**
   - Replaced `vs_vertex_index_val: Option<ValueId>` with `vs_vertex_index_vals: HashSet<ValueId>`, seeded with the `IrOp::VertexIndex` `ValueId` initialized in `v0`.
   - Propagated membership on `VectorAlu` instructions when `V_MOV_B32`, `V_ADD_NC_U32`, or `V_ADD_CO_CI_U32` derives a VGPR from an existing member of `vs_vertex_index_vals` (supporting both operand orders for `V_ADD_NC_U32` / `V_ADD_CO_CI_U32` when the other operand is an SGPR or constant/immediate).
   - Updated `infer_vs_vertex_fetch_stride_bytes` to track `v0`-derived VGPRs across `V_MOV_B32` / `V_ADD_NC_U32` / `V_ADD_CO_CI_U32` so stride inference works identically when `v0` is offset or copied.
   - Replaced all `vs_vertex_index_val == Some(...)` checks (`MUBUF` binding, `MUBUF` stride multiply, and `lift_mtbuf` binding/stride multiply) with `vs_vertex_index_vals.contains(...)`.
   - Checked `is_vs_vertex_fetch && has_alr2_bindings(module)` before `is_undeclared_vs_fetch` in `lift_mtbuf` so ALR2 vertex fetches always bind `"alr2_vs_vb0"`.
   - Confirmed uninitialized base-vertex SGPRs (such as `s2`) resolve cleanly to `ConstU32(0)` in `resolve_operand_u32`.

2. **Shader cache invalidation (`crates/al-shader/src/cache.rs`):**
   - Bumped `DEFAULT_COMPILER_VERSION` to `-m14.242-rdna2-vs-vidx-prop` so cached `.alsc` artifacts recompile with `"alr2_vs_vb0"` bound.

3. **Regression coverage (`crates/al-shader/src/lib.rs`, `crates/al-hle/src/d3d12_com_alr2_tests.rs`):**
   - Added `rdna2_vs_vertex_index_propagates_across_v_add_nc_u32_both_orders` covering both `V_ADD_NC_U32 v0, s2, v0` and `V_ADD_NC_U32 v0, v0, s2` before `MUBUF` + `MTBUF` vertex fetches and `S_BUFFER_LOAD_DWORDX16`, verifying `"alr2_vs_vb0"` emission, `SpvBuiltInVertexIndex`, stride scaling, zero-defaulting of uninitialized `s2`, and `binding 0` separation.
   - Added `alr2_vs_base_vertex_add_propagates_vb0_binding_and_cbv_binding_0` verifying `d3d12_com` binds `active_vb_views[0]` to `"alr2_vs_vb0"` and `CBV` to `binding 0`.

## Verification

- **Windows GNU (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --lib -j 3`: PASS (317 passed, 0 failed).
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib alr2 -j 3`: PASS (12 passed, 0 failed).
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib d3d12_com -j 3`: PASS (65 passed, 0 failed).
- **WSL Linux (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-hle --lib alr2 -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
