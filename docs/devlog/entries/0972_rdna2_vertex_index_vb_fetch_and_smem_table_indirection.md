# Entry #972: RDNA2 `VertexIndex` (`v0`), VS Vertex-Fetch VB0 Binding, `SMEM` Descriptor-Table Indirection & Compute PSO Test Fix

**Date:** 2027-01-02
**Branch:** `fix/entry972-rdna2-vertex-index-vb-bindings`
**Milestone:** Generic RDNA2 Graphics & Compute Pipeline Execution

## Summary

1. **RDNA2 Vertex Shader `BuiltIn::VertexIndex` (`v0`) & Vertex-Fetch Stride Scaling (`crates/al-shader/src/ir.rs`, `crates/al-shader/src/spirv.rs`, `crates/al-shader/src/cache.rs`):**
   - Added `IrOp::VertexIndex` and `IrOp::InstanceIndex` and wired them in `emit_spirv` to `OpVariable %ptr_in_u32 Input` decorated with `BuiltIn VertexIndex (42)` and `BuiltIn InstanceIndex (43)`.
   - In `lift_rdna2_to_ir`, vertex shaders containing `MUBUF` or `MTBUF` buffer loads are recognized as vertex-fetch shaders and lifted with empty `stage_inputs` (preserving legacy `Location 0`/`Location 1` defaults for simple pass-through vertex shaders).
   - In `lift_rdna2_to_ir_with_inputs`, when `stage == ShaderStage::Vertex` and `stage_inputs` is empty, `v0` is initialized to `IrOp::VertexIndex` (`u32`) rather than collapsing to `ConstU32(0)`, and `v3`/`v1` is initialized to `IrOp::InstanceIndex` only when read before being written.
   - For vertex-fetch `MUBUF`/`MTBUF` loads indexed directly by `VertexIndex`, inferred the per-vertex dword stride from the maximum `(offset + element_bytes)` across `v0`-indexed fetches and scaled `VertexIndex * stride_dwords + offset_dwords + lane` so each vertex reads its own record bytes.
   - Bumped `DEFAULT_COMPILER_VERSION` in `cache.rs` so stale on-disk `.alsc` entries compiled prior to `VertexIndex` support automatically recompile.

2. **RDNA2 VS Vertex-Fetch `StorageBuffer` Binding from `active_vb_views[0]` (`crates/al-hle/src/d3d12_com.rs`):**
   - Tracked `is_alr2` on `DecodedShaderInfo` and `vs_is_alr2` on `PipelineStateEntry`, and passed `active_vb_views` into `build_bound_slots_for_pso` for graphics draw calls.
   - When an `"ALR2"` vertex shader fetches vertex data from a VS-stage readonly `StorageBuffer` slot (`kind == 2`) that is not backed by a buffer SRV in the root signature, `build_bound_slots_for_bindings` binds `active_vb_views[0]` (`resource_id`, `offset`, `size`) as a readonly `StorageBuffer`.

3. **`SMEM` Descriptor-Table Indirection & Full Emitted Binding Synchronization (`crates/al-shader/src/ir.rs`, `crates/al-hle/src/d3d12_com.rs`):**
   - Tracked `S_LOAD_DWORDX4` and `S_LOAD_DWORDX8` descriptor-table loads in `LifterRegState::sgpr_desc_table` (`dst_sgpr -> (table_sbase, byte_offset / 32)`), preserving entries across `s_mov_b32` and CFG merges.
   - Updated `resolve_srsrc_binding` to resolve indirected SGPR quads directly against matching root-signature entries in `module.bindings`, refining unrefined SRV/UAV placeholders to `SampledImage2d`, `StorageImage2d`, or `AccelerationStructure` while guarding against type collisions on reused SGPR quads.
   - Added `sync_alr2_emitted_bindings` in `decode_alr2_shader_bytecode` so every binding emitted in the final SPIR-V module (including refined `TextureSrv`/`StorageImage` kinds and auto/disambiguated slots) is reflected in `DecodedShaderInfo.bindings` on both fresh compiles and disk-cache hits.

4. **Windows CI Fix for `D3D12_COMPUTE_PIPELINE_STATE_DESC` Stack Buffer Size (`crates/al-hle/src/d3d12_com_alr2_tests.rs`):**
   - `d3d12_dev_create_compute_pso_impl` reads 52 bytes of `D3D12_COMPUTE_PIPELINE_STATE_DESC` (including `CachedPSO` and `Flags`), whereas six test descriptors in `d3d12_com_alr2_tests.rs` allocated `[0u64; 5]` (40 bytes), causing out-of-bounds reads of uninitialized stack bytes into `cached_len` and returning `E_INVALIDARG` on Windows CI.
   - Widened all six test descriptor buffers to `[0u64; 7]` (56 bytes).

5. **Unit & E2E Tests (`crates/al-shader/src/lib.rs`, `crates/al-hle/src/d3d12_com_alr2_tests.rs`):**
   - Added `rdna2_vs_empty_inputs_emits_vertex_index_and_scales_vertex_fetch_stride` verifying `BuiltIn::VertexIndex` (42) and 24-byte (6-dword) stride scaling.
   - Added `rdna2_smem_descriptor_table_indirection_resolves_root_bindings` verifying `S_LOAD_DWORDX4`/`X8` indirection into `CBV`/`SampledImage2d`/`StorageImage2d`/`Sampler` root bindings.
   - Added `alr2_vs_vertex_fetch_binds_active_vb0_and_smem_table_syncs_decoded_bindings` verifying `active_vb_views[0]` binding in `build_bound_slots_for_pso` and `DecodedShaderInfo.bindings` synchronization for refined `TextureSrv` and `StorageImage` bindings.

## Verification

- **Windows GNU (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --lib -j 3`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib -j 3`: PASS.
- **WSL Linux (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-hle --lib alr2 -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
