# Entry #974: RDNA2 Dedicated `alr2_vs_vb0` Vertex-Fetch Binding & `ALR2` `Cbv -> StorageBuffer` Resolution

**Date:** 2027-01-02
**Branch:** `fix/entry974-vs-vb0-binding-and-cbv-storage`
**Milestone:** Generic RDNA2 Graphics & Compute Pipeline Execution

## Summary

1. **Dedicated `"alr2_vs_vb0"` Readonly `StorageBuffer` Binding for Vertex-Fetch Shaders (`crates/al-shader/src/ir.rs`, `crates/al-shader/src/cache.rs`, `crates/al-hle/src/d3d12_com.rs`):**
   - Vertex shaders that load both a constant transform matrix (e.g. `S_BUFFER_LOAD_DWORDX16` from descriptor-table slot `0`) and vertex attributes via `MUBUF`/`MTBUF` indexed by `v0` (`VertexIndex`) previously resolved both accesses to `module.bindings[0]`, causing draw-time `active_vb_views[0]` binding to overwrite the shader's transform-matrix slot.
   - Added `resolve_vs_vb0_binding` in `crates/al-shader/src/ir.rs` so whenever `is_vs_vertex_fetch` is true (in both `MUBUF` and `MTBUF` lifting paths), the lifter bypasses `resolve_srsrc_binding` and allocates/reuses a single dedicated readonly `StorageBuffer` binding named `"alr2_vs_vb0"`, appended after all root-signature and declared bindings so it never collides with `alr2_s*` or `binding 0`.
   - Tracked `alr2_vs_vb0_binding: Option<u32>` on `DecodedShaderInfo` and `PipelineStateEntry` in `crates/al-hle/src/d3d12_com.rs` (excluding it from `alr2_dt_fallbacks`) so `build_bound_slots_for_bindings` binds `active_vb_views[0]` exclusively to `"alr2_vs_vb0"` while leaving `binding 0` bound to the shader's live CBV/SRV descriptor.
   - Bumped `DEFAULT_COMPILER_VERSION` in `crates/al-shader/src/cache.rs` (`-m14.240-rdna2-vs-vb0-cbv-ssbo`) so cached `.alsc` shader artifacts recompile automatically.

2. **`ALR2` `StorageBuffer` (`kind == 2 | 4`) Resolution for Live `D3d12DescriptorEntry::Cbv` Descriptors (`crates/al-hle/src/d3d12_com.rs`):**
   - Descriptor tables in RDNA2 `"ALR2"` pipelines can place live `CBV` descriptors at offsets whose declared root-signature range is `SRV` (`kind == 2`) or `UAV` (`kind == 4`).
   - Updated `resolve_descriptor_entry_for_kind` to accept `(2 | 4, D3d12DescriptorEntry::Cbv { resource_id, offset, size_bytes })` when `any_is_alr2` is true, resolving it as `D3d12ExecResolvedBinding::StorageBuffer { resource_id, offset, size: (*size_bytes).max(256) }`, while keeping non-`"ALR2"` DXBC/DXIL descriptor validation strict.
   - Deduplicated the primary descriptor-table match loop in `build_bound_slots_for_bindings` to call `resolve_descriptor_entry_for_kind` directly so both declared-range and fallback descriptor-table lookups share identical behavior.

3. **Unit & Integration Tests (`crates/al-shader/src/lib.rs`, `crates/al-hle/src/d3d12_com_alr2_tests.rs`):**
   - Added `rdna2_vs_vertex_fetch_uses_dedicated_alr2_vs_vb0_without_colliding_with_binding_0` verifying that a VS using both `S_BUFFER_LOAD_DWORDX16` (`binding 0`) and `MUBUF`/`MTBUF` vertex fetches emits a distinct `"alr2_vs_vb0"` binding (`!= 0`) with zero collision and valid SPIR-V 1.5.
   - Added `alr2_dedicated_vs_vb0_and_cbv_storage_buffer_resolution` verifying `build_bound_slots_for_pso` binds a live `CBV` at `p0[0]` to `binding 0` (`StorageBuffer`, `size >= 256`) and `active_vb_views[0]` to `"alr2_vs_vb0"` without collision, and verifying `resolve_descriptor_entry_for_kind` allows `Cbv -> StorageBuffer` (`kind == 2 | 4`) for `"ALR2"` while preserving strict `None` for non-`"ALR2"`.

## Verification

- **Windows GNU (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --lib -j 3`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib alr2 -j 3`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib d3d12_com -j 3`: PASS.
- **WSL Linux (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-hle --lib alr2 -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
