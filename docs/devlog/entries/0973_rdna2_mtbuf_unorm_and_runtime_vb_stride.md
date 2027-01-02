# Entry #973: RDNA2 `MTBUF` Packed-UNORM Decode, Runtime `vb0` Byte-Stride & Descriptor-Table Fallback

**Date:** 2027-01-02
**Branch:** `fix/entry973-mtbuf-unorm-runtime-vb-stride`
**Milestone:** Generic RDNA2 Graphics & Compute Pipeline Execution

## Summary

1. **RDNA2 `MTBUF` Packed Format Byte-Size & UNORM/SNORM Unpacking (`crates/al-shader/src/ir.rs`, `crates/al-shader/src/cache.rs`):**
   - Added a complete AMD GFX10.3 7-bit unified `MTBUF` format table (`mtbuf_format_info` and `mtbuf_format_byte_size`, covering `0x01..=0x4D`: `8_*`, `16_*`, `8_8_*`, `32_*`, `16_16_*`, `10_11_11_*`, `11_11_10_*`, `10_10_10_2_*`, `2_10_10_10_*`, `8_8_8_8_*`, `32_32_*`, `16_16_16_16_*`, `32_32_32_*`, `32_32_32_32_*`).
   - Replaced `infer_vs_vertex_fetch_stride_dwords` with `infer_vs_vertex_fetch_stride_bytes`, computing each `MTBUF` load's actual memory footprint (`fmt=0x38` `8_8_8_8_UNORM` = 4 bytes, `fmt=0x0E` `8_8_UNORM` = 2 bytes, `fmt=0x01` `8_UNORM` = 1 byte) instead of assuming `4 * 4 = 16` bytes per `XYZW` fetch.
   - Updated `lift_mtbuf` to unpack packed integer, `UNORM`, `SNORM`, `USCALED`, `SSCALED`, `F16`, `10_10_10_2`, `2_10_10_10`, and `11_11_10`/`10_11_11` float formats into normalized `[0.0..1.0]` / `[-1.0..1.0]` floats instead of bitcasting packed bytes (such as `0xffffffff`) as `f32` (`NaN`).
   - Added clean byte-offset and sub-dword shift handling (`+0x6` `8_8_UNORM`, `+0x7` `8_UNORM`, and arbitrary unaligned byte strides) using aligned dword loads and bit shifts.
   - Bumped `DEFAULT_COMPILER_VERSION` in `crates/al-shader/src/cache.rs` to invalidate older cached `.alsc` artifacts.

2. **Runtime `active_vb_views[0].stride` Specialization for `"ALR2"` Vertex-Fetch Shaders (`crates/al-shader/src/ir.rs`, `crates/al-shader/src/spirv.rs`, `crates/al-shader/src/cache.rs`, `crates/al-hle/src/d3d12_com.rs`):**
   - Added `lift_rdna2_to_ir_with_vs_stride`, `compile_rdna2_to_spirv_with_vs_stride`, and `LocalShaderCache::load_or_compile_with_vs_stride` accepting an optional draw-time `vs_vertex_stride_bytes` override while keeping ISA-inferred stride as the default fallback.
   - Retained lightweight `Alr2VsSource` metadata on `"ALR2"` graphics PSOs and added a bounded, leak-free `resolve_alr2_vb_stride_pso` cache (`(base_pso_id, vb0_stride_bytes) -> specialized_pso_id`, keyed in `ALSC v2` by stride) invoked at `DrawInstanced`, `DrawIndexedInstanced`, and indirect draw execution whenever `active_vb_views[0].stride` differs from the ISA-inferred stride (for example, when a VS only fetches `pos` + `color` from a 24-byte-stride vertex buffer with an unused trailing 8-byte UV).

3. **`SMEM` Descriptor-Table Indirection Fallback Beyond Declared Root-Range Length (`crates/al-shader/src/ir.rs`, `crates/al-hle/src/d3d12_com.rs`):**
   - When an `"ALR2"` shader loads a descriptor via `S_LOAD_DWORDX4`/`X8` at `desc_idx` past the declared root-signature descriptor-table range (for example, `desc_idx = 1` at `+0x20` past a declared `n = 1` CBV range), `resolve_srsrc_binding` now emits a dedicated `alr2_dt_s{table_sbase}_i{desc_idx}_b{binding}` slot preserving `(table_sbase, desc_idx)`.
   - `build_bound_slots_for_bindings` falls back safely to `tables[table_param] + desc_idx * DESCRIPTOR_INCREMENT_SIZE` (strictly bounds-checked against the owning descriptor heap via `descriptor_table_slot_in_bounds` with checked arithmetic) and resolves the live SRV/UAV/CBV/Sampler without panics or out-of-bounds reads.

4. **Unit & Integration Tests (`crates/al-shader/src/lib.rs`, `crates/al-hle/src/d3d12_com_alr2_tests.rs`):**
   - Added `rdna2_mtbuf_packed_unorm_byte_size_and_subdword_unpacking` verifying GFX10.3 format byte sizes, `+0x6`/`+0x7` sub-dword shifts, and `0xffffffff` -> `[1.0, 1.0, 1.0, 1.0]` unpacking with zero `NaN`.
   - Added `rdna2_vs_runtime_vb0_stride_override_fetches_exact_24b_fullscreen_triangle` verifying a 24-byte-stride fullscreen triangle VB fetched by a VS reading only `pos` + `color` reads exact `v0..v2` positions and white colors.
   - Added `alr2_runtime_vb0_stride_specialization_and_dt_fallback_past_declared_range` verifying draw-time `vb0` stride PSO specialization + caching, `desc_idx = 1` TextureSrv/Sampler fallback past an `n = 1` CBV root range, and out-of-bounds `desc_idx` safety.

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
