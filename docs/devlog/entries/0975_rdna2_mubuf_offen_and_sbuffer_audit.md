# Entry #975: RDNA2 `MUBUF` `idxen`/`offen` Byte-Offset Addressing, Compressed `EXP` Unpack & `S_BUFFER_LOAD`/`VINTRP` Audit

**Date:** 2027-01-02
**Branch:** `fix/entry975-mubuf-offen-idxen-and-vintrp-audit`
**Milestone:** Generic RDNA2 Graphics & Compute Pipeline Execution

## Summary

1. **`MUBUF` `idxen`, `offen`, and `soffset` Decoding & Byte-Offset Addressing (`crates/al-shader/src/rdna2.rs`, `crates/al-shader/src/ir.rs`, `crates/al-shader/src/cache.rs`):**
   - `Rdna2Decoder::decode_mubuf` previously dropped Word 0 bits `[13] = IDXEN`, `[12] = OFFEN`, and Word 1 bits `[31:24] = SOFFSET`, so `MUBUF` loads/stores with `idxen=0, offen=1` (e.g. byte offsets `0, 16, 32, 48` for 4x4 matrix rows stored in a constant/storage buffer) were treated by `ir.rs` as raw dword indices (`0, 16, 32, 48` -> byte offsets `0, 64, 128, 192`).
   - Added `offen: bool`, `idxen: bool`, and `soffset: u8` to `Rdna2InsnKind::Memory`, decoded them in `decode_mubuf` (and `decode_smem` / `decode_flat_global`), and added `Rdna2Encoder::mubuf` for explicit flag round-trips while keeping existing `buffer_load_dword*` / `buffer_store_dword*` helpers backward-compatible (`offen=false, idxen=false, soffset=0x80`).
   - Updated `crates/al-shader/src/ir.rs` so non-vertex-fetch `MUBUF` loads/stores with `offen && !idxen` (and `MTBUF` with `offen && !idxen`) convert `vaddr` byte offsets to dword indices (`>> 2`), add inline/SGPR `soffset` + immediate `offset` byte offsets cleanly, handle unaligned constant byte offsets via `emit_load_unaligned_u32_at_byte_addr`, and never misclassify `offen && !idxen` loads as `v0` vertex-buffer fetches or stride-inference inputs.
   - Bumped `DEFAULT_COMPILER_VERSION` in `crates/al-shader/src/cache.rs` (`-m14.241-rdna2-mubuf-offen-exp-compr`) so cached `.alsc` shaders recompile automatically.

2. **Compressed MRT `EXP` (`compr=true`) Unpacking & `S_BUFFER_LOAD` / `VINTRP` Audit (`crates/al-shader/src/ir.rs`):**
   - Audited `S_BUFFER_LOAD_DWORDX16` on `StorageBufferF32` (backed by a 64B CBV), `VINTRP` (`attr=0..31`) vs VS `EXP` (`target=32..63` -> `Location 0..31`), `EXP pos0` (`target=12` -> `gl_Position`), and `resolve_descriptor_entry_for_kind` in `crates/al-hle/src/d3d12_com.rs`.
   - Fixed compressed MRT exports (`EXP mrt0..mrt7` with `compr=true`): `ir.rs` previously ignored `compr` and read `vsrcs[0..3]` as four `f32` channels, turning `v_cvt_pkrtz_f16_f32`-packed `(R, G)` and `(B, A)` pairs into subnormals and zeroing `B, A`. Compressed MRT exports now unpack `vsrcs[0]` and `vsrcs[1]` via `UnpackHalf2x16` into `Vec4F32(R, G, B, A)`.
   - Fixed `S_LOAD_DWORDX4/X8/X16` and `S_BUFFER_LOAD_DWORDX4/X8/X16` with dword-aligned non-16-byte offsets (`off_bytes % 16 != 0`) to fall back to `UniformLoadScalar` per dword instead of truncating `off_bytes / 16`, and tightened `min_ubo_vec4s` sizing.

3. **Unit & Integration Tests (`crates/al-shader/src/rdna2.rs`, `crates/al-shader/src/ir.rs`, `crates/al-hle/src/d3d12_com_alr2_tests.rs`):**
   - Added `mubuf_offen_idxen_soffset_round_trip` in `rdna2.rs`.
   - Added `mubuf_offen_byte_offset_shifts_to_dword_indices` and `s_buffer_load_dwordx16_vs_exp_param_to_ps_vintrp_and_compr_mrt0` in `ir.rs`.
   - Added `alr2_mubuf_offen_matrix_vs_and_sbuffer_x16_vintrp_compr_ps_compile_and_validate` in `d3d12_com_alr2_tests.rs`.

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
