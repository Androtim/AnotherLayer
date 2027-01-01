# Entry #970: RDNA2 SGPR Binding Disambiguation for `SMEM`/`MUBUF` vs `MIMG`

**Date:** 2027-01-01
**Branch:** `fix/entry970-rdna2-binding-collision`
**Milestone:** Generic AMD RDNA2 (GFX10.3) Shader Lowering and Binding Inference

## Summary

1. **Resource-Kind-Aware SGPR Binding Disambiguation (`crates/al-shader/src/ir.rs`):**
   - Large RDNA2 compute and graphics shaders routinely reuse the same SGPR descriptor quad (for example `s[4:7]`, `s[16:19]`, or `s[88:91]`) across different lifetimes: holding a buffer descriptor for `SMEM` / `MUBUF` / `MTBUF` in one phase and an image or sampler descriptor for `MIMG` in another.
   - Added `SrsrcAccessClass` and `resolve_srsrc_binding` in `ir.rs` so every `SMEM`, `MUBUF`, `MTBUF`, `MIMG`, and `BVH64` instruction verifies that the primary binding at `srsrc / 4` has a compatible `BindingKind`. When a slot's primary binding has an incompatible kind (or lies past the initial binding table), the lifter disambiguates by `(slot, access_class)` onto a fresh non-colliding binding appended to `module.bindings` (and grows `UniformBuffer` vec4 counts or clears `readonly` on written `StorageBuffer` bindings as needed).
   - Preserved the exact `srsrc / 4` fallback when `lift_rdna2_to_ir` is called with an empty binding list for IR-only unit tests.

2. **Consistent Storage-Buffer Kind Validation (`crates/al-shader/src/spirv.rs`):**
   - Added explicit `BindingKind` checks to `IrOp::LoadStorageF32`, `IrOp::LoadStorageU32`, `IrOp::StoreStorageF32`, `IrOp::StoreStorageU32`, and `IrOp::AtomicAddStorageU32` matching the existing checks on `UniformLoad*`, `SampleTexture*`, `LoadStorageImage2d`, `StoreStorageImage2d`, and `RayQueryInitialize`, so any binding-kind mismatch returns a clean `shader::spirv` error instead of emitting malformed SPIR-V.

3. **Collision-Safe RDNA2 Binding Inference (`crates/al-hle/src/d3d12_com.rs`):**
   - Updated `infer_missing_rdna2_bindings` to handle `Rdna2InsnKind::Mtbuf` and `MemOp::BufferAtomicAdd` (`StorageBufferU32`), and to track buffer-accessed SGPR quads so `MIMG` / `BVH64` inference does not clobber a slot that is also used as a buffer descriptor.
   - Secondary resource classes sharing a reused SGPR quad are disambiguated cleanly by `al-shader::ir` onto unique SPIR-V binding indices.

4. **Regression Tests (`crates/al-shader/src/lib.rs`, `crates/al-hle/src/d3d12_com_alr2_tests.rs`):**
   - Added `rdna2_disambiguates_reused_sgpr_quad_between_storage_image_and_buffer` in `al-shader` verifying validated SPIR-V 1.5 output and unique binding indices when `s[4:7]` is reused across `SMEM`, `MUBUF`, and `MIMG` `image_load`/`image_store`.
   - Added `alr2_roundtrip_large_sgpr_smem_mimg_null_root_sig_and_reused_sgpr_quad` in `al-hle` covering high-SGPR (`s[88:91]` / `s[92:95]`) `SMEM` + `MIMG` with a null root signature and reused SGPR quads (`s[4:7]` and `s[16:19]`) with both null and explicit root signatures.

## Verification

- **Windows GNU (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --lib -j 3`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib alr2 -j 3`: PASS.
- **WSL Linux (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-hle --lib alr2 -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
