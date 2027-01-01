# Entry #969: Generic RDNA2 `MUBUF 0x0D`/`0x0F`, `UniformLoadVec4` Storage-Buffer Support, `StorageImage2d` Binding Inference, and Shader Error Logging

**Date:** 2027-01-01
**Branch:** `feat/entry969-rdna2-mubuf-uniform-image-bindings`
**Milestone:** Generic AMD RDNA2 (GFX10.3) Graphics and Compute Shader Lowering and Binding Inference

## Summary

1. **`MUBUF` Multi-Component Buffer Loads and Stores (`crates/al-shader/src/rdna2.rs`, `ir.rs`):**
   - Added `MemOp::BufferLoadDwordx2` (`0x0D`), `MemOp::BufferLoadDwordx3` (`0x0F`), `MemOp::BufferStoreDwordx2` (`0x1D`), and `MemOp::BufferStoreDwordx3` (`0x1F`) to the AMD RDNA2 `MUBUF` decoder and `Rdna2Encoder`.
   - Lowered 1-, 2-, 3-, and 4-component `MUBUF` and `GLOBAL` buffer loads/stores in `ir.rs` across consecutive VGPRs (`data_reg + lane`) with dword-offset indexing (`offset / 4 + lane`), and updated `collect_written_regs` so all destination VGPR lanes participate in SSA phi merges.

2. **`BindingKind::StorageImage2d` and Dynamic `UniformBuffer` Sizing (`crates/al-shader/src/ir.rs`, `spirv.rs`, `cache.rs`, `crates/al-hle/src/d3d12_com.rs`):**
   - Added `BindingKind::StorageImage2d`, `IrOp::LoadStorageImage2d`, and `IrOp::StoreStorageImage2d` lowering `MIMG` `image_load` (`0x00`) and `image_store` (`0x08`) to SPIR-V 1.5 `OpImageRead` and `OpImageWrite` with `StorageImageReadWithoutFormat` / `StorageImageWriteWithoutFormat` capabilities.
   - Updated `infer_missing_rdna2_bindings` in `d3d12_com.rs` to infer `BindingKind::StorageImage2d` for `Rdna2InsnKind::ImageLoadStore` (avoiding duplicate binding numbers and preserving `SampledImage2d` on load-only sampled slots) and to dynamically size `BindingKind::UniformBuffer { vec4_count }` from the maximum `SMEM` byte offset and width (clamped to `16..=4096` vec4s) instead of hardcoding 16 vec4s.

3. **`IrOp::UniformLoadVec4` Storage-Buffer Support and Safe Bounds Growth (`crates/al-shader/src/spirv.rs`):**
   - Extended `IrOp::UniformLoadVec4` (and `UniformLoadScalar`) to read cleanly from `StorageBufferF32` and `StorageBufferU32` bindings in addition to `UniformBuffer` bindings, preventing binding-kind mismatch errors when root signatures or mixed ISA accesses bind a slot as a storage buffer.
   - Automatically sized emitted `UniformBuffer` array lengths in `spirv.rs` to at least `max(vec4_index + 1)` across all scalar and vec4 uniform loads so SPIR-V validation and Vulkan pipeline compilation stay strictly in bounds.

4. **Opt-In Shader Lowering Error Diagnostics (`crates/al-hle/src/d3d12_com.rs`):**
   - Added `log_pso_shader_error` so PSO shader / `ALR2` lowering failures print a concise single-line generic diagnostic to `stderr` when `AL_LOG_SHADER_ERRORS=1` is set in the environment (default off so normal runs and tests stay quiet).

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
