# Entry #675: M14 `al-rhi` Dual-Adapter Verification for Logic Ops, Wireframe/Cull Winding Matrix, and Packed Vertex Formats

## Summary

Added `crates/al-rhi/tests/entry675_logic_op_wireframe_cull_and_packed_verts.rs` (advancing GitHub issue #84) and verified it on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). No non-WSI runtime bugs were uncovered in `crates/al-rhi/src/`, so no library source files were modified.

All three integration tests passed on both adapters with exact pixel checks and zero leaks on teardown:

1. **`D3D12_LOGIC_OP` bitwise blend (`XOR`, `AND`, `OR`, `INVERT`):** Clears both `R8G8B8A8_UINT` and `R8G8B8A8_UNORM` `64x64` render targets to `[0xAA, 0x55, 0xF0, 0xFF]`, draws four non-overlapping `24x24` quads outputting source `[0x66, 0xCC, 0x0F, 0x33]` under `Xor`, `And`, `Or`, and `Invert`, and verifies exact bit-level RGBA outputs (`[CC, 99, FF, CC]`, `[22, 44, 00, 33]`, `[EE, DD, FF, FF]`, `[55, AA, 0F, 00]`) across `3200` interior pixels plus `1536` untouched cleared border and divider pixels.
2. **`D3D12_FILL_MODE_WIREFRAME` and cull/winding matrix:** Draws CW and CCW screen-space triangles across all 6 `(CullMode, FrontCounterClockwise)` combinations (`NONE`, `FRONT`, `BACK` with `false` and `true`) on a `64x64` `R8G8B8A8_UNORM` target, verifying exact visible vs culled outcomes across all 12 cells (`cull_visible=8/12`, `cull_culled=4/12`). Also draws a 2-triangle wireframe rectangle spanning pixel centers `[8.5, 55.5]` and asserts bright edge hits on all four outer sides (`T:36, B:36, L:36, R:36`), `200` untouched interior background pixels well away from edges and the shared diagonal, and untouched exterior background pixels.
3. **Packed vertex input formats (`R16G16_SNORM`, `R16G16_FLOAT`, `R10G10B10A2_UNORM`, `R8G8B8A8_UNORM`):** Supplies quad positions and colors across both interleaved (single vertex buffer slot 0, stride 8) and multi-stream (slot 0 position plus slot 1 color, stride 4 each) layouts, verifying exact decoded RGBA outputs across `1600` interior pixels (`max_diff=0`) and `384` untouched background pixels.

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry675_logic_op_wireframe_cull_and_packed_verts -- --nocapture`: 3 passed, 0 failed (2.61s); `checked_op=3200 checked_bg=1536`, `cull_visible=8/12 cull_culled=4/12 wire_edges=(T:36,B:36,L:36,R:36) interior_bg_checked=200`, `checked_px=1600 checked_bg=384 max_diff=0`, and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
  - `cargo test -p al-rhi --lib -q`: 305 passed, 0 failed (52.61s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry675_logic_op_wireframe_cull_and_packed_verts -- --nocapture`: 3 passed, 0 failed (0.75s); `checked_op=3200 checked_bg=1536`, `cull_visible=8/12 cull_culled=4/12 wire_edges=(T:36,B:36,L:36,R:36) interior_bg_checked=200`, `checked_px=1600 checked_bg=384 max_diff=0`, and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
  - `xtask policy`: PASS (1285 files scanned).
  - `xtask devlog-check`: PASS (verified after adding this entry).
