# Entry #743: M14 `al-rhi` Dual-Adapter Bindless Dynamic Descriptor Indexing, GPU-Populated Multi-Argument ExecuteIndirect CommandSignature, and DepthBounds + SRV Swizzles + Blend LogicOp

**Date:** 2026-12-23
**Branch:** `entry743-m14-rhi-bindless-cmdsig-depthbounds-swizzle`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry743_bindless_cmdsig_depthbounds_swizzle.rs` verifying three D3D12-to-Vulkan execution paths on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests executed (no skips; `depth_bounds=true` and `logic_op=true` on both adapters) and passed with zero teardown leaks and no defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry743_bindless_dynamic_descriptor_indexing_8_tex_and_samplers`:**
   - Uploaded 8 distinct 2x2 `RGBA8_UNORM` textures (each with distinct left and right texel colors) and bound 2 distinct samplers (`POINT + CLAMP` vs `POINT + WRAP`).
   - Drove per-tile `(tex_idx, samp_idx)` selection from a dynamic `StructuredBuffer<uint2>` using `NonUniformResourceIndex` for both the texture array (`Texture2D<float4> gTextures[8]`) and sampler array (`SamplerState gSamplers[2]`) across a 16-tile (8x2) mosaic.
   - Verified all `2048/2048` pixels match exact expected RGBA values on both RTX 4060 Ti and Lavapipe.
2. **`entry743_execute_indirect_gpu_populated_cmdsig_root_constants`:**
   - Dispatched a `cs_6_0` compute shader to populate a padded-stride (`64`-byte) indirect argument buffer with per-draw VS `SetRootConstants` (quadrant transform), PS `SetRootConstants` (distinct material RGB), `DrawIndexedInstanced` (with distinct `vertex_offset = i * 4` selecting per-quad alpha tags `[60, 120, 180, 240]`), and trailing `0xCAFEBABE` sentinel padding, plus a GPU-populated draw-count buffer (`count = 2`).
   - Executed multi-argument `ExecuteIndirect` in two passes: full 4-quadrant draw (`count_buf_id = None`) and GPU-populated count-clamped 2-quadrant draw (`count_buf_id = Some(...)`), verifying exact RGBA interior pixels (`2304` interior pixels per pass) and untouched background pixels on both adapters.
3. **`entry743_depth_bounds_srv_swizzles_and_blend_logic_op`:**
   - **`OMSetDepthBounds` (`depthBoundsTestEnable`):** Rendered a 4-band `D32_FLOAT` depth ramp (`0.15`, `0.40`, `0.65`, `0.90`), then executed two dynamic `SetDepthBounds` passes (`[0.30, 0.75]` in Green and `[0.55, 0.95]` in Blue) inside one render pass, verifying all `4096/4096` pixels on both adapters.
   - **SRV `Shader4ComponentMapping` Swizzles:** Bound one `RGBA8_UNORM` source texture (`[200, 120, 40, 80]`) across 4 SRV slots with `.rgba` (`0x1688`), `.bgra`, `.rrr1`, and `.0g01` mappings and verified all `1024/1024` pixels on both adapters.
   - **Blend `LogicOp` (`XOR`, `OR`, `AND`):** Cleared an `RGBA8_UNORM` target to `[0xAA, 0x55, 0xF0, 0xFF]` and rendered three scissored strips with `D3d12ExecLogicOp::Xor`, `Or`, and `And` using source `[0x0F, 0x33, 0xCC, 0xFF]`, verifying bit-exact results across all `1024/1024` pixels on both adapters.
4. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs = 0`, `resident_bytes = 0`, `pending_res = 0`, `pending_slabs = 0`, `tracked = 0`, and `recycled = (0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry743_bindless_cmdsig_depthbounds_swizzle.rs`
- `docs/devlog/entries/0743_m14_rhi_bindless_cmdsig_depthbounds_swizzle.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry743_bindless_dynamic_descriptor_indexing_8_tex_and_samplers` | PASS (`2048/2048` exact pixels across 8 textures x 2 samplers) | PASS (`2048/2048` exact pixels across 8 textures x 2 samplers) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry743_execute_indirect_gpu_populated_cmdsig_root_constants` | PASS (`full=4/4 quads`, `count-clamped=2/4 quads`) | PASS (`full=4/4 quads`, `count-clamped=2/4 quads`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry743_depth_bounds_srv_swizzles_and_blend_logic_op` | PASS (`depth_bounds=4096/4096`, `swizzles=1024/1024`, `logic_op=1024/1024`) | PASS (`depth_bounds=4096/4096`, `swizzles=1024/1024`, `logic_op=1024/1024`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry743_bindless_cmdsig_depthbounds_swizzle -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry743_bindless_cmdsig_depthbounds_swizzle -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-743`: passed.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-743`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry743_bindless_cmdsig_depthbounds_swizzle -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry743_bindless_cmdsig_depthbounds_swizzle -- --nocapture --test-threads=1`: 3 passed, 0 failed.
