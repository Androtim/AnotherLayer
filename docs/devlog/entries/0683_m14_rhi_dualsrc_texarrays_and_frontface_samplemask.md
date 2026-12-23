# Entry #683: M14 `al-rhi` Dual-Adapter Verification for Dual-Source Subpixel Blending, Texture Arrays with Typed Buffers, `SV_IsFrontFace`, and 4x MSAA `SampleMask`

## Summary

Added `crates/al-rhi/tests/entry683_dualsrc_texarrays_and_frontface_samplemask.rs` (advancing GitHub issue #84) and verified it on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). No non-WSI runtime bugs were uncovered in `crates/al-rhi/src/`, so no library source files were modified.

All three integration tests passed on both adapters with exact checks and zero leaks on teardown:

1. **Dual-source subpixel blending (`ONE` / `INV_SRC1_COLOR` with `SV_Target0` + `SV_Target1`):** Cleared a `64x64` `R8G8B8A8_UNORM` render target to non-black `[0.80, 0.60, 0.40, 1.00]` (`[204, 153, 102, 255]`), drew two non-overlapping quads in a single draw call outputting distinct `SV_Target0` pre-multiplied colors and `SV_Target1` per-channel coverage masks (`[0.25, 0.50, 0.75, 1.00]` and `[0.80, 0.20, 0.50, 0.60]`), and verified exact per-channel blended RGBA (`q1=[179, 166, 166, 102]` across `684px`, `q2=[219, 143, 179, 179]` across `684px`, `max_diff=1`) plus `2248` untouched cleared background pixels.
2. **`Texture2DArray` + `Texture1DArray` + typed `Buffer<float4>` SRV and `RWBuffer<uint>` UAV:** Uploaded a 4-slice `16x16` `Texture2DArray`, a 2-slice `16`-texel `Texture1DArray`, and a 16-element typed `R32G32B32A32_FLOAT` `Buffer<float4>` SRV. A compute pass exercised `SampleLevel` and `GatherRed` across all 4 `Texture2DArray` slices, `SampleLevel` and `Load` across both `Texture1DArray` slices, and `Load` from the typed `Buffer<float4>` SRV, writing deterministic packed outputs into a typed `R32_UINT` `RWBuffer<uint>` UAV. Readback matched the CPU reference word-for-word (`80/80` words) with `4` untouched trailing sentinel words.
3. **`SV_IsFrontFace` winding and 4x MSAA `SampleMask = 0x5`:**
   - **Part A (`SV_IsFrontFace`):** Drew a CW triangle and a CCW triangle in a single `CULL_NONE` (`front_ccw=false`) draw call on a `64x64` `R8G8B8A8_UNORM` target with the pixel shader returning green when `SV_IsFrontFace` is true and magenta when false, verifying exact outputs (`max_diff=0`) across `289` front pixels, `289` back pixels, and `1746` untouched background pixels.
   - **Part B (4x MSAA `SampleMask = 0x5`):** Cleared a 4x MSAA `64x64` `R8G8B8A8_UNORM` target to `[20, 40, 200, 255]`, drew a centered quad outputting `[220, 200, 40, 255]` with `SampleMask = 0x5` (2 of 4 samples covered), resolved to a single-sample `R8G8B8A8_UNORM` target via `ResolveSubresource`, and verified exact 50/50 averaged interior pixels (`[120, 120, 120, 255]`, `784px`, `mask_max_diff=0`) with `2800` untouched border pixels (`[20, 40, 200, 255]`).

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry683_dualsrc_texarrays_and_frontface_samplemask -- --nocapture`: 3 passed, 0 failed (1.77s); `q1=[179, 166, 166, 102](684px) q2=[219, 143, 179, 179](684px) bg=[204, 153, 102, 255](2248px) max_diff=1`, `tex2d_slices=4 tex1d_slices=2 srv_elems=16 uav_words_exact=80/80 sentinels=4`, `front_px=289 back_px=289 ff_bg_px=1746 mask_interior_px=784 mask_border_px=2800 mask_max_diff=0`, and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed after wrapping `in_right_tri`.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry683_dualsrc_texarrays_and_frontface_samplemask -- --nocapture`: 3 passed, 0 failed (0.39s); `q1=[179, 166, 166, 102](684px) q2=[219, 143, 179, 179](684px) bg=[204, 153, 102, 255](2248px) max_diff=1`, `tex2d_slices=4 tex1d_slices=2 srv_elems=16 uav_words_exact=80/80 sentinels=4`, `front_px=289 back_px=289 ff_bg_px=1746 mask_interior_px=784 mask_border_px=2800 mask_max_diff=0`, and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: passed inside `/mnt/d/AnotherLayer-wt-683`.
