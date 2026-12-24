# Entry #783: M14 `al-rhi` Dual-Adapter SSAO+TAA Ping-Pong, NV12/P010 Planar Video+HUD, and FP16 Vertex Skinning

**Date:** 2026-12-24
**Branch:** `entry783-m14-rhi-ssao-taa-nv12-planar-fp16-vb`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry783_ssao_taa_nv12_and_fp16_vb.rs` to verify three core 3D rendering GPU pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **SSAO + Depth-Aware Bilateral Blur + 2-Frame Temporal History Ping-Pong (TAA-Style Resolve):**
   - Renders a stepped-depth `64x64` G-buffer scene (background floor at `z = 0.80` plus raised L-shaped foreground walls on `x < 24` and `y < 24` at `z = 0.25`) writing `D32_FLOAT` depth (`R32_TYPELESS`) and `R16G16B16A16_FLOAT` normals/albedo.
   - Runs a compute hemisphere SSAO pass (`cs_5_0`) reading Depth SRV + Normal SRV and writing an `R8_UNORM` occlusion buffer, confirming that the interior concave corner `(25, 25)` is strongly darkened (`0.4706`), the single-wall edge `(25, 50)` is moderately darkened (`0.6824`), and flat open regions (`(52, 52)` and `(10, 10)`) stay bright (`1.0000`).
   - Runs a 5x5 depth-aware bilateral blur (`cs_5_0`) writing `R16_FLOAT`, proving sharp depth-cliff preservation across `x = 23` (`1.0000`) and `x = 24` (`0.6821`) with zero occlusion bleeding across the depth step.
   - Executes a 2-frame temporal history ping-pong (`HIST_A <-> HIST_B`, `R16_FLOAT`) blending Frame 0 history and Frame 1 jittered current output (`alpha = 0.25`), achieving `max_err = 0.00037` across all `4096` pixels (`4095/4096` updated by temporal blend) identically on both adapters.
2. **Dual-Plane Video YUV/NV12-Style (`R8_UNORM` + `R8G8_UNORM`) & 10-Bit P010-Style (`R16_UNORM` + `R16G16_UNORM`) Compute BT.709 Conversion + Alpha-Blended HUD Overlay:**
   - Uploads 4-bar BT.709 color patterns (Red, Green, Blue, Yellow) into full-resolution `64x64` luma (`Y`) and half-resolution `32x32` interleaved chroma (`UV`) textures in both 8-bit NV12-style and 10-bit P010-style (`val10 << 6` in `u16`).
   - Runs compute BT.709 YUV-to-RGB conversion with hardware bilinear UV upsampling into `RGBA8_UNORM`, transitions `UNORDERED_ACCESS -> RENDER_TARGET`, and composites a semi-transparent alpha-blended (`SRC_ALPHA` / `INV_SRC_ALPHA`) HUD bar across `y in [44..60)`.
   - Verifies exact decoded color bars and alpha-blended HUD pixels (`max_err = 1` LSB on both NV12 and P010) plus smooth bilinear chroma interpolation at the Red/Green seam (`[159, 32, 0, 255]`) identically on both adapters.
3. **Packed Half-Float Vertex Input (`R16G16B16A16_FLOAT` Position + `R16G16_FLOAT` UV) + Compute `f16tof32`/`f32tof16` `RWByteAddressBuffer` Vertex Skinning + Indexed Draw:**
   - Packs 8 rest-pose vertices at 12 bytes/vertex (`4 x f16` position + `2 x f16` UV), runs a 2-bone compute skinning pass that unpacks with `f16tof32`, transforms positions and UVs, and repacks with `f32tof16` into an output `RWByteAddressBuffer`.
   - Transitions `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER`, renders 2 indexed quads (4 triangles, 12 indices) using packed `R16G16B16A16_FLOAT` + `R16G16_FLOAT` vertex attributes, and verifies all `24/24` repacked `f16` words bit-exact, all `4096/4096` rendered pixels (`256` Quad 0 + `256` Quad 1 + `3584` background), and zero leaked slabs, bytes, or pending destructions on teardown.

No extra `al-rhi` source changes were needed: `R8_UNORM`/`R16_FLOAT` storage-image SSAO and bilateral ping-pong, `R8_UNORM`+`R8G8_UNORM` and `R16_UNORM`+`R16G16_UNORM` planar compute decoding with `UNORDERED_ACCESS -> RENDER_TARGET` alpha-blended HUD compositing, and `RWByteAddressBuffer` `f16tof32`/`f32tof16` compute skinning into packed `R16G16B16A16_FLOAT` + `R16G16_FLOAT` indexed vertex input all passed identically on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry783_ssao_taa_nv12_and_fp16_vb.rs`
- `docs/devlog/entries/0783_m14_rhi_ssao_taa_nv12_planar_fp16_vb.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry783_ssao_bilateral_blur_taa_pingpong_dual_adapter` | PASS (`raw=(corner=0.4706, edge=0.6824, open=1.0000, wall=1.0000) cliff=(wall23=1.0000, floor24=0.6821) taa_max_err=0.00037 blended_px=4095/4096`) | PASS (`raw=(corner=0.4706, edge=0.6824, open=1.0000, wall=1.0000) cliff=(wall23=1.0000, floor24=0.6821) taa_max_err=0.00037 blended_px=4095/4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry783_nv12_p010_planar_bt709_and_hud_blend_dual_adapter` | PASS (`nv12_max_err=1 seam=[159, 32, 0, 255], p010_max_err=1 seam=[159, 32, 0, 255]`) | PASS (`nv12_max_err=1 seam=[159, 32, 0, 255], p010_max_err=1 seam=[159, 32, 0, 255]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry783_fp16_rwbyteaddress_skinning_and_indexed_draw_dual_adapter` | PASS (`24/24 f16 words bit-exact, q0_px=256, q1_px=256, bg_px=3584, 4096/4096 verified`) | PASS (`24/24 f16 words bit-exact, q0_px=256, q1_px=256, bg_px=3584, 4096/4096 verified`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry783_ssao_taa_nv12_and_fp16_vb -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry783_ssao_taa_nv12_and_fp16_vb -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.74s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-783`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-783`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry783_ssao_taa_nv12_and_fp16_vb -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry783_ssao_taa_nv12_and_fp16_vb -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.13s`).
