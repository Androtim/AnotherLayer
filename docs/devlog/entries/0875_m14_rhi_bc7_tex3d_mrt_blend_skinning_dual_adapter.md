# Entry #875: M14 `al-rhi` Dual-Adapter BC1/BC3/BC7 Sampling Parity, 3D Volume Trilinear Sampling, Multi-MRT Independent Blend + WriteMask, and Compute Vertex Skinning E2E

**Date:** 2027-01-01
**Branch:** `entry875-m14-rhi-bc7-tex3d-mrt-blend-skinning-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Exposed `VulkanDevice::supports_texture_compression_bc()` in `crates/al-rhi/src/vulkan.rs` for capability-gated headless CI skipping and added `crates/al-rhi/tests/entry875_bc7_tex3d_mrt_blend_skinning_dual_adapter.rs` verifying four D3D12-on-Vulkan GPU pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification on every test:

1. **BC1 + BC3 + BC7 Block-Compressed Texture Upload (`256`-Byte Row Pitch) & Sampling Parity (`entry875_bc1_bc3_bc7_upload_and_sampling_parity_dual_adapter`):**
   - Encodes deterministic `16x16` (`4x4` blocks) BC1 (opaque 4-color RGB565), BC3 (8-alpha ramp + RGB565), and BC7 (Mode 6 7-bit + P-bit RGBA endpoints with 4-bit interpolation weights) textures in pure Rust.
   - Uploads all three textures via `CopyBufferToTexture` using 256-byte D3D12 row pitch alignment (exceeding the packed 32-byte BC1 and 64-byte BC3/BC7 block-row strides).
   - Samples all three formats across 3 horizontal bands of a `64x64` `R8G8B8A8_UNORM` target so every texel of all 16 blocks per format is exercised, verifying `4096/4096` pixel parity (`<= 1 LSB`) against pure-Rust CPU BC1/BC3/BC7 reference decoders and zero-leak teardown.

2. **3D Volume Texture (`Texture3D`, `16x16x16`) Slice-by-Slice Upload & Trilinear Sampling (`entry875_texture3d_volume_trilinear_sampling_dual_adapter`):**
   - Creates a `16x16x16` `R8G8B8A8_UNORM` `Texture3D` populated with `R = x*17, G = y*17, B = z*17, A = 255` via 16 slice-by-slice `CopyBufferToTexture` uploads (`dst_z = 0..16`, `depth = 1`, `row_pitch = 256`).
   - Runs a pixel shader sampling 4 midpoint depth slices (`z = 0.125, 0.375, 0.625, 0.875`) with linear filtering into 4 `32x32` quadrants of a `64x64` target, exercising full X/Y/Z trilinear interpolation on every pixel, verifying `4096/4096` pixel parity (`<= 1 LSB`) against a CPU trilinear reference and zero-leak teardown.

3. **Multi-MRT Independent Blending (`IndependentBlendEnable = TRUE`) + `OMSetBlendFactor` + Per-RT `RenderTargetWriteMask` (`entry875_multi_mrt_independent_blend_and_write_mask_dual_adapter`):**
   - Clears 4 `64x64` `R8G8B8A8_UNORM` render targets to distinct colors, sets `SetBlendFactor([0.25, 0.5, 0.75, 1.0])`, and issues 2 overlapping draws (`[0..48, 0..48]` and `[16..64, 16..64]`) into all 4 MRTs simultaneously:
     - `RT0`: Additive (`ONE / ONE`, `ADD`, write mask `ALL`).
     - `RT1`: `BLEND_FACTOR / INV_BLEND_FACTOR` (`ADD`, write mask `ALL`).
     - `RT2`: `SUBTRACT` (Draw 1) and `REV_SUBTRACT` (Draw 2) with `RED | BLUE` write mask only (`0x5`), verifying `GREEN` and `ALPHA` remain locked to their cleared values.
     - `RT3`: `MIN` (Draw 1) and `MAX` (Draw 2) blend ops (write mask `ALL`).
   - Reads back all 4 MRTs and verifies `16,384/16,384` pixel parity across all 4 overlap regions plus zero-leak teardown.

4. **Compute-Driven Skeletal Vertex Skinning (`UAV -> VERTEX_AND_CONSTANT_BUFFER` Barrier) -> Indexed 3D Mesh Draw (`entry875_compute_vertex_skinning_indexed_draw_dual_adapter`):**
   - A compute shader skins a 12-vertex 2-bone weighted bind-pose mesh (`StructuredBuffer`) using a 2-matrix bone palette CBV into a device-local output vertex buffer (`RWStructuredBuffer`), covering pure Bone 0, 50/50 blended Bone 0 + Bone 1, and pure Bone 1 vertices.
   - Transitions `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER`, binds the skinned vertex buffer and an `R16_UINT` index buffer, and draws the 6-triangle indexed mesh into a `64x64` target.
   - Verifies exact float parity of all 12 readback skinned vertices, `4096/4096` rendered pixel parity against CPU reference, and zero-leak teardown.

## Files Changed

- `crates/al-rhi/src/vulkan.rs`
- `crates/al-rhi/tests/entry875_bc7_tex3d_mrt_blend_skinning_dual_adapter.rs`
- `docs/devlog/entries/0875_m14_rhi_bc7_tex3d_mrt_blend_skinning_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry875_bc1_bc3_bc7_upload_and_sampling_parity_dual_adapter` | PASS (`pixels=4096/4096, max_diff=1 LSB`) | PASS (`pixels=4096/4096, max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry875_texture3d_volume_trilinear_sampling_dual_adapter` | PASS (`pixels=4096/4096, max_diff=1 LSB`) | PASS (`pixels=4096/4096, max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry875_multi_mrt_independent_blend_and_write_mask_dual_adapter` | PASS (`pixels=16384/16384, max_diff=0 LSB`) | PASS (`pixels=16384/16384, max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry875_compute_vertex_skinning_indexed_draw_dual_adapter` | PASS (`verts=12/12, pixels=4096/4096, max_diff=1 LSB`) | PASS (`verts=12/12, pixels=4096/4096, max_diff=0 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry875_bc7_tex3d_mrt_blend_skinning_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.62s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry875_bc7_tex3d_mrt_blend_skinning_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.24s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-875`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-875`: passed.
