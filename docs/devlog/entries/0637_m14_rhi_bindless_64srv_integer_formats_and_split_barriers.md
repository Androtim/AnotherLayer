# Entry 0637: M14/M15 `al-rhi` Live Dual-Adapter GPU Verification (64-SRV Descriptor Table, Integer/Signed Formats, Split-Barrier Compute-to-Graphics Handoff)

- Date: 2026-12-23
- Branch: `entry637-m14-rhi-bindless-64srv-integer-formats-and-split-barriers`
- Crates touched: `crates/al-rhi/` (tests only, outside `wsi_presenter.rs`, `window*`, `keyboard*`)
- External crates added: `0`
- Issue advanced: `#84`

## Summary

Added a live dual-adapter GPU integration test covering three core `al-rhi` paths on both NVIDIA GeForce RTX 4060 Ti and WSL Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`): a 64-texture descriptor table mosaic, integer and signed render/load texture formats, and a split-barrier compute-to-graphics handoff with intervening GPU work. All three tests passed on both adapters on the first run with zero bugs found in `crates/al-rhi/` and zero teardown leaks.

## New Dual-Adapter Test

`crates/al-rhi/tests/entry637_bindless64_int_formats_split_barriers.rs` verifies:

1. **64-Texture Descriptor Table (`Texture2D<float4> gTex[64]` in one `CBV_SRV_UAV` heap):**
   - Uploads 64 distinct solid-colored `4x4` `RGBA8_UNORM` textures and binds them as a single `DescriptorArray` (`tex_kind=8`, `TextureSrvArray`).
   - Renders an `8x8` tile mosaic into a `64x64` `RGBA8_UNORM` render target, dynamically indexing every texture via `NonUniformResourceIndex(tile_idx)`.
   - Reads back the target and verifies 64/64 exact RGBA tile matches (4096/4096 pixels).
2. **Integer and Signed Texture Formats (`R32G32B32A32_UINT`, `R16G16_SINT`, `R8G8B8A8_SNORM`):**
   - `RGBA32_UINT`: Renders `[0xDEAD_BEEF, 0xCAFE_BABE, 0x1234_5678, 0x9ABC_DEF0]` (and edge row `[0, 1, 0xFFFF_FFFF, 0x8000_0000]`), then checks both direct `CopyTextureToBuffer` readback and compute `Texture2D<uint4>.Load()` with zero bit loss or clamping.
   - `RG16_SINT`: Renders `[-12345, 23456]` (and edge row `[-32768, 32767]`), verifying exact signed 16-bit values via both direct readback and compute `Texture2D<int2>.Load()`.
   - `RGBA8_SNORM`: Renders `[-0.5, 0.5, -1.0, 1.0]`, verifying signed normalized byte encoding on direct readback and float round-trip accuracy within `1/127` via compute `Texture2D<float4>.Load()`.
3. **Split-Barrier (`BEGIN_ONLY` + `END_ONLY` via `D3D12_BARRIER_SYNC_SPLIT`) Compute-to-Graphics Handoff:**
   - Dispatches a compute shader to fill a `64x64` `RWTexture2D<float4>`.
   - Issues the begin split barrier (`COMPUTE_SHADING` to `SPLIT`), executes an unrelated compute dispatch writing 64 marker words into a separate scratch buffer, and issues the end split barrier (`SPLIT` to `PIXEL_SHADING`).
   - Samples the texture in a graphics pass into a `64x64` render target and verifies 4096/4096 exact RGBA pixels plus all 64/64 scratch marker words.

## Verification Results

### Windows RTX 4060 Ti (`vendor=0x10de device=0x2803`)
- `cargo test -p al-rhi --test entry637_bindless64_int_formats_split_barriers`: `3 passed; 0 failed` (0.99s)
  - `bindless64_mosaic`: `64/64 exact RGBA tiles (4096/4096 pixels), tex_kind=8`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
  - `int_signed_formats`: `RGBA32_UINT, RG16_SINT, RGBA8_SNORM direct+Load() exact`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
  - `split_barrier_cs_to_gfx`: `4096/4096 exact RGBA pixels + 64/64 intervening scratch words`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
- `cargo test -p al-rhi --lib -q`: `303 passed; 0 failed` (60.23s)

### WSL Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`)
- `cargo fmt --all -- --check`: passed
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings)
- `cargo test -p al-rhi --test entry637_bindless64_int_formats_split_barriers`: `3 passed; 0 failed` (0.29s)
  - `bindless64_mosaic`: `64/64 exact RGBA tiles (4096/4096 pixels), tex_kind=8`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
  - `int_signed_formats`: `RGBA32_UINT, RG16_SINT, RGBA8_SNORM direct+Load() exact`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
  - `split_barrier_cs_to_gfx`: `4096/4096 exact RGBA pixels + 64/64 intervening scratch words`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
- `cargo test -p al-rhi --lib -q`: `357 passed; 0 failed; 1 ignored` (6.51s)
- `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: run after writing this entry
