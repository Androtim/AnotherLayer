# Entry #671: M14 `al-rhi` Dual-Adapter Verification for Anisotropic/Custom-Border Samplers, 8-Pass UAV Ping-Pong, and GPU Queries (`BINARY_OCCLUSION` Fix)

## Summary

Added `crates/al-rhi/tests/entry671_aniso_border_uav_chain8_and_hw_queries.rs` (advancing GitHub issue #84) and verified it on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`).

While auditing `crates/al-rhi/src/d3d12_vk_exec/timestamps.rs` for this test, uncovered and fixed a real D3D12 spec gap in `D3D12_QUERY_TYPE_BINARY_OCCLUSION`:

- **Bug found and fixed (`BINARY_OCCLUSION` returning sample count instead of `0`/`1`):** `ResolveQueryData` copied raw Vulkan `VK_QUERY_TYPE_OCCLUSION` counts straight into the destination buffer, returning values like `1024` instead of strict D3D12 binary results (`0` if zero samples passed, `1` if one or more passed). Added a cached GPU-side compute helper (`BinaryOcclusionNormalizePipe` in `timestamps.rs`, wired into `mod.rs` and `submit.rs`) that normalizes each resolved 64-bit entry in place to `0` or `1` right after `vkCmdCopyQueryPoolResults` with zero CPU stall. Also added the `binary_occlusion_normalize_spirv_validates` unit test in `timestamps.rs`.

All three integration tests passed on both adapters with exact checks and zero leaks on teardown:

1. **Sampler matrix (`ANISOTROPIC` 16x + custom RGBA `BORDER` + `WRAP`/`MIRROR`/`CLAMP` + `MipLODBias`):** Uploads two `32x32` 6-mip RGBA8 textures (a 2x2 color checkerboard and a solid-color-per-mip texture). Renders four `64x64` quadrants spanning out-of-range UVs `[-0.5, 1.5]` with `ANISOTROPIC` (16x) and verifies exact custom border RGBA (`[51, 153, 204, 255]`) outside `[0, 1]` as well as exact `WRAP`, `MIRROR`, and `CLAMP` patterns (`4096` safe interior pixels checked, including `768` out-of-range border pixels, `max_addr_diff=0`). Then renders four `32x32` quadrants with implicit-LOD `Sample` and positive `MipLODBias` (`0.0`, `2.0`, `3.0`, `4.0`) and verifies exact mip level selection (`3136` pixels checked, `max_bias_diff=0`).
2. **8-pass chained Compute-to-Compute `UAV` barrier ping-pong (`RWStructuredBuffer<uint>`):** Seeds `1024` elements (`i * 7 + 3`) into device-local buffer A, runs 8 sequential compute passes in one command list ping-ponging `A <-> B` separated by explicit `UAV -> UAV` barriers where pass `k` computes `val = val * 3 + k + 1` using distinct 256-byte CBV slices, and asserts exact final arithmetic across all `1024/1024` elements (`vk_barriers=16`, `elem0=24599`, `elem1023=47007920`).
3. **Hardware GPU queries (`OCCLUSION`, `BINARY_OCCLUSION`, `TIMESTAMP` + `GetTimestampFrequency`):** Renders a visible `32x32` quad at `z = 0.25` followed by a depth-occluded `32x32` quad at `z = 0.75` under both `OCCLUSION` and `BINARY_OCCLUSION` queries while bracketing GPU work with two `TIMESTAMP` queries. Asserts exact `occ_vis=1024`, `occ_hid=0`, `bin_vis=1`, `bin_hid=0`, non-zero `freq_hz=1000000000`, monotonic `t1 >= t0`, and exact rendered color output (`64x64` green quad on black background).

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo fmt --all -- --check`: passed.
  - `cargo test -p al-rhi --test entry671_aniso_border_uav_chain8_and_hw_queries -- --nocapture`: 3 passed, 0 failed (1.16s); `addr_checked=4096 border_checked=768 max_addr_diff=0 bias_checked=3136 max_bias_diff=0`, `exact_match=1024/1024 vk_barriers=16`, `occ_vis=1024 occ_hid=0 bin_vis=1 bin_hid=0 freq_hz=1000000000 valid_bits=64 delta_ticks=7264`, and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
  - `cargo test -p al-rhi --lib -q`: 305 passed, 0 failed (58.59s), including the new `binary_occlusion_normalize_spirv_validates` unit test.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry671_aniso_border_uav_chain8_and_hw_queries -- --nocapture`: 3 passed, 0 failed (0.27s); `addr_checked=4096 border_checked=768 max_addr_diff=0 bias_checked=3136 max_bias_diff=0`, `exact_match=1024/1024 vk_barriers=16`, `occ_vis=1024 occ_hid=0 bin_vis=1 bin_hid=0 freq_hz=1000000000 valid_bits=64 delta_ticks=7079426`, and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
  - `xtask policy`: PASS (1280 files scanned).
  - `xtask devlog-check`: PASS (verified after adding this entry).
