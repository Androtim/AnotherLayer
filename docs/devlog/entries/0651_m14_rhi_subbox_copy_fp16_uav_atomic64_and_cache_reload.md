# Entry #651: M14 `al-rhi` Dual-Adapter Verification for Sub-Box Texture Copies, `RGBA16_FLOAT` UAV RMW, 64-Bit Buffer Atomics, and Cache Reload Parity

## Summary

Added `crates/al-rhi/tests/entry651_subbox_copy_fp16_uav_and_cache_reload.rs` to verify three core `D3d12VkExecutor` paths on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`) with zero changes to `crates/al-rhi/src/`:

1. **`CopyTextureRegion` Sub-Box, Mip Level, and `Texture2DArray` Slice Transfers:** Populates two 4-slice, 3-mip (`16x16`, `8x8`, `4x4`) `R8G8B8A8_UNORM` array textures with unique per-`(slice, mip, x, y)` sentinel patterns and executes cross-image same-mip sub-boxes (mips 0, 1, 2), a cross-image cross-mip sub-box (`mip 1 -> mip 0`), a same-image cross-slice sub-box (exercising the `GENERAL` layout path), a same-image cross-mip sub-box, and a direct offset `CopyBufferToTexture` upload. Readback checks all 12 subresources (`modified=93`, `preserved=1251`) byte-for-byte with zero leaks.
2. **`RGBA16_FLOAT` Compute UAV Read-Modify-Write and 64-Bit Buffer Atomics:** Uploads exact dyadic IEEE-754 half-float values to a `32x32` `R16G16B16A16_FLOAT` (`DXGI_FORMAT = 10`) `RWTexture2D<float4>`, executes two barrier-synchronized `cs_6_6` read-modify-write passes across 1,024 threads, and runs `InterlockedAdd64` (with upper-32-bit overflow), `InterlockedOr64`, signed `InterlockedMin64`, unsigned `InterlockedMax64`, `InterlockedCompareExchange64` (verifying strictly one winner), and `InterlockedXor64` on a 64-byte `RWByteAddressBuffer`. All 1,024 half-float texels matched bit-for-bit and all 8 `u64` atomic slots matched exact expected totals on both adapters (`add64=0x0000040000080200`, `ce_winner=256` on RTX 4060 Ti and `0` on Lavapipe).
3. **Shader and Pipeline Cache (`ALSC`, `ALSP`, `ALPC`) Cold Compile, Persist, and Warm-Reload Parity:** Compiles SM5 `cs_5_0`, `vs_5_0`, and `ps_5_0` DXBC containers cold into fresh `LocalShaderCache` (`ALSC`) and `ExecDiskCache` (`ALSP` + `ALPC`) temp directories, runs a combined compute + graphics workload, flushes `VkPipelineCache`, destroys both instances, and reloads fresh instances from disk. Both adapters confirmed `pipeline_cache_loaded_from_disk=true` with matching byte counts (`21712` bytes on RTX 4060 Ti, `32` bytes on Lavapipe), `6/6` warm SPIR-V cache hits (`3` `ALSC` + `3` `ALSP`, `0` misses), identical SPIR-V words, and byte-exact compute UAV and graphics render target readbacks (`non_black=1023`). Note: the executor's on-disk Vulkan pipeline cache format is `ALPC` (`.alpc`) alongside `ALSP` (`.alspv`) and `ALSC` (`.alsc`).

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry651_subbox_copy_fp16_uav_and_cache_reload -- --nocapture`: 3 passed, 0 failed (1.41s); `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0` on every test.
  - `cargo test -p al-rhi --lib -q`: 304 passed, 0 failed (60.73s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry651_subbox_copy_fp16_uav_and_cache_reload -- --nocapture`: 3 passed, 0 failed (1.05s); `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0` on every test.
  - `xtask policy`: PASS (1254 files scanned).
  - `xtask devlog-check`: PASS (48 progress/trace files validated).
