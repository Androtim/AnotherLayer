# Entry #691: M14 `al-rhi` Dual-Adapter Verification for Hardware Tessellation, Mixed-Format 4-MRT, and Compute Root-CBV Dynamic-Offset Indirect Draw Chain

## Summary

Added `crates/al-rhi/tests/entry691_tessellation_mixed_mrt_and_gpu_indirect_chain.rs` (advancing GitHub issue #84) and verified it on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). No non-WSI runtime bugs were uncovered in `crates/al-rhi/src/`, so no library source files were modified.

All three integration tests passed on both adapters with exact checks and zero leaks on teardown:

1. **Hardware Tessellation (`hs_5_0` + `ds_5_0` with `3_CONTROL_POINT_PATCHLIST`):** Subdivided a single screen-space triangle patch spanning `[-0.75, -0.75]`, `[0.75, -0.75]`, `[0.0, 0.75]` with `SV_TessFactor = 4.0`, `SV_InsideTessFactor = 4.0`, `partitioning("fractional_even")`, and `outputtopology("triangle_cw")`, outputting interpolated barycentric `SV_DomainLocation` RGB colors onto a `64x64` `R8G8B8A8_UNORM` target cleared to `[12, 24, 36, 255]`. Verified `648` interior pixels against analytic barycentric RGB (`max_interior_diff=1` on RTX 4060 Ti, `0` on Lavapipe) and `2296` untouched exterior pixels (`max_exterior_diff=0` on both adapters).
2. **Mixed-Format 4-MRT Simultaneous Draw (`R8G8B8A8_UNORM` + `R16G16B16A16_FLOAT` + `R32_UINT` + `R11G11B10_FLOAT`):** Cleared all four `32x32` render targets to distinct values (RT0 `[10, 20, 30, 255]`, RT1 `[0.25, 0.50, 0.75, 1.0]`, RT2 `0x0000_0007`, RT3 `[0.5, 0.25, 0.125]`), drew one centered quad outputting simultaneously to all four MRTs (RT0 `[200, 100, 50, 255]`, RT1 HDR `[2.5, -1.25, 4.0, 0.5]`, RT2 integer `0x1234_5678`, RT3 HDR `[3.0, 1.5, 0.75]`), and verified all `256` interior and `768` untouched border pixels on both adapters (`rt0_max_diff=0`, `rt1_max_diff=0.000000`, `rt2` bit-exact `0x12345678`/`0x00000007`, `rt3_max_diff=0.000000`).
3. **Compute Root-CBV Dynamic Offset -> GPU-Generated `ExecuteIndirect` `DrawInstanced` Chain:** Uploaded one 512-byte constant buffer containing two 256-byte-aligned parameter blocks at offsets `0` and `256`, dispatched two compute passes binding that same buffer at `+0` and `+256` to write two `D3D12_DRAW_ARGUMENTS` records (`[6, 1, 0, 0]` and `[6, 1, 6, 0]`) into a `RWByteAddressBuffer`, transitioned the argument buffer `UNORDERED_ACCESS -> INDIRECT_ARGUMENT`, executed `DrawIndirect` (`max_count=2`) onto a `64x64` `R8G8B8A8_UNORM` target cleared to `[15, 25, 35, 255]`, and verified both GPU-generated draw records plus all `4096` pixels (`quad0_px=512`, `quad1_px=512`, `bg_px=3072`, `max_diff=0`).

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry691_tessellation_mixed_mrt_and_gpu_indirect_chain -- --nocapture`: 3 passed, 0 failed (1.34s); `interior_px=648 max_interior_diff=1 exterior_px=2296 max_exterior_diff=0`, `interior_px=256 border_px=768 rt0_max_diff=0 rt1_max_diff=0.000000 rt2_exact=(int=0x12345678, clr=0x00000007) rt3_max_diff=0.000000`, `args=[6, 1, 0, 0, 6, 1, 6, 0] quad0_px=512 quad1_px=512 bg_px=3072 max_diff=0`, and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry691_tessellation_mixed_mrt_and_gpu_indirect_chain -- --nocapture`: 3 passed, 0 failed (0.22s); `interior_px=648 max_interior_diff=0 exterior_px=2296 max_exterior_diff=0`, `interior_px=256 border_px=768 rt0_max_diff=0 rt1_max_diff=0.000000 rt2_exact=(int=0x12345678, clr=0x00000007) rt3_max_diff=0.000000`, `args=[6, 1, 0, 0, 6, 1, 6, 0] quad0_px=512 quad1_px=512 bg_px=3072 max_diff=0`, and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: passed inside `/mnt/d/AnotherLayer-wt-691`.
