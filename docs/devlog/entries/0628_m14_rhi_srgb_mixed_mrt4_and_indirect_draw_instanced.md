# Entry 628: M14/M15 `al-rhi` Live Dual-Adapter E2E for sRGB Round-Trip, 4-Target Mixed-Format MRT, and Non-Indexed `DrawIndirect` with `CountBuffer`

## Summary

Added a live dual-adapter GPU integration test suite in [`crates/al-rhi/tests/entry628_srgb_mrt4_indirect_draw.rs`](../../../crates/al-rhi/tests/entry628_srgb_mrt4_indirect_draw.rs) exercising three D3D12-to-Vulkan hardware paths on both NVIDIA GeForce RTX 4060 Ti and WSL Lavapipe (`llvmpipe`, LLVM 21.1.8). All three paths passed without any code changes to `crates/al-rhi/src/`, with zero resource or slab leaks on teardown.

## What Was Verified

1. **Hardware sRGB Render Target Encode and sRGB SRV Decode Round-Trip (`R8G8B8A8_UNORM_SRGB`)**
   - Rendered linear `[0.21404, 0.5, 0.05, 1.0]` into a `32x32` `R8G8B8A8_UNORM_SRGB` target and read back the raw gamma-encoded bytes (`[128, 188, 63, 255]` on RTX 4060 Ti, `[127, 187, 63, 255]` on Lavapipe).
   - Transitioned the sRGB texture to `PIXEL_SHADER_RESOURCE`, sampled it through an `R8G8B8A8_UNORM_SRGB` SRV into a linear `R8G8B8A8_UNORM` target, and confirmed hardware sRGB decode returned linear values (`[55, 128, 13, 255]` on RTX 4060 Ti, `[54, 127, 13, 255]` on Lavapipe), within 1 LSB across both adapters.

2. **4-Target Mixed-Format MRT (`MRT-4`)**
   - Bound four simultaneous `32x32` render targets with distinct formats: `R8G8B8A8_UNORM`, `R16G16B16A16_FLOAT`, `R32_UINT`, and `R16G16_FLOAT`.
   - Emitted all four outputs from one pixel shader (`float4(0.25, 0.5, 0.75, 1.0)`, HDR/negative `float4(2.5, 0.25, -0.5, 4.0)`, exact integer `0x1234_5678`, and `float2(1.5, 0.125)`).
   - Read back all four targets and confirmed exact matching values on both adapters.

3. **Non-Indexed `DrawIndirect` with GPU `CountBuffer`**
   - Populated an indirect argument buffer with three `DrawIndirect` records targeting left, middle, and right `32x32` vertical strips of a `96x32` `R8G8B8A8_UNORM` target using distinct `first_vertex` (`0`, `6`, `12`) and `first_instance` (`0`, `1`, `2`) offsets.
   - Set the GPU `CountBuffer` to `2` with `max_count = 3` and executed via `vkCmdDrawIndirectCount`.
   - Confirmed exact RGBA readback: left strip red, middle strip green, and right strip left at the black clear sentinel because the GPU count stopped execution after two draws.

## Test Results

- **NVIDIA GeForce RTX 4060 Ti** (`D:\AnotherLayer-cache\target-gpu-slot4`):
  - `cargo test -p al-rhi --test entry628_srgb_mrt4_indirect_draw -- --nocapture`: `3 passed; 0 failed` (`0.91s`, `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0` on every test).
  - `cargo test -p al-rhi --lib -q`: `303 passed; 0 failed` (`56.67s`).
- **WSL Lavapipe** (`/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: clean.
  - `cargo test -p al-rhi --test entry628_srgb_mrt4_indirect_draw -- --nocapture`: `3 passed; 0 failed` (`0.21s`, zero teardown leaks).
  - `cargo test -p al-rhi --lib -q`: `357 passed; 0 failed; 1 ignored` (`6.20s`).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed with `0` warnings.
