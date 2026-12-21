# Entry #498: Live RTX 4060 Ti and WSL Mesa Lavapipe E2E Verification (Groupshared Barriers, Cube/CubeArray, Packed HDR/SNORM/SINT/UINT Formats, 64-Draw Bundle CBV Ring)

## Summary

Added a 4-test live GPU end-to-end verification suite in `crates/al-rhi/tests/entry498_groupshared_barriers_cubearray_formats_bundle_ring_gpu_e2e.rs` covering Entry #495 `cs_6_6` groupshared 2D tile and struct reduction barriers, mipmapped `TextureCube` and `TextureCubeArray` sampling (including `SampleGrad` and `SampleCmpLevelZero`), 6 packed HDR/SNORM/SINT/UINT render-target round-trips, and a 64-draw `ExecuteBundle` batch combining 256-byte-aligned dynamic CBV ring offsets with 16-DWORD inline root constants.

All 4 new tests and all 4 Entry #496 regression tests pass on both NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe. No changes to `crates/al-rhi/src/**` were required, and all public `al-rhi` interfaces remain unchanged and compatible with `al-hle`.

## Key Hardware Finding (Follow-Up for `al-shader`)

Running the initial `TextureCube` and `TextureCubeArray` pixel shaders on the real RTX 4060 Ti uncovered a real `al-shader` CFG emission interaction with NVIDIA Ada Lovelace hardware that Mesa Lavapipe silently tolerated:

- In `cube_ps`, using 4 nested `if (...) { return ...; } else if (...) { return ...; } else { return ...; }` branches with `SampleLevel` (x2) and `SampleGrad` (x2) caused `al-shader` to emit nested `OpSelectionMerge` constructs whose branches all terminated with `OpReturn`, followed by 3 unreachable merge blocks (`%116`, `%117`, `%118`) each containing a bare `OpReturn`. On RTX 4060 Ti this caused a deterministic `VK_ERROR_DEVICE_LOST` (`vkWaitSemaphores` returned `-4`) even though Lavapipe passed. Running `SampleLevel(0.0)` alone, `SampleLevel(0.0/1.0)` alone, or `SampleGrad` alone all passed on RTX 4060 Ti.
- In `cubearr_color_ps`, using `if (iy == 0) { return cubeArr.SampleLevel(...); } else { return cubeArr.SampleGrad(...); }` returned the wrong face on RTX 4060 Ti for `TextureCubeArray` `SampleLevel` layer 5 (`[97, 150, 180, 255]`, which is layer 4, instead of `[115, 130, 215, 255]`), while Lavapipe returned the expected color.
- Rewriting both pixel shaders in the test to assign into a local `float4 res;` with a single `return res;` at function exit (emitting structured `OpPhi` merges) resolved both issues immediately and yielded exact outputs across every face, mip, `SampleGrad`, and `SampleCmpLevelZero` pixel on both RTX 4060 Ti and Lavapipe.
- Per Entry #498 scope rules, `crates/al-shader/**` was not modified. A follow-up `al-shader` entry should inspect nested early-return `OpSelectionMerge` lowering and unreachable `OpReturn` merge blocks (including running `spirv-val` on the early-return `cube_ps` and `cubearr_color_ps` variants).

## Tests Added (`crates/al-rhi/tests/entry498_groupshared_barriers_cubearray_formats_bundle_ring_gpu_e2e.rs`)

1. **`entry498_groupshared_2d_tile_struct_reduction_barriers_gpu_e2e`**
   - Compiles Entry #495's exact `cs_6_6` shader (`groupshared float tile[8][8]`, `groupshared MyStruct sharedBuf[16]`, and all 6 barrier intrinsics: `GroupMemoryBarrier`, `GroupMemoryBarrierWithGroupSync`, `DeviceMemoryBarrier`, `DeviceMemoryBarrierWithGroupSync`, `AllMemoryBarrier`, `AllMemoryBarrierWithGroupSync`) and verifies all 64 `float` outputs bit-for-bit (`to_bits()`).
   - Compiles a second `cs_6_6` shader performing an 8x8 tile transpose via `groupshared float tile[8][8]` plus a 64-to-1 parallel tree reduction over `groupshared ReduceNode sharedAcc[64]` alternating `GroupMemoryBarrierWithGroupSync()` and `AllMemoryBarrierWithGroupSync()` across 4 workgroups (256 elements), verifying every transposed cell and every reduced struct field (`count`, `tag_xor`, `sum`, `max_val`) bit-for-bit.

2. **`entry498_texture_cube_and_cube_array_sample_grad_cmp_gpu_e2e`**
   - Uploads distinct faces into a mipmapped `TextureCube` (6 faces x 2 mips, `16x16` and `8x8`, `R8G8B8A8_UNORM`) and verifies all 6 cardinal directions across `SampleLevel(0.0)`, `SampleLevel(1.0)`, `SampleGrad` (small tangent deltas selecting mip 0), and `SampleGrad` (large tangent deltas selecting mip 1).
   - Uploads 12 distinct faces (2 cubes x 6 faces, `8x8`, `R8G8B8A8_UNORM`) into a `TextureCubeArray` and verifies all 12 layers via both `SampleLevel` and `SampleGrad`.
   - Uploads distinct constant depths into both a `D32_FLOAT` `TextureCube` (6 faces) and a `D32_FLOAT` `TextureCubeArray` (12 faces) and verifies `SampleCmpLevelZero` with `LESS_EQUAL` and `GREATER` comparison samplers for below-depth and above-depth reference values across every layer.

3. **`entry498_packed_hdr_snorm_sint_uint_format_roundtrip_gpu_e2e`**
   - Renders 4 distinct stripes into `8x4` render targets across `R10G10B10A2_UNORM` (DXGI 24), `R11G11B10_FLOAT` (DXGI 26), `R16G16B16A16_SNORM` (DXGI 13), `R16G16B16A16_SINT` (DXGI 14), `R32G32_UINT` (DXGI 17), and `R8G8_SNORM` (DXGI 51).
   - Verifies both raw `CopyTextureToBuffer` bit-level decoding and compute-shader `Texture2D.Load` readback for all 6 formats (`R11G11B10_FLOAT`, `R16G16B16A16_SINT`, and `R32G32_UINT` exact bit-for-bit; UNORM/SNORM within 1 LSB).

4. **`entry498_bundle_64draw_cbv_ring_and_root_constants_gpu_e2e`**
   - Records 64 `DrawInstanced` calls inside a single `ExecuteBundle`, each binding a distinct 256-byte-aligned dynamic offset into a 16 KiB CBV ring buffer (`b0`) and a unique 16-DWORD inline root constant payload (`b1`).
   - Validates the CBV guard and every single one of the 16 root constant DWORDs inside the shader (emitting magenta on any mismatch) and asserts all 4,096 pixels (`64x64` across 64 distinct `8x8` tiles) match their exact unique expected colors.

## Verification

- `cargo fmt -p al-rhi -- --check`: passed (0 diffs).
- Windows `rustc 1.98.1-x86_64-pc-windows-gnu` (RTX 4060 Ti, `vendor=0x10de device=0x2803`):
  - `entry498_groupshared_barriers_cubearray_formats_bundle_ring_gpu_e2e`: 4 passed, 0 failed (0.97s).
  - `entry496_async_pso_prewarm_dynamic_state_odd_pitch_gpu_e2e`: 4 passed, 0 failed (1.08s).
  - `cargo clippy -p al-rhi --tests -- -D warnings`: passed (0 clippy warnings).
- WSL `rustc 1.100.1` (Mesa Lavapipe `llvmpipe (LLVM 21.1.8, 256 bits)`):
  - `entry498_groupshared_barriers_cubearray_formats_bundle_ring_gpu_e2e`: 4 passed, 0 failed (0.40s).
  - `entry496_async_pso_prewarm_dynamic_state_odd_pitch_gpu_e2e`: 4 passed, 0 failed (0.29s).
  - `cargo clippy -p al-rhi --tests -- -D warnings`: passed (0 clippy warnings, 4.49s).
  - `cargo check -p al-hle`: passed (35.94s).
