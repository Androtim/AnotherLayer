# Entry #946: M14 `al-rhi` Dual-Adapter GPU-Driven Bitonic-Sorted Alpha Particles, `R8G8B8A8_SNORM` + `R16G16_SNORM` UAV->SRV Normal Lighting, Stereo 2-Slice `Texture2DArray` RTV + `D32_FLOAT` DSV Array, and Anisotropic 16x + `MipLODBias` + `SampleCmpLevelZero` E2E

**Date:** 2027-01-01
**Branch:** `feat/entry946-m14-gpu-particles-snorm-stereo-aniso`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry946_particles_snorm_stereo_aniso_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **GPU-Driven Bitonic-Sorted Alpha-Blended Particle Quads (`entry946_gpu_bitonic_sorted_alpha_particles_dual_adapter`):**
   - Compute Pass 1 emits 8 overlapping translucent particle quads with scrambled Z depths (`[0.15, 0.85, 0.35, 0.95, 0.25, 0.75, 0.45, 0.65]`) and distinct RGBA colors into a `RWStructuredBuffer<Particle>` UAV.
   - Compute Pass 2 runs an in-place `groupshared` bitonic depth sort (descending Z, back-to-front) on the particle buffer and writes `DrawInstanced` indirect arguments (`vertex_count=6, instance_count=8`) into a `RWByteAddressBuffer`.
   - Graphics Pass renders all 8 sorted quads via `DrawIndirect` (`ExecuteIndirect`) with alpha blending (`SRC_ALPHA` / `INV_SRC_ALPHA`) into `R8G8B8A8_UNORM` (`64x64`).
   - Readback verifies the GPU-sorted buffer is strictly descending (`[0.95, 0.85, 0.75, 0.65, 0.45, 0.35, 0.25, 0.15]`), all `4096/4096` pixels match the exact back-to-front compositing reference (`max_err=1`, `mismatches=0` on both adapters), the overlap center (`[206, 91..92, 54, 255]`) differs by `162` LSB from unsorted draw order (`[68, 116, 216, 255]`), and teardown leaks zero resources.

2. **Signed Normalized Formats (`R8G8B8A8_SNORM` + `R16G16_SNORM`) UAV->SRV Roundtrip & Normal-Map Shading (`entry946_snorm_uav_srv_normal_lighting_dual_adapter`):**
   - Compute shader writes signed negative and positive normal vectors (`-1.0..+1.0`) into `RWTexture2D<float4>` (`DXGI_FORMAT_R8G8B8A8_SNORM`, DXGI 31) and signed detail velocity tilts (`-1.0..+1.0`) into `RWTexture2D<float2>` (`DXGI_FORMAT_R16G16_SNORM`, DXGI 37).
   - Transitions both SNORM textures to `PIXEL_SHADER_RESOURCE`, then a pixel shader samples both via `SampleLevel` and computes dual-light directional dot-product shading into `R8G8B8A8_UNORM` (`32x32`).
   - Readback verifies raw signed `i8` (`[-106..106]`, `max_sn8_err=1` RTX 4060 Ti / `0` Lavapipe), raw signed `i16` (`[-28569..28569]`, `max_sn16_err=0` on both), and shaded `RGBA8` output (`1024/1024`, `max_lit_err=2` RTX 4060 Ti / `0` Lavapipe), plus strict zero-leak teardown.

3. **Stereo / Multi-View 2-Slice `Texture2DArray` RTV + 2-Slice `D32_FLOAT` DSV Array (`entry946_stereo_2slice_rtv_dsv_array_dual_adapter`):**
   - Renders a 3D scene (near red quad drawn FIRST at `z=2.0`, far blue backdrop drawn SECOND at `z=4.0`) with `instance_count=2` (`left_eye_x=-0.45`, `right_eye_x=+0.45`), routing each eye through Geometry Shader `SV_RenderTargetArrayIndex` into a 2-slice `64x64x2` `R8G8B8A8_UNORM` `Texture2DArray` RTV paired with a matching 2-slice `64x64x2` `D32_FLOAT` `Texture2DArray` DSV.
   - Readback of both slices confirms exact per-eye horizontal parallax (`left cx=42.50`, `right cx=21.50`, `parallax_dx=21.00px` vs expected `21.60px`) and independent per-slice depth occlusion (`red=374`, `blue=1450`, 0 interior occlusion mismatches on both eyes and both adapters), plus strict zero-leak teardown.

4. **Anisotropic Filtering (`max_anisotropy=16`) + `MipLODBias` + Depth Comparison Sampler (`SampleCmpLevelZero`) Grazing-Angle Verification (`entry946_aniso_miplodbias_shadowcmp_dual_adapter`):**
   - Uploads a 5-mip `64x64` diagnostic texture (Mip 0: crisp red/blue vertical stripes; Mip 1: yellow; Mips 2-3: green; Mip 4: magenta) and renders a grazing-angle plane (`8:1` V-vs-U derivative ratio) across 3 strips: Strip 0 isotropic linear (`max_anisotropy=1`, `bias=0.0` -> `1568/1568` Mip 3 green, `avg_g=220.0`), Strip 1 hardware anisotropic (`D3D12_FILTER_ANISOTROPIC`, `max_anisotropy=16`, `bias=0.0` -> `784` red + `784` blue Mip 0 stripe pixels, `avg_g=20.0`), and Strip 2 positive `mip_lod_bias=+4.0` (`max_anisotropy=16` -> `1568/1568` Mip 4 magenta).
   - Strip 3 renders a `32x32` `D32_FLOAT` shadow depth map (`0.25` top occluder, `0.75` bottom open) and samples it with `SampleCmpLevelZero` (`COMPARISON_FUNC_LESS_EQUAL`, `ref_z=0.50`), confirming `672/672` shadowed top pixels, `672/672` lit bottom pixels, `56` PCF-filtered transition pixels along the depth step, and strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry946_particles_snorm_stereo_aniso_dual_adapter.rs`
- `docs/devlog/entries/0946_m14_rhi_particles_snorm_stereo_aniso_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry946_gpu_bitonic_sorted_alpha_particles_dual_adapter` | PASS (`center_gpu=[206,91,54,255]`, `unsorted_diff=162`, `max_err=1`, `mismatches=0`) | PASS (`center_gpu=[206,92,54,255]`, `unsorted_diff=162`, `max_err=1`, `mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry946_snorm_uav_srv_normal_lighting_dual_adapter` | PASS (`sn8_x=[-106..106]`, `max_sn8_err=1`, `sn16_x=[-28569..28569]`, `max_sn16_err=0`, `max_lit_err=2`) | PASS (`sn8_x=[-106..106]`, `max_sn8_err=0`, `sn16_x=[-28569..28569]`, `max_sn16_err=0`, `max_lit_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry946_stereo_2slice_rtv_dsv_array_dual_adapter` | PASS (`left red=374 blue=1450 cx=42.50`, `right red=374 blue=1450 cx=21.50`, `parallax_dx=21.00px`) | PASS (`left red=374 blue=1450 cx=42.50`, `right red=374 blue=1450 cx=21.50`, `parallax_dx=21.00px`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry946_aniso_miplodbias_shadowcmp_dual_adapter` | PASS (`s0_green=1568/1568`, `s1_aniso16 red=784 blue=784`, `s2_bias4=1568/1568`, `s3_shadow dark=672/672 lit=672/672 pcf=56`) | PASS (`s0_green=1568/1568`, `s1_aniso16 red=784 blue=784`, `s2_bias4=1568/1568`, `s3_shadow dark=672/672 lit=672/672 pcf=56`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry946_particles_snorm_stereo_aniso_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.73s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry946_particles_snorm_stereo_aniso_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.87s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
