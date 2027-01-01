# Entry #888: M14 `al-rhi` Dual-Adapter 5-MRT Deferred PBR Multi-Light Composite, Compute Blelloch Exclusive Prefix-Sum Scan (512 Elements), `4x` MSAA Resolve into `Texture2DArray` Slices + Cross-Slice Blit, and `TRIANGLESTRIP` `IBStripCutValue` Primitive Restart E2E

**Date:** 2027-01-01
**Branch:** `entry888-m14-rhi-pbr5mrt-blelloch-msaa-stripcut-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry888_pbr5mrt_blelloch_msaa_stripcut_dual_adapter.rs` verifying four real-world D3D12-on-Vulkan GPU pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **5-MRT Deferred G-Buffer (`Albedo`, `Normal`, `Roughness/Metallic`, `Emissive`, `Velocity`) + `D32_FLOAT` Depth -> Cook-Torrance PBR Multi-Light Composite (`entry888_deferred_pbr_5mrt_multilight_dual_adapter`):**
   - Renders 6 depth-tested geometry quads (4 distinct PBR material quadrants plus an overlapping near/far occluder pair verifying hardware `LESS` depth rejection) writing 5 `R8G8B8A8_UNORM` MRTs and a `D32_FLOAT` depth buffer (`R32_TYPELESS` backing).
   - Transitions all 6 targets to `PIXEL_SHADER_RESOURCE`, binds all 5 MRTs and `Texture2D<float>` depth (`R32_FLOAT`), and evaluates a fullscreen Cook-Torrance GGX PBR lighting pass with 3 analytical lights (1 directional sun + 2 attenuated point lights), ambient AO, emissive, and velocity-energy response with Reinhard tone mapping.
   - Verifies exact `4096/4096` pixel parity (`max_diff=1 LSB`, `lit=2624`, `sky=1472`, `near_occluder=256`) against the CPU PBR reference on both adapters + zero-leak teardown.

2. **Compute Groupshared Blelloch Exclusive Prefix-Sum Scan over 512 Elements (`entry888_compute_blelloch_exclusive_scan_512_dual_adapter`):**
   - Dispatches a `cs_6_0` compute workgroup of `256` threads executing an in-workgroup Blelloch up-sweep reduction and down-sweep exclusive prefix-sum scan over `512` deterministic `u32` inputs using `groupshared uint s_data[512]` and `GroupMemoryBarrierWithGroupSync`.
   - Reads back all `512` exclusive prefix-sum outputs plus the total sum (`out[512] = 64304`) and verifies exact bit-for-bit `512/512` element parity + exact total sum vs CPU reference on both adapters + zero-leak teardown.

3. **`4x` MSAA Resolve into Specific `Texture2DArray` Subresource Slices + `CopyTextureRegion` Cross-Slice Blit (`entry888_msaa4x_resolve_tex2darray_cross_slice_blit_dual_adapter`):**
   - Renders two distinct antialiased scenes (tilted colored triangles plus solid interior blocks) into two `4x` MSAA `R8G8B8A8_UNORM` targets, resolves them into slice `0` and slice `1` of a 3-slice `Texture2DArray`, and copies slice `1` into slice `2` via `CopyTextureToTextureRegion` within the same `Texture2DArray` resource.
   - Composites all 3 slices into a `64x64` quadrant output (`Texture2DArray<float4>` SRV) and verifies genuine `4x` MSAA intermediate edge coverage (`163` antialiased diagonal pixels per slice on both adapters), bit-exact `4096/4096` (`0 LSB`) slice `1` vs copied slice `2` parity, and `4096/4096` composite parity (`<= 1 LSB`) + zero-leak teardown.

4. **`TRIANGLESTRIP` + `IBStripCutValue` Primitive Restart (`0xFFFF` 16-bit & `0xFFFFFFFF` 32-bit Index Buffers) (`entry888_trianglestrip_ibstripcut_primitive_restart_dual_adapter`):**
   - Draws 4 disconnected colored quads in a single `DrawIndexedInstanced` `TRIANGLESTRIP` call separated by strip-cut sentinel indices (`0xFFFF` with `DXGI_FORMAT_R16_UINT` in Subtest A, `0xFFFFFFFF` with `DXGI_FORMAT_R32_UINT` in Subtest B) via `D3d12ExecGraphicsPsoExt::with_strip_cut_value`.
   - Verifies exact `4096/4096` (`0 LSB`) pixel parity on both subtests (`quad_px=1296`, `corridor_bg_px=2800`), confirming zero degenerate bridging triangles in the 16-pixel corridors between quads + zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry888_pbr5mrt_blelloch_msaa_stripcut_dual_adapter.rs`
- `docs/devlog/entries/0888_m14_rhi_pbr5mrt_blelloch_msaa_stripcut_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry888_deferred_pbr_5mrt_multilight_dual_adapter` | PASS (`4096/4096, max_diff=1 LSB, lit=2624, sky=1472, near_occluder=256`) | PASS (`4096/4096, max_diff=1 LSB, lit=2624, sky=1472, near_occluder=256`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry888_compute_blelloch_exclusive_scan_512_dual_adapter` | PASS (`exact=512/512, total_sum=64304`) | PASS (`exact=512/512, total_sum=64304`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry888_msaa4x_resolve_tex2darray_cross_slice_blit_dual_adapter` | PASS (`aa_s0=163, aa_s1=163, slice1_vs_slice2=4096/4096 bit-exact, comp=4096/4096 max_diff=1 LSB`) | PASS (`aa_s0=163, aa_s1=163, slice1_vs_slice2=4096/4096 bit-exact, comp=4096/4096 max_diff=0 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry888_trianglestrip_ibstripcut_primitive_restart_dual_adapter` | PASS (`0xFFFF=4096/4096 0 LSB, 0xFFFFFFFF=4096/4096 0 LSB, quad_px=1296, corridor_bg_px=2800`) | PASS (`0xFFFF=4096/4096 0 LSB, 0xFFFFFFFF=4096/4096 0 LSB, quad_px=1296, corridor_bg_px=2800`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry888_pbr5mrt_blelloch_msaa_stripcut_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`1.24s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry888_pbr5mrt_blelloch_msaa_stripcut_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.55s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-888`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-888`: passed.
