# Entry #803: M14 `al-rhi` Dual-Adapter Virtual Shadow Map Page-Table Indirection, GPU Verlet Cloth Physics to Indexed Raster, and 3D Texture3D SDF Global Illumination + Cone Soft Shadows

**Date:** 2026-12-24
**Branch:** `entry803-m14-rhi-vsm-pagetable-verlet-cloth-sdf3d-gi`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry803_vsm_cloth_and_sdf3d_gi.rs` to verify three modern GPU rendering and simulation pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Virtual Shadow Map Page-Table Demand Allocation + Indirection (`entry803_vsm_pagetable_demand_alloc_and_indirection_dual_adapter`):**
   - Compute Pass 1a (`cs_5_0`) analyzes a `64x64` receiver scene (ground plane, raised platform, and sky cutout) and marks required virtual shadow pages from a `4x4` virtual page grid via `InterlockedOr` into a demand bitmask buffer (`0x0773`).
   - Compute Pass 1b (`cs_5_0`) allocates physical page slots via `InterlockedAdd` into an `R32_UINT` `4x4` page-table texture (`8/16` pages allocated; unrequested pages remain `0xFFFFFFFF`).
   - Compute Pass 2 (`cs_5_0`) populates `R32_FLOAT` shadow depth strictly for allocated physical slots in a `64x64` physical page atlas (`4x4` slots of `16x16` texels), leaving all `2048` unallocated atlas texels untouched at sentinel `1.0`.
   - Graphics Lighting Pass (`vs_5_0` + `ps_5_0`) looks up virtual shadow coordinates through the `R32_UINT` page-table indirection into physical atlas coordinates with 2x2 PCF into `64x64` `RGBA8_UNORM`.
   - Verifies exact demand bitmask (`0x0773`), exact allocated page count (`8/16`), exact `16/16` page-table entries, all `4096/4096` physical atlas texels, and all `4096/4096` lit pixels against the CPU reference (`exact=4064, max_lsb_err=1` on RTX 4060 Ti; `exact=4096, max_lsb_err=0` on Lavapipe).

2. **GPU Verlet Cloth Physics to Indexed Vertex Rasterization (`entry803_gpu_verlet_cloth_sim_to_indexed_raster_dual_adapter`):**
   - Compute Pass 1 (`cs_5_0`) runs 8 Verlet integration and structural/shear spring-constraint substeps (with explicit UAV barriers between ping-pong `RWStructuredBuffer`s) on an `8x8` cloth mesh (`64` vertices, `98` triangles) with pinned top corners and gravity plus wind force.
   - Compute Pass 2 (`cs_5_0`) computes smooth per-vertex normals and writes interleaved position+normal vertex records into a GPU vertex buffer transitioned `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER`.
   - Graphics Pass (`vs_5_0` + `ps_5_0`) renders the GPU-simulated cloth mesh via `DrawIndexedInstanced` (`294` indices) with `D32_FLOAT` depth testing and `SV_IsFrontFace` two-sided shading into `64x64` `RGBA8_UNORM`.
   - Verifies `64/64` exact displaced vertices and smooth normals (`max_pos_err=0.000000`, `max_nrm_err=0.000000`, `max_disp=0.1488`) plus all `4096/4096` rendered pixels (`covered=1571`, `edge_snaps=0`, `exact=3928, max_interior_err=1` on RTX 4060 Ti; `exact=4096, max_interior_err=0` on Lavapipe).

3. **3D Texture3D SDF Global Illumination + Cone Soft Shadows (`entry803_sdf3d_csg_field_cone_soft_shadows_and_gi_dual_adapter`):**
   - Compute Pass 1 (`cs_5_0`) generates a `32x32x32` `R16_FLOAT` 3D Signed Distance Field (sphere + emissive colored box + floor CSG) into a `Texture3D` UAV, transitioned `UNORDERED_ACCESS -> NON_PIXEL_SHADER_RESOURCE`.
   - Compute Pass 2 (`cs_5_0`) sphere-traces `64x64` camera rays against the 3D SDF via trilinear `SampleLevel` on `Texture3D`, evaluating 16-step cone-traced soft shadows, 5-step SDF ambient occlusion, and 1-bounce colored GI bleed from the emissive box onto the floor and sphere into `64x64` `RGBA8_UNORM`.
   - Verifies `4/4` 3D SDF probes (`max_err=0.00034` on RTX 4060 Ti, `0.00020` on Lavapipe), smooth soft-shadow penumbra transition (`umbra=0.000 < penumbra=0.133/0.134 < lit=1.000`), strong 1-bounce GI bleed (`near=0.356` vs `far=0.003`), and all `4096/4096` pixels against the `R16_FLOAT`-quantized CPU reference (`exact=3622, max_lsb_err=4, grazing_flips=1` on RTX 4060 Ti; `exact=4081, max_lsb_err=1, grazing_flips=0` on Lavapipe).

No `al-rhi` runtime source changes were needed: atomic demand-driven VSM page-table allocation and indirection, multi-substep ping-pong compute cloth simulation feeding indexed graphics rasterization via `UAV -> VERTEX_AND_CONSTANT_BUFFER`, and `R16_FLOAT` `Texture3D` UAV-to-SRV trilinear SDF sphere tracing with cone soft shadows and 1-bounce GI all passed with strict zero-leak teardown on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry803_vsm_cloth_and_sdf3d_gi.rs`
- `docs/devlog/entries/0803_m14_rhi_vsm_pagetable_verlet_cloth_sdf3d_gi.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry803_vsm_pagetable_demand_alloc_and_indirection_dual_adapter` | PASS (`demand_mask=0x0773, alloc_pages=8/16, untouched=2048, lit=2169, shadowed=732, penumbra=207, pixels=4096/4096, exact=4064, max_lsb_err=1`) | PASS (`demand_mask=0x0773, alloc_pages=8/16, untouched=2048, lit=2169, shadowed=732, penumbra=207, pixels=4096/4096, exact=4096, max_lsb_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry803_gpu_verlet_cloth_sim_to_indexed_raster_dual_adapter` | PASS (`verts=64/64, max_pos_err=0.000000, max_nrm_err=0.000000, max_disp=0.1488, tris=98, covered=1571, pixels=4096/4096, exact=3928, max_interior_err=1, edge_snaps=0`) | PASS (`verts=64/64, max_pos_err=0.000000, max_nrm_err=0.000000, max_disp=0.1488, tris=98, covered=1571, pixels=4096/4096, exact=4096, max_interior_err=0, edge_snaps=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry803_sdf3d_csg_field_cone_soft_shadows_and_gi_dual_adapter` | PASS (`sdf_probes=4/4 max_err=0.00034, shadow=[0.000, 0.133, 1.000], gi=[0.356, 0.003], pixels=4096/4096, exact=3622, max_lsb_err=4, grazing_flips=1`) | PASS (`sdf_probes=4/4 max_err=0.00020, shadow=[0.000, 0.134, 1.000], gi=[0.356, 0.003], pixels=4096/4096, exact=4081, max_lsb_err=1, grazing_flips=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry803_vsm_cloth_and_sdf3d_gi -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry803_vsm_cloth_and_sdf3d_gi -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.31s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-803`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-803`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry803_vsm_cloth_and_sdf3d_gi -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry803_vsm_cloth_and_sdf3d_gi -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`2.83s`).
