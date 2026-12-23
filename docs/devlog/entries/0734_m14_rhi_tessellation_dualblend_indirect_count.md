# Entry #734: M14 `al-rhi` Dual-Adapter Hardware Tessellation (Quad Patch), Independent 4-MRT + Dual-Source Blending, and GPU-Driven `DrawIndexedIndirect` + `CountBuffer`

**Date:** 2026-12-23
**Branch:** `entry734-m14-rhi-tessellation-dualblend-indirect-count`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry734_tessellation_dualblend_and_indirect_count.rs` verifying three D3D12-to-Vulkan execution paths directly on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests passed with identical readbacks across both adapters, zero teardown leaks, and zero defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry734_hardware_tessellation_quad_patch_height_and_color`:** Capability-gated on `tessellation_shader`; submitted a single 4-control-point quad patch (`4_CONTROL_POINT_PATCHLIST`) through `vs_5_0` -> `hs_5_0` (`[domain("quad")]`, `SV_TessFactor[4] = 4.0`, `SV_InsideTessFactor[2] = 4.0`) -> `ds_5_0` -> `ps_5_0`. The Domain Shader evaluated a smooth interior dome height `h = 16 * u(1-u) * v(1-v)` and Z displacement across the subdivided 4x4 interior mesh. Verified all `1792/1792` untouched background pixels outside the quad box, interior dome peak `center=[130, 130, 250, 255]` (proving interior DS evaluation, since an untessellated quad would have `B = 0`), quarter-points `q_tl=[66, 66, 148, 255]` and `q_tr=[194, 66, 139, 255]`, near-corner `[8, 8, 18, 255]`, and exact `PipelineStatistics` counts (`hs=1`, `ds=25`, `c_inv=32`) on both adapters.
2. **`entry734_independent_4mrt_blend_and_dual_source_blend`:**
   - **Independent 4-MRT Blend States:** Capability-gated on `independent_blend`; cleared 4 `32x32` `R8G8B8A8_UNORM` render targets to `[0.40, 0.60, 0.80, 1.00]` and rendered one fullscreen pass with distinct per-RT blend ops and write masks: RT0 `ADD` + mask `0xF` (`[153, 204, 230, 255]`), RT1 `REV_SUBTRACT` + mask `0xF` (`[77, 102, 128, 255]`), RT2 `MIN` + mask `0x5` (`[26, 153, 204, 255]`), and RT3 blend disabled + mask `0xA` (`[102, 64, 204, 128]`). Verified all `4 x 1024 = 4096` pixels exact on both adapters.
   - **Dual-Source Blending:** Capability-gated on `dual_src_blend`; rendered a pixel shader outputting `SV_Target0` (`src0`) and `SV_Target1` (`src1`) with `ONE / INV_SRC1_COLOR` on the left half (`[204, 128, 77, 255]`) and `SRC1_COLOR / INV_SRC1_COLOR` on the right half (`[108, 102, 70, 255]`). Verified all `1024/1024` pixels exact on both adapters.
3. **`entry734_gpu_driven_draw_indexed_indirect_with_count_buffer`:** Capability-gated on `draw_indirect_count`; dispatched a `cs_5_0` compute shader to populate a device-local `ArgumentBuffer` (5 valid `D3D12_DRAW_INDEXED_ARGUMENTS` records with `BaseVertexLocation = i * 4`) and a device-local `CountBuffer` (`live_count = 3`, then `live_count = 0` in a second pass), transitioned both from `UNORDERED_ACCESS` to `INDIRECT_ARGUMENT`, and executed `DrawIndexedIndirect` with `max_count = 5`. Verified all `2560/2560` pixels in Pass 1 (3 drawn RGB columns and 2 masked-out background columns untouched) and all `2560/2560` untouched background pixels in Pass 2 (`count = 0`) on both adapters.
4. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry734_tessellation_dualblend_and_indirect_count.rs`
- `docs/devlog/entries/0734_m14_rhi_tessellation_dualblend_indirect_count.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry734_hardware_tessellation_quad_patch_height_and_color` | PASS (`hs=1 ds=25 c_inv=32`, `center=[130,130,250,255]`) | PASS (`hs=1 ds=25 c_inv=32`, `center=[130,130,250,255]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry734_independent_4mrt_blend_and_dual_source_blend` | PASS (`4x1024` 4-MRT + `1024/1024` dual-src exact) | PASS (`4x1024` 4-MRT + `1024/1024` dual-src exact) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry734_gpu_driven_draw_indexed_indirect_with_count_buffer` | PASS (`count=3` & `count=0`, `2560/2560` exact) | PASS (`count=3` & `count=0`, `2560/2560` exact) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry734_tessellation_dualblend_and_indirect_count -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-734`: passed.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-734`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry734_tessellation_dualblend_and_indirect_count -- --nocapture --test-threads=1`: 3 passed, 0 failed.
