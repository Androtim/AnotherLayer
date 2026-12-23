# Entry #724: M14 `al-rhi` Dual-Adapter Verification for Hardware Mesh Shaders (`DispatchMesh`), Mid-Pass VRS (`RSSetShadingRate`), and Placed-Heap Resource Aliasing

**Date:** 2026-12-23
**Branch:** `entry724-m14-rhi-mesh-shader-vrs-and-placed-aliasing`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry724_mesh_shader_vrs_and_placed_aliasing.rs` verifying three D3D12-to-Vulkan execution paths directly on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests passed with exact readback counts, clean capability gating / fallback where appropriate, zero teardown leaks, and zero defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry724_mesh_shader_multi_workgroup_per_primitive_gpu_e2e`:** Compiled a pure HLSL `ms_6_5` + `ps_6_5` pipeline through `al-shader` and dispatched `DispatchMesh(2, 2, 1)` into a `64x64` `R8G8B8A8_UNORM` render target. Each mesh workgroup uses `SV_GroupID` to position its quadrant and emits a distinct color through a `PerPrimitive` attribute (`PrimOut { bool cull : SV_CullPrimitive; float4 color : COLOR0; }`). Both `NVIDIA GeForce RTX 4060 Ti` and `llvmpipe` reported `mesh_shader=true` and produced `4096/4096` exact RGBA8 pixels (`quadrants=[1024, 1024, 1024, 1024]`). Capability-gated cleanly on adapters lacking `VK_EXT_mesh_shader`.
2. **`entry724_vrs_mid_pass_switch_1x1_vs_2x2_gpu_e2e`:** Inside a single `SetRenderTargets` render pass on a `64x64` `R8G8B8A8_UNORM` target, rendered a high-frequency 1-pixel checkerboard to the left half (`x in 0..32`) at `1x1` shading rate, then dynamically switched `SetShadingRate` mid-pass to `2x2` and rendered the right half (`x in 32..64`) without ending the render pass. On `NVIDIA GeForce RTX 4060 Ti` (`vrs=true`), verified `1024/1024` horizontal and vertical transitions on the left `1x1` half and `0` intra-block transitions across all `512/512` uniform `2x2` coarse blocks on the right half. On `llvmpipe` (`vrs=false`), verified clean `1x1` fallback rendering across both halves (`left=(1024,1024)`, `right=(1024,1024)`) with zero errors.
3. **`entry724_placed_heap_aliasing_roundtrip_gpu_e2e`:** Allocated a single 64 KiB device-local GPU heap (`create_heap`) and placed two different textures at the same heap offset `0`: Texture A (`64x64` `R8G8B8A8_UNORM`) and Texture B (`32x32` `R32G32B32A32_FLOAT`). In a single command batch, rendered and read back Texture A (`4096/4096` exact RGBA8 pixels), issued `AliasingBarrier(A -> B)`, cleared + rendered + read back Texture B (`1024/1024` exact HDR RGBA32F pixels), then issued `AliasingBarrier(B -> A)`, cleared + rendered a new pattern into Texture A, and verified `4096/4096` exact RGBA8 pixels on both adapters.
4. **Zero-Leak Teardown:** Every test destroyed all resources (and the placed heap in test 3) and asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry724_mesh_shader_vrs_and_placed_aliasing.rs`
- `docs/devlog/entries/0724_m14_rhi_mesh_shader_vrs_and_placed_aliasing.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry724_mesh_shader_multi_workgroup_per_primitive_gpu_e2e` | PASS (`exact=4096/4096`, `quadrants=[1024,1024,1024,1024]`) | PASS (`exact=4096/4096`, `quadrants=[1024,1024,1024,1024]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry724_vrs_mid_pass_switch_1x1_vs_2x2_gpu_e2e` | PASS (`vrs=true`, `left_1x1=(1024,1024)`, `right_2x2=(0,0)`, `512` uniform `2x2` blocks) | PASS (`vrs=false`, clean `1x1` fallback `left=(1024,1024)`, `right=(1024,1024)`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry724_placed_heap_aliasing_roundtrip_gpu_e2e` | PASS (`phase1_A=4096/4096`, `phase2_B=1024/1024`, `phase3_A=4096/4096`) | PASS (`phase1_A=4096/4096`, `phase2_B=1024/1024`, `phase3_A=4096/4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (1m 06s).
  - `cargo test -p al-rhi --test entry724_mesh_shader_vrs_and_placed_aliasing -- --nocapture --test-threads=1`: 3 passed, 0 failed (1.33s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry724_mesh_shader_vrs_and_placed_aliasing -- --nocapture --test-threads=1`: 3 passed, 0 failed (0.15s).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (1m 05s).
  - `cargo run -p xtask -- policy`: `PASS (1360 files scanned under /mnt/d/AnotherLayer-wt-724)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-724)`.
