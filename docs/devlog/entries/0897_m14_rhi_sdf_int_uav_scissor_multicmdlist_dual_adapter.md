# Entry #897: M14 `al-rhi` Dual-Adapter Compute SDF Soft Shadows & AO, `R16G16B16A16_UINT`/`R8G8B8A8_SINT` Integer UAV RMW, Dynamic Scissor-Rect Clipping across 4 Passes, and 4-CommandList Single `ExecuteCommandLists` Batch E2E

**Date:** 2027-01-01
**Branch:** `entry897-m14-rhi-sdf-int-uav-scissor-multicmdlist-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry897_sdf_int_uav_scissor_multicmdlist_dual_adapter.rs` verifying four real-world D3D12-on-Vulkan GPU pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Compute Sphere-Traced SDF Scene (`entry897_compute_sdf_soft_shadows_ao_dual_adapter`):**
   - Runs a `64x64` `cs_6_0` compute sphere-tracer evaluating an analytical sphere over a checkerboard plane, computing 6-tap finite-difference surface normals, a 24-step secondary soft-shadow march, and 4-step SDF ambient occlusion.
   - Verifies exact `4096/4096` pixel parity (`max_err=1 LSB`, `0` mismatches) against a pure-Rust CPU reference raymarcher on both adapters, confirms active soft-shadow (`194` pixels) and AO (`136` pixels) darkening coverage, and verifies zero-leak teardown.

2. **Signed & Unsigned Integer Texture UAV Read-Modify-Write (`entry897_int_uav_rmw_uint16_sint8_dual_adapter`):**
   - Uploads deterministic `32x32` integer textures in `R16G16B16A16_UINT` (`DXGI_FORMAT=12`) and `R8G8B8A8_SINT` (`DXGI_FORMAT=32`, covering negative `i8` channels across `-128..=127`).
   - Dispatches a `cs_6_0` compute shader performing in-place bitwise XOR, bit-shifts, arithmetic right shifts, and signed `[-128, 127]` clamping RMW on both storage images simultaneously (`RWTexture2D<uint4>` + `RWTexture2D<int4>`).
   - Verifies bit-exact `1024/1024` texel parity (`0` mismatches across all `4096` `u16` channels and all `4096` `i8` channels, with `2177` negative `i8` input channels and `2318` negative `i8` output channels) + zero-leak teardown.

3. **Dynamic Scissor-Rect Clipping (`RSSetScissorRects`) across 4 Passes (`entry897_dynamic_scissor_rect_clipping_4pass_dual_adapter`):**
   - Clears a `64x64` `R8G8B8A8_UNORM` RTV and issues 4 overlapping full-screen solid-color draws within a single render pass, changing only `SetScissors` (three nested concentric frames plus one offset overlapping quadrant) and the 256-byte CBV offset between draws.
   - Verifies exact `4096/4096` (`0 LSB`) pixel parity and explicit 1-pixel boundary transitions along every scissor edge + zero-leak teardown.

4. **4-CommandList Single `ExecuteCommandLists` Batch Execution (`entry897_four_command_list_single_execute_batch_dual_adapter`):**
   - Records 4 separate D3D12 command lists (List 0: clear target RTV to sentinel magenta + upload `64x64` source texture; List 1: compute shader fills left half `x < 32` via storage UAV; List 2: graphics pass draws right half `x >= 32` clipped via scissor sampling source SRV + point sampler; List 3: transition target to `COPY_SOURCE` and copy to readback buffer).
   - Submits all 4 lists in a single `execute_command_lists(&[&cl0, &cl1, &cl2, &cl3])` call, verifying strict sequential cross-list ordering (`2048/2048` compute left half + `2048/2048` graphics right half = `4096/4096` exact `0 LSB` pixels) and zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry897_sdf_int_uav_scissor_multicmdlist_dual_adapter.rs`
- `docs/devlog/entries/0897_m14_rhi_sdf_int_uav_scissor_multicmdlist_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry897_compute_sdf_soft_shadows_ao_dual_adapter` | PASS (`pixels=4096/4096, max_err=1 LSB, shadow_px=194, ao_px=136`) | PASS (`pixels=4096/4096, max_err=1 LSB, shadow_px=194, ao_px=136`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry897_int_uav_rmw_uint16_sint8_dual_adapter` | PASS (`u16_exact=1024/1024, s8_exact=1024/1024, neg_i8_in=2177, neg_i8_out=2318`) | PASS (`u16_exact=1024/1024, s8_exact=1024/1024, neg_i8_in=2177, neg_i8_out=2318`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry897_dynamic_scissor_rect_clipping_4pass_dual_adapter` | PASS (`exact=4096/4096 pixels across 4 dynamic scissor passes`) | PASS (`exact=4096/4096 pixels across 4 dynamic scissor passes`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry897_four_command_list_single_execute_batch_dual_adapter` | PASS (`left_compute=2048/2048, right_graphics=2048/2048, total_exact=4096/4096`) | PASS (`left_compute=2048/2048, right_graphics=2048/2048, total_exact=4096/4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry897_sdf_int_uav_scissor_multicmdlist_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.91s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry897_sdf_int_uav_scissor_multicmdlist_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.39s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-897`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-897`: passed.
