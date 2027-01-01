# Entry #867: M14 `al-rhi` Dual-Adapter Placed-Heap Aliasing, GPU Predication Barrier Fix, Depth-Bounds + Two-Sided Stencil, and Multi-Viewport/Scissor Array

**Date:** 2027-01-01
**Branch:** `entry867-m14-rhi-placed-alias-predication-stencil-multivp-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry867_placed_alias_predication_stencil_multivp_dual_adapter.rs` verifying four D3D12-on-Vulkan rendering pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), and fixed a real Vulkan multi-reader buffer memory-visibility bug discovered on RTX 4060 Ti:

1. **Bug Fix in `d3d12_vk_exec` Buffer Barrier Visibility Tracking (`crates/al-rhi/src/d3d12_vk_exec/{barriers,memory,submit,descriptors,rt}.rs`):**
   - **Root Cause:** When a GPU shader wrote a buffer (setting `pending_write_stage2` / `pending_write_access2`) and a first read-only barrier or consumer ran (for example `UAV -> COPY_SOURCE` for a readback copy), both `queue_legacy_barrier_into_batch` and `queue_buffer_hazard_into_batch` cleared `pending_write_stage2` and `pending_write_access2` to `0`. When a second reader in a different Vulkan hardware domain followed without an intervening write (such as `COPY_SOURCE -> PREDICATION` / `VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT`), both functions saw `pending_write_stage2 == 0` and emitted zero barriers. On physical RTX 4060 Ti hardware, the front-end command processor then read stale `0` from the predicate buffer even though the transfer readback saw `1`.
   - **Fix:** Added `visible_read_stage2` and `visible_read_access2` to `GpuBufferRes`. Read-only barriers now keep `pending_write_stage2` / `pending_write_access2` intact for the current write epoch while accumulating the stage/access bits already made visible. Subsequent readers in uncovered domains emit the required visibility barrier, while repeated reads in already-covered domains remain a zero-barrier no-op. Any write or write-target barrier resets `visible_read_stage2` and `visible_read_access2` to `0`.

2. **Placed-Heap Resource Aliasing + Aliasing Barriers + Teardown Order (`entry867_placed_heap_aliasing_barriers_and_teardown_order_dual_adapter`):**
   - Allocates one device-local placed `Heap` (`1 MiB`) and binds three overlapping transient resources at heap offset `0`: `RES_A` (`64x64` `R8G8B8A8_UNORM` RT), `RES_B` (`64*64*4` byte `RWStructuredBuffer<uint>`), and `RES_C` (`64x64` `R8G8B8A8_UNORM` RT).
   - Renders Pattern A into `RES_A`, consumes `RES_A` via pixel-shader SRV into non-aliased `TEX_OUT_A`, emits `AliasingBarrier(RES_A -> RES_B)`, computes deterministic per-pixel hashes into `RES_B`, emits `AliasingBarrier(RES_B -> RES_C)`, clears and renders Pattern C into `RES_C`, and verifies `4096/4096` parity across all three readbacks (`diff_a_vs_c=4096`).
   - Exercises both `D3d12VkExecutor` teardown orders: destroying a heap with a still-bound placed resource (`RES_C`), and destroying a placed buffer before its backing heap, asserting `materialized_ids == (0, 0)` and strict zero-leak teardown.

3. **GPU Conditional Rendering / Predication (`entry867_gpu_predication_equal_and_not_equal_zero_dual_adapter`):**
   - A `cs_5_0` compute shader writes zero (`slot 0`, offset `0`) and non-zero (`slot 1`, offset `8`) 64-bit predicate values on the GPU.
   - Executes four quadrant draws covering both `D3D12_PREDICATION_OP_EQUAL_ZERO` (`0`) and `D3D12_PREDICATION_OP_NOT_EQUAL_ZERO` (`1`) across zero and non-zero predicates, then clears predication (`buffer_res_id = 0`) and draws an unconditional center marker.
   - Verifies predicate buffer readback (`[0, 0, 1, 0]`), exact `4096/4096` pixel parity (`bg=1920, green=960, blue=960, yellow=256`), and strict zero-leak teardown on both adapters.

4. **Depth-Bounds Testing + Two-Sided Stencil Masking (`entry867_depth_bounds_and_two_sided_stencil_masking_dual_adapter`):**
   - Renders a 3-terrace depth pre-pass (`z = 0.20, 0.50, 0.80`) into `D32_FLOAT_S8X24_UINT`.
   - Draws overlapping front-facing (CW) and back-facing (CCW) quads with two-sided stencil ops (`FrontFace` `INCR_SAT`, `BackFace` `DECR_SAT`, `KEEP` on fail/depth-fail), proving saturation clamping at `0`.
   - Shades stencil values `0`, `1`, and `2` via `SetStencilRef` + front `EQUAL` (`back = NEVER`), overlays a back-facing `8x8` strip via front `NEVER` + back `EQUAL` (`ref = 2`), and overlays a full-height stripe gated by `SetDepthBounds { min: 0.40, max: 0.60 }` (capability-gated on `supports_depth_bounds()`).
   - Verifies exact `4096/4096` pixel parity (`s0=2160, s1=896, s2=736, back=64, db=240`) and strict zero-leak teardown on both adapters.

5. **Multi-Viewport & Multi-Scissor Array (`entry867_multi_viewport_and_scissor_array_dual_adapter`):**
   - Configures four `32x32` quadrant viewports and four independent asymmetric scissor rectangles in one render pass, routing four quads in a single draw call via a `gs_5_0` geometry shader writing `SV_ViewportArrayIndex`.
   - Verifies both viewport transform boundaries and scissor clip edges across all `4096/4096` pixels (`vp0=672, vp1=616, vp2=576, vp3=576, bg=1656`) and strict zero-leak teardown on both adapters.

## Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/barriers.rs`
- `crates/al-rhi/src/d3d12_vk_exec/descriptors.rs`
- `crates/al-rhi/src/d3d12_vk_exec/memory.rs`
- `crates/al-rhi/src/d3d12_vk_exec/rt.rs`
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs`
- `crates/al-rhi/tests/entry867_placed_alias_predication_stencil_multivp_dual_adapter.rs`
- `docs/devlog/entries/0867_m14_rhi_placed_alias_predication_stencil_multivp_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry867_placed_heap_aliasing_barriers_and_teardown_order_dual_adapter` | PASS (`out_a=4096/4096, buf_b=4096/4096, res_c=4096/4096, diff_a_vs_c=4096`) | PASS (`out_a=4096/4096, buf_b=4096/4096, res_c=4096/4096, diff_a_vs_c=4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry867_gpu_predication_equal_and_not_equal_zero_dual_adapter` | PASS (`pixels=4096/4096 (bg=1920 green=960 blue=960 yellow=256)`) | PASS (`pixels=4096/4096 (bg=1920 green=960 blue=960 yellow=256)`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry867_depth_bounds_and_two_sided_stencil_masking_dual_adapter` | PASS (`pixels=4096/4096, depth_bounds=true, regions=(s0=2160, s1=896, s2=736, back=64, db=240)`) | PASS (`pixels=4096/4096, depth_bounds=true, regions=(s0=2160, s1=896, s2=736, back=64, db=240)`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry867_multi_viewport_and_scissor_array_dual_adapter` | PASS (`pixels=4096/4096 (vp0=672 vp1=616 vp2=576 vp3=576 bg=1656)`) | PASS (`pixels=4096/4096 (vp0=672 vp1=616 vp2=576 vp3=576 bg=1656)`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --lib barriers -j 3`: 30 passed, 0 failed (`0.38s`).
  - `cargo test -p al-rhi --test entry867_placed_alias_predication_stencil_multivp_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.59s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry867_placed_alias_predication_stencil_multivp_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.38s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-867`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-867`: passed.
