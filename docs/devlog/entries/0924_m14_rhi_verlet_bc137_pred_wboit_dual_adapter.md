# Entry #924: M14 `al-rhi` Dual-Adapter Compute Verlet Particle Physics -> Dynamic VB Draw, BC1/BC3/BC7 Compressed + `SampleGrad` Material Quad, Compute-Driven `SetPredication`, and Weighted-Blended OIT 2-MRT Composite E2E

**Date:** 2027-01-01
**Branch:** `feat/entry924-m14-gpu-verlet-bc137-pred-wboit`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry924_verlet_bc137_pred_wboit_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Compute Verlet Particle Physics -> Dynamic VB Draw (`entry924_compute_verlet_particles_vb_draw_dual_adapter`):**
   - Runs 4 sequential compute Verlet integration passes updating 4 particles under gravity (`-2.0`, `dt = 0.25`) and floor collision bounce (`y >= -0.80`, restitution `0.75`), generating 24 dynamic quad vertices into an `RWByteAddressBuffer`.
   - Issues an explicit `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER` barrier on the dynamic vertex buffer and binds it directly in a graphics pass (`SetVertexBuffers`).
   - Readback verifies exact simulated particle coordinates (`<= 1e-5`), floor-bounce counts (particle 1 bounced upward to `y = -0.5937`; particle 2 clamped at `y = -0.8000` after 3 bounces), and rendered pixel colors at each particle's final screen position on both adapters, plus strict zero-leak teardown.

2. **BC1 / BC3 / BC7 Compressed + Explicit `SampleGrad` Material Quad (`entry924_bc1_bc3_bc7_sample_grad_quad_dual_adapter`):**
   - Uploads valid pre-encoded `BC1_UNORM` (2-color block-indexed magenta/green), `BC3_UNORM` (cyan RGB with 4-step horizontal alpha gradient `64, 128, 192, 255`), and `BC7_UNORM` (Mode 6 exact 8-bit orange `(255, 129, 1, 255)`) textures alongside an uncompressed `R8G8B8A8_UNORM` reference texture.
   - Renders 4 quadrants into a `64x64` RTV using explicit `Texture2D::SampleGrad` derivatives.
   - Readback verifies all `4096/4096` pixels across all 4 quadrants, including exact decoded BC1 block indices, BC3 alpha ramp, and BC7 Mode 6 endpoints on both adapters, plus strict zero-leak teardown.

3. **Compute-Driven `SetPredication` (`EQUAL_ZERO` / `NOT_EQUAL_ZERO`) (`entry924_compute_set_predication_dual_adapter`):**
   - Compute shader writes 64-bit predicates into a GPU buffer: non-zero (`1`) at offset 0 and zero (`0`) at offset 8.
   - Issues an explicit `UNORDERED_ACCESS -> PREDICATION` barrier, then draws 4 quadrant objects exercising both D3D12 predication ops (`VK_EXT_conditional_rendering`):
     - Object A (`EQUAL_ZERO` @ 0, value `1`): draws
     - Object B (`EQUAL_ZERO` @ 8, value `0`): skipped
     - Object C (`NOT_EQUAL_ZERO` @ 8, value `0`): draws
     - Object D (`NOT_EQUAL_ZERO` @ 0, value `1`): skipped
   - Readback verifies all `4096/4096` pixels confirm Objects A and C drew while Objects B and D were completely skipped on both adapters, plus strict zero-leak teardown.

4. **Weighted-Blended Order-Independent Transparency (WBOIT) 2-MRT Composite (`entry924_wboit_2mrt_order_independent_dual_adapter`):**
   - Pass 1 draws 3 overlapping translucent quads (R, G, B; depth-test ON, depth-write OFF) into `RT0` (`R16G16B16A16_FLOAT`, additive `ONE, ONE` blend) and `RT1` (`R8_UNORM`, multiplicative `ZERO, INV_SRC_COLOR` blend).
   - Pass 2 composites `Accum.rgb / max(Accum.a, 1e-4)` over background via `Reveal`.
   - Runs both forward (`R -> G -> B`) and reversed (`B -> G -> R`) draw orders and verifies all `4096/4096` pixels match identically (`max_fwd_vs_rev_diff=0`, `max_ref_diff=1` against the analytical CPU reference) on both adapters, plus strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry924_verlet_bc137_pred_wboit_dual_adapter.rs`
- `docs/devlog/entries/0924_m14_rhi_verlet_bc137_pred_wboit_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry924_compute_verlet_particles_vb_draw_dual_adapter` | PASS (`4 Verlet steps, p1 bounced y=-0.5937, p2 clamped y=-0.8000 after 3 bounces`) | PASS (`4 Verlet steps, p1 bounced y=-0.5937, p2 clamped y=-0.8000 after 3 bounces`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry924_bc1_bc3_bc7_sample_grad_quad_dual_adapter` | PASS (`4096/4096 pixels: Ref + BC1 2-tone + BC3 alpha 64/128/192/255 + BC7 Mode 6 via SampleGrad`) | PASS (`4096/4096 pixels: Ref + BC1 2-tone + BC3 alpha 64/128/192/255 + BC7 Mode 6 via SampleGrad`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry924_compute_set_predication_dual_adapter` | PASS (`cond_render=true; A & C drew, B & D skipped cleanly`) | PASS (`cond_render=true; A & C drew, B & D skipped cleanly`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry924_wboit_2mrt_order_independent_dual_adapter` | PASS (`4096/4096 pixels, max_fwd_vs_rev_diff=0, max_ref_diff=1, center=[160,79,42,255]`) | PASS (`4096/4096 pixels, max_fwd_vs_rev_diff=0, max_ref_diff=1, center=[161,80,42,255]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry924_verlet_bc137_pred_wboit_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`1.08s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry924_verlet_bc137_pred_wboit_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.49s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
