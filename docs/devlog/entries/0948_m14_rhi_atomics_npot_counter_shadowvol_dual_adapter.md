# Entry #948: M14 `al-rhi` Dual-Adapter Signed 32-bit Atomics (`RWTexture2D<int>` + `RWByteAddressBuffer`), Odd NPOT (`137x89`) HDR `RGBA16F` Mip Chain + Sub-Rect Blit, `AppendStructuredBuffer` Counter + `CopyStructureCount` -> `ExecuteIndirect`, and Carmack's Reverse Shadow Volumes E2E

**Date:** 2027-01-01
**Branch:** `feat/entry948-m14-gpu-atomics-npot-counter-shadowvol`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry948_atomics_npot_counter_shadowvol_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test.

While implementing Test 1, live GPU execution caught and fixed a real bug in `al-shader`:

- **Bug Fix (`crates/al-shader/src/hlsl/intrinsics.rs`):** `RWByteAddressBuffer.InterlockedMin` and `InterlockedMax` hardcoded `Ty::Scalar(ScalarTy::Uint)` for 32-bit calls instead of preserving `ScalarTy::Int` when the value operand is a signed 32-bit `int` (the 64-bit path already preserved `Int64`/`Uint64`). This caused signed `int` min/max calls on `RWByteAddressBuffer` to emit `OP_ATOMIC_UMIN`/`OP_ATOMIC_UMAX` instead of `OP_ATOMIC_IMIN`/`OP_ATOMIC_IMAX`, misordering negative values above positive values. Preserving `ScalarTy::Int | ScalarTy::Uint` from `inferred_rhs` fixed signed 32-bit `InterlockedMin`/`InterlockedMax` on both adapters.

### End-to-End Tests

1. **Signed 32-bit Integer Atomics on `RWTexture2D<int>` (`R32_SINT`) + `RWByteAddressBuffer` (`entry948_signed_i32_atomics_rwtex2d_rawbuf_dual_adapter`):**
   - Compute Pass 1 initializes 4 tile slots in a `4x4` `R32_SINT` `RWTexture2D<int>` and a matching `RWByteAddressBuffer` (`i32::MAX` for min, `i32::MIN` for max, `0` for sum, `-999999` sentinel for CAS) plus a CAS-winner counter buffer.
   - Compute Pass 2 dispatches `4x1x1` threadgroups (`[numthreads(64, 1, 1)]`, 256 threads total) executing `InterlockedMin`, `InterlockedMax`, `InterlockedAdd`, and `InterlockedCompareExchange` with mixed negative and positive signed 32-bit integers on both `RWTexture2D<int>` and `RWByteAddressBuffer`.
   - Readback verifies exact per-tile signed min (`-116, -137, -158, -179`), signed max (`73, 115, 157, 199`), signed sum (`-1376, -704, -32, 640`), valid negative CAS winner value, strictly `1` CAS winner per tile on both targets, and strict zero-leak teardown.

2. **Odd Non-Power-of-Two (`137x89`) HDR `R16G16B16A16_FLOAT` Render Target + Mipped Downsample/Upsample Chain + Sub-Rect `CopyTextureRegion` Blit (`entry948_npot_hdr_rgba16f_mip_chain_subrect_blit_dual_adapter`):**
   - Renders an analytical HDR pattern (values up to `3.736`) into an odd-dimension `137x89` `DXGI_FORMAT_R16G16B16A16_FLOAT` 3-mip texture (`137x89`, `68x44`, `34x22`).
   - Downsamples `137x89 -> 68x44 -> 34x22` via graphics passes, copies mip 1 and mip 2 into the 3-mip chain, then upsamples `34x22 -> 68x44 -> 137x89` via `SampleLevel`.
   - Copies a non-aligned sub-rect `(19, 13, 73x47)` via `CopyTextureToTextureRegion` into a `73x47` `RGBA16F` destination texture.
   - Readback verifies 256-byte row-pitch alignment (`1280`, `768`, `512`, `768`), tight FP16 HDR accuracy across all mips and upsampled output, bit-exact `u16` match for all `3431/3431` sub-rect pixels, and strict zero-leak teardown.

3. **GPU Append/Consume Counter + `CopyStructureCount` -> `ExecuteIndirect` Pipeline (`entry948_append_counter_copy_structure_count_execute_indirect_dual_adapter`):**
   - Compute Pass filters an `8x8` candidate grid (64 cells) and atomically appends only the 22 surviving elements into an `AppendStructuredBuffer<Survivor>` UAV backed by a structured buffer and a dedicated UAV counter buffer.
   - Copies the 4-byte GPU counter into `InstanceCount` (offset 4) of a `D3D12_DRAW_ARGUMENTS` buffer via `CopyBufferRegion` (matching D3D12 `CopyStructureCount` semantics).
   - Graphics Pass renders ONLY the surviving items via `DrawIndirect` into a `64x64` `R8G8B8A8_UNORM` render target.
   - Readback verifies exact counter (`22`), indirect draw arguments (`[6, 22, 0, 0]`), exact pixel output (`792` survivor pixels, `3304` untouched background pixels, `0` mismatches), and strict zero-leak teardown.

4. **Depth-Fail Two-Sided Stencil Shadow Volumes (Carmack's Reverse) + Fullscreen Shadow-Mask Composite (`entry948_carmacks_reverse_stencil_shadow_volume_dual_adapter`):**
   - Pass 1 renders a floor (`z = 0.70`) and an elevated occluder (`z = 0.30`) into `64x64` `R8G8B8A8_UNORM` + `D24_UNORM_S8_UINT` (with automatic `D32_FLOAT_S8_UINT` fallback).
   - Pass 2 renders a closed shadow-volume hexahedron extruded along the light direction in a single two-sided stencil pass (`cull_mode = NONE`, `depth_write = false`, `write_mask = 0`, `back_stencil.depth_fail_op = INCR_SAT`, `front_stencil.depth_fail_op = DECR_SAT`).
   - Pass 3 runs a stencil-tested (`NOT_EQUAL 0`) fullscreen alpha-darkening composite pass.
   - Readback confirms unshadowed occluder (`196/196`), darkened shadowed floor (`132/132`), lit floor (`3548/3548`), `0` interior mismatches on both adapters, and strict zero-leak teardown.

## Files Changed

- `crates/al-shader/src/hlsl/intrinsics.rs`
- `crates/al-rhi/tests/entry948_atomics_npot_counter_shadowvol_dual_adapter.rs`
- `docs/devlog/entries/0948_m14_rhi_atomics_npot_counter_shadowvol_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry948_signed_i32_atomics_rwtex2d_rawbuf_dual_adapter` | PASS (`4/4` tiles exact signed `min/max/sum` on `RWTexture2D<int>` + `RWByteAddressBuffer`, `wins=1` on all tiles) | PASS (`4/4` tiles exact signed `min/max/sum` on `RWTexture2D<int>` + `RWByteAddressBuffer`, `wins=1` on all tiles) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry948_npot_hdr_rgba16f_mip_chain_subrect_blit_dual_adapter` | PASS (`max_hdr=3.736`, `max_err=(mip0=0.0019, mip1=0.0025, mip2=0.0022, up0=0.0019)`, `subrect_bitexact=3431/3431`) | PASS (`max_hdr=3.736`, `max_err=(mip0=0.0019, mip1=0.0034, mip2=0.0037, up0=0.0064)`, `subrect_bitexact=3431/3431`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry948_append_counter_copy_structure_count_execute_indirect_dual_adapter` | PASS (`counter=22`, `ind_args=[6, 22, 0, 0]`, `survivor_px=792`, `bg_px=3304`, `mismatches=0`) | PASS (`counter=22`, `ind_args=[6, 22, 0, 0]`, `survivor_px=792`, `bg_px=3304`, `mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry948_carmacks_reverse_stencil_shadow_volume_dual_adapter` | PASS (`occ_ok=196`, `shadow_ok=132`, `lit_ok=3548`, `interior_mismatches=0`) | PASS (`occ_ok=196`, `shadow_ok=132`, `lit_ok=3548`, `interior_mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry948_atomics_npot_counter_shadowvol_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.82s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry948_atomics_npot_counter_shadowvol_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`6.41s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
