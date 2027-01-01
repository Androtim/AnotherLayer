# Entry #902: M14 `al-rhi` Dual-Adapter Enhanced Barriers Subresource Mip Flip + `CopyBufferRegion` Staging Ring, HDR `R11G11B10_FLOAT` + `R16G16B16A16_FLOAT` Dynamic `OMSetBlendFactor`, Atomic Stream-Compaction Indirect `Dispatch`, and Multi-Topology Depth-Bias Decal Render Pass E2E

**Date:** 2027-01-01
**Branch:** `feat/entry902-m14-gpu-enhanced-barriers-hdr-compact-topo`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry902_enhanced_barriers_hdr_compact_topo_dual_adapter.rs` verifying four end-to-end D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Enhanced Barriers Subresource Mip Flip + `CopyBufferRegion` Staging Ring (`entry902_enhanced_barriers_mip_chain_copy_ring_dual_adapter`):**
   - Drives a 3-mip render-to-texture chain on a single `32x32` `R8G8B8A8_UNORM` 3-mip texture (`mip 0 RTV -> SRV -> mip 1 RTV -> SRV -> mip 2 RTV`) using `D3d12ExecCommand::EnhancedBarriers` (`D3d12ExecEnhancedBarrier::Texture` with explicit per-mip subresource ranges `[mip, 1, 0, 1, 0, 1]` and `D3d12ExecEnhancedBarrier::Buffer`).
   - Uploads three 256-byte-aligned constant-buffer parameter records from a staging ring via multi-offset `CopyBufferRegion` (`0`, `256`, `512`) into a device-local CBV ring buffer synchronized by Enhanced Buffer Barriers.
   - Verifies exact pixel parity (`max_diff=0` LSB across `32x32` mip 0, `16x16` mip 1, and `8x8` mip 2) against the CPU averaged and tinted reference, plus zero-leak teardown.

2. **HDR Floating-Point Blending + Dynamic `OMSetBlendFactor` (`entry902_hdr_float_dynamic_blend_factor_dual_adapter`):**
   - Binds both `R11G11B10_FLOAT` (MRT 0) and `R16G16B16A16_FLOAT` (MRT 1) `32x32` RTVs configured with `D3D12_BLEND_BLEND_FACTOR` and `D3D12_BLEND_INV_BLEND_FACTOR`.
   - Clears both targets to HDR base values (`> 1.0`) and runs three overlapping scissored draws inside one render pass with mid-command-list dynamic `SetBlendFactor` updates.
   - Decodes packed `R11G11B10_FLOAT` and IEEE-754 `f16` `R16G16B16A16_FLOAT` readbacks and verifies all 1024 pixels across all three blend stages (`max_err_r11g11b10=0.000000`, `max_err_rgba16f=0.000000`), plus zero-leak teardown.

3. **Two-Pass GPU Stream Compaction + Indirect `Dispatch` (`entry902_atomic_stream_compaction_indirect_dispatch_dual_adapter`):**
   - Compute Pass 1 filters 256 structured inputs via UAV `InterlockedAdd` counter into a compacted output buffer (`120` surviving elements) and writes `D3D12_DISPATCH_ARGUMENTS` (`(ceil(120/64), 1, 1) = (2, 1, 1)`) into a device-local indirect arguments buffer.
   - Compute Pass 2 executes via `ExecuteIndirect` (`[D3d12ExecIndirectArg::Dispatch]`) to transform only surviving elements (`tid.x < count`).
   - Verifies exact `count=120`, `args=[2, 1, 1]`, order-independent multiset and checksum parity (`sum=327300`, `xor=0x00004bc8`), strictly zeroed tail slots (`136/136` untouched), and zero-leak teardown.

4. **Multi-Topology Single Render Pass + Depth-Bias Coplanar Decal (`entry902_multi_topology_depth_bias_decal_dual_adapter`):**
   - Switches across four graphics PSOs inside a single `64x64` render pass (`R8G8B8A8_UNORM` + `D32_FLOAT`):
     - `TRIANGLELIST` sloped solid base plane (`depth_bias = 0`),
     - `TRIANGLELIST` coplanar decal (`depth_bias = -100`, `slope_scaled_depth_bias = -2.0`) defeating Z-fighting cleanly under `LESS` depth testing,
     - `LINELIST` crisp axis-aligned border lines,
     - `POINTLIST` four corner markers.
   - Verifies `base=1728`, `decal=576` (`0` Z-fighting), `lines=192`, `points=4/4`, background pixels, and zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry902_enhanced_barriers_hdr_compact_topo_dual_adapter.rs`
- `docs/devlog/entries/0902_m14_rhi_enhanced_barriers_hdr_compact_topo_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry902_enhanced_barriers_mip_chain_copy_ring_dual_adapter` | PASS (`m0 max_diff=0, m1 max_diff=0, m2 max_diff=0`) | PASS (`m0 max_diff=0, m1 max_diff=0, m2 max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry902_hdr_float_dynamic_blend_factor_dual_adapter` | PASS (`pixels=1024/1024, max_err_r11g11b10=0.000000, max_err_rgba16f=0.000000`) | PASS (`pixels=1024/1024, max_err_r11g11b10=0.000000, max_err_rgba16f=0.000000`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry902_atomic_stream_compaction_indirect_dispatch_dual_adapter` | PASS (`count=120, args=[2, 1, 1], sum=327300, xor=0x00004bc8, zero_tail=136/136`) | PASS (`count=120, args=[2, 1, 1], sum=327300, xor=0x00004bc8, zero_tail=136/136`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry902_multi_topology_depth_bias_decal_dual_adapter` | PASS (`base=1728, decal=576 (0 Z-fighting), lines=192, points=4/4`) | PASS (`base=1728, decal=576 (0 Z-fighting), lines=192, points=4/4`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry902_enhanced_barriers_hdr_compact_topo_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`1.12s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry902_enhanced_barriers_hdr_compact_topo_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.78s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
