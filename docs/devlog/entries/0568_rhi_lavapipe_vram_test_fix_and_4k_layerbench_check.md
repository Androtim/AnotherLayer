# Entry 0568: `al-rhi` Lavapipe VRAM Test Fix and Full 5-Preset 4K `LayerBench v0.4.1` Milestone Check

Date: 2026-12-22
Branch: `entry568-rhi-lavapipe-vram-test-fix-and-4k-layerbench-check` (base `3876d78`)

## Summary

Fixed the WSL Mesa Lavapipe failure in `d3d12_vk_exec::memory::tests::resolution_switch_dedicated_rt_cycles_reclaim_vram_without_growth_or_budget_collapse` without weakening discrete-GPU RTX 4060 Ti leak checks, and ran the full 5-preset 4K `LayerBench v0.4.1` regression check plus `1440p --traversal` streaming passes after Entries #551-#567 and PRs #92/#93.

Key results:
1. **Zero real memory leak in `D3d12VkExecutor`:** On WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`, `is_discrete=false`), diagnostic checks after teardown confirmed `tracked_allocated_bytes() == 0`, `active_slab_count() == 0`, `resident_slab_bytes() == 0`, `pending_retire_count() == 0`, `recycled_slab_count() == 0`, `pending_res_destroys.is_empty()`, and `res_allocated_bytes.is_empty()`. The failure came from `llvmpipe` reporting shared host RAM (~26 GiB heap) through `VK_EXT_memory_budget`, where glibc/allocator retention fluctuated between runs (`113.8 MiB` and `132.1 MiB` residual).
2. **Tighter executor leak checks + intact discrete-GPU assertions:** Added all five zero-leak executor/slab assertions unconditionally on every adapter, kept the in-loop budget-collapse check active on every adapter, and scoped the driver-reported `VK_EXT_memory_budget` growth (`<= 128 MiB`) and residual (`<= 64 MiB`) checks to discrete GPUs (`is_discrete == true`).
3. **100% pass on both adapters:** Full `cargo test -p al-rhi --lib` passed with `0 failed` on both Windows RTX 4060 Ti (`302 passed; 0 failed`) and WSL Mesa Lavapipe (`356 passed; 0 failed; 1 ignored`).
4. **Full 5-preset 4K `LayerBench v0.4.1` milestone check (RTX 4060 Ti):** All five 4K presets passed **9/9 Suites | 102/102 Checks** with exact SSIM parity (`0.9819`, `0.9415`, `0.2096`, `0.2051`, `0.2097`), `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and `corrupt_evictions=0`. The 4K `Heavy RT Full` PNG matched Entry #550 and Entry #519 byte-for-byte (`c158f2b9bc824b01c2a79d0c0261b6ac668b5b20384f8098f81d55a3cee3ef94`).

## 1. Root Cause and Fix (`crates/al-rhi/src/d3d12_vk_exec/memory.rs`)

Reproducing `resolution_switch_dedicated_rt_cycles_reclaim_vram_without_growth_or_budget_collapse` on WSL Mesa Lavapipe failed at the final `residual <= 64 MiB` check:
- Run 1: `residual VRAM after full teardown exceeded tolerance: 132128768 bytes`
- Run 2 (with diagnostics): `residual VRAM after full teardown exceeded tolerance: 113782784 bytes`
- Diagnostic snapshot after full teardown:
  - `device='llvmpipe (LLVM 21.1.8, 256 bits)' is_discrete=false`
  - `tracked=0 active_slabs=0 resident_slab_bytes=0 pending_retire=0 recycled_slabs=0 pending_res_destroys=0 res_alloc_len=0`
  - `base=(1748385792, 27312201728) cycle1_peak=1796034560 cycle4_peak=1862168576 after=(1862168576, 27312201728)`

On `llvmpipe`, there is no dedicated VRAM heap; `VK_EXT_memory_budget` tracks shared host RAM, so allocator caches retain freed pages after `vkFreeMemory`.

In `crates/al-rhi/src/d3d12_vk_exec/memory.rs`:
- Added unconditional assertions on all adapters after teardown:
  - `exec.tracked_allocated_bytes() == 0`
  - `exec.slab_pool.active_slab_count() == 0`
  - `exec.slab_pool.resident_slab_bytes() == 0`
  - `exec.slab_pool.pending_retire_count() == 0`
  - `exec.slab_pool.recycled_slab_count() == 0`
- Kept the in-loop `reported_budget >= snap.used_bytes` check active on all adapters.
- Guarded only the driver-reported `growth <= 128 MiB` and `residual <= 64 MiB` assertions behind `exec.vulkan_device().adapter_info().is_discrete` so discrete GPUs (such as the RTX 4060 Ti) keep the exact same strict VRAM leak checks.

No production code in `crates/al-rhi/` needed changes.

## 2. RTX 4060 Ti `LayerBench v0.4.1` Milestone Check (vs Entry #550)

Built release `D:\AnotherLayer-cache\target-cpu\release\al-run.exe` (`3m 57s`) and ran `D:\AnotherLayer-cache\target-layerbench\release\LayerBench.exe` with all outputs, JSON reports, PNG captures, and caches stored strictly under `D:\AnotherLayer-cache\bench-568\`. GPU pre-check via `nvidia-smi` confirmed idle RTX 4060 Ti (`0 %`, `1254 / 8188 MiB`, `210 MHz`, `P8`).

### Full 5-Preset 4K Matrix (`3840x2160`, shared `AL_CACHE_DIR=D:\AnotherLayer-cache\bench-568\4k_cache`)

Native Windows DX12 baseline numbers are carried from Entry #550 (originally measured in Entry #519).

| Preset (4K) | Native DX12 FPS | Entry #550 FPS | Entry #568 FPS | % Native | 1% Low (550 / 568) | GPU ms (550 / 568) | Max ms (550 / 568) | VRAM MiB (568) | SSIM (550 / 568) | Checks |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Standard RT Off (warm) | 392.69 | 710.17 | **716.70** | **182.5%** | 677.78 / **627.75** | 1.12 / **1.12** | 1.48 / **1.59** | 461.3 | 0.9819 / 0.9819 | 102/102 |
| Standard RT Full | 335.51 | 425.33 | **443.26** | **132.1%** | 393.44 / **426.82** | 2.00 / **1.99** | 2.54 / **2.34** | 461.3 | 0.9415 / 0.9415 | 102/102 |
| Heavy RT Off (re-run) | 78.20 | 106.79 | **105.69** | **135.2%** | 104.24 / **66.62** | 8.38 / **8.61** | 9.59 / **15.01** | 5842.5 | 0.2096 / 0.2096 | 102/102 |
| Heavy RT Full | 72.29 | 75.89 | **76.09** | **105.3%** | 72.52 / **73.90** | 12.15 / **12.24** | 13.79 / **13.53** | 5842.5 | 0.2051 / 0.2051 | 102/102 |
| Extreme RT Full | 17.74 | 19.77 | **19.83** | **111.8%** | 19.55 / **19.46** | 47.71 / **47.84** | 51.16 / **51.38** | 6226.9 | 0.2097 / 0.2097 | 102/102 |

Notes:
- The initial `Standard RT Off` cold-cache run scored `727.41 FPS` (`1% Low 684.23`, `gpu=1.12 ms`, `max=1.46 ms`, `alsc_hits=135 alsc_misses=21`).
- The first `Heavy RT Off` run saw brief clock/scheduling jitter (`92.71 FPS`, `gpu=9.90 ms`, `max=11.86 ms`, still `102/102` and identical SHA-256 `01ef8fd1...`). Re-running `Heavy RT Off` confirmed `105.69 FPS` (`gpu=8.61 ms`, `102/102` PASS).
- `Extreme RT Full` recorded `hitch_count_33ms=24` because native 4K render time (`47.84 ms` Vulkan, `54.26 ms` DX12) exceeds `33.3 ms`.
- All five presets reported `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and `corrupt_evictions=0`.

### 1440p Traversal Streaming (`--traversal --headless --width 2560 --height 1440 --frames 300`)

| Cache | Pass | Entry #550 Avg FPS | Entry #568 Avg FPS | 1% Low (568) | 0.1% Low (568) | Max ms (568) | H33 | Wall ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold cache | cold | 5434.8 | **5976.0** | 363.0 | 159.9 | 6.25 | 0 | 624.28 |
| cold cache | warm | 6974.5 | **6871.1** | 1497.1 | 696.4 | 1.44 | 0 | 624.28 |
| warm cache | cold | 6226.1 | **6424.6** | 702.7 | 390.4 | 2.56 | 0 | 516.08 |
| warm cache | warm | 7184.0 | **6891.4** | 1417.0 | 722.7 | 1.38 | 0 | 516.08 |

Both traversal runs reported `RESULT: PASS`, `D3D12 Errors: 0`, `Resource Leaks: 0`, `DeviceRemoved: 0x00000000`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and VRAM `16->56->26/7181 MiB` (`alsc_hits=3 alsc_misses=5` cold, `alsc_hits=8 alsc_misses=0` warm; `vk_pipe_cache_flushed=67594 B`).

### Visual Verification

Inspected `D:\AnotherLayer-cache\bench-568\alrun_heavy_rt_full.png` (`3840x2160` Heavy RT Full) directly. Columns, arches, shadows, metallic armillary sphere, faceted orbs, and floor crystal clusters rendered cleanly with zero artifacts, tearing, or missing geometry.

Frame SHA-256 hashes (all 4K):
- `Standard RT Off`: `8e7b0e3fd5bd3afe05dc0533cd66cd1d5d043abac16f1f076d05a441addb729a`
- `Standard RT Full`: `18c90778439eb035e01570fbbfe5fdbaa53edc0ab7d0f20992e39c1b590f0b31`
- `Heavy RT Off`: `01ef8fd11a5a216dc7335cc6de49c703004fb252b620e0c6d5c8a928ab5d1266`
- `Heavy RT Full`: `c158f2b9bc824b01c2a79d0c0261b6ac668b5b20384f8098f81d55a3cee3ef94` (exact match with Entry #550 and Entry #519)
- `Extreme RT Full`: `b2741e0456d6d696399aacc77b76e75f393515385cd179b902268ecc4db65db9`

## 3. Verification Summary

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, RTX 4060 Ti):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors; only filesystem hardlink notices on `D:\`).
  - `cargo test -p al-rhi --lib -j 2`: PASS (`302 passed; 0 failed`, `49.37s`).
  - `cargo build --release -p al-runtime --bin al-run -j 2`: PASS (`3m 57s`).
  - `cargo run -p xtask -- policy`: PASS (`1144 files scanned`).
  - `cargo run -p xtask -- devlog-check`: run after writing this entry.
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`, Mesa Lavapipe `llvmpipe`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors).
  - `cargo test -p al-rhi --lib -j 2`: PASS (`356 passed; 0 failed; 1 ignored`, `5.28s`).

## Scope and Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/memory.rs` (test assertions updated only)
- `docs/devlog/entries/0568_rhi_lavapipe_vram_test_fix_and_4k_layerbench_check.md` (added)

`Cargo.toml` and `Cargo.lock` were not modified (0 external crates). All benchmark logs, JSON reports, caches, and PNGs live under `D:\AnotherLayer-cache\bench-568\`.
