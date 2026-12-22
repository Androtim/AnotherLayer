# Entry 0595: M14/M15 Build 4 Milestone Check (4K `LayerBench v0.4.1` and Dual-Adapter `al-rhi`)

Date: 2026-12-22
Branch: `entry595-m14-rtx4060ti-layerbench-milestone-and-rhi-dual-gpu` (base `043a966`)

## Summary

Ran the M14/M15 Build 4 readiness milestone check after 25 commits since Entry #568 (`ee95a1e`), covering the full 5-preset 4K `LayerBench v0.4.1` suite on the RTX 4060 Ti, 1440p traversal streaming passes, visual inspection of the 4K `Heavy RT Full` render, and dual-adapter `al-rhi --lib` test verification.

Key results:
1. **All 5 4K presets passed 9/9 Suites | 102/102 Checks** with `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and `corrupt_evictions=0`.
2. **Bit-for-bit image parity with Entry #568:** All five 4K frame SHA-256 hashes matched Entry #568 exactly, and the exported 4K `Heavy RT Full` PNG (`18,281,720` bytes) matched Entry #568 byte-for-byte (`c158f2b9bc824b01c2a79d0c0261b6ac668b5b20384f8098f81d55a3cee3ef94`).
3. **Strong 4K throughput vs Native DX12:** AnotherLayer ran at **106.1% to 180.0%** of Native DX12 across all five 4K presets. `Heavy RT Off` (`107.88 FPS`), `Heavy RT Full` (`76.67 FPS`), and `Extreme RT Full` (`19.84 FPS`) all matched or slightly edged out Entry #568.
4. **Zero regressions in `al-rhi` on both adapters:** `cargo test -p al-rhi --lib -q` passed 100% on Windows RTX 4060 Ti (`302 passed; 0 failed`) and WSL Mesa Lavapipe (`356 passed; 0 failed; 1 ignored`). No source changes were needed.

## 1. RTX 4060 Ti 4K `LayerBench v0.4.1` Milestone Comparison

Built a fresh release `D:\AnotherLayer-cache\target-gpu-595\release\al-run.exe` (`2m 12s`, `1.98.1-x86_64-pc-windows-gnu`). GPU pre-check via `nvidia-smi` confirmed an idle RTX 4060 Ti (`1 %`, `1234 / 8188 MiB`, `210 MHz`, `P8`). All outputs, JSON reports, PNG captures, and shader/pipeline caches were stored strictly under `D:\AnotherLayer-cache\bench-595\`.

Native Windows DX12 baseline numbers are carried from Entry #568 (originally measured in Entry #519).

| Preset (4K) | Native DX12 FPS | Entry #568 FPS | Entry #595 FPS | % Native | 1% Low (595) | GPU ms (568 / 595) | Max ms (595) | VRAM MiB (595) | SSIM (595) | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Standard RT Off (warm) | 392.69 | 716.70 | **706.82** | **180.0%** | 676.68 | 1.12 / **1.12** | 1.48 | 461.3 | 0.9819 | 102/102 |
| Standard RT Full | 335.51 | 443.26 | **427.50** | **127.4%** | 393.25 | 1.99 / **2.00** | 2.54 | 461.3 | 0.9415 | 102/102 |
| Heavy RT Off | 78.20 | 105.69 | **107.88** | **138.0%** | 104.78 | 8.61 / **8.41** | 9.54 | 5906.6 | 0.2096 | 102/102 |
| Heavy RT Full | 72.29 | 76.09 | **76.67** | **106.1%** | 74.90 | 12.24 / **12.19** | 13.35 | 5906.6 | 0.2051 | 102/102 |
| Extreme RT Full | 17.74 | 19.83 | **19.84** | **111.8%** | 19.57 | 47.84 / **47.75** | 51.10 | 6226.9 | 0.2097 | 102/102 |

Notes:
- The initial `Standard RT Off` cold-cache run scored `713.70 FPS` (`1% Low 690.04`, `gpu=1.12 ms`, `max=1.45 ms`, `alsc_hits=135 alsc_misses=21`, `vk_pipe_cache_loaded=false`, `vk_pipe_cache_flushed=301113 B`).
- Warm runs hit `alsc_hits=156 alsc_misses=0` and loaded the `301113 B` Vulkan pipeline cache cleanly with `corrupt_evictions=0`.
- `Heavy RT Off` ran cleanly on the first pass (`107.88 FPS`, `1% Low 104.78`, `max=9.54 ms`, no jitter).
- `Extreme RT Full` recorded `hitch_count_33ms=24` because native 4K render time (`47.75 ms` Vulkan) exceeds `33.33 ms`. All other presets had `hitch_count_33ms=0`.
- Every run exited with `exit_code=0 (msvcrt_exit)`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and `corrupt_evictions=0`.

### 1440p Traversal Streaming (`--traversal --headless --width 2560 --height 1440 --frames 300`)

| Cache | Pass | Entry #568 Avg FPS | Entry #595 Avg FPS | 1% Low (595) | 0.1% Low (595) | Max ms (595) | H33 | Wall ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold cache | cold | 5976.0 | **5731.5** | 294.7 | 131.6 | 7.60 | 0 | 595.52 |
| cold cache | warm | 6871.1 | **7111.0** | 1536.6 | 794.7 | 1.26 | 0 | 595.52 |
| warm cache | cold | 6424.6 | **6543.2** | 625.6 | 276.2 | 3.62 | 0 | 525.81 |
| warm cache | warm | 6891.4 | **7318.7** | 1600.1 | 789.2 | 1.27 | 0 | 525.81 |

Both traversal runs reported `RESULT: PASS`, `D3D12 Errors: 0`, `Resource Leaks: 0`, `DeviceRemoved: 0x00000000`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and VRAM `16->56->26/7181 MiB` (`alsc_hits=3 alsc_misses=5` cold, `alsc_hits=8 alsc_misses=0` warm; `vk_pipe_cache_flushed=67594 B`).

### Visual Verification and Frame Hashes

Inspected `D:\AnotherLayer-cache\bench-595\alrun_heavy_rt_full.png` (`3840x2160` Heavy RT Full) directly. Columns, arches, floor shadows, metallic armillary sphere, faceted orbs, and floor crystal clusters rendered cleanly with zero corruption, tearing, or missing geometry.

Frame SHA-256 hashes (all 4K, 100% match with Entry #568):
- `Standard RT Off`: `8e7b0e3fd5bd3afe05dc0533cd66cd1d5d043abac16f1f076d05a441addb729a`
- `Standard RT Full`: `18c90778439eb035e01570fbbfe5fdbaa53edc0ab7d0f20992e39c1b590f0b31`
- `Heavy RT Off`: `01ef8fd11a5a216dc7335cc6de49c703004fb252b620e0c6d5c8a928ab5d1266`
- `Heavy RT Full`: `c158f2b9bc824b01c2a79d0c0261b6ac668b5b20384f8098f81d55a3cee3ef94` (exact match with Entry #568)
- `Extreme RT Full`: `b2741e0456d6d696399aacc77b76e75f393515385cd179b902268ecc4db65db9`

## 2. Verification Summary

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-595`, RTX 4060 Ti):**
  - `cargo build --release -p al-runtime --bin al-run`: PASS (`2m 12s`).
  - `cargo test -p al-rhi --lib -q`: PASS (`302 passed; 0 failed; 0 ignored`, `49.08s`).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-595`, Mesa Lavapipe `llvmpipe`):**
  - `cargo test -p al-rhi --lib -q`: PASS (`356 passed; 0 failed; 1 ignored`, `5.50s`).
- **Windows checks (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo run -p xtask -- policy`: PASS (`1172 files scanned`).
  - `cargo run -p xtask -- devlog-check`: run after writing this entry.

## Scope and Files Changed

- `docs/devlog/entries/0595_m14_rtx4060ti_layerbench_milestone_and_rhi_dual_gpu.md` (added)

No code files, `Cargo.toml`, or `Cargo.lock` were modified (0 external crates). All benchmark logs, JSON reports, caches, and PNGs live under `D:\AnotherLayer-cache\bench-595\`.
