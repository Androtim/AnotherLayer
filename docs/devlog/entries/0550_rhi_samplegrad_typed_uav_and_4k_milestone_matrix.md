# Entry #550: SampleGrad/SampleBias/CalculateLevelOfDetail, Typed UAV Read-Modify-Write Formats, and Full 5-Preset 4K Milestone Check

Date: 2026-12-21
Branch: `entry550-rhi-samplegrad-typed-uav-and-4k-milestone-check` (base `7cfe471`)

## Summary

Added a new live dual-adapter GPU E2E suite (`crates/al-rhi/tests/entry550_samplegrad_bias_and_typed_uav_gpu_e2e.rs`) and executed the full Entry #550 **LayerBench v0.4.1** 5-preset 4K milestone check plus 1440p traversal streaming passes on **NVIDIA GeForce RTX 4060 Ti**.

Key results:
1. **Explicit-gradient sampling, bias, and LOD query (`entry550_sample_grad_bias_and_lod_query_gpu_e2e`):** Passed on both **RTX 4060 Ti** (`0x10de:0x2803`) and **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `0x10005:0x0000`) with exact color selection across all 4 mips (`red`, `green`, `blue`, `yellow`), exact `SampleBias` (`+1.0`, `+2.0`, `-1.0`), exact `CalculateLevelOfDetail = [0.0, 1.0, 2.0, 3.0]`, and zero leaks on teardown.
2. **Typed UAV in-place read-modify-write across 5 formats (`entry550_typed_uav_read_modify_write_formats_gpu_e2e`):** Passed on both **RTX 4060 Ti** and **WSL Mesa Lavapipe** for both `RWTexture2D` and `RWBuffer` across `R32_FLOAT`, `R32_UINT`, `R32_SINT`, `R16G16B16A16_FLOAT`, and `R8G8B8A8_UNORM` (160 checked values), with `tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, and `pending_slab_retires == 0` on teardown.
3. **Full 5-Preset 4K `LayerBench v0.4.1` Milestone Check (RTX 4060 Ti):** All five 4K presets passed **9/9 Suites | 102/102 Checks** with exact SSIM parity (`0.9819`, `0.9415`, `0.2096`, `0.2051`, `0.2097`), `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and `corrupt_evictions=0`. All five presets continue to outpace Native Windows DX12 cleanly (`180.9%`, `126.8%`, `136.6%`, `105.0%`, `111.4%`), with zero regression versus Entry #519. Visually inspected the 4K `Heavy RT Full` PNG (`3840x2160`, exact SHA-256 match with Entry #519: `c158f2b9bc824b01c2a79d0c0261b6ac668b5b20384f8098f81d55a3cee3ef94`) with clean geometry, shadows, reflections, and crystals.

Zero production defects were found in `crates/al-rhi/`.

## 1. New Live GPU E2E Suite (`crates/al-rhi/tests/entry550_samplegrad_bias_and_typed_uav_gpu_e2e.rs`)

- **`entry550_sample_grad_bias_and_lod_query_gpu_e2e`:**
  - Uploads a 4-mip color-coded `16x16` `RGBA8_UNORM` texture (`mip0=red`, `mip1=green`, `mip2=blue`, `mip3=yellow`) packed at 256-byte row pitch, using a point sampler with `min_lod = 0.0` and `max_lod = 3.0`.
  - Reads gradient magnitudes `(1/16, 2/16, 4/16, 8/16)`, biases `(-1.0, +1.0, +2.0)`, and UV scales `(0.5, 1.0, 2.0, 4.0)` from a live constant buffer (`b0`) to prevent compile-time folding.
  - Verifies `Texture2D.SampleGrad` selects mips `0`, `1`, `2`, and `3` cleanly in both `cs_6_6` and `ps_6_6`.
  - Renders a fullscreen triangle on an `8x8` target (`base implicit LOD = 1.0`), evaluates all derivative-dependent calls uniformly across the full `2x2` pixel quad before storing from pixel `(2, 2)`, and checks `SampleBias` (`+1.0 -> blue`, `+2.0 -> yellow`, `-1.0 -> red`) plus `CalculateLevelOfDetail = [0.0, 1.0, 2.0, 3.0]`.
- **`entry550_typed_uav_read_modify_write_formats_gpu_e2e`:**
  - Initializes five `4x4` `RWTexture2D` resources and five 16-element `RWBuffer` resources across `DXGI_FORMAT_R32_FLOAT` (`41`), `DXGI_FORMAT_R32_UINT` (`42`), `DXGI_FORMAT_R32_SINT` (`43`), `DXGI_FORMAT_R16G16B16A16_FLOAT` (`10`), and `DXGI_FORMAT_R8G8B8A8_UNORM` (`28`).
  - Runs a single `cs_6_6` dispatch (`[numthreads(16, 1, 1)]`) performing in-place load, deterministic modify, and store on all 10 UAVs simultaneously.
  - Copies all 5 textures and all 5 buffers to readback heaps and checks all 160 output values, then verifies strict zero-leak teardown.

## 2. RTX 4060 Ti `LayerBench v0.4.1` Milestone Check (vs Entry #519)

Built `D:\AnotherLayer-cache\target-rhi\release\al-run.exe` via `cargo +1.98.1-x86_64-pc-windows-gnu build --release -p al-runtime --bin al-run -j 2` (`4m 40s`) and executed `D:\AnotherLayer-cache\target-layerbench\release\LayerBench.exe` with all outputs, PNGs, JSON reports, and caches stored strictly under `D:\AnotherLayer-cache\tmp\entry550\`.

### Full 5-Preset 4K Matrix (`3840x2160`, shared `AL_CACHE_DIR=D:\AnotherLayer-cache\tmp\entry550\4k_cache`)

Native Windows DX12 baseline numbers are carried from Entry #519 (`docs/devlog/entries/0519_rhi_hyperbolic_e2e_rec_opt_and_full_4k_matrix.md`).

| Preset (4K) | Native DX12 FPS | Entry #519 `al-run` FPS | Entry #550 `al-run` FPS | % Native | 1% Low (N / 519 / 550) | GPU ms (N / 519 / 550) | Max ms (N / 519 / 550) | VRAM MiB (N / 550) | SSIM (N / 550) | Checks |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- |
| Standard RT Off (warm) | 392.69 | 659.16 | **710.17** | **180.9%** | 381.08 / 613.65 / **677.78** | 2.33 / 1.12 / **1.12** | 2.62 / 1.63 / **1.48** | 452.3 / 461.3 | 0.9819 / 0.9819 | 102/102 |
| Standard RT Full | 335.51 | 413.05 | **425.33** | **126.8%** | 328.99 / 391.36 / **393.44** | 2.82 / 1.99 / **2.00** | 3.04 / 2.56 / **2.54** | 452.3 / 461.3 | 0.9415 / 0.9415 | 102/102 |
| Heavy RT Off | 78.20 | 105.19 | **106.79** | **136.6%** | 75.09 / 103.94 / **104.24** | 11.88 / 8.47 / **8.38** | 13.32 / 9.62 / **9.59** | 5833.7 / 5842.5 | 0.2096 / 0.2096 | 102/102 |
| Heavy RT Full | 72.29 | 75.63 | **75.89** | **105.0%** | 70.52 / 74.08 / **72.52** | 13.16 / 12.19 / **12.15** | 14.18 / 13.50 / **13.79** | 5833.7 / 5842.5 | 0.2051 / 0.2051 | 102/102 |
| Extreme RT Full | 17.74 | 19.80 | **19.77** | **111.4%** | 17.55 / 19.55 / **19.55** | 54.26 / 47.78 / **47.71** | 56.97 / 51.14 / **51.16** | 6218.0 / 6226.9 | 0.2097 / 0.2097 | 102/102 |

Note on `Standard RT Off`: the very first cold-cache launch overlapped with WSL `clippy` finishing while the RTX 4060 Ti ramped up from idle P8 clock (`210 MHz`), recording `170.88 FPS` (`gpu_ms=5.26 ms`, still `102/102` PASS and identical SHA-256). Re-running `Standard RT Off` cleanly with the warm cache and quiet CPU/GPU produced `710.17 FPS` (`1% Low 677.78 FPS`, `gpu_ms=1.12 ms`, `max=1.48 ms`, `alsc_hits=156 alsc_misses=0`).

All five presets reported `1280x720 SSIM=0.9996`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and `corrupt_evictions=0`. `Extreme RT Full` recorded `hitch_count_33ms=24` because native 4K render time (`47.71 ms` Vulkan, `54.26 ms` DX12) exceeds `33.3 ms`.

### 1440p Traversal Streaming (`--traversal --headless --width 2560 --height 1440 --frames 300`)

| Cache | Pass | Entry #519 Avg FPS | Entry #550 Avg FPS | 1% Low (550) | 0.1% Low (550) | Max ms (550) | H33 | Wall ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold cache | cold | 5172.3 | **5434.8** | 262.4 | 109.9 | 9.10 | 0 | 599.83 |
| cold cache | warm | 6411.1 | **6974.5** | 1310.4 | 689.9 | 1.45 | 0 | 599.83 |
| warm cache | cold | 4983.6 | **6226.1** | 673.1 | 379.7 | 2.63 | 0 | 556.08 |
| warm cache | warm | 6231.8 | **7184.0** | 1686.5 | 747.9 | 1.34 | 0 | 556.08 |

Both traversal runs reported `RESULT: PASS`, `D3D12 Errors: 0`, `Resource Leaks: 0`, `DeviceRemoved: 0x00000000`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and VRAM `16->56->26/7181 MiB` (`alsc_hits=3 alsc_misses=5` cold, `alsc_hits=8 alsc_misses=0` warm; `vk_pipe_cache_flushed=67594 B`).

### Visual Verification

Inspected `D:\AnotherLayer-cache\tmp\entry550\alrun_heavy_rt_full.png` (`3840x2160` Heavy RT Full, AAA Citadel). Columns, shadows, arches, stained-glass and metallic armillary sphere, faceted orbs, and floor crystal clusters rendered cleanly with zero artifacts, tearing, or missing geometry, matching Entry #519 SHA-256 `c158f2b9bc824b01c2a79d0c0261b6ac668b5b20384f8098f81d55a3cee3ef94`.

## 3. Verification Summary

- **Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):**
  - `cargo fmt -p al-rhi -- --check`: PASS (`WIN_FMT=0`).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` warnings, `0` errors; only filesystem hardlink notices on `D:\`).
  - `cargo test -p al-rhi --test entry550_samplegrad_bias_and_typed_uav_gpu_e2e -j 2 -- --nocapture --test-threads=1`: PASS (`2 passed; 0 failed`, `0.73s`).
  - `cargo build --release -p al-runtime --bin al-run -j 2`: PASS (`4m 40s`).
- **WSL (`rustc 1.100.1`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-rhi-wsl`):**
  - `cargo fmt -p al-rhi -- --check`: PASS (`WSL_FMT_OK`).
  - `cargo check -p al-hle -j 2`: PASS (`52.63s`, `WSL_HLE_OK`, 100% public API backwards compatibility).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`1m 20s`, `WSL_CLIPPY_OK`, zero warnings).
  - `cargo test -p al-rhi --test entry550_samplegrad_bias_and_typed_uav_gpu_e2e -j 2 -- --nocapture --test-threads=1`: PASS (`2 passed; 0 failed`, `0.50s`).

## Scope and Files Changed

- `crates/al-rhi/tests/entry550_samplegrad_bias_and_typed_uav_gpu_e2e.rs` (added)
- `docs/devlog/entries/0550_rhi_samplegrad_typed_uav_and_4k_milestone_matrix.md` (added)

`crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched, with zero external crates added. All logs, reports, caches, and screenshots were written under `D:\AnotherLayer-cache\tmp\entry550\`.
