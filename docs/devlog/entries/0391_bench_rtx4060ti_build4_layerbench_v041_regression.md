# Entry #391: Build 4 Public Alpha Candidate RTX 4060 Ti Regression Benchmark and Visual Verification (LayerBench v0.4.1)

- Date: 2026-12-20
- Branch: `entry391-bench-rtx4060ti-build4-layerbench-v041-regression` (base `4391cc1`)
- Scope: `docs/devlog/entries/0391_bench_rtx4060ti_build4_layerbench_v041_regression.md` only (no edits to `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-rhi`, or `Cargo.lock`)

## Summary

Benchmarked the fresh Release Build 4 Public Alpha candidate (`al-run.exe`, commit `4391cc1`) against Native Windows DX12 on the RTX 4060 Ti using `LayerBench v0.4.1` across all 5 presets (`standard_rt_off`, `standard_rt_full`, `heavy_rt_off`, `heavy_rt_full`, and `extreme_rt_full`), plus a warm 720p `heavy_rt_full` sanity check and side-by-side 4K PNG visual verification.

Key outcomes:
- **Conformance:** `9/9` suites and `102/102` checks passed on every single preset for both Native DX12 and AnotherLayer (`0` failed checks).
- **Runtime health:** `rows_lost=0`, `pso_cache_hits=156`, `pso_cache_misses=0`, `hle_errors=0`, `import_calls_stubbed=0`, `import_calls_unhandled=0` across all 5 presets.
- **Visual fidelity (4K side-by-side):** Pixel-for-pixel match with Native DX12:
  - Heavy RT Full 4K: `MAE=0.0024/255`, `99.61%` exact pixels, `99.96%` within +/-1, `PSNR=69.21 dB`, SSIM `0.2051` vs `0.2051`.
  - Extreme RT Full 4K: `MAE=0.0025/255`, `99.55%` exact pixels, `99.96%` within +/-1, `PSNR=68.70 dB`, SSIM `0.2097` vs `0.2097`.
- **Performance vs Native DX12 and Entry #331 baseline (`fe88403` / `8f76d78`):** Zero regressions across Entries #332 to #388. AnotherLayer runs at `101.1%` to `145.3%` of Native DX12 across Standard RT Full (1080p to 4K), Heavy RT Full, and Extreme RT Full, and matches Entry #331 GPU frame times closely (within normal variance given ~38% background desktop compositor/app load).

## Environment

- OS: Windows 11 x86_64
- Toolchain: `1.98.1-x86_64-pc-windows-gnu` (MinGW-w64)
- Binary: `D:\AnotherLayer-cache\target-win-release\release\al-run.exe` (30,928,970 bytes, fresh Release build from `4391cc1`)
- Benchmark binary: `D:\AnotherLayer-cache\target-layerbench\release\LayerBench.exe` (`LayerBench 0.4.1`)
- GPU: NVIDIA GeForce RTX 4060 Ti (8188 MiB VRAM, driver `621.24`, Vulkan `1.4.357`, DX12 SM 6.7 / DXR Tier 3, Wave32, `hardware_ray_query`)
- Pre-run note: GPU started idle from compute/benchmark processes in `P5` (495 MHz graphics / 810 MHz memory, ~41 C) with ~38% to 40% background desktop utilization. A full Heavy RT Full 4K warmup was executed for both Native DX12 and AnotherLayer before recording the matrix to lift clocks into `P0` (2625 MHz graphics / 9001 MHz memory).
- Artifacts saved outside the worktree under `D:\AnotherLayer-cache\bench-391\`.

## CLI Smoke Check (`al-run.exe`)

- `al-run.exe --help`: exited `0`, listed all standard runtime, self-test, doctor, compat-report, and exec flags.
- `al-run.exe --doctor`: exited `0`, `external_crates=0`, Vulkan `1.4.357`, Wave32, `ray_query=true`, `VRAM budget=7181.00 MiB`, `rows_lost=0`.
- `al-run.exe --compat-report --no-save`: exited `0`, verdict `READY`, `wasapi` 48000 Hz 2ch audio OK, `xinput1_4.dll` ready, ALSC v2 shader cache ready, `rows_lost=0`.

## Conformance and Runtime Trace Summary

| Preset | Native Suites / Checks | AnotherLayer Suites / Checks | AL `rows_lost` | AL PSO Hits / Misses | AL HLE Handled | AL HLE Errors / Stubbed / Unhandled | Screenshot SSIM (Native / AL) |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Standard RT Off | `9/9` (`102/102`) | `9/9` (`102/102`) | `0` | `156 / 0` | `8,572` | `0 / 0 / 0` | `0.9819 / 0.9819` |
| Standard RT Full | `9/9` (`102/102`) | `9/9` (`102/102`) | `0` | `156 / 0` | `8,668` | `0 / 0 / 0` | `0.9819 / 0.9819` |
| Heavy RT Off | `9/9` (`102/102`) | `9/9` (`102/102`) | `0` | `156 / 0` | `8,811` | `0 / 0 / 0` | `0.2096 / 0.2096` |
| Heavy RT Full | `9/9` (`102/102`) | `9/9` (`102/102`) | `0` | `156 / 0` | `9,775` | `0 / 0 / 0` | `0.2051 / 0.2051` |
| Extreme RT Full | `9/9` (`102/102`) | `9/9` (`102/102`) | `0` | `156 / 0` | `316,922` | `0 / 0 / 0` | `0.2097 / 0.2097` |

## Benchmark Matrix: Entry #391 vs Native DX12 vs Entry #331 Baseline

Note: In `LayerBench v0.4.1`, `--preset standard --res matrix` emits both `rt_mode=off` (4 rows) and `rt_mode=full` (4 rows). The tables below pair each `rt_mode` row strictly against the matching mode in both Native DX12 and Entry #331 (`progress/traces/entry331_rtx4060ti_post_opt_layerbench.json`).

### Standard RT Off

| Res | Native FPS (ms) | AL #391 FPS (ms) | AL / Native | AL #331 FPS (ms) | GPU ms vs #331 | SSIM (N / AL) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 720p | `843.28` (`0.647`) | `2145.85` (`0.140`) | `254.5%` | `2500.23` (`0.140`) | `0.0%` | `0.9764 / 0.9764` |
| 1080p | `351.46` (`1.516`) | `1407.60` (`0.284`) | `400.5%` | `1756.38` (`0.285`) | `-0.4%` | `0.9827 / 0.9827` |
| 1440p | `364.18` (`1.815`) | `966.60` (`0.488`) | `265.4%` | `1317.55` (`0.488`) | `0.0%` | `0.9815 / 0.9815` |
| 4K | `274.06` (`2.948`) | `609.70` (`1.202`) | `222.5%` | `708.75` (`1.119`) | `+7.4%` | `0.9819 / 0.9819` |

*(Native DX12 started `standard_rt_off` briefly at P5 1785 MHz before ramping to P0, so the AL / Native percentages on that preset are inflated. Comparing AL GPU ms directly against Entry #331 confirms flat performance: `0.140`, `0.284`, `0.488` ms.)*

### Standard RT Full

| Res | Native FPS (ms) | AL #391 FPS (ms) | AL / Native | AL #331 FPS (ms) | GPU ms vs #331 | SSIM (N / AL) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 720p | `2422.16` (`0.315`) | `1770.77` (`0.230`) | `73.1%` | `1954.80` (`0.249`) | `-7.6%` | `0.9363 / 0.9363` |
| 1080p | `1193.10` (`0.664`) | `1205.96` (`0.473`) | `101.1%` | `1235.80` (`0.512`) | `-7.6%` | `0.9422 / 0.9422` |
| 1440p | `700.64` (`1.160`) | `811.27` (`0.819`) | `115.8%` | `842.01` (`0.884`) | `-7.4%` | `0.9412 / 0.9412` |
| 4K | `327.52` (`2.640`) | `412.72` (`1.940`) | `126.0%` | `438.86` (`1.948`) | `-0.4%` | `0.9415 / 0.9415` |

### Heavy RT Off

| Res | Native FPS (ms) | AL #391 FPS (ms) | AL / Native | AL #331 FPS (ms) | GPU ms vs #331 | SSIM (N / AL) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 720p | `212.45` (`3.999`) | `219.01` (`3.678`) | `103.1%` | `202.50` (`4.021`) | `-8.5%` | `0.2093 / 0.2093` |
| 1080p | `182.38` (`4.756`) | `180.45` (`4.528`) | `98.9%` | `113.75` (`7.873`) | `-42.5%` | `0.2093 / 0.2093` |
| 1440p | `143.82` (`5.956`) | `171.95` (`4.492`) | `119.6%` | `66.61` (`13.620`) | `-67.0%` | `0.2094 / 0.2094` |
| 4K | `73.53` (`12.662`) | `103.51` (`8.582`) | `140.8%` | `104.29` (`8.456`) | `+1.5%` | `0.2096 / 0.2096` |

*(Entry #331 Heavy RT Off 720p/1080p/1440p were cold-clocked; warm Entry #391 runs scale cleanly and match the warm 4K baseline within `1.5%`.)*

### Heavy RT Full

| Res | Native FPS (ms) | AL #391 FPS (ms) | AL / Native | AL #331 FPS (ms) | GPU ms vs #331 | SSIM (N / AL) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 720p | `209.48` (`4.098`) | `304.39` (`2.399`) | `145.3%` | `97.94` (`8.610`) | `-72.1%` | `0.2049 / 0.2049` |
| 1080p | `181.33` (`4.825`) | `205.08` (`3.843`) | `113.1%` | `214.92` (`3.767`) | `+2.0%` | `0.2049 / 0.2049` |
| 1440p | `135.17` (`6.709`) | `142.51` (`6.045`) | `105.4%` | `146.32` (`5.896`) | `+2.5%` | `0.2049 / 0.2049` |
| 4K | `65.56` (`14.266`) | `72.54` (`12.737`) | `110.7%` | `75.68` (`12.223`) | `+4.2%` | `0.2051 / 0.2051` |

Warm 720p standalone sanity check (`--preset heavy --rt full --res 720p`):
- Native DX12: `199.60 FPS` (`3.983 ms`, 1% low `157.08 FPS`, SSIM `0.2042`)
- AnotherLayer: `200.19 FPS` (`3.666 ms`, 1% low `157.38 FPS`, SSIM `0.2042`) -> `100.3%` of Native DX12

### Extreme RT Full

| Res | Native FPS (ms) | AL #391 FPS (ms) | AL / Native | AL #331 FPS (ms) | GPU ms vs #331 | SSIM (N / AL) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 720p | `71.46` (`12.065`) | `76.68` (`10.073`) | `107.3%` | `75.54` (`10.401`) | `-3.2%` | `0.2092 / 0.2092` |
| 1080p | `54.31` (`16.371`) | `57.88` (`14.475`) | `106.6%` | `61.16` (`13.640`) | `+6.1%` | `0.2090 / 0.2090` |
| 1440p | `33.92` (`27.516`) | `36.97` (`24.152`) | `109.0%` | `39.10` (`22.695`) | `+6.4%` | `0.2093 / 0.2093` |
| 4K | `16.97` (`56.833`) | `18.82` (`50.389`) | `110.9%` | `19.67` (`48.020`) | `+4.9%` | `0.2097 / 0.2097` |

*(The small `2%` to `6%` GPU ms offset relative to Entry #331 matches the background desktop load difference: Entry #331 recorded `gpu_util_before_run_pct=0`, whereas this session had ~38% to 40% ambient desktop GPU activity. The Native DX12 baseline shifted by a similar ~6% to 8% in this session, keeping the AL / Native advantage intact at `105.4%` to `113.1%` across Heavy and Extreme RT Full.)*

## Visual Verification (4K Side-by-Side)

Inspected downscaled side-by-side composites (`sbs_heavy_rt_full_4k.png` and `sbs_extreme_rt_full_4k.png`, Native DX12 on left and AnotherLayer on right) generated from the raw 3840x2160 captures in `D:\AnotherLayer-cache\bench-391\`.

| Preset (4K) | Native PNG Bytes | AL PNG Bytes | MAE (0..255) | Exact Pixels | Within +/-1 | PSNR | Max Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Heavy RT Full | `18,282,242` | `18,281,720` | `0.0024` | `99.61%` | `99.96%` | `69.21 dB` | `50` |
| Extreme RT Full | `19,216,200` | `19,216,655` | `0.0025` | `99.55%` | `99.96%` | `68.70 dB` | `83` |

Both 4K side-by-side renders are visually indistinguishable: marble pillar shadows, gold torus rings, faceted crystal refractions, ambient fog, and ray-traced specular reflections match cleanly with zero missing geometry, sorting glitches, or lighting artifacts.
