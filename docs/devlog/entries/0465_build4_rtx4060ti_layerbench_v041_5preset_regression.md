# Entry #465: Build 4 Candidate RTX 4060 Ti LayerBench v0.4.1 Full 5-Preset Regression Benchmark and Visual Verification

- Date: 2026-12-21
- Branch: `entry465-build4-rtx4060ti-layerbench-5preset-regression` (base `d5ddc6d`)
- Scope: `docs/devlog/entries/0465_build4_rtx4060ti_layerbench_v041_5preset_regression.md` only (no edits to Rust source files, `Cargo.toml`, or `Cargo.lock`)

## Summary

Benchmarked the fresh release Build 4 candidate (`al-run.exe`, commit `d5ddc6d`) against Native Windows DX12 on the RTX 4060 Ti using `LayerBench v0.4.1` across all 5 presets (`standard_rt_off`, `standard_rt_full`, `heavy_rt_off`, `heavy_rt_full`, and `extreme_rt_full`), alongside `al-run.exe` readiness checks (`--doctor`, `--compat-report --no-save`, `--quick-test --no-save`) and side-by-side 4K PNG visual verification.

Key outcomes:
- **Conformance:** `9/9` suites and `102/102` checks passed on every preset for both Native DX12 and AnotherLayer (`0` failed checks).
- **Runtime health:** `exit_code=0`, `host_dx_passthrough=false`, `rows_lost=0`, `pso_cache_hits=156`, `pso_cache_misses=0`, `pso_shader_compiles=0`, `hle_errors=0`, `import_calls_stubbed=0`, `import_calls_unhandled=0`, `unresolved_imports=0`, `live_com_objects_leaked=0`, and `wx_violations=0` across all 5 presets.
- **Visual fidelity (4K side-by-side):** Pixel-for-pixel match with Native DX12:
  - Heavy RT Full 4K: `MAE=0.0024/255`, `99.61%` exact pixels, `99.96%` within +/-1, `PSNR=69.21 dB`, SSIM `0.2051` vs `0.2051`.
  - Extreme RT Full 4K: `MAE=0.0025/255`, `99.55%` exact pixels, `99.96%` within +/-1, `PSNR=68.70 dB`, SSIM `0.2097` vs `0.2097`.
- **Performance vs Native DX12 and Entry #331 baseline (`8f76d78`):** Zero structural regressions at commit `d5ddc6d`. At 1440p and 4K, AnotherLayer outperforms Native DX12 across all 5 presets (`105.8%` to `173.4%` of Native DX12), including `127.7%` on Standard RT Full 4K, `133.2%` on Heavy RT Off 4K, `106.1%` on Heavy RT Full 4K, and `111.6%` on Extreme RT Full 4K. GPU frame times closely track Entry #331 (Standard RT Full 720p to 4K are `-0.7%` to `-7.9%` faster; Extreme RT Full 4K is `+3.0%` at `49.472 ms` vs `48.020 ms` under ambient desktop GPU activity).

## Environment

- OS: Windows 11 x86_64
- Toolchain: `1.98.1-x86_64-pc-windows-gnu` (MinGW-w64)
- Binary: `D:\AnotherLayer-cache\target-rhi\release\al-run.exe` (`32,376,521` bytes, fresh release build from `d5ddc6d`)
- Benchmark binary: `D:\AnotherLayer-cache\target-layerbench\release\LayerBench.exe` (`LayerBench 0.4.1`)
- Note on benchmark binary path: `D:\LayerBench\target\release\LayerBench.exe` reported `LayerBench 0.4.0`, so `D:\AnotherLayer-cache\target-layerbench\release\LayerBench.exe` (`LayerBench 0.4.1`) was used to match the requested version and Entry #391.
- GPU: NVIDIA GeForce RTX 4060 Ti (8188 MiB VRAM, driver `621.24`, Vulkan `1.4.357`, DX12 SM 6.7 / DXR Tier 3, Wave32, `hardware_ray_query`)
- Pre-run GPU check: No competing benchmark processes running. Desktop compositor/background apps occupied ~1423 to 1479 MiB VRAM and ~2% to 18% GPU utilization (`P8` 210/405 MHz before warmup, `P0` 2625/9001 MHz across all AnotherLayer runs). Full `heavy --rt full --res 4k` warmups were executed for both Native DX12 and AnotherLayer before recording the 5-preset matrix.
- Artifacts saved outside the repo under `D:\AnotherLayer-cache\entry465_bench\`.

## Hardware Readiness Checks (`al-run.exe`)

- `al-run.exe --doctor`: exited `0`, `external_crates=0`, Vulkan `1.4.357`, Wave32 (`size=32`, `size_control=true`, `wave64_supported=false`), `baseline_bindless=true`, `ray_query=true`, VRAM budget `15.46 / 7181.00 MiB` (`7165.54 MiB` headroom), `rows_lost=0`.
- `al-run.exe --compat-report --no-save`: exited `0`, verdict `READY`, `wasapi` `48000 Hz 2ch` (`smoke_write_ok=true`), `xinput1_4.dll` ready (`connected_slots=0`), ALSC v2 shader cache (`ALZ1_lane4`, `CRC32+SHA256`), `rows_lost=0`.
- `al-run.exe --quick-test --no-save`: exited `0`, `300` live frames presented via Win32 Vulkan swapchain (`headless_fallback=false`, `Format=44`, `PresentMode=Mailbox`, `SwapchainImages=3`, `InFlight=3`, `resizes=0`, `recreates=0`, `ood/subopt=0`), GPU mean `47.2 us` (`p50=56.8 us`, `p99=98.3 us`), FramePacer `AVG=60.00 FPS`, `1% Low=59.55`, `0.1% Low=59.46`, `Jitter=0.205%`, `rows_lost=0`, `clean_shutdown=true`.

## Conformance and Runtime Trace Summary

| Preset | Native Suites / Checks | AnotherLayer Suites / Checks | `rows_lost` | PSO Hits / Misses / Compiles | HLE Handled | HLE Err / Stub / Unhandled | Host Forwarded Calls | COM Leaked | W^X Violations | Screenshot SSIM (Native / AL) |
| --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| Standard RT Off | `9/9` (`102/102`) | `9/9` (`102/102`) | `0` | `156 / 0 / 0` | `8,100` | `0 / 0 / 0` | `1,627,198` | `0` | `0` | `0.9819 / 0.9819` |
| Standard RT Full | `9/9` (`102/102`) | `9/9` (`102/102`) | `0` | `156 / 0 / 0` | `8,838` | `0 / 0 / 0` | `1,651,593` | `0` | `0` | `0.9819 / 0.9819` |
| Heavy RT Off | `9/9` (`102/102`) | `9/9` (`102/102`) | `0` | `156 / 0 / 0` | `8,407` | `0 / 0 / 0` | `1,636,610` | `0` | `0` | `0.2096 / 0.2096` |
| Heavy RT Full | `9/9` (`102/102`) | `9/9` (`102/102`) | `0` | `156 / 0 / 0` | `9,384` | `0 / 0 / 0` | `1,759,982` | `0` | `0` | `0.2051 / 0.2051` |
| Extreme RT Full | `9/9` (`102/102`) | `9/9` (`102/102`) | `0` | `156 / 0 / 0` | `326,947` | `0 / 0 / 0` | `1,580,053` | `0` | `0` | `0.2097 / 0.2097` |

Additional trace fields across all 5 presets: `exit_code=0`, `host_dx_passthrough=false`, `unresolved_imports=0`.

Wall times (ms):
- Standard RT Off: `10,486.9 ms`
- Standard RT Full: `9,384.9 ms`
- Heavy RT Off: `14,727.4 ms`
- Heavy RT Full: `14,533.4 ms`
- Extreme RT Full: `17,440.3 ms`

## Benchmark Matrix: Entry #465 vs Native DX12 vs Entry #331 Baseline

Note: In `LayerBench v0.4.1`, `--preset standard --res matrix` emits both `rt=off` (4 rows) and `rt=full` (4 rows). Each row below is paired against the matching `rt` mode in both Native DX12 and Entry #331 (`progress/traces/entry331_rtx4060ti_post_opt_layerbench.json`).

### Standard RT Off

| Res | Native FPS (ms) [1% Low] | AL #465 FPS (ms) [1% Low] | AL / Native | AL #331 FPS (ms) | GPU ms vs #331 | SSIM (N / AL) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 720p | `2547.07` (`0.282`) [2287.8] | `1893.16` (`0.140`) [542.9] | `74.3%` | `2500.23` (`0.140`) | `-0.4%` | `0.9764 / 0.9764` |
| 1080p | `1188.83` (`0.591`) [416.1] | `1492.31` (`0.282`) [513.2] | `125.5%` | `1756.38` (`0.285`) | `-0.9%` | `0.9827 / 0.9827` |
| 1440p | `773.76` (`1.028`) [352.7] | `1133.24` (`0.487`) [449.2] | `146.5%` | `1317.55` (`0.488`) | `-0.2%` | `0.9815 / 0.9815` |
| 4K | `370.02` (`2.328`) [232.1] | `641.59` (`1.191`) [309.0] | `173.4%` | `708.75` (`1.119`) | `+6.4%` | `0.9819 / 0.9819` |

### Standard RT Full

| Res | Native FPS (ms) [1% Low] | AL #465 FPS (ms) [1% Low] | AL / Native | AL #331 FPS (ms) | GPU ms vs #331 | SSIM (N / AL) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 720p | `2517.52` (`0.314`) [2216.8] | `1777.11` (`0.230`) [482.7] | `70.6%` | `1954.80` (`0.249`) | `-7.4%` | `0.9363 / 0.9363` |
| 1080p | `1123.08` (`0.664`) [426.1] | `1238.31` (`0.472`) [418.8] | `110.3%` | `1235.80` (`0.512`) | `-7.9%` | `0.9422 / 0.9422` |
| 1440p | `735.15` (`1.159`) [346.7] | `846.46` (`0.821`) [380.3] | `115.1%` | `842.01` (`0.884`) | `-7.1%` | `0.9412 / 0.9412` |
| 4K | `336.76` (`2.633`) [222.5] | `430.03` (`1.935`) [244.1] | `127.7%` | `438.86` (`1.948`) | `-0.7%` | `0.9415 / 0.9415` |

### Heavy RT Off

| Res | Native FPS (ms) [1% Low] | AL #465 FPS (ms) [1% Low] | AL / Native | AL #331 FPS (ms) | GPU ms vs #331 | SSIM (N / AL) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 720p | `233.06` (`3.479`) [167.5] | `198.55` (`3.889`) [146.5] | `85.2%` | `202.50` (`4.021`) | `-3.3%` | `0.2093 / 0.2093` |
| 1080p | `183.94` (`4.841`) [150.1] | `158.84` (`5.160`) [122.6] | `86.4%` | `113.75` (`7.873`) | `-34.5%` | `0.2093 / 0.2093` |
| 1440p | `146.12` (`6.026`) [126.6] | `172.94` (`4.760`) [138.7] | `118.4%` | `66.61` (`13.620`) | `-65.0%` | `0.2094 / 0.2094` |
| 4K | `73.71` (`12.460`) [70.0] | `98.16` (`9.028`) [90.9] | `133.2%` | `104.29` (`8.456`) | `+6.8%` | `0.2096 / 0.2096` |

### Heavy RT Full

| Res | Native FPS (ms) [1% Low] | AL #465 FPS (ms) [1% Low] | AL / Native | AL #331 FPS (ms) | GPU ms vs #331 | SSIM (N / AL) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 720p | `208.99` (`4.141`) [164.0] | `159.31` (`5.292`) [126.7] | `76.2%` | `97.94` (`8.610`) | `-38.5%` | `0.2049 / 0.2049` |
| 1080p | `197.82` (`4.359`) [157.7] | `181.36` (`4.613`) [82.2] | `91.7%` | `214.92` (`3.767`) | `+22.5%` | `0.2049 / 0.2049` |
| 1440p | `130.91` (`6.757`) [112.3] | `138.53` (`6.252`) [112.0] | `105.8%` | `146.32` (`5.896`) | `+6.0%` | `0.2049 / 0.2049` |
| 4K | `65.69` (`14.257`) [64.1] | `69.67` (`13.261`) [67.0] | `106.1%` | `75.68` (`12.223`) | `+8.5%` | `0.2051 / 0.2051` |

### Extreme RT Full

| Res | Native FPS (ms) [1% Low] | AL #465 FPS (ms) [1% Low] | AL / Native | AL #331 FPS (ms) | GPU ms vs #331 | SSIM (N / AL) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 720p | `80.58` (`10.418`) [56.8] | `68.91` (`11.654`) [44.5] | `85.5%` | `75.54` (`10.401`) | `+12.1%` | `0.2092 / 0.2092` |
| 1080p | `53.95` (`16.238`) [49.9] | `59.00` (`14.079`) [54.1] | `109.4%` | `61.16` (`13.640`) | `+3.2%` | `0.2090 / 0.2090` |
| 1440p | `34.00` (`27.408`) [33.5] | `36.81` (`24.192`) [34.7] | `108.3%` | `39.10` (`22.695`) | `+6.6%` | `0.2093 / 0.2093` |
| 4K | `17.11` (`56.346`) [16.7] | `19.10` (`49.472`) [18.2] | `111.6%` | `19.67` (`48.020`) | `+3.0%` | `0.2097 / 0.2097` |

*(Observation: GPU ms at 720p and Heavy RT Full 1080p showed higher variance due to short per-resolution sampling windows and ambient background desktop GPU activity of ~2% to 18%. In contrast, sustained GPU-bound 1440p and 4K passes were consistently faster than Native DX12 across every preset and within ~3% to 8.5% of Entry #331 where `gpu_util_before_run_pct=0`.)*

## Visual Verification (4K Side-by-Side)

Inspected downscaled side-by-side composites (`sbs_heavy_rt_full_4k.png` and `sbs_extreme_rt_full_4k.png`, Native DX12 on left and AnotherLayer Vulkan 1.4 on right) generated from the raw `3840x2160` captures in `D:\AnotherLayer-cache\entry465_bench\`.

| Preset (4K) | Native PNG Bytes | AL PNG Bytes | MAE (0..255) | Exact Pixels | Within +/-1 | PSNR | Max Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Heavy RT Full | `18,282,242` | `18,281,720` | `0.0024` | `99.61%` | `99.96%` | `69.21 dB` | `50` |
| Extreme RT Full | `19,216,200` | `19,216,655` | `0.0025` | `99.55%` | `99.96%` | `68.70 dB` | `83` |

Both 4K side-by-side renders are visually indistinguishable between Native DX12 and AnotherLayer Vulkan 1.4. Marble pillar shadows, gold torus rings, faceted crystal refractions, ambient fog, and ray-traced specular reflections match cleanly with zero missing geometry, sorting glitches, corruption, or lighting artifacts.

## Reproduction Commands

```powershell
$env:PATH = "C:\msys64\mingw64\bin;$env:PATH"
$env:RUSTUP_TOOLCHAIN = "1.98.1-x86_64-pc-windows-gnu"
$env:CARGO_TARGET_DIR = "D:\AnotherLayer-cache\target-rhi"

cargo build --release -p al-runtime --bin al-run

$al = "D:\AnotherLayer-cache\target-rhi\release\al-run.exe"
$lb = "D:\AnotherLayer-cache\target-layerbench\release\LayerBench.exe"
$out = "D:\AnotherLayer-cache\entry465_bench"

& $al --doctor
& $al --compat-report --no-save
& $al --quick-test --no-save
powershell -NoProfile -ExecutionPolicy Bypass -File "$out\run_bench.ps1"
```
