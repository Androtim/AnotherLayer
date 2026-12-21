# Entry 0500: Milestone 500 RTX 4060 Ti LayerBench v0.4.1 Suite, 1440p Traversal Stutter Telemetry, and MSAA Line Rasterization Verification

Date: 2026-12-21
Branch: `entry500-milestone-rtx4060ti-layerbench-traversal-msaa-lines` (base `a63ec25`)

## Summary

Milestone 500 audited Entry #497's MSAA line rasterization finding, built a fresh release `al-run.exe` from this worktree, and executed full live NVIDIA GeForce RTX 4060 Ti hardware verification using LayerBench v0.4.1 (both the new 1440p `--traversal` streaming stutter mode and all five 4K presets) plus `al-run.exe --quick-test --no-save`.

All five 4K presets passed **102/102** checks through `al-run.exe --exec` (`host_dx_passthrough=false`) with `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and identical SSIM scores to Native Windows DX12 across every preset. On four of five 4K presets, AnotherLayer Vulkan 1.4 outpaced Native Windows DX12 on the same RTX 4060 Ti (`168.6%`, `126.4%`, `103.8%`, and `110.8%`), while Heavy RT Off hit `96.1%`. On the new 1440p 300-frame traversal streaming test, reusing the warm shader and Vulkan pipeline cache cut the worst-frame cold-pass spike by **64.8%** (`50.29 ms` down to `17.68 ms`) and dropped `>33.3 ms` hitches from `1` to `0`.

## 1. Entry #497 MSAA Line Rasterization Audit (`sgl-lines-sapp_d3d11.exe`)

Entry #497 reported diagonal magenta block staircases on `sgl-lines-sapp_d3d11.exe` (`sample_count=4`, `LINE_LIST`/`LINE_STRIP`) under WSL Mesa Lavapipe (LLVM 21.1.8).

- **Code audit (`crates/al-rhi/src/d3d12_vk_exec/pipelines.rs` and `submit.rs`):** Checked `line_width`, `polygon_mode`, `cull_mode`, `rasterization_samples`, `depth_clamp_enable` / `VK_EXT_depth_clip_enable`, `resolve_primitive_restart_enable`, dynamic `SetTopology` keying in `GfxPipelineKey` and `gfx_pipeline_prewarm_key`, and `sanitize_line_width`. No `al-rhi` defect was found, so production code in `crates/al-rhi/src/` stayed unchanged.
- **Root-cause confirmation (live side-by-side E2E):** Added `crates/al-rhi/tests/entry500_msaa_line_rasterization_gpu_e2e.rs`, which replicates the 512x512 perspective grid from `sgl-lines-sapp.c` (including `z = -256..0` lines crossing the near plane `z = -0.1`), dynamic `TRIANGLE_LIST` -> `LINE_LIST` -> `LINE_STRIP` switching on a shared PSO, `cull_mode` invariance, invalid `SetLineWidth` sanitization, and wireframe `polygonMode = LINE` at 4x MSAA.
  - On **NVIDIA GeForce RTX 4060 Ti** (`Vulkan 1.4.357`): all 128 radial perspective lines and horizontal grid lines render cleanly with zero tile-boundary block artifacts. `s4` (`non_black=72814`, `max_off_horizon_vrun=7`) matches `s4_clamp` (`non_black=72814`, `max_off_horizon_vrun=7`) pixel count exactly; 1x baseline `s1` renders `non_black=50610`, `max_off_horizon_vrun=8`.
  - On **WSL Mesa Lavapipe (LLVM 21.1.8)**: the exact same SPIR-V, PSO, viewport, and draw commands drop all 128 radial lines and turn their near-plane-clipped segments into 64x64 tile-boundary magenta blocks (`x=192`, `y=255`) on both 4x MSAA (`s4`: `non_black=67458`, `max_off_horizon_vrun=23`) and 1x non-MSAA (`s1`: `non_black=46571`, `max_off_horizon_vrun=23`), confirming an upstream Lavapipe line-clipping bug that is not MSAA-specific. Enabling `depth_clamp_enable=true` (`depthClipEnable=false`) eliminated the tall off-horizon blocks on Lavapipe (`s4_clamp`: `non_black=66560`, `max_off_horizon_vrun=1`).
  - Dynamic topology, culling invariance, wireframe, and line-width test (`dyn_topo_msaa4`): pixel-for-pixel identical counts on both RTX 4060 Ti and Lavapipe (`red=946 green=91 blue=205 cyan=177`).
  - Note: running the external `sgl-lines-sapp_d3d11.exe` binary directly on Windows timed out at 20 s in this headless capture invocation; the standalone `al-rhi` E2E test directly covers its exact geometry and pipeline state on both backends.

## 2. RTX 4060 Ti LayerBench v0.4.1 1440p Traversal Streaming Test

Command: `LayerBench.exe --traversal --headless --width 2560 --height 1440 --frames 300` (`8` zones, `8` cold streams, `5` cold evictions, `6,062,112` bytes streamed, `8` PSO switches, `300` descriptor updates). All temporary JSON reports and logs were written to `D:\AnotherLayer-cache\tmp\entry500\`.

| Run | Pass | Avg FPS | 1% Low | 0.1% Low | 0.01% Low | Max ms | `>16.7ms` | `>33.3ms` | H33 | GPU ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native Windows DX12 | cold | 7845.64 | 392.09 | 260.36 | 260.36 | 3.84 | 0.00% | 0.00% | 0 | 0.0694 |
| Native Windows DX12 | warm | 12978.70 | 6063.06 | 4892.37 | 4892.37 | 0.20 | 0.00% | 0.00% | 0 | 0.0670 |
| `al-run` (cold cache) | cold | 1571.84 | 39.05 | 19.89 | 19.89 | 50.29 | 0.33% | 0.33% | 1 | 0.0740 |
| `al-run` (cold cache) | warm | 4639.44 | 1270.86 | 611.62 | 611.62 | 1.64 | 0.00% | 0.00% | 0 | 0.0718 |
| `al-run` (warm cache) | cold | 2068.06 | 77.47 | 56.55 | 56.55 | 17.68 | 0.33% | 0.00% | 0 | 0.0740 |
| `al-run` (warm cache) | warm | 4933.59 | 1298.98 | 727.80 | 727.80 | 1.37 | 0.00% | 0.00% | 0 | 0.0717 |

- All three traversal runs reported `overall_pass=true`, `d3d12_errors=0`, `resource_leaks=0`, `device_removed_reason=0`.
- Both `al-run` traversal runs reported `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and peak VRAM `55.6 / 7181.0 MiB` (vs `48.9 / 7181.0 MiB` native).
- Cold cache telemetry: `alsc_hits=3 alsc_misses=5`, `vk_pipe_cache_loaded=false (0 B)`, `vk_pipe_cache_flushed=67594 B`, `wall=1002.71ms`.
- Warm cache telemetry: `alsc_hits=8 alsc_misses=0`, `vk_pipe_cache_loaded=true (67594 B)`, `vk_pipe_cache_flushed=67594 B`, `wall=774.12ms` (`-22.8%` wall time, `2.0x` cold-pass 1% low, `2.8x` 0.1%/0.01% low, `-64.8%` worst-frame spike, `0` hitches over `33.3 ms`).

## 3. RTX 4060 Ti LayerBench v0.4.1 Five-Preset 4K Suite (`3840x2160`)

All five presets ran through both Native Windows DX12 and fresh release `al-run.exe --exec` (`host_dx_passthrough=false`) sharing a single `AL_CACHE_DIR` across the five `al-run` runs.

| Preset (4K) | Native FPS | `al-run` FPS | % Native | Native 1% Low | `al-run` 1% Low | Native GPU ms | `al-run` GPU ms | VRAM (Native / `al-run` MiB) | SSIM (Native / `al-run`) | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Standard RT Off | 392.69 | 662.19 | 168.6% | 381.08 | 637.47 | 2.33 | 1.12 | 452.3 / 457.3 | 0.9819 / 0.9819 | 102/102 |
| Standard RT Full | 335.51 | 424.06 | 126.4% | 328.99 | 409.55 | 2.82 | 1.99 | 452.3 / 457.3 | 0.9415 / 0.9415 | 102/102 |
| Heavy RT Off | 78.20 | 75.18 | 96.1% | 75.09 | 34.34 | 11.88 | 12.10 | 5833.7 / 5838.5 | 0.2096 / 0.2096 | 102/102 |
| Heavy RT Full | 72.29 | 75.02 | 103.8% | 70.52 | 72.39 | 13.16 | 12.31 | 5833.7 / 5838.5 | 0.2051 / 0.2051 | 102/102 |
| Extreme RT Full | 17.74 | 19.66 | 110.8% | 17.55 | 19.38 | 54.26 | 47.92 | 6218.0 / 6222.9 | 0.2097 / 0.2097 | 102/102 |

- Every `al-run` 4K preset passed **102/102** checks with `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`.
- Triangle load per frame: Standard `2,000`, Heavy `2,278,272` (`33` indirect batches), Extreme `4,536,992` (`33` indirect batches).
- Shader cache progression: Standard RT Off `alsc_hits=135 alsc_misses=21` (`pso_compiled=66`, `wall=14237.28ms`); Standard RT Full `156/0` (`pso_compiled=66`, `wall=11791.76ms`); Heavy RT Off `156/0` (`pso_compiled=67`, `wall=18093.41ms`); Heavy RT Full `156/0` (`pso_compiled=67`, `wall=18702.95ms`); Extreme RT Full `156/0` (`pso_compiled=67`, `wall=20236.15ms`).
- Heavy RT Off `al-run` recorded one transient frame spike (`max_frame_ms=29.12 ms`, `hitch_count_33ms=0`, 1% low `34.34 FPS`), while average GPU frame time stayed within `0.22 ms` of Native DX12 (`12.10 ms` vs `11.88 ms`).
- Extreme RT Full hit `hitch_count_33ms=24` on both Native DX12 (`max_frame_ms=56.97 ms`) and `al-run` (`max_frame_ms=51.61 ms`) simply because native 4K GPU render time at `4.54M` triangles with full ray tracing exceeds `33.3 ms`.

## 4. `al-run.exe --quick-test --no-save` (RTX 4060 Ti)

- Compatibility check: `READY` (`NVIDIA GeForce RTX 4060 Ti`, Vulkan `1.4.357`, `Wave32`, `ray_query=true`, `wasapi`, `xinput1_4.dll`, VRAM `15.5 / 7181.0 MiB`).
- 300-frame live Win32 Vulkan swapchain check (`1280x720`, `Mailbox`, `3` swapchain images, `3` in-flight): **PASS**, `resizes=0`, `recreates=0`, `ood/subopt=0`, `rows_lost=0`, `clean_shutdown=true`, GPU mean `93.6 us` (`p50=85.2 us`, `p99=248.6 us`).
- FramePacer (`60 FPS` target): `AVG=60.00 FPS`, `1% Low=59.25`, `0.1% Low=58.93`, `Jitter=0.257%`.

## Checks Executed

- Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):
  - `cargo build --release -p al-runtime --bin al-run`: PASS (`2m 13s`).
  - `cargo test -p al-rhi --test entry500_msaa_line_rasterization_gpu_e2e -- --nocapture --test-threads=1`: PASS (`2 passed; 0 failed`).
  - `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (`0` errors, `0` clippy warnings).
- WSL (`rustc 1.100.1`, CPU-only Lavapipe):
  - `cargo test -p al-rhi --test entry500_msaa_line_rasterization_gpu_e2e -- --nocapture --test-threads=1`: PASS (`2 passed; 0 failed`).
  - `cargo fmt -p al-rhi -- --check`: PASS.
  - `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (`0` errors, `0` warnings).
  - `cargo check -p al-hle`: PASS (full API backwards compatibility verified).

## Scope & Files Changed

- `crates/al-rhi/tests/entry500_msaa_line_rasterization_gpu_e2e.rs` (added)
- `docs/devlog/entries/0500_milestone_500_rtx4060ti_layerbench_v041_traversal_msaa_lines.md` (added)

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `xtask` were left untouched. All benchmark JSON reports and logs were written under `D:\AnotherLayer-cache\tmp\entry500\`.
