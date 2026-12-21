# Entry 0493: M12+M13 Wave 35 (D3D12 ResolveQueryData Readback Fix, Multi-Viewport + RT-Array + Queries App, and 18 Unmodified Sokol/Raylib Binaries)

Date: 2026-12-21
Branch: `entry493-m12-m13-wave35-d3d12-multivp-queries-sokol-raylib-apps` (base `ac3a0de`)

## Summary

Wave 35 built and ran a new native Win64 C++ D3D12 proof app (`d3d12_multivp_queries_app.exe`) exercising multi-viewport `RSSetViewports` + independent `RSSetScissorRects` (`SV_ViewportArrayIndex`), 4-slice layered `Texture2DArray` rendering (`SV_RenderTargetArrayIndex`), occlusion/binary-occlusion queries, and timestamp queries; caught and fixed a real `al-hle` bug where `RecordedD3d12Op::ResolveQueryData` failed to enqueue CPU-readable `READBACK` destination buffers; verified 18 brand-new unmodified official upstream C/C++ sample binaries (5 distinct Sokol samples across D3D11 and GLCore33 plus 8 distinct Raylib 5.5 examples, 13 distinct samples total); and re-verified 10/10 standard regressions with bit-for-bit identical PNG SHA256 hashes vs Wave 34. All Wave 35 binaries, sources, and captures were kept on `D:\` (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w35`, `331M`) to keep `C:\` and WSL `ext4.vhdx` flat.

1. **`ResolveQueryData` Readback Fix in `crates/al-hle/src/d3d12_com.rs`:**
   - Before the fix, `d3d12_multivp_queries_app.exe` returned monotonic timestamps (`ts=(35666691319576,35666693128941,35666694830355)`) from `al-rhi`'s `resolved_queries` fallback vector, while `OCCLUSION` and `BINARY_OCCLUSION` resolved directly on the GPU via `vkCmdCopyQueryPoolResults` into the `READBACK` buffer came back as all zeros (`occ=(0,0) bin=(0,0)`).
   - Added `maybe_queue_readback(&st.resources, *dst_res_id, &mut seen_readback_ids, &mut readback_targets)` in the `RecordedD3d12Op::ResolveQueryData` replay arm in `crates/al-hle/src/d3d12_com.rs` so CPU-readable query destination buffers (`heap_kind` 3 or 4) are copied back to guest memory after GPU execution.
   - Added unit test `entry493_resolve_query_data_queues_readback_target` in `crates/al-hle/src/d3d12_com_tests.rs` verifying readback queueing for `READBACK` (`3`) and custom CPU-readable (`4`) heaps, exclusion of `DEFAULT` (`1`) heaps, and deduplication via `seen_readback_ids`.

2. **Native Win64 C++ Proof (`d3d12_multivp_queries_app.exe`):**
   - Compiled under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w35` with Windows SDK `10.0.22000.0` `fxc.exe` SM5 shaders and Zig 0.15.2.
   - Uses `ID3D12Device::CreateQueryHeap` (`D3D12_QUERY_HEAP_TYPE_OCCLUSION` and `D3D12_QUERY_HEAP_TYPE_TIMESTAMP`), `GetTimestampFrequency`, `BeginQuery`/`EndQuery`/`ResolveQueryData` directly to `READBACK` buffers, 4-slice `Texture2DArray` RTVs + `SV_RenderTargetArrayIndex` geometry shader pass, and 4-quadrant `RSSetViewports(4, ...)` + inset `RSSetScissorRects(4, ...)` + `SV_ViewportArrayIndex` geometry shader pass.
   - Also cleared depth before the `BINARY_OCCLUSION` draw so the second visible `z=0.25` quad is not depth-rejected by the first `z=0.25` quad under `DepthFunc = LESS`.
   - Final run result: `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=309.98ms`, `occ=(4096,0)`, `bin=(4096,0)`, `ts=(35943440272426,35943442722627,35943443789672)`, `freq=1000000000`, `sha256=263e8b33e10aecac`. Visually verified 4 crisp checkerboard quadrants (crimson, emerald, royal blue, amber) with dark 10px scissor borders and 4 distinct composited `Texture2DArray` slice interiors (yellow/blue, pink/magenta, cyan/green, blue/brown).

3. **18 Brand-New Unmodified Official Upstream C/C++ Binaries (13 Distinct Samples):**
   - **5 Sokol samples x D3D11 (`hlsl5`) + GLCore33 (`glsl430`) = 10 binaries** (compiled with `sokol-shdc.exe` inside `al-run --no-gpu` and Zig 0.15.2): `cube-sapp`, `dyntex-sapp`, `image-copy-sapp`, `shapes-transform-sapp`, `staging-sapp`. (Note: `dyntex3d-sapp`, `texview-sapp`, and `blend-playground-sapp` require `cimgui.h`, which is not included in the shared minimal stub headers, so they were skipped.)
   - **8 Raylib 5.5 C examples = 8 binaries** (compiled with `-DPLATFORM_DESKTOP` for `glsl330` matching desktop `libraylib.a`): `models_point_rendering`, `models_yaw_pitch_roll`, `shaders_hybrid_render`, `shaders_lightmap`, `shaders_multi_sample2d`, `shaders_palette_switch`, `shaders_simple_mask`, `shaders_write_depth`.
   - Note from visual audit: the initial Raylib build omitted `-DPLATFORM_DESKTOP`, causing `shaders_palette_switch` and `shaders_multi_sample2d` to load `glsl100` shaders that failed to link against desktop Raylib's GLSL 330 default vertex shader. Rebuilding the 6 shader examples with `-DPLATFORM_DESKTOP` eliminated all shader warnings and produced crisp expected output across all 6 captures.
   - 18/18 ran cleanly with `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, and every single captured PNG was visually inspected.

4. **10/10 Standard Regression Re-Verification:**
   - Re-ran all 10 standard Wayland and audio regression apps: 10/10 pass with exact bit-for-bit identical PNG SHA256 hashes vs Wave 34 (`7zFM`, `Notepad3`, `CactusViewer`, `sqlite3_win32_browser`, `comctl32_inspector`, `d3d12_imgui_workstation`, `d3d12_mesh_shader_scene`, `d3d12_dxr_pipeline_scene`, `zig_mt_workstation`) plus `audio_decoders_probe` (`SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`).

## Unit Tests Added

- `crates/al-hle/src/d3d12_com_tests.rs`: added `entry493_resolve_query_data_queues_readback_target`.

## Scope & Files Changed

- `crates/al-hle/src/d3d12_com.rs` (+6 lines)
- `crates/al-hle/src/d3d12_com_tests.rs` (+41 lines)
- `docs/devlog/entries/0493_m12_m13_wave35_d3d12_multivp_queries_sokol_raylib_apps.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `xtask` were left untouched. Zero external crates added.

## Wave 35 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `d3d12_multivp_queries_app.exe` | Win64 C++ D3D12 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=309.98ms`, `occ=(4096,0)`, `bin=(4096,0)`, `ts=(35943440272426,35943442722627,35943443789672)`, `freq=1000000000`, `sha256=263e8b33e10aecac`. 4 distinct checkerboard quadrants with inset scissor borders and 4 composited `Texture2DArray` slices. |
| `cube-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=734.34ms`, `sha256=20bfb8e198d533aa`. Rotating colored 3D cube. |
| `cube-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=826.40ms`, `sha256=6bed675c10c212be`. Matches D3D11 (slight rotation delta). |
| `dyntex-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=809.23ms`, `sha256=3f84fcb185447ac4`. Live cellular automata dynamic texture on rotating cube. |
| `dyntex-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=837.66ms`, `sha256=cb94354ee0e7576b`. Matches D3D11. |
| `image-copy-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=712.91ms`, `sha256=2f0acc67a8177cd0`. First 2 offscreen-copied tiles populated (`non_black_px=8192`). |
| `image-copy-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=787.31ms`, `sha256=0751c3d6c2d97c48`. Matches D3D11 (`non_black_px=8192`). |
| `shapes-transform-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=846.89ms`, `sha256=247d045da1225475`. Transformed torus, sphere, cylinder, box + yellow debugtext. |
| `shapes-transform-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=888.20ms`, `sha256=ceaaeb021ff99a2c`. Matches D3D11. |
| `staging-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=838.33ms`, `sha256=7b8c019ef86a84b6`. Checkered box and sphere uploaded via staging buffers. |
| `staging-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=840.31ms`, `sha256=c06236986c4fe1d3`. Matches D3D11. |
| `models_point_rendering.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=409.15ms`, `sha256=ce9c8801a79f7edc`. Crisp wireframe sphere + `DrawModelPoints()` count HUD. |
| `models_yaw_pitch_roll.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=851.50ms`, `sha256=72d16dc8940f3f35`. Textured biplane model over 3D grid with controls overlay. |
| `shaders_hybrid_render.exe` | Unmodified Raylib 5.5 GLSL 330 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=952.74ms`, `sha256=d878efa4723eb9f9`. Raymarched checker floor + shadow cone depth-composited with raster cubes. |
| `shaders_lightmap.exe` | Unmodified Raylib 5.5 GLSL 330 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=884.32ms`, `sha256=6c3b8e964183acd3`. Multi-colored baked lightmap on floor tiles + 10x10 preview. |
| `shaders_multi_sample2d.exe` | Unmodified Raylib 5.5 GLSL 330 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=814.17ms`, `sha256=0f4b385002e58e6b`. Smooth red-to-blue gradient mixing `texture0` and `texture1` at divider `0.5`. |
| `shaders_palette_switch.exe` | Unmodified Raylib 5.5 GLSL 330 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=826.80ms`, `sha256=1c85b1580927ada8`. Crisp 8-stripe 3-BIT RGB palette via `uniform ivec3 palette[8]`. |
| `shaders_simple_mask.exe` | Unmodified Raylib 5.5 GLSL 330 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=839.05ms`, `sha256=79cd74b585def228`. Procedural masked cube and torus cutout over white octagon and blue grid. |
| `shaders_write_depth.exe` | Unmodified Raylib 5.5 GLSL 330 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=807.10ms`, `sha256=dab4da7c9f2241ff`. Custom shader depth sorting between purple cube, yellow cube, and 3D grid. |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Wave 34). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Wave 34). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=460.74ms`, `sha256=663ba0ddcb921fc5` (MATCH vs Wave 34). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Wave 34). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=445.36ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Wave 34). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=579.82ms`, `sha256=df4839aa9cb1db58` (MATCH vs Wave 34). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=246.05ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Wave 34). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=445.71ms`, `sha256=3556f49e175bcc01` (MATCH vs Wave 34). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=360.87ms`, `sha256=3899d69b8d5e1337` (MATCH vs Wave 34). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=312.10ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors, `rustc 1.100.1`)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`1000` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`201` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 35 test binary cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w35`): `331M`
- WSL disk usage (`df -h /`): `88G` used, `868G` available (`10%` used)
