# Entry 0470: M12+M13 Wave 28 (Win32 Async I/O + MMap + IOCP E2E, D3D11 GS/HS/DS COM + 4x MSAA Resolve, and Official Sokol & Raylib 5.5 Samples)

Date: 2026-12-21
Branch: `entry470-m12-m13-wave28-real-win32-apps-d3d12-compute-indirect-sokol` (base `c56ff25`)

## Summary

Wave 28 completes four milestones strictly on CPU-only WSL Lavapipe Vulkan 1.4 (Wayland/WSLg) with zero external crates:

1. **D3D11 Geometry, Hull & Domain Shader COM Wiring (`crates/al-hle/src/d3d11_com.rs`, `crates/al-hle/src/d3d12_com.rs`):** While bringing up `d3d11_tess_gs_msaa.exe`, `CreateGeometryShader` (`t[13]`), `CreateHullShader` (`t[16]`), and `CreateDomainShader` (`t[17]`) were `E_NOTIMPL` stubs, and all 12 corresponding `ID3D11DeviceContext` bind methods (`GS*`, `HS*`, `DS*`, plus `ID3D11DeviceContext1` `*SetConstantBuffers1`) were no-ops, with `gs_spirv: None` hardcoded in the PSO builder. Wired full shader creation using official Microsoft GUIDs (`IID_ID3D11_GEOMETRY_SHADER`, `IID_ID3D11_HULL_SHADER`, `IID_ID3D11_DOMAIN_SHADER`), binding-offset shifting (`GS=200`, `HS=400`, `DS=500`, `PS=100`), `GfxPsoCacheKey` updates, deferred command list propagation, stage resource binding collection, and `D3D12ComBridge::set_d3d11_graphics_pso_tessellation` forwarding into `al_rhi::D3d12VkExecutor`. Added unit test `entry470_hs_ds_gs_vtables_and_iids_wired`.
2. **Live Win64 PE64 Win32 Async File I/O, Memory-Mapped Files & IOCP E2E (`win32_async_io_e2e.exe`):** Compiled a native Win64 C binary (Zig 0.15.2) verifying file-backed and anonymous pagefile-backed `CreateFileMappingW` / `MapViewOfFile` / `FlushViewOfFile` / `UnmapViewOfFile` (with persisted-byte reopen check), overlapped `WriteFile` / `ReadFile` / `GetOverlappedResult` cross-block integrity, `CreateIoCompletionPort` / `PostQueuedCompletionStatus` / `GetQueuedCompletionStatus` (FIFO packet matching, `WAIT_TIMEOUT` on empty port, and real file-associated IOCP write completion packet delivery for key `0xCAFEBABE`), and `FindFirstFileW` / `FindNextFileW` / `FindClose` / `GetFileAttributesExW` directory traversal (`*`, `*.txt`, `ERROR_NO_MORE_FILES`, nested directory, and sizes). All assertions passed on the first run (`WIN32_ASYNC_IO_E2E_SUMMARY fails=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=35.04ms`).
3. **Live Win64 PE64 Native D3D11 Geometry Shader Amplification + HS/DS COM + 4x MSAA Resolve (`d3d11_tess_gs_msaa.exe`):** Compiled 10 SM 5.0 shaders with Windows SDK `fxc.exe` (`vs_5_0`, `hs_5_0`, `ds_5_0`, two `gs_5_0`, three `ps_5_0`) and a native Win64 C++ app (Zig 0.15.2). Verified `CreateHullShader`, `CreateDomainShader`, `HSSetShader`/`DSSetShader`, and `HSSetConstantBuffers`/`DSSetConstantBuffers` (`hr=0x00000000`), live Geometry Shader execution (both `d3d11_iso.exe` isolated GS triangle test and full 3D wavy dome with `gs_main` barycentric wireframe + `gs_crest` `[maxvertexcount(6)]` 1-to-2 triangle amplification), and 4x MSAA offscreen color + `D24_UNORM_S8_UINT` depth resolved via `ResolveSubresource` live on Wayland (`960x540`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=10`, `non_black_px=518400`).
4. **7 Brand-New Unmodified Official Sokol & Raylib 5.5 Samples (11 executables):** Built and visually verified 4 new unmodified Sokol samples from `floooh/sokol-samples` (`blend-op-sapp`, `mandelbrot-sapp`, `sdf-sapp`, `triangle-bufferless-sapp`, each on both D3D11 and GLCore33, shaders built with `sokol-shdc.exe --no-gpu`) plus 3 new unmodified Raylib 5.5 examples (`models_mesh_picking`, `textures_npatch_drawing`, `text_font_sdf` linked against cached Zig `libraylib.a` with real copied `resources/` directories).

## Follow-Up Gaps Found (Out of Scope for Entry 0470)

- **`crates/al-shader/src/tessellation.rs` (real `fxc.exe` `hs_5_0` lowering):** Real Microsoft `fxc.exe` emits omitted `hs_control_point_phase` pass-through plus `vForkInstanceID` indexed stores (`o[r0.x + 0].x`) for uniform tessellation factors (compiles in Lavapipe with `res=0`, produces 0 triangles), and split `o0.xyz`/`o0.w` or `hs_join_phase`/`icb` for distinct factors (`vkCreateGraphicsPipelines res=-13`). Left untouched because `crates/al-shader` is outside Entry 0470 scope.
- **Raylib `text_font_sdf` shader version mismatch:** Under WSL Mesa, `sdf.fs` logged `WARNING: SHADER: [ID 5] Link error: error: all shaders must use same shading language version` and fell back to the default shader while keeping the TTF glyph atlas and text crisp (`exit_code=0`, `hle_errors=0`).

## Scope & Files Changed

- `crates/al-hle/src/d3d11_com.rs`
- `crates/al-hle/src/d3d12_com.rs`
- `docs/devlog/entries/0470_m12_m13_wave28_async_io_iocp_d3d11_tess_gs_raylib_sokol.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `crates/al-runtime` were left untouched. Zero external crates added.

## Wave 28 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `win32_async_io_e2e.exe` | Win64 C (Zig 0.15.2), `--no-gpu` | `rc=0`, `WIN32_ASYNC_IO_E2E_SUMMARY fails=0`, `hle_calls=94`, `hle_errors=0`, `live_com_leaked=0`, `wall=35.04ms`. Verified mmap file persistence, anon shm, overlapped cross-block R/W, IOCP FIFO + `WAIT_TIMEOUT` + file packet (`0xCAFEBABE`), and `FindFirstFileW` / `GetFileAttributesExW`. |
| `d3d11_iso.exe` | Win64 C++ D3D11 (`fxc.exe` `vs_5_0`/`gs_5_0`/`ps_5_0`, `640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=1`, `sha256=c31a79571d09efc2`. Visually confirmed displaced orange triangle from live GS + GS CBV. |
| `d3d11_tess_gs_msaa.exe` | Win64 C++ D3D11 (`fxc.exe` SM 5.0, 4x MSAA, `960x540`) | `rc=0`, `hle_calls=147`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=4`, `presented=10`, `wall=326.49ms`, `non_black_px=518400`, `sha256=f66aa88076520d3b`. Visually confirmed crisp studio backdrop, shaded wavy dome, GS barycentric wireframe, and glowing GS crest spikes resolved from 4x MSAA. |
| `blend-op-sapp_d3d11.exe` | Unmodified Sokol `blend-op-sapp.c` (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=26`, `wall=568.09ms`, `non_black_px=462015`, `sha256=ba846db16352b045`. Visually confirmed all 25 blend-op tiles over checkerboard. |
| `blend-op-sapp_gl.exe` | Unmodified Sokol `blend-op-sapp.c` (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=521.77ms`, `non_black_px=461015`, `sha256=daec1909b0590303`. Matches D3D11 capture. |
| `mandelbrot-sapp_d3d11.exe` | Unmodified Sokol `mandelbrot-sapp.c` (`hlsl5`), D3D11 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=26`, `wall=503.95ms`, `non_black_px=222774`, `sha256=310c108d33f605fd`. Visually confirmed crisp fractal detail. |
| `mandelbrot-sapp_gl.exe` | Unmodified Sokol `mandelbrot-sapp.c` (`glsl430`), GLCore33 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=545.71ms`, `non_black_px=222833`, `sha256=b7fbe2b0de94d1a3`. Matches D3D11 capture. |
| `sdf-sapp_d3d11.exe` | Unmodified Sokol `sdf-sapp.c` (`hlsl5`), D3D11 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=26`, `wall=526.52ms`, `non_black_px=262144`, `sha256=2b6fea87bc27f791`. Visually confirmed raymarched glowing Mandelbulb SDF. |
| `sdf-sapp_gl.exe` | Unmodified Sokol `sdf-sapp.c` (`glsl430`), GLCore33 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=507.41ms`, `non_black_px=262144`, `sha256=e76a6e3174321f14`. Matches D3D11 capture. |
| `triangle-bufferless-sapp_d3d11.exe` | Unmodified Sokol `triangle-bufferless-sapp.c` (`hlsl5`), D3D11 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=26`, `wall=505.75ms`, `non_black_px=38400`, `sha256=c7a54f625c45e1cf`. Visually confirmed crisp RGB triangle via `SV_VertexID`. |
| `triangle-bufferless-sapp_gl.exe` | Unmodified Sokol `triangle-bufferless-sapp.c` (`glsl430`), GLCore33 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=505.45ms`, `non_black_px=38400`, `sha256=34fba937c29eb8d2`. Matches D3D11 capture. |
| `models_mesh_picking.exe` | Unmodified Raylib 5.5 (`libraylib.a`, GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=546.62ms`, `non_black_px=359805`, `sha256=06234f1ee15d920b`. Visually confirmed textured turret OBJ model, glowing windows, wireframe sphere, grid, and crisp `123 FPS` text (after copying `resources/` rather than symlinking). |
| `textures_npatch_drawing.exe` | Unmodified Raylib 5.5 (`libraylib.a`, GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=502.60ms`, `non_black_px=359798`, `sha256=3b23b4c6254f4dce`. Visually confirmed reference nine-patch texture and UI text (zero cursor motion collapses live stretched rects at x=0). |
| `text_font_sdf.exe` | Unmodified Raylib 5.5 (`libraylib.a`, GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=514.99ms`, `non_black_px=358925`, `sha256=e2225feb9ffa2bcc`. Visually confirmed full `anonymous_pro_bold.ttf` glyph atlas and text (with noted Mesa shader version link warning fallback). |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (identical to Wave 26 & 27). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=1039bcb503800e46` (identical to Wave 26 & 27). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `wall=224.49ms`, `sha256=663ba0ddcb921fc5` (identical to Wave 26 & 27). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_VFS_CHECK ... fails=0`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (identical to Wave 26 & 27). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=202.73ms`, `sha256=afacc6e5f831f0f8` (identical to Wave 26 & 27). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=131.41ms`, `non_black_px=970830`, `sha256=ab3a47ff831687cb`. Visually verified crisp 4-panel ImGui/ImPlot/ImNodes/ColorTextEdit UI (frame 2). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `mesh_shader_tier=10`, `MESH_PSO hr=0x00000000 stream_bytes=592`, `hle_errors=0`, `live_com_leaked=0`, `wall=104.23ms`, `non_black_px=518400`, `sha256=5eeb2f7316bc3070`. Visually verified crisp 3D octahedra and pillars. |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `raytracing_tier=11`, `CREATE_STATE_OBJECT hr=0x00000000`, `SHADER_IDS rg=1 ms=1 sm=1 hg=1`, `hle_errors=0`, `live_com_leaked=0`, `wall=361.85ms`, `non_black_px=518400`, `sha256=3556f49e175bcc01` (identical to Wave 26 & 27). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=173.07ms`, `non_black_px=537600`, `sha256=3899d69b8d5e1337` (identical to Wave 26 & 27). |
| `audio_decoders_probe.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=264.52ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`991` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 28 test binary cache (`$HOME/.cache/al-test-apps-382/apps/w28`): `178M`
- WSL disk usage (`df -h /`): `85G` used, `872G` available (`9%` used)
