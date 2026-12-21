# Entry 0479: M12+M13 Wave 31 (DXGI sRGB Swapchain Opt-In & RTV Promotion, Pure-Rust GDI+ Vector Graphics, WinMM Audio Visualizer, and Unmodified Sokol Samples)

Date: 2026-12-21
Branch: `entry479-m12-m13-wave31-srgb-swapchain-gdiplus-winmm-apps` (base `ed51618`)

## Summary

Wave 31 closes Entry #476's DXGI sRGB swapchain follow-up, adds a pure-Rust `gdiplus.dll` vector graphics and composition module, verifies live WinMM PCM waveform/spectrum synthesis, runs 6 unmodified upstream Sokol C samples (12 executables across D3D11 and GLCore33), and confirms 10/10 standard regressions strictly on CPU-only WSL Lavapipe Vulkan 1.4 with zero external crates:

1. **DXGI sRGB Swapchain Opt-In & Flip-Model RTV Promotion (`crates/al-hle/src/d3d12_com.rs`, `crates/al-hle/src/d3d11_com.rs`, `crates/al-hle/src/d3d12_com_tests.rs`):**
   - Added `DXGI_FORMAT_R8G8B8A8_UNORM_SRGB` (29), `DXGI_FORMAT_B8G8R8A8_UNORM` (87), `DXGI_FORMAT_B8G8R8A8_UNORM_SRGB` (91), and `dxgi_format_is_srgb()`.
   - Wired `create_swapchain_common()`, `bind_swapchain_hwnd()`, and `dxgi_swapchain_resize_buffers_impl()` into `D3d12VkExecutor::create_swapchain_with_srgb(..., prefer_srgb)` so UNORM swapchains stay UNORM (`srgb = false`) while `UNORM_SRGB` requests and format-changing resizes select sRGB (`srgb = true`).
   - Live verification with Wave 29's `srgb-sapp_d3d11.exe` revealed the standard DXGI flip-model pattern used by Sokol (`sokol_app.h`): the swapchain is created as `DXGI_FORMAT_B8G8R8A8_UNORM` (87) and sRGB encoding is requested on `ID3D11Device::CreateRenderTargetView` with `DXGI_FORMAT_B8G8R8A8_UNORM_SRGB` (91). Added `vk_prefer_srgb` tracking and `D3D12ComBridge::promote_backbuffer_srgb()`, wired from `dev_create_rtv_impl` and `ctx_resolve_subresource_impl` (also promoting matching `Texture2DMsaa` render targets).
   - Re-running `srgb-sapp_d3d11.exe` switched the live swapchain from `VK_FORMAT_44` (center RGB `(127, 64, 64)`) to `VK_FORMAT_50` (`VK_FORMAT_B8G8R8A8_SRGB`, center RGB `(187, 138, 137)`), matching `srgb-sapp_gl.png` (`(187, 138, 137)`) identically.
   - Added unit test `entry479_dxgi_srgb_swapchain_format_opt_in` covering helper classification, live Lavapipe `B8G8R8A8_UNORM` vs `B8G8R8A8_UNORM_SRGB`, and `ResizeBuffers` toggling into `R8G8B8A8_UNORM_SRGB`.

2. **Pure-Rust Win64 GDI+ Vector Graphics & Composition (`crates/al-hle/src/win64_os_ext/gdiplus_vec.rs`, `gdi_framebuffer.rs`, `mod.rs`, `symbol_table.rs`):**
   - Built a zero-dependency GDI+ Flat API module (110 new `gdiplus.dll` exports alongside the existing startup/bitmap exports in `gui_apps_batch2` and `gui_apps_batch10`, zero duplicates) covering `Graphics` lifecycle, `Save`/`Restore`, clip rects, 2D affine `Matrix` and world transforms, solid and multi-stop `LinearGradientBrush`, `GdipCloneBrush`, pens (width, dash styles, caps, joins), `GraphicsPath` (lines, polygons, rectangles, ellipses, arcs, pies, cubic Beziers), anti-aliased scanline fill and SDF stroke rasterization with SourceOver/SourceCopy alpha compositing, and SFNT TrueType vector text drawing/measurement reusing `dwrite_com::parse_sfnt_font` + `dwrite_com::glyph::rasterize_outline_matrix`.
   - Added `surface_size()` and `with_surface_pixels_mut()` on `GdiFramebufferStore` so GDI+ composites directly onto the live Win32 DC surface without copying the full framebuffer on every draw call.
   - Built `gdiplus_vector_studio.exe` (Win64 C++ PE64 via Zig 0.15.2 using standard `<gdiplus.h>` C++ classes). First live run caught 1 missing import (`gdiplus.dll!GdipCloneBrush`), which was implemented and registered cleanly. Visual inspection of `gdiplus_vector_studio.png` confirmed the gradient banner, rounded pill badge, 3-stop Bezier wave with dashed guide and rounded caps, alpha-composited Venn circles, clipped diagonal stripes, 4-slice donut pie chart, 12-petal transformed starburst, SFNT serif italic typography with exact `MeasureString: 331.5 x 28.2 px fitted=27 lines=1` box, rotated gradient stamp text, and golden star polygon.
   - Added unit test `entry479_gdiplus_vector_blend_gradient_bezier_and_text`.

3. **Native Win64 WinMM Audio & Waveform Visualizer (`winmm_audio_visualizer.exe`):**
   - Built a Win64 C PE64 app (Zig 0.15.2) calling `timeBeginPeriod(1)`, `timeGetTime()`, `waveOutGetNumDevs()`, `waveOutOpen`, `waveOutPrepareHeader`, `waveOutWrite`, `waveOutReset`, `waveOutUnprepareHeader`, `waveOutClose`, and `timeEndPeriod(1)` on a 44.1 kHz 16-bit stereo Cmaj7 PCM chord (4 buffers).
   - Verified every WinMM call returned `0` (`devs=1 begin=0 open=0 prep_err=0 write_err=0 unprep_err=0 close=0 end=0`). Visually inspected `winmm_audio_visualizer.png` via `read_file` (caught and fixed a 1-character `TextOutW` length typo that showed a trailing `?` and replaced non-ASCII bullet glyphs with `-`). Re-capture is spotless.

4. **6 Unmodified Upstream Sokol C Samples (12 executables):**
   - Compiled 6 distinct unmodified samples from `floooh/sokol-samples` not yet tested in Waves 28-30 (`mrt-sapp`, `offscreen-msaa-sapp`, `instancing-compute-sapp`, `shadows-sapp`, `texcube-sapp`, `srgb-msaa-sapp`), each compiled for both D3D11 (`hlsl5`) and GLCore33 (`glsl430`) via `sokol-shdc.exe` running inside `al-run --no-gpu`.
   - All 12 executables exited with `rc=0`, `hle_errors=0`, `live_com_leaked=0`. Visually inspected every single PNG via `read_file`. Five of six D3D11/GLCore33 pairs match closely (`mrt-sapp`, `offscreen-msaa-sapp`, `instancing-compute-sapp`, `shadows-sapp`, `texcube-sapp`).

5. **10/10 Standard Regression Re-Verification:**
   - Re-ran all 10 standard Wayland and audio regression apps (`7zFM.exe`, `Notepad3.exe`, `CactusViewer.exe`, `sqlite3_win32_browser.exe`, `comctl32_inspector.exe`, `d3d12_imgui_workstation.exe`, `d3d12_mesh_shader_scene.exe`, `d3d12_dxr_pipeline_scene.exe`, `zig_mt_workstation.exe`, `audio_decoders_probe.exe`) with 10/10 passing and 9/9 bit-for-bit identical PNG SHA256 hashes vs Wave 30.

## Follow-Up Gap Found (Out of Scope for Entry 0479)

- **`srgb-msaa-sapp_d3d11.exe` (`blits=0` on direct MSAA resolve to swapchain backbuffer):** Both `srgb-msaa-sapp_d3d11.exe` and `srgb-msaa-sapp_gl.exe` exit cleanly (`rc=0`, `hle_errors=0`, `live_com_leaked=0`), and the D3D11 swapchain promotes cleanly to `fmt=VK_FORMAT_50`. However, `srgb-msaa-sapp_d3d11.png` reports `blits=0` and shows only the cleared background `(56, 69, 93)` instead of the resolved sRGB triangle (`(187, 138, 137)` in `srgb-msaa-sapp_gl.png`). Diagnosing `ResolveSubresource` presentation into a swapchain backbuffer requires inspecting `crates/al-rhi`, which is outside Entry 0479 scope.
- **Note on headless capture exit for interactive GDI apps:** `gdiplus_vector_studio.exe` and `winmm_audio_visualizer.exe` render cleanly onto `AL_GDI_CAPTURE_PATH` and exit `0` when `WM_PAINT` delivers twice, though `timeout 15` was needed in scripted batch runs when only one paint fired in the event loop (same behavior as `7zFM.exe`, `Notepad3.exe`, and `sqlite3_win32_browser.exe`).

## Scope & Files Changed

- `crates/al-hle/src/d3d12_com.rs`
- `crates/al-hle/src/d3d11_com.rs`
- `crates/al-hle/src/d3d12_com_tests.rs`
- `crates/al-hle/src/win64_os_ext/gdi_framebuffer.rs`
- `crates/al-hle/src/win64_os_ext/gdiplus_vec.rs` (new)
- `crates/al-hle/src/win64_os_ext/mod.rs`
- `crates/al-runtime/src/linux64_exec/symbol_table.rs`
- `docs/devlog/entries/0479_m12_m13_wave31_srgb_swapchain_gdiplus_winmm_apps.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `xtask` were left untouched. Zero external crates added.

## Wave 31 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `srgb-sapp_d3d11.exe` (w29 re-run) | Unmodified Sokol (`hlsl5`), D3D11 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `fmt=VK_FORMAT_50`, `presented=31`, `blits=31`, `wall=563.11ms`, `non_black_px=38400`, `center=(187,138,137)`, `sha256=01ce65537e3ea12b` (pre-fix: `VK_FORMAT_44`, `center=(127,64,64)`, `sha256=8b59549649120bca`). Visually matches GLCore33. |
| `srgb-sapp_gl.exe` (w29 re-run) | Unmodified Sokol (`glsl430`), GLCore33 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=566.19ms`, `non_black_px=38400`, `center=(187,138,137)`, `sha256=2182ad0047bdae86`. Exact center RGB parity with D3D11. |
| `gdiplus_vector_studio.exe` | Win64 C++ `<gdiplus.h>` PE64 (`1024x768`) | Captured cleanly (`non_black_px=786432`, `sha256=230ea104a5bb1531`). Visually confirmed gradient banner, cubic Bezier wave, dashed guide, alpha Venn circles, clipped stripes, pie chart, 12-petal starburst, SFNT typography, `MeasureString` box, rotated gradient text, and star polygon. |
| `winmm_audio_visualizer.exe` | Win64 C `winmm.dll` + GDI PE64 (`960x560`) | Standalone probe `rc=0`, `devs=1 begin=0 open=0 prep_err=0 write_err=0 unprep_err=0 close=0 end=0`, `non_black_px=537600`, `sha256=0232f2e021eec716`. Visually confirmed stereo coral/teal oscilloscope and DFT spectrum bars with clean ASCII labels. |
| `mrt-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=3`, `presented=31`, `wall=645.40ms`, `non_black_px=480000`, `center=(178,178,178)`, `sha256=48b6ed292ed145dd`. Visually confirmed MRT cubes + 3 RGB mini debug views. |
| `mrt-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=620.40ms`, `non_black_px=480000`, `center=(178,178,178)`, `sha256=f3d3d2ceb9028b12`. Matches D3D11. |
| `offscreen-msaa-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=2`, `presented=31`, `wall=597.90ms`, `non_black_px=480000`, `center=(54,54,54)`, `sha256=0f4b9ac54cf28ac9`. Visually confirmed MSAA-resolved donut of mini-donuts. |
| `offscreen-msaa-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=585.67ms`, `non_black_px=480000`, `center=(55,55,55)`, `sha256=860e275f2ddd37c4`. Matches D3D11. |
| `instancing-compute-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=3`, `presented=31`, `wall=588.85ms`, `non_black_px=480000`, `sha256=d47c1046e51475f1`. Visually confirmed compute-shader swirling cube particle fountain. |
| `instancing-compute-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `non_black_px=480000`, `sha256=fff526010026c34c`. Matches D3D11 (frame phase offset). |
| `shadows-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=3`, `presented=31`, `wall=612.30ms`, `non_black_px=480000`, `center=(172,172,231)`, `sha256=90c597faa6ed72a2`. Visually confirmed shadow-mapped cube + depth inset. |
| `shadows-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=596.50ms`, `non_black_px=480000`, `center=(172,172,230)`, `sha256=d6bf13a29a72a162`. Matches D3D11. |
| `texcube-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=1`, `presented=31`, `wall=569.71ms`, `non_black_px=430196`, `sha256=d0b5eabc950c900c`. Visually confirmed orange/blue/green checkerboard cube. |
| `texcube-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=580.84ms`, `non_black_px=429562`, `sha256=3a8e00391b147637`. Matches D3D11. |
| `srgb-msaa-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `fmt=VK_FORMAT_50`, `presented=31`, `blits=0`, `wall=551.22ms`, `non_black_px=307200`, `center=(56,69,93)`, `sha256=45344f8f617d23d4`. Documented follow-up gap on direct MSAA resolve to swapchain backbuffer. |
| `srgb-msaa-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=566.46ms`, `non_black_px=307200`, `center=(187,138,137)`, `sha256=80c7e509cb2e9c6d`. Visually confirmed bright MSAA sRGB triangle. |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Wave 30). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Wave 30). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `wall=288.29ms`, `sha256=663ba0ddcb921fc5` (MATCH vs Wave 30). |
| `sqlite3_win32_browser.exe` | PASS | `SQLITE3_VFS_CHECK ... fails=0`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Wave 30). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=210.80ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Wave 30). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=14`, `wall=384.02ms`, `sha256=9f0e7399d8a2e0ca` (MATCH vs Wave 30). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=6`, `wall=158.05ms`, `sha256=0321575f716cb27f` (MATCH vs Wave 30). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=4`, `wall=460.05ms`, `sha256=3556f49e175bcc01` (MATCH vs Wave 30). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=184.29ms`, `sha256=3899d69b8d5e1337` (MATCH vs Wave 30). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=301.20ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`994` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`201` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 31 test binary cache (`$HOME/.cache/al-test-apps-382/apps/w31`): `54M`
- WSL disk usage (`df -h /`): `86G` used, `870G` available (`9%` used)
