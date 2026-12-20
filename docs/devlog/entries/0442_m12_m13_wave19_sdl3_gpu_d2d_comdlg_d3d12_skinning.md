# Entry 0442: M12+M13 Wave 19 (SDL3 SDL_GPU D3D12, Top-Level Direct2D + DirectWrite, ComDlg32, D3D12 cgltf Skeletal Skinning, and Pure Zig Win64 ABI)

Date: 2026-12-20
Branch: `entry442-m12-m13-wave19-sdl3-gpu-d2d-comdlg-d3d12-skinning` (base `14860e8`)

## Summary

Wave 19 expands M12 and M13 verification on CPU-only WSL Lavapipe Vulkan 1.4 (Wayland/WSLg) with 8 new Win64 PE64 binaries spanning 4 distinct stacks: unmodified **SDL3 3.2.30 `SDL_GPU` API (D3D12 backend)** tests (`testgpu_simple_clear`, `testgpu_spinning_cube` using official DXIL SM6.0 shaders in both 1x and 4x MSAA modes, and a textured/lit `DXBC` SM5.0 3D scene), native **Direct2D + DirectWrite** vector showcase and **ComDlg32** lifecycle checks, a **D3D12 multi-instance skeletal skinning viewer** powered by official **cgltf (MIT)** loading Khronos **`CesiumMan.glb`** (22 nodes, 19 joints, 57 animation channels, embedded 1024x1024 progressive JPEG texture), and a **pure Zig 0.15.2** Win64 GUI + graphics tool verifying non-C/C++ PE64 ABI, TLS, and GDI message loops.

Testing uncovered and fixed 3 real runtime/HLE gaps:
1. Top-level Direct2D `ID2D1HwndRenderTarget::EndDraw()` frames were only consumed for child HWNDs inside GDI dialogs and were never presented to Wayland or captured by `--capture`.
2. `IWICImagingFactory::CreateStream` (slot 14) returned `E_NOTIMPL`, blocking in-memory texture decoding via `IWICStream::InitializeFromMemory`.
3. `wic_jpeg.rs` rejected progressive JPEGs (`SOF2`, `0xFFC2`) with `WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT`, which prevented decoding the embedded 1024x1024 texture in Khronos `CesiumMan.glb`.

Only `crates/al-hle/src/d2d1_com.rs`, `crates/al-hle/src/wic_com.rs`, `crates/al-hle/src/wic_jpeg.rs`, `crates/al-runtime/src/linux64_exec.rs`, and this devlog were edited. `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and PRs #89-#90 conflict files (`winhttp_ext.rs`, `tls13.rs`, `websocket.rs`, `gui_apps_batch15.rs`, `symbol_table.rs`) were left untouched.

## Changes Landed

1. **Top-Level Direct2D `ID2D1HwndRenderTarget` Live Wayland Present & Capture (`crates/al-hle/src/d2d1_com.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - Added `D2d1HwndFrame::to_xrgb` and `last_hwnd_frame()` (retained across `WM_DESTROY` cleanup so exit-time PNG capture succeeds even after `DestroyWindow`).
   - Updated `publish_hwnd_frame` on Linux to present non-child HWNDs live via `wgl_wsi_linux::imp::present_gdi_xrgb` when not headless.
   - Updated `linux64_exec.rs` `--capture` fallback (when `total_com_presents == 0` and no WGL frame was captured) to write `last_hwnd_frame()` via `gdi_framebuffer::write_capture_atomic`.
   - Added unit test `hwnd_frame_to_xrgb_and_last_frame_retained_across_destroy`.

2. **Full `IWICStream` Implementation (`crates/al-hle/src/wic_com.rs`)**
   - Wired `IWICImagingFactory::CreateStream` (slot 14) to allocate a real `IWICStream` COM object implementing `IUnknown`, `ISequentialStream`, `IStream`, and `IWICStream` (`IID_ISEQUENTIAL_STREAM`, `IID_ISTREAM`, `IID_IWIC_STREAM`).
   - Implemented `Read`, `Write`, `Seek`, `SetSize`, `CopyTo`, `Commit`, `Revert`, `LockRegion`, `UnlockRegion`, `Stat`, `Clone`, `InitializeFromIStream`, `InitializeFromFilename` (VFS-sandboxed), `InitializeFromMemory` (bounded copy), and `InitializeFromIStreamRegion`.
   - Added unit test `create_stream_initialize_from_memory_and_decode_bmp` verifying zero COM object leaks.

3. **Progressive JPEG (`SOF2`) Decoder (`crates/al-hle/src/wic_jpeg.rs`)**
   - Added ITU-T T.81 progressive JPEG (`0xFFC2`) support covering DC first/refinement scans (single and interleaved multi-component), AC first scans with `EOBRUN`, and AC successive approximation refinement scans (`ah > 0`), with restart marker handling (`RSTm`) and safe dimension/overflow checks.
   - Updated `wic_jpeg` unit tests (`jpeg_decodes_progressive_sof2` using the existing `JPEG_PROG_8X8` fixture).

## Wave 19 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Details | Result & Visual Notes |
| --- | --- | --- |
| `testgpu_simple_clear.exe` | Unmodified official SDL3 3.2.30 `test/testgpu_simple_clear.c`, `SDL_GPU` D3D12 (`640x480`) | `rc=0`, `hle_errors=0`, `presented=10`, `non_black_px=307200`, `12131B`, `sha256=d988dfa54a5b4ff0`. Visually verified solid green clear frame (`63.29 fps`). |
| `testgpu_spinning_cube.exe` | Unmodified official SDL3 3.2.30 `test/testgpu_spinning_cube.c`, `SDL_GPU` D3D12, official DXIL SM6.0 shaders + `D16_UNORM` depth (`640x480`) | `rc=0`, `hle_errors=0`, `alsc_hits=10 alsc_misses=2`, `pso_compiled=1`, `presented=15`, `non_black_px=93738`, `94319B`, `sha256=e5c7e753bd070e13`. Visually verified smooth RGB-interpolated 3D spinning cube with crisp edges and depth occlusion. |
| `testgpu_spinning_cube.exe --msaa` | Same unmodified SDL3 binary with 4x MSAA color target + resolve + `SDL_BlitGPUTexture` (`640x480`) | `rc=0`, `hle_errors=0`, `alsc_hits=12`, `pso_compiled=2`, `presented=15`, `non_black_px=94130`, `96651B`, `sha256=ffddcb6d5060733b`. Visually verified clean resolved cube edges. |
| `sdl3_gpu_textured_lit.exe` | SDL3 3.2.30 `SDL_GPU` D3D12, runtime `d3dcompiler_47` DXBC SM5.0, procedural textures, linear wrap sampler, `D32_FLOAT` depth (`960x640`) | `rc=0`, `hle_errors=0`, `driver=direct3d12`, `alsc_hits=10 alsc_misses=2`, `pso_compiled=1`, `presented=12`, `non_black_px=614400`, `208025B`, `sha256=d8995f95cb43437b`. Visually verified tiled floor, checkered crate with gold diagonal brace, and glossy lit golden torus. |
| `d2d_dwrite_showcase.exe` | Native Win64 `d2d1.dll` + `dwrite.dll` (`960x640`): multi-stop linear and radial gradient brushes, Bezier `ID2D1PathGeometry`, dashed `ID2D1StrokeStyle`, clipped `PushLayer`/`PopLayer` opacity and star mask, `D2D1MakeRotateMatrix`, `IDWriteTextLayout` inline styles | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `d2d1.dll=37`, `non_black_px=614400`, `1844048B`, `sha256=c65b17b5bdd11500`. Visually verified smooth gradients, crisp dashed Bezier ribbon, masked radial-gradient star, rotated badges, and exact inline bold/italic/underline/strikethrough spans. |
| `comdlg32_lifecycle.exe` | Native Win64 `comdlg32.dll` (`GetOpenFileNameW`, `GetSaveFileNameW`, `ChooseColorW`, `ChooseFontW`, `CommDlgExtendedError`) | `rc=0`, `hle_errors=0`, `comdlg32.dll=21`, `COMDLG32_LIFECYCLE_DONE fails=0`. Verified NULL (`CDERR_INITIALIZATION`), bad `lStructSize` (`CDERR_STRUCTSIZE`), v400 (136 B) and full (152 B) `OPENFILENAMEW`, and clean headless cancellation (`err=0`) with hook-enabled structs. |
| `d3d12_cgltf_skinning.exe` | Official `jkuhlmann/cgltf` (MIT) + Khronos `CesiumMan.glb` (22 nodes, 19 joints, 57 anim channels, 3273 verts, 4672 tris, embedded 1024x1024 progressive JPEG via WIC) + D3D12 bone-palette CBV + 3 posed instances (`960x640`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=4`, `pso_compiled=2`, `presented=10`, `non_black_px=614400`, `213779B`, `sha256=461f010c60606995`. Initial run hit `CreateStream=E_NOTIMPL` and `SOF2=0x88982f80` (fallback texture `210060B`, `c308d4cbb2c42a87`); after both fixes, decoded full `1024x1024` embedded JPEG cleanly and rendered 3 tinted animated instances with real CesiumMan blue/green swirl texture. |
| `zig_win32_visualizer.exe` | Pure Zig 0.15.2 (`zig build-exe -target x86_64-windows-gnu`), PE64 ABI, `threadlocal` TLS (`tls_counter=0x107`), Win32 message loop, top-down 32-bit DIB section, GDI Unicode text (`800x520`) | `rc=0` (`ExitProcess`), `hle_errors=0`, `live_com_leaked=0`, `1248683B`, `sha256=b5ac59441192a773`. Visually verified smooth rainbow Lissajous ribbon, 12-band gradient spectral analyzer, studio grid, and crisp Unicode GDI text. |

## Regression Re-Verification (9 Existing Live Wayland Apps)

All 8 visual apps matched Wave 18 PNGs byte-for-byte, and `audio_decoders_probe.exe` passed cleanly:

| App | Status | Size & SHA-256 (vs Wave 18) |
| --- | --- | --- |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `3373583B`, `148123d9cbaded43` (identical) |
| `7zFM.exe` | PASS | `2971723B`, `af8b7128194eb0fc` (identical) |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `47080B`, `663ba0ddcb921fc5` (identical) |
| `nuklear_gdi.exe` | PASS | `1440773B`, `132e864593a426a1` (identical) |
| `libui_drawtext.exe` | PASS | `989033B`, `902bce8fc9b2d50e` (identical) |
| `implot3d_dx12.exe` (`--max-frames 10`) | PASS | `280809B`, `951380d43b102c82` (identical) |
| `microui_demo.exe` (`--max-frames 10`) | PASS | `1440773B`, `63c8374351994341` (identical) |
| `d3d12_obj_pbr.exe` (`hero_sculpture.obj`, `--max-frames 10`) | PASS | `311954B`, `e353467cc4bb8caa` (identical) |
| `audio_decoders_probe.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `xa2=0 wasapi=0 dsound=0 wav_eq_flac=1` |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`849` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- WSL disk usage (`df -h /`): `83G` used, `874G` available (`9%` used; `w19` cache is `56M`)
