# Entry 0436: M12+M13 Wave 17 (Official NanoVG & ImGuiColorTextEdit, Native D3D12 Cubemap Reflections & HDR Bloom, and Live Windowed MF Video Display)

Date: 2026-12-20
Branch: `entry436-m12-m13-wave17-d3d12-cubemap-nanovg-codeedit-mf-window` (base `1529a18`)

## Summary

Wave 17 verifies richer real-world desktop, 2D vector, code-editor, multi-pass D3D12 3D, and live windowed Media Foundation video apps on CPU-only WSL Lavapipe Vulkan 1.4 (Wayland/WSLg). All 7 new Win64 PE64 binaries compiled with `zig` (`x86_64-windows-gnu`) and rendered live with zero HLE errors and zero leaked COM objects, and all 12 Wave 11-16 regression checks matched byte-for-byte.

No edits were required in `crates/al-hle/**` or `crates/al-runtime/**`: the existing WGL 4.5 bridge, DX11/DX12 execution backends, `TextureCube` 6-slice RTV+SRV support, `R16G16B16A16_FLOAT` HDR compute UAV paths, and Media Foundation Y4M `RGB32` decoding already handled every Wave 17 workload cleanly. `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, `Cargo.lock`, and PRs #88-#90 conflict files (`winhttp_ext.rs`, `tls13.rs`, `gui_apps_batch15.rs`, `symbol_table.rs`) were left untouched.

## Wave 17 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Details | Result & Visual Notes |
| --- | --- | --- |
| `nanovg_demo.exe` | Official `memononen/nanovg` (zlib), unmodified `nanovg.c` + `demo.c` via Win32/WGL GL 4.5 Core Profile (`1000x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `missing_procs=0`, `OPENGL32.dll=19505` calls, `frames=12`, `wall=460.77ms`. Visually verified against `nanovg/example/screenshot-01.png`: rounded widgets, gradients, buttons, bezier graph curve, color wheel, eyes, stroke joins/caps, alpha blending, thumbnail JPEG grid, and Roboto/Entypo/NotoEmoji TrueType fonts match the upstream reference cleanly. |
| `codeedit_dx11.exe` | Official `BalazsJako/ImGuiColorTextEdit` (MIT) + Dear ImGui v1.91.9, DX11 (`1024x720`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=10`, `non_black_px=737280`, `wall=163.27ms`, `sha256=833ade787554ac93`. Visually verified crisp C++ syntax highlighting, line numbers, menu bar, status bar, red error marker (line 18), and breakpoint/active line (line 32). |
| `codeedit_dx12.exe` | Official `BalazsJako/ImGuiColorTextEdit` (MIT) + Dear ImGui v1.91.9, DX12 (`1024x720`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=2`, `presented=10`, `non_black_px=737280`, `sha256=92721ba61c4a2484`. Matches DX11/GL3 cleanly on steady-state frames (runs 1-5 deterministic). |
| `codeedit_gl3.exe` | Official `BalazsJako/ImGuiColorTextEdit` (MIT) + Dear ImGui v1.91.9, WGL GL3 (`1024x720`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `frames=10`. Visually verified identical crisp C++ syntax highlighting, markers, menu bar, and status bar. |
| `d3d12_cubemap_reflect.exe` | Win64 D3D12 6-face `TextureCube` (`128x128`, 6 `TEXTURE2DARRAY` RTV slices) -> `PIXEL_SHADER_RESOURCE` -> skybox + glossy Fresnel-lit 3D sphere (`1617` verts, `9216` idx, `800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=5`, `pso_compiled=3`, `presented=8`, `non_black_px=480000`, `wall=317.77ms`, `sha256=02e6c40d4a3f4db0`. Visually verified seamless horizon, perspective checkerboard ground reflection, colorful skyline spires, sunset glow, solar specular highlight, and cool cyan rim reflection. |
| `d3d12_hdr_bloom.exe` | Win64 D3D12 `R16G16B16A16_FLOAT` HDR target -> compute bright-pass -> 2x separable H/V Gaussian blur (`RWTexture2D<float4>`) -> ACES filmic tonemap composite (`3170` verts, `17376` idx, `800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=6`, `pso_compiled=5`, `presented=8`, `non_black_px=480000`, `wall=196.48ms`, `sha256=36a4bd911bb0b98a`. Visually verified soft glowing halos around emissive gold torus, cyan core, magenta and emerald orbs, while dark slate anchor spheres stay crisp below the bloom threshold. |
| `mf_video_window.exe test_video.y4m` | Win64 `mfplat.dll` + `mfreadwrite.dll` SourceReader (`RGB32`) -> D3D11 dynamic `B8G8R8A8_UNORM` texture swapchain (`640x360`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `frames_presented=12`, `non_black=230400/230400`, `last_ts=4583333`, `wall=137.65ms`, `sha256=88bc75de399d107c`. Visually verified crisp SMPTE color bars, frame pip progression, smooth rainbow gradient, orange diamond, and checkerboard live in the Wayland window. |

## Notable Findings During Verification

1. **Upstream `ImGuiColorTextEdit` Frame 0 uninitialized `mPalette`:** `TextEditor::Render(title, size, border)` pushes `mPalette[Background]` for `ImGuiCol_ChildBg` before calling `TextEditor::Render()` (which populates `mPalette` from `mPaletteBase`). On `codeedit_dx12.exe` with `--max-frames 12`, Frame 0 was captured with uninitialized stack/heap RGB values (`(12, 111, 27)`, `(70, 26, 48)`, etc.), whereas Frame 1+ and `--max-frames 10` produced deterministic `(16, 16, 16)` across all runs (`sha256=92721ba61c4a2484`).
2. **Test harness fixes (all local to `~/.cache/al-test-apps-382/apps/w17`):** Added `row_major` packing for `viewProj` constant buffers in `d3d12_cubemap_reflect.cpp` and `d3d12_hdr_bloom.cpp`, corrected `faceDir` vertical orientation (`v = ndc.y`) for D3D12 cubemap RTV faces, fixed the 30-slot `IMFAttributes` padding in `mf_video_window.cpp`'s `IMFSampleVtbl`, and resolved NanoVG's `../example/` asset paths under VFS sandboxing by running from the app directory with `example/` paths.

## Regression Re-Verification (12 Existing Live Wayland Apps)

| App | Status | Size & SHA-256 |
| --- | --- | --- |
| `d3d12_tessellation.exe` (`--max-frames 10`) | PASS (`rc=0`, byte-identical to Wave 16) | `364K`, `039367ecfa56a769` |
| `d3d12_geom_wireframe.exe` (`--max-frames 10`) | PASS (`rc=0`, byte-identical to Wave 16) | `136K`, `3b86579e9410b8bb` |
| `miniaudio_probe.exe wasapi` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`) | CLI probe |
| `miniaudio_probe.exe dsound` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`) | CLI probe |
| `miniaudio_probe.exe winmm` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`) | CLI probe |
| `xaudio2_probe.exe` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`) | CLI probe |
| `libui_drawtext.exe` | PASS (byte-identical to Wave 16) | `968K`, `902bce8fc9b2d50e` |
| `Notepad3.exe` (`np3_sample.txt`) | PASS (byte-identical to Wave 14-16) | `3.3M`, `148123d9cbaded43` |
| `nuklear_gdi.exe` | PASS (byte-identical to Wave 12-16) | `1.4M`, `132e864593a426a1` |
| `7zFM.exe` | PASS (byte-identical to Wave 5-16) | `2.9M`, `af8b7128194eb0fc` |
| `CactusViewer.exe` (`--max-frames 3`) | PASS (`rc=0`, byte-identical to Wave 6-16) | `44K`, `2ea67b924fdcb4f4` |
| `cgltf-sapp_d3d11.exe` (`--max-frames 6`) | PASS (`rc=0`, byte-identical to Wave 11-16) | `20K`, `d8bb094226fd15c0` |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle`: PASS (`835` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- WSL disk usage (`df -h /`): `82G` used before, `82G` used after (`875G` available, `9%` used; `w17` cache is `70M`)
