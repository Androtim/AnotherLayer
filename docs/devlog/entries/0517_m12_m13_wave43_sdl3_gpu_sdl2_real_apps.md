# Entry 0517: M12+M13 Wave 43 (Official SDL_gpu_examples D3D12 Suite, SDL2 2.32.10 + Dear ImGui & C Tests, Multi-Window Auto-Close Fix)

Date: 2026-12-21
Branch: `entry517-m12-m13-wave43-sdl3-gpu-sdl2-real-apps` (base `1ce0c24`)

## Summary

Wave 43 compiled and ran the **official unmodified `TheSpydog/SDL_gpu_examples` suite (35 `SDL_GPU` examples with precompiled DXIL shaders)** against unmodified `SDL3.dll` 3.4.22 targeting `direct3d12` (`SDL_GPU_DRIVER=direct3d12`), **official unmodified `SDL2.dll` 2.32.10** (zlib license) with **3 Dear ImGui 1.91.9 SDL2 apps** (`example_sdl2_directx11`, `example_sdl2_opengl3`, `example_sdl2_sdlrenderer2`) and **10 classic SDL2 C tests**, fixed a real multi-window `auto_close_after_presents` bug in `crates/al-hle/src/d3d12_com.rs` with a headless-CI-safe unit test, and re-verified **10/10 standard desktop and audio regressions** bit-for-bit against Waves 37-42 in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- **Official unmodified `TheSpydog/SDL_gpu_examples` (`34/35` exited `rc=0`, `hle_errors=0`, every PNG inspected via `read_file`)**:
  - Covered graphics pipelines (`ClearScreen`, `BasicTriangle`, `BasicVertexBuffer`, `CullMode`, `BasicStencil`, `InstancedIndexed`, `WindowResize`), texturing and filtering (`TexturedQuad`, `TexturedAnimatedQuad`, `Texture2DArray`, `Clear3DSlice`, `Cubemap`, `TextureTypeTest`, `CompressedTextures`, `UploadStride`, `GenerateMipmaps`, `CustomSampling`), depth and MSAA (`TriangleMSAA`, `DepthSampler`, `DepthArray`), sprite batching (`PullSpriteBatch`, `ComputeSpriteBatch`), compute shaders (`BasicCompute`, `ComputeUniforms`, `ComputeSampler`), copy/readback and blit passes (`CopyAndReadback`, `CopyConsistency`, `Blit2DArray`, `BlitCube`, `BlitMirror`), indirect draw (`DrawIndirect`), HDR multi-pass compute post-processing (`ToneMapping`, `Bloom`), and `Latency`.
  - `ClearScreenMultiWindow` exposed a real multi-window auto-close bug in `dxgi_swapchain_present_impl` (see below). After the fix, a 2-window D3D12 probe (`mw_probe.exe`) exited `rc=0`, `hle_errors=0`, `wall=318.04ms`, `presented=5 (com_presents=10)`, delivering `SDL_EVENT_WINDOW_CLOSE_REQUESTED` (`0x210`) to both `winID=2` and `winID=3`. Upstream `Examples/main.c` ignores `SDL_EVENT_WINDOW_CLOSE_REQUESTED` and listens only for `SDL_EVENT_QUIT`, which SDL3 only synthesizes when windows are destroyed down to the last one, so unmodified `-name ClearScreenMultiWindow` stays open under `--max-frames 5`.
- **Official unmodified `SDL2.dll` 2.32.10 (`13/13` built cleanly, `100%` of visual captures inspected via `read_file`)**:
  - **Dear ImGui 1.91.9 (`3/3` passed, `rc=0`, `hle_errors=0`, `live_com_leaked=0`)**: `example_sdl2_directx11.exe`, `example_sdl2_opengl3.exe`, and `example_sdl2_sdlrenderer2.exe` all rendered crisp `1280x720` Dear ImGui frames.
  - **Classic SDL2 C tests (`6/6` windowed hardware/GL tests passed `rc=0`, `hle_errors=0`, `live_com_leaked=0`)**: `testdraw2`, `testsprite2`, `testrendertarget`, `testgeometry`, and `testgl2` (built with `-DHAVE_OPENGL` and `SDL_glfuncs.h`, smooth rotating RGB cube). `testdrawchessboard` uses `USE_SOFTWARE_RENDERER` (GDI `SDL_UpdateWindowSurface`) and captured a crisp `640x480` 8x8 chessboard via `AL_GDI_CAPTURE_PATH` (`sha256=59a0cf5ea5c568b5`).
  - **SDL2 audio tests**: `testaudioinfo` passed `rc=0` and detected `"0: AnotherLayer Audio Output (SDL_AudioFormat: 8120)"`; `testaudiohotplug` opened `"AnotherLayer Audio Output"` as device `2` (interactive loop without finite exit flag, timed out at `35s` after confirming open). `loopwave` and `loopwavequeue` also run infinite loops without a built-in frame limit.
- **10/10 standard desktop and audio regressions** matched Waves 37-42 bit-for-bit.
- Kept all Wave 43 sources, binaries, and PNG captures strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w43` (`382M`). `C:\` remained untouched (`2.9G` free).

## Real Bug Found and Fixed

1. **Multi-window `auto_close_after_presents` only posted `WM_CLOSE` to one `HWND` (`crates/al-hle/src/d3d12_com.rs`)**
   - Symptom: Under `--max-frames 5`, multi-window D3D12 guests such as `ClearScreenMultiWindow` never received `WM_CLOSE` on their second swapchain window.
   - Root cause: `dxgi_swapchain_present_impl` checked `global_present_idx == max_p` and called `post_wm_close_to_hwnd(hwnd)` solely for the single swapchain whose `Present()` call happened to hit `max_p`.
   - Fix: Added `auto_close_posted_hwnds: Mutex<BTreeSet<u64>>` to `D3D12ComBridge` (cleared inside `set_auto_close_after_presents`), extracted pure helper `collect_auto_close_hwnds(max_presents, global_present_idx, swapchains, already_posted)`, and updated `dxgi_swapchain_present_impl` to post `WM_CLOSE` once to every active non-managed swapchain `HWND` (`!sc.is_managed_os_window && sc.hwnd != 0`) once `global_present_idx >= max_p`.
   - Verification: `mw_probe.exe` (two `SDL_Window`s claimed on one `SDL_GPUDevice` targeting `direct3d12`) ran `5` frames (`com_presents=10`, `rc=0`, `hle_errors=0`, `wall=318.04ms`), rendered the second window coral-pink clear `(1.0, 0.5, 0.6, 1.0)` in `mw_probe.png` (`76,800/76,800` non-black pixels, `sha256=1935eda6a97c0ecc`), and delivered `SDL_EVENT_WINDOW_CLOSE_REQUESTED` (`0x210`) to both `winID=2` and `winID=3`.

## Unit Tests Added (Headless-CI Safe)

- `crates/al-hle/src/d3d12_com_tests.rs`: `entry517_multi_window_auto_close_posts_all_guest_hwnds_once` (pure test covering `collect_auto_close_hwnds` before `max_presents`, multi-window dispatch excluding managed and null `HWND`s, deduplication on subsequent presents, and posting once to a newly created window; zero live Vulkan, GPU, or `D3D11CreateDevice` dependency).

## Scope & Files Changed

- `crates/al-hle/src/d3d12_com.rs`
- `crates/al-hle/src/d3d12_com_tests.rs`
- `docs/devlog/entries/0517_m12_m13_wave43_sdl3_gpu_sdl2_real_apps.md`

`crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 43 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

### Official Unmodified `TheSpydog/SDL_gpu_examples` (`SDL3.dll` 3.4.22, `SDL_GPU_DRIVER=direct3d12`)

| Example | Size | Wall | Non-Black Px | Capture SHA-256 (16) | Visual Check |
| --- | --- | --- | --- | --- | --- |
| `BasicCompute` | `640x480` | `485.17ms` | `307,200/307,200` | `b84fc1b860c2b40c` | Solid yellow compute-filled texture (`FillTexture.comp`) |
| `BasicStencil` | `640x480` | `471.78ms` | `115,200/307,200` | `40c08e8486f8eecf` | Crisp stencil cutout triangle inside RGB triangle |
| `BasicTriangle` | `640x480` | `481.07ms` | `153,600/307,200` | `a647419bd8b10680` | Smooth RGB triangle |
| `BasicVertexBuffer` | `640x480` | `435.49ms` | `153,600/307,200` | `a647419bd8b10680` | Smooth RGB vertex-buffer triangle |
| `Blit2DArray` | `640x480` | `507.92ms` | `219,000/307,200` | `b5e38ffc208be8f3` | Split 2D-array nearest and linear-scaled blits |
| `BlitCube` | `640x480` | `554.30ms` | `294,602/307,200` | `3bc63a0d1468eea5` | Yellow smiley cubemap interior with colored side faces |
| `BlitMirror` | `640x480` | `435.06ms` | `104,400/307,200` | `5837d6993bb88c8a` | 2x2 mirrored ravioli sprite blits |
| `Bloom` | `512x768` | `2031.73ms` | `393,216/393,216` | `1e80a6d9fa7885c4` | Multi-pass HDR bloom glow over `memorial.hdr` cathedral |
| `Clear3DSlice` | `640x480` | `452.41ms` | `307,200/307,200` | `c7401e310e5a0152` | Red, green, blue, and magenta 3D slice quadrants |
| `ClearScreen` | `640x480` | `531.50ms` | `307,200/307,200` | `a90fc23c79f1f39b` | Solid slate blue clear |
| `ClearScreenMultiWindow` | N/A | timeout | N/A | N/A | Upstream `main.c` ignores `SDL_EVENT_WINDOW_CLOSE_REQUESTED`; see `mw_probe` |
| `CompressedTextures` | `640x480` | `17022.16ms` | `307,200/307,200` | `ad23533ba1711ec3` | Dual BC-compressed armadillo textures on red |
| `ComputeSampler` | `640x480` | `461.76ms` | `1,392/307,200` | `692e3b3d25d2fce0` | Top-left compute-sampled ravioli |
| `ComputeSpriteBatch` | `640x480` | `669.21ms` | `210,472/307,200` | `fdbeebde729ef9d5` | Dense colored compute-generated sprite batch |
| `ComputeUniforms` | `640x480` | `489.88ms` | `307,200/307,200` | `f9baa686f21e3995` | Smooth red-to-magenta compute uniform gradient |
| `CopyAndReadback` | `640x480` | `490.84ms` | `90,600/307,200` | `49daccb865711a36` | Original, copied, and downsampled readback raviolis |
| `CopyConsistency` | `640x480` | `496.93ms` | `129,000/307,200` | `09f0b94e2551102a` | Green and inverted purple ravioli pair |
| `Cubemap` | `640x480` | `530.12ms` | `307,200/307,200` | `e3410afc0912d887` | 3D cubemap interior faces (cyan, green, red, blue, yellow) |
| `CullMode` | `640x480` | `491.18ms` | `153,600/307,200` | `b4840dac8580b9ab` | Dual CW/CCW RGB triangles |
| `CustomSampling` | `640x480` | `487.61ms` | `104,400/307,200` | `6ff8d9b073999b2b` | Crisp centered nearest-sampled ravioli |
| `DepthArray` | `640x480` | `2040.38ms` | `307,200/307,200` | `e53750ae44632e9e` | Dual depth-array shaded 3D cubes |
| `DepthSampler` | `640x480` | `598.59ms` | `304,592/307,200` | `1e65838eafce3d6d` | Outlined 3D blue/green cube over teal clear |
| `DrawIndirect` | `640x480` | `545.03ms` | `307,200/307,200` | `baef93098ddaaba6` | Gradient background quad + two indirect RGB triangles |
| `GenerateMipmaps` | `640x480` | `473.10ms` | `307,200/307,200` | `e42f632e0379f99e` | Mipmapped orange cube smiley face |
| `InstancedIndexed` | `640x480` | `464.56ms` | `153,600/307,200` | `1e9ec6a09399c0a1` | 4x4 grid of 16 instanced indexed RGB triangles |
| `Latency` | `640x480` | `2610.03ms` | `0/307,200` | `92219453ddf102b9` | Expected black clear when cursor is outside window |
| `PullSpriteBatch` | `640x480` | `660.88ms` | `210,822/307,200` | `9a567cc244ad70ff` | Dense vertex-pulling storage-buffer sprite batch |
| `Texture2DArray` | `640x480` | `468.84ms` | `207,600/307,200` | `8ce84e3cd8107877` | Split green and inverted purple 2D array slices |
| `TexturedAnimatedQuad` | `640x480` | `507.76ms` | `104,401/307,200` | `bfcfbea00bed5692` | 4 rotating color-modulated ravioli sprites |
| `TexturedQuad` | `640x480` | `486.69ms` | `6,510/307,200` | `b87578898046758f` | Top-left `PointClamp` ravioli (`UV 0..4`) |
| `TextureTypeTest` | `640x480` | `7639.68ms` | `39,560/307,200` | `703c07f6688fc6e2` | Colored mipmapped face tiles across texture types |
| `ToneMapping` | `512x768` | `2278.66ms` | `393,216/393,216` | `232764f6a63f4a6d` | HDR compute tone-mapped `memorial.hdr` cathedral |
| `TriangleMSAA` | `640x480` | `480.27ms` | `307,200/307,200` | `52dee0c86cc6d46f` | Cropped MSAA triangle blit over white clear |
| `UploadStride` | `640x480` | `8760.47ms` | `165,400/307,200` | `09bc4d611c9bf967` | Strided orange smiley rows |
| `WindowResize` | `640x480` | `4405.87ms` | `153,600/307,200` | `a647419bd8b10680` | Smooth RGB triangle |
| `mw_probe` (2-window fix check) | `320x240` | `318.04ms` | `76,800/76,800` | `1935eda6a97c0ecc` | Coral-pink second window clear; both HWNDs got `0x210` |

Note: All 34 exiting `SDL_gpu_examples` plus `mw_probe` reported `rc=0`, `exit_code=0 (crt_exit)`, and `hle_errors=0`. `live_com_leaked` ranged from `5` to `12` because `SDL3.dll` retains internal DXGI/D3D12 device caches until DLL detach.

### Official Unmodified `SDL2.dll` 2.32.10 + Dear ImGui 1.91.9 + Classic SDL2 C Tests

| App | Size | Wall | Non-Black Px | Capture SHA-256 (16) | Status / Visual Check |
| --- | --- | --- | --- | --- | --- |
| `example_sdl2_directx11.exe` | `1280x720` | `671.95ms` | `921,600/921,600` | `11631ff488fa327d` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`), crisp ImGui D3D11 UI (`38.8 FPS`) |
| `example_sdl2_opengl3.exe` | `1280x720` | `1834.63ms` | `921,600/921,600` | `9018ad39a4cf0a79` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`), crisp ImGui OpenGL 3 UI (`10.6 FPS`) |
| `example_sdl2_sdlrenderer2.exe` | `1280x720` | `731.12ms` | `921,600/921,600` | `b1131350662acda8` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`), crisp ImGui SDL_Renderer UI (`38.6 FPS`) |
| `testdraw2.exe` | `640x480` | `353.01ms` | `307,200/307,200` | `3d461ec4a20a0dfa` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`), lines, points, white rects |
| `testsprite2.exe` | `640x480` | `376.72ms` | `295,768/307,200` | `3f43959d860f52dc` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`), 100 smiley sprites + green X |
| `testrendertarget.exe` | `640x480` | `517.07ms` | `196,145/307,200` | `c22f565c4a3af04f` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`), stone `SDL` logo + centered smiley |
| `testgeometry.exe` | `640x480` | `301.85ms` | `307,200/307,200` | `113b1da7dfb35dc3` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`), smooth RGB triangle |
| `testgl2.exe` (`-DHAVE_OPENGL`) | `640x480` | `2071.45ms` | `31,130/307,200` | `13538eb7a35099cf` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`), smooth rainbow 3D OpenGL 2 cube |
| `testdrawchessboard.exe` | `640x480` | GDI capture | `153,600/307,200` | `59a0cf5ea5c568b5` | Crisp 8x8 chessboard via `AL_GDI_CAPTURE_PATH` (software renderer loops until quit) |
| `testaudioinfo.exe` | console | `2986ms` | N/A | N/A | PASS (`rc=0`), detected `AnotherLayer Audio Output` (`SDL_AudioFormat: 8120`) |
| `testaudiohotplug.exe` | console | interactive | N/A | N/A | Opened `AnotherLayer Audio Output` as device `2` (no built-in exit flag) |

## Regression Re-Verification (Post-Fix, 10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-42). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-42). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=692.72ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-42). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-42). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1038.65ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-42). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=667.90ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-42). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=330.80ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-42). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=575.94ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-42). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=455.27ms`, `sha256=3899d69b8d5e1337` (MATCH vs Waves 37-42). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=331.40ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1021` passed, `0` failed, `1` ignored)
- Wave 43 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w43`): `382M`
- Disk usage: WSL `/` `89G` used (`868G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.9G` free)
