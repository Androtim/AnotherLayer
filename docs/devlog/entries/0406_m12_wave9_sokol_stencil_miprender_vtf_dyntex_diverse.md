# Entry 0406: M12 Wave 9 (Sokol Dynamic Textures/Miprender/VTF/Buffer Offsets/cgltf PBR/Layered RT/MSAA/Stencil, Raylib 5.5 3D C, and WGL Session Capture/Auto-Close)

Date: 2026-12-20
Branch: `entry406-m12-wave9-raylib-3d-sokol-skinning-glfw-sdl-diverse` (base `f8a7baf`)

## Summary

Wave 9 exercises **9 unmodified official Sokol (zlib, C)** advanced 3D, texture, state, and asset-loading samples across **both** D3D11 and GLCore33 on live Linux Wayland (WSLg + Lavapipe Vulkan 1.4, CPU-only), **3 unmodified official Raylib 5.5 (zlib, C)** 3D demos, plus a **2-pass D3D11 + GLCore33 stencil outline probe** (because `stencil-sapp.c` is not present in upstream `sokol-samples`). All 10 `.glsl.h` shader headers were generated with `sokol-shdc.exe` running on AnotherLayer itself (`al-run --exec sokol-shdc.exe ... -l hlsl5:glsl430 --ifdef`), and all executables were compiled with portable `zig 0.15.2` (`x86_64-windows-gnu`).

Only `crates/al-hle/src/win64_os_ext/wgl_linux_bridge.rs`, `crates/al-runtime/src/linux64_exec.rs`, and this devlog were edited, with zero external crates added.

## Fixes Landed

1. **WGL Session PNG Capture and `--max-frames` Auto-Close (`crates/al-hle/src/win64_os_ext/wgl_linux_bridge.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - Finding: Running any pure-WGL app (all 9 Sokol GLCore33 samples and all 3 Raylib 5.5 3D C demos) with standard `al-run --exec <app.exe> --capture <out.png> --max-frames <N>` ignored `--max-frames`, hung until killed by `timeout`, and failed if the guest exited without presenting a DXGI swapchain frame.
   - Root cause: `hle_gdi32_swap_buffers` only checked the standalone `AL_WGL_CAPTURE_PATH`/`AL_WGL_CAPTURE_SWAP` environment variables and never received `config.max_present_frames` or `config.capture_present_png`, and `linux64_exec.rs` always called DXGI `capture_present_png` unconditionally at exit.
   - Fix:
     - Added `session_swaps`, `capture_path`, `capture_swap_target`, `auto_close_after_swaps`, and `last_captured` to `WglBridgeState`, along with `configure_capture_and_auto_close`, `reset_capture_and_auto_close`, and `last_captured_frame` (preserving monotonic `swap_count` and full backward compatibility with `AL_WGL_CAPTURE_*`).
     - In `hle_gdi32_swap_buffers`, session captures write atomically and track `(width, height, non_black_pixels)`; hitting `auto_close_after_swaps` queues `WglWindowEvent::CloseRequested { hwnd }` and forwards `WM_CLOSE` via `forward_pending_wgl_events` (matching DXGI `set_auto_close_after_presents`).
     - In `linux64_exec.rs`, installed an RAII `WglCaptureResetGuard` around `configure_capture_and_auto_close` and fell back to `wgl_linux_bridge::last_captured_frame()` (computing SHA-256 via `al_core::sha256_hex`) when `total_com_presents == 0`.
     - Added unit test `session_capture_and_auto_close_queues_close_on_target_swap` in `wgl_linux_bridge.rs`.
   - Verification (zero `AL_WGL_*` env vars, clean `exit_code=0 (crt_exit)`):
     - `dyntex-sapp_gl.exe`: `rc=0`, `1,440,773 B`, `8c195c9bfad4103d`
     - `cgltf-sapp_gl.exe`: `rc=0`, `1,440,773 B`, `ca4739563315d70b` (byte-identical)
     - `raylib_models_geometric_shapes.exe`: `rc=0`, `1,080,598 B`, `a13dfcad6e85400f` (byte-identical)

## Key Rendering Findings (Visually Inspected)

- **`miprender-sapp_d3d11.exe`**: Verified non-zero `MipSlice` RTV, non-zero `MipSlice` DSV, and trilinear mip sampling across 9 mip levels (`512x512` down to `1x1`): frame 5 blends mip 0 (cube) and mip 1 (torus) (`48,850 B`, `3679c1e118e962c2`), frame 120 displays crisp mip 0 cube (`29,664 B`, `b05e4d6acac969af`), frame 260 displays pure small-mip torus (`20,847 B`, `35276e5da422a923`).
- **`cgltf-sapp_d3d11.exe` and `cgltf-sapp_gl.exe`**: Run from `sapp/data/gltf/DamagedHelmet` (the sample opens `"DamagedHelmet.gltf"` via `sokol_fetch`), both D3D11 and GLCore33 transcode Basis Universal textures and render the full PBR `DamagedHelmet` mesh with normal maps, metallic-roughness shading, emissive visor HUD, and `sokol_debugtext` (`0` errors, `0` leaks, `1,865` HLE calls, `1.88 s` on D3D11 Lavapipe).
- **2-Pass Stencil Outline Probe (`stencil_fix_ds_d3d11.exe` vs `stencil_fix_gl.wgl.png`)**: With explicit `.depth_format = SAPP_PIXELFORMAT_DEPTH_STENCIL` (`DXGI_FORMAT_D32_FLOAT_S8X24_UINT` = `20`), D3D11 clears depth+stencil (`flags=0x3`), writes `stencil_ref=1` (`REPLACE`, `ALWAYS`) on the inner teal cube, and masks the scaled yellow outline cube (`NOT_EQUAL`, `depth=ALWAYS`) cleanly, matching GLCore33 pixel-for-pixel (`21,326 B`, `9d8d7bc280ae63c3`). (Without `.depth_format = SAPP_PIXELFORMAT_DEPTH_STENCIL`, Sokol D3D11 allocates `DXGI_FORMAT_D32_FLOAT` = `40` with no stencil plane, so `stencil_test_enable` is correctly gated off.)
- **`primtypes-sapp` (Point List)**: GLCore33 renders 4x4 squares via `gl_PointSize = 4.0`, while D3D11 renders 1x1 pixels (expected D3D11 behavior since HLSL has no built-in `gl_PointSize`).

## Sokol Wave 9 Captures (Live Linux Wayland, 800x600, All Inspected via `read_file`)

All 9 D3D11 samples exited with `rc=0`, `0` HLE errors, and `0` leaked COM objects.

| Sample | Technique | D3D11 Capture | GLCore33 WGL Capture |
| --- | --- | --- | --- |
| `dyntex-sapp` | Conway's cellular automaton dynamic streaming texture on 3D cube | `135,270 B`, `2f3dc336877fc0f2` | `1,440,773 B`, `cae7866ddbfd6172` |
| `noninterleaved-sapp` | Separate vertex buffers bound across slots 0 & 1 | `35,007 B`, `54908d0dae7053d7` | `1,440,773 B`, `52184790f4a8760c` |
| `miprender-sapp` | Render-to-mip-level (RTV/DSV non-zero `MipSlice`, 9 levels) | f5: `48,850 B`, `3679c1e118e962c2`; f120: `29,664 B`, `b05e4d6acac969af`; f260: `20,847 B`, `35276e5da422a923` | `1,440,773 B`, `05a54bc3eecac389` |
| `primtypes-sapp` | Points/lines/strips + `sokol_debugtext` (mode 1 point cloud) | `35,073 B`, `59111d96d87db28f` | `1,440,773 B`, `385ac2b3ebbed301` |
| `vertextexture-sapp` | Vertex shader texture fetch (`VSSetShaderResources`) heightfield | `184,506 B`, `82f2ac58fce74047` | `1,440,773 B`, `93df715d1130dbe5` |
| `bufferoffsets-sapp` | Dynamic vertex/index buffer offsets | `34,693 B`, `35f7b0684c79af35` | `1,440,773 B`, `aa3830aace088910` |
| `offscreen-msaa-sapp` | 4x MSAA offscreen render + resolve | `103,235 B`, `0313b8ea50cb18f2` | `1,440,773 B`, `a0f6c565074e469c` |
| `layerrender-sapp` | Layered 2D texture array render target (3 slices composited) | `103,020 B`, `b7e5b6f0fbb87427` | `1,440,773 B`, `14b5e01f293f3e6a` |
| `cgltf-sapp` | `DamagedHelmet.gltf` PBR + Basis Universal + `sokol_fetch` | `349,749 B`, `3955aeae11c326e2` (`pso=2`) | `1,440,773 B`, `ca4739563315d70b` |
| `stencil_fix` (probe) | 2-pass stencil `REPLACE`/`NOT_EQUAL` outline (`ref=1`, `D32S8`) | `21,326 B`, `9d8d7bc280ae63c3` | `1,440,773 B`, `560109dfcd141229` |

## Raylib 5.5 3D C Demos (Unmodified Official, Statically Linked, 800x450)

| Demo | Stack & Technique | Capture Size & SHA-256 |
| --- | --- | --- |
| `core_3d_camera_mode.c` | Raylib 5.5 WGL 3D perspective camera + grid + cube | `1,080,598 B`, `257ef9b0371b6d11` |
| `models_geometric_shapes.c` | Raylib 5.5 WGL 3D solid & wireframe primitives | `1,080,598 B`, `a13dfcad6e85400f` (also verified `rc=0` auto-close) |
| `shaders_basic_lighting.c` | Raylib 5.5 WGL custom GLSL 330 multi-light shader | `1,080,598 B`, `a09372c8256df2f1` |

## Regression Re-Verification (8 Existing Live Wayland Apps)

| App | Stack | Status | Size & Hash |
| --- | --- | --- | --- |
| `imgui_win32_dx11.exe` | Dear ImGui 1.91.9 (C++ D3D11) | PASS (`rc=0`, `0` errors, `0` leaks) | `55,740 B`, `2fda9eb53fcd5fb3` |
| `instancing-compute-sapp_d3d11.exe` | Sokol D3D11 compute particles | PASS (`rc=0`, `0` errors, `0` leaks) | `27,414 B`, `9c2954e3ea541447` |
| `pixelformats-sapp_d3d11.exe` | Sokol D3D11 23x5 format grid | PASS (`rc=0`, `0` errors, `0` leaks) | `63,480 B`, `196ab08b4069f167` |
| `CactusViewer.exe` | v2.3.0 (C++ Win32 + D3D11, f3) | PASS (byte-identical to Wave 6-8) | `42,721 B`, `2ea67b924fdcb4f4` |
| `7zFM.exe` | 26.06 x64 (C++ Win32) | PASS (byte-identical to Wave 5-8) | `2,971,723 B`, `af8b7128194eb0fc` |
| `Notepad4.exe` | v26.12r6496 (C/C++ Win32) | PASS (byte-identical to Wave 5-8) | `3,473,302 B`, `b94c2cbe1416bb64` |
| `SciTE.exe` | 5.5.2 (C++ Win32) | PASS (byte-identical to Wave 3-8) | `1,380,303 B`, `c0bf2ab358131d31` |
| `putty.exe` | 0.85 (C Win32) | PASS (byte-identical to Wave 3-8) | `860,893 B`, `5d26e9fc902f8868` |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (`0` warnings, `0` errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle`: PASS (`826` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime`: PASS (`199` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
