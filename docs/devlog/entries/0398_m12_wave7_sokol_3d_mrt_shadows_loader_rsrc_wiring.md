# Entry 0398: M12 Wave 7 (Sokol 3D/MRT/Shadows/3D-Tex, D3D11 CreateTexture3D, and al-loader Resource Wiring)

Date: 2026-12-20
Branch: `entry398-m12-wave7-sokol-3d-mrt-shadows-loader-rsrc-wiring` (base `502a6b8`)

## Summary

Wave 7 connects Entry #395's pure-Rust `al-loader` PE64 resource decoders (`RT_BITMAP`, `RT_ACCELERATOR`, `RT_MANIFEST`) directly into `al-hle` and `al-runtime`, and exercises 12 unmodified official **Sokol** (zlib, C) advanced 3D samples on live Linux Wayland (WSLg + Lavapipe Vulkan 1.4, strictly CPU-only). Only `crates/al-hle/**`, `crates/al-runtime/**`, and this devlog were edited, with zero external crates added.

All 12 Sokol `.glsl.h` shader headers were generated with `sokol-shdc.exe` running on AnotherLayer itself (`al-run --exec sokol-shdc.exe ... -l hlsl5:glsl430 --ifdef`), and all sample executables were compiled with portable `zig 0.15.2` (`x86_64-windows-gnu`).

## Part A: PE64 Resource Decoder Wiring (`al-loader` -> `al-hle` / `al-runtime`)

1. **`RT_BITMAP` (`al_loader::decode_bitmap`)**
   - Added `Kernel32RsrcState::load_bitmap_resource` (`crates/al-hle/src/win64_os_ext/kernel32_rsrc.rs`) with standard module/fallback lookup.
   - Added `GodotMsvcrtGdiFinalState::register_rgba8_bitmap` and `query_bitmap_pixels` (`crates/al-hle/src/win64_os_ext/godot_msvcrt_gdi_final.rs`) converting decoded top-down RGBA8 pixels into Win32 32-bpp BGRA order (`word_stride = width * 4`).
   - Wired `user32.dll!LoadBitmapW` (`human_cpp_batch5.rs`) and `user32.dll!LoadImageW(IMAGE_BITMAP)` (`sdl3_raylib_wgpu.rs`) to decode embedded `RT_BITMAP` resources and register real width, height, and pixel data so `GetObjectW` and GDI painting inspect real embedded bitmaps (falling back safely when a bitmap ID is absent from `.rsrc`).
   - Verified with unit test `load_bitmap_w_and_load_image_w_decode_rt_bitmap_resource`.

2. **`RT_ACCELERATOR` (`al_loader::decode_accelerator_table`)**
   - Added `Kernel32RsrcState::load_accelerator_table` (`kernel32_rsrc.rs`).
   - Added `LOADED_ACCELS`, `AcceleratorRuntimeHooks`, `register_accelerator_entries`, `load_accelerators_from_rsrc`, `lookup_loaded_accelerators`, and `translate_accelerator_msg` (`human_cpp_batch1.rs`).
   - Wired `user32.dll!LoadAcceleratorsW`, added `user32.dll!LoadAcceleratorsA`, wired `user32.dll!TranslateAcceleratorW`, and added `user32.dll!TranslateAcceleratorA` (`gui_apps_batch2.rs`), registered both new exports in `PRE_EMIT_HLE_CATALOG` (`symbol_table.rs`), and attached `AcceleratorRuntimeHooks` in `al-runtime/src/linux64_exec.rs` to check live modifier key state (`VK_SHIFT`, `VK_CONTROL`, `VK_MENU`) and dispatch real `WM_COMMAND` messages (`HIWORD(wParam) = 1`).
   - Verified with unit test `accelerator_decode_and_translate_dispatch_wm_command`.

3. **`RT_MANIFEST` (`al_loader::extract_decoded_manifest_in_pe`)**
   - Parsed the primary PE64 embedded manifest at launch inside `al-runtime/src/linux64_exec.rs` and applied `manifest.dpi_awareness` via `Win64OsExtContext::apply_manifest_dpi_awareness` (reset via `reset_manifest_dpi_awareness` on startup and exit).
   - Added `dpi_awareness_context` tracking, `set_dpi_awareness`, `dpi_awareness_context`, `set_dpi_awareness_context`, `reset_dpi_awareness`, and `shcore.dll!GetProcessDpiAwareness` (`engine_ui_sys.rs`, registered in `PRE_EMIT_HLE_CATALOG`).
   - Wired `GetAwarenessFromDpiAwarenessContext`, `GetThreadDpiAwarenessContext`, `SetThreadDpiAwarenessContext`, and `GetWindowDpiAwarenessContext` (`gui_apps_batch2.rs`) plus `SetProcessDPIAware` and `SetProcessDpiAwarenessContext` (`linux64_exec.rs`) to reflect manifest-declared DPI awareness.
   - Verified with isolated unit test `manifest_dpi_awareness_updates_and_resets_queries`.

## Part B: Real D3D11 Bug Fixed (`ID3D11Device::CreateTexture3D`)

- Running Sokol's `tex3d-sapp_d3d11.exe` rendered only the solid cornflower-blue clear color (`800x600`, `19,496 B`, `sha256=85756b0362049c27`).
- Root cause: `ID3D11Device::CreateTexture3D` (vtable slot 6) was stubbed to `E_NOTIMPL` in `crates/al-hle/src/d3d11_com.rs`, and SRV binding clamped `view_dimension` to `4` (`TEXTURE2D`) or `5` (`TEXTURE2DARRAY`) without allowing `8` (`TEXTURE3D`), even though `al-rhi` already supported `VK_IMAGE_TYPE_3D` and `VK_IMAGE_VIEW_TYPE_3D`.
- Fix in `crates/al-hle/src/d3d11_com.rs`: added `IID_ID3D11_TEXTURE3D`, `D3d11Texture3dDesc`, `D3d11ResourceMeta::Texture3D`, `D3d11Payload::Texture3D`, `VTBL_TEXTURE3D` (`GetDesc`), `dev_create_texture3d_impl` wired at `VTBL_DEVICE1[6]`, initial mip/slice upload + `UpdateSubresource` + `Map`/`Unmap` 3D pitch handling, and `D3D11_SRV_DIMENSION_TEXTURE3D` (`8`) handling in `dev_create_srv_impl`, `srv_subresource_range`, and SRV binding.
- Result: `tex3d-sapp_d3d11.exe` now renders the trilinearly filtered 32x32x32 volumetric 3D textured cube live on Wayland (`800x600`, `377,189 B`, `sha256=81db351dd88fba18`, `0` HLE errors, `0` leaked COM objects).

## Sokol Advanced 3D Captures (Live Linux Wayland, Visually Inspected)

Every PNG capture listed below was inspected via `read_file`. Note on `blend-sapp`: Sokol intentionally maps `SG_BLENDFACTOR_BLEND_ALPHA` and `ONE_MINUS_BLEND_ALPHA` to `D3D11_BLEND_BLEND_FACTOR` / `INV_BLEND_FACTOR` on D3D11 (using `blend_color.rgb = {1, 0, 0}`), whereas OpenGL uses `GL_CONSTANT_ALPHA` / `GL_ONE_MINUS_CONSTANT_ALPHA` (`a = 1.0`). Both D3D11 and GLCore33 captures match native Windows behavior for their respective APIs.

### Dual-Backend Core Wave 7 Suite (D3D11 + GLCore33)

| Sample | Technique | D3D11 Capture (`800x600`) | GLCore33 WGL Capture (`800x600`) |
| --- | --- | --- | --- |
| `texcube-sapp` | 3D rotating textured cube | `texcube-sapp_d3d11.png` (63,171 B, `769d1a1142b2b29d`) | `texcube-sapp_gl.wgl.png` (1,440,773 B, `1d0fa539e83b4511`) |
| `instancing-sapp` | GPU instanced 3D cubes (f150 fountain) | `instancing-sapp_d3d11_f150.png` (89,664 B, `b737a5439248b21d`); f15: `22,749 B`, `b3f8b22fc4ad01e3` | `instancing-sapp_gl.wgl.png` (1,440,773 B, `0ff285be1cdef79c`) |
| `offscreen-sapp` | Offscreen render-to-texture torus grid on 3D sphere | `offscreen-sapp_d3d11.png` (187,490 B, `01bc711801ca9b35`) | `offscreen-sapp_gl.wgl.png` (1,440,773 B, `c1cb9c1936123254`) |
| `mrt-sapp` | 3-target MRT G-buffer composite + previews | `mrt-sapp_d3d11.png` (39,684 B, `a935767c376c09ba`) | `mrt-sapp_gl.wgl.png` (1,440,773 B, `3dab3f9919b443cc`) |
| `shadows-sapp` | 2-pass shadow map + PCF lit 3D scene | `shadows-sapp_d3d11.png` (155,999 B, `68305212fc4d93df`) | `shadows-sapp_gl.wgl.png` (1,440,773 B, `f1001def29b1ac30`) |
| `blend-sapp` | 15x15 alpha blending matrix | `blend-sapp_d3d11.png` (425,642 B, `241a966cbd579734`) | `blend-sapp_gl.wgl.png` (1,440,773 B, `1f58f72439501e8e`) |
| `shapes-sapp` | 5 procedural 3D meshes + bitmap debug text | `shapes-sapp_d3d11.png` (131,460 B, `1a8df514f99f0a72`) | `shapes-sapp_gl.wgl.png` (1,440,773 B, `095527cfa4d324c3`) |

### Additional D3D11 3D Stress Samples

| Sample | Technique | Capture (`800x600`) | Result |
| --- | --- | --- | --- |
| `shadows-depthtex-sapp` | Depth-only shadow texture + comparison sampler | `shadows-depthtex-sapp_d3d11.png` (156,003 B, `7048159c30644df9`) | PASS (`0` HLE errors, crisp shadows + depth preview) |
| `cubemaprt-sapp` | 6-face cubemap render target reflections | `cubemaprt-sapp_d3d11.png` (32,602 B, `48ba00b9e6a08ecb`) | PASS (`0` HLE errors, reflections visible on center cube) |
| `arraytex-sapp` | 2D texture array cycling layers | `arraytex-sapp_d3d11.png` (308,348 B, `ac3d2a0e7df6c0ab`) | PASS (`0` HLE errors) |
| `mipmap-sapp` | Mipmap chain / filtering / anisotropy grid | `mipmap-sapp_d3d11.png` (556,261 B, `572160b14d567153`) | PASS (`0` HLE errors) |
| `tex3d-sapp` | 32x32x32 volumetric 3D texture cube | `tex3d-sapp_d3d11.png` (377,189 B, `81db351dd88fba18`) | PASS (fixed `CreateTexture3D` + 3D SRV; before: `19,496 B`, `85756b0362049c27`) |

## Regression Re-Verification (8 Existing Live Wayland Apps)

| App | Stack | Status | Capture | Dims, Size & Hash |
| --- | --- | --- | --- | --- |
| `imgui_win32_dx11.exe` | Dear ImGui v1.91.9 (C++ DX11) | PASS (62.2 FPS, visually inspected) | `imgui_dx11_w7.png` | `1280x800`, 55,737 B, `98d872b2d45168f6` |
| `CactusViewer.exe` | v2.3.0 (C++ Win32 + D3D11) | PASS (byte-identical to Wave 6) | `cactus_w7.png` | `700x800`, 42,721 B, `2ea67b924fdcb4f4` |
| `tic80.exe` | 1.4.1 (C D3D11, frame 180) | PASS (rainbow boot screen + prompt + cursor, visually inspected) | `tic80_w7_f180.png` | `1024x576`, 29,917 B, `687115d08435d7f5` |
| `7zFM.exe` | 26.06 x64 (C++ Win32) | PASS (byte-identical to Wave 5/6) | `7zfm_w7.png` | `1286x770`, 2,971,723 B, `af8b7128194eb0fc` |
| `Notepad4.exe` | v26.12r6496 (C/C++ Win32 + Scintilla) | PASS (byte-identical to Wave 5/6) | `notepad4_w7.png` | `1054x1098`, 3,473,302 B, `b94c2cbe1416bb64` |
| `SciTE.exe` | 5.5.2 (C++ Win32 + Scintilla) | PASS (byte-identical to Wave 3-6) | `scite_w7.png` | `582x790`, 1,380,303 B, `c0bf2ab358131d31` |
| `putty.exe` | 0.85 (C Win32) | PASS (byte-identical to Wave 3-6) | `putty_w7.png` | `531x540`, 860,893 B, `5d26e9fc902f8868` |
| `rfxgen.exe` | v5.0 (C Raylib/Raygui WGL) | PASS (byte-identical to Wave 3-6) | `rfxgen_w7.wgl.png` | `642x605`, 1,165,988 B, `b49d19ed002eb754` |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (`0` warnings, `0` errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle`: PASS (`824` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime`: PASS (`199` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
