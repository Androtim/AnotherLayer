# Entry 0401: M12 Wave 8 (Sokol Compute/UAV/Vertex-Pulling/sokol_gl/PixelFormats/WASAPI, D3D11 Format Support, and Native Legacy Sampler)

Date: 2026-12-20
Branch: `entry401-m12-wave8-sokol-compute-skinning-raylib-3d-native-sampler` (base `46efc1b`)

## Summary

Wave 8 retires Entry #394's temporary HLSL legacy `sampler` keyword preprocessor rewrite now that Entry #399 supports standalone `sampler` declarations natively in `al-shader`, and exercises 8 unmodified official **Sokol** (zlib, C) GPU Compute, Storage-Buffer Vertex Pulling, Texture Wrap, Immediate 3D (`sokol_gl`), Pixel Format capability, and Audio (`sokol_audio`/WASAPI) samples across **both** D3D11 and GLCore33 on live Linux Wayland (WSLg + Lavapipe Vulkan 1.4, CPU-only). Only `crates/al-hle/**` and this devlog were edited, with zero external crates added.

All 5 new `.glsl.h` shader headers were generated with `sokol-shdc.exe` running on AnotherLayer itself (`al-run --exec sokol-shdc.exe ... -l hlsl5:glsl430 --ifdef`), and all 16 sample executables were compiled with portable `zig 0.15.2` (`x86_64-windows-gnu`).

## Part A: Retired Legacy `sampler` Preprocessor Workaround

- Removed `normalize_legacy_hlsl_sampler_keyword` and its call site from `crates/al-hle/src/d3dcompiler.rs`.
- Replaced its unit test with `d3d_compile_accepts_unmodified_imgui_legacy_sampler_keyword_natively`, proving unmodified Dear ImGui `sampler sampler0; Texture2D texture0;` compiles directly through `hle_d3d_compile` -> `al-shader` into valid DXBC with `0` leaked COM objects.
- Re-verified `imgui_win32_dx11.exe` live on Wayland (`1280x800`, 60 frames, 60.4 FPS, `0` HLE errors, `0` leaked COM objects, `d3dcompiler_47.dll=2`, `imgui_dx11_w8_native.png`, `55,719 B`, `d772f7876fb46820`). Visual inspection via `read_file` confirmed crisp font rendering and widgets.

## Part B: Real D3D11 and Compute Shader Bugs Fixed

1. **D3D11 `CheckFormatSupport` MSAA, 3D/Cube, Comparison Sample, Display, and Typed UAV Flags (`crates/al-hle/src/d3d11_com.rs`)**
   - Running Sokol's `pixelformats-sapp_d3d11.exe` showed columns 1-4 (`sample`, `filter`, `render`, `blend`) working across all 23 pixel formats, while column 5 (`msaa`) showed a red X for every single format (`pso_compiled=70`).
   - Root cause: `dev_check_format_support_impl` omitted `D3D11_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET` (`0x0020_0000`), `D3D11_FORMAT_SUPPORT_MULTISAMPLE_LOAD` (`0x0040_0000`), `D3D11_FORMAT_SUPPORT_TEXTURE3D` (`0x0000_0040`), `D3D11_FORMAT_SUPPORT_TEXTURECUBE` (`0x0000_0080`), `D3D11_FORMAT_SUPPORT_SHADER_SAMPLE_COMPARISON` (`0x0000_0400`), and `D3D11_FORMAT_SUPPORT_TYPED_UNORDERED_ACCESS_VIEW` (`0x0200_0000`), and had `0x0004_0000` (`MULTISAMPLE_RESOLVE`) mislabeled as `DISPLAY` (`0x0008_0000`).
   - Fix: updated `dev_check_format_support_impl` with the exact official Win32 `D3D11_FORMAT_SUPPORT_*` constants from `d3d11.h`.
   - Result: `pixelformats-sapp_d3d11.exe` now compiles `116` PSOs (up from `70`) and renders a full **23/23 formats x 5/5 columns (115/115 tiles)** including 4x MSAA and resolve with `0` HLE errors and `0` leaked COM objects (`pixelformats-sapp_d3d11_v2.png`, `56,788 B`, `a7aec41a06ad70fb`).

2. **Compute Entry-Point Struct Parameters (`crates/al-hle/src/d3dcompiler.rs`)**
   - Running `instancing-compute-sapp_d3d11.exe` left all particles stuck at `(0, 0, 0)` (`19,671 B`, `08b0d6f14fff080a`) and `computeboids-sapp_d3d11.exe` compiled only 1 PSO, both logging `error X3502: compute parameter missing semantic` on `void main(SPIRV_Cross_Input stage_input)` emitted by `sokol-shdc.exe`.
   - Fix: added a temporary `cs_*`-only `flatten_compute_input_struct_params` helper (to be retired once `al-shader` adds native compute struct-parameter semantic lowering) that rewrites compute entry-point struct parameters whose members carry `SV_*` semantics into flat entry-point parameters, plus unit test `flatten_compute_input_struct_params_handles_spirv_cross_compute_entry`.
   - Result: `instancing-compute-sapp_d3d11.exe` compiled `3` PSOs (`cs_init`, `cs_update`, `display`) with `0` shader errors and erupted the full 3D compute-driven octahedral particle fountain (`89,472 B`, `fd36ce5e885939d0`). `computeboids-sapp_d3d11.exe` compiled `2` PSOs (`cs` ping-pong `ByteAddressBuffer` SRV + `RWByteAddressBuffer` UAV, `display` VS `ByteAddressBuffer` SRV) and actively flocked across frames 2 (`e39caeb8b0140fed`), 80 (`19915194ca70ca3a`), and 200 (`610dd6c178fcb148`).

## Sokol Wave 8 Captures (Live Linux Wayland, Visually Inspected)

All 16 captures below were visually inspected via `read_file`. Note: `computeboids-sapp` used a pure-C no-op `cimgui` header stub in the WSL build dir for the overlay menu while running the unmodified `.c` simulation and renderer. `pixelformats-sapp` used a `sokol_gl`-backed `igImage` grid shim in the WSL build dir so every real `sg_view` across all 5 capability columns was rendered visibly.

| Sample | Technique | D3D11 Capture | GLCore33 WGL Capture |
| --- | --- | --- | --- |
| `instancing-compute-sapp` | CS init/update (`RWByteAddressBuffer`) -> instanced 3D vertex buffer | `instancing-compute-sapp_d3d11_v2.png` (89,472 B, `fd36ce5e885939d0`) | `instancing-compute-sapp_gl.wgl.png` (1,440,773 B, `737b02e1596cea84`) |
| `computeboids-sapp` | CS flocking ping-pong (SRV+UAV) -> VS SRV triangles | `computeboids-sapp_d3d11_v2.png` (240,842 B, `19915194ca70ca3a`); f200: `241,679 B`, `610dd6c178fcb148` | `computeboids-sapp_gl.wgl.png` (1,440,773 B, `3a028520cdd916ab`) |
| `vertexpull-sapp` | Vertex pulling from `ByteAddressBuffer` SRV in VS (no VB) | `vertexpull-sapp_d3d11_f20.png` (24,287 B, `7a4673be0fd74270`) | `vertexpull-sapp_gl.wgl.png` (1,440,773 B, `4eef8a5e710b7cee`) |
| `uvwrap-sapp` | Repeat, clamp, border, and mirrored-repeat texture wrap | `uvwrap-sapp_d3d11.png` (26,232 B, `2561865aff7b6a69`) | `uvwrap-sapp_gl.wgl.png` (1,440,773 B, `5769ec15901adfc3`) |
| `sgl-sapp` | `sokol_gl` immediate-mode 2D/3D + textured cube | `sgl-sapp_d3d11.png` (47,620 B, `eeee02b7b46f7fb0`) | `sgl-sapp_gl.wgl.png` (787,072 B, `83e42f694da6d86f`) |
| `sgl-context-sapp` | `sokol_gl` multi-context offscreen pass onto rotating 3D cube | `sgl-context-sapp_d3d11.png` (47,608 B, `ea1a423be5681235`) | `sgl-context-sapp_gl.wgl.png` (1,440,773 B, `5f177944029c28cc`) |
| `pixelformats-sapp` | 23 formats x 5 columns (sample, filter, render, blend, MSAA) | `pixelformats-sapp_d3d11_v2.png` (56,788 B, `a7aec41a06ad70fb`, 115/115 tiles) | `pixelformats-sapp_gl.wgl.png` (1,440,773 B, `1b72f88dd1f04f6c`) |
| `saudio-sapp` | `sokol_audio` WASAPI streaming thread lifecycle (`ole32.dll=3`) | `saudio-sapp_d3d11_f40.png` (5,208 B, `cb239887f6b5e05c`, `0` errors) | `saudio-sapp_gl.wgl.png` (360,393 B, `71cf75c1dd5c146b`) |

## Regression Re-Verification (9 Existing Live Wayland Apps)

| App | Stack | Status | Dims, Size & Hash |
| --- | --- | --- | --- |
| `tex3d-sapp_d3d11.exe` | Sokol D3D11 3D texture | PASS (`rc=0`, `0` errors, `0` leaks) | 343,627 B, `acf07474b2355a17` |
| `shadows-sapp_d3d11.exe` | Sokol D3D11 shadow map | PASS (`rc=0`, `0` errors, `0` leaks) | 160,300 B, `da18fada5e1abfc3` |
| `CactusViewer.exe` | v2.3.0 (C++ Win32 + D3D11) | PASS (byte-identical to Wave 6/7) | 42,721 B, `2ea67b924fdcb4f4` |
| `tic80.exe` | 1.4.1 (C D3D11, f180) | PASS (`rc=0`, `0` errors, `0` leaks) | 29,904 B, `02ae6170205f5e45` |
| `7zFM.exe` | 26.06 x64 (C++ Win32) | PASS (byte-identical to Wave 5-7) | 2,971,723 B, `af8b7128194eb0fc` |
| `Notepad4.exe` | v26.12r6496 (C/C++ Win32) | PASS (byte-identical to Wave 5-7) | 3,473,302 B, `b94c2cbe1416bb64` |
| `SciTE.exe` | 5.5.2 (C++ Win32) | PASS (byte-identical to Wave 3-7) | 1,380,303 B, `c0bf2ab358131d31` |
| `putty.exe` | 0.85 (C Win32) | PASS (byte-identical to Wave 3-7) | 860,893 B, `5d26e9fc902f8868` |
| `rfxgen.exe` | v5.0 (C Raylib/Raygui WGL) | PASS (byte-identical to Wave 3-7) | 1,165,988 B, `b49d19ed002eb754` |

## Follow-Up Noted (Outside Scope of `al-hle` Worktree)

- Native `cs_*` struct-parameter system-value semantic lowering (`struct SPIRV_Cross_Input { uint3 id : SV_DispatchThreadID; }; void main(SPIRV_Cross_Input x)`) can be added in `crates/al-shader` so `flatten_compute_input_struct_params` in `crates/al-hle/src/d3dcompiler.rs` can be retired just like `normalize_legacy_hlsl_sampler_keyword`.

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (`0` warnings, `0` errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle`: PASS (`825` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime`: PASS (`199` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
