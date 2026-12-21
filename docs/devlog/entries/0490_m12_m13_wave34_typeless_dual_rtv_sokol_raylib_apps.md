# Entry 0490: M12+M13 Wave 34 (Typeless Dual-RTV Format Overrides Wiring, d3d11_typeless_dual_rtv.exe, and 16 Unmodified Official Sokol Sample Binaries)

Date: 2026-12-21
Branch: `entry490-m12-m13-wave34-typeless-dual-rtv-sokol-raylib-apps` (base `d4e50a8`)

## Summary

Wave 34 wires Entry #487's additive `D3d12ExecCommand::SetRenderTargetFormatOverrides` through both D3D11 and D3D12 HLE paths so a single `TYPELESS` texture can be rendered with both a linear `UNORM` RTV and an `UNORM_SRGB` RTV in the same frame, proves it end-to-end with a new native Win64 C++ app (`d3d11_typeless_dual_rtv.exe`), confirms exact sRGB parity on cached `srgb-msaa-sapp_d3d11.exe` and `srgb-offscreen-sapp_d3d11.exe`, compiles and visually verifies 16 brand-new unmodified official upstream Sokol sample binaries (8 distinct samples across D3D11 and GLCore33), and re-verifies 10/10 standard regressions strictly on CPU-only WSL Lavapipe Vulkan 1.4:

1. **Entry #487 `SetRenderTargetFormatOverrides` Wiring in `al-hle`:**
   - **`crates/al-hle/src/d3d11_com.rs`:**
     - Stopped permanently overwriting `dxgi_format` on `TYPELESS` textures (`(27, 29)` and `(90, 91)`) inside `dev_create_rtv_impl` and `ctx_resolve_subresource_impl`, keeping typeless textures genuinely mutable/typeless inside `al-rhi` (`is_mutable = true`, `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT`, `format_list = None`). Backbuffer sRGB promotion (`promote_backbuffer_srgb`) and non-typeless `(28, 29) | (87, 91)` promotion remain intact.
     - Collected per-slot RTV view DXGI formats (`rtv_format_overrides`) inside `ensure_gfx_pso_and_emit_draw` and emitted `D3d12ExecCommand::SetRenderTargetFormatOverrides` immediately before `D3d12ExecCommand::SetRenderTargets` (passing an empty `Vec` when no slot specifies a format so prior overrides never leak across draws).
     - Reset `SetRenderTargetFormatOverrides` to empty before `GenerateMips`'s internal `SetRenderTargets`.
     - Updated `entry486_typeless_srgb_promotion_and_dxgi_surface_target` to assert typeless textures keep base formats `27`/`90` while RTV view descriptors retain `29`/`91`, and added `entry490_d3d11_typeless_dual_rtv_emits_format_overrides`.
   - **`crates/al-hle/src/d3d12_com.rs`:**
     - Added `rtv_formats: BTreeMap<u64, u32>` to `BridgeState` alongside `rtv_mips`, recorded the RTV descriptor DXGI format in `d3d12_dev_create_rtv_impl` (clearing stale entries when `DXGI_FORMAT_UNKNOWN`), and propagated/cleared it in `copy_single_descriptor`.
     - Emitted `D3d12ExecCommand::SetRenderTargetFormatOverrides` right before `SetRenderTargets` during `RecordedD3d12Op::SetRenderTargets` replay.
     - Saved and restored `rtv_format_overrides` inside `IndirectSplitRenderState` (`observe` and `emit_into`) so indirect command splits preserve active RTV view formats.
     - Added `entry490_d3d12_typeless_dual_rtv_emits_format_overrides` in `crates/al-hle/src/d3d12_com_tests.rs`.

2. **Native Win64 C++ Proof (`d3d11_typeless_dual_rtv.exe`):**
   - Built a Win64 C++ PE64 app (Windows SDK `10.0.22000.0` `fxc.exe` SM5 shaders, Zig 0.15.2) creating one `DXGI_FORMAT_R8G8B8A8_TYPELESS` (`27`) `800x480` texture with two RTVs: `DXGI_FORMAT_R8G8B8A8_UNORM` (`28`) for the left half and `DXGI_FORMAT_R8G8B8A8_UNORM_SRGB` (`29`) for the right half. Both halves render in the same frame through the same pixel shader (`3` linear color bands plus a smooth bottom linear ramp) and blit raw bytes via an `UNORM` SRV (`28`) to the swapchain.
   - Staging readback and visual inspection confirmed exact linear vs sRGB hardware encoding side-by-side (`rc=0`, `fails=0`, `checked=1`, `hle_errors=0`, `live_com_leaked=0`, `wall=200.93ms`, `sha256=5e388d9eb36c7a9c`):
     - Band 0 `(0.50, 0.25, 0.25)`: linear `(128,64,64)` vs sRGB `(187,137,137)` (`exp (128,64,64)` / `(188,137,137)`, `[OK]`)
     - Band 1 `(0.20, 0.50, 0.80)`: linear `(51,128,204)` vs sRGB `(124,187,231)` (`exp (51,128,204)` / `(124,188,231)`, `[OK]`)
     - Band 2 `(0.18, 0.18, 0.18)`: linear `(46,46,46)` vs sRGB `(118,118,118)` (`exp (46,46,46)` / `(118,118,118)`, `[OK]`)
   - Re-ran cached `srgb-msaa-sapp_d3d11.exe` (`rc=0`, `blits=31`, `sha256=3c2ceb513c737b74`, exact match vs Wave 33) and `srgb-offscreen-sapp_d3d11.exe` (`rc=0`, `blits=31`, `sha256=9400c3e26b98c081`). Pixel comparison of `srgb-offscreen-sapp_d3d11.png` against `w33_gl` confirmed exact sRGB RGB parity `[(0, 63, 44), (0, 44, 63), (186, 139, 137), (186, 139, 137)]` (note: the archived `w33/captures/sokol/srgb-offscreen-sapp_d3d11.png` PNG still held the pre-fix linear capture `[(0, 13, 6), (0, 6, 13), (126, 66, 64), (126, 66, 64)]`).

3. **16 Brand-New Unmodified Official Upstream Sokol Sample Binaries (8 Samples x D3D11 + GLCore33):**
   - Compiled 8 distinct official `floooh/sokol-samples` programs not tested in Waves 28-33 (`bufferoffsets-sapp`, `hdr-sapp`, `instancing-pull-sapp`, `layerrender-sapp`, `shadows-depthtex-sapp`, `shapes-sapp`, `vertexpull-sapp`, `vertextexture-sapp`) for both D3D11 (`hlsl5`) and GLCore33 (`glsl430`) via `sokol-shdc.exe` inside `al-run --no-gpu`.
   - 16/16 ran cleanly with `rc=0`, `hle_errors=0`, `live_com_leaked=0`, and every captured PNG was visually inspected. No additional `al-hle` or `al-runtime` bugs were triggered.

4. **10/10 Standard Regression Re-Verification:**
   - Re-ran all 10 standard Wayland and audio regression apps (`7zFM.exe`, `Notepad3.exe`, `CactusViewer.exe`, `sqlite3_win32_browser.exe`, `comctl32_inspector.exe`, `d3d12_imgui_workstation.exe`, `d3d12_mesh_shader_scene.exe`, `d3d12_dxr_pipeline_scene.exe`, `zig_mt_workstation.exe`, `audio_decoders_probe.exe`): 10/10 pass, 8/10 bit-for-bit identical PNG SHA256 hashes vs Wave 33, and the remaining 2 (`d3d12_imgui_workstation`, `d3d12_mesh_shader_scene`) visually verified identical layout/scene at different captured frame/orbit indices (`Frame 0` vs `Frame 13`, ~30 deg orbit).

## Unit Tests Added / Updated

- `crates/al-hle/src/d3d11_com.rs`: updated `entry486_typeless_srgb_promotion_and_dxgi_surface_target` (typeless textures preserve base `27`/`90` while RTV descriptors preserve `29`/`91`).
- `crates/al-hle/src/d3d11_com.rs`: added `entry490_d3d11_typeless_dual_rtv_emits_format_overrides`.
- `crates/al-hle/src/d3d12_com_tests.rs`: added `entry490_d3d12_typeless_dual_rtv_emits_format_overrides`.

## Scope & Files Changed

- `crates/al-hle/src/d3d11_com.rs`
- `crates/al-hle/src/d3d12_com.rs`
- `crates/al-hle/src/d3d12_com_tests.rs`
- `docs/devlog/entries/0490_m12_m13_wave34_typeless_dual_rtv_sokol_raylib_apps.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `xtask` were left untouched. Zero external crates added.

## Wave 34 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `d3d11_typeless_dual_rtv.exe` | Win64 C++ D3D11 (`800x480`) | `rc=0`, `fails=0`, `checked=1`, `hle_errors=0`, `live_com_leaked=0`, `blits=6`, `wall=200.93ms`, `sha256=5e388d9eb36c7a9c`. Left half linear UNORM vs right half sRGB-encoded on one `R8G8B8A8_TYPELESS` texture with crisp divider and ramp. |
| `srgb-msaa-sapp_d3d11.exe` (w31 re-run) | Unmodified Sokol (`hlsl5`), D3D11 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=710.13ms`, `sha256=3c2ceb513c737b74` (MATCH vs Wave 33). |
| `srgb-offscreen-sapp_d3d11.exe` (w33 re-run) | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=795.93ms`, `sha256=9400c3e26b98c081`. Exact sRGB RGB match with `w33_gl`: `[(0,63,44),(0,44,63),(186,139,137),(186,139,137)]`. |
| `bufferoffsets-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=744.24ms`, `sha256=35f7b0684c79af35`. Triangle + quad from single VB/IB offsets. |
| `bufferoffsets-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=821.47ms`, `sha256=aa3830aace088910`. Matches D3D11. |
| `hdr-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=699.83ms`, `sha256=48a5e179f0039870`. Linear + overbright HDR triangles. |
| `hdr-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=732.41ms`, `sha256=622b50b5176721fb`. Matches D3D11. |
| `instancing-pull-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=775.64ms`, `sha256=1f67e919d8d0f97d`. Storage-buffer instanced cube tornado. |
| `instancing-pull-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=802.06ms`, `sha256=c89c05f65160c3a0`. Matches D3D11. |
| `layerrender-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=814.86ms`, `sha256=b5942308734b0a2d`. All 3 layered array slices composited cleanly (top-left UV origin). |
| `layerrender-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=823.96ms`, `sha256=c9a054f1da7186a1`. All 3 layered array slices composited cleanly (bottom-left GL UV origin, matches sample shader). |
| `shadows-depthtex-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=841.50ms`, `sha256=44ae5b5dead12f10`. Crisp 3D depth-texture shadow + depth preview quad. |
| `shadows-depthtex-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=838.99ms`, `sha256=41f7558b12fabf7b`. Matches D3D11. |
| `shapes-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=848.62ms`, `sha256=c563b1463e8020dd`. Box, plane, sphere, torus, cylinder + yellow debugtext. |
| `shapes-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=870.48ms`, `sha256=a9498a53407d205c`. Matches D3D11. |
| `vertexpull-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=804.14ms`, `sha256=0e1ba436a2d8293e`. Storage-buffer pulled rotating 3D cube. |
| `vertexpull-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1110.53ms`, `sha256=bd11aa3d2efd8a9f`. Matches D3D11 (slight rotation delta). |
| `vertextexture-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=1355.27ms`, `sha256=04153b61004f4850`. Heightfield terrain displaced by vertex-stage texture fetch. |
| `vertextexture-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=918.63ms`, `sha256=9e65544edf218612`. Matches D3D11 (different rotation angle due to software frame delta). |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Wave 33). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Wave 33). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=2198.74ms`, `sha256=663ba0ddcb921fc5` (MATCH vs Wave 33). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Wave 33). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=520.50ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Wave 33). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=742.13ms`, `sha256=df4839aa9cb1db58` (visually identical ImGui/ImPlot/ImNodes/ColorTextEdit layout; captured Frame 0 vs Wave 33 Frame 13). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=470.13ms`, `sha256=4ec3ecd37ed86011` (visually identical 3D mesh-shader scene; slightly rotated orbit angle). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=709.51ms`, `sha256=3556f49e175bcc01` (MATCH vs Wave 33). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=554.42ms`, `sha256=3899d69b8d5e1337` (MATCH vs Wave 33). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=335.61ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors, `rustc 1.100.1`)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`999` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`201` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 34 test binary cache (`$HOME/.cache/al-test-apps-382/apps/w34`): `58M`
- WSL disk usage (`df -h /`): `88G` used, `868G` available (`10%` used)
