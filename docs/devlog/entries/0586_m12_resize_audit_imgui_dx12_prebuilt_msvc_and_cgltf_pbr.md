# Entry #586 - M12 `ResizeBuffers` Extent Audit, Upstream `ocornut/imgui` Win32 DX12 Demo, Prebuilt MSVC Win64 Binaries (`ripgrep`/`jq`), and `cgltf` PBR D3D12 Viewer

**Date:** 2026-12-22
**Branch:** `entry586-m12-resize-audit-imgui-dx12-prebuilt-msvc-and-cgltf-pbr` (from `5f089a8`)
**Scope:** Diagnostics and M12 app compatibility verification only (0 Rust source files modified; 0 external crates added).

## 1. `IDXGISwapChain3::ResizeBuffers` Extent Mismatch Audit (from Entry #583)

Entry #583 observed that `d3d12_guest_bundle_uav_resize_app.exe` resized its swapchain `512x512 -> 800x600 -> 640x480` (`recreates=2`, `GetDesc()` returned `640x480`), yet the captured PNG stayed `512x512`.

Re-running the exact binary under both default WSLg Wayland and headless mode isolates the cause immediately:

| Mode | Reported Swapchain Extent | Recreates | Captured PNG | Non-Black Pixels | `sha256` |
| --- | --- | --- | --- | --- | --- |
| Default (`LinuxWayland`) | `512x512` (`VK_FORMAT_44`, `Mailbox`) | `2` | `512x512` | `262144` | `2eb4448f8e017f1c...` |
| `AL_HEADLESS=1` (`Headless`) | `640x480` (`VK_FORMAT_37`, `Fifo`) | `2` | `640x480` | `307200` | `487fba8e3b59d68d...` |

**Root cause:**
- `crates/al-hle/src/d3d12_com.rs` (`dxgi_swapchain_resize_buffers_impl`, lines 11158-11376) handles `ResizeBuffers` correctly: it updates `sc.width`/`sc.height` and backbuffer resource descriptors to `800x600` and then `640x480`, and forwards the resize request via `request_swapchain_os_window_resize` / `resize_swapchain`.
- In `crates/al-rhi/src/wsi_presenter.rs` (`LiveVkSwapchain::resize`, lines 9763-9771), the non-headless branch calls `win.sync_pending_resize()` and then selects `eff = self.native_win.as_ref().map(|w| w.client_extent()).filter(|&(cw, ch)| cw > 0 && ch > 0).unwrap_or((target_w, target_h))`. On WSLg Wayland, `client_extent()` remains `512x512` until the Wayland compositor sends a new configure event, so `create_or_recreate_swapchain` recreates the swapchain at `512x512` instead of the requested `target_w x target_h`.
- Because `crates/al-rhi/src/wsi_presenter.rs` overlaps open community draft PR #94, it was left untouched in this entry. A follow-up after PR #94 lands can prefer explicit non-zero `(target_w, target_h)` when the compositor has not yet delivered the pending configure event.

## 2. New Real Upstream Win64 Apps (Wave 77, `/mnt/d/AnotherLayer-cache/wsl-test-apps/w77/`)

### App A: Unmodified Upstream `ocornut/imgui` Win32 + DX12 Demo (`MIT`)
- Source: `https://github.com/ocornut/imgui` (`0774d98`), compiling `imgui.cpp`, `imgui_draw.cpp`, `imgui_tables.cpp`, `imgui_widgets.cpp`, `imgui_demo.cpp`, `backends/imgui_impl_win32.cpp`, `backends/imgui_impl_dx12.cpp`, and unmodified `examples/example_win32_directx12/main.cpp` with `zig c++ 0.15.2` (`x86_64-windows-gnu`, `-ld3d12 -ldxgi -ld3dcompiler_47`).
- Result: `exit_code=0 (crt_exit)`, `relocs=2186`, `imports=155 (hle=19, host=134, unresolved=0)`, `hle_calls=1314`, `hle_errors=0`, `live_com_leaked=0`, `wall=644.55ms`.
- Swapchain: `LinuxWayland 1280x800`, `presented=12`, `recreates=1`, `blits=12`, `quad_fallbacks=0`.
- Visual check (`imgui_win32_dx12_demo.png`, `1280x800`, `sha256=50e161452984e578...`): Crisp rendering of both the `Hello, world!` control panel and the `Dear ImGui Demo` window (`1.93.2 WIP (19313)`) with all 8 collapsing headers, menu bar, checkboxes, slider, and RGB drag controls.

### App B: Prebuilt Official Upstream Win64 Release Binaries (Zero Recompilation)
Downloaded directly from GitHub Releases into `/mnt/d/AnotherLayer-cache/wsl-test-apps/w77/prebuilt/`:

- **`BurntSushi/ripgrep` `16.0.0` (`rg.exe`, MSVC `x86_64-pc-windows-msvc`, MIT, 3.9 MB):**
  - `rg --version`: `exit_code=0`, reports `ripgrep 16.0.0 (rev 669cb4c755)` with `features:+pcre2` and runtime SIMD `+SSE2,+SSSE3,+AVX2`.
  - `rg -n --threads 4 -o ANOTHERLAYER_RG_HIT_[0-9]+_END .` across a 12-file corpus: `exit_code=0 (ExitProcess)`, `relocs=13388`, `seh_entries=3854`, `imports=132 (unresolved=0)`, `hle_calls=19579`, `hle_errors=0`, `wall=250.60ms`. Matched all 12 files cleanly with multi-threaded workers.
  - Note: passing a `Z:\mnt\d\...` path failed with Windows `os error 2` because AnotherLayer currently maps relative working directory paths rather than Wine-style `Z:` drive prefixes.
- **`jqlang/jq` `1.8.2` (`jq.exe`, Win64, MIT, 1011 KB):**
  - `jq --version`: `exit_code=0`, outputs `jq-1.8.2`.
  - `jq -c {project,top:[.items[]|select(.score>=97)|.name]|sort,avg:([.items[].score]|add/length)} data.json`: `exit_code=0 (crt_exit)`, `relocs=1358`, `seh_entries=1344`, `imports=214 (unresolved=0)`, `hle_calls=14741`, `hle_errors=0`, `wall=191.74ms`. Exact output: `{"project":"AnotherLayer","top":["cgltf","imgui","ripgrep"],"avg":97.25}`.

### App C: `cgltf` + `stb_image` `.glb` PBR Metallic-Roughness D3D12 Viewer (`MIT`)
- Sources: `https://github.com/jkuhlmann/cgltf` (`85cd623`) and `https://github.com/nothings/stb` (`2186693`), paired with a generated 45 KB binary glTF 2.0 scene (`scene.glb`) containing 4 nodes (textured copper-and-blue UV sphere, slate pedestal, two gold metallic pillars) and an embedded 128x128 PNG texture.
- Shaders: Cook-Torrance GGX PBR metallic-roughness VS/PS compiled with `fxc.exe` (`vs_5_0`/`ps_5_0`), `D32_FLOAT` depth buffer, ACES filmic tone mapping.
- Visual fix during verification: initial capture showed inverted backface culling (`FrontCounterClockwise = TRUE` on left-handed view/proj matrices). Flipping to `FrontCounterClockwise = FALSE` restored proper outward-facing shading on the pedestal, pillars, and sphere.
- Result: `exit_code=0 (crt_exit)`, `hle_calls=275`, `hle_errors=0`, `live_com_leaked=0`, `wall=348.93ms`, `READBACK_CHECK: center=(9,32,73,255) corner=(23,31,46,255) diff=42 PASS`, `800x600`, `sha256=425cd189b99168c6...`.
- Visual check (`cgltf_pbr_d3d12_app.png`): Clean GGX specular highlights on the checkered sphere, properly lit slate pedestal top, and crisp golden metallic pillars with depth occlusion.

## 3. Standard Regression Sweep (10 Apps)

| App | Exit | Capture `sha256` | Key Telemetry |
| --- | --- | --- | --- |
| `7zFM` | `124` (GDI timeout cap) | `a33a16ffb6d066dc` | Valid PNG captured |
| `Notepad3` | `124` (GDI timeout cap) | `1039bcb503800e46` | Valid PNG captured |
| `CactusViewer` | `0` | `1dd7182b09092002` | `hle_calls=6312`, `hle_errors=0`, `live_com_leaked=17`, `wall=605.49ms` |
| `sqlite3_win32_browser` | `124` (GDI timeout cap) | `b1f17f4868905aec` | `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | `0` | `afacc6e5f831f0f8` | `hle_calls=240`, `hle_errors=0`, `live_com_leaked=0`, `wall=558.15ms` |
| `d3d12_imgui_workstation` | `0` | `df4839aa9cb1db58` | `hle_calls=26453`, `hle_errors=0`, `live_com_leaked=0`, `wall=694.64ms` |
| `d3d12_mesh_shader_scene` | `0` | `4ec3ecd37ed86011` | `hle_calls=107`, `hle_errors=0`, `live_com_leaked=0`, `wall=365.91ms` |
| `d3d12_dxr_pipeline_scene` | `0` | `3556f49e175bcc01` | `hle_calls=135`, `hle_errors=0`, `live_com_leaked=0`, `wall=573.14ms` |
| `zig_mt_workstation` | `0` | `5762959f2b80e1c8` | `hle_calls=863`, `hle_errors=0`, `live_com_leaked=0`, `wall=664.22ms` |
| `audio_decoders_probe` | `0` | n/a | `xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `wall=407.40ms` |

## 4. Verification

- Windows `xtask policy` and `xtask devlog-check` run cleanly against `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`.
- No Rust crates or `Cargo.toml`/`Cargo.lock` were modified, so WSL `cargo clippy` / `cargo test` were not needed.
