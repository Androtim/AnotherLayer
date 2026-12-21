# Entry 0497: M12+M13 Wave 36 (D3D12 ExecuteIndirect Fixes, D3D11 Buffer SRV/UAV Offset Fix, and 24 Unmodified Sokol/Raylib Binaries)

Date: 2026-12-21
Branch: `entry497-m12-m13-wave36-d3d12-indirect-sokol-raylib-apps` (base `925b4f7`)

## Summary

Wave 36 built and ran a native Win64 C++ D3D12 GPU-driven `ExecuteIndirect` proof app (`d3d12_gpu_driven_indirect_app.exe`) exercising `CreateCommandSignature` (`DISPATCH`, `DRAW`, and `CONSTANT` + `DRAW`), GPU count buffers, `max_count == 0` guards, UAV-to-`INDIRECT_ARGUMENT` barriers, and UAV-to-SRV barriers; caught and fixed two real `al-hle` D3D12 `ExecuteIndirect` bugs; verified 24 brand-new unmodified official upstream C/C++ sample binaries (7 distinct Sokol samples across D3D11 and GLCore33 plus 10 distinct Raylib 5.5 examples, 17 distinct samples total); visually caught and fixed a real `al-hle` D3D11 bug where buffer SRV/UAV views hardcoded `offset: 0` and ignored `FirstElement`/`NumElements` (`sbufoffset-sapp_d3d11.exe` went from solid olive green to matching GLCore33 identically); documented one visual discrepancy in `sgl-lines-sapp_d3d11.exe`; and re-verified 10/10 standard regressions with bit-for-bit identical PNG SHA256 hashes vs Wave 35. All Wave 36 sources, compiled binaries, and PNG captures stayed on `D:\` (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w36`, `180M`) to protect `C:\` disk space.

1. **`ExecuteIndirect` Fixes in `crates/al-hle/src/d3d12_com.rs`:**
   - **Bug A (`max_count == 0` uncounted `DispatchIndirect`):** Before the fix, `for idx in 0..u64::from((*max_count).max(1))` executed 1 indirect dispatch even when the caller passed `MaxCommandCount = 0`. In `d3d12_gpu_driven_indirect_app.exe`, the zero-count poison guard fired (`hits[2]=1040` instead of `0`). Added an early no-op check when `*max_count == 0` and extracted `expand_uncounted_dispatch_offsets` using `0..u64::from(max_count)`.
   - **Bug B (State-prefix `ExecuteIndirect` with CPU arg buffer + GPU count buffer):** Before the fix, `cpu_populated` checked only `arg_res_id`, ignoring whether `count_res_id` resided in a GPU-written `DEFAULT` heap (`heap_kind == 1 && !dirty_from_cpu`). When `state_draw_args` lived in an `UPLOAD` heap and `state_draw_count` was written on the GPU (`count=2`, `max_count=3`), `emit_cpu_expanded_indirect` ignored the GPU count and drew poison slot 2 (`state_px=(255,16,16,255)` solid red). Added `indirect_buf_is_cpu_populated` and updated `PendingGpuIndirectExpand` to track `arg_cpu_populated` and `count_cpu_populated` separately so only GPU-written buffers are read back from Vulkan while CPU-populated buffers are read straight from guest memory. Also filtered `count_res_id == Some(0)` cleanly in both `ExecuteIndirect` and `emit_cpu_expanded_indirect`.
   - After the fix: `d3d12_gpu_driven_indirect_app.exe` printed `INDIRECT_STATS hits=(320,256,0,0) state_px=(64,224,92,255) gap_px=(18,23,36,255)` and `INDIRECT_CHECK PASS` (`rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=372.76ms`, `sha256=83658e6e71cc0705`). Visually verified all 3 counted draw tiles, the full bottom-left UAV-to-SRV atlas tile, and both emerald + amber state-prefix panels with zero red or magenta poison pixels.

2. **D3D11 Buffer SRV/UAV View Offset Fix in `crates/al-hle/src/d3d11_com.rs`:**
   - Visual inspection of `sbufoffset-sapp_d3d11.exe` revealed a solid olive-green frame (rotating cube completely missing), whereas `sbufoffset-sapp_gl.exe` rendered the expected pink/blue cube.
   - Root cause: `collect_bound_slots_for_stage` hardcoded `offset: 0` and full buffer byte width for all buffer SRV/UAV slots (`kind` `2`, `4`, `12`, `13`), ignoring `D3D11_BUFFER_SRV`, `D3D11_BUFFEREX_SRV`, and `D3D11_BUFFER_UAV` `FirstElement`, `NumElements`, `StructureByteStride`, and `RAW` flags.
   - Added `buffer_view_byte_range` (handling `BUFFER`, `BUFFEREX`, `RAW` 4-byte stride, `structure_byte_stride`, and typed `dxgi_format_byte_size`, clamped safely to the buffer length) and wired it through all four buffer binding paths (`StorageBuffer` SRV/UAV and `TexelBuffer` SRV/UAV).
   - After the fix: `sbufoffset-sapp_d3d11.exe` renders the crisp rotating pink/blue cube matching GLCore33 (`rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=794.58ms`, `sha256=665b9d148ed0b32b`).

3. **24 Brand-New Unmodified Official Upstream C/C++ Binaries (17 Distinct Samples):**
   - **7 Sokol samples x D3D11 (`hlsl5`) + GLCore33 (`glsl430`) = 14 binaries** (compiled with `sokol-shdc.exe` inside `al-run --no-gpu` and Zig 0.15.2): `clear-sapp`, `debugtext-layers-sapp`, `debugtext-printf-sapp`, `sbufoffset-sapp`, `sgl-lines-sapp`, `shared-bindings-sapp`, `triangle-sapp`. (Note: `draw-indirect-sapp` requires `cimgui.h`, which is not in the shared minimal stub headers, so it was skipped.)
   - **10 Raylib 5.5 C examples = 10 binaries** (compiled with `-DPLATFORM_DESKTOP` matching desktop `libraylib.a`, with category `resources/` copied when referenced): `core_3d_picking`, `core_scissor_test`, `models_box_collisions`, `models_first_person_maze`, `shaders_shapes_textures`, `textures_fog_of_war`, `textures_image_drawing`, `textures_particles_blending`, `textures_polygon`, `textures_textured_curve`.
   - 24/24 ran with `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, and every captured PNG was visually inspected.
   - **Open visual finding:** `sgl-lines-sapp_d3d11.exe` (`sample_count=4`, `LINE_LIST`/`LINE_STRIP`) shows diagonal magenta block artifacts not present in `sgl-lines-sapp_gl.exe` on the same Lavapipe LLVM 21.1.8 backend (`non_black_px=106714` vs `52477`). `crates/al-hle/src/d3d11_com.rs` forwards `depth_clip_enable`, `fill_mode`, `cull_mode`, and `topology` directly, so this is flagged for a follow-up `al-rhi`/Lavapipe MSAA line clipping check outside Wave 36 scope.

4. **10/10 Standard Regression Re-Verification:**
   - Re-ran all 10 standard Wayland and audio regressions: 10/10 pass with bit-for-bit identical PNG SHA256 hashes vs Wave 35 across all 9 graphics/UI apps plus `audio_decoders_probe.exe` (`SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`).

## Unit Tests Added

- `crates/al-hle/src/d3d12_com_tests.rs`: added `entry497_indirect_cpu_vs_gpu_expansion_and_zero_max_count`.
- `crates/al-hle/src/d3d11_com.rs`: added `entry497_d3d11_buffer_srv_uav_respects_first_element_and_num_elements`.

## Scope & Files Changed

- `crates/al-hle/src/d3d11_com.rs`
- `crates/al-hle/src/d3d12_com.rs`
- `crates/al-hle/src/d3d12_com_tests.rs`
- `docs/devlog/entries/0497_m12_m13_wave36_d3d12_indirect_sokol_raylib_apps.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `xtask` were left untouched. Zero external crates added.

## Wave 36 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `d3d12_gpu_driven_indirect_app.exe` | Win64 C++ D3D12 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=372.76ms` (`390.65ms` final re-run), `hits=(320,256,0,0)`, `state_px=(64,224,92,255)`, `gap_px=(18,23,36,255)`, `INDIRECT_CHECK PASS`, `sha256=83658e6e71cc0705`. 3 counted draw tiles, 1 full UAV-to-SRV atlas tile, emerald + amber state-prefix panels, zero red/magenta poison. |
| `clear-sapp_d3d11.exe` | Unmodified Sokol, D3D11 (`400x300`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=32`, `wall=728.31ms`, `sha256=1ff253a803485506`. Solid animated orange clear. |
| `clear-sapp_gl.exe` | Unmodified Sokol, GLCore33 (`400x300`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=756.81ms`, `sha256=71a7299f58bfd9f9`. Matches D3D11. |
| `debugtext-layers-sapp_d3d11.exe` | Unmodified Sokol, D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=32`, `wall=790.91ms`, `sha256=bb01f89acfd0bdac`. Crisp layered `Layer 0`/`1`/`2` text over red/green/blue bands. |
| `debugtext-layers-sapp_gl.exe` | Unmodified Sokol, GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=849.29ms`, `sha256=f7c2aa242f852b84`. Matches D3D11. |
| `debugtext-printf-sapp_d3d11.exe` | Unmodified Sokol, D3D11 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=32`, `wall=1755.37ms`, `sha256=f14d9f0a0b73815a`. Red/blue/green formatted text with 3 custom fonts. |
| `debugtext-printf-sapp_gl.exe` | Unmodified Sokol, GLCore33 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=768.31ms`, `sha256=fdaa6fc568998c45`. Matches D3D11. |
| `sbufoffset-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=32`, `wall=794.58ms`, `sha256=665b9d148ed0b32b`. Fixed via `buffer_view_byte_range`: pink/blue rotating cube over olive background (was missing cube `f724dbd004fb4b5a`). |
| `sbufoffset-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=859.65ms`, `sha256=6093079ea35da1a9`. Matches fixed D3D11. |
| `sgl-lines-sapp_d3d11.exe` | Unmodified Sokol, D3D11 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=32`, `wall=717.68ms`, `sha256=b93a9db65b726f06`. Known visual artifact: diagonal magenta block staircases on MSAA 4x lines (`non_black_px=106714`). |
| `sgl-lines-sapp_gl.exe` | Unmodified Sokol, GLCore33 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=729.01ms`, `sha256=1b07cd08a391b219`. Crisp perspective magenta grids, yellow curve fan, colored hairball (`non_black_px=52477`). |
| `shared-bindings-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=32`, `wall=840.36ms`, `sha256=94dbff79411d9f1f`. Three crisp checkered cubes (red, green, blue). |
| `shared-bindings-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=854.20ms`, `sha256=31ae174547f3f258`. Matches D3D11. |
| `triangle-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=32`, `wall=705.69ms`, `sha256=8b59549649120bca`. Smooth RGB triangle. |
| `triangle-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=764.69ms`, `sha256=71c27faf05a566f9`. Matches D3D11. |
| `core_3d_picking.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=791.98ms`, `sha256=fe8c139e46a6c96f`. Crisp gray 3D cube over grid + FPS HUD. |
| `core_scissor_test.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=859.29ms`, `sha256=d9a877fdded29e61`. Crisp red rectangle clipped to scissor region in top-left. |
| `models_box_collisions.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=836.83ms`, `sha256=a01b15fa60cb31ca`. Green box, gray cube, wireframe sphere on 3D grid. |
| `models_first_person_maze.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=875.58ms`, `sha256=7b6cb252f2a70617`. Perspective textured maze corridor with cyan floor/yellow ceiling. |
| `shaders_shapes_textures.exe` | Unmodified Raylib 5.5 GLSL 330 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=906.42ms`, `sha256=ce53413132793154`. Shapes, gradient rect, and grayscale sprite via custom shader. |
| `textures_fog_of_war.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=843.21ms`, `sha256=0060e73a05ee15cd`. Soft fog-of-war revealed blue tiles around red marker. |
| `textures_image_drawing.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=841.98ms`, `sha256=ab3ebc3deff762b1`. Composed cat + parrot texture with overlaid vector shapes and text. |
| `textures_particles_blending.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=825.55ms`, `sha256=125d924181064dfe`. Alpha-blended particle smoke puff at default cursor `(0,0)`. |
| `textures_polygon.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=835.27ms`, `sha256=5fd1bd28fbddab19`. Textured cat polygon rotated cleanly. |
| `textures_textured_curve.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=889.42ms`, `sha256=9abb79b28683284a`. Smooth Bezier-curved textured road with control handles. |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Wave 35). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Wave 35). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=568.72ms`, `sha256=663ba0ddcb921fc5` (MATCH vs Wave 35). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Wave 35). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=428.15ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Wave 35). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=644.94ms`, `sha256=df4839aa9cb1db58` (MATCH vs Wave 35). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=294.75ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Wave 35). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=578.10ms`, `sha256=3556f49e175bcc01` (MATCH vs Wave 35). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=461.56ms`, `sha256=3899d69b8d5e1337` (MATCH vs Wave 35). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=328.11ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors, `rustc 1.100.1`)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`1002` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`201` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 36 test binary cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w36`): `180M`
- WSL disk usage (`df -h /`): `89G` used, `868G` available (`10%` used)
