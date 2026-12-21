# Entry 0483: M12+M13 Wave 32 (SM5 Tessellation Re-Verify, D3D11 Multi-Threaded Deferred Contexts & Shared PSO Cache, and Unmodified Sokol / Raylib 5.5 Samples)

Date: 2026-12-21
Branch: `entry483-m12-m13-wave32-d3d11-iso-tess-deferred-ctx-apps` (base `4faa592`)

## Summary

Wave 32 closes Entry #477's `d3d11_iso_tess.exe` follow-up after Entry #481, delivers and hardens a multi-threaded Win64 D3D11 deferred-context streaming workload (fixing three real bugs in `crates/al-hle/src/d3d11_com.rs`), runs 12 brand-new unmodified official upstream executables across Sokol and Raylib 5.5, and confirms 10/10 standard regressions strictly on CPU-only WSL Lavapipe Vulkan 1.4 with zero external crates:

1. **Wave 28/30 `d3d11_iso_tess.exe` Unblocked by Entry #481:**
   - Re-ran the exact cached `$HOME/.cache/al-test-apps-382/apps/w28/bin/d3d11_iso_tess.exe` binary through `al-run --exec --capture`.
   - Entry #481's split control-point HS5/DS5 interface lowering eliminated the `vkCreateGraphicsPipelines res=-13` failure completely: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=1`, `presented=3`, `blits=3`, `wall=318.03ms`, `non_black_px=307200`, `sha256=8fd5051c5d410d5fa8daeb99e574dccffa999a6cf6f08a690b81b3a75e032ceb`.
   - Visual inspection confirmed the smooth cyan-to-cream-to-magenta-to-blue UV-shaded tessellated quad patch centered on the dark navy clear target.

2. **Native Win64 D3D11 Multi-Threaded Deferred Context Streaming & Three `d3d11_com.rs` Fixes (`d3d11_mt_deferred_streaming.exe`):**
   - Compiled 4 SM5 HLSL shaders with Windows SDK `fxc.exe` (`10.0.22000.0`) and built a native Win64 C++ PE64 app (Zig 0.15.2) creating two deferred contexts via `ID3D11Device::CreateDeferredContext`, recording draws across 2 parallel worker threads with `Map(D3D11_MAP_WRITE_DISCARD)`, `Map(D3D11_MAP_WRITE_NO_OVERWRITE)`, `UpdateSubresource` on a default constant buffer, `FinishCommandList(FALSE/TRUE)`, a reusable badge command list, and immediate-context `ExecuteCommandList`.
   - The first live run immediately surfaced three real bugs in `crates/al-hle/src/d3d11_com.rs`:
     1. **Deferred `Map(WRITE_NO_OVERWRITE)` zeroed prior writes and ignored subresource keys:** `pending_maps` was keyed only by `rid` (ignoring `subresource` in `ctx_unmap_impl`), and `WRITE_NO_OVERWRITE` started from a zero-filled buffer instead of preserving bytes written earlier in the same command list, erasing Worker 0's outer cyan/blue ring. Fixed by keying `pending_maps` by `(rid, subresource)`, honoring `subresource` in `ctx_unmap_impl`, saving written bytes in `DeferredContextInner::shadow_bytes` across `Unmap` within the same command list, and clearing `shadow_bytes` in `FinishCommandList`.
     2. **Per-context PSO cache caused 10x duplicate pipeline compiles (`pso_compiled=20` instead of `2`):** `DeferredContextInner` kept private PSO caches cleared on every `FinishCommandList`. Switched graphics, compute, and `GenerateMips` lookups to share `D3d11Inner::gfx_pso_cache`, `cmp_pso_cache`, and `gen_mips_pso_cache`, backed by `gfx_pso_specs`, `gfx_pso_tess_specs`, `cmp_pso_specs`, `submitted_gfx_psos`, and `submitted_cmp_psos` so any deferred context hitting an uncommitted PSO still embeds its spec in its command list for order-independent execution. Dropped `pso_compiled` from `20` to `2` and wall time from `523.55ms` to `423.93ms`.
     3. **Cross-command-list write-after-read clobber on shared default constant buffers:** Worker 1's `cl_b` (`UpdateSubresource(accent_dyn, acc2)`) overwrote `cl_a`'s `accent_dyn` (`acc1`) before `cl_a`'s fragment shader sampled it, tinting the coral-orange radial bars muddy olive (`RGB=(176,158,100)`). Added a dirty-resource intersection flush in `ctx_execute_command_list_impl` (matching immediate-context `ctx_map_impl`) before appending a command list that writes a resource already referenced in the pending batch. Bars now render exact vivid coral-orange (`RGB=(246,128,72)`).
   - Added unit test `entry483_deferred_context_map_no_overwrite_subresource_and_shared_pso_cache` in `crates/al-hle/src/d3d11_com.rs`.

3. **12 Brand-New Unmodified Official Upstream Samples (Sokol + Raylib 5.5):**
   - Compiled and visually verified 4 new unmodified Sokol samples from `floooh/sokol-samples` (`arraytex-sapp`, `tex3d-sapp`, `instancing-sapp`, `blend-sapp`), each for both D3D11 (`hlsl5`) and GLCore33 (`glsl430`) via `sokol-shdc.exe` running inside `al-run --no-gpu` (8/8 executables pass with `rc=0`, `hle_errors=0`, `live_com_leaked=0`, and matching D3D11 vs GLCore33 visuals).
   - Compiled and visually verified 4 new unmodified Raylib 5.5 examples (`shaders_basic_pbr`, `shaders_texture_outline`, `models_skybox`, `models_draw_cube_texture`) against cached `libraylib.a` (4/4 pass with `rc=0`, `hle_errors=0`, `live_com_leaked=0`).

4. **10/10 Standard Regression Re-Verification:**
   - Re-ran all 10 standard Wayland and audio regression apps (`7zFM.exe`, `Notepad3.exe`, `CactusViewer.exe`, `sqlite3_win32_browser.exe`, `comctl32_inspector.exe`, `d3d12_imgui_workstation.exe`, `d3d12_mesh_shader_scene.exe`, `d3d12_dxr_pipeline_scene.exe`, `zig_mt_workstation.exe`, `audio_decoders_probe.exe`) with 10/10 passing and 9/9 bit-for-bit identical PNG SHA256 hashes vs Wave 31.

## Follow-Up Gaps Noted (Out of Scope for Entry 0483)

- **`crates/al-rhi/src/d3d12_vk_exec/barriers.rs` missing WAR (`READ -> WRITE`) hazard tracking on `CopyBufferRegion`:** `queue_buffer_hazard_into_batch` tracks only `pending_write_stage2` (cleared by the prior draw's uniform read), so back-to-back `Draw` -> `CopyBufferRegion` on the same buffer inside a single submitted batch lacks a shader-read to transfer-write barrier. `crates/al-hle/src/d3d11_com.rs` now flushes cleanly at `ExecuteCommandList` boundaries when dirty and referenced resource IDs overlap; full intra-batch WAR tracking belongs in `crates/al-rhi` (outside Entry 0483 scope).
- **Upstream Raylib 5.5 GLSL 100/330 sample selection:** `shaders_raymarching` (`#extension directive is not allowed in the middle of a shader`), `shaders_texture_tiling` (`tiling.fs` glsl100 vector/fragColor errors), and `shaders_custom_uniform` (linked shader version mismatch causing graceful fallback to default shader while rendering `barracks.obj` at `249 FPS`, `rc=0`, `hle_errors=0`) reflect the default `glsl100` shader path on Mesa OpenGL 4.5 Core Profile rather than HLE faults.

## Scope & Files Changed

- `crates/al-hle/src/d3d11_com.rs`
- `docs/devlog/entries/0483_m12_m13_wave32_d3d11_iso_tess_deferred_ctx_apps.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, `crates/al-runtime`, and `xtask` were left untouched. Zero external crates added.

## Wave 32 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `d3d11_iso_tess.exe` (w28 re-run) | Win64 C++ D3D11 (`fxc.exe` SM5, `640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=1`, `presented=3`, `blits=3`, `wall=318.03ms`, `non_black_px=307200`, `sha256=8fd5051c5d410d5f`. Unblocked by Entry #481; visually confirmed smooth UV-shaded tessellated quad patch. |
| `d3d11_mt_deferred_streaming.exe` | Win64 C++ D3D11 (2 worker threads, deferred ctx, `960x540`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=2` (pre-fix: `20`), `presented=6`, `blits=6`, `wall=423.93ms` (pre-fix: `523.55ms`), `non_black_px=518400`, `sha256=d3c47fcacc272ac4` (pre-fix: `555e6e6fa3ffa8af`). Visually confirmed both cyan/blue rings + gold star (`WRITE_NO_OVERWRITE`), coral-orange bars `(246,128,72)` (pre-fix: `(176,158,100)`), restored-state emerald center diamond, and reusable gold/mint badge. |
| `arraytex-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=1`, `presented=32`, `wall=847.98ms`, `non_black_px=99707`, `sha256=92fbb72d45d5eadc`. Visually confirmed striped `Texture2DArray` cube. |
| `arraytex-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=798.15ms`, `non_black_px=99961`, `sha256=d44ecfd424cf2202`. Matches D3D11. |
| `tex3d-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=1`, `presented=32`, `wall=814.68ms`, `non_black_px=480000`, `sha256=635402267650847b`. Visually confirmed volumetric rainbow `Texture3D` cube. |
| `tex3d-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=786.99ms`, `non_black_px=480000`, `sha256=6fc861fdafd004db`. Matches D3D11. |
| `instancing-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=32`, `wall=756.33ms`, `non_black_px=2092`, `sha256=7850f135e627947b`. Visually confirmed instanced 3D particle fountain. |
| `instancing-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=810.07ms`, `non_black_px=1612`, `sha256=c4ef511622d828a6`. Matches D3D11. |
| `blend-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=32`, `wall=6292.11ms`, `non_black_px=469838`, `sha256=66dcf64dbaccbb5c`. Visually confirmed full 16x16 blend mode matrix over grayscale gradient grid. |
| `blend-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=891.15ms`, `non_black_px=463665`, `sha256=e90c57274b8f609a`. Matches D3D11 (frame phase offset). |
| `shaders_basic_pbr.exe` | Unmodified Raylib 5.5 (GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=626.50ms`, `non_black_px=201448`, `sha256=f1516233723a0fcd`. Visually confirmed PBR metallic car with 4 colored point lights over normal-mapped brick (`102 FPS`). |
| `shaders_texture_outline.exe` | Unmodified Raylib 5.5 (GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=469.01ms`, `non_black_px=359223`, `sha256=43ea98263ef399dd`. Visually confirmed crisp 2px shader outline sprite and text (`218 FPS`). |
| `models_skybox.exe` | Unmodified Raylib 5.5 (GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=572.71ms`, `non_black_px=359998`, `sha256=6f2558aa0028ee35`. Visually confirmed cubemap skybox clouds + perspective floor grid (`121 FPS`). |
| `models_draw_cube_texture.exe` | Unmodified Raylib 5.5 (GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=457.42ms`, `non_black_px=358996`, `sha256=43f63625b8ed27ce`. Visually confirmed UV-mapped hazard cubes over grid (`224 FPS`). |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Wave 31). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Wave 31). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `wall=540.67ms`, `sha256=663ba0ddcb921fc5` (MATCH vs Wave 31). |
| `sqlite3_win32_browser.exe` | PASS | `SQLITE3_VFS_CHECK ... fails=0`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Wave 31). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=421.96ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Wave 31). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=14`, `wall=1203.21ms`, `sha256=9f0e7399d8a2e0ca` (MATCH vs Wave 31). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=6`, `wall=437.53ms`, `sha256=0321575f716cb27f` (MATCH vs Wave 31). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=4`, `wall=648.69ms`, `sha256=3556f49e175bcc01` (MATCH vs Wave 31). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=408.84ms`, `sha256=3899d69b8d5e1337` (MATCH vs Wave 31). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=337.55ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`995` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`201` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 32 test binary cache (`$HOME/.cache/al-test-apps-382/apps/w32`): `168M`
- WSL disk usage (`df -h /`): `87G` used, `870G` available (`10%` used)
