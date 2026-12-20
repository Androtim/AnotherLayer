# Entry 0432: M12+M13 Wave 16 (miniaudio/XAudio2/WinMM Audio, Media Foundation PE64 Video Decode, and Native D3D12 Tessellation/GS 3D Apps)

Date: 2026-12-20
Branch: `entry432-m12-m13-wave16-miniaudio-xaudio2-mf-d3d12-tess-gs` (base `655e52d`)

## Summary

Wave 16 expands M12 and M13 verification across audio backends, Media Foundation video decoding, and multi-stage D3D12 graphics pipelines on CPU-only WSL Lavapipe Vulkan 1.4 (Wayland/WSLg). Real Win64 PE64 apps built with official `miniaudio.h` (v0.11.26, MIT-0/Unlicense) now run across WASAPI, DirectSound, and WinMM; a direct `xaudio2_9.dll` Win64 app advances live audio quanta and callbacks cleanly with zero leaks; a live Media Foundation (`mfplat.dll` + `mfreadwrite.dll`) Win64 SourceReader app decodes all 12 frames of a 640x360 Y4M clip into both `RGB32` and `NV12` and displays the decoded frame in a Win32 window; and native Win64 D3D12 tessellation (`vs_5_0 + hs_5_0 + ds_5_0 + ps_5_0`) and geometry-shader (`vs_5_0 + gs_5_0 + ps_5_0`) 3D apps render live on Wayland.

Only files under `crates/al-hle/**`, `crates/al-runtime/**`, and this devlog were edited. Zero external crates were added, and `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `Cargo.lock` were untouched.

## Changes Landed

1. **WinMM ANSI Device Caps & `CALLBACK_EVENT` Signaling (`crates/al-hle/src/audio_wasapi.rs`, `crates/al-hle/src/win64_os_ext/gui_apps_ext.rs`, `crates/al-hle/src/win64_os_ext/mod.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - Added `WaveOutCapsA` (52-byte `WAVEOUTCAPSA` layout with compile-time size assert) and `wave_out_get_dev_caps_a` in `audio_wasapi::winmm_waveout`. Previously `miniaudio`'s WinMM backend resolved `waveOutGetDevCapsA` to `NULL` via `GetProcAddress` and faulted at `RIP=0x0`.
   - Added `hle_wave_out_get_dev_caps_a` and `hle_wave_in_get_dev_caps_a` in `gui_apps_ext.rs` and wired `("winmm.dll", "waveOutGetDevCapsA")` and `("winmm.dll", "waveInGetDevCapsA")` in `symbol_table.rs`.
   - Stored the attached `ThreadingRuntime` on `Win64OsExtContext` and added `signal_guest_event(handle)` so `winmm_waveout` signals Win32 event handles for `CALLBACK_EVENT` (`WOM_OPEN`, `WOM_DONE`, `WOM_CLOSE`), matching `miniaudio`'s `MA_CALLBACK_EVENT` pump.
   - Added cross-platform unit test `waveout_caps_a_layout_and_query`.

2. **XAudio2 Headless Wall-Clock `LivePump` Pacing (`crates/al-hle/src/xaudio2_com/live.rs`)**
   - Previously `live::start` returned early whenever `open_default_audio_sink()` fell back to `capture_ring` (such as WSL without `/dev/snd/pcm*`), leaving `SamplesPlayed` frozen at `0` and never invoking voice callbacks.
   - Kept `LivePump` active when a runtime `LivePumpHost` is registered, pacing the headless capture ring at 10 ms wall-clock quanta (`Duration::from_millis(10)`) without double-sleeping when a live OS audio sink paces itself.

3. **Media Foundation VFS-Safe Relative URL Resolution & Y4M `NV12`/`RGB32`/`ARGB32` Conversion (`crates/al-hle/src/mfplat_com.rs`)**
   - Updated `create_source_reader_from_url_with_platform` so safe relative paths (no drive prefix, no leading slash, no `..` traversal) fall back to `D:\<path>` and `T:\<path>` inside the mounted `VfsRouter`, keeping strict VFS sandboxing intact.
   - Extended `ParsedMediaSource::Y4m` `SetCurrentMediaType`, `GetCurrentMediaType`, `ReadSample`, and DXGI pitch calculation to accept and convert `I420` frames into `NV12`, `RGB32`, and `ARGB32` by reusing the existing `H264OutputFormat` and `DecodedVideoFrame` converters (`to_nv12`, `to_bgra32`).

4. **D3D12 Hull/Domain Tessellation Stage Wiring (`crates/al-hle/src/d3d12_com.rs`)**
   - Added `hs_spirv` and `ds_spirv` fields to `PipelineStateEntry` and `shift_hs_spirv_words` / `shift_ds_spirv_words` helpers using `al_rhi::d3d12_vk_exec::HS_SPIRV_BINDING_OFFSET` (`400`) and `DS_SPIRV_BINDING_OFFSET` (`500`).
   - Updated `build_bound_slots_for_pso` root-parameter visibility matching for hull (`vis == 2`) and domain (`vis == 3`) stages.
   - Updated `d3d12_dev_create_graphics_pso_impl` to compile `desc.hs` and `desc.ds`, deduplicate bindings across all five graphics stages (`VS`, `PS`, `GS`, `HS`, `DS`), and register the stage pair with `D3d12VkExecutor::set_graphics_pso_tessellation(id, hs_spv, ds_spv, 0)` so patch control-point count is inferred from live `IASetPrimitiveTopology`.

## Wave 16 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Details | Result & Notes |
| --- | --- | --- |
| `miniaudio_probe.exe wasapi` | Official `miniaudio.h` v0.11.26, WASAPI | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `devices=1`, `callbacks=36`, `frames=17280`, `peak=0.2500`, `wall=18.09ms`. |
| `miniaudio_probe.exe dsound` | Official `miniaudio.h` v0.11.26, DirectSound | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `devices=2`, `callbacks=4`, `frames=5760`, `peak=0.2500`, `wall=106.05ms`. |
| `miniaudio_probe.exe winmm` | Official `miniaudio.h` v0.11.26, WinMM | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `devices=1`, `callbacks=320`, `frames=614400`, `peak=0.2500`, `winmm.dll=332`, `wall=17.38ms`. |
| `xaudio2_probe.exe` | Direct `xaudio2_9.dll` COM vtables | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `ch_mask=0x3`, `master_vol=0.80`, `queued_before=1`, `samples_done=3840`, `pass=8`, `bstart=1`, `refs_left=0`, `wall=612.54ms`. |
| `mf_video_viewer.exe test_video.y4m` | Win64 `mfplat.dll` + `mfreadwrite.dll` SourceReader | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `rgb32`: `640x360`, `12` frames, `921600 B`, `non_black=230400/230400`; `nv12`: `640x360`, `12` frames, `345600 B` exact, `avg_luma=109.33`. Visually verified `mf_decoded_frame.png` (sharp SMPTE bars, 5/12 frame pips, gradient bar, orange diamond, checkerboard). |
| `d3d12_tessellation.exe` | Win64 D3D12 `vs_5_0 + hs_5_0 + ds_5_0 + ps_5_0` | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=4`, `pso_compiled=1`, `800x600`, `presented=10`, `non_black_px=480000`, `wall=234.93ms`, `sha256=039367ecfa56a769`. Visually verified smooth specular-lit wave-displaced surface with 16 quad patches at tess factor 8.0 and curved grid lines. |
| `d3d12_geom_wireframe.exe` | Win64 D3D12 `vs_5_0 + gs_5_0 + ps_5_0` | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=3`, `pso_compiled=1`, `800x600`, `presented=10`, `non_black_px=480000`, `wall=229.82ms`, `sha256=3b86579e9410b8bb`. Visually verified 20-face exploded icosahedron with flat-normal lighting and crisp cream barycentric wireframe edges. |

## Regression Re-Verification (12 Existing Live Wayland Apps)

| App | Status | Size & SHA-256 |
| --- | --- | --- |
| `sdl3_audio_01_simple_playback.exe` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=30`, `wall=159.93ms`) | `12K`, `92219453ddf102b9` |
| `libui_drawtext.exe` | PASS (visually verified via `read_file`: crisp labels, rich text styles, underlines, wavy squiggle) | `968K`, `902bce8fc9b2d50e` |
| `libui_controlgallery.exe` | PASS (byte-identical to Wave 15) | `968K`, `0de07ac80d2d3728` |
| `Notepad3.exe` (`np3_sample.txt`) | PASS (byte-identical to Wave 14-15) | `3.3M`, `148123d9cbaded43` |
| `nuklear_gdi.exe` | PASS (byte-identical to Wave 12-15) | `1.4M`, `132e864593a426a1` |
| `Notepad4.exe` | PASS (byte-identical to Wave 5-15) | `3.4M`, `b94c2cbe1416bb64` |
| `SciTE.exe` | PASS (byte-identical to Wave 14-15) | `1.4M`, `2e126e34e0fabc1f` |
| `7zFM.exe` | PASS (byte-identical to Wave 5-15) | `2.9M`, `af8b7128194eb0fc` |
| `CactusViewer.exe` (`--max-frames 3`) | PASS (`rc=0`, byte-identical to Wave 6-15) | `44K`, `2ea67b924fdcb4f4` |
| `d3d12_compute_indirect.exe` (`--max-frames 12`) | PASS (`rc=0`, byte-identical to Wave 15) | `204K`, `b2ff96a2a7e8cf6d` |
| `d3d12_shadowmap.exe` (`--max-frames 6`) | PASS (`rc=0`, byte-identical to Wave 14-15) | `36K`, `10001f8b96cc30c9` |
| `cgltf-sapp_d3d11.exe` (`--max-frames 6`) | PASS (`rc=0`, byte-identical to Wave 11-15) | `20K`, `d8bb094226fd15c0` |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle`: PASS (`835` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- WSL disk usage (`df -h /`): `82G` used before, `90G` used after (`866G` available, `10%` used; `w16` cache trimmed to `25M`)
