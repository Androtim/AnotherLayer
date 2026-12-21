# Entry 0523: M12+M13 Wave 45 (RGFW DX11 Follow-up, 12 Official raygui Examples, 10 miniaudio Examples, lz4 v1.12.0, cJSON, SQLite 3.55.0, stb_truetype/stb_image_resize2)

Date: 2026-12-21
Branch: `entry523-m12-m13-wave45-rgfw-dx11-raygui-miniaudio-cli-apps` (base `45e4784`)

## Summary

Wave 45 resolved Entry #520's `rgfw_dx11.exe` follow-up, compiled and ran 38 additional unmodified or standalone permissive C/C++ GUI, audio, compression, JSON, database, and font-rasterizer binaries under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland), implemented missing UCRT float-formatting exports `_gcvt` and `_gcvt_s` with headless-CI-safe unit tests, visually inspected every captured PNG via `read_file`, and re-verified 10/10 standard desktop and audio regressions:

- **Entry #520 follow-up: `rgfw_dx11.exe` (`ColleagueRiley/RGFW`, Zlib, rev `49a1085`)**:
  - Diagnosed the SIGSEGV at `rgfw_dx11.exe+0xcd5e` via `objdump`: `zig cc -O2` defines `NDEBUG`, and upstream `RGFW/examples/dx11/dx11.c:165` wraps `CreateDXGIFactory(...)` inside `RGFW_ASSERT(...)`, which expands to `assert(...)` and strips the call entirely in release builds. That left `info->pFactory == NULL` (and removed `dxgi.dll` from the import table) before calling `EnumAdapters`.
  - No `al-hle` DXGI or D3D11 bug was present. Recompiling unmodified `dx11.c` with `-UNDEBUG` restored `dxgi.dll!CreateDXGIFactory` in the import table and produced `exit_code=0`, `hle_errors=0`, `unresolved=0`, `presented=5` (`com_presents=5`), `wall=169.96ms`, `500x500`, `250,000/250,000` non-black px, `sha256=7cac3799ee2f3d3a`, rendering the expected lime-orange-yellow gradient triangle on a dark charcoal background (`live_com_leaked=2` matches the two `D3DCompile` blobs that upstream `dx11.c` never releases).
- **Official `raysan5/raygui` (Zlib, rev `592ca12`) compiled against cached Raylib 5.5 (`12/12` built, `12/12` rendered crisp UI)**:
  - Initially `11/12` passed and `animation_curve.exe` failed PE64 import resolution on `api-ms-win-crt-convert-l1-1-0.dll!_gcvt`.
  - After implementing `_gcvt` and `_gcvt_s` in `crates/al-hle/src/win64_os_ext/human_cpp_batch1.rs`, `animation_curve.exe` ran cleanly (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `800x540`, `432,000/432,000` non-black px, `sha256=f7d1995c56c411cb`), showing live `_gcvt`-formatted spline `Position` (`0.`, `28.`) and `Tangents` (`0.`, `1.5151`) fields.
  - Visually inspected all 12 captured PNGs (`controls_test_suite`, `animation_curve`, `custom_file_dialog`, `custom_input_box`, `custom_sliders`, `floating_window`, `image_exporter`, `image_importer_raw`, `portable_window`, `property_list`, `scroll_panel`, `style_selector`). Every widget, icon, font atlas, scrollbar, HSV color picker, alpha slider, and spline curve rendered crisply.
- **Official `mackron/miniaudio` (MIT-0 / Public Domain, rev `877ea4a`) C audio examples (`10/10` built, `10/10` passed)**:
  - Ran `simple_enumeration`, `simple_playback_sine`, `simple_playback` (`chord.wav`), `simple_mixing` (`chord.wav` + `chord.flac`), `simple_looping` (`chord.mp3`), `node_graph` (`chord.wav` + `chord.flac` + `chord.mp3`), `data_source_chaining` (`chord.wav` + `chord.flac`), `engine_hello_world` (`chord.wav`), `engine_effects` (`chord.flac`), and `resource_manager` (`chord.mp3`).
  - All 10 exited cleanly with `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, wall times `71.06ms` to `103.10ms`, and `simple_enumeration` / `simple_playback_sine` enumerated `AnotherLayer Audio Output` cleanly.
- **Official `lz4` v1.12.0 (BSD-2, rev `dbf3c31`) Win64 CLI**:
  - Compiled `lz4.exe` from upstream `lib/` and `programs/`. Verified `-V`, standard compress/decompress (`-f` / `-d`), HC compress/decompress (`-9 -f` / `-d`), and archive integrity (`-t`) on a deterministic 260,000-byte payload (`260,000 -> 1,101 B`, byte-exact `cmp -s` match on both paths, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`).
- **Official `DaveGamble/cJSON` (MIT, rev `6d9f244`) test suites (`11/11` passed)**:
  - Ran `cjson_test.exe` plus 10 Unity test binaries (`compare_tests`, `json_patch_tests`, `minify_tests`, `misc_tests`, `parse_array`, `parse_examples`, `parse_number`, `parse_object`, `parse_string`, `print_value`) totaling `92` Unity tests, `0` failures, `0` ignored, all `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`.
- **Official `SQLite3` 3.55.0 (Public Domain) Win64 CLI + `sqldiff.exe`**:
  - Verified `sqlite3.exe --version`, WAL mode (`pragma_journal_mode`), `JSON1` extraction, `FTS5` full-text match queries, recursive CTE (`FIB10`), SQL window functions (`sum(...) OVER`), batch table aggregation, and `sqldiff.exe --summary` diffing two live databases. All passed `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`.
- **Official `nothings/stb` (MIT / Public Domain, rev `2186693`) Win32 GDI rasterizer (`stb_ttf_gdi.exe`)**:
  - Built a standalone Win32 `SetDIBitsToDevice` rasterizer exercising `stb_truetype.h` on `DejaVuSerif.ttf` (380,660 B) and `deprecated/stb_image_resize2.h` (`stbir_resize_uint8_linear` and `stbir_resize_uint8_srgb`). Ran cleanly (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=608.47ms`, `sha256=d6844d4390848eac`) and visually verified sharp anti-aliased serif glyphs and resampled orange-ring checker test cards.

## Real Bug Found and Fixed

1. **Missing `ucrtbase.dll` / `msvcrt.dll` / `api-ms-win-crt-convert-l1-1-0.dll` exports `_gcvt` and `_gcvt_s` (`crates/al-hle/src/win64_os_ext/human_cpp_batch1.rs`)**
   - Symptom: Official `raygui` `animation_curve.exe` failed PE64 import resolution on `api-ms-win-crt-convert-l1-1-0.dll!_gcvt`.
   - Fix: Added `format_crt_gcvt`, `hle_gcvt_s`, and `hle_gcvt` right beside `hle_ecvt_s` in `human_cpp_batch1.rs`, covering fixed decimal vs scientific formatting (2- or 3-digit exponents), trailing decimal-point retention, negative zero, NaN/Inf tokens, `EINVAL` (22), and `ERANGE` (34) bounds checking. Registered both `_gcvt` and `_gcvt_s` in `lookup_export` and `classify_and_lookup_cover_expected_exports`.
   - Verification: Added headless-CI-safe unit test `entry523_gcvt_and_gcvt_s_format_values` and re-ran unmodified `raygui/animation_curve.exe` (`exit_code=0`, `hle_errors=0`, `sha256=f7d1995c56c411cb`).

## Scope & Files Changed

- `crates/al-hle/src/win64_os_ext/human_cpp_batch1.rs`
- `docs/devlog/entries/0523_m12_m13_wave45_rgfw_dx11_raygui_miniaudio_cli.md`

`crates/al-rhi/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 45 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Backend / Stack | Size | Wall | Non-Black Px | Capture SHA-256 (16) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `rgfw_dx11.exe` (`-UNDEBUG`) | RGFW D3D11 | `500x500` | `169.96ms` | `250,000/250,000` | `7cac3799ee2f3d3a` | PASS (`rc=0`, `hle_errors=0`, `presented=5`) |
| `raygui/animation_curve.exe` | raygui + Raylib 5.5 | `800x540` | `2226.08ms` | `432,000/432,000` | `f7d1995c56c411cb` | PASS (post-`_gcvt` fix) |
| `raygui/controls_test_suite.exe` | raygui + Raylib 5.5 | `960x580` | `956.58ms` | `556,800/556,800` | `9898356082247830` | PASS (`rc=0`, `hle_errors=0`) |
| `raygui/custom_file_dialog.exe` | raygui + Raylib 5.5 | `800x560` | `812.78ms` | `447,998/448,000` | `8e17b9d987e7ad5b` | PASS (`rc=0`, `hle_errors=0`) |
| `raygui/custom_input_box.exe` | raygui + Raylib 5.5 | `250x100` | `360.16ms` | `25,000/25,000` | `0cd96aebdf35c986` | PASS (`rc=0`, `hle_errors=0`) |
| `raygui/custom_sliders.exe` | raygui + Raylib 5.5 | `800x450` | `716.28ms` | `360,000/360,000` | `d3a3931162395232` | PASS (`rc=0`, `hle_errors=0`) |
| `raygui/floating_window.exe` | raygui + Raylib 5.5 | `960x560` | `986.74ms` | `537,600/537,600` | `a9625e4876f6ca84` | PASS (`rc=0`, `hle_errors=0`) |
| `raygui/image_exporter.exe` | raygui + Raylib 5.5 | `800x450` | `677.84ms` | `360,000/360,000` | `8f53d7a0004e348f` | PASS (`rc=0`, `hle_errors=0`) |
| `raygui/image_importer_raw.exe` | raygui + Raylib 5.5 | `800x600` | `809.61ms` | `480,000/480,000` | `1169e6dddaa2a074` | PASS (`rc=0`, `hle_errors=0`) |
| `raygui/portable_window.exe` | raygui + Raylib 5.5 | `800x600` | `808.85ms` | `480,000/480,000` | `42627aa2d3b44007` | PASS (`rc=0`, `hle_errors=0`) |
| `raygui/property_list.exe` | raygui + Raylib 5.5 | `800x450` | `703.37ms` | `360,000/360,000` | `6b5afd3a344ae0e4` | PASS (`rc=0`, `hle_errors=0`) |
| `raygui/scroll_panel.exe` | raygui + Raylib 5.5 | `800x450` | `680.47ms` | `360,000/360,000` | `25ae0498fefe7f7a` | PASS (`rc=0`, `hle_errors=0`) |
| `raygui/style_selector.exe` | raygui + Raylib 5.5 | `800x480` | `776.85ms` | `323,757/384,000` | `df036de73acacc94` | PASS (`rc=0`, `hle_errors=0`) |
| `ma/simple_enumeration.exe` | miniaudio WASAPI/WinMM | console | `90.16ms` | N/A | N/A | PASS (`rc=0`, enumerated output) |
| `ma/simple_playback_sine.exe` | miniaudio WASAPI/WinMM | console | `71.06ms` | N/A | N/A | PASS (`rc=0`, opened output) |
| `ma/simple_playback.exe` | miniaudio WAV | console | `83.98ms` | N/A | N/A | PASS (`rc=0`, `hle_errors=0`) |
| `ma/simple_mixing.exe` | miniaudio WAV+FLAC | console | `102.79ms` | N/A | N/A | PASS (`rc=0`, `hle_errors=0`) |
| `ma/simple_looping.exe` | miniaudio MP3 | console | `82.20ms` | N/A | N/A | PASS (`rc=0`, `hle_errors=0`) |
| `ma/node_graph.exe` | miniaudio WAV+FLAC+MP3 | console | `82.06ms` | N/A | N/A | PASS (`rc=0`, `hle_errors=0`) |
| `ma/data_source_chaining.exe` | miniaudio WAV+FLAC | console | `91.16ms` | N/A | N/A | PASS (`rc=0`, `hle_errors=0`) |
| `ma/engine_hello_world.exe` | miniaudio engine WAV | console | `103.10ms` | N/A | N/A | PASS (`rc=0`, `hle_errors=0`) |
| `ma/engine_effects.exe` | miniaudio engine FLAC | console | `89.54ms` | N/A | N/A | PASS (`rc=0`, `hle_errors=0`) |
| `ma/resource_manager.exe` | miniaudio resmgr MP3 | console | `89.63ms` | N/A | N/A | PASS (`rc=0`, `hle_errors=0`) |
| `lz4.exe` (v1.12.0) | BSD-2 CLI (`-V`, `-f`, `-9`, `-d`, `-t`) | console | `67.05-109.41ms` | N/A | N/A | PASS (exact 260 KB roundtrip) |
| `cJSON` (11 binaries) | MIT Unity + test suite | console | `57.38-158.41ms` | N/A | N/A | PASS (`92/92` Unity tests, `0` fails) |
| `sqlite3.exe` (3.55.0) + `sqldiff.exe` | Public Domain SQL/WAL/FTS5/JSON1 | console | `362.22-1890.19ms` | N/A | N/A | PASS (`rc=0`, `hle_errors=0`) |
| `stb_ttf_gdi.exe` | stb_truetype + stb_image_resize2 GDI | `800x480` | `608.47ms` | GDI capture | `d6844d4390848eac` | PASS (`rc=0`, `hle_errors=0`) |

## Regression Re-Verification (Post-Fix, 10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-44). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-44). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=607.09ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-44). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-44). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=458.30ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-44). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=608.19ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-44). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=331.87ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-44). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=580.25ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-44). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=652.02ms`, `sha256=836d543af548aac6` (visually inspected: clean 4-sphere scene at `frames=11 tiles=44 wait_all_ok=11 srw_reads=44`). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=349.79ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1024` passed, `0` failed, `1` ignored)
- Wave 45 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w45`): `435M`
- Disk usage: WSL `/` `89G` used (`868G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.8G` free)
