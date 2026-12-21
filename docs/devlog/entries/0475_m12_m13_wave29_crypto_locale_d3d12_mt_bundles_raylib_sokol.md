# Entry 0475: M12+M13 Wave 29 (Win32 BCrypt/Unicode/Locale/Time E2E, Native D3D12 Bundles + 4-Thread Recording, and Official Raylib 5.5 / Sokol Samples)

Date: 2026-12-21
Branch: `entry475-m12-m13-wave29-win32-unicode-locale-crypto-d3d12-bundle-apps` (base `bba155e`)

## Summary

Wave 29 completes four milestones strictly on CPU-only WSL Lavapipe Vulkan 1.4 (Wayland/WSLg) with zero external crates:

1. **Win32 Unicode & Locale Sortkey Fixes (`crates/al-runtime/src/linux64_exec.rs`, `crates/al-hle/src/win64_os_ext/sdl3_raylib_wgpu.rs`):** While bringing up `win32_crypto_locale_e2e.exe`, 4 of 72 checks failed on the first run:
   - `MultiByteToWideChar` ignored `MB_ERR_INVALID_CHARS` (`0x00000008`) and codepage `28591` (ISO-8859-1 / Latin-1), replacing invalid UTF-8 and Latin-1 bytes instead of failing with `ERROR_NO_UNICODE_TRANSLATION` (`1113`) or widening bytes `1:1`.
   - `WideCharToMultiByte` ignored `WC_ERR_INVALID_CHARS` (`0x00000080`) and codepage `28591`, encoding Latin-1 text as multi-byte UTF-8 instead of single-byte values with `default_char` / `used_default` tracking.
   - `lc_map_string_w_impl` (`LCMapStringW` / `LCMapStringEx`) ignored `NORM_IGNORECASE` and `LINGUISTIC_IGNORECASE` when building `LCMAP_SORTKEY` byte keys, causing `'apple'` and `'APPLE'` sort keys to mismatch.
   - Fixed all three paths cleanly and added unit tests (`entry475_multibyte_utf8_strict_and_latin1_roundtrip` in `crates/al-runtime/src/linux64_exec/tests.rs` and `LCMAP_SORTKEY | NORM_IGNORECASE` assertions in `crates/al-hle/src/win64_os_ext/sdl3_raylib_wgpu.rs`).
2. **Live Win64 PE64 Win32 BCrypt, Unicode, Locale & Time E2E (`win32_crypto_locale_e2e.exe`):** Compiled a native Win64 C binary (Zig 0.15.2) verifying `BCryptGenRandom` (non-zero, distinct 32B draws, 0B success, NULL-buffer rejection), SHA-256 and SHA-512 NIST vectors (empty, `"abc"`, multi-chunk + `BCryptDuplicateHash`), HMAC-SHA256 RFC 4231 vectors (TC1, TC2 `"Jefe"`, TC6 131B key), UTF-8 multi-script + surrogate pairs (`U+1F600`, `U+1D11E`) + `MB_ERR_INVALID_CHARS` + Latin-1 (`28591`) round-trips, `CompareStringEx` / `LCMapStringEx` (case mapping incl. `'café' -> 'CAFÉ'`, case-insensitive sort keys and ordering), `GetSystemTimeAsFileTime` / `FileTimeToSystemTime` / `SystemTimeToFileTime` epochs + round-trip, and `QueryPerformanceCounter` / `QueryPerformanceFrequency`. After the fixes, all 72 checks passed (`WIN32_CRYPTO_LOCALE_E2E_SUMMARY passes=72 fails=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=36.04ms`).
3. **Live Win64 PE64 Native D3D12 Bundles + 4-Thread Command Recording (`d3d12_mt_bundles_scene.exe`):** Compiled SM 5.0 DXBC shaders with Windows SDK `fxc.exe` (`vs_5_0`, `ps_5_0`) and a native Win64 C++ app (Zig 0.15.2) spawning 4 Win32 worker threads (`CreateThread` + `WaitForMultipleObjects`) that concurrently record 4 separate `D3D12_COMMAND_LIST_TYPE_DIRECT` command lists with distinct `ID3D12CommandAllocator` instances. Two reusable `D3D12_COMMAND_LIST_TYPE_BUNDLE` command lists (`pedestal` and `crystal`, verified `GetType() == 1`) are recorded once and executed concurrently across all 4 threads with inherited root CBVs (128 bundle replays + 96 direct draws over 8 frames), submitted together in a single `ExecuteCommandLists(6, ...)` batch per frame. Visually confirmed all 4 colored clusters (coral, teal, cobalt, amber), pedestals, glowing octahedron crystals, satellite clusters, and quadrant cross lines live on Wayland (`960x540`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=2`, `wall=114.33ms` warm).
4. **7 Brand-New Unmodified Official Raylib 5.5 & Sokol Samples (11 executables):** Built and visually verified 3 new unmodified Raylib 5.5 examples (`models_heightmap`, `textures_image_generation`, `models_rlgl_solar_system` linked against cached Zig `libraylib.a` with real copied `heightmap.png`) plus 4 new unmodified Sokol samples from `floooh/sokol-samples` (`quad-sapp`, `uniformtypes-sapp`, `vertexindexbuffer-sapp`, `srgb-sapp`, each on both D3D11 and GLCore33, shaders built with `sokol-shdc.exe` inside `al-run --no-gpu`).

## Follow-Up Gap Found (Visual Catch)

- **`srgb-sapp_d3d11.exe` linear vs sRGB swapchain format:** Visually comparing `srgb-sapp_d3d11.png` against `srgb-sapp_gl.png` shows the GLCore33 capture properly encodes the linear RGB triangle into bright sRGB gamma, while the D3D11 capture writes to a linear `VK_FORMAT_44` (`B8G8R8A8_UNORM`) swapchain instead of honoring `srgb = true` (`UNORM_SRGB`). No `UNORM_SRGB` swapchain path exists yet in `al-hle` D3D11/D3D12 (`crates/al-rhi` is outside Entry 0475 scope).

## Scope & Files Changed

- `crates/al-hle/src/win64_os_ext/sdl3_raylib_wgpu.rs`
- `crates/al-runtime/src/linux64_exec.rs`
- `crates/al-runtime/src/linux64_exec/tests.rs`
- `docs/devlog/entries/0475_m12_m13_wave29_crypto_locale_d3d12_mt_bundles_raylib_sokol.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, and `crates/al-loader` were left untouched. Zero external crates added.

## Wave 29 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `win32_crypto_locale_e2e.exe` | Win64 C (Zig 0.15.2), `--no-gpu` | `rc=0`, `passes=72 fails=0` (pre-fix: `passes=68 fails=4`), `hle_calls=129`, `hle_errors=0`, `live_com_leaked=0`, `wall=36.04ms`. |
| `d3d12_mt_bundles_scene.exe` | Win64 C++ D3D12 (`fxc.exe` SM 5.0, 4 threads + 2 bundles, `960x540`) | `rc=0`, `BUNDLE_TYPES ped=1 cry=1`, `frames=8 worker_threads=4 bundle_replays=128 direct_draws=96`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=2`, `wall=114.33ms` warm, `non_black_px=518400`, `sha256=5df8210e389b9452`. Visually verified all 4 quadrant clusters, pedestals, crystals, and satellites (floor checker saturated bright white due to test shader exposure). |
| `models_heightmap.exe` | Unmodified Raylib 5.5 (`libraylib.a`, GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=405.82ms`, `non_black_px=358638`, `sha256=44490e19f0bf3fb2`. Visually confirmed crimson 3D heightmap terrain, grayscale preview thumbnail, grid, and crisp `174 FPS`. |
| `textures_image_generation.exe` | Unmodified Raylib 5.5 (`libraylib.a`, GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=501.46ms`, `non_black_px=360000`, `sha256=e8cb5cb25171dbfe`. Visually confirmed smooth red-to-blue vertical gradient and crisp UI labels. |
| `models_rlgl_solar_system.exe` | Unmodified Raylib 5.5 (`libraylib.a`, GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=405.18ms`, `non_black_px=360000`, `sha256=d9efef033aec869a`. Visually confirmed sun, Earth, moon, orbit ring, grid, and crisp `149 FPS`. |
| `quad-sapp_d3d11.exe` | Unmodified Sokol `quad-sapp.c` (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=27`, `wall=514.46ms`, `non_black_px=120000`, `sha256=469099150a884b63`. Visually confirmed crisp RGBY indexed quad. |
| `quad-sapp_gl.exe` | Unmodified Sokol `quad-sapp.c` (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=521.45ms`, `non_black_px=120000`, `sha256=b6eef16199c45be4`. Matches D3D11 capture. |
| `uniformtypes-sapp_d3d11.exe` | Unmodified Sokol `uniformtypes-sapp.c` (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=27`, `wall=567.40ms`, `non_black_px=11716`, `sha256=766ea599d154d7b3`. Visually confirmed all 10 color names match their adjacent quads. |
| `uniformtypes-sapp_gl.exe` | Unmodified Sokol `uniformtypes-sapp.c` (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=537.25ms`, `non_black_px=11716`, `sha256=6fa575897f347c90`. Matches D3D11 capture. |
| `vertexindexbuffer-sapp_d3d11.exe` | Unmodified Sokol `vertexindexbuffer-sapp.c` (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=27`, `wall=524.32ms`, `non_black_px=480000`, `sha256=73d70620ed08b5f1`. Visually confirmed crisp magenta/green/blue cube over plum background. |
| `vertexindexbuffer-sapp_gl.exe` | Unmodified Sokol `vertexindexbuffer-sapp.c` (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=528.46ms`, `non_black_px=480000`, `sha256=987c14446206f37a`. Matches D3D11 capture. |
| `srgb-sapp_d3d11.exe` | Unmodified Sokol `srgb-sapp.c` (`hlsl5`), D3D11 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=27`, `wall=526.06ms`, `non_black_px=38400`, `sha256=8b59549649120bca`. Geometry exact; linear-darker center due to noted `UNORM_SRGB` gap. |
| `srgb-sapp_gl.exe` | Unmodified Sokol `srgb-sapp.c` (`glsl430`), GLCore33 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=538.45ms`, `non_black_px=38400`, `sha256=2182ad0047bdae86`. Visually confirmed bright sRGB-encoded RGB triangle center. |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (identical to Waves 26-28). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (identical to Waves 26-28). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `wall=307.03ms`, `sha256=663ba0ddcb921fc5` (identical to Waves 26-28). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_VFS_CHECK ... fails=0`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (identical to Waves 26-28). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=230.32ms`, `sha256=afacc6e5f831f0f8` (identical to Waves 26-28). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=168.02ms`, `non_black_px=970830`, `sha256=ab3a47ff831687cb` (identical to Wave 28). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `mesh_shader_tier=10`, `MESH_PSO hr=0x00000000 stream_bytes=592`, `hle_errors=0`, `live_com_leaked=0`, `wall=132.34ms`, `non_black_px=518400`, `sha256=5eeb2f7316bc3070` (identical to Wave 28). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `raytracing_tier=11`, `CREATE_STATE_OBJECT hr=0x00000000`, `SHADER_IDS rg=1 ms=1 sm=1 hg=1`, `hle_errors=0`, `live_com_leaked=0`, `wall=409.17ms`, `non_black_px=518400`, `sha256=3556f49e175bcc01` (identical to Waves 26-28). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=179.63ms`, `non_black_px=537600`, `sha256=3899d69b8d5e1337` (identical to Waves 26-28). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=253.68ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`991` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`201` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 29 test binary cache (`$HOME/.cache/al-test-apps-382/apps/w29`): `63M`
- WSL disk usage (`df -h /`): `84G` used, `872G` available (`9%` used)
