# Entry 0527: M12+M13 Wave 46 (ImPlot DX11/DX12, Box2D v3 Win32 GDI, NanoVG GL3, meshoptimizer + cgltf, zstd v1.6.0, zlib 1.4.0.1)

Date: 2026-12-21
Branch: `entry527-m12-m13-wave46-human-cpp-gui-and-audio-apps` (base `6cb4fd1`)

## Summary

Wave 46 compiled and ran nine real-world, permissive open-source C/C++ desktop GUI, 2D/3D vector graphics, physics, mesh processing, glTF parsing, and compression Win64 binaries under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland), fixed a real `GetFileInformationByHandle` file-identity bug uncovered by unmodified `facebook/zstd` v1.6.0 with a headless-CI-safe unit test, visually inspected every captured GUI and graphics PNG via `read_file`, and re-verified 10/10 standard desktop and audio regressions post-fix:

- **Official `epezent/implot` (MIT, rev `3823ae6`) + Dear ImGui 1.91.9 (MIT) over BOTH D3D11 and D3D12**:
  - Built `implot_dx11.exe` and `implot_dx12.exe` with a side-by-side scientific plotting workbench (damped sinusoid with shaded confidence envelope, grouped bar chart, Viridis 2D wavefield heatmap, and 3-cluster scatter plot) plus `ImPlot::ShowDemoWindow` (`1.2 WIP`, `10200`).
  - Both ran cleanly (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, `presented=10`, `1280x720`, `921,600/921,600` non-black px) and produced bit-for-bit identical captures (`sha256=5e34206fae6c085e`).
- **Official `erincatto/box2d` v3 (MIT, rev `1b7aa84`) + Win32 GDI debug draw**:
  - Compiled Box2D v3 pure C (`src/*.c`) with a 29-body deterministic scene (inclined ramp with bouncing sphere, swinging revolute pendulum, 6 dominoes, and 21-box pyramid) drawn via `b2World_Draw` callbacks onto a Win32 GDI back buffer (`CreateCompatibleDC` / `CreateCompatibleBitmap` / `BitBlt`).
  - Ran twice with exact deterministic physics parity (`BOX2D_STEP step=95 bodies=29 checksum=303.936649`, `BOX2D_DONE step=100 bodies=29 pos_sum=238.400171`) and bit-for-bit identical captures (`sha256=ce9b0ebd96b50797`, `960x600`, `576,000/576,000` non-black px, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`).
  - Visually confirmed the pendulum knocking over the dominoes into the collapsing pyramid with crisp gridlines and telemetry header.
- **Official `memononen/nanovg` (Zlib, rev `ce3bf74`) + cached GLFW 3.4 + `glad/gl.h` GL3**:
  - Compiled unmodified `nanovg.c`, `demo.c`, and `perf.c` against GLFW 3.4 (`w42/src/glfw_bin/glfw-3.4.bin.WIN64`) and `glad/gl.h`, placing `nanovg_gl.exe` in `bin/nanovg/` with `SetCurrentDirectoryA("run")` so upstream `../example/...` asset paths stay strictly inside the sandbox root.
  - Created an OpenGL 4.5 Core Profile context (`4.5 (Core Profile) Mesa 26.0.8-1ubuntu0.3`), exited cleanly (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `NANOVG_DONE frames=9`).
  - Visually verified `nanovg_gl.png` (`t=1.25s`, `sha256=07199e7d93f3ef7c`) and `nanovg_gl_t8.png` (`t=8.5s`, `sha256=ad751a6f5aca1b8b`, `599,033/600,000` non-black px): anti-aliased Bezier curve, HSV color wheel and triangle, widgets, Roboto font glyphs, Entypo icons, and decoded JPEG photo thumbnails (shrew, bunny, cat, lemur, tortoise) matching the upstream reference screenshot.
- **Official `zeux/meshoptimizer` (MIT, rev `67a14bf`) + `jkuhlmann/cgltf` (MIT, rev `85cd623`)**:
  - `meshopt_tests.exe` ran unmodified upstream `demo/tests.cpp` (`runTests()`): `MESHOPT_OFFICIAL_TESTS_PASSED` (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=76.55ms`).
  - `meshopt_cgltf_bench.exe` parsed an embedded glTF 2.0 JSON asset and upstream `pirate.glb` (`KHR_mesh_quantization` + `EXT_meshopt_compression`), decoded all 3 compressed buffer views (`EXT_MESHOPT_DECODED views=3`), and verified vertex remap, vertex cache optimization (`acmr=0.788->0.703`), overdraw optimization (`overdraw=1.432->1.304`), vertex fetch (`overfetch=1.000`), meshlet building (`meshlets=59`, `m0_radius=1252.097`), simplification (`simplified=3756`), vertex codec roundtrip (`enc_v=45509/1`), and rotation-invariant index codec roundtrip (`enc_i=6023/1`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=116.25ms`).
- **Official `facebook/zstd` v1.6.0 (BSD-3, rev `6b69fd7`) Win64 CLI (`-DZSTD_MULTITHREAD`)**:
  - Unmodified `zstd.exe` initially passed `--version` (`Zstandard CLI (64-bit) v1.6.0`) and then failed `-1`, `-9`, and `-6 -T4` with `zstd: sample.bin changed while opening -- ignored`.
  - After fixing `hle_get_file_information_by_handle` in `crates/al-runtime/src/linux64_exec.rs`, all commands (`-1`, `-9`, `-6 -T4`, `-t`, and `-d` on all three archives) exited `0` with `hle_errors=0`, `live_com_leaked=0`, and exact 505,809-byte roundtrips (`35,536 B` at `-1`, `29,695 B` at `-9`, `33,813 B` at `-6 -T4`).
- **Official `madler/zlib` (Zlib, rev `3a4e515`) Win64 binaries**:
  - `example.exe` printed `zlib version 1.4.0.1-motley = 0x1401 large_inflate(): OK` (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=245.02ms`).
  - `minigzip.exe` compressed and decompressed `sample_copy.bin` with an exact 505,809-byte `cmp -s` match (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`).

## Real Bug Found and Fixed

1. **`GetFileInformationByHandle` reported the ephemeral handle ID instead of the file index (`crates/al-runtime/src/linux64_exec.rs`)**
   - Symptom: Official `facebook/zstd` v1.6.0 aborted with `sample.bin changed while opening -- ignored` on every compress/decompress command.
   - Root cause: `zstd` compares `(dwVolumeSerialNumber, nFileIndexHigh, nFileIndexLow)` obtained from `CreateFileA` + `GetFileInformationByHandle` against the same call on `_get_osfhandle(fd)`. `hle_get_file_information_by_handle` wrote the per-open handle value `h as u32` into `nFileIndexLow` and left `nFileIndexHigh` zero, so two open handles to the same file never matched. The sibling `hle_get_file_information_by_handle_ex` (`FileIdInfo`) already used `host_file_id_u64(&meta, h)`.
   - Fix: Updated `hle_get_file_information_by_handle` to compute `let fid = host_file_id_u64(&meta, h);` and write `((fid >> 32) as u32)` to `nFileIndexHigh` (`buf[44..48]`) and `(fid as u32)` to `nFileIndexLow` (`buf[48..52]`).
   - Verification: Added headless-CI-safe unit test `entry527_get_file_information_by_handle_returns_stable_file_index` in `crates/al-runtime/src/linux64_exec/tests.rs` (verifies two separate handles to the same file share `(vol, idx_hi, idx_lo)` while a distinct file reports a different identity) and re-ran unmodified `zstd.exe` (`-1`, `-9`, `-6 -T4`, `-t`, `-d` x3) with 100% exact 505,809-byte roundtrips.

## Scope & Files Changed

- `crates/al-runtime/src/linux64_exec.rs`
- `crates/al-runtime/src/linux64_exec/tests.rs`
- `docs/devlog/entries/0527_m12_m13_wave46_implot_box2d_nanovg_zstd_meshopt.md`

`crates/al-rhi/`, `crates/al-shader/`, `crates/al-hle/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 46 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Backend / Stack | Size | Wall | Non-Black Px | Capture SHA-256 (16) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `implot_dx11.exe` | ImPlot 1.2 + ImGui 1.91.9 D3D11 | `1280x720` | `1078.08ms` | `921,600/921,600` | `5e34206fae6c085e` | PASS (`rc=0`, `hle_errors=0`, `presented=10`) |
| `implot_dx12.exe` | ImPlot 1.2 + ImGui 1.91.9 D3D12 | `1280x720` | `712.55ms` | `921,600/921,600` | `5e34206fae6c085e` | PASS (`rc=0`, bit-exact match vs D3D11) |
| `box2d_demo_gdi.exe` (run 1) | Box2D v3 (MIT) Win32 GDI | `960x600` | `3378.83ms` | `576,000/576,000` | `ce9b0ebd96b50797` | PASS (`checksum=303.936649`) |
| `box2d_demo_gdi.exe` (run 2) | Box2D v3 (MIT) Win32 GDI | `960x600` | `2331.93ms` | `576,000/576,000` | `ce9b0ebd96b50797` | PASS (exact physics & PNG match) |
| `nanovg_gl.exe` (`t=1.25s`) | NanoVG (Zlib) + GLFW 3.4 + GL3 | `1000x600` | `2694.43ms` | `599,034/600,000` | `07199e7d93f3ef7c` | PASS (`rc=0`, GL 4.5 Core) |
| `nanovg_gl.exe` (`t=8.5s`) | NanoVG (Zlib) + GLFW 3.4 + GL3 | `1000x600` | `1204.36ms` | `599,033/600,000` | `ad751a6f5aca1b8b` | PASS (JPEG thumbnails decoded) |
| `meshopt_tests.exe` | meshoptimizer `demo/tests.cpp` | console | `76.55ms` | N/A | N/A | PASS (`MESHOPT_OFFICIAL_TESTS_PASSED`) |
| `meshopt_cgltf_bench.exe` | meshoptimizer + cgltf (`pirate.glb`) | console | `116.25ms` | N/A | N/A | PASS (`views=3`, `meshlets=59`, `enc_v/i` ok) |
| `zstd.exe` (v1.6.0) | BSD-3 CLI (`--version`, `-1`, `-9`, `-6 -T4`, `-t`, `-d`) | console | `98.49-1390.90ms` | N/A | N/A | PASS (post-fix exact 505,809 B roundtrips) |
| `zlib/example.exe` | Zlib 1.4.0.1-motley test suite | console | `245.02ms` | N/A | N/A | PASS (`large_inflate(): OK`) |
| `zlib/minigzip.exe` | Zlib 1.4.0.1-motley CLI | console | `115.02-133.50ms` | N/A | N/A | PASS (exact 505,809 B roundtrip) |

## Regression Re-Verification (Post-Fix, 10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-45). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-45). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=594.01ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-45). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-45). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=450.03ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-45). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=626.14ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-45). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=322.62ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-45). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=596.42ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-45). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=669.49ms`, `sha256=35d7bb720c4dda3a` (visually inspected: clean 4-sphere scene at `frames=11 tiles=44 wait_all_ok=11 srw_reads=44`). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=324.45ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-runtime --lib -j 2 entry527_get_file_information_by_handle_returns_stable_file_index`: PASS (`1 passed`)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1024` passed, `0` failed, `1` ignored)
- Wave 46 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w46`): `513M`
- Disk usage: WSL `/` `88G` used (`868G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.8G` free)
