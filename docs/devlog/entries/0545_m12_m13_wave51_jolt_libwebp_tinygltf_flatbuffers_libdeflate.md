# Entry 0545: M12+M13 Wave 51 (JoltPhysics MT GDI, libwebp Viewer & Conformance, tinygltf v3 PBR DX11/DX12, libdeflate, FlatBuffers + UCRT LOCINFO Fix)

Date: 2026-12-21
Branch: `entry545-m12-m13-wave51-jolt-libwebp-tinygltf-pbr-flatbuffers-libdeflate` (base `e0579f1`)

## Summary

Wave 51 built and verified five established, permissive C/C++ Win64 suites under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland), visually inspected every captured GUI and 3D PNG via `read_file`, fixed one real `al-hle` UCRT locale crash caught by FlatBuffers, and re-verified 10/10 standard desktop and audio regressions after the fix. All seven binaries resolved every import cleanly (`unresolved=0`), executed with zero HLE errors (`hle_errors=0`) and zero leaked COM objects (`live_com_leaked=0`):

- **Official `jrouwe/JoltPhysics` (MIT, rev `db80c26`)**:
  - Compiled 133 JoltPhysics C++17 source files (`Jolt/Core`, `Geometry`, `Math`, `AABBTree`, `ObjectStream`, `Physics`, `Skeleton`, `TriangleSplitter`) into `jolt_mt_gdi.exe` (`1280x720` warm light-themed Win32 GDI software z-buffer 3D viewport).
  - Exercised Jolt's multi-threaded `JobSystemThreadPool` with 3 real Windows worker threads, atomics, semaphores, and aligned allocations across 120 fixed `1/60s` simulation steps on 23 bodies (static ground slab and rails, 10-box pyramid, 6 rolling spheres, and 4 tilted capsules), plus 8 `NarrowPhaseQuery::CastRay` queries rendered over the scene.
  - Two independent runs produced identical physics state hashes, telemetry, and rendered pixels (`bodies=23 workers=3 steps=120 contacts_add=91 contacts_pers=2394 ray_hits=4/8 active=20 finite=1 hash=0xa3b61b1e30202dfb`, `sha256=22cdf5e455a32a38`, `exit_code=0`, `hle_calls=46196-46212`, `hle_errors=0`, `live_com_leaked=0`, `wall=3339.84-3918.80ms`).
- **Official `webmproject/libwebp` (BSD-3, rev `b160917`)**:
  - Compiled 82 C source files (`src/dec`, `src/enc`, `src/utils`, `src/mux`, `src/demux`, `sharpyuv`, and portable/SSE2 `src/dsp`) into `libwebp_conformance.exe` and `webp_viewer_gdi.exe`.
  - `libwebp_conformance.exe` passed 33/33 checks covering lossy Q=75 and Q=90 encoding/decoding (`psnr75=27.70`, `psnr90=28.01`), exact lossless RGBA roundtrip (`cfg.exact = 1`, `ll_bytes=1920`), alpha channel preservation, multi-size and odd-dimension lossless roundtrips (`17x13`, `127x65`, `256x256`, `320x240`, `512x256`), 4-frame animated WebP mux/demux roundtrip, and malformed input rejection (`exit_code=0`, `hle_calls=3814`, `hle_errors=0`, `live_com_leaked=0`, `wall=259.54ms`).
  - `webp_viewer_gdi.exe` (`1280x720` Win32 GDI 2x2 comparison viewer) rendered Original RGBA over an alpha checkerboard, Lossy Q=42 (`4766` B vs `540000` B raw, `113.3x` smaller, PSNR `25.66 dB`), Lossless WebP (`36306` B, `14.9x` smaller, `ll_diff=0`), and an amplified `|Original - Lossy| x12` diff map (`max_delta=152`, `sha256=e952dd81c8aace44`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=3451.07ms`).
- **Official `syoyo/tinygltf` v3 (MIT, rev `1a86212`) + `stb_image.h` over BOTH D3D11 and D3D12**:
  - Generated a binary glTF 2.0 scene (`sandbox/pbr_scene.glb`, `192880` B, 8 meshes, 4 `pbrMetallicRoughness` materials, 6 embedded PNG textures: travertine floor, brushed gold, terracotta ceramic, cobalt anodized, plus 2 metallic-roughness maps).
  - Compiled `tiny_gltf_v3.c` once and linked both `tinygltf_pbr_dx11.exe` and `tinygltf_pbr_dx12.exe` (`1280x720`), decoding embedded PNG textures with `stbi_load_from_memory`, binding per-material `Texture2D` SRV pairs and factor constant buffers, and shading with identical Cook-Torrance GGX specular + Lambert diffuse + hemisphere ambient HLSL and `D32_FLOAT` depth testing.
  - Visual inspection of the initial renders caught a row-major vs default column-major MVP mismatch in `tinygltf_pbr_scene.h` (fixed with `row_major float4x4 gMvp`) and inverted triangle winding in `gen_scene_glb.py` on the sphere, torus, and cylinder meshes (verified `0` inverted triangles across all 4 primitive generators). After re-running, both backends produced crisp metallic-roughness highlights and **bit-for-bit identical** PNG captures (`sha256=dddca7d36232e2647fdeb2991cce6f07afeca0387eb76705ab139d98f945c9d6`, `meshes=8 mats=4 texs=6 verts=2823 tris=4896 presented=8`, `D3D11 wall=583.20ms`, `D3D12 wall=528.02ms`, `alsc_hits=2`, `hle_errors=0`, `live_com_leaked=0`).
- **Official `ebiggers/libdeflate` (MIT, rev `01c8a30`, version `1.27`)**:
  - Compiled all core C sources plus `lib/x86/cpu_features.c` into `libdeflate_conformance.exe` (passing `-DLIBDEFLATE_ASSEMBLER_DOES_NOT_SUPPORT_AVX512VNNI` and `-DLIBDEFLATE_ASSEMBLER_DOES_NOT_SUPPORT_VPCLMULQDQ` for Clang in Zig `0.15.2`).
  - Passed 66/66 checks covering raw DEFLATE, zlib, and gzip roundtrips across levels `1`, `6`, and `12` on a 512 KB mixed payload (`ratio=26.11%-26.18%`), edge sizes (`0`, `1`, `17`, `4096`), CRC-32 (`0xea2b84d1`, IEEE vector + chunked equality), Adler-32 (`0x5bc7ed4c`, RFC vector + chunked equality), truncated/corrupt-trailer rejection, and short-output rejection (`exit_code=0`, `hle_calls=90`, `hle_errors=0`, `live_com_leaked=0`, `wall=145.69ms`).
- **Official `google/flatbuffers` (Apache-2.0, rev `0eece1a`, version `26.12.11`)**:
  - Compiled `flatbuffers_conformance.exe` with `idl_parser.cpp`, `idl_gen_text.cpp`, `reflection.cpp`, `util.cpp`, `file_manager.cpp`, and `file_name_manager.cpp`, exercising runtime schema parsing, `.bfbs` binary reflection verification, JSON-to-binary parsing, direct C++ `FlatBufferBuilder` construction, nested tables, fixed structs (`Vec3`, `ColorRGBA`), unions (`NodePayload`), vectors, JSON text roundtrip (`GenText` + re-parse binary equality), and verifier rejection of truncated, oversized-root, corrupt-vtable, out-of-bounds-vector, invalid-union, and tiny buffers.
  - Caught a real `al-hle` bug during `flatbuffers::GenText`: inline UCRT `isdigit_l` dereferenced `locale->locinfo->_locale_pctype` at offset `0x0`, which was `NULL` because `LOCINFO_STUB` in `crates/al-hle/src/win64_os_ext/cli_batch7_ext.rs` was zero-initialized (faulting at `0x62 = 0 + '1' * 2`). After populating `CrtLocinfoPublic` statically with `PCTYPE_TABLE.as_ptr().wrapping_add(1)` and `_locale_mb_cur_max = 1`, all 36/36 checks passed (`buf_json=552 buf_native=260 bfbs=2776 checks=36 fail=0`, `exit_code=0`, `hle_calls=1451`, `hle_errors=0`, `live_com_leaked=0`, `wall=81.87ms`).

## Root Cause & Runtime Fix

- **`crates/al-hle/src/win64_os_ext/cli_batch7_ext.rs`**:
  - Replaced the zero-filled `[u8; 512]` `LOCINFO_STUB` with a `#[repr(C)] struct CrtLocinfoPublic` matching the public prefix of UCRT `__crt_locale_data_public` (`locale_pctype: *const u16`, `locale_mb_cur_max: i32`, `locale_lc_codepage: u32`, zero-padded to 512 bytes).
  - Initialized `locale_pctype` statically to `PCTYPE_TABLE.as_ptr().wrapping_add(1)`, `locale_mb_cur_max` to `1`, and `locale_lc_codepage` to `0`, so inline MinGW/UCRT `ctype.h` helpers read the valid C-locale character table instead of dereferencing `NULL`.
  - Extended the existing headless-CI-safe unit test `cli_batch7_functional_win32_crt_and_ntdll_contracts` (which holds `lock_global_os_ext_for_test()`) to verify the `locinfo` public prefix returned by `hle_crt_create_locale`.

## Scope & Files Changed

- `crates/al-hle/src/win64_os_ext/cli_batch7_ext.rs`
- `docs/devlog/entries/0545_m12_m13_wave51_jolt_libwebp_tinygltf_flatbuffers_libdeflate.md`

`crates/al-runtime/`, `crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 51 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Backend / Stack | Size | Wall | Capture SHA-256 (16) | Status |
| --- | --- | --- | --- | --- | --- |
| `jolt_mt_gdi.exe` (run 1 & 2) | JoltPhysics (`db80c26`, MIT) C++17 MT + Win32 GDI | `1280x720` | `3339.84-3918.80ms` | `22cdf5e455a32a38` | PASS (deterministic `hash=0xa3b61b1e30202dfb`, `workers=3`, `ray_hits=4/8`) |
| `libwebp_conformance.exe` | libwebp (`b160917`, BSD-3) C | console | `259.54ms` | N/A | PASS (`checks=33 fail=0`, `psnr75=27.70`, `psnr90=28.01`) |
| `webp_viewer_gdi.exe` | libwebp (`b160917`, BSD-3) C/C++ + Win32 GDI | `1280x720` | `3451.07ms` | `e952dd81c8aace44` | PASS (`ll_diff=0`, `psnr=25.66`, `max_delta=152`) |
| `tinygltf_pbr_dx11.exe` | tinygltf v3 (`1a86212`, MIT) + stb_image + D3D11 | `1280x720` | `583.20ms` | `dddca7d36232e264` | PASS (`mats=4 texs=6 tris=4896 presented=8`) |
| `tinygltf_pbr_dx12.exe` | tinygltf v3 (`1a86212`, MIT) + stb_image + D3D12 | `1280x720` | `528.02ms` | `dddca7d36232e264` | PASS (bit-exact match vs D3D11, `alsc_hits=2`) |
| `libdeflate_conformance.exe` | libdeflate `1.27` (`01c8a30`, MIT) C | console | `145.69ms` | N/A | PASS (`checks=66 fail=0`, 512 KB exact roundtrips) |
| `flatbuffers_conformance.exe` | FlatBuffers `26.12.11` (`0eece1a`, Apache-2.0) C++17 | console | `81.87ms` | N/A | PASS (`checks=36 fail=0`, after `LOCINFO_STUB` fix) |

## Regression Re-Verification (Post-Fix, 10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-50). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-50). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=560.40ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-50). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-50). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=486.05ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-50). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=707.67ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-50). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=355.74ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-50). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=650.46ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-50). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=744.32ms`, `sha256=07fa58ea4d7f868f` (visually inspected: clean 4-sphere scene at `frames=11 tiles=44 wait_all_ok=11 srw_reads=44`). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=326.38ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1025` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- Wave 51 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w51`): `979M`
- Disk usage: WSL `/` `89G` used (`867G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.6G` free)
