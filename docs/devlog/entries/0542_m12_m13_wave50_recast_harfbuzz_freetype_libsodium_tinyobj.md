# Entry 0542: M12+M13 Wave 50 (Recast & Detour GDI, FreeType + HarfBuzz GDI, tinyobjloader DX11/DX12, libsodium, pugixml + tomlplusplus)

Date: 2026-12-21
Branch: `entry542-m12-m13-wave50-recast-harfbuzz-freetype-libsodium-tinyobj` (base `2ed9873`)

## Summary

Wave 50 built and verified five additional established, permissive C/C++ Win64 suites under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland), visually inspected every captured GUI and 3D PNG via `read_file`, and re-verified 10/10 standard desktop and audio regressions. All six binaries resolved every import cleanly (`unresolved=0`), executed with zero HLE errors (`hle_errors=0`) and zero leaked COM objects (`live_com_leaked=0`), and required zero changes to `crates/al-hle/` or `crates/al-runtime/`:

- **Official `RecastNavigation/recastnavigation` (Zlib, rev `9f4ce64`)**:
  - Compiled all 18 Recast + Detour C++ sources (`Recast/Source` + `Detour/Source`) into `recast_detour_gdi.exe`, constructing a multi-room 3D floor/wall/pillar/platform/ramp geometry mesh, rasterizing a full Recast heightfield, compact heightfield, distance field, regions, contours, polygon mesh, and detail mesh, computing a Detour A* straight path around obstacles and up the ramp onto the raised east platform, and drawing the 3D scene, walkable navmesh polygons, and path inside a warm light-themed Win32 GDI viewport (`1280x720`).
  - Two independent runs produced identical navmesh/path metrics, checksums, and rendered pixels (`polys=28 verts=59 detail_tris=63 path_polys=17 waypoints=10 len=36.2717 hash=0x9feaa63b5e34f849`, `sha256=3c91b3f9d4c4759b`, `exit_code=0`, `hle_calls=998`, `hle_errors=0`, `live_com_leaked=0`, `wall=774.91ms` / `773.23ms`).
- **Official `freetype/freetype` (FTL, rev `d23519a`) + `harfbuzz/harfbuzz` (MIT, rev `8b91135`)**:
  - Compiled FreeType `2.15.0` core modules (including `sdf`, `svg`, `hvf`, `truetype`, `cff`, `sfnt`, `autofit`, `smooth`) and the HarfBuzz `15.2.0` unity build (`src/harfbuzz.cc` with `-DHAVE_FREETYPE`) into `harfbuzz_ft_gdi.exe` (`1280x720` Win32 GDI DIBSection showcase using permissive `DejaVuSans.ttf` and `DejaVuSerif.ttf`).
  - Exercised OpenType ligatures (`liga`/`dlig` ON: `34` glyphs, `w=529.1px` vs OFF: `44` glyphs, `w=535.1px`), OpenType kerning pairs (`kern` ON: `485.75px` vs OFF: `509.58px`, delta `-23.83px`), multilingual UTF-8 shaping (Greek `74` glyphs, Cyrillic `73` glyphs, Latin Extended), anti-aliased size ramp (`14px` to `46px`), and a light-on-dark contrast panel.
  - Exited cleanly (`hash=0xe4cdac71ff7bf05b`, `sha256=132ed2e752a3862b`, `exit_code=0`, `hle_calls=12333`, `hle_errors=0`, `live_com_leaked=0`, `wall=1185.47ms`). Visual inspection confirmed sharp glyph coverage, visible ligatures and kerning deltas, and clean multilingual rendering.
- **Official `tinyobjloader/tinyobjloader` (MIT, rev `bafe587`, pure C11 API `tiny_obj_c.{c,h}` + `tobj_tess.c`) over BOTH D3D11 and D3D12**:
  - Built `tinyobj_dx11.exe` and `tinyobj_dx12.exe` (`1280x720`), loading a multi-material studio `.obj` + `.mtl` scene (`sandbox/scene.obj`, `sandbox/scene.mtl`: slate floor, stepped terracotta plinth, warm stone blocks, brushed brass torus and orb, cobalt metal sphere, sage ceramic lathe vase) via `tobj_load_obj_from_file_f` with a custom `mtl_resolver`, shaded using identical HLSL Lambert/Blinn-Phong + hemisphere ambient + cool rim lighting and `D32_FLOAT` depth testing.
  - Both backends passed cleanly (`shapes=8 mats=6 verts=21840 tris=7280 presented=8`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `D3D11 wall=551.45ms`, `D3D12 wall=500.09ms` with `alsc_hits=2 alsc_misses=0`) and produced **bit-for-bit identical** PNG captures (`sha256=e1ddb2d52a619d0e3c4dadc451578b936bee964e1c5eae527468b130901042df`).
  - Visual inspection of the initial render caught reversed triangle winding on the torus and lathe vase plus missing pole-cap triangles on the spheres and double-gamma washout in our test scene generator (`gen_scene_obj.py` and `tinyobj_scene.h`). After fixing winding, pole caps, and tone mapping, re-inspection confirmed crisp outward-facing surfaces, smooth Blinn-Phong highlights, and exact D3D11/D3D12 parity.
- **Official `jedisct1/libsodium` (ISC, rev `e45c193`)**:
  - Compiled 141 portable C sources of libsodium `1.0.24` into `libsodium_conformance.exe`, exercising `sodium_init()` and `randombytes_buf()` (Windows CSPRNG via `advapi32.dll`, `13` tracked calls), Ed25519 key-pair generation/sign/verify/tamper rejection plus RFC 8032 vector, X25519 Diffie-Hellman plus RFC 7748 vector, ChaCha20-Poly1305 IETF AEAD encrypt/decrypt plus ciphertext-tamper and bad-AAD rejection, BLAKE2b unkeyed RFC vector and keyed determinism, and Argon2id (`$argon2id$`) hashing and verification.
  - Passed cleanly (`SODIUM_STATS version=1.0.24 checks=29 fail=0`, `SODIUM_PASS`, `exit_code=0`, `hle_calls=302`, `hle_errors=0`, `live_com_leaked=0`, `wall=73.25ms`).
- **Official `zeux/pugixml` (MIT, rev `84812a0`) + `marzer/tomlplusplus` (MIT, rev `e369092`)**:
  - Compiled C++17 conformance harness `xml_toml_conformance.exe` (`pugixml 1160`, `tomlplusplus 3.5.1`) exercising XML parsing, attributes, CDATA, comments, UTF-8 Greek text, XPath 1.0 queries (predicates, descendant axis, `sum()`), DOM mutation and serialize roundtrip, malformed XML error reporting, TOML parsing (hex/oct/bin ints, floats, datetimes, multiline Unicode escapes, nested tables, inline tables, arrays of tables), mutation and roundtrip serialization, and C++ exception catching (`toml::parse_error`).
  - Initially caught two test-harness mistakes (`doc.select_node("sum(...)")` throwing an uncaught `pugi::xpath_exception`, proving C++ exception reporting works cleanly, and reading only the first child node via `text().get()` instead of iterating both text and CDATA children). After fixing both lines, all 28/28 checks passed (`XML_TOML_STATS pugixml=1160 tomlpp=3.5.1 checks=28 fail=0`, `XML_TOML_PASS`, `exit_code=0`, `hle_calls=452`, `hle_errors=0`, `live_com_leaked=0`, `wall=127.01ms`).

## Scope & Files Changed

- `docs/devlog/entries/0542_m12_m13_wave50_recast_harfbuzz_freetype_libsodium_tinyobj.md`

No runtime bugs were triggered by the Wave 50 suites. `crates/al-hle/`, `crates/al-runtime/`, `crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 50 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Backend / Stack | Size | Wall | Capture SHA-256 (16) | Status |
| --- | --- | --- | --- | --- | --- |
| `recast_detour_gdi.exe` (run 1 & 2) | RecastNavigation (`9f4ce64`, Zlib) C++ + Win32 GDI | `1280x720` | `773.23-774.91ms` | `3c91b3f9d4c4759b` | PASS (deterministic `hash=0x9feaa63b5e34f849`, `waypoints=10`) |
| `harfbuzz_ft_gdi.exe` | FreeType `2.15.0` (FTL) + HarfBuzz `15.2.0` (MIT) + Win32 GDI | `1280x720` | `1185.47ms` | `132ed2e752a3862b` | PASS (`liga 34 vs 44`, `kern -23.83px`, `hle_calls=12333`) |
| `tinyobj_dx11.exe` | tinyobjloader C11 (`bafe587`, MIT) + D3D11 | `1280x720` | `551.45ms` | `e1ddb2d52a619d0e` | PASS (`rc=0`, `mats=6`, `tris=7280`, `presented=8`) |
| `tinyobj_dx12.exe` | tinyobjloader C11 (`bafe587`, MIT) + D3D12 | `1280x720` | `500.09ms` | `e1ddb2d52a619d0e` | PASS (`rc=0`, bit-exact match vs D3D11, `alsc_hits=2`) |
| `libsodium_conformance.exe` | libsodium `1.0.24` (`e45c193`, ISC) C | console | `73.25ms` | N/A | PASS (`checks=29 fail=0`, `advapi32=13`, `rc=0`) |
| `xml_toml_conformance.exe` | pugixml `1160` + tomlplusplus `3.5.1` (MIT) C++17 | console | `127.01ms` | N/A | PASS (`checks=28 fail=0`, `rc=0`) |

## Regression Re-Verification (10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-49). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-49). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=632.93ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-49). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-49). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=467.96ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-49). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=637.92ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-49). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=428.74ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-49). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=633.37ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-49). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=691.48ms`, `sha256=b270a3632b43dabb` (visually inspected: clean 4-sphere scene at `frames=11 tiles=44 wait_all_ok=11 srw_reads=44`). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=330.17ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1025` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- Wave 50 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w50`): `1.3G`
- Disk usage: WSL `/` `89G` used (`867G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.7G` free)
