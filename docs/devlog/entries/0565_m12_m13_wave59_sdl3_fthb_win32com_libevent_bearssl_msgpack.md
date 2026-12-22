# Entry 0565: Wave 59 Compatibility (SDL3 D3D11 + FreeType/HarfBuzz, Win32 COM/Controls, libevent, BearSSL, msgpack-c)

Date: 2026-12-22
Branch: `entry565-m12-m13-wave59-sdl3-ft-hb-win32-com-libevent-bearssl-msgpack` (base `23b8cf5`)

## Summary

Wave 59 cross-compiled and ran five permissive open-source C/C++ Win64 programs under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- `sdl3_ft_hb_dx11.exe`: Reuses cached `SDL3 3.4.22`, `FreeType`, and `HarfBuzz` to shape real ligatures (`fi`, `fl`, `ffi`) and kerning pairs (`AV`, `To`, `Wa`, `Yo`), rasterize alpha-blended glyphs into a streaming `SDL_Texture` on SDL3's `direct3d11` renderer, and present an editorial typography card.
- `win32_com_controls_studio.exe`: Native C++ Win32 desktop window combining runtime menus (`CreateMenu`, `CreatePopupMenu`, `AppendMenuW`, `SetMenu` exercising Entry 0562's menu bar rendering), `TabControl`, `TreeView`, `ListView`, `ProgressBar`, `StatusBar`, and a `CreateStreamOnHGlobal` (`IStream` Write/Seek/Read/Stat/Release) COM round-trip.
- `libevent_test.exe` (`libevent/libevent` `d7e23b6`, BSD-3): Official `libevent` using the `win32` event backend, periodic timers, manual user callback activation, and loopback TCP `evconnlistener` + `bufferevent` echo round-trip.
- `bearssl_tls_test.exe` (`BearSSL` `7bea48e`, MIT): Official `BearSSL` verifying SHA-256, AES-128-GCM, ChaCha20-Poly1305, Curve25519 (RFC 7748 X25519 with big-endian scalars per `bearssl_ec.h`), and in-memory TLS 1.2 client/server engine framing (`ClientHello` into `ServerHello`/record response).
- `msgpack_test.exe` (`msgpack/msgpack-c` `6364b64`, BSL-1.0, `c_master` branch): Official C MessagePack packer, zone-based unpacker, and 5-byte chunked streaming unpacker round-tripping nested maps, arrays, signed/unsigned 64-bit integers, IEEE-754 doubles, booleans, nil, strings, and binary blobs.

All five programs passed out of the box with `exit_code=0`, `hle_errors=0`, and `live_com_leaked=0`. No changes were needed in `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, or `Cargo.lock` (0 external crates).

## Wave 59 Results

All builds and outputs are stored strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w59/`. Existing cached `SDL3 3.4.22` (`w41`) and precompiled `FreeType` / `HarfBuzz` objects (`w50`) were reused directly.

| App (Upstream / Stack) | License | Backend | Result | Capture SHA-256 | Key Output |
|---|---|---|---|---|---|
| `sdl3_ft_hb_dx11.exe` (`SDL3 3.4.22` + `FreeType` + `HarfBuzz`) | zlib / FTL / MIT | SDL3 `direct3d11` + streaming texture | PASS (`exit_code=0`) | `8ad08a3817330df0` | `liga_off=23(327px)` -> `liga_on=17(322px)`, `kern_off=366px` -> `kern_on=344px`, `presented=6`, `blits=6`, `quad_fallbacks=0`, `hle_errors=0`, `live_com_leaked=0` |
| `win32_com_controls_studio.exe` (C++ Win32 + COM) | In-repo test app | Win32 GDI + CommCtrl + `ole32` | PASS (`exit_code=0`) | `aed30a7d3dc4f988` | `COM IStream: PASS (write=62, read=62, stat=62, exact=1, rel=0)`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |
| `libevent_test.exe` (`libevent/libevent` `d7e23b6`) | BSD-3 | WinSock2 (`method=win32`) | PASS (`exit_code=0`) | n/a | `version=2.2.1-alpha-dev`, `ticks=3 user_cb=1`, `bound=127.0.0.1:49153`, `srv=1 echo=1`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |
| `bearssl_tls_test.exe` (`BearSSL` `7bea48e`) | MIT | Win64 console (C) | PASS (`exit_code=0`) | n/a | `sha256=1 aes_gcm=1 chachapoly=1 curve25519=1 tls12_engine=1`, `client_hello=413 server_records=579 err_c=0 err_s=0`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |
| `msgpack_test.exe` (`msgpack/msgpack-c` `6364b64`) | BSL-1.0 | Win64 console (C) | PASS (`exit_code=0`) | n/a | `packed_bytes=93`, `matched=7/7 stream_objects=1`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |

### Visual Inspection Notes

Both graphical captures were inspected directly:

- `sdl3_ft_hb_dx11.png`: Shows a clean light-first editorial typography card rendered via SDL3's `direct3d11` backend with crisp FreeType/HarfBuzz text, clear side-by-side comparisons of ligatures (`office waffle fi fl ffi`, `17` vs `23` glyphs) and kerning (`AVATAR To Wa Yo V.`, `344px` vs `366px`), a dark showcase panel with serif and sans specimens, five color swatches, and the bottom metrics line.
- `win32_com_controls_studio.png`: Shows the native Win32 desktop window with Entry 0562's runtime menu bar (`File  Edit  View  Help` with underlined mnemonics), a 3-tab `TabControl` (`Overview` selected), an expanded `TreeView` (`Workspace` with 4 child nodes), a report-mode `ListView` with 3 columns and 5 rows (`PASS`, `write=62 read=62 stat=62 exact=1`), a smooth blue `ProgressBar` at 85%, and a 3-pane `StatusBar`.

### Notes

- During the first BearSSL run, `curve25519` returned `0` because our test harness passed raw RFC 7748 little-endian scalars instead of the big-endian scalar encoding required by BearSSL's `br_ec_impl.mul` / `mulgen` API. Reversing the scalar bytes in the test harness immediately produced a passing `curve25519=1` match.
- `libevent` emits one benign startup notice (`socketpair: The operation completed successfully.`) on `win32` because it probes optional socketpair signal wakeups, while all timers, user callbacks, and loopback TCP echo tests pass cleanly.

## Standard 10 Desktop & Audio Regressions

Re-ran using `/mnt/d/AnotherLayer-cache/target-wsl/debug/al-run`:

| App | Status | Capture SHA-256 | Key Output |
|---|---|---|---|
| `7zFM` | rc=124 (expected GUI loop) | `a33a16ffb6d066dc` | Bit-exact match with Wave 57 and Entry 0562 |
| `Notepad3` | rc=124 (expected GUI loop) | `1039bcb503800e46` | Bit-exact match with Wave 57 and Entry 0562 |
| `CactusViewer` | rc=0 (`exit_code=0`) | `1dd7182b09092002` | Bit-exact match; `hle_errors=0`, `blits=4`, `quad_fallbacks=0` |
| `sqlite3_win32_browser` | rc=124 (expected GUI loop) | `b1f17f4868905aec` | Bit-exact match; `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | rc=0 (`exit_code=0`) | `afacc6e5f831f0f8` | Bit-exact match; `hle_errors=0`, `live_com_leaked=0` |
| `d3d12_imgui_workstation` | rc=0 (`exit_code=0`) | `df4839aa9cb1db58` | Bit-exact match; `hle_errors=0`, `blits=14`, `live_com_leaked=0` |
| `d3d12_mesh_shader_scene` | rc=0 (`exit_code=0`) | `4ec3ecd37ed86011` | Bit-exact match; `hle_errors=0`, `blits=6`, `live_com_leaked=0` |
| `d3d12_dxr_pipeline_scene` | rc=0 (`exit_code=0`) | `3556f49e175bcc01` | Bit-exact match; `hle_errors=0`, `blits=4`, `live_com_leaked=0` |
| `zig_mt_workstation` | rc=0 (`exit_code=0`) | `20409843fe36249e` | `hle_errors=0`, `live_com_leaked=0`, `wall=644.78ms` |
| `audio_decoders_probe` | rc=0 (`exit_code=0`) | n/a | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0` |

## Verification

WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):
- `cargo fmt --all -- --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (`58.81s`, 0 warnings)
- `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed`, `0.04s`)
- `cargo test -p al-hle --lib -q`: PASS (`1035 passed; 0 failed; 1 ignored`, `11.13s`, 0 SIGSEGVs)
