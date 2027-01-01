# Entry #883: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-hle` Networking/HTTP/WIC/Crypto/TLS and `al-core` Serialization/Telemetry/Crash-Report Surfaces

**Date:** 2027-01-01
**Branch:** `entry883-m13-m15-net-crypto-wic-core-deep-hardening-fuzz`
**Milestone:** M13 / M15 (deep defensive hardening across `al-hle` WIC image scaling, WinHTTP/WinINet HTTP/1.1 & URL parsing, TLS 1.3 X.509/SAN matching, and BCrypt/Crypt32 ASN.1/DER decoders plus `al-core` plugin manifest/path validation, lossless telemetry, and crash-report sanitization, backed by 5 targeted regression tests and 4x 1,000-case 1 MiB stack fuzz harnesses)

## Summary

Audited and hardened 11 modules across `al-hle` and `al-core` covering untrusted input, decompression/pre-allocation OOM bombs, HTTP smuggling, DNS/ASN.1/DER validation, and cross-platform path traversal surfaces not previously covered by Entries #848, #850, #854, #863, #871, and #877:

1. **`crates/al-hle/src/wic_com.rs` (2 bugs fixed):**
   - Fixed a slice-length panic in both `DecodedImage::scale` and `ExtImage::scale` Fant downscale mode (`mode == 3`) when `self.pixels` carried trailing slack bytes (`pixels.len() > expected_src`) and only one axis was downscaled (`cur_dw == cur_sw` or `cur_dh == cur_sh`), where `pass_h`/`pass_v` previously invoked `dst.copy_from_slice(&self.pixels)`. Both paths now slice `&self.pixels[..expected_src]` and validate the intermediate `mid` buffer size against `WIC_MAX_DECODED_BYTES` using checked arithmetic.

2. **`crates/al-hle/src/win64_os_ext/winhttp_ext/transport.rs` & `winhttp_ext.rs` (4 bugs fixed):**
   - Eliminated a 64 MiB upfront OOM pre-allocation in `parse_http11_response` (`vec![0; len.min(MAX_BODY_BYTES)]`) and rejected `Content-Length > MAX_BODY_BYTES` cleanly instead of truncating, reading bodies incrementally with `Read::take` and verifying exact length.
   - Eliminated a 64 MiB upfront OOM pre-allocation in `read_chunked_body` (`out.resize(start + chunk_size, 0)`), reading each chunk incrementally via `Read::take` and returning `UnexpectedEof` on truncated streams.
   - Bounded `read_chunk_line` to `MAX_CHUNK_LINE_BYTES` (1 MiB) so unterminated malformed chunk-size or trailer lines cannot spin indefinitely when `budget` is `None` (while preserving 128 KiB streaming chunk extension compatibility).
   - Hardened `is_valid_host_units` to reject ASCII DEL (`0x7F`) and backslash (`\`) characters in URL hosts, and exposed `parse_http11_response_bytes` for offline fuzzing without live sockets.

3. **`crates/al-hle/src/win64_os_ext/wininet_ext.rs` (5 bugs fixed):**
   - Bounded `parse_http11_response` header reads to `MAX_WININET_HEADER_BYTES` (64 KiB) and `MAX_WININET_HEADERS` (512 headers) via `read_bounded_line`, eliminating an unbounded `BufRead::read_line` OOM bomb.
   - Eliminated 64 MiB upfront pre-allocations in both `Content-Length` and `read_chunked_body` paths, rejecting `Content-Length > 64 MiB` and bounding chunk-size/trailer lines to `64 KiB` and 512 trailers.
   - Added HTTP response smuggling rejection for combined `Transfer-Encoding: chunked` + `Content-Length`, invalid non-digit `Content-Length`, and conflicting duplicate `Content-Length` headers.
   - Hardened `is_valid_host_units` to reject DEL (`0x7F`) and backslash (`\`), and exposed `parse_http11_response_bytes` for offline fuzzing.

4. **`crates/al-hle/src/tls13.rs`, `bcrypt_crypt32.rs`, & `win64_os_ext/crypt32_ext.rs` (6 bugs fixed):**
   - Rejected ASCII control characters, whitespace, and DEL (`0x7F`) inside X.509 SAN `dNSName` entries (`parse_san_extension`) and rejected empty DNS labels (`..`), NUL, and control characters in `match_dns_name_rfc6125` (preventing `*..com` from matching `a..com`).
   - Enforced `MAX_DER_OID_ARCS` (128) and strict ASCII digit segments in `bcrypt_crypt32::encode_der_oid` (rejecting `+` signs and unbounded arc lists).
   - Added `MAX_X509_CERT_BYTES` (64 KiB), `MAX_X509_RDN_ATTRS` (128), and inverted validity rejection (`not_before_filetime > not_after_filetime`) in `ParsedX509Cert::parse`.
   - Added `MAX_CRYPT_STRING_INPUT_BYTES` (16 MiB) input caps in `crypt32_ext::decode_base64_str` and `decode_crypt_string`.

5. **`crates/al-core/src/plugins.rs`, `plugin_abi.rs`, `telemetry.rs`, & `crash_report.rs` (6 bugs fixed):**
   - Fixed a cross-platform traversal gap in `plugins::has_parent_dir_traversal` by splitting on both `/` and `\` so Windows-style `..\` traversal is rejected on Linux hosts as well.
   - Enforced `MAX_PLUGIN_MANIFEST_BYTES` (256 KiB) in `PluginManifest::parse_str` and `MAX_PLUGIN_INFO_STRING_BYTES` (256 bytes) in `validate_nonempty_clean_text`, and added symlink + `DEFAULT_MAX_PLUGIN_FILE_BYTES` bounds to `verify_file_sha256`.
   - Updated `telemetry::escape_json` to escape `\u{007f}`, `\u{2028}`, and `\u{2029}` (matching `crash_report::escape_json`), and expanded `telemetry::contains_host_path_marker` / `sanitize_message` to redact multi-segment POSIX absolute paths (`/opt/...`), Windows root-relative paths (`\dir\...`), and home-relative paths (`~/...`, `~\...`).
   - Added home-relative path detection (`~/`, `~\`) to `crash_report::looks_like_host_path`.

## New Regression & 4x 1,000-Case 1 MiB Stack Fuzz Suite

Added 9 integration tests (5 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses running on explicit `1 MiB` thread stacks with zero panics and `0.60s` combined runtime) across two test binaries:

- `crates/al-hle/tests/entry883_net_crypto_wic_hardening_fuzz.rs`:
  - `entry883_wic_fant_scale_oversized_pixel_buffer_no_panic`
  - `entry883_http11_content_length_chunked_oom_and_smuggling_hardening`
  - `entry883_tls13_san_dns_and_bcrypt_oid_x509_hardening`
  - `fuzz_1000_wic_png_jpeg_bmp_gif_webp_ico_tiff_tga_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_1000_net_http_url_ws_tls13_x509_der_crypt32_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-core/tests/entry883_core_hardening_fuzz.rs`:
  - `entry883_plugins_backslash_traversal_and_manifest_bounds`
  - `entry883_telemetry_and_crash_report_json_and_path_sanitization`
  - `fuzz_1000_plugin_manifest_descriptor_and_sha256_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_1000_telemetry_flight_recorder_and_crash_bundle_1mib_stack` (1,000 cases, 1 MiB stack)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-core -p al-hle --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-core --test entry883_core_hardening_fuzz -j 3 -- --nocapture`: PASS (4/4, 0.10s).
  - `cargo test -p al-hle --test entry883_net_crypto_wic_hardening_fuzz -j 3 -- --nocapture`: PASS (5/5, 0.49s).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `unset RUST_MIN_STACK`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-core -p al-hle --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-core --lib --test entry883_core_hardening_fuzz -j 3`: PASS (26/26 unit + 4/4 Entry #883, 0.05s + 0.11s).
  - `cargo test -p al-hle --lib --test entry883_net_crypto_wic_hardening_fuzz -j 3`: PASS (1,332/1,332 unit [1 ignored] + 5/5 Entry #883, 12.88s + 0.49s).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check`: PASS.
