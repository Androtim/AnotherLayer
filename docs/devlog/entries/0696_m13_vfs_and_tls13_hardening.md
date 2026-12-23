# Entry #696: M13 Hardening for Virtual File System and Pure-Rust TLS 1.3

## Summary

Audited and hardened the sandboxed Virtual File System (`crates/al-hle/src/vfs.rs`) and built-from-scratch RFC 8446 TLS 1.3 record and client state machine (`crates/al-hle/src/tls13.rs`) for M13 and M15 Windows desktop and interactive application compatibility.

### Virtual File System (`crates/al-hle/src/vfs.rs`)

- **Mixed-slash UNC, device-path, and `guest_cwd` hardening:**
  - Rejected mixed-slash UNC/device prefixes (`\/server\share`, `/\server\share`) by checking `normalized.starts_with("//")` after slash normalization, in addition to the existing `\\` and `//` checks (`\\?\`, `\\.\`, `\\server\share`).
  - Rejected NUL-containing and UNC/device `guest_cwd` values before resolving relative guest paths against the recorded working directory.
- **Path length limits and reserved Win32 device names:**
  - Added `MAX_VFS_PATH_LEN` (`32_767` bytes) and enforced it on both incoming guest paths and `guest_cwd`-expanded paths with `ErrorKind::PolicyViolation`.
  - Added `is_reserved_win32_device_name` to reject reserved DOS device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`..`COM9`, `LPT1`..`LPT9`), accounting for ASCII case-insensitivity, extensions (such as `nul.txt`), and trailing dots/spaces (such as `CON. `).
- **Trailing dot/space traversal and mount prefix validation:**
  - Hardened segment validation to reject dot/space-only traversal segments beyond exact `.` (including `.. `, `...`, `. .`, and `. `).
  - Hardened `normalize_mount_prefix` to reject embedded NUL bytes, oversized prefixes, UNC/device prefixes (`//`), and traversal segments (`.` / `..`).
- **New unit and fuzz tests:**
  - `vfs_rejects_reserved_devices_mixed_unc_dot_space_and_oversized_paths`: covers case-insensitive drive mounts, mixed slashes, `\\?\` and `\\.\`, mixed-slash UNC prefixes, embedded NULs, trailing dot/space traversal, reserved Win32 device names, unmounted drives, drive-relative paths, `MAX_VFS_PATH_LEN` limits, UNC `guest_cwd`, and `normalize_mount_prefix` rejections.
  - `fuzz_1000_adversarial_vfs_paths`: deterministic 1,000-iteration fuzz harness over adversarial combinations of prefixes, slashes, NULs, colons, dot/space segments, UTF-8 text, and reserved device names, asserting zero panics, strict sandbox containment, and zero leaked reserved device names.

### Pure-Rust TLS 1.3 (`crates/al-hle/src/tls13.rs`)

- **Note on cipher suites:** `tls13.rs` implements `TLS_AES_128_GCM_SHA256` and `TLS_AES_256_GCM_SHA384` (no ChaCha20-Poly1305 suite is present in this module).
- **RFC 8446 Section 5.1 plaintext record length cap:**
  - Enforced `MAX_RECORD_PLAINTEXT_LEN` (`16_384` bytes) in `RecordFramer::next_record` for all non-`ApplicationData` records (`Handshake`, `Alert`, `ChangeCipherSpec`), and enforced the same cap when `process_incoming` receives plaintext records before encryption is enabled.
- **RFC 8446 Section 5.2 minimum ciphertext fragment length:**
  - Tightened `RecordCipher::decrypt_record` to require `frag_len >= AEAD_TAG_LEN + 1` (at least one inner content type byte plus the 16-byte AES-GCM authentication tag) before decrypting or advancing the sequence number, returning `Tls13Error::RecordOverflow`.
- **RFC 8446 Section 5.1 zero-length `Handshake` record rejection:**
  - Rejected empty `ContentType::Handshake` record payloads in `process_incoming` with `Tls13Error::UnexpectedMessage`.
- **RFC 8446 Section 5.1 key-change boundary alignment:**
  - Rejected non-empty `handshake_buf` trailing bytes immediately before installing handshake traffic keys in `handle_server_hello` and before installing application traffic keys in `handle_server_finished`, preventing handshake fragments from spanning encryption levels.
- **New unit and fuzz tests:**
  - Extended `rfc_8446_record_layer_roundtrip_padding_and_overflow_caps` to verify decrypt `u64::MAX` sequence overflow protection, truncated ciphertext rejection without advancing `seq`, trailing-garbage record rejection, oversized plaintext `Handshake` record rejection, and zero-length plaintext `Handshake` record rejection.
  - Added `fuzz_1000_entry696_malformed_tls_records_and_handshakes`: deterministic 1,000-iteration fuzz harness exercising `RecordFramer`, `RecordCipher::decrypt_record`, and `Tls13Client::process_incoming_bytes` against malformed headers, oversized plaintext/ciphertext lengths, truncated payloads, and corrupted bytes, asserting zero panics.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib vfs -- --nocapture`: 18 passed, 0 failed (0.12s).
  - `cargo test -p al-hle --lib tls13 -- --nocapture`: 15 passed, 0 failed (1.20s).
  - `cargo test -p al-hle --lib -q`: 1142 passed, 0 failed, 1 ignored (11.92s).
- **Policy and devlog checks:**
  - `cargo run -p xtask -- policy`: PASS (1318 files scanned).
  - `cargo run -p xtask -- devlog-check`: PASS (48 progress/trace files validated).
