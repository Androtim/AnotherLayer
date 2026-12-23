# Entry #682: M13 Hardening for BCrypt/Crypt32 and Winsock Sandbox

## Summary

Audited and hardened the built-from-scratch cryptographic and ASN.1/X.509 helpers (`crates/al-hle/src/bcrypt_crypt32.rs`) and the offline-jailed Winsock2 sandbox (`crates/al-hle/src/winsock_sandbox.rs`) for M13 and M15 Windows desktop application compatibility.

### BCrypt / Crypt32 (`crates/al-hle/src/bcrypt_crypt32.rs`)

- **Strict ASN.1 DER length validation:** Updated `parse_der_tlv` to reject non-minimal long-form length encodings where the decoded length is below `0x80` (X.690 section 10.1).
- **OID base-128 decoding parity:** Replaced single-byte first-arc decoding in `decode_der_oid` with a shared `decode_base128` helper that handles multi-byte first subidentifiers (for example `2.999.1`) and rejects non-minimal leading `0x80` octets (X.690 section 8.19.2). This keeps `encode_der_oid` and `decode_der_oid` true round-trip inverses.
- **RFC 5280 time and BIT STRING validation:**
  - Updated `parse_asn1_time_to_filetime` to require exact lengths (`13` bytes for `UTCTime`, `15` bytes for `GeneralizedTime`) and a trailing `Z` UTC marker so malformed or offset timestamps are not silently treated as UTC.
  - Updated `encode_spki_der` to reject `unused_bits > 7`, and updated `ParsedX509Cert::parse` to require single-byte X.509 version integers and ignore SPKI bit strings with `unused_bits > 7`.
- **New unit and stress tests:**
  - `bcrypt_crypt32_kat_streaming_duplicate_and_aead_validation`: covers MD5 and HMAC-MD5 streaming/clone independence, empty-message and empty-key HMAC-MD5 vectors, AES-GCM round-trip plus AAD and auth-tag mismatch rejection, AES-CBC PKCS#7 padding validation, AES-CFB invalid feedback rejection and streaming equivalence, strict DER/OID/time/SPKI checks, and DPAPI envelope edge cases.
  - `bcrypt_crypt32_fuzz_1000_malformed_and_truncated_no_panics`: deterministic 1,000-iteration fuzz harness over `parse_der_tlv`, `decode_der_oid`, `ParsedX509Cert::parse`, `decode_key_data_blob`, `dpapi_unprotect`, `hash_public_key_info`, `aes_cfb_encrypt`/`aes_cfb_decrypt`, and incremental MD5 chunking.

### Winsock Sandbox (`crates/al-hle/src/winsock_sandbox.rs`)

- **Complete `WSACleanup` teardown:** On final `wsa_refcount == 0`, closed all live socket stream pipes and queued accept pipes, cleared `bound_unix_paths` alongside `sockets` and `bound_ports`, and notified waiters via `Condvar::notify_all` so re-initialization does not hit stale `WSAEADDRINUSE` on `AF_UNIX` paths.
- **Listener close wakeup:** Updated `closesocket` to mark `server_rx` and `server_tx` closed for any pending unaccepted client in `accept_queue` so pending clients observe EOF immediately instead of blocking.
- **Length overflow guards:** Rejected buffers larger than `i32::MAX` with `WSAEINVAL` in `send` and `sendto`.
- **Loopback parity in `getaddrinfo`:** Reused `SandboxSockAddr::is_loopback` when checking IPv6 literals so `::ffff:127.0.0.1` behaves consistently with `bind`/`connect` while external addresses (including `::ffff:8.8.8.8`) remain blocked with `WSAEHOSTUNREACH`.
- **New unit and stress tests:**
  - `winsock_cleanup_releases_unix_paths_and_listener_close_wakes_pending_client`: verifies `AF_UNIX` path cleanup across `WSACleanup`/`WSAStartup`, EOF wakeup on listener close, IPv6 `::1` TCP loopback with `FIONREAD`, `WSAPoll` (`INVALID_SOCKET`, `POLLNVAL`, `POLLIN`, `POLLOUT`, `timeout_ms = 0`), `SO_PROTOCOL_INFOW` size (628 bytes), and `getaddrinfo` loopback/external/service checks.
  - `winsock_fuzz_1000_malformed_sockaddr_and_buffers_no_panics`: deterministic 1,000-iteration fuzz harness over `SandboxSockAddr::from_sockaddr_bytes`, `parse_sockaddr_un_path`/`write_sockaddr_un_path`, `set_sock_opt`/`get_sock_opt`, `ioctlsocket`, `shutdown`, and `getaddrinfo`.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib bcrypt -- --nocapture`: 18 passed, 0 failed (1.88s).
  - `cargo test -p al-hle --lib winsock -- --nocapture`: 11 passed, 0 failed (0.05s).
  - `cargo test -p al-hle --lib -q`: 1117 passed, 2 unrelated parallel timing failures (`async_io::tests::cancel_io_ex_aborts_queued_overlapped_read_cleanly`, `mfplat_com::tests::source_reader_wav_pcm_16bit_stereo_48khz_read_to_eof_and_seek`), both verified passing standalone (0.13s and 0.11s), 1 ignored.
- **Policy and devlog checks:** run via `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check` inside `/mnt/d/AnotherLayer-wt-682`.
