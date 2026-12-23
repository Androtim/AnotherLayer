# Entry 0751: M13 Harden DirectStorage COM/GDeflate, D3DCompiler COM/DXBC, and Winsock2 Sandbox + 3x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry751-m13-harden-dstorage-d3dcompiler-winsock-fuzz`
**Milestone:** M13 (DirectStorage COM/GDeflate, D3DCompiler COM/DXBC, and Winsock2 sandbox hardening)

## Summary

Audited and hardened three major remaining COM, decompression, shader-blob, and networking attack surfaces in `crates/al-hle/src/`: `dstorage_com.rs`, `d3dcompiler_com.rs`, and `winsock_sandbox.rs`. Fixed GDeflate 128 MiB pre-allocation bombs on tiny malformed or compressed streams, non-canonical 64-bit guest pointer dereferences and boundary-straddling reads/writes across DirectStorage and D3DCompiler COM entrypoints, saturating/CAS COM refcounting bugs, overlapping-chunk DXBC amplification bombs, RD11 `RDEF` constant-buffer header overlap, `Instant` overflow panics in Winsock `select`/`poll`, and unbounded socket/buffer/inbox/option/hostname accumulation in the offline Winsock2 jail. Added three deterministic 1,000-case `SplitMix64` fuzz harnesses (3,000 total structured and mutated cases) in `crates/al-hle/tests/entry751_dstorage_d3dcompiler_winsock_fuzz_hardening.rs` with zero external crates.

## Key Hardening Fixes

### DirectStorage COM & GDeflate (`crates/al-hle/src/dstorage_com.rs`)
- Converted `decode_gdeflate_stream` to two-pass validation: all tile offsets, non-emptiness, and stored-vs-compressed tile lengths are verified before allocating the output buffer, eliminating 128 MiB pre-allocation bombs from tiny malformed or compressed streams, plus added an upper input-length guard before reading the offset table.
- Hardened guest pointer validation with `is_valid_guest_range`, `is_valid_ptr_for`, and `is_valid_mut_ptr_for` across `dstorage_get_factory_com`, `ds_qi`, `ds_factory_create_queue`, `ds_factory_create_status_array`, `ds_factory_open_file`, `ds_file_get_info`, `ds_queue_enqueue_request`, `ds_queue_retrieve_error_record`, `ds_queue_query`, `valid_obj`, `read_utf16_cstr`, `read_utf8_cstr`, and `execute_dstorage_request`, using unaligned reads/writes throughout.
- Replaced raw atomic `fetch_add`/`fetch_sub` refcounting in `ds_qi`, `ds_add_ref`, and `ds_release` with saturating CAS loops, `Ordering::Acquire` fence before drop, and `magic = 0` poisoning on final release.
- Added `DStorageQueueDesc::source_type` validation, inverted `DStorageDestinationTextureRegion` box rejection (`right < left || bottom < top || back < front`), and saturating queue/error/byte counters.

### D3DCompiler COM & DXBC (`crates/al-hle/src/d3dcompiler_com.rs`)
- Added upper canonical user-mode pointer bounds (`MAX_VALID_GUEST_PTR = 0x0000_7FFF_FFFF_FFFF` on x86_64) and `is_valid_guest_range` / `is_valid_guest_void_ptr` / `is_valid_guest_void_mut_ptr` checks across all COM entrypoints (`D3DCreateBlob`, `D3DGetBlobPart`, `D3DStripShader`, `D3DReflect`, `read_guest_dxbc_slice`, `read_cstr_guest`, `init_out_ptr`, `read_guid_safe`, and all `ID3D12ShaderReflection`/`ID3D11ShaderReflection` vtable methods).
- Added cumulative chunk-span checking in `parse_dxbc_view` to reject overlapping-chunk DXBC amplification bombs (e.g., 256 chunk entries aliasing the same payload).
- Fixed `parse_rdef_chunk` to reject RD11 `cb_offset` overlapping the 60-byte extended header and to validate `cb_end`/`rb_end` bounds before reserving `Vec` capacity.
- Replaced `.expect(...)` in `md5_with_dxbc_mode` with `chunks_exact(64)` so production code has zero panicking unwrap/expect sites.

### Winsock2 Offline Sandbox (`crates/al-hle/src/winsock_sandbox.rs`)
- Added strict resource caps across the offline sandbox: `MAX_SANDBOX_SOCKETS` (4,096, returning `WSAEMFILE`), `MAX_TCP_STREAM_BUFFER_BYTES` (16 MiB, returning `WSAENOBUFS`), `MAX_UDP_DATAGRAM_BYTES` (65,507, returning `WSAEMSGSIZE`), `MAX_UDP_INBOX_PACKETS` (1,024, returning `WSAENOBUFS`), `MAX_ACCEPT_BACKLOG` (512), `MAX_SOCKOPT_BYTES` (4,096) and `MAX_SOCKOPT_ENTRIES` (128), `MAX_UNIX_PATH_BYTES` (108, plus embedded NUL rejection), `MAX_HOSTNAME_BYTES` (255), and `MAX_SERVICE_NAME_BYTES` (64).
- Fixed `Instant::now() + d` overflow panics in `select` (e.g. `Some(Duration::MAX)`) and `poll` using `checked_add`, and saturated `FIONREAD` length conversions via `u32::try_from`.
- Rejected self-accept (`listen_sock == accept_sock`) and already-connected/listening target sockets in `try_pop_accept_into`, rejected `connect` / `connect_unix_path` on listening sockets, and truncated blocked-event telemetry strings to 128 characters.

## New Tests
- `crates/al-hle/tests/entry751_dstorage_d3dcompiler_winsock_fuzz_hardening.rs`:
  - `entry751_dstorage_1000_case_com_gdeflate_queue_fuzz_hardening`: targeted regressions (GDeflate 128 MiB pre-allocation bombs, non-canonical/boundary COM pointers, invalid `source_type`, inverted texture boxes) + 1,000 deterministic `SplitMix64` cases across GDeflate parsing/decoding and DirectStorage COM queue submission with zero COM leaks verified.
  - `entry751_d3dcompiler_1000_case_dxbc_reflect_strip_blob_fuzz_hardening`: targeted regressions (256-alias overlapping-chunk DXBC bomb, RD11 `cb_offset` header overlap, non-canonical COM pointers across all exports and reflection vtables) + 1,000 deterministic `SplitMix64` cases across DXBC parsing, MD5 verification, `D3DGetBlobPart`, `D3DStripShader`, and `D3DReflect` (`D3D12` and `D3D11`) with zero COM leaks verified.
  - `entry751_winsock_1000_case_sockaddr_io_dns_opts_fuzz_hardening`: targeted regressions (`Duration::MAX` select/poll, oversized UDP datagrams, UDP inbox cap, `setsockopt` size/entry caps, `AF_UNIX` path caps, self-accept, connect-on-listener, oversized DNS/service names) + 1,000 deterministic `SplitMix64` cases across `sockaddr` parsing, `sockaddr_un` round-trips, DNS jailing, and socket I/O/options.

## Files Changed
- `crates/al-hle/src/dstorage_com.rs`
- `crates/al-hle/src/d3dcompiler_com.rs`
- `crates/al-hle/src/winsock_sandbox.rs`
- `crates/al-hle/tests/entry751_dstorage_d3dcompiler_winsock_fuzz_hardening.rs`
- `docs/devlog/entries/0751_m13_harden_dstorage_d3dcompiler_winsock_fuzz.md`

## Verification
- `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry751_dstorage_d3dcompiler_winsock_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 0.03s).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry751_dstorage_d3dcompiler_winsock_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 0.05s).
  - `cargo test -p al-hle -j 2 --lib dstorage_com`: PASS (4 passed, 0 failed in 0.04s).
  - `cargo test -p al-hle -j 2 --lib d3dcompiler_com`: PASS (9 passed, 0 failed in 0.18s).
  - `cargo test -p al-hle -j 2 --lib winsock_sandbox`: PASS (10 passed, 0 failed in 0.11s).
- `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-751`: PASS.
- `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-751`: PASS.
