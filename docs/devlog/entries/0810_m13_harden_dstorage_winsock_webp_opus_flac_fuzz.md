# Entry #810: M13 Hardening Audit & 4x 1,000-Case Fuzz Harnesses for `dstorage_com`, `winsock_sandbox`, `wic_webp`/`wic_webp_vp8`, and `mfplat_opus`/`mfplat_opus_celt`/`mfplat_ogg_flac`

**Date:** 2026-12-24
**Branch:** `entry810-m13-harden-dstorage-winsock-webp-opus-flac-fuzz`
**Milestone:** M13 (defensive hardening across DirectStorage, offline Winsock2 sandbox, WebP VP8/VP8L/ANIM, and Opus/CELT/Ogg/FLAC decoders, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

32 bugs fixed across 7 modules:

1. **`crates/al-hle/src/dstorage_com.rs` (6 bugs fixed):**
   - Validated `num_tiles <= MAX_GDEFLATE_TILES`, `tile_size_idx == 0`, and `last_tile_size <= GDEFLATE_TILE_SIZE` inside `GDeflateStreamHeader::total_uncompressed_size` so directly constructed headers cannot bypass `parse()` bounds.
   - Enforced `MAX_DSTORAGE_STAGING_BUFFER_BYTES` (256 MiB) in `ds_factory_set_staging_size`.
   - Enforced live handle caps (`MAX_DSTORAGE_QUEUES = 256`, `MAX_DSTORAGE_STATUS_ARRAYS = 1,024`, `MAX_DSTORAGE_OPEN_FILES = 4,096`) in `CreateQueue`, `CreateStatusArray`, and `OpenFile`.
   - Capped `submitted_batches` at `MAX_DSTORAGE_SUBMITTED_BATCHES` (256) in `dispatch_queue_batch`, cleared `submitted_batches` and reset `in_flight` on queue `Close`/`Release`, and checked `q.closed` in the worker loop before running batches.
   - Validated status array index bounds in `ds_queue_enqueue_status` and `QueuedCommand::Status` so an out-of-bounds status index cannot silently swallow a pending queue error.
   - Split worker-thread shared state (`DStorageWorkerCtx`) out of `DStorageComBridge` so background queue workers no longer hold an `Arc<DStorageComBridge>` owning `AsyncWorkerPool`, eliminating `EDEADLK` self-join panics when a bridge is dropped while a worker is finishing a batch.

2. **`crates/al-hle/src/winsock_sandbox.rs` (5 bugs fixed):**
   - Enforced `MAX_SANDBOX_SOCKETS` in `WinsockSandbox::accept` before popping `accept_queue`, returning `Err(WSAEMFILE)` without dropping the queued client connection.
   - Validated that `accept_sock` is `SOCK_STREAM` and matches the listener address family in `try_pop_accept_into`.
   - Enforced `SOCK_DGRAM` and address-family matching (honoring `IPV6_V6ONLY = 0` dual-stack) in `sendto`, plus a `MAX_UDP_INBOX_BYTES` (4 MiB) per-socket byte cap alongside `MAX_UDP_INBOX_PACKETS`.
   - Enforced `MAX_POLL_FDS` (`MAX_SANDBOX_SOCKETS`) in `poll` and `select` with saturating ready-count arithmetic.
   - Closed any previously attached `rx_stream`/`tx_stream` pipes on `SOCK_STREAM` reconnect in `connect` and `connect_unix_path` so old pipes are never orphaned without EOF.

3. **`crates/al-hle/src/wic_webp.rs` (4 bugs fixed):**
   - Guarded `decode_vp8l_image_data` against zero dimensions, switched meta-prefix and Huffman group lookups to checked `.get()`, guarded `Vp8lBitReader::consume` and `reverse_bits` against oversized shift counts, and used saturating addition in `div_round_up`.
   - Added checked `width * height` and slice length validation in `unfilter_alpha`.
   - Added checked coordinate and slice bounds guards in `fill_rect_bgra` and `composite_anmf_frame`.
   - Capped RIFF chunks and `ANMF` sub-chunks at `MAX_WEBP_CHUNKS` (1,024), rejected duplicate image sub-chunks inside a single `ANMF`, and counted the animation working canvas allocation toward `WIC_MAX_DECODED_BYTES`.

4. **`crates/al-hle/src/wic_webp_vp8.rs` (4 bugs fixed):**
   - Initialized `BoolDecoder::overread_bytes` to `2usize.saturating_sub(data.len())` so empty or 1-byte token partitions are immediately tracked as overread.
   - Enforced `WIC_MAX_INPUT_BYTES`, rejected reserved VP8 bitstream versions (`version > 3`), and added periodic `mb_x` plus end-of-frame overread checks in `decode_vp8_yuv_internal` so truncated wide frames fail fast.
   - Added checked `base`/`step`/`plane.len()` bounds guards in `filter_edge_normal_mb`, `filter_edge_normal_sub`, and `filter_edge_simple`.
   - Guarded `yuv420_to_bgra` against zero dimensions and undersized Y/U/V planes.

5. **`crates/al-hle/src/mfplat_opus.rs` (4 bugs fixed):**
   - Widened `EcDec::end_window` to `u64` and rejected `bits > 32` in `EcDec::dec_bits` so 25..=32-bit tail reads never truncate prematurely.
   - Enforced `MAX_OPUS_PACKET_BYTES` (128 KiB) in `parse_packet_frames` to reject oversized Code-3 padding payloads in O(1).
   - Validated RFC 7845 Section 5.1.1 channel mapping bounds (`stream_count + coupled_count <= 255` and each entry `< stream_count + coupled_count` or `255`) in `parse_opus_head`.
   - Used saturating arithmetic (`told.saturating_add(17)`) in `OpusDecoder::decode_packet` when checking CELT redundancy bit availability.

6. **`crates/al-hle/src/mfplat_opus_celt.rs` (5 bugs fixed):**
   - Clamped shift exponents in `get_pulses` and `unquant_fine_energy` to eliminate shift-overflow panics.
   - Capped PVQ dynamic-programming table size at `262,144` entries (1 MiB max) in `decode_pulses`.
   - Clamped `n = n.min(x.len())` at entry to `quant_band` and required even `n` for recursive splitting.
   - Guarded the `decode_frame` dynalloc loop with `quanta > 0 && !ec.error` plus saturating updates, and guarded `width_all <= 0` in `compute_allocation`.
   - Sanitized comb-filter outputs with `is_finite()` + clamp before writing to `postfilter_mem` in `apply_postfilter_and_deemph`, and added input/output/stride/parity bounds guards in `mdct_backward`.

7. **`crates/al-hle/src/mfplat_ogg_flac.rs` (4 bugs fixed):**
   - Performed `Pcm16` upshifting (`src_bps < 16`) in `i64` before clamping in `ParsedFlac::encode_frame_bytes` to prevent `i32` left-shift overflow.
   - Enforced `channels <= 8` on Ogg Opus headers, clamped Vorbis/Theora timestamp and duration conversions to `i64::MAX`/`u64::MAX`, and used checked addition on Ogg-FLAC header length checks.
   - Enforced `MAX_FLAC_METADATA_BLOCKS` (1,024) in `parse_ogg_flac_stream`.
   - Guarded `ParsedFlac::seek_frame` and `OggStreamInfo::seek_cursor` against `sample_rate == 0`.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 8 integration tests (4 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses) in `crates/al-hle/tests/entry810_dstorage_winsock_webp_opus_flac_fuzz_hardening.rs`, plus 2 direct internal unit tests in `mfplat_opus.rs` and `mfplat_opus_celt.rs`:

- `entry810_dstorage_staging_cap_header_bounds_status_index_and_queue_close`
- `entry810_winsock_accept_cap_acceptex_family_sendto_checks_and_poll_cap`
- `entry810_webp_vp8_vp8l_chunk_cap_duplicate_anmf_and_vp8_overread_guards`
- `entry810_ogg_flac_upshift_zero_rate_and_opus_channel_cap_guards`
- `entry810_fuzz_1000_dstorage_gdeflate_and_queue_ops` (1,000/1,000 ok)
- `entry810_fuzz_1000_winsock_sockaddr_unix_and_socket_ops` (1,000/1,000 ok)
- `entry810_fuzz_1000_webp_riff_vp8l_vp8_anim_decoder` (1,000/1,000 ok)
- `entry810_fuzz_1000_opus_celt_ogg_flac_decoders` (1,000/1,000 ok)
- `mfplat_com::mfplat_opus::tests::entry810_opus_mapping_packet_cap_and_ec_dec_bits_hardening`
- `mfplat_com::mfplat_opus::celt::tests::entry810_celt_shift_pvq_cap_mdct_and_postfilter_nan_hardening`

## Verification

- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --test entry810_dstorage_winsock_webp_opus_flac_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry810_dstorage_winsock_webp_opus_flac_fuzz_hardening -j 2 -- --nocapture`: PASS (8/8).
  - `cargo test -p al-hle --lib -j 2 -- dstorage winsock webp opus ogg flac`: PASS (57/57, 1 ignored).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry810_dstorage_winsock_webp_opus_flac_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry810_dstorage_winsock_webp_opus_flac_fuzz_hardening -j 2 -- --nocapture`: PASS (8/8).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-810`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-810`: PASS.
