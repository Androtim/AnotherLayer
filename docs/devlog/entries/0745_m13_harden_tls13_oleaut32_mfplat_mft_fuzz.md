# Entry 0745: M13 Harden TLS 1.3, OLEAUT32 COM Marshaling, and Media Foundation MFT Pipeline + 3x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry745-m13-harden-tls13-oleaut32-mfplat-mft-fuzz`
**Milestone:** M13 (TLS 1.3, OLEAUT32 COM marshaling, and Media Foundation MFT hardening)

## Summary

Audited and hardened three security-critical parsers and COM/media layers in `crates/al-hle/src/`: `tls13.rs`, `oleaut32_com.rs`, and `mfplat_mft.rs`. Fixed non-canonical ASN.1 DER length/integer acceptance, unbounded X.509 certificate/chain/extension counts, duplicate or misplaced TLS 1.3 extensions, encrypted `ChangeCipherSpec` acceptance, non-canonical 64-bit guest pointer checks, unbounded recursive `SAFEARRAY(VT_VARIANT)`/`VARIANT(VT_ARRAY)` graph cycles, tampered `SAFEARRAY` header over-reads, PCM resampler memory-amplification bombs, AAC/MP3/FLAC zero-advance loops, Vorbis pending-header leaks, and unchecked `expect`/`unreachable` sites in MFT dispatch. Added three deterministic 1,000-case `SplitMix64` fuzz harnesses (3,000 total structured and mutated cases) in `crates/al-hle/tests/entry745_tls13_oleaut32_mfplat_mft_fuzz_hardening.rs` with zero external crates.

## Key Hardening Fixes

### TLS 1.3 & X.509 (`crates/al-hle/src/tls13.rs`)
- Enforced canonical ASN.1 DER length encoding in `DerReader::read_length` (rejecting non-minimal long-form lengths and leading `0x00` octets) and canonical positive integer encoding in `parse_der_small_uint` and `parse_spki`.
- Added strict size and count caps: `MAX_X509_CERT_LEN` (64 KiB), `MAX_CERT_CHAIN_LEN` (32), `MAX_X509_EXTENSIONS` (128), `MAX_X509_SAN_ENTRIES` (256), `MAX_TLS_EXTENSIONS` (64), and `MAX_RSA_EXPONENT_BYTES` (64), plus RSASSA-PSS `saltLength` cap (512 bytes).
- Hardened `parse_spki`, `parse_x509_sig_alg`, `parse_basic_constraints`, and `parse_x509_certificate` to reject trailing bytes, invalid critical flags, duplicate SAN/BasicConstraints extensions, and invalid/even/small RSA public exponents.
- Hardened TLS 1.3 handshake and record parsing to reject duplicate extensions in `ServerHello`/`EncryptedExtensions`/`CertificateEntry`/`NewSessionTicket`, reject `COOKIE` outside `HelloRetryRequest` and empty cookies/ALPN entries, reject invalid alert levels outside `{1, 2}`, reject encrypted `ChangeCipherSpec`, reject coalesced handshake bytes spanning `HelloRetryRequest` or `KeyUpdate` key changes, and validate `ClientHello` config bounds before encoding.

### OLEAUT32 COM Marshaling (`crates/al-hle/src/oleaut32_com.rs`)
- Hardened `is_valid_guest_ptr` and `is_valid_guest_mut_ptr` with an upper canonical user-mode bound (`MAX_VALID_GUEST_PTR = 0x0000_7FFF_FFFF_FFFF` on 64-bit) so non-canonical and sentinel addresses are rejected before dereference.
- Rejected non-null invalid pointers in `sys_alloc_string_len`, `sys_alloc_string_byte_len`, and `sys_realloc_string_len`.
- Added `MAX_VARIANT_NEST_DEPTH` (16) recursion limits across `safe_array_copy`, `safe_array_destroy`, `cleanup_safe_array_elements`, `variant_clear`, `clone_variant_value`, and `variant_copy` to prevent stack overflow on cyclic or deeply nested `SAFEARRAY(VT_VARIANT)`/`VARIANT(VT_ARRAY)` graphs.
- Hardened `safe_array_create_ex`, `safe_array_copy`, `safe_array_get_lbound`/`ubound`, and `safe_array_redim` to validate individual dimension bounds (preventing zero-element sibling dimensions from masking `u32::MAX` bounds) and verify header consistency against tracked `SafeArrayRecord` metadata before reading element buffers.
- Hardened `ComErrorInfo::from_create_ptr`, `add_ref` (saturating), and `release` (CAS loop with magic zeroing on free), plus non-finite float rejection in `parse_bstr_bool` and `ExactNum::to_currency`.

### Media Foundation MFT Pipeline (`crates/al-hle/src/mfplat_mft.rs`)
- Added checked output-size caps (`MF_MAX_BUFFER_BYTES`) and zero-channel/zero-rate guards in `remix_channels_f32`, `resample_linear_f32`, and `convert_pcm_bytes` to stop extreme sample-rate upsampling (e.g. 1 Hz to 384 kHz) from triggering OOM panics.
- Hardened `decode_aac_mft_packet` (rejecting `frame_length <= header_bytes` and capping decoded sample accumulation), `decode_mp3_bytes_to_pcm` (requiring `frame_bytes >= 4` and `sample_rate > 0` with sample cap), `decode_flac_bytes_to_pcm` (validating `1..=32` bits per sample, rejecting `consumed == 0`, and capping decoded bytes), and `decode_vorbis_mft_packet` (clearing `pending_headers` before parsing so malformed headers cannot leak unboundedly).
- Hardened `VideoProcessorFormat::from_media_type`, per-sample `VideoProcessor` attribute overrides in `mf_mft_process_input_impl`, and `extract_sample_bytes_and_attrs` with `16384x16384` dimension caps, `MF_MAX_BUFFER_BYTES` frame-size checks, and `i32::MIN` stride/pitch guards.
- Fixed `SetOutputType(0, NULL, 0)` to clear `opus_out`, guarded Opus zero-channel division, validated all four output pointers before writing in `mf_mft_get_stream_limits_impl`, checked `com_vtable_slot` before calling `AddBuffer`, and replaced all 28 `.expect(...)` calls and 1 `unreachable!` in `mfplat_mft.rs` with clean HRESULT returns.

## New Tests
- `crates/al-hle/tests/entry745_tls13_oleaut32_mfplat_mft_fuzz_hardening.rs`:
  - `entry745_tls13_1000_case_protocol_x509_fuzz_hardening`: targeted regressions + 1,000 deterministic `SplitMix64` cases across `RecordFramer`, `Tls13Client`, `SchannelTlsBridge`, `RecordCipher`, X.509/SPKI DER parsing, DER ECDSA signatures, RFC 6125 DNS matching, and HKDF-Expand-Label.
  - `entry745_oleaut32_1000_case_com_marshaling_fuzz_hardening`: targeted regressions (non-canonical pointers, cyclic & depth-20 nested `SAFEARRAY(VT_VARIANT)`, tampered bounds, `NaN`/`inf` booleans) + 1,000 deterministic `SplitMix64` cases across BSTR, multi-dimensional SAFEARRAY, VARIANT conversions/comparisons/`VT_BYREF`, and OLE Automation DATE/TIME with zero leaks verified.
  - `entry745_mfplat_mft_1000_case_pipeline_fuzz_hardening`: targeted regressions (PCM 1 Hz to 384 kHz OOM bomb, VideoProcessor oversized dimensions and `i32::MIN` stride, Opus output-type clearing, Vorbis malformed header reset, non-canonical `MFTEnumEx`/`MFTEnum` pointers) + 1,000 deterministic `SplitMix64` cases across `MFTEnumEx`, all built-in MFTs, and `IMFSinkWriter`.

## Files Changed
- `crates/al-hle/src/tls13.rs`
- `crates/al-hle/src/oleaut32_com.rs`
- `crates/al-hle/src/mfplat_mft.rs`
- `crates/al-hle/tests/entry745_tls13_oleaut32_mfplat_mft_fuzz_hardening.rs`
- `docs/devlog/entries/0745_m13_harden_tls13_oleaut32_mfplat_mft_fuzz.md`

## Verification
- `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry745_tls13_oleaut32_mfplat_mft_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 1.41s).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry745_tls13_oleaut32_mfplat_mft_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 1.51s).
  - `cargo test -p al-hle -j 2 --lib tls13`: PASS (15 passed, 0 failed in 1.10s).
  - `cargo test -p al-hle -j 2 --lib oleaut32_com`: PASS (9 passed, 0 failed in 0.03s).
  - `cargo test -p al-hle -j 2 --lib mfplat_mft`: PASS (12 passed, 0 failed in 0.99s).
- `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-745`: PASS.
- `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-745`: PASS.
