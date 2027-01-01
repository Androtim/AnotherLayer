# Entry #914: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-hle` GDI/GDI+/DirectWrite/Net/Sync and `al-shader` HLSL/DXBC/RDNA2

**Date:** 2027-01-01
**Branch:** `feat/entry914-m13-m15-gdi-dwrite-net-hlsl-rdna-hardening`
**Milestone:** M13 / M15 (defensive hardening across `al-hle` GDI, GDI+, DirectWrite, Async-IO, WinHTTP, Winsock, WebSocket, and Sync paths plus `al-shader` pure-Rust HLSL frontend, DXBC/SM5 container & bytecode decoder, and RDNA2 ISA decoder/lifter, backed by 11 regression and 5x 1,000-case 1 MiB stack fuzz tests)

## Summary

Audited and hardened live implementation files in `crates/al-hle/src/` and `crates/al-shader/src/`, fixing real non-canonical pointer dereferences, OOM allocation bombs, COM release aliasing, and UTF-8 slicing panics directly in `src/`:

1. **`crates/al-hle/src/win64_os_ext/gdi_framebuffer.rs` (Canonical user-space range checks in `parse_dib_info`):**
   - `parse_dib_info` previously only checked `< 0x10000` and missed the canonical 64-bit user-space upper bound (`0x0000_7FFF_FFFF_FFFF`) and checked byte-range end validation for headers, `BI_BITFIELDS` masks, and palette entries. Added `is_valid_guest_byte_range` with `checked_add` so non-canonical pointers (`0x0000_8000_0000_0000`, `0xDEAD_BEEF_DEAD_BEEF`, `usize::MAX`) return `None` safely instead of faulting.

2. **`crates/al-hle/src/win64_os_ext/gdiplus_vec.rs` (Canonical pointer/slice validation & finite float guards):**
   - Hardened `is_valid_ptr` and `is_valid_mut_ptr` with `[0x10000, 0x0000_7FFF_FFFF_FFFF]` bounds and `is_valid_slice_ptr<T>` range checks across UTF-16 string reads, polygon/polyline/bezier arrays, gradient preset stops, and matrix output buffers.
   - Added finite-value validation (`is_finite()`) for `GdipSetClipRect` and world-transform translate/rotate/scale entrypoints so `NaN`/`Inf` inputs return `GP_INVALID_PARAMETER` cleanly.

3. **`crates/al-hle/src/dwrite_com.rs` (DirectWrite COM release aliasing & double-free guard):**
   - Scoped the shared `&DWriteComObject` reference before `Box::from_raw` in `dw_release_impl` and gated teardown on `live_dwrite_objects().remove(...)` returning `true`, preventing concurrent double-free races and post-free dereferences.
   - Exported `live_dwrite_com_object_count()` for direct lifecycle verification.

4. **`crates/al-hle/src/win64_os_ext/winhttp_ext.rs` (Canonical pointer checks, `WinHttpCreateUrl` output check, and 64 MiB request body caps):**
   - Tightened `is_valid_guest_ptr` to enforce canonical 64-bit user-space bounds and `checked_add(size_of::<T>() - 1)`.
   - Added missing `is_valid_guest_ptr(pwsz_url)` validation in `create_url` before copying output UTF-16 units.
   - Added `MAX_REQUEST_BODY_BYTES` (`64 MiB`), `MAX_WINHTTP_HANDLES` (`4,096`), and `MAX_REQUEST_HEADER_BLOCKS` (`512`) so `u32::MAX` optional body or `WinHttpWriteData` chunks fail cleanly with `ERROR_INVALID_PARAMETER` instead of attempting 4 GiB allocations.

5. **`crates/al-shader/src/hlsl/preproc.rs` & `crates/al-shader/src/hlsl/parser.rs` (UTF-8 escape slicing panic fix & preprocessor/token caps):**
   - Fixed a real UTF-8 char-boundary panic in 4 string-literal scanning loops (`expand_macros_inner`, `parse_macro_call_args`, `substitute_fn_macro`, `has_unclosed_fn_macro_call`) where `\` followed by a multi-byte UTF-8 character advanced by 2 raw bytes instead of `1 + char::len_utf8()`.
   - Added `MAX_PP_SOURCE_BYTES` (`8 MiB`), `MAX_PP_COND_DEPTH` (`128`), `MAX_PP_MACROS` (`4,096`), and `MAX_HLSL_TOKENS` (`262,144`) so pathological preprocessor nesting, macro bombs, and giant token streams return clean `HlslCompileError` diagnostics.

6. **`crates/al-shader/src/rdna2.rs` (RDNA2 decode stream cap):**
   - Added `MAX_RDNA2_WORDS` (`262,144`) to `Rdna2Decoder::decode` so oversized machine-word buffers are rejected cleanly before allocation.

## New Regression & 5x 1,000-Case 1 MiB Stack Fuzz Suite

Added 11 integration tests (6 targeted adversarial regression tests + 5x 1,000-case deterministic fuzz harnesses running inside explicit `std::thread::Builder::new().stack_size(1024 * 1024)` threads with `RUST_MIN_STACK` unset):

- `crates/al-hle/tests/entry914_gdi_dwrite_net_sync_hardening_fuzz.rs`:
  - `gdi_dib_and_gdiplus_noncanonical_pointers_and_bounds_safe`
  - `dwrite_com_double_release_sfnt_malformed_and_glyph_bounds_safe`
  - `winhttp_async_io_winsock_and_sync_oom_and_pointer_guards`
  - `fuzz_gdi_gdiplus_dwrite_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_winhttp_websocket_winsock_sync_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-shader/tests/entry914_hlsl_dxbc_rdna_hardening_fuzz.rs`:
  - `hlsl_preproc_utf8_escape_nesting_and_parser_depth_safe`
  - `dxbc_sm5_rdat_rts0_psv0_bounds_and_malformed_inputs_safe`
  - `rdna2_decoder_lifter_and_cfg_truncated_and_cyclic_safe`
  - `fuzz_hlsl_frontend_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_dxbc_sm5_decoder_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_rdna2_decoder_and_lifter_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `unset RUST_MIN_STACK`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --lib --test "entry914*" -j 3`: PASS (1,368 unit + 5/5 Entry #914).
  - `cargo test -p al-shader --lib --test "entry914*" -j 3`: PASS (295 unit + 6/6 Entry #914).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-hle -p al-shader --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test "entry914*" -j 3`: PASS (5/5).
  - `cargo test -p al-shader --test "entry914*" -j 3`: PASS (6/6).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
