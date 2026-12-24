# Entry #824: M13 Hardening Audit & 4x 1,000-Case Fuzz Harnesses for `al-loader` (`lib.rs`, `resources.rs`, `resource_decoders.rs`, `pdata_isa.rs`, and `debug_exports.rs`)

**Date:** 2026-12-24
**Branch:** `entry824-m13-harden-al-loader-pe-rsrc-pdata-exports-fuzz`
**Milestone:** M13 (defensive security and stability hardening across PE64 headers/sections/imports, `.rsrc` resource trees, classic Win32 resource decoders, `.pdata`/`.xdata` unwind chains and x64 ISA decoding, and export/debug/CodeView directories, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

16 hardening fixes landed across 5 `al-loader` modules:

1. **`crates/al-loader/src/lib.rs` (4 fixes):**
   - Added `MAX_PE_SECTIONS` (1,024) in `Pe64Image::parse` to reject section-table bombs well above the Windows PE loader limit while preventing `O(N^2)` work on 65,535-section headers.
   - Replaced the `O(N^2)` double loop in `Pe64Image::overlapping_sections` with an `O(N log N)` sorted sweep-line bounded at `MAX_OVERLAPPING_SECTION_PAIRS` (4,096).
   - Rejected sections whose virtual ranges overlap the mapped PE headers (`va_start < hdr_copy`) in `Pe64Image::map_image_buffer`.
   - Rejected empty import DLL names in `parse_imports` and empty imported symbol names in `parse_thunk_table64`.

2. **`crates/al-loader/src/resources.rs` (4 fixes):**
   - Counted XML comments, CDATA sections, processing instructions, and declarations against `MAX_MANIFEST_XML_TAGS` in `parse_manifest_info` to block construct-flooding DoS.
   - Rejected unquoted `<` characters inside XML tags in `find_tag_close`.
   - Rejected empty (`len_units == 0`) and interior-NUL UTF-16LE directory name strings in `read_dir_string_u16`.
   - Rejected interior NUL bytes in `extract_manifest_utf8_with_backing` for consistency with `parse_manifest_info` and `decode_manifest_text`.

3. **`crates/al-loader/src/resource_decoders.rs` (3 fixes):**
   - Validated PNG `IHDR` dimensions against `MAX_BITMAP_WIDTH` / `MAX_BITMAP_HEIGHT` and enforced valid PNG `(color_type, bit_depth)` pairs, plus rejected DIB `i32::MIN` height and oversized DIB dimensions in `parse_icon_image_info`.
   - Counted XML comments, CDATA sections, processing instructions, and declarations against `MAX_MANIFEST_XML_TAGS` in `decode_manifest_xml`.
   - Fixed `extract_decoded_manifest` and `extract_decoded_manifest_in_pe` to read the exact selected `ResourceEntry` via `read_resource_data` / `read_resource_data_in_pe` instead of re-querying `find_resource_data` (avoiding `LANG_NEUTRAL` fallback mismatches).

4. **`crates/al-loader/src/pdata_isa.rs` (3 fixes):**
   - Enforced `rf.end_rva >= rf.begin_rva` on the initial `RuntimeFunction` passed to `resolve_unwind_info` and `resolve_unwind_chain`.
   - Hardened `scan_pdata_amd_isa` with `clamped_end_rva.saturating_sub(begin_rva)` and clamped `scan_x64_code_range` slice stepping to `code.len() - offset`.
   - Added explicit `relay_end <= mapped_image.len()` bounds validation in `rewrite_amd_isa_in_mapped_image` and checked `u32::try_from(cand)` in `find_nearby_slack_7b`.

5. **`crates/al-loader/src/debug_exports.rs` (2 fixes):**
   - Rejected leading or trailing dots in forwarder DLL components (e.g. `..Foo`, `kernel32..Sleep`) in `parse_forwarder_string`.
   - Rejected empty exported symbol names in `AddressOfNames` during `parse_export_directory_with_backing`.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 9 integration tests (5 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses, 4,000+ adversarial cases with zero panics) in `crates/al-loader/tests/entry824_loader_pe_rsrc_pdata_exports_fuzz_hardening.rs`:

- `entry824_pe64_section_cap_header_overlap_empty_imports_and_sweep_overlaps`
- `entry824_rsrc_cycles_depth_empty_or_nul_names_and_manifest_construct_cap`
- `entry824_resource_decoders_icon_png_dib_manifest_construct_cap_and_trees`
- `entry824_pdata_inverted_rf_cyclic_xdata_oob_unwind_and_isa_decoder`
- `entry824_debug_exports_empty_sym_dotted_forwarder_cycles_and_codeview`
- `entry824_fuzz_1000_pe64_headers_sections_and_imports` (1,000/1,000 ok)
- `entry824_fuzz_1000_rsrc_trees_and_resource_decoders` (1,000/1,000 ok)
- `entry824_fuzz_1000_pdata_xdata_and_x64_isa_decoder` (1,000/1,000 ok)
- `entry824_fuzz_1000_debug_exports_forwarders_and_codeview` (1,000/1,000 ok)

## Verification

- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-loader --test entry824_loader_pe_rsrc_pdata_exports_fuzz_hardening --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-loader --test entry824_loader_pe_rsrc_pdata_exports_fuzz_hardening -j 4 -- --nocapture`: PASS (9/9).
  - `cargo test -p al-loader --lib -j 4`: PASS (72/72).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-loader --test entry824_loader_pe_rsrc_pdata_exports_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-loader --test entry824_loader_pe_rsrc_pdata_exports_fuzz_hardening -j 2 -- --nocapture`: PASS (9/9).
  - `cargo test -p al-loader --lib -j 2`: PASS (72/72).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-824`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-824`: PASS.
