# Entry #794: M13 Hardening Audit & 4x 1,000-Case Fuzz Harnesses for `tls13`, `oleaut32_com`, `d3dcompiler_com`, and `vmem`

**Date:** 2026-12-24
**Branch:** `entry794-m13-harden-tls13-oleaut32-d3dcompiler-vmem-fuzz`
**Milestone:** M13 (defensive parser, COM/ABI, and virtual-memory hardening across `tls13.rs`, `oleaut32_com.rs`, `d3dcompiler_com.rs`, and `vmem.rs`, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

1. **`crates/al-hle/src/tls13.rs` (4 bugs fixed):**
   - Replaced unchecked `write_vec_u8` / `write_vec_u16` length casts in `encode_client_hello` with fallible `try_write_vec_u8` / `try_write_vec_u16`, and added upfront list caps in `build_client_hello` (`cipher_suites <= 256`, `key_share_groups <= 16`, `alpn_protocols <= 64`) so oversized client configs or cookies can no longer silently truncate 16-bit wire lengths.
   - Fixed `SchannelTlsBridge::initialize_step` latching `self.started = true` before `build_client_hello()?` succeeded, which previously wedged failed bridges into calling `process_incoming_bytes` on an uninitialized `Initial` client.
   - Fixed `Tls13Client::process_incoming` buffering trailing bytes into `RecordFramer` after entering `Tls13ClientState::Closed` (which eventually hit `BufferLimitExceeded`); closed clients now ignore trailing bytes immediately.
   - Rejected duplicate `[3]` (`0xA3`) X.509 extension wrapper blocks in `parse_x509_certificate` so hostile certificates cannot reset `ext_count` and bypass `MAX_X509_EXTENSIONS`.

2. **`crates/al-hle/src/oleaut32_com.rs` (5 bugs fixed):**
   - Removed the out-of-bounds `(psa as *const u8).sub(4)` read in `infer_safe_array_vartype` for untracked caller-allocated `SAFEARRAY` structs with `FADF_HAVEVARTYPE` (tracked arrays already read `rec.vt` directly without touching `psa - 4`).
   - Added a `MAX_SAFEARRAY_ELEMENT_BYTES` (64 KiB) element-size cap and `byte_off + cb_elements <= MAX_SAFEARRAY_BYTES` check in `compute_linear_index`, preventing huge out-of-bounds `copy_nonoverlapping` transfers on untracked `SAFEARRAY`s with hostile `cb_elements`.
   - Added `is_valid_variant_vartype` validation to `variant_clear_depth`, `clone_variant_value_depth`, and `variant_copy_depth` (including aliased `dest == src` copies) so invalid/corrupted `VARTYPE` tags return `DISP_E_BADVARTYPE` instead of `S_OK`.
   - Fixed `deref_variant_value` (`VT_BYREF | VT_BSTR`) returning `E_OUTOFMEMORY` instead of `E_INVALIDARG` for non-null invalid guest `BSTR` pointers.
   - Replaced the non-atomic `load` + `fetch_add` in `ComErrorInfo::add_ref` with a `compare_exchange_weak` loop saturating at `u32::MAX` to prevent refcount wraparound to `0`.

3. **`crates/al-hle/src/d3dcompiler_com.rs` (3 bugs fixed):**
   - Added sorted interval overlap detection in `parse_dxbc_view` so crafted DXBC containers with trailing slack space cannot hide overlapping chunk byte ranges underneath `cumulative_chunk_span`.
   - Hardened `parse_dxbc_reflection` to strictly validate `DXIL` chunks (`len >= 24`, `"DXIL"` magic at `[8..12]`, `program_size_dwords * 4 <= len`, and `8 + bitcode_offset + bitcode_size <= len`) instead of silently accepting truncated or malformed `DXIL` payloads.
   - Hardened `parse_rdef_chunk` to reject non-zero `creator_offset` values that point out of bounds or lack a bounded NUL terminator.

4. **`crates/al-hle/src/vmem.rs` (5 bugs fixed):**
   - Enforced `region.max_protect` (including W^X `PolicyViolation` accounting) in `virtual_alloc2_locked`'s `MEM_COMMIT` path so committing pages in a `SEC_RESERVE` read-only or executable file mapping view cannot escalate to `PAGE_READWRITE` or violate W^X.
   - Enforced `MAX_ACTIVE_REGIONS` and `MAX_VIRTUAL_ALLOC_BYTES` before mutating `state.regions` in `replace_placeholder_locked` so repeated placeholder splits cannot grow the region table past the cap.
   - Added a `MAX_VIRTUAL_ALLOC_BYTES` guard to `virtual_free_locked`'s `MEM_COALESCE_PLACEHOLDERS` path to block unbounded `PageEntry` vector allocations.
   - Rejected `VirtualFree(MEM_DECOMMIT)` on active heap slabs (`is_heap_slab`) and mapped file views (`mapping_backing.is_some()`).
   - Validated `unmap_view_of_file` flags (`(flags & !MEM_PRESERVE_PLACEHOLDER) == 0`) before removing `base_address` from `mapped_views`.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 11 tests (7 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses) in `crates/al-hle/tests/entry794_tls13_oleaut32_d3dcompiler_vmem_fuzz_hardening.rs`:

- `entry794_tls13_client_hello_length_bounds_and_bridge_retry`
- `entry794_tls13_closed_client_ignores_trailing_bytes_without_buffer_growth`
- `entry794_tls13_x509_rejects_duplicate_extensions_wrapper`
- `entry794_oleaut32_untracked_safearray_no_oob_prefix_or_huge_copy`
- `entry794_oleaut32_invalid_vartype_rejected_and_nested_depth_capped`
- `entry794_d3dcompiler_overlapping_chunks_and_malformed_dxil_rdef_rejected`
- `entry794_vmem_commit_max_protect_decommit_guards_and_unmap_flags`
- `entry794_fuzz_1000_tls13_records_handshake_x509` (1,000/1,000 ok; `record_ok=99, cert_ok=30, client_err=395`)
- `entry794_fuzz_1000_oleaut32_variant_safearray_bstr` (1,000/1,000 ok; `ok_ops=748, leaks=0`)
- `entry794_fuzz_1000_d3dcompiler_blob_reflect_strip_parts` (1,000/1,000 ok; `view_ok=360, reflect_ok=222, strip_ok=323`)
- `entry794_fuzz_1000_vmem_alloc_protect_query_free_remap` (1,000/1,000 ok; `ok_ops=671`)

## Verification

- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --test entry794_tls13_oleaut32_d3dcompiler_vmem_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry794_tls13_oleaut32_d3dcompiler_vmem_fuzz_hardening -j 2 -- --nocapture`: PASS (11/11, including 4,000/4,000 fuzz cases with 0 panics and 0 leaks).
  - `cargo test -p al-hle --lib -j 2 -- tls13 oleaut32 d3dcompiler vmem`: PASS (57/57).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo clippy -p al-hle --test entry794_tls13_oleaut32_d3dcompiler_vmem_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry794_tls13_oleaut32_d3dcompiler_vmem_fuzz_hardening -j 2 -- --nocapture`: PASS (11/11).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-794`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-794`: PASS.
