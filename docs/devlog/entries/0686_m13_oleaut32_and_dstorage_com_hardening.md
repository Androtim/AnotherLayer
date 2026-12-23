# Entry #686: M13 Hardening for OLE Automation and DirectStorage COM

## Summary

Audited and hardened the built-from-scratch OLE Automation (`crates/al-hle/src/oleaut32_com.rs`) and DirectStorage COM (`crates/al-hle/src/dstorage_com.rs`) modules for M13 and M15 Windows desktop and interactive application compatibility.

### OLE Automation (`crates/al-hle/src/oleaut32_com.rs`)

- **Full `VT_CY` (Currency) support:** Added exact signed 64-bit scaled-by-10,000 currency conversions across `VariantChangeType`, `VariantChangeTypeEx`, and `VariantCompare` using `i128` arithmetic, banker's rounding (half-to-even), and `DISP_E_OVERFLOW` guards. Added `parse_bstr_currency` and `format_currency` for decimal string round-trips, plus `VT_EMPTY -> VT_CY`, `VT_NULL -> VT_CY` (`DISP_E_TYPEMISMATCH`), and `VT_CY -> VT_BOOL` handling.
- **`SafeArray` header consistency and atomic destroy:**
  - Updated `safe_array_destroy` to perform existence check, lock check (`DISP_E_ARRAYISLOCKED`), and map removal atomically inside a single mutex lock scope.
  - Updated `safe_array_copy` to verify `hdr.cb_elements == new_rec.cb_elements` and compute the copied byte length with `checked_mul` against `MAX_SAFEARRAY_BYTES` before copying element data.
  - Updated `safe_array_get_lbound` and `safe_array_get_ubound` to reject `c_dims == 0` or `c_dims > MAX_SAFEARRAY_DIMS` with `E_INVALIDARG`.
  - Updated `compute_linear_index` to verify tracked `c_dims` and `cb_elements` match the `SAFEARRAY` header before computing offsets.
- **New unit and stress tests:**
  - `oleaut32_cy_currency_conversions_and_overflow`: covers `VT_EMPTY -> VT_CY`, exact `VT_BSTR -> VT_CY` parsing with banker's rounding at the 5th decimal place, `VT_CY -> VT_BSTR` formatting, `VT_CY -> VT_I4` banker's rounding, `VT_CY -> VT_BOOL`, `VariantCompare`, `VT_NULL` rejection, and overflow/underflow errors.
  - `oleaut32_bstr_safearray_edge_cases_and_bounds`: covers null `BSTR` operations, `SysAllocStringLen` with null input, overflowing `SysAllocStringLen`/`SysReAllocStringLen`, 3D `SafeArray` bounds and `GetElement`/`PutElement` checks, corrupt `cb_elements` rejection, lock/unlock refcounting underflow, and overflowing dimension products.
  - `oleaut32_fuzz_1000_malformed_variant_safearray_bstr_no_panics`: deterministic 1,000-iteration fuzz harness exercising `VariantInit`, `VariantClear`, `VariantCopyInd`, `VariantChangeType`, `VariantCompare`, `SysAllocStringByteLen`, and `SafeArray` bounds queries with malformed inputs, asserting zero panics and zero leaked tracked allocations.

### DirectStorage COM (`crates/al-hle/src/dstorage_com.rs`)

- **GDeflate tile-stream validation and stored-tile decoding:** Added `DSTORAGE_COMPRESSION_FORMAT_GDEFLATE`, `GDeflateStreamHeader`, and `decode_gdeflate_stream`. Parses and validates the 8-byte tile-stream header (`id == 0x04`, `magic == 0xFB`, tile count limits, tile size index, reserved bits), computes total uncompressed size with `checked_mul`/`checked_add` against `MAX_DSTORAGE_REQUEST_BYTES`, enforces expected output size matching, checks tile offset table bounds and monotonicity, decodes stored (uncompressed) single-tile and multi-tile batches, and returns `E_NOTIMPL` cleanly for valid 32-lane compressed tiles.
- **Pointer, capacity, and request validation:**
  - Replaced bare `is_null` checks with `is_valid_ptr` / `is_valid_mut_ptr` across `dstorage_get_factory_com` and COM vtable entrypoints to reject non-canonical high guest pointers.
  - Enforced `1..=DSTORAGE_MAX_QUEUE_CAPACITY` (8192) in `ds_factory_create_queue` and `1..=DSTORAGE_MAX_STATUS_ARRAY_CAPACITY` (65536) in `ds_factory_create_status_array` instead of clamping silently.
  - Updated `parse_queued_request` to validate memory source/destination address ranges with `checked_add` and `MAX_DSTORAGE_REQUEST_BYTES`, and buffer destination `offset.checked_add(size)`.
  - Updated `execute_dstorage_request` to check file `offset.checked_add(size)` using MSRV-1.80-compatible `map_or(true, ...)`, validate `uncompressed_size` mismatches, support `DSTORAGE_COMPRESSION_FORMAT_GDEFLATE`, and reject destination buffers smaller than the payload with `E_INVALIDARG`.
  - Enforced queue capacity bounds in `push_cmd_and_maybe_autosubmit` by flushing pending commands before appending when full (returning `Option<QueuedCommand>` to avoid cloning).
- **New unit and stress tests:**
  - `dstorage_validation_limits_memory_source_and_gdeflate_tiles`: verifies single-tile and multi-tile stored GDeflate decode, decompression size mismatch, corrupt magic, zero tiles, truncated offset table, oversized tile, non-monotonic offsets, compressed tile `E_NOTIMPL`, queue and status array capacity limits, memory-to-memory GDeflate queue execution, and oversized memory source rejection.
  - `dstorage_fuzz_1000_malformed_gdeflate_and_requests_no_panics`: deterministic 1,000-iteration fuzz harness over `decode_gdeflate_stream`, `parse_queued_request`, and `execute_dstorage_request` with malformed headers, offsets, flags, and sizes, asserting zero panics and zero leaked COM objects.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib oleaut32 -- --nocapture`: 12 passed, 0 failed (0.10s).
  - `cargo test -p al-hle --lib dstorage -- --nocapture`: 5 passed, 0 failed (0.07s).
  - `cargo test -p al-hle --lib -q`: 1124 passed, 0 failed, 1 ignored (11.94s).
- **Policy and devlog checks:** run via `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check` inside `/mnt/d/AnotherLayer-wt-686`.
