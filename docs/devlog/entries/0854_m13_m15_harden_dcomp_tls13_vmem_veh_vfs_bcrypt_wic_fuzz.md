# Entry #854: M13/M15 Deep Subsystem Hardening & 4x 1,000-Case Fuzz Harnesses for `dcomp_com`, `tls13`, `vmem`, `veh`, `vfs`, `async_io`, `bcrypt_crypt32`, and `wic_ico_tiff`

**Date:** 2027-01-01
**Branch:** `entry854-m13-m15-harden-dcomp-tls13-vmem-veh-vfs-bcrypt-wic-fuzz`
**Milestone:** M13 / M15 (deep defensive hardening of 21 confirmed bugs across 8 `al-hle` subsystems, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

1. **`crates/al-hle/src/dcomp_com.rs` (4 bugs fixed):**
   - Fixed a use-after-free in `DcompDeviceState::commit()` by filtering bindings to `vis.content_is_addrefed_swapchain && vis.content_ptr != 0`, calling `addref_com_raw` while holding `self.inner.lock()`, and calling `release_com_raw` right after `D3D12ComBridge::bind_swapchain_hwnd`.
   - Expanded `VTBL_DCOMP_GENERIC` from 3 slots to 32 slots padded with `ok()` stubs so calls at vtable slots 3..31 on surfaces, transforms, clips, animations, and effect factories never read out of bounds.
   - Added `Drop for DcompPayload` and `prune_dead_visuals_locked` (tracking `com_alive` on `DcompVisualState`) so releasing `Target` and `Visual` COM objects removes dead targets and unreachable visuals from `inner.targets` / `inner.visuals` (releasing any retained swapchains outside the lock) instead of leaking until `E_OUTOFMEMORY`.
   - Pinned saturated COM refcounts (`u32::MAX`) in `release_impl` so releasing a saturated object never decrements to `0` and frees it, and guarded `cur == 0` in `saturating_add_ref` so zero-refcount objects are never resurrected.

2. **`crates/al-hle/src/vmem.rs` (5 bugs fixed):**
   - Replaced `slab.data.clear()` / `slab.free_blocks.clear()` in `heap_free_locked` with `Vec::new()` / `BTreeMap::new()` to actually release backing host RAM when secondary slabs empty, and reused dead `slab.size == 0` slots in `heap_alloc_locked`.
   - Hardened `create_file_mapping2` to deduplicate and sum unique `Arc<Mutex<Vec<u8>>>` backing buffers across both `guard.file_mappings` and live `guard.regions` (`mapping_backing`) by `Arc::as_ptr` when enforcing `MAX_TOTAL_FILE_MAPPING_BYTES` (1 GiB).
   - Updated `write_guest_bytes_fault_aware` and `read_guest_bytes_fault_aware` to check `region.pages` protections (`PAGE_READONLY`, `PAGE_NOACCESS`, one-shot `PAGE_GUARD`) before accessing heap slabs, and to return `GuestMemoryFault::AccessViolation` on cross-allocation or unallocated heap-slab accesses instead of falling through to `region.page_data`.
   - Fixed `heap_realloc` with `HEAP_ZERO_MEMORY` to zero `[old_requested_len .. bytes.min(aligned_new)]` in both same-size shrink-then-grow and in-place extension paths so stale tail bytes are never exposed.
   - Validated 64 KiB `GUEST_ALLOC_GRANULARITY` alignment for non-zero `base_address` at the top of `map_view_of_file3`.

3. **`crates/al-hle/src/veh.rs` (1 bug fixed):**
   - Snapshotted `initially_noncontinuable = (record.exception_flags & EXCEPTION_NONCONTINUABLE) != 0` before running VEH callbacks so a handler cannot bypass `NoncontinuableViolation` by clearing `EXCEPTION_NONCONTINUABLE` on `ptrs.record.exception_flags`.

4. **`crates/al-hle/src/async_io.rs` (1 bug fixed):**
   - Eliminated a concurrency race in `read_file_overlapped` where `req` was inserted into `self.requests` before incrementing `self.active_requests` and checking `work_queue` shutdown/capacity. Both `self.requests` and `self.work_queue` are now checked in a consistent lock order before incrementing `active_requests`, inserting `req`, and enqueueing the task, preventing `active_requests` underflow to `usize::MAX` and spurious completions.

5. **`crates/al-hle/src/vfs.rs` (2 bugs fixed):**
   - Hardened `enumerate_host_dir_entries` via `enumerate_host_dir_entries_in_sandbox` to clamp `".."` metadata to `dir_meta` at `host_root`, verify `canon_dir.starts_with(&canon_root)`, skip symlink children whose canonical targets escape `host_root`, and bound enumerated children.
   - Added explicit caps `MAX_VFS_OPEN_HANDLES` (4,096), `MAX_VFS_FIND_HANDLES` (1,024), and `MAX_VFS_FIND_ENTRIES` (65,536) returning `ErrorKind::PolicyViolation`, and guarded handle ID allocation against `0`, `u64::MAX`, and existing keys.

6. **`crates/al-hle/src/bcrypt_crypt32.rs` (2 bugs fixed):**
   - Rejected ASN.1 high-tag-number form (`(tag & 0x1F) == 0x1F`) in `parse_der_tlv` instead of misreading the second tag octet as a length byte.
   - Hardened `ParsedX509Cert::parse` to require `cert_seq.rest.is_empty()`, `ver <= 2`, non-empty serial numbers, strict validity date parsing (`?` instead of `.unwrap_or(0)`) with `na_tlv.rest.is_empty()`, and valid `SubjectPublicKeyInfo` (`SEQUENCE`, algorithm OID, and `BIT STRING` with `unused_bits <= 7` and `!(rest.is_empty() && unused_bits != 0)`), plus matching empty-key `unused_bits` validation in `encode_spki_der`.

7. **`crates/al-hle/src/tls13.rs` (5 bugs fixed):**
   - Fixed `SchannelTlsBridge::initialize_step` to return `Err(Tls13Error::PeerAlert(AlertLevel::Warning, AlertDescription::CloseNotify))` instead of looping on `Ok(ContinueNeeded)` if the peer sends `close_notify` during handshake.
   - Fixed `Tls13Client::process_incoming` to clear `self.framer.buf` and break unconditionally whenever `out.close_notify_received` is true (RFC 8446 Section 6.1), preserving decrypted `app_data` received in the same batch ahead of trailing bytes.
   - Verified any `ALPN` protocol returned in `EncryptedExtensions` against `self.config.alpn_protocols`, rejecting unsolicited or unoffered values with `Tls13Error::IllegalParameter`.
   - Added bounded counters `MAX_CONSECUTIVE_KEY_UPDATES` (32, reset on `ApplicationData`) and `MAX_HANDSHAKE_CCS_RECORDS` (4) to block `KeyUpdate(1)` and `ChangeCipherSpec` flood DoS.
   - Added fallible `try_frame_plaintext_record` returning `Err(Tls13Error::RecordOverflow)` for payloads exceeding `u16::MAX` and guarded `frame_plaintext_record` so it never silently truncates 16-bit lengths.

8. **`crates/al-hle/src/wic_ico_tiff.rs` (1 bug fixed):**
   - Rejected duplicate TIFF IFD tags within the same IFD (`BTreeSet<u16>` returning `WINCODEC_ERR_BADHEADER`) and added a per-IFD cumulative array-value budget (`262_144` elements) to block CPU and allocation-churn DoS.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 12 integration tests (8 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses) in `crates/al-hle/tests/entry854_dcomp_tls13_vmem_veh_vfs_bcrypt_wic_fuzz_hardening.rs` plus 4 targeted unit tests in `dcomp_com.rs` and `tls13.rs`:

- `entry854_dcomp_commit_skips_non_swapchain_generic_vtable_padded_and_release_reclaims_slots`
- `dcomp_com::tests::entry854_refcount_saturation_pins_and_zero_does_not_resurrect`
- `entry854_vmem_slab_reuse_mapping_budget_guard_wx_realloc_zero_and_map_alignment`
- `entry854_veh_noncontinuable_cannot_be_cleared_by_handler`
- `entry854_async_io_concurrent_read_cancel_close_never_underflows_active_requests`
- `entry854_vfs_enumerate_sandbox_clamps_dotdot_skips_escape_symlinks_and_caps_handles`
- `entry854_bcrypt_high_tag_der_and_strict_x509_validation`
- `entry854_tls13_bridge_close_notify_ccs_flood_and_frame_plaintext_overflow`
- `tls13::tests::entry854_trailing_bytes_after_close_notify_preserve_app_data`
- `tls13::tests::entry854_unsolicited_and_unoffered_alpn_rejected`
- `tls13::tests::entry854_key_update_flood_rejected_and_app_data_resets_counter`
- `entry854_tiff_duplicate_ifd_tag_dos_rejected`
- `fuzz_1000_vfs_sandbox_traversal_and_async_io` (1,000 cases)
- `fuzz_1000_tls13_and_bcrypt_crypt32` (1,000 cases)
- `fuzz_1000_vmem_veh_and_dcomp_com` (1,000 cases)
- `fuzz_1000_wic_jpeg_ico_tiff_adversarial_bitstreams` (1,000 cases, including `wic_jpeg`)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot3`, `-j 3`):**
  - `cargo clippy -p al-hle --lib --tests -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry854_dcomp_tls13_vmem_veh_vfs_bcrypt_wic_fuzz_hardening --test entry786_bcrypt_wic_avi_adpcm_vfs_fuzz_hardening --test entry788_dcomp_asyncio_dsound_demux_veh_fuzz_hardening --test entry794_tls13_oleaut32_d3dcompiler_vmem_fuzz_hardening -j 3`: PASS (12/12 + 10/10 + 9/9 + 11/11).
  - `cargo test -p al-hle --lib -j 3 -- dcomp_com:: vmem:: veh:: async_io:: vfs:: bcrypt_crypt32:: tls13:: wic_ico_tiff:: wic_jpeg::`: PASS (64/64).
- **WSL Linux (`/home/androtim/al-cache/target-wsl-slot3`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry854_dcomp_tls13_vmem_veh_vfs_bcrypt_wic_fuzz_hardening --test entry786_bcrypt_wic_avi_adpcm_vfs_fuzz_hardening --test entry788_dcomp_asyncio_dsound_demux_veh_fuzz_hardening --test entry794_tls13_oleaut32_d3dcompiler_vmem_fuzz_hardening -j 3`: PASS (12/12 + 10/10 + 9/9 + 11/11).
  - `cargo test -p al-hle --lib -j 3 -- dcomp_com:: vmem:: veh:: async_io:: vfs:: bcrypt_crypt32:: tls13:: wic_ico_tiff:: wic_jpeg::`: PASS (64/64).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-854`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-854`: PASS.
