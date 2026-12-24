# Entry #850: M13/M15 Deep Security/Bounds/UB Hardening & 4x 1,000-Case Fuzz Harnesses for `al-runtime`

**Date:** 2026-12-24
**Branch:** `entry850-m13-m15-harden-al-runtime-pe-seh-tls-binder-plugins-fuzz`
**Milestone:** M13/M15 (deep security, bounds, overflow, cycle-detection, unwind-table corruption, TLS slot exhaustion, plugin-sandbox, and error-handling audit across `al-runtime`, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

Hardening fixes landed across 11 `crates/al-runtime/src/` modules (keeping `linux64_exec.rs`, `bin/al-run.rs`, and `external_exec.rs` strictly untouched):

1. **`crates/al-runtime/src/binder.rs`:**
   - Guarded `bind_and_prepare_pe64` against static TLS OOM DoS by rejecting `plan.total_slot_bytes() > MAX_STATIC_TLS_SLOT_BYTES` (64 MiB) before calling `TlsSlotManager::allocate_thread_slot()`.
   - Added `MAX_STATIC_TLS_THREAD_SLOTS` (4,096), `PerThreadStaticTls::try_ensure_current_thread_slot`, and `PerThreadStaticTls::release_current_thread_slot` to bound concurrent thread TLS slot growth and allow clean release.
   - Fixed unaligned `u16` pointer UB in `win64_abi_mem::read_utf16_str` (`ptr::read_unaligned`) and `win64_abi_mem::write_utf16_str_nul` (byte-wise LE writes).
   - Eliminated Stacked/Tree Borrows aliasing UB in `write_win32_find_data_a` and `write_win32_find_data_w` by writing `cFileName` directly into the live `buf[44..]` slice instead of through a separate raw pointer.
   - Fixed unaligned volatile load UB in `WaitOnAddress` by checking natural alignment (`((addr as usize) & (dst.len() - 1)) == 0`) before typed `read_volatile` and falling back to byte-wise `read_volatile` on unaligned guest pointers.
   - Hardened `CreateDXGIFactory*`, `D3D12Serialize*RootSignature`, `D3D12CreateDevice*`, `XAudio2Create`, and `GameInputCreate` to verify `is_canonical_user_range` before allocating COM objects so non-canonical high pointers cannot leak COM objects.
   - Bounded `ReadFile` buffer requests at 16 MiB with upfront canonical pointer checks, and capped `RuntimeEnv::pinned_pdata` at `MAX_BOUND_IMPORT_SYMBOLS` (65,536).

2. **`crates/al-runtime/src/mapper.rs`:**
   - Added `MAX_THUNK_ARENA_SIZE` (64 MiB) and rejected oversized `ExecutableThunkArena::new` requests before `align_up_page`, preventing `align_up_page(usize::MAX)` from passing a bogus multi-exabyte size to `VirtualAlloc`/`mmap`. Used `checked_add` for thunk cursor alignment in `emit_stub`.
   - Added `addr_usize.checked_add(aligned_size)` overflow check to Windows `os_vm::alloc_rw_at` (matching Linux).
   - Validated `va_start <= image_size` and `va_start.checked_add(mapped_span)` for all PE sections including zero-raw-data `.bss` sections in `MappedPe64Image::map_from_pe`.
   - Hardened `MappedPe64Image::writable_section_mut_slice` after `finalize_wx_protections` to compute the effective final protection of every 4 KiB page overlapped by the requested range (headers RO, then sections in order), blocking writes to any page whose effective protection was overridden to `ReadOnly` or `ExecuteRead`.

3. **`crates/al-runtime/src/guest_tls.rs`:**
   - Replaced unchecked additions and `next_multiple_of` in `build_tls_dll` with `checked_add` and `checked_next_multiple_of`, and verified `template_data.len() <= total_slot_bytes`.
   - Sanitized PE TLS `Characteristics` alignment bits to valid values (`0..=0x00E0_0000`, max 8192-byte alignment).
   - Bounded `write_unique_temp_dll` collision retries to 4,096 attempts to prevent an infinite loop on persistent `AlreadyExists` errors.

4. **`crates/al-runtime/src/seh.rs`, `seh_dispatch.rs`, and `seh_unwind_ex.rs`:**
   - Added `base_address.checked_add(u64::from(rf.unwind_info_rva & !1))` overflow filtering, `MAX_SEH_TABLE_ENTRIES` (4,000,000) cap, `(begin_address, end_address, unwind_info_address)` sorting (preventing narrower duplicate-begin entries from shadowing wider ones), and exact deduplication in `SehUnwindTable::register`.
   - Made `SehDispatcher::rtl_virtual_unwind` consistently clear output pointers if writing `handler_data_out` fails.
   - Added upfront first-and-last entry probing in `CScopeTable::read_from_guest` before allocating `vec![0u8; byte_len]` so corrupt large counts targeting unmapped/truncated memory fail with zero heap allocation spike.

5. **`crates/al-runtime/src/plugin_loader.rs`:**
   - Hardened `PluginRegistry::load_discovered_internal` against crafted `DiscoveredPlugin` values and TOCTOU swaps by enforcing `policy.allowed_capabilities`, non-NUL/non-traversal paths, `symlink_metadata` regular-file/non-symlink/size checks, canonical parent containment under `plugin_dir`, and post-read byte-length caps before SHA-256 verification and `DynamicLibrary::open`.
   - Hardened `inspect_plugin_subdir` to reject NUL bytes and `Component::Prefix` / `Component::RootDir` / `Component::ParentDir` (blocking Windows drive-relative paths like `C:evil.dll`) and to re-check `manifest_bytes.len() <= MAX_PLUGIN_MANIFEST_BYTES` after `fs::read`.

6. **`crates/al-runtime/src/module_lifecycle.rs` & `export_forwarder.rs`:**
   - Rejected `spec.base_addr == 0` with `ModuleLifecycleError::InvalidHandle`, added `MAX_MODULE_IMPORT_DEPTH` (128) recursion guard with clean rollback, and unified `Default` / `new()` to start `next_attach_seq` at `1`.
   - Guarded `find_guest_module` against matching empty-named `GuestModuleExportRecord` entries when `dll_name` normalizes to an empty basename (e.g. `"\\"` or `"/"`).

7. **`crates/al-runtime/src/diagnostics.rs` & `pe64_boot.rs`:**
   - Fixed multi-delimiter secret leakage in `redact_secret_assignments` so secrets separated by `\n`, `\t`, `\r`, `&`, or `;` are redacted alongside space-separated tokens.
   - Tightened `validate_cli_path` (`raw.trim_start().starts_with('-')`) and `validate_plugin_id_arg` (rejecting `"."` and `':'`).
   - Escaped remaining ASCII control characters as `\uXXXX` in `pe64_boot::escape_json`.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 7 integration tests (3 targeted regression suites + 4x 1,000-case deterministic fuzz harnesses, 4,000+ adversarial cases with zero panics) in `crates/al-runtime/tests/entry850_runtime_pe_seh_tls_binder_plugins_fuzz_hardening.rs`, plus 2 targeted Windows x64 unit tests in `guest_tls.rs` and `binder.rs`:

- `regression_seh_table_overflow_dedup_and_scope_probe`
- `regression_pe64_mapper_binder_forwarder_lifecycle_hardening`
- `regression_tls_slots_plugin_loader_and_diagnostics_hardening`
- `fuzz_1000_seh_unwind_and_dispatch_tables` (1,000/1,000 ok)
- `fuzz_1000_pe64_mapper_binder_forwarder_lifecycle` (1,000/1,000 ok)
- `fuzz_1000_guest_tls_and_plugin_host_loader` (1,000/1,000 ok)
- `fuzz_1000_diagnostics_and_frame_pacer` (1,000/1,000 ok)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot6`):**
  - `cargo clippy -p al-runtime --lib --tests -j 6 -- -D warnings`: PASS.
  - `cargo test -p al-runtime --test entry850_runtime_pe_seh_tls_binder_plugins_fuzz_hardening -j 6 -- --nocapture`: PASS (7/7).
  - `cargo test -p al-runtime -j 6`: PASS (72 lib + all integration tests passed, 0 failed, 1 ignored).
- **WSL (`/home/androtim/al-cache/target-wsl-slot6`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-runtime --all-targets -j 6 -- -D warnings`: PASS.
  - `cargo test -p al-runtime --test entry850_runtime_pe_seh_tls_binder_plugins_fuzz_hardening -j 6 -- --nocapture`: PASS (7/7).
  - `cargo test -p al-runtime -j 6`: PASS (all lib + integration tests passed, 0 failed).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-850`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-850`: PASS.
