# Entry #901: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-loader` PE Parsers, `al-runtime` SEH/VFS/CLI, and `al-hle` Registry/User32

**Date:** 2027-01-01
**Branch:** `feat/entry901-m13-m15-pe-rsrc-seh-vfs-win32-hardening`
**Milestone:** M13 / M15 (defensive hardening across `al-loader` PE `.rsrc`/`.reloc`/delay-import/export/`.pdata` parsers, `al-runtime` SEH unwind/dispatch and VFS/`--guest-args`, and `al-hle` Registry and User32 window/message/subclass/clipboard shims, backed by 13 regression and 6x 1,000-case 1 MiB stack fuzz tests)

## Summary

Audited and hardened live implementation surfaces across `al-loader`, `al-runtime`, and `al-hle`, fixing concrete pointer-validation, OOM, depth-bound, and re-entrancy bugs directly in `src/`:

1. **`crates/al-runtime/src/seh_dispatch.rs` & `crates/al-runtime/src/seh_unwind_ex.rs` (SEH `/proc/maps` parsing and OOM guards):**
   - Tightened `HostCheckedMemory::parse_proc_maps_str` to require a valid 4-byte Linux `/proc/maps` permission field (`[r-][w-][x-][ps]`) so malformed lines with arbitrary tokens cannot register readable VMAs, and excluded `[vvar_vclock]` and `[vsyscall]` alongside `[vvar]`.
   - Switched `SehDispatcher::rtl_add_function_table` and `CScopeTable::read_from_guest` to fallible `try_reserve_exact` allocations so oversized table counts fail cleanly without aborting on OOM.

2. **`crates/al-hle/src/win64_os_ext/mod.rs` & `crates/al-hle/src/win64_os_ext/advapi32.rs` (Registry depth, name bounds, and canonical guest pointers):**
   - Added `is_canonical_user_ptr` (`0x10000..0x0000_8000_0000_0000` on 64-bit) to `read_cstr_bounded`, `read_wstr_bounded`, `write_query_result`, and Win64 ABI registry entrypoints so non-canonical or kernel-space pointers (`0x0000_8000_0000_0000`, `0xDEAD_BEEF_DEAD_BEEF`, `usize::MAX`) are rejected cleanly instead of faulting.
   - Reordered pointer validation in `write_query_result` so `*lp_type` is never partially overwritten when `lp_data` or `lpcb_data` is invalid.
   - Enforced `MAX_REG_KEY_DEPTH` (64) consistently across `reg_delete_key`, `reg_delete_tree`, and `reg_get_value_ex` (matching `reg_open_key` and `reg_create_key`), plus Win32 segment (`MAX_REG_KEY_NAME_LEN = 255`) and value-name (`MAX_REG_VALUE_NAME_LEN = 16_383`) length caps.

3. **`crates/al-hle/src/win64_os_ext/comctl_comdlg_imm_ext.rs` (Subclass caps, mutation-during-dispatch cycle fix, and re-entrancy depth guard):**
   - Capped subclasses per HWND (`MAX_SUBCLASSES_PER_HWND = 64`), total subclassed HWNDs (`MAX_SUBCLASSED_HWNDS = 4_096`), and thread-local `DefSubclassProc` re-entrancy depth (`MAX_SUBCLASS_DISPATCH_DEPTH = 64`) so deep or re-entrant chains never overflow a 1 MiB stack.
   - Fixed a mutation-during-dispatch infinite recursion bug in `remove_window_subclass`: removing an earlier subclass while `DefSubclassProc` is active now adjusts `next_index` on active `SUBCLASS_STACK_FRAMES` for that HWND so the currently running subclass is never re-invoked in a loop.
   - Tightened `is_valid_guest_ptr` and `is_valid_guest_mut_ptr` to enforce canonical 64-bit user-space bounds.

4. **`crates/al-hle/src/win64_os_ext/godot_batch3.rs` & `crates/al-hle/src/window.rs` (Clipboard caps and `WM_COPYDATA` async queue rejection):**
   - Tightened `is_valid_guest_ptr` in `godot_batch3.rs` to reject non-canonical guest pointers and capped stored clipboard formats (`MAX_CLIPBOARD_FORMATS = 256`) and listeners (`MAX_CLIPBOARD_LISTENERS = 1_024`).
   - Added `WM_COPYDATA` (`0x004A`) rejection in `WindowRuntime::post_message` (per Win32 `PostMessage` rules, preventing dangling caller-stack `COPYDATASTRUCT` pointers in async queues) and exposed `MAX_WNDPROC_DISPATCH_DEPTH` (64) and `is_wndproc_depth_exceeded()`.

## New Regression & 6x 1,000-Case 1 MiB Stack Fuzz Suite

Added 13 integration tests (7 targeted adversarial regression tests + 6x 1,000-case deterministic fuzz harnesses running inside explicit `std::thread::Builder::new().stack_size(1024 * 1024)` threads with `RUST_MIN_STACK` unset):

- `crates/al-loader/tests/entry901_pe_rsrc_reloc_delay_pdata_hardening_fuzz.rs`:
  - `rsrc_rejects_cycles_deep_nesting_huge_counts_and_truncated_headers`
  - `reloc_delay_import_export_and_pdata_reject_crafted_overflows_and_cycles`
  - `fuzz_pe_rsrc_and_resource_decoders_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_pe_headers_reloc_delay_exports_pdata_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-runtime/tests/entry901_seh_unwind_vfs_cli_hardening_fuzz.rs`:
  - `proc_maps_parser_rejects_malformed_perms_and_kernel_special_pages`
  - `seh_unwind_rejects_chaininfo_cycles_scope_table_bombs_and_collided_loops`
  - `vfs_path_jail_and_guest_args_reject_traversal_devices_and_redos_wildcards`
  - `fuzz_seh_unwind_dispatch_and_proc_maps_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_vfs_path_jail_and_guest_args_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-hle/tests/entry901_registry_user32_subclass_hardening_fuzz.rs`:
  - `registry_enforces_depth_name_size_multi_sz_and_noncanonical_pointers`
  - `user32_window_wm_copydata_subclass_reentrancy_and_clipboard_bounds`
  - `fuzz_registry_and_multi_sz_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_user32_window_subclass_clipboard_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `unset RUST_MIN_STACK`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-loader --all-targets -j 3`: PASS (72 unit + all integration suites including 4/4 Entry #901).
  - `cargo test -p al-runtime --lib --test "entry901*" -j 3`: PASS (unit + 5/5 Entry #901).
  - `cargo test -p al-hle --lib --test "entry901*" -j 3`: PASS (1,355 unit + 4/4 Entry #901).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-loader -p al-runtime -p al-hle --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-loader --test "entry901*" -j 3`, `cargo test -p al-runtime --test "entry901*" -j 3`, `cargo test -p al-hle --test "entry901*" -j 3`: PASS (13/13).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
