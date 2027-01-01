# Entry #926: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-hle` Audio/OLE/Shell/BCrypt/CRT and `al-runtime`/`al-core` Virtual-Memory & PEB/TEB/TLS Bounds

**Date:** 2027-01-01
**Branch:** `feat/entry926-m13-m15-ole-audio-vmem-crt-hardening`
**Milestone:** M13 / M15 (defensive hardening across `al-hle` Audio DSP/DSound/ALSA, OLE32/COM, Shell32/Shlwapi, BCrypt/CryptoAPI/DPAPI/DER, UCRT wide-string/formatting/time helpers, and guest virtual memory, plus `al-runtime` Linux virtual-memory/PEB/TEB/TLS bounds and `al-core` telemetry/crash-report/plugin ABI validation, backed by 13 regression and 4x 1,000-case 1 MiB stack fuzz tests)

## Summary

Audited and hardened live implementation files across `crates/al-hle/src/`, `crates/al-runtime/src/`, and `crates/al-core/src/`, fixing real OOM allocation bombs, non-canonical 64-bit pointer dereferences, out-of-bounds reads, and `next_multiple_of` integer overflow panics directly in `src/`:

1. **`crates/al-hle/src/win64_os_ext/ole32.rs` (`CoTaskMem` OOM caps, canonical user-pointer checks, and `PropVariantClear` vector bounds):**
   - Added `MAX_TASK_MEM_ALLOC_BYTES` (`64 MiB`), `MAX_TASK_MEM_ALLOCS` (`65,536`), and `MAX_MTA_COOKIES` (`65,536`) caps to `ComRuntimeState::task_mem_alloc`, `task_mem_realloc`, and `co_increment_mta_usage` so oversized allocation requests return null (keeping existing realloc targets intact) instead of aborting on OOM.
   - Replaced lower-bound-only (`>= 0x10000`) checks with `is_canonical_user_ptr` across `prop_variant_clear`, `ro_get_activation_factory`, `co_increment_mta_usage`, `hle_co_create_guid`, `hle_string_from_guid2`, and `hle_co_create_instance` so non-canonical 64-bit pointers (`0x0000_8000_0000_0000`, `0xDEAD_BEEF_DEAD_BEEF`, `usize::MAX`) are rejected cleanly without crashing.
   - Hardened `VT_VECTOR_LPWSTR` in `prop_variant_clear` to check `is_canonical_user_ptr(p_elems)` and clamp `c_elems` to the tracked `CoTaskMem` allocation's pointer capacity (`task_mem_size / size_of::<*mut c_void>()`) so a crafted element count cannot read out of bounds.

2. **`crates/al-hle/src/win64_os_ext/shell32.rs` (Canonical pointer validation and `CommandLineToArgvW` flood caps):**
   - Replaced lower-bound-only pointer checks with `is_canonical_user_ptr` across all 12 `shell32.dll` / `shlwapi.dll` Win64 ABI exports (`hle_sh_get_known_folder_path`, `hle_sh_get_folder_path_w/a`, `hle_sh_get_special_folder_path_w/a`, `hle_command_line_to_argv_w`, `hle_path_remove_file_spec_w`, `hle_path_find_extension_w`, `hle_drag_query_file_a`, `hle_extract_icon_ex_w`, `hle_sh_get_file_info_w`, and `hle_shell_execute_ex_w`).
   - Added `MAX_CMDLINE_CHARS` (`32,768`) and `MAX_CMDLINE_ARGV_COUNT` (`4,096`) bounds in `parse_command_line_w`.

3. **`crates/al-hle/src/win64_os_ext/ucrt_cli_ext.rs` (Canonical guest pointers, printf total output cap, and bounded scans):**
   - Upgraded `is_valid_guest_ptr` and `is_valid_guest_mut_ptr` to use `is_canonical_user_ptr`, protecting all UCRT wide-string, formatting, time, and environment exports against non-canonical 64-bit pointers.
   - Added `MAX_PRINTF_OUTPUT_BYTES` (`1 MiB`) in `format_ucrt_printf_impl` (with UTF-8 char-boundary truncation) to block multi-specifier printf OOM bombs such as repeated `%65536d`.
   - Added caps to `standalone_alloc_bytes` (`16 MiB` / `4,096` allocations), `hle_crt_mbsrtowcs` null-destination scans (`1 MiB`), and `build_delim_table` (`65,536` bytes).

4. **`crates/al-runtime/src/linux64_exec.rs` (Checked `next_multiple_of` overflow fixes and canonical pointer guards in Linux virtual memory):**
   - Replaced unchecked `.next_multiple_of(PAGE_SIZE)` and `saturating_add(...).next_multiple_of(...)` calls (which panic near `usize::MAX` / `u64::MAX`) with `checked_add` + `checked_next_multiple_of` across `vmem_alloc_impl_aligned`, `hle_virtual_protect`, and `hle_virtual_free` (`MEM_REPLACE_PLACEHOLDER`, `MEM_COMMIT`, `MEM_RESET`, `MEM_PRESERVE_PLACEHOLDER`, `MEM_COALESCE_PLACEHOLDERS`, and `MEM_DECOMMIT`).
   - Added canonical user-space pointer validation for `ext_params` / `MemAddressRequirements` in `hle_virtual_alloc2`, `lpfl_old_protect` in `hle_virtual_protect`, and `lp_buffer` in `hle_virtual_query`.

## New Regression & 4x 1,000-Case 1 MiB Stack Fuzz Suite

Added 13 integration tests (9 targeted adversarial regression tests + 4x 1,000-case deterministic fuzz harnesses running inside explicit `std::thread::Builder::new().stack_size(1024 * 1024)` threads with `RUST_MIN_STACK` unset):

- `crates/al-hle/tests/entry926_ole_audio_vmem_crt_hardening_fuzz.rs`:
  - `ole32_oom_caps_noncanonical_ptrs_and_propvariant_vector_bounds`
  - `shell32_noncanonical_ptrs_cmdline_caps_and_path_bounds`
  - `ucrt_noncanonical_ptrs_printf_oom_cap_and_time_overflow_bounds`
  - `audio_apu_dsound_and_alsa_hardening_bounds`
  - `vmem_wraparound_misaligned_and_commit_bomb_bounds`
  - `fuzz_1000_cases_bcrypt_der_crt_shell_audio_vmem_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_1000_cases_alsa_state_machine_on_1mib_stack` (1,000 cases, 1 MiB stack, Linux)
- `crates/al-runtime/tests/entry926_vmem_peb_teb_tls_hardening_fuzz.rs`:
  - `thunk_arena_and_page_protection_wx_bounds_on_1mib_stack`
  - `linux_peb_teb_tls_and_vm_mapping_bounds_on_1mib_stack` (Linux x86_64)
  - `fuzz_1000_cases_runtime_wx_thunk_and_vmem_bounds_on_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-core/tests/entry926_core_telemetry_plugins_crash_hardening_fuzz.rs`:
  - `telemetry_and_crash_bundle_extreme_values_and_redaction_caps`
  - `plugin_descriptor_validation_and_disabled_policy_bounds`
  - `fuzz_1000_cases_core_crash_sanitizers_and_plugin_descriptors_on_1mib_stack` (1,000 cases, 1 MiB stack)

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `unset RUST_MIN_STACK`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-core --all-targets -j 3`: PASS (26 unit + 15 integration including 3/3 Entry #926).
  - `cargo test -p al-hle --lib --test "entry926*" -j 3`: PASS (1,375 unit passed, 1 ignored + 7/7 Entry #926).
  - `cargo test -p al-runtime --lib --test "entry926*" -j 3`: PASS (290 unit passed, 2 ignored + 3/3 Entry #926).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-hle -p al-runtime -p al-core --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-core --test "entry926*" -j 3`: PASS (3/3).
  - `cargo test -p al-hle --test "entry926*" -j 3`: PASS (6/6).
  - `cargo test -p al-runtime --test "entry926*" -j 3`: PASS (2/2).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
