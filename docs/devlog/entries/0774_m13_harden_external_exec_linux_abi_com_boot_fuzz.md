# Entry 0774: M13 Harden external_exec, linux_abi, full_com_boot, and d3d12_com_boot + 3x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-24
**Branch:** `entry774-m13-harden-external-exec-linux-abi-com-boot-fuzz`
**Milestone:** M13 (Hardening of core runtime guest-launch, Linux ABI, and COM boot subsystems in `crates/al-runtime`)

## Summary

Audited four core runtime modules in `crates/al-runtime/src/` (`external_exec.rs`, `linux_abi.rs`, `full_com_boot.rs`, and `d3d12_com_boot.rs`) for panics, integer overflows and underflows, unchecked guest memory reads, W^X protection gaps, unbounded allocations, and malformed JSON or PNG serialization. Fixed real bugs across all four modules using checked and saturating arithmetic, strict bounds caps, and clean `Result` error returns. Added a new integration test suite (`crates/al-runtime/tests/entry774_external_exec_linux_abi_com_boot_fuzz_hardening.rs`) with targeted regression tests for every bug fixed plus three deterministic 1,000-case `SplitMix64` fuzz harnesses (3,000 total cases).

## Key Hardening Fixes

### External PE64 Execution & Inspection (`crates/al-runtime/src/external_exec.rs`)
- Hardened `sanitize_vmem_protect` (promoted to `pub fn` for direct testing and fuzzing) to strip both `PAGE_EXECUTE_READWRITE` (`0x40`) and `PAGE_EXECUTE_WRITECOPY` (`0x80`) even when combined with Win32 modifier bits such as `PAGE_GUARD`, `PAGE_NOCACHE`, or `PAGE_WRITECOMBINE`. Previously, only exact equality with `0x40` was downgraded to `PAGE_READWRITE`, allowing `0x80` or `0x140` (`RWX | PAGE_GUARD`) to slip past W^X sanitization.
- Hardened `find_exec_slack_rva` (also promoted to `pub fn`) with explicit bounds checks (`start >= mapped.len()`, `end.saturating_sub(start) <= 64`) and checked arithmetic on cave offset and 16-byte alignment so truncated or out-of-range mapped slices never panic or wrap.
- Replaced infallible import table `Vec::with_capacity` allocations in `inspect_external_pe64_bytes` with `checked_add` and `try_reserve_exact`, and replaced `(idx as u32) * 8` with checked arithmetic in both `inspect_external_pe64_bytes` and `run_native_win64` IAT binding.
- Hardened `win64_exec::patch_loaded_sidecar_iat` to verify `e_lfanew + 4 + 20 + 128 <= mbi.region_size` before reading PE headers from mapped memory, clamp `GetModuleFileNameW` lengths, bound IAT slot iteration (`65,536` max slots) and sidecar recursion depth (`16`), and use checked arithmetic on all RVA additions.
- Added low-address pointer guards (`< 0x10000`) to `write_cstr_buf`, `write_wstr_buf`, `hle_bcrypt_gen_random` (also handling `cb_buffer == 0` cleanly), `is_sockaddr_loopback_or_unspecified`, and `hle_ws2_gethostbyaddr`, and bounded UTF-16 collection in `write_wstr_buf` to `cap - 1`.
- Extended `win64_exec::count_wx_violations` to flag `PAGE_EXECUTE_WRITECOPY` (`0x80`) alongside `PAGE_EXECUTE_READWRITE` (`0x40`) and use `checked_add` on section RVAs.

### Linux Win64 ABI & Virtual Memory (`crates/al-runtime/src/linux_abi.rs`)
- Fixed panic bugs in `linux_mprotect_range`, `register_guard_pages`, and `unregister_guard_pages`: previously all three called `next_multiple_of(PAGE_SIZE)` on addresses near `usize::MAX` / `u64::MAX`, which panics on overflow. Replaced with checked page rounding (`checked_add(PAGE_SIZE - 1)` + mask) returning clean `AlError` (or clamping safely in `unregister_guard_pages`).
- Hardened `register_guard_pages` to reject requests exceeding `MAX_GUARD_PAGES` up front and roll back newly claimed `GUARD_PAGES` slots if `mprotect` fails mid-range.
- Hardened `GuestPeb::new` to cap UTF-16 `ImagePathName` and `CommandLine` strings to `32,766` code units before collecting, preventing unbounded allocations on giant inputs and preserving the Windows `UNICODE_STRING` invariant (`length + 2 == maximum_length <= 65,534`).
- Added a `64 MiB` safety cap (`MAX_STATIC_TLS_BYTES`) in `AlignedTlsBlock::allocate` so adversarial PE TLS directories with `zero_fill_bytes = u32::MAX` return a clean error instead of attempting a 4 GiB allocation.
- Hardened `LinuxVmMapping::map_with_prot_aligned` with checked alignment/end arithmetic (unmapping on overflow and removing `.expect(...)`), rejected `offset > isize::MAX` in `map_shared_fd_aligned`, and validated page-aligned `size <= i64::MAX` in `create_anon_shared_file`.
- Replaced panicking `.try_into().unwrap()` helpers in `Win64Context` (used inside the signal handler) with bounds-checked `get` / `get_mut` slice accesses, added `checked_add(1)` to `GuestSignalBridge::install`, and extracted pure `count_rwx_mappings_in_maps_text` and `parse_proc_maps_perms_in_text` helpers (rejecting inverted `low >= high` map lines) for direct fuzzing.

### Full COM & D3D12 COM Boot Runners (`full_com_boot.rs`, `d3d12_com_boot.rs`)
- Fixed `FullComRunOutput::to_trace_json` and `D3d12ComRunOutput::to_trace_json` to escape all string fields (including quotes, backslashes, and control characters `\x00..\x1f`) and sanitize non-finite floats (`NaN`, `inf`, `-inf`) to `0.0` so trace JSON is always valid.
- Fixed `FullComRunOutput::write_png` and `run_d3d12_com_pipeline` PNG output to validate non-zero dimensions and `width * height * 4 == framebuffer.len()` with checked multiplication, and to ignore empty parent paths (`Path::new("")`) on bare filenames.
- Replaced panicking slice indexing and `assert_eq!` in `execute_full_com_guest_or_simulate`, `drive_full_com_sequence_cross_platform`, and `execute_d3d12_com_guest_or_simulate` with explicit bounds checks returning `AlError`.
- Added an RAII `TempCacheDirGuard` and atomic sequence counter for the temporary `LocalShaderCache` directory in `run_full_com_pipeline` so it never collides across parallel runs or leaks on early error returns, and added checked `slot * 8` conversion in `d3d12_com_boot::emit_vcall_rcx`.

## New Tests

- `crates/al-runtime/tests/entry774_external_exec_linux_abi_com_boot_fuzz_hardening.rs`:
  - `regression_external_exec_sanitize_vmem_protect_strips_rwx_and_wcx_with_modifiers`
  - `regression_external_exec_find_exec_slack_rva_handles_bounds_and_alignment`
  - `regression_com_boot_trace_json_escapes_strings_and_sanitizes_nonfinite_floats`
  - `regression_full_com_write_png_validates_dimensions_and_buffer_len`
  - `regression_linux_abi_overflow_and_bounds_guards_no_panic` (Linux `x86_64`)
  - `fuzz_1000_external_exec_pe64_inspect_args_and_wx_helpers` (1,000 deterministic cases)
  - `fuzz_1000_linux_abi_vm_guard_peb_and_maps_parser` (1,000 deterministic cases)
  - `fuzz_1000_com_boot_pe64_mutations_and_trace_json` (1,000 deterministic cases)

## Files Changed

- `crates/al-runtime/src/external_exec.rs`
- `crates/al-runtime/src/linux_abi.rs`
- `crates/al-runtime/src/full_com_boot.rs`
- `crates/al-runtime/src/d3d12_com_boot.rs`
- `crates/al-runtime/tests/entry774_external_exec_linux_abi_com_boot_fuzz_hardening.rs`
- `docs/devlog/entries/0774_m13_harden_external_exec_linux_abi_com_boot_fuzz.md`

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-runtime --test entry774_external_exec_linux_abi_com_boot_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-runtime --test entry774_external_exec_linux_abi_com_boot_fuzz_hardening -j 2 -- --nocapture`: PASS (7 passed, 0 failed in 0.23s).
  - `cargo test -p al-runtime -j 2 --lib linux_abi`: PASS (0 passed, 0 failed; module is `cfg(target_os = "linux")`).
  - `cargo test -p al-runtime -j 2 --lib full_com_boot`: PASS (1 passed, 0 failed in 0.57s).
  - `cargo test -p al-runtime -j 2 --lib d3d12_com_boot`: PASS (1 passed, 0 failed in 2.91s).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-774`: PASS (1526 files scanned).
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-774`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-runtime --test entry774_external_exec_linux_abi_com_boot_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-runtime --test entry774_external_exec_linux_abi_com_boot_fuzz_hardening -j 2 -- --nocapture`: PASS (8 passed, 0 failed in 0.30s).
  - `cargo test -p al-runtime -j 2 --lib linux_abi`: PASS (10 passed, 0 failed in 0.02s).
  - `cargo test -p al-runtime -j 2 --lib full_com_boot`: PASS (1 passed, 0 failed in 0.93s).
  - `cargo test -p al-runtime -j 2 --lib d3d12_com_boot`: PASS (1 passed, 0 failed in 1.50s).
