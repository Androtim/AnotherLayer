# Entry 0757: M13 Harden Windows x64 SEH/Unwind Engine and PE64 Runtime Binder + 3x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry757-m13-harden-seh-unwind-binder-fuzz`
**Milestone:** M13 (Windows x64 SEH/unwind engine and PE64 runtime-binding security-boundary hardening)

## Summary

Audited and hardened the four core Windows x64 exception-handling, stack-unwinding, and PE64 runtime-binding modules in `crates/al-runtime/src/`: `seh_unwind.rs`, `seh_unwind_ex.rs`, `seh_dispatch.rs`, and `binder.rs`. Replaced wrapping stack and frame-pointer arithmetic with checked math, made `virtual_unwind_step` atomic on error so failed steps never leave half-mutated register contexts, eliminated pre-validation OOM bombs in `SafeGuestMemory::can_write`, `SehDispatcher::rtl_add_function_table`, and `Pe64Runtime::resolve_delay_import_rva`, enforced canonical user-space pointer bounds across SEH/unwind and Win64 ABI helpers, capped dynamic tables and stack/collided-unwind depth, fixed XOR key collisions in pinned `.pdata` lookup storage, and added three deterministic 1,000-case `SplitMix64` fuzz harnesses (3,000 total structured and mutated cases) in `crates/al-runtime/tests/entry757_seh_unwind_binder_fuzz_hardening.rs` with zero external crates.

## Key Hardening Fixes

### Virtual Unwind Engine (`crates/al-runtime/src/seh_unwind.rs`)
- Replaced all wrapping `RSP`, frame-pointer, saved-slot, and machine-frame address arithmetic in `compute_establisher_frame`, `apply_unwind_codes`, and `virtual_unwind_step` with checked arithmetic returning clean `AlError::parse` errors on overflow or underflow.
- Made `virtual_unwind_step` atomic by executing on a working copy of `UnwindContext` and committing back to `*ctx` only on success.
- Added `GuestMemoryMap::contains_range` for zero-allocation range validation, bounded `FunctionTableRegistry` table and entry totals (`MAX_REGISTERED_TABLES = 4_096`, `MAX_TOTAL_FUNCTION_ENTRIES = 4_000_000`), validated `unwind_info_rva` addition overflow on registration, rejected indirect `RUNTIME_FUNCTION` indirection past `MAX_INDIRECTION_DEPTH` directly, checked `UNWIND_INFO` span overflow before reading, and capped `unwind_stack_trace` with `MAX_UNWIND_TRACE_FRAMES` (`4_096`).

### Extended Unwind & `__C_specific_handler` (`crates/al-runtime/src/seh_unwind_ex.rs`)
- Enforced canonical user-space range checks (`is_plausible_guest_range`) on `rtl_capture_context`, `read_captured_context_snapshot`, `Win64ExceptionRecord::read_from_guest` / `write_to_guest`, and all guest pointers in `execute_rtl_unwind_ex` / `execute_rtl_unwind_core`.
- Added hard cap `MAX_UNWIND_EX_FRAMES_HARD_CAP` (`4_096`) on caller-supplied `max_frames` to prevent unbounded frame or collided-unwind loops.
- Validated canonical user-space bounds for resolved handler, handler-data, filter, jump-target, and termination VAs in `resolve_uhandler_va` and `c_specific_handler_dispatch`, skipped the `__except` sentinel `handler_address == 1` during `__finally` unwind passes, and used saturating capacity math in `CScopeTable::to_bytes`.

### SEH Runtime Dispatch Bridge (`crates/al-runtime/src/seh_dispatch.rs`)
- Eliminated the OOM bomb in `SafeGuestMemory::can_write` (which previously allocated `vec![0u8; len]` for lengths above `WIN64_CONTEXT_SIZE`) by delegating to zero-allocation `GuestMemoryMap::contains_range`.
- Eliminated the OOM-before-validation bomb in `SehDispatcher::rtl_add_function_table`: validated canonical bounds and address overflow, probed the first and last `RUNTIME_FUNCTION` entries before allocating `Vec::with_capacity`, and streamed entries through a fixed 256-entry stack buffer instead of allocating a full raw byte copy.
- Enforced canonical user-space range validation on `rtl_lookup_function_entry` and `rtl_virtual_unwind` output pointers and resolved handler/handler-data VAs.

### PE64 Runtime Binder (`crates/al-runtime/src/binder.rs`)
- Hardened `Pe64Runtime::resolve_delay_import_rva` with checked section span math, mapped-image bounds verification, `MAX_DELAY_IMPORT_STAGE_BYTES` (64 MiB) staging cap, and bounds-checked slice copies.
- Hardened `bind_and_prepare_pe64` with checked eager/delay symbol counts capped at `MAX_BOUND_IMPORT_SYMBOLS` (`65_536`), checked thunk-arena sizing, checked IAT `FirstThunk + idx * 8` RVA and offset math, and checked TLS callback VA rebasing.
- Eliminated unchecked slicing and offset arithmetic in `find_exec_trampoline_cursor`.
- Replaced `image_base ^ begin_rva` XOR keys in `RuntimeEnv::pinned_pdata` with exact `(image_base, begin_rva, end_rva, unwind_info_rva)` tuple keys, and added canonical upper-bound and span-overflow checks (`is_canonical_user_range`) across `win64_abi_mem` and Win64 pointer-taking IAT shims.

## New Tests
- `crates/al-runtime/tests/entry757_seh_unwind_binder_fuzz_hardening.rs`:
  - `entry757_seh_unwind_1000_case_pdata_unwind_info_chain_fuzz_hardening`: targeted regressions (RSP overflow with atomic `ctx` preservation, frame-pointer underflow, >16 indirect hops, `UNW_FLAG_CHAININFO` self-cycle, registry overflow filtering, `usize::MAX` stack-trace cap) + 1,000 deterministic `SplitMix64` structured and mutated unwind cases.
  - `entry757_seh_dispatch_unwind_ex_1000_case_scope_table_fuzz_hardening`: targeted regressions (`SafeGuestMemory::can_write` zero-alloc OOM guard, `rtl_add_function_table` huge unmapped count guard, non-canonical/low pointer rejection, `__C_specific_handler` sentinel skip in unwind pass, `usize::MAX` collided-unwind cap) + 1,000 deterministic `SplitMix64` structured and mutated dispatch/unwind/scope-table cases.
  - `entry757_pe64_binder_1000_case_import_reloc_rva_fuzz_hardening`: targeted regressions (valid PE64 with imports/relocs/TLS/`.pdata`, `FirstThunk` RVA overflow near `u32::MAX`, `PerThreadStaticTls` offset overflow/OOB) + 1,000 deterministic `SplitMix64` structured and mutated PE64 binding cases.

## Files Changed
- `crates/al-runtime/src/seh_unwind.rs`
- `crates/al-runtime/src/seh_unwind_ex.rs`
- `crates/al-runtime/src/seh_dispatch.rs`
- `crates/al-runtime/src/binder.rs`
- `crates/al-runtime/tests/entry757_seh_unwind_binder_fuzz_hardening.rs`
- `docs/devlog/entries/0757_m13_harden_seh_unwind_binder_fuzz.md`

## Verification
- `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-runtime --test entry757_seh_unwind_binder_fuzz_hardening -j 2`: PASS (3 passed, 0 failed).
  - `cargo test -p al-runtime -j 2 --lib seh_`: PASS (22 passed, 0 failed).
  - `cargo test -p al-runtime -j 2 --lib binder::`: PASS (2 passed, 0 failed).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-runtime --test entry757_seh_unwind_binder_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 0.94s).
  - `cargo test -p al-runtime -j 2 --lib seh_`: PASS (24 passed, 0 failed in 1.04s).
  - `cargo test -p al-runtime -j 2 --lib binder::`: PASS (0 filtered tests, clean compile).
- `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-757`: PASS.
- `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-757`: PASS.
