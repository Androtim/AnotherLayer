# Entry 0754: M13 Harden Core HLE OS Kernel Emulation (`vmem`, `threading`, `runtime`) + 3x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry754-m13-harden-vmem-threading-runtime-fuzz`
**Milestone:** M13 (Core HLE OS kernel emulation and security-boundary hardening)

## Summary

Audited and hardened the three core OS kernel-emulation and security-boundary modules in `crates/al-hle/src/`: `vmem.rs`, `threading.rs`, and `runtime.rs`. Closed `W^X` section-aliasing bypasses across `CreateFileMapping2`/`MapViewOfFile3`/`VirtualProtect`, eliminated pre-validation OOM bombs in virtual memory, heap slabs, and guest reads, fixed `Instant` timeout overflow panics, `O(release_count)` semaphore hangs, `SwitchToFiber` ownership corruption on failed switches, NUL-byte thread-name panics, `WaitForMultipleObjects` handle-count collisions past `MAXIMUM_WAIT_OBJECTS` (64), `XMemAlloc` alignment/VA wraparound panics, and added defense-in-depth VFS path-escape sanitization plus dispatch payload/table caps. Added three deterministic 1,000-case `SplitMix64` fuzz harnesses (3,000 total structured and mutated cases) in `crates/al-hle/tests/entry754_vmem_threading_runtime_fuzz_hardening.rs` with zero external crates.

## Key Hardening Fixes

### Virtual Memory & Win64 Heap Manager (`crates/al-hle/src/vmem.rs`)
- Closed `W^X` aliasing bypasses across file-mapping sections: tracked `max_protect` on mapped `VmemRegion` entries, enforced `PageProtection::is_executable()` in `map_view_of_file3` (rejecting executable views of writable sections and writable views of executable sections with `PolicyViolation`), and prevented `virtual_protect` from upgrading mapped views beyond their section's `max_protect` or protecting unreplaced placeholders.
- Added strict resource and OOM caps: `MAX_VIRTUAL_ALLOC_BYTES` (1 GiB), `MAX_HEAP_SLAB_BYTES` (256 MiB), `MAX_TOTAL_FILE_MAPPING_BYTES` (1 GiB), `MAX_ACTIVE_REGIONS` (32,768), `MAX_ACTIVE_HEAPS` (1,024), and `MAX_ACTIVE_FILE_MAPPINGS` (1,024), plus rejected unsupported high protection modifier flags in `PageProtection::from_win32_with_guard`.
- Fixed OOM-before-validation in `read_guest_bytes_fault_aware`: guest address, heap/region mapping, and page permissions/guard bits are now verified before allocating the output `Vec<u8>`.
- Hardened placeholder, view, and heap-slab lifecycle integrity: rejected conflicting `MEM_RESERVE_PLACEHOLDER | MEM_REPLACE_PLACEHOLDER` flags and unaligned placeholder sizes in `virtual_alloc2`, restored full placeholder span/pages in `unmap_view_of_file(MEM_PRESERVE_PLACEHOLDER)`, prevented user `virtual_free(MEM_RELEASE)` from releasing active mapped views or heap slabs, and switched VA/slab/handle arithmetic to checked operations.

### Threading, Sync Primitives & Fibers (`crates/al-hle/src/threading.rs`)
- Fixed `Instant` addition overflow panics across `set_waitable_timer` (including extreme `i64::MIN` and `i64::MAX` due times), periodic timer rearm in `TimerScheduler::worker_loop`, `sleep_interruptible`, `wait_for_multiple_objects`, `wait_single_obj`, and `wait_on_node` using `checked_instant_after` with a bounded 10-year horizon.
- Enforced Win32 `MAXIMUM_WAIT_OBJECTS` (64) in `wait_for_multiple_objects`, preventing oversized handle-vector allocations and preventing `WAIT_OBJECT_0 + idx` from colliding with `WAIT_ABANDONED` (`0x80`) or `WAIT_TIMEOUT` (`0x102`).
- Fixed `release_semaphore` O(release_count) freeze (e.g., `release_count = i32::MAX`) by using `notify_one()` for single releases and `notify_all()` for multi-count releases.
- Fixed `switch_to_fiber` so target existence and thread ownership are validated before clearing the previous fiber's `owner_os_tid`, sanitized NUL bytes and length in `spawn_thread` names, woke `InitOnce` waiters on `signal_process_exit`, avoided allocating SRW/CV/InitOnce state on no-op releases/wakes/checks, pruned stale timer scheduler entries past 4,096 queued items, and bounded sync handles (`MAX_SYNC_OBJECTS = 65_536`), thread descriptions (`4,096` bytes), and mutex names (`1,024` bytes).

### HLE Runtime Context & Dispatch (`crates/al-hle/src/runtime.rs`)
- Fixed `xmem_alloc` panics and VA wraparound on extreme alignments (`> (1u64 << 63)`) and sizes by enforcing `MAX_XMEM_ALIGNMENT` (1 GiB), `checked_next_power_of_two`, checked VA arithmetic under canonical ceiling `MAX_XMEM_VA`, and `MAX_XMEM_ALLOCATIONS` (65,536).
- Added defense-in-depth `validate_sandbox_guest_path` at the `HleDispatchTable` boundary (`CreateFileW/A`, `FindFirstFileW/A`, `GetFileAttributesExW/A`, `GetFileAttributesW`) rejecting empty/oversized paths, NUL/control bytes, UNC/device prefixes (`\\`, `//`, `\/`, `/\`, `\??\`), drive-relative paths (`T:rel`), `..` traversal variants, and alternate data stream colons (`:`).
- Added table and payload caps across `HleRuntimeContext` and dispatch (`MAX_PENDING_TASKS_PER_QUEUE = 4_096`, `MAX_ASYNC_BLOCKS = 16_384`, `MAX_XASYNC_PAYLOAD_BYTES = 64 MiB`, `MAX_DISPATCH_RANDOM_BYTES = 16 MiB`, and DXGI/D3D12/DirectStorage table caps) plus checked `Instant` deadlines in `xasync_wait` and `dispatch_shared`.

## New Tests
- `crates/al-hle/tests/entry754_vmem_threading_runtime_fuzz_hardening.rs`:
  - `entry754_vmem_1000_case_wx_alloc_protect_mapping_heap_fuzz_hardening`: targeted regressions (OOM-bomb size caps, huge-read pre-validation, `W^X` section-aliasing and `VirtualProtect` upgrade rejection, view/slab release protection, partial-view placeholder restore, extreme alignment) + 1,000 deterministic `SplitMix64` cases with zero overlaps and zero leaks verified.
  - `entry754_threading_1000_case_sync_handles_timers_fibers_fuzz_hardening`: targeted regressions (`i64::MIN`/`i64::MAX` waitable timers, `>64` `WaitForMultipleObjects`, `i32::MAX` `ReleaseSemaphore`, failed `SwitchToFiber` ownership preservation, NUL thread names, description truncation, `InitOnce` exit wakeup) + 1,000 deterministic `SplitMix64` cases across events, semaphores, mutexes, timers, waits, SRW/CV/InitOnce, TLS/FLS, and fibers.
  - `entry754_runtime_1000_case_vfs_path_escape_xmem_dispatch_fuzz_hardening`: targeted regressions (`XMemAlloc` alignment/size overflow, 15 VFS path-escape payloads + oversized path, oversized `ReadFile`/`BCryptGenRandom`/`XAsyncBegin`) + 1,000 deterministic `SplitMix64` cases across `dispatch` and `dispatch_shared`.

## Files Changed
- `crates/al-hle/src/vmem.rs`
- `crates/al-hle/src/threading.rs`
- `crates/al-hle/src/runtime.rs`
- `crates/al-hle/tests/entry754_vmem_threading_runtime_fuzz_hardening.rs`
- `docs/devlog/entries/0754_m13_harden_vmem_threading_runtime_fuzz.md`

## Verification
- `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry754_vmem_threading_runtime_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 0.05s).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry754_vmem_threading_runtime_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 0.58s).
  - `cargo test -p al-hle -j 2 --lib vmem`: PASS (10 passed, 0 failed in 0.26s).
  - `cargo test -p al-hle -j 2 --lib threading`: PASS (17 passed, 0 failed in 0.15s).
  - `cargo test -p al-hle -j 2 --lib runtime::`: PASS (0 filtered tests, clean compile).
- `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-754`: PASS.
- `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-754`: PASS.
