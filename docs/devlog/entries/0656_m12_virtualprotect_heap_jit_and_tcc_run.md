# Entry #656: M12 `VirtualProtect` on Guest Heap Pages and TinyCC 0.9.27 `-run` JIT

**Date:** 2026-12-23
**Branch:** `entry656-m12-virtualprotect-heap-jit-and-tcc-run`
**Milestone:** M12 (App Compatibility)

## Summary

This entry extends `hle_virtual_protect` in `crates/al-runtime/src/linux64_exec.rs` so `VirtualProtect` accepts page-aligned ranges covering tracked guest heap allocations (`env.heap_allocs`) when every page in the range is verified safe via `/proc/self/maps`.

With this change:
- Unmodified TinyCC 0.9.27 (`tcc.exe -run fib.c`) compiles, relocates, JIT-executes in memory, writes `fib_out.txt`, prints `fib(0)=0` through `fib(11)=89`, and exits with `exit_code=0`, `hle_errors=0`, and `wx_violations=0`.
- Unmodified TinyCC 0.9.27 (`AL_TCC_TEST=jit_ok_656 tcc.exe -run args_env.c hello world 42`) compiles, relocates, and JIT-executes `main()` cleanly with `hle_errors=0` and `wx_violations=0`, printing `ARGC=4`, all 4 `ARGV` entries, and `GETENV=jit_ok_656`.
  - Note: `args_env.c` exited with `7` because its check of `extern char **_environ` returned `FOUND_ENV=0` (`getenv("AL_TCC_TEST")` succeeded with `jit_ok_656`). Wiring/syncing `msvcrt!_environ` with the live runtime environment table lives in `crates/al-hle/` and is left as a small follow-up outside this entry's file scope.
- Unmodified Node.js v22.24.0 (`node.exe -e "console.log(6*7)"` in default V8 JIT mode) passes with `exit_code=0`, `hle_errors=0`, and `wx_violations=0`, printing `42` in `784.32ms`.

Zero external crates were added. Only `crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/tests.rs`, and this devlog entry were touched.

## Runtime Changes (`crates/al-runtime/src/linux64_exec.rs`)

Because TinyCC's `set_pages_executable()` allocates its JIT buffer via CRT `malloc()` and aligns the start down and end up to `PAGE_SIZE` before calling `VirtualProtect(start, end - start, PAGE_EXECUTE_READWRITE, &old)`, requiring exact containment inside a single `HeapAllocEntry` would reject valid heap JIT buffers.

To support guest heap JIT safely while keeping strict W^X enforcement:
- Added `overlaps_guest_heap_alloc(shards, page_start, page_end)`, which checks the sharded `env.heap_allocs` maps for any active guest heap allocation overlapping `[page_start, page_end)`.
- Added `parse_proc_maps_safe_guest_heap_prot(maps, page_start, page_end, max_user_addr)`, which verifies every page in `[page_start, page_end)` is continuously covered by private (`p`) anonymous or `[heap]` mappings with readable permissions (`rw-p`, `r-xp`, or `r--p`). It rejects:
  - file-backed host code or libraries
  - `[stack]`, `[vdso]`, `[vvar]`, and `[vsyscall]`
  - guard/no-access pages (`---p`) and any pre-existing `rwxp` mappings
  - shared mappings (`s`)
  - unmapped gaps, the null page, addresses above `GUEST_MAX_USER_ADDR`, and `KUSER_SHARED_DATA` (`0x7FFE_0000..0x7FFE_1000`)
- Hooked both helpers into `hle_virtual_protect` as the fallback after `vmem_regions`, `mapped_views`, the primary guest image, and `loaded_guest_modules`. On match, `old_prot` is populated from `/proc/self/maps` and the existing `linux_mprotect_range` + `register_rwx_range` / `unregister_rwx_range` W^X dual-state path runs unchanged.

## Unit Tests (`crates/al-runtime/src/linux64_exec/tests.rs`)

- `parse_proc_maps_safe_guest_heap_prot_accepts_anon_and_heap_only`: verifies `[heap]`, anonymous `rw-p`, and `r-xp` segments return accurate old Win32 protection flags while host code, guard pages, pre-existing RWX, shared mappings, `[stack]`, `[vdso]`, null page, `KUSER_SHARED_DATA`, and gaps are rejected.
- `overlaps_guest_heap_alloc_matches_interior_and_page_aligned_spans`: verifies interior and page-aligned spans match an active tracked allocation, non-overlapping spans are rejected, and freed allocations stop matching.

## Live Verification (WSL)

Working directory for TinyCC: `/mnt/d/AnotherLayer-cache/wsl-test-apps/w98_656/` (copied from `w97_652/`). All runs used `timeout 15s` with `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`.

| Test | Exit | `hle_calls` / `hle_errors` | `wx_violations` | Wall | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tcc.exe -run fib.c` | `0` (`crt_exit`) | `523` / `0` | `0` | `2664.91ms` | Printed `WROTE 115 bytes` and `fib(0)=0`..`fib(11)=89`; `fib_out.txt` matched stdout |
| `AL_TCC_TEST=jit_ok_656 tcc.exe -run args_env.c hello world 42` | `7` (`crt_exit`) | `552` / `0` | `0` | `3886.48ms` | Printed `ARGC=4`, `ARGV[0..3]`, `GETENV=jit_ok_656`; `FOUND_ENV=0` via `extern char **_environ` (follow-up in `al-hle`) |
| `node.exe -e "console.log(6*7)"` (v22.24.0, default JIT) | `0` (`ExitProcess`) | `42826` / `0` | `0` | `784.32ms` | Printed `42` |

## Checks

- Windows (`RUSTUP_TOOLCHAIN=1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS (exit code `0`)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS
  - `cargo test -p al-runtime --lib -q`: `249 passed; 0 failed; 2 ignored` (`17.38s`)
  - `cargo run -p xtask -- policy`: `PASS (1264 files scanned)`
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated)`
