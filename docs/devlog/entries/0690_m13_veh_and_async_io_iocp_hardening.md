# Entry #690: M13 Hardening for Vectored Exception Handling and Async I/O / IOCP

## Summary

Audited and hardened the built-from-scratch Vectored Exception Handling (`crates/al-hle/src/veh.rs`) and Async Overlapped I/O / IOCP (`crates/al-hle/src/async_io.rs`) modules for M13 and M15 Windows desktop and interactive application compatibility.

### Vectored Exception Handling (`crates/al-hle/src/veh.rs`)

- **Vectored Continue Handler (VCH) support:** Added a dedicated thread-safe `continue_chain` alongside `chain` in `VehManager`, implementing `add_vectored_continue_handler`, `add_vectored_continue_handler_checked`, `remove_vectored_continue_handler`, `continue_handler_count`, `continue_dispatched_count`, and `dispatch_continue_handlers`. When a VEH handler returns `EXCEPTION_CONTINUE_EXECUTION` on a continuable exception, registered continue handlers are dispatched over a lock-free snapshot in prepend/append order. Noncontinuable exceptions return `NoncontinuableViolation` without invoking continue handlers.
- **Null callback and null/invalid handle hardening:** Added `VehHandle::NULL` and `VehHandle::is_null()`, plus `add_vectored_exception_handler_checked` and `add_vectored_continue_handler_checked` which return `VehHandle::NULL` when given `None`. Both `remove_vectored_exception_handler` and `remove_vectored_continue_handler` now reject null handles immediately and search only their own chain so cross-list removal returns `0`.
- **Handle allocation safety:** Added `alloc_handle` with a zero-skip loop so generated handles can never collide with `VehHandle::NULL`.
- **New unit and stress tests:**
  - `veh_continue_handlers_null_rejection_and_self_removal`: verifies null callback rejection, null/unknown handle removal, self-removal inside an active dispatch without deadlock, double-remove returning `0`, cross-list removal returning `0`, VCH prepend/append ordering, and skipping VCH on `EXCEPTION_NONCONTINUABLE`.
  - `veh_fuzz_1000_add_remove_dispatch_no_panics`: deterministic 1,000-iteration fuzz harness exercising add/remove across both VEH and VCH chains, null callbacks, unexpected disposition values, parameter clamping at `EXCEPTION_MAXIMUM_PARAMETERS`, noncontinuable flags, and re-entrant lock-free reads, asserting zero panics and zero leaked handlers.

### Async I/O and IOCP (`crates/al-hle/src/async_io.rs`)

- **Missing Win32 status constants:** Added `ERROR_INVALID_HANDLE` (6), `ERROR_INVALID_PARAMETER` (87), `WAIT_TIMEOUT` (258), and `ERROR_ABANDONED_WAIT_0` (735), and included them explicitly in returned error messages where applicable.
- **`CreateIoCompletionPort` validation and concurrency clamping:**
  - Rejected calls supplying `existing_port` with a missing or `INVALID_HANDLE_VALUE` file handle (`ERROR_INVALID_PARAMETER`).
  - Added `clamp_iocp_concurrency` (defaulting `0` to live worker count, clamping positive values to `MAX_IOCP_CONCURRENCY = 64`), stored `max_concurrent_threads` on `IocpPortState`, and exposed `port_concurrency`.
  - Enforced strict lock ordering (`ports` then `file_ports`) across `create_io_completion_port`, `lookup_file_port_state`, and `close_port` to eliminate associate/close races, and rolled back newly allocated ports if handle re-association fails.
- **Closed-port and shutdown handling:**
  - Changed `IocpPortState::push` to return `bool` so `post_queued_completion_status` reports `ERROR_ABANDONED_WAIT_0` if a port closes concurrently.
  - Updated `dequeue_completion_packets` to report `ERROR_ABANDONED_WAIT_0` on closed ports and compute deadlines via `Instant::checked_add`.
  - Removed leaked pending request records from `self.requests` when `read_file_overlapped` fails due to shutdown.
- **Added `CancelIo` and `GetOverlappedResultEx`:**
  - Recorded `issuer_thread_id` on `OverlappedRequestState` and implemented `cancel_io` to cancel only pending operations issued by the calling thread, matching Win32 `CancelIo` semantics.
  - Implemented `get_overlapped_result_ex` supporting millisecond wait timeouts and recording `GetOverlappedResultEx` calls.
- **New unit and stress tests:**
  - `iocp_fifo_timeout_abandoned_wait_and_concurrency_clamping`: covers default and clamped concurrency values, rejecting `existing_port` without a valid file handle, strict FIFO delivery, zero/short timeouts, waking a blocked waiter on `close_port` with `ERROR_ABANDONED_WAIT_0`, invalid/closed port rejection, cross-thread vs same-thread `CancelIo`, and `GetOverlappedResultEx`.
  - `iocp_fuzz_1000_stress_and_malformed_inputs_no_panics`: deterministic 1,000-iteration stress and malformed-input fuzz harness covering port creation/clamping, posting, single/batch dequeues (including `max_entries = 0`), overlapped reads with out-of-range offsets, cancellation, result queries, bogus handles, and port/request teardown, asserting zero panics and zero leaked ports or requests.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt -p al-hle -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib veh -- --nocapture`: 8 passed, 0 failed (0.04s).
  - `cargo test -p al-hle --lib async_io -- --nocapture`: 6 passed, 0 failed (0.22s).
  - `cargo test -p al-hle --lib -q`: 1134 passed, 0 failed, 1 ignored (11.88s).
- **Policy and devlog checks:** run via `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check` inside `/mnt/d/AnotherLayer-wt-690`.
