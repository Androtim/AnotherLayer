# Entry #710: Fix Flaky `async_io` CancelIo CI Timing Race

## Summary

Fixed a CI timing flake in `crates/al-hle/src/async_io.rs` where `async_io::tests::iocp_fifo_timeout_abandoned_wait_and_concurrency_clamping` failed on both `ubuntu-latest` (PR #102) and `windows-latest` (`main` `cff03e2`) with `assertion failed: canceled_here >= 1`. Zero external crates were added and no non-test behavior was changed.

### Root Cause

1. **`iocp_fifo_timeout_abandoned_wait_and_concurrency_clamping` (`CancelIo` thread ownership):** The test queued 6 1-MiB reads on a 1-worker `AsyncIoManager`, spawned a second thread to verify `cancel_io` from a non-issuing thread returns `0`, and then called `cancel_io` on the issuing thread expecting at least one pending request. On fast NVMe CI runners with a warm page cache, the worker finished all 6 reads before the second thread joined, leaving nothing left to cancel.
2. **`cancel_io_ex_aborts_queued_overlapped_read_cleanly` (same queue-drain race):** Queued 8 filler reads plus 1 target read on a live single worker and immediately called `cancel_io_ex`, assuming the target read had not already been drained.
3. **`iocp_fifo_timeout_abandoned_wait_and_concurrency_clamping` (abandoned-wait sleep race):** Slept a fixed `25 ms` after spawning the waiter thread before calling `close_port`. Under heavy CI scheduling load, closing the port before the waiter reached `lookup_port` could return `ERROR_INVALID_HANDLE` instead of `ERROR_ABANDONED_WAIT_0`.

### Fix (`crates/al-hle/src/async_io.rs`)

- **Test-only worker pause gate (`#[cfg(test)]`):** Added `paused: bool` to `WorkQueueInner`, a zero-cost `queue_is_paused` helper (`false` outside `cfg(test)`), and `AsyncIoManager::set_workers_paused(bool)`. Workers wait while paused (and still exit cleanly on `Drop` even if left paused).
- **Deterministic `CancelIo` thread-ownership check:** Paused the worker before queuing the 6 reads, verified `cancel_io` from another thread returns `0`, verified `cancel_io` from the issuing thread cancels strictly all 6 requests (`canceled_here == 6`), then unpaused the worker to drain them and asserted `ERROR_OPERATION_ABORTED` with `0` bytes transferred on every request.
- **Deterministic `CancelIoEx` check:** Paused the worker while queuing the 8 filler reads and target read, asserted `cancel_io_ex` returns `1`, then unpaused the worker to skip the canceled target and execute all 8 filler reads cleanly.
- **Deterministic abandoned-wait handshake:** Held a temporary probe `Arc` clone of the port before spawning the waiter thread and waited (bounded loop up to 500 ms) until `Arc::strong_count >= 3`, guaranteeing the waiter had passed `lookup_port` before `close_port` runs.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only filesystem hard-linking notices).
  - `cargo test -p al-hle -j 2 --lib async_io::tests`: 6 passed, 0 failed (0.33s).
  - 50x repeated run of `async_io::tests::iocp_fifo_timeout_abandoned_wait_and_concurrency_clamping`: 50/50 passed, 0 failed.
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle -j 2 --lib async_io::tests`: 6 passed, 0 failed (0.26s).
  - 50x repeated run of `async_io::tests::iocp_fifo_timeout_abandoned_wait_and_concurrency_clamping`: 50/50 passed, 0 failed (45s, exit 0).
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: run before local commit.
