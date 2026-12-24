# Entry #843: CI Fix for Entry #810 Heap Corruption and DirectStorage Queue Drain Safety

**Date:** 2026-12-24
**Branch:** `entry843-ci-fix-entry810-heap-corruption-and-hle-safety`
**Milestone:** M13 (CI stability fix and HLE memory-safety hardening in `al-hle`)

## Root Cause

GitHub CI run `51549945223` failed on both `windows-latest` (`exit code: 0xc0000374, STATUS_HEAP_CORRUPTION` / `0xc0000005, STATUS_ACCESS_VIOLATION`) and `ubuntu-latest` (`tcache_thread_shutdown(): unaligned tcache chunk detected`, `SIGABRT`) inside:

`cargo test -p al-hle --test entry810_dstorage_winsock_webp_opus_flac_fuzz_hardening`

The root cause was a real asynchronous Use-After-Free write in `crates/al-hle/src/dstorage_com.rs`:

1. `QueuedDest::Memory { addr, size }` stores a raw guest destination pointer (`dst_buf.as_mut_ptr()`) and executes `ptr::copy_nonoverlapping(payload.as_ptr(), (*addr) as *mut u8, copy_len)` on a background `AsyncWorkerPool` thread inside `dispatch_queue_batch`.
2. Neither `IDStorageQueue::Close()` (`ds_queue_close`) nor final `IUnknown::Release()` on `DStorageComKind::Queue` (`ds_release`) waited for an already-popped in-flight batch on the queue's worker thread to finish, and the worker loop did not check whether the queue had been closed between commands in the active batch.
3. In `entry810_fuzz_1000_dstorage_gdeflate_and_queue_ops`, `f_submit(queue)` was immediately followed by `f_rel(status); f_rel(queue); f_rel(factory);` and then `dst_buf` was dropped at the end of the `unsafe` block before `DStorageComBridge::drop` joined `AsyncWorkerPool`. The background worker kept copying up to 512 random bytes into the freed `dst_buf` heap allocation, corrupting the Windows heap / glibc per-thread tcache freelist metadata.

## Fix

1. **`crates/al-hle/src/dstorage_com.rs`:**
   - Wrapped `QueueState` in `QueueSlot { state: Mutex<QueueState>, worker_done_cv: Condvar, closed: AtomicBool }`.
   - Added `QueueSlot::close_and_drain(take_error_event)` called by both `ds_queue_close` and final `ds_release` (`DStorageComKind::Queue`, after releasing `bridge.state` so lock ordering stays deadlock-free): it atomically marks the queue closed, drops unexecuted pending/submitted commands, and blocks on `worker_done_cv` until `worker_active == false`.
   - Added an atomic `closed` check inside the worker's per-command loop (`for cmd in &batch`) so a closed or released queue aborts remaining commands immediately instead of writing to guest destination pointers.
   - Added a panic-safe `WorkerActiveGuard` in `dispatch_queue_batch` and updated normal worker exit paths to clear `worker_active = false` and call `worker_done_cv.notify_all()` atomically under the `QueueSlot` mutex.
   - Scoped `valid_obj(this)` in `ds_release` before `Box::from_raw(this)` so no shared `&DStorageComObject` borrow remains live when reconstructing the `Box`.
2. **`crates/al-hle/tests/entry810_dstorage_winsock_webp_opus_flac_fuzz_hardening.rs`:**
   - Captured `dst_ptr` / `dst_len` once before the fuzz loop, released `queue` before `status` and `factory`, and explicitly dropped `dst_buf` after `f_rel(queue)`.
   - Added regression test `entry843_dstorage_queue_close_and_release_drain_in_flight_memory_writes` which hammers 64 iterations of 48 in-flight 512-byte Memory-to-Memory copies followed immediately by `Close()` or `Release()`, dropping `dst_buf`, reallocating a 512-byte sentinel buffer, and asserting zero late writes.
3. **`unsafe` Audit:**
   - Audited all `unsafe` blocks across `dstorage_com.rs`, `winsock_sandbox.rs`, `wic_webp.rs`, `wic_webp_vp8.rs`, `mfplat_ogg_flac.rs`, and `mfplat_opus*.rs`. Only `dstorage_com.rs` contains production `unsafe` code (`winsock_sandbox.rs`, `wic_webp_vp8.rs`, `mfplat_ogg_flac.rs`, and `mfplat_opus*.rs` have zero `unsafe`, and `wic_webp.rs` only uses `unsafe` in unit test COM stream helpers).

## Verification

- **Pre-fix reproduction:**
  - WSL Linux: crashed with `tcache_thread_shutdown(): unaligned tcache chunk detected` (`SIGABRT`).
  - Windows (`1.98.1-x86_64-pc-windows-gnu`): crashed with `0xC0000005` (`STATUS_ACCESS_VIOLATION`).
- **Post-fix stress & CI verification:**
  - **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot5`):**
    - `entry810_dstorage_winsock_webp_opus_flac_fuzz_hardening`: 10/10 consecutive multi-threaded runs PASS (9/9 each) + 10/10 consecutive `--test-threads=1` runs PASS (9/9 each).
    - `entry746_opus_flac_webp_fuzz_hardening`: PASS (3/3).
    - `entry751_dstorage_d3dcompiler_winsock_fuzz_hardening`: PASS (3/3).
    - `cargo test -p al-hle --lib -j 6 -- dstorage_com`: PASS (4/4).
    - `cargo clippy -p al-hle --all-targets -j 6 -- -D warnings`: PASS.
  - **WSL Linux (`/home/androtim/al-cache/target-wsl-slot5`):**
    - `cargo fmt --all -- --check`: PASS.
    - `entry810_dstorage_winsock_webp_opus_flac_fuzz_hardening`: 10/10 consecutive multi-threaded runs PASS (9/9 each) + 10/10 consecutive `--test-threads=1` runs PASS (9/9 each).
    - `entry746_opus_flac_webp_fuzz_hardening`: PASS (3/3).
    - `entry751_dstorage_d3dcompiler_winsock_fuzz_hardening`: PASS (3/3).
    - `cargo test -p al-hle --lib -j 6 -- dstorage_com`: PASS (4/4).
    - `cargo clippy -p al-hle --all-targets -j 6 -- -D warnings`: PASS.
  - **Repository policy & devlog checks:**
    - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-843`: PASS (1,893 files).
    - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-843`: PASS (48 files).
