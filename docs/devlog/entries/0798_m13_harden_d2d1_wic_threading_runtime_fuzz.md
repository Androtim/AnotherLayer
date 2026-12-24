# Entry #798: M13 Hardening Audit & 4x 1,000-Case Fuzz Harnesses for `d2d1_com`, `wic_com`, `threading`, and `runtime`

**Date:** 2026-12-24
**Branch:** `entry798-m13-harden-d2d1-wic-threading-runtime-fuzz`
**Milestone:** M13 (defensive COM/ABI, software rasterizer, imaging codec, threading, and HLE runtime hardening across `d2d1_com.rs`, `wic_com.rs`, `threading.rs`, and `runtime.rs`, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

1. **`crates/al-hle/src/d2d1_com.rs` (8 bugs fixed):**
   - Fixed `i64::MAX + 1` overflow panic in `PixelSurface::linear_axis` for `D2D1_EXTEND_MODE_WRAP` / `D2D1_EXTEND_MODE_MIRROR` on extreme finite coordinates (`>= 9.22e18`) by reducing coordinates with `rem_euclid` in `f64` and using `saturating_add(1)`.
   - Added a `D2D1_MAX_GEOMETRY_NODES` (16,384) visit budget to `flatten_geometry_inner` so exponential `GeometryGroup` DAGs with empty leaf geometries terminate quickly instead of traversing `fanout^31` nodes.
   - Tracked `depth` on `GeometryData` and rejected `CreateGeometryGroup` / `CreateTransformedGeometry` exceeding `D2D1_MAX_GEOMETRY_DEPTH` (32) at creation time, preventing recursive `Drop` stack overflows on deep wrapper chains.
   - Replaced `std::slice::from_raw_parts(string, capped_len)` in `rt_draw_text_impl` with unaligned `ptr::read_unaligned` reads so odd-aligned guest UTF-16 pointers cannot panic or trigger UB.
   - Capped `RenderTargetState::clip_stack` at `D2D1_MAX_CLIP_DEPTH` (64) with balanced `clip_overflow_depth` tracking (saved/restored across `PushLayer`/`PopLayer`).
   - Bounded the global `hwnd_frames()` cache to `D2D1_MAX_HWND_FRAMES` (64) entries with eviction on new HWNDs so repeated distinct-HWND draws cannot grow memory without limit.
   - Capped `count` to `D2D1_MAX_PATH_POINTS` in `sink_add_beziers_impl` and `sink_add_qbeziers_impl` so NaN/Inf figures cannot stall or read past bounds when `flatten_cubic`/`flatten_quadratic` emit zero points.
   - Added alignment checks in `valid_d2d1_obj`, finite-check fallback for `miter_limit` in `rt_draw_rect_impl`/`rt_draw_geometry_impl`, and all-component finiteness checks in `D2d1Matrix3x2F::invert`.

2. **`crates/al-hle/src/wic_com.rs` (8 bugs fixed):**
   - Replaced unconditional `fetch_sub(1)` in `wic_release` with a `compare_exchange_weak` loop that guards against refcount `0` underflow/double-free and keeps saturated `u32::MAX` counts pinned.
   - Added `read_guest_vtable_slot` validation in `SendStreamPtr::drop`, `read_all_from_istream`, `write_all_to_istream`, `read_bitmap_source`, and `wic_encoder_initialize` so NULL or invalid guest vtable slots fail cleanly instead of causing UB/crashes (and non-seekable `ISequentialStream`s skip `Seek` safely).
   - Fixed `frame_encode_vtable` slot 5 (`IWICBitmapFrameEncode::SetResolution`), which previously routed to `wic_bitmap_set_resolution` and always failed with `E_NOINTERFACE`, by wiring it to a dedicated `wic_frame_encode_set_resolution`.
   - Enforced single-initialization (`WINCODEC_ERR_WRONGSTATE`) across all four `IWICStream::InitializeFrom*` methods, cleared `write_path`/`dirty` on non-filename init, and made `wic_stream_write` return `S_OK` immediately on `cb == 0` without resizing up to `pos`.
   - Replaced the non-separable 2D nested Fant scaling loop in `DecodedImage::scale` and `ExtImage::scale` with a 2-pass separable filter choosing the smaller intermediate dimension (`min(dw*sh, sw*dh)`), eliminating quadratic CPU blowups on anisotropic scales (such as `1x16384 -> 16384x1`).
   - Added `committing` lock state in `wic_encoder_commit` and re-checked `Option::is_some()` under lock in `wic_converter_initialize`, `wic_scaler_initialize`, `wic_clipper_initialize`, and `wic_flip_rotator_initialize` to close concurrent TOCTOU double-commit/double-init races.
   - Enforced `IWICBitmap::Lock` read/write exclusivity (`WINCODEC_ERR_ALREADYLOCKED`) with active lock counters decremented on `WicBitmapLockState::drop`.
   - Eliminated partial state mutation on error in `wic_frame_encode_write_pixels` and `wic_frame_encode_write_source`, and validated source dimensions/buffer length before the `ROTATE_0` fast path in `DecodedImage::flip_rotate` and `ExtImage::flip_rotate`.

3. **`crates/al-hle/src/threading.rs` (8 bugs fixed):**
   - Added `alloc_sync_handle` skipping `0`, `u64::MAX`, and `u64::MAX - 1` (`GetCurrentThread()` pseudo-handle) across all handle-allocating APIs.
   - Enforced `MAX_SYNC_OBJECTS` under the `sync_objects` lock in `open_thread` and `create_mutex`, and pruned exited spawned threads from `tid_map` so `open_thread` never fabricates detached, never-signaling handles for exited threads.
   - Added a `ThreadExitGuard` `Drop` guard in `spawn_thread` so panicking guest threads still clean up TLS/FLS, prune `tid_map`, abandon owned mutexes, mark `completed = true`, and wake waiters.
   - Tracked live mutex weak references in `all_mutexes` so `abandon_owned_mutexes` still abandons and wakes waiters on mutexes whose handles were closed before owner thread exit.
   - Updated `wait_for_multiple_objects(..., wait_all = true, ...)` to reject duplicate handles and `DuplicateHandle` aliases with `WAIT_FAILED` per Win32 rules.
   - Applied `truncate_utf8_bytes(..., MAX_MUTEX_NAME_BYTES)` in `open_mutex` to match `create_mutex` lookups for long mutex names.
   - Tracked `async_in_progress` in `InitOnceInner` to reject invalid synchronous/async mixing in `init_once_begin_initialize` instead of deadlocking.
   - Updated `delete_fiber` to clear `thread_current_fiber` entries across all threads (`retain`), preventing stale fiber IDs after cross-thread deletion.

4. **`crates/al-hle/src/runtime.rs` (7 bugs fixed):**
   - Hardened `validate_sandbox_guest_path` to reject mixed-slash NT device paths (`\??/...`, `/??\...`) after slash normalization, bare drive-relative paths (`"C:"`), and ASCII DEL (`0x7F`).
   - Fixed `xmem_query_title_memory(None)` double-counting `self.allocated_bytes`.
   - Added `consumed` tracking and automatic reclamation of consumed `XAsyncBlock` entries when `async_blocks` reaches `MAX_ASYNC_BLOCKS`, preventing permanent `XAsync` exhaustion.
   - Bounded `task_queues` to `MAX_TASK_QUEUES` (1,024) with empty-queue eviction and made `dstorage_get_factory` return the process-wide singleton factory handle.
   - Enforced `MAX_XASYNC_PAYLOAD_BYTES` on `XTaskQueueSubmitCallback` dispatch and worker completion, and added a `Drop` guard in `xtask_queue_submit_callback` so panicking callbacks wake `xasync_wait` with `E_FAIL` instead of hanging forever.
   - Reclaimed freed VA space in `xmem_free` (resetting `next_va` when allocations are empty or freeing the top bump block).

## New Regression & 4x 1,000-Case Fuzz Suite

Added 11 tests (7 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses) in `crates/al-hle/tests/entry798_d2d1_wic_threading_runtime_fuzz_hardening.rs`:

- `entry798_d2d1_linear_axis_extreme_coord_and_matrix_invert_nan`
- `entry798_d2d1_geometry_dag_budget_depth_cap_clip_cap_and_unaligned_text`
- `entry798_wic_fant_anisotropic_scale_and_flip_rotate_validation`
- `entry798_wic_com_null_vtable_slot_frame_encode_set_resolution_stream_reinit_and_lock`
- `entry798_threading_wait_all_duplicates_open_mutex_init_once_and_fiber_delete`
- `entry798_threading_spawn_panic_abandons_closed_handle_mutex_and_completes_thread`
- `entry798_runtime_path_bypass_xmem_accounting_va_reclaim_and_async_reclamation`
- `entry798_fuzz_1000_d2d1_geometry_bitmap_brush_draw_ops` (1,000/1,000 ok)
- `entry798_fuzz_1000_wic_decoders_transforms_streams` (1,000/1,000 ok)
- `entry798_fuzz_1000_threading_sync_wait_tls_fls_init_once_fibers` (1,000/1,000 ok)
- `entry798_fuzz_1000_runtime_paths_xmem_xasync_dispatch_tables` (1,000/1,000 ok)

## Verification

- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --test entry798_d2d1_wic_threading_runtime_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry798_d2d1_wic_threading_runtime_fuzz_hardening -j 2 -- --nocapture`: PASS (11/11, including 4,000/4,000 fuzz cases with 0 panics and 0 leaks).
  - `cargo test -p al-hle --lib -j 2 -- d2d1 wic threading runtime`: PASS (86/86).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo clippy -p al-hle --test entry798_d2d1_wic_threading_runtime_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry798_d2d1_wic_threading_runtime_fuzz_hardening -j 2 -- --nocapture`: PASS (11/11).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-798`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-798`: PASS.
