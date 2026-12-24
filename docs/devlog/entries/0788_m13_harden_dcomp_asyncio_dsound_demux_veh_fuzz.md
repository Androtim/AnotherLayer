# Entry 0788: M13 Harden DirectComposition, Async I/O / IOCP, DirectSound, Media Demuxer, and VEH + 4x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-24
**Branch:** `entry788-m13-harden-dcomp-asyncio-dsound-demux-veh-fuzz`
**Milestone:** M13 (Hardening of DirectComposition COM, Async I/O / IOCP, DirectSound COM, ISO BMFF / Y4M demuxer, and VEH/VCH runtime in `crates/al-hle`)

## Summary

Audited five core runtime and media modules in `crates/al-hle/src/` (`dcomp_com.rs`, `async_io.rs`, `audio_dsound.rs`, `mfplat_demux.rs`, and `veh.rs`) for panics, out-of-bounds memory writes, integer overflows and wraparounds, memory-amplification bombs, unbounded queues and object tables, invalid or non-canonical guest pointers, and recursive stack overflows. Fixed every real bug found with strict resource caps, checked and saturating arithmetic, pointer and COM type validation, and recursion guards, keeping zero external crates in `Cargo.lock`. Added `crates/al-hle/tests/entry788_dcomp_asyncio_dsound_demux_veh_fuzz_hardening.rs` with five targeted regression tests covering every bug fixed plus four deterministic 1,000-case `SplitMix64` fuzz harnesses (4,000 total fuzz cases).

## Key Hardening Fixes

### DirectComposition COM (`crates/al-hle/src/dcomp_com.rs`)
- Added strict per-device resource and tree bounds: `MAX_DCOMP_TARGETS = 1,024`, `MAX_DCOMP_VISUALS = 16,384`, `MAX_DCOMP_CHILDREN_PER_VISUAL = 4,096`, `MAX_DCOMP_TREE_DEPTH = 128`, `MAX_DCOMP_SURFACE_DIM = 16,384`, and `MAX_DCOMP_TRANSFORM_GROUP_ITEMS = 1,024`.
- Tracked `parent` links on `DcompVisualState` and enforced ancestor depth + subtree height checks in `vis_add_visual_impl` so grafting deep chains cannot exceed `MAX_DCOMP_TREE_DEPTH`. Bounded `DcompDeviceState::commit` traversal by depth and visited node count.
- Validated surface dimensions (`CreateSurface` rejects `0` or `> MAX_DCOMP_SURFACE_DIM`; `CreateVirtualSurface` permits `0` up to `MAX_DCOMP_SURFACE_DIM`), rejected `0` / `u64::MAX` in `CreateTargetForHwnd` and `CreateSurfaceFromHandle`, validated `items` pointer and `count` in `CreateTransformGroup`, and rejected non-null invalid or non-canonical content pointers in `SetContent`.
- Replaced unchecked `fetch_sub(1)` in `release_impl` with a CAS loop that stops at `0`, validated vtable and method pointers in `addref_com_raw` / `release_com_raw`, and switched COM out-pointer writes to `ptr::write_unaligned`.

### Async Overlapped I/O and IOCP (`crates/al-hle/src/async_io.rs`)
- Stopped an unbounded completion-queue OOM bomb by capping `IocpPortState::push` at `MAX_IOCP_QUEUE_LEN = 8,192` packets per port, returning `ERROR_NOT_ENOUGH_MEMORY` (`8`) from `post_queued_completion_status` when full. Added `MAX_IOCP_PORTS = 1,024`, `MAX_PENDING_IO_REQUESTS = 4,096`, and `MAX_OVERLAPPED_READ_BYTES = 64 MiB`.
- Added checked `offset.checked_add(max_bytes)` and `max_bytes <= MAX_OVERLAPPED_READ_BYTES` validation in `read_file_overlapped`, and capped initial `Vec::with_capacity` in `execute_read_task` to the remaining bytes in the file so large read requests on small files do not over-allocate.
- Fixed an unchecked `Instant::now() + Duration::from_millis(...)` deadline addition in `get_overlapped_result` using `checked_add`, and notified pending overlapped request condvars inside `signal_process_exit`.
- Clamped `AsyncIoManager::with_workers` to `1..=MAX_IOCP_CONCURRENCY`, guarded handle allocation against `0` / `INVALID_HANDLE_VALUE` / collisions, clamped `get_queued_completion_status_ex` batch size, and rejected `0` / `INVALID_HANDLE_VALUE` in `cancel_io` and `cancel_io_ex`.

### DirectSound COM (`crates/al-hle/src/audio_dsound.rs`)
- Stopped an unbounded memory-overwrite hazard in `dsb_set_fx`, `dsb_acquire_resources`, and `dscb_get_fx_status` (where a huge `count` wrote arbitrary `u32` values past guest buffers) by enforcing `MAX_DSOUND_FX_COUNT = 64` and validating `desc` and `result_codes` pointers.
- Added x86_64 canonical upper-bound pointer validation (`<= 0x0000_7FFF_FFFF_FFFF`) to `valid_ptr` / `valid_mut_ptr`, enforced alignment and `ptr::read_unaligned` magic checks in `as_ds_obj`, and wrapped `parse_wave_format_ex` with `parse_dsound_wave_format` so non-canonical format pointers are rejected before dereference.
- Replaced wrapping `fetch_add` / `fetch_sub` in `ds_add_ref` and `ds_release` with saturating CAS loops, enforced exact `DsObjectPayload` variant checks across all device, buffer, capture device, and capture buffer methods, and rejected primary buffer duplication.
- Hardened `dsb_lock`, `dscb_lock`, `dsb_unlock`, `dscb_unlock`, and `dsb_set_current_position` with strict `offset < total`, `bytes > 0 && bytes <= total`, `base.checked_add(total)`, non-null `pp2`/`plen2` pointer checks, and `ptr::write_unaligned`.
- Fixed ring-cursor wraparound math in `DsBufferState::current_cursors` and `DsCaptureBufferState::current_cursor` to avoid `wrapping_add` modulo jumps and guard finite non-negative elapsed time. Added per-device live buffer count guards (`MAX_DSOUND_BUFFERS_PER_DEVICE = 256`, `MAX_DSOUND_CAPTURE_BUFFERS_PER_DEVICE = 64`).

### ISO BMFF (MP4) and Y4M Demuxer (`crates/al-hle/src/mfplat_demux.rs`)
- Stopped a 12-byte `stsz` fixed-size memory-amplification bomb (where `fixed_size = 1, sample_count = 1,000,000` allocated 8 MiB per track before checking `stsc`/`stco`) by parsing `stsc` and chunk offsets first, computing O(stsc.len()) sample capacity and per-chunk fixed-size byte bounds, and enforcing a container-wide `MAX_MP4_TOTAL_SAMPLES = 1,000,000` budget across tracks.
- Fixed real debug-build integer overflow panics and negative timestamp wraparounds in `ParsedY4m::duration_100ns`, `frame_timestamp_100ns`, and `frame_duration_100ns` using `u128` checked arithmetic (`scaled_ticks_to_100ns`) and `.min(i64::MAX as u64)` saturation.
- Capped child boxes per container (`MAX_BOXES_PER_CONTAINER = 65,536`), total `trak` boxes inspected (`MAX_MP4_TRACKS = 64`), and Y4M frames (`MAX_Y4M_FRAMES = 1,000,000`).

### Vectored Exception and Continue Handling (`crates/al-hle/src/veh.rs`)
- Added registration caps `MAX_VEH_HANDLERS = 256` and `MAX_VCH_HANDLERS = 256` returning `VehHandle::NULL` when full, plus collision checks in handle allocation.
- Added a dedicated thread-local `ContinueNestDepthGuard` (`MAX_NESTED_EXCEPTION_DEPTH = 16`) in `dispatch_continue_handlers` so directly recursive continue handlers trip `VehDispatchResult::NestedRecursionGuarded` cleanly instead of overflowing the thread stack.

## New Tests

- `crates/al-hle/tests/entry788_dcomp_asyncio_dsound_demux_veh_fuzz_hardening.rs`:
  - `regression_dcomp_tree_depth_cap_surface_handle_content_and_target_limits`
  - `regression_async_io_queue_cap_offset_overflow_max_bytes_and_invalid_handles`
  - `regression_dsound_fx_cap_non_canonical_ptrs_lock_bounds_and_capture_unlock`
  - `regression_mfplat_demux_stsz_bomb_y4m_timestamp_overflow_and_trak_cap`
  - `regression_veh_handler_caps_and_recursive_continue_dispatch_guard`
  - `fuzz_1000_dcomp_visual_tree_and_com_ops` (1,000 deterministic cases)
  - `fuzz_1000_async_io_iocp_and_veh_sequences` (1,000 deterministic cases)
  - `fuzz_1000_dsound_format_lock_unlock_and_capture_ops` (1,000 deterministic cases)
  - `fuzz_1000_mfplat_demux_mp4_and_y4m_containers` (1,000 deterministic cases)

## Files Changed

- `crates/al-hle/src/dcomp_com.rs`
- `crates/al-hle/src/async_io.rs`
- `crates/al-hle/src/audio_dsound.rs`
- `crates/al-hle/src/mfplat_demux.rs`
- `crates/al-hle/src/veh.rs`
- `crates/al-hle/tests/entry788_dcomp_asyncio_dsound_demux_veh_fuzz_hardening.rs`
- `docs/devlog/entries/0788_m13_harden_dcomp_asyncio_dsound_demux_veh_fuzz.md`

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry788_dcomp_asyncio_dsound_demux_veh_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry788_dcomp_asyncio_dsound_demux_veh_fuzz_hardening -j 2 -- --nocapture`: PASS (9 passed, 0 failed in 0.02s).
  - `cargo test -p al-hle --lib -j 2 -- dcomp async_io dsound demux veh`: PASS (48 passed, 0 failed in 0.42s).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo clippy -p al-hle --test entry788_dcomp_asyncio_dsound_demux_veh_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry788_dcomp_asyncio_dsound_demux_veh_fuzz_hardening -j 2 -- --nocapture`: PASS (9 passed, 0 failed in 0.03s).
- **Policy & Devlog Checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-788`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-788`: PASS.
