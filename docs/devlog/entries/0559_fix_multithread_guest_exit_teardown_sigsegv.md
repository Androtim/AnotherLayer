# Entry 0559: Fix Multithreaded Guest Exit Teardown SIGSEGV (Winsock Exit Signaling and Unmap Safety)

Date: 2026-12-22
Branch: `entry559-fix-multithread-guest-exit-teardown-sigsegv` (base `96d01f8`)

## Summary

In Entry 0558, official `wolfpld/tracy` (`tracy_profiler_test.exe`) completed all 512 instrumented zones, QPC timing, and LZ4 checks, and exited 0 under `gdb` (5/5), yet crashed intermittently with `SIGSEGV` (signal 11 / rc=139) after `main()` returned on fast direct runs.

Reproducing the failure with redirected stdout/stderr reproduced it reliably: **9/10 baseline runs crashed with `SIGSEGV` (rc=139)** after stalling for ~2.48s. Attaching `gdb` to the exact failing path caught Tracy's background profiler worker thread (`al-guest-worker`) still executing inside the guest PE64 image at `base + 0x168a0` (right after a `WSAPoll` call in `ListenSocket::Accept`) after `ws2_32.dll=223` calls.

Three root causes combined to produce this crash for any multithreaded Win64 app with background socket threads:

1. `WinsockSandbox` had no process-exit signal (`signal_process_exit`), so `wake_all_for_process_exit()` woke `ThreadingRuntime`, `AsyncIoRuntime`, suspended threads, and critical sections, yet left threads waiting in `WSAPoll`, `select`, `accept`, `recv`, and `recvfrom` blocking normally.
2. `hle_ws2_wsa_poll` (in `crates/al-hle/src/win64_os_ext/cli_batch_ext.rs`) and `hle_ws2_accept`, `hle_ws2_select`, `hle_ws2_recv`, `hle_ws2_recvfrom`, and `hle_ws2_accept_entry336` (in `crates/al-runtime/src/linux64_exec.rs` and `symbol_table.rs`) did not exit cooperatively when `guest_exited` was already set. In addition, `hle_ws2_wsa_poll` held an `RwLock` read guard on `attached_winsock` across the blocking `ws.poll(...)` call, which would starve or deadlock `detach_runtime_hooks()` on exit.
3. After the 2000ms bounded wait on `env.active_workers` in `linux64_exec.rs`, teardown unconditionally dropped `mapped`, `thunk_arena`, `sidecar_arena`, `seh_table`, and `seh_dispatch_guard` even when `remaining_workers > 0`, unmapping guest code right out from under live background worker threads.

## Changes

- `crates/al-hle/src/winsock_sandbox.rs`:
  - Added `WSAEINTR` (`10004`), `exiting: AtomicBool`, `signal_process_exit(&self)`, and `is_process_exiting(&self) -> bool`, matching `ThreadingRuntime` and `AsyncIoRuntime`.
  - Checked `self.exiting` inside the wait loops of `accept`, `recv`, `recvfrom`, `select`, and `poll`, returning `Err(WSAEINTR)` immediately on process exit.
  - Added unit test `signal_process_exit_wakes_poll_select_accept_recv_and_recvfrom`.
- `crates/al-hle/src/win64_os_ext/cli_batch_ext.rs`:
  - Added `exit_if_process_exiting: Option<fn()>` to `CliBatchRuntimeHooks`.
  - Updated `hle_ws2_wsa_poll` to clone the attached `Arc<WinsockSandbox>` and drop the `RwLock` read guard before calling `ws.poll(...)`, and to invoke `exit_if_process_exiting` only after all local Rust locks and `Vec` buffers are dropped.
  - Added unit test `wsa_poll_wakes_on_process_exit_and_invokes_exit_hook_without_holding_locks`.
- `crates/al-runtime/src/linux64_exec.rs` and `crates/al-runtime/src/linux64_exec/symbol_table.rs`:
  - Called `self.winsock.signal_process_exit()` inside `LinuxExecEnv::wake_all_for_process_exit()`.
  - Added cooperative process-exit checks (dropping `env` and local buffers before calling `exit_current_guest_thread`) to `hle_ws2_accept`, `hle_ws2_select`, `hle_ws2_recv`, `hle_ws2_recvfrom`, and the `AF_UNIX` branch of `hle_ws2_accept_entry336`.
  - Wired `cli_hook_exit_if_process_exiting` into `LINUX_CLI_BATCH_EXT_HOOKS`.
  - Guarded teardown in `linux64_exec.rs` using `remaining_workers`: when `remaining_workers == 0`, everything unmaps and drops normally with zero leaks; if a rogue worker thread ever misses the 2000ms exit deadline, `mapped`, `thunk_arena`, `sidecar_arena`, `seh_table`, and `seh_dispatch_guard` are retained via `std::mem::forget` instead of unmapping guest code under a live thread.
  - Added unit test `entry559_multithread_guest_exit_unblocks_wsa_poll_worker`.

## Verification

- Baseline (`tracy_profiler_test.exe`, 10 direct runs with redirected stdout/stderr): **1/10 pass, 9/10 `SIGSEGV` (rc=139)**, ~2.48s wall time (`ws2_32.dll=223` in gdb repro).
- Fixed (`tracy_profiler_test.exe`, 20 consecutive direct runs with redirected stdout/stderr): **20/20 pass (rc=0)**, `0.42s-0.54s` elapsed, `ws2_32.dll=11` on every run (worker exited immediately on teardown instead of spinning through the 2000ms deadline).
- Multithreaded and desktop/audio spot-checks:
  - `zig_mt_workstation.exe`: **10/10 pass (rc=0)**, `exit_code=0 (ExitProcess)`, `wx_violations=0`
  - `libvpx_vp9_viewer.exe`: **pass (rc=0)**, `decoded=8/8 bytes=17687 psnr=48.58`, `exit_code=0 (crt_exit)`
  - `putty.exe`: **pass (rc=0)**, `hle_calls=12579`, `hle_errors=0`, `live_com_leaked=0`, `wall=310.57ms`
  - `audio_decoders_probe.exe`: **pass (rc=0)**, `xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`
- WSL checks:
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings)
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`, `0.03s`)
  - `cargo test -p al-runtime --lib entry559_multithread_guest_exit_unblocks_wsa_poll_worker`: PASS (`1 passed`, `0.11s`)
  - `cargo test -p al-hle --lib -j 2 -q`: PASS (`1032 passed; 0 failed; 1 ignored`, `10.86s`, 0 SIGSEGVs)
- Windows checks (`RUSTUP_TOOLCHAIN=1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`):
  - `cargo run -p xtask -- policy`: PASS (`1134 files scanned`)
  - `cargo run -p xtask -- devlog-check`: PASS (`48 progress/trace files validated`)
