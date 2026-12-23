# Entry #650: M12 Prebuilt `jq.exe`, `esbuild.exe`, and `cmake.exe` + Runtime Fixes

**Date:** 2026-12-23
**Branch:** `entry650-m12-prebuilt-jq-esbuild-cmake-and-runtime-fixes`
**Milestone:** M12 (App Compatibility)

## Summary

Tested three unmodified official prebuilt Windows x64 binaries (zero recompilation) directly under `al-run --exec --no-gpu` on Linux WSL: `jq.exe` (`jq-1.8.2`, MIT, C), `esbuild.exe` (`0.28.2`, MIT, Go), and `cmake.exe` (`v4.5.2`, BSD-3-Clause, C++).

- `esbuild.exe` bundled and minified a multi-file TypeScript/ESM project with sourcemaps on the first try, and the generated `dist/bundle.js` ran cleanly under our verified `node.exe v22.24.0`.
- `jq.exe` worked on file arguments and `-n` immediately, but hung when reading from stdin (both piped and file-redirected). Fixed CRT `stdin` reading in `crates/al-runtime/src/linux64_exec.rs`.
- `cmake.exe` passed `--version` and pure scripting commands, but hung on `execute_process` and `cmake -G Ninja` because `al-hle`'s `RegisterWaitForSingleObject` stored wait registrations without ever spawning a wait thread or calling the callback. Implemented real `RegisterWaitForSingleObject`, `UnregisterWait`, and `UnregisterWaitEx` handlers in `crates/al-runtime/src/linux64_exec.rs` and wired them in `crates/al-runtime/src/linux64_exec/symbol_table.rs`.

Zero external crates were added. Only `crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`, `crates/al-runtime/src/linux64_exec/tests.rs`, and this devlog entry were modified.

## Official Binaries

All downloads, fixtures, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w96_650/`.

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `jq.exe` | `jq-1.8.2` | MIT | `1,035,264` B | `a6fc67fedaf9128a3309a1e2ebb8b986aeccf70122ee46d2cb4849e423f0c627` (matches official `sha256sum.txt`) | 10 sections, 1,358 relocs, 3 TLS callbacks, 1,344 SEH entries, 214 imports (`unresolved=0`) |
| `esbuild.exe` | `0.28.2` | MIT | `11,694,592` B | `c7bee37877d0aa6a046e52783fa0a2cf1a9ce5579d68bb3083bda99d4bff18ef` (tarball SRI `sha512-...` matched) | 8 sections, 50,660 relocs, 0 TLS callbacks, 7,949 SEH entries, 50 imports (`unresolved=0`) |
| `cmake.exe` | `v4.5.2` | BSD-3-Clause | `14,343,760` B | `b361b6cd4a59fbc81066214c286e22bdef04baafb29d942aa66620d3a17c11ae` (zip SHA-256 `146cb180...` matched) | 7 sections, 23,502 relocs, 0 TLS callbacks, 27,308 SEH entries, 369 imports (`unresolved=0`) |

## Runtime Fixes (`crates/al-runtime/src/linux64_exec*`)

1. **CRT `stdin` reading (`jq.exe` stdin hang):**
   - Root cause: `read_crt_stream` returned `0` immediately for `stdin` without reading `std::io::stdin()` or setting EOF, `crt_hook_stream_eof` always returned `0` for `stdin`, `crt_hook_stream_read_byte` returned `CrtReadByte::Eof`, and `hle_crt_read` returned `0` for `fd == 0`. Any C program looping on `while (!feof(stdin)) { fread(..., stdin); }` looped forever.
   - Fix: Added `CrtStdinState` (`unget_buf`, `eof`, `err`) on `LinuxExecEnv` and shared helpers `read_crt_stdin_from` / `read_crt_stdin_bytes` that drain LIFO `ungetc` bytes, retry `ErrorKind::Interrupted`, return after the first positive read (avoiding blocking on open pipes), and latch `eof` or `err`. Wired into `read_crt_stream`, `hle_crt_read`, `hle_crt_ungetc`, `hle_crt_ungetwc`, `crt_hook_stream_eof`, `crt_hook_stream_error`, `crt_hook_stream_read_byte`, and `ucrt_hook_clearerr_stream`.
2. **Real `RegisterWaitForSingleObject` / `UnregisterWait` / `UnregisterWaitEx` (`cmake.exe` hang):**
   - Root cause: `crates/al-hle/src/win64_os_ext/alacritty_ext.rs` stored `RegisterWaitForSingleObject` registrations in a map without spawning a wait thread or calling the callback. When CMake's `libuv` spawned child processes (`execute_process` and `ninja.exe --version` during `-G Ninja` configure), the child exited `0` and all stdout arrived, yet the parent never received its exit callback and hung until timeout.
   - Fix: Extracted `wait_single_object_once` (shared with `hle_wait_for_single_object` semantics for terminated threads, child processes, and threading sync objects) and added `hle_register_wait_for_single_object`, `hle_unregister_wait`, and `hle_unregister_wait_ex` in `crates/al-runtime/src/linux64_exec.rs`, wired in `crates/al-runtime/src/linux64_exec/symbol_table.rs` for `kernel32.dll` and `kernelbase.dll`. Wait threads install `GuestTeb` + `GuestThreadGuard`, poll in 20 ms slices so cancellation and guest exit stop cleanly, invoke the guest callback with `timer_or_wait_fired = 0` (signaled) or `1` (timeout), honor `WT_EXECUTEONLYONCE`, block on `UnregisterWaitEx(h, INVALID_HANDLE_VALUE)`, and signal a completion event if provided.
3. **Unit tests (`crates/al-runtime/src/linux64_exec/tests.rs`):**
   - `crt_stdin_state_reads_ungetc_eof_interrupted_and_error`: covers `Interrupted` retry, partial chunk return, LIFO `ungetc` draining, EOF latching, and error latching.
   - `register_wait_for_single_object_signals_timeout_and_unregister_ex`: covers symbol resolution on `kernel32.dll` and `kernelbase.dll`, signaled callback (`0`), timeout callback (`1`), `WT_EXECUTEONLYONCE`, blocking `UnregisterWaitEx`, and invalid-handle error on double unregister.

## Live Run Results (`al-run --exec --no-gpu`, `timeout 15s`)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `jq.exe --version` | `0` (`crt_exit`) | `67` / `0` | `0` | `455.84 ms` | `jq-1.8.2` |
| `jq.exe -S '{...}' inventory.json` | `0` (`crt_exit`) | `15864` / `0` | `0` | `394.95 ms` | `active_count=5`, `total_value=382.5`, sorted names, grouped `by_cat` |
| `jq.exe -c --argjson min 20 '...' inventory.json` | `0` (`crt_exit`) | `14756` / `0` | `0` | `410.20 ms` | `[{"id":102,"price":42.0},{"id":104,"price":85.0},{"id":106,"price":24.5}]` |
| `jq.exe -n 1+2` | `0` (`crt_exit`) | `14158` / `0` | `0` | `1633.63 ms` | `3` |
| `cat inventory.json \| jq.exe -r` (string interpolation) | `0` (`crt_exit`) | `14987` / `0` | `0` | `1613.43 ms` | `105:Epsilon Cable`, `106:Zeta Adapter` |
| `cat inventory.json \| jq.exe -r ".notes[0]"` (UTF-8) | `0` (`crt_exit`) | `14469` / `0` | `0` | `269.41 ms` | `café edition` |
| `cat inventory.json \| jq.exe -c` (unique tags) | `0` (`crt_exit`) | `14622` / `0` | `0` | `197.57 ms` | `["aluminum","braided","i2c","large","low-power","metal","pd","small","usb-c"]` |
| `esbuild.exe --version` | `0` (`ExitProcess`) | `462` / `0` | `0` | `3595.72 ms` | `0.28.2` |
| `esbuild.exe src/index.ts --bundle --minify --sourcemap --platform=node --target=es2022 --outfile=dist/bundle.js` | `0` (`ExitProcess`) | `1513` / `0` | `0` | `2439.35 ms` | Emitted `dist/bundle.js` (`1,173` B) and `dist/bundle.js.map` (`4,357` B) |
| `node.exe dist/bundle.js` (`v22.24.0`, default JIT) | `0` (`ExitProcess`) | `43549` / `0` | `0` | `1235.03 ms` | `REPORT:ESBUILD_OK`, `TOTAL:$382.50`, hardware `$163.00`, electronics `$157.50`, accessories `$62.00` |
| `cmake.exe --version` | `0` (`ExitProcess`) | `7225` / `0` | `0` | `10153.24 ms` | `cmake version 4.5.2` (clean after full `share/` extraction) |
| `cmake.exe -P script.cmake` (math/string/list/file/SHA-256/`execute_process`) | `0` (`ExitProcess`) | `9772` / `0` | `0` | `2063.44 ms` | `MATH_CALC=123`, `STR_LEN=35`, `LIST_SORTED=alpha,beta,mango,zebra`, `FILE_SHA256=d1e2049a...` (matched host `sha256sum`), `EXEC_RC=0`, `EXEC_VER=cmake version 4.5.2`, `ALL_CMAKE_SCRIPT_CHECKS_PASSED` |
| `cmake.exe -G Ninja -S proj -B build -DCMAKE_MAKE_PROGRAM=D:/ninja.exe` | `0` (`ExitProcess`) | `33979` / `0` | `0` | `6771.00 ms` | `-- Configuring done (4.9s)`, `-- Generating done (0.5s)`; generated `build/build.ninja`, `CMakeCache.txt`, `cmake_install.cmake`, and `build/generated/info.txt` |

### Note on `cmake.exe --build build`

`cmake.exe --build build` spawned `D:/ninja.exe` cleanly (`exit_code=1`, `hle_errors=0`, `wx_violations=0`). Ninja then attempted to execute `"T:\bin\cmake.exe --regenerate-during-build -SD:\proj -BD:\build"`, which was denied with `ERROR_ACCESS_DENIED` (`ninja: fatal: CreateProcess: Access is denied.`) because `T:\bin\cmake.exe` is outside the sandboxed child `D:\` root. That is expected sandbox isolation; configure (`-G Ninja`) and `execute_process` both succeeded cleanly.

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-runtime --lib -q`: passed (`246 passed; 0 failed; 2 ignored; 14.17s`)
  - `cargo run -p xtask -- policy`: passed (`1253` files scanned)
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated)
