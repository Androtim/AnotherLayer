# Entry #673: M12 Prebuilt `wabt`, `wasmtime.exe` (Cranelift JIT), and `sd.exe` on Linux

**Date:** 2026-12-23
**Branch:** `entry673-m12-prebuilt-wabt-wasmtime-sd-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and executed unmodified official prebuilt Windows x64 binaries (zero recompilation, zero new external crates) under `al-run --exec <exe> --no-gpu` on Linux WSL, and fixed an unmapped POSIX path bug in `GetFinalPathNameByHandleW` inside `crates/al-hle/src/win64_os_ext/godot_batch3.rs`:

- **`WebAssembly/wabt` `1.0.42` (Apache-2.0, C++):** `wat2wasm.exe`, `wasm-validate.exe`, and `wasm2wat.exe` all ran cleanly on the first try (`exit_code=0`, `hle_errors=0`, `wx_violations=0`). Assembled `fib.wat`, `sum.wat`, and `hello_wasi.wat`, validated each `.wasm`, disassembled `fib.wasm` back to `fib_rt.wat`, re-assembled `fib_rt.wasm`, and verified a byte-for-byte identical 61-byte round-trip (`sha256: a5923e0c5eb9c40fbad678aed3b21823b2e1ce9c9081118f90c0444f26ebacdb`). An intentionally ill-typed `bad.wat` correctly reported a type mismatch and exited `1`.
- **`bytecodealliance/wasmtime` `v52.0.1` (Apache-2.0, Rust + Cranelift JIT):** Passed `--version`, live Cranelift JIT execution (`--invoke fib fib.wasm 12` -> `144`, `--invoke fib fib.wasm 20` -> `6765`, `--invoke sum_to sum.wasm 100` -> `5050`), WASI Preview 1 `fd_write` (`run hello_wasi.wasm` -> `hello from wasmtime wasi`), and AOT compilation + execution (`compile fib.wasm -o fib.cwasm`, `13,688` B, then `run --allow-precompiled --invoke fib fib.cwasm 12` -> `144`). Zero HLE errors and zero W^X violations across up to `21,627` HLE calls per run.
- **`chmln/sd` `v1.1.0` (MIT, Rust MSVC; binary reports `sd 1.0.0`):** Passed `--version`, stdin regex capture groups (`hello (\w+) (\d+)` -> `$1:$2`), stdin literal `-F` replacement with regex metacharacters (`a.b[0]` -> `x+y`), preview mode (`-p`), and in-place `-F` and regex edits when run from the target file's directory (`exit_code=0`, `hle_errors=0`, `wx_violations=0`).

Cross-directory in-place `sd.exe` runs (for example, CWD `/tmp` targeting `/mnt/d/.../sample_from_tmp.txt`, or CWD `/mnt/d/...` targeting `/tmp/sample_cross.txt`) uncovered two layered bugs:
1. **Fixed in `crates/al-hle/src/win64_os_ext/godot_batch3.rs`:** `format_final_path_for_win32` unconditionally prefixed unmapped host POSIX paths with a fabricated `Z:` drive letter (`\\?\Z:\mnt\d\...`). When `sd.exe` passed that path back to `CreateFileW` to create a sibling temporary file, `al-runtime` treated `Z:` as an unmounted Win32 drive and failed immediately with `ERROR_ACCESS_DENIED (5)` at `/__al_invalid_guest_path__`. Updating `format_final_path_for_win32` to preserve unmapped POSIX paths as `\\?\\<posix>` (matching the contract already documented in `crates/al-runtime/src/linux64_exec.rs` `normalize_guest_path`) lets `sd.exe` create and write the complete replaced temporary file (verified `63` bytes with `foo_bar=9001`).
2. **Remaining out-of-scope blocker in `crates/al-runtime/src/linux64_exec.rs`:** On cross-directory runs, after creating and writing the temporary file, `sd.exe` calls `SetFileInformationByHandle` (instead of `MoveFileExW`) to persist the file onto the target path, and `al-runtime` returns `ERROR_ACCESS_DENIED (5)` (`failed to move file: failed to persist temporary file: Access is denied. (os error 5)`). By contrast, when CWD matches the target directory, trace comparison (`sd_ok_trace.json` vs `sd_fail_trace.json`) shows `sd.exe` calls `MoveFileExW` and exits `0`. `crates/al-runtime/` is outside strict `win64_os_ext/` file scope, so no edit was made there.

## HLE Changes (`crates/al-hle/src/win64_os_ext/godot_batch3.rs`)

- Updated `format_final_path_for_win32` so `VOLUME_NAME_DOS` keeps `\\?\<drive>:\...` for paths with a Win32 drive letter (mounted VFS paths) and emits `\\?\\<path>` for unmapped host POSIX paths instead of synthesizing an unmounted `Z:` drive letter. `VOLUME_NAME_GUID`, `VOLUME_NAME_NT`, and `VOLUME_NAME_NONE` formats remain unchanged.
- Added unit test `godot_batch3::tests::format_final_path_preserves_unmapped_posix_and_win32_drives` covering all four `VOLUME_NAME_*` modes on `/tmp/sample_cross.txt` and `C:\work\hello.txt`.

## Official Binaries

All downloads, fixtures, traces, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w102_673/`.

- `wabt.tar.gz` (`wabt-1.0.42-windows-x64.tar.gz`, `6,519,558` B): `62f1eb2b51aa57cf0f0b8ba333bf2c72a049930aa9c5de01dcad271c4fe48c88`
- `wasmtime.zip` (`wasmtime-v52.0.1-x86_64-windows.zip`, `12,380,631` B): `7dd398f6c5347d5f0b421fb13c3805ee0e1c08198d2fc499cdcedb539bb986c6`
- `sd.zip` (`sd-v1.1.0-x86_64-pc-windows-msvc.zip`, `888,027` B): `59837c2e7c911099aca1cc46b663bcdc5a949fd3e9fbbaf34fc73e5d5d71007c`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `wat2wasm.exe` | `1.0.42` | Apache-2.0 | `1,423,872` B | `d5d742cb997c15ecc050fa64296bb72f53d005235e8fac66b14f3549d8567e6d` | 6 sections, 4,938 relocs, 0 TLS, 2,078 SEH, 82 imports (`hle=8 host=74 unresolved=0`) |
| `wasm-validate.exe` | `1.0.42` | Apache-2.0 | `1,120,256` B | `4939f4bcc66b8b0370685f656c1a33df068f5d1b245b75c94b10c74ffdd946a3` | 6 sections, 1,984 relocs, 0 TLS, 1,482 SEH, 78 imports (`hle=8 host=70 unresolved=0`) |
| `wasm2wat.exe` | `1.0.42` | Apache-2.0 | `1,210,368` B | `9ccce93d1000e4d3ba7e5c365bd1e3b5d909dea2f72c7511d584f8a8e9108873` | 6 sections, 2,284 relocs, 0 TLS, 1,758 SEH, 79 imports (`hle=8 host=71 unresolved=0`) |
| `wasmtime.exe` | `52.0.1` | Apache-2.0 | `39,244,288` B | `3c117c3fa005bd5406b858203dcb7cd3efe0a6d793d586eb9598bd2072eafd83` | 6 sections, 85,344 relocs, 0 TLS, 46,932 SEH, 184 imports (`hle=43 host=140 unresolved=0`) |
| `sd.exe` | `v1.1.0` (reports `1.0.0`) | MIT | `2,290,176` B | `68a3be6e02d688ff8ecaf80ef6473cf2516442f01070a4d1a5eb69daa3db5234` | 5 sections, 7,662 relocs, 1 TLS, 4,547 SEH, 105 imports (`hle=16 host=88 unresolved=0`) |

## Live Run Results (`al-run --exec <exe> --no-gpu`, `timeout 15s`)

Built `al-run` in WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`) from branch `entry673-m12-prebuilt-wabt-wasmtime-sd-and-hle-exports` (based on `35625a0`).

### `wabt 1.0.42` (C++, Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `wat2wasm.exe --version` | `0` (`crt_exit`) | `432` / `0` | `0` | `341.69 ms` | `1.0.42` |
| `wat2wasm.exe fib.wat -o fib.wasm` | `0` (`crt_exit`) | `875` / `0` | `0` | `410.37 ms` | `61` B |
| `wasm-validate.exe fib.wasm` | `0` (`crt_exit`) | `667` / `0` | `0` | `378.83 ms` | Valid |
| `wasm2wat.exe fib.wasm -o fib_rt.wat` | `0` (`crt_exit`) | `786` / `0` | `0` | `1592.72 ms` | Disassembled cleanly |
| `wat2wasm.exe fib_rt.wat -o fib_rt.wasm` | `0` (`crt_exit`) | `849` / `0` | `0` | `1160.22 ms` | Byte-for-byte identical to `fib.wasm` |
| `wat2wasm.exe bad.wat -o bad.wasm` | `1` (`crt_exit`) | - | `0` | - | Expected type mismatch error |

### `wasmtime.exe v52.0.1` (Rust + Cranelift JIT, Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `2298` / `0` | `0` | `893.14 ms` | `wasmtime 52.0.1 (f2806c6e8 2026-12-22)` |
| `--invoke fib fib.wasm 12` | `0` (`ExitProcess`) | `17333` / `0` | `0` | `711.69 ms` | `144` (re-verified after `godot_batch3.rs` fix) |
| `--invoke fib fib.wasm 20` | `0` (`ExitProcess`) | `17453` / `0` | `0` | `1178.26 ms` | `6765` |
| `--invoke sum_to sum.wasm 100` | `0` (`ExitProcess`) | `17178` / `0` | `0` | `1911.19 ms` | `5050` |
| `run hello_wasi.wasm` | `0` (`ExitProcess`) | `21627` / `0` | `0` | `1265.55 ms` | `hello from wasmtime wasi` |
| `compile fib.wasm -o fib.cwasm` | `0` (`ExitProcess`) | `11896` / `0` | `0` | `3274.53 ms` | `13,688` B AOT module |
| `run --allow-precompiled --invoke fib fib.cwasm 12` | `0` (`ExitProcess`) | - | `0` | - | `144` |

### `sd.exe v1.1.0` (Rust MSVC, MIT)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `245` / `0` | `0` | `167.09 ms` | `sd 1.0.0` |
| stdin regex `hello (\w+) (\d+)` -> `$1:$2` | `0` (`crt_exit`) | `13403` / `0` | `0` | `197.92 ms` | `world:123` / `anotherlayer:456` |
| stdin `-F 'a.b[0]' 'x+y'` | `0` (`crt_exit`) | - | `0` | - | `val=x+y+c` / `val=aXb0+c` |
| `-p` preview regex on `sample.txt` | `0` (`crt_exit`) | `13518` / `0` | `0` | `2133.86 ms` | `world:123` / `foo_bar=42 baz_qux=99` / `anotherlayer:456` |
| `-F` in-place (same dir, relative & absolute) | `0` (`crt_exit`) | `1028` / `0` | `0` | `5537.46 ms` | Replaced `foo_bar=42` -> `foo_bar=9001` via `MoveFileExW` |
| regex in-place (same dir) | `0` (`crt_exit`) | `13568` / `0` | `0` | `5026.09 ms` | Replaced to `world:123` / `anotherlayer:456` |
| `-F` in-place (cross dir: `/tmp` -> `/mnt/d/...`) | `1` (`ExitProcess`) | `1054` / `0` | `0` | `1417.21 ms` | Temp file now created and written (`63` B); blocked at out-of-scope `al-runtime` `SetFileInformationByHandle` persist |

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-hle --lib -q`: passed (`1105 passed; 0 failed; 1 ignored; 11.25s`)
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: passed (`1 passed; 0 failed; 0.03s`)
  - `cargo run -p xtask -- policy`: passed (`1284` files scanned)
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated)
