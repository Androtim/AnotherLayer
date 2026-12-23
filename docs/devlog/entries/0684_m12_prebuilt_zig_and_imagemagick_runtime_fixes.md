# Entry #684: M12 Prebuilt `magick.exe` and `zig.exe` on Linux with `al-runtime` Fixes

**Date:** 2026-12-23
**Branch:** `entry684-m12-prebuilt-zig-and-imagemagick-runtime-fixes`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-tested two unmodified heavyweight official prebuilt Windows x64 applications (zero recompilation, zero new external crates) under `al-run --exec <exe> --no-gpu` on Linux WSL. Both executables resolved 100% of their PE imports (`unresolved=0`) and executed with `import_calls_stubbed=0`, `import_calls_unhandled=0`, `error_count=0`, `fault_count=0`, and `wx_violations=0` across all traced runs.

- **`ImageMagick` `7.1.2-38` portable Q16-HDRI Win64 (Apache-2.0, C/C++ with OpenMP `VCOMP140.DLL`, `32.9 MB`):** Passed all 9 workloads (`--version`, `identify`, `-resize 128x128`, `-rotate 90`, `-colorspace Gray`, `-composite`, PNG to JPEG Q95, JPEG to BMP, BMP to PNG) plus a post-fix `--version` smoke run. Lossless transforms matched Python references bit-for-bit (`rotated.png`, `gray.png`, and `composited.png` all `max_err=0`), and the PNG to JPEG to BMP to PNG round-trip achieved `48.26 dB` RGB PSNR (`48.16 dB` excluding the semi-transparent corner).
- **`Zig` `0.17.1` Win64 x86_64 (MIT, `190.1 MB`):** Passed `version`, `fmt --check` (messy exit `1` and clean exit `0`), `fmt` in-place formatting, `env` (after fixing PEB environment seeding), and `build-exe` compiling a Zig 0.17.1 program into a `2,083,328` B Win64 PE32+ executable (`hello_zig.exe`) plus `3,112,960` B PDB (`hello_zig.pdb`). Executing the freshly compiled `hello_zig.exe` under `al-run --exec` printed `ZIG684 fib(20)=6765 sum=42` (`exit_code=0`, `hle_errors=0`, `wx_violations=0`).
- **Three `al-runtime` fixes uncovered by `zig cc`:** Diagnosed and fixed inside `crates/al-runtime/src/linux64_exec.rs` with 3 unit tests in `crates/al-runtime/src/linux64_exec/tests.rs`:
  1. `install_extended_peb_params` dropped `LOCALAPPDATA`, `APPDATA`, and the rest of the 19-entry `seeded_env` list from `PEB->ProcessParameters->Environment`, causing `zig cc` to fail with `AppDataDirUnavailable` and `zig env` to miss `LOCALAPPDATA` / `PROGRAMDATA`.
  2. `hle_create_process_w` and `hle_create_process_a` called `read_wstr` / `read_cstr`, which silently returned `None` past `2,048` code units, dropping long `zig.exe clang -cc1 ...` child command lines and launching child `zig.exe` with zero arguments (`error: expected command argument`).
  3. Each spawned child `al-run` created a separate ephemeral `C:\` sandbox directory, preventing child `zig.exe clang -cc1` from writing `.obj` outputs into the parent's `%LOCALAPPDATA%\zig\tmp` directory.

After those three fixes, `zig cc` spawned 17 consecutive child `zig.exe clang -cc1` processes (`exit_code=0`, `child_exit_nonzero=0`, `child_errors=0`, `hle_errors=0`, `wx_violations=0`) and emitted real Win64 COFF objects inside the shared `AL_SANDBOX_C_ROOT` (including `zigc.lib`, `compiler_rt_zcu.obj`, `ubsan_rt_zcu.obj`, `crt2.obj`, `ucrtexewin.obj`, `hello.obj`, and `tiny.obj`).

## Official Binaries

All downloads, fixtures, traces, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w105_684/`.

- `ImageMagick-7.1.2-38-portable-Q16-HDRI-x64.7z` (`12,333,276` B): `709ceb8d7284812a6f0cf9ab233467271a8e5ed8915cb5383afe91e4fd1da320`
  URL: `https://github.com/ImageMagick/ImageMagick/releases/download/7.1.2-38/ImageMagick-7.1.2-38-portable-Q16-HDRI-x64.7z`
- `zig-x86_64-windows-0.17.1.zip` (`100,343,666` B): `b03f477a1943673e02aca0f570e8030dffd536ce1f45cbc4d3326ec31159562e` (matched `ziglang.org/download/index.json` `shasum`)
  URL: `https://ziglang.org/download/0.17.1/zig-x86_64-windows-0.17.1.zip`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `magick.exe` | `7.1.2-38` Q16-HDRI | Apache-2.0 | `32,930,304` B | `14fc555bab302f398e4b954a4a4d7590dca6b6def6f5e48ff9c5ee84485c327a` | 8 sections, 379 reloc blocks / 31,874 entries, 753 B TLS (3 callbacks), 83,683 SEH, 5,667,979 insns, 459 imports across 15 DLLs (`hle=43 host=411 stub=5 unresolved=0`) |
| `zig.exe` | `0.17.1` | MIT | `190,087,680` B | `8d6f248cdb0fc2ecd5e17c5282ef3f8a4b614beac12e6d27d12462cde59fe56b` | 7 sections, 3,392 reloc blocks / 327,016 entries, 1,240 B TLS (3 callbacks), 190,939 SEH, 27,214,829 insns, 345 imports across 18 DLLs (`hle=21 host=321 stub=3 unresolved=0`) |

## `al-runtime` Fixes (`crates/al-runtime/src/linux64_exec.rs`)

1. **Full seeded PEB environment block (`build_extended_peb_env_block`):**
   - Replaced the hardcoded 5-variable subset inside `install_extended_peb_params` with `build_extended_peb_env_block(env)`, which reuses all entries from `env.env_block_w` (`APPDATA`, `LOCALAPPDATA`, `USERPROFILE`, `HOMEDRIVE`, `HOMEPATH`, `TEMP`, `TMP`, `ProgramData`, `ALLUSERSPROFILE`, `ProgramFiles`, `SystemDrive`, `SystemRoot`, `windir`, `OS`, `USERNAME`, `COMPUTERNAME`, `PROCESSOR_ARCHITECTURE`, `NUMBER_OF_PROCESSORS`, `PATH`), applies live `env.sys_services.peek_sandbox_env_var` overrides without duplicating keys, and preserves Windows fallback defaults when `env_block_w` is empty in unit tests.
   - Before fix: `zig env` did not finish within 10s and `zig cc` exited `1` with `error: unable to resolve zig cache directory: AppDataDirUnavailable`.
   - After fix: `zig env` exited `0` in `2,363.58 ms` reporting `.LOCALAPPDATA = "C:\\Users\\AnotherLayer\\AppData\\Local"`, `.PROGRAMDATA = "C:\\ProgramData"`, and `.global_cache_dir = "C:\\Users\\AnotherLayer\\AppData\\Local\\zig"`.
2. **Bounded 32 KiB command-line reads in `CreateProcessA` / `CreateProcessW` (`read_cstr_bounded`, `read_wstr_bounded`):**
   - Replaced `read_wstr` / `read_cstr` (`2,048`-unit cap) in `hle_create_process_w` and `hle_create_process_a` with `read_wstr_bounded` / `read_cstr_bounded` capped at `MAX_CREATE_PROCESS_STR_LEN` (`32 * 1024`, matching `MAX_CONPTY_CMD_LEN` and Win32 `CreateProcessW` limits).
   - Non-null `lp_command_line` pointers that fail bounded reading now fail closed (`return 0`, zeroed `PROCESS_INFORMATION`, `ERROR_ACCESS_DENIED`) instead of silently spawning the child with empty `--guest-args`.
   - Before fix: `zig cc` spawned child `zig.exe` with no `--guest-args`, printing `error: expected command argument`.
   - After fix: child `zig.exe clang -cc1 ...` received its full command line and compiled `.c` sources to `.obj`.
3. **Validated shared sandbox `C:\` root for child PE32+ processes (`AL_SANDBOX_C_ROOT`, `validate_shared_sandbox_c_root`):**
   - Passed the parent's `C:\` mount root to child `al-run` invocations via `AL_SANDBOX_C_ROOT`, validated in `run_native_linux64` to be an existing absolute directory whose canonical parent is `std::env::temp_dir()` and whose leaf starts with `al_win_c_`.
   - Only the root process retains ownership in `sandbox_c_root` for deletion on drop.
   - Before fix: child `zig.exe clang -cc1` failed with `unable to open output file 'C:\Users\AnotherLayer\AppData\Local\zig\tmp\...-crt2.obj': 'No such file or directory'`.
   - After fix: child `zig.exe clang -cc1` wrote `crt2.obj`, `ucrtexewin.obj`, `hello.obj`, and `tiny.obj` directly into the shared sandbox `C:\` directory alongside `zigc.lib`, `compiler_rt_zcu.obj`, and `ubsan_rt_zcu.obj`.

### Remaining Out-of-Scope / Follow-Up Notes

- **`zig build-exe` with POSIX `/mnt/d/...` root source path:** `zig.exe` stripped the leading `/` when opening the root source file (`mnt\d\AnotherLayer-cache\...\hello.zig:1:1: error: unable to load "hello.zig": FileNotFound`). Relative paths (`fixtures/hello.zig`) compiled cleanly.
- **`zig cc` post-child wait timeout:** In `zig cc -c fixtures/tiny.c -o out/zig/tiny.obj`, child `zig.exe clang -cc1` exited `0` in `2.31-2.54 s` and wrote a valid `10,081` B Win64 COFF object (`c2a645923466d263-tiny.obj`, `machine=0x8664`, symbol `al_add684`), after which parent `al-linux-pe64-m` and both `al-guest-worker` threads remained parked in `futex_do_wait` (with no child process left running). The `NtWaitForSingleObject` and `NtWaitForAlertByThreadId` handlers live in `crates/al-hle/src/win64_os_ext/cli_batch7_ext.rs`, which is outside Entry #684's strict file scope. In the full `zig cc fixtures/hello.c -o out/zig/hello_c.exe` run (300s timeout), 17 consecutive child `zig.exe clang -cc1` invocations completed with `exit_code=0`, `child_exit_nonzero=0`, `child_errors=0`, `hle_errors=0`, and `wx_violations=0` before the 300s cap.
- **Parallel `al-runtime` unit test run:** Running `cargo test -p al-runtime --lib -q` in parallel hit `SIGILL` inside the test runner (concurrent global signal-handler/VEH state). Running serially with `--test-threads=1` passed cleanly (`260 passed; 0 failed; 2 ignored; 22.32s`).

## Live Run Results (`al-run --exec <exe> --no-gpu`)

Executed with `/mnt/d/AnotherLayer-cache/target-wsl-slot1/debug/al-run` on branch `entry684-m12-prebuilt-zig-and-imagemagick-runtime-fixes` (based on `b7c1613`).

### `magick.exe` `7.1.2-38` Q16-HDRI (C/C++, OpenMP, Apache-2.0)

| Workload | Exit | HLE Calls / Errors | Stub / Unhandled | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `2,243` / `0` | `0` / `0` | `0` | `1,367.98 ms` | `ImageMagick 7.1.2-38 Q16-HDRI x64` (`VCOMP140.DLL=587`) |
| `identify -format "%w %h %m" input.png` | `0` (`ExitProcess`) | `6,135` / `0` | `0` / `0` | `0` | `1,007.55 ms` | `256 256 PNG` (`VCOMP140.DLL=5337`) |
| `input.png -resize 128x128 resized.png` | `0` (`ExitProcess`) | `7,220` / `0` | `0` / `0` | `0` | `1,029.76 ms` | `128x128` RGBA (`2,874` B; `31.79 dB` vs 2x2 box reference, `max_err=48`) |
| `input.png -rotate 90 rotated.png` | `0` (`ExitProcess`) | `6,896` / `0` | `0` / `0` | `0` | `951.66 ms` | `256x256` RGBA (`2,521` B; exact bit-for-bit match, `max_err=0`) |
| `input.png -colorspace Gray gray.png` | `0` (`ExitProcess`) | `6,800` / `0` | `0` / `0` | `0` | `970.06 ms` | `256x256` Gray+Alpha (`8,247` B; exact Rec.709 match, `max_err=0`) |
| `input.png overlay.png -gravity center -composite composited.png` | `0` (`ExitProcess`) | `8,482` / `0` | `0` / `0` | `0` | `1,027.91 ms` | `256x256` RGBA (`3,575` B; exact SourceOver match, `max_err=0`) |
| `input.png -quality 95 conv.jpg` | `0` (`ExitProcess`) | `6,608` / `0` | `0` / `0` | `0` | `920.84 ms` | `256x256` 8-bit JPEG (`9,669` B; valid SOI/SOF/EOI) |
| `conv.jpg conv.bmp` | `0` (`ExitProcess`) | `6,239` / `0` | `0` / `0` | `0` | `1,053.15 ms` | `256x256` 24-bpp BMP (`196,746` B; valid BITMAPV5HEADER) |
| `conv.bmp conv_roundtrip.png` | `0` (`ExitProcess`) | `6,447` / `0` | `0` / `0` | `0` | `1,163.55 ms` | `256x256` RGB PNG (`47,275` B; `48.26 dB` PSNR all / `48.16 dB` opaque) |
| `--version` (post-fix smoke) | `0` (`ExitProcess`) | `2,239` / `0` | `0` / `0` | `0` | `2,350.43 ms` | `ImageMagick 7.1.2-38 Q16-HDRI x64` |

### `zig.exe` `0.17.1` & Compiled `hello_zig.exe` (MIT)

| Workload | Exit | HLE Calls / Errors | Stub / Unhandled | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `version` | `0` (`crt_exit`) | `816` / `0` | `0` / `0` | `0` | `3,261.42 ms` | `0.17.1` |
| `fmt --check fixtures/messy.zig` | `1` (`crt_exit`) | `840` / `0` | `0` / `0` | `0` | `2,672.30 ms` | Reported `fixtures/messy.zig` as unformatted |
| `fmt out/zig/messy_copy.zig` | `0` (`crt_exit`) | `860` / `0` | `0` / `0` | `0` | `2,981.99 ms` | Reformatted in-place (`142` B canonical Zig) |
| `fmt --check out/zig/messy_copy.zig` | `0` (`crt_exit`) | `845` / `0` | `0` / `0` | `0` | `2,742.79 ms` | Clean check passed |
| `env` (post-fix) | `0` (`crt_exit`) | `837` / `0` | `0` / `0` | `0` | `2,363.58 ms` | Resolved `LOCALAPPDATA`, `PROGRAMDATA`, and `global_cache_dir` |
| `build-exe` (`/mnt/d/.../hello.zig`, before relative path) | `1` (`crt_exit`) | `18,171,207` / `0` | `0` / `0` | `0` | `66,146.24 ms` | Zig stripped leading `/` (`mnt\d\...` `FileNotFound`) |
| `build-exe` (`fixtures/hello.zig`, pre-0.17 API) | `1` (`crt_exit`) | `18,905,566` / `0` | `0` / `0` | `0` | `67,681.70 ms` | Real Zig 0.17.1 diagnostic (`fs` has no member `File`) |
| `build-exe fixtures/hello.zig -femit-bin=out/zig/hello_zig.exe` | `0` (`crt_exit`) | `4,782,872` / `0` | `0` / `0` | `0` | `87,309.77 ms` | Emitted `hello_zig.exe` (`2,083,328` B) and `hello_zig.pdb` (`3,112,960` B) |
| `hello_zig.exe` (freshly compiled output) | `0` (`ExitProcess`) | `1,468` / `0` | `0` / `0` | `0` | `1,454.40 ms` | Printed `ZIG684 fib(20)=6765 sum=42` |
| `cc fixtures/hello.c -o out/zig/hello_c.exe` (pre-fix) | `1` (`crt_exit`) | `840` / `0` | `0` / `0` | `0` | `3,277.82 ms` | Failed with `AppDataDirUnavailable` |
| `cc fixtures/hello.c -o out/zig/hello_c.exe` (post-fix, 300s cap) | `124` (timeout) | 17 children `0` | `0` / `0` | `0` | `300 s` cap | 17/17 child `clang -cc1` exited `0`; emitted `zigc.lib`, `crt2.obj`, `hello.obj` (`machine=0x8664`, `main`/`fnv1a`/`printf`) |
| `cc -c fixtures/tiny.c -o out/zig/tiny.obj` (post-fix, 120s cap) | `124` (timeout) | 1 child `2,543.75 ms` | `0` / `0` | `0` | `120 s` cap | Emitted `tiny.obj` (`10,081` B, `machine=0x8664`, `al_add684`) in shared sandbox; parent parked after child exit |

## Generated Output SHA-256 Hashes

- `fixtures/input.png` (`146,981` B): `a0d704ce0d38f081df74e720656fac91b4807f8e28b2813684f1e50a6c3e331e`
- `fixtures/overlay.png` (`255` B): `813f98f74ab3d6656e08f961505bd92a70fba032255dcb85173ef4b63fb7c49f`
- `out/magick/resized.png` (`2,874` B): `e74173b7a4a50bfdf81b4d665403349ead4676961fbcb793bca8b652c08b86e`
- `out/magick/rotated.png` (`2,521` B): `10350cab2ddbeb4fd73e543af301eacaaeb83687032dc509f7d5d3916d0096d9`
- `out/magick/gray.png` (`8,247` B): `87e32a11c660a441481846ab97675590dcc5f87fc78ce81afa49a0affb085ef1`
- `out/magick/composited.png` (`3,575` B): `1a52e0b3f1d6ed5a6bf5592d74ab7cb88a46d42c201609c0bd1d22e40730028b`
- `out/magick/conv.jpg` (`9,669` B): `e2a09c5a4e3bf8604fdf5026b82f3851989ff969e843e9dbad129fd14114baab`
- `out/magick/conv.bmp` (`196,746` B): `509c44a9a7f5019f33745c04ceefcca04ab6b159f24ee0e39bb89f84db48cd7c`
- `out/magick/conv_roundtrip.png` (`47,275` B): `a3038852930aa53526d4f619a53dd544836efd9b42d979a0dfd7da277524244f`
- `out/zig/messy_copy.zig` (`142` B): `1f1c4e4fb1bfe1fffc1ff221b3b81879378a6385ffee4376cd40c9bd91b320b3`
- `out/zig/hello_zig.exe` (`2,083,328` B): `02a8c98595246131b1d2d7f813632326975412d506074ae6ce2f304b47bccc3e`
- `out/zig/hello_zig.pdb` (`3,112,960` B): `cd50a7b7c4baccc43491e9f165fdc0197537abd86bce24fbbf88b73f3d2aa62c`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT incremental hard-link notices).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-runtime --lib entry684_ -- --nocapture`: passed (`3 passed; 0 failed`).
  - `cargo test -p al-runtime --lib -- --test-threads=1 -q`: passed (`260 passed; 0 failed; 2 ignored; 22.32s`).
  - `cargo run -p xtask -- policy`: `PASS (1300 files scanned under /mnt/d/AnotherLayer-wt-684)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-684)`.
