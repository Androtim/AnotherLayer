# Entry #662: M12 Prebuilt `libavif` (C+SIMD), `fzf.exe` (Go), and `deno.exe` (Rust+V8) on Linux

**Date:** 2026-12-23
**Branch:** `entry662-m12-prebuilt-avif-fzf-deno-and-runtime-fixes`
**Milestone:** M12 (App Compatibility)

## Summary

Tested three unmodified official prebuilt Windows x64 binaries (zero recompilation) under `al-run --exec --no-gpu` on Linux WSL: `libavif v1.4.2` (`avifenc.exe` and `avifdec.exe`, BSD-2, C/C++ with `aom 3.14.1` and `dav1d 1.5.3` SIMD), `fzf.exe v0.76.0` (`junegunn/fzf`, MIT, Go), and `deno.exe v2.9.10` (`denoland/deno`, MIT, 101 MB Rust + V8 `15.8.62.23-rusty` + TypeScript `6.0.3`).

`libavif` and `fzf.exe` passed every workload on the first run with `exit_code=0`, `hle_errors=0`, `wx_violations=0`, and `live_com_leaked=0`. `deno.exe --version` passed on the first run, while `deno.exe eval` and `deno.exe run` uncovered three real thread-stack bugs in `crates/al-runtime/src/linux64_exec.rs` (and `symbol_table.rs`). After fixing them with unit tests, every workload across all three apps passed cleanly.

## Official Binaries

All archives, fixtures, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w99_662/`. Release archive SHA-256 digests matched GitHub's published digests:

- `windows-artifacts.zip` (`libavif v1.4.2`, `15,810,507` B): `cb2d9fea43dcbab1d0707e3b37eb7b08070ad2fb60a2c188c39ec12382c0484a`
- `fzf-0.76.0-windows_amd64.zip` (`2,620,738` B): `5d6a8aa923a912ca29e06e954387f7fae12db33e65d8b3600e370c2657763c42`
- `deno-x86_64-pc-windows-msvc.zip` (`44,231,544` B): `a450f28de01bcad49005eb4a1963883e871c19a0a1f642292882e5d079f3482d`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `avifenc.exe` | `1.4.2` | BSD-2 | `12,408,832` B | `42312321ed9f715987cb3623292eaedc778970b45efb9b1de62ce795f61991a0` | 6 sections, 8,719 relocs, 0 TLS, 10,468 SEH, 129 imports (`unresolved=0`) |
| `avifdec.exe` | `1.4.2` | BSD-2 | `12,314,624` B | `a03664ddffb9d847eb484af6ceeffce96e03d641da5c577d26662487dee689f2` | 6 sections, 8,719 relocs, 0 TLS, 10,360 SEH, 124 imports (`unresolved=0`) |
| `fzf.exe` | `0.76.0` | MIT | `6,393,344` B | `211bcf1da46e5053fec4d9c523183526b153b881809fdb7d014eb6bde9c5ed59` | 8 sections, 25,600 relocs, 0 TLS, 4,642 SEH, 48 imports (`unresolved=0`) |
| `deno.exe` | `2.9.10` | MIT | `101,156,128` B | `428008ea031e5de664a50d321e1f628bde45d6d40d333e861868b1af412340b2` | 9 sections, 179,738 relocs, 5 TLS callbacks, 130,148 SEH, 424 imports (`unresolved=0`) |

## Runtime Fixes in `crates/al-runtime`

1. **Missing `TEB.DeallocationStack` (`gs:[0x30] + 0x1478`):** `deno.exe` initially aborted inside V8 with `Check failed: IsOnCentralStack()`. Disassembling the check inside `deno.exe` (`0x142335100`) showed V8 reads `TEB.DeallocationStack` directly and aborts if it is `0`. Seeded `TEB.DeallocationStack` on guest main, `CreateThread`, `RegisterWaitForSingleObject`, threadpool-simple, and `XAudio2` pump threads in `crates/al-runtime/src/linux64_exec.rs` and `crates/al-runtime/src/linux64_exec/symbol_table.rs`, and saved/restored `deallocation_stack` across `ConvertThreadToFiberEx`, `CreateFiberEx` (`map_base`), and `SwitchToFiber`.
2. **PE64 `OptionalHeader.SizeOfStackReserve` ignored on main thread:** `deno.exe` declares `SizeOfStackReserve = 4 MiB` (`0x400000`), while `al-linux-pe64-main` used Rust's default 2 MiB stack. Added `parse_pe64_main_stack_size` (clamped to `[2 MiB, 64 MiB]`, page-aligned) and passed it to `std::thread::Builder::stack_size`.
3. **Merged `/proc/self/maps` VMAs shifting `TEB.StackBase` upward:** After setting `DeallocationStack` and a 4 MiB stack, `deno.exe` hit `RangeError: Maximum call stack size exceeded` during bootstrap because the Linux kernel merged the 4 MiB stack VMA (`0x746e128fe000..0x746e12d00000`) with an adjacent 2 MiB anonymous RW mapping above it (`0x746e12d00000..0x746e12f00000`). That placed `TEB.StackBase` roughly 2 MiB above the real stack top (`rsp = 0x746e12cfb6af`). Updated `ensure_current_teb_deallocation_stack` to read exact unmerged bounds from `pthread_getattr_np` + `pthread_attr_getstack` and write `StackBase`, `StackLimit`, and `DeallocationStack` directly (falling back to the existing `TEB.StackLimit` if unavailable).

Added unit tests in `crates/al-runtime/src/linux64_exec/tests.rs`:
- `parse_pe64_main_stack_size_honors_and_clamps_reserve`
- `teb_deallocation_stack_and_pthread_bounds_match_current_thread`

## Live Run Results (`al-run --exec --no-gpu`, `timeout 15s`)

### `libavif v1.4.2`

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `avifenc.exe --version` | `0` (`crt_exit`) | `12` / `0` | `0` | `1431.41 ms` | `Version: 1.4.2 (dav1d 1.5.3, aom 3.14.1), libyuv 1924` |
| `avifdec.exe --version` | `0` (`crt_exit`) | `10` / `0` | `0` | `2749.92 ms` | `Version: 1.4.2 (dav1d 1.5.3, aom 3.14.1), libyuv 1924` |
| `avifenc.exe --speed 8 --jobs 2 -q 85 test_input.y4m encoded.avif` | `0` (`crt_exit`) | `3921` / `0` | `0` | `368.22 ms` | `320x240` YUV420, `5,974` B AVIF (`aom`, 2 threads) |
| `avifdec.exe encoded.avif decoded.y4m` | `0` (`crt_exit`) | `541` / `0` | `0` | `528.61 ms` | `320x240`, PSNR `Y=52.32 dB U=51.35 dB V=52.63 dB ALL=52.19 dB` (`dav1d`, 24 threads) |
| `avifenc.exe --speed 8 --jobs 2 -q 85 test_input.png encoded_from_png.avif` | `0` (`crt_exit`) | `3946` / `0` | `0` | `294.44 ms` | `320x240` YUV444 Full, `6,843` B AVIF |
| `avifdec.exe encoded_from_png.avif decoded_from_png.y4m` | `0` (`crt_exit`) | `545` / `0` | `0` | `2225.05 ms` | `320x240` `C444` Full |

### `fzf.exe v0.76.0` (128 piped stdin items)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `fzf.exe --version` | `0` (`ExitProcess`) | `492` / `0` | `0` | `3097.80 ms` | `0.76.0 (96b2a980)` |
| `fzf.exe --filter=gpu` | `0` (`ExitProcess`) | `467` / `0` | `0` | `1195.94 ms` | Exact `15/15` match vs Python, ranked `gpu` first |
| `fzf.exe --filter=gpu --exact` | `0` (`ExitProcess`) | `484` / `0` | `0` | `798.58 ms` | Exact `10/10` match vs Python |
| `fzf.exe --filter=rhi --exact` | `0` (`ExitProcess`) | `491` / `0` | `0` | `238.94 ms` | Exact `1/1` match (`crates/al-rhi/src/gpu_heap.rs`) |

### `deno.exe v2.9.10`

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deno.exe --version` | `0` (`ExitProcess`) | `568` / `0` | `0` | `1647.71 ms` | `deno 2.9.10`, `v8 15.8.62.23-rusty`, `typescript 6.0.3` |
| `deno.exe eval "const sum = (a: number, b: number) => a + b; console.log(sum(20, 22));"` | `0` (`ExitProcess`) | `19566` / `0` | `0` | `2114.85 ms` | Printed `42` |
| `deno.exe run --allow-read --allow-write fixtures/deno_test.ts out/deno_rw.txt` | `0` (`ExitProcess`) | `17130` / `0` | `0` | `2337.57 ms` | `SUM=42`, `ITEMS=1,4,9,16,25`, `ROUNDTRIP_OK=true`, `SHA256=83158737a995e2e7dc55cc1b7c718c1dc5659d199a072e653823869b87b16396` (exact match with host `sha256sum`) |

## Observations

- Passing a `Z:\mnt\d\...` path to `deno.exe run` produced intermittent `Module not found "file:///Z:/mnt/d/..."` while relative paths (`fixtures/deno_test.ts`, `out/deno_rw.txt`) succeeded reliably. Not investigated further in this entry to stay focused on the V8 stack fixes.
- Zero external crates were added. Only `crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`, `crates/al-runtime/src/linux64_exec/tests.rs`, and this devlog entry were modified.

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-runtime --lib -q`: passed (`251 passed; 0 failed; 2 ignored; 14.59s`)
  - `cargo run -p xtask -- policy`: passed (`1268` files scanned)
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated)
