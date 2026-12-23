# Entry #685: M12 Prebuilt `PuTTY`, `FLAC`, and `Biome` on Linux

**Date:** 2026-12-23
**Branch:** `entry685-m12-prebuilt-putty-flac-biome-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and executed three unmodified official prebuilt Windows x64 open-source software suites (classic C native Win32 GUI/CLI, C multi-DLL lossless audio codec, and Rust MSVC JS/TS/CSS/JSON toolchain; zero recompilation, zero new external crates) under `al-run --exec <exe> --no-gpu` on Linux WSL. All six executables (`putty.exe`, `plink.exe`, `pscp.exe`, `flac.exe`, `metaflac.exe`, and `biome-win32-x64.exe`) ran across 28 traced executions with `import_calls_stubbed=0`, `import_calls_unhandled=0`, `error_count=0`, `fault_count=0`, `va_fault_count=0`, `ud_traps_unhandled=0`, `rows_lost=0`, and `wx_violations=0`. No edits to `crates/al-hle/src/win64_os_ext/` were needed.

- **`PuTTY` `Release 0.85` (MIT, Clang 14 emulating MSVC 19.32, native Win32 GUI + CLI):** All three executables matched the official `sha256sums` manifest and resolved 100% of static imports (`putty.exe`: `348/348`, `plink.exe`: `153/153`, `pscp.exe`: `153/153`, `unresolved=0`). `plink.exe` passed `-V`, `-pgpfp`, and `--help` (`exit_code=0`); `pscp.exe` passed `-V`, `-pgpfp`, `-h`, and `--help` (`exit_code=0`); `putty.exe` passed `-pgpfp` (`exit_code=0`) and executed a headless GUI startup (`12,598` HLE calls, `0` errors) that constructed the full `PuTTY Configuration` dialog (`#32770`, `525x441`, including `SysTreeView32`, `BUTTON`, `STATIC`, and `EDIT` controls) as well as the main terminal window (`CreateWindowExW`, `825x508`, `WM_SIZE 642x386`, `ShowWindow(cmd=10) -> visible=true`). Note that upstream `putty.exe` does not implement `-V`, `-?`, or `--help` flags and cleanly raised `MessageBoxA` (`unknown option`) with `exit_code=1`.
- **`xiph/flac` `1.5.0` (BSD-3-Clause, C with sibling `libFLAC.dll`):** `flac.exe` loaded its companion `libFLAC.dll` (`129/129` imports resolved) automatically at runtime, passed `--version`, encoded a deterministic 2-second 48 kHz stereo 16-bit PCM WAV (`384,044` B) with `-8` into `tone.flac` (`84,892` B, ratio `0.221`), verified stream integrity with `-t` (`tone.flac: ok`), decoded back to `decoded.wav` (`384,044` B) with 100% bit-for-bit identical WAV and PCM SHA-256 hashes, and passed `metaflac.exe` metadata inspection (embedded MD5 `d04e0284ccdc7a61013ac3941dbcb45c` matched the raw PCM MD5).
- **`biomejs/biome` `2.6.12` (MIT/Apache-2.0, Rust MSVC, `105.0 MB`):** Resolved `235/235` static imports (`unresolved=0`), parsed `265,907` SEH entries and `19,301,428` decoded instructions, passed `--version` (`Version: 2.6.12`), ran `check --reporter=json .` on a multi-file JS+TS+CSS+JSON fixture (detected 6 errors, 2 warnings, 2 infos in the initial fixture using legacy `recommended` config), ran `format --write .` (`Formatted 6 files in 81ms. Fixed 5 files.`), ran `check --write --unsafe .` (`Fixed 2 files.`), and passed final `check .` with `0` errors, `0` warnings, `0` infos (`exit_code=0`) and byte-identical formatted file parity across both fixture runs.

## Official Binaries

All downloads, fixtures, traces, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w105_685/`.

- `putty.exe`, `plink.exe`, `pscp.exe` (`Release 0.85`, SHA-256 matched `https://the.earth.li/~sgtatham/putty/latest/sha256sums`):
  - `https://the.earth.li/~sgtatham/putty/latest/w64/putty.exe`
  - `https://the.earth.li/~sgtatham/putty/latest/w64/plink.exe`
  - `https://the.earth.li/~sgtatham/putty/latest/w64/pscp.exe`
- `flac-1.5.0-win.zip` (`1,318,000` B): `53f1500f0d6e7c61379d7fee50d4a9f7f504c650009506d9ba015530d76c0dde`
  - `https://github.com/xiph/flac/releases/download/1.5.0/flac-1.5.0-win.zip`
- `biome-win32-x64.exe` (`104,993,792` B): `4079a3bdc2b0eac898ac626831b779bd8547236a10cbbbe2138a005b2e9f3ecd`
  - `https://github.com/biomejs/biome/releases/download/%40biomejs/biome%402.6.12/biome-win32-x64.exe`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `putty.exe` | `0.85` | MIT | `1,706,136` B | `d01fdb5aae8f112526040a39b0bfb9e27d813003178645e65f8d1cfdb2a26c87` | 10 sections, 26 reloc blocks / 4,242 entries, 16 B TLS (0 callbacks), 2,430 SEH, 348 imports across 8 DLLs (`hle=19 host=326 stub=3 unresolved=0`) |
| `plink.exe` | `0.85` | MIT | `1,036,448` B | `969f36879d5716aa1a9811f43a6a6510e8f08372dbeb9695b810b9c776f39c75` | 9 sections, 23 reloc blocks / 4,122 entries, 0 TLS, 2,075 SEH, 153 imports across 3 DLLs (`hle=18 host=133 stub=2 unresolved=0`) |
| `pscp.exe` | `0.85` | MIT | `1,035,400` B | `4275310c04b4dd00cc139f93b932267df7816fda8e362d4a845660129264f3a1` | 9 sections, 21 reloc blocks / 3,710 entries, 0 TLS, 2,107 SEH, 153 imports across 3 DLLs (`hle=18 host=133 stub=2 unresolved=0`) |
| `flac.exe` | `1.5.0` | BSD-3-Clause | `339,456` B | `ff23d9cbc11d18c02f262c3ee455830ea13fbe8d9876249f0bdf101e3ad66709` | 10 sections, 9 reloc blocks / 208 entries, 8 B TLS (3 callbacks), 484 SEH, 286 imports across 3 DLLs (`hle=15 host=152 stub=0`, `119` sibling `libFLAC.dll` symbols resolved at runtime) |
| `libFLAC.dll` | `1.5.0` | BSD-3-Clause | `522,240` B | `f93499172875fc2c0df80b57086f32e3f39e835283952ee2a59a3d4ffb097644` | 11 sections, 8 reloc blocks / 312 entries, 8 B TLS (3 callbacks), 832 SEH, 129 imports across 2 DLLs (`hle=11 host=118 stub=0 unresolved=0`) |
| `metaflac.exe` | `1.5.0` | BSD-3-Clause | `228,352` B | `4f1653fbfc88a2328f92eb9f856dcf0feb3b303b216d1b573a6d57b21a6e296f` | 10 sections, 4 reloc blocks / 134 entries, 3 TLS callbacks, 419 SEH, 215 imports (`hle=15 host=133`, `67` sibling `libFLAC.dll` symbols resolved at runtime) |
| `biome-win32-x64.exe` | `2.6.12` | MIT/Apache-2.0 | `104,993,792` B | `4079a3bdc2b0eac898ac626831b779bd8547236a10cbbbe2138a005b2e9f3ecd` | 5 sections, 1,514 reloc blocks / 175,298 entries, 3,808 B TLS (2 callbacks), 265,907 SEH, 235 imports across 18 DLLs (`hle=31 host=199 stub=5 unresolved=0`) |

## HLE Changes

No changes were made to `crates/al-hle/src/win64_os_ext/`. Every executed run across all six binaries reported `import_calls_stubbed=0`, `import_calls_unhandled=0`, `error_count=0`, `fault_count=0`, `va_fault_count=0`, `ud_traps_unhandled=0`, and `wx_violations=0` in the trace JSONs.

Notes from static `--inspect-only` audits and runtime telemetry:
- `putty.exe` imported `GDI32.dll` (51), `USER32.dll` (119), `KERNEL32.dll` (148), `ADVAPI32.dll` (15), `COMDLG32.dll` (6), `IMM32.dll` (5), `ole32.dll` (3), and `SHELL32.dll` (1), and dynamically loaded `comctl32.dll`, `secur32.dll`, `shcore.dll`, and `ws2_32.dll` during headless GUI startup (`dyn_load=18`, `dyn_proc=64`).
- `flac.exe` and `metaflac.exe` show `119` and `67` static unresolved entries during single-PE `--inspect-only` because those symbols reside in sibling `libFLAC.dll`. At runtime, `al-run` loaded `libFLAC.dll` automatically and executed encoding, integrity checking, decoding, and metadata inspection with zero errors.
- During headless `putty.exe` startup (no arguments), after constructing and showing the `PuTTY Configuration` dialog (`hwnd=0x10007`) and then creating and showing the main terminal window (`hwnd=0x10024`), headless dialog dismissal caused PuTTY to proceed into a connection attempt and cleanly display `[AnotherLayer MessageBoxA] PuTTY Fatal Error: Network error: Socket is not connected` before calling `ExitProcess(0)`. This is expected headless behavior without an interactive user or target host.

## Live Run Results (`al-run --exec <exe> --no-gpu`)

Executed with `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on branch `entry685-m12-prebuilt-putty-flac-biome-and-hle-exports` (based on `b7c1613`).

### `PuTTY` `Release 0.85` (C native Win32 GUI + CLI, MIT)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `plink.exe -V` | `0` (`ExitProcess`) | `1,551` / `0` | `0` | `148.79 ms` | `plink: Release 0.85` |
| `plink.exe -pgpfp` | `0` (`ExitProcess`) | `1,545` / `0` | `0` | `163.08 ms` | Printed 2026 & 2023 RSA-4096 PGP fingerprints |
| `plink.exe --help` | `0` (`ExitProcess`) | `1,545` / `0` | `0` | `193.22 ms` | Printed full Plink usage text |
| `plink.exe -h` | `1` (`ExitProcess`) | `1,544` / `0` | `0` | `158.60 ms` | Expected CLI error (`unknown option "-h"`) |
| `plink.exe -help` | `1` (`ExitProcess`) | `1,544` / `0` | `0` | `146.43 ms` | Expected CLI error (`unknown option "-help"`) |
| `plink.exe` (no args) | `1` (`ExitProcess`) | `1,540` / `0` | `0` | `160.73 ms` | Expected CLI error (`no valid host name provided`) |
| `pscp.exe -V` | `0` (`ExitProcess`) | `1,592` / `0` | `0` | `151.06 ms` | `pscp: Release 0.85` |
| `pscp.exe -pgpfp` | `0` (`ExitProcess`) | `1,586` / `0` | `0` | `168.23 ms` | Printed 2026 & 2023 RSA-4096 PGP fingerprints |
| `pscp.exe -h` | `0` (`ExitProcess`) | `1,588` / `0` | `0` | `146.72 ms` | Printed full PSCP usage text |
| `pscp.exe --help` | `0` (`ExitProcess`) | `1,588` / `0` | `0` | `232.01 ms` | Printed full PSCP usage text |
| `putty.exe -pgpfp` | `0` (`ExitProcess`) | `1,641` / `0` | `0` | `250.91 ms` | Clean exit (`dyn_load=14`, `dyn_proc=59`) |
| `putty.exe` (headless startup) | `0` (`ExitProcess`) | `12,598` / `0` | `0` | `314.02 ms` | Created `PuTTY Configuration` dialog (`#32770`, `525x441`, `SysTreeView32` + controls) and terminal window (`825x508`, `ShowWindow(10)`) |
| `putty.exe -V` | `1` (`ExitProcess`) | `1,636` / `0` | `0` | `973.74 ms` | Expected GUI CLI error `MessageBoxA` (`unknown option "-V"`) |
| `putty.exe -?` | `1` (`ExitProcess`) | `1,636` / `0` | `0` | `207.48 ms` | Expected GUI CLI error `MessageBoxA` (`unknown option "-?"`) |
| `putty.exe --help` | `1` (`ExitProcess`) | `1,636` / `0` | `0` | `245.75 ms` | Expected GUI CLI error `MessageBoxA` (`unknown option "--help"`) |

### `FLAC` `1.5.0` (C + sibling `libFLAC.dll`, BSD-3-Clause)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `flac.exe --version` | `0` (`crt_exit`) | `51` / `0` | `0` | `178.02 ms` | `flac 1.5.0` |
| `flac.exe -8 -f -o tone.flac tone_48k_stereo_2s.wav` | `0` (`crt_exit`) | `237` / `0` | `0` | `208.57 ms` | Wrote `84,892` B (`ratio=0.221`) |
| `flac.exe -t tone.flac` | `0` (`crt_exit`) | `144` / `0` | `0` | `179.97 ms` | `tone.flac: ok` |
| `flac.exe -d -f -o decoded.wav tone.flac` | `0` (`crt_exit`) | `160` / `0` | `0` | `214.50 ms` | `tone.flac: done`; byte-exact WAV and PCM SHA-256 match |
| `metaflac.exe --show-md5sum --show-sample-rate --show-channels --show-bps --show-total-samples tone.flac` | `0` (`crt_exit`) | `204` / `0` | `0` | `140.60 ms` | `d04e0284ccdc7a61013ac3941dbcb45c`, `48000`, `2`, `16`, `96000` (MD5 matched raw PCM) |

PCM bit-exactness verification:
- Input WAV (`tone_48k_stereo_2s.wav`): `384,044` B, 2 channels, 16-bit, 48,000 Hz, 96,000 frames (`384,000` B PCM).
- Decoded WAV (`decoded.wav`): `384,044` B, identical WAV parameters and full file SHA-256 (`e1ab16e5865043cfa65164c21d6ecca474a0f413073de045ff99132c7cafee60`).
- Raw PCM SHA-256 match: `203db2b6a7867026735fd65b5673adb635e3c56b5b9f9ec2675a6eb3345b9ff0` (`match: True`).
- Raw PCM MD5 match against `metaflac.exe --show-md5sum`: `d04e0284ccdc7a61013ac3941dbcb45c`.

### `Biome` `2.6.12` (Rust MSVC, MIT/Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `126` / `0` | `0` | `1,755.89 ms` | `Version: 2.6.12` |
| `check --reporter=json .` (legacy `biome.json`) | `1` (`crt_exit`) | `4,109` / `0` | `0` | `1,665.86 ms` | Valid JSON report: 6 errors, 2 warnings, 2 infos across `app.js`, `math.ts`, `types.ts`, `styles.css`, `config.json`, `biome.json` |
| `check --write --unsafe .` (legacy `biome.json`) | `0` (`crt_exit`) | `4,127` / `0` | `0` | `1,766.86 ms` | `Checked 6 files in 94ms. Fixed 5 files.` (`Found 1 info.`) |
| `format --write .` (after fix) | `0` (`crt_exit`) | `4,170` / `0` | `0` | `1,959.07 ms` | `Formatted 6 files in 32ms. No fixes applied.` |
| `check .` (legacy `biome.json` re-check) | `0` (`crt_exit`) | `4,078` / `0` | `0` | `1,769.11 ms` | `Checked 6 files in 23ms. No fixes applied.` (`Found 1 info.`) |
| `format --write .` (`biome_clean`, `preset: "recommended"`) | `0` (`crt_exit`) | `4,149` / `0` | `0` | `2,142.86 ms` | `Formatted 6 files in 81ms. Fixed 5 files.` |
| `check --write --unsafe .` (`biome_clean`) | `0` (`crt_exit`) | `4,059` / `0` | `0` | `2,200.12 ms` | `Checked 6 files in 56ms. Fixed 2 files.` |
| `check .` (`biome_clean` final re-check) | `0` (`crt_exit`) | `4,189` / `0` | `0` | `2,273.20 ms` | `Checked 6 files in 109ms. No fixes applied.` (`0` errors, `0` warnings, `0` infos) |

All five formatted source files (`app.js`, `math.ts`, `types.ts`, `styles.css`, `config.json`) matched byte-for-byte between the `out/biome` and `out/biome_clean` runs.

## Generated Output SHA-256 Hashes

- `out/flac/tone_48k_stereo_2s.wav` (`384,044` B): `e1ab16e5865043cfa65164c21d6ecca474a0f413073de045ff99132c7cafee60`
- `out/flac/tone.flac` (`84,892` B): `6389a98da4e066c5adc7b40cbe7de2320d0e6731e9b9a8e8db9e2304b9ffcc30`
- `out/flac/decoded.wav` (`384,044` B): `e1ab16e5865043cfa65164c21d6ecca474a0f413073de045ff99132c7cafee60`
- `out/biome_clean/biome.json` (`215` B): `5e413ff2eaf8674c3e5eacc8d00969ec6e6bddf1d10995a4dec41f0df6b552a5`
- `out/biome_clean/app.js` (`153` B): `d2a33b8c00e507a78de0f8978885cc4c9691384593dd9e8a859f9eaf6699b92d`
- `out/biome_clean/math.ts` (`120` B): `7306605e06395f4e6d828f7a1b5e4ff913c6ec8fe4179be47ca3b77425c4c15d`
- `out/biome_clean/types.ts` (`95` B): `dd67670c46c33f57eb5f87e5d31ae671f88733c695a37e8763f7810f320632ef`
- `out/biome_clean/styles.css` (`101` B): `f1c5c7855ed116af67e7f21f61b8cd88b20a5e08735d8595bab731effdca244f`
- `out/biome_clean/config.json` (`68` B): `8004534959247604c8252b8a229af077fe809f6aa89e6e799b9b1c9b612250ab`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; only exFAT incremental hard-link fallback notices; `1m 49s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`fmt_rc=0`).
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`clippy_rc=0`, `0` warnings, `1m 22s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -- --nocapture`: passed (`1 passed; 0 failed; 0.07s`).
  - `cargo test -p al-hle --lib -q`: passed (`1119 passed; 0 failed; 1 ignored; 11.70s`).
  - `cargo run -p xtask -- policy`: `PASS (1300 files scanned under /mnt/d/AnotherLayer-wt-685)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-685)`.
