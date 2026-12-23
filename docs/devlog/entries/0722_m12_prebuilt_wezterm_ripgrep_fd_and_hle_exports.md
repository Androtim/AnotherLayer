# Entry #722: M12 Prebuilt `wezterm`, `ripgrep 16.0.0`, and `fd 10.5.2` on Linux plus `wezterm_ext`

**Date:** 2026-12-23
**Branch:** `entry722-m12-prebuilt-wezterm-ripgrep-fd-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Live-tested three unmodified official prebuilt Windows x64 open-source distributions (zero recompilation, zero new external crates, permissive licenses) under `al-run` on Linux WSL, and added `crates/al-hle/src/win64_os_ext/wezterm_ext.rs` (wired in `crates/al-hle/src/win64_os_ext/mod.rs`) to close missing Linux HLE exports across WezTerm's bundled executables and DLLs:

- **`BurntSushi/ripgrep` (`16.0.0`, `rev 669cb4c755`, MIT / Unlicense, `rg.exe`):** Resolved `132/132` Linux HLE imports (`unresolved=0`). All 7 workloads (`--version`, `--json`, `--count`, `--glob *.rs`, `-C 1`, Unicode UTF-8 regex, and `--hidden`) exited `0` via `ExitProcess` with `hle_errors=0`, `import_calls_stubbed=0`, `fault_count=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_objects_leaked=0`, passing exact match parity checks in Python.
- **`sharkdp/fd` (`v10.5.2`, MIT / Apache-2.0, `fd.exe`):** Resolved `142/142` Linux HLE imports (`unresolved=0`). All 7 workloads (`--version`, `--type f`, `--extension rs`, regex filter, `--hidden --type f`, `--size +1k`, and `--size -100b`) exited `0` via `ExitProcess` with `hle_errors=0`, `import_calls_stubbed=0`, `fault_count=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_objects_leaked=0`, passing exact file list parity checks in Python.
- **`wez/wezterm` (`20240203-110809-5046fc22`, MIT, Rust/C++ GPU desktop GUI terminal suite):**
  - `wezterm.exe` (`339/339`), `wezterm-gui.exe` (`475/475`), `wezterm-mux-server.exe` (`331/331`), `strip-ansi-escapes.exe` (`100/100`), and `libEGL.dll` (`92/92`) already had `0` unresolved Linux HLE imports.
  - Adding `wezterm_ext.rs` closed the remaining gaps in the bundled components:
    - `conpty.dll`: `100/101` to **`101/101`** (`unresolved=0`)
    - `libGLESv2.dll`: `136/141` to **`141/141`** (`unresolved=0`, Windows `unsupported=5` to `0`)
    - `mesa/opengl32.dll`: `214/215` to **`215/215`** (`unresolved=0`)
    - `OpenConsole.exe`: `374/406` to **`399/406`** (`unresolved=32` to `7`, Windows `unsupported=1` to `0`)
  - CLI tests (`wezterm.exe --version`, `wezterm.exe ls-fonts`, `wezterm-mux-server.exe --version`, `wezterm-gui.exe --version`, and `strip-ansi-escapes.exe`) all exited `0` via `ExitProcess` with `hle_errors=0`, `import_calls_stubbed=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_objects_leaked=0`.
  - Under live WSLg (`WAYLAND_DISPLAY=wayland-0`, `DISPLAY=:0`, `XDG_RUNTIME_DIR=/run/user/1000`), `timeout 8 al-run --exec wezterm-gui.exe --guest-args "start -- /bin/sh"` (and with `--always-new-process`) started up, initialized `mux::connui`, invoked `libEGL` (logging expected Mesa DRI2/Zink warnings under WSLg without a direct DRM fd), constructed `wezterm_gui::termwindow`, started `wezterm_mux_server_impl::local`, and remained alive until the 8s timeout (`exit=124`).

## Official Archives and Binaries

All downloads, extracted binaries, synthetic corpus files, scripts, logs, and trace JSON outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w115_722/`.

### Downloads

- `ripgrep-16.0.0-x86_64-pc-windows-msvc.zip` (`1,782,487` B): `f418ae83e63046a94a7b5f3a44bf3a169f66e689164856ecee02547131c73931`
  - `https://github.com/BurntSushi/ripgrep/releases/download/16.0.0/ripgrep-16.0.0-x86_64-pc-windows-msvc.zip`
- `fd-v10.5.2-x86_64-pc-windows-msvc.zip` (`1,564,536` B): `7edac75ef96b7e9a01ebb251a21ee86ea365a09adcfb865f1ec3346a906153b6`
  - `https://github.com/sharkdp/fd/releases/download/v10.5.2/fd-v10.5.2-x86_64-pc-windows-msvc.zip`
- `WezTerm-windows-20240203-110809-5046fc22.zip` (`66,162,319` B): `57e5d03b585303d81e8b8e96d1230362852eb39aca92b3b29c7a42cfb82f9ac4`
  - `https://github.com/wezterm/wezterm/releases/download/20240203-110809-5046fc22/WezTerm-windows-20240203-110809-5046fc22.zip`

### Extracted PE64 Binaries and Import Audit

| Binary | Size | SHA-256 | Sections / Relocs / TLS / SEH | Linux HLE (Before -> After) |
| :--- | :---: | :--- | :--- | :---: |
| `rg.exe` | `4,074,496` B | `a140ac0ec5346e6aa59e13bdb09f001237632bafcede54c13b885e08efcecf64` | 7 / 13,388 / 192 B (0 cb) / 3,854 | `132/132` (`unresolved=0`) |
| `fd.exe` | `4,163,584` B | `2fe8ed92c57e0d1b3a84b66cf69ec8fac15330d0012147a64b4be521bbddfa83` | 6 / 10,044 / 177 B (0 cb) / 8,017 | `142/142` (`unresolved=0`) |
| `wezterm.exe` | `27,744,768` B | `6c481f2197fc6a51696a786e9403c116421e7364dcb134b91f787a4020d692bb` | 7 / 87,646 / 760 B (1 cb) / 70,526 | `339/339` (`unresolved=0`) |
| `wezterm-gui.exe` | `67,704,832` B | `9491ca934f32d008329ae084e88305975b16a89f830af7df5750a6186b59f4ce` | 7 / 286,222 / 896 B (1 cb) / 124,147 | `475/475` (`unresolved=0`) |
| `wezterm-mux-server.exe` | `28,618,240` B | `9b768a05eba4ff05e79ba5c9426bbd7ff9c028f89047be6f1e0088ce5a279143` | 7 / 90,632 / 760 B (1 cb) / 76,169 | `331/331` (`unresolved=0`) |
| `strip-ansi-escapes.exe` | `1,245,696` B | `ac6b05ae682c120778791eb942895db8fe1e513787c718df6996a3895d82c1c3` | 6 / 2,882 / 128 B (1 cb) / 2,953 | `100/100` (`unresolved=0`) |
| `OpenConsole.exe` | `1,395,712` B | `6b0e73145462116b2ed3d422ac71e25c8554b1a52295d8cf55cf6025775276ee` | 7 / 2,570 / 8 B (0 cb) / 4,133 | `374/406` -> `399/406` (`unresolved=7`) |
| `conpty.dll` | `99,328` B | `2f09eaa55c60e11241ca21fff19336529470d9b76a77bcb45de78cfabdb50308` | 5 / 300 / 8 B (0 cb) / 382 | `100/101` -> `101/101` (`unresolved=0`) |
| `libEGL.dll` | `403,968` B | `21a18f35147c0c1413c94a6354a9b5e4f58cddb54d2adac664a6478e47df054b` | 18 / 1,560 / 288 B (1 cb) / 1,257 | `92/92` (`unresolved=0`) |
| `libGLESv2.dll` | `4,839,936` B | `7360d7e4d2ed34d1b6224fcb00592db3f86827bb75106a89dc457504df188618` | 10 / 27,378 / 304 B (1 cb) / 10,214 | `136/141` -> `141/141` (`unresolved=0`) |
| `mesa/opengl32.dll` | `37,774,848` B | `d109ab0e8f7aa6f00992368b72c9a8aa0cf6d1b1563c3ab1caedbdba9c4476ba` | 6 / 92,502 / 8 B (0 cb) / 102,336 | `214/215` -> `215/215` (`unresolved=0`) |

(Remaining 7 unresolved Linux HLE symbols in `OpenConsole.exe`: `api-ms-win-shcore-obsolete-l1-1-0.dll!CommandLineToArgvW`, five `ext-ms-win-uiacore-l1-1-{0,1}.dll` UI Automation functions forwarded to `kernel32.dll`, and `OLEAUT32.dll!#26`.)

Note: All 11 binaries had `0` AMD-only ISA rewrite sites across `.pdata` scans.

## HLE Additions (`crates/al-hle/src/win64_os_ext/wezterm_ext.rs`)

Wired `wezterm_ext` into `crates/al-hle/src/win64_os_ext/mod.rs` with zero changes outside `crates/al-hle/src/win64_os_ext/`:

- **`d3d9.dll` (delay imports of `libGLESv2.dll`, stubbed):** `D3DPERF_BeginEvent`, `D3DPERF_EndEvent`, `D3DPERF_GetStatus`, `D3DPERF_SetMarker`, `Direct3DCreate9` (returns null cleanly so ANGLE skips D3D9 fallback).
- **`usp10.dll`:** `ScriptIsComplex` (scans UTF-16 slice for combining marks, RTL/Arabic/Hebrew/Indic/Thai/Myanmar/Khmer, bidi controls, and surrogates; returns `S_OK` or `S_FALSE`).
- **`advapi32.dll`:** `EventActivityIdControl` (supports `GET_ID`, `SET_ID`, `CREATE_ID`, `GET_SET_ID`, and `CREATE_SET_ID` with deterministic monotonic 16-byte thread-local GUIDs).
- **`combase.dll`:** `IIDFromString` (forwarded to `gui_apps_batch6`), `RoOriginateError`, `RoRegisterActivationFactories`, `RoRevokeActivationFactories`, `WindowsIsStringEmpty`, and `WindowsStringHasEmbeddedNull` (using the existing `api_set_ext` `HSTRING` pool).
- **`ucrtbase.dll` / `msvcrt.dll`:** `_lock_locales`, `_unlock_locales` (using a `compare_exchange_weak` loop to avoid Rust deprecation warnings on `fetch_update`), and `__strncnt`.
- **`kernel32.dll` / `kernelbase.dll`:** `GetDiskFreeSpaceExA` (converts ANSI path to UTF-16 and delegates to `godot_batch3::get_disk_free_space_ex_w`), `WaitForThreadpoolWaitCallbacks`, and canonical API-set forwards for `CreateProcessAsUserW`, `LoadStringW`, `PathFileExistsW`, `PathFindFileNameW`, and `PathIsSameRootW`.
- **`gdi32.dll`:** `GetCharABCWidthsW` (monotonic monospace `ABC` metrics `0/8/0`) and `GetOutlineTextMetricsW` (`232`-byte MSVC x64 `OUTLINETEXTMETRICW` with compile-time size assertion).
- **`user32.dll` (stubbed):** `EnableScrollBar`, `InvertRect`, `ScrollDC`, `ScrollWindowEx`, `SendNotifyMessageW`.
- **`oleaut32.dll` ordinal forwards (verified against Win64 SDK and Wine specs):** `#6` (`SysFreeString`), `#9` (`VariantClear`), and `#411` (`SafeArrayCreateVector`) forwarding to `crate::oleaut32_com`.
- **`shell32.dll` ordinal stub:** `#102` (`SHCoCreateInstance`, zeroes `*ppv` and returns `E_NOINTERFACE`).
- Added 5 unit test functions covering lookup/classification, UTF-16 complex-script detection, `__strncnt`, `EventActivityIdControl`, `GetCharABCWidthsW`, `GetOutlineTextMetricsW`, `GetDiskFreeSpaceExA`, `d3d9.dll` delay stubs, WinRT `HSTRING` helpers, locale locking, and `SHCoCreateInstance`.

## Live Run Results

Executed under `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on `llvmpipe (LLVM 21.1.8, 256 bits)` (Vulkan `1.4.335`). Every completed trace run reported `exit_code=0 (ExitProcess)`, `unresolved_imports=0`, `import_calls_stubbed=0`, `hle_errors=0`, `fault_count=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_objects_leaked=0`.

### `BurntSushi/ripgrep` (`16.0.0`)

| Workload | HLE Calls | Wall | Parity Check |
| :--- | :---: | :---: | :--- |
| `rg.exe --version` | `604` | `454.03ms` | PASS (`ripgrep 16.0.0 (rev 669cb4c755)`) |
| `rg.exe --json --sort path needle` | `20,192` | `844.79ms` | PASS (exact file/line/text match across 5 files) |
| `rg.exe --count --sort path needle` | `20,154` | `807.21ms` | PASS (`alpha.txt:1, beta.rs:2, sub1/gamma.md:1, sub2/zeta.rs:1, sub3/report_01.txt:1`) |
| `rg.exe --glob *.rs --sort path -n needle` | `20,389` | `629.40ms` | PASS (exact matches in `beta.rs`, `sub2/zeta.rs`) |
| `rg.exe -C 1 --sort path -n NEEDLE` | `20,117` | `747.10ms` | PASS (exact before/after context lines in `sub1/gamma.md`) |
| `rg.exe --sort path -n <unicode>` | `20,700` | `771.78ms` | PASS (matched UTF-8 Latin, Japanese, and Greek across 5 files) |
| `rg.exe --hidden --sort path -n needle` | `20,252` | `891.01ms` | PASS (exact 7 files including `.hidden_file.txt` and `sub2/.hidden_dir/secret.rs`) |

### `sharkdp/fd` (`v10.5.2`)

| Workload | HLE Calls | Wall | Parity Check |
| :--- | :---: | :---: | :--- |
| `fd.exe --version` | `1,538` | `219.34ms` | PASS (`fd 10.5.2`) |
| `fd.exe --type f .` | `12,511` | `294.65ms` | PASS (13/13 non-hidden files) |
| `fd.exe --extension rs .` | `15,749` | `300.77ms` | PASS (`beta.rs`, `sub2/zeta.rs`) |
| `fd.exe report_0[12]` | `17,613` | `287.46ms` | PASS (`sub3/report_01.txt`, `sub3/report_02.txt`) |
| `fd.exe --hidden --type f .` | `13,943` | `285.36ms` | PASS (15/15 files including hidden) |
| `fd.exe --type f --size +1k .` | `16,333` | `292.83ms` | PASS (`large.dat`, `sub1/deep/epsilon.bin`, `sub2/zeta.rs`) |
| `fd.exe --hidden --type f --size -100b .` | `18,265` | `321.28ms` | PASS (12/12 files <= 100 B) |

### `wez/wezterm` (`20240203-110809-5046fc22`)

| Workload | Exit | HLE Calls | Wall | Result |
| :--- | :---: | :---: | :---: | :--- |
| `wezterm.exe --version` | `0` (`ExitProcess`) | `1,219` | `531.70ms` | Printed `wezterm 20240203-110809-5046fc22` |
| `wezterm.exe ls-fonts` | `0` (`ExitProcess`) | `1,337` | `2,085.72ms` | Printed full built-in font fallback list (`3,920` B) |
| `wezterm-mux-server.exe --version` | `0` (`ExitProcess`) | `246` | `624.30ms` | Printed `wezterm-mux-server 20240203-110809-5046fc22` |
| `wezterm-gui.exe --version` | `0` (`ExitProcess`) | `468` | `774.75ms` | Printed upstream string `wezterm-gui someone forgot to call assign_version_info` |
| `strip-ansi-escapes.exe` | `0` (`ExitProcess`) | `132` | `180.66ms` | Stripped ANSI SGR sequences (`hello world`) |
| `timeout 8 wezterm-gui.exe start -- /bin/sh` (WSLg) | `124` (timeout) | live | `8s` | Initialized `mux::connui`, `libEGL` (expected DRI2/Zink warnings), `wezterm_gui::termwindow`, and `wezterm_mux_server_impl::local` |

Note on live WSLg diagnostics from `wezterm-gui.exe`:
- `mux::connui` logged `Configuration Error: Access is denied. (os error 5)` twice (expected sandboxed profile/config path policy).
- `libEGL` logged `failed to get driver name for fd -1`, `MESA-LOADER: failed to retrieve device information`, `ZINK: failed to choose pdev`, and `egl: failed to create dri2 screen`.
- `wezterm_gui::termwindow` logged `Error while getting OS parameters: The system cannot find the file specified. (os error 2)` twice.
- `wezterm_mux_server_impl::local` logged `accept failed: Win32 error 0x00002733. (os error 10035)` (`WSAEWOULDBLOCK`).

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings; `1m 01s`).
  - `cargo test -p al-hle -j 2 --lib -q`: passed (`1182 passed; 0 failed; 1 ignored; 13.97s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.05s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`5m 01s`).
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: run and passed inside `D:\AnotherLayer-wt-722`.
