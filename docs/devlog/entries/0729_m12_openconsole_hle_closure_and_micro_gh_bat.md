# Entry #729: M12 `OpenConsole.exe` `406/406` HLE Closure and Prebuilt `micro`, `gh`, and `bat` on Linux

**Date:** 2026-12-23
**Branch:** `entry729-m12-openconsole-hle-closure-and-micro-gh-bat`
**Milestone:** M12 (App Compatibility)

## Summary

Closed the remaining 7 unresolved Linux HLE imports in `OpenConsole.exe` from Entry #722 (`399/406` to **`406/406`**, `unresolved=0`) inside `crates/al-hle/src/win64_os_ext/wezterm_ext.rs` and `crates/al-hle/src/win64_os_ext/mod.rs` (zero external crates, zero changes outside `crates/al-hle/src/win64_os_ext/`), and live-tested three additional unmodified official prebuilt Windows x64 open-source binaries (strictly permissive licenses, zero recompilation) under `al-run` on Linux WSL:

- **`wez/wezterm` `OpenConsole.exe` (`20240203-110809-5046fc22`, cached from Entry #722):** Reached **`406/406`** Linux HLE import coverage (`unresolved=0`; `hle_intercepted=28`, `host_forwarded=364`, `hle_stubbed=14`).
- **`zyedidia/micro` (`micro-editor/micro`, `v2.0.15`, MIT, Go terminal text editor `micro.exe`):** Resolved `48/48` static imports (`unresolved=0`). All 4 CLI workloads (`--version`, `--help`, `-options`, and `-plugin list`) exited `0` via `ExitProcess` with `hle_errors=0`, `stub=0`, `unhandled=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.
- **`cli/cli` (`v2.108.0`, MIT, Go GitHub CLI `gh.exe`):** Resolved `48/48` static imports (`unresolved=0`). All 5 offline workloads (`--version`, `--help`, `help pr`, `alias list`, and `config list` with `GH_CONFIG_DIR` pointing at a temporary directory) exited `0` via `ExitProcess` with `hle_errors=0`, `stub=0`, `unhandled=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.
- **`sharkdp/bat` (`v0.27.0`, MIT / Apache-2.0, Rust MSVC syntax highlighter `bat.exe`):** Resolved `166/166` static imports (`unresolved=0`). All 8 workloads (`--version`, `--list-languages`, plain colorized `--color=always` on Rust/JSON/C fixtures, and decorated `--decorations=always --color=always --style=numbers,grid` on Rust/JSON/C fixtures) exited `0` via `ExitProcess` with `hle_errors=0`, `stub=0`, `unhandled=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`, emitting full ANSI SGR color sequences and Unicode box-drawing line grids.

None of the 17 live workloads across `micro.exe`, `gh.exe`, or `bat.exe` surfaced any missing static or dynamic (`LoadLibrary` / `GetProcAddress`) HLE exports.

## HLE Changes (`crates/al-hle/src/win64_os_ext/`)

All 7 remaining `OpenConsole.exe` symbols already had matching implementations or stubs inside `al-hle` and only needed forwarding wired in `wezterm_ext.rs` and `mod.rs`:

1. **`shcore.dll!CommandLineToArgvW`** (imported from `api-ms-win-shcore-obsolete-l1-1-0.dll`):
   - Added `wezterm_ext::lookup_export` to the `"uiautomationcore.dll" | "shcore.dll"` arm in `crates/al-hle/src/win64_os_ext/mod.rs`.
   - Forwarded to `shell32::lookup_export("shell32.dll", "CommandLineToArgvW")` and classified as `ImportResolution::HleImplemented`.
2. **Five `ext-ms-win-uiacore-l1-1-{0,1}.dll` UI Automation functions** (canonicalized to `kernel32.dll` / `kernelbase.dll`):
   - `UiaHostProviderFromHwnd`
   - `UiaReturnRawElementProvider`
   - `UiaGetReservedMixedAttributeValue`
   - `UiaGetReservedNotSupportedValue`
   - `UiaRaiseAutomationEvent`
   - Forwarded to `engine_ui_sys::lookup_export("uiautomationcore.dll", sym_name)` and classified as `ImportResolution::HleStubbed` (matching `engine_ui_sys.rs`, moving `OpenConsole.exe` `hle_stubbed` from `9` to `14`).
3. **`oleaut32.dll!#26` (`SafeArrayPutElement`):**
   - Verified against Wine `oleaut32.spec` and Win64 SDK `oleaut32.def` (`26 stdcall SafeArrayPutElement(ptr ptr ptr)`).
   - Forwarded to `crate::oleaut32_com::lookup_export("SafeArrayPutElement")` and classified as `ImportResolution::HleImplemented`.
4. **Unit test coverage:** Extended `wezterm_ext::tests::wezterm_ext_exports_classify_and_resolve` to assert classification and `lookup_win64_os_export` resolution for all 7 symbols.

### Rebuilt `OpenConsole.exe` Audit

Before (`al-run` from Entry #722):
- `Imports (69 DLLs, 406 symbols): hle_intercepted=28 host_forwarded=369 hle_stubbed=9 unresolved=0`
- `Linux HLE Import Coverage: handled=399/406 unresolved=7`

After (rebuilt `al-run` in `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run`):
- `Imports (69 DLLs, 406 symbols): hle_intercepted=28 host_forwarded=364 hle_stubbed=14 unresolved=0`
- `Linux HLE Import Coverage: handled=406/406 unresolved=0`
- `ext-ms-win-uiacore-l1-1-0.dll -> kernel32.dll total=2 hle=0 host=0 stub=2 unresolved=0`
- `ext-ms-win-uiacore-l1-1-1.dll -> kernel32.dll total=3 hle=0 host=0 stub=3 unresolved=0`
- `api-ms-win-shcore-obsolete-l1-1-0.dll -> shcore.dll total=1 hle=0 host=1 stub=0 unresolved=0`
- `OLEAUT32.dll total=8 hle=0 host=8 stub=0 unresolved=0`

## Official Archives and Binaries

All new downloads, extracted binaries, fixtures, scripts, logs, and trace JSON outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w116_729/`. `OpenConsole.exe` was reused from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w115_722/`.

### Downloads

- `micro-2.0.15-win64.zip` (`5,148,356` B): `90635c53c11aa2a0d997f5e3ed43528877740725500207640b29551cef18479b`
  - `https://github.com/micro-editor/micro/releases/download/v2.0.15/micro-2.0.15-win64.zip`
- `gh_2.108.0_windows_amd64.zip` (`15,420,133` B): `fbf16c540c4c167fd0b55da15e52cd62ee47a36bdb54e3092583699eff301ef7`
  - `https://github.com/cli/cli/releases/download/v2.108.0/gh_2.108.0_windows_amd64.zip`
- `bat-v0.27.0-x86_64-pc-windows-msvc.zip` (`4,014,447` B): `3c0b0a9765bd4679de82a1f2772c522025eea5a1de5f7b97c6fa119c25721b1b`
  - `https://github.com/sharkdp/bat/releases/download/v0.27.0/bat-v0.27.0-x86_64-pc-windows-msvc.zip`

### Extracted PE64 Binaries and Import Audit

| Binary | Size | SHA-256 | Sections / Relocs / TLS / SEH | AMD Sites | Linux HLE |
| :--- | :---: | :--- | :--- | :---: | :---: |
| `micro.exe` | `12,882,432` B | `77a8b925c885702b5605b4aebb8e77c7b15e5b03beeb14b7aa7e12b2b8d4ef3f` | 8 / 45,986 / 0 B / 11,997 | `0` | `48/48` (`unresolved=0`) |
| `gh.exe` | `42,445,624` B | `0f91a3524706cd8dd4842ba269d972952683e5380dbf73c86330195e7a6e8cab` | 9 / 184,114 / 0 B / 33,272 | `0` | `48/48` (`unresolved=0`) |
| `bat.exe` | `8,411,136` B | `2bbc1d075854847671e92646fa3b8df65265683d82a4e0011dfbcd87e94b40f4` | 6 / 14,576 / 273 B (0 cb) / 13,451 | `0` | `166/166` (`unresolved=0`) |

## Live Run Results

Executed under `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on `llvmpipe (LLVM 21.1.8, 256 bits)` (Vulkan `1.4.335`). All 17 runs exited `0` via `ExitProcess` with `stderr=0 B`, `hle_errors=0`, `stub=0`, `unhandled=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

| Workload | HLE Calls | dynL / dynP | Wall | Payload | Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `micro.exe --version` | `460` | `9 / 24` | `272.52ms` | `68` B | `Version: 2.0.15`, `Commit hash: 6a62575b` |
| `micro.exe --help` | `541` | `9 / 24` | `279.44ms` | `1,570` B | Full CLI usage and flags |
| `micro.exe -config-dir <tmp> -options` | `680` | `9 / 24` | `296.02ms` | `3,563` B | Full editor options and defaults |
| `micro.exe -config-dir <tmp> -plugin list` | `1,212` | `9 / 26` | `348.22ms` | `180` B | Listed 7 built-in plugins (`autoclose`, `comment`, `diff`, `ftoptions`, `linter`, `literate`, `status`) |
| `gh.exe --version` | `2,287` | `15 / 43` | `529.50ms` | `81` B | `gh version 2.108.0 (2026-12-16)` |
| `gh.exe --help` | `2,261` | `15 / 43` | `537.97ms` | `2,793` B | Full top-level command reference |
| `gh.exe help pr` | `2,195` | `15 / 43` | `551.72ms` | `1,912` B | Full `pr` subcommand help |
| `gh.exe alias list` | `2,104` | `15 / 43` | `540.80ms` | `16` B | `co: pr checkout` (seeded in temp `GH_CONFIG_DIR`) |
| `gh.exe config list` | `2,249` | `15 / 43` | `531.80ms` | `293` B | Printed all default config entries |
| `bat.exe --version` | `1,049` | `2 / 3` | `263.55ms` | `21` B | `bat 0.27.0 (a1a7917)` |
| `bat.exe --list-languages` | `96,807` | `2 / 3` | `406.29ms` | `6,451` B | Full bundled syntax list |
| `bat.exe --color=always sample.rs` | `91,865` | `2 / 3` | `358.01ms` | `2,748` B | `314` ANSI SGR sequences |
| `bat.exe --color=always sample.json` | `74,333` | `2 / 3` | `352.20ms` | `1,329` B | `154` ANSI SGR sequences |
| `bat.exe --color=always sample.c` | `94,249` | `2 / 3` | `358.61ms` | `1,899` B | `214` ANSI SGR sequences |
| `bat.exe --decorations=always --color=always --style=numbers,grid sample.rs` | `92,255` | `2 / 3` | `366.84ms` | `4,124` B | `382` ANSI SGR sequences + line numbers & grid |
| `bat.exe --decorations=always --color=always --style=numbers,grid sample.json` | `74,629` | `2 / 3` | `355.91ms` | `2,471` B | `198` ANSI SGR sequences + line numbers & grid |
| `bat.exe --decorations=always --color=always --style=numbers,grid sample.c` | `94,651` | `2 / 3` | `374.36ms` | `3,314` B | `286` ANSI SGR sequences + line numbers & grid |

(All `bat.exe` fixture commands also passed `--no-config --paging=never`.)

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; `1m 26s`; exFAT hard-link fallback notices only).
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-729` and `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-729`: run and passed.
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings; `1m 31s`).
  - `cargo test -p al-hle -j 2 --lib -q`: passed (`1188 passed; 0 failed; 1 ignored; 15.09s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.09s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`5m 40s`).
  - `al-run --exec OpenConsole.exe --inspect-only`: confirmed `406/406` (`unresolved=0`).
  - `cargo run -p xtask -- policy --root /mnt/d/AnotherLayer-wt-729` and `cargo run -p xtask -- devlog-check --root /mnt/d/AnotherLayer-wt-729`: run and passed.
