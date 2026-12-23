# Entry #744: M12 Battle-Tested C++/Win32, Python, Node.js, and Go Windows Apps (`SciTE`, `Python 3.13`, `Node.js`, `Caddy`)

**Date:** 2026-12-23
**Branch:** `entry744-m12-scite-python-node-caddy`
**Milestone:** M12 (App Compatibility)

## Summary

Tested four official, unmodified Windows x64 open-source releases (strictly permissive licenses, downloaded into `/tmp/al_test_744/` outside the repo) under `al-run` on Linux (WSL/WSLg), fixing real Win64 runtime gaps found during extended workload testing:

- **`SciTE 5.7.0` (HPND/MIT, C++ native Win32 editor with `Scintilla.dll` + `Lexilla.dll`):**
  - Static inspection reached `303/303` (`SciTE.exe`), `238/238` (`Scintilla.dll`), and `69/69` (`Lexilla.dll`), all `unsupported=0`.
  - Ran `al-run --exec SciTE.exe --capture scite_final.png --max-frames 1 --guest-args sample.cpp` under WSLg. Visually verified the captured frame (`582x790`, `non_black_px=458373`, `sha256=a6140bc98e11e2c288fb4e82fff859631434a880c5e07dff70a188a0a29e5d8a`) via `read_file`: title bar (`sample.cpp - SciTE`), window min/max/close buttons, 9 native Win32 menus (`File`, `Edit`, `Search`, `View`, `Tools`, `Options`, `Language`, `Buffers`, `Help`), full Lexilla C++ syntax highlighting (includes, comments, bold keywords, strings, numbers), code-folding margin markers, caret, and vertical scrollbar.
  - Exited with `exit_code=0 (ExitProcess)` in `928.47ms` (`hle_calls=47210`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`). Because SciTE only repaints on startup and user events rather than on a continuous loop, `--max-frames 3` waits past timeout when idle whereas `--max-frames 1` captures and closes cleanly.
- **`Python 3.13.17` Embeddable (PSF-2.0, `python.exe` + `python313.dll` + bundled stdlib `.pyd` extensions):**
  - Static inspection reached `388/388` (`python313.dll`), `203/203` (`libcrypto-3.dll`), `33/33` (`libffi-8.dll`), and `132/132` (`sqlite3.dll`), all `unsupported=0`. (`python.exe` showed `43/44` due to sibling `python313.dll`.)
  - Passed `--version` (`Python 3.13.17`) and `py_task.py` (`json`, `hashlib` SHA-256, `math`, `sqlite3` table create/insert/aggregate/sort, and file I/O roundtrip), printing `PY_OK {"math_val": 132.0, "python": "3.13.17", "sha256_prefix": "2e740e1feced1a83", "sorted_apps": ["SciTE", "Python", "Caddy", "Node.js"], "sqlite_avg": 97.5, "sqlite_count": 4, "sqlite_sum": 390}` with `exit_code=0 (crt_exit)`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.
  - Probing individual stdlib modules passed `16/21`: `json`, `hashlib`, `math`, `sqlite3`, `decimal`, `zlib`, `bz2`, `lzma`, `hmac`, `secrets`, `csv`, `xml.etree.ElementTree`, `tempfile`, `base64`, `uuid` (using the new `rpcrt4.dll!UuidCreateSequential`), and `select`.
  - Remaining follow-up gaps noted honestly: `_socket` / `_overlapped` / `asyncio` still hit `ERROR_PROC_NOT_FOUND` on remaining `ws2_32.dll` ordinals (such as `#51 gethostbyaddr`, `#53 getprotobyname`, `#54 getprotobynumber`), `_ssl` needs `crypt32.dll!{CertFreeCRLContext, CertAddStoreToCollection, CertEnumCRLsInStore}`, and `ctypes` needs `ole32.dll!ProgIDFromCLSID`.
- **`Node.js v26.15.1` LTS (MIT, `node.exe`, `100.5 MB`, `80,413` SEH entries, `3` TLS callbacks):**
  - Static inspection reached `430/430` (`unsupported=0`).
  - Passed `--version` (`v26.15.1`) and `node_task.js` (`crypto` SHA-256, `Buffer` base64 roundtrip, `fs`, `JSON`, array reduce), printing `NODE_OK {"node":"v26.15.1","platform":"win32","arch":"x64","roundtrip_ok":true,"base64":"QW5vdGhlckxheWVyLUVudHJ5LTc0NA==","sha256_prefix":"2e740e1feced1a83","sum":102}`.
  - Extended test `node_ext.js` (`crypto` AES-256-GCM, `zlib` gzip and brotli, `URL`, `EventEmitter`, `os.cpus()`, `os.totalmem()`, `setTimeout`) originally crashed in libuv `src\win\util.c:571` (`Assertion failed: result_size == sppi_size`). Fixed `NtQuerySystemInformation` classes `0` and `8` in `cli_batch3_ext.rs` to use live host `std::thread::available_parallelism()` and write the actual filled byte count (`count * 48`). Re-running `node_ext.js` exited with `exit_code=0 (ExitProcess)`, printing `NODE_EXT_OK {"node":"v26.15.1","openssl":"3.5.10","cpus":0,"mem_mb":16384,"aes_gcm_ok":true,"gzip_brotli_ok":true,"emitted":42}` with `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`. (Follow-up: `os.cpus()` returned an empty array without crashing.)
- **`Caddy v2.11.9` (Apache-2.0, Go HTTP server, `52.0 MB`, `47,036` SEH entries):**
  - Static inspection reached `50/50` (`unsupported=0`).
  - Passed `version`, `adapt --config Caddyfile.fmt`, `validate --config Caddyfile.fmt` (`Valid configuration`), `hash-password --plaintext AnotherLayer744` (real bcrypt `$2a$14$...` hash), and `list-modules` (`136` standard modules), all with `exit_code=0 (ExitProcess)`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/cli_batch3_ext.rs`:**
   - Added `iphlpapi.dll!GetIfTable2Ex(level, table)` validating `level <= 2` and allocating a tracked empty `MIB_IF_TABLE2` header freed via `FreeMibTable`.
   - Updated `ntdll.dll!NtQuerySystemInformation` class `0` (`SystemBasicInformation`) to report live `std::thread::available_parallelism().clamp(1, 64)` for `NumberOfProcessors` and `ActiveProcessorsAffinityMask` instead of hardcoded `4`.
   - Updated `ntdll.dll!NtQuerySystemInformation` class `8` (`SystemProcessorPerformanceInformation`) to fill up to `min(buffer_slots, live_cpus)` 48-byte entries and write `count * 48` (or `live_cpus * 48` when the buffer is too small) to `return_length`, fixing the libuv `result_size == sppi_size` assertion in `node.exe`.
   - Extended unit tests covering `GetIfTable2Ex` / `FreeMibTable` and live CPU count sizing for `NtQuerySystemInformation` classes `0` and `8`.
2. **`crates/al-hle/src/win64_os_ext/human_cpp_batch7.rs`:**
   - Added `rpcrt4.dll!UuidFromStringW` (RFC 4122 parser, null string producing nil UUID with `RPC_S_OK`, malformed string returning `RPC_S_INVALID_STRING_UUID = 1705`).
   - Added `rpcrt4.dll!UuidCreateSequential` (RFC 4122 version 1 UUID with monotonic 100-ns timestamp/sequence and variant 1 bits).
   - Registered both in `lookup_export` (and `classify_export` via delegation) and extended unit tests covering `UuidCreateSequential` uniqueness, `UuidToStringW` -> `UuidFromStringW` -> `RpcStringFreeW` roundtrip, null string handling, and malformed string rejection.

## Official Archives and Binaries

All files were downloaded into `/tmp/al_test_744/` (never committed).

| File | Size | SHA-256 | Source / License |
| :--- | :---: | :--- | :--- |
| `wscite570.zip` | `3,184,791` B | `2a3913b267d1b243715751fa25231bf0dc0cee023823d12311358e08349133f9` | `scintilla.org` SciTE `5.7.0` (HPND/MIT) |
| `python-3.13.17-embed-amd64.zip` | `11,441,267` B | `9e35319bffedab8b36ad44d8f377cb4f1733bcec257a0b6d04d94f01486ddb38` | `python.org` `3.13.17` (PSF-2.0) |
| `node-v26.15.1-win-x64.zip` | `41,382,715` B | `d2547f11d5f9b9d227c73ae32ce7c47ea9acfdf1fe77421268909c5e0c37de1e` | `nodejs.org` `v26.15.1` LTS (MIT) |
| `caddy_2.11.9_windows_amd64.zip` | `18,384,117` B | `ad93112d335ee687100c4c9f11bced16ca590377976b7fe7883882b9e797e472` | `caddyserver/caddy` `v2.11.9` (Apache-2.0) |

### Key Extracted Binaries

| Binary | Size | SHA-256 | Static Imports |
| :--- | :---: | :--- | :---: |
| `SciTE.exe` | `1,787,752` B | `0e72886b4c87bcd8f9ccccdb1150130fdb9f3fbe74f48392f2511660b9e850bd` | `303/303` (`unsupported=0`) |
| `Scintilla.dll` | `1,174,888` B | (bundled in `wscite570.zip`) | `238/238` (`unsupported=0`) |
| `Lexilla.dll` | `1,424,744` B | (bundled in `wscite570.zip`) | `69/69` (`unsupported=0`) |
| `python.exe` | `105,696` B | `7c2fc2b303a4ee3cc14cc17b47bc6e8bca98c78792edd123b846a560da44b203` | `43/44` (sibling `python313.dll`) |
| `python313.dll` | `6,142,688` B | `26026530507a7389e7892ce130e7c1753b32a2df03ec3721d45ad8c1705d40eb` | `388/388` (`unsupported=0`) |
| `libcrypto-3.dll` | `6,021,880` B | (bundled in `python-3.13.17-embed-amd64.zip`) | `203/203` (`unsupported=0`) |
| `libffi-8.dll` | `39,696` B | (bundled in `python-3.13.17-embed-amd64.zip`) | `33/33` (`unsupported=0`) |
| `sqlite3.dll` | `1,584,864` B | (bundled in `python-3.13.17-embed-amd64.zip`) | `132/132` (`unsupported=0`) |
| `node.exe` | `100,523,336` B | `b1ace379282a421fdd144e7b4b6870bec23daba268f8919e3405b307d7c5500e` | `430/430` (`unsupported=0`) |
| `caddy.exe` | `52,010,496` B | `2622e239c79df700b0eb92cbd950d1edee365e155a7859f358f0e55f002df591` | `50/50` (`unsupported=0`) |

## Live Run Results (Rebuilt `al-run`)

All passing runs recorded `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

| Workload | Exit | HLE Calls | Wall | Result |
| :--- | :---: | :---: | :---: | :--- |
| `SciTE.exe sample.cpp --capture --max-frames 1` (WSLg) | `0` | `47,210` | `928.47ms` | `582x790`, `458,373` non-black px, PNG verified visually |
| `python.exe --version` | `0` | `98` | `285.65ms` | `Python 3.13.17` |
| `python.exe py_task.py` | `0` | `37,778` | `590.37ms` | `PY_OK` (`json`, `hashlib`, `math`, `sqlite3`, file I/O) |
| `node.exe --version` | `0` | `13,730` | `1250.95ms` | `v26.15.1` |
| `node.exe node_task.js` | `0` | `46,634` | `1350.10ms` | `NODE_OK` (`crypto`, `Buffer`, `fs`, `JSON`) |
| `node.exe node_ext.js` | `0` | `50,766` | `1361.01ms` | `NODE_EXT_OK` (AES-256-GCM, gzip, brotli, URL, EventEmitter, `os.cpus()` no crash) |
| `caddy.exe version` | `0` | `1,580` | `716.78ms` | `v2.11.9 h1:bhZtcRKQOq0fuLvEgCdPYvUxXyGn9kzjG4lh2332DTE=` |
| `caddy.exe adapt --config Caddyfile.fmt` | `0` | `1,691` | `706.78ms` | Valid JSON config emitted |
| `caddy.exe validate --config Caddyfile.fmt` | `0` | `1,803` | `802.11ms` | `Valid configuration` |
| `caddy.exe hash-password --plaintext AnotherLayer744` | `0` | `1,935` | `1508.38ms` | Bcrypt `$2a$14$...` hash emitted |
| `caddy.exe list-modules` | `0` | `1,858` | `727.54ms` | `136` standard modules listed |

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` clippy warnings, `1m 43s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `3m 37s`).
  - `cargo test -p al-hle -j 2 --lib win64_os_ext`: passed (`578 passed; 0 failed; 0 ignored; 10.99s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 1.05s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`5m 00s`).
- `xtask policy --root /mnt/d/AnotherLayer-wt-744` and `xtask devlog-check --root /mnt/d/AnotherLayer-wt-744`: verified prior to commit.
