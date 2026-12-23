# Entry #665: M12 Prebuilt `qpdf.exe` (C++), `mlr.exe` (Go), `just.exe` (Rust) and `msvcp140.dll` iostream Exports

**Date:** 2026-12-23
**Branch:** `entry665-m12-prebuilt-qpdf-miller-just-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Tested three unmodified official prebuilt Windows x64 binaries (zero recompilation) directly under `al-run --exec --no-gpu` on Linux WSL: `qpdf.exe` (`qpdf/qpdf v12.4.4`, Apache-2.0, C++ PDF engine with `qpdf30.dll`), `mlr.exe` (`johnkerl/miller v6.25.0`, BSD-2, Go CSV/JSON/Markdown data processor), and `just.exe` (`casey/just 1.60.0`, CC0, Rust MSVC command runner).

- **`mlr.exe 6.25.0`:** Passed all 4 workloads on the first run (`exit_code=0`, `hle_errors=0`, `wx_violations=0`, `live_com_leaked=0`). Multi-stage CSV filter + computed column + sort, group-by aggregations to JSON (`sum`, `mean`, `count`), and group-by aggregations to Markdown tables all matched host Python reference calculations exactly.
- **`just.exe 1.60.0`:** Passed all 8 parsing, inspection, and expression evaluation workloads on the first run (`--version`, `--list`, `--evaluate`, `--evaluate greeting`, `--evaluate upper_proj`, `--dump`, `--summary`, and `--dry-run build linux`), all with `exit_code=0`, `hle_errors=0`, and `wx_violations=0`. Recipe execution via `--shell` returned the intentional sandboxed `CreateProcessW` `ERROR_ACCESS_DENIED` (`os error 5`) in `crates/al-hle/src/win64_os_ext/bgfx_wgpu_100.rs:1412`.
- **`qpdf.exe 12.4.4` (MSVC64):** Initially failed to load `qpdf30.dll` and `qpdf.exe` due to 15 missing `msvcp140.dll` exports (`std::cin` plus 14 `ios_base`/`basic_ios`/`basic_streambuf`/`basic_istream` methods). Added all 15 exports and focused unit tests in `crates/al-hle/src/win64_os_ext/human_cpp_batch2.rs` (reusing the existing singleton/vtable/offset infrastructure with zero duplicates). After rebuilding `al-run`, `qpdf.exe` passed `--version`, `--check`, `--show-npages` (on both `MILESTONE_SUMMARY.pdf` and `ENGINEERING_NOTEBOOK.pdf`), `--linearize` + `--check-linearization`, split and merge (`--pages`), and AES-256 (`R = 6` / `AESv3`) `--encrypt`, `--show-encryption`, `--decrypt`, and `--check` with `hle_errors=0` and `wx_violations=0`.

Also downloaded and probed `qpdf-12.4.4-mingw64.zip` as a comparison. It hit an out-of-scope blocker in `crates/al-runtime/src/external_exec.rs:957` (`is_known_crt_data_export` includes `"__initenv"` but omits `"__winitenv"`, even though `crates/al-runtime/src/linux64_exec/symbol_table.rs:476` already maps `"__winitenv"`), plus missing `msvcrt.dll` symbols `_stat`, `_wfindfirst`, and `_wfindnext` for MinGW's `qpdf30.dll` and `libstdc++-6.dll`. That blocker was documented cleanly without crossing file scope.

Zero external crates were added. Only `crates/al-hle/src/win64_os_ext/human_cpp_batch2.rs` and this devlog entry were modified/added.

## Official Binaries

All downloads, fixtures, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w100_665/`.

Release archive SHA-256 digests matched GitHub's published release digests:
- `qpdf-12.4.4-msvc64.zip` (`18,505,209` B): `1923ff288877af3ed67dcf3cfa2ef17eebb7e7b230f6775beeb2aa85dbd6cdad`
- `miller-6.25.0-windows-amd64.zip` (`6,479,476` B): `89c0136de8a9af2dc4724b15126a57a97d2d7cfeaa34a9d08c1f4eb2bf63631c`
- `just-1.60.0-x86_64-pc-windows-msvc.zip` (`2,520,936` B): `a23fd42ff359286f4e5144c95d577c5dcda5f8ad4087c0c57ed03178c71adec0`
- `qpdf-12.4.4-mingw64.zip` (probe only): `d169daa7986b9da34e336e6f8be10b873f65ae39cf280658f16e168230c00f7f`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `qpdf.exe` (MSVC64) | `12.4.4` | Apache-2.0 | `19,456` B | `0e55f6c92032a4619b7018100142f930d8beaa37594527a09f9cc4875834e3de` | 6 sections, 44 relocs, 0 TLS, 59 SEH, 67 imports (`qpdf30.dll` loaded dynamically) |
| `qpdf30.dll` (MSVC64) | `12.4.4` | Apache-2.0 | `7,424,512` B | `9f23116d9369736490ae1aa8523935e1147ad80cff8b6e223fd86801af78b0ef` | MSVC x64 PDF engine library |
| `mlr.exe` | `6.25.0` | BSD-2 | `18,709,504` B | `251fb8bae596866f4378cdd97dfd92170f660861245b9c1a4ed7db06cbc95057` | 8 sections, 88,928 relocs, 0 TLS, 12,625 SEH, 50 imports (`unresolved=0`) |
| `just.exe` | `1.60.0` | CC0 | `6,496,256` B | `b2097c82055681a838bd04635a0d17e53b7ca8f4131810274a97c9f7980c0886` | 6 sections, 14,266 relocs, 0 TLS, 11,040 SEH, 142 imports (`unresolved=0`) |

## HLE Changes (`crates/al-hle/src/win64_os_ext/human_cpp_batch2.rs`)

Added 15 missing `msvcp140.dll` exports needed by `qpdf.exe` and `qpdf30.dll` (reusing the existing `init_std_ostream`, `STREAMBUF_VTABLE`, `LOCALE_SINGLETON`, and `ios_base`/`basic_ios`/`basic_streambuf` offsets, with zero new files and zero duplicate tables):

- Data singleton: `?cin@std@@3V?$basic_istream@DU?$char_traits@D@std@@@1@A` (already recognized by `al-runtime`'s `is_msvcp_data_export`, tied to `std::cout` with `_Chcount = 0` at `+0x08` and `CIN_STREAMBUF_OBJ`).
- `basic_ios<char>`: `?fill@?$basic_ios@DU?$char_traits@D@std@@@std@@QEBADXZ`, `?rdbuf@?$basic_ios@DU?$char_traits@D@std@@@std@@QEBAPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@XZ`, `?tie@?$basic_ios@DU?$char_traits@D@std@@@std@@QEBAPEAV?$basic_ostream@DU?$char_traits@D@std@@@2@XZ`.
- `ios_base`: `?flags@ios_base@std@@QEBAHXZ`, `?setf@ios_base@std@@QEAAHHH@Z`, `?unsetf@ios_base@std@@QEAAXH@Z`, `?width@ios_base@std@@QEBA_JXZ`, `?width@ios_base@std@@QEAA_J_J@Z`.
- Manipulator: `?setbase@std@@YA?AU?$_Smanip@H@1@H@Z` (with `hle_smanip_setbase` updating `IOS_BASEFIELD`).
- `basic_streambuf<char>`: `?gbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z`, `?setg@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z`, `?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD0@Z`, `?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z`.
- `basic_istream<char>`: `?get@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@AEAD@Z`.

Added unit test `iostream_ios_streambuf_and_cin_exports_work` covering classification, lookup, `std::cin` initialization/tie/rdbuf/fill, `flags`/`setf`/`unsetf`/`setbase`/`width`, `setg`/`gbump`/`setp` (2-arg and 3-arg), and `basic_istream::get(char&)` (buffered read + EOF/failbit).

## Live Run Results (`al-run --exec --no-gpu`, `timeout 15s`)

Built `al-run` in WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`) from branch `entry665-m12-prebuilt-qpdf-miller-just-and-hle-exports` (based on `a7433f9`).

### `qpdf.exe 12.4.4` (MSVC64)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`crt_exit`) | `3310` / `0` | `0` | `1879.59 ms` | `qpdf version 12.4.4` |
| `--check sample.pdf` (`MILESTONE_SUMMARY.pdf`, `193,429` B) | `0` (`crt_exit`) | `177437` / `0` | `0` | `6172.67 ms` | PDF 1.4, unencrypted, no syntax/stream errors |
| `--show-npages sample.pdf` | `0` (`crt_exit`) | `6193` / `0` | `0` | `2033.74 ms` | `3` |
| `--show-npages notebook.pdf` (`ENGINEERING_NOTEBOOK.pdf`) | `0` (`crt_exit`) | `7557` / `0` | `0` | `331.55 ms` | `12` |
| `--linearize sample.pdf qpdf_msvc_lin.pdf` | `0` (`crt_exit`) | `48876` / `0` | `0` | `4525.55 ms` | `195,913` B written |
| `--check-linearization qpdf_msvc_lin.pdf` | `0` (`crt_exit`) | - / `0` | `0` | - | `qpdf_msvc_lin.pdf: no linearization errors` |
| `sample.pdf --pages . 1/2/3` -> split + `--show-npages` | `0` (`crt_exit`) | `46318`-`46528` / `0` | `0` | `3.01`-`3.44 s` | `p1=138,844` B (`1`), `p2=145,077` B (`1`), `p3=150,721` B (`1`) |
| `--empty --pages p1 p2 p3 -- qpdf_s_merged.pdf` -> `--show-npages` / `--check` | `0` (`crt_exit`) | `41534` / `0` | `0` | `1415.08 ms` | `295,741` B, `3` pages, no syntax/stream errors |
| `--object-streams=disable --encrypt userpass ownerpass 256 -- sample.pdf sample_enc.pdf` | `0` (`crt_exit`) | `172913` / `0` | `0` | `3783.38 ms` | `201,217` B, `%PDF-1.7`, `/Encrypt` present |
| `--password=userpass --show-encryption sample_enc.pdf` | `0` (`crt_exit`) | `148464` / `0` | `0` | `688.53 ms` | `R = 6`, `P = -4`, `AESv3` (stream/string/file) |
| `--password=userpass --decrypt sample_enc.pdf sample_dec.pdf` -> `--show-npages` / `--check` | `0` (`crt_exit`) | `191957` / `0` | `0` | `3856.83 ms` | `195,162` B, `/Encrypt` removed, `3` pages, no errors |
| `tiny3.pdf` default `--linearize` + split `1-2`/`3` + merge + AES-256 round-trip | `0` (`crt_exit`) | `5291`-`150886` / `0` | `0` | `0.22`-`2.40 s` | `tiny3_enc.pdf` (`2,078` B, `/Encrypt=True`, plaintext hidden), `tiny3_dec_raw.pdf` recovers all 3 plaintext page strings |
| Wrong password / missing password on encrypted PDFs | non-zero (`0xe06d7363`) | `66226`-`78912` / `0` | `0` | `0.38`-`0.70 s` | Rejected cleanly via `CxxThrowException` |

Note: On `sample.pdf` under unoptimized debug `al-run`, combining 2-page split (`sample.pdf --pages . 2-z`) or default object-stream AES-256 encryption hit the `15s` cap mid-write (`88,488` B and `41,266` B written) because `qpdf30.dll` issues roughly `3.2M`-`3.7M` `api-ms-win-crt-heap-l1-1-0.dll` calls per AES-256 operation. Splitting pages 1/2/3 individually, encrypting `sample.pdf` with `--object-streams=disable`, and running the full default-flags AES-256 flow on `tiny3.pdf` all completed in `0.22 s` to `3.86 s`.

### `mlr.exe 6.25.0`

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `1664` / `0` | `0` | `1488.40 ms` | `mlr 6.25.0` |
| `--csv filter '$units >= 3' then put '$revenue = $units * $unit_price' then sort -nr revenue sales.csv` | `0` (`ExitProcess`) | `2758` / `0` | `0` | `269.56 ms` | Exact Python match (`9/9` rows) |
| `--icsv --ojson put ... then stats1 -a sum,mean,count -f units,revenue -g region,category then sort -f region,category sales.csv` | `0` (`ExitProcess`) | `2554` / `0` | `0` | `257.48 ms` | Exact Python match (`6/6` groups) |
| `--icsv --omd put ... then stats1 -a sum -f units,revenue -g region then sort -f region sales.csv` | `0` (`ExitProcess`) | `2234` / `0` | `0` | `277.93 ms` | Exact Python Markdown table match (`5/5` lines) |

### `just.exe 1.60.0`

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `2126` / `0` | `0` | `1924.98 ms` | `just 1.60.0` |
| `--list` | `0` (`ExitProcess`) | `7574` / `0` | `0` | `477.69 ms` | Lists `build`, `check`, `default` with doc comments |
| `--evaluate` | `0` (`ExitProcess`) | `6795` / `0` | `0` | `450.76 ms` | Evaluates `combo`, `greeting`, `mode`, `project`, `upper_proj` |
| `--evaluate greeting` | `0` (`ExitProcess`) | `6787` / `0` | `0` | `496.39 ms` | `hello anotherlayer` |
| `--evaluate upper_proj` | `0` (`ExitProcess`) | `6781` / `0` | `0` | `691.24 ms` | `ANOTHERLAYER` |
| `--dump` | `0` (`ExitProcess`) | `6413` / `0` | `0` | `2246.99 ms` | Canonical formatted `justfile` output |
| `--summary` | `0` (`ExitProcess`) | `6405` / `0` | `0` | `766.11 ms` | `build check default` |
| `--dry-run build linux` | `0` (`ExitProcess`) | `7040` / `0` | `0` | `289.22 ms` | `echo build linux anotherlayer-m12` on stderr |
| `--shell .../mlr.exe --shell-arg --version check` | `1` (`ExitProcess`) | `7150` / `0` | `0` | `294.92 ms` | Expected sandbox denial: `Access is denied. (os error 5)` |

### Out-of-Scope Observation (`qpdf-12.4.4-mingw64.zip`)

Probing the MinGW64 build of `qpdf 12.4.4` failed during PE import resolution with 3 missing CRT entries blocking the dependency graph:
- `crates/al-runtime/src/external_exec.rs:957`: `is_known_crt_data_export` lists `"__initenv"` but omits `"__winitenv"`, even though `crates/al-runtime/src/linux64_exec/symbol_table.rs:476` already returns `env.crt_data.wenviron` for `"__winitenv"`.
- `msvcrt.dll!_stat` (imported by MinGW `qpdf30.dll`) and `msvcrt.dll!_wfindfirst` / `_wfindnext` (imported by `libstdc++-6.dll`).

Because `external_exec.rs` is outside strict `win64_os_ext/` scope, no edit was made there; the MSVC64 build ran end to end strictly within `win64_os_ext/`.

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-hle --lib -q`: passed (`1099 passed; 0 failed; 1 ignored; 12.06s`)
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: passed (`1 passed; 0 failed; 0.03s`)
  - `cargo run -p xtask -- policy`: passed (`1274` files scanned)
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated)
