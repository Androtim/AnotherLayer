# Entry #891: M12 Batch 40 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `entry891-m12-batch40-real-win64-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **31 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch40.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs` with two minimal `pub(super)` visibility widenings in `godot_batch4.rs` and `uv_ext.rs`), unlocking live Linux execution across **4 major C, C++, Erlang BEAM VM, and Haskell/GHC binaries**:

- `commercialhaskell/stack` `v3.11.1` (`BSD-3-Clause`, 95.4 MB Haskell/GHC build tool): **`KERNEL32.dll!PulseEvent` unlocked `stack.exe` (`501/502` -> `502/502`, `unresolved=0`)**, printing `Version 3.11.1, Git revision 979bf6339fd4d5837c4d2fa8166dc715eef30ee2 x86_64 hpack-0.39.6`, `--numeric-version` (`3.11.1`), and full `--help` (`exit_code=0`, `crt_exit`, `845,318` relocs, `636..661` HLE calls, `hle_errors=0`).
- `trealla-prolog/trealla` `v4.2.21` (`MIT`, C Prolog interpreter and VM with `edit.dll`): **`CreateHardLinkA`, `_filbuf`, `sscanf_s`, and `swscanf_s` unlocked `edit.dll` and `tpl.exe`**, printing `Trealla Prolog (c) Infradig 2020, v4.2.21`, evaluating arithmetic live (`al_prolog_ok(42)`), and solving list-comprehension Prolog queries (`sq([1,4,9,16,25])`, `exit_code=0`, `crt_exit`, `179,823..179,954` HLE calls, `hle_errors=0`).
- `erlang/otp` `OTP-28.5.0.11` (`Apache-2.0`, C/Erlang BEAM VM): **`RegDeleteValueA`, `GetIfEntry`, `GetInterfaceInfo`, and `GetIpAddrTable` unlocked `beam.smp.dll` (`314/318` -> `318/318`, `unresolved=0`, `exit_code=0`, `EntryReturn`, `14,108` SEH entries, `hle_errors=0`)** alongside `erlexec.dll` (`87/87`, `exit_code=0`, `EntryReturn`).
- `f3d-app/f3d` `v4.0.1` (`BSD-3-Clause`, C++ VTK 9.6 / Pixar OpenUSD / HDF5 / NetCDF 3D viewer): **22 missing OS exports** (`_getdcwd`, `_dpcomp`, `nexttoward`, `?iword@ios_base@std@@QEAAAEAJH@Z`, `?pword@ios_base@std@@QEAAAEAPEAXH@Z`, `?xalloc@ios_base@std@@SAHXZ`, `PathIsDirectoryEmptyW`, `SHLWAPI.dll!#12` (`SHCreateMemStream`), `_splitpath`, `_getmbcp`, `_fgetc_nolock`, `_ungetc_nolock`, `SetViewportExtEx`, `SetWindowExtEx`, `GetSystemWindowsDirectoryA`, `basic_streambuf<char>` copy ctor/assign, `basic_istream<char>::operator>>(unsigned long&)`, `basic_istream<char>::getline(char*, streamsize, char)`, `std::setiosflags`, `ctype<wchar_t>::toupper`, and `std::wcerr`) unlocked **`hdf5.dll` (`exit_code=0`), `netcdf.dll` (`exit_code=0`), `usd_ms.dll` (`exit_code=0`, ran `Arch_ValidateAssumptions`), and `f3d.dll` (88.7 MB, `150,506` SEH entries, `222,730` relocs, `exit_code=0`, `EntryReturn`, `3,364` HLE calls, `hle_errors=0`)**. Both `f3d-console.exe` and `f3d.exe` now load the entire dependency graph and execute `20,366` HLE calls (`hle_errors=0`) before throwing `std::bad_optional_access`. As a bonus, `_dpcomp` also clears the OS math gap noted on `contour.exe` in Entry #887.

It live-verifies **17 strictly permissive (MIT / Apache-2.0 / BSD-3-Clause)** official, unmodified Windows x64 open-source releases (**15 full `.exe` apps exiting `0` plus `erlang/otp` `beam.smp.dll`/`erlexec.dll` and `f3d` `f3d.dll`/`hdf5.dll`/`netcdf.dll`/`usd_ms.dll` unlocked to `exit_code=0` `EntryReturn`**, zero overlap with Batches 1-39, unpacked strictly inside `/tmp/m12_batch40/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C, C++ (VTK/OpenUSD/HDF5/NetCDF), Erlang BEAM VM, Haskell/GHC, QuickJS/Rust, Go, and Rust MSVC. Every verified run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `commercialhaskell/stack` `v3.11.1` (`BSD-3-Clause`, Haskell/GHC build tool): **unlocked `501/502` -> `502/502`**, `--version`, `--numeric-version` (`3.11.1`), and `--help` (`exit_code=0`, `crt_exit`, `636..661` HLE calls)
2. `trealla-prolog/trealla` `v4.2.21` (`MIT`, C Prolog VM + `edit.dll`): **unlocked**, `--version`, arithmetic evaluation `al_prolog_ok(42)`, and list query `sq([1,4,9,16,25])` (`exit_code=0`, `crt_exit`, `179,823..179,954` HLE calls)
3. `erlang/otp` `OTP-28.5.0.11` (`Apache-2.0`, C/Erlang BEAM VM): **`beam.smp.dll` unlocked `314/318` -> `318/318`** (`exit_code=0`, `EntryReturn`, `14,108` SEH entries) + `erlexec.dll` (`87/87`, `exit_code=0`)
4. `f3d-app/f3d` `v4.0.1` (`BSD-3-Clause`, C++ VTK 9.6 / OpenUSD / HDF5 / NetCDF 3D viewer): **`f3d.dll` (`88.7 MB`, `150,506` SEH entries), `hdf5.dll`, `netcdf.dll`, and `usd_ms.dll` all unlocked to `exit_code=0` (`EntryReturn`, `3,364` HLE calls)**
5. `bytecodealliance/javy` `v9.1.0` (`Apache-2.0`, Rust/QuickJS JS-to-WASM compiler): `--version` (`javy 9.1.0`, `exit_code=0`, `167/167` imports, `76,868` SEH entries, `3,815` HLE calls)
6. `tdewolff/minify` `v2.25.1` (`MIT`, Go HTML/CSS/JS/SVG/JSON minifier): minified `style.css` (`65 B` -> `41 B`, `body{color:#123;background:#fff;margin:0}`) and `page.html` (`80 B` -> `36 B`, `<!doctype html><h1>AnotherLayer</h1>`) (`exit_code=0`, `463` HLE calls)
7. `benhoyt/goawk` `v1.34.0` (`MIT`, Go AWK interpreter with CSV mode): `--version` (`v1.34.0`) and `-i csv` sum over `data.csv` printing `42` (`exit_code=0`, `376` HLE calls)
8. `editorconfig-checker/editorconfig-checker` `v4.1.0` (`MIT`, Go EditorConfig checker): `--version` (`v4.1.0`) and real validation of `ec_test/clean.txt` (`exit_code=0`, `579` HLE calls)
9. `mgechev/revive` `v1.18.0` (`MIT`, Go linter): `-version` (`v1.18.0`) and real lint of `sample.go` reporting `sample.go:1:1: should have a package comment` (`exit_code=0`, `452` HLE calls)
10. `vektra/mockery` `v3.10.0` (`BSD-3-Clause`, Go mock generator): `version` (`v3.10.0`) and `--help` (`exit_code=0`, `574` HLE calls)
11. `filebrowser/filebrowser` `v2.63.23` (`Apache-2.0`, Go web file manager): `version` (`File Browser v2.63.23/e8a388f8`) and `--help` (`exit_code=0`, `940` HLE calls)
12. `charmbracelet/skate` `v1.1.0` (`MIT`, Go encrypted key-value store): `--version` (`skate version v1.1.0`) and `--help` (`exit_code=0`, `554` HLE calls)
13. `bitnami-labs/sealed-secrets` `v0.41.2` (`Apache-2.0`, Go `kubeseal.exe`): `--version` (`kubeseal version: 0.41.2`) and `--help` (`exit_code=0`, `1,197` HLE calls)
14. `enter-tainer/typstyle` `v0.15.4` (`Apache-2.0`, Rust Typst formatter): `--version` (`0.15.4`) and in-place format `typstyle -i doc.typ` (`exit_code=0`, `crt_exit`, `790` HLE calls)
15. `myriad-dreamin/tinymist` `v0.15.14` (`Apache-2.0`, Rust Typst-to-Markdown converter `typlite.exe`): converted `doc.typ` to `doc.md` (`## Hello AnotherLayer\n\nThis is a **Typst** test.`, `49` B, `exit_code=0`, `18,087` HLE calls)
16. `Byron/dua-cli` `v3.2.0` (`MIT`, Rust disk usage analyzer): `--version` (`3.2.0`) and real scan of `dua_sample/` (`4.00 KiB a.bin / 4.00 KiB b.bin / 8.00 KiB total`, `exit_code=0`, `2,757` HLE calls)
17. `sigoden/aichat` `v0.30.0` (`Apache-2.0`, Rust LLM CLI): `--version` (`aichat 0.30.0`) and `--help` (`exit_code=0`, `1,759` HLE calls)

Additional analyzed targets (`git-lfs/git-lfs`, `multiprocessio/dsq`, `moonrepo/moon`, `postgrest/postgrest`, `javy build`, and `f3d-console.exe`/`f3d.exe` runtime frontier) are recorded under Follow-Up Findings below.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch40.rs`)

Implemented **31 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/network escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`. Reused existing repo helpers via two minimal `pub(super)` visibility widenings on `godot_batch4::set_errno` and `uv_ext::resolve_sandbox_path`:

- **`kernel32.dll` / `kernelbase.dll` (3 exports):**
  - `PulseEvent`: validates non-null handle (`ERROR_INVALID_HANDLE` on null), returns `TRUE` with `ERROR_SUCCESS`.
  - `CreateHardLinkA`: converts bounded ANSI paths to UTF-16 and delegates directly to `uv_ext::hle_create_hard_link_w`.
  - `GetSystemWindowsDirectoryA`: writes `"C:\\Windows"` into the caller buffer matching `cli_batch24_ext::GetSystemWindowsDirectoryW`.
- **`advapi32.dll` (1 export):**
  - `RegDeleteValueA`: reads bounded ANSI value name and delegates directly to `default_os_ext().advapi32.reg_delete_value`.
- **`iphlpapi.dll` (3 exports):**
  - `GetIfEntry`: populates the 860-byte Win64 `MIB_IFROW` for loopback interface index `1` (`IF_TYPE_SOFTWARE_LOOPBACK`, MTU `1500`, `IF_OPER_STATUS_OPERATIONAL`).
  - `GetInterfaceInfo`: reports `ERROR_BUFFER_OVERFLOW` (`111`) with required size `4`, or writes `NumAdapters = 0` with `ERROR_SUCCESS`.
  - `GetIpAddrTable`: reports `ERROR_INSUFFICIENT_BUFFER` (`122`) with required size `28`, or writes 1 primary loopback `MIB_IPADDRROW` (`127.0.0.1` / `255.0.0.0`).
- **`shlwapi.dll` (2 exports):**
  - `PathIsDirectoryEmptyW`: resolves the sandboxed path via `uv_ext::resolve_sandbox_path` and checks whether the directory has zero entries.
  - `#12` (`SHCreateMemStream`, verified against Wine `shlwapi.spec` and Geoff Chappell docs): forwarded directly to `shlwapi_ext::lookup_export("shlwapi.dll", "SHCreateMemStream")`.
- **`gdi32.dll` (2 exports):**
  - `SetViewportExtEx`, `SetWindowExtEx`: validate non-null `HDC` (`ERROR_INVALID_HANDLE`), optionally write previous default extent `(1, 1)` to `LPSIZE`, and return `TRUE`.
- **`msvcp140.dll` (10 exports):**
  - `?xalloc@ios_base@std@@SAHXZ`: atomic monotonically increasing slot index allocator.
  - `?iword@ios_base@std@@QEAAAEAJH@Z` / `?pword@ios_base@std@@QEAAAEAPEAXH@Z`: stable per-`(this, idx)` 32-bit `long` and pointer storage slots with safe fallback slot for invalid inputs.
  - `??0?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAA@AEBV01@@Z` / `??4?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAAEAV01@AEBV01@@Z`: `0x68`-byte MSVC x64 `basic_streambuf<char>` copy constructor and self-assignment-safe copy assignment.
  - `??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAK@Z`: delegates to `msvcp140_ext::istream_extract_uint_state` clamped to `u32::MAX`.
  - `?getline@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_JD@Z`: extracts up to `count - 1` bytes until `delim` (consuming `delim` when seen), sets `_Chcount`, and sets `eofbit`/`failbit` per C++ standard.
  - `?setiosflags@std@@YA?AU?$_Smanip@H@1@H@Z`: hidden-sret `_Smanip<int>` manipulator matching `human_cpp_batch2::hle_std_setbase`.
  - `?toupper@?$ctype@_W@std@@QEBA_W_W@Z`: BMP uppercase conversion for `wchar_t`.
  - `?wcerr@std@@3V?$basic_ostream@_WU?$char_traits@_W@std@@@1@A`: data export providing an initialized `std::basic_ostream<wchar_t>` singleton backed by stderr output.
- **`ucrtbase.dll` / `msvcrt.dll` (10 exports):**
  - `_getdcwd`: validates drive `0..=26`, returns sandboxed drive root without leaking host Linux paths, supporting both caller buffers (`ERANGE` when too small) and tracked null-buffer allocation.
  - `_splitpath`: delegates directly to `gui_apps_batch9::hle_splitpath_s`.
  - `_getmbcp`: returns `0` (SBCS `"C"` locale).
  - `_dpcomp`: returns `_FP_LT` (`1`), `_FP_EQ` (`2`), `_FP_GT` (`4`), or `0` on unordered NaN.
  - `nexttoward`: delegates directly to `godot_msvcrt_gdi_final::hle_crt_nextafter` (`long double` is IEEE 754 binary64 on Win64 MSVC ABI).
  - `sscanf_s` / `swscanf_s`: secure format scanners consuming MSVC trailing buffer-size arguments for `%s` and `%c` alongside signed/unsigned integer bases and `%n`.
  - `_filbuf`, `_fgetc_nolock`, `_ungetc_nolock`: bounded per-stream 1-byte pushback buffer returning `EOF` (`-1`) when empty or invalid.

## Live-Verified Batch 40 Applications and Functional Outputs

All runs used `/home/androtim/al-cache/target-slot2-wsl/debug/al-run --exec <exe> --no-gpu` and reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `commercialhaskell/stack` `v3.11.1` (BSD-3-Clause, Haskell/GHC build tool)
- **Unlocked by Batch 40:** `KERNEL32.dll!PulseEvent` moved `stack.exe` from `501/502` to `502/502` (`unresolved=0`).
- `stack.exe --version`: printed `Version 3.11.1, Git revision 979bf6339fd4d5837c4d2fa8166dc715eef30ee2 x86_64 hpack-0.39.6` (`exit_code=0`, `crt_exit`, `845,318` relocs, `hle_calls=636`, `wall=759.06ms`).
- `stack.exe --numeric-version` (`3.11.1`) and `--help`: exited `0` (`crt_exit`).

### 2. `trealla-prolog/trealla` `v4.2.21` (MIT, C Prolog interpreter and VM)
- **Unlocked by Batch 40:** `CreateHardLinkA`, `_filbuf`, `sscanf_s`, and `swscanf_s` unlocked `edit.dll` and `tpl.exe`.
- `tpl.exe --version`: printed `Trealla Prolog (c) Infradig 2020, v4.2.21` (`exit_code=0`, `crt_exit`, `hle_calls=179,823`, `wall=980.11ms`).
- **Functional Prolog execution:**
  - `-g "X is 6 * 7, write(al_prolog_ok(X)), nl, halt."`: printed `al_prolog_ok(42)` (`exit_code=0`, `crt_exit`, `hle_calls=179,932`, `wall=1,096.35ms`).
  - `-g "findall(Y, (between(1,5,X), Y is X*X), L), write(sq(L)), nl, halt."`: printed `sq([1,4,9,16,25])` (`exit_code=0`, `crt_exit`, `hle_calls=179,954`, `wall=1,144.07ms`).

### 3. `erlang/otp` `OTP-28.5.0.11` (Apache-2.0, C/Erlang BEAM VM)
- **Unlocked by Batch 40:** `RegDeleteValueA`, `GetIfEntry`, `GetInterfaceInfo`, and `GetIpAddrTable` moved `beam.smp.dll` from `314/318` to `318/318` (`unresolved=0`).
- `beam.smp.dll`: exited `0` (`EntryReturn`, `4,962` relocs, `14,108` SEH entries, `wall=127.80ms`).
- `erlexec.dll`: exited `0` (`EntryReturn`, `87/87` imports, `wall=33.81ms`).

### 4. `f3d-app/f3d` `v4.0.1` (BSD-3-Clause, C++ VTK 9.6 / OpenUSD / HDF5 / NetCDF 3D viewer)
- **Unlocked by Batch 40:** cleared all 22 missing OS exports across `hdf5.dll`, `netcdf.dll`, `usd_ms.dll`, and `f3d.dll`.
- `hdf5.dll`: `exit_code=0` (`EntryReturn`, `7,424` SEH entries, `hle_calls=3`, `wall=111.27ms`).
- `netcdf.dll`: `exit_code=0` (`EntryReturn`, `2,311` SEH entries, `hle_calls=9`, `wall=126.90ms`).
- `usd_ms.dll` (23.4 MB Pixar OpenUSD): `exit_code=0` (`EntryReturn`, `48,714` SEH entries, `hle_calls=17`, `wall=431.20ms`).
- `f3d.dll` (88.7 MB VTK 9.6 + OpenUSD + HDF5 + NetCDF): `exit_code=0` (`EntryReturn`, `222,730` relocs, `150,506` SEH entries, `hle_calls=3,364`, `wall=2,614.28ms`).

### 5. `bytecodealliance/javy` `v9.1.0` (Apache-2.0, Rust/QuickJS JS-to-WASM compiler)
- `javy.exe --version`: printed `javy 9.1.0` (`exit_code=0`, `167/167` imports, `76,868` SEH entries, `hle_calls=3,815`, `wall=762.29ms`).

### 6. `tdewolff/minify` `v2.25.1` (MIT, Go web minifier)
- `minify.exe --version`: printed `minify v2.25.1` (`exit_code=0`, `48/48` imports, `hle_calls=388`, `wall=114.97ms`).
- **Functional minification:**
  - `style.css` (`65` B) -> `style.min.css` (`41` B, `body{color:#123;background:#fff;margin:0}`, SHA-256 `e249a6cfd9943c7146c8cb962ae2b4fc11ad2a525d46401a19e5111aeca01439`, `exit_code=0`, `hle_calls=463`, `wall=125.72ms`).
  - `page.html` (`80` B) -> `page.min.html` (`36` B, `<!doctype html><h1>AnotherLayer</h1>`, SHA-256 `b785433a5b5311bf055ddfda15cfa8b1d8198ad99c2e83734acb36625493c95a`, `exit_code=0`).

### 7. `benhoyt/goawk` `v1.34.0` (MIT, Go AWK interpreter)
- `goawk.exe --version`: printed `v1.34.0` (`exit_code=0`, `49/49` imports, `hle_calls=298`, `wall=93.37ms`).
- **Functional CSV aggregation:** `goawk.exe -i csv "NR>1 {s+=$2} END {print s}" data.csv` printed `42` (`exit_code=0`, `hle_calls=376`, `wall=96.83ms`).

### 8. `editorconfig-checker/editorconfig-checker` `v4.1.0` (MIT, Go linter)
- `editorconfig-checker.exe clean.txt` (in `ec_test/`): validated `.editorconfig` rules cleanly (`exit_code=0`, `50/50` imports, `hle_calls=579`, `wall=121.46ms`).

### 9. `mgechev/revive` `v1.18.0` (MIT, Go linter)
- `revive.exe -version`: printed `v1.18.0` (`exit_code=0`, `48/48` imports, `hle_calls=412`, `wall=175.18ms`).
- **Functional Go linting:** `revive.exe sample.go` emitted `sample.go:1:1: should have a package comment` (`exit_code=0`, `hle_calls=452`, `wall=169.90ms`).

### 10-17. Additional Verified Batch 40 Tools (`exit_code=0`, `unresolved=0`, `hle_errors=0`)
- `vektra/mockery` `v3.10.0` (`BSD-3-Clause`, Go): `version` (`v3.10.0`, `50/50`, `hle_calls=574`, `wall=256.56ms`) and `--help`.
- `filebrowser/filebrowser` `v2.63.23` (`Apache-2.0`, Go): `version` (`File Browser v2.63.23/e8a388f8`, `48/48`, `hle_calls=940`, `wall=439.58ms`) and `--help`.
- `charmbracelet/skate` `v1.1.0` (`MIT`, Go): `--version` (`skate version v1.1.0`, `48/48`, `hle_calls=554`, `wall=219.47ms`) and `--help`.
- `bitnami-labs/sealed-secrets` `v0.41.2` (`Apache-2.0`, Go): `--version` (`kubeseal version: 0.41.2`, `48/48`, `hle_calls=1,197`, `wall=595.14ms`) and `--help`.
- `enter-tainer/typstyle` `v0.15.4` (`Apache-2.0`, Rust): `--version` (`0.15.4`, `108/108`, `hle_calls=790`, `wall=82.53ms`) and in-place formatting `typstyle -i doc.typ` (`63` B, SHA-256 `89cbb0685ff46642455294fdb975a00c85497936da9857fbba4b2d7e9df96ee2`, `exit_code=0`).
- `myriad-dreamin/tinymist` `v0.15.14` (`Apache-2.0`, Rust `typlite.exe`): converted `doc.typ` -> `doc.md` (`49` B, `## Hello AnotherLayer\n\nThis is a **Typst** test.`, SHA-256 `23f1a348844c7d1eae26a91fc7242e6f2e61a2c5ea0646c0f0cc9186664ff40b`, `162/162`, `hle_calls=18,087`, `wall=696.14ms`).
- `Byron/dua-cli` `v3.2.0` (`MIT`, Rust): scanned `dua_sample/` reporting `4.00 KiB a.bin / 4.00 KiB b.bin / 8.00 KiB total` (`183/183`, `hle_calls=2,757`, `wall=149.32ms`).
- `sigoden/aichat` `v0.30.0` (`Apache-2.0`, Rust): `--version` (`aichat 0.30.0`, `231/231`, `hle_calls=1,759`, `wall=250.15ms`) and `--help`.

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`f3d-app/f3d` `v4.0.1` executable startup:** `f3d.dll`, `hdf5.dll`, `netcdf.dll`, and `usd_ms.dll` all load with `exit_code=0` (`EntryReturn`, `hle_errors=0`). Both `f3d-console.exe` and `f3d.exe` execute `20,366` HLE calls (loading all 29 side-by-side DLLs) before exiting via `CxxThrowException(.?AVbad_optional_access@std@@)`. Needs focused debugging of which `std::optional` lookup fails inside F3D CLI initialization.
2. **`trealla-prolog/trealla` `v4.2.21` file consulting:** Direct queries and list comprehensions exit `0` (`crt_exit`), while loading `fact.pl` via `-f fact.pl` returned `existence_error(procedure,grandparent/2)` because `_filbuf` returns `EOF` for CRT `FILE*` streams managed inside `al-runtime`. Bridging `_filbuf`/`_fgetc_nolock` to `al-runtime`'s `FILE*` table would enable full file consulting.
3. **`erlang/otp` `OTP-28.5.0.11` launcher path:** `beam.smp.dll` (`318/318`) and `erlexec.dll` (`87/87`) both load with `exit_code=0` (`EntryReturn`), while `erl.exe` looks for `erlexec.dll` under the `erts-16.4.0.10\bin` path relative to `bin\erl.exe` and exited `1` (`Cannot find erlexec.dll`).
4. **`git-lfs/git-lfs` `v3.8.1` (`MIT`, Go):** Resolves `48/48` imports (`unresolved=0`, `hle_calls=261`), then panics in `sspi/negotiate.init.0()` because `secur32.dll!QuerySecurityPackageInfoW` returns `SEC_E_SECPKG_NOT_FOUND` (`0x80090305`, intentionally asserted by an existing `secur32_ext.rs` unit test).
5. **`multiprocessio/dsq` `v0.23.0` (`Apache-2.0`, Go):** Resolves `151/151` imports (`hle_calls=1,832`), then panics in `alexbrainman/odbc.initDriver()` attempting to dynamically load `odbc32.dll` (`SQLAllocHandle`).
6. **`moonrepo/moon` `v2.6.10` (`MIT`, Rust):** Printed `moon 2.6.10` before exiting with signal `-11` (similar to `zizmor.exe --version` in Entry #879).
7. **`postgrest/postgrest` `v18.0` (`MIT`, Haskell/GHC):** Official zip omits the required side-by-side `libbotan-3.dll` (`174` unresolved imports).
8. **`bytecodealliance/javy` `v9.1.0` `build`:** `--version` exits `0` (`3,815` HLE calls), while `javy.exe build hello.js -o hello.wasm` timed out at `30s`.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/m12_batch40/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `F3D-4.0.1-Windows-x86_64.zip` | 68,680,277 | `7c36b7abc2929dafb7d93fc132354d69dbc1ea05c6bf858e7c70d75676ca56f8` | BSD-3-Clause |
| `tpl-windows-x64.zip` | 4,538,146 | `b27555d880d914664e865cf1168570fa5c5aea4643927f0936cf307b64f7e837` | MIT |
| `otp_win64_28.5.0.11.zip` | 185,512,434 | `ec976eb29b8a711d3a385cafd1f210a4678bb81beaba656e8e6b5ec3ae33e91c` | Apache-2.0 |
| `stack-3.11.1-windows-x86_64.zip` | 23,027,450 | `741acd147cfba542980f5f5377eab9ad31eb446c5bda195608dd276ad242be51` | BSD-3-Clause |
| `postgrest-v18.0-windows-x86-64.zip` | 11,534,514 | `cb4f025d2b4231fd8d039238a1d7a019c534779140bb1b51b1fd5a588b8a24c9` | MIT |
| `javy-x86_64-windows-v9.1.0.gz` | 11,315,643 | `7148baab85d7426e8c18e2cc4deed4e9f03270cf3245dba5617a5be25a1de836` | Apache-2.0 |
| `git-lfs-windows-amd64-v3.8.1.zip` | 5,870,805 | `5bb771c12b3dacc535e912d027f0a010c209d4da2e63819c5918e3547c2defed9` | MIT |
| `minify_windows_amd64.zip` | 2,378,447 | `6a97f8c0bc7dd357bada834b4db16b8fd3e5cb98b9620470289ad7bb2a3a4cce` | MIT |
| `goawk_v1.34.0_windows_amd64.zip` | 1,633,461 | `b200c290960d2fb4d06045d1aff87ec80c83e699f4255382b9ba0af31d94bd7d` | MIT |
| `dsq-win32-x64-v0.23.0.zip` | 16,048,648 | `3afb48c1af896e116f87619bdf9d2fb108a2e2d8644725b555aa550fb3862eeb` | Apache-2.0 |
| `editorconfig-checker-windows-amd64.zip` | 2,407,969 | `cbc1a782f7061f06cf58e8667c0b8e6c3e8f502760567e5b4d4198398478f5a3` | MIT |
| `revive_windows_amd64.tar.gz` | 4,072,305 | `4aea2ec59b9997ce69425a89eab2512c835ec55d6c9a2e2105b694aa78a38980` | MIT |
| `mockery_3.10.0_Windows_x86_64.tar.gz` | 6,536,192 | `2a78e9358e4cc0c06f98f694dc955c0aaf09d073d6db020e4c3eb3a54f4c9e81` | BSD-3-Clause |
| `windows-amd64-filebrowser.zip` | 16,005,055 | `fdb1d86dfafff8b3861867c7797ce786570013088678e03de17cfd9476c72384` | Apache-2.0 |
| `skate_1.1.0_Windows_x86_64.zip` | 5,584,411 | `c7378f0192c0cb0aaa07cd1057453e644d0be2101139d66ae20d28b48b6b8b52` | MIT |
| `kubeseal-0.41.2-windows-amd64.tar.gz` | 24,992,190 | `024375f645364b45fd543468885ed2b589fd3d04c721026e136605cebce58a3c` | Apache-2.0 |
| `typstyle-x86_64-pc-windows-msvc.exe` | 1,935,360 | `e88855a78f2fc4582f0fa23a186c022d585657a718179024860e15f25586da3b` | Apache-2.0 |
| `typlite-x86_64-pc-windows-msvc.zip` | 20,770,441 | `5543c841219377ef79d4b02c48ca9282b5d9e9e7ffece818e143fa2b443d4661` | Apache-2.0 |
| `moon_cli-x86_64-pc-windows-msvc.zip` | 16,998,534 | `98553303548b12c504d6beeb8d215f8301049f14d6b1af8c81707b327d56aceb` | MIT |
| `dua-v3.2.0-x86_64-pc-windows-msvc.zip` | 2,177,605 | `08db5438aafa1fff8cf73eaf67cfb89ce4a164d3b7d0e8357dccd57489bf65db` | MIT |
| `aichat-v0.30.0-x86_64-pc-windows-msvc.zip` | 5,252,563 | `89df8c4ccd6dad310ac713eb5d550494ae7fa14722cde346588fab38ff4afd8f` | Apache-2.0 |

### Key Extracted Binaries and Verified Functional Outputs

- `bin/stack/stack.exe` (`95,363,072` B): `8745161c7aa0a11f2c91ad78a0b1fcd89927ed884f97d9644612ff43e92ade39`
- `bin/trealla/tpl-windows-x64/tpl.exe` (`5,165,825` B): `89ead6ff9c8161700648860fe38a0875dd31cde01538da188ea0c76d657022c3`
- `bin/trealla/tpl-windows-x64/edit.dll` (`86,331` B): `f008f32074e52290ade0134a48928192afcf0adf91e4af6d9d9942555b66f7d0`
- `bin/erlang/erts-16.4.0.10/bin/beam.smp.dll` (`5,569,024` B): `58ec5950f079194ce4c5fe9b3b3c57877ae80b2c1f1c715e8bd9aa953cf76a3a`
- `bin/erlang/erts-16.4.0.10/bin/erlexec.dll` (`185,856` B): `5cbe8b83a991c45fc8920a3e8cd64bc545506c109462cbce8936df63460d60b5`
- `bin/f3d/F3D-4.0.1-Windows-x86_64/bin/f3d-console.exe` (`1,058,304` B): `3e4cb133a232a24a9a70c5c77b5ed5727edc04e57a63185023ac40b869858c10`
- `bin/f3d/F3D-4.0.1-Windows-x86_64/bin/f3d.exe` (`1,058,304` B): `70646acfa4fb8759326508bb94d1d59188e63adbf60c61e91da19be1e9026b5c`
- `bin/f3d/F3D-4.0.1-Windows-x86_64/bin/f3d.dll` (`88,704,512` B): `20ce92cbfead6dbcb43cd3e0cea78c924f790c5312fbb59e94fec6f7d1260085`
- `bin/f3d/F3D-4.0.1-Windows-x86_64/bin/hdf5.dll` (`3,526,144` B): `1360f8b285f04526658bf4df8bc77ae0f1b247d0e9481967d87fc57adf2a9447`
- `bin/f3d/F3D-4.0.1-Windows-x86_64/bin/netcdf.dll` (`940,032` B): `f3b375156dc1a6896a9d6d8bd712db2a7447476dab1474287dc5b8c5cd9c9de6`
- `bin/f3d/F3D-4.0.1-Windows-x86_64/bin/usd_ms.dll` (`23,384,064` B): `c4fd7da488b4579da0ef564ce725870a5c7ddb5bcde676b0ac11e8a49ffaec18`
- `bin/javy/javy.exe` (`31,669,760` B): `4b298b147ba2d8656af174e266ca8f9de1a4d963795a95f4ce82f685b34d3c73`
- `bin/minify/minify.exe` (`5,548,544` B): `3d3e45374aeee11ab8d7794a09f808f47cd20d6bd694a970e36abe4dbf47137a`
- `bin/goawk/goawk.exe` (`3,806,720` B): `783b2796c91a451e546bfc9a9ad4432ce5df042d832c3a9c748934355390db90`
- `bin/ec/editorconfig-checker.exe` (`5,768,704` B): `5ac8bda96cab96afaccea79a69148c6652861ab5ac6348a1b349557893da62c0`
- `bin/revive/revive.exe` (`9,734,656` B): `0482c943d5b7be8675c17e2f6971bc15525462054b070c8a2c2d3cdc4b6ad2f4`
- `bin/mockery/mockery.exe` (`16,577,536` B): `a3506901cf0d57f41787f8aa3f4756ccbb7289ab5afb15c63f32af0a05e29f14`
- `bin/filebrowser/filebrowser.exe` (`37,308,928` B): `1104fe179fdd6be245473fe212f93ff1169230830ff7664f25e01f034082fe05`
- `bin/skate/skate_1.1.0_Windows_x86_64/skate.exe` (`14,426,112` B): `cfd214e303a1eb219b08344ef4e1fdcbb46c77e4cf82c6bbc8d5e8a33728aa6c`
- `bin/kubeseal/kubeseal.exe` (`55,393,280` B): `c4b33cb90784188385a5c0a85b7ecc9e5c0005de7fbbbc1897addbb29488cb22`
- `bin/typstyle/typstyle-x86_64-pc-windows-msvc.exe` (`1,935,360` B): `e88855a78f2fc4582f0fa23a186c022d585657a718179024860e15f25586da3b`
- `bin/typlite/typlite.exe` (`43,030,528` B): `649738949174526101a6d079ecfd7971762081f8c806e5c150b7578130bf55d7`
- `bin/dua/dua-v3.2.0-x86_64-pc-windows-msvc/dua.exe` (`4,868,608` B): `c036636b1da568b5344e59efcd966ec28ebf1faed0c91476544f79cd7b5c6003`
- `bin/aichat/aichat.exe` (`12,793,856` B): `db321777f6fe19462a72bd5476cc1b101ca6f10bd3373d4b784d98ae6a9a6478`
- `bin/moon/moon.exe` (`38,577,664` B): `e02561f473a29739295f8d24d0384acea4894b36561e75f7e4eb4adec028d1f9`
- `bin/git_lfs/git-lfs-3.8.1/git-lfs.exe` (`13,727,008` B): `7b38b496056a452ef1ce7df3e3b5f18ef5e252c943f754cf22bfddb59ca4db1c`
- `bin/dsq/dsq.exe` (`50,516,480` B): `40786968320ac2ceebfba0f9a2df7031ada8f2b797ef42c3bd6a059c931642a1`
- `bin/postgrest/postgrest.exe` (`48,713,216` B): `739a60d0dd2e77d7a7e191497f22ff491bd9105592e108c9ebcd027b2d3b7d04`
- `work/style.min.css` (`41` B): `e249a6cfd9943c7146c8cb962ae2b4fc11ad2a525d46401a19e5111aeca01439`
- `work/page.min.html` (`36` B): `b785433a5b5311bf055ddfda15cfa8b1d8198ad99c2e83734acb36625493c95a`
- `work/doc.typ` (`63` B): `89cbb0685ff46642455294fdb975a00c85497936da9857fbba4b2d7e9df96ee2`
- `work/doc.md` (`49` B): `23f1a348844c7d1eae26a91fc7242e6f2e61a2c5ea0646c0f0cc9186664ff40b`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `58.48s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch40`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 27s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch40`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-891`: `PASS` (`2089` files scanned).
  - `xtask devlog-check --root C:\AnotherLayer-wt-891`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/m12_batch40` removed inside WSL and verified absent (`CLEANUP_OK`).
