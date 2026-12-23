# Entry #698: M12 `MSVCP140` `vbtable`/`locale::id` Data Exports, MSVC x64 RTTI/`fstream` Fixes, and `KTX-Software` End-to-End Verification

**Date:** 2026-12-23
**Branch:** `entry698-m12-msvcp-vbtable-data-exports-and-ktx-e2e`
**Milestone:** M12 (App Compatibility)

## Summary

Fixed the `MSVCP140.dll` data-export thunking bug identified in Entry #692 alongside three additional runtime blockers uncovered while verifying unmodified official `KhronosGroup/KTX-Software` `v4.4.2` (`Apache-2.0`, C++ MSVC) binaries under `al-run --exec <exe> --no-gpu` on Linux WSL (zero recompilation, zero new external crates, strict `al-runtime` scope):

1. **`is_msvcp_data_export` audit and fix (`crates/al-runtime/src/linux64_exec.rs` + `crates/al-runtime/src/linux64_exec/symbol_table.rs`):**
   - Expanded `is_msvcp_data_export` to classify all `msvcp140.dll` `??_8*` vbtables, `??_7*` vftables, `?id@*@@2V0locale@2@A` `std::locale::id` facets (covering `ctype`, `collate`, `codecvt`, `numpunct<char>`, `numpunct<wchar_t>`, and future standard facets), and `?_Id_cnt@id@locale@std@@0HA` in addition to `cout`/`cerr`/`clog`/`cin` and `?_BADOFF@std@@3_JB`.
   - Added `??_8?$basic_ostream@DU?$char_traits@D@std@@@std@@7B@`, `?id@?$numpunct@D@std@@2V0locale@2@A`, and `?id@?$numpunct@_W@std@@2V0locale@2@A` to `PRE_EMIT_HLE_CATALOG` so pre-emitted lookup entries also store raw data pointers without allocating counter tail-jump thunks.
   - Audited `external_exec::is_known_crt_data_export` against `linux64_exec::symbol_table::hle_crt_data_addr_for`: all 19 CRT data exports (`__initenv`, `__winitenv`, `_commode`, `_fmode`, `_acmdln`, `_wcmdln`, `_environ`, `_wenviron`, `__argc`, `__argv`, `__wargv`, `_pgmptr`, `_wpgmptr`, `_iob`, `_daylight`, `_dstbias`, `_timezone`, `_tzname`, `__mb_cur_max`) remain 100% synced.
2. **Real MSVC x64 RTTI `__RTDynamicCast` (`crates/al-runtime/src/linux64_exec.rs` + `symbol_table.rs`):**
   - Fixing `??_8` unblocked `ktx2check.exe --help` (`exit_code=0`) and moved `ktx.exe` past `ktx.exe+0x1a988`, exposing a null-pointer read at `ktx.exe+0x4e8f7` because `gui_apps_batch7.rs` stubbed `__RTDynamicCast` to return `NULL` (needed by `cxxopts` casting `Value` to `standard_value<bool>`).
   - Added `msvc_rtti_dynamic_cast_addr` / `hle_rt_dynamic_cast` implementing rev-1 RVA-based MSVC x64 `CompleteObjectLocator` -> `ClassHierarchyDescriptor` -> `BaseClassArray` -> `BaseClassDescriptor` resolution (with `image_ranges` bounds checks on every metadata dereference, cross-module `TypeDescriptor` name matching, visibility flag filtering, `cdOffset` adjustment, and virtual-base `vbtable` adjustment).
3. **Live `std::_Fiopen` and `basic_istream` file I/O overrides (`crates/al-runtime/src/linux64_exec.rs` + `symbol_table.rs`):**
   - Diagnosed `toktx.exe` throwing `Open of "tex_128.png" failed. No error` via gdb: `msvcp140_ext.rs` and `human_cpp_batch2.rs` stubbed narrow/wide `std::_Fiopen` to return `NULL`. Added `msvc_openmode_to_fopen_mode`, `hle_std_fiopen_a`, and `hle_std_fiopen_w` delegating to the existing `open_crt_fd_by_path` / `alloc_crt_stream_for_fd` / `set_crt_errno` pipeline.
   - Added `hle_msvcp_istream_read`, `hle_msvcp_streambuf_xsgetn`, `hle_msvcp_istream_tellg`, `hle_msvcp_istream_seekg_off`, and `hle_msvcp_istream_seekg_fpos` backed by live `env.crt_streams` (`basic_filebuf::_Myfile` at `+0x80`) and streambuf get-area draining (`_IGnext`/`_IGcount`).
4. **Unit tests (`crates/al-runtime/src/linux64_exec/tests.rs`):**
   - `entry698_msvcp140_vbtable_and_locale_id_data_exports_bypass_thunks`: verifies `is_msvcp_data_export` positive/negative classification, `resolve_import_address_for_linux` returning `is_data=true` with exact raw addresses and zero allocated counter thunks, and dereferencing `OSTREAM_VBTABLE` yielding `[0, 0x10]`.
   - `entry698_msvc_openmode_mapping_and_rtti_dynamic_cast`: verifies `msvc_openmode_to_fopen_mode` flags (`r`, `rb`, `w`, `wb`, `wbx`, `ab`, `r+b`, `w+b`, `a+b`, invalid `0`) and synthetic MSVC x64 rev-1 RTTI downcast, upcast, unrelated cast failure, and null safety.

## Live Verification (`KhronosGroup/KTX-Software` `v4.4.2`, Linux WSL)

All new runs, outputs, and trace JSONs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w109_698/` using the cached `v4.4.2` binaries and `tex_128.png` from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w107_692/`.

### Passing End-to-End Workflows (`al-run --exec <exe> --no-gpu`)

| Workload | Exit | HLE Calls / Errors | W^X | Wall (`wall_time_us`) | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `ktx.exe --version` | `0` (`crt_exit`) | `6,549` / `0` | `0` | `184,184 us` | Printed `ktx version: v4.4.2` |
| `ktx.exe --help` | `0` (`crt_exit`) | `6,579` / `0` | `0` | `180,699 us` | Printed full `ktx` CLI usage |
| `ktx2check.exe --help` | `0` (`crt_exit`) | `251` / `0` | `0` | `145,927 us` | Printed full `ktx2check` usage |
| `ktx.exe create --raw --width 128 --height 128 --format R8G8B8A8_UNORM --encode uastc tex_128.raw raw_uastc.ktx2` | `0` (`crt_exit`) | `19,014` / `0` | `0` | `2,357,570 us` | Wrote `raw_uastc.ktx2` (`16,592` B) |
| `ktx.exe create --raw --width 128 --height 128 --format R8G8B8A8_UNORM --encode basis-lz tex_128.raw raw_etc1s.ktx2` | `0` (`crt_exit`) | `66,721` / `0` | `0` | `2,357,273 us` | Wrote `raw_etc1s.ktx2` (`2,275` B) |
| `ktx.exe create --raw --width 128 --height 128 --format R8G8B8A8_UNORM tex_128.raw raw_uncomp.ktx2` | `0` (`crt_exit`) | `18,670` / `0` | `0` | `246,593 us` | Wrote `raw_uncomp.ktx2` (`65,780` B) |
| `ktx.exe info raw_uastc.ktx2` | `0` (`crt_exit`) | `7,292` / `0` | `0` | `229,378 us` | `Validation successful` + full KTX2 header |
| `ktx.exe info raw_etc1s.ktx2` | `0` (`crt_exit`) | `7,481` / `0` | `0` | `228,540 us` | `Validation successful` + `KTX_SS_BASIS_LZ` |
| `ktx.exe validate raw_uastc.ktx2` | `0` (`crt_exit`) | `7,684` / `0` | `0` | `227,366 us` | Valid UASTC KTX2 |
| `ktx.exe validate raw_etc1s.ktx2` | `0` (`crt_exit`) | `7,848` / `0` | `0` | `251,256 us` | Valid Basis-LZ/ETC1S KTX2 |
| `ktxinfo.exe raw_uastc.ktx2` | `0` (`crt_exit`) | `95` / `0` | `0` | `161,536 us` | Printed full KTX2 header |
| `ktx2check.exe raw_uastc.ktx2` | `0` (`crt_exit`) | `348` / `0` | `0` | `185,300 us` | Valid UASTC KTX2 |
| `ktx2check.exe raw_etc1s.ktx2` | `0` (`crt_exit`) | `504` / `0` | `0` | `191,566 us` | Valid Basis-LZ/ETC1S KTX2 |
| `ktx.exe extract raw_uncomp.ktx2 extracted_raw.png` | `0` (`crt_exit`) | `9,641` / `0` | `0` | `233,949 us` | Wrote valid PNG (`786` B, `128x128`, 8-bit RGB) |
| `ktx.exe extract --raw raw_uncomp.ktx2 extracted_raw.bin` | `0` (`crt_exit`) | `8,480` / `0` | `0` | `263,965 us` | Byte-exact match with `tex_128.raw` (`65,536` B) |

All passing runs recorded `rows_lost=0`, `hle_errors=0`, and `wx_violations=0`.

### Artifact SHA-256 Hashes (`w109_698/out/`)

- `tex_128.raw` (`65,536` B): `e00a1594f09c15932855862300fdfdf3f840a6e5e9198dc6d24a3b0cd8344136`
- `extracted_raw.bin` (`65,536` B): `e00a1594f09c15932855862300fdfdf3f840a6e5e9198dc6d24a3b0cd8344136` (exact byte-for-byte match)
- `extracted_raw.png` (`786` B): `0a4bb85f27ce5ee461e1f479dc432a362a83f890db6a20be0b6bf218ff05462e` (valid PNG signature, IHDR `128x128`, bit depth `8`, color type `2`)
- `raw_uastc.ktx2` (`16,592` B): `7dca70db0ad7974a5cfdee5a1f1a51a8be0f94d08312f41c6c47ccb5625b6099`
- `raw_etc1s.ktx2` (`2,275` B): `0ff5cba0689ae0c23aa6be6391b94c1e4c0ab8ed1a51e99977ac0a6b5a0b7f49`
- `raw_uncomp.ktx2` (`65,780` B): `23fb27181913d6e6501eb4b3a4a226e424e52cd7116acc439e736692fbed1eb3`
- `tex_128.png` (`21,882` B): `2390ed22b31368527ab5d8c26cbefdeab31621411c1e4f9cc2c0c05e4efe23c7`
- `tex_128.ppm` (`49,167` B): `4ee7675bae0307f33e8e7106884345a309e3928d005877bcd6e8392057602547`

### Root-Cause Diagnosis of Remaining `CxxThrowException` / Follow-Up Items

1. **`toktx.exe` and `ktx.exe create` on encoded image formats (`PNG`, `PPM`):** After fixing `_Fiopen` and `basic_istream::read`/`seekg`/`tellg`, both tools successfully opened and read `tex_128.png` and `tex_128.ppm`. Decoding the `ThrowInfo` `CatchableTypeArray` (`0x000ab880`) in `toktx.exe` proved the thrown exception is `.?AVdifferent_format@ImageInput@@` (inheriting `std::runtime_error` and `std::exception`). `KTX-Software`'s `ImageInput` format-probing loop intentionally throws and catches `different_format` via `VCRUNTIME140.dll!__CxxFrameHandler3` to fall through from the first loader to the matching decoder (`PNG` / `Netpbm` / `JPEG`). Because `hle_vcrt_cxx_throw_exception` currently terminates the guest instead of unwinding through `__CxxFrameHandler3`, encoded image probes abort on the first non-matching loader. Full Windows x64 C++ EH unwinding (`_CxxThrowException` + `__CxxFrameHandler3`) is the clean follow-up to unlock `toktx.exe` and `ktx.exe create` on PNG/JPEG/EXR/PPM inputs as well as clean non-zero exits on `ktx.exe` error paths.
2. **`ktxinfo.exe raw_etc1s.ktx2` (`exit_code=2`):** Printed the full header (`KTX_SS_BASIS_LZ`, `supercompressionGlobalData.byteLength: 1131`) and then logged `ktxinfo: Error reading "raw_etc1s.ktx2".No error`, while `ktx.exe info`, `ktx.exe validate`, and `ktx2check.exe` all passed `raw_etc1s.ktx2` with `exit_code=0`.
3. **`ktx2check.exe` on missing file:** Printed `Issues in: does_not_exist.ktx2` and `FATAL: ` before timing out; valid `.ktx2` files (`raw_uastc.ktx2`, `raw_etc1s.ktx2`) and `--help` exited `0` cleanly in under `200 ms`.

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only; `12.88s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (`0` warnings; `2m 28s`).
  - `cargo test -p al-runtime --lib -- --test-threads=1 -q`: passed (`281 passed; 0 failed; 2 ignored; 73.80s`), including `pre_emit_hle_catalog_has_no_duplicates`, `entry698_msvcp140_vbtable_and_locale_id_data_exports_bypass_thunks`, and `entry698_msvc_openmode_mapping_and_rtti_dynamic_cast`.
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: verified clean after writing this entry.
