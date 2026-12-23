# Entry #701: M12 Prebuilt `SPIRV-Tools`, `flatc`, and `nushell` on Linux plus 11 `MSVCP140` Exports and Stream I/O Fixes

**Date:** 2026-12-23
**Branch:** `entry701-m12-prebuilt-spirvtools-flatc-nushell-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-tested three diverse unmodified official prebuilt Windows x64 open-source toolchains (zero recompilation, zero new external crates, permissive licenses) under `al-run --exec <exe> --no-gpu` on Linux WSL: `KhronosGroup/SPIRV-Tools` (`Apache-2.0`, C++ MSVC VS2022 release build 452), `google/flatbuffers` `v26.12.11` (`Apache-2.0`, C++ MSVC), and `nushell/nushell` `0.118.0` (`MIT`, Rust MSVC).

All three toolchains passed every end-to-end workload with `hle_errors=0`, `wx_violations=0`, and `rows_lost=0`, and every generated output passed independent verification:

- **`KhronosGroup/SPIRV-Tools` (`Apache-2.0`, C++ MSVC VS2022):** Initially missed `7` `MSVCP140.dll` exports across `spirv-as.exe`/`spirv-val.exe`/`spirv-dis.exe` and `11` across `spirv-opt.exe`. After adding those 11 exports in `crates/al-hle/src/win64_os_ext/msvcp140_ext.rs` and replacing EOF/no-op stream stubs (`operator>>`, `operator<<`, `get`, `peek`) across `msvcp140_ext.rs` and `human_cpp_batch2.rs` with real MSVC x64 `basic_streambuf` / `basic_ios` implementations, all four binaries reached 100% resolved Linux HLE imports (`unresolved=0`). `spirv-as.exe` assembled `valid_scale.spv` (`852` B, `213` words, magic `0x07230203`, ver `1.3`), `spirv-val.exe` accepted it (`exit_code=0`), `spirv-opt.exe -O --target-env=vulkan1.1` shrank it to `valid_scale.opt.spv` (`672` B, `168` words, `21.1%` smaller, folding `3.0 - 1.0 -> 2.0` and removing dead locals/copies), `spirv-dis.exe --no-color` disassembled `valid_scale.opt.spvasm` (`1,930` B), `spirv-val.exe` re-validated the optimized module (`exit_code=0`), and `spirv-val.exe` cleanly rejected intentionally invalid `invalid_type.spv` (`228` B, `exit_code=1`) with exact line and ID diagnostics (`line 14: OpStore Pointer <id> '9[%9]'s type does not match Object <id> '6[%uint_7]'s type.`).
- **`google/flatbuffers` `v26.12.11` (`Apache-2.0`, C++ MSVC, `3,625,984` B):** Resolved `100/100` Linux HLE imports (`unresolved=0`) out of the box. `--version` printed `flatc version 26.12.11`, `--cpp` generated `report_generated.h` (`11,753` B), `--rust` generated `report_generated.rs` (`31,256` B), `--binary` encoded `report.json` to `report.bin` (`392` B), and `--json --strict-json --raw-binary` decoded it back to `report.json` (`714` B) with exact normalized Python round-trip parity.
- **`nushell/nushell` `0.118.0` (`MIT`, Rust MSVC, `88,799,232` B):** Resolved `391/391` Linux HLE imports across `21` DLLs (`unresolved=0`, `222,403` SEH entries, `16,119,224` decoded instructions) out of the box. `--version` printed `0.118.0`, and all three `-c` structured-data pipelines (JSON parse/filter/sort/select, aggregation/closure/math, and CSV export) exited `0` with exact Python stdout parity.

## Official Binaries

All downloads, fixtures, inspection logs, trace JSONs, scripts, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w110_701/`.

Note: `KhronosGroup/SPIRV-Tools` GitHub release tags no longer attach standalone Windows `.zip` assets and point official releases to the LunarG Vulkan SDK; Khronos also publishes official Kokoro VS2022 x64 release `install.zip` archives in `https://storage.googleapis.com/spirv-tools/`.

- `spirv-tools-windows-vs2022-amd64-release-452.zip` (`139,194,973` B): `46b15ee4cec5b4dd5c671cbaaa416695ec2951294b51927ef1d3f224e25dd2b8`
  - `https://storage.googleapis.com/spirv-tools/artifacts/prod/graphics_shader_compiler/spirv-tools/windows-vs2022-amd64-release/continuous/452/20260306-082513/install.zip`
- `Windows.flatc.binary.zip` (`v26.12.11`, `1,461,594` B): `941472ec6cddf8c08ffca6ad93d7b2894bfa58c57bac658ac3f059ecd148bb2f`
  - `https://github.com/google/flatbuffers/releases/download/v26.12.11/Windows.flatc.binary.zip`
- `nu-0.118.0-x86_64-pc-windows-msvc.zip` (`0.118.0`, `89,934,703` B): `6ba22579b3c2c9a4a7754b195f83469b2dc2106642f5cc9d880d26300a8978b0`
  - `https://github.com/nushell/nushell/releases/download/0.118.0/nu-0.118.0-x86_64-pc-windows-msvc.zip`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `spirv-as.exe` | build 452 (2026-03-06) | Apache-2.0 | `989,696` B | `e16346c918b43293558ba0a80b3180007a8a7e40d31776043927a5caacbc14b7` | 9 sections, 12 reloc blocks / 624 entries, 520 B TLS (0 callbacks), 1,894 SEH, 75,104 insns, 188 imports (Linux `188/188`) |
| `spirv-val.exe` | build 452 (2026-03-06) | Apache-2.0 | `3,549,696` B | `56df1d0a1d7c227ad367b98856d2e57257fb82d250edbdab73ba966bff8d4f9a` | 9 sections, 50 reloc blocks / 2,340 entries, 520 B TLS (0 callbacks), 7,796 SEH, 383,218 insns, 242 imports (Linux `242/242`) |
| `spirv-opt.exe` | build 452 (2026-03-06) | Apache-2.0 | `8,185,344` B | `b1d8a46f449f1a1a7287979383d8b768e870577b7a1a2b83d8bb459dbe5d0f3a` | 9 sections, 108 reloc blocks / 10,908 entries, 520 B TLS (0 callbacks), 21,638 SEH, 972,091 insns, 255 imports (Linux `255/255`) |
| `spirv-dis.exe` | build 452 (2026-03-06) | Apache-2.0 | `1,122,304` B | `7cd168f23c3a1d6713ace42b4d097c16ff9e371201cf16bccf57f7c7d8ac99e9` | 9 sections, 14 reloc blocks / 656 entries, 520 B TLS (0 callbacks), 2,334 SEH, 92,103 insns, 202 imports (Linux `202/202`) |
| `flatc.exe` | `v26.12.11` | Apache-2.0 | `3,625,984` B | `0aede4ad97bcb021ac4fca855e0c9dfb171e4fadfe12552b294947494a0d5e5d` | 7 sections, 50 reloc blocks / 4,046 entries, 8 B TLS (0 callbacks), 4,225 SEH, 704,202 insns, 100 imports (Linux `100/100`) |
| `nu.exe` | `0.118.0` | MIT | `88,799,232` B | `b3f1ce80175d4e15523c4ee90ba0e6e677604b71c070de2d213d061da7c63bed` | 7 sections, 1,379 reloc blocks / 137,414 entries, 2,288 B TLS (1 callback), 222,403 SEH, 16,119,224 insns, 391 imports (Linux `391/391`) |

(`SPIRV-Tools-shared.dll` from the same archive is `3,355,136` B, SHA-256 `f0c11724b5f637166294309c39ed3ac39c581580af26b858ac9d9b16194ebe06`.)

## HLE Changes (`crates/al-hle/src/win64_os_ext/`)

Strictly scoped edits inside `crates/al-hle/src/win64_os_ext/` (zero external crates, zero changes to `Cargo.toml`/`Cargo.lock`):

1. `crates/al-hle/src/win64_os_ext/msvcp140_ext.rs`
   - Added 11 missing `msvcp140.dll` exports discovered by `SPIRV-Tools`:
     - `??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEA_J@Z` (`operator>>(int64_t&)`)
     - `??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEA_K@Z` (`operator>>(uint64_t&)`)
     - `??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAG@Z` (`operator>>(uint16_t&)`)
     - `?_Gnavail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBA_JXZ`
     - `?_Gndec@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ`
     - `?_Pnavail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBA_JXZ`
     - `?_W_Getdays@_Locinfo@std@@QEBAPEBGXZ` (returns static C-locale UTF-16LE day names via `OnceLock<Vec<u16>>`)
     - `?_W_Getmonths@_Locinfo@std@@QEBAPEBGXZ` (returns static C-locale UTF-16LE month names via `OnceLock<Vec<u16>>`)
     - `?pbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z`
     - `?setf@ios_base@std@@QEAAHH@Z`
     - `?unget@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@XZ`
   - Added shared MSVC x64 stream helpers (`resolve_ios_from_stream`, `streambuf_sgetc`, `streambuf_sbumpc`, `streambuf_sungetc`, `streambuf_call_vfn_i32` for vtable slots 4 `pbackfail` / 6 `underflow` / 7 `uflow`, `istream_extract_uint_state`, `istream_extract_f64`, `ostream_insert_bytes`, `ostream_insert_uint`, `ostream_insert_i64`, `ostream_insert_f64`).
   - Upgraded `hle_istream_ext_f64` and `hle_ostream_ins_u32` from no-ops to real extraction/insertion using those helpers.
   - Note: kept MSRV `1.80.0` compatibility by using `Vec::resize` rather than `std::iter::repeat_n` for `ios_base::width` padding.
   - Added `entry701_msvcp140_spirv_tools_exports_behave_correctly` unit test covering export lookup, `_W_Getdays`/`_W_Getmonths`, `_Gnavail`/`_Gndec`/`_Pnavail`/`pbump`, 1-arg `setf`, signed/unsigned/hex/float `operator>>`, `unget`, and formatted `operator<<` output.
2. `crates/al-hle/src/win64_os_ext/human_cpp_batch2.rs`
   - Wired `hle_istream_ext_i32`, `hle_istream_ext_u32`, `hle_istream_ext_f32`, `hle_istream_get`, and `hle_istream_peek` to the shared `msvcp140_ext` streambuf/extraction helpers (fixing `spirv-as.exe` failing to parse float literals with `Invalid 32-bit float literal: 2`).
   - Wired `hle_ostream_ins_i16`, `hle_ostream_ins_u16`, `hle_ostream_ins_i32`, `hle_ostream_ins_i64`, `hle_ostream_ins_u64`, `hle_ostream_ins_bool`, `hle_ostream_ins_f32`, `hle_ostream_ins_f64`, and `hle_ostream_ins_ptr` to the shared `msvcp140_ext` insertion helpers (restoring exact line numbers and IDs in `spirv-as`/`spirv-val` diagnostics).

## Live Run Results (`al-run --exec <exe> --no-gpu`)

Executed with rebuilt `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on branch `entry701-m12-prebuilt-spirvtools-flatc-nushell-and-hle-exports` (branched from `4c0679f`).

### `KhronosGroup/SPIRV-Tools` (C++ MSVC VS2022, Apache-2.0)

Note: `spirv-opt.exe` expects `--target-env=vulkan1.1` (with `=`) rather than space-separated `--target-env vulkan1.1`.

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `spirv-as.exe --target-env spv1.3 -o valid_scale.spv valid_scale.spvasm` | `0` (`crt_exit`) | `1,033` / `0` | `0` | `151.02ms` | `852` B (`213` words), magic `0x07230203`, ver `1.3`, bound `33` |
| `spirv-val.exe --target-env vulkan1.1 valid_scale.spv` | `0` (`crt_exit`) | `2,525` / `0` | `0` | `185.27ms` | Validated cleanly |
| `spirv-opt.exe -O --target-env=vulkan1.1 -o valid_scale.opt.spv valid_scale.spv` | `0` (`crt_exit`) | `18,171` / `0` | `0` | `263.99ms` | `672` B (`168` words, `21.1%` smaller), magic `0x07230203`, ver `1.3`, bound `34` |
| `spirv-dis.exe --no-color -o valid_scale.opt.spvasm valid_scale.opt.spv` | `0` (`crt_exit`) | `5,182` / `0` | `0` | `179.34ms` | `1,930` B; constant-folded `%float_2`, removed dead locals and redundant copy |
| `spirv-val.exe --target-env vulkan1.1 valid_scale.opt.spv` | `0` (`crt_exit`) | `2,165` / `0` | `0` | `219.63ms` | Re-validated optimized module cleanly |
| `spirv-as.exe --target-env spv1.3 -o invalid_type.spv invalid_type.spvasm` | `0` (`crt_exit`) | `319` / `0` | `0` | `223.69ms` | `228` B (`57` words), magic `0x07230203`, ver `1.3`, bound `10` |
| `spirv-val.exe --target-env vulkan1.1 invalid_type.spv` | `1` (`crt_exit`) | `1,363` / `0` | `0` | `166.52ms` | Rejected with `error: line 14: OpStore Pointer <id> '9[%9]'s type does not match Object <id> '6[%uint_7]'s type.  OpStore %9 %uint_7` |

### `google/flatbuffers` `v26.12.11` (C++ MSVC, Apache-2.0)

Note: the schema omits `file_identifier`, so decoding uses `--raw-binary` as instructed by `flatc.exe`'s own diagnostic.

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `flatc.exe --version` | `0` (`ExitProcess`) | `1,086` / `0` | `0` | `264.95ms` | Printed `flatc version 26.12.11` |
| `flatc.exe --cpp -o out/flatc report.fbs` | `0` (`ExitProcess`) | `6,140` / `0` | `0` | `731.87ms` | Generated `report_generated.h` (`11,753` B) |
| `flatc.exe --rust -o out/flatc report.fbs` | `0` (`ExitProcess`) | `10,166` / `0` | `0` | `512.47ms` | Generated `report_generated.rs` (`31,256` B) |
| `flatc.exe --binary -o out/flatc report.fbs report.json` | `0` (`ExitProcess`) | `2,590` / `0` | `0` | `439.94ms` | Encoded `report.bin` (`392` B) |
| `flatc.exe --json --strict-json --raw-binary -o out/flatc report.fbs -- report.bin` | `0` (`ExitProcess`) | `2,524` / `0` | `0` | `456.31ms` | Decoded `report.json` (`714` B); exact Python round-trip parity (with default fields normalized) |

### `nushell/nushell` `0.118.0` (Rust MSVC, MIT)

Note: `nu.exe` maps the working directory to `D:\` inside the Win32 environment, so pipelines run with `cwd` set to `/mnt/d/AnotherLayer-cache/wsl-test-apps/w110_701` and relative path `fixtures/nu/tools.json`. Passing `/mnt/d/...` or `D:/...` directly returned `nu::shell::io::file_not_found` (`D:\mnt\d\...` / `D:\AnotherLayer-cache\...` outside the mapped root).

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `nu.exe --version` | `0` (`ExitProcess`) | `1,606` / `0` | `0` | `5,982.39ms` | Printed `0.118.0` |
| `nu.exe -c 'open fixtures/nu/tools.json \| where ok == true \| sort-by ms \| select tool lang ms \| to json -r'` | `0` (`ExitProcess`) | `83,309` / `0` | `0` | `3,175.80ms` | Exact Python JSON parity (6 sorted rows) |
| `nu.exe -c 'let rows = (open fixtures/nu/tools.json \| where ok == true); ... \| to json -r'` | `0` (`ExitProcess`) | `84,067` / `0` | `0` | `2,321.96ms` | Exact Python parity: `{"count":6,"total_ms":900,"avg_ms":150.0,"doubled":[2,5,10,17]}` |
| `nu.exe -c 'open fixtures/nu/tools.json \| where lang == "cpp" and ok == true \| sort-by id \| select id tool ms \| to csv'` | `0` (`ExitProcess`) | `83,323` / `0` | `0` | `3,938.83ms` | Exact Python CSV parity (`id,tool,ms` + 3 rows) |

## Fixture & Output SHA-256 Hashes

- `fixtures/spirv/valid_scale.spvasm` (`2,485` B): `bc3f971870c87da335fc93344c54fd34512f9087f5da7ef5b658a22914430d55`
- `fixtures/spirv/invalid_type.spvasm` (`653` B): `728e906b7bc7b84d72b0d999c4d30f783b0a093e565e2810c7ce5dc15577fee7`
- `out/spirv/valid_scale.spv` (`852` B): `944beef5e653c73149b35c0cbffce0b8a1d9515564ebb497f9297641c8de458b`
- `out/spirv/valid_scale.opt.spv` (`672` B): `431eed52a80be483a5ce12e2233bfac5e5bf12289aefd3a477a5431d96d32916`
- `out/spirv/valid_scale.opt.spvasm` (`1,930` B): `387c44ea87956bce7edf60bed97bbea4d8ce46e79d45b31fd83dc52888551f6b`
- `out/spirv/invalid_type.spv` (`228` B): `403b7c68b8d6046010f78ef90ce6de7b66f997c40396585b320f1d1688801441`
- `fixtures/flatc/report.fbs` (`476` B): `8cf537f18a20085ec6d753461a4fd974de933b45c22d7cfbbb62c777e025cd85`
- `fixtures/flatc/report.json` (`738` B): `3642919b78638fc9ab75c49070b12af9b0a098efca13e3441673fda7d8018b0f`
- `out/flatc/report_generated.h` (`11,753` B): `0ef9693f287be0e573f6e36079a86431fe9cdcef32271d28f34d6e1b32a37168`
- `out/flatc/report_generated.rs` (`31,256` B): `db8a946ed8914af6b36e8f4bd571d906ff78ac8ac712309ba13c4fa5ac8d04e4`
- `out/flatc/report.bin` (`392` B): `5ca298ce2754493518bcb9fdf4e44e68511f45643a5e1533baba7b2a04f4c364`
- `out/flatc/report.json` (`714` B): `fb97720eb23c69e4f4898b27aa91cd15444424f9f3f32f4098c210602b79bb62`
- `fixtures/nu/tools.json` (`658` B): `71670202fe4e26f7e2cef853fabd4bb5802c94d0697bb2e26cdd4fcee4c694d3`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only; `1m 06s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `46.39s`).
  - `cargo test -p al-hle --lib -j 2 -q`: passed (`1150 passed; 0 failed; 1 ignored; 12.27s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`2m 32s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -- --nocapture`: passed (`1 passed; 0 failed; 0 ignored; 0.08s`).
  - `cargo run -p xtask -- policy`: `PASS (1326 files scanned under /mnt/d/AnotherLayer-wt-701)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-701)`.
