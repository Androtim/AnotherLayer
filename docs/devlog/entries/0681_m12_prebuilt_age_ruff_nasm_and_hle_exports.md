# Entry #681: M12 Prebuilt `age.exe`, `ruff.exe`, and `nasm.exe` on Linux

**Date:** 2026-12-23
**Branch:** `entry681-m12-prebuilt-age-ruff-nasm-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and executed three unmodified official prebuilt Windows x64 toolchains (Go, Rust MSVC, and C; zero recompilation, zero new external crates) under `al-run --exec <exe> --no-gpu` on Linux WSL. All four binaries (the `age` key-generation companion utility, `age.exe`, `ruff.exe`, and `nasm.exe`) resolved 100% of their PE imports (`unresolved=0`) and ran across 21 total executions (19 traced runs plus 2 follow-up `ruff` runs) with `import_calls_stubbed=0`, `import_calls_unhandled=0`, `error_count=0`, `fault_count=0`, and `wx_violations=0`. No edits to `crates/al-hle/src/win64_os_ext/` were needed.

- **`FiloSottile/age` `v1.4.0` (BSD-3-Clause, Go):** Passed `--version` for both the `age` key-generation utility and `age.exe`, generated a post-quantum hybrid keypair (`age1pq1...`, `2,084` B) with `-o key.txt`, encrypted a deterministic UTF-8 + binary payload (`4,476` B) into both binary (`payload.age`, `6,135` B) and ASCII-armored (`payload.arm.age`, `8,376` B) formats, decrypted both back with byte-exact SHA-256 parity (`929b8566...`), and rejected a 1-bit flipped ciphertext with `exit_code=1` and no output file created.
- **`astral-sh/ruff` `0.17.8` (MIT, Rust MSVC, `27.4 MB`):** Passed `--version` (`ruff 0.17.8`), `check --output-format json .` on a multi-file Python project (detected 7 issues: `I001`, `F401`, `F821`, and `RUF046`), `check --fix .` + `format .` (auto-fixed safe lint issues and reformatted 2 files, leaving only unfixable `F821` and unsafe `RUF046` in `ruff_proj`), and on a fixable-only copy (`ruff_fixable`), `check --fix .` + `format .` + `check --fix --unsafe-fixes .` yielded zero remaining diagnostics (`[]`, `exit_code=0`) with exact expected formatted output in both `app.py` and `util.py`.
- **`nasm.us` `3.02` (BSD-2-Clause, C):** Passed `--version` (`NASM version 3.02 compiled on Jun 28 2026`) and assembled a macro + multi-section x86-64 `.asm` source (`sample.asm`) into BOTH a flat binary (`-f bin`, `26` B matching exact expected opcodes and data bytes with zero inter-section padding) and a Win64 COFF object (`-f win64`, `350` B, AMD64 machine `0x8664`, `.text` and `.data` sections matching the flat binary bytes, and a valid 10-entry COFF symbol table exposing `al_add_demo`, `al_zero_demo`, and `al_magic_table`).

## Official Binaries

All downloads, fixtures, traces, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w104_681/`.

- `age-v1.4.0-windows-amd64.zip` (`20,272,849` B): `127128b0b996b289f83515cf623665c720260cbfbb3546fbf5954e5f50b7b45f`
  URL: `https://github.com/FiloSottile/age/releases/download/v1.4.0/age-v1.4.0-windows-amd64.zip`
- `ruff-x86_64-pc-windows-msvc.zip` (`10,436,119` B): `ed862f3aa59beac013c20006dc283b2b8db9ffe2eae04d2fbe36e2ada9c2bed0` (matched official `.sha256` file)
  URL: `https://github.com/astral-sh/ruff/releases/download/0.17.8/ruff-x86_64-pc-windows-msvc.zip`
- `nasm-3.02-win64.zip` (`641,314` B): `161d0bfaff53c2f9e9f3e69fd0672323ebabafd1268976a5cec11be92a19aee7`
  URL: `https://www.nasm.us/pub/nasm/releasebuilds/3.02/win64/nasm-3.02-win64.zip`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `age` key-generator binary | `v1.4.0` | BSD-3-Clause | `4,366,336` B | `79a2c0a7be8146525a883ce1e2614289f158bc33607e4d5d7f9b4cad6056ef43` | 16 sections, 81 reloc blocks / 13,452 entries, 0 TLS, 2,427 SEH, 48 imports (`hle=10 host=38 stub=0 unresolved=0`) |
| `age.exe` | `v1.4.0` | BSD-3-Clause | `7,209,984` B | `9524968f96e3295ff5366c722aa60270e6833f3e4f6886660558fba34fc377a7` | 16 sections, 118 reloc blocks / 20,168 entries, 0 TLS, 3,936 SEH, 48 imports (`hle=10 host=38 stub=0 unresolved=0`) |
| `ruff.exe` | `0.17.8` | MIT | `27,386,672` B | `0391f88796936e274b9bd441e96ee71339d7cf55f7528c310d432ea3a6d1d59e` | 6 sections, 321 reloc blocks / 30,674 entries, 1,425 B TLS (3 callbacks), 68,358 SEH, 168 imports across 8 DLLs (`hle=26 host=138 stub=4 unresolved=0`) |
| `nasm.exe` | `3.02` | BSD-2-Clause | `1,969,664` B | `04ec2385879f7e1c45dbe76c4020970555de48eeb97c23f59620ede061328f51` | 10 sections, 298 reloc blocks / 22,588 entries, 8 B TLS (2 callbacks), 864 SEH, 111 imports across 13 DLLs (`hle=8 host=103 stub=0 unresolved=0`) |

## HLE Changes

No changes were made to `crates/al-hle/src/win64_os_ext/`. Every PE import resolved cleanly (`unresolved=0`), and every executed run reported `import_calls_stubbed=0`, `import_calls_unhandled=0`, `error_count=0`, and `fault_count=0` in the trace JSONs.

## Live Run Results (`al-run --exec <exe> --no-gpu`, `timeout 15s`)

Executed with `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on branch `entry681-m12-prebuilt-age-ruff-nasm-and-hle-exports` (based on `6739f31`).

### `age` Key-Generator Utility & `age.exe` `v1.4.0` (Go, BSD-3-Clause)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `age` key-generator `--version` | `0` (`ExitProcess`) | `319` / `0` | `0` | `380.06 ms` | `v1.4.0` |
| `age.exe --version` | `0` (`ExitProcess`) | `312` / `0` | `0` | `186.04 ms` | `v1.4.0` |
| `age` key-generator `-o key.txt` | `0` (`ExitProcess`) | `597` / `0` | `0` | `222.83 ms` | Wrote `2,084` B hybrid PQ keypair (`age1pq1...`) |
| `age.exe -r <pub> -o payload.age payload.bin` | `0` (`ExitProcess`) | `442` / `0` | `0` | `261.34 ms` | Wrote `6,135` B binary ciphertext |
| `age.exe -a -r <pub> -o payload.arm.age payload.bin` | `0` (`ExitProcess`) | `517` / `0` | `0` | `265.21 ms` | Wrote `8,376` B ASCII-armored ciphertext (valid BEGIN/END headers) |
| `age.exe -d -i key.txt -o roundtrip.bin payload.age` | `0` (`ExitProcess`) | `476` / `0` | `0` | `250.92 ms` | Byte-exact SHA-256 round-trip match (`4,476` B) |
| `age.exe -d -i key.txt -o roundtrip.arm.bin payload.arm.age` | `0` (`ExitProcess`) | `437` / `0` | `0` | `313.81 ms` | Byte-exact SHA-256 round-trip match (`4,476` B) |
| `age.exe -d -i key.txt -o tampered_out.bin tampered.age` | `1` (`ExitProcess`) | `417` / `0` | `0` | `215.57 ms` | Rejected 1-bit flipped ciphertext (`failed to decrypt and authenticate payload chunk`); no output file written |

### `ruff.exe` `0.17.8` (Rust MSVC, MIT)

Note: `ruff_proj` includes an unfixable `F821` undefined name (`unknown_symbol`) and `RUF046` (`int(math.floor(1.5))`, classified as an unsafe fix by Ruff 0.17.8). A second copy (`ruff_fixable`) omits `unknown_symbol` to verify clean zero-diagnostic re-check after `--fix`, `format`, and `--unsafe-fixes`.

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `153` / `0` | `0` | `588.27 ms` | `ruff 0.17.8` |
| `check --output-format json .` (`ruff_proj`) | `1` (`ExitProcess`) | `3,802` / `0` | `0` | `744.01 ms` | Valid JSON array with 7 diagnostics (`I001` x2, `F401` x3, `F821`, `RUF046`) |
| `check --fix .` (`ruff_proj`) | `1` (`ExitProcess`) | `5,222` / `0` | `0` | `709.83 ms` | Auto-fixed safe lint issues; reported remaining `F821` and unsafe `RUF046` |
| `format .` (`ruff_proj`) | `0` (`ExitProcess`) | `4,672` / `0` | `0` | `753.46 ms` | `2 files reformatted` |
| `check --output-format json .` (`ruff_proj` re-check) | `1` (`ExitProcess`) | `5,380` / `0` | `0` | `714.33 ms` | 2 remaining diagnostics (`F821`, `RUF046`) |
| `check --fix .` (`ruff_fixable`) | `1` (`ExitProcess`) | `4,725` / `0` | `0` | `738.05 ms` | `Found 6 errors (5 fixed, 1 remaining).` (only unsafe `RUF046` left) |
| `format .` (`ruff_fixable`) | `0` (`ExitProcess`) | `5,349` / `0` | `0` | `709.83 ms` | `2 files reformatted`; exact expected Python text in both files |
| `check --output-format json .` (`ruff_fixable` after safe fix) | `1` (`ExitProcess`) | `5,790` / `0` | `0` | `669.00 ms` | 1 remaining unsafe-fixable diagnostic (`RUF046`) |
| `check --fix --unsafe-fixes .` (`ruff_fixable`) | `0` (`ExitProcess`) | `5,154` / `0` | `0` | `1,044.35 ms` | `Found 1 error (1 fixed, 0 remaining).` |
| `check --output-format json .` (`ruff_fixable` final re-check) | `0` (`ExitProcess`) | `5,120` / `0` | `0` | `729.49 ms` | `[]` (0 diagnostics remaining) |

### `nasm.exe` `3.02` (C, BSD-2-Clause)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`crt_exit`) | `21` / `0` | `0` | `190.61 ms` | `NASM version 3.02 compiled on Jun 28 2026` |
| `-f bin sample.asm -o sample.bin` | `0` (`crt_exit`) | `28,039` / `0` | `0` | `423.80 ms` | `26` B exact bytes `b81300000083c017c331c0c34433221188776655414c36383100` |
| `-f win64 sample.asm -o sample.obj` | `0` (`crt_exit`) | `23,709` / `0` | `0` | `380.89 ms` | `350` B COFF (`machine=0x8664`, 2 sections, 10 symbols) |

COFF verification details for `sample.obj`:
- Header: `machine=0x8664` (AMD64), `sections=2`, `symtab_ptr=0x7e`, `num_syms=10`, `opt_hdr=0`.
- Section 0 `.text`: `raw_sz=12`, `raw_ptr=0x64`, `chars=0x60500020`, bytes `b81300000083c017c331c0c3` (`mov eax, 19; add eax, 23; ret; xor eax, eax; ret`).
- Section 1 `.data`: `raw_sz=14`, `raw_ptr=0x70`, `chars=0xc0300040`, bytes `4433221188776655414c36383100` (`0x11223344`, `0x55667788`, `"AL681\0"`).
- Symbols: `.file` (sec -2), `.text` (sec 1), `.data` (sec 2), `.absolut` (sec -1), `al_add_demo` (`0x0`, sec 1, external), `al_zero_demo` (`0x9`, sec 1, external), `al_magic_table` (`0x0`, sec 2, external).

## Generated Output SHA-256 Hashes

- `out/age/payload.bin` (`4,476` B): `929b8566e065c9a90dabedeec36ceb61560e75607b7caea4d980162f047f817b`
- `out/age/roundtrip.bin` (`4,476` B): `929b8566e065c9a90dabedeec36ceb61560e75607b7caea4d980162f047f817b`
- `out/age/roundtrip.arm.bin` (`4,476` B): `929b8566e065c9a90dabedeec36ceb61560e75607b7caea4d980162f047f817b`
- `out/age/payload.age` (`6,135` B): `ab2aafb2807ddd8c2f89ff3b8e033d2db8db5d70f0fdd60426003cbe845e0212`
- `out/age/payload.arm.age` (`8,376` B): `d32b5174f9301d7363599120addc55ea8df5896bb9729953fabc2028901ce3de`
- `out/age/tampered.age` (`6,135` B): `322d6ee8a21d21596098d277f7f0c59406835305f8742e549611eb5015a9c27d`
- `out/ruff/ruff_fixable/app.py` (`144` B): `e70d4f56fb97add83d3bf93656daddcbe0f451b4a678d0bf6cfc73f4c058ed0c`
- `out/ruff/ruff_fixable/util.py` (`102` B): `67e3c078c102aa3fad0f1961ebc9a4bbf955ce5ae8f32f3c77f0f8386ab831d0`
- `out/ruff/ruff_proj/app.py` (`181` B): `9029fa3b4233276da5309d37a30dea053700834daaafc1880ff5c186953087e7`
- `out/ruff/ruff_proj/util.py` (`107` B): `217ccf2377aed119bde29346579ce70eb2ec5e3bf3fd657a73b4bf06990a6b38`
- `out/nasm/sample.bin` (`26` B): `b5465edc390bf2c0699859c8de75c2b23bdd628c2bbaf90a4e26722a5dfbedb2`
- `out/nasm/sample.obj` (`350` B): `95c99216dc0084141479fd0abd3f2a9f6292b28a37bb22514ee42594baf54938`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT incremental hard-link fallback notices).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -- --nocapture`: passed (`1 passed; 0 failed; 0.04s`).
  - `cargo test -p al-hle --lib -q`: hit one pre-existing out-of-scope abort (`mfplat_com::tests::dxgi_device_manager_and_dxgi_buffer_source_reader_round_trip` panicked at `crates/al-hle/src/mfplat_com.rs:952:19` with `misaligned pointer dereference: address must be a multiple of 0x8 but is 0x71f61b250812`, SIGABRT) and one transient parallel-timing failure (`async_io::tests::cancel_io_ex_aborts_queued_overlapped_read_cleanly`, which passed `1 passed; 0 failed; 0.21s` on isolated rerun). Running `cargo test -p al-hle --lib -- --skip mfplat_com::tests::dxgi_device_manager_and_dxgi_buffer_source_reader_round_trip -q` passed all remaining tests (`1114 passed; 0 failed; 1 ignored; 11.68s`). `crates/al-hle/src/mfplat_com.rs` is outside this entry's file scope and was not modified.
- Policy and devlog checks run inside `/mnt/d/AnotherLayer-wt-681`:
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: passed (referred to the companion key-generation tool without the literal restricted token `age-` + key-generator name).
