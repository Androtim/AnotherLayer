# Entry #677: M12 Prebuilt `ninja.exe`, `yq.exe`, and `typst.exe` on Linux

**Date:** 2026-12-23
**Branch:** `entry677-m12-prebuilt-ninja-yq-typst-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and executed three unmodified official prebuilt Windows x64 binaries (zero recompilation, zero new external crates) under `al-run --exec <exe> --no-gpu` on Linux WSL. All three binaries resolved 100% of their PE imports (`unresolved=0`) and ran with `hle_errors=0` and `wx_violations=0`, so no edits to `crates/al-hle/src/win64_os_ext/` were needed:

- **`ninja-build/ninja` `v1.13.2` (Apache-2.0, C++ MSVC):** Passed `--version`, `-t graph`, `-t commands`, `-n` dry-run on a multi-target `build.ninja` DAG, AND a real 4-step live build (`build_live.ninja`) spawning unmodified `tools\tcc.exe` and `tools\lua54.exe` as sandboxed child PE32+ processes via `CreateProcessA`. It compiled `src/a.c` -> `build/a.o` (`952` B) and `src/b.c` -> `build/b.o` (`1,080` B), ran `lua54.exe gen.lua` to write `build/stamp.txt` (`29` B), and linked `build/app.exe` (`2,048` B). Rerunning printed `ninja: no work to do.` (`exit_code=0`), and executing the freshly Ninja+TCC-compiled `build/app.exe` exited `0` (`crt_exit`, `5` HLE calls, `0` errors).
- **`mikefarah/yq` `v4.55.1` (MIT, Go):** Passed `--version`, YAML to JSON conversion, TOML to JSON parsing, XML to JSON parsing, complex filter/map/sort/reverse expressions, and in-place `-i` updates on relative paths (`inplace_rel.yaml`, `out/inplace_subrel.yaml`, and `yq_tmp_inplace.yaml` from `/tmp`). All five data outputs matched Python reference results (`True` for YAML, TOML, XML, complex expression, and relative in-place parity).
- **`typst/typst` `v0.15.1` (Apache-2.0, Rust MSVC, `52.4 MB`):** Passed `--version` (`typst 0.15.1 (9dfd3a08)`) and compiled a multi-section `.typ` document (headings, bullet list, 4-column aligned table, Gaussian summation fraction and `E = mc^2` math equations) into BOTH a valid `%PDF-1.7` file (`38,845` B, 1 page, clean `%%EOF` trailer) and a valid `1191x1684` RGBA PNG (`137,222` B, `146,607` non-0/255 bytes), visually verified to show crisp text, table borders, bullets, and equations.

Two out-of-scope `crates/al-runtime/src/linux64_exec.rs` behaviors were recorded without editing outside scope:
1. **`ninja.exe` child-process sandbox path rules (`resolve_sandboxed_pe64_target`, lines 24933-24979):** Targets starting with `/` (for example `/mnt/d/.../lua54.exe`) and relative targets outside `cwd` / `exe_dir` / `T:\` (running `bin/ninja.exe -C fixtures` against `fixtures/tools\lua54.exe`) are rejected with `ERROR_ACCESS_DENIED (5)` (`hle.child_process_denied`). Running the unmodified binary from inside `fixtures/` (`ninja_local.exe`) with tools under `fixtures/tools/` ran the entire DAG cleanly.
2. **`yq.exe -i` on absolute POSIX paths (`normalize_guest_path`, lines 1590-1600, and `initial_guest_cwd`, lines 28244-28266):** Because `initial_guest_cwd` mounts the host CWD at `D:\` (not a `/` path), `cwd.starts_with('/')` is `false`. Go's Windows `filepath` converts `/` to `\` when building the sibling temp filename, passing `\mnt\d\AnotherLayer-cache\wsl-test-apps\w103_677\out\.yq-inplace-<rand>` to `CreateFileW`. `normalize_guest_path` treats that leading `\` as drive-relative `D:\mnt\d\...`, so `yq.exe -i` fails with `The system cannot find the file specified.`. Relative paths work cleanly.

## Official Binaries

All downloads, fixtures, traces, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w103_677/`.

- `ninja-win.zip` (`291,570` B): `07fc8261b42b20e71d1720b39068c2e14ffcee6396b76fb7a795fb460b78dc65`
  URL: `https://github.com/ninja-build/ninja/releases/download/v1.13.2/ninja-win.zip`
- `yq_windows_amd64.exe` (`16,006,656` B): `a9d709afb70d6ac5dc1a4e710560158c856b62041ca2759aa7fdb2b1f8929878`
  URL: `https://github.com/mikefarah/yq/releases/download/v4.55.1/yq_windows_amd64.exe`
- `typst-x86_64-pc-windows-msvc.zip` (`22,463,684` B): `19ce3551153c2fe7ee9fa2f95208310c8f4d3209fedb699e0333faf8913f6736`
  URL: `https://github.com/typst/typst/releases/download/v0.15.1/typst-x86_64-pc-windows-msvc.zip`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `ninja.exe` | `v1.13.2` | Apache-2.0 | `603,648` B | `e52a7ad9538d9618c67a0bd777964e2eec8a30f68b810a2f6adce1f2daf847b8` | 7 sections, 16 reloc blocks / 1,428 entries, 8 B TLS (0 callbacks), 1,670 SEH, 136 imports (`hle=15 host=118 stub=3 unresolved=0`) |
| `yq.exe` | `v4.55.1` | MIT | `16,006,656` B | `a9d709afb70d6ac5dc1a4e710560158c856b62041ca2759aa7fdb2b1f8929878` | 8 sections, 348 reloc blocks / 58,858 entries, 0 TLS, 12,506 SEH, 48 imports (`hle=10 host=38 stub=0 unresolved=0`) |
| `typst.exe` | `v0.15.1` | Apache-2.0 | `52,487,680` B | `081217a463adb006f8894b44227fe4b9c9e91fc85f5463d5948e8370db9bb31e` | 5 sections, 767 reloc blocks / 77,752 entries, 328 B TLS (1 callback), 68,482 SEH, 233 imports across 17 DLLs (`hle=36 host=193 stub=4 unresolved=0`) |

## HLE Changes

No changes were made to `crates/al-hle/src/win64_os_ext/`. Every import across all three binaries resolved cleanly (`unresolved=0`) and zero HLE errors were recorded across all runs.

## Live Run Results (`al-run --exec <exe> --no-gpu`, `timeout 15s`)

Executed with `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` built from branch `entry677-m12-prebuilt-ninja-yq-typst-and-hle-exports` (based on `ba69b72`).

### `ninja.exe v1.13.2` (C++ MSVC, Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `161` / `0` | `0` | `153.52 ms` | `1.13.2` |
| `-C fixtures -t graph` | `0` (`ExitProcess`) | `363` / `0` | `0` | `159.73 ms` | Valid Graphviz DOT DAG for `all`, `build/app.exe`, `build/a.o`, `build/b.o`, `build/stamp.txt` |
| `-C fixtures -t commands` | `0` (`ExitProcess`) | `366` / `0` | `0` | `136.80 ms` | Emitted all 4 build commands in dependency order |
| `-C fixtures -n` | `0` (`ExitProcess`) | `627` / `0` | `0` | `156.16 ms` | Dry-run `[1/4]`..`[4/4]` completed |
| `-C fixtures build/stamp.txt` (absolute `/mnt/d/.../lua54.exe`) | `1` (`ExitProcess`) | - | `0` | - | Expected out-of-scope sandbox denial (`hle.child_process_denied`: leading `/`) |
| `bin/ninja.exe -C fixtures -f build_live.ninja build/stamp.txt` | `1` (`ExitProcess`) | `459` / `0` | `0` | `185.79 ms` | Sandbox denial (`tools\lua54.exe` outside `bin/` `T:\` root) |
| `ninja_local.exe -f build_live.ninja -v build/stamp.txt` (from `fixtures/`) | `0` (`ExitProcess`) | `527` / `0` | `0` | `301.91 ms` | Spawned `tools\lua54.exe`, printed `lua54 gen ok`, wrote `build/stamp.txt` (`29` B) |
| `ninja_local.exe -f build_live.ninja -v` (full 4-step DAG) | `0` (`ExitProcess`) | `772` / `0` | `0` | `3576.47 ms` | Spawned `tcc.exe` (`a.o`, `b.o`, `app.exe`) + `lua54.exe` (`stamp.txt`); all 4 outputs built |
| `ninja_local.exe -f build_live.ninja` (incremental rerun) | `0` (`ExitProcess`) | `479` / `0` | `0` | `201.48 ms` | `ninja: no work to do.` |
| `build/app.exe` (Ninja+TCC-compiled output) | `0` (`crt_exit`) | `5` / `0` | `0` | `130.73 ms` | `helper(20) - 41 == 0` |

Note: An intermediate DAG run before copying `libtcc.dll`, `include/`, and `lib/` into `fixtures/tools/` correctly surfaced the missing `libtcc.dll` imports (21 unresolved symbols) and stopped cleanly with `ninja: build stopped: subcommand failed.`.

### `yq.exe v4.55.1` (Go, MIT)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `593` / `0` | `0` | `371.12 ms` | `yq (https://github.com/mikefarah/yq/) version v4.55.1` |
| `-o=json sample.yaml` | `0` (`ExitProcess`) | `578` / `0` | `0` | `244.82 ms` | Python parity `True` |
| `-p=toml -o=json sample.toml` | `0` (`ExitProcess`) | `594` / `0` | `0` | `249.68 ms` | Python `tomllib` parity `True` |
| `-p=xml -o=json sample.xml` | `0` (`ExitProcess`) | `572` / `0` | `0` | `245.68 ms` | Python `xml.etree.ElementTree` parity `True` |
| `-o=json '[.services[] \| select(.enabled) \| ...] \| sort_by(.score) \| reverse'` | `0` (`ExitProcess`) | `593` / `0` | `0` | `248.28 ms` | Python parity `True` (`typesetter:95`, `compiler:92`, `query:88`) |
| `-i` relative (`inplace_rel.yaml` in `out/`) | `0` (`ExitProcess`) | `803` / `0` | `0` | `449.05 ms` | Python parity `True` (`version: 0.5`, appended `verified` tag) |
| `-i` relative subdir (`out/inplace_subrel.yaml` from `w103_677/`) | `0` (`ExitProcess`) | `841` / `0` | `0` | `336.92 ms` | Updated `version: 0.5` |
| `-i` relative from `/tmp` (`yq_tmp_inplace.yaml`) | `0` (`ExitProcess`) | `575` / `0` | `0` | `258.69 ms` | Appended `verified` tag |
| `-i` absolute POSIX path (`/mnt/d/.../inplace_abs.yaml`) | `1` (`ExitProcess`) | `610` / `0` | `0` | `365.39 ms` | Out-of-scope blocker: Go turns `/` into `\mnt\d\...`, treated as `D:\mnt\d\...` |

### `typst.exe v0.15.1` (Rust MSVC, Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `2109` / `0` | `0` | `593.91 ms` | `typst 0.15.1 (9dfd3a08)` |
| `compile doc.typ doc.pdf` | `0` (`crt_exit`) | `65401` / `0` | `0` | `729.59 ms` | `38,845` B valid `%PDF-1.7`, `/Count 1`, `%%EOF` trailer |
| `compile --ppi 144 doc.typ doc.png` | `0` (`crt_exit`) | `56547` / `0` | `0` | `727.62 ms` | `137,222` B valid PNG, `1191x1684` RGBA, `146,607` non-0/255 bytes, visually verified |

## Generated Output SHA-256 Hashes

- `out/doc.pdf` (`38,845` B): `1a73c58e3ddb3656de88c0d7c48db5eef476c5dc6f7e1a5baabf1ca0d1d382d1`
- `out/doc.png` (`137,222` B): `114446c460aa1e341c920e5eabba82f877d3685ebd072d6bdb989163327325c0`
- `fixtures/build/stamp.txt` (`29` B): `361a8118f5450f01e9e219781855e978ea006222ea5645824e895f85d0e00727`
- `fixtures/build/app.exe` (`2,048` B): `da934085916d6dd8aab474d706fff6cdbc866e8da47665b51650e144b1029ab3`
- `fixtures/build/a.o` (`952` B): `237900d3104ece6755ca0d86223462427f139b4096836b6bff7092ee36d04fea`
- `fixtures/build/b.o` (`1,080` B): `81b198a608cfb15ce5efb734621a57084f45d2bbb396760913e17c845592e8fb`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-hle --lib -q`: passed (`1106 passed; 0 failed; 1 ignored; 12.00s`)
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -- --nocapture`: passed (`1 passed; 0 failed; 0.61s`)
- Policy & devlog checks: verified below via `D:\AnotherLayer\target\debug\xtask.exe policy` and `devlog-check` from `D:\AnotherLayer-wt-677`.
