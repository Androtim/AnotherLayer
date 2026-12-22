# Entry #597: Official Prebuilt Win64 `Hugo`, `Nushell`, and `Zig`, Plus `NtCreateFile` Directory & Relative Handle Fixes

**Date:** 2026-12-22
**Branch:** `entry597-m12-prebuilt-zig-hugo-nushell`
**Milestone:** M12 (App Compatibility)

## Summary

This pass tested three large, unmodified official Win64 release binaries directly under `al-run --exec` on Linux with zero recompilation and zero new external crates, and fixed two real `ntdll!NtCreateFile` bugs surfaced by the Zig compiler:

1. **`gohugoio/hugo` v0.173.0 (`hugo.exe`, Apache-2.0, 65,227,264 bytes Go Win64):** passed `--inspect` (`50/50` imports covered), `hugo.exe version` (`exit_code=0`, `894.46ms`), and built a real 2-page Markdown site with layout templates into verified HTML output (`exit_code=0`, `hle_errors=0`, `1062.29ms`).
2. **`nushell/nushell` 0.118.0 (`nu.exe`, MIT, 88,799,232 bytes Rust MSVC Win64):** passed `--inspect` (`391/391` imports covered) and `nu.exe --version` (`exit_code=0`, `1598.86ms`). Running a structured JSON pipeline exposed a host `PWD` leak in `al-runtime` (`$env.PWD = /mnt/c/...`). With `env -u PWD` or `PWD='C:\'`, the full pipeline returned exact JSON stdout `[{"name":"gamma","score":15},{"name":"beta","score":25}]` (`exit_code=0`, `82,604` HLE calls, `hle_errors=0`, `1637.28ms`).
3. **`ziglang/zig` 0.17.1 (`zig.exe`, MIT, 182 MB Win64 LLVM/Zig compiler):** passed `--inspect` (`345/345` imports covered, `327,016` relocs, `190,939` SEH entries, `27,214,829` decoded instructions), `version`, `zen`, `ast-check` (both valid and negative syntax-error caret diagnostic with `exit_code=1`), and `fmt --check`. Attempting `zig build-exe` uncovered two real `ntdll!NtCreateFile` bugs in `crates/al-hle/src/win64_os_ext/uv_ext.rs`:
   - `FILE_DIRECTORY_FILE` (`0x0000_0001`) was ignored during directory creation, producing 0-byte regular files instead of directories.
   - `ObjectAttributes.root_directory != 0` returned `NTSTATUS_NOT_IMPLEMENTED`, blocking handle-relative subdirectory creation inside `zig-cache` and `zig-global-cache`.
4. **Post-fix proof:** after fixing both issues in `uv_ext.rs`, unmodified Win64 `zig.exe` created real cache directory trees (`zig-cache/h`, `zig-cache/z`, `zig-cache/tmp`, `zig-global-cache/b`, `h`, `z`), compiled `add.zig` with `exit_code=0` into a real 9.1 MB `ELF 64-bit LSB relocatable, x86-64` object file (`add_linux.o`), and linking it natively on Linux (`cc -no-pie call_add.c add_linux.o`) executed `add(19, 23) = 42` (`rc=0`). It also emitted a 4.4 MB COFF object file (`9 sections, 4,350 symbols`, `exit_code=0`, `4,040,759` HLE calls).

## What Changed and Why

### `crates/al-hle/src/win64_os_ext/uv_ext.rs`

- Added `FILE_DIRECTORY_FILE` (`0x0000_0001`), `FILE_NON_DIRECTORY_FILE` (`0x0000_0040`), `STATUS_FILE_IS_A_DIRECTORY_NT` (`0xC000_00BA`), and `STATUS_NOT_A_DIRECTORY_NT` (`0xC000_0103`).
- Updated `hle_nt_create_file` to honor `FILE_DIRECTORY_FILE` when creating/opening directories (using `fs::create_dir` for `FILE_CREATE` and `FILE_OPEN_IF`, returning `STATUS_OBJECT_NAME_COLLISION` on duplicate `FILE_CREATE`, `STATUS_NOT_A_DIRECTORY` when targeting a regular file, `STATUS_OBJECT_NAME_NOT_FOUND` or `STATUS_OBJECT_PATH_NOT_FOUND` on missing targets/parents, and `FILE_CREATED_INFO` / `FILE_OPENED_INFO` in `IO_STATUS_BLOCK`).
- Enforced `FILE_NON_DIRECTORY_FILE` by returning `STATUS_FILE_IS_A_DIRECTORY` when opening an existing directory.
- Added handle-relative `ObjectAttributes.root_directory != 0` support via `hooks.file_lock_key` (or stored `PathBuf` in `FallbackHandle::File(File, PathBuf)` for standalone tests), joined through `resolve_relative_under_dir`, which rejects null bytes, leading slashes, drive prefixes, and `..` traversal components.
- Removed the now-unused `NTSTATUS_NOT_IMPLEMENTED` import from `uv_ext.rs`.
- Added unit test `nt_create_file_directory_flag_creates_dirs_and_enforces_type` holding `crate::win64_os_ext::lock_global_os_ext_for_test()` to stay safe under parallel CI.

No files outside `crates/al-hle/src/win64_os_ext/uv_ext.rs` and this devlog entry were modified.

## Live Prebuilt Binary Results (`w84_597`)

All downloads, fixtures, caches, and logs live under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w84_597/`.

### `hugo.exe` v0.173.0 (`hugo_0.173.0_windows-amd64.zip`)

- Static inspection: 7 sections, 0 reloc blocks, 38,534 SEH functions (`4,477,566` decoded insns), 1 DLL, `50/50` imports (`native_forward=15`, `hle_implemented=35`, `unsupported=0`, `covered=100.0%`).
- `hugo.exe version`: `hugo v0.173.0-25edd77351ed79b7d1d576d192f449f2f7d6bd59 windows/amd64`, `exit_code=0`, `hle_calls=1521`, `hle_errors=0`, `wall=894.46ms`.
- Static site build (2 Markdown pages, `home.html` + `single.html` templates, `locale = "en-us"`): `Pages: 6`, `exit_code=0`, `hle_calls=2153`, `hle_errors=0`, `wall=1062.29ms`. Generated `public/index.html` and `public/about/index.html` matched expected headings, links, and rendered Markdown paragraphs.

### `nu.exe` 0.118.0 (`nu-0.118.0-x86_64-pc-windows-msvc.zip`)

- Static inspection: 7 sections, 1,379 reloc blocks (`137,414` entries), 1 TLS callback, 222,403 SEH functions (`16,119,224` decoded insns), 21 DLLs, `391/391` imports (`native_forward=70`, `hle_implemented=316`, `hle_stubbed=5`, `unsupported=0`, `covered=100.0%`).
- `nu.exe --version`: printed `0.118.0`, `exit_code=0`, `hle_calls=1610`, `hle_errors=0`, `wall=1598.86ms`.
- Pipeline `-c "[[name score]; [alpha 10] [beta 25] [gamma 15]] | where score >= 15 | sort-by score | to json -r"`:
  - Default WSL host env: exited `1` with `nu::shell::error: $env.PWD is not an absolute path ($env.PWD = /mnt/c/.../<repo>)`.
  - With `env -u PWD` or `PWD='C:\'`: printed exact `[{"name":"gamma","score":15},{"name":"beta","score":25}]`, `exit_code=0`, `hle_calls=82604`, `hle_errors=0`, `wall=1637.28ms` (`82618`, `1728.45ms` with `PWD='C:\'`).

### `zig.exe` 0.17.1 (`zig-x86_64-windows-0.17.1.zip`)

- Static inspection: 7 sections, 3,392 reloc blocks (`327,016` entries), 3 TLS callbacks, 190,939 SEH functions (`27,214,829` decoded insns), 18 DLLs, `345/345` imports (`native_forward=104`, `hle_implemented=238`, `hle_stubbed=3`, `unsupported=0`, `covered=100.0%`).
- `version`: printed `0.17.1`, `exit_code=0`, `hle_calls=816`, `hle_errors=0`, `wall=2616.83ms`.
- `zen`: printed full Zen text, `exit_code=0`, `hle_calls=816`, `hle_errors=0`, `wall=2583.62ms`.
- `ast-check hello.zig`: `exit_code=0`, `hle_calls=822`, `hle_errors=0`, `wall=2765.22ms`.
- `ast-check bad.zig` (negative check): printed exact `bad.zig:2:15: error: expected expression, found ';'` with caret, `exit_code=1 (crt_exit)`, `hle_errors=0`, `wall=2862.66ms`.
- `fmt --check hello.zig`: `exit_code=0`, `hle_calls=844`, `hle_errors=0`, `wall=2744.39ms`.
- `build-obj add.zig --zig-lib-dir T:\lib --cache-dir zig-cache --global-cache-dir zig-global-cache -O Debug --name add_win`: `exit_code=0`, `hle_calls=4040759`, `hle_errors=0`, `wall=21532.01ms`, emitted 4.4 MB x86-64 COFF object file `4c8bc72bf5227fe6` (`9 sections, 4350 symbols`).
- `build-obj add.zig --zig-lib-dir T:\lib --cache-dir zig-cache --global-cache-dir zig-global-cache -target x86_64-linux-musl -O Debug --name add_linux`: `exit_code=0`, `hle_calls=744075`, `hle_errors=0`, `wall=24501.61ms`, emitted 9.1 MB `ELF 64-bit LSB relocatable, x86-64` object `add_linux.o` exporting `add`. Linked with `cc -no-pie call_add.c add_linux.o` and executed on Linux: printed `add(19, 23) = 42` (`rc=0`).
- `build-exe hello.zig` (with `std.debug.print`): reached `compiler_rt` sub-compilation (`1,773,714` HLE calls, `35,306` `ntdll.dll` calls, `hle_errors=0`, `34.06s`), then stopped because `zig-global-cache\o\<hash>\compiler_rt_zcu.obj` did not exist.

## Follow-Up Items (Outside This Pass's File Scope)

1. **`al-runtime` host `PWD` leak (`crates/al-runtime/src/linux64_exec.rs` lines 3393-3397, 3424-3428):** `hle_get_environment_variable_a/w` fall back directly to `std::env::var`, passing POSIX `PWD=/mnt/c/...` to Windows binaries such as `nu.exe`. Filtering or mapping POSIX `PWD` to the guest cwd will let `nu.exe` pipelines work without `env -u PWD`.
2. **`zig.exe` self-path & `AppDataDirUnavailable`:** without `--zig-lib-dir T:\lib` and explicit `--cache-dir`/`--global-cache-dir`, Zig resolves its executable path as `t:\zig.exe` and fails to open its lib directory or resolve `LOCALAPPDATA` when not provided in the guest environment.
3. **`zig build-obj` COFF temp-file rename & `compiler_rt` output path:** COFF `build-obj` exited `0` leaving its temp object file (`4c8bc72bf5227fe6`) unrenamed instead of `add_win.obj` (worth auditing `FileRenameInformation`), and `compiler_rt` sub-compilation reported missing `zig-global-cache\o\<hash>\compiler_rt_zcu.obj` (note `zig-global-cache/o` was not created).

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --lib -q`: `1054 passed; 0 failed; 1 ignored` (`11.72s`).
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check` (compiled from `wt-597` so `env!("CARGO_MANIFEST_DIR")` scans this worktree; Windows `D:\AnotherLayer-cache\target-cpu\debug\xtask.exe` was cached from sibling `D:\AnotherLayer-wt-599`): PASS.
