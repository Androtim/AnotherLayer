# Entry #619: M12 Official Prebuilt Win64 Apps (`7z`, `ninja`, `flac`)

**Date:** 2026-12-22
**Branch:** `entry619-m12-prebuilt-7zip-ninja-flac`
**Milestone:** M12 (App Compatibility)

## Summary

Wave 89 ran three unmodified official prebuilt Windows x86_64 C/C++ release binaries directly under `al-run --exec` on Linux with zero recompilation and zero source patching. All downloads, fixtures, archives, audio outputs, logs, and trace JSON files stayed under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w89_619/`.

Note on 7-Zip packaging: the standalone `7zr.exe` asset from `ip7z/7zip` `26.06` (`600,064` B, SHA-256 `e80db2dad715a6c5adabe292d31ed54e11f4e9b99ca349827b50573b175891bc`) is a 32-bit x86 PE32 binary (`machine=0x014c`). For Win64 PE32+ execution we extracted the unmodified official 64-bit `7z.exe` + `7z.dll` (`machine=0x8664`, `magic=0x020b`) directly from `7z2606-x64.exe` in the same `ip7z/7zip` `26.06` GitHub release.

| Tool | Release | License | Binary Size | SHA-256 | PE64 Stats |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `7z.exe` (+ `7z.dll`) | `26.06` x64 | LGPL-2.1 (with unRAR restriction) / Public Domain | `574,464` B (`7z.dll`: `1,897,984` B) | `dc0493429fe28136fcb177a0e77c9875cbb3b0bff5f2f8eeba4df302e98cef76` (`7z.dll`: `500db9eb17f3c21b729ba41dd02ecfe1823da05028c7e4ba129084cc74cc364e`) | 6 sections, 868 relocs, 0 TLS callbacks, 2,495 SEH entries, 136 imports (`unresolved=0`) |
| `ninja.exe` | `v1.13.2` x64 | Apache-2.0 | `603,648` B | `e52a7ad9538d9618c67a0bd777964e2eec8a30f68b810a2f6adce1f2daf847b8` | 7 sections, 1,428 relocs, 0 TLS callbacks, 1,670 SEH entries, 136 imports (`unresolved=0`) |
| `flac.exe` (+ `libFLAC.dll`) | `1.5.0` Win64 | GPL-2.0 (CLI) / BSD-3-Clause (`libFLAC`) | `339,456` B (`libFLAC.dll`: `522,240` B) | `ff23d9cbc11d18c02f262c3ee455830ea13fbe8d9876249f0bdf101e3ad66709` (`libFLAC.dll`: `f93499172875fc2c0df80b57086f32e3f39e835283952ee2a59a3d4ffb097644`) | 10 sections, 208 relocs, 3 TLS callbacks, 484 SEH entries, 286 imports (`libFLAC.dll`: 119, resolved co-located) |
| `metaflac.exe` (bonus) | `1.5.0` Win64 | GPL-2.0 (CLI) / BSD-3-Clause (`libFLAC`) | `228,352` B | `4f1653fbfc88a2328f92eb9f856dcf0feb3b303b216d1b573a6d57b21a6e296f` | 10 sections, 134 relocs, 3 TLS callbacks, 419 SEH entries, 215 imports (`libFLAC.dll`: 67, resolved co-located) |

All three primary tools plus `metaflac.exe` ran out of the box with zero missing OS or CRT imports (`hle_errors=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`), so no Rust code changes were needed in `crates/al-hle/src/win64_os_ext/` or `crates/al-hle/src/vfs.rs`. Testing real command execution with `ninja.exe -v` did catch one real Win32 `LastError` bug inside `crates/al-runtime/src/linux64_exec.rs` (left untouched due to strict file disjointness and documented below).

## Workload Results

### 1. `7z.exe` (`26.06` x64, with co-located `7z.dll`)

Fixture tree `src/` contained 6 nested folders and 6 files (`294,798` bytes total): `docs/readme.txt` (`52,000` B), `docs/notes.md` (`24,400` B), `sub/deep/data.json` (`21,790` B), `bin/pattern.bin` (`131,072` B), incompressible SHA-256 stream `bin/incomp.bin` (`65,536` B), and `empty/empty.txt` (`0` B).

| Command | Result | Details |
| :--- | :--- | :--- |
| `i` | PASS (`exit_code=0`) | Loaded `T:\7z.dll` (`dyn_load=1`, `dyn_proc=16`); listed formats, codecs (including LZMA2, BCJ2, 7zAES), and hashers; `8,344` HLE calls, `386.86ms` |
| `a -t7z -m0=lzma2 -mx=5 archive.7z src` | PASS (`exit_code=0`) | Solid LZMA2:384k archive (`67,868` B, SHA-256 `4c563f929adf4e3316337a63dd998921a38462ff96d82429641063df60b7d0c4`); `10,355` HLE calls, `264.67ms` |
| `l archive.7z` | PASS (`exit_code=0`) | Listed all 6 folders and 6 files (`294,798` B uncompressed, `67,540` B compressed payload) |
| `t archive.7z` | PASS (`exit_code=0`) | `Everything is Ok`; `8,708` HLE calls, `179.87ms` |
| `x archive.7z -oextracted -y` | PASS (`exit_code=0`) | Extracted all 6 files; byte-exact SHA-256 match on 6/6 files; `9,521` HLE calls, `695.12ms` |
| `a -t7z -m0=lzma2 -mx=9 -mmt=2 archive_mt.7z src` + `x` | PASS (`exit_code=0`) | Multi-threaded ultra archive (`67,988` B, SHA-256 `b2f691fa897544ac825d931790475c05d2da0358b3698716cf84663b53c4a9ab`); extracted 6/6 files with byte-exact SHA-256 match |
| `h -scrcSHA256 archive.7z archive_mt.7z` | PASS (`exit_code=0`) | Matched external Python SHA-256 digests for both archives; `7,921` HLE calls, `385.54ms` |

### 2. `ninja.exe` (`v1.13.2` x64, official `ninja-win.zip`)

Manifest `build.ninja` exercised `builddir`, variables, `cc`/`link`/`stamp` rules, implicit dependency (`| common.h`), order-only dependency (`|| out/gen.stamp`), `depfile`/`deps = gcc`, `phony` target `all`, and `default all`.

| Command | Result | Details |
| :--- | :--- | :--- |
| `--version` | PASS (`exit_code=0`) | Printed `1.13.2`; `161` HLE calls, `123.41ms` |
| `-t list` | PASS (`exit_code=0`) | Listed all 18 Ninja subtools; `163` HLE calls, `112.00ms` |
| `-t graph` | PASS (`exit_code=0`) | Emitted valid Graphviz DOT DAG with dotted order-only edge for `out/gen.stamp` and `phony` edge to `all`; `380` HLE calls, `127.19ms` |
| `-n -v` | PASS (`exit_code=0`) | Planned exact topological order (`stamp`, `b.o`, `a.o`, `app.exe`, 4 steps); `592` HLE calls, `176.43ms` |
| `-t commands` | PASS (`exit_code=0`) | Printed all 4 build commands in dependency order |
| `-t rules` | PASS (`exit_code=0`) | Listed `cc`, `link`, `phony`, `stamp` |
| `-t targets all` | PASS (`exit_code=0`) | Listed all 5 targets with their rules |
| `-t compdb cc` | PASS (`exit_code=0`) | Emitted valid JSON compilation database for `a.c` and `b.c` (reporting guest cwd `D:\`) |
| `-t query out/a.o` | PASS (`exit_code=0`) | Reported rule `cc`, inputs `a.c`, `| common.h`, `|| out/gen.stamp`, and output `out/app.exe`; `379` HLE calls, `1847.81ms` |
| `-t deps` | PASS (`exit_code=0`) | Clean exit with empty deps log; `380` HLE calls, `1897.59ms` |
| `-t missingdeps` | PASS (`exit_code=0`) | Reported `Processed 5 nodes. No missing dependencies on generated files found.`; `498` HLE calls, `2718.92ms` |
| `-v` (real spawn) | Sandboxed (`exit_code=1`, expected) | `CreateProcessA` returned `0` as designed under sandboxed execution, but error text was misreported (see bug below) |

### 3. `flac.exe` and `metaflac.exe` (`1.5.0` Win64, official `flac-1.5.0-win.zip`)

Input was a deterministic stereo (2-channel) 16-bit 48 kHz WAV file (`test_48k_stereo.wav`, `576,044` B file, `576,000` B PCM = 144,000 frames: 0.1 s silence + dual-channel harmonic tones with deterministic dither). PCM SHA-256: `390ea1823850743dba5c75143584588576370c17e8d48692bbdd49f96e138268`.

Static import reporting lists `unresolved=119` on `flac.exe` and `unresolved=67` on `metaflac.exe`. Parsing the PE import directory directly confirmed all 119 imports in `flac.exe` are from `libFLAC.dll` (`KERNEL32.dll`: 69, `msvcrt.dll`: 98, `libFLAC.dll`: 119), which the loader resolves dynamically from the co-located `Win64/libFLAC.dll`.

| Command | Result | Details |
| :--- | :--- | :--- |
| `flac.exe --version` | PASS (`exit_code=0`) | Printed `flac 1.5.0`; `51` HLE calls, `115.69ms` |
| `flac.exe -5 -f -o out_5.flac test_48k_stereo.wav` | PASS (`exit_code=0`) | `299,637` B (`ratio=0.520`, SHA-256 `1ef4c2cc18bae5dde78675fb309c5f0288d058bd8b439a86c0e576f15b74fd00`); `241` HLE calls, `178.41ms` |
| `flac.exe -8 --verify -f -o out_8.flac test_48k_stereo.wav` | PASS (`exit_code=0`) | `Verify OK`, `284,432` B (`ratio=0.494`, SHA-256 `d66dff23e4d6235529a6ce63309b8bcbdaf760c1208615c4c8de05343963a285`); `277` HLE calls, `169.91ms` |
| `flac.exe -d -f -o dec_5.wav out_5.flac` | PASS (`exit_code=0`) | `576,000` B PCM; exact SHA-256 match (`390ea1823850743dba5c75143584588576370c17e8d48692bbdd49f96e138268`); `162` HLE calls, `160.70ms` |
| `flac.exe -d -f -o dec_8.wav out_8.flac` | PASS (`exit_code=0`) | `576,000` B PCM; exact SHA-256 match (`390ea1823850743dba5c75143584588576370c17e8d48692bbdd49f96e138268`); `162` HLE calls, `164.62ms` |
| `flac.exe -t out_5.flac out_8.flac` | PASS (`exit_code=0`) | Both files verified `ok`; `436` HLE calls, `455.59ms` |
| `metaflac.exe --show-md5sum --show-sample-rate --show-channels --show-bps --show-total-samples out_5.flac out_8.flac` | PASS (`exit_code=0`) | Both reported MD5 `4d95b3b02385886dd105b0ec079c5807`, `48000` Hz, `2` ch, `16` bps, `144000` samples; `403` HLE calls, `254.51ms` |

## Real Bug Found (Outside Allowed Files, Untouched)

When `ninja.exe -v` tried to execute `"echo STAMP out/gen.stamp"`, it printed:

```text
CreateProcess failed. Command attempted:
"echo STAMP out/gen.stamp"
ninja: fatal: CreateProcess: The operation completed successfully.
```

Root cause confirmed by disassembly of `ninja.exe`:

1. `crates/al-hle/src/win64_os_ext/bgfx_wgpu_100.rs:1279` (`sandbox_create_process_denied`) correctly sets `ERROR_ACCESS_DENIED` (`5`) via `st.set_last_error(ERROR_ACCESS_DENIED)` (wired in `mod.rs:507` and `linux64_exec.rs:26391`).
2. `ninja.exe` saves `GetLastError()` into `r12d` (`cmp r12d, 0x57` at `0x140036c08`), prints the failure message via `fprintf(stderr, ...)` (`call 0x140001250` at `0x140036c03`, which calls `KERNEL32.dll!WriteFile`), and then calls `Win32Fatal("CreateProcess", ...)` (`0x1400362c0`) at `0x140036c50`.
3. `Win32Fatal` (`0x1400362da` / `0x1400362fd`) calls `0x140036150` to re-read `GetLastError()` and format it with `FormatMessageA`.
4. `hle_write_file` in `crates/al-runtime/src/linux64_exec.rs:8092` (for `STD_OUTPUT_SENTINEL` / `STD_ERROR_SENTINEL`) and line `8122` (for named pipes) unconditionally calls `set_last_error(0)` on `Ok(())`. That overwrites `ERROR_ACCESS_DENIED` (`5`) with `0` (`"The operation completed successfully."`), even though `format_message_text(5)` already returns `"Access is denied."`.

Follow-up recommendation for an `al-runtime` pass: avoid calling `set_last_error(0)` on successful `WriteFile` calls (preserving the caller's existing `LastError`, matching Windows behavior).

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo run -p xtask -- policy`: PASS (`1204` files scanned)
  - `cargo run -p xtask -- devlog-check`: PASS (`48` progress/trace files validated)
- No Rust source files were modified, so `cargo clippy` and `cargo test -p al-hle` were not needed.
