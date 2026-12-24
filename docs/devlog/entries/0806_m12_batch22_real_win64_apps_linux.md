# Entry #806: M12 Batch 22 Real Win64 Zig, C, C++, LuaJIT, and Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry806-m12-batch22-spirvcross-draco-basisu-lua-nats-win32`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified ten official, unmodified, permissive-licensed Windows x64 open-source releases (kept strictly in `/tmp/al-batch22/` in WSL and never committed) spanning human-written Zig, C++, C, LuaJIT, and Go software under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`oven-sh/bun` `bun-v1.5.0`** (MIT, Zig + C++ JavaScriptCore): `bun.exe` (`162,563,160` B, `140,997` SEH entries, `4` TLS callbacks)
2. **`bytecodealliance/wasm-micro-runtime` `WAMR-2.4.6`** (Apache-2.0, C MSVC): `iwasm.exe` (`34,587,136` B, `87,443` SEH entries, `1` `monitorx` rewrite site)
3. **`neovim/neovim` `v0.13.0`** (Apache-2.0, C + LuaJIT): `nvim.exe` (`7,354,880` B) + `lua51.dll` (`557,568` B) + `xxd.exe` (`23,040` B) + `tee.exe` (`12,800` B)
4. **`nats-io/nats-server` `v2.15.4`** (Apache-2.0, Go): `nats-server.exe` (`20,089,856` B)
5. **`kubernetes-sigs/kustomize` `v5.8.3`** (Apache-2.0, Go): `kustomize.exe` (`13,882,880` B)
6. **`cue-lang/cue` `v0.18.1`** (Apache-2.0, Go): `cue.exe` (`26,459,648` B)
7. **`google/go-jsonnet` `v0.22.0`** (Apache-2.0, Go): `jsonnet.exe` (`6,696,960` B), plus import audit of `jsonnetfmt.exe`, `jsonnet-lint.exe`, `jsonnet-deps.exe`
8. **`sqlc-dev/sqlc` `v1.32.0`** (MIT, Go): `sqlc.exe` (`60,332,544` B)
9. **`open-policy-agent/opa` `v1.23.3`** (Apache-2.0, Go): `opa.exe` (`65,368,064` B)
10. **`stern/stern` `v1.35.0`** (Apache-2.0, Go): `stern.exe` (`51,087,360` B)

Notes on prior batches and candidate release assets:
- `KhronosGroup/SPIRV-Cross` (bundled in RenderDoc `v1.47`) was already verified in Entry #797, `KhronosGroup/KTX-Software` `v4.4.2` ships an installer rather than a standalone x64 CLI, `google/draco` and `BinomialLLC/basis_universal` ship no prebuilt Windows x64 CLI assets on their latest releases (checked in batches 19-21), `AcademySoftwareFoundation/OpenEXR` `v3.5.5` ships no prebuilt Windows x64 binaries, `CactusViewer` and `PuTTY` (`pscp`/`plink`) were already verified in earlier waves (Entries #382, #520, #685), and `janet-lang/janet` `v1.43.1` ships an `.msi` installer.
- All ten suites above are new to the M12 batch compatibility sweep.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch22.rs`)

Implemented **17 missing Win64 exports** (zero duplicates with earlier batches) that unlocked both `bun.exe` (`10` missing imports -> `406/406` covered, `unresolved=0`) and `iwasm.exe` (`7` missing imports -> `374/374` covered, `unresolved=0`):

- **WAMR `iwasm.exe` (7 exports):**
  - `kernel32.dll` / `kernelbase.dll` (`api-ms-win-core-path-l1-1-0.dll`): `PathCchCombine` (delegates to `cli_batch8_ext::hle_path_cch_combine_ex` with `flags = 0`)
  - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-math-l1-1-0.dll`): `nanf` (IEEE-754 quiet NaN with optional numeric payload)
  - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-runtime-l1-1-0.dll`): `feclearexcept`, `fetestexcept` (live SSE `MXCSR` sticky exception flags on `x86_64`, software fallback elsewhere)
  - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-stdio-l1-1-0.dll`): `_mktemp_s` (validates trailing `XXXXXX` and writes unique base36 suffix)
  - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-time-l1-1-0.dll`): `_timespec64_get` (`TIME_UTC` wall clock from `SystemTime`)
  - `ntdll.dll`: `NtQueryTimerResolution` (`156250`, `5000`, `15625` in 100-ns units)
- **Bun `bun.exe` (10 exports):**
  - `kernel32.dll` / `kernelbase.dll`: `GetAppContainerNamedObjectPath` (empty non-AppContainer path), `K32QueryWorkingSetEx` (marks non-null guest addresses valid), `PrefetchVirtualMemory` (advisory hint validator)
  - `ntdll.dll`: `NtCompareObjects`, `NtNotifyChangeDirectoryFile` (returns `STATUS_NOT_SUPPORTED` non-blockingly), `NtOpenEvent` (forwards to `cli_batch8_ext::hle_open_event_w`), `NtSetIoCompletion` and `NtRemoveIoCompletionEx` (backed by a real FIFO queue per completion handle with bounded relative timeout), `RtlDosPathNameToRelativeNtPathName_U_WithStatus` (delegates to `cli_batch10_ext::hle_rtl_dos_path_name_to_nt_path_name_u_with_status`), `RtlReleaseRelativeName`

Also updated `crates/al-hle/src/win64_os_ext/mod.rs` to wire `human_cpp_batch22::lookup_export` into the `ucrtbase.dll`/`msvcrt.dll`, `ntdll.dll`, and `kernel32.dll`/`kernelbase.dll` arms (and `classify_export` into the wildcard fallback arm), and changed `cli_batch8_ext::CliBatch8State::set_last_error` visibility to `pub(crate)` so batch 22 reuses the runtime `SetLastError` slot directly.

## Live-Verified Apps and Functional Outputs

All runs used `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu --guest-args "<args>"` from `/tmp/al-batch22/work` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `oven-sh/bun` `bun-v1.5.0` (MIT, Zig + C++ JavaScriptCore)
- Imports: `406/406` across 13 DLLs (`hle=42`, `host=357`, `stub=7`, `unresolved=0` after batch 22 exports; `131,068` relocs, `4` TLS callbacks, `140,997` SEH entries).
- `--version`: printed `1.5.0` (`exit_code=0`, `hle_calls=142`, `wall=2268.37ms`).
- `-e "console.log('EVAL_OK', 19 + 23, [1,2,3,4,5].map(x=>x*x).join(','))"`: printed `EVAL_OK 42 1,4,9,16,25` (`exit_code=0`, `hle_calls=645`, `wall=5844.13ms`).
- `-e "const s = require('fs').readFileSync('sample.txt', 'utf8'); console.log('READ_OK', JSON.stringify(s.trim()))"`: printed `READ_OK "hello anotherlayer batch22\nline two: 12345"` (`exit_code=0`, `hle_calls=737`, `wall=2285.01ms`).
- `run bun_test.js`: loaded `D:\bun_test.js`, computed `fib(10)`, printed `BUN_OK fib10=55 ver=1.5.0`, then hit a follow-up outside `win64_os_ext/` (`EBADFD: unknown error, open 'bun_out.txt'` when creating a new file for write via `fs.writeFileSync`).

### 2. `bytecodealliance/wasm-micro-runtime` `WAMR-2.4.6` (Apache-2.0, C MSVC)
- Imports: `374/374` across 22 DLLs (`hle=31`, `host=341`, `stub=2`, `unresolved=0` after batch 22 exports; `51,386` relocs, `87,443` SEH entries, `1` `monitorx` rewrite site).
- `--version`: printed `iwasm 2.4.6` (`exit_code=0`, `hle_calls=741`, `wall=2101.38ms`).
- Follow-up outside `win64_os_ext/`: `-f add math.wasm 19 23` and `-f add D:\math.wasm 19 23` both resolved `374/374` imports with `hle_errors=0` and ran `2,858` HLE calls before returning `Read file to buffer failed: fstat file ... failed.` (`exit_code=0xffffffff`).

### 3. `neovim/neovim` `v0.13.0` (Apache-2.0, C + LuaJIT)
- Imports: `nvim.exe` `504` symbols (`83` resolved dynamically from side-by-side `lua51.dll`, which inspects `138/138` = `100.0%`, `unresolved=0`); `xxd.exe` `74/74` (`unresolved=0`); `tee.exe` `55/55` (`unresolved=0`).
- `nvim.exe --version`: printed `NVIM v0.13.0`, `Build type: Release`, `LuaJIT 2.1.1795877850` (`exit_code=0`, `hle_calls=2218`, `wall=551.21ms`).
- `nvim.exe --headless -u NONE -i NONE -l nvim_test.lua`: executed LuaJIT script, read `sample.txt`, computed `fib(1..12)`, and wrote `nvim_out.txt` (`102` B) containing `lines=2`, `first=hello anotherlayer batch22`, `fib12=0,1,1,2,3,5,8,13,21,34,55,89`, `jit=LuaJIT 2.1.1795877850`.
- `xxd.exe -v`: exited `0` (`hle_calls=6`, `wall=226.29ms`).
- `xxd.exe -p sample.txt`: printed exact hex dump `68656c6c6f20616e6f746865726c6179657220626174636832320a6c696e` / `652074776f3a2031323334350a` (`exit_code=0`, `hle_calls=6`).

### 4. `nats-io/nats-server` `v2.15.4` (Apache-2.0, Go)
- Imports: `50/50` (`hle=10`, `host=40`, `unresolved=0`, `74,078` relocs).
- `--version`: printed `nats-server: v2.15.4` (`exit_code=0`, `hle_calls=417`, `wall=1539.75ms`).
- `-t -c nats.conf`: parsed and validated `nats.conf` (`exit_code=0`, `hle_calls=764`, `wall=2470.38ms`).

### 5. `kubernetes-sigs/kustomize` `v5.8.3` (Apache-2.0, Go)
- Imports: `48/48` (`hle=10`, `host=38`, `unresolved=0`, `56,698` relocs).
- `version`: printed `v5.8.3` (`exit_code=0`, `hle_calls=680`, `wall=376.32ms`).
- `build kust`: rendered full `ConfigMap` (`demo-cfg-k489tt2876`, `MODE: linux-hle`) and `Deployment` (`demo-web`, `replicas: 2`, `namespace: anotherlayer`) YAML (`exit_code=0`, `1756.7ms`).

### 6. `cue-lang/cue` `v0.18.1` (Apache-2.0, Go)
- Imports: `50/50` (`hle=10`, `host=40`, `unresolved=0`, `120,850` relocs).
- `version`: printed `cue version v0.18.1`, `Go version go1.27.5` (`exit_code=0`, `hle_calls=558`, `wall=492.41ms`).
- `vet schema.cue`: validated constraints cleanly (`exit_code=0`, `hle_calls=536`, `wall=266.90ms`).
- `export --out json schema.cue`: exported constrained JSON object with `total: 294` (`exit_code=0`, `hle_calls=1354`, `wall=3500.87ms`).

### 7. `google/go-jsonnet` `v0.22.0` (Apache-2.0, Go)
- Imports: `jsonnet.exe`, `jsonnetfmt.exe`, `jsonnet-lint.exe`, `jsonnet-deps.exe` each `48/48` (`hle=9`, `host=39`, `unresolved=0`).
- `--version`: printed `Jsonnet commandline interpreter (Go implementation) v0.22.0` (`exit_code=0`, `hle_calls=413`, `wall=274.43ms`).
- `-e "{sum: 19 + 23, sq: [x*x for x in std.range(1, 5)]}"`: printed `{"sq": [1, 4, 9, 16, 25], "sum": 42}` (`exit_code=0`, `hle_calls=540`, `wall=3553.40ms`).
- Reading disk files (`jsonnet.exe app.jsonnet`, `jsonnetfmt.exe messy.jsonnet`, `jsonnet-deps.exe app.jsonnet`) hit the known Entry #797 `al-runtime` `hle_get_console_mode` issue (`The handle is invalid.`), confirmed outside `win64_os_ext/`.

### 8. `sqlc-dev/sqlc` `v1.32.0` (MIT, Go)
- Imports: `48/48` (`hle=10`, `host=38`, `unresolved=0`, `255,370` relocs).
- `version`: printed `v1.32.0` (`exit_code=0`, `hle_calls=1069`, `wall=722.66ms`).
- `generate -f sqlc_proj/sqlc.yaml`: generated PostgreSQL Go bindings `sqlc_proj/db/db.go` (`571` B), `sqlc_proj/db/models.go` (`181` B), and `sqlc_proj/db/query.sql.go` (`1,011` B) (`exit_code=0`, `hle_calls=2263`, `wall=6050.44ms`).

### 9. `open-policy-agent/opa` `v1.23.3` (Apache-2.0, Go)
- Imports: `51/51` (`hle=10`, `host=41`, `unresolved=0`).
- `version`: printed `Version: 1.23.3`, `Go Version: go1.27.5`, `Rego Version: v1`, `WebAssembly: available` (`exit_code=0`, `hle_calls=1149`, `wall=529.07ms`).
- `eval -d policy.rego -i opa_input.json --format raw data.authz`: printed `{"allow":true,"score":42}` (`exit_code=0`, `hle_calls=2013`, `wall=3718.97ms`).

### 10. `stern/stern` `v1.35.0` (Apache-2.0, Go)
- Imports: `48/48` (`hle=10`, `host=38`, `unresolved=0`, `179,180` relocs).
- `--version`: printed `version: 1.35.0` (`exit_code=0`, `hle_calls=688`, `wall=505.36ms`).
- `--help`: rendered complete CLI flag documentation (`exit_code=0`, `8689.3ms`).

## Follow-Up Findings Outside `win64_os_ext/`

1. **`bun.exe` `fs.writeFileSync` (`EBADFD` on creating a new file):** `bun.exe` reads existing files (`fs.readFileSync`, `bun run bun_test.js`) cleanly, while opening a non-existent file for write returns `EBADFD` (`errno: -77`). Investigating `NtCreateFile` creation dispositions in `crates/al-runtime/` is a good next step.
2. **`iwasm.exe` `fstat` on `.wasm` files:** `iwasm.exe` resolves all `374/374` imports cleanly and executes `2,858` HLE calls before failing with `fstat file math.wasm failed.` (`_fstat64` / handle metadata in `al-runtime`).
3. **`jsonnet.exe` disk file reads (`The handle is invalid.`):** Confirms the Entry #797 `gitleaks.exe` finding where `hle_get_console_mode` in `crates/al-runtime/src/linux64_exec.rs` reports console mode for regular disk files.
4. **`nvim.exe --headless` exit behavior:** LuaJIT executed `nvim_test.lua` and wrote `nvim_out.txt` cleanly, then remained in the libuv event loop instead of exiting immediately on `-l` or `vim.cmd("qa!")` under headless Linux execution.

## Official Archives, Binaries, and SHA-256 Hashes

All downloads and test outputs stayed strictly under `/tmp/al-batch22/` in WSL (never committed).

| Archive / File | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `iwasm-2.4.6-x86_64-windows-2022.zip` | 15,803,823 | `c0d4905b9a9215e773c1a9d31ba607f71f0596fe48565881c614147c62827c67` | `https://github.com/wasm-micro-runtime/wasm-micro-runtime/releases/download/WAMR-2.4.6/iwasm-2.4.6-x86_64-windows-2022.zip` (Apache-2.0) |
| `nvim-win64.zip` | 13,140,088 | `9d740f043722c2c400d36d8ca3fd2e56b8b4438c2dc52e4070111a91194537b8` | `https://github.com/neovim/neovim/releases/download/v0.13.0/nvim-win64.zip` (Apache-2.0) |
| `bun-windows-x64-baseline.zip` | 81,664,491 | `b6f2774ac46a886adfc51882b1246fb2bc7ea54eda23de045877c09c65990238` | `https://github.com/oven-sh/bun/releases/download/bun-v1.5.0/bun-windows-x64-baseline.zip` (MIT) |
| `nats-server-v2.15.4-windows-amd64.zip` | 7,756,661 | `77775b4a249eaceb3c582c3332cd8861ad0588fbdfaef07107cacb8ab601530e` | `https://github.com/nats-io/nats-server/releases/download/v2.15.4/nats-server-v2.15.4-windows-amd64.zip` (Apache-2.0) |
| `kustomize_v5.8.3_windows_amd64.zip` | 5,208,138 | `763c4040ff01435bfce39661072452ebdf1cf2808bb91f5708ab4420834fbd42` | `https://github.com/kubernetes-sigs/kustomize/releases/download/kustomize/v5.8.3/kustomize_v5.8.3_windows_amd64.zip` (Apache-2.0) |
| `cue_v0.18.1_windows_amd64.zip` | 10,610,860 | `90e90e51bdfdaa55922071b0df2ca40b9cef9f8b72d3e803c711b0b1368465e5` | `https://github.com/cue-lang/cue/releases/download/v0.18.1/cue_v0.18.1_windows_amd64.zip` (Apache-2.0) |
| `go-jsonnet_0.22.0_windows_amd64.tar.gz` | 7,255,534 | `277b83ddbe836a627dcde0655720aa42b02277fdf3a9cdaebeef2a53e98599b1` | `https://github.com/google/go-jsonnet/releases/download/v0.22.0/go-jsonnet_0.22.0_windows_amd64.tar.gz` (Apache-2.0) |
| `sqlc_1.32.0_windows_amd64.zip` | 20,605,226 | `18cd7fc354f8c46fd0a2d1c66c13747793237c3788984706394a2233696bfc57` | `https://github.com/sqlc-dev/sqlc/releases/download/v1.32.0/sqlc_1.32.0_windows_amd64.zip` (MIT) |
| `opa_windows_amd64.exe` | 65,368,064 | `1e437b6baad831479e3a87a269095cfd2886c1e0c2fe50b017137e25beee650e` | `https://github.com/open-policy-agent/opa/releases/download/v1.23.3/opa_windows_amd64.exe` (Apache-2.0) |
| `stern_1.35.0_windows_amd64.zip` | 15,220,366 | `eb2fba5caa9a0f8e4b58045de2ed1efa59d283770607f937aaf50d836bd285ac` | `https://github.com/stern/stern/releases/download/v1.35.0/stern_1.35.0_windows_amd64.zip` (Apache-2.0) |

### Key Extracted Binaries

- `bun.exe` (`162,563,160` B): `19c7f6a954e07af88d7bd7dbdbef6fc8f77a361a2dbd0d11d96f45cb45d0734e`
- `iwasm.exe` (`34,587,136` B): `f0d29fa1f91f06be9abf6379fd7998755929ad58a28b374167879be1504cce6a`
- `nvim.exe` (`7,354,880` B): `08ccb1138742cc9cfd973929b12a814bbcd719b9a31fe41c7013c03086cdcc0e`
- `lua51.dll` (`557,568` B): `43eeda35cdac1c00589e99b42702e5ad5ce65dc797d525d18f30f538316abc8a`
- `xxd.exe` (`23,040` B): `3f404f5ba57f6a03d1766b67f9161841c7ded7baeedab7c66017689e14727a11`
- `tee.exe` (`12,800` B): `b103b085143bff929d710f4b0aba0a8cd9913f625b5ee35f7e762074fce9fc3e`
- `nats-server.exe` (`20,089,856` B): `11285f3f7fb87ea91593cee2b03c047b6ac44da1605d4abcb076f30c380eec29`
- `kustomize.exe` (`13,882,880` B): `60bc423d3abc67ee86ae34d46715ef8affd7fd9b1fbba5c1fa4fd00e99dcaa36`
- `cue.exe` (`26,459,648` B): `35503f6991b6dfb1e7de6042f41d11a5089e1e98d7c1e25992e5fcbab8f794e3`
- `jsonnet.exe` (`6,696,960` B): `60298a4e5e5ea1cdb421092decc0fd9831a552e989b77ceb43308ab91ff26c8f`
- `sqlc.exe` (`60,332,544` B): `a1744175904bfb0f2d82e4e13f5fcfafa9f24fe7b032f2b39ca9bce76c5e5888`
- `opa.exe` (`65,368,064` B): `1e437b6baad831479e3a87a269095cfd2886c1e0c2fe50b017137e25beee650e`
- `stern.exe` (`51,087,360` B): `b006974852cad7605c11c5d6a1b1e0157aeda99e3089973dd8287710d739e71f`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --lib --tests -j 2 -- -D warnings`: passed (`0` code warnings).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch22 -- --test-threads=1`: passed (`8 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch22 -- --test-threads=1`: passed (`8 passed; 0 failed; 0 ignored; 0.07s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.04s`).
- Policy checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root D:\AnotherLayer-wt-806`: passed (`1665` files scanned).
  - `xtask devlog-check --root D:\AnotherLayer-wt-806`: passed (`48` progress/trace files validated).
