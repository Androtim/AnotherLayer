# Entry #802: M12 Batch 21 Real Win64 C++, C, and Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry802-m12-batch21-assimp-draco-basisu-lua-lazygit-win32`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified eleven official, unmodified, permissive-licensed Windows x64 open-source releases (kept strictly in `/tmp/al-batch21/` in WSL and never committed) covering established human-written C++, C, and Go software under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`libjxl/libjxl` `v0.13.0`** (BSD-3-Clause, C++ Clang static): `cjxl.exe`, `djxl.exe`, `jxlinfo.exe`, `butteraugli_main.exe`, `ssimulacra2.exe`
2. **`wren-lang/wren-cli` `0.4.0`** (MIT, C MSVC): `wren_cli.exe`
3. **`quickjs-ng/quickjs` `v0.19.0`** (MIT, C UCRT): `qjs-windows-x86_64.exe`
4. **`helm/helm` `v4.3.3`** (Apache-2.0, Go): `helm.exe`
5. **`kubernetes/kubectl` `v1.34.0`** (Apache-2.0, Go): `kubectl.exe`
6. **`itchyny/gojq` `v0.12.21`** (MIT, Go): `gojq.exe`
7. **`restic/restic` `v0.20.0`** (BSD-2-Clause, Go): `restic_0.20.0_windows_amd64.exe`
8. **`mvdan/sh` `v3.15.0`** (BSD-3-Clause, Go): `shfmt_v3.15.0_windows_amd64.exe`
9. **`wagoodman/dive` `v0.13.1`** (MIT, Go): `dive.exe`
10. **`nektos/act` `v0.2.99`** (MIT, Go): `act.exe`
11. **`FiloSottile/mkcert` `v1.4.4`** (BSD-3-Clause, Go): `mkcert-v1.4.4-windows-amd64.exe`

Notes on prior batches and candidate release assets:
- `KhronosGroup/KTX-Software` `v4.4.2`, `BinomialLLC/basis_universal` (`v2_50_final_snapshot`), `google/draco` (`1.5.9`), and `assimp/assimp` `v6.0.6` still do not attach standalone Windows x64 CLI `.exe` binaries on their latest GitHub releases (verified in batches 19 and 20). `libjxl/libjxl` `v0.13.0` (BSD-3-Clause C++ next-gen JPEG XL image codec) filled the C++ graphics/texture codec slot with seven standalone static tools audited at `unresolved=0` and five live-verified end to end.
- `lazygit` `0.68.0` was already verified in Entry #748, `tigerbeetle` `0.18.2` in Entry #733, `wabt` in Entry #673, `flac` in Entries #619/#685, and `lua` in Entry #654. All eleven suites above (except `quickjs-ng`, previously tested from an older source-built commit `664effe` in Entry #553 rather than the official `v0.19.0` release binary) are new to this compatibility sweep.

All verified executables resolved 100% of their static PE64 imports on Linux (`unresolved=0`) with zero missing exports, so no duplicate symbol names were added. Two real findings surfaced during live execution and the follow-up audit:

1. **Follow-up outside `win64_os_ext`-only scope (`wren_cli.exe` root-parent traversal):** Running `wren_cli.exe` on a script that imports a bare module name (such as `import "io" for File`, `import "meta" for Meta`, or `import "os" for Platform`) when no `wren_modules/` directory exists inside the mounted `D:\` tree triggered `EXCEPTION_ACCESS_VIOLATION` (`0xc0000005`) at `wren_cli.exe+0x3beb3` (`cmp byte ptr [rbx+rdx], 0` with `rdx == NULL`). Disassembly showed `findModulesDirectory()` walking up parent directories with `uv_fs_realpath(loop, &req, "D:\\..", NULL)` and passing `req.ptr` directly to `pathNew` without checking for error. On real Windows, `D:\..` clamps to `D:\`; in our sandbox, traversing above the mounted `D:\` root is blocked, so `uv_fs_realpath` fails and returns `NULL`. Confirming this directly:
   - Relative imports (`import "./helper" for Helper`) printed `123` and exited `0` without walking parent directories.
   - Scripts run from `D:\wren_sub\hello.wren` with `D:\wren_modules\` present (so `D:\wren_sub\..` stays inside the sandbox root) executed `fib`, `sum`, `File.create`, and `File.read` cleanly (`exit_code=0`).
   - Adding Windows-style drive-root clamping for `D:\..` in `al-loader` / `al-runtime` (while keeping host-escape rejection intact) is noted as a follow-up outside `win64_os_ext/`.
2. **Win32/NT prefix and UNC handling tightened in `crates/al-hle/src/win64_os_ext/human_cpp_batch21.rs`:**
   - `cli_batch3_ext::hle_path_is_network_path_w` (`shlwapi.dll!PathIsNetworkPathW`) previously detected only plain backslash `\\server\share` UNC paths and missed forward-slash `//server/share`, extended-length `\\?\UNC\...`, `//?/UNC/...`, `\\.\UNC\...`, `//./UNC/...`, `\??\UNC\...`, and `\DosDevices\UNC\...` network paths.
   - `uv_ext::strip_nt_or_dos_prefix` stripped only backslash `\??\`, `\\?\`, `\\.\`, and `\DosDevices\` prefixes (plus `unc\`), missing forward-slash `//?/`, `//./`, and `unc/` prefixes emitted by Go and cross-platform tools.
   - `alacritty_ext::nt_path_to_win32` matched only case-sensitive `\??\`, `\DosDevices\`, and `\Device\NamedPipe\`, leaving `//?/`, `\\?\`, and mixed-case NT prefixes unnormalized.

## Live-Verified Apps and Functional Outputs

All runs used `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu --guest-args "<args>"` from `/tmp/al-batch21/work` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `libjxl/libjxl` `v0.13.0` (BSD-3-Clause, C++ Clang static)
- Imports: `cjxl.exe` `103/103`, `djxl.exe` `103/103`, `jxlinfo.exe` `80/80`, `butteraugli_main.exe` `102/102`, `ssimulacra2.exe` `100/100` (also audited `texture_to_cube.exe` `102/102`, `tone_map.exe` `102/102`; all `unresolved=0`).
- `cjxl.exe --version`: printed `cjxl v0.13.0 5a7da83 [_AVX2_,SSE4,SSE2] {Clang 22.1.3}` (`exit_code=0`, `hle_calls=324`, `wall=364.66ms`).
- `cjxl.exe -d 1.0 -e 3 --num_threads=1 test.png lossy.jxl`: encoded `64x64` PNG to `lossy.jxl` (`499` B, `exit_code=0`, `hle_calls=4131`, `wall=213.15ms`).
- `cjxl.exe -d 0 -e 3 --num_threads=1 test.png lossless.jxl`: encoded lossless `lossless.jxl` (`4,482` B, `exit_code=0`, `hle_calls=8741`, `wall=202.41ms`).
- `jxlinfo.exe lossless.jxl`: reported `JPEG XL image, 64x64, (possibly) lossless, 8-bit RGB`, `Color space: RGB`, `White point: D65`, `Primaries: sRGB`, `Transfer function: sRGB`, `Rendering intent: Relative` (`exit_code=0`, `hle_calls=1118`, `wall=128.25ms`).
- `djxl.exe --num_threads=1 lossy.jxl dec_lossy.png`: decoded to `dec_lossy.png` (`5,697` B, `exit_code=0`, `hle_calls=2607`, `wall=170.01ms`).
- `djxl.exe --num_threads=1 lossless.jxl dec_lossless.ppm`: decoded to `dec_lossless.ppm` (`12,301` B, `exit_code=0`, `hle_calls=3594`, `wall=190.23ms`), matching `test.ppm` byte-for-byte (`12,301` B).
- `butteraugli_main.exe test.png dec_lossy.png`: computed perceptual distance `0.7587177157` (`3-norm: 0.417383`, `exit_code=0`, `hle_calls=2910`, `wall=210.42ms`).
- `ssimulacra2.exe test.png dec_lossy.png`: computed score `75.86917910` (`exit_code=0`, `hle_calls=1978`, `wall=195.14ms`).

### 2. `wren-lang/wren-cli` `0.4.0` (MIT, C MSVC)
- Imports: `wren_cli.exe` `247/247` across 7 DLLs (`hle=31`, `host=213`, `stub=3`, `unresolved=0`).
- `--version`: printed `wren 0.4.0` (`exit_code=0`, `hle_calls=58`, `wall=138.48ms`).
- `tiny.wren` (`System.print(42)`): printed `42` (`exit_code=0`, `hle_calls=10293`, `wall=201.10ms`).
- `t_fib.wren`: printed `fib(0..10)=[0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]` (`exit_code=0`).
- `t_mod.wren` (`import "./helper" for Helper`): printed `123` (`exit_code=0`).
- `hello.wren` (with `wren_modules/` present) and `wren_sub\hello.wren` (with `wren_modules/` in parent `D:\`): printed `fib(0..10)=[0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]`, `sum=143`, `wrote=wren-ok:6765` (`exit_code=0`, `hle_calls=18876`, `wall=2517.82ms`).

### 3. `quickjs-ng/quickjs` `v0.19.0` (MIT, C UCRT)
- Imports: `qjs-windows-x86_64.exe` `203/203` across 14 DLLs (`hle=16`, `host=184`, `stub=3`, `unresolved=0`).
- `--version`: printed `0.19.0` (`exit_code=0`, `hle_calls=158`, `wall=143.17ms`).
- `--std hello.js`: computed primes up to 100, wrote `qjs_out.json` via `std.open`, and read it back via `std.loadFile`, printing `primes_count=25 sum=1060` and `readback={"engine":"quickjs-ng","count":25,"last":97}` (`exit_code=0`, `hle_calls=395`, `wall=132.45ms`).

### 4. `helm/helm` `v4.3.3` (Apache-2.0, Go)
- Imports: `helm.exe` `50/50` (`hle=10`, `host=40`, `unresolved=0`, `66,817` SEH entries, `246,852` relocs).
- `version`: printed `version.BuildInfo{Version:"v4.3.3", GitCommit:"cd79a8946f4c14b5c153fe988f14d0b2fe32f11c", GitTreeState:"clean", GoVersion:"go1.27.4", KubeClientVersion:"v1.37"}` (`exit_code=0`, `hle_calls=2058`, `wall=695.22ms`).
- `lint mychart`: printed `1 chart(s) linted, 0 chart(s) failed` (`exit_code=0`, `hle_calls=2284`, `wall=695.73ms`).
- `template demo mychart`: rendered `ConfigMap` `demo-cfg` with `greeting: "hello-from-helm"` and `replicas: "3"` (`exit_code=0`, `hle_calls=1917`, `wall=716.68ms`).

### 5. `kubernetes/kubectl` `v1.34.0` (Apache-2.0, Go)
- Imports: `kubectl.exe` `48/48` (`hle=9`, `host=39`, `unresolved=0`, `69,179` SEH entries, `216,818` relocs).
- `version --client`: printed `Client Version: v1.34.0` and `Kustomize Version: v5.7.1` (`exit_code=0`, `hle_calls=1735`, `wall=588.99ms`).
- `config view`: emitted clean empty kubeconfig YAML (`exit_code=0`, `hle_calls=1670`, `wall=565.74ms`).

### 6. `itchyny/gojq` `v0.12.21` (MIT, Go)
- Imports: `gojq.exe` `47/47` (`hle=10`, `host=37`, `unresolved=0`).
- `--version`: printed `gojq 0.12.21 (rev: d12562d/go1.27.4)` (`exit_code=0`, `hle_calls=293`, `wall=151.93ms`).
- `-c ".apps | map(select(.score >= 97)) | sort_by(-.score) | map({name, lang, score})" apps.json`: printed `[{"lang":"C","name":"quickjs-ng","score":99},{"lang":"Go","name":"restic","score":99},{"lang":"C++","name":"libjxl","score":98},{"lang":"Go","name":"helm","score":97}]` (`exit_code=0`, `hle_calls=417`, `wall=158.01ms`).

### 7. `restic/restic` `v0.20.0` (BSD-2-Clause, Go)
- Imports: `restic_0.20.0_windows_amd64.exe` `48/48` (`hle=10`, `host=38`, `unresolved=0`, `37,135` SEH entries, `200,180` relocs).
- `version`: printed `restic 0.20.0 compiled with go1.27.4 on windows/amd64` (`exit_code=0`, `hle_calls=990`, `wall=379.03ms`).
- `-r restic_repo init`: initialized encrypted repository `f2ac768c1b` (`exit_code=0`, `hle_calls=3188`, `wall=3030.56ms`).
- `-r restic_repo backup restic_src`: saved snapshot `0e2ff84e` (`2 files, 64 B`, `exit_code=0`, `hle_calls=2362`, `wall=1246.08ms`).
- `-r restic_repo snapshots`: listed snapshot `0e2ff84e` (`D:\restic_src`, `64 B`, `exit_code=0`, `wall=1177.14ms`).
- `-r restic_repo restore latest --target restic_out`: restored `4 files/dirs (64 B)` (`exit_code=0`, `hle_calls=1851`, `wall=1232.60ms`), matching both `alpha.txt` (`38` B) and `sub/beta.json` (`26` B) byte-for-byte.

### 8. `mvdan/sh` `v3.15.0` (BSD-3-Clause, Go)
- Imports: `shfmt_v3.15.0_windows_amd64.exe` `47/47` (`hle=10`, `host=37`, `unresolved=0`).
- `--version`: printed `v3.15.0` (`exit_code=0`, `hle_calls=283`, `wall=136.50ms`).
- `-d messy.sh`: emitted unified diff normalizing whitespace and returning expected `exit_code=1` (`hle_calls=338`, `wall=135.46ms`).
- `-w messy.sh`: formatted `messy.sh` in place (`exit_code=0`, `hle_calls=366`, `wall=136.75ms`).

### 9. `wagoodman/dive` `v0.13.1` (MIT, Go)
- Imports: `dive.exe` `46/46` (`hle=9`, `host=37`, `unresolved=0`).
- `--version`: printed `dive 0.13.1` (`exit_code=0`, `hle_calls=505`, `wall=195.06ms`).

### 10. `nektos/act` `v0.2.99` (MIT, Go)
- Imports: `act.exe` `48/48` (`hle=10`, `host=38`, `unresolved=0`).
- `--version`: printed `act version 0.2.99` (`exit_code=0`, `hle_calls=920`, `wall=311.76ms`).
- `-W act_repo/.github/workflows/ci.yml --list`: parsed workflow YAML and listed stage `0`, job `build`, workflow `CI`, file `ci.yml`, event `push` (`exit_code=0`, `hle_calls=839`, `wall=351.10ms`).

### 11. `FiloSottile/mkcert` `v1.4.4` (BSD-3-Clause, Go)
- Imports: `mkcert-v1.4.4-windows-amd64.exe` `39/39` (`hle=9`, `host=30`, `unresolved=0`).
- `-version`: printed `v1.4.4` (`exit_code=0`, `hle_calls=464`, `wall=122.64ms`).
- `-CAROOT`: printed `C:\Users\AnotherLayer\AppData\Local\mkcert` (`exit_code=0`, `hle_calls=450`, `wall=118.61ms`).

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch21.rs` (new):**
   - Added `is_network_unc_path(&str) -> bool`, `strip_nt_or_dos_local_prefix(&str) -> &str`, and `normalize_nt_object_path(&str) -> String`.
   - Wired empty `classify_export` / `lookup_export` (zero duplicate export names).
   - Added 5 unit tests covering no-duplicate exports, all UNC spellings vs local/extended-local/pipe/bare/empty paths, case-insensitive and forward-slash NT/DOS prefix stripping (single-prefix rule), NT object path normalization, and integrated `cli_batch3_ext::hle_path_is_network_path_w` checks.
2. **`crates/al-hle/src/win64_os_ext/mod.rs`:** Registered `pub mod human_cpp_batch21;` and wired `classify_export` / `lookup_export` (+3 lines).
3. **`crates/al-hle/src/win64_os_ext/cli_batch3_ext.rs`:** Delegated `hle_path_is_network_path_w` (`shlwapi.dll!PathIsNetworkPathW`) to `human_cpp_batch21::is_network_unc_path`.
4. **`crates/al-hle/src/win64_os_ext/uv_ext.rs`:** Delegated `strip_nt_or_dos_prefix` to `human_cpp_batch21::strip_nt_or_dos_local_prefix`.
5. **`crates/al-hle/src/win64_os_ext/alacritty_ext.rs`:** Delegated `nt_path_to_win32` to `human_cpp_batch21::normalize_nt_object_path`.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test outputs stayed strictly in `/tmp/al-batch21/` in WSL (never committed).

| Archive / File | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `jxl-x64-windows-static.zip` | 40,648,942 | `e394519c05ea9e5b83947f89b40afbf1ea7c631a608406c5de945a4c5bdcdcb7` | `https://github.com/libjxl/libjxl/releases/download/v0.13.0/jxl-x64-windows-static.zip` (BSD-3-Clause) |
| `wren-cli-windows-0.4.0.zip` | 383,392 | `4ad884d0b319aea9ed663c6c10d562d348ebfedd03c90384aa19cab24d61934d` | `https://github.com/wren-lang/wren-cli/releases/download/0.4.0/wren-cli-windows-0.4.0.zip` (MIT) |
| `qjs-windows-x86_64.exe` | 1,979,896 | `b1315b129faab4fd7fa466946289f33446917476e86cbb5ad523124318e6628c` | `https://github.com/quickjs-ng/quickjs/releases/download/v0.19.0/qjs-windows-x86_64.exe` (MIT) |
| `helm-v4.3.3-windows-amd64.zip` | 20,873,210 | `ba71dfd72058f833fdbda342c8679afe934e5685b453c8adb5eea32ed56b8d18` | `https://get.helm.sh/helm-v4.3.3-windows-amd64.zip` (Apache-2.0) |
| `kubectl.exe` | 62,135,296 | `856b6a92556452e249db940e7fdb8d8f8f622805d25f67de09a4d4d2da6f6132` | `https://dl.k8s.io/release/v1.34.0/bin/windows/amd64/kubectl.exe` (Apache-2.0) |
| `gojq_v0.12.21_windows_amd64.zip` | 2,698,534 | `14526e40c8f35bef513b314c5c48caef855dd968ca835c768e1bbdfb21d7a305` | `https://github.com/itchyny/gojq/releases/download/v0.12.21/gojq_v0.12.21_windows_amd64.zip` (MIT) |
| `restic_0.20.0_windows_amd64.zip` | 13,944,434 | `bba9061c3dce081701ab353ec8cb73a78be73b71a538aad560f2d1067602b7fe` | `https://github.com/restic/restic/releases/download/v0.20.0/restic_0.20.0_windows_amd64.zip` (BSD-2-Clause) |
| `shfmt_v3.15.0_windows_amd64.exe` | 3,917,824 | `78a8d36b2e43fb791f47e34a8185f0252da0111dba89f86bc66482d0815859a5` | `https://github.com/mvdan/sh/releases/download/v3.15.0/shfmt_v3.15.0_windows_amd64.exe` (BSD-3-Clause) |
| `dive_0.13.1_windows_amd64.zip` | 4,130,206 | `3e764ff28c7b89f4da679deac80483249fbbae3a1d512c103d54609eec09086a` | `https://github.com/wagoodman/dive/releases/download/v0.13.1/dive_0.13.1_windows_amd64.zip` (MIT) |
| `nektos_act_Windows_x86_64.zip` | 8,704,367 | `f65de87205f8a45bf73d8fc63819cab65f60195f1e815a4c472e944af723d6a6` | `https://github.com/nektos/act/releases/download/v0.2.99/act_Windows_x86_64.zip` (MIT) |
| `mkcert-v1.4.4-windows-amd64.exe` | 4,896,256 | `d2660b50a9ed59eada480750561c96abc2ed4c9a38c6a24d93e30e0977631398` | `https://github.com/FiloSottile/mkcert/releases/download/v1.4.4/mkcert-v1.4.4-windows-amd64.exe` (BSD-3-Clause) |

### Key Extracted Binaries and Verified Outputs

- `cjxl.exe` (`5,347,840` B): `20b49ec4a017e0ad02f44606aed488dc5f98a996ff3cbbd23ab8032fae748d97`
- `djxl.exe` (`4,199,936` B): `81795e834bad0c17db5d707fde1f72520834b36788ea46b54269f3469bc85a5c`
- `jxlinfo.exe` (`1,832,960` B): `f9383395034cfa5ef6465cf00aa3f57ee33955d1ae3b7dd40c1c11c223aa4662`
- `butteraugli_main.exe` (`4,653,568` B): `29f2f121148ac205097e25756d6181c082662770b610e2779279ce07cf20261c`
- `ssimulacra2.exe` (`4,621,824` B): `6992794debd26006dfd38b5a1d55e8b540da445d56113ad377b6443f7c97db20`
- `wren_cli.exe` (`849,920` B): `cb6cc87cd941118a714b2fdc9f45dcec27897184c51f8e76c617c2bd789eee7f`
- `helm.exe` (`67,892,224` B): `940579ceb8363bcd3baac5514f30a708ee3abe3fb0d3d7ce66894d50dac58043`
- `gojq.exe` (`6,281,728` B): `0ce7d4a980d98ba34d3d0a45de69a205e4704407479831a83edf639985e5cb68`
- `restic_0.20.0_windows_amd64.exe` (`40,002,560` B): `2683eb2b061f11568b9132ac0242f183ba4b3a0ed7630f1186a57e889c82a0e2`
- `dive.exe` (`10,197,504` B): `ec694f82a804d7862f7b81826c96ff7d71a5c474ab0cc7b61497635cb1d9ab9d`
- `act.exe` (`22,604,800` B): `e1d839e9636fd18020a9bd387d5627f0eeb9ad6e32cf4942781e3d2e8dc84d89`
- `work/lossy.jxl` (`499` B): `1e9e886d4a2f729c46095082eb8fafaa09eba2cd68d3d08d59bd45702a0fc876`
- `work/lossless.jxl` (`4,482` B): `4aef4446ce11651f4a819f04f89dd2eec9aa678344ab10d826ddbdb20b73a279`
- `work/dec_lossy.png` (`5,697` B): `54d7ce9341fd4762a6b1a0ad8a9f740514a9402d88513b39b89a4a41e3e59e10`
- `work/dec_lossless.ppm` (`12,301` B): `fe91ef3fd1b0e6bc67d33e6d56c27ee4122cea5b548f71f79639b0850aac1e65`

## Verification

- `cargo fmt --all` formatted `human_cpp_batch21.rs`; `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --lib --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch21 -- --test-threads=1`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle -j 2 --lib cli_batch3_ext::tests -- --test-threads=1`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle -j 2 --lib alacritty_ext::tests -- --test-threads=1`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle -j 2 --lib uv_ext::tests -- --test-threads=1`: passed (`9 passed; 0 failed; 0 ignored; 0.05s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch21 -- --test-threads=1`: passed (`5 passed; 0 failed; 0 ignored; 0.24s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.03s`).
- Policy checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root D:\AnotherLayer-wt-802`: passed (`1663` files scanned).
  - `xtask devlog-check --root D:\AnotherLayer-wt-802`: passed (`48` progress/trace files validated).
