# Entry #718: M12 Prebuilt `Rerun 0.47`, `Alacritty v0.17.0`, and `SPIRV-Cross` on Linux plus `_fdtest`

**Date:** 2026-12-23
**Branch:** `entry718-m12-prebuilt-rerun-alacritty-spirvcross-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Live-tested three unmodified official prebuilt Windows x64 open-source executables (zero recompilation, zero new external crates, permissive licenses) under `al-run` on Linux WSL, and added the one missing CRT math export (`ucrtbase.dll!_fdtest` / `msvcrt.dll!_fdtest`) in `crates/al-hle/src/win64_os_ext/cli_batch23_ext.rs`:

- **`KhronosGroup/SPIRV-Cross` (`2021-01-15`, `9acb9ec`, `Apache-2.0`, C++ MSVC):** Adding `_fdtest` moved `spirv-cross.exe` from `87/88` to `88/88` Linux HLE imports (`unresolved=0`) and `spirv-cross-c-shared.dll` from `63/64` to `64/64` (`unresolved=0`). All 9 shader cross-compilations and reflection outputs succeeded (`exit_code=0`, `hle_errors=0`, `import_calls_stubbed=0`, `wx_violations=0`, `rows_lost=0`): `valid_scale.spv`, `valid_scale.opt.spv`, and `simple_vs.spv` converted cleanly to GLSL 450, HLSL SM 5.0, Metal MSL, and JSON reflection.
- **`alacritty/alacritty` (`v0.17.0`, `94e7c88`, `Apache-2.0`/`MIT`, Rust MSVC Win32/WGL GUI terminal):** Resolved `281/281` Linux HLE imports (`unresolved=0`) out of the box. `--version`, `--help`, and `migrate --help` exited `0` with `hle_errors=0`. Under live WSLg (`WAYLAND_DISPLAY=wayland-0`, `DISPLAY=:0`), launching with `-e /bin/sh --print-events` opened the Win32 window (`800x600`), initialized WGL over Mesa `llvmpipe` (`OpenGL 4.5 Core Profile`, `OpenGL 3.3 renderer`), initialized DirectWrite font metrics (`Cell size: 9 x 17`), spawned the Linux pseudoconsole (`35 x 88`), rendered frames (`RedrawRequested`, `Frame`), and kept pumping `winit` events (`4,545` log lines up to `7.41s`) until the 8s timeout. Default launch without `-e` rendered and initialized WGL (`445` `opengl32.dll` calls, `7,341` HLE calls, `hle_errors=0`, `4` intentional `gdi32.dll` pixel-format stubs), then exited cleanly with code `1` because the sandboxed ConPTY policy rejected `argv=["powershell"]`.
- **`rerun-io/rerun` (`0.47.0`, `MIT`/`Apache-2.0`, Rust MSVC, reused from `w107_692/`):** Resolved `572/572` Linux HLE imports (`unresolved=0`). `--version`, `rrd --help`, `rrd stats --help`, `rrd verify --help`, `rrd print --help`, `rrd compact --help`, and `analytics config` all exited `0` with `hle_errors=0`, `import_calls_stubbed=0`, `wx_violations=0`, and `rows_lost=0`. Re-testing the Entry `#692` crash probe with Entry `#697`'s `vulkan_3d.rs` overflow fix in place, both `AL_HEADLESS=1` (`--no-gpu`, 20s) and live WSLg (20s) started `re_relay_server`, logged the expected sandboxed `HICON` and DNS warnings, and ran the entire 20s window with zero `vulkan_3d.rs:622` panic.

## Official Binaries

All new downloads, fixtures, scripts, logs, traces, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w114_718/`. Existing `rerun.exe` and `.spv` fixtures were reused from `w107_692/`, `w110_701/`, and `w111_707/`.

- `Alacritty-v0.17.0-portable.exe` (`v0.17.0`, `6,003,200` B): `5ad70ddc5c2a2bfe84084a2c4c73558e9360914f035a902d7a69277be7249f1f`
  - `https://github.com/alacritty/alacritty/releases/download/v0.17.0/Alacritty-v0.17.0-portable.exe`
- `spirv-cross-vs2017-64bit-9acb9ec31f.tar.gz` (`2021-01-15`, `4,581,510` B): `f27bd8aeb36991c9e893d516dc680503ad66b2c548ba540c8b551afa0d230c03`
  - `https://github.com/KhronosGroup/SPIRV-Cross/releases/download/2021-01-15/spirv-cross-vs2017-64bit-9acb9ec31f.tar.gz`
- `rerun-cli-0.47.0-x86_64-pc-windows-msvc.exe` (`0.47.0`, `245,222,400` B, reused from `w107_692/apps/rerun/rerun.exe`): `91cbff04433249f207d692502c7e85dca68485829e2786d4c5c473e627629ad9`
  - `https://github.com/rerun-io/rerun/releases/download/0.47.0/rerun-cli-0.47.0-x86_64-pc-windows-msvc.exe`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `alacritty.exe` | `v0.17.0` | Apache-2.0 / MIT | `6,003,200` B | `5ad70ddc5c2a2bfe84084a2c4c73558e9360914f035a902d7a69277be7249f1f` | 6 sections, 161 reloc blocks / 14,686 entries, 264 B TLS (1 callback), 12,940 SEH, 960,634 insns, 281 imports (21 DLLs, `281/281`, `hle_stubbed=14`) |
| `spirv-cross.exe` | `2021-01-15` (`9acb9ec`) | Apache-2.0 | `1,808,384` B | `65059d072ddafcdcea6936169809dc915f8f7aa22da256a7dd3e1083c8879247` | 6 sections, 22 reloc blocks / 2,194 entries, 8 B TLS (0 callbacks), 2,505 SEH, 315,750 insns, 88 imports (10 DLLs, `88/88`, `hle_stubbed=0`) |
| `spirv-cross-c-shared.dll` | `2021-01-15` (`9acb9ec`) | Apache-2.0 | `1,761,280` B | `c81a8d50db61bd319992e2ed41a083b75d35d8d9530cdf212421bf7a65d592d1` | 6 sections, 16 reloc blocks / 1,378 entries, 8 B TLS (0 callbacks), 2,563 SEH, 316,927 insns, 64 imports (9 DLLs, `64/64`, `hle_stubbed=1`) |
| `rerun.exe` | `0.47.0` | MIT / Apache-2.0 | `245,222,400` B | `91cbff04433249f207d692502c7e85dca68485829e2786d4c5c473e627629ad9` | 5 sections, 3,275 reloc blocks / 342,450 entries, 2,268 B TLS (3 callbacks), 148,333 SEH, 35,725,753 insns, 572 imports (`572/572`, `hle_stubbed=27`) |

## HLE Change (`crates/al-hle/src/win64_os_ext/cli_batch23_ext.rs`)

Before the edit, static audit of both `spirv-cross.exe` (`87/88`) and `spirv-cross-c-shared.dll` (`63/64`) reported one missing export: `api-ms-win-crt-math-l1-1-0.dll!_fdtest`.

- Added `classify_float_msvc(x: f32) -> i16` and `hle_fdtest(px: *const f32) -> i16` next to the existing `_dtest` helper, returning MSVC `<math.h>` classification codes (`FP_ZERO`, `FP_NORMAL`, `FP_INFINITE`, `FP_NAN`, `FP_SUBNORMAL`) and guarding null/low guest pointers as `FP_NAN`.
- Wired `_fdtest` under both `ucrtbase.dll` and `msvcrt.dll` in `lookup_export` (and `classify_export` via `lookup_export`).
- Added unit tests covering null, `+0.0`, `-0.0`, normal, `+inf`, `-inf`, `NaN`, subnormal, and export lookup checks.

## Live Run Results

Executed with rebuilt `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on branch `entry718-m12-prebuilt-rerun-alacritty-spirvcross-and-hle-exports` (branched from `8976bc1`). Every completed trace reported `hle_errors=0`, `fault_count=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

### `KhronosGroup/SPIRV-Cross` (`2021-01-15`, C++ MSVC, Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `spirv-cross.exe --help` | `0` (`crt_exit`) | `343` / `0` | `0` | `224.94ms` | Printed full CLI usage |
| `spirv-cross.exe --version` | `1` (`crt_exit`) | `347` / `0` | `0` | `211.57ms` | Printed `Git commit: 9acb9ec Timestamp: 2021-01-15T12:57:05` and usage (`--version` is not a supported flag) |
| `valid_scale.spv --version 450` | `0` (`crt_exit`) | `2,459` / `0` | `0` | `248.91ms` | `315` B valid GLSL 450 compute shader |
| `valid_scale.opt.spv --version 450` | `0` (`crt_exit`) | `2,205` / `0` | `0` | `263.22ms` | `209` B valid folded GLSL 450 compute shader (`*= 2.0`) |
| `valid_scale.spv --hlsl --shader-model 50` | `0` (`crt_exit`) | `2,512` / `0` | `0` | `276.40ms` | `520` B valid HLSL SM 5.0 compute shader |
| `valid_scale.spv --msl` | `0` (`crt_exit`) | `3,243` / `0` | `0` | `268.93ms` | `371` B valid Metal compute shader |
| `valid_scale.spv --reflect` | `0` (`crt_exit`) | `973` / `0` | `0` | `271.92ms` | `1,008` B valid JSON (`entryPoints`, `ssbos`, `types`) |
| `simple_vs.spv --version 450` | `0` (`crt_exit`) | `3,248` / `0` | `0` | `251.93ms` | `752` B valid GLSL 450 vertex shader |
| `simple_vs.spv --hlsl --shader-model 50` | `0` (`crt_exit`) | `2,991` / `0` | `0` | `268.84ms` | `1,472` B valid HLSL SM 5.0 vertex shader |
| `simple_vs.spv --msl` | `0` (`crt_exit`) | `4,084` / `0` | `0` | `262.50ms` | `911` B valid Metal vertex shader |
| `simple_vs.spv --reflect` | `0` (`crt_exit`) | `1,127` / `0` | `0` | `233.44ms` | `1,544` B valid JSON (`entryPoints`, `inputs`, `outputs`, `types`, `ubos`) |

### `alacritty/alacritty` (`v0.17.0`, Rust MSVC Win32/WGL, Apache-2.0 / MIT)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `alacritty.exe --version` | `0` (`ExitProcess`) | `458` / `0` | `0` | `246.05ms` | `alacritty 0.17.0 (94e7c88)` |
| `alacritty.exe --help` | `0` (`ExitProcess`) | `1,578` / `0` | `0` | `255.70ms` | Printed full CLI usage |
| `alacritty.exe migrate --help` | `0` (`ExitProcess`) | `1,034` / `0` | `0` | `241.88ms` | Printed `migrate` subcommand usage |
| `alacritty.exe` (WSLg default) | `1` (`crt_exit`) | `7,341` / `0` | `0` | `559.33ms` | Created window (`800x600`), ran `445` `opengl32.dll` calls (`llvmpipe`), `4` stubbed `gdi32.dll` pixel-format calls; ConPTY rejected `argv=["powershell"]` |
| `alacritty.exe --print-events -e /bin/sh` (WSLg, `timeout 8`) | `124` (timeout) | live | `0` | `8s` | Opened window, initialized OpenGL 4.5 Core (`llvmpipe`) + DirectWrite (`9x17` cells) + ConPTY (`35x88`), emitted `RedrawRequested` / `Frame`, `4,545` lines to `7.41s` |

### `rerun-io/rerun` (`0.47.0`, Rust MSVC, MIT / Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `rerun.exe --version` | `0` (`crt_exit`) | `1,625` / `0` | `0` | `3,721.94ms` | `rerun-cli 0.47.0` (`av1 ffmpeg nasm`) |
| `rerun.exe rrd --help` | `0` (`ExitProcess`) | `169` / `0` | `0` | `3,733.97ms` | Printed all `rrd` subcommands |
| `rerun.exe rrd stats --help` | `0` (`ExitProcess`) | `159` / `0` | `0` | `3,447.03ms` | Printed `rrd stats` usage |
| `rerun.exe rrd verify --help` | `0` (`ExitProcess`) | `159` / `0` | `0` | `3,439.83ms` | Printed `rrd verify` usage |
| `rerun.exe rrd print --help` | `0` (`ExitProcess`) | `166` / `0` | `0` | `4,160.65ms` | Printed `rrd print` usage |
| `rerun.exe rrd compact --help` | `0` (`ExitProcess`) | `157` / `0` | `0` | `3,555.88ms` | Printed `rrd compact` usage |
| `rerun.exe analytics config` | `0` (`crt_exit`) | `2,479` / `0` | `0` | `4,772.65ms` | Printed sandboxed analytics JSON |
| `AL_HEADLESS=1 timeout 20 rerun.exe --no-gpu` | `124` (timeout) | live | `0` | `20s` | Started `re_relay_server` (`127.0.0.1:9876`, sandboxed `os error 50`), logged `HICON` + DNS warnings, zero `vulkan_3d.rs:622` panic |
| `timeout 20 rerun.exe` (WSLg) | `124` (timeout) | live | `0` | `20s` | Same startup past relay, `HICON`, and DNS warnings, zero `vulkan_3d.rs:622` panic |

## Fixture & Output SHA-256 Hashes

### Fixtures
- `fixtures/valid_scale.spv` (`852` B, reused from `w110_701/`): `944beef5e653c73149b35c0cbffce0b8a1d9515564ebb497f9297641c8de458b`
- `fixtures/valid_scale.opt.spv` (`672` B, reused from `w110_701/`): `431eed52a80be483a5ce12e2233bfac5e5bf12289aefd3a477a5431d96d32916`
- `fixtures/simple_vs.spv` (`1,536` B, reused from `w111_707/`): `333ab5ce2adb4e0b1bd0b10ffa51fb71e7499066bee91992c0139e35c69c102d`

### `SPIRV-Cross` Outputs
- `out/spirvcross/valid_scale.comp.glsl` (`315` B): `66949a2ef90c23b3905e642de98e1efbffa3b7571352bed816ed0a2141cf6f64`
- `out/spirvcross/valid_scale_opt.comp.glsl` (`209` B): `6e0ff71cefc799f0550ed76fdde4014a292b0dcf5f9c98e529739968c31eb6ce`
- `out/spirvcross/valid_scale.cs.hlsl` (`520` B): `2a692e433954808f17a168ac8376fb7509c7536ac5735685a89b0f27424a65ae`
- `out/spirvcross/valid_scale.comp.metal` (`371` B): `89276dbb239d81007f64406d7bf04e4d32e317ee631f9a7490e42c1c1025cb4e`
- `out/spirvcross/valid_scale.reflect.json` (`1,008` B): `b2c75e3c7b74ddd7d924af2a0f39a0510f35763ae79cdea537e5bd017881176b`
- `out/spirvcross/simple_vs.vert.glsl` (`752` B): `35f8c065acb4919bb7e9cc2c08089292a38cb3a501e2e70cd5b1097c21500179`
- `out/spirvcross/simple_vs.vs.hlsl` (`1,472` B): `30be1de23aac866dfb1d67b410da6baac64b1d52959d6e3196acb26da6f3b3af`
- `out/spirvcross/simple_vs.vert.metal` (`911` B): `1352a7fe61abc037968905e36a1ac72b6fdc4a20a4762da6b4d36601ddb17a6f`
- `out/spirvcross/simple_vs.reflect.json` (`1,544` B): `e5a8832f0c029f924a1fddd653db09421c4ae253944c0ec569ec90503b5fff48`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only; `1m 21s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings; `1m 25s`).
  - `cargo test -p al-hle -j 2 --lib -q`: passed (`1172 passed; 0 failed; 1 ignored; 12.80s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.05s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`9m 23s`).
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: run and verified after writing this entry.
