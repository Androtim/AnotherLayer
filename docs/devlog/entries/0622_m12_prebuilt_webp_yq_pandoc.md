# Entry #622: M12 Official Prebuilt Win64 Multi-Runtime Binaries (`cwebp`/`dwebp`, `yq`, `pandoc`)

**Date:** 2026-12-22
**Branch:** `entry622-m12-prebuilt-webp-yq-pandoc`
**Milestone:** M12 (App Compatibility)

## Summary

Wave 90 tested official unmodified Windows x86_64 release binaries from three completely different compiler and runtime stacks directly under `al-run --exec` on Linux with zero recompilation: Google `libwebp` (`cwebp.exe` and `dwebp.exe`, C MSVC), `yq.exe` (Go), and `pandoc.exe` (Haskell GHC Runtime System plus C libraries). All downloads, fixtures, images, YAML files, logs, and trace JSON files stayed under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w90_622/`.

| Tool | Release | Runtime / Compiler | License | Binary Size | SHA-256 | PE64 Stats |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cwebp.exe` | `1.6.0` Win64 | C (MSVC) | BSD-3-Clause | `753,664` B | `6a2f5cb5dce71366353ab1d9caf9c636e039f25703acfce1c148eed346f2f72a` | 7 sections, 14 reloc blocks (880 entries), 0 TLS callbacks, 2,182 SEH entries, 98 imports (`unresolved=0`) |
| `dwebp.exe` | `1.6.0` Win64 | C (MSVC) | BSD-3-Clause | `512,512` B | `17c1488bf84b7834e9aa908bb40afd0be2e55d57567d210e96336c56bb6ae993` | 7 sections, 12 reloc blocks (864 entries), 0 TLS callbacks, 1,452 SEH entries, 100 imports (`unresolved=0`) |
| `yq.exe` | `v4.55.1` Win64 | Go | MIT | `16,006,656` B | `a9d709afb70d6ac5dc1a4e710560158c856b62041ca2759aa7fdb2b1f8929878` | 8 sections, 348 reloc blocks (58,858 entries), 0 TLS callbacks, 12,506 SEH entries, 48 imports (`unresolved=0`) |
| `pandoc.exe` | `3.15` Win64 | Haskell GHC RTS + C | GPL-2.0+ | `250,831,624` B | `9cc4872a05c76f20584b8cf57ddda21e4b4ee472e7a03c6bcfa314ad0f4f8025` | 18 sections, 4,188 reloc blocks (1,317,706 entries), 2 TLS callbacks (16 B template), 3,118 `.pdata` entries, 516 imports across 24 DLLs |

## Key Fixes Landed (`crates/al-hle/src/win64_os_ext/`)

Zero external crates were added and no files outside `crates/al-hle/src/win64_os_ext/` and this devlog were modified.

1. **VFS-backed streaming COM `IStream` (`SHCreateStreamOnFileW`, `SHCreateStreamOnFileA`, `SHCreateStreamOnFileEx`):**
   - Initially, `cwebp.exe` failed on both PNG and PPM inputs with `SHCreateStreamOnFile(...) failed 80004001` (`E_NOTIMPL`) because `cli_batch23_ext.rs` and `gui_apps_batch2.rs` returned `E_NOTIMPL` even though `windowscodecs.dll` (`CLSID_WICImagingFactory`) was already ready.
   - Added a pure-Rust, streaming `IStream` backed by `std::fs::File` strictly resolved through `VfsRouter::resolve_guest_path` (rejecting `..` traversal, UNC prefixes, and unmounted paths) in the new `crates/al-hle/src/win64_os_ext/human_cpp_batch7.rs`, with all 14 vtable methods (`QueryInterface` for `IUnknown`/`ISequentialStream`/`IStream`, `AddRef`, `Release`, `Read`, `Write`, `Seek`, `SetSize`, `CopyTo`, `Commit`, `Revert`, `LockRegion`, `UnlockRegion`, `Stat` with `CoTaskMemAlloc` name support, and `Clone`).
   - Added `ShellSandboxState::attached_vfs` in `shell32.rs` and delegated `cli_batch23_ext.rs` (`SHCreateStreamOnFileW`) and `gui_apps_batch2.rs` (`SHCreateStreamOnFileEx`) to the shared implementation.
2. **17 missing `pandoc.exe` imports implemented in `human_cpp_batch7.rs` (wired in `mod.rs`):**
   - Cross-checking all 516 static imports from `pandoc.exe` across 24 DLLs against `al-hle` and `al-runtime` found 499 already present and 17 missing:
     - `rpcrt4.dll`: `UuidToStringW` (RFC 4122 lowercase format) and `RpcStringFreeW`.
     - `ucrtbase.dll` / `msvcrt.dll`: `_ctime64` (thread-local 26-byte UTC formatter using Howard Hinnant's calendar conversion) and `_creat` (safe `-1` error return because the CRT fd table lives in `al-runtime`).
     - `advapi32.dll`: `RegQueryValueW`, `RegReplaceKeyW`, `RegRestoreKeyW`, `RegUnLoadKeyW` (sandboxed boundary, zero host registry access).
     - `kernel32.dll` / `kernelbase.dll`: `DefineDosDeviceW`, `DeleteTimerQueueEx`, `SetFileApisToANSI`, `SetHandleCount`, `SetSystemTimeAdjustment`, `SetVolumeLabelW`, `VirtualAllocExNuma` (returns `NULL` with `ERROR_NOT_SUPPORTED` so callers fall back to `VirtualAlloc`), `WriteConsoleInputA`.
     - `user32.dll`: `ExitWindowsEx`.
   - Made `godot_kernel32_final::set_last_error` `pub(crate)` so `human_cpp_batch7.rs` reuses the existing LastError hook cleanly.

## Workload Results

### 1. Google `libwebp` `1.6.0` (`cwebp.exe` + `dwebp.exe`)

Deterministic input: `test_pattern.png` (`320x240` RGB, `53,973` B, SHA-256 `1b78316c369f349730af237402740cd894af0ddd15c6753665138adbca65dd2f`, raw RGB SHA-256 `1228b2a4dc19b9431529f4b81527aaa79a71f6f8cc15457822d5bb1318f418c3`) containing 8 color bars, a diagonal gradient, two concentric circles, a checkerboard band, and a grayscale ramp.

| Command | Result | Details |
| :--- | :--- | :--- |
| `cwebp.exe -version` | PASS (`exit_code=0`) | Printed `1.6.0` and `libsharpyuv: 0.4.2`; `68` HLE calls, `400.84ms` |
| `dwebp.exe -version` | PASS (`exit_code=0`) | Printed `1.6.0`; `68` HLE calls, `239.43ms` |
| `cwebp.exe -lossless D:\test_pattern.png -o D:\out_lossless.webp` | PASS (`exit_code=0`) | `1,522` B (`0.16 bpp`, SHA-256 `db19c9c69e8324488431db448fdd3b0bb1a459a4cd5a5e26fd9e96f9079b86b3`); `362` HLE calls, `325.71ms`, `hle_errors=0`, `live_com_leaked=0` |
| `cwebp.exe -q 85 D:\test_pattern.png -o D:\out_lossy.webp` | PASS (`exit_code=0`) | `4,638` B (`0.48 bpp`, `48.22 dB` YUV PSNR reported by `cwebp`, SHA-256 `0a731b7f6c9de7f692083b7b26a626acf382c5049cdbfa877cc36f7aa2facba0`); `124` HLE calls, `267.47ms` |
| `dwebp.exe D:\out_lossless.webp -o D:\dec_lossless.png` | PASS (`exit_code=0`) | `230,723` B (SHA-256 `98086367be63dea538291a8af263a51bc5a0d14c8b1c3f9fcdb7e5186a93bea5`); raw RGB SHA-256 `1228b2a4dc19b9431529f4b81527aaa79a71f6f8cc15457822d5bb1318f418c3` (`diff_bytes=0/230400`, `max_diff=0`, `psnr=inf dB`); `166` HLE calls, `289.89ms` |
| `dwebp.exe D:\out_lossy.webp -o D:\dec_lossy.png` | PASS (`exit_code=0`) | `230,723` B (SHA-256 `aa7446d80dbbc932ef56ab7db65619a557d0fd91ac0eae7842f49a08158894ba`); RGB PSNR `33.60 dB` (`max_diff=97` on sharp synthetic edges); `91` HLE calls, `297.47ms` |

Visual inspection of the side-by-side comparison image (`comparison_webp.png`: original, lossless WebP round-trip, and lossy `q=85` WebP round-trip) confirmed sharp color bars, smooth diagonal gradients, clean concentric circles, intact checkerboard geometry, and zero channel swaps or stride artifacts. Both `cwebp.exe` (PNG decode via WIC) and `dwebp.exe` (PNG encode via WIC) ran end-to-end through our new `SHCreateStreamOnFileW` implementation with `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

### 2. `yq.exe` (`v4.55.1` Win64, Go)

All operations succeeded out of the box with zero code changes needed for the Go runtime (`wx_violations=0`, `hle_errors=0`, `rows_lost=0`, `live_com_leaked=0`):

| Command | Result | Details |
| :--- | :--- | :--- |
| `--version` | PASS (`exit_code=0`) | Printed `yq (https://github.com/mikefarah/yq/) version v4.55.1`; `566` HLE calls, `410.18ms` |
| `-o=json eval-all D:\config.yaml` | PASS (`exit_code=0`) | Converted both YAML documents to valid JSON; `615` HLE calls, `393.62ms` |
| `-o=xml eval-all D:\config.yaml` | PASS (`exit_code=0`) | Converted both YAML documents and comments to valid XML; `555` HLE calls, `389.19ms` |
| `-o=toml select(di==0) D:\config.yaml` | PASS (`exit_code=0`) | Emitted valid TOML tables and array-of-tables; `607` HLE calls, `394.53ms` |
| `"select(di==0) \| .items[] \| select(.active == true) \| .id" D:\config.yaml` | PASS (`exit_code=0`) | Filtered active entries (`alpha`, `gamma`); `611` HLE calls, `465.13ms` |
| `eval-all "select(fileIndex == 0) * select(fileIndex == 1)" D:\config.yaml D:\overlay.yaml` | PASS (`exit_code=0`) | Merged `server.port: 9090`, `server.tls: true`, and `extra.owner: qa-lab` across both documents; `652` HLE calls, `524.56ms` |
| `-i .service.replicas=5 D:\inplace_test.yaml` | PASS (`exit_code=0`) | Verified on-disk YAML updated from `replicas: 2` to `replicas: 5`; `583` HLE calls, `463.27ms` |

### 3. `pandoc.exe` (`3.15` Win64, Haskell GHC RTS) - Real Loader Blocker Documented

Running `al-run --exec pandoc.exe --inspect-only` hit a real loader safety limit outside our allowed files (left untouched due to strict file disjointness):

```text
[exec --inspect-only] FAIL: [parse error: pe64::reloc] base relocation table exceeded 1048576 entry safety limit
```

Exact root cause:

- `crates/al-loader/src/reloc.rs:11` defines `const MAX_RELOC_ENTRIES: usize = 1_048_576;`, enforced at `reloc.rs:176-181`.
- Parsing `pandoc.exe` directly shows a valid PE32+ base relocation directory at `RVA 0x0ad41000` (`2,668,916` bytes) containing **4,188** blocks (well under `MAX_RELOC_BLOCKS = 65_536`) and **1,317,706** entries (`1,315,988` `IMAGE_REL_BASED_DIR64` + `1,718` `IMAGE_REL_BASED_ABSOLUTE`).
- Follow-up for an `al-loader` pass: raise `MAX_RELOC_ENTRIES` (for example to `4_194_304`) so large native/GHC/LLVM/Rust Win64 binaries load cleanly. With the 17 imports added in `human_cpp_batch7.rs`, `pandoc.exe` now has 516/516 static imports accounted for in `al-hle` and `al-runtime`.

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS
  - `cargo test -p al-hle --lib -q`: PASS (`1064 passed; 0 failed; 1 ignored` in `11.70s`)
  - `cargo run -p xtask -- policy`: PASS (`1210` files scanned)
  - `cargo run -p xtask -- devlog-check`: PASS (`48` progress/trace files validated)
