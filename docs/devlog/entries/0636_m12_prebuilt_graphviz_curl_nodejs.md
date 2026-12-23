# Entry #636: M12 Official Prebuilt Graphviz `dot.exe`, `curl.exe`, and Node.js `node.exe`

**Date:** 2026-12-23
**Branch:** `entry636-m12-prebuilt-graphviz-curl-nodejs`
**Milestone:** M12 (App Compatibility)

## Summary

This entry tests three unmodified official prebuilt Windows x86_64 C/C++ releases directly under `al-run --exec --no-gpu` on Linux WSL with zero recompilation: Graphviz 16.1.3 (`dot.exe`), official `curl.exe` 8.24.0 (`curl.se/windows`), and Node.js LTS v22.24.0 (`node.exe`, V8 + libuv + OpenSSL).

All three binaries executed real workloads cleanly and exited with code `0`, `0` HLE errors, and `0` W^X violations:
- **`curl.exe` 8.24.0:** `handled=278/278` static imports; `--version`, `--help`, and sandboxed `file:///curl_input.txt` / `file:///./curl_input.txt` fetches all exited `0` with byte-identical output (`188` bytes, matching SHA-256).
- **`node.exe` v22.24.0 (`87.4 MiB`):** `handled=416/416` static imports; `-v`, `--v8-options`, `--jitless -e console.log(6*7)`, and a multi-module script (`JSON`, `crypto.createHash('sha256')`, `zlib`, `fs.writeFileSync`/`readFileSync`) all exited `0` with host-matching SHA-256.
- **`dot.exe` 16.1.3:** `-V` exited `0`, and multi-cluster directed graph layout/rendering exited `0` across `-Tsvg` (`17,417` bytes), `-Tjson` (`51,700` bytes), and `-Tps` (`31,329` bytes) with zero edge crossings. Direct `-Tpng` was blocked by a resolver misclassification outside `win64_os_ext/` documented below; the Graphviz-generated `sample.svg` was rasterized to PNG via headless Chrome and visually inspected.

One focused HLE fix was added inside `crates/al-hle/src/win64_os_ext/` (`msimg32.dll!GradientFill`). Zero external crates were added, and no files outside `crates/al-hle/src/win64_os_ext/` and this devlog entry were touched.

## HLE Fix (`crates/al-hle/src/win64_os_ext/`)

1. **`gui_apps_batch15.rs` and `mod.rs` (`msimg32.dll!GradientFill`):**
   - Inspecting Graphviz's `cairo-2.dll` revealed `MSIMG32.dll` had `1/2` unresolved imports (`GradientFill`). The identical Win32 entrypoint already existed as `gdi32.dll!GdiGradientFill` (`hle_gdi_gradient_fill`) in `gui_apps_batch15.rs`.
   - Mapped `("msimg32.dll", "GradientFill")` to `hle_gdi_gradient_fill`, wired `gui_apps_batch15::lookup_export` into the `"msimg32.dll"` match arm in `mod.rs`, and added `("msimg32.dll", "GradientFill")` to `entry358_lookup_covers_all_batch15_exports`.
   - After rebuild, `cairo-2.dll` reports `MSIMG32.dll total=2 hle=0 host=2 stub=0 unresolved=0`.

## Official Prebuilt Binaries Tested

All downloads, logs, and outputs were stored strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w93_636/`.

| Binary | License | Source Archive (SHA-256) | Size (bytes) | Binary SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| `dot.exe` (Graphviz 16.1.3) | EPL-2.0 | `windows_10_cmake_Release_Graphviz-16.1.3-win64.zip` (`8713d2d0f192...`) | `10,752` | `ad5364041d54c4179bcdec2e6fe90f291969c3f410f80dd36d0cecee53d0feae` |
| `curl.exe` 8.24.0_4 | MIT/curl | `curl-8.24.0_4-win64-mingw.zip` (`0dde57adcdb8...`) | `4,020,840` | `94518d74a32d9dd0254dfed9f1daa18b5868ff524994c57bef135b754fd0ecde` |
| `node.exe` v22.24.0 LTS | MIT | `node-v22.24.0-win-x64.zip` (`4263b6f719b2...`, matches official `SHASUMS256.txt`) | `87,428,936` | `f691be7921d1e32d13307f3ed4ef16958d2ea36b69586c5a51043cbd220ca825` |

## Live Run Results (`al-run --exec --no-gpu`)

### 1. Graphviz 16.1.3 (`dot.exe`)

- `--inspect-only`: `handled=43/55 unresolved=12` (the `12` are Graphviz's sibling DLLs `gvc.dll` and `cgraph.dll`, loaded dynamically from `bin/`).
- `-V`: printed `dot - graphviz version 16.1.3 (20261206.1658)`, **`exit_code=0`** (`hle_calls=59`, `hle_errors=0`, `dyn_load=7`, `wx_violations=0`, `wall=466.38ms`).
- `-c`: **`exit_code=0`** (`hle_calls=61`, `hle_errors=0`, `dyn_load=7`, `wall=299.42ms`).
- Multi-cluster directed graph (`sample.dot`, 4 clusters, 13 nodes, 14 edges) with LF-normalized `config8` and `GVBINDIR=.`:
  - `-Tsvg -o sample.svg sample.dot`: **`exit_code=0`**, valid `17,417`-byte SVG (`817pt x 380pt`, `0` crossings, `hle_calls=14005`, `hle_errors=0`, `dyn_load=18`, `dyn_proc=2`, `wx_violations=0`, `wall=2593.27ms`). Rasterized to `w93_636/out/sample_svg_preview.png` (`95,916` bytes) via headless Chrome and visually inspected: all 4 colored rounded clusters, curved Bezier edges, arrowheads, labels, and title rendered cleanly.
  - `-Tjson -o sample.json sample.dot`: **`exit_code=0`**, `51,700` bytes (`hle_calls=20571`, `hle_errors=0`, `dyn_load=18`, `wall=3502.74ms`).
  - `-Tps -o sample.ps sample.dot`: **`exit_code=0`**, `31,329` bytes (`hle_calls=21267`, `hle_errors=0`, `dyn_load=18`, `wall=1439.53ms`).
- Exact follow-ups outside `win64_os_ext/` (left untouched per file scope):
  1. **`dot.exe -Tpng` blocked by `crates/al-hle/src/resolver.rs:720`:** The rule `module_stem.starts_with("pix")` (intended for Microsoft PIX event runtime DLLs) misclassifies `pixman-1-0.dll` as `HleStubbed`, stubbing all `51` `pixman-1-0.dll` imports of `cairo-2.dll`. Because both `gvplugin_pango.dll` and `gvplugin_gd.dll` depend on `cairo-2.dll`, neither plugin loads even though `pixman-1-0.dll` itself passes `--inspect-only` with `47/47` imports handled.
  2. **`gvplugin_gdiplus.dll` fallback PNG plugin:** Reports `13` unresolved imports in `gdiplus.dll` (`GdipBitmapSetResolution`, `GdipCreateFontFromLogfontA`, `GdipDrawImageRect`, `GdipGetCellAscent`, `GdipGetEmHeight`, `GdipGetFamily`, `GdipGetFontHeight`, `GdipGetFontStyle`, `GdipGetImageEncoders`, `GdipGetImageEncodersSize`, `GdipRecordMetafile`, plus `GdipRecordMetafileStream` / `GdipSaveImageToStream`) and `GDI32.dll!EnumFontFamiliesExA`.
  3. **Stock CRLF `config8` parsing:** Graphviz ships `config8` with CRLF line endings; `al-runtime`'s `crt_hook_fopen_path` / `crt_hook_stream_read_byte` does not perform Windows text-mode `\r\n` to `\n` translation, causing `Error: config error: \n \n not found` until `config8` is converted to LF (original `config8` was restored from `config8.orig` after each test).

### 2. Official `curl.exe` 8.24.0

- `--inspect-only`: `handled=278/278 unresolved=0` (`hle_intercepted=31`, `host_forwarded=229`, `hle_stubbed=18` in `WLDAP32.dll`, `11,072` relocs, `106` SEH entries).
- `--version`: printed `curl 8.24.0 (x86_64-w64-mingw32) libcurl/8.24.0 LibreSSL/4.4.1 zlib/1.3.1.zlib-ng brotli/1.2.1 zstd/1.6.0`, **`exit_code=0`** (`hle_calls=1708`, `hle_errors=0`, `wx_violations=0`, `wall=260.70ms`).
- `--help`: printed full option summary and categories, **`exit_code=0`** (`hle_calls=1710`, `hle_errors=0`, `wx_violations=0`, `wall=205.16ms`).
- Sandboxed `file:///` fetch verification:
  - Host path `file:///mnt/d/.../curl_input.txt`: cleanly rejected by sandbox (`exit_code=37`, `Could not open file`).
  - Relative `file:///curl_input.txt` -> `curl_fetched2.txt`: **`exit_code=0`** (`188` bytes, `hle_calls=1987`, `hle_errors=0`, `wall=272.91ms`).
  - Relative `file:///./curl_input.txt` -> `curl_fetched3.txt`: **`exit_code=0`** (`188` bytes, `hle_calls=1991`, `hle_errors=0`, `wall=264.63ms`).
  - Exact byte match verified via `cmp -l` and `sha256sum`: all three files share SHA-256 `f62381ff184920deb169d006cf28a2fa829d7e811b12f430aa761a84b9d99c24`.

### 3. Node.js LTS v22.24.0 (`node.exe`)

- `--inspect-only`: `handled=416/416 unresolved=0` (`hle_intercepted=49`, `host_forwarded=352`, `hle_stubbed=15`, `83,064` relocs, `608` B TLS with `2` callbacks, `114,756` `.pdata` functions, `7,502,086` decoded instructions, `0` AMD-only rewrites).
- `-v`: printed `v22.24.0`, **`exit_code=0`** (`hle_calls=9823`, `hle_errors=0`, `dyn_load=10`, `dyn_proc=32`, `wx_violations=0`, `wall=734.90ms`).
- `--v8-options`: printed full V8 CPU feature detection (`SSE3/SSSE3/SSE4_1/SSE4_2/SAHF/AVX/AVX2/FMA3/BMI1/BMI2/LZCNT/POPCNT=1`) and options, **`exit_code=0`**.
- `--jitless -e console.log(6*7)`: printed `42`, **`exit_code=0`** (`hle_calls=48843`, `hle_errors=0`, `dyn_load=10`, `dyn_proc=35`, `wx_violations=0`, `wall=798.50ms`).
- `--jitless test_node.js` (`JSON`, `crypto.createHash('sha256')`, `zlib.deflateSync`/`inflateSync`, `fs.writeFileSync`/`readFileSync`):
  - Printed `NODE_VERSION=v22.24.0`, `JSON_OK`, `SHA256=017cbb8c98d87bf4e55f46a5b0dc7ab5ad5a3face40e9e2f6718ad96e58bcb8d` (matches Linux host `printf 'anotherlayer-entry-636' | sha256sum`), `ZLIB_OK=76->69`, `FS_OK=102`, `ALL_NODE_CHECKS_PASSED`.
  - **`exit_code=0`**, `hle_calls=59495`, `hle_errors=0`, `dyn_load=10`, `dyn_proc=35`, `wx_violations=0`, `wall=2620.16ms`.
- Default JIT mode root cause (outside `win64_os_ext/`):
  - Without `--jitless`, `node.exe -e console.log(6*7)` hangs (timeout `RC=124`), including with `--single-threaded`, `--no-memory-protection-keys`, `--no-expose-wasm`, `--no-sparkplug`, `--no-maglev`, `--no-turbofan`, `--no-regexp-tier-up`, `--no-short-builtin-calls`, `--no-concurrent-recompilation`, and `--trace-code-range-allocation` (no output before timeout).
  - Because `--jitless` explicitly disables runtime allocation of executable memory in V8 (`Disable runtime allocation of executable memory.`), the hang is tied to `al-runtime`'s executable JIT page handling (`VirtualAlloc`/`VirtualProtect` + `register_rwx_range` / `linux_mprotect_range` in `crates/al-runtime/src/linux64_exec.rs`), which was left untouched per file scope.

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notice)
- WSL `1.100.1` (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-hle --lib -q`: passed (`1070 passed; 0 failed; 1 ignored`)
  - `cargo run -p xtask -- policy`: passed (`1231` files scanned)
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated)
