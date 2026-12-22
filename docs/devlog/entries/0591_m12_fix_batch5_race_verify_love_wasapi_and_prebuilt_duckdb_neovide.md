# Entry #591: Fix `human_cpp_batch5` Parallel Test Race, Verify `love.exe` WASAPI Shutdown, and Test Prebuilt `DuckDB` & `Neovide`

**Date:** 2026-12-22  
**Branch:** `entry591-m12-fix-batch5-race-verify-love-wasapi-and-prebuilt-duckdb-neovide`  
**Milestone:** M12 (App Compatibility)

## Summary

This focused pass completed three checks with zero new external crates and no changes outside `crates/al-hle/` and this devlog entry:

1. **Fixed the parallel test race in `crates/al-hle/src/win64_os_ext/human_cpp_batch5.rs`** by acquiring `crate::win64_os_ext::lock_global_os_ext_for_test()` in `load_bitmap_w_and_load_image_w_decode_rt_bitmap_resource`.
2. **Verified Entry #590's `WASAPI` event-signaling fix live on `love.exe` 11.5 (`w79`):** the `ALCwasapiPlayback_mixerProc: WaitForSingleObjectEx error: 0x102` message is gone, and the 15-frame visual run finished cleanly in `971.43ms` (down from `2464.25ms` before the fix).
3. **Tested two official prebuilt Win64 binaries with zero recompilation:**
   - **`duckdb.exe` v2.0.1 (MIT, 60 MB MSVC C++ analytical SQL engine):** passed `--inspect-only` (`190/190` handled, `0` unresolved), `--version`, vectorized `range(100000)` SQL aggregation, and creating/reopening a real `780 KB` `.duckdb` database file on disk with `JOIN` and `rank() OVER (...)` window queries (`exit_code=0`, `hle_errors=0`).
   - **`neovide.exe` 0.17.7 (MIT, 27 MB Rust MSVC Skia/OpenGL GUI):** passed `--inspect-only` (`338/338` handled, `0` unresolved), `--version`, and `--help` cleanly (`exit_code=0`). On GUI launch (`--no-stdin --no-fork --log`), it initialized configuration, font loading, shaping, and grid layout before stopping cleanly with `program not found` when attempting to spawn external `nvim`.

## What Changed and Why

### 1. `human_cpp_batch5.rs` Parallel Test Synchronization
During Entry #590's parallel `cargo test -p al-hle --lib`, `win64_os_ext::human_cpp_batch5::tests::load_bitmap_w_and_load_image_w_decode_rt_bitmap_resource` flaked with `left: (16, 16) right: (2, 2)`. Auditing `human_cpp_batch5.rs` showed that only `load_bitmap_w_and_load_image_w_decode_rt_bitmap_resource` in `mod tests` accesses the shared global `default_os_ext()` resource directory and GDI bitmap table (via `hle_load_bitmap_w` and `LoadImageW`).

- Added `let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();` at the start of `load_bitmap_w_and_load_image_w_decode_rt_bitmap_resource`.
- Verified with 5 consecutive parallel runs of `cargo test -p al-hle --lib -q`.

### 2. Live `love.exe` 11.5 `WASAPI` Verification
Ran the existing 15-frame visual `love.exe` 11.5 scene from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w79/` under `al-run --exec` with `LIBGL_ALWAYS_SOFTWARE=1`:

- **Before (Entry #588 / `love_fixed.log`):** emitted `AL lib: (EE) ALCwasapiPlayback_mixerProc: WaitForSingleObjectEx error: 0x102`, finished in `2464.25ms`.
- **After (Entry #591 / `love_591.log`):** zero `WaitForSingleObjectEx` or WASAPI/OpenAL errors, `exit_code=0 (ExitProcess)`, `hle_calls=137378`, `hle_errors=0`, `rows_lost=0`, `live_com_leaked=0`, `1.5 MB` capture (`0bd24e53031a7460a2d7dbe34bb5bde42bef0cefbdfb1c2ac3c63bc43ab39a59`), finished in `971.43ms`.

### 3. Official Prebuilt Win64 Binaries (`w81`)

All downloads, logs, and captures were kept strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w81/`.

- **`duckdb.exe` v2.0.1 (`duckdb-cli-windows-amd64.zip`, 62,862,632 bytes):**
  - Static audit: 9 sections, 406 reloc blocks (52,072 entries), 1 TLS callback, 178,523 SEH functions (12,256,305 decoded instructions), `190/190` imports handled (`hle=31`, `host=157`, `stub=2`, `unresolved=0`).
  - `--version`: printed `v2.0.1 (Cyanoptera) 8d78114e90` (`exit_code=0`, `wall=1884.14ms`).
  - `SELECT sum(i), avg(i), count(*) FROM range(100000) t(i);`: printed `4999950000`, `49999.5`, `100000` (`exit_code=0`, `hle_calls=684095`, `hle_errors=0`, `wall=1899.91ms`).
  - On-disk persistence: created `test591.duckdb` (`780 KB`), inserted 3 rows into `depts` and 30 rows into `metrics` (`exit_code=0`, `wall=1965.35ms`), then reopened `test591.duckdb` in a fresh run and ran a `JOIN` + `rank() OVER (ORDER BY sum(m.score) DESC)` query. Exact output: `Core` (`10`, `247.5`, rank `1`), `Audio` (`10`, `232.5`, rank `2`), `Graphics` (`10`, `217.5`, rank `3`) (`exit_code=0`, `hle_calls=704392`, `hle_errors=0`, `wall=1935.71ms`).
  - Note: `--guest-args` expects one quoted command string when arguments contain spaces. Passing `-c` and a multi-word SQL query as separate `--guest-args` flags split the query text on whitespace and caused DuckDB's own SQL parser to raise a syntax-error C++ exception (`0xe06d7363`).

- **`neovide.exe` 0.17.7 (`neovide-windows-x86_64.zip`, 27,501,056 bytes):**
  - Static audit: 7 sections, 246 reloc blocks (23,598 entries), 28,327 SEH functions (2,806,702 decoded instructions), 22 DLLs, `338/338` imports handled (`hle=36`, `host=288`, `stub=14`, `unresolved=0`).
  - `--version`: printed `neovide 0.17.7` (`exit_code=0`, `wall=359.91ms`).
  - `--help`: printed full CLI usage menu (`exit_code=0`).
  - GUI launch (`--no-stdin --no-fork --log`): initialized settings, font loading (`18.67px`), caching shaper, and grid dimensions in `neovide_rCURRENT.log`, then logged `Failed to launch neovim runtime: Could not establish Neovim session: program not found` when attempting to spawn external `nvim --embed -p`. This matches the expected child-process boundary previously documented for Alacritty.

## Verification

- WSL: `cargo fmt --all -- --check`: passed.
- WSL: `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: passed.
- WSL: `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 2`: passed.
- WSL: 5 consecutive parallel runs of `cargo test -p al-hle --lib -q`: passed (`1052 passed; 0 failed; 1 ignored` in all 5 runs: `10.90s`, `11.13s`, `10.97s`, `10.86s` plus run 2/5).
- Windows: `cargo run -p xtask -- policy` (`PASS`, 1169 files scanned) and `cargo run -p xtask -- devlog-check` (`PASS`, 48 progress/trace files validated).
