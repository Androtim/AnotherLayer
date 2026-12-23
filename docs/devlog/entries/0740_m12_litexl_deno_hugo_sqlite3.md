# Entry #740: M12 Battle-Tested C/Lua/SDL2, V8, Go, and SQLite Windows Apps (`Lite XL`, `Deno`, `Hugo`, `SQLite3`)

**Date:** 2026-12-23
**Branch:** `entry740-m12-litexl-deno-hugo-sqlite3`
**Milestone:** M12 (App Compatibility)

## Summary

Tested four official, unmodified Windows x64 open-source releases (permissive licenses only, downloaded into `/tmp/al_test_740/` outside the repo) under `al-run` on Linux (WSL/WSLg), plus the two companion SQLite CLI tools bundled in the official zip:

- **`lite-xl/lite-xl` (`v2.1.8`, MIT, C / Lua / SDL2 GUI code editor):**
  - Static inspection reached `442/442` (`unsupported=0`).
  - Initially timed out at 60s under `al-run --exec lite-xl.exe --capture ... --max-frames ...` even though it was already presenting 38+ full `1536x864` software frames over `wl_shm`. Root cause: `al-run` configures session capture and auto-close limits via `wgl_linux_bridge::configure_capture_and_auto_close`, which `gdi_framebuffer::present_and_capture_hdc` did not read.
  - Wired session capture and finite frame auto-close through `wgl_linux_bridge` and `gdi_framebuffer`, with a unit test. Re-running `al-run --exec lite-xl.exe --guest-args hello.lua --capture ... --max-frames 10` (with zero capture env overrides) captured the rendered editor window (`1536x864`, `non_black_px=1327104`), verified visually via `read_file` (file tree showing `D:\`, `data`, `doc`, `hello.lua`; `hello.lua` tab; syntax-highlighted Lua code; toolbar icons; status bar), and exited cleanly with `exit_code=0 (crt_exit)` in `3015.40ms` (`hle_calls=263279`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=1`).
- **`denoland/deno` (`v2.9.10`, MIT, V8 15.8 / TypeScript 6.0.3 / Tokio runtime, `101 MB`, `130,148` SEH entries):**
  - Static inspection reached `424/424` (`unsupported=0`).
  - Passed `--version` (`deno 2.9.10`, `v8 15.8.62.23-rusty`, `typescript 6.0.3`), `eval` math/JSON (`{"sum":6,"sqrt":12}`), and `run --allow-read --allow-write task.ts` (typed TypeScript reduction, sorting, writing and reading back `deno_out.json`, `101 B`), all with `exit_code=0 (ExitProcess)`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.
- **`gohugoio/hugo` (`v0.173.0`, Apache-2.0, Go static site generator, `65 MB`, `38,534` SEH entries):**
  - Static inspection reached `50/50` (`unsupported=0`); dynamically loaded 18 DLLs and resolved 51-52 runtime exports during live execution.
  - Passed `version` and a full static site build (`locale = 'en-us'`), generating 10 pages (`index.html`, `posts/hello/index.html`, taxonomy lists, RSS feeds, and `sitemap.xml`) in `19 ms` Hugo time (`exit_code=0 (ExitProcess)`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`). (The initial test config used the removed `languageCode` key, which Hugo v0.173.0 rightly rejected with exit code 1 while still rendering HTML.)
- **`sqlite.org` (`3.55.0`, Public Domain, C database CLI tools):**
  - Static inspection reached `147/147` (`sqlite3.exe`), `129/129` (`sqldiff.exe`), and `117/117` (`sqlite3_rsync.exe`), all `unsupported=0`.
  - Passed `sqlite3.exe --version`, creating `test.db` (`8192 B`), inserting 5 rows, and running grouped `COUNT`/`SUM`/`ROUND(AVG(...))` aggregate CSV queries (`alpha,2,30.0,15.0`, `beta,2,20.0,10.0`, `gamma,1,42.0,42.0`, `5,92.0`), plus `sqldiff.exe --summary` (`items: 0 changes, 0 inserts, 0 deletes, 5 unchanged`) and `sqlite3_rsync.exe --version`, all with `exit_code=0 (ExitProcess)`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/wgl_linux_bridge.rs`:**
   - Reset per-session GDI capture/close state inside `configure_capture_and_auto_close` and `reset_capture_and_auto_close`.
   - Added `pub(super) fn session_capture_config()` returning `(Option<PathBuf>, u64)` and `pub(super) fn request_window_close(hwnd: u64)` reusing the existing `WglWindowEvent::CloseRequested` and `forward_pending_wgl_events` path.
2. **`crates/al-hle/src/win64_os_ext/gdi_framebuffer.rs`:**
   - Added `session_presents`, `session_captured_any`, `session_captured_non_uniform`, and `session_close_sent` atomics to `GdiFramebufferStore`, reset via `pub(super) fn reset_session_capture()`.
   - Added `should_capture_gdi_session(...)` so GDI software-rendered apps honor `--capture` (skipping blank frames, retrying while frames are a single solid color, and capturing the final target frame) when `AL_GDI_CAPTURE_PATH` is not set.
   - Sent one-shot `request_window_close(hwnd)` when a finite `--max-frames` limit is reached on a DC associated with an `HWND`.
   - Added unit test `gdi_session_capture_trigger_retries_uniform_and_targets_final_frame`.

## Official Archives and Binaries

All files were downloaded into `/tmp/al_test_740/` (never committed).

| File | Size | SHA-256 | Source / License |
| :--- | :---: | :--- | :--- |
| `lite-xl.zip` | `2,303,776` B | `de4983f8f537e3876d0c326423537914b576b6970e35b9c9cc62eafe72719ec2` | `lite-xl/lite-xl` `v2.1.8` (MIT) |
| `deno.zip` | `44,231,544` B | `a450f28de01bcad49005eb4a1963883e871c19a0a1f642292882e5d079f3482d` | `denoland/deno` `v2.9.10` (MIT) |
| `hugo.zip` | `23,319,121` B | `4c5d4d2a1d86af4ab9a7797e975e9ef91e321108c75f2df3cba9d616065c5040` | `gohugoio/hugo` `v0.173.0` (Apache-2.0) |
| `sqlite3.zip` | `4,676,892` B | `dc37d68b0009281e489531dbd76b078161e5d002a08056ec4f79e6e31542ebfe` | `sqlite.org` `3.55.0` (Public Domain) |

### Extracted Binaries

| Binary | Size | SHA-256 | Static Imports |
| :--- | :---: | :--- | :---: |
| `lite-xl.exe` | `4,544,000` B | `d628e44b783135db55436767ee691df27978e97412acac562054aade4fa2f792` | `442/442` (`unsupported=0`) |
| `deno.exe` | `101,156,128` B | `428008ea031e5de664a50d321e1f628bde45d6d40d333e861868b1af412340b2` | `424/424` (`unsupported=0`) |
| `hugo.exe` | `65,227,264` B | `cf9b4d1957a2ab1ee27b429a7b8ea93d59567a313af9f3b29af546bbd08f8dde` | `50/50` (`unsupported=0`) |
| `sqlite3.exe` | `4,392,960` B | `12fcfacba589ec810d824688074c7b5065e0f117378fc5a50a3816a9dc158b18` | `147/147` (`unsupported=0`) |
| `sqldiff.exe` | `3,537,408` B | `4d8c4b9c074b67ddf2ee36d7f80c8780cd541ca9584e5bb136aa9357ec06502b` | `129/129` (`unsupported=0`) |
| `sqlite3_rsync.exe` | `3,455,488` B | `dd4fd788c975be783c6743572237e04c3eefe23133576bb14def6ed1763d4efb` | `117/117` (`unsupported=0`) |

## Live Run Results (Rebuilt `al-run`)

All runs recorded `hle_errors=0`, `wx_violations=0`, and `rows_lost=0`. All runs except `lite-xl.exe` (`live_com_leaked=1`) recorded `live_com_leaked=0`.

| Workload | Exit | HLE Calls | Wall | Result |
| :--- | :---: | :---: | :---: | :--- |
| `lite-xl.exe hello.lua --capture --max-frames 10` (WSLg, zero env overrides) | `0` | `263,279` | `3015.40ms` | `1536x864`, `1,327,104` non-black px, PNG verified visually |
| `deno.exe --version` | `0` | `562` | `1752.90ms` | `deno 2.9.10`, `v8 15.8.62.23-rusty`, `typescript 6.0.3` (initial run) |
| `deno.exe eval` math/JSON | `0` | `19,584` | `1846.92ms` | `{"sum":6,"sqrt":12}` (initial run) |
| `deno.exe run --allow-read --allow-write task.ts` | `0` | `15,708` | `1749.09ms` | `DENO_OK {"count":3,"total":42,"mean":14,"sorted":["alpha","beta","gamma"]}`, wrote `deno_out.json` (`101 B`) |
| `hugo.exe version` | `0` | `1,535` | `869.32ms` | `hugo v0.173.0-25edd77351ed79b7d1d576d192f449f2f7d6bd59 windows/amd64` (initial run) |
| `hugo.exe` static site build (`locale = 'en-us'`) | `0` | `2,114` | `733.99ms` | Built 10 pages in `19 ms` |
| `sqlite3.exe --version` | `0` | `208` | `553.30ms` | `3.55.0 2026-12-07 ... (64-bit)` (initial run) |
| `sqlite3.exe test.db ".read init.sql"` | `0` | `3,681` | `551.87ms` | Created `8192 B` DB, grouped CSV aggregates matched (initial run) |
| `sqlite3.exe test.db "SELECT COUNT(*), SUM(val) FROM items;"` | `0` | `4,120` | `277.33ms` | `5|92.0` |
| `sqldiff.exe --summary test.db test2.db` | `0` | `2,168` | `375.54ms` | `items: 0 changes, 0 inserts, 0 deletes, 5 unchanged` |
| `sqlite3_rsync.exe --version` | `0` | `63` | `240.28ms` | `2026-12-07 14:18:39 c63252be...` |

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `1m 28s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `1m 10s`).
  - `cargo test -p al-hle -j 2 --lib win64_os_ext`: passed (`578 passed; 0 failed; 0 ignored; 10.35s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.05s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`6m 46s`).
- `xtask policy --root /mnt/d/AnotherLayer-wt-740` and `xtask devlog-check --root /mnt/d/AnotherLayer-wt-740`: verified prior to commit.
