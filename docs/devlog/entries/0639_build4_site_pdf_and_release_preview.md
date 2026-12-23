# Entry #639: Build 4 Local Release Preview, Website Refresh & Rev 4.0 PDFs

Date: 2026-12-23
Branch: `entry639-build4-site-pdf-and-release-preview` (base `98b891d`)
Scope: Local preview only (no `wrangler deploy`, no `gh release create`, no push, no public posts). Zero changes to `crates/`, `Cargo.toml`, or `Cargo.lock` (0 external crates).

## Summary

Prepared the complete local preview for **AnotherLayer Build 4 (Public Alpha)**: refreshed `anotherlayer.dev` (`site/` and `progress/config.json`), updated and regenerated the Rev 4.0 **Engineering Handbook PDF** and **Milestone Summary PDF** (both under 1.0 MB), staged verified Windows and Linux `--release` `al-run` archives with SHA-256 checksums under `D:\AnotherLayer-cache\build4-stage\`, wired those exact checksums into `site/launcher/catalog.json`, and visually audited desktop (`1440px`), benchmark, mobile (`390px`), and PDF page captures.

## Key Updates

### 1. Website & Progress Tracker (`site/`, `progress/config.json`)
- Updated `site/index.html`, `site/app.js`, `site/progress/index.html`, `site/progress/tracker.js`, `progress/config.json`, and `site/progress/config.json` to **Build 4 (Public Alpha)** with `build-4` release target links (release must be published before deploying `site/` live).
- Confirmed the stale pending AMD GPU row removed in `6cd3a82` is absent from both `progress/config.json` and `site/progress/config.json`.
- Replaced the default benchmark chart with the verified **Entry #595** RTX 4060 Ti 4K `LayerBench v0.4.1` 5-preset comparison against Native DX12 (`102/102` checks, `0` errors, `0` leaks):
  - Std RT Off: `706.82` vs `392.69 FPS` (`180.0%`, `1.12 ms` GPU)
  - Std RT Full: `427.50` vs `335.51 FPS` (`127.4%`, `2.00 ms` GPU)
  - Heavy RT Off: `107.88` vs `78.20 FPS` (`138.0%`, `8.41 ms` GPU)
  - Heavy RT Full: `76.67` vs `72.29 FPS` (`106.1%`, `12.19 ms` GPU; byte-exact PNG hash `c158f2b9...` matching Entries `#391`/`#465`/`#519`/`#568` at `99.61%` exact pixels, `99.96%` within +/-1, `69.21 dB` PSNR vs Native DX12)
  - Extreme RT Full: `19.84` vs `17.74 FPS` (`111.8%`, `47.75 ms` GPU)
- Added the **Entry #600** `1440p CPU (#600)` tab and honest note that CPU-bound low-resolution scenes improved (`+17.4%` warm avg FPS: `5,775.6 -> 6,782.6 FPS`, `+21.6%` 1% low, `-15.2%` wall time) and remain under active optimization.
- Added a clean 4-card **Real Software** showcase (`#apps`) highlighting unmodified official Win64 apps verified on Linux without Wine or Proton: `FFmpeg`, `ImageMagick`, `CPython 3.13`, `Zig 0.17.1`, `Typst`, `Ruff`, `Biome`, `7-Zip`, `Ninja`, `FLAC`, `cwebp`/`dwebp`, `yq`, `Pandoc 3.15`, `SQLite`, `DuckDB`, `zstd`, `oxipng`, `age`, `NASM`, `Fossil`, `Alacritty`, `Tracy`, `RenderDoc`, `Neovide`, and `LOVE 2D`, with a clear alpha caveat and expandable technical details.
- Preserved the warm Rev 3.9 layout, Light/Dark toggle, Fluxer invite link (`MMCYhEF7`), transparency note, all 18 verified GPUs, and zero-cookie legal notice.

### 2. Rev 4.0 Engineering Handbook & Milestone Summary PDFs
- Updated `docs/ENGINEERING_NOTEBOOK.md`, `docs/notebook/handbook.html`, and `docs/notebook/milestone_summary.html` to **Revision 4.0 (Build 4 Public Alpha)** with verified Entry `#595` and `#600` metrics and real-world app highlights.
- Regenerated via `python docs/notebook/build_pdfs.py`:
  - `docs/ENGINEERING_NOTEBOOK.pdf`: `484,288` bytes (`472.9 KiB`, strictly `< 1.0 MB`)
  - `docs/MILESTONE_SUMMARY.pdf`: `193,429` bytes (`188.9 KiB`, strictly `< 1.0 MB`)
- Synced local copies to `site/docs/ENGINEERING_NOTEBOOK.pdf`, `site/docs/MILESTONE_SUMMARY.pdf`, and `site/handbook/index.html`.

### 3. Staged Build 4 Release Binaries & Launcher Catalog
Built `--release` binaries for both Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`) and Linux WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot4`) and staged archives under `D:\AnotherLayer-cache\build4-stage\`:

- Windows `al-run.exe`: `33,889,748` bytes (`--help` exit `0`, `--list-plugins` exit `0`; note `al-run` does not currently expose `--version`, returning exit `1` for unknown flag).
- Linux `al-run`: `29,699,584` bytes (`--help` exit `0`, `--list-plugins` exit `0`, mode `0755`).
- `AnotherLayer-Build-4-windows-x64.zip`: `11,189,771` bytes, SHA-256 `7372676acd1bec789e9df0cf684135954943e8fac84973fbc475dd4c47892b77`
- `AnotherLayer-Build-4-linux-x64.tar.gz`: `10,474,638` bytes, SHA-256 `fd84f603d67dda35f05538507b642924d07bbbb711cfb9b8421449165280c17a`
- `SHA256SUMS.txt`: `207` bytes
- Updated `site/launcher/catalog.json` with exact `build-4` asset URLs and SHA-256 checksums.

### 4. Visual Audit (Headless Chrome CDP)
Captured and visually inspected desktop (`1440x900`), full-page (`1440px`), benchmark section (`1440x900`), and true mobile emulation (`390x844`) PNGs in `C:\Users\Androtim\.gemini\antigravity\brain\c3a6af11-aa6c-4d36-a2e3-9aeaaf41a9a6\preview_build4\`:
- `home 1440`: `scrollWidth=1425 <= innerWidth=1440`
- `home 390`: `scrollWidth=390 <= innerWidth=390`
- `progress 1440`: `scrollWidth=1425 <= innerWidth=1440`
- `progress 390`: `scrollWidth=390 <= innerWidth=390`
- Fixed chart row metadata wrapping on `Heavy Off`, `Heavy Full`, and `Extreme Full` so all five `of native` badges align cleanly inline, and inspected `handbook` pages 1, 11, 12 and `milestone_summary` pages 1, 2 for clean margins and zero clipping.

## Verification
- Automated scan for em dashes, legacy codenames, removed target rows, and disallowed buzzwords: passed (`0` issues).
- `xtask policy` and `xtask devlog-check`: run before final local commit.
- Local HTTP preview server stopped after screenshot capture.
