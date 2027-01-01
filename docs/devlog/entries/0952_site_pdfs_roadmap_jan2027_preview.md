# Entry #952: Jan 1, 2027 Local Preview Refresh (Website, Rev 4.1 PDFs & Roadmap Status)

**Date:** 2027-01-01
**Branch:** `feat/entry952-site-pdfs-roadmap-preview`
**Scope:** Local preview only (no live deployment to `anotherlayer.dev`, no push, no release changes, zero edits to `crates/`, `Cargo.toml`, `Cargo.lock`, or `site/launcher/catalog.json`).

## Summary

Refreshed the `anotherlayer.dev` website, the progress tracker, `progress/ROADMAP_STATUS.md`, `docs/ENGINEERING_NOTEBOOK.md`, and both presentation PDFs (`docs/ENGINEERING_NOTEBOOK.pdf` and `docs/MILESTONE_SUMMARY.pdf`, synced identically to `site/docs/`) to reflect verified January 1, 2027 engineering progress while keeping **AnotherLayer Build 4** as the published Public Alpha release and outlining progress toward **Build 5 / Public Beta 1**. Preserved the warm, bold, light-first Rev 4.0 visual layout, Light/Dark toggle, and existing website Fluxer invite code (`MMCYhEF7`).

## Changes Made

### 1. Website & Progress Tracker (`site/`, `progress/config.json`)
- Updated `site/index.html` (cache-busted `styles.css?v=952` and `app.js?v=952`):
  - Keeps **Build 4** as the live downloadable Public Alpha release while highlighting Jan 1, 2027 progress toward **Build 5 / Public Beta 1**.
  - Updated **Current Status** cards (`Works today` / `Still in progress`) and **Real Software** cards (`57+` Windows-on-Linux compatibility batches incl. `Z3`, `Pulumi`, `Podman`, `govc`, `Zellij`, `Cobalt`, `Lean elan`, `FFmpeg`, `ImageMagick`, `CPython 3.13`, `Zig`, `Pandoc`, `7-Zip`, `SQLite`, and `DuckDB`) with deep technical metrics tucked cleanly inside expandable `<details>` sections.
  - Highlighted verified real DXC Shader Model 6.6 conformance checked by Khronos `spirv-val`, `13+` recent dual-adapter RTX 4060 Ti + Lavapipe GPU pipeline rounds with zero leaks on teardown, deep 1 MiB stack fuzzing and bounds hardening across D3D12 execution, SEH, audio, UI, and networking, `11+` consecutive green cross-platform CI runs, and `18+` verified GPUs across NVIDIA, AMD, and Intel Arc.
- Updated `site/progress/index.html` (`tracker.css?v=952`, `tracker.js?v=952`), `site/progress/tracker.js`, `progress/config.json`, and synced copy `site/progress/config.json` with concise Jan 1, 2027 Phase 2 cards (`M10`-`M15`, 3 Done / 3 In Progress) and a new top highlight card replacing the older Build 4 preview label.

### 2. Roadmap Status & Documentation (`progress/ROADMAP_STATUS.md`, `docs/ENGINEERING_NOTEBOOK.md`)
- Refreshed `progress/ROADMAP_STATUS.md` from Dec 20, 2026 (Entry #363 / Build 3) to Jan 1, 2027 (Entry #952, Rev 4.1 / Build 4 live, advancing toward Build 5 / Public Beta 1) with clear plain-English "Works today vs. Still in progress" bullets and concise M0-M15 summaries.
- Updated `docs/ENGINEERING_NOTEBOOK.md` to reference Revision 4.1 PDFs and Jan 1, 2027 status.

### 3. Regenerated Revision 4.1 PDFs (Both Strictly `< 1 MiB`)
- Updated `docs/notebook/handbook.html` (synced identically to `site/handbook/index.html`) and `docs/notebook/milestone_summary.html`, then regenerated both PDFs via `python docs/notebook/build_pdfs.py` (headless Microsoft Edge) and synced identical copies to `site/docs/`:
  - `docs/ENGINEERING_NOTEBOOK.pdf` & `site/docs/ENGINEERING_NOTEBOOK.pdf`: `484,274` bytes (`472.9 KiB`, 12 pages, `< 1 MiB`)
  - `docs/MILESTONE_SUMMARY.pdf` & `site/docs/MILESTONE_SUMMARY.pdf`: `193,383` bytes (`188.9 KiB`, 3 pages, `< 1 MiB`)

## Visual Verification (Local Preview Only)

Captured desktop (`1440x900`) and true mobile emulation (`390x844`) PNGs via headless Chrome CDP against a temporary local HTTP server serving `site/` with `/progress/` fallback to `progress/` (server stopped immediately after capture) into:
`C:\Users\Androtim\.gemini\antigravity\brain\c3a6af11-aa6c-4d36-a2e3-9aeaaf41a9a6\site_preview_952\`

- `home_1440.png`: `inner=1440 scrollW=1425` (no horizontal overflow)
- `home_apps_1440.png`: `inner=1440 scrollW=1425` (no horizontal overflow)
- `home_bench_1440.png`: `inner=1440 scrollW=1425` (no horizontal overflow)
- `home_390.png`: `inner=390 scrollW=390` (no horizontal overflow)
- `progress_1440.png`: `inner=1440 scrollW=1425` (zero 404s, Phase 2 cards rendered cleanly)
- `progress_390.png`: `inner=390 scrollW=390` (no horizontal overflow)
- `handbook_1440.png`: `inner=1440 scrollW=1425`
- `handbook_390.png`: `inner=1280 scrollW=1280` (fixed-width 1280px presentation deck)
- Visually inspected every screenshot plus rendered pages 1, 11, and 12 of `docs/ENGINEERING_NOTEBOOK.pdf` and pages 1-3 of `docs/MILESTONE_SUMMARY.pdf` via `read_file`: clean margins, crisp contrast, zero clipping, zero broken badges, and readable plain-English layout.

## Verification

- Forbidden punctuation/buzzword scan (em dashes, spaced en dashes, robotic buzzwords): `0` hits.
- Fluxer invite `MMCYhEF7` verified untouched across `site/index.html`, `site/progress/index.html`, and `docs/notebook/milestone_summary.html`.
- `Cargo.lock` verified unchanged with `0` external crates (8 workspace packages only).
- All modified and new files verified strictly `< 1 MiB`.
- WSL checks (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot1-wsl`):
  - `cargo run -p xtask -j 3 -- policy`
  - `cargo run -p xtask -j 3 -- devlog-check`
