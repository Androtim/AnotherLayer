# AnotherLayer: Engineering Documentation Index

> **Notice:** The earlier monolithic Markdown lab log has been retired in favor of the visual **Architecture & Engineering Handbook PDF**, the **Milestone & Hardware Summary PDF**, **Architecture Decision Records**, and structured daily logs in [`progress/devlog/`](../progress/devlog/README.md).

## Canonical Architecture & Hardware Documents

- **[`docs/HARDWARE_TESTING.md`](./HARDWARE_TESTING.md)**: Beginner-friendly, no-coding-needed hardware testing guide covering AnotherLayer Build 2 and LayerBench v0.4.1 downloads, `--quick-test`, `--exec .\LayerBench.exe --guest-args "--auto"`, optional `--full-test`, and submitting `reports/` via our GitHub issue templates.
- **[`docs/PLUGIN_SDK.md`](./PLUGIN_SDK.md)**: Opt-in `plugins/` ABI v1 specification (disabled by default, strict `plugin.json` + SHA-256 verification, symlink containment, `--enable-plugins`, plus standalone C11 telemetry sample in [`examples/sample_telemetry_plugin/`](../examples/sample_telemetry_plugin/)).
- **[`docs/LAUNCHER_CATALOG.md`](./LAUNCHER_CATALOG.md)**: Schema and editing guide for [`site/launcher/catalog.json`](../site/launcher/catalog.json), served at `https://anotherlayer.dev/launcher/catalog.json` for the companion desktop launcher ([`AnotherLayer-Launcher`](https://github.com/Androtim/AnotherLayer-Launcher), `MIT OR Apache-2.0`).
- **[`docs/ENGINEERING_NOTEBOOK.pdf`](./ENGINEERING_NOTEBOOK.pdf)** (`AL-ARCH-001`, Revision 3.4): 12-page visual **Architecture & Engineering Handbook** (also readable inline at [`https://anotherlayer.dev/handbook/`](https://anotherlayer.dev/handbook/)) covering PE64 loading, SEH unwinding, **303 unique unmodified Win64 binaries running live natively on Linux** (Batches 1-20 through Entry #201, incl. Microsoft `edit.exe`, `hurl.exe`, `gleam`, `nats-server`, `pocketbase`, `buf`, `kustomize`, `wizer`), built-from-scratch media/2D/COM stack with zero external crates (bit-exact **H.264 Constrained Baseline** I+P decoder across 26 real `libx264` streams / 184 frames / 0 diff bytes, real **AAC-LC** Tables A.1-A.12, **XAudio2 + X3DAudio** software mixer, WIC **ICO/CUR, TIFF, lossless WebP**, **`dwrite.dll`** + TrueType `loca`/`glyf` 4x4 rasterizer, **`d2d1.dll`** + `DrawText`, and **`oleaut32.dll`**), opt-in `plugins/` ABI v1 loader, Wayland relative mouse input (`#74`), 4 MiB fence-gated VRAM slabs, `VkQueryPool` GPU timestamps, `LayerBench v0.4.1` Heavy beating native DX12 across 720p-4K (`363.0 / 225.4 / 139.8 / 74.7 FPS`), 26 MS DX12 samples, 26 `bgfx` captures, `Godot 4.8`, `SDL3`, and `wgpu-native`.
- **[`docs/MILESTONE_SUMMARY.pdf`](./MILESTONE_SUMMARY.pdf)** (`AL-SUM-002`, Revision 3.4): 3-page **Milestone & Hardware Summary** covering Build 1 and Build 2 Public Alpha (M10, M11 & M14 complete), **303 live Linux tools**, bit-exact H.264 I+P video, real AAC-LC, XAudio2/X3DAudio, WebP/TIFF/ICO, DirectWrite/Direct2D, `oleaut32`, **14 verified GPUs across all 3 vendors** (including `@krogoth2k` **Intel Arc B390** handheld OneXPlayer 3 `102/102`, Issue `#29`), updated `v0.4.1 Heavy` bars beating native DX12, `AnotherLayer-Launcher` catalog, 61 merged community PRs, and 61+ green CI runs.
- **[`docs/decisions/`](./decisions/README.md)**: Concise 1-page **Architecture Decision Records (ADRs)**:
  - [ADR-001: Zero External Dependencies (Pure Rust Standard Library)](./decisions/ADR-001-zero-external-dependencies.md)
  - [ADR-002: Shared DirectX 12 to Vulkan 1.4 Core Across Windows & Linux](./decisions/ADR-002-directx12-to-vulkan14-shared-core.md)
  - [ADR-003: Closed-Loop Adaptive VRAM Control Instead of Hardcoded GPU Tiers](./decisions/ADR-003-closed-loop-adaptive-vram.md)
  - [ADR-004: Built-In PE64 Loader & Win64-to-Linux Bridge Instead of Wine/Proton](./decisions/ADR-004-native-pe64-loader-and-abi-bridge.md)

## Chronological Progress & Verification Logs

- **[`progress/devlog/`](../progress/devlog/README.md)**: Daily structured engineering logs (`YYYY-MM-DD.json`) validated by `xtask devlog-check`.
- **[`https://anotherlayer.dev/progress/`](https://anotherlayer.dev/progress/)**: Live web progress tracker reading directly from `progress/`.
- **[`progress/milestones.json`](../progress/milestones.json)** & **[`CHARTER.md`](../CHARTER.md)**: 10-stage foundation gates (`M0`-`M9`) and architecture boundaries.
- **[`CREDITS.md`](../CREDITS.md)**: Maintainers, contributors, testers, and public specification references.
