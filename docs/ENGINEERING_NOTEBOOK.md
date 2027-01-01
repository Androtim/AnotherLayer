# AnotherLayer: Engineering Documentation Index

> **Notice:** The earlier monolithic Markdown lab log has been retired in favor of the visual **Architecture & Engineering Handbook PDF**, the **Milestone & Hardware Summary PDF**, **Architecture Decision Records**, and structured daily logs in [`progress/devlog/`](../progress/devlog/README.md).

## Canonical Architecture & Hardware Documents

- **[`docs/HARDWARE_TESTING.md`](./HARDWARE_TESTING.md)**: Beginner-friendly, no-coding-needed hardware testing guide covering AnotherLayer Build 4, Launcher v0.1.6, and LayerBench v0.4.1 downloads, `--quick-test`, `--exec .\LayerBench.exe --guest-args "--auto"`, optional `--full-test`, and submitting `reports/` via our GitHub issue templates.
- **[`docs/PLUGIN_SDK.md`](./PLUGIN_SDK.md)**: Opt-in `plugins/` ABI v1 specification (disabled by default, strict `plugin.json` + SHA-256 verification, symlink containment, `--enable-plugins`, plus standalone C11 telemetry sample in [`examples/sample_telemetry_plugin/`](../examples/sample_telemetry_plugin/)).
- **[`docs/LAUNCHER_CATALOG.md`](./LAUNCHER_CATALOG.md)**: Schema and editing guide for [`site/launcher/catalog.json`](../site/launcher/catalog.json), served at `https://anotherlayer.dev/launcher/catalog.json` for the companion desktop launcher ([`AnotherLayer-Launcher v0.1.6-alpha.1`](https://github.com/Androtim/AnotherLayer-Launcher/releases/tag/v0.1.6-alpha.1), `MIT OR Apache-2.0`).
- **[`docs/ENGINEERING_NOTEBOOK.pdf`](./ENGINEERING_NOTEBOOK.pdf)** (`AL-ARCH-001`, Revision 4.1): 12-page visual **Architecture & Engineering Handbook** (also readable at [`https://anotherlayer.dev/handbook/`](https://anotherlayer.dev/handbook/)). Plain-English guide to how AnotherLayer loads 64-bit Windows apps, manages memory, translates DirectX 12 to Vulkan 1.3/1.4, runs real Windows software on Linux (`57+` compatibility batches), validates SM6.6 shaders with Khronos `spirv-val`, and verifies Build 4 plus Jan 2027 progress toward Build 5 / Public Beta 1.
- **[`docs/MILESTONE_SUMMARY.pdf`](./MILESTONE_SUMMARY.pdf)** (`AL-SUM-002`, Revision 4.1): 3-page **Milestone & Hardware Summary** covering Build 4 Public Alpha (live now), Jan 1, 2027 engineering progress toward Build 5 / Public Beta 1, Entry #595 4K LayerBench comparisons against native DirectX 12, dual-adapter zero-leak GPU testing, real Windows apps running on Linux, verified community GPUs across NVIDIA, AMD, and Intel Arc, and contributor credits.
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
