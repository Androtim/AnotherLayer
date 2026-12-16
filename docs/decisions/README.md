# Architecture Decision Records (ADRs)

This directory documents the major engineering choices behind **AnotherLayer**—covering why each path was chosen, what alternatives were weighed, and what trade-offs were accepted.

| ID | Title | Status | Date | Scope |
| :--- | :--- | :--- | :--- | :--- |
| [ADR-001](./ADR-001-zero-external-dependencies.md) | Zero External Dependencies (Pure Rust Standard Library) | Accepted | 2026-12-16 | All 8 workspace crates (`Cargo.toml`, `Cargo.lock`) |
| [ADR-002](./ADR-002-directx12-to-vulkan14-shared-core.md) | Shared DirectX 12 to Vulkan 1.4 Core Across Windows & Linux | Accepted | 2026-12-16 | `al-rhi`, `al-shader`, `al-hle` |
| [ADR-003](./ADR-003-closed-loop-adaptive-vram.md) | Closed-Loop Adaptive VRAM Control Instead of Hardcoded GPU Tiers | Accepted | 2026-12-16 | `al-rhi`, adaptive budget & streaming |
| [ADR-004](./ADR-004-native-pe64-loader-and-abi-bridge.md) | Built-In PE64 Loader & Win64-to-Linux Bridge Instead of Wine/Proton | Accepted | 2026-12-16 | `al-loader`, `al-runtime`, `al-hle` |

## Companion Documentation

- **[Architecture & Engineering Handbook (`docs/ENGINEERING_NOTEBOOK.pdf`)](../ENGINEERING_NOTEBOOK.pdf)** — 12-page visual guide explaining every subsystem in plain English.
- **[Milestone & Hardware Summary (`docs/MILESTONE_SUMMARY.pdf`)](../MILESTONE_SUMMARY.pdf)** — 3-page snapshot of Build 1, Build 2, and 9 verified community GPUs.
- **[Chronological Progress Log (`progress/devlog/`)](../../progress/devlog/README.md)** — Daily verified engineering entries and live status on [`anotherlayer.dev/progress/`](https://anotherlayer.dev/progress/).
