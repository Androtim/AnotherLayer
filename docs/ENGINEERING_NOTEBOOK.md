# AnotherLayer — Engineering Documentation Index

> **Notice:** The earlier monolithic Markdown lab log has been retired in favor of the visual **Architecture & Engineering Handbook PDF**, the **Milestone & Hardware Summary PDF**, **Architecture Decision Records**, and structured daily logs in [`progress/devlog/`](../progress/devlog/README.md).

## Canonical Architecture & Hardware Documents

- **[`docs/ENGINEERING_NOTEBOOK.pdf`](./ENGINEERING_NOTEBOOK.pdf)** (`AL-ARCH-001`, Revision 2.2) — 12-page visual **Architecture & Engineering Handbook** explaining how AnotherLayer works from PE64 loading, "Why on Windows vs. Linux", and Win64-to-Linux calling bridges to closed-loop adaptive VRAM, DirectX 12 → Vulkan 1.4 translation (incl. Hardware DXR 1.0/1.1, Mesh Shaders, Tier 1 VRS, HDR &amp; Sparse/Depth-Bounds), pure-Rust `D3D11On12`/`Direct2D`/`DirectWrite` UI overlays, shader caching, sandboxing, and hardware verification.
- **[`docs/MILESTONE_SUMMARY.pdf`](./MILESTONE_SUMMARY.pdf)** (`AL-SUM-002`, Revision 2.2) — 3-page **Milestone & Hardware Summary** covering Build 1 and Build 2 achievements (22 unmodified external MIT MS DX12 apps incl. DXR 1.0/1.1, Mesh Shaders, Modern Rendering Trio &amp; Memory/Streaming/Depth-Bounds Quartet; 523 Win / 545 Linux tests; 0 external crates), the 10-GPU Windows &amp; Linux verification matrix (incl. Linux AMD RADV RX 6600 `102/102`), LayerBench scaling charts, and contributor credits (46 merged community PRs).
- **[`docs/decisions/`](./decisions/README.md)** — Concise 1-page **Architecture Decision Records (ADRs)**:
  - [ADR-001: Zero External Dependencies (Pure Rust Standard Library)](./decisions/ADR-001-zero-external-dependencies.md)
  - [ADR-002: Shared DirectX 12 to Vulkan 1.4 Core Across Windows & Linux](./decisions/ADR-002-directx12-to-vulkan14-shared-core.md)
  - [ADR-003: Closed-Loop Adaptive VRAM Control Instead of Hardcoded GPU Tiers](./decisions/ADR-003-closed-loop-adaptive-vram.md)
  - [ADR-004: Built-In PE64 Loader & Win64-to-Linux Bridge Instead of Wine/Proton](./decisions/ADR-004-native-pe64-loader-and-abi-bridge.md)

## Chronological Progress & Verification Logs

- **[`progress/devlog/`](../progress/devlog/README.md)** — Daily structured engineering logs (`YYYY-MM-DD.json`) validated by `xtask devlog-check`.
- **[`https://anotherlayer.dev/progress/`](https://anotherlayer.dev/progress/)** — Live web progress tracker reading directly from `progress/`.
- **[`progress/milestones.json`](../progress/milestones.json)** & **[`CHARTER.md`](../CHARTER.md)** — 10-stage foundation gates (`M0`–`M9`) and architecture boundaries.
- **[`CREDITS.md`](../CREDITS.md)** — Maintainers, contributors, hardware testers, and public specification references.
