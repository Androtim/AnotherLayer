# AnotherLayer: Engineering Documentation Index

> **Notice:** The earlier monolithic Markdown lab log has been retired in favor of the visual **Architecture & Engineering Handbook PDF**, the **Milestone & Hardware Summary PDF**, **Architecture Decision Records**, and structured daily logs in [`progress/devlog/`](../progress/devlog/README.md).

## Canonical Architecture & Hardware Documents

- **[`docs/ENGINEERING_NOTEBOOK.pdf`](./ENGINEERING_NOTEBOOK.pdf)** (`AL-ARCH-001`, Revision 2.6): 12-page visual **Architecture & Engineering Handbook** explaining how AnotherLayer works from PE64 loading (incl. `.rsrc`/`VS_VERSIONINFO`, Debug Directory `RSDS` & export forwarders), pure-Rust x64 SEH unwinding (`RtlCaptureContext`, `RtlUnwind`, `RtlUnwindEx`, `__C_specific_handler`), "Why on Windows vs. Linux", Win64-to-Linux calling bridges, opt-in C-ABI plugin CLI loading, and sandboxed Win64 OS/Media/Compiler/Version/Godot HLE shims (`mfplat_com`, `d3dcompiler_47`, `version.dll`, `719/719` Godot Linux imports wired, native Linux Godot `--version`/`--headless --quit`/`--import`/GDScript execution) to closed-loop adaptive VRAM, DirectX 12 to Vulkan 1.4 translation (incl. `bgfx` `CUSTOM` staging uploads, MSAA, stencil & blend masks, Godot 4.8 richer 3D `mobile` & `forward_plus` PBR + Project Manager `1440x1000`, Enhanced Barriers -> Synchronization2, SM5 Tessellation, Hardware DXR 1.0/1.1 w/ Procedural Geometry, Mesh Shaders, Tier 1 VRS, HDR, and Sparse/Depth-Bounds), pure-Rust `D3D11On12`/`Direct2D`/`DirectWrite` UI overlays, adaptive `ALPW` PSO pre-warming, shader caching, sandboxing, and hardware verification.
- **[`docs/MILESTONE_SUMMARY.pdf`](./MILESTONE_SUMMARY.pdf)** (`AL-SUM-002`, Revision 2.6): 3-page **Milestone & Hardware Summary** covering Build 1 (Public Alpha) and Build 2 achievements (26 unmodified external MIT MS DX12 apps + expanded `bgfx` suite + `Godot 4.8` richer 3D PBR, Project Manager `1440x1000`, and native Linux `--headless`/`--import`/GDScript execution; pure-Rust `mfplat_com`, `d3dcompiler_47` & `version.dll` `RT_VERSION` shims, x64 SEH unwind thunks, PE64 `.rsrc`/`RSDS`/forwarders, Enhanced Barriers, SM5 Tessellation, X11/XCB pointer fallback, and opt-in `--enable-plugins` / `--prewarm-manifest` CLI flags; `766+` Win / `793+` Linux tests across 6 consecutive first-try green CI runs; 0 external crates), the 10-GPU Windows and Linux verification matrix (incl. Linux AMD RADV RX 6600 `102/102`), LayerBench scaling charts, and contributor credits (49 merged community PRs).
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
