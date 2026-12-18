# AnotherLayer

<img src="./site/anotherlayer-logo.svg" alt="AnotherLayer logo" width="88" align="right" />

**AnotherLayer** is a Windows and Linux compatibility layer for 64-bit software, written in Rust with no external dependencies.

> **Naming & Alpha Releases:** The project name is **AnotherLayer**, with public alpha releases named **`AnotherLayer Build 1`**, **[`Build 2`](https://github.com/Androtim/AnotherLayer/releases/tag/build-2)**, **`Build 3`**, and so on via [`progress/config.json`](./progress/config.json). Workspace crates and CLI binaries use the `al-*` prefix (`al-core`, `al-run`, etc.).

## Workspace Layout

| Crate | Purpose |
| :--- | :--- |
| [`xtask`](./xtask) | Repository policy enforcement (`policy`), progress/devlog schema validation (`devlog-check`), and repo tooling. |
| [`crates/al-core`](./crates/al-core) | Shared build metadata, structured `AlError` types, platform capability summaries, opt-in C-ABI plugin loader, and telemetry records. |
| [`crates/al-loader`](./crates/al-loader) | PE32+ (PE64) header, section, exception directory, and import table parser. |
| [`crates/al-rhi`](./crates/al-rhi) | Graphics backend traits (Vulkan 1.3/1.4, Hardware DXR 1.0/1.1, Mesh Shaders, D3D12), memory ownership classes, and adaptive VRAM controller. |
| [`crates/al-shader`](./crates/al-shader) | HLSL (`d3dcompiler_47`), SM5 DXBC, SM6 DXIL (`lib_6_3` DXR, `as`/`ms_6_5` Mesh &amp; GS), and RDNA2 (`GFX10.3`) to SPIR-V 1.5 compiler with ALSC disk caching. |
| [`crates/al-hle`](./crates/al-hle) | Win64 API-Set & GDK runtime shims (full non-security symbol coverage across dozens of system libraries), XG layout, FidelityFX, audio APU, and BVH builder. |
| [`crates/al-runtime`](./crates/al-runtime) | Live `W^X` PE64 virtual memory mapper, `.reloc`/TLS/`.pdata` binder, and Win64 ABI IAT trampolines. |
| [`crates/al-bench`](./crates/al-bench) | Independent JSON benchmark/telemetry report schema (`schema_version: 1`) and paired `A-B-B-A` statistics calculator. |

## Progress Tracking & Live Dashboard (`progress/` & `site/`)

- [`progress/config.json`](./progress/config.json): Display branding (`display_name`, `release_name: "AnotherLayer"`, public alpha `"AnotherLayer Build 1"`), current milestone stage, and hardware rig definitions.
- [`progress/milestones.json`](./progress/milestones.json): 10-stage gate ledger from `M0` through `M9` (**`AnotherLayer Build 1`** public alpha, followed by `Build 2`, `Build 3`, ...).
- [`progress/devlog/`](./progress/devlog/README.md): Structured daily engineering logs (`YYYY-MM-DD.json`) + `index.json`.
- [`progress/traces/`](./progress/traces/m0-adaptive-vram-trace.json): Telemetry traces emitted by `al-rhi` + `al-bench`.
- Main Website: **[`https://anotherlayer.dev/`](https://anotherlayer.dev/)**, published from [`site/`](./site/index.html) (product overview, LayerBench benchmarks, hardware matrix, and quick-start).
- Live Progress Tracker: **[`https://anotherlayer.dev/progress/`](https://anotherlayer.dev/progress/)**, published from [`site/progress/`](./site/progress/index.html) (static source reading from `progress/`, also previewable locally).
- Community & Updates: **[Fluxer Community](https://fluxer.gg/MMCYhEF7)** · **[GitHub Repository](https://github.com/Androtim/AnotherLayer)**

## Conformance & Stress Workload (`LayerBench`)

**[LayerBench](https://github.com/Androtim/LayerBench)** (dual-licensed **MIT / Apache-2.0**, binaries on **[LayerBench v0.4.1](https://github.com/Androtim/LayerBench/releases/tag/v0.4.1)**) is a standalone 720p-4K test and 3D stress suite (`86` checks in `v0.3.0`, `102` checks across `9` suites in `v0.4.0`/`v0.4.1` on Windows, Linux AMD, and Intel Arc; `4K Heavy` matches and beats native Direct3D 12 both with VRAM target off at `71.45-75.9 FPS` vs native `67.5 FPS` and under `80%` VRAM streaming at `65.9-71.8 FPS` / `61.8-65.1 FPS` 1% low vs native `65.7 FPS`, via our zero-dependency SPIR-V 1.5 SSA optimizer `spv_opt.rs`, `36x-37x` faster CPU readbacks, 4 MiB fence-gated memory slabs with `-29%` post-drain straggler memory, hardware `VkQueryPool` GPU timestamps, automatic shader cache version bumps, and `VK_EXT_memory_priority`). Alongside LayerBench, Phase 2 milestones **M10** (DirectX 12 & DX12 Ultimate), **M11** (Open-Source 3D Engines), and **M14** (Heavy Apps & Smoothness) are complete: we verify **26 unmodified official Microsoft DirectX 12 samples** (including ray tracing, mesh shaders, variable-rate shading, and HDR), **26 `bgfx` 3D demos**, **`Godot Engine 4.8-stable`** (heavy `Forward+` `SDFGI` + `GPUParticles3D` + restored shared-atlas `OmniLight3D` shadows at `38.99-39.20 dB` / `SSIM 0.9956-0.9957`, M14 wrap-up scene with `MSAA 4x` + Alpha-to-Coverage, `FSR2 0.75x`, `VoxelGI`, `ReflectionProbe`, `SubViewport`, and `RenderingDevice` compute at `48.91 dB` / `SSIM 0.998404`, shrinking 209 DXIL shaders by `36.8%`, `5.65x` faster CPU recording, and the live Editor), unmodified **`SDL3 v3.4.22`** (`MAE = 0.0`), and **`wgpu-native v29.0.1.1`** (`MAE = 0.0`). Pure-Rust Media Foundation (`IMFSourceReader`, `IMFTransform`/`MFTEnumEx`, `IMFSinkWriter`) and Windows Imaging Component (`windowscodecs.dll`) decoders/encoders handle **WAV (PCM), G.711 (A-law/mu-law), MS-ADPCM, IMA/DVI-ADPCM, FLAC, MP3, and Ogg Vorbis I** audio; **MP4, Y4M, Matroska/WebM (`.mkv`/`.webm`), Ogg, and RIFF/AVI** containers; and **BMP, TGA, PNG, baseline JPEG, and multi-frame GIF** images (plus BMP/PNG encoding). On Linux, **128 unique unmodified open-source Windows binaries** run live natively without Wine or Proton (0 HLE errors, 0 W^X violations, including `node.exe`, `deno.exe`, `bun.exe`, `python.exe`, `go.exe`, `zig.exe`, `hugo.exe`, `cmake.exe`, `curl.exe`, `rclone.exe`, `zola.exe`, `jj.exe`, `actionlint.exe`, `cargo-nextest.exe`, `chezmoi.exe`, `cue.exe`, `oxlint.exe`, `shfmt.exe`, `wasm-tools.exe`, and `yj.exe`), backed by deterministic CPU fuzz hardening across all **7** workspace crates, hardened Wayland/X11/Headless swapchain fallback and `SetWindowPos` resize sync, **relative Wayland mouse input + opt-in pointer lock (PR `#74` by `@Duty188`)**, generic opt-in `plugins/` ABI v1 loader (`--enable-plugins`, strict `plugin.json` + SHA-256 verification, disabled by default), **13 verified GPUs across all 3 vendors** (including RDNA4 **AMD Radeon RX 9070 XT** via `@groknt`, **RTX 3080 Ti** via `@ftgwgames`, and two independent **Intel Arc B580** 12 GB Battlemage passes via `@rafal52` and `@OneRadRedDad` on Issue `#73`), **61 merged community PRs**, and **61+ green CI runs** on `main`.

Run the automated conformance suite directly through AnotherLayer:

```powershell
al-run --exec LayerBench.exe --guest-args "--auto"
```

## Quick Testing (1-Command Hardware Verification)

New to testing? Read the beginner-friendly **[Hardware Testing Guide (`docs/HARDWARE_TESTING.md`)](./docs/HARDWARE_TESTING.md)** (no coding or Rust installation required).

The following diagnostic commands automatically save their output into a gitignored `reports/` folder (override with `--out <path>` / `--capture <path>`, or skip writing files with `--no-save`):

```powershell
# 1. Fast ~10-second check: system readiness + 300-frame live Vulkan window
al-run --quick-test
# -> saves reports/hardware-report.md + reports/demo-capture.png

# 2. Full verification: --quick-test + 30-minute VRAM pressure & recovery soak
al-run --full-test
# -> saves reports/hardware-report.md + reports/demo-capture.png + reports/gpu-soak.json
```

Individual commands also auto-save into `reports/` by default:
- `al-run --compat-report` -> `reports/compat-report.txt`
- `al-run --demo-window` -> `reports/demo-window.txt` + `reports/demo-capture.png`
- `al-gpu-probe --m5-30min-soak` -> `reports/gpu-soak.json`

See [Win64 keyboard input on Linux](./docs/linux-keyboard.md) for typing and keyboard controls on Wayland and X11. A focused DXGI guest window needs no evdev access.

See [Wayland mouse input](./docs/wayland-mouse.md) for Win64 Raw Input, the optional camera lock and the Escape shortcut.

The separate [Linux device probe](./docs/evdev.md) runs a self-test and lists gamepads with `cargo run -p al-hle --bin al-evdev-probe`. Its optional keyboard test reads system-wide input from a selected device.

## Build & Verification

Set `CARGO_TARGET_DIR` inside your local workspace clone to keep build artifacts off the system drive:

```powershell
$env:CARGO_TARGET_DIR = "$PWD\target"
```

If building on Windows with the GNU toolchain (`x86_64-pc-windows-gnu` + MSYS2 `mingw64`):

```powershell
$env:PATH = "C:\msys64\mingw64\bin;" + $env:PATH
cargo +1.98.1-x86_64-pc-windows-gnu run -p xtask -- policy
cargo +1.98.1-x86_64-pc-windows-gnu run -p xtask -- devlog-check
cargo +1.98.1-x86_64-pc-windows-gnu fmt --all -- --check
cargo +1.98.1-x86_64-pc-windows-gnu clippy --workspace --all-targets -- -D warnings
cargo +1.98.1-x86_64-pc-windows-gnu test --workspace
```

Or on standard toolchains (Linux / Windows MSVC / CI):

```bash
cargo run -p xtask -- policy
cargo run -p xtask -- devlog-check
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check licenses
```

## Architecture, Documentation & Starter Issues

- **[Hardware Testing Guide (`docs/HARDWARE_TESTING.md`)](./docs/HARDWARE_TESTING.md)**: Step-by-step, no-coding-needed guide for running `--quick-test`, `LayerBench v0.4.1 --auto`, optional `--full-test`, and submitting `reports/` files via our GitHub issue templates.
- **[Opt-In Plugin SDK (`docs/PLUGIN_SDK.md`)](./docs/PLUGIN_SDK.md)**: Security-first, disabled-by-default `plugins/` C ABI v1 guide (`plugin.json` + SHA-256 verification, `--enable-plugins`, plus standalone C11 sample in [`examples/sample_telemetry_plugin/`](./examples/sample_telemetry_plugin/)).
- **[Architecture & Engineering Handbook (`docs/ENGINEERING_NOTEBOOK.pdf`)](./docs/ENGINEERING_NOTEBOOK.pdf)**: 12-page guide with architecture diagrams, Windows vs. Linux notes, and design trade-offs (`AL-ARCH-001`, Rev 3.3).
- **[Milestone & Hardware Summary (`docs/MILESTONE_SUMMARY.pdf`)](./docs/MILESTONE_SUMMARY.pdf)**: 3-page summary across 13 Windows & Linux GPUs covering all 3 vendors (including first AMD RDNA4 RX 9070 XT via `@groknt`, RTX 3080 Ti via `@ftgwgames`, and dual Intel Arc B580 passes via `@rafal52` & `@OneRadRedDad`), Build 2 Public Alpha (M10, M11 & M14 complete), `LayerBench v0.4.1` (`102/102`, `4K Heavy` beating native DX12 at `71.45-75.9 FPS` off / `65.9-71.8 FPS` at 80% VRAM), 4 MiB fence-gated memory slabs & `VkQueryPool` GPU timestamps, 26 MS DX12 apps + 26 verified `bgfx` captures + `Godot 4.8` shadows (`SSIM 0.9956`) & VoxelGI/MSAA/FSR2/SubViewport wrap-up (`SSIM 0.9984`, `48.91 dB`) + `SDL3` & `wgpu-native` 3D cubes (`MAE = 0.0`), pure-Rust Media Foundation audio/containers (WAV, G.711, ADPCM, FLAC, MP3, Vorbis I; MP4, Y4M, MKV/WebM, Ogg, AVI) & WIC images (BMP, TGA, PNG, JPEG, GIF), 128 unique live Linux Win64 tools, Wayland relative mouse input (PR `#74`), opt-in plugins SDK, 7-crate CPU fuzz suites, 0 external crates, 61+ green CI runs on `main`, and 61 merged community PRs (`AL-SUM-002`, Rev 3.3).
- **[Architecture Decision Records (`docs/decisions/`)](./docs/decisions/README.md)**: Notes on core design choices (zero dependencies, shared Vulkan 1.4 core, adaptive VRAM, native PE64 loader).
- **[Chronological Progress Log (`progress/devlog/` & `https://anotherlayer.dev/progress/`)](./progress/devlog/README.md)**: Daily engineering updates and milestone tracker (also indexed in [`docs/ENGINEERING_NOTEBOOK.md`](./docs/ENGINEERING_NOTEBOOK.md)).
- **[`docs/STARTER_ISSUES.md`](./docs/STARTER_ISSUES.md)**: Scoped starter issues for contributors (Linux AMD RX 7900 XTX, RDNA2 loops, D3D12 parity, endurance soak, XG BC5/BC7 tests, Wayland/X11 WSI).

## Documentation & Governance

- [CHARTER.md](./CHARTER.md): Architecture charter, banned dead ends, and 10-stage milestone gates (`M0`-`M9`).
- [LICENSE](./LICENSE): Version 1.0 Custom Personal-Use & Inbound-PR-Only Source-Available License.
- [CONTRIBUTING.md](./CONTRIBUTING.md): Original-work contribution rules, Lightweight Inbound CLA, PR verification, and credit policy.
- [SECURITY.md](./SECURITY.md): Private vulnerability reporting and zero-tolerance prohibited-content policy.
- [CREDITS.md](./CREDITS.md): Maintainers, contributors, testers, and public specification references.
- [deny.toml](./deny.toml): `cargo-deny` license and dependency allowlist policy.

## Non-Affiliation & Trademark Disclaimer

**AnotherLayer** is an independent interoperability and research software project built from scratch. It has **no affiliation, partnership, sponsorship, or endorsement** with Microsoft, AMD, NVIDIA, Intel, Khronos Group, or any other hardware or software vendor. All third-party product, API, architecture, and company names appear strictly as plain-text technical references for compatibility documentation and hardware verification, and remain the trademarks of their respective owners.

AnotherLayer enforces a strict **zero-keys, zero-decryption, and zero-proprietary-files** rule: this repository contains zero encryption or signing keys, zero decryption or copy-protection bypass routines, and zero third-party copyrighted binaries, assets, shaders, or proprietary SDK headers.
