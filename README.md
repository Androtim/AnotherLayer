# AnotherLayer

<img src="./site/anotherlayer-logo.svg" alt="AnotherLayer logo" width="88" align="right" />

**AnotherLayer** is a Windows and Linux compatibility layer for 64-bit software, written in Rust with no external dependencies.

> **Naming & Alpha Releases:** The project name is **AnotherLayer**, with public alpha releases named **`AnotherLayer Build 1`**, **[`Build 2`](https://github.com/Androtim/AnotherLayer/releases/tag/build-2)**, **`Build 3`**, and so on via [`progress/config.json`](./progress/config.json). Workspace crates and CLI binaries use the `al-*` prefix (`al-core`, `al-run`, etc.).

> **How this project is built:** AnotherLayer is human-directed and developed with AI coding agents, backed by human code review, community PRs, and strict automated verification. Every change must pass zero-dependency checks (`0` external crates in `AnotherLayer` and `LayerBench`), Rust compiler/clippy gates, bit-exact reference tests (such as comparing DirectX 12 output against native Windows and video/audio codecs against `ffmpeg`), and real hardware testing across NVIDIA, AMD, and Intel Arc GPUs.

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
- Main Website: **[`https://anotherlayer.dev/`](https://anotherlayer.dev/)**, published from [`site/`](./site/index.html) (product overview, interactive LayerBench v0.4.1 & v0.3.0 charts, inline [`/handbook/`](https://anotherlayer.dev/handbook/) reader, 15-GPU hardware matrix, and quick-start).
- Companion Desktop Launcher: **[`AnotherLayer-Launcher`](https://github.com/Androtim/AnotherLayer-Launcher)** (`MIT OR Apache-2.0`, latest **`v0.1.4-alpha.1`**, Tauri v2 companion reading live banners and plugin info from [`site/launcher/catalog.json`](./site/launcher/catalog.json)).
- Live Progress Tracker: **[`https://anotherlayer.dev/progress/`](https://anotherlayer.dev/progress/)**, published from [`site/progress/`](./site/progress/index.html) (static source reading from `progress/`, also previewable locally).
- Community & Updates: **[Fluxer Community](https://fluxer.gg/MMCYhEF7)** · **[GitHub Repository](https://github.com/Androtim/AnotherLayer)**

## Conformance & Stress Workload (`LayerBench`)

**[LayerBench](https://github.com/Androtim/LayerBench)** (dual-licensed **MIT / Apache-2.0**, binaries on **[LayerBench v0.4.1](https://github.com/Androtim/LayerBench/releases/tag/v0.4.1)**) is a standalone 720p-4K test and 3D stress suite (`86` checks in `v0.3.0`, `102` checks across `9` suites in `v0.4.0`/`v0.4.1` on Windows, Linux AMD, and Intel Arc). On the latest Pre-Build 4 RTX 4060 Ti check (**Entry `#242`**), `LayerBench v0.4.1` passes **`102/102`** checks (`SSIM 0.9996`, `0` HLE errors, `0` W^X violations, `0` COM leaks): **Standard 4K RT OFF** reaches **`682.1` vs `396.8 FPS` (`+72%` vs native D3D12)**, **Heavy 1440p RT ON** reaches **`98.3` vs `94.1 FPS` (`104%`)**, and **Heavy 4K RT ON** runs at **`56.4` vs `68.8 FPS` (`82%` of native D3D12)** (single-run capture; earlier Entry `#160`/`#169` 3-run warm medians remain documented in the Handbook). Phase 2 milestones **M10**, **M11**, and **M14** are complete (`26` MIT MS DX12 samples, `26` `bgfx` demos, `Godot 4.8` shadows `SSIM 0.9956` & wrap-up `SSIM 0.9984`, `SDL3 v3.4.22` & `wgpu-native v29.0.1.1` at `MAE = 0.0`). Our built-from-scratch pure-Rust media, 2D, crypto, and COM stack (`0` external crates in `Cargo.lock`) now covers bit-exact **8-bit and 10-bit `P010`** decoding across all four major video codecs (**H.264 High10, HEVC Main10, VP9 Profile 2, AV1 10-bit**), **HDR10 (PQ ST.2084) / HLG BT.2020-to-BT.709 tone-mapping** & MP4/WebM HDR metadata (`colr`/`cLLI`/`mDCv`/`Colour`), `IMFDXGIDeviceManager`/`IMFDXGIBuffer`, multi-track A/V seek/sync, **Opus** RFC 6716 precision (`36/36` exact sample counts, `+0.98` Hybrid/SILK, `+0.91` CELT), real **AAC-LC** / Vorbis / MP3 / FLAC / WAV, **`XAudio2` + `X3DAudio`** with **live Linux `IXAudio2` playback (`PR #78`)**, WIC **lossy + lossless `WebP` / TIFF / ICO / PNG / JPEG / GIF**, **`dwrite.dll`** real OS font discovery, **`d2d1.dll`** radial gradients/AA/clips, **`oleaut32.dll`**, **`MSVCP140.dll`**, and **`bcrypt.dll`** asymmetric crypto (ECDSA/ECDH P-256, RSA 512-4096, HKDF/SP800-108/TLS PRF). On Linux, **1,090 unique unmodified permissive Windows CLI tools** and **21 live pixel-verified Windows desktop GUI apps** run natively without Wine or Proton (including `Alacritty`, `Lite-XL`, `Neovide`, `WezTerm -- /bin/sh`, `Lapce`, `objdiff`, `JereIDE`, `Rio`, `FlashTester`, `Oculante`, `Ferrite`, `SpotiFast`, and `GridCraft`), hardened by **37,700+ deterministic mutation fuzz cases** across all 6 workspace crates (`0` panics), **15 verified real GPUs** across NVIDIA, AMD (including `vl4d`'s Windows 11 RX 6800 16 GB at `279.67 FPS` + 30-min soak PASS), and Intel Arc, and **68 merged community PRs** (through `PR #81` + Launcher `PR #2`).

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
- **[Architecture & Engineering Handbook (`docs/ENGINEERING_NOTEBOOK.pdf`)](./docs/ENGINEERING_NOTEBOOK.pdf)**: 12-page guide with architecture diagrams, Windows vs. Linux notes, and design trade-offs (`AL-ARCH-001`, Rev 3.8; also readable inline at [`https://anotherlayer.dev/handbook/`](https://anotherlayer.dev/handbook/)).
- **[Milestone & Hardware Summary (`docs/MILESTONE_SUMMARY.pdf`)](./docs/MILESTONE_SUMMARY.pdf)**: 3-page summary across **15 Windows & Linux GPUs** covering all 3 vendors (including `vl4d`'s Windows 11 RX 6800 16 GB at `279.67 FPS` + 30-min soak PASS, AMD RDNA4 RX 9070 XT, RTX 3080 Ti, desktop Intel Arc B580, and handheld **Intel Arc B390** OneXPlayer 3), Build 3 Public Alpha & Pre-Build 4 verification (`Entry #242`), **1,090 live Linux Win64 CLI tools**, **21 pixel-verified desktop GUI apps**, 10-bit `P010` H.264/HEVC/VP9/AV1 + HDR10/HLG tone-mapping, Opus RFC 6716 precision, pure-Rust `bcrypt.dll` & `MSVCP140.dll`, **37,700+ deterministic fuzz cases**, companion launcher **`v0.1.4-alpha.1`** ([`docs/LAUNCHER_CATALOG.md`](./docs/LAUNCHER_CATALOG.md)), and **68 merged community PRs** (`AL-SUM-002`, Rev 3.8).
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
