# AnotherLayer

<img src="./site/anotherlayer-logo.svg" alt="AnotherLayer logo" width="88" align="right" />

**AnotherLayer** is a Windows and Linux compatibility layer for 64-bit software, written in Rust with no external dependencies.

> **Naming & Alpha Releases:** The project name is **AnotherLayer**, with public alpha releases named **`AnotherLayer Build 1`**, **`Build 2`**, **`Build 3`**, and so on via [`progress/config.json`](./progress/config.json). Workspace crates and CLI binaries use the `al-*` prefix (`al-core`, `al-run`, etc.).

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

**[LayerBench](https://github.com/Androtim/LayerBench)** (dual-licensed **MIT / Apache-2.0**, binaries on **[LayerBench Releases](https://github.com/Androtim/LayerBench/releases)**) is a standalone 720p-4K test and 3D stress suite (`86` checks in `v0.3.0`, `102` checks in `v0.4.0` across Windows and Linux AMD RADV). Alongside LayerBench, we test **26 unmodified MIT Microsoft DirectX-Graphics-Samples apps** (13 raster/compute/async-compute/GS/fullscreen, 4 Hardware DXR 1.0/1.1 incl. Procedural Geometry and Library Subobjects, 2 DX12 Ultimate Mesh/Amplification Shaders, 3 VRS/HDR/Wave, and 4 Memory/Streaming/Depth-Bounds apps, with `D3D11On12`/`Direct2D`/`DirectWrite` UI overlays), **26 verified `bgfx` captures** (all 26 prebuilt samples passing with 0 HLE errors; side-by-side tests proved `09-hdr` rainbow bunny and `21-deferred` red depth preview quad match native D3D12 &amp; Vulkan identically; fixed `08-update` `U_BORDER`/`V_BORDER` via `VK_EXT_custom_border_color` at 656.8 FPS, plus `12-lod` 797.3 FPS, `15-shadowmaps-simple`, `16-shadowmaps`, `31-rsm`, `33-pom`, `36-sky`, `38-bloom`, `19-oit`, `20-nanovg`, `24-nbody`, `32-particles`, `05-instancing`, `06-bump`, `18-ibl`, `14-shadowvolumes`, `13-stencil`), and **`Godot Engine 4.8-stable`** (`mobile` and `forward_plus` shadow-mapped 3D PBR matching native D3D12 + **full live sandboxed Godot 4.8 Editor** at `2560x1411` over Vulkan 1.4 on Windows; unmodified 159.7 MB `Godot_v4.8-stable_win64.exe` running `--version`, `--headless --quit`, `--import`, and a full headless GDScript scene natively on Linux x86_64 via `al-run --no-gpu` with 0 Wine/Proton), alongside **100% standalone Linux HLE import coverage (`unresolved=0`) across 7 unmodified open-source Windows x64 binaries** (`Godot 4.8` `725/725`, `SDL3.dll` `360/360`, `Alacritty.exe` `281/281`, `raylib.dll` `217/217`, `jq-windows-amd64.exe` `214/214`, `wgpu_native.dll` `142/142`, `rg.exe` `132/132`) and **live native Linux execution** (`Godot 4.8`, `Alacritty 0.17.0` `--version` in `100.19 ms`, `rg.exe` 5/5 search, `jq-1.8.2`), backed by `VK_EXT_custom_border_color`, typeless/packed format sizes, attachmentless `ClusterRender` render bounds, non-uniform CF `DXOP_SAMPLE_CMP` &amp; `DXOP_FIRSTBIT_HI`/`SHI` lowering, PE64 Load Config &amp; delay-load parsers (`al-inspect --load-config --delay-imports`), automatic `/GS` `SecurityCookie` init, `crypt32` Base64/Hex, `wintrust`/`imagehlp` PE checksums, offline sandboxed `userenv`/`netapi32`/`dnsapi`/`winhttp`/`wininet`/`secur32`/`sspicli` (zero host network or credential access), `xinput` capabilities (`#65`), Wayland focus-loss key release (`#66`), structured DXIL SRV metadata (`#63`), `ID3D12GraphicsCommandList7::Barrier` -&gt; `vkCmdPipelineBarrier2`, `PsoPrewarmer` (`ALPW`), `mfplat_com`, `d3dcompiler_47`/`version.dll`/`bcrypt.dll`, x64 SEH thunks, SM5 tessellation, Linux X11/XCB pointer fallback, Agility SDK, and opt-in `--enable-plugins` / `--prewarm-manifest` CLI flags.

Run the automated conformance suite directly through AnotherLayer:

```powershell
al-run --exec LayerBench.exe --guest-args "--auto"
```

## Quick Testing (1-Command Hardware Verification)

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

The [Linux input probe](./docs/evdev.md) prints gamepad diagnostics and optional keyboard test results to the terminal. Run `cargo run -p al-hle --bin al-evdev-probe` for the self-test and gamepad list.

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

- **[Architecture & Engineering Handbook (`docs/ENGINEERING_NOTEBOOK.pdf`)](./docs/ENGINEERING_NOTEBOOK.pdf)**: 12-page guide with architecture diagrams, Windows vs. Linux notes, and design trade-offs (`AL-ARCH-001`, Rev 2.8).
- **[Milestone & Hardware Summary (`docs/MILESTONE_SUMMARY.pdf`)](./docs/MILESTONE_SUMMARY.pdf)**: 3-page summary across 10 Windows & Linux GPUs, 26 MS DX12 apps + 26 verified `bgfx` captures (native D3D12/Vulkan parity + `VK_EXT_custom_border_color`) + Godot 4.8 (`forward_plus`/`mobile` shadows + full live sandboxed Editor + native Linux headless), 100% standalone Linux HLE coverage across 7 unmodified Win64 binaries (`Godot 4.8`, `SDL3.dll`, `Alacritty.exe`, `raylib.dll`, `jq`, `wgpu_native.dll`, `rg.exe`) + live native Linux CLI execution, PE64 Load Config &amp; delay-load parsers (`al-inspect`), automatic `/GS` `SecurityCookie` init, `crypt32`, `wintrust`/`imagehlp`, offline `userenv`/`netapi32`/`dnsapi`/`winhttp`/`wininet`/`secur32`, 0 external crates, and 54 merged community PRs (`AL-SUM-002`, Rev 2.8).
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
