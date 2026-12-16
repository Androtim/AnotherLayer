# AnotherLayer

<img src="./site/anotherlayer-logo.svg" alt="AnotherLayer logo" width="88" align="right" />

**AnotherLayer** is an independent Windows and Linux compatibility layer built from scratch against public hardware and API specifications.

> **Naming & Beta Releases:** The project name is **AnotherLayer**, with public beta releases named **`AnotherLayer Build 1`**, **`Build 2`**, **`Build 3`**, and so on via [`progress/config.json`](./progress/config.json). Internal Rust workspace crate names (`rexs-*`) and CLI binaries (`rexs-*`) stay unchanged so contributor forks, Cargo commands, and CI workflows keep working smoothly.

## Workspace Layout

| Crate | Purpose |
| :--- | :--- |
| [`xtask`](./xtask) | Repository policy enforcement (`policy`), progress/devlog schema validation (`devlog-check`), and repo tooling. |
| [`crates/rexs-core`](./crates/rexs-core) | Shared build metadata, structured `RexsError` types, platform capability summaries, and telemetry records. |
| [`crates/rexs-loader`](./crates/rexs-loader) | From-scratch PE32+ (PE64) header, section, exception directory, and import table parser. |
| [`crates/rexs-rhi`](./crates/rexs-rhi) | Thin graphics backend traits (Vulkan 1.3/1.4 + D3D12), memory ownership classes, and closed-loop adaptive VRAM controller. |
| [`crates/rexs-shader`](./crates/rexs-shader) | RDNA2 (`GFX10.3`) decoder, SSA IR, pre-CFG `Wave64 -> Wave32` / WWM lowering, RayQuery, loops, and SPIR-V 1.5 emitter. |
| [`crates/rexs-hle`](./crates/rexs-hle) | Win64 API-Set & GDK runtime shims (full non-security symbol coverage across dozens of system libraries), XG layout, FidelityFX, audio APU, and BVH builder. |
| [`crates/rexs-runtime`](./crates/rexs-runtime) | Live `W^X` PE64 virtual memory mapper, `.reloc`/TLS/`.pdata` binder, and Win64 ABI IAT trampolines. |
| [`crates/rexs-bench`](./crates/rexs-bench) | Independent JSON benchmark/telemetry report schema (`schema_version: 1`) and paired `A-B-B-A` statistics calculator. |

## Progress Tracking & Live Dashboard (`progress/` & `site/`)

- [`progress/config.json`](./progress/config.json) — Display branding (`display_name`, `release_name: "AnotherLayer"`, `first_beta_release: "AnotherLayer Build 1"`), current milestone stage, and hardware rig definitions.
- [`progress/milestones.json`](./progress/milestones.json) — 10-stage gate ledger from `M0` through `M9` (**`AnotherLayer Build 1`** beta, followed by `Build 2`, `Build 3`, ...).
- [`progress/devlog/`](./progress/devlog/README.md) — Structured daily engineering logs (`YYYY-MM-DD.json`) + `index.json`.
- [`progress/traces/`](./progress/traces/m0-adaptive-vram-trace.json) — Synthetic unit-harness telemetry traces emitted by `rexs-rhi` + `rexs-bench`.
- Live Progress Tracker: **[`https://progress.minixs.dev/`](https://progress.minixs.dev/)** — published from [`site/`](./site/index.html) (static source reading from `progress/`, also previewable locally).
- Community & Updates: **[Fluxer Community](https://fluxer.gg/ZHNO0Lmx)** · **[GitHub Repository](https://github.com/Androtim/AnotherLayer)**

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

## Engineering Notebook & Collaborator Starter Issues

- [`docs/ENGINEERING_NOTEBOOK.md`](./docs/ENGINEERING_NOTEBOOK.md) — Chronological, append-only low-level developer lab notebook covering early bring-up (`M0`–`M4`) with verified RTX 4060 Ti telemetry, citations, and credits.
- [`docs/ENGINEERING_NOTEBOOK.pdf`](./docs/ENGINEERING_NOTEBOOK.pdf) — Print-ready PDF edition with crisp inline vector SVG diagrams (`< 800 KB`).
- [`docs/STARTER_ISSUES.md`](./docs/STARTER_ISSUES.md) — Scoped collaborator starter issues ready for public opening (Linux AMD RX 7900 XTX, RDNA2 loops, D3D12 parity, endurance soak, XG BC5/BC7 tests, Wayland/X11 WSI).

## Documentation & Governance

- [CHARTER.md](./CHARTER.md) — Architecture charter, banned dead ends, and 10-stage milestone gates (`M0`–`M9`).
- [LICENSE](./LICENSE) — Version 1.0 Custom Personal-Use & Inbound-PR-Only Source-Available License.
- [CONTRIBUTING.md](./CONTRIBUTING.md) — Original-work contribution rules, Lightweight Inbound CLA, PR verification, and credit policy.
- [SECURITY.md](./SECURITY.md) — Private vulnerability reporting and zero-tolerance prohibited-content policy.
- [CREDITS.md](./CREDITS.md) — Maintainers, contributors, testers, and public specification references.
- [deny.toml](./deny.toml) — `cargo-deny` license and dependency allowlist policy.

## Non-Affiliation & Trademark Disclaimer

**AnotherLayer** is an independent interoperability and research software project built from scratch. It has **no affiliation, partnership, sponsorship, or endorsement** with Microsoft, AMD, NVIDIA, Intel, Khronos Group, or any other hardware or software vendor. All third-party product, API, architecture, and company names appear strictly as plain-text technical references for compatibility documentation and hardware verification, and remain the trademarks of their respective owners.

AnotherLayer enforces a strict **zero-keys, zero-decryption, and zero-proprietary-files** rule: this repository contains zero encryption or signing keys, zero decryption or copy-protection bypass routines, and zero third-party copyrighted binaries, assets, shaders, or proprietary SDK headers.
