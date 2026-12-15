# ReXS

**ReXS** is a clean-room Windows and Linux compatibility layer built from scratch against public hardware and API specifications.

## Workspace Layout

| Crate | Purpose |
| :--- | :--- |
| [`xtask`](./xtask) | Clean-room policy enforcement (`policy`), banned-origin/secret/license checks, and repo tooling. |
| [`crates/rexs-core`](./crates/rexs-core) | Shared build metadata, structured `RexsError` types, platform capability summaries, and telemetry records. |
| [`crates/rexs-loader`](./crates/rexs-loader) | Clean-room PE32+ (PE64) header, section, exception directory, and import table parser. |
| [`crates/rexs-rhi`](./crates/rexs-rhi) | Thin graphics backend traits (Vulkan 1.3/1.4 + D3D12), memory ownership classes, and closed-loop adaptive VRAM controller. |
| [`crates/rexs-bench`](./crates/rexs-bench) | Clean-room JSON benchmark/telemetry report schema (`schema_version: 1`) and frame-time statistics calculator. |

## Build & Verification

Set `CARGO_TARGET_DIR` inside the workspace to keep build artifacts off the system drive:

```powershell
$env:CARGO_TARGET_DIR = "D:\ReXS\target"
```

If building on Windows with the GNU toolchain (`x86_64-pc-windows-gnu` + MSYS2 `mingw64`):

```powershell
$env:PATH = "C:\msys64\mingw64\bin;" + $env:PATH
cargo +1.98.1-x86_64-pc-windows-gnu run -p xtask -- policy
cargo +1.98.1-x86_64-pc-windows-gnu fmt --all -- --check
cargo +1.98.1-x86_64-pc-windows-gnu clippy --workspace --all-targets -- -D warnings
cargo +1.98.1-x86_64-pc-windows-gnu test --workspace
```

Or on standard toolchains (Linux / Windows MSVC / CI):

```bash
cargo run -p xtask -- policy
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check licenses
```

## Documentation & Governance

- [CHARTER.md](./CHARTER.md) — Clean-room architecture charter, banned dead ends, and milestone gates (`M0`–`M6`).
- [LICENSE](./LICENSE) — Draft v1 Custom Personal-Use & Inbound-PR-Only Source-Available License.
- [CONTRIBUTING.md](./CONTRIBUTING.md) — Clean-room provenance rules, Lightweight Inbound CLA, PR verification, and credit policy.
- [CREDITS.md](./CREDITS.md) — Maintainers, contributors, testers, and public specification references.
- [deny.toml](./deny.toml) — `cargo-deny` license and dependency allowlist policy.
