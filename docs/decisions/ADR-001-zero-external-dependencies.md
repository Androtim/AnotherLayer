# ADR-001: Zero External Dependencies (Pure Rust Standard Library)

| Field | Value |
| :--- | :--- |
| **Status** | Accepted |
| **Date** | 2026-12-16 |
| **Scope** | Entire workspace (`al-core`, `al-loader`, `al-rhi`, `al-shader`, `al-hle`, `al-runtime`, `al-bench`, `xtask`) |

## Context

Compatibility layers sit directly between unmodified 64-bit executables, system memory, graphics drivers, and user files. Typical Rust graphics and systems projects pull in dozens or hundreds of third-party crates for binary parsing, Vulkan bindings, math, serialization, and OS hooks. Each external dependency adds compile time, licensing review overhead, transitive security exposure, and version churn across Windows and Linux toolchains.

## Decision

AnotherLayer is written exclusively against the Rust standard library (`std`) and direct OS/Vulkan C ABI bindings authored in-house. Every binary parser (PE64), shader translator (DXBC, DXIL, RDNA2 to SPIR-V 1.4), JSON telemetry writer, and OS bridge lives inside the 8 workspace crates with **zero external crates** in `Cargo.lock`, enforced automatically by `xtask policy` and `deny.toml`.

## Alternatives Considered

- **Standard community crate stack** (`ash`, `goblin`, `serde`, `windows-rs`, `nix`): Faster initial boilerplate, but introduces hundreds of transitive packages, slower cold builds, and external churn outside our control.
- **Wrapping C/C++ libraries** (`spirv-cross`, `vma`, `libdxil`): Mixes build systems (CMake/MSVC/GCC) across platforms and complicates strict licensing and source-audit rules.

## Trade-Offs

- **Upfront implementation effort:** We write and maintain our own PE64 parser, SPIR-V emitter, Vulkan FFI tables, and JSON emitters directly from published Khronos, Microsoft, and AMD specifications.
- **Long-term payoff:** Cold builds stay fast and deterministic, `Cargo.lock` contains zero third-party crate risks, licensing stays crystal clear, and every line of the runtime can be audited in one repository.
