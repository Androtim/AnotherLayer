# ADR-004: Built-In PE64 Loader & Win64-to-Linux Bridge Instead of Wine/Proton

| Field | Value |
| :--- | :--- |
| **Status** | Accepted |
| **Date** | 2026-12-16 |
| **Scope** | Binary loading, memory protection, calling conventions, and OS shims (`al-loader`, `al-runtime`, `al-hle`) |

## Context

Running unmodified 64-bit Windows executables across both Windows and Linux requires unpacking PE64 sections, applying ASLR relocations, setting up thread-local storage (`TLS`) and exception unwind tables, and translating Win64 API calls. Relying on an external compatibility suite such as Wine or Proton would tie AnotherLayer to millions of lines of external C code, separate DLL search paths, and Linux-only assumptions.

## Decision

AnotherLayer implements a **from-scratch PE64 loader and runtime binder** in pure Rust. Sections unpack on 64 KB boundaries and lock under strict `W^X` permissions (never writable and executable simultaneously), rare CPU instructions are rewritten upfront using unwind tables, and on Linux a dedicated Win64-to-Linux calling bridge swaps register slots (`RCX/RDX/R8/R9` to `RDI/RSI/RDX/RCX/R8/R9`) and configures the Windows thread block (`GS`) cleanly in native execution—with zero software CPU emulation loops.

## Alternatives Considered

- **Wrapping Wine or Proton:** Immediate coverage of legacy Win32/COM quirks, but breaks our zero-dependency goal, blurs source accountability, and adds heavy external packaging overhead.
- **Software CPU emulation / dynamic binary translation:** Needed for cross-architecture hosts (such as ARM), but introduces major runtime overhead when both host and guest are x86-64.

## Trade-Offs

- **Incremental API shim surface:** Windows system libraries and API-Set forwards must be implemented and tested directly as real executables exercise them.
- **Speed, safety, and unity:** Windows and Linux share the exact same loader and sandboxed file/loopback boundaries, executing official MSVC `LayerBench.exe` binaries natively on Linux x86-64 (209/209 imports resolved, 0 crashes).
