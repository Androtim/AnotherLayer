# ReXS (→ XBuild) Architecture Charter

> **Scope & Design Basis:** Standalone architecture and engineering charter for **ReXS** (working engineering codename during `M0`–`M8`; public product name **XBuild**, starting with beta **`XBuild Build 1`**, followed by `Build 2`, etc. at `M9`), a Windows + Linux compatibility layer built from scratch. Grounded strictly in public hardware/API specifications and empirical hardware verification.

---

## 1. Original-Work Rule #0 & Governance Guarantees

1. **Zero-Line Inheritance Firewall:** Zero source lines, zero copied helper functions, zero shader-replacement directories, zero proprietary binary constant tables, and zero proprietary title assets or names may enter this repository.
2. **Strict Separation Between Inspection & Implementation:**
   - **Interface Inspection:** Inspects executables only at binary/runtime boundaries using neutral static/trace inspection tools and emits neutral interface specifications into `specs/`.
   - **From-Scratch Implementation:** Reads only `specs/`, this repository, and official vendor manuals (Microsoft PE/COFF & DirectX-Specs, Khronos Vulkan 1.3/1.4 & SPIR-V, AMD RDNA ISA manuals).
3. **Mandatory Specification Tags:** Every PE/ABI struct, ISA opcode table, or graphics extension constant carries an adjacent `// Spec: <Official Vendor URL or specs/<id>>` comment.
4. **Automated Enforcement (`xtask policy` + `cargo-deny`):**
   - `cargo run -p xtask -- policy` rejects banned origin strings, proprietary title identifiers, shader-replacement paths, legacy binary table references, GPL/copyleft license markers in manifests/lockfiles, blobs `> 1 MB`, and secret patterns.
   - `cargo-deny` (`deny.toml`) enforces a strict permissive dependency allowlist (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `Unicode-3.0`) and blocks GPL/LGPL/AGPL/SSPL propagation.
   - Fast day-to-day builds use `[profile.fast]` (`incremental = true`, `debug = 1`), reserving heavy optimization/LTO for promoted release/benchmark builds.

---

## 2. Target Platforms & Workspace Architecture

ReXS targets **Windows x86-64** and **Linux x86-64** with a strict acyclic workspace dependency DAG:

- `crates/rexs-core` — Leaf shared crate: build metadata, structured `RexsError`, platform/ISA capability summaries, and lossless telemetry records.
- `crates/rexs-loader` — From-scratch PE32+ parser, RVA mapper, import/exception directory inspection, and (M1+) static TLS + eager `.pdata` AMD-ISA rewriter (`clzero`, `insertq`, `extrq`, `wait` -> native x86-64/SSE2 thunks).
- `crates/rexs-rhi` — Thin graphics abstraction (`rexs-rhi`) unifying a **Vulkan 1.3/1.4** cross-platform backend (Windows + Linux `winevulkan`/WSI) and a **D3D12** Windows reference oracle, plus live memory-budget telemetry and closed-loop adaptive VRAM control.
- `crates/rexs-bench` — From-scratch JSON benchmark & telemetry schema (`schema_version: 1`) and statistical summary engine (`mean`, `p50`, `p95`, `p99`, `1% low`, `0.1% low`, frame-time stability). Runs strictly out-of-process from any runtime binary.
- `xtask` — Repository policy verification (`policy`) and automation tasks.

*(Additional runtime crates — `abi`, `mem`, `shader`, `formats`, `d3d12x`, `hle`, `app` — are introduced only when milestone gates unlock them, with zero orphaned workspace crates.)*

---

## 3. Thin `rexs-rhi` Seam (Vulkan 1.3/1.4 + D3D12)

| Capability | `D3D12` (Windows Reference Oracle) | `Vulkan 1.3/1.4` (Primary Cross-Platform: Windows + Linux) |
| :--- | :--- | :--- |
| **Descriptor Binding** | Bounded shared buffer table + SM 6.6 `ResourceBindingTier >= 3` direct indexing with monotone fence epochs. | Core Vulkan 1.2/1.3 **`VK_EXT_descriptor_indexing`** (`updateAfterBind` + `partiallyBound` + `runtimeDescriptorArray`) + **`VK_KHR_buffer_device_address`** + **`VK_KHR_push_descriptor`**. |
| **Push Constants / Root Args** | Native 64-DWORD (`256 B`) root signature arguments. | Strictly cap `vkCmdPushConstants` at Vulkan's **`128 B` guaranteed floor**; spill excess user data and 64-bit root descriptors into ring-allocated BDA uniform buffers. |
| **Mid-List Sync & Indirects** | Native inline wait/write semantics. | Slice command lists at inline wait/write boundaries and chain via **`VK_KHR_timeline_semaphore`** (`vkQueueSubmit2`); pre-clamp indirect counts/dispatches via compute before DGC. |
| **Ray Tracing** | Native DXR 1.1 (`SM >= 6.5`) inline `RayQuery` with prebuild budget checks. | `VK_KHR_ray_query` + `VK_KHR_acceleration_structure` with fence-serialized non-sparse AS storage. |
| **Swapchain & Present** | `IDXGISwapChain3`/`4` flip-model with explicit lifecycle resize. | **Windows:** `IDXGISwapChain3`/`4` + `VK_KHR_external_memory_win32` / `VK_KHR_external_semaphore_win32` bridge (preserving MPO, HDR10, VRR, frame gen). **Linux:** `winevulkan` / native WSI. |

---

## 4. GPU VA Page Table & Closed-Loop Adaptive Memory Architecture

### 4.1 2-Level `64 KiB` GPU VA Page Table
Guest shaders embed raw 64-bit GPU virtual addresses inside constant buffers, structured buffers, and raytracing instance descriptors. ReXS maps guest `u64` GPUVAs to host `VkDeviceAddress` / D3D12 GPUVAs via a shared **2-level `64 KiB` page table** backed by pinned buffer memory, with a fast-path single-arena base rebase and explicit bounds checking returning `(0, 0, 0, 0)` on out-of-bounds reads.

### 4.2 Strict 5-Class Directional Ownership
CPU->GPU uploads and GPU->CPU readbacks never share a single WC ReBAR heap:
1. `CpuPrivate` — Host RAM (cached RW) for title heap shadows and loader metadata.
2. `GpuPrivate` — `DEVICE_LOCAL` VRAM only for static buffers, textures, render targets, and BVHs.
3. `Upload` — Write-combined ReBAR (`DEVICE_LOCAL | HOST_VISIBLE`) when live headroom permits, otherwise host staging ring; **strictly CPU write-only**.
4. `Readback` — `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` RAM; **never** placed in WC ReBAR.
5. `CoherentAliased` — Discrete `DEVICE_LOCAL` + host shadow with dirty-page tracking (`MEM_WRITE_WATCH` on Windows; `PAGEMAP_SCAN`/`mprotect` on Linux), or zero-copy on UMA APUs.

### 4.3 Closed-Loop Adaptive VRAM Control (Zero Static Cliffs)
- Never branch on hardcoded VRAM capacity cliffs (e.g., `< 8 GiB` or `< 12 GiB` magic offsets) or pin static upload pools from boot-time snapshots alone.
- Continuously sample live `IDXGIAdapter3::QueryVideoMemoryInfo` / `VK_EXT_memory_budget` utilization (`used / budget`) with EMA smoothing and bidirectional hysteresis bands, paired with `VK_EXT_memory_priority` and `VK_EXT_pageable_device_local_memory`.
- Drive three bidirectional actuators smoothly as load rises or falls:
  1. Timeline-semaphore transient RT/scratch aliasing;
  2. Demand-retired idle placed pools (releasing overflow handles outside locks);
  3. Clamped memory-budget reporting upstream so streaming subsystems trim gracefully under external VRAM pressure and recover full quality symmetrically when pressure subsides.

---

## 5. Shader Compiler Pipeline (Mandatory Pass Order)

```text
Decode (RDNA2/GFX10.3)
  -> ABI/Metadata Recovery & Stage De-Merger (NGG, LS+HS, ES+GS)
  -> Typed SSA IR
  -> 2-Level 64 KiB VA-Table Lowering & Whole-Wave Hoisting (WWM)
  -> Target- & Stage-Aware Wave64 -> Wave32 Legalizer
  -> CFG Structurizer (OpSelectionMerge / OpLoopMerge)
  -> Uniform-Guarded Safe IR Optimizations
  -> Dual Backend Emit (SPIR-V [primary] / DXIL [oracle])
```

- **AMD RDNA2/3/4:** Request native `requiredSubgroupSize = 64` via `VK_EXT_subgroup_size_control` where supported.
- **Wave32 Targets:** Compute shaders legalize cross-32-lane operations via uniform-hoisted LDS + `OpControlBarrier(Workgroup)` (never inside divergent branches); fragment shaders avoid LDS/workgroup barriers via `(lo, hi)` unrolling or audited pattern lowering.
- **Validation:** 100% `spirv-val` pass rate + GPU Differential ISA Oracles (`MAD -0.0`, `OP_SEL`, NaN/denorms, `v_cvt_pkrtz_f16_f32`, cross-half ballots, divergent LDS) verified across `D3D12` and `Vulkan` on identical GPU LUIDs.

---

## 6. Banned Dead Ends Registry (14 Items)

Do not re-introduce any of the following empirically falsified approaches without a written hypothesis and isolated paired `ABBA` proof:

| # | Banned Approach | Failure Mode | Required Alternative |
| :--- | :--- | :--- | :--- |
| **1** | **Non-copy Heap Compaction (`TEX_COMPACT`)** | Descriptor-pinned blocks (`99%+`) prevent heap reclaim while growing total heaps. | Decouple descriptor indirection & fence-epoch lifetimes before compaction. |
| **2** | **Block-First Lease Compaction** | Stalls throughput and worsens `p99` frame times with zero net heap reclaim. | Bounded `32 MiB` placed reuse + `4 KiB` small pools + epoch sweeps. |
| **3** | **Doubling Sparse VA Cap (`512 -> 1024 MiB`)** | Spikes reservations, VRAM, and working set while degrading FPS and `p99`. | Keep virtual caps tight; reclaim via timeline-fenced aliasing & budget feedback. |
| **4** | **`16 / 32 MiB` Sparse Tile Granularity** | Minimal peak saving (`~16 MiB`) with `+50%` sparse map latency spike. | Use `64 MiB` sparse tiles; apply `4 KiB` alignment strictly to non-sparse placed pools. |
| **5** | **Blind Helper Thread Scaling (`6 -> 8` workers)** | Adds private RAM and worsens `p99` without reducing GPU idle time. | Eliminate lock contention, coalesce barriers, and track static read-masks. |
| **6** | **Fixed Write-Watch Gap & Parallel Scan Helper** | Syscall/lock contention regresses scan time (`+9%`). | Single-owner dynamic range coalescing with `64 KiB` page strictness. |
| **7** | **Remembered Clean Indices & Double Sift** | Redundant tracking regresses mixed workloads (`+4%` per frame). | Single-pass dirty-span filtering. |
| **8** | **Unsafe Loop-Hoisted Descriptor Loads** | Hoisting guarded conditional handles past predicates breaks correctness. | Hoist resource/descriptor loads only when uniform execution equivalence is proven. |
| **9** | **Book-Only Pipeline Deferral** | Title creation paths still compile cold PSOs, increasing total builds & startup time. | Hook the single authoritative PSO factory with demand-filtered active catalogs. |
| **10** | **Static VRAM `if/else` Cliffs & Local Pool Triggers** | Hardcoded `< 8 / < 12 GiB` offsets and boot-time pins cause OOMs or permanent mip blur. | Closed-loop adaptive controller driven by live DXGI / `VK_EXT_memory_budget` hysteresis. |
| **11** | **Unconditional `VK_EXT_descriptor_buffer`** | Driver instability/device-loss across vendor drivers and stride mismatches. | `VK_EXT_descriptor_indexing` (`updateAfterBind`) + BDA + `VK_KHR_push_descriptor`. |
| **12** | **Naive RAM/VRAM Mirroring & WC ReBAR Readbacks** | PCIe WC read stalls (`10-100 MB/s`) and GTT thrashing (`~12x` slower). | Strict 5-class directional ownership (`Upload` write-only vs `Readback` `HOST_CACHED`). |
| **13** | **Generic Fixed-Slot Fallback Shaders** | Corrupts bindless G-buffer/MRT/mesh/RT passes and masks missing PSO bugs. | Demand-filtered active PSO pre-warming + strict vertex/root-signature ABI matching. |
| **14** | **Low-Res-Only / Variable-Spawn / Omitted-Pass Benchmarks** | Masks 4K traversal OOMs and invalidates cross-build FPS comparisons. | Deterministic `ABBA` gates at target 4K + fixed traversal routes + `SSIM >= 0.990`. |

---

## 7. Milestone Gates (`M0` – `M9`)

Every milestone enforces a **"Delete Before Advancing"** declutter audit (purge dead toggles/speculative code, verify zero orphan crates, verify `rows_lost == 0` telemetry):

| Gate | Scope | Exit Criteria |
| :--- | :--- | :--- |
| **M0** | **Project Setup & Safety** | Repo initialized with `LICENSE` (Version 1.0), `CHARTER.md`, `CONTRIBUTING.md`, `CREDITS.md`, `deny.toml`; `xtask policy`, `xtask devlog-check`, `cargo fmt`, `cargo clippy`, `cargo test`, dual-OS CI (Windows + Linux), and public tracker green. |
| **M1** | **Binary Loader & CPU Runtime** | From-scratch PE64 `W^X` loader, `.reloc` rebasing, eager `.pdata` AMD-ISA rewriter (`clzero`/`insertq`/`extrq`/`wait`), multi-threading, isolated per-thread TLS, and Windows SEH unwind (`RtlAddFunctionTable`) with `0` unhandled `#UD` traps. |
| **M2** | **Graphics Core & Smart Memory** | Live `Vulkan 1.4` & `D3D12` bring-up, 2-level `64 KiB` VA page table, `4 KiB` small-texture pool, closed-loop adaptive VRAM control, `N >= 3` paired `ABBA` checks, and 30-min zero-leak soaks verified on Windows RTX 4060 Ti and Linux AMD RX 6600 (Mesa RADV). |
| **M3** | **Shader Compiler & 3D Pipeline** | RDNA2 -> SPIR-V 1.5 compiler (branches, loops, `RayQuery`, UBOs, bindless descriptors, official Khronos opcode self-audit, local on-disk shader cache), HDR/VRR swapchain bridge, 4K RT parity, live 3D depth render, and all-crates 3-frame E2E run. |
| **M4** | **System APIs, Files, Audio & Input** | Sandboxed async VFS streaming, controller/input polling, live OS audio mixing, video frame decode, and Win64/GDK shims backed by real subsystem implementations. |
| **M5** | **GPU Command Buffer & Draw Translation** | Translating real console GPU command lists, dynamic render passes, resource barriers, indirect draws, and compute dispatches into Vulkan 1.4 / D3D12. |
| **M6** | **First Boot & Early Rendering** | Booting complex real-world 64-bit workloads through init, asset streaming, loading screens, and first live 3D frames without crashing. |
| **M7** | **Full Graphics, Audio & Stability Fixes** | Fixing missing shader ops, lighting/shadow/RT artifacts, audio/video sync, controller input responsiveness, and long-session memory stability. |
| **M8** | **Multi-Vendor Parity & Performance Tuning** | Verifying NVIDIA, AMD (Windows + Linux Mesa RADV), and Intel Arc with repeatable `N >= 3` paired `ABBA` FPS, 1% low frame-pacing, and 4K visual parity (`SSIM >= 0.990`) checks. |
| **M9** | **First Public Beta (`XBuild Build 1`)** | Final build hardening, launcher support, automated reproducible build & `LICENSE` v1.0 manifest check, release notes, and public beta rollout as **`XBuild Build 1`** (followed by `Build 2`, `Build 3`, ...). |

---

## 8. Non-Affiliation, Trademark Disclaimer & Zero-Material Rule

**XBuild** / **ReXS** is an independent software project built from scratch for hardware and API interoperability. It has **no affiliation, partnership, sponsorship, or endorsement** with Microsoft, AMD, NVIDIA, Intel, Khronos Group, or any other hardware or software vendor. Any third-party company, hardware, API, or specification names appear strictly as plain-text technical references and remain the trademarks of their respective owners.

ReXS and XBuild maintain an absolute **zero-keys, zero-decryption, and zero-proprietary-files** rule: zero encryption or signing keys, zero decryption or security-bypass routines, and zero third-party copyrighted binaries, assets, shaders, or proprietary SDK headers are permitted in this repository.
