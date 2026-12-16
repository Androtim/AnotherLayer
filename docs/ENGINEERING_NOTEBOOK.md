# AnotherLayer — Append-Only Engineering Lab Notebook

**Project:** **AnotherLayer** (public beta series starting with **`AnotherLayer Build 1`**, followed by `Build 2`, `Build 3`, etc.)  
**Repository & Community:** [`https://github.com/Androtim/AnotherLayer`](https://github.com/Androtim/AnotherLayer) · [Fluxer Community](https://fluxer.gg/MMCYhEF7)  
**Maintainer:** Androtim  
**Target Platforms:** Windows (x86-64) & Linux (x86-64)  
**Verified Reference Hardware:** Intel Core i7-13700F · NVIDIA GeForce RTX 4060 Ti (8 GB, `7,181 MiB` live budget) · Vulkan `1.4.357` & DirectX 12 (`SM 6.7`, Tier 3, `DXR 1.2`)

> ### How New Entries Are Appended (Lab Notebook Rules)
> 1. **Append-Only Chronology:** Never rewrite or delete completed past entries. Whenever a milestone gate, major subsystem, or hardware verification run finishes, append a new numbered entry at the bottom of this file using the header format:  
>    `## Entry #N — YYYY-MM-DD: <Short Title> (<Stage / Commit Range>)`
> 2. **Clear Explanations + Real Low-Level Depth:** Explain *why* a design exists in plain everyday terms first, then show the exact byte layouts, bit masks, opcodes, state machines, and hardware mechanics underneath—without hiding behind unexplained buzzwords.
> 3. **Verified Numbers Only:** Every metric, hash, latency, or byte count written into an entry must come directly from observed workspace runs, `progress/traces/*.json`, or hardware logs. Keep synthetic harness results strictly separate from live GPU measurements.

---

## Table of Contents

- [Entry #1 — 2026-12-15: Foundation, Workspace Architecture & Safety Guards (`M0`, `206de9a`–`020ad5e`)](#entry-1--2026-12-15-foundation-workspace-architecture--safety-guards-m0-206de9a020ad5e)
- [Entry #2 — 2026-12-15: Low-Level Binary Loader, Relocations, Static TLS & Eager `.pdata` AMD-ISA Translation (`M1`, `48e9a6f`–`0005564`)](#entry-2--2026-12-15-low-level-binary-loader-relocations-static-tls--eager-pdata-amd-isa-translation-m1-48e9a6f0005564)
- [Entry #3 — 2026-12-15: Unified vs. Discrete Memory, 2-Level 64 KiB GPU Page Tables, 4 KiB Small-Texture Packing & Live Vulkan 1.4 / D3D12 Bring-Up (`M2`, `7ca94b9`–`4255533`)](#entry-3--2026-12-15-unified-vs-discrete-memory-2-level-64-kib-gpu-page-tables-4-kib-small-texture-packing--live-vulkan-14--d3d12-bring-up-m2-7ca94b94255533)
- [Entry #4 — 2026-12-15: Async Transfer Queues, Timeline Semaphores, Live Closed-Loop VRAM Recovery, Leak Watchdog & Paired ABBA Benchmarks (`M3` + `M5`, `eb029b7`, `d145426`)](#entry-4--2026-12-15-async-transfer-queues-timeline-semaphores-live-closed-loop-vram-recovery-leak-watchdog--paired-abba-benchmarks-m3--m5-eb029b7-d145426)
- [Entry #5 — 2026-12-15: Inside the RDNA2-to-SPIR-V Shader Compiler, Wave64→32 / WWM Lowering, Hardware RayQuery, 4K HDR/VRR & General Runtime Shims (`M4` + Block 4, `d660d12`, `70b044f`, `ddad2ef`)](#entry-5--2026-12-15-inside-the-rdna2-to-spir-v-shader-compiler-wave6432--wwm-lowering-hardware-rayquery-4k-hdrrrvrr--general-runtime-shims-m4--block-4-d660d12-70b044f-ddad2ef)
- [Entry #6 — 2026-12-15: Live PE64 Memory Mapping (W^X), Native IAT Trampolines & Shader Loop Compilation (`OpLoopMerge`)](#entry-6--2026-12-15-live-pe64-memory-mapping-wx-native-iat-trampolines--shader-loop-compilation-oploopmerge)
- [Entry #7 — 2026-12-15: Real 30-Minute Unattended RTX 4060 Ti Endurance Soak & Leak-Watchdog Proof (`M5`, `--m5-30min-soak`)](#entry-7--2026-12-15-real-30-minute-unattended-rtx-4060-ti-endurance-soak--leak-watchdog-proof-m5---m5-30min-soak)
- [Entry #8 — 2026-12-15: Live RDNA2 Vertex + Fragment 3D Graphics Pipeline & Depth-Tested Rendering on RTX 4060 Ti (`M4`, `--m4-3d-graphics`)](#entry-8--2026-12-15-live-rdna2-vertex--fragment-3d-graphics-pipeline--depth-tested-rendering-on-rtx-4060-ti-m4---m4-3d-graphics)
- [Entry #9 — 2026-12-15: Multi-Threaded PE64 Execution, Per-Thread TLS, SEH Unwind Registration & Async VFS Streaming (`M5`, Block B)](#entry-9--2026-12-15-multi-threaded-pe64-execution-per-thread-tls-seh-unwind-registration--async-vfs-streaming-m5-block-b)
- [Entry #10 — 2026-12-15: RDNA2 Uniform Constant Buffers, Bindless Descriptors, SPIR-V Opcode Audit & Local On-Disk Shader Cache (`M4`/`M5`, Block C)](#entry-10--2026-12-15-rdna2-uniform-constant-buffers-bindless-descriptors-spir-v-opcode-audit--local-on-disk-shader-cache-m4m5-block-c)
- [Entry #11 — 2026-12-15: Full All-Crates End-to-End Integration Slice (PE64 `W^X` Guest → Async VFS → Cached RDNA2 Shaders → Live Multi-Frame 3D Render on RTX 4060 Ti) (`M5`, Block D)](#entry-11--2026-12-15-full-all-crates-end-to-end-integration-slice-pe64-wx-guest--async-vfs--cached-rdna2-shaders--live-multi-frame-3d-render-on-rtx-4060-ti-m5-block-d)
- [Entry #12 — 2026-12-15: Stage 5 Input & Audio Mixing + GPU Command-Buffer Translation & Barrier Coalescing on RTX 4060 Ti (`M4`/`M5`, Block E)](#entry-12--2026-12-15-stage-5-input--audio-mixing--gpu-command-buffer-translation--barrier-coalescing-on-rtx-4060-ti-m4m5-block-e)
- [Entry #13 — 2026-12-15: Stage 6 Multi-Pass Render Graph, 2-Pass Shadow Mapping & GPU Indirect Draws (`M5`, Block F)](#entry-13--2026-12-15-stage-6-multi-pass-render-graph-2-pass-shadow-mapping--gpu-indirect-draws-m5-block-f)
- [Entry #14 — 2026-12-15: Stage 5/6 Dynamic PSO Cache, Descriptor Pool Ring, 120-Frame Blend/Depth Matrix, `GameInput#1` / Window Shims & Parallel Test Race Fix (`M4`/`M5`, Block G)](#entry-14--2026-12-15-stage-56-dynamic-pso-cache-descriptor-pool-ring-120-frame-blenddepth-matrix-gameinput1--window-shims--parallel-test-race-fix-m4m5-block-g)
- [Entry #15 — 2026-12-15: Stage 6 (`M5`) Complete — Binary PM4 Command-Packet Decoder, 128 B + BDA Root-Argument Spilling & GPU Indirect-Draw Safety Pre-Clamping (`M5`, Block H)](#entry-15--2026-12-15-stage-6-m5-complete--binary-pm4-command-packet-decoder-128-b--bda-root-argument-spilling--gpu-indirect-draw-safety-pre-clamping-m5-block-h)
- [Entry #16 — 2026-12-15: Stage 5 (`M4`) Core Backends — `WASAPI` Live Audio Sink, Win32 `XInput` Poller, Studio BT.709 `NV12`/`YUV420p` Decoder, Kernel Sync/Timers, Sandboxed Storage & `32 GB` Soak Warmup Fix (`M4-G1`/`M4-G2`, Block I)](#entry-16--2026-12-15-stage-5-m4-core-backends--wasapi-live-audio-sink-win32-xinput-poller-studio-bt709-nv12yuv420p-decoder-kernel-synctimers-sandboxed-storage--32-gb-soak-warmup-fix-m4-g1m4-g2-block-i)
- [Entry #17 — 2026-12-15: Stage 7 (`M6`) First-Boot Bring-Up — Full Multi-Threaded 60-Frame All-8-Crates Boot Harness (`al-m6-boot`, Block J)](#entry-17--2026-12-15-stage-7-m6-first-boot-bring-up--full-multi-threaded-60-frame-all-8-crates-boot-harness-al-m6-boot-block-j)
- [Entry #18 — 2026-12-15: Stage 7 (`M6`) Graphics & Shader Readiness — Deferred MRT G-Buffer, Extended RDNA2 Ops & Dynamic Vertex Ring (`--m6-mrt-deferred`, Block K)](#entry-18--2026-12-15-stage-7-m6-graphics--shader-readiness--deferred-mrt-g-buffer-extended-rdna2-ops--dynamic-vertex-ring---m6-mrt-deferred-block-k)
- [Entry #19 — 2026-12-15: Stage 7 (`M6`) Multi-Queue Async Compute Overlap, Dynamic Mip-Chain VRAM Streaming & 120-Second Continuous Endurance Run (`--m6-async-endurance`, Block L)](#entry-19--2026-12-15-stage-7-m6-multi-queue-async-compute-overlap-dynamic-mip-chain-vram-streaming--120-second-continuous-endurance-run---m6-async-endurance-block-l)
- [Entry #20 — 2026-12-16: Stage 7 (`M6`) Stutter-Free Shader Pipeline — Multi-Threaded Compiler Pool, Async PSO Pre-Warming & Sanitized Crash Diagnostics (`--m6-async-shader-pool`, Block M)](#entry-20--2026-12-16-stage-7-m6-stutter-free-shader-pipeline--multi-threaded-compiler-pool-async-pso-pre-warming--sanitized-crash-diagnostics---m6-async-shader-pool-block-m)
- [Entry #21 — 2026-12-16: Stage 7 (`M6`) HDR Post-Processing & Closed-Loop Dynamic Resolution Scaling (`--m6-hdr-drs`, Block N)](#entry-21--2026-12-16-stage-7-m6-hdr-post-processing--closed-loop-dynamic-resolution-scaling---m6-hdr-drs-block-n)
- [Entry #22 — 2026-12-16: Stage 7 (`M6`) Guest Virtual Memory & Win64 Heap (`W^X`), RDNA2 Subgroup Ballot / Wave Reductions & Unified `al-run` CLI (Block O)](#entry-22--2026-12-16-stage-7-m6-guest-virtual-memory--win64-heap-wx-rdna2-subgroup-ballot--wave-reductions--unified-al-run-cli-block-o)
- [Entry #23 — 2026-12-16: Stage 7 (`M6`) 2-Cascade Directional Soft Shadow Maps (`CSM + 3×3 PCF`), `vkCmdDispatchIndirect` Pre-Clamping & Hardened `xtask policy` (Block P)](#entry-23--2026-12-16-stage-7-m6-2-cascade-directional-soft-shadow-maps-csm--33-pcf-vkcmddispatchindirect-pre-clamping--hardened-xtask-policy-block-p)
- [Entry #24 — 2026-12-16: Stage 7 (`M6`) GPU-Driven Frustum + Hi-Z Depth Pyramid Occlusion Culling & Multi-Threaded Guest Sync (`SRWLock`, `ConditionVariableSRW`, `WaitOnAddress`) (Block Q)](#entry-24--2026-12-16-stage-7-m6-gpu-driven-frustum--hi-z-depth-pyramid-occlusion-culling--multi-threaded-guest-sync-srwlock-conditionvariablesrw-waitonaddress-block-q)
- [Entry #25 — 2026-12-16: Stage 7 (`M6`) Compute 16×16 Tiled 64-Light Culling, Bilateral SSAO & HLE Async Overlapped I/O (`--m6-tiled-ssao`, Block R)](#entry-25--2026-12-16-stage-7-m6-compute-1616-tiled-64-light-culling-bilateral-ssao--hle-async-overlapped-io---m6-tiled-ssao-block-r)
- [Entry #26 — 2026-12-16: Stage 7 (`M6`) Compute Skeletal Skinning, GPU Particle Physics & Indirect Draw + HLE TLS/FLS & Waitable Timers (Block S)](#entry-26--2026-12-16-stage-7-m6-compute-skeletal-skinning-gpu-particle-physics--indirect-draw--hle-tlsfls--waitable-timers-block-s)
- [Entry #27 — 2026-12-16: Stage 7 (`M6`) Capstone — 16-Frame Halton TAA + Cubemap IBL Reflections (`--m6-taa-ibl`), HLE Vectored Exception Handling & Completing Stage 7 -> Activating Stage 8 (`M7`) (Block T)](#entry-27--2026-12-16-stage-7-m6-capstone--16-frame-halton-taa--cubemap-ibl-reflections---m6-taa-ibl-hle-vectored-exception-handling--completing-stage-7---activating-stage-8-m7-block-t)
- [Entry #30 — 2026-12-16: Stage 8 (`M7`) GPU Meshlet Cluster Culling + Distance Auto-LOD, Closed-Loop Frame-Pacing Governor & Offline Winsock2 Sandbox (`--m7-meshlet-lod`)](#entry-30--2026-12-16-stage-8-m7-gpu-meshlet-cluster-culling--distance-auto-lod-closed-loop-frame-pacing-governor--offline-winsock2-sandbox---m7-meshlet-lod)
- [Entry #31 — 2026-12-16: Stage 8 (`M7`) Capstone Full-Stack 120-Frame Stability Torture Suite & Deterministic ALSC CI Verification -> Stage 9 (`M8`) Active (`--m7-full-stack`)](#entry-31--2026-12-16-stage-8-m7-capstone-full-stack-120-frame-stability-torture-suite--deterministic-alsc-ci-verification---stage-9-m8-active---m7-full-stack)
- [Entry #32 — 2026-12-16: Stage 9 (`M8`) Kickoff — Signal-Driven Multi-Vendor GPU Tuner, Cross-Wave SPIR-V Parity, `1080p/1440p/4K` RT OFF/ON Matrix & Zero-Alloc `FrameArena` (`--m8-perf-matrix`)](#entry-32--2026-12-16-stage-9-m8-kickoff--signal-driven-multi-vendor-gpu-tuner-cross-wave-spir-v-parity-1080p1440p4k-rt-offon-matrix--zero-alloc-framearena---m8-perf-matrix)
- [Entry #33 — 2026-12-16: Stage 9 (`M8`) — 2-Pass Compute `1440p -> 4K` Quality Spatial Upscaler (`EASU` + `RCAS`), Compressed `ALSC` v2 Shader Cache & `al-run --compat-report`](#entry-33--2026-12-16-stage-9-m8--2-pass-compute-1440p---4k-quality-spatial-upscaler-easu--rcas-compressed-alsc-v2-shader-cache--al-run---compat-report)
- [Entry #34 — 2026-12-16: Stage 9 (`M8`) — Live Native OS Window & `3`-In-Flight Vulkan Swapchain Presenter (`al-run --demo-window`, `--m8-swapchain-present`) + Reproducible Beta Packager (`xtask package-beta`)](#entry-34--2026-12-16-stage-9-m8--live-native-os-window--3-in-flight-vulkan-swapchain-presenter-al-run---demo-window---m8-swapchain-present--reproducible-beta-packager-xtask-package-beta)
- [Entry #35 — 2026-12-16: Stage 9 (`M8`) — Production PE64 Loader (`ASLR`/`API-Set`/Delay-Load/`.tls`/`.pdata`), Full Win64 Boot HLE & Live Compiled-PE64 Guest Boot-to-GPU Execution (`al-run --self-test-pe64`)](#entry-35--2026-12-16-stage-9-m8--production-pe64-loader-aslrapi-setdelay-loadtlspdata-full-win64-boot-hle--live-compiled-pe64-guest-boot-to-gpu-execution-al-run---self-test-pe64)
- [Entry #36 — 2026-12-16: Stage 9 (`M8`) — Live Binary Win64 D3D12 & DXGI COM VTable Bridge to Vulkan 1.4 (`al-run --self-test-d3d12-com`)](#entry-36--2026-12-16-stage-9-m8--live-binary-win64-d3d12--dxgi-com-vtable-bridge-to-vulkan-14-al-run---self-test-d3d12-com)
- [Entry #37 — 2026-12-16: Stage 9 (`M8`) — DXBC/DXIL Container Parser -> SPIR-V 1.5 + `ALSC v2` Cache & Live `IXAudio2` / `IGameInput` COM VTables (`al-run --self-test-full-com`)](#entry-37--2026-12-16-stage-9-m8--dxbc-dxil-container-parser---spir-v-15--alsc-v2-cache--live-ixaudio2--igameinput-com-vtables-al-run---self-test-full-com)
- [Entry #38 — 2026-12-16: Stage 9 (`M8`) — Real External Compiled PE64 Execution (`al-run --exec LayerBench.exe`)](#entry-38--2026-12-16-stage-9-m8--real-external-compiled-pe64-execution-al-run---exec-layerbenchexe)
- [Entry #39 — 2026-12-16: Stage 9 (`M8`) — Full SM5 DXBC->SPIR-V Compiler, Persistent Vulkan 1.4 D3D12 Bridge & 86/86 Full-HLE External PE64 Pass (`LayerBench.exe`)](#entry-39--2026-12-16-stage-9-m8--full-sm5-dxbc-spir-v-compiler-persistent-vulkan-14-d3d12-bridge--8686-full-hle-external-pe64-pass-layerbenchexe)
- [Entry #40 — 2026-12-16: Stage 9 (`M8`) — Live OS Windowed Swapchain Bridge (`DXGI 1.4 -> Vulkan 1.4`), General-Purpose SM6 DXIL LLVM Bitcode -> SPIR-V 1.5 Lowering & Placed/Aliased Heaps + Cross-Queue Timeline Fences](#entry-40--2026-12-16-stage-9-m8--live-os-windowed-swapchain-bridge-dxgi-14--vulkan-14-general-purpose-sm6-dxil-llvm-bitcode--spir-v-15-lowering--placedaliased-heaps--cross-queue-timeline-fences)
- [Entry #41 — 2026-12-16: Stage 9 (`M8`) Finale — `AnotherLayer Build 1`, Live Interactive Windowed PE64, 720p–4K Matrix & Build 2 Stage 1 Foundations](#entry-41--2026-12-16-stage-9-m8-finale--anotherlayer-build-1-live-interactive-windowed-pe64-720p4k-matrix--build-2-stage-1-foundations)
- [Entry #42 — 2026-12-16: Build 2 Stage 2 — 102/102 `LayerBench v0.4.0` Checks, Heavy Citadel 2.28M-Triangle Adaptive Benchmark & Core Vulkan Robustness](#entry-42--2026-12-16-build-2-stage-2--102102-layerbench-v040-checks-heavy-citadel-228m-triangle-adaptive-benchmark--core-vulkan-robustness)
- [Entry #43 — 2026-12-16: Build 2 — Native Linux `x86_64` PE64 Execution Engine (`--exec`), Community PRs `#35–#43` & Privacy-Safe Report Paths](#entry-43--2026-12-16-build-2--native-linux-x86_64-pe64-execution-engine---exec-community-prs-3543--privacy-safe-report-paths)
- [Entry #44 — 2026-12-16: Build 2 — 11-Submodule Vulkan Executor, Live `VkQueryPool` Hardware GPU Timestamps & Persistent `.alpc` / `.alspv` Caching](#entry-44--2026-12-16-build-2--11-submodule-vulkan-executor-live-vkquerypool-hardware-gpu-timestamps--persistent-alpc--alspv-caching)
- [Entry #45 — 2026-12-16: Build 2 — SM6.6 DXIL Bindless Descriptor Heaps & Wave Intrinsics (`#28`), Deep Win64/GDK HLE Sync/IOCP Expansion & PR `#44`](#entry-45--2026-12-16-build-2--sm66-dxil-bindless-descriptor-heaps--wave-intrinsics-28-deep-win64gdk-hle-synciocp-expansion--pr-44)
- [Entry #46 — 2026-12-16: Build 2 — Zero-Docker CI `cargo-deny`, Linux `x86_64` VEH/`PAGE_GUARD` Recovery & Live RTX 4060 Ti SM6.6 DXIL Hardware Execution](#entry-46--2026-12-16-build-2--zero-docker-ci-cargo-deny-linux-x86_64-vehpage_guard-recovery--live-rtx-4060-ti-sm66-dxil-hardware-execution)
- [Entry #47 — 2026-12-16: Build 2 — Linux MSVC + `WS2_32` Ordinal Compatibility on Official `LayerBench v0.4.0` Release & Compact Notebook Refresh (`#30`)](#entry-47--2026-12-16-build-2--linux-msvc--ws2_32-ordinal-compatibility-on-official-layerbench-v040-release--compact-notebook-refresh-30)
- [Specifications, Citations & Credits](#specifications-citations--credits)

---

## Entry #1 — 2026-12-15: Foundation, Workspace Architecture & Safety Guards (`M0`, `206de9a`–`020ad5e`)

### Why We Built This First
Before writing a single graphics call or binary loader, we needed a fresh codebase built strictly from public hardware and OS specifications, with automated guardrails that catch licensing mistakes, oversized binary blobs, leaked credentials, or non-neutral prose on every commit.

### 1.1 One-Way Workspace Dependency Graph
Instead of placing all code inside one giant crate (which slows down compiles and creates circular dependencies), the Rust workspace enforces a strict **Directed Acyclic Graph (DAG)** from bottom to top:

```mermaid
flowchart LR
    CORE["al-core (Leaf: Errors, CPU Flags, FlightRecorder)"]
    LDR["al-loader (PE32+, .reloc, TLS, .pdata ISA)"]
    RHI["al-rhi (Vulkan 1.4 + D3D12, GPU VA, Streaming, WSI)"]
    SHD["al-shader (RDNA2 Decoder, SSA IR, SPIR-V 1.5)"]
    HLE["al-hle (Win64 API-Sets + General GDK Runtime)"]
    BENCH["al-bench (Telemetry Schema + Paired ABBA Stats)"]
    XT["xtask (policy + devlog-check)"]

    CORE --> LDR
    CORE --> RHI
    CORE --> SHD
    CORE --> BENCH
    LDR --> HLE
    RHI --> HLE
```

| Crate | Purpose | Core Files |
| :--- | :--- | :--- |
| **`al-core`** | Shared build info, structured `AlError`, host CPU capability summary, and lossless 5-domain `FlightRecorder` (`rows_lost == 0`). | [`crates/al-core/src/telemetry.rs`](../crates/al-core/src/telemetry.rs) |
| **`al-loader`** | From-scratch PE32+ parser, section/RVA mapper, `.reloc` applier, static TLS slot allocator, and eager `.pdata` AMD-ISA rewriter. | [`crates/al-loader/src/pdata_isa.rs`](../crates/al-loader/src/pdata_isa.rs) |
| **`al-rhi`** | Thin backend seam (`Vulkan 1.3/1.4` + Windows `D3D12`), 2-level `64 KiB` GPU VA page table, `4 KiB` small-texture pool, async streaming, closed-loop VRAM recovery, HDR10/VRR swapchain, WSI, and OLS leak watchdog. | [`crates/al-rhi/src/lib.rs`](../crates/al-rhi/src/lib.rs) |
| **`al-shader`** | RDNA2 (`GFX10.3`) machine-word decoder, typed SSA IR, stage de-merger, pre-CFG `Wave64 -> Wave32` / WWM lowering, inline `RayQuery`, structured CFG, and SPIR-V 1.5 emitter. | [`crates/al-shader/src/spirv.rs`](../crates/al-shader/src/spirv.rs) |
| **`al-hle`** | Win64 API-Set / GDK import classifier (hundreds of public symbols across dozens of DLLs) and stateful runtime shims (`XMem`, `XAsync`, `XboxBvhBuilder`, `xg_xs`, `FidelityFX`, `AcpHal`/`xapu`, `Bink2`). | [`crates/al-hle/src/lib.rs`](../crates/al-hle/src/lib.rs) |
| **`al-bench`** | Out-of-process JSON report generator (`schema_version: 1`), `FrameStats`, and paired `N >= 3` `A-B-B-A` evaluator. | [`crates/al-bench/src/abba.rs`](../crates/al-bench/src/abba.rs) |
| **`xtask`** | Zero-dependency policy scanner (`policy`) and progress/trace JSON validator (`devlog-check`). | [`xtask/src/main.rs`](../xtask/src/main.rs) |

### 1.2 Automated Guardrails (`xtask` + `cargo-deny` + Dual-OS CI)
- **`xtask policy` (`xtask/src/main.rs`):** Recursively walks every non-`.git`/non-`target` file in the repository and enforces:
  1. **Blob size cap:** Rejects any file exceeding `MAX_BLOB_BYTES = 1_000_000` (`1 MB`), keeping binary dumps or large assets out of Git.
  2. **Disallowed extensions & paths:** Blocks `.rpf`, `.xex`, `.xvc`, `.xvd`, `.pkg`, `.pup`, `.iso`, `.bin`, `.key`, `.pem`, `.p12`, `.pfx`, `.der`, `.jks`, `.keystore`, and shader-override directories.
  3. **Origin, title, circumvention, and neutrality filters:** Rejects legacy fork names, third-party proprietary titles/studios, DRM/circumvention terms, hardcoded backup host/slug strings, and non-neutral prose terms across `README.md`, `LICENSE`, `CONTRIBUTING.md`, `SECURITY.md`, `CHARTER.md`, `CREDITS.md`, `site/`, `progress/`, `docs/`, and `.github/`.
  4. **Secret & copyleft scanners:** Scans for PEM private-key headers, `AKIA...`, `glpat-`, `ghp_`, `github_pat_`, `sk-proj-`, `AIza...`, and copyleft markers (`GPL`, `LGPL`, `AGPL`, `SSPL`) inside `Cargo.toml` / `Cargo.lock`.
- **`xtask devlog-check`:** Uses a custom built-in recursive-descent JSON parser (zero external crate dependencies) to validate `progress/config.json`, `milestones.json`, daily devlog entries, and all synthetic/live trace schemas (`M0`–`M5`).
- **`cargo-deny` (`deny.toml`):** Enforces a strict permissive crate allowlist (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `Unicode-3.0`) and `crates.io`-only sources.
- **Dual-OS CI (`.github/workflows/ci.yml`):** Verified green on both **`windows-latest` (`46s`)** and **`ubuntu-latest` (`21s`)**, plus **`cargo-deny` (`20s`)** in run `49517730225` [10].
- **Offsite Private Backup & Governance Hardening:** `.github/workflows/backup-mirror.yml` triggers strictly on `push` (`main` / tags) and `workflow_dispatch` (never `pull_request`), pins `permissions: contents: read`, reads the backup remote strictly from encrypted secrets (`BACKUP_MIRROR_URL` or `GITLAB_MIRROR_TOKEN` + `GITLAB_MIRROR_REPO`), and masks URLs/tokens via `::add-mask::` so nothing leaks into logs. `.github/CODEOWNERS`, `docs/PUBLIC_LAUNCH_CHECKLIST.md`, `SECURITY.md`, and the EU/French GDPR/LCEN modal (`contact@anotherlayer.dev`, `anotherlayer.dev`) in `site/index.html` lock down contributor and legal compliance [9].

---

## Entry #2 — 2026-12-15: Low-Level Binary Loader, Relocations, Static TLS & Eager `.pdata` AMD-ISA Translation (`M1`, `48e9a6f`–`0005564`)

### The Problem in Plain Terms
Both 64-bit Windows and 9th-generation 64-bit console software use Microsoft's **PE32+ (64-bit Portable Executable)** format [1]. Most x86-64 machine instructions inside a console binary are identical to standard Windows PC instructions—except for a small group of **AMD-only instructions** present on the console's Zen 2 processor (`CLZERO`, `EXTRQ`, `INSERTQ`, `MONITORX`, `MWAITX`) [2] that do **not** exist on Intel CPUs. When an Intel CPU hits those bytes, it triggers a **`#UD` (Undefined Instruction)** hardware fault. Catching `#UD` at runtime with a Windows Vectored Exception Handler (`VEH`) forces an expensive kernel round-trip on every single call.

Instead, `crates/al-loader` parses the executable cleanly from byte zero, relocates pointers, sets up thread-local storage, and walks the entire function table **before execution starts** so those AMD-only sites are rewritten once upfront—leaving `99.9999%` of native code untouched at `100%` CPU speed and producing **`0` runtime `#UD` traps**.

### 2.1 Exact PE32+ Header & RVA-to-File-Offset Math (`crates/al-loader/src/lib.rs`)
Every byte offset in `Pe64Image::parse` is bounds-checked against the raw file slice [1]:
1. **DOS Header (`64` bytes):** Check magic `u16` at offset `0x00` == `0x5A4D` (`"MZ"`), then read `e_lfanew` (`u32`) at offset **`0x3C`**.
2. **NT Signature + COFF Header (`4 + 20` bytes at `e_lfanew`):** Verify `"PE\0\0"` (`0x0000_4550`), then read `CoffHeader` (`machine = 0x8664` for AMD64, `number_of_sections`, `size_of_optional_header`).
3. **Optional Header (`IMAGE_OPTIONAL_HEADER64`, min `112` bytes):** Verify `magic == 0x020B` (PE32+), extract `AddressOfEntryPoint`, `ImageBase` (`u64`), `SizeOfImage`, and up to `16` `DataDirectory` `{virtual_address: u32, size: u32}` entries (`8` bytes each):
   - Index `0`: Export Table, `1`: Import Table, `3`: Exception Table (`.pdata`), `5`: Base Relocation Table (`.reloc`), `9`: Static TLS Table (`.tls`).
4. **Section Headers (`40` bytes each) & RVA Translation:** For any Relative Virtual Address (`rva`), `SectionHeader::rva_to_file_offset` computes:
   - `mapped_span = virtual_size.max(size_of_raw_data)`
   - Require `rva >= virtual_address`, `delta = rva - virtual_address`, and `delta < min(mapped_span, size_of_raw_data)`
   - Return `pointer_to_raw_data + delta` (checked against integer overflow).

### 2.2 Base Relocations (`DataDirectory[5]`) & Static TLS (`DataDirectory[9]`)
- **`.reloc` (`crates/al-loader/src/reloc.rs`):** If an image cannot load at its preferred `ImageBase`, we compute `delta: i64 = actual_base.wrapping_sub(preferred_image_base) as i64`. `DataDirectory[5]` holds sequential `IMAGE_BASE_RELOCATION` blocks: an `8`-byte header (`page_rva: u32`, `block_size: u32`) followed by `(block_size - 8) / 2` packed `u16` entries:
  - Bits `[15:12]` = `kind` (`0 = ABSOLUTE` padding, `3 = HIGHLOW` 32-bit patch with strict `i32` overflow check, `10 = DIR64` 64-bit pointer patch).
  - Bits `[11:0]` = `offset` inside the `4 KiB` page (`target_rva = page_rva + offset`).
- **Static TLS (`crates/al-loader/src/tls.rs`):** Reads the `40`-byte `IMAGE_TLS_DIRECTORY64` (`StartAddressOfRawData`, `EndAddressOfRawData`, `AddressOfIndex`, `AddressOfCallBacks`, `SizeOfZeroFill`, and `Characteristics` where bits `[23:20]` encode alignment `1usize << (code - 1)`). `TlsSlotManager` writes the assigned `tls_index` (`u32`) into `AddressOfIndex` and materializes `[template_data | zero_fill_bytes]` per thread so worker threads never corrupt each other's thread-local variables [1].

### 2.3 Eager `.pdata` Disassembly & Exact AMD-ISA Patch Bytes (`crates/al-loader/src/pdata_isa.rs`)
The `.pdata` exception directory (`DataDirectory[3]`) is a packed array of `12`-byte `RUNTIME_FUNCTION` structs (`begin_rva: u32`, `end_rva: u32`, `unwind_info_rva: u32`) [1]. Instead of using a small hardcoded cap (earlier prototypes stopped at `262,144` entries), `parse_runtime_functions` validates directly against the `.pdata` section bounds with a `4,000,000`-entry (`~48 MiB`) OOM guard.

Our x86-64 length/opcode decoder scans each `[begin_rva..end_rva)` body for AMD-only encodings [2]:

| Instruction | Exact x86-64 Opcode Bytes | Hardware Behavior | Lowering Strategy & Patch |
| :--- | :--- | :--- | :--- |
| **`CLZERO`** | `0F 01 FC` (`+ 0x67` if `addr32`) | Zeroes the `64`-byte cache line at `RAX & !63`. | `DirectCallTrampoline` (`E8 rel32`) or `ShortJumpRelayTrampoline` (`EB rel8`) to native `rep stosb`/`movdqa` helper (`emulate_clzero`). |
| **`EXTRQ` (imm)** | `66 [REX] 0F 78 /0 ib ib` | Extracts `ib0` bits at index `ib1` from low 64 bits of `xmm1`, zeroing upper bits. | Trampoline to SSE2 shift/mask helper (`emulate_extrq_imm`). |
| **`EXTRQ` (reg)** | `66 [REX] 0F 79 /r` | Extracts bitfield using packed `(len, idx)` bytes in `xmm2`. | Trampoline to SSE2 helper (`emulate_extrq_reg`). |
| **`INSERTQ` (imm)** | `F2 [REX] 0F 78 /r ib ib` | Inserts `ib0` bits from `xmm2` into `xmm1` at bit `ib1`. | Trampoline to SSE2 helper (`emulate_insertq_imm`). |
| **`INSERTQ` (reg)** | `F2 [REX] 0F 79 /r` | Inserts bitfield using control bytes in `xmm2`. | Trampoline to SSE2 helper (`emulate_insertq_reg`). |
| **`MONITORX`** | `0F 01 FA` | Arms low-power memory write-back watch. | **`InlineNop`:** overwrites all 3 bytes directly with `0F 1F 00` (zero branch penalty). |
| **`MWAITX`** | `0F 01 FB` | Hints CPU core to wait on armed cache line. | **`InlinePauseNop`:** overwrites directly with `F3 90 90` (`PAUSE; NOP`). |

**Verified Local Binary Inspection (`al-inspect`, large 100+ MB 64-bit executable) [10]:**
- **`.pdata` functions walked:** **hundreds of thousands of functions** containing **tens of millions of decoded x86-64 instructions**.
- **AMD-only sites discovered & patched:** **a small handful of AMD-only instructions (`INSERTQ`, `MONITORX`, `MWAITX`)** rewritten upfront in **microseconds** after a sub-second scan.
- **Runtime `#UD` traps:** **`0` unhandled `#UD` traps**.

### 2.4 Lossless 5-Domain `FlightRecorder` (`crates/al-core/src/telemetry.rs`)
Every loader, memory, RHI, and HLE action emits events into a mutex-protected, monotonically sequenced `FlightRecorder` organized across 5 domains (`loader`, `memory`, `rhi`, `hle`, `provenance`). Unlike ring buffers that silently drop events under burst load, `FlightRecorder` never discards telemetry (`rows_lost == 0` strictly enforced), strips host user paths (`sanitize_label`), separates `RunKind` (`SyntheticUnitHarness`, `LocalBinaryRecon`, `LiveHardware`), and exports both `flight_log.jsonl` and sanitized `OrviaKnowledge v0.1` JSON summaries.

---

## Entry #3 — 2026-12-15: Unified vs. Discrete Memory, 2-Level 64 KiB GPU Page Tables, 4 KiB Small-Texture Packing & Live Vulkan 1.4 / D3D12 Bring-Up (`M2`, `7ca94b9`–`4255533`)

### The Memory Problem in Plain Terms
A console uses **Unified Memory Architecture (UMA)**: CPU and GPU share one physical GDDR6 pool, so pointers and buffers pass directly between them. A discrete PC graphics card (like an RTX 4060 Ti or RX 7900 XTX) has **two physically separate memory banks**—System RAM for the CPU and high-speed VRAM for the GPU—connected across the PCIe bus.

Mixing CPU reads and GPU writes in the wrong memory heap causes a catastrophic performance cliff:
- **The Write-Combined (WC) ReBAR Readback Cliff:** Resizable BAR (`DEVICE_LOCAL | HOST_VISIBLE`) combines sequential CPU *writes* nicely, but CPU *reads* from WC memory bypass CPU L1/L2/L3 caches and stall across PCIe at **`~10–100 MB/s` (`500–1000 ns` per read)**—roughly **`12x` slower** (`26.3 vs. 313 GB/s`) than local cached memory.
- **Naive RAM↔VRAM Mirroring:** Keeping a full RAM shadow of every GPU buffer doubles total memory footprint.

### 3.1 Strict 5-Class Directional Ownership (`crates/al-rhi/src/lib.rs`)
To eliminate both traps permanently, `al-rhi` assigns every GPU allocation to one of 5 strict directional classes:

| `MemoryClass` | Telemetry Lane | Physical Backing | Directional Contract |
| :--- | :--- | :--- | :--- |
| **`GpuPrivate`** | `DeviceLocal` | Fast `DEVICE_LOCAL` VRAM only | Static textures, vertex/index buffers, render targets, BVHs. Never shadowed in RAM. |
| **`Upload`** | `Upload` | WC ReBAR (`DEVICE_LOCAL \| HOST_VISIBLE`) or host staging ring | **Strictly CPU write-only (`CPU -> GPU`).** CPU readbacks from this lane are forbidden. |
| **`Readback`** | `Readback` | `HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED` RAM | **Strictly `GPU -> CPU` readback**, hard-capped at `4 MiB/frame`. Never placed in WC ReBAR. |
| **`CoherentAliased`** | `HostMappedDynamic` | Discrete `DEVICE_LOCAL` + host shadow (or zero-copy on UMA APUs) | Tracks CPU writes via `64 KiB` dirty-page tracking (`MEM_WRITE_WATCH` / `PAGEMAP_SCAN`). |
| **`CpuPrivate`** | `TransientAliased` | Host cached RAM / timeline-fenced transient scratch | Loader metadata, heap shadows, and frame-aliased transient targets. |

### 3.2 Bit-Level 48-Bit 2-Level `64 KiB` GPU VA Page Table (`crates/al-rhi/src/gpu_va.rs`)
Console shaders embed raw `48`-bit/`64`-bit GPU virtual addresses inside constant buffers and ray-tracing instance descriptors. `GpuVaPageTable` translates any guest `48`-bit GPU VA (`GPU_VA_LIMIT = 256 TiB`) to a host resource + byte offset in **`O(1)` time** by splitting the 48 bits into three exact fields [4][6]:

```mermaid
flowchart TB
    VA["48-Bit Guest GPU VA: [47:32] L1 Index (16b) | [31:16] L2 Index (16b) | [15:0] Page Offset (16b)"]
    VA -->|"bits [47:32] -> 65,536 slots (4 GiB each)"| L1["L1 Root Directory"]
    L1 -->|"lazy-allocated"| L2["L2 Leaf Table (65,536 x 64 KiB pages)"]
    L2 -->|"bits [15:0] mask 0xFFFF"| RES["Host resource_id + offset_in_resource + PageFlags"]
    VA -.->|"Unmapped / OOB"| OOB["Safe (0, 0, 0, 0) Read — Zero Driver Crash"]
```

- **Bit `[47:32]` (`L1_BITS = 16`):** Indexes `65,536` root slots (each L1 slot covers `4 GiB` of virtual space).
- **Bit `[31:16]` (`L2_BITS = 16`):** Indexes lazily allocated `L2` leaf tables of `65,536` `PageMapping` entries (`resource_id`, `memory_class`, `offset_in_resource`, `PageFlags { DEVICE_LOCAL, HOST_SHARED, DIRTY }`).
- **Bit `[15:0]` (`GPU_PAGE_SHIFT = 16`, `GPU_PAGE_MASK = 0xFFFF`):** Byte offset inside the `64 KiB` (`0x10000`) page.
- **Dirty-Page Guard:** `PageMapping::supports_dirty_tracking()` explicitly returns `false` for `DeviceLocal` pages and only tracks contiguous dirty spans for `HostMappedDynamic` / `HOST_SHARED` pages.

### 3.3 `4 KiB` Small-Texture Packing (`crates/al-rhi/src/allocator.rs`)
Standard placed textures on PC GPUs align to **`64 KiB` (`65,536 B`)** boundaries [6]. Streaming thousands of tiny `4–16 KiB` UI icons, lookup tables, or mip tails at `64 KiB` alignment wastes up to **15x** the actual texture bytes. `SmallTexturePool` packs up to **`16 × 4 KiB` textures into one `64 KiB` slab** (or `512` blocks inside a `2 MiB` device slab), cutting alignment waste by **`84.38%`** (`5,591,040 B` saved across `100` small textures in M2 unit checks) and **`93.75%`** (`3,686,400 B` saved across `60` textures on live GPU hardware) [10].

### 3.4 Zero-Dependency Dynamic FFI & Live Hardware Bring-Up (`vulkan.rs` & `d3d12.rs`)
To avoid MSVC SDK/CRT bloat and compile identically under `x86_64-pc-windows-gnu` and Linux, `al-rhi` loads `vulkan-1.dll` / `libvulkan.so.1` and `dxgi.dll` + `d3d12.dll` directly at runtime via `LoadLibraryA` / `GetProcAddress` (and `dlopen` / `dlsym` on Linux) using raw C/COM vtable dispatch. On non-Windows targets, `d3d12.rs` compiles as an explicit `ErrorKind::Unsupported` (`BackendUnavailable`) stub so Linux builds stay 100% clean.

**Verified Live Hardware Bring-Up (`NVIDIA GeForce RTX 4060 Ti`, `LUID f716010000000000`, `7,181 MiB` live budget) [10]:**
- **Live Budget Probing:** Both `VK_EXT_memory_budget` and `IDXGIAdapter3::QueryVideoMemoryInfo` reported matching adapter LUID `f716010000000000` and live `7,181 MiB` VRAM budget.
- **Vulkan `1.4.357` & D3D12 `SM 6.7` (Tier 3, `DXR 1.2`) `oracle_clear_color`:** Pixel-exact match against pure-Rust `ReferenceRhiDevice` (`FNV-1a 0x0ad3189f66eda325`, `0` diff pixels on both APIs).
- **Vulkan Dynamic-Rendering `oracle_gradient_triangle`:** Custom SPIR-V 1.3 vertex/fragment draw read back via `HOST_CACHED` RAM achieved **`SSIM = 0.999965`** (`max channel diff = 1` across `64×64`, `rows_lost == 0`).

---

## Entry #4 — 2026-12-15: Async Transfer Queues, Timeline Semaphores, Live Closed-Loop VRAM Recovery, Leak Watchdog & Paired ABBA Benchmarks (`M3` + `M5`, `eb029b7`, `d145426`)

### 4.1 Distinct Async Transfer Queue, Timeline Semaphores & Bounded Slab Reuse (`vulkan_streaming.rs`)
Uploading textures on the main 3D graphics queue stalls rendering. `VulkanStreamingEngine` isolates streaming onto a **distinct Vulkan transfer queue family** synchronized via a monotonic **timeline semaphore (`VK_SEMAPHORE_TYPE_TIMELINE`)** (`vkQueueSubmit2` / `vkGetSemaphoreCounterValue`) [4]:
- **Upload Staging Ring:** Copies bytes through a CPU write-only ReBAR/staging ring (`vkCmdCopyBuffer` / `vkCmdCopyBufferToImage`). Verified **`221` async copies (`6,127,616 B`)** and **`227` timeline semaphore completions** with `0` graphics queue stalls [10].
- **Vendor Alignment Guard:** Before sub-allocating a `4 KiB` small texture, `VulkanStreamingEngine` queries `vkGetImageMemoryRequirements` on the live GPU (`1,024 B` observed on RTX 4060 Ti -> clamped safely to `4,096 B` effective alignment) so stricter drivers never hit invalid-alignment `VK_ERROR_DEVICE_LOST`.
- **Fence-Epoch `32 MiB` Placed Reuse Cache:** Freed `2 MiB` `VkDeviceMemory` slabs wait in a bounded reuse cache (capped strictly at `32 MiB` / `33,554,432 B`) tagged with their retiring timeline semaphore value. A slab is only reused once `vkGetSemaphoreCounterValue >= retire_fence_value`, and is freed outright (`vkFreeMemory`) outside locks when pressure rises (`60` reuse hits in M3; `178` hits in M5).
- **Hard `4 MiB` Per-Frame Readback Cap:** Enforces a strict `4,194,304 B` per-frame cap in `HOST_CACHED` RAM (`readback_cap_hits = 1` observed cleanly during M3 when a `5 MiB` readback requested throttling, with `0` stalls).

### 4.2 Closed-Loop EMA + Hysteresis Math (`AdaptiveVramController`)
Instead of brittle hardcoded VRAM cliffs (e.g., *"if VRAM <= 8 GiB, permanently lower textures"*), `AdaptiveVramController` polls live OS/driver budget utilization (`u_raw = used_bytes / budget_bytes`) every tick and smooths it with an **Exponential Moving Average (EMA)** (`alpha = 0.25`):

```text
  u_ema[t] = 0.25 * u_raw[t] + 0.75 * u_ema[t - 1]
```

It then drives bidirectional transitions through **asymmetric hysteresis bands** plus a **16-frame exit dwell** (`hysteresis_dwell_frames = 16`):
- **Escalate immediately** to protect against OOM: `Nominal -> Elevated` at `u_ema >= 0.82`, `Elevated -> Critical` at `u_ema >= 0.92`.
- **Recover smoothly without flickering:** `Critical -> Elevated` only after `u_ema <= 0.85` for `16` consecutive ticks; `Elevated -> Nominal` only after `u_ema <= 0.74` for `16` consecutive ticks.

**Why hysteresis stops flickering:** If an external app pushes GPU memory right around `81.9%–82.1%`, a single threshold would toggle quality limits on and off every other frame, causing upload/eviction thrashing. The `8%` deadband (`0.82` enter vs. `0.74` exit) plus `16`-frame dwell guarantees fast protection when pressure spikes and calm, jitter-free restoration once the external app closes.

```mermaid
flowchart LR
    PROBE["Live VK_EXT_memory_budget / IDXGIAdapter3"] --> EMA["EMA Smoothing (alpha=0.25) + Hysteresis (16-frame dwell)"]
    EMA -->|"Pressure Rises (0.82 / 0.92)"| EVICT["Evict Idle 2 MiB Reuse Slabs & Clamp Reported Budget"]
    EMA -->|"External Load Exits (<= 0.74 for 16 ticks)"| RECOVER["Symmetrical Recovery to Nominal (32 MiB Reuse Cap)"]
    EVICT --> WDG["OLS MemoryGrowthWatchdog (<= 1.0 MiB/min)"]
    RECOVER --> WDG
```

### 4.3 Why Triple-Layer Memory Hoarding Caused 20-Minute Linux Freezes
Older Windows-targeted ports running on Linux under Wine + `vkd3d-proton` frequently ran smoothly for 15–20 minutes and then froze or stuttered severely. That failure comes from **triple-layer memory hoarding**:
1. **Layer 1 (Application Heap):** Holds onto scene/streaming descriptors.
2. **Layer 2 (Compatibility Cache):** Keeps large placed pools pinned because descriptors remain coupled to physical blocks.
3. **Layer 3 (`vkd3d-proton` + Linux GPU Driver):** Sub-allocates its own device pools on top of Mesa/NVIDIA memory with no live `VK_EXT_memory_budget` backpressure signal reaching Layer 1.

Running native Vulkan directly (removing `vkd3d-proton`), bounding reuse slabs at `32 MiB`, retiring slabs by timeline fence epoch, and feeding live `VK_EXT_memory_budget` pressure upstream breaks that hoarding loop completely.

### 4.4 Live RTX 4060 Ti Pressure Soaks, `MemoryGrowthWatchdog` & Paired `A-B-B-A` Harness
- **M3 Single-Surge Soak (`--m3-pressure`, `60` ticks) [10]:** An independent secondary Vulkan allocator allocated **`1,920 MiB` (`+1.92 GB`)** of live `DeviceLocal` VRAM. Total VRAM peaked at **`6,127.22 / 7,181 MiB`** (`min headroom 912.66 MiB`, `pressure = 0.5528`, `clamp = 0.8065`). `VulkanStreamingEngine` evicted **`14` idle `2 MiB` slabs (`28 MiB`)** and recovered symmetrically back to `Nominal` (`32 MiB` reuse cap) at **Tick `47`** with `0` OOMs and `0` device-lost errors.
- **M5 3-Cycle Soak + OLS Leak Watchdog (`--m5-soak`, `180` ticks) [10]:** Repeated the `+1,920 MiB` external VRAM spike **3 times back-to-back**. Peak VRAM reached **`6,259.66 / 7,181 MiB`** (`min headroom 630.17 MiB`, `peak pressure = 0.6720`, `17` reuse slabs evicted), with **3/3 full recoveries** at **Ticks `42`, `102`, and `162`**.
- **Rolling OLS `MemoryGrowthWatchdog` (`crates/al-rhi/src/watchdog.rs`):** Filters single-tick workload step-jumps (`> 64 MiB`) and intentional cache trims (`> 16 MiB`), fits an Ordinary Least-Squares linear regression slope (`MiB/min`) across up to `32` steady-state samples, and only raises `LeakDetected` if slope exceeds `1.0 MiB/min` with `>= 12.0 MiB` net window growth for `4` consecutive windows. In the 180-tick RTX 4060 Ti soak, the watchdog reported **`Healthy`** with **`0.0000 MiB/min`** tail slope and `0` alerts (`rows_lost == 0`).
- **Paired `N >= 3` `A-B-B-A` Evaluator (`crates/al-bench/src/abba.rs`):** Running "all A then all B" is distorted by GPU boost temperature and background OS drift. Executing symmetric **`A -> B -> B -> A`** pairs cancels temporal drift and computes exact **median**, **IQR**, **1% low**, and a noise-aware verdict. On live RTX 4060 Ti (`N = 3` pairs, `64 × 32×32` textures per run):
  - **Aligned VRAM (`64 KiB unpooled` vs. `4 KiB SmallTexturePool`):** `4,194,304 B -> 262,144 B` (**`-93.75%`**, `SignificantGain`).
  - **Upload Time:** `12.9932 ms -> 1.1621 ms` (**`-91.06%` / `11.18x` faster**, `SignificantGain`).

---

## Entry #5 — 2026-12-15: Inside the RDNA2-to-SPIR-V Shader Compiler, Wave64→32 / WWM Lowering, Hardware RayQuery, 4K HDR/VRR & General Runtime Shims (`M4` + Block 4, `d660d12`, `70b044f`, `ddad2ef`)

### 5.1 RDNA2 (`GFX10.3`) Decoding, SSA IR & Mandatory Pass Ordering (`crates/al-shader`)
Console GPU shaders arrive as **AMD RDNA2 (`GFX10.3`)** machine words [3]. Earlier compatibility forks shipped `174` modified HLSL/DXIL shader files (`~638k` lines) to work around tricky console idioms—creating copyright exposure and brittle per-title hacks. AnotherLayer ships **zero** modified shaders and compiles RDNA2 bytecode on the fly:

```mermaid
flowchart LR
    RDNA["RDNA2 Words (SOP/VOP/MIMG, s_wqm_b64, 0xE7 BVH64, if/else, IMAGE_SAMPLE)"] --> DEC["Rdna2Decoder (32/64-bit GFX10.3)"]
    DEC --> IR["Typed SSA IR + Stage De-Merger (MergedVsHs / MergedVsGs)"]
    IR --> PRE["Pre-CFG Lowering: Wave64 -> Wave32 / WWM + BVH64 -> RayQuery"]
    PRE --> CFG["Post-Dominator CFG (OpSelectionMerge / OpBranchConditional / OpPhi)"]
    CFG --> SPV["SPIR-V 1.5 Binary Emitter & Validator"]
    SPV --> GPU["RTX 4060 Ti Vulkan 1.4 / RT Cores"]
```

1. **RDNA2 Decoder (`rdna2.rs`):** Decodes 32-bit and 64-bit encodings across `SOP2`/`SOP1`/`SOPC`/`SOPP`/`SOPK`, `VOP2`/`VOP1`/`VOP3`/`VOPC`, `SMEM`, `MUBUF`/`GLOBAL`, and `MIMG`. Resolves the 9-bit `src` operand encoding (`0..=105` SGPRs, `106/107` `VCC`, `124` `M0`, `126/127` `EXEC`, `128..=208` inline integers `-16..=64`, `240..=248` inline floats `±0.5..±4.0` & `1/(2π)`, `253` `SCC`, `255` trailing 32-bit literal, `256..=511` VGPRs) [3].
2. **Stage De-Merger & Typed SSA IR (`ir.rs` + `passes.rs`):** Splits merged console pipeline stages (`MergedVsHs` -> `Vertex` + `Hull`; `MergedVsGs` -> `Vertex` + `Geometry`) by `StageTag` (`Shared`, `Vertex`, `Hull`, `Geometry`).
3. **Why `Wave64 -> Wave32` & WWM Lowering MUST Run Before CFG Structurization:**  
   Console RDNA2 shaders assume **64-lane waves** (`s_wqm_b64` Whole-Quad/Whole-Wave Mode, 64-bit `EXEC`/`VCC` ballot masks), whereas NVIDIA hardware runs **32-lane warps (`Wave32`)**. If CFG structurization (`OpSelectionMerge`) runs *first*, subgroup ballots or workgroup barriers lowered later can land inside divergent `if/else` branches—hanging real GPUs. Running `lower_wave64_to_wave32` **before** `structurize_cfg` is enforced at runtime (`if module.cfg_structurized { return Err(...) }`) [5].
4. **Structured `if/else` & 2D Texture Sampling (`ddad2ef`):** Decodes `v_cmp_eq_u32`, `v_cmp_lt_u32`, `v_cndmask_b32`, `s_cbranch_scc0/1`, `s_cbranch_vccz/nz`, `s_branch`, and `MIMG` `IMAGE_SAMPLE` / `IMAGE_SAMPLE_L` / `IMAGE_SAMPLE_LZ` [3]. `structurize_cfg` computes post-dominator merge blocks and emits legal `OpSelectionMerge`, `OpBranchConditional`, `OpPhi`, and `OpImageSampleExplicitLod` into SPIR-V 1.5 [5].

### 5.2 Hardware `RayQuery`, 4K Parity & Expanded Texture+Branch Verification (`vulkan_rt.rs`)
Console inline ray tracing uses `IMAGE_BVH64_INTERSECT_RAY` (opcode `0xE7`) [3]. `lower_bvh_to_ray_query` expands each `0xE7` instruction into **5 `SPV_KHR_ray_query` ops** (`OpRayQueryInitializeKHR`, `OpRayQueryProceedKHR`, `OpRayQueryGetIntersectionTypeKHR`, etc.) [5], while `vulkan_rt.rs` builds real hardware **BLAS**, **TLAS**, and fence-serialized AS copies directly on GPU RT cores [4][5].

**All Verified RTX 4060 Ti Shader & Ray-Tracing Hardware Runs (`al-gpu-probe`) [10]:**

| Run Mode / Trace | Compiler Pipeline Output | Live RTX 4060 Ti Execution | Accuracy & GPU Timing |
| :--- | :--- | :--- | :--- |
| **`--m4-rayquery` ALU** | `8` RDNA2 insns -> `237` SPIR-V 1.5 words | `64 / 64` `f32` outputs | **100% Bit-Exact** (`FNV-1a 0x817932814cf78f64`, `2.912 ms` incl. setup) |
| **`--m4-rayquery` (`64×64`)** | `68` RDNA2 insns -> `724` words (`1` BVH64 -> `5` RayQuery ops) | BLAS `2,816 B`, TLAS `2,048 B`, serialized `2,872 B`, `1,084 / 1,084` hits | **`SSIM = 1.000000`** (`0` diff px, **`0.445 ms`** GPU) |
| **`--m4-4k-parity` (`3840×2160` RT OFF)** | `75` RDNA2 insns -> `652` words (`1` WWM lowered) | `2,177,280 / 2,177,280` hits; `9 × 3.52 MiB` bounded `HOST_CACHED` chunks | **`SSIM = 1.000000`** (`0` diff px, **`1.546 ms`** GPU) |
| **`--m4-4k-parity` (`3840×2160` RT ON)** | `84` RDNA2 insns -> `841` words (`5` RayQuery ops) | **`8,294,400` (`8.29M`) hardware rays**, `2,469,869 / 2,469,869` hits; `9` chunks (`0` cap hits) | **`SSIM = 1.000000`** (**`0.783 ms`** GPU; `max diff = 1` on `52` edge px) |
| **`--m4-shader-expanded` (`64×64`)** | `52` RDNA2 insns -> `616` words (`4` blocks, `1` `OpSelectionMerge`, `1` `OpImageSampleExplicitLod`) | Sampled live `32×32` `DeviceLocal` `4 KiB`-pooled RGBA8 texture (`61,440 B` / `93.75%` align saved) across `2,048` `then` + `2,048` `else` px | **`SSIM = 1.000000`** (`0 / 4,096` diff px, `max_ch_diff = 0`, `FNV-1a 0x6636909315dd4ab5`, `rows_lost == 0`) |

*(Note on 4K timing: 4K RT ON finishes in `0.783 ms` vs. `1.546 ms` for RT OFF because RT ON offloads ray-triangle traversal to the RTX 4060 Ti's dedicated fixed-function RT cores instead of running ALU ray-intersection loops per pixel.)*

### 5.3 HDR10 / VRR Swapchain Bridge & Cross-Platform WSI (`swapchain.rs` & `wsi.rs`)
- **`crates/al-rhi/src/swapchain.rs`:** Implements `SDR sRGB`, `HDR10` (`A2B10G10R10_UNORM_ST2084`), and `scRGB Linear FP16` swapchains with `Fifo`, `Mailbox`, and `ImmediateAllowTearing` (VRR) plus a fence-drained `0×0`-safe resize state machine. Probed live on Windows: `DXGI allow_tearing = true`, **`HDR10` active (`10 bpc`, `400 nits`)**, `VK_KHR_swapchain + VK_EXT_swapchain_colorspace = true` [4][6][10].
- **`crates/al-rhi/src/wsi.rs`:** Implements cross-platform Vulkan surface negotiation across `VK_KHR_win32_surface` (Windows), `VK_KHR_wayland_surface` (Linux Wayland with fractional DPI scale + `0×0` resize coalescing), and `VK_KHR_xcb_surface` (Linux X11 fallback), plus `VendorDriverProfile::mesa_radv()` and `nvidia()` profiles.

### 5.4 Five General Runtime Shim Modules (`100.0%` Import Coverage, `ddad2ef`)
In `M1`, our initial audited import scan left **a few dozen GDK and runtime symbols** unimplemented across **dozens of system libraries**. Block 4 added five general runtime modules inside `crates/al-hle/src/` built strictly from public specs [5][6][7][8]:

| Module (`crates/al-hle/src/`) | Surface Modeled | Bridge & Hardware Link |
| :--- | :--- | :--- |
| **`bvh_builder.rs`** | `XboxBvhBuilder` (`compute_prebuild_sizes`, `BvhBatchedBuildDesc`, AS copies/rehydration, 64-bit Morton prep) | Aligns scratch/dest buffers to `256 B` and enforces `al-rhi::GraphicsDevice` fence/RT capability checks [5][6]. |
| **`xg_layout.rs`** | `xg_xs` (`XGCreateTextureComputer`, `XGSuggestSwizzleMode`) | Computes `256 B` D3D12 row pitches and mip chains (`2D`/`3D`, `RGBA8`/`RGBA16F`/`RGBA32F`/`D32F`/`BC1`/`BC3`/`BC5`/`BC7`) and routes `<= 64 KiB` textures directly into `al_rhi::SmallTexturePool` `4 KiB` packing [6][7]. |
| **`fidelityfx.rs`** | `amd_fidelityfx_loader` (`ffxCreateContext`, `ffxQuery`, `ffxDispatch`) | Models upscaler/frame-gen/denoiser contexts, quality scaling ratios (`1.0x`–`3.0x`), Halton jitter offsets, and `FlightRecorder` dispatch spans [8]. |
| **`audio_apu.rs`** | `AcpHal`, `xapu`, `chad` | Implements APU virtual heap (`ApuCreateHeap`/`ApuAlloc`), shape-context pools, `XApu` command/result queues, and `chad` DSP stream lifecycle [7]. |
| **`video_bridge.rs`** | `Bink2` video lifecycle | Models planar YUVA `BinkFrameBuffersInfo`, async thread control, seek/keyframe queries, and loop/volume state without proprietary codecs [7]. |

**Result:** Audited import coverage across **hundreds of public Win64 API-Set and GDK symbols across dozens of system libraries reached `100.0%` (full non-security symbol coverage, `0` unsupported imports remaining across native-forward, Rust-implemented, and deterministic stub dispositions)**—with zero copy-protection or security-check workarounds [10].

---

## Entry #6 — 2026-12-15: Live PE64 Memory Mapping (W^X), Native IAT Trampolines & Shader Loop Compilation (`OpLoopMerge`)

### 6.1 End-to-End PE64 Runtime Execution (`crates/al-runtime`)
Parsing a PE64 binary on disk (`al-loader`) proves our static decoder works, but running real x86-64 machine code requires putting those sections into live OS virtual memory, fixing pointers for ASLR, patching AMD-only instructions before the CPU sees them, wiring imported functions into our Rust runtime shims, and locking down page permissions so code is never simultaneously writable and executable (**`W^X`**).

```mermaid
flowchart LR
    RAW["Raw PE64 Bytes"] --> MAP["1. VirtualAlloc / mmap (RW) + Copy Sections"]
    MAP --> REL["2. Apply .reloc (DIR64 / HIGHLOW delta)"]
    REL --> TLS["3. Init Static TLS (Index + 48 B Slot + Callbacks)"]
    TLS --> ISA["4. Eager .pdata AMD-ISA Patch (CLZERO -> Relay + Stub)"]
    ISA --> IAT["5. Bind IAT -> 36 B Win64 ABI Thunk Arena"]
    IAT --> WX["6. Lock W^X: .text=RX | .rdata/.pdata=R | .data=RW"]
    WX --> EXEC["7. Native Win64 Entry Execution -> Rust HLE Shims"]
```

1. **Aligned `W^X` Image Mapping (`crates/al-runtime/src/mapper.rs`):**
   - `MappedPe64Image::map_from_pe` allocates page-aligned virtual memory via Win32 `VirtualAlloc(..., MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)` on Windows (and POSIX `mmap(..., PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS)` on Linux), copies headers and sections to their exact virtual addresses, and leaves the buffer writable only during binding [1].
   - Once binding finishes, `finalize_wx_protections` invokes `VirtualProtect` / `mprotect` per section (`4 KiB` page granularity): executable `.text` becomes **`PAGE_EXECUTE_READ` (`RX`)**, read-only `.rdata`/`.pdata`/`.reloc`/headers become **`PAGE_READONLY` (`R`)**, and `.data` stays **`PAGE_READWRITE` (`RW`)**. `RWX` is never allocated; even sections marked both `MEM_EXECUTE` and `MEM_WRITE` are clamped strictly to `RX`, and `as_mut_slice()` rejects writes once locked.
2. **Relocation, Static TLS & Eager `.pdata` Patching (`crates/al-runtime/src/binder.rs`):**
   - Applies `.reloc` (`DIR64` / `HIGHLOW`) against the live OS ASLR delta `actual_base - preferred_image_base`.
   - Installs `tls_index` at `AddressOfIndex`, materializes the initial `[template_data | zero_fill]` thread slot, and records rebased TLS callback addresses.
   - Walks `.pdata` `RUNTIME_FUNCTION` records and patches AMD-only sites directly in `.text` while `.text` is still `RW`. For 3-byte `CLZERO` (`0F 01 FC`), it installs a 2-byte `EB rel8` jump to a 7-byte relay (`E8 rel32` + `EB rel8`) in nearby `0xCC` slack that calls our generated `REP STOSQ` cache-line-zeroing stub [2].
3. **Live `extern "win64"` IAT Trampolines (Zero Global State):**
   - Each imported symbol in `pe.imports` receives a **36-byte x86-64 Win64 ABI trampoline stub** inside a separate `W^X` `ExecutableThunkArena` (`RW` during emit -> `RX` before execution):
     ```text
     48 B8 <slot_ctx_ptr>   ; mov rax, slot_ctx
     48 83 EC 38            ; sub rsp, 0x38          (keep 16 B stack alignment + 32 B shadow)
     48 89 44 24 20         ; mov [rsp + 0x20], rax  (5th Win64 arg: *mut IatSlotContext)
     48 B8 <trampoline_fn>  ; mov rax, al_iat_trampoline
     FF D0                  ; call rax               (RCX, RDX, R8, R9 preserved intact)
     48 83 C4 38            ; add rsp, 0x38
     C3                     ; ret
     ```
   - The 8-byte host address of each stub is written into its IAT slot (`first_thunk_rva + i * 8`). When mapped x86-64 code executes `CALL qword ptr [rip + disp32]`, control enters `extern "win64" fn al_iat_trampoline(arg0, arg1, arg2, arg3, slot_ctx)`, which routes directly into `HleDispatchTable::dispatch` and returns the result in `RAX` [1].
4. **Verified End-to-End Execution (`crates/al-runtime/tests/live_pe64_exec.rs`):**
   - Synthesizes a 5-section PE64 executable (`.text`, `.rdata`, `.pdata`, `.reloc`, `.data`) containing a `DIR64`-relocated `.data` pointer (`RVA 0x5040`), static TLS (`16 B` template + `32 B` zero-fill + `2` callbacks), `CLZERO` (`0F 01 FC`) at `0x100C`, and two `CALL [rip + disp32]` IAT calls (`XSystemGetDeviceType`, `XMemAlloc`).
   - On Windows x86-64 (`i7-13700F`), `Pe64Runtime::execute_entry_point()` runs the mapped entry point natively after `W^X` locking: the patched `CLZERO` stub zeroes the `0xAA`-filled 64-byte cache line in `.data` (`0x5000..0x5040`) with **`0` `#UD` traps**, `XSystemGetDeviceType` returns `6` (`XboxScarlettAnaconda`), `XMemAlloc(0x2000, 0x1000, 0x42)` allocates `8,192 B` at `0x0000_0100_0000_0000`, and the entry function returns exact **`0x0000_0100_0000_0006`** with **`rows_lost == 0`**.

### 6.2 Shader Compiler Loop Control Flow (`OpLoopMerge`) & Graphics Stages (`Vertex` / `Fragment`)
Previously, `al-shader` handled forward `if/else` selection merges (`OpSelectionMerge`), which could not express iterative GPU loops. We extended `rdna2.rs`, `ir.rs`, `passes.rs`, and `spirv.rs` to lift backward RDNA2 branches into full structured SPIR-V 1.5 loops and graphics vertex/fragment stages [3][5]:

1. **Back-Edge Detection, Pre-Allocated `OpPhi` & `OpLoopMerge` (`ir.rs` + `spirv.rs`):**
   - Before lifting basic blocks, `lift_rdna2_to_ir` scans `s_branch` and `s_cbranch_*` instructions for backward targets (`target_block <= current_block`) and records `(header, latch)` pairs.
   - At each loop header, it scans the loop body `[header..=latch]` for written VGPRs/SGPRs (`s_add_u32`, `s_sub_u32`, `v_fma_f32`, etc.) and pre-allocates **`OpPhi`** nodes at the very top of the header block (seeding the `(preheader, initial_value)` edge). Once the latch block finishes lifting, the `(latch, updated_value)` incoming edge is backpatched onto every header `OpPhi`.
   - Top-tested loops emit `IrTerminator::LoopBranch` (`OpLoopMerge %merge %continue None` + `OpBranchConditional`), while bottom-tested `do-while` conditional back-edges insert a dedicated continue block (`IrTerminator::LoopHeaderBranch`) so SPIR-V dominance rules hold for both loop shapes [5].
   - During SPIR-V 1.5 codegen, forward-referenced `OpPhi` back-edge operands are recorded in `phi_patches` and resolved in word memory once every block's SSA values are emitted, and `validate_spirv` verifies that every `OpLoopMerge` is immediately followed by `OpBranch` or `OpBranchConditional`.
2. **Vertex & Fragment SPIR-V 1.5 Emitters (`rdna2.rs` + `ir.rs` + `spirv.rs`):**
   - Added RDNA2 `EXP` (`0b111110`) instruction decoding/encoding (`POS0` target `12`, `PARAM0` target `32`, `MRT0` target `0`) and IR ops `LoadInput`, `StoreBuiltInPosition`, and `StoreOutput`.
   - `emit_spirv` now emits valid **`OpExecutionModel Vertex`** (with `Block`-decorated `PerVertex` `BuiltIn Position` + `Location 0` color output) and **`OpExecutionModel Fragment`** (with `OpExecutionMode OriginUpperLeft` + `Location 0` input -> `Location 0` RGBA output) SPIR-V 1.5 modules alongside `GLCompute` [5].
3. **Live RTX 4060 Ti Hardware Verification (`al-gpu-probe --m4-shader-loops`):**
   - Compiled an **`11`-instruction RDNA2 compute shader** containing an **8-iteration counted `v_fma_f32` loop** (`acc = fma(acc, 1.125, in[gid.x])`, `s_cmp_lt_u32`, `s_cbranch_scc0`, `s_add_u32`, backward `s_branch`) into **`274` SPIR-V 1.5 words** (`4` IR blocks, `loop_merge_count = 1`, `2` `OpPhi` nodes).
   - Executed across `64` threads on live **`NVIDIA GeForce RTX 4060 Ti`** (`Vulkan 1.4.357`) and read back via `HOST_CACHED` staging (`256 B`, `0` cap hits, `12,276 µs` incl. pipeline setup):
     - **`diff_elements = 0 / 64`**, **`bit_exact_match = true`**, **`sha256_match = true`** (`SHA-256 2941438c313e31ac91832c38287af1b6518e225d02b8eca35311dee274cee68a`, `FNV-1a 0x351970b52ce1f1ac`), **`rows_lost = 0`** (`progress/traces/m4-shader-loops-hardware.json`) [10].

---

## Entry #7 — 2026-12-15: Real 30-Minute Unattended RTX 4060 Ti Endurance Soak & Leak-Watchdog Proof (`M5`, `--m5-30min-soak`)

### Why a Real 30-Minute Unattended Soak Matters
Fast synthetic runs only prove that a memory allocator works for a few seconds. Real graphics workloads run for half an hour or longer while other desktop applications open, allocate video memory, and close again. Slow leaks—even `1 MiB` per minute—or slab fragmentation that fails to return memory after repeated pressure spikes only surface when real Vulkan allocations, background DMA transfers, timeline fences, and driver budget queries run continuously over real wall-clock minutes.

To prove long-run stability on live hardware, we added `--m5-30min-soak` to `al-gpu-probe` (`crates/al-rhi/src/bin/al-gpu-probe.rs`) and executed an unattended **`1,800.00`-second (`30.0`-minute)** endurance soak on our local **`NVIDIA GeForce RTX 4060 Ti`** (`8,188 MiB` total VRAM, `7,181.00 MiB` live `VK_EXT_memory_budget` baseline) [4][10].

### 7.1 Real-Time 30-Minute Schedule, External Pressure Cycles & Live `VK_EXT_memory_budget` Loop
The soak loop runs **`180` sub-ticks** paced strictly by `Instant::now()` wall-clock targets every **`10` seconds**, aggregated into **`31` minute-level telemetry samples (`M00` baseline + `M01`–`M30`)** spanning **`6` consecutive 5-minute stress/recovery cycles**:

1. **Minutes `0–1` (`Baseline`):** AnotherLayer holds `67` `64 MiB` `DEVICE_LOCAL` streaming slabs (`4,288 MiB`), a `32.00 MiB` bounded `2 MiB` placed-block reuse pool (`16` slabs), a `16 MiB` ReBAR `Upload` ring, and a `4 MiB` `HOST_CACHED` `Readback` staging buffer (`4,365.99 MiB` total live usage, `2,815.01 MiB` headroom, `60.80%` raw utilization).
2. **Minutes `2–3` (`ExternalSurge`):** An independent `ExternalVulkanPressure` `VkInstance`/`VkDevice` opens and steps real `DEVICE_LOCAL` `vkAllocateMemory` chunks (`320 MiB/sub-tick`) up to **`+1,920.00 MiB` (`+1.875 GiB`)** while honoring a safety guard (`max_safe_total_util = 0.885`, `min_safe_headroom = 800 MiB`) [4]. Simultaneously, Windows/NVIDIA `VK_EXT_memory_budget` tightens our process `heapBudget` from **`7,181.00 MiB` down to `6,920.10 MiB` (`6,919.48 MiB` min)**—pushing raw utilization past `85.98%` and dropping headroom to **`969.82 MiB`**.
3. **Smooth Closed-Loop Slab Shedding (Zero Hardcoded `if/else` Cliffs):** `AdaptiveVramController` filters live `VK_EXT_memory_budget` utilization through an exponential moving average (`ema_alpha = 0.40`) and enters `Elevated` above `0.82`. Smoothstep actuators (`throttle_factor` peaking at **`0.4000`**, `reported_budget_clamp_ratio` dropping to **`0.8600`**) drive two automatic responses without any VRAM-tier special cases:
   - `VulkanStreamingEngine::apply_adaptive_actuators` multiplies headroom smoothstep (`0.05..0.25`), throttle scaling, and clamp ratio to lower `effective_reuse_cap_bytes` from **`32.00 MiB` down to `12.77 MiB`** and immediately frees only fence-retired (`completed_fence >= retired_fence`) LRU `2 MiB` `VkDeviceMemory` slabs (**`105` slabs evicted** across the 6 cycles, **`0` fence stalls**).
   - `sync_streaming_cache` sheds `64 MiB` streaming slabs smoothly, pulling our own `al_workload_mib` down from **`4,365.99 MiB` to `3,705.66 MiB`**, keeping total GPU usage safely at `5,625.66 MiB` (`1,294.44 MiB` headroom) even with `+1,920.00 MiB` of external load active.
4. **Minute `4` (`Recovery`):** `ExternalVulkanPressure::release_all()` calls `vkFreeMemory` on all external chunks. Within `3` consecutive `10`-second sub-ticks below `exit_elevated_ratio = 0.74` (`30`s hysteresis dwell), `AdaptiveVramController` returns cleanly to `Nominal` (`throttle_factor = 0.0`, `clamp_ratio = 1.0`), `effective_reuse_cap_bytes` returns to **`32.00 MiB`**, and `sync_streaming_cache` + reuse bursts restore our exact **`4,365.99 MiB`** baseline footprint in every single cycle (**`6/6` recoveries at minutes `5, 10, 15, 20, 25, 30`**).

### 7.2 Continuous GPU Work & Rolling Least-Squares Leak Watchdog (`+0.0000 MiB/min`)
Every `10`-second sub-tick executes real GPU work rather than sleeping idly:
- **Async Transfer Queue + Timeline Semaphores:** **`1,134` async DMA uploads** (`13,553,664 B`) over the dedicated transfer queue and `ReBAR` staging ring, synchronized by **`1,315` completed `VK_KHR_timeline_semaphore` waits** [4].
- **Suballocation & Placed Reuse:** **`181` `4 KiB` small-texture allocations** saving **`11,120,640 B`** (`10.61 MiB`) vs. unpooled `64 KiB` alignment, plus **`687` placed-block reuse hits** (`267` misses from pressure-evicted slabs).
- **Bounded `HOST_CACHED` Readback:** **`180` byte-exact `4 KiB` readback verifications** (`741,376 B` total) plus **`1` verified `4 MiB` cap enforcement hit** (`5 MiB` readback rejected with `ErrorKind::BudgetExhausted`).

Every sample feeds `MemoryGrowthWatchdog` (`crates/al-rhi/src/watchdog.rs`), which fits an ordinary least-squares (OLS) linear regression slope in **`MiB/min`** over the rolling steady-state window (`t_i` in minutes, `y_i` in `MiB`):

```text
  slope_mib_per_min = sum((t_i - mean_t) * (y_i - mean_y)) / sum((t_i - mean_t)^2)
```

To avoid false alarms when an external app suddenly opens (`+128 MiB` step jump) or closes (`-64 MiB` drop), `full_watchdog` resets its rolling window on large step discontinuities and only flags `LeakDetected` after `4` consecutive climbing intervals exceeding `1.0 MiB/min` and `12.0 MiB` net growth. In parallel, `steady_watchdog` evaluates every steady-state baseline and post-recovery minute sample (`19` samples spanning `M00`–`M30`) against a tighter `0.50 MiB/min` threshold.

<svg viewBox="0 0 820 320" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Measured 30-Minute 6-Cycle RTX 4060 Ti VRAM Endurance Soak">
  <rect x="0" y="0" width="820" height="320" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="64" y="22" font-family="sans-serif" font-size="13" font-weight="700" fill="#0f172a">RTX 4060 Ti Live 30-Minute Endurance Soak (M00–M30 · 6 Cycles · Steady OLS = +0.0000 MiB/min)</text>
  <line x1="64.0" y1="38" x2="64.0" y2="268" stroke="#f1f5f9" stroke-width="1"/>
  <text x="64.0" y="286" text-anchor="middle" font-family="monospace" font-size="11" fill="#475569">M00</text>
  <line x1="186.0" y1="38" x2="186.0" y2="268" stroke="#f1f5f9" stroke-width="1"/>
  <text x="186.0" y="286" text-anchor="middle" font-family="monospace" font-size="11" fill="#475569">M05</text>
  <line x1="308.0" y1="38" x2="308.0" y2="268" stroke="#f1f5f9" stroke-width="1"/>
  <text x="308.0" y="286" text-anchor="middle" font-family="monospace" font-size="11" fill="#475569">M10</text>
  <line x1="430.0" y1="38" x2="430.0" y2="268" stroke="#f1f5f9" stroke-width="1"/>
  <text x="430.0" y="286" text-anchor="middle" font-family="monospace" font-size="11" fill="#475569">M15</text>
  <line x1="552.0" y1="38" x2="552.0" y2="268" stroke="#f1f5f9" stroke-width="1"/>
  <text x="552.0" y="286" text-anchor="middle" font-family="monospace" font-size="11" fill="#475569">M20</text>
  <line x1="674.0" y1="38" x2="674.0" y2="268" stroke="#f1f5f9" stroke-width="1"/>
  <text x="674.0" y="286" text-anchor="middle" font-family="monospace" font-size="11" fill="#475569">M25</text>
  <line x1="796.0" y1="38" x2="796.0" y2="268" stroke="#f1f5f9" stroke-width="1"/>
  <text x="796.0" y="286" text-anchor="middle" font-family="monospace" font-size="11" fill="#475569">M30</text>
  <line x1="64" y1="268.0" x2="796" y2="268.0" stroke="#e2e8f0" stroke-width="1"/>
  <text x="56" y="272.0" text-anchor="end" font-family="monospace" font-size="11" fill="#475569">0 GiB</text>
  <line x1="64" y1="210.5" x2="796" y2="210.5" stroke="#e2e8f0" stroke-width="1"/>
  <text x="56" y="214.5" text-anchor="end" font-family="monospace" font-size="11" fill="#475569">2 GiB</text>
  <line x1="64" y1="153.0" x2="796" y2="153.0" stroke="#e2e8f0" stroke-width="1"/>
  <text x="56" y="157.0" text-anchor="end" font-family="monospace" font-size="11" fill="#475569">4 GiB</text>
  <line x1="64" y1="95.5" x2="796" y2="95.5" stroke="#e2e8f0" stroke-width="1"/>
  <text x="56" y="99.5" text-anchor="end" font-family="monospace" font-size="11" fill="#475569">6 GiB</text>
  <line x1="64" y1="38.0" x2="796" y2="38.0" stroke="#e2e8f0" stroke-width="1"/>
  <text x="56" y="42.0" text-anchor="end" font-family="monospace" font-size="11" fill="#475569">8 GiB</text>
  <rect x="149.4" y="38" width="24.4" height="230" fill="#fef3c7" opacity="0.65"/>
  <rect x="271.4" y="38" width="24.4" height="230" fill="#fef3c7" opacity="0.65"/>
  <rect x="393.4" y="38" width="24.4" height="230" fill="#fef3c7" opacity="0.65"/>
  <rect x="515.4" y="38" width="24.4" height="230" fill="#fef3c7" opacity="0.65"/>
  <rect x="637.4" y="38" width="24.4" height="230" fill="#fef3c7" opacity="0.65"/>
  <rect x="759.4" y="38" width="24.4" height="230" fill="#fef3c7" opacity="0.65"/>
  <path d="M 64.0,268.0 L 64.0,268.0 L 88.4,268.0 L 112.8,268.0 L 137.2,223.1 L 161.6,214.1 L 186.0,268.0 L 210.4,268.0 L 234.8,268.0 L 259.2,223.1 L 283.6,214.1 L 308.0,268.0 L 332.4,268.0 L 356.8,268.0 L 381.2,223.1 L 405.6,214.1 L 430.0,268.0 L 454.4,268.0 L 478.8,268.0 L 503.2,223.1 L 527.6,214.1 L 552.0,268.0 L 576.4,268.0 L 600.8,268.0 L 625.2,223.1 L 649.6,214.1 L 674.0,268.0 L 698.4,268.0 L 722.8,268.0 L 747.2,223.1 L 771.6,214.1 L 796.0,268.0 L 796.0,268.0 Z" fill="#f97316" opacity="0.16"/>
  <polyline fill="none" stroke="#64748b" stroke-width="1.8" stroke-dasharray="5 4" points="64.0,66.4 88.4,66.4 112.8,66.4 137.2,73.7 161.6,73.7 186.0,66.4 210.4,66.4 234.8,66.4 259.2,73.7 283.6,73.7 308.0,66.4 332.4,66.4 356.8,66.4 381.2,73.7 405.6,73.7 430.0,66.4 454.4,66.4 478.8,66.4 503.2,73.7 527.6,73.7 552.0,66.4 576.4,66.4 600.8,66.4 625.2,73.7 649.6,73.7 674.0,66.4 698.4,66.4 722.8,66.4 747.2,73.7 771.6,73.7 796.0,66.4"/>
  <polyline fill="none" stroke="#f97316" stroke-width="2.2" stroke-linejoin="round" points="64.0,268.0 88.4,268.0 112.8,268.0 137.2,223.1 161.6,214.1 186.0,268.0 210.4,268.0 234.8,268.0 259.2,223.1 283.6,214.1 308.0,268.0 332.4,268.0 356.8,268.0 381.2,223.1 405.6,214.1 430.0,268.0 454.4,268.0 478.8,268.0 503.2,223.1 527.6,214.1 552.0,268.0 576.4,268.0 600.8,268.0 625.2,223.1 649.6,214.1 674.0,268.0 698.4,268.0 722.8,268.0 747.2,223.1 771.6,214.1 796.0,268.0"/>
  <polyline fill="none" stroke="#2563eb" stroke-width="2.5" stroke-linejoin="round" points="64.0,145.4 88.4,145.4 112.8,145.4 137.2,145.9 161.6,164.0 186.0,145.4 210.4,145.4 234.8,145.4 259.2,145.9 283.6,164.0 308.0,145.4 332.4,145.4 356.8,145.4 381.2,145.9 405.6,164.0 430.0,145.4 454.4,145.4 478.8,145.4 503.2,145.9 527.6,164.0 552.0,145.4 576.4,145.4 600.8,145.4 625.2,145.9 649.6,164.0 674.0,145.4 698.4,145.4 722.8,145.4 747.2,145.9 771.6,164.0 796.0,145.4"/>
  <polyline fill="none" stroke="#0f172a" stroke-width="2.6" stroke-linejoin="round" points="64.0,145.4 88.4,145.4 112.8,145.4 137.2,101.0 161.6,110.1 186.0,145.4 210.4,145.4 234.8,145.4 259.2,101.0 283.6,110.1 308.0,145.4 332.4,145.4 356.8,145.4 381.2,101.0 405.6,110.1 430.0,145.4 454.4,145.4 478.8,145.4 503.2,101.0 527.6,110.1 552.0,145.4 576.4,145.4 600.8,145.4 625.2,101.0 649.6,110.1 674.0,145.4 698.4,145.4 722.8,145.4 747.2,101.0 771.6,110.1 796.0,145.4"/>
  <line x1="64" y1="145.4" x2="796" y2="145.4" stroke="#059669" stroke-width="1.8" stroke-dasharray="3 3"/>
  <text x="790" y="55" text-anchor="end" font-family="monospace" font-size="11" font-weight="700" fill="#059669">Watchdog Steady OLS: 4,365.99 MiB (+0.0000 MiB/min · Healthy)</text>
  <g font-family="sans-serif" font-size="11" fill="#334155">
    <line x1="64" y1="305" x2="82" y2="305" stroke="#0f172a" stroke-width="2.6"/>
    <text x="87" y="309">Total Used VRAM</text>
    <line x1="199" y1="305" x2="217" y2="305" stroke="#2563eb" stroke-width="2.5"/>
    <text x="222" y="309">AnotherLayer Workload</text>
    <line x1="329" y1="305" x2="347" y2="305" stroke="#f97316" stroke-width="2.2"/>
    <text x="352" y="309">External Surge (+1.88 GiB)</text>
    <line x1="519" y1="305" x2="537" y2="305" stroke="#64748b" stroke-width="1.8" stroke-dasharray="5 4"/>
    <text x="542" y="309">VK_EXT_memory_budget</text>
    <line x1="699" y1="305" x2="717" y2="305" stroke="#059669" stroke-width="1.8" stroke-dasharray="3 3"/>
    <text x="722" y="309">OLS Trend</text>
  </g>
</svg>

| 30-Minute Live Soak Metric (`NVIDIA GeForce RTX 4060 Ti`, `Vulkan 1.4.357`) | Observed Value |
| :--- | :--- |
| **Elapsed Wall-Clock Duration / Samples** | **`1,800.00 s` (`30.0` min)** · `31` samples (`M00`–`M30`) · `180` sub-ticks |
| **External Surge & Bidirectional Recoveries** | **`6 / 6` full recoveries** (minutes `5, 10, 15, 20, 25, 30`) · `+1,920.00 MiB` peak surge |
| **VRAM Envelope (`VK_EXT_memory_budget`)** | Baseline `4,365.99 MiB` · Peak `5,949.66 MiB` · Min headroom `969.82 MiB` |
| **Watchdog OLS Slope (`MemoryGrowthWatchdog`)** | **`+0.0000 MiB/min`** (both steady-state `19`-pt & full `31`-pt) · `0` alerts · **`Healthy`** |
| **Async GPU Transfers, Reuse & Readback** | `1,134` async uploads (`13,553,664 B`) · `1,315` fences · `105` reuse evictions · `180` readbacks |
| **Error & Telemetry Loss Counters** | **`0` OOM** · **`0` `VK_ERROR_DEVICE_LOST`** · **`rows_lost = 0`** (`progress/traces/m5-30min-soak-hardware.json`) [10] |

---

## Entry #8 — 2026-12-15: Live RDNA2 Vertex + Fragment 3D Graphics Pipeline & Depth-Tested Rendering on RTX 4060 Ti (`M4`, `--m4-3d-graphics`)

### Why a Real Depth-Tested 3D Graphics Pipeline Matters
Up through Entry #7, our live hardware shaders ran either compute kernels (including `4K` ray queries and `8`-iteration FMA loops) or flat `2D` triangle oracles. Real 3D scenes are different: triangles exist at varying depths (`Z`), tilt away from the camera in perspective (`clip.w`), intersect one another in 3D space, and rely on a **Vertex Shader** passing interpolated `UV` coordinates and lighting colors into a **Fragment Shader** that samples a GPU-resident texture while a hardware **Depth Buffer** (`Z-buffer`) decides pixel-by-pixel which surface sits in front.

Painter's algorithm (sorting whole triangles back-to-front on the CPU) breaks down whenever two surfaces physically cross through each other in 3D space. Only a real hardware depth buffer (`VK_FORMAT_D32_SFLOAT` with `VK_COMPARE_OP_LESS` and depth writes enabled) can draw both halves of two intersecting planes cleanly [4].

### 8.1 Extending `al-shader` for Paired 3D Vertex & Textured Fragment Stages
In `crates/al-shader`, we added explicit `StageInputAttr` VGPR bindings (`lift_rdna2_to_ir_with_inputs`, `compile_rdna2_to_spirv_with_inputs`) and channel-mask-aware `EXP` (`0b111110`) lifting (`en_mask = 0x3` -> `Vec2F32`, `0xF` -> `Vec4F32`) so RDNA2 graphics stages bind arbitrary vertex inputs and interpolants cleanly [3][5]:

1. **RDNA2 3D Vertex Shader (`m4_rdna2_3d_vertex`, `4` RDNA2 instructions -> `268` SPIR-V 1.5 words):**
   - Receives `Location 0` clip-space `vec4` position `(x, y, z, w)` in `v[0..3]`, `Location 1` `vec2` UV `(u, v)` in `v[4..5]`, and `Location 2` `vec4` lighting color `(r, g, b, a)` in `v[8..11]`.
   - Exports `POS0` (`target 12` -> `gl_PerVertex.gl_Position`), `PARAM0` (`target 32`, `en_mask = 0x3` -> `Location 0` `vec2` UV), and `PARAM1` (`target 33`, `en_mask = 0xF` -> `Location 1` `vec4` lighting color).
2. **RDNA2 3D Fragment Shader (`m4_rdna2_3d_fragment`, `7` RDNA2 instructions -> `295` SPIR-V 1.5 words):**
   - Receives perspective-interpolated `Location 0` `vec2` UV (`v[0..1]`) and `Location 1` `vec4` color (`v[4..7]`).
   - Executes `MIMG` `IMAGE_SAMPLE_LZ` (`vaddr = v[0..1]`, `srsrc = s[0..3]` `binding 0` `SampledImage2d`, `ssamp = s[4..7]` `binding 1` `Sampler`) lowered to `OpSampledImage` + `OpImageSampleExplicitLod` (`Lod = 0.0`) into `v[12..15]` [3][5].
   - Modulates every channel by the interpolated vertex lighting via `v_mul_f32` (`v[16..19] = v[12..15] * v[4..7]`) and exports `MRT0` (`target 0` -> `Location 0` `vec4` RGBA).

### 8.2 Live Vulkan 1.4 Dynamic Rendering, `D32_SFLOAT` Depth Buffer & Bounded Chunked Readback
In `crates/al-rhi/src/vulkan_3d.rs`, `execute_rdna2_3d_graphics` builds a full `1280x720` (`HD 720p`) Vulkan graphics pipeline (`VK_KHR_dynamic_rendering`, zero external crates) [4]:

<svg viewBox="0 0 820 220" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="AnotherLayer Live 3D Vulkan Graphics Pipeline Architecture">
  <rect x="0" y="0" width="820" height="220" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="20" y="24" font-family="sans-serif" font-size="13" font-weight="700" fill="#0f172a">Live 3D Graphics Pipeline (RDNA2 -&gt; SPIR-V 1.5 -&gt; RTX 4060 Ti Vulkan 1.4 · 1280x720)</text>
  <rect x="20" y="48" width="138" height="72" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>
  <text x="89" y="70" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#1e3a8a">Vertex Buffer (40 B/v)</text>
  <text x="89" y="87" text-anchor="middle" font-family="monospace" font-size="10" fill="#1e40af">Loc0: vec4 clip_pos</text>
  <text x="89" y="100" text-anchor="middle" font-family="monospace" font-size="10" fill="#1e40af">Loc1: vec2 uv</text>
  <text x="89" y="113" text-anchor="middle" font-family="monospace" font-size="10" fill="#1e40af">Loc2: vec4 light</text>
  <line x1="158" y1="84" x2="180" y2="84" stroke="#475569" stroke-width="1.8"/>
  <polygon points="180,80 188,84 180,88" fill="#475569"/>
  <rect x="188" y="48" width="136" height="72" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="256" y="70" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#14532d">RDNA2 3D Vertex</text>
  <text x="256" y="87" text-anchor="middle" font-family="monospace" font-size="10" fill="#166534">4 insns -&gt; 268 words</text>
  <text x="256" y="101" text-anchor="middle" font-family="monospace" font-size="10" fill="#166534">POS0 + PARAM0/1</text>
  <text x="256" y="114" text-anchor="middle" font-family="monospace" font-size="10" fill="#166534">CCW Backface Cull</text>
  <line x1="324" y1="84" x2="346" y2="84" stroke="#475569" stroke-width="1.8"/>
  <polygon points="346,80 354,84 346,88" fill="#475569"/>
  <rect x="354" y="48" width="144" height="72" rx="6" fill="#fefce8" stroke="#ca8a04" stroke-width="1.5"/>
  <text x="426" y="70" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#713f12">Raster + Z-Buffer</text>
  <text x="426" y="87" text-anchor="middle" font-family="monospace" font-size="10" fill="#854d0e">VK_FORMAT_D32_SFLOAT</text>
  <text x="426" y="101" text-anchor="middle" font-family="monospace" font-size="10" fill="#854d0e">VK_COMPARE_OP_LESS</text>
  <text x="426" y="114" text-anchor="middle" font-family="monospace" font-size="10" fill="#854d0e">Persp 1/w Interp</text>
  <line x1="498" y1="84" x2="520" y2="84" stroke="#475569" stroke-width="1.8"/>
  <polygon points="520,80 528,84 520,88" fill="#475569"/>
  <rect x="528" y="48" width="144" height="72" rx="6" fill="#faf5ff" stroke="#9333ea" stroke-width="1.5"/>
  <text x="600" y="70" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#581c87">RDNA2 3D Fragment</text>
  <text x="600" y="87" text-anchor="middle" font-family="monospace" font-size="10" fill="#6b21a8">7 insns -&gt; 295 words</text>
  <text x="600" y="101" text-anchor="middle" font-family="monospace" font-size="10" fill="#6b21a8">OpImageSampleExplicitLod</text>
  <text x="600" y="114" text-anchor="middle" font-family="monospace" font-size="10" fill="#6b21a8">tex * light -&gt; MRT0</text>
  <line x1="672" y1="84" x2="694" y2="84" stroke="#475569" stroke-width="1.8"/>
  <polygon points="694,80 702,84 694,88" fill="#475569"/>
  <rect x="702" y="48" width="98" height="72" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
  <text x="751" y="70" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#164e63">Color + Present</text>
  <text x="751" y="87" text-anchor="middle" font-family="monospace" font-size="10" fill="#155e75">R8G8B8A8_UNORM</text>
  <text x="751" y="101" text-anchor="middle" font-family="monospace" font-size="10" fill="#155e75">2x 1.76 MiB RB</text>
  <text x="751" y="114" text-anchor="middle" font-family="monospace" font-size="10" fill="#155e75">SwapchainBridge</text>
  <rect x="498" y="146" width="224" height="54" rx="6" fill="#fff7ed" stroke="#ea580c" stroke-width="1.5"/>
  <text x="610" y="166" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#7c2d12">4 KiB Pooled 32x32 RGBA8 Texture</text>
  <text x="610" y="183" text-anchor="middle" font-family="monospace" font-size="10" fill="#9a3412">DeviceLocal 4,096 B (saved 61,440 B / 93.75%)</text>
  <text x="610" y="195" text-anchor="middle" font-family="monospace" font-size="10" fill="#9a3412">VK_FILTER_LINEAR + REPEAT Descriptor Set 0</text>
  <line x1="600" y1="146" x2="600" y2="128" stroke="#ea580c" stroke-width="1.8"/>
  <polygon points="596,128 600,120 604,128" fill="#ea580c"/>
  <rect x="20" y="146" width="458" height="54" rx="6" fill="#f8fafc" stroke="#94a3b8" stroke-width="1"/>
  <text x="34" y="167" font-family="sans-serif" font-size="11" font-weight="700" fill="#0f172a">Verified RTX 4060 Ti Parity vs. Pure-Rust 3D Z-Buffer Reference</text>
  <text x="34" y="185" font-family="monospace" font-size="10.5" fill="#059669">SSIM = 0.999908 | max_channel_diff = 1 | depth_occlusion_inversions = 0 | gpu = 658 us</text>
</svg>

- **Vertex Stream (`40 B` stride):** `Location 0` (`VK_FORMAT_R32G32B32A32_SFLOAT` at offset `0`), `Location 1` (`VK_FORMAT_R32G32_SFLOAT` at offset `16`), `Location 2` (`VK_FORMAT_R32G32B32A32_SFLOAT` at offset `24`), uploaded via `Upload -> DeviceLocal` `vkCmdCopyBuffer`.
- **Intersecting 3D Scene & Backface Cull (`15` vertices, `21` indices):** Two oppositely tilted `3D` planes (`z = 1.80..4.20`) that physically intersect down the center (`Quad A` cool cyan in front on the left; `Quad B` warm coral-gold in front on the right), occluded by a foreground emerald diamond (`z = 1.35..1.50`), plus a back-facing clockwise triangle discarded by `VK_CULL_MODE_BACK_BIT` (`VK_FRONT_FACE_COUNTER_CLOCKWISE`).
- **`4 KiB`-Pooled Texture Sampling:** A `32x32` RGBA8 texture (`4,096 B`) uploaded asynchronously through `VulkanStreamingEngine::alloc_and_upload_small_texture` (effective `4 KiB` alignment saving `61,440 B` vs. `64 KiB`), bound at Descriptor Set `0` (`binding 0` `SAMPLED_IMAGE`, `binding 1` `SAMPLER` with `VK_FILTER_LINEAR` and `VK_SAMPLER_ADDRESS_MODE_REPEAT`).
- **Bounded Chunked Readback & `SwapchainBridge`:** Reads back the `1280x720` (`3,686,400 B`) color target in **`2` bounded `1,843,200 B` (`1.76 MiB`) `HOST_CACHED` chunks** (`0` cap hits against the `4 MiB` limit) while exercising `SwapchainBridge` (`HDR10_A2B10G10R10_UNORM_ST2084`, `ImmediateAllowTearing`, VRR/HDR10 active) [4][6].
- **Live RTX 4060 Ti Results (`progress/traces/m4-3d-graphics-hardware.json`):** Compared pixel-by-pixel against our pure-Rust 3D reference rasterizer (`8`-bit subpixel top-left rule, perspective `1/w` attribute interpolation, bilinear repeat sampling, `f32` Z-buffer): **`SSIM = 0.999908`**, **`max_channel_diff = 1`** across all `921,600` pixels (`433,534` covered pixels, `0` edge coverage discrepancies), **`depth_occlusion_inversions = 0`**, **`658 µs` GPU execution**, **`rows_lost = 0`** [10].

---

## Entry #9 — 2026-12-15: Multi-Threaded PE64 Execution, Per-Thread TLS, SEH Unwind Registration & Async VFS Streaming (`M5`, Block B)

### Why Multi-Threading, Per-Thread TLS, SEH Unwinding, and Async File Streaming Matter
Up through Entry #8, our PE64 execution runner (`al-runtime`) ran machine code on a single OS thread, and our HLE layer (`al-hle`) queued `XAsync` work items synchronously without a live sandboxed filesystem. Real workloads behave nothing like that:
1. **Multiple CPU threads run simultaneously:** Worker threads spin up via `CreateThread`, share resources under `SRWLOCK` locks and `Event` handles, allocate memory with `XMemAlloc`, and expect their own private thread-local variables (`TlsAlloc`/`TlsSetValue`/`TlsGetValue` and static `.tls` sections) never to collide with sibling threads.
2. **Dynamically mapped code must unwind cleanly:** When our loader maps x86-64 machine code into fresh `VirtualAlloc` pages (`W^X` `PAGE_EXECUTE_READ`), Windows does not automatically know where functions start, end, or save registers on the stack unless we register `.pdata` `RUNTIME_FUNCTION` descriptors with the OS unwinder (`RtlAddFunctionTable`) [1].
3. **Disk reads cannot stall rendering or CPU threads:** Streaming texture and geometry chunks from storage must happen concurrently in the background (`XAsyncBegin` + `XTaskQueue` worker pool) while strictly locking guest file paths (`T:\`, `D:\`, `/content`) inside an explicit host sandbox directory so no `..` traversal or UNC path can ever escape onto the host filesystem.

### 9.1 Thread-Safe IAT Trampolines, Isolated Per-Thread Static TLS & `.pdata` SEH Registration (`crates/al-runtime`)
To let 4 or more OS threads execute mapped `W^X` PE64 machine code at the exact same moment without data races or aliasing UB:
- **Zero-`&mut` Shared Runtime Environment (`crates/al-runtime/src/binder.rs`):** Each bound IAT trampoline (`IatSlotContext`) now holds an `Arc<RuntimeEnv>` accessed strictly via shared `&RuntimeEnv` inside `al_iat_trampoline`. `RuntimeEnv` coordinates `Arc<Mutex<HleRuntimeContext>>` alongside fine-grained `Arc<VfsRouter>` and `Arc<ThreadingRuntime>` handles. Crucially, `HleDispatchTable::dispatch_shared` clones those inner `Arc`s and **drops** the outer `HleRuntimeContext` mutex *before* performing any blocking wait (`WaitForSingleObject`, `WaitForMultipleObjects`, `AcquireSRWLockExclusive`, `XAsyncWait`) or disk I/O—eliminating cross-thread deadlocks.
- **Per-Thread Static TLS Isolation (`PerThreadStaticTls`):** Each worker thread entering `Pe64Runtime` materializes its own pinned `Box<[u8]>` block initialized with `[template_data | zero_fill]` (`16 B` `"AL_TLS_INIT\0\0\0\0\0"` + `32 B` zero-fill) keyed by OS `ThreadId`. Writing to one thread's static TLS block leaves every sibling thread's block untouched, while `ThreadingRuntime` (`crates/al-hle/src/threading.rs`) isolates dynamic Win32 `TlsAlloc`/`TlsSetValue`/`TlsGetValue` slots per `(ThreadId, slot)`.
- **`.pdata` SEH Unwind Registration (`crates/al-runtime/src/seh.rs`):** `SehUnwindTable::register` converts PE32+ `.pdata` entries into sorted `#[repr(C)]` `RuntimeFunctionEntry` (`begin_address`, `end_address`, `unwind_info_address`) structs. On Windows `x86_64`, it calls `RtlAddFunctionTable` against the mapped image base (`actual_base`) and unregisters via `RtlDeleteFunctionTable` in `Drop` (declared *before* `MappedPe64Image` so `RtlDeleteFunctionTable` always executes before `VirtualFree`). On Linux, the same sorted table backs deterministic cross-platform binary-search lookup (`lookup_function_entry`).

<svg viewBox="0 0 820 250" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="AnotherLayer Multi-Threaded PE64, Per-Thread TLS, SEH and Async VFS Architecture">
  <rect x="0" y="0" width="820" height="250" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="20" y="24" font-family="sans-serif" font-size="13" font-weight="700" fill="#0f172a">Multi-Threaded PE64 Execution, Per-Thread TLS, .pdata SEH &amp; Async VFS Streaming</text>
  <rect x="20" y="44" width="170" height="86" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>
  <text x="105" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#1e3a8a">4 OS Worker Threads</text>
  <text x="105" y="81" text-anchor="middle" font-family="monospace" font-size="10" fill="#1e40af">Barrier-synced Win64 RX</text>
  <text x="105" y="96" text-anchor="middle" font-family="monospace" font-size="10" fill="#1e40af">Isolated Static TLS [48B]</text>
  <text x="105" y="111" text-anchor="middle" font-family="monospace" font-size="10" fill="#1e40af">SRWLOCK + TlsSet/Get</text>
  <line x1="190" y1="87" x2="220" y2="87" stroke="#475569" stroke-width="1.8"/>
  <polygon points="220,83 228,87 220,91" fill="#475569"/>
  <rect x="228" y="44" width="182" height="86" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="319" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#14532d">W^X IAT Trampolines</text>
  <text x="319" y="81" text-anchor="middle" font-family="monospace" font-size="10" fill="#166534">36B Win64 ABI Stubs (RX)</text>
  <text x="319" y="96" text-anchor="middle" font-family="monospace" font-size="10" fill="#166534">Shared &amp;RuntimeEnv (Arc)</text>
  <text x="319" y="111" text-anchor="middle" font-family="monospace" font-size="10" fill="#166534">dispatch_shared (0 races)</text>
  <line x1="410" y1="87" x2="440" y2="87" stroke="#475569" stroke-width="1.8"/>
  <polygon points="440,83 448,87 440,91" fill="#475569"/>
  <rect x="448" y="44" width="172" height="86" rx="6" fill="#fefce8" stroke="#ca8a04" stroke-width="1.5"/>
  <text x="534" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#713f12">SEH .pdata Registry</text>
  <text x="534" y="81" text-anchor="middle" font-family="monospace" font-size="10" fill="#854d0e">RtlAddFunctionTable</text>
  <text x="534" y="96" text-anchor="middle" font-family="monospace" font-size="10" fill="#854d0e">RtlLookupFunctionEntry</text>
  <text x="534" y="111" text-anchor="middle" font-family="monospace" font-size="10" fill="#854d0e">RtlDelete on Drop</text>
  <line x1="620" y1="87" x2="646" y2="87" stroke="#475569" stroke-width="1.8"/>
  <polygon points="646,83 654,87 646,91" fill="#475569"/>
  <rect x="654" y="44" width="146" height="86" rx="6" fill="#faf5ff" stroke="#9333ea" stroke-width="1.5"/>
  <text x="727" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#581c87">FlightRecorder</text>
  <text x="727" y="81" text-anchor="middle" font-family="monospace" font-size="10" fill="#6b21a8">5-Domain Mutex+Seq</text>
  <text x="727" y="96" text-anchor="middle" font-family="monospace" font-size="10" fill="#6b21a8">87 HLE calls handled</text>
  <text x="727" y="111" text-anchor="middle" font-family="monospace" font-size="10" fill="#6b21a8">rows_lost == 0</text>
  <rect x="20" y="150" width="248" height="82" rx="6" fill="#fff7ed" stroke="#ea580c" stroke-width="1.5"/>
  <text x="144" y="170" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#7c2d12">Sandboxed VfsRouter (T:\)</text>
  <text x="144" y="187" text-anchor="middle" font-family="monospace" font-size="10" fill="#9a3412">CreateFileW/A, ReadFile, Seek</text>
  <text x="144" y="202" text-anchor="middle" font-family="monospace" font-size="10" fill="#9a3412">Rejects .. / UNC / unmounted</text>
  <text x="144" y="217" text-anchor="middle" font-family="monospace" font-size="10" fill="#9a3412">4 traversal probes -&gt; Denied</text>
  <line x1="268" y1="191" x2="296" y2="191" stroke="#ea580c" stroke-width="1.8"/>
  <polygon points="296,187 304,191 296,195" fill="#ea580c"/>
  <rect x="304" y="150" width="236" height="82" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
  <text x="422" y="170" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#164e63">AsyncWorkerPool (4 Threads)</text>
  <text x="422" y="187" text-anchor="middle" font-family="monospace" font-size="10" fill="#155e75">XAsyncBegin + XTaskQueue</text>
  <text x="422" y="202" text-anchor="middle" font-family="monospace" font-size="10" fill="#155e75">8 concurrent 16 KiB reads</text>
  <text x="422" y="217" text-anchor="middle" font-family="monospace" font-size="10" fill="#155e75">Non-blocking Pending -&gt; Ready</text>
  <line x1="540" y1="191" x2="568" y2="191" stroke="#0891b2" stroke-width="1.8"/>
  <polygon points="568,187 576,191 568,195" fill="#0891b2"/>
  <rect x="576" y="150" width="224" height="82" rx="6" fill="#f8fafc" stroke="#94a3b8" stroke-width="1"/>
  <text x="688" y="170" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#0f172a">Verified Integrity &amp; Trace</text>
  <text x="688" y="188" text-anchor="middle" font-family="monospace" font-size="10" fill="#059669">8/8 SHA-256 Exact (131,072 B)</text>
  <text x="688" y="203" text-anchor="middle" font-family="monospace" font-size="10" fill="#059669">4/4 Threads + SRWLOCK=4</text>
  <text x="688" y="218" text-anchor="middle" font-family="monospace" font-size="10" fill="#059669">m5-mt-vfs-runtime.json</text>
</svg>

### 9.2 Sandboxed `VfsRouter`, Win64 Sync Shims & Concurrent `XAsync` File Streaming (`crates/al-hle`)
In `crates/al-hle/src/vfs.rs` and `crates/al-hle/src/threading.rs`, we implemented:
- **`VfsRouter` & Win64 File Shims (`CreateFileW`/`A`, `ReadFile`, `GetFileSizeEx`, `SetFilePointerEx`, `CloseHandle`):** Explicit mount mapping (`T:\`, `D:\`, `/content`) to canonicalized host directories, rejecting `..` parent segments, UNC/device prefixes (`\\server\...`), alternate data stream colons, unmounted drives, and symlink escapes before touching `std::fs::File`. Each open handle holds its own `Arc<Mutex<VfsOpenFile>>`, allowing concurrent reads across distinct handles without global lock contention.
- **Win64 Thread & Sync Shims (`CreateThread`, `WaitForSingleObject`, `WaitForMultipleObjects`, `GetCurrentThreadId`, `InitializeSRWLock`, `AcquireSRWLockExclusive`, `ReleaseSRWLockExclusive`, `CreateEventW`, `SetEvent`, `ResetEvent`):** Pure-stdlib `Mutex` + `Condvar` implementations wired into `HleDispatchTable` and `Pe64Runtime` IAT trampolines.
- **Overlapping Disk Reads with GPU Uploads (`AsyncWorkerPool`):** `XAsyncBegin` (`AsyncReadFile`) and `XTaskQueueSubmitCallback` dispatch real background reads onto a 4-thread `AsyncWorkerPool`, immediately returning `XAsyncStatus::Pending` while worker threads read into guest buffers and signal completion via `Condvar`. Because disk reads run off the render/dispatch thread, texture and geometry streaming overlap cleanly with `VulkanStreamingEngine` queue uploads (Entry #4).

### 9.3 Verified End-to-End Results (`live_mt_vfs_exec.rs` & `progress/traces/m5-mt-vfs-runtime.json`)

| Multi-Threaded Runtime & Async VFS Metric | Observed Value |
| :--- | :--- |
| **Concurrent PE64 Execution (`4` OS Worker Threads)** | **`4 / 4` barrier-synced Win64 threads** executing `W^X` `.text` simultaneously (`0` data races) |
| **Dynamic & Static TLS Isolation** | **`5` isolated `[template | zero_fill]` static TLS blocks** + **`4` distinct `TlsSetValue`/`TlsGetValue` readbacks** (`0x1beef`–`0x4beef`) |
| **`.pdata` SEH Registration (`RtlAddFunctionTable`)** | **`1` sorted `RUNTIME_FUNCTION` entry (`0x1000..0x108B`)** verified via live `RtlLookupFunctionEntry` (`os_registered = true`) |
| **Contention & Heap Isolation** | **`SRWLOCK`-protected `.data` counter = `4`** · **`4` unique `XMemAlloc` allocations (`16,384 B`)** |
| **Concurrent Async VFS Streaming (`AsyncWorkerPool`)** | **`8 / 8` concurrent `16 KiB` `XAsync` reads (`131,072 B`)** across `4` worker threads · **`8 / 8` SHA-256 exact** · **`4 / 4` traversal escapes denied** |
| **Lossless Flight Telemetry** | **`50` events** · **`87` handled HLE calls** · **`rows_lost = 0`** (`progress/traces/m5-mt-vfs-runtime.json`) [10] |

---

## Entry #10 — 2026-12-15: RDNA2 Uniform Constant Buffers, Bindless Descriptors, SPIR-V Opcode Audit & Local On-Disk Shader Cache (`M4`/`M5`, Block C)

### Why We Built This
Earlier shaders baked numbers directly into instructions or read every input from general storage buffers. In real 3D workloads, camera matrices, lighting colors, and material settings change every frame—so a shader needs to read uniform constant buffers dynamically without ever being recompiled. At the same time, modern scenes reference hundreds of textures per pass, which requires bindless descriptor arrays instead of rebinding pipelines between draws, and storing compiled SPIR-V binaries locally on disk avoids repeating translation work across launches. Finally, external Linux/AMD (`RX 6600` Mesa RADV) testing by `@arthurvanl` in PR `#8` and PR `#9` proved why every SPIR-V opcode constant must be verified automatically against the Khronos Unified Spec.

### 10.1 SMEM Uniform Buffer Loads (`s_buffer_load_dword` / `s_buffer_load_dwordx4`) & Bindless Descriptor Arrays (`crates/al-shader`)
1. **RDNA2 `SMEM` Constant Buffer Decoding & Encoding (`crates/al-shader/src/rdna2.rs`):**
   - AMD RDNA2 Scalar Memory (`SMEM`, primary encoding `0b111101` / `0x3D`) reads uniform constants once per wave into scalar registers (`SGPR`s) using a 4-`SGPR` buffer descriptor (`SBASE = w0[5:0] * 2`), destination `SDATA = w0[12:6]`, `DLC = w0[14]`, `SOFFSET = w1[31:25]` (`0x7D` = `NULL`), and 21-bit byte `OFFSET = w1[20:0]` [3].
   - `S_BUFFER_LOAD_DWORD` (`OP = 0x08`) loads one 32-bit float/word (`dword_index = offset / 4`) into `s[SDATA]`; `S_BUFFER_LOAD_DWORDX4` (`OP = 0x0A`) loads an aligned 16-byte `vec4` (`vec4_index = offset / 16`) into `s[SDATA..SDATA+3]`.
   - `lift_rdna2_to_ir_with_inputs` lowers these into typed SSA `IrOp::UniformLoadScalar` and `IrOp::UniformLoadVec4` nodes, extracting scalar components into `state.sgpr_val` so downstream vector FMA/ALU instructions (`v_fma_f32`) read dynamic UBO uniforms natively [3].
2. **SPIR-V 1.5 `Uniform` (`Block`) UBOs & `OpTypeArray` Layout (`crates/al-shader/src/spirv.rs`):**
   - `BindingKind::UniformBuffer { vec4_count }` emits a `std140`-compatible `OpTypeArray %v4f32 %const_N` (`ArrayStride = 16`), wrapped in a `Block`-decorated `OpTypeStruct` (`Offset = 0`) in `StorageClass::Uniform` (`2`), bound to `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER` (`6`) [4, 5].
   - Because SPIR-V forbids forward references from `OpTypeArray` to `OpConstant` lengths, `emit_spirv` emits scalar types and integer constants *before* descriptor compound types.
3. **Bindless Descriptor Arrays (`SPV_EXT_descriptor_indexing`):**
   - `BindingKind::SampledImage2dArray` + `IrOp::SampleTexture2dArray` emits `OpExtension "SPV_EXT_descriptor_indexing"` alongside `OpCapability ShaderNonUniform` (`5301`), `OpCapability RuntimeDescriptorArray` (`5302`), and `OpCapability SampledImageArrayNonUniformIndexing` (`5307`) [5].
   - Pre-allocating the `OpAccessChain`, `OpLoad`, and `OpSampledImage` result IDs before Section 7 lets `emit_spirv` decorate all three with `NonUniform` (`5300`) so any wave lane can index dynamically into a runtime-sized `OpTypeRuntimeArray` of 2D textures without pipeline rebinding.
4. **Automated Khronos SPIR-V Unified Spec Opcode Audit + Cross-OS Linux/RADV Credit (`@arthurvanl`):**
   - `@arthurvanl` tested `--m4-shader-loops` and `--m4-shader-expanded` on Linux + `AMD Radeon RX 6600` (Mesa RADV `Vulkan 1.4.363`), contributing PR `#8` (making `D3D12` optional off Windows) and PR `#9` (fixing `OpGroupNonUniformQuadBroadcast = 365` and `OpGroupNonUniformQuadSwap = 366`, which had been off by one at `364`/`365` and failed `spirv-val`) [5, 10].
   - To make sure an off-by-one SPIR-V opcode can never slip through again, `audit_all_spirv_opcodes_against_khronos_unified_spec` now verifies every single `OP_*`, `CAP_*`, `SC_*`, `DEC_*`, and `EXEC_MODEL_*` constant in `spirv.rs` against the Khronos SPIR-V Unified Spec numeric IDs and asserts zero duplicate opcodes.

<svg viewBox="0 0 820 245" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="AnotherLayer SMEM Uniform Buffers, Bindless Descriptor Indexing, and Atomic ALSC Shader Cache">
  <rect x="0" y="0" width="820" height="245" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="20" y="24" font-family="sans-serif" font-size="13" font-weight="700" fill="#0f172a">RDNA2 SMEM UBOs, Bindless Descriptor Indexing &amp; Atomic Local SPIR-V Cache (`ALSC`)</text>
  <rect x="20" y="42" width="184" height="84" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>
  <text x="112" y="61" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#1e3a8a">RDNA2 SMEM &amp; MIMG</text>
  <text x="112" y="78" text-anchor="middle" font-family="monospace" font-size="10" fill="#1e40af">s_buffer_load_dword(x4)</text>
  <text x="112" y="93" text-anchor="middle" font-family="monospace" font-size="10" fill="#1e40af">OP 0x08 / 0x0A -&gt; SGPRs</text>
  <text x="112" y="108" text-anchor="middle" font-family="monospace" font-size="10" fill="#1e40af">IMAGE_SAMPLE -&gt; Bindless</text>
  <line x1="204" y1="84" x2="232" y2="84" stroke="#475569" stroke-width="1.8"/>
  <polygon points="232,80 240,84 232,88" fill="#475569"/>
  <rect x="240" y="42" width="188" height="84" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="334" y="61" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#14532d">SHA-256 Cache Key</text>
  <text x="334" y="78" text-anchor="middle" font-family="monospace" font-size="10" fill="#166534">RDNA2 + Stage + Wave32/64</text>
  <text x="334" y="93" text-anchor="middle" font-family="monospace" font-size="10" fill="#166534">Bindings + InputLayout</text>
  <text x="334" y="108" text-anchor="middle" font-family="monospace" font-size="10" fill="#166534">Vendor + Device + Driver</text>
  <line x1="428" y1="84" x2="456" y2="84" stroke="#475569" stroke-width="1.8"/>
  <polygon points="456,80 464,84 456,88" fill="#475569"/>
  <rect x="464" y="42" width="166" height="84" rx="6" fill="#fefce8" stroke="#ca8a04" stroke-width="1.5"/>
  <text x="547" y="61" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#713f12">Atomic .alsc Store</text>
  <text x="547" y="78" text-anchor="middle" font-family="monospace" font-size="10" fill="#854d0e">Temp Write -&gt; Rename</text>
  <text x="547" y="93" text-anchor="middle" font-family="monospace" font-size="10" fill="#854d0e">Trailing SHA-256 Check</text>
  <text x="547" y="108" text-anchor="middle" font-family="monospace" font-size="10" fill="#854d0e">Corrupt -&gt; Evict+Heal</text>
  <line x1="630" y1="84" x2="658" y2="84" stroke="#475569" stroke-width="1.8"/>
  <polygon points="658,80 666,84 658,88" fill="#475569"/>
  <rect x="666" y="42" width="134" height="84" rx="6" fill="#faf5ff" stroke="#9333ea" stroke-width="1.5"/>
  <text x="733" y="61" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#581c87">SPIR-V 1.5 Audit</text>
  <text x="733" y="78" text-anchor="middle" font-family="monospace" font-size="10" fill="#6b21a8">OpTypeArray (28)</text>
  <text x="733" y="93" text-anchor="middle" font-family="monospace" font-size="10" fill="#6b21a8">Quad Ops (365/366)</text>
  <text x="733" y="108" text-anchor="middle" font-family="monospace" font-size="10" fill="#6b21a8">Bindless (5300..07)</text>
  <rect x="20" y="144" width="248" height="82" rx="6" fill="#fff7ed" stroke="#ea580c" stroke-width="1.5"/>
  <text x="144" y="164" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#7c2d12">Live Vulkan UBO Pipeline</text>
  <text x="144" y="181" text-anchor="middle" font-family="monospace" font-size="10" fill="#9a3412">VK_DESCRIPTOR_TYPE_UNIFORM</text>
  <text x="144" y="196" text-anchor="middle" font-family="monospace" font-size="10" fill="#9a3412">1 Pipeline -&gt; 2 UBO Sets</text>
  <text x="144" y="211" text-anchor="middle" font-family="monospace" font-size="10" fill="#9a3412">Zero Shader Recompile</text>
  <line x1="268" y1="185" x2="296" y2="185" stroke="#ea580c" stroke-width="1.8"/>
  <polygon points="296,181 304,185 296,189" fill="#ea580c"/>
  <rect x="304" y="144" width="236" height="82" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
  <text x="422" y="164" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#164e63">RTX 4060 Ti Parity</text>
  <text x="422" y="181" text-anchor="middle" font-family="monospace" font-size="10" fill="#155e75">Pass 0 &amp; Pass 1: 0 diff</text>
  <text x="422" y="196" text-anchor="middle" font-family="monospace" font-size="10" fill="#155e75">bit_exact=true SHA-256</text>
  <text x="422" y="211" text-anchor="middle" font-family="monospace" font-size="10" fill="#155e75">Expanded PR #9: SSIM 1.0</text>
  <line x1="540" y1="185" x2="568" y2="185" stroke="#0891b2" stroke-width="1.8"/>
  <polygon points="568,181 576,185 568,189" fill="#0891b2"/>
  <rect x="576" y="144" width="224" height="82" rx="6" fill="#f8fafc" stroke="#94a3b8" stroke-width="1"/>
  <text x="688" y="164" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#0f172a">Telemetry &amp; Trace</text>
  <text x="688" y="181" text-anchor="middle" font-family="monospace" font-size="10" fill="#059669">cold=137 us | warm=65 us</text>
  <text x="688" y="196" text-anchor="middle" font-family="monospace" font-size="10" fill="#059669">2.11x | 1 Corrupt Evicted</text>
  <text x="688" y="211" text-anchor="middle" font-family="monospace" font-size="10" fill="#059669">m4-shader-cache-ubo-hw</text>
</svg>

### 10.2 Machine-Local Atomic On-Disk SPIR-V Shader Cache (`crates/al-shader/src/cache.rs`)
- **Strict Local-Only Design:** `LocalShaderCache` reads and writes strictly on the user's own local filesystem—zero network fetches or shared shader downloads.
- **Deterministic SHA-256 Key (`al_core::sha256`):** Hashes `(rdna2_words, stage, wave_target, workgroup_size, bindings, stage_inputs, compiler_version, device_vendor_id, device_id, driver_version)` so any driver update, GPU swap, wave-width switch, or binding layout change produces a distinct `<key_sha256>.alsc` file.
- **Binary Format (`ALSC` v1) & Atomic Write-Rename:** Each `.alsc` file stores `[magic="ALSC" (4 B) | version=1 (4 B) | key_sha256 (32 B) | rdna2_insn_count (4 B) | compile_us (8 B) | spirv_word_count (4 B) | spirv_words | trailing_sha256 (32 B)]`. New entries write to `<key>.alsc.tmp.<pid>.<seq>`, flush, and atomically `rename` into place so concurrent threads never observe a half-written cache file.
- **Self-Healing Corruption Guard:** On cache lookup, any truncated payload, magic/version/key mismatch, SHA-256 digest failure, or `validate_spirv` rejection removes the damaged file, increments `corrupt_evictions`, emits `shader.cache_corrupt_eviction` to `FlightRecorder`, and cleanly recompiles from RDNA2.

### 10.3 Live RTX 4060 Ti Verification (`--m4-shader-cache-ubo` & `--m4-shader-expanded`)

| Shader Cache, UBO & PR #9 Verification Metric | Observed Value (`NVIDIA GeForce RTX 4060 Ti`, Vulkan `1.4.357`) |
| :--- | :--- |
| **RDNA2 UBO Shader (`s_buffer_load_dwordx4` + `dword`)** | **`7` RDNA2 insns → `317` SPIR-V 1.5 words** (`uses_uniform_buffers = true`, SHA-256 `6eba504a...0209f0ed`) |
| **Cold Compile vs. Steady Warm Disk Reload** | **Cold compile: `137 µs`** · **Steady warm disk reload + SHA-256 verify: `65 µs` (`2.11x` faster)** *(first post-rename read on Windows hits `3,147 µs` Defender AV scan before dropping to `65 µs`)* |
| **Corrupt Entry Recovery & Cache Counters** | **`3` hits** · **`2` misses** · **`1` corrupt eviction** (flipped byte auto-detected by SHA-256, evicted, and healed cleanly) |
| **Dynamic UBO Parameter Set #0 (No Recompile)** | **`64` `f32`s** · **`diff_elements = 0`** · **`bit_exact = true`** · **`sha256_match = true`** (`4e14528b...41d2d93`, `1,358 µs`) |
| **Dynamic UBO Parameter Set #1 (Same `VkPipeline`)** | **`64` `f32`s** · **`diff_elements = 0`** · **`bit_exact = true`** · **`sha256_match = true`** (`cf1c3663...6826a01`, `87 µs`) |
| **PR #9 `--m4-shader-expanded` RTX Cross-Check** | **`52` RDNA2 insns → `616` SPIR-V words** · **`SSIM = 1.000000`** · **`diff_px = 0 / 4,096`** · `fnv1a = 0x6636909315dd4ab5` |
| **Lossless Flight Telemetry** | **`16` events** · **`rows_lost = 0`** (`progress/traces/m4-shader-cache-ubo-hardware.json`) [10] |

---

## Entry #11 — 2026-12-15: Full All-Crates End-to-End Integration Slice (PE64 `W^X` Guest → Async VFS → Cached RDNA2 Shaders → Live Multi-Frame 3D Render on RTX 4060 Ti) (`M5`, Block D)

### Why We Built This
Up through Entry #10, each piece of the workspace had been proven individually on real hardware—our PE64 `W^X` loader and multi-threaded HLE shims (`al-loader`, `al-runtime`, `al-hle`), our RDNA2-to-SPIR-V compiler and `ALSC` on-disk cache (`al-shader`), our Vulkan 1.4 3D renderer and adaptive VRAM watchdog (`al-rhi`), our benchmark reporter (`al-bench`), our lossless flight recorder (`al-core`), and our repository validator (`xtask`). Before moving toward our `AnotherLayer Build 1` beta cutover, we needed proof that **all 8 crates work together seamlessly as one continuous multi-frame pipeline**—starting from raw PE64 machine code on CPU worker threads, streaming assets asynchronously off a sandboxed disk mount, compiling and caching shaders locally, and rendering 3 distinct `1280x720` depth-tested 3D frames on the RTX 4060 Ti with zero lost telemetry rows (`rows_lost == 0`).

### 11.1 Four-Stage All-Crates Pipeline (`crates/al-runtime/src/bin/al-e2e.rs`)
To avoid any merge conflicts with open community PRs (`#1`–`#7`), the integration logic lives cleanly in [`crates/al-runtime/src/e2e_pipeline.rs`](../crates/al-runtime/src/e2e_pipeline.rs) (plus its binary [`al-e2e.rs`](../crates/al-runtime/src/bin/al-e2e.rs)) and executes four real stages back-to-back:

1. **Stage 1 — 5-Section PE64 Load, `W^X` Bind, SEH & Multi-Threaded Guest Execution (`al-loader` + `al-runtime`):**
   - Synthesizes a valid 5-section PE64 image (`.text`, `.rdata`, `.pdata`, `.reloc`, `.data`) containing a `.reloc` `DIR64` pointer fixup, an `IMAGE_TLS_DIRECTORY64` block (`16 B` template + `32 B` zero-fill + `2` callbacks), an AMD-only `CLZERO` (`0F 01 FC`) instruction inside `.pdata`, and `12` Win64 IAT imports across `KERNEL32.dll` and `xgameruntime.dll` (`XSystemGetDeviceType`, `XMemAlloc`, `TlsAlloc`/`TlsSetValue`/`TlsGetValue`, `AcquireSRWLockExclusive`/`ReleaseSRWLockExclusive`, `GetCurrentThreadId`, `CreateFileA`/`ReadFile`/`CloseHandle`, `XAsyncBegin`) [1, 2].
   - Maps sections into OS virtual memory, rewrites `CLZERO` via a short-jump relay trampoline before locking strict `W^X` (`PAGE_EXECUTE_READ` / `PAGE_READONLY` / `PAGE_READWRITE`), registers `.pdata` SEH unwind (`RtlAddFunctionTable` on Windows / `SehUnwindTable` cross-platform), and executes `4` barrier-synced worker threads with isolated `PerThreadStaticTls` blocks.
2. **Stage 2 — Sandboxed Async VFS Asset Streaming (`al-hle`):**
   - Mounts a temporary sandbox directory at `T:\` on `VfsRouter`, confirms path-traversal escapes (`..`, UNC `\\server\...`) are rejected, packs `5` synthetic 3D assets (`32x32` RGBA8 checkerboard texture, `15`-vertex `Vertex3d` buffer, `21`-index `u16` buffer, and RDNA2 Vertex + Fragment binary blobs = `4,802 B`), and streams all `5` concurrently via `XTaskQueueCreate` + `CreateFileA` + `XAsyncBegin` (`4`-thread `AsyncWorkerPool`) with `5/5` SHA-256 verification.
3. **Stage 3 — RDNA2 Shader Compilation & Local `ALSC` Disk Cache (`al-shader`):**
   - Feeds the streamed RDNA2 Vertex (`4` insns → `268` SPIR-V 1.5 words) and Fragment (`7` insns → `295` SPIR-V 1.5 words) programs through `LocalShaderCache` across `3` frames: Frame 0 records `2` cold compile misses + atomic `.alsc` writes, and Frames 1–2 reload verified SPIR-V straight from disk (`4` warm cache hits, `0` corrupt evictions) [3, 5].
4. **Stage 4 — Live Multi-Frame Vulkan 3D Rendering & Watchdog (`al-rhi` + `al-bench` + `al-core` + `xtask`):**
   - Boots live Vulkan (`1.4.357`, plus optional Windows D3D12 `SM 6.7` / `DXR Tier 3`), uploads the streamed `32x32` texture into the `4 KiB` small-texture pool (`61,440 B` saved per frame), queries `VK_EXT_memory_budget` + `AdaptiveVramController` + `MemoryGrowthWatchdog` on every frame, and renders `3` distinct `1280x720` `VK_FORMAT_D32_SFLOAT` frames (shifting the foreground emerald diamond and lighting smoothly per frame) with bounded `<= 4 MiB` `HOST_CACHED` chunked readback and `SwapchainBridge` `HDR10` + `ImmediateAllowTearing` VRR pacing [4, 6].
   - Summarizes frame durations via `al_bench::BenchmarkReport` + `OrviaKnowledge` export (`2,301 B`), exports `progress/traces/m5-e2e-vertical-slice-hardware.json` (`rows_lost == 0`), and validates schema + policy via `xtask`.

<svg viewBox="0 0 820 198" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="All 8 crates united in the al-e2e multi-frame hardware pipeline">
  <rect x="0" y="0" width="820" height="198" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">All-Crates End-to-End Dataflow (al-e2e on NVIDIA GeForce RTX 4060 Ti)</text>
  <rect x="18" y="36" width="182" height="70" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="109" y="53" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">1. Loader &amp; W^X Guest</text>
  <text x="109" y="69" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">al-loader + al-runtime</text>
  <text x="109" y="83" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">5 sec | SEH | CLZERO=1</text>
  <text x="109" y="97" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">4 threads | 12 IAT | W^X</text>
  <line x1="200" y1="71" x2="220" y2="71" stroke="#475569" stroke-width="1.5"/>
  <polygon points="220,67 227,71 220,75" fill="#475569"/>
  <rect x="227" y="36" width="182" height="70" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="318" y="53" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">2. Sandboxed Async VFS</text>
  <text x="318" y="69" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">al-hle (VfsRouter)</text>
  <text x="318" y="83" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">5/5 assets (4,802 B)</text>
  <text x="318" y="97" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">SHA-256 | 2 denied</text>
  <line x1="409" y1="71" x2="429" y2="71" stroke="#475569" stroke-width="1.5"/>
  <polygon points="429,67 436,71 429,75" fill="#475569"/>
  <rect x="436" y="36" width="182" height="70" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="527" y="53" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">3. Shader Cache (ALSC)</text>
  <text x="527" y="69" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#166534">al-shader</text>
  <text x="527" y="83" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#166534">VS 268w | FS 295w</text>
  <text x="527" y="97" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#166534">2 misses -&gt; 4 warm hits</text>
  <line x1="618" y1="71" x2="638" y2="71" stroke="#475569" stroke-width="1.5"/>
  <polygon points="638,67 645,71 638,75" fill="#475569"/>
  <rect x="645" y="36" width="157" height="70" rx="5" fill="#ecfeff" stroke="#0891b2" stroke-width="1.3"/>
  <text x="723" y="53" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#164e63">4. Vulkan 3D (3 Frames)</text>
  <text x="723" y="69" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">al-rhi (1280x720)</text>
  <text x="723" y="83" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">D32_SFLOAT | 4 KiB tex</text>
  <text x="723" y="97" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">SSIM &gt;= 0.999908</text>
  <rect x="18" y="120" width="784" height="62" rx="5" fill="#faf5ff" stroke="#9333ea" stroke-width="1.2"/>
  <text x="410" y="139" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#581c87">Telemetry, Watchdog, Benchmark &amp; Policy Verification (al-core + al-bench + xtask)</text>
  <text x="410" y="156" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#6b21a8">FlightRecorder: 64 events, 67 HLE calls, rows_lost=0 | Watchdog: Healthy (+0.0000 MiB/min) | 45.99 / 7,181 MiB VRAM</text>
  <text x="410" y="171" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#6b21a8">3 distinct SHA-256 frames (228/200/198 us GPU) | 0 depth inversions | 0 readback cap hits | xtask policy &amp; devlog PASS</text>
</svg>

### 11.2 Live 3-Frame RTX 4060 Ti Results (`progress/traces/m5-e2e-vertical-slice-hardware.json`)

| End-to-End Stage / Frame | Observed Live Hardware Result (`RTX 4060 Ti`, Vulkan `1.4.357`) |
| :--- | :--- |
| **Stage 1: PE64 `W^X` + SEH + `CLZERO` + 4 Threads** | **`5` sections** · **`12` IAT slots** · **`1` `DIR64` reloc** · **`1` `CLZERO` rewritten & verified zeroed** · **`1` OS-registered `.pdata` SEH entry** · **`4` threads / `5` TLS slots / `16,384 B` `XMemAlloc`** |
| **Stage 2: Sandboxed `XAsync` VFS Streaming** | **`5 / 5` scene assets (`4,802 B`)** across **`4` async worker threads** · **`5 / 5` SHA-256 exact** · **`2` traversal probes denied** |
| **Stage 3: `LocalShaderCache` (`ALSC` v1)** | **`2` cold misses** (Frame 0: VS `268` words, FS `295` words) → **`4` warm disk hits** (Frames 1 & 2) · **`0` corrupt evictions** |
| **Stage 4 — Frame 0 (`Cold Compile`)** | **`1280x720` `D32_SFLOAT`**: **`SSIM = 0.999908`** · `0` inversions · **`228 µs` GPU** · SHA-256 `3a608f6a...1c89` |
| **Stage 4 — Frame 1 (`Warm Disk Hit`)** | **`1280x720` `D32_SFLOAT`**: **`SSIM = 0.999908`** · `0` inversions · **`200 µs` GPU** · SHA-256 `1f8b8bfc...96163` |
| **Stage 4 — Frame 2 (`Warm Disk Hit` + PNG)** | **`1280x720` `D32_SFLOAT`**: **`SSIM = 0.999910`** · `0` inversions · **`198 µs` GPU** · SHA-256 `d589cfa8...6dd6` |
| **VRAM, Watchdog & Lossless Telemetry** | **`45.99 / 7,181.00 MiB` VRAM** · **`184,320 B` saved by `4 KiB` pool (`3` hits)** · **`0` readback cap hits** · **`Watchdog = Healthy` (`+0.0000 MiB/min`)** · **`64` events, `67` HLE calls, `rows_lost = 0`** [10] |

---

## Entry #12 — 2026-12-15: Stage 5 Input & Audio Mixing + GPU Command-Buffer Translation & Barrier Coalescing on RTX 4060 Ti (`M4`/`M5`, Block E)

### Why We Built This
Two essential pieces bridge the gap between an engine that renders scripted test scenes and a runtime ready for unmodified 64-bit interactive workloads: (1) **real controller input and real-time audio mixing** inside Stage 5 (`M4`), so guest binaries can poll thumbsticks/triggers, drive controller rumble motors, and mix multiple `48 kHz` audio voices cleanly without clipping or ring-buffer corruption; and (2) **a general GPU command-buffer recorder and barrier state tracker** starting Stage 6 (`M5`), so instead of hardcoding Vulkan API calls per scene, the runtime records neutral command packets (`BeginRenderPass`, `BindGraphicsPipeline`, `ResourceBarrier`, `DrawIndexed`, `DispatchCompute`, `EndRenderPass`), validates every state transition and index bound on the CPU, merges redundant barriers, and translates the lowered command list directly into live **Vulkan 1.4** hardware execution [4, 7].

In parallel, contributor **@arthurvanl** verified the Linux Wayland + **AMD Radeon RX 6600** (`Mesa RADV`, Vulkan `1.4.363`) path across PRs `#10–#14`—confirming `4K RT ON` (`SSIM = 1.000000`), the `30`-minute endurance soak (`6/6` recoveries, `+0.0285 MiB/min` Healthy OLS slope), `4096 B` RADV image alignment, `v_lshlrev_b32` / `v_sqrt_f32` / `v_rsq_f32` / `min`/`max` RDNA2 fixes, `WSI` rapid-resize smoke testing, optional non-Windows D3D12 handling in `--m4-3d-graphics`, and `BC5`/`BC7` + `3D` mip tests [3, 4, 10].

### 12.1 Controller Input (`crates/al-hle/src/input.rs`) & `48 kHz` Stereo Audio Mixer (`crates/al-hle/src/audio_apu.rs`)
1. **Thread-Safe 4-Slot Controller Runtime (`InputRuntime`):**
   - Implements `XInputGetState`, `XInputSetState`, `XInputGetCapabilities`, and `GameInputGetCurrentReading` across `4` virtual slots (`0..4`), wired directly into `classify_import` (`ImportResolution::HleImplemented` for `xinput1_3.dll` / `xinput1_4.dll` / `xinput9_1_0.dll` / `gameinput.dll`), `HleDispatchTable::dispatch`, and lock-split `HleDispatchTable::dispatch_shared` [7].
   - **Circular Thumbstick Deadzone & Trigger Scaling:** Applies radial Euclidean deadzones (`7849` left, `8689` right) in `f64` (`hypot`) so small stick drift inside the dead circle zeroes cleanly to `(0.0, 0.0, 0.0)` while deflections outside scale smoothly across `[0.0, 1.0]` without directional snapping, and scales `0..=255` analog triggers past threshold `30` into `[0.0, 1.0]`.
   - **Safety & Concurrency:** Clamps `XInputSetState` rumble motors (`0..=65535`, mapping `NaN`/`Inf` floats to `0`), returns `ERROR_DEVICE_NOT_CONNECTED = 1167` for disconnected or out-of-range (`>= 4`) slots, stamps strictly monotonic microsecond readings, and emits lossless `FlightRecorder` telemetry (`rows_lost == 0`) across concurrent writer/reader threads.
2. **Lock-Free `48 kHz` Stereo Float32 PCM Mixer (`AudioMixerEngine`):**
   - Upgrades `audio_apu.rs` alongside `AcpHal`/`xapu`/`chad` with a bounded lock-free SPSC ring buffer (`StereoPcmRingBuffer`) backed by atomic `u32` bit-packed `f32` slots (`Acquire`/`Release` frame cursors, zero `unsafe` blocks).
   - Mixes multiple mono or stereo voices additively with per-voice `gain` and stereo `pan` (`[-1.0, 1.0]`), sanitizes any non-finite inputs, and passes every sample through a `C1`-continuous **soft-clipping knee limiter**: bit-exact identity within `[-0.85, 0.85]` and smooth `tanh` compression into `[-1.0, 1.0]` above `0.85`.
   - Tracks `underrun_count` (zero-filling any short reads) and `overrun_count` (dropping excess frames safely without corrupting buffered audio), verified via deterministic `500 Hz + 1000 Hz` orthogonal sine RMS tests, hard-pan bit-exact impulse tests, and saturation/overflow tests (`0` `NaN`/`Inf`, `rows_lost == 0`).

### 12.2 Guest GPU Command List Validator, Barrier Coalescer & Vulkan 1.4 Translator (`crates/al-rhi/src/cmd_translate.rs`)
Raw console GPU command streams issue explicit transitions, render passes, pipeline binds, and draws. Sending unvalidated state straight to Vulkan risks silent data hazards or driver faults, while emitting every redundant guest barrier wastes GPU synchronization cycles. Our translator in [`crates/al-rhi/src/cmd_translate.rs`](../crates/al-rhi/src/cmd_translate.rs) splits execution into two clean stages:

<svg viewBox="0 0 820 198" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="GuestCommandList validation, barrier state tracking, coalescing, and Vulkan 1.4 execution">
  <rect x="0" y="0" width="820" height="198" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">Guest GPU Command-Buffer Validation, Barrier Coalescing &amp; Vulkan 1.4 Translation</text>
  <rect x="18" y="38" width="184" height="74" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="110" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">1. GuestCommandList</text>
  <text x="110" y="71" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">ResourceBarrier (10 raw)</text>
  <text x="110" y="85" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">DispatchCompute (64 f32)</text>
  <text x="110" y="99" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">BeginPass / 3x DrawIndexed</text>
  <line x1="202" y1="75" x2="222" y2="75" stroke="#475569" stroke-width="1.5"/>
  <polygon points="222,71 229,75 222,79" fill="#475569"/>
  <rect x="229" y="38" width="212" height="74" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="335" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">2. State Tracker &amp; Validator</text>
  <text x="335" y="71" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">Checks ImageLayout/Access</text>
  <text x="335" y="85" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">Rejects OOB &amp; unclosed pass</text>
  <text x="335" y="99" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">0 barrier validation errors</text>
  <line x1="441" y1="75" x2="461" y2="75" stroke="#475569" stroke-width="1.5"/>
  <polygon points="461,71 468,75 461,79" fill="#475569"/>
  <rect x="468" y="38" width="168" height="74" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="552" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">3. Barrier Coalescer</text>
  <text x="552" y="71" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#166534">Folds A-&gt;B-&gt;C into A-&gt;C</text>
  <text x="552" y="85" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#166534">Drops A-&gt;A read no-ops</text>
  <text x="552" y="99" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#166534">10 -&gt; 8 barriers (2 batches)</text>
  <line x1="636" y1="75" x2="656" y2="75" stroke="#475569" stroke-width="1.5"/>
  <polygon points="656,71 663,75 656,79" fill="#475569"/>
  <rect x="663" y="38" width="139" height="74" rx="5" fill="#ecfeff" stroke="#0891b2" stroke-width="1.3"/>
  <text x="732" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#164e63">4. Vulkan 1.4 Exec</text>
  <text x="732" y="71" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">RTX 4060 Ti (1280x720)</text>
  <text x="732" y="85" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">SSIM = 0.999908 (280 us)</text>
  <text x="732" y="99" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">0 inversions | cmp 0/64</text>
  <rect x="18" y="126" width="784" height="56" rx="5" fill="#faf5ff" stroke="#9333ea" stroke-width="1.2"/>
  <text x="410" y="145" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#581c87">Live Hardware Verification (al-e2e --cmd-translate -&gt; progress/traces/m5-cmd-translate-hardware.json)</text>
  <text x="410" y="164" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#6b21a8">RDNA2 VS (268w) + FS (295w) + UBO Compute (317w) | 4 KiB pool saved 61,440 B | SHA-256 3a608f6a...1c89 | rows_lost = 0</text>
</svg>

- **Pre-GPU Validation (`validate_and_lower_command_list`):** Tracks exact `GuestResourceState` for every registered buffer and image (`Undefined`, `CopySrc`, `CopyDst`, `VertexBuffer`, `IndexBuffer`, `UniformBuffer`, `ShaderRead`, `StorageReadWrite`, `ColorAttachment`, `DepthAttachment`) and rejects missing barriers, mismatched `before` states, barriers inside active render passes, unclosed render passes, zero-sized dispatches, and out-of-bounds `DrawIndexed` index/vertex ranges with `AlError` before touching Vulkan.
- **Redundant Barrier Coalescing:** Merges back-to-back `ResourceBarrier` packets into a single `vkCmdPipelineBarrier`, folds chained transitions (`A -> B` then `B -> C`) on the same resource into `A -> C`, and drops same-state read no-ops (`A -> A`), reducing `10` raw guest barriers to `8` emitted barriers across `2` pipeline-barrier batches.

### 12.3 Live RTX 4060 Ti Results (`al-e2e --cmd-translate`)

| Check / Subsystem | Observed Live Hardware Result (`RTX 4060 Ti`, Vulkan `1.4.357`) |
| :--- | :--- |
| **Input Subsystem (`input.rs`)** | `4` virtual slots · circular deadzone + trigger scaling · `u16::MAX` rumble clamp · `ERROR_DEVICE_NOT_CONNECTED (1167)` · concurrent multi-thread reads (`rows_lost = 0`) |
| **Audio Mixer DSP (`audio_apu.rs`)** | `48 kHz` stereo lock-free ring · `500/1000 Hz` orthogonal sine RMS-exact & impulse bit-exact · `0.85` C1 soft-clipping limiter (`[-1.0, 1.0]`) · underrun/overrun tracking (`rows_lost = 0`) |
| **Compute Pass (`DispatchCompute`)** | RDNA2 UBO compute (`317` SPIR-V words): **`64 / 64` `f32` bit-exact (`0` diffs)** |
| **Multi-Draw 3D Render (`3x DrawIndexed`)** | **`1280x720` `D32_SFLOAT`**: **`SSIM = 0.999908`** · `0` depth inversions · `61,440 B` saved by `4 KiB` pool · **`280 µs` GPU** · SHA-256 `3a608f6a...1c89` |
| **Barrier Validation & Coalescing** | **`10` raw → `8` emitted (`2` coalesced, `2` batches)** · **`0` barrier validation errors** · `0` readback cap hits · **`rows_lost = 0`** [10] |

---

## Entry #13 — 2026-12-15: Stage 6 Multi-Pass Render Graph, 2-Pass Shadow Mapping & GPU Indirect Draws (`M5`, Block F)

### Why We Built This
Real 3D scenes do not render in a single isolated pass. Lighting a scene with cast shadows requires the GPU to run **multiple connected passes in strict dependency order**: first generating draw commands in a compute pass, then rendering the scene from the light's viewpoint into a depth-only **shadow map**, and finally rendering the main camera view while sampling that shadow map and reading the GPU-generated indirect draw arguments. If even one pipeline barrier or image layout transition is missing or misordered, the main pass reads stale or uninitialized memory—producing corrupted geometry or missing shadows.

In plain terms, our new **Render Graph** (`crates/al-rhi/src/render_graph.rs`) acts like an automatic air-traffic controller for GPU passes: each pass declares which buffers or textures it reads and writes, the graph automatically sorts passes into a safe execution order (rejecting circular loops), merges redundant transitions, and emits exact **Vulkan 1.4 Synchronization2** barriers (`VkDependencyInfo`, `VkBufferMemoryBarrier2`, `VkImageMemoryBarrier2`) before every pass [4]. Meanwhile, **@arthurvanl** also landed Wave64 subgroup size range reporting (`PR #16`) and `--m4-valu-parity` (`rsq`/`sqrt`/`min`/`max`/`fma`, `PR #17`) on Linux AMD RX 6600 (`Mesa RADV`, Vulkan `1.4.363`) [3, 10].

### 13.1 Declarative Render Graph & `DrawIndexedIndirect` Command Translation
1. **Typed Transient Resources & Topological Planner (`crates/al-rhi/src/render_graph.rs`):**
   - Models typed transient GPU resources (`Buffer`, `DepthImage`, `ColorImage`) with fine-grained `GraphAccessState` states (`Undefined`, `ComputeWrite`, `IndirectRead`, `DepthAttachmentWrite`, `FragmentShaderRead`, `ColorAttachmentWrite`, `TransferSrc`).
   - Infers Read-After-Write (`RAW`), Write-After-Write (`WAW`), and Write-After-Read (`WAR`) hazards plus explicit pass dependencies, sorts passes deterministically via Kahn's topological sort (even when passes are registered out of order), rejects dependency cycles and incompatible resource/access pairings, and coalesces duplicate or redundant read-only transitions before emitting exact `VkDependencyInfo` Synchronization2 barriers (`ComputeWrite → IndirectRead`, `DepthAttachmentWrite → FragmentShaderRead`, `ColorAttachmentWrite → TransferSrc`).
2. **Command-Buffer Indirect Draw Support (`crates/al-rhi/src/cmd_translate.rs`):**
   - Extended `GuestCommandList` and `LoweredCommand` with `GuestBufferRole::IndirectArgs`, `GuestResourceState::IndirectBuffer` (`VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT` / `VK_ACCESS_INDIRECT_COMMAND_READ_BIT`), and `GuestCommand::DrawIndexedIndirect` (`vkCmdDrawIndexedIndirect`), enforcing active render-pass state, indirect barrier checks, 4-byte alignment, and buffer-size bounds before Vulkan emission.

<svg viewBox="0 0 820 220" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="M5 3-pass RenderGraph: Compute indirect args, Shadow-map depth pass, and Lit 3D indirect pass">
  <rect x="0" y="0" width="820" height="220" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">M5 Multi-Pass RenderGraph: Compute Indirect-Args -&gt; 512x512 Shadow Map -&gt; 1280x720 Lit 3D Indirect Pass</text>
  <rect x="18" y="38" width="176" height="82" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="106" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">Pass 0: Compute Indirect</text>
  <text x="106" y="71" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">RDNA2 v_add_nc_u32 (217w)</text>
  <text x="106" y="85" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">Writes 2x IndirectArgs</text>
  <text x="106" y="99" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">idx=216 &amp; idx=24 (40 B)</text>
  <text x="106" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#2563eb">State: ComputeWrite</text>
  <line x1="194" y1="79" x2="215" y2="79" stroke="#475569" stroke-width="1.5"/>
  <polygon points="215,75 222,79 215,83" fill="#475569"/>
  <rect x="222" y="38" width="176" height="82" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="310" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">Pass 1: Shadow Depth</text>
  <text x="310" y="71" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">512x512 D32_SFLOAT</text>
  <text x="310" y="85" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">RDNA2 VS (164w), 0 color</text>
  <text x="310" y="99" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">Light Ortho Occluder</text>
  <text x="310" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#c2410c">DepthAttachmentWrite</text>
  <line x1="398" y1="79" x2="419" y2="79" stroke="#475569" stroke-width="1.5"/>
  <polygon points="419,75 426,79 419,83" fill="#475569"/>
  <rect x="426" y="38" width="186" height="82" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="519" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">Sync2 Barriers (8-&gt;7)</text>
  <text x="519" y="71" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">ComputeWrite -&gt; IndirectRead</text>
  <text x="519" y="85" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">DepthWrite -&gt; FragShaderRead</text>
  <text x="519" y="99" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">1 duplicate read coalesced</text>
  <text x="519" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#15803d">vkCmdPipelineBarrier2</text>
  <line x1="612" y1="79" x2="633" y2="79" stroke="#475569" stroke-width="1.5"/>
  <polygon points="633,75 640,79 633,83" fill="#475569"/>
  <rect x="640" y="38" width="162" height="82" rx="5" fill="#ecfeff" stroke="#0891b2" stroke-width="1.3"/>
  <text x="721" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#164e63">Pass 2: Main Lit 3D</text>
  <text x="721" y="71" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">1280x720 RGBA8 + D32</text>
  <text x="721" y="85" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">2x CmdDrawIndexedIndirect</text>
  <text x="721" y="99" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">FS Samples Shadow (309w)</text>
  <text x="721" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#0e7490">ColorWrite -&gt; TransferSrc</text>
  <rect x="18" y="134" width="784" height="70" rx="5" fill="#faf5ff" stroke="#9333ea" stroke-width="1.2"/>
  <text x="410" y="153" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#581c87">Live RTX 4060 Ti Verification (al-gpu-probe --m5-render-graph -&gt; progress/traces/m5-render-graph-hardware.json)</text>
  <text x="410" y="171" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#6b21a8">SSIM = 0.999971 | max_ch = 1 | 0 depth inversions | 9,173 shadow px (46.2 luma) vs 257,132 lit px (210.8 luma) = 4.56x contrast</text>
  <text x="410" y="189" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#6b21a8">2x 1.76 MiB HOST_CACHED readbacks (0 cap hits) | 408 us GPU | GPU FNV-1a 0x4f07fad8420bb64b | rows_lost = 0</text>
</svg>

### 13.2 Live 3-Pass RTX 4060 Ti Results (`al-gpu-probe --m5-render-graph`)

| Pass / Verification Metric | Observed Live Hardware Result (`RTX 4060 Ti`, Vulkan `1.4.357`) |
| :--- | :--- |
| **RenderGraph Planner & Sync2 Barriers** | **`3` passes** topologically scheduled · **`8` raw → `7` emitted (`1` coalesced)** via `vkCmdPipelineBarrier2` (`VkDependencyInfo`) |
| **Pass 0: Compute Indirect-Args (`RDNA2`)** | `m5_rdna2_indirect_gen_compute` (`4` insns → `217` SPIR-V 1.5 words): computed `[216, 1, 0, 0, 0]` &amp; `[24, 1, 216, 0, 0]` in GPU SSBO (`ComputeWrite → IndirectRead`) |
| **Pass 1: Shadow-Map Depth Pass** | **`512×512` `VK_FORMAT_D32_SFLOAT`** (`m5_rdna2_shadow_depth_vertex`, `164` SPIR-V words, `0` color attachments) → `DepthAttachmentWrite → FragmentShaderRead` |
| **Pass 2: Main Lit 3D Indirect Pass** | **`1280×720` `RGBA8` + `D32_SFLOAT`** via **`2× vkCmdDrawIndexedIndirect`** (`m4_rdna2_3d_vertex` `268w` + `m5_rdna2_shadow_lit_fragment` `309w`) |
| **Visual Parity & Shadow Contrast Proof** | **`SSIM = 0.999971`** · `max_channel_diff = 1` · **`0` depth inversions** · **`9,173` shadowed pixels (`46.2` luma) vs `257,132` lit ground pixels (`210.8` luma) = `4.56×` contrast** |
| **Readback & Lossless Telemetry** | `2 × 1,843,200 B` `HOST_CACHED` chunks (`0` cap hits) · **`408 µs` GPU** · `rows_lost = 0` (`progress/traces/m5-render-graph-hardware.json`) [10] |

---

## Entry #14 — 2026-12-15: Stage 5/6 Dynamic PSO Cache, Descriptor Pool Ring, 120-Frame Blend/Depth Matrix, `GameInput#1` / Window Shims & Parallel Test Race Fix (`M4`/`M5`, Block G)

### Why We Built This
Rebuilding a Vulkan graphics pipeline (`VkPipeline`) from scratch on every draw call stalls the CPU and causes severe frame-time hitches, while allocating fresh descriptor sets every frame without resetting pools eventually exhausts driver memory. At the same time, real 3D scenes mix **solid opaque geometry**, **see-through translucent surfaces** (like tinted glass that must test against the depth buffer without overwriting it), and **additive glowing lights**—each requiring its own pipeline blend and depth state.

In plain terms, **Block G** builds the runtime's automatic pipeline wardrobe and frame-recycling belt:
1. **Dynamic PSO Cache (`PsoCache`):** Compiles each unique combination of shaders, face culling, depth testing/writing, blend mode, and attachment formats **once**, then hands back the warm GPU pipeline handle in nanoseconds on every subsequent frame (`3` cold compiles on Frame 0 → **`357` warm cache hits** across Frames 1–119, a **`99.17%` hit rate**), with deterministic LRU eviction and full `vkDestroyPipeline` teardown.
2. **Rotating Descriptor Pool Ring (`DescriptorPoolRing`):** Cycles across `3` multi-frame-in-flight descriptor pools and automatically resets each slot (`vkResetDescriptorPool`) on wraparound so 120+ continuous frames allocate `360` descriptor sets with **`0` leaks and `0` pool exhaustion**.
3. **Stage 5 Boot-Critical HLE Wiring (`GameInput.dll#1` & Win32 Window Lifecycle):** Resolves `GameInput.dll` ordinal `#1` directly to `GameInputCreate` inside `InputRuntime`, and adds stateful `CreateWindowExA` / `CreateWindowExW` / `ShowWindow` / `DestroyWindow` / `PeekMessageA` window handles and message queues wired to `SwapchainBridge` resize and `0×0` minimize events.
4. **Parallel `al-rhi --lib` Driver Race Fix (`@Duty188` on PR #19):** Eliminated repeated `dlclose` / `FreeLibrary` ICD unloading in `VulkanLoader` via a process-wide `OnceLock` and serialized live GPU/DXGI unit tests under a shared `gpu_test_lock()` mutex so parallel `cargo test -p al-rhi --lib` passes 5× in a row with zero driver `SIGSEGV`.

### 14.1 `PsoKey`, Blend/Depth State Matrix & `DescriptorPoolRing` (`crates/al-rhi/src/pso_cache.rs`)
1. **Collision-Safe `PsoKey` (28-byte FNV-1a digest + total ordering):** Captures `(vs_hash, fs_hash, cull_mode, depth_test, depth_write, blend_mode, color_format, depth_format)`. Modifying any single field produces a distinct `PsoKey` and distinct 64-bit digest.
2. **Three Live Vulkan 1.4 Blend/Depth States Exercised Per Frame (`1280×720`):**
   - **PSO 0 (`BlendMode::Opaque`, `depth_test = true`, `depth_write = true`, `CullMode::Back`):** Draws a deep cobalt backdrop (`z = 0.72`), a slanted terracotta/coral slab (`z = 0.62 → 0.46`), and a foreground emerald pillar (`z = 0.22`).
   - **PSO 1 (`BlendMode::AlphaBlend`, `depth_test = true`, `depth_write = false`, `SRC_ALPHA / ONE_MINUS_SRC_ALPHA`):** Draws a translucent cyan glass pane (`alpha = 0.52`, `z = 0.38`) over the opaque scene—blending smoothly over the cobalt/coral layers while being occluded by the closer `z = 0.22` emerald pillar.
   - **PSO 2 (`BlendMode::Additive`, `depth_test = true`, `depth_write = false`, `SRC_ALPHA / ONE`):** Draws two glowing light diamonds—one in front of the glass (`z = 0.30`) and one behind the glass (`z = 0.42`), proving `depth_write = false` preserved the underlying depth buffer while `depth_test = true` still occluded both behind the `z = 0.22` emerald pillar.
3. **Cross-Platform Linux + Windows Execution (`--m5-pso-matrix`):** Built strictly Vulkan-only (with D3D12 adapter probing optional on Windows) so Linux contributors (`@arthurvanl` on RX 6600 Mesa RADV and `@Duty188` on RTX 4070 Nobara Linux 44) can run the identical 120-frame hardware suite natively.

<svg viewBox="0 0 820 225" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="M5 Dynamic PSO Cache, DescriptorPoolRing, and 120-Frame Blend/Depth Matrix">
  <rect x="0" y="0" width="820" height="225" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">M5 Dynamic PSO Cache, 3-Slot DescriptorPoolRing &amp; 120-Frame Blend/Depth Matrix (Vulkan 1.4)</text>
  <rect x="18" y="38" width="184" height="84" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="110" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">PsoCache (Bounded LRU)</text>
  <text x="110" y="71" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">Key: VS+FS+Cull+Depth+Blend</text>
  <text x="110" y="85" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">Frame 0: 3 cold compiles</text>
  <text x="110" y="99" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1e40af">Frames 1-119: 357 hits</text>
  <text x="110" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#2563eb">Hit Rate = 99.17%</text>
  <line x1="202" y1="80" x2="222" y2="80" stroke="#475569" stroke-width="1.5"/>
  <polygon points="222,76 229,80 222,84" fill="#475569"/>
  <rect x="229" y="38" width="184" height="84" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="321" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">DescriptorPoolRing (3x)</text>
  <text x="321" y="71" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">Slot = frame_idx % 3</text>
  <text x="321" y="85" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">360 sets across 120 frames</text>
  <text x="321" y="99" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#9a3412">117 vkResetDescriptorPool</text>
  <text x="321" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#c2410c">0 exhaustion | 0 leaks</text>
  <line x1="413" y1="80" x2="433" y2="80" stroke="#475569" stroke-width="1.5"/>
  <polygon points="433,76 440,80 433,84" fill="#475569"/>
  <rect x="440" y="38" width="178" height="84" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="529" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">3-PSO Render Matrix</text>
  <text x="529" y="71" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">1. Opaque (Depth R+W)</text>
  <text x="529" y="85" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">2. AlphaBlend (Depth R, no W)</text>
  <text x="529" y="99" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">3. Additive (Depth R, no W)</text>
  <text x="529" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#15803d">1280x720 RGBA8 + D32_SFLOAT</text>
  <line x1="618" y1="80" x2="638" y2="80" stroke="#475569" stroke-width="1.5"/>
  <polygon points="638,76 645,80 638,84" fill="#475569"/>
  <rect x="645" y="38" width="157" height="84" rx="5" fill="#ecfeff" stroke="#0891b2" stroke-width="1.3"/>
  <text x="723" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#164e63">CPU Reference Audit</text>
  <text x="723" y="71" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">SSIM = 0.999988</text>
  <text x="723" y="85" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">max_ch_diff = 1</text>
  <text x="723" y="99" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#155e75">0 depth inversions</text>
  <text x="723" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#0e7490">3 distinct zones + occluder</text>
  <rect x="18" y="136" width="784" height="72" rx="5" fill="#faf5ff" stroke="#9333ea" stroke-width="1.2"/>
  <text x="410" y="155" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#581c87">Live RTX 4060 Ti 120-Frame Pacing (al-gpu-probe --m5-pso-matrix -&gt; progress/traces/m5-pso-matrix-hardware.json)</text>
  <text x="410" y="173" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#6b21a8">GPU p50 = 55 us | p95 = 66 us | p99 = 86 us (mean 57.6 us) | 2x 1.76 MiB HOST_CACHED readback (0 cap hits)</text>
  <text x="410" y="191" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#6b21a8">Zones: Opaque [41,102,219] | Alpha [41,166,233] | Additive [255,255,188] | Emerald [31,199,117] | rows_lost = 0</text>
</svg>

### 14.2 Stage 5 `GameInput.dll#1`, Window Shims & Parallel `al-rhi` Fix
- **`GameInput.dll` Ordinal `#1` (`crates/al-hle/src/resolver.rs`, `input.rs`, `runtime.rs`):** `resolve_ordinal_symbol("GameInput.dll", 1)` and `resolve_import_symbol_name` map `#1` and `GameInput.dll#1` straight to `GameInputCreate`, returning unique non-zero `IGameInput` handles from `InputRuntime` (`0x4749_0001+`) with lossless `FlightRecorder` events (`HleCallDisposition::Handled`).
- **Window Lifecycle Shims (`crates/al-hle/src/window.rs`):** Implements `WindowRuntime` tracking unique non-zero `HWND` handles (`0x0001_0001+`), dimensions, visibility, and a per-window message queue (`WM_CREATE`, `WM_SIZE`, `WM_SHOWWINDOW`, `WM_DESTROY`, `WM_QUIT`) across `CreateWindowExA`, `CreateWindowExW`, `ShowWindow`, `DestroyWindow`, `PeekMessageA`, and `ResizeWindow`, forwarding window creations, resizes, and `0×0` minimizes into `SwapchainBridge`.
- **Parallel `al-rhi --lib` Race Fix (`crates/al-rhi/src/vulkan.rs` & `lib.rs`):** Kept the OS Vulkan ICD loader handle resident for process lifetime via `OnceLock` (eliminating concurrent `dlclose` / `FreeLibrary` unloading races) and added a process-wide `gpu_test_lock()` mutex across all live GPU/DXGI/WSI unit tests; verified with `5` consecutive parallel `cargo test -p al-rhi --lib` runs (`50/50` tests passing per run).

### 14.3 Live RTX 4060 Ti Results (`al-gpu-probe --m5-pso-matrix`)

| Check / Subsystem | Observed Live Hardware Result (`RTX 4060 Ti`, Vulkan `1.4.357`) |
| :--- | :--- |
| **Dynamic `PsoCache` (`120` frames × `3` draws)** | **`3` cold compiles** (Frame 0) → **`357` warm cache hits** (Frames 1–119) · **`99.17%` hit rate** |
| **`DescriptorPoolRing` (`3` frames in flight)** | **`360` sets allocated** · **`117` pool resets (`vkResetDescriptorPool`)** · **`0` exhaustions / `0` leaks** |
| **GPU 120-Frame Pacing Latency** | **`p50 = 55 µs`** · **`p95 = 66 µs`** · **`p99 = 86 µs`** (`mean = 57.57 µs`, `84.99 ms` total wall across 120 frames) |
| **Blend & Depth Material Matrix (`1280×720`)** | **`SSIM = 0.999988`** · `max_channel_diff = 1` · **`0` depth inversions** · Opaque `[41, 102, 219]`, Alpha `[41, 166, 233]`, Additive `[255, 255, 188]`, Occluder `[31, 199, 117]` |
| **Readback & Lossless Telemetry** | `2 × 1,843,200 B` `HOST_CACHED` chunks (`0` cap hits) · `61,440 B` saved by `4 KiB` texture pool · **`rows_lost = 0`** (`progress/traces/m5-pso-matrix-hardware.json`) [10] |

---

## Entry #15 — 2026-12-15: Stage 6 (`M5`) Complete — Binary PM4 Command-Packet Decoder, 128 B + BDA Root-Argument Spilling & GPU Indirect-Draw Safety Pre-Clamping (`M5`, Block H)

### Why We Built This
Console GPUs do not call high-level Vulkan or Direct3D functions one by one—they stream raw binary `32`-bit command packets (AMD **PM4** Type-3 packets) straight out of memory ring buffers. Meanwhile, two real-world hardware limits make naive translation fragile:
1. **The `128 B` Push-Constant Ceiling:** Vulkan guarantees at least `128 B` (`32` dwords) of ultra-fast inline `vkCmdPushConstants`, whereas console shader user-data root arguments routinely reach `256 B` (`64` dwords) or more. If you drop overflow parameters, shaders read garbage; if you force every small draw through slow descriptor updates, CPU overhead climbs.
2. **Untrusted Indirect Draw Arguments:** When a GPU compute pass or guest ring writes `DrawIndexedIndirect` buffers directly, a single corrupted or hostile entry (such as `indexCount = 0xFFFF_FFFF` or `instanceCount = 500,000`) passed straight to `vkCmdDrawIndexedIndirect` can stall the GPU for seconds and trigger an OS Timeout Detection and Recovery (TDR) reset.

In **Block H**, we closed out **Stage 6 (`M5`)** (`5` of `10` roadmap stages now complete: `M0`, `M1`, `M2`, `M3`, `M5`) with three tightly integrated layers:
1. **From-Scratch Binary PM4 Command-Packet Decoder (`crates/al-rhi/src/pm4.rs`):** Decodes raw `&[u32]` Type-3 PM4 streams directly into `GuestCommandList` (`cmd_translate.rs`) and `RenderGraph` (`render_graph.rs`), validating every header, opcode, packet count, and buffer byte span before touching the GPU.
2. **`128 B` Push-Constant + `VK_KHR_buffer_device_address` Root-Argument Spilling (`crates/al-rhi/src/root_spill.rs`):** Keeps `<= 128 B` guest root data on the zero-allocation inline fast path (`spill_bda_addr == 0`), and when root data exceeds `128 B` (such as `256 B` / `64` dwords), keeps the hot `112 B` (`28` dwords) inline, packs `(u64 spill_bda_addr, u32 spill_dword_count, u32 flags)` into bytes `112..128`, and writes overflow dwords into a bounded `16`-byte-aligned `VK_KHR_buffer_device_address` staging ring.
3. **GPU Indirect-Draw Safety Pre-Clamping (`crates/al-rhi/src/cmd_translate.rs`):** Inserts a compute pre-clamp pass before `vkCmdDrawIndexedIndirect` that validates every indirect command against live index, vertex, instance, and draw-count limits—zeroing out hostile entries (`indexCount = 0xFFFF_FFFF`) cleanly without dropping valid scene geometry.

### 15.1 Binary PM4 Packet Format, BDA Spilling & Compute Pre-Clamp Architecture

<svg viewBox="0 0 820 235" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="M5 Binary PM4 Decoder, 128 B + BDA Root Spilling, and GPU Indirect Pre-Clamp Pipeline">
  <rect x="0" y="0" width="820" height="235" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">Stage 6 (M5) Complete: Binary PM4 Stream -&gt; 128 B + BDA Root Spilling -&gt; GPU Indirect Pre-Clamp (Vulkan 1.4)</text>
  <rect x="18" y="38" width="186" height="92" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="111" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">1. Binary PM4 Decoder</text>
  <text x="111" y="71" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">Type-3 u32 Packet Stream</text>
  <text x="111" y="85" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">SET_SH_REG (256 B root)</text>
  <text x="111" y="99" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">ACQUIRE_MEM + DRAW_IND_MULTI</text>
  <text x="111" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#2563eb">-&gt; GuestCommandList + Graph</text>
  <line x1="204" y1="84" x2="224" y2="84" stroke="#475569" stroke-width="1.5"/>
  <polygon points="224,80 231,84 224,88" fill="#475569"/>
  <rect x="231" y="38" width="188" height="92" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="325" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">2. Root-Arg Spill Ring</text>
  <text x="325" y="71" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">&lt;= 128 B: inline (BDA = 0)</text>
  <text x="325" y="85" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">&gt; 128 B: 112 B inline +</text>
  <text x="325" y="99" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">16 B trailer (u64 BDA+cnt+flg)</text>
  <text x="325" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#c2410c">16 B-aligned BDA spill: 144 B</text>
  <line x1="419" y1="84" x2="439" y2="84" stroke="#475569" stroke-width="1.5"/>
  <polygon points="439,80 446,84 439,88" fill="#475569"/>
  <rect x="446" y="38" width="180" height="92" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.3"/>
  <text x="536" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7f1d1d">3. GPU Compute Pre-Clamp</text>
  <text x="536" y="71" text-anchor="middle" font-family="monospace" font-size="9" fill="#991b1b">Slot 0: 0xFFFFFFFF / 500k</text>
  <text x="536" y="85" text-anchor="middle" font-family="monospace" font-size="9" fill="#991b1b">Clamped safely -&gt; 0 draws</text>
  <text x="536" y="99" text-anchor="middle" font-family="monospace" font-size="9" fill="#991b1b">Slots 1-2: valid 3D passed</text>
  <text x="536" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#b91c1c">PSB64 BDA read: diff=0</text>
  <line x1="626" y1="84" x2="646" y2="84" stroke="#475569" stroke-width="1.5"/>
  <polygon points="646,80 653,84 646,88" fill="#475569"/>
  <rect x="653" y="38" width="149" height="92" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="727" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">4. Live 3D Render</text>
  <text x="727" y="71" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">vkCmdDrawIndexedIndirect</text>
  <text x="727" y="85" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">FS reads BDA RGBA tint</text>
  <text x="727" y="99" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">1280x720 + D32_SFLOAT</text>
  <text x="727" y="113" text-anchor="middle" font-family="monospace" font-size="9" fill="#15803d">SSIM = 0.999907 (0 inv)</text>
  <rect x="18" y="144" width="784" height="74" rx="5" fill="#faf5ff" stroke="#9333ea" stroke-width="1.2"/>
  <text x="410" y="163" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#581c87">Live RTX 4060 Ti Verification (al-gpu-probe --m5-pm4-live -&gt; progress/traces/m5-pm4-live-hardware.json)</text>
  <text x="410" y="181" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#6b21a8">27 PM4 packets (255 dwords, 3 barriers, 2 passes) | 256 B root -&gt; 112 B inline + 144 B BDA@0x000000000eaa0000 (diff_dwords = 0)</text>
  <text x="410" y="199" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#6b21a8">Indirect raw=3 clamped=1 passed=2 (0 TDRs) | max_ch_diff=1 | gpu=261 us | 61,440 B saved by 4 KiB pool | rows_lost = 0</text>
</svg>

- **Supported PM4 Type-3 Opcodes (`crates/al-rhi/src/pm4.rs`):** `NOP` (`0x10`), `DISPATCH_DIRECT` (`0x15`), `DRAW_INDEX_INDIRECT` (`0x24`), `INDEX_BASE` (`0x26`), `DRAW_INDEX_2` (`0x27`), `INDEX_TYPE` (`0x2A`), `DRAW_INDEX_INDIRECT_MULTI` (`0x2C`), `EVENT_WRITE` (`0x46`), `ACQUIRE_MEM` (`0x58`), `SET_CONTEXT_REG` (`0x69`), and `SET_SH_REG` (`0x76`). Every packet enforces `type == 3`, reserved-bit masking, stream bounds, and buffer offset/stride validation with zero panics or UB.
- **Cross-Platform Vulkan-Only Probe (`--m5-pm4-live`):** Uses `PhysicalStorageBuffer64` (`VK_KHR_buffer_device_address`) and `vkCmdDrawIndexedIndirect` purely on Vulkan 1.4 (D3D12 adapter probing optional on Windows) so Linux contributors (`@arthurvanl` and `@Duty188`) can run the exact same verification natively.

### 15.2 Live RTX 4060 Ti Results (`al-gpu-probe --m5-pm4-live`)

| Check / Subsystem | Observed Live Hardware Result (`RTX 4060 Ti`, Vulkan `1.4.357`) |
| :--- | :--- |
| **Binary PM4 Stream Decode** | **`27` packets** (`255` `u32` words) → `GuestCommandList` + **`2`-pass `RenderGraph`**, `3` barriers decoded |
| **`128 B` + BDA Root Spilling** | **`256 B` (`64` dwords)** → `112 B` inline + `144 B` at **`BDA 0x000000000eaa0000`** (`diff_dwords = 0` bit-exact shader readback) |
| **GPU Indirect-Draw Safety Pre-Clamp** | `3` raw draws → **`1` hostile draw clamped** (`0xFFFF_FFFF` / `500,000` → `0`) + **`2` valid draws passed** · **`0` GPU hangs / TDRs** |
| **Live 3D Frame (`1280×720` `D32_SFLOAT`)** | **`SSIM = 0.999907`** · `max_channel_diff = 1` · **`0` depth inversions** · fragment shader read BDA-spilled RGBA tint `[1.0, 0.92, 0.98, 1.0]` |
| **Execution & Lossless Telemetry** | **`261 µs` GPU** · `2 × 1,843,200 B` `HOST_CACHED` chunks (`0` cap hits) · `61,440 B` saved (`4 KiB` pool) · **`rows_lost = 0`** (`progress/traces/m5-pm4-live-hardware.json`) [10] |

---

## Entry #16 — 2026-12-15: Stage 5 (`M4`) Core Backends — `WASAPI` Live Audio Sink, Win32 `XInput` Poller, Studio BT.709 `NV12`/`YUV420p` Decoder, Kernel Sync/Timers, Sandboxed Storage & `32 GB` Soak Warmup Fix (`M4-G1`/`M4-G2`, Block I)

### Why We Built This
With Stage 6 (`M5`) GPU command translation complete, Stage 5 (`M4`) needed its live OS-facing backends connected with **zero external crate dependencies**: real Windows audio output from our `48 kHz` mixer, physical Windows `XInput` controller polling, pixel-accurate `NV12`/`YUV420p` → `RGBA8` video decoding, real multi-thread kernel waitables and monotonic wall-clock timers, and strictly jailed persistent user storage. At the same time, testers running `32 GB` GPUs uncovered a subtle `128`-slab (`8 GiB`) warmup cap in `--m5-30min-soak` plus missing JSON diagnostics on failed gate exits—so we fixed both in `al-gpu-probe`.

### 16.1 Stage 5 (`M4`) Core Backends & `32 GB` Soak Fix

1. **Cross-Platform `AudioSink` & Windows `WASAPI` Shared-Mode `48 kHz` Output (`crates/al-hle/src/audio_wasapi.rs` + `audio_apu.rs`):**
   - Defined `AudioSink` (`sample_rate_hz`, `channels`, `write_stereo_f32`, `underrun_count`, `frames_written`) backed by deterministic `CaptureAudioSink` on Linux/CI and `WasapiAudioSink` on `x86_64` Windows via pure-Rust COM vtable FFI against dynamically loaded `ole32.dll` (`CoInitializeEx` → `CoCreateInstance(CLSID_MMDeviceEnumerator)` → `GetDefaultAudioEndpoint` → `IAudioClient::Initialize` shared-mode `48 kHz` stereo IEEE `f32` with `AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM` → `IAudioRenderClient::GetBuffer`/`ReleaseBuffer`), falling back gracefully via `open_default_audio_sink()` when headless CI has no audio endpoint.
   - Connected `AudioMixerEngine::pump_to_sink` directly to `AudioSink`, verified pumping `1,920` `48 kHz` stereo frames (`1 kHz` tone) with **`0` underruns**, exact Parseval RMS, and `rows_lost == 0`.
2. **Physical Windows `XInput` Controller Poller (`crates/al-hle/src/input_win32.rs`):**
   - Implemented `Win32XInputPoller` with dynamic `LoadLibraryW("xinput1_4.dll")` → `"xinput9_1_0.dll"` fallback (zero link-time imports, safe no-op stub on Linux) polling slots `0..4` into `InputRuntime` (`set_connected` + `push_input`) and forwarding changed `XInputSetState` rumble motor speeds.
3. **Studio-Range BT.709 `NV12` / `YUV420p` → `RGBA8` Video Decoder (`crates/al-hle/src/video_bridge.rs`):**
   - Upgraded `VideoBridgeRuntime` with exact 16-bit fixed-point studio-range BT.709 (`Y ∈ [16, 235]`, `Cb/Cr ∈ [16, 240]`) `NV12` and `YUV420p` decoding with strict `[0, 255]` clamping, arbitrary row-stride support, a PTS-ordered presentation queue (`submit_nv12_frame`, `submit_yuv420p_frame`, `pop_ready_frame`), and `al_core::sha256_hex` verification across synthetic 8-bar SMPTE color bars and gradients (`max_channel_diff <= 2` across `4:2:0` subsampling, `rows_lost == 0`).
4. **Monotonic Timers, Kernel Waitables & Sandboxed Storage (`crates/al-hle/src/sys_services.rs` + `threading.rs`):**
   - Replaced synthetic tick stepping with `MonotonicClock` (`10 MHz` `QueryPerformanceFrequency`/`QueryPerformanceCounter` + `GetTickCount64` anchored to `std::time::Instant`), added `CreateSemaphoreW`/`ReleaseSemaphore` to `ThreadingRuntime` alongside `CreateEventW`/`SetEvent`/`ResetEvent`/`WaitForSingleObject`/`CloseHandle` (`Mutex` + `Condvar`, `WAIT_OBJECT_0` / `WAIT_TIMEOUT` / `WAIT_FAILED`), and implemented `XUserGetId` plus strictly jailed `XGameSave*` container storage blocking all `..`, separator, drive-letter, UNC, and symlink escapes—all wired into `HleDispatchTable::dispatch` & `dispatch_shared`.
5. **32 GB+ GPU Soak Warmup Cap & Always-Write-Trace Fix (`crates/al-rhi/src/bin/al-gpu-probe.rs`):**
   - Replaced the hardcoded `128`-slab warmup cap in `run_m5_30min_soak_probe` with dynamic `compute_soak_warmup_slabs(budget_bytes, 64 MiB)` (`8 GiB → 76 slabs`, `12 GiB → 115 slabs`, `32 GiB → 307 slabs = 19,648 MiB`), scaled `Recovery` step speed (`base_slab_count.div_ceil(4).max(10)`), and routed `--out` trace writing through `finalize_soak_30min_trace` so diagnostic JSON is **always** written to disk before returning any gate error.

<svg viewBox="0 0 820 220" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stage 5 M4 Core Backends and 32 GB Soak Warmup Architecture">
  <rect x="0" y="0" width="820" height="220" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">Stage 5 (M4-G1 &amp; M4-G2 Pass): Live OS Audio, Win32 XInput, BT.709 Video, Kernel Sync/Storage &amp; 32 GB Soak Fix</text>
  <rect x="18" y="38" width="186" height="96" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="111" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">1. AudioSink + WASAPI</text>
  <text x="111" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">AudioMixerEngine 48 kHz</text>
  <text x="111" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">ole32 COM vtable FFI</text>
  <text x="111" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">CaptureAudioSink fallback</text>
  <text x="111" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#2563eb">1,920 frames, 0 underruns</text>
  <rect x="218" y="38" width="186" height="96" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="311" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">2. Win32 XInput Poller</text>
  <text x="311" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">LoadLibraryW xinput1_4</text>
  <text x="311" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">-&gt; xinput9_1_0 fallback</text>
  <text x="311" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">Slots 0..4 + SetState</text>
  <text x="311" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#c2410c">Linux evdev: @arthurvanl #15</text>
  <rect x="418" y="38" width="186" height="96" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="511" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">3. BT.709 Video Decode</text>
  <text x="511" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">NV12 + YUV420p -&gt; RGBA8</text>
  <text x="511" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">16-bit fixed-point clamp</text>
  <text x="511" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">PTS-ordered pacing queue</text>
  <text x="511" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#15803d">SHA-256 8-bar verified</text>
  <rect x="618" y="38" width="184" height="96" rx="5" fill="#faf5ff" stroke="#9333ea" stroke-width="1.3"/>
  <text x="710" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#581c87">4. Kernel Sync + Storage</text>
  <text x="710" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#6b21a8">10 MHz QPC + GetTickCount64</text>
  <text x="710" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#6b21a8">Event + Semaphore Condvar</text>
  <text x="710" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#6b21a8">XUserGetId + Jailed Save</text>
  <text x="710" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#7e22ce">All .. / UNC escapes denied</text>
  <rect x="18" y="148" width="784" height="58" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="167" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7f1d1d">32 GB+ Soak Warmup Fix &amp; Workspace Verification (0 External Crates)</text>
  <text x="410" y="185" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#991b1b">--m5-30min-soak warmup: 8 GB=76 slabs | 12 GB=115 slabs | 32 GB=307 slabs (19,648 MiB) + Always-Write-Trace</text>
  <text x="410" y="199" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#991b1b">40/40 al-hle + 63/63 al-rhi + 178/178 total workspace tests PASS | 0 clippy warnings | rows_lost = 0</text>
</svg>

### 16.2 Verification Summary (Zero External Crates)

| Subsystem / Check | Verified Metric / Outcome |
| :--- | :--- |
| **`WASAPI` + `AudioMixerEngine`** | `1,920` `48 kHz` stereo frames pumped through `AudioSink` with **`0` underruns**, Parseval RMS match, live `WasapiAudioSink` / headless fallback safe (`rows_lost == 0`) |
| **Win32 `XInput` Poller** | Dynamic `xinput1_4.dll` → `xinput9_1_0.dll` load + `0..4` slot poll + `XInputSetState` rumble forwarding verified on Windows (`live_win32_xinput_dll_loads_and_polls_safely`) |
| **Studio BT.709 `NV12` / `YUV420p` Decoder** | Exact `[0, 255]` clamping, padded-stride `NV12` ↔ `YUV420p` bit-exact SHA-256 parity, SMPTE 8-bar roundtrip, out-of-order PTS queue pacing (`rows_lost == 0`) |
| **Kernel Sync, Timers & Storage** | `10 MHz` `QueryPerformanceCounter`/`Frequency`, `GetTickCount64`, 4-thread `CreateSemaphoreW`/`ReleaseSemaphore` + `CreateEventW`/`WaitForSingleObject`, `XUserGetId`, and `11` traversal-escape payloads blocked |
| **`32 GB` Soak Warmup & Trace Writer** | Dynamic `base_slab_count` verified for `8 GiB` (`76`), `12 GiB` (`115`), and `32 GiB` (`307`), plus `finalize_soak_30min_trace` writing JSON on disk before gate errors |
| **Full Workspace Suite** | **`178/178` tests PASS** (`al-hle` 40, `al-rhi` 63, `al-shader` 31, `al-loader` 12, `al-bench` 12, `al-core` 7, `al-runtime` 7, `xtask` 6) · `clippy -D warnings` = **0** · `Cargo.lock` = **0 external crates** |

---

## Entry #17 — 2026-12-15: Stage 7 (`M6`) First-Boot Bring-Up — Full Multi-Threaded 60-Frame All-8-Crates Boot Harness (`al-m6-boot`, Block J)

### Why We Built This
With CPU binary loading (`M1`), smart VRAM management (`M2`), RDNA2-to-SPIR-V shader compilation (`M3`), core OS audio/video/timers/storage (`M4-G1`/`M4-G2`), and binary PM4 GPU command translation (`M5`) all verified individually, **Stage 7 (`M6`)** requires proving that **every single layer works together continuously** across a real boot → asset streaming → interactive 3D presentation + synchronized `48 kHz` audio lifecycle. We built **`al-m6-boot`** (`crates/al-runtime/src/bin/al-m6-boot.rs` backed by `crates/al-rhi/src/m6_boot.rs`) as a Vulkan-only cross-platform harness (D3D12 probe optional on Windows) so both Windows and Linux contributors (`@arthurvanl`, `@Duty188`) can run the identical 60-frame boot sequence natively.

### 17.1 Four-Phase Full-Stack Boot Architecture

1. **Phase 1 — PE64 `W^X` Loader, Kernel Event/QPC Sync & System Services (`al-loader` + `al-runtime` + `al-hle`):**
   - Maps a 5-section `W^X` PE64 binary (`.reloc` `DIR64`, eager `.pdata` `CLZERO` rewrite, `12` Win64 IAT trampolines, OS `RtlAddFunctionTable` SEH registration on Windows, isolated per-thread static TLS across `4` barrier-synced threads).
   - Launches **`4` concurrent OS worker threads** synchronized by real `CreateEventW` / `SetEvent` / `WaitForSingleObject` waitables and monotonic `10 MHz` `QueryPerformanceCounter` timestamps (`sys_services.rs`).
   - Creates a `CreateWindowExA` (`1280×720`) window bridged directly into `SwapchainBridge`, resolves `GameInput.dll` ordinal `#1` (`GameInputCreate` → `0x47490001`), and writes/reads a SHA-256-verified persistent storage blob inside a jailed container while blocking all `3` traversal attacks (`../`, `..\`, `C:\`).
2. **Phase 2 — Async VFS 6-Asset Streaming & `NV12` BT.709 Splash Decode (`vfs.rs` + `video_bridge.rs`):**
   - Streams **`6` synthetic workload assets** (`54,208 B` total: `32×32` texture, 3D vertices/indices, binary PM4 Frame 0 stream, RDNA2 shadow VS, and a packed `128×72` `NV12` splash sequence) concurrently via the `4`-thread `AsyncWorkerPool` (`XTaskQueueCreate` / `XAsyncBegin` / `XAsyncWait`), verifying `6/6` SHA-256 digests and blocking `2` VFS path-traversal probes.
   - Submits the `3` streamed `128×72` `NV12` splash frames out-of-order (`[2, 0, 1]`) into `VideoBridgeRuntime` and decodes them in exact PTS order (`[0, 16667, 33333] µs`) through the studio-range BT.709 `NV12 → RGBA8` decoder with deterministic SHA-256 verification.
3. **Phase 3 — Live 60-Frame Interactive 3D Presentation (`al-shader` + `al-rhi` on RTX 4060 Ti):**
   - Drives **`60` continuous paced `1280×720` `RGBA8` + `D32_SFLOAT` frames** on the RTX 4060 Ti from **live per-frame binary PM4 Type-3 streams** (`2,460` packets / `19,920` dwords total):
     - Smooth interactive steering via `Win32XInputPoller` + `InputRuntime` (`GameInputGetCurrentReading`) animating the 3D octahedron occluder and its cast shadow across all `60` frames.
     - `256 B` (`64` dwords) guest root arguments staged through `VulkanRootSpillRing` (`112 B` inline push constants + `144 B` at `VK_KHR_buffer_device_address` `0x000000000eeb2130`, verified bit-exact `root_diff_dwords == 0` across all `60` frames).
     - Pass 0 GPU compute **indirect-draw safety pre-clamping** catching `1` hostile `0xFFFF_FFFF / 500,000` draw slot per frame (`60` clamped, `120` valid scene draws passed, `0` TDRs).
     - Pass 1 (`512×512` `D32_SFLOAT` directional shadow map) and Pass 2 (`1280×720` lit 3D via `vkCmdDrawIndexedIndirect`) scheduled through declarative `RenderGraph` (`8 → 7` coalesced Sync2 barriers), bounded **`PsoCache`** (`2` cold compiles → `118` warm hits = **`98.33%`** hit rate), and 3-slot **`DescriptorPoolRing`** (`120` sets allocated, `57` resets, `0` exhaustions).
4. **Phase 4 — Synchronized `48 kHz` Audio Mixing, Visual Motion & VRAM Watchdog (`audio_apu.rs` + `audio_wasapi.rs` + `al-bench`):**
   - Mixes `2` harmonic voices (`800` stereo frames/video frame × `60` = **`48,000` stereo frames** = `1.000 s` at `48 kHz`) through `AudioMixerEngine` → `AudioSink` with **`0` underruns** and **`0` overruns**, plus exercises `open_default_audio_sink()` (`800` frames, `0` underruns).
   - Monitors live `VK_EXT_memory_budget` + `MemoryGrowthWatchdog` across all `60` frames (**`Healthy`**, `+0.0000 MiB/min` slope, `0` OOM, `rows_lost == 0`).

<svg viewBox="0 0 820 226" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stage 7 M6 First-Boot 4-Phase All-8-Crates Pipeline">
  <rect x="0" y="0" width="820" height="226" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">Stage 7 (M6 Bring-Up): 60-Frame Interactive All-8-Crates Boot Pipeline (al-m6-boot)</text>
  <rect x="18" y="38" width="186" height="98" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="111" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">Phase 1: PE64 + HLE Init</text>
  <text x="111" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">5-sec W^X + CLZERO + SEH</text>
  <text x="111" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">4 Event/QPC 10MHz workers</text>
  <text x="111" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">HWND-&gt;Swapchain 1280x720</text>
  <text x="111" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#2563eb">GameInput#1 + Jailed Save</text>
  <rect x="218" y="38" width="186" height="98" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="311" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">Phase 2: Async VFS+Video</text>
  <text x="311" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">6/6 XAsync VFS (54,208 B)</text>
  <text x="311" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">2 traversal probes denied</text>
  <text x="311" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">3x 128x72 NV12 -&gt; RGBA8</text>
  <text x="311" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#c2410c">BT.709 PTS [0,16667,33333]</text>
  <rect x="418" y="38" width="186" height="98" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="511" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">Phase 3: 60-Frame 3D GPU</text>
  <text x="511" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">2,460 PM4 pkts + BDA diff=0</text>
  <text x="511" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">PreClamp 60 hostile / 120 ok</text>
  <text x="511" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">PsoCache 98.33% | 57 resets</text>
  <text x="511" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#15803d">Shadow+Lit 1280x720 D32</text>
  <rect x="618" y="38" width="184" height="98" rx="5" fill="#faf5ff" stroke="#9333ea" stroke-width="1.3"/>
  <text x="710" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#581c87">Phase 4: Audio + Health</text>
  <text x="710" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#6b21a8">48,000 stereo 48kHz frames</text>
  <text x="710" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#6b21a8">0 underruns | 0 overruns</text>
  <text x="710" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#6b21a8">Motion delta: 44773 / 46779</text>
  <text x="710" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#7e22ce">Watchdog: Healthy +0.0000</text>
  <rect x="18" y="150" width="784" height="62" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="169" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7f1d1d">Live RTX 4060 Ti Verification (al-m6-boot -&gt; progress/traces/m6-first-boot-hardware.json)</text>
  <text x="410" y="187" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#991b1b">Keyframes 0/30/59: SSIM = 0.999971 / 0.999960 / 0.999971 | 0 depth inversions | 4.47x-4.60x shadow contrast</text>
  <text x="410" y="201" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#991b1b">GPU p50 = 69 us, p95 = 232 us, p99 = 401 us (max 996 us) | 61,440 B saved | rows_lost = 0</text>
</svg>

### 17.2 Live RTX 4060 Ti 60-Frame Results (`al-m6-boot`)

| Boot Phase / Metric | Observed Live Hardware Result (`RTX 4060 Ti`, Vulkan `1.4.357`) |
| :--- | :--- |
| **Phase 1 — PE64 `W^X` & System Services** | `5` sections `W^X`, `12` IAT slots, `CLZERO=true`, `1` SEH entry, `4` static TLS threads, `4` `CreateEventW`/`WaitForSingleObject` + `10 MHz` QPC workers, `HWND 0x10001` → `1280×720` `SwapchainBridge`, `GameInput#1` (`0x47490001`), jailed storage SHA-256 exact (`3` traversal blocks) |
| **Phase 2 — Async VFS & BT.709 Splash** | `6/6` assets streamed (`54,208 B`, `4` async threads, `2` VFS traversal denials) · `3` `128×72` `NV12 → RGBA8` BT.709 frames decoded at PTS `[0, 16667, 33333] µs` (Frame 0 SHA-256 `55dae589d559a32c...`) |
| **Phase 3 — PM4, BDA, Pre-Clamp & PSO Ring** | **`2,460` PM4 packets** (`19,920` dwords) · `256 B` root → `112 B` inline + `144 B` BDA (`diff_dwords = 0`) · hostile indirect draws **`60` clamped / `120` passed** (`0` TDRs) · `RenderGraph` `8 → 7` Sync2 barriers · **`PsoCache` `98.33%`** (`118/120` hits) · `DescriptorPoolRing` `57` resets / `0` exhaustions |
| **Phase 3 — 60-Frame Pacing & Visual Parity** | GPU **`p50 = 69 µs`**, `p95 = 232 µs`, `p99 = 401 µs` (`max = 996 µs`) · Keyframes `0 / 30 / 59`: **`SSIM = 0.999971 / 0.999960 / 0.999971`**, `max_ch = 1`, **`0` inversions**, shadow contrast `4.48× / 4.60× / 4.47×` · motion delta `44,773` (`0→30`) &amp; `46,779` (`30→59`) px |
| **Phase 4 — `48 kHz` Audio & Leak Watchdog** | **`48,000` stereo frames** (`60 × 800`) mixed with **`0` underruns / `0` overruns** (`peak_abs = 0.2379`, live OS sink `800` frames / `0` underruns) · `MemoryGrowthWatchdog` **`Healthy`** (`+0.0000 MiB/min`), `0` readback cap hits, **`rows_lost = 0`** (`progress/traces/m6-first-boot-hardware.json`) [10] |

---

## Entry #18 — 2026-12-15: Stage 7 (`M6`) Graphics & Shader Readiness — Deferred MRT G-Buffer, Extended RDNA2 Ops & Dynamic Vertex Ring (`--m6-mrt-deferred`, Block K)

### Plain-English Overview: Why Deferred Multi-Target Rendering, Atomic Counters & Dynamic Vertex Streaming Matter
Modern 3D engines almost never draw every object directly with full lighting in a single pass. Instead, they split rendering into two distinct phases called **Deferred Shading**:
1. **G-Buffer Pass (Multiple Render Targets):** Every 3D mesh draws its raw surface properties into multiple texture buffers simultaneously — surface color &amp; shininess/roughness in `RT0`, outward surface directions (normals) in `RT1`, and exact pixel depth in `Depth`.
2. **Deferred Lighting Pass:** A single fullscreen pass reads `RT0`, `RT1`, and `Depth` together and computes realistic multi-light shading (warm key light + specular highlight + cool rim/fill light) once per visible screen pixel, regardless of how many overlapping triangles were drawn.

Alongside MRT deferred shading, real workloads also stream freshly deformed 3D vertices every frame without triggering GPU stalls or memory leaks, sample explicit mipmap levels (`image_sample_l`), load larger 256-bit uniform blocks (`s_load_dwordx8`), clamp values without branches (`v_med3_f32`), and tally GPU-side visibility counters using hardware atomic adds (`buffer_atomic_add`). Entry #18 implements and verifies all of these live on our RTX 4060 Ti via Vulkan 1.4 (`--m6-mrt-deferred`, Windows + Linux compatible), and fixes the `site/app.js` hero eyebrow so active stages display accurately (`Stages 5 & 7 active (M4, M6)`).

### 18.1 Extended RDNA2 Shader Instructions (`crates/al-shader`)
Authored from scratch against the public AMD RDNA 2 (`GFX10.3`) ISA specification and Khronos SPIR-V 1.5 Unified Specification [3][5]:
- **`v_med3_f32` (`VOP3` opcode `0x157` / `343`):** Computes the branchless median of three `f32` values (`clamp(x, lo, hi)` when `lo <= hi`), lifted to `IrOp::Med3F32(a, b, c)` and lowered to 4 `GLSL.std.450` `FMin`/`FMax` (`37`/`40`) instructions (`max(min(a, b), min(max(a, b), c))`).
- **`s_load_dwordx8` (`SMEM` opcode `0x03`):** Loads a `256`-bit (`8`-dword / `32`-byte) aligned scalar block into `8` consecutive SGPRs (`s[sdata..sdata+7]`), lowered to two `UniformLoadVec4` operations (`vec4_index` and `vec4_index + 1`).
- **`buffer_atomic_add` (`MUBUF` opcode `0x32` / `50`):** Performs a 32-bit atomic integer addition on a storage buffer counter (`OpAtomicIAdd` opcode `234`, `Device` scope = `1`, `Relaxed` semantics = `0`), returning the pre-atomic ticket into `vdata` when `GLC = 1`. Audited in `audit_all_spirv_opcodes_against_khronos_unified_spec()`.
- **`image_sample_l` (`MIMG` opcode `0x24`):** Samples a 2D texture at explicit mip-level LOD `vaddr+2` via `OpImageSampleExplicitLod` (`88`, `Lod = 0x2`), verified on a 2-mip `64×64` + `32×32` texture (`mip0 != mip1`).

### 18.2 Dynamic Per-Frame `VertexStreamRing` &amp; 3-Pass Deferred MRT Pipeline (`crates/al-rhi/src/deferred_mrt.rs`)
1. **`VertexStreamRing` (`3` slots, `256`-byte aligned):** Allocates a single persistently mapped host-visible coherent Vulkan vertex buffer (`49,920 B` total, `allocation_count = 1`) and streams `414` animated `VertexMrt3d` vertices (`40 B/vertex`) per frame across `30` frames (`496,800 B` streamed total, `9` ring wraps, `0` per-frame allocations).
2. **Pass 0 — Compute Visibility &amp; Explicit-LOD Probe (`buffer_atomic_add` + `v_med3_f32` + `s_load_dwordx8` + `image_sample_l`):** `64` threads increment a shared GPU counter (`64/64`, `64` unique pre-atomic tickets `0..63`) and evaluate `v_med3_f32` against `s_load_dwordx8` constants (`max_abs_diff = 0.000000`); a 2-thread probe samples `mip0` vs `mip1` via `image_sample_l` (`[76, 66, 60, 165]` vs `[92, 112, 148, 110]`, `distinct = true`).
3. **Pass 1 — MRT G-Buffer (`1280×720`, 2 Color Attachments + `D32_SFLOAT`):** Renders the animated faceted geodesic sphere &amp; prism (`lod = 0.0`) and tilted architectural pedestal (`lod = 1.0`) simultaneously into **`RT0` (`VK_FORMAT_R8G8B8A8_UNORM` Albedo + Roughness)**, **`RT1` (`VK_FORMAT_R16G16B16A16_SFLOAT` World Normals)**, and **`Depth` (`VK_FORMAT_D32_SFLOAT`)**.
4. **Pass 2 — Deferred PBR-Style 2-Light Lighting Pass (`1280×720 RGBA8`):** Reads `RT0`, `RT1`, and `Depth` via `RenderGraph` Synchronization2 transitions, computing warm amber key light + Blinn-Phong `NdotH^16` specular highlight + cool cyan-blue rim/fill light, clamped with `v_med3_f32`.

<svg viewBox="0 0 820 218" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stage 7 M6 Deferred MRT Pipeline and Dynamic Vertex Ring">
  <rect x="0" y="0" width="820" height="218" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">Stage 7 (M6): 3-Pass Deferred MRT G-Buffer + Dynamic Vertex Ring &amp; Extended RDNA2 Ops</text>
  <rect x="18" y="38" width="186" height="96" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="111" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">Pass 0: Compute + LOD</text>
  <text x="111" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">s_load_dwordx8 (0x03)</text>
  <text x="111" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">v_med3_f32 (0x157) diff=0</text>
  <text x="111" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">buffer_atomic_add 64/64</text>
  <text x="111" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#2563eb">image_sample_l mip0!=mip1</text>
  <rect x="218" y="38" width="186" height="96" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="311" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">VertexStreamRing (3x)</text>
  <text x="311" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">30 animated 3D frames</text>
  <text x="311" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">414 verts/frame (40B/v)</text>
  <text x="311" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">496,800 B | 9 wraps</text>
  <text x="311" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#c2410c">1 allocation | 0 leaks</text>
  <rect x="418" y="38" width="186" height="96" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="511" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">Pass 1: MRT G-Buffer</text>
  <text x="511" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">RT0: RGBA8 Albedo+Rough</text>
  <text x="511" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">RT1: RGBA16F World Norm</text>
  <text x="511" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">Depth: D32_SFLOAT 1280x720</text>
  <text x="511" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#15803d">image_sample_l lod=0/1</text>
  <rect x="618" y="38" width="184" height="96" rx="5" fill="#faf5ff" stroke="#9333ea" stroke-width="1.3"/>
  <text x="710" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#581c87">Pass 2: PBR Lighting</text>
  <text x="710" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#6b21a8">Reads RT0 + RT1 + Depth</text>
  <text x="710" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#6b21a8">Warm Key + Specular ^16</text>
  <text x="710" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#6b21a8">Cool Rim/Fill + Sky</text>
  <text x="710" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#7e22ce">v_med3_f32 [0,1] clamp</text>
  <rect x="18" y="148" width="784" height="56" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="167" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7f1d1d">Live RTX 4060 Ti Verification (--m6-mrt-deferred -&gt; progress/traces/m6-mrt-deferred-hardware.json)</text>
  <text x="410" y="185" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#991b1b">SSIM = 0.999873 | max_ch = 1 | 0 depth inversions | motion_px = 144,964 | p50 = 93 us, p95 = 135 us | rows_lost = 0</text>
</svg>

### 18.3 Live RTX 4060 Ti Results (`--m6-mrt-deferred`)

| Check / Subsystem | Observed Live Hardware Result (`RTX 4060 Ti`, Vulkan `1.4.357`) |
| :--- | :--- |
| **Compute Visibility &amp; Atomics** | `atomic_counter = 64/64` (`64` unique pre-atomic tickets `0..63`) · `s_load_dwordx8` + `v_med3_f32` `max_abs_diff = 0.000000` |
| **Explicit Mip-LOD (`image_sample_l`)** | `mip0 = [76, 66, 60, 165]` vs `mip1 = [92, 112, 148, 110]` (`mip_lods_distinct = true`) |
| **Dynamic `VertexStreamRing`** | `30` animated `1280×720` frames (`414` verts/frame) · `496,800 B` streamed across `49,920 B` (`3` slots, `9` wraps, `1` allocation) |
| **MRT G-Buffer + Deferred Lighting** | `RT0` (`RGBA8`) + `RT1` (`R16G16B16A16_SFLOAT`) + `D32_SFLOAT` → 2-Light PBR Lighting: **`SSIM = 0.999873`**, `max_ch = 1`, **`0` depth inversions**, `motion_px = 144,964`, `p50 = 93 µs`, `p95 = 135 µs`, **`rows_lost = 0`** (`progress/traces/m6-mrt-deferred-hardware.json`) [10] |

---

## Entry #19 — 2026-12-15: Stage 7 (`M6`) Multi-Queue Async Compute Overlap, Dynamic Mip-Chain VRAM Streaming & 120-Second Continuous Endurance Run (`--m6-async-endurance`, Block L)

### Plain-English Overview: Why Async Compute Overlap & Dynamic Texture Mip Streaming Matter
Modern GPUs are not single-lane roads—they contain separate hardware engines that can work at the exact same time:
1. **Multi-Queue Async Compute + Graphics Overlap:** While the Graphics Queue is busy drawing 3D triangles and lighting pixels for frame `N`, a dedicated **Async Compute Queue** can already start preparing visibility and simulation data for frame `N + 1`. Instead of stopping the CPU between every step, lightweight GPU timeline counters (`VK_KHR_timeline_semaphore`) let both hardware queues hand off work directly on the GPU up to `3` frames deep.
2. **Closed-Loop Dynamic Mip-Chain Texture Streaming (`MipStreamManager`):** High-resolution textures store a pyramid of detail levels (`mip0` sharpest down to `mip3` smallest), where `mip0` alone uses **75% of a texture's video memory**. When another app opens on the system and squeezes free VRAM, our streamer automatically drops top `mip0`/`mip1` levels on lower-priority textures first to free real GPU memory—and once that external load closes, smoothly restores crisp `mip0` detail across every texture without stuttering or oscillating.

Entry #19 implements both subsystems from scratch in pure Rust + Vulkan 1.4 (`crates/al-rhi/src/async_compute.rs` and `crates/al-rhi/src/mip_streamer.rs`) and proves them together in a real **120-second (2-minute) continuous 60 Hz Vulkan endurance run** (`al-gpu-probe --m6-async-endurance`, Windows + Linux compatible) on our RTX 4060 Ti.

### 19.1 Multi-Queue Async Compute + `VK_KHR_timeline_semaphore` Architecture (`crates/al-rhi/src/async_compute.rs`)
- **Hardware Queue Topology Selection (`select_async_compute_queue`):** Inspects all Vulkan `VkQueueFamilyProperties` and selects:
  1. `DedicatedFamily`: a separate queue family advertising `VK_QUEUE_COMPUTE_BIT` (`0x2`) without `VK_QUEUE_GRAPHICS_BIT` (`0x1`)—on our RTX 4060 Ti, **Queue Family `2`** (`graphics_qf = 0`, `async_compute_qf = 2`).
  2. `SecondaryInGraphicsFamily`: cleanly falls back to `queue_index = 1` inside the graphics+compute family if no dedicated compute family exists.
  3. `SharedGraphicsQueue`: cleanly falls back to `(graphics_qf, 0)` on single-queue GPUs.
- **3-Deep Pipelined Cross-Queue Timeline (`TimelineDependencyTracker` + `AsyncComputeEnduranceEngine`):**
  - Two `VK_KHR_timeline_semaphore` counters (`compute_timeline`, `graphics_timeline`) coordinate `ASYNC_FRAMES_IN_FLIGHT = 3` per-slot command buffers and `VK_SHARING_MODE_CONCURRENT` visibility/atomic buffers (`[graphics_qf, compute_qf]`).
  - For frame `f` (timeline value `v = f + 1`, slot `f % 3`):
    - **Async Compute Queue** waits on `graphics_timeline >= v - 3` (when `f >= 3`) at `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT`, runs the compiled RDNA2 compute visibility shader (`s_load_dwordx8` + `v_med3_f32` + `buffer_atomic_add`), and signals `compute_timeline = v`.
    - **Graphics Queue** waits on `compute_timeline >= v` at `VERTEX_INPUT | FRAGMENT_SHADER`, streams animated `VertexMrt3d` frames via the 3-slot `VertexStreamRing`, renders `1280×720` MRT Deferred G-Buffer (`RT0 RGBA8` + `RT1 RGBA16F` + `D32_SFLOAT`) + 2-Light PBR Lighting, and signals `graphics_timeline = v`.

### 19.2 Closed-Loop Dynamic Mip-Chain VRAM Streamer (`crates/al-rhi/src/mip_streamer.rs`)
- **`MipStreamManager` + `VulkanMipStreamPool` (`16` textures × `1024×1024` RGBA8 × `mip0..mip3` = `85.00 MiB` full footprint):**
  - Driven directly by `AdaptiveVramController`'s live `BudgetActuators` (`pressure_level`, `throttle_factor`) polled from `VK_EXT_memory_budget` (`Nominal`: `target_min_mip = 0`; `Elevated`: `1` or `2` by priority tier; `Critical`: `2`/`3`).
  - **Hysteresis & Pacing Guards:** Demotions act promptly (`max_demotions_per_step = 4`, lowest priority first) to free real `DEVICE_LOCAL` `VkDeviceMemory`, while promotions back to `mip0` require `PressureLevel::Nominal`, an `8`-tick dwell window (`promotion_dwell_frames`), and `max_promotions_per_step = 2` (highest priority first) so borderline VRAM jitter never causes texture ping-pong.

<svg viewBox="0 0 820 226" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stage 7 M6 Multi-Queue Async Compute and Dynamic Mip-Chain Endurance Architecture">
  <rect x="0" y="0" width="820" height="226" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">Stage 7 (M6): Multi-Queue Async Compute Timeline Overlap &amp; Closed-Loop Mip Streamer (120 s)</text>
  <rect x="18" y="38" width="248" height="102" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="142" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">Async Compute Queue (QF 2)</text>
  <text x="142" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">Wait: graphics_timeline &gt;= v-3</text>
  <text x="142" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">RDNA2 Compute: v_med3 + atomic_add</text>
  <text x="142" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">Signal: compute_timeline = v</text>
  <text x="142" y="116" text-anchor="middle" font-family="monospace" font-size="9" fill="#2563eb">7,241 dispatches | depth = 3</text>
  <rect x="286" y="38" width="248" height="102" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="410" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">Graphics Queue (QF 0)</text>
  <text x="410" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">Wait: compute_timeline &gt;= v</text>
  <text x="410" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">VertexStreamRing + MRT G-Buffer</text>
  <text x="410" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">Deferred PBR 1280x720 D32_SFLOAT</text>
  <text x="410" y="116" text-anchor="middle" font-family="monospace" font-size="9" fill="#15803d">Signal: graphics_timeline = v</text>
  <rect x="554" y="38" width="248" height="102" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="678" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">Dynamic MipStreamManager (16x)</text>
  <text x="678" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">Nominal: 16/16 @ mip0 (85.0 MiB)</text>
  <text x="678" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">Surge (+1,600 MiB): 13.0 MiB (-72 MiB)</text>
  <text x="678" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">Release: smooth dwell -&gt; 16/16 mip0</text>
  <text x="678" y="116" text-anchor="middle" font-family="monospace" font-size="9" fill="#c2410c">2/2 bidirectional recoveries</text>
  <rect x="18" y="152" width="784" height="60" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="171" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7f1d1d">Live 120-Second RTX 4060 Ti Endurance Proof (--m6-async-endurance -&gt; progress/traces/m6-async-endurance-hardware.json)</text>
  <text x="410" y="188" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#991b1b">7,241 frames | SSIM = 0.999869 | 0 depth inversions | atomic = 64/64 | med3_diff = 0.000000</text>
  <text x="410" y="202" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#991b1b">p50 = 184 us | p95 = 531 us | p99 = 912 us | Steady OLS = +0.0000 MiB/min (Healthy) | rows_lost = 0</text>
</svg>

### 19.3 Live 120-Second RTX 4060 Ti Endurance Results (`--m6-async-endurance`)

| Endurance Check / Metric | Observed Live Hardware Result (`RTX 4060 Ti`, Vulkan `1.4.357`) |
| :--- | :--- |
| **Duration &amp; Frame Volume** | **`120 s`** continuous `60 Hz` loop · **`7,241` frames** rendered (`1280×720` RGBA8 + `D32_SFLOAT`) · `0` device-lost / `0` OOM |
| **Multi-Queue Async Compute** | `graphics_qf = 0`, **`async_compute_qf = 2` (`dedicated_async_compute_family`)** · **`7,241`** Compute→Graphics timeline waits, **`7,238`** Graphics→Compute reuse waits, max overlap depth **`3`** |
| **Dynamic Mip-Chain Streaming** | `16` × `1024×1024` RGBA8 (`mip0..mip3`, `85.0 MiB` full) · `2` external `vkAllocateMemory` surges (target `27%` = `1,920 MiB`, peak **`1,600 MiB`** external, peak total `5,659.32 MiB`, min headroom `807.25 MiB`) → evicted **`72.0 MiB`** (`85.0 → 13.0 MiB`, `40` demotions) and restored **`16/16` `mip0`** (`32` promotions, **`2/2` bidirectional mip recoveries**) |
| **Compute &amp; Visual Parity** | `atomic_counter = 64/64` (`64` unique tickets), `med3_max_abs_diff = 0.000000` · **`SSIM = 0.999869`**, `max_channel_diff = 1`, **`0` depth inversions** (`fb_fnv1a_64 = 0x4a358d90e667f6fc`) |
| **Frame Pacing &amp; Leak Watchdog** | **`p50 = 184 µs`**, **`p95 = 531 µs`**, **`p99 = 912 µs`** · `MemoryGrowthWatchdog` steady-state OLS slope **`+0.0000 MiB/min` (`Healthy`)**, `full_watchdog = Healthy` (`0` alerts), **`rows_lost = 0`** (`progress/traces/m6-async-endurance-hardware.json`) [10] |

---

## Entry #20 — 2026-12-16: Stage 7 (`M6`) Stutter-Free Shader Pipeline — Multi-Threaded Compiler Pool, Async PSO Pre-Warming & Sanitized Crash Diagnostics (`--m6-async-shader-pool`, Block M)

### Why Shader Compilation Stutter &amp; Crash Diagnostics Matter (In Plain English)
Whenever a compatibility layer sees a new console shader for the first time, compiling that shader into GPU-ready SPIR-V and building a driver Pipeline State Object (PSO) directly on the draw thread freezes the screen for milliseconds—producing classic "shader compilation stutter." Entry #20 eliminates draw-thread shader stalls in two coordinated layers, and adds safe crash reporting:

1. **Background Shader Compiler Pool (`AsyncShaderCompilerPool`):** Four background CPU worker threads translate RDNA2 shaders into SPIR-V 1.5 and save them atomically into our machine-local `ALSC` disk cache (`LocalShaderCache`). Duplicate requests arriving concurrently share a single compile, urgent visible shaders jump ahead of speculative pre-warms, and the render loop checks readiness with a microsecond-fast non-blocking `poll_ready` call.
2. **Async Vulkan PSO Pre-Warming (Zero Draw-Thread Hitching):** A dedicated background PSO pre-warmer thread creates `VkShaderModule` and `VkPipeline` (`vkCreateGraphicsPipelines` / `vkCreateComputePipelines`) off the render thread and hands finished pipelines into `PsoCache` without stalling frame pacing.
3. **Privacy-Safe Crash Diagnostic Bundles (`CrashDiagnosticBundle`):** When a fault or trap occurs, `al-core` builds a structured JSON diagnostic report containing build metadata, live GPU probe info, 5-class VRAM peaks, recent shader SHA-256 hashes, lossless `FlightRecorder` events (`rows_lost == 0`), and fault addresses—automatically scrubbing all local usernames and host folder paths (`C:\Users\...`, `/home/...`, `/Users/...`) so users can safely attach reports to GitHub issues.

### 20.1 Multi-Threaded `AsyncShaderCompilerPool` (`crates/al-shader/src/async_pool.rs`)
- **Zero-Dependency Priority Pool (`std::thread` + `Mutex`/`Condvar`):**
  - Spawns `N` OS worker threads (`4` in `--m6-async-shader-pool`) draining two FIFO queues: `High` (blocking/visible draw demands) before `Background` (speculative loading-screen or `ALSC` disk pre-warming).
  - **Concurrent Request Deduplication (`in_flight` + `completed` maps):** Computes the deterministic SHA-256 `ALSC` key before queuing. If `16` threads request the same shader concurrently, `1` worker compiles it while `15` share the result (`dedup_hits = 15`). If a `High` request matches a shader still queued as `Background`, `enqueue_locked` promotes that job directly into `High`.
  - **Non-Blocking Render-Thread Poll:** `poll_ready(key_hex)` performs a quick map lookup and returns `None` while still compiling so the draw thread never stalls (`poll_max = 14 µs`, `draw_thread_compile_stalls = 0`).

### 20.2 Sanitized `CrashDiagnosticBundle` Exporter (`crates/al-core/src/crash_report.rs`)
- **Structured Fault &amp; Telemetry Retention:** Captures `BuildInfo`, `HardwareProbeSummary`, `FaultContext` (`code`, `fault_addr`, `module_rva`, `instruction_pointer`, `module_name`, `thread_id`), all `5` `TelemetryMemoryClass` live/peak counters, `last_compiled_shaders`, and the trailing `FlightRecorder` events (`rows_lost`).
- **Automatic Host-Path Redaction (`sanitize_crash_text` &amp; `sanitize_path_or_label`):** Rewrites Windows drive paths (`X:\...`), UNC paths (`\\...`), and POSIX home/absolute paths (`/home/...`, `/Users/...`, `/opt/...`) inside fault fields, shader names, event messages, and string fields down to `<redacted>/<basename>`, verified by unit tests and live self-tests.

<svg viewBox="0 0 820 226" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stage 7 M6 Stutter-Free Shader Pipeline and Crash Diagnostics">
  <rect x="0" y="0" width="820" height="226" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">Stage 7 (M6): 4-Thread Async Shader Pool, Off-Thread PSO Pre-Warm &amp; Crash Bundle</text>
  <rect x="18" y="38" width="248" height="102" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="142" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">AsyncShaderCompilerPool (4T)</text>
  <text x="142" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">Dedup: 48 submits -&gt; 32 compiles (16 hits)</text>
  <text x="142" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">Priority: High &gt; Background + Promote</text>
  <text x="142" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">Cold: 21,764 us -&gt; Warm ALSC: 2,063 us</text>
  <text x="142" y="116" text-anchor="middle" font-family="monospace" font-size="9" fill="#2563eb">10.55x disk speedup (32/32 hits)</text>
  <rect x="286" y="38" width="248" height="102" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="410" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">Background PSO Pre-Warmer</text>
  <text x="410" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">32 VkShaderModules (10 VS, 12 FS, 10 CS)</text>
  <text x="410" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">12 Graphics + 10 Compute VkPipelines</text>
  <text x="410" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#166534">180 frames @ 1280x720 (0 draw stalls)</text>
  <text x="410" y="116" text-anchor="middle" font-family="monospace" font-size="9" fill="#15803d">p50 = 92 us | p95 = 197 us | p99 = 264 us</text>
  <rect x="554" y="38" width="248" height="102" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="678" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">CrashDiagnosticBundle (JSON)</text>
  <text x="678" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">Build + HardwareProbe + Fault RVA</text>
  <text x="678" y="86" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">5 Memory Classes + 32 Shader Hashes</text>
  <text x="678" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">Strict Scrubbing -&gt; &lt;redacted&gt;/name</text>
  <text x="678" y="116" text-anchor="middle" font-family="monospace" font-size="9" fill="#c2410c">27,718 B | 0 private paths leaked</text>
  <rect x="18" y="152" width="784" height="60" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="171" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7f1d1d">Live RTX 4060 Ti Verification (--m6-async-shader-pool -&gt; progress/traces/m6-async-shader-pool-hardware.json)</text>
  <text x="410" y="188" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#991b1b">180 continuous frames | SSIM = 0.999871 | 0 depth inversions | atomic = 64/64 | med3_diff = 0.000000</text>
  <text x="410" y="202" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#991b1b">poll_max = 14 us | 0 stalls | 10.55x ALSC speedup (32/32 hits) | rows_lost = 0</text>
</svg>

### 20.3 Live RTX 4060 Ti Verification (`--m6-async-shader-pool`, Windows + Linux Vulkan)

| Verification Check / Metric | Observed Live Hardware Result (`RTX 4060 Ti`, Vulkan `1.4.357`) |
| :--- | :--- |
| **Multi-Threaded Shader Pool** | **`4` OS worker threads** · **`32` distinct RDNA2 shaders** (`10` VS + `12` FS + `10` CS) · **`48` submissions → `16` deduplication hits** (`0` duplicate compiles) |
| **Cold Compile vs. Warm `ALSC`** | Cold 4-thread compile + atomic `ALSC` write: **`21,764 µs`** · Warm `ALSC` disk pre-warm reload: **`2,063 µs`** (**`10.55×` speedup**, **`32/32` cache hits**, `0` misses, bit-exact SPIR-V SHA-256) |
| **Off-Thread PSO Pre-Warming** | **`32/32` `VkShaderModule`s** + **`12` Graphics PSOs** + **`10` Compute PSOs** pre-warmed off the draw thread · non-blocking `poll_ready` max **`14 µs`** · **`0` draw-thread stalls** |
| **180-Frame Pacing &amp; Parity** | **`180` continuous `1280×720` frames**: **`p50 = 92 µs`**, **`p95 = 197 µs`**, **`p99 = 264 µs`** · **`SSIM = 0.999871`**, `max_channel_diff = 1`, **`0` depth inversions**, `atomic = 64/64` (`64` unique), `med3_max_abs_diff = 0.000000` (`fb_fnv1a_64 = 0x78d15a51e01a64ca`) |
| **Sanitized Crash Bundle** | **`27,718 B`** structured JSON bundle (`32` shader hashes, `5` memory classes, fault `0xc0000005`, `rows_lost = 0`) · **`crash_bundle_sanitized = true`** (`0` host paths leaked, `progress/traces/m6-async-shader-pool-hardware.json`) [10] |

---

## Entry #21 — 2026-12-16: Stage 7 (`M6`) HDR Post-Processing & Closed-Loop Dynamic Resolution Scaling — `RGBA16F` Scene, 2-Pass Bloom, ACES Filmic & Zero-Realloc DRS (`--m6-hdr-drs`, Block N)

### Why `RGBA16F` HDR Post-Processing & Zero-Reallocation DRS Matter (In Plain English)
Standard 8-bit color targets (`RGBA8`) cap every pixel channel at `1.0`, meaning bright sunlight, sparks, or neon crystals immediately clip into flat white blobs with no room for realistic glow. Entry #21 upgrades our Stage 7 (`M6`) graphics chain to true floating-point High Dynamic Range (`RGBA16F`) combined with automatic Dynamic Resolution Scaling (DRS):

1. **Unclamped `RGBA16F` HDR Rendering + 2-Pass Bloom Halo:** Bright emissive 3D crystals render at linear radiance well above `2.5` (peaking at `6.506` on RTX 4060 Ti). A bright-pass filter extracts highlights above `1.0` and spreads them across a smooth 2-pass separable Gaussian blur (`Horizontal` then `Vertical`), producing natural glowing halos against dark surroundings.
2. **ACES Filmic Tone Mapping:** Before writing to the final `1280×720 RGBA8` display buffer, the ACES Filmic curve smoothly compresses bright highlights (`> 1.0`) toward `1.0` while preserving rich color saturation and midtone contrast, followed by `1/2.2` sRGB gamma encoding.
3. **Closed-Loop Zero-Reallocation Dynamic Resolution Scaling:** Instead of destroying and recreating Vulkan images or swapchains whenever GPU frame time spikes, our `DynamicResolutionController` allocates a single `1280×720 RGBA16F` backing set once and smoothly adjusts the active `VkViewport`, `VkRect2D` scissor, and half-texel-clamped sampling UVs across `[0.50 ..= 1.00]` (`640×360` ↔ `932×524` ↔ `1280×720`) with `0` reallocations.

### 21.1 Closed-Loop `DynamicResolutionController` (`crates/al-rhi/src/drs.rs`)
- **Headroom-Driven EMA + Hysteresis + Dwell:** Smooths live GPU frame times via exponential moving average (`ema_alpha = 0.35`) against the frame-time budget (`16.667 ms` @ `60 Hz`). When utilization exceeds `0.90` (`< 10%` headroom), scale steps smoothly down by `<= 0.05` per adjustment toward `0.50`; inside the `[0.72, 0.90]` hysteresis deadband, resolution holds rock-steady without chatter; once utilization stays below `0.72` for `upscale_dwell_frames = 3`, scale smoothly recovers back to `1.00`.
- **Half-Texel UV Clamp Safety (`DrsViewport`):** Computes even-aligned `(active_width, active_height)`, `uv_scale = [aw/bw, ah/bh]`, and `uv_max = [(aw - 0.5)/bw, (ah - 0.5)/bh]` so `VK_FILTER_LINEAR` bilinear sampling in Passes 2–4 never bleeds into unused texels of the fixed `1280×720` backing image.

### 21.2 Live 4-Pass Vulkan 1.4 HDR + Bloom + ACES Chain (`crates/al-rhi/src/hdr_post.rs`)
- **Pass 1 (`RGBA16F` HDR 3D Scene + `D32_SFLOAT`):** Streams animated 3D geometry (metallic geodesic core, tilted slate pedestal, and 3 emissive solar/neon/ruby crystals with linear luminance `> 2.5`) via a 3-slot persistent `HdrVertexRing` inside the active DRS sub-viewport.
- **Pass 2 (Bright-Pass `> 1.0` + Horizontal 9-Tap Gaussian Blur, `RGBA16F`):** Isolates highlights above `1.0` (`luma = 0.2126 R + 0.7152 G + 0.0722 B`) and runs a `9`-tap (`±8` texel span) separable horizontal Gaussian filter.
- **Pass 3 (Vertical 9-Tap Gaussian Blur, `RGBA16F`):** Completes the separable 2D bloom halo cleanly inside `[uv_min, uv_max]`.
- **Pass 4 (ACES Filmic Tone Mapping + Bilinear DRS Upscale → `1280×720 RGBA8`):** Samples `hdr_scene` + `bloom_b * 0.65` with `VK_FILTER_LINEAR`, applies `(x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14)` and `pow(1/2.2)`, and outputs crisp sRGB frames.

<svg viewBox="0 0 820 232" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stage 7 M6 RGBA16F HDR Post-Processing and Closed-Loop DRS Architecture">
  <rect x="0" y="0" width="820" height="232" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">Stage 7 (M6): 4-Pass RGBA16F HDR + Separable Bloom + ACES Filmic &amp; Zero-Realloc DRS</text>
  <rect x="18" y="38" width="186" height="106" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="111" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">Pass 1: HDR 3D Scene</text>
  <text x="111" y="72" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1e40af">RGBA16F + D32_SFLOAT</text>
  <text x="111" y="87" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1e40af">Crystals luma &gt; 2.5</text>
  <text x="111" y="102" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1e40af">Peak observed: 6.506</text>
  <text x="111" y="118" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#2563eb">DRS viewport: 50%..100%</text>
  <rect x="218" y="38" width="186" height="106" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="311" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">Pass 2: Bright + Blur H</text>
  <text x="311" y="72" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#9a3412">Threshold: luma &gt; 1.0</text>
  <text x="311" y="87" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#9a3412">9-tap Gaussian Horiz</text>
  <text x="311" y="102" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#9a3412">UV clamp [uv_min, uv_max]</text>
  <text x="311" y="118" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#c2410c">Target: bloom_a RGBA16F</text>
  <rect x="418" y="38" width="186" height="106" rx="5" fill="#fefce8" stroke="#ca8a04" stroke-width="1.3"/>
  <text x="511" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#713f12">Pass 3: Bloom Blur V</text>
  <text x="511" y="72" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#854d0e">9-tap Gaussian Vert</text>
  <text x="511" y="87" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#854d0e">Halo luma: 0.6874</text>
  <text x="511" y="102" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#854d0e">Far dark bg: 0.00009</text>
  <text x="511" y="118" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#a16207">7,334.20x halo contrast</text>
  <rect x="618" y="38" width="184" height="106" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="710" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">Pass 4: ACES + Upscale</text>
  <text x="710" y="72" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#166534">Bilinear DRS -&gt; 1280x720</text>
  <text x="710" y="87" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#166534">scene + bloom * 0.65</text>
  <text x="710" y="102" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#166534">ACES Filmic + pow(1/2.2)</text>
  <text x="710" y="118" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">SSIM@100% = 0.999990</text>
  <rect x="18" y="156" width="784" height="62" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="175" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7f1d1d">Live 60-Frame RTX 4060 Ti Proof (--m6-hdr-drs -&gt; progress/traces/m6-hdr-drs-hardware.json)</text>
  <text x="410" y="192" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#991b1b">DRS: 1280x720 (100%) -&gt; 932x524 (~73%) -&gt; 640x360 (50%) -&gt; 1280x720 (100%) | 0 reallocations</text>
  <text x="410" y="206" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#991b1b">p50 = 122 us | p95 = 207 us | p99 = 572 us | SSIM@50% = 0.973150 | 0 depth inversions | rows_lost = 0</text>
</svg>

### 21.3 Live RTX 4060 Ti Verification (`--m6-hdr-drs`, Windows + Linux Vulkan)

| Verification Check / Metric | Observed Live Hardware Result (`RTX 4060 Ti`, Vulkan `1.4.357`) |
| :--- | :--- |
| **Zero-Realloc DRS Sweep** | **`60` continuous frames**: `100%` (`1280×720`) → `~72.9%` (`932×524`) → `50%` (`640×360`) → `100%` (`1280×720`) · **`0` image/swapchain reallocations** |
| **`RGBA16F` HDR Radiance** | Live GPU `RGBA16F` readback peak luminance **`6.506`** (`25,901` pixels `&gt; 2.5` across 3 emissive crystals, `0` clipping in HDR target) |
| **2-Pass Separable Bloom** | Halo background mean luma **`0.6874`** vs. far dark sky **`0.00009`** (**`7,334.20×` verified bloom halo contrast**) |
| **ACES Filmic &amp; Parity** | **`SSIM@100% = 0.999990`** vs. pure-Rust CPU ACES+Bloom reference (`0` depth inversions, `ldr_peak = 255`, `fb_fnv1a_64 = 0x0ed159385225ab44`) · **`SSIM@50% = 0.973150`** |
| **GPU Frame Pacing** | **`p50 = 122 µs`**, **`p95 = 207 µs`**, **`p99 = 572 µs`** across all 4 HDR passes (`rows_lost = 0`, `progress/traces/m6-hdr-drs-hardware.json`) [10] |

---

## Entry #22 — 2026-12-16: Stage 7 (`M6`) Guest Virtual Memory & Win64 Heap (`W^X`), RDNA2 Subgroup Ballot / Wave Reductions & Unified `al-run` CLI (Block O)

### Why Guest Virtual Memory (`W^X`), Subgroup Ballots & One-Command CLI Tooling Matter (In Plain English)
Real Windows and console executables expect to allocate and reshape memory dynamically (`VirtualAlloc`, `VirtualProtect`, `HeapAlloc`), modern GPU shaders need lanes inside a wave to compare notes and combine sums without slow round-trips to main memory, and contributors need one simple command to check hardware health or inspect binaries:

1. **Thread-Safe `W^X` Virtual Memory & Win64 Heap Manager (`crates/al-hle/src/vmem.rs`):** Instead of a flat bump allocator, guest programs now receive full `VirtualAlloc` (`MEM_RESERVE` / `MEM_COMMIT`), `VirtualProtect`, `VirtualFree` (`MEM_DECOMMIT` / `MEM_RELEASE`), `VirtualQuery`, and `HeapCreate` / `HeapAlloc` / `HeapReAlloc` / `HeapFree` support — while **strictly blocking** writable+executable (`PAGE_EXECUTE_READWRITE` / `HEAP_CREATE_ENABLE_EXECUTE`) memory at every entry point (`100%` `W^X` enforcement).
2. **RDNA2 Subgroup Ballot & Wave Reductions (`--m6-wave-ballot`, Vulkan-only for Windows + Linux):** GPU threads ("lanes") can now pack per-lane pass/fail tests (`v_cmp_gt_f32`) into a shared wave bitmask (`OpGroupNonUniformBallot`), count matching lanes (`OpGroupNonUniformBallotBitCount`), and compute wave-wide float sums (`OpGroupNonUniformFAdd`) across both 32-lane NVIDIA waves (`RTX 4060 Ti`) and 64-lane AMD RADV waves.
3. **Unified `al-run` CLI (`crates/al-runtime/src/bin/al-run.rs`):** Gives developers and testers a single command for `--doctor` (CPU, Vulkan/D3D12, Wave32/Wave64, live VRAM budget, `0` external crates check), `--self-test` (PE64 `W^X` + 8-thread VMem stress + VFS + crash bundle), and strictly read-only `--inspect <pe64-path>`.

### 22.1 Thread-Safe `GuestVmemManager` (`crates/al-hle/src/vmem.rs`)
- **Strict `W^X` Gate & Region Coalescing:** Reserves `64 KiB`-aligned virtual address spans (`GUEST_ALLOC_GRANULARITY = 65_536`) with `4 KiB` page-state tracking (`MEM_FREE`, `MEM_RESERVE`, `MEM_COMMIT`) and coalesces released spans in sorted `BTreeMap` free lists. Any `VirtualAlloc`, `VirtualProtect`, or `HeapCreate` requesting `PAGE_EXECUTE_READWRITE` (`0x40`), `PAGE_EXECUTE_WRITECOPY` (`0x80`), or `HEAP_CREATE_ENABLE_EXECUTE` (`0x40000`) immediately fails with `ErrorKind::PolicyViolation` [1].
- **Win64 Heap Sub-Allocator:** Implements `GetProcessHeap`, `HeapCreate`, `HeapAlloc` (`HEAP_ZERO_MEMORY`, 16-byte aligned), `HeapReAlloc` (in-place shrink/extend or copy-reallocate), `HeapFree` (block coalescing + automatic empty secondary slab release), and `HeapDestroy`, wired directly into `HleRuntimeContext` and `HleDispatchTable` (`dispatch` + lock-free `dispatch_shared`).
- **8-Thread Stress Proof:** `8` concurrent OS threads executed `4,400` full reserve/commit/protect/RWX-probe/heap-alloc/realloc/free cycles (`550` per thread) with **`0` memory leaks**, **`0` overlapping VA ranges**, **`8,808 / 8,808` (`100%`) RWX attempts blocked**, and **`rows_lost == 0`**.

### 22.2 RDNA2 Subgroup Ballot (`339`/`342`) & Wave Sum Reduction (`350`) (`crates/al-shader`, `al-gpu-probe --m6-wave-ballot`)
- **RDNA2 ISA Lifting (`rdna2.rs` → `ir.rs` → `passes.rs` → `spirv.rs`):** Added `SOP1` `s_mov_b64` (`4`) + `s_bcnt1_i32_b64` (`16`) and `VOP2` `DPP16` (`SRC0 = 0xFA`) decoding/encoding (`v_add_f32_dpp` butterfly `row_shr:1/2/4/8`, `row_bcast:15/31`). Lifted `v_cmp_gt_f32` + `s_mov_b64` → `OpGroupNonUniformBallot` (`339`), `s_bcnt1_i32_b64` → `OpGroupNonUniformBallotBitCount` (`342`), and DPP16 sum butterfly → `OpGroupNonUniformFAdd` (`350`, `Capability GroupNonUniformArithmetic = 63`), audited in our Khronos Unified Spec test [3][5].
- **Portable Wave32 / Wave64 Execution:** Queries live `VulkanCapabilities::subgroup_size` (`32` on RTX 4060 Ti; `64`-ready on AMD RADV) and runs Vulkan-only (`D3D12` optional off Windows) so Linux testers (`@arthurvanl`, `@Duty188`) can run `--m6-wave-ballot` natively.

<svg viewBox="0 0 820 236" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stage 7 M6 VMem W^X, RDNA2 Subgroup Ballot/Reduction, and al-run CLI Architecture">
  <rect x="0" y="0" width="820" height="236" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="22" font-family="sans-serif" font-size="12" font-weight="700" fill="#0f172a">Stage 7 (M6): Guest VMem/Heap (W^X), RDNA2 Subgroup Ballot &amp; FAdd Reduction, and al-run CLI</text>
  <rect x="18" y="38" width="252" height="114" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
  <text x="144" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#1e3a8a">1. GuestVmemManager (vmem.rs)</text>
  <text x="144" y="73" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1e40af">VirtualAlloc / Protect / Free / Query</text>
  <text x="144" y="88" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1e40af">HeapCreate / Alloc / ReAlloc / Free</text>
  <text x="144" y="103" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1e40af">8 Threads x 550 = 4,400 cycles</text>
  <text x="144" y="118" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1d4ed8">8,808/8,808 RWX rejected (100%)</text>
  <text x="144" y="134" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">0 leaks · 0 overlapping ranges</text>
  <rect x="284" y="38" width="252" height="114" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
  <text x="410" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7c2d12">2. RDNA2 Wave Ballot &amp; FAdd</text>
  <text x="410" y="73" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#9a3412">v_cmp_gt_f32 -&gt; Ballot (339)</text>
  <text x="410" y="88" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#9a3412">s_bcnt1_i32_b64 -&gt; BitCount (342)</text>
  <text x="410" y="103" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#9a3412">DPP16 butterfly -&gt; FAdd (350)</text>
  <text x="410" y="118" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#c2410c">sg0=0xcf9f3e7c (22) · sg1=0x7cf9f3e7 (23)</text>
  <text x="410" y="134" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">0 mismatches · max_diff=0.000004</text>
  <rect x="550" y="38" width="252" height="114" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
  <text x="676" y="55" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#14532d">3. Unified al-run CLI</text>
  <text x="676" y="73" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#166534">--doctor: CPU + Vulkan + D3D12 + VRAM</text>
  <text x="676" y="88" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#166534">--self-test: PE64 W^X + VMem + VFS</text>
  <text x="676" y="103" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#166534">--inspect &lt;pe64&gt;: read-only audit</text>
  <text x="676" y="118" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#166534">CrashDiagnosticBundle: 6,809 B clean</text>
  <text x="676" y="134" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">0 external crates · Windows + Linux</text>
  <rect x="18" y="164" width="784" height="58" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="183" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#7f1d1d">Live RTX 4060 Ti Proof (--m6-wave-ballot -&gt; progress/traces/m6-wave-ballot-hardware.json)</text>
  <text x="410" y="200" text-anchor="middle" font-family="monospace" font-size="9.4" fill="#991b1b">64 lanes | 20 RDNA2 insns -&gt; 408 SPIR-V 1.5 words | sg=32 | sum_sg0=44.0000 | sum_sg1=47.6000</text>
  <text x="410" y="213" text-anchor="middle" font-family="monospace" font-size="9.4" fill="#991b1b">ballot_mismatches=0 | bit_count_mismatches=0 | max_abs_diff=0.000004 | sha256=fdafe8c3... exact | rows_lost=0</text>
</svg>

### 22.3 Live Verification Results (`RTX 4060 Ti`, Vulkan `1.4.357`)

| Verification Check / Metric | Observed Result (`RTX 4060 Ti` / `i7-13700F`) |
| :--- | :--- |
| **8-Thread VMem &amp; Heap Stress** | **`4,400` concurrent cycles** across **`8` OS threads** · **`0` leaks**, **`0` overlapping VA ranges**, **`8,808 / 8,808` RWX blocked (`100%`)**, `rows_lost = 0` |
| **RDNA2 Subgroup Ballot (`--m6-wave-ballot`)** | **`20` RDNA2 insns → `408` SPIR-V 1.5 words** (`64` lanes, `sg=32`) · `sg0=0xcf9f3e7c` (`22` active), `sg1=0x7cf9f3e7` (`23` active) · **`0` ballot &amp; bit-count mismatches** |
| **Wave Float Reduction (`OpGroupNonUniformFAdd`)** | `sg0_sum = 44.0000`, `sg1_sum = 47.6000` · **`max_abs_diff = 0.000004`** (`<= 1e-4`), **SHA-256 exact** (`fdafe8c3...`) · `progress/traces/m6-wave-ballot-hardware.json` [10] |
| **`al-run --doctor` & `--self-test`** | `external_crates=0`, Vulkan `1.4.357` (`7181.00 MiB` budget) + D3D12 `SM 6.7` DXR `Tier 3`; `--self-test` 4/4 gates green (`6,809 B` sanitized crash bundle, `rows_lost = 0`) |

---

## Entry #23 — 2026-12-16: Stage 7 (`M6`) 2-Cascade Directional Soft Shadow Maps (`CSM + 3×3 PCF`), `vkCmdDispatchIndirect` Pre-Clamping & Hardened `xtask policy` (Block P)

### Why Cascaded Soft Shadows, Safe Indirect Compute & Hardened Policy Guards Matter (In Plain English)
A single shadow map stretched across an entire outdoor courtyard looks blocky up close, GPU-driven engines launch compute work indirectly from GPU buffers (where a bad number could hang the driver), and a public repository needs automated checks that catch risky wording before it ever lands:

1. **2-Cascade Directional Soft Shadow Maps (`CSM` + `3×3 PCF`, `crates/al-rhi/src/csm_indirect.rs`):** Instead of stretching one `512×512` depth map over the whole scene, Pass 1 renders a tight high-detail **Near Cascade** (`512×512 D32_SFLOAT`) around foreground objects (`view_z <= 4.10`), while Pass 2 renders a wide **Far Cascade** (`512×512 D32_SFLOAT`) covering distant monolith pillars (`view_z > 4.10`). Pass 3 selects the active cascade per pixel and averages a `3×3` (`9`-tap) Percentage-Closer Filtering (PCF) neighborhood for smooth soft shadow edges instead of jagged pixel stairs.
2. **GPU Indirect Compute Dispatch (`vkCmdDispatchIndirect`) + Hardware Pre-Clamping (`cmd_translate.rs`, `pm4.rs`, `vulkan.rs`):** Guest command streams and binary PM4 packets (`PM4_IT_DISPATCH_INDIRECT = 0x16`) can now launch compute work whose `(groupCountX, groupCountY, groupCountZ)` dimensions live in GPU memory. Before `vkCmdDispatchIndirect` executes, a compute pre-clamp pass bounds every indirect entry against `VkPhysicalDeviceLimits.maxComputeWorkGroupCount` intersected with a safe ceiling (`[64, 64, 64]`), neutralizing a hostile `{999,999,999, 1, 1}` dispatch while preserving valid `{4, 1, 1}` work (`256` threads) that writes Pass 3's cascade parameters.
3. **Hardened `xtask policy` Guard (`xtask/src/main.rs`):** Added `concat!`-constructed blocklist checks catching newly observed 2026-12-15 DMCA copy phrases and removed third-party author/project tokens across all tracked files and contributor PRs (`0` false positives across the repository, zero literal trigger strings stored in source).

### 23.1 GPU Indirect Compute Pre-Clamping & `PM4_IT_DISPATCH_INDIRECT`
- **Hardware Limits & PM4 Support (`vulkan.rs`, `pm4.rs`, `cmd_translate.rs`):** `VulkanAdapterInfo` now reads `max_compute_work_group_count: [u32; 3]` directly from `VkPhysicalDeviceProperties2` (`[2147483647, 65535, 65535]` on RTX 4060 Ti). `GuestCommandList` adds `GuestCommand::DispatchIndirect { indirect_buffer, offset }` (validating `IndirectBuffer` barrier state, 4-byte alignment, and 12-byte bounds) and `Pm4Opcode::DispatchIndirect` (`0x16`) decodes binary PM4 streams into both `GuestCommandList` and `RenderGraph`.
- **Pass 0a → Pass 0b Live Proof (`--m6-csm-indirect`, Vulkan-only Windows + Linux):** Pass 0a clamps `raw_indirect[0] = {4, 1, 1}` (passed untouched) and `raw_indirect[1] = {999,999,999, 1, 1}` → `{64, 1, 1}` (`clamped = 1`, `passed = 1`). Pass 0b submits both via **`vkCmdDispatchIndirect`**, verifying `indirect_compute_dispatches = 2`, `256/256` per-invocation proof flags, `canary = 0x43534d32`, and live cascade parameters (`split_view_z = 4.10`, `near_bias = 0.0045`, `far_bias = 0.0075`, `ambient = 0.28`) read directly by Pass 3's fragment shader with `0` TDRs.

<svg viewBox="0 0 820 232" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stage 7 M6 4-Pass 2-Cascade CSM PCF and vkCmdDispatchIndirect Pipeline">
  <rect x="0" y="0" width="820" height="232" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="21" font-family="sans-serif" font-size="11.5" font-weight="700" fill="#0f172a">Stage 7 (M6): 4-Pass Vulkan 1.4 2-Cascade CSM (3x3 PCF) &amp; vkCmdDispatchIndirect Pipeline</text>
  <rect x="16" y="34" width="184" height="114" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.2"/>
  <text x="108" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#1e3a8a">Pass 0: Indirect Compute</text>
  <text x="108" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">0a: Pre-Clamp vs maxWG</text>
  <text x="108" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">{999999999,1,1} -&gt; {64,1,1}</text>
  <text x="108" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">0b: vkCmdDispatchIndirect</text>
  <text x="108" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1d4ed8">{4,1,1} -&gt; 256/256 proof</text>
  <text x="108" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">canary=0x43534d32 · 0 TDR</text>
  <rect x="212" y="34" width="184" height="114" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.2"/>
  <text x="304" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#7c2d12">Pass 1: Near Cascade</text>
  <text x="304" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">512x512 D32_SFLOAT</text>
  <text x="304" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">Tight Ortho (half=2.15)</text>
  <text x="304" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">view_z &lt;= 4.10</text>
  <text x="304" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#c2410c">Crystal + Coral Obelisk</text>
  <text x="304" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">near_shadow = 23,994 px</text>
  <rect x="408" y="34" width="184" height="114" rx="5" fill="#fefce8" stroke="#ca8a04" stroke-width="1.2"/>
  <text x="500" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#713f12">Pass 2: Far Cascade</text>
  <text x="500" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">512x512 D32_SFLOAT</text>
  <text x="500" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">Wide Ortho (half=4.85)</text>
  <text x="500" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">view_z &gt; 4.10</text>
  <text x="500" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#a16207">3 Distant Monoliths</text>
  <text x="500" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">far_shadow = 12,285 px</text>
  <rect x="604" y="34" width="200" height="114" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.2"/>
  <text x="704" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#14532d">Pass 3: 1280x720 3x3 PCF</text>
  <text x="704" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">Sync2 Barrier -&gt; ShaderRead</text>
  <text x="704" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">Cascade Select (split=4.10)</text>
  <text x="704" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">9-Tap (3x3) PCF Penumbra</text>
  <text x="704" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">soft_pcf_edges = 3,993 px</text>
  <text x="704" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">3.22x shadow contrast</text>
  <rect x="16" y="160" width="788" height="58" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="178" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#7f1d1d">Live RTX 4060 Ti Proof (--m6-csm-indirect -&gt; progress/traces/m6-csm-indirect-hardware.json)</text>
  <text x="410" y="195" text-anchor="middle" font-family="monospace" font-size="9" fill="#991b1b">SSIM = 0.999991 vs CPU CSM+PCF ref | 0 depth inversions | gpu = 1,382 us | fb_fnv1a_64 = 0x221b1802ae84dcdf</text>
  <text x="410" y="208" text-anchor="middle" font-family="monospace" font-size="9" fill="#991b1b">indirect_dispatches = 2 | clamped = 1 | passed = 1 | xtask policy: 0 violations | rows_lost = 0</text>
</svg>

### 23.2 Live Verification Results (`RTX 4060 Ti`, Vulkan `1.4.357`)

| Verification Check / Metric | Observed Result (`RTX 4060 Ti` / `i7-13700F`) |
| :--- | :--- |
| **`vkCmdDispatchIndirect` &amp; Pre-Clamp** | `dev_max=[2147483647,65535,65535]` capped `[64,64,64]` · `{999999999,1,1} → {64,1,1}` (`clamped=1, passed=1`) · `indirect_dispatches=2`, `256/256` proof, `canary=0x43534d32`, `0` TDRs |
| **2-Cascade CSM + `3×3` PCF Coverage** | Near (`<=4.10`): **`23,994` shadow px** (`260,494` cascade px) · Far (`>4.10`): **`12,285` shadow px** (`157,924` cascade px) · **`3,993` soft PCF edge px** · **`3.22×` shadow contrast** |
| **CPU Reference Parity &amp; Timings** | **`SSIM = 0.999991`** (`0` depth inversions, `567,722` covered px, `fb_fnv1a_64 = 0x221b1802ae84dcdf`) · **`1,382 µs` GPU** · `rows_lost = 0` (`progress/traces/m6-csm-indirect-hardware.json`) [10] |
| **Hardened `xtask policy` &amp; PDF Budget** | `0` violations across workspace (`concat!`-protected DMCA + origin rules) · compact-optimized `docs/ENGINEERING_NOTEBOOK.pdf` well under `3.0 MiB` |

---

## Entry #24 — 2026-12-16: Stage 7 (`M6`) GPU-Driven Frustum + Hi-Z Depth Pyramid Occlusion Culling & Multi-Threaded Guest Sync (`SRWLock`, `ConditionVariableSRW`, `WaitOnAddress`) (Block Q)

### Why GPU Occlusion Culling & Race-Free Guest Sync Matter (In Plain English)
Drawing hundreds of hidden objects behind solid walls wastes GPU vertex and pixel time, while modern multi-threaded engines rely on lightweight reader/writer locks, condition variables, and address waits that spin up dozens of worker threads without burning CPU cores:

1. **4-Pass GPU-Driven Frustum + Hi-Z Occlusion Culling (`crates/al-rhi/src/gpu_cull_hiz.rs`):** Instead of sending every 3D object in the world to the rasterizer, Pass 1 draws foreground occluder walls and pillars into a `1280×720 D32_SFLOAT` depth buffer. Pass 2 downsamples that depth map through an **11-level `R32_SFLOAT` Hi-Z depth pyramid** (`1280×720` down to `1×1`) using a conservative `max` compute reduction for standard `[0, 1]` Vulkan depth. Pass 3 tests all **288 instanced 3D objects** against the 6 view-frustum planes and the Hi-Z mip covering each object's projected screen box, compacting only visible objects into an output buffer and writing the exact `VkDrawIndexedIndirectCommand.instanceCount`. Pass 4 draws the surviving objects via **`vkCmdDrawIndexedIndirect`** and matches an unculled 288-object reference draw **pixel for pixel (`SSIM = 1.000000`, `0` differing pixels, `0` visual pop)**.
2. **Multi-Threaded Guest Synchronization (`crates/al-hle/src/threading.rs`, `resolver.rs`, `runtime.rs`, `binder.rs`):** Added writer-preferring shared/exclusive `SRWLock` (`AcquireSRWLockShared`/`ReleaseSRWLockShared`/`TryAcquireSRWLock*`), enqueue-before-unlock `SleepConditionVariableSRW`/`WakeConditionVariable`/`WakeAllConditionVariable` (supporting both exclusive and `CONDITION_VARIABLE_LOCKMODE_SHARED` modes plus timeouts), and a 64-shard address-keyed `WaitOnAddress`/`WakeByAddressSingle`/`WakeByAddressAll` wait table with zero busy-wait spinlocks.

### 24.1 4-Pass GPU Frustum + Hi-Z Pyramid Pipeline (`--m6-gpu-cull-hiz`)
- **Pass 1 (`1280×720 D32_SFLOAT` Occluder Depth Pre-Pass):** Renders 3 foreground monolith walls (slate left wall, sandstone center obelisk, terracotta right wall) plus ground floor slab into `D32_SFLOAT`.
- **Pass 2 (`11`-Mip `R32_SFLOAT` Compute Hi-Z Pyramid):** Pass 2a copies `D32_SFLOAT` to mip `0` (`1280×720`), and Pass 2b runs a 10-step conservative `max` compute reduction down to `1×1` (`1280×720 → 640×360 → … → 80×45 → 40×22 → … → 1×1`) with branchless odd-dimension border coverage so no trailing depth column or row is ever skipped.
- **Pass 3 (6-Plane Frustum + Hi-Z Compute Compaction):** Evaluates `288` 3D instances (`40` foreground cubes, `56` sky towers above the walls, `112` objects tucked behind the occluder walls, and `80` objects outside the frustum), atomically compacting surviving objects and updating `VkDrawIndexedIndirectCommand.instanceCount`.
- **Pass 4 (`vkCmdDrawIndexedIndirect` + Pixel-Exact Parity):** Draws `96` surviving objects in `613 µs` GPU time and compares `1280×720 RGBA8` against an unculled `288`-instance draw (`SSIM = 1.000000`, `diff_pixels = 0`, `fb_sha256 == ref_sha256`, `zero_visual_pop = true`).

<svg viewBox="0 0 820 232" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stage 7 M6 4-Pass GPU Frustum and Hi-Z Depth Pyramid Occlusion Culling Pipeline">
  <rect x="0" y="0" width="820" height="232" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="21" font-family="sans-serif" font-size="11.5" font-weight="700" fill="#0f172a">Stage 7 (M6): 4-Pass Vulkan 1.4 GPU Frustum + Hi-Z Pyramid Culling &amp; HLE Multi-Thread Sync</text>
  <rect x="16" y="34" width="184" height="114" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.2"/>
  <text x="108" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#1e3a8a">Pass 1: Depth Pre-Pass</text>
  <text x="108" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">1280x720 D32_SFLOAT</text>
  <text x="108" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">3 Foreground Occluders</text>
  <text x="108" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">+ Ground Floor Slab</text>
  <text x="108" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1d4ed8">Standard [0,1] Depth</text>
  <text x="108" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">Clear=1.0 · LESS Test</text>
  <rect x="212" y="34" width="184" height="114" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.2"/>
  <text x="304" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#7c2d12">Pass 2: Hi-Z Pyramid</text>
  <text x="304" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">11-Mip R32_SFLOAT</text>
  <text x="304" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">1280x720 -&gt; 1x1 Compute</text>
  <text x="304" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">Conservative MAX Reduce</text>
  <text x="304" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#c2410c">Branchless Odd-Border Safe</text>
  <text x="304" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">Sync2 Per-Mip Barriers</text>
  <rect x="408" y="34" width="184" height="114" rx="5" fill="#fefce8" stroke="#ca8a04" stroke-width="1.2"/>
  <text x="500" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#713f12">Pass 3: Compute Cull</text>
  <text x="500" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">288 3D Instances Tested</text>
  <text x="500" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">6 Frustum + Hi-Z 4-Tap</text>
  <text x="500" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">103 Frustum · 89 Hi-Z</text>
  <text x="500" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#a16207">Atomic Compact -&gt; 96</text>
  <text x="500" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">Writes IndirectArgs</text>
  <rect x="604" y="34" width="200" height="114" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.2"/>
  <text x="704" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#14532d">Pass 4: Indirect + Sync</text>
  <text x="704" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">vkCmdDrawIndexedIndirect</text>
  <text x="704" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">96 Surviving Drawn</text>
  <text x="704" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">SRWLock Shared/Excl</text>
  <text x="704" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">CondVarSRW + WaitOnAddr</text>
  <text x="704" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">4,800 MT Handoffs PASS</text>
  <rect x="16" y="160" width="788" height="58" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="178" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#7f1d1d">Live RTX 4060 Ti Proof (--m6-gpu-cull-hiz -&gt; progress/traces/m6-gpu-cull-hiz-hardware.json)</text>
  <text x="410" y="195" text-anchor="middle" font-family="monospace" font-size="9" fill="#991b1b">SSIM = 1.000000 vs 288 unculled | diff_pixels = 0 | zero_visual_pop = true | gpu_us = 613 us | fb_fnv1a_64 = 0xe5ae0af6adc7a10e</text>
  <text x="410" y="208" text-anchor="middle" font-family="monospace" font-size="9" fill="#991b1b">8-thread HLE sync stress: 4,800 handoffs (2,400 SRW/CV + 2,400 WaitOnAddress) | 0 lost wakeups | 0 deadlocks | rows_lost = 0</text>
</svg>

### 24.2 Live Verification Results (`RTX 4060 Ti`, Vulkan `1.4.357` & Multi-Thread Sync)

| Verification Check / Metric | Observed Result (`RTX 4060 Ti` / `i7-13700F`) |
| :--- | :--- |
| **GPU Frustum + Hi-Z Culling (`--m6-gpu-cull-hiz`)** | `288` total instances (`11`-mip `R32_SFLOAT` Hi-Z `1280×720 → 1×1`) · **`103` frustum culled**, **`89` Hi-Z occluded**, **`96` surviving drawn** (`indirect_instance_count = 96`) |
| **Pixel-Exact Parity &amp; Timings** | **`SSIM = 1.000000`** vs unculled `288`-instance draw · **`0` differing pixels**, **`max_channel_diff = 0`**, **`0` depth inversions**, **`zero_visual_pop = true`** · **`613 µs` GPU** · `rows_lost = 0` (`progress/traces/m6-gpu-cull-hiz-hardware.json`) [10] |
| **8-Thread Guest Sync Stress (`al-hle`)** | **`4,800` concurrent handoffs** (`2,400` `SRWLock`/`SleepConditionVariableSRW` + `2,400` `WaitOnAddress`/`WakeByAddressAll` across `8` OS threads) · **`0` lost wakeups**, **`0` deadlocks**, bounded latency (`0.14 s` total suite), `rows_lost = 0` |
| **Workspace Verification** | `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `xtask policy`, `xtask devlog-check`, and `xtask build-site` all PASS (`0` external crates) |

---

## Entry #25 — 2026-12-16: Stage 7 (`M6`) Compute 16×16 Tiled 64-Light Culling, Bilateral SSAO & HLE Async Overlapped File I/O (Block R)

### Why Tiled Lighting, Contact Shadows & Overlapped Streaming Matter (In Plain English)
Modern scenes regularly scatter dozens of colored lamps and moving light sources across dark corridors and alleys. Testing every light on every pixel quickly multiplies into tens of millions of wasted shading calculations per frame, while background asset streaming stalls if every file read blocks the render or worker thread:

1. **Compute 16×16 Tiled 64-Light Culling + Edge-Preserving Bilateral SSAO (`crates/al-rhi/src/tiled_ssao.rs`):** Instead of looping over all **64 dynamic colored point lights** at every screen pixel, the GPU renders albedo, world normals, and `D32_SFLOAT` depth first, then divides the `1280×720` screen into an **`80×45` grid of `16×16` pixel tiles** (`3,600` tiles). Each tile's compute workgroup finds its tightest min/max depth slice using `Workgroup` shared memory atomics and culls all 64 lights down to only the nearby lights that actually touch that 3D depth volume — cutting average per-pixel light checks from **`64` down to `4.185` (`93.5%` reduction, `236` tiles culled to zero)**! In parallel, a 16-sample rotated hemisphere SSAO compute pass darkens room corners and pillar bases, and two separable edge-preserving bilateral blur passes smooth out sample noise **without bleeding dark halos across sharp pillar silhouettes (`0.0000` edge bleed, `2.59×` crevice contrast)**. A live final-pixel oracle confirms **`SSIM = 1.000000`** (`0` differing pixels, `0` `NaN`/`Inf` pixels) against an unculled 64-light reference.
2. **Thread-Pooled HLE Async Overlapped File I/O & IOCP (`crates/al-hle/src/async_io.rs`, `vfs.rs`, `resolver.rs`, `runtime.rs`):** Implements Windows overlapped streaming (`CreateIoCompletionPort`, `GetQueuedCompletionStatus`, `PostQueuedCompletionStatus`, `ReadFileOverlapped`/`ReadFileEx`, `CancelIoEx`, `GetOverlappedResult`) executed by pure-`std` background workers layered strictly inside our jailed `VirtualFileSystem` (zero host filesystem escapes). Closing a VFS handle automatically cleans up completed request records so 64 concurrent background reads complete with exact `SHA-256` data integrity and zero handle or thread leaks.

### 25.1 Multi-Pass Tiled Forward+/Deferred & Bilateral SSAO Pipeline (`--m6-tiled-ssao`)
- **Pass 1 (`1280×720` Multi-Corridor / Multi-Pillar G-Buffer + `D32_SFLOAT`):** Renders `g_albedo` (`RGBA8_UNORM`), `g_normal` (`RGBA16_SFLOAT`), and `g_depth` (`D32_SFLOAT`) across a rich multi-corridor colonnade with checkerboard floor, pedestals, overhead lintels, side alcoves, and center props.
- **Pass 2 (`80×45` Compute `16×16` Tiled Light Culling):** Uses `Workgroup` shared atomics (`OpAtomicUMin`, `OpAtomicUMax`, `OpAtomicOr`, `OpAtomicIAdd`) and top-level `OpControlBarrier` synchronization to reconstruct each tile's view-space AABB and cull **64 dynamic colored point lights** into per-tile light count & index buffers (`avg = 4.185`, `min = 0`, `max = 32`, `total_refs = 15,066`, `236` zero-light tiles).
- **Pass 3 (`16`-Sample SSAO + Separable H/V Bilateral Blur):** Computes depth-reconstructed hemisphere occlusion (`ssao_open = 0.9990`, `ssao_crevice = 0.3861`, **`2.59×` crevice contrast**) and filters horizontally then vertically with normal/depth edge weights (`edge_bleed_diff = 0.0000`).
- **Pass 4 (Tiled Shade Composite & Unculled Oracle Verification):** Shades every pixel strictly from its `16×16` tile list multiplied by bilateral SSAO (`1,957 µs` GPU across all `7` passes) and verifies bit-exact `SHA-256` parity (`SSIM = 1.000000`, `diff_pixels = 0`, `nan_inf_pixels = 0`, `depth_occlusion_inversions = 0`).

<svg viewBox="0 0 820 232" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stage 7 M6 Compute 16x16 Tiled 64-Light Culling, Bilateral SSAO and HLE Async Overlapped IO Architecture">
  <rect x="0" y="0" width="820" height="232" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="21" font-family="sans-serif" font-size="11.5" font-weight="700" fill="#0f172a">Stage 7 (M6): Compute 16x16 Tiled 64-Light Culling, Bilateral SSAO &amp; HLE Async Overlapped I/O</text>
  <rect x="16" y="34" width="184" height="114" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.2"/>
  <text x="108" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#1e3a8a">Pass 1: Corridor G-Buffer</text>
  <text x="108" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">1280x720 Multi-Pillar Scene</text>
  <text x="108" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">g_albedo (RGBA8_UNORM)</text>
  <text x="108" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">g_normal (RGBA16F)</text>
  <text x="108" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1d4ed8">g_depth (D32_SFLOAT)</text>
  <text x="108" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">Clear=1.0 · LESS Test</text>
  <rect x="212" y="34" width="184" height="114" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.2"/>
  <text x="304" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#7c2d12">Pass 2: 16x16 Light Cull</text>
  <text x="304" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">80x45 Compute Grid (3600)</text>
  <text x="304" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">LDS Min/Max Depth Atomics</text>
  <text x="304" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">64 Dynamic Colored Lights</text>
  <text x="304" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#c2410c">Avg 4.185 Lights / Tile</text>
  <text x="304" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">236 Empty Tiles Culled</text>
  <rect x="408" y="34" width="184" height="114" rx="5" fill="#fefce8" stroke="#ca8a04" stroke-width="1.2"/>
  <text x="500" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#713f12">Pass 3: SSAO + Bilateral</text>
  <text x="500" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">16-Tap Hemisphere SSAO</text>
  <text x="500" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">H + V Depth-Aware Blur</text>
  <text x="500" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">Open=0.999 · Crev=0.386</text>
  <text x="500" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#a16207">2.59x Crevice Contrast</text>
  <text x="500" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">0.0000 Edge Halo Bleed</text>
  <rect x="604" y="34" width="200" height="114" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.2"/>
  <text x="704" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#14532d">Pass 4: Shade + HLE IOCP</text>
  <text x="704" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">Tiled Index List x SSAO</text>
  <text x="704" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">vs Brute-Force 64-Light Ref</text>
  <text x="704" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">CreateIoCompletionPort</text>
  <text x="704" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">ReadFileOverlapped + Cancel</text>
  <text x="704" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">64 Concurrent SHA-256 PASS</text>
  <rect x="16" y="160" width="788" height="58" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="178" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#7f1d1d">Live RTX 4060 Ti Proof (--m6-tiled-ssao -&gt; progress/traces/m6-tiled-ssao-hardware.json)</text>
  <text x="410" y="195" text-anchor="middle" font-family="monospace" font-size="9" fill="#991b1b">SSIM = 1.000000 vs 64-light oracle | diff_pixels = 0 | nan_inf = 0 | inv = 0 | gpu_us = 1,957 us | fb_fnv1a_64 = 0x481c7dba9aa38b0e</text>
  <text x="410" y="208" text-anchor="middle" font-family="monospace" font-size="9" fill="#991b1b">HLE Async I/O: 64 parallel VFS overlapped reads verified exact SHA-256 | CancelIoEx + CloseHandle reap 0 leaked handles | rows_lost = 0</text>
</svg>

### 25.2 Live Verification Results (`RTX 4060 Ti`, Vulkan `1.4.357` & HLE Async Overlapped I/O)

| Verification Check / Metric | Observed Result (`RTX 4060 Ti` / `i7-13700F`) |
| :--- | :--- |
| **Compute `16×16` Tiled `64`-Light Culling (`--m6-tiled-ssao`)** | `80×45` grid (`3,600` tiles) · **`64` dynamic point lights → `4.185` avg lights/tile** (`min = 0`, `max = 32`, `236` zero-light tiles, `15,066` total refs, `93.5%` light work skipped) |
| **Depth-Aware SSAO + Bilateral Blur** | `ssao_open = 0.9990`, `ssao_crevice = 0.3861` (**`2.59×` crevice contrast**) · **`0.0000` edge bleed** across foreground silhouette discontinuities |
| **Pixel-Exact Oracle &amp; Render Integrity** | **`SSIM = 1.000000`** (`0` differing pixels, `max_channel_diff = 0`, bit-exact `SHA-256`, **`0` `NaN`/`Inf` pixels**, **`0` depth inversions**) · **`1,957 µs` GPU** (`7` passes) · `rows_lost = 0` (`progress/traces/m6-tiled-ssao-hardware.json`) [10] |
| **HLE Async Overlapped I/O &amp; IOCP (`al-hle`)** | **`64` concurrent overlapped reads** over jailed `VfsRouter` (`CreateIoCompletionPort`, `GetQueuedCompletionStatus`, `ReadFileOverlapped`, `CancelIoEx`, `GetOverlappedResult`) · exact `SHA-256` per read, **`0` leaked handles/threads**, `58/58` lib tests PASS (`rows_lost = 0`) |
| **Workspace Verification** | `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `xtask policy`, `xtask devlog-check`, and `xtask build-site` all PASS (`0` external crates) |

---

## Entry #26 — 2026-12-16: Stage 7 (`M6`) Compute Skeletal Skinning, GPU Particle Physics & Indirect Draw + HLE TLS/FLS & Waitable Timers (Block S)

### Why Compute Skinning, GPU Particle Compaction & TLS/FLS Timers Matter (In Plain English)
Real-time 3D characters bend smoothly using bone weights instead of rigid blocks, while thousands of sparks and debris particles should update and cull themselves on the GPU without the CPU ever reading or sorting a single particle per frame:

1. **Compute Skeletal Skinning (`crates/al-rhi/src/skinning_particles.rs`):** Instead of transforming thousands of character vertices on the CPU every frame, a Vulkan compute shader reads a `16`-bone skeleton matrix palette and blends `4` bone weights per vertex across **`2,688` articulated vertices** and **`30` animated frames** into a dynamic output vertex buffer bound directly to Pass 3 graphics. Verified against a CPU matrix-palette oracle across all 30 frames: **`max_pos_error = 0.00000036`**, **`max_normal_error = 0.00000018`**, **`0` out-of-bounds bone indices**, and **`0` NaN/Inf** values.
2. **GPU Particle Physics, Ping-Pong Simulation & `vkCmdDrawIndirect`:** A second compute pass simulates **`4,096` 3D physics particles** (gravity, floor bounce at `y = 0.04` with `0.68` restitution, lifetime decay, and deterministic respawn from the character's moving left/right hand emitters) in ping-pong storage buffers, atomically compacting only the **`3,520` live particles** and writing `VkDrawIndirectCommand` (`vertexCount = 6`, `instanceCount = 3520`) directly on the GPU for `vkCmdDrawIndirect` — achieving **`SSIM = 0.999999`** against a CPU-skinned & CPU-simulated reference render at **`2,492 µs` total GPU time**.
3. **Guest TLS/FLS with Fiber Destructors & High-Resolution Waitable Timers (`crates/al-hle/src/threading.rs`):** Implements exact **`1,088`-slot** Windows x64 `TlsAlloc`/`TlsFree`/`TlsGetValue`/`TlsSetValue`, **`4,096`-slot** `FlsAlloc`/`FlsFree`/`FlsGetValue`/`FlsSetValue` invoking fiber destructors on both `FlsFree` and thread exit (`100%` destructor invocation and `0` cross-thread leaks in an 8-thread stress test), plus `CreateWaitableTimerExW`/`SetWaitableTimer`/`CancelWaitableTimer` driven by a shared min-heap scheduler thread supporting relative 100-ns intervals, absolute `FILETIME` deadlines, and periodic re-arming.

### 26.1 Multi-Pass Skinning + GPU Particle Indirect Pipeline (`--m6-skinning-particles`)
- **Pass 1 (Compute Skeletal Skinning):** Dispatches `(2688 + 63) / 64 = 42` workgroups transforming rest-pose positions and normals with 4-bone weighted matrix palettes across `30` frames (`max_pos_error = 0.00000036 < 1e-4`, `max_normal_error = 0.00000018 < 1e-4`, `0` OOB bone indices).
- **Pass 2 (Reset + Ping-Pong Particle Sim + Atomic Compaction):** Resets `VkDrawIndirectCommand`, advances `4,096` particles (`648` floor bounces, `1,886` hand-emitter respawns), and atomically compacts `3,520` live particles (`particle_max_pos_error = 0.00000358`) into `compacted_particles[]` and `VkDrawIndirectCommand.instanceCount`.
- **Pass 3 (`1280×720` Lit Scene + `vkCmdDrawIndirect` Parity):** Renders the lit checkerboard stage floor, live GPU-skinned figure (`4,992` triangles), and indirect particle spheres with `D32_SFLOAT` depth testing (`SSIM = 0.999999` vs CPU reference, `0` NaN/Inf, `0` depth inversions, `2,492 µs` GPU).

<svg viewBox="0 0 820 232" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stage 7 M6 Compute Skeletal Skinning, GPU Particle Indirect Draw and HLE TLS FLS Waitable Timers">
  <rect x="0" y="0" width="820" height="232" rx="8" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="18" y="21" font-family="sans-serif" font-size="11.5" font-weight="700" fill="#0f172a">Stage 7 (M6): Compute 16-Bone Skinning, 4,096-Particle Indirect Draw &amp; HLE TLS/FLS + Timers</text>
  <rect x="16" y="34" width="184" height="114" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.2"/>
  <text x="108" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#1e3a8a">Pass 1: Compute Skinning</text>
  <text x="108" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">16 Bones · 4 Weights/Vert</text>
  <text x="108" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">2,688 Verts x 30 Frames</text>
  <text x="108" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1e40af">Pos Err: 0.00000036</text>
  <text x="108" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#1d4ed8">Nrm Err: 0.00000018</text>
  <text x="108" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">0 OOB Bones · 0 NaN/Inf</text>
  <rect x="212" y="34" width="184" height="114" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1.2"/>
  <text x="304" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#7c2d12">Pass 2: Ping-Pong Sim</text>
  <text x="304" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">4,096 Physics Particles</text>
  <text x="304" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">Gravity + 0.68x Bounce</text>
  <text x="304" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#9a3412">Atomic Compact -> 3,520</text>
  <text x="304" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#c2410c">VkDrawIndirectCommand</text>
  <text x="304" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">648 Bounces · 1,886 Respawn</text>
  <rect x="408" y="34" width="184" height="114" rx="5" fill="#fefce8" stroke="#ca8a04" stroke-width="1.2"/>
  <text x="500" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#713f12">Pass 3: Lit Indirect</text>
  <text x="500" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">1280x720 RGBA8 + D32</text>
  <text x="500" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">Skinned VB + Stage Floor</text>
  <text x="500" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#854d0e">vkCmdDrawIndirect (6:3520)</text>
  <text x="500" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#a16207">SSIM = 0.999999 vs CPU Ref</text>
  <text x="500" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">2,492 us GPU · 0 Inv</text>
  <rect x="604" y="34" width="200" height="114" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.2"/>
  <text x="704" y="50" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#14532d">HLE TLS/FLS &amp; Timers</text>
  <text x="704" y="67" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">1,088-Slot Win64 TLS</text>
  <text x="704" y="81" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">4,096-Slot FLS Destructors</text>
  <text x="704" y="95" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#166534">CreateWaitableTimerExW</text>
  <text x="704" y="109" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">Set / Cancel / Periodic</text>
  <text x="704" y="124" text-anchor="middle" font-family="monospace" font-size="8.4" fill="#15803d">8-Thread 100% Dtor PASS</text>
  <rect x="16" y="160" width="788" height="58" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="178" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="700" fill="#7f1d1d">Live RTX 4060 Ti Proof (--m6-skinning-particles -&gt; progress/traces/m6-skinning-particles-hardware.json)</text>
  <text x="410" y="195" text-anchor="middle" font-family="monospace" font-size="9" fill="#991b1b">SSIM = 0.999999 vs CPU oracle | pos_err = 3.6e-7 | nrm_err = 1.8e-7 | live = 3,520/4,096 | gpu = 2,492 us | fnv1a = 0x01d3117ee6ec7f3b</text>
  <text x="410" y="208" text-anchor="middle" font-family="monospace" font-size="9" fill="#991b1b">HLE TLS/FLS &amp; Timers: 1,088 TLS slots + 8-thread FLS exit destructors (128/128) + WaitableTimer heap PASS | rows_lost = 0</text>
</svg>

### 26.2 Live Verification Results (`RTX 4060 Ti`, Vulkan `1.4.357` & HLE TLS/FLS + Waitable Timers)

| Verification Check / Metric | Observed Result (`RTX 4060 Ti` / `i7-13700F`) |
| :--- | :--- |
| **Compute Skeletal Skinning (`--m6-skinning-particles`)** | `16` bones · `4` bone weights/vertex · `2,688` vertices (`4,992` triangles) × `30` frames · **`max_pos_error = 0.00000036`**, **`max_normal_error = 0.00000018`**, **`0` OOB bone indices**, **`0` NaN/Inf** |
| **GPU Particle Physics &amp; `vkCmdDrawIndirect`** | `4,096` ping-pong particles → **`3,520` live compacted** (`VkDrawIndirectCommand = {6, 3520}` GPU-written) · **`648` floor bounces**, **`1,886` respawns**, `particle_max_pos_error = 0.00000358` |
| **1280×720 Lit Render Parity &amp; Timings** | **`SSIM = 0.999999`** vs CPU-skinned &amp; CPU-particle reference (`93` diff px, **`0` NaN/Inf**, **`0` depth inversions**) · **`2,492 µs` GPU** · `rows_lost = 0` (`progress/traces/m6-skinning-particles-hardware.json`) [10] |
| **HLE TLS/FLS &amp; Waitable Timers (`al-hle`)** | **`1,088`-slot** TLS + **`4,096`-slot** FLS destructors (`128/128` exit callbacks across `8` threads, **`0` leaks**) + `CreateWaitableTimerExW`/`SetWaitableTimer`/`CancelWaitableTimer` · `63/63` lib tests PASS (`rows_lost = 0`) |
| **Workspace Verification** | `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `xtask policy`, `xtask devlog-check`, and `xtask build-site` all PASS (`0` external crates) |

---

## Entry #27 — 2026-12-16: Stage 7 (`M6`) Capstone — 16-Frame Halton TAA + Cubemap IBL Reflections (`--m6-taa-ibl`), HLE Vectored Exception Handling & Completing Stage 7 -> Activating Stage 8 (`M7`) (Block T)

### Why We Built This
Even crisp shadows, SSAO, and skinned meshes suffer from distracting edge shimmer on diagonal silhouettes and overly flat diffuse surfaces without temporal smoothing and environment reflections. At the same time, real Win64 binaries depend on **Vectored Exception Handling (`VEH`)** and one-shot `PAGE_GUARD` faults to catch and recover from lazy allocations or probe memory safely. Landing both pillars completes every Stage 7 (`M6`) graphics, runtime, and stability gate on live RTX 4060 Ti (plus community AMD RX 6600, RTX 4070, RTX 3060, and RTX 5090 rigs) and opens **Stage 8 (`M7`: Full Graphics, Audio & Stability Fixes)**.

### 27.1 Multi-Frame Halton TAA (`RG16F` Motion Vectors + `3×3` YCoCg Clamping) & Procedural Cubemap IBL (`crates/al-rhi/src/taa_ibl.rs`)

1. **5-Mip `64×64×6` Procedural Cubemap (`VK_IMAGE_VIEW_TYPE_CUBE`, `RGBA16F`):**
   - Synthesizes a procedural warm sunset sky dome (zenith indigo, golden horizon haze, sun disc + halo, and cool ground bounce) across all 6 cubemap faces and 5 box-filtered mip levels (`mip0` `64×64` down to `mip4` `4×4`) for roughness-driven pre-filtered specular IBL.
2. **Pass 1A/1B — Skybox Dome, Reflective Metallic PBR Scene & Exact `RG16F` Screen-Space Motion Vectors (`1280×720`, 16 Halton Frames):**
   - Sub-pixel jitter follows a deterministic base-(2, 3) Halton sequence centered in `[-0.5, +0.5)` pixels across `16` animated frames.
   - Pass 1A draws the analytical skybox dome (`vel = 0`), and Pass 1B renders static reflective checkerboard + diagonal lattice struts alongside a rotating reflective chrome/gold/cobalt octahedron centerpiece (`centerpiece_model_matrix(f)`), sampling the mipmapped `IBL` cubemap via `OpImageSampleExplicitLod` and writing exact per-pixel screen-space velocity `(curr_ndc - prev_ndc) * 0.5` into `RG16F`.
3. **Pass 2 — Compute TAA Resolve (`16×16` Workgroups, YCoCg Variance/AABB Clamp & Ping-Pong History):**
   - Reprojects `prev_uv = uv - vel`, bilinearly samples the prior `RGBA16F` history buffer, converts to YCoCg luminance-chroma space, clamps to the `3×3` current-frame variance/AABB min-max box, detects disocclusion rims (`self_still && nb_moving || cdist > 0.14`) to flush stale foreground history cleanly, swaps `hist_a` ↔ `hist_b`, and applies ACES Filmic + sRGB tone mapping into `out_ldr`.
   - Verified against both an un-jittered single-frame baseline and a GPU-rendered `4×` RGSS supersampled reference (`al-gpu-probe --m6-taa-ibl`).

### 27.2 Thread-Safe HLE Vectored Exception Handling (`VEH`) & `PAGE_GUARD` Recovery (`crates/al-hle/src/veh.rs`, `vmem.rs`)

- **Ordered Handler Chain (`AddVectoredExceptionHandler` / `RemoveVectoredExceptionHandler`):** Registered under a dedicated `RwLock` with `first != 0` prepend (stacking at the head) and `first == 0` append semantics plus deterministic handle teardown.
- **Fault Dispatch & Guard Recovery (`RaiseException`, `PAGE_GUARD` / `EXCEPTION_ACCESS_VIOLATION`):** Added `PAGE_GUARD` (`0x100`) one-shot trapping and structured `GuestMemoryFault` reporting to `vmem.rs`. When a guest read or write hits a guard page, `VehManager` clears the one-shot guard flag after dispatching registered `VEH` handlers; if a handler returns `EXCEPTION_CONTINUE_EXECUTION`, the memory access completes transparently without panicking. Nested exceptions enforce `MAX_NESTED_EXCEPTION_DEPTH = 16`, and `EXCEPTION_NONCONTINUABLE` raises reject continuation safely.

<svg viewBox="0 0 820 220" width="820" height="220" xmlns="http://www.w3.org/2000/svg" style="max-width:100%;height:auto;border:1px solid #cbd5e1;border-radius:8px;background:#f8fafc;">
  <text x="410" y="24" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#0f172a">Entry #27: 16-Frame Halton TAA + Cubemap IBL Pipeline &amp; HLE VEH Dispatch (M6 Complete -&gt; M7 Active)</text>
  <rect x="20" y="46" width="175" height="92" rx="6" fill="#fff7ed" stroke="#ea580c" stroke-width="1.5"/>
  <text x="107" y="66" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#9a3412">5-Mip IBL Cubemap</text>
  <text x="107" y="84" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#7c2d12">64x64x6 RGBA16F (5 mips)</text>
  <text x="107" y="100" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">Sunset dome + roughness</text>
  <text x="107" y="114" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">specular reflections</text>
  <text x="107" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#9a3412">sky=1.591 spec=0.222</text>

  <line x1="195" y1="92" x2="225" y2="92" stroke="#475569" stroke-width="1.8"/>
  <polygon points="225,92 218,88 218,96" fill="#475569"/>

  <rect x="225" y="46" width="185" height="92" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="317" y="66" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#1e40af">Pass 1: PBR + Motion</text>
  <text x="317" y="84" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1d4ed8">16x Halton (b2,b3) jitter</text>
  <text x="317" y="100" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">472 tris + lattice + centerpiece</text>
  <text x="317" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">RG16F: 57,170 moving px</text>
  <text x="317" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">max speed = 7.42 px</text>

  <line x1="410" y1="92" x2="440" y2="92" stroke="#475569" stroke-width="1.8"/>
  <polygon points="440,92 433,88 433,96" fill="#475569"/>

  <rect x="440" y="46" width="185" height="92" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
  <text x="532" y="66" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#065f46">Pass 2: TAA Resolve</text>
  <text x="532" y="84" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#047857">3x3 YCoCg variance clamp</text>
  <text x="532" y="100" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">Disocclusion rim flush +</text>
  <text x="532" y="114" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">ping-pong hist + ACES</text>
  <text x="532" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#065f46">edge var -38.12% | 0 ghosts</text>

  <line x1="625" y1="92" x2="655" y2="92" stroke="#475569" stroke-width="1.8"/>
  <polygon points="655,92 648,88 648,96" fill="#475569"/>

  <rect x="655" y="46" width="145" height="92" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="727" y="66" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#5b21b6">4xSSAA Oracle</text>
  <text x="727" y="86" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#6d28d9">SSIM = 0.995364</text>
  <text x="727" y="102" text-anchor="middle" font-family="monospace" font-size="9" fill="#475569">(aliased 0.984308)</text>
  <text x="727" y="118" text-anchor="middle" font-family="monospace" font-size="9" fill="#5b21b6">0 NaN/Inf | 0 inv</text>
  <text x="727" y="131" text-anchor="middle" font-family="monospace" font-size="9" fill="#5b21b6">3,135 us GPU</text>

  <rect x="20" y="154" width="780" height="48" rx="6" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="174" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#991b1b">HLE VEH &amp; Stage Transition: Add/RemoveVectoredExceptionHandler + RaiseException + PAGE_GUARD (69/69 lib tests)</text>
  <text x="410" y="191" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#7f1d1d">M6 (Stage 7) = PASS (7 of 10 stages complete!)  -&gt;  M7 (Stage 8: Full Graphics, Audio &amp; Stability Fixes) = ACTIVE</text>
</svg>

### 27.3 Live Verification Results (`RTX 4060 Ti`, Vulkan `1.4.357` & HLE VEH)

| Verification Check / Metric | Observed Result (`RTX 4060 Ti` / `i7-13700F`) |
| :--- | :--- |
| **Procedural IBL Cubemap &amp; Scene (`--m6-taa-ibl`)** | `64×64×6` `RGBA16F` (`5` mip levels) · `1280×720` (`472` triangles, `16` Halton jittered frames) · `sky_luma = 1.591`, `spec_luma = 0.222` |
| **TAA Edge Aliasing &amp; Motion Vectors** | Edge variance **`2,161.42 → 1,337.52` (`-38.12%` aliasing reduction)** · **`57,170` non-zero `RG16F` motion pixels** (`max = 7.42 px`) |
| **Anti-Ghosting &amp; `4×SSAA` Parity** | **`0` disoccluded wake ghost pixels** (`wake_max_ch = 2`) · **`SSIM = 0.995364`** vs GPU `4×SSAA` (`aliased = 0.984308`) · **`0` NaN/Inf**, **`0` inversions** · **`3,135 µs` GPU** (`progress/traces/m6-taa-ibl-hardware.json`) [10] |
| **HLE Vectored Exception Handling (`al-hle`)** | `AddVectoredExceptionHandler` (`first`/`last`), `RemoveVectoredExceptionHandler`, `RaiseException` (`EXCEPTION_NONCONTINUABLE`), `MAX_NESTED_EXCEPTION_DEPTH = 16`, `PAGE_GUARD` one-shot recovery &amp; 8-thread stress · **`69/69` lib tests + `al-runtime` PASS** |
| **Milestones &amp; Workspace Verification** | **Stage 7 (`M6`) marked `pass` (`7 of 10` stages done!) -> Stage 8 (`M7`) marked `in_progress`** · `cargo fmt --check`, `clippy -D warnings`, `cargo test --workspace`, `xtask policy`, `devlog-check`, and `build-site` all PASS (`0` external crates) |

---

## Entry #28 — 2026-12-16: Stage 8 (`M7`) Kickoff — Volumetric Fog &amp; Light-Shaft Raymarching + Wet-Floor SSR (`--m7-volumetric-ssr`) and 3D Spatialized Positional Audio (`Doppler` + `Schroeder Reverb`) (Block U)

### Why We Built This
Opening **Stage 8 (`M7`: Full Graphics, Audio &amp; Stability Fixes)** means pushing beyond solid geometry and crisp anti-aliased silhouettes into full atmospheric mood and three-dimensional soundscapes. Real scenes need sun and spotlight beams slicing cleanly through dusty air around shadow-casting pillars, wet stone floors reflecting nearby glowing geometry in real time, and stereo sound that tells you immediately whether a source is moving past your left ear or echoing across a hall.

### 28.1 Volumetric Light-Shaft Fog &amp; Compute View-Space SSR (`crates/al-rhi/src/volumetric_ssr.rs`)

1. **Pass 1 — Reflective Wet Puddle Floor &amp; Emissive Monolith G-Buffer (`1280×720`, `720` triangles):**
   - Renders a dark tiled stone arena (`y = 0`) with smooth wet puddles (`roughness ≈ 0.08`) fading into drier textured slate (`roughness ≈ 0.55`), four glowing emissive pillars (Cyan, Amber, Coral, and Electric Blue), and shadow-casting arch blocks into **three hardware targets**: `RGBA16F` linear lit color, `RGBA16F` packed world normal + roughness, and `D32_SFLOAT` hardware depth.
2. **Pass 2 — Compute View-Space Screen-Space Reflections (`16×16` Workgroups, `64` March Steps):**
   - Reconstructs view-space positions and reflected rays `R = reflect(V, N)` for glossy floor pixels, marches `64` adaptive depth-comparison steps against the `D32_SFLOAT` depth buffer with Fresnel modulation and roughness fade, and writes crisp colored reflections of the glowing pillars onto wet puddle regions.
3. **Pass 3 — `32`-Step Volumetric Fog, Henyey-Greenstein Light Shafts &amp; ACES Composite:**
   - Marches `32` exponential height-fog intervals from the camera along each pixel ray, evaluates analytical AABB shadow blockers against diagonal directional + spotlight shafts, applies a **Henyey-Greenstein (`g = 0.62`)** forward-scattering phase function so beams brighten when looking toward the light source, blends SSR + in-scattered radiance, and finishes with ACES Filmic + sRGB tone mapping (`--m7-volumetric-ssr`).

<svg viewBox="0 0 820 220" width="820" height="220" xmlns="http://www.w3.org/2000/svg" style="max-width:100%;height:auto;border:1px solid #cbd5e1;border-radius:8px;background:#f8fafc;">
  <text x="410" y="24" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#0f172a">Entry #28: Stage 8 (M7) Kickoff — 3-Pass Volumetric Light-Shaft Fog + Wet-Floor SSR &amp; 3D Spatial Audio</text>
  <rect x="20" y="44" width="175" height="94" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="107" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#1e40af">Pass 1: Scene + G-Buffer</text>
  <text x="107" y="82" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1d4ed8">1280x720 (720 tris)</text>
  <text x="107" y="98" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">RGBA16F Lit Color</text>
  <text x="107" y="113" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">RGBA16F Normal + Rough</text>
  <text x="107" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">D32_SFLOAT Depth</text>

  <line x1="195" y1="91" x2="225" y2="91" stroke="#475569" stroke-width="1.8"/>
  <polygon points="225,91 218,87 218,95" fill="#475569"/>

  <rect x="225" y="44" width="185" height="94" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
  <text x="317" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#155e75">Pass 2: Compute SSR</text>
  <text x="317" y="82" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#0e7490">64-step view-space march</text>
  <text x="317" y="98" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">Fresnel + puddle fade</text>
  <text x="317" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#155e75">105,947 hit px (exact!)</text>
  <text x="317" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#155e75">mean SSR luma = 0.2516</text>

  <line x1="410" y1="91" x2="440" y2="91" stroke="#475569" stroke-width="1.8"/>
  <polygon points="440,91 433,87 433,95" fill="#475569"/>

  <rect x="440" y="44" width="185" height="94" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="532" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#92400e">Pass 3: Vol Fog + ACES</text>
  <text x="532" y="82" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#b45309">32 height-fog steps</text>
  <text x="532" y="98" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">Henyey-Greenstein shafts</text>
  <text x="532" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#92400e">2.0009x shaft contrast</text>
  <text x="532" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#92400e">peak HDR = 2.7876</text>

  <line x1="625" y1="91" x2="655" y2="91" stroke="#475569" stroke-width="1.8"/>
  <polygon points="655,91 648,87 648,95" fill="#475569"/>

  <rect x="655" y="44" width="145" height="94" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
  <text x="727" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#065f46">CPU Oracle Gate</text>
  <text x="727" y="84" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#047857">SSIM = 0.999825</text>
  <text x="727" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#475569">10/12 merged barriers</text>
  <text x="727" y="116" text-anchor="middle" font-family="monospace" font-size="9" fill="#065f46">0 NaN/Inf | 0 inv</text>
  <text x="727" y="130" text-anchor="middle" font-family="monospace" font-size="9" fill="#065f46">4,574 us GPU</text>

  <rect x="20" y="154" width="780" height="48" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2"/>
  <text x="410" y="174" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#5b21b6">3D Spatial Audio (48 kHz): Azimuth/ITD Panning (&gt;12 dB) + Rolloff + Doppler (&lt;1%) + 4-Comb/2-Allpass Schroeder Reverb</text>
  <text x="410" y="191" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#6d28d9">Feeds 0.85 C1 soft-clipping limiter | 48,000-frame (1s) 8-emitter stress test: 0 underruns, 0 NaN/Inf, peak &lt;= 1.0 (5/5 PASS)</text>
</svg>

### 28.2 3D Spatialized Positional Audio Engine (`crates/al-hle/src/spatial_audio.rs`)

- **3D Listener &amp; Inverse-Distance Attenuation (`AudioListener3D` / `SpatialEmitterDesc`):** Computes world-to-listener basis projection (`right`, `up`, `forward`), clamped inverse-distance gain `ref_dist / (ref_dist + rolloff * (d - ref_dist))`, and smooth distance damping so distant emitters settle naturally without hard pop thresholds.
- **Azimuth ILD + Interaural Time Delay (`ITD`) &amp; Doppler Pitch Shift:** Combines directional cosine loudness panning with physical speed-of-sound (`343 m/s`) sub-sample interaural delay between left and right ears, plus relative-velocity Doppler resampling `(c + v_listener) / (c - v_source)` clamped safely against Mach singularity.
- **Schroeder Room Reverb Send &amp; `0.85` C1 Soft-Clipping Master:** Routes wet send energy through **4 parallel feedback comb filters** and **2 series allpass diffusers** tuned for crisp, metallic-free spatial decay before summing with dry spatial channels into our `0.85`-knee C1 soft-clipping limiter.

### 28.3 Live Verification Results (`RTX 4060 Ti`, Vulkan `1.4.357` &amp; `SpatialAudioEngine`)

| Verification Check / Metric | Observed Result (`RTX 4060 Ti` / `i7-13700F`) |
| :--- | :--- |
| **Scene &amp; G-Buffer (`--m7-volumetric-ssr`)** | `1280×720` (`720` tris) · `RGBA16F` Color + `RGBA16F` Normal/Roughness + `D32_SFLOAT` Depth · `3` passes (`10/12` coalesced barriers) |
| **Screen-Space Reflections (`64` Steps)** | **`105,947` reflected floor pixels** (`== 105,947` CPU oracle exact match!) · mean reflected luma **`0.2516`** across wet puddle regions |
| **Volumetric Light-Shaft Fog (`32` Steps)** | Lit beam luma `0.1144` vs shadowed region `0.0572` = **`2.0009×` measurable light-shaft contrast** · peak HDR luma **`2.7876`** |
| **CPU Oracle Parity &amp; Numerical Safety** | **`SSIM = 0.999825`** (`max_ch = 22`) · **`0` NaN/Inf**, **`0` depth inversions** · **`4,574 µs` GPU** (`progress/traces/m7-volumetric-ssr-hardware.json`) [10] |
| **3D Spatialized Audio (`al-hle::spatial_audio`)** | Off-axis L/R separation **`&gt; 12 dB`**, inverse-distance curve verified, Doppler pitch error **`&lt; 1%`**, Schroeder comb+allpass decay verified, `48,000`-frame `8`-emitter stress: **`0` underruns**, **`0` NaN/Inf**, peak **`≤ 1.0`** (**`5/5` tests PASS**) |

---

## Entry #29 — Stage 8 (M7): Hardware Ray-Traced Shadows &amp; Off-Screen Reflections (`VK_KHR_ray_query`) + Extended RDNA2 Graphics Shader ISA (Dec 16, 2026)

> **What We Built in Plain English:** Screen-space reflections (like Entry #28's puddle SSR) work great for objects already sitting inside the camera frame, but a puddle or chrome wall can never reflect an overhead arch located *behind* the camera unless the GPU actually traces rays through 3D space. In Entry #29, we built a real Vulkan hardware ray-tracing scene (`--m7-rt-hybrid`) on our RTX 4060 Ti with a mirror floor, tilted chrome monolith, colored pillars, floating crystals, an overhead beam casting sharp ray-traced sun shadows, and an off-screen overhead arch placed behind the viewer (`z = +7.2`). Our GPU trace hits `15,143` mirror reflection pixels of that unseen arch (`0` primary pixels!) and matches our CPU reference raytracer at `SSIM = 0.999950` in `759 µs`. Alongside that, we added full SPIR-V lowering and live RTX 4060 Ti verification for eight high-frequency RDNA2 graphics shader instructions—depth-compare shadow sampling, 4-tap texture gathers, bitfield insert/extract, and IEEE-754 mantissa/exponent ops (`0` mismatches across `64` lanes).

### 29.1 Hardware Ray-Traced Shadows &amp; 1-Bounce Reflections Hybrid PBR (`crates/al-rhi/src/rt_hybrid.rs`)

- **Multi-BLAS / Multi-Instance Vulkan TLAS (`VK_KHR_acceleration_structure`):** Builds `4` distinct bottom-level acceleration structures (`BLAS` for the mirror floor, box monolith/pillars/beam, icosahedron, and multi-segment overhead arch) instanced `10` times inside a top-level acceleration structure (`TLAS`, `222` triangles total): a mirror-finish dark slate floor (`roughness = 0.03`, `metallic = 0.88`), a tilted central chrome monolith (`-7°` X pitch, `metallic = 0.97`), crimson/amber/cobalt/emerald corner pillars, two rotated floating icosahedra, an overhead sun-occluder cross-beam, and the **off-screen warm-cream overhead arch (`instanceCustomIndex = 9`)** positioned behind and above the camera (`z = +7.2`, camera at `z = +4.8`).
- **3-Pass Hybrid Raster G-Buffer + `VK_KHR_ray_query` Compute (`1280×720`):**
  1. **Pass 1 (`RenderGraph` Graphics G-Buffer):** Rasterizes primary surfaces into `g_normal_id` (`RGBA16F` world normal + surface metadata) and `g_world_pos` (`RGBA32F` world position + roughness/metallic) backed by `D32_SFLOAT` depth (`0` depth inversions).
  2. **Pass 2 (`VK_KHR_ray_query` Compute Trace &amp; PBR Shade):** Uses inline `OpRayQueryInitializeKHR` against the GPU `TLAS` to shoot:
     - **Primary sun shadow rays** toward the normalized sun direction (yielding **`67,279` shadowed pixels** matching our CPU oracle `67,279` with **`1.41×`** lit/shadowed contrast);
     - **1-bounce hardware reflection rays** plus **secondary reflection shadow rays** off the mirror floor and tilted chrome monolith (**`167,811` reflection hits** vs `167,812` CPU oracle, capturing **`15,143` off-screen overhead arch reflection pixels** even though the arch occupies **`0` primary screen pixels**).
  3. **Pass 3 (Linear Readback &amp; CPU Analytical Raytracer Oracle Audit):** Verifies `RenderGraph` barrier coalescing (`7/7` barriers across `3` passes), **`0` NaN/Inf** pixels via SPIR-V `OpIsNan`/`OpIsInf` telemetry guards, and exact analytical raytracer parity (**`SSIM = 0.999950`**, **`759 µs` GPU**, `progress/traces/m7-rt-hybrid-hardware.json`).

<svg viewBox="0 0 820 218" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Entry 29 M7 Hybrid Ray-Traced Shadows and Off-Screen Reflections Pipeline">
  <rect x="0" y="0" width="820" height="218" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="24" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#0f172a">Entry #29 — M7 Hybrid PBR Pipeline: Raster G-Buffer + VK_KHR_ray_query Shadows &amp; Off-Screen Reflections</text>

  <rect x="20" y="44" width="175" height="94" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="107" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#1e3a8a">Pass 1: G-Buffer + TLAS</text>
  <text x="107" y="82" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1d4ed8">4 BLAS · 10 TLAS inst</text>
  <text x="107" y="98" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">RGBA16F Normal/WorldPos</text>
  <text x="107" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">D32_SFLOAT · 0 inv</text>
  <text x="107" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">Arch #9 off-screen z=+7.2</text>

  <line x1="195" y1="91" x2="225" y2="91" stroke="#475569" stroke-width="1.8"/>
  <polygon points="225,91 218,87 218,95" fill="#475569"/>

  <rect x="225" y="44" width="190" height="94" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
  <text x="320" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#155e75">Pass 2a: RT Sun Shadows</text>
  <text x="320" y="82" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#0e7490">OpRayQueryInitializeKHR</text>
  <text x="320" y="98" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">Pergola cross-beam occluder</text>
  <text x="320" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#155e75">67,279 px == 67,279 oracle</text>
  <text x="320" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#155e75">1.41x shadow contrast</text>

  <line x1="415" y1="91" x2="445" y2="91" stroke="#475569" stroke-width="1.8"/>
  <polygon points="445,91 438,87 438,95" fill="#475569"/>

  <rect x="445" y="44" width="195" height="94" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="542" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#92400e">Pass 2b: 1-Bounce RT Refl</text>
  <text x="542" y="82" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#b45309">167,811 hit px (Floor+Mirror)</text>
  <text x="542" y="98" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">Chrome monolith sees behind cam</text>
  <text x="542" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#92400e">Arch #9: 15,143 refl hits</text>
  <text x="542" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#92400e">0 primary px (beyond SSR!)</text>

  <line x1="640" y1="91" x2="665" y2="91" stroke="#475569" stroke-width="1.8"/>
  <polygon points="665,91 658,87 658,95" fill="#475569"/>

  <rect x="665" y="44" width="135" height="94" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
  <text x="732" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#065f46">CPU Oracle Gate</text>
  <text x="732" y="84" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#047857">SSIM = 0.999950</text>
  <text x="732" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#475569">7/7 merged barriers</text>
  <text x="732" y="116" text-anchor="middle" font-family="monospace" font-size="9" fill="#065f46">0 NaN/Inf | 0 inv</text>
  <text x="732" y="130" text-anchor="middle" font-family="monospace" font-size="9" fill="#065f46">759 us GPU</text>

  <rect x="20" y="154" width="780" height="48" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2"/>
  <text x="410" y="174" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#5b21b6">Extended RDNA2 Graphics ISA: image_sample_c/lz (Dref) + image_gather4 + v_bfe_u32/i32 + v_bfi_b32 + v_frexp_mant_f32 + v_ldexp_f32</text>
  <text x="410" y="191" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#6d28d9">SPIR-V 1.5 Khronos-audited | 42/42 al-shader tests | RTX 4060 Ti 64-lane compute + fragment Dref parity: 0 mismatches, max_diff=0.000000</text>
</svg>

### 29.2 Extended RDNA2 Graphics Shader ISA Coverage (`crates/al-shader`)

- **Hardware Shadow-Map Depth-Compare &amp; 4-Tap Texture Gather:** Added RDNA2 `MIMG` decode/encode, IR lifting (`BindingKind::SampledDepthImage2d`, `IrOp::SampleTexture2dDref`, `IrOp::GatherTexture2d`), SPIR-V 1.5 emission (`OpImageSampleDrefImplicitLod` `89` in fragment shaders, `OpImageSampleDrefExplicitLod` `90`, `OpImageGather` `96` with `OpTypeImage` `Depth=1`), and Khronos Unified Specification validation for `image_sample_c` (`0x28`), `image_sample_c_lz` (`0x2F`), and `image_gather4` (`0x40`).
- **Bitfield Extraction/Insert &amp; IEEE-754 Mantissa/Exponent Scaling:** Added `VOP3` / `VOP1` decode/encode, IR lifting, and SPIR-V 1.5 emission for `v_bfe_u32` (`OpBitFieldUExtract` `203`), `v_bfe_i32` (`OpBitFieldSExtract` `202`), `v_bfi_b32` (`(mask &amp; ins) | (~mask &amp; orig)` via `OpNot` `200`/`OpBitwiseAnd`/`OpBitwiseOr`), `v_frexp_mant_f32` (`GLSL.std.450` `FrexpStruct` `52`), and `v_ldexp_f32` (`GLSL.std.450` `Ldexp` `53`), passing all `42/42` `al-shader` unit tests and live RTX 4060 Ti execution parity (`0` lane mismatches across `64` lanes).

### 29.3 Live Verification Results (`RTX 4060 Ti`, Vulkan `1.4.357` &amp; `al-shader`)

| Verification Check / Metric | Observed Result (`RTX 4060 Ti` / `i7-13700F`) |
| :--- | :--- |
| **Hybrid RT Acceleration Structure (`--m7-rt-hybrid`)** | `1280×720` · `4` GPU BLAS meshes · `10` TLAS instances (`222` tris) · `3` passes (`7/7` coalesced barriers) |
| **Hardware RT Sun Shadows (`OpRayQueryInitializeKHR`)** | **`67,279` shadowed pixels** (`== 67,279` CPU oracle exact match!) · **`1.41×` shadow contrast** |
| **1-Bounce Reflections &amp; Off-Screen Arch (`#9`)** | **`167,811` total reflection hits** (`oracle = 167,812`) · **`15,143` off-screen arch reflection pixels** (`== 15,143` oracle) with **`0` primary screen pixels** |
| **CPU Oracle Parity &amp; Numerical Safety** | **`SSIM = 0.999950`** (`diff_px = 58`) · **`0` NaN/Inf**, **`0` depth inversions** · **`759 µs` GPU** (`progress/traces/m7-rt-hybrid-hardware.json`) [10] |
| **Extended RDNA2 Graphics ISA (`--m7-shader-isa`)** | **`64` lanes** (`image_sample_c/lz` `32/64` Dref pass + fragment `OpImageSampleDrefImplicitLod` module verified, `image_gather4`, `v_bfe_u32/i32`, `v_bfi_b32`, `v_frexp_mant_f32`, `v_ldexp_f32`): **`0` mismatches**, `max_diff = 0.000000` (**`42/42` `al-shader` tests PASS**) |

---

## Entry #30 — 2026-12-16: Stage 8 (`M7`) GPU Meshlet Cluster Culling + Distance Auto-LOD, Closed-Loop Frame-Pacing Governor & Offline Winsock2 Sandbox (`--m7-meshlet-lod`)

> **What We Built in Plain English:** Drawing every triangle of every distant 3D object at full close-up detail—especially triangles pointing away from the camera on the far side of spheres, pillars, and rings—wastes huge amounts of GPU vertex work. In Entry #30, we built a GPU **Meshlet Cluster Culling &amp; Distance Auto-LOD** pipeline (`--m7-meshlet-lod`) that breaks 42 placed 3D objects into 2,772 small surface patches ("meshlets"), automatically selects high/medium/low detail (`LOD0` -> `LOD1` -> `LOD2`) based on distance from the camera, skips patches outside the camera view or facing away from the viewer using tight normal cones, and compacts only the surviving patches into a single indirect GPU draw batch. On our RTX 4060 Ti, this cuts **75.58% of triangles** vs full `LOD0` (`48.68%` even within active LODs) with **zero lost front-facing triangles (`SSIM = 1.000000`, `0` differing pixels)** in `1,111 µs`. Alongside that, we shipped a closed-loop **Frame-Pacing Governor** (`30 / 60 / 120 FPS` with `< 4%` jitter) to prevent micro-stutter, and an **Offline-Jailed Winsock2 Sandbox** so executables that initialize Windows networking run loopback simulation cleanly without ever touching the internet.

### 30.1 GPU Meshlet Cluster Culling, Auto-LOD &amp; `vkCmdDrawIndexedIndirectCount` (`crates/al-rhi/src/meshlet_lod.rs`)

- **3-Tier Procedural Meshlet Authoring (`42` Objects, `2,772` Authored / `920` Active-LOD Clusters):** Generates `3` smooth 3D archetypes (Sphere, Torus, and Fluted Tapered Pillar) across `LOD0`, `LOD1`, and `LOD2`, partitioned into spatial surface patches (`60` tight clusters on `LOD0` spheres/tori, `18` on `LOD0` pillars, down to `8`/`6` on `LOD2`), each storing a world-space bounding sphere `(center, radius)` and a perspective normal cone `(cone_axis, cone_cutoff = sin(alpha) + 0.002)`. Placed across near (`LOD0`: `630` clusters), mid (`LOD1`: `202` clusters), far (`LOD2`: `88` clusters), and `10` off-frustum placements (`42` objects total).
- **2-Pass Compute-to-Indirect Vulkan 1.4 Pipeline (`1280×720`):**
  1. **Pass 1 (Compute LOD + 6-Plane Frustum + Perspective Normal-Cone Culling):** Evaluates camera distance per object (`< 14.5` -> `LOD0`, `< 24.5` -> `LOD1`, else `LOD2`), rejects `158` off-frustum clusters against all `6` normalized clip planes, and rejects `277` back-facing clusters via `(d > R) && (dot(P - cam, cone_axis) > cone_cutoff * d + R)`, atomically compacting only the **`485` surviving clusters** into `VkDrawIndexedIndirectCommand[]` (`DrawCountBuf[0]`) alongside the unculled same-LOD reference batch (`DrawCountBuf[1] = 920`).
  2. **Pass 2 (`vkCmdDrawIndexedIndirectCount` + Parity Audit):** Enabled `VkPhysicalDeviceVulkan12Features.draw_indirect_count` in `vulkan.rs` and rendered `485` surviving meshlets (`5,374` tris vs `22,008` all-`LOD0` / `10,472` active-LOD tris) into `1280×720 RGBA8` + `D32_SFLOAT` with smooth key/hemisphere/specular lighting and subtle atmospheric depth tinting, matching the `920`-cluster unculled same-LOD reference pixel-for-pixel (**`SSIM = 1.000000`**, **`0` diff pixels**, `0` NaN/Inf, `0` depth inversions).

<svg viewBox="0 0 820 220" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Entry 30 M7 GPU Meshlet Cluster Culling and Auto-LOD Pipeline">
  <rect x="0" y="0" width="820" height="220" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="24" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#0f172a">Entry #30 — M7 GPU Meshlet Cluster Pipeline: Distance Auto-LOD + Normal-Cone Culling &amp; Indirect Compaction</text>

  <rect x="18" y="44" width="180" height="96" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="108" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#1e3a8a">Scene Meshlets (SSBO)</text>
  <text x="108" y="82" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#1d4ed8">42 objs · 2,772 authored</text>
  <text x="108" y="98" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">Sphere, Torus, Fluted Pillar</text>
  <text x="108" y="114" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">Sphere(C,R) + Normal Cone</text>
  <text x="108" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">All-LOD0 ref: 22,008 tris</text>

  <line x1="198" y1="92" x2="226" y2="92" stroke="#475569" stroke-width="1.8"/>
  <polygon points="226,92 219,88 219,96" fill="#475569"/>

  <rect x="226" y="44" width="205" height="96" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
  <text x="328" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#155e75">Pass 1: Compute Cull + LOD</text>
  <text x="328" y="82" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#0e7490">Auto-LOD: 630 L0 / 202 L1 / 88 L2</text>
  <text x="328" y="98" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#0e7490">6-Plane Frustum: -158 clusters</text>
  <text x="328" y="114" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#0e7490">Normal Cone Backface: -277</text>
  <text x="328" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#155e75">Atomic compact -&gt; 485 cmds</text>

  <line x1="431" y1="92" x2="459" y2="92" stroke="#475569" stroke-width="1.8"/>
  <polygon points="459,92 452,88 452,96" fill="#475569"/>

  <rect x="459" y="44" width="180" height="96" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="549" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#92400e">Pass 2: Indirect Draw</text>
  <text x="549" y="82" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#b45309">vkCmdDrawIndexedIndirectCount</text>
  <text x="549" y="98" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#475569">485 / 920 clusters drawn</text>
  <text x="549" y="114" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#92400e">5,374 tris (-75.58% vs LOD0)</text>
  <text x="549" y="128" text-anchor="middle" font-family="monospace" font-size="9" fill="#92400e">-48.68% vs active-LOD ref</text>

  <line x1="639" y1="92" x2="665" y2="92" stroke="#475569" stroke-width="1.8"/>
  <polygon points="665,92 658,88 658,96" fill="#475569"/>

  <rect x="665" y="44" width="137" height="96" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
  <text x="733" y="64" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#065f46">Same-LOD Parity</text>
  <text x="733" y="84" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#047857">SSIM = 1.000000</text>
  <text x="733" y="100" text-anchor="middle" font-family="monospace" font-size="9" fill="#475569">0 diff px | 0 NaN</text>
  <text x="733" y="116" text-anchor="middle" font-family="monospace" font-size="9" fill="#065f46">0 depth inversions</text>
  <text x="733" y="130" text-anchor="middle" font-family="monospace" font-size="9" fill="#065f46">1,111 us GPU</text>

  <rect x="18" y="156" width="385" height="48" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2"/>
  <text x="210" y="175" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#5b21b6">FramePacer Governor (crates/al-runtime/src/frame_pacer.rs)</text>
  <text x="210" y="192" text-anchor="middle" font-family="monospace" font-size="9" fill="#6d28d9">30 / 60 / 120 FPS | High-Res Sleep + Adaptive Spin-Tail | &lt; 4% Jitter (120 frames)</text>

  <rect x="417" y="156" width="385" height="48" rx="6" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="609" y="175" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#991b1b">Offline Winsock2 Sandbox (crates/al-hle/src/winsock_sandbox.rs)</text>
  <text x="609" y="192" text-anchor="middle" font-family="monospace" font-size="9" fill="#b91c1c">Loopback 127.0.0.1 / ::1 ONLY | External IP/DNS -&gt; WSAEHOSTUNREACH (10065)</text>
</svg>

### 30.2 Anti-Stutter Frame-Pacing Governor &amp; Offline-Jailed Winsock2 Sandbox

- **Closed-Loop Frame-Pacing Governor (`crates/al-runtime/src/frame_pacer.rs`):** Implements `FramePacer` supporting `30 / 60 / 120 FPS` targets (`FramePaceTarget::Fps30`, `Fps60`, `Fps120`, and `CustomFps`). Combines Windows `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` (`kernel32` waitable timers) / POSIX `nanosleep` coarse sleeps with an adaptive spin-tail margin (`400 µs`–`4,000 µs`) tuned dynamically from live sleep-overshoot telemetry, reporting `avg_fps`, `p1_low_fps`, `p01_low_fps`, and frametime jitter `%` (`sigma / mean`) via `al_bench::compute_frame_stats`. Verified live across `120` paced `120 FPS` frames and live `60`/`30 FPS` switches with **`< 4%` frametime jitter**.
- **Offline-Jailed Winsock2 Sandbox (`crates/al-hle/src/winsock_sandbox.rs`):** Implements `WSAStartup`, `WSACleanup`, `WSAGetLastError`, `WSASetLastError`, `socket`, `closesocket`, `bind`, `connect`, `getaddrinfo`, and `freeaddrinfo` wired into `resolver.rs` and `HleDispatchTable`. Zero host OS sockets or DNS queries are ever opened: local loopback (`127.0.0.0/8`, `::1`, `localhost`) simulation succeeds cleanly, while any external IPv4/IPv6 address or external hostname deterministically returns `WSAEHOSTUNREACH` (`10065`).

### 30.3 Live Verification Results (`RTX 4060 Ti`, `al-runtime` &amp; `al-hle`)

| Verification Check / Metric | Observed Result (`RTX 4060 Ti` / `i7-13700F`) |
| :--- | :--- |
| **Meshlet Scene &amp; Auto-LOD (`--m7-meshlet-lod`)** | `1280×720` · **`42`** objects · **`2,772`** authored / **`920`** active-LOD clusters (`LOD0=630`, `LOD1=202`, `LOD2=88`) |
| **Compute Culling &amp; Indirect Compaction** | `158` frustum culled + `277` normal-cone backface culled -&gt; **`485` surviving meshlets** via `vkCmdDrawIndexedIndirectCount` |
| **Triangle Reduction &amp; Same-LOD Parity** | `22,008` (`LOD0`) / `10,472` (active-LOD) -&gt; **`5,374` drawn tris** (**`-75.58%`** vs `LOD0`, **`-48.68%`** vs active LOD) · **`SSIM = 1.000000`** (`0` diff px) · `0` NaN/Inf · `0` inversions · **`1,111 µs` GPU** (`progress/traces/m7-meshlet-lod-hardware.json`) [10] |
| **Closed-Loop `FramePacer` (`al-runtime`)** | `3/3` frame-pacer tests PASS (`120` paced `120 FPS` frames + `60`/`30 FPS` live switching, **`< 4%` jitter**, `avg`/`1%`/`0.1%` low FPS telemetry) |
| **Offline Winsock2 Sandbox (`al-hle`)** | `4/4` Winsock sandbox + `HleDispatchTable` tests PASS (`127.0.0.1`/`::1`/`localhost` loopback OK, external IP/DNS blocked with `WSAEHOSTUNREACH = 10065`, zero host OS network access) |
| **Full Workspace Test &amp; Lint Suite** | `cargo clippy --workspace --all-targets -- -D warnings` (`0` warnings) · `cargo test --workspace` (`al-rhi` `98/98` + `5`, `al-hle` `78/78` + `3`, `al-runtime` `7/7` + `5`, `al-shader` `42/42`, `al-loader` `12/12`, `al-core` `9/9`, `al-bench` `9/9` + `3`, `xtask` `6/6`) |

---

## Entry #31 — 2026-12-16: Stage 8 (`M7`) Capstone Full-Stack 120-Frame Stability Torture Suite & Deterministic ALSC CI Verification -> Stage 9 (`M8`) Active (`--m7-full-stack`)

> **What We Built in Plain English:** Passing individual tests one at a time does not guarantee everything holds together when graphics, ray tracing, volumetric fog, dynamic resolution scaling, 3D audio, background shader compilation, frame pacing, and Windows compatibility shims all run simultaneously on every frame. In **Entry #31**, we completed **Stage 8 (`M7`: `8 of 10` stages done)** by building a continuous **120-frame full-stack capstone torture test** (`--m7-full-stack`) on our RTX 4060 Ti (`1280×720`) that exercises every graphics, sound, memory, and compatibility engine in one locked `60 FPS` loop—achieving **`60.00 AVG FPS` (`59.37 FPS` 1% low, `0.26%` jitter)**, **`96,000/96,000` `48 kHz` 4-voice spatial audio frames** (`0` underruns, `0` clipping), **`0` DRS image reallocations**, **`560 µs` median GPU frame time**, and **`+0.0000 MiB/min` memory drift (`Healthy`)**. We also fixed a tiny `12 µs` timing flake in the ALSC shader cache CI test so Linux virtual runners stay deterministic, and activated **Stage 9 (`M8`: Multi-Vendor Parity & Performance Tuning)**!

### 31.1 Full-Stack 120-Frame Combined GPU + Spatial Audio + Pacing + HLE Architecture (`crates/al-rhi/src/m7_full_stack.rs` & `crates/al-runtime/src/m7_full_stack.rs`)

- **4-Pass Continuous Vulkan 1.4 Pipeline (`1280×720 × 120` Frames):**
  1. **Pass 1 (`512×512 D32_SFLOAT` Shadow Cascade + Dynamic `TLAS` Rebuild):** Renders directional depth shadows and rebuilds the `10`-instance `VK_KHR_acceleration_structure` `TLAS` (`4` BLAS geometries: mirror monolith, floating polyhedra, checkered floor, pillars, and off-screen overhead cream arch) every frame as emitters and geometry orbit cleanly.
  2. **Pass 2 (Halton-Jittered G-Buffer + Motion Vectors + Live `DynamicResolutionController`):** Sub-pixel `Halton(2, 3)` camera jitter inside a live `DrsViewport` stepping **`[0.50 .. 1.00] -> 1.00`** with **`0` GPU image reallocations**, writing `RGBA32F` world normals/instance IDs, `RGBA32F` world positions, `R16G16_SFLOAT` screen motion vectors, and `D32_SFLOAT` depth.
  3. **Pass 3 (Hybrid Compute Lighting: `VK_KHR_ray_query` + `3×3` PCF + Volumetric Light-Shaft Fog):** Combines hardware ray-traced sun shadows (`41,399` shadowed pixels) and `3×3` PCF soft shadow filtering with `1`-bounce hardware RT reflections (**`141,034` reflection hits**, capturing **`1,742` off-screen overhead arch pixels** invisible to primary raster/SSR) plus `8`-step exponential height-fog & Henyey-Greenstein light shafts (`7,072,598` volumetric pixels) into `RGBA16F`.
  4. **Pass 4 (`3×3` YCoCg AABB Clamped TAA + DRS Upscale + ACES HDR):** Resolves previous frame history inside transformed motion bounds with `3×3` YCoCg variance clipping (`cg = g/2 - (r + b)/4`), upscales the active DRS region bilinearly, and applies ACES Filmic tone mapping + sRGB encoding to `1280×720 RGBA8` (`921,600/921,600` active pixels, `0` NaN/Inf, `0` depth inversions).
- **Synchronized Spatial Audio, Pacing, Shader Pool & HLE Loop (`al-m7-full-stack` / `--m7-full-stack`):**
  - **Spatial Audio (`48 kHz`, `800` frames/video frame):** Mixes `4` continuously orbiting 3D voices inside `SpatialAudioEngine` (Doppler pitch shift + Schroeder reverb + C1 soft limiter) across all `120` frames = **`96,000/96,000` audio frames** with **`0` underruns**, **`0` overruns**, **`0` clipped samples**, **`0` NaN/Inf**, peak `0.120`, RMS `0.028`.
  - **Runtime Governors & HLE Safety:** `FramePacer` locked **`60.00 AVG FPS`** (`1% Low 59.37`, `0.1% Low 59.19`, **`0.26%` jitter**); background `AsyncShaderCompilerPool` compiled `32` shaders with **`0` draw-thread stalls**; `MemoryGrowthWatchdog` stayed **`Healthy`** (**`+0.0000 MiB/min`** OLS across `13` samples); `WinsockSandbox` allowed loopback while blocking external targets (`WSAEHOSTUNREACH = 10065`); `VehManager` recovered `PAGE_GUARD` + `RaiseException`; and `ThreadingRuntime` verified `TLS` + `FLS` destructors.

<svg viewBox="0 0 820 225" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Entry 31 Stage 8 Capstone Full-Stack 120-Frame Loop">
  <rect x="0" y="0" width="820" height="225" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="23" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#0f172a">Entry #31 — Stage 8 (M7) Capstone: 120-Frame Combined GPU + Spatial Audio + Pacing + HLE Loop</text>

  <rect x="16" y="40" width="184" height="92" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="108" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#1e3a8a">Pass 1-2: Shadow + DRS</text>
  <text x="108" y="76" text-anchor="middle" font-family="monospace" font-size="9" fill="#1d4ed8">512x512 D32 Shadow Map</text>
  <text x="108" y="92" text-anchor="middle" font-family="monospace" font-size="9" fill="#1d4ed8">Per-frame 10-inst TLAS</text>
  <text x="108" y="108" text-anchor="middle" font-family="monospace" font-size="9" fill="#475569">Halton G-Buffer + MV</text>
  <text x="108" y="123" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e40af">DRS [0.50..1.00] 0 realloc</text>

  <line x1="200" y1="86" x2="224" y2="86" stroke="#475569" stroke-width="1.8"/>
  <polygon points="224,86 217,82 217,90" fill="#475569"/>

  <rect x="224" y="40" width="194" height="92" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
  <text x="321" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#155e75">Pass 3: RT + Fog Compute</text>
  <text x="321" y="76" text-anchor="middle" font-family="monospace" font-size="9" fill="#0e7490">VK_KHR_ray_query + 3x3 PCF</text>
  <text x="321" y="92" text-anchor="middle" font-family="monospace" font-size="9" fill="#0e7490">41,399 shadow | 141,034 refl</text>
  <text x="321" y="108" text-anchor="middle" font-family="monospace" font-size="9" fill="#0e7490">1,742 off-screen arch hits</text>
  <text x="321" y="123" text-anchor="middle" font-family="monospace" font-size="9" fill="#155e75">7.07M volumetric shaft px</text>

  <line x1="418" y1="86" x2="442" y2="86" stroke="#475569" stroke-width="1.8"/>
  <polygon points="442,86 435,82 435,90" fill="#475569"/>

  <rect x="442" y="40" width="178" height="92" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="531" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#92400e">Pass 4: TAA + ACES HDR</text>
  <text x="531" y="76" text-anchor="middle" font-family="monospace" font-size="9" fill="#b45309">3x3 YCoCg AABB Clamping</text>
  <text x="531" y="92" text-anchor="middle" font-family="monospace" font-size="9" fill="#475569">DRS Bilinear -&gt; 1280x720</text>
  <text x="531" y="108" text-anchor="middle" font-family="monospace" font-size="9" fill="#92400e">ACES Filmic + sRGB Gamma</text>
  <text x="531" y="123" text-anchor="middle" font-family="monospace" font-size="9" fill="#92400e">GPU p50=560 us | p99=881 us</text>

  <line x1="620" y1="86" x2="642" y2="86" stroke="#475569" stroke-width="1.8"/>
  <polygon points="642,86 635,82 635,90" fill="#475569"/>

  <rect x="642" y="40" width="162" height="92" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
  <text x="723" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#065f46">Stage 8 Complete!</text>
  <text x="723" y="76" text-anchor="middle" font-family="monospace" font-size="9" fill="#047857">60.00 AVG FPS</text>
  <text x="723" y="92" text-anchor="middle" font-family="monospace" font-size="9" fill="#047857">1%=59.37 | 0.1%=59.19</text>
  <text x="723" y="108" text-anchor="middle" font-family="monospace" font-size="9" fill="#065f46">Jitter 0.26% | 0 NaN/Inv</text>
  <text x="723" y="123" text-anchor="middle" font-family="monospace" font-size="9" fill="#065f46">Watchdog +0.0000 MiB/m</text>

  <rect x="16" y="148" width="256" height="60" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2"/>
  <text x="144" y="167" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="bold" fill="#5b21b6">SpatialAudioEngine (48 kHz 4-Voice)</text>
  <text x="144" y="184" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#6d28d9">96,000/96,000 frames (800/frame)</text>
  <text x="144" y="199" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#6d28d9">0 underruns | 0 clip | peak=0.120</text>

  <rect x="284" y="148" width="252" height="60" rx="6" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
  <text x="410" y="167" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="bold" fill="#991b1b">HLE Sandbox, VEH &amp; Fibers</text>
  <text x="410" y="184" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#b91c1c">Winsock: loopback OK, ext 10065</text>
  <text x="410" y="199" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#b91c1c">VEH guard=1 | TLS=OK | FLS dtor=1</text>

  <rect x="548" y="148" width="256" height="60" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.2"/>
  <text x="676" y="167" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="bold" fill="#166534">Shader Pool &amp; CI Determinism</text>
  <text x="676" y="184" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">Pool: 32 shaders | 0 draw stalls</text>
  <text x="676" y="199" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">ALSC test: 32/32 hits + SHA parity</text>
</svg>

### 31.2 Deterministic ALSC Disk Cache CI Verification (`crates/al-shader/src/async_pool.rs`)

- **Fixing the `12 µs` CI Timing Race:** Virtualized `ubuntu-latest` CI runners occasionally experience OS thread scheduling noise on tiny synthetic batches (such as `warm 14,945 µs` vs `cold 14,933 µs`), causing fragile single-run wall-clock inequalities (`warm_us < cold_us`) to flake. Updated `alsc_disk_cache_warm_reload_speedup` to still measure and log `cold_us`/`warm_us` while enforcing deterministic checks that virtual-runner jitter cannot skew: `cold.cache_misses == batch_size`, `warm.cache_hits == batch_size`, `warm.cache_misses == 0`, `corrupt_evictions == 0`, `completed_err == 0`, and bit-identical SPIR-V SHA-256 hashes across cold vs. warm reload (`cold_hashes == warm_hashes`).

### 31.3 Live Stage 8 Capstone Results (`RTX 4060 Ti` & CI Fix) -> Stage 9 (`M8`) Activated!

| Verification Check / Metric | Observed Result (`RTX 4060 Ti` / `i7-13700F`) |
| :--- | :--- |
| **Combined Vulkan 1.4 Loop (`--m7-full-stack`)** | `1280×720 × 120` continuous frames · `4` BLAS / `10` dynamic TLAS · `512×512` D32 shadow · `DRS [0.50..1.00]->1.00` (**`0` reallocs**) |
| **RT, Fog, TAA &amp; GPU Latencies** | `41,399` shadow px · `141,034` RT refl hits (**`1,742` off-screen arch**) · `7,072,598` vol px · `luma=0.799` (`std=0.085`) · **`gpu p50=560 µs / p95=737 µs / p99=881 µs`** · `0` NaN/Inf · `0` inv (`progress/traces/m7-full-stack-hardware.json`) [10] |
| **Spatial Audio Sync (`48 kHz`, `4` Voices)** | **`96,000 / 96,000` frames** (`800` frames/tick) · **`0` underruns** · **`0` overruns** · **`0` clipped samples** · `0` NaN/Inf · `peak=0.120`, `rms=0.028` |
| **FramePacer, Shader Pool &amp; Watchdog** | **`60.00 AVG FPS`** (`1% Low 59.37`, `0.1% Low 59.19`, **`0.26%` jitter**) · ShaderPool `32/0` (`0` stalls) · **`Healthy` (`+0.0000 MiB/min`, `13` samples)** |
| **HLE Sandbox, VEH &amp; Fibers** | `WinsockSandbox` loopback OK / external blocked (`WSAEHOSTUNREACH = 10065`) · `VEH` guard=`1` · `TLS`=OK · `FLS` dtor=`1` |
| **ALSC CI Determinism (`al-shader`)** | `alsc_disk_cache_warm_reload_speedup` PASS (`batch_size=32`, cold `32` misses / warm `32` hits, `0` corrupt evictions, bit-identical SHA-256, `cold_us=22151` `warm_us=5669`) |
| **Full Workspace Test &amp; Lint Suite** | `cargo clippy --workspace --all-targets -- -D warnings` (`0` warnings) · `cargo test --workspace` (`al-rhi` `99/99` + `5`, `al-hle` `78/78` + `3`, `al-runtime` `7/7` + `5`, `al-shader` `42/42`, `al-loader` `12/12`, `al-core` `9/9`, `al-bench` `9/9` + `3`, `xtask` `6/6`) · `xtask policy` / `devlog-check` / `build-site` PASS |

---

## Entry #32 — 2026-12-16: Stage 9 (`M8`) Kickoff — Signal-Driven Multi-Vendor GPU Tuner, Cross-Wave SPIR-V Parity, `1080p/1440p/4K` RT OFF/ON Matrix & Zero-Alloc `FrameArena` (`--m8-perf-matrix`)

> **What We Built in Plain English:** Different graphics cards behave very differently under the hood—NVIDIA uses 32-thread waves, AMD RDNA uses 64-thread waves and tight 4 KiB texture alignment, and Intel Arc or Linux Mesa setups vary in queue count and buffer alignment. Instead of hardcoding a fragile lookup table of card names, **Entry #32** kicks off **Stage 9 (`M8`: Multi-Vendor Parity & Performance Tuning)** by reading live hardware signals directly from Vulkan to configure pipelines automatically, verifying that 32-lane and 64-lane shaders match bit-for-bit, introducing a lock-free `FrameArena` ring buffer that translates **5,000 heavy 500-draw frames with literally zero heap allocations** (`4.04 µs/frame`), and running a repeatable **1080p / 1440p / 4K (`3840×2160`) Ray-Tracing OFF vs. ON** live benchmark on our RTX 4060 Ti (**`319.94 AVG FPS` at `4K RT ON`** and **`1,167.07 AVG FPS` at `1080p RT ON`**).

### 32.1 Signal-Driven Multi-Vendor Capability Profile & `AdaptivePipelinePlan` (`crates/al-rhi/src/device_tuner.rs`, `vulkan.rs`)

- **Live `VkPhysicalDeviceLimits` & Capability Inspection (`vulkan.rs`):** Extended `VkPhysicalDevicePropertiesHeader` (verified with compile-time `size_of == 824` and `offset_of!` assertions) and `VulkanAdapterInfo` to report `max_compute_shared_memory_size`, `max_compute_work_group_invocations`, `max_compute_work_group_size`, `min_uniform_buffer_offset_alignment`, `min_storage_buffer_offset_alignment`, `timestamp_compute_and_graphics`, and `timestamp_period_ns`.
- **Zero-Table `AdaptivePipelinePlan::derive(&profile)`:** Combines live subgroup properties (`subgroupSize`, `min/max_subgroup_size`, `VK_EXT_subgroup_size_control`), buffer alignment limits, `maxPushConstantsSize`, queue topology (`DedicatedFamily` / `SecondaryInGraphicsFamily` / `SharedGraphicsQueue`), `VK_KHR_ray_query`, `vkGetImageMemoryRequirements` small-texture alignment, and live `VK_EXT_memory_budget` headroom to adapt in **both** directions when external VRAM load changes—gracefully covering NVIDIA (`Wave32`), AMD RDNA2/3/4 (`Wave64` + `4 KiB` small-texture slabs), and Intel Arc / single-queue Mesa ANV/RADV without vendor-ID `if/else` cliffs.
- **Cross-Wave (`Wave32` vs. `Wave64`) SPIR-V Parity (`crates/al-shader/src/{spirv,passes}.rs`):** Added `cross_wave32_vs_wave64_subgroup_ballot_reduction_and_cull_kernel_parity` and `cross_wave32_vs_wave64_ballot_reduction_and_wwm_mask_parity` verifying SPIR-V 1.5 structural opcode parity and bit-consistent `64`-lane vs. `2×32`-lane ballot, bit-count, `OpGroupNonUniformFAdd` reduction, WWM quad expansion, and compute culling/indirect/LOD kernels (`44/44` `al-shader` tests PASS).

<svg viewBox="0 0 820 230" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Entry 32 Stage 9 Multi-Vendor Tuner, FrameArena & 1080p/1440p/4K Matrix">
  <rect x="0" y="0" width="820" height="230" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="23" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#0f172a">Entry #32 — Stage 9 (M8) Kickoff: Signal-Driven Multi-Vendor Tuner, Zero-Alloc FrameArena &amp; 6-Cell Perf Matrix</text>

  <rect x="16" y="40" width="252" height="96" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="142" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#1e3a8a">DeviceCapabilityProfile (Live Signals)</text>
  <text x="142" y="76" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1d4ed8">subgroupSize | sg_size_control</text>
  <text x="142" y="92" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1d4ed8">minUboAlign | maxPushConstants</text>
  <text x="142" y="108" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#475569">QueueTopology | VK_KHR_ray_query</text>
  <text x="142" y="124" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1e40af">SmallTexAlign | VK_EXT_memory_budget</text>

  <line x1="268" y1="88" x2="294" y2="88" stroke="#475569" stroke-width="1.8"/>
  <polygon points="294,88 287,84 287,92" fill="#475569"/>

  <rect x="294" y="40" width="248" height="96" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
  <text x="418" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#155e75">AdaptivePipelinePlan (Zero Tables)</text>
  <text x="418" y="76" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#0e7490">Wave32 / Wave64 Parity Lowering</text>
  <text x="418" y="92" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#0e7490">Async Overlap vs Inline Queue</text>
  <text x="418" y="108" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#0e7490">4 KiB / 16 KiB / 64 KiB Tex Slabs</text>
  <text x="418" y="124" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#155e75">Hardware RT &lt;-&gt; Budget Fallback</text>

  <line x1="542" y1="88" x2="566" y2="88" stroke="#475569" stroke-width="1.8"/>
  <polygon points="566,88 559,84 559,92" fill="#475569"/>

  <rect x="566" y="40" width="238" height="96" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
  <text x="685" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#065f46">RTX 4060 Ti 6-Cell Matrix</text>
  <text x="685" y="76" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#047857">1080p: 1,450.3 OFF / 1,167.1 ON</text>
  <text x="685" y="92" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#047857">1440p:   881.7 OFF /   711.9 ON</text>
  <text x="685" y="108" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#065f46">4K:      394.9 OFF /   319.9 ON</text>
  <text x="685" y="124" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#065f46">4K RT ON: 3.126 ms | 7,120 MiB free</text>

  <rect x="16" y="150" width="388" height="64" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.2"/>
  <text x="210" y="169" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="bold" fill="#92400e">Lock-Free 3-Slot FrameArena (crates/al-rhi/src/frame_arena.rs)</text>
  <text x="210" y="186" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#b45309">AtomicU8 CAS ring | Flat ArenaCommand / Draw / Barrier vectors</text>
  <text x="210" y="201" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#b45309">5,000f x 500 draws: 0 heap allocs, 0 reallocs, 4.04 us/frame</text>

  <rect x="416" y="150" width="388" height="64" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2"/>
  <text x="610" y="169" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="bold" fill="#5b21b6">Cross-Wave SPIR-V 1.5 Parity (al-shader 44/44 PASS)</text>
  <text x="610" y="186" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#6d28d9">Wave32 vs Wave64 structural opcode + 64-lane ballot/FAdd/WWM match</text>
  <text x="610" y="201" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#6d28d9">Visibility cull, indirect-args, and explicit-LOD compute parity OK</text>
</svg>

### 32.2 Zero-Allocation Hot-Path `FrameArena` (`crates/al-rhi/src/frame_arena.rs` & `tests/frame_arena_zero_alloc.rs`)

- **Lock-Free 3-Slot Ring Buffer:** `FrameArena` manages `3` cache-line-aligned `FrameSlotArena` slots gated by `AtomicU8` CAS (`SLOT_FREE <-> SLOT_ACQUIRED`) and `AtomicU64` frame cursor—zero mutexes. Each slot holds flat `Copy` `ArenaCommand`, `GuestBarrier`, `ArenaDrawDescriptor`, `ArenaResourceBinding`, and resource-state scratch vectors that reset in `O(1)` via `.clear()` without releasing backing heap capacity.
- **Global-Allocator Zero-Allocation Proof:** `crates/al-rhi/tests/frame_arena_zero_alloc.rs` installs a pure-`std` counting `#[global_allocator]` wrapping `std::alloc::System`. After `3` warmup frames, translating `5,000` simulated `500`-draw frames (`2,500,000` draws + barrier coalescing) performs **`0` `alloc()` calls**, **`0` `realloc()` calls**, and **`0` backing capacity growth** (`320,304 B` invariant) at **`4.04 µs/frame`** in `--release` (`35.98 µs/frame` unoptimized debug).

### 32.3 Live `1080p / 1440p / 4K` RT OFF/ON Matrix Results (`RTX 4060 Ti` — `progress/traces/m8-perf-matrix-hardware.json`)

| Matrix Cell (`20` Warmup + `100` Measured Frames) | AVG FPS | `1% Low` / `0.1% Low` | Jitter % | GPU Mean (`p50` / `p99`) | Live VRAM Headroom &amp; RT Hits |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`1080p` (`1920×1080`) RT OFF** | **`1,450.28`** | `729.39` / `729.39` | `11.98%` | `0.690 ms` (`0.668` / `0.976`) | `7,148.7 MiB` free · `168,465` shadow px |
| **`1080p` (`1920×1080`) RT ON** | **`1,167.07`** | `637.35` / `637.35` | `8.76%` | `0.857 ms` (`0.844` / `0.964`) | `7,120.0 MiB` free · `317,210` refl (`3,929` arch) |
| **`1440p` (`2560×1440`) RT OFF** | **`881.74`** | `446.03` / `446.03` | `10.21%` | `1.134 ms` (`1.116` / `1.308`) | `7,120.0 MiB` free · `299,469` shadow px |
| **`1440p` (`2560×1440`) RT ON** | **`711.90`** | `402.41` / `402.41` | `8.29%` | `1.405 ms` (`1.385` / `1.639`) | `7,120.0 MiB` free · `563,787` refl (`6,981` arch) |
| **`4K` (`3840×2160`) RT OFF** | **`394.93`** | `201.09` / `201.09` | `10.19%` | `2.532 ms` (`2.498` / `2.796`) | `7,120.0 MiB` free · `673,791` shadow px |
| **`4K` (`3840×2160`) RT ON** | **`319.94`** | `175.47` / `175.47` | `8.76%` | `3.126 ms` (`3.064` / `3.432`) | `7,120.0 MiB` free · `1,268,274` refl (**`15,711` arch**) [10] |

- **Full Workspace Verification:** `cargo clippy --workspace --all-targets -- -D warnings` (`0` warnings), `cargo fmt --all -- --check` PASS, `cargo test --workspace` (`al-rhi` `106/106` + `5` + `1` `frame_arena_zero_alloc`, `al-hle` `78/78` + `3`, `al-runtime` `7/7` + `2` + `1` `frame_arena_runtime` + `2` + `1`, `al-shader` `44/44`, `al-loader` `12/12`, `al-core` `9/9`, `al-bench` `9/9` + `3`, `xtask` `6/6`), `xtask policy`, `xtask devlog-check`, and `xtask build-site` all PASS.

---

## Entry #33 — 2026-12-16: Stage 9 (`M8`) — 2-Pass Compute `1440p -> 4K` Quality Spatial Upscaler (`EASU` + `RCAS`), Compressed `ALSC` v2 Shader Cache & `al-run --compat-report`

> **What We Built in Plain English:** Rendering native 4K (`3840×2160`) with hardware ray tracing costs more than twice as many pixels as 1440p (`2560×1440`). Instead of pulling in a proprietary vendor SDK that only works on one brand of graphics card, **Entry #33** builds our own zero-dependency **2-Pass Vulkan 1.4 Compute Upscaler (`EASU` + `RCAS`)** that runs identically on NVIDIA, AMD RDNA, and Intel Arc across Windows and Linux—delivering **`512.46 AVG FPS` (`1.60×` faster than native 4K)** while matching native 4K at **`SSIM = 0.997150`** (`43.34 dB` PSNR) with zero halo ringing. We also upgraded our local `ALSC` shader disk cache to **v2** with pure-`std` lane-transposed LZ77 compression + CRC32 + SHA-256 verification (cutting disk size by **51.02%**) and added **`al-run --compat-report`** so any community tester can generate a clean, path-sanitized readiness report with one command.

### 33.1 Zero-Dependency 2-Pass Compute `1440p -> 4K` Quality Upscaler (`crates/al-rhi/src/upscaler.rs`)

- **Pass 1 (`EASU`-Style Edge-Aware Lanczos-2 Spatial Upscaling, `0.318 ms` on RTX 4060 Ti):** Reads the `2560×1440` (`67%` Quality) lit 3D PBR + RT + Volumetric + TAA scene via a 12-tap cross-plus footprint, estimates local luminance gradients to orient an anisotropic Lanczos-2 polynomial kernel along edges, and enforces strict `[min4, max4]` anti-ringing neighborhood clamping into `3840×2160 RGBA16F`.
- **Pass 2 (`RCAS`-Style Robust Contrast-Adaptive Sharpening, `0.162 ms` on RTX 4060 Ti):** Evaluates a 5-tap cross (`N/S/E/W/C`) local contrast limiter at `sharpness = 0.25` with division-safe normalization (`1 + 4w >= 0.25`) and strict `[min5, max5]` neighborhood clamping into `3840×2160 RGBA8`, ensuring `0` ringing overshoot and `0` `NaN`/`Inf` pixels.

<svg viewBox="0 0 820 225" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Entry 33 2-Pass Compute 1440p to 4K Upscaler, ALSC v2 Cache, and al-run Compat Report">
  <rect x="0" y="0" width="820" height="225" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="23" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#0f172a">Entry #33 — Stage 9 (M8): 2-Pass Compute 4K Upscaler (1.60x), ALSC v2 (-51% Disk) &amp; al-run --compat-report</text>

  <rect x="16" y="40" width="192" height="92" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="112" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#1e3a8a">67% Quality Input</text>
  <text x="112" y="76" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1d4ed8">2560x1440 RT ON Scene</text>
  <text x="112" y="92" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1d4ed8">Shadow + TLAS + Vol + TAA</text>
  <text x="112" y="108" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#475569">563,787 RT refl (6,981 arch)</text>
  <text x="112" y="123" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1e40af">1.47 ms base render</text>

  <line x1="208" y1="86" x2="232" y2="86" stroke="#475569" stroke-width="1.8"/>
  <polygon points="232,86 225,82 225,90" fill="#475569"/>

  <rect x="232" y="40" width="184" height="92" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
  <text x="324" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#155e75">Pass 1: EASU (0.318 ms)</text>
  <text x="324" y="76" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#0e7490">12-Tap Edge-Aware Lanczos-2</text>
  <text x="324" y="92" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#0e7490">Anisotropic Edge Gradient</text>
  <text x="324" y="108" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#0e7490">[min4, max4] Anti-Ringing</text>
  <text x="324" y="123" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#155e75">-&gt; 3840x2160 RGBA16F</text>

  <line x1="416" y1="86" x2="440" y2="86" stroke="#475569" stroke-width="1.8"/>
  <polygon points="440,86 433,82 433,90" fill="#475569"/>

  <rect x="440" y="40" width="176" height="92" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="528" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#166534">Pass 2: RCAS (0.162 ms)</text>
  <text x="528" y="76" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">5-Tap Adaptive Sharpen</text>
  <text x="528" y="92" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">Sharpness = 0.25</text>
  <text x="528" y="108" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">[min5, max5] Clamp (0 NaN)</text>
  <text x="528" y="123" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#166534">-&gt; 3840x2160 RGBA8</text>

  <line x1="616" y1="86" x2="640" y2="86" stroke="#475569" stroke-width="1.8"/>
  <polygon points="640,86 633,82 633,90" fill="#475569"/>

  <rect x="640" y="40" width="164" height="92" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
  <text x="722" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#065f46">RTX 4060 Ti A/B</text>
  <text x="722" y="76" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#047857">512.46 vs 320.25 FPS</text>
  <text x="722" y="92" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#047857">1.951 vs 3.123 ms GPU</text>
  <text x="722" y="108" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#065f46">1.60x Speedup (+60.0%)</text>
  <text x="722" y="123" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#065f46">SSIM 0.997150 | 43.34 dB</text>

  <rect x="16" y="146" width="388" height="64" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.2"/>
  <text x="210" y="165" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="bold" fill="#92400e">ALSC v2 Compressed Shader Cache (crates/al-shader/src/cache.rs)</text>
  <text x="210" y="182" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#b45309">4B-lane transpose + pure-std LZ77 (ALZ1) + CRC32 + SHA-256</text>
  <text x="210" y="197" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#b45309">32 SPIR-V files: 44,224 B -&gt; 18,332 B (-58.55%) / 21,660 B disk (-51.02%)</text>

  <rect x="416" y="146" width="388" height="64" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2"/>
  <text x="610" y="165" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="bold" fill="#5b21b6">Unified Readiness CLI (al-run --compat-report)</text>
  <text x="610" y="182" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#6d28d9">CPU ISA + Vulkan/Wave32/Wave64 + VRAM + D3D12 + WASAPI + XInput/evdev</text>
  <text x="610" y="197" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#6d28d9">1-command plain-English + path-sanitized JSON (READY on RTX 4060 Ti)</text>
</svg>

### 33.2 Live RTX 4060 Ti `4K` A/B Upscaler Verification (`progress/traces/m8-upscaler-hardware.json`)

| Mode (`20` Warmup + `100` Measured Frames, RT ON) | AVG FPS | `1% Low` | GPU Mean (`p50` / `p99`) | Compute Upscaler Cost | Visual Parity &amp; Integrity |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Native `4K` (`3840×2160` RT ON)** | **`320.25`** | `179.63` | `3.123 ms` (`3.084` / `3.409`) | — | `8,294,400` px · `0` `NaN`/`Inf` · `7,120.0 MiB` free |
| **Quality `1440p -> 4K` (`EASU` + `RCAS`)** | **`512.46`** (**`1.60×`**) | `224.27` | **`1.951 ms`** (`1.913` / `2.356`) | `0.318 ms` `EASU` + `0.162 ms` `RCAS` | **`SSIM = 0.997150`** · **`43.34 dB` PSNR** · `MAD = 0.11` · `0` `NaN`/`Inf` [10] |

### 33.3 Compressed `ALSC` v2 Shader Cache & `al-run --compat-report` Readiness CLI

- **`ALSC` v2 Lane-Transposed `LZ77` + Dual Integrity (`crates/al-shader/src/cache.rs`):** Transposes 4-byte-aligned SPIR-V words into contiguous byte lanes before running our pure-`std` `ALZ1` compressor (`MIN_MATCH = 4`), then seals every entry with **both** IEEE 802.3 `CRC32` (uncompressed + payload) and a trailing `SHA-256` digest. Across the `32`-shader corpus, `ALSC` v2 shrinks raw SPIR-V from `44,224 B` to `18,332 B` (`-58.55%` payload, `21,660 B` total on disk = `-51.02%`) with `100%` bit-exact warm reloads and strict rejection of truncated, `CRC32`-tampered, or malformed `LZ` streams.
- **One-Command Community Diagnostic (`al-run --compat-report`):** Probes host CPU features, Vulkan `1.3`/`1.4` baseline, `Wave32`/`Wave64` subgroup limits, `AdaptivePipelinePlan`, `VK_EXT_memory_budget` VRAM headroom, `DirectX 12`/`DXGI` (clean `null` off Windows), `48 kHz` `WASAPI`/capture audio (`AudioSink::backend_name`), `XInput`/`evdev` controllers, and `ALSC` v2 readiness—emitting both a plain-English summary and path-sanitized JSON (`--json` / `--out <path>`).
- **Full Workspace Verification:** `cargo clippy --workspace --all-targets -- -D warnings` (`0` warnings), `cargo fmt --all -- --check` PASS, `cargo test --workspace` (`al-rhi` `108/108` + `5` + `1`, `al-hle` `78/78` + `2` + `1`, `al-runtime` `7/7` + `3` + `1` + `2` + `1`, `al-shader` `46/46`, `al-loader` `12/12`, `al-core` `9/9`, `al-bench` `9/9` + `3`, `xtask` `6/6`), `xtask policy`, `xtask devlog-check`, and `xtask build-site` all PASS.

---

## Entry #34 — 2026-12-16: Stage 9 (`M8`) — Live Native OS Window & Vulkan Swapchain Presenter (`al-run --demo-window`, `--m8-swapchain-present`) + Reproducible `xtask package-beta`

> **What We Built in Plain English:** Up to Entry #33, every Vulkan frame rendered into offscreen GPU memory and was read back for automated checking—nothing opened a real resizable window on your desktop monitor. **Entry #34** adds a complete pure-`std` **Native OS Window & Vulkan Swapchain Loop** (`crates/al-rhi/src/wsi_presenter.rs`) that opens a real Win32 window on Windows (or dynamic X11/XCB window on Linux with clean headless CI fallback), runs 3 frames in flight with `MAILBOX`/`FIFO` present negotiation, handles live window resizing (`WM_SIZE` / `ConfigureNotify` / `VK_ERROR_OUT_OF_DATE_KHR` / `VK_SUBOPTIMAL_KHR`) without dropping frames or leaking handles, and supports **`--demo-frames N`** for automated self-closing hardware verification. We also shipped **`xtask package-beta`**, a one-command release bundler that compiles and packages clean binaries with deterministic `SHA256SUMS.txt` checksums for `AnotherLayer Build 1`. Stage 9 (`M8`) remains `in_progress` pending multi-vendor AMD/Intel/D3D12 verification on open community issues `#1`, `#3`, `#4`, and `#15`.

### 34.1 Pure-`std` Native OS Window & `3`-In-Flight Vulkan `VK_KHR_swapchain` Presenter (`crates/al-rhi/src/wsi_presenter.rs`)

- **Cross-OS Windowing with Zero External Crates:**
  - **Windows (`Win32` + `VK_KHR_win32_surface`):** Registers and creates a real `WS_OVERLAPPEDWINDOW` via `user32.dll`/`kernel32.dll`, handles `WM_SIZE` (including `0x0` minimize transitions), `WM_CLOSE`/`WM_DESTROY`, and `Esc` cleanly in `WndProc`, and opens a live `VkSurfaceKHR` via `vkCreateWin32SurfaceKHR`.
  - **Linux (`libxcb.so.1` + `VK_KHR_xcb_surface` + Headless Fallback):** Loads `libxcb.so.1` dynamically at runtime via `dlopen` (zero `-lxcb` link-time requirement on headless build machines), connects to `DISPLAY`, handles `XCB_CONFIGURE_NOTIFY` / `XCB_CLIENT_MESSAGE` / `Esc`, and falls back seamlessly to offscreen headless rendering when no display server is present.
- **Validation-Clean `3`-In-Flight Swapchain Synchronization & Resize Recovery:**
  - Allocates `3` primary `VkCommandBuffer`s, `3` `image_available` semaphores, and `3` signaled `in_flight` fences (`MAX_FRAMES_IN_FLIGHT = 3`), paired with per-swapchain-image `render_finished` semaphores so `vkQueuePresentKHR` never races semaphore reuse.
  - Handles `VK_ERROR_OUT_OF_DATE_KHR`, `VK_SUBOPTIMAL_KHR`, and OS window resize events by draining `vkDeviceWaitIdle`, destroying old `VkImageView`s/`render_finished` semaphores, passing `oldSwapchain` to `vkCreateSwapchainKHR`, and rebuilding the `VK_KHR_dynamic_rendering` pipeline if the surface format changes.
  - Shared `FramePacer` (`crates/al-bench/src/frame_pacer.rs`, re-exported via `al-runtime::frame_pacer`) drives steady `60.00 FPS` cadence with sub-millisecond jitter.

<svg viewBox="0 0 820 225" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Entry 34 Live Vulkan Swapchain Presenter, Resize Recovery, and xtask package-beta">
  <rect x="0" y="0" width="820" height="225" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="23" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#0f172a">Entry #34 — Stage 9 (M8): Live Vulkan Swapchain Presenter (3-In-Flight) &amp; xtask package-beta</text>

  <rect x="16" y="40" width="188" height="92" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="110" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#1e3a8a">Native OS Window</text>
  <text x="110" y="76" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1d4ed8">Win32 VK_KHR_win32_surface</text>
  <text x="110" y="92" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1d4ed8">Linux dlopen(libxcb.so.1)</text>
  <text x="110" y="108" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#475569">Headless CI Fallback</text>
  <text x="110" y="123" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#1e40af">WM_SIZE / ConfigureNotify</text>

  <line x1="204" y1="86" x2="228" y2="86" stroke="#475569" stroke-width="1.8"/>
  <polygon points="228,86 221,82 221,90" fill="#475569"/>

  <rect x="228" y="40" width="192" height="92" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
  <text x="324" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#155e75">3-In-Flight Swapchain</text>
  <text x="324" y="76" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#0e7490">Mailbox / Fifo Present</text>
  <text x="324" y="92" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#0e7490">3x Fence + img_avail Sem</text>
  <text x="324" y="108" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#0e7490">Per-Image render_fin Sem</text>
  <text x="324" y="123" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#155e75">OUT_OF_DATE -&gt; Recreate</text>

  <line x1="420" y1="86" x2="444" y2="86" stroke="#475569" stroke-width="1.8"/>
  <polygon points="444,86 437,82 437,90" fill="#475569"/>

  <rect x="444" y="40" width="176" height="92" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="532" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#166534">Dynamic Render + Pace</text>
  <text x="532" y="76" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">SPIR-V 1.5 3D Sphere+Grid</text>
  <text x="532" y="92" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">al-bench::FramePacer 60Hz</text>
  <text x="532" y="108" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#15803d">--demo-frames N Self-Exit</text>
  <text x="532" y="123" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#166534">171.5 us GPU | 0.271% Jitter</text>

  <line x1="620" y1="86" x2="644" y2="86" stroke="#475569" stroke-width="1.8"/>
  <polygon points="644,86 637,82 637,90" fill="#475569"/>

  <rect x="644" y="40" width="160" height="92" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
  <text x="724" y="59" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#065f46">RTX 4060 Ti Live</text>
  <text x="724" y="76" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#047857">75 Live Frames (60 Steady)</text>
  <text x="724" y="92" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#047857">2 Resize Recreates (PASS)</text>
  <text x="724" y="108" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#065f46">60.00 AVG | 59.25 1% Low</text>
  <text x="724" y="123" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#065f46">921,600 px | 0 Leaks</text>

  <rect x="16" y="146" width="388" height="64" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.2"/>
  <text x="210" y="165" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="bold" fill="#92400e">Reproducible Release Packager (xtask package-beta)</text>
  <text x="210" y="182" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#b45309">al-run + al-gpu-probe + al-m6-boot (+ al-evdev-probe on Linux)</text>
  <text x="210" y="197" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#b45309">LICENSE + README.md + CREDITS.md + sorted SHA256SUMS.txt -&gt; dist-release/</text>

  <rect x="416" y="146" width="388" height="64" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2"/>
  <text x="610" y="165" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="bold" fill="#5b21b6">Unified CLI Window Entry (al-run --demo-window)</text>
  <text x="610" y="182" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#6d28d9">--demo-frames 60 | --width/--height | --present-mode fifo|mailbox</text>
  <text x="610" y="197" text-anchor="middle" font-family="monospace" font-size="8.8" fill="#6d28d9">Stage 9 (M8) stays in_progress pending AMD/Intel/D3D12 community checks</text>
</svg>

### 34.2 Live RTX 4060 Ti Window Present & Release Packaging Results (`progress/traces/m8-swapchain-present-hardware.json`)

| Verification Check / Metric | Observed Result (`RTX 4060 Ti` / `Win32` + `xtask`) |
| :--- | :--- |
| **Live Swapchain (`--m8-swapchain-present`)** | `Win32` (`VK_KHR_win32_surface`, `fmt = 44`, `Mailbox`, `3` swapchain images, `3` in flight) · **`75` live frames** (`60` steady-state paced) [10] |
| **OS Resize & Swapchain Recovery** | `1280×720 → 960×540 → 1280×720` · **`2` OS `WM_SIZE` events**, **`2` swapchain recreates**, `0` leaks, `clean_shutdown = true` |
| **Frame Pacing & GPU Latency** | **`60.00 AVG FPS`** (`1% Low 59.25`, **`0.271%` jitter**) · GPU **`171.5 µs` mean** (`p50 = 139.2 µs`, `p99 = 770.9 µs`) · `921,600` non-black capture px |
| **CLI Window Demo (`al-run --demo-window`)** | `--demo-frames 60`: **`60` live frames**, **`60.00 AVG FPS`** (`1% Low 58.86`, **`0.354%` jitter**), `178.6 µs` GPU mean, `rows_lost = 0` |
| **Beta Packaging (`xtask package-beta`)** | Staged `6` Windows release artifacts (`al-run.exe`, `al-gpu-probe.exe`, `al-m6-boot.exe`, `LICENSE`, `README.md`, `CREDITS.md`) + deterministic `SHA256SUMS.txt` into gitignored `dist-release/` |

---

## Entry #35 — 2026-12-16: Stage 9 (`M8`) — Production PE64 Loader (`ASLR`/`API-Set`/Delay-Load/`.tls`/`.pdata`), Full Win64 Boot HLE & Live Compiled-PE64 Guest Boot-to-GPU Execution (`al-run --self-test-pe64`)

> **What We Built in Plain English:** Real compiled Windows x86-64 executables rely on far more than flat code loading: they expect randomized load addresses (`ASLR`), hundreds of virtual `api-ms-win-*` DLL forwards, lazy delay-loaded libraries patched only when called, pre-entrypoint `.tls` initialization callbacks, binary-searchable `.pdata` stack unwind tables, and a rich set of Win64 startup APIs (`LoadLibrary`, `GetProcAddress`, CPU topology, clocks, jailed file search, and OS cryptographic randomness). **Entry #35** builds that entire production loader & Win64 startup layer from scratch (`std`-only) and proves it end-to-end with `al-run --self-test-pe64`: a realistic **8-section PE64 binary** is mapped at a live shifted OS `ASLR` address, executes its `.tls` callback and x86-64 entry machine code natively into our HLE shims (`API-Set`, `bcrypt`, `user32`, `D3D12`, `XAudio2`, ordinal `#1` `GameInput`), lazily patches its `.didat` delay-import table under strict `W^X`, and drives a live **RTX 4060 Ti Vulkan 1.4 3D frame**, spatial audio mix, and input poll with **`0` unresolved imports, `0` W^X violations, `0` leaks, and `rows_lost = 0`**. Stage 9 (`M8`) stays `in_progress` pending real community AMD/Intel/D3D12 verification (`#1`, `#3`, `#4`, `#15`).

### 35.1 Production PE64 Loader Extensions (`crates/al-loader`)

- **Windows API-Set Schema Resolver (`crates/al-loader/src/apiset.rs`):** Maps `api-ms-win-core-*`, `api-ms-win-crt-*`, `api-ms-win-security-*`, `api-ms-win-eventing-*`, `api-ms-win-networking-*`, and `ext-ms-win-*` virtual contract DLLs cleanly to canonical host HLE modules (`kernel32.dll`, `ntdll.dll`, `ucrtbase.dll`, `user32.dll`, `bcrypt.dll`, `ws2_32.dll`, `advapi32.dll`, `combase.dll`, `gdi32.dll`, `shell32.dll`, `version.dll`) with custom override support via `ApiSetResolver`.
- **Delay-Load Import Parsing & Lazy IAT Patching (`crates/al-loader/src/delay_import.rs`):** Parses `IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT` (`[13]`) `ImgDelayDescr` descriptors (both modern RVA mode `grAttrs & 1 != 0` and legacy VA mode), canonicalizes target DLLs via API-Set resolution, and implements lazy on-demand `resolve_delay_import` + `patch_delay_slot_in_image` (patching both the delay-IAT slot in `.didat` and the descriptor's cached `HMODULE` slot). In `crates/al-runtime/src/mapper.rs`, `MappedPe64Image::writable_section_mut_slice` restricts post-lock writes strictly to `PageProtection::ReadWrite` pages so lazy `.didat` resolution never weakens `W^X`.
- **Randomized ASLR Relocation & `.pdata` Unwind Lookup:** Added `choose_aslr_base` and negative-delta relocation verification in `reloc.rs`, plus `O(log N)` binary-search `lookup_runtime_function` + `parse_unwind_info` (`UNWIND_INFO` / `UNWIND_CODE` / exception handler RVA) in `pdata_isa.rs`. Verified across `18/18` `al-loader` unit tests including an 8-section synthetic binary suite (`.text`, `.rdata`, `.data`, `.idata`, `.didat`, `.pdata`, `.tls`, `.reloc`).

### 35.2 High-Frequency Win64 Boot HLE & Native PE64 Boot-to-GPU (`crates/al-hle`, `crates/al-runtime`)

- **Dynamic Module Loader & OS CSPRNG (`crates/al-hle/src/loader_hle.rs`):** Implemented thread-safe `DynamicModuleRegistry` (`LoadLibraryA/W/Ex*`, `GetModuleHandleA/W`, `GetProcAddress` by symbol name AND `#ordinal`, `FreeLibrary`, `GetModuleFileNameW/A`) wired into `ApiSetResolver`, plus pure-`std` OS-backed `bcrypt_gen_random` (`BCryptGenRandom` via Windows `bcrypt.dll` / Linux `/dev/urandom`).
- **Topology, Timers, Unwind & Jailed Enumeration (`sys_services.rs`, `vfs.rs`, `runtime.rs`):** Added `GuestSystemInfo` (`48`-byte Win64 `SYSTEM_INFO`), `LogicalProcessorInfoEx` (`GetLogicalProcessorInformationEx`), `GetSystemTimeAsFileTime`, isolated `GetCommandLineA/W` & `GetEnvironmentVariableW`, `FlushInstructionCache`, `.pdata` `RtlLookupFunctionEntry`, `XAudio2Create`, and sandbox-jailed `FindFirstFileW` / `FindNextFileW` / `FindClose` / `GetFileAttributesExW` rejecting traversal and symlink escapes (`86/86` `al-hle` tests PASS).
- **Live Native PE64 Boot-to-GPU (`crates/al-runtime/src/{binder,pe64_boot,bin/al-run}.rs`):** Added `execute_tls_callbacks` (`DLL_PROCESS_ATTACH = 1` before `AddressOfEntryPoint`), expanded `dispatch_iat_call` for Win64 pointer/ABI conventions, and shipped `al-run --self-test-pe64` executing real x86-64 code on live RTX 4060 Ti Vulkan 1.4 hardware (`progress/traces/m8-pe64-boot-hardware.json`).

<svg viewBox="0 0 820 190" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Entry 35 Production PE64 Loader to Live Vulkan Boot Pipeline">
  <rect x="0" y="0" width="820" height="190" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="22" text-anchor="middle" font-family="sans-serif" font-size="12.5" font-weight="bold" fill="#0f172a">Entry #35 — Stage 9 (M8): 8-Section PE64 Loader -&gt; Win64 Boot HLE -&gt; Live RTX 4060 Ti GPU Frame</text>

  <rect x="16" y="38" width="186" height="86" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="109" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#1e3a8a">1. Production PE64 Map</text>
  <text x="109" y="74" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#1d4ed8">ASLR Delta != 0 (.reloc)</text>
  <text x="109" y="89" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#1d4ed8">API-Set -&gt; Canonical DLL</text>
  <text x="109" y="104" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#1d4ed8">W^X RX/RO/RW (0 RWX)</text>
  <text x="109" y="118" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#1e40af">.pdata RtlAddFunctionTable</text>

  <line x1="202" y1="81" x2="224" y2="81" stroke="#475569" stroke-width="1.8"/>
  <polygon points="224,81 217,77 217,85" fill="#475569"/>

  <rect x="224" y="38" width="190" height="86" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
  <text x="319" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#155e75">2. TLS + Native EntryPoint</text>
  <text x="319" y="74" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#0e7490">.tls Callback #1 (Reason=1)</text>
  <text x="319" y="89" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#0e7490">x64 Code -&gt; RX IAT Thunks</text>
  <text x="319" y="104" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#0e7490">Lazy .didat Post-W^X Patch</text>
  <text x="319" y="118" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#155e75">exit_code = 0 (Verified)</text>

  <line x1="414" y1="81" x2="436" y2="81" stroke="#475569" stroke-width="1.8"/>
  <polygon points="436,81 429,77 429,85" fill="#475569"/>

  <rect x="436" y="38" width="182" height="86" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="527" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#166534">3. Win64 Boot HLE Layer</text>
  <text x="527" y="74" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#15803d">LoadLibrary/GetProcAddr(#)</text>
  <text x="527" y="89" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#15803d">SysInfo/Topo/QPC/FILETIME</text>
  <text x="527" y="104" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#15803d">Jailed FindFirstFileW</text>
  <text x="527" y="118" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#166534">OS BCryptGenRandom CSPRNG</text>

  <line x1="618" y1="81" x2="640" y2="81" stroke="#475569" stroke-width="1.8"/>
  <polygon points="640,81 633,77 633,85" fill="#475569"/>

  <rect x="640" y="38" width="164" height="86" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
  <text x="722" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#065f46">4. Live RTX 4060 Ti</text>
  <text x="722" y="74" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#047857">Vk 1.4.357 1280x720 3D</text>
  <text x="722" y="89" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#047857">SSIM 0.999908 | 253 us</text>
  <text x="722" y="104" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#065f46">Audio 800f | 0 Underrun</text>
  <text x="722" y="118" text-anchor="middle" font-family="monospace" font-size="8.6" fill="#065f46">4 XInput | 0 Leaks/Lost</text>

  <rect x="16" y="138" width="788" height="38" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2"/>
  <text x="410" y="161" text-anchor="middle" font-family="monospace" font-size="9" fill="#5b21b6">al-run --self-test-pe64 -&gt; Base 0x000001e5a4740000 (+2.08 TB ASLR) | 16/16 Imports | 0 W^X Viol | rows_lost=0</text>
</svg>

### 35.3 Verified Live Hardware Results (`al-run --self-test-pe64`, `progress/traces/m8-pe64-boot-hardware.json`)

| Check / Subsystem | Observed Output (`RTX 4060 Ti` + Native `x86_64` Windows) |
| :--- | :--- |
| **8-Section PE64 + ASLR + `W^X`** | Base `0x000001e5a4740000` (`delta = +2,080,449,495,040`), `4` relocations (`2` `DIR64`, `2` `ABSOLUTE`), **`0` `W^X` violations** |
| **API-Set, `.tls`, `.pdata` & `.didat`** | **`16`/`16` imports** (`0` unsupported), **`.tls` callback `#1`** (`0x544c5331cafebabe`), **`.pdata` binary search match**, **`.didat` lazily patched** (`0x1e5a47502d0`) post-`W^X` |
| **Native Win64 Execution** | **`exit_code = 0`**, `PID = 32524`, `page = 4096`, `24` CPUs, OS `BCryptGenRandom` non-zero, `User32` `HWND`, `D3D12` Dev/Queue/Fence, `XAudio2`, `GameInput#1` |
| **Live GPU + Spatial Audio + Input** | **Vulkan `1.4.357` `1280×720` `SSIM = 0.999908` (`253 µs`, `0` inv)** · `800` spatial audio frames (`rms = 0.0280`, `0` underruns) · `4` XInput slots · **`0` leaked bytes, `rows_lost = 0`** |

---

## Entry #36 — 2026-12-16: Stage 9 (`M8`) — Live Binary Win64 D3D12 & DXGI COM VTable Bridge to Vulkan 1.4 (`al-run --self-test-d3d12-com`)

> **What We Built in Plain English:** Real Windows DirectX 12 software does not talk to graphics drivers through plain flat C functions — after obtaining a factory (`CreateDXGIFactory2`), a device (`D3D12CreateDevice`), and a serialized root signature (`D3D12SerializeRootSignature`), it makes every GPU call indirectly through C++ COM virtual-method tables (`lpVtbl -> [fn_ptr; N]`). **Entry #36** implements that real binary Win64 COM object layout (`IDXGIFactory4`, `IDXGIAdapter3`, `IDXGISwapChain3`, `ID3D12Device`, `ID3D12CommandQueue`, `ID3D12CommandAllocator`, `ID3D12GraphicsCommandList`, `ID3D12DescriptorHeap`, `ID3D12Resource`, `ID3D12RootSignature`, `ID3D12PipelineState`, `ID3D12Fence`, and `ID3DBlob`) with atomic `IUnknown` reference counting, real hardware VRAM telemetry, and live `D3D12ComBridge -> Vulkan 1.4` translation. We verify it with `al-run --self-test-d3d12-com`: an ASLR-relocatable 6-section PE64 binary executes native x86-64 `mov rax, [rcx]; call [rax + offset]` COM calls to resize a swapchain, map & copy a 3D mesh, record clear + draw + resource barriers, submit and signal a fence, present, and `Release()` all 14 COM objects with **zero leaks, zero validation errors, `SSIM = 0.999908` on RTX 4060 Ti, and `rows_lost = 0`**. Stage 9 (`M8`) remains `in_progress` (`8/10` done) while multi-vendor AMD/Intel/D3D12 community hardware runs land (`#1`, `#3`, `#4`, `#15`).

### 36.1 Binary Win64 DXGI 1.4 & D3D12 COM VTable Bridge (`crates/al-hle/src/d3d12_com.rs`)

- **Binary-Exact `lpVtbl` Layout & Atomic `IUnknown` Dispatch:** Every guest COM pointer points to `#[repr(C)] pub struct GuestComObject { pub lp_vtbl: *const *const c_void, ... }` (`COM_MAGIC` validated on every call), dispatching `QueryInterface`, `AddRef`, and atomic `Release()` (decrementing `live_com_objects` on last ref drop) alongside ABI-accurate `extern "win64"` / `"system"` vtable slots matching public Microsoft Windows SDK `d3d12.h` and `dxgi1_4.h` specifications (including hidden-pointer struct returns on `GetCPUDescriptorHandleForHeapStart`, `GetDesc`, and `GetAdapterLuid`).
- **Live Adapter & Swapchain Fidelity:** `IDXGIFactory4::EnumAdapters1`, `IDXGIAdapter3::GetDesc1`, and `QueryVideoMemoryInfo` pull live GPU capabilities and `VK_EXT_memory_budget` headroom directly from the active Vulkan 1.4 device (or software reference when `--no-gpu` is passed), while `IDXGISwapChain3` supports `CreateSwapChainForHwnd`, `CreateSwapChainForCoreWindow`, `ResizeBuffers` (`640x360 -> 1280x720`), `GetCurrentBackBufferIndex`, `GetBuffer`, and `Present`.
- **`D3D12ComBridge -> Vulkan 1.4` Translation:** Records `ResourceBarrier`, `RSSetViewports`, `RSSetScissorRects`, `OMSetRenderTargets`, `ClearRenderTargetView`, `SetGraphicsRootSignature`, `SetPipelineState`, `IASetPrimitiveTopology`, `IASetVertexBuffers`, `IASetIndexBuffer`, `DrawInstanced`, `DrawIndexedInstanced`, and `Dispatch` into validated `GuestCommandList` batches executed through `execute_d3d12_translated_command_list` (`crates/al-rhi/src/cmd_translate.rs`) and `reference_3d_scene_with_clear_and_mesh_rgba8` (`crates/al-rhi/src/vulkan_3d.rs`), keeping `ID3D12Fence` completion signaled cleanly into `ThreadingRuntime` Win64 event handles.

### 36.2 Compiled PE64 Machine-Code COM Self-Test (`al-run --self-test-d3d12-com`)

<svg viewBox="0 0 820 190" xmlns="http://www.w3.org/2000/svg" width="100%" style="max-width:820px;margin:10px 0;">
  <rect x="0" y="0" width="820" height="190" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="22" text-anchor="middle" font-family="sans-serif" font-size="12.5" font-weight="bold" fill="#0f172a">Entry #36 — Stage 9 (M8): Win64 PE64 Machine Code -&gt; COM lpVtbl -&gt; Vulkan 1.4 (RTX 4060 Ti)</text>

  <rect x="16" y="38" width="184" height="86" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="108" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#1e3a8a">1. Guest PE64 &amp; IAT</text>
  <text x="108" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">6-section ASLR (0 W^X)</text>
  <text x="108" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">CreateDXGIFactory2</text>
  <text x="108" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">D3D12CreateDevice</text>

  <path d="M 200 81 L 218 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="218,76 228,81 218,86" fill="#475569"/>

  <rect x="228" y="38" width="188" height="86" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="322" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#14532d">2. x86-64 lpVtbl Calls</text>
  <text x="322" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">mov rax, [rcx]</text>
  <text x="322" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">call [rax + slot*8]</text>
  <text x="322" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">14 created / 14 released</text>

  <path d="M 416 81 L 434 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="434,76 444,81 434,86" fill="#475569"/>

  <rect x="444" y="38" width="184" height="86" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="536" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#78350f">3. D3D12ComBridge</text>
  <text x="536" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">Map+rep movsb 840B VB</text>
  <text x="536" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">Clear + DrawInstanced</text>
  <text x="536" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">Barriers + Fence Sync</text>

  <path d="M 628 81 L 646 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="646,76 656,81 646,86" fill="#475569"/>

  <rect x="656" y="38" width="148" height="86" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="730" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#4c1d95">4. RTX 4060 Ti Vk 1.4</text>
  <text x="730" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">1280x720 (Wave32)</text>
  <text x="730" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">SSIM 0.999908</text>
  <text x="730" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">0.989ms · 0 leaks</text>

  <rect x="16" y="138" width="788" height="36" rx="5" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1"/>
  <text x="410" y="160" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#0f172a">Verified Live Hardware Result: exit_code=0 · 14/14 COM Release (0 leaks) · 0 validation errors · 0 W^X · rows_lost=0</text>
</svg>

| Verification Gate | Verified Entry #36 Result (`progress/traces/m8-d3d12-com-hardware.json`) |
| :--- | :--- |
| **Native PE64 COM Machine Code** | `6`-section ASLR PE64 (`win64-x86_64-pe64-native-com-vtable`, `2` relocs, `8` IAT imports, `0` W^X violations, `exit_code = 0`) |
| **COM Refcounting & Zero Leaks** | `14` COM interfaces created &amp; `14` released (`IDXGIFactory4`, `IDXGIAdapter3`, `IDXGISwapChain3`, `ID3D12Device`, Queue, Allocator, List, Heap, Resource, RootSig, PSO, Fence, Blob) -> **`0` leaked COM objects** |
| **Adapter &amp; SwapChain Telemetry** | `IDXGIAdapter3::QueryVideoMemoryInfo`: `NVIDIA GeForce RTX 4060 Ti` (`7 GiB` budget); `ResizeBuffers(640x360 -> 1280x720)` + `Present()` (`1` resize, `1` present) |
| **Vulkan 1.4 GPU Execution** | `NVIDIA GeForce RTX 4060 Ti` (`Vk 1.4.357`, `Wave32`, `1280x720`): `1` draw, `2` D3D12 barriers (`PRESENT -> RT -> PRESENT`) -> `5` Vk barriers, **`SSIM = 0.999908`**, **`0.989 ms`**, `0` validation errors, `rows_lost = 0`, PNG visually verified |
| **Workspace &amp; Dual-OS Tooling** | `d3d12_com` tests (`al-hle` incl. `DrawIndexedInstanced` + `al-runtime` native PE64 COM), `clippy --all-targets -- -D warnings`, `test --workspace`, and `xtask devlog-check` / `policy` **PASS** |

---

## Entry #37 — 2026-12-16: Stage 9 (`M8`) — DXBC/DXIL Container Parser -> SPIR-V 1.5 + `ALSC v2` Cache & Live `IXAudio2` / `IGameInput` COM VTables (`al-run --self-test-full-com`)

### Why We Built This Next
Standard Windows x86-64 binaries do not pass hand-written SPIR-V blobs to `CreateGraphicsPipelineState`, nor do they configure audio and controllers through custom emulator callbacks. Compiled D3D12 applications submit binary `DXBC` (Shader Model 4.0/5.0/5.1) or `DXIL` (Shader Model 6.x LLVM bitcode) shader containers inside `D3D12_SHADER_BYTECODE`, call `xaudio2_9.dll!XAudio2Create` to push compressed/PCM waves through COM voice interfaces, and resolve `gameinput.dll` (often imported purely by Ordinal `#1`) to read timestamps and controller state via `IGameInput` and `IGameInputReading` COM vtables. Entry #37 replaces those remaining standalone handles with binary-faithful parsers, translators, and live COM vtable dispatch across graphics, shaders, audio, and controller input in a single unified PE64 guest run.

### 37.1 Pure-Rust DXBC/DXIL Container Parser & SPIR-V 1.5 Lowering (`crates/al-shader/src/dxbc.rs` + `cache.rs`)

- **Strict Container & Chunk Framing:** Parses standard `DXBC` headers (`DXBC` FourCC magic, 16-byte checksum digest, total byte length, chunk count, and bounds-checked chunk offset table), extracting `ISGN` / `OSGN` semantic signatures, `RDEF` resource bindings, `SHEX` / `SHDR` SM4/SM5 bytecode streams, and `DXIL` (`0x4C49_5844`) LLVM bitcode (`0xDEC0_4342`) container headers.
- **SM5.0 Instruction Decoder -> SSA IR -> Vulkan 1.4 SPIR-V 1.5:** Decodes `dcl_input`, `dcl_input_ps`, `dcl_output`, `dcl_output_siv`, `dcl_constantbuffer`, `dcl_resource`, `dcl_sampler`, `dcl_temps`, `dcl_resource_structured`, `dcl_uav_structured`, `dcl_thread_group`, `mov`, `add`, `mul`, `mad`, `dp3`, `dp4`, `min`, `max`, `rsq`, `sample`, `ld_structured`, `store_structured`, `utof`, and `ret`, lowering vertex, pixel, and compute stages cleanly through `al-shader::ir` -> `emit_spirv` -> `validate_spirv` and integrating byte-keyed SHA-256 + LZ77/CRC32 storage (`ALSC v2`) inside `LocalShaderCache::load_or_compile_bytes`.
- **Automatic Pipeline Integration:** `d3d12_com.rs::CreateGraphicsPipelineState` automatically inspects `D3D12_SHADER_BYTECODE` for `DXBC` magic, lowers to `Wave32`/`Wave64` SPIR-V 1.5 matching live adapter capabilities, caches the result in `ALSC v2`, and executes the lowered vertex and fragment shaders directly on Vulkan 1.4.

### 37.2 Live Win64 COM VTables for `IXAudio2` & `IGameInput` (`crates/al-hle/src/audio_input_com.rs` + `binder.rs`)

- **Packed XAudio2 Structs & Non-`IUnknown` Voice VTables:** Follows Windows SDK `#pragma pack(push, 1)` binary layouts for `WaveFormatEx` (`18 B`), `XAudio2VoiceDetails` (`16 B`), `XAudio2Buffer` (`44 B`), and `XAudio2VoiceState` (`20 B`), implementing `IXAudio2` (`IUnknown` + `CreateSourceVoice`, `CreateMasteringVoice`, `StartEngine`, `StopEngine`), `IXAudio2MasteringVoice` (`GetVoiceDetails`, `SetVolume`, `GetVolume`, `DestroyVoice`, `GetChannelMask`), and `IXAudio2SourceVoice` (`SubmitSourceBuffer`, `Start`, `Stop`, `GetState`, `SetFrequencyRatio`, `GetFrequencyRatio`, `DestroyVoice`) wired straight into our 48 kHz `AudioMixerEngine` (supporting 16-bit PCM & 32-bit float mono/stereo with linear resampling and zero underruns).
- **GameInput Ordinal `#1` & COM Reading VTables:** `gameinput.dll` resolves both named `GameInputCreate` and Ordinal `#1` through `binder.rs` to allocate `IGameInput` (`GetCurrentTimestamp`, `GetCurrentReading`) and `IGameInputReading` (`GetInputKind`, `GetSequenceNumber`, `GetTimestamp`, `GetGamepadState`), normalizing buttons, triggers, and thumbsticks from live `InputRuntime` (plus non-clobbering live OS XInput / evdev polling when physical hardware is attached) with atomic `IUnknown` teardown (`0` leaked COM objects).

### 37.3 Unified Full-COM + DXBC Verification (`al-run --self-test-full-com`)

<svg viewBox="0 0 820 190" xmlns="http://www.w3.org/2000/svg" width="100%" style="max-width:820px;margin:10px 0;">
  <rect x="0" y="0" width="820" height="190" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="22" text-anchor="middle" font-family="sans-serif" font-size="12.5" font-weight="bold" fill="#0f172a">Entry #37 — Stage 9 (M8): Unified Win64 COM (DXBC-&gt;SPIR-V + XAudio2 + GameInput #1)</text>

  <rect x="16" y="38" width="184" height="86" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="108" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#1e3a8a">1. Guest PE64 + DXBC</text>
  <text x="108" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">ASLR 6-sec (0 W^X)</text>
  <text x="108" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">VS+PS DXBC in .rdata</text>
  <text x="108" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">Ordinal #1 GameInput</text>

  <path d="M 200 81 L 218 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="218,76 228,81 218,86" fill="#475569"/>

  <rect x="228" y="38" width="188" height="86" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="322" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#14532d">2. DXBC -&gt; ALSC v2</text>
  <text x="322" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">4 DXBC -&gt; SPIR-V 1.5</text>
  <text x="322" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">2 Cold Miss -&gt; 2 Warm Hit</text>
  <text x="322" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">Wave32 RTX 4060 Ti</text>

  <path d="M 416 81 L 434 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="434,76 444,81 434,86" fill="#475569"/>

  <rect x="444" y="38" width="184" height="86" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="536" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#78350f">3. Audio &amp; Input COM</text>
  <text x="536" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">XAudio2 48kHz 480 samp</text>
  <text x="536" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">rms=0.2611 (0 underrun)</text>
  <text x="536" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">GI kind=0x40000 btn=0x5</text>

  <path d="M 628 81 L 646 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="646,76 656,81 646,86" fill="#475569"/>

  <rect x="656" y="38" width="148" height="86" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="730" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#4c1d95">4. Zero-Leak Verdict</text>
  <text x="730" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">SSIM 0.999908 (789us)</text>
  <text x="730" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">D3D12 15/15 (0 leaks)</text>
  <text x="730" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">AI 5/5 COM (0 leaks)</text>

  <rect x="16" y="138" width="788" height="36" rx="5" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1"/>
  <text x="410" y="160" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#0f172a">Verified Live Hardware Result: exit_code=0 · 20/20 COM Release (0 leaks) · 0 val errs · 0 underruns · rows_lost=0</text>
</svg>

| Verification Gate | Verified Entry #37 Result (`progress/traces/m8-full-com-dxbc-hardware.json`) |
| :--- | :--- |
| **Native PE64 Full COM Execution** | `6`-section ASLR PE64 (`native-win64-x86_64`, `2` relocs, `0` W^X violations, `gameinput.dll` Ordinal `#1` resolved, `exit_code = 0`) |
| **DXBC Parser & `ALSC v2` Cache** | `4` DXBC containers lowered (`d3d12_com_vs_dxbc` `11 -> 332` SPIR-V words, `d3d12_com_ps_dxbc` `10 -> 355` words): `2` cold misses -> `2` warm CRC32/LZ77 `ALSC v2` cache hits |
| **Vulkan 1.4 Live GPU Render** | `NVIDIA GeForce RTX 4060 Ti` (`Vk 1.4.357`, `Wave32`, `1280x720`): `1` draw, `2` D3D12 -> `5` Vk barriers, **`SSIM = 0.999908`**, **`789 us`** GPU, `0` validation errors, PNG visually inspected |
| **XAudio2 & GameInput COM** | `IXAudio2` / Mastering / SourceVoice: `48,000 Hz`, `480` samples played, `rms = (0.2611, 0.2611)`, **`0` underruns**; `IGameInput` Ordinal `#1`: `kind = 0x40000`, `buttons = 0x5`, `RT = 1.00` |
| **COM Ownership & Zero Leaks** | `D3D12` `15/15` + `AudioInput` `5/5` COM interfaces created &amp; released cleanly (`0` leaked COM objects, `rows_lost = 0`) |
| **Workspace &amp; Dual-OS Tooling** | `al-shader` (`49`), `al-hle` (`87+2+1`), `al-runtime` (`7+3+1+2+1`), `clippy --all-targets -- -D warnings`, `test --workspace`, and `xtask devlog-check` / `policy` **PASS** |

---

## Entry #38 — 2026-12-16: Stage 9 (`M8`) — Real External Compiled PE64 Execution (`al-run --exec LayerBench.exe`)

### Why We Built This Next
Self-assembled synthetic test binaries inside our own test harness prove individual loader and COM paths in isolation, whereas a **real external compiled Win64 executable** produced independently by Rust/MinGW (`rustc` + LLVM + CRT startup `__tmainCRTStartup` + `.tls` initializers + C constructors + Win32 exception chains) stresses every subtle edge of the PE32+ format and Win64 ABI at once. Entry #38 delivers `al-run --exec <path.exe>` to audit, isolate, relocate, bind, and execute real compiled Windows x86-64 binaries on disk with full `FlightRecorder` telemetry.

### 38.1 Hybrid HLE + Audited Win64 Binder (`crates/al-runtime/src/external_exec.rs` + `bin/al-run.rs`)

- **Cross-Platform Audit Mode (`--inspect-only`) & Strict Mapping:** Parses external PE64 binaries through `al-loader`, enforces strict `W^X` section protections (`never RWX`), applies full `.reloc` ASLR base relocations (`DIR64`/`HIGHLOW`/`ABSOLUTE`), resolves `api-ms-win-*` / `ext-ms-win-*` virtual contracts via `apiset.rs`, prepares static `.tls` templates and `.tls` callbacks, registers `.pdata` unwind tables via `RtlAddFunctionTable`, and scans all executable sections for AMD-ISA instructions (`0` unhandled `#UD` traps).
- **ABI-Exact Call Routing & CRT Data Exports:** Replaces fixed-register wrappers with `26`-byte lock-free `AtomicU64` tail-jump counter stubs (`mov rax, counter; lock inc qword ptr [rax]; mov rax, target; jmp rax`), preserving `5+` stack arguments and `XMM0..3` floating-point returns (`pow`, `exp`, `tanh`, `CreateWindowExW`, `StretchDIBits`). Detects imported CRT data variables (`__initenv`, `_commode`, `_fmode`) via table + `VirtualQuery` executable-page checks so IAT data dereferences read live host globals directly rather than code stubs.
- **Process-Global Guest Isolation (`ExitProcess` / `_onexit` / `VEH` / `FLS` / `.tls`):** Intercepts `d3d12.dll`, `dxgi.dll`, `xaudio2_9.dll`, `gameinput.dll`, `xinput1_4.dll`, `ws2_32.dll` (loopback-sandboxed), and `bcrypt.dll` (`BCryptGenRandom`) through `AnotherLayer` HLE while forwarding standard CRT/Win32 calls cleanly to audited host DLLs (`KERNEL32.dll`, `USER32.dll`, `GDI32.dll`, `ole32.dll`, `msvcrt.dll`, `ntdll.dll`, `bcryptprimitives.dll`). Executes the guest inside an isolated OS thread with an expanded `gs:[0x58]` TLS array preserving all pre-loaded system DLL slots (such as `msctf.dll`), isolates guest `msvcrt!_onexit`/`atexit`/`_cexit`/`signal` callbacks so the shared CRT never jumps into an unmapped guest image on host shutdown, auto-unregisters guest `VEH`/`SetUnhandledExceptionFilter`/`FlsAlloc` registrations before `VirtualFree`, and intercepts `ExitProcess` / `msvcrt!exit` / `abort` cleanly while returning the exact guest exit code.

### 38.2 Extended `D3D12` COM Surface & Native Resolver Coverage (`crates/al-hle/src/d3d12_com.rs` + `resolver.rs`)

- **Device Feature, Placement & Copy Operations:** Added `ID3D12Heap`, `ID3D12QueryHeap`, `ID3D12CommandSignature`, `ID3D12Device::CheckFeatureSupport` (`OPTIONS`, `FEATURE_LEVELS`, `OPTIONS1`, `OPTIONS5`), `GetResourceAllocationInfo` (`4 KiB` small-resource alignment), `GetCopyableFootprints`, `CreateHeap`, `CreatePlacedResource` (aliased & offset placement), `CreateQueryHeap`, `CreateCommandSignature`, `ID3D12Device5::GetRaytracingAccelerationStructurePrebuildInfo`, `CopyBufferRegion`, `CopyTextureRegion`, `CopyResource`, `AliasingBarrier`, CPU texture backing + `ClearRenderTargetView` sync, Windows OS `SetEvent` fallback in `ID3D12Fence::SetEventOnCompletion`, and live surge VRAM tracking (`placed_heap` + `tracked_vram_used_bytes`).
- **Additional Win32 DLL Support:** Added `bcryptprimitives.dll` (`ProcessPrng`) and `d3dcompiler_47.dll` / `46` / `43` to `al-hle::resolver::is_native_win32_dll`, reducing unresolved imports on real compiled Rust/MinGW binaries to `0`.

### 38.3 Live RTX 4060 Ti Verification on Independent PE64 Binary (`LayerBench.exe`)

<svg viewBox="0 0 820 190" xmlns="http://www.w3.org/2000/svg" width="100%" style="max-width:820px;margin:10px 0;">
  <rect x="0" y="0" width="820" height="190" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="22" text-anchor="middle" font-family="sans-serif" font-size="12.5" font-weight="bold" fill="#0f172a">Entry #38 — Stage 9 (M8): External Compiled PE64 Execution (al-run --exec LayerBench.exe)</text>

  <rect x="16" y="38" width="188" height="86" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="110" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#1e3a8a">1. External PE64 (1.56 MB)</text>
  <text x="110" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">9 W^X sec · 1,022 reloc</text>
  <text x="110" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">2 .tls cb · 1,389 .pdata</text>
  <text x="110" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">10 DLLs / 200 sym (0 unres)</text>

  <path d="M 204 81 L 222 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="222,76 232,81 222,86" fill="#475569"/>

  <rect x="232" y="38" width="188" height="86" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="326" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#14532d">2. Hybrid HLE + Binder</text>
  <text x="326" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">41 HLE + 159 Host Bind</text>
  <text x="326" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">1,179 HLE · 1.49M Host Calls</text>
  <text x="326" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">7 LoadLib · 68 GetProcAddr</text>

  <path d="M 420 81 L 438 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="438,76 448,81 438,86" fill="#475569"/>

  <rect x="448" y="38" width="176" height="86" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="536" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#78350f">3. RTX 4060 Ti Live HLE</text>
  <text x="536" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">Suites 01-05,07,08: 100%</text>
  <text x="536" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">05 D3D12 COM: 12/12 PASS</text>
  <text x="536" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">06 SM5 HLSL: 2/15 (Honest)</text>

  <path d="M 624 81 L 642 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="642,76 652,81 642,86" fill="#475569"/>

  <rect x="652" y="38" width="152" height="86" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="728" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#4c1d95">4. Verdict &amp; Gap Log</text>
  <text x="728" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">HLE: 7/8 Suites (73/86)</text>
  <text x="728" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">Host-DX: 8/8 (86/86 OK)</text>
  <text x="728" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">0 W^X · rows_lost = 0</text>

  <rect x="16" y="138" width="788" height="36" rx="5" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1"/>
  <text x="410" y="160" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#0f172a">Verified Live Hardware Result: 200/200 Imports Resolved · 73/86 Full HLE Checks (5.79s) · 86/86 --host-dx Checks · rows_lost = 0</text>
</svg>

| Verification Gate | Verified Entry #38 Result (`progress/traces/m8-external-pe64-exec-hardware.json`) |
| :--- | :--- |
| **External PE64 Mapping (`LayerBench.exe`)** | `1,558,668` B (`1.56 MB`), `9` `W^X` sections (`.text:RX` `.data:RW` `.rdata/.pdata/.xdata/.idata/.reloc:R` `.bss/.tls:RW`), ASLR base `0x000002102c5b0000` (`1,022` relocs), `2` `.tls` callbacks, `1,389` `.pdata` functions, `0` `W^X` violations |
| **Hybrid HLE + Audited Win64 Binder** | `10` DLLs / `200` symbols (`41` HLE + `159` host-forwarded + **`0` unresolved**), `7` dynamic `LoadLibraryW`, `68` `GetProcAddress`, **`1,179` HLE calls + `1,487,955` host-forwarded calls**, clean `msvcrt_exit` (`wall = 5,791.3 ms`, `rows_lost = 0`) |
| **Suites `01`–`05`, `07`–`08` (Full HLE)** | **7/7 Suites (`71/71` checks) PASS** on RTX 4060 Ti: `01_pe64_loader_tls` (`10/10`), `02_cpu_threads_sync` (`10/10`, `48` workers), `03_exceptions_veh_guard` (`9/9`, `PAGE_GUARD` + `VEH`), `04_vfs_async_streaming` (`10/10`, `64`-slot IOCP), **`05_d3d12_dxgi_com` (`12/12` via `D3D12ComBridge -> Vulkan 1.4`)**, `07_audio_spatial_48k` (`9/9`), `08_input_window_pacing` (`11/11`) |
| **Suite `06` Full-Scene SM5 HLSL Audit** | **Full HLE (`2/15` PASS):** `indirect_draw_bounds_safety` &amp; `hud_overlay_live_composite` PASS; remaining `13` full-scene HLSL checks bounded cleanly &amp; logged exact next SM5 gaps (`0x020`, `0x02f`, `0x00e`, `0x048`, `0x031`, compute `vThreadID` vs `Input`). **Diagnostic `--host-dx`: `8/8` suites / `86/86` checks PASS** (`1280x720` `SSIM = 0.9996`, `4K` `400.6 FPS`; post-report OS `LdrShutdownThread` TLS teardown hits `0xC0000374` on dynamic host `nvwgf2umx`) |
| **Workspace &amp; Dual-OS Tooling** | `al-hle` (`87+2+1`), `al-runtime` (`10+3+1+2+1`), `clippy --workspace --all-targets -- -D warnings`, `test --workspace`, and `xtask devlog-check` / `policy` **PASS** |

---

## Entry #39 — 2026-12-16: Stage 9 (`M8`) — Full SM5 DXBC->SPIR-V Compiler, Persistent Vulkan 1.4 D3D12 Bridge & 86/86 Full-HLE External PE64 Pass (`LayerBench.exe`)

### Why We Built This Next
Entry #38 proved `AnotherLayer` could load, relocate, isolate, and execute an external compiled Win64 binary (`LayerBench.exe`) with `0` unresolved imports and `0` `W^X` violations. Under full HLE translation (`host_dx_passthrough = false`), however, real multi-pass 3D DirectX 12 shaders compiled by Microsoft `FXC` (`d3dcompiler_47.dll`) immediately exposed three deep architectural gaps:
1. Missing Shader Model 5 (`SM4.0`/`5.0`/`5.1`) binary instructions (`discard`, `rcp`, `frc`, `sincos`, `round_*`, bitfield `bfe`/`bfi`/`bfrev`/`countbits`/`firstbit_*`, `frexp`/`ldexp`, explicit-LOD/comparison sampling, `ld_structured`/`store_structured`, thread-group sync barriers, and compute system-value registers such as `vThreadID` and `vThreadGroupID`).
2. Single-pass static layout translation in `D3D12ComBridge` that did not persist `VkImage` layouts across consecutive `ExecuteCommandLists` submissions, multi-mip uploads/readbacks, or depth-to-SRV shadow map transitions.
3. Unimplemented root-signature parsing (`D3D12Serialize*RootSignature`) and descriptor table/constant/view slots (`CBV`/`SRV`/`UAV`/`DSV`/`Sampler`, `CreateComputePipelineState`, `EndQuery`/`ResolveQueryData`, `ExecuteIndirect`).

Entry #39 eliminates every one of those translation gaps inside `al-shader`, `al-rhi`, `al-hle`, and `al-runtime` without touching `LayerBench.exe` or bypassing Vulkan — taking full-HLE compatibility from `73/86` straight to **`86/86` (`8/8` suites PASS)** on live RTX 4060 Ti hardware.

### 39.1 Complete SM4.0/5.0/5.1 DXBC -> SPIR-V 1.5 Compiler (`crates/al-shader/src/sm5_spirv.rs`)

- **Bit-Exact 32-Bit Register Shadow Architecture:** Every DXBC temporary (`r#`), input (`v#`), output (`o#`), indexable temporary (`x#`), and thread-group shared memory (`g#`) array uses uniform `4`-component `u32` vectors (`v4u32`), bitcasting (`OpBitcast`) between `f32`, `i32`, and `u32` as demanded by each SM5 instruction so floating-point negative-zero preservation (`-0.0 = 0x80000000`), bitfield packing (`ubfe`, `ibfe`, `bfi`, `bfrev`, `countbits`, `firstbit_hi`, `firstbit_lo`), and IEEE `frexp`/`ldexp` behave identically on the GPU.
- **Full Opcode & Control-Flow Coverage:** Lowered all `61` real `FXC` instructions encountered across vertex, pixel, and compute stages (`0x000..0x093`, including `discard` -> `OpKill` before structured returns, `sincos`, `rcp`, `frc`, `round_ne`/`ni`/`pi`/`z`, `ushr`, `xor`, `not`, `ftou`, `umin`/`umax`/`imin`/`imax`/`imad`, `sample_l`, `sample_c`, `sample_c_lz`, `sample_b`, `ld_structured`/`store_structured` with byte-offset addressing, and `sync` -> `OpControlBarrier` workgroup + TGSM memory barrier), structured `if`/`else`/`endif` and `loop`/`endloop`/`breakc`, plus SM5 compute registers (`vThreadID`, `vThreadGroupID`, `vThreadIDInGroup`, `vThreadIDInGroupFlattened`).
- **Collision-Free Descriptor Layout & `ALSC v2` Persistence:** Assigns deterministic Set `0` Vulkan bindings (`b# -> 0..15`, `t# -> 16..47`, `s# -> 48..63`, `u# -> 64..79`) and stores full `bindings` + `ISGN`/`OSGN` signature metadata inside `CompiledDxbcShader` on both cold compiles and warm `ALSC v2` disk cache hits (`20/20` real `FXC` containers compiled with `0` errors; `51/51` `al-shader` unit tests PASS).

### 39.2 Persistent Multi-Pass Vulkan 1.4 Executor (`crates/al-rhi/src/d3d12_vk_exec.rs`)

- **Live Resource & Image Layout State Machine:** Replaces single-shot scene submission with persistent `GpuBufferRes` and `GpuImageRes` lifetimes keyed by D3D12 resource ID across `CreateCommittedResource`, `CreatePlacedResource`, multiple `ExecuteCommandLists` submissions, and deterministic COM `Release()` teardown. Each `GpuImageRes` tracks its live `current_layout` and cached per-mip `VkImageView` handles so `VK_IMAGE_LAYOUT_UNDEFINED` / `TRANSFER_DST` / `COLOR_ATTACHMENT` / `DEPTH_STENCIL_ATTACHMENT` / `SHADER_READ_ONLY` / `TRANSFER_SRC` transitions always match actual Vulkan state with `0` barrier validation errors.
- **Format, Viewport & Multi-Pass Fidelity:** Supports `RGBA16F` HDR targets, `R32_FLOAT` / `R32_UINT`, `RGBA8_UNORM` / `SRGB`, `BGRA8_UNORM`, and `D32_SFLOAT` depth targets re-bound as sampled shadow maps (`VK_IMAGE_ASPECT_DEPTH_BIT`), multi-mip `vkCmdCopyBufferToImage` / `vkCmdCopyImageToBuffer` with `bufferRowLength = row_pitch / bpp`, negative-height Vulkan viewport flipping with swapped front-face winding, full rasterizer/depth-stencil/blend states, compute `vkCmdDispatch`, and `vkCmdDrawIndexedIndirect` (`111+5+1` `al-rhi` tests PASS).

### 39.3 Root Signatures, Descriptor VTables & Multi-Batch Sync (`crates/al-hle/src/d3d12_com.rs`)

- **Win64 `ALRS` v2 Binary Root Signature Codec (`external_exec.rs` + `d3d12_com.rs`):** Parses `D3D12_ROOT_SIGNATURE_DESC` (`1_0` and `1_1` versioned descriptors, descriptor tables with `APPEND` offsets, 32-bit root constants, inline CBV/SRV/UAV views, and `52`-byte static samplers) directly in guest memory and serializes a compact binary `ALRS` v2 blob decoded by `ID3D12Device::CreateRootSignature`.
- **Expanded COM Surface & Dual Path Routing:** Implemented `CreateComputePipelineState` (`11`), `CreateConstantBufferView` (`17`), `CreateShaderResourceView` (`18`), `CreateUnorderedAccessView` (`19`), mip-aware `CreateRenderTargetView` (`20`) / `CreateDepthStencilView` (`21`), `CreateSampler` (`22`), `CopyDescriptors` (`23`), `CopyDescriptorsSimple` (`24`), and `ID3D12GraphicsCommandList` slots `ClearState` (`11`), `SetDescriptorHeaps` (`28`), `SetComputeRootSignature` (`29`), `Set*RootDescriptorTable` (`31..32`), `Set*Root32BitConstant(s)` (`33..36`), `Set*RootCBV/SRV/UAV` (`37..42`), `OMSetRenderTargets` DSV (`46`), `ClearDepthStencilView` (`47`), subresource-aware `CopyTextureRegion` (`16`), `EndQuery`/`ResolveQueryData` (`53..54`), and `ExecuteIndirect` (`59`). Automatically routes multi-pass D3D12 workloads through `D3d12VkExecutor` with live `UPLOAD`->GPU and GPU->`READBACK` synchronization while keeping existing `SSIM = 1.000000` oracle self-tests intact (`87+2+1` `al-hle` and `10+3+1+2+1` `al-runtime` tests PASS).

### 39.4 Live RTX 4060 Ti Full-HLE Proof (`8/8` Suites, `86/86` Checks PASS, `host_dx_passthrough = false`)

<svg viewBox="0 0 820 190" xmlns="http://www.w3.org/2000/svg" width="100%" style="max-width:820px;margin:10px 0;">
  <rect x="0" y="0" width="820" height="190" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="22" text-anchor="middle" font-family="sans-serif" font-size="12.5" font-weight="bold" fill="#0f172a">Entry #39 — Stage 9 (M8): Full-HLE External PE64 Execution on RTX 4060 Ti (86/86 Checks PASS)</text>

  <rect x="16" y="38" width="188" height="86" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="110" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#1e3a8a">1. LayerBench.exe (PE64)</text>
  <text x="110" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">1,558,668 B · 9 W^X sec</text>
  <text x="110" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">200/200 sym (0 unres)</text>
  <text x="110" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">host_dx_passthrough=false</text>

  <path d="M 204 81 L 222 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="222,76 232,81 222,86" fill="#475569"/>

  <rect x="232" y="38" width="188" height="86" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="326" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#14532d">2. SM5 DXBC -&gt; SPIR-V</text>
  <text x="326" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">61 FXC ops + TGSM sync</text>
  <text x="326" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">Set 0 b#/t#/s#/u# exact</text>
  <text x="326" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">101 ALSC v2 warm hits</text>

  <path d="M 420 81 L 438 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="438,76 448,81 438,86" fill="#475569"/>

  <rect x="448" y="38" width="188" height="86" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="542" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#78350f">3. D3D12 -&gt; Vulkan 1.4</text>
  <text x="542" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">ALRS v2 + CBV/SRV/UAV/DSV</text>
  <text x="542" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">Persistent VkImageLayout</text>
  <text x="542" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">76 CmdLists · 0 HLE errs</text>

  <path d="M 636 81 L 654 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="654,76 664,81 654,86" fill="#475569"/>

  <rect x="664" y="38" width="140" height="86" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="734" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#4c1d95">4. Live Verdict</text>
  <text x="734" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">8/8 Suites PASS</text>
  <text x="734" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">86/86 Checks PASS</text>
  <text x="734" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">720p SSIM 0.9996</text>

  <rect x="16" y="138" width="788" height="36" rx="5" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1"/>
  <text x="410" y="160" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#0f172a">Verified Live Hardware Result (RTX 4060 Ti): exit_code = 0 · 86/86 Full-HLE Checks · 4K = 349.1 FPS (SSIM 0.9819) · rows_lost = 0</text>
</svg>

| Verification Gate | Verified Entry #39 Result (`progress/traces/m8-external-pe64-exec-hardware.json`) |
| :--- | :--- |
| **External PE64 Full-HLE Execution** | `al-run --exec LayerBench.exe` (`host_dx_passthrough = false`): **`exit_code = 0`**, ASLR base `0x0000021c8e810000`, `1,022` relocs, `2` `.tls` callbacks, `1,389` `.pdata` functions, `0` `W^X` violations, `0` unresolved imports (`41` HLE + `159` host), **`1,273` HLE calls** (`0` stubbed, `0` unhandled, **`error_count = 0`**, `fault_count = 0`) + `1,415,979` host calls, `rows_lost = 0`, `wall = 6,976.25 ms` |
| **Suites `01`–`08` Conformance** | **`8/8` Suites / `86/86` Checks PASS** (`5,596.41 ms`): `01_pe64_loader_tls` (`10/10`), `02_cpu_threads_sync` (`10/10`), `03_exceptions_veh_guard` (`9/9`), `04_vfs_async_streaming` (`10/10`), `05_d3d12_dxgi_com` (`12/12`), **`06_3d_scene_rendering_shaders` (`15/15`)**, `07_audio_spatial_48k` (`9/9`), `08_input_window_pacing` (`11/11`) |
| **Live 3D Scene, Compute & 4K Matrix** | `pbr_scene_1280x720` **`SSIM = 0.9996`** (`SHA-256 = d5d1401c25fc1b39ee24d4539bdf7e4fbe52e3ba5351962782e595aff15830fc`, visually verified in [`m8_external_layerbench_rtx4060ti.png`](../progress/renders/m8_external_layerbench_rtx4060ti.png)), bit-exact GPU math (`-0.0=0x80000000`, `bfe/bfi`, `frexp/ldexp`), `Wave32`/`Wave64` ballot parity, `5`-mip chain, `1024x1024` `D32` shadow map, `EASU+RCAS`, `SSAO+SSR+VolFog+TAA+Bloom`, `720p..4K` matrix (**`4K = 349.1 FPS`**, `1% Low 342.8` / `SSIM = 0.9819`), `101` warm `ALSC v2` hits |
| **Full Workspace Suite & Policy** | `cargo +1.98.1-x86_64-pc-windows-gnu fmt --all -- --check`, `clippy --workspace --all-targets -- -D warnings` (`0` warnings), **`324` workspace tests** (`al-core 9`, `al-loader 18`, `al-shader 51`, `al-rhi 111+5+1`, `al-hle 87+2+1`, `al-bench 12+3`, `al-runtime 10+3+1+2+1`, `xtask 7`), `0` external crates, `xtask policy` &amp; `devlog-check` **PASS** |

---

## Entry #40 — 2026-12-16: Stage 9 (`M8`) — Live OS Windowed Swapchain Bridge (`DXGI 1.4 -> Vulkan 1.4`), General-Purpose SM6 DXIL LLVM Bitcode -> SPIR-V 1.5 Lowering & Placed/Aliased Heaps + Cross-Queue Timeline Fences

### Why We Built This Next
Entry #39 proved unmodified compiled Win64 binaries (`LayerBench.exe`) pass `8/8` suites and `86/86` checks offscreen under full HLE translation using `SM5` (`FXC`) shaders. Closing the gap to `AnotherLayer Build 1` Alpha for arbitrary modern compiled Win64 / D3D12 binaries required three general-purpose capabilities:
1. **Live OS Windowed Presentation for External Binaries:** Forwarding `IDXGIFactory4::CreateSwapChainForHwnd`, `IDXGISwapChain3::GetBuffer`, `GetCurrentBackBufferIndex`, `ResizeBuffers` (including `0x0` minimized survival and window restore), and `Present` onto a real live Vulkan 1.4 OS swapchain (`VK_KHR_win32_surface` on Windows, `VK_KHR_xcb_surface` / headless fallback on Linux CI).
2. **Shader Model 6 (`DXIL`) Bitcode Support:** Parsing LLVM 3.7 bitcode containers inside `DXIL` DXBC chunks and lowering `SM6.x` vertex, pixel, and compute programs directly into `SPIR-V 1.5` persisted inside `ALSC v2`.
3. **Genuine Sub-Allocated Placed/Aliased Heaps & Cross-Queue Timeline Sync:** Backing `ID3D12Device::CreateHeap` + `CreatePlacedResource` + `AliasingBarrier` with sub-allocated `VkDeviceMemory` offsets (honoring `vkGetImageMemoryRequirements` while preserving `4 KiB` small-texture alignment rules) and synchronizing `DIRECT`, `COMPUTE`, and `COPY` queues with `VK_KHR_timeline_semaphore`.

### 40.1 Pure-Rust SM6 DXIL LLVM Bitcode -> SPIR-V 1.5 Lowerer (`crates/al-shader/src/dxil.rs`)

- **Zero-Dependency Bitstream Reader:** Implemented a complete pure-`std` LLVM 3.7 bitcode parser handling `DXIL` chunks embedded in `DXBC` containers (`BC\xc0\xde` bitcode magic, variable-width VBR, Fixed, Char6, and Blob abbreviations, `BLOCKINFO_BLOCK`, `TYPE_BLOCK`, `CONSTANTS_BLOCK`, `FUNCTION_BLOCK`, and `METADATA_BLOCK`) with strict bounds and malformed-bitstream rejection tests.
- **Standard `dx.op.*` Lowering & `ALSC v2` Integration:** Lowers `loadInput`, `storeOutput`, `cbufferLoadLegacy`, `dot2`/`dot3`/`dot4`, unary/binary/tertiary float and integer math, `sample`/`sampleLevel`, `threadId`/`groupId`, and `bufferLoad`/`bufferStore` into Set `0` `SPIR-V 1.5` words seamlessly compiled on live Vulkan 1.4 and cached on disk via `ALSC v2` (`59/59` `al-shader` unit tests PASS across valid SM6 VS/PS/CS modules and malformed bitcode inputs).

### 40.2 Live OS Windowed Swapchain, Placed Heaps & Timeline Fences (`wsi_presenter.rs`, `d3d12_vk_exec.rs`, `d3d12_com.rs`)

- **Reusable `LiveVkSwapchain` Presenter (`wsi_presenter.rs`):** Supports external host `HWND` handles (`GetClientRect`/`AdjustWindowRectEx`/`SetWindowPos`) and managed OS windows (`VK_KHR_win32_surface` / Linux XCB / headless CI fallback), automatic `VK_IMAGE_USAGE_TRANSFER_DST_BIT` blit vs fullscreen textured quad fallback, clean `0x0` minimize survival without device loss, and multi-frame backbuffer rotation across live `ResizeBuffers` transitions (`crates/al-rhi/src/d3d12.rs` left untouched for `@Duty188` on Issue `#3`).
- **Sub-Allocated `VkDeviceMemory` Heaps & `VK_KHR_timeline_semaphore` (`d3d12_vk_exec.rs` + `d3d12_com.rs`):** `CreateHeap` + `CreatePlacedResource` + `AliasingBarrier` sub-allocate real `VkDeviceMemory` offsets (preserving `4 KiB` small-texture alignment reporting in `GetResourceAllocationInfo` on RTX 4060 Ti), while `DIRECT`, `COMPUTE`, and `COPY` `ID3D12CommandQueue::Signal` / `Wait` + `ID3D12Fence::SetEventOnCompletion` drive real Vulkan timeline semaphores with `0` validation errors and `0` leaks.

### 40.3 Live RTX 4060 Ti Windowed Swapchain, SM6 DXIL & External PE64 Proof

<svg viewBox="0 0 820 190" xmlns="http://www.w3.org/2000/svg" width="100%" style="max-width:820px;margin:10px 0;">
  <rect x="0" y="0" width="820" height="190" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="410" y="22" text-anchor="middle" font-family="sans-serif" font-size="12.5" font-weight="bold" fill="#0f172a">Entry #40 — Stage 9 (M8): Live OS Windowed DXGI -&gt; Vulkan 1.4 + SM6 DXIL + Cross-Queue Timeline Sync</text>

  <rect x="16" y="38" width="188" height="86" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="110" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#1e3a8a">1. SM6 DXIL Bitcode</text>
  <text x="110" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">LLVM 3.7 Bitstream</text>
  <text x="110" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">dx.op.* -&gt; SPIR-V 1.5</text>
  <text x="110" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">4 lowered · 2 ALSC hits</text>

  <path d="M 204 81 L 222 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="222,76 232,81 222,86" fill="#475569"/>

  <rect x="232" y="38" width="188" height="86" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="326" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#14532d">2. Placed Heap + Copy Q</text>
  <text x="326" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">VkDeviceMemory Aliasing</text>
  <text x="326" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">4 KiB Small-Tex Align</text>
  <text x="326" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">69/69 Timeline Fences</text>

  <path d="M 420 81 L 438 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="438,76 448,81 438,86" fill="#475569"/>

  <rect x="448" y="38" width="188" height="86" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="542" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#78350f">3. Win32 VkSwapchain</text>
  <text x="542" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">68 Live Frames (Mailbox)</text>
  <text x="542" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">0x0 Minimize Survival</text>
  <text x="542" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">720p-&gt;540p-&gt;720p OK</text>

  <path d="M 636 81 L 654 81" stroke="#475569" stroke-width="1.8" fill="none"/>
  <polygon points="654,76 664,81 654,86" fill="#475569"/>

  <rect x="664" y="38" width="140" height="86" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="734" y="57" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#4c1d95">4. Live Verdict</text>
  <text x="734" y="75" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">217,026 FG Pixels</text>
  <text x="734" y="90" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">LayerBench 86/86</text>
  <text x="734" y="105" text-anchor="middle" font-family="monospace" font-size="9.2" fill="#1e293b">0 Errors · 0 Leaks</text>

  <rect x="16" y="138" width="788" height="36" rx="5" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1"/>
  <text x="410" y="160" text-anchor="middle" font-family="sans-serif" font-size="10.2" font-weight="bold" fill="#0f172a">RTX 4060 Ti Verified: 68 Live Window Frames (VK_KHR_win32_surface) + 86/86 External Full-HLE Checks + PR #24 Merged</text>
</svg>

| Verification Gate | Verified Entry #40 Result |
| :--- | :--- |
| **Live OS Windowed DXGI -&gt; Vulkan 1.4** | `al-run --self-test-dxgi-window` on RTX 4060 Ti (`WindowsWin32`, `is_headless_fallback = false`, `VK_FORMAT_44`, `Mailbox`, `wall = 437.98 ms`): **`68` live frames / `70` COM `Present`s**, `3` `ResizeBuffers` (`0x0` minimize survival + `1280x720 -> 960x540 -> 1280x720` recreates), `4` SM6 DXIL shaders lowered (`2` cold + `2` `ALSC v2` hits), `2` aliased placed-heap bindings (`0` fallbacks), `69/69` cross-queue timeline fences completed, **`217,026` textured foreground pixels** visually verified in [`m8_dxgi_vk_window_rtx4060ti.png`](../progress/renders/m8_dxgi_vk_window_rtx4060ti.png), `0` validation/runtime errors, `0` leaks, `rows_lost = 0` (`progress/traces/m8-dxgi-vk-window-hardware.json`) |
| **External PE64 Re-Verification (`LayerBench.exe`)** | `al-run --exec LayerBench.exe` (`host_dx_passthrough = false`): **`8/8` Suites &amp; `86/86` Checks PASS**, `exit_code = 0`, `1,357` HLE + `1,369,407` host calls, `0` unresolved imports, `0` `W^X` violations, `0` HLE errors, `1280x720` `SSIM = 0.9996`, `4K = 348.6 FPS` / `SSIM = 0.9819` |
| **Community PR `#24` &amp; Attribution** | Merged PR `#24` (`02dd898` by [`@PEVsufferer`](https://github.com/PEVsufferer): RDNA2 ISA opcode/field fixes verified on Win11 RTX 3060 Ti + synthetic input isolation), dual-OS CI `49780298017` &amp; backup `49781831934` **PASS** |

---

## Entry #41 — 2026-12-16: Stage 9 (`M8`) Finale — `AnotherLayer Build 1`, Live Interactive Windowed PE64, 720p–4K Matrix & Build 2 Stage 1 Foundations

With offscreen swapchain, placed heaps, timeline semaphores, and initial SM6.x DXIL lowering proven in Entry #40, **Entry #41** closes Stage 9 (`M8`) and launches **AnotherLayer Build 1** (`build-1`) as a public cross-platform beta release, while opening **Build 2 Stage 1** (`10f24c6`).

In plain English, an external Windows Direct3D 12 application can now open a real desktop window, render live Vulkan frames onto it, resize cleanly, save frame captures via `--capture <png>`, and scale smoothly from 720p to 4K with hardware ray tracing enabled. At the same time, automated GitHub release packaging builds signed archives for both Windows and Linux straight from public source code.

### Key Architectural Upgrades & Results

1. **Live Interactive Windowed External PE64 Execution (`crates/al-rhi/src/wsi_presenter.rs`, `crates/al-hle/src/d3d12_com.rs`, `crates/al-runtime/src/{external_exec,bin/al-run}.rs`):**
   - Wired Win32 `HWND` creation and `IDXGIFactory4::CreateSwapChainForHwnd` / `GetCurrentBackBufferIndex` / `ResizeBuffers` / `Present` onto `LiveVkSwapchain` (`VK_KHR_win32_surface` with `HINSTANCE` fallback), with bounded exit (`--max-frames <N>` posting `WM_CLOSE` after `N` presents), swapchain readback (`--capture <png>`), and `m8_windowed_exec` trace telemetry.
   - Live RTX 4060 Ti (`host_dx_passthrough=false`): interactive `--max-frames 60` presented `60` live 1280x720 Mailbox frames (`exit_code=0`, `0` HLE errors, `0` COM leaks, `921,600` non-black px), alongside 1080p `--rt full` and `VK_LAYER_KHRONOS_validation` passes.
   - Full 720p–4K Native DX12 vs AnotherLayer Vulkan 1.4 benchmark matrix (`progress/traces/m8-entry41-windowed-exec-hardware.json`) passed `8/8` suites and `86/86` checks with matching SSIM (`0.9996`): **RT OFF** `2849.7 vs 2215.3 FPS` (720p), `1449.1 vs 1228.9` (1080p), `863.4 vs 739.4` (1440p), `394.5 vs 351.6` (4K); **RT ON** `2371.5 vs 1835.5` (720p), `1170.4 vs 1011.8` (1080p), `685.2 vs 634.2` (1440p), `314.5 vs 297.0` (4K) — holding **89–94% of native Direct3D 12 throughput at 4K**.
2. **Automated Cross-Platform Release Packaging & `AnotherLayer Build 1` (`.github/workflows/release.yml`, `xtask/src/main.rs`):**
   - Added `.github/workflows/release.yml` gated on `xtask policy` + `xtask devlog-check`, producing `--release --locked` archives (`AnotherLayer-<tag>-windows-x86_64.zip`, `AnotherLayer-<tag>-linux-x86_64.tar.gz`, and `SHA256SUMS.txt`). Tagged `build-1` (`347/347` workspace tests PASS across all 8 crates, `0` external crates in `Cargo.lock`).
3. **Build 2 Stage 1 Foundations (`10f24c6`):**
   - Added `ExecuteIndirect` (`ID3D12GraphicsCommandList::ExecuteIndirect`, `ID3D12CommandSignature`), Win64 fibers + `VirtualAlloc2` placeholders, DirectStorage COM streaming (`crates/al-hle/src/dstorage_com.rs`), and expanded SM6 DXIL routing across `crates/al-hle/`, `crates/al-rhi/`, `crates/al-runtime/`, and `crates/al-shader/`.

---

## Entry #42 — 2026-12-16: Build 2 Stage 2 — 102/102 `LayerBench v0.4.0` Checks, Heavy Citadel 2.28M-Triangle Adaptive Benchmark & Core Vulkan Robustness

Commit [`3078719`](https://github.com/Androtim/AnotherLayer/commit/3078719) advances runtime compatibility to **`LayerBench v0.4.0`** (Heavy & Extreme presets, adaptive VRAM pressure sweeps, and instanced GPU draw pipelines) with **102/102 checks PASS** on live RTX 4060 Ti hardware (`progress/traces/m8-entry42-heavy-v04-hardware.json`).

1. **SM5 Integer Lowering & Per-Instance Vertex Input Rates (`crates/al-shader/src/{dxbc,sm5_spirv,spirv}.rs`, `crates/al-hle/src/d3d12_com.rs`, `crates/al-rhi/src/d3d12_vk_exec.rs`):**
   - Implemented SM5 integer instructions (`imul`, `umul`, `umad`, `ishl`, `ineg`) plus `OpUMulExtended`/`OpSMulExtended` validation and `ISGN` `uvec4`/`ivec4` input signatures, and propagated `D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA` -> `VK_VERTEX_INPUT_RATE_INSTANCE`.
2. **VRAM Accounting, 1 GiB Resource Backing & Core Vulkan Safety Features (`crates/al-rhi/src/vulkan.rs`, `crates/al-hle/src/d3d12_com.rs`):**
   - Skipped redundant CPU mirrors for `DEFAULT`-heap GPU resources up to 1 GiB, deduplicated `query_live_vram` against materialized Vulkan allocations, and enabled core D3D12-baseline `VkPhysicalDeviceFeatures` (`robustBufferAccess`, `multiDrawIndirect`, `drawIndirectFirstInstance`).
3. **Verified Live RTX 4060 Ti `LayerBench v0.4.0` Telemetry (`host_dx_passthrough=false`):**
   - **Suite & Memory Verification:** `9/9` suites, `102/102` checks **PASS** (`exit_code=0`, `0` HLE errors, `rows_lost=0`, `SSIM=0.9996`, adaptive VRAM pressure ramp `3535 -> 3405 -> 3535 MiB`).
   - **Heavy Adaptive 1080p Interactive & 1080p–4K Matrix:** `45` live `1920x1080` Win32 Mailbox frames (`2.28M` triangles/frame across `33` `ExecuteIndirect` batches, `5569/6965 MiB = 80.0%` VRAM, `0` COM leaks) and pixel-matched scaling (`1080p 151.3 vs 173.6`, `1440p 100.0 vs 126.0`, `4K 51.7 vs 62.3 FPS` — `79–87%` of native DX12).

---

## Entry #43 — 2026-12-16: Build 2 — Native Linux `x86_64` PE64 Execution Engine (`--exec`), Community PRs `#35–#43` & Privacy-Safe Report Paths

Commit [`af626eb`](https://github.com/Androtim/AnotherLayer/commit/af626eb) completes Step 2 of [Issue `#30`](https://github.com/Androtim/AnotherLayer/issues/30), bringing the same unmodified Win64 PE64 execution engine natively to Linux `x86_64` (`al-run --exec`) with zero external crates.

1. **Native Linux `x86_64` PE64 ABI & Loader (`crates/al-runtime/src/{linux64_exec,linux_abi,external_exec,bin/al-run}.rs`):**
   - Built `linux64_exec.rs` (`7,559` initial lines) and extended `linux_abi.rs` with Linux `arch_prctl(ARCH_SET_GS)` guest TEB & static-TLS slot provisioning, W^X `mmap`/`mprotect` section enforcement, Win64 `ms_abi` HLE thunk trampolines, guest exit longjmp guards, headless Linux Wayland/X11 WSI fixes (`crates/al-rhi/src/wsi_presenter.rs`), and sanitized privacy-safe report output paths.
2. **Community Contributor Integrations Prior to Entry #44 (`CREDITS.md`):**
   - **`@Praisser` (`#35`, `#37`):** Enforced `DEVICE_LOCAL` VRAM memory-type flags, per-queue timeline trackers, `vkResetFences` ordering, `FindFirstFileA` buffer bounds, and `__chkstk`/Win64 ABI fixes.
   - **`@Duty188` (`#36`, `#38`, `#39`):** Calibrated Linux `evdev` gamepads from device capabilities, wired `GameInput` polling, and added controller/keyboard diagnostics in `al-evdev-probe`.
   - **`@PEVsufferer` (`#40–#43`):** Added bindless `DescriptorArray` SRV layout transitions, PSO-aware `VkDescriptorPool` sizing, signed RDNA2 integer comparisons, fragment implicit-LOD sampling, Win64 IAT 5th-arg preservation, non-blocking `CloseHandle`, bounded `vmem` ranges, and strict RDNA2 DPP butterfly matching.

---

## Entry #44 — 2026-12-16: Build 2 — 11-Submodule Vulkan Executor, Live `VkQueryPool` Hardware GPU Timestamps & Persistent `.alpc` / `.alspv` Caching

Commit [`fab41fa`](https://github.com/Androtim/AnotherLayer/commit/fab41fa) modularizes our Vulkan translation backend and upgrades timing & caching from synthetic placeholders to real hardware telemetry and persistent disk caches.

In plain English, breaking the large Vulkan file into 11 focused pieces keeps future updates isolated and conflict-free, wiring real GPU hardware timers replaces fake timing numbers with actual nanoseconds measured on silicon, and saving compiled shaders and Vulkan pipelines to disk skips cold-start compilation on subsequent launches.

| Component | Change (`crates/al-rhi/src/d3d12_vk_exec/` & `crates/al-hle/`) | Verified Result (`progress/traces/m8-entry44-gpu-timing-cache-hardware.json`) |
| --- | --- | --- |
| **11-File Vulkan Executor Split** | Split 6,291-line monolith into `mod.rs`, `ffi.rs`, `types.rs`, `cache.rs`, `timestamps.rs`, `barriers.rs`, `memory.rs`, `descriptors.rs`, `pipelines.rs`, `indirect.rs`, `submit.rs` | `15/15` executor + `3/3` bindless sync stress tests **PASS**, zero API regressions |
| **Hardware `VkQueryPool` Timestamps** | Exposed `timestampPeriod`, `pipeline_cache_uuid` & `timestampValidBits`; implemented `EndQuery` / `ResolveQueryData` / `GetTimestampFrequency` via `vkCmdResetQueryPool` + `vkCmdWriteTimestamp` | Replaced frozen `0.12 ms`: `--auto` reads `0.36 / 0.75 / 1.29 / 2.91 ms` (`720p..4K`); `--heavy` reads `5.60 / 8.75 / 18.45 ms` (`1080p..4K`); interactive HUD shows `13.35 ms` |
| **Atomic `.alpc` & `.alspv` / ALSC Cache** | Atomic write-temp-then-rename `VkPipelineCache` (keyed by vendor/device/driver/UUID) + SPIR-V/ALSC disk cache (`AL_CACHE_DIR` / OS local cache) | Warm runs: `156/156` ALSC hits (`21->0` misses), `447,083 B` `.alpc` loaded across `66` PSOs (`0` corrupt evictions), 2-frame startup `-68.38 ms` (`1,059.62 -> 991.24 ms`) |
| **External `LayerBench v0.4.0` Full Run** | Live RTX 4060 Ti (`host_dx_passthrough=false`) | `9/9` suites & `102/102` checks **PASS** (`SSIM=0.9996`, `0` errors, `rows_lost=0`) |

---

## Entry #45 — 2026-12-16: Build 2 — SM6.6 DXIL Bindless Descriptor Heaps & Wave Intrinsics (`#28`), Deep Win64/GDK HLE Sync/IOCP Expansion & PR `#44`

Commit [`52be282`](https://github.com/Androtim/AnotherLayer/commit/52be282) implements Shader Model 6.6 bindless heaps and wave intrinsics ([Issue `#28`](https://github.com/Androtim/AnotherLayer/issues/28)) alongside deep Win64/Linux HLE runtime coverage, reaching `200/200` resolved imports on MinGW-built `LayerBench.exe` under Linux.

1. **SM6.6 DXIL Bindless Heaps & Wave Intrinsics (`crates/al-shader/src/{dxil,ir,spirv,cache}.rs`):**
   - Lowered `dx.op.createHandleFromHeap` (`218`) + `dx.op.annotateHandle` (`216`) + `cbufferLoad*` into `ResourceDescriptorHeap[]` / `SamplerDescriptorHeap[]` bindings, emitting SPIR-V `NonUniform` (decoration `5300`) and `ShaderNonUniform` capability strictly when dynamically indexed non-uniformly while keeping uniform cases lighter.
   - Added all 10 SM6.0–6.6 wave intrinsics (`WaveIsFirstLane` `110`, `WaveGetLaneIndex` `111`, `WaveGetLaneCount` `112`, `WaveAnyTrue` `113`, `WaveAllTrue` `114`, `WaveActiveBallot` `116`, `WaveReadLaneAt` `117`, `WaveReadLaneFirst` `118`, `WaveActiveOp` `119`, `WaveActiveBit` `120`, `WavePrefixOp` `121`) mapped to `GroupNonUniform` SPIR-V ops (`80/80` `al-shader` unit tests PASS on Windows & Linux).
2. **Win64/Linux HLE Sync, `AsyncIoManager` IOCP & Diagnostics (`crates/al-hle/`, `crates/al-runtime/`):**
   - Implemented `InitOnce*`, race-free `SleepConditionVariableCS`/`SRW`, sharded `WaitOnAddress` (`ERROR_TIMEOUT`), `ReleaseSemaphore` limits, zero-extended `TryAcquireSRWLock*`, full IOCP `AsyncIoManager` (`CreateIoCompletionPort`, `GetQueuedCompletionStatusEx`, `ReadFileEx`, `CancelIoEx`, named pipes, `DuplicateHandle`), `GetLogicalProcessorInformationEx`, `QueryThreadCycleTime`, `OutputDebugStringA/W`, and CRT/GDI32/USER32/OLE32 helpers, clearing all 32 formerly unresolved MinGW `LayerBench.exe` imports (`200/200` handled; `02_cpu_threads_sync` `10/10` across 48 workers, `04_vfs_async_streaming` `10/10` 64-way IOCP, `05_d3d12_dxgi_com` `12/12`, `07_audio_spatial_48k` `9/9`). Credited `@arthurvanl` PR `#44` (`wl_seat.release` opcode 3 teardown fix) in `CREDITS.md`.

---

## Entry #46 — 2026-12-16: Build 2 — Zero-Docker CI `cargo-deny`, Linux `x86_64` VEH/`PAGE_GUARD` Recovery & Live RTX 4060 Ti SM6.6 DXIL Hardware Execution

Commit [`68d256b`](https://github.com/Androtim/AnotherLayer/commit/68d256b) eliminates CI Docker rate limits, brings real POSIX signal-to-Win64 exception recovery and loopback networking to Linux PE64 execution, and proves live RTX 4060 Ti Vulkan 1.4 silicon execution of SM6.6 DXIL bindless & wave shaders.

1. **Zero-Docker `cargo-deny` CI & PR `#45` Attribution (`.github/workflows/ci.yml`, `CREDITS.md`):**
   - Replaced `EmbarkStudios/cargo-deny-action@v2` with `taiki-e/install-action@cargo-deny` + `cargo deny check licenses sources` so CI never stalls on Docker Hub `429` limits, and credited `@Duty188` for PR `#45` (`VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT` `0x04` fix + RTX 4070 validation).
2. **Linux `x86_64` `SA_SIGINFO` VEH / `PAGE_GUARD`, 64 KiB Alignment & Offline Loopback (`crates/al-runtime/src/{linux_abi,linux64_exec,mapper}.rs`, `crates/al-hle/src/winsock_sandbox.rs`):**
   - Installed wait-free 4-bank atomic LIFO/FIFO Win64 VEH snapshots (`GUEST_VEH_BANKS`) catching `SIGSEGV`/`SIGBUS`/`SIGILL` (`0xC000001D`) with full `CONTEXT` RIP/register patching and `SetUnhandledExceptionFilter`, plus one-shot `PAGE_GUARD` fault recovery (`4,096` tracked guard pages synced with `VirtualQuery`/`VirtualProtect`), `64 KiB` allocation granularity (`map_with_prot_aligned`), ext4/tmpfs case-insensitive VFS path lookup (strictly blocking `..` escapes), and offline loopback Winsock2 TCP/UDP (`listen`/`accept`/`ioctlsocket`/`select`/`send`/`recv`/`sendto`/`recvfrom`).
   - MinGW `LayerBench.exe` passed **6/6 non-`D3DCompile` suites (`60/60`, `exit_code=0`)** and `73/73` non-`D3DCompile` checks natively on Linux (`12/12` on live Mesa `llvmpipe` Vulkan `1.4.335`).
3. **Live RTX 4060 Ti SM6.6 DXIL Bindless & Wave Verification (`crates/al-rhi/tests/sm66_dxil_bindless_wave_gpu.rs`, `crates/al-shader/src/dxil.rs`):**
   - Hardware execution exposed a bug where `collect_dxil_bindings` skipped `createHandle`/`rawBufferStore` UAVs lacking `!dx.resources` metadata; unified slot discovery in `resolve_dxil_resource_slots`. Both wave intrinsics (`WaveActiveSum=496` at `subgroup_size=32` on RTX 4060 Ti; `28` at `subgroup_size=8` on `llvmpipe`) and dynamic `ResourceDescriptorHeap[]` bindless textures/buffers (`r=[11.000, 20.500, 30.450, 41.350]`) pass cleanly (`462/462` Windows + `472/472` Linux tests, `0` clippy warnings).

---

## Entry #47 — 2026-12-16: Build 2 — Linux MSVC + `WS2_32` Ordinal Compatibility on Official `LayerBench v0.4.0` Release & Compact Notebook Refresh (`#30`)

When community tester **[@arthurvanl](https://github.com/arthurvanl)** tested commit `52be282` on CachyOS Linux (`AMD RX 6600`) against our **official GitHub Release MSVC-built `LayerBench v0.4.0` binary** (`LayerBench-v0.4.0-windows-x86_64.zip`, `1,346,560` B), pre-launch inspection surfaced **34 unresolved imports**. Our local workstation tests had built `LayerBench.exe` with the GNU/MinGW toolchain, whereas the official release was built with MSVC (`cl`/UCRT/VCRUNTIME), which links several C++ exception helpers, `SList`/Mutex primitives, UCRT float math functions (`api-ms-win-crt-*`), and **WinSock2 imports referenced strictly by ordinal number (`WS2_32.dll!#1..#116`)** rather than ASCII names.

In everyday terms, an MSVC-compiled Windows `.exe` asks for some networking functions by numeric ID (`#16`, `#115`, etc.) instead of by name and calls a few MSVC-specific C++ startup, mutex, and floating-point helpers on exit. Entry #47 resolves every one of those general Windows ABI requirements and also fixes an exit-time crash where MSVC runtime destructors accessed the Win64 `gs:` thread block just after thread teardown cleared `gs_base`.

<svg viewBox="0 0 820 175" width="820" height="175" xmlns="http://www.w3.org/2000/svg" style="max-width:100%;height:auto;border:1px solid #cbd5e1;background:#ffffff;margin:8px 0;">
  <text x="410" y="20" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="bold" fill="#0f172a">Entry #47: Closing All 34 MSVC &amp; WS2_32 Ordinal Imports + Clean FLS Teardown on Linux x86_64</text>
  <rect x="16" y="34" width="188" height="122" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="110" y="54" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#1e40af">MSVC Release PE64</text>
  <text x="110" y="72" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e293b">WS2_32!#1..#116 (16)</text>
  <text x="110" y="88" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e293b">SList + CreateMutexA</text>
  <text x="110" y="104" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e293b">VCRUNTIME140 EH (4)</text>
  <text x="110" y="120" text-anchor="middle" font-family="monospace" font-size="9" fill="#1e293b">UCRT xmm0 math (10)</text>
  <text x="110" y="138" text-anchor="middle" font-family="sans-serif" font-size="9" font-weight="bold" fill="#b91c1c">Before: 34 unresolved</text>
  <line x1="204" y1="95" x2="230" y2="95" stroke="#475569" stroke-width="2"/>
  <rect x="230" y="34" width="350" height="122" fill="#f8fafc" stroke="#0f766e" stroke-width="1.5"/>
  <text x="405" y="54" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#0f766e">General Public-Spec HLE Resolution</text>
  <text x="405" y="72" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#1e293b">al-hle::resolver ordinal table -> WinsockSandbox loop</text>
  <text x="405" y="88" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#1e293b">16B SLIST_HEADER shards + reentrant Mutex handles</text>
  <text x="405" y="104" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#1e293b">TLS __current_exception + extern "win64" f32/f64 math</text>
  <text x="405" y="120" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#1e293b">cleanup_current_thread_tls_fls() BEFORE GuestTeb drop</text>
  <text x="405" y="138" text-anchor="middle" font-family="sans-serif" font-size="9" font-weight="bold" fill="#0f766e">Zero hardcoded overrides; general ABI thunks</text>
  <line x1="580" y1="95" x2="606" y2="95" stroke="#475569" stroke-width="2"/>
  <rect x="606" y="34" width="198" height="122" fill="#f0fdf4" stroke="#15803d" stroke-width="1.5"/>
  <text x="705" y="54" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#166534">WSL Ubuntu Linux Proof</text>
  <text x="705" y="72" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#14532d">209/209 handled, 0 unres.</text>
  <text x="705" y="88" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#14532d">73/73 non-D3DCompile PASS</text>
  <text x="705" y="104" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#14532d">17.4M UCRT + 38 WS2 calls</text>
  <text x="705" y="120" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#14532d">llvmpipe 05_dxgi: 12/12</text>
  <text x="705" y="138" text-anchor="middle" font-family="sans-serif" font-size="9" font-weight="bold" fill="#166534">Clean crt_exit, 0 crashes</text>
</svg>

### Implemented Architecture & Engineering Details

| Subsystem | Implementation (`crates/al-hle/` & `crates/al-runtime/`) | Scope & Verification |
| --- | --- | --- |
| **`WS2_32.dll` Public Ordinal Table & Sandbox Ops** | Mapped canonical WinSock2 ordinals `#1–#23`, `#51`, `#52`, `#57`, `#111`, `#112`, `#115`, `#116`, and `#151` in `al-hle/src/resolver.rs` (`resolve_ordinal_symbol` + `classify_known_symbol`) and Linux `hle_get_proc_address` / `hle_thunk_for`; added `getpeername`, `setsockopt`, `getsockopt`, `shutdown`, `htonl/s`, `ntohl/s`, `inet_addr`, `inet_ntoa`, `__WSAFDIsSet`, `gethostname`, `gethostbyname`/`gethostbyaddr` (loopback-only) in `winsock_sandbox.rs`, `external_exec.rs`, and `linux64_exec.rs` | `16/16` `WS2_32.dll` imports on official `LayerBench.exe` intercepted cleanly; loopback TCP/UDP & ordinal PE64 E2E PASS (`0` host sockets) |
| **Win64 `SList`, `lstrlenW/A` & Reentrant Mutexes** | Implemented sharded 16-byte `[Depth\|Seq, Next]` `SLIST_HEADER` ops (`InitializeSListHead`, `InterlockedPush/Pop/FlushSList`, `QueryDepthSList`, `ntdll!Rtl*SList`), `lstrlenW`/`A`, `WAIT_ABANDONED`, `WinMutexState` (`SyncObject::Mutex`), `CreateMutexA/W/Ex*`, `OpenMutexA/W`, and `ReleaseMutex` wired into `WaitForSingleObject`/`WaitForMultipleObjects` (`threading.rs`, `linux64_exec.rs`) | Direct unit tests + `02_cpu_threads_sync` (`10/10`) + PE64 E2E PASS (`CREATE`/`OPEN`/reentrant waits/LIFO flush exact) |
| **`VCRUNTIME140` EH & UCRT Win64 Float Math + FLS Teardown Fix** | Added `vcruntime140`/`vcruntime140_1` TLS exception pointers (`__current_exception`, `__current_exception_context`), `__CxxFrameHandler3/4` unwinding intrinsics, `_CxxThrowException` guest exit (`0xE06D7363`), 18 `extern "win64"` `xmm0`/`xmm1` UCRT math shims (`tanhf`, `log2`, `log10f`, `fmod`, `fmodf`, `round`, `roundf`, `trunc`, `exp2`, `cbrt`, `hypot`, etc.), `_register_thread_local_exe_atexit_callback`, `_set_fmode`/`_get_fmode`, and `_configthreadlocale`; called `threading.cleanup_current_thread_tls_fls()` **before** `_teb` drops in `hle_create_thread` and `al-linux-pe64-main` to prevent `gs_base=0` faults inside glibc `__call_tls_dtors` | Eliminated MSVC `LayerBench.exe` exit SIGSEGV; `17,406,121` UCRT math calls, `7,580` `VCRUNTIME140` calls, `0` errors across `--auto` (`73/73` non-`D3DCompile` PASS) & `12/12` `05_d3d12_dxgi_com` on live Mesa `llvmpipe` Vulkan `1.4.335` |
| **Compact Notebook Refresh (`< 1.0 MB`)** | Added Entries `#41–#47` to `docs/ENGINEERING_NOTEBOOK.md` and stripped Chromium `/StructTreeRoot` accessibility bloat (`23,302` objects -> `~220` reachable objects) + inline rounded-box Bezier overhead while retaining crisp typography and vector SVGs | `docs/ENGINEERING_NOTEBOOK.pdf` regenerated cleanly under `1.0 MB` (`xtask policy` PASS) |

---

## Specifications, Citations & Credits

### Technical Specifications & Legal References

- **[1] Microsoft Corporation.** *PE Format (PE and COFF Specification)* & *x64 Calling Convention* — PE32+ headers, `.reloc` base relocations (`DataDirectory[5]`), `.pdata` `RUNTIME_FUNCTION` table (`DataDirectory[3]`), `IMAGE_TLS_DIRECTORY64` (`DataDirectory[9]`), `VirtualAlloc`/`VirtualProtect` `W^X`, and Win64 ABI stack/register rules. `learn.microsoft.com/windows/win32/debug/pe-format`
- **[2] Advanced Micro Devices (AMD).** *AMD64 Architecture Programmer's Manual, Volume 3: General-Purpose and System Instructions* — `CLZERO`, `EXTRQ`, `INSERTQ`, `MONITORX`, and `MWAITX` encodings and semantics.
- **[3] Advanced Micro Devices (AMD).** *AMD RDNA 2 Instruction Set Architecture Reference Guide (GFX10.3)* — `SOP*`, `VOP*`, `SMEM` (`s_buffer_load_dword` / `s_buffer_load_dwordx4`), `MIMG`, `s_wqm_b64`, `IMAGE_SAMPLE`, `IMAGE_BVH64_INTERSECT_RAY` (`0xE7`), and scalar conditional branches.
- **[4] The Khronos Group.** *Vulkan 1.4 Specification* — `VK_EXT_memory_budget`, `VK_EXT_descriptor_indexing`, `VK_KHR_timeline_semaphore`, `VK_KHR_dynamic_rendering`, `VK_KHR_buffer_device_address`, `VK_KHR_push_descriptor`, `VK_KHR_swapchain`, `VK_EXT_swapchain_colorspace`, and WSI extensions. `registry.khronos.org/vulkan/`
- **[5] The Khronos Group.** *Vulkan Ray Tracing (`VK_KHR_acceleration_structure`, `VK_KHR_ray_query`) & SPIR-V 1.5 Unified Specification (`SPV_KHR_ray_query`, `SPV_EXT_descriptor_indexing`)* — Inline ray query traversal, structured control flow (`OpSelectionMerge`, `OpLoopMerge`, `OpPhi`), `OpGroupNonUniformBallot` (`339`), `OpGroupNonUniformBallotBitCount` (`342`), `OpGroupNonUniformFAdd` (`350`), `OpGroupNonUniformQuadBroadcast` (`365`) / `QuadSwap` (`366`), bindless descriptor arrays (`RuntimeDescriptorArray`, `ShaderNonUniform`), and `OpImageSampleExplicitLod`.
- **[6] Microsoft Corporation.** *Direct3D 12 & DXGI Specifications (`DirectX-Specs`)* — `ID3D12Device`, Small Resource Placement (`D3D12SmallResources`), `IDXGIAdapter3::QueryVideoMemoryInfo`, `DXGI_FEATURE_PRESENT_ALLOW_TEARING`, and `IDXGIOutput6` HDR10 metadata. `microsoft.github.io/DirectX-Specs`
- **[7] Microsoft Corporation.** *Microsoft GDK & Win32 Public Developer Documentation* — Xbox Graphics Texture Layout (`XG` / `XGCreateTextureComputer`), Audio Hardware Acceleration (`AcpHal` / `xapu` / `chad`), `XAudio2`, `XInput` (`XInputGetState`, `XInputSetState`, `XInputGetCapabilities`), `GameInput`, and console media lifecycle interfaces.
- **[8] Advanced Micro Devices (AMD).** *AMD FidelityFX SDK Open-Source Loader Contract* — `ffxCreateContext`, `ffxDestroyContext`, `ffxQuery`, `ffxDispatch`, quality modes, and Halton jitter guidance. `gpuopen.com/manuals/fidelityfx_sdk/`
- **[9] European Union & French Republic.** *EU Directive 2009/24/EC (Article 6 — Software Interoperability)*; *French Law No. 2004-575 (LCEN Art. 6-III-2)*; and *General Data Protection Regulation (GDPR)*.
- **[10] AnotherLayer Engineering Ledger.** *Verified Workspace Commits & Live Hardware Telemetry Traces* (`206de9a` through Entry #29, `progress/milestones.json`, `progress/devlog/2026-12-15.json`, `progress/devlog/2026-12-16.json`, and `progress/traces/*.json` including `m4-shader-loops-hardware.json`, `m5-30min-soak-hardware.json`, `m4-3d-graphics-hardware.json`, `m5-mt-vfs-runtime.json`, `m4-shader-expanded-hardware.json`, `m4-shader-cache-ubo-hardware.json`, `m5-e2e-vertical-slice-hardware.json`, `m5-cmd-translate-hardware.json`, `m4-valu-parity-hardware.json`, `m5-render-graph-hardware.json`, `m5-pso-matrix-hardware.json`, `m5-pm4-live-hardware.json`, `m6-first-boot-hardware.json`, `m6-mrt-deferred-hardware.json`, `m6-async-endurance-hardware.json`, `m6-async-shader-pool-hardware.json`, `m6-hdr-drs-hardware.json`, `m6-wave-ballot-hardware.json`, `m6-csm-indirect-hardware.json`, `m6-gpu-cull-hiz-hardware.json`, `m6-tiled-ssao-hardware.json`, `m6-skinning-particles-hardware.json`, `m6-taa-ibl-hardware.json`, `m7-volumetric-ssr-hardware.json`, `m7-rt-hybrid-hardware.json`, `m7-meshlet-lod-hardware.json`, `m7-full-stack-hardware.json`, `m8-upscaler-hardware.json`, `m8-swapchain-present-hardware.json`, `m8-pe64-boot-hardware.json`, and `m8-d3d12-com-hardware.json`, `m8-full-com-dxbc-hardware.json`, `m8-external-pe64-exec-hardware.json`, and `m8-external-pe64-exec-hardware.json`, `m8-dxgi-vk-window-hardware.json`, and `m5-soak-nero-rtx3070.json` through Entry #40).

### Credits & Acknowledgments

- **Androtim** — Project Founder, Lead Architect & Maintainer (**AnotherLayer**; beta series `Build 1`, `Build 2`, ...).
- **[@arthurvanl](https://github.com/arthurvanl) (Arthur)** — Linux Wayland + Mesa RADV (`AMD Radeon RX 6600`, Vulkan `1.4.363`) hardware verification (`4K RT ON SSIM = 1.000000`, `30`-min soak `6/6` recoveries), `spirv-val` audit ([#7](https://github.com/Androtim/AnotherLayer/issues/7)), PRs `#8–#14`, `#16–#18`, `#20–#23`, `#27`, `#31`, `#44` (including `al-evdev-probe`, `arch_prctl` Linux TEB `#30`, and Wayland `wl_seat.release` fix), and decisive CachyOS Linux MSVC `LayerBench v0.4.0` import diagnostics ([#30](https://github.com/Androtim/AnotherLayer/issues/30)).
- **[@Duty188](https://github.com/Duty188)** — Nobara Linux 44 (`NVIDIA RTX 4070`, Vulkan) hardware verification (`30`-min soak `6/6` recoveries, `+0.0000 MiB/min` Healthy), PR `#19` (adaptive live-budget external surge scaling), and diagnosing the parallel `al-rhi --lib` Vulkan test race.
- **@chemoc** — CachyOS Linux (`NVIDIA GeForce RTX 3060 12 GB`, driver `620.85.02`, Vulkan `1.4.357`) `30`-minute endurance soak verification (`6/6` recoveries, peak `8,106.31 MiB`, `100` evictions, `steady_ols=+0.0000 MiB/min`, `watchdog=Healthy`, `rows_lost=0`) and Linux `M2` GPU bring-up (`al-gpu-probe`) D3D12 fallback fix.
- **[@PEVsufferer](https://github.com/PEVsufferer)** — RDNA2 `SOP1`/`SOP2`/`MUBUF`/`GLOBAL`/`MIMG` opcode and field-layout fixes checked against AMD's ISA specification with raw-word regression tests, synthetic input unit-test isolation, and Windows 11 + NVIDIA GeForce RTX 3060 Ti `8 GB` shader &amp; ray-query verification ([#24](https://github.com/Androtim/AnotherLayer/pull/24)).
- **NERO** — Windows 11 Pro 25H2 (`AMD Ryzen 5 3600` + `NVIDIA GeForce RTX 3070 8 GB`, driver `621.47`, Vulkan `1.4.357`, D3D12 `SM 6.7` / `DXR Tier 3`) full verification: `--compat-report` (`READY`), `--demo-window` `600` frames (`60.00 FPS`, `1% Low 56.41`, `1.89%` jitter), and `30`-minute soak PASS (`1,800.00s`, `6/6` recoveries, `+0.0000 MiB/min` Healthy, `0` OOM, `rows_lost=0`).
- **Traktool** — Independent Compatibility Researcher (hardware/memory forensics on PCIe WC readback cliffs & descriptor pinning, plus `OrviaKnowledge` benchmark schema discussions).
- **Contributors & Hardware Testers** — Permanently recorded in [`CREDITS.md`](../CREDITS.md).
