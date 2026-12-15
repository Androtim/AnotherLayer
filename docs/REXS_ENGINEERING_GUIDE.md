# How ReXS / Build1 Works — Living Engineering & Learning Guide

**Edition 2 — December 15, 2026**  
**Author / Owner:** Androtim  
**Working Name:** `ReXS` (transitions to **`Build1`** at Stage `M6` public beta)  
**Target Platforms:** Windows (x86-64) & Linux (x86-64)  
**Hardware Reference Rig (Tested):** Intel Core i7-13700F · NVIDIA GeForce RTX 4060 Ti (8 GB, `7,181 MiB` live budget) · Vulkan `1.4.357` & DirectX 12 (`SM 6.7`, Tier 3, `DXR 1.2`)

---

## Introduction: What Is a Compatibility Layer?

Running software built for another machine is like plugging a European appliance into a North American wall outlet. There are three ways engineers solve that problem:

- **Full Hardware Emulation** is like building a miniature replica of the European power grid inside your living room. You simulate every clock cycle and transistor rule in software. It works even when the two machines speak completely different CPU languages (such as an ARM handheld running on an x86 PC), but simulating every chip rule burns huge amounts of CPU time.
- **Decompilation / Native Porting** is like taking the appliance apart, rewriting its wiring diagram from scratch for your local voltage, and rebuilding it. You get native speed, but it takes years of manual reverse-engineering for every single title.
- **A Compatibility Layer (like ReXS / Build1)** is a smart power and plug adapter. Because 9th-generation consoles and modern Windows or Linux PCs already share the **same x86-64 CPU family** [2] and **same modern GPU design principles** (command lists, bindless descriptors, compute shaders, and hardware ray tracing) [3][4][6], most CPU instructions execute natively at full speed. Our job is to load the program cleanly [1], translate the handful of console-only CPU instructions [2] and GPU shaders [3][5] on the fly, manage memory safely across PC RAM and discrete GPU VRAM [4][6], and forward system calls to Windows or Linux [7][9].

### Figure 1 — Full ReXS / Build1 System Architecture

```mermaid
flowchart LR
    EXE["Console PE64 Binary (.exe)"] --> LDR["rexs-loader (.pdata ISA Translator, .reloc, Static TLS)"]
    LDR --> HLE["rexs-hle (Win64 Forward + General Xbox GDK Shims)"]
    HLE --> RHI["rexs-rhi (2-Level GPU VA Table + 5-Lane Memory + Streaming)"]
    HLE --> SHD["rexs-shader (RDNA2 -> SSA IR -> SPIR-V 1.5 + RayQuery)"]
    SHD --> RHI
    RHI --> VK["Vulkan 1.4 (Windows + Linux WSI)"]
    RHI --> DX["DirectX 12 (Windows Oracle)"]
    VK --> GPU["Hardware GPU (RTX 4060 Ti / RX 7900 XTX)"]
    DX --> GPU
```

> **Living Guide Rule:** Every number in this guide comes straight from verified workspace runs and real hardware telemetry (`progress/traces/*.json`) on our RTX 4060 Ti reference rig [10]. As Milestones `M5` and `M6` progress, new editions will append verified Linux, AMD `RX 7900 XTX`, and multi-hour endurance measurements directly into the Appendix.

---

## Chapter 1: Project Setup, Safety Nets & Repository Security (M0 & Hardening)

### The Everyday Mental Model
Before you bring heavy power tools or engines into a new garage, you wire the circuit breakers, hang the fire extinguishers, install an automatic sprinkler system, and put a lock on the front gate. Stage `M0` did exactly that for ReXS: building a fresh codebase from zero with zero copyrighted files, backed by automatic safety checks that reject restricted dependencies, oversized blobs, secrets, or unapproved files before a single line can merge [9][10].

### 1.1 Modular Rust Workspace Architecture
Instead of dumping 300,000 lines into one giant tangled folder (which caused slow builds and cascading bugs in older projects), ReXS enforces a strict **one-way workspace graph** where lower layers never depend on higher layers:

| Crate / Folder | Responsibility | Key Files |
| :--- | :--- | :--- |
| **`xtask`** | Repo safety guard (`policy`) and progress/trace schema verifier (`devlog-check`) | `xtask/src/main.rs` |
| **`crates/rexs-core`** | Shared build info, structured `RexsError`, CPU feature flags, lossless 5-domain `FlightRecorder` (`rows_lost == 0`) | `crates/rexs-core/src/telemetry.rs` |
| **`crates/rexs-loader`** | From-scratch PE32+ (PE64) parser, `.reloc` & static TLS mapper, eager `.pdata` AMD-ISA rewriter | `crates/rexs-loader/src/pdata_isa.rs` |
| **`crates/rexs-hle`** | Win64 API-Set / console GDK import classifier and stateful runtime shims (BVH, XG layout, FidelityFX, audio APU, video) | `crates/rexs-hle/src/lib.rs` |
| **`crates/rexs-rhi`** | Thin graphics interface (`Vulkan 1.3/1.4` + `D3D12`), 2-level GPU VA table, streaming, swapchain, WSI, leak watchdog | `crates/rexs-rhi/src/lib.rs` |
| **`crates/rexs-shader`** | RDNA2 (GFX10.3) decoder, typed SSA IR, Wave64→32 & inline RayQuery passes, structured CFG, SPIR-V 1.5 emitter | `crates/rexs-shader/src/lib.rs` |
| **`crates/rexs-bench`** | Out-of-process JSON benchmark engine, frame-time statistics (`p50`/`p95`/`p99`/`1% low`), paired `A-B-B-A` evaluator | `crates/rexs-bench/src/abba.rs` |

### 1.2 Automated Windows + Linux CI & License Safety
Every push and pull request runs automatically on both **`windows-latest`** and **`ubuntu-latest`** via `.github/workflows/ci.yml` [10]:
1. **`xtask policy`:** Scans every tracked file and rejects banned origin names, proprietary title tokens, shader-replacement paths, binary blobs over `1 MB` (`1,000,000` bytes), copyleft license markers, and accidental credential/secret patterns.
2. **`xtask devlog-check`:** Validates `progress/config.json`, `milestones.json`, daily devlogs, and telemetry trace schemas.
3. **`cargo fmt --all -- --check` & `cargo clippy --workspace --all-targets -- -D warnings`:** Enforces zero formatting drift and zero compiler warnings.
4. **`cargo test --workspace`:** Runs all unit and integration checks across Windows and Linux (`46s` on Windows, `21s` on Linux in verified CI run `49517730225`) [10].
5. **`cargo-deny` (`deny.toml`):** Audits the entire dependency tree (`20s` in CI) against a strict permissive license allowlist (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `Unicode-3.0`) and `crates.io`-only sources, blocking copyleft license propagation.

### 1.3 Private Backup Mirror, Least-Privilege Security & EU Legal Compliance
- **Private GitLab Mirror (`.github/workflows/mirror-gitlab.yml`):** Automatically mirrors `main` pushes to a private GitLab repository (`rexs-group/rexs`). Crucially, it **never triggers on `pull_request`**, so external contributors' pull requests can never read the `GITLAB_MIRROR_TOKEN` secret.
- **Least-Privilege CI & `CODEOWNERS`:** Workflows pin `permissions: contents: read` with `cancel-in-progress: true`, default repository token permissions are locked to read-only, and `.github/CODEOWNERS` protects `* @Androtim` plus explicit ownership over governance and CI files.
- **Public Launch Guardrails (`docs/PUBLIC_LAUNCH_CHECKLIST.md`):** Documents the explicit switches to flip before any future public release (finalizing `LICENSE`, enabling `main` branch protection requiring code-owner review + green CI, requiring approval for outside-collaborator fork PR workflows, and enabling private vulnerability reporting).
- **EU Legal, GDPR & Copyright-Takedown Readiness:** Both `SECURITY.md` and the local tracker UI (`site/index.html`) include clear EU Directive 2009/24/EC Article 6 software-interoperability positioning, French LCEN Art. 6-III-2 publisher disclosures (`progress.minixs.dev`), direct security and rights-holder contact (`contact@minixs.dev`), and a zero-cookie, zero-analytics GDPR notice (storing only the user's optional `rexs-theme` light/dark toggle in local browser storage) [9].

---

## Chapter 2: Reading 64-Bit Console Programs & Fixing CPU Differences (M1)

### The Everyday Mental Model
Imagine receiving a 120-page instruction manual written mostly in standard English, except for 21 specialized regional slang words scattered across the book. A slow translator reads the book live on stage and freezes for a split second to look up a dictionary every single time one of those 21 slang words appears—thousands of times a minute. A smart translator scans the table of contents at the front door in a quarter of a second, replaces those 21 words with clear standard English *before the show starts*, and then lets the speaker read at full speed without ever pausing.

### 2.1 How PE32+ (PE64) Executables Are Built
Both 64-bit Windows and 9th-generation Xbox consoles use Microsoft's **PE32+ (Portable Executable 64-bit)** file format [1]. When `crates/rexs-loader` maps an executable into memory, it handles four core steps:
1. **Header & Section Mapping:** Reads the DOS header, COFF header, and `OptionalHeader64`, then maps each section (`.text` executable code, `.rdata` constants, `.data` globals, `.pdata` function table, `.reloc` relocation fixups) into virtual memory with bounds-checked RVA-to-file-offset translation [1].
2. **Base Relocations (`DataDirectory[5]` / `.reloc`):** Programs expect a preferred starting memory address (`ImageBase`), which may already be occupied. `rexs-loader` parses `.reloc` blocks (`DIR64` 64-bit pointers, `HIGHLOW` 32-bit pointers with `i32` overflow checks, and `ABSOLUTE` padding) so every pointer matches the actual loaded address [1].
3. **Static Thread-Local Storage (`DataDirectory[9]` / TLS):** Multithreaded engines store per-thread variables in static TLS slots (`IMAGE_TLS_DIRECTORY64`) [1]. `TlsSlotManager` extracts the initialized template bytes, zero-fill region, and TLS callback list so every worker thread receives its own isolated copy without colliding.
4. **Import Address Resolution:** Walks the Import Lookup Tables to discover every external DLL and function symbol the executable expects [1].

### 2.2 Why Intel CPUs Crash on Console-Only AMD Instructions
Xbox Series uses an **AMD Zen 2** processor. While Zen 2 and modern Intel CPUs (such as an Intel Core i7-13700F) share the standard x86-64 instruction set, AMD hardware includes a handful of vendor-specific instructions that **do not exist on Intel silicon** [2]:
- **`CLZERO` (`0F 01 FC`):** Zeroes an entire 64-byte cache line aligned at `RAX` in one instruction.
- **`INSERTQ` / `EXTRQ` (`SSE4a`):** Inserts or extracts bitfields inside 128-bit `XMM` registers.
- **`MONITORX` / `MWAITX` (`0F 01 FA` / `FB`):** AMD-specific low-power memory-watch and thread-wait instructions.

When an Intel CPU encounters any of these bytes, the hardware immediately raises a **`#UD` (Undefined Instruction) CPU exception**. Older compatibility layers caught `#UD` at runtime with a Windows Vectored Exception Handler (`VEH`), paying a massive kernel-context-switch penalty every single time a hot engine loop ran `CLZERO` or `INSERTQ`.

### 2.3 Eager `.pdata` Scanning & Upfront Rewriting
Instead of waiting for `#UD` crashes during execution, `crates/rexs-loader/src/pdata_isa.rs` walks the executable's **`.pdata` (`RUNTIME_FUNCTION`) exception directory**—a sorted table recording the exact `begin_rva` and `end_rva` of every compiled function [1]—and decodes instructions safely with section-bounds validation and a `4,000,000`-entry memory guard:

```text
  PE64 .pdata Table ──► Decode x86-64 instructions ──► Found AMD-only site?
   (299,257 funcs)       (22,485,869 insns total)         │
                                                          ├──► No  ──► Leave native bytes untouched (100% speed)
                                                          └──► Yes ──► Patch upfront before execution:
                                                                • monitorx/mwaitx ─► inline nop / pause
                                                                • clzero/insertq/extrq ─► short-jump relay or
                                                                  direct-call trampoline to exact x86-64/SSE2 helper
```

On a real **120 MB** 64-bit console executable, our local inspection verified [10]:
- **Functions scanned:** `299,257` `.pdata` functions (`22,485,869` decoded instructions)
- **Scan + rewrite speed:** `~0.24s` scan (`~255 ms` end-to-end) and **`~0.05 ms` (`38–50 µs`)** to patch all **`21` AMD-only sites** upfront
- **Runtime `#UD` traps:** **`0` unhandled `#UD` traps** — Intel CPUs run those loops natively with zero exception-handler stalls.

---

## Chapter 3: Talking to Vulkan & DirectX 12 + PC vs. Console Memory (M2)

### The Everyday Mental Model
Think of a console as a **food truck with one shared kitchen counter**: the chef (CPU) chops ingredients on the left side of the counter, and the grill master (GPU) grabs them straight from the same counter—zero delivery trucks needed. A desktop PC with a discrete graphics card (such as an RTX 4060 Ti or RX 7900 XTX) is **two separate buildings across a bridge**: the CPU works in system RAM, the GPU works in high-speed VRAM, and every transfer crosses the PCIe bridge. Carrying items across that bridge in the wrong kind of container brings traffic to a halt.

### Figure 2 — Console Unified Memory (UMA) vs. Discrete PC 5-Lane Memory Model

```mermaid
flowchart LR
    subgraph UMA["Console Unified Memory (UMA)"]
        UCPU["CPU Core"] --- UMEM["Shared GDDR6 Pool (CPU + GPU Direct Access)"]
        UGPU["GPU Core"] --- UMEM
    end
    subgraph PC["ReXS Discrete PC 5-Lane Model (rexs-rhi)"]
        PCPU["Host CPU + System RAM"] -->|"Lane 2: Upload (Write-Only WC / ReBAR)"| XFER["Async Transfer Queue"]
        XFER -->|"DMA Copy"| VRAM["Lane 1: DeviceLocal VRAM (Textures, RT, BVH)"]
        VRAM -->|"Lane 3: Readback (HOST_CACHED, <= 4 MiB/frame)"| PCPU
        PCPU <-->|"Lane 4: HostMappedDynamic (64 KiB dirty watch)"| VRAM
        PCPU ---|"Lane 5: TransientAliased (Host Scratch / Aliased Targets)"| PCPU
    end
```

### 3.1 Console Unified Memory (UMA) vs. Discrete PC RAM + VRAM
On a console (Unified Memory Architecture), CPU and GPU physically share one GDDR6 pool. Console engines routinely write data from the CPU into a buffer and expect the GPU to read it immediately, or pass raw 64-bit memory pointers straight to shaders. On a discrete PC GPU, mixing CPU and GPU access carelessly causes two classic disasters:
1. **The PCIe Write-Combined (WC) Readback Cliff:** Resizable BAR (`DEVICE_LOCAL | HOST_VISIBLE`) memory is fast when the CPU *writes* sequentially to the GPU, because writes combine in a small CPU buffer. But if the CPU *reads* from WC ReBAR memory, every read bypasses CPU caches and stalls across PCIe at **`~10–100 MB/s` (`500–1000 ns` latency)**—roughly **12x slower** than local bandwidth (`26.3 vs. 313 GB/s` over GTT).
2. **Naive RAM↔VRAM Mirroring & Descriptor Pinning:** Mirroring every console buffer in both RAM and VRAM doubles memory usage, while keeping old resource descriptors alive pins `93%–99.7%` of physical memory blocks so they can never be freed.

### 3.2 ReXS's 5 Directional Memory Lanes
To eliminate both traps cleanly, `rexs-rhi` separates every allocation into one of **five strict directional lanes** (never mixing CPU uploads and GPU readbacks in the same heap) [4][6]:

| Rust `MemoryClass` | Telemetry Lane Name | Physical Backing & Caching | Rule of the Road |
| :--- | :--- | :--- | :--- |
| **`GpuPrivate`** | `DeviceLocal` | Fast `DEVICE_LOCAL` VRAM only | Static textures, vertex/index buffers, render targets, BVH acceleration structures. |
| **`Upload`** | `Upload` | Write-combined ReBAR (`DEVICE_LOCAL \| HOST_VISIBLE`) or host staging ring | **Strictly CPU write-only** (`CPU -> GPU`). Never read back from this lane. |
| **`Readback`** | `Readback` | `HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED` system RAM | **Strictly `GPU -> CPU` readback**, capped at `4 MiB/frame`. Never placed in WC ReBAR. |
| **`CoherentAliased`** | `HostMappedDynamic` | Discrete `DEVICE_LOCAL` + host shadow (or zero-copy on UMA APUs) | Tracks silent title CPU writes via `64 KiB` dirty-page tracking (`MEM_WRITE_WATCH` / `PAGEMAP_SCAN`). |
| **`CpuPrivate`** | `TransientAliased` | Host cached RAM / timeline-fenced transient scratch | Title heap shadows, loader metadata, and frame-aliased transient targets. |

### 3.3 The 2-Level `64 KiB` GPU VA Page Table & `4 KiB` Small-Texture Packing
Two specialized memory structures bridge the remaining gap between console expectations and PC hardware:

1. **2-Level `64 KiB` GPU Virtual Address Page Table (`crates/rexs-rhi/src/gpu_va.rs`):**  
   Console shaders embed raw 48-bit/64-bit GPU pointers inside constant buffers and ray-tracing instance data. Instead of patching every shader pointer on the CPU every frame, ReXS maintains a shared **2-level `64 KiB` page table** (`L1` Directory → `L2` Leaf → `64 KiB` Page Mapping to host `VkDeviceAddress` / D3D12 GPUVA) backed by pinned GPU-readable memory [4][6]. Lookups run in constant `O(1)` time, dirty host-shared pages coalesce into contiguous spans, and out-of-bounds reads safely return `(0, 0, 0, 0)` instead of crashing the driver.
2. **`4 KiB` Small-Texture Pool (`crates/rexs-rhi/src/allocator.rs`):**  
   By default, placed textures on PC GPUs align to **`64 KiB` boundaries** [6]. If a game streams thousands of tiny `4–16 KiB` UI icons, LUTs, or mip tails (hardware captures indicate roughly `~94%` of texture allocations are `<= 64 KiB`), `64 KiB` alignment wastes up to **15x** the actual texture size. Our `SmallTexturePool` packs up to **16 × `4 KiB` textures inside one `64 KiB` slab** (or `2 MiB` device slabs)—cutting alignment waste by **`84.38%`** in synthetic M2 tests (`5,591,040 B` saved across 100 small textures) and **`93.75%`** on live RTX 4060 Ti hardware (`3,686,400 B` saved across 60 textures) [10].

### Figure 3 — 2-Level 64 KiB GPU Virtual Address Page Table & 4 KiB Small-Texture Packer

```mermaid
flowchart TB
    subgraph VA["48-Bit Guest GPU Virtual Address Translation"]
        GVA["48-Bit Guest GPU VA: L1 Index | L2 Index | 64 KiB Page Offset"] --> L1["L1 Page Directory"]
        L1 --> L2["L2 Leaf Table"]
        L2 --> MAP["64 KiB Page Mapping -> Host VkDeviceAddress / D3D12 GPUVA (OOB -> 0,0,0,0)"]
    end
    subgraph PACK["4 KiB Small-Texture Pool (93.75% Alignment Saved)"]
        UNP["Unpacked 64 KiB Alignment: 16 x 4 KiB Textures = 1,024 KiB (15/16 Wasted Padding)"]
        PCK["SmallTexturePool: 16 x 4 KiB Textures Packed in One 64 KiB Slab = 64 KiB Total"]
    end
```

### 3.4 Thin `rexs-rhi` Seam & First Live Vulkan + DirectX 12 Parity
ReXS uses **Vulkan 1.3/1.4** (`VK_EXT_descriptor_indexing`, `VK_KHR_buffer_device_address`, `VK_KHR_push_descriptor` capped at Vulkan's `128 B` guaranteed floor) [4] as its primary cross-platform backend for both Windows and Linux—avoiding double translation (`D3D12 -> vkd3d-proton -> Vulkan`) on Linux—while keeping a **DirectX 12** backend on Windows as an independent reference oracle [6].

On our **NVIDIA GeForce RTX 4060 Ti** (`LUID f716010000000000`, `7,181 MiB` live budget), `rexs-gpu-probe` verified both APIs side-by-side against our pure-Rust `ReferenceRhiDevice` software rasterizer [10]:
- **Vulkan `1.4.357` `oracle_clear_color`:** Pixel-exact match (`FNV-1a 0x0ad3189f66eda325`, `0` diff pixels).
- **DirectX 12 (`SM 6.7`, Tier 3, `DXR 1.2`) `oracle_clear_color`:** Identical pixel-exact match (`FNV-1a 0x0ad3189f66eda325`).
- **Vulkan dynamic-rendering `oracle_gradient_triangle`:** **`SSIM = 0.999965`** vs. software reference (`max channel diff = 1` across `64×64`).

---

## Chapter 4: Background Streaming, Smart VRAM Auto-Recovery & Stopping 20-Minute Leaks (M3 & M5)

### The Everyday Mental Model
Imagine a busy airport terminal:
- **Async Transfer Queues** are a dedicated freight tunnel under the tarmac so baggage carts never block passenger planes on the runway.
- **Smart Adaptive VRAM Control** is a thermostat that automatically dims non-essential showcase lights when the building's air conditioning kicks on—and turns them right back up the moment the AC stops.
- **Our Leak Watchdog** is a smart water meter that checks the baseline flow every few ticks and sounds an alarm if there is even a tiny steady drip (`MiB/min`), long before the basement floods.

### 4.1 Non-Blocking Background Streaming & Bounded Caches
In `crates/rexs-rhi/src/vulkan_streaming.rs`, ReXS runs texture and buffer uploads on a **separate hardware async transfer queue** synchronized with **timeline semaphores (`VK_SEMAPHORE_TYPE_TIMELINE`)** [4] instead of blocking the main graphics queue:
- **ReBAR Upload Staging Ring:** Streamed **`221` async copies (`6,127,616 B`)** and completed **`227` timeline semaphore signals** with `0` graphics pipeline stalls [10].
- **Vendor Alignment Guard:** Queries `vkGetImageMemoryRequirements` on the live GPU (`1,024 B` observed on RTX 4060 Ti → clamped safely to `4,096 B` effective `4 KiB` pool alignment) so we never trigger invalid-alignment device loss on stricter vendor drivers.
- **Bounded `32 MiB` Placed-Resource Reuse Cache:** Keeps recently freed `2 MiB` `VkDeviceMemory` slabs warm for instant reuse (guarded by timeline fence values), capped strictly at **`32 MiB` (`33,554,432 B`)** so caches never balloon out of control (`60` reuse hits in M3, `178` hits in M5) [10].
- **Hard `4 MiB` Per-Frame Readback Cap:** Enforces a strict `4,194,304 B` per-frame limit inside `HOST_CACHED` RAM (`readback_cap_hits = 1` verified cleanly when a `5 MiB` readback was requested, throttling gracefully with `0` stalls).

### 4.2 Closed-Loop VRAM Auto-Recovery (Zero Hardcoded `if/else` Cliffs)
Older compatibility layers often hardcode brittle rules like *"if GPU <= 8 GB, drop texture quality forever."* That breaks the moment you open a browser, Discord, or OBS in the background—or leaves blurry textures permanently stuck after you close them.

ReXS's `AdaptiveVramController` never uses static VRAM capacity cliffs. Instead, it polls **live OS/driver memory budgets** (`VK_EXT_memory_budget` / `IDXGIAdapter3::QueryVideoMemoryInfo`) [4][6] every tick, applies Exponential Moving Average (EMA) smoothing with hysteresis bands, and smoothly drives actuators in *both* directions:

### Figure 4 — Closed-Loop Live VRAM Auto-Recovery & Leak Watchdog

```mermaid
flowchart LR
    BUD["Live Budget Probe (VK_EXT_memory_budget / DXGI)"] --> EMA["EMA Smoothing + Hysteresis Bands"]
    EMA -->|"Pressure Climbs (0.00 -> 0.55..0.67)"| TRIM["Evict Idle 2 MiB Reuse Slabs & Trim Workload"]
    EMA -->|"External App Closes (Pressure -> 0.00)"| REC["Bidirectional Recovery to Nominal (32 MiB Cap)"]
    TRIM -->|"Steady-State Samples"| WDG["OLS MemoryGrowthWatchdog (<= 1.0 MiB/min, 0.0000 Observed)"]
    REC -->|"Steady-State Samples"| WDG
```

**Live RTX 4060 Ti Proof (`--m3-pressure` & `--m5-soak`) [10]:**
- **M3 Single-Surge Test (`60` ticks):** An independent secondary Vulkan allocator grabbed **`1,920 MiB` (`+1.92 GB`)** of live `DeviceLocal` VRAM. Peak total usage hit **`6,127.22 / 7,181 MiB`** (`min headroom 912.66 MiB`, `peak pressure 0.5528`). The controller automatically dropped its budget clamp ratio to `0.8065`, evicted **`14` idle `2 MiB` slabs (`28 MiB`)**, and recovered symmetrically back to `Nominal` (`32 MiB` cap) at **Tick `47`** with `0` OOMs and `0` device-lost errors.
- **M5 3-Cycle Soak (`180` ticks):** Repeated the `+1,920 MiB` external VRAM spike **3 times back-to-back**. Peak VRAM reached **`6,259.66 / 7,181 MiB`** (`min headroom 630.17 MiB`, `peak pressure 0.6720`, `17` reuse slabs evicted), and ReXS recovered **3 out of 3 times** (`Ticks 42, 102, 162`) with `0` OOMs and `0` device-lost errors.

### 4.3 Why Older Ports Froze After ~20 Minutes on Linux (Triple-Layer Hoarding)
Community testing of legacy Windows forks running on Linux via Wine + `vkd3d-proton` revealed a notorious pattern: games ran fine for 15–20 minutes, then suddenly stuttered or froze completely. Why? **Triple-layer memory hoarding**:
1. **Layer 1 (Game Engine Heap):** The game streams new world chunks and holds onto resource descriptors.
2. **Layer 2 (Translation Layer Cache):** The port keeps its own shadow heaps and large placement pools pinned because descriptors aren't decoupled from physical blocks.
3. **Layer 3 (`vkd3d-proton` + Linux GPU Driver):** `vkd3d-proton` sub-allocates its own pools on top of Mesa/NVIDIA driver memory without unified budget pressure feedback back up to Layer 1.

When each layer caches "just in case" without talking to the others or freeing idle blocks under live `VK_EXT_memory_budget` pressure, VRAM + GTT quietly fills up over 20 minutes until the GPU thrashes across PCIe or hangs. Running native Vulkan directly (eliminating the `vkd3d-proton` middle layer), bounding reuse caches to `32 MiB`, decoupling descriptors from physical leases, and driving eviction from live `VK_EXT_memory_budget` breaks that chain completely.

### 4.4 Stopping Silent Leaks & Fake Speedups (`MemoryGrowthWatchdog` + Paired `ABBA`)
To ensure leaks or regressions never sneak back in, Stage `M5` introduced two automated mathematical guards [10]:
- **Rolling OLS `MemoryGrowthWatchdog` (`crates/rexs-rhi/src/watchdog.rs`):** Tracks rolling steady-state VRAM and RAM samples, ignores normal workload step-jumps (`> 64 MiB`) and cache-trim drops (`> 16 MiB`), and computes an **Ordinary Least-Squares (OLS) drift slope (`MiB/min`)**. If steady-state VRAM climbs above `1.0 MiB/min` with `>= 12 MiB` net growth across `4` consecutive windows, it emits a `LeakDetected` alert into `FlightRecorder`. In the 180-tick RTX 4060 Ti soak, the watchdog reported **`Healthy`** with **`0.0000 MiB/min`** tail slope and **`0` alerts**.
- **Paired `N >= 3` `A-B-B-A` Benchmark Harness (`crates/rexs-bench/src/abba.rs`):** Running "Old build then New build" fools benchmarks because GPU temperature, boost clocks, and OS background tasks drift over time. Running **`A -> B -> B -> A`** across at least `3` pairs cancels thermal and temporal drift, computing exact **median**, **IQR (interquartile range)**, **1% low**, and a noise-aware verdict (`SignificantGain`, `SignificantRegression`, or `NoisyInconclusive`). On live RTX 4060 Ti hardware (`64` `32×32` textures per run, `N = 3` pairs):
  - **Aligned VRAM (`unpooled 64 KiB` vs. `4 KiB small-tex pool`):** `4,194,304 B -> 262,144 B` (**`-93.75%`**, `SignificantGain`)
  - **Upload Time:** `12.9932 ms -> 1.1621 ms` (**`-91.06%` / `11.18x` faster**, `SignificantGain`)

---

## Chapter 5: Inside Our Shader Compiler & Hardware Ray Tracing (M4)

### The Everyday Mental Model
Suppose a concert pianist arrives with sheet music written specifically for an **AMD 64-voice choir (`Wave64`)**, and your hall only has an **NVIDIA 32-voice choir (`Wave32`)**. Earlier forks photocopied 170+ pages of original sheet music with handwritten edits and shipped those edited copies—creating copyright exposure and a maintenance mess whenever the music changed. ReXS does **not** ship a single edited shader file. Instead, we built a live music arranger that reads the console's raw bytecode at runtime, translates every note, branch, texture lookup, and ray-tracing cue into universal **SPIR-V 1.5**, and plays it cleanly on both 32-lane NVIDIA and 64-lane AMD hardware.

### 5.1 Why Old Forks Got Trapped Shipping 170+ Modified Shaders
Legacy ports shipped **`174` embedded HLSL/DXIL files inside shader-replacement directories** (`~638k` lines) because patching tricky console GPU idioms (like whole-wave quad operations or custom ray-tracing intrinsics) in a compiler felt hard. Shipping modified game shaders creates two fatal problems:
1. **DMCA / Copyright Exposure:** Modified original shader binaries or decompiled shader replacements carry rights-holder risk [9].
2. **Brittle Maintenance:** Hand-edited replacements break on different titles, patches, or GPU architectures and hide compiler bugs.

ReXS contains **zero** shader-replacement directories—enforced automatically by `xtask policy`.

### Figure 5 — RDNA2-to-SPIR-V Shader Compiler & Hardware RayQuery Pipeline

```mermaid
flowchart LR
    BC["RDNA2 Bytecode (ALU + if/else + IMAGE_SAMPLE + IMAGE_BVH64_INTERSECT_RAY)"] --> DEC["Rdna2Decoder (GFX10.3 32/64-bit Words)"]
    DEC --> IR["Typed SSA IR + Stage De-Merger (VS+HS / VS+GS)"]
    IR --> PRE["Pre-CFG Passes: Wave64 -> Wave32 / WWM + BVH64 -> RayQuery"]
    PRE --> CFG["Post-Dominator CFG (OpSelectionMerge / OpLoopMerge / OpPhi)"]
    CFG --> SPV["SPIR-V 1.5 Emitter & Validator"]
    SPV --> RT["RTX 4060 Ti RT Cores / Vulkan 1.4"]
```

### 5.2 ReXS's Compiler Pipeline (`crates/rexs-shader`)
Console GPUs execute **AMD RDNA2 (GFX10.3)** machine-word instructions [3]. `rexs-shader` compiles RDNA2 bytecode on the fly through a strict, ordered pipeline:
1. **RDNA2 Decoder (`rdna2.rs`):** Parses 32-bit and 64-bit GFX10.3 encodings (`SOP*`, `VOP*`, `MIMG`, `s_wqm_b64`, `IMAGE_BVH64_INTERSECT_RAY` `0xE6`, conditional branches, and `IMAGE_SAMPLE`).
2. **Typed SSA IR (`ir.rs`):** De-merges combined console shader stages (`VS+HS` / `VS+GS`) into clean Static Single Assignment (SSA) values.
3. **Pre-CFG Passes (`passes.rs`):** Lowers `Wave64 -> Wave32` and `s_wqm_b64` Whole-Wave Mode (WWM) operations, and expands `IMAGE_BVH64_INTERSECT_RAY` into inline `SPV_KHR_ray_query` operations [5].
4. **CFG Structurization & SPIR-V 1.5 (`passes.rs` + `spirv.rs`):** Converts conditional branches into structured control flow (`OpSelectionMerge`, `OpLoopMerge`, `OpPhi`) and emits validated SPIR-V 1.5 binaries [5].

**Why pass order matters (Pre-CFG Wave64 → Wave32 lowering):**  
If you structurize loops and `if/else` branches *before* converting 64-lane AMD subgroup operations (`s_wqm_b64` Whole-Quad/Whole-Wave Mode, cross-lane ballots) to 32-lane NVIDIA warps, `OpControlBarrier` or subgroup sync instructions can end up inside a divergent branch—causing undefined hangs on real GPUs. By hoisting WWM values and lowering `Wave64 -> Wave32` **before** CFG structurization, emitted SPIR-V 1.5 stays legal across both `Wave32` (NVIDIA) and `Wave64` (AMD) targets.

### 5.3 Hardware Ray Tracing (`IMAGE_BVH64_INTERSECT_RAY` → `OpRayQueryKHR`)
Xbox Series hardware ray tracing uses inline ray queries (`IMAGE_BVH64_INTERSECT_RAY`, opcode `0xE6`) [3] inside compute/pixel shaders rather than separate ray-generation shader tables. `crates/rexs-shader` lowers each `0xE6` instruction into **5 `SPV_KHR_ray_query` operations** (`OpRayQueryInitializeKHR`, `OpRayQueryProceedKHR`, `OpRayQueryGetIntersectionTypeKHR`, etc.) [5], while `crates/rexs-rhi/src/vulkan_rt.rs` builds real hardware **BLAS** (Bottom-Level Acceleration Structure), **TLAS** (Top-Level Acceleration Structure), and fence-serialized AS copies directly on the RTX 4060 Ti's RT cores [4][5].

**Verified RTX 4060 Ti Results (`--m4-rayquery` & `--m4-4k-parity`) [10]:**

| Hardware Test | Compiler Output | Verified GPU Result | Visual Accuracy & Speed |
| :--- | :--- | :--- | :--- |
| **RDNA2 Compute ALU** | `8` RDNA2 insns → `237` SPIR-V 1.5 words | `64 / 64` `f32` outputs bit-exact (`FNV-1a 0x817932814cf78f64`) | **100% Bit-Exact** (`2.912 ms` incl. setup) |
| **`64×64` Inline RayQuery** | `68` RDNA2 insns → `724` SPIR-V words (`1` BVH64 → `5` RayQuery ops) | Hardware BLAS (`2,816 B`), TLAS (`2,048 B`), serialized AS (`2,872 B`), `1,084 / 1,084` hits | **`SSIM = 1.000000`** (`0` diff px, **`0.445 ms`** GPU) |
| **`4K (3840×2160)` RT OFF** | `75` RDNA2 insns → `652` SPIR-V words (`1` WWM lowered) | `2,177,280 / 2,177,280` hits; `9 × 3.52 MiB` bounded `HOST_CACHED` readback chunks | **`SSIM = 1.000000`** (`0` diff px, **`1.546 ms`** GPU) |
| **`4K (3840×2160)` RT ON** | `84` RDNA2 insns → `841` SPIR-V words (`5` RayQuery ops) | **`8,294,400` (`8.29M`) hardware rays**, `2,469,869 / 2,469,869` hits; `9` chunks (`0` cap hits) | **`SSIM = 1.000000`** (`0.783 ms` GPU; `max diff = 1` at `52` edge px) |

*(Why is 4K RT ON `0.783 ms` faster than 4K RT OFF `1.546 ms` in this test? Because RT ON uses dedicated fixed-function RT-core hardware traversal on the RTX 4060 Ti instead of evaluating ray-triangle intersection math per pixel in shader ALU.)*

### 5.4 HDR10, VRR (G-Sync / FreeSync) & Cross-Platform Display Bridge
- **`crates/rexs-rhi/src/swapchain.rs`:** Supports **SDR sRGB**, **HDR10 (`A2B10G10R10_UNORM_ST2084`)**, and **scRGB Linear FP16**, plus **Fifo**, **Mailbox**, and **ImmediateAllowTearing (VRR)** present modes with a fence-drained `0×0`-safe window resize state machine (preventing crash-on-minimize bugs). Verified live on our display: `DXGI allow_tearing = true`, **`HDR10` active (`10 bpc`, `400 nits`)**, `VK_KHR_swapchain + VK_EXT_swapchain_colorspace = true` [4][6][10].
- **`crates/rexs-rhi/src/wsi.rs` (M5):** Adds cross-platform Vulkan surface negotiation across **Windows (`VK_KHR_win32_surface`)**, **Linux Wayland (`VK_KHR_wayland_surface`)** with fractional-scale & `0×0` resize coalescing, and **Linux X11/XCB (`VK_KHR_xcb_surface`)** with automatic fallback, plus vendor profiles for **Mesa RADV** (AMD Linux) and **NVIDIA**.

---

## Chapter 6: General Console System Shims & Shader Branching / Texture Sampling (Block 4)

### The Everyday Mental Model
Reaching `100%` import readiness is like preparing a foreign film studio's entire stage crew before shooting day one. Having the camera and lights (Vulkan and D3D12) isn't enough if the stunt coordinator (ray-tracing BVH builder), set designer (texture layout calculator), video scaler (FidelityFX upscaler), sound mixing desk (audio coprocessor), and projector booth (video playback bridge) don't understand the director's cues. Block 4 wired all five remaining studio departments cleanly—and taught our shader compiler how to make real `if/else` decisions while sampling live textures from GPU memory.

### 6.1 Five General Xbox GDK Subsystems (`100%` Import Audit Coverage)
Using only public hardware and developer specifications [5][6][7][8], Block 4 added five general runtime modules inside `crates/rexs-hle/src/` (committed in `ddad2ef`) [10]:

| Module (`crates/rexs-hle/src/`) | Console Library Surface | What It Does & How It Bridges to PC Hardware |
| :--- | :--- | :--- |
| **`bvh_builder.rs`** | `XboxBvhBuilder` | Implements `compute_prebuild_sizes`, `BvhBatchedBuildDesc`, serialized AS rehydration, AS copies, and 64-bit Morton code prep with `256 B` alignment, bridged directly to `rexs-rhi::GraphicsDevice` capability and fence contracts [5][6]. |
| **`xg_layout.rs`** | `xg_xs` (`XGCreateTextureComputer`, `XGSuggestSwizzleMode`) | Computes D3D12-aligned `256 B` row pitches and mipmap layouts across 2D, 3D, uncompressed (`RGBA8`/`RGBA16F`/`RGBA32F`/`D32F`), and block-compressed (`BC1`/`BC3`/`BC5`/`BC7`) textures—and routes textures `<= 64 KiB` straight into `rexs_rhi::SmallTexturePool` `4 KiB` sub-allocation [6][7]. |
| **`fidelityfx.rs`** | `amd_fidelityfx_loader` (`ffxCreateContext`, `ffxQuery`, `ffxDispatch`) | Models FidelityFX upscaler, frame-generation, denoiser, and blur contexts, standard quality scaling ratios (`1.0x` NativeAA through `3.0x` UltraPerformance), Halton jitter sequences, and dispatch telemetry spans [8]. |
| **`audio_apu.rs`** | `AcpHal`, `xapu`, `chad` | Implements the audio coprocessor virtual heap (`ApuCreateHeap`/`ApuAlloc`/`ApuMapVirtualAddress`), shape-context pools (`AcpHalAllocateShapeContexts`), `XApu` command/result queues, and `chad` hardware DSP stream lifecycle [7]. |
| **`video_bridge.rs`** | `Bink2` video playback bridge | Models planar YUVA frame buffer layouts (`BinkGetFrameBuffersInfo`), async worker thread management, seek/keyframe queries, and volume/loop controls without requiring external codec binaries [7]. |

**Why `587 / 587` imports (`0` unsupported) matters:**  
In Stage `M1`, our HLE import audit covered `90.6%` of a real 120 MB console executable's symbols, leaving `55` graphics, audio, upscaling, and video imports unsupported. With these five general GDK subsystems in place, audited coverage across **`68` libraries and `587` symbols jumped to `100.0%` (`0` unsupported: `474` native-forward, `74` implemented in Rust, `39` stubbed)** [10]—with **zero** copy-protection or security-check workarounds [9]. That means real multi-game software can resolve every library call at load time instead of crashing on missing imports.

### 6.2 Real `if/else` Branching & 2D Texture Sampling (`crates/rexs-shader`)
Real game shaders do far more than straight-line math—they branch conditionally (`if/else`) on material properties and sample 2D textures from GPU memory. Block 4 extended both the RDNA2 decoder and the SPIR-V compiler to handle both natively [3][5]:

1. **Structured `if/else` Control Flow (`OpSelectionMerge` + `OpBranchConditional` + `OpPhi`):**
   - `Rdna2Decoder` now decodes RDNA2 vector comparisons (`v_cmp_eq_u32`, `v_cmp_lt_u32`), conditional selects (`v_cndmask_b32`), and scalar branches (`s_cbranch_scc0`, `s_cbranch_scc1`, `s_cbranch_vccz`, `s_cbranch_vccnz`, `s_branch`) [3].
   - `passes.rs` computes post-dominators across basic blocks so diverging paths always converge cleanly at a valid merge block, emitting Vulkan-legal `OpSelectionMerge`, `OpBranchConditional`, and SSA `OpPhi` nodes without triggering driver validator errors [5].
2. **Hardware 2D Texture Sampling (`MIMG` `IMAGE_SAMPLE` → `OpImageSampleExplicitLod`):**
   - Decodes RDNA2 `MIMG` `IMAGE_SAMPLE`, `IMAGE_SAMPLE_L`, and `IMAGE_SAMPLE_LZ` instructions [3] and emits `OpTypeImage`, `OpTypeSampler`, `OpSampledImage`, and `OpImageSampleExplicitLod` bound to descriptor sets inside `rexs-rhi`.

**Live RTX 4060 Ti Proof (`rexs-gpu-probe --m4-shader-expanded`, `progress/traces/m4-shader-expanded-hardware.json`) [10]:**
- **Compiler Output:** `52` RDNA2 instructions compiled into **`616` SPIR-V 1.5 words** (`wave32` target, `4` IR blocks, `1` `OpSelectionMerge` control-flow merge, `1` `OpImageSampleExplicitLod` texture sample, `1` WWM op lowered).
- **Combined 4 KiB Pool + Shader Test:** A `64×64` dispatch sampled a real `32×32` `DeviceLocal` RGBA8 texture placed inside our `4 KiB` small-texture pool (`4,096 B` aligned vs. `65,536 B` standard -> **`61,440 B` / `93.75%` alignment saved**; vendor alignment `1,024 B` -> effective `4,096 B`) through a quadrant + checkerboard `if/else` split (**`2,048` `then`-branch pixels, `2,048` `else`-branch pixels**).
- **Visual Accuracy:** **`SSIM = 1.000000`**, **`0 / 4,096` differing pixels**, `max_channel_diff = 0`, exact match against the pure-Rust reference (`FNV-1a 0x6636909315dd4ab5`, `SHA-256 ee3a973bf2639fc98b8ab3fd6338cb25667875e8a48a9ab322f6b54589ef2063`), and **`rows_lost == 0`**.

---

## Chapter 7: Our 3-Layer Testing Strategy

### The Everyday Mental Model
Aerospace engineers never rely on just one kind of check. First they test every bolt in a lab rig, then they strap the real jet engine to a test stand and push it past redline, and finally test pilots fly repeatable routes in real weather before anyone sells a ticket. ReXS uses that exact **3-layer verification pyramid**:

```text
           /\
          /  \    Layer 3: Real-Game Deterministic Routes & Multi-Vendor Human Playtesting
         /----\            (Fixed traversal routes, 4K RT OFF/ON SSIM >= 0.990, RTX 4060 Ti + RX 7900 XTX)
        /      \
       /--------\  Layer 2: Live GPU Hardware Stress, Pixel-Oracle & Paired ABBA Gates (`rexs-gpu-probe`)
      /          \          (Vulkan + D3D12 LUID parity, +1.92 GB VRAM pressure soaks, 4K RayQuery, Watchdog, N>=3 ABBA)
     /------------\
    /______________\ Layer 1: Automated Unit, Schema & Safety CI (`windows-latest` + `ubuntu-latest`)
                              (`xtask policy`, `xtask devlog-check`, `cargo fmt`, `clippy -D warnings`, `cargo test`, `cargo-deny`)
```

1. **Layer 1 — Automated Unit, Schema & Policy Gates (Every Push & PR):**
   - Catches logic regressions, memory-table edge cases, invalid SPIR-V output, prohibited tokens/files, and copyleft dependencies in `< 60 seconds` on both Windows and Linux.
   - Enforces **`rows_lost == 0`** in `FlightRecorder` so silent log drops can never hide bugs or fabricate "zero errors."
2. **Layer 2 — Live GPU Hardware Stress, Pixel-Accuracy & Paired `ABBA` Gates (`rexs-gpu-probe`):**
   - Runs directly on real GPU silicon (`--m3-pressure`, `--m4-rayquery`, `--m4-4k-parity`, `--m4-shader-expanded`, `--m5-soak`).
   - Proves Vulkan and D3D12 match mathematically (`FNV-1a` / `SHA-256` / `SSIM >= 0.990`), tests bidirectional recovery under real external VRAM allocations (`+1,920 MiB`), verifies `MemoryGrowthWatchdog` stays `Healthy`, and runs `N >= 3` paired `A-B-B-A` comparisons so thermal drift cannot fake speedups.
3. **Layer 3 — Multi-Hour Endurance, Linux AMD Hardware Parity & Real-Program Visual Gates (M5 → M6):**
   - **Pending in M5:** Multi-hour continuous VRAM pressure endurance soak (`0` validation errors, `0` TDRs), real Linux **AMD Radeon RX 7900 XTX (24 GB)** Wayland/X11 + Mesa RADV parity runs, deterministic 4K visual diff captures (`SSIM >= 0.990` with both RT OFF and RT ON), and human manual playtesting across Windows and Linux before flipping the `ReXS -> Build1` switch at **`M6`**.

---

## Appendix: Living Progress Log & Verified Numbers Table

> **How to update this table:** Append one row per milestone verification or hardware test run. Never overwrite past verified rows—keep date, GPU/OS, command/run ID, and exact measured numbers so every change can be traced over time.

### A.1 Milestone Status Ledger (as of December 15, 2026)

| Stage | Title | Status | Key Gate Proof |
| :--- | :--- | :--- | :--- |
| **M0** | Project Setup & Safety | **PASS** | `xtask policy`, `devlog-check`, `cargo-deny`, private GitLab mirror, dual-OS CI green (`46s` Win / `21s` Linux) |
| **M1** | Reading Programs & CPU Translation | **PASS** | `299,257` `.pdata` functions scanned (`~0.24–0.26s`), `21` AMD sites patched (`~0.05 ms`), `0` `#UD` traps; expanded HLE audit **`100.0%`** (`587 / 587` symbols / `68` DLLs; `0` unsupported) |
| **M2** | Connecting to Your Graphics Card | **PASS** | 2-level `64 KiB` VA table, `4 KiB` pool (`84.38%` synthetic savings), Vulkan `1.4.357` + D3D12 `SM 6.7` pixel-exact clear (`0x0ad3189f66eda325`), triangle `SSIM = 0.999965` |
| **M3** | Background Loading & Smart Memory | **PASS** | Async transfer queue (`221` ops, `227` timeline fences), `4 KiB` pool (`93.75%` live savings), `4 MiB` readback cap, `+1,920 MiB` pressure recovery at Tick `47` |
| **M4** | Shaders, Ray Tracing & 4K Display | **PASS** | RDNA2 → SPIR-V 1.5 (`64/64` ALU bit-exact), `64×64` RayQuery (`SSIM 1.000000`, `445 µs`), `if/else` + `IMAGE_SAMPLE` (`SSIM 1.000000`, `0/4,096` diff px), 4K RT OFF (`1.546 ms`) & 4K RT ON (`8.29M` rays, `0.783 ms`, `SSIM 1.000000`), HDR10 + VRR |
| **M5** | Linux Support & Long Stability Tests | **IN PROGRESS** | `MemoryGrowthWatchdog`, Wayland/X11/RADV WSI, `3/3` soak recoveries (`0.0000 MiB/min` slope), `N=3` ABBA (`-93.75%` VRAM, `-91.06%` time) **PASS**; multi-hour soak & Linux RX 7900 XTX pending |
| **M6** | First Public Beta (`Build1`) | **PENDING** | Reproducible build/manifest, final `LICENSE` review, NVIDIA + AMD Windows/Linux matrix green, brand cutover `ReXS -> Build1` |

### A.2 Verified RTX 4060 Ti Hardware Measurements (`2026-12-15`)

| Date | Trace / Run ID | Metric Measured | Verified Result |
| :--- | :--- | :--- | :--- |
| **2026-12-15** | `m2-live-gpu-bringup` | Vulkan `1.4.357` + D3D12 `SM 6.7` clear & Vulkan triangle | Clear exact match (`0x0ad3189f66eda325`) on both APIs; Vulkan triangle `SSIM = 0.999965`; live budget `7,181 MiB`; `rows_lost = 0` |
| **2026-12-15** | `m3-live-vram-pressure` | 60-tick live `+1,920 MiB` VRAM pressure & bidirectional recovery | Peak `6,127.22 / 7,181 MiB`; min headroom `912.66 MiB`; `14` slabs (`28 MiB`) evicted; recovered Tick `47`; `4 KiB` align saved `93.75%`; `0` OOM/device-lost |
| **2026-12-15** | `m4-shader-rayquery-hardware` | RDNA2 compute ALU + `64×64` hardware `OpRayQueryKHR` | ALU `64/64` `f32` bit-exact; BLAS `2,816 B`, TLAS `2,048 B`, serialized `2,872 B`; `1,084/1,084` hits, `0` diff px, `SSIM = 1.000000`, `445 µs` |
| **2026-12-15** | `m4-4k-parity-hardware` | `3840×2160` (4K) RT OFF & RT ON + HDR10/VRR probe | HDR10 `10 bpc` (`400 nits`), VRR `allow_tearing=true`; RT OFF `1.546 ms` (`0` diff px, `SSIM = 1.000000`); RT ON `8.29M` rays `0.783 ms` (`2,469,869/2,469,869` hits, `SSIM = 1.000000`), `9 × 3.52 MiB` readback chunks |
| **2026-12-15** | `m4-shader-expanded-hardware` | RDNA2 `if/else` branching + `IMAGE_SAMPLE` on `4 KiB`-pooled `32×32` texture | `52` RDNA2 insns → `616` SPIR-V words (`1` `OpSelectionMerge`, `1` `OpImageSampleExplicitLod`); `then=2,048` / `else=2,048` px; `61,440 B` (`93.75%`) align saved; **`SSIM = 1.000000`**, `0/4,096` diff px (`0x6636909315dd4ab5`), `rows_lost = 0` |
| **2026-12-15** | `m5-soak-abba-hardware` | 180-tick 3-cycle soak + `MemoryGrowthWatchdog` + `N=3` paired `ABBA` | `3/3` recoveries (`T42, T102, T162`), peak `6,259.66 MiB`, min headroom `630.17 MiB`, watchdog `Healthy` (`0.0000 MiB/min`), `0` OOM/device-lost; `ABBA` `4 KiB` pool `-93.75%` VRAM (`4,194,304 -> 262,144 B`) & `-91.06%` time (`12.9932 -> 1.1621 ms`, `11.18x` faster, `SignificantGain`) |

---

## References, Specifications & Credits

### Technical Specifications & Legal References

- **[1] Microsoft Corporation.** *PE Format (PE and COFF Specification)* — PE32+ headers, `.reloc` base relocations, `.pdata` runtime exception directory, and `IMAGE_TLS_DIRECTORY64` static TLS. `learn.microsoft.com/windows/win32/debug/pe-format`
- **[2] Advanced Micro Devices (AMD).** *AMD64 Architecture Programmer's Manual, Volume 3: General-Purpose and System Instructions* — `CLZERO`, `EXTRQ`, `INSERTQ`, `MONITORX`, and `MWAITX` instruction encodings and semantics.
- **[3] Advanced Micro Devices (AMD).** *AMD RDNA 2 Instruction Set Architecture Reference Guide (GFX10.3)* — `SOP*`, `VOP*`, `MIMG`, `s_wqm_b64`, `IMAGE_SAMPLE`, `IMAGE_BVH64_INTERSECT_RAY` (`0xE6`), and scalar conditional branches.
- **[4] The Khronos Group.** *Vulkan 1.4 Specification* — `VK_EXT_memory_budget`, `VK_KHR_timeline_semaphore`, `VK_KHR_dynamic_rendering`, `VK_KHR_buffer_device_address`, `VK_KHR_push_descriptor`, `VK_KHR_swapchain`, and `VK_EXT_swapchain_colorspace`. `registry.khronos.org/vulkan/`
- **[5] The Khronos Group.** *Vulkan Ray Tracing (`VK_KHR_acceleration_structure`, `VK_KHR_ray_query`) & SPIR-V 1.5 Specification (`SPV_KHR_ray_query`)* — Inline ray query traversal and structured control flow (`OpSelectionMerge`, `OpLoopMerge`, `OpPhi`).
- **[6] Microsoft Corporation.** *Direct3D 12 & DXGI Specifications (`DirectX-Specs`)* — `ID3D12Device`, Small Resource Placement (`D3D12SmallResources`), `IDXGIAdapter3::QueryVideoMemoryInfo`, `DXGI_FEATURE_PRESENT_ALLOW_TEARING`, and `IDXGIOutput6` HDR10 metadata. `microsoft.github.io/DirectX-Specs`
- **[7] Microsoft Corporation.** *Microsoft Game Development Kit (GDK) Public Developer Documentation* — Xbox Graphics Texture Layout (`XG` / `XGCreateTextureComputer`), Audio Hardware Acceleration (`AcpHal` / `xapu` / `chad`), and console media lifecycle interfaces. `learn.microsoft.com/gaming/gdk/`
- **[8] Advanced Micro Devices (AMD).** *AMD FidelityFX SDK Open-Source Loader Contract* — `ffxCreateContext`, `ffxDestroyContext`, `ffxQuery`, `ffxDispatch`, quality modes, and Halton jitter guidance. `gpuopen.com/manuals/fidelityfx_sdk/`
- **[9] European Union & French Republic.** *EU Directive 2009/24/EC (Article 6 — Legal Protection of Computer Programs & Software Interoperability)*; *French Law No. 2004-575 (LCEN Art. 6-III-2)*; and *General Data Protection Regulation (GDPR)*.
- **[10] ReXS Internal Engineering Ledger.** *Verified Workspace Commits & Live Hardware Telemetry Traces* (`206de9a` through `ddad2ef`, `progress/milestones.json`, `progress/devlog/2026-12-15.json`, and `progress/traces/*.json`).

### Credits & Acknowledgments

- **Androtim** — Project Founder, Lead Architect & Maintainer (`ReXS` / `Build1`).
- **Traktool** — Independent Compatibility Researcher (cross-project hardware/memory forensics on PCIe WC readback cliffs & descriptor pinning, plus shared `OrviaKnowledge` benchmark schema discussions).
- **Community Testers & Reviewers** — Hardware testers, reviewers, and future contributors logged permanently in [`CREDITS.md`](../CREDITS.md).
