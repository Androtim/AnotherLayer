# ReXS / XBuild — Append-Only Engineering Lab Notebook

**Project:** `ReXS` (working/engineering codename during `M0`–`M5`; final product name **`XBuild`** at `M6`, with beta releases named **`Build 1`**, **`Build 2`**, etc. — first public beta: **`XBuild Build 1`**)  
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
- [Specifications, Citations & Credits](#specifications-citations--credits)

---

## Entry #1 — 2026-12-15: Foundation, Workspace Architecture & Safety Guards (`M0`, `206de9a`–`020ad5e`)

### Why We Built This First
Before writing a single graphics call or binary loader, we needed a fresh codebase built strictly from public hardware and OS specifications, with automated guardrails that catch licensing mistakes, oversized binary blobs, leaked credentials, or non-neutral prose on every commit.

### 1.1 One-Way Workspace Dependency Graph
Instead of placing all code inside one giant crate (which slows down compiles and creates circular dependencies), the Rust workspace enforces a strict **Directed Acyclic Graph (DAG)** from bottom to top:

```mermaid
flowchart LR
    CORE["rexs-core (Leaf: Errors, CPU Flags, FlightRecorder)"]
    LDR["rexs-loader (PE32+, .reloc, TLS, .pdata ISA)"]
    RHI["rexs-rhi (Vulkan 1.4 + D3D12, GPU VA, Streaming, WSI)"]
    SHD["rexs-shader (RDNA2 Decoder, SSA IR, SPIR-V 1.5)"]
    HLE["rexs-hle (Win64 API-Sets + General GDK Runtime)"]
    BENCH["rexs-bench (Telemetry Schema + Paired ABBA Stats)"]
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
| **`rexs-core`** | Shared build info, structured `RexsError`, host CPU capability summary, and lossless 5-domain `FlightRecorder` (`rows_lost == 0`). | [`crates/rexs-core/src/telemetry.rs`](../crates/rexs-core/src/telemetry.rs) |
| **`rexs-loader`** | From-scratch PE32+ parser, section/RVA mapper, `.reloc` applier, static TLS slot allocator, and eager `.pdata` AMD-ISA rewriter. | [`crates/rexs-loader/src/pdata_isa.rs`](../crates/rexs-loader/src/pdata_isa.rs) |
| **`rexs-rhi`** | Thin backend seam (`Vulkan 1.3/1.4` + Windows `D3D12`), 2-level `64 KiB` GPU VA page table, `4 KiB` small-texture pool, async streaming, closed-loop VRAM recovery, HDR10/VRR swapchain, WSI, and OLS leak watchdog. | [`crates/rexs-rhi/src/lib.rs`](../crates/rexs-rhi/src/lib.rs) |
| **`rexs-shader`** | RDNA2 (`GFX10.3`) machine-word decoder, typed SSA IR, stage de-merger, pre-CFG `Wave64 -> Wave32` / WWM lowering, inline `RayQuery`, structured CFG, and SPIR-V 1.5 emitter. | [`crates/rexs-shader/src/spirv.rs`](../crates/rexs-shader/src/spirv.rs) |
| **`rexs-hle`** | Win64 API-Set / GDK import classifier (`587` symbols / `68` DLLs) and stateful runtime shims (`XMem`, `XAsync`, `XboxBvhBuilder`, `xg_xs`, `FidelityFX`, `AcpHal`/`xapu`, `Bink2`). | [`crates/rexs-hle/src/lib.rs`](../crates/rexs-hle/src/lib.rs) |
| **`rexs-bench`** | Out-of-process JSON report generator (`schema_version: 1`), `FrameStats`, and paired `N >= 3` `A-B-B-A` evaluator. | [`crates/rexs-bench/src/abba.rs`](../crates/rexs-bench/src/abba.rs) |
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
- **Offsite Private Backup & Governance Hardening:** `.github/workflows/backup-mirror.yml` triggers strictly on `push` (`main` / tags) and `workflow_dispatch` (never `pull_request`), pins `permissions: contents: read`, reads the backup remote strictly from encrypted secrets (`BACKUP_MIRROR_URL` or `GITLAB_MIRROR_TOKEN` + `GITLAB_MIRROR_REPO`), and masks URLs/tokens via `::add-mask::` so nothing leaks into logs. `.github/CODEOWNERS`, `docs/PUBLIC_LAUNCH_CHECKLIST.md`, `SECURITY.md`, and the EU/French GDPR/LCEN modal (`contact@minixs.dev`, `progress.minixs.dev`) in `site/index.html` lock down contributor and legal compliance [9].

---

## Entry #2 — 2026-12-15: Low-Level Binary Loader, Relocations, Static TLS & Eager `.pdata` AMD-ISA Translation (`M1`, `48e9a6f`–`0005564`)

### The Problem in Plain Terms
Both 64-bit Windows and 9th-generation Xbox Series software use Microsoft's **PE32+ (64-bit Portable Executable)** format [1]. Most x86-64 machine instructions inside a console binary are identical to standard Windows PC instructions—except for a small group of **AMD-only instructions** present on the console's Zen 2 processor (`CLZERO`, `EXTRQ`, `INSERTQ`, `MONITORX`, `MWAITX`) [2] that do **not** exist on Intel CPUs. When an Intel CPU hits those bytes, it triggers a **`#UD` (Undefined Instruction)** hardware fault. Catching `#UD` at runtime with a Windows Vectored Exception Handler (`VEH`) forces an expensive kernel round-trip on every single call.

Instead, `crates/rexs-loader` parses the executable cleanly from byte zero, relocates pointers, sets up thread-local storage, and walks the entire function table **before execution starts** so those AMD-only sites are rewritten once upfront—leaving `99.9999%` of native code untouched at `100%` CPU speed and producing **`0` runtime `#UD` traps**.

### 2.1 Exact PE32+ Header & RVA-to-File-Offset Math (`crates/rexs-loader/src/lib.rs`)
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
- **`.reloc` (`crates/rexs-loader/src/reloc.rs`):** If an image cannot load at its preferred `ImageBase`, we compute `delta: i64 = actual_base.wrapping_sub(preferred_image_base) as i64`. `DataDirectory[5]` holds sequential `IMAGE_BASE_RELOCATION` blocks: an `8`-byte header (`page_rva: u32`, `block_size: u32`) followed by `(block_size - 8) / 2` packed `u16` entries:
  - Bits `[15:12]` = `kind` (`0 = ABSOLUTE` padding, `3 = HIGHLOW` 32-bit patch with strict `i32` overflow check, `10 = DIR64` 64-bit pointer patch).
  - Bits `[11:0]` = `offset` inside the `4 KiB` page (`target_rva = page_rva + offset`).
- **Static TLS (`crates/rexs-loader/src/tls.rs`):** Reads the `40`-byte `IMAGE_TLS_DIRECTORY64` (`StartAddressOfRawData`, `EndAddressOfRawData`, `AddressOfIndex`, `AddressOfCallBacks`, `SizeOfZeroFill`, and `Characteristics` where bits `[23:20]` encode alignment `1usize << (code - 1)`). `TlsSlotManager` writes the assigned `tls_index` (`u32`) into `AddressOfIndex` and materializes `[template_data | zero_fill_bytes]` per thread so worker threads never corrupt each other's thread-local variables [1].

### 2.3 Eager `.pdata` Disassembly & Exact AMD-ISA Patch Bytes (`crates/rexs-loader/src/pdata_isa.rs`)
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

**Verified Local Binary Inspection (`rexs-inspect`, 120 MB PE64 executable) [10]:**
- **`.pdata` functions walked:** **`299,257`** (`22,485,869` decoded x86-64 instructions).
- **AMD-only sites discovered & patched:** **`21`** sites patched upfront in **`~0.05 ms` (`38–50 µs`)** after a **`~0.24s` (`~255 ms` total)** scan.
- **Runtime `#UD` traps:** **`0` unhandled `#UD` traps**.

### 2.4 Lossless 5-Domain `FlightRecorder` (`crates/rexs-core/src/telemetry.rs`)
Every loader, memory, RHI, and HLE action emits events into a mutex-protected, monotonically sequenced `FlightRecorder` organized across 5 domains (`loader`, `memory`, `rhi`, `hle`, `provenance`). Unlike ring buffers that silently drop events under burst load, `FlightRecorder` never discards telemetry (`rows_lost == 0` strictly enforced), strips host user paths (`sanitize_label`), separates `RunKind` (`SyntheticUnitHarness`, `LocalBinaryRecon`, `LiveHardware`), and exports both `flight_log.jsonl` and sanitized `OrviaKnowledge v0.1` JSON summaries.

---

## Entry #3 — 2026-12-15: Unified vs. Discrete Memory, 2-Level 64 KiB GPU Page Tables, 4 KiB Small-Texture Packing & Live Vulkan 1.4 / D3D12 Bring-Up (`M2`, `7ca94b9`–`4255533`)

### The Memory Problem in Plain Terms
A console uses **Unified Memory Architecture (UMA)**: CPU and GPU share one physical GDDR6 pool, so pointers and buffers pass directly between them. A discrete PC graphics card (like an RTX 4060 Ti or RX 7900 XTX) has **two physically separate memory banks**—System RAM for the CPU and high-speed VRAM for the GPU—connected across the PCIe bus.

Mixing CPU reads and GPU writes in the wrong memory heap causes a catastrophic performance cliff:
- **The Write-Combined (WC) ReBAR Readback Cliff:** Resizable BAR (`DEVICE_LOCAL | HOST_VISIBLE`) combines sequential CPU *writes* nicely, but CPU *reads* from WC memory bypass CPU L1/L2/L3 caches and stall across PCIe at **`~10–100 MB/s` (`500–1000 ns` per read)**—roughly **`12x` slower** (`26.3 vs. 313 GB/s`) than local cached memory.
- **Naive RAM↔VRAM Mirroring:** Keeping a full RAM shadow of every GPU buffer doubles total memory footprint.

### 3.1 Strict 5-Class Directional Ownership (`crates/rexs-rhi/src/lib.rs`)
To eliminate both traps permanently, `rexs-rhi` assigns every GPU allocation to one of 5 strict directional classes:

| `MemoryClass` | Telemetry Lane | Physical Backing | Directional Contract |
| :--- | :--- | :--- | :--- |
| **`GpuPrivate`** | `DeviceLocal` | Fast `DEVICE_LOCAL` VRAM only | Static textures, vertex/index buffers, render targets, BVHs. Never shadowed in RAM. |
| **`Upload`** | `Upload` | WC ReBAR (`DEVICE_LOCAL \| HOST_VISIBLE`) or host staging ring | **Strictly CPU write-only (`CPU -> GPU`).** CPU readbacks from this lane are forbidden. |
| **`Readback`** | `Readback` | `HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED` RAM | **Strictly `GPU -> CPU` readback**, hard-capped at `4 MiB/frame`. Never placed in WC ReBAR. |
| **`CoherentAliased`** | `HostMappedDynamic` | Discrete `DEVICE_LOCAL` + host shadow (or zero-copy on UMA APUs) | Tracks CPU writes via `64 KiB` dirty-page tracking (`MEM_WRITE_WATCH` / `PAGEMAP_SCAN`). |
| **`CpuPrivate`** | `TransientAliased` | Host cached RAM / timeline-fenced transient scratch | Loader metadata, heap shadows, and frame-aliased transient targets. |

### 3.2 Bit-Level 48-Bit 2-Level `64 KiB` GPU VA Page Table (`crates/rexs-rhi/src/gpu_va.rs`)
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

### 3.3 `4 KiB` Small-Texture Packing (`crates/rexs-rhi/src/allocator.rs`)
Standard placed textures on PC GPUs align to **`64 KiB` (`65,536 B`)** boundaries [6]. Streaming thousands of tiny `4–16 KiB` UI icons, lookup tables, or mip tails at `64 KiB` alignment wastes up to **15x** the actual texture bytes. `SmallTexturePool` packs up to **`16 × 4 KiB` textures into one `64 KiB` slab** (or `512` blocks inside a `2 MiB` device slab), cutting alignment waste by **`84.38%`** (`5,591,040 B` saved across `100` small textures in M2 unit checks) and **`93.75%`** (`3,686,400 B` saved across `60` textures on live GPU hardware) [10].

### 3.4 Zero-Dependency Dynamic FFI & Live Hardware Bring-Up (`vulkan.rs` & `d3d12.rs`)
To avoid MSVC SDK/CRT bloat and compile identically under `x86_64-pc-windows-gnu` and Linux, `rexs-rhi` loads `vulkan-1.dll` / `libvulkan.so.1` and `dxgi.dll` + `d3d12.dll` directly at runtime via `LoadLibraryA` / `GetProcAddress` (and `dlopen` / `dlsym` on Linux) using raw C/COM vtable dispatch. On non-Windows targets, `d3d12.rs` compiles as an explicit `ErrorKind::Unsupported` (`BackendUnavailable`) stub so Linux builds stay 100% clean.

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
- **Rolling OLS `MemoryGrowthWatchdog` (`crates/rexs-rhi/src/watchdog.rs`):** Filters single-tick workload step-jumps (`> 64 MiB`) and intentional cache trims (`> 16 MiB`), fits an Ordinary Least-Squares linear regression slope (`MiB/min`) across up to `32` steady-state samples, and only raises `LeakDetected` if slope exceeds `1.0 MiB/min` with `>= 12.0 MiB` net window growth for `4` consecutive windows. In the 180-tick RTX 4060 Ti soak, the watchdog reported **`Healthy`** with **`0.0000 MiB/min`** tail slope and `0` alerts (`rows_lost == 0`).
- **Paired `N >= 3` `A-B-B-A` Evaluator (`crates/rexs-bench/src/abba.rs`):** Running "all A then all B" is distorted by GPU boost temperature and background OS drift. Executing symmetric **`A -> B -> B -> A`** pairs cancels temporal drift and computes exact **median**, **IQR**, **1% low**, and a noise-aware verdict. On live RTX 4060 Ti (`N = 3` pairs, `64 × 32×32` textures per run):
  - **Aligned VRAM (`64 KiB unpooled` vs. `4 KiB SmallTexturePool`):** `4,194,304 B -> 262,144 B` (**`-93.75%`**, `SignificantGain`).
  - **Upload Time:** `12.9932 ms -> 1.1621 ms` (**`-91.06%` / `11.18x` faster**, `SignificantGain`).

---

## Entry #5 — 2026-12-15: Inside the RDNA2-to-SPIR-V Shader Compiler, Wave64→32 / WWM Lowering, Hardware RayQuery, 4K HDR/VRR & General Runtime Shims (`M4` + Block 4, `d660d12`, `70b044f`, `ddad2ef`)

### 5.1 RDNA2 (`GFX10.3`) Decoding, SSA IR & Mandatory Pass Ordering (`crates/rexs-shader`)
Console GPU shaders arrive as **AMD RDNA2 (`GFX10.3`)** machine words [3]. Earlier compatibility forks shipped `174` modified HLSL/DXIL shader files (`~638k` lines) to work around tricky console idioms—creating copyright exposure and brittle per-title hacks. ReXS ships **zero** modified shaders and compiles RDNA2 bytecode on the fly:

```mermaid
flowchart LR
    RDNA["RDNA2 Words (SOP/VOP/MIMG, s_wqm_b64, 0xE6 BVH64, if/else, IMAGE_SAMPLE)"] --> DEC["Rdna2Decoder (32/64-bit GFX10.3)"]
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
Console inline ray tracing uses `IMAGE_BVH64_INTERSECT_RAY` (opcode `0xE6`) [3]. `lower_bvh_to_ray_query` expands each `0xE6` instruction into **5 `SPV_KHR_ray_query` ops** (`OpRayQueryInitializeKHR`, `OpRayQueryProceedKHR`, `OpRayQueryGetIntersectionTypeKHR`, etc.) [5], while `vulkan_rt.rs` builds real hardware **BLAS**, **TLAS**, and fence-serialized AS copies directly on GPU RT cores [4][5].

**All Verified RTX 4060 Ti Shader & Ray-Tracing Hardware Runs (`rexs-gpu-probe`) [10]:**

| Run Mode / Trace | Compiler Pipeline Output | Live RTX 4060 Ti Execution | Accuracy & GPU Timing |
| :--- | :--- | :--- | :--- |
| **`--m4-rayquery` ALU** | `8` RDNA2 insns -> `237` SPIR-V 1.5 words | `64 / 64` `f32` outputs | **100% Bit-Exact** (`FNV-1a 0x817932814cf78f64`, `2.912 ms` incl. setup) |
| **`--m4-rayquery` (`64×64`)** | `68` RDNA2 insns -> `724` words (`1` BVH64 -> `5` RayQuery ops) | BLAS `2,816 B`, TLAS `2,048 B`, serialized `2,872 B`, `1,084 / 1,084` hits | **`SSIM = 1.000000`** (`0` diff px, **`0.445 ms`** GPU) |
| **`--m4-4k-parity` (`3840×2160` RT OFF)** | `75` RDNA2 insns -> `652` words (`1` WWM lowered) | `2,177,280 / 2,177,280` hits; `9 × 3.52 MiB` bounded `HOST_CACHED` chunks | **`SSIM = 1.000000`** (`0` diff px, **`1.546 ms`** GPU) |
| **`--m4-4k-parity` (`3840×2160` RT ON)** | `84` RDNA2 insns -> `841` words (`5` RayQuery ops) | **`8,294,400` (`8.29M`) hardware rays**, `2,469,869 / 2,469,869` hits; `9` chunks (`0` cap hits) | **`SSIM = 1.000000`** (**`0.783 ms`** GPU; `max diff = 1` on `52` edge px) |
| **`--m4-shader-expanded` (`64×64`)** | `52` RDNA2 insns -> `616` words (`4` blocks, `1` `OpSelectionMerge`, `1` `OpImageSampleExplicitLod`) | Sampled live `32×32` `DeviceLocal` `4 KiB`-pooled RGBA8 texture (`61,440 B` / `93.75%` align saved) across `2,048` `then` + `2,048` `else` px | **`SSIM = 1.000000`** (`0 / 4,096` diff px, `max_ch_diff = 0`, `FNV-1a 0x6636909315dd4ab5`, `rows_lost == 0`) |

*(Note on 4K timing: 4K RT ON finishes in `0.783 ms` vs. `1.546 ms` for RT OFF because RT ON offloads ray-triangle traversal to the RTX 4060 Ti's dedicated fixed-function RT cores instead of running ALU ray-intersection loops per pixel.)*

### 5.3 HDR10 / VRR Swapchain Bridge & Cross-Platform WSI (`swapchain.rs` & `wsi.rs`)
- **`crates/rexs-rhi/src/swapchain.rs`:** Implements `SDR sRGB`, `HDR10` (`A2B10G10R10_UNORM_ST2084`), and `scRGB Linear FP16` swapchains with `Fifo`, `Mailbox`, and `ImmediateAllowTearing` (VRR) plus a fence-drained `0×0`-safe resize state machine. Probed live on Windows: `DXGI allow_tearing = true`, **`HDR10` active (`10 bpc`, `400 nits`)**, `VK_KHR_swapchain + VK_EXT_swapchain_colorspace = true` [4][6][10].
- **`crates/rexs-rhi/src/wsi.rs`:** Implements cross-platform Vulkan surface negotiation across `VK_KHR_win32_surface` (Windows), `VK_KHR_wayland_surface` (Linux Wayland with fractional DPI scale + `0×0` resize coalescing), and `VK_KHR_xcb_surface` (Linux X11 fallback), plus `VendorDriverProfile::mesa_radv()` and `nvidia()` profiles.

### 5.4 Five General Runtime Shim Modules (`100.0%` Import Coverage, `ddad2ef`)
In `M1`, our audited import scan across **`68` libraries and `587` symbols** covered `90.6%`, leaving **`55` unsupported symbols**. Block 4 added five general runtime modules inside `crates/rexs-hle/src/` built strictly from public specs [5][6][7][8]:

| Module (`crates/rexs-hle/src/`) | Surface Modeled | Bridge & Hardware Link |
| :--- | :--- | :--- |
| **`bvh_builder.rs`** | `XboxBvhBuilder` (`compute_prebuild_sizes`, `BvhBatchedBuildDesc`, AS copies/rehydration, 64-bit Morton prep) | Aligns scratch/dest buffers to `256 B` and enforces `rexs-rhi::GraphicsDevice` fence/RT capability checks [5][6]. |
| **`xg_layout.rs`** | `xg_xs` (`XGCreateTextureComputer`, `XGSuggestSwizzleMode`) | Computes `256 B` D3D12 row pitches and mip chains (`2D`/`3D`, `RGBA8`/`RGBA16F`/`RGBA32F`/`D32F`/`BC1`/`BC3`/`BC5`/`BC7`) and routes `<= 64 KiB` textures directly into `rexs_rhi::SmallTexturePool` `4 KiB` packing [6][7]. |
| **`fidelityfx.rs`** | `amd_fidelityfx_loader` (`ffxCreateContext`, `ffxQuery`, `ffxDispatch`) | Models upscaler/frame-gen/denoiser contexts, quality scaling ratios (`1.0x`–`3.0x`), Halton jitter offsets, and `FlightRecorder` dispatch spans [8]. |
| **`audio_apu.rs`** | `AcpHal`, `xapu`, `chad` | Implements APU virtual heap (`ApuCreateHeap`/`ApuAlloc`), shape-context pools, `XApu` command/result queues, and `chad` DSP stream lifecycle [7]. |
| **`video_bridge.rs`** | `Bink2` video lifecycle | Models planar YUVA `BinkFrameBuffersInfo`, async thread control, seek/keyframe queries, and loop/volume state without proprietary codecs [7]. |

**Result:** Audited import coverage across all **`68` libraries and `587` symbols jumped from `90.6%` (`55` unsupported) to `100.0%` (`0` unsupported: `474` native-forward, `74` implemented in Rust, `39` stubbed)**—with zero copy-protection or security-check workarounds [10].

---

## Entry #6 — 2026-12-15: Live PE64 Memory Mapping (W^X), Native IAT Trampolines & Shader Loop Compilation (`OpLoopMerge`)

### 6.1 End-to-End PE64 Runtime Execution (`crates/rexs-runtime`)
Parsing a PE64 binary on disk (`rexs-loader`) proves our static decoder works, but running real x86-64 machine code requires putting those sections into live OS virtual memory, fixing pointers for ASLR, patching AMD-only instructions before the CPU sees them, wiring imported functions into our Rust runtime shims, and locking down page permissions so code is never simultaneously writable and executable (**`W^X`**).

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

1. **Aligned `W^X` Image Mapping (`crates/rexs-runtime/src/mapper.rs`):**
   - `MappedPe64Image::map_from_pe` allocates page-aligned virtual memory via Win32 `VirtualAlloc(..., MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)` on Windows (and POSIX `mmap(..., PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS)` on Linux), copies headers and sections to their exact virtual addresses, and leaves the buffer writable only during binding [1].
   - Once binding finishes, `finalize_wx_protections` invokes `VirtualProtect` / `mprotect` per section (`4 KiB` page granularity): executable `.text` becomes **`PAGE_EXECUTE_READ` (`RX`)**, read-only `.rdata`/`.pdata`/`.reloc`/headers become **`PAGE_READONLY` (`R`)**, and `.data` stays **`PAGE_READWRITE` (`RW`)**. `RWX` is never allocated; even sections marked both `MEM_EXECUTE` and `MEM_WRITE` are clamped strictly to `RX`, and `as_mut_slice()` rejects writes once locked.
2. **Relocation, Static TLS & Eager `.pdata` Patching (`crates/rexs-runtime/src/binder.rs`):**
   - Applies `.reloc` (`DIR64` / `HIGHLOW`) against the live OS ASLR delta `actual_base - preferred_image_base`.
   - Installs `tls_index` at `AddressOfIndex`, materializes the initial `[template_data | zero_fill]` thread slot, and records rebased TLS callback addresses.
   - Walks `.pdata` `RUNTIME_FUNCTION` records and patches AMD-only sites directly in `.text` while `.text` is still `RW`. For 3-byte `CLZERO` (`0F 01 FC`), it installs a 2-byte `EB rel8` jump to a 7-byte relay (`E8 rel32` + `EB rel8`) in nearby `0xCC` slack that calls our generated `REP STOSQ` cache-line-zeroing stub [2].
3. **Live `extern "win64"` IAT Trampolines (Zero Global State):**
   - Each imported symbol in `pe.imports` receives a **36-byte x86-64 Win64 ABI trampoline stub** inside a separate `W^X` `ExecutableThunkArena` (`RW` during emit -> `RX` before execution):
     ```text
     48 B8 <slot_ctx_ptr>   ; mov rax, slot_ctx
     48 83 EC 38            ; sub rsp, 0x38          (keep 16 B stack alignment + 32 B shadow)
     48 89 44 24 20         ; mov [rsp + 0x20], rax  (5th Win64 arg: *mut IatSlotContext)
     48 B8 <trampoline_fn>  ; mov rax, rexs_iat_trampoline
     FF D0                  ; call rax               (RCX, RDX, R8, R9 preserved intact)
     48 83 C4 38            ; add rsp, 0x38
     C3                     ; ret
     ```
   - The 8-byte host address of each stub is written into its IAT slot (`first_thunk_rva + i * 8`). When mapped x86-64 code executes `CALL qword ptr [rip + disp32]`, control enters `extern "win64" fn rexs_iat_trampoline(arg0, arg1, arg2, arg3, slot_ctx)`, which routes directly into `HleDispatchTable::dispatch` and returns the result in `RAX` [1].
4. **Verified End-to-End Execution (`crates/rexs-runtime/tests/live_pe64_exec.rs`):**
   - Synthesizes a 5-section PE64 executable (`.text`, `.rdata`, `.pdata`, `.reloc`, `.data`) containing a `DIR64`-relocated `.data` pointer (`RVA 0x5040`), static TLS (`16 B` template + `32 B` zero-fill + `2` callbacks), `CLZERO` (`0F 01 FC`) at `0x100C`, and two `CALL [rip + disp32]` IAT calls (`XSystemGetDeviceType`, `XMemAlloc`).
   - On Windows x86-64 (`i7-13700F`), `Pe64Runtime::execute_entry_point()` runs the mapped entry point natively after `W^X` locking: the patched `CLZERO` stub zeroes the `0xAA`-filled 64-byte cache line in `.data` (`0x5000..0x5040`) with **`0` `#UD` traps**, `XSystemGetDeviceType` returns `6` (`XboxScarlettAnaconda`), `XMemAlloc(0x2000, 0x1000, 0x42)` allocates `8,192 B` at `0x0000_0100_0000_0000`, and the entry function returns exact **`0x0000_0100_0000_0006`** with **`rows_lost == 0`**.

### 6.2 Shader Compiler Loop Control Flow (`OpLoopMerge`) & Graphics Stages (`Vertex` / `Fragment`)
Previously, `rexs-shader` handled forward `if/else` selection merges (`OpSelectionMerge`), which could not express iterative GPU loops. We extended `rdna2.rs`, `ir.rs`, `passes.rs`, and `spirv.rs` to lift backward RDNA2 branches into full structured SPIR-V 1.5 loops and graphics vertex/fragment stages [3][5]:

1. **Back-Edge Detection, Pre-Allocated `OpPhi` & `OpLoopMerge` (`ir.rs` + `spirv.rs`):**
   - Before lifting basic blocks, `lift_rdna2_to_ir` scans `s_branch` and `s_cbranch_*` instructions for backward targets (`target_block <= current_block`) and records `(header, latch)` pairs.
   - At each loop header, it scans the loop body `[header..=latch]` for written VGPRs/SGPRs (`s_add_u32`, `s_sub_u32`, `v_fma_f32`, etc.) and pre-allocates **`OpPhi`** nodes at the very top of the header block (seeding the `(preheader, initial_value)` edge). Once the latch block finishes lifting, the `(latch, updated_value)` incoming edge is backpatched onto every header `OpPhi`.
   - Top-tested loops emit `IrTerminator::LoopBranch` (`OpLoopMerge %merge %continue None` + `OpBranchConditional`), while bottom-tested `do-while` conditional back-edges insert a dedicated continue block (`IrTerminator::LoopHeaderBranch`) so SPIR-V dominance rules hold for both loop shapes [5].
   - During SPIR-V 1.5 codegen, forward-referenced `OpPhi` back-edge operands are recorded in `phi_patches` and resolved in word memory once every block's SSA values are emitted, and `validate_spirv` verifies that every `OpLoopMerge` is immediately followed by `OpBranch` or `OpBranchConditional`.
2. **Vertex & Fragment SPIR-V 1.5 Emitters (`rdna2.rs` + `ir.rs` + `spirv.rs`):**
   - Added RDNA2 `EXP` (`0b111110`) instruction decoding/encoding (`POS0` target `12`, `PARAM0` target `32`, `MRT0` target `0`) and IR ops `LoadInput`, `StoreBuiltInPosition`, and `StoreOutput`.
   - `emit_spirv` now emits valid **`OpExecutionModel Vertex`** (with `Block`-decorated `PerVertex` `BuiltIn Position` + `Location 0` color output) and **`OpExecutionModel Fragment`** (with `OpExecutionMode OriginUpperLeft` + `Location 0` input -> `Location 0` RGBA output) SPIR-V 1.5 modules alongside `GLCompute` [5].
3. **Live RTX 4060 Ti Hardware Verification (`rexs-gpu-probe --m4-shader-loops`):**
   - Compiled an **`11`-instruction RDNA2 compute shader** containing an **8-iteration counted `v_fma_f32` loop** (`acc = fma(acc, 1.125, in[gid.x])`, `s_cmp_lt_u32`, `s_cbranch_scc0`, `s_add_u32`, backward `s_branch`) into **`274` SPIR-V 1.5 words** (`4` IR blocks, `loop_merge_count = 1`, `2` `OpPhi` nodes).
   - Executed across `64` threads on live **`NVIDIA GeForce RTX 4060 Ti`** (`Vulkan 1.4.357`) and read back via `HOST_CACHED` staging (`256 B`, `0` cap hits, `12,276 µs` incl. pipeline setup):
     - **`diff_elements = 0 / 64`**, **`bit_exact_match = true`**, **`sha256_match = true`** (`SHA-256 2941438c313e31ac91832c38287af1b6518e225d02b8eca35311dee274cee68a`, `FNV-1a 0x351970b52ce1f1ac`), **`rows_lost = 0`** (`progress/traces/m4-shader-loops-hardware.json`) [10].

---

## Specifications, Citations & Credits

### Technical Specifications & Legal References

- **[1] Microsoft Corporation.** *PE Format (PE and COFF Specification)* & *x64 Calling Convention* — PE32+ headers, `.reloc` base relocations (`DataDirectory[5]`), `.pdata` `RUNTIME_FUNCTION` table (`DataDirectory[3]`), `IMAGE_TLS_DIRECTORY64` (`DataDirectory[9]`), `VirtualAlloc`/`VirtualProtect` `W^X`, and Win64 ABI stack/register rules. `learn.microsoft.com/windows/win32/debug/pe-format`
- **[2] Advanced Micro Devices (AMD).** *AMD64 Architecture Programmer's Manual, Volume 3: General-Purpose and System Instructions* — `CLZERO`, `EXTRQ`, `INSERTQ`, `MONITORX`, and `MWAITX` encodings and semantics.
- **[3] Advanced Micro Devices (AMD).** *AMD RDNA 2 Instruction Set Architecture Reference Guide (GFX10.3)* — `SOP*`, `VOP*`, `MIMG`, `s_wqm_b64`, `IMAGE_SAMPLE`, `IMAGE_BVH64_INTERSECT_RAY` (`0xE6`), and scalar conditional branches.
- **[4] The Khronos Group.** *Vulkan 1.4 Specification* — `VK_EXT_memory_budget`, `VK_KHR_timeline_semaphore`, `VK_KHR_dynamic_rendering`, `VK_KHR_buffer_device_address`, `VK_KHR_push_descriptor`, `VK_KHR_swapchain`, `VK_EXT_swapchain_colorspace`, and WSI extensions. `registry.khronos.org/vulkan/`
- **[5] The Khronos Group.** *Vulkan Ray Tracing (`VK_KHR_acceleration_structure`, `VK_KHR_ray_query`) & SPIR-V 1.5 Specification (`SPV_KHR_ray_query`)* — Inline ray query traversal, structured control flow (`OpSelectionMerge`, `OpLoopMerge`, `OpPhi`), and `OpImageSampleExplicitLod`.
- **[6] Microsoft Corporation.** *Direct3D 12 & DXGI Specifications (`DirectX-Specs`)* — `ID3D12Device`, Small Resource Placement (`D3D12SmallResources`), `IDXGIAdapter3::QueryVideoMemoryInfo`, `DXGI_FEATURE_PRESENT_ALLOW_TEARING`, and `IDXGIOutput6` HDR10 metadata. `microsoft.github.io/DirectX-Specs`
- **[7] Microsoft Corporation.** *Microsoft GDK Public Developer Documentation* — Xbox Graphics Texture Layout (`XG` / `XGCreateTextureComputer`), Audio Hardware Acceleration (`AcpHal` / `xapu` / `chad`), and console media lifecycle interfaces.
- **[8] Advanced Micro Devices (AMD).** *AMD FidelityFX SDK Open-Source Loader Contract* — `ffxCreateContext`, `ffxDestroyContext`, `ffxQuery`, `ffxDispatch`, quality modes, and Halton jitter guidance. `gpuopen.com/manuals/fidelityfx_sdk/`
- **[9] European Union & French Republic.** *EU Directive 2009/24/EC (Article 6 — Software Interoperability)*; *French Law No. 2004-575 (LCEN Art. 6-III-2)*; and *General Data Protection Regulation (GDPR)*.
- **[10] ReXS Engineering Ledger.** *Verified Workspace Commits & Live Hardware Telemetry Traces* (`206de9a` through Entry #6, `progress/milestones.json`, `progress/devlog/2026-12-15.json`, and `progress/traces/*.json` including `m4-shader-loops-hardware.json`).

### Credits & Acknowledgments

- **Androtim** — Project Founder, Lead Architect & Maintainer (`ReXS` → `XBuild`; beta series `Build 1`, `Build 2`, ...).
- **Traktool** — Independent Compatibility Researcher (hardware/memory forensics on PCIe WC readback cliffs & descriptor pinning, plus `OrviaKnowledge` benchmark schema discussions).
- **Contributors & Hardware Testers** — Permanently recorded in [`CREDITS.md`](../CREDITS.md).
