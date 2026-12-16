# ADR-003: Closed-Loop Adaptive VRAM Control Instead of Hardcoded GPU Tiers

| Field | Value |
| :--- | :--- |
| **Status** | Accepted |
| **Date** | 2026-12-16 |
| **Scope** | GPU memory allocator, small-texture pooling, and mip streaming (`al-rhi`) |

## Context

Desktop and laptop GPUs span 8 GB to 32 GB of video memory, and available headroom changes constantly while a program is running—for example, when a browser, video app, or desktop compositor allocates memory in the background. Static lookup tables based on GPU model names or fixed VRAM thresholds routinely mispredict real free memory, causing sudden stutters or out-of-memory crashes.

## Decision

AnotherLayer drives memory management from a **closed-loop feedback controller** that continuously reads live driver budget and usage signals (`VK_EXT_memory_budget`) alongside a 4 KB small-texture pool and 2-level 64 KB virtual page tables. When free headroom drops, the runtime smoothly trims idle slabs and streams down texture mip levels; when external pressure clears, it streams full-detail assets back in automatically.

## Alternatives Considered

- **Static per-GPU or per-VRAM-size tiers** (e.g., hardcoded `8 GB` vs. `16 GB` rules): Simple to write, but brittle on laptops, shared-memory setups, or multi-app desktops where background workloads shrink available VRAM mid-session.
- **Letting allocations fail and relying on OS paging:** Causes severe PCIe frame-time spikes or device resets under sustained multi-gigabyte pressure.

## Trade-Offs

- **Continuous accounting:** Requires live slab residency tracking, bounded staging/readback rings, and a background leak watchdog to ensure trim and restore cycles stay glitch-free.
- **Resilience across hardware:** Verified across 30-minute unattended endurance tests with 6 multi-gigabyte surges on 8 GB to 32 GB NVIDIA and AMD GPUs: 6/6 full recoveries and zero memory leaks (`+0.00 MiB/min`).
