# Credits & Attribution Ledger

ReXS (working engineering codename for **XBuild**, starting with beta **`XBuild Build 1`**) maintains a permanent attribution ledger for maintainers, code contributors, reviewers, hardware testers, and public technical specifications.

---

## Maintainers

- **Androtim** — Project Founder & Lead Maintainer

---

## Contributors

*(Merged PR authors and subsystem contributors will be listed here with their contributions.)*

---

## Reviewers & Hardware Testers

*(Architecture reviewers and community testers contributing verified logs, reproductions, and benchmark runs will be listed here.)*

---

## From-Scratch Specification & Public Documentation References

ReXS / XBuild is authored from scratch against public, vendor-published technical documentation:

- **Microsoft PE/COFF & Win64 ABI Specifications** — PE32+ headers, section tables, import directories, `.pdata` unwind metadata, and x86-64 calling conventions (`learn.microsoft.com/windows/win32/debug/pe-format`).
- **Microsoft DirectX-Specs** — Direct3D 12 resource binding tiers, root signatures, fences, DXR 1.1 inline RayQuery, and DXGI memory budget/swapchain specifications (`microsoft.github.io/DirectX-Specs`).
- **Khronos Vulkan 1.3 / 1.4 & SPIR-V Specifications** — Core Vulkan 1.3/1.4, `VK_EXT_descriptor_indexing`, `VK_KHR_buffer_device_address`, `VK_KHR_push_descriptor`, `VK_KHR_timeline_semaphore`, `VK_EXT_memory_budget`, `VK_EXT_memory_priority`, `VK_EXT_pageable_device_local_memory`, `VK_KHR_ray_query`, and `VK_EXT_subgroup_size_control`.
- **AMD RDNA2 / RDNA3 / RDNA4 Public ISA Manuals** — GFX10.3 / GFX11 / GFX12 instruction encodings, wave execution masks, and scalar/vector memory semantics.
- **RFC 8259** — The JavaScript Object Notation (JSON) Data Interchange Format (used by `rexs-bench` telemetry schema).
