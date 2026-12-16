# Credits & Attribution Ledger

**AnotherLayer** (public beta series starting with **`AnotherLayer Build 1`**) maintains a permanent attribution ledger for maintainers, code contributors, reviewers, hardware testers, and public technical specifications.

---

## Maintainers

- **Androtim** — Project Founder & Lead Maintainer

---

## Contributors

- **[@arthurvanl](https://github.com/arthurvanl) (Arthur)** — Linux Mesa RADV (`AMD Radeon RX 6600`) hardware verification across all probe suites, `al-e2e`, and `--m5-render-graph`, non-Windows Vulkan-only probe fixes ([#8](https://github.com/Androtim/AnotherLayer/pull/8), [#10](https://github.com/Androtim/AnotherLayer/pull/10), [#14](https://github.com/Androtim/AnotherLayer/pull/14)), SPIR-V `OpGroupNonUniformQuadBroadcast` / `OpGroupNonUniformQuadSwap` opcode fix ([#9](https://github.com/Androtim/AnotherLayer/pull/9)), `xg_layout` BC5/BC7 & 3D mip-chain unit tests ([#11](https://github.com/Androtim/AnotherLayer/pull/11)), `--wsi-probe` Wayland/X11 rapid-resize smoke harness ([#12](https://github.com/Androtim/AnotherLayer/pull/12)), RDNA2 `v_lshlrev_b32` / `v_sqrt_f32` opcode fixes + `v_rsq_f32` & VOP2 `min`/`max` ([#13](https://github.com/Androtim/AnotherLayer/pull/13)), Vulkan `VK_EXT_subgroup_size_control` / Wave64 adapter probe ([#16](https://github.com/Androtim/AnotherLayer/pull/16)), `--m4-valu-parity` GPU vs Rust ULP verification ([#17](https://github.com/Androtim/AnotherLayer/pull/17)), pure-integer RDNA2 `v_cvt_pkrtz_f16_f32` lowering + `--m4-pkrtz-parity` ([#18](https://github.com/Androtim/AnotherLayer/pull/18), closing [#2](https://github.com/Androtim/AnotherLayer/issues/2)), and pure-`std` Linux `evdev` parser, sysfs gamepad discovery, non-blocking reader, `evdev_to_xinput` mapping & `al-evdev-probe` gamepad smoke probe completing Stage 5 (`M4`) ([#20](https://github.com/Androtim/AnotherLayer/pull/20), [#21](https://github.com/Androtim/AnotherLayer/pull/21), [#22](https://github.com/Androtim/AnotherLayer/pull/22), [#23](https://github.com/Androtim/AnotherLayer/pull/23))
- **[@Duty188](https://github.com/Duty188)** — Adaptive live-budget external surge scaling for `--m5-30min-soak` ([#19](https://github.com/Androtim/AnotherLayer/pull/19)), 5-minute and 30-minute NVIDIA RTX 4070 Nobara Linux 44 soak verification (`6/6` recoveries, `+0.0000 MiB/min` Healthy), and parallel `al-rhi` Vulkan test diagnosis
- **@chemoc** — Linux `M2` GPU bring-up (`al-gpu-probe`) D3D12 fallback fix (continuing Vulkan-only off Windows) and CachyOS Linux (`NVIDIA GeForce RTX 3060 12 GB`, driver `620.85.02`, Vulkan `1.4.357`) 30-minute endurance soak verification
- **[@PEVsufferer](https://github.com/PEVsufferer)** — RDNA2 `SOP1` / `SOP2` / `MUBUF` / `GLOBAL` / `MIMG` opcode and field-layout fixes checked against AMD's machine-readable ISA, with raw-word regression tests; synthetic `XInput` / `GameInput` tests isolated from connected gamepads; Windows 11 + NVIDIA GeForce RTX 3060 Ti 8 GB (driver `617.42`, Vulkan `1.4.351`) shader and ray-query probe verification ([#24](https://github.com/Androtim/AnotherLayer/pull/24)); `MIMG` non-sequential address (NSA) decoding for BVH64 rays and image sampling ([#25](https://github.com/Androtim/AnotherLayer/pull/25)); and decisive parallel `al-runtime` Windows heap-corruption repro & `--test-threads=1` isolation report ([#25](https://github.com/Androtim/AnotherLayer/pull/25))

---

## Reviewers & Hardware Testers

- **[@arthurvanl](https://github.com/arthurvanl) (Arthur)** — Full live Linux + AMD Mesa RADV (`RX 6600`, Vulkan `1.4.363`) hardware test suite including 4K RT ON (`SSIM 1.000000`), 30-minute endurance soak (`6/6` recoveries), and `spirv-val` verification ([#1](https://github.com/Androtim/AnotherLayer/issues/1), [#4](https://github.com/Androtim/AnotherLayer/issues/4), [#7](https://github.com/Androtim/AnotherLayer/issues/7))
- **[@Duty188](https://github.com/Duty188)** — Nobara Linux 44 + NVIDIA RTX 4070 (12 GB) hardware soak testing and multi-GPU adaptive surge scaling diagnosis ([#4](https://github.com/Androtim/AnotherLayer/issues/4), [#7](https://github.com/Androtim/AnotherLayer/issues/7))
- **@chemoc** — CachyOS Linux + NVIDIA GeForce RTX 3060 (12 GB, driver `620.85.02`, Vulkan `1.4.357`) 30-minute endurance soak verification (`6/6` recoveries, peak `8,106.31 MiB`, `100` evictions, `steady_ols=+0.0000 MiB/min`, `watchdog=Healthy`, `rows_lost=0`) and Linux `M2` bring-up D3D12 fallback fix
- **NERO** — Windows 11 Pro 25H2 + AMD Ryzen 5 3600 (6C/12T) + NVIDIA GeForce RTX 3070 8 GB (driver `621.47`, Vulkan `1.4.357`, D3D12 SM `6.7` / DXR Tier `3`) full hardware verification: `--compat-report` READY (`WASAPI` 48 kHz + `xinput1_4.dll` 1 slot), `--demo-window` 600 live frames (`60.00 FPS`, `1% Low 56.41`, `1.89%` jitter, `299.1 us` GPU), and full 30-minute `--m5-30min-soak` PASS (`1,800.00s`, `6/6` recoveries, peak `5,815.11 MiB` under `+1,856 MiB` surges, min headroom `1,065.52 MiB`, `steady_ols=+0.0000 MiB/min` Healthy, `181` 4 KiB pool hits saving `11.12 MiB`, `0` OOM, `rows_lost=0`)
- **smkog** — Windows 11 + AMD Ryzen 9 9950X3D + NVIDIA GeForce RTX 5090 FE 32 GB (driver `616.92`, Vulkan `1.4.351`, D3D12 SM `6.7`) full hardware verification: `--compat-report` READY (`31,419 MiB` budget, `WASAPI` 48 kHz, `xinput1_4.dll`), `--demo-window` 600 live frames (`60.00 FPS`, `1% Low 59.41`, `0.222%` jitter, `406.8 us` GPU), and full 30-minute `--m5-30min-soak` PASS (`1,800.00s`, `6/6` recoveries, peak `26,309.93 MiB` under `+8,064 MiB` surges, min headroom `3,344.71 MiB`, `steady_ols=+0.0000 MiB/min` Healthy, `181` 4 KiB pool hits saving `10.61 MiB`, `0` OOM, `rows_lost=0`)
- **vl4d** — First Windows 11 + AMD Radeon RX 6800 16 GB (`vendor=0x1002`, `device=0x73bf`, driver `32.0.21045.29003`, Vulkan `1.4.315`, D3D12 SM `6.7` / DXR Tier `2`) + AMD Ryzen 9 7900X (64 GB RAM) full hardware verification: `--compat-report` READY (automatic native `Wave64` `subgroup=64`, `ubo_align=16B`, `slab_4kib`, `hardware_ray_query`, `WASAPI` 48 kHz, `xinput1_4.dll`), `--demo-window` `1,959` live frames (`63.0 us` mean GPU, `0` errors, `clean_shutdown=true`, surfacing the `PresentMode=Fifo` frame-pacer double-wait fixed in `889dc5d`), and full 30-minute `--m5-30min-soak` PASS (`1,800.0s`, `31` samples, `6/6` recoveries, budget `15,569.21 MiB`, baseline `9,336.77 MiB`, peak `12,700.89 MiB` under `+3,968.0 MiB` surges, min headroom `1,931.52 MiB`, `162` pool evictions, `181` 4 KiB pool hits saving `11.12 MiB`, `1,459` timeline fences, `steady_ols=+0.0000 MiB/min` Healthy, `0` OOM, `0` device-lost, `rows_lost=0`)
- **Praisser** — First Laptop GPU hardware verification on Windows 11 + AMD Ryzen 7 6800H (16 GB RAM) + NVIDIA GeForce RTX 3070 Laptop GPU 8 GB (`vendor=0x10de`, `device=0x24dd`, Vulkan `1.4.357`, D3D12 SM `6.7` / DXR Tier `3`): `--compat-report` READY (`Wave32`, `hardware_ray_query`, `7,250.0 MiB` VRAM budget, `WASAPI` 48 kHz, `xinput1_4.dll` 1 connected controller) and full 30-minute `--m5-30min-soak` PASS (`1,800.0s`, `31` samples, `6/6` recoveries, `live_budget=7,250.0 MiB`, `baseline=4,366.61 MiB`, `peak=6,268.40 MiB` under `+1,920.0 MiB` surges, `min_headroom=864.68 MiB`, `peak_pressure=0.465`, `106` evictions, `181` 4 KiB pool hits saving `11.12 MiB`, `1,311` timeline fences, `steady_ols=+0.0000 MiB/min` Healthy, `0` OOM, `0` device-lost, `rows_lost=0`)
- **Traktool** — Independent architecture discussions and shared non-code hardware telemetry research (`OrviaKnowledge`)
- **brat48** - Policy checker (`xtask policy`) hygiene feedback

---

## From-Scratch Specification & Public Documentation References

AnotherLayer is authored from scratch against public, vendor-published technical documentation:

- **Microsoft PE/COFF & Win64 ABI Specifications** — PE32+ headers, section tables, import directories, `.pdata` unwind metadata, and x86-64 calling conventions (`learn.microsoft.com/windows/win32/debug/pe-format`).
- **Microsoft DirectX-Specs** — Direct3D 12 resource binding tiers, root signatures, fences, DXR 1.1 inline RayQuery, and DXGI memory budget/swapchain specifications (`microsoft.github.io/DirectX-Specs`).
- **Khronos Vulkan 1.3 / 1.4 & SPIR-V Specifications** — Core Vulkan 1.3/1.4, `VK_EXT_descriptor_indexing`, `VK_KHR_buffer_device_address`, `VK_KHR_push_descriptor`, `VK_KHR_timeline_semaphore`, `VK_EXT_memory_budget`, `VK_EXT_memory_priority`, `VK_EXT_pageable_device_local_memory`, `VK_KHR_ray_query`, and `VK_EXT_subgroup_size_control`.
- **AMD RDNA2 / RDNA3 / RDNA4 Public ISA Manuals** — GFX10.3 / GFX11 / GFX12 instruction encodings, wave execution masks, and scalar/vector memory semantics.
- **RFC 8259** — The JavaScript Object Notation (JSON) Data Interchange Format (used by `al-bench` telemetry schema).
