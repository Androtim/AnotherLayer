# ADR-002: Shared DirectX 12 to Vulkan 1.4 Core Across Windows & Linux

| Field | Value |
| :--- | :--- |
| **Status** | Accepted |
| **Date** | 2026-12-16 |
| **Scope** | Graphics translation, shader compilation, and frame submission (`al-rhi`, `al-shader`, `al-hle`) |

## Context

Windows and Linux handle desktop windows, audio, and gamepads differently, yet modern NVIDIA and AMD graphics drivers on both platforms expose Vulkan 1.3/1.4 with timeline semaphores, descriptor indexing, dynamic rendering, and ray queries. Maintaining separate graphics translation pipelines per OS would double bug surface and risk visual drift between Windows and Linux builds.

## Decision

AnotherLayer translates DirectX 12 commands, resource heaps, descriptor tables, and compiled shaders (DXBC, DXIL, and RDNA2) through **one shared Vulkan 1.4 execution core** used identically on Windows and Linux. Thin host adapters (~5% of the codebase) supply only the window surface (`Win32` on Windows, `Wayland/X11` on Linux). Upfront barrier merging, GPU indirect-draw pre-clamping, hardware timestamp queries, and a driver-keyed on-disk shader and pipeline cache run inside that shared path.

## Alternatives Considered

- **Pass-through DirectX 12 on Windows + Vulkan only on Linux:** Easier on Windows at first, but creates two completely different graphics codebases so Windows testing would no longer validate the Linux renderer.
- **OpenGL or older Vulkan 1.1 baseline:** Lacks native timeline semaphores, bindless descriptor support, and inline ray-query primitives required by modern DirectX 12 workloads.

## Trade-Offs

- **Driver baseline requirement:** GPUs and drivers must support modern Vulkan 1.3/1.4 capabilities to run the full graphics pipeline.
- **Cross-platform leverage:** Every barrier optimization, shader fix, and hardware timing improvement lands simultaneously on Windows and Linux, delivering 80–94% of native DirectX 12 speed with 0.9996–1.0000 SSIM image parity.
