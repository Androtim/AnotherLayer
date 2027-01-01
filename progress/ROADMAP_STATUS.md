# AnotherLayer Roadmap Status

**Updated:** January 1, 2027 (Entry #952 local preview, Rev 4.1)
**Published Public Alpha:** `AnotherLayer Build 4` (live at `github.com/Androtim/AnotherLayer/releases/tag/build-4`; engineering now advancing toward `Build 5` / `Public Beta 1`)
**Companion Launcher:** `AnotherLayer-Launcher v0.1.6-alpha.1` (MIT / Apache-2.0)
**Dependencies:** `0` external crates in `Cargo.lock` (8 workspace packages, pure Rust standard library)
**Verified Real Hardware:** `18+` GPUs across NVIDIA, AMD, and Intel Arc on Windows and Linux
**CI Health:** `11+` consecutive green cross-platform CI runs on `main`

---

## What Works Today vs. Still in Progress

**Works today:**
- Native Vulkan 1.3/1.4 DirectX 12 and DX11 runtime written from scratch in pure Rust with zero external crates.
- Beats native Windows DirectX 12 at 4K across all 5 `LayerBench v0.4.1` presets on our RTX 4060 Ti test PC (`106.1%` to `180.0%`, `99.61%` exact pixels on Heavy RT Full).
- Runs real, unmodified 64-bit Windows apps natively on Linux (zero Wine, zero Proton) across `57+` compatibility batches, including C, C++, Go, Zig, Rust, and Haskell tools.
- Verified real DXC Shader Model 6.6 shader conformance validated by Khronos `spirv-val`, plus zero-leak teardown across repeated dual-adapter RTX 4060 Ti + Lavapipe GPU tests.
- Deep 1 MiB stack fuzzing and bounds hardening across D3D12 execution, SEH, audio, UI, and networking with zero external crates.

**Still in progress (moving toward Build 5 / Public Beta 1):**
- Broader everyday Windows desktop GUI app coverage (large apps still hit missing system, .NET CoreCLR, or media features).
- CPU-bound low-resolution streaming scenes (`+17.4%` faster in Entry #600; further optimization ongoing).
- Wider Linux AMD and Intel Arc driver verification from community testers.
- Remaining rare video color formats and older DirectX 11 edge cases.

---

## Phase 1: Core Foundation (M0-M9)

- **Status:** **10/10 Complete** (shipped in `AnotherLayer Build 1` public alpha, followed by `Build 2`, `Build 3`, and `Build 4`).
- Covers workspace setup, adaptive memory telemetry, Vulkan 1.3/1.4 bring-up, DXBC/DXIL/RDNA2-to-SPIR-V shader compilation, hardware ray tracing, PE64 loading, W^X mapping, Win64 ABI trampolines, and public alpha packaging.

---

## Phase 2: Real-World App Compatibility (M10-M15)

Summary: **3 Done, 3 In Progress** (`M10`, `M11`, `M14` complete; `M12`, `M13`, `M15` actively advancing past Build 4 toward `Build 5` / `Public Beta 1`).

### M10: DirectX 12 & DX12 Ultimate (Done)
- 26 unmodified MIT Microsoft DirectX 12 samples pass.
- `LayerBench v0.4.1` passes `9/9` suites and `102/102` checks (`0` HLE errors, `0` W^X violations, `0` COM leaks).
- Verified dual-adapter GPU pipelines covering tessellation, geometry shaders, bindless descriptor heaps, signed atomics, append/consume counters, shadow volumes, and Enhanced Barriers.

### M11: Open-Source 3D Engines (Done)
- 26 verified `bgfx` demos, `Godot 4.8` Forward+ and Mobile (`SSIM 0.9956` shadows, `SSIM 0.9984` wrap-up, live editor), `SDL3 v3.4.22` (`MAE = 0.0`), and `wgpu-native v29.0.1.1` (`MAE = 0.0`).
- Pure-Rust shader compiler validated against real Microsoft DXC Shader Model 6.6 outputs across Wave64 and Wave32 with Khronos `spirv-val`.

### M12: Windows Apps on Linux (In Progress)
- **57+ compatibility batches** of unmodified, strictly permissive Win64 software verified live natively on Linux (zero Wine, zero Proton, zero HLE errors, zero W^X violations).
- Covers major C, C++, Go, Zig, Rust, and Haskell releases including `FFmpeg n9.1`, `ImageMagick 7.1.2`, `CPython 3.13`, `Zig 0.17.1`, `Pandoc 3.15`, `7-Zip`, `SQLite`, `DuckDB`, `Z3 4.14.1` / `4.12.1`, `Pulumi`, `Podman`, `govc`, `aws-iam-authenticator`, `Zellij`, `Cobalt`, `Lean elan`, `Typst`, `Ruff`, `Biome`, `NASM`, and `Fossil`, plus unblocked `OpenBLAS`, `OSQP`, `hostfxr.dll`, and HotSpot `jvm.dll` import resolution.
- Real desktop GUI apps verified include `Alacritty`, `Tracy`, `RenderDoc`, `Neovide`, `LOVE 2D`, `Lite-XL`, `WezTerm`, `Lapce`, `Rio`, `Oculante`, `Ferrite`, and `PaintFE`.
- Active follow-ups: `.NET` `coreclr.dll` remaining exports and OpenJDK sibling DLL discovery (`java.dll`), plus broader desktop GUI coverage.

### M13: Everyday Windows Features (In Progress)
- **10-bit `P010` video decoding across four major codecs:** H.264 High10, HEVC Main10, VP9 Profile 2, and AV1 10-bit, plus 8-bit profiles.
- **HDR10 / HLG color pipeline:** BT.2020 to BT.709 tone-mapping (PQ ST.2084 and HLG), MP4/WebM HDR metadata parsing, and `VK_EXT_hdr_metadata` luminance safety checks.
- **Audio, crypto, 2D UI & fonts:** Opus RFC 6716 decoder, live Linux `IXAudio2` playback, pure-Rust `bcrypt.dll` asymmetric crypto, Direct2D gradients/AA/clips, and DirectWrite OS font discovery.
- Ongoing hardening across Media Foundation, WinSock/WinINet/WinTrust, Direct2D, GDI/DirectWrite, DXGI, audio, and UI bridges.

### M14: Heavy Apps & Smoothness (Done, Continuously Expanded)
- **Published Build 4 4K benchmark (Entry #595, RTX 4060 Ti, `LayerBench v0.4.1`, `102/102` checks, `0` leaks):**
  - **Standard 4K RT Off:** `706.82 FPS` vs `392.69 FPS` native (`180.0%`, `1.12 ms` GPU).
  - **Standard 4K RT Full:** `427.50 FPS` vs `335.51 FPS` native (`127.4%`, `2.00 ms` GPU).
  - **Heavy 4K RT Off:** `107.88 FPS` vs `78.20 FPS` native (`138.0%`, `8.41 ms` GPU).
  - **Heavy 4K RT Full:** `76.67 FPS` vs `72.29 FPS` native (`106.1%`, `12.19 ms` GPU; `99.61%` exact pixels, `69.21 dB` PSNR vs native DX12).
  - **Extreme 4K RT Full:** `19.84 FPS` vs `17.74 FPS` native (`111.8%`, `47.75 ms` GPU).
- **CPU-bound 1440p streaming speedup (Entry #600):** `+17.4%` warm avg FPS (`5,775.6 -> 6,782.6 FPS`), `+21.6%` 1% low, `-15.2%` wall time. Low-resolution tuning continues.
- **Dual-adapter GPU pipeline wave (Dec 23 to Jan 1):** `13+` recent rounds (`Entries #900-#948` and earlier wave `#604-#899`) of end-to-end AAA pipeline tests on both RTX 4060 Ti and Mesa Lavapipe covering signed 32-bit atomics, NPOT HDR mip chains, `AppendStructuredBuffer` -> `ExecuteIndirect`, stencil shadow volumes, SSR, GPU particles, Gray-Scott, VSM, Toksvig mip AA, JFA SDF, SSAO, and deferred lighting, every one passing with zero leaked slabs or buffers on teardown.
- **Real DXC Shader Model 6.6 conformance (`Entry #949` and earlier rounds):** FP16/INT16 neural post-FX, 64-bit integer atomics, sparse virtual texturing, `SV_Barycentrics`, `SV_InnerCoverage`, Wave/Quad ops, bindless descriptor heaps, mesh/amplification culling, ocean tessellation, 4-layer instanced CSM geometry shaders, DXR 1.1 procedural + callable libraries, compute `RayQuery` volumetric fog, and dual-source blending, validated by Khronos `spirv-val`.

### M15: Security Hardening & Next Public Release (In Progress)
- **Deep 1 MiB stack fuzzing & bounds hardening (through Entry #949):** Fixed real integer-overflow, shift-overflow, out-of-bounds GPU write, and resource-cap bugs across D3D12 execution (`al-rhi`), DXGI/Winsock/sync/input (`al-hle`), SEH/VFS/audio/UI (`al-runtime`, `al-hle`), PE parsing (`al-loader`), and shader optimization/DXIL parsing (`al-shader`), with zero panics on explicit 1 MiB worker thread stacks and zero external crates.
- **Green CI streak:** `11+` consecutive green cross-platform CI runs on `main`.
- **18+ verified real GPUs** across NVIDIA, AMD, and Intel Arc, supported by companion `AnotherLayer-Launcher v0.1.6-alpha.1`.
- Next milestone: package **Build 5 / Public Beta 1** once broader everyday desktop app compatibility and Linux driver sweeps reach target stability.
