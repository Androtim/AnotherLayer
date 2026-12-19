# AnotherLayer Roadmap Status

**Updated:** December 19, 2026 (Entry #260 local preview, synced to `HEAD` `4779555`)
**Public Alpha Release:** `AnotherLayer Build 3` (Build 4 prep in progress; not yet published)
**Companion Launcher:** `AnotherLayer-Launcher v0.1.4-alpha.1` (MIT / Apache-2.0)
**Dependencies:** `0` external crates in `Cargo.lock` (pure Rust standard library)
**Community PRs:** `68` merged PRs in `CREDITS.md` (through PR `#81` + Launcher PR `#2`)
**Verified Real Hardware:** `15` GPUs across NVIDIA, AMD, and Intel Arc (including `vl4d`'s Windows 11 RX 6800 16 GB at `279.67 FPS` + 30-min soak PASS)

---

## Phase 1: Core Foundation (M0-M9)

- **Status:** **10/10 Complete** (shipped in `AnotherLayer Build 1` public alpha, followed by `Build 2` and `Build 3`).
- Covers workspace setup, adaptive memory telemetry, Vulkan 1.3/1.4 bring-up, DXBC/DXIL/RDNA2-to-SPIR-V shader compilation, hardware ray tracing, PE64 loading, W^X mapping, Win64 ABI trampolines, and public alpha packaging.

---

## Phase 2: Real-World App Compatibility (M10-M15)

Summary: **3 Done, 3 In Progress** (`M10`, `M11`, `M14` complete; `M12`, `M13`, `M15` actively advancing toward Build 4 and public beta).

### M10: DirectX 12 & DX12 Ultimate (Done)
- 26 unmodified MIT Microsoft DirectX 12 samples pass.
- `LayerBench v0.4.1` passes `9/9` suites and `102/102` checks (`SSIM 0.9996`, `0` HLE errors, `0` W^X violations, `0` COM leaks).
- `@Duty188` landed DXIL register-bound raw buffer byte addressing (`PR #79`) and SM5 `Texture2D<float4>.Load` emission (`PR #80`).

### M11: Open-Source 3D Engines (Done)
- 26 verified `bgfx` demos, `Godot 4.8` Forward+ and Mobile (`SSIM 0.9956` shadows, `SSIM 0.9984` wrap-up, live editor), `SDL3 v3.4.22` (`MAE = 0.0`), and `wgpu-native v29.0.1.1` (`MAE = 0.0`).

### M12: Windows Apps on Linux (In Progress)
- **1,090** deduplicated, unmodified, strictly permissive Win64 CLI tools verified live natively on Linux (zero Wine, zero Proton): `750 -> 1,086` in Entry `#243` (Batch 24), plus `4` newly unlocked tools in Entry `#245` `bcrypt` CLI retest (`1,090` total).
- **21** live pixel-verified unmodified Win64 desktop GUI apps rendering on Linux (Entries `#236`-`#257`), including `Alacritty`, `Lite-XL`, `Neovide`, `WezTerm -- /bin/sh` interactive shell, `Lapce` (53 MB Rust IDE), `objdiff`, `JereIDE`, `Rio` (first live `MSVCP140.dll`-linked GUI app), `FlashTester`, `Oculante`, `Ferrite`, `SpotiFast`, and `GridCraft`.
- Pure-Rust `MSVCP140.dll` C++11/17 runtime (`Entry #256`), `IDWriteLocalFontFileLoader`, Linux ConPTY PTY bridge, WGL-to-EGL OpenGL 4.x bridge, GDI32 software framebuffer, and X11 + Wayland native presentation.
- `@arthurvanl` landed live Linux guest `IXAudio2` playback (`PR #78`). `@Duty188` landed SEH/keyboard test serialization (`PR #81`) on top of the Wayland mouse (`PR #74`) and XKB keyboard/text stack (`PRs #75-#77`).
- Native Linux 3D passes `26/26` `bgfx` demos, `LayerBench 102/102`, `D3D12Multithreading`, `D3D12ExecuteIndirect`, `D3D12MeshletRender` (`VK_EXT_mesh_shader`), and `Godot 4.8` Forward+ on llvmpipe.

### M13: Everyday Windows Features (In Progress)
- **10-bit `P010` video decoding across all four major codecs:** H.264 High10 (`Entry #254`), HEVC Main10 (`Entry #251`), VP9 Profile 2 (`Entry #252`), and AV1 10-bit (`Entry #251`), alongside 8-bit Baseline/Main/High H.264, HEVC, VP9, and AV1.
- **HDR10 / HLG color pipeline (`Entry #258`):** BT.2020 to BT.709 tone-mapping (PQ ST.2084 and HLG) plus MP4 (`colr`, `cLLI`, `mDCv`) and WebM (`Colour`, `MasteringMetadata`) HDR metadata parsing, preserving `P010` passthrough while tone-mapping SDR RGB32 output.
- **Media Foundation interop (`Entries #252, #254`):** `IMFDXGIDeviceManager` and `IMFDXGIBuffer` handoff, SourceReader B-frame reorder/drain, and multi-track A/V seek and sync hardening.
- **Opus RFC 6716 precision (`Entries #234, #240, #247`):** `36/36` exact sample counts against `ffmpeg libopus`, with `+0.98` correlation on Hybrid/SILK mono streams and up to `+0.91` on CELT 128 kbps mono (`+0.80` stereo M/S 5 ms).
- **Pure-Rust `bcrypt.dll` asymmetric crypto (`Entry #244`):** ECDSA/ECDH P-256, RSA 512-4096 PKCS#1 v1.5 and RSASSA-PSS, HKDF, SP 800-108 counter-mode HMAC, and TLS PRF.
- **2D UI & fonts (`Entries #231, #233`):** Direct2D radial gradients, anti-aliasing, and clips, plus DirectWrite bounded SFNT system font discovery across Linux and Windows.

### M14: Heavy Apps & Smoothness (Done)
- `al-rhi` subrectangle clear Lavapipe crash root-cause fix and Vulkan PSO layout hardening (`Entry #241`).
- Earlier Entry `#160/#169` 3-run warm medians on RTX 4060 Ti reached `74.7` vs `67.5 FPS` at 4K Heavy.
- Latest Pre-Build 4 single-run capture (`Entry #242`, RTX 4060 Ti, `LayerBench v0.4.1`, `102/102` PASS, `SSIM 0.9996`):
  - **Standard (RT OFF):** 720p `2,595.0` vs `2,543.6`, 1080p `1,853.1` vs `1,464.0`, 1440p `1,246.6` vs `849.5`, **4K `682.1` vs `396.8 FPS` (`+72%` vs native D3D12)**.
  - **Heavy (RT ON):** 720p `143.5` vs `259.3`, 1080p `79.3` vs `144.0`, **1440p `98.3` vs `94.1 FPS` (`104%`)**, **4K `56.4` vs `68.8 FPS` (`82%` of native D3D12)**.

### M15: Security Hardening & First Public Beta (In Progress)
- **37,724 (`37,700+`) deterministic mutation fuzz cases** across all 6 workspace crates (`Entry #250` `al-hle`: `5,872`; `Entry #253` `al-loader` + `al-shader`: `5,621`; `Entry #255` `al-rhi` + `al-runtime` + `al-bench`: `26,231`) with zero panics and zero external crates.
- **Pre-Build 4 RTX 4060 Ti live hardware verification (`Entry #242`):** `--quick-test` READY (`60.00 FPS`, `0.377%` jitter), `272/272` `al-rhi` tests PASS, `LayerBench v0.4.1` Standard & Heavy `102/102` PASS each.
- **15 verified real GPUs** across NVIDIA, AMD, and Intel Arc (including `vl4d`'s Windows 11 RX 6800 16 GB at `279.67 FPS` + 30-min soak PASS).
- Companion `AnotherLayer-Launcher v0.1.4-alpha.1` live; remote catalog served from `site/launcher/catalog.json` (core kept at `Build 3` until Build 4 ships).
