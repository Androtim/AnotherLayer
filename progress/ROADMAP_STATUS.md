# AnotherLayer Roadmap Status

**Updated:** December 20, 2026 (Entry #363 local preview, Rev 3.9, synced to `main` `debbf06`)
**Public Alpha Release:** `AnotherLayer Build 3` (Build 4 prep in progress on `main`; not yet published)
**Companion Launcher:** `AnotherLayer-Launcher v0.1.6-alpha.1` (MIT / Apache-2.0)
**Dependencies:** `0` external crates in `Cargo.lock` (8 workspace packages, pure Rust standard library)
**Community PRs:** `68` merged PRs in `CREDITS.md` (through PR `#81` + Launcher PR `#2`)
**Verified Real Hardware:** `18` GPUs across NVIDIA, AMD, and Intel Arc (incl. `vl4d` RX 6800 16 GB, `@ElBiggus` & `stricttimerjl` RTX 5080, `Dude01` RTX 5070 Ti, RDNA4 RX 9070 XT, dual Arc B580, and handheld Arc B390)

---

## Phase 1: Core Foundation (M0-M9)

- **Status:** **10/10 Complete** (shipped in `AnotherLayer Build 1` public alpha, followed by `Build 2` and `Build 3`).
- Covers workspace setup, adaptive memory telemetry, Vulkan 1.3/1.4 bring-up, DXBC/DXIL/RDNA2-to-SPIR-V shader compilation, hardware ray tracing, PE64 loading, W^X mapping, Win64 ABI trampolines, and public alpha packaging.

---

## Phase 2: Real-World App Compatibility (M10-M15)

Summary: **3 Done, 3 In Progress** (`M10`, `M11`, `M14` complete; `M12`, `M13`, `M15` actively advancing through Build 4 prep toward public beta).

### M10: DirectX 12 & DX12 Ultimate (Done)
- 26 unmodified MIT Microsoft DirectX 12 samples pass.
- `LayerBench v0.4.1` passes `9/9` suites and `102/102` checks (`SSIM 0.9996`, `0` HLE errors, `0` W^X violations, `0` COM leaks).
- `@Duty188` landed DXIL register-bound raw buffer byte addressing (`PR #79`) and SM5 `Texture2D<float4>.Load` emission (`PR #80`).
- Live RTX 4060 Ti + Mesa Lavapipe E2E verification expanded across GS layered rendering, HS/DS triangle tessellation, `D3D12_LOGIC_OP`, barycentrics, stencil export, MSAA coverage, `SamplerComparisonState` PCF, indexed resource arrays, and `NonUniformResourceIndex` (`Entries #352-#361`).

### M11: Open-Source 3D Engines (Done)
- 26 verified `bgfx` demos, `Godot 4.8` Forward+ and Mobile (`SSIM 0.9956` shadows, `SSIM 0.9984` wrap-up, live editor), `SDL3 v3.4.22` (`MAE = 0.0`), and `wgpu-native v29.0.1.1` (`MAE = 0.0`).
- Pure-Rust HLSL compiler hardened for `f16tof32`/`f32tof16` (`iced_wgpu` gradient quads, `#356`/`#360`), indexed resource arrays (`#359`/`#361`), `ConstantBuffer<T>` + register spaces, nested struct/matrix 16-byte packing, `do-while` continue-in-switch, function overloads, and static const LUTs (`#362`).

### M12: Windows Apps on Linux (In Progress)
- **1,090** deduplicated, unmodified, strictly permissive Win64 CLI tools verified live natively on Linux (zero Wine, zero Proton).
- **332** live pixel-verified unmodified Win64 desktop GUI apps rendering on Linux Wayland (up from `21` in Rev 3.8; reached `332` in Entry `#355`), backed by **2,474** unique `PRE_EMIT_HLE_CATALOG` Win64 exports with **0 duplicates**.
- Real DX12/DXGI and OpenGL GUI apps verified live include `PaintFE`, `Koma`, `Alacritty`, `Lite-XL`, `Neovide`, `WezTerm`, `Lapce`, `Rio`, `Oculante`, `Ferrite`, `Envelist`, `Hikasa`, `Patina`, and `RingScan`.
- Fixed `ConnectNamedPipe` synchronous busy-spin (`208,427 -> 1` call on `PaintFE.exe`, `#346`), added non-reentrant `WndProc` lifecycle dispatch guard preventing winit 0.30 `RefCell` panics (`#341`), and audited **235** Win64 C ABI structs against Windows SDK 10.0.22000.0 (`2` real bugs fixed, `#332`).
- `@arthurvanl` landed live Linux guest `IXAudio2` playback (`PR #78`). `@Duty188` landed SEH/keyboard test serialization (`PR #81`) on top of the Wayland mouse (`PR #74`) and XKB keyboard/text stack (`PRs #75-#77`).
- Native Linux 3D passes `26/26` `bgfx` demos, `LayerBench 102/102`, `D3D12Multithreading`, `D3D12ExecuteIndirect`, `D3D12MeshletRender` (`VK_EXT_mesh_shader`), and `Godot 4.8` Forward+ on llvmpipe.

### M13: Everyday Windows Features (In Progress)
- **10-bit `P010` video decoding across all four major codecs:** H.264 High10 (`Entry #254`), HEVC Main10 (`Entry #251`), VP9 Profile 2 (`Entry #252`), and AV1 10-bit (`Entry #251`), alongside 8-bit Baseline/Main/High H.264, HEVC, VP9, and AV1.
- **HDR10 / HLG color pipeline (`Entries #258, #339`):** BT.2020 to BT.709 tone-mapping (PQ ST.2084 and HLG), MP4/WebM HDR metadata parsing, and `VK_EXT_hdr_metadata` / scRGB luminance sanitization.
- **Media Foundation interop (`Entries #252, #254`):** `IMFDXGIDeviceManager` and `IMFDXGIBuffer` handoff, SourceReader B-frame reorder/drain, and multi-track A/V seek and sync hardening.
- **Opus RFC 6716 precision (`Entries #234, #240, #247`):** `36/36` exact sample counts against `ffmpeg libopus`, with `+0.98` correlation on Hybrid/SILK mono streams and up to `+0.91` on CELT 128 kbps mono (`+0.80` stereo M/S 5 ms).
- **Pure-Rust `bcrypt.dll` asymmetric crypto (`Entry #244`):** ECDSA/ECDH P-256, RSA 512-4096 PKCS#1 v1.5 and RSASSA-PSS, HKDF, SP 800-108 counter-mode HMAC, and TLS PRF.
- **2D UI & fonts (`Entries #231, #233`):** Direct2D radial gradients, anti-aliasing, and clips, plus DirectWrite bounded SFNT system font discovery across Linux and Windows.

### M14: Heavy Apps & Smoothness (Done)
- Render-graph barrier coalescing (`Entry #329`: consecutive explicit barriers batched into single `vkCmdPipelineBarrier2` calls with layout chain folding).
- Extreme 4K VRAM headroom fix (`Entries #334, #339`): `budget_mb` restored from `5,071 -> 6,735 MiB` during Extreme 4K (`7,181 MiB` post-teardown), `0 MiB` leaked, and closed-loop proactive drain guard for rapid resolution switches.
- Latest RTX 4060 Ti Build 4 Prep benchmark (**Entry `#331`** on `main`, `102/102` checks PASS, `0.9996` PBR SSIM, exact Native DX12 visual match including Extreme 4K `0.2097` vs `0.2097` SSIM):
  - **Standard 4K RT Off:** **`708.75 FPS`** vs `404.73 FPS` native (**`175.1%`**, `1.12` vs `2.33 ms` GPU).
  - **Standard 4K RT Full:** **`438.86 FPS`** vs `359.28 FPS` native (**`122.2%`**, `1.95` vs `2.63 ms` GPU).
  - **Heavy 4K RT Off:** **`104.29 FPS`** vs `80.69 FPS` native (**`129.3%`**, `8.46` vs `11.69 ms` GPU).
  - **Heavy 4K RT Full:** **`75.68 FPS`** vs `72.10 FPS` native (**`105.0%`**, `12.22` vs `13.18 ms` GPU).
  - **Extreme 4K RT Full:** **`19.67 FPS`** vs `17.69 FPS` native (**`111.2%`**, `48.02` vs `54.34 ms` GPU).

### M15: Security Hardening & First Public Beta (In Progress)
- **95,499+ (`95,000+`) deterministic fuzz cases** across all 6+ workspace crates (`37,724` baseline in `#250/#253/#255` + `57,775` new randomized cases across `#290`, `#292`, `#320`, `#330`, `#333`, `#335`, `#337`, `#338`, `#340`, `#342`, `#344`, `#345`, `#347`, `#348`, `#350`, `#354`, `#356`, `#359`, `#362`) with zero panics and zero external crates in `Cargo.lock`.
- **18 verified real GPUs** across NVIDIA, AMD, and Intel Arc (incl. `@ElBiggus` & `stricttimerjl` RTX 5080, `Dude01` RTX 5070 Ti, `vl4d` RX 6800, `@groknt` RDNA4 RX 9070 XT, dual Arc B580, and `@krogoth2k` Arc B390 handheld).
- Companion `AnotherLayer-Launcher v0.1.6-alpha.1` live (zero GitHub API 403 rate limits, 1-click self-updates + auto-install, selectable ZIP reports, version-gated banners from `site/launcher/catalog.json` with `max_launcher_version: "0.1.5"`). Core remains on `Build 3` until Build 4 publishes.
