# Collaborator Starter Issues (`ReXS` → `XBuild` / `Build 1`, `Build 2`, ...)

> **Status:** Ready to open once `Androtim/ReXS` transitions from private preview to public visibility.  
> **Contribution rules:** Every PR must follow [`CONTRIBUTING.md`](../CONTRIBUTING.md) (100% original work from public hardware/API specs, `// Spec:` annotations on new ISA/ABI/graphics constants, local verification output pasted in the PR, and zero third-party copyrighted binaries, assets, or shaders). Every merged contributor is permanently credited in [`CREDITS.md`](../CREDITS.md).

---

## Issue 1 — `[Linux / AMD] Run rexs-gpu-probe on RX 7900 XTX / RDNA3/4 (Mesa RADV) & verify 4 KiB small-texture alignment`

- **Suggested Labels:** `help wanted`, `linux`, `rhi`, `hardware-verification`
- **Milestone:** `M5` (`M5-G1`)
- **Summary:**
  Our cross-platform Vulkan WSI negotiation and vendor quirk layer (`VendorDriverProfile::mesa_radv()`) is unit-tested in CI, and all hardware probes (`--m3-pressure`, `--m4-rayquery`, `--m4-shader-expanded`, `--m4-4k-parity`, `--m5-soak`) have passed on Windows + NVIDIA RTX 4060 Ti. We need live hardware verification on Linux with AMD RDNA3/4 (specifically Radeon RX 7900 XTX on Mesa RADV) to validate `vkGetImageMemoryRequirements` small-texture alignment behavior, `VK_EXT_memory_budget` headroom reporting, and native `Wave64` shader lowering (`WaveTarget::Wave64`).
- **Files to Inspect / Update:**
  - [`crates/rexs-rhi/src/wsi.rs`](../crates/rexs-rhi/src/wsi.rs)
  - [`crates/rexs-rhi/src/vulkan_streaming.rs`](../crates/rexs-rhi/src/vulkan_streaming.rs)
  - [`crates/rexs-rhi/src/bin/rexs-gpu-probe.rs`](../crates/rexs-rhi/src/bin/rexs-gpu-probe.rs)
  - [`progress/config.json`](../progress/config.json) & [`progress/milestones.json`](../progress/milestones.json) (only after verified logs are reviewed)
- **Acceptance Criteria:**
  1. Run `cargo run --release -p rexs-rhi --bin rexs-gpu-probe` across default, `--m3-pressure`, `--m4-rayquery`, `--m4-shader-expanded`, `--m4-4k-parity`, and `--m5-soak` on Linux + Mesa RADV.
  2. Report observed `vkGetImageMemoryRequirements` alignment (`observed_alignment_bytes` vs `effective_pool_alignment_bytes`) and `VK_EXT_subgroup_size_control` Wave64 availability.
  3. Verify `SSIM >= 0.990`, `0` validation/device-lost errors, `MemoryGrowthWatchdog` status `Healthy`, and `rows_lost == 0`.

---

## Issue 2 — `[Shaders] Add RDNA2 loop control flow (OpLoopMerge) and extended VOP3 ALU opcodes in rexs-shader`

- **Suggested Labels:** `help wanted`, `shaders`, `good first issue`
- **Milestone:** `M4` / `M5`
- **Summary:**
  `crates/rexs-shader` currently decodes straight-line `SOP*`/`VOP*`, `s_wqm_b64`, `IMAGE_BVH64_INTERSECT_RAY` (`0xE6`), `IMAGE_SAMPLE*`, and structured `if/else` branching (`OpSelectionMerge` + `OpBranchConditional` + `OpPhi`). Real compute and pixel workloads also rely on counted and conditional loops (`s_cbranch_scc0`/`1` back-edges) and additional `VOP3` ALU encodings (such as `v_mad_f32`, `v_fma_f32`, `v_min_f32`, `v_max_f32`, and `v_cvt_pkrtz_f16_f32`).
- **Files to Inspect / Update:**
  - [`crates/rexs-shader/src/rdna2.rs`](../crates/rexs-shader/src/rdna2.rs) (GFX10.3 `VOP3` decode + `// Spec:` AMD RDNA2 ISA citations)
  - [`crates/rexs-shader/src/ir.rs`](../crates/rexs-shader/src/ir.rs) (loop header / back-edge representation)
  - [`crates/rexs-shader/src/passes.rs`](../crates/rexs-shader/src/passes.rs) (`structurize_cfg` loop detection ensuring pre-CFG `lower_wave64_to_wave32` remains intact)
  - [`crates/rexs-shader/src/spirv.rs`](../crates/rexs-shader/src/spirv.rs) (`OpLoopMerge` emission and structural validator checks)
- **Acceptance Criteria:**
  1. Add `Rdna2Decoder` + `Rdna2Encoder` round-trip tests for the new `VOP3` opcodes with official AMD RDNA2 ISA `// Spec:` comments.
  2. Emit valid `OpLoopMerge` + `OpBranch` / `OpBranchConditional` SPIR-V 1.5 blocks for a loop-sum RDNA2 kernel (e.g., 8-iteration accumulation loop) and verify structural validation passes.
  3. Add a hardware or reference parity test confirming bit-exact `f32` output against a pure-Rust reference evaluator, and pass `cargo test --workspace` + `cargo clippy --workspace --all-targets -- -D warnings`.

---

## Issue 3 — `[D3D12] Add live D3D12 gradient-triangle & textured-quad hardware draw parity with Vulkan`

- **Suggested Labels:** `help wanted`, `d3d12`, `windows`, `rhi`
- **Milestone:** `M2` / `M5`
- **Summary:**
  `crates/rexs-rhi/src/d3d12.rs` currently boots live Windows DXGI 1.4 / D3D12 COM adapters via zero-dependency vtable FFI, queries `IDXGIAdapter3::QueryVideoMemoryInfo`, probes tearing/HDR10 capabilities, and passes the live `oracle_clear_color` draw oracle (`FNV-1a 0x0ad3189f66eda325`). Extending `D3D12Device` to execute `oracle_gradient_triangle` and `oracle_textured_quad` will establish full side-by-side Windows D3D12 vs. Vulkan reference parity on identical GPU LUIDs.
- **Files to Inspect / Update:**
  - [`crates/rexs-rhi/src/d3d12.rs`](../crates/rexs-rhi/src/d3d12.rs)
  - [`crates/rexs-rhi/src/oracle.rs`](../crates/rexs-rhi/src/oracle.rs)
  - [`crates/rexs-rhi/src/bin/rexs-gpu-probe.rs`](../crates/rexs-rhi/src/bin/rexs-gpu-probe.rs)
- **Acceptance Criteria:**
  1. Implement live D3D12 PSO/root-signature creation and `HOST_CACHED` readback for `build_oracle_gradient_triangle()` and `build_oracle_textured_quad()` using pure-Rust COM vtables (no MSVC runtime or external crate bloat; `cargo check` on Linux must stay green via the `#[cfg(not(windows))]` stub).
  2. Verify `SSIM >= 0.995` between D3D12, Vulkan, and `ReferenceRhiDevice` on identical LUID hardware via `rexs-gpu-probe`.
  3. Keep `cargo run -p xtask -- policy`, `cargo fmt --all -- --check`, and `cargo clippy --workspace --all-targets -- -D warnings` clean.

---

## Issue 4 — `[Memory / Stability] Add 30-minute unattended VRAM leak-watchdog soak profile`

- **Suggested Labels:** `help wanted`, `memory`, `stability`, `benchmarks`
- **Milestone:** `M5` (`M5-G2`)
- **Summary:**
  `rexs-gpu-probe --m5-soak` currently executes a 180-tick, 3-cycle `+1,920 MiB` external VRAM pressure soak (~few seconds) using `VulkanStreamingEngine`, `AdaptiveVramController`, and `MemoryGrowthWatchdog`. Stage `M5` requires a sustained unattended endurance profile (starting with a configurable `--m5-endurance --minutes 30` flag) that continuously exercises async transfers, small-texture pooling, placed reuse eviction, and periodic external VRAM surges while checking for monotonic drift.
- **Files to Inspect / Update:**
  - [`crates/rexs-rhi/src/bin/rexs-gpu-probe.rs`](../crates/rexs-rhi/src/bin/rexs-gpu-probe.rs)
  - [`crates/rexs-rhi/src/watchdog.rs`](../crates/rexs-rhi/src/watchdog.rs)
  - [`crates/rexs-rhi/src/vulkan_streaming.rs`](../crates/rexs-rhi/src/vulkan_streaming.rs)
- **Acceptance Criteria:**
  1. Add a `--m5-endurance` mode (defaulting to short CI-safe duration when `--ticks` or `--minutes` is small, and supporting 30+ minutes unattended).
  2. Emit periodic `MemorySample` records into `FlightRecorder` (`rows_lost == 0`) and fail with non-zero exit if `MemoryGrowthWatchdog` reports `WatchdogVerdict::LeakDetected`, any OOM, or `VK_ERROR_DEVICE_LOST`.
  3. Report peak VRAM, minimum headroom, total bidirectional recoveries, final OLS drift slope (`MiB/min`), and `OrviaKnowledge` summary output.

---

## Issue 5 — `[XG Layout] Add BC5/BC7 block-compressed texture mip-offset & micro-tile unit tests in rexs-hle`

- **Suggested Labels:** `good first issue`, `hle`, `testing`
- **Milestone:** `M5`
- **Summary:**
  `crates/rexs-hle/src/xg_layout.rs` implements `compute_texture_layout` and `XgLayoutRuntime` for 2D/3D uncompressed and block-compressed (`Bc1Unorm`, `Bc3Unorm`, `Bc5Unorm`, `Bc7Unorm`) textures, connecting sub-`64 KiB` allocations directly to `rexs_rhi::SmallTexturePool`. Expanding unit coverage across odd-dimension mip chains (e.g., `257x129` down to `1x1`), 3D volume slices, and `Bc5Unorm`/`Bc7Unorm` 4x4 block rounding guards against off-by-one pitch or slice alignment bugs.
- **Files to Inspect / Update:**
  - [`crates/rexs-hle/src/xg_layout.rs`](../crates/rexs-hle/src/xg_layout.rs)
- **Acceptance Criteria:**
  1. Add deterministic unit tests verifying `row_pitch_bytes` is a multiple of `XG_ROW_PITCH_ALIGNMENT` (`256 B`) for all mip levels down to `1x1` on `Bc5Unorm` and `Bc7Unorm` (including non-power-of-two dimensions).
  2. Verify `XgTextureDimension::Tex3D` slice pitch and cumulative `total_bytes` across multi-mip 3D volumes.
  3. Confirm small-mip tails (`<= 64 KiB`) route into `SmallTexturePool` with expected `4 KiB` slab packing and `rows_lost == 0`.

---

## Issue 6 — `[Linux / WSI] Add live Wayland & X11/XCB window-resize smoke test harness`

- **Suggested Labels:** `help wanted`, `linux`, `wsi`, `good first issue`
- **Milestone:** `M5` (`M5-G1`)
- **Summary:**
  `crates/rexs-rhi/src/wsi.rs` and `crates/rexs-rhi/src/swapchain.rs` implement `negotiate_wsi_extensions` (Wayland <-> XCB fallback), `WsiSurfaceController` (fractional DPI scaling + `0x0` minimize/unminimize coalescing), and `SwapchainBridge` (`Fifo`, `Mailbox`, `ImmediateAllowTearing`, HDR10 ST.2084, scRGB). We need an automated Linux smoke harness (`rexs-gpu-probe --wsi-probe`) that inspects live `WAYLAND_DISPLAY` / `DISPLAY` session hints, enumerates host Vulkan WSI extensions, and drives simulated rapid resize + `0x0` suspend/resume transitions cleanly.
- **Files to Inspect / Update:**
  - [`crates/rexs-rhi/src/wsi.rs`](../crates/rexs-rhi/src/wsi.rs)
  - [`crates/rexs-rhi/src/swapchain.rs`](../crates/rexs-rhi/src/swapchain.rs)
  - [`crates/rexs-rhi/src/bin/rexs-gpu-probe.rs`](../crates/rexs-rhi/src/bin/rexs-gpu-probe.rs)
- **Acceptance Criteria:**
  1. Add `--wsi-probe` to `rexs-gpu-probe` calling `probe_host_wsi()` and exercising rapid resize sequences (`3840x2160 -> 0x0 -> 1920x1080 -> 2560x1440` at `1.25x` / `1.5x` fractional scale).
  2. Verify clean headless fallback (`WsiPlatform::Headless`) when run inside CI environments with no display server.
  3. Ensure `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings` pass on both Windows and Linux.
