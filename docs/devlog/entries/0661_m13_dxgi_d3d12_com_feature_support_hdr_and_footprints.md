# Entry #661: M13/M15 DXGI 1.4-1.6 & D3D12 COM Feature Support, HDR, and Footprints

## Summary

Audited and hardened DXGI 1.4/1.5/1.6 and D3D12 COM behavior in `crates/al-hle/src/d3d12_com.rs` (with unit tests in `crates/al-hle/src/d3d12_com_tests.rs`). Note that this repo keeps both DXGI and D3D12 COM implementations in `d3d12_com.rs` (there is no separate `dxgi_com.rs`). Zero external crates were added and no files outside `d3d12_com.rs`, `d3d12_com_tests.rs`, and this devlog were touched.

1. **DXGI 1.4/1.5/1.6 (`crates/al-hle/src/d3d12_com.rs`):**
   - **`IDXGIFactory6::EnumAdapterByGpuPreference` (slot 29):** Added `DxgiAdapterCandidate` and `rank_adapter_candidates_by_gpu_preference` to rank adapters by `DXGI_GPU_PREFERENCE_UNSPECIFIED (0)`, `MINIMUM_POWER (1)`, and `HIGH_PERFORMANCE (2)`. Now rejects null `riid` (`E_POINTER`), unsupported IID (`E_NOINTERFACE`), invalid preference values (`E_INVALIDARG`), and indices past the end (`DXGI_ERROR_NOT_FOUND`).
   - **`IDXGIFactory5::CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING)` (slot 28):** Tightened buffer size validation from `>= 4` to an exact `size_of::<u32>()` (4-byte) check, returning `E_POINTER` on null data and `E_INVALIDARG` on bad sizes or unknown features, and recording the call.
   - **`IDXGIAdapter3::QueryVideoMemoryInfo` (slot 14) and `SetVideoMemoryReservation` (slot 15):** Replaced the stub `s_hr()` slot 15 entry with a real implementation storing per-segment reservations (`vram_reservations: [u64; 2]`) for `LOCAL (0)` and `NON_LOCAL (1)` segments. Validated `node_index == 0`, `segment_group <= 1`, and `reservation <= available_for_reservation` (`E_INVALIDARG` on invalid args or over-reservation). `QueryVideoMemoryInfo` now reports honest live budget/usage and clamped `current_reservation` for local VRAM and matches the 8 GiB shared fallback budget for non-local memory without perturbing the local adaptive VRAM controller.
   - **Budget change notifications (slots 16 and 17):** `RegisterVideoMemoryBudgetChangeNotificationEvent` now zeroes `*p_cookie` on entry, rejects null `h_event` with `E_INVALIDARG`, and guarantees non-zero cookies. `UnregisterVideoMemoryBudgetChangeNotification` safely ignores cookie `0` and duplicate unregistrations.
   - **`IDXGISwapChain3::CheckColorSpaceSupport` (slot 37), `SetColorSpace1` (slot 38), and `IDXGISwapChain4::SetHDRMetaData` (slot 40):** Extracted `dxgi_color_space_support_flags` for `RGB_FULL_G22_NONE_P709 (0)`, `RGB_FULL_G10_NONE_P709 (1)`, and `RGB_FULL_G2084_NONE_P2020 (12)`. `SetColorSpace1` now rejects unsupported color spaces with `E_INVALIDARG` without overwriting state. Added `DxgiHdrMetadataHdr10` (28-byte compile-time size assert) and stored `hdr_metadata_type` and `hdr_metadata` bytes on `SwapChainEntry` with exact size validation for `NONE` (0 bytes), `HDR10` (28 bytes), and `HDR10PLUS` (72 bytes).

2. **D3D12 COM (`crates/al-hle/src/d3d12_com.rs`):**
   - **`ID3D12Device::CheckFeatureSupport` (slot 13):** Removed match-guard fallthroughs that silently returned `S_OK` on bad buffer sizes. Every known feature now matches on feature ID first and enforces exact struct sizes (returning `E_INVALIDARG` on short, oversized, or unknown feature requests, and `E_POINTER` on null pointers). Added `D3d12FeatureDataD3d12Options12` (12 bytes), `D3d12FeatureDataArchitecture` (16 bytes), and `D3d12FeatureDataArchitecture1` (20 bytes) with compile-time size assertions for all feature structs. Implemented `D3D12_FEATURE_ARCHITECTURE` (1) and `D3D12_FEATURE_ARCHITECTURE1` (16) checking `node_index == 0`, reading live UMA status from `VulkanAdapterInfo` (`is_hardware_gpu && !is_discrete`) when Vulkan is active, and reporting `isolated_mmu = 1`. Tightened `D3D12_FEATURE_SHADER_MODEL` (7) to accept valid `D3D_SHADER_MODEL` enum values (`0x51 | 0x60..=0x69`) and clamp to `0x66` (SM 6.6). Updated two existing tests in `d3d12_com_tests.rs` that previously passed 16 bytes for `OPTIONS12` to pass the exact 12-byte struct, and updated `entry56` to pass a non-null event handle (`0x1234`) when registering a budget notification.
   - **`ID3D12Device::GetCopyableFootprints` (slot 38):** Added overflow-safe `align_up_u32_saturating` and `align_up_u64_saturating` helpers, named `D3D12_RESOURCE_DIMENSION_TEXTURE3D (4)`, `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (256)`, and `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT (512)`, widened shift clamping to `mip.min(31)`, and prevented `u32` truncation/overflow panics on extreme widths (such as `u64::MAX` buffer widths).

## Verification

- **Windows (`RUSTUP_TOOLCHAIN=1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo fmt --all`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (1m 09s).
  - `cargo test -p al-hle --lib dxgi -q`: 9 passed, 0 failed, 0 ignored (1.46s), including `entry661_dxgi15_16_gpu_pref_tearing_vram_reservation_hdr_and_notifications`.
  - `cargo test -p al-hle --lib d3d12 -q`: 50 passed, 0 failed, 0 ignored (4.69s), including `entry661_d3d12_check_feature_support_exact_sizes_and_footprints_edge_cases`.
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (2m 07s).
  - `cargo test -p al-hle --lib -q`: 1096 passed, 0 failed, 1 ignored (11.92s).
  - `xtask policy`: PASS (1269 files scanned).
  - `xtask devlog-check`: PASS (48 progress/trace files validated).
