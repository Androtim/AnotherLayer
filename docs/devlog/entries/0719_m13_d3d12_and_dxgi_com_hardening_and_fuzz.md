# Entry 0719: M13/M14 Harden `d3d12_com.rs` (D3D12 and DXGI COM) + 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry719-m13-d3d12-and-dxgi-com-hardening-and-fuzz`
**Milestone:** M13/M14 (D3D12 and DXGI COM hardening and fuzz verification)

## Summary

Audited and hardened `crates/al-hle/src/d3d12_com.rs` (note: this repository does not have a separate `crates/al-hle/src/dxgi_com.rs`; all DXGI 1.x through 1.6 COM interfaces live inside `crates/al-hle/src/d3d12_com.rs` alongside D3D12 COM). Fixed refcount saturation and release races, cross-device and wrong-kind object mismatches, integer overflow panics in alignment and box math, unbounded loop and allocation DoS paths, and missing canonical pointer range checks. Added targeted edge-case unit tests and two deterministic 1,000-case fuzz harnesses in `entry719_d3d12_dxgi_hardening_fuzz_tests` with zero external crates.

## Key Hardening Fixes (`crates/al-hle/src/d3d12_com.rs`)

### COM Lifecycle and Pointer Validation
- Added `is_valid_slice_range`, `same_bridge`, `valid_child_of`, `add_ref_saturating`, and `try_alloc_zeroed` helpers.
- Switched `IUnknown::AddRef` and `QueryInterface` to a saturating compare-exchange loop capped at `u32::MAX` so refcounts can never wrap to zero.
- Replaced `IUnknown::Release`'s `fetch_sub` plus `store(0)` sequence with a compare-exchange loop that never underflows below zero and clears `magic` before dropping the allocation so stale pointers fail validation immediately.
- Validated canonical user-space pointer and slice bounds across `QueryInterface`, `GetDevice`, `PrivateData` (`MAX_PRIVATE_DATA_BYTES = 16 MiB`), `raw_iunknown_add_ref`/`raw_iunknown_release`, `read_guest_bytecode_slice`, `try_load_cached_pso_blob`, `CreatePipelineLibrary`, `CreateRootSignature`, `CreateCommandSignature`, `CheckFeatureSupport`, `GetCopyableFootprints`, `GetResourceTiling`, and all `riid`/output pointers in `Create*` methods.

### Cross-Device and Object-Kind Safety
- Enforced exact `ComObjectKind` and same-bridge ownership via `valid_child_of` on `CreateCommandList`, `CommandList::Reset`, `CreatePlacedResource`, `ExecuteBundle`, `CommandQueue::Signal`, `CommandQueue::Wait`, `EnqueueMakeResident`, `CommandQueue::ExecuteCommandLists`, `CommandQueue::UpdateTileMappings`, `StorePipeline`, descriptor creation (`CreateSRV`/`UAV`/`RTV`/`DSV`), `collect_pageable_ids`, `CopyBufferRegion`, `CopyTextureRegion`, `CopyResource`, `ResolveSubresource*`, `CopyTiles`, `BeginQuery`/`EndQuery`/`ResolveQueryData`, `ExecuteIndirect`, `SetPipelineState`, `SetDescriptorHeaps`, `Set*RootSignature`, `ResourceBarrier`, `Barrier`, and `FillBuffers`.
- Verified `st.fences.contains_key(&fence_obj.id)` before queuing waits in `CommandQueue::Wait`.

### Overflow, Shift, Loop, and Allocation Safety
- Replaced panicking `.next_multiple_of(...)` calls with `align_up_u64_saturating` / `align_up_u32_saturating` in `BridgeState::alloc_gpu_va`, `GetResourceAllocationInfo`, `GetResourceAllocationInfo1`, `GetRaytracingAccelerationStructurePrebuildInfo`, and `compute_local_cbv_byte_offsets`.
- Fixed unchecked shifts (`max_slices >> mip.min(31)`) in `CreateRenderTargetView` and `CreateUnorderedAccessView` for 3D textures.
- Fixed potential overflows in `OMSetRenderTargets` handle stepping, `CopyTiles` box volume multiplication, `UpdateTileMappings` tile totals, and `Present`/`ResizeBuffers` counters.
- Bounded `ExecuteCommandLists` (4,096), `UpdateTileMappings` regions/ranges (4,096), `GetCopyableFootprints` iterations (4,096), and `collect_pageable_ids` (`MAX_PAGEABLE_BATCH = 65_536`).
- Switched CPU backing allocations in `CreateCommittedResource`, `CreateHeap`, and `Resource::Map` to `try_alloc_zeroed`, returning `E_OUTOFMEMORY` cleanly instead of aborting, and rejected buffer widths above `MAX_BUFFER_RESOURCE_BYTES` (`1 << 40`).

### DXGI Hardening (Inside `crates/al-hle/src/d3d12_com.rs`)
- Added `MAX_SWAPCHAIN_DIM = 16_384` and `MAX_DXGI_FORMAT = 256` bounds checks in `create_swapchain_common` and `ResizeBuffers`, returning `E_INVALIDARG` for absurd dimensions or bogus format values while keeping `0x0` window-extent fallback behavior.
- Hardened `EnumAdapters*`, `EnumAdapterByLuid`, `EnumWarpAdapter`, `EnumAdapterByGpuPreference`, `GetWindowAssociation`, `IDXGIFactory5::CheckFeatureSupport`, `GetDesc*`, `QueryVideoMemoryInfo`, `EnumOutputs`, `RegisterVideoMemoryBudgetChangeNotificationEvent`, `Output::GetDesc*`, `SwapChain::GetBuffer`, `SwapChain::GetDesc*`, `SwapChain::GetFullscreenState`, `SwapChain::GetFullscreenDesc`, and `SetHDRMetaData` with canonical pointer and slice-range checks.
- Switched `Present` and `ResizeBuffers` counters to saturating/wrapping arithmetic.

## New Tests (`entry719_d3d12_dxgi_hardening_fuzz_tests`)
- `hardening_d3d12_refcount_saturation_and_stale_release`
- `hardening_d3d12_overflow_bounds_and_cross_device_checks`
- `hardening_dxgi_bounds_null_and_non_canonical_pointers`
- `fuzz_1000_d3d12_com_sequences`: deterministic 1,000-case `SplitMix64` harness exercising randomized valid and malformed D3D12 COM call sequences with zero panics, zero OOM, and zero leaked COM objects.
- `fuzz_1000_dxgi_com_sequences`: deterministic 1,000-case `SplitMix64` harness exercising randomized valid and malformed DXGI COM call sequences with zero panics and zero leaked COM objects.
- Updated `non_canonical_high_guest_ptrs_rejected` to pass the owner `GuestComObject` to `collect_pageable_ids`.

## Files Changed
- `crates/al-hle/src/d3d12_com.rs`
- `docs/devlog/entries/0719_m13_d3d12_and_dxgi_com_hardening_and_fuzz.md`

## Verification
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (35.67s).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (59.95s).
  - `cargo test -p al-hle -j 2 --lib d3d12_com`: 52 passed, 0 failed (1.13s).
  - `cargo test -p al-hle -j 2 --lib dxgi_com`: 1 passed, 0 failed (0.09s).
  - `cargo run -p xtask -- policy`: PASS (1352 files scanned).
  - `cargo run -p xtask -- devlog-check`: PASS (48 progress/trace files validated).
