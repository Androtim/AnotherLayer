# Entry #653: M13 DirectX 11 Edge Cases for Queries, Predicates, Predication, CopySubresourceRegion, ResolveSubresource, GenerateMips, and OM Sentinels

## Summary

Hardened `crates/al-hle/src/d3d11_com.rs` (zero external crates, zero changes outside `d3d11_com.rs` and this devlog) to close core Direct3D 11 COM and context gaps verified directly against the official Windows SDK `d3d11.h` ABI layout:

1. **Queries and Predicates (`CreateQuery`, `CreatePredicate`, `Begin`, `End`, `GetData`, `GetDataSize`):**
   - Added `IID_ID3D11_PREDICATE` (`9eb576dd-9f77-4d86-81aa-8bab5fe490e2`), all `D3D11_QUERY_*` enum constants (`0..=15`), `D3D11_QUERY_MISC_PREDICATEHINT`, `D3D11_ASYNC_GETDATA_DONOTFLUSH`, and `#[repr(C)]` output structs with compile-time size checks (`D3d11QueryDataTimestampDisjoint` 16 bytes, `D3d11QueryDataPipelineStatistics` 88 bytes, `D3d11QueryDataSoStatistics` 16 bytes).
   - Fixed `query_get_data_size_impl` to return exact byte sizes for all 16 query types (including 16 bytes for `TIMESTAMP_DISJOINT`, 88 bytes for `PIPELINE_STATISTICS`, and 4 bytes for `OCCLUSION_PREDICATE`).
   - Wired `ID3D11Device::CreatePredicate` into `VTBL_DEVICE1[25]` with type validation (accepting `OCCLUSION_PREDICATE` and `SO_OVERFLOW_PREDICATE`) and gated `QueryInterface(IID_ID3D11_PREDICATE)` so non-predicate queries return `E_NOINTERFACE`.
   - Added validation in `CreateQuery` / `CreatePredicate` (null `p_desc` and unknown query/flag bits return `E_INVALIDARG`; valid null output pointer probe returns `S_FALSE`).
   - Updated `Begin`/`End`/`GetData` to ignore `Begin` on `EVENT`/`TIMESTAMP`, guard paired `End` when `Begin` was never called, route occlusion `BeginQuery`/`EndQuery`/`ResolveQueryData` through deferred command lists, return monotonic nanosecond timestamps with matching 1 GHz `TIMESTAMP_DISJOINT` (`disjoint = 0`), track real draw/dispatch counters for `PIPELINE_STATISTICS`, enforce strict `p_data`/`data_size` validation (`E_INVALIDARG` on undersized buffers or null pointer with nonzero size), and honor `D3D11_ASYNC_GETDATA_DONOTFLUSH`.
2. **Predication (`SetPredication`, `GetPredication`):**
   - Wired `SetPredication` into `VTBL_DEVICE_CONTEXT1[30]` and `GetPredication` into `VTBL_DEVICE_CONTEXT1[86]`.
   - Validated that only predicate objects on the same device can be bound, returned a fresh refcounted COM wrapper from `GetPredication`, cleared predication state on `ClearState`, and preserved it across `ImmediateContextState` clones.
   - Enforced Direct3D 11 skip polarity (`evaluated == predicate_value`) across draws, compute dispatches, RTV/DSV clears, `CopyResource`, `CopySubresourceRegion`, `ResolveSubresource`, and `GenerateMips`, while conservatively executing rendering when a live GPU result is still pending.
3. **`CopySubresourceRegion`, `ResolveSubresource`, `GenerateMips`, and `OMSetRenderTargetsAndUnorderedAccessViews`:**
   - Hardened `CopySubresourceRegion` with subresource bounds checks, buffer box checks (`dst_y`/`dst_z`, empty boxes), `Texture3D` sub-box copy support, and CPU backing copies (including BC1/block-compressed offset math) when no live Vulkan device is attached and source CPU bytes are valid.
   - Hardened `ResolveSubresource` with `DXGI_FORMAT` compatibility checks (rejecting unknown, typeless resolve formats, block-compressed formats, mismatched families, MSAA destinations, and out-of-bounds subresources) plus CPU backing resolve (packed MSAA linear/sRGB/float32 averaging and 1x copies) when no live Vulkan device is attached.
   - Hardened `GenerateMips` to reject MSAA textures and perform exact 2x2 box mip-chain downsampling on CPU backing storage (linear UNORM8, linear-space sRGB UNORM8, R8/R8G8 UNORM, float32, and nearest fallback, including non-power-of-two sizes) when no live Vulkan device is attached while keeping the existing Vulkan fullscreen-triangle path unchanged.
   - Tightened `OMSetRenderTargets` / `OMSetRenderTargetsAndUnorderedAccessViews` so null `pp_rtvs` resets `num_rtvs` to `0`, `set_obj_slots` avoids `start_slot` overflow, and `D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL` / `D3D11_KEEP_UNORDERED_ACCESS_VIEWS` preserve existing bindings together or separately.

## Verification

- **Windows (`RUSTUP_TOOLCHAIN=1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (51.12s).
  - `cargo test -p al-hle --lib d3d11 -q`: 23 passed, 0 failed, 0 ignored (0.01s), including 6 new unit tests covering all 16 query types, `GetData` size checks, `CreatePredicate` and `IID_ID3D11_PREDICATE`, `SetPredication`/`GetPredication` with inverted skipping, `CopySubresourceRegion` bounds/3D copies, `ResolveSubresource` validation and MSAA CPU resolve, `GenerateMips` linear/sRGB/odd pyramids, and `OMSetRenderTargetsAndUnorderedAccessViews` sentinels.
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (2m 36s).
  - `cargo test -p al-hle --lib -q`: 1091 passed, 0 failed, 1 ignored (11.87s).
  - `xtask policy`: PASS (1258 files scanned).
  - `xtask devlog-check`: PASS (48 progress/trace files validated).
