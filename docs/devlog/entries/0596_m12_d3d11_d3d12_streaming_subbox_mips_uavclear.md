# Entry 596: M12 D3D11 & D3D12 Streaming, GenerateMips, Sub-Box Copy, UAV Clear, and Offsets

## Goal

Exercise and verify real-engine D3D11 and D3D12 edge cases using two standalone Win64 C++ test apps built with Zig 0.15.2 and Windows SDK `fxc.exe` under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w84_596`:

1. `d3d11_streaming_mips_app.exe`:
   - Dynamic vertex buffer streaming (`Map(D3D11_MAP_WRITE_DISCARD)` followed by two `Map(D3D11_MAP_WRITE_NO_OVERWRITE)` appends in the same frame) drawn with non-zero `StartVertexLocation`.
   - `D3D11_RESOURCE_MISC_GENERATE_MIPS` on a `64x64` 4-quadrant texture (`GenerateMips(srv)`) sampled at mip level 3 (`SampleLevel(..., 3.0)`) and mip level 6 (`SampleLevel(..., 6.0)`).
   - `CopySubresourceRegion` copying a `32x32` sub-box `(16,16)-(48,48)` to a staging texture with exact RGBA verification.
   - `ID3D11Query` (`D3D11_QUERY_EVENT` and `D3D11_QUERY_OCCLUSION` `Begin`/`End`/`GetData`) checking non-zero pixel count for a visible draw and `0` for a depth-occluded draw.
2. `d3d12_subbox_uavclear_app.exe`:
   - `ClearUnorderedAccessViewUint` clearing a 64-element `RWStructuredBuffer` (stride 16 bytes) to `[0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00]`, copied to a `READBACK` buffer.
   - `CopyTextureRegion` with explicit `D3D12_BOX` `(16,16)-(48,48)` and non-zero destination offset `(8,8)` into a `64x64` texture with exact RGBA verification.
   - `DrawInstanced(6, 4, 3, 2)` with non-zero `StartVertexLocation = 3`, non-zero `StartInstanceLocation = 2`, `PER_INSTANCE_DATA` step rate 1, and `SV_InstanceID`.

## Root Causes Found & Fixed

### 1. D3D11 `ID3D11Query` (`D3D11_QUERY_OCCLUSION`) returned a hardcoded `1`

On the baseline run of `d3d11_streaming_mips_app.exe`, dynamic VB streaming, `GenerateMips`, and `CopySubresourceRegion` all passed, while occlusion queries reported `OCC_VIS=1` and `OCC_HIDDEN=1`. `ctx_get_data_impl` did not dispatch GPU queries and always wrote `1` for any query with `data_size >= 4`.

**Fix (`crates/al-hle/src/d3d11_com.rs`, `crates/al-hle/src/d3d12_com.rs`):**

- Added `D3D12ComBridge::create_d3d11_query_heap` to expose `D3d12VkExecutor::create_query_heap` to `d3d11_com.rs`.
- Extended `D3d11QueryEntry` with `query_heap_id`, `result_buf_id`, `heap_created`, `last_result`, and `has_gpu_result`.
- Wired `ctx_begin_impl` and `ctx_end_impl` for `D3D11_QUERY_OCCLUSION` and `D3D11_QUERY_OCCLUSION_PREDICATE` to lazily allocate a 1-slot query heap plus a 16-byte readback buffer and emit `BeginQuery`, `EndQuery`, and `ResolveQueryData` commands.
- Updated `ctx_get_data_impl` to read back the resolved `u64` sample count from the GPU buffer (or `u32::from(count > 0)` for predicate queries), while keeping `D3D11_QUERY_EVENT` returning `1` when ended.
- Added headless-CI-safe unit test `occlusion_query_returns_real_count_and_event_returns_one` using `make_synthetic_d3d11_device_and_ctx`.

### 2. D3D12 `DrawInstanced` / `DrawIndexedInstanced` exposed `firstInstance` in `SV_InstanceID`

On the baseline run of `d3d12_subbox_uavclear_app.exe`, `ClearUnorderedAccessViewUint` (256/256 uints exact) and `CopyTextureRegion` (4096/4096 px exact) passed, while `DrawInstanced(6, 4, 3, 2)` shifted the top-row red/green quads underneath the bottom-row blue/yellow quads at the vertical midline. Because Vulkan `gl_InstanceIndex` includes `firstInstance` while D3D12 `SV_InstanceID` always starts at `0`, forwarding `first_instance = 2` directly gave the shader `SV_InstanceID` values `2..5` instead of `0..3`.

**Fix (`crates/al-hle/src/d3d12_com.rs`):**

- Tracked active vertex buffer bindings (`active_vb_views`) during command list translation.
- Added `compute_per_instance_vb_shifts`, which advances the byte offset of each `PER_INSTANCE_DATA` vertex buffer slot by `(start_instance / step_rate.max(1)) * stride` when `start_instance > 0`.
- Re-bound shifted per-instance slots right before `DrawInstanced` and `DrawIndexedInstanced`, emitted `first_instance: 0` so `SV_InstanceID` starts at `0`, and restored the original slot bindings immediately after the draw.
- Added headless-CI-safe unit test `per_instance_vb_shifts_advance_only_instance_slots`.

## Verification

- `d3d11_streaming_mips_app.exe`: `passed=4 failed=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`:
  - `[A]` Dynamic VB `DISCARD` + 2x `NO_OVERWRITE` + non-zero `StartVertex`: `R=(255,0,0) G=(0,255,0) B=(0,0,255) BG=(0,0,0)`.
  - `[B]` `GenerateMips` `SampleLevel(3.0)` quadrants exact and `MID=(128,131,131)`; `SampleLevel(6.0)` average `(127,128,128,255)` vs expected `(128,128,128,255)`.
  - `[C]` `CopySubresourceRegion` `32x32` sub-box `(16,16)-(48,48)`: `1024/1024` exact pixel match.
  - `[D]` `Query`: `EVENT=1`, `OCC_VIS=65536` (exact `256x256` front quad on `512x512` RT), `OCC_HIDDEN=0`.
  - Visual capture `d3d11_fixed.png` (`512x512`, `non_black_px=208324`) confirmed the three streaming quads, bilinear mip-3 quadrant preview, and centered yellow front occlusion quad.
- `d3d12_subbox_uavclear_app.exe`: `passed=3 failed=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`:
  - `[A]` `ClearUnorderedAccessViewUint` `RWStructuredBuffer`: `256/256` uints exact match.
  - `[B]` `CopyTextureRegion` box `(16,16)-(48,48)` to dst `(8,8)`: `4096/4096` exact pixel match.
  - `[C]` `DrawInstanced(6,4,3,2)` + `SV_InstanceID`: `TL=(255,0,0) TR=(0,255,0) BL=(0,0,255) BR=(255,255,0)`.
  - Visual capture `d3d12_fixed.png` (`512x512`, `non_black_px=262144`) confirmed all four colored quadrants in their expected corners.
- Strict file disjointness kept: only `crates/al-hle/src/d3d11_com.rs`, `crates/al-hle/src/d3d12_com.rs`, and this devlog entry were modified.
