# Entry 0766: M13 Harden D3D12, D3D11, and D3D11On12 COM Layers + d3d12_com Split & 3x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry766-m13-harden-d3d12-d3d11-d3d11on12-com-fuzz`
**Milestone:** M13 (Core D3D12, D3D11, and D3D11On12/Direct2D COM security-boundary hardening)

## Summary

Split three cohesive submodules out of `crates/al-hle/src/d3d12_com.rs` to bring its size well below the 800 KiB budget (from 954,573 bytes down to 718,501 bytes, about 701.7 KiB on Windows CRLF) with zero behavioral regressions. Audited and hardened `crates/al-hle/src/d3d12_com.rs`, `crates/al-hle/src/d3d11_com.rs`, and `crates/al-hle/src/d3d11on12_d2d.rs` against malformed guest COM pointers, double-Release use-after-free, refcount overflow/underflow, out-of-bounds PSO stream subobject reads, integer overflow panics, and invalid slice spans. Added three deterministic 1,000-case `SplitMix64` fuzz harnesses (3,000 total cases) plus targeted regression tests in `crates/al-hle/tests/entry766_d3d12_d3d11_com_fuzz_hardening.rs` with zero external crates.

## Modular Split of `d3d12_com.rs`

- `crates/al-hle/src/d3d12_com_types.rs` (41,975 bytes): public DXGI 1.4 and Direct3D 12 ABI constants, `Guid` / `IID_*` definitions, and `#[repr(C)]` descriptor structs, re-exported via `pub use d3d12_com_types::*;`.
- `crates/al-hle/src/d3d12_com_dxgi.rs` (87,277 bytes): `IDXGIFactory4..7`, `IDXGIAdapter1..4`, `IDXGIOutput..6`, and `IDXGISwapChain..4` COM vtable callbacks and reference PNG capture helpers.
- `crates/al-hle/src/d3d12_com_extra_tests.rs` (90,300 bytes): unit and fuzz test modules from Entries #506, #511, and #719.
- Final `crates/al-hle/src/d3d12_com.rs` size: **718,501 bytes** (701.7 KiB), down from 954,573 bytes (932.2 KiB).

## Key Hardening Fixes

### Direct3D 12 COM Bridge (`crates/al-hle/src/d3d12_com.rs`)
- Fixed out-of-bounds reads in both PSO stream subobject parsers (`d3d12_dev2_create_pipeline_state_impl` and `d3d12_plib_load_pipeline_impl`) where subobject kinds `0`, `1`, `2`, `5`, `6`, `19`, `24`, and `25` read 16 or 24 bytes when only 8 bytes remained in the stream. Added full canonical `is_valid_slice_range` validation on the stream buffer and per-subobject length guards (`off + 16 <= limit` and `off + 24 <= limit`).
- Upgraded `is_valid_ptr<T>` to verify that the entire `size_of::<T>()` span stays below `MAX_VALID_GUEST_PTR`, preventing struct reads near the top of canonical user space from crossing into non-canonical addresses.
- Added full canonical slice-range validation in `parse_root_signature_desc_win64` for the root signature header (`p_desc`), root parameter array (`p_params`), descriptor range arrays (`p_ranges`), and static sampler array (`p_samplers`), and added checked addition before reading static sampler entries in `decode_rts0_payload`.
- Fixed a `u32` addition overflow panic in `d3d12_dev_create_command_signature_impl` when multiple `Constant` indirect arguments specify huge `num_values` by clamping `num_values` to `1..=64` and using `saturating_add` instead of `.sum::<u32>()`.
- Fixed an `i32` subtraction overflow panic in `d3d12_cl_clear_uav_bits_impl` on extreme `D3d12Rect` coordinates (such as `left = -1, right = i32::MAX`) by switching to `saturating_sub`, skipping zero-area rectangles, and validating `this`, `p_resource` (`valid_child_of`), `p_values`, and `p_rects` slice bounds.
- Replaced raw `.is_null()` checks with `is_valid_ptr` / `is_valid_mut_ptr` / `is_valid_slice_range` / `is_valid_mut_slice_range` across `d3d12_dev_create_graphics_pso_impl`, `d3d12_dev_create_compute_pso_impl`, `d3d12_pso_get_cached_blob_impl`, `d3d12_dev1_create_pipeline_library_impl`, `d3d12_plib_load_graphics_pipeline_impl`, `d3d12_plib_load_compute_pipeline_impl`, `d3d12_dev_get_resource_allocation_info_impl`, `d3d12_dev_get_custom_heap_properties_impl`, `d3d12_dev8_get_copyable_footprints1_impl`, `d3d12_dev_get_copyable_footprints_impl`, `d3d12_cl_ia_set_index_buffer_impl`, `d3d12_cl_copy_texture_region_impl` (plus inverted box rejection), `d3d12_cl12_copy_texture_regions_impl`, `d3d12_heap_get_gpu_start_impl`, and `d3d12_res_get_desc_impl`.

### Direct3D 11 COM Bridge (`crates/al-hle/src/d3d11_com.rs`)
- Added a global live COM object pointer registry (`live_d3d11_objects`) checked in `valid_obj` before dereferencing `(*ptr).magic`, and removed pointers in `release_impl` before `Box::from_raw`. Double-Release calls and forged canonical pointers impersonating `D3D11_COM_MAGIC` now safely return `0` or `E_INVALIDARG` without use-after-free. Added `live_d3d11_com_object_count()` for leak verification.
- Rejected non-null invalid output pointers (`E_POINTER`) and non-null invalid `p_init` pointers (`E_INVALIDARG`) before allocating resources in `dev_create_buffer_impl`, `dev_create_texture2d_impl`, `dev_create_texture3d_impl`, and `dev_create_input_layout_impl`, and validated `sample_desc.count` (`1 | 2 | 4 | 8 | 16`) in `dev_create_texture2d_impl`.
- Upgraded single-pointer checks to full `is_valid_slice_range` checks in `ctx_om_set_render_targets_impl`, `ctx_om_set_render_targets_and_uavs_impl`, `ctx_om_set_blend_impl`, `ctx_ia_set_vbs_impl`, `set_cbv_slots`, and `set_obj_slots`.
- Validated `map_type` (`D3D11_MAP_READ..=D3D11_MAP_WRITE_NO_OVERWRITE`) and deferred-context subresource bounds in `ctx_map_impl`, added missing `same_device` checks in `ctx_unmap_impl` and `ctx_clear_uav_bits_impl`, skipped zero-depth 3D UAV clears, and rejected inverted boxes and out-of-range subresources in immediate-context `ctx_update_subresource_impl`.

### Direct3D 11On12 & Direct2D Bridge (`crates/al-hle/src/d3d11on12_d2d.rs`)
- Added canonical pointer and slice-range validators (`is_valid_ptr`, `is_valid_mut_ptr`, `is_valid_slice_range`), CAS saturating `add_ref_saturating`, non-underflowing CAS `d11_release_impl`, and a live COM pointer registry (`live_d11_d2d_objects` + `live_d3d11on12_com_object_count()`) to prevent refcount wraparound, double-Release use-after-free, and forged pointer crashes.
- Fixed multiple `i32` integer overflow and `.clamp(0, neg)` panics in `rasterize_text_rects` on extreme or non-finite layout rectangles (`f32::MAX`, `-1e30..1e30`, `NaN`, `Infinity`) and huge texture dimensions by rejecting non-finite inputs, switching coordinate math to clamped `i64` saturating arithmetic, and capping emitted glyph rectangles at `MAX_D2D_GLYPH_RECTS` (`16,384`).
- Added full pointer/slice validation and pending queue caps (`MAX_PENDING_D2D_CLEARS = 4,096`, `MAX_PENDING_D2D_TRANSITIONS = 4,096`) across `d11_qi_impl`, `d3d11on12_create_wrapped_resource_impl`, `d3d11on12_release_wrapped_resources_impl`, `d2d_factory_create_device_impl`, `d2d_device_create_context_impl`, `d2d_dc_create_solid_color_brush_impl`, `d2d_dc_create_bitmap_from_dxgi_surface_impl`, `d2d_dc_clear_impl`, `d2d_dc_draw_text_impl`, `d2d_dc_end_draw_impl`, `dwrite_create_text_format_impl`, `d3d11on12_create_device_core`, `hle_d2d1_create_factory`, `hle_dwrite_create_factory`, `dxgi_on12_get_parent_impl`, and `dxgi_on12_get_adapter_impl`.

## New Tests

- `crates/al-hle/tests/entry766_d3d12_d3d11_com_fuzz_hardening.rs`:
  - `entry766_d3d12_com_1000_case_com_blob_descriptor_fuzz_hardening`: targeted regressions for truncated PSO streams, `PipelineLibrary::LoadPipeline`, bogus root signature descriptors, `CreateCommandSignature` constant sum overflow, `ClearUnorderedAccessView` rect subtraction overflow, and top-of-canonical slice bounds, plus 1,000 deterministic `SplitMix64` fuzz cases with zero COM leaks.
  - `entry766_d3d11_com_1000_case_com_resource_context_fuzz_hardening`: targeted regressions for double-Release and forged-magic COM pointers, non-null invalid output/init pointers, invalid MSAA sample counts, invalid `Map` types, cross-device `Unmap`/`ClearUAV`, inverted `UpdateSubresource` boxes, and top-of-canonical binding slices, plus 1,000 deterministic `SplitMix64` fuzz cases with zero COM leaks.
  - `entry766_d3d11on12_d2d_1000_case_com_text_wrap_fuzz_hardening`: targeted regressions for entrypoint pointer/IID validation, extreme/overflowing/NaN `DrawText` layout rects, `EndDraw` bogus tags, and double-Release/forged-magic COM pointers, plus 1,000 deterministic `SplitMix64` fuzz cases with zero COM leaks.

## Files Changed

- `crates/al-hle/src/d3d12_com.rs`
- `crates/al-hle/src/d3d12_com_types.rs`
- `crates/al-hle/src/d3d12_com_dxgi.rs`
- `crates/al-hle/src/d3d12_com_extra_tests.rs`
- `crates/al-hle/src/d3d11_com.rs`
- `crates/al-hle/src/d3d11on12_d2d.rs`
- `crates/al-hle/tests/entry766_d3d12_d3d11_com_fuzz_hardening.rs`
- `docs/devlog/entries/0766_m13_harden_d3d12_d3d11_com_fuzz.md`

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry766_d3d12_d3d11_com_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry766_d3d12_d3d11_com_fuzz_hardening -j 2 -- --nocapture`: PASS (3 passed, 0 failed in 52.46s).
  - `cargo test -p al-hle -j 2 --lib d3d12_com`: PASS (52 passed, 0 failed in 6.08s).
  - `cargo test -p al-hle -j 2 --lib d3d11_com`: PASS (25 passed, 0 failed in 0.01s).
  - `cargo test -p al-hle -j 2 --lib d3d11on12_d2d`: PASS (1 passed, 0 failed in 0.00s).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-766`: PASS (1,487 files scanned).
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-766`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry766_d3d12_d3d11_com_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry766_d3d12_d3d11_com_fuzz_hardening -j 2 -- --nocapture`: PASS (3 passed, 0 failed in 56.90s).
  - `cargo test -p al-hle -j 2 --lib d3d12_com`: PASS (52 passed, 0 failed in 1.53s).
  - `cargo test -p al-hle -j 2 --lib d3d11_com`: PASS (25 passed, 0 failed in 0.66s).
  - `cargo test -p al-hle -j 2 --lib d3d11on12_d2d`: PASS (1 passed, 0 failed in 0.06s).
