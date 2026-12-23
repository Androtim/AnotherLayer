# Entry 0723: M13/M14 Harden `d3d11_com.rs` and `dwrite_com.rs` + 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry723-m13-d3d11-and-dwrite-com-hardening-and-fuzz`
**Milestone:** M13/M14 (D3D11 and DirectWrite COM hardening and fuzz verification)

## Summary

Audited and hardened `crates/al-hle/src/d3d11_com.rs` and `crates/al-hle/src/dwrite_com.rs` against integer overflows, unchecked mip bit shifts, non-canonical user-space pointers, refcount wrap/underflow races, cross-device handle mismatches, unbounded allocations, and NaN/Inf/negative layout inputs. Added targeted edge-case unit tests and two deterministic 1,000-case `SplitMix64` fuzz harnesses with zero external crates. During verification, the new DirectWrite pointer test caught a real SIGSEGV caused by `read_wstr_bounded` accepting high non-canonical addresses; shadowing it locally with canonical slice-range bounds fixed all 19 call sites in `dwrite_com.rs` without touching `win64_os_ext`.

## Key Hardening Fixes

### Direct3D 11 COM (`crates/al-hle/src/d3d11_com.rs`)
- **COM lifecycle and pointer validation:**
  - Switched `IUnknown::AddRef` and `QueryInterface` to a saturating compare-exchange loop capped at `u32::MAX` (`add_ref_saturating`).
  - Replaced `IUnknown::Release` with a compare-exchange loop that never underflows below zero and clears `magic` before dropping the allocation so stale pointers fail `valid_obj` immediately.
  - Added `is_valid_slice_range`, `is_valid_mut_slice_range`, `range_exceeds` (MSRV 1.80 compatible), `same_device`, `try_alloc_zeroed`, and bounded `read_cstr_bounded`.
  - Validated `PrivateData` size (`MAX_D3D11_PRIVATE_DATA_BYTES = 16 MiB`) and slice ranges in `get_private_data_impl` and `set_private_data_impl`.
- **Overflow, shift, bounds, and allocation safety:**
  - Added `mip_dim(base, mip)` and replaced all unchecked `>> mip` / `>> m` / `>> src_subresource` / `>> dst_subresource` shifts across `d3d11_com.rs` so shifts `>= 32` never panic or wrap.
  - Added `total_texture_bytes_checked` and explicit caps for buffers (`256 MiB`), `Texture2D` (`16384`, array `2048`, mips `15`, CPU mirror `256 MiB`), `Texture3D` (`2048`), DXGI format (`<= 256`), input layout elements (`<= 32`), and shader bytecode (`4..=16 MiB`).
  - Switched buffer, `Texture2D`, `Texture3D`, deferred `UpdateSubresource`, deferred `Map`, and `DxgiSurfaceTarget::write_pixels` allocations to `try_alloc_zeroed`, returning `E_OUTOFMEMORY` cleanly instead of aborting.
  - Guarded row/slice/offset index math with `checked_mul` and `checked_add` across `generate_mips_cpu_texture2d`, `dev_create_texture2d_impl`, `dev_create_texture3d_impl`, `ctx_update_subresource_impl`, `ctx_copy_subresource_region_impl`, and `ctx_resolve_subresource_impl`.
  - Fixed `ctx_map_impl` to return `E_INVALIDARG` when the computed subresource offset is at or past `cpu_bytes.len()` instead of producing an end pointer.
  - Added slice-range guards to `ctx_rs_set_viewports_impl`, `ctx_rs_set_scissors_impl`, `dev_create_input_layout_impl`, `compile_stage_shader`, and `negotiate_feature_level`.
- **Cross-device ownership safety:**
  - Enforced `same_device` across `CreateRenderTargetView`, `CreateShaderResourceView`, `CreateDepthStencilView`, `CreateUnorderedAccessView`, `UpdateSubresource`, `Map`, `Unmap`, `CopyResource`, `CopySubresourceRegion`, and `ResolveSubresource`.

### DirectWrite COM (`crates/al-hle/src/dwrite_com.rs`)
- **Canonical pointers and COM lifecycle:**
  - Added `MAX_VALID_GUEST_PTR` (`0x0000_7FFF_FFFF_FFFF` on x86_64) to `is_valid_guest_ptr` and `is_valid_guest_mut_ptr`, plus `is_valid_slice_range` and `is_valid_mut_slice_range`.
  - Hardened `valid_dwrite_obj` with alignment checking and `ptr::read_unaligned` on `magic`.
  - Switched `QueryInterface` and `AddRef` to `add_ref_saturating`, and `Release` to a compare-exchange loop that clears `magic` before unregistering and dropping.
  - Shadowed `read_wstr_bounded` locally with canonical per-unit address/range checks, fixing a real SIGSEGV on non-canonical high pointers across all 19 call sites.
  - Added slice-range checks in `write_wide_str_buf`, `dw_factory_create_custom_font_file_ref_impl` (including `s_vtbl` validation), `dw_imffl_create_in_memory_ref_impl`, `dw_gra_create_alpha_texture_impl`, `dw_face_get_glyph_indices_impl` (capped at `65_536`), `dw_tl_get_line_metrics_impl`, `dw_tl_get_cluster_metrics_impl`, and `dw_tl_hit_test_text_range_impl`.
- **Numeric, layout, glyph, and hit-test safety:**
  - Added `MAX_DWRITE_FONT_SIZE = 16_384.0` to reject absurd sizes in `CreateTextFormat`, `SetFontSize`, `rasterize_glyph_run_to_bitmap`, and `GetGlyphRunOutline`.
  - Rejected `NaN` and `-Infinity` in `CreateTextLayout`, `SetMaxWidth`, and `SetMaxHeight`, and used `try_reserve_exact` for the UTF-16 buffer allocation.
  - Guarded `units_per_em.max(1)` and widened `ascent + descent` to `u32` in `CreateEllipsisTrimmingSign`.
  - Validated `baseline_origin_x`/`baseline_origin_y` finiteness and sanitized non-finite glyph advances/offsets in `rasterize_glyph_run_to_bitmap`.
  - Guarded empty `computed.lines` and clamped `cluster_start..cluster_end` in `dw_tl_hit_test_point_impl`.

## New Tests
- `crates/al-hle/src/d3d11_com.rs`:
  - `hardening_d3d11_refcount_saturation_and_stale_release`
  - `hardening_d3d11_bounds_overflow_and_cross_device_checks`
  - `fuzz_1000_d3d11_com_sequences` (deterministic 1,000-case `SplitMix64` harness)
- `crates/al-hle/src/dwrite_com.rs`:
  - `hardening_dwrite_refcount_saturation_and_stale_release`
  - `hardening_dwrite_bounds_nan_utf16_and_non_canonical_ptrs`
  - `fuzz_1000_dwrite_com_sequences` (deterministic 1,000-case `SplitMix64` harness)

## Files Changed
- `crates/al-hle/src/d3d11_com.rs`
- `crates/al-hle/src/dwrite_com.rs`
- `docs/devlog/entries/0723_m13_d3d11_and_dwrite_com_hardening_and_fuzz.md`

## Verification
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (38.87s).
  - `cargo run -p xtask -- policy`: PASS (1359 files scanned).
  - `cargo run -p xtask -- devlog-check`: PASS (48 progress/trace files validated).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (1m 21s).
  - `cargo test -p al-hle -j 2 --lib d3d11_com`: 24 passed, 0 failed (0.07s).
  - `cargo test -p al-hle -j 2 --lib dwrite_com`: 30 passed, 0 failed (0.10s).
  - `cargo run -p xtask -- policy`: PASS (1359 files scanned).
  - `cargo run -p xtask -- devlog-check`: PASS (48 progress/trace files validated).
