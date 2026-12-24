# Entry #845: M13 Deep Security/Memory-Safety Hardening & 4x 1,000-Case Fuzz Harnesses for `d3d12_com`, `d3d11_com`, `dwrite_com`, `mfplat_com`, and `mfplat_h264`

**Date:** 2026-12-24
**Branch:** `entry845-m13-harden-d3d12-d3d11-dwrite-mfplat-com-fuzz`
**Milestone:** M13 (deep security, COM lifecycle, alignment, overflow, and bounds hardening across `d3d12_com`, `d3d11_com`, `dwrite_com`, `mfplat_com`, and `mfplat_h264`, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

Hardening fixes landed across all 5 targeted modules:

1. **`crates/al-hle/src/d3d12_com.rs`:**
   - Added a global live-object registry (`live_d3d12_objects()`) checked in both `valid_obj` and `iunknown_release_impl` before dereferencing `GuestComObject::magic`, preventing access violations on bogus canonical aligned pointers and use-after-free on double-Release. Cleared entries on release and in `Drop for GuestComObject`.
   - Guarded `add_ref_saturating` against `cur == 0` to prevent refcount resurrection during concurrent release, and bounded `is_valid_slice_range` by `isize::MAX`.
   - Fixed alignment UB in `d3d12_cl_set_cmp_root_consts_impl` and `d3d12_cl_set_gfx_root_consts_impl` by reading guest `*const u32` elements via `ptr::read_unaligned` instead of `std::slice::from_raw_parts`.
   - Capped `ResolveQueryData` allocations at 65,536 queries with checked destination offset arithmetic, capped TLAS `BuildRaytracingAccelerationStructure` instance allocations at 65,536, and hardened `CopyTextureRegion` XG 64KB tiling with checked dimension/pitch arithmetic and a 256 MiB linear copy cap.
   - Hardened `CreateStateObject` (`DXIL_LIBRARY` subobject) with a 16 MiB bytecode cap, `is_valid_slice_range` validation on `bytecode_ptr` and `p_exports`, and a 4,096 export cap.
   - Tightened shader bytecode slice validation in `decode_shader_bytecode_or_dxbc` and `recompile_dual_src_ps_if_needed` to use `is_valid_slice_range`.

2. **`crates/al-hle/src/d3d11_com.rs`:**
   - Guarded `add_ref_saturating` against `cur == 0` and bounded `is_valid_slice_range` by `isize::MAX`.
   - Replaced aligned raw pointer dereferences (`*ptr.add(i)`) and `std::slice::from_raw_parts` on `*const u32` in `negotiate_feature_level`, `OMSetRenderTargets`, `OMSetRenderTargetsAndUnorderedAccessViews`, `IASetVertexBuffers`, `set_cb_slots`, and `set_obj_slots` with `ptr::read_unaligned` so unaligned guest arrays never trigger UB.
   - Replaced `mip_count as usize - 1` with `mip_count.saturating_sub(1) as usize` in `GenerateMips`.

3. **`crates/al-hle/src/dwrite_com.rs`:**
   - Added a global live-object registry (`live_dwrite_objects()`) populated by `alloc_dwrite_com` and `alloc_dwrite_com_untracked` and checked in `valid_dwrite_obj` before reading `magic`, eliminating access violations on bogus canonical aligned pointers and double-Release UAF.
   - Removed the aliasing raw write to `(*ptr).magic` in `dw_release_impl` (now cleared on owned `Box` after unregistering), guarded `add_ref_saturating` against `cur == 0`, and bounded `is_valid_slice_range` by `isize::MAX`.

4. **`crates/al-hle/src/mfplat_com.rs`:**
   - Added a global live-object registry (`live_mf_objects()`) checked in `valid_mf_obj` before dereferencing `MfComObject`, and unregistered on release, `Drop`, and `MfComTracker::drain_all`.
   - Replaced unchecked `fetch_add(1)` / `fetch_sub(1)` in `mf_query_interface_impl`, `mf_add_ref_impl`, `mf_release_impl`, `MfPlatformState::startup`, and `MfPlatformState::lock_platform` with saturating CAS loops that prevent `u32::MAX` wraparound, refcount underflow, and resurrection.
   - Fixed null zero-length `std::slice::from_raw_parts` UB in `mf_buf2d_contiguous_copy_from_impl`, tightened `write_bytes_to_com_buffer` to check `is_valid_mut_slice_range`, switched `mf_attr_get_string_impl` to byte-wise `copy_nonoverlapping` to avoid `u16` alignment UB, and bounded `is_valid_slice_range` by `isize::MAX`.

5. **`crates/al-hle/src/mfplat_h264.rs`:**
   - Capped `scan_mp4_for_avcc` at `MAX_MP4_AVCC_TRACKS` (256) and bounded extracted `avcC` payloads at `MAX_H264_NAL_BYTES`.
   - Replaced direct `pps_table` / `sps_table` slice indexing in `parse_slice_header` with `.get(...).and_then(Option::as_ref)`.
   - Clamped `qp_y_prime` to `0..=87` inside `inv_hadamard_4x4_scale` so shift counts can never underflow or overflow.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 8 integration tests (4 targeted regression suites + 4x 1,000-case deterministic fuzz harnesses, 4,000+ adversarial cases with zero panics) in `crates/al-hle/tests/entry845_d3d12_d3d11_dwrite_mfplat_com_fuzz_hardening.rs`:

- `regression_d3d12_com_hardening_live_registry_unaligned_and_caps`
- `regression_d3d11_com_hardening_unaligned_slices_and_lifecycle`
- `regression_dwrite_com_hardening_live_registry_and_layout`
- `regression_mfplat_com_and_h264_hardening`
- `fuzz_1000_d3d12_com_abi_and_descriptors` (1,000/1,000 ok)
- `fuzz_1000_d3d11_com_abi_and_resources` (1,000/1,000 ok)
- `fuzz_1000_dwrite_com_sfnt_and_text_layout` (1,000/1,000 ok)
- `fuzz_1000_mfplat_com_and_h264_bitstream` (1,000/1,000 ok)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot6`):**
  - `cargo clippy -p al-hle --all-targets -j 6 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry845_d3d12_d3d11_dwrite_mfplat_com_fuzz_hardening -j 6 -- --nocapture`: PASS (8/8).
  - `cargo test -p al-hle --test entry766_d3d12_d3d11_com_fuzz_hardening -j 6`: PASS (3/3).
  - `cargo test -p al-hle --lib -j 6 -- d3d12_com:: d3d11_com:: dwrite_com:: mfplat_com:: mfplat_h264::`: PASS (201 passed, 0 failed, 1 ignored).
- **WSL (`/home/androtim/al-cache/target-wsl-slot6`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --all-targets -j 6 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry845_d3d12_d3d11_dwrite_mfplat_com_fuzz_hardening -j 6 -- --nocapture`: PASS (8/8).
  - `cargo test -p al-hle --test entry766_d3d12_d3d11_com_fuzz_hardening -j 6`: PASS (3/3).
  - `cargo test -p al-hle --lib -j 6 -- d3d12_com:: d3d11_com:: dwrite_com:: mfplat_com:: mfplat_h264::`: PASS (201 passed, 0 failed, 1 ignored).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-845`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-845`: PASS.
