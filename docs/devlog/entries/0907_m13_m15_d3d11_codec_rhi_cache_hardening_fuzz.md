# Entry #907: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-hle` D3D11/DXGI/Direct2D/Media Bridges and `al-rhi` Barriers/Root-Spill/Pipeline-Cache/Command Translation

**Date:** 2027-01-01
**Branch:** `feat/entry907-m13-m15-d3d11-codec-rhi-cache-hardening`
**Milestone:** M13 / M15 (defensive hardening across `al-hle` D3D11, DXGI, Direct2D, and Media Foundation COM/codec bridges plus `al-rhi` Enhanced Barriers, root-argument spilling, persistent pipeline cache/manifest deserialization, and indirect command translation, backed by 11 regression and 5x 1,000-case 1 MiB stack fuzz tests)

## Summary

Audited and hardened live implementation files in `crates/al-hle/src/` and `crates/al-rhi/src/`, fixing real use-after-free, double-free, non-canonical pointer dereference, integer overflow, and OOM allocation bugs directly in `src/`:

1. **`crates/al-hle/src/win64_os_ext/mod.rs` (Canonical user-space pointer check in `read_guid_unaligned`):**
   - `read_guid_unaligned` previously only checked `< 0x10000` and missed the canonical 64-bit user-space upper bound (`0x0000_8000_0000_0000`) and 16-byte range wrap check, which caused a real `SIGSEGV` when `D2D1CreateFactory` or other COM entrypoints received non-canonical `Guid*` pointers (`0x0000_8000_0000_0000`, `0xDEAD_BEEF_DEAD_BEEF`, `usize::MAX`). Tightened `read_guid_unaligned` to validate `[0x10000, MAX_USER_ADDR)` with `checked_add(size_of::<Guid>())`.

2. **`crates/al-hle/src/d2d1_com.rs` (Direct2D COM live-object registry & double-Release UAF fix):**
   - `D2d1ComObject` previously had no live-pointer registry and used `fetch_sub(1)` in `unk_release_impl`, allowing double-Release or use-after-close on freed `ID2D1*` pointers to dereference freed heap memory or wrap the refcount from `0` to `u32::MAX`.
   - Added `live_d2d1_objects()` and `live_d2d1_com_object_count()`, registered objects on `alloc_d2d1_com`, checked membership in `valid_d2d1_obj`, and replaced `fetch_sub` with a CAS decrement loop that only frees via `Box::from_raw` when removal from `live_d2d1_objects()` succeeds.

3. **`crates/al-hle/src/d3d11_com.rs` & `crates/al-hle/src/mfplat_com.rs` (COM release aliasing/double-free guards & deferred `UpdateSubresource` bounds):**
   - Scoped shared `&D3d11ComObject` / `&MfComObject` references before `Box::from_raw` in `release_impl` and `mf_release_impl`, cleared `magic = 0` on the owned box, and checked the `remove()` result from `live_d3d11_objects()` / `live_mf_objects()` (including inside `MfComTracker::shutdown`) to prevent concurrent double-free races.
   - Added `dst_subresource` upper-bound checks and inverted `D3D11_BOX` rejection (`right <= left || bottom <= top || back <= front`) to the deferred-context `UpdateSubresource` `Texture2D` and `Texture3D` paths, matching the immediate-context path.
   - Exported `mfplat_com::mfplat_video_color` as `pub mod` for direct integration fuzzing.

4. **`crates/al-hle/src/mfplat_video_color.rs` (Output buffer OOM caps):**
   - Added `MAX_VIDEO_COLOR_DIM` (`16_384`) and `MAX_VIDEO_COLOR_OUT_BYTES` (`512 MiB`) and enforced both in `validate_output_params` so oversized frame dimension claims (such as `16384x16384` `RGBA16F`) fail cleanly with `VideoColorError::InvalidDimensions` instead of attempting multi-gigabyte allocations.

5. **`crates/al-rhi/src/enhanced_barriers.rs` (Split-barrier map cap & raw `D3D12_BARRIER_GROUP` pointer/count guards):**
   - Added `MAX_PENDING_SPLIT_BARRIERS` (`4_096`) to `EnhancedBarrierTranslator` so streams of unpaired `Begin` split barriers auto-flush instead of growing `pending_splits` without bound.
   - Added `MAX_BARRIERS_PER_GROUP` (`65_536`) and `is_valid_barrier_slice_ptr<T>` (checking canonical user-space address bounds, alignment, and `count * size_of::<T>() <= isize::MAX`) before `std::slice::from_raw_parts` in `translate_barrier_groups`.

6. **`crates/al-rhi/src/pso_prewarm.rs` (`ALPW` warm-up manifest size and entry caps):**
   - Added `MAX_WARMUP_MANIFEST_ENTRIES` (`262_144`) and `MAX_WARMUP_MANIFEST_BYTES`, rejecting oversized files in `WarmupManifest::load_from_file` via `fs::metadata` before `fs::read`, and rejecting oversized byte slices in `WarmupManifest::decode` before running SHA-256 or reserving entry vectors.

7. **`crates/al-rhi/src/d3d12_vk_exec/indirect.rs` (Indirect root-constant OOM guard & predicated copy overflow check):**
   - Capped `apply_indirect_root_constants` to `MAX_INDIRECT_ROOT_CONSTANT_WORDS` (`4_096`) with `checked_add` so huge `dest_offset_words` values (such as `u32::MAX`) cannot trigger a 16 GiB allocation or slice panic.
   - Replaced unchecked `dst_offset + copy_sz` arithmetic in `record_predicated_copy_buffer` with `checked_add` and explicit `src_size` / `dst_size` bounds validation.

## New Regression & 5x 1,000-Case 1 MiB Stack Fuzz Suite

Added 11 integration tests (6 targeted adversarial regression tests + 5x 1,000-case deterministic fuzz harnesses running inside explicit `std::thread::Builder::new().stack_size(1024 * 1024)` threads with `RUST_MIN_STACK` unset):

- `crates/al-hle/tests/entry907_d3d11_dxgi_d2d_media_hardening_fuzz.rs`:
  - `d2d1_com_double_release_and_noncanonical_pointers_safe`
  - `d3d11_com_oom_bombs_subresource_bounds_and_double_release`
  - `mfplat_com_video_color_and_bridge_bounds_and_double_release`
  - `fuzz_d3d11_d2d_pso_library_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_media_demux_video_color_and_bridge_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-rhi/tests/entry907_barriers_root_spill_cache_cmd_hardening_fuzz.rs`:
  - `enhanced_barriers_split_cap_noncanonical_groups_and_subresource_bounds`
  - `root_spill_ring_and_pipeline_cache_manifest_bounds`
  - `cmd_translate_indirect_preclamp_and_command_list_bounds`
  - `fuzz_enhanced_barriers_and_coalescer_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_pipeline_cache_manifest_and_root_spill_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_cmd_translate_and_indirect_preclamp_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `unset RUST_MIN_STACK`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --lib --test "entry907*" -j 3`: PASS (1,362 unit + 5/5 Entry #907).
  - `cargo test -p al-rhi --lib --test "entry907*" -j 3`: PASS (363 unit, 1 ignored + 6/6 Entry #907).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-hle -p al-rhi --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test "entry907*" -j 3`: PASS (5/5).
  - `cargo test -p al-rhi --test "entry907*" -j 3`: PASS (6/6).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
