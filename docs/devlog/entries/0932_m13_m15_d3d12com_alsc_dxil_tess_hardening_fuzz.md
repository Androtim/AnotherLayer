# Entry #932: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-hle` D3D12 COM / Root-Signature / PSO Descriptors and `al-shader` `alsc_v2`, DXIL Bitcode, and Tessellation Bounds

**Date:** 2027-01-01
**Branch:** `feat/entry932-m13-m15-d3d12com-alsc-dxil-tess-hardening`
**Milestone:** M13 / M15 (defensive hardening across `al-hle` D3D12 COM device, command-list, heap, resource, PSO, and serialized root-signature parsing plus `al-shader` `alsc_v2` LZ/CRC decoding, DXIL LLVM 3.7 bitcode bounds, and SM5 tessellation HS/DS bounds, backed by 6 targeted regression and 4x 1,000-case 1 MiB stack fuzz tests)

## Summary

Audited and hardened live implementation files across `crates/al-hle/src/d3d12_com.rs`, `crates/al-shader/src/cache.rs`, `crates/al-shader/src/dxil_parse.rs`, `crates/al-shader/src/dxil_bitstream.rs`, and `crates/al-shader/src/tessellation.rs`, fixing real non-canonical pointer dereferences, integer overflow panics, OOM allocation bombs, and missing descriptor/alignment validation directly in `src/`:

1. **`crates/al-hle/src/d3d12_com.rs` (Canonical pointer checks, descriptor/heap/offset validation, and PSO input-layout overflow fix):**
   - Tightened `is_valid_mut_ptr<T>` to delegate to `is_valid_ptr(ptr.cast_const())` so `size_of::<T>()` upper-bound checks near `MAX_VALID_GUEST_PTR` cover mutable out-pointers as well as const pointers.
   - Replaced bare `.is_null()` checks with canonical `is_valid_ptr` / `is_valid_mut_ptr` / `is_valid_slice_range` guards across `serialize_versioned_root_signature_from_desc`, `d3d12_dev_create_uav_impl` (also validating resource child ownership via `valid_child_of`), `d3d12_dev8_create_committed_resource2_impl`, `d3d12_dev10_create_committed_resource3_impl`, `d3d12_dev4_create_command_list1_impl`, `d3d12_dev_create_reserved_resource_impl`, `d3d12_dev4_create_reserved_resource1_impl`, `d3d12_dev10_create_reserved_resource2_impl`, `d3d12_dev8_create_placed_resource1_impl`, `d3d12_dev10_create_placed_resource2_impl`, `d3d12_dev5_get_rt_prebuild_info_impl`, `d3d12_cl4_build_rt_as_impl`, and `d3d12_cl4_dispatch_rays_impl`.
   - Fixed an integer overflow panic in `parse_d3d12_input_elements` where `aligned_byte_offset.saturating_add(elem_bytes).next_multiple_of(4)` panicked near `u32::MAX` (now uses `align_up_u32_saturating`), and validated the full `cnt * 32` byte slice range before reading input elements.
   - Clamped `num_render_targets` to `<= 8` in `d3d12_dev_create_graphics_pso_impl` to match `d3d12_dev2_create_pipeline_state_impl`.
   - Hardened `validate_d3d12_resource_desc` to reject non-power-of-two alignments and zero-height Texture2D/Texture3D descriptors, and enforced `validate_d3d12_resource_desc` across `d3d12_dev_create_placed_resource_impl` and `d3d12_dev_create_reserved_resource_core`.
   - Added heap size (`0` -> `E_INVALIDARG`, `> MAX_BUFFER_RESOURCE_BYTES` -> `E_OUTOFMEMORY`) and power-of-two alignment checks in `d3d12_dev_create_heap_impl`, plus heap-offset alignment validation in `d3d12_dev_create_placed_resource_impl`.

2. **`crates/al-shader/src/tessellation.rs` (Pass-through vertex attribute OOM cap):**
   - Added `MAX_PASSTHROUGH_VERTEX_ATTR_LOCATIONS = 32` and validated `passthrough_vertex_attr_locations <= MAX_PASSTHROUGH_VERTEX_ATTR_LOCATIONS` in `TessellationPassthroughConfig::validate()` so hostile values (such as `u32::MAX`) return a clean error instead of aborting on OOM inside `Vec::with_capacity` in `build_passthrough_hs_spirv` and `build_passthrough_ds_spirv`.

3. **`crates/al-shader/src/dxil_parse.rs` (Vector stride overflow, `NaN` HS tess factor, and type/value table bounds):**
   - Replaced `*len * scalar_bytes(*elem)` in `typed_buffer_stride_bytes` with `len.saturating_mul(scalar_bytes(*elem))` so a hostile `TYPE_CODE_VECTOR` length (`u32::MAX`) cannot panic on `u32` multiplication overflow.
   - Guarded `DxilHsState::max_tess_factor` against `NaN` (since `f32::NAN.clamp(1.0, 64.0)` returns `NaN`) by mapping `NaN` to `1.0`.
   - Enforced `MAX_VALUES` when populating `FuncArg` slots in `parse_function_block` and `MAX_TYPES` before appending synthesized vector types in `FUNC_CODE_INST_SHUFFLEVEC`.

## New Regression & 4x 1,000-Case 1 MiB Stack Fuzz Suite

Added 6 integration tests (with 4x 1,000-case deterministic fuzz harnesses running inside explicit `std::thread::Builder::new().stack_size(1024 * 1024)` threads with `RUST_MIN_STACK` unset):

- `crates/al-hle/tests/entry932_d3d12com_rootsig_pso_hardening_fuzz.rs`:
  - `d3d12_com_noncanonical_ptrs_and_double_release_safe`
  - `d3d12_com_hostile_descriptors_alignment_and_pso_overflow_safe`
  - `d3d12_com_serialized_rootsig_and_1000_case_deterministic_fuzzer_1mib_stack` (1,000 cases, 1 MiB stack, zero COM leaks)
- `crates/al-shader/tests/entry932_alsc_dxil_tess_hardening_fuzz.rs`:
  - `alsc_v2_lz_crc_decompression_bombs_and_1000_case_fuzzer_1mib_stack` (1,000 cases, 1 MiB stack)
  - `dxil_bitcode_abbrev_block_recursion_overflow_and_1000_case_fuzzer_1mib_stack` (1,000 cases, 1 MiB stack)
  - `tessellation_hs_ds_bounds_oom_guard_and_1000_case_fuzzer_1mib_stack` (1,000 cases, 1 MiB stack)

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `unset RUST_MIN_STACK`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --lib --test "entry932*" -j 3`: PASS (1,377 unit passed, 1 ignored + 3/3 Entry #932).
  - `cargo test -p al-shader --lib --test "entry932*" -j 3`: PASS (295 unit passed + 3/3 Entry #932).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-hle -p al-shader --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test "entry932*" -j 3`: PASS (3/3).
  - `cargo test -p al-shader --test "entry932*" -j 3`: PASS (3/3).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
