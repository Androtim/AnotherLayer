# Entry #871: M13/M15 Deep Hardening & Fuzzing for `al-shader`, `al-rhi`, and `al-bench`

**Date:** 2027-01-01
**Branch:** `entry871-m13-m15-rhi-shader-bench-hardening-fuzz`
**Milestone:** M13/M15 (deep stack-safety, recursion, cyclic-type, OOM-bomb, and CPU-hang hardening across `al-shader`, `al-rhi`, and `al-bench`, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses verified on a tight 1 MiB debug thread stack)

## Summary of Fixes

1. **`crates/al-shader/src/hlsl/parser.rs` (HLSL Parser Stack Safety, Cyclic Struct Rejection, & Array Bounds):**
   - Guarded all previously unguarded recursive descent entrypoints with `enter_depth` / `leave_depth` (`MAX_PARSE_DEPTH = 64`): `parse_assign` (right-recursive chained assignments `a = a = ...`), `parse_ternary` (right-recursive chained ternaries), `try_parse_cast` (chained C-style casts `(float)(float)...`), `parse_arg_list` (nested call/constructor arguments `float(float(...))`), `parse_type_with_norm` (nested generic resource types `StructuredBuffer<StructuredBuffer<...>>`), and `parse_ray_query_flags_primary` (nested `RayQuery<(((...)))>` / `RayQuery<~~~...>` flag expressions).
   - Bounded iterative binary operator chains (`parse_log_or` through `parse_mul`) and postfix chains (`parse_postfix_from`) to `MAX_CHAIN_DEPTH = 256`, and added a recursion depth cap (`MAX_CONST_EVAL_DEPTH = 128`) to `eval_const_i64_with`, preventing arbitrarily deep left-leaning `Box<Expr>` trees from overflowing a 1 MiB or 2 MiB debug stack during constant evaluation, lowering, or `Drop`.
   - Enforced `MAX_HLSL_ARRAY_LEN = 65_536` and `MAX_HLSL_ARRAY_DIMS = 8` (plus cumulative multi-dimensional element product <= `65_536`) in `parse_optional_array_dim`, `parse_optional_array_dims`, and `parse_optional_array_dims_for_var`, blocking massive local/cbuffer array OOM and loop-hang inputs.
   - Added an iterative 3-color DFS cycle detector (`validate_no_cyclic_structs`) at the end of `parse_translation_unit()` covering both struct inheritance and field/array `Ty::Struct` edges so self-cyclic and mutually cyclic structs return a clean `X3000` diagnostic instead of overflowing the stack in `lower.rs` or `dx12u_spirv.rs`.

2. **`crates/al-shader/src/hlsl/lower.rs` (Type Size & Register Count Arithmetic Hardening):**
   - Added a depth guard (`<= 64`) and saturating multiplication/addition in `reg_count_for`, and hardened `byte_size_for` with `ea.max(1)` alignment clamping and saturating arithmetic.

3. **`crates/al-shader/src/sm5_spirv.rs` (SM5 Cumulative Indexable-Temp Budget):**
   - Enforced a cumulative `16_384`-register cap across all `DclIndexableTemp` banks in a shader so crafted DXBC containers declaring many `xN[4096]` banks cannot amplify into hundreds of thousands of `OpConstantComposite` words.

4. **`crates/al-rhi/src/d3d12_vk_exec/types.rs` & `crates/al-rhi/src/d3d12_vk_exec/memory.rs` (Resource Tiling OOM & Box Enumeration Hang Fixes):**
   - Clamped `array_layers` in `compute_resource_tiling_for_dim` to `2048` (`D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION`), preventing `Vec::with_capacity` OOM panics on adversarial `u32::MAX` layer counts, and re-exported `compute_resource_tiling_for_dim` from `d3d12_vk_exec`.
   - Hardened `enumerate_region_tile_indices` to return immediately on zero-sized or `D3D12_PACKED_TILE_INDEX` subresources and to `break` immediately on monotonic overflow or `>= total` at the `dz`, `dy`, and `dx` loop levels, eliminating a `2^64`-iteration CPU hang on out-of-range box regions.

5. **`crates/al-rhi/src/async_compute.rs` (Timeline Frame Index Overflow Guard):**
   - Replaced unchecked `frame_index + 1` in `TimelineDependencyTracker::schedule_frame` with `checked_add(1)`.

## New Regression & 4x 1,000-Case 1 MiB Stack Fuzz Suites

All tests are strictly CPU-only (zero GPU / Vulkan ICD required), execute inside explicit `1 MiB` worker thread stacks without `RUST_MIN_STACK`, and complete in well under 1 second total:

- **`crates/al-shader/tests/entry871_shader_parsers_hardening_fuzz.rs`** (5 tests):
  - `regression_hlsl_deep_recursion_on_1mib_stack`
  - `regression_hlsl_cyclic_structs_and_array_oom_bombs`
  - `regression_sm5_cumulative_indexable_temp_and_spirv_bounds`
  - `fuzz_1000_hlsl_preproc_parser_lower_1mib_stack` (1,000 cases)
  - `fuzz_1000_dxbc_sm5_rdef_rts0_rdat_spirv_1mib_stack` (1,000 cases)
- **`crates/al-rhi/tests/entry871_rhi_cpu_builders_hardening_fuzz.rs`** (3 tests):
  - `regression_rhi_resource_tiling_oom_and_tile_enum_hang`
  - `fuzz_1000_rhi_tiling_descriptors_caches_manifests_1mib_stack` (1,000 cases)
  - `fuzz_1000_al_bench_json_stats_abba_pacer_1mib_stack` (1,000 cases)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`, default stack):**
  - `cargo clippy -p al-shader -p al-rhi -p al-bench --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-shader --test entry871_shader_parsers_hardening_fuzz -j 3`: PASS (5/5).
  - `cargo test -p al-rhi --test entry871_rhi_cpu_builders_hardening_fuzz -j 3`: PASS (3/3).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, default stack):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader -p al-rhi -p al-bench --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-shader --test entry871_shader_parsers_hardening_fuzz -j 3`: PASS (5/5).
  - `cargo test -p al-rhi --test entry871_rhi_cpu_builders_hardening_fuzz -j 3`: PASS (3/3).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-871`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-871`: PASS.
