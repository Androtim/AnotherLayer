# Entry #388: Live RTX 4060 Ti + WSL Lavapipe Verification for DXR Procedural Intersection, Callable Shaders, 64-Bit Atomics, DP4a, and Quad Ops

- Date: 2026-12-20
- Branch: `entry388-rhi-dxr-intersect-callable-atomic64-dp4a-gpu-e2e` (base `ad80a85`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0388_rhi_dxr_intersect_callable_atomic64_dp4a_gpu_e2e.md` only (0 external crates, `crates/al-shader` untouched)

## Summary

Verified all Entry #385 pure-Rust HLSL features live on both **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`) and **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`) via a new GPU E2E suite in `crates/al-rhi/tests/entry388_dxr_intersect_callable_atomic64_dp4a_gpu_e2e.rs`.

## Audit of `crates/al-rhi` Plumbing

Inspected `crates/al-rhi/src/d3d12_vk_exec/rt.rs` and `crates/al-rhi/src/vulkan.rs`:
- Procedural AABB BLAS geometry (`VK_GEOMETRY_TYPE_AABBS_KHR`), procedural hit groups (`VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR`), and `intersection_shader` binding are already wired end-to-end and pass live hardware execution with zero edits.
- Callable shader stage (`VK_SHADER_STAGE_CALLABLE_BIT_KHR`), general shader group registration, `pack_sbt_buffer` callable region packing, and `pCallableShaderBindingTable` forwarding to `vkCmdTraceRaysKHR` are already wired and pass live hardware execution with zero edits.
- Vulkan 1.2 `shaderBufferInt64Atomics`, `shaderSharedInt64Atomics`, core `shaderInt64`, and subgroup quad capability queries (`VK_SUBGROUP_FEATURE_QUAD_BIT`, `quad_operations_in_all_stages`, stage masks) are already enabled and exposed on `VulkanDevice`.

No bugs were found in `crates/al-rhi`.

## New GPU E2E Coverage (`entry388_`)

1. `entry388_dxr_procedural_aabb_sphere_box_intersect_and_hitkind`
   - Builds a 2-primitive AABB BLAS + TLAS (`aabb_count: 2`, `aabb_stride: 24`, `group_type: 1`).
   - `[shader("intersection")]` computes analytic ray-sphere (prim 0, `hitKind = 17`, `tag = 1.0`) and ray-box (prim 1, `hitKind = 42`, `tag = 2.0`) intersections and calls `ReportHit(t, hitKind, customAttr)`.
   - `[shader("closesthit")]` reads custom `CustomAttr { float3 normal; float tag; }` and `HitKind()`.
   - Verifies sphere center/left/right normals, `HitKind()` 17 and 42, custom tag values, sky miss, and AABB corner rejection (ray inside AABB but outside inscribed sphere misses cleanly).

2. `entry388_dxr_callable_library_from_raygen_and_closesthit`
   - Compiles 3 `[shader("callable")]` exports (`CallableScaleBias`, `CallableSwapAdd`, `CallableForward`) packed into the Callable SBT region (`callable.count == 3`, `max_recursion_depth: 2`).
   - Verifies direct `CallShader(0/1)` from RayGen, callable-to-callable chaining (`CallShader(2)` forwarding to `CallShader(0)`), and `ClosestHit -> CallShader(1)` against a live triangle BLAS + TLAS across both `RWTexture2D<float4>` pixels and `RWStructuredBuffer<uint>` codes (`[71, 42, 531, 82]`).

3. `entry388_hlsl_int64_atomics_buffer_and_structured_overflow`
   - Runs `InterlockedAdd64`, `InterlockedMin64`, `InterlockedMax64`, and `InterlockedCompareExchange64` across 64 threads on `RWByteAddressBuffer`, `RWStructuredBuffer<uint64_t>`, and signed `RWStructuredBuffer<int64_t>`.
   - Verifies carry overflow past `u32::MAX` (`0x4100000070`, `0x4f0000040`), high-word Min64/Max64 discrimination (`0x2ffffffff` vs `0x300000004`), single-winner CAS64 (`wins = [1, 1]`), high-word CAS mismatch guard (`0x1aaaabbbb`), and signed `int64_t` Min64/Max64 (`0xfffffffdffffffe0`, `0x200000010`).

4. `entry388_hlsl_int64_atomics_groupshared_overflow`
   - Runs `InterlockedAdd64`, `InterlockedMin64`, `InterlockedMax64`, and `InterlockedCompareExchange64` on `groupshared uint64_t` across 64 threads, verifying exact 64-bit overflow (`0x41000000b8`), high-word Min64/Max64 (`0x2ffffffff`, `0x300000004`), and single-winner CAS64 (`0xa00000055`, returned old `0x200000007`).

5. `entry388_hlsl_dp4a_and_quad_ops_compute_gpu_e2e`
   - Verifies portable `dot4add_u8packed` and `dot4add_i8packed` (no `DotProductKHR` capability emitted), including negative signed `int8` bytes and unsigned `0xFF` bytes, matching CPU reference bit-for-bit across all 4 test vectors (`udot = 80, 114794, 33287, 4294934908`; `idot = 20, 16381, -17680, 422`).
   - Verifies `QuadReadLaneAt`, `QuadReadAcrossX`, `QuadReadAcrossY`, and `QuadReadAcrossDiagonal` in a 4-lane compute shader (`[numthreads(4, 1, 1)]`).

6. `entry388_hlsl_quad_ops_2x2_pixel_shader_gpu_e2e`
   - Verifies `QuadReadLaneAt`, `QuadReadAcrossX`, `QuadReadAcrossY`, and `QuadReadAcrossDiagonal` on a real 2x2 `R32G32B32A32_UINT` pixel quad with exact per-pixel readbacks.

## Follow-Up Findings in `crates/al-shader` (Not Edited Here)

Live RTX 4060 Ti execution caught two bugs on the `cs_6_6` SM5-lowered path in `crates/al-shader/src/hlsl/lower.rs` (left untouched per Entry #388 scope rules):
1. `lower.rs:7917` (`UnaryOp::Neg`): emits per-component 32-bit `OP_INEG` on `(lo, hi)` pairs for `int64_t`, computing `(-lo, -hi)` without borrow when `lo != 0` (so `-0x0000000200000020LL` lowers to `0xFFFFFFFEFFFFFFE0` instead of `0xFFFFFFFDFFFFFFE0`).
2. `lower.rs:7128-7129` (`infer_expr_ty` on `IntLit`/`UintLit`) and `uint64_t` ternary / arithmetic paths drop the upper 32-bit word in `cs_6_6` (for example `(tid == 0u) ? 0x2FFFFFFFFULL : (0x300000001ULL + (uint64_t)(tid & 3u))` emits a 32-bit `OpSelect` and truncates the high word to `0`).

Workaround used strictly inside the `entry388_` HLSL test source: direct 64-bit literals inside `if/else` branches and explicit two's-complement bitcasts `(int64_t)0xFFFFFFFDFFFFFFE0ULL` / `(int64_t)0xFFFFFFFEFFFFFFB0ULL` for negative `int64_t` inputs.

## Verification

- **NVIDIA GeForce RTX 4060 Ti** (`rt_pipe=true rt_max_rec=31 rt_hs=32 rt_ha=32 rt_ba=64 buf_a64=true shd_a64=true sg_quad=true cs_quad=true fs_quad=true sg_all=true`):
  - `entry388_`: 6 passed, 0 failed, 0 skipped (1.28s)
  - `entry381_`: 5 passed, 0 failed (0.76s)
  - `entry384_`: 4 passed, 0 failed (0.65s)
  - `entry386_`: 4 passed, 0 failed (0.62s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `rt_pipe=true rt_max_rec=31 rt_hs=32 rt_ha=16 rt_ba=32 buf_a64=true shd_a64=true sg_quad=true cs_quad=true fs_quad=true sg_all=true`):
  - `entry388_`: 6 passed, 0 failed, 0 skipped (0.74s)
- Formatting & lint:
  - `cargo fmt --check`: passed
  - `cargo clippy -p al-rhi --tests -- -D warnings`: passed
