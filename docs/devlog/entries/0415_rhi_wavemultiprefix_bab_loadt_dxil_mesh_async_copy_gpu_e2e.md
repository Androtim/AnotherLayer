# Entry #415: Live GPU E2E for SM 6.6 WaveMultiPrefix*, Templated ByteAddressBuffer Load<T>/Store<T>, Binary DXIL ms_6_5/as_6_5, and Multi-Queue Async Copy Stress

- Date: 2026-12-20
- Branch: `entry415-rhi-wavemultiprefix-bab-loadt-dxil-mesh-async-copy-gpu-e2e` (base `ada2678`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0415_rhi_wavemultiprefix_bab_loadt_dxil_mesh_async_copy_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Added a 4-test live GPU E2E suite in [entry415_wavemultiprefix_bab_loadt_dxil_mesh_async_copy_gpu_e2e.rs](../../../crates/al-rhi/tests/entry415_wavemultiprefix_bab_loadt_dxil_mesh_async_copy_gpu_e2e.rs) verifying all 6 SM 6.6 `WaveMultiPrefix*` intrinsics (including 64-bit `uint64_t`, `int64_t`, and `double` via `ByteAddressBuffer.Load<double>`), templated `ByteAddressBuffer.Load<T>` and `RWByteAddressBuffer.Load<T>` / `Store<T>`, minimal binary LLVM bitcode DXIL `ms_6_5` and `as_6_5 -> ms_6_5` containers paired with a real `ps_6_5` pixel shader, and a 16-round interleaved multi-queue async `Copy -> Compute -> Direct -> Copy` stress pipeline on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**. No `crates/al-rhi` execution bugs were found; two real cross-backend `crates/al-shader` findings were uncovered and documented below for follow-up outside Entry #415's scope.

## Test Coverage

1. `entry415_hlsl_wavemultiprefix_all6_64bit_gpu_e2e`:
   - Compiles pure unmodified HLSL exercising all 6 SM 6.6 intrinsics (`WaveMultiPrefixSum`, `WaveMultiPrefixProduct`, `WaveMultiPrefixCountBits`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixBitXor`) with 4-way partitioned `WaveActiveBallot` masks (`lane & 3u`) across `cs_6_6`, `ps_6_6` (64 pixels), `ms_6_5` (32 lanes), and DXR `lib_6_5` (32 rays with live `TraceRay`).
   - Exercises 64-bit `uint64_t`, `int64_t`, and `double` (loaded via `ByteAddressBuffer.Load<double>`) in `cs_6_6`.
   - Verifies exact bit-level readback against a CPU reference driven by each adapter's live subgroup width (`wsize=32` on RTX 4060 Ti, `wsize=8` on Lavapipe).
2. `entry415_hlsl_bab_loadt_storet_gpu_e2e`:
   - Compiles pure unmodified HLSL loading and storing nested user structs (`InnerPair` inside `MixedPayload`), `float4x4`, `uint64_t`, `float2`, `uint3`, and mixed-type payloads via `ByteAddressBuffer.Load<T>` and `RWByteAddressBuffer.Load<T>` / `Store<T>` across `cs_6_5`, `vs_6_5 -> ps_6_5`, `ms_6_5`, and DXR `lib_6_5` (with live `TraceRay`).
   - Checks word-for-word bit-exact readback on both transformed writes and second-pass `Load<T>` -> `Store<T>` round-trips.
3. `entry415_binary_dxil_ms_as_live_gpu_e2e`:
   - Builds minimal binary LLVM 3.7 bitcode DXIL `ms_6_5` and `as_6_5 -> ms_6_5` containers with `al_shader::dxil::BitcodeWriter`, lowers them through `compile_dxil_to_spirv` + `optimize_spirv_with_stats`, and executes them live with a real `ps_6_5` shader into a `16x16` `R32G32B32A32_FLOAT` render target.
   - Verifies collision-free vertex `COLOR` (`Location 1`), shifted `PerPrimitiveEXT` `PRIMCOLOR` (`Location 2`), `SV_CullPrimitive`, `SV_PrimitiveID`, and live `TaskPayloadWorkgroupEXT` transfer (`tag = 13`) from `as_6_5` to `ms_6_5` with bit-exact readback on every pixel.
4. `entry415_multiqueue_async_copy_compute_direct_readback_stress_gpu_e2e`:
   - Runs 16 interleaved rounds chained with timeline fences across all three queues: **Copy** uploads mip 0 of a `32x32` 2-mip `R8G8B8A8_UNORM` texture via `CopyBufferToTexture`, **Compute** transforms mip 0 into mip 1 (`16x16`) via `RWTexture2D`, **Direct** samples mip 1 and renders a swizzled fullscreen pass into a `16x16` render target, and **Copy** reads back both mip 1 and the render target via `CopyTextureToBuffer`.
   - Verifies 100% bit-exact RGBA8 readback across all 16 rounds with zero races or layout errors.

## Cross-Backend `al-shader` Findings (Left Untouched per Scope)

1. **`dx12u_spirv.rs` helper parameter handling**: Passing an `RWByteAddressBuffer` as a helper function parameter fails in `ms_6_5` / `lib_6_5` with `error X3004: undeclared identifier`, whereas `cs_6_6` / `ps_6_6` (`lower.rs` -> `sm5_spirv.rs`) accept it. Test 1 inlines the `RWByteAddressBuffer` writes inside `MS_Wmp` and `RayGenWmp`.
2. **`lower.rs` vs `dx12u_spirv.rs` `float4x4` element indexing**: For `p.xform[row] + delta`, `cs_6_5` and `vs_6_5 -> ps_6_5` modified byte offset 36 (`word 9`) as row 1, col 0 (`+1.0`), whereas `ms_6_5` modified byte offset 36 as row 0, col 1 (`+0.25`). Test 2 verifies all 16 matrix words bit-exact via `p.xform * 2.0` so both backends stay covered without modifying `crates/al-shader`.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`) and WSL Lavapipe (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `mesh=true`, `task=true`, `rt_pipe=true`, `wsize=32`):
  - `entry415_`: **4 passed, 0 failed, 0 ignored** (1.04s)
  - `entry412_`: **4 passed, 0 failed, 0 ignored** (0.72s)
  - `entry411_`: **4 passed, 0 failed, 0 ignored** (0.76s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true`, `task=true`, `rt_pipe=true`, `wsize=8`):
  - `entry415_`: **4 passed, 0 failed, 0 ignored** (0.74s)
  - `entry412_`: **4 passed, 0 failed, 0 ignored** (0.24s)
  - `entry411_`: **4 passed, 0 failed, 0 ignored** (0.17s)
