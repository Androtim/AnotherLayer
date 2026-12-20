# Entry #421: Live GPU E2E for HLSL f64/64-bit Casts, DX12U Structured Buffers, All-6-Stage Binary DXIL DXR, and MT Recording Stress

- Date: 2026-12-20
- Branch: `entry421-rhi-f64-dx12u-structured-dxil-dxr6-mt-gpu-e2e` (base `9df7e8e`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0421_rhi_f64_dx12u_structured_dxil_dxr6_mt_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Added a 4-test live GPU E2E suite in [entry421_f64_dx12u_structured_dxil_dxr6_mt_gpu_e2e.rs](../../../crates/al-rhi/tests/entry421_f64_dx12u_structured_dxil_dxr6_mt_gpu_e2e.rs) verifying Entry #417 end-to-end on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**, plus multi-threaded command recording and warm PSO cache stress. No `crates/al-rhi` execution bugs were found; one real `crates/al-shader` `double` binary-op bug in `hlsl/lower.rs::eval_binary` was uncovered on live hardware and is documented below for follow-up outside Entry #421's scope.

## Test Coverage

1. `entry421_hlsl_f64_i64_casts_asdouble_asuint_live_gpu_e2e`:
   - Compiles pure unmodified HLSL shaders across `cs_6_6`, `ps_6_6`, and `ms_6_5` exercising explicit and implicit casts between `double` / `double2..4` and `float`, `int`, `uint`, `bool`, `int64_t`, and `uint64_t`, plus `asdouble(lo, hi)` and 3-argument `asuint(d, lo, hi)`.
   - Confirms `OpCapability Float64` and `OpCapability Int64` emission.
   - Verifies bit-exact IEEE-754 double precision including `1.0 + 1e-12`, signed and unsigned `>2^40` 64-bit integer round-trips (`(1i64 << 44) + 123_456_789`, `(1u64 << 45) + 987_654_321`, negative `int64_t`), negative double casts (`-12345.75`, `-42.9`, `-7.9`), `bool(d_in)`, and individual implicit widenings on both adapters.
2. `entry421_dx12u_structured_append_consume_live_gpu_e2e`:
   - Compiles pure unmodified HLSL `ms_6_5`, `as_6_5 -> ms_6_5`, and DXR `lib_6_5` shaders exercising `StructuredBuffer<T>.Load()`, `.GetDimensions()`, `RWStructuredBuffer<T>` nested struct field writes, `.IncrementCounter()`, `.DecrementCounter()`, `AppendStructuredBuffer<T>.Append()`, and `ConsumeStructuredBuffer<T>.Consume()`.
   - Verifies exact final counter values, exact nested struct element readback, amplification-to-mesh payload handoff, and live `TraceRay` integration across all three pipelines on both adapters.
3. `entry421_binary_dxil_lib_6_5_all_6_stages_dxr_live_gpu_e2e`:
   - Builds a minimal binary LLVM bitcode DXIL `lib_6_5` container containing all 6 DXR stages (`MyRayGen`, `MyMiss`, `MyClosestHit`, `MyAnyHit`, `MyIntersection`, `MyCallable`) using `al_shader::dxil::BitcodeWriter`, lowers each export via `compile_dxil_library_entry_to_spirv` (the multi-export library entry point for `lib_6_5`, since `compile_dxil_to_spirv` targets single-stage containers) + `optimize_spirv_with_stats`, and validates pre-opt and post-opt SPIR-V.
   - Binds all 6 stages into a live `D3d12ExecRtPsoSpec` + SBT over both a non-opaque triangle BLAS and a procedural AABB BLAS in a 2-instance TLAS.
   - Dispatches `TraceRays` across an `8x4` `R32G32B32A32_FLOAT` output image and verifies 32/32 bit-exact pixels covering `AnyHit` (`AcceptHitAndEndSearch` -> `ClosestHit` and `IgnoreHit` -> `Miss`), procedural `Intersection` (`ReportHit(5.0, 17, attrib)` -> `ClosestHit` and no-hit -> `Miss`), and `CallShader(0)` -> `Callable`.
4. `entry421_mt_concurrent_recording_warm_pso_cache_stress_gpu_e2e`:
   - Spawns 4 worker threads concurrently recording 8 independent command lists (4 compute using `double` cast + `asuint` + `uint64_t` add + structured buffers, 4 graphics using `vs_6_6 -> ps_6_6` + structured buffer + `R32G32B32A32_UINT` RT) against shared `PsoCache` and `D3d12VkExecutor`.
   - Submits all 8 command lists in deterministic order `0..8` on cold Frame 1 (2 unique `PsoKey` misses, 2 live Vulkan pipelines compiled) and warm Frame 2 (0 new `PsoKey` misses, 0 new live Vulkan pipelines compiled, 100% PSO cache reuse), verifying bit-exact output for all 8 command lists in both frames with zero races.

## Cross-Backend `al-shader` Finding (Left Untouched per Scope)

- **`crates/al-shader/src/hlsl/lower.rs:8724` (`eval_binary`) `ScalarTy::Double` fallthrough**: `eval_binary` handles `is_i64` (`Int64`/`Uint64`) and `ScalarTy::Float`, then falls through to 32-bit integer `OP_IADD`/`OP_INEG`/`OP_UMUL` for `ScalarTy::Double`.
  - Observed live on RTX 4060 Ti in `cs_6_6`:
    - `double(1.5) + double(-10.0) + double(3.0)` returned `0x4024_0000_0000_0000` (`10.0`, from 32-bit hi-word wrapping `0x3FF8_0000 + 0xC024_0000 + 0x4008_0000 = 0x4024_0000`) instead of `0xC016_0000_0000_0000` (`-5.5`).
    - `uint64_t(double(16) + double(8) * 0.25) + 21` returned `37` (because `OP_UMUL` on the hi words produced `0`) instead of `39`.
  - Left untouched per Entry #421 scope; Test 1 asserts individual implicit widenings via 3-arg `asuint` + `bool(d_in)` and Test 4 exercises `double` cast + `asuint` + `uint64_t` addition so all `al-rhi` execution paths are verified cleanly while flagging the `al-shader` bug for follow-up.

## Verification

- Toolchains: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`) and WSL Lavapipe (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `mesh=true`, `task=true`, `rt_pipe=true`):
  - `entry421_`: **4 passed, 0 failed, 0 ignored** (0.68s)
  - `entry418_`: **4 passed, 0 failed, 0 ignored** (10.14s)
  - `entry415_`: **4 passed, 0 failed, 0 ignored** (1.04s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true`, `task=true`, `rt_pipe=true`):
  - `entry421_`: **4 passed, 0 failed, 0 ignored** (0.80s)
  - `entry418_`: **4 passed, 0 failed, 0 ignored** (0.13s)
  - `entry415_`: **4 passed, 0 failed, 0 ignored** (0.73s)
