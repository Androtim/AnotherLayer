# Entry 0564: Live Dual-Adapter GPU E2E for Atomics, Subgroup Ops, Mipmap Operands, and 16-PSO Cache Stress

- **Date:** 2026-12-22
- **Phase / Milestone:** Phase 2 / Vulkan RHI (`al-rhi`)
- **Branch:** `entry564-rhi-atomics-wave-mipmap-and-pipeline-cache-stress-gpu-e2e`
- **External crates added:** 0

## What Changed

We added a live dual-adapter GPU integration test suite in `crates/al-rhi/tests/entry564_atomics_wave_mipmap_cache_stress_gpu_e2e.rs`. Every HLSL shader compiled in the suite runs through pre-optimization `validate_spirv` (with Entry #563's stricter rules for atomics, subgroup ops, and image operands), `optimize_spirv_with_stats`, post-optimization `validate_spirv`, and a second optimization pass asserting byte-for-byte idempotence before execution.

1. **`entry564_workgroup_and_storage_atomics_plus_wave_ops_gpu_e2e`:**
   - Compiles and dispatches two `cs_6_6` shaders across 64 lanes exercising both `groupshared` and `RWStructuredBuffer` `InterlockedAdd`, `InterlockedMin`, `InterlockedMax`, `InterlockedAnd`, `InterlockedOr`, `InterlockedXor`, `InterlockedExchange`, `InterlockedCompareExchange`, signed `InterlockedMin`/`InterlockedMax`, and a unit-increment counter verifying deterministic returned `orig` sum (`2016`).
   - Exercises `WaveActiveAllTrue`, `WaveActiveAnyTrue`, `WaveActiveSum`, `WaveActiveBitAnd`, `WaveActiveBitOr`, `WaveActiveBitXor`, and `WavePrefixSum` in a subgroup-size-independent way across both hardware `Wave32` and software `Wave8`.
2. **`entry564_mipmap_image_operands_grad_bias_offset_gpu_e2e`:**
   - Uploads a 4-mip `16x16` `RGBA8_UNORM` texture with distinct sentinel colors for mips `0..=3` plus cyan at `(5, 4)` and magenta at `(4, 5)` in mip 0.
   - Runs a `ps_6_6` graphics pass checking `SampleLevel`, `SampleGrad` (explicit `ddx`/`ddy` selecting mips `0..=3`), `SampleBias` (`+0.0`, `+1.0`, `+2.0`, `+3.0` evaluated in uniform control flow for valid quad derivatives), and integer `ConstOffset` (`int2(1, 0)`, `int2(0, 1)`, `int2(0, 0)`), asserting exact output bytes for all 16 lanes.
3. **`entry564_16pso_pipeline_cache_cold_warm_and_24cycle_vram_stress_gpu_e2e`:**
   - Compiles and executes 16 distinct PSO variants (8 `cs_6_6` compute PSOs + 8 `vs_6_6`/`ps_6_6` graphics PSOs with varied cull and blend state) on a cold `D3d12VkExecutor`.
   - Flushes the Vulkan pipeline cache via `flush_pipeline_cache` (which uses `save_pipeline_cache_atomic`), confirms no stray `.tmp` files remain, validates `export_vk_pipeline_cache_bytes` matches the flushed byte count, and loads the cache back into a fresh warm `D3d12VkExecutor`.
   - Asserts `pipeline_cache_loaded_from_disk == true`, verifies bit-exact output parity across all 16 PSOs between cold and warm executors, and runs 24 create/render/retire cycles verifying 0 steady-state VRAM growth (cycle 4 vs cycle 23) and strict zero-leak teardown.

No bugs surfaced in `crates/al-rhi/src/`.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `NVIDIA GeForce RTX 4060 Ti`):**
  - `cargo fmt --all -- --check`: pass.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: pass (0 warnings).
  - `cargo test -p al-rhi --test entry564_atomics_wave_mipmap_cache_stress_gpu_e2e -- --nocapture`: 3 passed, 0 failed in 0.85s (`Wave32`, `s_add=2080`, `g_add=2080`, all 16 mipmap lanes exact, 16 PSOs cold/warm bit-exact with `cache=122406B`, `loaded_bytes=122406B`, 24 cycles `baseline=0B`, `final=0B`).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: pass (0 warnings).
  - `cargo test -p al-rhi --test entry564_atomics_wave_mipmap_cache_stress_gpu_e2e -- --nocapture`: 3 passed, 0 failed in 0.71s (`Wave8`, `s_add=2080`, `g_add=2080`, all 16 mipmap lanes exact, 16 PSOs cold/warm bit-exact with `cache=32B`, `loaded_bytes=32B`, 24 cycles `baseline=0B`, `final=0B`).
