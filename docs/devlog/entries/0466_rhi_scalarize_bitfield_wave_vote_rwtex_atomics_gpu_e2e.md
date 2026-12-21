# Entry #466: Live RTX 4060 Ti + WSL Lavapipe E2E for Scalarized Bitfield Ops, Wave Vote/Ballot/Match/Shuffle, RWTexture Atomics, and Complex Root Signatures

- Date: 2026-12-21
- Branch: `entry466-rhi-scalarize-bitfield-wave-vote-rwtex-atomics-gpu-e2e` (base `09c351a`)
- Scope: `crates/al-rhi/tests/entry466_scalarize_bitfield_wave_vote_rwtex_atomics_gpu_e2e.rs` and `docs/devlog/entries/0466_rhi_scalarize_bitfield_wave_vote_rwtex_atomics_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched; no fixes needed in `crates/al-rhi/src`)

## Summary

Added the 4-test live GPU E2E suite in [entry466_scalarize_bitfield_wave_vote_rwtex_atomics_gpu_e2e.rs](../../../crates/al-rhi/tests/entry466_scalarize_bitfield_wave_vote_rwtex_atomics_gpu_e2e.rs) verifying Entry #464's shader fixes end-to-end on both NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe, plus complex multi-parameter root signatures combining inline root constants, root descriptors, descriptor tables, and 4 static samplers in one chained compute and graphics batch.

### 4-Test Live GPU E2E Suite

1. **`entry466_scalarized_bitfield_ops_ms_as_lib_gpu_e2e`**: Compiled pure HLSL `bfi`, `ubfe`, and `ibfe` across scalar, vec2, vec3, and vec4 (including `width = 0`, `offset + width > 32`, and signed MSB extension) for `ms_6_5`, `as_6_5`, and `lib_6_5` (`RayGen`, `ClosestHit`, `Miss`). Verified directly that raw pre-opt SPIR-V emits strictly scalar `Offset` and `Count` operands (`10` insert + `10` signed extract + `10` unsigned extract for `ms_6_5`/`as_6_5`/`RayGen`, `1`/`1`/`1` for `ClosestHit`) without needing Entry #459's RHI legalizer rewrite, verified post-opt SPIR-V stays scalar, and confirmed bit-exact CPU ground truth matches on both adapters.
2. **`entry466_wave_vote_ballot_match_shuffle_all_5_stages_gpu_e2e`**: Executed `WaveActiveBallot`, `WaveActiveAllEqual` (scalar, vec2, vec3, vec4), `WaveActiveAllTrue`, `WaveActiveAnyTrue`, `WaveIsFirstLane`, `WaveMatch` (scalar `uint`, `float` including quiet NaN termination, `bool`, and `uint3`), and `WaveReadLaneAt` (scalar, vec2, vec3, vec4) across all 5 stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`). Grouped output records by active lane mask and distinct lane index so verification is exact across any subgroup width (RTX 4060 Ti warp and Lavapipe SIMD width).
3. **`entry466_rwtexture_interlocked_atomics_4dims_4stages_gpu_e2e`**: Initialized and read back `RWTexture1D`, `RWTexture2D`, `RWTexture3D`, and `RWTexture2DArray` in both `R32_UINT` and `R32_SINT`, running all 9 ops (`InterlockedAdd`, `InterlockedAnd`, `InterlockedOr`, `InterlockedXor`, `InterlockedMin`, `InterlockedMax`, `InterlockedExchange`, `InterlockedCompareExchange`, and `InterlockedCompareStore` hit and miss) across `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5`. Verified exact final texel values (including signed negative `Min`/`Max`), `Exchange` previous values, and single-winner `CompareExchange` contention on both adapters.
4. **`entry466_complex_root_signature_gfx_compute_gpu_e2e`**: Executed one chained compute + graphics batch combining 32-bit inline root constants (`b0`, 8 words), root CBV (`b1`), root SRV (`t0`), root UAV (`u0`), SRV descriptor table (`t1`, `t2`, `t3`), UAV descriptor table (`u1`, written in compute and sampled in pixel shader), sampler descriptor table (`s0`, `s1`), and 4 static samplers (`s2` point/clamp, `s3` linear/wrap, `s4` point/mirror, `s5` linear/border with custom border color `[0.25, 0.75, 0.5, 1.0]`). Verified exact compute UAV, pixel UAV, and render-target outputs across all 6 sampling/table checks on both adapters.

## Audit Notes

- Zero runtime bugs were found in `crates/al-rhi/src` on either RTX 4060 Ti or WSL Mesa Lavapipe, so `crates/al-rhi/src` was left untouched.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `mesh=true task=true rt=true customBorder=true`):
  - `entry466_`: **4 passed, 0 failed, 0 ignored** (`1.04s`)
  - `entry462_`: **4 passed, 0 failed, 0 ignored** (`0.76s`)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true task=true rt=true customBorder=true`):
  - `entry466_`: **4 passed, 0 failed, 0 ignored** (`1.81s`)
  - `entry462_`: **4 passed, 0 failed, 0 ignored** (`0.33s`)
- Policy token and em/en dash scan across both new files: 0 hits.
