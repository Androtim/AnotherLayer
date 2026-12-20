# Entry #431: Live GPU E2E for SampleBias/SampleGrad/LOD, Static Const LUTs, Pre/Post-Opt Parity, Partial DSV Clears, and Secondary Bundles

- Date: 2026-12-20
- Branch: `entry431-rhi-samplegrad-lod-static-lut-switch-depthstencil-gpu-e2e` (base `655e52d`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0431_rhi_samplegrad_lod_static_lut_switch_depthstencil_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Added a 4-test live GPU E2E suite in [entry431_samplegrad_lod_static_lut_switch_depthstencil_gpu_e2e.rs](../../../crates/al-rhi/tests/entry431_samplegrad_lod_static_lut_switch_depthstencil_gpu_e2e.rs) verifying Entry #430 end-to-end plus partial depth/stencil clears, stencil mask/op conformance, and reusable secondary bundle + indirect draw replay across both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**. No `crates/al-rhi` bugs were encountered; two follow-up findings were isolated inside `crates/al-shader` (left untouched per scope).

## Test Coverage

1. `entry431_samplebias_samplegrad_lod_live_gpu_e2e`:
   - Uploads mipmapped RGBA8 textures (distinct color per mip level) for all six texture families (`Texture1D`, `Texture2D`, `Texture2DArray`, `Texture3D`, `TextureCube`, `TextureCubeArray`) plus a 4x4 texel-offset test texture.
   - Verifies `SampleBias`, `SampleGrad` (including optional constant texel offsets and `MinLOD` clamps), `CalculateLevelOfDetail`, and `CalculateLevelOfDetailUnclamped` across `ps_6_6`, `cs_6_6`, `ms_6_5`, and DXR `lib_6_5`.
   - `CalculateLevelOfDetail` and `CalculateLevelOfDetailUnclamped` returned exact values on both adapters (`t1d`/`t2d`/`t2da`/`t3d`: `clamped_lo=0.0000`, `unclamped_lo=-1.0000`, `clamped_hi=1.0000`, `unclamped_hi=1.0000`; `tcube`/`tcubea` 4x scale delta: `+2.0000`, RTX 4060 Ti `-4.3242 -> -2.3242`, Lavapipe `-4.3219 -> -2.3219`).
2. `entry431_static_lut_switch_opt_parity_live_gpu_e2e`:
   - Compiles pure unmodified HLSL shaders (`cs_6_6`, `ps_6_6`, `ms_6_5`, and DXR `lib_6_5`) exercising `static const` struct arrays (nested and flat brace initializers), `static const float3x3` matrix arrays, `switch` fallthrough with negative signed `case` labels and mid-switch `default:`, and nested `break`/`continue` loops.
   - Executes both unoptimized (pre-opt) and `spv_opt`-optimized (post-opt) SPIR-V across 5 runtime parameter sets on the GPU, verifying 100% bit-exact pre-opt vs post-opt parity on all 4 stages and bit-exact CPU reference match on `ms_6_5` and `lib_6_5` (plus `cs_6_6`/`ps_6_6` cross-stage parity and `dyn_idx == 0` reference match).
3. `entry431_clear_dsv_partial_and_stencil_ops_live_gpu_e2e`:
   - Runs full and sub-rect `ClearDsv` plane-isolation tests on both `D24_UNORM_S8_UINT` and `D32_FLOAT_S8X24_UINT`: depth-only clear preserves stencil (`0x42`) while rejecting depth writes; stencil-only clear preserves depth (`0.3`) while updating stencil (`0x77`); split left/right sub-rect clears preserve the opposite plane independently.
   - Verifies stencil `INCREMENT_AND_CLAMP` on pass (x3), depth-fail (x1), and stencil-fail (x1) reaching `5`, then `REPLACE` with `write_mask = 0x0F`, masked `EQUAL` with `read_mask = 0x0F`, rejected `0xAB` with `read_mask = 0xFF`, and exact `0x0B` pass.
4. `entry431_secondary_bundle_rootconst_indirect_multipass_stress_live_gpu_e2e`:
   - Records 3 reusable secondary bundles (including a nested `ExecuteBundle`) mixing PSO switches, changing `InlineConstants` (root constants), `SetScissors`, `SetStencilRef`, `DrawInstanced`, and GPU-written `DrawIndirect`.
   - Replays them inside dynamic rendering alongside inline draws across 8 consecutive frames, verifying pixel-exact colors on all 8 regions and 100% bit-exact frame-0 through frame-7 readback parity.

## Follow-Up Findings (Outside `al-rhi` Scope)

- **`crates/al-shader/src/hlsl/intrinsics.rs` (DXBC `MinLOD`/`clamp` argument dropped)**: On DXBC-lowered SM5 stages (`cs_6_6`, `ps_6_6`), `intrinsics.rs` (lines 5912-5917 for `SampleGrad` and 5976-5981 for `Sample`/`SampleBias`) evaluates the optional `clamp` argument, casts it to float, and immediately frees it without encoding `MinLOD` into SM5/SPIR-V. By contrast, `dx12u_spirv.rs` (`ms_6_5` and DXR `lib_6_5`) enforces `MinLOD` and passed all 9 checks bit-exact on both adapters. In Test 1, `cs_6_6` slots `3, 7, 10, 16, 18, 23` pin the current unclamped behavior so a future `al-shader` fix will immediately highlight them for update.
- **`crates/al-shader/src/hlsl/lower.rs` (dynamic struct/matrix array LUT indexing)**: On `EvalLutSwitch`, `ms_6_5` and DXR `lib_6_5` (`dx12u_spirv.rs`) matched the CPU reference 100% bit-exact across all 5 parameter sets, and `cs_6_6` + `ps_6_6` (`lower.rs`) matched pre-opt vs post-opt and each other 100% bit-exact across all 5 sets, but differed from the CPU reference when `dyn_idx != 0` or `basis_idx != 0` (e.g., `params=[-1, 2, 1, 1]` returned `[15.0, 2.5, 6, 6]` instead of `[16.0, 1.0, 6, 6]` on both RTX 4060 Ti and Lavapipe).

## Verification

- Toolchains: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`) and WSL Ubuntu (`rustc 1.100.1`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `mesh=true`, `rt_pipe=true`):
  - `entry431_`: **4 passed, 0 failed, 0 ignored** (0.97s)
  - `entry428_`: **4 passed, 0 failed, 0 ignored** (0.74s)
  - `entry427_`: **4 passed, 0 failed, 0 ignored** (0.68s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true`, `rt_pipe=true`):
  - `entry431_`: **4 passed, 0 failed, 0 ignored** (0.48s)
  - `entry428_`: **4 passed, 0 failed, 0 ignored** (0.29s)
  - `entry427_`: **4 passed, 0 failed, 0 ignored** (0.40s)
- Scope check: only `crates/al-rhi/tests/entry431_samplegrad_lod_static_lut_switch_depthstencil_gpu_e2e.rs` and `docs/devlog/entries/0431_rhi_samplegrad_lod_static_lut_switch_depthstencil_gpu_e2e.md` added.
