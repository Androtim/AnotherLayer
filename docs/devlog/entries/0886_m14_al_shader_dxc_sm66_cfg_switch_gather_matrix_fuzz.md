# Entry #886: M14 `al-shader` DXC SM6.6 Conformance Audit (Complex CFG Switch/Fallthrough/Nested-Loops/Early-Return/Phi, `SampleBias`/`SampleCmp`/`GatherRGBA` with Offsets, `TextureCube` `SampleGrad`, Typed Integer Buffers, Matrix Math & Transcendentals, `groupshared` Struct Arrays + Barriers + `InterlockedExchange` & 1,000-Case 1 MiB Stack Fuzzer)

**Date:** 2027-01-01
**Branch:** `entry886-m14-al-shader-dxc-sm66-cfg-switch-gather-matrix-fuzz`
**Milestone:** M14 (12 new real Microsoft DXC SM6.6 fixtures validated pre-opt and post-opt with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` Wave32/Wave64 key separation, RDNA2/RDNA4 Wave64/Wave32 subgroup lowering audit, and a 1,000-case deterministic fuzzer on a tight 1 MiB thread stack)

## Summary

1. **12 New Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry886/*.dxil`):**
   - Compiled 12 compact HLSL SM6.6 shaders (4.5 KB to 6.9 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`), distinct from Entries #846, #852, #860, #866, #874, and #881:
     - `cs_6_6_cfg_switch_fallthrough_phi.dxil`, `cs_6_6_cfg_nested_loop_early_return.dxil`, and `ps_6_6_cfg_switch_loop_early_return_phi.dxil`: Complex structured CFG across compute and pixel stages exercising multi-case `switch` with fallthrough (`OpSwitch`/`OpSelectionMerge`), nested `[loop]` with `break`/`continue` (`OpLoopMerge`), early `return` inside nested loops (`OpReturn`), and multi-predecessor phi merges (`OpPhi`).
     - `ps_6_6_sample_bias_clamp_and_sample_cmp.dxil`, `ps_6_6_gather_rgba_offsets_tex2d.dxil`, `ps_6_6_gather_rgba_offsets_tex2d_array.dxil`, and `ps_6_6_texcube_sample_grad.dxil`: Sampling and gather operations exercising `SampleBias` with LOD clamp (`OpImageSampleImplicitLod` with `Bias` + `MinLod` + `Capability::MinLod`), `SampleCmp` with non-level-zero implicit LOD (`OpImageSampleDrefImplicitLod`), `GatherRed`/`GatherGreen`/`GatherBlue`/`GatherAlpha` with non-zero constant `int2` offsets on `Texture2D` and `Texture2DArray` (`OpImageGather` with `ConstOffset`), and `TextureCube` `SampleGrad` (`OpImageSampleExplicitLod` with `Grad`).
     - `cs_6_6_typed_int_uint_buffers.dxil`, `cs_6_6_matrix_row_col_mul_transpose_det.dxil`, and `ps_6_6_math_sincos_atan2_ldexp_frexp.dxil`: Signed and unsigned typed integer buffers (`Buffer<int4>`, `Buffer<uint4>`, `RWBuffer<int4>` lowered cleanly with `OpAccessChain`/`OpLoad`/`OpStore`, `OpBitwiseAnd`, `OpShiftRightLogical`, `SMax`/`SMin`), `StructuredBuffer<float4x4>` row-major vs column-major `mul()`, `transpose()`, and `determinant()`, plus `sincos()`, `atan2()`, `ldexp()`, and `frexp()` (`Sin`, `Cos`, `Atan`, `Exp2`).
     - `cs_6_6_groupshared_struct_barriers_exchange.dxil` and `cs_6_6_groupshared_reduction_barriers_exchange.dxil`: `groupshared` struct arrays (`Workgroup` storage class) exercising `AllMemoryBarrierWithGroupSync` (`OpControlBarrier`), `DeviceMemoryBarrier` and `GroupMemoryBarrier` (`OpMemoryBarrier`), and `InterlockedExchange` on shared memory (`OpAtomicExchange`) including a loop tree reduction with typed integer buffer I/O.

2. **Conformance, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry886_dxc_sm66_cfg_switch_gather_matrix_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, `LocalShaderCache` Wave32/Wave64 key separation and round-trip, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` across all 12 fixtures (14 DXIL lowerings including Wave32 variants, pre-opt and post-opt, 28 shader validations) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
   - Added `entry886_fuzz_1000_dxil_spv_opt_validator_1mib_stack` executing 750 deterministic DXIL mutations across all 12 fixtures and 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing with zero panics (`dxbc_ok=516, lower_ok=372, opt_ok=372, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 12 DXIL fixtures (14 DXIL lowerings pre-opt and post-opt, 28 shader validations) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `rustfmt --edition 2021 --check crates\al-shader\tests\entry886_dxc_sm66_cfg_switch_gather_matrix_fuzz.rs`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib --test entry886_dxc_sm66_cfg_switch_gather_matrix_fuzz -j 3`: PASS (295 unit + 5 Entry #886 tests).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib --test entry886_dxc_sm66_cfg_switch_gather_matrix_fuzz -j 3`: PASS.
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-886`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-886`: PASS.
