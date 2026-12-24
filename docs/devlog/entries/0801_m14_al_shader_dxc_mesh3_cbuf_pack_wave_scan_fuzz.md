# Entry #801: M14 `al-shader` Real DXC SM6.6 3-Stage Mesh Pipeline, 64-Bit Integer/Bitwise Fixes, `ConstantBuffer<T>`/`packoffset` Matrix Stress, Wave Prefix-Sum Scan & 1,000-Case RDNA2/SPIR-V/`spv_opt` Fuzzer

**Date:** 2026-12-24
**Branch:** `entry801-m14-al-shader-dxc-mesh3-cbuf-pack-wave-scan-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6 shader audit covering a full 3-stage `AS->MS->PS` Mesh Pipeline with structured payload and per-vertex/per-primitive outputs, 64-bit integer and bitwise edge-case suite in `cs_6_6` & `ps_6_6`, complex `ConstantBuffer<Struct>` and `cbuffer` `packoffset` with mixed `row_major`/`column_major` non-square matrices and nested struct arrays across `vs_6_6`/`ps_6_6`/`cs_6_6`, wave-level parallel prefix-sum & ballot compaction with groupshared cross-wave reduction, complex pixel shader control flow with `discard` inside nested loops + `ddx_fine`/`ddy_fine` across branches + MSAA + dual-source outputs + `SV_Depth`, and a 1,000-case deterministic RDNA2/SPIR-V/`spv_opt` fuzzer)

## Summary

1. **Real Microsoft DXC SM6.6 10-Fixture Matrix + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 10 real HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`) into binary `.dxil` fixtures (4.5 to 7.6 KiB each) under `crates/al-shader/tests/fixtures/entry801/`. Lowered all 10 modules through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted module, and validated all 20 SPIR-V binaries (10 raw + 10 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

2. **Fixed Silent 64-Bit Truncation in DXIL Integer Min/Max/Div/Mad and Bitwise Intrinsics (`crates/al-shader/src/dxil.rs`):** Auditing the 64-bit integer & bitwise fixtures (`cs_6_6_i64_bitwise.dxil` and `ps_6_6_i64_bitwise.dxil`) uncovered silent 32-bit truncation bugs where DXIL 64-bit operations were narrowed to `i32`/`u32` and widened back:
   - **`DXOP_IMIN` / `DXOP_IMAX` / `DXOP_UMIN` / `DXOP_UMAX` / `DXOP_UDIV` / `DXOP_IMAD` / `DXOP_UMAD`:** Updated all seven opcodes to match the target integer bit width (64-bit `i64`/`u64`, 16-bit `i16`/`u16`, or 32-bit `i32`/`u32`) instead of hardcoding 32-bit, eliminating both truncation and signed/unsigned extension mismatches.
   - **`DXOP_BFREV` (`reversebits` on 64-bit):** Added 64-bit split-and-swap lowering (`(u64(OpBitReverse(lo32)) << 32) | u64(OpBitReverse(hi32))`).
   - **`DXOP_COUNTBITS` (`countbits` on 64-bit):** Added 64-bit split lowering (`OpBitCount(lo32) + OpBitCount(hi32)`), preserving the `i32` DXIL return type without losing upper-half bits.
   - **`DXOP_FIRSTBIT_LO` / `DXOP_FIRSTBIT_HI` / `DXOP_FIRSTBIT_SHI` (`firstbitlow` / `firstbithigh` on 64-bit unsigned & signed):** Added full 64-bit lowering using `GLSL.std.450` `FindILsb` and `FindUMsb` across `(hi32, lo32)` (with arithmetic sign-mask XOR normalization for `DXOP_FIRSTBIT_SHI`), matching DXIL bit-numbering and `-1` edge cases for `0` and `-1`.

3. **Verified Full 3-Stage Mesh Pipeline (`AS->MS->PS`), `ConstantBuffer<T>`/`packoffset` Matrices, Wave Prefix-Sum Scan, and PS Control Flow / MSAA / Dual-Source Outputs:**
   - Confirmed `as_6_6_mesh3.dxil` -> `ms_6_6_mesh3.dxil` -> `ps_6_6_mesh3.dxil` lower cleanly with `TaskPayloadWorkgroupEXT`, `OpEmitMeshTasksEXT`, `OpSetMeshOutputsEXT`, `BuiltIn CullPrimitiveEXT` + `PerPrimitiveEXT`, `BuiltIn PrimitiveShadingRateKHR` / `ShadingRateKHR`, `BuiltIn Layer`, and matching cross-stage I/O locations and resource bindings.
   - Confirmed `vs_6_6_cbuf_pack_matrices.dxil`, `ps_6_6_cbuf_pack_matrices.dxil`, and `cs_6_6_cbuf_pack_matrices.dxil` lower `ConstantBuffer<Struct>`, `cbuffer` `packoffset`, mixed `row_major`/`column_major` non-square matrices (`float3x4`, `float4x3`, `float2x3`, `float3x2`), and nested struct arrays cleanly with matching VS->PS locations and CBV bindings.
   - Confirmed `cs_6_6_wave_prefix_scan.dxil` lowers `WaveActiveAllTrue`, `WaveActiveAnyTrue`, `WaveActiveBallot`, `WavePrefixCountBits`, `WavePrefixSum`, `WaveActiveSum`, and groupshared cross-wave reduction with `OpControlBarrier`.
   - Confirmed `ps_6_6_cf_msaa_dualsrc.dxil` lowers `discard` inside nested loops (`OpDemoteToHelperInvocation`), `ddx_fine`/`ddy_fine` across branches, `Texture2DMS::Load` + `BuiltIn SampleId`, dual-source outputs (`Location 0` + `Location 1`), and `BuiltIn FragDepth` (`DepthReplacing`).

4. **Deterministic 1,000-Case RDNA2 / SPIR-V / `spv_opt` / Validator Fuzzer:** Added `entry801_fuzz_1000_rdna2_spirv_spv_opt_validator` in `crates/al-shader/tests/entry801_dxc_mesh3_cbuf_pack_wave_scan_fuzz.rs`, running 750 mutated RDNA2 machine-word programs across `Rdna2Decoder::decode`, `compile_rdna2_to_spirv` (both `Wave32` and `Wave64`), `optimize_spirv_with_stats`, and `validate_spirv`, plus 250 direct SPIR-V word-stream mutations into `validate_spirv` and `optimize_spirv_with_stats` with zero panics and bounded memory (`decode_ok=663`, `compile_ok=158`, `compile_err=592`, `opt_ok=408`, `val_ok=405`, `spv_mut_cases=250`).

## New Real DXC Fixtures & Integration Tests

Added 10 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry801/` and 6 integration + fuzz tests in `crates/al-shader/tests/entry801_dxc_mesh3_cbuf_pack_wave_scan_fuzz.rs`:

- `as_6_6_mesh3.dxil` (`as_6_6`), `ms_6_6_mesh3.dxil` (`ms_6_6`), `ps_6_6_mesh3.dxil` (`ps_6_6`): 3-stage mesh pipeline with structured payload, wave-compacted meshlet culling, per-vertex outputs (`SV_Position`, `NORMAL0`, `TEXCOORD0`, `COLOR0`), and per-primitive outputs (`SV_CullPrimitive`, `SV_ShadingRate`, `SV_RenderTargetArrayIndex`, `PRIM_MAT0`).
- `cs_6_6_i64_bitwise.dxil` (`cs_6_6`), `ps_6_6_i64_bitwise.dxil` (`ps_6_6`): 64-bit integer (`int64_t`/`uint64_t`) shifts, mul/div/mod, signed vs unsigned min/max/clamp/abs, 32-bit and 64-bit `firstbithigh`/`firstbitlow`/`countbits`/`reversebits`, and bit-field insert/extract patterns.
- `vs_6_6_cbuf_pack_matrices.dxil` (`vs_6_6`), `ps_6_6_cbuf_pack_matrices.dxil` (`ps_6_6`), `cs_6_6_cbuf_pack_matrices.dxil` (`cs_6_6`): `ConstantBuffer<Struct>` + `cbuffer` `packoffset` with mixed `row_major`/`column_major` `float3x4`, `float4x3`, `float2x3`, `float3x2` matrices and nested struct arrays.
- `cs_6_6_wave_prefix_scan.dxil` (`cs_6_6`): `[numthreads(128,1,1)]` parallel prefix-sum & ballot compaction with `WaveActiveAllTrue`, `WaveActiveAnyTrue`, `WaveActiveSum`, `WavePrefixSum`, `WaveActiveBallot`, `WavePrefixCountBits`, and groupshared cross-wave reduction.
- `ps_6_6_cf_msaa_dualsrc.dxil` (`ps_6_6`): `discard` inside nested loops, `ddx_fine`/`ddy_fine` across branches, `Texture2DMS::Load` + `SV_SampleIndex`, dual-source `SV_Target0`/`SV_Target1`, and `SV_Depth`.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 20 SPIR-V modules (10 raw + 10 post-opt) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry801_dxc_mesh3_cbuf_pack_wave_scan_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry801_dxc_mesh3_cbuf_pack_wave_scan_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry800_dxc_sm67_typed_uav_5stage_fuzz -j 2 -- --nocapture`: PASS (6/6 + 10/10 + 6/6, including 1,000/1,000 fuzz cases with 0 panics).
  - `cargo test -p al-shader --lib -j 2`: PASS (294/294).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --test entry801_dxc_mesh3_cbuf_pack_wave_scan_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry801_dxc_mesh3_cbuf_pack_wave_scan_fuzz -j 2 -- --nocapture`: PASS (6/6).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-801`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-801`: PASS.
