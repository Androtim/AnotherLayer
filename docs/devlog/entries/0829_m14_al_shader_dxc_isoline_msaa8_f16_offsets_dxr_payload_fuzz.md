# Entry #829: M14 `al-shader` Real Microsoft DXC SM6.6/SM6.7 Audit (16-Bit/64-Bit Math & Casts, `groupshared` Prefix Scan & Atomic Histogram, MSAA8 + `Texture2DMSArray`, Isoline Tessellation, GS `SV_ClipDistance`/`SV_CullDistance`/`SV_PrimitiveID`, Extreme Texel Offsets + `CheckAccessFullyMapped`, DXR 1.1 Multi-Payload Library & 1,000-Case Fuzzer)

**Date:** 2026-12-24
**Branch:** `entry829-m14-al-shader-dxc-isoline-msaa8-f16-offsets-dxr-payload-fuzz`
**Milestone:** M14 (10 real Microsoft DXC SM6.6/SM6.7 fixtures, real `spirv-val` bug fix for signed 16-bit `OpConstant` sign extension, internal `validate_spirv` sub-32-bit literal bit hardening, cache and emission determinism checks, and a 1,000-case deterministic fuzzer)

## Summary

1. **10 Real Microsoft DXC SM6.6/SM6.7 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry829/*.dxil`):**
   - Compiled 10 compact HLSL shaders (2.8 KB to 5.8 KB each) with official Microsoft `dxc.exe` (`-O3 -Qstrip_debug -Qstrip_reflect`):
     - `cs_6_6_f16_i64_math_casts.dxil` (`-enable-16bit-types`): `float16_t`, `int16_t`, and `uint16_t` math and bitcasts (`mad`, `clamp`, `lerp`, `smoothstep`, `asfloat16`, `asuint16`) plus `int64_t` and `uint64_t` shifts and comparisons.
     - `cs_6_6_groupshared_scan_hist.dxil`: `groupshared` parallel prefix scan with `GroupMemoryBarrierWithGroupSync` inside a loop and atomic histogram (`InterlockedAdd`, `InterlockedExchange`, `InterlockedCompareExchange`).
     - `ps_6_6_msaa8_msarray_cov.dxil`: `Texture2DMS<float4, 8>` and `Texture2DMSArray<uint4, 4>` `GetDimensions` and `Load(coord, sampleIdx)`, reading `SV_SampleIndex` and `SV_Coverage`, and writing `SV_Coverage`.
     - `hs_6_6_isoline_tess.dxil` and `ds_6_6_isoline_tess.dxil`: Isoline tessellation (`[domain("isoline")]`, `[partitioning("integer")]`, `[outputtopology("line")]`) with a patch-constant function reading `InputPatch` control points.
     - `gs_6_6_tri_clip_cull_primid.dxil` and `gs_6_6_line_clip_cull_primid.dxil`: Geometry shaders (`TriangleStream` and `LineStream`) emitting `SV_PrimitiveID`, `SV_ClipDistance[2]`, and `SV_CullDistance[2]`.
     - `ps_6_6_extreme_offsets_checkaccess.dxil` and `ps_6_7_offsets_samplecmplevel.dxil`: Extreme constant integer texel offsets (`int2(-8, 7)`, `int2(7, -8)`, `int3(-8, 0, 7)`) across `Texture2D`, `Texture2DArray`, and `Texture3D` `SampleLevel`, `SampleBias`, `SampleGrad`, `GatherRed`, and SM6.7 `SampleCmpLevel` paired with `CheckAccessFullyMapped`.
     - `lib_6_6_dxr_multi_payload.dxil`: DXR 1.1 multi-payload library with `RayGenMain` tracing two distinct payload structs (`PrimaryPayload`, `ShadowPayload`), `MissPrimary`, `MissShadow`, `ClosestHitPrimary` (`WorldRayOrigin`, `WorldRayDirection`, `RayTMin`, `RayTCurrent`, `HitKind`, `CallShader`), `AnyHitShadow` (`IgnoreHit`, `AcceptHitAndEndSearch`), and `CallableTint`.

2. **Real SPIR-V Lowering Bug Fixed & Validator Hardened:**
   - **Fixed signed 16-bit `OpConstant` sign-extension in `crates/al-shader/src/dxil.rs` (`const_i16_global`):** `spirv-val` rejected `cs_6_6_f16_i64_math_casts.dxil` because negative `int16_t` constants (such as `int16_t(-100)`) were zero-extended (`0x0000_FF9C`) instead of sign-extended (`0xFFFF_FF9C`) in `OpConstant` for `OpTypeInt 16 1`. Updated `const_i16_global` to emit `i32::from(bits as i16) as u32`.
   - **Hardened `validate_spirv` in `crates/al-shader/src/spirv.rs`:** Added high-order literal bit validation for `< 32`-bit scalar `OpConstant` and `OpSpecConstant` instructions (requiring sign-extension for signed integers and zero-extension for unsigned integers and 16-bit floats), backed by a direct regression test (`entry829_validator_rejects_bad_sub32_constant_high_bits`).

3. **Determinism, Cache Round-Trip, External `spirv-val`, and 1,000-Case Fuzzer (`crates/al-shader/tests/entry829_dxc_isoline_msaa8_f16_offsets_dxr_payload_fuzz.rs`):**
   - Verified bit-identical deterministic SPIR-V emission across repeated `lower_dxbc_to_spirv`, `compile_dxil_library_entry_to_spirv`, and `optimize_spirv_with_stats` runs for all 10 fixtures (30 generated SPIR-V modules across 9 standalone shaders and 6 DXR library entries, pre-opt and post-opt).
   - Verified `LocalShaderCache::load_or_compile_bytes` miss-to-hit round-trip determinism and Wave32 vs Wave64 key separation.
   - Added `entry829_fuzz_1000_dxil_spv_opt_validator` running 750 deterministic DXIL mutations across all 10 fixtures (including DXR library inspection/lowering) and 250 direct SPIR-V mutations through reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics.

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.3`):** PASS on all 30 generated SPIR-V modules (9 standalone fixtures + 6 DXR library entries, pre-opt and post-opt).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry829_dxc_isoline_msaa8_f16_offsets_dxr_payload_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry826_dxc_matpack_rov_stencil_linemesh_rq_fuzz --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry829_dxc_isoline_msaa8_f16_offsets_dxr_payload_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry826_dxc_matpack_rov_stencil_linemesh_rq_fuzz -j 4 -- --nocapture`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --test entry829_dxc_isoline_msaa8_f16_offsets_dxr_payload_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry829_dxc_isoline_msaa8_f16_offsets_dxr_payload_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz -j 2 -- --nocapture`: PASS.
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-829`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-829`: PASS.
