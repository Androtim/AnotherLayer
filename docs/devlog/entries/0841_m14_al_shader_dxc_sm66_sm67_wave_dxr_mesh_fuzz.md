# Entry #841: M14 `al-shader` DXC SM6.6/SM6.7 Audit (Writable MSAA UAV `TextureStoreSample` + `StorageImageMultisample` Fix, `QuadVote`, `Texture2DMSArray` + `GatherCmp` Offsets, Nested Dynamic CFG Across CS/PS/MS, Packed AS/MS/PS Prim Attributes, DXR 1.1 + Inline `RayQuery` Tri/AABB, Wave64/Wave32 16-bit/64-bit Templated BAB, RDNA2 Wave Audit & 1,000-Case Fuzzer)

**Date:** 2026-12-24
**Branch:** `entry841-m14-al-shader-dxc-sm66-sm67-wave-dxr-mesh-fuzz`
**Milestone:** M14 (12 real Microsoft DXC SM6.6 AAA fixtures covering 17 SPIR-V modules validated pre-opt and post-opt with Khronos `spirv-val` + internal validator, SM6.7 writable MSAA UAV `DXOP_TEXTURE_STORE_SAMPLE` / `StorageImageMultisample` / `OpImageRead` `Sample` operand fixes, `QuadAny`/`QuadAll` + `RWTexture2DMS`/`RWTexture2DMSArray` `spirv-val` verification, RDNA2 Wave64/Wave32 subgroup lowering audit, and a 1,000-case deterministic fuzzer)

## Summary

1. **Fixed SM6.7 Writable MSAA UAV Lowering (`dxil_consts.rs`, `dxil.rs`, `dxil_bindings.rs`, `dxil_interface.rs`, `dxbc_dxil_spec_audit_tests.rs`):**
   - **Added `CAP_STORAGE_IMAGE_MULTISAMPLE = 27`:** `DxilSpirvCtx::get_image_type` previously omitted `Capability StorageImageMultisample` when emitting `OpTypeImage` with `MS = 1, Sampled = 2` (`RWTexture2DMS` shape 3 and `RWTexture2DMSArray` shape 8), which is rejected by Khronos `spirv-val`. Emitted `StorageImageMultisample` whenever `is_uav && ms == 1`.
   - **Fixed `DXOP_TEXTURE_LOAD` on MSAA UAVs:** Added `IMAGE_OPERAND_SAMPLE` with the DXIL sample index (`args[2]`, defaulting to `0` when undef) to both `OpImageRead` and `OpImageSparseRead` when `is_uav && matches!(shape, 3 | 8)`.
   - **Implemented SM6.7 `DXOP_TEXTURE_STORE_SAMPLE = 225` (`dx.op.textureStoreSample`):** Added opcode constant, `infer_dxop_from_name` mapping (ordered before `dx.op.textureStore`), bindless/interface resource tracking, spec audit table entry, and SPIR-V `OpImageWrite` emission with `IMAGE_OPERAND_SAMPLE` (plus sample-0 fallback for `DXOP_TEXTURE_STORE` on MSAA UAV shapes `3 | 8`).
   - Added unit test `entry841_sm67_quad_vote_and_writable_msaa_uav` in `crates/al-shader/src/dxil_wave_rawbuf_tests.rs` exercising SM6.7 `DXOP_QUAD_VOTE` (`QuadAny` + `QuadAll`), `RWTexture2DMS` + `RWTexture2DMSArray` `DXOP_TEXTURE_LOAD`, and `DXOP_TEXTURE_STORE_SAMPLE`, verified pre-opt and post-opt with `validate_spirv`, `spv_opt` fixed-point idempotence, and Khronos `spirv-val --target-env vulkan1.3`.

2. **12 Real Microsoft DXC SM6.6 AAA Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry841/*.dxil`):**
   - Compiled 12 compact HLSL SM6.6 shaders (2.8 KB to 7.2 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`, `-O3 -Qstrip_debug -Qstrip_reflect`, plus `-enable-16bit-types` for packed 16-bit payload/wave fixtures and `-enable-payload-qualifiers` for the DXR 1.1 library):
     - `ps_6_6_msaa_array_gather_cmp_offsets.dxil`: `Texture2DMSArray<float4, 4>` (`Load` with `int2` sample offset, `GetDimensions`, `GetSamplePosition`), `SampleCmp` and `SampleCmpLevelZero` with offsets, `GatherCmpRed`/`Green`/`Blue`/`Alpha` with offsets, and `Texture2DArray` `GatherCmp`.
     - `cs_6_6_nested_cfg_switch_loop_phi.dxil`, `ps_6_6_nested_cfg_switch_discard_phi.dxil`, `ms_6_6_nested_cfg_switch_mesh_emit.dxil`: Complex nested dynamic control flow (`switch` inside dynamic `for`/`while` loops, `break`, `continue`, early `return`, conditional `discard`, `groupshared` sync, and multi-path phi merges) across compute, pixel, and mesh stages.
     - `as_6_6_packed_payload_cull.dxil`, `ms_6_6_packed_payload_prim_attrs.dxil`, `ps_6_6_mesh_prim_attrs_interp.dxil`: Amplification -> Mesh -> Pixel pipeline with rich packed 16-bit/32-bit payload, wave ballot/prefix compaction, `nointerpolation`/`centroid`/`sample` vertex qualifiers, multiple per-primitive attributes (`PerPrimitiveEXT`), `SV_CullPrimitive`, `SV_RenderTargetArrayIndex`, `SV_IsFrontFace`, and `SV_SampleIndex`.
     - `lib_6_6_dxr_traced_callable_report_hit.dxil`: DXR 1.1 library exporting 6 entry points (`RayGen`, `IntersectSphere` with `ReportHit`, `AnyHitAlpha` with `IgnoreHit`/`AcceptHitAndEndSearch`, `ClosestHitProc` with `CallShader`, `MissSky`, and `EvalBrdf` callable).
     - `cs_6_6_rayquery_tri_and_aabb_attrs.dxil` and `ps_6_6_rayquery_inline_shadow_ao.dxil`: Inline `RayQuery` handling both candidate/committed non-opaque triangles and procedural AABBs (`CommitNonOpaqueTriangleHit`, `CommitProceduralPrimitiveHit`, barycentrics, front-face, object/world 3x4 transforms, instance/geometry/primitive IDs) plus dual pixel-stage shadow/AO queries with `Abort()`.
     - `cs_6_6_wave64_f16_i16_i64_bab_templated.dxil` and `cs_6_6_wave32_shuffle_ballot_bab_templated.dxil`: `[WaveSize(64)]` and `[WaveSize(32)]` compute shaders combining prefix/ballot/butterfly XOR shuffle/readlane/bitops on `float16_t`/`uint16_t`/`int16_t`/`uint64_t`/`int64_t` scalars with `ByteAddressBuffer::Load<T>` and `RWByteAddressBuffer::Store<T>`.

3. **Determinism, RDNA2 Wave Audit, Cache & 1,000-Case Fuzzer (`crates/al-shader/tests/entry841_dxc_sm66_sm67_wave_dxr_mesh_fuzz.rs`):**
   - Verified deterministic PSV0/reflection metadata, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, `LocalShaderCache` Wave32/Wave64 key separation and round-trip determinism, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.3` on all 17 SPIR-V modules (11 standalone + 6 DXR exports), both pre-opt and post-opt, plus both `WaveTarget::Wave64` and `WaveTarget::Wave32` on the wave fixtures and RDNA2 IR `lower_wave64_to_wave32` + `structurize_cfg` + `emit_spirv`.
   - Added `entry841_fuzz_1000_dxil_spv_opt_validator` running 750 deterministic DXIL mutations across all 12 fixtures and 250 direct SPIR-V mutations across all 17 lowered modules through `parse_dxbc_container`, PSV0, reflection, lowering, `spv_opt`, and `validate_spirv` with zero panics (`dxbc_ok=508, lower_ok=257, opt_ok=257, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.3`):** PASS on all 17 DXIL-lowered SPIR-V modules (11 standalone + 6 DXR exports, pre-opt and post-opt), Wave64 and Wave32 targets on both wave compute fixtures, RDNA2 IR wave-lowered modules, and the SM6.7 `QuadVote` + writable MSAA UAV (`RWTexture2DMS` / `RWTexture2DMSArray`) unit test.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`, `-j 6`):**
  - `cargo test -p al-shader --lib entry841_sm67_quad_vote_and_writable_msaa_uav`: PASS (1/1).
  - `cargo test -p al-shader --lib spec_audit`: PASS (18/18).
  - `cargo test -p al-shader --test entry841_dxc_sm66_sm67_wave_dxr_mesh_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc`: PASS (6/6 + 6/6 + 10/10).
  - `cargo clippy -p al-shader --all-targets -j 6 -- -D warnings`: PASS.
- **WSL Linux (`/home/androtim/al-cache/target-wsl-slot1`, `-j 6`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 6 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib entry841_sm67_quad_vote_and_writable_msaa_uav`: PASS.
  - `cargo test -p al-shader --test entry841_dxc_sm66_sm67_wave_dxr_mesh_fuzz --test entry471_validator_composite_bitfield_dxil_f16_mat_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc`: PASS.
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-841`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-841`: PASS.
