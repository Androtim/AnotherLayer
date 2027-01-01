# Entry #892: M14 `al-shader` DXC SM6.6 Conformance Audit (Multi-View `SV_ViewID` across `vs`/`ps`/`ms`, ROV `RasterizerOrderedTexture2D`/`ByteAddressBuffer`/`StructuredBuffer`, Mesh/Amplification Packed 16/32-bit Payload + `SV_PrimitiveID` + `nointerpolation` Flat Attributes, Mixed 16/32/64-bit Wave Reductions + `f64` Math, Sparse Feedback `CheckAccessFullyMapped`, Khronos `spirv-val` + RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer)

**Date:** 2027-01-01
**Branch:** `entry892-m14-al-shader-dxc-sm66-multiview-rov-mesh-mixed16-fuzz`
**Milestone:** M14 (12 new real Microsoft DXC SM6.6 fixtures validated pre-opt and post-opt with Khronos `spirv-val --target-env vulkan1.2` + internal `validate_spirv`, `spv_opt` fixed-point idempotence, determinism, `LocalShaderCache` Wave32/Wave64 key separation, RDNA2/RDNA4 Wave64/Wave32 subgroup lowering audit, and a 1,000-case deterministic fuzzer on a tight 1 MiB thread stack)

## Summary

1. **12 New Real Microsoft DXC SM6.6 Fixtures Compiled and Audited (`crates/al-shader/tests/fixtures/entry892/*.dxil`):**
   - Compiled 12 compact HLSL SM6.6 shaders (4.1 KB to 6.1 KB each) with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`), distinct from Entries #846, #852, #860, #866, #874, #881, and #886:
     - `vs_6_6_multiview_stereo_transform.dxil`, `ps_6_6_multiview_stereo_reproject.dxil`, and `ms_6_6_multiview_stereo_meshlet.dxil`: Multi-View stereo rendering across vertex, pixel, and mesh stages reading `SV_ViewID` (`Capability::MultiView`, `BuiltIn::ViewIndex`) to select per-eye view-projection matrices, `Texture2DArray` stereo slices, and per-primitive eye outputs (`Decoration::PerPrimitiveEXT`, `OpSetMeshOutputsEXT`).
     - `ps_6_6_rov_oit_tex2d_blend.dxil`, `ps_6_6_rov_histogram_bab.dxil`, and `ps_6_6_rov_oit_structbuf_composite.dxil`: Rasterizer Ordered Views (`RasterizerOrderedTexture2D<float4>`, `RasterizerOrderedByteAddressBuffer`, and `RasterizerOrderedStructuredBuffer<OitNode>` combined with `RasterizerOrderedTexture2D<float4>`) for order-independent transparency (OIT) alpha compositing, deterministic luminance histogramming, and K-buffer insertion-sort compositing (`Capability::FragmentShaderPixelInterlockEXT`, `ExecutionMode::PixelInterlockOrderedEXT`, ordered `OpBeginInvocationInterlockEXT` / `OpEndInvocationInterlockEXT`, and `OpImageRead` / `OpImageWrite`).
     - `as_6_6_packed_payload_cull_dispatch.dxil`, `ms_6_6_packed_payload_primid_flat.dxil`, and `ps_6_6_mesh_primid_flat_shading.dxil`: Mesh and Amplification pipeline (`-enable-16bit-types`) with a packed 16-bit/32-bit payload struct (`uint16_t meshletIds[32]`, `float16_t2 lodScale`, `uint32_t baseInstance`, `uint32_t flags`) in `StorageClass::TaskPayloadWorkgroupEXT`, `WaveActiveCountBits` / `WavePrefixCountBits` frustum culling with `DispatchMesh` (`OpEmitMeshTasksEXT`), per-primitive `SV_PrimitiveID` (`BuiltIn::PrimitiveId`, `Decoration::PerPrimitiveEXT`), and `nointerpolation` flat attributes (`Decoration::Flat`).
     - `cs_6_6_wave_mixed_f16_u16_u64_f64.dxil`, `ps_6_6_wave_mixed_f16_u16_u64_f64.dxil`, and `ps_6_6_sparse_feedback_tex2d_texcube.dxil`: Mixed 16/32/64-bit (`-enable-16bit-types`) wave reductions (`WaveActiveSum`, `WavePrefixProduct`, `WaveActiveMin`, `WaveActiveMax` across `float16_t`, `uint16_t`, and `uint64_t`, emitting `Capability::GroupNonUniformArithmetic`, `Float16`, `Int16`, `Int64`, `Float64`, and `OpGroupNonUniformFAdd`/`IAdd`/`FMul`/`IMul`/`FMin`/`FMax`/`UMin`/`UMax`) plus `double` (`f64`) FMA/clamp math, and `CheckAccessFullyMapped` sparse residency feedback on `Texture2D` (`Sample` with LOD clamp, `Load`) and `TextureCube` (`Sample`, `SampleLevel`) emitting `Capability::SparseResidency`, `OpImageSparseSampleImplicitLod`, `OpImageSparseSampleExplicitLod`, `OpImageSparseFetch`, and `OpImageSparseTexelsResident`.

2. **Conformance, Optimizer Fixed-Point, RDNA2/RDNA4 Audit & 1,000-Case 1 MiB Stack Fuzzer (`crates/al-shader/tests/entry892_dxc_sm66_multiview_rov_mesh_mixed16_fuzz.rs`):**
   - Verified deterministic PSV0 and binding/workgroup reflection, bit-identical SPIR-V emission, `spv_opt` fixed-point idempotence, `LocalShaderCache` Wave32/Wave64 key separation and round-trip, internal `validate_spirv`, and external Khronos `spirv-val --target-env vulkan1.2` across all 12 fixtures (16 DXIL lowerings including Wave32 variants for `ms_6_6`, `ps_6_6` ROV, `as_6_6`, and `cs_6_6`, pre-opt and post-opt, 32 shader validations) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
   - Added `entry892_fuzz_1000_dxil_spv_opt_validator_1mib_stack` executing 750 deterministic DXIL mutations across all 12 fixtures and 250 direct SPIR-V mutations inside an explicit 1 MiB worker thread stack without `RUST_MIN_STACK`, completing in ~2.5s with zero panics (`dxbc_ok=487, lower_ok=370, opt_ok=370, spv_mut_ok=250`).

## Verification

- **Khronos `spirv-val.exe` (`--target-env vulkan1.2`):** PASS on all 12 DXIL fixtures (16 DXIL lowerings pre-opt and post-opt, 32 shader validations) plus 2 RDNA2/RDNA4 IR wave-lowered modules.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `rustfmt --edition 2021 --check crates\al-shader\tests\entry892_dxc_sm66_multiview_rov_mesh_mixed16_fuzz.rs`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib --test entry892_dxc_sm66_multiview_rov_mesh_mixed16_fuzz -j 3`: PASS (295 unit + 5 Entry #892 tests).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib --test entry892_dxc_sm66_multiview_rov_mesh_mixed16_fuzz -j 3`: PASS (295 unit + 5 Entry #892 tests).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-892`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-892`: PASS.
