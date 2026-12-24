# Entry #791: M14 `al-shader` Real DXC SM6.6 Mesh/Bindless/FP16/64-bit/Tess/CFG Audit & 1,000-Case DXIL Bitcode Fuzzer

**Date:** 2026-12-24
**Branch:** `entry791-m14-al-shader-dxc-mesh-bindless-fp16-cfg-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6 shaders covering Amplification + Mesh shaders with structured payloads, triangles & lines output, per-vertex & per-primitive outputs including `SV_CullPrimitive`/`SV_RenderTargetArrayIndex`/`SV_ViewportArrayIndex`/`SV_ShadingRate`; SM6.6 `ResourceDescriptorHeap` + `SamplerDescriptorHeap` bindless indexing across `Texture2D`/`Texture2DArray`/`TextureCube`/`RWTexture2D`/`ByteAddressBuffer`/`StructuredBuffer`; native 16-bit `float16_t`/`uint16_t`/`int16_t` compute and pixel shaders; 64-bit integer, `double` precision, and SM6.6 64-bit UAV atomics across `RWByteAddressBuffer`/`RWStructuredBuffer<uint64_t>`/`RWTexture2D<uint64_t>`; instanced Geometry Shader with `RestartStrip`; Isoline Hull+Domain tessellation; complex structured CFG with nested switch fallthrough, multi-level loops, early return, and nested `discard`; and a 1,000-case deterministic DXIL bitcode decoder fuzzer)

## Summary

1. **Real Microsoft DXC SM6.6 Fixture Matrix + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 10 real HLSL SM6.6 shaders with official Microsoft `dxc.exe` (`dxcompiler.dll 1.6.2104.52`, Windows SDK `10.0.22000.0`) into binary `.dxil` fixtures (5.3 to 7.5 KiB each) under `crates/al-shader/tests/fixtures/entry791/`. Translated all 10 modules through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted module, and validated all 20 SPIR-V binaries (10 raw + 10 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`. Inspected the disassembled SPIR-V (`spirv-dis.exe`) across all 10 fixtures to confirm expected capabilities, execution models/modes, builtins, `NonUniform` decorations, 16-bit/64-bit ops, `OpSwitch`/`OpLoopMerge`/`OpKill` CFG lowering, and 64-bit UAV/image atomics with zero validator failures.

2. **Deterministic 1,000-Case DXIL Bitcode Decoder Fuzz Harness:** Added `entry791_fuzz_1000_dxil_bitcode_decoder` in `crates/al-shader/tests/entry791_dxc_mesh_bindless_fp16_cfg_fuzz.rs`, targeting the DXIL bitstream reader, type table, constants, metadata, and function-body decoder across 1,000 mutated real SM6.6 DXIL containers (single-bit flips, 32-bit word/VBR6 corruptions, region-targeted overwrites in type/function/metadata sections, zero/0xFF floods, aligned truncations, synthetic valid-header hostile bitstreams with repeated `ENTER_SUBBLOCK` and VBR continuation floods, and `DxilProgramHeader` mutations). Exercised `parse_dxbc_container`, `lower_dxbc_to_spirv`, `lower_dxil_container_to_spirv`, `extract_dxil_spirv_bindings_and_wg`, `inspect_dxil_library_entries`, and `validate_spirv` with zero panics and bounded allocations (`dxbc_ok=858`, `lower_ok=69`, `lower_err=789`, `bindings_ok=75`).

## New Real DXC Fixtures & Integration Tests

Added 10 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry791/` and 5 integration + fuzz tests in `crates/al-shader/tests/entry791_dxc_mesh_bindless_fp16_cfg_fuzz.rs`:

- `as_6_6_mesh_payload.dxil` (`as_6_6`): Amplification shader with `groupshared` structured `MeshPayload`, wave compaction (`WavePrefixCountBits`, `WaveActiveCountBits`), and `DispatchMesh`.
- `ms_6_6_tri_perprim_vrs.dxil` (`ms_6_6`): Triangle mesh shader receiving `in payload MeshPayload`, calling `SetMeshOutputCounts`, writing per-vertex (`SV_Position`, UV, normal) and per-primitive (`SV_CullPrimitive`, `SV_RenderTargetArrayIndex`, `SV_ViewportArrayIndex`, `SV_ShadingRate`, `COLOR0`) outputs.
- `ms_6_6_lines_perprim.dxil` (`ms_6_6`): Line mesh shader (`[outputtopology("line")]`) with `SetMeshOutputCounts`, `out indices uint2`, and per-primitive `SV_CullPrimitive`/`SV_RenderTargetArrayIndex`/`SV_ViewportArrayIndex`.
- `ps_6_6_bindless_heaps.dxil` (`ps_6_6`): SM6.6 `ResourceDescriptorHeap[NonUniformResourceIndex(...)]` + `SamplerDescriptorHeap[NonUniformResourceIndex(...)]` indexing `Texture2D`, `Texture2DArray`, `TextureCube`, `ByteAddressBuffer`, and `StructuredBuffer`.
- `cs_6_6_bindless_fp16_rw.dxil` (`cs_6_6 -enable-16bit-types`): SM6.6 bindless heaps across `Texture2D`, `Texture2DArray`, `TextureCube`, `RWTexture2D`, `ByteAddressBuffer`, `StructuredBuffer`, and `RWStructuredBuffer` with native `float16_t4`/`uint16_t`/`int16_t` arithmetic, mixed FP16/FP32 ops, nested `switch` with fallthrough, multi-level loops with `break`/`continue`, and early `return`.
- `ps_6_6_fp16_cfg_discard.dxil` (`ps_6_6 -enable-16bit-types`): Native 16-bit `float16_t4`/`uint16_t`/`int16_t` structured buffer loads and mixed FP16/FP32 math combined with nested `switch` fallthrough, multi-level loops with `break`/`continue`, early `return`, and `discard` inside nested branches.
- `cs_6_6_i64_f64_atomic64.dxil` (`cs_6_6`): 64-bit integer arithmetic/shifts/comparisons, `double` precision math (`fma`, division, casts), and all 8 SM6.6 64-bit UAV atomics across `RWByteAddressBuffer`, `RWStructuredBuffer<uint64_t>`, and `RWTexture2D<uint64_t>`.
- `gs_6_6_instanced_restart.dxil` (`gs_6_6`): Instanced Geometry Shader (`[instance(4)]`, `SV_GSInstanceID`, `SV_RenderTargetArrayIndex`, `SV_ViewportArrayIndex`) emitting multiple strips with `TriangleStream::RestartStrip`.
- `hs_6_6_isoline_tess.dxil` (`hs_6_6`): Isoline Hull Shader (`[domain("isoline")]`, `[partitioning("fractional_odd")]`, `[outputtopology("line")]`, `[outputcontrolpoints(4)]`).
- `ds_6_6_isoline_tess.dxil` (`ds_6_6`): Matching Isoline Domain Shader evaluating a cubic Bezier curve over `SV_DomainLocation`.

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 20 SPIR-V modules (10 raw + 10 post-opt) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry791_dxc_mesh_bindless_fp16_cfg_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry791_dxc_mesh_bindless_fp16_cfg_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry787_dxc_cmp_bary_gshared_spvopt_fuzz -j 2 -- --nocapture`: PASS (5/5 + 10/10 + 7/7, including 1,000/1,000 DXIL bitcode decoder fuzz cases with 0 panics).
  - `cargo test -p al-shader --lib -j 2`: PASS (293/293).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --test entry791_dxc_mesh_bindless_fp16_cfg_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry791_dxc_mesh_bindless_fp16_cfg_fuzz -j 2 -- --nocapture`: PASS (5/5).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-791`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-791`: PASS.
