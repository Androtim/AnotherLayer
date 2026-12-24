# Entry #804: M14 `al-shader` Real DXC SM6.6 Typed Texel Buffers, Gather/Offset Sampling, Dynamic Wave/Quad Shuffle, Multi-Stream GS/Quad Tess, Full HLSL Math Lib Audit & 1,000-Case Cache/Link/Interface Fuzzer

**Date:** 2026-12-24
**Branch:** `entry804-m14-al-shader-dxc-texelbuf-gather-math-tess-fuzz`
**Milestone:** M14 (real Microsoft DXC SM6.6 shader audit covering typed texel buffers with atomics in `cs_6_6` & `ps_6_6`, `Texture1D`/`1DArray`/`2DArray`/`CubeArray`/`3D` sampling and offset loads plus `GatherRed`/`Green`/`Blue`/`Alpha` with 4-offset arrays in `ps_6_6` & `cs_6_6`, dynamic-index `WaveReadLaneAt` / `WaveActiveAllEqual` / `WavePrefixProduct` / `QuadReadLaneAt` in `cs_6_6` & `ps_6_6`, multi-primitive `gs_6_6` with `SV_RenderTargetArrayIndex` and `SV_ViewportArrayIndex` on `TriangleStream` & `LineStream`, Quad-domain `hs_6_6` + `ds_6_6` tessellation, complete HLSL geometric and vector math library in `cs_6_6` & `ps_6_6`, and a 1,000-case deterministic cache/reflection/interface/DXIL/SPIR-V/`spv_opt` fuzzer)

## Summary

1. **Real Microsoft DXC SM6.6 11-Fixture Matrix + Khronos `spirv-val` + `spv_opt` Audit:** Authored and compiled 11 real HLSL SM6.6 shaders with official Microsoft `dxc.exe` (Windows SDK `10.0.22000.0`) into binary `.dxil` fixtures (4.4 to 8.6 KiB each) under `crates/al-shader/tests/fixtures/entry804/`. Lowered all 11 modules through `al-shader`, ran `spv_opt` (`optimize_spirv_with_stats`) on each emitted module, and validated all 22 SPIR-V binaries (11 raw + 11 post-opt) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) under both `--target-env vulkan1.3` and `--target-env spv1.6`.

2. **Fixed Typed Texel Buffer (`Buffer<T>` / `RWBuffer<T>`) Over-Wide Load/Store Mask Bug (`crates/al-shader/src/dxil.rs`):** Auditing `cs_6_6_typed_texel_buf.dxil` and `ps_6_6_typed_texel_buf.dxil` uncovered a real memory-corruption bug when lowering DXIL `DXOP_BUFFER_STORE` and `DXOP_BUFFER_LOAD` on narrow typed buffers (`shape == 10`, such as `RWBuffer<int>` or `RWBuffer<uint>` with 1 component per element):
   - DXC emits `dx.op.bufferStore` with `mask = 0xF` (4 components) even for scalar `RWBuffer<int>` (`stride_words = 1`), relying on the resource's typed format to limit how many components are written.
   - Previously, `al-shader` iterated all 4 bits of `mask` (and `load_mask = 0xF` on `DXOP_BUFFER_LOAD`), emitting 4 consecutive 32-bit `OpStore` instructions (`base_word + 0..+3`) and overwriting 3 adjacent elements in `RWBuffer<int>`, as well as reading 3 out-of-bounds words on loads near the end of the buffer.
   - Added `typed_buffer_component_mask(eff_stride_words, elem_bits)` in `crates/al-shader/src/dxil.rs` and clamped both `load_mask` in `DXOP_BUFFER_LOAD` and `mask` in `DXOP_BUFFER_STORE` whenever `is_typed` (`shape == 10`) is true. Verified via disassembly and exact `OpStore` count regression assertions (`cs_6_6_typed_texel_buf` reduced from 8 to 5 `OpStore`s: 1 for `RWBuffer<int>` + 4 for `RWBuffer<float4>`, and `ps_6_6_typed_texel_buf` reduced from 13 to 10 `OpStore`s).

3. **Verified Gather/Offset Sampling, Dynamic Wave/Quad Shuffle, Multi-Primitive GS, Quad Tessellation, and Full HLSL Math Library:**
   - Confirmed `ps_6_6_tex_gather_offset.dxil` and `cs_6_6_tex_gather_offset.dxil` lower `Texture1D`, `Texture1DArray`, `Texture2D`, `Texture2DArray`, `TextureCubeArray`, and `Texture3D` with `SampleLevel`, `SampleBias`, `SampleGrad`, offset `Load`, and 4-offset-array `GatherRed`/`Green`/`Blue`/`Alpha` (`16+` `OpImageGather` calls carrying `ConstOffset` in both PS and CS).
   - Confirmed `cs_6_6_wave_quad_shuffle.dxil` and `ps_6_6_wave_quad_math.dxil` lower dynamic-index `WaveReadLaneAt` (`OpGroupNonUniformShuffle`), `WaveActiveAllEqual` on `float4`/`int2`/`uint` (`OpGroupNonUniformAllEqual`), `WavePrefixProduct` on `float`/`int`/`uint` (`OpGroupNonUniformFMul`/`IMul`), and `QuadReadLaneAt(0..3)` (`OpGroupNonUniformQuadBroadcast`).
   - Confirmed `gs_6_6_tri_rt_vp.dxil` and `gs_6_6_line_rt_vp.dxil` lower `TriangleStream` and `LineStream` with `SV_RenderTargetArrayIndex` (`BuiltIn Layer`), `SV_ViewportArrayIndex` (`BuiltIn ViewportIndex`), `MultiViewport`, `OpEmitVertex`, and `OpEndPrimitive`.
   - Confirmed `hs_6_6_quad_tess.dxil` and `ds_6_6_quad_tess.dxil` lower quad-domain tessellation (`OutputVertices 4`, `Quads`, `TessLevelOuter[4]`, `TessLevelInner[2]`, `TessCoord`, `Patch`) and pass `validate_tessellation_spirv`.
   - Confirmed `cs_6_6_math_lib.dxil` and `ps_6_6_wave_quad_math.dxil` lower all 23 HLSL geometric and vector math intrinsics (`all`, `any`, `select`, `step`, `smoothstep`, `lerp`, `saturate`, `sign`, `frac`, `trunc`, `round`, `floor`, `ceil`, `cross`, `dot`, `reflect`, `refract`, `normalize`, `length`, `distance`, `faceforward`, `dst`, `lit`) cleanly through `GLSL.std.450`.

4. **Deterministic 1,000-Case Cache / Reflection / Interface / DXIL / `spv_opt` Fuzzer:** Added `entry804_fuzz_1000_cache_link_interface_dxil_spvopt` in `crates/al-shader/tests/entry804_dxc_texelbuf_gather_math_tess_fuzz.rs`, exercising `LocalShaderCache` (`ALSC` v2 roundtrip + re-signed/corrupted binary decode + `ALZ1` LZ77 decompression), `PSV0` reflection, `ISG1`/`OSG1`/`PSG1` signature extraction, `RDEF` parsing, and full DXIL -> SPIR-V -> `spv_opt` -> `validate_spirv` across mutated real SM6.6 binaries across 5 shader stages (`Compute`, `Domain`, `Fragment`, `Geometry`, `Hull`) with zero panics and bounded memory (`ok_alsc=24`, `ok_lz=37`, `ok_psv0=75`, `ok_sig=78`, `ok_rdef=160`, `ok_refl=136`, `ok_dxil_lower=130`, `ok_spv_opt=130`).

## New Real DXC Fixtures & Integration Tests

Added 11 real Microsoft `dxc.exe` binary `.dxil` fixtures under `crates/al-shader/tests/fixtures/entry804/` and 7 integration + fuzz tests in `crates/al-shader/tests/entry804_dxc_texelbuf_gather_math_tess_fuzz.rs`:

- `cs_6_6_typed_texel_buf.dxil` (`cs_6_6`), `ps_6_6_typed_texel_buf.dxil` (`ps_6_6`): `Buffer<float4>`, `Buffer<uint4>`, `Buffer<int4>`, `Buffer<unorm float4>`, `Buffer<snorm float4>`, `RWBuffer<uint>`, `RWBuffer<int>`, `RWBuffer<float4>` loads, stores, and `InterlockedAdd`/`Min`/`Max`/`CompareExchange` on `RWBuffer<uint>`.
- `ps_6_6_tex_gather_offset.dxil` (`ps_6_6`), `cs_6_6_tex_gather_offset.dxil` (`cs_6_6`): `Texture1D`, `Texture1DArray`, `Texture2D`, `Texture2DArray`, `TextureCubeArray`, and `Texture3D` with `SampleLevel`, `SampleBias` (PS), `SampleGrad`, `Load` with integer texel offsets, and `GatherRed`/`Green`/`Blue`/`Alpha` with 4-offset arrays.
- `cs_6_6_wave_quad_shuffle.dxil` (`cs_6_6`), `ps_6_6_wave_quad_math.dxil` (`ps_6_6`): dynamic-index `WaveReadLaneAt`, `WaveActiveAllEqual` (`float4`/`int2`/`uint`), `WavePrefixProduct` (`float`/`int`/`uint`), `QuadReadLaneAt(0..3)`, and full HLSL math library in PS.
- `gs_6_6_tri_rt_vp.dxil` (`gs_6_6`), `gs_6_6_line_rt_vp.dxil` (`gs_6_6`): multi-primitive Geometry Shaders with `SV_RenderTargetArrayIndex`, `SV_ViewportArrayIndex`, `TriangleStream`, and `LineStream`.
- `hs_6_6_quad_tess.dxil` (`hs_6_6`), `ds_6_6_quad_tess.dxil` (`ds_6_6`): Quad-domain Hull and Domain shaders with `triangle_ccw`, `SV_TessFactor[4]`, `SV_InsideTessFactor[2]`, and `SV_DomainLocation`.
- `cs_6_6_math_lib.dxil` (`cs_6_6`): complete HLSL geometric and vector math library (`all`, `any`, `select`, `step`, `smoothstep`, `lerp`, `saturate`, `sign`, `frac`, `trunc`, `round`, `floor`, `ceil`, `cross`, `dot`, `reflect`, `refract`, `normalize`, `length`, `distance`, `faceforward`, `dst`, `lit`).

## Verification

- **Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`):** PASS on all 22 SPIR-V modules (11 raw + 11 post-opt) under both `--target-env vulkan1.3` and `--target-env spv1.6` (0 failures).
- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --test entry804_dxc_texelbuf_gather_math_tess_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry804_dxc_texelbuf_gather_math_tess_fuzz --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry801_dxc_mesh3_cbuf_pack_wave_scan_fuzz -j 2 -- --nocapture`: PASS (7/7 + 10/10 + 6/6, including 1,000/1,000 fuzz cases with 0 panics).
  - `cargo test -p al-shader --lib -j 2`: PASS (294/294).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo clippy -p al-shader --test entry804_dxc_texelbuf_gather_math_tess_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry804_dxc_texelbuf_gather_math_tess_fuzz -j 2 -- --nocapture`: PASS (7/7).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-804`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-804`: PASS.
