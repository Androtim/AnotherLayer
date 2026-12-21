# Entry #538: Live Occlusion/Predication, Conservative Rasterization, LogicOp, VRS, and Packed/HDR Format GPU E2E

Date: 2026-12-21
Branch: `entry538-rhi-occlusion-predication-vrs-conserv-and-packed-formats-gpu-e2e` (base `763bd90`)

## Summary

Added a new live GPU E2E suite (`crates/al-rhi/tests/entry538_predication_conserv_vrs_and_packed_formats_gpu_e2e.rs`) covering three end-to-end `al-rhi` execution paths across both NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`, `0x10005:0x0000`), and fixed one real production bug exposed in `encode_dxgi_clear_texel` for partial-box clears on `DXGI_FORMAT_R11G11B10_FLOAT` (`26`).

1. Occlusion queries (`D3D12_QUERY_TYPE_OCCLUSION`), `PipelineStatistics` queries, and GPU-driven `SetPredication` (`EQUAL_ZERO` and `NOT_EQUAL_ZERO`) on a `64x64 RGBA8_UNORM` + `D32_FLOAT` target with a near depth occluder (`z = 0.2`), an occluded quad (`z = 0.8` -> `0` passing samples), and a visible `24x24` quad (`z = 0.5` -> `576` passing samples).
2. Conservative rasterization (`OVERESTIMATE` vs standard on a thin sub-pixel sliver), color `LogicOp` (`XOR`, `OR`, `INVERT` on `RGBA8_UNORM` plus bitwise `XOR` on `R32_UINT`), and Variable Rate Shading (`RSSetShadingRate` `1x1` vs `2x2` verified by both uniform `2x2` pixel blocks and `ps_invocations`).
3. Six high-precision and packed formats (`R16G16B16A16_SNORM`, `R16G16B16A16_UNORM`, `R10G10B10A2_UNORM`, `R11G11B10_FLOAT`, `R16_FLOAT`, `R32_SINT`) across upload, `cs_6_6` `.Load`, `ps_6_6` render-target output, `ClearRtv`, full and partial-box `ClearTextureRegion`, and readback verification.

All 3 tests passed on both adapters with zero memory leaks on teardown.

## What Changed

### Production Fix (`crates/al-rhi/src/d3d12_vk_exec/ffi.rs`)
- **Root cause**: `record_clear_texture_region` uses `vkCmdClearColorImage` only when clearing the full subresource (`dst_box: None`), and routes partial sub-box clears (`dst_box: Some(...)`) through a staging copy populated by `encode_dxgi_clear_texel`. That function had no match arm for `DXGI_FORMAT_R11G11B10_FLOAT` (`26`), so partial clears fell through to the default `unorm8` arm and wrote clamped 8-bit bytes (`0xFFFFFFFF` = NaN for `>= 1.0` HDR inputs) instead of packed unsigned 11/11/10 float bits.
- **Fix**: Added `f32_to_ufloat(val: f32, mant_bits: u32) -> u32` (handling negative-to-zero clamping, subnormals, round-to-nearest-even, overflow-to-infinity, and NaN without spilling across packed channels) and added the `26 =>` arm in `encode_dxgi_clear_texel` packing `r | (g << 11) | (b << 22)`.
- **Unit test**: Extended `clear_texel_encodes_snorm_sint_and_uint_formats_accurately` in `crates/al-rhi/src/d3d12_vk_exec/ffi.rs` to verify exact `R11G11B10_FLOAT` encoding for HDR values (`2.5`, `5.0`, `9.0`) as well as negative clamping and `+Inf`.

### New Live GPU E2E Suite (`crates/al-rhi/tests/entry538_predication_conserv_vrs_and_packed_formats_gpu_e2e.rs`)
- **`entry538_occlusion_query_predication_and_pipeline_stats_gpu_e2e`**:
  - Draws a gray occluder (`z = 0.2`) across `[0..32, 0..32]`, runs occlusion query 0 on a red quad (`z = 0.8`) behind it (`0` passing samples), and runs occlusion query 1 plus a `PipelineStatistics` query on a visible green `24x24` quad (`z = 0.5`).
  - Resolves occlusion queries directly into a device-local buffer (`PRED_BUF`) in the same command batch and drives four predicated quads directly from those GPU-resolved query results (`EQUAL_ZERO` on `0` -> skip, `EQUAL_ZERO` on `576` -> draw cyan, `NOT_EQUAL_ZERO` on `576` -> skip, `NOT_EQUAL_ZERO` on `0` -> draw yellow), followed by disabling predication (`buffer_res_id = 0`) and drawing a blue sentinel quad.
  - Verifies exact query counts (`q0=0`, `q1=576`), exact pipeline statistics (`ia_verts=6`, `ia_prims=2`, `vs=6`, `c_inv=2`, `c_prims=2`, `ps=576`), exact pixel colors, and zero leaks on teardown.
- **`entry538_conserv_rast_logic_op_and_vrs_live_gpu_e2e`**:
  - **Conservative Rasterization**: draws a sub-pixel horizontal sliver (`y in [10.05, 10.25]`, `x in [8.0, 56.0]`) missing all pixel centers. Standard rasterization hits `0` pixels; `OVERESTIMATE` hits `50` pixels on RTX 4060 Ti while leaving distant rows untouched. Cleanly skips when `VK_EXT_conservative_rasterization` is unavailable (Lavapipe).
  - **Color LogicOp**: verifies exact bitwise `XOR`, `OR`, and `INVERT` on `RGBA8_UNORM` plus exact `XOR` on `R32_UINT` (`0xDEADBEEF ^ 0x00FF00FF = 0xDE52BE10`) on both RTX 4060 Ti and Lavapipe.
  - **Variable Rate Shading (VRS)**: draws a single fullscreen triangle (avoiding the 2-triangle diagonal seam that invokes coarse `2x2` blocks twice along the diagonal, which produced `1056 = 1024 + 32` invocations during initial authoring) at `1x1` and `2x2` shading rates. On RTX 4060 Ti, verifies distinct adjacent pixels at `1x1` (`ps_1x1=4096`) and `1024/1024` uniform `2x2` pixel blocks at `2x2` (`ps_2x2=1024`). Cleanly skips when `2x2` fragment shading rate is unavailable (Lavapipe).
  - Verifies zero leaks on teardown on both adapters.
- **`entry538_packed_hdr_and_snorm_unorm16_formats_gpu_e2e`**:
  - Exercises `R16G16B16A16_SNORM`, `R16G16B16A16_UNORM`, `R10G10B10A2_UNORM`, `R11G11B10_FLOAT`, `R16_FLOAT`, and `R32_SINT` with non-tight 256-byte row pitches across upload, `cs_6_6` `.Load`, `ps_6_6` render-target output, and buffer readback.
  - Covers negative SNORM/SINT values (`-32767`, `-32768`, `-1234567`, `-42001`, `i32::MIN + 7`), HDR `>1.0` floats (`2.0`, `4.5`, `8.0`, `16.0`, `32.0`, `100.0`, `1.5`, `6.25`, `12.0`, `3.25`, `5.5`), negative `R16_FLOAT` (`-1.5`, `-2.25`), and 10-bit RGB + exact 2-bit alpha (`0, 1, 2, 3`) in `R10G10B10A2_UNORM`.
  - Also verifies `ClearRtv`, full `ClearTextureRegion`, and partial-box `ClearTextureRegion` (`dst_box: Some([1, 1, 0, 4, 4, 1])`) on `R11G11B10_FLOAT` for HDR values (`[2.5, 5.0, 9.0]` outside box, `[4.0, 8.5, 16.0]` inside box).
  - Asserts `tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, and `pending_slab_retires == 0` on teardown.

## Verification

### Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`)
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --lib clear_texel -j 2`: **1 passed, 0 failed** (`clear_texel_encodes_snorm_sint_and_uint_formats_accurately`).
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`29.08s`, zero warnings).
- `entry538_predication_conserv_vrs_and_packed_formats_gpu_e2e`: **3 passed, 0 failed** (`0.76s`).
  - `conserv_rast`: `std_hits=0 overestimate_hits=50`.
  - `logic_op`: `RGBA8_UNORM (XOR/OR/INVERT) + R32_UINT XOR (0xde52be10) exact`.
  - `vrs`: `ps_1x1=4096 ps_2x2=1024 uniform_2x2_blocks=1024/1024`.
  - `occlusion_predication_stats`: `q0=0 q1=576 cond_render=true pipe_stats=true`, `ia_verts=6 ia_prims=2 vs=6 c_inv=2 c_prims=2 ps=576`.
  - `packed_hdr_formats`: all 6 formats + `R11G11B10_FLOAT` `ClearRtv` + full and partial-box `ClearTextureRegion` exact.

### WSL (`rustc 1.100.1`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`)
- `cargo fmt -p al-rhi -- --check`: passed (`FMT_OK`).
- `cargo check -p al-hle -j 2`: passed (`51.28s`, `HLE_OK`, 100% public API backwards compatibility).
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`50.94s`, `CLIPPY_OK`, zero warnings).
- `entry538_predication_conserv_vrs_and_packed_formats_gpu_e2e`: **3 passed, 0 failed** (`0.19s`).
  - `conserv_rast`: skipped cleanly (adapter lacks `VK_EXT_conservative_rasterization`).
  - `logic_op`: `RGBA8_UNORM (XOR/OR/INVERT) + R32_UINT XOR (0xde52be10) exact`.
  - `vrs`: skipped cleanly (adapter lacks `2x2` fragment shading rate; `fsr=false max=1x1`).
  - `occlusion_predication_stats`: `q0=0 q1=576 cond_render=true pipe_stats=true`, `ia_verts=6 ia_prims=2 vs=6 c_inv=2 c_prims=2 ps=576`.
  - `packed_hdr_formats`: all 6 formats + `R11G11B10_FLOAT` `ClearRtv` + full and partial-box `ClearTextureRegion` exact.

## Scope

Only `crates/al-rhi/src/d3d12_vk_exec/ffi.rs`, `crates/al-rhi/tests/entry538_predication_conserv_vrs_and_packed_formats_gpu_e2e.rs`, and `docs/devlog/entries/0538_rhi_predication_conserv_vrs_and_packed_formats_gpu_e2e.md` were modified or added. `crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched, with zero external crates added.
