# Entry #541: `encode_dxgi_clear_texel` Format Audit, Sampler Modes, Shadow PCF, and Partial-Clear Matrix GPU E2E

Date: 2026-12-21
Branch: `entry541-rhi-clear-texel-audit-sampler-modes-and-shadow-pcf-gpu-e2e` (base `2ed9873`)

## Summary

Audited every match arm of `encode_dxgi_clear_texel` in `crates/al-rhi/src/d3d12_vk_exec/ffi.rs` against `dxgi_to_vk_image_format` and `vk_format_texel_bytes`, fixed multiple real partial-box `ClearTextureRegion` encoding bugs (sRGB encoding, BGRX/BGRA channel order, `A8_UNORM`, `R9G9B9E5_SHAREDEXP`, missing typeless arms, and IEEE binary16 rounding/subnormals), and added a new live GPU E2E suite (`crates/al-rhi/tests/entry541_sampler_modes_shadow_pcf_and_clear_audit_gpu_e2e.rs`) verified on both NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`, `0x10005:0x0000`).

All unit tests and all 3 live GPU E2E tests passed on both adapters with zero resource/slab leaks on teardown.

## What Changed

### Production Fixes (`crates/al-rhi/src/d3d12_vk_exec/ffi.rs`)
- **Linear-to-sRGB encoding for partial clears (`DXGI 29, 91, 93`)**: `vkCmdClearColorImage` (used for full subresource clears) treats clear values as linear and converts RGB to sRGB automatically on sRGB formats, whereas `vkCmdCopyBufferToImage` (used for partial-box clears) writes raw bytes verbatim. Previously `R8G8B8A8_UNORM_SRGB` (`29`) and `B8G8R8A8_UNORM_SRGB` (`91`) wrote unencoded linear bytes, and `B8G8R8X8_UNORM_SRGB` (`93`) fell through to linear RGBA bytes. Added `linear_to_srgb_u8` (IEC 61966-2-1 transfer function) on RGB while keeping alpha linear.
- **BGRA/BGRX byte order (`DXGI 88, 90, 92, 93`)**: `B8G8R8X8_UNORM` (`88`), `B8G8R8A8_TYPELESS` (`90`), `B8G8R8X8_TYPELESS` (`92`), and `B8G8R8X8_UNORM_SRGB` (`93`) were missing from the BGRA arms and fell through to RGBA byte order, swapping red and blue on partial clears.
- **`A8_UNORM` (`DXGI 65`)**: Backed by `VK_FORMAT_R8_UNORM` with component swizzle. Previously fell through to 4-byte RGBA encoding instead of writing 1 byte from the alpha channel `f[3]`.
- **`R9G9B9E5_SHAREDEXP` (`DXGI 67`)**: Previously fell through to 4-byte `unorm8`. Added `f32_to_rgb9e5_sharedexp(r, g, b)` matching `VK_FORMAT_E5B9G9R9_UFLOAT_PACK32` (9-bit mantissas, 5-bit shared exponent, bias 15, NaN/negative clamp to `0.0`, overflow clamp to `65408.0`).
- **Missing typeless and depth-view format arms**: Added `1` (`R32G32B32A32_TYPELESS`), `15` (`R32G32_TYPELESS`), `21`/`22`/`47` (32-bit depth-stencil view formats), `27` (`R8G8B8A8_TYPELESS`), `33` (`R16G16_TYPELESS`), `48` (`R8G8_TYPELESS`), `53` (`R16_TYPELESS`), `55` (`D16_UNORM`), and `60` (`R8_TYPELESS`) so every uncompressed format mapped by `dxgi_to_vk_image_format` produces the exact byte width reported by `vk_format_texel_bytes`.
- **IEEE binary16 conversion (`f32_to_f16_bits`)**: Upgraded truncation to round-to-nearest-even with subnormal encoding and overflow clamping so `R16_FLOAT`, `R16G16_FLOAT`, and `R16G16B16A16_FLOAT` partial clears match `vkCmdClearColorImage` accurately.
- **Explicit NaN guards**: Added explicit `is_nan()` guards to `snorm8`, `unorm16`, and `snorm16`.
- **New unit test (`clear_texel_audit_covers_all_supported_uncompressed_dxgi_formats`)**: Verifies byte-length parity against `vk_format_texel_bytes` across all 65 supported uncompressed non-depth DXGI formats and checks exact bit encodings for typeless, sRGB, BGRA/BGRX, `R10G10B10A2_UNORM`/`UINT`, f16 rounding/subnormals, `R8G8_UNORM`, `R8_UNORM`, `A8_UNORM`, `R9G9B9E5_SHAREDEXP`, and NaN/Inf/negative edge cases.

### New Live GPU E2E Suite (`crates/al-rhi/tests/entry541_sampler_modes_shadow_pcf_and_clear_audit_gpu_e2e.rs`)
- **`entry541_sampler_address_border_lod_and_aniso_gpu_e2e`**:
  - Exercises all 5 address modes (`WRAP`, `MIRROR`, `CLAMP`, `BORDER` with transparent black, opaque black, opaque white, and custom RGBA border color `[0.25, 0.75, 0.5, 0.8]`, plus `MIRROR_ONCE`), point vs linear boundary filtering, `min_lod`/`max_lod` clamping in `cs_6_6`, `mip_lod_bias` (`0.0`, `+1.0`, `+2.0`, `-1.0`) in `ps_6_6`, and `16x` anisotropic vs isotropic sampling on a high-aspect UV gradient (`32` texels/px vs `1` texel/px) in `ps_6_6`.
  - Asserts exact sampled values and zero leaks on teardown.
- **`entry541_shadow_map_pcf_comparison_sampler_gpu_e2e`**:
  - Pass 1 clears a `32x32` `D32_FLOAT` shadow map to `1.0` and renders a left-half occluder quad at `z = 0.40`.
  - Pass 2 transitions the shadow map to `PIXEL_SHADER_RESOURCE` and samples via `SamplerComparisonState` (`SampleCmpLevelZero`) with both `LESS` and `GREATER` at lit (`0.25`), shadowed/mid (`0.70`), and exact sub-texel boundary UVs (`u = 15.75, 16.00, 16.25, 16.50 / 32.0`), confirming the continuous bilinear PCF ramp `[0.25, 0.50, 0.75, 1.00]` and zero leaks on teardown.
- **`entry541_partial_clear_texel_format_matrix_gpu_e2e`**:
  - Runs partial-box `ClearTextureRegion` (`dst_box: Some([2, 2, 0, 4, 4, 1])` on `8x8` targets) across 11 DXGI formats: `B8G8R8A8_UNORM`, `B8G8R8X8_UNORM`, `R8G8B8A8_UNORM_SRGB`, `B8G8R8A8_UNORM_SRGB`, `R10G10B10A2_UNORM`, `R16G16B16A16_FLOAT`, `R32G32_FLOAT`, `R8G8_UNORM`, `R8_UNORM`, `A8_UNORM`, and `R9G9B9E5_SHAREDEXP`.
  - Verifies every single texel (`8x8` inside-box cleared values and untouched outside-box values, including full-clear `vkCmdClearColorImage` vs partial-clear agreement on sRGB formats) and asserts zero leaks (`tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, `pending_slab_retires == 0`).

## Verification

### Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`)
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --lib clear_texel -j 2`: **2 passed, 0 failed** (`0.00s`).
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`46.67s`, zero warnings).
- `entry541_sampler_modes_shadow_pcf_and_clear_audit_gpu_e2e`: **3 passed, 0 failed** (`0.85s`).
  - `sampler_modes`: `custom_border=true`, `aniso=true (max=16.0)`, `max_bias=15.0`, `iso=[0.0, 1.0, 0.0, 1.0]`, `aniso=[0.0, 0.0, 1.0, 1.0]`.
  - `shadow_pcf`: `left=[1.0, 0.0, 0.0, 1.0]`, `right=[1.0, 1.0, 0.0, 0.0]`, `pcf=[0.25, 0.50, 0.75, 1.00]`.
  - `clear_matrix`: all 11 formats verified (inside & outside box exact).

### WSL (`rustc 1.100.1`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`)
- `cargo fmt -p al-rhi -- --check`: passed (`FMT_OK`).
- `cargo check -p al-hle -j 2`: passed (`42.33s`, `HLE_OK`, 100% public API backwards compatibility).
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`42.47s`, `CLIPPY_OK`, zero warnings).
- `cargo test -p al-rhi --lib clear_texel -j 2`: **2 passed, 0 failed** (`0.01s`, `UNIT_OK`).
- `entry541_sampler_modes_shadow_pcf_and_clear_audit_gpu_e2e`: **3 passed, 0 failed** (`0.39s`, `E2E_OK`).
  - `sampler_modes`: `custom_border=true`, `aniso=true (max=16.0)`, `max_bias=16.0`, `iso=[0.0, 1.0, 0.0, 1.0]`, `aniso=[0.0, 0.0, 1.0, 1.0]`.
  - `shadow_pcf`: `left=[1.0, 0.0, 0.0, 1.0]`, `right=[1.0, 1.0, 0.0, 0.0]`, `pcf=[0.25, 0.50, 0.75, 1.00]`.
  - `clear_matrix`: all 11 formats verified (inside & outside box exact).

## Scope

Only `crates/al-rhi/src/d3d12_vk_exec/ffi.rs`, `crates/al-rhi/tests/entry541_sampler_modes_shadow_pcf_and_clear_audit_gpu_e2e.rs`, and `docs/devlog/entries/0541_rhi_clear_texel_audit_sampler_modes_and_shadow_pcf_gpu_e2e.md` were modified or added. `crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched, with zero external crates added.
