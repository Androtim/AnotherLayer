# Entry #469: Live RTX 4060 Ti + WSL Lavapipe E2E for 16-Bit Math/Storage, `Texture1D`/`1DArray`/`3D`, Multi-Signature `ExecuteIndirect`, and 256-Byte Row Pitch

- Date: 2026-12-21
- Branch: `entry469-rhi-f16-min16-tex1d-3d-dxil-dxr-bindless-gpu-e2e` (base `c56ff25`)
- Scope: `crates/al-rhi/tests/entry469_f16_min16_tex1d_3d_indirect_rowpitch_gpu_e2e.rs` and `docs/devlog/entries/0469_rhi_f16_min16_tex1d_3d_indirect_rowpitch_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched; zero fixes needed in `crates/al-rhi/src`)

## Summary

Added the 4-test live GPU E2E suite in [entry469_f16_min16_tex1d_3d_indirect_rowpitch_gpu_e2e.rs](../../../crates/al-rhi/tests/entry469_f16_min16_tex1d_3d_indirect_rowpitch_gpu_e2e.rs) verifying Entry #468's 16-bit math/storage and `Texture1D`/`Texture1DArray`/`Texture3D` paths across all 5 stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`), multi-signature `ExecuteIndirect` at non-zero offsets in one batch, and odd-width D3D12 256-byte row-pitch alignment round-trips on both NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe.

### 4-Test Live GPU E2E Suite

1. **`entry469_f16_min16_arith_intrinsics_buffers_all_5_stages_gpu_e2e`**: Verified `min16float`, `min16int`, `min16uint`, `float16_t`, `int16_t`, and `uint16_t` arithmetic, negation, casts, math intrinsics (`abs`, `clamp`, `lerp`, `dot`, `mad`, `rcp`, `sqrt`, `sin`, `cos`), and `StructuredBuffer`/`RWStructuredBuffer` load/store across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` on both adapters (gated cleanly on `shader_float16`, `shader_int16`, `storage_buffer_16bit_access`, mesh, task, and RT capabilities). Verified `min16*` emits zero `Float16`/`Int16`/`StorageBuffer16BitAccess` caps, explicit `float16_t` emits no `Int16`, and explicit `int16_t`/`uint16_t` emits no `Float16`.
2. **`entry469_tex1d_1darray_3d_sample_load_getdims_all_5_stages_gpu_e2e`**: Verified `Texture1D` (`8`, 3 mips), `Texture1DArray` (`8`, 4 slices, 3 mips), and `Texture3D` (`8x4x4`, 3 mips) with distinct per-mip/per-slice values across `Sample`, `SampleLevel`, `SampleGrad`, `SampleBias`, `Load`, and `GetDimensions` (base and mip/levels overloads) across all 5 stages on both adapters. Confirmed `ps_6_6` evaluates `SampleBias` using real implicit quad derivatives (mip 0 when `du/dx=0`) while non-pixel stages evaluate explicit LOD bias (mip 1).
3. **`entry469_multi_signature_execute_indirect_offsets_gpu_e2e`**: Executed one batch combining `DrawIndirect`, `DrawIndexedIndirect` (with count buffer), `DispatchIndirect`, `DispatchIndirectCounted`, and `DispatchMeshIndirect` (with count buffer) packed into one shared argument buffer at non-zero offsets with poison words before and between slots, plus non-default strides (`28`, `24`, `20`) and a shared count buffer at non-zero offsets (`24`, `44`, `60`). Confirmed exact active dispatches/draws and zero execution of clamped or poisoned slots on both adapters.
4. **`entry469_odd_width_256_row_pitch_copy_compute_readback_gpu_e2e`**: Verified odd dimensions `13x7`, `37x19`, and `65x33` across `R8_UNORM`, `R16G16_FLOAT`, `R8G8B8A8_UNORM`, and `R32G32B32A32_FLOAT` (12 combinations) through `CopyBufferToTexture` -> `cs_6_6` transform -> `CopyTextureToBuffer` readback, with `0xA5` poison bytes in upload row padding and `0x5A` sentinel fill in readback row padding. Verified exact transformed texel values and untouched padding bytes across every row on both adapters.

## Findings & Audit Notes

- **No fixes needed in `crates/al-rhi/src`**: Both adapters passed all `al-rhi` execution, indirect dispatch/draw, and 256-byte row-pitch alignment paths cleanly.
- **Follow-up finding for `crates/al-shader` (not modified due to strict scope)**: In `crates/al-shader/src/hlsl/dx12u_spirv.rs::std430_size_align` (lines 3998-4007), 16-bit scalars and vectors currently fall through to 32-bit sizes/alignments, causing `ms_6_5`, `as_6_5`, and `lib_6_5` to emit `ArrayStride = 16` for `StructuredBuffer<float16_t4>` / `RWStructuredBuffer<float16_t4>` (expected `8`) and `ArrayStride = 8` for `int16_t2`/`uint16_t2` (expected `4`). Test 1 inspects each shader's emitted `OpDecorate ArrayStride` so arithmetic, casts, math intrinsics, and 16-bit buffer loads/stores are verified end-to-end on both adapters while flagging this for the next `al-shader` entry.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu `cargo 1.100.1` (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `f16=true i16=true storage16=true mesh=true task=true rt=true drawIndirectCount=true`):
  - `entry469_`: **4 passed, 0 failed, 0 ignored** (`0.97s`)
  - `entry466_`: **4 passed, 0 failed, 0 ignored** (`0.94s`)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `f16=true i16=true storage16=true mesh=true task=true rt=true drawIndirectCount=true`):
  - `entry469_`: **4 passed, 0 failed, 0 ignored** (`1.50s`)
  - `entry466_`: **4 passed, 0 failed, 0 ignored** (`0.81s`)
- Policy token and em/en dash scan across both new files: 0 hits.
