# Entry #533: Live Entry #528 Vector Logical-Op Verification and MRT-4 Blend/Stencil/Scissor/Depth-Bias GPU E2E

Date: 2026-12-21
Branch: `entry533-rhi-entry528-vec-bool-e2e-and-mrt4-blend-stencil-gpu-e2e` (base `3822184`)

## Summary

Verified Entry #528's HLSL vector `&&`/`||` lowering fix live on both NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`) by removing the temporary scalar workaround in `entry526` and adding a dedicated `entry533` vector boolean and ternary test across both `cs_6_6` and `ps_6_6`. Also added a live 4-target Multiple Render Target (MRT-4) graphics pipeline state test exercising independent per-RT blending, integer pass-through, partial color write masks, two-sided stencil masking with dynamic `SetStencilRef`, dynamic scissor clipping, and negative depth bias on a coplanar overlay. All 5 tests across both suites passed on both adapters with zero leaks and zero production code bugs exposed under `crates/al-rhi/src/`.

## What Changed

### 1. Restored Vector Logical Op in Entry #526 (`crates/al-rhi/tests/entry526_bitfield_deriv_special_float_and_multiqueue_gpu_e2e.rs`)
- Removed the obsolete Entry #526 workaround comment and restored `bool log_eq = (all_fin == !any(b_nan || b_inf));` directly inside `ENTRY526_CS_HLSL`.
- Confirmed all 3 `entry526` tests pass live on both RTX 4060 Ti (`0.87s`, `growth=0 residual=0`) and Mesa Lavapipe (`0.29s`, `growth=0 residual=0`).

### 2. New Live GPU E2E Suite (`crates/al-rhi/tests/entry533_vec_bool_and_mrt4_blend_stencil_gpu_e2e.rs`)
- **`entry533_cs66_ps66_vec_bool_logic_and_ternary_gpu_e2e`**:
  - Tests 16 distinct lanes covering `bool2`, `bool3`, and `bool4` `&&`, `||`, `!`, mixed scalar/vector logical operations, `isnan`/`isinf`/`isfinite`, `any(b_nan || b_inf)`, lane-by-lane `!(b_nan || b_inf) == b_fin`, and vector ternaries (`bool4 ? float4 : float4`, `bool3 ? float3 : float3`, `bool2 ? float2 : float2`, plus `b_bad ? fallback : fv`).
  - Validates pre-opt and post-opt SPIR-V plus double-opt idempotency for `cs_6_6`, `vs_6_6`, and `ps_6_6`.
  - Runs `cs_6_6` (`RWStructuredBuffer` readback) and `ps_6_6` (4 simultaneous targets: `R32G32B32A32_UINT` + three `R32G32B32A32_FLOAT` targets) and asserts exact match on all 16/16 lanes against CPU references, followed by zero-leak teardown (`tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, `pending_slab_retires == 0`).
- **`entry533_mrt4_independent_blend_stencil_scissor_depthbias_gpu_e2e`**:
  - Binds 4 simultaneous render targets in a single `64x64` `ps_6_6` pass (`RT0: R8G8B8A8_UNORM`, `RT1: R16G16B16A16_FLOAT`, `RT2: R32_UINT`, `RT3: R8G8B8A8_UNORM`) paired with `D24_UNORM_S8_UINT` depth-stencil.
  - Verifies independent per-RT pipeline state:
    - `RT0`: additive blend (`SRC_ALPHA` + `ONE`, `ADD`), producing `[128, 128, 77, 191]`.
    - `RT1`: standard alpha blend (`SRC_ALPHA` + `INV_SRC_ALPHA`, `ADD`).
    - `RT2`: integer pass-through (blend disabled), preserving full 32-bit values (`7777` clear, `0xCAFE_BABE` pass 2, `0xDEAD_BEEF` back-face stencil pass, `0x55AA_1234` depth-bias overlay).
    - `RT3`: color write mask `R | B` (`0x5`), updating R/B while preserving cleared G/A (`[230, 179, 217, 204]`).
  - Verifies two-sided stencil masking with distinct front/back ops and dynamic `SetStencilRef`:
    - Pass 1 writes `0x5A` on a front-facing quad (`[16..48, 16..48]`) while rejecting a back-facing quad (`[0..16, 0..64]`).
    - Pass 1b writes `0x33` on a back-facing quad (`[48..60, 4..16]`) while rejecting a front-facing quad (`[4..16, 4..16]`).
    - Pass 2 draws with stencil `CMP_EQUAL` (`0x5A`) and dynamic scissor `[24..56, 10..40]`, updating strictly the intersection `[24..48, 16..40]`.
    - Pass 2b draws a back-facing quad with front stencil `NEVER` and back stencil `EQUAL` (`0x33`), updating strictly `[48..60, 4..16]`.
  - Verifies dynamic depth bias on a coplanar `z = 0.5` overlay under `CMP_LESS`: zero bias (`[28..34, 20..36]`) loses the depth test cleanly, while negative bias `-64.0` (`[34..40, 20..36]`) wins cleanly without Z-fighting.
  - Reads back all 4 render targets (`RT1` using `512`-byte aligned row pitch for `64 * 8` bytes/row) and verifies all 4,096/4,096 pixels (`pass2=480`, `back=144`, `bias=96`, `clear=3376`) plus zero-leak teardown.

### Production Code Findings
- No production bugs were exposed in `crates/al-rhi/src/`. Independent MRT blending, integer format pass-through, partial color write masks, two-sided stencil state with dynamic `SetStencilRef`, dynamic scissor clipping, and dynamic `SetDepthBias` all functioned as specified on both RTX 4060 Ti and Mesa Lavapipe.
- An initial test-side readback bug passed `row_pitch = 256` and a `16,384`-byte buffer for `64x64` `R16G16B16A16_FLOAT` (`512` bytes/row), which `CopyTextureToBuffer` safely guarded (`submit.rs:3804`). Updating `rt1_row_pitch` to `512` and `rt1_rb_bytes` to `32,768` resolved it immediately.

## Verification

### Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`)
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 code warnings; only incremental cache hard-link warnings on `D:\`).
- `entry526_bitfield_deriv_special_float_and_multiqueue_gpu_e2e`: **3 passed, 0 failed** (`0.87s`, `growth=0 residual=0`).
- `entry533_vec_bool_and_mrt4_blend_stencil_gpu_e2e`: **2 passed, 0 failed** (`1.04s`).
  - `vec_bool cs_6_6 + ps_6_6`: 16/16 lanes verified exact against CPU reference.
  - `mrt4`: 4096/4096 pixels verified (`pass2=480 back=144 bias=96 clear=3376`, `rt0_pass2=[128, 128, 77, 191]`, `rt3_pass2=[230, 179, 217, 204]`).

### WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`)
- `cargo fmt -p al-rhi -- --check`: passed.
- `cargo check -p al-hle -j 2`: passed (100% public API backwards compatibility).
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings, `4.83s`).
- `entry526_bitfield_deriv_special_float_and_multiqueue_gpu_e2e`: **3 passed, 0 failed** (`0.29s`, `growth=0 residual=0`).
- `entry533_vec_bool_and_mrt4_blend_stencil_gpu_e2e`: **2 passed, 0 failed** (`0.64s`).
  - `vec_bool cs_6_6 + ps_6_6`: 16/16 lanes verified exact against CPU reference.
  - `mrt4`: 4096/4096 pixels verified (`pass2=480 back=144 bias=96 clear=3376`, `rt0_pass2=[128, 128, 77, 191]`, `rt3_pass2=[230, 179, 217, 204]`).

## Scope

Only `crates/al-rhi/tests/entry526_bitfield_deriv_special_float_and_multiqueue_gpu_e2e.rs`, `crates/al-rhi/tests/entry533_vec_bool_and_mrt4_blend_stencil_gpu_e2e.rs`, and `docs/devlog/entries/0533_rhi_vec_bool_and_mrt4_blend_stencil_gpu_e2e.md` were touched. `crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched, with zero external crates added.
