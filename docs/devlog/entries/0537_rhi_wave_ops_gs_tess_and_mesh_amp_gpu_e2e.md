# Entry #537: Live SM 6.6 Wave/Subgroup Ops, GS + Quad Tessellation, and Amplification + Mesh Shader GPU E2E

Date: 2026-12-21
Branch: `entry537-rhi-wave-ops-gs-tess-and-mesh-amp-gpu-e2e` (base `c953863`)

## Summary

Added a new live GPU E2E suite (`crates/al-rhi/tests/entry537_wave_ops_gs_tess_and_mesh_amp_gpu_e2e.rs`) covering three end-to-end `al-rhi` execution paths across both NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`, `0x10005:0x0000`):

1. SM 6.6 compute wave/subgroup intrinsics (`WaveGetLaneCount`, `WaveGetLaneIndex`, `WaveActiveSum`, `WaveActiveMin`, `WaveActiveMax`, `WaveActiveBitOr`, `WaveActiveBallot`, `WavePrefixSum`, `WaveReadLaneFirst`, `WaveReadLaneAt`, `QuadReadAcrossX`, `QuadReadAcrossY`, `QuadReadAcrossDiagonal`) plus `groupshared` atomic reductions (`InterlockedAdd`, `InterlockedMin`, `InterlockedMax`, `InterlockedCompareExchange`) across all 64 lanes.
2. Geometry shader (`vs_5_0` + `gs_5_0` + `ps_5_0`) expanding 4 point primitives into 4 non-overlapping colored screen-space quads with `TriangleStream::Append`, `RestartStrip`, and per-primitive `SV_PrimitiveID`, paired with hardware quad tessellation (`vs_5_0` + `hs_5_0` + `ds_5_0` + `ps_5_0`, `quad` domain, `integer` partitioning, `tessfactor = 4.0`, color from `SV_DomainLocation`) on a `64x64 RGBA8_UNORM` target.
3. Amplification and mesh shader pipeline (`as_6_5` + `ms_6_5` + `ps_6_6`) with payload filtering (`6 -> 4` meshlets), `DispatchMesh(4, 1, 1, payload)`, `SetMeshOutputCounts(4, 2)`, 4 distinct colored quadrant quads, and `D32_FLOAT` depth testing/rejection on a `64x64 RGBA8_UNORM` target.

All 3 tests passed on both adapters with zero leaks on teardown and zero production bugs exposed under `crates/al-rhi/src/`.

## What Changed

### New Live GPU E2E Suite (`crates/al-rhi/tests/entry537_wave_ops_gs_tess_and_mesh_amp_gpu_e2e.rs`)
- **`entry537_wave_subgroup_and_groupshared_atomics_gpu_e2e`**:
  - Compiles a real `cs_6_6` shader (`[numthreads(64, 1, 1)]`) via `al_shader::compile_hlsl_to_spirv`, validates pre/post optimization, and verifies optimizer idempotence.
  - Groups lanes dynamically by `WaveReadLaneFirst(gtid)` so expected reductions adapt cleanly to any adapter subgroup size (RTX 4060 Ti `lane_count=32` with 2 waves; Lavapipe `lane_count=8` with 8 waves).
  - Verifies every lane (`64/64`) exactly for `WaveGetLaneCount`, `WaveGetLaneIndex`, `WaveActiveSum`, `WaveActiveMin`, `WaveActiveMax`, `WaveActiveBitOr`, `WaveActiveBallot`, `WavePrefixSum`, `WaveReadLaneFirst`, `WaveReadLaneAt`, `QuadReadAcrossX`, `QuadReadAcrossY`, and `QuadReadAcrossDiagonal`.
  - Verifies `groupshared` atomic reductions across all 64 lanes: `InterlockedAdd = 6368`, `InterlockedMin = 5`, `InterlockedMax = 194`, and exactly one winner for `InterlockedCompareExchange` (`gtid 0`).
  - Asserts zero leaks on teardown (`tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, `pending_slab_retires == 0`).
- **`entry537_geometry_shader_and_tessellation_live_gpu_e2e`**:
  - **Subtest A (Geometry Shader)**: renders 4 `POINTLIST` vertices through `vs_5_0` + `gs_5_0` + `ps_5_0` into a `64x64 RGBA8_UNORM` target cleared to `[16, 24, 32, 255]`. Each point expands via `TriangleStream::Append` and `RestartStrip` into a non-overlapping quadrant quad carrying both color and GS-emitted per-primitive `SV_PrimitiveID` (encoded into blue). Verifies exact background pixels and interior pixels spanning both triangles of all 4 quads.
  - **Subtest B (Hardware Quad Tessellation)**: renders a 4-control-point patch (`D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST`) through `vs_5_0` + `hs_5_0` (`quad` domain, `integer` partitioning, `triangle_ccw`, `tessfactor = 4.0`) + `ds_5_0` (bilinear position and color from `SV_DomainLocation`) + `ps_5_0` into a `64x64 RGBA8_UNORM` target covering NDC `[-0.75, 0.75]^2`. Verifies cleared border pixels, all 4 corners, all 4 quadrants, center, and `1936/1936` interior pixels against the exact linear gradient.
  - Asserts zero leaks on teardown on both adapters.
- **`entry537_amplification_and_mesh_shader_pipeline_gpu_e2e`**:
  - Queries `supports_mesh_shader()` and `supports_task_shader()` (skips cleanly only if unsupported; both RTX 4060 Ti and Mesa Lavapipe 21.1.8 reported `mesh=true task=true`).
  - Compiles real `as_6_5` + `ms_6_5` + `ps_6_6` shaders (`AS_SPIRV_BINDING_OFFSET = 300`, `PS_SPIRV_BINDING_OFFSET = 100`).
  - Pass 1 filters 6 input meshlets down to 4 kept quadrant quads at `z = 0.50` in the amplification shader, populates `groupshared MeshPayload`, calls `DispatchMesh(s_outCount, 1, 1, s_payload)`, and emits 4 distinct colored quads via `SetMeshOutputCounts(4, 2)`.
  - Pass 2 dispatches 2 overlapping meshlets over the top-left quadrant: one far quad (`z = 0.85 > 0.50`) that must be rejected by `D32_FLOAT` `LESS` depth testing, and one near quad (`z = 0.20 < 0.50`) that must overwrite the center patch.
  - Verifies untouched background pixels, all 4 quadrant colors, the depth-rejected ring, the depth-accepted center patch, and zero leaks on teardown.

### Production Code Findings
- No production bugs were exposed in `crates/al-rhi/src/`.
- Initial test-side authoring mistakes fixed before final verification:
  - Replaced `ConstantBuffer` with `UniformBuffer` in `D3d12ExecResolvedBinding`, removed non-existent `workgroup_size` from `D3d12ExecComputePsoSpec`, updated `ResourceBarrier` fields to `{ resource_id, before, after }`, and replaced `UavBarrier` with a UAV-to-copy-source `ResourceBarrier`.
  - Captured adapter capability booleans in `open_executor` instead of accessing private `exec.vk_dev`.
  - Fixed one clippy lint (`(4..=64).contains(&reported_wc)`) and one `rustfmt` line wrap.

## Verification

### Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`)
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`7.66s`, zero warnings).
- `entry537_wave_ops_gs_tess_and_mesh_amp_gpu_e2e`: **3 passed, 0 failed** (`WIN_TEST_EXIT=0`, `0.68s`).
  - `wave_subgroup_and_groupshared_atomics`: `lane_count=32 waves=2 lanes=64/64 gs_sum=6368 gs_min=5 gs_max=194 cas_winner=gtid 0`.
  - `geometry_shader`: 4 points -> 4 colored quads + background + `SV_PrimitiveID` verified.
  - `quad_tessellation`: `tessfactor=4.0 integer`, corners + 4 quadrants + `1936/1936` interior pixels verified.
  - `amp_and_mesh`: AS filtered `6->4` meshlets, MS emitted 4 quadrant quads + `D32_FLOAT` depth reject/accept verified.

### WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`)
- `cargo fmt -p al-rhi -- --check`: passed (`FMT_OK`).
- `cargo check -p al-hle -j 2`: passed (`45.62s`, 100% public API backwards compatibility).
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`42.01s`, zero warnings).
- `entry537_wave_ops_gs_tess_and_mesh_amp_gpu_e2e`: **3 passed, 0 failed** (`WSL_EXIT=0`, `0.35s`).
  - `wave_subgroup_and_groupshared_atomics`: `lane_count=8 waves=8 lanes=64/64 gs_sum=6368 gs_min=5 gs_max=194 cas_winner=gtid 0`.
  - `geometry_shader`: 4 points -> 4 colored quads + background + `SV_PrimitiveID` verified.
  - `quad_tessellation`: `tessfactor=4.0 integer`, corners + 4 quadrants + `1936/1936` interior pixels verified.
  - `amp_and_mesh`: AS filtered `6->4` meshlets, MS emitted 4 quadrant quads + `D32_FLOAT` depth reject/accept verified.

## Scope

Only `crates/al-rhi/tests/entry537_wave_ops_gs_tess_and_mesh_amp_gpu_e2e.rs` and `docs/devlog/entries/0537_rhi_wave_ops_gs_tess_and_mesh_amp_gpu_e2e.md` were added. `crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched, with zero external crates added.
