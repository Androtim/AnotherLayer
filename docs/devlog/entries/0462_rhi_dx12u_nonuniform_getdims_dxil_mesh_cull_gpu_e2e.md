# Entry #462: Live RTX 4060 Ti + WSL Lavapipe E2E for DX12U Descriptor Heaps, `GetDimensions` / `RWTexture`, Binary DXIL Mesh Culling, and Single-Pass Dynamic State

- Date: 2026-12-21
- Branch: `entry462-rhi-dx12u-nonuniform-getdims-dxil-mesh-cull-gpu-e2e` (base `97637f6`)
- Scope: `crates/al-rhi/tests/entry462_dx12u_nonuniform_getdims_dxil_mesh_cull_gpu_e2e.rs` and `docs/devlog/entries/0462_rhi_dx12u_nonuniform_getdims_dxil_mesh_cull_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched; no speculative changes needed in `crates/al-rhi/src`)

## Summary

Added the 4-test live GPU E2E suite in [entry462_dx12u_nonuniform_getdims_dxil_mesh_cull_gpu_e2e.rs](../../../crates/al-rhi/tests/entry462_dx12u_nonuniform_getdims_dxil_mesh_cull_gpu_e2e.rs) verifying Entry #461 end-to-end on both NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe, plus single-pass dynamic topology, blend factor, stencil reference, and direct/indirect mesh dispatch checks.

### 4-Test Live GPU E2E Suite

1. **`entry462_dx12u_nonuniform_heaps_ms_as_lib_gpu_e2e`**: Compiled pure HLSL `NonUniformResourceIndex` + `ResourceDescriptorHeap` + `SamplerDescriptorHeap` directly from source across `ms_6_5` (two threads sampling distinct texture/sampler heap slots into side-by-side quads), `as_6_5` (sampling heap slots 2 and 3 into task payload delivered to `ms_6_5`), and `lib_6_5` (`RayGen`, `ClosestHit`, and `Miss` sampling distinct heap slots against a triangle BLAS/TLAS), verifying exact RGBA outputs on both adapters.
2. **`entry462_getdims_rwtex_load_store_all_5_stages_gpu_e2e`**: Verified `GetDimensions` on `StructuredBuffer` (`5 x 32` bytes), `RWStructuredBuffer` (`7 x 32` bytes), `ByteAddressBuffer` (`64` bytes), `RWByteAddressBuffer` (`96` bytes), `RWTexture1D` (`8`), `RWTexture2D` (`6x4`), `RWTexture3D` (`4x3x2`), and `RWTexture2DArray` (`5x3x4`), plus pre-store `.Load`, typed store, and post-store subscript reads across all 5 stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`) on both adapters.
3. **`entry462_dxil_as_ms_multirow_primid_cull_gpu_e2e`**: Lowered and `spv_opt` round-tripped hand-assembled binary DXIL `as_6_5` (derived GEP payload pointer unwrapped to root `OpVariable` in `OpEmitMeshTasksEXT`, dispatching 2 task groups) and `ms_6_5` (reading task payload and `groupId.x`, emitting multi-row vertex `TEXCOORD` outputs, colliding multi-row `PRIMDATA` relocated with `PerPrimitiveEXT`, `SV_PrimitiveID` values `7` and `19`, and `SV_CullPrimitive` via DXIL `semKind = 30` with custom name `CUSTOMCULL`). Confirmed both unculled outer strips render exact decoded colors (`>= 16` pixels each) while the culled middle region (`x = 9..=22`) emits strictly `0` rasterized pixels on both adapters.
4. **`entry462_dynamic_topo_blend_stencil_mesh_single_pass_gpu_e2e`**: Executed a single uninterrupted graphics pass across 9 adjacent `8x8` tiles switching dynamic topology (`POINTLIST`, `LINELIST`, `LINESTRIP`, `TRIANGLELIST`, `TRIANGLESTRIP`), two distinct dynamic `SetBlendFactor` values (`[0.25, 0.50, 0.75, 1.0]` and `[0.80, 0.20, 0.40, 1.0]`), dynamic `SetStencilRef` (`0x5A` write/pass surviving `0x3C` mismatch), direct `DispatchMesh`, `DispatchMeshIndirect`, and `DispatchMeshIndirect` with a GPU count buffer (`count = 1`), verifying exact pixel readbacks in all 9 tiles on both adapters.

### Audit Notes

- Audited `crates/al-rhi/src/d3d12_vk_exec/` (`descriptors.rs`, `mesh.rs`, `indirect.rs`, `pipelines.rs`, `rt.rs`, `memory.rs`, `submit.rs`, `ffi.rs`); no `al-rhi` runtime bugs were found on either adapter, so `crates/al-rhi/src` was left unchanged.
- Follow-up note for `crates/al-shader` (kept untouched per scope): while assembling Test 3's binary DXIL `as_6_5` bitcode, inserting an extra type word (`2`) before backward-referenced GEP indices in `FUNC_CODE_INST_GEP` (matching Entry #461's test builder pattern) produced out-of-bounds `OpAccessChain` struct member indices (`1056964608` and `173`) that slipped past `validate_spirv` and crashed both NVIDIA (`0xc0000005`) and Lavapipe (`SIGSEGV`). Fixing the GEP operands in Test 3 eliminated both crashes immediately; `validate_spirv` (and Entry #461's `as_6_5` bitcode test) should be hardened in a shader-scoped entry to bounds-check `OpAccessChain` struct member indices.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `mesh=true task=true rt=true descIdx=true`):
  - `entry462_`: **4 passed, 0 failed, 0 ignored** (`0.78s`)
  - `entry459_`: **4 passed, 0 failed, 0 ignored** (`0.93s`)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true task=true rt=true descIdx=true`):
  - `entry462_`: **4 passed, 0 failed, 0 ignored** (`0.37s`)
  - `entry459_`: **4 passed, 0 failed, 0 ignored** (`1.80s`)
- Policy token and em/en dash scan across both new files: 0 hits.
