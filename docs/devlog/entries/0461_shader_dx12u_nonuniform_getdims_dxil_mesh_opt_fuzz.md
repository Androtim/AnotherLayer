# Entry #461: DX12U `NonUniformResourceIndex`, `GetDimensions` / `RWTexture` Parity, Binary DXIL Mesh/`spv_opt` Audit, and 2,640 Fuzz Cases

- Date: 2026-12-21
- Branch: `entry461-shader-dx12u-nonuniform-mesh-dxil-sm66-msaa-cbuf-fuzz` (base `f34ce7c`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0461_shader_dx12u_nonuniform_getdims_dxil_mesh_opt_fuzz.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Closed Entry #458's finding by implementing `NonUniformResourceIndex(...)`, `ResourceDescriptorHeap[...]`, `SamplerDescriptorHeap[...]`, and declared descriptor arrays directly in `crates/al-shader/src/hlsl/dx12u_spirv.rs` for pure HLSL `ms_6_5`, `as_6_5`, and `lib_6_5` shaders. Added missing `ByteAddressBuffer`/`RWByteAddressBuffer` `GetDimensions` in `dx12u_spirv.rs` and verified full `GetDimensions` and `RWTexture1D/2D/3D/2DArray` typed `Load`/`Store` parity across all 5 stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`). Audited and fixed binary DXIL `ms_6_5`/`as_6_5` lowering (`dxil.rs`) and optimizer barrier/write tracking (`spv_opt.rs`), and added [entry461_dx12u_nonuniform_getdims_dxil_mesh_opt_fuzz.rs](../../../crates/al-shader/tests/entry461_dx12u_nonuniform_getdims_dxil_mesh_opt_fuzz.rs) with 2,640 deterministic fuzz cases.

## Changes

1. **DX12U `NonUniformResourceIndex`, Descriptor Heaps, and Descriptor Arrays (`crates/al-shader/src/hlsl/dx12u_spirv.rs`)**:
   - Reused `peel_non_uniform`, `peel_descriptor_heap_index`, and `peel_typed_descriptor_heap` from `lower.rs` and added `t_rt_arr_unstrided`, `ResourceArrayInfo`, `ensure_bindless_heap_array`, `index_resource_array_info`, `resolve_resource_expr`, `emit_load_res`, and `emit_sampled_img`.
   - Emits `SPV_EXT_descriptor_indexing`, `RuntimeDescriptorArray`, `ShaderNonUniform`, and the matching `*ArrayDynamicIndexing` / `*ArrayNonUniformIndexing` capabilities for `Texture*`, `RWTexture*`, `StructuredBuffer`, `RWStructuredBuffer`, `ByteAddressBuffer`, `RWByteAddressBuffer`, `Buffer`, `RWBuffer`, `SamplerState`/`SamplerComparisonState`, and `RaytracingAccelerationStructure` arrays.
   - Emits `OpDecorate NonUniform` on the `OpAccessChain` pointer, loaded image/sampler, and `OpSampledImage`, matching `dxil.rs` and `sm5_spirv.rs`.
   - Supports primary bindless heap bindings at Set 0 bindings `80..83` (`SPIRV_BINDING_BINDLESS_*`), automatically picking an unused descriptor set space if multiple differently typed views of the same heap are used in one shader.
   - Supports local handle variables (`Texture2D<float4> t = ResourceDescriptorHeap[NonUniformResourceIndex(i)];`, `SamplerState s = SamplerDescriptorHeap[NonUniformResourceIndex(j)];`) scoped through `res_alias_scopes` (now pushed/popped on `Stmt::Block`), inline cast expressions, inline `SamplerDescriptorHeap[...]` arguments in `resolve_sampler_var`, and `uint nu = NonUniformResourceIndex(idx);` propagation via `non_uniform_vars`.
   - Added a `non_uniform` standalone `NonUniformResourceIndex` arm in `emit_call`, updated `TraceRay` arg 0 resolution, and updated `emit_lvalue`, `emit_expr`, `emit_templated_method_call`, and `emit_method_call` to go through `resolve_resource_expr`.
   - Added a read-only storage buffer guard (`ro_storage_bufs`) rejecting stores to read-only `StructuredBuffer`/`ByteAddressBuffer` with `X3020`.

2. **HLSL `GetDimensions` and `RWTexture` Typed `Load`/`Store` Parity (`crates/al-shader/src/hlsl/dx12u_spirv.rs`)**:
   - Added `ByteAddressBuffer.GetDimensions(out uint dim)` and `RWByteAddressBuffer.GetDimensions(out uint dim)` returning byte length via `OpArrayLength` + `OpShiftLeftLogical` by `2`.
   - Verified parity across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` for `StructuredBuffer`/`RWStructuredBuffer` `GetDimensions(numStructs, stride)`, `ByteAddressBuffer`/`RWByteAddressBuffer` `GetDimensions(bytes)`, and `RWTexture1D`/`RWTexture2D`/`RWTexture3D`/`RWTexture2DArray` `GetDimensions` plus typed `.Load`, subscript read, and `[coord] = val` store.

3. **Binary DXIL Mesh/`as_6_5` Pipeline and `spv_opt` Soundness Fixes (`crates/al-shader/src/dxil.rs`, `crates/al-shader/src/spv_opt.rs`)**:
   - **`dxil.rs` `SV_CullPrimitive` recognition**: Checked `sys_val_kind == 25` (`D3D_NAME_CULLPRIMITIVE`, mapped from DXIL semantic kind `30`) alongside semantic name `"SV_CULLPRIMITIVE"` in collision checks, output variable creation, and `store_mesh_output_elem`.
   - **`dxil.rs` multi-row mesh outputs**: Looped `for r in 0..rows.max(1)` when creating vertex (`out_loc_vars`) and primitive (`out_prim_loc_vars`) output variables so `storeVertexOutput`/`storePrimitiveOutput` with `row > 0` do not silently drop stores.
   - **`dxil.rs` `dispatchMesh` root payload variable enforcement**: Registered `SC_TASK_PAYLOAD_WORKGROUP_EXT` variables in `rt_var_roots` across all 3 creation sites (`MODULE_CODE_GLOBALVAR` promotion, incoming mesh payload, and task payload `alloca` promotion) and unwrapped `rt_var_roots` in `DXOP_DISPATCH_MESH` so derived GEP pointers still emit the root `OpVariable` ID in `OpEmitMeshTasksEXT`.
   - **`spv_opt.rs` `OpSetMeshOutputsEXT` tracking**: Added `OP_SET_MESH_OUTPUTS_EXT` to `has_ssbo_write` and `is_local_memory_barrier_or_call` so optimizer passes never hoist or forward loads/stores across mesh output count declarations.

## Verification

- Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`), strictly CPU-only.
- New tests in `crates/al-shader/tests/entry461_dx12u_nonuniform_getdims_dxil_mesh_opt_fuzz.rs`:
  - `entry461_dx12u_nonuniform_descriptor_heaps_and_arrays_ms_as_lib` (pure HLSL `ms_6_5`, `as_6_5`, `lib_6_5` `RayGen`/`ClosestHit`/`Miss`, local + inline descriptor heaps, declared descriptor arrays, `nu` local propagation, `X3020` read-only store check)
  - `entry461_getdimensions_and_rwtex_load_store_parity_all_5_stages` (all 5 stages, opcode assertions for `OpArrayLength`, `OpShiftLeftLogical`, `OpImageQuerySize`, `OpImageRead`, `OpImageWrite`)
  - `entry461_binary_dxil_mesh_as_pipeline_and_spv_opt_soundness` (binary DXIL `ms_6_5` multi-row vert/prim + `SV_PrimitiveID` + `semKind=30` `CullPrimitiveEXT`/`PerPrimitiveEXT` + `spv_opt` preservation; binary DXIL `as_6_5` derived GEP payload unwrapping to root `OpVariable` in `OpEmitMeshTasksEXT`)
  - `entry461_deterministic_fuzz_2640_cases` (528 cases per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics)
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader --quiet`: **531 passed, 0 failed, 0 ignored** (527 existing + 4 new Entry #461 tests including 2,640 fuzz cases)
- Policy and em dash scan across diff, new test, and devlog: 0 hits.
