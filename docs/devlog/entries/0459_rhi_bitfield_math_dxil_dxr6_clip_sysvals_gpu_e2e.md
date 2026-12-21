# Entry #459: Live RTX 4060 Ti + WSL Lavapipe E2E for Bitfield/Math Intrinsics, Binary DXIL DXR6, Clip/Sysvals, and 256-Command Batch Stress

- Date: 2026-12-21
- Branch: `entry459-rhi-bitfield-math-dxil-dxr6-clip-sysvals-gpu-e2e` (base `f34ce7c`)
- Scope: `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`, `crates/al-rhi/src/d3d12_vk_exec/rt.rs`, `crates/al-rhi/src/d3d12_vk_exec/descriptors.rs`, `crates/al-rhi/tests/entry459_bitfield_math_dxil_dxr6_clip_sysvals_gpu_e2e.rs`, and `docs/devlog/entries/0459_rhi_bitfield_math_dxil_dxr6_clip_sysvals_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Added the 4-test live GPU E2E suite in [entry459_bitfield_math_dxil_dxr6_clip_sysvals_gpu_e2e.rs](../../../crates/al-rhi/tests/entry459_bitfield_math_dxil_dxr6_clip_sysvals_gpu_e2e.rs) verifying Entry #457 end-to-end on both NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe, and fixed two real `al-rhi` issues uncovered during hardware execution.

### Fixes in `crates/al-rhi/src`

- **Vector bitfield operand legalization (`pipelines.rs`, `rt.rs`)**:
  - Live RTX 4060 Ti execution uncovered that `al-shader`'s direct DX12U frontend (`dx12u_spirv.rs`) emits vector `Offset`/`Count` operands on `OpBitFieldInsert`, `OpBitFieldSExtract`, and `OpBitFieldUExtract` for HLSL vector `bfi`/`ibfe`/`ubfe` calls in `as_6_5`, `ms_6_5`, and `lib_6_5`. Mesa Lavapipe tolerated this, whereas NVIDIA's driver compiler crashed with `STATUS_ACCESS_VIOLATION` (`0xc0000005`).
  - Added `legalize_spirv_vector_bitfield_ops` in `pipelines.rs` and wired it into both `D3d12VkExecutor::create_shader_module` and `rt.rs::ensure_rt_pso`. It performs a zero-allocation scan and only scalarizes `OpBitField*` instructions whose `Offset` or `Count` operand has vector type (preserving exact lane types via `OpCompositeExtract` + scalar bitfield op + `OpCompositeConstruct` and updating the SPIR-V ID bound).
  - Follow-up note: `crates/al-shader/src/hlsl/dx12u_spirv.rs` was left untouched to honor scope; it should also be updated in a shader-scoped entry to emit scalarized bitfield ops directly.
- **Conflicting descriptor type rejection (`descriptors.rs`)**:
  - Previously, `build_layout_for_bindings_with_arrays` silently ignored mismatches when two shader stages in a merged pipeline layout declared different `VkDescriptorType` values at the same `spirv_binding` (for example, `AccelerationStructureKHR` vs `UniformBuffer` at binding 16), leading to silent zero reads on Lavapipe and driver faults on RTX 4060 Ti.
  - Added an explicit `if entry.0 != vk_ty` check returning `Err(AlError::invalid_input(...))`.

### 4-Test Live GPU E2E Suite

1. **`entry459_bitfield_math_intrinsics_all_stages_gpu_e2e`**: Verified all 19 Entry #457 intrinsics (`firstbithigh` signed/unsigned, `firstbitlow`, `countbits`, `reversebits`, `bfi`, `ibfe`, `ubfe`, `mad` f/i/u, `fma`, `rcp`, `sincos`, `modf`, `frexp`, `ldexp`, `f16tof32`, `f32tof16`, `asfloat`, `asint`, `asuint`) across scalar and `vec2`/`vec3`/`vec4` in `cs_6_6` (26 individual `uint4` slots plus folded check), `ps_6_6`, `as_6_5`, `ms_6_5`, and `lib_6_5` (`raygeneration` + `miss`) against exact CPU references on both adapters.
2. **`entry459_dxil_lib_6_5_dxr6_procedural_sphere_gpu_e2e`**: Compiled a hand-assembled binary DXIL `lib_6_5` container containing all 6 DXR stages (`RayGeneration`, `Intersection` with analytical unit-sphere AABB test and `reportHit`, `AnyHit` with dynamic `ignoreHit` and `acceptHitAndEndSearch`, `ClosestHit` with non-identity `ObjectToWorld`/`WorldToObject`/`HitKind`/`RayTCurrent`, `Miss` with `RayTMin`, and `Callable`) using multi-field `Payload`, `Attr`, and `CallData` structs and LLVM `bitcast` pointer round-trips. Executed 4 rays covering accepted hits, `ignoreHit` fallthrough to `Miss`, true AABB miss, and `Callable` execution on both adapters.
3. **`entry459_clip_discard_earlydepthstencil_sysvals_gpu_e2e`**: Verified `clip(scalar)`, `clip(vec4)`, and `discard`; `[earlydepthstencil]` proving all 64 depth-rejected left-half pixels skip UAV writes while all 64 passing right-half pixels write `1`; `SV_IsFrontFace` inversion across `front_ccw = false/true`; `SV_SampleIndex` on 4x MSAA (`sampleMask == 0xF` plus resolved average check); and `SV_PrimitiveID` across `ps_6_6` (`0, 1, 2, 3`), `gs_5_0` (`10, 13`), and `ms_6_5` (`40, 41`).
4. **`entry459_256_command_single_batch_stress_gpu_e2e`**: Executed exactly 256 commands in a single `execute_batch` submission chaining upload, compute, graphics, texture/buffer copy, barriers, and readback across both heap-backed placed and committed buffers and textures, confirming exact deterministic output (`[82, 116, 150, 184]` and matching texture RGBA readback) with zero descriptor pool exhaustion or barrier hazards.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `mesh=true rt=true sampleRate=true`):
  - `entry459_`: **4 passed, 0 failed, 0 ignored** (`0.76s`)
  - `entry458_`: **4 passed, 0 failed, 0 ignored** (`0.64s`)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true rt=true sampleRate=true`):
  - `entry459_`: **4 passed, 0 failed, 0 ignored** (`0.70s`)
  - `entry458_`: **4 passed, 0 failed, 0 ignored** (`0.32s`)
