# Entry #444: GPU-Driven DispatchIndirect Count Buffer and Live GPU E2E for groupshared 64-bit Atomics, Gather Parity, and Binary DXIL Bindless/WMP f64

- Date: 2026-12-20
- Branch: `entry444-rhi-groupshared-atomic64-gather-dxil-bindless-dispatch-count-gpu-e2e` (base `df55563`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0444_rhi_groupshared_atomic64_gather_dxil_dispatch_count_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Closed Entry #441's `al-rhi` follow-up by adding GPU-driven count-buffer support for `DispatchIndirect` via a new `D3d12ExecCommand::DispatchIndirectCounted` variant (leaving `D3d12ExecCommand::DispatchIndirect` untouched so existing callers in `al-hle` continue compiling without edits). Added a 4-test live GPU E2E suite in [entry444_groupshared_atomic64_gather_dxil_dispatch_count_gpu_e2e.rs](../../../crates/al-rhi/tests/entry444_groupshared_atomic64_gather_dxil_dispatch_count_gpu_e2e.rs) verifying Entry #443's `groupshared` 64-bit atomics, `Gather*`/`GatherCmp*` parity across all 4 dimensions and 4 stages, binary DXIL `cs_6_6`/`ps_6_6` bindless `select` + sparse gather + IEEE-754 `f64` `WaveMultiPrefix*` sum/product, and `DispatchIndirectCounted` clamping and offset handling. All 4 `entry444_` tests and all 4 `entry441_` tests passed on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**.

## Changes

1. **GPU-driven `DispatchIndirectCounted` (`crates/al-rhi/src/d3d12_vk_exec/{types.rs, mod.rs, memory.rs, descriptors.rs, indirect.rs, submit.rs}`)**:
   - Added `D3d12ExecCommand::DispatchIndirectCounted` with `count_buf_id`, `count_offset`, `max_count`, and `stride` matching `DrawIndirect`/`DrawIndexedIndirect`.
   - Added a cached SPIR-V 1.3 pre-clamp compute pass (`build_dispatch_count_preclamp_spirv` / `ensure_dispatch_count_preclamp_pipe`) that reads `min(count_buf[count_word], max_count)`, copies active `(x, y, z)` entries from `arg_buf` with arbitrary 4-byte-aligned `arg_offset`/`count_offset` (base aligned down to 256 bytes for Vulkan `minStorageBufferOffsetAlignment` guarantees) and padded `stride`, and zeroes inactive slots `(0, 0, 0)` into a fence-retired transient storage+indirect buffer (`alloc_transient_indirect_storage_buffer`).
   - Emits `VkBufferMemoryBarrier2` dependencies before and after the pre-clamp pass (handling same-buffer `arg_buf_id == count_buf_id` safely) and invalidates cached compute pipeline/descriptor state before binding the user PSO.
   - Extracted `alloc_single_descriptor_set` in `descriptors.rs` to share overflow-safe descriptor pool allocation between user bindings and the pre-clamp pass.
   - Accounted for the pre-clamp descriptor set in `accumulate_descriptor_pool_budget` and `scan_uav_ids`, and cleaned up cached Vulkan handles in `D3d12VkExecutor::Drop`.

2. **Live GPU E2E Suite (`crates/al-rhi/tests/entry444_groupshared_atomic64_gather_dxil_dispatch_count_gpu_e2e.rs`)**:
   - `entry444_groupshared_atomic64_cs_ms_as_gpu_e2e`: Exercises all 9 `groupshared` 64-bit atomic operations (`InterlockedAdd64`, `Min64`, `Max64`, `And64`, `Or64`, `Xor64`, `Exchange64`, `CompareExchange64`, `CompareStore64`) on `uint64_t` and `int64_t` scalars, arrays, and mixed `GsNode64` struct fields across `cs_6_6`, `ms_6_5`, and `as_6_5` (including task-to-mesh payload echo and untouched struct `tag` checks).
   - `entry444_gather_gathercmp_parity_all_dims_stages_gpu_e2e`: Exercises `GatherRed`, `GatherGreen`, `GatherBlue`, `GatherAlpha`, and `GatherCmpRed` with constant `int2` offsets, dynamic `int2` offsets, and 4-offset constant overloads across `Texture2D`, `Texture2DArray`, `TextureCube`, and `TextureCubeArray` in `cs_6_6`, `ps_6_6`, `ms_6_5`, and DXR `lib_6_5`. Runs sparse status + `CheckAccessFullyMapped` on hardware GPUs and non-sparse overloads on Mesa Lavapipe (vendor `0x10005`), avoiding Lavapipe's known LLVM 21.1.8 SIGSEGV on `OpImageSparseGather` against non-sparse `VkImage`s (same driver quirk documented in Entry #386).
   - `entry444_binary_dxil_cs66_ps66_bindless_gather_wmp_f64_gpu_e2e`: Builds binary DXIL `cs_6_6` and `ps_6_6` containers (with `ISGN`/`OSGN` signature chunks for `ps_6_6` MRT outputs) exercising SM 6.6 `ResourceDescriptorHeap` dynamic `select`, `SamplerDescriptorHeap`, sparse `GatherGreen`/`GatherCmpRed` with `CheckAccessFullyMapped`, and true 64-bit IEEE-754 `f64` (`1.0 + 2^-30`, rounds to `1.0` in `f32`) `WaveMultiPrefixSum` and `WaveMultiPrefixProduct`. Compares raw 64-bit `u64` IEEE-754 bit patterns against CPU reference across every lane and pixel using `WaveMultiPrefixBitCount` (wave32 on RTX 4060 Ti, wave8 on Lavapipe). On Lavapipe, backs both textures with real reserved sparse 2D tiles via `create_reserved_resource`, `create_heap`, and `update_tile_mappings` so the exact same sparse DXIL containers run live on both adapters.
   - `entry444_dispatch_indirect_counted_offsets_clamp_gpu_e2e`: Verifies `count = 0`, partial `count = 2/4`, over-max clamp `count = 6 -> 3`, GPU-written count buffer in the same batch with `arg_offset = 276` and `count_offset = 268` (`> 256`), non-zero `< 256` offsets with padded 32-byte stride, same-buffer args+count (`arg_buf_id == count_buf_id`), `count_buf_id = None` fallback, and clean no-ops for unaligned offset or `max_count = 0`.

## Follow-up Note Outside `al-rhi` Scope

- `crates/al-shader/src/hlsl/dx12u_spirv.rs` emits `OpImageSparseGather`/`OpImageSparseDrefGather` and stores the raw residency code into `out uint status`, but does not yet implement the `CheckAccessFullyMapped` intrinsic (unlike `intrinsics.rs` for `cs_6_6`/`ps_6_6`), failing with `X3004: unknown function or intrinsic CheckAccessFullyMapped` on `ms_6_5` and `lib_6_5`. Test 2 verifies `CheckAccessFullyMapped` on `cs_6_6`/`ps_6_6` and raw `out uint status` on `ms_6_5`/`lib_6_5` until `dx12u_spirv.rs` adds it.
- Coordinating `crates/al-hle/src/d3d12_com.rs` to route pure indirect `ExecuteIndirect` `Dispatch` loops with a count buffer into `D3d12ExecCommand::DispatchIndirectCounted` can now land as a small follow-up in `al-hle`.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo check -p al-rhi -p al-hle -p al-runtime`: PASS (zero changes to `al-hle` or `al-runtime`)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `int64=true`, `shared_atom64=true`, `f64=true`, `mesh=true`, `task=true`, `rt=true`, `residency=true`):
  - `entry444_`: **4 passed, 0 failed, 0 ignored** (0.83s; `cs_max_rank=31`, `ps_max_rank=31`, `got=[0, 0, 3, 4, 6, 10, 3, 4, 3, 4, 6, 10, 0, 0]`)
  - `entry441_`: **4 passed, 0 failed, 0 ignored** (0.71s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `int64=true`, `shared_atom64=true`, `f64=true`, `mesh=true`, `task=true`, `rt=true`, `residency=true`):
  - `entry444_`: **4 passed, 0 failed, 0 ignored** (0.71s; `cs_max_rank=7`, `ps_max_rank=7`, `got=[0, 0, 3, 4, 6, 10, 3, 4, 3, 4, 6, 10, 0, 0]`)
  - `entry441_`: **4 passed, 0 failed, 0 ignored** (0.17s)
