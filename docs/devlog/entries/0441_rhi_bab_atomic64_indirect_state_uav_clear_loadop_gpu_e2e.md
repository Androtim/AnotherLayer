# Entry #441: Live GPU E2E for ByteAddressBuffer 32/64-bit Atomics, Node64 Struct Atomics, Indirect State Signatures, ClearUAV, and Split Dynamic Rendering LoadOp/StoreOp

- Date: 2026-12-20
- Branch: `entry441-rhi-bab-atomic64-indirect-rootconst-vb-ib-gpu-e2e` (base `14860e8`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0441_rhi_bab_atomic64_indirect_state_uav_clear_loadop_gpu_e2e.md` only (0 external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Audited `crates/al-rhi/src` for indirect draw/dispatch state changes, `ClearUnorderedAccessViewUint`/`ClearUnorderedAccessViewFloat` (`ClearTextureRegion` and `FillBuffer`), non-zero offset sub-box copies, and split dynamic rendering `LoadOp`/`StoreOp` handling. Added a 4-test live GPU E2E suite in [entry441_bab_atomic64_indirect_state_uav_clear_loadop_gpu_e2e.rs](../../../crates/al-rhi/tests/entry441_bab_atomic64_indirect_state_uav_clear_loadop_gpu_e2e.rs) covering Entry #439's 32-bit and 64-bit `RWByteAddressBuffer` atomics plus mixed-struct `RWStructuredBuffer<Node64>` atomics across `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5`, indirect state-changing command patterns, multi-dimension `ClearUAV` with sub-box copies, and 3-pass split dynamic rendering color+depth preservation. Verified `entry441_`, `entry438_`, and tightened `entry434_` (from `14860e8`) all pass 4/4 on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**. No defects in `crates/al-rhi/src` were uncovered.

## Audit Notes

- `crates/al-rhi/src/d3d12_vk_exec/indirect.rs` and `submit.rs`: `record_draw_indirect` and `record_draw_indexed_indirect` correctly validate stride/offsets and invoke `vkCmdDrawIndirectCount`/`vkCmdDrawIndexedIndirectCount` when `count_buf_id` is supplied, tracking `last_bound_ib` across `(buffer, offset, index_type)` and `last_bound_vbs` across `(buffer, offset)` while routing stride changes into the graphics pipeline cache key.
- `crates/al-rhi/src/d3d12_vk_exec/descriptors.rs`: `descriptors_match_cached` compares `D3d12ExecResolvedBinding::InlineConstants` word slices verbatim so per-draw root constant changes always trigger fresh inline UBO allocation and descriptor updates.
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs` and `ffi.rs`: `record_clear_texture_region` restricts full `vkCmdClearColorImage` clears to the targeted `mip_slice` and `array_slice` and restricts sub-box clears via `encode_dxgi_clear_texel` + `vkCmdCopyBufferToImage` while preserving sibling array slices and outer 3D z-slices; `record_fill_buffer` dispatches uniform 32-bit words via `vkCmdFillBuffer` and falls back to staging copies for distinct 4-component `uint4`/`float4` patterns.
- **Follow-up note outside `al-rhi` scope**: `D3d12ExecCommand::DispatchIndirect` does not yet carry a `count_buf_id`/`count_offset`/`max_count`/`stride` tuple (and `crates/al-hle/src/d3d12_com.rs:5117` currently expands pure indirect `Dispatch` loops over `0..max_count` without consulting `count_res_id`). Extending that requires coordinated edits in `al-hle` and `al-rhi`, so it is left untouched per scope.

## Test Coverage

1. `entry441_bab_atomic32_atomic64_node64_all_stages_gpu_e2e`:
   - Exercises all 9 32-bit `RWByteAddressBuffer` atomics (`InterlockedAdd`, `And`, `Or`, `Xor`, `Min`, `Max`, `Exchange`, `CompareStore`, `CompareExchange`) plus 64-bit `RWByteAddressBuffer` atomics (`*64` and unsuffixed SM 6.6 `InterlockedMax`) and mixed 32/64-bit `RWStructuredBuffer<Node64>` struct-field atomics (verifying 8-byte alignment and untouched `tag`/`pair64.x` fields) across `cs_6_6`, `ps_6_6`, `ms_6_5`, and DXR `lib_6_5`, cleanly gated on `supports_shader_int64`, `supports_shader_buffer_int64_atomics`, `supports_mesh_shader`, and `ray_tracing_pipeline`.
   - Verifies both returned `old_*` outputs and final mutated buffers match the CPU reference bit-exact across all 4 stages for both 32-bit and 64-bit suites on both adapters.
2. `entry441_execute_indirect_state_rootconst_vb_ib_count_gpu_e2e`:
   - Chains `DrawIndexedIndirect` calls with per-draw `InlineConstants` updates, `SetVertexBuffers` swaps (distinct buffer, non-zero offset, 16-byte vs 32-byte stride), and `SetIndexBuffer` swaps (`R16_UINT` at offset 4 and `R32_UINT` at offset 8).
   - Verifies `CountBuffer` clamping with padded 32-byte stride and non-zero `arg_offset`/`count_offset` across `count = 0` (0 draws), `count = 2` (`max_count = 4`, strictly 2 draws), and `count = 6` (`max_count = 3`, clamped strictly to 3 draws), followed by chained `DispatchIndirect` at non-zero offsets for active `(3,1,1)` and zero-group `(0,1,1)` dispatches.
3. `entry441_clear_uav_2d_array_3d_bab_and_subbox_copies_gpu_e2e`:
   - Runs a single `execute_batch` combining `ClearTextureRegion` (UINT and FLOAT) across `Texture2D` (`R32G32B32A32_UINT`, `R32G32B32A32_FLOAT`), `Texture2DArray` (3 slices each in `R8G8B8A8_UNORM` and `R8G8B8A8_UINT`, single sub-slice clear preserving sibling slices), `Texture3D` (`8x8x4` `R8G8B8A8_UNORM` z sub-box preserving `z=0` and `z=3`), and `RWByteAddressBuffer` `FillBuffer` (uniform 32-bit word, distinct `uint4`, distinct `float4` with untouched guards), paired with disjoint and overlapping non-zero offset `CopyBufferRegion` and `CopyTextureToTextureRegion` sub-boxes (2D, 2DArray slice-to-slice, and 3D sub-box).
4. `entry441_split_dynamic_rendering_loadop_storeop_color_depth_gpu_e2e`:
   - Executes 3 separate dynamic rendering passes on `32x32` `R8G8B8A8_UNORM` color and `D32_FLOAT` depth targets separated by explicit compute/barrier splits and mid-batch `CopyTextureToBuffer` snapshots: Pass 1 (`Clear+Store`) -> Pass 2 (`Load+Store`, depth test `LESS`, depth write ON) -> Pass 3 (`Load+Store`, depth test `LESS`, depth write OFF).
   - Verifies 1024/1024 pixels for both Pass 2 snapshot and Pass 3 final color (exact RGBA8) and depth (`<= 1e-5` `f32`).

## Verification

- Toolchains: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`) and WSL Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `int64=true`, `buf_atom64=true`, `mesh=true`, `rt_pipe=true`):
  - `entry441_`: **4 passed, 0 failed, 0 ignored** (0.69s)
  - `entry438_`: **4 passed, 0 failed, 0 ignored** (1.22s)
  - `entry434_`: **4 passed, 0 failed, 0 ignored** (0.99s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `int64=true`, `buf_atom64=true`, `mesh=true`, `rt_pipe=true`):
  - `entry441_`: **4 passed, 0 failed, 0 ignored** (0.97s)
  - `entry438_`: **4 passed, 0 failed, 0 ignored** (0.26s)
  - `entry434_`: **4 passed, 0 failed, 0 ignored** (0.59s)
- Scope check: only `crates/al-rhi/tests/entry441_bab_atomic64_indirect_state_uav_clear_loadop_gpu_e2e.rs` and `docs/devlog/entries/0441_rhi_bab_atomic64_indirect_state_uav_clear_loadop_gpu_e2e.md` added; zero changes outside allowed scope.
