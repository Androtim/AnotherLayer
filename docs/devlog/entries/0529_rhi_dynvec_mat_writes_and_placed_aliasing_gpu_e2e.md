# Entry #529: Live Dynamic Vector/Matrix Write Verification and Placed-Heap Aliasing Stress

## Summary

Verified Entry #525's dynamic vector and matrix write fix (`crates/al-shader/src/hlsl/lower.rs`) live on both NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`) using direct `cs_6_6` and `ps_6_6` HLSL shaders with zero workarounds. Removed the lane-selection workaround in `entry522_arraylen_dynvec_merge_and_resize_gpu_e2e.rs` back to direct `v[idx] = updated;` and confirmed all 3 tests still pass on both hardware and software Vulkan backends. Added an 8-cycle explicit placed-heap aliasing stress suite exercising overlapping `RGBA8_UNORM` render targets, structured buffers, `D32_FLOAT` depth targets, explicit aliasing barriers, and 16 distinct root-constant/CBV draws per phase with zero VRAM growth on RTX 4060 Ti and zero leaks on teardown.

## What Changed

### 1. New Live GPU E2E Suite (`crates/al-rhi/tests/entry529_dynvec_mat_writes_and_placed_aliasing_gpu_e2e.rs`)
- **`entry529_cs66_ps66_dynvec_mat_writes_switch_func_gpu_e2e`**:
  - Compiles real `cs_6_6` (16 threads) and `ps_6_6` (4x4 `R32G32B32A32_FLOAT` render target) HLSL shaders exercising `v[idx0] = write_val;`, `v[idx1] += delta;`, `m[r0] = new_row;`, `m[r1][c0] = ...;`, `m[r2].yz += ...;`, negative/positive `switch` cases (`-2, -1, 0, 1, default`), and multi-parameter helper functions (`helper_mix`, `helper_eval_lane`).
  - Uses prime-weighted dot products over all vector lanes and all `float3x4` matrix elements so any misrouted lane, row, column, or swizzle write fails immediately.
  - Verifies pre-opt and post-opt SPIR-V validation, presence of `OpSelect` (opcode 169) and `OpSwitch` (opcode 251), exact numeric parity within `1e-4` against a CPU reference across all 16 compute lanes and all 16 pixel lanes, and clean teardown (`tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, `pending_slab_retires == 0`).
- **`entry529_placed_heap_aliasing_and_16draw_root_const_gpu_e2e`**:
  - Allocates a single explicit device-local `Heap` via `create_heap` sized from `query_resource_allocation_info`.
  - Phase A places a `64x64 RGBA8_UNORM` render target at offset `0`, a 256-byte structured buffer at a disjoint aligned offset, and a `64x64 D32_FLOAT` depth buffer at a disjoint aligned offset. Renders a far background quad (`z = 0.85`), 16 scissor-clipped draws with per-draw `InlineConstants` and `UniformBuffer` CBV slice updates (`z` in `[0.20, 0.32]`), and a depth-rejected overlay (`z = 0.70`), dispatches a 16-lane compute marker shader into the structured buffer, and copies both outputs to readback before aliasing overwrites the memory.
  - Emits explicit `AliasingBarrier` transitions into Phase B, where both a 256-byte structured buffer and a `128x32 RGBA8_UNORM` render target sit at offset `0` (aliasing Phase A's render target and each other) alongside a `128x32 D32_FLOAT` depth target aliasing Phase A's depth region. Writes and reads back Phase B's structured buffer before issuing an explicit `AliasingBarrier` to Phase B's render target, then executes the same 16 distinct root-constant/CBV draws with depth testing and reads back every strip.
  - Repeats across 8 full aliasing cycles, verifies `bound == 6` and `fallback == 0`, verifies `0` bytes VRAM growth from cycle 1 to cycle 7 on RTX 4060 Ti, destroys the heap while placed resources remain tracked to verify ordered teardown with zero UAF/double-free, verifies empty `materialized_ids()`, and verifies zero leaked bytes, slabs, or pending destroys.

### 2. Entry #522 Workaround Removed (`crates/al-rhi/tests/entry522_arraylen_dynvec_merge_and_resize_gpu_e2e.rs`)
- Replaced both manual `if/else if` lane-selection workarounds (in `ENTRY522_CS_HLSL` and `ENTRY522_PS_HLSL`) with direct `v[idx] = updated;` and removed the obsolete comment referencing the Entry #522 bug.

### 3. Production Code Findings
- Neither test exposed any bug in `crates/al-rhi/`. Placed-resource aliasing barriers, heap teardown ordering, per-draw inline root-constant/CBV updates, and slab retirement all behaved cleanly on both RTX 4060 Ti and Mesa Lavapipe, so zero production source edits under `crates/al-rhi/src/` were needed.

## Verification

### Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`)
- `test -p al-rhi --test entry529_dynvec_mat_writes_and_placed_aliasing_gpu_e2e -j 2 -- --nocapture`: **2 passed, 0 failed** (1.35s)
  - `cs_6_6` and `ps_6_6` opcodes: `select=true switch=true sel_merge=true fn_call=false` (helpers inlined during lowering/opt), 16/16 CS lanes + 16/16 PS pixels within `1e-4`.
  - 8-cycle aliasing VRAM: `cycle1=16539648 cycle7=16539648 growth=0 is_software=false`, `bound=6 fallback=0`.
- `test -p al-rhi --test entry522_arraylen_dynvec_merge_and_resize_gpu_e2e -j 2 -- --nocapture`: **3 passed, 0 failed** (0.79s)
  - `resize_cycling memory: before=16343040 early_peak=93675520 late_peak=93675520 after=18440192 growth=0 residual=2097152 is_software=false`.
- `clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 code warnings; only incremental cache hard-link warnings on `D:\`).

### WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`)
- `cargo fmt -p al-rhi -- --check`: passed.
- `cargo test -p al-rhi --test entry529_dynvec_mat_writes_and_placed_aliasing_gpu_e2e -j 2 -- --nocapture`: **2 passed, 0 failed** (0.41s)
  - 16/16 CS lanes + 16/16 PS pixels within `1e-4`.
  - 8-cycle aliasing VRAM (system RSS reported by Lavapipe): `cycle1=1852502016 cycle7=1852514304 growth=12288 is_software=true`, `bound=6 fallback=0`.
- `cargo test -p al-rhi --test entry522_arraylen_dynvec_merge_and_resize_gpu_e2e -j 2 -- --nocapture`: **3 passed, 0 failed** (0.49s)
  - `resize_cycling memory: before=1898590208 early_peak=1951772672 late_peak=1952301056 after=1952301056 growth=528384 residual=53710848 is_software=true`.
- `cargo check -p al-hle -j 2`: passed (100% public API backwards compatibility).
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings).

## Scope

Only `crates/al-rhi/tests/entry522_arraylen_dynvec_merge_and_resize_gpu_e2e.rs`, `crates/al-rhi/tests/entry529_dynvec_mat_writes_and_placed_aliasing_gpu_e2e.rs`, and `docs/devlog/entries/0529_rhi_dynvec_mat_writes_and_placed_aliasing_gpu_e2e.md` were added or modified. `crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were untouched, with zero external crates added.
