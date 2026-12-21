# Entry 0522: `al-rhi` Timestamp Test Fix, Entry #521 Live GPU E2E, and 24-Cycle Multi-Resolution Resize Stress

Date: 2026-12-21
Branch: `entry522-rhi-timestamps-test-fix-linalg-e2e-and-resize-stress` (base `45e4784`)

## Summary

Entry #522 resolved the stale unit-test assertion in `crates/al-rhi/src/d3d12_vk_exec/timestamps.rs` (bringing the full RTX 4060 Ti `al-rhi --lib` suite to **301 passed, 0 failed**), verified `memory.rs` resolution-switch VRAM reclamation live on RTX 4060 Ti and documented why Mesa Lavapipe differs (host-RAM heap reporting and allocator arena retention), and added live GPU end-to-end coverage across both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe** for Entry #521's hardened SPIR-V opcodes and 24-cycle `1080p`/`1440p`/`4K`/`720p` render-target and depth-buffer resize stress.

During live GPU testing, Entry #522 also uncovered a real pre-existing bug in `crates/al-shader/src/hlsl/lower.rs` (left untouched due to strict non-overlap scope): dynamic vector element writes (`v[idx] = ...`) silently fall back to `.unwrap_or(0)` and overwrite lane `0` for every non-constant index.

## 1. Timestamp Test Fix (`timestamps.rs:1242`)

After Entry #511 enabled direct GPU-side 64-bit `vkCmdCopyQueryPoolResults` into host-visible `READBACK` buffers for adapters with `timestampValidBits >= 64` (`submit.rs:2647-2692`), `live_vulkan_gpu_timestamps_measure_real_non_synthetic_gpu_work` still asserted `out.resolved_queries.len() == 1`.

Updated the test to verify both paths:
- When `valid_bits >= 64`: asserts `out.resolved_queries.is_empty()` and checks the GPU-resolved little-endian `u64` timestamps directly in `out.readback_buffers[0].1` (`rb_t1 > rb_t0`, `gpu_ms > 0.001`, and not stuck at synthetic `0.12`/`0.125` ms).
- When `valid_bits < 64`: preserves the CPU `resolved_queries` assertions and readback parity check.
- Unconditionally exercises the masked CPU fallback path by calling `resolve_pending_queries` with `valid_bits: 36` on the live written query heap (`aligned_dst_offset: 16`), verifying that no bits outside `valid_timestamp_mask(36)` remain set and that the destination readback buffer bytes match `(rb_t0 & mask36, rb_t1 & mask36)`.

Result: **4 passed, 0 failed** on both RTX 4060 Ti (`2.48s`) and Mesa Lavapipe (`0.13s`), and **301 passed, 0 failed** across the entire RTX 4060 Ti `al-rhi --lib` suite (`62.03s`).

## 2. `memory.rs:5697` Resolution-Switch Investigation

Confirmed `resolution_switch_dedicated_rt_cycles_reclaim_vram_without_growth_or_budget_collapse` passes cleanly on RTX 4060 Ti (`1.32s`, plus inside the full 301-test lib run) with zero assertion changes.

On WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`), `query_memory_budget()` reports system-wide host RAM rather than isolated discrete VRAM, and process RSS retains allocator/JIT arenas after resource teardown (`before=1,852,383,232`, `after=1,908,477,952`, `residual=56,094,720` bytes in the 24-cycle resize test, while `tracked_allocated_bytes() == 0` and `active_slab_count == 0`).

## 3. Live GPU E2E Suite (`entry522_arraylen_dynvec_merge_and_resize_gpu_e2e.rs`)

Added three live GPU tests verified on both RTX 4060 Ti and Mesa Lavapipe:

1. **`entry522_cs66_ps66_arraylen_dynvec_linalg_merge_gpu_e2e`**:
   - Compiles real `cs_6_6` and `ps_6_6` HLSL shaders (pre-opt and post-opt `validate_spirv` + `optimize_spirv_with_stats`) exercising `RWStructuredBuffer::GetDimensions` (`OpArrayLength`, verified present in both modules), dynamic vector reads (`v[idx]`), `transpose(float2x3)`, `dot`, outer-product terms, and nested `switch`/`if`/`for`/`while` structured merges (`OpSelectionMerge` and `OpLoopMerge`, verified present in both modules).
   - Checks all 8 lanes against exact CPU references within `1e-4`, destroys all resources, waits idle, evicts, and asserts `tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, and `pending_slab_retires == 0`.
2. **`entry522_direct_spirv_dynvec_and_linalg_gpu_e2e`**:
   - Builds a valid SPIR-V 1.3 compute shader directly executing `OpArrayLength` (68), `OpVectorExtractDynamic` (77), `OpVectorInsertDynamic` (78), `OpTranspose` (84), `OpVectorTimesScalar` (142), `OpMatrixTimesScalar` (143), `OpOuterProduct` (147), and `OpDot` (148) through `validate_spirv`, `optimize_spirv_with_stats`, and live Vulkan dispatch.
   - Verifies exact numeric output (`[ext, ext * 5.0, 36.0, 18.0]` within `1e-4`) across all 4 lanes and zero leaks on teardown.
3. **`entry522_multires_1080p_1440p_4k_resize_cycling_gpu_e2e`**:
   - Runs 24 rapid render-target (`RGBA8_UNORM`) and depth-buffer (`D32_FLOAT`) resize cycles alternating `1920x1080` -> `2560x1440` -> `3840x2160` -> `1280x720`, paired with per-cycle slab-backed device-local (`1 MiB`) and upload (`512 KiB`) buffers.
   - Executes live depth-tested rendering (far magenta pass at `z = 0.8`, surviving cycle-encoded corner gradient at `z = 0.2`, rejected yellow pass at `z = 0.5` under `D3D12_CMP_LESS`) and copies all 4 corners (`(0,0)`, `(w-1,0)`, `(0,h-1)`, `(w-1,h-1)`) via `CopyTextureToTextureRegion` + `CopyTextureToBuffer` for exact `+-1` UNORM byte checks.
   - Asserts standby slab pool entry and reuse across resize cycles, trims standby slabs under critical pressure, and verifies `recycled_slab_stats() == (0, 0)`, `tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, and `pending_slab_retires == 0`.
   - Memory telemetry:
     - **RTX 4060 Ti:** `before=16,343,040`, `early_peak=93,675,520`, `late_peak=93,675,520`, `after=18,440,192`, **`growth=0` bytes**, **`residual=2,097,152` bytes** (`2 MiB`).
     - **Mesa Lavapipe (host RAM):** `before=1,852,383,232`, `early_peak=1,901,654,016`, `late_peak=1,908,477,952`, `after=1,908,477,952`, `growth=6,823,936`, `residual=56,094,720`.

## 4. Exposed `al-shader` Finding (For Entry #523)

Live GPU execution of `v[idx] = picked + gB.x;` in `cs_6_6` exposed a silent miscompile in `crates/al-shader/src/hlsl/lower.rs:8106-8119`:

```rust
LValue::Regs {
    ty: Ty::Vec(elem, n),
    regs,
    mask: None,
} => {
    let i = eval_const_i64(idx_expr)
        .unwrap_or(0)
        .clamp(0, i64::from(n) - 1) as u8;
    ...
}
```

Any non-constant vector element write in SM5/SM6 HLSL falls back to `.unwrap_or(0)` and overwrites lane `0` instead of `idx` (e.g., lane 0 with `idx=1` produced `0.6550001` instead of `-1.6550003`, matching `v[0]` overwritten with `1.70`, while lanes 3 and 7 with `idx=0` matched exactly). Dynamic matrix row writes at `crates/al-shader/src/hlsl/lower.rs:8089-8105` share the same `.unwrap_or(0)` pattern. Dynamic vector reads (`float picked = v[idx];`) worked accurately across all lanes.

Because Entry #522 is strictly scoped to `crates/al-rhi/`, `crates/al-shader/` was left untouched; `entry522_cs66_ps66_arraylen_dynvec_linalg_merge_gpu_e2e` temporarily uses an explicit lane-select write with a comment pointing to `lower.rs:8106-8119` so Entry #523 can fix it cleanly and switch back to `v[idx] = updated;`.

## Verification Summary

- **Windows GNU (`rustc 1.98.1-x86_64-pc-windows-gnu`, RTX 4060 Ti, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):**
  - `cargo fmt -p al-rhi -- --check`: PASS.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` warnings/errors).
  - `cargo test -p al-rhi --lib -j 2 -- --test-threads=1`: **301 passed, 0 failed** (`62.03s`).
  - `cargo test -p al-rhi --test entry522_arraylen_dynvec_merge_and_resize_gpu_e2e -j 2 -- --nocapture --test-threads=1`: **3 passed, 0 failed** (`0.85s`).
- **WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, Mesa Lavapipe `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt -p al-rhi -- --check`: PASS.
  - `cargo check -p al-hle -j 2`: PASS (100% public API backwards compatibility confirmed).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` warnings/errors).
  - `cargo test -p al-rhi --test entry522_arraylen_dynvec_merge_and_resize_gpu_e2e -j 2 -- --nocapture --test-threads=1`: **3 passed, 0 failed** (`0.62s`).
  - `cargo test -p al-rhi --lib timestamps::tests -j 2 -- --nocapture --test-threads=1`: **4 passed, 0 failed** (`0.13s`).

## Scope and Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/timestamps.rs` (modified)
- `crates/al-rhi/tests/entry522_arraylen_dynvec_merge_and_resize_gpu_e2e.rs` (added)
- `docs/devlog/entries/0522_rhi_timestamps_fix_arraylen_dynvec_and_resize_e2e.md` (added)

`crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. All logs and temp artifacts were kept under `D:\AnotherLayer-cache\tmp\entry522\`.
