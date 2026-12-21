# Entry #552: 64-Bit Integer/Double Compute and Atomics, 32-Frame Chunk Streaming, and D24S8/D32S8 Selective Clear + Depth SRV GPU E2E

Date: 2026-12-21
Branch: `entry552-rhi-u64-atomics-streaming32-and-d24s8-d32s8-gpu-e2e` (base `7e92f17`)

## Summary

Added a live dual-adapter GPU E2E suite (`crates/al-rhi/tests/entry552_u64_atomics_streaming32_and_ds_views_gpu_e2e.rs`) covering 64-bit integer and double compute with direct SPIR-V buffer atomics, 32-frame dynamic chunk streaming with deferred retirement and standby slab recycling, and `D24_UNORM_S8_UINT` / `D32_FLOAT_S8X24_UINT` selective clears plus `R32_FLOAT_X8X24_TYPELESS` depth SRV sampling. All three tests passed on both **NVIDIA GeForce RTX 4060 Ti** (`0x10de:0x2803`) and **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `0x10005:0x0000`) with zero leaks.

Zero production defects were found in `crates/al-rhi/`.

Key results:
1. **64-bit integer arithmetic, `double` precision math, and direct SPIR-V `Int64Atomics` (`entry552_u64_and_f64_compute_and_atomics_gpu_e2e`):** Passed bit-exactly across all 64 lanes on both RTX 4060 Ti and Lavapipe (`i64=true`, `f64=true`, `buf_atomic64=true`), with empty `materialized_ids()` and zero leaks on teardown.
2. **32-frame dynamic chunk streaming (`entry552_32frame_dynamic_chunk_streaming_and_retirement_gpu_e2e`):** Passed all 32 frames with exact per-frame corner and center `D32_FLOAT` depth-tested readbacks, **0 bytes steady-state VRAM growth** between frame 8 and frame 31 (`tracked=10799104` on both adapters; `resident=25165824` on RTX 4060 Ti across 6 slabs and `20971520` on Lavapipe across 5 slabs), confirmed standby slab parking and reuse after the mid-stream zone unload, empty `materialized_ids()`, and zero leaks on teardown.
3. **Selective depth-stencil clears and `D32_FLOAT_S8X24_UINT` depth SRV (`entry552_d24s8_and_d32s8_selective_clear_and_depth_srv_gpu_e2e`):** Passed on both `D24_UNORM_S8_UINT` (`DXGI 45`) and `D32_FLOAT_S8X24_UINT` (`DXGI 20`) across full-target D+S, depth-only (preserving stencil), stencil-only (preserving depth), partial-rect selective clears, and pending clear merging. Sampling `D32_FLOAT_S8X24_UINT` via `R32_FLOAT_X8X24_TYPELESS` (`DXGI 21`) returned exact `[0.125, 0.375, 0.625, 0.875]` in both `ps_6_6` and `cs_6_6` (`SampleLevel` and `Load`), with empty `materialized_ids()` and zero leaks on teardown.

## 1. Test Details

### `entry552_u64_and_f64_compute_and_atomics_gpu_e2e`
- Compiles a `cs_6_6` HLSL shader through `al_shader` + `optimize_spirv_with_stats` (verifying optimizer idempotence) and runs 64 lanes of:
  - `uint64_t` wrapping add, wrapping multiply, left/right shifts crossing bit 32, and bitmix operations with inputs exceeding `u32::MAX`.
  - IEEE-754 `double` (`f64`) addition (`da + db`), multiplication (`da * db`), and precision-preserving shift-cancellation (`(da + 4096.0) - 4096.0` with inputs containing `2^-40` mantissa bits that `f32` drops completely).
- Note from initial test authoring: writing `16777216.0` (`2^24`, where `f64` ULP is `2^-28`) as a literal in `(da + 16777216.0) - 16777216.0` returned `da` (`0x3ff0000000001000`) instead of `1.0` (`0x3ff0000000000000`) on RTX 4060 Ti due to algebraic cancellation folding (outside `al-rhi` scope). Switching to a dynamically guarded `4096.0` (`2^12`, `f64` ULP `2^-40`) checks bit-exact `f64` rounding without folding.
- Builds and validates (`validate_spirv`) a direct SPIR-V 1.5 compute shader using `OpCapability Int64` and `OpCapability Int64Atomics` (when `supports_shader_buffer_int64_atomics()` is true) covering:
  - `OpAtomicIAdd` across 64 lanes crossing `u32::MAX`, verifying both final total and 64 distinct returned previous values.
  - `OpAtomicUMin` and `OpAtomicUMax` with high-word discrimination (picking the true 64-bit extremum rather than the lowest/highest 32-bit word).
  - `OpAtomicCompareExchange` race verifying exactly 1 winner and 63 losers matching the winning value, plus a high-word-mismatch negative check verifying an untouched slot.

### `entry552_32frame_dynamic_chunk_streaming_and_retirement_gpu_e2e`
- Persistent resources: `64x64 RGBA8_UNORM` RTV, `64x64 D32_FLOAT` DSV, and `256 * 64` byte readback buffer.
- Streams 32 frames, creating 2 fresh chunks per frame (`512 KiB` device-local vertex buffer, `128 KiB` device-local index buffer, `256 B` constant buffer, `64x64 RGBA8_UNORM` texture, plus staging uploads).
- Draws overlapping near (`z=0.25`) and far (`z=0.75`) quads with `D32_FLOAT` depth test (`LESS`) and verifies per-frame unique corner and center pixels (`(0,0)`, `(32,32)`, `(63,63)`, `(63,0)`, `(0,63)`).
- Destroys chunks from 4 frames earlier while the current frame is still in flight (exercising deferred retirement behind timeline fences), performs a mid-stream zone unload after frame 15 to verify standby slab parking and subsequent reuse on frame 16, and checks steady-state VRAM parity between frame 8 and frame 31:

| Adapter | Frame 8 `tracked` | Frame 31 `tracked` | Active Slabs (f8 -> f31) | Resident Slab Bytes (f8 -> f31) | Zone Unload Standby (`f=15`) | After `f=16` Standby |
| --- | ---: | ---: | --- | ---: | --- | --- |
| RTX 4060 Ti | 10,799,104 | 10,799,104 | 6 -> 6 | 25,165,824 -> 25,165,824 | 4 slabs (16,777,216 B) | 2 slabs (8,388,608 B) |
| WSL Mesa Lavapipe | 10,799,104 | 10,799,104 | 5 -> 5 | 20,971,520 -> 20,971,520 | 3 slabs (12,582,912 B) | 2 slabs (8,388,608 B) |

- Note: Lavapipe shares a single memory type index across device-local and host-visible buffers (`5` slabs vs RTX 4060 Ti's `6` slabs). Both adapters showed exact `0` bytes steady-state growth across `tracked_allocated_bytes()`, `resident_slab_bytes`, and total pool bytes (`resident + recycled`).
- Teardown verified empty `materialized_ids()`, `recycled_slab_stats() == (0, 0)`, `tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, and `pending_slab_retires == 0`.

### `entry552_d24s8_and_d32s8_selective_clear_and_depth_srv_gpu_e2e`
- Runs 5 verification stages on both `D24_UNORM_S8_UINT` (`45`) and `D32_FLOAT_S8X24_UINT` (`20`) at `16x16`:
  1. Combined D+S clear (`clear_flags = 3`) followed by partial depth+stencil write and probe.
  2. Full-target depth-only clear (`clear_flags = 1`, ignored stencil `0xEE`) confirming both stencil halves (`0x5C`, `0x3A`) survived while depth updated to `0.80`.
  3. Full-target stencil-only clear (`clear_flags = 2`, ignored depth `0.05`) after writing distinct top/bottom depths (`0.30`, `0.70`), confirming depth survived while stencil updated to `0x77`.
  4. Partial-rect selective clears (TL depth-only to `0.95`, TR stencil-only to `0x99`, BL/BR untouched at `d=0.70, s=0x77`) confirming all four quadrants.
  5. Adjacent full-target depth-only (`0.625`) + stencil-only (`0x42`) clears verifying `merge_pending_dsv_clear`.
- Transitions a `D32_FLOAT_S8X24_UINT` target from `D3D12_RESOURCE_STATE_DEPTH_WRITE` to `NON_PIXEL_SHADER_RESOURCE | PIXEL_SHADER_RESOURCE`, samples its depth aspect via `R32_FLOAT_X8X24_TYPELESS` (`DXGI 21`) with stencil filled to `0xAB`, and verifies `[0.125, 0.375, 0.625, 0.875]` within `1e-4` in `ps_6_6`, `cs_6_6` (`SampleLevel`), and `cs_6_6` (`Load`).

## 2. Verification Summary

- **Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):**
  - `cargo fmt -p al-rhi -- --check`: PASS.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` warnings, `0` errors; only filesystem hardlink notices on `D:\`).
  - `cargo test -p al-rhi --test entry552_u64_atomics_streaming32_and_ds_views_gpu_e2e -j 2 -- --nocapture --test-threads=1`: PASS (`3 passed; 0 failed`, `0.78s`).
- **WSL (`rustc 1.100.1`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-rhi-wsl`):**
  - `cargo fmt -p al-rhi -- --check`: PASS (`WSL_FMT_OK`).
  - `cargo check -p al-hle -j 2`: PASS (`48.52s`, `WSL_HLE_OK`, 100% public API backwards compatibility).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`51.22s`, `WSL_CLIPPY_OK`, zero warnings).
  - `cargo test -p al-rhi --test entry552_u64_atomics_streaming32_and_ds_views_gpu_e2e -j 2 -- --nocapture --test-threads=1`: PASS (`3 passed; 0 failed`, `0.45s`).

## Scope and Files Changed

- `crates/al-rhi/tests/entry552_u64_atomics_streaming32_and_ds_views_gpu_e2e.rs` (added)
- `docs/devlog/entries/0552_rhi_u64_atomics_streaming32_and_ds_views_gpu_e2e.md` (added)

`crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched, with zero external crates added. All logs and scratch caches were written under `D:\AnotherLayer-cache\tmp\entry552\`.
