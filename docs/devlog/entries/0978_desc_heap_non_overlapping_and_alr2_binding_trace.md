# Entry #978: Monotonic Descriptor-Heap Handle Space, `AL_LOG_ALR2_BINDINGS=1` & Live Vulkan 1.4 Quad Verification

**Date:** 2027-01-02
**Branch:** `fix/entry978-desc-heap-overlap-and-alr2-trace`
**Milestone:** D3D12 Descriptor-Heap Handle Allocation & ALR2 Runtime Diagnostics

## Root Cause

1. **Descriptor-heap handle-space overlap (`crates/al-hle/src/d3d12_com.rs`):**
   `d3d12_dev_create_descriptor_heap_impl` previously derived virtual handle bases as `0xDEAD_0000_0000 | (id << 20)` and `0xBEEF_0000_0000 | (id << 20)` (a fixed `1 MiB` stride per heap, or only `32,768` 32-byte descriptors). Modern engines routinely allocate CBV_SRV_UAV heaps with over one million descriptors (for example, `0x130000` descriptors = `38 MiB`), causing the handle range of a large heap to overlap subsequent RTV, DSV, and Sampler heaps in the same `0xDEAD_` / `0xBEEF_` address space.

2. **High-register stage-offset misclassification (`crates/al-hle/src/d3d12_com.rs`):**
   When a graphics root signature declares a high-register binding (such as root constants at `r=500`) or an ALR2 fallback binding (`501`/`502`), `sb.spirv_binding % 1000` exceeded `DS_SPIRV_BINDING_OFFSET` (`500`). Under stage-restricted root-parameter visibility (such as `VERTEX`-only), `build_bound_slots_for_bindings` misclassified those VS bindings as Domain Shader bindings instead of computing the actual stage shift relative to `sb.register`.

3. **Runtime ALR2 binding visibility:**
   There was no opt-in diagnostic trace to verify once per unique ALR2 PSO whether `alr2_vs_vb0` and every shader binding resolved to live resources or fell through to dummy buffers/textures at draw/dispatch time.

## Fix

1. **Monotonic non-overlapping descriptor-heap allocator (`crates/al-hle/src/d3d12_com.rs`):**
   - Added `next_desc_heap_cpu_offset` and `next_desc_heap_gpu_offset` (initialized at `0x0010_0000`) plus `BridgeState::alloc_desc_heap_handles`.
   - Each new descriptor heap advances both monotonic offsets by `align_up_u64_saturating(span_bytes.max(0x0010_0000), 0x0010_0000)` using saturating arithmetic so no two descriptor heaps can overlap at any descriptor count (`1M+` descriptors supported).
   - Audited all `0xDEAD`/`0xBEEF` and shift lookups across `crates/al-hle/src/d3d12_com*.rs`; `resolve_gpu_descriptor_to_cpu` and `descriptor_table_slot_in_bounds` operate directly on each heap's `(cpu_start, gpu_start, num_descriptors)` span.

2. **Opt-in `AL_LOG_ALR2_BINDINGS=1` runtime binding trace (`crates/al-hle/src/d3d12_com.rs`):**
   - Added `alr2_vs_stride_bytes` on `PipelineStateEntry` and `logged_alr2_binding_psos` on `BridgeState`.
   - When `AL_LOG_ALR2_BINDINGS=1` is set (off by default), logs once per unique ALR2 PSO on first `DrawInstanced`, `DrawIndexedInstanced`, `ExecuteIndirect`, or `Dispatch`: `pso_key`, `vs_is_alr2`, `has_alr2_vs_vb0`, `alr2_vs_vb0_binding`, `vs_stride_bytes`, `active_vb_views[0]` `(rid, offset, size, stride)`, `cur_ib` `(rid, offset, size, fmt)`, `rtv0`, `dsv`, `dsv_format`, and every `sb` in `pso.bindings` with its stage and live `(rid, off, size)` / resource resolution or `FALLBACK(dummy_buf|dummy_tex|dummy_sampler)`.

3. **High-register stage-offset inference (`crates/al-hle/src/d3d12_com.rs`):**
   - Added `infer_stage_binding_offset` so bindings with `sb.register >= PS_SPIRV_BINDING_OFFSET` compute their stage offset as `(sb.spirv_binding % 1000).saturating_sub(sb.register % 1000)`, keeping VS/PS root-parameter visibility matching accurate for high register numbers and ALR2 fallback slots.

4. **Unit & live Vulkan 1.4 verification tests (`crates/al-hle/src/d3d12_com_alr2_tests.rs`):**
   - Added `desc_heap_giant_span_has_zero_overlap_and_exact_handle_resolution` verifying zero CPU/GPU overlap across a `0x130000`-descriptor CBV_SRV_UAV heap followed by RTV, DSV, and Sampler heaps, exact resolution at offsets `0x10_0000`, `0x20_0000`, and `0x130000 * 32 - 32`, out-of-bounds rejection, and `format_alr2_binding_trace` output.
   - Added `alr2_gfx_full_quad_sbuffer_and_mubuf_offen_renders_non_black_rgba8_on_vulkan` executing an end-to-end ALR2 graphics pipeline (`p0: DT[SRV(r=2,s=1,o=0), CBV(r=0,s=1,o=1)]` + `p1: Const(r=500)` + `alr2_vs_vb0` + `V_ADD_NC_U32 v0, s2, v0` + `MTBUF fmt=0x38` + both `S_BUFFER_LOAD_DWORDX16` on a 64B CBV and `MUBUF offen=1` on a 1536B CBV with `VERTEX`-only root visibility + `V_FMA_MIXLO_F16`/`V_FMA_MIXHI_F16` + compressed `EXP` + `DrawIndexedInstanced(R16_UINT)` with `dsv != null, dsv_format = 0, DepthEnable = false`) on real Vulkan 1.4 hardware and verifying the readback `RGBA8_UNORM` center pixel matches `(0.1255, 0.1255, 0.1725, 1.0)`.

## Verification

- **Windows GNU (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib alr2 -j 3`: PASS (14 passed, 0 failed, including live RTX 4060 Ti Vulkan 1.4 readback).
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib d3d12_com -j 3`: PASS (67 passed, 0 failed).
- **WSL Linux (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-hle --lib alr2 -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
