# Entry #945: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-rhi::d3d12_vk_exec` and `al-hle` (DXGI, Winsock, Sync, Input)

**Date:** 2027-01-01
**Branch:** `feat/entry945-m13-m15-rhi-vkexec-dxgi-winsock-fuzz`
**Milestone:** M13/M15 (Hardening real integer-overflow, shift-overflow, out-of-bounds GPU write, and resource-cap bugs across `al-rhi::d3d12_vk_exec` and `al-hle`, paired with 2,400+ deterministic adversarial fuzz cases executing on explicit 1 MiB worker thread stacks with `RUST_MIN_STACK` unset)

## Summary

1. **Real Bugs Fixed in `crates/al-rhi/src/d3d12_vk_exec/`:**
   - **Vertex input running offset overflow (`pipelines.rs`):** `build_vertex_input_descs_with_divisors` computed `offset + fmt_bytes` with unchecked `u32` addition. Any guest `aligned_byte_offset` near `u32::MAX` (other than `D3D12_APPEND_ALIGNED_ELEMENT`) panicked in debug builds or wrapped silently in release builds. Replaced with `offset.saturating_add(fmt_bytes)` and added unit test `entry945_vertex_input_offset_near_u32_max_does_not_overflow`.
   - **Vertex buffer slot overflow (`submit.rs`):** `D3d12ExecCommand::SetVertexBuffers` computed `*start_slot + i as u32` without overflow protection. Replaced with `u32::try_from(i).ok().and_then(|o| start_slot.checked_add(o))`.
   - **Buffer-texture copy pitch multiplication and mip shift overflow (`submit.rs`):** `CopyBufferToTexture` and `CopyTextureToBuffer` performed unchecked `u32` multiplications (`blocks_x * block_bytes`, `cw * bpp`, `row_blocks * 4`, `blocks_y * 4`) and unchecked right shifts (`iw >> mip`, `ih >> mip`, `idepth >> mip`). Promoted pitch comparisons to `u64`, guarded `bpp.max(1)` and `block_bytes > 0`, switched texel stride scaling to `saturating_mul(4)`, and used `checked_shr(mip).unwrap_or(0).max(1)`.
   - **Sparse tile bind shift-overflow and map offset overflow (`memory.rs`):** `build_sparse_bind_plan` shifted `1u32 << heap_mem_type_idx` (panicking when `heap_mem_type_idx >= 32`) and `width >> mip` / `height >> mip` / `depth >> mip` (panicking when `mip >= 32`). Replaced with `checked_shl` and `checked_shr`, guarded `buf.memory_offset.checked_add(...)` on upload/readback `vkMapMemory` paths, and added unit test `entry945_sparse_bind_plan_rejects_oob_mem_type_index_and_high_mip`.
   - **Query resolve destination bounds and alignment check (`timestamps.rs`):** `record_resolve_queries_to_buffer` previously passed `aligned_dst_offset` and `num_queries` straight to `vkCmdCopyQueryPoolResults` without validating 8-byte alignment (`VUID-vkCmdCopyQueryPoolResults-dstOffset-00819`) or destination buffer bounds (`aligned_dst_offset + num_queries * stride <= dst_buf.size_bytes`), and indexed `qh.written[..]` directly. Added alignment, checked destination range, and safe `.get(..)` validation, plus checked byte-size and query-index math in `resolve_pending_queries`.
   - **ExecuteIndirect argument size overflow (`types.rs`, `indirect.rs`):** `D3d12ExecIndirectArg::byte_size` used `saturating_mul(4)`, hiding `u32` overflow when `num_32bit_values >= 0x4000_0000`. Added `D3d12ExecIndirectArg::checked_byte_size`, updated `record_execute_indirect_multi_arg` and `record_execute_indirect_compute_multi_arg` to reject overflowed command signatures and `usize` conversions, and guarded `b.memory_offset.checked_add(offset)` in `read_host_visible_buffer_bytes`.
   - **BLAS geometry offset bounds & BDA overflow (`rt.rs`):** `vk_geom_for_spec` added `vertex_offset`, `index_offset`, and `aabb_offset` with `.wrapping_add` without validating against `buffer.size_bytes`. Added explicit buffer-size checks and `checked_add` on device addresses.
   - **QFOT unwrap removal (`barriers.rs`):** Replaced `qfot_from.unwrap()` in `queue_image_transition_into_batch` with `if let Some(prev_qf) = qfot_from.filter(...)`.

2. **Real Hardening in `crates/al-hle/src/threading.rs`:**
   - **Fiber table cap (`threading.rs`):** Bounded `ThreadingRuntime::create_fiber_ex` to `MAX_FIBERS = 4096` (returning `0` on exhaustion, matching Win32 `CreateFiberEx` failure semantics and existing `MAX_SYNC_OBJECTS` caps) so repeated allocations without `DeleteFiber` cannot cause unbounded heap growth.

3. **Deterministic 1 MiB Stack Fuzzing & Regression Suites:**
   - `crates/al-rhi/tests/entry945_vkexec_hardening_fuzz.rs`: 1,200 deterministic malformed/adversarial inputs on an explicit 1 MiB worker thread stack covering pipeline/SPIR-V cache decoders, SPIR-V descriptor scanning and binding validation, sparse tiling and tile-region enumeration, raytracing SBT packing/alignment/shader-group descriptors, timestamp math, FFI enum translators, shader container parsing, command list lowering, and indirect pre-clamp, plus `entry945_vkexec_indirect_checked_byte_size_overflow_guard`.
   - `crates/al-hle/tests/entry945_dxgi_winsock_sync_fuzz.rs`: 1,200 deterministic malformed/adversarial inputs on an explicit 1 MiB worker thread stack covering CPU-only DXGI COM vtable methods (`IDXGIFactory4/5/6`, `IDXGIAdapter1/3`, `IDXGISwapChain/3/4`), Winsock offline loopback sandbox and sockaddr codecs, NTDLL/kernel32 sync primitives (events, semaphores, mutexes, waitable timers, SRW locks, InitOnce, WaitOnAddress, FLS, fibers), and XInput/evdev axis and trigger normalization, plus `entry945_hle_fiber_table_cap_prevents_unbounded_growth`.

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-rhi --lib -j 3`: PASS (365 passed, 0 failed, 1 ignored).
  - `cargo test -p al-rhi --test entry945_vkexec_hardening_fuzz -j 3`: PASS (2 passed, 0 failed; 1,200 deterministic fuzz cases on 1 MiB stack).
  - `cargo test -p al-hle --lib -j 3`: PASS (1,385 passed, 0 failed, 1 ignored).
  - `cargo test -p al-hle --test entry945_dxgi_winsock_sync_fuzz -j 3`: PASS (2 passed, 0 failed; 1,200 deterministic fuzz cases on 1 MiB stack).
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
