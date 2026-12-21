# Entry 0509: All Texture Dimensions Live GPU E2E, Upload Ring 32-Wrap Stress, and `sync_wait` Audit

Date: 2026-12-21
Branch: `entry509-rhi-all-tex-dims-upload-ring-and-sync-audit` (base `783a850`)

## Summary

Entry #509 verified every texture dimension hardened in Entry #505 and stress-tested Entry #506's partial byte-range upload ring slicing live on both **NVIDIA GeForce RTX 4060 Ti** (`Vulkan 1.4.357`) and **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`). It also audited the `67-76 ms` `sync_wait` reported by `AL_RHI_PROFILE` in `LayerBench v0.4.1 --traversal` (`2560x1440`, `300` frames/pass).

All three live GPU E2E tests in `crates/al-rhi/tests/entry509_all_tex_dims_and_upload_ring_stress_gpu_e2e.rs` passed **3/3** on both **RTX 4060 Ti (`0.76s`)** and **WSL Mesa Lavapipe (`0.28s`)**, with pre-opt/post-opt SPIR-V validation, double-opt idempotence checks, exact CPU reference readbacks, zero leaks, and `tracked_allocated_bytes() == 0` after teardown.

The `sync_wait` audit proved the stall is **not** guest-driven `WaitForSingleObject` (`LayerBench --traversal` is properly triple-buffered with `FRAME_SLOTS = 3`) and **cannot** be bypassed purely inside `al-rhi` without breaking synchronous `execute_batch_on_queue_slices` return contracts. Instead, `al-hle/src/d3d12_com.rs` forces `sync_wait = true` and queues the timestamp readback buffer on every `ResolveQueryData` frame, serializing CPU and GPU 1:1 across all 600 draw batches (`74.53 ms` cold / `70.58 ms` warm vs `45.36 ms` / `45.22 ms` GPU time). No speculative hack was added to `al-rhi`.

## 1. Live GPU E2E Suite (`crates/al-rhi/tests/entry509_all_tex_dims_and_upload_ring_stress_gpu_e2e.rs`)

- **`entry509_cs66_all_tex_dims_and_rwtex_readwrite_gpu_e2e`**: compiles `cs_6_6` HLSL via `compile_hlsl_to_spirv` + `optimize_spirv_with_stats`, asserts pre-opt validation, post-opt validation, and double-opt idempotence, dispatches against real Vulkan resources, reads back all outputs, and verifies exact CPU reference values within `1e-4`:
  - SRVs: `Texture1D<float4>` (`SampleLevel` + `Load`), `Texture1DArray<float4>` (`SampleLevel` + `Load`), `Texture2D<float4>` (`SampleLevel` + `Load`), `Texture2DArray<float4>` (`SampleLevel` + `Load`), `Texture3D<float4>` (`SampleLevel` + `Load`), `TextureCube<float4>` (`SampleLevel` on `+Y` and `-Z`), `TextureCubeArray<float4>` (`SampleLevel` on cube 0 `+X` and cube 1 `-Z`), and typed `Buffer<float4>` (`Load`).
  - UAVs (pre-seeded, shader read-modify-write, CPU readback checking both modified and untouched texels/elements): `RWTexture1D<float4>`, `RWTexture2D<float4>`, `RWTexture2DArray<float4>`, `RWTexture3D<float4>`, and `RWBuffer<float4>`.
  - Tears down all resources, calls `wait_all_pending_submissions()`, and asserts `materialized_ids().0.is_empty()` and `tracked_allocated_bytes() == 0`.
- **`entry509_ps66_all_tex_dims_sample_and_load_gpu_e2e`**: compiles `vs_6_6` + `ps_6_6`, renders a `16x1` `R32G32B32A32_FLOAT` target exercising `Sample` (implicit LOD), `SampleLevel`, and `Load` across all 8 SRV dimensions (`Texture1D`, `Texture1DArray`, `Texture2D`, `Texture2DArray`, `Texture3D`, `TextureCube`, `TextureCubeArray`, typed `Buffer<float4>`), reads back all 16 pixels (64 `f32` lanes), checks exact CPU references within `1e-4`, and asserts zero leaks and `tracked_allocated_bytes() == 0`.
- **`entry509_upload_ring_32_wraps_stress_gpu_e2e`**: uses a `64 KiB` persistent host-visible `UPLOAD` ring buffer with a long-lived `256`-byte sentinel at offset `0` and runs 32 rapid streaming wraps through `D3d12VkExecutor::execute_batch_on_queue_slices`. Each wrap combines adjacent slices (`[0..128)` + `[128..256)`), an overlapping overwrite (`[96..160)`), a `16x16` `R8G8B8A8_UNORM` buffer-to-texture upload verified via `CopyTextureToBuffer`, and a `DrawIndirect` argument slice + `256`-byte CBV slice rendering a per-wrap color into a `4x4` target. The sentinel region is re-verified every 4 wraps, and teardown asserts `materialized_ids().0.is_empty()` and `tracked_allocated_bytes() == 0`.

## 2. `sync_wait` Audit (`LayerBench v0.4.1 --traversal`)

Fresh `AL_RHI_PROFILE=1` captures were run through `D:\AnotherLayer-cache\target-rhi\release\al-run.exe` with caches, logs, and JSON reports stored strictly under `D:\AnotherLayer-cache\tmp\entry509\`.

### Fresh RTX 4060 Ti Measurements (`2560x1440`, `300` frames/pass)

| Cache | Pass | Avg FPS | 1% Low | 0.1% Low | p99 ms | Max ms | `avg_gpu_ms` | `sync_wait` ms | `total` CPU ms | `GPU_ms` (`n=608`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | cold | 3053.7 | 182.2 | 79.3 | 1.87 | 12.61 | 0.0745 | 74.53 | 129.27 | 45.36 |
| cold | warm | 3845.3 | 1144.7 | 614.9 | 0.46 | 1.63 | 0.0723 | (combined) | (combined) | (combined) |
| warm | cold | 3898.5 | 345.4 | 150.0 | 0.96 | 6.67 | 0.0742 | 70.58 | 103.29 | 45.22 |
| warm | warm | 4574.0 | 1403.2 | 684.1 | 0.31 | 1.46 | 0.0720 | (combined) | (combined) | (combined) |

Full `AL_RHI_PROFILE` breakdown (`batches=[608, 0, 0]`, `draws=600`, `rp=600`, `brk_qry=600`, `barriers=793`, `cmds=753`, `writes=2400`, `push=600`):
- **Cold cache**: `CPU_ms: total=129.27 ensure_res=6.03 uav_prom=0.03 upl_wait=0.02 upl_copy=0.99 pso_ens=1.85 dpool=0.02 rec=26.61 [bar=2.44 desc=1.26 iubo=0.00 pso=8.77 rp=3.80 draw=0.00] qfot=0.03 sub=13.27 sync_wait=74.53 rb=0.21 retire=0.02`; `GPU_ms: batch_total=45.36 rp=43.28 copy=1.24 barrier=0.04`.
- **Warm cache**: `CPU_ms: total=103.29 ensure_res=4.42 uav_prom=0.02 upl_wait=0.02 upl_copy=1.05 pso_ens=1.42 dpool=0.02 rec=12.10 [bar=1.60 desc=0.90 iubo=0.00 pso=0.91 rp=2.28 draw=0.00] qfot=0.03 sub=9.76 sync_wait=70.58 rb=0.17 retire=0.02`; `GPU_ms: batch_total=45.22 rp=43.12 copy=1.27 barrier=0.04`.
- Both runs passed with `D3D12 Errors: 0`, `Resource Leaks: 0`, `DeviceRemoved: 0x00000000`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`, and `VRAM: 16->56->18/7181 MiB`.

### Root-Cause Breakdown

1. **Guest is NOT stalling per frame**: `D:\LayerBench\crates\layerbench\src\platform\win64\d3d12_traversal.rs` uses `FRAME_SLOTS = 3`. On frame `i`, it calls `wait_fence(slot_fences[i % 3])` to read timestamps resolved 3 frames earlier, records start/end timestamps plus 1 draw and `ResolveQueryData(ts_h, ..., ts_rb, slot * 16)`, submits, and signals a new fence value.
2. **Where `sync_wait` actually comes from**:
   - `crates/al-hle/src/d3d12_com.rs:5455`: every `RecordedD3d12Op::ResolveQueryData` sets `has_query_resolves = true` and calls `maybe_queue_readback(..., *dst_res_id, ..., &mut readback_targets)`.
   - `crates/al-hle/src/d3d12_com.rs:6088`: `let sync_wait = !readback_targets.is_empty() || has_query_resolves;` forces `sync_wait = true` on all `600` draw batches (300 cold + 300 warm).
   - `crates/al-rhi/src/d3d12_vk_exec/mod.rs:1182`: `if sync_wait || !readback_targets.is_empty() || !pending_queries.is_empty()` calls `self.wait_queue_submissions(queue_slot)?`, blocking in `vkWaitSemaphores` (`u64::MAX`) on every single frame.
   - Across 600 draw batches, `GPU_ms = 45.22 ms` (`~75 us` GPU work per frame) while `sync_wait = 70.58 ms` (`~118 us` per frame). The extra `~25.4 ms` (`~42 us` per batch) is the Windows WDDM submit-to-`vkWaitSemaphores`-wakeup round-trip overhead caused by 1:1 CPU/GPU serialization.
3. **Why no `al-rhi`-only bypass was applied**:
   - `al-hle` passes `sync_wait = true` and non-empty `readback_targets`, and immediately reads `batch_res.readback_buffers` and `batch_res.resolved_queries` on return (`d3d12_com.rs:6109-6125`). Skipping `wait_queue_submissions` inside `al-rhi` would violate `execute_batch_on_queue_slices`'s synchronous return contract and return stale bytes.
   - `crates/al-rhi/src/d3d12_vk_exec/timestamps.rs:807` already emits `vkCmdCopyQueryPoolResults(..., dst_buf.buffer, aligned_dst_offset, stride, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)` directly into the GPU command buffer, so the GPU-side copy into the host-visible readback buffer is already in place.
   - Note for the follow-up cross-crate optimization (`al-hle` + `al-rhi`): `crates/al-rhi/src/d3d12_vk_exec/mod.rs:1127` currently shows `upl_wait=0.02 ms` only because `sync_wait` drained the queue at the end of the prior batch. When a future entry defers `ResolveQueryData` readback mirroring in `al-hle` until `ID3D12Resource::Map` (after the guest fence completes) and lets `al-rhi` skip CPU waiting when `sync_wait == false && readback_targets.is_empty()`, it should monitor `upl_wait` and track per-range upload ring fences if overlapping frames write into the same persistent ring.
   - Secondary minor observation in `al-rhi`: `crates/al-rhi/src/vulkan.rs:5271` (`submit_queue_timeline`) allocates 5 `Vec`s per submit inside `sub=9.76-13.27 ms`. Left untouched here to keep Entry #509 focused and avoid unmotivated churn while `sync_wait` accounts for 58-68% of total CPU time.

## Verification

- **Windows GNU (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)**:
  - `cargo fmt -p al-rhi`: clean.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` errors, `0` warnings).
  - `cargo test -p al-rhi --test entry509_all_tex_dims_and_upload_ring_stress_gpu_e2e -j 2 -- --nocapture --test-threads=1`: PASS (`3 passed; 0 failed`, `0.76s`, RTX 4060 Ti).
- **WSL (`rustc 1.100.1`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-shader-wsl`, CPU-only Mesa Lavapipe)**:
  - `cargo fmt -p al-rhi -- --check`: PASS.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` errors, `0` warnings).
  - `cargo check -p al-hle -j 2`: PASS (100% public API backwards compatibility).
  - `cargo test -p al-rhi --test entry509_all_tex_dims_and_upload_ring_stress_gpu_e2e -j 2 -- --nocapture --test-threads=1`: PASS (`3 passed; 0 failed`, `0.28s`, `llvmpipe (LLVM 21.1.8, 256 bits)`).

## Scope & Files Changed

- `crates/al-rhi/tests/entry509_all_tex_dims_and_upload_ring_stress_gpu_e2e.rs` (added)
- `docs/devlog/entries/0509_rhi_all_tex_dims_upload_ring_and_sync_audit.md` (added)

`crates/al-rhi/src/`, `crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. All temporary logs, caches, and JSON reports remain under `D:\AnotherLayer-cache\tmp\entry509\`.
