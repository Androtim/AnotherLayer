# Entry 0487: Intra-Batch WAR Buffer Barriers, Additive Typeless MSAA sRGB RTV Override & Live RTX 4060 Ti + Lavapipe E2E (16/64-Bit Wave/Quad Shuffles, Counted DrawIndexedIndirect)

Date: 2026-12-21
Branch: `entry487-rhi-war-barrier-typeless-srgb-rtv-wave16-64-gpu-e2e` (base `1e7e998`)
Scope: `crates/al-rhi/**` and `docs/devlog/entries/0487_rhi_war_barrier_typeless_srgb_rtv_wave16_64_gpu_e2e.md` only (`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `xtask` untouched).

## Summary

1. **Closed Entry #483's Intra-Batch WAR Buffer Barrier Gap (`memory.rs`, `descriptors.rs`, `rt.rs`, `barriers.rs`, `submit.rs`):**
   - `queue_buffer_hazard_into_batch` previously tracked only `pending_write_stage2` / `pending_write_access2` (RAW and WAW), leaving read-then-overwrite (WAR) hazards unguarded when a draw, dispatch, or transfer read a buffer and a subsequent `CopyBufferRegion` or UAV write overwrote it within the same submitted batch.
   - Added `pending_read_stage2: u64` to `GpuBufferRes` (initialized to `0` at all allocation sites in `memory.rs`, `descriptors.rs`, and `rt.rs`).
   - Added `D3d12VkExecutor::mark_buffer_read_stage2` and updated `queue_buffer_hazard_into_batch` so any overwriting destination (`dst_access.has_write()`) emits a Vulkan Sync2 barrier with `src_stage_mask = pending_write_stage2 | pending_read_stage2` and `src_access_mask = pending_write_access2` (empty `src_access_mask` for pure WAR execution barriers, preserved by `is_noop_buffer_barrier` because `dst_access_mask.has_write()` is true), then clears `pending_read_stage2` cleanly alongside write tracking.
   - Updated `queue_legacy_barrier_into_batch`, `prepare_enhanced_barriers`, `AliasingBarrier`, `rt.rs` AS build barrier clearing, `CopyBufferRegion`, `CopyBufferToTexture`, `CopyTextureToBuffer`, `record_fill_buffer`, `mark_shader_uav_writes`, `bind_compute_pso_and_descriptors`, `DispatchIndirectCounted`, graphics draw post-tracking (VBs, IB, predication, indirect args/count buffers), `need_buf_bar` (breaking a render pass if a UAV write follows a prior read of the same buffer), and `execute_bundle_secondary`.

2. **Closed Entry #484's Typeless MSAA + sRGB RTV Format Override Gap (Additive, Non-Breaking):**
   - Added `D3d12ExecCommand::SetRenderTargetFormatOverrides { rtv_dxgi_formats: Vec<Option<u32>> }` in `crates/al-rhi/src/d3d12_vk_exec/types.rs` without adding fields to `D3d12ExecRenderTarget`, keeping `al-hle` compiling with zero edits.
   - Tracked `cur_rtv_format_overrides` inside `record_batch` (breaking an open render pass when overrides change) and forwarded it to `execute_bundle_secondary`.
   - In dynamic rendering attachment setup, when a mutable target (`is_mutable == true`, `lc == 1`) carries a valid override format differing from the base Vulkan format, the executor resolves the attachment view via `get_or_create_color_view_with_format_for_id` and feeds the overridden format into `clear_color_value_for_vk_format` and pipeline lookup (`rt_formats_scratch`).

3. **New 4-Test Live GPU E2E Suite (`crates/al-rhi/tests/entry487_war_buffer_barrier_typeless_srgb_rtv_wave16_64_gpu_e2e.rs`):**
   - `entry487_intrabatch_war_buffer_hazard_64cycle_gpu_e2e`: Inside one submitted batch with zero explicit `ResourceBarrier` calls and zero CPU waits, runs 64 cycles of compute `Dispatch(read buf A) -> CopyBufferRegion(overwrite buf A) -> Dispatch(read new buf A)` plus 64 cycles of graphics `DrawInstanced(read buf A) -> CopyBufferRegion(overwrite buf A) -> DrawInstanced(read new buf A)`. Verifies exact old/new data for every cycle and `barriers_emitted >= 256` (`895` emitted across `513` barrier calls on both backends).
   - `entry487_typeless_msaa_srgb_rtv_override_gpu_e2e`: Renders linear `(0.5, 0.25, 0.25, 1.0)` into a `B8G8R8A8_TYPELESS` (`90`) 4x MSAA target using `SetRenderTargetFormatOverrides` with `DXGI_FORMAT_B8G8R8A8_UNORM_SRGB` (`91`), resolves directly into an sRGB swapchain target, verifies exact hardware linear-to-sRGB `(188, 137, 137, 255)` on RTX 4060 Ti and `(187, 137, 137, 255)` on Lavapipe with `blits=1`, then clears the override and confirms raw UNORM reversion (`(127, 64, 64, 255)` RTX / `(128, 64, 64, 255)` Lavapipe).
   - `entry487_wave_quad_16_64bit_shuffle_live_gpu_e2e`: Compiles and executes Entry #485's `float16_t2`, `uint16_t2`, `uint64_t`, and `double` `WaveReadLaneAt`, `WaveReadLaneFirst`, `QuadReadAcrossX`, `QuadReadAcrossY`, `QuadReadAcrossDiagonal`, and `QuadReadLaneAt` shaders live on both `cs_6_6` (8 lanes) and `ps_6_6` (16 pixels, 4 full 2x2 quads). Verified bit-exact readbacks across all 4 types and all 6 intrinsics on both adapters. In `ps_6_6`, validated `WaveReadLaneFirst` against any active pixel carrying `first_lane` consistently across all 4 types so multi-wave SIMD execution (such as Lavapipe) is handled accurately.
   - `entry487_multi_draw_indexed_indirect_counted_base_vertex_gpu_e2e`: Executes counted `DrawIndexedIndirect` (`max_count=4`, GPU count buffer `= 2`) with distinct `BaseVertexLocation` (`0`, `4`, `8`, `12`) and `StartInstanceLocation` (`10`, `20`, `30`, `40`), verifying exact `SV_VertexID`, `SV_InstanceID`, and base-vertex tag pixels for draws 0 and 1 and confirming draws 2 and 3 remain clamped to clear color `(0, 0, 0, 255)`.

## Verification Matrix

| Check | Target / Toolchain | Result |
| --- | --- | --- |
| `cargo fmt -p al-rhi -- --check` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS |
| `cargo clippy -p al-rhi --tests -- -D warnings` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS (0 warnings, 0 errors) |
| `cargo clippy -p al-rhi --tests -j 2 -- -D warnings` | WSL (`rustc 1.100.1`) | PASS (0 warnings, 0 errors) |
| `cargo check -p al-hle -j 2` | WSL (`rustc 1.100.1`) | PASS (0 errors, zero API breakage) |
| `entry487_war_buffer_barrier_typeless_srgb_rtv_wave16_64_gpu_e2e` | NVIDIA GeForce RTX 4060 Ti | PASS (4/4 in 0.70s) |
| `entry484_msaa_swapchain_resolve_hs_split_cp_16bit_cs_gpu_e2e` | NVIDIA GeForce RTX 4060 Ti | PASS (4/4 in 0.89s) |
| `entry487_war_buffer_barrier_typeless_srgb_rtv_wave16_64_gpu_e2e` | WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8, 256 bits`) | PASS (4/4 in 0.38s) |
| `entry484_msaa_swapchain_resolve_hs_split_cp_16bit_cs_gpu_e2e` | WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8, 256 bits`) | PASS (4/4 in 0.32s) |
| Policy check (forbidden tokens, em dashes, spaced en dashes) | Changed `.rs` lines + new test + devlog | PASS (0 hits) |

## Detailed Live Adapter Outputs

- **NVIDIA GeForce RTX 4060 Ti:**
  - `war_64cycle`: `cs_cycles=64 gfx_cycles=64 barriers_emitted=895 barrier_calls=513`
  - `typeless_srgb_rtv`: `srgb_bb=(188,137,137,255) cap=(188,137,137,255) blits=1 reverted_unorm=(127,64,64,255)`
  - `wave_quad_16_64`: `cs_lanes=8 ps_pixels=16 types=float16_t2,uint16_t2,uint64_t,double`
  - `indirect_counted_bv`: `q0=(40, 0, 10, 255) q1=(120, 4, 20, 255) q2=(0, 0, 0, 255) q3=(0, 0, 0, 255)`
  - `entry484` regression: `srgb_msaa_to_srgb_sc=(188,137,137,255) blits=1`, `srgb_msaa_to_unorm_sc=(188,137,137,255) blits=1`, `typeless_msaa_to_srgb_sc=(127,64,64,255) blits=1`, `hs_output_split=256/256`, `hs_outcp_split=256/256`, `cs_hits=8/8 ps_hits=8/8`, `hash=0x57078f9a014f489b`
- **WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8, 256 bits`):**
  - `war_64cycle`: `cs_cycles=64 gfx_cycles=64 barriers_emitted=895 barrier_calls=513`
  - `typeless_srgb_rtv`: `srgb_bb=(187,137,137,255) cap=(187,137,137,255) blits=1 reverted_unorm=(128,64,64,255)`
  - `wave_quad_16_64`: `cs_lanes=8 ps_pixels=16 types=float16_t2,uint16_t2,uint64_t,double`
  - `indirect_counted_bv`: `q0=(40, 0, 10, 255) q1=(120, 4, 20, 255) q2=(0, 0, 0, 255) q3=(0, 0, 0, 255)`
  - `entry484` regression: `srgb_msaa_to_srgb_sc=(187,137,137,255) blits=1`, `srgb_msaa_to_unorm_sc=(187,137,137,255) blits=1`, `typeless_msaa_to_srgb_sc=(128,64,64,255) blits=1`, `hs_output_split=256/256`, `hs_outcp_split=256/256`, `cs_hits=8/8 ps_hits=8/8`, `hash=0x57078f9a014f489b`

## Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/barriers.rs`
- `crates/al-rhi/src/d3d12_vk_exec/descriptors.rs`
- `crates/al-rhi/src/d3d12_vk_exec/memory.rs`
- `crates/al-rhi/src/d3d12_vk_exec/rt.rs`
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs`
- `crates/al-rhi/src/d3d12_vk_exec/types.rs`
- `crates/al-rhi/tests/entry487_war_buffer_barrier_typeless_srgb_rtv_wave16_64_gpu_e2e.rs` (new)
- `docs/devlog/entries/0487_rhi_war_barrier_typeless_srgb_rtv_wave16_64_gpu_e2e.md` (new)
