# Entry 0506: D3D12 Byte-Range Upload Slicing for Persistent Upload Rings

Date: 2026-12-21
Branch: `entry506-d3d12-upload-range-slicing-traversal-opt` (base `4dc2f68`)

## Summary

Entry #506 eliminates the dominant cold-pass CPU bottleneck found during Entry #504 profiling of `LayerBench v0.4.1 --traversal` (`2560x1440`, `300` frames/pass) on **NVIDIA GeForce RTX 4060 Ti**. Previously, `crates/al-hle/src/d3d12_com.rs::collect_referenced_uploads` cloned and re-uploaded the entire `30 MiB` (`31,457,280`-byte) `UPLOAD` ring buffer (`res=27`) **16 times** during the cold pass (`480 MiB` copied into write-combined staging memory), taking **`46.18 ms`** (cold cache) and **`30.71 ms`** (warm cache).

With general, closed-range byte-interval upload slicing across `al-hle` and `al-rhi`, `AL_RHI_PROFILE` `upload_copy` dropped to **`0.82 ms` (cold cache, 56.3x faster)** and **`0.86 ms` (warm cache, 35.7x faster)**. On `LayerBench --traversal` cold-pass performance:
- **Cold cache**: avg FPS jumped **`2293.5 -> 4222.1` (+84%)**, 1% low **`82.2 -> 280.1` (3.41x)**, 0.1% low **`53.1 -> 133.0` (2.50x)**, `p99` dropped **`8.51 -> 1.56 ms` (-81.7%)**, max frame time dropped **`18.82 -> 7.52 ms` (-60.0%)**, and frames over `16.67 ms` dropped **`0.33% -> 0.00%`**.
- **Warm cache**: avg FPS jumped **`2531.4 -> 4169.4` (+65%; `4551.5` in the profiled run)**, 1% low **`101.6 -> 400.2` (3.94x; `544.2` profiled)**, 0.1% low **`70.0 -> 177.9` (2.54x; `264.2` profiled)**, `p99` dropped **`7.59 -> 0.92 ms` (-87.8%)**, and max frame time dropped **`14.28 -> 5.62 ms` (-60.6%; `3.78 ms` profiled)**.

## 1. Design & Changes

1. **Partial upload slice API in `al-rhi` (`crates/al-rhi/src/d3d12_vk_exec/types.rs`, `mod.rs`, `crates/al-rhi/src/lib.rs`)**:
   - Added `D3d12ExecUploadSlice<'a>` (`res_id`, `offset`, `bytes`) with `new()` and `full()` constructors, re-exported from `al_rhi::d3d12_vk_exec` and `al_rhi`.
   - Added `D3d12VkExecutor::execute_batch_on_queue_slices(...)` writing each slice directly via `write_bytes_to_buffer(slice.res_id, slice.offset, slice.bytes)` so untouched bytes in host-visible ring buffers stay intact without reallocating or zeroing.
   - Kept `execute_batch` and `execute_batch_on_queue` completely backwards compatible by delegating through `D3d12ExecUploadSlice::full(...)` (zero edits required in `d3d11_com.rs` or existing tests).

2. **General byte-range tracking in `al-hle` (`crates/al-hle/src/d3d12_com.rs`)**:
   - Added `UploadByteCoverage` (`Full` or coalesced half-open `Ranges(Vec<(u64, u64)>)`), `UploadRangeTracker`, `merge_byte_interval()` (sorting and coalescing adjacent/overlapping intervals with a safe enclosing-span cap of `MAX_UPLOAD_RANGES_PER_BUFFER = 64`), `OwnedUploadSlice`, `read_resource_range()` (supporting both `cpu_backing` and `placed_heap` sub-ranges without cloning full buffers), and `copy_buffer_to_texture_byte_len()` (matching `al-rhi`'s RGBA, block-compressed BC, and 3D slice pitch math, falling back to `Full` when format is `0`).
   - Recorded exact referenced byte intervals during `execute_real_d3d12_batch` across:
     - `CopyBufferRegion` (`src_offset`, `num_bytes`)
     - `CopyTextureRegion` buffer-to-texture footprints (`copy_src_offset`, footprint byte length)
     - `CopyResource` buffer sources (`Full` fallback)
     - `IASetVertexBuffers` / `IASetIndexBuffer` (`off`, `size_in_bytes`; `Full` fallback when `size_in_bytes == 0`), also saved in `IndirectSplitRenderState` (`vb_ranges` / `ib_range`) so split `ExecuteIndirect` batches retain exact ranges while keeping `emit_into` intact for existing unit tests
     - Bound shader descriptors via `record_bound_slots()` (`UniformBuffer`, `StorageBuffer`, `TexelBuffer`, `DescriptorArray`, and `Full` fallback for `AccelerationStructure` or zero-length buffer views)
     - `ExecuteIndirect` argument buffer (`eff_stride * max_count`) and count buffer (`4` bytes), plus state-prefix VB/IB/binding ranges in `emit_indirect_commands_from_bytes`
     - `BuildRaytracingAs` triangle vertex/index ranges, AABB ranges, and TLAS instance descriptor ranges (also switching TLAS instance metadata reads to `read_resource_range`)
     - `DispatchRays` shader binding table regions and `SetPredication` (`8` bytes)
   - Tracked optional `D3D12_RANGE` written intervals reported by `ID3D12Resource::Unmap` inside `BridgeState::unmapped_dirty_ranges` (ignoring `end <= begin` and readback heaps, and cleaning up on resource destruction) without modifying `ResourceEntry`. Because persistently mapped `UPLOAD` buffers may never call `Unmap` before `ExecuteCommandLists`, referenced command byte ranges are always uploaded even if `Unmap` was never called; explicit `Unmap` ranges are merged in when present.
   - Switched both `execute_batch_on_queue` sites in `execute_real_d3d12_batch` to `execute_batch_on_queue_slices`.

## 2. Verification & Tests

- **Headless `al-hle` unit tests (`entry506_upload_range_tests` in `crates/al-hle/src/d3d12_com.rs`)**:
  - Uses synthetic `D3D12ComBridge` (`SimulatedRhiDevice::vulkan_baseline`, zero GPU required) so it runs deterministically on headless CI.
  - Verifies interval coalescing/capping, `UploadRangeTracker` merging and `Full` fallback, `copy_buffer_to_texture_byte_len` across RGBA8/BC1/3D, `30 MiB` persistent `UPLOAD` ring slicing across disjoint batches without `Unmap`, placed-heap buffer slicing, `Unmap` `D3d12Range` handling, and `IndirectSplitRenderState` VB/IB range preservation.
  - Result: **`7 passed; 0 failed`** on both Windows GNU (`1.98.1-x86_64-pc-windows-gnu`, `0.01s`) and WSL (`rustc 1.100.1`, `0.04s`).
- **Live GPU E2E test (`crates/al-rhi/tests/entry506_upload_range_slicing_gpu_e2e.rs`)**:
  - Uploads disjoint `256`-byte slices at `0x1000`, `0x80000`, and `0x200000` inside a `4 MiB` host-visible `UPLOAD` ring buffer across multiple batches, verifies untouched sentinel bytes survive, verifies a `32`-byte sub-range overwrite preserves surrounding bytes, and asserts zero leaked buffers and `tracked_allocated_bytes() == 0` after teardown.
  - **NVIDIA GeForce RTX 4060 Ti (`1.4.357`)**: **`1 passed; 0 failed`** (`0.46s`).
  - **WSL Mesa Lavapipe (`LLVM 21.1.8, 256 bits`)**: **`1 passed; 0 failed`** (`0.14s`).

## 3. RTX 4060 Ti Benchmarks (`LayerBench v0.4.1`)

All caches, logs, and JSON reports were stored under `D:\AnotherLayer-cache\tmp\entry506\`.

### Traversal (`--traversal --headless --width 2560 --height 1440 --frames 300`)

| Run | Cache | Pass | Avg FPS | 1% Low | 0.1% Low | p99 ms | Max ms | `>16.67ms` | H33 | `upl_copy` ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Entry #504 baseline | cold | cold | 2293.5 | 82.2 | 53.1 | 8.51 | 18.82 | 0.33% | 0 | 46.18 |
| Entry #506 after | cold | cold | **4222.1** | **280.1** | **133.0** | **1.56** | **7.52** | **0.00%** | 0 | **0.82** |
| Entry #504 baseline | warm | cold | 2531.4 | 101.6 | 70.0 | 7.59 | 14.28 | 0.00% | 0 | 30.71 |
| Entry #506 after | warm | cold | **4169.4** | **400.2** | **177.9** | **0.92** | **5.62** | **0.00%** | 0 | **0.86** |
| Entry #506 profiled | cold | cold | 3623.1 | 177.5 | 74.8 | - | 13.36 | 0.00% | 0 | 0.82 |
| Entry #506 profiled | warm | cold | 4551.5 | 544.2 | 264.2 | - | 3.78 | 0.00% | 0 | 0.86 |

Warm-pass summary (`300` frames): `after_cold` warm `5232.3 FPS` (`1.25 ms` max, `0.0717 ms` GPU), `after_warm` warm `4940.3 FPS` (`1.39 ms` max, `0.0717 ms` GPU). `AL_RHI_PROFILE` confirmed GPU time is unchanged (`45.14 ms` cold / `45.06 ms` warm across `608` batches, `600` draws, `176` copies, `793` barriers), while `execute_batch_total` dropped `148.04 -> 109.76 ms` (cold) and `120.38 -> 92.12 ms` (warm). Zero D3D12 errors, zero resource leaks, zero COM leaks, zero W^X violations, zero rows lost.

### Conformance & Stress (`--auto --res 4k --headless`)

- **`--preset standard --res 4k`**: `9/9 Suites PASS | 102/102 Checks PASS`, `4K=669.2 FPS` (`GPU=1.12 ms`), `SSIM=0.9819` (exact match to Entry #500 and Entry #504), `1280x720 SSIM=0.9996`, `adaptive_vram_pressure_eviction=31.73 ms`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`.
- **`--preset heavy --res 4k`**: `9/9 Suites PASS | 102/102 Checks PASS`, `4K=75.0 FPS` (`1% low=72.9`, `GPU=12.13 ms`), `1440p=142.7 FPS` (`GPU=6.04 ms`), `1280x720 SSIM=0.9996`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `rows_lost=0`.

## Toolchain Checks

- **Windows GNU (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)**:
  - `cargo build --release -p al-runtime --bin al-run -j 2`: PASS.
  - `cargo clippy -p al-hle -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` errors, `0` warnings).
  - `cargo fmt -p al-hle -p al-rhi`: applied cleanly.
  - `cargo test -p al-hle --lib entry506_upload_range_tests -j 2`: PASS (`7/7`).
  - `cargo test -p al-rhi --test entry506_upload_range_slicing_gpu_e2e -j 2 -- --test-threads=1`: PASS (`1/1`, RTX 4060 Ti).
- **WSL (`rustc 1.100.1`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-shader-wsl`)**:
  - `cargo fmt -p al-hle -p al-rhi -- --check`: PASS.
  - `cargo clippy -p al-hle -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` errors, `0` warnings).
  - `cargo test -p al-hle --lib entry506_upload_range_tests -j 2`: PASS (`7/7`).
  - `cargo test -p al-rhi --test entry506_upload_range_slicing_gpu_e2e -j 2 -- --test-threads=1`: PASS (`1/1`, Mesa Lavapipe).

## Scope & Files Changed

- `crates/al-hle/src/d3d12_com.rs`
- `crates/al-rhi/src/d3d12_vk_exec/mod.rs`
- `crates/al-rhi/src/d3d12_vk_exec/types.rs`
- `crates/al-rhi/src/lib.rs`
- `crates/al-rhi/tests/entry506_upload_range_slicing_gpu_e2e.rs`
- `docs/devlog/entries/0506_d3d12_upload_range_slicing_traversal_opt.md`

No other crates, manifests, or existing test files were modified.
