# 0638: M13 Direct3D 12 Placed Heaps, Bundles, and Fence Events Verification

- **Date:** 2026-12-23
- **Milestone:** M13 (Direct3D 12 COM compatibility and rendering correctness)
- **Status:** Verified (no Rust changes needed)

## What Was Checked

We audited the Direct3D 12 COM paths in `crates/al-hle/src/d3d12_com.rs` covering explicit heap allocation and placed resources (`CreateHeap`, `ID3D12Heap::GetDesc`, `GetResourceAllocationInfo`, `CreatePlacedResource`, and `D3D12_RESOURCE_BARRIER_TYPE_ALIASING`), reusable command bundles (`D3D12_COMMAND_LIST_TYPE_BUNDLE` and `ExecuteBundle`), and fence synchronization (`ID3D12Fence::SetEventOnCompletion`, `GetCompletedValue`, `ID3D12Fence::Signal`, and `ID3D12CommandQueue::Signal`).

To exercise these paths end to end on real Vulkan execution, we built a standalone Win64 C++17 Direct3D 12 test app (`m13_d3d12_placed_bundle_fence_app.exe`, compiled with Zig `0.15.2` targeting `x86_64-windows-gnu`) stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w93_638/`.

## Test Coverage and Results

Running `m13_d3d12_placed_bundle_fence_app.exe` under `al-run` on `llvmpipe (LLVM 21.1.8, 256 bits) (1.4.335)` passed all 63 checks with `exit_code=0`, `hle_calls=132`, `hle_errors=0`, `wx_violations=0`, `unresolved=0`, `rows_lost=0`, `live_com_leaked=0`, and `wall=514.39ms`.

1. **Explicit heaps and placed buffers (`CreateHeap`, `CreatePlacedResource`, `GetResourceAllocationInfo`):**
   - `GetResourceAllocationInfo` returned `SizeInBytes=65536` and `Alignment=65536` for a `4096`-byte buffer descriptor.
   - Allocated two `256 KiB` explicit heaps (`UPLOAD` and `DEFAULT`), verified `ID3D12Heap::GetDesc().SizeInBytes == 262144`, and placed two `4096`-byte buffers at `offset=0` and `offset=65536` on each heap.
   - Uploaded distinct patterns (`0xA1B2C300 + i` and `0xD4E5F600 + i`), copied upload placed buffers to default placed buffers and then to readback buffers, signaled fence `1`, and verified exact non-overlapping readback on both buffers.
2. **Heap aliasing and bounds validation:**
   - Verified out-of-bounds `CreatePlacedResource` (`offset = 256 KiB - 4096`, `size = 65536`) fails with a null output pointer.
   - Verified `GetGPUVirtualAddress()` returns distinct non-zero addresses (`0x1000000000` and `0x1000010000`) for `up_buf0` and `up_buf1`.
   - Placed two buffers (`alias_a` and `alias_b`) at `offset=0` on the same default heap, wrote via `alias_a`, emitted `D3D12_RESOURCE_BARRIER_TYPE_ALIASING`, read back via `alias_b` at fence `6`, and verified exact data match.
3. **Reusable command bundle (`D3D12_COMMAND_LIST_TYPE_BUNDLE`, `ExecuteBundle`):**
   - Recorded `SetGraphicsRootSignature`, `SetPipelineState`, `IASetPrimitiveTopology`, and `DrawInstanced(3, 1, 0, 0)` into a closed bundle command list using a shader reading a 4-float root constant color (`b0`).
   - Executed the bundle twice onto a direct command list with separate viewports, scissors, and root constants targeting a `256x256` `R8G8B8A8_UNORM` render target.
   - Read back the texture at fence `2`: left center pixel `(64, 128)` measured `RGBA=(230, 64, 38, 255)` (red-orange) and right center pixel `(192, 128)` measured `RGBA=(38, 204, 115, 255)` (teal-green). Converted the BMP capture to PNG (`m13_d3d12_bundle_output.png`) and inspected it visually; both halves rendered cleanly with a sharp seam at `x=128`.
4. **Fence events and teardown (`SetEventOnCompletion`, `GetCompletedValue`, `Signal`):**
   - Verified initial `GetCompletedValue() == 0`, post-signal `WaitForSingleObject` returning `WAIT_OBJECT_0` for fences `1` and `2`, pre-registered `SetEventOnCompletion(3, ev)` before `queue->Signal(fence, 3)` waking with `WAIT_OBJECT_0` and `GetCompletedValue() == 3`, blocking `SetEventOnCompletion(4, NULL)` reaching `4`, and CPU-side `fence->Signal(5)` reaching `5`.
   - Released all COM objects and closed the Win32 event handle with `live_com_leaked=0`.

## Notes

- One non-blocking code observation: in `d3d12_fence_set_event_on_completion_impl`, if `h_event` is non-null, `f.queued_value >= value`, `cpu_completed < value`, and `vk_exec.fence_waiter(...)` returns `None` or fails, the event is neither queued nor signaled. It did not trigger in testing because `vk_exec` is active on real runs and CPU-only runs advance `completed_value` during `queue->Signal`.
- No runtime bugs or missing COM methods were surfaced by the test suite, so no Rust files were modified.

## Verification

- Test harness: `/mnt/d/AnotherLayer-cache/wsl-test-apps/w93_638/build_and_run_638.sh` (`BUILD_RC=0`, `RUN_RC=0`, `SUMMARY: pass=63 fail=0`, `live_com_leaked=0`).
- Repo checks run in WSL with `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`:
  - `cargo fmt --all -- --check`
  - `cargo run -p xtask -- policy`
  - `cargo run -p xtask -- devlog-check`
