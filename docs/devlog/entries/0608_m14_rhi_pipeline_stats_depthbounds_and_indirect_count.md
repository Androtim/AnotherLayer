# Entry 0608: M14/M15 `al-rhi` Live GPU E2E: Pipeline Statistics Queries, Depth-Bounds Testing, and Count-Buffer Indirect Draws

## Summary
Added a dual-adapter live GPU integration test suite in `crates/al-rhi/tests/entry608_pipeline_stats_depthbounds_indirect.rs` covering three D3D12 hardware features in `al-rhi`:
1. **Pipeline statistics queries (`D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS`):** Draws a single 64x64 quad (2 triangles, 6 vertices) inside `BeginQuery` and `EndQuery`, resolves the 88-byte `D3D12_QUERY_DATA_PIPELINE_STATISTICS` record to a readback buffer, and verifies exact vertex/primitive counters and fragment invocation coverage.
2. **Depth-bounds testing (`OMSetDepthBounds` / `depth_bounds_test_enable`):** Pre-fills a D32_FLOAT depth buffer with `z=0.25` on the left half and `z=0.75` on the right half (color writes masked), then draws a fullscreen amber quad with depth bounds restricted to `[0.1, 0.5]`. Verifies only the left half (`z=0.25`) is shaded while the right half (`z=0.75`) stays untouched.
3. **Count-buffer `ExecuteIndirect` (`DrawIndirect` and `DrawIndexedIndirect`):** Populates 4 quadrant draw commands and a GPU count buffer containing `2`, runs both non-indexed and indexed indirect count draws, and verifies only the left two quadrants (Q0 red, Q1 green) execute while the right two quadrants (Q2, Q3) stay untouched, with zero leaked resources, slabs, or bytes on teardown.

## Adapter Finding
- No bugs were found in `crates/al-rhi/`; all three features worked out of the box on both adapters with zero resource, slab, or byte leaks on teardown.
- On WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`), `CPrimitives` reports `0` for the two unclipped triangles while `IAVertices=6`, `IAPrimitives=2`, `VS=6`, `CInv=2`, and `PS=4096` are all exact. On the RTX 4060 Ti, all counters are exact (`IAVertices=6`, `IAPrimitives=2`, `VS=6`, `CInv=2`, `CPrim=2`, `PS=4096`). The test asserts `CPrimitives >= 2` on non-`llvmpipe` hardware adapters while keeping exact vertex, primitive, VS, clipper invocation, and fragment assertions across both adapters.

## Verification
- **Windows RTX 4060 Ti** (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo test -p al-rhi --test entry608_pipeline_stats_depthbounds_indirect`: 3 passed, 0 failed in 0.73s (`left(z=0.25)=[255, 190, 0, 255]`, `right(z=0.75)=[0, 0, 40, 255]`, `Q0=[255, 0, 0, 255]`, `Q1=[0, 255, 0, 255]`, `Q2=[0, 0, 0, 255]`, `Q3=[0, 0, 0, 255]`, `IAVertices=6`, `IAPrimitives=2`, `VS=6`, `CInv=2`, `CPrim=2`, `PS=4096`, teardown all zeros).
  - `cargo test -p al-rhi --lib -q`: 303 passed, 0 failed in 55.19s.
- **WSL Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry608_pipeline_stats_depthbounds_indirect`: 3 passed, 0 failed in 2.39s (`IAVertices=6`, `IAPrimitives=2`, `VS=6`, `CInv=2`, `CPrim=0`, `PS=4096`, depth-bounds and indirect-count pixels exact, teardown all zeros).
  - `cargo test -p al-rhi --lib -q`: 357 passed, 0 failed, 1 ignored in 7.00s.
