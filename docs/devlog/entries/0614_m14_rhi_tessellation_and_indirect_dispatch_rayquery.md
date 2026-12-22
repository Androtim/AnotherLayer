# Entry 0614: M14/M15 `al-rhi` Live GPU E2E: Hardware Tessellation, Indirect Compute Dispatch, and RT BLAS/TLAS Refit

## Summary
Added a dual-adapter live GPU integration test suite in `crates/al-rhi/tests/entry614_tessellation_and_indirect_dispatch.rs` covering three D3D12 hardware feature areas in `al-rhi` (advancing Issue #84):
1. **Hardware tessellation with pipeline statistics (`HullShader`, `DomainShader`, and `3_CONTROL_POINT_PATCHLIST`):** Compiles HLSL `vs_5_0`, `hs_5_0`, `ds_5_0`, and `ps_5_0` shaders and subdivides a single coarse triangle patch using `SV_TessFactor = 4.0` and `SV_InsideTessFactor = 4.0`. Wraps the draw in a `D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS` query to confirm real subdivision (`hs_invocations > 0`, `ds_invocations > 3`, `c_invocations > 1`, `ps_invocations > 0`), and reads back the render target to verify RGB corner colors, blended interior color, and untouched background pixels.
2. **Indirect compute dispatch with GPU `CountBuffer` (`DispatchIndirectCounted`):** Populates an indirect argument buffer with three dispatch entries (`[1, 1, 1]`, `[2, 1, 1]`, and `[4, 1, 1]` at 12-byte stride) and runs a `[numthreads(4, 1, 1)]` compute shader that records total executed threads and maximum `SV_DispatchThreadID.x` using atomic UAV operations. Exercises `CountBuffer = 2` (12 threads, max `dtid.x = 7`, skipping the third dispatch), `CountBuffer = 0` (0 threads, max `dtid.x = 0`), and `CountBuffer = 3` (28 threads, max `dtid.x = 15`).
3. **Ray tracing BLAS/TLAS build, refit/update, and inline `RayQuery`:** Dynamically checks `supports_hardware_ray_query()`. When available, builds a bottom-level acceleration structure (BLAS) for a unit quad, builds a 2-instance top-level acceleration structure (TLAS) with `ALLOW_UPDATE`, refits the TLAS in a second frame with `PERFORM_UPDATE` after swapping instance positions, Z planes, and `InstanceID` values, and traces a `12x12` grid of rays via inline `RayQuery<RAY_FLAG_FORCE_OPAQUE>` to confirm exact hit/miss masks, `CommittedInstanceID()`, and `CommittedRayT()`. When RT extensions are absent, verifies the capability query and fallback path cleanly.

## Adapter Finding
- No bugs were found in `crates/al-rhi/`; all three feature areas passed on both adapters with zero resource, slab, or byte leaks on teardown.
- Both NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`) reported `tess=true`, `pipeline_stats=true`, and `hw_ray_query=true`, and produced identical counters and ray hit results across all three tests:
  - Tessellation: `IAV=3`, `IAP=1`, `VS=3`, `HS=1`, `DS=19`, `CInv=24`, `CPrim=24`, `PS=5202`.
  - Indirect compute dispatch: `count=2` ran `12` threads (`maxX=7`), `count=0` ran `0` threads (`maxX=0`), and `count=3` ran `28` threads (`maxX=15`).
  - RT BLAS/TLAS build + refit: `18/144` rays hit in both frame 0 and frame 1 with exact `InstanceID` and `T`.

## Verification
- **Windows RTX 4060 Ti** (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo test -p al-rhi --test entry614_tessellation_and_indirect_dispatch -- --nocapture`: 3 passed, 0 failed in 0.80s (teardown all zeros).
  - `cargo test -p al-rhi --lib -q`: 303 passed, 0 failed in 52.96s.
- **WSL Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry614_tessellation_and_indirect_dispatch -- --nocapture`: 3 passed, 0 failed in 0.90s (teardown all zeros).
  - `cargo test -p al-rhi --lib -q`: 357 passed, 0 failed, 1 ignored in 7.23s.
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: run after writing this entry.
