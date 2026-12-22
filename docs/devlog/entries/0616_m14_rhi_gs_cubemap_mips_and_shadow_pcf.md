# Entry 0616: M14/M15 `al-rhi` Live GPU E2E: Geometry Shader Expansion, 6-Face Cubemap Render/Sample, and Shadow PCF

## Summary
Added a dual-adapter live GPU integration test suite in `crates/al-rhi/tests/entry616_gs_cubemap_and_shadow_pcf.rs` covering three D3D12 hardware feature areas in `al-rhi` (advancing Issue #84):
1. **Geometry shader (`gs_5_0`) point-to-quad expansion with `PipelineStatistics`:** Feeds two input points (`POINTLIST`) through `vs_5_0`, `gs_5_0`, and `ps_5_0`. The geometry shader expands each point into a distinct colored 2-triangle quad using `TriangleStream` (4 vertices each) on a `64x64` `R8G8B8A8_UNORM` target. Wraps the draw in a `D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS` query to verify `gs_invocations >= 2` and `gs_primitives >= 4`, checks exact RGBA readback pixels for both quads and the untouched background center, and verifies zero leaks on teardown.
2. **6-face `TextureCube` (`ArraySize = 6`, 2 mip levels) render-to-face and `SampleLevel` readback:** Allocates a `16x16` RGBA8 cubemap with 6 array slices and 2 mip levels, renders six unique solid colors into faces `0..6` (`+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z`) at mip 0 and half-intensity colors at mip 1 using per-face `D3d12ExecRenderTarget` slices, transitions the cubemap to `PIXEL_SHADER_RESOURCE`, and samples all 6 faces with `TextureCube::SampleLevel` using the six cardinal direction vectors into a `6x2` output target. Verifies exact RGBA values for all 6 faces at both mip levels with zero leaks on teardown.
3. **Depth shadow map with `SamplerComparisonState` (`SampleCmpLevelZero` PCF) and `MaxAnisotropy = 16`:** Clears a `32x32` `D32_FLOAT` shadow map to `1.0`, renders a depth occluder covering the left half at `z = 0.25`, transitions the depth texture from `DEPTH_WRITE` to `PIXEL_SHADER_RESOURCE` (`R32_FLOAT` SRV), and samples it with `SampleCmpLevelZero` at `compare_z = 0.5`. Verifies that the occluded left half outputs `0` (shadowed) and the unoccluded right half outputs `255` (lit). Also uploads an `8x8` solid green texture and binds it through an anisotropic sampler (`MaxAnisotropy = 16`) to confirm clean creation, execution, and exact `G = 200` sampling alongside the shadow map with zero leaks on teardown.

## Adapter Finding
- No bugs were found in `crates/al-rhi/`; all three feature areas passed on both adapters with zero resource, slab, or byte leaks on teardown (`active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`).
- Both NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`) reported `gs=true`, `pipeline_stats=true`, and `aniso=true (max=16.0)`, and produced identical counters and pixel readbacks across all three tests:
  - Geometry shader expansion: `IAV=2`, `IAP=2`, `VS=2`, `GSI=2`, `GSP=4`, `PS=512`.
  - 6-face cubemap: all 6 faces (`+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z`) at mip 0 and mip 1 matched exact RGBA.
  - Depth shadow PCF + `MaxAnisotropy = 16`: left half `R=0` (shadowed), right half `R=255` (lit), `G=200`.

## Verification
- **Windows RTX 4060 Ti** (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo test -p al-rhi --test entry616_gs_cubemap_and_shadow_pcf -- --nocapture`: 3 passed, 0 failed in 0.82s (teardown all zeros).
  - `cargo test -p al-rhi --lib -q`: 303 passed, 0 failed in 59.84s.
- **WSL Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry616_gs_cubemap_and_shadow_pcf -- --nocapture`: 3 passed, 0 failed in 0.31s (teardown all zeros).
  - `cargo test -p al-rhi --lib -q`: 357 passed, 0 failed, 1 ignored in 5.55s.
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: run after writing this entry.
