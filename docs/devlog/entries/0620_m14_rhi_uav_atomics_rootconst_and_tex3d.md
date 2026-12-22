# Entry 0620: M14/M15 `al-rhi` Live GPU E2E: 32-Bit Root Constants, Multi-Workgroup UAV Atomics, and `Texture3D` Volume Write/Sample

## Summary
Added a dual-adapter live GPU integration test suite in `crates/al-rhi/tests/entry620_uav_atomics_rootconst_tex3d.rs` covering three D3D12 hardware feature areas in `al-rhi` (advancing Issue #84):
1. **32-bit root constants and compute-to-graphics `StructuredBuffer` handoff:** Dispatches a compute shader (`cs_5_0`) parameterized by 16 32-bit root constants (`InlineConstants` / `SetComputeRoot32BitConstants`) to write 4 distinct RGBA colors into an `RWStructuredBuffer`, inserts a UAV-to-SRV resource barrier, and renders 4 screen quadrants in a graphics pass. Each quadrant draw binds its own graphics root constants (`SetGraphicsRoot32BitConstants`) selecting a color index from the `StructuredBuffer` (`SRV`). Verifies exact RGBA readback (tolerance `<= 1` for UNORM rounding) for all 4 quadrants and zero leaks on teardown.
2. **Multi-workgroup UAV atomics and `groupshared` reduction:** Dispatches `16` workgroups x `64` threads (`1,024` threads total). Each thread writes `dtid.x + 1` into `groupshared` arrays (`s_sum`, `s_min`, `s_max`), synchronizes with `GroupMemoryBarrierWithGroupSync`, and performs a parallel tree reduction across strides `32, 16, 8, 4, 2, 1`. Lane 0 in each workgroup updates global `RWByteAddressBuffer` slots using `InterlockedAdd`, `InterlockedMin`, `InterlockedMax`, and `InterlockedCompareExchange` (against sentinel `0xCAFEBABE`). Verifies exact deterministic sum (`524,800`), min (`1`), max (`1,024`), workgroup arrival count (`16`), and strictly single-winner compare-exchange (`cas_winners = 1`) with zero leaks on teardown.
3. **3D volume texture (`Texture3D`, `8x8x8` `R8G8B8A8_UNORM`) compute write and trilinear slice sample:** Dispatches a compute shader writing all `8` depth slices via `RWTexture3D` with distinct per-slice RGB gradients (`r = z/7`, `g = x/7`, `b = y/7`, `a = 1`), transitions the volume from `UNORDERED_ACCESS` to `PIXEL_SHADER_RESOURCE`, and samples 4 distinct `(u, v, w)` depth coordinates (`z = 0, 2, 5, 7`) in a fullscreen graphics pass using a trilinear clamp sampler (`SampleLevel`). Verifies exact RGBA readback for all 4 slices and zero leaks on teardown.

## Adapter Finding
- No bugs were found in `crates/al-rhi/`; all three feature areas passed on the first run across both adapters with zero resource, slab, or byte leaks on teardown (`active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`).
- Both NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`) produced exact matching results:
  - Root constants + `StructuredBuffer` handoff: all 4 quadrants matched exact RGBA.
  - Multi-workgroup UAV atomics + `groupshared`: `sum=524800`, `min=1`, `max=1024`, `wgs=16`, `cas_winners=1`. RTX 4060 Ti elected `winner_group=7` (`cas=0x12340007`); Lavapipe elected `winner_group=0` (`cas=0x12340000`).
  - `Texture3D` compute write + trilinear slice sample: all 4 depth slices (`z = 0, 2, 5, 7`) matched exact RGBA.

## Verification
- **Windows RTX 4060 Ti** (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo test -p al-rhi --test entry620_uav_atomics_rootconst_tex3d -- --nocapture`: 3 passed, 0 failed in 1.59s (teardown all zeros).
  - `cargo test -p al-rhi --lib -q`: 303 passed, 0 failed in 55.66s.
- **WSL Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry620_uav_atomics_rootconst_tex3d -- --nocapture`: 3 passed, 0 failed in 1.03s (teardown all zeros).
  - `cargo test -p al-rhi --lib -q`: 357 passed, 0 failed, 1 ignored in 7.69s.
  - `cargo run -p xtask -- policy`: passed (1,204 files scanned).
  - `cargo run -p xtask -- devlog-check`: run after writing this entry.
