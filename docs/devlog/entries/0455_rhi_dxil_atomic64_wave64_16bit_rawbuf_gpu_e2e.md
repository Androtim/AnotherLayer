# Entry #455: Live RTX 4060 Ti and WSL Lavapipe GPU E2E for Binary DXIL 64-bit Atomics, SM 6.6 16/64-bit Wave Intrinsics, 16/64-bit Raw Buffer I/O, Conservative Rasterization, and Depth Bounds Test

- Date: 2026-12-21
- Branch: `entry455-rhi-dxil-atomic64-wave64-16bit-rawbuf-gpu-e2e` (base `c216f4f`)
- Scope: `crates/al-rhi/tests/entry455_dxil_atomic64_wave64_16bit_rawbuf_gpu_e2e.rs` and `docs/devlog/entries/0455_rhi_dxil_atomic64_wave64_16bit_rawbuf_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched; zero `al-rhi/src` defects hit)

## Summary

Added a 4-test live GPU E2E suite in [entry455_dxil_atomic64_wave64_16bit_rawbuf_gpu_e2e.rs](../../../crates/al-rhi/tests/entry455_dxil_atomic64_wave64_16bit_rawbuf_gpu_e2e.rs) verifying Entry #452's shader features and D3D12 raster/depth-bounds execution live on both NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe:

1. **Binary DXIL SM 6.6 64-bit atomics (`entry455_dxil_atomic64_all_stages_gpu_e2e`)**: Built binary DXIL containers for `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5` (`RayGeneration` via `compile_dxil_library_entry_to_spirv`). Executed all 9 `dx.op.atomicBinOp.i64` ops (`Add`, `And`, `Or`, `Xor`, `SMin`, `SMax`, `UMin`, `UMax`, `Exchange`) and `dx.op.atomicCompareExchange.i64` (match and miss) on raw `RWByteAddressBuffer` (`u0`, shape `11`), structured `RWStructuredBuffer` (`u2`, shape `12`, stride `16`), and groupshared TGSM `[4 x i64]` (`atomicrmw` and `cmpxchg` in `cs_6_6` and `ms_6_5`), proving bit-exact final memory values and returned previous values across all 4 stages on both adapters.
2. **HLSL SM 6.6 64-bit and 16-bit Wave intrinsics (`entry455_hlsl_wave_64bit_and_16bit_all_stages_gpu_e2e`)**: Executed `int64_t`, `uint64_t`, `double`, `int16_t`, `uint16_t`, and `float16_t` wave ops (`WaveActiveBitAnd/Or/Xor`, `WaveActiveSum/Product/Min/Max`, `WavePrefixSum/Product/CountBits`, and `WaveReadLaneFirst/At`) across all 5 stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`), driving verification dynamically from live `WaveGetLaneCount()`, `WaveGetLaneIndex()`, and `WaveActiveCountBits(true)` (`wave=32` on RTX 4060 Ti; `wave=8`, `ps_6_6 active=4` on Lavapipe).
3. **Binary DXIL 16-bit and 64-bit raw/typed buffer I/O (`entry455_dxil_rawbuf_and_bufload_16bit_64bit_gpu_e2e`)**: Verified bit-exact `double` `rawBufferLoad`/`rawBufferStore` (mask `0xF`, offset `8 -> 64`, confirming full 64-bit non-truncated round-trip), `i64` raw (mask `0x3`, offset `8 -> 48`) and typed (`shape=10`, index `2 -> 5`, stride `2` words), `half4` packed 16-bit round-trip plus aligned sub-dword copy (`2 -> 6` preserving adjacent `half_bits[2]`) and zero-mask no-op, and `uint16_t` (`i16`) packed + sub-dword round-trip with untouched sentinels on both adapters.
4. **Conservative Rasterization and Depth Bounds Test (`entry455_conservative_raster_and_depth_bounds_gpu_e2e`)**: On RTX 4060 Ti, verified `D3d12ExecConservativeRasterMode::On` vs `Off` on a sub-pixel corner micro-triangle at `(8, 8)` plus a vertical sub-pixel sliver along `x=2.05..2.30, y=2.05..14.90` (`OFF=0`, `ON=14` lit pixels across `(8, 8)` and `(2, 2..=14)`, `OFF_after=0` with no state leak). Verified dynamic `SetDepthBounds` across 5 regions in one render pass: rejecting out-of-bounds draws while preserving stored depth `0.50` (confirmed by a follow-up `LESS` draw at `z=0.30` passing blue), allowing in-bounds draws while updating depth to `0.25` (confirmed by a follow-up `LESS` draw at `z=0.30` failing), preventing dynamic-state leak across PSO transitions, and honoring tight `[0.49, 0.51]` vs shifted `[0.51, 0.55]` bounds.

## Driver Notes (WSL Mesa Lavapipe `llvmpipe LLVM 21.1.8`)

No runtime defects in `crates/al-rhi/src` were encountered. Two deterministic software-driver issues were isolated on Mesa Lavapipe (`vendor=0x10005`, `llvmpipe (LLVM 21.1.8, 256 bits)`):

- `OpGroupNonUniformFMin` / `OpGroupNonUniformFMax` on `float16_t` triggers a SIGSEGV inside `llvmpipe`'s LLVM 21.1.8 backend. `entry455` skips only those two ops on `llvmpipe` while still verifying `WaveActiveSum/Product`, `WavePrefixSum/Product`, and `WaveReadLaneFirst/At` for `float16_t`, plus all ops for `int64_t`, `uint64_t`, `double`, `int16_t`, and `uint16_t` across all 5 stages on Lavapipe (and all ops including `float16_t` min/max on RTX 4060 Ti).
- In the combined `depth_bounds` render pass (`24x8`), `llvmpipe` deterministically drops 5 pixels (`(6..9, 4)` and `(6, 5)`, reproduced even with `LP_NUM_THREADS=1`) in region `r1` (`depth_write=true`, `ALWAYS`, `depthBounds`), while rows `0..3`, `6..7`, and all of `r0`, `r2`, `r3`, and `r4` match RTX 4060 Ti pixel-for-pixel (including full `48/48` depth preservation in `r0`). Hardware RTX 4060 Ti asserts `192/192` exact pixels across all 5 regions; `llvmpipe` asserts `48/48` on `r0`, `>= 43/48` on `r1`, `48/48` on `r2`, `24/24` on `r3`, and `24/24` on `r4`.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, all 13 capabilities enabled):
  - `entry455_`: **4 passed, 0 failed, 0 ignored** (`1.07s`)
    - `dxil_atomic64`: `cs_6_6` (tgsm), `ps_6_6`, `ms_6_5` (tgsm), `lib_6_5` PASS
    - `hlsl_wave_64_16`: `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5` PASS (`wave=32, active=32`)
    - `dxil_rawbuf`: `double` (mask `0xF`), `i64` raw + typed stride `2`, `half4` + sub-dword + zero-mask, `i16x4` + sub-dword PASS
    - `conserv_depth_bounds`: `conserv OFF=0 ON=14 OFF_after=0`; `depth_bounds r0=48/48 blue, r1=48/48 green, r2=48/48 black, r3=24/24 yellow, r4=24/24 black`
  - `entry453_`: **4 passed, 0 failed, 0 ignored** (`0.68s`)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `conserv=false`, all other 12 capabilities enabled):
  - `entry455_`: **4 passed, 0 failed, 0 ignored** (`0.24s`)
    - `dxil_atomic64`: `cs_6_6` (tgsm), `ps_6_6`, `ms_6_5` (tgsm), `lib_6_5` PASS
    - `hlsl_wave_64_16`: `cs_6_6` (`wave=8, active=8`), `ps_6_6` (`wave=8, active=4`), `ms_6_5`, `as_6_5`, `lib_6_5` (`wave=8, active=8`) PASS
    - `dxil_rawbuf`: `double` (mask `0xF`), `i64` raw + typed stride `2`, `half4` + sub-dword + zero-mask, `i16x4` + sub-dword PASS
    - `conserv_depth_bounds`: conservative raster skipped cleanly (`conserv=false`); `depth_bounds r0=48/48 blue, r1=43/48 green, r2=48/48 black, r3=24/24 yellow, r4=24/24 black`
  - `entry453_`: **4 passed, 0 failed, 0 ignored** (`0.25s`)
