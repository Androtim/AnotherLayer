# Entry 623: M14/M15 `al-rhi` Live Dual-Adapter E2E for HDR FP16 4x MSAA Resolve, Instanced Step-Rates, 256B CBV Ring, and `SetPredication`

## Summary

Added a live dual-adapter GPU integration test suite in [`crates/al-rhi/tests/entry623_predication_fp16_msaa_instanced.rs`](../../../crates/al-rhi/tests/entry623_predication_fp16_msaa_instanced.rs) exercising three D3D12-to-Vulkan hardware paths on both NVIDIA GeForce RTX 4060 Ti and WSL Lavapipe (`llvmpipe`, LLVM 21.1.8). All three paths worked without any code changes to `crates/al-rhi/src/`, with identical pixel results and zero resource or slab leaks on teardown.

## What Was Verified

1. **HDR FP16 (`R16G16B16A16_FLOAT`) 4x MSAA Render + `ResolveSubresource` + Readback**
   - Rendered a diagonal triangle outputting HDR color `[2.5, 0.5, 0.25, 1.0]` onto a `64x64` 4x MSAA `R16G16B16A16_FLOAT` target cleared to `[0.0, 0.0, 0.0, 1.0]`, resolved to a single-sample `R16G16B16A16_FLOAT` texture, and decoded IEEE-754 half-float pixels back on the CPU.
   - Confirmed exact agreement on both adapters: `2016` interior pixels preserved `~2.5` (no clamping to `1.0`), `2016` background pixels stayed at `0.0`, and `64` diagonal edge pixels resolved to anti-aliased intermediate values (`1.25`).

2. **Instanced Vertex Buffer Step-Rates (`step_rate=1` and `step_rate=2`) + 256B CBV Upload Ring**
   - Drew `8` instances in one `DrawInstanced` call using per-vertex geometry (`slot 0`), per-instance position and base color (`slot 1`, `step_rate=1`), and pair-shared accent color (`slot 2`, `step_rate=2`) via `VK_EXT_vertex_attribute_divisor`.
   - Issued `4` consecutive quadrant draws bound to distinct `256`-byte offsets (`0`, `256`, `512`, `768`) inside a single shared constant buffer upload ring and verified exact distinct RGBA readback for every column and quadrant.

3. **Conditional Rendering (`SetPredication` `EQUAL_ZERO` and `NOT_EQUAL_ZERO`)**
   - Exercised `VK_EXT_conditional_rendering` across all four combinations of predicate op and buffer value (`EQUAL_ZERO` with `0` skipped, `EQUAL_ZERO` with `1` drawn, `NOT_EQUAL_ZERO` with `0` drawn, `NOT_EQUAL_ZERO` with `1` skipped), then cleared predication (`buffer_res_id=0`) and verified an unconditional center draw succeeded.

## Test Results

- **NVIDIA GeForce RTX 4060 Ti** (`D:\AnotherLayer-cache\target-gpu-slot4`):
  - `cargo test -p al-rhi --test entry623_predication_fp16_msaa_instanced`: `3 passed; 0 failed` (`active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0` on every test).
  - `cargo test -p al-rhi --lib -q`: `303 passed; 0 failed`.
- **WSL Lavapipe** (`/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: clean.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed with `0` warnings.
  - `cargo test -p al-rhi --test entry623_predication_fp16_msaa_instanced`: `3 passed; 0 failed` (identical pixel counts and zero teardown leaks).
  - `cargo test -p al-rhi --lib -q`: `357 passed; 0 failed; 1 ignored`.
  - `cargo run -p xtask -- policy`: PASS (`1209` files scanned).
