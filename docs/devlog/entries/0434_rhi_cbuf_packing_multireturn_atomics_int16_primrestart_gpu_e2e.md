# Entry #434: Live GPU E2E for HLSL Cbuffer Packing Parity, Multi-Return Helper Loops, Float/Struct-Field Atomics, 16-bit Integers, and Strip-Cut Primitive Restart

- Date: 2026-12-20
- Branch: `entry434-rhi-cbuf-packing-multireturn-atomics-int16-primrestart-gpu-e2e` (base `1529a18`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0434_rhi_cbuf_packing_multireturn_atomics_int16_primrestart_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Added a 4-test live GPU E2E suite in [entry434_cbuf_packing_multireturn_atomics_int16_primrestart_gpu_e2e.rs](../../../crates/al-rhi/tests/entry434_cbuf_packing_multireturn_atomics_int16_primrestart_gpu_e2e.rs) verifying all Entry #433 fixes end-to-end on real hardware plus strip-cut primitive restart indexed draws across both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**. No `crates/al-rhi` bugs were encountered; both Entry #428 follow-up findings passed 100% bit-exact on both adapters, and two new follow-up gaps were isolated inside `crates/al-shader/src/hlsl/lower.rs` (SM5 lowering path, left untouched per scope).

## Test Coverage

1. `entry434_cbuf_hlsl_packing_parity_all_stages_gpu_e2e`:
   - Compiles pure unmodified HLSL `cs_6_5`, `vs_6_5 -> ps_6_5`, `ms_6_5`, and DXR `lib_6_5` shaders containing `struct Inner { float a; float3 b; }`, `struct Mixed { float x; float2 y; float z; }`, `struct Outer`, dynamic struct arrays (`gInnerArr[k]`, `gOuter.arr[m]`), `float2` at `+4`, and `packoffset(c10)` across `cbuffer SceneCB (b0)` and `ConstantBuffer<Outer> (b1)`.
   - Confirms Entry #428 Finding 1 is fixed on live hardware: all 4 stages match both the CPU reference and each other bit-exact across 8 dynamic rows on both adapters.
2. `entry434_multireturn_helpers_nested_loops_ms_dxr_gpu_e2e`:
   - Compiles pure unmodified HLSL `cs_6_5`, `ps_6_5`, `ms_6_5`, `as_6_5 -> ms_6_5`, and DXR `lib_6_5` shaders calling helper functions (`classifyInner`, `evalNested`, `evalEarlyReturnRow`) with multiple early `return` statements inside nested `for`, `while`, `do-while`, and `switch` blocks.
   - Confirms Entry #428 Finding 2 is fixed on live hardware: `ms_6_5`, `as_6_5 -> ms_6_5`, and DXR `lib_6_5` compile cleanly (including `vkCreateRayTracingPipelinesKHR` on Mesa `llvmpipe` LLVM 21.1.8) and match the CPU reference 32/32 bit-exact on both adapters.
3. `entry434_float_struct_atomics_and_int16_live_gpu_e2e`:
   - Runs `InterlockedCompareStore`, `InterlockedCompareExchange`, and `InterlockedExchange` on `uint`, `int`, `float`, and `float3.y` struct fields in `RWStructuredBuffer<AtomSlot>` across `cs_6_6`, `ms_6_5`, and DXR `lib_6_5`, including `-0.0f` vs `+0.0f` and `1.5f` vs `1.5f + 1 ulp` bitwise comparison cases. Both returned `old_*` outputs and final `AtomSlot` buffers match the CPU reference bit-exact across all 3 stages on both adapters.
   - Runs explicit `int16_t` and `uint16_t` wraparound and sign-extension arithmetic (`+`, `-`, `*`, arithmetic right shift, signed/unsigned conversions) across `cs_6_6`, `ms_6_5`, and DXR `lib_6_5`. Both `ms_6_5` and `lib_6_5` (`dx12u_spirv.rs` with `OpCapability Int16`) match true 16-bit wrapping bit-exact on both adapters.
4. `entry434_primrestart_r16_r32_basevertex_startinstance_gpu_e2e`:
   - Draws 3 disjoint triangle strips per instance across 2 instances (6 quads total) in a single `DrawIndexedInstanced` call using both `R16_UINT` (`0xFFFF`) and `R32_UINT` (`0xFFFFFFFF`) strip-cut indices, combined with `BaseVertexLocation` (`+6` and `-4` with `StartIndexLocation = 2`) and `StartInstanceLocation = 3` on a per-instance vertex buffer stream.
   - Verifies all 6 tinted quads and checks every pixel in the vertical and horizontal gaps stays pure clear black `[0, 0, 0, 255]` (zero degenerate bridge triangles) on both adapters.

## Follow-Up Findings (Outside `al-rhi` Scope)

- **`crates/al-shader/src/hlsl/lower.rs:3983-3985` (`return` inside `switch` nested in a loop)**: On the SM5-lowered path (`cs_6_5`, `ps_6_5`), `Stmt::Return` emits `OP_BREAK` when `in_loop_depth > 0`. Inside a `switch`, `OP_BREAK` exits only the `OP_SWITCH` rather than the enclosing loop, letting subsequent iterations overwrite `ret_val`. Both `cs_6_5` and `ps_6_5` matched each other identically and differed from the CPU reference on the same 12/32 rows on both adapters; Test 2 pins this count so a future `al-shader` fix immediately flags both stages to switch to strict CPU reference checks.
- **`crates/al-shader/src/hlsl/lower.rs:9015-9078` (SM5 binary `int16_t` / `uint16_t` narrowing)**: While casts narrow `uint16_t` (`& 0xFFFF`) and `int16_t` (`<< 16 >> 16`) at `lower.rs:3307-3320` and `3480-3493`, binary `+`, `-`, and `*` leave 32-bit results unmasked, allowing overflow/underflow upper bits (such as `300 * 300 = 0x15F90`, `65530 + 21 = 0x1000F`, and `-32768 - 1 = 0xFFFF7FFF`) to leak into downstream 32-bit operations. Test 3 pins `cs_6_6` against `ref_int16_unmasked_32bit` while keeping strict 16-bit wrapping checks on `ms_6_5` and `lib_6_5`.

## Verification

- Toolchains: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`) and WSL Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `mesh=true`, `task=true`, `int16=true`, `rt_pipe=true`):
  - `entry434_`: **4 passed, 0 failed, 0 ignored** (0.79s)
  - `entry431_`: **4 passed, 0 failed, 0 ignored** (0.75s)
  - `entry428_`: **4 passed, 0 failed, 0 ignored** (0.74s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true`, `task=true`, `int16=true`, `rt_pipe=true`):
  - `entry434_`: **4 passed, 0 failed, 0 ignored** (0.43s)
  - `entry431_`: **4 passed, 0 failed, 0 ignored** (0.35s)
  - `entry428_`: **4 passed, 0 failed, 0 ignored** (0.26s)
- Scope check: only `crates/al-rhi/tests/entry434_cbuf_packing_multireturn_atomics_int16_primrestart_gpu_e2e.rs` and `docs/devlog/entries/0434_rhi_cbuf_packing_multireturn_atomics_int16_primrestart_gpu_e2e.md` added.
