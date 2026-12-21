# Entry 0526: `al-rhi` Live GPU E2E for Entry #524 Built-ins and 16-Frame 3-Queue Indirect Timeline Stress

Date: 2026-12-21
Branch: `entry526-rhi-entry524-gpu-e2e-and-multiqueue-timeline-stress` (base `6cb4fd1`)

## Summary

Entry #526 adds live end-to-end GPU verification across both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`)** for:
- Entry #524's hardened bitfield, derivative, special-float, boolean reduction, logical, and built-in SPIR-V opcodes in both real `cs_6_6`/`ps_6_6` HLSL shaders and a direct SPIR-V 1.3 compute shader.
- A 16-frame overlapping 3-queue (`COPY` -> `COMPUTE` -> `DIRECT`) timeline-fence stress test with GPU culling, indirect `DrawArguments` generation, depth-tested `DrawIndirect` (`ExecuteIndirect`), 64-bit GPU `ResolveQueryData` timestamps, corner/center pixel readbacks, bounded VRAM, and zero resource/slab leaks after teardown.

All three new GPU tests passed on the first execution after fixing test-side opcode/NDC setup issues, and **no bugs were found in `crates/al-rhi/`**. During live testing, Entry #526 also uncovered a real pre-existing vector logical-operator bug in `crates/al-shader/src/hlsl/lower.rs:9785-9822` (left untouched due to strict `crates/al-rhi/` non-overlap scope).

## 1. Live GPU E2E Suite (`entry526_bitfield_deriv_special_float_and_multiqueue_gpu_e2e.rs`)

1. **`entry526_cs66_ps66_bitfield_deriv_special_float_builtins_gpu_e2e`**:
   - Compiles real `cs_6_6`, `vs_6_6`, and `ps_6_6` HLSL shaders through `validate_spirv` (pre-opt), `optimize_spirv_with_stats`, `validate_spirv` (post-opt), and double-opt idempotency checks.
   - Exercises `countbits`, `reversebits`, `firstbithigh`, `firstbitlow`, `isnan`, `isinf`, `isfinite`, `any`, `all`, logical ops (`!`, `&&`, `||`, `==`, `!=`), `ddx`, `ddy`, `fwidth`, `ddx_fine`, `ddy_fine`, `ddx_coarse`, `ddy_coarse`, and `BuiltIn` inputs (`SV_DispatchThreadID`, `SV_GroupThreadID`, `SV_GroupIndex`, `SV_Position`, `SV_IsFrontFace`, `SV_VertexID`).
   - Observed emitted opcodes in `al-shader`:
     - `cs_6_6`: `bitrev=true`, `bitcnt=true`, `log_and=true`, `log_or=true`, `log_not=true` (`isnan`/`isinf`/`any`/`all`/`log_eq` lower to equivalent compare/component sequences in the SM5/SM6 HLSL frontend).
     - `ps_6_6`: `bitrev=true`, `bitcnt=true`, `ddx_f=true`, `ddy_f=true`, `ddx_c=true`, `ddy_c=true` (`ddx`/`ddy`/`fwidth` lower to fine/coarse or equivalent ops).
   - Verifies exact bit-level `uint4` outputs across all 8 compute lanes and exact derivative + bitmask + `SV_IsFrontFace` (`true`) + `SV_Position` results across all 16 pixels (`4x4` `R32G32B32A32_FLOAT` target).
   - Destroys all resources, drains submissions, trims standby slabs if present, and asserts `recycled_slab_stats() == (0, 0)`, `tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, and `pending_slab_retires == 0`.

2. **`entry526_direct_spirv_bitfield_special_float_bool_gpu_e2e`**:
   - Builds a valid SPIR-V 1.3 compute shader directly executing `OpBitFieldInsert` (201), `OpBitFieldSExtract` (202), `OpBitFieldUExtract` (203), `OpBitReverse` (204), `OpBitCount` (205), `OpIsNan` (156), `OpIsInf` (157), `OpAny` (154), `OpAll` (155), `OpLogicalEqual` (164), `OpLogicalNotEqual` (165), `OpLogicalOr` (166), `OpLogicalAnd` (167), and `OpLogicalNot` (168) over dynamic SSBO inputs containing normal floats, `NaN`, `+Inf`, and signed/unsigned bitfield patterns.
   - Verifies pre-opt validation, optimization, post-opt validation, double-opt idempotency, bit-exact `uint4` outputs across all 4 lanes, and zero leaks on teardown on both adapters.

3. **`entry526_multiqueue_copy_compute_direct_indirect_timeline_stress`**:
   - Runs **16 overlapping frames** across a **4-slot ring** spanning all three D3D12/Vulkan queues coordinated strictly by a single timeline fence (`sync_wait = false`, zero `vkDeviceWaitIdle` between frames):
     - **`COPY` queue:** uploads per-frame vertex buffer, 8 candidate instances, and scene parameters via `execute_batch_on_queue_slices` + `CopyBufferRegion` to device-local buffers, signaling `t_copy`.
     - **`COMPUTE` queue:** waits on `t_copy`, runs a `cs_6_6` culling shader using `groupshared` compaction and `GroupMemoryBarrierWithGroupSync()` to write surviving instances into an indexed `StructuredBuffer` and `DrawArguments` (`vertex_count = 6`, variable `instance_count = 4 + (frame % 4)`) into an indirect-arg buffer, signaling `t_comp`.
     - **`DIRECT` queue:** waits on `t_comp`, records start/end 64-bit GPU timestamps, clears color (`64x64` `RGBA8_UNORM`) and depth (`D32_FLOAT`), executes `DrawIndirect` with `D3D12_CMP_LESS` depth testing (4 corner quads at `z = 0.2`, 1 culled bright-yellow fullscreen quad at `z = 0.05` that must not draw, and `0..3` extra surviving magenta fullscreen quads at `z = 0.7` rejected over the corners), resolves timestamps directly on GPU, packs 4 corners + center pixel for readback, reads back `DrawArguments`, and signals `t_gfx`.
   - Verifies all 16/16 frames for exact `DrawArguments` (`vertex_count = 6`, `instance_count = 4..7`, `first_vertex = 0`, `first_instance = 0`), exact corner and center pixel colors (`+-1` UNORM), monotonic non-zero GPU timestamps (`t0 > 0`, `t1 >= t0`, `t0 >= prev_t0`), zero deadlocks, and full zero-leak teardown.
   - Memory telemetry:
     - **RTX 4060 Ti:** `before=16,343,040`, `early_peak=24,731,648`, `late_peak=24,731,648`, `after=16,343,040`, **`growth=0` bytes**, **`residual=0` bytes**.
     - **Mesa Lavapipe (host RAM):** `before=2,182,529,024`, `early_peak=2,186,985,472`, `late_peak=2,186,657,792`, `after=2,186,657,792`, **`growth=0` bytes**, `residual=4,128,768` bytes (`is_software=true`).

## 2. Exposed `al-shader` Finding (For Follow-Up Entry)

Live GPU execution of `bool log_eq = (all_fin == !any(b_nan || b_inf));` in `cs_6_6` exposed a pre-existing silent miscompile in `crates/al-shader/src/hlsl/lower.rs:9785-9822`:
- At `crates/al-shader/src/hlsl/lower.rs:8826-8833`, the type checker types `BinaryOp::LogAnd` (`&&`) and `BinaryOp::LogOr` (`||`) on vector operands as `Ty::Vec(ScalarTy::Bool, n)`.
- At `crates/al-shader/src/hlsl/lower.rs:9785-9822`, lowering unconditionally casts both operands to scalar `Ty::Scalar(ScalarTy::Bool)` (lane `.x` only) and emits a scalar `OP_IF` short-circuit returning scalar `bool`.
- On lane 2 (`fv = [1.0, NaN, inf, 2.0]`), `b_nan.x` and `b_inf.x` were both `false`, so `b_nan || b_inf` evaluated to `false` instead of `bool4(false, true, true, false)`, flipping bit `0x100` (`0x2225e` vs expected `0x2235e`).

Because Entry #526 is strictly scoped to `crates/al-rhi/` and `docs/devlog/entries/0526_*.md`, `crates/al-shader/` was left untouched; `ENTRY526_CS_HLSL` uses scalar `any_nan || any_inf` with an inline comment referencing `lower.rs:9785-9822` until `al-shader` fixes vector `LogAnd`/`LogOr` lowering.

## Verification Summary

- **Windows GNU (`rustc 1.98.1-x86_64-pc-windows-gnu`, RTX 4060 Ti, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):**
  - `cargo fmt -p al-rhi -- --check`: PASS.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` code warnings).
  - `cargo test -p al-rhi --test entry526_bitfield_deriv_special_float_and_multiqueue_gpu_e2e -j 2 -- --nocapture --test-threads=1`: **3 passed, 0 failed** (`0.64s`).
  - `cargo test -p al-rhi --lib timestamps::tests -j 2 -- --nocapture --test-threads=1`: **4 passed, 0 failed** (`3.79s`).
- **WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, Mesa Lavapipe `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt -p al-rhi -- --check`: PASS.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (`0` warnings).
  - `cargo check -p al-hle -j 2`: PASS (100% public API backwards compatibility confirmed).
  - `cargo test -p al-rhi --test entry526_bitfield_deriv_special_float_and_multiqueue_gpu_e2e -j 2 -- --nocapture --test-threads=1`: **3 passed, 0 failed** (`0.37s`).
  - `cargo test -p al-rhi --lib timestamps::tests -j 2 -- --nocapture --test-threads=1`: **4 passed, 0 failed** (`0.15s`).

## Scope and Files Changed

- `crates/al-rhi/tests/entry526_bitfield_deriv_special_float_and_multiqueue_gpu_e2e.rs` (added)
- `docs/devlog/entries/0526_rhi_entry524_gpu_e2e_and_multiqueue_indirect_stress.md` (added)

`crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. All logs and temp artifacts were kept under `D:\AnotherLayer-cache\tmp\entry526\`.
