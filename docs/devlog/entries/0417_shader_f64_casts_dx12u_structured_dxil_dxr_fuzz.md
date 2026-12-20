# Entry #417: HLSL f64/64-bit Conversions, DX12U Structured Buffers, and Binary DXIL lib_6_5 DXR Hardening

- Date: 2026-12-20
- Branch: `entry417-shader-f64-casts-dx12u-structured-dxil-dxr-fuzz` (base `ada2678`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0417_shader_f64_casts_dx12u_structured_dxil_dxr_fuzz.md` only (0 external crates; `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Closed the HLSL `X3017` gap flagged in Entry #414 by adding full `double` / `double2..4` and 64-bit integer scalar/vector conversions plus `asdouble` and 3-argument `asuint` across both the SM5/SM6 DXBC-to-SPIR-V path and the direct DX12 Ultimate path with independent `OpCapability Float64` and `OpCapability Int64` gating. Completed `StructuredBuffer<T>`, `RWStructuredBuffer<T>`, `AppendStructuredBuffer<T>`, and `ConsumeStructuredBuffer<T>` parity in `dx12u_spirv.rs` with demand-allocated hidden counter bindings, audited and hardened binary DXIL `lib_6_5` DXR stage rules and interface variables, and verified everything with unit tests plus 2,640 deterministic HLSL fuzz cases.

## Changes

1. **Full HLSL `double` (f64) and 64-bit integer scalar/vector conversions (`dxbc.rs`, `sm5_spirv.rs`, `hlsl/lower.rs`, `hlsl/dx12u_spirv.rs`)**:
   - Added internal SM5/SM6 extension opcodes `0x370..=0x37E` (`F32ToF64`, `F64ToF32`, `F64ToI32`, `F64ToU32`, `I32ToF64`, `U32ToF64`, `F64ToI64`, `F64ToU64`, `I64ToF64`, `U64ToF64`, `F32ToI64`, `F32ToU64`, `I64ToF32`, `U64ToF32`, `F64NeZero`) and wired `OP_F_CONVERT` plus lazy `ensure_i64_type` / `ensure_v2u32_type` in `sm5_spirv.rs`.
   - Added `is_64bit_scalar`, 2-register storage in `reg_count_for` for `double3`/`double4`/`int64_t3`/`int64_t4`/`uint64_t3`/`uint64_t4`, and `convert_scalar_to_temp` in `hlsl/lower.rs`, updating `cast_val`, `eval_construct`, and `eval_member` swizzles for all 64-bit scalar and vector forms.
   - Fixed `hlsl/dx12u_spirv.rs` `coerce_scalar` (adding `Float <-> Double`, `Bool <-> Double`, and vector-splatted 64-bit constants), `emit_binary` arithmetic/shift/comparison handling for `Double` and `Int64`, unary negate/inc/dec for 64-bit types, and added `asdouble(lo, hi)` plus 3-argument `asuint(double, out lo, out hi)` using `v2u32` bitcasts (rejecting 1-argument `asuint(double)` with `X3013`).
   - Strictly gated `OpCapability Float64` and `OpCapability Int64` independently on actual usage: ordinary `f32` shaders emit neither, pure `double` shaders (including `asdouble`/`asuint`) emit `Float64` without `Int64`, and pure `int64_t`/`uint64_t` shaders emit `Int64` without `Float64`.

2. **Complete DX12U structured buffer parity (`hlsl/dx12u_spirv.rs`)**:
   - Added `AppendStructuredBuffer<T>` and `ConsumeStructuredBuffer<T>` declarations alongside `StructuredBuffer<T>` and `RWStructuredBuffer<T>`, plus AST scanning (`collect_counter_used_buffers`) so hidden `DxbcBindingKind::UavCounter` SSBOs (`spirv_binding_for_uav_counter`) are emitted only for `Append`/`Consume` buffers or `RWStructuredBuffer<T>` variables that actually call `.IncrementCounter()` / `.DecrementCounter()`.
   - Implemented `ResourceBindingInfo::StructuredBuf` method lowering for `.Load(idx)`, `.GetDimensions(numStructs, stride)` (`OpArrayLength` + aligned `std430` stride), `.IncrementCounter()`, `.DecrementCounter()`, `.Append(val)`, and `.Consume()`, reusing `copy_layout_to_plain` / `copy_plain_to_layout` for nested user structs and supporting `rwbuf[i].inner.field = val`.

3. **Binary DXIL `lib_6_5` DXR container audit and hardening (`dxil.rs`, `dxil_sm66_dxr_tests.rs`)**:
   - Fixed `FuncArg` interface variable creation so `RayGeneration` and `Intersection` shaders never emit bogus `IncomingRayPayloadKHR` or `HitAttributeKHR` interface variables, restricting `IncomingCallableDataKHR` to `Callable` and `IncomingRayPayloadKHR`/`HitAttributeKHR` to `Miss`/`AnyHit`/`ClosestHit`.
   - Added explicit stage validation guards for `DXOP_IGNORE_HIT` (`AnyHit` only), `DXOP_ACCEPT_HIT_AND_END_SEARCH` (`AnyHit` only), and `DXOP_TRACE_RAY` (`RayGeneration`/`ClosestHit`/`Miss` only), complementing existing guards on `DXOP_REPORT_HIT` and `DXOP_CALL_SHADER`.
   - Added `entry417_binary_dxil_lib_6_5_all_6_dxr_stages_opt_and_iface_audit` (validating all 6 DXR stages pre-opt, post-opt, and double-opt with idempotence checks) and `entry417_dxil_dxr_stage_guards_reject_wrong_stage`.

4. **Integration tests and 2,640-case fuzz suite (`crates/al-shader/tests/entry417_f64_casts_dx12u_structured_dxil_dxr_fuzz.rs`)**:
   - Added targeted tests covering SM5/SM6 and DX12U `double`/`double2..4` and `int64_t`/`uint64_t` casts, `asdouble`/`asuint`, strict independent capability gating, 1-arg `asuint(double)` rejection, and all 4 structured buffer types with nested structs and counter binding verification across `ms_6_5`, `as_6_5`, and `lib_6_5`.
   - Added `entry417_fuzz_2640_f64_casts_structured_and_dxr` running 2,640 deterministic cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`, validated pre-opt, post-opt, and double-opt with `validate_spirv` (0 panics).

## Verification

- Toolchain: `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader`: PASS (470 passed, 0 failed, 0 ignored; 292 unit tests + 178 integration tests across 28 integration test binaries including 2,640 deterministic fuzz cases)
- Policy check: zero em dashes, zero banned identifiers, and only `crates/al-shader/**` and `docs/devlog/entries/0417_*.md` modified.
