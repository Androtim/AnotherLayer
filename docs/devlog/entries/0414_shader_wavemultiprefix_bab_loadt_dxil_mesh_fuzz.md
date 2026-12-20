# Entry #414: SM 6.6 WaveMultiPrefix*, Templated ByteAddressBuffer Load<T>/Store<T>, and DXIL ms_6_5/as_6_5 Hardening

- Date: 2026-12-20
- Branch: `entry414-shader-wavemultiprefix-bab-loadt-dxil-mesh-fuzz` (base `fefaf6f`)
- Scope: `crates/al-shader/**` and `docs/devlog/entries/0414_shader_wavemultiprefix_bab_loadt_dxil_mesh_fuzz.md` only (0 external crates; `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Added HLSL parity for all 6 SM 6.6 `WaveMultiPrefix*` intrinsics across both the SM5/SM6 DXBC-to-SPIR-V path and the direct DX12 Ultimate path, wired templated `ByteAddressBuffer.Load<T>` and `RWByteAddressBuffer.Load<T>` / `Store<T>` into `dx12u_spirv.rs` (matching the existing `lower.rs` support), hardened DXIL binary `ms_6_5` / `as_6_5` lowering with collision-free `PerPrimitiveEXT` locations, `SV_PrimitiveID` output support, and explicit stage guards, and validated the changes with binary DXIL container tests plus 2,640 deterministic HLSL fuzz cases.

## Changes

1. **SM 6.6 `WaveMultiPrefix*` parity (`dxbc.rs`, `hlsl/sm5_emit.rs`, `hlsl/intrinsics.rs`, `sm5_spirv.rs`, `hlsl/dx12u_spirv.rs`)**:
   - Added internal SM5/SM6 opcodes `0x360..=0x36E` covering `WaveMultiPrefixSum`, `WaveMultiPrefixProduct`, `WaveMultiPrefixCountBits`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixBitOr`, and `WaveMultiPrefixBitXor` for 32-bit and 64-bit integer/floating types (`int`, `uint`, `float`, `int64_t`, `uint64_t`, `double`, plus vectors).
   - Lowered `WaveMultiPrefixCountBits` with `OpGroupNonUniformBallot` + `OpBitwiseAnd` + `OpGroupNonUniformBallotBitCount` (`ExclusiveScan`), requiring only `GroupNonUniform` and `GroupNonUniformBallot`.
   - Lowered `WaveMultiPrefix{Sum,Product,BitAnd,BitOr,BitXor}` using a portable convergent 4-word ballot + `FindILsb` + `OpGroupNonUniformShuffle` loop across all 128 bits of the `uint4` mask without vendor extensions or `GroupNonUniformArithmetic`, strictly gating `GroupNonUniformVote`, `GroupNonUniformBallot`, `GroupNonUniformShuffle`, `Int64`, and `Float64` on actual usage.
   - Added entry-block `Function` storage-class scratch variables in `sm5_spirv.rs` gated strictly on `uses_wmp_*`, plus `ensure_f64_type` / `const_f64_bits` for exact 64-bit floating-point reduction without truncation.
   - Supported all 6 intrinsics across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`.

2. **Templated `ByteAddressBuffer.Load<T>` and `RWByteAddressBuffer.Load<T>` / `Store<T>` (`hlsl/dx12u_spirv.rs`)**:
   - Replaced the ignored type parameter in `ExprKind::TemplatedMethodCall` with a dedicated `emit_templated_method_call` handler for `ByteAddressBuffer` and `RWByteAddressBuffer`.
   - Implemented recursive word-aligned lowering (`load_from_raw_typed` and `store_to_raw_typed`) supporting `bool`, `int`, `uint`, `float`, `int64_t`, `uint64_t`, `double`, vectors, `row_major` and `column_major` matrices, nested structs with aligned member offsets, and arrays.
   - Verified read-only `ByteAddressBuffer.Store<T>` fails with `X3020` and standard comparison expressions (`a.x < b && c > d`) continue to parse without ambiguity.

3. **DXIL binary `ms_6_5` / `as_6_5` audit and hardening (`dxil.rs`, `dxil_mesh_sm66_tests.rs`)**:
   - Added collision detection for non-builtin `PerPrimitiveEXT` outputs against vertex outputs in `ShaderStage::Mesh`, shifting colliding primitive outputs past the highest vertex `Location` via `prim_loc_map` while leaving non-colliding layouts unchanged.
   - Added `SV_PrimitiveID` built-in output support (`BuiltIn PrimitiveId` + `PerPrimitiveEXT`) on mesh primitive outputs (`out_prim_id_var`).
   - Added explicit stage validation errors for `DXOP_EMIT_INDICES`, `DXOP_GET_MESH_PAYLOAD`, `DXOP_STORE_VERTEX_OUTPUT`, and `DXOP_STORE_PRIMITIVE_OUTPUT` when used outside `ShaderStage::Mesh`.
   - Added 3 unit tests constructing minimal binary LLVM bitcode `ms_6_5` and `as_6_5` modules (`entry414_binary_dxil_ms_6_5_container_collision_free_and_opt`, `entry414_binary_dxil_as_6_5_container_dispatch_mesh_and_opt`, and `entry414_dxil_mesh_stage_guards_reject_wrong_stage`), validated pre-opt, post-opt, and double-opt with `validate_spirv`.

4. **Integration tests and 2,640-case fuzz suite (`crates/al-shader/tests/entry414_wavemultiprefix_bab_loadt_dxil_mesh_fuzz.rs`)**:
   - Added targeted tests covering all 6 `WaveMultiPrefix*` intrinsics and capability gating across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`, exact 64-bit `uint64_t` / `int64_t` / `double` lowering, and templated `ByteAddressBuffer` `Load<T>` / `Store<T>` round-trips with comparisons and negative read-only store checks.
   - Added `entry414_fuzz_2640_wavemultiprefix_bab_loadt_mesh` exercising 2,640 deterministic cases across all 5 profiles, validated pre-opt, post-opt, and double-opt with `validate_spirv` (0 panics).

## Verification

- Toolchain: `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`
- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader`: PASS (464 passed, 0 failed, 0 ignored; 290 unit tests + 174 integration tests across 27 integration test binaries including 2,640 deterministic fuzz cases)
- Policy check: zero em dashes, zero banned identifiers, and only `crates/al-shader/**` and `docs/devlog/entries/0414_*.md` modified.
