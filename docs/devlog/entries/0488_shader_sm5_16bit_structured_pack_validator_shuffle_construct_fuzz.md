# Entry 0488: SM5 16-Bit StructuredBuffer Packing/Unpacking, EntryPoint/Shuffle/Construct Validator, and 2,640 Fuzz Cases

Date: 2026-12-21
Branch: `entry488-shader-sm5-16bit-structured-pack-validator-shuffle-construct-fuzz` (base `1e7e998`)
Scope: `crates/al-shader/**` and `docs/devlog/entries/0488_shader_sm5_16bit_structured_pack_validator_shuffle_construct_fuzz.md` only (`Cargo.toml`, `Cargo.lock`, `crates/al-rhi`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `xtask` untouched).

## Summary

1. **Closed Entry #484's 16-Bit StructuredBuffer Packing/Unpacking Gap (`crates/al-shader/src/hlsl/lower.rs` and `crates/al-shader/src/sm5_spirv.rs`):**
   - Entry #484 proved that non-DX12U HLSL `StructuredBuffer<float16_t4>` (stride=8) and `RWStructuredBuffer<uint16_t2>` (stride=4) emitted exact DXBC byte strides, but `OP_LD_STRUCTURED` and `OP_STORE_STRUCTURED` still moved raw 32-bit words without packing or unpacking 16-bit lanes (`gIn[0]` holding `f16(1.0, -0.0)` returned packed `0x80003C00`, and adjacent `gOut[i]` writes overlapped by 4 bytes).
   - **`crates/al-shader/src/hlsl/lower.rs`**:
     - Added `structured_elem_stride_bytes`, `emit_unpack_16bit_half`, `emit_pack_16bit_half`, `emit_pack_16bit_pair`, `emit_store_16bit_half_atomic`, and `emit_16bit_byte_addr_and_shift`.
     - Updated `load_from_structured_rel_dyn` for `float16_t`, `int16_t`, `uint16_t`, and their 2/3/4-component vectors: aligned vec2/vec3/vec4 loads read exact 4-byte/8-byte words (`OP_LD_STRUCTURED` with mask `0x1`/`0x3`) and unpack low/high 16-bit lanes using `OP_F16TOF32` (`UnpackHalf2x16`), `OP_AND`/`OP_USHR` (zero-extension), or `OP_ISHL`/`OP_ISHR` (sign-extension). Sub-word, dynamic-offset, and non-multiple-of-4 stride accesses compute exact byte-address half-lane shifts (`0` or `16`).
     - Updated `store_to_structured_typed_rel_dyn` for 16-bit scalars and vectors: aligned vec2/vec4 stores pack `(lo, hi)` pairs into exact 4-byte/8-byte words (`OP_F32TOF16` + `OP_AND` + `OP_ISHL` + `OP_OR`) and write directly via `OP_STORE_STRUCTURED` without touching adjacent entries. Single 16-bit scalars, trailing `z` lanes on vec3, sub-word offsets, dynamic offsets, and non-multiple-of-4 strides write each 16-bit lane safely with `OP_ATOMIC_AND` + `OP_ATOMIC_OR` so neighboring halves in the same 32-bit word are preserved.
     - Kept the SM5-routed path free of `OpCapability Float16` / `Int16`.
   - **`crates/al-shader/src/sm5_spirv.rs`**:
     - Lowered minimum structured buffer stride clamping from `.max(4)` to `.max(2)` for `DclResourceStructured`, `DclUavStructured`, and `DclTgsmStructured`, and sized TGSM arrays using `stride.saturating_mul(count.max(1)).div_ceil(4).max(1)`.
     - Added exact `stride_bytes` to `ResolvedBufInfo` and added `emit_buf_word_idx`, updating `LdStructured`, `StoreStructured`, `resolve_atomic_ptr`, and `bufinfo` (`OpArrayLength`) so non-multiple-of-4 strides (`2` bytes for 16-bit scalars, `6` bytes for 16-bit vec3) compute exact word indices `(addr * stride_bytes + byte_off) >> 2`.

2. **Strengthened `validate_spirv` for Entry Points, Vector Shuffles, and Composite Construction (`crates/al-shader/src/spirv.rs`):**
   - `OpEntryPoint`: checks at least 3 operands, verifies the name literal is null-terminated, verifies the entry function ID is a declared `OpFunction`, and verifies every interface ID is a declared `OpVariable`.
   - `OpVectorShuffle`: checks result and both vector operands are `OpTypeVector` with identical component types, checks selector literal count equals result vector width, and checks every selector is `< len1 + len2` or `0xFFFF_FFFF`.
   - `OpCompositeConstruct`: checks result type is vector, matrix, struct, or array; for vectors, verifies every constituent matches the scalar element type or a sub-vector of that element type and total lanes equal result width; for matrices, structs, and fixed-length arrays, verifies exact element counts and matching element types.
   - Note: running the full `al-shader` suite against the stricter validator produced 0 failures across all 51 targets.

3. **New Entry #488 Test Suite (`crates/al-shader/tests/entry488_sm5_16bit_structured_pack_validator_shuffle_construct_fuzz.rs`):**
   - `entry488_sm5_16bit_structured_pack_unpack_spirv_and_semantics`: checks DXBC strides, pre-opt/post-opt/double-opt idempotence, zero `Float16`/`Int16` capability leakage, and packing/unpacking opcodes across `cs_6_6`, `ps_6_6`, and `vs_6_6` for `float16_t2/4`, `uint16_t2/4`, and `int16_t2/4`; then runs a simulated SPIR-V compute interpreter on the emitted SPIR-V words to prove bit-exact `float16_t4` unpacking (including `-0.0` = `0x8000_0000` from `0x8000_3C00`), `uint16_t2` non-overlapping 4-byte writes, `int16_t2` sign extension and round-trip packing, `float16_t2` round-trip packing, and non-multiple-of-4 strides (`uint16_t` stride=2 and `float16_t3` stride=6).
   - `entry488_validate_spirv_entry_point_shuffle_construct`: positive combined module plus negative `OpEntryPoint` cases (non-function ID, non-variable interface ID, unterminated name literal).
   - `entry488_validate_spirv_construct_negative_cases`: 14 negative cases covering `OpVectorShuffle` (non-vector result, non-vector operand, component mismatch, selector count mismatch, out-of-bounds selector) and `OpCompositeConstruct` (vector lane mismatch, vector element mismatch, matrix column count/type mismatch, struct member count/type mismatch, array length/element type mismatch, non-composite result).
   - `entry488_deterministic_fuzz_2640_cases`: 2,640 deterministic cases (528 per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`) combining 16-bit structured loads/stores, swizzles, composite constructions, `if/else`, `switch`, and `[loop] for` control flow (pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

## Note for Downstream GPU E2E Follow-Up

- `crates/al-rhi/tests/entry484_msaa_swapchain_resolve_hs_split_cp_16bit_cs_gpu_e2e.rs` was intentionally left untouched (outside Entry #488 scope). Because Entry #488 fixes 16-bit lane packing/unpacking in `al-shader`, Entry #484's temporary assertions checking raw packed `0x8000_3C00` words and `gOut[i * 2]` spacing can now be updated to assert unpacked `f32` values and tightly-packed `gOut[i]` writes on live GPU.

## Verification Matrix

| Check | Target / Toolchain | Result |
| --- | --- | --- |
| `cargo fmt -p al-shader -- --check` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS (`FMT_EXIT=0`) |
| `cargo clippy -p al-shader --tests -- -D warnings` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS (`WIN_CLIPPY_EXIT=0`, 0 warnings, 0 errors) |
| `cargo clippy -p al-shader --tests -j 2 -- -D warnings` | WSL (`rustc 1.100.1`) | PASS (`WSL_CLIPPY_EXIT=0`, 0 warnings, 0 errors) |
| `cargo test -p al-shader --quiet` | Windows (`1.98.1-x86_64-pc-windows-gnu`, CPU-only) | PASS (51 targets, 565 passed, 0 failed, 0 ignored) |
| Policy check (forbidden tokens, em dashes, spaced en dashes) | Changed lines + new test + devlog | PASS (0 hits) |

## Files Changed

- `crates/al-shader/src/hlsl/lower.rs`
- `crates/al-shader/src/sm5_spirv.rs`
- `crates/al-shader/src/spirv.rs`
- `crates/al-shader/tests/entry488_sm5_16bit_structured_pack_validator_shuffle_construct_fuzz.rs` (new)
- `docs/devlog/entries/0488_shader_sm5_16bit_structured_pack_validator_shuffle_construct_fuzz.md` (new)
