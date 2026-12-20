# Entry 0399: Native HLSL Legacy Sampler Syntax, `tex*` Intrinsics, Preprocessor Hardening, and 2,640 Fuzz Cases

Date: 2026-12-20
Branch: `entry399-shader-hlsl-legacy-sampler-tex2d-preproc-fuzz` (base `4eaa02f`)

## Summary

Added native HLSL parsing and SM5/SPIR-V lowering in `crates/al-shader` for legacy DX9/DX10/DX11 sampler declarations (`sampler`, `sampler1D`, `sampler2D`, `sampler3D`, `samplerCUBE`, `samplerCube`) and `tex1D*` / `tex2D*` / `tex3D*` / `texCUBE*` sampling intrinsics. This retires the need for the external `sampler` preprocessing workaround discovered in Entry #394 with unmodified official Dear ImGui v1.91.9 `imgui_impl_dx11.cpp` shaders. Also hardened the HLSL preprocessor and added 7 targeted/fuzz tests including 2,640 deterministic fuzz cases validated pre-opt, post-opt, and double-opt with `validate_spirv`.

Only `crates/al-shader/**` and this devlog were modified (zero external crates added).

## Changes

1. **Legacy sampler types and `Texture1D` (`crates/al-shader/src/hlsl/ast.rs`, `parser.rs`, `lower.rs`, `intrinsics.rs`)**
   - Treated standalone `sampler` as an alias for `SamplerState` (`comparison: false`), enabling unmodified Dear ImGui `imgui_impl_dx11.cpp` shaders (`sampler sampler0; Texture2D texture0; texture0.Sample(sampler0, input.uv)`).
   - Added `LegacySamplerDim` (`D1`, `D2`, `D3`, `Cube`), `Ty::LegacySampler(LegacySamplerDim)`, and `Ty::Texture1D(Box<Ty>)` across the AST, parser, lowerer (`OP_DCL_RESOURCE` dim code `2` and `RDEF` dimension `2`), and `eval_method_call` (`Sample*`, `Load`, `GetDimensions`).
   - Lowered global `sampler1D`, `sampler2D`, `sampler3D`, `samplerCUBE`, and `samplerCube` declarations (single or array, with optional `register(s#)` or `register(t#)`) into paired texture + synthetic `SamplerState` resources tracked in `legacy_sampler_pairs`, with name disambiguation against user-declared resources and collision-free `t#`/`s#` slot allocation.
   - Marked paired synthetic samplers as reachable during `collect_used_resources`, fixing missing `dcl_sampler` declarations in SM5 output.
   - Added `resolve_sampler_by_expr` fallback so legacy samplers also work if passed directly to `Texture2D.Sample(legacy_samp, uv)`.
   - Implemented `eval_legacy_tex_sample` supporting `tex1D`, `tex2D`, `tex3D`, `texCUBE` (both 2-arg `OP_SAMPLE` and 4-arg `OP_SAMPLE_D`), `*lod` (`OP_SAMPLE_L`), `*bias` (`OP_SAMPLE_B`), and `*grad` (`OP_SAMPLE_D`), including helper-function resource aliasing, constant bounds checking (`X3504`), dynamic array indexing, and dimension/type mismatch diagnostics (`X3017`/`X3000`).
   - Verified `ShaderTarget::parse` accepts `vs_4_0`, `ps_4_0`, `vs_4_0_level_9_1`, `ps_4_0_level_9_1`, `vs_4_0_level_9_3`, and `ps_4_0_level_9_3`.

2. **HLSL preprocessor hardening (`crates/al-shader/src/hlsl/preproc.rs`)**
   - Updated `splice_lines` to remove the extra inserted space after `\` + newline so token-splitting line continuations (for example `fl\\\noat4` and `0x\\\n00`) splice cleanly per C/HLSL translation phase 2.
   - Fixed non-ASCII UTF-8 copying in `strip_comments_preserve_lines` and `expand_macros_inner`, and added single-quoted char literal tracking in comment stripping.
   - Updated directive keyword scanning to terminate on non-identifier characters so `#if(expr)` and `#elif(expr)` without intervening whitespace parse properly.
   - Added binary integer literal (`0b`/`0B`) parsing in `#if` / `#elif` constant expressions alongside existing hex literals, `defined(X)` / `!defined(X)`, arithmetic/bitwise/relational/shift operators, and ternary `?:`.
   - Wired `#line N ["file"]` to update diagnostic filename and line offset safely using saturating arithmetic without breaking physical line alignment.
   - Confirmed `#pragma pack_matrix(...)`, `#pragma warning(...)`, `##` token pasting (including empty/chained/dangling cases), and self-referential/mutually recursive macro guards terminate safely without panics.

3. **Tests & 2,640 deterministic fuzz cases (`crates/al-shader/tests/entry399_hlsl_legacy_sampler_tex2d_preproc_fuzz.rs`)**
   - Exact unmodified official Dear ImGui v1.91.9 DX11 vertex (`vs_4_0`) and pixel (`ps_4_0`) shaders.
   - Legacy target profiles (`vs_4_0*`, `ps_4_0*`, `vs_5_0`, `ps_5_0`, `vs_5_1`, `ps_5_1`).
   - All `sampler1D`/`2D`/`3D`/`CUBE`/`Cube` declarations and `tex*` variants with unique `t#`/`s#` slot checks.
   - Mixed modern/legacy resources, arrays (constant & dynamic indexing), helper-function parameter forwarding, synthetic-name disambiguation, and structured error checks for mismatched dimensions/non-legacy resources/OOB indexing.
   - Preprocessor tests covering `\` continuations, `##` token pasting, recursion guards, full `#if`/`#elif` integer constant expressions, `#pragma`, `#line` diagnostic tracking, and UTF-8 comments.
   - 2,640 deterministic fuzz cases across 4 families (660 each): legacy `sampler*`/`tex*`, preprocessor-hardened standalone `sampler` shaders, mixed ImGui/DX9 helper shaders, and adversarial/malformed inputs verified with `catch_unwind` (0 panics). All `Ok` outputs passed `validate_spirv` pre-opt, post-opt, double-opt, and idempotency checks.

## Verification

Toolchain: Windows GNU `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-shader`.

- `cargo fmt -p al-shader -- --check`: PASS
- `cargo clippy -p al-shader --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-shader`: PASS (`287` unit tests + `143` integration tests across 22 binaries, `0` failed, `0` ignored; `entry399_hlsl_legacy_sampler_tex2d_preproc_fuzz`: `7 passed`, `0 failed`, `22.94s`)
