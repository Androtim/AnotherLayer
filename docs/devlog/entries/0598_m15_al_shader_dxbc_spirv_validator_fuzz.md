# Entry 0598: M15 `al-shader` DXBC Container/Chunk Parser & SPIR-V CFG/Decoration Validator Hardening + 3,000-Case Fuzzing

## Summary
Hardened the DXBC container/chunk parser (`crates/al-shader/src/dxbc.rs`) and the SPIR-V validator (`crates/al-shader/src/spirv.rs`) without touching `crates/al-shader/src/hlsl/` or adding any external crates, and added a `#![forbid(unsafe_code)]` regression and 3,000-case deterministic fuzz suite in `crates/al-shader/tests/entry598_dxbc_spirv_validator_fuzz.rs`.

## Changes
- **DXBC container & chunk parser (`crates/al-shader/src/dxbc.rs`):**
  - Switched `read_u16_le` and `read_u32_le` to checked end-offset arithmetic (`off.checked_add(2/4)`) so huge offsets return parse errors instead of overflowing.
  - Rejected duplicate singleton chunks (`ISGN`/`ISG1`, `OSGN`/`OSG5`/`OSG1`, `RDEF`, `SHEX`/`SHDR`, and `DXIL`) so malformed containers cannot silently overwrite earlier headers or programs.
  - Rejected `RDEF` constant-buffer and resource-binding tables whose offsets overlap the 28-byte `RDEF` header (`cb_offset < 28` / `rb_offset < 28`).
  - Tightened `DXIL` program header validation to require `declared_bytes >= 24`, `bc_start >= 24` (preventing bitcode from overlapping the 24-byte header), and `bc_end <= declared_bytes`.
- **SPIR-V validator (`crates/al-shader/src/spirv.rs`):**
  - Used checked addition (`idx.checked_add(wc)`) when advancing across SPIR-V instructions.
  - Rejected duplicate `OpDecorate DescriptorSet` and duplicate `OpDecorate Binding` decorations on the same target ID.
  - Added per-function CFG predecessor tracking across `OpBranch`, `OpBranchConditional`, and `OpSwitch` (including case labels resolved at `OpFunctionEnd`), and verified that every `OpPhi` incoming block label is an actual CFG predecessor of the block containing the `OpPhi`.
- **Regression & fuzz tests (`crates/al-shader/tests/entry598_dxbc_spirv_validator_fuzz.rs`, `crates/al-shader/tests/entry513_validator_ssa_phi_arith_conv_fuzz.rs`):**
  - Targeted unit tests for baseline DXBC parsing, duplicate singleton chunks, overlapping `RDEF` tables, malformed `DXIL` spans, `OpPhi` predecessor checks, `OpPhi` block ordering, unclosed/nested `OpFunction`, duplicate descriptor decorations, 64-bit `OpSwitch` alignment, and `OpLoopMerge` target rules.
  - Updated the synthetic entry-block `OpPhi` placement test in `entry513_validator_ssa_phi_arith_conv_fuzz.rs` to include a predecessor branch edge so strict CFG predecessor validation passes cleanly without exemptions.
  - 3,000-case deterministic adversarial fuzzing (1,500 mutated DXBC containers, SM5 bytecode payloads, and RDAT payloads + 1,500 mutated SPIR-V word streams) confirming zero panics.

## Verification
- WSL (`target-wsl-slot3`): `cargo fmt --all -- --check`, `cargo clippy -p al-shader --tests -j 2 -- -D warnings`, full `cargo test -p al-shader` (with `entry513` re-verified 5/5 after adding the predecessor branch), `entry598` 9/9 (0.02s), `xtask policy` (PASS, 1176 files scanned), and `xtask devlog-check` (PASS, 48 files validated).
- Windows (`target-cpu`, `1.98.1-x86_64-pc-windows-gnu`): `cargo test -p al-shader --lib --test entry598_dxbc_spirv_validator_fuzz --test entry513_validator_ssa_phi_arith_conv_fuzz` (293/293 lib, 9/9 `entry598`, 5/5 `entry513` passed). Note: `target-cpu` had a cached `xtask.exe` built from `D:\AnotherLayer-wt-599`, so `xtask policy` and `devlog-check` were run cleanly under WSL `target-wsl-slot3` for `D:\AnotherLayer-wt-598`.
