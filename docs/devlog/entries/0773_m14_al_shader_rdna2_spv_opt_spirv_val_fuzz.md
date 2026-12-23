# Entry #773: M14 `al-shader` RDNA2 Lifter, `spv_opt` Optimizer & SPIR-V Validator Hardening + 3x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-24
**Branch:** `entry773-m14-al-shader-rdna2-spv-opt-spirv-val-fuzz`
**Milestone:** M14 (hardening RDNA2 ISA decode/lift, `spv_opt` SPIR-V optimizer, and `spirv.rs` validator with checked bounds, cycle guards, soundness fixes, 45-fixture DXC `spirv-val` cross-check, and 3x 1,000-case deterministic fuzz harnesses)

## Summary

1. **Audited and Hardened `spv_opt` (`crates/al-shader/src/spv_opt.rs`):**
   - **Malformed operand bounds panics:** `SpvInst::visit_used_ids_mut`, `SpvBlock::successors`, and `ModuleTables::build` previously indexed `ops[0..2]` directly on short/malformed `OpTypeBool`, `OpConstantComposite`, `OpVariable`, `OpLoad`, `OpStore`, `OpPhi`, `OpBranch`, `OpBranchConditional`, and `OpSwitch` instructions, causing out-of-bounds panics on adversarial streams. Added strict minimum operand-length checks across all type/constant/memory/control-flow opcodes so malformed inputs bail cleanly before optimization.
   - **Cyclic ID-remap infinite loops:** `replace_ids_in_function`, `rename_dfs`, `visit_dom`, `resolve_id_chain`, and `simplify_phis_and_typed_bitcasts` previously chased `HashMap<u32, u32>` remap chains without a cycle or step bound, hanging forever on cyclic `OpPhi` chains (`%10 = OpPhi %11; %11 = OpPhi %10`). Unified chain resolution with a strict step cap (`<= map.len()`), bounded trivial-Phi elimination rounds, and prevented inserting cycle-forming Phi remaps.
   - **`Aligned` memory operand literal corruption:** `OpLoad` and `OpStore` with the `Aligned` (`0x02`) memory operand carry a literal byte alignment word rather than an `<id>`. `visit_used_ids_mut` previously visited that literal word as an `<id>`, allowing `compact_module` ID renumbering to corrupt alignment literals. Fixed `visit_used_ids_mut` to skip the literal alignment word when `Aligned` is set.
   - **Header bound overflow, duplicate labels, missing terminators, and undefined-ID compaction safety:** Guarded `SpvModule::parse` against `bound == 0`, `bound >= 0xFFFF_0000` (preventing `next_id += 1` overflow), duplicate `OpLabel` IDs in a function, and basic blocks terminated by `OpLabel` / `OpFunction` / `OpFunctionEnd`. Guarded `CfgInfo::compute` against empty block lists and bounded `intersect`, `dominates`, and `dom_lca` loops. Skipped ID renumbering in `compact_module` when a malformed input references undefined IDs so newly compacted IDs never collide with unmapped IDs.

2. **Audited and Hardened `spirv.rs` Validator (`crates/al-shader/src/spirv.rs`):**
   - **Undefined `OpImageSparseTexelsResident` resident code:** Discovered by our 1,000-case `spv_opt` fuzz harness: `validate_spirv` previously checked `if let Some(&code_ty) = id_types.get(&code_id)` on `OpImageSparseTexelsResident`, silently accepting modules whose resident-code operand was an undefined ID. Changed it to reject undefined resident-code IDs explicitly.

3. **Audited and Hardened RDNA2 ISA Lifter (`crates/al-shader/src/ir.rs`):**
   - **Trailing conditional branch with no fallthrough block:** `SCbranchVccz`/`SCbranchVccnz`/`SCbranchScc0`/`SCbranchScc1` at the end of an instruction stream previously synthesized a dangling `BlockId` past the end of `ranges`. Now returns a clean parse error.
   - **Checked branch-target arithmetic & loop-block bounds:** Replaced signed/unsigned branch target casts in `resolve_branch_target` and leader discovery with `checked_add_signed`, guarded empty `exits` before `join_forward_edges`, and verified `hdr_idx <= latch_idx` before splitting `dowhile_loops`.
   - **Type coercion on buffer indices and `U64` WQM registers:** Buffer load/store/atomic address registers and bindless image indices now route through `resolve_operand_u32` (coercing `F32` to `U32` cleanly), and `resolve_operand_u32`/`resolve_operand_f32` fall back to typed zero constants instead of leaking `IrType::U64` (from `s_wqm_b64`) into 32-bit operations.

4. **3x 1,000-Case Deterministic Fuzz Harnesses + 45-Fixture DXC `spirv-val` Cross-Check (`crates/al-shader/tests/entry773_rdna2_spv_opt_spirv_val_fuzz_hardening.rs`):**
   - `fuzz_rdna2_decode_and_lift_1000_cases`: 1,000 deterministic mutated/adversarial RDNA2 streams through decode, lift, demerge, Wave32/Wave64 lowering, RayQuery lowering, CFG structurization, SPIR-V emission, and validation (`decoded_ok=916`, `lifted_ok=372`, `emitted_ok=92`, 0 panics).
   - `fuzz_spv_opt_1000_cases`: 1,000 deterministic mutated/adversarial SPIR-V streams through `optimize_spirv_with_stats`, proving zero panics, bounded execution, and preservation of `validate_spirv` validity on all valid inputs (`parsed=418`, `valid_in_preserved=77`).
   - `fuzz_spirv_validator_1000_cases`: 1,000 deterministic malformed/truncated/cyclic/mutated SPIR-V streams through `validate_spirv` (`accepted=91`, `rejected=909`, 0 panics).
   - `dxc_fixtures_spv_opt_spirv_val_cross_check`: Cross-checked all 45 real DXC fixtures from `entry750`, `entry756`, `entry761`, `entry765`, and `entry769` (90 SPIR-V modules: 45 raw + 45 post-`spv_opt`) against both internal `validate_spirv` and external Khronos `spirv-val.exe` (`SPIRV-Tools v2026.2-dev`) with 0 failures.
   - Added 5 targeted regression tests covering every bug fixed above.

## Verification

- **Formatting:** `cargo fmt --all -- --check`: PASS (Windows + WSL).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry773_rdna2_spv_opt_spirv_val_fuzz_hardening -j 2 -- --nocapture`: PASS (9/9, including 3x 1,000-case fuzz harnesses and 45/45 DXC raw+opt Khronos `spirv-val` checks).
  - `cargo test -p al-shader --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry761_dxc_wave_fp16_atomics_audit --test entry765_dxc_sm66_sm67_cfg_bindless_audit --test entry769_dxc_vrs_mesh_rayquery_double_fuzz -j 2`: PASS.
  - `cargo test -p al-shader --lib -j 2`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-773`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-773`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-shader --test entry773_rdna2_spv_opt_spirv_val_fuzz_hardening -j 2 -- --nocapture`: PASS.
  - `cargo test -p al-shader --test entry750_dxil_hs_ds_gs_ps_cs66_dxc --test entry761_dxc_wave_fp16_atomics_audit --test entry765_dxc_sm66_sm67_cfg_bindless_audit --test entry769_dxc_vrs_mesh_rayquery_double_fuzz -j 2`: PASS.
  - `cargo test -p al-shader --lib -j 2`: PASS.
