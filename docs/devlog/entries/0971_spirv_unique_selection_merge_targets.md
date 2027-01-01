# Entry #971: Unique `OpSelectionMerge` and `OpLoopMerge` Targets in SPIR-V 1.5 Structured CFG

**Date:** 2027-01-02
**Branch:** `fix/entry971-spirv-unique-selection-merge`
**Milestone:** Generic SPIR-V 1.5 Structured Control Flow

## Summary

1. **Dominator-Guided Merge-Target Deduplication (`crates/al-shader/src/passes.rs`):**
   - SPIR-V 1.5 structured control flow requires every `OpSelectionMerge` and `OpLoopMerge` header within a function to declare a unique, header-dominated merge block (and never target the header block itself).
   - Previously, `structurize_cfg` computed each conditional branch's merge block independently using `find_nearest_common_reachable` (with `fallback_merge` for diverging branches). When nested `if` guards, `if / else-if / else` cascades, sibling branches, early epilogue exits, or loop guards and early breaks converged on the same target block `T`, multiple merge headers emitted `OpSelectionMerge` (or `OpLoopMerge`) pointing at the same label ID, triggering `OpSelectionMerge merge target %N is already targeted by another merge header in the same function`.
   - Added `deduplicate_merge_targets` and `insert_merge_trampoline` to `structurize_cfg` in `passes.rs`:
     - Computes CFG reachability and exact dominator sets (`compute_dominators`) over the function's basic blocks.
     - Detects any merge target referenced by multiple merge headers, any self-merge (`header == target`), or any reachable merge target not dominated by its header.
     - Processes unreachable and innermost (deepest dominator depth) headers first so the outermost dominating header can retain `T` directly.
     - For each conflicting header `H`, inserts a dedicated trampoline merge block `M` (`OpLabel M; OpBranch T`, or `OpReturn` when no edges in `H`'s construct reach `T` so diverging fallback merges do not inject bogus predecessors into `T`).
     - Redirects all CFG edges `B -> T` from blocks `B` dominated by `H` and reachable from `H` without passing through `T` to `B -> M`, preserving downstream loop backedges into `T`.
     - Splits `IrOp::Phi` instructions in `T` cleanly: redirected incoming pairs are moved into a new `OpPhi` in `M` (or folded directly when all redirected incoming values are identical) and replaced in `T` with `(M, v_m)`, keeping all `OpPhi` incoming block labels 100% consistent with CFG predecessors.

2. **Regression Tests (`crates/al-shader/src/lib.rs`, `crates/al-shader/src/passes.rs`, `crates/al-hle/src/d3d12_com_alr2_tests.rs`):**
   - Added `rdna2_nested_and_cascade_branches_emit_unique_selection_merge_targets` in `al-shader` covering nested SCC/VCC guards converging on a shared block with VGPR mutations (`OpPhi` splitting) and a multi-branch `if / else-if / else` cascade with an early epilogue branch.
   - Added `rdna2_while_loop_with_guard_and_early_break_has_unique_merge_targets` in `al-shader` covering an outer guard, a `while` loop (`OpLoopMerge`), and an inner early break all targeting the same exit block.
   - Added `structurize_cfg_deduplicates_sibling_and_diverging_fallback_merges` in `passes.rs` covering sibling branches sharing a Phi-bearing convergence block plus multiple diverging `Return` branches hitting `fallback_merge`.
   - Added `alr2_compute_shader_with_nested_shared_merge_branches_validates` in `al-hle` verifying full `ALR2` compute PSO creation and SPIR-V 1.5 validation for nested shared-merge branches under both null and explicit root signatures.

## Verification

- **Windows GNU (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --lib -j 3`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib alr2 -j 3`: PASS.
- **WSL Linux (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-hle --lib alr2 -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
