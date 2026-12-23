# Entry #693: M13 Hardening for DirectComposition COM and Virtual Memory Manager

## Summary

Audited and hardened the built-from-scratch DirectComposition COM module (`crates/al-hle/src/dcomp_com.rs`) and Guest Virtual Memory Manager (`crates/al-hle/src/vmem.rs`) for M13 and M15 Windows desktop and interactive application compatibility.

### DirectComposition COM (`crates/al-hle/src/dcomp_com.rs`)

- **Visual tree integrity in `AddVisual` and `RemoveVisual`:**
  - Added cross-device ownership checks (`Arc::ptr_eq`) in `target_set_root_impl`, `vis_add_visual_impl`, and `vis_remove_visual_impl` so objects from another composition device are rejected with `E_INVALIDARG`.
  - Added self-parenting (`*cid == *id`), duplicate-child, already-parented-child, and ancestor-cycle detection (`is_descendant_or_self`) in `vis_add_visual_impl`, returning `E_INVALIDARG` instead of corrupting the visual tree.
  - Updated missing `reference_visual` handling in `vis_add_visual_impl` to return `E_INVALIDARG` instead of silently appending, while keeping `insert_above` ordering exact.
  - Updated `vis_remove_visual_impl` to return `E_INVALIDARG` when the requested visual is not a direct child.
- **Visual properties and pointer validation:**
  - Added `transform_2d` (`[f32; 6]`) and `clip_rect` (`Option<[f32; 4]>`) fields to `DcompVisualState` and wired `vis_set_transform_matrix_impl` and `vis_set_clip_rect_impl` into `VTBL_DCOMP_VISUAL3` slots 8 and 14 with `E_POINTER` validation and finite-value checks.
  - Rejected non-finite floats (`NaN` / infinity) in `SetOffsetX`, `SetOffsetY`, `SetOffsetZ`, and `SetOpacity`, and returned `E_INVALIDARG` when a target visual ID is missing across setters.
  - Rejected `hwnd == 0` in `CreateTargetForHwnd` with `E_INVALIDARG`.
- **COM lifetime and arithmetic safety:**
  - Replaced plain `fetch_add` on COM reference counts with a `compare_exchange_weak` `saturating_add_ref` helper to prevent `u32` wraparound (and avoid deprecated `fetch_update` warnings on newer Rust toolchains).
  - Cleared `DcompComObject::magic` immediately before dropping in `release_impl` to guard against stale-pointer reuse or double-free.
  - Used `checked_add` for `next_id` and `saturating_add` for `commit_count`.
- **New unit and fuzz tests:**
  - `dcomp_tree_cycles_duplicates_ordering_cross_device_and_props`: verifies null `hwnd` rejection, cross-device rejection, self-parent and ancestor-cycle rejection, duplicate-child and re-parent rejection, `insert_above` + `reference_visual` ordering, missing reference errors, `RemoveVisual` errors, finite float and matrix/clip pointer validation, atomic `Commit` batching, and zero leaked `Arc` state after release.
  - `dcomp_fuzz_1000_visual_tree_and_com_no_panics_no_leaks`: deterministic 1,000-iteration fuzz harness exercising visual tree mutation, ordering, `Commit`, property updates, and `QueryInterface`, asserting a single-parent acyclic tree, zero panics, and zero leaked COM state.

### Virtual Memory Manager (`crates/al-hle/src/vmem.rs`)

- **Strict overflow checking:**
  - Replaced `saturating_add` with `checked_add` in `virtual_protect`, `virtual_alloc2_locked` (`MEM_COMMIT` path), `virtual_free_locked` (`MEM_DECOMMIT`), `map_view_of_file3`, `insert_coalesced_range`, and mapped-view bounds checks in `read_guest_bytes_fault_aware` and `write_guest_bytes_fault_aware`.
- **Flag and placeholder validation:**
  - Rejected `MEM_RELEASE` and `MEM_DECOMMIT` flags inside `VirtualAlloc`'s `alloc_type`.
  - Rejected `VirtualFree(MEM_DECOMMIT)` on unreplaced placeholder regions.
- **New unit and fuzz tests:**
  - `vmem_overflow_zero_unaligned_guard_and_query_span_hardening`: covers zero-size allocations, invalid flags, `PAGE_NOACCESS | PAGE_GUARD`, `addr + size` overflow across alloc/protect/decommit, contiguous `VirtualQuery` spans over mixed reserved/committed/read-only pages, one-shot `PAGE_GUARD` faults, idempotent decommit, unaligned and double release rejection, and placeholder decommit rejection.
  - `vmem_fuzz_1000_alloc_protect_query_decommit_release_no_leaks`: deterministic 1,000-iteration fuzz harness covering reserve, commit, protect, `W^X` RWX rejection probes, query, decommit, and release, asserting zero panics, zero overlapping regions, and zero leaked regions.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib dcomp -- --nocapture`: 21 passed, 0 failed (0.08s).
  - `cargo test -p al-hle --lib vmem -- --nocapture`: 10 passed, 0 failed (0.42s).
  - `cargo test -p al-hle --lib -q`: 1138 passed, 0 failed, 1 ignored (13.41s).
- **Policy and devlog checks:** run via `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check` inside `/mnt/d/AnotherLayer-wt-693`.
