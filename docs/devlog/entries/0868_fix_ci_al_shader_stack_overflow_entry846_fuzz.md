# Entry #868: Root-Cause Fix for `al-shader` Debug Stack Overflow in `entry846_fuzz_1000_dxil_spv_opt_validator` on GitHub CI (Windows & Linux)

**Date:** 2027-01-01
**Branch:** `entry868-fix-ci-al-shader-stack-overflow-entry846-fuzz`
**Milestone:** P0 CI Fix (Eliminate recursive debug stack overflow in `al-shader` SPIR-V dominator-tree passes and harden recursive DXIL helpers with tight 1 MiB stack regression tests)

## Root Cause

GitHub Actions CI (`windows-latest` with `STATUS_STACK_OVERFLOW` / `0xc00000fd` and `ubuntu-latest` with `SIGABRT: stack overflow`) failed on the same test in default debug mode (2 MiB Rust test thread stack):

```text
thread 'entry846_fuzz_1000_dxil_spv_opt_validator' has overflowed its stack
```

Reproducing on WSL under `gdb` with a constrained stack pinpointed the exact overflow site:

```text
#0  visit_dom () at crates/al-shader/src/spv_opt.rs:3924
#1..#36  visit_dom () at crates/al-shader/src/spv_opt.rs:5538
#37 al_shader::spv_opt::peephole_and_gvn_pass () at crates/al-shader/src/spv_opt.rs:5548
```

`visit_dom` inside `peephole_and_gvn_pass` was a 1,622-line recursive function traversing `cfg.dom_children[bi]`. In unoptimized debug builds, each recursive call frame reserved roughly 14 KiB of stack space for local temporaries across all match arms. A moderately deep dominator tree (or larger debug frame layout on newer Rust toolchains) overflowed a 1 MiB to 2 MiB worker thread stack.

## Summary of Fixes

1. **Iterative Dominator-Tree Passes in `crates/al-shader/src/spv_opt.rs`:**
   - Converted `peephole_and_gvn_pass::visit_dom` to an iterative heap worklist (`DomStep::Enter(usize)` / `DomStep::Exit(Vec<GvnKey>)`) calling a non-recursive `visit_dom_block` helper so the per-block stack frame is popped immediately before descending into dominated children, reducing stack depth from `O(dom_tree_depth)` to `O(1)` while preserving exact pre-order traversal and scoped `gvn_map` undo semantics.
   - Converted `mem2reg`'s recursive `rename_dfs` over `cfg.dom_children[bi]` to the same iterative `RenameStep::Enter(usize)` / `RenameStep::Exit(Vec<usize>)` worklist calling `rename_block`, eliminating stack growth on deep dominator chains during SSA renaming as well.
   - Verified `entry846_fuzz_1000_dxil_spv_opt_validator` drops from overflowing a 1 MiB stack to passing cleanly on a **256 KiB** stack on WSL (8x below the default 2 MiB CI thread stack).

2. **Recursive Helper Hardening in `crates/al-shader/src/dxil.rs`:**
   - Audited all self-recursive functions across `crates/al-shader/src/`.
   - Added explicit recursion depth limits (`64`) and active-set cycle guards (`BTreeSet<usize>`) to `materialize_spv_type` and `materialize_spv_const` so malformed or cyclic LLVM/DXIL type or aggregate-constant graphs can never recurse without bound.
   - Converted `resolve_ptr_val`'s recursive `LlvmConstant::ConstExprCast` traversal into an iterative bounded loop (`MAX_PTR_CAST_CHAIN = 64`).

3. **Dedicated Tight-Stack Regression Suite (`crates/al-shader/tests/entry868_al_shader_stack_safety_regression.rs`):**
   - `entry868_deep_dominator_chain_spv_opt_on_1mib_stack`: Builds a valid SPIR-V 1.5 shader with 320 chained non-constant selection diamonds (641 basic blocks, dominator tree height > 320) exercising both `mem2reg` and `peephole_and_gvn_pass`, and runs `validate_spirv` + `optimize_spirv_with_stats` fixed-point checks inside a `1 MiB` worker thread stack.
   - `entry868_entry846_corpus_and_fuzz_on_1mib_stack`: Lowers, optimizes, and validates all 12 `entry846` DXIL fixtures (including all 5 DXR 1.1 library exports) plus a deterministic DXIL and SPIR-V mutation sweep inside a `1 MiB` worker thread stack.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`, without `RUST_MIN_STACK`):**
  - `rustfmt --edition 2021 --check crates/al-shader/src/spv_opt.rs crates/al-shader/src/dxil.rs crates/al-shader/tests/entry868_al_shader_stack_safety_regression.rs`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-shader --test entry846_dxc_sm66_sm67_sparse_vrs_dxr_anyhit_fuzz --test entry852_dxc_sm66_wave_mat_deriv_dxr_fuzz --test entry860_dxc_sm66_mesh_dxr_lod_dualsrc_fuzz --test entry866_dxc_sm66_bindless_fp16_quad_atomics_fuzz --test entry868_al_shader_stack_safety_regression -j 3`: PASS (30/30).
- **WSL Linux (`rustc 1.100.1`, `/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, without `RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-shader --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-shader --lib` + `entry846`, `entry852`, `entry860`, `entry866`, `entry868`: PASS (295 unit tests + 30 integration tests = 325/325).
  - `RUST_MIN_STACK=262144` targeted run of `entry846_fuzz_1000_dxil_spv_opt_validator`: PASS (1/1 in 4.90s).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-868`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-868`: PASS.
