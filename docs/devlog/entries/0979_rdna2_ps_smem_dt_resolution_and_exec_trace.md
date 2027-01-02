# Entry #979: RDNA2 PS SMEM Descriptor-Table Resolution, Vulkan Exec Trace & Persistent-Map Buffer Upload

**Date:** 2027-01-02
**Branch:** `fix/entry979-smem-dt-alias-and-vk-exec-log`
**Milestone:** RDNA2 SMEM Descriptor-Table Binding Accuracy & D3D12-to-Vulkan Execution Diagnostics

## Root Cause

1. **Phantom `alr2_auto_b*` bindings from SMEM descriptor-table indirection (`crates/al-hle/src/d3d12_com.rs`, `crates/al-shader/src/ir.rs`):**
   When an `"ALR2"` shader had a parsed D3D12 root signature and loaded resource descriptors through SMEM indirection (for example, `S_LOAD_DWORDX4 s8+0x0 -> s12` followed by `S_BUFFER_LOAD_DWORDX4 s12+0x20 -> s8`, or `S_LOAD_DWORDX8 s8+0x20 -> s16` followed by `IMAGE_SAMPLE sr=s16, sp=s24`), `infer_missing_rdna2_bindings` scanned the raw ISA without tracking descriptor-table loads. It treated both the table-base SGPR (`s8`, slot 2) and temporary loaded descriptor SGPRs (`s12`, slot 3; `s16`, slot 4) as direct `srsrc / 4` bindings and injected unused `alr2_auto_b2`, `alr2_auto_b3`, and `alr2_auto_b4` placeholders (shifted to `102`, `103`, and `104` in PS) into `module.bindings` alongside the real root-signature and `alr2_dt_*` bindings (`127`, `128`). Those unused placeholders then fell through to `dummy_buf` / `dummy_tex` at draw time.

2. **Persistent-`Map()` `DEFAULT` buffer dirty-upload gap (`crates/al-hle/src/d3d12_com.rs`):**
   `d3d12_res_map_impl` set `dirty_from_cpu = true` once on `Map()`, and `collect_referenced_uploads` cleared `dirty_from_cpu = false` on the first `ExecuteCommandLists` submission. For buffers on `DEFAULT` heaps (`host_upload_capable == false`) that remained persistently mapped via `Map()` without calling `Unmap()`, subsequent frames' CPU writes were skipped by `collect_referenced_uploads`, leaving stale GPU buffer contents even when all descriptor bindings resolved live.

3. **Silent Vulkan execution / upload diagnostics (`crates/al-hle/src/d3d12_com.rs`):**
   `AL_LOG_ALR2_BINDINGS=1` logged per-PSO binding resolution but did not print `execute_recorded_lists` / `vk_exec.execute_batch_on_queue_slices` errors or summarize per-batch draw/dispatch counts and `UploadRangeTracker` byte uploads for `"ALR2"` draws.

## Fix

1. **SMEM descriptor-table tracking & unused placeholder pruning (`crates/al-shader/src/ir.rs`, `crates/al-hle/src/d3d12_com.rs`, `crates/al-shader/src/cache.rs`):**
   - Updated `infer_missing_rdna2_bindings` to track SMEM descriptor-table loads (`S_LOAD_DWORDX4`/`S_LOAD_DWORDX8` whose destination SGPR is later used as a descriptor, including `S_MOV_B32` copies) whenever root-signature bindings are present, skipping both table-base SGPRs and loaded descriptor SGPRs so phantom `alr2_auto_b*` bindings are never injected.
   - Extended `is_sgpr_used_as_descriptor_after` in `al-shader/src/ir.rs` to track `S_MOV_B32` descriptor copies, reused declared root-signature `Sampler` bindings before creating disambiguation samplers, and pruned any unused `alr2_auto_b*` bindings after IR lifting.
   - Bumped `DEFAULT_COMPILER_VERSION` in `crates/al-shader/src/cache.rs` to `-m14.243-rdna2-smem-dt-alias` so on-disk `.alsc` caches recompile automatically.

2. **Opt-in `AL_LOG_ALR2_BINDINGS=1` Vulkan execution & upload trace (`crates/al-hle/src/d3d12_com.rs`):**
   - Added `al_log_alr2_bindings_enabled()` and `logged_alr2_exec_batches` (quiet by default).
   - When `AL_LOG_ALR2_BINDINGS=1` is set, prints any `ExecuteCommandLists` or `vk_exec.execute_batch_on_queue_slices` `Err(...)` directly to `stderr`, and emits a concise 1-line `[AL_LOG_ALR2_EXEC]` summary per `"ALR2"` batch (up to 64 batches) reporting `ops`, `exec_cmds`, `draws`, `dispatches`, `alr2_psos`, and per-`rid` uploaded byte counts for `VB0`/`IB`/`CBV` resources.

3. **Persistent-`Map()` buffer tracking (`crates/al-hle/src/d3d12_com.rs`):**
   - Added `mapped_cpu_write_count` to `ResourceEntry`, incremented in `d3d12_res_map_impl` (for non-readback-only resources) and decremented in `d3d12_res_unmap_impl` (even when `pWrittenRange` is null).
   - Treated `mapped_cpu_write_count > 0` as upload-eligible in `collect_referenced_uploads` and `make_exec_resource_spec` so persistently-mapped buffers re-upload their referenced ranges on every submit until `Unmap()`.

4. **Unit & integration tests (`crates/al-shader/src/ir.rs`, `crates/al-hle/src/d3d12_com_alr2_tests.rs`):**
   - Added `ps_smem_dt_cbv_resolves_declared_binding_without_auto_placeholders` and `ps_smem_dt_image_sample_resolves_dt_fallback_without_auto_placeholders` in `al-shader`.
   - Added `entry979_ps_smem_dt_cbv_and_image_sample_resolve_live_without_synthetic_auto_fallbacks` and `entry979_persistent_mapped_default_buffer_uploads_dirty_writes_without_unmap` in `al-hle`.

## Verification

- **Windows GNU (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-shader --lib -j 3`: PASS (319 passed, 0 failed).
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib alr2 -j 3`: PASS (16 passed, 0 failed, including live Vulkan 1.4 readback).
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib d3d12_com -j 3`: PASS (69 passed, 0 failed).
- **WSL Linux (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS (319 passed, 0 failed).
  - `cargo test -p al-hle --lib alr2 -j 3`: PASS (16 passed, 0 failed).
  - `cargo run -p xtask -j 3 -- policy`: PASS (2433 files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS (48 files validated).
