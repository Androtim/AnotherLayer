# Entry 0599: M14/M15 `al-rhi` Adaptive VRAM Pressure & Pipeline Cache Recovery

Date: 2026-12-22
Branch: `entry599-m14-rhi-adaptive-vram-and-cache-resilience` (base `aa95e2a`)

## Summary

Audited `al-rhi`'s closed-loop adaptive VRAM budget controller and on-disk Vulkan pipeline cache recovery paths, fixed two accounting bugs in `d3d12_vk_exec/cache.rs`, and added a dual-adapter integration test suite (`crates/al-rhi/tests/entry599_adaptive_vram_and_cache_resilience.rs`).

What changed:
1. **Bidirectional adaptive VRAM budget audit (`crates/al-rhi/src/lib.rs`, `allocator.rs`, `d3d12_vk_exec/mod.rs`):** Confirmed `AdaptiveVramController` and `GpuResourceAllocator::update_adaptive_budget` respond smoothly in both directions without hardcoded VRAM capacity cliffs. Under oversubscription, idle reuse caches and inline-UBO free chunk caps drop to zero on frame 1; once headroom returns, throttle glides smoothly back to `0.0`, `pressure_level` returns to `Nominal`, `reported_budget_clamp_ratio` returns to `1.0`, and standby/reuse caps recover fully. Invalid zero-budget snapshots are rejected without corrupting state, and stalled/regressed timestamps are tracked safely.
2. **Pipeline cache recovery fixes (`crates/al-rhi/src/d3d12_vk_exec/cache.rs`):**
   - `create_vk_pipeline_cache`: An `ALPC` file with a valid envelope/SHA-256 but an empty payload previously skipped loading while leaving `pipeline_cache_loaded_from_disk = true`. It now treats empty payloads as invalid, increments `corrupt_evictions`, resets loaded flags/bytes, removes the file, and falls back to a fresh empty Vulkan cache.
   - `import_vk_pipeline_cache_blobs`: `pipeline_cache_loaded_bytes` previously summed every blob whose header passed validation even if `vkCreatePipelineCache` rejected the blob body. It now accumulates only blobs that actually succeeded and were queued for `vkMergePipelineCaches`.
3. **Dual-adapter resilience test (`crates/al-rhi/tests/entry599_adaptive_vram_and_cache_resilience.rs`):**
   - Headless bidirectional adaptive budget & recovery across 4 GiB and 24 GiB budgets (scale invariance, emergency trim, timestamp stall/regression, smooth recovery).
   - Headless `ALPC` corruption fuzz (every truncation prefix `0..len`, single-bit flips across magic/version/header/payload/SHA-256, vendor/device/driver/UUID mismatches, bad Vulkan header versions/sizes) plus 4-thread concurrent atomic save stress with zero stray `.tmp` files.
   - Live GPU E2E recovery + 64-frame multi-resource alloc/upload/copy/readback/recycle soak cycling `Nominal -> Oversubscribed -> Nominal`, confirming data integrity on every frame, `0` leaked resources/slabs/bytes, valid `flush_pipeline_cache()`, and clean reload on a fresh executor.

## Strict File Disjointness

Only touched:
- `crates/al-rhi/src/d3d12_vk_exec/cache.rs`
- `crates/al-rhi/tests/entry599_adaptive_vram_and_cache_resilience.rs`
- `docs/devlog/entries/0599_m14_rhi_adaptive_vram_and_cache_resilience.md`

Did not touch `wsi_presenter.rs`, `window*`, `keyboard*`, `crates/al-hle/`, `crates/al-runtime/`, `crates/al-shader/`, `crates/al-loader/`, `Cargo.toml`, or `Cargo.lock`.

## Verification Results

- **Windows RTX 4060 Ti** (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, toolchain `1.98.1-x86_64-pc-windows-gnu`, `nvidia-smi` confirmed idle at `1234 / 8188 MiB`, `0 %`):
  - `cargo test -p al-rhi --test entry599_adaptive_vram_and_cache_resilience`: **3 passed; 0 failed** (1.45s).
  - `cargo test -p al-rhi --lib -q`: **302 passed; 0 failed** (57.24s).
- **WSL Mesa Lavapipe** (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry599_adaptive_vram_and_cache_resilience`: **3 passed; 0 failed** (0.31s).
  - `cargo test -p al-rhi --lib -q`: **356 passed; 0 failed; 1 ignored** (6.26s).
- **Policy & Devlog** (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`):
  - Run `xtask policy` and `xtask devlog-check` prior to commit (verified clean below).
