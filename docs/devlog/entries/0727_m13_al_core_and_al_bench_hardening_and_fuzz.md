# Entry 0727: M13 Harden `crates/al-core/` and `crates/al-bench/` + 2x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry727-m13-al-core-and-al-bench-hardening-and-fuzz`
**Milestone:** M13 (core telemetry, plugin manifest, and benchmark statistics hardening)

## Summary

Audited all modules under `crates/al-core/src/` (`lib.rs`, `hash.rs`, `crash_report.rs`, `plugin_abi.rs`, `plugins.rs`, `telemetry.rs`) and `crates/al-bench/src/` (`lib.rs`, `abba.rs`, `frame_pacer.rs`). Tightened integer overflow guards, bounded file reads and JSON pre-allocations, aligned Windows reparse-point checks and case-insensitive host-path redaction across telemetry and crash reports, guarded JSON parsing and percentile math against edge cases, added strict numeric validation for `OrviaKnowledge` metric values, and switched `FramePacer` timing counters to checked and saturating math. Added targeted regression tests and two deterministic 1,000-case `SplitMix64` fuzz suites in `crates/al-core/tests/entry727_al_core_fuzz.rs` and `crates/al-bench/tests/entry727_al_bench_fuzz.rs` with zero external crates.

## Key Hardening Fixes

### `crates/al-core/`
- `crates/al-core/src/hash.rs`: switched `Vec::with_capacity` padding calculation in `sha256` to `saturating_add(72)`.
- `crates/al-core/src/crash_report.rs`: normalized `-0.0` pressure to `+0.0` on `CrashDiagnosticBundle`, trimmed whitespace inside quoted labels in `sanitize_path_or_label`, and redacted colon-prefixed host paths (such as `error:D:\Private\Vault\mod.dll` and `file:/opt/private/lib.so`) without splitting Windows drive letters or URI schemes.
- `crates/al-core/src/plugin_abi.rs`: matched `plugins.rs` by rejecting Windows reparse points (`FILE_ATTRIBUTE_REPARSE_POINT`) in `PluginManifest::from_file`, capped manifest reads with `File::take(MAX_PLUGIN_MANIFEST_BYTES + 1)` so a growing file cannot force unbounded allocation, checked `parse_string` escape advancement with `checked_add` while rejecting unescaped control bytes after `\`, and avoided cloning keys in `JsonParser::parse_object`.
- `crates/al-core/src/plugins.rs`: changed `strip_windows_verbatim_prefix` to use `Path::to_str()` instead of lossy conversion and verify the drive separator byte (`\` or `/`).
- `crates/al-core/src/telemetry.rs`: capped `FlightRecorder::to_jsonl` pre-allocation with `saturating_mul(192).min(16 * 1024 * 1024)`, used `checked_add` for combined `dll!symbol` key length in `record_hle_call`, sanitized `record_va_fault` reasons before storing them in event fields, guarded `exact_rank_ceil` against `n == 0` or `den == 0`, and switched `sanitize_message` and `sanitize_identifier_cow` to case-insensitive host-path marker checks (`file://`, `/users/`, `\users\`, `/home/`, `\home\`, `appdata`).

### `crates/al-bench/`
- `crates/al-bench/src/lib.rs`: added non-finite and `<= 0.0` guards on `mean_frame_ms`, `mean_fps`, `one_percent_low_fps`, and `point_one_percent_low_fps` in `compute_frame_stats`, guarded `exact_rank_ceil` and `percentile_nearest_rank_ratio` against `n == 0` or `den == 0`, validated that each `OrviaKnowledge` metric `value` is either `null` or a finite JSON number, used `saturating_add(1)` for `JsonParser` node counting, and removed an unnecessary key clone in `JsonParser::parse_object`.
- `crates/al-bench/src/frame_pacer.rs`: used `checked_add` for deadline and stall-cap `Instant` arithmetic and `saturating_add(1)` for `frame_index` and `overshoot_frames`.
- `crates/al-bench/src/abba.rs`: added an empty-slice guard at the top of `compute_group_stats`.

## New Tests
- `crates/al-core/tests/entry727_al_core_fuzz.rs`:
  - `entry727_core_targeted_edge_fixes`: covers quoted whitespace labels, colon-prefixed host-path redaction, `-0.0` pressure normalization, case-insensitive `record_va_fault` redaction, malformed `plugin.json` escapes and duplicates, oversized manifest rejection, and long HLE symbol keys.
  - `entry727_core_deterministic_1000_fuzz_cases`: 1,000 deterministic `SplitMix64` cases across sanitizers, `sha256`/`sha256_hex`, `PluginManifest::parse_str`, `FlightRecorder` events and JSON/JSONL/`OrviaKnowledge` exports, and `CrashDiagnosticBundle::to_json` with zero panics and bounded output.
- `crates/al-bench/tests/entry727_al_bench_fuzz.rs`:
  - `entry727_bench_targeted_edge_fixes`: verifies `f64::MAX` JSON round-tripping (`~5.56e-306` FPS stays finite and positive), rejects empty/zero/negative/`NaN`/`±Inf`/subnormal samples, validates single-sample round-trips, rejects non-numeric metric values in `assert_valid_orvia_knowledge_json`, and checks `FramePacer` empty stats plus `CustomFps(0)` and `CustomFps(u32::MAX)`.
  - `entry727_bench_deterministic_1000_fuzz_cases`: 1,000 deterministic `SplitMix64` cases spanning empty, single, small, and mixed adversarial sample distributions (`NaN`, `±Inf`, `0.0`, `-0.0`, subnormals, `f64::MAX`) across `exact_median_and_quartiles`, `compute_frame_stats`, `BenchmarkReport` JSON round-trips, and `evaluate_abba_pairs` JSON/`OrviaKnowledge` exports with zero panics.

## Files Changed
- `crates/al-core/src/hash.rs`
- `crates/al-core/src/crash_report.rs`
- `crates/al-core/src/plugin_abi.rs`
- `crates/al-core/src/plugins.rs`
- `crates/al-core/src/telemetry.rs`
- `crates/al-core/tests/entry727_al_core_fuzz.rs`
- `crates/al-bench/src/lib.rs`
- `crates/al-bench/src/frame_pacer.rs`
- `crates/al-bench/src/abba.rs`
- `crates/al-bench/tests/entry727_al_bench_fuzz.rs`
- `docs/devlog/entries/0727_m13_al_core_and_al_bench_hardening_and_fuzz.md`

## Verification
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-core -p al-bench --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-core -p al-bench -j 2`: 57 passed, 0 failed (`al-core`: 25 unit + 8 integration; `al-bench`: 14 unit + 10 integration).
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-727`: PASS (1366 files scanned).
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-727`: PASS (48 progress/trace files validated).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-core -p al-bench --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-core -p al-bench -j 2`: 57 passed, 0 failed (`al-core`: 25 unit + 8 integration; `al-bench`: 14 unit + 10 integration).
  - `cargo run -p xtask -- policy --root /mnt/d/AnotherLayer-wt-727`: PASS (1366 files scanned).
  - `cargo run -p xtask -- devlog-check --root /mnt/d/AnotherLayer-wt-727`: PASS (48 progress/trace files validated).
