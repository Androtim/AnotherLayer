# Entry #840: M13 Deep Security/Stability Hardening & 4x 1,000-Case Fuzz Harnesses for `al-bench` and `al-hle` CLI Tools

**Date:** 2026-12-24
**Branch:** `entry840-m13-harden-al-bench-and-hle-cli-tools-fuzz`
**Milestone:** M13 (deep security and stability hardening completing `al-bench` and `al-hle` CLI binaries `al-inspect` and `al-evdev-probe`, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

Hardening fixes landed across all 5 targeted modules:

1. **`crates/al-bench/src/lib.rs`:**
   - Extended `escape_json` to escape `\x7f` (DEL), `\u{2028}` (Line Separator), and `\u{2029}` (Paragraph Separator) as `\u007f`, `\u2028`, and `\u2029` while preserving full RFC 8259 round-trip fidelity.
   - Added `MAX_JSON_INPUT_BYTES` (16 MiB) input cap in `JsonParser::parse_value`, exposed `validate_json_syntax`, normalized `-0.0` in `BenchmarkReport::from_json` (`qpc_utc_drift_ms`), and added `std_dev_ms` and `stability_score` finiteness checks in `compute_frame_stats`.

2. **`crates/al-bench/src/abba.rs`:**
   - Rejected control-character-only strings in `AbbaConfig::validate` via `has_visible_content`.
   - Bounded initial `Vec::with_capacity` in `run_abba_benchmark` to `config.pairs_n.min(4096)` so early-failing callbacks do not pre-allocate 40 MB upfront.
   - Guarded `compute_welch_t` and `compute_paired_mean_ci95` against negative or non-finite standard deviations (`std <= 0.0 || !std.is_finite()`).

3. **`crates/al-bench/src/frame_pacer.rs`:**
   - Added bounded frametime history caps (`DEFAULT_MAX_HISTORY_SAMPLES = 65_536`, `MAX_HISTORY_SAMPLES_CAP = 1_000_000`) with `FramePacer::with_max_history`, `set_max_history_samples`, and `max_history_samples` so long-running sessions never grow memory unboundedly.
   - Replaced all 4 remaining raw `Instant - Instant` subtractions in `pace_frame` with `saturating_duration_since` to prevent monotonic clock underflow panics.
   - Scaled the modal stall filter threshold (`effective_modal_stall_threshold_ns`) to `MODAL_STALL_THRESHOLD_NS.max(period_ns.saturating_mul(4))` so 30/60/120 FPS keep the exact 250 ms threshold while low-FPS custom targets (`CustomFps(1..=3)`) do not discard normal frames.
   - Added deterministic public helpers `safe_monotonic_delta_ns`, `adapt_spin_margin_from_wake`, and `record_frame_delta_ns` for sleep-free edge-case and fuzz verification.

4. **`crates/al-hle/src/bin/al-inspect.rs`:**
   - Added a 512 MiB file size cap (`MAX_INSPECT_FILE_BYTES`) before reading input files and inside `inspect_pe_bytes`.
   - Hardened `parse_args_from` to reject empty/whitespace-only, flag-like (`-...`), NUL-containing, and duplicate `--json`, `--jsonl`, and `--orvia` output path arguments, plus invalid input paths.
   - Added `sanitize_display_text` and `sanitize_name_label` (stripping control characters and bounding display length to 256 chars) across `safe_name`, export names/aliases/forwarders, CodeView PDB basenames, resource names, delay-import DLLs/symbols, and unsupported import listings.
   - Switched `format_security_cookie` slice indexing to `off.checked_add(8)`, `append_delay_imports_report` symbol totals to `saturating_add`, and clamped `covered_ratio() * 100.0` to finite `0.0..=100.0`.

5. **`crates/al-hle/src/bin/al-evdev-probe.rs`:**
   - Hardened `parse_args` to require strictly ASCII digits for `--live` (rejecting signed strings like `"+5"`), capped durations at `MAX_LIVE_SECONDS` (86,400 seconds), and rejected `--device` paths containing control characters or NUL bytes.
   - Switched `Activity::observe` (`reports`) and `probe` (`events`) counters to `saturating_add`.

## New Regression & 4x 1,000-Case Fuzz Suite

- **`crates/al-bench/tests/entry840_bench_abba_framepacer_fuzz_hardening.rs` (6 tests, 3,000+ fuzz cases):**
  - `regression_abba_hardening_control_strings_zero_variance_and_large_n`
  - `regression_frame_pacer_history_caps_monotonic_delta_and_low_fps_stalls`
  - `regression_bench_json_escaping_del_line_sep_and_non_finite_safety`
  - `fuzz_1000_abba_stats_and_json_orvia_reporting` (1,000/1,000 ok)
  - `fuzz_1000_frame_pacer_pacing_jitter_hitch_and_timestamps` (1,000/1,000 ok)
  - `fuzz_1000_bench_telemetry_orvia_and_json_escaping` (1,000/1,000 ok)
- **`crates/al-hle/src/bin/al-inspect.rs` (`#[cfg(test)]`, 2 new tests, 1,000+ fuzz cases):**
  - `entry840_al_inspect_cli_and_control_char_sanitization_regressions`
  - `entry840_fuzz_1000_inspect_pe_bytes_and_cli_args` (1,000/1,000 ok)
- **`crates/al-hle/src/bin/al-evdev-probe.rs` (`#[cfg(test)]`, 1 new test):**
  - `entry840_evdev_probe_hardening_rejects_signed_huge_durations_control_paths_and_saturates`

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-bench --all-targets -j 4 -- -D warnings`: PASS.
  - `cargo clippy -p al-hle --bin al-inspect --bin al-evdev-probe -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-bench -j 4 -- --nocapture`: PASS (30/30 across unit + 7 integration test suites).
  - `cargo test -p al-hle --bin al-inspect --bin al-evdev-probe -j 4 -- --nocapture`: PASS (16/16 `al-evdev-probe`, 10/10 `al-inspect`).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-bench --all-targets -j 2 -- -D warnings`: PASS.
  - `cargo clippy -p al-hle --bin al-inspect --bin al-evdev-probe -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-bench -j 2 -- --nocapture`: PASS (30/30).
  - `cargo test -p al-hle --bin al-inspect --bin al-evdev-probe -j 2 -- --nocapture`: PASS (17/17 `al-evdev-probe`, 10/10 `al-inspect`).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-840`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-840`: PASS.
