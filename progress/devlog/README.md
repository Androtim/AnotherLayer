# ReXS Daily Devlog & Progress Schema

This directory stores structured daily engineering logs (`YYYY-MM-DD.json`) rendered by the local Progress Tracker preview (`site/`) and validated by CI (`cargo run -p xtask -- devlog-check`).

## Branding Rule (`ReXS` -> `XBuild`)

- **ReXS** is the working/engineering codename during early milestones (`M0`–`M5`).
- At working beta (`M6`), the project transitions to **XBuild**, with beta releases named **Build 1**, **Build 2**, etc. (so the first public beta is **XBuild Build 1**).
- All UI titles, headings, and status labels read from [`../config.json`](../config.json) (`display_name`, `release_name`, `first_beta_release`), making the cutover a single-field config change.

## Adding a New Day Entry

1. Copy the template below into `progress/devlog/YYYY-MM-DD.json`.
2. Add the entry metadata to `progress/devlog/index.json` (newest first or chronological; the UI sorts descending by `date`).
3. Update `progress/milestones.json` and `progress/config.json` if milestone gates or current stage changed.
4. Validate locally before committing:
   ```powershell
   $env:CARGO_TARGET_DIR = "D:\ReXS\target"
   cargo run -p xtask -- policy
   cargo run -p xtask -- devlog-check
   ```

## Original-Work & Honesty Rules

- Never include proprietary title names, banned origin strings, shader-override paths, or secrets/tokens (`xtask policy` enforces this).
- Label every non-hardware simulation as `Synthetic Harness (M0/M1)` (`source: "synthetic_unit_harness"`).
- Never extrapolate or fabricate real hardware FPS/VRAM numbers; unmeasured hardware metrics must stay `Not yet measured`.

## Daily Entry Template (`YYYY-MM-DD.json`)

```json
{
  "schema_version": 1,
  "date": "YYYY-MM-DD",
  "title": "Day N: Concise summary of today's focus",
  "stage": "M1",
  "brand": "ReXS",
  "summary": "Factual 1-2 sentence summary of shipped work and verified results.",
  "subsystems": ["Core", "Loader", "RHI", "Bench", "Infra", "Research"],
  "commits": [
    {
      "sha": "0000000",
      "message": "commit subject"
    }
  ],
  "shipped": [
    {
      "subsystem": "Loader",
      "title": "Short item title",
      "detail": "Factual description of implementation and test coverage.",
      "artifact": "crates/rexs-loader/src/lib.rs"
    }
  ],
  "verified": [
    {
      "command": "cargo test --workspace",
      "result": "PASS (N tests passed)"
    }
  ],
  "open_blockers": [
    "Concrete remaining blocker or unmeasured hardware dependency."
  ],
  "next_day_focus": [
    "Next concrete milestone gate or test target."
  ]
}
```
