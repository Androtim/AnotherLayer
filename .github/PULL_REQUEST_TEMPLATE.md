## Summary

<!-- Describe what this PR changes and why. Reference any relevant public hardware/API specification if adding low-level behavior. -->

## Contributor Checklist

Please confirm every item before requesting review:

- [ ] **Original work & AI hygiene:** This contribution is 100% original work authored by me from public hardware and API specifications, with zero leaked code, zero copied third-party code, zero proprietary SDK headers, and zero unvetted single-prompt AI dumps.
- [ ] **French CPI Inbound CLA ([CONTRIBUTING.md](../CONTRIBUTING.md)):** I agree to the Inbound CLA in [CONTRIBUTING.md](../CONTRIBUTING.md), granting the Official Maintainers a worldwide, non-exclusive, irrevocable copyright and patent license—free of charge and for the full duration of copyright—to use, adapt, distribute, and relicense this contribution, and agreeing not to exercise moral rights to block ordinary software modification, refactoring, or technical maintenance under French CPI Art. L.121-7 (Arts. L.121-7, L.122-7 & L.131-3).
- [ ] **Zero prohibited material:** Contains zero third-party copyrighted binaries, assets, or shaders, zero encryption/signing keys, zero DRM or security bypasses, and zero GPL/LGPL/AGPL code or crates.
- [ ] **Local checks pass:** I ran the verification checks below locally and pasted the results:
  - `cargo run -p xtask -- policy`
  - `cargo run -p xtask -- devlog-check`
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo test --workspace`
- [ ] **Credits:** Handle/name to list in [CREDITS.md](../CREDITS.md): `@your-handle`

## Verification Output

```text
Paste the local test and check output here (or note which platform-specific checks need maintainer verification).
```
