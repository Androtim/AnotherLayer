## Summary

<!-- Describe what this PR changes and why. Reference any relevant public hardware/API specification if adding low-level behavior. -->

## Contributor Checklist

Please confirm every item before requesting review:

- [ ] **Original work from scratch:** This contribution is 100% original work written by me from public specifications, and I agree to the Lightweight Inbound CLA in [CONTRIBUTING.md](../CONTRIBUTING.md).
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
