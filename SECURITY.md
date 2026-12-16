# Security Policy

## Reporting a Security Bug or Accidental Upload

Please **do not** open a public GitHub issue for security vulnerabilities, credential leaks, or accidental uploads of copyrighted material.

Instead, report them privately using one of these channels:

1. **GitHub Security Advisories (recommended once public):** Open a private advisory at `https://github.com/Androtim/AnotherLayer/security/advisories/new`.
2. **Direct Security & Copyright-Takedown Contact:** Email `contact@anotherlayer.dev` directly for security disclosures, copyright/DMCA takedown requests, or urgent attribution/privacy requests.
3. **Direct Maintainer Contact:** Contact `@Androtim` directly via private maintainer channels if advisories are not yet enabled.

Please include:
- A clear description of the issue or affected file/commit.
- Reproduction steps or a minimal proof of concept (never attach copyrighted binaries or dumps).
- Any suggested fix, if you have one.

We aim to acknowledge private reports promptly and remove or patch confirmed issues before public disclosure.

---

## Zero-Tolerance Policy for Prohibited Content

AnotherLayer is built strictly from scratch using public hardware and API specifications. Contributions, issues, or attachments containing any of the following will be rejected and removed immediately:

- **Third-party copyrighted binaries or assets:** Proprietary executables, archives, textures, audio, or raw data dumps.
- **Modified or extracted shaders:** Proprietary shader binaries, patched shaders, or decompiled shader dumps.
- **Keys or secrets:** Signing, encryption, console, or platform secrets and private certificates.
- **DRM or security bypasses:** Code, patches, or instructions designed to circumvent DRM, anti-tamper, anti-cheat, licensing, or platform entitlement checks.
- **Copyleft or incompatible code:** Code copied from GPL, LGPL, AGPL, or other repositories incompatible with [LICENSE](./LICENSE) and [deny.toml](./deny.toml).

---

## Automated Enforcement

Every pull request and push runs automated checks via `xtask policy` and `cargo-deny` (`deny.toml`) to catch disallowed file extensions, oversized binary blobs, prohibited terms, and unapproved crate licenses before merge.
