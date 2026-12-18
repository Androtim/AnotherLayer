# Contributing to AnotherLayer

Thank you for your interest in contributing to **AnotherLayer** (launching public beta releases as **`AnotherLayer Build 1`**, **`Build 2`**, etc.). Every contribution is governed by strict original-work rules, automated policy checks, inbound licensing, mandatory test verification, and contributor attribution.

---

## 1. Original-Work & Specification Rules (Mandatory)

AnotherLayer is a **100% from-scratch codebase built solely from public specifications**.

1. **Zero Copied Code or Tables:** You may NOT copy, adapt, translate, or derive any source code, shader patches, binary constant tables, lookup tables, or reverse-engineered decompilations from any existing emulator, third-party compatibility layer, or proprietary SDK.
2. **Authoritative Inputs Only:** Implementations must derive strictly from:
   - Public hardware and API specifications (Khronos Vulkan 1.3/1.4 & SPIR-V specifications, Microsoft Win64 PE/COFF & DirectX-Specs, AMD RDNA2/RDNA3/RDNA4 ISA manuals); and
   - Clean black-box interface observations documented in neutral `specs/` notes.
3. **Specification Reference Comments (`// Spec:`):** Every ISA opcode table, ABI structure, PE constant, or graphics extension constant must include an adjacent `// Spec: <Official Vendor URL or specs/<id>>` comment.
4. **Automated Policy Gate:** Every PR must pass `cargo run -p xtask -- policy`, `cargo deny check licenses`, `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`.
5. **Human and AI-Assisted Contributions:** Both hand-written and AI-assisted pull requests are welcome, as long as you understand every line you submit, follow the original-work rules in `CHARTER.md` (zero copied third-party compatibility code and zero GPL/LGPL/EUPL code), and run the required build and test checks on your machine before opening the PR.

---

## 2. Contributor License Agreement (Lightweight Inbound CLA)

By submitting a Pull Request, patch, or commit ("Contribution") to AnotherLayer (`Androtim/AnotherLayer`), you certify and agree that:

1. **Original-Work Warranty:** Your Contribution is 100% original work created from scratch by you (or you hold all necessary rights to submit it), with zero contamination from external compatibility layers, copyleft repositories, or proprietary third-party binaries, assets, shaders, or SDK headers.
2. **Inbound Grant to Maintainers (French CPI Arts. L.121-7, L.122-7 & L.131-3):** You grant the Official Maintainers (listed in [CREDITS.md](./CREDITS.md)) a worldwide, non-exclusive, irrevocable copyright and patent license—free of charge and for the full duration of copyright—to use, reproduce, adapt, modify, distribute, and relicense your Contribution in official AnotherLayer source and compiled binary releases, and you agree not to exercise moral rights to block ordinary software modification, refactoring, or reformatting required for technical maintenance.
3. **Mandatory Attribution:** In return, Maintainers commit to crediting every merged contributor in [CREDITS.md](./CREDITS.md) and applicable release notes.

---

## 3. PR Test Verification Policy

- **Author Verification First:** Before a PR is merged, contributors are expected to run the targeted unit, integration, or hardware benchmark checks relevant to their change and report the observed command output in the PR description.
- **Maintainer Verification Fallback:** If a contributor cannot run hardware-specific tests (e.g., Windows/Linux cross-platform builds or specific GPU architectures), Maintainers will run the required verification suite before merging.
- **Single-Variable Discipline:** Keep PRs focused and small (target `<= 500` net new Rust LOC excluding synthetic test fixtures). Do not bundle unrelated subsystems into one PR.

---

## 4. Contributor Credit Policy

Every contributor whose work improves AnotherLayer is credited in [CREDITS.md](./CREDITS.md) and release notes — never skipped or deferred:
- PR authors (with subsystem attribution);
- UX/architecture reviewers whose suggestions are adopted;
- Hardware/QA testers who supply decisive reproductions, logs, or benchmark runs;
- Public specification references used for from-scratch implementation.
