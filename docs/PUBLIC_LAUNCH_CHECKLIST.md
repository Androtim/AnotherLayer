# Public Launch Security Checklist

This checklist tracks what is already locked down on `Androtim/AnotherLayer` (**AnotherLayer**; first public beta **`AnotherLayer Build 1`**, followed by `Build 2`, `Build 3`, ...) while **PRIVATE**, and the final switches to flip the moment the repository is ready to become **PUBLIC**.

---

## 1. Already Active (Verified on Private `Androtim/AnotherLayer`)

- **Repository Ownership (`.github/CODEOWNERS`):**
  - Default owner `* @Androtim`, with explicit protection on `/LICENSE`, `/CONTRIBUTING.md`, `/CREDITS.md`, `/SECURITY.md`, `/CHARTER.md`, `/deny.toml`, `/xtask/`, and `/.github/`.
- **Contribution & Security Governance:**
  - `SECURITY.md` defines private reporting channels and a zero-tolerance ban on third-party copyrighted binaries/assets, modified shaders, keys/secrets, DRM or security bypasses, and copyleft code.
  - `CONTRIBUTING.md` establishes original-work rules, specification citation requirements (`// Spec:`), the Lightweight Inbound CLA, PR verification rules, and mandatory contributor attribution.
  - `.github/PULL_REQUEST_TEMPLATE.md` requires every contributor to confirm original work, zero prohibited files, local check outputs, and attribution handle.
  - `.github/ISSUE_TEMPLATE/` (`bug_report.md`, `feature_request.md`, `config.yml`) disables blank issues and routes security or takedown reports privately.
- **Automated Policy & License Gates:**
  - `xtask policy` blocks disallowed extensions, binary blobs over 1 MB, banned tokens, and GPL/AGPL crates.
  - `xtask devlog-check` validates progress and telemetry schemas.
  - `cargo-deny` (`deny.toml`) enforces permissive crate licenses and crates.io-only sources.
- **Least-Privilege GitHub Actions:**
  - Default workflow `GITHUB_TOKEN` permissions on `Androtim/AnotherLayer` are set to `read` (`can_approve_pull_request_reviews: false`) via `PUT /repos/Androtim/AnotherLayer/actions/permissions/workflow`.
  - `.github/workflows/ci.yml` pins top-level `permissions: contents: read` and `concurrency` (`ci-${{ github.ref }}`, `cancel-in-progress: true`).
  - `.github/workflows/backup-mirror.yml` triggers only on `push` (`main` / tags) and `workflow_dispatch` (never `pull_request`), pins `permissions: contents: read`, masks remote URLs in logs, and reads the offsite private backup target from encrypted secrets (`BACKUP_MIRROR_URL` or `GITLAB_MIRROR_TOKEN` + `GITLAB_MIRROR_REPO`) so external PRs can never access backup credentials.

---

## 2. Final Launch Toggles (Run Immediately When Going Public)

Several GitHub security controls return HTTP `403`, `422`, or `404` on a free-tier private repository and unlock as soon as `Androtim/AnotherLayer` is switched to public:

### Step 1: Finalize `LICENSE` (Done — Version 1.0)
- `LICENSE` has been finalized to **Version 1.0** (draft review notice removed).

### Step 2: Flip Repository Visibility to Public (When Ready)
- Change visibility in GitHub **Settings -> General -> Danger Zone**, or run:
  ```bash
  gh repo edit Androtim/AnotherLayer --visibility public
  ```

### Step 3: Enable Branch Protection on `main`
Branch protection returned `HTTP 403` while private on the free plan. Run this immediately after flipping public to require `@Androtim`'s code-owner review, passing CI checks (`windows-latest`, `ubuntu-latest`, `cargo-deny`), up-to-date branches, resolved conversations, and zero force-pushes or branch deletions:

**Bash / Git Bash:**
```bash
gh api -X PUT repos/Androtim/AnotherLayer/branches/main/protection \
  -H "Accept: application/vnd.github+json" \
  --input - <<'EOF'
{
  "required_status_checks": {
    "strict": true,
    "contexts": ["windows-latest", "ubuntu-latest", "cargo-deny"]
  },
  "enforce_admins": true,
  "required_pull_request_reviews": {
    "dismiss_stale_reviews": true,
    "require_code_owner_reviews": true,
    "required_approving_review_count": 1,
    "require_last_push_approval": true
  },
  "restrictions": null,
  "required_conversation_resolution": true,
  "allow_force_pushes": false,
  "allow_deletions": false
}
EOF
```

**PowerShell one-liner:**
```powershell
@'
{"required_status_checks":{"strict":true,"contexts":["windows-latest","ubuntu-latest","cargo-deny"]},"enforce_admins":true,"required_pull_request_reviews":{"dismiss_stale_reviews":true,"require_code_owner_reviews":true,"required_approving_review_count":1,"require_last_push_approval":true},"restrictions":null,"required_conversation_resolution":true,"allow_force_pushes":false,"allow_deletions":false}
'@ | gh api -X PUT repos/Androtim/AnotherLayer/branches/main/protection -H "Accept: application/vnd.github+json" --input -
```

### Step 4: Require Approval for All Outside Collaborators in GitHub Actions
Fork PR workflow approval returned `HTTP 422 ("Fork PR approval is not allowed for private repositories.")` while private. Enable it immediately once public so no external contributor's PR can execute CI runners without maintainer approval:

- **API:**
  ```bash
  gh api -X PUT repos/Androtim/AnotherLayer/actions/permissions/fork-pr-contributor-approval -f approval_policy=all_external_contributors
  ```
- **Or GitHub UI:** **Settings -> Actions -> General -> Fork pull request workflows from outside collaborators -> Require approval for all outside collaborators**.

### Step 5: Enable Private Vulnerability Reporting & Dependabot Alerts
```bash
gh api -X PUT repos/Androtim/AnotherLayer/private-vulnerability-reporting
gh api -X PUT repos/Androtim/AnotherLayer/vulnerability-alerts
gh api -X PUT repos/Androtim/AnotherLayer/automated-security-fixes
```
