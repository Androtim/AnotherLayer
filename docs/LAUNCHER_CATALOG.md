# AnotherLayer Launcher Remote Catalog (`site/launcher/catalog.json`)

The desktop launcher ([`AnotherLayer-Launcher`](https://github.com/Androtim/AnotherLayer-Launcher)) reads `https://anotherlayer.dev/launcher/catalog.json` to check the latest versions, display optional announcements, and list official opt-in plugins without requiring a launcher update.

## Delivery & Caching

- Source file: `site/launcher/catalog.json` (copied automatically to `dist-site/launcher/catalog.json` by `xtask build-site`).
- Served with `Access-Control-Allow-Origin: *` and `Cache-Control: public, max-age=300` via `site/_headers`, so changes go live within 5 minutes of publishing.
- Always keep `schema_version` at `1` for backward compatibility, and update `updated_at` (ISO 8601 UTC) whenever editing.

## Sections

### `latest`

Tracks the newest published versions for:

- `core`: AnotherLayer runtime release (`version`, `tag`, `release_url`, `notes`)
- `launcher`: Companion desktop launcher release (`version`, `tag`, `release_url`, `notes`)
- `layerbench`: Conformance and stress suite release (`version`, `tag`, `release_url`)

### `banners`

Controls lightweight notices inside the launcher UI. Each banner entry supports:

| Field | Type | Notes |
| :--- | :--- | :--- |
| `id` | string | Unique stable ID used to remember dismissed banners locally. Change the ID when posting a new announcement. |
| `enabled` | boolean | Set `false` to hide a banner without removing it. |
| `severity` | string | Visual tone: `"info"`, `"success"`, `"warning"`, or `"urgent"`. |
| `title` | string | Short headline (keep it under ~50 characters). |
| `message` | string | One or two plain-English sentences. |
| `cta_label` / `cta_url` | string or `null` | Optional action button label and HTTPS destination. |
| `dismissible` | boolean | Whether users can close the banner. |
| `min_launcher_version` | string or `null` | Show only on this launcher version or newer. |
| `max_launcher_version` | string or `null` | Show only on this launcher version or older. |
| `expires_at` | ISO 8601 string or `null` | Automatic cutoff time after which the launcher hides the banner. |

### `official_plugins`

Lists official opt-in C-ABI plugins (disabled by default in AnotherLayer). When a plugin ships, switch `status` from `"coming_soon"` to `"available"` and fill in `version`, `download_url`, and its lowercase hex `sha256` checksum so the launcher can verify downloads before enabling them.

## Quick Validation

Before committing edits to `site/launcher/catalog.json`, verify valid JSON:

```powershell
python -m json.tool site/launcher/catalog.json > $null
```
