# AnotherLayer Opt-In Plugin SDK (ABI v1)

AnotherLayer keeps its core runtime zero-dependency and self-contained. Optional extensions live outside the core in an opt-in `plugins/` directory and talk to the host through a small, versioned C ABI (`include/al_plugin_api.h`).

## Security and Opt-In Boundary

1. **Disabled by default:** Unless the user explicitly passes `--enable-plugins` (and optionally `--plugins-dir <dir>`), AnotherLayer never scans `plugins/`, reads manifests, or loads any external shared library.
2. **No path escapes or symlinks:** Every plugin must sit inside its own `plugins/<plugin-id>/` subdirectory. Symlinks, Windows reparse points/junctions, `..` traversal, and paths containing `/` or `\` in `entry_library` are rejected.
3. **Manifest + SHA-256 verification:** When `plugin.json` includes a `sha256` field (or when policy sets `require_sha256: true`), the host hashes the shared library bytes before calling `LoadLibraryW` (Windows) or `dlopen` (Linux) and refuses any mismatch.
4. **ABI & capability checks:** The host verifies `AL_PLUGIN_MAGIC` (`0x414C5047`), `AL_PLUGIN_ABI_VERSION` (`1`), struct sizes, UTF-8 metadata, and declared capabilities before calling `init`.
5. **Clean teardown:** On shutdown or drop, loaded plugins are shut down in reverse load order before their shared library handle is freed.

## Supported Generic Capabilities

- `upscaler` (`AL_PLUGIN_CAP_UPSCALER`, `1 << 0`): Optional upscaling and frame-pacing adapters.
- `overlay` (`AL_PLUGIN_CAP_OVERLAY`, `1 << 1`): On-screen HUD, frame-time graphs, and diagnostic overlays.
- `input` (`AL_PLUGIN_CAP_INPUT`, `1 << 2`): Custom controller mappings, deadzone curves, and accessibility input adapters.
- `telemetry` (`AL_PLUGIN_CAP_TELEMETRY`, `1 << 3`): Frame metrics and profiler sinks.

## Directory Layout and `plugin.json` Manifest

```text
plugins/
  sample-telemetry/
    plugin.json
    libsample_telemetry.so   # or sample_telemetry.dll on Windows
```

`plugin.json` fields:

```json
{
  "id": "sample-telemetry",
  "name": "Sample Telemetry Sink",
  "version": "1.0.0",
  "abi_version": 1,
  "entry_library": "sample_telemetry.dll",
  "capabilities": ["telemetry"],
  "sha256": "optional-64-hex-sha256-digest-of-entry-library",
  "enabled": true
}
```

- `id` (required): Unique identifier (`[A-Za-z0-9._-]`, max 64 bytes, no leading `.`, no `..`).
- `name`, `version` (required): Non-empty UTF-8 display metadata.
- `abi_version` (required): Must equal `1` (`AL_PLUGIN_ABI_VERSION`).
- `entry_library` (required): Plain filename inside `plugins/<plugin-id>/` (no directories, drive letters, or `..`).
- `capabilities` (required): Array containing any subset of `"upscaler"`, `"overlay"`, `"input"`, `"telemetry"`.
- `sha256` (optional): 64-character hex SHA-256 digest of `entry_library`. Checked whenever present.
- `enabled` (optional): Boolean, defaults to `true`. Set `false` to disable one plugin while `--enable-plugins` is active.

## CLI Inspection and Strict Loading

```bash
# Default (disabled policy; does not read plugins/ on disk):
al-run --list-plugins

# Explicit opt-in manifest inspection (reads plugin.json without loading libraries):
al-run --enable-plugins --list-plugins
al-run --enable-plugins --plugins-dir ./my_plugins --list-plugins
al-run --enable-plugins --plugins-dir ./my_plugins --plugin-info sample-telemetry

# Live runtime loading during execution or diagnostics:
al-run --enable-plugins --plugins-dir ./my_plugins --compat-report

# Strict mode (fail fast if any enabled plugin fails manifest, SHA-256, ABI, or init checks):
al-run --enable-plugins --plugins-dir ./my_plugins --plugins-strict --compat-report
```

- Without `--enable-plugins`, `al-run` performs zero plugin filesystem access and zero per-frame hook overhead.
- Without `--plugins-strict`, invalid manifests or SHA-256 mismatches log a warning and are skipped so the host keeps running.
- With `--plugins-strict`, any rejected enabled plugin causes startup to fail fast after cleanly shutting down any already-loaded plugins in reverse order.

## Reference C11 Telemetry Plugin

See [examples/sample_telemetry_plugin/](../examples/sample_telemetry_plugin/) for a complete, self-contained C11 telemetry plugin (`sample_telemetry_plugin.c`, `plugin.json.template`, and build instructions for Windows and Linux).

## Minimal C Plugin Example

See `include/al_plugin_api.h` for exact struct definitions.

```c
#include "al_plugin_api.h"

static AlHostLogFn g_log = NULL;

static int32_t sample_init(const AlHostServices* host) {
    if (!host || host->abi_version != AL_PLUGIN_ABI_VERSION) {
        return -1;
    }
    g_log = host->log_fn;
    if (g_log) {
        g_log(AL_LOG_INFO, "sample-telemetry initialized");
    }
    return 0;
}

static void sample_shutdown(void) {
    if (g_log) {
        g_log(AL_LOG_INFO, "sample-telemetry shutdown");
    }
}

static void sample_on_frame_end(uint64_t frame_index, uint64_t delta_us) {
    (void)frame_index;
    (void)delta_us;
}

AL_PLUGIN_EXPORT int32_t al_plugin_describe_v1(
    AlPluginInfo* out_info,
    AlPluginVtable* out_vtable
) {
    if (!out_info || !out_vtable) {
        return -1;
    }
    *out_info = (AlPluginInfo){
        .abi_version = AL_PLUGIN_ABI_VERSION,
        .magic = AL_PLUGIN_MAGIC,
        .struct_size = (uint32_t)sizeof(AlPluginInfo),
        .capabilities = AL_PLUGIN_CAP_TELEMETRY,
        .name = "Sample Telemetry Sink",
        .version = "1.0.0",
        .author = "Example Author",
        .license = "MIT",
    };
    *out_vtable = (AlPluginVtable){
        .struct_size = (uint32_t)sizeof(AlPluginVtable),
        .init = sample_init,
        .shutdown = sample_shutdown,
        .on_frame_end = sample_on_frame_end,
        .poll_input = NULL,
    };
    return 0;
}
```
