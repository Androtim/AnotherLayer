# Sample Telemetry Plugin (C11, ABI v1)

This directory holds a minimal, self-contained C11 plugin that demonstrates the AnotherLayer ABI v1 lifecycle (`al_plugin_describe_v1`, `init`, `on_frame_end`, and `shutdown`) using `AlHostServices::log_fn` with zero external libraries.

Do not commit compiled `.dll` or `.so` binaries into this folder. Build into a separate temporary or local `plugins/` directory instead.

## 1. Build on Linux (`cc` / `gcc`)

```bash
mkdir -p /tmp/al-plugins/sample-telemetry
cc -std=c11 -Wall -Wextra -Werror -O2 -shared -fPIC \
  -Iinclude \
  examples/sample_telemetry_plugin/sample_telemetry_plugin.c \
  -o /tmp/al-plugins/sample-telemetry/libsample_telemetry.so
```

Compute the SHA-256 digest and write `plugin.json`:

```bash
SHA=$(sha256sum /tmp/al-plugins/sample-telemetry/libsample_telemetry.so | awk '{print $1}')
sed "s/<SHA256>/$SHA/" examples/sample_telemetry_plugin/plugin.json.template \
  > /tmp/al-plugins/sample-telemetry/plugin.json
```

## 2. Build on Windows (`gcc` / `clang`)

```powershell
New-Item -ItemType Directory -Force D:\Temp\al-plugins\sample-telemetry | Out-Null
gcc -std=c11 -Wall -Wextra -Werror -O2 -shared `
  -Iinclude `
  examples\sample_telemetry_plugin\sample_telemetry_plugin.c `
  -o D:\Temp\al-plugins\sample-telemetry\sample_telemetry.dll
```

Compute the SHA-256 digest and create `plugin.json` (set `entry_library` to `sample_telemetry.dll` and replace `<SHA256>` with the lowercase 64-char digest):

```powershell
$sha = (Get-FileHash D:\Temp\al-plugins\sample-telemetry\sample_telemetry.dll -Algorithm SHA256).Hash.ToLowerInvariant()
(Get-Content examples\sample_telemetry_plugin\plugin.json.template -Raw) `
  -replace 'libsample_telemetry\.so', 'sample_telemetry.dll' `
  -replace '<SHA256>', $sha |
  Set-Content D:\Temp\al-plugins\sample-telemetry\plugin.json
```

## 3. Inspect and Run with `al-run`

Inspect manifests without executing plugin code:

```bash
al-run --enable-plugins --plugins-dir /tmp/al-plugins --list-plugins
al-run --enable-plugins --plugins-dir /tmp/al-plugins --plugin-info sample-telemetry
```

Load the plugin live during a run (use `--plugins-strict` to fail fast if any enabled plugin fails verification):

```bash
al-run --enable-plugins --plugins-dir /tmp/al-plugins --plugins-strict --compat-report --no-save
```
