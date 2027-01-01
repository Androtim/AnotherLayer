# Entry #963: Generic Plugin ABI v2 (`VFS_OVERLAY` and Opt-In `IMPORT_OVERRIDE`)

**Date:** 2027-01-01
**Branch:** `feat/entry963-plugin-vfs-overlay`
**Milestone:** Stage 0 Core Unblock (Generic C-ABI v2 `VFS_OVERLAY` path redirection across Win32/NT/DirectStorage file-open paths and opt-in `IMPORT_OVERRIDE` via `--plugins-allow-override` / `PluginLoadConfig::allow_import_override`)

## Summary

1. **Backward-Compatible ABI v2 Extensions (`crates/al-core/src/plugin_abi.rs`):**
   - Added two generic ABI v2 capability flags to `AlPluginCapabilities` and the `plugin.json` manifest parser:
     - `AlPluginCapabilities::VFS_OVERLAY` (`1 << 6`, manifest token `"vfs_overlay"`)
     - `AlPluginCapabilities::IMPORT_OVERRIDE` (`1 << 7`, manifest token `"import_override"`)
   - Appended `resolve_vfs_path: Option<AlPluginResolveVfsPathFn>` to `AlPluginVtableV2` (72 bytes on 64-bit) while preserving strict prefix compatibility with Entry #962's 64-byte `AL_PLUGIN_VTABLE_V2_BASE_SIZE` layout and ABI v1 plugins.
   - Updated `validate_plugin_info_and_vtable_v2` and compile-time layout assertions to accept both the 64-byte base v2 vtable and the 72-byte extended v2 vtable.

2. **Opt-In Loader & Registry API (`crates/al-runtime/src/plugin_loader.rs`, `crates/al-runtime/src/bin/al-run.rs`):**
   - Added `PluginLoadConfig` with `allow_import_override: bool` (strictly `false` by default) and `PluginRegistry::discover_and_load_with_config`.
   - Added `PluginRegistry::resolve_vfs_path`, `vfs_overlay_count`, `has_vfs_overlays`, `vfs_overlay_resolver`, `allow_import_override`, `set_allow_import_override`, `import_override_count`, `has_import_overrides`, and `resolve_import_override`.
   - Added the `--plugins-allow-override` CLI flag to `al-run` (default OFF, requires `--enable-plugins`).

3. **VFS Overlay & Import Override Wiring (`crates/al-hle/src/vfs.rs`, `crates/al-runtime/src/external_exec.rs`, `crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/export_forwarder.rs`):**
   - Added `VfsOverlayResolver` and `VfsRouter::set_overlay_resolver` in `al-hle`, automatically covering `VfsRouter::resolve_guest_path`, `VfsRouter::create_file` (DirectStorage `IDStorageFactory::OpenFile`), `VfsRouter::get_file_attributes_ex`, `VfsRouter::find_first_file`, and `win64_os_ext` file shims.
   - Wired `VFS_OVERLAY` into Linux `resolve_guest_path_adaptive` / `enumerate_pattern_entries` (`CreateFileW`, `CreateFileA`, `CreateFile2`, `NtCreateFile`, `NtOpenFile`, `GetFileAttributesW`, `FindFirstFileW`) and Windows `external_exec.rs` (zero-overhead opt-in shims active only when `has_vfs_overlays()` is true).
   - Wired `IMPORT_OVERRIDE` before built-in HLE / host exports during PE64 static IAT patching and dynamic `GetProcAddress` / `HleExportLookup::lookup_plugin_override` resolution on both Windows and Linux whenever `allow_import_override` is enabled.

4. **End-to-End Verification (`crates/al-runtime/tests/entry963_plugin_vfs_overlay_and_override.rs`):**
   - Compiles real `.dll`/`.so` ABI v2 plugins and verifies:
     - `VFS_OVERLAY` transparently redirects a guest file read to a modded host file without modifying the original file (both via real PE64 `CreateFileA`/`ReadFile` execution and via `al-hle` `VfsRouter` / DirectStorage paths).
     - `IMPORT_OVERRIDE` replaces built-in `kernel32.dll!GetCurrentProcessId` in both static IAT and dynamic `GetProcAddress` ONLY when `allow_import_override` / `--plugins-allow-override` is enabled, and falls back to built-in priority when disabled.

## Verification

- **Windows (`C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-runtime --test entry962_plugin_abi_v2_import_provider --test entry963_plugin_vfs_overlay_and_override -j 3`: PASS.
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-core --lib -j 3`: PASS.
  - `cargo test -p al-runtime --lib -j 3`: PASS.
  - `cargo test -p al-runtime --test entry962_plugin_abi_v2_import_provider --test entry963_plugin_vfs_overlay_and_override -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
