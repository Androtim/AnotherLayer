# Entry #962: Generic Plugin ABI v2 (`IMPORT_PROVIDER` and Guest Lifecycle Hooks)

**Date:** 2027-01-01
**Branch:** `feat/entry962-plugin-abi-v2-import-provider`
**Milestone:** Stage 0 Core Unblock (Generic C-ABI v2 plugin capability `IMPORT_PROVIDER`, `RUNTIME_EXT`, dynamic PE64 import provider resolution across Windows and Linux, and `on_guest_start` / `on_guest_exit` lifecycle hooks with full ABI v1 backward compatibility)

## Summary

1. **Generic Plugin ABI v2 Contract (`crates/al-core/src/plugin_abi.rs`):**
   - Added `AL_PLUGIN_ABI_V1 = 1`, `AL_PLUGIN_ABI_V2 = 2`, `AL_PLUGIN_DESCRIBE_V2_SYMBOL_NAME = "al_plugin_describe_v2"`, and `AL_PLUGIN_DESCRIBE_V2_SYMBOL = c"al_plugin_describe_v2"`, while keeping `AL_PLUGIN_ABI_VERSION = 1` and `al_plugin_describe_v1` 100% backward compatible.
   - Extended `AlPluginCapabilities` and the `plugin.json` manifest parser with two generic capability flags:
     - `AlPluginCapabilities::IMPORT_PROVIDER` (`1 << 4`, manifest token `"import_provider"`)
     - `AlPluginCapabilities::RUNTIME_EXT` (`1 << 5`, manifest token `"runtime_ext"`)
   - Added `#[repr(C)] pub struct AlPluginVtableV2` (64 bytes on 64-bit, strict prefix-compatible superset of `AlPluginVtable`) exposing:
     - `resolve_import: Option<AlPluginResolveImportFn>` (`unsafe extern "C" fn(dll_utf8: *const u8, dll_len: usize, sym_utf8: *const u8, sym_len: usize, ordinal: u16) -> *const c_void`)
     - `on_guest_start: Option<AlPluginOnGuestStartFn>` (`unsafe extern "C" fn(image_base: u64, image_size: u64) -> i32`)
     - `on_guest_exit: Option<AlPluginOnGuestExitFn>` (`unsafe extern "C" fn(exit_code: i32)`)
   - Added `validate_plugin_info_and_vtable_v2`, compile-time layout/offset assertions for `AlPluginVtableV2`, and `AlHostServices::new_v2` / `with_abi_version`.

2. **Opt-In Loader & Registry Wiring (`crates/al-runtime/src/plugin_loader.rs`, `crates/al-runtime/src/bin/al-run.rs`):**
   - `PluginRegistry::discover_and_load` validates and loads both ABI v1 (`al_plugin_describe_v1`) and ABI v2 (`al_plugin_describe_v2`) plugins, passing each plugin an `AlHostServices` tagged with its validated ABI version.
   - Added `PluginRegistry::resolve_import`, `has_import_providers`, `import_provider_count`, `dispatch_guest_start`, and reverse-order `dispatch_guest_exit`.
   - Enforced `require_sha256` in `al-run` when `--plugins-strict` is set, kept the live `Arc<PluginRegistry>` alive across the entire `--exec` guest lifecycle until after `on_guest_exit`, and printed `plugin_imports=N` on the `[exec]` summary line when plugins resolve imports.

3. **Real PE64 Execution Integration (Windows + Linux):**
   - Added `execute_external_pe64_file_with_plugins` and `execute_external_pe64_bytes_with_plugins` alongside `ExternalSymbolBindingKind::PluginProvided` and `ExternalExecReport::plugin_provided_imports`.
   - Wired `PluginRegistry::resolve_import` into static IAT patching and dynamic `LoadLibrary` / `GetProcAddress` forwarding in `crates/al-runtime/src/external_exec.rs` (Windows x64), `crates/al-runtime/src/linux64_exec.rs` (Linux x64), and `crates/al-runtime/src/export_forwarder.rs` (`HleExportLookup::lookup_plugin_export`).
   - Wired `on_guest_start` before guest entry and `on_guest_exit` after guest completion on both Windows and Linux.

4. **End-to-End Verification (`crates/al-runtime/tests/entry962_plugin_abi_v2_import_provider.rs`):**
   - Compiles real `.dll`/`.so` ABI v1 and ABI v2 plugins via `rustc`, builds a synthetic PE64 executable importing `al_sample_ext.dll!AlSampleAdd` + `kernel32.dll!ExitProcess`, and verifies:
     - Clean failure with unresolved PE64 imports when plugins are disabled.
     - Full resolution, Win64-ABI execution (`17 + 25 = 42` and CLI `19 + 23 = 42`), `plugin_imports=1` reporting, exact lifecycle ordering (`init` -> `resolve` -> `guest_start` -> `guest_exit` -> reverse-order `shutdown`), and ABI v1 coexistence.

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-core --lib -j 3`: PASS.
  - `cargo test -p al-runtime --lib -j 3`: PASS.
  - `cargo test -p al-runtime --test entry962_plugin_abi_v2_import_provider -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **Windows (`C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo test -p al-runtime --test entry962_plugin_abi_v2_import_provider -j 3`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
