# Entry #966: Generic Plugin ABI v2 `AlHostServices::resolve_builtin_import`

**Date:** 2027-01-01
**Branch:** `feat/entry966-plugin-resolve-builtin-import`
**Milestone:** Generic Plugin ABI v2 (Built-in HLE export chaining for `IMPORT_OVERRIDE` proxy/wrapper plugins without recursion or ABI breaks)

## Summary

1. **Binary-Compatible Host Services ABI (`crates/al-core/src/plugin_abi.rs`):**
   - Added `AlHostResolveBuiltinImportFn` (`unsafe extern "C" fn(dll_utf8: *const u8, dll_len: usize, sym_utf8: *const u8, sym_len: usize) -> *const c_void`).
   - Repurposed `AlHostServices::reserved[0]` into `pub resolve_builtin_import: Option<AlHostResolveBuiltinImportFn>` with `pub reserved: [usize; 3]`, preserving the exact `56`-byte `#[repr(C)]` layout on 64-bit targets (`offset_of!(AlHostServices, resolve_builtin_import) == 24`, `offset_of!(AlHostServices, reserved) == 32`).
   - Added `AlHostServices::with_resolve_builtin_import` and compile-time plus unit-test layout assertions so all existing ABI v1 and ABI v2 plugins remain 100% binary compatible.

2. **Built-In HLE Export Resolver Bypassing Plugin Overrides (`crates/al-runtime/src/plugin_loader.rs`, `crates/al-runtime/src/external_exec.rs`, `crates/al-runtime/src/linux64_exec.rs`):**
   - Added `external_exec::resolve_builtin_import_addr(dll_name, sym_name)` backed by each platform's built-in HLE export table (`d3d12.dll!D3D12CreateDevice`, `dxgi.dll!CreateDXGIFactory1`, `kernel32.dll!*`, synthetic HLE forwarders on Linux, and standard System32 host DLLs on Windows) while strictly bypassing plugin `IMPORT_OVERRIDE` and `IMPORT_PROVIDER` hooks so wrapper plugins never recurse.
   - Added `plugin_loader::host_resolve_builtin_import`, automatically wired into `PluginRegistry::with_host_services` / `PluginRegistry::empty` whenever `resolve_builtin_import` is `None`.
   - Guarded the FFI boundary with `catch_unwind`, null-pointer checks, zero/oversized length caps (`dll_len > 256 || sym_len > 512`), UTF-8 and interior-NUL validation, and an atomic active-registry reference count so unloaded plugins cleanly observe `null()` instead of stale state.

3. **End-to-End Verification (`crates/al-runtime/tests/entry966_plugin_resolve_builtin_import.rs`):**
   - Verifies `size_of::<AlHostServices>() == 56` and exact field offsets on 64-bit targets.
   - Compiles and loads a real ABI v2 `cdylib` plugin with `IMPORT_PROVIDER | IMPORT_OVERRIDE`, verifies `host.resolve_builtin_import` resolves `kernel32.dll!GetCurrentProcessId`, `d3d12.dll!D3D12CreateDevice`, and `dxgi.dll!CreateDXGIFactory1` to built-in pointers (never the plugin's own override), verifies all null/oversized/invalid-UTF-8/missing inputs return `null()` without panicking, and executes a real PE64 guest proving live override-to-builtin chaining without recursion.

## Verification

- **Windows (`C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-core --lib -j 3`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-runtime --test entry966_plugin_resolve_builtin_import --test entry962_plugin_abi_v2_import_provider --test entry963_plugin_vfs_overlay_and_override -j 3`: PASS.
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-core --lib -j 3`: PASS.
  - `cargo test -p al-runtime --test entry966_plugin_resolve_builtin_import -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
