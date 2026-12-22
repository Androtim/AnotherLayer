# Entry 0573: M12 Core Engine Depth (D3D11 Compute + Deferred Contexts & Win32 Plumbing)

Date: 2026-12-22
Branch: `entry573-m12-d3d11-compute-deferred-ctx-and-win32-registry-clipboard` (base `67cbf2c`)

## Summary

Entry 0573 verified and hardened two core Win64 desktop paths under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 / Mesa `llvmpipe` on Wayland):

1. **D3D11 Compute (`cs_5_0`) + Deferred Context Command Lists (`CreateDeferredContext` -> `FinishCommandList` -> `ExecuteCommandList`) -> Graphics (`vs_5_0`/`ps_5_0`):**
   - Built `d3d11_compute_deferred_ctx_app.exe` (Win64 C++ via `zig c++ -target x86_64-windows-gnu`, HLSL compiled with `fxc.exe`) running both:
     - Immediate-context `cs_5_0` compute dispatch writing a `512x512` RGBA8 procedural pattern (radial rings, 32 px grid, diamond outline, and 4 colored corner markers) into an `RWTexture2D`, then binding that texture as an SRV inside deferred context #1 (`FinishCommandList(FALSE, &cmdList1)` -> `ExecuteCommandList(cmdList1, FALSE)`).
     - Deferred-context `cs_5_0` compute dispatch writing a `128x128` magenta/cyan checkerboard with a white border directly inside deferred context #2, transitioning UAV to SRV, and drawing the inset quad in the same command list (`FinishCommandList(FALSE, &cmdList2)` -> `ExecuteCommandList(cmdList2, TRUE)`).
   - **Code fix in `crates/al-hle/src/d3d11_com.rs`:** Found an unsubmitted PSO cache-hit bug across all three D3D11 PSO lookup paths (graphics PSO, compute PSO, and mip generation PSO). When a deferred context created and cached a PSO before submitting it, a subsequent immediate-context draw or dispatch hitting that same cached PSO skipped queueing the PSO spec into `pending_*_psos` because of an `is_deferred &&` guard. Removed the `is_deferred &&` guard so any context (immediate or deferred) queues any PSO spec not yet in `submitted_*_psos`. Added a headless-CI-safe unit test `entry573_compute_deferred_ctx_unsubmitted_pso_requeued_on_imm`.
2. **Win32 Desktop Plumbing Suite (`win32_desktop_plumbing_app.exe`):**
   - Built a Win64 C++ app exercising everyday native Windows APIs end to end and painting a light-theme Win32 GDI summary card:
     - Registry (`advapi32.dll`): `RegCreateKeyExW`, `RegSetValueExW` (`REG_SZ`, `REG_DWORD`, `REG_QWORD`, `REG_BINARY`), `RegQueryValueExW`, `RegEnumValueW`, `RegEnumKeyExW`, `RegDeleteValueW`, `RegDeleteKeyW`, `RegCloseKey` (8/8).
     - Clipboard (`user32.dll`): `OpenClipboard`, `EmptyClipboard`, `GlobalAlloc`/`GlobalLock`, `SetClipboardData(CF_UNICODETEXT, ...)`, `IsClipboardFormatAvailable`, `GetClipboardData(CF_UNICODETEXT)`, `CloseClipboard` (5/5).
     - Shell and paths (`shell32.dll`, `kernel32.dll`): `SHGetKnownFolderPath`, `SHGetFolderPathW`, `GetTempPathW`, `GetTempFileNameW` (4/4).
     - INI profile (`kernel32.dll`): `WritePrivateProfileStringW`, `GetPrivateProfileStringW`, and missing-key default fallback (4/4).
     - Environment (`kernel32.dll`): `SetEnvironmentVariableW`, `GetEnvironmentVariableW`, `ExpandEnvironmentStringsW` (3/3).
   - Passed `24 / 24` checks with `exit_code=0`, `hle_errors=0`, `host_calls=0`, and `live_com_leaked=0`.

No changes were made to `Cargo.toml`, `Cargo.lock`, or `crates/al-runtime/` (0 external crates).

## Wave 64 Results

All builds, logs, and captures are stored strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w64/`.

| App | Backend | Result | Key Output |
|---|---|---|---|
| `d3d11_compute_deferred_ctx_app.exe` | D3D11 `cs_5_0` + deferred command lists + swapchain | PASS (`exit_code=0`) | `threading: concurrent=1 cmdlists=1`, `D3D11_CS_DEFERRED_OK frames=4`, `hle_calls=91`, `hle_errors=0`, `host_calls=0`, `quad_fallbacks=0`, `live_com_leaked=0`, `wall=440.13ms` |
| `win32_desktop_plumbing_app.exe` | Win32 Registry/Clipboard/Shell/INI/Env + GDI | PASS (`exit_code=0`) | `PLUMBING_573_DONE passed=24 total=24`, `hle_calls=338`, `hle_errors=0`, `host_calls=0`, `live_com_leaked=0`, `wall=727.35ms` |

Visual checks via `read_file`:
- `d3d11_compute_deferred_ctx_app.png`: main quad shows crisp teal/orange/green rings, 32 px grid, white diamond, and exact corner colors (red top-left, green top-right, blue bottom-left, yellow bottom-right); bottom-right inset quad shows a sharp magenta/cyan checkerboard with a white border.
- `win32_desktop_plumbing_app.png`: crisp light-theme GDI summary card showing green badges `8/8`, `5/5`, `4/4`, `4/4`, `3/3`, and `TOTAL: 24 / 24 checks passed (ALL PASS)`.

## 10 Standard Desktop & Audio Regressions

Re-verified on the rebuilt `al-run` (`/mnt/d/AnotherLayer-cache/target-wsl/debug/al-run`):

| App | Exit | SHA-256 | Key Output |
|---|---|---|---|
| `7zFM` | 124 (frame cap) | `a33a16ffb6d066dc` | GDI capture produced |
| `Notepad3` | 124 (frame cap) | `1039bcb503800e46` | GDI capture produced |
| `CactusViewer` | 0 | `1dd7182b09092002` | `hle_calls=6312`, `hle_errors=0`, `presented=4`, `quad_fallbacks=0`, `wall=592.03ms` |
| `sqlite3_win32_browser` | 124 (frame cap) | `b1f17f4868905aec` | `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | 0 | `afacc6e5f831f0f8` | `hle_calls=240`, `hle_errors=0`, `live_com_leaked=0`, `wall=541.85ms` |
| `d3d12_imgui_workstation` | 0 | `df4839aa9cb1db58` | `hle_calls=26456`, `hle_errors=0`, `presented=14`, `quad_fallbacks=0`, `live_com_leaked=0`, `wall=688.03ms` |
| `d3d12_mesh_shader_scene` | 0 | `4ec3ecd37ed86011` | `hle_calls=110`, `hle_errors=0`, `presented=6`, `quad_fallbacks=0`, `live_com_leaked=0`, `wall=358.81ms` |
| `d3d12_dxr_pipeline_scene` | 0 | `3556f49e175bcc01` | `hle_calls=140`, `hle_errors=0`, `presented=4`, `quad_fallbacks=0`, `live_com_leaked=0`, `wall=578.03ms` |
| `zig_mt_workstation` | 0 | `6435b6efed92d37d` | `hle_calls=863`, `hle_errors=0`, `live_com_leaked=0`, `wall=662.55ms` |
| `audio_decoders_probe` | 0 | n/a | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_calls=899`, `hle_errors=0`, `live_com_leaked=0`, `wall=416.66ms` |

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: `1 passed; 0 failed`.
  - `cargo test -p al-hle --lib -q`: `1036 passed; 0 failed; 1 ignored` (parallel, 0 SIGSEGVs, includes `entry573_compute_deferred_ctx_unsubmitted_pso_requeued_on_imm`).
- Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: run after writing this entry.
