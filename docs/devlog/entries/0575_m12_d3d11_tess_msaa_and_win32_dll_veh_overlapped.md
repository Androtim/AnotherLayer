# Entry 0575: M12 Core Engine Depth - D3D11 Tessellation + 4x MSAA Resolve + Stencil & Win32 Dynamic DLL, VEH Demand-Paging, Overlapped I/O

- **Branch:** `entry575-m12-d3d11-tess-msaa-stencil-and-win32-dll-veh-overlapped` (from `74e875b`)
- **Crates changed:** `al-hle`, `al-runtime` (0 external crates added)
- **Artifacts:** `/mnt/d/AnotherLayer-cache/wsl-test-apps/w66`

## What Was Built & Tested

1. **`d3d11_tess_msaa_stencil_app.exe` (D3D11 `hs_5_0` / `ds_5_0` + 4x MSAA Resolve + Stencil Masking):**
   - Pass 1 binds a 4x MSAA RGBA8 color render target and a 4x MSAA `D24_UNORM_S8_UINT` depth-stencil target, switches topology to `D3D11_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST`, and draws a curved quad patch using `hs_5_0` and `ds_5_0` shaders with a constant buffer tessellation factor (`12.0`).
   - Pass 2 disables color writes, enables stencil replacement (`ref=1`, `D3D11_STENCIL_OP_REPLACE`), and renders a centered rotated diamond into the stencil buffer.
   - Pass 3 re-enables color writes with `D3D11_COMPARISON_EQUAL` stencil testing (`ref=1`) and draws a full-screen diagonal stripe pattern clipped to the diamond region.
   - Pass 4 calls `ResolveSubresource` to resolve the 4x MSAA color target into the swapchain backbuffer and presents.
   - Verified under `al-run --exec`: `D3D11_TESS_MSAA_STENCIL_OK frames=4 samples=4 msaa_q=1 stencil_ref=1`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `quad_fallbacks=0`, `presented=4`, `pso_compiled=3`, visually inspected via PNG capture (smooth curved dome tessellation grid, clean anti-aliased edges, and crisp coral/gold diagonal stripes clipped to the center diamond).
   - Added synthetic unit test `entry575_d3d11_tess_msaa4x_stencil_resolve_records_pso_and_cmd` in `crates/al-hle/src/d3d11_com.rs` (no live GPU required).

2. **`plugin_helper.dll` + `win32_dll_veh_overlapped_app.exe` (Dynamic DLL, VEH Demand-Paging, Overlapped File I/O & IOCP):**
   - **Dynamic DLL:** Loads `plugin_helper.dll` with `LoadLibraryW`, confirms `DllMain(DLL_PROCESS_ATTACH)` ran, resolves exports via `GetProcAddress` by both name and ordinal (`MAKEINTRESOURCEA(2)`), exercises cross-DLL compute, callback, and `TlsAlloc`/`TlsSetValue`/`TlsGetValue`, and unloads with `FreeLibrary` confirming `DLL_PROCESS_DETACH` ran.
   - **VEH + Demand-Paging:** Registers a vectored exception handler (`AddVectoredExceptionHandler`), touches a `VirtualAlloc(..., PAGE_NOACCESS)` page so the handler promotes it to `PAGE_READWRITE`, writes `0xC0DEC0DE`, and returns `EXCEPTION_CONTINUE_EXECUTION`. Also raises a custom software exception (`RaiseException(0xE0001234, ...)`) and checks that the VEH handler receives its argument and resumes execution.
   - **Overlapped File I/O & IOCP:** Opens a file with `FILE_FLAG_OVERLAPPED`, performs async `WriteFile` and `ReadFile` at offset `64` with manual-reset events and `GetOverlappedResult`, verifies byte-for-byte integrity, and validates `CreateIoCompletionPort` + `PostQueuedCompletionStatus` + `GetQueuedCompletionStatus`.
   - Paints a Win32 GDI summary card showing all 6 green `PASS` badges and a clean footer (`Summary: 6 / 6 checks passed`), visually inspected via PNG capture.
   - After fixing the software `RaiseException` VEH path below, verified `WIN32_DLL_VEH_OVERLAPPED_DONE passed=6 total=6`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `dyn_load=1`, `dyn_proc=6`.

## Real Bug Found & Fixed

- **Software `RaiseException` skipped registered guest VEH handlers (`crates/al-runtime/src/linux_abi.rs`, `crates/al-runtime/src/linux64_exec.rs`):**
  - On Windows, vectored exception handlers (`AddVectoredExceptionHandler`) always run before frame-based `.pdata` SEH handlers, including for software `RaiseException` calls.
  - Previously, `hle_raise_exception_inner` built `Win64ExceptionRecord` and jumped straight to `.pdata` SEH dispatch, so `RaiseException(0xE0001234, ...)` terminated the process with `exit_code=3758101044 (RaiseException)` even though a VEH handler was registered.
  - Fixed by adding `dispatch_guest_veh_pointers` in `crates/al-runtime/src/linux_abi.rs` and calling it in `hle_raise_exception_inner` before `.pdata` SEH dispatch. When a VEH handler returns `EXCEPTION_CONTINUE_EXECUTION`, `RaiseException` now records the call as handled and returns cleanly.
  - Added headless unit test `dispatch_guest_veh_pointers_handles_software_exception` in `crates/al-runtime/src/linux_abi.rs`.

## Regression Suite Results (10/10 Green)

All 10 standard desktop and audio regressions ran cleanly under WSL `al-run`:

- `7zFM` (GDI, `timeout 45`, `rc=124`, `sha256=a33a16ffb6d066dc`)
- `Notepad3` (GDI, `timeout 45`, `rc=124`, `sha256=1039bcb503800e46`)
- `CactusViewer` (`rc=0`, `exit_code=0`, `hle_errors=0`, `presented=4`, `quad_fallbacks=0`, `sha256=1dd7182b09092002`)
- `sqlite3_win32_browser` (GDI, `timeout 45`, `rc=124`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec`)
- `comctl32_inspector` (`rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `sha256=afacc6e5f831f0f8`)
- `d3d12_imgui_workstation` (`rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=14`, `quad_fallbacks=0`, `sha256=df4839aa9cb1db58`)
- `d3d12_mesh_shader_scene` (`rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=6`, `quad_fallbacks=0`, `sha256=4ec3ecd37ed86011`)
- `d3d12_dxr_pipeline_scene` (`rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=4`, `quad_fallbacks=0`, `sha256=3556f49e175bcc01`)
- `zig_mt_workstation` (`rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `sha256=e3eba09692cc0df4`)
- `audio_decoders_probe` (`rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`)
