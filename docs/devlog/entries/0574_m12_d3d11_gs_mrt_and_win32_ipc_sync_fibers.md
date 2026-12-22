# Entry 0574: M12 Core Engine Depth - D3D11 Geometry Shader + MRT-2 & Win32 IPC/Sync/Fibers Suite

- **Branch:** `entry574-m12-d3d11-gs-mrt-and-win32-ipc-sync-fibers` (from `5c63b2c`)
- **Crates changed:** `al-hle`, `al-runtime` (0 external crates added)
- **Artifacts:** `/mnt/d/AnotherLayer-cache/wsl-test-apps/w65`

## What Was Built & Tested

1. **`d3d11_gs_mrt_instanced_app.exe` (D3D11 `gs_5_0` + MRT-2 + `DrawInstanced`):**
   - Pass 1 binds two RGBA8 render targets (`SV_Target0` albedo, `SV_Target1` highlight/mask) with `OMSetRenderTargets(2, ...)` and draws 16 instanced `POINTLIST` primitives via `DrawInstanced(1, 16, 0, 0)`.
   - A `gs_5_0` geometry shader reads a constant buffer (`b0`) and expands each point into a colored quad written to both render targets at once.
   - Pass 2 unbinds the MRT RTVs and samples both textures side-by-side into the swapchain backbuffer with a center divider bar.
   - Verified under `al-run --exec`: `D3D11_GS_MRT_OK frames=4 instances=16 mrt=2`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `quad_fallbacks=0`, `presented=4`, `pso_compiled=2`, visually inspected via PNG capture (all 16 shaded quads on the left, matching mask/ring gradients on the right).
   - Added synthetic unit test `entry574_d3d11_gs_mrt2_instanced_builds_two_rtv_pso` in `crates/al-hle/src/d3d11_com.rs` (no live GPU required).

2. **`win32_ipc_sync_fibers_app.exe` (Win32 IPC, Mapped Files, Sync, Threadpool & Fibers):**
   - Exercises anonymous and file-backed `CreateFileMappingW` / `MapViewOfFile` / `FlushViewOfFile` / `UnmapViewOfFile`, anonymous pipes (`CreatePipe`, `PeekNamedPipe`, threaded `WriteFile`/`ReadFile` with FNV-1a checksum), kernel sync (`CreateEventW` auto and manual, `CreateMutexW`, `CreateSemaphoreW`, `WaitForMultipleObjects` with `bWaitAll=FALSE` and `TRUE`, SRW locks, `InitOnceExecuteOnce`), threadpool work (`CreateThreadpoolWork`, 8 parallel items, wait/close), and cooperative fibers (`ConvertThreadToFiber`, `CreateFiber`, `SwitchToFiber`, `GetFiberData`, `DeleteFiber`, `ConvertFiberToThread`).
   - Paints a Win32 GDI summary card with pass/fail badges, visually inspected via PNG capture.

## Real Bugs Found & Fixed

1. **Anonymous `CreateFileMappingW` views did not share memory (`crates/al-runtime/src/linux_abi.rs`, `crates/al-runtime/src/linux64_exec.rs`):**
   - Previously, anonymous mappings (`INVALID_HANDLE_VALUE`) left `backing_file = None`, so each `MapViewOfFile` call created an independent `MAP_PRIVATE | MAP_ANONYMOUS` region. Two views of the same mapping did not see each other's writes.
   - Fixed by backing anonymous mappings with `memfd_create` (`LinuxVmMapping::create_anon_shared_file`) and mapping non-placeholder views with `MAP_SHARED | MAP_FIXED` at 64 KiB alignment (`LinuxVmMapping::map_shared_fd_aligned`). Also cloned `shared_anon_file` in `OpenFileMappingW` so named sections share live pages across handles.
   - Added headless unit test `anon_shared_memfd_views_share_live_writes` in `crates/al-runtime/src/linux_abi.rs`.

2. **Inline Windows x64 `GetFiberData()` faulted on `gs:[0x20]` (`crates/al-runtime/src/linux64_exec.rs`):**
   - On Windows x64, inline `GetFiberData()` in `<winnt.h>` compiles to `*(PVOID *)__readgsqword(0x20)`. Previously, `linux64_exec.rs` stored `param` directly in `TEB.FiberData` (`gs:[0x20]`), causing `win32_ipc_sync_fibers_app.exe` to dereference `FiberPayload` as a pointer and fault at `0x000000030000000b`.
   - Fixed by adding a stable `fiber_data_slot: AtomicU64` field to `LinuxFiberRuntime` and writing its address into `TEB+0x20` on convert and switch. After the fix, `win32_ipc_sync_fibers_app.exe` passed 5/5 (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`).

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
- `zig_mt_workstation` (`rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `sha256=ec550d44e1227b6d`)
- `audio_decoders_probe` (`rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`)
