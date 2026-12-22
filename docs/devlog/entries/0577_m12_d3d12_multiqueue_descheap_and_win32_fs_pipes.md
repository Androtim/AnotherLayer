# Entry 0577: M12 Win64 Guest D3D12 Cross-Queue Compute to Direct + Descriptor Heap and Win32 FS / Named Pipes / Heap / VirtualQuery Suite

## Summary

Wave 68 built and executed two new native Win64 C++ test applications under `al-run --exec` on `llvmpipe` Vulkan, fixed two real Win32 runtime bugs uncovered by the filesystem and named-pipe suite, added a unit test for relative VFS path resolution, and re-verified all 10 standard desktop and audio regression targets.

## New Verification Apps (Stored Under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w68`)

1. **`d3d12_guest_multiqueue_descheap_app.exe`** (compiled with `zig c++ -target x86_64-windows-gnu` and `fxc.exe` SM 5.0 shaders)
   - Creates separate `D3D12_COMMAND_LIST_TYPE_COMPUTE` and `D3D12_COMMAND_LIST_TYPE_DIRECT` command queues plus a shader-visible `CBV_SRV_UAV` descriptor heap holding UAV slot 0 and SRV slot 1 for a `512x512` `R8G8B8A8_UNORM` texture (`D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`).
   - Dispatches a `cs_5_0` shader on the `COMPUTE` queue writing four distinct quadrants with rings, border, and divider lines into UAV slot 0, then signals `fence = 1`.
   - Calls `direct_queue->Wait(fence, 1)`, transitions the texture from `UNORDERED_ACCESS` to `PIXEL_SHADER_RESOURCE`, binds SRV slot 1 via `SetGraphicsRootDescriptorTable`, draws a full-screen quad to the `IDXGISwapChain3` backbuffer, copies the result into a `READBACK` buffer, waits on `fence = 2`, presents, and verifies exact RGBA pixel values on CPU.
   - Result: exit code `0`, `hle_calls=53`, `hle_errors=0`, `quad_fallbacks=0`, `live_com_leaked=0`, `presented=1`, `wall=263.30ms`.
   - Readback verification (all 4/4 exact):
     - `Q0_TEAL (128,128)`: got `(26,184,217,255)` vs expected `(26,184,217,255)` `[PASS]`
     - `Q1_CORAL (384,128)`: got `(245,87,61,255)` vs expected `(245,87,61,255)` `[PASS]`
     - `Q2_LIME (128,384)`: got `(71,214,92,255)` vs expected `(71,214,92,255)` `[PASS]`
     - `Q3_AMBER (384,384)`: got `(250,194,41,255)` vs expected `(250,194,41,255)` `[PASS]`
   - Visual inspection of `d3d12_guest_multiqueue_descheap_app.png`: four sharp quadrants (teal, coral, lime, amber) with centered rings, clean white border, and crisp dark cross divider.

2. **`win32_fs_namedpipe_heap_app.exe`** (compiled with `zig c++ -target x86_64-windows-gnu`)
   - Exercises directory tree and file operations: `CreateDirectoryW`, creating 4 files (3 `.dat` and 1 `.txt`), `FindFirstFileW`/`FindNextFileW`/`FindClose` with wildcard `*.dat` (exact match count `3`), `GetFileAttributesExW`, `GetFileSizeEx`, `SetFilePointerEx` + `SetEndOfFile` truncation (`16` -> `8` bytes, `"01234567"`), `CopyFileW`, `MoveFileExW(MOVEFILE_REPLACE_EXISTING)`, `DeleteFileW`, and `RemoveDirectoryW`.
   - Exercises multi-threaded duplex named pipes: server thread calls `CreateNamedPipeW(L"\\.\pipe\al_entry577_pipe", ...)` and `ConnectNamedPipe`; client thread calls `WaitNamedPipeW` and `CreateFileW`, sends `"hello_pipe_577"`, reads back the uppercased reply `"HELLO_PIPE_577"`, and closes cleanly.
   - Exercises private heaps and virtual memory: `HeapCreate`, `HeapAlloc(HEAP_ZERO_MEMORY)`, `HeapReAlloc` (verifying prior bytes preserved and new bytes zeroed), `HeapSize` (`256` -> `1024`), `HeapFree`, `HeapDestroy`; plus `VirtualAlloc(MEM_RESERVE)` -> `VirtualQuery` (`State == 0x2000`) -> `VirtualAlloc(MEM_COMMIT)` -> `VirtualQuery` (`State == 0x1000`, `Protect == 0x4`) -> read/write check -> `VirtualFree(MEM_DECOMMIT)` -> `VirtualFree(MEM_RELEASE)`.
   - Initial run exposed two bugs (`5/7`, `wall=12413.73ms`). After fixes: `7/7` passed, exit code `0`, `hle_calls=199`, `hle_errors=0`, `live_com_leaked=0`, `wall=400.04ms`.
   - Visual inspection of `win32_fs_namedpipe_heap_app.png`: warm light summary card with 7 readable green `PASS` badges and matching detail lines.

## Fixes Landed

1. **Relative guest paths in `VfsRouter`** (`crates/al-hle/src/vfs.rs`, `crates/al-runtime/src/linux64_exec.rs`)
   - Root cause: `CopyFileW` and `MoveFileExW` route through `VfsRouter::resolve_guest_path`, which rejected relative guest paths (such as `al_w68_fstest\beta.dat`) because it only matched explicit drive/mount prefixes.
   - Fix: added `guest_cwd` storage and `VfsRouter::set_guest_cwd(&self, cwd: &str)` (defaulting to `None` so existing strict tests remain unchanged), wired `vfs.set_guest_cwd` on startup and in `set_guest_cwd`, and resolved relative paths against the active cwd before running all existing mount, traversal, and symlink-escape checks. Added unit test `vfs_resolve_relative_path_uses_guest_cwd_and_blocks_escape`.

2. **Full-duplex named pipes and `ConnectNamedPipe` wakeup** (`crates/al-runtime/src/linux64_exec.rs`)
   - Root cause: `LinuxPipeState` used a single shared `VecDeque<u8>` buffer for both directions, never woke `ConnectNamedPipe` when a client opened the pipe with `CreateFileW`, and returned immediately with `0` bytes on synchronous empty named-pipe reads. As a result, the client read back its own lowercase message while the server timed out waiting for a connection.
   - Fix: split named pipe storage into separate client-to-server (`buffer`) and server-to-client (`reply_buffer`) queues, tracked `server_handles` created by `CreateNamedPipeW`, called `mark_pipe_connected` on server handles when a client opens the pipe, added clean `Condvar` waiting for synchronous named-pipe reads, updated `drain_pending_pipe_reads` and `k32_final_hook_peek_pipe` to pick the correct direction buffer per handle, and cleared/notified both buffers in `DisconnectNamedPipe` and `CloseHandle`.

## Regression Verification (10 Targets)

All 10 standard desktop and audio regression targets passed without regressions (`hle_errors=0`, `quad_fallbacks=0`, `audio_decoders_probe` `wav_eq_flac=1`).
- `7zFM`: GDI capture OK (`sha256=a33a16ffb6d066dc`, message loop timeout exit `124`).
- `Notepad3`: GDI capture OK (`sha256=1039bcb503800e46`, message loop timeout exit `124`).
- `CactusViewer`: exit `0`, `hle_calls=6315`, `hle_errors=0`, `quad_fallbacks=0`, `live_com_leaked=17`, `sha256=1dd7182b09092002`.
- `sqlite3_win32_browser`: `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec`.
- `comctl32_inspector`: exit `0`, `hle_calls=240`, `hle_errors=0`, `live_com_leaked=0`, `sha256=afacc6e5f831f0f8`.
- `d3d12_imgui_workstation`: exit `0`, `hle_calls=26456`, `hle_errors=0`, `quad_fallbacks=0`, `live_com_leaked=0`, `sha256=df4839aa9cb1db58`.
- `d3d12_mesh_shader_scene`: exit `0`, `hle_calls=107`, `hle_errors=0`, `quad_fallbacks=0`, `live_com_leaked=0`, `sha256=4ec3ecd37ed86011`.
- `d3d12_dxr_pipeline_scene`: exit `0`, `hle_calls=135`, `hle_errors=0`, `quad_fallbacks=0`, `live_com_leaked=0`, `sha256=3556f49e175bcc01`.
- `zig_mt_workstation`: exit `0`, `hle_calls=863`, `hle_errors=0`, `live_com_leaked=0`, `sha256=605dbdc93fed6744`.
- `audio_decoders_probe`: exit `0`, `hle_calls=899`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`.

## Why It Matters

Real Win64 desktop apps routinely pass relative paths to `CopyFileW` and `MoveFileExW`, exchange bidirectional messages over named pipes between threads, and split compute work from graphics rendering across separate D3D12 queues using fences and shader-visible descriptor tables. Fixing relative VFS path resolution and duplex named-pipe semantics brings those core paths closer to real Windows behavior while keeping zero new external crates and strict sandbox checks intact.
