# Entry 582: M12 D3D12 MRT-2, 4x MSAA Resolve, Texture2DArray, Timestamp Queries, and Win32 UDP/IPv6 + TLS/FLS Verification

## Summary

Built and ran two new standalone Win64 C++ test suites under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w73/` against the existing `al-run` runtime (Lavapipe/Vulkan in WSL) from `main` at `e80af02`:

1. **`d3d12_guest_mrt_msaa_queries_app.exe`**: End-to-end D3D12 guest verification covering MRT-2 (`NumRenderTargets = 2`), 4x MSAA rendering with `ResolveSubresource`, a 4-slice `Texture2DArray` sampled across 4 quadrants, and `ID3D12QueryHeap` timestamp queries (`EndQuery`, `ResolveQueryData`, and `GetTimestampFrequency`).
2. **`win32_net_tls_fls_app.exe`**: End-to-end Win32 networking and thread-local storage verification covering `ws2_32` UDP over both IPv4 (`127.0.0.1`) and IPv6 (`::1`) with non-blocking `ioctlsocket(FIONBIO)`, `WSAPoll`, `select`, `inet_pton`/`inet_ntop`, and `getaddrinfo("localhost", ...)`, plus multi-threaded `TlsAlloc` and `FlsAlloc` destructor callbacks across 4 worker threads and main-thread `FlsFree`.

Both suites passed every assertion on the first run with zero `hle_errors` and zero leaked COM objects, so no runtime or HLE code changes were required in `crates/al-hle/` or `crates/al-runtime/`.

## Test Results

### 1. D3D12 Suite (`d3d12_guest_mrt_msaa_queries_app.exe`)

- Compiled with `fxc.exe` (8 SM5.0 shaders) and `zig c++` (`x86_64-windows-gnu`, `-O2`, `-std=c++17`).
- Ran under `al-run` (`llvmpipe`, Wayland 512x512 swapchain, 4 presented frames, `wall=819.58ms`, `hle_calls=112`, `hle_errors=0`, `live_com_leaked=0`).
- Readback assertions:
  - `MRT_RT0 (128,128)`: `(220,48,72,255)` vs expected `(220,48,72,255)` [PASS]
  - `MRT_RT1 (128,128)`: `(32,196,176,255)` vs expected `(32,196,176,255)` [PASS]
  - `MSAA_INTERIOR (40,210)`: `(245,192,48,255)` vs expected `(245,192,48,255)` [PASS]
  - `MSAA_BACKGROUND (210,40)`: `(18,24,48,255)` vs expected `(18,24,48,255)` [PASS]
  - `MSAA_AA_EDGE_PIXELS`: `count=651` intermediate anti-aliased edge pixels [PASS]
  - `TEXARR_SLICE0..3`: coral `(235,90,60,255)`, cobalt `(50,110,235,255)`, emerald `(45,195,105,255)`, violet `(155,75,225,255)` [PASS]
  - `TIMESTAMP_QUERY`: `freq=1000000000`, `ts0=138081258381418`, `ts1=138081323896283`, `delta_us=65514.86` [PASS]
- Capture PNG (`sha256=e14b2200258f47b1`) was visually inspected: split crimson/teal MRT-2 targets (top-left), smooth diagonal amber triangle over dark navy (top-right), 4 colored `Texture2DArray` quadrants (bottom-left), and green timestamp status tile (bottom-right).

### 2. Win32 Networking + TLS/FLS Suite (`win32_net_tls_fls_app.exe`)

- Compiled with `zig c++` (`x86_64-windows-gnu`, `-O2`, `-std=c++17`).
- Ran under `al-run` (`wall=237.07ms`, `hle_calls=154`, `hle_errors=0`, `live_com_leaked=0`).
- Assertions:
  - `WSAStartup`: `rc=0`, `ver=2.2` [PASS]
  - `UDP_IPv4`: `127.0.0.1:49152`, `WSAPoll=1(768)`, `select=1`, `rx=15/15` [PASS]
  - `UDP_IPv6`: `::1:49153`, `WSAPoll=1(768)`, `select=1`, `rx=15/15` [PASS]
  - `getaddrinfo("localhost", "4242")`: `rc=0`, `count=2` [PASS]
  - `TLS_FLS_WORKERS`: 4 worker threads retained distinct per-thread TLS/FLS values; exit destructor fired `4/4` times with sum `460/460` [PASS]
  - `FLS_FREE_MAIN`: main-thread `FlsFree` fired destructor (`5/5` total, sum `1237/1237`) [PASS]
- GDI summary window PNG was visually inspected with all 6 checks green.

### 3. Standard Regression Suite (10 Apps)

| App | Status | Capture SHA-256 | Notes |
| --- | --- | --- | --- |
| `7zFM` | timeout(124) | `a33a16ffb6d066dc` | GDI capture ok (stays in message loop) |
| `Notepad3` | timeout(124) | `1039bcb503800e46` | GDI capture ok (stays in message loop) |
| `CactusViewer` | exit 0 | `1dd7182b09092002` | `hle_errors=0`, `presented=4`, `live_com_leaked=17`, `wall=621.95ms` |
| `sqlite3_win32_browser` | timeout(124) | `b1f17f4868905aec` | `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | exit 0 | `afacc6e5f831f0f8` | `hle_errors=0`, `live_com_leaked=0`, `wall=487.46ms` |
| `d3d12_imgui_workstation` | exit 0 | `df4839aa9cb1db58` | `hle_errors=0`, `presented=14`, `live_com_leaked=0`, `wall=687.21ms` |
| `d3d12_mesh_shader_scene` | exit 0 | `4ec3ecd37ed86011` | `hle_errors=0`, `presented=6`, `live_com_leaked=0`, `wall=364.68ms` |
| `d3d12_dxr_pipeline_scene` | exit 0 | `3556f49e175bcc01` | `hle_errors=0`, `presented=4`, `live_com_leaked=0`, `wall=589.18ms` |
| `zig_mt_workstation` | exit 0 | `ce742fba3b580b22` | `hle_errors=0`, `live_com_leaked=0`, `wall=653.87ms` |
| `audio_decoders_probe` | exit 0 | n/a | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `wall=409.63ms` |

## Checks

- `cargo fmt --all -- --check` (WSL): pass.
- `xtask policy` and `xtask devlog-check` (Windows, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`): pass.
