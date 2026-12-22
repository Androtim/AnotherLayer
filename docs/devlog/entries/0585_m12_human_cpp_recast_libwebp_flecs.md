# Entry 585: M12 Real Human-Written C/C++ Stacks (RecastNavigation, libwebp, flecs)

## Summary

Built and verified three new Win64 test programs backed by widely used, permissive open-source human-written C and C++ libraries under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w76/` against `al-run` (Lavapipe/Vulkan in WSL), branched from `main` at `c439372`:

1. **`recast_navmesh_d3d11_app.exe`**: Mikko Mononen's `RecastNavigation` (`Recast` + `Detour`, Zlib, C++17) paired with a `640x480` Win64 D3D11 3D viewer and `D32_FLOAT` depth buffer showing a multi-room S-maze, generated navmesh polygons, walls, central obstacle pillar, and a highlighted Detour A* detour ribbon.
2. **`libwebp_gdi_viewer_app.exe`**: Google `libwebp` (BSD-3-Clause, C99) with SSE2/SSE4.1/AVX2 DSP paths enabled, encoding and decoding a smooth `320x240` RGBA test image in both lossless and lossy (`Q=90`) modes, and presenting a 2x2 comparison card (`Original` / `Lossless` / `Lossy Q=90` / `|Diff| x16`) via Win32 GDI.
3. **`flecs_ecs_mt_app.exe`**: Sander Mertens' `flecs` (MIT, C99) running a multi-threaded ECS world with 4 Win32 worker threads over 1,000 entities and 60 ticks of movement and boundary-bounce systems, verifying deterministic position checksums and clean shutdown across 5 consecutive runs, rendered to a `640x480` Win32 GDI window.

All three libraries compiled cleanly with `zig c++` / `zig cc` (`x86_64-windows-gnu`, `-O2`) and ran with zero HLE errors and zero leaked COM objects. No changes to `crates/al-hle/` or `crates/al-runtime/` were required.

## Test Results

### 1. `recast_navmesh_d3d11_app.exe` (RecastNavigation, Zlib, D3D11 3D)

- Compiled all 11 `Recast/Source/*.cpp` and 7 `Detour/Source/*.cpp` sources with `zig c++` (`-std=c++17`, `-O2`) and HLSL SM5.0 shaders (`vs_main`, `ps_main` with `row_major float4x4 g_mvp`) with `fxc.exe`.
- Ran under `al-run` (`llvmpipe`, Wayland swapchain, `640x480`, `exit_code=0`, `relocs=1828`, `seh_entries=1351`, `imports=81`, `unresolved=0`, `hle_calls=524`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `presented=4`, `quad_fallbacks=0`, `wall=388.44ms`).
- Navmesh and Detour pathfinding stats:
  - `grid=83x83 pmesh_verts=29 pmesh_polys=17 dmesh_tris=29`
  - `path_polys=15 straight_pts=10 path_len=37.98 direct_len=19.81 end_err=0.000 ok=1`
- Capture PNG (`recast_navmesh_d3d11_app.png`, `640x480`, `sha256=facb52e5bb263aea`) was visually inspected: stone perimeter walls, terracotta dividing walls and central obstacle pillar, teal Recast walkable polygons with clear erosion margins, and an orange Detour path ribbon routing cleanly from the green start cube around both interior walls to the crimson goal cube.
- Note from visual review: the first capture caught a row-major vs column-major matrix transpose in the test app's HLSL `cbuffer`; switching `g_mvp` to `row_major float4x4` fixed the camera framing immediately.

### 2. `libwebp_gdi_viewer_app.exe` (Google libwebp, BSD-3-Clause, SIMD Codec)

- Compiled 120 real `libwebp` C sources (`src/dec`, `src/dsp`, `src/enc`, `src/utils`, `sharpyuv`) with `zig cc` (`-O2`, `-DWEBP_HAVE_SSE2 -DWEBP_HAVE_SSE41 -DWEBP_HAVE_AVX2`, with `-msse4.1` and `-mavx2` on matching DSP files).
- Ran under `al-run`:
  - `exit_code=0`, `relocs=234`, `seh_entries=1438`, `imports=66`, `unresolved=0`, `hle_calls=548`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `wall=1673.86ms`.
  - `LIBWEBP_STATS w=320 h=240 raw_bytes=307200 lossless_bytes=47180 lossy_bytes=7792 lossless_max_diff=0 lossy_psnr_db=37.89 lossy_max_diff=34 ok=1`.
- Capture PNG (`libwebp_gdi_viewer_app.png`, `640x480`, `sha256=261c2dd38a6609e2`) was visually inspected: navy header with live stats, sharp 2x2 comparison of Original RGBA, exact Lossless (`max_diff=0`), Lossy Q=90 (`37.89 dB`, 39x smaller than raw RGBA), and the amplified `|Diff| x16` residual map.
- Note from visual review: an initial sharp-edged binary ring pattern produced `28.28 dB` on lossy 4:2:0 YUV chroma subsampling (the amplified diff panel confirmed error only on 1-pixel binary transitions); replacing hard edges with smooth anti-aliased transitions brought lossy Q=90 to `37.89 dB` while lossless stayed exact (`max_diff=0`).

### 3. `flecs_ecs_mt_app.exe` (Sander Mertens' flecs, MIT, Multi-Threaded C99 ECS)

- Compiled the real `flecs` C99 amalgamated distribution (`distr/flecs.c`) with `zig cc` (`-std=gnu99`, `-O2`, `-Dflecs_STATIC`, `-DNDEBUG`).
- Configured `ecs_set_threads(world, 4)` (exercising Win32 thread creation, mutex/condition hooks, and multi-threaded query iteration) over 1,000 entities and 60 ticks of `MoveSystem` and `BounceSystem`.
- Repeatability and multi-threaded teardown test (5 consecutive runs):
  - Run 1: `rc=0 wall=510.64ms`, `entities=1000 ticks=60 threads=4 actual_threads=4 checksum_x=31742180 checksum_y=26381016 in_bounds=1 ok=1`
  - Run 2: `rc=0 wall=525.01ms`, identical stats and checksums
  - Run 3: `rc=0 wall=539.49ms`, identical stats and checksums
  - Run 4: `rc=0 wall=640.67ms`, identical stats and checksums
  - Run 5: `rc=0 wall=632.11ms`, identical stats and checksums
  - Every run reported `hle_calls=19137`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, with zero deadlocks and zero crashes.
- Capture PNG (`flecs_ecs_mt_app.png`, `640x480`, `sha256=e7da1cab1cb18ddc`) was visually inspected: crisp navy header, bordered white arena, and 1,000 colored entity markers with velocity trails evenly distributed inside the bounds.

## Regression Suite (10 Standard Apps)

- `7zFM`: `sha256=a33a16ffb6d066dc` (event-loop timeout `124` after PNG capture)
- `Notepad3`: `sha256=1039bcb503800e46` (event-loop timeout `124` after PNG capture)
- `CactusViewer`: `rc=0`, `sha256=1dd7182b09092002`, `hle_errors=0`, `live_com_leaked=17`, `presented=4`, `wall=3687.43ms`
- `sqlite3_win32_browser`: `sha256=b1f17f4868905aec`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` (event-loop timeout `124` after PNG capture)
- `comctl32_inspector`: `rc=0`, `sha256=afacc6e5f831f0f8`, `hle_errors=0`, `live_com_leaked=0`, `wall=2380.35ms`
- `d3d12_imgui_workstation`: `rc=0`, `sha256=df4839aa9cb1db58`, `hle_errors=0`, `live_com_leaked=0`, `presented=14`, `wall=2999.20ms`
- `d3d12_mesh_shader_scene`: `rc=0`, `sha256=4ec3ecd37ed86011`, `hle_errors=0`, `live_com_leaked=0`, `presented=6`, `wall=1711.32ms`
- `d3d12_dxr_pipeline_scene`: `rc=0`, `sha256=3556f49e175bcc01`, `hle_errors=0`, `live_com_leaked=0`, `presented=4`, `wall=2235.01ms`
- `zig_mt_workstation`: `rc=0`, `sha256=de75ba3988ae9296`, `hle_errors=0`, `live_com_leaked=0`, `wall=1941.49ms`
- `audio_decoders_probe`: `rc=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0`, `wall=1004.10ms`

## Verification

- WSL `cargo fmt --all -- --check`: PASS (`FMT_OK`)
- WSL `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed` in `0.03s`)
- Windows `xtask policy`: PASS (`1163 files scanned`)
- Windows `xtask devlog-check`: PASS (`48 progress/trace files validated`)
