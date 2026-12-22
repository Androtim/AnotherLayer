# Entry 584: M12 Real Human-Written C/C++ Engine Stacks (meshoptimizer, JoltPhysics, libopus)

## Summary

Built and verified three new Win64 test programs backed by widely used, permissive open-source human-written C and C++ libraries under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w75/` against `al-run` (Lavapipe/Vulkan in WSL), branched from `main` at `7a7c98c`:

1. **`meshopt_d3d12_viewer_app.exe`**: Arseny Kapoulkine's `meshoptimizer` (MIT, C++17) paired with a `640x480` Win64 D3D12 renderer and `D32_FLOAT` depth buffer showing side-by-side shaded torus views (Full-Poly vs 50% Simplified LOD vs Meshlet-Colored).
2. **`jolt_3d_physics_app.exe`**: Jorrit Rouwe's `JoltPhysics` (MIT, C++17) running a multi-threaded `JobSystemThreadPool` (3 Win32 worker threads) over 120 ticks of a static floor, a 10-crate 4-row pyramid, and a colliding sphere, drawn in an isometric 3D Win32 GDI view.
3. **`libopus_audio_app.exe`**: Xiph `libopus` (BSD-3-Clause, C99) encoding and decoding 50 stereo 48 kHz frames (1.0 second) of a multi-tone chord, measuring time-aligned SNR and correlation, submitting decoded PCM to WinMM `waveOut`, and drawing the original vs decoded waveform card via Win32 GDI.

All three libraries compiled cleanly with `zig c++` / `zig cc` (`x86_64-windows-gnu`, `-O2`) and ran on the first attempt with zero HLE errors and zero leaked COM objects. No changes to `crates/al-hle/` or `crates/al-runtime/` were required.

## Test Results

### 1. `meshopt_d3d12_viewer_app.exe` (meshoptimizer, MIT, D3D12 3D)

- Compiled all `meshoptimizer/src/*.cpp` sources with `zig c++` (`-std=c++17`, `-O2`) and HLSL SM5.0 shaders (`vs_mesh`, `ps_mesh`) with `fxc.exe`.
- Ran under `al-run` (`llvmpipe`, Wayland swapchain, `640x480`, `exit_code=0`, `hle_calls=208`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `presented=4`, `quad_fallbacks=0`, `wall=337.15ms`, `alsc_hits=2`).
- Mesh optimization stats:
  - `raw_verts=2048 raw_tris=4096 opt_verts=2048`
  - `acmr_before=1.016 acmr_after=0.759` (vertex cache optimization)
  - `simp_tris=2048 simp_err=0.002629` (50% triangle reduction via `meshopt_simplify`)
  - `meshlets=43 valid_bounds=43` (`meshopt_buildMeshlets` + `meshopt_computeMeshletBounds`)
- CPU `READBACK` check: `full_px=9681 simp_px=9622 meshlet_px=9697 meshlet_buckets=16` (`readback_ok=1`).
- Capture PNG (`meshopt_d3d12_viewer_app.png`, `640x480`, `sha256=73191eb7b51f95f6`) was visually inspected: sharp coral full-poly torus on the left, teal 50% simplified LOD torus in the center, and vibrant 43-meshlet-colored torus on the right with smooth directional shading and clean framing.

### 2. `jolt_3d_physics_app.exe` (JoltPhysics, MIT, Multi-Threaded 3D Physics)

- Compiled 127 real `JoltPhysics` C++17 sources (including `ObjectStream/SerializableObject.cpp` for `JPH::GetRTTIOfType`) with `zig c++` (`-std=c++17`, `-O2`, `-DNDEBUG`, `-DJPH_CROSS_PLATFORM_DETERMINISTIC`, `-fno-rtti`, `-fno-exceptions`).
- Ran under `al-run` with `JobSystemThreadPool` using 3 Win32 worker threads:
  - `relocs=5562`, `seh_entries=5809`, `imports=174` (`unresolved=0`), `hle_calls=45615`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`.
  - `JOLT_STATS ticks=120 threads=3 crates=10 moved=5 max_disp=0.306 contacts=28 ball=(-2.07,0.61,-0.09) finite=1`.
- Repeatability and threadpool teardown test (5 consecutive runs):
  - Run 1: `rc=0 wall=258.37ms`, `moved=5 max_disp=0.306 contacts=28 ball=(-2.07,0.61,-0.09) finite=1`
  - Run 2: `rc=0 wall=237.94ms`, bit-identical stats
  - Run 3: `rc=0 wall=239.09ms`, bit-identical stats
  - Run 4: `rc=0 wall=239.79ms`, bit-identical stats
  - Run 5: `rc=0 wall=239.40ms`, bit-identical stats
  - Zero deadlocks, zero crashes, clean threadpool shutdown on all 5 runs.
- Capture PNG (`jolt_3d_physics_app.png`, `640x480`) was visually inspected: clean navy status header, isometric floor slab, 4-row shaded crate pyramid, and red colliding sphere positioned accurately after impact.

### 3. `libopus_audio_app.exe` (Xiph libopus, BSD-3-Clause, 48 kHz Stereo + WinMM)

- Compiled 140 real `libopus` C99 sources (`CELT_SOURCES`, `SILK_SOURCES`, `SILK_SOURCES_FLOAT`, `OPUS_SOURCES`, `OPUS_SOURCES_FLOAT`) with `zig cc` (`-O2`, `-DOPUS_BUILD`, `-DHAVE_LRINTF`, `-DHAVE_LRINT`, `-DVAR_ARRAYS`, `-DUSE_ALLOCA=0`, `-DFLOATING_POINT`, `-DFLOAT_APPROX`).
- Ran under `al-run`:
  - `exit_code=0`, `hle_calls=150`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `winmm.dll=6`, `wall=889.85ms`.
  - `LIBOPUS_STATS frames=50 total_bytes=16127 avg_bytes=322.5 lookahead=312 snr_db=35.40 corr=0.99986 waveout_rc=0`.
- Capture PNG (`libopus_audio_app.png`, `640x480`) was visually inspected: crisp teal header and side-by-side vertical comparison of the original 220+440 Hz stereo waveform (coral) and the time-aligned decoded waveform (teal).

## Regression Suite (10 Standard Apps)

- `7zFM`: `sha256=a33a16ffb6d066dc` (event-loop timeout `124` after PNG capture)
- `Notepad3`: `sha256=1039bcb503800e46` (event-loop timeout `124` after PNG capture)
- `CactusViewer`: `rc=0`, `sha256=1dd7182b09092002`, `hle_errors=0`, `live_com_leaked=17`, `presented=4`, `wall=3534.87ms`
- `sqlite3_win32_browser`: `sha256=b1f17f4868905aec`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` (event-loop timeout `124` after PNG capture)
- `comctl32_inspector`: `rc=0`, `sha256=afacc6e5f831f0f8`, `hle_errors=0`, `live_com_leaked=0`, `wall=3984.60ms`
- `d3d12_imgui_workstation`: `rc=0`, `sha256=df4839aa9cb1db58`, `hle_errors=0`, `live_com_leaked=0`, `presented=14`, `wall=2781.47ms`
- `d3d12_mesh_shader_scene`: `rc=0`, `sha256=4ec3ecd37ed86011`, `hle_errors=0`, `live_com_leaked=0`, `presented=6`, `wall=1778.92ms`
- `d3d12_dxr_pipeline_scene`: `rc=0`, `sha256=3556f49e175bcc01`, `hle_errors=0`, `live_com_leaked=0`, `presented=4`, `wall=2453.17ms`
- `zig_mt_workstation`: `rc=0`, `sha256=ec5c41998c09668d`, `hle_errors=0`, `live_com_leaked=0`, `wall=2229.71ms`
- `audio_decoders_probe`: `rc=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0`, `wall=1888.69ms`

## Verification

- WSL `cargo fmt --all -- --check`: PASS (`FMT_OK`)
- WSL `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed` in `0.04s`)
- Windows `xtask policy`: PASS (`1162 files scanned`)
- Windows `xtask devlog-check`: PASS (`48 progress/trace files validated`)
