# Entry 580: M12 D3D12 Multi-Mip Descriptor-Table Array and Win32 Job Objects / Console Buffers

## Summary

Wave 71 tested two new Win64 C++ guest apps end-to-end under `al-run` (Lavapipe/Vulkan):

1. `d3d12_guest_bindless_mips_app.exe` verified a 4-texture shader-visible `CBV_SRV_UAV` descriptor-table array where every `64x64` texture carries 3 mip levels (`64x64`, `32x32`, `16x16`) uploaded via `CopyTextureRegion` (12 subresources, non-zero `SubresourceIndex` values `0`, `1`, `2`), plus a 4-slice 256-byte-aligned constant buffer ring (`1024 B`) uploaded from `UPLOAD` to `DEFAULT` via `CopyBufferRegion`.
2. `win32_child_process_console_app.exe` exercised `CreatePipe`, `SetHandleInformation`, `CreateProcessW`, Job Objects (`CreateJobObjectW`, `SetInformationJobObject`, `QueryInformationJobObject`), and Console Screen Buffers (`CreateConsoleScreenBuffer`, `SetConsoleScreenBufferSize`, `WriteConsoleOutputCharacterW`, `ReadConsoleOutputCharacterW`, `GetConsoleScreenBufferInfo`).

## What Changed

- **Job Object limit storage and query round-trip (`crates/al-hle/src/win64_os_ext/cli_batch2_ext.rs`):**
  Previously `SetInformationJobObject` accepted limit buffers without storing them, and `QueryInformationJobObject` zeroed the output buffer. Each `JobObjectEntry` now stores `basic_limit_info`, `extended_limit_info` (mirroring the leading 64-byte `BasicLimitInformation`), `ui_restrictions`, and `cpu_rate_control`, so limit flags such as `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` (`0x2000`) round-trip accurately. Added headless unit test `job_object_extended_limit_roundtrips`.
- **Console Screen Buffer backing storage and new exports (`crates/al-hle/src/win64_os_ext/cli_batch_ext.rs`, `crates/al-hle/src/win64_os_ext/godot_kernel32_batch6.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`):**
  Added sparse character cell storage (`BTreeMap<(i16, i16), u16>`) to `ConsoleBufferState`, implemented and registered `kernel32.dll!WriteConsoleOutputCharacterW` and `kernel32.dll!ReadConsoleOutputCharacterW`, pruned out-of-bounds cells on `SetConsoleScreenBufferSize`, and updated `GetConsoleScreenBufferInfo` to report the per-buffer size, cursor, window rect, and attributes for handles created by `CreateConsoleScreenBuffer`. Added headless unit test `console_screen_buffer_write_read_and_size_roundtrip`.

## Verification

- `d3d12_guest_bindless_mips_app.exe`: passed 4/4 readback pixel checks on first run (`Q0_T0_MIP0=(220,40,40,255)`, `Q1_T1_MIP1=(30,190,220,255)`, `Q2_T2_MIP2=(230,50,180,255)`, `Q3_T3_MIP1=(245,190,50,255)`), `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `quad_fallbacks=0`, `non_black_px=262144` (`sha256=e92563e948600053`), visually verified.
- `win32_child_process_console_app.exe`: passed 11/12 checks (`get_module_filename`, `create_pipe`, `set_handle_info_non_inherit_read`, `create_job_object`, `set_job_info_kill_on_close`, `query_job_info_roundtrip flags=0x2000`, `create_console_screen_buffer`, `set_console_screen_buffer_size`, `write_console_output_char_w written=17`, `read_console_output_char_w read=17 text=[AL_W71_CONSOLE_OK]`, `get_console_screen_buffer_info size=80x25`). `create_process_child` returned `ERROR_ACCESS_DENIED` (`err=5`), which matches the intentional sandbox policy in `bgfx_wgpu_100.rs` (only ConPTY launches using `PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE` are permitted to spawn host processes).
- Re-verified all 10 standard desktop and audio regressions under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w71/reg/`:
  - `7zFM`, `Notepad3`, and `sqlite3_win32_browser` (`SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`) captured valid frames.
  - `CactusViewer` (`exit_code=0`, `hle_errors=0`, `presented=4`, `quad_fallbacks=0`), `comctl32_inspector` (`exit_code=0`, `hle_errors=0`), `d3d12_imgui_workstation` (`exit_code=0`, `presented=14`, `quad_fallbacks=0`), `d3d12_mesh_shader_scene` (`exit_code=0`, `presented=6`), `d3d12_dxr_pipeline_scene` (`exit_code=0`, `presented=4`), `zig_mt_workstation` (`exit_code=0`), and `audio_decoders_probe` (`exit_code=0`, `xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`) all passed cleanly.
- All built artifacts and captures are stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w71/`.
