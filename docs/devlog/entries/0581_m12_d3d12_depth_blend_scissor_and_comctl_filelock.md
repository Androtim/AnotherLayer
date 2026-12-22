# Entry 581: M12 D3D12 Depth/Stencil, Alpha Blend, Scissor Clipping and Win32 Common Controls / File Locking Suite

## Summary

Wave 72 tested two new Win64 C++ guest apps end-to-end under `al-run` (Lavapipe/Vulkan):

1. `d3d12_guest_depth_blend_scissor_app.exe` rendered four quadrants onto a `512x512` `R8G8B8A8_UNORM` render target paired with a `D24_UNORM_S8_UINT` depth-stencil view heap, using a real vertex buffer and `DXGI_FORMAT_R32_UINT` index buffer (`IASetIndexBuffer` + `DrawIndexedInstanced`):
   - Depth test (`COMPARISON_FUNC_LESS`): drew a nearer green quad (`z=0.3`) before an overlapping farther red quad (`z=0.7`), confirming the nearer green pixels remained intact inside the overlap while the outer rim turned red.
   - Stencil masking (`OMSetStencilRef(1)` + `STENCIL_OP_REPLACE` -> `COMPARISON_FUNC_EQUAL`): wrote stencil `1` into an inner square with color writes disabled, then drew a full-quadrant cyan pass gated by `stencil == 1`, confirming inside pixels were cyan and outside pixels stayed clear color.
   - Alpha blending (`SRC_ALPHA` / `INV_SRC_ALPHA`): drew an opaque blue base `(0, 0, 200, 255)` followed by a 50% red overlay `(200, 0, 0, 128)`, confirming blended pixels matched `(100, 0, 100, 255)`.
   - Scissor rect clipping (`RSSetScissorRects`): restricted the scissor rect to the left half of the quadrant while drawing a full-quadrant yellow quad, confirming the left half was yellow and the right half stayed clear color.
2. `win32_comctl_filelock_app.exe` exercised `comctl32.dll` (`InitCommonControlsEx`, `msctls_trackbar32`, `msctls_progress32`, `SysTabControl32`, `SysListView32`, `SysTreeView32`) and Win32 file locking, truncation, metadata, and directory enumeration (`CreateFileW`, `WriteFile`, `LockFileEx`, `UnlockFileEx`, `SetFilePointerEx`, `SetEndOfFile`, `GetFileSizeEx`, `GetFileInformationByHandle`, `GetFileAttributesExW`, `FindFirstFileW`, `FindNextFileW`), then rendered a GDI summary window.

## What Changed

- **TreeView `TVM_GETCOUNT` and `TVM_DELETEITEM` handling (`crates/al-runtime/src/linux64_exec.rs`):**
  `TVM_INSERTITEMA` (`0x1100`) and `TVM_INSERTITEMW` (`0x1132`) already stored inserted items in `linux_treeview_states()`, and the control drew them properly, but `TVM_GETCOUNT` (`0x1105`) and `TVM_DELETEITEM` (`0x1101`) fell through to `DefWindowProcW` and returned `0`. Added handlers so `TVM_GETCOUNT` returns the live item count and `TVM_DELETEITEM` deletes either all items (for null or `TVI_ROOT`) or a target item handle along with its descendants. Added headless unit test `treeview_tvm_getcount_and_deleteitem` in `crates/al-runtime/src/linux64_exec/tests.rs`.

## Verification

- `d3d12_guest_depth_blend_scissor_app.exe`: passed 9/9 CPU readback pixel checks on first run (`clear_tl=(24,28,36,255)`, `depth_near_green=(30,200,60,255)`, `depth_far_red_rim=(220,40,40,255)`, `stencil_inside_cyan=(30,200,220,255)`, `stencil_outside_clear=(24,28,36,255)`, `blend_red_over_blue=(100,0,100,255)`, `blend_base_blue_rim=(0,0,200,255)`, `scissor_left_yellow=(230,210,40,255)`, `scissor_right_clear=(24,28,36,255)`), `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `quad_fallbacks=0`, `wall=278.80ms` (`sha256=ac47fe5913a19118`), visually verified.
- `win32_comctl_filelock_app.exe`: initially failed 1/14 (`TreeView_TVM_COUNT: count=0`, expected `3`). After adding `TVM_GETCOUNT` and `TVM_DELETEITEM`, all 14/14 checks passed (`InitCommonControlsEx`, `Trackbar_TBM_POS=42`, `Progress_PBM_POS=325`, `TabControl_TCM count=3 sel=2`, `ListView_LVM_COUNT=4`, `TreeView_TVM_COUNT=3`, `File_Write128`, `File_LockFileEx`, `File_UnlockFileEx`, `File_Truncate64=64`, `File_Extend96=96`, `File_GetInfoByHandle=96`, `File_GetAttributesExW=96`, `File_FindFirstNext count=2`), `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, visually verified.
- Re-verified all 10 standard desktop and audio regressions under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w72/reg/`:
  - `7zFM`, `Notepad3`, `sqlite3_win32_browser` (`SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`), `CactusViewer` (`exit_code=0`, `presented=4`, `quad_fallbacks=0`), `comctl32_inspector` (`exit_code=0`), `d3d12_imgui_workstation` (`exit_code=0`, `presented=14`, `quad_fallbacks=0`), `d3d12_mesh_shader_scene` (`exit_code=0`, `presented=6`), and `d3d12_dxr_pipeline_scene` (`exit_code=0`, `presented=4`) all matched Wave 71 capture SHA256 hashes identically.
  - `zig_mt_workstation` (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`) and `audio_decoders_probe` (`exit_code=0`, `xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`) passed cleanly.
- All built artifacts and captures are stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w72/`.
