# Entry 0448: M12+M13 Wave 21 (7zFM Virtual ListView & Callback Rows, D3D12 DispatchIndirectCounted, and Official Raylib 5.5 Shaders/Textures)

Date: 2026-12-21
Branch: `entry448-m12-m13-wave21-7zfm-lvs-ownerdata-d3d12-indirect-counted-apps` (base `3ae3d96`)

## Summary

Wave 21 closes both follow-up items from Entries #444 and #445 and verifies 6 diverse native Win64 software apps live on CPU-only WSL Lavapipe Vulkan 1.4 (Wayland/WSLg), alongside all 8 prior Wayland and audio regression checks:

1. **Unmodified `7zFM.exe` (7-Zip File Manager) + Standalone `lv_ownerdata_probe.exe`**: fixed subclassed common-control `GWLP_WNDPROC` forwarding and implemented `SysListView32` virtual list (`LVS_OWNERDATA`, `LVM_SETITEMCOUNT`) and `LPSTR_TEXTCALLBACK` (`-1`) support with `WM_NOTIFY` `LVN_GETDISPINFOW`/`LVN_GETDISPINFOA` callbacks carrying `item.lParam`. `7zFM.exe` went from a completely blank white main panel to showing all 4 real distinct root items (`Computer`, `Documents`, `Network`, `\\.`) live.
2. **D3D12 GPU-Driven Counted Indirect Dispatch (`d3d12_counted_indirect.exe`)**: wired `crates/al-hle/src/d3d12_com.rs` `ExecuteIndirect` for `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH` with a non-null `pCountBuffer` to emit `D3d12ExecCommand::DispatchIndirectCounted` (added to `al-rhi` in Entry #444), and verified partial counts, over-max clamping, zero-count suppression, non-zero `> 256` offsets (`arg_off=276`, `cnt_off=268`), and padded `stride=16` from GPU-written buffers in the same command list.
3. **4 Additional Unmodified Official Raylib 5.5 C Examples (OpenGL / Wayland)**: `shaders_postprocessing.exe`, `shaders_deferred_render.exe`, `shaders_basic_pbr.exe`, and `textures_image_processing.exe` compiled with Zig 0.15.2 `cc` (`x86_64-windows-gnu`) from official Raylib 5.5 sources.

Only `crates/al-hle/src/d3d12_com.rs`, `crates/al-runtime/src/linux64_exec.rs`, and this devlog were edited. `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and all PR #89/#90 guarded files (`crates/al-hle/src/lib.rs`, `tls13.rs`, `websocket.rs`, `win64_os_ext/mod.rs`, `gui_apps_batch15.rs`, `winhttp_ext.rs`, `linux64_exec/symbol_table.rs`, `linux64_exec/tests.rs`) were left untouched.

## Root Causes & Fixes Landed

1. **Subclassed Built-In Common Controls (`crates/al-runtime/src/linux64_exec.rs`)**
   - `7zFM.exe` subclasses its `SysListView32` via `SetWindowLongPtrW(GWLP_WNDPROC, ...)` and forwards unhandled messages via `CallWindowProcW(old_proc, ...)`. Previously, `SetWindowLongPtrW` returned `0`, causing `CallWindowProcW(0, ...)` to silently drop every `LVM_*` message.
   - Extracted built-in child-control dispatch into `dispatch_builtin_control_message` + `builtin_control_wndproc`, returning `builtin_control_wndproc` as `prev` when subclassing (or querying `GWLP_WNDPROC` on) a built-in control class and restoring cleanly on unsubclass.
   - Extended `linux_control_parent_and_id` to fall back to `linux_child_windows()` (not just `linux_dialogs()`) so top-level Win32 child controls receive `parent`/`ctrl_id` for `WM_NOTIFY` and `dirty_paint_hwnds`.
   - Scoped unmeasured `Toolbar` auto-docking (`rh <= 4 -> 28`) to `parent == root` so collapsed child-panel `ReBarWindow32` strips (`rh = 0`) never paint over sibling controls.

2. **`SysListView32` Virtual List & Callback Text (`crates/al-runtime/src/linux64_exec.rs`)**
   - Added `LVM_SETITEMCOUNT` (`0x102F`), `LVM_GETITEMW`/`A` (`0x104B`/`0x1005`), `LVM_SETITEMW`/`A` (`0x104C`/`0x1006`), `LVM_GETCOLUMNA`/`W` (`0x1019`/`0x105F`), `LVM_SETCOLUMNA`/`W` (`0x101A`/`0x1060`), `LVM_GETCOLUMNWIDTH`/`LVM_SETCOLUMNWIDTH`, `LVM_GETNEXTITEM`, `LVM_SETITEMSTATE`/`LVM_GETITEMSTATE`, `LVM_GETSELECTEDCOUNT` (`0x1032`), `LVM_GETEXTENDEDLISTVIEWSTYLE`/`LVM_SETEXTENDEDLISTVIEWSTYLE`, `LVM_GETTOPINDEX`, `LVM_GETCOUNTPERPAGE`, `LVM_ENSUREVISIBLE`/`LVM_REDRAWITEMS`/`LVM_UPDATE`, and `WM_NOTIFYFORMAT` (`NFR_UNICODE = 2`).
   - Disambiguated overlapping `DTM_FIRST` / `LVM_FIRST` message numbers `0x1005` (`DTM_SETFORMATA` vs `LVM_GETITEMA`) and `0x1032` (`DTM_SETFORMATW` vs `LVM_GETSELECTEDCOUNT`) by control class.
   - Added safe `LPSTR_TEXTCALLBACK` (`usize::MAX`) guards so callback pointers are never dereferenced, stored per-row `item_params` (`lParam`) and callback flags, and implemented `query_listview_dispinfo_text` (re-entrancy guarded) sending `WM_NOTIFY` `LVN_GETDISPINFOW`/`A` with `LVIF_TEXT | LVIF_PARAM` and reading back guest-supplied `pszText` (supporting both in-place buffer writes and guest pointer replacement).
   - Fixed `is_none_or` usage for MSRV `1.80.0` compatibility.

3. **D3D12 `DispatchIndirectCounted` Routing (`crates/al-hle/src/d3d12_com.rs`)**
   - Routed `RecordedD3d12Op::ExecuteIndirect` for `D3d12IndirectArgKind::Dispatch` when `count_res_id.is_some_and(|id| id != 0)` into `D3d12ExecCommand::DispatchIndirectCounted`, preserving `arg_offset + action_offset`, `count_buf_id`, `count_offset`, `max_count`, and `sig.byte_stride.max(12)`. Kept the existing `count_res_id == None` path unchanged.

## Wave 21 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Details | Result & Visual Notes |
| --- | --- | --- |
| `7zFM.exe` | Unmodified official 7-Zip File Manager x64 | Improved from blank white panel (`05d5dab4f4e60e7a`) to all 4 real distinct root rows (`Computer`, `Documents`, `Network`, `\\.`) populated via `LVN_GETDISPINFOW` with `lParam` (`87593068f0c24c10` / `a33a16ffb6d066dc`). Follow-up note: the top-level unmeasured `ToolbarWindow32` (`y=0..28`) still overlaps the `Name` header strip at `y=2..24`. |
| `lv_ownerdata_probe.exe` | Native C Win32 `LVS_OWNERDATA` + `LVM_SETITEMCOUNT` + `LVM_GETITEMW` (`720x320`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `OWNERDATA_CHECK count=8 get_ok=1 disp_calls=1 row2='shaders_postprocessing.exe'`, `sha256=70bfc13a9f3a6f97`. Visually verified all 8 virtual rows x 3 columns crisp with alternating stripes. |
| `d3d12_counted_indirect.exe` | Native C++ D3D12 compute + `ExecuteIndirect` Dispatch + `pCountBuffer` + present (`960x540`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=6`, `wall=125.66ms`, `D3D12_COUNTED_INDIRECT_RESULT partial=2(exp=2) clamped=6(exp=6) zero=0(exp=0) arg_off=276 cnt_off=268 stride=16 fails=0`, `non_black_px=518400`, `sha256=a9517d5e0dfbbe3d`. Visually verified solid green pass banner, 2 green tiles, 6 blue tiles, and 0 red tiles. |
| `shaders_postprocessing.exe` | Unmodified official Raylib 5.5 `examples/shaders/shaders_postprocessing.c` (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=190.05ms`, `non_black_px=358404`, `sha256=a3ddd8ca18aa48ae`. Visually verified crisp 3D church model with stained glass windows at 585 FPS after copying real `resources/` (symlinks outside app dir were skipped by VFS). |
| `shaders_deferred_render.exe` | Unmodified official Raylib 5.5 `examples/shaders/shaders_deferred_render.c` (`800x450`, MRT G-buffer) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=323.17ms`, `non_black_px=360000`, `sha256=4d7efa3e0f026441`. Visually verified MRT G-buffer deferred scene with 3 point lights and lit cubes at 196 FPS. |
| `shaders_basic_pbr.exe` | Unmodified official Raylib 5.5 `examples/shaders/shaders_basic_pbr.c` (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=511.26ms`, `non_black_px=201308`, `sha256=94f0cdacc082a92c`. Visually verified normal-mapped car and cobblestone floor lit by 4 dynamic colored point lights at 99 FPS. |
| `textures_image_processing.exe` | Unmodified official Raylib 5.5 `examples/textures/textures_image_processing.c` (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=206.26ms`, `non_black_px=358207`, `sha256=1a4577facd25216f`. Visually verified crisp parrots image and all 9 filter buttons. |

## Regression Re-Verification (8 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `sha256=1039bcb503800e46` (identical to Wave 20, re-verified post-`parent == root` fix). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `sha256=663ba0ddcb921fc5` (identical to Wave 20). |
| `nuklear_gdi.exe` | PASS | `sha256=132e864593a426a1` (identical to Wave 20). |
| `libui_drawtext.exe` | PASS | `sha256=902bce8fc9b2d50e` (identical to Wave 20). |
| `sqlite3_win32_browser.exe` | PASS | `SQLITE3_VFS_CHECK ... fails=0`, `SQLITE3_UI_DONE fails=0`, `sha256=fbc721efcefa7c82`. Visually verified crisp header, treeview, 6-column/10-row report table, EDIT box, and 3-part statusbar. |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=5`, `non_black_px=970830`, `sha256=09a64fc0ca8a0dfada`. |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `frames=12`, `tiles=48`, `wait_all_ok=12`, `srw_reads=52`, `vprotect=OK`, `sha256=3899d69b8d5e1337` (identical to Wave 20). |
| `audio_decoders_probe.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`851` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- WSL disk usage (`df -h /`): `83G` used, `873G` available (`9%` used)
