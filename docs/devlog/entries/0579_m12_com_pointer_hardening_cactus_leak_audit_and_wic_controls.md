# Entry 0579: M12 COM Pointer Hardening, CactusViewer Leak Audit, and Win32 WIC/DirectWrite/Controls Suite

Date: 2026-12-22
Branch: `entry579-m12-com-pointer-hardening-cactus-leak-audit-and-wic-controls`
Base: `6f7bce4`

## Summary

This entry finishes the canonical `x86_64` user-address pointer audit across the remaining COM modules in `al-hle`, audits `CactusViewer`'s `live_com_leaked=17` exit count, adds a new Win64 C++ verification suite for WIC PNG decoding, DirectWrite text layout metrics, and classic Win32 controls, fixes missing `EDIT` selection/replace messages in `al-runtime`, and re-verifies all 10 standard desktop and audio regressions.

## 1. COM Canonical-Pointer Hardening (`crates/al-hle/src/`)

Following Entry #578 (`xaudio2_com.rs`), every guest pointer validation helper across the remaining five COM modules now enforces both the lower bound (`>= 0x10000`) and the canonical `x86_64` user-address upper bound (`<= 0x0000_7FFF_FFFF_FFFF`):

- `d3d11_com.rs`: added `MAX_VALID_GUEST_PTR` and enforced `(MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR)` in `is_valid_ptr` and `is_valid_mut_ptr`.
- `d2d1_com.rs`: added `MAX_VALID_GUEST_PTR` and enforced the full range in `is_valid_ptr` and `is_valid_mut_ptr`.
- `dcomp_com.rs`: added `MAX_VALID_GUEST_PTR` and enforced the full range in `is_valid_ptr` and `is_valid_mut_ptr`.
- `dstorage_com.rs`: added `MIN_VALID_GUEST_PTR`, `MAX_VALID_GUEST_PTR`, `is_valid_guest_addr`, `is_valid_ptr`, and `is_valid_mut_ptr`, and updated `valid_obj`, `read_utf16_cstr`, `read_utf8_cstr`, and memory source/destination checks in request enqueueing.
- `d3d12_com.rs`: added `MIN_VALID_GUEST_PTR`, `MAX_VALID_GUEST_PTR`, `is_valid_guest_addr`, `is_valid_guest_addr_u64`, `is_valid_ptr`, and `is_valid_mut_ptr`, and updated all 25 raw `0x10000` pointer checks (including `valid_obj`, `iunknown_release_impl`, `raw_iunknown_add_ref`/`release`, `obj_set_private_data*`, guest string/bytecode readers, PSO stream/library checks, descriptor/pageable arrays, command signature args, and RT state object descriptors).

Added headless-CI-safe unit tests (`non_canonical_high_guest_ptrs_rejected`) to all five modules verifying `null`, `0x1000`, `0x645f_3fa8_0000_0000`, and `0xFFFF_8000_0000_0000` are rejected cleanly without faulting.

## 2. `CactusViewer` `live_com_leaked=17` Audit

Traced `CactusViewer.exe` (`--max-frames 3 --trace-out cactus_trace.json`, `exit_code=0`, `hle_errors=0`). The `live_com_leaked=17` count reported at exit comes exclusively from `D3D12ComBridge::leaked_com_object_count()`.

Exact `D3D12ComBridge` allocations observed in the trace:

- 13 `ID3DBlob` objects created by `d3dcompiler_47.dll!D3DCompile` (13 calls)
- 1 `DxgiAdapter3` from `d3d11.dll!IDXGIDevice::GetAdapter`
- 1 `DxgiAdapter3` from `d3d11.dll!IDXGIDevice::GetParent`
- 2 `DxgiFactory4` from `dxgi.dll!IDXGIAdapter::GetParent`
- 1 `DxgiSwapChain3` from `dxgi.dll!IDXGIFactory4::CreateSwapChain`

Total created on `D3D12ComBridge`: 18 objects (1 released before `ExitProcess(0)` after `--max-frames 3`, leaving 17 live). Auditing `d3d11_com.rs` (`GetAdapter`/`GetParent`), `d3d12_com.rs` (`IDXGIAdapter::GetParent`, `CreateSwapChain`), and `d3dcompiler.rs` (`D3DCompile`) confirmed every allocation starts with `ref_count = 1` with no extra `AddRef` bugs in `al-hle`. No artificial exit cleanup was added.

## 3. Win32 WIC PNG + DirectWrite + Classic Controls Suite

Added `win32_wic_dwrite_controls_app.exe` under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w70/` exercising:

1. **WIC PNG decode (`windowscodecs.dll`)**: `CoCreateInstance(CLSID_WICImagingFactory)` decodes a generated valid 2x2 RGBA PNG via `CreateDecoderFromFilename`, `GetFrame(0)`, `GetSize`, and `CopyPixels`, verifying exact pixel colors `(255,0,0,255)`, `(0,255,0,255)`, `(0,0,255,255)`, `(255,255,0,255)`.
2. **DirectWrite (`dwrite.dll`)**: `DWriteCreateFactory`, `CreateTextFormat`, `CreateTextLayout`, and `GetMetrics` returning `w=301.3 h=41.9 lines=2`.
3. **Classic `EDIT`**: `WM_SETTEXT`, `EM_SETSEL`, `EM_REPLACESEL`, `WM_GETTEXT`.
4. **Classic `LISTBOX`**: `LB_ADDSTRING` (x3), `LB_GETCOUNT` (`3`), `LB_SETCURSEL(1)`, `LB_GETCURSEL` (`1`), `LB_GETTEXT(1)` (`"Bravo"`).
5. **Classic `COMBOBOX`**: `CB_ADDSTRING` (x3), `CB_GETCOUNT` (`3`), `CB_SETCURSEL(2)`, `CB_GETCURSEL` (`2`).
6. **Classic `SCROLLBAR`**: `SetScrollInfo` and `GetScrollInfo` verifying `nMin=10`, `nMax=210`, `nPage=25`, `nPos=75`.

### Bug Found & Fixed

On the first run, 5/6 checks passed and `EDIT` failed (`expected 'Hello AnotherLayer', got 'Hello World'`) because `crates/al-runtime/src/linux64_exec.rs` did not handle `EM_GETSEL` (`0x00B0`), `EM_SETSEL` (`0x00B1`), or `EM_REPLACESEL` (`0x00C2`). Added `linux_edit_selections()` with UTF-16-safe `normalize_edit_sel` and `edit_replace_sel_utf16` helpers, reset selection on `WM_SETTEXT`, and added unit test `edit_control_sel_and_replace_utf16` in `linux64_exec/tests.rs`.

After rebuilding `al-run`, `win32_wic_dwrite_controls_app.exe` passed **6/6** (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=680.86ms`). Visually inspected `win32_wic_dwrite_controls_app.png`: all 6 green PASS cards, the 2x2 WIC-decoded RGBA swatch drawn with `StretchDIBits`, and the rendered `EDIT`, `LISTBOX`, `COMBOBOX`, and `SCROLLBAR` controls look crisp.

## 4. Standard Regressions (10/10)

Ran `run_regressions_w70.sh` against the rebuilt WSL `al-run`:

| Target | Result | Key Telemetry |
| --- | --- | --- |
| `7zFM` | rc=124 (loop) | PNG captured (`a33a16ffb6d066dc`) |
| `Notepad3` | rc=124 (loop) | PNG captured (`1039bcb503800e46`) |
| `CactusViewer` | rc=0 | `hle_errors=0`, `presented=4`, `quad_fallbacks=0`, `live_com_leaked=17`, `wall=595.16ms` |
| `sqlite3_win32_browser` | rc=124 (loop) | `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | rc=0 | `hle_errors=0`, `live_com_leaked=0`, `wall=539.43ms` |
| `d3d12_imgui_workstation` | rc=0 | `hle_errors=0`, `presented=14`, `quad_fallbacks=0`, `live_com_leaked=0`, `wall=709.46ms` |
| `d3d12_mesh_shader_scene` | rc=0 | `hle_errors=0`, `presented=6`, `quad_fallbacks=0`, `live_com_leaked=0`, `wall=370.91ms` |
| `d3d12_dxr_pipeline_scene` | rc=0 | `hle_errors=0`, `presented=4`, `quad_fallbacks=0`, `live_com_leaked=0`, `wall=581.94ms` |
| `zig_mt_workstation` | rc=0 | `hle_errors=0`, `live_com_leaked=0`, `wall=679.25ms` |
| `audio_decoders_probe` | rc=0 | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0` |

## 5. Verification Checks

- WSL `cargo fmt --all -- --check`: passed
- WSL `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: passed
- WSL `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: passed
- WSL `cargo test -p al-runtime --lib edit_control_sel_and_replace_utf16`: passed
- WSL `cargo test -p al-hle --lib -q`: passed (0 failures, 0 faults)
- Windows `xtask policy` and `xtask devlog-check`: passed
