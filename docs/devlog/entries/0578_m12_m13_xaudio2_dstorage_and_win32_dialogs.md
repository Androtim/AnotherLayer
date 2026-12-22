# Entry 0578 - M12+M13 Core Engine Depth: Win64 Guest XAudio2 Callbacks/Submix, DirectStorage File Queue, and Win32 Subclassing/Timers/Dialogs

- **Date:** 2026-12-22
- **Branch:** `entry578-m12-m13-xaudio2-dstorage-and-win32-subclass-timers-dialogs`
- **Artifacts:** `/mnt/d/AnotherLayer-cache/wsl-test-apps/w69` (zero external crates added)

## What Was Built and Verified

Built three standalone Win64 C++ guest test executables with `zig c++ -target x86_64-windows-gnu` and ran them under `al-run` on WSL with software rendering:

1. **XAudio2 Multi-Voice + Submix + `IXAudio2VoiceCallback` (`xaudio2_multivoice_callback_app.exe`):**
   - Loads `xaudio2_9.dll` dynamically via `LoadLibraryW` + `GetProcAddress("XAudio2Create")`.
   - Creates a mastering voice, a stereo 48 kHz submix voice (`SetVolume(0.5f)` / `GetVolume`), and two source voices routed through the submix voice with real C++ `IXAudio2VoiceCallback` vtables.
   - Submits stereo 48 kHz 16-bit PCM sine buffers (2,400 frames each) with `XAUDIO2_END_OF_STREAM`, adjusts source volume (`0.75f`) and frequency ratio (`1.25f`), polls `GetState` until drained, verifies `OnBufferStart`, `OnBufferEnd`, and `OnStreamEnd` callbacks with matching buffer contexts (`0x1001`, `0x2002`), and destroys all voices cleanly.
   - Result: **17/17 checks passed**, `s1(q=0, played=2400, start=1, end=1, eos=1, ctx=0x1001)`, `s2(q=0, played=2400, start=1, end=1, eos=1, ctx=0x2002)`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=191.98ms`.

2. **DirectStorage File Batch Queue (`dstorage_guest_queue_app.exe`):**
   - Writes a 64 KiB patterned binary fixture (`dstorage_fixture.bin`), opens it with `IDStorageFactory::OpenFile` using a relative path, and creates an `IDStorageQueue1` targeting memory reads.
   - Enqueues three distinct `(offset, size)` requests (`0/4096`, `16384/12288`, `49152/16384`) plus `EnqueueSetEvent` on a `CreateEventW` handle, calls `Submit()`, waits with `WaitForSingleObject`, checks `RetrieveErrorRecord` (`FailureCount == 0`, `FirstFailureHResult == S_OK`), and verifies byte-for-byte equality across all three buffers before closing and releasing all objects.
   - Result: **12/12 checks passed**, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=160.95ms`.

3. **Win32 Window Subclassing, Timers, Cross-Thread Messages, and Modal Dialogs (`win32_window_msg_dialog_app.exe`):**
   - Verifies `SetWindowLongPtrW(hwnd, GWLP_WNDPROC, ...)` subclassing + `CallWindowProcW` chaining (`sub=1 orig=2 ret=1777`).
   - Verifies `SetTimer(20ms)` delivering `WM_TIMER` ticks and `KillTimer` cleanup (`tid=7 ticks=2 kill=1`).
   - Spawns a worker thread calling `PostMessageW(hwnd, WM_APP + 1, 0x1234, 0x5678)` and synchronous `SendMessageW(hwnd, WM_APP + 2, 40, 2)` returning `42`.
   - Runs a modal `DialogBoxIndirectParamW` dialog verifying `WM_INITDIALOG` `lParam == 99` and `EndDialog(hDlg, 4242)` returning `4242`.
   - Paints a Win32 GDI summary card with five green PASS badges (`win32_window_msg_dialog_app.png`), visually inspected via `read_file`.
   - Result: **6/6 checks passed**, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=394.32ms`.

## Bug Fixed

During initial `xaudio2_multivoice_callback_app.exe` bring-up, passing an unpacked `XAUDIO2_VOICE_SENDS` struct caused a shifted `p_sends` pointer (`0x645f_3fa8_0000_0000`) to enter `al_hle::xaudio2_com::read_send_list` and trigger a host SIGSEGV because `is_valid_ptr` and `is_valid_mut_ptr` in `crates/al-hle/src/xaudio2_com.rs` only checked the lower bound (`>= 0x10000`) and did not reject non-canonical high addresses above `0x0000_7FFF_FFFF_FFFF` on x86_64.

- Updated `is_valid_ptr` and `is_valid_mut_ptr` in `crates/al-hle/src/xaudio2_com.rs` to enforce `MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR` (`0x10000..=0x0000_7FFF_FFFF_FFFF` on `x86_64`).
- Updated the test app structs to match Windows SDK `xaudio2.h` `#pragma pack(push, 1)` layout.
- Added headless unit test `entry578_send_list_rejects_non_canonical_pointer` confirming `CreateSourceVoice` rejects non-canonical `p_sends` pointers with `E_POINTER` instead of faulting.

## Verification

- **WSL checks:**
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: `1 passed; 0 failed`
  - `cargo test -p al-hle --lib -q`: `1040 passed; 0 failed; 1 ignored` (11.46s, parallel)
- **10 standard desktop and audio regressions (Wave 69):**
  - `7zFM`: captured `a33a16ffb6d066dc`
  - `Notepad3`: captured `1039bcb503800e46`
  - `CactusViewer`: `exit_code=0`, `hle_errors=0`, `presented=4`, `quad_fallbacks=0`, `sha256=1dd7182b09092002`
  - `sqlite3_win32_browser`: `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec`
  - `comctl32_inspector`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `sha256=afacc6e5f831f0f8`
  - `d3d12_imgui_workstation`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=14`, `quad_fallbacks=0`, `sha256=df4839aa9cb1db58`
  - `d3d12_mesh_shader_scene`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=6`, `quad_fallbacks=0`, `sha256=4ec3ecd37ed86011`
  - `d3d12_dxr_pipeline_scene`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=4`, `quad_fallbacks=0`, `sha256=3556f49e175bcc01`
  - `zig_mt_workstation`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `sha256=4a32a28b1bed7f12`
  - `audio_decoders_probe`: `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`
