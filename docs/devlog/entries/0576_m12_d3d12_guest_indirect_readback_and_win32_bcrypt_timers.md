# Entry 0576: M12 Win64 Guest D3D12 ExecuteIndirect + PlacedHeap + Readback and Win32 BCrypt / Timers / Locale / VEH Suite

## Summary

Wave 67 built and executed two new native Win64 C++ test applications under `al-run --exec` on `llvmpipe` Vulkan without modifying `crates/al-hle/`, `crates/al-runtime/`, or `Cargo.toml`/`Cargo.lock` (both applications passed on the first run with zero errors and zero leaked COM objects), and re-verified the 10 standard desktop and audio regression targets.

## New Verification Apps (Stored Under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w67`)

1. **`d3d12_guest_indirect_readback_app.exe`** (compiled with `zig c++ -target x86_64-windows-gnu` and `fxc.exe` SM 5.0 shaders)
   - Creates a `D3D12_HEAP_TYPE_DEFAULT` heap via `ID3D12Device::CreateHeap` and places a `512x512` `R8G8B8A8_UNORM` render-target texture inside it via `CreatePlacedResource`.
   - Builds a command signature (`CreateCommandSignature`) combining 8x 32-bit root constants (color + NDC rectangle) and `D3D12_INDIRECT_ARGUMENT_TYPE_DRAW`.
   - Draws four colored quadrants via `ExecuteIndirect` into the placed render target, copies the result both into the `IDXGISwapChain3` backbuffer and into a `D3D12_HEAP_TYPE_READBACK` buffer via `CopyTextureRegion`, waits on `ID3D12Fence::SetEventOnCompletion`, maps the readback buffer on CPU, and checks exact RGBA pixel values across all four regions.
   - Result: exit code `0`, `hle_calls=40`, `hle_errors=0`, `quad_fallbacks=0`, `live_com_leaked=0`, `presented=2`.
   - Readback verification:
     - `Q0_RED (128,128)`: got `(255,51,51,255)` vs expected `(255,51,51,255)` `[PASS]`
     - `Q1_GREEN (384,128)`: got `(51,217,76,255)` vs expected `(51,217,77,255)` `[PASS]`
     - `Q2_BLUE (128,384)`: got `(51,115,255,255)` vs expected `(51,115,255,255)` `[PASS]`
     - `Q3_AMBER (384,384)`: got `(255,199,38,255)` vs expected `(255,199,38,255)` `[PASS]`
   - Visual inspection of `d3d12_guest_indirect_readback_app.png`: four crisp solid quadrants (red, green, blue, amber) on a dark slate background with no corruption or clipping.

2. **`win32_crypto_timers_locale_app.exe`** (compiled with `zig c++ -target x86_64-windows-gnu`)
   - Exercises Win32 CNG (`bcrypt.dll`): `BCryptOpenAlgorithmProvider` (`SHA256`, `RNG`), `BCryptGetProperty` (`HashDigestLength == 32`), `BCryptCreateHash` / `BCryptHashData` / `BCryptFinishHash` matching NIST SHA-256 of `"abc"` (`ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad`), and `BCryptGenRandom` returning distinct non-zero blocks.
   - Exercises waitable timers and clocks: `CreateWaitableTimerW`, `SetWaitableTimer` (`-200000`, 20 ms relative), `WaitForSingleObject` (`elapsed=21.5ms`), `GetTickCount64` and `QueryPerformanceCounter`/`Frequency` monotonic checks, and `GetSystemTimePreciseAsFileTime` -> `FileTimeToSystemTime` -> `SystemTimeToFileTime` round-trip (`diff=9011` 100 ns units, within millisecond truncation).
   - Exercises Unicode and locale: `MultiByteToWideChar` / `WideCharToMultiByte` round-trip for ASCII, accented Latin, CJK, and 4-byte UTF-8 emoji surrogate pairs, plus `MB_ERR_INVALID_CHARS` rejecting invalid UTF-8; `CompareStringOrdinal` case-sensitive (`1`) and case-insensitive (`2`); `GetUserDefaultLocaleName` (`en-US`, length `6`).
   - Exercises vectored exception chaining: two handlers registered via `AddVectoredExceptionHandler` where the first returns `EXCEPTION_CONTINUE_SEARCH` and the second catches `RaiseException(0xE0005760)` and returns `EXCEPTION_CONTINUE_EXECUTION`, confirming exact order `[1,2]` and clean `RemoveVectoredExceptionHandler` teardown.
   - Result: `10/10` checks passed, exit code `0`, `hle_calls=569`, `hle_errors=0`, `live_com_leaked=0`.
   - Visual inspection of `win32_crypto_timers_locale_app.png`: clean warm summary card with 10 readable green `PASS` badges and matching detail text.

## Regression Verification (10 Targets)

All 10 standard desktop and audio regression targets passed without regressions (`hle_errors=0`, `quad_fallbacks=0`, `audio_decoders_probe` `wav_eq_flac=1`).
- `7zFM`: GDI capture OK (`sha256=a33a16ffb6d066dc`, message loop timeout exit `124`).
- `Notepad3`: GDI capture OK (`sha256=1039bcb503800e46`, message loop timeout exit `124`).
- `CactusViewer`: exit `0`, `hle_calls=6312`, `hle_errors=0`, `quad_fallbacks=0`, `live_com_leaked=17` (unchanged), `sha256=1dd7182b09092002`.
- `sqlite3_win32_browser`: `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec`.
- `comctl32_inspector`: exit `0`, `hle_calls=240`, `hle_errors=0`, `live_com_leaked=0`, `sha256=afacc6e5f831f0f8`.
- `d3d12_imgui_workstation`: exit `0`, `hle_calls=26456`, `hle_errors=0`, `quad_fallbacks=0`, `live_com_leaked=0`, `sha256=df4839aa9cb1db58`.
- `d3d12_mesh_shader_scene`: exit `0`, `hle_calls=104`, `hle_errors=0`, `quad_fallbacks=0`, `live_com_leaked=0`, `sha256=4ec3ecd37ed86011`.
- `d3d12_dxr_pipeline_scene`: exit `0`, `hle_calls=138`, `hle_errors=0`, `quad_fallbacks=0`, `live_com_leaked=0`, `sha256=3556f49e175bcc01`.
- `zig_mt_workstation`: exit `0`, `hle_calls=863`, `hle_errors=0`, `live_com_leaked=0`, `sha256=7b96f7e3fca22f11`.
- `audio_decoders_probe`: exit `0`, `hle_calls=899`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`.

## Why It Matters

These tests confirm end-to-end Win64 guest behavior across two core subsystems without adding new crates or patching workarounds: D3D12 placed-heap render targets combined with `ExecuteIndirect` root-constant draws and fence-synchronized CPU readback, and everyday Win32 services covering CNG cryptography, waitable timers, UTF-8/UTF-16 conversion, locale comparison, and chained vectored exception handling.
