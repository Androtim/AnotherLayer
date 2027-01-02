# Entry #980: GameInput Device Discovery, Focused Keyboard Fallback & ALR2 UAV-in-SRV Range Match

**Date:** 2027-01-02
**Branch:** `feat/entry980-gameinput-device-and-alr2-uav-range`
**Milestone:** GameInput Device Enumeration, Keyboard Input Fallback & ALR2 Compute Binding Resolution

## Root Cause

1. **ALR2 compute UAV binding rejected by SRV-declared descriptor-table range (`crates/al-hle/src/d3d12_com.rs`):**
   In `build_bound_slots_for_pso`, `sb.kind == 4` (`StorageBuffer` UAV) required `range.range_type == 1` (`UAV`). When an `"ALR2"` shader's root signature declared a descriptor-table slot as `range_type == 0` (`SRV`) while the live replayed descriptor at that slot was a `UAV`, the range check failed and the binding fell back to a dummy buffer.

2. **Missing `IGameInputDevice` COM object and `RegisterDeviceCallback` discovery (`crates/al-hle/src/audio_input_com.rs`):**
   Windows applications importing `GameInput.dll` often discover controllers through `IGameInput::RegisterDeviceCallback` (vtable slot 9) and query `IGameInputReading::GetDevice` (vtable slot 6). Previously, `RegisterDeviceCallback`, `GetNextReading` (slot 5), and `GetPreviousReading` (slot 6) returned `E_NOTIMPL`, `StopCallback`/`UnregisterCallback` were no-ops, and `IGameInputReading::GetDevice` wrote `null`.

3. **No focused keyboard-to-gamepad fallback for `GameInput` (`crates/al-hle/src/audio_input_com.rs`):**
   `IGameInputReading::GetGamepadState` only reflected physical XInput hardware (`Win32XInputPoller`), leaving desktop users without a physical controller attached unable to drive `GameInput` button or stick inputs.

## Fix

1. **ALR2 UAV-in-SRV descriptor-table range fallback (`crates/al-hle/src/d3d12_com.rs`):**
   - After exact `UAV` (`range_type == 1`) range matching fails for an `"ALR2"` shader's `sb.kind == 4` binding, added a fallback pass matching `range_type == 0` (`SRV`) ranges when `resolve_descriptor_entry_for_kind` succeeds on the live descriptor entry (so real `UAV` descriptors promote to live bindings while `SRV` descriptors are never misbound as `UAV`).

2. **`IGameInputDevice` COM vtable, `RegisterDeviceCallback`, and `GetNextReading`/`GetPreviousReading` (`crates/al-hle/src/audio_input_com.rs`):**
   - Added `AudioInputComKind::GameInputDevice` with a 22-slot `GameInput.h` v0 `IGameInputDevice` vtable, `GetDeviceInfo` returning a static `GameInputDeviceInfo` (with `GameInputGamepadInfo` and `"Virtual Gamepad"` display name), `GetDeviceStatus` returning `GAMEINPUT_DEVICE_CONNECTED`, and `GetBatteryState` zeroing output.
   - Exposed a singleton-identity virtual `IGameInputDevice` per bridge (`acquire_virtual_gamepad_device_com`) with atomic `IUnknown` refcounting and zero COM leaks, returned (`AddRef`'d) from `IGameInputReading::GetDevice`.
   - Implemented `IGameInput::RegisterDeviceCallback` (slot 9) with the exact 8-parameter Win64 v0 ABI, storing a unique non-zero token, invoking the callback immediately on enumeration (`GameInputAsyncEnumeration` / `GameInputBlockingEnumeration`) with `currentStatus = GameInputDeviceConnected` (`1`) and `previousStatus = 0`, and releasing the temporary borrowed device ref afterward.
   - Implemented `IGameInput::StopCallback` (slot 12) and `IGameInput::UnregisterCallback` (slot 13) to track and remove registered callback tokens cleanly.
   - Implemented `IGameInput::GetNextReading` (slot 5) and `IGameInput::GetPreviousReading` (slot 6) to zero the output pointer and return `GAMEINPUT_E_READING_NOT_FOUND` (`0x838A0001`), matching standard `GameInput` ring-buffer polling loops.

3. **Focused-window keyboard-to-gamepad fallback (`crates/al-hle/src/audio_input_com.rs`):**
   - Added `map_keyboard_keys_to_gameinput_state` mapping `Enter`/`Space` -> `A`, `Escape`/`Backspace` -> `B`, `X`/`Y` -> `X`/`Y`, `Q`/`E` -> `LeftShoulder`/`RightShoulder`, Arrow keys -> D-pad, `W`/`A`/`S`/`D` -> left thumbstick `[-1.0, 1.0]`, and `Tab`/`M` -> `View`/`Menu`.
   - Gated Win32 `GetAsyncKeyState` polling behind both `keyboard_fallback_enabled` and `GetForegroundWindow` / `GetWindowThreadProcessId` == `GetCurrentProcessId`, activating only when physical XInput is neutral or absent so physical controllers keep priority and background/headless unit tests never see desktop keypresses.

4. **Unit tests (`crates/al-hle/src/d3d12_com_alr2_tests.rs`, `crates/al-hle/src/audio_input_com.rs`):**
   - Added `entry980_alr2_cs_uav_binding_resolves_through_srv_declared_range`.
   - Added unit tests in `audio_input_com::tests` covering `IGameInputDevice` vtable ABI, `RegisterDeviceCallback`, `GetDevice`, `GetNextReading`/`GetPreviousReading`, `StopCallback`/`UnregisterCallback`, and focused keyboard-to-gamepad fallback priority and focus gating.

## Verification

- **Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo test -p al-hle --lib audio_input`: PASS (5 passed, 0 failed, including the 2 new `IGameInput` device/keyboard tests).
  - `cargo test -p al-hle --lib alr2`: PASS (17 passed, 0 failed).
  - `cargo test -p al-hle --lib d3d12_com`: PASS (70 passed, 0 failed).
- **WSL Linux (`-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-hle --lib audio_input -j 3`: PASS (9 passed, 0 failed).
  - `cargo test -p al-hle --lib alr2 -j 3`: PASS (17 passed, 0 failed).
  - `cargo test -p al-hle --lib d3d12_com -j 3`: PASS (70 passed, 0 failed).
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
