# Linux input probe

The synthetic self-test is portable. Live gamepad checks require little-endian
64-bit Linux on x86_64 or aarch64.

Run the self-test and list gamepads without opening any event nodes.
The probe prints results to the terminal. Each live run repeats the self-test
before opening the selected device. For the standalone build, run
`./al-evdev-probe` from its directory. From a source checkout, use Cargo.

```sh
cargo run -p al-hle --bin al-evdev-probe
```

If discovery finds a gamepad, copy the command after `[next]` to test it.
For a custom live check, use a listed gamepad and a positive duration in whole seconds.
Replace `eventN` with its actual node, or omit `--device` for the first gamepad.
The session needs read access to that node. Prefer a per-device ACL.
For the standalone build, use `./al-evdev-probe --live 10 --device /dev/input/eventN`.

```sh
cargo run -p al-hle --bin al-evdev-probe -- --live 10 --device /dev/input/eventN
```

Move the sticks, squeeze both triggers and tap buttons. Each gamepad button
change prints immediately, for example `[button] X down (0x4000)` followed by
`[button] X up (0x4000)`. Check the name against the button you pressed.
Compare the device calibration with the mapped startup state and final XInput
state. The observed button mask and axis ranges include startup and every
complete report, so a released button still appears in `buttons_seen`.
Startup seeds one runtime packet and does not count as a report.
Zero reports means no complete update arrived during the interval.
Try moving a control before diagnosing a failure.

The probe exits with **0** on success, including a self-test with no gamepad
or a live session with an idle device. It returns **1** for a test failure,
a requested live check with no accessible gamepad, or a device error.
Invalid arguments return **2**.

## Optional rumble test

Only `--rumble` can start the motors in this probe. It requires a terminal
for both input and output and read/write access to the gamepad. The driver
must expose `EV_FF`, `FF_RUMBLE` and a positive effect capacity on that same
node. Capacity is the total number of slots. An upload can still fail if
all slots are in use.

1. Connect just the pad you want to test. Run discovery again before each
   attempt. Substitute the listed event number for `N` in this read-only
   check for each candidate.

   ```sh
   readlink -f /sys/class/input/eventN/device
   ```

   If the path contains `/devices/virtual/input/`, the node is virtual.
   Stop if you see a virtual copy, cannot resolve the path or cannot identify
   a single physical pad. Resolve the mapping before continuing. Identical
   pads can share a name and VID/PID. Keep the resolved paths private.
2. Replace `eventN` below with the current number. The probe never picks a
   default pad for rumble. Run this separately from `--live` and `--keyboard`.

   ```sh
   cargo run -p al-hle --bin al-evdev-probe -- --rumble --device /dev/input/eventN
   ```

3. Check the name, bus and VID/PID read from the opened node. Hold the pad.
   Type `yes` and press Enter only if the identity matches. Any other reply
   or EOF cancels before upload (exit 1). A noninteractive run exits with 2.
4. Expect left (strong), right (weak), then both at 25% for 250 ms each.
   The probe sends an explicit stop after each pulse and waits at least
   500 ms between pulses. If vibration persists, interrupt with Ctrl+C,
   disconnect or power off the pad if necessary, and investigate before
   retrying.

Exit 0 means the commands succeeded. Times show when the start and stop
calls returned, in milliseconds since confirmation. Record what you felt
for each pulse, whether the channels differed and whether vibration stopped.
Check USB and Bluetooth separately. Driver support can vary by connection.

## Reading the calibration line

Discovery requires `BTN_SOUTH` and either a left stick, a two-axis D-pad hat
or all four digital D-pad buttons. A stickless pad can therefore qualify.

Gamepad mode excludes keyboards and mixed keyboard/gamepad nodes, even with
an explicit `--device`. Discovery checks sysfs capabilities. The probe and
GameInput recheck the opened device with `EVIOCGBIT` before querying held
keys or reading events. Any advertised key code from 1 through 255
disqualifies a node except `KEY_MUTE`, `KEY_VOLUMEDOWN`, `KEY_VOLUMEUP`,
`KEY_RECORD`, `KEY_BACK` and `KEY_HOMEPAGE`.
This can exclude pads with other media keys.

- `EVIOCGABS` marks the driver's inclusive minimum and maximum. `fallback`
  marks a default range for an absent or unusable axis. That axis starts neutral.
- `ABS_X/Y` and `ABS_RX/RY` are the left and right sticks. `ABS_HAT0X/Y`
  and `BTN_DPAD_*` drive the D-pad.
- The left trigger uses `ABS_HAT2Y` if advertised, otherwise `ABS_Z`.
  The right trigger independently prefers `ABS_HAT2X` over `ABS_RZ`.
  When a side lacks a calibrated analog range, its digital button
  (`BTN_TL2` or `BTN_TR2`) can register a full press.
- `layout=positional` maps south/east/west/north to A/B/X/Y.
- `layout=xbox-letters` maps `BTN_X` (`BTN_NORTH`, `0x133`) to X and
  `BTN_Y` (`BTN_WEST`, `0x134`) to Y. This layout was
  [verified on hardware](../specs/linux-evdev-045e-0b12.md) for
  `045e:0b12`. The [Xbox 360 USB controller](https://usb-ids.gowdy.us/read/UD/045e/028e)
  (bus `0003`, `045e:028e`) is assumed to use the same letter aliases.
  Only synthetic tests cover that ID. Other devices use the positional layout.

## GameInput integration

On Linux, `AudioInputComBridge::new` enables gamepad polling on GameInput
reading requests. The bridge updates up to four runtime slots and returns
the first connected slot. For synthetic tests, use
`AudioInputComBridge::with_hardware_polling(recorder, input, false)` to
read only the injected state. The probe runs independently of the bridge.

## Optional keyboard test

**The selected keyboard delivers system-wide input even when the probe lacks
focus.** Avoid typing sensitive information during the test. The probe opens
the device read-only without grabbing it, so other applications can still
receive keystrokes. Choose the node explicitly and start with all keys released.

List event numbers and names from sysfs without opening any input nodes.

```sh
grep -H . /sys/class/input/event*/device/name
```

For example, if the keyboard name appears under
`/sys/class/input/event7/device/name`, use `/dev/input/event7`. If names
overlap, check `ls -l /dev/input/by-id/*-event-kbd` and use the numeric
event target of the chosen link. Confirm the number before running the probe.
For the standalone build, use
`./al-evdev-probe --keyboard --device /dev/input/event7 --live 5`.

```sh
cargo run -p al-hle --bin al-evdev-probe -- --keyboard --device /dev/input/event7 --live 5
```

This probe starts neutral and maps arrows to the D-pad, Space to A, Escape to B
and Enter to Start. It counts only mapped presses and releases, publishes
changes at report boundaries and ignores repeats. It prints aggregate gamepad
state without logging raw keystrokes. If synchronization is lost, release all
controls and restart the test. Keyboard mode is local to this diagnostic.
