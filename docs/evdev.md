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

## Win64 XInput keystrokes on Linux

`XInputGetKeystroke` polls the gamepads even if the guest never calls
`XInputGetState`. Pass a slot from 0 to 3 or `XUSER_INDEX_ANY` for the
oldest available event across all slots. The runtime orders presses and
releases by the time it processes each report and repeats by their due
time. It reads pads in slot order during a poll, so the order across pads
can differ from the physical order. A successful call returns one event
and its slot. A connected slot with no event returns `ERROR_EMPTY`.
A disconnected slot returns `ERROR_DEVICE_NOT_CONNECTED`. As with
`XInputGetState`, the runtime starts with a virtual controller in slot 0.

Each complete evdev report can produce presses and releases. This also
applies when GameInput reads several reports in one poll. The runtime
maps all 32 [controller keys](https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_keystroke).
Triggers activate above 30 on the calibrated 0 to 255 scale. Outside its
circular dead zone, each stick selects the nearest of eight directions.
A direction change releases the old key before it presses the new one.

AnotherLayer starts repeats after 500 ms and reports them at most once
per key every 100 ms. A repeat sets both `KEYDOWN` and `REPEAT`. Missed
repeats do not accumulate. Each slot stores up to 64 changes. On overflow,
the runtime compares the current keys with the last keys it reported to
the guest. This preserves the final state but can skip intermediate taps.

Disconnecting a controller or disabling XInput clears its pending events.
When the guest enables XInput again, held keys count as fresh presses.

### Test a physical controller

On Linux x86_64, connect one physical gamepad. Run discovery with
`cargo run -p al-hle --bin al-evdev-probe`. Follow only step 1 of the
[optional rumble test](#optional-rumble-test) to rule out virtual copies.
Note the device node and name. Then run the Win64 test below. It needs no
GPU. The trace shows the device binding. The test never starts the motors.

```sh
AL_RUMBLE_TRACE=1 cargo test -p al-runtime --lib keystroke_smoke::linux_xinput_keystroke_live -- --ignored --nocapture --test-threads=1
```

After `READY`, complete these steps within 120 seconds.

1. Hold A for two seconds and release it.
2. Press and release each trigger separately.
3. Press and release a direction on the D-pad.
4. Tilt each stick and let it return to center.

The guest reports each completed action. It prints `PASS` after it sees
all six inputs, a repeat for A, matching releases and an empty queue on
one slot. Match the `CONNECTED user` number to `bound slot` in the trace.
Make sure the event node matches the one from discovery. If the trace
only says `input only`, record the name from discovery for that node.
If the node, slot or generation changes, or the binding is unclear,
repeat discovery and the test. A slot number alone cannot identify a pad.

## Win64 XInput rumble on Linux

The runtime tries read/write access when it binds each of the four gamepad
slots. If that fails, it tries read-only access for the lifetime of that
binding. Input still works without rumble. The same opened gamepad must
provide the capabilities listed under [Optional rumble test](#optional-rumble-test).
A separate force feedback node or `FF_PERIODIC` alone cannot provide this
output. The driver determines support regardless of the controller brand.

`XInputSetState` maps left to strong and right to weak. The worker starts
a one-second effect and renews it every 500 ms, even without input polling.
Losing window focus does not automatically stop rumble. To stop it, the
guest can set both motors to zero or call `XInputEnable(false)`. Disabling
also makes XInput reads neutral. Enabling resumes the latest request for
the same binding.
A replacement pad starts silent. Guest exit stops and removes effects.
GameInput reading stays independent. Trigger motors and GameInput device
output are outside this path.

For a physical pad, XInput 1.3 and 1.4 report `0xffff` for both motor fields
when output is available and zero for both otherwise. These values describe
the interface. Motor resolution and channel separation may vary. XInput
9.1.0 keeps fixed capabilities. A virtual slot can advertise both motors,
and a connected slot can accept a request without physical output.

## Manual Win64 guest test

First complete the [direct probe](#optional-rumble-test). From a Linux
x86_64 checkout, build the local PE64 test guest without running it.

```sh
cargo test -p al-runtime --lib generate_rumble_smoke -- --ignored
```

Check that one test ran. **The following runs start motors without a
confirmation prompt.** Before each run, repeat discovery and the
[read-only sysfs check](#optional-rumble-test). Proceed only with one
clearly identified physical pad and no virtual copies. The guest uses slot 0.
Hold the pad and watch the terminal. Run one case at a time.
If vibration persists, interrupt with Ctrl+C and disconnect or power off
the pad as needed. Investigate before continuing.

### Hold and change channels

```sh
AL_RUMBLE_TRACE=1 cargo run -p al-runtime --bin al-run -- --exec target/rumble-smoke.exe --no-gpu --guest-args hold
```

Expect both channels at 25% for three seconds without polling, then a stop.
Check for left alone, one second of silence while disabled, then right alone.
Release all controls for the two-second baseline. At the prompt, press
and hold the button mapped to **XInput A** and tilt the left stick beyond
its dead zone. Keep both in position through six seconds of silence and
the two-second pulse that follows. At the stop prompt, release A and center
the stick. The guest checks both again six seconds later.

### Exit during playback

```sh
AL_RUMBLE_TRACE=1 cargo run -p al-runtime --bin al-run -- --exec target/rumble-smoke.exe --no-gpu --guest-args exit
```

The guest requests both channels at 25% and exits after 750 ms without
sending zero. Match the physical binding, `start` and `stop + erase` at
exit by slot and generation in the host trace. Feel for vibration and an
immediate stop at exit. **Physical verification is incomplete if any of
this evidence is missing**, even with exit code 0. Discovery alone cannot
guarantee access. Check for open or snapshot failures and messages about
a virtual slot without physical output.

### Disconnect and reconnect

```sh
AL_RUMBLE_TRACE=1 cargo run -p al-runtime --bin al-run -- --exec target/rumble-smoke.exe --no-gpu --guest-args unplug
```

Disconnect during vibration within five seconds. Wait for the reconnect
prompt, then reconnect within 30 seconds with A released and the stick
centered. At the next prompt, hold **XInput A** and tilt the left stick
beyond its dead zone for at least six seconds. The pad should stay silent
until the announced 250 ms pulse, then stop. Expect a new generation
on reconnect even if the slot and event numbers stay the same. A late
cleanup message for the old generation belongs to the disconnected pad.

Read the guest's `[exec]` exit code. **0** means the API and guest checks
passed. **1** means an XInput call failed, **2** an invalid mode, **3**
missing motor capabilities, **4** an unverified disconnect, reconnect or
input change, and **5** a failed terminal write. Repeat unverified cases.
Compare the host trace of starts, renewals and stops with what you felt.
Diagnostics are asynchronous and best effort. A slow destination or process
exit can drop lines. A missing line cannot tell you whether the pad vibrated.
Report driver, connection, timing and stop behavior separately. Omit serial
numbers, local paths and raw input data.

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
