# Linux evdev black-box check for 045e:0b12

The Microsoft Xbox Controller reported bus `0006` and VID:PID `045e:0b12`
via `xone-gip-gamepad` on Nobara Linux 44, kernel `7.3.8-201.nobara.fc44.x86_64`.
Both `ABS_Z` and `ABS_RZ` reported a range of `0..=1023`.

With `layout=xbox-letters`, the tester tapped X twice and then Y once.
The public poller reported two press/release cycles for mask `0x4000`,
followed by one for `0x8000`.

This result supports the Linux UAPI letter aliases `BTN_X` (`0x133`) and
`BTN_Y` (`0x134`) for this device. The codes are inferred from the poller's
mapping. The test recorded no raw events and covers no other VID:PID.

## Direct rumble probe over USB

On 17 December 2026 at commit `d4c9cb6`, the tester confirmed a USB cable
connection with the driver, bus and kernel above. Discovery found one pad
and no virtual duplicate. The opened gamepad reported `FF_RUMBLE` and 16
effect slots in total. Both confirmed probe runs returned 0.

On the second run, each active channel received 16,384 out of 65,535.
The probe logged the following call completion times since confirmation.

| Channels | Start | Explicit stop |
| --- | ---: | ---: |
| Left | 0 ms | 250 ms |
| Right | 750 ms | 1,000 ms |
| Both | 1,500 ms | 1,750 ms |

Effect release succeeded. The tester felt all three pulses, a clear difference
between channels and immediate silence after each stop. These observations
cover this wired setup only. Bluetooth and motor resolution remain unverified.

## Win64 guest over USB

On the same setup, a generated PE64 guest used XInput 1.4 on slot 0 at
25% per active channel. Times below are host call completions measured
from worker startup. The tester reported motor response separately.

- **First hold (`897a55c`, exit 4).** The tester felt continuous vibration
  for three seconds without polling, then left, silence while disabled and
  right, with immediate stops. The tester needed more time for the final
  input check and missed the two-second window. Stop and erase completed
  at 10,008 ms.
- **Second hold (`71bbeca`, exit 0).** Six renewals preceded the first
  stop at 3,001 ms. Disable stopped left at 4,251 ms. Only right resumed
  at 5,255 ms. With six seconds to prepare and six to release, the guest
  verified A and the left stick before, during and after the final pulse
  at 14,011–16,012 ms. The tester confirmed feeling it.
- **Guest exit (`a9cb1c0`, exit 0).** Both channels started at 0 ms and
  renewed at 500 ms. Without a guest zero command, stop and erase completed
  at 750 ms on `ExitProcess`. The tester felt vibration stop immediately.
- **Unplug (`71bbeca`, exit 0).** At 1,605 ms the stop and erase attempt
  on the disconnected device failed with `ENODEV`. Cleanup also failed.
  The same event number returned. The trace showed no start during the
  reconnect and input checks. A fresh command started both channels at
  14,034 ms. Stop and erase succeeded at 14,284 ms. The tester confirmed
  silence on reconnect, a short pulse and silence again.

**USB retest after fixes (`b1af9ac`).** All three runs exited 0. The first
hold stopped at 3,001 ms. In the exit test, playback renewed at 500 ms and
stop and erase completed at 750 ms. After unplugging, generation 1 returned
`ENODEV` on renewal at 1,500 ms and again on cleanup. Generation 2 reused
the same event number. Its first start was at 14,033 ms, with stop and
erase at 14,283 ms. The tester confirmed vibration and immediate stops,
including at guest exit. After reconnecting, the pad stayed silent until
the short pulse and fell silent again afterward.
