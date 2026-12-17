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
