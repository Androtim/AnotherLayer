# Relative mouse input on Linux

A Win64 application can register the mouse on a Wayland window and read movement even
when the cursor stays at the same position. A live DXGI swapchain must own the
window. The compositor must offer [relative pointer v1](https://wayland.app/protocols/relative-pointer-unstable-v1).
The guest receives the compositor's unaccelerated deltas. Hardware counts can
differ. The bridge keeps fractional units until they add up to a whole unit.

## Optional camera mode

Pointer lock defaults to off. To allow it for one application session, run

```sh
AL_WAYLAND_POINTER_LOCK=1 al-run --exec /path/to/application.exe
```

Press Escape to release the pointer. The application also receives the key. After Escape
or a compositor unlock, leave camera mode and enter it again to request a new
lock. A compositor can leave a request pending indefinitely.

The compositor must also support [pointer constraints v1](https://wayland.app/protocols/pointer-constraints-unstable-v1).
AnotherLayer requests a one-shot lock only for a window with both pointer and
keyboard focus. It uses these application signals together.

- The mouse registration follows focus or targets this window.
- The [ShowCursor](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-showcursor) counter is negative.
- The [ClipCursor](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-clipcursor) rectangle in screen coordinates matches exactly one visible, non-minimized window.

This is a heuristic. A smaller clip region or ambiguous geometry leaves the
pointer free. SetCapture does not request a lock. The bridge never warps the
pointer or changes its host cursor image. It cancels pending and confirmed locks
when the application clears the clip, shows the cursor or unregisters the mouse. Loss of
focus, device or protocol, window destruction and guest exit also release it.

## Win64 behavior

[RegisterRawInputDevices](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-registerrawinputdevices)
accepts up to 256 records per call. The last valid mouse registration (usage
page 1, usage 2) selects the receiving window. A null target follows focus.
An explicit target can be another window in the same guest. Hidden or minimized
sources send no raw input. Repeating an identical registration preserves
fractional motion. RIDEV_REMOVE
requires a null target. A failed batch leaves prior registrations intact.

RIDEV_NOLEGACY suppresses classic mouse messages when the focused source can
deliver relative motion, the three mouse buttons and both wheel axes. Without
the relative extension, the classic path stays active and there are no raw
packets. X11 keeps its existing mouse path. RIDEV_CAPTUREMOUSE requires
RIDEV_NOLEGACY. RIDEV_INPUTSINK and RIDEV_EXINPUTSINK require an explicit
target and cannot be combined. These flags and RIDEV_DEVNOTIFY do not enable
background input, host capture or device notifications. Only foreground input
is available.

Use [GetRawInputData](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getrawinputdata)
for the current WM_INPUT. Call DefWindowProc after processing it.
[GetRawInputBuffer](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getrawinputbuffer)
drains whole records from the calling thread's remaining queue in arrival
order. Each mouse record occupies 48 bytes. If the guest also registers
[raw keyboard input](linux-keyboard.md#raw-keyboard-input), the same buffer
can include 40-byte keyboard records. A size query reports the size of the
first record. A message removed by GetMessage or PeekMessage remains
readable by handle and leaves the buffer.

The bridge limits relative motion when 4,096 window events await delivery.
The guest queue holds up to 1,024 raw packets per session across both classes.
The last 64 slots are for key and button transitions. Each admitted press
reserves space for its release. Motion, wheel and keyboard repeat packets
can be dropped to keep that space available. Under pressure, a new mouse
button press can replace unobserved motion or wheel data for the same target.
It can also replace a complete unobserved click. A peek or a handle read
protects the packet from this eviction. If there is no eligible packet to
discard and the new press cannot reserve a release slot, both edges use the
classic path. The bridge keeps the last 128 removed packets that still await
cleanup across both classes. The limits and the foreground restriction are
project choices.

When the application changes its registration, the bridge first delivers input
that the previous Present collected. Hiding or minimizing the window cancels
the lock. If the Wayland socket cannot send the release, the client waits up
to 50 ms for write access. If that fails, it shuts down this window's Wayland
connection so the compositor can release the pointer even if the guest stops
polling. This can close the window.
