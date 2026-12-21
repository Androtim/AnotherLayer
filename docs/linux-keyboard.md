# Win64 keyboard input on Linux

To run the launcher from your source checkout, use the repository root.

```sh
cargo run -p al-runtime --bin al-run -- --exec /path/to/application.exe
```

If you installed the version you want to test, use
`al-run --exec /path/to/application.exe`.

The guest needs a live DXGI window with keyboard focus. The swapchain report
shows `LinuxWayland` or `LinuxXcb` and `headless_fallback=false`. A headless
guest can still test posted messages and explicit layout queries.

For text fields, call [TranslateMessage](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-translatemessage)
once per retrieved message before dispatch. The call leaves the message
unchanged and queues any character for the same window. It returns nonzero
for the four ordinary and system key messages, even on release or for an
arrow key. Other messages return zero. Translating a key twice can generate
text twice. Reading or dispatching a key alone never requests text.

For camera controls, use key messages or poll the key state. Escape also
cancels a pending or active [Wayland pointer lock](wayland-mouse.md).
The guest still receives Escape. The bridge reads events for its own
windows. It uses no global keyboard hooks or physical input device files.

## Positions, layouts and characters

A physical position has a Windows make code. The key message carries the low
scan byte and the extended flag for E0 keys. The virtual key depends on the
layout. For example, scan 0x15 gives Z on standard German and Y on US. Scan
0x2C gives Y and Z respectively. A release keeps the virtual key of the
original press even after a group change or guest layout activation.

Num Lock and Pause share scan byte 0x45 in key messages. The bridge follows
the [Microsoft scan table, note 3](https://learn.microsoft.com/en-us/windows/win32/inputdev/about-keyboard-input#scan-codes)
for legacy window messages. Pass the original message lParam to
GetKeyNameTextW. With scan byte 0x45, bit 24 selects `Num Lock` when
set and `Pause` when clear.

MapVirtualKey mode 0 returns 0x45 for both keys, so that byte alone
cannot distinguish them. Mode 4 returns 0xE11D for Pause and 0xE045
for Num Lock. In the reverse direction, AnotherLayer keeps its legacy
mapping for modes 1 and 3. Both 0x45 and 0xE11D give VK_PAUSE. Use
0xE045 for VK_NUMLOCK.

The Linux window code in `al-rhi` captures the symbol, dead-key flag, layout
and lock state as it handles each event. This preserves Shift+A when both
keys go down and up in one dispatch.
[XKB](https://xkbcommon.org/doc/current/group__state.html) resolves the active group and
modifiers. The Win32 layer in `al-hle` owns pending accents.

| Host map | Internal layout | Behavior |
| --- | --- | --- |
| Standard German, English (US), French | 0x0407, 0x0409, 0x040C | Use the corresponding Windows position mapping and XKB text. |
| Usable map without a recognized Windows layout | `u16::MAX` | Keep XKB text for supported positions. Use US positions for virtual keys. |
| Missing or unusable map | 0 | Fall back to the built-in US position and character mapping. |

These internal identifiers describe the input source. The bridge checks both
the XKB group name and the unshifted letters at AD01, AD06 and AB01. This
recognizes common layouts but cannot identify every variant or custom mapping.
Unknown physical positions may be ignored.

The guest's layout handle (HKL) follows this priority.

1. An explicit nonzero HKL in MapVirtualKeyEx or ToUnicodeEx selects the
   mapping for that call only. It does not activate a layout.
2. ActivateKeyboardLayout selects a thread layout. A process selection
   updates existing thread selections and supplies the default for other
   threads. An explicit selection remaps incoming positions using the
   built-in tables, even if the host later changes groups.
3. Otherwise GetKeyboardLayout follows the host layout reported for the
   thread. Before the first report the default is US. After a report both
   unknown cases in the table give HKL zero. Known handles repeat the
   language ID, for example 0x04070407 for German.

GetKeyboardLayoutList starts with US. Known host layouts and explicit
German or French activation can add entries. A posted key has no captured
host symbol. TranslateMessage uses its virtual key, the thread's current
keyboard state and the active mapping.

[MapVirtualKey](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-mapvirtualkeyexw)
and its Ex variants use the built-in scan and character tables. Modes 3
and 4 preserve more side and prefix information than modes 1 and 0. Mode 2
marks dead characters in bit 31. These tables cover selected US, German
and French mappings. They cannot reconstruct an arbitrary host keymap.

[VkKeyScanExW](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-vkkeyscanexw)
looks up a character in the built-in US, German or French keyboard tables
and returns the virtual key and required modifiers. It accepts both the
short language ID and the full standard handle for these profiles.
A NULL handle uses the calling guest thread's active layout. The lookup
skips the numeric keypad and returns -1 for an unsupported layout or
an unmapped character.

[GetKeyboardLayoutNameW](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getkeyboardlayoutnamew)
writes the active profile's KLID to nine writable UTF-16 units, including
the terminator. The names are `00000409` (US), `00000407` (German) and
`0000040C` (French). An unknown active layout returns zero with
`ERROR_NOT_FOUND`. A NULL pointer or an address below `0x10000` returns
zero with `ERROR_INVALID_PARAMETER` first. Both failures precede any
buffer write. Both queries preserve layout selection and pending accents.

In AnotherLayer, call `GetLastError` when `GetKeyboardLayoutNameW` returns
zero. A successful name query and every `VkKeyScanExW` call, including
failures, preserve the previous error code.

[GetKeyNameTextW](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getkeynametextw)
uses the active layout to label letter keys A–Z. Scan 0x15 gives Z in
German and Y in US. Scan 0x10 gives A in French and Q in US. The German
and French tables also supply unshifted printable OEM symbols such as
German `ü`. For controls, dead keys and number row digits the API falls
back to the fixed scan names. These include `Enter` for the main key,
`Num Enter` for the keypad key and `F13` through `F24`. The API returns
zero if no name is available.

## Message loop and state

`al-runtime` polls the swapchain when the guest pumps messages. The Linux
bridge publishes key and pointer events in dispatch order. The window
queue selects eligible input across windows owned by the calling thread.
Window and message filters can skip older messages. A different guest
thread cannot preview or remove the owner's keyboard messages.

- [PeekMessage](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-peekmessagew)
  with PM_NOREMOVE leaves the message and its keyboard snapshot queued.
  PM_REMOVE and GetMessage track the newest physical key message the thread
  has removed from the queue. If a filter retrieves Shift down before an
  older A up, reading that release leaves Shift down. A posted B then
  translates to uppercase B. The original A keeps its own snapshot.
- [GetKeyboardState](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getkeyboardstate)
  and GetKeyState report the down state and lock toggles. Key messages use
  generic Shift, Ctrl and Alt codes. State queries distinguish the sides.
  Posting a key with PostMessage does not physically press it.
- [GetAsyncKeyState](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getasynckeystate)
  combines the state of that virtual key across the guest's windows. Each
  window tracks which guest key went down at each position. The high bit
  means down. A query consumes the recent-press bit for that virtual key
  in every window. Another reader can consume it first. Repeats and focus
  snapshots do not set it.

For example, select US in the guest while the host uses German. Press and
hold scan 0x15. The first asynchronous query for Y returns 0x8001 and the
next returns 0x8000. Z stays up. Switching the guest back to German while
holding the key leaves Y down until release. A new tap at that position
then sets the recent-press bit for Z.

Repeat messages, state queries and the release keep the original
virtual key. If the guest uses ActivateKeyboardLayout while a key is
held, AnotherLayer translates each new repeat at the same physical
position using the selected layout and current modifiers. For example,
hold `]` on US and switch to German. The same key (scan 0x1B) now
repeats `+`, or `*` with Shift. This rule uses the built-in mappings
for supported positions.

Losing focus, hiding or minimizing the source, or replacing its swapchain
ends the old input sequence. The window drops pending repeats and clears
the held and recent-press bits. Hiding a window stops polling from reporting
its keys immediately. The bridge keeps the original virtual keys long enough
to deliver their releases. A focus snapshot restores held state silently.
Reading an old message cannot make a released key appear held again
after a focus change.

On Wayland and X11, restore a minimized guest window with ShowWindow
using `SW_SHOWNORMAL`, `SW_SHOWMAXIMIZED` or `SW_RESTORE`, or with
SetWindowPlacement using `SW_RESTORE`. A focused window accepts fresh
taps again. A key held through the restore stays silent until you
release it and press it again. The host window may keep its original size.

AnotherLayer also accepts fresh input after `ShowWindow(SW_SHOW)` on a
minimized or hidden source. This follows the project's Raw Input
compatibility rule. Native Windows behavior may differ.

If the host keeps keyboard focus while the guest window is hidden or
minimized, restoring it applies the current host layout and lock toggles
before the next press. An explicit guest layout still takes priority.
Restoring the window generates no new presses for held keys.

Alt combinations and F10 use system key messages. Bit 29 records Alt context.
German AltGr uses the Ctrl+Alt convention, with a synthetic Ctrl when needed.
If you hold right Ctrl, press right Alt and then release Ctrl, German
AltGr stays active. Q and E use ordinary key messages and produce `@` and
`€`. Releasing Alt can still send a system key message. With US selected
in the guest, right Alt acts as Alt. Left Alt+B uses system messages on
both layouts.

If the guest selects US with ActivateKeyboardLayout while German AltGr
is down, a new Q uses system messages with Alt context unless a physical
Ctrl key is down. Activation leaves the last synchronous state intact.
Removing the new Q message updates that state using the US layout.
If AltGr sent a synthetic left Ctrl press, releasing right Alt still
sends one Ctrl release for scan 0x1D. Holding physical left Ctrl delays
that release until you let go of it.

When you release AltGr alone, GetAsyncKeyState reports right Alt up
as soon as the bridge receives the release. If you read the messages
in order, GetKeyState and GetKeyboardState still report Alt and right
Alt down after you remove the synthetic Ctrl release. Both clear when
you remove the right Alt release.

Without a guest selection, the host XKB state still applies. After a
group change the compositor may keep LevelThree or Mod5 active. In that
case right Alt can still select another character. Changing only that
level updates AltGr without clearing a pending dead key or composition.

## Text and dead keys

[WM_CHAR](https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-char)
and WM_SYSCHAR carry UTF-16 units through the W APIs. A character outside
the basic multilingual plane requires two messages, high surrogate first.
This runtime reports code page 65001. The A APIs use UTF-8 bytes, so € takes
three messages (E2 82 AC). Dispatch converts to the registered window
procedure's encoding. Use a consistent API family while reading a character.
Switching to W partway through an A read starts at the first UTF-16 unit.

A translated dead-key press queues WM_DEADCHAR or WM_SYSDEADCHAR with the
spacing accent. The next translated printable character can complete it.
Acute followed by e gives é. Space gives just the accent. An unsupported
combination gives the accent followed by the character. Another dead key
replaces the pending accent. Translating a control character clears it.

A focus or layout change starts a fresh composition for new input. Physical
keys already queued keep their original composition. If acute and e both
arrive before focus changes, translating them in order afterwards still
gives é. If only acute arrived before the change, typing e in the new
window gives plain e. Switching windows on one thread does not transfer
a pending accent.

[ToUnicodeEx](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-tounicodeex)
uses the supplied 256-byte state and shares composition with TranslateMessage
on the calling thread. Set flag bit 2 (0x4) to query without changing the
pending accent. A negative result means a dead key. A positive result counts
valid UTF-16 units. Do not rely on a terminating zero. No output or too little
space for a complete result gives zero.

Composition covers common vowels and Y with acute, grave, circumflex and
diaeresis, plus selected tilde combinations. There is no general Compose
sequence engine, IME preedit or candidate UI. This path does not add raw
keyboard devices, background shortcuts or clipboard handling.

## Host protocols and repeat

Both backends load `libxkbcommon.so.0` at runtime. Missing libraries or
symbols leave basic keyboard handling available. XKB development headers
are unnecessary for the product build.

### If typing uses the US layout unexpectedly

Check the terminal for `keyboard using built-in US fallback`. The bridge
reports the reason on standard error once when a keyboard enters fallback.
A working custom keymap can also give HKL zero, but it keeps its XKB text
and does not trigger this warning.

- For `XKB library or symbol unavailable`, check that the runtime can load
  `libxkbcommon.so.0`. X11 and XWayland also need `libxkbcommon-x11.so.0`
  and `libxcb-xkb.so.1` for XKB.
- For `no keymap` or `invalid keymap`, check the desktop keyboard layout.
  The Wayland compositor or X server needs to supply a usable map.
- For `XKB connection unavailable`, check that the X server offers the XKB
  extension and a keyboard for this session.

After correcting the problem, reopen the guest and check the same keys.
If the warning is absent, check whether the application selected US with
ActivateKeyboardLayout.

### Wayland

The [Wayland keyboard](https://wayland.freedesktop.org/docs/html/apa.html#protocol-spec-wl_keyboard)
uses the supplied xkb_v1 map. The client reads a regular file of 2 bytes
to 4 MiB, checks the trailing NUL and closes the descriptor even on failure.
A new map replaces the old map and state together. The client adds eight
to the protocol keycode for XKB only. It applies the compositor's depressed,
latched and locked masks and group in callback order.

The seat version is capped at 5. Versions 4 and 5 provide repeat_info.
There is no local repeat before a valid rate arrives. Zero disables repeat.
The client caps the rate at 1,000 per second and disables it for a negative
delay. It does not use the version 10 repeated event.

The last repeatable press owns the timer. Releasing it stops repeat without
resuming an older key. Changing the rate or delay restarts the delay. Repeat
uses current modifiers and monotonic deadlines. At 25 Hz with a 400 ms
delay, the first repeats fall at 400, 440 and 480 ms. A poll emits at most
eight overdue repeats and skips the rest. Pumping messages is enough after
the first presentation. A new keymap or loss of focus stops the timer.
The client considers up to 256 keycodes in an enter snapshot. Wayland
does not specify their order. The client restores held keys silently,
applying physical Ctrl keys first. If right Ctrl and AltGr are both
held, AltGr needs no synthetic left Ctrl. New presses follow event
order. Pressing AltGr before right Ctrl can create a synthetic left
Ctrl that still needs a release.

### X11 and XWayland

The XCB path also loads `libxkbcommon-x11.so.0` and `libxcb-xkb.so.1`.
It reads the [server keyboard](https://xkbcommon.org/doc/current/group__x11.html)
and follows device, map and state notifications. XKB takes the server keycode
directly. The bridge uses conventional XKB key names for positions and falls
back to the usual evdev offset when needed.

The X server controls repeat. The client requests
[detectable autorepeat](https://www.x.org/releases/current/doc/kbproto/xkbproto.html).
Otherwise it recognizes adjacent release and press events with the same
keycode and timestamp. The client can defer one unresolved release until
the next nonblocking poll. An intervening pointer event breaks the pair.
A genuine re-press with that exact pattern is ambiguous. There is no second
client timer. Each XCB poll reads at most 8,192 events.

After FocusIn, KeymapNotify restores held positions for polling. The client
ignores both forms of server repeat for those positions until their actual
release. The release still reaches the guest. The next press starts a new
sequence.

A guest can also hide or minimize its window while the X server keeps
keyboard focus there. The bridge releases the guest's keys immediately.
If you keep holding Backspace through restore, the bridge ignores server
repeats and the eventual physical release. This prevents a second release
and keeps deletion stopped until you press Backspace again. A native
focus change resets this handling.

On X11 the bridge uses the poll that collects a press to decide whether
to deliver it. It suppresses keys seen down while the window is inactive.
A press first collected when polling resumes gets a matching release,
even if it waited in the X socket while the window was hidden. The X
event timestamp does not decide which poll handles it.

## Queue limits

These are per-window project limits. Applications should drain input regularly.

- Before adding keyboard event 8,193, the Linux bridge drops intermediate
  keyboard history. A continuously held position keeps its original guest
  virtual key. For each retained release of an earlier press, the bridge
  preserves the layout, lock toggles and AltGr level in effect then. It
  restores physical modifiers pressed before that release if they are
  still held. A whole tap can disappear, even a modifier press and release
  within a shortcut. The bridge keeps focus loss and the latest layout
  and lock changes. It silently restores keys still down at the end,
  including positions released and pressed again, using the current AltGr
  level. Pointer and resize events stay queued.
- The window queue holds 1,024 physical key messages. It reserves both
  slots together when one event produces two messages, as with AltGr.
  On overflow, the queue keeps the first pending release after the latest
  press or repeat the guest removed for each physical position and each
  virtual key. It checks both because a guest filtering for key-down
  messages can read Y and Z at the same position across a layout change
  before reading either release. Both releases survive in their original
  order. The upper bound is 768 releases across 512 scan byte and extended
  flag combinations and 256 virtual keys. A release matching both counts
  once. The queue drops other pending physical messages. Previews and
  posted keys do not count as removed physical presses.
- Posted keyboard messages and translated UTF-16 units share a separate
  1,024-entry budget. A full queue can reject a post or skip a complete
  translation. The bridge reserves space for the whole translation together.
- A copied MSG can reuse the captured input while queued and for the most
  recent 128 physical removals. Copy the full structure. A stale input tag
  outside that history cannot recover the original translation.

## Checks

From the repository root on Linux x86-64, run the focused Rust tests with
the system XKB libraries and layout data available.

```sh
cargo test --lib -p al-rhi linux_keyboard_
cargo test --lib -p al-rhi xcb_
cargo test --lib -p al-hle keyboard_
cargo test -p al-hle --test keyboard_layout_queries
cargo test --lib -p al-runtime keyboard_
```

These tests use controlled events and guest API calls. They do not prove
that a particular desktop delivered a key. For a live check, use a Unicode
guest that displays received characters. Type `Grüße aus Köln! @ 25 €` on
German, switch to US and compare the two Y/Z positions. Hold Backspace
while moving focus away. On return, check that deletion has stopped and
a pending accent does not affect the next letter. Check the reported
backend separately for each run. A test on Xvfb exercises X11 only.
