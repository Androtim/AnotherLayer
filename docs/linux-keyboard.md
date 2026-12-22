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

## Raw keyboard input

Register the Generic Desktop keyboard (usage page 1, usage 6) with
[RegisterRawInputDevices](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-registerrawinputdevices)
to receive `WM_INPUT` from the guest's visible, non-minimized window with
keyboard focus. A null target follows focus. An explicit target can be
another live window in the same guest. Keyboard registration works
independently of [relative mouse input](wayland-mouse.md). The last valid
record for each class wins. A failed batch leaves both registrations intact,
and `RIDEV_REMOVE` requires a null target.

`RIDEV_INPUTSINK` and `RIDEV_EXINPUTSINK` are accepted for compatibility
with an explicit target, one at a time. Delivery still requires foreground
keyboard input. `RIDEV_DEVNOTIFY`, `RIDEV_NOHOTKEYS` and
`RIDEV_APPKEYS` do not enable device notifications or host shortcut control.
`RIDEV_APPKEYS` requires `RIDEV_NOLEGACY`.

A Win64 keyboard record has a 24-byte `RAWINPUTHEADER` and a 16-byte
[RAWKEYBOARD](https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawkeyboard)
payload. The make code is the low scan byte. The flags carry E0 or E1 for
an extended make, and `RI_KEY_BREAK` for a release. Ctrl, Shift and Alt
use the generic legacy virtual keys. The make code and prefix identify
the physical side. A release or repeat keeps the virtual key of its admitted
press across layout changes. The synthetic left Ctrl used for legacy AltGr
messages produces no raw packet.

Use [GetRawInputData](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getrawinputdata)
with the `WM_INPUT` handle on the receiving window's thread. `RID_HEADER`
reads 24 bytes and `RID_INPUT` reads the full 40-byte keyboard record.
Pass a null output pointer to query the size for the selected command.
To process a record on a worker thread, copy the bytes on the receiving
thread and pass the copy to the worker.

AnotherLayer retains up to 128 removed records awaiting cleanup, shared
by both device classes and all threads in the guest. The next removal
at that limit invalidates the oldest retained handle. `GetRawInputData`
returns `UINT_MAX` and sets `ERROR_INVALID_HANDLE` for a stale handle
or one owned by another thread. Call `DefWindowProc` after processing a
removed message to retire its handle.

[GetRawInputBuffer](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getrawinputbuffer)
reads pending records for the calling thread in arrival order. In a mixed
buffer, each keyboard record occupies 40 bytes and each mouse record
occupies 48 bytes. Both sizes preserve eight-byte stride alignment.

For both calls, AnotherLayer requires a `cbSizeHeader` of 24 bytes.
`pcbSize` and any non-null output pointer must be DWORD-aligned (4 bytes).
An invalid header size or misaligned pointer returns `UINT_MAX` with
`ERROR_INVALID_PARAMETER`. Use eight-byte-aligned storage when accessing
the bytes as typed Win64 records.

When combining the two read paths, retrieve the current `WM_INPUT` with
`GetMessage` or with `PeekMessage` and `PM_REMOVE`. Read that handle with
`GetRawInputData`, then drain the remaining records with
`GetRawInputBuffer`. Removing the message takes its record out of the
buffer and keeps the handle readable within the limits above. With
`PM_NOREMOVE`, both the message and its record stay pending even after a
handle read. If a subsequent buffer read returns that record, the preview
handle becomes invalid.

In AnotherLayer, calling `GetRawInputBuffer` with a null output pointer
returns zero and sets `*pcbSize` to the size of the first pending record
in bytes. If that record cannot fit in the supplied buffer, the call
returns `UINT_MAX` with `ERROR_INSUFFICIENT_BUFFER` and sets `*pcbSize`
to the required bytes.
The queue stays intact for a retry. If at least one record fits, the call
reads the longest prefix of complete records that fits, returns the
number of records read and sets `*pcbSize` to the bytes written. An empty
queue returns zero for both values.

For example, after removing a keyboard message ahead of a mouse record,
a `GetRawInputData` size query with `RID_INPUT` reports 40 bytes for the
removed handle. A `GetRawInputBuffer` size query reports 48 bytes for the
pending mouse record.

Synthetic Linux guest tests cover the mixed-read and short-buffer
behavior described here. Native Windows comparison remains open.

Without keyboard `RIDEV_NOLEGACY`, the bridge continues to post ordinary
and system key messages for text translation. With this flag, an admitted
raw press suppresses those legacy messages for the press and its matching
repeats and release. This decision follows the held key through a
registration change. The mouse registration and physical key polling each
retain their own behavior. A held-key snapshot restores polling state.
A newly restored held position or orphan repeat follows the current
legacy suppression rule without starting a raw sequence or reserving a
raw release.

The guest shares 1,024 pending raw slots between the keyboard and mouse.
Each admitted press reserves space for its release. A new keyboard press
that cannot reserve both slots uses the classic path for that key. Keyboard
repeats can be dropped under load. A matching focus-loss release can still
reach its original target after the source hides. The subsequent focus
reset clears any remaining reservations for that source.

A registration update preserves an admitted press when its effective
recipient stays the same. The new flags apply to future presses. In
AnotherLayer, unregistering the keyboard or changing the effective
recipient cancels outstanding raw breaks for both the old recipient and
any new recipient. Queued records stay with the original recipient. If
your application tracks held keys, process or discard those queued
keyboard records before clearing the held-key state for the old
registration.

Destroying a source window uses the reserved slot to send one matching
release for each admitted press still held on a surviving target. The
release keeps the original make code and virtual key and uses the matching
key-up or system-key-up message. Destroying the recipient removes its
pending records and retires its handles.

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

The Linux window code in `al-rhi` reads the compiled keymap from Wayland
or X11. For each active group, it builds a profile of printable positions,
virtual keys and characters in a separate [XKB state](https://xkbcommon.org/doc/current/group__state.html).
It caches up to four groups per map. A new map gets a new identity even
when its group names match the old ones.

With a working profile, key presses, repeats, held keys, layout changes
and lock updates carry the group that was active at dispatch. Releases
and resets need no profile. In Rust, call `drain_profiled_input_events`
once per pump and pass each keyboard event and its optional profile to
`WindowRuntime::post_profiled_keyboard`. The legacy drain consumes the
same events and drops their profiles.

The Win32 layer in `al-hle` keeps the last reported profile for each guest
thread. It saves the character and composition context for each physical
message. For example, Shift+3 on a British keyboard produces `£`. If you
switch to US before the guest calls TranslateMessage, that message still
produces `£`. A repeat produces `#` and keeps the original virtual key.

| Host map | Guest behavior |
| --- | --- |
| Standard German, English (US), French | Keep the standard Windows handle and virtual keys. Use the profile for printable characters. |
| Other groups, including custom maps and unnamed groups | Use the profile for input and queries. GetKeyboardLayout returns zero. There is no new handle to list or activate. |
| XKB works but profile creation fails | Keep live XKB text. Character queries cannot reconstruct that group. |
| Missing or unusable map | Use the built-in US fallback for input. |

Standard recognition is a heuristic. The group label, all 26 letter
positions in both cases and one distinguishing key must agree. That key is
the apostrophe for US, the dead acute for German and the dead circumflex
for French. Changes to other keys can still pass this test.

For other groups, a unique Latin letter pair takes its letter VK. For
example, Dvorak AC03 gives E at scan 0x20. Digits and other positions
keep their usual VK where possible. Conflicts use free printable VKs in
scan order. This approximates Windows shortcuts, particularly for OEM
keys. On non-Latin layouts the physical position usually supplies the VK,
while the symbol supplies the text. Unknown physical positions can be
absent from the profile.

The guest's layout handle (HKL) follows this priority.

1. An explicit nonzero HKL in MapVirtualKeyEx or ToUnicodeEx selects the
   mapping for that call only. A matching standard handle uses the active
   host profile unless the guest selected a layout. Other supported handles
   use the built-in models. The call does not activate a layout.
2. ActivateKeyboardLayout selects a thread layout. A process selection
   updates existing thread selections and supplies the default for other
   threads. An explicit selection remaps incoming positions using the
   built-in tables, even if the host later changes groups.
3. Otherwise GetKeyboardLayout follows the host layout reported for the
   thread. Before the first report the default is US. An unknown or missing
   host layout gives HKL zero. Known handles repeat the
   language ID, for example 0x04070407 for German.

In AnotherLayer, ActivateKeyboardLayout returns the previous handle.
If the previous host group had no Windows ID, a successful switch also
returns NULL. Call `GetKeyboardLayout(0)` to see the new selection.
Passing zero to ActivateKeyboardLayout means HKL_PREV. It cycles through
the list and cannot restore automatic host tracking. For a temporary
lookup, pass the desired handle to an Ex query without activating it.

GetKeyboardLayoutList starts with US. Known host layouts and explicit
German or French activation can add entries. A posted key has no captured
host symbol. TranslateMessage uses its virtual key, the thread's current
keyboard state and the active mapping.

[MapVirtualKey](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-mapvirtualkeyexw)
and its Ex variants use the same mapping as key messages. Modes 3
and 4 preserve more side and prefix information than modes 1 and 0. Mode 2
marks dead characters in bit 31. Function keys, keypad keys and
E0/E1 prefixes retain their built-in scan assignments. For posted
keys and character queries, the host profile supplies the symbols for
Backspace, Tab, Enter, Escape and the keypad. The keypad responds to
Num Lock. A disabled key produces no character. A query by VK_RETURN
uses the main Enter position. Physical presses use their actual scan.

[VkKeyScanExW](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-vkkeyscanexw)
returns the virtual key and modifiers for a single UTF-16 unit. For US,
German and French it accepts the short language ID or the full standard
handle.
A NULL handle uses the calling guest thread's active layout. The lookup
skips the numeric keypad and returns -1 for an unsupported layout or
an unmapped character. A dead key, a surrogate or a character that needs a
sequence has no direct match. When a character has several matches, the
search prefers fewer modifiers and then a stable VK order. For example,
`VkKeyScanExW(L'£', NULL)` on British returns `0x0133`. With Shift down,
ToUnicodeEx maps VK 0x33 back to `£`.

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
German and Y in US. Scan 0x10 gives A in French and Q in US. With a profile, printable
positions use the unshifted symbol, with ASCII letters in uppercase.
A silent printable position has no name. Without a profile the built-in
tables supply letter names and selected German and French symbols.
Controls use the fixed scan names. These include `Enter` for the main key,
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
ends the old input sequence. The window drops pending classic key repeats
and clears the held and recent-press bits. Hiding a window stops polling
from reporting its keys immediately. The bridge keeps the original virtual
keys long enough to deliver their releases. A focus snapshot restores held
state silently. Reading an old message cannot make a released key appear
held again after a focus change.

In AnotherLayer, already queued `WM_INPUT` records, including raw repeats,
keep their order after focus loss. Previewed records stay protected from
queue pressure and remain subject to the same handle and buffer rules.

When a window gains focus, [Wayland](https://wayland.freedesktop.org/docs/html/apa.html#protocol-spec-wl_keyboard-event-enter)
and [X11](https://xorg.freedesktop.org/archive/current/doc/xproto/x11protocol.html)
report the held keys without their press order. The bridge compares
those keys and the depressed XKB modifiers with the actions it measured
for right Alt and each Shift key. A lock or latch alone cannot establish
which key caused a modifier. Two held keys can select the same level.
The bridge tests whether ordinary right Alt can explain the modifiers
before it decides whether to add a synthetic Ctrl. It also accounts
for actions that a key retains after you release Shift, Ctrl or AltGr.

For example, a custom map can assign ordinary Alt to Shift+right Alt.
If you release Shift before the window gains focus, a posted L still
gives `l` on that map. If AltGr selected another action for Shift, that
action can remain active after you release AltGr. The bridge cannot
reconstruct every custom action from a focus snapshot.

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
If AnotherLayer sent a synthetic classic left Ctrl press for AltGr,
releasing right Alt sends the matching classic Ctrl release for scan
0x1D. A held physical left Ctrl that also sent a classic press delays
that key-up until you release Ctrl. For a raw-only physical Ctrl press,
the classic Ctrl key-up accompanies AltGr's release. The physical key
produces its own raw break when released.

When you release AltGr alone, GetAsyncKeyState reports right Alt up
as soon as the bridge receives the release. If you read the messages
in order, GetKeyState and GetKeyboardState still report Alt and right
Alt down after you remove the synthetic Ctrl release. Both clear when
you remove the right Alt release.

For a host profile, the bridge probes the physical right Alt action.
It offers Ctrl+Alt (mask 6) for a proven LevelThree selector. Shift plus
Ctrl+Alt (mask 7) also requires both press orders to work. A Mod5 bit
alone does not identify right Alt. An alternate selector can still
produce text on a real key event. Changing only the modifier level
preserves the pending accent. A silent combination stays silent.

If Shift changes right Alt into ordinary Alt, releasing Shift first
keeps that action until right Alt goes up. The synchronous snapshot
retains that choice for posted messages. If you press AltGr first,
then Shift, a posted letter can use the shifted level even when
VkKeyScanExW cannot offer mask 7 for both orders. The bridge tests each
Shift key after AltGr. If a custom Shift action selects another modifier,
posted keys use that action until Shift goes up, even if you release
AltGr first. The bridge cannot predict every combination
of custom actions. For example, it leaves an unverified combination of
two custom Shift actions silent.

If you hold AltGr across a group switch, the original modifier can still
affect individual keys in the new group. Posted keys use that modifier too.
This does not enable Ctrl+Alt lookups if a new press there acts as
ordinary Alt.

A direct ToUnicodeEx call only supplies Windows modifier bits. It can
request Ctrl+Alt without pressing a physical key.

Profiles cover Shift, Caps Lock and their combinations with the supported
right Alt action. A higher level can still supply one live XKB character.
A key with multiple symbols has no single-character mapping. The guest
can query only the current anonymous group, with a NULL handle.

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
sequence engine, IME preedit, candidate UI, background shortcut handling
or clipboard handling in the text path.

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

### If typing works but character queries fail

The message `XKB keyboard profile unavailable. Live input remains available.`
means that XKB can still translate physical presses. AnotherLayer cannot
reconstruct characters for queries or posted keys in this group.
The bridge reports this once when it enters this state. A new usable keymap
can restore queries. If the warning persists, make sure that libxkbcommon
provides the keymap and state functions. A group without a Windows ID
can still have a working profile.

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
  including positions released and pressed again. The bridge remembers
  the original right Alt action and whether it was active when each Shift
  key went down. A second overflow can select
  individual held keys even when they share the order of one layout
  update. Pointer and resize events stay queued.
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

### Win64 Raw Input demo

Run the demo from the repository root on Linux x86-64.

```sh
cargo test -p al-runtime --lib keyboard_raw_mixed_reads -- --nocapture
```

The demo feeds synthetic input through the Win64 exports without a host
window session. Each read path prints the same sequence in order. A goes
down, the mouse moves `(+3, -2)`, then A goes up. The test reads the sequence
through messages, through the buffer, and through one message followed by
buffer reads.

Run the full [synthetic guest raw input suite](../crates/al-runtime/src/linux64_exec/keyboard_tests/raw_input.rs)
to check registration, single-message reads and mixed buffered reads.

```sh
cargo test -p al-runtime --lib keyboard_raw_ -- --nocapture
```

### Layout and keyboard checks

From the repository root on Linux x86-64, run the focused Rust tests with
the system XKB libraries and layout data available.

```sh
cargo test --lib -p al-rhi linux_keyboard_
cargo test --lib -p al-rhi xcb_
cargo test --lib -p al-rhi keyboard_refresh_
cargo test --lib -p al-rhi keyboard_xkb_ -- --nocapture
cargo test --lib -p al-rhi keyboard_xkb_catalog -- --ignored --nocapture
cargo test --lib -p al-hle keyboard_
cargo test -p al-hle --test keyboard_layout_queries
cargo test --lib -p al-runtime keyboard_ -- --nocapture
```

The optional catalog test compiles each layout and variant named in
`/usr/share/X11/xkb/rules/evdev.lst` with the evdev rules and pc105 model.
It compares the profile to a separate XKB instance. It reports rejected
maps, unavailable modifier states, dead keys and ambiguous character
positions. It does not run guest exports. The runtime tests pass selected
maps through the Wayland keymap reader, the event queue and the Win64
exports. They report the round trips for unambiguous single-unit characters
separately. Neither test changes the desktop layout.

These tests use controlled events and guest API calls. They do not prove
that a particular desktop delivered a key. For a live check, use a Unicode
guest that displays received characters. Type `Grüße aus Köln! @ 25 €` on
German, switch to US and compare the two Y/Z positions. Hold Backspace
while moving focus away. On return, check that deletion has stopped and
a pending accent does not affect the next letter. Check the reported
backend separately for each run. A test on Xvfb exercises X11 only.

With British and US groups available, try Shift+3 before and after the
switch. Expect `£` and `#`. With Russian active, try the physical US Q
position and expect `й`. Hold a letter across a switch and make sure
that the release matches the original press. If a custom group has no
Windows name, use a NULL layout handle for character queries.
