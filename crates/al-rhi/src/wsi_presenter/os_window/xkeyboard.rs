//! X11 core events, ordered with pointer input on the same connection.
// Spec: https://www.x.org/releases/current/doc/xproto/x11protocol.html
use super::*;
// Spec: https://xkbcommon.org/doc/current/group__x11.html
// Spec: https://www.x.org/releases/current/doc/kbproto/xkbproto.html
// Spec: https://xcb.freedesktop.org/manual/ (cookies and checked requests)
use xkb::{Failure, Library, Ptr};

struct Server {
    _common: Library,
    _xcb: Library,
    conn: Ptr,
    event: u8,
    device: i32,
    keymap: unsafe extern "C" fn(Ptr, Ptr, i32, i32) -> Ptr,
    state: unsafe extern "C" fn(Ptr, Ptr, i32) -> Ptr,
}
impl Server {
    fn connect(conn: Ptr, lib: Ptr) -> Result<(Self, bool), Failure> {
        let common = Library::open(c"libxkbcommon-x11.so.0").ok_or(Failure::Library)?;
        let xcb = Library::open(c"libxcb-xkb.so.1").ok_or(Failure::Library)?;
        // SAFETY: XcbWindow owns conn and lib through all dispatches. Retain
        // both optional libraries as long as their function pointers are used.
        unsafe {
            let setup: unsafe extern "C" fn(
                Ptr,
                u16,
                u16,
                i32,
                *mut u16,
                *mut u16,
                *mut u8,
                *mut u8,
            ) -> i32 = dl_sym(common.0, c"xkb_x11_setup_xkb_extension").ok_or(Failure::Library)?;
            let core: unsafe extern "C" fn(Ptr) -> i32 =
                dl_sym(common.0, c"xkb_x11_get_core_keyboard_device_id").ok_or(Failure::Library)?;
            let select: unsafe extern "C" fn(
                Ptr,
                u16,
                u16,
                u16,
                u16,
                u16,
                u16,
                *const c_void,
            ) -> u32 = dl_sym(xcb.0, c"xcb_xkb_select_events_checked").ok_or(Failure::Library)?;
            let check: unsafe extern "C" fn(Ptr, u32) -> Ptr =
                dl_sym(lib, c"xcb_request_check").ok_or(Failure::Library)?;
            let mut event = 0;
            if setup(
                conn,
                1,
                0,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut event,
                ptr::null_mut(),
            ) == 0
            {
                return Err(Failure::Connection);
            }
            let device = core(conn);
            let id = u8::try_from(device).map_err(|_| Failure::Connection)?;
            // Select all details for NewKeyboard, Map and State. MapNotify
            // also requires the separate mask for all eight map components.
            let error = check(
                conn,
                select(conn, id.into(), 7, 0, 7, 255, 255, ptr::null()),
            );
            if !error.is_null() {
                free(error);
                return Err(Failure::Connection);
            }
            let server = Self {
                keymap: dl_sym(common.0, c"xkb_x11_keymap_new_from_device")
                    .ok_or(Failure::Library)?,
                state: dl_sym(common.0, c"xkb_x11_state_new_from_device")
                    .ok_or(Failure::Library)?,
                _common: common,
                _xcb: xcb,
                conn,
                event,
                device,
            };
            let detectable = server.detectable().unwrap_or(false);
            Ok((server, detectable))
        }
    }

    fn detectable(&self) -> Option<bool> {
        // SAFETY: the two C calls share a live extension, connection and
        // one-word XCB cookie. The caller owns the fixed 32-byte reply.
        unsafe {
            let flags: unsafe extern "C" fn(Ptr, u16, u32, u32, u32, u32, u32) -> u32 =
                dl_sym(self._xcb.0, c"xcb_xkb_per_client_flags")?;
            let reply: unsafe extern "C" fn(Ptr, u32, *mut Ptr) -> *mut [u32; 8] =
                dl_sym(self._xcb.0, c"xcb_xkb_per_client_flags_reply")?;
            let cookie = flags(self.conn, self.device as u16, 1, 1, 0, 0, 0);
            let result = reply(self.conn, cookie, ptr::null_mut());
            if result.is_null() {
                return None;
            }
            // Both the supported and current masks must include bit zero.
            let active = (*result)[2] & (*result)[3] & 1 != 0;
            free(result.cast());
            Some(active)
        }
    }

    fn read(&self) -> Result<xkb::Map, Failure> {
        xkb::Map::build(|_, ctx| {
            // SAFETY: the context is borrowed during build. Transfer both new
            // references to Map, which releases partial results on failure.
            unsafe {
                let map = (self.keymap)(ctx, self.conn, self.device, 0);
                let state = if map.is_null() {
                    ptr::null_mut()
                } else {
                    (self.state)(map, self.conn, self.device)
                };
                Some((map, state))
            }
        })
    }
}

#[derive(Default)]
pub(super) struct Input {
    pub(super) pending_keys: Vec<InputUpdate>,
    pub(super) order: InputOrder,
    pub(super) mouse: MouseState,
    pub(super) should_close: bool,
    close_on_escape: bool,
    focused: bool,
    snapshot: bool,
    held: BTreeMap<u8, HostKey>,
    suppressed: [u64; 4], // One bit per X11 keycode, including 255.
    map: Option<xkb::Map>,
    fallback: xkb::Fallback,
    server: Option<Server>,
    detectable: bool,
    release: Option<(u8, u32)>,
    deferred: bool,
}
impl Input {
    pub(super) fn new(close_on_escape: bool) -> Self {
        Self {
            close_on_escape,
            ..Default::default()
        }
    }

    pub(super) fn setup(&mut self, conn: Ptr, lib: Ptr) {
        match Server::connect(conn, lib) {
            Ok((server, detectable)) => {
                self.detectable = detectable;
                self.server = Some(server);
                self.rebuild();
            }
            Err(reason) => self.install(Err(reason)),
        }
    }

    fn rebuild(&mut self) {
        if let Some(server) = &self.server {
            self.install(server.read());
        }
    }

    fn install(&mut self, result: Result<xkb::Map, Failure>) {
        self.map = self.fallback.install("XCB", result);
        if self.focused {
            self.signal(KeyAction::Layout);
        }
    }

    pub(super) fn keyboard_snapshot(&self) -> Option<InputUpdate> {
        self.focused
            .then(|| InputUpdate::signal(self.map.as_ref(), KeyAction::Layout))
    }

    fn signal(&mut self, action: KeyAction) {
        self.pending_keys
            .push(InputUpdate::signal(self.map.as_ref(), action));
    }

    // Spec: https://www.x.org/releases/current/doc/kbproto/xkbproto.html (XkbStateNotify)
    pub(super) fn notify(&mut self, wire: &[u8; 32], conn: Ptr, lib: Ptr) {
        let Some(server) = &self.server else { return };
        if wire[0] != server.event {
            return;
        }
        let current = i32::from(wire[8]) == server.device;
        match wire[1] {
            0 if current || i32::from(wire[9]) == server.device => self.setup(conn, lib),
            1 if current => self.rebuild(),
            2 if current => {
                self.update_masks([wire[10], wire[11], wire[12], wire[13]].map(u32::from))
            }
            _ => {}
        }
    }

    fn update_masks(&mut self, masks: [u32; 4]) {
        let Some(map) = &mut self.map else { return };
        if let Some(action) = map.masks(masks) {
            if self.focused {
                self.signal(action);
            }
        }
    }

    fn slot(code: u8) -> (usize, u64) {
        (usize::from(code / 64), 1 << (code % 64))
    }

    fn suppressed(&self, code: u8) -> bool {
        let (word, bit) = Self::slot(code);
        self.suppressed[word] & bit != 0
    }

    pub(super) fn discard(&mut self) {
        // Virtual visibility changes release the guest keys but leave X
        // focus intact. Keep the keycodes and any unfinished classic pair
        // until an actual release or native focus change.
        if self.held.is_empty() {
            return;
        }
        for &code in self.held.keys() {
            let (word, bit) = Self::slot(code);
            self.suppressed[word] |= bit;
        }
        self.held.clear();
    }

    pub(super) fn leave(&mut self) {
        if !self.focused {
            return;
        }
        self.focused = false;
        for (_, key) in std::mem::take(&mut self.held) {
            self.pending_keys.push(InputUpdate::plain(key.release()));
        }
        self.suppressed.fill(0);
        self.release = None;
        self.deferred = false;
        self.snapshot = false;
        self.pending_keys
            .push(InputUpdate::plain(HostKey::new(0, 0, KeyAction::Reset)));
    }
    fn press(&mut self, code: u8, action: KeyAction, held: xkb::HeldActions) {
        if self.suppressed(code) {
            return;
        }
        let xcode = u32::from(code);
        let Some((scan, vkey)) = self
            .map
            .as_ref()
            .and_then(|map| map.position(xcode))
            .or_else(|| xcode.checked_sub(8).and_then(position))
        else {
            return;
        };
        let mut key = HostKey::new(vkey, scan, action);
        if let Some(map) = &self.map {
            map.resolve_key(&mut key, Some(xcode), held);
        }
        if let Some(old) = self.held.get(&code) {
            // The server can repeat a key held across FocusIn. Only a
            // genuine release ends the silent KeymapNotify association.
            if action == KeyAction::Held || old.action == KeyAction::Held {
                return;
            }
            key.scan = old.scan;
            key.vkey = old.vkey;
            if key.vkey == 165 {
                key.altgr = old.altgr;
            }
            key.action = KeyAction::Repeat;
        } else {
            self.should_close |= action == KeyAction::Down && self.close_on_escape && scan == 1;
            self.held.insert(code, key);
        }
        self.pending_keys.push(InputUpdate::Keyboard(
            key,
            self.map.as_ref().and_then(xkb::Map::profile),
        ));
    }
    pub(super) fn finish_poll(&mut self) {
        // A classic pair can straddle two XCB reads. Keep one unresolved
        // release for at most one extra nonblocking poll, never a timer.
        if self.detectable || self.deferred {
            self.finish();
        } else {
            self.deferred = self.release.is_some();
        }
    }
    fn finish(&mut self) {
        self.deferred = false;
        if let Some((code, _)) = self.release.take() {
            let (word, bit) = Self::slot(code);
            self.suppressed[word] &= !bit;
            if let Some(key) = self.held.remove(&code) {
                self.pending_keys.push(InputUpdate::plain(key.release()));
            }
        }
    }

    pub(super) fn event(&mut self, bytes: &[u8; 32]) {
        let kind = bytes[0] & 127;
        let code = bytes[1];
        let time = u32::from_ne_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        // Classic repeat generates adjacent release and press with identical
        // timestamps. Never merge across a pointer event or on detectable servers.
        if !self.detectable && kind == XCB_KEY_PRESS && self.release == Some((code, time)) {
            self.release = None;
        }
        self.finish();
        let snapshot = std::mem::take(&mut self.snapshot);
        match kind {
            XCB_KEY_PRESS if self.focused => {
                self.press(code, KeyAction::Down, xkb::HeldActions::default())
            }

            XCB_KEY_RELEASE if self.focused => self.release = Some((code, time)),
            4..=8 => {
                self.order
                    .before_pointer(self.pending_keys.len(), self.mouse.pending.len());
                crate::x11_pointer::translate_xcb_pointer_event(bytes, &mut self.mouse);
            }
            9 => {
                self.focused = true;
                self.signal(KeyAction::Layout);
                self.snapshot = true;
            }
            10 | 17 | 18 => self.leave(),
            // KeymapNotify may also follow pointer entry. Accept only the
            // snapshot immediately following FocusIn on this dedicated window.
            11 if snapshot && self.focused => {
                let keys = (8..=u8::MAX)
                    .filter(|&code| bytes[usize::from(code / 8)] & (1 << (code % 8)) != 0);
                let held = self
                    .map
                    .as_ref()
                    .map_or_else(xkb::HeldActions::default, |map| {
                        map.held_actions(keys.clone().map(u32::from))
                    });
                let start = self.pending_keys.len();
                for code in keys {
                    self.press(code, KeyAction::Held, held);
                }
                InputUpdate::order_held(&mut self.pending_keys[start..]);
            }
            _ => {}
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn event(kind: u8, detail: u8, time: u8) -> [u8; 32] {
        let mut b = [0; 32];
        b[0] = kind;
        b[1] = detail;
        b[4] = time;
        if kind == 4 {
            b[28] = 4;
        }
        b
    }
    fn sequence(detectable: bool, events: &[(u8, u8, u8)]) -> Vec<VirtualWindowEvent> {
        let mut x = Input {
            detectable,
            ..Default::default()
        };
        for &(kind, key, t) in events {
            x.event(&event(kind, key, t));
        }
        x.finish();
        let mut result = Vec::new();
        x.order
            .dispatch(&x.pending_keys, x.mouse.pending(), |m, k| {
                for &(message, wparam, x, y) in m {
                    result.push(VirtualWindowEvent::Mouse {
                        message,
                        wparam,
                        x,
                        y,
                    });
                }
                for item in k {
                    if let InputUpdate::Keyboard(key, _) = item {
                        if key.scan != 0 {
                            result.push(VirtualWindowEvent::Keyboard(*key));
                        }
                    }
                }
            });
        result
    }
    #[test]
    fn xcb_focus_and_pointer_order() {
        let got = sequence(
            true,
            &[
                (7, 0, 0),
                (2, 38, 0),
                (9, 0, 0),
                (2, 37, 1),
                (4, 1, 1),
                (4, 7, 2),
                (10, 0, 3),
                (2, 38, 4),
            ],
        );
        assert!(
            matches!(
                got.as_slice(),
                [
                    VirtualWindowEvent::Mouse { message: 0x200, .. },
                    VirtualWindowEvent::Keyboard(HostKey {
                        vkey: 0xa2,
                        action: KeyAction::Down,
                        ..
                    }),
                    VirtualWindowEvent::Mouse {
                        message: 0x201,
                        wparam: 9,
                        ..
                    },
                    VirtualWindowEvent::Mouse { message: 0x20e, .. },
                    VirtualWindowEvent::Keyboard(HostKey {
                        vkey: 0xa2,
                        action: KeyAction::Up,
                        ..
                    })
                ]
            ),
            "{got:?}"
        );
    }
    #[test]
    fn xcb_server_keycodes_use_active_layout() {
        if xkb::Library::open(c"libxkbcommon.so.0").is_none()
            || !std::path::Path::new("/usr/share/X11/xkb/symbols/de").exists()
        {
            return;
        }
        let bytes=b"xkb_keymap { xkb_keycodes { include \"evdev\" }; xkb_types { include \"complete\" }; xkb_compatibility { include \"complete\" }; xkb_symbols { include \"pc+de+us:2\" }; };\0";
        let path = std::env::temp_dir().join(format!("al-xkb-xcb-{}", std::process::id()));
        let mut file = std::fs::File::create_new(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        std::io::Write::write_all(&mut file, bytes).unwrap();
        let mut x = Input {
            map: Some(xkb::Map::read(file, 1, bytes.len() as u32).unwrap()),
            ..Default::default()
        };
        x.event(&event(9, 0, 0));
        x.event(&event(2, 29, 1));
        assert_eq!(x.held[&29].text, Some('z'));
        x.update_masks([0, 0, 0, 1]);
        x.event(&event(3, 29, 2));
        x.event(&event(2, 29, 3));
        assert_eq!(x.held[&29].text, Some('y'));
        // Even a custom map that retains the US display label must not
        // masquerade as standard US when its letter positions contradict it.
        let bytes=b"xkb_keymap { xkb_keycodes { include \"evdev\" }; xkb_types { include \"complete\" }; xkb_compatibility { include \"complete\" }; xkb_symbols { include \"pc+us\" replace key <AD06> { [ oslash, Oslash ] }; }; };\0";
        let path = std::env::temp_dir().join(format!("al-xkb-custom-{}", std::process::id()));
        let mut file = std::fs::File::create_new(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        std::io::Write::write_all(&mut file, bytes).unwrap();
        x.map = Some(xkb::Map::read(file, 1, bytes.len() as u32).unwrap());
        x.event(&event(3, 29, 4));
        x.event(&event(2, 29, 5));
        assert_eq!(x.held[&29].text, Some('ø'));
        assert_eq!(x.held[&29].layout, u16::MAX);
    }

    #[test]
    fn xcb_snapshot_backspace_stays_silent_until_release() {
        use KeyAction::{Down, Held, Up};
        for detectable in [true, false] {
            let mut x = Input {
                detectable,
                ..Default::default()
            };
            x.event(&event(9, 0, 0));
            let mut snapshot = event(11, 0, 0);
            snapshot[2] = 1 << 6; // keycode 22, Backspace
            x.event(&snapshot);
            if !detectable {
                x.event(&event(3, 22, 10));
                x.finish_poll();
            }
            x.event(&event(2, 22, 10));
            x.finish_poll();
            assert_eq!(x.held[&22].action, Held);
            x.event(&event(3, 22, 11));
            x.event(&event(2, 22, 12));
            x.event(&event(3, 22, 13));
            x.finish_poll();
            x.finish_poll();
            let actions = x
                .pending_keys
                .iter()
                .filter_map(|u| match u {
                    InputUpdate::Keyboard(k, _) if k.vkey == 8 => Some(k.action),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(actions, [Held, Up, Down, Up]);
        }
    }

    fn snapshot_test_input(source: &str, depressed: u32, keys: &[u8]) -> Input {
        let map = xkb::map_from_text(source, true).unwrap();
        assert!(map.profile().unwrap().altgr);
        let mut x = Input {
            map: Some(map),
            detectable: true,
            ..Default::default()
        };
        x.update_masks([depressed, 0, 0, 0]);
        x.event(&event(9, 0, 0));
        let mut snapshot = event(11, 0, 0);
        for &code in keys {
            snapshot[usize::from(code / 8)] |= 1 << (code % 8);
        }
        x.event(&snapshot);
        assert_eq!(x.held.len(), keys.len());
        x
    }

    #[test]
    fn xcb_focus_snapshot_preserves_shift_action() {
        if xkb::Library::open(c"libxkbcommon.so.0").is_none() {
            return;
        }
        for (name, code, vk) in [("LFSH", 50, 0xa0), ("RTSH", 62, 0xa1)] {
            let source = format!(
                r#"xkb_keymap {{
                    xkb_keycodes {{
                        minimum=8; maximum=255;
                        <AC01>=38; <AC02>=39; <{name}>={code}; <RALT>=108;
                    }};
                    xkb_types {{
                        type "ONE" {{ modifiers=None; }};
                        type "GATED_SHIFT" {{ modifiers=Mod3; map[Mod3]=Level2; }};
                        type "ALT" {{ modifiers=Shift+Mod3;
                            map[Shift]=Level2; map[Mod3]=Level3; map[Shift+Mod3]=Level4; }};
                        type "OTHER" {{ modifiers=Mod4; map[Mod4]=Level2; }};
                    }};
                    xkb_compatibility {{}};
                    xkb_symbols {{
                        key <AC01> {{ type="ALT", [a,A,NoSymbol,U1F600] }};
                        key <AC02> {{ type="OTHER", [s,U2602] }};
                        key <{name}> {{ type="GATED_SHIFT", [Shift_L, Shift_L],
                            actions[Group1]=[SetMods(modifiers=Shift), SetMods(modifiers=Mod4)] }};
                        key <RALT> {{ type="ONE", [ISO_Level3_Shift],
                            actions[Group1]=[SetMods(modifiers=Mod3)] }};
                    }};
                }};"#
            );
            let composite =
                source.replace("SetMods(modifiers=Mod4)", "SetMods(modifiers=Mod3+Mod4)");
            // Shift first with both keys held, and AltGr first with just
            // Shift left down after AltGr was released outside the window.
            let shifted = [Some('😀'), Some('s')];
            for (source, mask, keys, alternate, letters) in [
                (&source, 33, &[code, 108][..], false, shifted),
                (&source, 64, &[code][..], true, [Some('a'), Some('☂')]),
                (&composite, 33, &[code, 108][..], false, shifted),
                (&composite, 96, &[code][..], true, [None, Some('☂')]),
            ] {
                let mut x = snapshot_test_input(source, mask, keys);
                let shift = x.held[&code];
                assert_eq!(
                    (shift.vkey, shift.action, shift.altgr),
                    (vk, KeyAction::Held, alternate),
                    "{name} at mask {mask}"
                );
                if keys.contains(&108) {
                    assert!(x.held[&108].altgr, "{name} at mask {mask}");
                }
                for (key, letter) in [(38, letters[0]), (39, letters[1])] {
                    x.event(&event(XCB_KEY_PRESS, key, 1));
                    assert_eq!(x.held[&key].text, letter);
                }
            }
        }
    }

    const ALTGR_MENU: &str = r#"type="ONE_LEVEL", [ ISO_Level3_Shift ],
        actions[Group1]=[ SetMods(modifiers=Mod5) ]"#;

    fn right_alt_keymap_available() -> bool {
        xkb::Library::open(c"libxkbcommon.so.0").is_some()
            && std::path::Path::new("/usr/share/X11/xkb/symbols/pl").exists()
    }

    fn right_alt_keymap(menu: &str) -> String {
        format!(
            r#"xkb_keymap {{
                xkb_keycodes {{ include "evdev" }};
                xkb_types {{
                    include "complete"
                    type "CTRL_MENU" {{ modifiers=Control; map[Control]=Level2; }};
                }};
                xkb_compatibility {{ include "complete" }};
                xkb_symbols {{
                    include "pc+pl"
                    replace key <RALT> {{ type="TWO_LEVEL", [ ISO_Level3_Shift, Alt_R ],
                        actions[Group1]=[ SetMods(modifiers=Mod5), SetMods(modifiers=Mod1) ] }};
                    replace key <MENU> {{ {menu} }};
                }};
            }};"#
        )
    }

    #[test]
    fn xcb_focus_snapshot_preserves_right_alt_action() {
        if !right_alt_keymap_available() {
            return;
        }
        let fixed = right_alt_keymap(ALTGR_MENU);
        let gated = right_alt_keymap(
            r#"type="CTRL_MENU", [ Menu, ISO_Level3_Shift ],
                actions[Group1]=[ NoAction(), SetMods(modifiers=Mod5) ]"#,
        );
        let composite = right_alt_keymap(
            r#"type="TWO_LEVEL", [ Menu, ISO_Level3_Shift ],
                actions[Group1]=[ NoAction(), SetMods(modifiers=Mod4+Mod5) ]"#,
        );
        for (source, mask, keys, selector, letter) in [
            (&fixed, 8, &[108][..], false, Some('l')),
            (&fixed, 129, &[50, 108][..], true, Some('Ł')),
            (&fixed, 132, &[37, 108][..], true, None),
            (&fixed, 140, &[105, 108, 135][..], false, None),
            // Menu retains Mod5 after Ctrl goes up. Shift was down for
            // the right Alt make, leaving Mod1 after Shift goes up.
            (&gated, 136, &[108, 135][..], false, Some('ł')),
            (&gated, 140, &[105, 108, 135][..], false, None),
            (&gated, 128, &[38, 65, 108][..], true, Some('ł')),
            // Menu had no action, or left Alt supplied Mod1. In both
            // cases right Alt is the source of Mod5.
            (&gated, 128, &[108, 135][..], true, Some('ł')),
            (&gated, 136, &[64, 108][..], true, Some('ł')),
            // Menu can supply Mod5 only together with Mod4.
            (&composite, 128, &[108, 135][..], true, Some('ł')),
            (&composite, 200, &[108, 135][..], false, Some('ł')),
        ] {
            let mut x = snapshot_test_input(source, mask, keys);
            let alt = x.held[&108];
            assert_eq!(
                (alt.vkey, alt.action, alt.altgr),
                (0xa5, KeyAction::Held, selector),
                "right Alt at mask {mask} and keys {keys:?}"
            );
            if let Some(ctrl) = x.held.get(&37).or_else(|| x.held.get(&105)) {
                assert_eq!(ctrl.action, KeyAction::Held);
                assert_eq!(ctrl.vkey, if keys.contains(&37) { 0xa2 } else { 0xa3 });
            }
            if let Some(letter) = letter {
                x.event(&event(XCB_KEY_PRESS, 46, 1));
                assert_eq!(x.held[&46].text, Some(letter));
            }
            x.pending_keys.clear();
            x.event(&event(XCB_KEY_PRESS, 108, 2));
            assert!(x.pending_keys.is_empty());
            x.event(&event(XCB_KEY_RELEASE, 108, 3));
            x.finish_poll();
            assert!(!x.held.contains_key(&108));
            assert!(matches!(
                x.pending_keys.as_slice(),
                [InputUpdate::Keyboard(key, None)] if *key == alt.release()
            ));
        }
    }

    fn check_right_alt_after_menu_release(menu: &str, mask: u32) {
        if !right_alt_keymap_available() {
            return;
        }
        let mut x = snapshot_test_input(&right_alt_keymap(menu), mask, &[108, 135]);
        let alt = x.held[&108];
        assert_eq!((alt.action, alt.altgr), (KeyAction::Held, true));

        x.update_masks([128, 0, 0, 0]);
        x.event(&event(XCB_KEY_RELEASE, 135, 1));
        x.finish_poll();
        assert!(!x.held.contains_key(&135));
        assert_eq!(x.held[&108], alt);
        x.event(&event(XCB_KEY_PRESS, 46, 2));
        assert_eq!(x.held[&46].text, Some('ł'));

        x.pending_keys.clear();
        x.event(&event(XCB_KEY_RELEASE, 108, 3));
        x.finish_poll();
        assert!(matches!(
            x.pending_keys.as_slice(),
            [InputUpdate::Keyboard(key, None)] if *key == alt.release()
        ));
    }

    #[test]
    fn xcb_focus_snapshot_preserves_right_alt_with_second_selector() {
        check_right_alt_after_menu_release(ALTGR_MENU, 128);
    }

    #[test]
    fn xcb_focus_snapshot_preserves_right_alt_with_menu_mod1() {
        check_right_alt_after_menu_release(
            r#"type="CTRL_MENU", [ Menu, Alt_L ],
                actions[Group1]=[ NoAction(), SetMods(modifiers=Mod1) ]"#,
            136,
        );
    }

    #[test]
    fn xcb_focus_snapshot_preserves_right_alt_with_exclusive_menu_actions() {
        check_right_alt_after_menu_release(
            r#"type="CTRL_MENU", [ Alt_L, ISO_Level3_Shift ],
                actions[Group1]=[ SetMods(modifiers=Mod1+Mod4), SetMods(modifiers=Mod5) ]"#,
            200,
        );
    }

    #[test]
    fn xcb_suppression_covers_the_server_keycode_range() {
        let mut x = Input {
            focused: true,
            detectable: true,
            ..Default::default()
        };
        // A custom XKB map can assign a familiar key to the last keycode.
        for code in [63, 64, 255] {
            x.held.insert(code, HostKey::new(8, 14, KeyAction::Down));
        }
        x.discard();
        x.discard();
        for code in 0..=u8::MAX {
            assert_eq!(x.suppressed(code), matches!(code, 63 | 64 | 255));
        }
        x.event(&event(3, 255, 1));
        x.finish_poll();
        assert!(!x.suppressed(255));
        assert!(x.suppressed(63) && x.suppressed(64));
        x.leave();
        assert_eq!(x.suppressed, [0; 4]);
    }

    #[test]
    fn xcb_virtual_visibility_silences_held_keys_until_release() {
        use std::{cell::RefCell, rc::Rc};
        use VirtualWindowEvent::Keyboard;
        struct Wire(Input, Rc<RefCell<Vec<[u8; 32]>>>);
        impl NativeOsWindow for Wire {
            fn platform(&self) -> WsiPlatform {
                WsiPlatform::LinuxXcb
            }
            fn client_extent(&self) -> (u32, u32) {
                (100, 100)
            }
            fn poll_events(&mut self) -> WindowEventSnapshot {
                for e in self.1.borrow_mut().drain(..) {
                    self.0.event(&e);
                }
                self.0.finish_poll();
                WindowEventSnapshot::default()
            }
            fn discard_keyboard(&mut self) {
                self.0.discard();
            }
            fn take_input_updates(&mut self) -> Vec<InputUpdate> {
                std::mem::take(&mut self.0.pending_keys)
            }
            fn take_mouse_events(&mut self) -> Vec<(u32, u32, i32, i32)> {
                self.0.mouse.take_pending()
            }
            fn take_input_order(&mut self) -> InputOrder {
                std::mem::take(&mut self.0.order)
            }
            fn request_resize(&mut self, _: u32, _: u32) {}
            fn create_vk_surface(&self, _: &VulkanDevice) -> Result<VkSurfaceKHR, AlError> {
                unreachable!()
            }
        }
        let hwnd = 0xff00_574c_0193;
        let down = |t| event(2, 22, t);
        let up = |t| event(3, 22, t);
        for detectable in [true, false] {
            for minimize in [false, true] {
                register_virtual_hwnd(hwnd, "visibility", 100, 100, false);
                let (_, bridge) = attach_headless_hwnd_bridge(hwnd).unwrap();
                let wire = Rc::new(RefCell::new(Vec::new()));
                let mut window = VirtualHwndBridgeWindow {
                    hwnd,
                    bridge,
                    epoch: 0,
                    close_forwarded: false,
                    inner: Box::new(Wire(
                        Input {
                            detectable,
                            ..Default::default()
                        },
                        wire.clone(),
                    )),
                };
                let mut poll = |events: &[[u8; 32]]| {
                    wire.borrow_mut().extend_from_slice(events);
                    window.poll_events();
                    drain_virtual_hwnd_events(hwnd)
                };
                let show = |visible| {
                    if minimize {
                        let size = if visible { 100 } else { 0 };
                        update_virtual_hwnd_extent(hwnd, size, size);
                    } else {
                        set_visible(hwnd, visible);
                    }
                };
                assert!(poll(&[event(9, 0, 0), down(1)]).contains(&test_key(8, 14, true)));
                // A whole virtual visibility cycle between two native polls.
                show(false);
                show(true);
                let mut keys = poll(&[down(2)]);
                assert!(keys.contains(&test_key(8, 14, false)));
                assert!(!keys.iter().any(|e| {
                    matches!(e, Keyboard(k) if matches!(k.action, KeyAction::Down | KeyAction::Repeat))
                }));
                assert_eq!(virtual_hwnd_async_key_state(Some(hwnd), 8), 0);
                // Release while hidden. A new press after restore must work.
                show(false);
                poll(&[up(3)]);
                show(true);
                assert_eq!(poll(&[down(4)]), [test_key(8, 14, true)]);
                show(false);
                poll(&[up(5), down(6)]);
                if !detectable {
                    poll(&[up(7)]);
                }
                show(true);
                keys = poll(&[down(7), event(4, 1, 7)]);
                assert!(matches!(
                    keys.as_slice(),
                    [VirtualWindowEvent::Mouse { message: 0x201, .. }]
                ));
                assert_eq!(virtual_hwnd_async_key_state(Some(hwnd), 8), 0);
                keys = poll(&[up(8), down(9), up(10)]);
                keys.extend(poll(&[]));
                assert_eq!(keys, [test_key(8, 14, true), test_key(8, 14, false)]);
                // Native focus loss ends suppression even if the release
                // happens elsewhere and there is no corresponding KeyRelease.
                poll(&[down(11)]);
                show(false);
                poll(&[event(10, 0, 12)]);
                show(true);
                let focused = poll(&[event(9, 0, 13), event(11, 0, 0), down(14)]);
                assert!(focused.contains(&test_key(8, 14, true)));
                unregister_virtual_hwnd(hwnd);
            }
        }
    }

    fn keyboard_map() -> Option<xkb::Map> {
        xkb::Library::open(c"libxkbcommon.so.0")?;
        if !std::path::Path::new("/usr/share/X11/xkb/symbols/de").exists() {
            return None;
        }
        let bytes=b"xkb_keymap { xkb_keycodes { include \"evdev\" }; xkb_types { include \"complete\" }; xkb_compatibility { include \"complete\" }; xkb_symbols { include \"pc+de+us:2\" }; };\0";
        let id = std::thread::current().id();
        let path = std::env::temp_dir().join(format!("al-xkb-{}-{id:?}", std::process::id()));
        let mut file = std::fs::File::create_new(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        std::io::Write::write_all(&mut file, bytes).unwrap();
        Some(xkb::Map::read(file, 1, bytes.len() as u32).unwrap())
    }

    enum Device {
        X(Input),
        W(WaylandKeyboard),
    }
    impl Device {
        fn new(xcb: bool) -> Option<Self> {
            let map = Some(keyboard_map()?);
            Some(if xcb {
                Self::X(Input {
                    map,
                    focused: true,
                    detectable: true,
                    ..Default::default()
                })
            } else {
                Self::W(WaylandKeyboard {
                    map,
                    ..Default::default()
                })
            })
        }
        fn masks(&mut self, masks: [u32; 4]) {
            match self {
                Self::X(x) => x.update_masks(masks),
                Self::W(w) => w.modifiers(masks),
            }
        }
        fn drain(&mut self) -> Vec<InputUpdate> {
            std::mem::take(match self {
                Self::X(x) => &mut x.pending_keys,
                Self::W(w) => &mut w.pending,
            })
        }
    }

    #[test]
    fn keyboard_xkb_profile_follows_the_ordered_queue() {
        use KeyAction::*;
        use VirtualWindowEvent::Keyboard;
        let (a, b) = (0xff00_574c_0371, 0xff00_574c_0372);
        for xcb in [false, true] {
            for hwnd in [a, b] {
                register_virtual_hwnd(hwnd, "XKB", 10, 10, false);
            }
            // AD01 is server code 160 on XCB, evdev 16 on Wayland.
            let map = Some(xkb::custom_keys(
                xcb,
                "ISO_Level3_Shift",
                "SetMods(modifiers=Mod3)",
            ));
            let mut device = if xcb {
                Device::X(Input {
                    map,
                    focused: true,
                    detectable: true,
                    ..Default::default()
                })
            } else {
                Device::W(WaylandKeyboard {
                    map,
                    ..Default::default()
                })
            };
            let press = |device: &mut Device, down| match device {
                Device::X(x) => {
                    x.event(&event(if down { 2 } else { 3 }, 160, 1));
                    x.finish_poll();
                }
                Device::W(w) => w.key(16, down),
            };
            press(&mut device, true);
            push_virtual_hwnd_events(a, &device.drain(), None, false);
            assert!(virtual_hwnd_key_down(Some(a), 69));
            push_virtual_hwnd_mouse(b, &[(0x201, 0, 0, 0)]);
            device.masks([0, 0, 0, 1]);
            press(&mut device, true);
            press(&mut device, false);
            push_virtual_hwnd_events(a, &device.drain(), Some((8, 8)), false);
            assert!(!virtual_hwnd_key_down(Some(a), 69));
            let got = input_events(&[b, a]);
            let [(h, Keyboard(make), Some(first)), (mouse, VirtualWindowEvent::Mouse { .. }, None), (_, Keyboard(layout), Some(next)), (_, Keyboard(repeat), Some(active)), (_, Keyboard(up), None), (_, VirtualWindowEvent::Resized { .. }, None)] =
                &got[..]
            else {
                panic!("unexpected dispatch order")
            };
            assert_eq!((*h, *mouse, layout.action), (a, b, Layout));
            assert_ne!(first.id(), next.id());
            assert!(Arc::ptr_eq(next, active));
            assert_eq!((make.scan, make.vkey, make.text), (16, 69, Some('e')));
            assert_eq!(
                (repeat.action, repeat.vkey, repeat.text),
                (Repeat, 69, Some('q'))
            );
            assert_eq!((up.action, up.vkey, up.text), (Up, 69, None));
            assert_eq!(next.virtual_key(16), Some(81));

            // Compaction restores the held VK with the latest group, preserving the mouse.
            let mut queue = vec![InputUpdate::Keyboard(*make, Some(first.clone()))];
            queue.push(InputUpdate::Pointer(got[1].1));
            queue.push(InputUpdate::Keyboard(*layout, Some(next.clone())));
            queue.resize(8200, InputUpdate::Keyboard(*repeat, Some(next.clone())));
            queue.push(InputUpdate::plain(*up));
            push_virtual_hwnd_events(a, &queue, None, false);
            let drained = input_events(&[a]);
            assert!(matches!(drained[0].1, VirtualWindowEvent::Mouse { .. }));
            assert!(
                matches!(&drained[2], (_, Keyboard(k), Some(p)) if k.action == Held && k.vkey == 69 && Arc::ptr_eq(p,next))
            );
            assert_eq!(drained.last().unwrap().1, Keyboard(*up));
            assert!(drain_virtual_hwnd_events(a).is_empty());

            // The make selects ordinary Alt even when the new snapshot
            // reports an active LevelThree modifier from a different key.
            let alt = HostKey::new(165, 0xe038, Down);
            let locks = HostKey {
                action: Locks,
                altgr: true,
                ..*layout
            };
            let mut burst = vec![InputUpdate::Keyboard(alt, Some(first.clone()))];
            burst.resize(8193, InputUpdate::Keyboard(locks, Some(next.clone())));
            burst.push(InputUpdate::plain(alt.release()));
            push_virtual_hwnd_events(a, &burst, None, false);
            let compacted = input_events(&[a]);
            assert!(compacted.iter().any(|(_, event, profile)| {
                matches!(event, Keyboard(k) if k.action == Held && k.vkey == 165 && !k.altgr)
                    && profile.as_ref().is_some_and(|p| Arc::ptr_eq(p, next))
            }));

            // A release triggers compaction after the second HWND changes the group.
            push_virtual_hwnd_events(a, &queue[..8193], None, false);
            push_virtual_hwnd_events(
                b,
                &[InputUpdate::Keyboard(*layout, Some(first.clone()))],
                None,
                false,
            );
            push_virtual_hwnd_events(a, &[InputUpdate::plain(*up)], None, false);
            let final_events = input_events(&[a, b]);
            let (last, _, profile) = final_events.iter().rev().find(|e| e.2.is_some()).unwrap();
            assert_eq!(*last, b);
            assert!(Arc::ptr_eq(profile.as_ref().unwrap(), first));
            for hwnd in [a, b] {
                unregister_virtual_hwnd(hwnd);
            }
        }
    }

    #[test]
    fn wayland_snapshot_ctrl_before_altgr() {
        use KeyAction::*;
        let Some(map) = keyboard_map() else { return };
        let mut w = WaylandKeyboard {
            map: Some(map),
            ..Default::default()
        };
        let take = |w: &mut WaylandKeyboard| {
            w.pending
                .drain(..)
                .map(|update| {
                    let InputUpdate::Keyboard(k, _) = update else {
                        unreachable!()
                    };
                    assert_eq!(k.layout, 0x407);
                    (k.vkey, k.action)
                })
                .collect::<Vec<_>>()
        };
        for (code, vk) in [(97, 163), (29, 162)] {
            for snapshot in [[100, code, 100], [code, 100, code]] {
                for alt_first in [true, false] {
                    w.snapshot = snapshot.to_vec();
                    w.restore_snapshot();
                    assert_eq!(take(&mut w), [(vk, Held), (165, Held)]);
                    assert!(w.repeating.is_none());
                    let release = if alt_first {
                        [(100, 165), (code, vk)]
                    } else {
                        [(code, vk), (100, 165)]
                    };
                    for (key, _) in release {
                        w.key(key, false);
                    }
                    assert_eq!(take(&mut w), release.map(|(_, v)| (v, Up)));
                }
            }
        }
        w.key(100, true);
        w.key(97, true);
        assert_eq!(take(&mut w), [(165, Down), (163, Down)]);
    }

    #[test]
    fn keyboard_refresh_mod5_only() {
        let mut got = Vec::new();
        for xcb in [true, false] {
            let Some(mut d) = Device::new(xcb) else {
                return;
            };
            d.masks([128, 0, 0, 1]);
            d.drain();
            for level in [0, 0, 128, 128] {
                d.masks([level, 0, 0, 1]);
                for item in d.drain() {
                    let InputUpdate::Keyboard(k, _) = item else {
                        unreachable!()
                    };
                    got.push((xcb, k.action, k.layout, k.locks, k.altgr));
                }
            }
        }
        assert_eq!(
            got,
            [true, false]
                .into_iter()
                .flat_map(|xcb| [false, true].map(|level| (xcb, KeyAction::Locks, 0x409, 0, level)))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn keyboard_refresh_overflow() {
        use KeyAction::*;
        use VirtualWindowEvent::Keyboard;
        let hwnd = 0xff00_574c_0194;
        let mut got = Vec::new();
        for altgr in [true, false] {
            register_virtual_hwnd(hwnd, "overflow", 1, 1, false);
            let down = HostKey {
                altgr,
                layout: 0x407,
                ..HostKey::new(90, 21, Down)
            };
            let layout = HostKey {
                altgr: !altgr,
                layout: 0x409,
                locks: 1,
                ..HostKey::new(0, 0, Layout)
            };
            let mut queue = vec![InputUpdate::plain(down), InputUpdate::plain(layout)];
            for _ in 0..4095 {
                for action in [Down, Up] {
                    queue.push(InputUpdate::plain(HostKey::new(65, 30, action)));
                }
            }
            let up = HostKey { action: Up, ..down };
            queue.push(InputUpdate::plain(up));
            assert_eq!(queue.len(), 8193);
            push_virtual_hwnd_events(hwnd, &queue, None, false);
            let events = drain_virtual_hwnd_events(hwnd);
            unregister_virtual_hwnd(hwnd);
            let [Keyboard(change), Keyboard(key), Keyboard(release)] = events[..] else {
                panic!("unexpected recovery")
            };
            assert_eq!((change, release), (layout, up));
            got.push((
                key.action, key.vkey, key.scan, key.layout, key.locks, key.altgr,
            ));
        }
        assert_eq!(
            got,
            [
                (Held, 90, 21, 0x409, 1, false),
                (Held, 90, 21, 0x409, 1, true)
            ]
        );
    }

    #[test]
    fn keyboard_refresh_restore() {
        use VirtualWindowEvent::Keyboard;
        #[derive(Clone, Copy, Debug)]
        enum Case {
            Unchanged,
            Switch,
            Missing,
            Leave,
            LateLeave,
        }
        use Case::*;
        struct Wire(Device, Case, u8);
        impl NativeOsWindow for Wire {
            fn platform(&self) -> WsiPlatform {
                match self.0 {
                    Device::X(_) => WsiPlatform::LinuxXcb,
                    Device::W(_) => WsiPlatform::LinuxWayland,
                }
            }
            fn client_extent(&self) -> (u32, u32) {
                (100, 100)
            }
            fn poll_events(&mut self) -> WindowEventSnapshot {
                self.2 += 1;
                match (self.2, self.1) {
                    (1, _) => {
                        self.0.masks([0, 0, 2, 0]);
                        match &mut self.0 {
                            Device::X(x) => x.event(&event(2, 22, 1)),
                            Device::W(w) => {
                                w.configure_repeat(30, 0, Instant::now());
                                w.key(14, true);
                            }
                        }
                    }
                    (2, Switch) => self.0.masks([128, 0, 18, 1]),
                    (2, Missing) => match &mut self.0 {
                        Device::X(x) => {
                            x.map = None;
                            x.signal(KeyAction::Layout);
                        }
                        Device::W(w) => {
                            w.map = None;
                            w.signal(KeyAction::Layout);
                        }
                    },
                    (2, Leave) | (3, LateLeave) => match &mut self.0 {
                        Device::X(x) => x.leave(),
                        Device::W(w) => w.leave(),
                    },
                    (3, Unchanged | Switch | Missing) => match &mut self.0 {
                        Device::X(x) => x.event(&event(2, 22, 2)),
                        Device::W(w) => w.tick(Instant::now()),
                    },
                    _ => {}
                }
                WindowEventSnapshot::default()
            }
            fn keyboard_snapshot(&self) -> Option<InputUpdate> {
                match &self.0 {
                    Device::X(x) => x.keyboard_snapshot(),
                    Device::W(w) => {
                        let inside = !matches!(self.1, Leave) || self.2 < 2;
                        inside.then(|| InputUpdate::signal(w.map.as_ref(), KeyAction::Layout))
                    }
                }
            }
            fn take_input_updates(&mut self) -> Vec<InputUpdate> {
                self.0.drain()
            }
            fn discard_keyboard(&mut self) {
                match &mut self.0 {
                    Device::X(x) => x.discard(),
                    Device::W(w) => w.discard(),
                }
            }
            fn request_resize(&mut self, _: u32, _: u32) {}
            fn create_vk_surface(&self, _: &VulkanDevice) -> Result<VkSurfaceKHR, AlError> {
                unreachable!()
            }
        }
        let hwnd = 0xff00_574c_0195;
        let mut got = Vec::new();
        let mut expected = Vec::new();
        for xcb in [true, false] {
            for case in [Leave, LateLeave, Unchanged, Switch, Missing] {
                let Some(device) = Device::new(xcb) else {
                    return;
                };
                register_virtual_hwnd(hwnd, "restore", 100, 100, false);
                let (_, bridge) = attach_headless_hwnd_bridge(hwnd).unwrap();
                let mut window = VirtualHwndBridgeWindow {
                    hwnd,
                    bridge,
                    epoch: 0,
                    close_forwarded: false,
                    inner: Box::new(Wire(device, case, 0)),
                };
                let mut poll = || {
                    window.poll_events();
                    drain_virtual_hwnd_events(hwnd)
                };
                assert!(poll()
                    .iter()
                    .any(|e| matches!(e,Keyboard(k) if k.action==KeyAction::Down)));
                update_virtual_hwnd_extent(hwnd, 0, 0);
                poll();
                update_virtual_hwnd_extent(hwnd, 100, 100);
                let mut events = poll();
                events.retain(|e| !matches!(e,Keyboard(k) if k.action==KeyAction::Reset));
                assert!(poll().is_empty());
                assert_eq!(virtual_hwnd_async_key_state(Some(hwnd), 8), 0);
                unregister_virtual_hwnd(hwnd);
                let mut k = HostKey::new(0, 0, KeyAction::Layout);
                match case {
                    Leave | LateLeave => assert!(events.is_empty(), "{case:?}"),
                    _ => {
                        if matches!(case, Unchanged) {
                            k.layout = 0x407;
                            k.locks = 1;
                        }
                        if matches!(case, Switch) {
                            k.layout = 0x409;
                            k.locks = 3;
                            k.altgr = true;
                        }
                        expected.push(vec![Keyboard(k)]);
                        got.push(events);
                    }
                }
            }
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn xcb_resize_during_restore_pairs_fresh_presses() {
        use VirtualWindowEvent::{Keyboard, Mouse};

        // Use the real resize, dispatch and bridge paths with a local wire
        // queue. All connection operations used here (including Drop) are
        // stubbed. No X server is contacted.
        thread_local! {
            static WIRE: std::cell::RefCell<VecDeque<[u8;32]>> = const { std::cell::RefCell::new(VecDeque::new()) };
        }
        unsafe extern "C" fn poll(_: *mut c_void) -> *mut XcbGenericEvent {
            unsafe extern "C" {
                fn malloc(n: usize) -> *mut c_void;
            }
            let Some(bytes) = WIRE.with_borrow_mut(VecDeque::pop_front) else {
                return ptr::null_mut();
            };
            // SAFETY: XcbWindow consumes a 32-byte wire prefix and calls
            // free once. malloc provides alignment and matching ownership.
            unsafe {
                let p = malloc(std::mem::size_of::<XcbGenericEvent>()).cast::<[u8; 32]>();
                if !p.is_null() {
                    p.write(bytes);
                }
                p.cast()
            }
        }
        extern "C" fn configure(_: *mut c_void, _: u32, _: u16, _: *const u32) -> u32 {
            1
        }
        extern "C" fn destroy(_: *mut c_void, _: u32) -> u32 {
            1
        }
        extern "C" fn disconnect(_: *mut c_void) {}
        extern "C" fn flush(_: *mut c_void) -> i32 {
            1
        }
        extern "C" fn status(_: *mut c_void) -> i32 {
            0
        }
        let enqueue = |events: &[[u8; 32]]| WIRE.with_borrow_mut(|q| q.extend(events));

        let hwnd = 0xff00_574c_0196;
        let mut releases = Vec::new();
        for detectable in [true, false] {
            for path in 0..3 {
                let Some(mut fns) = XcbFns::open() else {
                    return;
                };
                fns.configure_window = configure;
                fns.poll_for_event = poll;
                fns.destroy_window = destroy;
                fns.disconnect = disconnect;
                fns.flush = flush;
                fns.connection_has_error = status;
                let x = XcbWindow {
                    fns,
                    conn: ptr::dangling_mut::<u8>().cast(),
                    window: 1,
                    wm_delete_atom: 0,
                    width: 100,
                    height: 100,
                    resized: false,
                    should_close: false,
                    input: Input {
                        detectable,
                        ..Default::default()
                    },
                };
                register_virtual_hwnd(hwnd, "restore", 100, 100, false);
                let (_, bridge) = attach_headless_hwnd_bridge(hwnd).unwrap();
                let mut window = VirtualHwndBridgeWindow {
                    hwnd,
                    bridge,
                    epoch: 0,
                    close_forwarded: false,
                    inner: Box::new(x),
                };
                enqueue(&[event(9, 0, 0), event(2, 22, 1)]);
                window.poll_events();
                assert!(drain_virtual_hwnd_events(hwnd).contains(&test_key(8, 14, true)));
                update_virtual_hwnd_extent(hwnd, 0, 0);
                window.poll_events();
                drain_virtual_hwnd_events(hwnd);
                update_virtual_hwnd_extent(hwnd, 120, 110);
                // Held Backspace repeats, fresh A down, then a mouse press.
                enqueue(&[event(2, 22, 2), event(2, 38, 3), event(4, 1, 4)]);
                match path {
                    0 => {}                               // Poll synchronizes the pending resize.
                    1 => window.sync_pending_resize(),    // Present or ResizeBuffers.
                    _ => window.request_resize(120, 110), // Explicit resize.
                }
                assert_eq!(window.client_extent(), (120, 110));
                let resized = window.poll_events().resized_to;
                let events = drain_virtual_hwnd_events(hwnd);
                assert!(
                    matches!(events.as_slice(), [
                        Keyboard(HostKey { action: KeyAction::Layout, .. }),
                        down, Mouse { message: 0x201, .. }
                    ] if *down == test_key(65, 30, true)),
                    "{events:?}"
                );
                assert_eq!(virtual_hwnd_async_key_state(Some(hwnd), 8), 0);
                assert_eq!(virtual_hwnd_async_key_state(Some(hwnd), 65), i16::MIN | 1);
                enqueue(&[event(3, 22, 5), event(3, 38, 6)]);
                window.poll_events();
                window.poll_events(); // Permit one deferred classic release.
                let release = (
                    drain_virtual_hwnd_events(hwnd),
                    virtual_hwnd_key_down(Some(hwnd), 65),
                    virtual_hwnd_async_key_state(Some(hwnd), 65),
                );
                enqueue(&[event(2, 38, 7), event(3, 38, 8)]);
                window.poll_events();
                window.poll_events();
                assert_eq!(
                    drain_virtual_hwnd_events(hwnd),
                    [test_key(65, 30, true), test_key(65, 30, false)]
                );
                releases.push((
                    resized,
                    release,
                    virtual_hwnd_async_key_state(Some(hwnd), 65),
                ));
                // A later ConfigureNotify from the window manager remains
                // authoritative and is delivered exactly once.
                let mut cfg = event(XCB_CONFIGURE_NOTIFY, 0, 0);
                cfg[20..22].copy_from_slice(&128u16.to_ne_bytes());
                cfg[22..24].copy_from_slice(&112u16.to_ne_bytes());
                enqueue(&[cfg]);
                assert_eq!(window.poll_events().resized_to, Some((128, 112)));
                assert_eq!(window.client_extent(), (128, 112));
                assert_eq!(window.poll_events().resized_to, None);
                assert_eq!(
                    drain_virtual_hwnd_events(hwnd),
                    [VirtualWindowEvent::Resized {
                        width: 128,
                        height: 112
                    }]
                );
                unregister_virtual_hwnd(hwnd);
            }
        }
        assert_eq!(
            releases,
            vec![
                (
                    Some((120, 110)),
                    (vec![test_key(65, 30, false)], false, 0),
                    1
                );
                6
            ]
        );
    }

    #[test]
    fn xcb_repeat_across_polls() {
        for (detectable, next, expected) in [
            (false, 2, KeyAction::Repeat),
            (false, 3, KeyAction::Down),
            (true, 2, KeyAction::Down),
        ] {
            let mut x = Input {
                detectable,
                ..Default::default()
            };
            x.event(&event(9, 0, 0));
            x.event(&event(2, 38, 1));
            x.event(&event(3, 38, 2));
            x.finish_poll();
            if detectable {
                assert!(x.held.is_empty());
            }
            x.event(&event(2, 38, next));
            assert!(
                matches!(x.pending_keys.last(),Some(InputUpdate::Keyboard(k, _)) if k.action==expected)
            );
            x.event(&event(3, 38, 4));
            x.finish_poll();
            x.finish_poll();
            assert!(x.held.is_empty());
            assert!(
                matches!(x.pending_keys.last(),Some(InputUpdate::Keyboard(k, _)) if k.action==KeyAction::Up)
            );
        }
    }

    #[test]
    fn xcb_repeat_and_repress() {
        use KeyAction::{Down, Repeat, Up};
        for (detect, t, expected) in [
            (false, 2, vec![Down, Repeat, Up]),
            (false, 3, vec![Down, Up, Down, Up]),
            (true, 2, vec![Down, Up, Down, Up]),
        ] {
            let got = sequence(
                detect,
                &[(9, 0, 0), (2, 38, 1), (3, 38, 2), (2, 38, t), (3, 38, 4)],
            );
            let actions = got
                .iter()
                .filter_map(|e| {
                    if let VirtualWindowEvent::Keyboard(k) = e {
                        Some(k.action)
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(actions, expected);
        }
        let got = sequence(true, &[(9, 0, 0), (2, 38, 1), (2, 38, 2), (3, 38, 3)]);
        assert!(matches!(
            got[1],
            VirtualWindowEvent::Keyboard(HostKey { action: Repeat, .. })
        ));
    }
}
