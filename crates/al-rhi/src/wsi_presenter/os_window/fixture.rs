//! Drive the normal Wayland keymap reader, event queue and guest pump without a display.
use super::*;

pub struct TestKeyboard(WaylandKeyboard);

impl TestKeyboard {
    pub fn new(symbols: &str) -> Self {
        Self::with_symbols(symbols, "")
    }

    pub fn with_symbols(symbols: &str, body: &str) -> Self {
        let map = format!(
            r#"xkb_keymap {{
            xkb_keycodes {{ include "evdev" }};
            xkb_types {{ include "complete" }};
            xkb_compatibility {{ include "complete" }};
            xkb_symbols {{ include "pc+{symbols}" {body} }};
        }};"#
        );
        Self::from_keymap(&map)
    }

    pub fn from_keymap(source: &str) -> Self {
        let map = format!("{source}\0");
        let path = std::env::temp_dir().join(format!(
            "al-guest-keyboard-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let mut file = std::fs::File::create_new(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        std::io::Write::write_all(&mut file, map.as_bytes()).unwrap();
        let map = xkb::Map::read(file, 1, map.len() as u32).unwrap_or_else(|error| {
            let includes: Vec<_> = source
                .split("include \"")
                .skip(1)
                .filter_map(|s| s.split_once('"').map(|(name, _)| name))
                .collect();
            if matches!(error, xkb::Failure::Invalid) && !includes.is_empty() {
                panic!(
                    "Invalid XKB test keymap with includes {includes:?}. \
                     Check the keymap, installed XKB layout data and XKB_CONFIG_ROOT."
                );
            }
            panic!("XKB test layout: {error:?}");
        });
        let mut state = WaylandKeyboard {
            map: Some(map),
            ..Default::default()
        };
        state.signal(KeyAction::Layout);
        Self(state)
    }

    pub fn disable_projection(&mut self) {
        self.0.map.as_mut().unwrap().disable_projection();
        self.0.pending.clear();
        self.0.signal(KeyAction::Layout);
    }

    pub fn send(&mut self, hwnd: u64, masks: [u32; 4], keys: &[(u32, bool)]) {
        self.0.modifiers(masks);
        for &(code, down) in keys {
            self.0.key(code, down);
        }
        self.flush(hwnd);
    }

    pub fn enter_held(&mut self, hwnd: u64, masks: [u32; 4], keys: &[u32]) {
        // Wayland supplies the unordered key array on enter and the masks next.
        self.0.snapshot = keys.to_vec();
        self.0.modifiers(masks);
        self.0.restore_snapshot();
        self.flush(hwnd);
    }

    fn flush(&mut self, hwnd: u64) {
        push_virtual_hwnd_events(hwnd, &self.0.pending, None, false);
        self.0.pending.clear();
    }

    pub fn profile(&self) -> Arc<KeyboardProfile> {
        self.0
            .map
            .as_ref()
            .unwrap()
            .profile()
            .expect("XKB projection")
    }
}
