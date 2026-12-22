//! One optional map/state pair per keyboard. No library or server dependency
//! on headless startup. All calls run on the owning window's dispatch path.
use super::*;
use std::ffi::CStr;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(test)]
mod catalog;
mod profile;
#[cfg(test)]
mod profile_tests;

use keyboard::KeyboardProfile;
use profile::Projection;
#[cfg(test)]
pub(super) use profile_tests::custom_keys;

#[derive(Debug, Clone, Copy)]
pub(super) enum Failure {
    Library,
    Connection,
    Missing,
    Invalid,
}

#[cfg(any(test, feature = "xkb-test"))]
fn map_from_text(text: &str, xcb: bool) -> Result<Map, Failure> {
    use std::io::Write;
    let path = std::env::temp_dir().join(format!(
        "al-profile-{}-{:?}",
        std::process::id(),
        std::thread::current().id(),
    ));
    let mut file = File::create_new(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    file.write_all(text.as_bytes()).unwrap();
    file.write_all(&[0]).unwrap();
    let size = (text.len() + 1) as u32;
    if xcb {
        Map::read_text(file, 1, size, true)
    } else {
        Map::read(file, 1, size)
    }
}

#[cfg(any(test, feature = "xkb-test"))]
#[track_caller]
pub(super) fn test_map(source: &str, xcb: bool) -> Map {
    let error = match map_from_text(source, xcb) {
        Ok(map) => return map,
        Err(error) => error,
    };
    let includes: Vec<_> = source
        .split("include \"")
        .skip(1)
        .filter_map(|s| s.split_once('"').map(|(name, _)| name))
        .collect();
    if matches!(error, Failure::Invalid) && !includes.is_empty() {
        panic!(
            "Invalid XKB test keymap with includes {includes:?}. \
             Check the keymap, installed XKB layout data and XKB_CONFIG_ROOT."
        );
    }
    panic!("XKB test layout: {error:?}");
}

/// Each keyboard reports only the transition to fallback. A successful
/// map, including a custom layout, silently arms the next report.
#[derive(Default)]
pub(super) struct Fallback {
    missing_map: bool,
    projection_reported: Option<Arc<AtomicBool>>,
}

impl Fallback {
    pub(super) fn install(&mut self, backend: &str, result: Result<Map, Failure>) -> Option<Map> {
        self.report(backend, result.as_ref().err().copied(), std::io::stderr());
        let Some(mut map) = result.ok() else {
            if let Some(reported) = &self.projection_reported {
                reported.store(false, Ordering::Relaxed);
            }
            return None;
        };
        // Reinstalling a map does not rearm the warning until an actual
        // live sample succeeds, even when the map has a new generation.
        map.keyboard_projection_reported = Some(Arc::clone(
            self.projection_reported.get_or_insert_with(Arc::default),
        ));
        Some(map)
    }

    fn report(&mut self, backend: &str, reason: Option<Failure>, mut out: impl std::io::Write) {
        let already = std::mem::replace(&mut self.missing_map, reason.is_some());
        if already {
            return;
        }
        let reason = match reason {
            None => return,
            Some(Failure::Library) => "XKB library or symbol unavailable",
            Some(Failure::Connection) => "XKB connection unavailable",
            Some(Failure::Missing) => "no keymap",
            Some(Failure::Invalid) => "invalid keymap",
        };
        // A closed stderr must not unwind through a Wayland listener.
        let _ = writeln!(
            out,
            "[al-rhi] {backend} keyboard using built-in US fallback ({reason})"
        );
    }
}

#[test]
fn keyboard_fallback_reports_only_transitions() {
    use Failure::*;
    let mut fallback = Fallback::default();
    let mut log = Vec::new();
    for reason in [
        None,
        Some(Missing),
        Some(Missing),
        Some(Invalid),
        None,
        None,
        Some(Invalid),
    ] {
        fallback.report("Wayland", reason, &mut log);
    }
    assert_eq!(
        String::from_utf8(log).unwrap(),
        concat!(
            "[al-rhi] Wayland keyboard using built-in US fallback (no keymap)\n",
            "[al-rhi] Wayland keyboard using built-in US fallback (invalid keymap)\n"
        )
    );
    let mut log = Vec::new();
    let mut x = Fallback::default();
    x.report("XCB", Some(Connection), &mut log);
    x.report("XCB", None, &mut log);
    x.report("XCB", Some(Library), &mut log);
    assert_eq!(
        String::from_utf8(log).unwrap(),
        concat!(
            "[al-rhi] XCB keyboard using built-in US fallback (XKB connection unavailable)\n",
            "[al-rhi] XCB keyboard using built-in US fallback (XKB library or symbol unavailable)\n"
        )
    );
    Fallback::default().report("XCB", Some(Library), &mut [][..]);
}

pub(super) type Ptr = *mut c_void;
#[derive(Clone, Copy)]
pub(super) struct Library(pub(super) Ptr);

// SAFETY: Once loaded into a process-lifetime `OnceLock`, the shared library handle is
// immutable and stays resident for the lifetime of the process (never `dlclose`d on drop).
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    pub(super) fn open(name: &CStr) -> Option<Self> {
        static XKB_COMMON: std::sync::OnceLock<Option<Library>> = std::sync::OnceLock::new();
        if name == c"libxkbcommon.so.0" {
            return *XKB_COMMON.get_or_init(|| Self::open_uncached(name));
        }
        Self::open_uncached(name)
    }

    fn open_uncached(name: &CStr) -> Option<Self> {
        // SAFETY: name is terminated. Resolve eagerly to catch incomplete installations.
        let p = unsafe { dlopen(name.as_ptr().cast(), 2) };
        if p.is_null() {
            None
        } else {
            Some(Self(p))
        }
    }
}

#[test]
fn xkb_library_handle_is_process_resident_and_reused() {
    let first = Library::open(c"libxkbcommon.so.0");
    let second = Library::open(c"libxkbcommon.so.0");
    match (first, second) {
        (Some(a), Some(b)) => {
            assert_eq!(a.0, b.0, "libxkbcommon handle must be reused across opens");
            let _ = a;
            let third = Library::open(c"libxkbcommon.so.0").expect("handle stays resident");
            assert_eq!(third.0, b.0);
        }
        (None, None) => {}
        _ => panic!("inconsistent libxkbcommon availability across repeated opens"),
    }
}

// Spec: https://xkbcommon.org/doc/current/group__state.html
// Spec: https://xkbcommon.org/doc/current/group__keymap.html
type Release = unsafe extern "C" fn(Ptr);
type Named = unsafe extern "C" fn(Ptr, *const i8) -> i32;
type Lookup = unsafe extern "C" fn(Ptr, u32) -> u32;
/// Proven actions from a native focus snapshot, indexed by modifier role.
#[derive(Clone, Copy, Default)]
pub(super) struct HeldActions([Option<u32>; 3]);

impl HeldActions {
    fn active(self, scan: u16, code: u32) -> Option<bool> {
        let slot = match scan {
            profile::RIGHT_ALT => 0,
            42 => 1,
            54 => 2,
            _ => return None,
        };
        Some(self.0[slot] == Some(code))
    }
}

pub(super) struct Map {
    _lib: Library,
    keymap: Ptr,
    state: Ptr,
    release_map: Release,
    release_state: Release,
    update: unsafe extern "C" fn(Ptr, u32, u32, u32, u32, u32, u32) -> u32,
    name: unsafe extern "C" fn(Ptr, u32) -> *const i8,
    projection: Option<Projection>,
    local_projection_reported: AtomicBool,
    keyboard_projection_reported: Option<Arc<AtomicBool>>,
    xcb: bool,
    group: Lookup,
    sym: Lookup,
    utf32: Lookup,
    led: Named,
    repeat: unsafe extern "C" fn(Ptr, u32) -> i32,
    active: unsafe extern "C" fn(Ptr, *const i8, u32) -> i32,
}
impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: each non-null pointer owns a reference. Both unrefs accept NULL.
        unsafe {
            (self.release_state)(self.state);
            (self.release_map)(self.keymap);
        }
    }
}

impl Map {
    // Spec: https://xkbcommon.org/doc/current/group__context.html
    pub(super) fn build(
        make: impl FnOnce(Ptr, Ptr) -> Option<(Ptr, Ptr)>,
    ) -> Result<Self, Failure> {
        use Failure::{Invalid, Library as Unavailable};
        let lib = Library::open(c"libxkbcommon.so.0").ok_or(Unavailable)?;
        let p = lib.0;
        // SAFETY: all symbols have the documented C signatures. Resolve every
        // destructor before acquiring objects. Map keeps the library loaded.
        unsafe {
            let create: unsafe extern "C" fn(i32) -> Ptr =
                dl_sym(p, c"xkb_context_new").ok_or(Unavailable)?;
            let release: Release = dl_sym(p, c"xkb_context_unref").ok_or(Unavailable)?;
            // Spec: https://xkbcommon.org/doc/current/group__logging.html
            let level: unsafe extern "C" fn(Ptr, i32) =
                dl_sym(p, c"xkb_context_set_log_level").ok_or(Unavailable)?;
            let mut map = Self {
                _lib: lib,
                keymap: ptr::null_mut(),
                state: ptr::null_mut(),
                release_map: dl_sym(p, c"xkb_keymap_unref").ok_or(Unavailable)?,
                release_state: dl_sym(p, c"xkb_state_unref").ok_or(Unavailable)?,
                update: dl_sym(p, c"xkb_state_update_mask").ok_or(Unavailable)?,
                name: dl_sym(p, c"xkb_keymap_key_get_name").ok_or(Unavailable)?,
                projection: Projection::load(p),
                local_projection_reported: AtomicBool::new(false),
                keyboard_projection_reported: None,
                xcb: true,
                group: dl_sym(p, c"xkb_state_serialize_layout").ok_or(Unavailable)?,
                sym: dl_sym(p, c"xkb_state_key_get_one_sym").ok_or(Unavailable)?,
                utf32: dl_sym(p, c"xkb_state_key_get_utf32").ok_or(Unavailable)?,
                repeat: dl_sym(p, c"xkb_keymap_key_repeats").ok_or(Unavailable)?,
                led: dl_sym(p, c"xkb_state_led_name_is_active").ok_or(Unavailable)?,
                active: dl_sym(p, c"xkb_state_mod_name_is_active").ok_or(Unavailable)?,
            };
            let context = create(0);
            if context.is_null() {
                return Err(Unavailable);
            }
            // Limit native diagnostics to critical internal failures. A parser
            // error may otherwise print material from a custom keymap.
            level(context, 10);
            let pair = make(p, context);
            release(context);
            (map.keymap, map.state) = pair.ok_or(Unavailable)?;
            if map.keymap.is_null() || map.state.is_null() {
                Err(Invalid)
            } else {
                Ok(map)
            }
        }
    }

    // Spec: https://wayland.freedesktop.org/docs/html/apa.html (wl_keyboard.keymap)
    pub(super) fn read(file: File, format: u32, size: u32) -> Result<Self, Failure> {
        Self::read_text(file, format, size, false)
    }

    fn read_text(file: File, format: u32, size: u32, xcb: bool) -> Result<Self, Failure> {
        use Failure::Invalid;
        // Positional reads tolerate truncation without SIGBUS and ignore fd offsets.
        if format != 1
            || !(2..=4 * 1024 * 1024).contains(&size)
            || !file.metadata().is_ok_and(|m| m.is_file())
        {
            return Err(Invalid);
        }
        let mut bytes = vec![0; size as usize];
        file.read_exact_at(&mut bytes, 0).map_err(|_| Invalid)?;
        let text = CStr::from_bytes_with_nul(&bytes).map_err(|_| Invalid)?;
        let mut map = Self::build(|lib, ctx| {
            // SAFETY: the string outlives parsing, ctx belongs to build, and the
            // returned pair transfers its initial references to Map.
            unsafe {
                let parse: unsafe extern "C" fn(Ptr, *const i8, i32, i32) -> Ptr =
                    dl_sym(lib, c"xkb_keymap_new_from_string")?;
                let state: unsafe extern "C" fn(Ptr) -> Ptr = dl_sym(lib, c"xkb_state_new")?;
                let map = parse(ctx, text.as_ptr(), 1, 0);
                Some((
                    map,
                    if map.is_null() {
                        ptr::null_mut()
                    } else {
                        state(map)
                    },
                ))
            }
        })?;
        map.xcb = xcb;
        Ok(map)
    }

    fn level_three(&self) -> bool {
        self.active(c"LevelThree")
            || self
                .projection
                .as_ref()
                .is_some_and(|p| p.level_three(self))
    }

    pub(super) fn profile(&self) -> Option<Arc<KeyboardProfile>> {
        self.profile_with_warning(std::io::stderr)
    }

    fn profile_with_warning<W: std::io::Write>(
        &self,
        output: impl FnOnce() -> W,
    ) -> Option<Arc<KeyboardProfile>> {
        let profile = self.projection.as_ref().and_then(|p| p.profile(self));
        let unavailable = profile.is_none();
        let reported = self
            .keyboard_projection_reported
            .as_deref()
            .unwrap_or(&self.local_projection_reported);
        if unavailable != reported.load(Ordering::Relaxed) {
            // Sampling and map installation both run on the dispatch thread.
            reported.store(unavailable, Ordering::Relaxed);
            if unavailable {
                // A closed stderr must not unwind through a Wayland listener.
                let _ = writeln!(
                    output(),
                    "[al-rhi] XKB keyboard profile unavailable. Live input remains available."
                );
            }
        }
        profile
    }

    #[cfg(feature = "xkb-test")]
    pub(super) fn disable_projection(&mut self) {
        self.projection = None;
    }

    pub(super) fn masks(&mut self, [d, l, k, group]: [u32; 4]) -> Option<KeyAction> {
        let before = (self.group(), self.locks(), self.level_three());
        // SAFETY: the compositor provides complete effective group and modifier masks.
        unsafe {
            (self.update)(self.state, d, l, k, 0, 0, group);
        }
        if self.group() != before.0 {
            Some(KeyAction::Layout)
        } else if self.locks() != before.1 || self.level_three() != before.2 {
            // A level change alone must preserve pending composition.
            Some(KeyAction::Locks)
        } else {
            None
        }
    }
    // Spec: https://xkbcommon.org/doc/current/group__keymap.html (key names)
    // Conventional XKB row names identify physical positions even on servers
    // whose logical keycodes differ from the Linux evdev numbering.
    pub(super) fn position(&self, code: u32) -> Option<(u16, u16)> {
        // SAFETY: name points into this live immutable map until unref.
        let name = unsafe {
            let p = (self.name)(self.keymap, code);
            if p.is_null() {
                return None;
            }
            CStr::from_ptr(p).to_bytes()
        };
        let row = |a: u8, b: u8| u32::from((a - b'0') * 10 + (b - b'0'));
        let ev = match name {
            [b'A', r @ (b'E' | b'D' | b'C' | b'B'), a @ b'0'..=b'1', b @ b'0'..=b'9'] => {
                let i = row(*a, *b);
                match (*r, i) {
                    (b'E', 1..=12) => 1 + i,
                    (b'D', 1..=12) => 15 + i,
                    (b'C', 1..=11) => 29 + i,
                    (b'B', 1..=10) => 43 + i,
                    _ => return None,
                }
            }
            b"RTRN" => 28,
            b"KPEN" => 96,
            b"LCTL" => 29,
            b"RCTL" => 97,
            b"LFSH" => 42,
            b"RTSH" => 54,
            b"LALT" => 56,
            b"RALT" => 100,
            b"LSGT" => 86,
            b"BKSL" => 43,
            b"TLDE" => 41,
            b"SPCE" => 57,
            b"ESC" => 1,
            b"BKSP" => 14,
            b"TAB" => 15,
            b"HOME" => 102,
            b"UP" => 103,
            b"PGUP" => 104,
            b"LEFT" => 105,
            b"RGHT" => 106,
            b"END" => 107,
            b"DOWN" => 108,
            b"PGDN" => 109,
            b"INS" => 110,
            b"DELE" => 111,
            _ => return None,
        };
        position(ev)
    }

    pub(super) fn repeats(&self, code: u32) -> bool {
        // SAFETY: immutable map and the same XKB code used for lookup.
        unsafe { (self.repeat)(self.keymap, code) != 0 }
    }
    pub(super) fn group(&self) -> u32 {
        // SAFETY: live state, XKB_STATE_LAYOUT_EFFECTIVE.
        unsafe { (self.group)(self.state, 1 << 7) }
    }
    pub(super) fn active(&self, name: &CStr) -> bool {
        // SAFETY: live state, terminated modifier name, XKB_STATE_MODS_EFFECTIVE.
        unsafe { (self.active)(self.state, name.as_ptr(), 1 << 3) > 0 }
    }
    pub(super) fn locks(&self) -> u8 {
        [c"Caps Lock", c"Num Lock", c"Scroll Lock"]
            .iter()
            .enumerate()
            .fold(0, |bits, (i, name)| {
                // SAFETY: LED names are static C strings and state owns the corresponding map.
                bits | (u8::from(unsafe { (self.led)(self.state, name.as_ptr()) } > 0) << i)
            })
    }

    pub(super) fn held_actions(&self, codes: impl Iterator<Item = u32> + Clone) -> HeldActions {
        self.projection
            .as_ref()
            .map_or_else(HeldActions::default, |p| p.held_actions(self, codes))
    }

    pub(super) fn resolve(&self, key: &mut HostKey, xcode: Option<u32>) {
        self.resolve_key(key, xcode, HeldActions::default());
    }

    pub(super) fn resolve_key(&self, key: &mut HostKey, xcode: Option<u32>, held: HeldActions) {
        let profile = self.profile();
        key.layout = profile.as_ref().map_or(u16::MAX, |p| p.layout);
        key.locks = self.locks();
        key.altgr = self.level_three();
        if let Some(code) = xcode {
            if key.action == KeyAction::Held {
                key.altgr = held.active(key.scan, code).unwrap_or(key.altgr);
            } else if key.scan == profile::RIGHT_ALT {
                key.altgr = self
                    .projection
                    .as_ref()
                    .is_some_and(|p| p.right_alt_level_three(self, code));
            }
            key.vkey = profile
                .as_ref()
                .and_then(|p| p.virtual_key(key.scan))
                .or_else(|| virtual_key_for_scan(key.scan, key.layout))
                .unwrap_or(key.vkey);
            let symbol = self.symbol(self.state, code);
            key.text = symbol.map(|(ch, _)| ch);
            key.dead = symbol.is_some_and(|(_, dead)| dead);
        }
    }

    // Spec: https://xkbcommon.org/doc/current/group__keysyms.html
    fn symbol(&self, state: Ptr, code: u32) -> Option<(char, bool)> {
        // SAFETY: callers supply either the live state or an owned probe on
        // this map. The UTF-32 query preserves XKB's stateful text conversion.
        let sym = unsafe { (self.sym)(state, code) };
        let accent = match sym {
            0 => return None,
            0xfe50 => '`',
            0xfe51 => '´',
            0xfe52 => '^',
            0xfe53 => '~',
            0xfe57 => '¨',
            _ => {
                // SAFETY: same state and code as the keysym lookup above.
                let ch = unsafe { (self.utf32)(state, code) };
                return char::from_u32(ch)
                    .filter(|c| *c != '\0')
                    .map(|c| (c, false));
            }
        };
        Some((accent, true))
    }
}

pub(super) fn signal(map: Option<&Map>, action: KeyAction) -> HostKey {
    let mut key = HostKey::new(0, 0, action);
    if let Some(map) = map {
        map.resolve(&mut key, None);
    }
    key
}
