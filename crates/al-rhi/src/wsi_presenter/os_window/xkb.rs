//! One optional map/state pair per keyboard. No library or server dependency
//! on headless startup. All calls run on the owning window's dispatch path.
use super::*;
use std::ffi::CStr;
use std::fs::File;
use std::os::unix::fs::FileExt;

#[derive(Debug, Clone, Copy)]
pub(super) enum Failure {
    Library,
    Connection,
    Missing,
    Invalid,
}

/// Each keyboard reports only the transition to fallback. A successful
/// map, including a custom layout, silently arms the next report.
#[derive(Default)]
pub(super) struct Fallback(bool);

impl Fallback {
    pub(super) fn install(&mut self, backend: &str, result: Result<Map, Failure>) -> Option<Map> {
        self.report(backend, result.as_ref().err().copied(), std::io::stderr());
        result.ok()
    }

    fn report(&mut self, backend: &str, reason: Option<Failure>, mut out: impl std::io::Write) {
        let already = std::mem::replace(&mut self.0, reason.is_some());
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
pub(super) struct Map {
    _lib: Library,
    keymap: Ptr,
    state: Ptr,
    release_map: Release,
    release_state: Release,
    update: unsafe extern "C" fn(Ptr, u32, u32, u32, u32, u32, u32) -> u32,
    name: unsafe extern "C" fn(Ptr, u32) -> *const i8,
    layouts: [u16; 4],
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
                layouts: [u16::MAX; 4],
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
                map.identify_layouts().ok_or(Unavailable)?;
                Ok(map)
            }
        }
    }

    // Spec: https://wayland.freedesktop.org/docs/html/apa.html (wl_keyboard.keymap)
    pub(super) fn read(file: File, format: u32, size: u32) -> Result<Self, Failure> {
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
        Self::build(|lib, ctx| {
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
        })
    }

    fn level_three(&self) -> bool {
        self.active(c"LevelThree") || self.active(c"Mod5")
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
    // A group label alone is insufficient for custom maps. Verify the
    // distinguishing letter positions once, independently of live modifiers.
    // Spec: https://xkbcommon.org/doc/current/group__keymap.html
    fn identify_layouts(&mut self) -> Option<()> {
        let p = self._lib.0;
        // SAFETY: function types follow the keymap API. Read the single
        // returned symbol only on success while this map owns its storage.
        unsafe {
            let count: unsafe extern "C" fn(Ptr) -> u32 = dl_sym(p, c"xkb_keymap_num_layouts")?;
            let label: unsafe extern "C" fn(Ptr, u32) -> *const i8 =
                dl_sym(p, c"xkb_keymap_layout_get_name")?;
            let lookup: unsafe extern "C" fn(Ptr, *const i8) -> u32 =
                dl_sym(p, c"xkb_keymap_key_by_name")?;
            let symbols: unsafe extern "C" fn(Ptr, u32, u32, u32, *mut *const u32) -> i32 =
                dl_sym(p, c"xkb_keymap_key_get_syms_by_level")?;
            for group in 0..count(self.keymap).min(4) {
                let name = label(self.keymap, group);
                if name.is_null() {
                    continue;
                }
                let (lang, letters) = match CStr::from_ptr(name).to_bytes() {
                    b"English (US)" => (0x409, b"qyz"),
                    b"German" => (0x407, b"qzy"),
                    b"French" => (0x40c, b"ayw"),
                    _ => continue,
                };
                if [c"AD01", c"AD06", c"AB01"]
                    .iter()
                    .zip(letters)
                    .all(|(n, &expected)| {
                        let code = lookup(self.keymap, n.as_ptr());
                        let mut symbol = ptr::null();
                        code != u32::MAX
                            && symbols(self.keymap, code, group, 0, &raw mut symbol) == 1
                            && !symbol.is_null()
                            && *symbol == u32::from(expected)
                    })
                {
                    self.layouts[group as usize] = lang;
                }
            }
        }
        Some(())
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

    // Spec: https://xkbcommon.org/doc/current/group__keysyms.html
    pub(super) fn resolve(&self, key: &mut HostKey, xcode: Option<u32>) {
        key.layout = self
            .layouts
            .get(self.group() as usize)
            .copied()
            .unwrap_or(u16::MAX);
        key.locks = self.locks();
        let Some(code) = xcode else {
            key.altgr = self.level_three();
            return;
        };
        // SAFETY: read-only lookups use this keyboard's current state and XKB keycode.
        let (sym, ch) = unsafe { ((self.sym)(self.state, code), (self.utf32)(self.state, code)) };
        key.altgr = sym == 0xfe03 || self.level_three();
        let accent = match sym {
            0xfe50 => '\u{60}',
            0xfe51 => '´',
            0xfe52 => '^',
            0xfe53 => '~',
            0xfe57 => '¨',
            _ => {
                key.text = char::from_u32(ch).filter(|c| *c != '\0');
                return;
            }
        };
        key.text = Some(accent);
        key.dead = true;
    }
}

pub(super) fn signal(map: Option<&Map>, action: KeyAction) -> HostKey {
    let mut key = HostKey::new(0, 0, action);
    if let Some(map) = map {
        map.resolve(&mut key, None);
    }
    key
}
