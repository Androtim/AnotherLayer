//! Shared explicit keyboard translation. XKB can supply a resolved symbol
//! instead. Only the guest request to translate advances composition.
use super::godot_user32_final_a_m::GodotUser32FinalAMState;
use al_rhi::wsi_presenter::{virtual_key_for_scan, KeyboardProfile};
use std::sync::{Arc, Mutex};

// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-keyboard-input#scan-codes
// Pause uses E11D internally and exposes its terminal 45 in legacy
// mappings and messages. Num Lock distinguishes itself with E0.
pub(crate) fn legacy_make(scan: u16) -> u16 {
    if scan == 0xe11d {
        0x45
    } else {
        scan & 255
    }
}

/// The Windows identity can be absent while the host profile remains usable.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    pub(super) hkl: usize,
    pub(crate) profile: Option<Arc<KeyboardProfile>>,
    pub(crate) explicit: bool,
    host_level: bool,
    unprojected: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayoutId {
    Static(usize),
    Unprojected,
    Host(u64),
}

// Spec: https://learn.microsoft.com/en-us/windows-hardware/manufacture/desktop/windows-language-pack-default-values?view=windows-11
pub(super) fn standard_language(hkl: usize) -> Option<u16> {
    match hkl {
        0x0409 | 0x0409_0409 => Some(0x0409),
        0x0407 | 0x0407_0407 => Some(0x0407),
        0x040c | 0x040c_040c => Some(0x040c),
        _ => None,
    }
}

impl Layout {
    pub(super) fn builtin(hkl: usize, explicit: bool) -> Self {
        Self {
            hkl,
            profile: None,
            explicit,
            host_level: false,
            unprojected: false,
        }
    }

    pub(super) fn host(lang: u16, level: bool, profile: Option<Arc<KeyboardProfile>>) -> Self {
        let lang = profile.as_ref().map_or(lang, |profile| profile.layout);
        let canonical = usize::from(lang) * 0x10001;
        Self {
            hkl: standard_language(canonical).map_or(0, |_| canonical),
            unprojected: lang == u16::MAX && profile.is_none(),
            profile,
            explicit: false,
            host_level: level,
        }
    }

    fn language(&self) -> u16 {
        standard_language(self.hkl).unwrap_or_default()
    }

    pub(crate) fn id(&self) -> LayoutId {
        if let Some(profile) = &self.profile {
            LayoutId::Host(profile.id())
        } else if self.unprojected {
            LayoutId::Unprojected
        } else {
            LayoutId::Static(self.hkl)
        }
    }

    pub(crate) fn uses_host_text(&self) -> bool {
        self.profile.is_some() || self.unprojected
    }

    pub(crate) fn altgr(&self) -> bool {
        self.profile.as_ref().map_or_else(
            || self.host_level || matches!(self.language(), 0x407 | 0x40c),
            |profile| profile.altgr,
        )
    }

    pub(crate) fn virtual_key(&self, scan: u16) -> Option<u16> {
        if let Some(profile) = &self.profile {
            if KeyboardProfile::is_printable_scan(scan) {
                return profile.virtual_key(scan);
            }
        }
        virtual_key_for_scan(scan, self.language())
    }

    pub(super) fn key_name(&self, scan: u16, vk: u16) -> Option<char> {
        if let Some(profile) = &self.profile {
            if KeyboardProfile::is_printable_scan(scan) {
                let (c, _) = profile.symbol(vk, false, false, false)??;
                return Some(c.to_ascii_uppercase());
            }
        }
        match vk {
            65..=90 => Some(char::from(vk as u8)),
            0xba..=0xc0 | 0xdb..=0xdf | 0xe2 if matches!(self.language(), 0x407 | 0x40c) => self
                .symbol(u32::from(vk), &[0; 256])
                .and_then(|(c, dead)| (!dead).then_some(c)),
            _ => None,
        }
    }

    pub(crate) fn symbol(&self, vk: u32, state: &[u8; 256]) -> Option<(char, bool)> {
        self.symbol_with_altgr(vk, state, None, [false; 2])
    }

    pub(crate) fn symbol_with_altgr(
        &self,
        vk: u32,
        state: &[u8; 256],
        right_alt: Option<bool>,
        shift_after_alt: [bool; 2],
    ) -> Option<(char, bool)> {
        let key = u16::try_from(vk).ok()?;
        if self.uses_host_text() {
            // A live XKB map remains authoritative if its optional projection fails.
            let profile = self.profile.as_deref()?;
            let shift = held(state, 16, 160);
            let ctrl = held(state, 17, 162);
            let alt = held(state, 18, 164);
            let caps = state[20] & 1 != 0;
            // A posted key can distinguish ordinary right Alt from a level
            // selector. A caller-supplied state only has Win32 modifier bits.
            let num = state[144] & 1 != 0;
            if let Some(symbol) = profile.held_shift_symbol(
                key,
                caps,
                num,
                right_alt == Some(true),
                shift_after_alt,
                state[160] & state[161] & 128 != 0,
            ) {
                return symbol;
            }
            if right_alt == Some(true) {
                return profile.held_altgr_symbol(key, shift, caps, num);
            }
            let altgr =
                profile.altgr && right_alt.is_none() && (ctrl && alt || state[165] & 128 != 0);
            if !KeyboardProfile::is_printable_vk(key) {
                return profile.fixed_symbol(key, shift, caps, altgr, state[144] & 1 != 0)?;
            }
            let symbol = profile.symbol(key, shift, caps, altgr)??;
            if ctrl && !alt && !altgr {
                // Ctrl-letter shortcuts retain their Win32 control characters.
                if symbol.1 {
                    return None;
                }
                return super::godot_batch3::translate_vk_to_char(vk, state).map(|c| (c, false));
            }
            return Some(symbol);
        }
        builtin_symbol(vk, state, self.language())
    }
}

fn held(state: &[u8; 256], generic: usize, left: usize) -> bool {
    (state[generic] | state[left] | state[left + 1]) & 128 != 0
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-mapvirtualkeyexw
pub(super) fn map(code: u32, mode: u32, layout: &Layout) -> u32 {
    let Ok(key) = u16::try_from(code) else {
        return 0;
    };
    match mode {
        0 | 4 => {
            let side = match key {
                16..=18 => 0xa0 + 2 * (key - 16),
                _ => key,
            };
            let profile = layout
                .profile
                .as_ref()
                .filter(|_| KeyboardProfile::is_printable_vk(side));
            let scan = if let Some(profile) = profile {
                profile.scan_for_virtual_key(side)
            } else {
                // Prefer Num Lock's E0 code over the compatibility alias 45.
                [0xe045]
                    .into_iter()
                    .chain(1..=0x7f)
                    .chain(0xe010..=0xe07f)
                    .chain([0xe11d])
                    .find(|&scan| layout.virtual_key(scan) == Some(side))
            }
            .unwrap_or_default();
            u32::from(if mode == 0 { legacy_make(scan) } else { scan })
        }
        1 | 3 => {
            // Keep the Win32 name table's unprefixed 45 = Pause. The host
            // also accepts 45 for physical Num Lock, encoded here as E045.
            let vk = if key == 0x45 {
                19
            } else {
                layout.virtual_key(key).unwrap_or_default()
            };
            u32::from(if mode == 1 {
                super::godot_batch3::normalize_generic_vk(vk)
            } else {
                vk
            })
        }
        2 => {
            let mut keys = [0; 256];
            keys[0x90] = 1;
            layout.symbol(code, &keys).map_or(0, |(c, dead)| {
                let Ok(unit) = u16::try_from(u32::from(c.to_ascii_uppercase())) else {
                    return 0;
                };
                u32::from(unit) | ((dead as u32) << 31)
            })
        }
        _ => 0,
    }
}

// Spec: https://learn.microsoft.com/en-us/globalization/keyboards/ (German and French)
// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/virtual-key-codes
fn builtin_symbol(vk: u32, state: &[u8; 256], layout: u16) -> Option<(char, bool)> {
    let shift = held(state, 16, 160);
    let ctrl = held(state, 17, 162);
    let alt = held(state, 18, 164);
    let caps = state[20] & 1 != 0;
    if (ctrl && alt || state[165] & 128 != 0) && matches!(layout, 0x407 | 0x40c) {
        let c = match (layout, vk) {
            (_, 69) => '€',
            (0x407, 81) => '@',
            (0x407, 77) => 'µ',
            (0x407, 50) => '²',
            (0x407, 51) => '³',
            (0x407, 55..=57) => "{[]".chars().nth((vk - 55) as usize)?,
            (0x407, 48) => '}',
            (0x407, 0xdb) => '\\',
            (0x407, 0xbb) => '~',
            (0x407, 0xe2) => '|',
            (0x40c, 48) => '@',
            (0x40c, 50..=57) => "~#{[|`\\^".chars().nth((vk - 50) as usize)?,
            (0x40c, 0xdb) => ']',
            (0x40c, 0xbb) => '}',
            _ => return None,
        };
        return Some((c, false));
    }
    if !ctrl {
        let pair = match (layout, vk) {
            (0x407, 48..=57) => Some((
                vk as u8 as char,
                "=!\"§$%&/()".chars().nth((vk - 48) as usize)?,
            )),
            (0x407, 0xba) => Some(('ü', 'Ü')),
            (0x407, 0xc0) => Some(('ö', 'Ö')),
            (0x407, 0xde) => Some(('ä', 'Ä')),
            (0x407, 0xdb) => Some(('ß', '?')),
            (0x407, 0xdd) => Some(('´', '\u{60}')),
            (0x407, 0xdc) => Some(('^', '°')),
            (0x407, 0xbb) => Some(('+', '*')),
            (0x407, 0xbf) => Some(('#', '\'')),
            (0x407, 0xbd) => Some(('-', '_')),
            (0x407, 0xbc) => Some((',', ';')),
            (0x407, 0xbe) => Some(('.', ':')),
            (0x407, 0x6e) if state[144] & 1 != 0 && !shift => Some((',', ',')),
            (0x407 | 0x40c, 0xe2) => Some(('<', '>')),
            (0x40c, 48..=57) => Some((
                "à&é\"'(-è_ç".chars().nth((vk - 48) as usize)?,
                vk as u8 as char,
            )),
            (0x40c, 0xdb) => Some((')', '°')),
            (0x40c, 0xdd) => Some(('^', '¨')),
            (0x40c, 0xba) => Some(('$', '£')),
            (0x40c, 0xc0) => Some(('ù', '%')),
            (0x40c, 0xde) => Some(('²', '²')),
            (0x40c, 0xdc) => Some(('*', 'µ')),
            (0x40c, 0xbc) => Some((',', '?')),
            (0x40c, 0xbe) => Some((';', '.')),
            (0x40c, 0xbf) => Some((':', '/')),
            (0x40c, 0xdf) => Some(('!', '§')),
            _ => None,
        };
        if let Some((lo, hi)) = pair {
            let c = if shift ^ (caps && hi.is_uppercase() && lo.is_lowercase()) {
                hi
            } else {
                lo
            };
            return Some((c, matches!(c, '´' | '\u{60}' | '^' | '¨')));
        }
    }
    super::godot_batch3::translate_vk_to_char(vk, state).map(|c| (c, false))
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-vkkeyscanw
pub(super) fn scan_character(ch: u16, layout: &Layout, skip_keypad: bool) -> i16 {
    let Some(target) = char::from_u32(u32::from(ch)) else {
        return -1;
    };
    const SHIFT_STATES: [(u8, &[usize]); 6] = [
        (0, &[]),
        (1, &[0x10]),
        (2, &[0x11]),
        (3, &[0x10, 0x11]),
        (6, &[0x11, 0x12]),
        (7, &[0x10, 0x11, 0x12]),
    ];
    for &(mask, mods) in &SHIFT_STATES {
        if mask >= 6 && !layout.altgr() {
            continue;
        }
        let mut keys = [0u8; 256];
        for &m in mods {
            keys[m] = 0x80;
        }
        for vk in 0x08u32..=0xFE {
            if matches!(vk, 0x10..=0x12 | 0x14 | 0x90 | 0x91 | 0xA0..=0xA5)
                || (skip_keypad && matches!(vk, 0x60..=0x6F))
            {
                continue;
            }
            if let Some((c, false)) = layout.symbol(vk, &keys) {
                if c == target {
                    return i16::from(mask) << 8 | (vk as i16);
                }
            }
        }
    }
    -1
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-keyboard-input
fn compose(accent: char, c: char) -> Option<char> {
    if c == ' ' || c == accent {
        return Some(accent);
    }
    let letters = match accent {
        '´' => "áéíóúýÁÉÍÓÚÝ",
        '\u{60}' => "àèìòùỳÀÈÌÒÙỲ",
        '^' => "âêîôûŷÂÊÎÔÛŶ",
        '¨' => "äëïöüÿÄËÏÖÜŸ",
        '~' => {
            return match c {
                'n' => Some('ñ'),
                'N' => Some('Ñ'),
                'a' => Some('ã'),
                'o' => Some('õ'),
                _ => None,
            }
        }
        _ => return None,
    };
    letters
        .chars()
        .nth("aeiouyAEIOUY".chars().position(|v| v == c)?)
}

impl GodotUser32FinalAMState {
    pub(super) fn standard_layout(&self, hkl: usize) -> Option<u16> {
        standard_language(self.resolve(self.current_tid(), hkl)?.hkl)
    }

    pub(super) fn vk_key_scan_ex(&self, ch: u16, hkl: usize) -> i16 {
        self.resolve(self.current_tid(), hkl)
            .filter(|layout| layout.profile.is_some() || standard_language(layout.hkl).is_some())
            .map_or(-1, |layout| scan_character(ch, &layout, true))
    }

    // Caller must supply the validated 256-byte state and cch_buff writable units.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn unicode(
        &self,
        w_virt_key: u32,
        w_scan_code: u32,
        lp_key_state: *const u8,
        pwsz_buff: *mut u16,
        cch_buff: i32,
        w_flags: u32,
        hkl: usize,
    ) -> i32 {
        let tid = self.current_tid();
        let Some(layout) = self.resolve(tid, hkl) else {
            return 0;
        };
        // SAFETY: The caller guarantees all 256 bytes are readable.
        let state = unsafe { std::ptr::read(lp_key_state.cast::<[u8; 256]>()) };

        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-tounicodeex
        // Bit 15 marks break, except for an explicit extended make prefix.
        if w_scan_code & 0x8000 != 0 && !matches!(w_scan_code >> 8, 0xe0 | 0xe1) && w_flags & 2 == 0
        {
            return 0;
        }
        let Some(symbol) = layout.symbol(w_virt_key, &state) else {
            return 0;
        };
        let mut out = [0u16; 4];
        let count = self.composition(tid, 0).translate(
            layout.id(),
            symbol,
            w_flags & 4 != 0,
            &mut out[..(cch_buff as usize).min(4)],
        );
        // SAFETY: Translation fits both buffers. Guest UTF-16 may be unaligned.
        unsafe {
            std::ptr::copy_nonoverlapping(
                out.as_ptr().cast::<u8>(),
                pwsz_buff.cast::<u8>(),
                count.unsigned_abs() as usize * 2,
            )
        };
        count
    }

    // Snapshots keep a former focus alive only while its messages can still
    // be translated. A later focus starts with an independent empty accent.
    pub(crate) fn composition(&self, tid: u32, hwnd: u64) -> Arc<Composition> {
        let mut active = self
            .accents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (owner, context) = active.entry(tid).or_default();
        if hwnd != 0 {
            if *owner != 0 && *owner != hwnd {
                *context = Arc::default();
            }
            *owner = hwnd;
        }
        Arc::clone(context)
    }
}

#[derive(Debug, Default)]
pub(crate) struct Composition(Mutex<Option<(LayoutId, char)>>);

impl Composition {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-tounicodeex
    pub(crate) fn translate(
        &self,
        layout: LayoutId,
        (c, dead): (char, bool),
        peek: bool,
        out: &mut [u16],
    ) -> i32 {
        let mut accent = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut buf = [0; 4];
        let mut n = 0;
        let mut last = c;
        if !dead && !c.is_control() {
            if let Some((lang, a)) = *accent {
                if lang == layout {
                    if let Some(combined) = compose(a, c) {
                        last = combined
                    } else {
                        n = a.encode_utf16(&mut buf).len()
                    }
                }
            }
        }
        n += last.encode_utf16(&mut buf[n..]).len();
        if out.len() < n {
            return 0;
        }
        out[..n].copy_from_slice(&buf[..n]);
        if !peek {
            *accent = dead.then_some((layout, c));
        }
        if dead {
            -1
        } else {
            n as i32
        }
    }
}

#[test]
fn keyboard_digit_rows() {
    let mut keys = [0; 256];
    keys[16] = 128;
    assert_eq!(builtin_symbol(48, &keys, 0x407), Some(('=', false)));
    keys[16] = 0;
    keys[165] = 128;
    assert_eq!(builtin_symbol(55, &keys, 0x40c), Some(('\u{60}', false)));
}

#[test]
fn keyboard_numlock_extended() {
    let layout = Layout::builtin(0x409, false);
    assert_eq!(map(0x90, 4, &layout), 0xe045);
    assert_eq!(map(0xe045, 3, &layout), 0x90);
    assert_eq!(map(0x90, 0, &layout), 0x45);
}

#[test]
fn keyboard_vk_key_scan_us_and_de() {
    let us = Layout::builtin(0x409, false);
    let de = Layout::builtin(0x407, false);
    assert_eq!(scan_character(b'a' as u16, &us, false), 0x0041);
    assert_eq!(scan_character(b'A' as u16, &us, false), 0x0141);
    assert_eq!(scan_character(b'0' as u16, &us, false), 0x0030);
    assert_eq!(scan_character(b'=' as u16, &de, false), 0x0130);
    assert_eq!(scan_character(0xD800, &us, false), -1);
}

#[test]
fn keyboard_unprojected_map_preserves_live_text_authority() {
    let unprojected = Layout::host(u16::MAX, false, None);
    let no_map = Layout::host(0, false, None);
    let selected = Layout::builtin(0x0409_0409, true);
    let mut keys = [0; 256];
    let vk = u32::from(b'A');

    assert_ne!(unprojected.id(), no_map.id());
    assert_eq!(unprojected.hkl, 0);
    assert_eq!(unprojected.symbol(vk, &keys), None);
    assert_eq!(no_map.symbol(vk, &keys), Some(('a', false)));
    assert_eq!(selected.symbol(vk, &keys), Some(('a', false)));
    assert_eq!(map(vk, 0, &unprojected), 0x1e);
    assert_eq!(map(vk, 2, &unprojected), 0);
    assert_eq!(scan_character(u16::from(b'a'), &unprojected, false), -1);
    assert_eq!(unprojected.symbol(9, &keys), None);
    assert_eq!(no_map.symbol(9, &keys), Some(('\t', false)));

    keys[162] = 128;
    keys[164] = 128;
    assert_eq!(unprojected.symbol(vk, &keys), None);
    assert_eq!(no_map.symbol(vk, &keys), Some(('a', false)));
}

#[test]
fn keyboard_composition_distinguishes_host_profiles() {
    let composition = Composition::default();
    let mut output = [0; 2];
    let first = LayoutId::Host(1);
    let second = LayoutId::Host(2);
    assert_eq!(
        composition.translate(first, ('´', true), false, &mut output),
        -1
    );
    assert_eq!(
        composition.translate(second, ('e', false), true, &mut output),
        1
    );
    assert_eq!(output[0], 'e' as u16);
    assert_eq!(
        composition.translate(first, ('e', false), false, &mut output),
        1
    );
    assert_eq!(output[0], 'é' as u16);
}

#[test]
fn keyboard_composition_writes_supplementary_character_atomically() {
    let composition = Composition::default();
    let layout = LayoutId::Host(1);
    let mut output = [0xAAAA; 2];
    let symbol = ('𐐷', false);
    assert_eq!(
        composition.translate(layout, symbol, false, &mut output[..1]),
        0
    );
    assert_eq!(output, [0xAAAA; 2]);
    assert_eq!(composition.translate(layout, symbol, false, &mut output), 2);
    assert_eq!(output, [0xD801, 0xDC37]);
}
