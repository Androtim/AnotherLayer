//! Shared explicit keyboard translation. XKB can supply a resolved symbol
//! instead. Only the guest request to translate advances composition.
use super::godot_user32_final_a_m::GodotUser32FinalAMState;
use al_rhi::wsi_presenter::virtual_key_for_scan;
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

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-mapvirtualkeyexw
pub(super) fn map(code: u32, mode: u32, layout: u16) -> u32 {
    let Ok(key) = u16::try_from(code) else {
        return 0;
    };
    match mode {
        0 | 4 => {
            let side = match key {
                16..=18 => 0xa0 + 2 * (key - 16),
                _ => key,
            };
            // The 45 compatibility alias must not hide Num Lock's E0 prefix.
            let scan = [0xe045]
                .into_iter()
                .chain(1..=0x7f)
                .chain(0xe010..=0xe07f)
                .chain([0xe11d])
                .find(|&scan| virtual_key_for_scan(scan, layout) == Some(side))
                .unwrap_or_default();
            u32::from(if mode == 0 { legacy_make(scan) } else { scan })
        }
        1 | 3 => {
            // Keep the Win32 name table's unprefixed 45 = Pause. The host
            // also accepts 45 for physical Num Lock, encoded here as E045.
            let vk = if key == 0x45 {
                19
            } else {
                virtual_key_for_scan(key, layout).unwrap_or_default()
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
            symbol(code, &keys, layout).map_or(0, |(c, dead)| {
                c.to_ascii_uppercase() as u32 | ((dead as u32) << 31)
            })
        }
        _ => 0,
    }
}

// Spec: https://learn.microsoft.com/en-us/globalization/keyboards/ (German and French)
// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/virtual-key-codes
pub(crate) fn symbol(vk: u32, state: &[u8; 256], layout: u16) -> Option<(char, bool)> {
    let held =
        |generic: usize, left: usize| (state[generic] | state[left] | state[left + 1]) & 128 != 0;
    let shift = held(16, 160);
    let ctrl = held(17, 162);
    let alt = held(18, 164);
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
pub(super) fn vk_key_scan(ch: u16, layout: u16) -> i16 {
    scan_character(ch, layout, false)
}

fn scan_character(ch: u16, layout: u16, skip_keypad: bool) -> i16 {
    let Some(target) = char::from_u32(u32::from(ch)) else {
        return -1;
    };
    const SHIFT_STATES: [(u8, &[usize]); 5] = [
        (0, &[]),
        (1, &[0x10]),
        (2, &[0x11]),
        (3, &[0x10, 0x11]),
        (6, &[0x11, 0x12]),
    ];
    for &(mask, mods) in &SHIFT_STATES {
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
            if let Some((c, false)) = symbol(vk, &keys, layout) {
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
    // Spec: https://learn.microsoft.com/en-us/windows-hardware/manufacture/desktop/windows-language-pack-default-values?view=windows-11
    // The modeled standard profiles use their LANGID as the KLID.
    pub(super) fn standard_layout(&self, hkl: usize) -> Option<u16> {
        let hkl = if hkl == 0 {
            self.active_layout(self.current_tid())
        } else {
            hkl
        };
        match hkl {
            0x0409 | 0x0409_0409 => Some(0x0409),
            0x0407 | 0x0407_0407 => Some(0x0407),
            0x040C | 0x040C_040C => Some(0x040C),
            _ => None,
        }
    }

    pub(super) fn vk_key_scan_ex(&self, ch: u16, hkl: usize) -> i16 {
        self.standard_layout(hkl)
            .map_or(-1, |layout| scan_character(ch, layout, true))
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
        let layout = self.resolve(hkl);
        // SAFETY: The caller guarantees all 256 bytes are readable.
        let state = unsafe { std::ptr::read(lp_key_state.cast::<[u8; 256]>()) };

        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-tounicodeex
        // Bit 15 marks break, except for an explicit extended make prefix.
        if w_scan_code & 0x8000 != 0 && !matches!(w_scan_code >> 8, 0xe0 | 0xe1) && w_flags & 2 == 0
        {
            return 0;
        }
        let Some(symbol) = symbol(w_virt_key, &state, layout) else {
            return 0;
        };
        let mut out = [0u16; 4];
        let count = self.composition(self.current_tid(), 0).translate(
            layout,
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

    pub(crate) fn resolve(&self, hkl: usize) -> u16 {
        if hkl == 0 {
            self.active_layout(self.current_tid()) as u16
        } else {
            hkl as u16
        }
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
pub(crate) struct Composition(Mutex<Option<(u16, char)>>);

impl Composition {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-tounicodeex
    pub(crate) fn translate(
        &self,
        layout: u16,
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
    assert_eq!(symbol(48, &keys, 0x407), Some(('=', false)));
    keys[16] = 0;
    keys[165] = 128;
    assert_eq!(symbol(55, &keys, 0x40c), Some(('\u{60}', false)));
}

#[test]
fn keyboard_numlock_extended() {
    assert_eq!(map(0x90, 4, 0x409), 0xe045);
    assert_eq!(map(0xe045, 3, 0x409), 0x90);
    assert_eq!(map(0x90, 0, 0x409), 0x45);
}

#[test]
fn keyboard_vk_key_scan_us_and_de() {
    assert_eq!(vk_key_scan(b'a' as u16, 0x409), 0x0041);
    assert_eq!(vk_key_scan(b'A' as u16, 0x409), 0x0141);
    assert_eq!(vk_key_scan(b'0' as u16, 0x409), 0x0030);
    assert_eq!(vk_key_scan(b'=' as u16, 0x407), 0x0130);
    assert_eq!(vk_key_scan(0xD800, 0x409), -1);
}
