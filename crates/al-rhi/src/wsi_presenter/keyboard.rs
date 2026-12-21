#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicU64, Ordering};

type Symbols = [Option<(char, bool)>; 8];
type Row = (u16, u16, Symbols);
type FixedRow = (u16, [Option<(char, bool)>; 16]);

// Only the Linux XKB backend constructs these variants. All targets
// compile the shared code that reads a keyboard profile.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Debug)]
pub(super) enum HeldShift {
    Normal,
    Unknown,
    Alternate(Vec<FixedRow>),
}

/// Immutable projection of one host keyboard group onto Windows scan codes,
/// virtual keys and single-character states. An anonymous group has layout
/// `u16::MAX` and no corresponding Windows HKL.
#[derive(Debug)]
pub struct KeyboardProfile {
    id: u64,
    pub layout: u16,
    /// The physical right Alt acts as LevelThree in this group.
    pub altgr: bool,
    // Fresh lookups require a proven action for this Shift/Caps state.
    // The corresponding symbol can still be valid for a held selector.
    altgr_reachable: [bool; 4],
    pub(super) after_alt: [HeldShift; 2],
    rows: Vec<Row>,
    fixed_rows: Vec<FixedRow>,
}

impl KeyboardProfile {
    #[cfg(target_os = "linux")]
    pub(super) fn generation() -> u64 {
        // Reserve the low bits for the group's XKB index, including on reload
        // after that group has been evicted from the map's bounded cache.
        static NEXT: AtomicU64 = AtomicU64::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed) << 32
    }

    #[cfg(target_os = "linux")]
    fn with_id(
        id: u64,
        layout: u16,
        altgr_reachable: [bool; 4],
        mut rows: Vec<Row>,
        fixed_rows: Vec<FixedRow>,
    ) -> Self {
        rows.sort_unstable_by_key(|row| row.0);
        Self {
            id,
            layout,
            altgr: altgr_reachable[0],
            altgr_reachable,
            after_alt: [HeldShift::Unknown, HeldShift::Unknown],
            rows,
            fixed_rows,
        }
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn virtual_key(&self, scan: u16) -> Option<u16> {
        let i = self.rows.binary_search_by_key(&scan, |row| row.0).ok()?;
        Some(self.rows[i].1)
    }

    pub fn scan_for_virtual_key(&self, vk: u16) -> Option<u16> {
        self.rows.iter().find(|row| row.1 == vk).map(|row| row.0)
    }

    pub const fn is_printable_scan(scan: u16) -> bool {
        matches!(scan, 2..=13 | 16..=27 | 30..=41 | 43..=53 | 57 | 86)
    }

    pub const fn is_printable_vk(vk: u16) -> bool {
        matches!(vk, 0x20 | 0x30..=0x39 | 0x41..=0x5a | 0xba..=0xc0 | 0xdb..=0xdf | 0xe2)
    }

    /// The outer option denotes a known position. A known position may be
    /// silent in this state, including when its LevelThree is unreachable.
    pub fn symbol(
        &self,
        vk: u16,
        shift: bool,
        caps: bool,
        altgr: bool,
    ) -> Option<Option<(char, bool)>> {
        let (_, _, states) = self.rows.iter().find(|row| row.1 == vk)?;
        let index = usize::from(shift) | usize::from(caps) << 1 | usize::from(altgr) << 2;
        Some(if altgr && !self.altgr_reachable[index & 3] {
            None
        } else {
            states[index]
        })
    }

    /// Native character for a control or keypad VK with a fixed scan
    /// assignment. A supported VK can be silent in the requested state.
    /// VK_RETURN refers to the main Enter position.
    pub fn fixed_symbol(
        &self,
        vk: u16,
        shift: bool,
        caps: bool,
        altgr: bool,
        num_lock: bool,
    ) -> Option<Option<(char, bool)>> {
        if !Self::is_fixed_text_vk(vk) {
            return None;
        }
        let index = usize::from(shift)
            | usize::from(caps) << 1
            | usize::from(altgr) << 2
            | usize::from(num_lock) << 3;
        Some(if altgr && !self.altgr_reachable[index & 3] {
            None
        } else {
            self.fixed_at(vk, index)
        })
    }

    fn fixed_at(&self, vk: u16, index: usize) -> Option<(char, bool)> {
        self.fixed_rows.iter().find(|row| row.0 == vk)?.1[index]
    }

    /// Return a custom Shift result until that Shift key goes up. The
    /// outer None means ordinary Shift translation still applies.
    pub fn held_shift_symbol(
        &self,
        vk: u16,
        caps: bool,
        num_lock: bool,
        selector: bool,
        shift_after_alt: [bool; 2],
        both_shifts: bool,
    ) -> Option<Option<(char, bool)>> {
        for (i, (down, action)) in shift_after_alt.into_iter().zip(&self.after_alt).enumerate() {
            if !down {
                continue;
            }
            match action {
                HeldShift::Normal => {}
                HeldShift::Unknown => return Some(None),
                HeldShift::Alternate(rows) => {
                    // Combining two custom actions is ambiguous. A second
                    // ordinary Shift has its own bit in the symbol table.
                    if shift_after_alt[1 - i] && !matches!(self.after_alt[1 - i], HeldShift::Normal)
                    {
                        return Some(None);
                    }
                    let index = usize::from(caps)
                        | usize::from(num_lock) << 1
                        | usize::from(selector) << 2
                        | usize::from(both_shifts) << 3;
                    return Some(
                        rows.iter()
                            .find(|row| row.0 == vk)
                            .and_then(|row| row.1[index]),
                    );
                }
            }
        }
        None
    }

    /// Use the verified action of an earlier press for posted input.
    /// Subsequent Shift or group changes can rule out a fresh press.
    pub fn held_altgr_symbol(
        &self,
        vk: u16,
        shift: bool,
        caps: bool,
        num_lock: bool,
    ) -> Option<(char, bool)> {
        let index = 4 | usize::from(shift) | usize::from(caps) << 1;
        if Self::is_fixed_text_vk(vk) {
            self.fixed_at(vk, index | usize::from(num_lock) << 3)
        } else {
            self.rows.iter().find(|row| row.1 == vk)?.2[index]
        }
    }

    pub(super) const fn is_fixed_text_vk(vk: u16) -> bool {
        matches!(vk, 8 | 9 | 13 | 27 | 0x60..=0x6f)
    }

    #[cfg(target_os = "linux")]
    fn verifies_standard(rows: &[Row], hint: u16) -> bool {
        let (mark_scan, mark) = match hint {
            0x409 => (40, ('\'', false)),
            0x407 => (13, ('´', true)),
            0x40c => (26, ('^', true)),
            _ => return false,
        };
        let mut letters = (1..=86).filter_map(|scan| {
            let vk = u8::try_from(virtual_key_for_scan(scan, hint)?).ok()?;
            vk.is_ascii_uppercase().then_some((scan, vk))
        });
        // Check a distinguishing punctuation/dead-key position and every
        // standard letter, including Shift, before exposing a standard HKL.
        rows.iter()
            .any(|row| row.0 == mark_scan && row.2[0] == Some(mark))
            && letters.clone().count() == 26
            && letters.all(|(scan, vk)| {
                rows.iter().any(|row| {
                    row.0 == scan
                        && row.2[..2]
                            == [
                                Some((char::from(vk.to_ascii_lowercase()), false)),
                                Some((char::from(vk), false)),
                            ]
                })
            })
    }

    #[cfg(target_os = "linux")]
    pub(super) fn project(
        id: u64,
        hint: u16,
        altgr_reachable: [bool; 4],
        positions: impl IntoIterator<Item = (u16, Symbols)>,
        fixed_rows: Vec<FixedRow>,
    ) -> Self {
        let mut rows: Vec<Row> = positions
            .into_iter()
            .map(|(scan, states)| (scan, 0, states))
            .collect();
        if Self::verifies_standard(&rows, hint) {
            for (scan, vk, _) in &mut rows {
                *vk = virtual_key_for_scan(*scan, hint).expect("printable scan");
            }
            return Self::with_id(id, hint, altgr_reachable, rows, fixed_rows);
        }

        // Claim only unambiguous ASCII letters before using positional VKs.
        // Then claim the number row by position wherever no letter took it.
        let latin = |row: &Row| {
            let (base, false) = row.2[0]? else {
                return None;
            };
            let (shift, false) = row.2[1]? else {
                return None;
            };
            (base.is_ascii_alphabetic() && base.eq_ignore_ascii_case(&shift))
                .then_some(base.to_ascii_uppercase() as usize)
        };
        let mut counts = [0u8; 256];
        for row in &rows {
            if let Some(vk) = latin(row) {
                counts[vk] += 1;
            }
        }
        let mut used = [false; 256];
        for row in &mut rows {
            let scan = row.0;
            let position = virtual_key_for_scan(scan, 0).expect("printable scan");
            let reserved = if matches!(scan, 2..=11 | 57) {
                position
            } else {
                0
            };
            row.1 = latin(row)
                .filter(|vk| counts[*vk] == 1)
                .map_or(reserved, |vk| vk as u16);
            used[usize::from(row.1)] = row.1 != 0;
        }
        for (scan, vk, _) in rows.iter_mut().filter(|row| row.1 == 0) {
            let position = virtual_key_for_scan(*scan, 0).expect("printable scan");
            if !std::mem::replace(&mut used[usize::from(position)], true) {
                *vk = position;
            }
        }
        let mut spare = (1..=86)
            .filter(|&scan| Self::is_printable_scan(scan))
            .filter_map(|scan| virtual_key_for_scan(scan, 0))
            .filter(|&vk| !used[usize::from(vk)]);
        for (_, vk, _) in rows.iter_mut().filter(|row| row.1 == 0) {
            *vk = spare
                .next()
                .expect("one printable VK per supported position");
        }
        Self::with_id(id, u16::MAX, altgr_reachable, rows, fixed_rows)
    }
}

/// Map a Windows make code (including its E0/E1 prefix) to a sided VK.
/// Unknown layouts retain the US position fallback.
// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-keyboard-input (scan codes)
// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/virtual-key-codes
// Spec: https://learn.microsoft.com/en-us/globalization/keyboards/ (German, French, US)
pub fn virtual_key_for_scan(scan: u16, layout: u16) -> Option<u16> {
    let de = layout == 0x407;
    let fr = layout == 0x40c;
    let row = |first: u16, keys: &[u8]| u16::from(keys[usize::from(scan - first)]);
    Some(match scan {
        1 => 27,
        2..=11 => row(2, b"1234567890"),
        12 if de || fr => 0xdb,
        12 => 0xbd,
        13 if de => 0xdd,
        13 => 0xbb,
        14 => 8,
        15 => 9,
        16..=25 => row(
            16,
            if de {
                b"QWERTZUIOP"
            } else if fr {
                b"AZERTYUIOP"
            } else {
                b"QWERTYUIOP"
            },
        ),
        26 if de => 0xba,
        26 if fr => 0xdd,
        26 => 0xdb,
        27 if de => 0xbb,
        27 if fr => 0xba,
        27 => 0xdd,
        28 | 0xe01c => 13,
        29 => 0xa2,
        30..=38 => row(30, if fr { b"QSDFGHJKL" } else { b"ASDFGHJKL" }),
        39 if de => 0xc0,
        39 if fr => 77,
        39 => 0xba,
        40 if fr => 0xc0,
        40 => 0xde,
        41 if de => 0xdc,
        41 if fr => 0xde,
        41 => 0xc0,
        42 => 0xa0,
        43 if de => 0xbf,
        43 => 0xdc,
        50 if fr => 0xbc,
        44..=50 => row(
            44,
            if de {
                b"YXCVBNM"
            } else if fr {
                b"WXCVBNM"
            } else {
                b"ZXCVBNM"
            },
        ),
        51 if fr => 0xbe,
        51 => 0xbc,
        52 if fr => 0xbf,
        52 => 0xbe,
        53 if de => 0xbd,
        53 if fr => 0xdf,
        53 => 0xbf,
        54 => 0xa1,
        55 => 0x6a,
        56 => 0xa4,
        57 => 32,
        58 => 20,
        59..=68 => 0x70 + scan - 59,
        // Preserve the unprefixed scan for callers using legacy map modes.
        0x45 | 0xe045 => 0x90,
        70 => 0x91,
        71..=83 => row(
            71,
            &[103, 104, 105, 109, 100, 101, 102, 107, 97, 98, 99, 96, 110],
        ),
        86 => 0xe2,
        87 => 0x7a,
        88 => 0x7b,
        0x64..=0x6e => 0x7c + scan - 0x64,
        0x76 => 0x87,
        0xe01d => 0xa3,
        0xe035 => 0x6f,
        0xe037 => 0x2c,
        0xe038 => 0xa5,
        0xe047 => 36,
        0xe048 => 38,
        0xe049 => 33,
        0xe04b => 37,
        0xe04d => 39,
        0xe04f => 35,
        0xe050 => 40,
        0xe051 => 34,
        0xe052 => 45,
        0xe053 => 46,
        0xe05b..=0xe05d => scan & 255,
        0xe11d => 19,
        _ => return None,
    })
}

// Spec: https://docs.kernel.org/input/event-codes.html (EV_KEY)
// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-keyboard-input
#[cfg(target_os = "linux")]
pub(super) fn windows_scan(code: u32) -> Option<u16> {
    Some(match code {
        // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-keyboard-input
        // The legacy message table uses E045 for Num Lock. Keep Pause as
        // E11D internally until the message encoder emits its unprefixed 45.
        69 => 0xe045,
        1..=83 | 86..=88 => code as u16,
        96 => 0xe01c,
        97 => 0xe01d,
        98 => 0xe035,
        99 => 0xe037,
        100 => 0xe038,
        102..=111 => [
            0xe047, 0xe048, 0xe049, 0xe04b, 0xe04d, 0xe04f, 0xe050, 0xe051, 0xe052, 0xe053,
        ][code as usize - 102],
        119 => 0xe11d,
        125..=127 => 0xe05b + (code - 125) as u16,
        183..=193 => 0x64 + (code - 183) as u16,
        194 => 0x76,
        _ => return None,
    })
}
