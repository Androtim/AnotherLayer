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
