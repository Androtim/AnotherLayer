//! Linux gamepad discovery (`/sys/class/input`) and non-blocking `/dev/input/event*` reading.
//!
//! Discovery and framing are pure `std` and testable against a fake sysfs tree and synthetic
//! byte chunks. Live gamepad snapshots use Linux evdev ioctls.

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    target_endian = "little",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod snapshot;

mod rumble;
pub use rumble::RumbleDevice;

use crate::evdev::{
    parse_input_events, LinuxInputEvent, ABS_HAT0X, ABS_HAT0Y, ABS_X, ABS_Y, BTN_DPAD_RIGHT,
    BTN_DPAD_UP, BTN_SOUTH, LINUX_INPUT_EVENT_BYTES,
};
use al_core::AlError;
use std::fs::File;
use std::io::{ErrorKind as IoErrorKind, Read};
use std::path::{Path, PathBuf};

/// Default sysfs directory listing input devices.
// Spec: https://www.kernel.org/doc/html/latest/input/input.html#evdev
pub const SYS_CLASS_INPUT: &str = "/sys/class/input";
/// Default directory holding the `event*` character devices.
pub const DEV_INPUT: &str = "/dev/input";
/// Hard upper bound on 64-bit words parsed from a sysfs capability bitmap (covers full `u16` bit space).
pub const MAX_CAPABILITY_BITMAP_WORDS: usize = 1024;
/// Hard upper bound on gamepads returned by [`discover_gamepads_in`].
pub const MAX_DISCOVERED_GAMEPADS: usize = 256;
/// Hard upper bound on bytes read from a single sysfs capability/name file.
const MAX_SYSFS_FILE_BYTES: u64 = 16 * 1024;

/// A gamepad found in sysfs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvdevDeviceInfo {
    /// Human readable device name (`device/name`).
    pub name: String,
    /// Event number, e.g. `5` for `event5`.
    pub event_number: u32,
    /// Path of the character device to open, e.g. `/dev/input/event5`.
    pub node: PathBuf,
}

/// Parses a sysfs capability bitmap (`device/capabilities/key`, `.../abs`).
///
/// The file holds space-separated hexadecimal words, most significant word first, each word
/// being one native `unsigned long` (64 bits on the supported hosts). Returns the words
/// least-significant first, so bit `n` lives in `words[n / 64]`.
// Spec: https://www.kernel.org/doc/html/latest/input/input.html#evdev (capabilities files)
pub fn parse_capability_bitmap(text: &str) -> Result<Vec<u64>, AlError> {
    let mut words = Vec::new();
    for token in text.split_whitespace() {
        if words.len() >= MAX_CAPABILITY_BITMAP_WORDS {
            return Err(AlError::parse(
                "hle::evdev_device",
                format!("capability bitmap exceeds maximum of {MAX_CAPABILITY_BITMAP_WORDS} words"),
            ));
        }
        if token.is_empty() || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(AlError::parse(
                "hle::evdev_device",
                format!("bad capability word {token:?}: expected unsigned hex digits"),
            ));
        }
        let word = u64::from_str_radix(token, 16).map_err(|e| {
            AlError::parse(
                "hle::evdev_device",
                format!("bad capability word {token:?}: {e}"),
            )
        })?;
        words.push(word);
    }
    words.reverse();
    Ok(words)
}

/// Returns whether `bit` is set in a bitmap produced by [`parse_capability_bitmap`].
#[must_use]
pub fn capability_has_bit(words: &[u64], bit: u16) -> bool {
    let idx = usize::from(bit) / 64;
    words
        .get(idx)
        .is_some_and(|w| w & (1u64 << (u32::from(bit) % 64)) != 0)
}

/// A device is treated as a gamepad when it reports `BTN_SOUTH` (the `BTN_GAMEPAD` alias) and
/// a left stick, a two-axis hat or all four digital D-pad buttons. Discovery and
/// [`EvdevReader::gamepad_snapshot`] use this check to exclude mixed keyboard nodes.
/// [`EvdevReader::open`] and [`EvdevReader::poll`] alone do not validate device capabilities.
// Spec: https://www.kernel.org/doc/html/latest/input/gamepad.html#detection
#[must_use]
pub fn is_gamepad(key_bits: &[u64], abs_bits: &[u64]) -> bool {
    // Spec: https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/input-event-codes.h
    // Fail closed on the legacy key range, except these audio, navigation and capture controls.
    const KEY_ESC: u16 = 1;
    const KEY_MUTE: u16 = 113;
    const KEY_VOLUMEDOWN: u16 = 114;
    const KEY_VOLUMEUP: u16 = 115;
    const KEY_BACK: u16 = 158;
    const KEY_RECORD: u16 = 167;
    const KEY_HOMEPAGE: u16 = 172;
    const BTN_MISC: u16 = 0x100;
    if (KEY_ESC..BTN_MISC).any(|code| {
        !matches!(
            code,
            KEY_MUTE | KEY_VOLUMEDOWN | KEY_VOLUMEUP | KEY_BACK | KEY_RECORD | KEY_HOMEPAGE
        ) && capability_has_bit(key_bits, code)
    }) {
        return false;
    }
    let axis_pair = |x, y| capability_has_bit(abs_bits, x) && capability_has_bit(abs_bits, y);
    capability_has_bit(key_bits, BTN_SOUTH)
        && (axis_pair(ABS_X, ABS_Y)
            || axis_pair(ABS_HAT0X, ABS_HAT0Y)
            || (BTN_DPAD_UP..=BTN_DPAD_RIGHT).all(|key| capability_has_bit(key_bits, key)))
}

fn read_capped_sysfs_string(path: &Path) -> Option<String> {
    let file = File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_SYSFS_FILE_BYTES).read_to_end(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

/// Scans `sys_class_input` for gamepads and maps each to `dev_input/eventN`.
/// Missing or unreadable directories simply yield an empty list (no gamepad, or not Linux).
#[must_use]
pub fn discover_gamepads_in(sys_class_input: &Path, dev_input: &Path) -> Vec<EvdevDeviceInfo> {
    let Ok(entries) = std::fs::read_dir(sys_class_input) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        if found.len() >= MAX_DISCOVERED_GAMEPADS {
            break;
        }
        let file_name = entry.file_name();
        let Some(number) = file_name
            .to_str()
            .and_then(|n| n.strip_prefix("event"))
            .and_then(|n| n.parse::<u32>().ok())
        else {
            continue;
        };
        let device = entry.path().join("device");
        let read = |rel: &str| read_capped_sysfs_string(&device.join(rel));
        let Some(key) = read("capabilities/key") else {
            continue;
        };
        let abs = read("capabilities/abs").unwrap_or_default();
        let (Ok(key), Ok(abs)) = (parse_capability_bitmap(&key), parse_capability_bitmap(&abs))
        else {
            continue;
        };
        if !is_gamepad(&key, &abs) {
            continue;
        }
        found.push(EvdevDeviceInfo {
            name: read("name")
                .map(|n| n.trim().to_owned())
                .unwrap_or_default(),
            event_number: number,
            node: dev_input.join(format!("event{number}")),
        });
    }
    found.sort_by_key(|d| d.event_number);
    found
}

/// [`discover_gamepads_in`] on the real `/sys/class/input` and `/dev/input`.
#[must_use]
pub fn discover_gamepads() -> Vec<EvdevDeviceInfo> {
    discover_gamepads_in(Path::new(SYS_CLASS_INPUT), Path::new(DEV_INPUT))
}

/// Re-frames an arbitrary byte stream into whole `struct input_event` records, keeping a
/// partial trailing record in a fixed stack buffer until the next chunk completes it.
#[derive(Debug, Default)]
pub struct EvdevStreamDecoder {
    pending: [u8; LINUX_INPUT_EVENT_BYTES],
    pending_len: usize,
}

impl EvdevStreamDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `chunk` and returns every event completed by it.
    pub fn push(&mut self, mut chunk: &[u8]) -> Vec<LinuxInputEvent> {
        if chunk.is_empty() {
            return Vec::new();
        }
        let mut events = Vec::new();
        if self.pending_len > 0 {
            let need = LINUX_INPUT_EVENT_BYTES.saturating_sub(self.pending_len);
            if chunk.len() < need {
                self.pending[self.pending_len..self.pending_len + chunk.len()]
                    .copy_from_slice(chunk);
                self.pending_len += chunk.len();
                return events;
            }
            self.pending[self.pending_len..LINUX_INPUT_EVENT_BYTES].copy_from_slice(&chunk[..need]);
            self.pending_len = 0;
            if let Ok(parsed) = parse_input_events(&self.pending) {
                events.extend(parsed);
            }
            chunk = &chunk[need..];
        }
        let whole = chunk.len() - (chunk.len() % LINUX_INPUT_EVENT_BYTES);
        let max_batch_bytes = crate::evdev::MAX_INPUT_EVENTS_PER_PARSE * LINUX_INPUT_EVENT_BYTES;
        for part in chunk[..whole].chunks(max_batch_bytes) {
            if let Ok(parsed) = parse_input_events(part) {
                events.extend(parsed);
            }
        }
        let rem = &chunk[whole..];
        if !rem.is_empty() {
            self.pending[..rem.len()].copy_from_slice(rem);
            self.pending_len = rem.len();
        }
        events
    }

    /// Bytes of an incomplete record still waiting for more data.
    #[must_use]
    pub fn pending_bytes(&self) -> usize {
        self.pending_len
    }
}

/// A non-blocking reader over one `/dev/input/event*` node.
#[derive(Debug)]
pub struct EvdevReader {
    file: std::sync::Arc<File>,
    decoder: EvdevStreamDecoder,
}

impl EvdevReader {
    /// Opens `node` read-only and non-blocking (needs read access to `/dev/input`, normally the
    /// `input` group).
    #[cfg(target_os = "linux")]
    pub fn open(node: &Path) -> Result<Self, AlError> {
        use std::os::unix::fs::OpenOptionsExt;
        // Spec: Linux `O_NONBLOCK` is 0o4000 on x86_64 and aarch64 (asm-generic/fcntl.h).
        const O_NONBLOCK: i32 = 0o4000;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NONBLOCK)
            .open(node)?;
        Ok(Self {
            file: file.into(),
            decoder: EvdevStreamDecoder::new(),
        })
    }

    /// Evdev is Linux-only.
    #[cfg(not(target_os = "linux"))]
    pub fn open(_node: &Path) -> Result<Self, AlError> {
        Err(AlError::invalid_input(
            "hle::evdev_device",
            "evdev input is only available on Linux",
        ))
    }

    /// Snapshot queries require a supported Linux evdev ABI.
    #[cfg(not(all(
        target_os = "linux",
        target_pointer_width = "64",
        target_endian = "little",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    pub fn gamepad_snapshot(
        &self,
    ) -> Result<
        (
            crate::evdev::EvdevGamepadTracker,
            crate::evdev_map::EvdevCalibration,
        ),
        AlError,
    > {
        Err(AlError::invalid_input(
            "hle::evdev_device",
            "evdev snapshots require little-endian 64-bit x86_64 or aarch64 Linux",
        ))
    }

    /// Read up to 16 batches so continuously active devices cannot starve the caller.
    pub fn poll(&mut self) -> Result<Vec<LinuxInputEvent>, AlError> {
        let mut buf = [0u8; LINUX_INPUT_EVENT_BYTES * 64];
        let mut events = Vec::new();
        for _ in 0..16 {
            match self.file.as_ref().read(&mut buf) {
                Ok(0) => break,
                Ok(n) => events.extend(self.decoder.push(&buf[..n])),
                Err(e) if e.kind() == IoErrorKind::WouldBlock => break,
                Err(e) if e.kind() == IoErrorKind::Interrupted => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evdev::{EV_KEY, EV_SYN, SYN_REPORT};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("al_evdev_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn fake_device(root: &Path, event: &str, name: &str, key: &str, abs: &str) {
        let caps = root.join(event).join("device/capabilities");
        fs::create_dir_all(&caps).unwrap();
        fs::write(root.join(event).join("device/name"), format!("{name}\n")).unwrap();
        fs::write(caps.join("key"), format!("{key}\n")).unwrap();
        fs::write(caps.join("abs"), format!("{abs}\n")).unwrap();
    }

    fn record(event_type: u16, code: u16, value: i32) -> [u8; LINUX_INPUT_EVENT_BYTES] {
        let mut r = [0u8; LINUX_INPUT_EVENT_BYTES];
        r[16..18].copy_from_slice(&event_type.to_le_bytes());
        r[18..20].copy_from_slice(&code.to_le_bytes());
        r[20..24].copy_from_slice(&value.to_le_bytes());
        r
    }

    #[test]
    fn capability_bitmap_is_most_significant_word_first() {
        // Three words, most significant first: word 2 = 0x8000, word 1 = 1 << 52, word 0 = 0.
        let words = parse_capability_bitmap("8000 10000000000000 0").unwrap();
        assert_eq!(words, vec![0, 0x10_0000_0000_0000, 0x8000]);
        assert!(capability_has_bit(&words, 64 + 52));
        assert!(capability_has_bit(&words, 128 + 15));
        assert!(!capability_has_bit(&words, 3));
        assert!(!capability_has_bit(&words, 4000), "out of range is false");
        assert!(parse_capability_bitmap("zz").is_err());
    }

    #[test]
    fn discovery_accepts_gamepads_and_rejects_mice_and_keyboards() {
        let sys = temp_dir("sys");
        let dev = Path::new("/dev/input");
        // BTN_SOUTH = 0x130 = 304 -> word 4, bit 48; words are listed most significant first.
        let pad_key = "0 0 0 1000000000000 0 0 0 0";
        fake_device(&sys, "event7", "Test Pad", pad_key, "3"); // ABS_X | ABS_Y
        fake_device(&sys, "event2", "Test Pad Two", pad_key, "3");
        fake_device(&sys, "event3", "Mouse", pad_key, "100000000"); // button only, no sticks
        fake_device(&sys, "event4", "Keyboard", "0 0 0 0 0", "0");
        fs::create_dir_all(sys.join("input9")).unwrap(); // not an eventN entry

        let found = discover_gamepads_in(&sys, dev);
        let names: Vec<_> = found.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(
            names,
            ["Test Pad Two", "Test Pad"],
            "sorted by event number"
        );
        assert_eq!(found[0].node, dev.join("event2"));
        assert_eq!(found[1].event_number, 7);
        assert!(discover_gamepads_in(&sys.join("missing"), dev).is_empty());
        let _ = fs::remove_dir_all(&sys);
    }

    #[test]
    fn mixed_keyboard_nodes_are_rejected_even_with_gamepad_controls() {
        let sys = temp_dir("mixed");
        // KEY_A, KEY_SPACE and KEY_ENTER, with and without BTN_SOUTH + ABS_X/Y.
        let typing = (1u64 << 30) | (1 << 57) | (1 << 28);
        fake_device(&sys, "event1", "Keyboard", &format!("{typing:x}"), "0");
        fake_device(
            &sys,
            "event2",
            "Mixed",
            &format!("1000000000000 0 0 0 {typing:x}"),
            "3",
        );
        // KEY_RECORD (word 2, bit 39) accompanies the Xbox capture button.
        let capture = "1000000000000 0 8000000000 0 0";
        fake_device(&sys, "event3", "Pad", capture, "3");
        let found = discover_gamepads_in(&sys, Path::new("/dev/input"));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].event_number, 3);

        let mut pad = parse_capability_bitmap(capture).unwrap();
        for code in [113, 114, 115] {
            pad[code / 64] |= 1 << (code % 64);
            assert!(is_gamepad(&pad, &[3]));
        }
        for code in [1, 28, 30, 57, 103, 105, 106, 108] {
            let mut mixed = pad.clone();
            mixed[code / 64] |= 1 << (code % 64);
            assert!(!is_gamepad(&mixed, &[3]), "accepted key {code}");
        }
        let _ = fs::remove_dir_all(&sys);
    }

    #[test]
    fn back_and_homepage_are_allowed_only_on_gamepads_without_typing_keys() {
        for controls in [&[158][..], &[172], &[158, 172]] {
            let mut keys = [0u64; 5];
            for &code in controls {
                keys[code / 64] |= 1 << (code % 64);
            }
            assert!(!is_gamepad(&keys, &[3]), "missing BTN_SOUTH");
            let south = usize::from(BTN_SOUTH);
            keys[south / 64] |= 1 << (south % 64);
            assert!(!is_gamepad(&keys, &[]), "missing stick and D-pad");
            assert!(is_gamepad(&keys, &[3]), "rejected controls {controls:?}");
            for code in [1, 28, 30, 57, 103, 159, 173] {
                let mut mixed = keys;
                mixed[code / 64] |= 1 << (code % 64);
                assert!(!is_gamepad(&mixed, &[3]), "accepted key {code}");
            }
        }
    }

    #[test]
    fn discovery_accepts_stickless_dpad_devices_but_requires_btn_south() {
        let sys = temp_dir("dpad");
        let face = "1000000000000 0 0 0 0";
        let digital = format!("f00000000 0 0 0 {face}");
        fake_device(&sys, "event1", "Hat", face, "30000");
        fake_device(&sys, "event2", "Digital", &digital, "0");
        fs::remove_file(sys.join("event2/device/capabilities/abs")).unwrap();
        fake_device(
            &sys,
            "event3",
            "Keyboard",
            "f00000000 0 0 0 0 0 0 0 1",
            "30000",
        );
        fake_device(&sys, "event4", "Incomplete", face, "10000");
        let found = discover_gamepads_in(&sys, Path::new("/dev/input"));
        assert_eq!(
            found.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(),
            ["Hat", "Digital"]
        );
        let _ = fs::remove_dir_all(&sys);
    }

    #[test]
    fn decoder_reassembles_records_split_across_chunks() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&record(EV_KEY, BTN_SOUTH, 1));
        bytes.extend_from_slice(&record(EV_SYN, SYN_REPORT, 0));
        let mut dec = EvdevStreamDecoder::new();
        assert!(dec.push(&bytes[..10]).is_empty());
        assert_eq!(dec.pending_bytes(), 10);
        let first = dec.push(&bytes[10..30]);
        assert_eq!(first.len(), 1);
        assert_eq!((first[0].event_type, first[0].code), (EV_KEY, BTN_SOUTH));
        assert_eq!(dec.pending_bytes(), 6);
        let rest = dec.push(&bytes[30..]);
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].event_type, EV_SYN);
        assert_eq!(dec.pending_bytes(), 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reader_polls_a_node_without_blocking() {
        let dir = temp_dir("node");
        let node = dir.join("event0");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&record(EV_KEY, BTN_SOUTH, 1));
        bytes.extend_from_slice(&record(EV_SYN, SYN_REPORT, 0));
        fs::write(&node, &bytes).unwrap();
        let mut reader = EvdevReader::open(&node).unwrap();
        assert!(reader.gamepad_snapshot().is_err(), "regular file");
        let events = reader.poll().unwrap();
        assert_eq!(events.len(), 2);
        assert!(
            reader.poll().unwrap().is_empty(),
            "drained: nothing pending"
        );
        assert!(EvdevReader::open(&dir.join("absent")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
