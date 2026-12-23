use super::*;
use al_hle::{
    win64_os_ext::{
        default_os_ext,
        godot_user32_batch6::{VIRTUAL_RAW_KEYBOARD_HANDLE, VIRTUAL_RAW_MOUSE_HANDLE},
    },
    window::WM_INPUT,
};

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputdevice
const REMOVE: u32 = 1;
const NOLEGACY: u32 = 0x30;
const APPKEYS: u32 = 0x400;
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputheader
const HEADER: u32 = 24;
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getrawinputdata
const RID_INPUT: u32 = 0x1000_0003;
const RID_HEADER: u32 = 0x1000_0005;
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawkeyboard
const BREAK: u16 = 1;
const E0: u16 = 2;
const E1: u16 = 4;

const WM_CHAR: u32 = 0x102;
const WM_MOUSEMOVE: u32 = 0x200;
const GUARD: u8 = 0xa5;

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawinputdevice
#[repr(C)]
struct Device {
    usage_page: u16,
    usage: u16,
    flags: u32,
    target: u64,
}

fn device(usage: u16, flags: u32, target: u64) -> Device {
    Device {
        usage_page: 1,
        usage,
        flags,
        target,
    }
}

type Register = unsafe extern "win64" fn(*const c_void, u32, u32) -> i32;
type Peek = unsafe extern "win64" fn(*mut Win64Msg, *mut c_void, u32, u32, u32) -> i32;
type ReadData = unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, *mut u32, u32) -> u32;
type ReadBuffer = unsafe extern "win64" fn(*mut c_void, *mut u32, u32) -> u32;

struct Exports {
    register: Register,
    peek: Peek,
    data: ReadData,
    buffer: ReadBuffer,
}

impl Exports {
    fn new() -> Self {
        let resolve = |symbol| hle_target_addr_for_symbol("user32.dll", symbol).unwrap() as usize;
        // SAFETY: Each address resolves to the named User32 export with the stated Win64 ABI.
        unsafe {
            Self {
                register: std::mem::transmute::<usize, Register>(resolve(
                    "RegisterRawInputDevices",
                )),
                peek: std::mem::transmute::<usize, Peek>(resolve("PeekMessageW")),
                data: std::mem::transmute::<usize, ReadData>(resolve("GetRawInputData")),
                buffer: std::mem::transmute::<usize, ReadBuffer>(resolve("GetRawInputBuffer")),
            }
        }
    }

    fn register(&self, devices: &[Device]) -> i32 {
        // SAFETY: The slice contains the specified number of aligned Win64 RAWINPUTDEVICE records.
        unsafe {
            (self.register)(
                devices.as_ptr().cast(),
                devices.len() as u32,
                size_of::<Device>() as u32,
            )
        }
    }

    fn peek(&self, hwnd: u64, first: u32, last: u32, flags: u32) -> Option<Win64Msg> {
        let mut msg = std::mem::MaybeUninit::uninit();
        // SAFETY: Successful PeekMessageW initializes a complete MSG in msg.
        unsafe {
            ((self.peek)(msg.as_mut_ptr(), hwnd as _, first, last, flags) != 0)
                .then(|| msg.assume_init())
        }
    }

    fn raw(&self, hwnd: u64, flags: u32) -> Option<Win64Msg> {
        self.peek(hwnd, WM_INPUT, WM_INPUT, flags).inspect(|msg| {
            assert_eq!(msg.w_param, 0, "RIM_INPUT");
            assert_ne!(msg.l_param, 0);
        })
    }

    fn data(&self, handle: i64, command: u32, out: Option<&mut [u8]>, size: &mut u32) -> u32 {
        let output = out.map_or(ptr::null_mut(), |buf| {
            assert!(*size as usize <= buf.len());
            assert_eq!(buf.as_ptr().align_offset(8), 0);
            buf.as_mut_ptr().cast()
        });
        // SAFETY: The call gets a writable size and NULL or an aligned buffer of that capacity.
        unsafe { (self.data)(handle as _, command, output, size, HEADER) }
    }

    fn buffer(&self, out: Option<&mut [u8]>, size: &mut u32) -> u32 {
        let output = out.map_or(ptr::null_mut(), |buf| {
            assert!(*size as usize <= buf.len());
            assert_eq!(buf.as_ptr().align_offset(8), 0);
            buf.as_mut_ptr().cast()
        });
        // SAFETY: The call gets a writable size and NULL or an aligned buffer of that capacity.
        unsafe { (self.buffer)(output, size, HEADER) }
    }

    fn next_size(&self) -> u32 {
        let mut size = u32::MAX;
        assert_eq!(self.buffer(None, &mut size), 0);
        size
    }

    fn read(&self, handle: i64) -> Record {
        let mut size = 0;
        assert_eq!(self.data(handle, RID_INPUT, None, &mut size), 0);
        let mut out = Storage::new();
        let wanted = size;
        assert_eq!(
            self.data(handle, RID_INPUT, Some(out.output()), &mut size),
            wanted
        );
        assert_eq!(size, wanted);
        Record::decode(out.written(size))
    }

    fn drain(&self, capacity: u32) -> Vec<Record> {
        let mut out = Storage::new();
        let mut written = capacity;
        let count = self.buffer(Some(out.output()), &mut written);
        assert_ne!(count, u32::MAX);
        assert!(written <= capacity);
        let mut rest = out.written(written);
        let records = (0..count)
            .map(|_| {
                let next;
                (next, rest) = rest.split_at(word(rest, 4) as usize);
                Record::decode(next)
            })
            .collect();
        assert!(rest.is_empty());
        records
    }

    fn finish(&self, msg: &Win64Msg) {
        assert_eq!((msg.message, msg.w_param), (WM_INPUT, 0));
        // SAFETY: msg is a foreground WM_INPUT message removed from the active guest.
        unsafe { hle_def_window_proc_w(msg.hwnd as _, msg.message, msg.w_param, msg.l_param) };
        let mut size = 0;
        assert_eq!(self.data(msg.l_param, RID_INPUT, None, &mut size), u32::MAX);
    }
}

#[repr(align(8))]
struct Storage([u8; 512]);

impl Storage {
    fn new() -> Self {
        Self([GUARD; 512])
    }

    fn output(&mut self) -> &mut [u8] {
        &mut self.0[8..504]
    }

    fn written(&self, size: u32) -> &[u8] {
        let end = 8 + size as usize;
        assert!(self.0[..8]
            .iter()
            .chain(&self.0[end..])
            .all(|&b| b == GUARD));
        &self.0[8..end]
    }
}

fn half(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn pointer(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Record {
    Key {
        scan: u16,
        flags: u16,
        vk: u16,
        message: u32,
    },
    Mouse {
        buttons: u16,
        x: i32,
        y: i32,
    },
}

impl Record {
    fn bytes(self) -> u32 {
        match self {
            Self::Key { .. } => 40,
            Self::Mouse { .. } => 48,
        }
    }

    // Decode the public Win64 layout independently of the HLE packet encoder.
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawkeyboard
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-rawmouse
    fn decode(bytes: &[u8]) -> Self {
        assert_eq!(word(bytes, 4) as usize, bytes.len());
        assert_eq!(pointer(bytes, 16), 0);
        let record = match word(bytes, 0) {
            0 => {
                assert_eq!(pointer(bytes, 8), VIRTUAL_RAW_MOUSE_HANDLE as u64);
                assert_eq!(word(bytes, 24), 0);
                assert_eq!(half(bytes, 30), 0);
                assert_eq!(word(bytes, 32), 0);
                assert_eq!(word(bytes, 44), 0);
                Self::Mouse {
                    buttons: half(bytes, 28),
                    x: word(bytes, 36) as i32,
                    y: word(bytes, 40) as i32,
                }
            }
            1 => {
                assert_eq!(pointer(bytes, 8), VIRTUAL_RAW_KEYBOARD_HANDLE as u64);
                assert_eq!(half(bytes, 28), 0);
                assert_eq!(word(bytes, 36), 0);
                Self::Key {
                    scan: half(bytes, 24),
                    flags: half(bytes, 26),
                    vk: half(bytes, 30),
                    message: word(bytes, 32),
                }
            }
            ty => panic!("unexpected RAWINPUT type {ty}"),
        };
        assert_eq!(record.bytes() as usize, bytes.len());
        record
    }
}

fn key(scan: u16, flags: u16, vk: u16) -> Record {
    Record::Key {
        scan,
        flags,
        vk,
        message: if flags & BREAK == 0 {
            WM_KEYDOWN
        } else {
            WM_KEYUP
        },
    }
}

fn motion(x: i32, y: i32) -> Record {
    Record::Mouse { buttons: 0, x, y }
}

fn trace(records: &[Record]) -> String {
    records
        .iter()
        .map(|record| match *record {
            Record::Key { flags, vk, .. } => format!(
                "{} ({vk:#04x}) {}",
                char::from(u8::try_from(vk).unwrap()),
                if flags & BREAK == 0 { "down" } else { "up" }
            ),
            Record::Mouse { x, y, .. } => format!("mouse ({x:+}, {y:+})"),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn a() -> HostKey {
    host(0x41, 0x1e, Some('a'))
}

fn send(env: &LinuxExecEnv, hwnd: u64, key: HostKey, action: al_rhi::wsi_presenter::KeyAction) {
    post_keyboard(env, hwnd, HostKey { action, ..key });
}

fn tap(env: &LinuxExecEnv, hwnd: u64, key: HostKey) {
    send(env, hwnd, key, Down);
    send(env, hwnd, key, Up);
}

fn raw_fixture(test: impl FnOnce(&LinuxExecEnv, u64, &Exports)) {
    run_keyboard(|env, hwnd| {
        default_os_ext().attach_windows(Arc::clone(&env.windows));
        struct Detach;
        impl Drop for Detach {
            fn drop(&mut self) {
                default_os_ext().detach_runtime_hooks();
            }
        }
        let _detach = Detach;
        test(env, hwnd, &Exports::new());
    });
}

fn classic_a(api: &Exports, hwnd: u64) {
    let press = api.peek(hwnd, WM_KEYDOWN, WM_KEYUP, PM_REMOVE).unwrap();
    let release = api.peek(hwnd, WM_KEYDOWN, WM_KEYUP, PM_REMOVE).unwrap();
    assert_eq!(
        (press.hwnd, press.message, press.w_param, press.l_param),
        (hwnd, WM_KEYDOWN, 0x41, 0x001e_0001)
    );
    assert_eq!(
        (
            release.hwnd,
            release.message,
            release.w_param,
            release.l_param
        ),
        (hwnd, WM_KEYUP, 0x41, 0xc01e_0001)
    );
    // SAFETY: The local MSG is initialized and belongs to the active guest.
    assert_ne!(unsafe { hle_translate_message(&press) }, 0);
    let text = api.peek(hwnd, WM_CHAR, WM_CHAR, PM_REMOVE).unwrap();
    assert_eq!(
        (text.hwnd, text.w_param, text.l_param),
        (hwnd, u64::from(b'a'), 0x001e_0001)
    );
}

fn check_a_edges(registered: bool) {
    raw_fixture(|env, hwnd, api| {
        if registered {
            assert_eq!(api.register(&[device(6, 0, 0)]), 1);
        }
        tap(env, hwnd, a());
        classic_a(api, hwnd);
        if registered {
            let press = api.raw(hwnd, PM_REMOVE).expect("registered A down");
            let release = api.raw(hwnd, PM_REMOVE).expect("registered A up");
            assert_ne!(press.l_param, release.l_param);
            assert_eq!(api.read(press.l_param), key(0x1e, 0, 0x41));
            assert_eq!(api.read(release.l_param), key(0x1e, BREAK, 0x41));
        }
        assert!(api.raw(hwnd, PM_REMOVE).is_none());
    });
}

#[test]
fn keyboard_raw_registered_a_edges() {
    check_a_edges(true);
}

#[test]
fn keyboard_raw_unregistered_a_edges() {
    check_a_edges(false);
}

#[test]
fn keyboard_raw_mixed_reads() {
    raw_fixture(|env, hwnd, api| {
        assert_eq!(api.register(&[device(2, 0, 0), device(6, 0, 0)]), 1);
        env.windows.raw_pointer_focus(hwnd, true);
        let down = key(0x1e, 0, 0x41);
        let mouse = motion(3, -2);
        let up = key(0x1e, BREAK, 0x41);
        let send_trace = || {
            send(env, hwnd, a(), Down);
            env.windows.post_relative_motion(hwnd, 3 * 256, -2 * 256);
            send(env, hwnd, a(), Up);
        };

        send_trace();
        let buffered = api.drain(136);
        assert_eq!(buffered, [down, mouse, up]);
        assert!(api.raw(hwnd, PM_REMOVE).is_none());
        classic_a(api, hwnd);

        send_trace();
        let messages = [(); 3].map(|()| {
            let msg = api.raw(hwnd, PM_REMOVE).unwrap();
            let packet = api.read(msg.l_param);
            api.finish(&msg);
            packet
        });
        assert_eq!(messages, [down, mouse, up]);
        assert!(api.raw(hwnd, PM_REMOVE).is_none());
        assert_eq!(api.next_size(), 0);
        classic_a(api, hwnd);

        send_trace();
        let preview = api.raw(hwnd, 0).unwrap();
        assert_eq!(api.raw(hwnd, 0).unwrap().l_param, preview.l_param);
        let mut header_len = u32::MAX;
        assert_eq!(
            api.data(preview.l_param, RID_HEADER, None, &mut header_len),
            0
        );
        assert_eq!(header_len, HEADER);
        let mut out = Storage::new();
        assert_eq!(
            api.data(
                preview.l_param,
                RID_HEADER,
                Some(out.output()),
                &mut header_len
            ),
            HEADER
        );
        let header = out.written(header_len);
        assert_eq!(
            (
                word(header, 0),
                word(header, 4),
                pointer(header, 8),
                pointer(header, 16)
            ),
            (1, 40, VIRTUAL_RAW_KEYBOARD_HANDLE as u64, 0)
        );

        let mut short_out = Storage::new();
        let mut short = 39;
        assert_eq!(
            api.data(
                preview.l_param,
                RID_INPUT,
                Some(short_out.output()),
                &mut short
            ),
            u32::MAX
        );
        assert_eq!(short, 40);
        short_out.written(0);
        assert_eq!(api.read(preview.l_param), down);
        assert_eq!(api.next_size(), 40);
        let mut short = 39;
        let mut untouched = Storage::new();
        assert_eq!(api.buffer(Some(untouched.output()), &mut short), u32::MAX);
        assert_eq!(short, 40);
        untouched.written(0);

        let removed = api.raw(hwnd, PM_REMOVE).unwrap();
        assert_eq!(removed.l_param, preview.l_param);
        let mixed_head = api.read(removed.l_param);
        assert_eq!(mixed_head, down);
        assert_eq!(api.next_size(), 48);
        let mut mixed_tail = api.drain(87);
        assert_eq!(mixed_tail, [mouse]);
        assert_eq!(api.next_size(), 40);
        mixed_tail.extend(api.drain(40));
        assert_eq!(mixed_tail, [mouse, up]);
        assert_eq!(api.read(removed.l_param), mixed_head);
        api.finish(&removed);
        assert_eq!(api.next_size(), 0);
        assert!(api.raw(hwnd, 0).is_none());
        classic_a(api, hwnd);

        send_trace();
        let peeked = api.raw(hwnd, 0).unwrap();
        assert_eq!(api.drain(136), [down, mouse, up]);
        assert!(api.raw(hwnd, 0).is_none());
        let mut size = 0;
        assert_eq!(
            api.data(peeked.l_param, RID_INPUT, None, &mut size),
            u32::MAX
        );
        classic_a(api, hwnd);
        eprintln!("Win64 messages: {}", trace(&messages));
        eprintln!("Win64 buffer:   {}", trace(&buffered));
        eprintln!(
            "Win64 mixed:    {} from message, {} from buffer",
            trace(&[mixed_head]),
            trace(&mixed_tail)
        );
    });
}

#[path = "raw_input/model.rs"]
mod model;
#[path = "raw_input/routing.rs"]
mod routing;
