use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard};

use al_hle::win64_os_ext::godot_user32_final_a_m::{
    set_runtime_hooks, GodotUser32FinalAMRuntimeHooks,
};
use al_hle::win64_os_ext::{default_os_ext, lookup_win64_os_export};

#[cfg(target_arch = "x86_64")]
macro_rules! abi_fn {
    (fn($($arg:ty),*) -> $ret:ty) => { unsafe extern "win64" fn($($arg),*) -> $ret };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! abi_fn {
    (fn($($arg:ty),*) -> $ret:ty) => { unsafe extern "system" fn($($arg),*) -> $ret };
}

const US: usize = 0x0409_0409;
const DE: usize = 0x0407_0407;
const FR: usize = 0x040C_040C;
const UNKNOWN: usize = 0x1234_0407;
const KLF_SETFORPROCESS: u32 = 0x0100;
const ERROR_SENTINEL: u32 = 0xFEED_BEEF;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_NOT_FOUND: u32 = 1168;

static SERIAL: Mutex<()> = Mutex::new(());
static GUEST_TID: AtomicU32 = AtomicU32::new(1);
static LAST_ERROR: AtomicU32 = AtomicU32::new(ERROR_SENTINEL);

static HOOKS: GodotUser32FinalAMRuntimeHooks = GodotUser32FinalAMRuntimeHooks {
    current_thread_id: || GUEST_TID.load(Ordering::Relaxed),
    current_process_id: || 1,
    tracked_hwnds: Vec::new,
    is_dirty_paint: |_| false,
};

struct TestState {
    _serial: MutexGuard<'static, ()>,
}

impl TestState {
    fn enter() -> Self {
        let state = Self {
            _serial: SERIAL
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        };
        GUEST_TID.store(1, Ordering::Relaxed);
        set_runtime_hooks(Some(&HOOKS));
        default_os_ext()
            .attach_last_error_setter(Some(|error| LAST_ERROR.store(error, Ordering::Relaxed)));
        state
    }
}

impl Drop for TestState {
    fn drop(&mut self) {
        set_runtime_hooks(None);
        default_os_ext().attach_last_error_setter(None);
        default_os_ext().detach_runtime_hooks();
    }
}

type Activate = abi_fn!(fn(*mut c_void, u32) -> *mut c_void);
type List = abi_fn!(fn(i32, *mut *mut c_void) -> i32);
type Name = abi_fn!(fn(*mut u16) -> i32);
type Scan = abi_fn!(fn(u16, *mut c_void) -> i16);
type ScanCurrent = abi_fn!(fn(u16) -> i16);
type Unicode = abi_fn!(fn(u32, u32, *const u8, *mut u16, i32, u32, *mut c_void) -> i32);

struct KeyboardExports {
    activate: Activate,
    list: List,
    name: Name,
    scan: Scan,
    unicode: Unicode,
}

impl KeyboardExports {
    fn resolve() -> Self {
        let resolve = |name| lookup_win64_os_export("user32.dll", name).unwrap() as usize;
        // SAFETY: Each User32 export has its corresponding ABI and signature.
        unsafe {
            Self {
                activate: std::mem::transmute::<usize, Activate>(resolve("ActivateKeyboardLayout")),
                list: std::mem::transmute::<usize, List>(resolve("GetKeyboardLayoutList")),
                name: std::mem::transmute::<usize, Name>(resolve("GetKeyboardLayoutNameW")),
                scan: std::mem::transmute::<usize, Scan>(resolve("VkKeyScanExW")),
                unicode: std::mem::transmute::<usize, Unicode>(resolve("ToUnicodeEx")),
            }
        }
    }

    fn activate(&self, hkl: usize, flags: u32) {
        // SAFETY: All inputs are integer handles and flags.
        assert!(!unsafe { (self.activate)(hkl as *mut c_void, flags) }.is_null());
    }

    fn layouts(&self) -> Vec<usize> {
        // SAFETY: A zero capacity with a NULL buffer queries the layout count.
        let count = unsafe { (self.list)(0, ptr::null_mut()) };
        assert!(count > 0);
        let mut layouts = vec![ptr::null_mut(); count as usize];
        // SAFETY: The buffer is writable for exactly count handles.
        assert_eq!(unsafe { (self.list)(count, layouts.as_mut_ptr()) }, count);
        layouts.into_iter().map(|hkl| hkl as usize).collect()
    }

    fn scan(&self, ch: u16, hkl: usize) -> i16 {
        LAST_ERROR.store(ERROR_SENTINEL, Ordering::Relaxed);
        // SAFETY: The HKL is an opaque handle and is never dereferenced.
        let result = unsafe { (self.scan)(ch, hkl as *mut c_void) };
        assert_eq!(LAST_ERROR.load(Ordering::Relaxed), ERROR_SENTINEL);
        result
    }

    // The test must supply nine writable UTF-16 units or a rejected pointer.
    unsafe fn name(&self, dest: *mut u16) -> (i32, u32) {
        LAST_ERROR.store(ERROR_SENTINEL, Ordering::Relaxed);
        // SAFETY: The caller guarantees a sufficient buffer or a rejected pointer.
        let result = unsafe { (self.name)(dest) };
        (result, LAST_ERROR.load(Ordering::Relaxed))
    }

    fn assert_active(&self, name: &[u8; 9], scan: i16) {
        let mut klid = [0xAAAA; 9];
        // SAFETY: The aligned buffer holds all nine UTF-16 units.
        assert_eq!(unsafe { self.name(klid.as_mut_ptr()) }, (1, ERROR_SENTINEL));
        assert_eq!(klid, name.map(u16::from));
        assert_eq!(self.scan('@' as u16, 0), scan);
    }

    fn translate_de(&self, vk: u32, scan: u32) -> (i32, [u16; 2]) {
        let keys = [0u8; 256];
        let mut text = [0xAAAA; 2];
        // SAFETY: The key state and UTF-16 output have the required lengths.
        let count = unsafe {
            (self.unicode)(
                vk,
                scan,
                keys.as_ptr(),
                text.as_mut_ptr(),
                2,
                0,
                DE as *mut c_void,
            )
        };
        (count, text)
    }
}

#[test]
fn keyboard_layout_baseline() {
    let _state = TestState::enter();
    let api = KeyboardExports::resolve();
    api.activate(DE, 0);
    let mut klid = [0u16; 9];
    LAST_ERROR.store(ERROR_SENTINEL, Ordering::Relaxed);
    // SAFETY: The HKL is an opaque handle.
    let scan = unsafe { (api.scan)('@' as u16, DE as *mut c_void) };
    let scan_error = LAST_ERROR.load(Ordering::Relaxed);
    // SAFETY: The aligned buffer holds all nine UTF-16 units.
    let (status, name_error) = unsafe { api.name(klid.as_mut_ptr()) };
    let name = String::from_utf16(&klid[..8]).unwrap();
    eprintln!("VkKeyScanExW('@', DE) = {scan:#06x} ({scan}), GetKeyboardLayoutNameW = {status}, KLID = {name}");
    assert_eq!(
        (scan, status, name.as_str(), klid[8], scan_error, name_error),
        (0x0651, 1, "00000407", 0, ERROR_SENTINEL, ERROR_SENTINEL)
    );
}

#[test]
fn keyboard_layout_queries_follow_guest_selection() {
    let _state = TestState::enter();
    let api = KeyboardExports::resolve();
    let initial_layouts = api.layouts();
    assert_eq!(initial_layouts, [US]);
    api.assert_active(b"00000409\0", 0x0132);
    for (short, full, mapped) in [
        (0x0409, US, 0x0132),
        (0x0407, DE, 0x0651),
        (0x040C, FR, 0x0630),
    ] {
        assert_eq!(api.scan('@' as u16, short), mapped);
        assert_eq!(api.scan('@' as u16, full), mapped);
    }
    assert_eq!(api.layouts(), initial_layouts);

    let addr = lookup_win64_os_export("user32.dll", "VkKeyScanW").unwrap() as usize;
    // SAFETY: The User32 export takes one UTF-16 unit and returns a signed SHORT.
    let scan_current: ScanCurrent = unsafe { std::mem::transmute(addr) };
    assert_eq!(unsafe { scan_current('+' as u16) }, 0x006B);

    for (hkl, ch, expected) in [
        (US, 'a', 0x0041),
        (US, 'A', 0x0141),
        (US, '7', 0x0037),
        (US, '+', 0x01BB),
        (US, ' ', 0x0020),
        (US, '\t', 0x0009),
        (US, '\r', 0x000D),
        (US, '\x08', 0x0008),
        (DE, 'ä', 0x00DE),
        (FR, '1', 0x0131),
        (FR, '&', 0x0031),
        (US, '\u{2603}', -1),
    ] {
        assert_eq!(
            api.scan(ch as u16, hkl),
            expected,
            "{ch:?} with HKL {hkl:#x}"
        );
    }
    assert_eq!(api.scan(0xD800, US), -1);
    assert_eq!(api.scan('@' as u16, UNKNOWN), -1);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(api.scan('@' as u16, 0x1_0000_0000 | DE), -1);
    assert_eq!(api.layouts(), initial_layouts);

    api.activate(DE, 0);
    let de_layouts = api.layouts();
    assert_eq!(api.translate_de(0xDD, 0x0D), (-1, ['´' as u16, 0xAAAA]));
    assert_eq!(api.scan('@' as u16, FR), 0x0630);
    api.assert_active(b"00000407\0", 0x0651);
    assert_eq!(api.scan('@' as u16, DE), 0x0651);
    assert_eq!(api.translate_de(0x45, 0x12), (1, ['é' as u16, 0xAAAA]));
    assert_eq!(api.layouts(), de_layouts);

    GUEST_TID.store(2, Ordering::Relaxed);
    api.activate(FR, 0);
    api.assert_active(b"0000040C\0", 0x0630);

    #[repr(align(2))]
    struct GuardedName([u8; 20]);
    let mut output = GuardedName([0xA5; 20]);
    let dest = output.0[1..19].as_mut_ptr().cast::<u16>();
    assert_eq!(dest as usize % 2, 1);
    // SAFETY: Bytes 1 through 18 hold the entire possibly unaligned name.
    assert_eq!(unsafe { api.name(dest) }, (1, ERROR_SENTINEL));
    let expected = b"0000040C\0"
        .iter()
        .flat_map(|&byte| u16::from(byte).to_ne_bytes());
    assert!(output.0[1..19].iter().copied().eq(expected));
    assert_eq!([output.0[0], output.0[19]], [0xA5; 2]);

    GUEST_TID.store(1, Ordering::Relaxed);
    api.assert_active(b"00000407\0", 0x0651);
    api.activate(US, KLF_SETFORPROCESS);
    for tid in [1, 2, 3] {
        GUEST_TID.store(tid, Ordering::Relaxed);
        api.assert_active(b"00000409\0", 0x0132);
    }
    api.activate(DE, KLF_SETFORPROCESS);
    GUEST_TID.store(4, Ordering::Relaxed);
    api.assert_active(b"00000407\0", 0x0651);

    default_os_ext()
        .godot_user32_final_a_m
        .register_keyboard_layout(UNKNOWN);
    api.activate(UNKNOWN, 0);
    assert_eq!(api.scan('@' as u16, 0), -1);
    assert_eq!(api.scan('@' as u16, UNKNOWN), -1);
    assert_eq!(api.scan('@' as u16, DE), 0x0651);
    let mut klid = [0xAAAA; 9];
    // SAFETY: The valid buffer holds nine units. NULL and low pointers must
    // be rejected before the implementation attempts any write.
    unsafe {
        assert_eq!(api.name(klid.as_mut_ptr()), (0, ERROR_NOT_FOUND));
        assert_eq!(api.name(ptr::null_mut()), (0, ERROR_INVALID_PARAMETER));
        assert_eq!(
            api.name(0xFFFFusize as *mut u16),
            (0, ERROR_INVALID_PARAMETER)
        );
    }
    assert_eq!(klid, [0xAAAA; 9]);
}
