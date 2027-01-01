//! Entry #901: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-hle` Win32 Registry (`advapi32`), `user32` Window/Message/WM_COPYDATA,
//! `comctl32` Subclass re-entrancy, and Clipboard bounds.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::win64_os_ext::advapi32::{
    decode_value_bytes, encode_wide_bytes, hle_reg_open_key_ex_w, hle_reg_query_value_ex_w,
    hle_reg_set_value_ex_w, Advapi32State, RegistryValue, HKEY_CURRENT_USER, REG_BINARY, REG_DWORD,
    REG_MULTI_SZ, REG_SZ, RRF_RT_ANY,
};
use al_hle::win64_os_ext::comctl_comdlg_imm_ext::ComctlComdlgImmState;
use al_hle::win64_os_ext::godot_batch3::GodotBatch3State;
use al_hle::win64_os_ext::{ERROR_INVALID_PARAMETER, ERROR_SUCCESS};
use al_hle::window::{
    is_in_wndproc_dispatch, is_wndproc_depth_exceeded, wndproc_dispatch_depth, CreateWindowDesc,
    WindowRuntime, WndProcDispatchGuard, MAX_WNDPROC_DISPATCH_DEPTH, PM_REMOVE, WM_COPYDATA,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
}

fn make_recorder() -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        "entry901-hle",
        "AnotherLayer",
        "entry901",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

#[test]
fn registry_enforces_depth_name_size_multi_sz_and_noncanonical_pointers() {
    let reg = Advapi32State::new();

    // 1. Key depth > 64 rejected across create, open, delete, delete_tree, get_value.
    let deep_subkey = vec!["k"; 65].join("\\");
    assert_eq!(
        reg.reg_create_key(HKEY_CURRENT_USER, &deep_subkey, true, None),
        Err(ERROR_INVALID_PARAMETER)
    );
    assert_eq!(
        reg.reg_open_key(HKEY_CURRENT_USER, Some(&deep_subkey), true, None),
        Err(ERROR_INVALID_PARAMETER)
    );
    assert_eq!(
        reg.reg_delete_key(HKEY_CURRENT_USER, Some(&deep_subkey), None),
        ERROR_INVALID_PARAMETER
    );
    assert_eq!(
        reg.reg_delete_tree(HKEY_CURRENT_USER, Some(&deep_subkey), None),
        ERROR_INVALID_PARAMETER
    );
    assert_eq!(
        reg.reg_get_value_ex(
            HKEY_CURRENT_USER,
            Some(&deep_subkey),
            Some("v"),
            RRF_RT_ANY,
            true,
            None
        ),
        Err(ERROR_INVALID_PARAMETER)
    );

    // 2. Oversized key segment (> 255) and value name (> 16,383) and value payload (> 1 MiB) rejected.
    let huge_seg = "a".repeat(256);
    assert_eq!(
        reg.reg_create_key(HKEY_CURRENT_USER, &huge_seg, true, None),
        Err(ERROR_INVALID_PARAMETER)
    );
    let (hkey, _) = reg
        .reg_create_key(HKEY_CURRENT_USER, "Software\\Entry901Test", true, None)
        .expect("create valid key");
    let huge_vname = "v".repeat(16_384);
    assert_eq!(
        reg.reg_set_value(
            hkey,
            Some(&huge_vname),
            REG_DWORD,
            &1u32.to_le_bytes(),
            true,
            None
        ),
        ERROR_INVALID_PARAMETER
    );
    let huge_payload = vec![0u8; 1024 * 1024 + 1];
    assert_eq!(
        reg.reg_set_value(hkey, Some("big"), REG_BINARY, &huge_payload, true, None),
        ERROR_INVALID_PARAMETER
    );

    // 3. REG_MULTI_SZ odd-length / empty / ANSI <-> UTF-16LE canonical double-NUL termination.
    let empty_wide = encode_wide_bytes(&[], true, REG_MULTI_SZ);
    assert_eq!(empty_wide, vec![0, 0, 0, 0]);
    let odd_wide = encode_wide_bytes(b"A", true, REG_MULTI_SZ);
    assert!(odd_wide.len() >= 4 && odd_wide.ends_with(&[0, 0, 0, 0]));
    assert_eq!(
        reg.reg_set_value(hkey, Some("multi"), REG_MULTI_SZ, b"one\0two", false, None),
        ERROR_SUCCESS
    );
    let (ty, wide_out) = reg
        .reg_query_value(hkey, Some("multi"), true, None)
        .expect("query wide multi_sz");
    assert_eq!(ty, REG_MULTI_SZ);
    assert!(wide_out.ends_with(&[0, 0, 0, 0]));
    let (_, ansi_out) = reg
        .reg_query_value(hkey, Some("multi"), false, None)
        .expect("query ansi multi_sz");
    assert!(ansi_out.ends_with(&[0, 0]));
    assert_eq!(reg.reg_close_key(hkey, None), ERROR_SUCCESS);

    // 4. Win64 ABI exports reject non-canonical guest pointers without crashing.
    let bogus_ptrs: &[usize] = &[
        0,
        0x10,
        0xFFFF,
        0x0000_8000_0000_0000,
        0xDEAD_BEEF_DEAD_BEEF,
        usize::MAX,
    ];
    for &raw in bogus_ptrs {
        unsafe {
            assert_eq!(
                hle_reg_open_key_ex_w(HKEY_CURRENT_USER, ptr::null(), 0, 0, raw as *mut usize),
                ERROR_INVALID_PARAMETER as i32
            );
            assert_eq!(
                hle_reg_set_value_ex_w(
                    HKEY_CURRENT_USER,
                    ptr::null(),
                    0,
                    REG_DWORD,
                    raw as *const u8,
                    4,
                ),
                ERROR_INVALID_PARAMETER as i32
            );
            let mut valid_ty = 0x1234_5678u32;
            let env_w: Vec<u16> = "Environment\0".encode_utf16().collect();
            let mut h_env = 0usize;
            assert_eq!(
                hle_reg_open_key_ex_w(HKEY_CURRENT_USER, env_w.as_ptr(), 0, 0, &mut h_env),
                ERROR_SUCCESS as i32
            );
            let temp_w: Vec<u16> = "TEMP\0".encode_utf16().collect();
            if raw != 0 {
                assert_eq!(
                    hle_reg_query_value_ex_w(
                        h_env,
                        temp_w.as_ptr(),
                        ptr::null_mut(),
                        &mut valid_ty,
                        raw as *mut u8,
                        raw as *mut u32,
                    ),
                    ERROR_INVALID_PARAMETER as i32
                );
                // Must NOT have partially overwritten *lp_type on invalid pointer rejection.
                assert_eq!(valid_ty, 0x1234_5678);
            }
            let _ = al_hle::win64_os_ext::advapi32::hle_reg_close_key(h_env);
        }
    }
}

static SUBCLASS_TEST_STATE: OnceLock<ComctlComdlgImmState> = OnceLock::new();
static SUBCLASS_CALL_COUNTER: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_arch = "x86_64")]
unsafe extern "win64" fn self_removing_reentrant_subclass(
    hwnd: *mut c_void,
    u_msg: u32,
    w_param: usize,
    l_param: isize,
    _u_id_subclass: usize,
    dw_ref_data: usize,
) -> isize {
    SUBCLASS_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    let st = SUBCLASS_TEST_STATE.get().expect("state initialized");
    // Remove an earlier subclass (id = 1) while dispatching id = 2; must NOT loop infinitely!
    if dw_ref_data == 2 {
        st.remove_window_subclass(hwnd, dummy_leaf_subclass as *const () as usize, 1);
    }
    unsafe { st.def_subclass_proc(hwnd, u_msg, w_param, l_param) }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "system" fn self_removing_reentrant_subclass(
    hwnd: *mut c_void,
    u_msg: u32,
    w_param: usize,
    l_param: isize,
    _u_id_subclass: usize,
    dw_ref_data: usize,
) -> isize {
    SUBCLASS_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    let st = SUBCLASS_TEST_STATE.get().expect("state initialized");
    if dw_ref_data == 2 {
        st.remove_window_subclass(hwnd, dummy_leaf_subclass as *const () as usize, 1);
    }
    unsafe { st.def_subclass_proc(hwnd, u_msg, w_param, l_param) }
}

#[cfg(target_arch = "x86_64")]
unsafe extern "win64" fn dummy_leaf_subclass(
    _hwnd: *mut c_void,
    _u_msg: u32,
    _w_param: usize,
    _l_param: isize,
    _u_id_subclass: usize,
    _dw_ref_data: usize,
) -> isize {
    SUBCLASS_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    42
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "system" fn dummy_leaf_subclass(
    _hwnd: *mut c_void,
    _u_msg: u32,
    _w_param: usize,
    _l_param: isize,
    _u_id_subclass: usize,
    _dw_ref_data: usize,
) -> isize {
    SUBCLASS_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    42
}

#[cfg(target_arch = "x86_64")]
unsafe extern "win64" fn ping_pong_subclass(
    hwnd: *mut c_void,
    u_msg: u32,
    w_param: usize,
    l_param: isize,
    _u_id_subclass: usize,
    other_hwnd: usize,
) -> isize {
    SUBCLASS_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    let st = SUBCLASS_TEST_STATE.get().expect("state initialized");
    // Re-enter DefSubclassProc on another HWND to exercise global depth cap on 1 MiB stack.
    let _ = unsafe { st.def_subclass_proc(other_hwnd as *mut c_void, u_msg, w_param, l_param) };
    unsafe { st.def_subclass_proc(hwnd, u_msg, w_param, l_param) }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "system" fn ping_pong_subclass(
    hwnd: *mut c_void,
    u_msg: u32,
    w_param: usize,
    l_param: isize,
    _u_id_subclass: usize,
    other_hwnd: usize,
) -> isize {
    SUBCLASS_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    let st = SUBCLASS_TEST_STATE.get().expect("state initialized");
    let _ = unsafe { st.def_subclass_proc(other_hwnd as *mut c_void, u_msg, w_param, l_param) };
    unsafe { st.def_subclass_proc(hwnd, u_msg, w_param, l_param) }
}

#[test]
fn user32_window_wm_copydata_subclass_reentrancy_and_clipboard_bounds() {
    run_on_1mib_stack("entry901-user32-reentrancy", || {
        let rec = make_recorder();
        let win = WindowRuntime::new();
        let hwnd = win
            .create_window_ex(true, CreateWindowDesc::default(), &rec)
            .expect("create window");

        // 1. WM_COPYDATA must be rejected by async post_message (sync SendMessage only).
        assert!(!win.post_message(hwnd, WM_COPYDATA, 0, 0x1234_5678));

        // 2. WndProcDispatchGuard depth tracking and MAX_WNDPROC_DISPATCH_DEPTH helper.
        assert!(!is_in_wndproc_dispatch());
        {
            let mut guards = Vec::new();
            for _ in 0..MAX_WNDPROC_DISPATCH_DEPTH {
                guards.push(WndProcDispatchGuard::enter());
            }
            assert!(is_in_wndproc_dispatch());
            assert_eq!(wndproc_dispatch_depth(), MAX_WNDPROC_DISPATCH_DEPTH);
            assert!(is_wndproc_depth_exceeded());
        }
        assert_eq!(wndproc_dispatch_depth(), 0);

        // 3. Subclass cap per HWND (64), mutation during dispatch (no infinite self-recursion),
        //    and ping-pong re-entrancy cap (64) on a 1 MiB stack.
        let st = SUBCLASS_TEST_STATE.get_or_init(ComctlComdlgImmState::new);
        st.reset();
        let h_cap = 0x1001usize as *mut c_void;
        let leaf_pfn = dummy_leaf_subclass as *const () as usize;
        for id in 0..64usize {
            assert_eq!(st.set_window_subclass(h_cap, leaf_pfn, id, id), 1);
        }
        // 65th subclass on the same HWND must be rejected cleanly.
        assert_eq!(st.set_window_subclass(h_cap, leaf_pfn, 64, 64), 0);
        // Non-canonical output pointer rejected cleanly.
        unsafe {
            assert_eq!(
                st.get_window_subclass(
                    h_cap,
                    leaf_pfn,
                    0,
                    0xDEAD_BEEF_DEAD_BEEFu64 as usize as *mut usize
                ),
                0
            );
        }

        // Mutation during dispatch: removing earlier subclass (id=1) inside id=2 must terminate!
        let h_mut = 0x2002usize as *mut c_void;
        SUBCLASS_CALL_COUNTER.store(0, Ordering::Relaxed);
        assert_eq!(st.set_window_subclass(h_mut, leaf_pfn, 1, 1), 1);
        assert_eq!(
            st.set_window_subclass(
                h_mut,
                self_removing_reentrant_subclass as *const () as usize,
                2,
                2
            ),
            1
        );
        let ret = unsafe { st.def_subclass_proc(h_mut, 0x0400, 0, 0) };
        assert_eq!(ret, 0);
        assert_eq!(SUBCLASS_CALL_COUNTER.load(Ordering::Relaxed), 1);

        // Ping-pong re-entrancy between two HWNDs terminates cleanly via frame tracking.
        let h_a = 0x3003usize as *mut c_void;
        let h_b = 0x3004usize as *mut c_void;
        SUBCLASS_CALL_COUNTER.store(0, Ordering::Relaxed);
        let pp_pfn = ping_pong_subclass as *const () as usize;
        assert_eq!(st.set_window_subclass(h_a, pp_pfn, 1, h_b as usize), 1);
        assert_eq!(st.set_window_subclass(h_b, pp_pfn, 1, h_a as usize), 1);
        let _ = unsafe { st.def_subclass_proc(h_a, 0x0401, 0, 0) };
        assert_eq!(SUBCLASS_CALL_COUNTER.load(Ordering::Relaxed), 2);

        // Deep 100-HWND re-entrant chain must stop at MAX_SUBCLASS_DISPATCH_DEPTH (64)
        // without overflowing the 1 MiB stack.
        SUBCLASS_CALL_COUNTER.store(0, Ordering::Relaxed);
        for i in 0..100usize {
            let cur = (0x4000 + i) as *mut c_void;
            let next = 0x4000 + i + 1;
            assert_eq!(st.set_window_subclass(cur, pp_pfn, 1, next), 1);
        }
        let _ = unsafe { st.def_subclass_proc(0x4000usize as *mut c_void, 0x0402, 0, 0) };
        assert_eq!(SUBCLASS_CALL_COUNTER.load(Ordering::Relaxed), 64);

        // 4. Clipboard bounds: non-canonical pointers, max 256 formats, max 1024 listeners.
        let cb = GodotBatch3State::new();
        assert_eq!(cb.open_clipboard(h_a), 1);
        unsafe {
            assert!(cb
                .set_clipboard_data(1, 0xDEAD_BEEF_DEAD_BEEFu64 as usize as *mut c_void)
                .is_null());
            assert!(cb
                .set_clipboard_data(1, usize::MAX as *mut c_void)
                .is_null());
        }
        // Fill 256 delayed-render formats; 257th must be rejected cleanly.
        for fmt in 1..=256u32 {
            unsafe {
                let _ = cb.set_clipboard_data(fmt, ptr::null_mut());
            }
        }
        assert!(cb.clipboard_has_format(256));
        unsafe {
            let _ = cb.set_clipboard_data(257, ptr::null_mut());
        }
        assert!(!cb.clipboard_has_format(257));
        assert_eq!(cb.close_clipboard(), 1);

        for i in 1..=1024usize {
            assert_eq!(
                cb.add_clipboard_format_listener((0x5000 + i) as *mut c_void),
                1
            );
        }
        assert_eq!(
            cb.add_clipboard_format_listener(0x9000usize as *mut c_void),
            0
        );
    });
}

#[test]
fn fuzz_registry_and_multi_sz_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry901-hle-reg-fuzz", || {
        let mut rng = XorShift64(0xE901_5245_4733_0005);
        let reg = Advapi32State::new();
        let (root_h, _) = reg
            .reg_create_key(HKEY_CURRENT_USER, "Software\\Fuzz901", true, None)
            .expect("create fuzz root");

        let types = [
            0u32,
            REG_SZ,
            2,
            REG_BINARY,
            REG_DWORD,
            REG_MULTI_SZ,
            11,
            999,
        ];
        for case in 0..1_000usize {
            let ty = types[rng.next_usize(types.len())];
            let wide = (rng.next_u32() & 1) != 0;
            let len = rng.next_usize(96);
            let mut data = vec![0u8; len];
            for b in &mut data {
                *b = rng.next_u32() as u8;
            }
            let encoded = encode_wide_bytes(&data, wide, ty);
            let val = RegistryValue {
                name: format!("v{}", case % 32),
                reg_type: ty,
                data: encoded,
            };
            let decoded_w = decode_value_bytes(&val, true);
            let decoded_a = decode_value_bytes(&val, false);
            if ty == REG_MULTI_SZ {
                assert!(decoded_w.len() >= 4 && decoded_w.ends_with(&[0, 0, 0, 0]));
                assert!(decoded_a.len() >= 2 && decoded_a.ends_with(&[0, 0]));
            }

            let vname = format!("k{}", case % 16);
            let _ = reg.reg_set_value(root_h, Some(&vname), ty, &data, wide, None);
            let _ = reg.reg_query_value(root_h, Some(&vname), !wide, None);

            if case % 25 == 0 {
                let depth = rng.next_usize(80) + 1;
                let sub = vec!["s"; depth].join("\\");
                let res = reg.reg_create_key(root_h, &sub, wide, None);
                if depth + 2 > 64 {
                    assert_eq!(res, Err(ERROR_INVALID_PARAMETER));
                } else if let Ok((h, _)) = res {
                    let _ = reg.reg_close_key(h, None);
                }
            }
        }
        let _ = reg.reg_close_key(root_h, None);
    });
}

#[test]
fn fuzz_user32_window_subclass_clipboard_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry901-hle-user32-fuzz", || {
        let mut rng = XorShift64(0xE901_5533_3246_0006);
        let rec = make_recorder();
        let win = WindowRuntime::new();
        let cb = GodotBatch3State::new();
        let mut hwnds = Vec::new();

        for case in 0..1_000usize {
            match rng.next_usize(6) {
                0 => {
                    if hwnds.len() < 16 {
                        let desc = CreateWindowDesc {
                            class_name: "C".repeat(rng.next_usize(300)),
                            title: "T".repeat(rng.next_usize(300)),
                            width: (rng.next_u32() as i32) % 32_768,
                            height: (rng.next_u32() as i32) % 32_768,
                            ..CreateWindowDesc::default()
                        };
                        if let Ok(h) = win.create_window_ex((case & 1) == 0, desc, &rec) {
                            hwnds.push(h);
                        }
                    }
                }
                1 => {
                    if let Some(&h) = hwnds.get(rng.next_usize(hwnds.len().max(1))) {
                        let msg = if (case % 7) == 0 {
                            WM_COPYDATA
                        } else {
                            0x0400 + (rng.next_u32() % 16)
                        };
                        let ok = win.post_message(h, msg, rng.next_u64(), rng.next_u64());
                        if msg == WM_COPYDATA {
                            assert!(!ok);
                        }
                    }
                }
                2 => {
                    let h = hwnds
                        .get(rng.next_usize(hwnds.len().max(1)))
                        .copied()
                        .unwrap_or(0);
                    let _ = win.peek_message_a(h, 0, 0, PM_REMOVE, &rec);
                }
                3 => {
                    if let Some(&h) = hwnds.get(rng.next_usize(hwnds.len().max(1))) {
                        let _ = win.resize_window(
                            h,
                            rng.next_u32() % 32_000,
                            rng.next_u32() % 32_000,
                            &rec,
                        );
                    }
                }
                4 => {
                    let _ = cb.open_clipboard((0x1000 + (case % 4)) as *mut c_void);
                    let mut text = format!("clip-{case}\0").into_bytes();
                    unsafe {
                        let _ = cb.set_clipboard_data(1, text.as_mut_ptr().cast());
                    }
                    let _ = cb.get_clipboard_data(13); // synthesized CF_UNICODETEXT
                    let _ = cb.close_clipboard();
                }
                _ => {
                    if hwnds.len() > 8 {
                        let h = hwnds.pop().unwrap();
                        let _ = win.destroy_window(h, &rec);
                    }
                }
            }
        }
    });
}
