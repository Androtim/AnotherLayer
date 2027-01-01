use super::*;
use crate::linux_abi::{
    clear_guest_veh_handlers, guard_faults_emulated, is_guard_page_armed, register_guard_pages,
    register_guest_veh, unregister_guard_pages, unregister_guest_veh, GuestSignalBridge,
    LinuxVmMapping, LinuxVmProt, Win64ExceptionPointers,
};
use crate::mapper::ExecutableThunkArena;
use al_hle::win64_os_ext::xinput_ext::XINPUT_STATE as RawXInputState;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

static LAST_VEH_CODE: AtomicU32 = AtomicU32::new(0);
static LAST_VEH_ADDR: AtomicU64 = AtomicU64::new(0);
static GUARD_TEST_TARGET: AtomicU64 = AtomicU64::new(0);

unsafe extern "win64" fn test_page_guard_veh(ptrs: *mut Win64ExceptionPointers) -> i32 {
    if ptrs.is_null() {
        return 0;
    }
    let rec = &*(*ptrs).exception_record;
    if rec.exception_code == 0x8000_0001 && rec.number_parameters >= 2 {
        let addr = rec.exception_information[1];
        let target = GUARD_TEST_TARGET.load(Ordering::Acquire);
        if target != 0 && addr >= target && addr < target + PAGE_SIZE as u64 {
            LAST_VEH_CODE.store(rec.exception_code, Ordering::Release);
            LAST_VEH_ADDR.store(addr, Ordering::Release);
            return -1; // EXCEPTION_CONTINUE_EXECUTION
        }
    }
    0 // EXCEPTION_CONTINUE_SEARCH
}

unsafe extern "win64" fn test_av_patch_rip_and_rax_veh(ptrs: *mut Win64ExceptionPointers) -> i32 {
    if ptrs.is_null() {
        return 0;
    }
    let rec = &*(*ptrs).exception_record;
    let ctx = &mut *(*ptrs).context_record;
    if rec.exception_code == 0xC000_0005 {
        LAST_VEH_CODE.store(rec.exception_code, Ordering::Release);
        LAST_VEH_ADDR.store(rec.exception_information[1], Ordering::Release);
        // Patch RAX = 0xCAFE_BEEF_1234_5678 and advance RIP past 2-byte `mov eax, [rax]` (`8B 00`).
        let rip = u64::from_le_bytes(ctx.raw[0xF8..0x100].try_into().unwrap());
        ctx.raw[0x78..0x80].copy_from_slice(&0xCAFE_BEEF_1234_5678u64.to_le_bytes());
        ctx.raw[0xF8..0x100].copy_from_slice(&(rip + 2).to_le_bytes());
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    if rec.exception_code == 0xC000_001D {
        LAST_VEH_CODE.store(rec.exception_code, Ordering::Release);
        // Advance RIP past 2-byte `ud2` (`0F 0B`) and patch RAX = 0x5566_7788.
        let rip = u64::from_le_bytes(ctx.raw[0xF8..0x100].try_into().unwrap());
        ctx.raw[0x78..0x80].copy_from_slice(&0x0000_0000_5566_7788u64.to_le_bytes());
        ctx.raw[0xF8..0x100].copy_from_slice(&(rip + 2).to_le_bytes());
        return -1;
    }
    0
}

#[test]
fn page_guard_oneshot_fault_triggers_veh_unprotects_and_resumes() {
    let _lock = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _sig = GuestSignalBridge::install().expect("install signal bridge");
    clear_guest_veh_handlers();
    LAST_VEH_CODE.store(0, Ordering::Release);
    LAST_VEH_ADDR.store(0, Ordering::Release);

    let mut map =
        LinuxVmMapping::map_with_prot_aligned(None, PAGE_SIZE, 65_536, LinuxVmProt::ReadWrite)
            .expect("64KiB aligned mapping");
    assert_eq!(map.base_addr() % 65_536, 0);
    map.as_mut_slice()[..8].copy_from_slice(&0xDEAD_C0DE_1122_3344u64.to_le_bytes());
    GUARD_TEST_TARGET.store(map.base_addr(), Ordering::Release);

    let vh = register_guest_veh(1, test_page_guard_veh as *const () as usize);
    assert_ne!(vh, 0);

    let before = guard_faults_emulated();
    register_guard_pages(map.base_addr(), PAGE_SIZE, LinuxVmProt::ReadWrite)
        .expect("arm PAGE_GUARD");
    assert!(is_guard_page_armed(map.base_addr()));

    // First read faults -> STATUS_GUARD_PAGE_VIOLATION (0x80000001) -> one-shot unprotect -> resumes!
    let val = unsafe { (map.base_addr() as usize as *const u64).read_volatile() };
    assert_eq!(val, 0xDEAD_C0DE_1122_3344);
    assert_eq!(LAST_VEH_CODE.load(Ordering::Acquire), 0x8000_0001);
    assert_eq!(LAST_VEH_ADDR.load(Ordering::Acquire), map.base_addr());
    assert!(!is_guard_page_armed(map.base_addr()));
    assert!(guard_faults_emulated() > before);

    // Second read must NOT fault (one-shot cleared).
    LAST_VEH_CODE.store(0, Ordering::Release);
    let val2 = unsafe { (map.base_addr() as usize as *const u64).read_volatile() };
    assert_eq!(val2, 0xDEAD_C0DE_1122_3344);
    assert_eq!(LAST_VEH_CODE.load(Ordering::Acquire), 0);

    assert_eq!(unregister_guest_veh(vh), 1);
    unregister_guard_pages(map.base_addr(), PAGE_SIZE);
    GUARD_TEST_TARGET.store(0, Ordering::Release);
}

#[test]
fn intentional_access_violation_and_sigill_patch_rip_and_resume_via_veh() {
    let _lock = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _sig = GuestSignalBridge::install().expect("install signal bridge");
    clear_guest_veh_handlers();
    LAST_VEH_CODE.store(0, Ordering::Release);
    LAST_VEH_ADDR.store(0, Ordering::Release);

    let vh = register_guest_veh(1, test_av_patch_rip_and_rax_veh as *const () as usize);
    assert_ne!(vh, 0);

    // Test 1: xor rax, rax; mov eax, [rax] (2 bytes: 8B 00); ret
    // VEH sees EXCEPTION_ACCESS_VIOLATION (0xC0000005), patches RAX + RIP += 2 -> returns patched RAX!
    let mut av_arena = ExecutableThunkArena::new(64).expect("thunk arena");
    let av_entry = av_arena
        .emit_stub(&[0x48, 0x31, 0xC0, 0x8B, 0x00, 0xC3])
        .expect("emit AV stub");
    av_arena.finalize_rx().expect("finalize RX");
    let av_fn: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(av_entry as usize) };
    let res = av_fn();
    assert_eq!(LAST_VEH_CODE.load(Ordering::Acquire), 0xC000_0005);
    assert_eq!(LAST_VEH_ADDR.load(Ordering::Acquire), 0);
    assert_eq!(res, 0xCAFE_BEEF_1234_5678);

    // Test 2: ud2 (2 bytes: 0F 0B); ret -> SIGILL -> EXCEPTION_ILLEGAL_INSTRUCTION (0xC000001D)
    LAST_VEH_CODE.store(0, Ordering::Release);
    let mut ill_arena = ExecutableThunkArena::new(64).expect("ill arena");
    let ill_entry = ill_arena
        .emit_stub(&[0x0F, 0x0B, 0xC3])
        .expect("emit ud2 stub");
    ill_arena.finalize_rx().expect("finalize RX");
    let ill_fn: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(ill_entry as usize) };
    let ill_res = ill_fn();
    assert_eq!(LAST_VEH_CODE.load(Ordering::Acquire), 0xC000_001D);
    assert_eq!(ill_res, 0x0000_0000_5566_7788);

    assert_eq!(unregister_guest_veh(vh), 1);
}

#[test]
fn case_insensitive_linux_path_resolves_mixed_case_and_keeps_parent_dir_strict() {
    let dir = std::env::temp_dir().join(format!(
        "al_case_probe_{}_{}",
        std::process::id(),
        super::resolve_case_insensitive_linux_path(PathBuf::from("/"))
            .to_string_lossy()
            .len()
    ));
    let sub = dir.join("SubDir");
    fs::create_dir_all(&sub).expect("create temp subdir");
    let file = sub.join("LayerScene.Pak");
    fs::write(&file, b"ok").expect("write probe file");

    let upper = PathBuf::from(file.to_string_lossy().to_ascii_uppercase());
    let resolved = super::resolve_case_insensitive_linux_path(upper);
    assert_eq!(fs::read(&resolved).expect("read resolved"), b"ok");

    let trav = dir
        .join("NO_SUCH_DIR")
        .join("..")
        .join("SubDir")
        .join("LayerScene.Pak");
    assert_eq!(
        super::resolve_case_insensitive_linux_path(trav.clone()),
        trav
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn slist_push_pop_flush_and_depth_follow_win64_header_layout() {
    #[repr(C, align(16))]
    struct AlignedHead([u64; 2]);
    #[repr(C, align(16))]
    struct AlignedNode([u64; 2]);

    let mut head = AlignedHead([u64::MAX, u64::MAX]);
    let mut n1 = AlignedNode([0, 0x1111]);
    let mut n2 = AlignedNode([0, 0x2222]);
    let mut n3 = AlignedNode([0, 0x3333]);

    unsafe {
        hle_initialize_slist_head(&raw mut head.0);
        assert_eq!(hle_query_depth_slist(&raw const head.0), 0);
        assert!(hle_interlocked_pop_entry_slist(&raw mut head.0).is_null());

        let prev1 = hle_interlocked_push_entry_slist(&raw mut head.0, n1.0.as_mut_ptr());
        assert!(prev1.is_null());
        assert_eq!(hle_query_depth_slist(&raw const head.0), 1);

        let prev2 = hle_interlocked_push_entry_slist(&raw mut head.0, n2.0.as_mut_ptr());
        assert_eq!(prev2, n1.0.as_mut_ptr());
        assert_eq!(hle_query_depth_slist(&raw const head.0), 2);

        let prev3 = hle_interlocked_push_entry_slist(&raw mut head.0, n3.0.as_mut_ptr());
        assert_eq!(prev3, n2.0.as_mut_ptr());
        assert_eq!(hle_query_depth_slist(&raw const head.0), 3);
        assert_eq!(head.0[0] & 0xFFFF, 3);
        assert_eq!(head.0[0] >> 16, 3);
        assert_eq!(head.0[1] as usize, n3.0.as_mut_ptr() as usize);

        assert_eq!(
            hle_interlocked_pop_entry_slist(&raw mut head.0),
            n3.0.as_mut_ptr()
        );
        assert_eq!(hle_query_depth_slist(&raw const head.0), 2);
        assert_eq!(
            hle_interlocked_pop_entry_slist(&raw mut head.0),
            n2.0.as_mut_ptr()
        );
        assert_eq!(
            hle_interlocked_pop_entry_slist(&raw mut head.0),
            n1.0.as_mut_ptr()
        );
        assert_eq!(hle_query_depth_slist(&raw const head.0), 0);
        assert!(hle_interlocked_pop_entry_slist(&raw mut head.0).is_null());

        // Flush returns entire chain LIFO-linked and resets depth to 0.
        let _ = hle_interlocked_push_entry_slist(&raw mut head.0, n1.0.as_mut_ptr());
        let _ = hle_interlocked_push_entry_slist(&raw mut head.0, n2.0.as_mut_ptr());
        let flushed = hle_interlocked_flush_slist(&raw mut head.0);
        assert_eq!(flushed, n2.0.as_mut_ptr());
        assert_eq!(n2.0[0] as usize, n1.0.as_mut_ptr() as usize);
        assert_eq!(n1.0[0], 0);
        assert_eq!(hle_query_depth_slist(&raw const head.0), 0);
        assert!(hle_interlocked_pop_entry_slist(&raw mut head.0).is_null());
    }
}

#[test]
fn lstrlen_w_and_a_measure_null_terminated_lengths() {
    let wide_empty = [0u16];
    let wide_bmp = [b'A' as u16, 0x00E9, 0x2605, b'Z' as u16, 0u16];
    let ansi_empty = [0u8];
    let ansi_str = b"WS2_32.dll\0";
    unsafe {
        assert_eq!(hle_lstrlen_w(std::ptr::null()), 0);
        assert_eq!(hle_lstrlen_w(wide_empty.as_ptr()), 0);
        assert_eq!(hle_lstrlen_w(wide_bmp.as_ptr()), 4);
        assert_eq!(hle_lstrlen_a(std::ptr::null()), 0);
        assert_eq!(hle_lstrlen_a(ansi_empty.as_ptr()), 0);
        assert_eq!(hle_lstrlen_a(ansi_str.as_ptr()), 10);
    }
}

#[test]
fn ucrt_math_and_vcruntime_abi_thunks_preserve_win64_float_registers_and_tls_state() {
    unsafe {
        let f_tanhf: unsafe extern "win64" fn(f32) -> f32 = hle_crt_tanhf;
        let f_tanh: unsafe extern "win64" fn(f64) -> f64 = hle_crt_tanh;
        let f_log2: unsafe extern "win64" fn(f64) -> f64 = hle_crt_log2;
        let f_log2f: unsafe extern "win64" fn(f32) -> f32 = hle_crt_log2f;
        let f_log10: unsafe extern "win64" fn(f64) -> f64 = hle_crt_log10;
        let f_log10f: unsafe extern "win64" fn(f32) -> f32 = hle_crt_log10f;
        let f_fmod: unsafe extern "win64" fn(f64, f64) -> f64 = hle_crt_fmod;
        let f_fmodf: unsafe extern "win64" fn(f32, f32) -> f32 = hle_crt_fmodf;
        let f_round: unsafe extern "win64" fn(f64) -> f64 = hle_crt_round;
        let f_roundf: unsafe extern "win64" fn(f32) -> f32 = hle_crt_roundf;
        let f_trunc: unsafe extern "win64" fn(f64) -> f64 = hle_crt_trunc;
        let f_truncf: unsafe extern "win64" fn(f32) -> f32 = hle_crt_truncf;
        let f_exp2: unsafe extern "win64" fn(f64) -> f64 = hle_crt_exp2;
        let f_exp2f: unsafe extern "win64" fn(f32) -> f32 = hle_crt_exp2f;
        let f_cbrt: unsafe extern "win64" fn(f64) -> f64 = hle_crt_cbrt;
        let f_cbrtf: unsafe extern "win64" fn(f32) -> f32 = hle_crt_cbrtf;
        let f_hypot: unsafe extern "win64" fn(f64, f64) -> f64 = hle_crt_hypot;
        let f_hypotf: unsafe extern "win64" fn(f32, f32) -> f32 = hle_crt_hypotf;

        assert!((f_tanhf(0.75) - 0.75_f32.tanh()).abs() < 1e-6);
        assert!((f_tanh(0.75) - 0.75_f64.tanh()).abs() < 1e-12);
        assert!((f_log2(8.0) - 3.0).abs() < 1e-12);
        assert!((f_log2f(32.0) - 5.0).abs() < 1e-6);
        assert!((f_log10(1000.0) - 3.0).abs() < 1e-12);
        assert!((f_log10f(100.0) - 2.0).abs() < 1e-6);
        assert!((f_fmod(7.5, 2.25) - 0.75).abs() < 1e-12);
        assert!((f_fmodf(-7.5, 2.25) - (-0.75)).abs() < 1e-6);
        assert_eq!(f_round(2.5), 3.0);
        assert_eq!(f_roundf(-2.5), -3.0);
        assert_eq!(f_trunc(-3.9), -3.0);
        assert_eq!(f_truncf(3.9), 3.0);
        assert!((f_exp2(5.0) - 32.0).abs() < 1e-12);
        assert!((f_exp2f(-2.0) - 0.25).abs() < 1e-6);
        assert!((f_cbrt(27.0) - 3.0).abs() < 1e-12);
        assert!((f_cbrtf(-8.0) - (-2.0)).abs() < 1e-6);
        assert!((f_hypot(3.0, 4.0) - 5.0).abs() < 1e-12);
        assert!((f_hypotf(5.0, 12.0) - 13.0).abs() < 1e-6);

        // _configthreadlocale transitions and invalid input validation.
        let initial = hle_crt_configthreadlocale(0);
        assert_eq!(initial, 2);
        assert_eq!(hle_crt_configthreadlocale(1), 2);
        assert_eq!(hle_crt_configthreadlocale(0), 1);
        assert_eq!(hle_crt_configthreadlocale(99), -1);
        assert_eq!(hle_crt_configthreadlocale(2), 1);

        // VCRUNTIME140 exception TLS slots and handler return value.
        let cur_exc = hle_vcrt_current_exception();
        let cur_ctx = hle_vcrt_current_exception_context();
        assert!(!cur_exc.is_null() && !cur_ctx.is_null());
        assert_ne!(cur_exc, cur_ctx);
        *cur_exc = 0x1111_2222usize as *mut std::ffi::c_void;
        *cur_ctx = 0x3333_4444usize as *mut std::ffi::c_void;
        assert_eq!(*hle_vcrt_current_exception() as usize, 0x1111_2222);
        assert_eq!(*hle_vcrt_current_exception_context() as usize, 0x3333_4444);
        *cur_exc = std::ptr::null_mut();
        *cur_ctx = std::ptr::null_mut();
        assert_eq!(
            hle_vcrt_cxx_frame_handler(
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            1
        );
    }
}

#[test]
fn wayland_pointer_lock_reuses_storage_and_replaces_window_ids() {
    let (mut env, _arena) = xinput_catalog_fixture(AudioInputComBridge::new);
    Arc::get_mut(&mut env).unwrap().pointer_lock = Some(Mutex::default());
    let snapshot = || env.pointer_lock.as_ref().unwrap().lock().unwrap();
    *env.tracked_hwnds.lock().unwrap() = vec![1, 2];
    env.sync_pointer_lock();
    let storage = snapshot().as_ptr();
    for ids in [&[1, 2][..], &[3], &[]] {
        *env.tracked_hwnds.lock().unwrap() = ids.to_vec();
        env.sync_pointer_lock();
        let current = snapshot();
        assert_eq!(current.as_ptr(), storage);
        assert_eq!(current.as_slice(), ids);
    }
}

#[test]
fn wayland_camera_requires_one_exact_visible_window_rectangle() {
    let full = [-400, 20, 240, 380];
    let rect = |h| (h == 2).then_some(full);
    let candidate = |count, clip| camera_window(&[1, 2], (count, clip), rect);
    assert_eq!(candidate(-1, Some(full)), Some(2));
    assert_eq!(candidate(0, Some(full)), None);
    assert_eq!(candidate(-1, None), None);
    assert_eq!(candidate(-1, Some([0, 0, 640, 360])), None);
    assert_eq!(candidate(-1, Some([-400, 20, 239, 380])), None);
    assert_eq!(
        camera_window(&[1, 2], (-1, Some(full)), |_| Some(full)),
        None
    );
    assert_eq!(
        camera_window(&[1], (-1, Some([1; 4])), |_| Some([1; 4])),
        None
    );
}

#[test]
fn wayland_wheel_messages_use_screen_coordinates_and_motion_stays_local() {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "wheel-coordinates",
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let windows = Arc::new(WindowRuntime::new());
    let geometry = al_hle::win64_os_ext::godot_batch3::GodotBatch3State::new();
    geometry.attach_windows(Arc::clone(&windows));
    let hwnd = windows
        .create_window_ex(
            true,
            CreateWindowDesc {
                x: 120,
                y: 80,
                width: 800,
                height: 600,
                ..CreateWindowDesc::default()
            },
            &recorder,
        )
        .expect("create window");
    let read_point = |message| {
        post_virtual_mouse_message(&windows, &geometry, hwnd, message, 120 << 16, (111, 222));
        let msg = windows
            .peek_message_a(hwnd, message, message, PM_REMOVE, &recorder)
            .expect("posted mouse message");
        assert_eq!(msg.wparam, 120 << 16);
        [
            i32::from(msg.lparam as i16),
            i32::from((msg.lparam >> 16) as i16),
        ]
    };
    for message in [WM_MOUSEHWHEEL, WM_MOUSEWHEEL] {
        let mut point = read_point(message);
        assert_eq!(point, [231, 302]);
        // SAFETY: point is writable for the duration of ScreenToClient.
        assert_eq!(
            unsafe { geometry.screen_to_client(hwnd as *mut c_void, &mut point) },
            1
        );
        assert_eq!(point, [111, 222]);
    }
    geometry.note_window_pos(hwnd, -500, -250, 800, 600, 0);
    assert_eq!(read_point(WM_MOUSEHWHEEL), [-389, -28]);
    assert_eq!(read_point(0x0200), [111, 222]); // WM_MOUSEMOVE
}

#[test]
fn win32_crt_window_and_setjmp_shims_work_correctly() {
    unsafe {
        let mut rect = [0i32, 0, 1280, 720];
        assert_eq!(hle_adjust_window_rect(&mut rect, 0x00CF_0000, 0), 1);
        assert_eq!(hle_adjust_window_rect(std::ptr::null_mut(), 0, 0), 0);

        assert_eq!(hle_crt_lc_codepage_func(), 0);
        assert_eq!(hle_crt_mb_cur_max_func(), 1);
        assert_eq!(hle_crt_ismbblead(b'A' as u32), 0);
        let msg = read_cstr(hle_crt_strerror(22)).expect("strerror(22)");
        assert!(msg.contains("Invalid argument"));

        let s = b"hello world\0";
        assert_eq!(
            hle_crt_memchr(s.as_ptr(), b'w' as i32, 11) as usize - s.as_ptr() as usize,
            6
        );
        assert_eq!(
            hle_crt_strchr(s.as_ptr(), b'o' as i32) as usize - s.as_ptr() as usize,
            4
        );
        assert!(hle_crt_strdup(std::ptr::null()).is_null());
        assert_eq!(
            hle_crt_strcmp(s.as_ptr(), c"hello world".as_ptr().cast::<u8>()),
            0
        );

        let wide_path: Vec<u16> = "T:\\assets\\shaders_VSMain.cso\0".encode_utf16().collect();
        let slash = hle_crt_wcsrchr(wide_path.as_ptr(), b'\\' as u16);
        assert!(!slash.is_null());
        assert_eq!(slash as usize - wide_path.as_ptr() as usize, 9 * 2);

        let wa: Vec<u16> = "ShaderModel\0".encode_utf16().collect();
        let wb: Vec<u16> = "shadermodel\0".encode_utf16().collect();
        assert_eq!(hle_crt_wcsnicmp(wa.as_ptr(), wb.as_ptr(), 11), 0);

        let num = b"  -0x2a_tail\0";
        let mut endp = std::ptr::null();
        let parsed = hle_crt_strtoul(num.as_ptr(), &mut endp, 0);
        assert_eq!(parsed, (-42i32) as u32);
        assert_eq!(*endp, b'_');

        let fmt = b"val=%d str=%s\0";
        let arg_str = b"ok\0";
        let ap = [49u64, arg_str.as_ptr() as usize as u64];
        let mut buf = [0u8; 32];
        assert_eq!(hle_crt_vscprintf(fmt.as_ptr(), ap.as_ptr()), 13);
        let n = hle_crt_vsnprintf(buf.as_mut_ptr(), buf.len(), fmt.as_ptr(), ap.as_ptr());
        assert_eq!(n, 13);
        assert_eq!(read_cstr(buf.as_ptr()).as_deref(), Some("val=49 str=ok"));

        #[cfg(target_arch = "x86_64")]
        {
            let mut jmp_buf = [0u8; 256];
            let mut visited = 0i32;
            let r = hle_crt_setjmp(jmp_buf.as_mut_ptr(), std::ptr::null_mut());
            if r == 0 {
                std::ptr::write_volatile(&mut visited, 1);
                hle_crt_longjmp(jmp_buf.as_ptr(), 99);
            } else {
                assert_eq!(r, 99);
                assert_eq!(std::ptr::read_volatile(&visited), 1);
            }
        }
    }
}

#[test]
fn vcruntime_cxx_throw_exception_sets_tls_pointer_and_exits_via_guest_guard() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _lock = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    unsafe {
        *hle_vcrt_current_exception() = std::ptr::null_mut();
        let outcome = crate::linux_abi::call_win64_with_exit_guard(
            hle_vcrt_cxx_throw_exception as *const () as usize as u64,
            0x1234_5678,
        );
        assert_eq!(
            outcome,
            crate::linux_abi::GuestCallOutcome::ExitedViaJump(0xE06D_7363)
        );
        assert_eq!(*hle_vcrt_current_exception() as usize, 0x1234_5678);
        *hle_vcrt_current_exception() = std::ptr::null_mut();
    }
}

#[test]
fn dxgi_declare_adapter_removal_support_and_vswprintf_s_work() {
    unsafe {
        assert_eq!(hle_dxgi_declare_adapter_removal_support(), 0);
        assert_ne!(hle_crt_wassert as *const () as usize, 0);

        let fmt: Vec<u16> = "f=%d s=%s\0".encode_utf16().collect();
        let msg = b"al50\0";
        let ap = [50u64, msg.as_ptr() as usize as u64];
        let mut out = [0u16; 32];
        let written = hle_crt_vswprintf_s(out.as_mut_ptr(), out.len(), fmt.as_ptr(), ap.as_ptr());
        assert_eq!(written, 11);
        assert_eq!(read_wstr(out.as_ptr()).as_deref(), Some("f=50 s=al50"));

        let mut small = [0u16; 6];
        assert_eq!(
            hle_crt_vswprintf_s(small.as_mut_ptr(), small.len(), fmt.as_ptr(), ap.as_ptr()),
            -1
        );
        assert_eq!(small[5], 0);
    }
}

#[test]
fn processor_features_and_llp64_printf_formatting_match_win64_spec() {
    unsafe {
        set_last_error(42);
        assert_eq!(hle_is_processor_feature_present(6), 1); // PF_XMMI_INSTRUCTIONS_AVAILABLE (SSE)
        assert_eq!(hle_is_processor_feature_present(10), 1); // PF_XMMI64_INSTRUCTIONS_AVAILABLE (SSE2)
        assert_eq!(hle_is_processor_feature_present(12), 1); // PF_NX_ENABLED
        assert_eq!(hle_is_processor_feature_present(23), 1); // PF_FASTFAIL_AVAILABLE
        assert_eq!(hle_is_processor_feature_present(999), 0);
        assert_eq!(get_last_error(), 42);

        let args = [
            0xDEAD_BEEF_0000_002Au64,
            0xCAFE_BABE_0000_002Au64,
            0x0000_0001_0000_0005u64,
            0x0000_0001_0000_0005u64,
            0x0000_0001_0000_0005u64,
        ];
        let mut idx = 0usize;
        let formatted = format_crt_printf_with_reader("%ld %lx %lld %zu %I64x", || {
            let v = args.get(idx).copied();
            idx += 1;
            v
        });
        assert_eq!(formatted, "42 2a 4294967301 4294967301 100000005");
    }
}

#[test]
fn enum_display_settings_and_c_locale_crt_helpers_work() {
    assert_eq!(std::mem::size_of::<WinDevModeW>(), 220);
    unsafe {
        let mut dm: WinDevModeW = std::mem::zeroed();
        assert_eq!(
            hle_enum_display_settings_w(ptr::null(), u32::MAX, &mut dm),
            1
        );
        assert_eq!(dm.dm_size, 220);
        assert_eq!(dm.dm_pels_width, 1920);
        assert_eq!(dm.dm_pels_height, 1080);
        assert_eq!(dm.dm_display_frequency, 60);
        assert_eq!(hle_enum_display_settings_w(ptr::null(), 1, &mut dm), 0);

        assert_eq!(
            read_cstr(hle_crt_setlocale(0, c"C".as_ptr().cast())).as_deref(),
            Some("C")
        );
        assert_eq!(
            read_cstr(hle_crt_setlocale(0, ptr::null())).as_deref(),
            Some("C")
        );
        assert_eq!(hle_crt_towlower(u16::from(b'Z')), u16::from(b'z'));
        assert_eq!(hle_crt_towupper(u16::from(b'a')), u16::from(b'A'));
        assert_eq!(hle_crt_iswctype(u16::from(b'A'), 0x0001), 1); // _UPPER
        assert_eq!(hle_crt_iswctype(u16::from(b'7'), 0x0004), 1); // _DIGIT
        assert_eq!(hle_crt_iswctype(u16::from(b' '), 0x0008), 1); // _SPACE

        let mut dst = [0u8; 8];
        assert_eq!(
            hle_crt_strxfrm(dst.as_mut_ptr(), c"hello".as_ptr().cast(), dst.len()),
            5
        );
        assert_eq!(read_cstr(dst.as_ptr()).as_deref(), Some("hello"));

        let tm = CrtTm {
            tm_sec: 9,
            tm_min: 5,
            tm_hour: 14,
            tm_mday: 17,
            tm_mon: 11,
            tm_year: 126,
            tm_wday: 4,
            tm_yday: 350,
            tm_isdst: 0,
        };
        let mut ts = [0u8; 64];
        let n = hle_crt_strftime(
            ts.as_mut_ptr(),
            ts.len(),
            c"%Y-%m-%d %H:%M:%S".as_ptr().cast(),
            &tm,
        );
        assert_eq!(n, 19);
        assert_eq!(
            read_cstr(ts.as_ptr()).as_deref(),
            Some("2026-12-17 14:05:09")
        );

        let fmt_w: Vec<u16> = "%F %R\0".encode_utf16().collect();
        let mut ws = [0u16; 32];
        let wn = hle_crt_wcsftime(ws.as_mut_ptr(), ws.len(), fmt_w.as_ptr(), &tm);
        assert_eq!(wn, 16);
        assert_eq!(read_wstr(ws.as_ptr()).as_deref(), Some("2026-12-17 14:05"));
    }
}

#[test]
fn guest_path_normalization_sandbox_c_root_and_traversal_guards() {
    assert!(matches!(
        normalize_guest_path("D:\\proj", r"\\?\C:\Users\AnotherLayer\AppData\Roaming\Godot"),
        Ok(NormalizedGuestPath::Win32 { ref canonical, trailing_sep: false })
            if canonical == r"C:\Users\AnotherLayer\AppData\Roaming\Godot"
    ));
    assert!(matches!(
        normalize_guest_path(r"D:\proj\sub", r".\assets\..\data\cfg.json"),
        Ok(NormalizedGuestPath::Win32 { ref canonical, trailing_sep: false })
            if canonical == r"D:\proj\sub\data\cfg.json"
    ));
    assert!(matches!(
        normalize_guest_path(r"C:\base", r"C:rel\file.bin"),
        Ok(NormalizedGuestPath::Win32 { ref canonical, trailing_sep: false })
            if canonical == r"C:\base\rel\file.bin"
    ));
    assert!(matches!(
        normalize_guest_path(r"D:\", "/tmp/godot_proj"),
        Ok(NormalizedGuestPath::Posix(ref p)) if p == "/tmp/godot_proj"
    ));
    assert!(matches!(
        normalize_guest_path(r"D:\", r"\\?\\tmp\godot_proj\project.godot"),
        Ok(NormalizedGuestPath::Posix(ref p)) if p == "/tmp/godot_proj/project.godot"
    ));
    assert!(matches!(
        normalize_guest_path(r"D:\", "//?//tmp/godot_proj"),
        Ok(NormalizedGuestPath::Posix(ref p)) if p == "/tmp/godot_proj"
    ));
    assert!(matches!(
        normalize_guest_path(r"D:\", "//?/C:/Users/AnotherLayer/AppData/Roaming"),
        Ok(NormalizedGuestPath::Win32 { ref canonical, trailing_sep: false })
            if canonical == r"C:\Users\AnotherLayer\AppData\Roaming"
    ));
    assert!(matches!(
        normalize_guest_path("/tmp/godot_proj", r"\tmp\godot_proj"),
        Ok(NormalizedGuestPath::Posix(ref p)) if p == "/tmp/godot_proj"
    ));
    assert!(matches!(
        normalize_guest_path("/tmp/godot_proj", "project.godot"),
        Ok(NormalizedGuestPath::Posix(ref p)) if p == "/tmp/godot_proj/project.godot"
    ));
    for nul_path in [
        "NUL",
        "nul",
        "nul:",
        r"\\.\NUL",
        r"\\.\nul",
        r"\\.\nul:",
        r"\\?\NUL",
        r"\\?\nul:",
        r"\??\NUL",
        r"\??\nul:",
        "//./NUL",
        "//?/NUL",
    ] {
        assert!(
            matches!(
                normalize_guest_path(r"D:\", nul_path),
                Ok(NormalizedGuestPath::DeviceNull)
            ),
            "expected DeviceNull for {nul_path:?}"
        );
    }
    assert_eq!(strip_win32_device_prefix(r"\\.\CONOUT$"), "CONOUT$");
    assert_eq!(strip_win32_device_prefix(r"\\?\CONIN$"), "CONIN$");
    assert_eq!(strip_win32_device_prefix(r"\??\CON"), "CON");
    assert_eq!(strip_win32_device_prefix("//./CONOUT$"), "CONOUT$");
    assert_eq!(strip_win32_device_prefix("//?/CONIN$"), "CONIN$");
    assert!(normalize_guest_path(r"D:\", r"\\.\\etc\passwd").is_err());
    assert!(normalize_guest_path(r"D:\", r"\\.\UNC\server\share").is_err());
    assert!(normalize_guest_path(r"D:\", r"\\.\server\share").is_err());
    assert!(normalize_guest_path(r"D:\proj", r"..\..\etc\passwd").is_err());
    assert!(normalize_guest_path(r"T:\", r"T:\..\outside").is_err());
    assert!(normalize_guest_path(r"D:\", r"\\server\share\file").is_err());
    assert!(normalize_guest_path(r"D:\", "//server/share/file").is_err());
    assert!(normalize_guest_path(r"D:\", r"\\?\UNC\server\share").is_err());
    assert!(normalize_guest_path(r"D:\", "//?/UNC/server/share").is_err());
    assert!(normalize_guest_path(r"D:\", r"\\?\\\server\share").is_err());
    assert!(normalize_guest_path(r"D:\", "/tmp/../../etc/passwd").is_err());
    assert!(normalize_guest_path(r"D:\", r"\\?\\tmp\..\..\etc\passwd").is_err());

    let c_root = create_sandbox_c_root().expect("create sandbox C root");
    let vfs = VfsRouter::new(Arc::new(AtomicU64::new(0x7100_0000)));
    vfs.mount_root("C:\\", &c_root).expect("mount C:\\");
    let (_root, roaming_host) = vfs
        .resolve_guest_path(r"C:\Users\AnotherLayer\AppData\Roaming")
        .expect("resolve roaming dir");
    assert!(roaming_host.is_dir());
    let (_root_dir, root_host) = vfs.resolve_guest_path(r"C:\").expect("resolve C:\\");
    assert!(root_host.is_dir());
    assert!(vfs.resolve_guest_path(r"C:\Users\..\..\..\secret").is_err());
    let _ = fs::remove_dir_all(&c_root);
}

#[test]
fn sharded_heap_and_co_task_mem_alloc_free_stay_consistent() {
    let mut seen_shards = BTreeSet::new();
    for idx in 0..256usize {
        let synth_addr = 0x0000_7F00_0000_0000usize + idx * 0x1010;
        seen_shards.insert(heap_shard_index(synth_addr));
    }
    assert!(seen_shards.len() > 16);

    let sh_known: unsafe extern "win64" fn(*const u8, u32, *mut c_void, *mut *mut u16) -> i32 = unsafe {
        std::mem::transmute(
            al_hle::win64_os_ext::lookup_win64_os_export("shell32.dll", "SHGetKnownFolderPath")
                .expect("SHGetKnownFolderPath") as usize,
        )
    };
    // FOLDERID_RoamingAppData ({3EB685DB-65F9-4CF6-A03A-E3EF65729F3D})
    let folder_id_roaming: [u8; 16] = [
        0xDB, 0x85, 0xB6, 0x3E, 0xF9, 0x65, 0xF6, 0x4C, 0xA0, 0x3A, 0xE3, 0xEF, 0x65, 0x72, 0x9F,
        0x3D,
    ];
    unsafe {
        let mut wide_ptr: *mut u16 = ptr::null_mut();
        let hr = sh_known(
            folder_id_roaming.as_ptr(),
            0,
            ptr::null_mut(),
            &mut wide_ptr,
        );
        assert_eq!(hr, 0);
        assert!(!wide_ptr.is_null());
        assert!(al_hle::win64_os_ext::default_os_ext()
            .com
            .is_tracked_ptr(wide_ptr.cast()));
        let p2 = hle_ole_co_task_mem_realloc(wide_ptr.cast(), 512);
        assert!(!p2.is_null());
        assert!(al_hle::win64_os_ext::default_os_ext()
            .com
            .is_tracked_ptr(p2));
        hle_ole_co_task_mem_free(p2);
        assert!(!al_hle::win64_os_ext::default_os_ext()
            .com
            .is_tracked_ptr(p2));
    }
}

#[test]
fn seh_unwind_ex_thunks_catalog_lookup_capture_and_synthetic_frame() {
    use crate::seh_dispatch::{
        read_captured_context_snapshot, CScopeEntry, CScopeTable, CONTEXT_FULL,
        EXCEPTION_TARGET_UNWIND, EXCEPTION_UNWINDING, WIN64_CONTEXT_SIZE,
        WIN64_DISPATCHER_CONTEXT_SIZE, WIN64_EXCEPTION_RECORD_SIZE,
        WIN64_UNWIND_HISTORY_TABLE_SIZE,
    };
    use crate::seh_unwind::{
        UNW_FLAG_EHANDLER, UNW_FLAG_NHANDLER, UNW_FLAG_UHANDLER, UWOP_ALLOC_SMALL, UWOP_PUSH_NONVOL,
    };
    use al_loader::RuntimeFunction;

    // 1. Verify PRE_EMIT_HLE_CATALOG has 0 duplicates and includes all requested SEH symbols.
    let mut seen_catalog = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen_catalog.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let expected_seh_pairs = [
        ("kernel32.dll", "RtlCaptureContext"),
        ("kernel32.dll", "RtlUnwind"),
        ("kernel32.dll", "RtlUnwindEx"),
        ("kernel32.dll", "__C_specific_handler"),
        ("kernelbase.dll", "RtlCaptureContext"),
        ("kernelbase.dll", "RtlUnwind"),
        ("kernelbase.dll", "RtlUnwindEx"),
        ("kernelbase.dll", "__C_specific_handler"),
        ("ntdll.dll", "RtlCaptureContext"),
        ("ntdll.dll", "RtlUnwind"),
        ("ntdll.dll", "RtlUnwindEx"),
        ("ntdll.dll", "__C_specific_handler"),
        ("vcruntime140.dll", "__C_specific_handler"),
        ("msvcrt.dll", "__C_specific_handler"),
    ];
    for &(dll, sym) in &expected_seh_pairs {
        assert!(
            seen_catalog.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        let resolved = hle_target_addr_for_symbol(dll, sym)
            .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
        assert_ne!(
            resolved, hle_crt_ret_zero as *const () as usize as u64,
            "{dll}!{sym} must not still route to hle_crt_ret_zero"
        );
    }
    assert_eq!(
        hle_target_addr_for_symbol("ucrtbase.dll", "__C_specific_handler"),
        Some(hle_c_specific_handler as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("vcruntime140_1.dll", "__C_specific_handler"),
        Some(hle_c_specific_handler as *const () as usize as u64)
    );

    let f_capture: unsafe extern "win64" fn(*mut u8) = unsafe {
        std::mem::transmute(
            hle_target_addr_for_symbol("kernel32.dll", "RtlCaptureContext").unwrap() as usize,
        )
    };
    let f_unwind: unsafe extern "win64" fn(u64, u64, *mut u8, u64) = unsafe {
        std::mem::transmute(hle_target_addr_for_symbol("ntdll.dll", "RtlUnwind").unwrap() as usize)
    };
    let f_unwind_ex: unsafe extern "win64" fn(u64, u64, *mut u8, u64, *mut u8, *mut u8) = unsafe {
        std::mem::transmute(
            hle_target_addr_for_symbol("kernelbase.dll", "RtlUnwindEx").unwrap() as usize,
        )
    };
    let f_c_handler: unsafe extern "win64" fn(*mut u8, u64, *mut u8, *mut u8) -> i32 = unsafe {
        std::mem::transmute(
            hle_target_addr_for_symbol("vcruntime140.dll", "__C_specific_handler").unwrap()
                as usize,
        )
    };

    // 2. Verify RtlCaptureContext rejects null, low, read-only, and truncated buffers,
    // and populates a valid 1232-byte CONTEXT_FULL buffer preserving caller registers/RIP.
    let ro_map =
        LinuxVmMapping::map_with_prot(None, PAGE_SIZE, LinuxVmProt::ReadOnly).expect("RO mapping");
    let mut guard_map = LinuxVmMapping::map_rw(PAGE_SIZE * 2).expect("2-page mapping");
    guard_map.as_mut_slice()[..PAGE_SIZE].fill(0xBB);
    guard_map
        .protect_range(PAGE_SIZE, PAGE_SIZE, LinuxVmProt::NoAccess)
        .expect("arm guard page");
    let trunc_ctx_ptr = (guard_map.base_addr() + PAGE_SIZE as u64 - 512) as usize as *mut u8;

    // RtlCaptureContext records the call before it validates the destination.
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(
        LinuxExecEnv::get_env().is_none(),
        "RtlCaptureContext must not record calls in another test's guest"
    );
    unsafe {
        f_capture(ptr::null_mut());
        f_capture(0x1000usize as *mut u8);
        f_capture(ro_map.base_addr() as usize as *mut u8);
        f_capture(trunc_ctx_ptr);
    }
    assert!(guard_map.as_slice()[PAGE_SIZE - 512..PAGE_SIZE]
        .iter()
        .all(|&b| b == 0xBB));

    #[repr(C, align(16))]
    struct AlignedContext([u8; WIN64_CONTEXT_SIZE]);
    let mut ctx_buf = AlignedContext([0xAAu8; WIN64_CONTEXT_SIZE]);
    let mut probe_code = Vec::new();
    probe_code.extend_from_slice(&[0x53, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x28]);
    probe_code.extend_from_slice(&[0x48, 0xBB]);
    probe_code.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    probe_code.extend_from_slice(&[0x49, 0xBC]);
    probe_code.extend_from_slice(&0x99AA_BBCC_DDEE_FF00u64.to_le_bytes());
    probe_code.extend_from_slice(&[0xFF, 0xD2]); // call rdx (rcx = ctx_ptr)
    let call_ret_offset = probe_code.len() as u64;
    probe_code.extend_from_slice(&[0x48, 0xB8]);
    probe_code.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    probe_code.extend_from_slice(&[0x48, 0x39, 0xC3, 0x75, 0x16]);
    probe_code.extend_from_slice(&[0x48, 0xB8]);
    probe_code.extend_from_slice(&0x99AA_BBCC_DDEE_FF00u64.to_le_bytes());
    probe_code.extend_from_slice(&[0x49, 0x39, 0xC4, 0x75, 0x07]);
    probe_code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xEB, 0x02]);
    probe_code.extend_from_slice(&[0x31, 0xC0]);
    probe_code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0x41, 0x5C, 0x5B, 0xC3]);

    let mut probe_arena = ExecutableThunkArena::new(probe_code.len()).expect("probe arena");
    let probe_entry = probe_arena.emit_stub(&probe_code).expect("emit probe");
    probe_arena.finalize_rx().expect("finalize probe RX");
    let run_probe: unsafe extern "win64" fn(*mut u8, u64) -> u32 =
        unsafe { std::mem::transmute(probe_entry as usize) };
    let nonvol_ok = unsafe {
        run_probe(
            ctx_buf.0.as_mut_ptr(),
            hle_rtl_capture_context as *const () as usize as u64,
        )
    };
    assert_eq!(
        nonvol_ok, 1,
        "RtlCaptureContext must preserve Win64 nonvolatiles"
    );

    let mem_check = LinuxExecMem::new();
    let (ctx_flags, captured) =
        read_captured_context_snapshot(&mem_check, ctx_buf.0.as_ptr() as usize as u64)
            .expect("valid 1232-byte CONTEXT");
    assert_eq!(ctx_flags, CONTEXT_FULL);
    assert_eq!(captured.unwind.rip, probe_entry + call_ret_offset);
    assert_eq!(captured.unwind.rbx, 0x1122_3344_5566_7788);
    assert_eq!(captured.unwind.r12, 0x99AA_BBCC_DDEE_FF00);
    assert_ne!(captured.unwind.rsp, 0);
    assert_eq!(captured.seg_cs, 0x0033);
    assert_eq!(captured.seg_ss, 0x002B);
    assert!(ctx_buf.0[..0x30].iter().all(|&b| b == 0));

    // 3. Test null/invalid pointer safety and a valid synthetic frame.
    struct TestDispGuard;
    impl Drop for TestDispGuard {
        fn drop(&mut self) {
            TEST_SEH_DISPATCHER.with(|c| *c.borrow_mut() = None);
        }
    }
    let disp = Arc::new(SehDispatcher::new());
    TEST_SEH_DISPATCHER.with(|c| *c.borrow_mut() = Some(Arc::clone(&disp)));
    let _disp_guard = TestDispGuard;

    let mut small_rw = [0u8; 64];
    let snapshot_ctx_before = ctx_buf.0;
    unsafe {
        f_unwind(0, 0, ptr::null_mut(), 0);
        f_unwind(0, 0, trunc_ctx_ptr, 0);
        f_unwind_ex(0, 0, ptr::null_mut(), 0, ptr::null_mut(), ptr::null_mut());
        f_unwind_ex(
            0,
            0,
            ptr::null_mut(),
            0,
            ro_map.base_addr() as usize as *mut u8,
            ptr::null_mut(),
        );
        f_unwind_ex(
            0,
            0,
            small_rw.as_mut_ptr(),
            0,
            ctx_buf.0.as_mut_ptr(),
            ptr::null_mut(),
        );
        f_unwind_ex(
            0,
            0,
            ptr::null_mut(),
            0,
            ctx_buf.0.as_mut_ptr(),
            small_rw.as_mut_ptr(),
        );
    }
    assert_eq!(ctx_buf.0, snapshot_ctx_before);

    unsafe {
        assert_eq!(
            f_c_handler(ptr::null_mut(), 0, ptr::null_mut(), ptr::null_mut()),
            1
        );
        let mut exc_tmp = [0u8; WIN64_EXCEPTION_RECORD_SIZE];
        let mut dc_tmp = [0u8; WIN64_DISPATCHER_CONTEXT_SIZE];
        assert_eq!(
            f_c_handler(
                exc_tmp.as_mut_ptr(),
                0x10000,
                ptr::null_mut(),
                dc_tmp.as_mut_ptr()
            ),
            1
        );
        assert_eq!(
            f_c_handler(
                exc_tmp.as_mut_ptr(),
                0x10000,
                ctx_buf.0.as_mut_ptr(),
                ro_map.base_addr() as usize as *mut u8,
            ),
            1
        );
    }

    // 4. Valid synthetic 2-frame layout in W^X LinuxVmMapping (RX .text / RO .pdata+.rdata / RW stack+structs).
    let mut synth = LinuxVmMapping::map_rw(PAGE_SIZE * 3).expect("3-page synthetic image");
    let base = synth.base_addr();
    let ro_rva = PAGE_SIZE;
    let rw_rva = PAGE_SIZE * 2;
    let rw_base = base + rw_rva as u64;

    let finally_flag_addr = rw_base + 0x800;
    let finally_frame_addr = rw_base + 0x808;
    let filter_exc_ptr_addr = rw_base + 0x810;

    {
        let slice = synth.as_mut_slice();
        // RX stub @ 0x0100: mov rax, hle_c_specific_handler; jmp rax
        let mut s0 = vec![0x48, 0xB8];
        s0.extend_from_slice(&(hle_c_specific_handler as *const () as usize as u64).to_le_bytes());
        s0.extend_from_slice(&[0xFF, 0xE0]);
        slice[0x0100..0x0100 + s0.len()].copy_from_slice(&s0);

        // RX __finally @ 0x0200: records (abnormal: u8, establisher_frame: u64)
        let mut fin = vec![0x0F, 0xB6, 0xC1, 0x49, 0xB8];
        fin.extend_from_slice(&finally_flag_addr.to_le_bytes());
        fin.extend_from_slice(&[0x49, 0x89, 0x00, 0x49, 0xB8]);
        fin.extend_from_slice(&finally_frame_addr.to_le_bytes());
        fin.extend_from_slice(&[0x49, 0x89, 0x10, 0xC3]);
        slice[0x0200..0x0200 + fin.len()].copy_from_slice(&fin);

        // RX __except filter @ 0x0260: checks ExceptionPointers != null, records *exc_ptrs, returns 1
        let mut filter_code = vec![
            0x31, 0xC0, 0x48, 0x85, 0xC9, 0x74, 0x15, 0x48, 0x8B, 0x01, 0x49, 0xB8,
        ];
        filter_code.extend_from_slice(&filter_exc_ptr_addr.to_le_bytes());
        filter_code.extend_from_slice(&[0x49, 0x89, 0x00, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
        slice[0x0260..0x0260 + filter_code.len()].copy_from_slice(&filter_code);

        // RO UNWIND_INFO + SCOPE_TABLE for Frame 0 @ ro_rva (0x1000)
        let scope = CScopeTable {
            entries: vec![
                CScopeEntry {
                    begin_address: 0x0010,
                    end_address: 0x0060,
                    handler_address: 0x0200,
                    jump_target: 0,
                },
                CScopeEntry {
                    begin_address: 0x0000,
                    end_address: 0x0080,
                    handler_address: 0x0260,
                    jump_target: 0x0090,
                },
            ],
        };
        let mut uw0 = vec![
            1 | ((UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) << 3),
            8,
            2,
            0,
            8,
            UWOP_ALLOC_SMALL | (3 << 4), // 0x20 bytes
            1,
            UWOP_PUSH_NONVOL | (3 << 4), // RBX
        ];
        uw0.extend_from_slice(&0x0100u32.to_le_bytes());
        let scope_rva = ro_rva + uw0.len();
        uw0.extend_from_slice(&scope.to_bytes());
        slice[ro_rva..ro_rva + uw0.len()].copy_from_slice(&uw0);

        // RO UNWIND_INFO for Frame 1 @ ro_rva + 0x400 (0x1400)
        let uw1 = [
            1 | (UNW_FLAG_NHANDLER << 3),
            4,
            1,
            0,
            4,
            UWOP_ALLOC_SMALL | (1 << 4), // 0x10 bytes
            0,
            0,
        ];
        slice[ro_rva + 0x400..ro_rva + 0x400 + uw1.len()].copy_from_slice(&uw1);

        // Malformed SCOPE_TABLE @ ro_rva + 0x500 for negative __C_specific_handler test
        slice[ro_rva + 0x500..ro_rva + 0x504].copy_from_slice(&u32::MAX.to_le_bytes());
        let _ = scope_rva;
    }
    synth
        .protect_range(0, PAGE_SIZE, LinuxVmProt::ExecuteRead)
        .expect("RX page");
    synth
        .protect_range(ro_rva, PAGE_SIZE, LinuxVmProt::ReadOnly)
        .expect("RO page");
    synth
        .protect_range(rw_rva, PAGE_SIZE, LinuxVmProt::ReadWrite)
        .expect("RW page");

    let _pdata_guard = disp.register_image_guard(
        base,
        (PAGE_SIZE * 3) as u64,
        &[
            RuntimeFunction {
                begin_rva: 0x0000,
                end_rva: 0x00F0,
                unwind_info_rva: ro_rva as u32,
            },
            RuntimeFunction {
                begin_rva: 0x0300,
                end_rva: 0x03F0,
                unwind_info_rva: (ro_rva + 0x400) as u32,
            },
        ],
    );

    let rsp0 = rw_base + 0x100;
    let rsp1 = rsp0 + 0x30;
    let ctx_addr = rw_base + 0x200;
    let exc_addr = rw_base + 0x700;
    let hist_addr = rw_base + 0x880;
    let dc_addr = rw_base + 0x980;
    let frame1_rbx = 0x5566_7788_1122_3344u64;

    let fresh_mem = LinuxExecMem::new();
    assert!(fresh_mem.write_u64(rsp0 + 0x20, frame1_rbx));
    assert!(fresh_mem.write_u64(rsp0 + 0x28, base + 0x0320));
    assert!(fresh_mem.write_u64(rsp1 + 0x10, 0));

    // 4a. RtlUnwindEx unwinds Frame 0 -> Frame 1, invokes __C_specific_handler -> __finally,
    // updates CONTEXT (Rax, Rip, Rsp, Rbx), ExceptionFlags, and HistoryTable.
    let init_snap = CaptureContextSnapshot::from_unwind_context(crate::seh_unwind::UnwindContext {
        rip: base + 0x0020,
        rsp: rsp0,
        rbx: 0xDEAD,
        ..Default::default()
    });
    assert!(disp.rtl_capture_context(&fresh_mem, ctx_addr, &init_snap));
    let exc = Win64ExceptionRecord::new(0xC000_0005, 0, base + 0x0020, &[]);
    assert!(exc.write_to_guest(&fresh_mem, exc_addr));

    unsafe {
        f_unwind_ex(
            rsp1,
            base + 0x0380,
            exc_addr as usize as *mut u8,
            0xCAFE_1234,
            ctx_addr as usize as *mut u8,
            hist_addr as usize as *mut u8,
        );
    }

    assert_eq!(fresh_mem.read_u64(finally_flag_addr), Some(1));
    assert_eq!(fresh_mem.read_u64(finally_frame_addr), Some(rsp0));
    let (_, post_unwind_ctx) = read_captured_context_snapshot(&fresh_mem, ctx_addr).unwrap();
    assert_eq!(post_unwind_ctx.unwind.rax, 0xCAFE_1234);
    assert_eq!(post_unwind_ctx.unwind.rip, base + 0x0380);
    assert_eq!(post_unwind_ctx.unwind.rsp, rsp1);
    assert_eq!(post_unwind_ctx.unwind.rbx, frame1_rbx);
    let updated_exc = Win64ExceptionRecord::read_from_guest(&fresh_mem, exc_addr).unwrap();
    assert_eq!(
        updated_exc.exception_flags,
        EXCEPTION_UNWINDING | EXCEPTION_TARGET_UNWIND
    );
    let mut hist_raw = [0u8; WIN64_UNWIND_HISTORY_TABLE_SIZE];
    assert!(fresh_mem.read_bytes(hist_addr, &mut hist_raw));
    assert!(u32::from_le_bytes(hist_raw[0..4].try_into().unwrap()) >= 1);

    // 4b. __C_specific_handler exception pass matches executable filter -> unwinds to jump_target.
    assert!(fresh_mem.write_u64(finally_flag_addr, 0));
    assert!(fresh_mem.write_u64(finally_frame_addr, 0));
    assert!(fresh_mem.write_u64(filter_exc_ptr_addr, 0));
    assert!(disp.rtl_capture_context(&fresh_mem, ctx_addr, &init_snap));
    assert!(exc.write_to_guest(&fresh_mem, exc_addr));

    // Scope table sits immediately after handler_rva (4 + 2*2 + 4 = 12 bytes into ro_rva).
    let scope_addr = base + ro_rva as u64 + 12;
    let dc = Win64DispatcherContext {
        control_pc: base + 0x0020,
        image_base: base,
        handler_data: scope_addr,
        history_table: hist_addr,
        scope_index: 0,
        ..Default::default()
    };
    assert!(fresh_mem.write_bytes(dc_addr, &dc.to_bytes()));

    let disp_out = unsafe {
        f_c_handler(
            exc_addr as usize as *mut u8,
            rsp0,
            ctx_addr as usize as *mut u8,
            dc_addr as usize as *mut u8,
        )
    };
    assert_eq!(disp_out, 0); // ExceptionContinueExecution
    assert_eq!(fresh_mem.read_u64(filter_exc_ptr_addr), Some(exc_addr));
    assert_eq!(fresh_mem.read_u64(finally_flag_addr), Some(1));
    assert_eq!(fresh_mem.read_u64(finally_frame_addr), Some(rsp0));

    let mut dc_after_raw = [0u8; WIN64_DISPATCHER_CONTEXT_SIZE];
    assert!(fresh_mem.read_bytes(dc_addr, &mut dc_after_raw));
    let dc_after = Win64DispatcherContext::from_bytes(&dc_after_raw);
    assert_eq!(dc_after.scope_index, 2);

    let (_, post_except_ctx) = read_captured_context_snapshot(&fresh_mem, ctx_addr).unwrap();
    assert_eq!(post_except_ctx.unwind.rip, base + 0x0090);
    assert_eq!(post_except_ctx.unwind.rax, 0xC000_0005);

    // 4c. __C_specific_handler malformed SCOPE_TABLE returns ExceptionContinueSearch (1).
    let bad_dc = Win64DispatcherContext {
        control_pc: base + 0x0020,
        image_base: base,
        handler_data: base + ro_rva as u64 + 0x500,
        ..Default::default()
    };
    assert!(fresh_mem.write_bytes(dc_addr, &bad_dc.to_bytes()));
    let bad_out = unsafe {
        f_c_handler(
            exc_addr as usize as *mut u8,
            rsp0,
            ctx_addr as usize as *mut u8,
            dc_addr as usize as *mut u8,
        )
    };
    assert_eq!(bad_out, 1);

    // 4d. RtlUnwind handles a valid ExceptionRecord without crashing.
    assert!(exc.write_to_guest(&fresh_mem, exc_addr));
    unsafe {
        f_unwind(0, 0, exc_addr as usize as *mut u8, 0x77);
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn rtl_unwind_status_longjump_restores_jump_buffer() {
    let f_unwind: unsafe extern "win64" fn(u64, u64, *mut u8, u64) = unsafe {
        std::mem::transmute(hle_target_addr_for_symbol("ntdll.dll", "RtlUnwind").unwrap() as usize)
    };
    let f_unwind_ex: unsafe extern "win64" fn(u64, u64, *mut u8, u64, *mut u8, *mut u8) = unsafe {
        std::mem::transmute(
            hle_target_addr_for_symbol("ntdll.dll", "RtlUnwindEx").unwrap() as usize,
        )
    };

    // Test RtlUnwind with STATUS_LONGJUMP (0x8000_0026).
    let mut jmp_buf = [0u8; 0x100];
    let mut exc_rec = [0u8; 0x98];
    let r = unsafe { hle_crt_setjmp(jmp_buf.as_mut_ptr(), std::ptr::null_mut()) };
    if r == 0 {
        exc_rec[0..4].copy_from_slice(&STATUS_LONGJUMP.to_le_bytes());
        exc_rec[0x18..0x1C].copy_from_slice(&1u32.to_le_bytes());
        exc_rec[0x20..0x28].copy_from_slice(&(jmp_buf.as_ptr() as usize as u64).to_le_bytes());
        let target_ip = u64::from_le_bytes(jmp_buf[0x50..0x58].try_into().unwrap());
        unsafe { f_unwind(0, target_ip, exc_rec.as_mut_ptr(), 42) };
        panic!("RtlUnwind(STATUS_LONGJUMP) must not return");
    }
    assert_eq!(r, 42);

    // Test RtlUnwindEx with STATUS_LONGJUMP (0x8000_0026) and zero return_value -> normalized to 1.
    let mut jmp_buf2 = [0u8; 0x100];
    let mut exc_rec2 = [0u8; 0x98];
    let r2 = unsafe { hle_crt_setjmp(jmp_buf2.as_mut_ptr(), std::ptr::null_mut()) };
    if r2 == 0 {
        exc_rec2[0..4].copy_from_slice(&STATUS_LONGJUMP.to_le_bytes());
        exc_rec2[0x18..0x1C].copy_from_slice(&1u32.to_le_bytes());
        exc_rec2[0x20..0x28].copy_from_slice(&(jmp_buf2.as_ptr() as usize as u64).to_le_bytes());
        let target_ip2 = u64::from_le_bytes(jmp_buf2[0x50..0x58].try_into().unwrap());
        unsafe {
            f_unwind_ex(
                0,
                target_ip2,
                exc_rec2.as_mut_ptr(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        panic!("RtlUnwindEx(STATUS_LONGJUMP) must not return");
    }
    assert_eq!(r2, 1);

    // Guard: non-executable rip in JUMP_BUFFER must be rejected instead of jumping.
    let mut bad_buf = [0u8; 0x100];
    bad_buf[0x50..0x58].copy_from_slice(&0x1000u64.to_le_bytes());
    let mut bad_exc = [0u8; 0x98];
    bad_exc[0..4].copy_from_slice(&STATUS_LONGJUMP.to_le_bytes());
    bad_exc[0x18..0x1C].copy_from_slice(&1u32.to_le_bytes());
    bad_exc[0x20..0x28].copy_from_slice(&(bad_buf.as_ptr() as usize as u64).to_le_bytes());
    let mem = LinuxExecMem::new();
    assert!(extract_longjmp_target(&mem, bad_exc.as_mut_ptr()).is_none());
}

#[test]
fn move_and_replace_host_file_semantics_and_guards() {
    let dir = std::env::temp_dir().join(format!(
        "al_entry97_move_replace_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir");

    let src = dir.join("src.tmp");
    let dst = dir.join("dst.cfg");
    let bak = dir.join("dst.bak");
    fs::write(&src, b"v1").expect("write src");

    assert_eq!(
        move_host_path(Path::new(INVALID_GUEST_HOST_PATH), Some(&dst), 0),
        Err(ERROR_ACCESS_DENIED)
    );
    assert_eq!(
        move_host_path(&src, Some(Path::new(INVALID_GUEST_HOST_PATH)), 0),
        Err(ERROR_ACCESS_DENIED)
    );

    move_host_path(&src, Some(&dst), 0).expect("move into new dst");
    assert!(!src.exists());
    assert_eq!(fs::read(&dst).expect("read dst"), b"v1");

    fs::write(&src, b"v2").expect("write src v2");
    assert_eq!(
        move_host_path(&src, Some(&dst), 0),
        Err(ERROR_ALREADY_EXISTS)
    );
    move_host_path(&src, Some(&dst), MOVEFILE_REPLACE_EXISTING_FLAG).expect("replace existing dst");
    assert_eq!(fs::read(&dst).expect("read dst v2"), b"v2");

    fs::write(&src, b"v3").expect("write src v3");
    replace_host_file(&dst, &src, Some(&bak), 0).expect("replace with backup");
    assert!(!src.exists());
    assert_eq!(fs::read(&dst).expect("read dst v3"), b"v3");
    assert_eq!(fs::read(&bak).expect("read backup v2"), b"v2");

    assert_eq!(
        replace_host_file(&dir.join("missing.cfg"), &dst, None, 0),
        Err(ERROR_FILE_NOT_FOUND)
    );
    assert_eq!(move_host_path(&dst, None, 0), Err(ERROR_INVALID_PARAMETER));
    move_host_path(&dst, None, MOVEFILE_DELAY_UNTIL_REBOOT_FLAG).expect("delay until reboot");

    let _ = fs::remove_dir_all(&dir);
}

#[derive(Clone, Copy)]
enum TestExportSpec<'a> {
    Gap,
    Rva(u32),
    Forward(&'a str),
}

fn build_test_dll_pe64(
    dll_name: &str,
    text_code: &[u8],
    ordinal_base: u32,
    specs: &[(Option<&str>, TestExportSpec<'_>)],
    pdb_path: Option<&[u8]>,
) -> Vec<u8> {
    use al_loader::debug_exports::{
        CODEVIEW_RSDS_SIGNATURE, IMAGE_DEBUG_DIRECTORY_SIZE, IMAGE_DEBUG_TYPE_CODEVIEW,
        IMAGE_EXPORT_DIRECTORY_SIZE,
    };
    use al_loader::{
        IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
        IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    };

    let align_up = |v: usize, a: usize| if v == 0 { a } else { v.div_ceil(a) * a };
    let mut rdata = Vec::new();
    let rdata_va_base = 0x2000u32;
    let rdata_file_base = 0x600u32;
    let push_str = |buf: &mut Vec<u8>, s: &str| -> u32 {
        let va = rdata_va_base + buf.len() as u32;
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
        va
    };
    let align4 = |buf: &mut Vec<u8>| {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    };
    let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };

    let exp_dir_off = rdata.len();
    let exp_dir_va = rdata_va_base + exp_dir_off as u32;
    rdata.resize(exp_dir_off + IMAGE_EXPORT_DIRECTORY_SIZE, 0);
    let dll_name_va = push_str(&mut rdata, dll_name);
    align4(&mut rdata);

    let eat_off = rdata.len();
    let eat_va = rdata_va_base + eat_off as u32;
    rdata.resize(eat_off + specs.len() * 4, 0);

    let mut named = Vec::new();
    for (idx, &(name_opt, target)) in specs.iter().enumerate() {
        let rva = match target {
            TestExportSpec::Gap => 0,
            TestExportSpec::Rva(addr) => addr,
            TestExportSpec::Forward(fwd) => push_str(&mut rdata, fwd),
        };
        write_u32(&mut rdata, eat_off + idx * 4, rva);
        if let Some(name) = name_opt {
            let sym_va = push_str(&mut rdata, name);
            named.push((sym_va, idx as u16));
        }
    }
    align4(&mut rdata);
    let exp_dir_size = (rdata_va_base + rdata.len() as u32) - exp_dir_va;

    let enpt_off = rdata.len();
    let enpt_va = rdata_va_base + enpt_off as u32;
    rdata.resize(enpt_off + named.len() * 4, 0);
    let eot_off = rdata.len();
    let eot_va = rdata_va_base + eot_off as u32;
    rdata.resize(eot_off + named.len() * 2, 0);
    for (pos, (sym_va, eat_idx)) in named.iter().enumerate() {
        write_u32(&mut rdata, enpt_off + pos * 4, *sym_va);
        write_u16(&mut rdata, eot_off + pos * 2, *eat_idx);
    }
    align4(&mut rdata);

    write_u32(&mut rdata, exp_dir_off + 12, dll_name_va);
    write_u32(&mut rdata, exp_dir_off + 16, ordinal_base);
    write_u32(&mut rdata, exp_dir_off + 20, specs.len() as u32);
    write_u32(&mut rdata, exp_dir_off + 24, named.len() as u32);
    write_u32(&mut rdata, exp_dir_off + 28, eat_va);
    write_u32(&mut rdata, exp_dir_off + 32, enpt_va);
    write_u32(&mut rdata, exp_dir_off + 36, eot_va);

    let dbg_dd = if let Some(pdb) = pdb_path {
        let mut rsds = Vec::new();
        rsds.extend_from_slice(&CODEVIEW_RSDS_SIGNATURE);
        rsds.extend_from_slice(&[
            0x81, 0x0F, 0x95, 0x63, 0xB0, 0x9A, 0x4D, 0x40, 0x85, 0xC9, 0xB5, 0xF1, 0x7E, 0x1E,
            0xB5, 0x4E,
        ]);
        rsds.extend_from_slice(&3u32.to_le_bytes());
        rsds.extend_from_slice(pdb);
        rsds.push(0);

        let rsds_va = rdata_va_base + rdata.len() as u32;
        let rsds_file = rdata_file_base + rdata.len() as u32;
        rdata.extend_from_slice(&rsds);
        align4(&mut rdata);

        let dbg_off = rdata.len();
        let dbg_va = rdata_va_base + dbg_off as u32;
        rdata.resize(dbg_off + IMAGE_DEBUG_DIRECTORY_SIZE, 0);
        write_u32(&mut rdata, dbg_off + 12, IMAGE_DEBUG_TYPE_CODEVIEW);
        write_u32(&mut rdata, dbg_off + 16, rsds.len() as u32);
        write_u32(&mut rdata, dbg_off + 20, rsds_va);
        write_u32(&mut rdata, dbg_off + 24, rsds_file);
        Some((dbg_va, IMAGE_DEBUG_DIRECTORY_SIZE as u32))
    } else {
        None
    };

    let rdata_raw_size = align_up(rdata.len(), 0x200);
    let size_of_image = align_up(0x2000 + rdata.len().max(0x200), 0x1000);
    let mut pe = vec![0u8; 0x600 + rdata_raw_size];

    write_u16(&mut pe, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut pe, 0x3C, 0x80);
    write_u32(&mut pe, 0x80, IMAGE_NT_SIGNATURE);
    let coff = 0x84;
    write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut pe, coff + 2, 2);
    write_u16(&mut pe, coff + 16, 240);
    write_u16(&mut pe, coff + 18, 0x2022); // IMAGE_FILE_DLL

    let opt = coff + 20;
    write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut pe, opt + 4, 0x200);
    write_u64(&mut pe, opt + 24, 0x0001_8000_0000);
    write_u32(&mut pe, opt + 32, 0x1000);
    write_u32(&mut pe, opt + 36, 0x200);
    write_u32(&mut pe, opt + 56, size_of_image as u32);
    write_u32(&mut pe, opt + 60, 0x400);
    write_u16(&mut pe, opt + 68, 3);
    write_u16(&mut pe, opt + 70, 0x0140);
    write_u32(&mut pe, opt + 108, 16);

    let dd = opt + 112;
    write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8, exp_dir_va);
    write_u32(
        &mut pe,
        dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8 + 4,
        exp_dir_size,
    );
    if let Some((dbg_va, dbg_sz)) = dbg_dd {
        write_u32(&mut pe, dd + 6 * 8, dbg_va);
        write_u32(&mut pe, dd + 6 * 8 + 4, dbg_sz);
    }

    let sec0 = opt + 240;
    pe[sec0..sec0 + 5].copy_from_slice(b".text");
    write_u32(&mut pe, sec0 + 8, 0x200);
    write_u32(&mut pe, sec0 + 12, 0x1000);
    write_u32(&mut pe, sec0 + 16, 0x200);
    write_u32(&mut pe, sec0 + 20, 0x400);
    write_u32(&mut pe, sec0 + 36, 0x6000_0020);
    let copy_code = text_code.len().min(0x200);
    pe[0x400..0x400 + copy_code].copy_from_slice(&text_code[..copy_code]);

    let sec1 = sec0 + 40;
    pe[sec1..sec1 + 6].copy_from_slice(b".rdata");
    write_u32(&mut pe, sec1 + 8, rdata.len().max(0x200) as u32);
    write_u32(&mut pe, sec1 + 12, rdata_va_base);
    write_u32(&mut pe, sec1 + 16, rdata_raw_size as u32);
    write_u32(&mut pe, sec1 + 20, rdata_file_base);
    write_u32(&mut pe, sec1 + 36, 0x4000_0040);
    pe[0x600..0x600 + rdata.len()].copy_from_slice(&rdata);
    pe
}

fn build_forwarder_probe_exe_pe64() -> Vec<u8> {
    use al_loader::{
        IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
        IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    };

    let mut img = vec![0u8; 0xA00];
    let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, 0x80);
    write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);
    let coff = 0x84;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 2);
    write_u16(&mut img, coff + 16, 240);
    write_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + 20;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 4, 0x200);
    write_u32(&mut img, opt + 16, 0x1000);
    write_u64(&mut img, opt + 24, 0x0001_4000_0000);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, 0x3000);
    write_u32(&mut img, opt + 60, 0x400);
    write_u16(&mut img, opt + 68, 3);
    write_u16(&mut img, opt + 70, 0x0140);
    write_u32(&mut img, opt + 108, 16);

    let dd = opt + 112;
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x2000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);

    let sec0 = opt + 240;
    img[sec0..sec0 + 5].copy_from_slice(b".text");
    write_u32(&mut img, sec0 + 8, 0x200);
    write_u32(&mut img, sec0 + 12, 0x1000);
    write_u32(&mut img, sec0 + 16, 0x200);
    write_u32(&mut img, sec0 + 20, 0x400);
    write_u32(&mut img, sec0 + 36, 0x6000_0020);

    let sec1 = sec0 + 40;
    img[sec1..sec1 + 6].copy_from_slice(b".rdata");
    write_u32(&mut img, sec1 + 8, 0x400);
    write_u32(&mut img, sec1 + 12, 0x2000);
    write_u32(&mut img, sec1 + 16, 0x400);
    write_u32(&mut img, sec1 + 20, 0x600);
    write_u32(&mut img, sec1 + 36, 0x4000_0040);

    // .rdata layout (file offset 0x600 -> RVA 0x2000)
    let rdata_off = 0x600usize;
    let rdata_va = 0x2000u32;
    let syms = [
        "LoadLibraryA",
        "GetModuleHandleA",
        "GetProcAddress",
        "GetLastError",
        "ExitProcess",
    ];
    let ilt_off = 0x40usize;
    let iat_off = 0x80usize;
    let mut cursor = 0xC0usize;
    let dll_name_rva = rdata_va + cursor as u32;
    img[rdata_off + cursor..rdata_off + cursor + 13].copy_from_slice(b"KERNEL32.dll\0");
    cursor += 14;

    write_u32(&mut img, rdata_off, rdata_va + ilt_off as u32);
    write_u32(&mut img, rdata_off + 12, dll_name_rva);
    write_u32(&mut img, rdata_off + 16, rdata_va + iat_off as u32);

    let mut iat_rvas = BTreeMap::new();
    for (idx, sym) in syms.iter().enumerate() {
        if cursor % 2 != 0 {
            cursor += 1;
        }
        let hint_name_rva = rdata_va + cursor as u32;
        write_u16(&mut img, rdata_off + cursor, 0);
        cursor += 2;
        img[rdata_off + cursor..rdata_off + cursor + sym.len()].copy_from_slice(sym.as_bytes());
        img[rdata_off + cursor + sym.len()] = 0;
        cursor += sym.len() + 1;
        write_u64(
            &mut img,
            rdata_off + ilt_off + idx * 8,
            u64::from(hint_name_rva),
        );
        write_u64(
            &mut img,
            rdata_off + iat_off + idx * 8,
            u64::from(hint_name_rva),
        );
        iat_rvas.insert(*sym, rdata_va + (iat_off + idx * 8) as u32);
    }

    let mut str_rvas = BTreeMap::new();
    for s in [
        "mod_a.dll",
        "mod_b.dll",
        "mod_c.dll",
        "LocalAdd42",
        "FwdToB",
        "SelfCycle",
        "MissingDll",
        "kernel32.dll",
        "EnterCriticalSection",
    ] {
        let va = rdata_va + cursor as u32;
        img[rdata_off + cursor..rdata_off + cursor + s.len()].copy_from_slice(s.as_bytes());
        img[rdata_off + cursor + s.len()] = 0;
        cursor += s.len() + 1;
        str_rvas.insert(s, va);
    }

    // Assemble .text at file offset 0x400, RVA 0x1000
    let text_off = 0x400usize;
    let text_va = 0x1000u32;
    let mut code = Vec::new();
    let mut fails: Vec<(usize, u32)> = Vec::new();
    let emit_rip = |buf: &mut Vec<u8>, prefix: &[u8], target_rva: u32| {
        buf.extend_from_slice(prefix);
        let next_rip = text_va + buf.len() as u32 + 4;
        let disp = (target_rva as i64 - next_rip as i64) as i32;
        buf.extend_from_slice(&disp.to_le_bytes());
    };
    let emit_jcc_fail = |buf: &mut Vec<u8>, fails: &mut Vec<(usize, u32)>, cc: u8, err: u32| {
        buf.extend_from_slice(&[0x0F, cc, 0, 0, 0, 0]);
        fails.push((buf.len() - 4, err));
    };

    // push rbp; push rbx; push r12; push r13; sub rsp, 0x28
    code.extend_from_slice(&[0x55, 0x53, 0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 0x28]);

    // LoadLibraryA("mod_a.dll") -> rbx
    emit_rip(&mut code, &[0x48, 0x8D, 0x0D], str_rvas["mod_a.dll"]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["LoadLibraryA"]);
    code.extend_from_slice(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]);
    emit_jcc_fail(&mut code, &mut fails, 0x84, 1);

    // LoadLibraryA("mod_b.dll") and LoadLibraryA("mod_c.dll")
    emit_rip(&mut code, &[0x48, 0x8D, 0x0D], str_rvas["mod_b.dll"]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["LoadLibraryA"]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    emit_jcc_fail(&mut code, &mut fails, 0x84, 2);

    emit_rip(&mut code, &[0x48, 0x8D, 0x0D], str_rvas["mod_c.dll"]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["LoadLibraryA"]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    emit_jcc_fail(&mut code, &mut fails, 0x84, 3);

    // GetProcAddress(mod_a, "LocalAdd42")(8) -> r12d = 50
    code.extend_from_slice(&[0x48, 0x89, 0xD9]);
    emit_rip(&mut code, &[0x48, 0x8D, 0x15], str_rvas["LocalAdd42"]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetProcAddress"]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    emit_jcc_fail(&mut code, &mut fails, 0x84, 4);
    code.extend_from_slice(&[0xB9, 8, 0, 0, 0, 0xFF, 0xD0, 0x41, 0x89, 0xC4]);

    // GetProcAddress(mod_a, "FwdToB")(7) -> r13d = 21
    code.extend_from_slice(&[0x48, 0x89, 0xD9]);
    emit_rip(&mut code, &[0x48, 0x8D, 0x15], str_rvas["FwdToB"]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetProcAddress"]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    emit_jcc_fail(&mut code, &mut fails, 0x84, 5);
    code.extend_from_slice(&[0xB9, 7, 0, 0, 0, 0xFF, 0xD0, 0x41, 0x89, 0xC5]);

    // GetProcAddress(mod_a, "SelfCycle") -> NULL + GetLastError() == 127
    code.extend_from_slice(&[0x48, 0x89, 0xD9]);
    emit_rip(&mut code, &[0x48, 0x8D, 0x15], str_rvas["SelfCycle"]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetProcAddress"]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    emit_jcc_fail(&mut code, &mut fails, 0x85, 6);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetLastError"]);
    code.extend_from_slice(&[0x3D, 127, 0, 0, 0]);
    emit_jcc_fail(&mut code, &mut fails, 0x85, 7);

    // GetProcAddress(mod_a, "MissingDll") -> NULL + GetLastError() == 127
    code.extend_from_slice(&[0x48, 0x89, 0xD9]);
    emit_rip(&mut code, &[0x48, 0x8D, 0x15], str_rvas["MissingDll"]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetProcAddress"]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    emit_jcc_fail(&mut code, &mut fails, 0x85, 8);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetLastError"]);
    code.extend_from_slice(&[0x3D, 127, 0, 0, 0]);
    emit_jcc_fail(&mut code, &mut fails, 0x85, 9);

    // GetModuleHandleA("kernel32.dll") -> GetProcAddress(..., "EnterCriticalSection") != NULL
    emit_rip(&mut code, &[0x48, 0x8D, 0x0D], str_rvas["kernel32.dll"]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetModuleHandleA"]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    emit_jcc_fail(&mut code, &mut fails, 0x84, 10);
    code.extend_from_slice(&[0x48, 0x89, 0xC1]);
    emit_rip(
        &mut code,
        &[0x48, 0x8D, 0x15],
        str_rvas["EnterCriticalSection"],
    );
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetProcAddress"]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    emit_jcc_fail(&mut code, &mut fails, 0x84, 11);

    // ExitProcess(r12d + r13d) == 71
    code.extend_from_slice(&[0x44, 0x89, 0xE0, 0x44, 0x01, 0xE8, 0x89, 0xC1]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["ExitProcess"]);

    for (imm_off, err_code) in fails {
        let target_rva = text_va + code.len() as u32;
        let next_rip = text_va + (imm_off as u32) + 4;
        let disp = (target_rva as i64 - next_rip as i64) as i32;
        code[imm_off..imm_off + 4].copy_from_slice(&disp.to_le_bytes());
        code.push(0xB9);
        code.extend_from_slice(&err_code.to_le_bytes());
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["ExitProcess"]);
    }

    assert!(code.len() <= 0x200);
    img[text_off..text_off + code.len()].copy_from_slice(&code);
    img
}

fn write_three_test_dlls(dir: &Path) {
    // mod_a.dll: LocalAdd42 (x + 42), forwarders to mod_b, HLE, missing, and cycles + RSDS debug dir.
    let code_a = [0x8D, 0x41, 0x2A, 0xC3]; // lea eax, [rcx + 42]; ret
    let pe_a = build_test_dll_pe64(
        "mod_a.dll",
        &code_a,
        1,
        &[
            (Some("LocalAdd42"), TestExportSpec::Rva(0x1000)),
            (Some("FwdToB"), TestExportSpec::Forward("mod_b.MiddleToC")),
            (
                Some("FwdToK32Crit"),
                TestExportSpec::Forward("KERNEL32.EnterCriticalSection"),
            ),
            (
                Some("FwdToOsExt"),
                TestExportSpec::Forward("SHELL32.SHGetKnownFolderPath"),
            ),
            (Some("FwdToWs2Ord"), TestExportSpec::Forward("WS2_32.#115")),
            (
                Some("FwdToApiSet"),
                TestExportSpec::Forward("api-ms-win-core-heap-l1-1-0.HeapAlloc"),
            ),
            (
                Some("MissingDll"),
                TestExportSpec::Forward("missing_mod.NoFn"),
            ),
            (
                Some("MissingSym"),
                TestExportSpec::Forward("mod_b.NoSuchExport"),
            ),
            (
                Some("SelfCycle"),
                TestExportSpec::Forward("mod_a.SelfCycle"),
            ),
            (
                Some("TwoHopCycle"),
                TestExportSpec::Forward("mod_b.BackToA"),
            ),
        ],
        Some(br"D:\private_build\secret_user\mod_a_symbols.pdb"),
    );
    // mod_b.dll: forwards MiddleToC -> mod_c.#22, BackToA -> mod_a.TwoHopCycle
    let pe_b = build_test_dll_pe64(
        "mod_b.dll",
        &[0xC3],
        10,
        &[
            (Some("MiddleToC"), TestExportSpec::Forward("mod_c.#22")),
            (
                Some("BackToA"),
                TestExportSpec::Forward("mod_a.TwoHopCycle"),
            ),
        ],
        None,
    );
    // mod_c.dll: ordinal_base = 20, slot 2 (#22) = LeafMul3 (x * 3)
    let code_c = [0x8D, 0x04, 0x49, 0xC3]; // lea eax, [rcx + rcx*2]; ret
    let pe_c = build_test_dll_pe64(
        "mod_c.dll",
        &code_c,
        20,
        &[
            (None, TestExportSpec::Gap),
            (None, TestExportSpec::Gap),
            (Some("LeafMul3"), TestExportSpec::Rva(0x1000)),
        ],
        None,
    );
    fs::write(dir.join("mod_a.dll"), pe_a).expect("write mod_a.dll");
    fs::write(dir.join("mod_b.dll"), pe_b).expect("write mod_b.dll");
    fs::write(dir.join("mod_c.dll"), pe_c).expect("write mod_c.dll");
}

#[test]
fn forwarder_load_library_get_proc_address_and_debug_id() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry106_fwd_unit_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    write_three_test_dlls(&dir);

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "entry106-forwarder-unit",
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
    let async_io = Arc::new(AsyncIoManager::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
    vfs.mount_root("T:\\", &dir).expect("mount T:\\");
    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let d3d12_com = D3D12ComBridge::new(
        caps,
        budget,
        None,
        Some(Arc::clone(&threading)),
        recorder.clone(),
    )
    .expect("d3d12 bridge");
    let dstorage_com = DStorageComBridge::new(
        Arc::clone(&vfs),
        Some(Arc::clone(&threading)),
        Some(Arc::clone(&d3d12_com)),
        recorder.clone(),
    );
    let input_runtime = Arc::new(InputRuntime::new());
    let audio_input_com = AudioInputComBridge::new(recorder.clone(), Arc::clone(&input_runtime));
    let peb = GuestPeb::new(
        0x1_4000_0000,
        r"T:\host_probe.exe",
        "host_probe.exe",
        PROCESS_HEAP_HANDLE,
    );
    let cmdline_a = Pin::new(b"host_probe.exe\0".to_vec().into_boxed_slice());
    let cmdline_w = Pin::new(to_wide_z("host_probe.exe").into_boxed_slice());
    let exe_c = Pin::new(b"host_probe.exe\0".to_vec().into_boxed_slice());
    let exe_w = Pin::new(to_wide_z("host_probe.exe").into_boxed_slice());
    let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
    let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
    let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
    let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
    let crt_data = build_crt_data(&CrtDataInit {
        cmdline_a: &cmdline_a,
        cmdline_w: &cmdline_w,
        exe_cstr: &exe_c,
        exe_wstr: &exe_w,
        argc: 1,
        argv_ptrs: &argv_ptrs,
        argv_w_ptrs: &argv_w_ptrs,
        env_ptrs_a: &env_ptrs_a,
        env_ptrs_w: &env_ptrs_w,
    });
    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();

    let env = Arc::new(LinuxExecEnv {
        recorder,
        live_gpu: false,
        guest_base: 0x1_4000_0000,
        guest_size: 0x4000,
        guest_entry_va: 0x1_4000_1000,
        guest_sections: Vec::new(),
        guest_exe_path: dir.join("host_probe.exe").to_string_lossy().into_owned(),
        peb,
        tls_template: None,
        tls_callback_vas: Vec::new(),
        cmdline_a,
        cmdline_w,
        _exe_w: exe_w,
        argv_cstrs: vec![exe_c],
        _argv_wstrs: Vec::new(),
        argv_ptrs: Mutex::new(argv_ptrs),
        argv_w_ptrs: Mutex::new(argv_w_ptrs),
        _env_cstrs: Vec::new(),
        _env_wstrs: Vec::new(),
        _env_ptrs_a: env_ptrs_a,
        _env_ptrs_w: env_ptrs_w,
        env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
        env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
        crt_data,
        next_handle,
        sys_services: Arc::new(SysServicesRuntime::new(
            Arc::new(AtomicU64::new(0x8000_0000)),
            Arc::clone(&threading),
        )),
        threading,
        async_io,
        vfs,
        sandbox_c_root: None,
        guest_cwd: Mutex::new("T:\\".to_owned()),
        windows: Arc::new(WindowRuntime::new()),
        winsock: Arc::new(WinsockSandbox::new()),
        d3d12_com,
        dstorage_com,
        audio_input_com,
        input_runtime,
        vmem_regions: Mutex::new(BTreeMap::new()),
        file_mappings: Mutex::new(BTreeMap::new()),
        mapped_views: Mutex::new(BTreeMap::new()),
        crt_fds: Mutex::new(BTreeMap::new()),
        crt_streams: Mutex::new(BTreeMap::new()),
        crt_stdin: Mutex::new(CrtStdinState::default()),
        next_wait_reg: AtomicU64::new(0x7800_0001),
        wait_regs: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        conpty_bridges: Mutex::new(BTreeMap::new()),
        conpty_children: Mutex::new(BTreeMap::new()),
        conpty_child_threads: Mutex::new(BTreeSet::new()),
        iocp_file_keys: Mutex::new(BTreeMap::new()),
        toolhelp_snapshots: Mutex::new(BTreeMap::new()),
        stack_guarantee: AtomicU32::new(0x2000),
        find_handles: Mutex::new(BTreeMap::new()),
        crit_secs: Mutex::new(BTreeMap::new()),
        window_classes: Mutex::new(BTreeMap::new()),
        atom_to_wndproc: Mutex::new(BTreeMap::new()),
        hwnd_procs: Mutex::new(BTreeMap::new()),
        window_long_ptrs: Mutex::new(BTreeMap::new()),
        dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
        getenv_cache: Mutex::new(BTreeMap::new()),
        wgetenv_cache: Mutex::new(BTreeMap::new()),
        named_events: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        pointer_lock: None,
        next_class_atom: AtomicU32::new(0xC001),
        suspended_threads: Mutex::new(BTreeMap::new()),
        thread_os_tids: Mutex::new(BTreeMap::new()),
        fiber_contexts: Mutex::new(BTreeMap::new()),
        named_semaphores: Mutex::new(BTreeMap::new()),
        next_tp_work: AtomicU64::new(0xC900_0001),
        tp_works: Mutex::new(BTreeMap::new()),
        terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
        active_workers: (Mutex::new(0), Condvar::new()),
        seh_dispatch: Arc::new(SehDispatcher::new()),
        hle_thunks: Mutex::new(BTreeMap::new()),
        synthetic_hmods: Mutex::new(synthetic_hmods),
        hmod_to_canonical: Mutex::new(hmod_to_canonical),
        plugins: None,
        plugin_provided_imports: AtomicUsize::new(0),
        next_plugin_hmod: AtomicU64::new(0x0000_7FFE_5000_0000),
        loaded_guest_modules: Mutex::new(BTreeMap::new()),
        loading_guest_dlls: Mutex::new(BTreeSet::new()),
        last_dll_load_error: Mutex::new(None),
        last_delay_load_error: Mutex::new(None),
        next_dll_tls_index: AtomicU32::new(1),
        dll_tls_templates: Mutex::new(Vec::new()),
        guest_veh_handles: Mutex::new(Vec::new()),
        guest_onexit_callbacks: Mutex::new(Vec::new()),
        thread_local_atexit_cb: Mutex::new(0),
        guest_signal_handlers: Mutex::new(BTreeMap::new()),
        counters: Mutex::new(Vec::new()),
        rand_seed: AtomicU32::new(1),
        dynamic_load_library_calls: AtomicU64::new(0),
        dynamic_get_proc_address_calls: AtomicU64::new(0),
        guest_exited: AtomicBool::new(false),
        guest_exit_code: AtomicU32::new(0),
        exit_via: Mutex::new("EntryReturn".to_owned()),
    });

    let mut arena =
        ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
    {
        let mut thunks = env
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            if let Some(target) = hle_target_addr_for(&env, dll, sym) {
                let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
                thunks.insert((dll.to_owned(), sym.to_owned()), addr);
            }
        }
    }
    arena.finalize_rx().expect("finalize RX");

    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    unsafe {
        let h_a = hle_load_library_a(c"mod_a.dll".as_ptr().cast());
        assert!(!h_a.is_null());
        assert_eq!(get_last_error(), 0);
        assert_eq!(hle_get_module_handle_a(c"mod_a.dll".as_ptr().cast()), h_a);

        let mod_b_w = to_wide_z("mod_b.dll");
        let h_b = hle_load_library_w(mod_b_w.as_ptr());
        assert!(!h_b.is_null());

        let h_c = hle_load_library_ex_a(c"mod_c.dll".as_ptr().cast(), ptr::null_mut(), 0);
        assert!(!h_c.is_null());

        let mut fname_buf = [0u8; 64];
        let fn_len = hle_get_module_file_name_a(h_a, fname_buf.as_mut_ptr(), 64);
        assert!(fn_len > 0);
        assert_eq!(
            read_cstr(fname_buf.as_ptr()).as_deref(),
            Some("T:\\mod_a.dll")
        );

        // Stripped PDB basename only (never full directory path)
        let dbg = get_module_debug_id(&env, h_a).expect("mod_a debug id");
        assert_eq!(dbg.pdb_basename, "mod_a_symbols.pdb");
        assert!(!dbg.pdb_basename.contains("secret_user"));

        // Local export invocation
        let p_local = hle_get_proc_address(h_a, c"LocalAdd42".as_ptr().cast());
        assert!(!p_local.is_null());
        let f_local: unsafe extern "win64" fn(u32) -> u32 = std::mem::transmute(p_local);
        assert_eq!(f_local(8), 50);

        // Multi-hop + ordinal forwarder (mod_a -> mod_b.MiddleToC -> mod_c.#22)
        let p_fwd = hle_get_proc_address(h_a, c"FwdToB".as_ptr().cast());
        assert!(!p_fwd.is_null());
        let f_fwd: unsafe extern "win64" fn(u32) -> u32 = std::mem::transmute(p_fwd);
        assert_eq!(f_fwd(7), 21);

        // Direct ordinal lookup on mod_c (#22)
        assert_eq!(hle_get_proc_address(h_c, 22usize as *const u8), p_fwd);

        // Guest -> KERNEL32.EnterCriticalSection -> NTDLL.RtlEnterCriticalSection
        let p_k32_crit = hle_get_proc_address(h_a, c"FwdToK32Crit".as_ptr().cast());
        assert_eq!(
            p_k32_crit as usize,
            hle_enter_crit_sec as *const () as usize
        );

        let h_k32 = hle_get_module_handle_a(c"kernel32.dll".as_ptr().cast());
        assert!(!h_k32.is_null());
        assert_eq!(
            hle_get_proc_address(h_k32, c"EnterCriticalSection".as_ptr().cast()) as usize,
            hle_enter_crit_sec as *const () as usize
        );

        // Guest -> win64_os_ext (SHELL32.SHGetKnownFolderPath)
        let p_os_ext = hle_get_proc_address(h_a, c"FwdToOsExt".as_ptr().cast());
        assert_eq!(
            p_os_ext as usize,
            al_hle::win64_os_ext::lookup_win64_os_export("shell32.dll", "SHGetKnownFolderPath")
                .unwrap() as usize
        );

        // Guest -> HLE ordinal forwarder (WS2_32.#115) & API-Set (HeapAlloc)
        assert!(!hle_get_proc_address(h_a, c"FwdToWs2Ord".as_ptr().cast()).is_null());
        assert!(!hle_get_proc_address(h_a, c"FwdToApiSet".as_ptr().cast()).is_null());

        // Missing target DLL, missing target symbol, and cycles -> NULL + ERROR_PROC_NOT_FOUND
        for bad_sym in [c"MissingDll", c"MissingSym", c"SelfCycle", c"TwoHopCycle"] {
            set_last_error(0);
            assert!(
                hle_get_proc_address(h_a, bad_sym.as_ptr().cast()).is_null(),
                "expected NULL for {:?}",
                bad_sym
            );
            assert_eq!(get_last_error(), ERROR_PROC_NOT_FOUND);
        }

        assert_eq!(hle_free_library(h_a), 1);
        assert!(hle_get_module_handle_a(c"mod_a.dll".as_ptr().cast()).is_null());
        assert_eq!(hle_free_library(h_b), 1);
        assert_eq!(hle_free_library(h_c), 1);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn forwarder_end_to_end_guest_pe64_native_execution_with_dlls() {
    let dir = std::env::temp_dir().join(format!("al_entry106_fwd_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp e2e dir");
    write_three_test_dlls(&dir);

    let exe_bytes = build_forwarder_probe_exe_pe64();
    let exe_path = dir.join("fwd_probe.exe");
    let exe_path_str = exe_path.to_string_lossy().into_owned();
    let cfg = ExternalExecConfig {
        live_gpu: false,
        host_dx_passthrough: false,
        ..ExternalExecConfig::default()
    };

    let rep = crate::execute_external_pe64_bytes(&exe_bytes, "fwd_probe.exe", &exe_path_str, &cfg)
        .expect("Linux PE64 E2E dynamic DLL forwarder execution succeeds");
    assert!(rep.native_executed);
    assert_eq!(rep.guest_exit_code, 71);
    assert_eq!(rep.exit_intercepted_via, "ExitProcess");
    assert_eq!(rep.wx_violations, 0);
    assert!(rep.dynamic_load_library_calls >= 3);
    assert!(rep.dynamic_get_proc_address_calls >= 5);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pre_emit_hle_catalog_has_no_duplicates_and_wires_os_ext_groups() {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let xinput_syms = [
        "XInputGetState",
        "XInputSetState",
        "XInputGetCapabilities",
        "XInputEnable",
        "XInputGetBatteryInformation",
        "XInputGetKeystroke",
        "XInputGetAudioDeviceIds",
    ];
    for dll in ["xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"] {
        for sym in xinput_syms {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert_ne!(
                hle_target_addr_for_symbol(dll, sym).unwrap_or(0),
                0,
                "expected non-null target for {dll}!{sym}"
            );
        }
    }

    let d3dc_syms = [
        "D3DCompile",
        "D3DCompile2",
        "D3DCompileFromFile",
        "D3DCreateBlob",
        "D3DGetBlobPart",
        "D3DGetInputSignatureBlob",
        "D3DGetOutputSignatureBlob",
        "D3DGetInputAndOutputSignatureBlob",
        "D3DStripShader",
        "D3DReflect",
    ];
    for dll in [
        "d3dcompiler_47.dll",
        "d3dcompiler_46.dll",
        "d3dcompiler_43.dll",
    ] {
        for sym in d3dc_syms {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert_ne!(
                hle_target_addr_for_symbol(dll, sym).unwrap_or(0),
                0,
                "expected non-null target for {dll}!{sym}"
            );
        }
    }

    for sym in [
        "GetFileVersionInfoSizeW",
        "GetFileVersionInfoW",
        "GetFileVersionInfoSizeExW",
        "GetFileVersionInfoExW",
        "VerQueryValueW",
    ] {
        assert!(
            seen.contains(&("version.dll", sym)),
            "missing (version.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        assert_ne!(
            hle_target_addr_for_symbol("version.dll", sym).unwrap_or(0),
            0,
            "expected non-null target for version.dll!{sym}"
        );
    }

    for sym in [
        "BCryptGenRandom",
        "BCryptOpenAlgorithmProvider",
        "BCryptCloseAlgorithmProvider",
        "BCryptGetProperty",
        "BCryptSetProperty",
        "BCryptCreateHash",
        "BCryptHashData",
        "BCryptFinishHash",
        "BCryptDestroyHash",
        "BCryptGenerateSymmetricKey",
        "BCryptDestroyKey",
        "BCryptEncrypt",
        "BCryptDecrypt",
        "BCryptDeriveKeyPBKDF2",
        "BCryptGenerateKeyPair",
        "BCryptFinalizeKeyPair",
        "BCryptImportKeyPair",
        "BCryptSignHash",
        "BCryptVerifySignature",
        "BCryptSecretAgreement",
        "BCryptDeriveKey",
        "BCryptDestroySecret",
        "BCryptKeyDerivation",
        "BCryptDeriveKeyCapi",
    ] {
        assert!(
            seen.contains(&("bcrypt.dll", sym)),
            "missing (bcrypt.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        assert_ne!(
            hle_target_addr_for_symbol("bcrypt.dll", sym).unwrap_or(0),
            0,
            "expected non-null target for bcrypt.dll!{sym}"
        );
    }

    for sym in [
        "FindResourceA",
        "FindResourceW",
        "FindResourceExA",
        "FindResourceExW",
        "LoadResource",
        "SizeofResource",
        "LockResource",
        "FreeResource",
        "EnumResourceNamesW",
    ] {
        for dll in ["kernel32.dll", "kernelbase.dll"] {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert_ne!(
                hle_target_addr_for_symbol(dll, sym).unwrap_or(0),
                0,
                "expected non-null target for {dll}!{sym}"
            );
        }
    }

    let (syn_hmods, _) = build_default_synthetic_hmods();
    for dll in [
        "xinput1_4.dll",
        "xinput1_3.dll",
        "xinput9_1_0.dll",
        "d3dcompiler_47.dll",
        "d3dcompiler_46.dll",
        "d3dcompiler_43.dll",
        "d3dcompiler.dll",
        "version.dll",
        "bcrypt.dll",
    ] {
        assert!(
            syn_hmods.contains_key(dll),
            "missing {dll} in build_default_synthetic_hmods()"
        );
    }
}

pub(super) fn xinput_catalog_fixture(
    bridge: impl FnOnce(FlightRecorder, Arc<InputRuntime>) -> Arc<AudioInputComBridge>,
) -> (Arc<LinuxExecEnv>, ExecutableThunkArena) {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "entry109-linux64-catalog-unit",
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
    let async_io = Arc::new(AsyncIoManager::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let d3d12_com = D3D12ComBridge::new(
        caps,
        budget,
        None,
        Some(Arc::clone(&threading)),
        recorder.clone(),
    )
    .expect("d3d12 bridge");
    let dstorage_com = DStorageComBridge::new(
        Arc::clone(&vfs),
        Some(Arc::clone(&threading)),
        Some(Arc::clone(&d3d12_com)),
        recorder.clone(),
    );
    let input_runtime = Arc::new(InputRuntime::new());
    assert!(input_runtime.set_connected(0, false));
    let audio_input_com = bridge(recorder.clone(), Arc::clone(&input_runtime));
    let peb = GuestPeb::new(
        0x1_4000_0000,
        r"T:\catalog_probe.exe",
        "catalog_probe.exe",
        PROCESS_HEAP_HANDLE,
    );
    let cmdline_a = Pin::new(b"catalog_probe.exe\0".to_vec().into_boxed_slice());
    let cmdline_w = Pin::new(to_wide_z("catalog_probe.exe").into_boxed_slice());
    let exe_c = Pin::new(b"catalog_probe.exe\0".to_vec().into_boxed_slice());
    let exe_w = Pin::new(to_wide_z("catalog_probe.exe").into_boxed_slice());
    let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
    let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
    let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
    let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
    let crt_data = build_crt_data(&CrtDataInit {
        cmdline_a: &cmdline_a,
        cmdline_w: &cmdline_w,
        exe_cstr: &exe_c,
        exe_wstr: &exe_w,
        argc: 1,
        argv_ptrs: &argv_ptrs,
        argv_w_ptrs: &argv_w_ptrs,
        env_ptrs_a: &env_ptrs_a,
        env_ptrs_w: &env_ptrs_w,
    });
    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();

    let env = Arc::new(LinuxExecEnv {
        recorder,
        live_gpu: false,
        guest_base: 0x1_4000_0000,
        guest_size: 0x4000,
        guest_entry_va: 0x1_4000_1000,
        guest_sections: Vec::new(),
        guest_exe_path: r"T:\catalog_probe.exe".to_owned(),
        peb,
        tls_template: None,
        tls_callback_vas: Vec::new(),
        cmdline_a,
        cmdline_w,
        _exe_w: exe_w,
        argv_cstrs: vec![exe_c],
        _argv_wstrs: Vec::new(),
        argv_ptrs: Mutex::new(argv_ptrs),
        argv_w_ptrs: Mutex::new(argv_w_ptrs),
        _env_cstrs: Vec::new(),
        _env_wstrs: Vec::new(),
        _env_ptrs_a: env_ptrs_a,
        _env_ptrs_w: env_ptrs_w,
        env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
        env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
        crt_data,
        next_handle,
        sys_services: Arc::new(SysServicesRuntime::new(
            Arc::new(AtomicU64::new(0x8000_0000)),
            Arc::clone(&threading),
        )),
        threading,
        async_io,
        vfs,
        sandbox_c_root: None,
        guest_cwd: Mutex::new("T:\\".to_owned()),
        windows: Arc::new(WindowRuntime::new()),
        winsock: Arc::new(WinsockSandbox::new()),
        d3d12_com,
        dstorage_com,
        audio_input_com,
        input_runtime,
        vmem_regions: Mutex::new(BTreeMap::new()),
        file_mappings: Mutex::new(BTreeMap::new()),
        mapped_views: Mutex::new(BTreeMap::new()),
        crt_fds: Mutex::new(BTreeMap::new()),
        crt_streams: Mutex::new(BTreeMap::new()),
        crt_stdin: Mutex::new(CrtStdinState::default()),
        next_wait_reg: AtomicU64::new(0x7800_0001),
        wait_regs: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        conpty_bridges: Mutex::new(BTreeMap::new()),
        conpty_children: Mutex::new(BTreeMap::new()),
        conpty_child_threads: Mutex::new(BTreeSet::new()),
        iocp_file_keys: Mutex::new(BTreeMap::new()),
        toolhelp_snapshots: Mutex::new(BTreeMap::new()),
        stack_guarantee: AtomicU32::new(0x2000),
        find_handles: Mutex::new(BTreeMap::new()),
        crit_secs: Mutex::new(BTreeMap::new()),
        window_classes: Mutex::new(BTreeMap::new()),
        atom_to_wndproc: Mutex::new(BTreeMap::new()),
        hwnd_procs: Mutex::new(BTreeMap::new()),
        window_long_ptrs: Mutex::new(BTreeMap::new()),
        dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
        getenv_cache: Mutex::new(BTreeMap::new()),
        wgetenv_cache: Mutex::new(BTreeMap::new()),
        named_events: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        pointer_lock: None,
        next_class_atom: AtomicU32::new(0xC001),
        suspended_threads: Mutex::new(BTreeMap::new()),
        thread_os_tids: Mutex::new(BTreeMap::new()),
        fiber_contexts: Mutex::new(BTreeMap::new()),
        named_semaphores: Mutex::new(BTreeMap::new()),
        next_tp_work: AtomicU64::new(0xC900_0001),
        tp_works: Mutex::new(BTreeMap::new()),
        terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
        active_workers: (Mutex::new(0), Condvar::new()),
        seh_dispatch: Arc::new(SehDispatcher::new()),
        hle_thunks: Mutex::new(BTreeMap::new()),
        synthetic_hmods: Mutex::new(synthetic_hmods),
        hmod_to_canonical: Mutex::new(hmod_to_canonical),
        plugins: None,
        plugin_provided_imports: AtomicUsize::new(0),
        next_plugin_hmod: AtomicU64::new(0x0000_7FFE_5000_0000),
        loaded_guest_modules: Mutex::new(BTreeMap::new()),
        loading_guest_dlls: Mutex::new(BTreeSet::new()),
        last_dll_load_error: Mutex::new(None),
        last_delay_load_error: Mutex::new(None),
        next_dll_tls_index: AtomicU32::new(1),
        dll_tls_templates: Mutex::new(Vec::new()),
        guest_veh_handles: Mutex::new(Vec::new()),
        guest_onexit_callbacks: Mutex::new(Vec::new()),
        thread_local_atexit_cb: Mutex::new(0),
        guest_signal_handlers: Mutex::new(BTreeMap::new()),
        counters: Mutex::new(Vec::new()),
        rand_seed: AtomicU32::new(1),
        dynamic_load_library_calls: AtomicU64::new(0),
        dynamic_get_proc_address_calls: AtomicU64::new(0),
        guest_exited: AtomicBool::new(false),
        guest_exit_code: AtomicU32::new(0),
        exit_via: Mutex::new("EntryReturn".to_owned()),
    });

    let mut arena =
        ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
    {
        let mut thunks = env
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            let target = hle_target_addr_for(&env, dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
            let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
            let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
            thunks.insert((dll.to_owned(), sym.to_owned()), addr);
        }
    }
    arena.finalize_rx().expect("finalize RX");

    (env, arena)
}

#[test]
fn linux64_catalog_resolves_and_invokes_xinput_d3dcompiler_version_and_bcrypt_thunks() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let (env, _arena) = xinput_catalog_fixture(|recorder, input| {
        AudioInputComBridge::with_hardware_polling(recorder, input, false)
    });

    let os_ext = al_hle::win64_os_ext::default_os_ext();
    os_ext.attach_vfs(Arc::clone(&env.vfs));
    os_ext.attach_recorder(Arc::new(env.recorder.clone()));
    os_ext.attach_threading(Arc::clone(&env.threading));
    os_ext.attach_windows(Arc::clone(&env.windows));
    os_ext
        .xinput_ext
        .attach_linux_guest(Arc::clone(&env.audio_input_com), env.recorder.clone());
    let _guest_thread = GuestThreadGuard::enter(&env.input_runtime, true);
    os_ext.attach_last_error_setter(Some(set_last_error));

    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let hle_lookup = LinuxHleLookup { env: &env };
    let guests = env.snapshot_guest_export_records();
    for (dll, sym) in [
        ("xinput1_4.dll", "XInputGetState"),
        ("xinput1_3.dll", "XInputEnable"),
        ("xinput9_1_0.dll", "XInputGetState"),
        ("d3dcompiler_47.dll", "D3DReflect"),
        ("d3dcompiler_46.dll", "D3DStripShader"),
        ("d3dcompiler_43.dll", "D3DCreateBlob"),
        ("version.dll", "GetFileVersionInfoSizeW"),
        ("version.dll", "GetFileVersionInfoW"),
        ("version.dll", "VerQueryValueW"),
        ("bcrypt.dll", "BCryptOpenAlgorithmProvider"),
        ("bcrypt.dll", "BCryptHashData"),
        ("bcrypt.dll", "BCryptCloseAlgorithmProvider"),
    ] {
        let resolved = resolve_runtime_export(
            ExportLookupStart::SyntheticHle(dll),
            &ForwardedSymbol::Name(sym.to_owned()),
            &guests,
            synthetic_hle_forwarders(),
            &hle_lookup,
        )
        .unwrap_or_else(|e| panic!("resolve_runtime_export({dll}!{sym}) failed: {e:?}"));
        assert_eq!(resolved.hops(), 0);
        assert_ne!(resolved.address(), 0);
        assert_eq!(
            Some(resolved.address()),
            env.hle_thunk_exact_for(dll, sym),
            "{dll}!{sym} should resolve to pre-emitted RX thunk"
        );
    }

    unsafe {
        let h_xinput = hle_load_library_a(c"xinput1_4.dll".as_ptr().cast());
        let h_xinput13 = hle_load_library_a(c"xinput1_3.dll".as_ptr().cast());
        let h_d3dc = hle_load_library_a(c"d3dcompiler_46.dll".as_ptr().cast());
        let h_d3dc43 = hle_load_library_a(c"d3dcompiler_43.dll".as_ptr().cast());
        let h_ver = hle_load_library_a(c"version.dll".as_ptr().cast());
        let h_bcrypt = hle_load_library_a(c"bcrypt.dll".as_ptr().cast());
        assert!(
            !h_xinput.is_null()
                && !h_xinput13.is_null()
                && !h_d3dc.is_null()
                && !h_d3dc43.is_null()
                && !h_ver.is_null()
                && !h_bcrypt.is_null()
        );

        let p_xinput_get_state = hle_get_proc_address(h_xinput, c"XInputGetState".as_ptr().cast());
        let p_xinput_enable = hle_get_proc_address(h_xinput13, c"XInputEnable".as_ptr().cast());
        let p_d3d_create_blob = hle_get_proc_address(h_d3dc43, c"D3DCreateBlob".as_ptr().cast());
        let p_d3d_strip = hle_get_proc_address(h_d3dc, c"D3DStripShader".as_ptr().cast());
        let p_ver_size = hle_get_proc_address(h_ver, c"GetFileVersionInfoSizeW".as_ptr().cast());
        let p_bcrypt_open =
            hle_get_proc_address(h_bcrypt, c"BCryptOpenAlgorithmProvider".as_ptr().cast());
        let p_bcrypt_close =
            hle_get_proc_address(h_bcrypt, c"BCryptCloseAlgorithmProvider".as_ptr().cast());

        assert!(!p_xinput_get_state.is_null());
        assert!(!p_xinput_enable.is_null());
        assert!(!p_d3d_create_blob.is_null());
        assert!(!p_d3d_strip.is_null());
        assert!(!p_ver_size.is_null());
        assert!(!p_bcrypt_open.is_null());
        assert!(!p_bcrypt_close.is_null());

        let f_xinput_get_state: unsafe extern "win64" fn(u32, *mut RawXInputState) -> u32 =
            std::mem::transmute(p_xinput_get_state);
        let mut xstate = RawXInputState::default();
        assert_eq!(f_xinput_get_state(0, &mut xstate), 1167);

        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_capabilities
        let address = hle_get_proc_address(h_xinput, c"XInputGetCapabilities".as_ptr().cast());
        assert!(!address.is_null());
        let get_caps: unsafe extern "win64" fn(u32, u32, *mut u8) -> u32 =
            std::mem::transmute(address);
        let mut buffer = [0xAAu8; 22];
        let out = buffer.as_mut_ptr().add(1);
        assert_eq!(get_caps(0, 0, out), al_hle::ERROR_DEVICE_NOT_CONNECTED);
        assert_eq!(buffer, [0xAA; 22]);
        assert!(env.input_runtime.set_connected(0, true));
        assert_eq!(get_caps(0, 0, ptr::null_mut()), ERROR_INVALID_PARAMETER);
        assert_eq!(get_caps(0, 1, out), 0);
        assert_eq!(
            buffer,
            [
                0xAA, // leading guard
                1, 1, 0, 0, // type, subtype, flags
                0xFF, 0xF3, 0xFF, 0xFF, // buttons and triggers
                0xFF, 0x7F, 0xFF, 0x7F, 0xFF, 0x7F, 0xFF, 0x7F, // sticks
                0xFF, 0xFF, 0xFF, 0xFF, // motors
                0xAA, // trailing guard
            ]
        );

        let f_xinput_enable: unsafe extern "win64" fn(i32) = std::mem::transmute(p_xinput_enable);
        f_xinput_enable(1);

        let f_bcrypt_open: unsafe extern "win64" fn(
            *mut *mut c_void,
            *const u16,
            *const u16,
            u32,
        ) -> i32 = std::mem::transmute(p_bcrypt_open);
        let f_bcrypt_close: unsafe extern "win64" fn(*mut c_void, u32) -> i32 =
            std::mem::transmute(p_bcrypt_close);
        let mut h_alg: *mut c_void = ptr::null_mut();
        let sha256_w = to_wide_z("SHA256");
        assert_eq!(
            f_bcrypt_open(&mut h_alg, sha256_w.as_ptr(), ptr::null(), 0),
            0
        );
        assert!(!h_alg.is_null());
        assert_eq!(f_bcrypt_close(h_alg, 0), 0);

        let f_create_blob: unsafe extern "win64" fn(usize, *mut *mut c_void) -> i32 =
            std::mem::transmute(p_d3d_create_blob);
        let mut blob: *mut c_void = ptr::null_mut();
        assert_eq!(f_create_blob(32, &mut blob), 0);
        assert!(!blob.is_null());
        let vtbl = *(blob as *const *const *const c_void);
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*vtbl.add(2));
        assert_eq!(release(blob), 0);

        let f_ver_size: unsafe extern "win64" fn(*const u16, *mut u32) -> u32 =
            std::mem::transmute(p_ver_size);
        let missing_w = to_wide_z(r"T:\missing.dll");
        assert_eq!(f_ver_size(missing_w.as_ptr(), ptr::null_mut()), 0);
    }

    let counters = env
        .counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let count_for = |dll: &str, sym: &str| -> u64 {
        counters
            .iter()
            .find(|c| c.dll_name == dll && c.symbol_name == sym)
            .map_or(0, |c| c.counter.load(Ordering::Relaxed))
    };
    assert_eq!(count_for("xinput1_4.dll", "XInputGetState"), 1);
    assert_eq!(count_for("xinput1_3.dll", "XInputEnable"), 1);
    assert_eq!(count_for("d3dcompiler_43.dll", "D3DCreateBlob"), 1);
    assert_eq!(count_for("version.dll", "GetFileVersionInfoSizeW"), 1);
    assert_eq!(count_for("bcrypt.dll", "BCryptOpenAlgorithmProvider"), 1);
    assert_eq!(count_for("bcrypt.dll", "BCryptCloseAlgorithmProvider"), 1);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn build_single_rcdata_rsrc_section(rsrc_rva: u32, res_id: u32, payload: &[u8]) -> Vec<u8> {
    let mut rsrc = Vec::with_capacity(96 + payload.len());
    let write_dir_hdr = |buf: &mut Vec<u8>| {
        buf.extend_from_slice(&[0u8; 12]);
        buf.extend_from_slice(&0u16.to_le_bytes()); // NumberOfNamedEntries
        buf.extend_from_slice(&1u16.to_le_bytes()); // NumberOfIdEntries
    };
    let write_entry = |buf: &mut Vec<u8>, id: u32, offset: u32| {
        buf.extend_from_slice(&id.to_le_bytes());
        buf.extend_from_slice(&offset.to_le_bytes());
    };
    // Root dir (0..24) -> Name dir (24..48) -> Lang dir (48..72) -> Data entry (72..88) -> Payload (88..)
    write_dir_hdr(&mut rsrc);
    write_entry(&mut rsrc, 10, 0x8000_0000 | 24); // RT_RCDATA = 10
    write_dir_hdr(&mut rsrc);
    write_entry(&mut rsrc, res_id, 0x8000_0000 | 48);
    write_dir_hdr(&mut rsrc);
    write_entry(&mut rsrc, 0x0409, 72);
    rsrc.extend_from_slice(&(rsrc_rva + 88).to_le_bytes());
    rsrc.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    rsrc.extend_from_slice(&65001u32.to_le_bytes());
    rsrc.extend_from_slice(&0u32.to_le_bytes());
    rsrc.extend_from_slice(payload);
    rsrc
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn build_minimal_dll_pe64(rsrc_payload: Option<(u32, &[u8])>) -> Vec<u8> {
    use al_loader::resources::IMAGE_DIRECTORY_ENTRY_RESOURCE;
    use al_loader::{
        IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
        IMAGE_NT_SIGNATURE,
    };

    let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };

    let has_rsrc = rsrc_payload.is_some();
    let num_sections: u16 = if has_rsrc { 2 } else { 1 };
    let rsrc_bytes = rsrc_payload
        .map(|(id, data)| build_single_rcdata_rsrc_section(0x2000, id, data))
        .unwrap_or_default();
    let rsrc_raw_size = if has_rsrc {
        rsrc_bytes.len().div_ceil(0x200) * 0x200
    } else {
        0
    };
    let size_of_image = if has_rsrc { 0x3000u32 } else { 0x2000u32 };
    let mut pe = vec![0u8; 0x600 + rsrc_raw_size];

    write_u16(&mut pe, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut pe, 0x3C, 0x80);
    write_u32(&mut pe, 0x80, IMAGE_NT_SIGNATURE);
    let coff = 0x84;
    write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut pe, coff + 2, num_sections);
    write_u16(&mut pe, coff + 16, 240);
    write_u16(&mut pe, coff + 18, 0x2022); // IMAGE_FILE_DLL

    let opt = coff + 20;
    write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut pe, opt + 4, 0x200);
    write_u32(&mut pe, opt + 16, 0x1000);
    write_u64(&mut pe, opt + 24, 0x0001_8000_0000);
    write_u32(&mut pe, opt + 32, 0x1000);
    write_u32(&mut pe, opt + 36, 0x200);
    write_u32(&mut pe, opt + 56, size_of_image);
    write_u32(&mut pe, opt + 60, 0x400);
    write_u16(&mut pe, opt + 68, 3);
    write_u16(&mut pe, opt + 70, 0x0140);
    write_u32(&mut pe, opt + 108, 16);

    if has_rsrc {
        let dd = opt + 112;
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8, 0x2000);
        write_u32(
            &mut pe,
            dd + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8 + 4,
            rsrc_bytes.len() as u32,
        );
    }

    let sec0 = opt + 240;
    pe[sec0..sec0 + 5].copy_from_slice(b".text");
    write_u32(&mut pe, sec0 + 8, 0x200);
    write_u32(&mut pe, sec0 + 12, 0x1000);
    write_u32(&mut pe, sec0 + 16, 0x200);
    write_u32(&mut pe, sec0 + 20, 0x400);
    write_u32(&mut pe, sec0 + 36, 0x6000_0020);
    // mov eax, 1; ret
    pe[0x400..0x406].copy_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);

    if has_rsrc {
        let sec1 = sec0 + 40;
        pe[sec1..sec1 + 5].copy_from_slice(b".rsrc");
        write_u32(&mut pe, sec1 + 8, rsrc_bytes.len().max(0x200) as u32);
        write_u32(&mut pe, sec1 + 12, 0x2000);
        write_u32(&mut pe, sec1 + 16, rsrc_raw_size as u32);
        write_u32(&mut pe, sec1 + 20, 0x600);
        write_u32(&mut pe, sec1 + 36, 0x4000_0040);
        pe[0x600..0x600 + rsrc_bytes.len()].copy_from_slice(&rsrc_bytes);
    }
    pe
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux64_kernel32_rsrc_resolves_thunks_and_loads_primary_and_dll_resources() {
    use al_hle::win64_os_ext::kernel32_rsrc::{ResourceDirectory, ResourceDirectoryItem};
    use al_loader::resources::ResourceId;

    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            let os_ext = al_hle::win64_os_ext::default_os_ext();
            os_ext.kernel32_rsrc.clear();
            os_ext.detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let rsrc_syms = [
        "FindResourceA",
        "FindResourceW",
        "FindResourceExA",
        "FindResourceExW",
        "LoadResource",
        "SizeofResource",
        "LockResource",
        "FreeResource",
        "EnumResourceNamesW",
    ];

    // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and includes all 9 resource symbols.
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }
    for sym in rsrc_syms {
        assert!(
            seen.contains(&("kernel32.dll", sym)),
            "missing (kernel32.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        assert!(
            seen.contains(&("kernelbase.dll", sym)),
            "missing (kernelbase.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
    }

    let dir = std::env::temp_dir().join(format!("al_entry110_rsrc_unit_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    fs::write(
        dir.join("rsrc_mod.dll"),
        build_minimal_dll_pe64(Some((77, b"DLL_RSRC_OK"))),
    )
    .expect("write rsrc_mod.dll");
    fs::write(dir.join("no_rsrc_mod.dll"), build_minimal_dll_pe64(None))
        .expect("write no_rsrc_mod.dll");

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "entry110-linux64-rsrc-unit",
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
    let async_io = Arc::new(AsyncIoManager::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
    vfs.mount_root("T:\\", &dir).expect("mount T:\\");
    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let d3d12_com = D3D12ComBridge::new(
        caps,
        budget,
        None,
        Some(Arc::clone(&threading)),
        recorder.clone(),
    )
    .expect("d3d12 bridge");
    let dstorage_com = DStorageComBridge::new(
        Arc::clone(&vfs),
        Some(Arc::clone(&threading)),
        Some(Arc::clone(&d3d12_com)),
        recorder.clone(),
    );
    let input_runtime = Arc::new(InputRuntime::new());
    let audio_input_com = AudioInputComBridge::with_hardware_polling(
        recorder.clone(),
        Arc::clone(&input_runtime),
        false,
    );
    let peb = GuestPeb::new(
        0x1_4000_0000,
        r"T:\rsrc_probe.exe",
        "rsrc_probe.exe",
        PROCESS_HEAP_HANDLE,
    );
    let cmdline_a = Pin::new(b"rsrc_probe.exe\0".to_vec().into_boxed_slice());
    let cmdline_w = Pin::new(to_wide_z("rsrc_probe.exe").into_boxed_slice());
    let exe_c = Pin::new(b"rsrc_probe.exe\0".to_vec().into_boxed_slice());
    let exe_w = Pin::new(to_wide_z("rsrc_probe.exe").into_boxed_slice());
    let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
    let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
    let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
    let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
    let crt_data = build_crt_data(&CrtDataInit {
        cmdline_a: &cmdline_a,
        cmdline_w: &cmdline_w,
        exe_cstr: &exe_c,
        exe_wstr: &exe_w,
        argc: 1,
        argv_ptrs: &argv_ptrs,
        argv_w_ptrs: &argv_w_ptrs,
        env_ptrs_a: &env_ptrs_a,
        env_ptrs_w: &env_ptrs_w,
    });
    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();

    let env = Arc::new(LinuxExecEnv {
        recorder,
        live_gpu: false,
        guest_base: 0x1_4000_0000,
        guest_size: 0x4000,
        guest_entry_va: 0x1_4000_1000,
        guest_sections: Vec::new(),
        guest_exe_path: dir.join("rsrc_probe.exe").to_string_lossy().into_owned(),
        peb,
        tls_template: None,
        tls_callback_vas: Vec::new(),
        cmdline_a,
        cmdline_w,
        _exe_w: exe_w,
        argv_cstrs: vec![exe_c],
        _argv_wstrs: Vec::new(),
        argv_ptrs: Mutex::new(argv_ptrs),
        argv_w_ptrs: Mutex::new(argv_w_ptrs),
        _env_cstrs: Vec::new(),
        _env_wstrs: Vec::new(),
        _env_ptrs_a: env_ptrs_a,
        _env_ptrs_w: env_ptrs_w,
        env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
        env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
        crt_data,
        next_handle,
        sys_services: Arc::new(SysServicesRuntime::new(
            Arc::new(AtomicU64::new(0x8000_0000)),
            Arc::clone(&threading),
        )),
        threading,
        async_io,
        vfs,
        sandbox_c_root: None,
        guest_cwd: Mutex::new("T:\\".to_owned()),
        windows: Arc::new(WindowRuntime::new()),
        winsock: Arc::new(WinsockSandbox::new()),
        d3d12_com,
        dstorage_com,
        audio_input_com,
        input_runtime,
        vmem_regions: Mutex::new(BTreeMap::new()),
        file_mappings: Mutex::new(BTreeMap::new()),
        mapped_views: Mutex::new(BTreeMap::new()),
        crt_fds: Mutex::new(BTreeMap::new()),
        crt_streams: Mutex::new(BTreeMap::new()),
        crt_stdin: Mutex::new(CrtStdinState::default()),
        next_wait_reg: AtomicU64::new(0x7800_0001),
        wait_regs: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        conpty_bridges: Mutex::new(BTreeMap::new()),
        conpty_children: Mutex::new(BTreeMap::new()),
        conpty_child_threads: Mutex::new(BTreeSet::new()),
        iocp_file_keys: Mutex::new(BTreeMap::new()),
        toolhelp_snapshots: Mutex::new(BTreeMap::new()),
        stack_guarantee: AtomicU32::new(0x2000),
        find_handles: Mutex::new(BTreeMap::new()),
        crit_secs: Mutex::new(BTreeMap::new()),
        window_classes: Mutex::new(BTreeMap::new()),
        atom_to_wndproc: Mutex::new(BTreeMap::new()),
        hwnd_procs: Mutex::new(BTreeMap::new()),
        window_long_ptrs: Mutex::new(BTreeMap::new()),
        dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
        getenv_cache: Mutex::new(BTreeMap::new()),
        wgetenv_cache: Mutex::new(BTreeMap::new()),
        named_events: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        pointer_lock: None,
        next_class_atom: AtomicU32::new(0xC001),
        suspended_threads: Mutex::new(BTreeMap::new()),
        thread_os_tids: Mutex::new(BTreeMap::new()),
        fiber_contexts: Mutex::new(BTreeMap::new()),
        named_semaphores: Mutex::new(BTreeMap::new()),
        next_tp_work: AtomicU64::new(0xC900_0001),
        tp_works: Mutex::new(BTreeMap::new()),
        terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
        active_workers: (Mutex::new(0), Condvar::new()),
        seh_dispatch: Arc::new(SehDispatcher::new()),
        hle_thunks: Mutex::new(BTreeMap::new()),
        synthetic_hmods: Mutex::new(synthetic_hmods),
        hmod_to_canonical: Mutex::new(hmod_to_canonical),
        plugins: None,
        plugin_provided_imports: AtomicUsize::new(0),
        next_plugin_hmod: AtomicU64::new(0x0000_7FFE_5000_0000),
        loaded_guest_modules: Mutex::new(BTreeMap::new()),
        loading_guest_dlls: Mutex::new(BTreeSet::new()),
        last_dll_load_error: Mutex::new(None),
        last_delay_load_error: Mutex::new(None),
        next_dll_tls_index: AtomicU32::new(1),
        dll_tls_templates: Mutex::new(Vec::new()),
        guest_veh_handles: Mutex::new(Vec::new()),
        guest_onexit_callbacks: Mutex::new(Vec::new()),
        thread_local_atexit_cb: Mutex::new(0),
        guest_signal_handlers: Mutex::new(BTreeMap::new()),
        counters: Mutex::new(Vec::new()),
        rand_seed: AtomicU32::new(1),
        dynamic_load_library_calls: AtomicU64::new(0),
        dynamic_get_proc_address_calls: AtomicU64::new(0),
        guest_exited: AtomicBool::new(false),
        guest_exit_code: AtomicU32::new(0),
        exit_via: Mutex::new("EntryReturn".to_owned()),
    });

    let mut arena =
        ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
    {
        let mut thunks = env
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            let target = hle_target_addr_for(&env, dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
            let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
            let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
            thunks.insert((dll.to_owned(), sym.to_owned()), addr);
        }
    }
    arena.finalize_rx().expect("finalize RX");

    let os_ext = al_hle::win64_os_ext::default_os_ext();
    os_ext.kernel32_rsrc.clear();
    os_ext.attach_vfs(Arc::clone(&env.vfs));
    os_ext.attach_recorder(Arc::new(env.recorder.clone()));
    os_ext.attach_threading(Arc::clone(&env.threading));
    os_ext.attach_windows(Arc::clone(&env.windows));
    os_ext.attach_input(Arc::clone(&env.input_runtime));
    os_ext.attach_last_error_setter(Some(set_last_error));

    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    // 2. Verify all 9 kernel32.dll resource symbols resolve to non-null RX thunks.
    let hle_lookup = LinuxHleLookup { env: &env };
    let guests = env.snapshot_guest_export_records();
    for sym in rsrc_syms {
        let resolved = resolve_runtime_export(
            ExportLookupStart::SyntheticHle("kernel32.dll"),
            &ForwardedSymbol::Name(sym.to_owned()),
            &guests,
            synthetic_hle_forwarders(),
            &hle_lookup,
        )
        .unwrap_or_else(|e| panic!("resolve_runtime_export(kernel32.dll!{sym}) failed: {e:?}"));
        assert_eq!(resolved.hops(), 0);
        assert_ne!(resolved.address(), 0);
        assert_eq!(
            Some(resolved.address()),
            env.hle_thunk_exact_for("kernel32.dll", sym),
            "kernel32.dll!{sym} should resolve to pre-emitted RX thunk"
        );
    }

    // 3. Register primary `.rsrc` and verify FindResourceW(hModule=0)/Load/Sizeof/Lock/Free.
    let primary_payload = b"HELLO_LINUX64_RSRC";
    os_ext.kernel32_rsrc.register_directory(
        env.guest_base as usize,
        ResourceDirectory::from_entries(vec![ResourceDirectoryItem {
            res_type: ResourceId::Id(10),
            res_name: ResourceId::Id(42),
            language: 0x0409,
            code_page: 65001,
            data: primary_payload.to_vec(),
        }]),
    );
    os_ext
        .kernel32_rsrc
        .set_primary_module(env.guest_base as usize);

    unsafe {
        let h_k32 = hle_load_library_a(c"kernel32.dll".as_ptr().cast());
        assert!(!h_k32.is_null());

        let p_find_w = hle_get_proc_address(h_k32, c"FindResourceW".as_ptr().cast());
        let p_load = hle_get_proc_address(h_k32, c"LoadResource".as_ptr().cast());
        let p_sizeof = hle_get_proc_address(h_k32, c"SizeofResource".as_ptr().cast());
        let p_lock = hle_get_proc_address(h_k32, c"LockResource".as_ptr().cast());
        let p_free = hle_get_proc_address(h_k32, c"FreeResource".as_ptr().cast());
        assert!(
            !p_find_w.is_null()
                && !p_load.is_null()
                && !p_sizeof.is_null()
                && !p_lock.is_null()
                && !p_free.is_null()
        );

        let find_resource_w: unsafe extern "win64" fn(usize, *const u16, *const u16) -> usize =
            std::mem::transmute(p_find_w);
        let load_resource: unsafe extern "win64" fn(usize, usize) -> usize =
            std::mem::transmute(p_load);
        let sizeof_resource: unsafe extern "win64" fn(usize, usize) -> u32 =
            std::mem::transmute(p_sizeof);
        let lock_resource: unsafe extern "win64" fn(usize) -> *const u8 =
            std::mem::transmute(p_lock);
        let free_resource: unsafe extern "win64" fn(usize) -> i32 = std::mem::transmute(p_free);

        let h_res = find_resource_w(0, 42usize as *const u16, 10usize as *const u16);
        assert_ne!(h_res, 0);
        let size = sizeof_resource(0, h_res);
        assert_eq!(size as usize, primary_payload.len());
        let h_global = load_resource(0, h_res);
        assert_ne!(h_global, 0);
        let ptr = lock_resource(h_global);
        assert!(!ptr.is_null());
        let actual = std::slice::from_raw_parts(ptr, size as usize);
        assert_eq!(actual, primary_payload);
        assert_eq!(free_resource(h_global), 0);

        // Missing resource must return 0.
        assert_eq!(
            find_resource_w(0, 999usize as *const u16, 10usize as *const u16),
            0
        );

        // 4. Dynamic guest DLL `.rsrc` registration, refcounting, and unregistration.
        let h_dll_1 = hle_load_library_a(c"rsrc_mod.dll".as_ptr().cast());
        let h_dll_2 = hle_load_library_a(c"rsrc_mod.dll".as_ptr().cast());
        assert!(!h_dll_1.is_null());
        assert_eq!(h_dll_1, h_dll_2);

        let h_dll_res = find_resource_w(
            h_dll_1 as usize,
            77usize as *const u16,
            10usize as *const u16,
        );
        assert_ne!(h_dll_res, 0);
        let dll_size = sizeof_resource(h_dll_1 as usize, h_dll_res);
        assert_eq!(dll_size as usize, b"DLL_RSRC_OK".len());
        let h_dll_global = load_resource(h_dll_1 as usize, h_dll_res);
        assert_ne!(h_dll_global, 0);
        let dll_ptr = lock_resource(h_dll_global);
        assert!(!dll_ptr.is_null());
        assert_eq!(
            std::slice::from_raw_parts(dll_ptr, dll_size as usize),
            b"DLL_RSRC_OK"
        );
        assert_eq!(free_resource(h_dll_global), 0);

        // First FreeLibrary decrements refcount from 2 to 1; .rsrc stays registered.
        assert_eq!(hle_free_library(h_dll_1), 1);
        assert_ne!(
            find_resource_w(
                h_dll_1 as usize,
                77usize as *const u16,
                10usize as *const u16
            ),
            0
        );

        // Second FreeLibrary drops refcount to 0 and unregisters .rsrc.
        assert_eq!(hle_free_library(h_dll_1), 1);
        assert_eq!(
            find_resource_w(
                h_dll_1 as usize,
                77usize as *const u16,
                10usize as *const u16
            ),
            0
        );

        // DLL without .rsrc loads, returns 0 for FindResourceW, and unloads cleanly.
        let h_no_rsrc = hle_load_library_a(c"no_rsrc_mod.dll".as_ptr().cast());
        assert!(!h_no_rsrc.is_null());
        assert_eq!(
            find_resource_w(
                h_no_rsrc as usize,
                77usize as *const u16,
                10usize as *const u16
            ),
            0
        );
        assert_eq!(hle_free_library(h_no_rsrc), 1);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux64_run_native_registers_primary_rsrc_and_clears_on_exit() {
    use al_loader::resources::IMAGE_DIRECTORY_ENTRY_RESOURCE;
    use al_loader::{
        IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
        IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    };

    let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };

    let payload = b"\x11\x22\x33\x44RSRC_EXE_OK";
    let rsrc_bytes = build_single_rcdata_rsrc_section(0x3000, 101, payload);
    let rsrc_raw_size = rsrc_bytes.len().div_ceil(0x200) * 0x200;
    let mut img = vec![0u8; 0xA00 + rsrc_raw_size];

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, 0x80);
    write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);
    let coff = 0x84;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 3);
    write_u16(&mut img, coff + 16, 240);
    write_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + 20;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 4, 0x200);
    write_u32(&mut img, opt + 16, 0x1000);
    write_u64(&mut img, opt + 24, 0x0001_4000_0000);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, 0x4000);
    write_u32(&mut img, opt + 60, 0x400);
    write_u16(&mut img, opt + 68, 3);
    write_u16(&mut img, opt + 70, 0x0140);
    write_u32(&mut img, opt + 108, 16);

    let dd = opt + 112;
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x2000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8, 0x3000);
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8 + 4,
        rsrc_bytes.len() as u32,
    );

    let sec0 = opt + 240;
    img[sec0..sec0 + 5].copy_from_slice(b".text");
    write_u32(&mut img, sec0 + 8, 0x200);
    write_u32(&mut img, sec0 + 12, 0x1000);
    write_u32(&mut img, sec0 + 16, 0x200);
    write_u32(&mut img, sec0 + 20, 0x400);
    write_u32(&mut img, sec0 + 36, 0x6000_0020);

    let sec1 = sec0 + 40;
    img[sec1..sec1 + 6].copy_from_slice(b".rdata");
    write_u32(&mut img, sec1 + 8, 0x400);
    write_u32(&mut img, sec1 + 12, 0x2000);
    write_u32(&mut img, sec1 + 16, 0x400);
    write_u32(&mut img, sec1 + 20, 0x600);
    write_u32(&mut img, sec1 + 36, 0x4000_0040);

    let sec2 = sec1 + 40;
    img[sec2..sec2 + 5].copy_from_slice(b".rsrc");
    write_u32(&mut img, sec2 + 8, rsrc_bytes.len().max(0x200) as u32);
    write_u32(&mut img, sec2 + 12, 0x3000);
    write_u32(&mut img, sec2 + 16, rsrc_raw_size as u32);
    write_u32(&mut img, sec2 + 20, 0xA00);
    write_u32(&mut img, sec2 + 36, 0x4000_0040);
    img[0xA00..0xA00 + rsrc_bytes.len()].copy_from_slice(&rsrc_bytes);

    let rdata_off = 0x600usize;
    let rdata_va = 0x2000u32;
    let syms = [
        "FindResourceW",
        "SizeofResource",
        "LoadResource",
        "LockResource",
        "FreeResource",
        "ExitProcess",
    ];
    let ilt_off = 0x40usize;
    let iat_off = 0x80usize;
    let mut cursor = 0xC0usize;
    let dll_name_rva = rdata_va + cursor as u32;
    img[rdata_off + cursor..rdata_off + cursor + 13].copy_from_slice(b"KERNEL32.dll\0");
    cursor += 14;

    write_u32(&mut img, rdata_off, rdata_va + ilt_off as u32);
    write_u32(&mut img, rdata_off + 12, dll_name_rva);
    write_u32(&mut img, rdata_off + 16, rdata_va + iat_off as u32);

    let mut iat_rvas = BTreeMap::new();
    for (idx, sym) in syms.iter().enumerate() {
        if cursor % 2 != 0 {
            cursor += 1;
        }
        let hint_name_rva = rdata_va + cursor as u32;
        write_u16(&mut img, rdata_off + cursor, 0);
        cursor += 2;
        img[rdata_off + cursor..rdata_off + cursor + sym.len()].copy_from_slice(sym.as_bytes());
        img[rdata_off + cursor + sym.len()] = 0;
        cursor += sym.len() + 1;
        write_u64(
            &mut img,
            rdata_off + ilt_off + idx * 8,
            u64::from(hint_name_rva),
        );
        write_u64(
            &mut img,
            rdata_off + iat_off + idx * 8,
            u64::from(hint_name_rva),
        );
        iat_rvas.insert(*sym, rdata_va + (iat_off + idx * 8) as u32);
    }

    let text_va = 0x1000u32;
    let mut code = Vec::new();
    let mut fails: Vec<(usize, u32)> = Vec::new();
    let emit_rip = |buf: &mut Vec<u8>, prefix: &[u8], target_rva: u32| {
        buf.extend_from_slice(prefix);
        let next_rip = text_va + buf.len() as u32 + 4;
        let disp = (target_rva as i64 - next_rip as i64) as i32;
        buf.extend_from_slice(&disp.to_le_bytes());
    };
    let emit_jcc_fail = |buf: &mut Vec<u8>, fails: &mut Vec<(usize, u32)>, cc: u8, err: u32| {
        buf.extend_from_slice(&[0x0F, cc, 0, 0, 0, 0]);
        fails.push((buf.len() - 4, err));
    };

    // push rbp; push rbx; push r12; sub rsp, 0x20
    code.extend_from_slice(&[0x55, 0x53, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x20]);

    // FindResourceW(0, 101, 10) -> rbx
    code.extend_from_slice(&[0x31, 0xC9, 0xBA, 101, 0, 0, 0, 0x41, 0xB8, 10, 0, 0, 0]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["FindResourceW"]);
    code.extend_from_slice(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]);
    emit_jcc_fail(&mut code, &mut fails, 0x84, 1);

    // SizeofResource(0, rbx) -> r12d (expect 15)
    code.extend_from_slice(&[0x31, 0xC9, 0x48, 0x89, 0xDA]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["SizeofResource"]);
    code.extend_from_slice(&[0x41, 0x89, 0xC4, 0x83, 0xF8, payload.len() as u8]);
    emit_jcc_fail(&mut code, &mut fails, 0x85, 2);

    // LoadResource(0, rbx) -> rbx
    code.extend_from_slice(&[0x31, 0xC9, 0x48, 0x89, 0xDA]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["LoadResource"]);
    code.extend_from_slice(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]);
    emit_jcc_fail(&mut code, &mut fails, 0x84, 3);

    // LockResource(rbx) -> check first 4 bytes == 0x44332211
    code.extend_from_slice(&[0x48, 0x89, 0xD9]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["LockResource"]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    emit_jcc_fail(&mut code, &mut fails, 0x84, 4);
    code.extend_from_slice(&[0x81, 0x38, 0x11, 0x22, 0x33, 0x44]);
    emit_jcc_fail(&mut code, &mut fails, 0x85, 5);

    // FreeResource(rbx) -> expect 0
    code.extend_from_slice(&[0x48, 0x89, 0xD9]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["FreeResource"]);
    code.extend_from_slice(&[0x85, 0xC0]);
    emit_jcc_fail(&mut code, &mut fails, 0x85, 6);

    // FindResourceW(0, 999, 10) -> expect 0
    code.extend_from_slice(&[
        0x31, 0xC9, 0xBA, 0xE7, 0x03, 0x00, 0x00, 0x41, 0xB8, 10, 0, 0, 0,
    ]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["FindResourceW"]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    emit_jcc_fail(&mut code, &mut fails, 0x85, 7);

    // ExitProcess(r12d)
    code.extend_from_slice(&[0x44, 0x89, 0xE1]);
    emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["ExitProcess"]);

    for (imm_off, err_code) in fails {
        let target_rva = text_va + code.len() as u32;
        let next_rip = text_va + (imm_off as u32) + 4;
        let disp = (target_rva as i64 - next_rip as i64) as i32;
        code[imm_off..imm_off + 4].copy_from_slice(&disp.to_le_bytes());
        code.push(0xB9);
        code.extend_from_slice(&err_code.to_le_bytes());
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["ExitProcess"]);
    }

    assert!(code.len() <= 0x200);
    img[0x400..0x400 + code.len()].copy_from_slice(&code);

    let cfg = ExternalExecConfig {
        live_gpu: false,
        host_dx_passthrough: false,
        ..ExternalExecConfig::default()
    };
    let rep = crate::external_exec::execute_external_pe64_bytes(
        &img,
        "entry110_rsrc_e2e.exe",
        "entry110_rsrc_e2e.exe",
        &cfg,
    )
    .expect("Linux64 PE64 primary .rsrc execution succeeds");
    assert!(rep.native_executed);
    assert_eq!(rep.guest_exit_code, payload.len() as u32);
    assert_eq!(rep.wx_violations, 0);
    assert_eq!(rep.inspection.linux_unresolved_imports, 0);

    // Verify kernel32_rsrc state is cleared after run_native_linux64 exits.
    unsafe {
        assert_eq!(
            al_hle::win64_os_ext::default_os_ext()
                .kernel32_rsrc
                .find_resource_ex_w(0, 10usize as *const u16, 101usize as *const u16, 0),
            0
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux64_winhttp_resolves_thunks_and_invokes_offline_lifecycle() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ActiveEnvGuard(u32);
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext()
                .winhttp_ext
                .detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            set_last_error(self.0);
        }
    }

    let winhttp_syms = [
        "WinHttpCheckPlatform",
        "WinHttpOpen",
        "WinHttpConnect",
        "WinHttpOpenRequest",
        "WinHttpCloseHandle",
        "WinHttpSetTimeouts",
        "WinHttpSetOption",
        "WinHttpQueryOption",
        "WinHttpAddRequestHeaders",
        "WinHttpSendRequest",
        "WinHttpWriteData",
        "WinHttpReceiveResponse",
        "WinHttpQueryHeaders",
        "WinHttpQueryDataAvailable",
        "WinHttpReadData",
        "WinHttpCrackUrl",
        "WinHttpCreateUrl",
        "WinHttpGetIEProxyConfigForCurrentUser",
        "WinHttpGetDefaultProxyConfiguration",
        "WinHttpSetCredentials",
        "WinHttpQueryAuthSchemes",
        "WinHttpSetStatusCallback",
        "WinHttpGetProxyForUrl",
        "WinHttpWebSocketCompleteUpgrade",
        "WinHttpWebSocketSend",
        "WinHttpWebSocketReceive",
        "WinHttpWebSocketShutdown",
        "WinHttpWebSocketClose",
        "WinHttpWebSocketQueryCloseStatus",
    ];

    // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and resolves all winhttp.dll exports.
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }
    for sym in winhttp_syms {
        assert!(
            seen.contains(&("winhttp.dll", sym)),
            "missing (winhttp.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        assert_eq!(
            al_hle::win64_os_ext::classify_win64_os_symbol("winhttp.dll", sym),
            Some(al_hle::resolver::ImportResolution::HleImplemented),
            "expected HLE classification for winhttp.dll!{sym}"
        );
        assert_ne!(
            hle_target_addr_for_symbol("winhttp.dll", sym).unwrap_or(0),
            0,
            "expected non-null target for winhttp.dll!{sym}"
        );
    }

    assert_eq!(
        seen.iter()
            .filter(|&&(dll, _)| dll == "winhttp.dll")
            .count(),
        winhttp_syms.len(),
        "update the list when adding WinHTTP exports"
    );

    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
    assert!(
        synthetic_hmods.contains_key("winhttp.dll"),
        "missing winhttp.dll in build_default_synthetic_hmods()"
    );

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "entry112-linux64-winhttp-unit",
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
    let async_io = Arc::new(AsyncIoManager::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let d3d12_com = D3D12ComBridge::new(
        caps,
        budget,
        None,
        Some(Arc::clone(&threading)),
        recorder.clone(),
    )
    .expect("d3d12 bridge");
    let dstorage_com = DStorageComBridge::new(
        Arc::clone(&vfs),
        Some(Arc::clone(&threading)),
        Some(Arc::clone(&d3d12_com)),
        recorder.clone(),
    );
    let input_runtime = Arc::new(InputRuntime::new());
    let audio_input_com = AudioInputComBridge::with_hardware_polling(
        recorder.clone(),
        Arc::clone(&input_runtime),
        false,
    );
    let peb = GuestPeb::new(
        0x1_4000_0000,
        r"T:\winhttp_probe.exe",
        "winhttp_probe.exe",
        PROCESS_HEAP_HANDLE,
    );
    let cmdline_a = Pin::new(b"winhttp_probe.exe\0".to_vec().into_boxed_slice());
    let cmdline_w = Pin::new(to_wide_z("winhttp_probe.exe").into_boxed_slice());
    let exe_c = Pin::new(b"winhttp_probe.exe\0".to_vec().into_boxed_slice());
    let exe_w = Pin::new(to_wide_z("winhttp_probe.exe").into_boxed_slice());
    let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
    let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
    let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
    let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
    let crt_data = build_crt_data(&CrtDataInit {
        cmdline_a: &cmdline_a,
        cmdline_w: &cmdline_w,
        exe_cstr: &exe_c,
        exe_wstr: &exe_w,
        argc: 1,
        argv_ptrs: &argv_ptrs,
        argv_w_ptrs: &argv_w_ptrs,
        env_ptrs_a: &env_ptrs_a,
        env_ptrs_w: &env_ptrs_w,
    });

    let env = Arc::new(LinuxExecEnv {
        recorder,
        live_gpu: false,
        guest_base: 0x1_4000_0000,
        guest_size: 0x4000,
        guest_entry_va: 0x1_4000_1000,
        guest_sections: Vec::new(),
        guest_exe_path: r"T:\winhttp_probe.exe".to_owned(),
        peb,
        tls_template: None,
        tls_callback_vas: Vec::new(),
        cmdline_a,
        cmdline_w,
        _exe_w: exe_w,
        argv_cstrs: vec![exe_c],
        _argv_wstrs: Vec::new(),
        argv_ptrs: Mutex::new(argv_ptrs),
        argv_w_ptrs: Mutex::new(argv_w_ptrs),
        _env_cstrs: Vec::new(),
        _env_wstrs: Vec::new(),
        _env_ptrs_a: env_ptrs_a,
        _env_ptrs_w: env_ptrs_w,
        env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
        env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
        crt_data,
        next_handle,
        sys_services: Arc::new(SysServicesRuntime::new(
            Arc::new(AtomicU64::new(0x8000_0000)),
            Arc::clone(&threading),
        )),
        threading,
        async_io,
        vfs,
        sandbox_c_root: None,
        guest_cwd: Mutex::new("T:\\".to_owned()),
        windows: Arc::new(WindowRuntime::new()),
        winsock: Arc::new(WinsockSandbox::new()),
        d3d12_com,
        dstorage_com,
        audio_input_com,
        input_runtime,
        vmem_regions: Mutex::new(BTreeMap::new()),
        file_mappings: Mutex::new(BTreeMap::new()),
        mapped_views: Mutex::new(BTreeMap::new()),
        crt_fds: Mutex::new(BTreeMap::new()),
        crt_streams: Mutex::new(BTreeMap::new()),
        crt_stdin: Mutex::new(CrtStdinState::default()),
        next_wait_reg: AtomicU64::new(0x7800_0001),
        wait_regs: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        conpty_bridges: Mutex::new(BTreeMap::new()),
        conpty_children: Mutex::new(BTreeMap::new()),
        conpty_child_threads: Mutex::new(BTreeSet::new()),
        iocp_file_keys: Mutex::new(BTreeMap::new()),
        toolhelp_snapshots: Mutex::new(BTreeMap::new()),
        stack_guarantee: AtomicU32::new(0x2000),
        find_handles: Mutex::new(BTreeMap::new()),
        crit_secs: Mutex::new(BTreeMap::new()),
        window_classes: Mutex::new(BTreeMap::new()),
        atom_to_wndproc: Mutex::new(BTreeMap::new()),
        hwnd_procs: Mutex::new(BTreeMap::new()),
        window_long_ptrs: Mutex::new(BTreeMap::new()),
        dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
        getenv_cache: Mutex::new(BTreeMap::new()),
        wgetenv_cache: Mutex::new(BTreeMap::new()),
        named_events: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        pointer_lock: None,
        next_class_atom: AtomicU32::new(0xC001),
        suspended_threads: Mutex::new(BTreeMap::new()),
        thread_os_tids: Mutex::new(BTreeMap::new()),
        fiber_contexts: Mutex::new(BTreeMap::new()),
        named_semaphores: Mutex::new(BTreeMap::new()),
        next_tp_work: AtomicU64::new(0xC900_0001),
        tp_works: Mutex::new(BTreeMap::new()),
        terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
        active_workers: (Mutex::new(0), Condvar::new()),
        seh_dispatch: Arc::new(SehDispatcher::new()),
        hle_thunks: Mutex::new(BTreeMap::new()),
        synthetic_hmods: Mutex::new(synthetic_hmods),
        hmod_to_canonical: Mutex::new(hmod_to_canonical),
        plugins: None,
        plugin_provided_imports: AtomicUsize::new(0),
        next_plugin_hmod: AtomicU64::new(0x0000_7FFE_5000_0000),
        loaded_guest_modules: Mutex::new(BTreeMap::new()),
        loading_guest_dlls: Mutex::new(BTreeSet::new()),
        last_dll_load_error: Mutex::new(None),
        last_delay_load_error: Mutex::new(None),
        next_dll_tls_index: AtomicU32::new(1),
        dll_tls_templates: Mutex::new(Vec::new()),
        guest_veh_handles: Mutex::new(Vec::new()),
        guest_onexit_callbacks: Mutex::new(Vec::new()),
        thread_local_atexit_cb: Mutex::new(0),
        guest_signal_handlers: Mutex::new(BTreeMap::new()),
        counters: Mutex::new(Vec::new()),
        rand_seed: AtomicU32::new(1),
        dynamic_load_library_calls: AtomicU64::new(0),
        dynamic_get_proc_address_calls: AtomicU64::new(0),
        guest_exited: AtomicBool::new(false),
        guest_exit_code: AtomicU32::new(0),
        exit_via: Mutex::new("EntryReturn".to_owned()),
    });

    let mut arena =
        ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
    {
        let mut thunks = env
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            let target = hle_target_addr_for(&env, dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
            let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
            let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
            thunks.insert((dll.to_owned(), sym.to_owned()), addr);
        }
    }

    // Runtime execution and the synthetic guests in these tests hold EXEC_SERIAL_LOCK
    // through hook teardown. Check that the previous guest has exited before attaching ours.
    let active_guard = {
        let mut active = ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(active.is_none(), "previous guest still active");
        *active = Some(Arc::clone(&env));
        ActiveEnvGuard(get_last_error())
    };

    let os_ext = al_hle::win64_os_ext::default_os_ext();
    os_ext.winhttp_ext.reset();
    os_ext
        .winhttp_ext
        .attach_last_error_setter(Some(set_last_error));

    // 2. Resolve through the loader's static import path before finalizing the RX arena.
    let mut static_procs = BTreeMap::new();
    let hle_lookup = LinuxHleLookup { env: &env };
    let guests = env.snapshot_guest_export_records();
    for sym in winhttp_syms {
        let (address, is_data) =
            resolve_import_address_for_linux(&env, "winhttp.dll", sym, &mut arena, false)
                .unwrap_or_else(|e| panic!("resolving static winhttp.dll!{sym} failed: {e}"));
        assert!(!is_data, "expected a function for winhttp.dll!{sym}");
        assert_ne!(address, 0);
        assert_eq!(
            Some(address),
            env.hle_thunk_exact_for("winhttp.dll", sym),
            "winhttp.dll!{sym} should resolve to a pre-emitted thunk"
        );
        let resolved = resolve_runtime_export(
            ExportLookupStart::SyntheticHle("winhttp.dll"),
            &ForwardedSymbol::Name(sym.to_owned()),
            &guests,
            synthetic_hle_forwarders(),
            &hle_lookup,
        )
        .unwrap_or_else(|e| panic!("resolving export winhttp.dll!{sym} failed: {e:?}"));
        assert_eq!(
            resolved.hops(),
            0,
            "unexpected forwarder for winhttp.dll!{sym}"
        );
        assert_eq!(resolved.address(), address);
        static_procs.insert(sym, address as usize);
    }
    arena.finalize_rx().expect("finalize RX");

    // 3. LoadLibrary/GetModuleHandle/GetProcAddress and invoke WinHTTP lifecycle through thunks.
    unsafe {
        let h_mod_load = hle_load_library_a(c"winhttp.dll".as_ptr().cast());
        let h_mod_get = hle_get_module_handle_a(c"winhttp.dll".as_ptr().cast());
        assert!(!h_mod_load.is_null());
        assert_eq!(h_mod_load, h_mod_get);

        let mut dynamic_procs = BTreeMap::new();
        for sym in winhttp_syms {
            let sym_c = std::ffi::CString::new(sym).expect("CString");
            let proc_ptr = hle_get_proc_address(h_mod_load, sym_c.as_ptr().cast());
            assert!(
                !proc_ptr.is_null(),
                "GetProcAddress(winhttp.dll, {sym}) returned null"
            );
            assert_eq!(proc_ptr as usize, static_procs[sym]);
            dynamic_procs.insert(sym, proc_ptr as usize);
        }

        let p_check = dynamic_procs["WinHttpCheckPlatform"];
        let p_open = dynamic_procs["WinHttpOpen"];
        let p_connect = dynamic_procs["WinHttpConnect"];
        let p_open_req = dynamic_procs["WinHttpOpenRequest"];
        let p_send_req = dynamic_procs["WinHttpSendRequest"];
        let p_close = dynamic_procs["WinHttpCloseHandle"];

        let f_check: unsafe extern "win64" fn() -> i32 = std::mem::transmute(p_check);
        let f_open: unsafe extern "win64" fn(
            *const u16,
            u32,
            *const u16,
            *const u16,
            u32,
        ) -> usize = std::mem::transmute(p_open);
        let f_connect: unsafe extern "win64" fn(usize, *const u16, u16, u32) -> usize =
            std::mem::transmute(p_connect);
        let f_open_req: unsafe extern "win64" fn(
            usize,
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            *const *const u16,
            u32,
        ) -> usize = std::mem::transmute(p_open_req);
        let f_send_req: unsafe extern "win64" fn(
            usize,
            *const u16,
            u32,
            *const c_void,
            u32,
            u32,
            usize,
        ) -> i32 = std::mem::transmute(p_send_req);
        let f_close: unsafe extern "win64" fn(usize) -> i32 = std::mem::transmute(p_close);

        assert_eq!(f_check(), 1);

        let agent_w = to_wide_z("AnotherLayerProbe/1.0");
        let host_w = to_wide_z("example.invalid");
        let verb_w = to_wide_z("GET");
        let path_w = to_wide_z("/status");

        let h_session = f_open(agent_w.as_ptr(), 1, ptr::null(), ptr::null(), 0);
        assert_ne!(h_session, 0);
        let h_connect = f_connect(h_session, host_w.as_ptr(), 443, 0);
        assert_ne!(h_connect, 0);
        let h_request = f_open_req(
            h_connect,
            verb_w.as_ptr(),
            path_w.as_ptr(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
        );
        assert_ne!(h_request, 0);

        // Both maps hold the verified RX thunk addresses for these WinHTTP exports.
        assert_winhttp_websocket_thunk_errors(&static_procs, h_request, "static import");
        assert_winhttp_websocket_thunk_errors(&dynamic_procs, h_request, "GetProcAddress");

        assert_eq!(
            f_send_req(h_request, ptr::null(), 0, ptr::null(), 0, 0, 0),
            0
        );
        assert_eq!(hle_get_last_error(), 12029);

        assert_eq!(f_close(h_request), 1);
        assert_eq!(f_close(h_connect), 1);
        assert_eq!(f_close(h_session), 1);
        assert_eq!(os_ext.winhttp_ext.open_handle_count(), 0);

        // Open one handle without closing to confirm guard cleanup resets winhttp_ext.
        let leaked = f_open(agent_w.as_ptr(), 1, ptr::null(), ptr::null(), 0);
        assert_ne!(leaked, 0);
        assert_eq!(os_ext.winhttp_ext.open_handle_count(), 1);
    }

    let counters = env
        .counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let count_for = |sym: &str| -> u64 {
        counters
            .iter()
            .find(|c| c.dll_name == "winhttp.dll" && c.symbol_name == sym)
            .map_or(0, |c| c.counter.load(Ordering::Relaxed))
    };
    assert_eq!(count_for("WinHttpCheckPlatform"), 1);
    assert_eq!(count_for("WinHttpOpen"), 2);
    assert_eq!(count_for("WinHttpConnect"), 1);
    assert_eq!(count_for("WinHttpOpenRequest"), 1);
    assert_eq!(count_for("WinHttpSendRequest"), 1);
    assert_eq!(count_for("WinHttpCloseHandle"), 3);

    for sym in winhttp_syms
        .iter()
        .filter(|sym| sym.starts_with("WinHttpWebSocket"))
    {
        assert_eq!(
            count_for(sym),
            2,
            "expected both resolver paths to call {sym}"
        );
    }

    drop(active_guard);
    assert_eq!(os_ext.winhttp_ext.open_handle_count(), 0);
    assert_eq!(os_ext.winhttp_ext.last_error(), 0);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe fn assert_winhttp_websocket_thunk_errors(
    procs: &BTreeMap<&str, usize>,
    request: usize,
    resolver: &str,
) {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/winhttp/error-messages
    const WRONG_HANDLE_TYPE: u32 = 12018;
    const WRONG_HANDLE_STATE: u32 = 12019;

    // SAFETY: Each address resolves to an executable thunk for the matching Win64
    // export. The request is live and each output buffer is valid for its length.
    unsafe {
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketcompleteupgrade
        let complete: unsafe extern "win64" fn(usize, usize) -> usize =
            std::mem::transmute(procs["WinHttpWebSocketCompleteUpgrade"]);
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketsend
        let send: unsafe extern "win64" fn(usize, u32, *const c_void, u32) -> u32 =
            std::mem::transmute(procs["WinHttpWebSocketSend"]);
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketreceive
        let receive: unsafe extern "win64" fn(usize, *mut c_void, u32, *mut u32, *mut u32) -> u32 =
            std::mem::transmute(procs["WinHttpWebSocketReceive"]);
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketshutdown
        let shutdown: unsafe extern "win64" fn(usize, u16, *const c_void, u32) -> u32 =
            std::mem::transmute(procs["WinHttpWebSocketShutdown"]);
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketclose
        let close: unsafe extern "win64" fn(usize, u16, *const c_void, u32) -> u32 =
            std::mem::transmute(procs["WinHttpWebSocketClose"]);
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketqueryclosestatus
        let query_close: unsafe extern "win64" fn(
            usize,
            *mut u16,
            *mut c_void,
            u32,
            *mut u32,
        ) -> u32 = std::mem::transmute(procs["WinHttpWebSocketQueryCloseStatus"]);

        set_last_error(0);
        assert_eq!(
            complete(request, 0x1_0000_0001),
            0,
            "{resolver} CompleteUpgrade"
        );
        assert_eq!(
            hle_get_last_error(),
            WRONG_HANDLE_STATE,
            "{resolver} LastError"
        );

        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/ne-winhttp-winhttp_web_socket_buffer_type
        const BINARY_MESSAGE: u32 = 0;
        let payload = b"X";
        assert_eq!(
            send(request, BINARY_MESSAGE, payload.as_ptr().cast(), 1),
            WRONG_HANDLE_TYPE,
            "{resolver} Send"
        );
        let mut buffer = [0xA5u8];
        let mut received = u32::MAX;
        let mut buffer_type = u32::MAX;
        assert_eq!(
            receive(
                request,
                buffer.as_mut_ptr().cast(),
                1,
                &mut received,
                &mut buffer_type
            ),
            WRONG_HANDLE_TYPE,
            "{resolver} Receive"
        );
        assert_eq!(
            (buffer, received, buffer_type),
            ([0xA5], u32::MAX, u32::MAX)
        );

        // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-7.4.1
        const NORMAL_CLOSURE: u16 = 1000;
        assert_eq!(
            shutdown(request, NORMAL_CLOSURE, ptr::null(), 0),
            WRONG_HANDLE_TYPE,
            "{resolver} Shutdown"
        );
        assert_eq!(
            close(request, NORMAL_CLOSURE, ptr::null(), 0),
            WRONG_HANDLE_TYPE,
            "{resolver} Close"
        );
        let mut status = u16::MAX;
        let mut reason_len = u32::MAX;
        assert_eq!(
            query_close(
                request,
                &mut status,
                buffer.as_mut_ptr().cast(),
                1,
                &mut reason_len
            ),
            WRONG_HANDLE_TYPE,
            "{resolver} QueryCloseStatus"
        );
        assert_eq!((buffer, status, reason_len), ([0xA5], u16::MAX, u32::MAX));
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux64_wininet_resolves_thunks_and_invokes_offline_lifecycle() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let wininet_syms = [
        "InternetGetConnectedState",
        "InternetCheckConnectionA",
        "InternetCheckConnectionW",
        "InternetOpenA",
        "InternetOpenW",
        "InternetConnectA",
        "InternetConnectW",
        "HttpOpenRequestA",
        "HttpOpenRequestW",
        "InternetOpenUrlA",
        "InternetOpenUrlW",
        "HttpAddRequestHeadersA",
        "HttpAddRequestHeadersW",
        "HttpSendRequestA",
        "HttpSendRequestW",
        "HttpQueryInfoA",
        "HttpQueryInfoW",
        "InternetQueryDataAvailable",
        "InternetReadFile",
        "InternetSetOptionA",
        "InternetSetOptionW",
        "InternetQueryOptionA",
        "InternetQueryOptionW",
        "InternetCloseHandle",
        "InternetCrackUrlA",
        "InternetCrackUrlW",
    ];

    // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and resolves all wininet.dll exports.
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }
    for sym in wininet_syms {
        assert!(
            seen.contains(&("wininet.dll", sym)),
            "missing (wininet.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        assert_ne!(
            hle_target_addr_for_symbol("wininet.dll", sym).unwrap_or(0),
            0,
            "expected non-null target for wininet.dll!{sym}"
        );
    }

    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
    assert!(
        synthetic_hmods.contains_key("wininet.dll"),
        "missing wininet.dll in build_default_synthetic_hmods()"
    );

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "entry114-linux64-wininet-unit",
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
    let async_io = Arc::new(AsyncIoManager::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let d3d12_com = D3D12ComBridge::new(
        caps,
        budget,
        None,
        Some(Arc::clone(&threading)),
        recorder.clone(),
    )
    .expect("d3d12 bridge");
    let dstorage_com = DStorageComBridge::new(
        Arc::clone(&vfs),
        Some(Arc::clone(&threading)),
        Some(Arc::clone(&d3d12_com)),
        recorder.clone(),
    );
    let input_runtime = Arc::new(InputRuntime::new());
    let audio_input_com = AudioInputComBridge::with_hardware_polling(
        recorder.clone(),
        Arc::clone(&input_runtime),
        false,
    );
    let peb = GuestPeb::new(
        0x1_4000_0000,
        r"T:\wininet_probe.exe",
        "wininet_probe.exe",
        PROCESS_HEAP_HANDLE,
    );
    let cmdline_a = Pin::new(b"wininet_probe.exe\0".to_vec().into_boxed_slice());
    let cmdline_w = Pin::new(to_wide_z("wininet_probe.exe").into_boxed_slice());
    let exe_c = Pin::new(b"wininet_probe.exe\0".to_vec().into_boxed_slice());
    let exe_w = Pin::new(to_wide_z("wininet_probe.exe").into_boxed_slice());
    let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
    let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
    let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
    let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
    let crt_data = build_crt_data(&CrtDataInit {
        cmdline_a: &cmdline_a,
        cmdline_w: &cmdline_w,
        exe_cstr: &exe_c,
        exe_wstr: &exe_w,
        argc: 1,
        argv_ptrs: &argv_ptrs,
        argv_w_ptrs: &argv_w_ptrs,
        env_ptrs_a: &env_ptrs_a,
        env_ptrs_w: &env_ptrs_w,
    });

    let env = Arc::new(LinuxExecEnv {
        recorder,
        live_gpu: false,
        guest_base: 0x1_4000_0000,
        guest_size: 0x4000,
        guest_entry_va: 0x1_4000_1000,
        guest_sections: Vec::new(),
        guest_exe_path: r"T:\wininet_probe.exe".to_owned(),
        peb,
        tls_template: None,
        tls_callback_vas: Vec::new(),
        cmdline_a,
        cmdline_w,
        _exe_w: exe_w,
        argv_cstrs: vec![exe_c],
        _argv_wstrs: Vec::new(),
        argv_ptrs: Mutex::new(argv_ptrs),
        argv_w_ptrs: Mutex::new(argv_w_ptrs),
        _env_cstrs: Vec::new(),
        _env_wstrs: Vec::new(),
        _env_ptrs_a: env_ptrs_a,
        _env_ptrs_w: env_ptrs_w,
        env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
        env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
        crt_data,
        next_handle,
        sys_services: Arc::new(SysServicesRuntime::new(
            Arc::new(AtomicU64::new(0x8000_0000)),
            Arc::clone(&threading),
        )),
        threading,
        async_io,
        vfs,
        sandbox_c_root: None,
        guest_cwd: Mutex::new("T:\\".to_owned()),
        windows: Arc::new(WindowRuntime::new()),
        winsock: Arc::new(WinsockSandbox::new()),
        d3d12_com,
        dstorage_com,
        audio_input_com,
        input_runtime,
        vmem_regions: Mutex::new(BTreeMap::new()),
        file_mappings: Mutex::new(BTreeMap::new()),
        mapped_views: Mutex::new(BTreeMap::new()),
        crt_fds: Mutex::new(BTreeMap::new()),
        crt_streams: Mutex::new(BTreeMap::new()),
        crt_stdin: Mutex::new(CrtStdinState::default()),
        next_wait_reg: AtomicU64::new(0x7800_0001),
        wait_regs: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        conpty_bridges: Mutex::new(BTreeMap::new()),
        conpty_children: Mutex::new(BTreeMap::new()),
        conpty_child_threads: Mutex::new(BTreeSet::new()),
        iocp_file_keys: Mutex::new(BTreeMap::new()),
        toolhelp_snapshots: Mutex::new(BTreeMap::new()),
        stack_guarantee: AtomicU32::new(0x2000),
        find_handles: Mutex::new(BTreeMap::new()),
        crit_secs: Mutex::new(BTreeMap::new()),
        window_classes: Mutex::new(BTreeMap::new()),
        atom_to_wndproc: Mutex::new(BTreeMap::new()),
        hwnd_procs: Mutex::new(BTreeMap::new()),
        window_long_ptrs: Mutex::new(BTreeMap::new()),
        dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
        getenv_cache: Mutex::new(BTreeMap::new()),
        wgetenv_cache: Mutex::new(BTreeMap::new()),
        named_events: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        pointer_lock: None,
        next_class_atom: AtomicU32::new(0xC001),
        suspended_threads: Mutex::new(BTreeMap::new()),
        thread_os_tids: Mutex::new(BTreeMap::new()),
        fiber_contexts: Mutex::new(BTreeMap::new()),
        named_semaphores: Mutex::new(BTreeMap::new()),
        next_tp_work: AtomicU64::new(0xC900_0001),
        tp_works: Mutex::new(BTreeMap::new()),
        terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
        active_workers: (Mutex::new(0), Condvar::new()),
        seh_dispatch: Arc::new(SehDispatcher::new()),
        hle_thunks: Mutex::new(BTreeMap::new()),
        synthetic_hmods: Mutex::new(synthetic_hmods),
        hmod_to_canonical: Mutex::new(hmod_to_canonical),
        plugins: None,
        plugin_provided_imports: AtomicUsize::new(0),
        next_plugin_hmod: AtomicU64::new(0x0000_7FFE_5000_0000),
        loaded_guest_modules: Mutex::new(BTreeMap::new()),
        loading_guest_dlls: Mutex::new(BTreeSet::new()),
        last_dll_load_error: Mutex::new(None),
        last_delay_load_error: Mutex::new(None),
        next_dll_tls_index: AtomicU32::new(1),
        dll_tls_templates: Mutex::new(Vec::new()),
        guest_veh_handles: Mutex::new(Vec::new()),
        guest_onexit_callbacks: Mutex::new(Vec::new()),
        thread_local_atexit_cb: Mutex::new(0),
        guest_signal_handlers: Mutex::new(BTreeMap::new()),
        counters: Mutex::new(Vec::new()),
        rand_seed: AtomicU32::new(1),
        dynamic_load_library_calls: AtomicU64::new(0),
        dynamic_get_proc_address_calls: AtomicU64::new(0),
        guest_exited: AtomicBool::new(false),
        guest_exit_code: AtomicU32::new(0),
        exit_via: Mutex::new("EntryReturn".to_owned()),
    });

    let mut arena =
        ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
    {
        let mut thunks = env
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            let target = hle_target_addr_for(&env, dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
            let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
            let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
            thunks.insert((dll.to_owned(), sym.to_owned()), addr);
        }
    }
    arena.finalize_rx().expect("finalize RX");

    let os_ext = al_hle::win64_os_ext::default_os_ext();
    os_ext.wininet_ext.reset();
    os_ext.attach_vfs(Arc::clone(&env.vfs));
    os_ext.attach_recorder(Arc::new(env.recorder.clone()));
    os_ext.attach_threading(Arc::clone(&env.threading));
    os_ext.attach_windows(Arc::clone(&env.windows));
    os_ext.attach_input(Arc::clone(&env.input_runtime));
    os_ext.attach_last_error_setter(Some(set_last_error));

    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let active_guard = ActiveEnvGuard;

    // 2. Verify resolve_runtime_export resolves every wininet.dll export to a non-null RX thunk.
    let hle_lookup = LinuxHleLookup { env: &env };
    let guests = env.snapshot_guest_export_records();
    for sym in wininet_syms {
        let resolved = resolve_runtime_export(
            ExportLookupStart::SyntheticHle("wininet.dll"),
            &ForwardedSymbol::Name(sym.to_owned()),
            &guests,
            synthetic_hle_forwarders(),
            &hle_lookup,
        )
        .unwrap_or_else(|e| panic!("resolve_runtime_export(wininet.dll!{sym}) failed: {e:?}"));
        assert_eq!(resolved.hops(), 0);
        assert_ne!(resolved.address(), 0);
        assert_eq!(
            Some(resolved.address()),
            env.hle_thunk_exact_for("wininet.dll", sym),
            "wininet.dll!{sym} should resolve to pre-emitted RX thunk"
        );
    }

    // 3. LoadLibrary/GetModuleHandle/GetProcAddress and invoke WinINet lifecycle through thunks.
    unsafe {
        let h_mod_load = hle_load_library_a(c"wininet.dll".as_ptr().cast());
        let h_mod_get = hle_get_module_handle_a(c"wininet.dll".as_ptr().cast());
        assert!(!h_mod_load.is_null());
        assert_eq!(h_mod_load, h_mod_get);

        for sym in wininet_syms {
            let sym_c = std::ffi::CString::new(sym).expect("CString");
            let proc_ptr = hle_get_proc_address(h_mod_load, sym_c.as_ptr().cast());
            assert!(
                !proc_ptr.is_null(),
                "GetProcAddress(wininet.dll, {sym}) returned null"
            );
            assert_eq!(
                Some(proc_ptr as usize as u64),
                env.hle_thunk_exact_for("wininet.dll", sym)
            );
        }

        let p_conn_state =
            hle_get_proc_address(h_mod_load, c"InternetGetConnectedState".as_ptr().cast());
        let p_open = hle_get_proc_address(h_mod_load, c"InternetOpenW".as_ptr().cast());
        let p_connect = hle_get_proc_address(h_mod_load, c"InternetConnectW".as_ptr().cast());
        let p_open_req = hle_get_proc_address(h_mod_load, c"HttpOpenRequestW".as_ptr().cast());
        let p_send_req = hle_get_proc_address(h_mod_load, c"HttpSendRequestW".as_ptr().cast());
        let p_close = hle_get_proc_address(h_mod_load, c"InternetCloseHandle".as_ptr().cast());

        let f_conn_state: unsafe extern "win64" fn(*mut u32, u32) -> i32 =
            std::mem::transmute(p_conn_state);
        let f_open: unsafe extern "win64" fn(
            *const u16,
            u32,
            *const u16,
            *const u16,
            u32,
        ) -> usize = std::mem::transmute(p_open);
        let f_connect: unsafe extern "win64" fn(
            usize,
            *const u16,
            u16,
            *const u16,
            *const u16,
            u32,
            u32,
            usize,
        ) -> usize = std::mem::transmute(p_connect);
        let f_open_req: unsafe extern "win64" fn(
            usize,
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            *const *const u16,
            u32,
            usize,
        ) -> usize = std::mem::transmute(p_open_req);
        let f_send_req: unsafe extern "win64" fn(
            usize,
            *const u16,
            u32,
            *const c_void,
            u32,
        ) -> i32 = std::mem::transmute(p_send_req);
        let f_close: unsafe extern "win64" fn(usize) -> i32 = std::mem::transmute(p_close);

        let mut conn_flags = 0xFFFF_FFFFu32;
        assert_eq!(f_conn_state(&raw mut conn_flags, 0), 0);
        assert_eq!(conn_flags, 0);

        let agent_w = to_wide_z("AnotherLayerProbe/1.0");
        let host_w = to_wide_z("example.invalid");
        let verb_w = to_wide_z("GET");
        let path_w = to_wide_z("/status");

        let h_session = f_open(agent_w.as_ptr(), 1, ptr::null(), ptr::null(), 0);
        assert_ne!(h_session, 0);
        let h_connect = f_connect(
            h_session,
            host_w.as_ptr(),
            443,
            ptr::null(),
            ptr::null(),
            3,
            0,
            0,
        );
        assert_ne!(h_connect, 0);
        let h_request = f_open_req(
            h_connect,
            verb_w.as_ptr(),
            path_w.as_ptr(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            0,
        );
        assert_ne!(h_request, 0);

        assert_eq!(f_send_req(h_request, ptr::null(), 0, ptr::null(), 0), 0);
        assert_eq!(hle_get_last_error(), 12029);

        assert_eq!(f_close(h_request), 1);
        assert_eq!(f_close(h_connect), 1);
        assert_eq!(f_close(h_session), 1);
        assert_eq!(os_ext.wininet_ext.open_handle_count(), 0);

        // Open one handle without closing to confirm guard cleanup resets wininet_ext.
        let leaked = f_open(agent_w.as_ptr(), 1, ptr::null(), ptr::null(), 0);
        assert_ne!(leaked, 0);
        assert_eq!(os_ext.wininet_ext.open_handle_count(), 1);
    }

    let counters = env
        .counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let count_for = |sym: &str| -> u64 {
        counters
            .iter()
            .find(|c| c.dll_name == "wininet.dll" && c.symbol_name == sym)
            .map_or(0, |c| c.counter.load(Ordering::Relaxed))
    };
    assert_eq!(count_for("InternetGetConnectedState"), 1);
    assert_eq!(count_for("InternetOpenW"), 2);
    assert_eq!(count_for("InternetConnectW"), 1);
    assert_eq!(count_for("HttpOpenRequestW"), 1);
    assert_eq!(count_for("HttpSendRequestW"), 1);
    assert_eq!(count_for("InternetCloseHandle"), 3);

    drop(active_guard);
    assert_eq!(os_ext.wininet_ext.open_handle_count(), 0);
    assert_eq!(os_ext.wininet_ext.last_error(), 0);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux64_secur32_and_sspicli_resolve_thunks_and_invoke_offline_lifecycle() {
    use al_hle::win64_os_ext::secur32_ext::{SecHandle, NAME_DISPLAY, SEC_E_OK};

    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let secur32_syms = [
        "GetUserNameExA",
        "GetUserNameExW",
        "GetComputerObjectNameA",
        "GetComputerObjectNameW",
        "AcquireCredentialsHandleA",
        "AcquireCredentialsHandleW",
        "FreeCredentialsHandle",
        "InitializeSecurityContextA",
        "InitializeSecurityContextW",
        "DeleteSecurityContext",
        "QueryContextAttributesA",
        "QueryContextAttributesW",
        "EnumerateSecurityPackagesA",
        "EnumerateSecurityPackagesW",
        "QuerySecurityPackageInfoA",
        "QuerySecurityPackageInfoW",
        "FreeContextBuffer",
    ];

    // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and resolves all secur32/sspicli exports.
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }
    for dll in ["secur32.dll", "sspicli.dll"] {
        for sym in secur32_syms {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert_ne!(
                hle_target_addr_for_symbol(dll, sym).unwrap_or(0),
                0,
                "expected non-null target for {dll}!{sym}"
            );
        }
    }

    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
    for dll in ["secur32.dll", "sspicli.dll"] {
        assert!(
            synthetic_hmods.contains_key(dll),
            "missing {dll} in build_default_synthetic_hmods()"
        );
    }

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "entry116-linux64-secur32-unit",
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
    let async_io = Arc::new(AsyncIoManager::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let d3d12_com = D3D12ComBridge::new(
        caps,
        budget,
        None,
        Some(Arc::clone(&threading)),
        recorder.clone(),
    )
    .expect("d3d12 bridge");
    let dstorage_com = DStorageComBridge::new(
        Arc::clone(&vfs),
        Some(Arc::clone(&threading)),
        Some(Arc::clone(&d3d12_com)),
        recorder.clone(),
    );
    let input_runtime = Arc::new(InputRuntime::new());
    let audio_input_com = AudioInputComBridge::with_hardware_polling(
        recorder.clone(),
        Arc::clone(&input_runtime),
        false,
    );
    let peb = GuestPeb::new(
        0x1_4000_0000,
        r"T:\secur32_probe.exe",
        "secur32_probe.exe",
        PROCESS_HEAP_HANDLE,
    );
    let cmdline_a = Pin::new(b"secur32_probe.exe\0".to_vec().into_boxed_slice());
    let cmdline_w = Pin::new(to_wide_z("secur32_probe.exe").into_boxed_slice());
    let exe_c = Pin::new(b"secur32_probe.exe\0".to_vec().into_boxed_slice());
    let exe_w = Pin::new(to_wide_z("secur32_probe.exe").into_boxed_slice());
    let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
    let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
    let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
    let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
    let crt_data = build_crt_data(&CrtDataInit {
        cmdline_a: &cmdline_a,
        cmdline_w: &cmdline_w,
        exe_cstr: &exe_c,
        exe_wstr: &exe_w,
        argc: 1,
        argv_ptrs: &argv_ptrs,
        argv_w_ptrs: &argv_w_ptrs,
        env_ptrs_a: &env_ptrs_a,
        env_ptrs_w: &env_ptrs_w,
    });

    let env = Arc::new(LinuxExecEnv {
        recorder,
        live_gpu: false,
        guest_base: 0x1_4000_0000,
        guest_size: 0x4000,
        guest_entry_va: 0x1_4000_1000,
        guest_sections: Vec::new(),
        guest_exe_path: r"T:\secur32_probe.exe".to_owned(),
        peb,
        tls_template: None,
        tls_callback_vas: Vec::new(),
        cmdline_a,
        cmdline_w,
        _exe_w: exe_w,
        argv_cstrs: vec![exe_c],
        _argv_wstrs: Vec::new(),
        argv_ptrs: Mutex::new(argv_ptrs),
        argv_w_ptrs: Mutex::new(argv_w_ptrs),
        _env_cstrs: Vec::new(),
        _env_wstrs: Vec::new(),
        _env_ptrs_a: env_ptrs_a,
        _env_ptrs_w: env_ptrs_w,
        env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
        env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
        crt_data,
        next_handle,
        sys_services: Arc::new(SysServicesRuntime::new(
            Arc::new(AtomicU64::new(0x8000_0000)),
            Arc::clone(&threading),
        )),
        threading,
        async_io,
        vfs,
        sandbox_c_root: None,
        guest_cwd: Mutex::new("T:\\".to_owned()),
        windows: Arc::new(WindowRuntime::new()),
        winsock: Arc::new(WinsockSandbox::new()),
        d3d12_com,
        dstorage_com,
        audio_input_com,
        input_runtime,
        vmem_regions: Mutex::new(BTreeMap::new()),
        file_mappings: Mutex::new(BTreeMap::new()),
        mapped_views: Mutex::new(BTreeMap::new()),
        crt_fds: Mutex::new(BTreeMap::new()),
        crt_streams: Mutex::new(BTreeMap::new()),
        crt_stdin: Mutex::new(CrtStdinState::default()),
        next_wait_reg: AtomicU64::new(0x7800_0001),
        wait_regs: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        conpty_bridges: Mutex::new(BTreeMap::new()),
        conpty_children: Mutex::new(BTreeMap::new()),
        conpty_child_threads: Mutex::new(BTreeSet::new()),
        iocp_file_keys: Mutex::new(BTreeMap::new()),
        toolhelp_snapshots: Mutex::new(BTreeMap::new()),
        stack_guarantee: AtomicU32::new(0x2000),
        find_handles: Mutex::new(BTreeMap::new()),
        crit_secs: Mutex::new(BTreeMap::new()),
        window_classes: Mutex::new(BTreeMap::new()),
        atom_to_wndproc: Mutex::new(BTreeMap::new()),
        hwnd_procs: Mutex::new(BTreeMap::new()),
        window_long_ptrs: Mutex::new(BTreeMap::new()),
        dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
        getenv_cache: Mutex::new(BTreeMap::new()),
        wgetenv_cache: Mutex::new(BTreeMap::new()),
        named_events: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        pointer_lock: None,
        next_class_atom: AtomicU32::new(0xC001),
        suspended_threads: Mutex::new(BTreeMap::new()),
        thread_os_tids: Mutex::new(BTreeMap::new()),
        fiber_contexts: Mutex::new(BTreeMap::new()),
        named_semaphores: Mutex::new(BTreeMap::new()),
        next_tp_work: AtomicU64::new(0xC900_0001),
        tp_works: Mutex::new(BTreeMap::new()),
        terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
        active_workers: (Mutex::new(0), Condvar::new()),
        seh_dispatch: Arc::new(SehDispatcher::new()),
        hle_thunks: Mutex::new(BTreeMap::new()),
        synthetic_hmods: Mutex::new(synthetic_hmods),
        hmod_to_canonical: Mutex::new(hmod_to_canonical),
        plugins: None,
        plugin_provided_imports: AtomicUsize::new(0),
        next_plugin_hmod: AtomicU64::new(0x0000_7FFE_5000_0000),
        loaded_guest_modules: Mutex::new(BTreeMap::new()),
        loading_guest_dlls: Mutex::new(BTreeSet::new()),
        last_dll_load_error: Mutex::new(None),
        last_delay_load_error: Mutex::new(None),
        next_dll_tls_index: AtomicU32::new(1),
        dll_tls_templates: Mutex::new(Vec::new()),
        guest_veh_handles: Mutex::new(Vec::new()),
        guest_onexit_callbacks: Mutex::new(Vec::new()),
        thread_local_atexit_cb: Mutex::new(0),
        guest_signal_handlers: Mutex::new(BTreeMap::new()),
        counters: Mutex::new(Vec::new()),
        rand_seed: AtomicU32::new(1),
        dynamic_load_library_calls: AtomicU64::new(0),
        dynamic_get_proc_address_calls: AtomicU64::new(0),
        guest_exited: AtomicBool::new(false),
        guest_exit_code: AtomicU32::new(0),
        exit_via: Mutex::new("EntryReturn".to_owned()),
    });

    let mut arena =
        ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
    {
        let mut thunks = env
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            let target = hle_target_addr_for(&env, dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
            let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
            let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
            thunks.insert((dll.to_owned(), sym.to_owned()), addr);
        }
    }
    arena.finalize_rx().expect("finalize RX");

    let os_ext = al_hle::win64_os_ext::default_os_ext();
    os_ext.secur32_ext.reset();
    os_ext.attach_vfs(Arc::clone(&env.vfs));
    os_ext.attach_recorder(Arc::new(env.recorder.clone()));
    os_ext.attach_threading(Arc::clone(&env.threading));
    os_ext.attach_windows(Arc::clone(&env.windows));
    os_ext.attach_input(Arc::clone(&env.input_runtime));
    os_ext.attach_last_error_setter(Some(set_last_error));

    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let active_guard = ActiveEnvGuard;

    // 2. Verify resolve_runtime_export resolves every secur32.dll and sspicli.dll export to a non-null RX thunk.
    let hle_lookup = LinuxHleLookup { env: &env };
    let guests = env.snapshot_guest_export_records();
    for dll in ["secur32.dll", "sspicli.dll"] {
        for sym in secur32_syms {
            let resolved = resolve_runtime_export(
                ExportLookupStart::SyntheticHle(dll),
                &ForwardedSymbol::Name(sym.to_owned()),
                &guests,
                synthetic_hle_forwarders(),
                &hle_lookup,
            )
            .unwrap_or_else(|e| panic!("resolve_runtime_export({dll}!{sym}) failed: {e:?}"));
            assert_eq!(resolved.hops(), 0);
            assert_ne!(resolved.address(), 0);
            assert_eq!(
                Some(resolved.address()),
                env.hle_thunk_exact_for(dll, sym),
                "{dll}!{sym} should resolve to pre-emitted RX thunk"
            );
        }
    }

    // 3. LoadLibrary/GetModuleHandle/GetProcAddress and invoke GetUserNameExW + AcquireCredentialsHandleW -> FreeCredentialsHandle.
    unsafe {
        let h_secur32_load = hle_load_library_a(c"secur32.dll".as_ptr().cast());
        let h_secur32_get = hle_get_module_handle_a(c"secur32.dll".as_ptr().cast());
        assert!(!h_secur32_load.is_null());
        assert_eq!(h_secur32_load, h_secur32_get);

        let h_sspicli_load = hle_load_library_a(c"sspicli.dll".as_ptr().cast());
        let h_sspicli_get = hle_get_module_handle_a(c"sspicli.dll".as_ptr().cast());
        assert!(!h_sspicli_load.is_null());
        assert_eq!(h_sspicli_load, h_sspicli_get);
        assert_ne!(h_secur32_load, h_sspicli_load);

        for (dll, h_mod) in [
            ("secur32.dll", h_secur32_load),
            ("sspicli.dll", h_sspicli_load),
        ] {
            for sym in secur32_syms {
                let sym_c = std::ffi::CString::new(sym).expect("CString");
                let proc_ptr = hle_get_proc_address(h_mod, sym_c.as_ptr().cast());
                assert!(
                    !proc_ptr.is_null(),
                    "GetProcAddress({dll}, {sym}) returned null"
                );
                assert_eq!(
                    Some(proc_ptr as usize as u64),
                    env.hle_thunk_exact_for(dll, sym)
                );
            }
        }

        let p_get_user_w = hle_get_proc_address(h_secur32_load, c"GetUserNameExW".as_ptr().cast());
        let p_acq_cred_w =
            hle_get_proc_address(h_secur32_load, c"AcquireCredentialsHandleW".as_ptr().cast());
        let p_free_cred =
            hle_get_proc_address(h_secur32_load, c"FreeCredentialsHandle".as_ptr().cast());
        let p_sspicli_acq_cred_w =
            hle_get_proc_address(h_sspicli_load, c"AcquireCredentialsHandleW".as_ptr().cast());

        let f_get_user_w: unsafe extern "win64" fn(u32, *mut u16, *mut u32) -> u8 =
            std::mem::transmute(p_get_user_w);
        let f_acq_cred_w: unsafe extern "win64" fn(
            *const u16,
            *const u16,
            u32,
            *const c_void,
            *const c_void,
            *const c_void,
            *const c_void,
            *mut SecHandle,
            *mut i64,
        ) -> i32 = std::mem::transmute(p_acq_cred_w);
        let f_free_cred: unsafe extern "win64" fn(*const SecHandle) -> i32 =
            std::mem::transmute(p_free_cred);
        let f_sspicli_acq_cred_w: unsafe extern "win64" fn(
            *const u16,
            *const u16,
            u32,
            *const c_void,
            *const c_void,
            *const c_void,
            *const c_void,
            *mut SecHandle,
            *mut i64,
        ) -> i32 = std::mem::transmute(p_sspicli_acq_cred_w);

        let mut name_buf = [0u16; 64];
        let mut name_len = name_buf.len() as u32;
        assert_eq!(
            f_get_user_w(NAME_DISPLAY, name_buf.as_mut_ptr(), &raw mut name_len),
            1
        );
        assert_eq!(hle_get_last_error(), 0);
        let user = String::from_utf16_lossy(&name_buf[..name_len as usize]);
        assert_eq!(user, "AnotherLayerUser");
        assert_eq!(name_buf[name_len as usize], 0);

        let pkg_w = to_wide_z("Schannel");
        let mut cred = SecHandle::default();
        let mut expiry = 0i64;
        assert_eq!(
            f_acq_cred_w(
                ptr::null(),
                pkg_w.as_ptr(),
                2,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &raw mut cred,
                &raw mut expiry,
            ),
            SEC_E_OK
        );
        assert_eq!(expiry, i64::MAX);
        assert_eq!(os_ext.secur32_ext.open_cred_count(), 1);
        assert_eq!(f_free_cred(&raw const cred), SEC_E_OK);
        assert_eq!(os_ext.secur32_ext.open_cred_count(), 0);

        // Acquire one credential handle via sspicli.dll without freeing to confirm guard cleanup resets secur32_ext.
        let mut leaked_cred = SecHandle::default();
        assert_eq!(
            f_sspicli_acq_cred_w(
                ptr::null(),
                pkg_w.as_ptr(),
                2,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &raw mut leaked_cred,
                ptr::null_mut(),
            ),
            SEC_E_OK
        );
        assert_eq!(os_ext.secur32_ext.open_cred_count(), 1);
    }

    let counters = env
        .counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let count_for = |dll: &str, sym: &str| -> u64 {
        counters
            .iter()
            .find(|c| c.dll_name == dll && c.symbol_name == sym)
            .map_or(0, |c| c.counter.load(Ordering::Relaxed))
    };
    assert_eq!(count_for("secur32.dll", "GetUserNameExW"), 1);
    assert_eq!(count_for("secur32.dll", "AcquireCredentialsHandleW"), 1);
    assert_eq!(count_for("secur32.dll", "FreeCredentialsHandle"), 1);
    assert_eq!(count_for("sspicli.dll", "AcquireCredentialsHandleW"), 1);

    drop(active_guard);
    assert_eq!(os_ext.secur32_ext.open_cred_count(), 0);
    assert_eq!(os_ext.secur32_ext.last_error(), 0);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux64_userenv_netapi32_and_dnsapi_resolve_thunks_and_invoke_offline_lifecycle() {
    use al_hle::win64_os_ext::userenv_net_ext::{
        DNS_ERROR_RCODE_NAME_ERROR, NERR_SUCCESS, NET_SETUP_WORKGROUP_NAME,
        SANDBOX_USER_PROFILE_DIR, SANDBOX_WORKGROUP_NAME,
    };

    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let userenv_syms = [
        "GetUserProfileDirectoryA",
        "GetUserProfileDirectoryW",
        "GetDefaultUserProfileDirectoryA",
        "GetDefaultUserProfileDirectoryW",
        "GetProfilesDirectoryA",
        "GetProfilesDirectoryW",
        "GetAllUsersProfileDirectoryA",
        "GetAllUsersProfileDirectoryW",
        "CreateEnvironmentBlock",
        "DestroyEnvironmentBlock",
    ];
    let netapi32_syms = [
        "NetApiBufferAllocate",
        "NetApiBufferFree",
        "NetGetJoinInformation",
        "NetWkstaGetInfo",
        "NetUserGetInfo",
    ];
    let dnsapi_syms = [
        "DnsQuery_A",
        "DnsQuery_W",
        "DnsQuery_UTF8",
        "DnsRecordListFree",
        "DnsFree",
        "DnsFlushResolverCache",
    ];

    // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and resolves all userenv/netapi32/dnsapi exports.
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }
    for (dll, syms) in [
        ("userenv.dll", &userenv_syms[..]),
        ("netapi32.dll", &netapi32_syms[..]),
        ("dnsapi.dll", &dnsapi_syms[..]),
    ] {
        for &sym in syms {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert_ne!(
                hle_target_addr_for_symbol(dll, sym).unwrap_or(0),
                0,
                "expected non-null target for {dll}!{sym}"
            );
        }
    }

    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
    for dll in ["userenv.dll", "netapi32.dll", "dnsapi.dll"] {
        assert!(
            synthetic_hmods.contains_key(dll),
            "missing {dll} in build_default_synthetic_hmods()"
        );
    }

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "entry120-linux64-userenv-net-unit",
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
    let async_io = Arc::new(AsyncIoManager::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let d3d12_com = D3D12ComBridge::new(
        caps,
        budget,
        None,
        Some(Arc::clone(&threading)),
        recorder.clone(),
    )
    .expect("d3d12 bridge");
    let dstorage_com = DStorageComBridge::new(
        Arc::clone(&vfs),
        Some(Arc::clone(&threading)),
        Some(Arc::clone(&d3d12_com)),
        recorder.clone(),
    );
    let input_runtime = Arc::new(InputRuntime::new());
    let audio_input_com = AudioInputComBridge::with_hardware_polling(
        recorder.clone(),
        Arc::clone(&input_runtime),
        false,
    );
    let peb = GuestPeb::new(
        0x1_4000_0000,
        r"T:\userenv_net_probe.exe",
        "userenv_net_probe.exe",
        PROCESS_HEAP_HANDLE,
    );
    let cmdline_a = Pin::new(b"userenv_net_probe.exe\0".to_vec().into_boxed_slice());
    let cmdline_w = Pin::new(to_wide_z("userenv_net_probe.exe").into_boxed_slice());
    let exe_c = Pin::new(b"userenv_net_probe.exe\0".to_vec().into_boxed_slice());
    let exe_w = Pin::new(to_wide_z("userenv_net_probe.exe").into_boxed_slice());
    let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
    let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
    let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
    let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
    let crt_data = build_crt_data(&CrtDataInit {
        cmdline_a: &cmdline_a,
        cmdline_w: &cmdline_w,
        exe_cstr: &exe_c,
        exe_wstr: &exe_w,
        argc: 1,
        argv_ptrs: &argv_ptrs,
        argv_w_ptrs: &argv_w_ptrs,
        env_ptrs_a: &env_ptrs_a,
        env_ptrs_w: &env_ptrs_w,
    });

    let env = Arc::new(LinuxExecEnv {
        recorder,
        live_gpu: false,
        guest_base: 0x1_4000_0000,
        guest_size: 0x4000,
        guest_entry_va: 0x1_4000_1000,
        guest_sections: Vec::new(),
        guest_exe_path: r"T:\userenv_net_probe.exe".to_owned(),
        peb,
        tls_template: None,
        tls_callback_vas: Vec::new(),
        cmdline_a,
        cmdline_w,
        _exe_w: exe_w,
        argv_cstrs: vec![exe_c],
        _argv_wstrs: Vec::new(),
        argv_ptrs: Mutex::new(argv_ptrs),
        argv_w_ptrs: Mutex::new(argv_w_ptrs),
        _env_cstrs: Vec::new(),
        _env_wstrs: Vec::new(),
        _env_ptrs_a: env_ptrs_a,
        _env_ptrs_w: env_ptrs_w,
        env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
        env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
        crt_data,
        next_handle,
        sys_services: Arc::new(SysServicesRuntime::new(
            Arc::new(AtomicU64::new(0x8000_0000)),
            Arc::clone(&threading),
        )),
        threading,
        async_io,
        vfs,
        sandbox_c_root: None,
        guest_cwd: Mutex::new("T:\\".to_owned()),
        windows: Arc::new(WindowRuntime::new()),
        winsock: Arc::new(WinsockSandbox::new()),
        d3d12_com,
        dstorage_com,
        audio_input_com,
        input_runtime,
        vmem_regions: Mutex::new(BTreeMap::new()),
        file_mappings: Mutex::new(BTreeMap::new()),
        mapped_views: Mutex::new(BTreeMap::new()),
        crt_fds: Mutex::new(BTreeMap::new()),
        crt_streams: Mutex::new(BTreeMap::new()),
        crt_stdin: Mutex::new(CrtStdinState::default()),
        next_wait_reg: AtomicU64::new(0x7800_0001),
        wait_regs: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        conpty_bridges: Mutex::new(BTreeMap::new()),
        conpty_children: Mutex::new(BTreeMap::new()),
        conpty_child_threads: Mutex::new(BTreeSet::new()),
        iocp_file_keys: Mutex::new(BTreeMap::new()),
        toolhelp_snapshots: Mutex::new(BTreeMap::new()),
        stack_guarantee: AtomicU32::new(0x2000),
        find_handles: Mutex::new(BTreeMap::new()),
        crit_secs: Mutex::new(BTreeMap::new()),
        window_classes: Mutex::new(BTreeMap::new()),
        atom_to_wndproc: Mutex::new(BTreeMap::new()),
        hwnd_procs: Mutex::new(BTreeMap::new()),
        window_long_ptrs: Mutex::new(BTreeMap::new()),
        dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
        getenv_cache: Mutex::new(BTreeMap::new()),
        wgetenv_cache: Mutex::new(BTreeMap::new()),
        named_events: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        pointer_lock: None,
        next_class_atom: AtomicU32::new(0xC001),
        suspended_threads: Mutex::new(BTreeMap::new()),
        thread_os_tids: Mutex::new(BTreeMap::new()),
        fiber_contexts: Mutex::new(BTreeMap::new()),
        named_semaphores: Mutex::new(BTreeMap::new()),
        next_tp_work: AtomicU64::new(0xC900_0001),
        tp_works: Mutex::new(BTreeMap::new()),
        terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
        active_workers: (Mutex::new(0), Condvar::new()),
        seh_dispatch: Arc::new(SehDispatcher::new()),
        hle_thunks: Mutex::new(BTreeMap::new()),
        synthetic_hmods: Mutex::new(synthetic_hmods),
        hmod_to_canonical: Mutex::new(hmod_to_canonical),
        plugins: None,
        plugin_provided_imports: AtomicUsize::new(0),
        next_plugin_hmod: AtomicU64::new(0x0000_7FFE_5000_0000),
        loaded_guest_modules: Mutex::new(BTreeMap::new()),
        loading_guest_dlls: Mutex::new(BTreeSet::new()),
        last_dll_load_error: Mutex::new(None),
        last_delay_load_error: Mutex::new(None),
        next_dll_tls_index: AtomicU32::new(1),
        dll_tls_templates: Mutex::new(Vec::new()),
        guest_veh_handles: Mutex::new(Vec::new()),
        guest_onexit_callbacks: Mutex::new(Vec::new()),
        thread_local_atexit_cb: Mutex::new(0),
        guest_signal_handlers: Mutex::new(BTreeMap::new()),
        counters: Mutex::new(Vec::new()),
        rand_seed: AtomicU32::new(1),
        dynamic_load_library_calls: AtomicU64::new(0),
        dynamic_get_proc_address_calls: AtomicU64::new(0),
        guest_exited: AtomicBool::new(false),
        guest_exit_code: AtomicU32::new(0),
        exit_via: Mutex::new("EntryReturn".to_owned()),
    });

    let mut arena =
        ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
    {
        let mut thunks = env
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            let target = hle_target_addr_for(&env, dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
            let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
            let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
            thunks.insert((dll.to_owned(), sym.to_owned()), addr);
        }
    }
    arena.finalize_rx().expect("finalize RX");

    let os_ext = al_hle::win64_os_ext::default_os_ext();
    os_ext.userenv_net_ext.reset();
    os_ext.attach_vfs(Arc::clone(&env.vfs));
    os_ext.attach_recorder(Arc::new(env.recorder.clone()));
    os_ext.attach_threading(Arc::clone(&env.threading));
    os_ext.attach_windows(Arc::clone(&env.windows));
    os_ext.attach_input(Arc::clone(&env.input_runtime));
    os_ext.attach_last_error_setter(Some(set_last_error));

    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let active_guard = ActiveEnvGuard;

    // 2. Verify resolve_runtime_export resolves every userenv/netapi32/dnsapi export to a non-null RX thunk.
    let hle_lookup = LinuxHleLookup { env: &env };
    let guests = env.snapshot_guest_export_records();
    for (dll, syms) in [
        ("userenv.dll", &userenv_syms[..]),
        ("netapi32.dll", &netapi32_syms[..]),
        ("dnsapi.dll", &dnsapi_syms[..]),
    ] {
        for &sym in syms {
            let resolved = resolve_runtime_export(
                ExportLookupStart::SyntheticHle(dll),
                &ForwardedSymbol::Name(sym.to_owned()),
                &guests,
                synthetic_hle_forwarders(),
                &hle_lookup,
            )
            .unwrap_or_else(|e| panic!("resolve_runtime_export({dll}!{sym}) failed: {e:?}"));
            assert_eq!(resolved.hops(), 0);
            assert_ne!(resolved.address(), 0);
            assert_eq!(
                Some(resolved.address()),
                env.hle_thunk_exact_for(dll, sym),
                "{dll}!{sym} should resolve to pre-emitted RX thunk"
            );
        }
    }

    // 3. LoadLibrary/GetModuleHandle/GetProcAddress and invoke GetUserProfileDirectoryW, NetGetJoinInformation + NetApiBufferFree, and DnsQuery_W.
    unsafe {
        let h_userenv_load = hle_load_library_a(c"userenv.dll".as_ptr().cast());
        let h_userenv_get = hle_get_module_handle_a(c"userenv.dll".as_ptr().cast());
        assert!(!h_userenv_load.is_null());
        assert_eq!(h_userenv_load, h_userenv_get);

        let h_netapi32_load = hle_load_library_a(c"netapi32.dll".as_ptr().cast());
        let h_netapi32_get = hle_get_module_handle_a(c"netapi32.dll".as_ptr().cast());
        assert!(!h_netapi32_load.is_null());
        assert_eq!(h_netapi32_load, h_netapi32_get);

        let h_dnsapi_load = hle_load_library_a(c"dnsapi.dll".as_ptr().cast());
        let h_dnsapi_get = hle_get_module_handle_a(c"dnsapi.dll".as_ptr().cast());
        assert!(!h_dnsapi_load.is_null());
        assert_eq!(h_dnsapi_load, h_dnsapi_get);

        assert_ne!(h_userenv_load, h_netapi32_load);
        assert_ne!(h_userenv_load, h_dnsapi_load);
        assert_ne!(h_netapi32_load, h_dnsapi_load);

        for (dll, h_mod, syms) in [
            ("userenv.dll", h_userenv_load, &userenv_syms[..]),
            ("netapi32.dll", h_netapi32_load, &netapi32_syms[..]),
            ("dnsapi.dll", h_dnsapi_load, &dnsapi_syms[..]),
        ] {
            for &sym in syms {
                let sym_c = std::ffi::CString::new(sym).expect("CString");
                let proc_ptr = hle_get_proc_address(h_mod, sym_c.as_ptr().cast());
                assert!(
                    !proc_ptr.is_null(),
                    "GetProcAddress({dll}, {sym}) returned null"
                );
                assert_eq!(
                    Some(proc_ptr as usize as u64),
                    env.hle_thunk_exact_for(dll, sym)
                );
            }
        }

        let p_get_prof_w =
            hle_get_proc_address(h_userenv_load, c"GetUserProfileDirectoryW".as_ptr().cast());
        let p_net_join =
            hle_get_proc_address(h_netapi32_load, c"NetGetJoinInformation".as_ptr().cast());
        let p_net_free = hle_get_proc_address(h_netapi32_load, c"NetApiBufferFree".as_ptr().cast());
        let p_dns_query_w = hle_get_proc_address(h_dnsapi_load, c"DnsQuery_W".as_ptr().cast());

        let f_get_prof_w: unsafe extern "win64" fn(usize, *mut u16, *mut u32) -> i32 =
            std::mem::transmute(p_get_prof_w);
        let f_net_join: unsafe extern "win64" fn(*const u16, *mut *mut u16, *mut u32) -> u32 =
            std::mem::transmute(p_net_join);
        let f_net_free: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(p_net_free);
        let f_dns_query_w: unsafe extern "win64" fn(
            *const u16,
            u16,
            u32,
            *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(p_dns_query_w);

        // userenv.dll!GetUserProfileDirectoryW
        let mut dir_buf = [0u16; 64];
        let mut dir_len = dir_buf.len() as u32;
        assert_eq!(f_get_prof_w(0, dir_buf.as_mut_ptr(), &raw mut dir_len), 1);
        assert_eq!(hle_get_last_error(), 0);
        let expected_len = SANDBOX_USER_PROFILE_DIR.encode_utf16().count() + 1;
        assert_eq!(dir_len as usize, expected_len);
        assert_eq!(dir_buf[expected_len - 1], 0);
        let profile_dir = String::from_utf16_lossy(&dir_buf[..expected_len - 1]);
        assert_eq!(profile_dir, SANDBOX_USER_PROFILE_DIR);

        // netapi32.dll!NetGetJoinInformation + NetApiBufferFree
        let mut join_name_ptr: *mut u16 = ptr::null_mut();
        let mut join_type = 0u32;
        assert_eq!(
            f_net_join(ptr::null(), &raw mut join_name_ptr, &raw mut join_type),
            NERR_SUCCESS
        );
        assert_eq!(join_type, NET_SETUP_WORKGROUP_NAME);
        assert!(!join_name_ptr.is_null());
        assert_eq!(os_ext.userenv_net_ext.tracked_net_buffer_count(), 1);
        let mut join_units = Vec::new();
        let mut idx = 0usize;
        loop {
            let u = ptr::read_unaligned(join_name_ptr.add(idx));
            if u == 0 {
                break;
            }
            join_units.push(u);
            idx += 1;
        }
        assert_eq!(
            String::from_utf16_lossy(&join_units),
            SANDBOX_WORKGROUP_NAME
        );
        assert_eq!(f_net_free(join_name_ptr.cast()), NERR_SUCCESS);
        assert_eq!(os_ext.userenv_net_ext.tracked_net_buffer_count(), 0);

        // dnsapi.dll!DnsQuery_W (strictly offline failure + null results)
        let host_w = to_wide_z("example.com");
        let mut dns_results: *mut c_void = 0x1234usize as *mut c_void;
        assert_eq!(
            f_dns_query_w(
                host_w.as_ptr(),
                1, // DNS_TYPE_A
                0,
                ptr::null_mut(),
                &raw mut dns_results,
                ptr::null_mut(),
            ),
            DNS_ERROR_RCODE_NAME_ERROR
        );
        assert!(dns_results.is_null());

        // Allocate one join buffer without freeing to confirm guard cleanup resets userenv_net_ext.
        let mut leaked_join_ptr: *mut u16 = ptr::null_mut();
        assert_eq!(
            f_net_join(ptr::null(), &raw mut leaked_join_ptr, ptr::null_mut()),
            NERR_SUCCESS
        );
        assert!(!leaked_join_ptr.is_null());
        assert_eq!(os_ext.userenv_net_ext.tracked_net_buffer_count(), 1);
    }

    let counters = env
        .counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let count_for = |dll: &str, sym: &str| -> u64 {
        counters
            .iter()
            .find(|c| c.dll_name == dll && c.symbol_name == sym)
            .map_or(0, |c| c.counter.load(Ordering::Relaxed))
    };
    assert_eq!(count_for("userenv.dll", "GetUserProfileDirectoryW"), 1);
    assert_eq!(count_for("netapi32.dll", "NetGetJoinInformation"), 2);
    assert_eq!(count_for("netapi32.dll", "NetApiBufferFree"), 1);
    assert_eq!(count_for("dnsapi.dll", "DnsQuery_W"), 1);

    drop(active_guard);
    assert_eq!(os_ext.userenv_net_ext.tracked_env_block_count(), 0);
    assert_eq!(os_ext.userenv_net_ext.tracked_net_buffer_count(), 0);
    assert_eq!(os_ext.userenv_net_ext.tracked_dns_buffer_count(), 0);
    assert_eq!(os_ext.userenv_net_ext.last_error(), 0);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux64_catalog_resolves_and_invokes_crypt32_ext_thunks() {
    use al_hle::win64_os_ext::crypt32_ext::{CRYPT_STRING_BASE64, CRYPT_STRING_NOCRLF};

    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let crypt32_ext_syms = [
        "CryptStringToBinaryA",
        "CryptStringToBinaryW",
        "CryptBinaryToStringW",
        "CertGetCertificateChain",
        "CertFreeCertificateChain",
        "CertVerifyCertificateChainPolicy",
        "CertGetNameStringA",
        "CertGetNameStringW",
        "CertFindCertificateInStore",
        "CertDuplicateCertificateContext",
        "CertCreateCertificateContext",
    ];
    let crypt32_all_syms = [
        "CertOpenSystemStoreA",
        "CertOpenSystemStoreW",
        "CertEnumCertificatesInStore",
        "CertGetCertificateContextProperty",
        "CertCloseStore",
        "CertFreeCertificateContext",
        "CryptProtectData",
        "CryptBinaryToStringA",
        "CryptStringToBinaryA",
        "CryptStringToBinaryW",
        "CryptBinaryToStringW",
        "CertGetCertificateChain",
        "CertFreeCertificateChain",
        "CertVerifyCertificateChainPolicy",
        "CertGetNameStringA",
        "CertGetNameStringW",
        "CertFindCertificateInStore",
        "CertDuplicateCertificateContext",
        "CertCreateCertificateContext",
    ];

    // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and resolves all crypt32 exports.
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }
    for sym in crypt32_all_syms {
        assert!(
            seen.contains(&("crypt32.dll", sym)),
            "missing (crypt32.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        assert_ne!(
            hle_target_addr_for_symbol("crypt32.dll", sym).unwrap_or(0),
            0,
            "expected non-null target for crypt32.dll!{sym}"
        );
    }

    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
    assert!(
        synthetic_hmods.contains_key("crypt32.dll"),
        "missing crypt32.dll in build_default_synthetic_hmods()"
    );

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "entry125-linux64-crypt32-unit",
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
    let async_io = Arc::new(AsyncIoManager::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let d3d12_com = D3D12ComBridge::new(
        caps,
        budget,
        None,
        Some(Arc::clone(&threading)),
        recorder.clone(),
    )
    .expect("d3d12 bridge");
    let dstorage_com = DStorageComBridge::new(
        Arc::clone(&vfs),
        Some(Arc::clone(&threading)),
        Some(Arc::clone(&d3d12_com)),
        recorder.clone(),
    );
    let input_runtime = Arc::new(InputRuntime::new());
    let audio_input_com = AudioInputComBridge::with_hardware_polling(
        recorder.clone(),
        Arc::clone(&input_runtime),
        false,
    );
    let peb = GuestPeb::new(
        0x1_4000_0000,
        r"T:\crypt32_probe.exe",
        "crypt32_probe.exe",
        PROCESS_HEAP_HANDLE,
    );
    let cmdline_a = Pin::new(b"crypt32_probe.exe\0".to_vec().into_boxed_slice());
    let cmdline_w = Pin::new(to_wide_z("crypt32_probe.exe").into_boxed_slice());
    let exe_c = Pin::new(b"crypt32_probe.exe\0".to_vec().into_boxed_slice());
    let exe_w = Pin::new(to_wide_z("crypt32_probe.exe").into_boxed_slice());
    let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
    let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
    let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
    let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
    let crt_data = build_crt_data(&CrtDataInit {
        cmdline_a: &cmdline_a,
        cmdline_w: &cmdline_w,
        exe_cstr: &exe_c,
        exe_wstr: &exe_w,
        argc: 1,
        argv_ptrs: &argv_ptrs,
        argv_w_ptrs: &argv_w_ptrs,
        env_ptrs_a: &env_ptrs_a,
        env_ptrs_w: &env_ptrs_w,
    });

    let env = Arc::new(LinuxExecEnv {
        recorder,
        live_gpu: false,
        guest_base: 0x1_4000_0000,
        guest_size: 0x4000,
        guest_entry_va: 0x1_4000_1000,
        guest_sections: Vec::new(),
        guest_exe_path: r"T:\crypt32_probe.exe".to_owned(),
        peb,
        tls_template: None,
        tls_callback_vas: Vec::new(),
        cmdline_a,
        cmdline_w,
        _exe_w: exe_w,
        argv_cstrs: vec![exe_c],
        _argv_wstrs: Vec::new(),
        argv_ptrs: Mutex::new(argv_ptrs),
        argv_w_ptrs: Mutex::new(argv_w_ptrs),
        _env_cstrs: Vec::new(),
        _env_wstrs: Vec::new(),
        _env_ptrs_a: env_ptrs_a,
        _env_ptrs_w: env_ptrs_w,
        env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
        env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
        crt_data,
        next_handle,
        sys_services: Arc::new(SysServicesRuntime::new(
            Arc::new(AtomicU64::new(0x8000_0000)),
            Arc::clone(&threading),
        )),
        threading,
        async_io,
        vfs,
        sandbox_c_root: None,
        guest_cwd: Mutex::new("T:\\".to_owned()),
        windows: Arc::new(WindowRuntime::new()),
        winsock: Arc::new(WinsockSandbox::new()),
        d3d12_com,
        dstorage_com,
        audio_input_com,
        input_runtime,
        vmem_regions: Mutex::new(BTreeMap::new()),
        file_mappings: Mutex::new(BTreeMap::new()),
        mapped_views: Mutex::new(BTreeMap::new()),
        crt_fds: Mutex::new(BTreeMap::new()),
        crt_streams: Mutex::new(BTreeMap::new()),
        crt_stdin: Mutex::new(CrtStdinState::default()),
        next_wait_reg: AtomicU64::new(0x7800_0001),
        wait_regs: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        conpty_bridges: Mutex::new(BTreeMap::new()),
        conpty_children: Mutex::new(BTreeMap::new()),
        conpty_child_threads: Mutex::new(BTreeSet::new()),
        iocp_file_keys: Mutex::new(BTreeMap::new()),
        toolhelp_snapshots: Mutex::new(BTreeMap::new()),
        stack_guarantee: AtomicU32::new(0x2000),
        find_handles: Mutex::new(BTreeMap::new()),
        crit_secs: Mutex::new(BTreeMap::new()),
        window_classes: Mutex::new(BTreeMap::new()),
        atom_to_wndproc: Mutex::new(BTreeMap::new()),
        hwnd_procs: Mutex::new(BTreeMap::new()),
        window_long_ptrs: Mutex::new(BTreeMap::new()),
        dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
        getenv_cache: Mutex::new(BTreeMap::new()),
        wgetenv_cache: Mutex::new(BTreeMap::new()),
        named_events: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        pointer_lock: None,
        next_class_atom: AtomicU32::new(0xC001),
        suspended_threads: Mutex::new(BTreeMap::new()),
        thread_os_tids: Mutex::new(BTreeMap::new()),
        fiber_contexts: Mutex::new(BTreeMap::new()),
        named_semaphores: Mutex::new(BTreeMap::new()),
        next_tp_work: AtomicU64::new(0xC900_0001),
        tp_works: Mutex::new(BTreeMap::new()),
        terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
        active_workers: (Mutex::new(0), Condvar::new()),
        seh_dispatch: Arc::new(SehDispatcher::new()),
        hle_thunks: Mutex::new(BTreeMap::new()),
        synthetic_hmods: Mutex::new(synthetic_hmods),
        hmod_to_canonical: Mutex::new(hmod_to_canonical),
        plugins: None,
        plugin_provided_imports: AtomicUsize::new(0),
        next_plugin_hmod: AtomicU64::new(0x0000_7FFE_5000_0000),
        loaded_guest_modules: Mutex::new(BTreeMap::new()),
        loading_guest_dlls: Mutex::new(BTreeSet::new()),
        last_dll_load_error: Mutex::new(None),
        last_delay_load_error: Mutex::new(None),
        next_dll_tls_index: AtomicU32::new(1),
        dll_tls_templates: Mutex::new(Vec::new()),
        guest_veh_handles: Mutex::new(Vec::new()),
        guest_onexit_callbacks: Mutex::new(Vec::new()),
        thread_local_atexit_cb: Mutex::new(0),
        guest_signal_handlers: Mutex::new(BTreeMap::new()),
        counters: Mutex::new(Vec::new()),
        rand_seed: AtomicU32::new(1),
        dynamic_load_library_calls: AtomicU64::new(0),
        dynamic_get_proc_address_calls: AtomicU64::new(0),
        guest_exited: AtomicBool::new(false),
        guest_exit_code: AtomicU32::new(0),
        exit_via: Mutex::new("EntryReturn".to_owned()),
    });

    let mut arena =
        ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
    {
        let mut thunks = env
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            let target = hle_target_addr_for(&env, dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
            let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
            let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
            thunks.insert((dll.to_owned(), sym.to_owned()), addr);
        }
    }
    arena.finalize_rx().expect("finalize RX");

    let os_ext = al_hle::win64_os_ext::default_os_ext();
    os_ext.attach_vfs(Arc::clone(&env.vfs));
    os_ext.attach_recorder(Arc::new(env.recorder.clone()));
    os_ext.attach_threading(Arc::clone(&env.threading));
    os_ext.attach_windows(Arc::clone(&env.windows));
    os_ext.attach_input(Arc::clone(&env.input_runtime));
    os_ext.attach_last_error_setter(Some(set_last_error));

    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let active_guard = ActiveEnvGuard;

    // 2. Verify resolve_runtime_export resolves every crypt32_ext export to a non-null RX thunk.
    let hle_lookup = LinuxHleLookup { env: &env };
    let guests = env.snapshot_guest_export_records();
    for sym in crypt32_ext_syms {
        let resolved = resolve_runtime_export(
            ExportLookupStart::SyntheticHle("crypt32.dll"),
            &ForwardedSymbol::Name(sym.to_owned()),
            &guests,
            synthetic_hle_forwarders(),
            &hle_lookup,
        )
        .unwrap_or_else(|e| panic!("resolve_runtime_export(crypt32.dll!{sym}) failed: {e:?}"));
        assert_eq!(resolved.hops(), 0);
        assert_ne!(resolved.address(), 0);
        assert_eq!(
            Some(resolved.address()),
            env.hle_thunk_exact_for("crypt32.dll", sym),
            "crypt32.dll!{sym} should resolve to pre-emitted RX thunk"
        );
    }

    // 3. LoadLibrary/GetProcAddress and invoke CryptBinaryToStringA / CryptStringToBinaryA Base64 roundtrip.
    unsafe {
        let h_crypt32 = hle_load_library_a(c"crypt32.dll".as_ptr().cast());
        assert!(!h_crypt32.is_null());
        assert_eq!(
            hle_get_module_handle_a(c"crypt32.dll".as_ptr().cast()),
            h_crypt32
        );

        for sym in crypt32_all_syms {
            let sym_c = std::ffi::CString::new(sym).expect("CString");
            let proc_ptr = hle_get_proc_address(h_crypt32, sym_c.as_ptr().cast());
            assert!(
                !proc_ptr.is_null(),
                "GetProcAddress(crypt32.dll, {sym}) returned null"
            );
            assert_eq!(
                Some(proc_ptr as usize as u64),
                env.hle_thunk_exact_for("crypt32.dll", sym)
            );
        }

        let p_bin_to_str_a =
            hle_get_proc_address(h_crypt32, c"CryptBinaryToStringA".as_ptr().cast());
        let p_str_to_bin_a =
            hle_get_proc_address(h_crypt32, c"CryptStringToBinaryA".as_ptr().cast());

        let f_bin_to_str_a: unsafe extern "win64" fn(
            *const u8,
            u32,
            u32,
            *mut u8,
            *mut u32,
        ) -> i32 = std::mem::transmute(p_bin_to_str_a);
        let f_str_to_bin_a: unsafe extern "win64" fn(
            *const u8,
            u32,
            u32,
            *mut u8,
            *mut u32,
            *mut u32,
            *mut u32,
        ) -> i32 = std::mem::transmute(p_str_to_bin_a);

        let payload = b"AnotherLayer-Entry125-Crypt32-Roundtrip!";
        let mut encoded_cap = 0u32;
        assert_eq!(
            f_bin_to_str_a(
                payload.as_ptr(),
                payload.len() as u32,
                CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF,
                ptr::null_mut(),
                &raw mut encoded_cap,
            ),
            1
        );
        assert!(encoded_cap > 1);

        let mut encoded_buf = vec![0u8; encoded_cap as usize];
        let mut encoded_len = encoded_cap;
        assert_eq!(
            f_bin_to_str_a(
                payload.as_ptr(),
                payload.len() as u32,
                CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF,
                encoded_buf.as_mut_ptr(),
                &raw mut encoded_len,
            ),
            1
        );
        assert_eq!(encoded_len + 1, encoded_cap);
        assert_eq!(encoded_buf[encoded_len as usize], 0);

        let mut decoded_len = 0u32;
        assert_eq!(
            f_str_to_bin_a(
                encoded_buf.as_ptr(),
                encoded_len,
                CRYPT_STRING_BASE64,
                ptr::null_mut(),
                &raw mut decoded_len,
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            1
        );
        assert_eq!(decoded_len as usize, payload.len());

        let mut decoded_buf = vec![0u8; decoded_len as usize];
        assert_eq!(
            f_str_to_bin_a(
                encoded_buf.as_ptr(),
                encoded_len,
                CRYPT_STRING_BASE64,
                decoded_buf.as_mut_ptr(),
                &raw mut decoded_len,
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            1
        );
        assert_eq!(decoded_buf.as_slice(), payload);
    }

    let counters = env
        .counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let count_for = |sym: &str| -> u64 {
        counters
            .iter()
            .find(|c| c.dll_name == "crypt32.dll" && c.symbol_name == sym)
            .map_or(0, |c| c.counter.load(Ordering::Relaxed))
    };
    assert_eq!(count_for("CryptBinaryToStringA"), 2);
    assert_eq!(count_for("CryptStringToBinaryA"), 2);
    drop(active_guard);
}

#[test]
fn init_security_cookie_if_default_handles_default_custom_unused_readonly_and_oob() {
    use al_loader::load_config::{
        IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, IMAGE_GUARD_SECURITY_COOKIE_UNUSED,
    };
    use al_loader::{
        CoffHeader, DataDirectory, OptionalHeader64, SectionHeader, IMAGE_DOS_SIGNATURE,
        IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    };

    const IMG_BASE: u64 = 0x0000_0001_4000_0000;
    const RDATA_RVA: u32 = 0x1000;
    const DATA_RVA: u32 = 0x2000;
    const COMPLEMENT_SENTINEL: u64 = 0xFFFF_D466_D220_5DCD;

    let make_pe = |data_characteristics: u32| Pe64Image {
        e_lfanew: 0x80,
        coff: CoffHeader {
            machine: IMAGE_FILE_MACHINE_AMD64,
            number_of_sections: 2,
            time_date_stamp: 0x1234_5678,
            pointer_to_symbol_table: 0,
            number_of_symbols: 0,
            size_of_optional_header: 240,
            characteristics: 0x0022,
        },
        optional: OptionalHeader64 {
            magic: IMAGE_NT_OPTIONAL_HDR64_MAGIC,
            major_linker_version: 14,
            minor_linker_version: 0,
            size_of_code: 0x200,
            address_of_entry_point: 0x1000,
            image_base: IMG_BASE,
            section_alignment: 0x1000,
            file_alignment: 0x200,
            size_of_image: 0x3000,
            size_of_headers: 0x400,
            subsystem: 3,
            dll_characteristics: 0,
            number_of_rva_and_sizes: 16,
            data_directories: vec![DataDirectory::default(); 16],
        },
        sections: vec![
            SectionHeader {
                name: ".rdata".to_owned(),
                virtual_size: 0x200,
                virtual_address: RDATA_RVA,
                size_of_raw_data: 0x200,
                pointer_to_raw_data: 0x400,
                characteristics: 0x4000_0040, // MEM_READ
            },
            SectionHeader {
                name: ".data".to_owned(),
                virtual_size: 0x200,
                virtual_address: DATA_RVA,
                size_of_raw_data: 0x200,
                pointer_to_raw_data: 0x600,
                characteristics: data_characteristics,
            },
        ],
        imports: Vec::new(),
        delay_imports: Vec::new(),
    };

    let make_lc = |cookie_rva: u64, guard_flags: Option<u32>| LoadConfig64 {
        size: 152,
        time_date_stamp: 0,
        major_version: 0,
        minor_version: 0,
        global_flags_clear: 0,
        global_flags_set: 0,
        critical_section_default_timeout: 0,
        decommit_free_block_threshold: 0,
        decommit_total_free_threshold: 0,
        lock_prefix_table: 0,
        maximum_allocation_size: 0,
        virtual_memory_threshold: 0,
        process_affinity_mask: 0,
        process_heap_flags: None,
        csd_version: None,
        dependent_load_flags: None,
        edit_list: None,
        security_cookie: Some(IMG_BASE + cookie_rva),
        se_handler_table: None,
        se_handler_count: None,
        guard_cf_check_function_pointer: None,
        guard_cf_dispatch_function_pointer: None,
        guard_cf_function_table: None,
        guard_cf_function_count: None,
        guard_flags,
        code_integrity: None,
        guard_address_taken_iat_entry_table: None,
        guard_address_taken_iat_entry_count: None,
        guard_long_jump_target_table: None,
        guard_long_jump_target_count: None,
        dynamic_value_reloc_table: None,
        chpe_metadata_pointer: None,
        guard_rf_failure_routine: None,
        guard_rf_failure_routine_function_pointer: None,
        dynamic_value_reloc_table_offset: None,
        dynamic_value_reloc_table_section: None,
        reserved2: None,
        guard_rf_verify_stack_pointer_function_pointer: None,
        hot_patch_table_offset: None,
        reserved3: None,
        enclave_configuration_pointer: None,
        volatile_metadata_pointer: None,
        guard_eh_continuation_table: None,
        guard_eh_continuation_count: None,
        guard_xfg_check_function_pointer: None,
        guard_xfg_dispatch_function_pointer: None,
        guard_xfg_table_dispatch_function_pointer: None,
        cast_guard_os_determined_failure_mode: None,
        guard_memcpy_function_pointer: None,
        uma_function_pointers: None,
    };

    let read_slot = |buf: &[u8], rva: usize| -> u64 {
        u64::from_le_bytes(buf[rva..rva + 8].try_into().unwrap())
    };
    let write_slot = |buf: &mut [u8], rva: usize, val: u64| {
        buf[rva..rva + 8].copy_from_slice(&val.to_le_bytes());
    };

    let pe_rw = make_pe(0xC000_0040); // MEM_READ | MEM_WRITE
    let lc_rw = make_lc(u64::from(DATA_RVA + 0x20), Some(0));

    // 1. Replaces DEFAULT_SECURITY_COOKIE_64 with non-zero, non-default, 48-bit masked cookie
    //    and leaves adjacent complement slot untouched.
    let mut mapped = vec![0u8; 0x3000];
    write_slot(
        &mut mapped,
        (DATA_RVA + 0x20) as usize,
        DEFAULT_SECURITY_COOKIE_64,
    );
    write_slot(&mut mapped, (DATA_RVA + 0x28) as usize, COMPLEMENT_SENTINEL);
    let written = init_security_cookie_if_default(&pe_rw, &lc_rw, &mut mapped, 0x7FFF_0000_0000)
        .expect("default cookie should be initialized");
    assert_ne!(written, 0);
    assert_ne!(written, DEFAULT_SECURITY_COOKIE_64);
    assert_eq!(written & !SECURITY_COOKIE_MASK_48, 0);
    assert_eq!(read_slot(&mapped, (DATA_RVA + 0x20) as usize), written);
    assert_eq!(
        read_slot(&mapped, (DATA_RVA + 0x28) as usize),
        COMPLEMENT_SENTINEL
    );

    // 2. Replaces 0 sentinel in writable section as well.
    let mut mapped_zero = vec![0u8; 0x3000];
    let written_zero =
        init_security_cookie_if_default(&pe_rw, &lc_rw, &mut mapped_zero, 0x7FFF_0000_0000)
            .expect("zero cookie should be initialized");
    assert_ne!(written_zero, 0);
    assert_ne!(written_zero, DEFAULT_SECURITY_COOKIE_64);
    assert_eq!(written_zero & !SECURITY_COOKIE_MASK_48, 0);
    assert_eq!(
        read_slot(&mapped_zero, (DATA_RVA + 0x20) as usize),
        written_zero
    );

    // 3. Leaves already-customized cookie untouched.
    const CUSTOM_COOKIE: u64 = 0x0000_1234_5678_9ABC;
    let mut mapped_custom = vec![0u8; 0x3000];
    write_slot(
        &mut mapped_custom,
        (DATA_RVA + 0x20) as usize,
        CUSTOM_COOKIE,
    );
    assert_eq!(
        init_security_cookie_if_default(&pe_rw, &lc_rw, &mut mapped_custom, 0x7FFF_0000_0000),
        None
    );
    assert_eq!(
        read_slot(&mapped_custom, (DATA_RVA + 0x20) as usize),
        CUSTOM_COOKIE
    );

    // 4. Respects IMAGE_GUARD_SECURITY_COOKIE_UNUSED.
    let lc_unused = make_lc(
        u64::from(DATA_RVA + 0x20),
        Some(IMAGE_GUARD_SECURITY_COOKIE_UNUSED),
    );
    let mut mapped_unused = vec![0u8; 0x3000];
    write_slot(
        &mut mapped_unused,
        (DATA_RVA + 0x20) as usize,
        DEFAULT_SECURITY_COOKIE_64,
    );
    assert_eq!(
        init_security_cookie_if_default(&pe_rw, &lc_unused, &mut mapped_unused, 0x7FFF_0000_0000),
        None
    );
    assert_eq!(
        read_slot(&mapped_unused, (DATA_RVA + 0x20) as usize),
        DEFAULT_SECURITY_COOKIE_64
    );

    // 5. Skips safely if slot is in a read-only section.
    let lc_ro = make_lc(u64::from(RDATA_RVA + 0x40), Some(0));
    let mut mapped_ro = vec![0u8; 0x3000];
    write_slot(
        &mut mapped_ro,
        (RDATA_RVA + 0x40) as usize,
        DEFAULT_SECURITY_COOKIE_64,
    );
    assert_eq!(
        init_security_cookie_if_default(&pe_rw, &lc_ro, &mut mapped_ro, 0x7FFF_0000_0000),
        None
    );
    assert_eq!(
        read_slot(&mapped_ro, (RDATA_RVA + 0x40) as usize),
        DEFAULT_SECURITY_COOKIE_64
    );

    // 6. Skips safely if slot is out of bounds.
    let lc_oob = make_lc(0x4000, Some(0));
    assert_eq!(
        init_security_cookie_if_default(&pe_rw, &lc_oob, &mut mapped_ro, 0x7FFF_0000_0000),
        None
    );

    // 7. End-to-end MappedPe64Image + parse_load_config via init_pe64_security_cookie.
    let mut raw_pe = vec![0u8; 0x800];
    let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    write_u16(&mut raw_pe, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut raw_pe, 0x3C, 0x80);
    write_u32(&mut raw_pe, 0x80, IMAGE_NT_SIGNATURE);
    let coff = 0x84;
    write_u16(&mut raw_pe, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut raw_pe, coff + 2, 2);
    write_u16(&mut raw_pe, coff + 16, 240);
    write_u16(&mut raw_pe, coff + 18, 0x0022);
    let opt = coff + 20;
    write_u16(&mut raw_pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut raw_pe, opt + 16, 0x1000);
    write_u64(&mut raw_pe, opt + 24, IMG_BASE);
    write_u32(&mut raw_pe, opt + 32, 0x1000);
    write_u32(&mut raw_pe, opt + 36, 0x200);
    write_u32(&mut raw_pe, opt + 56, 0x3000);
    write_u32(&mut raw_pe, opt + 60, 0x400);
    write_u16(&mut raw_pe, opt + 68, 3);
    write_u32(&mut raw_pe, opt + 108, 16);
    let dd_off = opt + 112 + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * 8;
    write_u32(&mut raw_pe, dd_off, RDATA_RVA);
    write_u32(&mut raw_pe, dd_off + 4, 152);
    let sec0 = opt + 240;
    raw_pe[sec0..sec0 + 6].copy_from_slice(b".rdata");
    write_u32(&mut raw_pe, sec0 + 8, 0x200);
    write_u32(&mut raw_pe, sec0 + 12, RDATA_RVA);
    write_u32(&mut raw_pe, sec0 + 16, 0x200);
    write_u32(&mut raw_pe, sec0 + 20, 0x400);
    write_u32(&mut raw_pe, sec0 + 36, 0x4000_0040);
    let sec1 = sec0 + 40;
    raw_pe[sec1..sec1 + 5].copy_from_slice(b".data");
    write_u32(&mut raw_pe, sec1 + 8, 0x200);
    write_u32(&mut raw_pe, sec1 + 12, DATA_RVA);
    write_u32(&mut raw_pe, sec1 + 16, 0x200);
    write_u32(&mut raw_pe, sec1 + 20, 0x600);
    write_u32(&mut raw_pe, sec1 + 36, 0xC000_0040);
    // LoadConfig64 in .rdata (file offset 0x400)
    write_u32(&mut raw_pe, 0x400, 152);
    write_u64(
        &mut raw_pe,
        0x400 + 88,
        IMG_BASE + u64::from(DATA_RVA + 0x20),
    );
    write_u32(&mut raw_pe, 0x400 + 144, 0);
    // Cookie + complement in .data (file offset 0x600)
    write_u64(&mut raw_pe, 0x620, DEFAULT_SECURITY_COOKIE_64);
    write_u64(&mut raw_pe, 0x628, COMPLEMENT_SENTINEL);

    let pe_parsed = Pe64Image::parse(&raw_pe).expect("parse synthetic PE");
    let mut mapped_pe =
        MappedPe64Image::map_from_pe(&raw_pe, &pe_parsed, None).expect("map synthetic PE");
    let mapped_cookie =
        init_pe64_security_cookie(&pe_parsed, &raw_pe, &mut mapped_pe).expect("cookie init");
    assert_ne!(mapped_cookie, 0);
    assert_ne!(mapped_cookie, DEFAULT_SECURITY_COOKIE_64);
    assert_eq!(mapped_cookie & !SECURITY_COOKIE_MASK_48, 0);
    let mapped_slice = mapped_pe.as_slice();
    assert_eq!(
        read_slot(mapped_slice, (DATA_RVA + 0x20) as usize),
        mapped_cookie
    );
    assert_eq!(
        read_slot(mapped_slice, (DATA_RVA + 0x28) as usize),
        COMPLEMENT_SENTINEL
    );
}

#[test]
fn sdl3_raylib_wgpu_100_catalog_has_zero_duplicates_and_resolves_all_exports() {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let required: &[(&str, &str)] = &[
        ("version.dll", "GetFileVersionInfoSizeA"),
        ("version.dll", "GetFileVersionInfoA"),
        ("version.dll", "VerQueryValueA"),
        ("setupapi.dll", "SetupDiGetClassDevsA"),
        ("setupapi.dll", "SetupDiGetDeviceInstanceIdA"),
        ("setupapi.dll", "CM_Locate_DevNodeA"),
        ("setupapi.dll", "CM_Get_Parent"),
        ("setupapi.dll", "CM_Get_Device_IDA"),
        ("imm32.dll", "ImmSetCompositionStringW"),
        ("imm32.dll", "ImmGetCandidateListW"),
        ("imm32.dll", "ImmGetCompositionFontW"),
        ("imm32.dll", "ImmGetIMEFileNameA"),
        ("ole32.dll", "CLSIDFromString"),
        ("oleaut32.dll", "SysFreeString"),
        ("shell32.dll", "DragFinish"),
        ("shell32.dll", "DragQueryPoint"),
        ("shell32.dll", "SHBrowseForFolderW"),
        ("shell32.dll", "SHGetPathFromIDListW"),
        ("gdi32.dll", "GetPixelFormat"),
        ("gdi32.dll", "DescribePixelFormat"),
        ("gdi32.dll", "CreateDCW"),
        ("gdi32.dll", "GetDeviceGammaRamp"),
        ("gdi32.dll", "SetDeviceGammaRamp"),
        ("gdi32.dll", "GetICMProfileW"),
        ("gdi32.dll", "GetTextMetricsW"),
        ("gdi32.dll", "GetTextExtentPoint32A"),
        ("gdi32.dll", "SetPixel"),
        ("kernel32.dll", "SetThreadExecutionState"),
        ("kernel32.dll", "SetEndOfFile"),
        ("kernel32.dll", "GetStringTypeW"),
        ("kernel32.dll", "ReadConsoleW"),
        ("kernel32.dll", "LCMapStringW"),
        ("kernel32.dll", "CompareStringW"),
        ("kernel32.dll", "CompareStringA"),
        ("kernel32.dll", "UnhandledExceptionFilter"),
        ("kernel32.dll", "SystemTimeToTzSpecificLocalTime"),
        ("kernel32.dll", "RtlPcToFileHeader"),
        ("kernel32.dll", "GetLocaleInfoA"),
        ("kernel32.dll", "GetSystemPowerStatus"),
        ("kernel32.dll", "GenerateConsoleCtrlEvent"),
        ("kernel32.dll", "IsWow64Process"),
        ("kernel32.dll", "MulDiv"),
        ("kernel32.dll", "FreeLibraryAndExitThread"),
        ("user32.dll", "BringWindowToTop"),
        ("user32.dll", "ChangeDisplaySettingsExW"),
        ("user32.dll", "ChangeWindowMessageFilterEx"),
        ("user32.dll", "CheckMenuItem"),
        ("user32.dll", "CreateIconFromResource"),
        ("user32.dll", "DeleteMenu"),
        ("user32.dll", "DestroyCursor"),
        ("user32.dll", "EnableMenuItem"),
        ("user32.dll", "EnableWindow"),
        ("user32.dll", "EnumClipboardFormats"),
        ("user32.dll", "EnumDisplayDevicesW"),
        ("user32.dll", "EnumDisplaySettingsExW"),
        ("user32.dll", "FlashWindow"),
        ("user32.dll", "GetActiveWindow"),
        ("user32.dll", "GetClassInfoExW"),
        ("user32.dll", "GetClassLongPtrW"),
        ("user32.dll", "GetClipCursor"),
        ("user32.dll", "GetClipboardFormatNameA"),
        ("user32.dll", "GetClipboardSequenceNumber"),
        ("user32.dll", "GetDesktopWindow"),
        ("user32.dll", "GetFocus"),
        ("user32.dll", "GetLayeredWindowAttributes"),
        ("user32.dll", "GetMenu"),
        ("user32.dll", "GetMessagePos"),
        ("user32.dll", "GetQueueStatus"),
        ("user32.dll", "GetWindowPlacement"),
        ("user32.dll", "InsertMenuW"),
        ("user32.dll", "IntersectRect"),
        ("user32.dll", "LoadImageW"),
        ("user32.dll", "MonitorFromPoint"),
        ("user32.dll", "OffsetRect"),
        ("user32.dll", "PtInRect"),
        ("user32.dll", "RegisterClipboardFormatW"),
        ("user32.dll", "RegisterWindowMessageA"),
        ("user32.dll", "RegisterWindowMessageW"),
        ("user32.dll", "SetActiveWindow"),
        ("user32.dll", "SetLayeredWindowAttributes"),
        ("user32.dll", "SetParent"),
        ("user32.dll", "SetRect"),
        ("user32.dll", "SetRectEmpty"),
        ("user32.dll", "SetWindowPlacement"),
        ("user32.dll", "SetWindowsHookExW"),
        ("user32.dll", "TrackPopupMenu"),
        ("user32.dll", "ValidateRect"),
        ("user32.dll", "WaitMessage"),
    ];
    assert_eq!(required.len(), 88);
    for &(dll, sym) in required {
        assert!(
            seen.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        assert!(
            hle_target_addr_for_symbol(dll, sym).is_some(),
            "missing hle_target_addr_for_symbol({dll}, {sym})"
        );
    }
    assert_eq!(
        resolve_ordinal_symbol("OLEAUT32.dll", 6),
        Some("SysFreeString")
    );
}

#[test]
fn alacritty_100_and_wintrust_imagehlp_catalog_has_zero_duplicates_and_resolves_all_exports() {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let required: &[(&str, &str)] = &[
        ("kernel32.dll", "GetProcessId"),
        ("kernel32.dll", "RegisterWaitForSingleObject"),
        ("kernel32.dll", "UnregisterWait"),
        ("kernel32.dll", "ReadDirectoryChangesW"),
        ("kernel32.dll", "WriteFileEx"),
        ("kernel32.dll", "GetWindowsDirectoryW"),
        ("kernel32.dll", "CreatePseudoConsole"),
        ("kernel32.dll", "ResizePseudoConsole"),
        ("kernel32.dll", "ClosePseudoConsole"),
        ("advapi32.dll", "RevertToSelf"),
        ("advapi32.dll", "ImpersonateAnonymousToken"),
        ("ntdll.dll", "NtOpenFile"),
        ("ntdll.dll", "NtCreateNamedPipeFile"),
        ("opengl32.dll", "wglShareLists"),
        ("opengl32.dll", "wglGetCurrentDC"),
        ("user32.dll", "GetClassNameW"),
        ("user32.dll", "RedrawWindow"),
        ("user32.dll", "MonitorFromRect"),
        ("user32.dll", "MapVirtualKeyExW"),
        ("user32.dll", "MsgWaitForMultipleObjectsEx"),
        ("user32.dll", "GetSystemMenu"),
        ("user32.dll", "InvalidateRgn"),
        ("imm32.dll", "ImmAssociateContextEx"),
        ("ucrtbase.dll", "_hypotf"),
        ("wintrust.dll", "WinVerifyTrust"),
        ("wintrust.dll", "WinVerifyTrustEx"),
        ("wintrust.dll", "WTHelperProvDataFromStateData"),
        ("wintrust.dll", "WTHelperGetProvSignerFromChain"),
        ("wintrust.dll", "WTHelperGetProvCertFromChain"),
        ("wintrust.dll", "CryptCATAdminAcquireContext"),
        ("wintrust.dll", "CryptCATAdminAcquireContext2"),
        ("wintrust.dll", "CryptCATAdminReleaseContext"),
        ("wintrust.dll", "CryptCATAdminEnumCatalogFromHash"),
        ("wintrust.dll", "CryptCATAdminReleaseCatalogContext"),
        ("wintrust.dll", "CryptCATCatalogInfoFromContext"),
        ("imagehlp.dll", "CheckSumMappedFile"),
        ("imagehlp.dll", "ImageNtHeader"),
        ("imagehlp.dll", "MakeSureDirectoryPathExists"),
    ];
    assert_eq!(required.len(), 38);
    for &(dll, sym) in required {
        assert!(
            seen.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        assert!(
            hle_target_addr_for_symbol(dll, sym).is_some(),
            "missing hle_target_addr_for_symbol({dll}, {sym})"
        );
    }

    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
    for dll in ["wintrust.dll", "imagehlp.dll"] {
        let hmod = synthetic_hmods
            .get(dll)
            .copied()
            .unwrap_or_else(|| panic!("missing {dll} in build_default_synthetic_hmods()"));
        assert_eq!(hmod_to_canonical.get(&hmod).map(String::as_str), Some(dll));
    }

    // Invoke WinVerifyTrust -> 0x800B0100 (TRUST_E_NOSIGNATURE)
    let wvt_addr = hle_target_addr_for_symbol("wintrust.dll", "WinVerifyTrust")
        .expect("WinVerifyTrust target");
    let f_wvt: unsafe extern "win64" fn(*mut c_void, *mut [u8; 16], *mut c_void) -> i32 =
        unsafe { std::mem::transmute(wvt_addr as usize) };
    let mut action = [0u8; 16];
    let mut wvt_data = [0u8; 88];
    let wvt_status = unsafe {
        f_wvt(
            ptr::null_mut(),
            &raw mut action,
            wvt_data.as_mut_ptr().cast(),
        )
    };
    assert_eq!(wvt_status, 0x800B_0100u32 as i32);

    // Invoke GetProcessId((HANDLE)-1) -> non-zero PID
    let pid_addr =
        hle_target_addr_for_symbol("kernel32.dll", "GetProcessId").expect("GetProcessId target");
    let f_get_pid: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(pid_addr as usize) };
    let pid = unsafe { f_get_pid((-1isize) as *mut c_void) };
    assert!(pid > 0, "expected non-zero GetProcessId(-1), got {pid}");
}

#[test]
fn ucrt_cli_ext_ripgrep_jq_100_catalog_has_zero_duplicates_and_resolves_all_exports() {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let required: &[(&str, &str)] = &[
        ("kernel32.dll", "GetComputerNameExW"),
        ("ntdll.dll", "NtQueryVolumeInformationFile"),
        ("shlwapi.dll", "PathIsRelativeA"),
        ("ucrtbase.dll", "mbrtowc"),
        ("ucrtbase.dll", "mbsrtowcs"),
        ("ucrtbase.dll", "wcrtomb"),
        ("ucrtbase.dll", "__p__environ"),
        ("ucrtbase.dll", "__p__wenviron"),
        ("ucrtbase.dll", "_fullpath"),
        ("ucrtbase.dll", "_lock_file"),
        ("ucrtbase.dll", "_stat64"),
        ("ucrtbase.dll", "_unlock_file"),
        ("ucrtbase.dll", "_j0"),
        ("ucrtbase.dll", "_j1"),
        ("ucrtbase.dll", "_jn"),
        ("ucrtbase.dll", "_y0"),
        ("ucrtbase.dll", "_y1"),
        ("ucrtbase.dll", "_yn"),
        ("ucrtbase.dll", "acosh"),
        ("ucrtbase.dll", "asinh"),
        ("ucrtbase.dll", "atanh"),
        ("ucrtbase.dll", "erf"),
        ("ucrtbase.dll", "erfc"),
        ("ucrtbase.dll", "expm1"),
        ("ucrtbase.dll", "fdim"),
        ("ucrtbase.dll", "fmax"),
        ("ucrtbase.dll", "fmin"),
        ("ucrtbase.dll", "frexp"),
        ("ucrtbase.dll", "logb"),
        ("ucrtbase.dll", "modf"),
        ("ucrtbase.dll", "nearbyint"),
        ("ucrtbase.dll", "nextafter"),
        ("ucrtbase.dll", "remainder"),
        ("ucrtbase.dll", "tgamma"),
        ("ucrtbase.dll", "__intrinsic_setjmp"),
        ("ucrtbase.dll", "raise"),
        ("ucrtbase.dll", "__stdio_common_vfprintf"),
        ("ucrtbase.dll", "__stdio_common_vsprintf"),
        ("ucrtbase.dll", "_isatty"),
        ("ucrtbase.dll", "_setmode"),
        ("ucrtbase.dll", "clearerr"),
        ("ucrtbase.dll", "strspn"),
        ("ucrtbase.dll", "wcsnlen"),
        ("ucrtbase.dll", "__daylight"),
        ("ucrtbase.dll", "__timezone"),
        ("ucrtbase.dll", "__tzname"),
        ("ucrtbase.dll", "_localtime64_s"),
        ("ucrtbase.dll", "_mkgmtime64"),
        ("ucrtbase.dll", "_mktime64"),
        ("ucrtbase.dll", "rand_s"),
    ];
    assert_eq!(required.len(), 50);
    for &(dll, sym) in required {
        assert!(
            seen.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        assert!(
            hle_target_addr_for_symbol(dll, sym).is_some(),
            "missing hle_target_addr_for_symbol({dll}, {sym})"
        );
    }
}

#[test]
fn win64_f64_xmm0_return_and_xmm6_15_preserved_across_hle_thunks() {
    #[unsafe(naked)]
    unsafe extern "C" fn invoke_win64_f64_thunk(
        _thunk_addr: u64,
        _arg_bits: u64,
        _expected_xmm6_15: *const u128,
        _observed_xmm6_15: *mut u128,
    ) -> u64 {
        core::arch::naked_asm!(
            "push r12",
            "sub rsp, 0x20",
            "mov r12, rcx",
            "movdqu xmm6, [rdx + 0x00]",
            "movdqu xmm7, [rdx + 0x10]",
            "movdqu xmm8, [rdx + 0x20]",
            "movdqu xmm9, [rdx + 0x30]",
            "movdqu xmm10, [rdx + 0x40]",
            "movdqu xmm11, [rdx + 0x50]",
            "movdqu xmm12, [rdx + 0x60]",
            "movdqu xmm13, [rdx + 0x70]",
            "movdqu xmm14, [rdx + 0x80]",
            "movdqu xmm15, [rdx + 0x90]",
            "movq xmm0, rsi",
            "call rdi",
            "movdqu [r12 + 0x00], xmm6",
            "movdqu [r12 + 0x10], xmm7",
            "movdqu [r12 + 0x20], xmm8",
            "movdqu [r12 + 0x30], xmm9",
            "movdqu [r12 + 0x40], xmm10",
            "movdqu [r12 + 0x50], xmm11",
            "movdqu [r12 + 0x60], xmm12",
            "movdqu [r12 + 0x70], xmm13",
            "movdqu [r12 + 0x80], xmm14",
            "movdqu [r12 + 0x90], xmm15",
            "movq rax, xmm0",
            "add rsp, 0x20",
            "pop r12",
            "ret",
        );
    }

    let cases: &[(&str, f64, f64, f64)] = &[
        ("_j0", 0.0, 1.0, 1e-15),
        ("erf", 1.0, 0.842_700_792_949_714_9, 1e-12),
        ("_j0", 0.0, 1.0, 1e-15),
        ("_j1", 1.0, 0.440_050_585_744_933_55, 1e-12),
        ("_y0", 1.0, 0.088_256_964_215_676_94, 1e-12),
        ("erfc", 2.0, 0.004_677_734_981_047_266, 1e-12),
    ];

    let counters: Vec<AtomicU64> = (0..cases.len()).map(|_| AtomicU64::new(0)).collect();
    let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
    let mut thunk_addrs = Vec::with_capacity(cases.len());
    for (idx, &(sym, _, _, _)) in cases.iter().enumerate() {
        let target = hle_target_addr_for_symbol("ucrtbase.dll", sym)
            .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol(ucrtbase.dll, {sym})"));
        let addr = emit_counter_tail_jump(&mut arena, &raw const counters[idx], target)
            .expect("emit counter tail jump");
        thunk_addrs.push(addr);
    }
    arena.finalize_rx().expect("finalize RX");

    let expected_xmm: [u128; 10] = [
        0x1111_2222_3333_4444_5555_6666_7777_8886,
        0x1111_2222_3333_4444_5555_6666_7777_8887,
        0x1111_2222_3333_4444_5555_6666_7777_8888,
        0x1111_2222_3333_4444_5555_6666_7777_8889,
        0x1111_2222_3333_4444_5555_6666_7777_888A,
        0x1111_2222_3333_4444_5555_6666_7777_888B,
        0x1111_2222_3333_4444_5555_6666_7777_888C,
        0x1111_2222_3333_4444_5555_6666_7777_888D,
        0x1111_2222_3333_4444_5555_6666_7777_888E,
        0x1111_2222_3333_4444_5555_6666_7777_888F,
    ];

    for (idx, &(sym, arg, want, tol)) in cases.iter().enumerate() {
        let mut observed_xmm = [0u128; 10];
        let ret_bits = unsafe {
            invoke_win64_f64_thunk(
                thunk_addrs[idx],
                arg.to_bits(),
                expected_xmm.as_ptr(),
                observed_xmm.as_mut_ptr(),
            )
        };
        let got = f64::from_bits(ret_bits);
        assert!(
            (got - want).abs() <= tol,
            "{sym}({arg}) returned {got}, expected {want} (+/- {tol})"
        );
        assert_eq!(
            observed_xmm, expected_xmm,
            "XMM6..XMM15 clobbered across Win64 HLE thunk call to {sym}"
        );
        assert_eq!(counters[idx].load(Ordering::SeqCst), 1);

        let win64_fn: unsafe extern "win64" fn(f64) -> f64 =
            unsafe { std::mem::transmute(thunk_addrs[idx] as usize) };
        let got_direct = unsafe { win64_fn(arg) };
        assert!(
            (got_direct - want).abs() <= tol,
            "extern win64 {sym}({arg}) returned {got_direct}, expected {want}"
        );
        assert_eq!(counters[idx].load(Ordering::SeqCst), 2);
    }
}

#[test]
fn entry139_cli_batch_hle_catalog_resolves_all_exports_and_thunks() {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let required: &[(&str, &str)] = &[
        ("vcruntime140.dll", "strstr"),
        ("ucrtbase.dll", "__stdio_common_vsscanf"),
        ("ucrtbase.dll", "fmaxf"),
        ("ucrtbase.dll", "fminf"),
        ("msvcrt.dll", "strtok"),
        ("ntdll.dll", "RtlPcToFileHeader"),
        ("advapi32.dll", "IsValidSid"),
        ("advapi32.dll", "GetSidIdentifierAuthority"),
        ("advapi32.dll", "EqualSid"),
        ("advapi32.dll", "IsWellKnownSid"),
        ("advapi32.dll", "ImpersonateSelf"),
        ("advapi32.dll", "OpenThreadToken"),
        ("advapi32.dll", "MapGenericMask"),
        ("advapi32.dll", "GetNamedSecurityInfoW"),
        ("advapi32.dll", "AccessCheck"),
        ("kernel32.dll", "GetConsoleCP"),
        ("kernel32.dll", "GetNumberOfConsoleInputEvents"),
        ("kernel32.dll", "ReadConsoleInputW"),
        ("kernel32.dll", "CreateConsoleScreenBuffer"),
        ("kernel32.dll", "SetConsoleActiveScreenBuffer"),
        ("kernel32.dll", "SetConsoleCursorPosition"),
        ("kernel32.dll", "SetConsoleCursorInfo"),
        ("kernel32.dll", "SetConsoleWindowInfo"),
        ("kernel32.dll", "FillConsoleOutputCharacterA"),
        ("kernel32.dll", "FillConsoleOutputAttribute"),
        ("kernel32.dll", "CompareObjectHandles"),
        ("kernel32.dll", "GetPhysicallyInstalledSystemMemory"),
        ("kernel32.dll", "HeapQueryInformation"),
        ("kernel32.dll", "VirtualLock"),
        ("kernel32.dll", "GetVolumeInformationByHandleW"),
        ("kernel32.dll", "GetUserDefaultLCID"),
        ("kernel32.dll", "IsValidLocale"),
        ("kernel32.dll", "EnumSystemLocalesW"),
        ("kernel32.dll", "LCMapStringEx"),
        ("rstrtmgr.dll", "RmStartSession"),
        ("rstrtmgr.dll", "RmRegisterResources"),
        ("rstrtmgr.dll", "RmGetList"),
        ("rstrtmgr.dll", "RmEndSession"),
        ("ws2_32.dll", "WSASocketW"),
        ("ws2_32.dll", "WSAPoll"),
    ];

    let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
    let counter = AtomicU64::new(0);
    for &(dll, sym) in required {
        assert!(
            seen.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        let target = hle_target_addr_for_symbol(dll, sym)
            .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
        assert!(
            emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
            "failed to emit counter tail jump for {dll}!{sym}"
        );
    }
    arena.finalize_rx().expect("finalize RX");

    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
    let rm_hmod = synthetic_hmods
        .get("rstrtmgr.dll")
        .copied()
        .expect("missing rstrtmgr.dll in build_default_synthetic_hmods()");
    assert_eq!(
        hmod_to_canonical.get(&rm_hmod).map(String::as_str),
        Some("rstrtmgr.dll")
    );
}

#[test]
fn ucrt_rtl_gen_random_systemfunction036_resolves_via_apiset_and_advapi32() {
    let target = hle_target_addr_for_symbol("advapi32.dll", "SystemFunction036")
        .expect("SystemFunction036 must resolve in advapi32.dll");
    assert!(
        PRE_EMIT_HLE_CATALOG.contains(&("advapi32.dll", "SystemFunction036")),
        "SystemFunction036 must be in PRE_EMIT_HLE_CATALOG"
    );
    let (synthetic_hmods, _) = build_default_synthetic_hmods();
    assert!(synthetic_hmods.contains_key("advapi32.dll"));
    assert_eq!(
        canonical_module_name("api-ms-win-security-systemfunctions-l1-1-0.dll"),
        "advapi32.dll"
    );

    let rtl_gen_random: unsafe extern "win64" fn(*mut u8, u32) -> u8 =
        unsafe { std::mem::transmute(target as usize) };
    let mut buf_a = [0u8; 16];
    let mut buf_b = [0u8; 16];
    unsafe {
        assert_eq!(rtl_gen_random(buf_a.as_mut_ptr(), 16), 1);
        assert_eq!(rtl_gen_random(buf_b.as_mut_ptr(), 16), 1);
    }
    assert!(buf_a.iter().any(|&b| b != 0));
    assert_ne!(buf_a, buf_b);
}

#[test]
fn entry142_uv_hle_batch_catalog_resolves_all_29_exports_and_thunks() {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let required: &[(&str, &str)] = &[
        ("ntdll.dll", "NtCreateFile"),
        ("ntdll.dll", "NtDeviceIoControlFile"),
        ("ntdll.dll", "NtCancelIoFileEx"),
        ("advapi32.dll", "CredWriteW"),
        ("advapi32.dll", "CredReadW"),
        ("advapi32.dll", "CredDeleteW"),
        ("advapi32.dll", "CredFree"),
        ("advapi32.dll", "RegGetValueA"),
        ("advapi32.dll", "RegDeleteTreeW"),
        ("advapi32.dll", "RegCreateKeyTransactedW"),
        ("advapi32.dll", "RegOpenKeyTransactedW"),
        ("advapi32.dll", "LookupPrivilegeValueA"),
        ("kernel32.dll", "GetConsoleCursorInfo"),
        ("kernel32.dll", "LockFileEx"),
        ("kernel32.dll", "UnlockFile"),
        ("kernel32.dll", "SetFileCompletionNotificationModes"),
        ("kernel32.dll", "CreateHardLinkW"),
        ("kernel32.dll", "UnregisterWaitEx"),
        ("kernel32.dll", "GetBinaryTypeW"),
        ("user32.dll", "SendMessageTimeoutW"),
        ("cfgmgr32.dll", "CM_Get_Device_ID_List_SizeW"),
        ("cfgmgr32.dll", "CM_Get_Device_ID_ListW"),
        ("ws2_32.dll", "WSAIoctl"),
        ("ws2_32.dll", "WSASend"),
        ("crypt32.dll", "CertOpenStore"),
        ("crypt32.dll", "CertCreateCertificateChainEngine"),
        ("crypt32.dll", "CertFreeCertificateChainEngine"),
        ("crypt32.dll", "CertSetCertificateContextProperty"),
        ("crypt32.dll", "CertAddEncodedCertificateToStore"),
    ];

    let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
    let counter = AtomicU64::new(0);
    for &(dll, sym) in required {
        assert!(
            seen.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        let target = hle_target_addr_for_symbol(dll, sym)
            .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
        assert!(
            emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
            "failed to emit counter tail jump for {dll}!{sym}"
        );
    }
    arena.finalize_rx().expect("finalize RX");

    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
    for dll in [
        "ntdll.dll",
        "advapi32.dll",
        "kernel32.dll",
        "user32.dll",
        "cfgmgr32.dll",
        "ws2_32.dll",
        "crypt32.dll",
    ] {
        let h = synthetic_hmods
            .get(dll)
            .copied()
            .unwrap_or_else(|| panic!("missing {dll} in build_default_synthetic_hmods()"));
        assert_eq!(hmod_to_canonical.get(&h).map(String::as_str), Some(dll));
    }
}

#[test]
fn entry144_cli_batch2_hle_catalog_resolves_all_exports_and_thunks() {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let required: &[(&str, &str)] = &[
        ("kernel32.dll", "ScrollConsoleScreenBufferW"),
        ("kernel32.dll", "CreateJobObjectW"),
        ("kernel32.dll", "AssignProcessToJobObject"),
        ("kernel32.dll", "QueryInformationJobObject"),
        ("kernel32.dll", "CreateWaitableTimerA"),
        ("kernel32.dll", "GetErrorMode"),
        ("kernel32.dll", "SetProcessPriorityBoost"),
        ("kernel32.dll", "WerSetFlags"),
        ("kernel32.dll", "WerGetFlags"),
        ("kernel32.dll", "AddVectoredContinueHandler"),
        ("kernel32.dll", "RemoveVectoredContinueHandler"),
        ("kernel32.dll", "RaiseFailFastException"),
        ("ntdll.dll", "RtlAddVectoredContinueHandler"),
        ("ntdll.dll", "RtlRemoveVectoredContinueHandler"),
        ("ntdll.dll", "RtlGetCurrentPeb"),
        ("kernel32.dll", "Process32FirstW"),
        ("kernel32.dll", "Process32NextW"),
        ("kernel32.dll", "Process32First"),
        ("kernel32.dll", "Process32Next"),
        ("ws2_32.dll", "WSAEnumProtocolsW"),
        ("ws2_32.dll", "WSAEnumProtocolsA"),
        ("msvcrt.dll", "_XcptFilter"),
        ("msvcrt.dll", "_chmod"),
        ("msvcrt.dll", "_mkdir"),
        ("msvcrt.dll", "_utime64"),
        ("msvcrt.dll", "getchar"),
    ];

    let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
    let counter = AtomicU64::new(0);
    for &(dll, sym) in required {
        assert!(
            seen.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        let target = hle_target_addr_for_symbol(dll, sym)
            .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
        assert!(
            emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
            "failed to emit counter tail jump for {dll}!{sym}"
        );
    }
    arena.finalize_rx().expect("finalize RX");
}

fn build_unit_test_exec_env(dir: &std::path::Path) -> Arc<LinuxExecEnv> {
    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "linux64-unit-harness",
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
    let async_io = Arc::new(AsyncIoManager::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
    vfs.mount_root("T:\\", dir).expect("mount T:");
    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let d3d12_com = D3D12ComBridge::new(
        caps,
        budget,
        None,
        Some(Arc::clone(&threading)),
        recorder.clone(),
    )
    .expect("d3d12 bridge");
    let dstorage_com = DStorageComBridge::new(
        Arc::clone(&vfs),
        Some(Arc::clone(&threading)),
        Some(Arc::clone(&d3d12_com)),
        recorder.clone(),
    );
    let input_runtime = Arc::new(InputRuntime::new());
    let audio_input_com = AudioInputComBridge::with_hardware_polling(
        recorder.clone(),
        Arc::clone(&input_runtime),
        false,
    );
    let peb = GuestPeb::new(
        0x1_4000_0000,
        r"T:\entry145_probe.exe",
        "entry145_probe.exe",
        PROCESS_HEAP_HANDLE,
    );
    let cmdline_a = Pin::new(b"entry145_probe.exe\0".to_vec().into_boxed_slice());
    let cmdline_w = Pin::new(to_wide_z("entry145_probe.exe").into_boxed_slice());
    let exe_c = Pin::new(b"entry145_probe.exe\0".to_vec().into_boxed_slice());
    let exe_w = Pin::new(to_wide_z("entry145_probe.exe").into_boxed_slice());
    let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
    let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
    let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
    let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
    let crt_data = build_crt_data(&CrtDataInit {
        cmdline_a: &cmdline_a,
        cmdline_w: &cmdline_w,
        exe_cstr: &exe_c,
        exe_wstr: &exe_w,
        argc: 1,
        argv_ptrs: &argv_ptrs,
        argv_w_ptrs: &argv_w_ptrs,
        env_ptrs_a: &env_ptrs_a,
        env_ptrs_w: &env_ptrs_w,
    });

    Arc::new(LinuxExecEnv {
        recorder,
        live_gpu: false,
        guest_base: 0x1_4000_0000,
        guest_size: 0x4000,
        guest_entry_va: 0x1_4000_1000,
        guest_sections: Vec::new(),
        guest_exe_path: r"T:\entry145_probe.exe".to_owned(),
        peb,
        tls_template: None,
        tls_callback_vas: Vec::new(),
        cmdline_a,
        cmdline_w,
        _exe_w: exe_w,
        argv_cstrs: vec![exe_c],
        _argv_wstrs: Vec::new(),
        argv_ptrs: Mutex::new(argv_ptrs),
        argv_w_ptrs: Mutex::new(argv_w_ptrs),
        _env_cstrs: Vec::new(),
        _env_wstrs: Vec::new(),
        _env_ptrs_a: env_ptrs_a,
        _env_ptrs_w: env_ptrs_w,
        env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
        env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
        crt_data,
        next_handle,
        sys_services: Arc::new(SysServicesRuntime::new(
            Arc::new(AtomicU64::new(0x8000_0000)),
            Arc::clone(&threading),
        )),
        threading: Arc::clone(&threading),
        async_io,
        vfs,
        sandbox_c_root: None,
        guest_cwd: Mutex::new("T:\\".to_owned()),
        windows: Arc::new(WindowRuntime::new()),
        winsock: Arc::new(WinsockSandbox::new()),
        d3d12_com,
        dstorage_com,
        audio_input_com,
        input_runtime,
        vmem_regions: Mutex::new(BTreeMap::new()),
        file_mappings: Mutex::new(BTreeMap::new()),
        mapped_views: Mutex::new(BTreeMap::new()),
        crt_fds: Mutex::new(BTreeMap::new()),
        crt_streams: Mutex::new(BTreeMap::new()),
        crt_stdin: Mutex::new(CrtStdinState::default()),
        next_wait_reg: AtomicU64::new(0x7800_0001),
        wait_regs: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        conpty_bridges: Mutex::new(BTreeMap::new()),
        conpty_children: Mutex::new(BTreeMap::new()),
        conpty_child_threads: Mutex::new(BTreeSet::new()),
        iocp_file_keys: Mutex::new(BTreeMap::new()),
        toolhelp_snapshots: Mutex::new(BTreeMap::new()),
        stack_guarantee: AtomicU32::new(0x2000),
        find_handles: Mutex::new(BTreeMap::new()),
        crit_secs: Mutex::new(BTreeMap::new()),
        window_classes: Mutex::new(BTreeMap::new()),
        atom_to_wndproc: Mutex::new(BTreeMap::new()),
        hwnd_procs: Mutex::new(BTreeMap::new()),
        window_long_ptrs: Mutex::new(BTreeMap::new()),
        dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
        getenv_cache: Mutex::new(BTreeMap::new()),
        wgetenv_cache: Mutex::new(BTreeMap::new()),
        named_events: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        pointer_lock: None,
        next_class_atom: AtomicU32::new(0xC001),
        suspended_threads: Mutex::new(BTreeMap::new()),
        thread_os_tids: Mutex::new(BTreeMap::new()),
        fiber_contexts: Mutex::new(BTreeMap::new()),
        named_semaphores: Mutex::new(BTreeMap::new()),
        next_tp_work: AtomicU64::new(0xC900_0001),
        tp_works: Mutex::new(BTreeMap::new()),
        terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
        active_workers: (Mutex::new(0), Condvar::new()),
        seh_dispatch: Arc::new(SehDispatcher::new()),
        hle_thunks: Mutex::new(BTreeMap::new()),
        synthetic_hmods: Mutex::new(synthetic_hmods),
        hmod_to_canonical: Mutex::new(hmod_to_canonical),
        plugins: None,
        plugin_provided_imports: AtomicUsize::new(0),
        next_plugin_hmod: AtomicU64::new(0x0000_7FFE_5000_0000),
        loaded_guest_modules: Mutex::new(BTreeMap::new()),
        loading_guest_dlls: Mutex::new(BTreeSet::new()),
        last_dll_load_error: Mutex::new(None),
        last_delay_load_error: Mutex::new(None),
        next_dll_tls_index: AtomicU32::new(1),
        dll_tls_templates: Mutex::new(Vec::new()),
        guest_veh_handles: Mutex::new(Vec::new()),
        guest_onexit_callbacks: Mutex::new(Vec::new()),
        thread_local_atexit_cb: Mutex::new(0),
        guest_signal_handlers: Mutex::new(BTreeMap::new()),
        counters: Mutex::new(Vec::new()),
        rand_seed: AtomicU32::new(1),
        dynamic_load_library_calls: AtomicU64::new(0),
        dynamic_get_proc_address_calls: AtomicU64::new(0),
        guest_exited: AtomicBool::new(false),
        guest_exit_code: AtomicU32::new(0),
        exit_via: Mutex::new("EntryReturn".to_owned()),
    })
}

#[test]
fn entry145_directory_handle_info_nt_query_and_worker_exit_unwind() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _sig_lock = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry145_dir_unit_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("sub")).unwrap();
    fs::write(dir.join("in.ts"), b"console.log(42);\n").unwrap();
    fs::write(dir.join("math.ts"), b"export const x = 1;\n").unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    // 1. Open directory handle with FILE_FLAG_BACKUP_SEMANTICS + FILE_LIST_DIRECTORY and FILE_READ_ATTRIBUTES.
    let dot_w: Vec<u16> = ".\0".encode_utf16().collect();
    let h_dir = unsafe {
        hle_create_file_w(
            dot_w.as_ptr(),
            0x0001, // FILE_LIST_DIRECTORY
            7,
            ptr::null_mut(),
            3, // OPEN_EXISTING
            FILE_FLAG_BACKUP_SEMANTICS,
            ptr::null_mut(),
        )
    };
    assert_ne!(h_dir, INVALID_HANDLE_VAL);

    let h_attr_dir = unsafe {
        hle_create_file_w(
            dot_w.as_ptr(),
            0x0080, // FILE_READ_ATTRIBUTES
            7,
            ptr::null_mut(),
            3,
            FILE_FLAG_BACKUP_SEMANTICS,
            ptr::null_mut(),
        )
    };
    assert_ne!(h_attr_dir, INVALID_HANDLE_VAL);

    let mut file_id_info = [0u8; 24];
    assert_eq!(
        unsafe {
            hle_get_file_information_by_handle_ex(
                h_attr_dir,
                18, // FileIdInfo
                file_id_info.as_mut_ptr(),
                file_id_info.len() as u32,
            )
        },
        1
    );

    // 2. Small buffer returns ERROR_MORE_DATA (234) without advancing cursor.
    let mut tiny = [0u8; 32];
    assert_eq!(
        unsafe {
            hle_get_file_information_by_handle_ex(
                h_dir,
                10, // FileIdBothDirectoryInfo
                tiny.as_mut_ptr(),
                tiny.len() as u32,
            )
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_MORE_DATA);

    // 3. Read all FileIdBothDirectoryInfo entries then expect ERROR_NO_MORE_FILES (18).
    let mut buf = vec![0u8; 4096];
    assert_eq!(
        unsafe {
            hle_get_file_information_by_handle_ex(h_dir, 10, buf.as_mut_ptr(), buf.len() as u32)
        },
        1
    );
    let mut names = Vec::new();
    let mut off = 0usize;
    loop {
        let next_off = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        let name_len = u32::from_le_bytes(buf[off + 60..off + 64].try_into().unwrap()) as usize;
        let units: Vec<u16> = buf[off + 104..off + 104 + name_len]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        names.push(String::from_utf16(&units).unwrap());
        if next_off == 0 {
            break;
        }
        off += next_off;
    }
    assert_eq!(names, vec![".", "..", "in.ts", "math.ts", "sub"]);
    assert_eq!(
        unsafe {
            hle_get_file_information_by_handle_ex(h_dir, 10, buf.as_mut_ptr(), buf.len() as u32)
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_NO_MORE_FILES);

    // 4. Restart via FileFullDirectoryRestartInfo (15) and verify FileNormalizedNameInfo (24).
    assert_eq!(
        unsafe {
            hle_get_file_information_by_handle_ex(
                h_dir,
                15, // FileFullDirectoryRestartInfo
                buf.as_mut_ptr(),
                buf.len() as u32,
            )
        },
        1
    );
    let first_full_name_len = u32::from_le_bytes(buf[60..64].try_into().unwrap()) as usize;
    assert_eq!(first_full_name_len, 2); // "."
    assert_eq!(
        unsafe {
            hle_get_file_information_by_handle_ex(
                h_dir,
                24, // FileNormalizedNameInfo
                buf.as_mut_ptr(),
                buf.len() as u32,
            )
        },
        1
    );

    // 5. NtQueryDirectoryFile with FileIdBothDirectoryInformation (37) + wildcard filter.
    let pat_w: Vec<u16> = "*.ts".encode_utf16().collect();
    #[repr(C)]
    struct UnicodeStr {
        len: u16,
        max_len: u16,
        _pad: u32,
        buf: *const u16,
    }
    let ustr = UnicodeStr {
        len: (pat_w.len() * 2) as u16,
        max_len: (pat_w.len() * 2) as u16,
        _pad: 0,
        buf: pat_w.as_ptr(),
    };
    let mut iosb = [0u64; 2];
    let st = unsafe {
        hle_nt_query_directory_file(
            h_dir,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            &raw mut iosb,
            buf.as_mut_ptr(),
            buf.len() as u32,
            37, // FileIdBothDirectoryInformation
            1,  // ReturnSingleEntry
            (&raw const ustr).cast(),
            1, // RestartScan
        )
    };
    assert_eq!(st, STATUS_SUCCESS);
    assert!(iosb[1] > 104);
    let st2 = unsafe {
        hle_nt_query_directory_file(
            h_dir,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            &raw mut iosb,
            buf.as_mut_ptr(),
            buf.len() as u32,
            37,
            1,
            (&raw const ustr).cast(),
            0,
        )
    };
    assert_eq!(st2, STATUS_SUCCESS);
    let st3 = unsafe {
        hle_nt_query_directory_file(
            h_dir,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            &raw mut iosb,
            buf.as_mut_ptr(),
            buf.len() as u32,
            37,
            1,
            (&raw const ustr).cast(),
            0,
        )
    };
    assert_eq!(st3, STATUS_NO_MORE_FILES_NT);

    // 6. FindFirstFileExW on "." and FindExSearchLimitToDirectories.
    let mut find_data = [0u8; 592];
    let hf_dot = unsafe {
        hle_find_first_file_ex_w(
            dot_w.as_ptr(),
            1,
            find_data.as_mut_ptr(),
            0,
            ptr::null_mut(),
            0,
        )
    };
    assert_ne!(hf_dot, INVALID_HANDLE_VAL);
    assert_eq!(unsafe { hle_find_close(hf_dot) }, 1);

    let star_w: Vec<u16> = "*\0".encode_utf16().collect();
    let hf_dirs = unsafe {
        hle_find_first_file_ex_w(
            star_w.as_ptr(),
            1,
            find_data.as_mut_ptr(),
            1,
            ptr::null_mut(),
            0,
        )
    };
    assert_ne!(hf_dirs, INVALID_HANDLE_VAL);
    assert_eq!(unsafe { hle_find_close(hf_dirs) }, 1);

    // 7. Non-directory file handle returns error on directory info query.
    let file_w: Vec<u16> = "in.ts\0".encode_utf16().collect();
    let h_file = unsafe {
        hle_create_file_w(
            file_w.as_ptr(),
            0x8000_0000,
            7,
            ptr::null_mut(),
            3,
            0,
            ptr::null_mut(),
        )
    };
    assert_ne!(h_file, INVALID_HANDLE_VAL);
    assert_eq!(
        unsafe {
            hle_get_file_information_by_handle_ex(h_file, 10, buf.as_mut_ptr(), buf.len() as u32)
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);

    assert_eq!(unsafe { hle_close_handle(h_file) }, 1);
    assert_eq!(unsafe { hle_close_handle(h_dir) }, 1);
    assert_eq!(unsafe { hle_close_handle(h_attr_dir) }, 1);

    // 8. Worker thread calling ExitProcess wakes main thread blocked in WaitForSingleObject(..., INFINITE).
    let ev_park = env.threading.create_event(true, false, &env.recorder);
    let worker_env = Arc::clone(&env);
    let worker_jh = std::thread::spawn(move || {
        let _guest_thread = GuestThreadGuard::enter(&worker_env.input_runtime, false);
        std::thread::sleep(Duration::from_millis(25));
        LinuxExecEnv::record_exit_and_clean_env(worker_env, 7, "WorkerExitProcess");
    });
    unsafe extern "win64" fn parked_wait_entry(ev_raw: u64) -> u32 {
        unsafe { hle_wait_for_single_object(ev_raw as usize as *mut c_void, al_hle::INFINITE) }
    }
    let outcome = unsafe {
        call_win64_with_exit_guard(parked_wait_entry as *const () as usize as u64, ev_park)
    };
    worker_jh.join().unwrap();
    assert_eq!(outcome, GuestCallOutcome::ExitedViaJump(7));
    assert!(env.guest_exited.load(Ordering::Acquire));
    assert_eq!(env.guest_exit_code.load(Ordering::Acquire), 7);

    // 9. VirtualAlloc(MEM_COMMIT) spanning two contiguous MEM_RESERVE regions commits all pages.
    let r1 = unsafe { hle_virtual_alloc(ptr::null_mut(), 0x1_0000, MEM_RESERVE, PAGE_READWRITE) };
    assert!(!r1.is_null());
    let r2_addr = (r1 as usize + 0x1_0000) as *mut c_void;
    let r2 = unsafe { hle_virtual_alloc(r2_addr, 0x1_0000, MEM_RESERVE, PAGE_READWRITE) };
    if r2 == r2_addr {
        let cross_addr = (r1 as usize + 0xE000) as *mut c_void;
        let committed =
            unsafe { hle_virtual_alloc(cross_addr, 0x4000, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(committed, cross_addr);
        unsafe {
            ptr::write_volatile(committed.cast::<u64>(), 0xDEAD_BEEF_CAFE_BABEu64);
            ptr::write_volatile(
                committed.cast::<u8>().add(0x3000).cast::<u64>(),
                0x1234_5678u64,
            );
            assert_eq!(
                ptr::read_volatile(committed.cast::<u8>().add(0x3000).cast::<u64>()),
                0x1234_5678u64
            );
        }
        assert_eq!(
            unsafe { hle_virtual_free(cross_addr, 0x4000, MEM_DECOMMIT) },
            1
        );
        assert_eq!(unsafe { hle_virtual_free(r2, 0, MEM_RELEASE) }, 1);
    } else if !r2.is_null() {
        assert_eq!(unsafe { hle_virtual_free(r2, 0, MEM_RELEASE) }, 1);
    }
    assert_eq!(unsafe { hle_virtual_free(r1, 0, MEM_RELEASE) }, 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry147_typst_starship_delta_lazygit_hle_catalog_resolves_all_exports_and_thunks() {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let required: &[(&str, &str)] = &[
        ("kernel32.dll", "GetTimeZoneInformationForYear"),
        ("kernel32.dll", "SetInformationJobObject"),
        ("kernel32.dll", "ExpandEnvironmentStringsW"),
        ("kernel32.dll", "VerifyVersionInfoA"),
        ("kernel32.dll", "UnlockFileEx"),
        ("kernel32.dll", "VirtualQueryEx"),
        ("kernel32.dll", "HeapCompact"),
        ("kernel32.dll", "GetSystemTimes"),
        ("kernel32.dll", "GetProcessIoCounters"),
        ("kernel32.dll", "ReadProcessMemory"),
        ("crypt32.dll", "CertAddCertificateContextToStore"),
        ("crypt32.dll", "CertDuplicateStore"),
        ("crypt32.dll", "CertDuplicateCertificateChain"),
        ("secur32.dll", "AcceptSecurityContext"),
        ("secur32.dll", "EncryptMessage"),
        ("secur32.dll", "DecryptMessage"),
        ("secur32.dll", "CompleteAuthToken"),
        ("secur32.dll", "LsaEnumerateLogonSessions"),
        ("secur32.dll", "LsaGetLogonSessionData"),
        ("secur32.dll", "LsaFreeReturnBuffer"),
        ("ws2_32.dll", "WSARecv"),
        ("ws2_32.dll", "WSADuplicateSocketW"),
        ("advapi32.dll", "GetUserNameW"),
        ("advapi32.dll", "CreateWellKnownSid"),
        ("advapi32.dll", "GetLengthSid"),
        ("advapi32.dll", "CopySid"),
        ("advapi32.dll", "LookupAccountSidW"),
        ("advapi32.dll", "DuplicateToken"),
        ("advapi32.dll", "DuplicateTokenEx"),
        ("advapi32.dll", "GetFileSecurityW"),
        ("advapi32.dll", "GetSecurityInfo"),
        ("advapi32.dll", "CryptAcquireContextA"),
        ("shlwapi.dll", "PathIsNetworkPathW"),
        ("setupapi.dll", "SetupDiEnumDeviceInterfaces"),
        ("setupapi.dll", "SetupDiGetDeviceInterfaceDetailW"),
        ("pdh.dll", "PdhOpenQueryA"),
        ("pdh.dll", "PdhOpenQueryW"),
        ("pdh.dll", "PdhCloseQuery"),
        ("pdh.dll", "PdhAddEnglishCounterW"),
        ("pdh.dll", "PdhRemoveCounter"),
        ("pdh.dll", "PdhCollectQueryData"),
        ("pdh.dll", "PdhGetFormattedCounterValue"),
        ("pdh.dll", "PdhEnumObjectsW"),
        ("psapi.dll", "GetModuleFileNameExW"),
        ("psapi.dll", "GetProcessMemoryInfo"),
        ("psapi.dll", "GetPerformanceInfo"),
        ("powrprof.dll", "CallNtPowerInformation"),
        ("iphlpapi.dll", "GetIfTable2"),
        ("iphlpapi.dll", "GetIfEntry2"),
        ("iphlpapi.dll", "FreeMibTable"),
        ("netapi32.dll", "NetUserEnum"),
        ("netapi32.dll", "NetUserGetLocalGroups"),
        ("ole32.dll", "CoInitializeSecurity"),
        ("ole32.dll", "CoSetProxyBlanket"),
        ("ntdll.dll", "RtlGetNtVersionNumbers"),
        ("ntdll.dll", "NtQuerySystemInformation"),
        ("ntdll.dll", "NtQueryInformationProcess"),
        ("vcruntime140.dll", "wcschr"),
        ("vcruntime140.dll", "memchr"),
        ("vcruntime140.dll", "strchr"),
        ("vcruntime140.dll", "strrchr"),
        ("ucrtbase.dll", "_wtoi64"),
        ("ucrtbase.dll", "_dsign"),
        ("ucrtbase.dll", "isupper"),
        ("ucrtbase.dll", "islower"),
        ("ucrtbase.dll", "ispunct"),
        ("ucrtbase.dll", "iscntrl"),
        ("ucrtbase.dll", "wcsncmp"),
        ("ucrtbase.dll", "_msize"),
        ("ucrtbase.dll", "_difftime64"),
        ("ucrtbase.dll", "_getdrive"),
        ("ucrtbase.dll", "_wchmod"),
        ("ucrtbase.dll", "_waccess"),
        ("ucrtbase.dll", "_chsize_s"),
        ("ucrtbase.dll", "__stdio_common_vsprintf_s"),
        ("ucrtbase.dll", "__stdio_common_vsnprintf_s"),
    ];

    let mut arena = ExecutableThunkArena::new(8192).expect("thunk arena");
    let counter = AtomicU64::new(0);
    for &(dll, sym) in required {
        assert!(
            seen.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        let target = hle_target_addr_for_symbol(dll, sym)
            .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
        assert!(
            emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
            "failed to emit counter tail jump for {dll}!{sym}"
        );
    }
    arena.finalize_rx().expect("finalize RX");

    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
    for dll in ["pdh.dll", "powrprof.dll", "psapi.dll"] {
        let h = synthetic_hmods
            .get(dll)
            .copied()
            .unwrap_or_else(|| panic!("missing {dll} in build_default_synthetic_hmods()"));
        assert_eq!(hmod_to_canonical.get(&h).map(String::as_str), Some(dll));
    }

    // Verify PostExitTeardownGuard suppresses exit-jump unwinding during teardown
    assert!(!IN_POST_EXIT_TEARDOWN.with(std::cell::Cell::get));
    {
        let _g = PostExitTeardownGuard::enter();
        assert!(IN_POST_EXIT_TEARDOWN.with(std::cell::Cell::get));
    }
    assert!(!IN_POST_EXIT_TEARDOWN.with(std::cell::Cell::get));
}

#[test]
fn entry149_wasmtime_btm_nushell_hle_catalog_resolves_all_exports_and_thunks() {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let symbols: &[(&str, &str)] = &[
        ("pdh.dll", "PdhCollectQueryDataEx"),
        ("kernel32.dll", "ReOpenFile"),
        ("kernel32.dll", "RtlAddFunctionTable"),
        ("kernel32.dll", "RtlDeleteFunctionTable"),
        ("kernel32.dll", "FindFirstVolumeW"),
        ("kernel32.dll", "FindNextVolumeW"),
        ("kernel32.dll", "FindVolumeClose"),
        ("kernel32.dll", "GetVolumeNameForVolumeMountPointW"),
        ("kernel32.dll", "GetVolumePathNamesForVolumeNameW"),
        ("kernel32.dll", "GetVolumePathNameW"),
        ("kernel32.dll", "GetDiskFreeSpaceW"),
        ("kernel32.dll", "GetPriorityClass"),
        ("kernel32.dll", "GetCompressedFileSizeW"),
        ("kernel32.dll", "GetLogicalProcessorInformation"),
        ("kernel32.dll", "GetUserPreferredUILanguages"),
        ("kernel32.dll", "DisconnectNamedPipe"),
        ("iphlpapi.dll", "GetTcpTable2"),
        ("advapi32.dll", "InitializeSecurityDescriptor"),
        ("advapi32.dll", "GetSecurityDescriptorControl"),
        ("advapi32.dll", "SetSecurityDescriptorControl"),
        ("advapi32.dll", "GetSecurityDescriptorOwner"),
        ("advapi32.dll", "SetSecurityDescriptorOwner"),
        ("advapi32.dll", "GetSecurityDescriptorGroup"),
        ("advapi32.dll", "SetSecurityDescriptorGroup"),
        ("advapi32.dll", "GetSecurityDescriptorDacl"),
        ("advapi32.dll", "SetSecurityDescriptorDacl"),
        ("advapi32.dll", "GetSecurityDescriptorSacl"),
        ("advapi32.dll", "SetSecurityDescriptorSacl"),
        ("advapi32.dll", "InitializeAcl"),
        ("advapi32.dll", "GetAclInformation"),
        ("advapi32.dll", "AddAce"),
        ("advapi32.dll", "GetAce"),
        ("advapi32.dll", "GetSidLengthRequired"),
        ("advapi32.dll", "ConvertSidToStringSidW"),
    ];
    let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
    let counter = AtomicU64::new(0);
    for &(dll, sym) in symbols {
        assert!(
            seen.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        let target = hle_target_addr_for_symbol(dll, sym)
            .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
        assert!(
            emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
            "failed to emit counter tail jump for {dll}!{sym}"
        );
    }
    arena.finalize_rx().expect("finalize RX");

    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
    for dll in ["kernel32.dll", "advapi32.dll", "iphlpapi.dll", "pdh.dll"] {
        let h = synthetic_hmods
            .get(dll)
            .copied()
            .unwrap_or_else(|| panic!("missing {dll} in build_default_synthetic_hmods()"));
        assert_eq!(hmod_to_canonical.get(&h).map(String::as_str), Some(dll));
    }
}

#[test]
fn cooperative_win64_fibers_switch_stacks_and_resume() {
    #[repr(C)]
    struct FiberTestArg {
        main_ctx: *mut FiberCpuContext,
        child_ctx: *mut FiberCpuContext,
        result: u64,
    }

    unsafe extern "win64" fn child_fiber_fn(param: *mut c_void) {
        let arg = &mut *param.cast::<FiberTestArg>();
        let mut local_val = 19u64;
        local_val += 23;
        arg.result = local_val;
        al_fiber_swap_context(arg.child_ctx, arg.main_ctx.cast_const());
    }

    let stack_size = 64 * 1024;
    let stack =
        LinuxVmMapping::map_with_prot_aligned(None, stack_size, 65_536, LinuxVmProt::ReadWrite)
            .expect("map fiber stack");
    let stack_top = stack.base_addr() + stack_size as u64;
    let rsp = stack_top - 8;
    unsafe { *(rsp as usize as *mut u64) = 0 };

    let mut main_ctx = FiberCpuContext::default();
    let mut child_ctx = FiberCpuContext {
        rsp,
        rdi: child_fiber_fn as *const () as usize as u64,
        rsi: 0,
        rip: al_fiber_trampoline_entry as *const () as usize as u64,
        ..FiberCpuContext::default()
    };
    let mut arg = FiberTestArg {
        main_ctx: &raw mut main_ctx,
        child_ctx: &raw mut child_ctx,
        result: 0,
    };
    child_ctx.rsi = (&raw mut arg) as usize as u64;

    unsafe {
        al_fiber_swap_context(&raw mut main_ctx, &raw const child_ctx);
    }
    assert_eq!(arg.result, 42);
}

#[test]
fn entry153_cli_batch5_hle_catalog_resolves_all_exports_and_thunks() {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let symbols: &[(&str, &str)] = &[
        ("kernel32.dll", "TerminateJobObject"),
        ("ntdll.dll", "NtResumeProcess"),
        ("ntdll.dll", "NtSetInformationFile"),
        ("kernel32.dll", "DebugBreak"),
        ("kernel32.dll", "GetDateFormatW"),
        ("kernel32.dll", "GetTimeFormatW"),
        ("kernel32.dll", "FindFirstFileExA"),
        ("kernel32.dll", "SetFileAttributesA"),
        ("kernel32.dll", "WriteConsoleOutputA"),
        ("kernel32.dll", "GetActiveProcessorCount"),
        ("kernel32.dll", "CreateNamedPipeA"),
        ("kernel32.dll", "OpenSemaphoreA"),
        ("kernel32.dll", "CompareStringEx"),
        ("kernel32.dll", "CreateThreadpoolWork"),
        ("kernel32.dll", "SubmitThreadpoolWork"),
        ("kernel32.dll", "CloseThreadpoolWork"),
        ("kernel32.dll", "FreeLibraryWhenCallbackReturns"),
        ("kernel32.dll", "QueueUserWorkItem"),
        ("kernel32.dll", "WriteConsoleInputW"),
        ("kernel32.dll", "GetNamedPipeServerProcessId"),
        ("kernel32.dll", "GetNamedPipeClientProcessId"),
        ("kernel32.dll", "GetNamedPipeHandleStateA"),
        ("kernel32.dll", "GetCPInfoExW"),
        ("kernel32.dll", "GetVolumeInformationA"),
        ("kernel32.dll", "GetWindowsDirectoryA"),
        ("kernel32.dll", "RtlCaptureStackBackTrace"),
        ("kernel32.dll", "SearchPathA"),
        ("kernel32.dll", "CopyFileW"),
        ("kernel32.dll", "NeedCurrentDirectoryForExePathW"),
        ("kernel32.dll", "CancelSynchronousIo"),
        ("advapi32.dll", "CryptCreateHash"),
        ("advapi32.dll", "CryptHashData"),
        ("advapi32.dll", "CryptGetHashParam"),
        ("advapi32.dll", "CryptDestroyHash"),
        ("advapi32.dll", "RegEnumKeyW"),
        ("ws2_32.dll", "WSACreateEvent"),
        ("ws2_32.dll", "WSACloseEvent"),
        ("ws2_32.dll", "WSASetEvent"),
        ("ws2_32.dll", "WSAResetEvent"),
        ("ws2_32.dll", "WSAWaitForMultipleEvents"),
        ("ws2_32.dll", "WSAEventSelect"),
        ("ws2_32.dll", "WSAEnumNetworkEvents"),
        ("ws2_32.dll", "WSARecvFrom"),
        ("crypt32.dll", "PFXIsPFXBlob"),
        ("crypt32.dll", "PFXImportCertStore"),
        ("crypt32.dll", "CryptDecodeObjectEx"),
        ("crypt32.dll", "CertFindExtension"),
        ("crypt32.dll", "CryptQueryObject"),
        ("secur32.dll", "InitSecurityInterfaceW"),
        ("dbghelp.dll", "SymGetModuleBase64"),
        ("iphlpapi.dll", "if_nametoindex"),
        ("ole32.dll", "CreateBindCtx"),
        ("ole32.dll", "GetRunningObjectTable"),
        ("user32.dll", "CharPrevExA"),
        ("oleaut32.dll", "SafeArrayDestroy"),
    ];
    assert_eq!(symbols.len(), 55);
    let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
    let counter = AtomicU64::new(0);
    for &(dll, sym) in symbols {
        assert!(
            seen.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        let target = hle_target_addr_for_symbol(dll, sym)
            .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
        assert!(
            emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
            "failed to emit counter tail jump for {dll}!{sym}"
        );
    }
    arena.finalize_rx().expect("finalize RX");
}

#[test]
fn cli_batch6_catalog_and_anon_pipe_eof_work() {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }
    let symbols: &[(&str, &str)] = &[
        ("kernel32.dll", "OpenThread"),
        ("kernel32.dll", "WaitNamedPipeW"),
        ("kernel32.dll", "GetNamedPipeInfo"),
        ("kernel32.dll", "GetNumberFormatEx"),
        ("kernel32.dll", "GetCurrencyFormatEx"),
        ("kernel32.dll", "SetConsoleTitleW"),
        ("kernel32.dll", "GetTimeFormatEx"),
        ("kernel32.dll", "PeekConsoleInputW"),
        ("kernel32.dll", "FlushConsoleInputBuffer"),
        ("kernel32.dll", "GetDateFormatEx"),
        ("kernel32.dll", "ResolveLocaleName"),
        ("kernel32.dll", "GetDiskFreeSpaceA"),
        ("kernel32.dll", "LockFile"),
        ("kernel32.dll", "MapViewOfFileEx"),
        ("kernel32.dll", "GetSystemDefaultLangID"),
        ("ws2_32.dll", "GetNameInfoW"),
        ("ws2_32.dll", "WSASendMsg"),
        ("ws2_32.dll", "GetHostNameW"),
        ("crypt32.dll", "CertVerifyTimeValidity"),
        ("crypt32.dll", "CertGetEnhancedKeyUsage"),
        ("advapi32.dll", "EventWriteTransfer"),
        ("advapi32.dll", "EventSetInformation"),
        ("dbghelp.dll", "SymGetSearchPathW"),
        ("dbghelp.dll", "SymSetSearchPathW"),
        ("dbghelp.dll", "SymFunctionTableAccess64"),
        ("psapi.dll", "GetModuleBaseNameW"),
    ];
    assert_eq!(symbols.len(), 26);
    let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
    let counter = AtomicU64::new(0);
    for &(dll, sym) in symbols {
        assert!(
            seen.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        let target = hle_target_addr_for_symbol(dll, sym)
            .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
        assert!(
            emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
            "failed to emit counter tail jump for {dll}!{sym}"
        );
    }
    arena.finalize_rx().expect("finalize RX");

    // Anonymous pipe EOF + FileAccessInformation/FileModeInformation semantics
    let pipe = LinuxPipeState::new_anon(42);
    assert_eq!(pipe.access_mask_for(42), 0x0012_0116);
    assert_eq!(pipe.access_mask_for(41), 0x0012_0089);
    assert!(pipe
        .write_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&42));
    assert!(pipe
        .write_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .is_empty());
}

#[test]
fn virtual_alloc2_placeholder_split_replace_coalesce_and_map_view() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _sig_lock = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }
    let dir = std::env::temp_dir().join(format!("al_placeholder_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let addr_req = Win64MemAddressRequirements {
        lowest_starting_address: 0,
        highest_ending_address: 0,
        alignment: 0x2_0000,
    };
    let ext = Win64MemExtendedParameter {
        type_and_reserved: 1,
        value: (&raw const addr_req) as usize as u64,
    };
    let base = unsafe {
        hle_virtual_alloc2(
            (!0isize) as *mut c_void,
            ptr::null_mut(),
            0x4_0000,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            (&raw const ext).cast_mut().cast::<c_void>(),
            1,
        )
    };
    assert!(!base.is_null());
    let base_u = base as usize as u64;
    assert_eq!(base_u % 0x2_0000, 0);

    let mid_ptr = (base_u + 0x1_0000) as usize as *mut c_void;
    let tail_ptr = (base_u + 0x2_0000) as usize as *mut c_void;
    assert_eq!(
        unsafe { hle_virtual_free(mid_ptr, 0x1_0000, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) },
        1
    );

    let mut mbi = MemoryBasicInformation {
        base_address: 0,
        allocation_base: 0,
        allocation_protect: 0,
        partition_id: 0,
        region_size: 0,
        state: 0,
        protect: 0,
        type_: 0,
    };
    let mbi_sz = std::mem::size_of::<MemoryBasicInformation>();
    assert_eq!(
        unsafe { hle_virtual_query(mid_ptr, &raw mut mbi, mbi_sz) },
        mbi_sz
    );
    assert_eq!(mbi.allocation_base, base_u + 0x1_0000);
    assert_eq!(mbi.region_size, 0x1_0000);
    assert_eq!(mbi.state, MEM_RESERVE);

    let replaced = unsafe {
        hle_virtual_alloc2(
            (!0isize) as *mut c_void,
            mid_ptr,
            0x1_0000,
            MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_COMMIT,
            PAGE_READWRITE,
            ptr::null_mut(),
            0,
        )
    };
    assert_eq!(replaced, mid_ptr);
    unsafe {
        ptr::write_volatile(replaced.cast::<u64>(), 0x5566_7788_1122_3344u64);
        assert_eq!(
            ptr::read_volatile(replaced.cast::<u64>()),
            0x5566_7788_1122_3344u64
        );
    }
    // Freeing a replaced allocation with MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER restores
    // it back into a placeholder so it can be coalesced with adjacent placeholders.
    assert_eq!(
        unsafe { hle_virtual_free(replaced, 0x1_0000, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) },
        1
    );
    assert_eq!(
        unsafe { hle_virtual_query(replaced, &raw mut mbi, mbi_sz) },
        mbi_sz
    );
    assert_eq!(mbi.state, MEM_RESERVE);
    assert_eq!(
        unsafe { hle_virtual_free(base, 0x2_0000, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) },
        1
    );

    let h_map = unsafe {
        hle_create_file_mapping_w(
            INVALID_HANDLE_VAL,
            ptr::null_mut(),
            PAGE_READWRITE,
            0,
            0x2_0000,
            ptr::null(),
        )
    };
    assert!(!h_map.is_null());
    let view = unsafe {
        hle_map_view_of_file3(
            h_map,
            (!0isize) as *mut c_void,
            tail_ptr,
            0,
            0x2_0000,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            ptr::null_mut(),
            0,
        )
    };
    assert_eq!(view, tail_ptr);
    unsafe {
        ptr::write_volatile(view.cast::<u64>(), 0xCAFE_BABE_1234_5678u64);
        assert_eq!(
            ptr::read_volatile(view.cast::<u64>()),
            0xCAFE_BABE_1234_5678u64
        );
    }
    assert_eq!(
        unsafe {
            hle_unmap_view_of_file2(
                (!0isize) as *mut c_void,
                tail_ptr,
                MEM_UNMAP_WITH_PRESERVE_PLACEHOLDER,
            )
        },
        1
    );
    assert_eq!(unsafe { hle_close_handle(h_map) }, 1);

    assert_eq!(
        unsafe { hle_virtual_free(tail_ptr, 0x1_0000, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) },
        1
    );
    assert_eq!(
        unsafe { hle_virtual_free(tail_ptr, 0x2_0000, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) },
        1
    );
    assert_eq!(
        unsafe { hle_virtual_query(tail_ptr, &raw mut mbi, mbi_sz) },
        mbi_sz
    );
    assert_eq!(mbi.region_size, 0x2_0000);

    assert_eq!(unsafe { hle_virtual_free(base, 0, MEM_RELEASE) }, 1);
    assert_eq!(unsafe { hle_virtual_free(tail_ptr, 0, MEM_RELEASE) }, 1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn linux64_cli_batch7_hooks_rwx_jit_flip_and_stdio_sentinels() {
    // 1. Verify synthetic module registration for msvcp140.dll and stdio pipe sentinels.
    let (syn_hmods, _) = build_default_synthetic_hmods();
    assert!(syn_hmods.contains_key("msvcp140.dll"));
    for h in [STD_INPUT_SENTINEL, STD_OUTPUT_SENTINEL, STD_ERROR_SENTINEL] {
        assert!(gb3_hook_is_open_pipe_handle(h));
        assert!(cli6_hook_is_named_pipe_handle(h));
    }

    // 2. Verify RWX dual-state W^X JIT range flipping via VEH without violating W^X.
    let _g = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _sig = GuestSignalBridge::install().expect("install signal bridge");
    clear_guest_veh_handlers();
    clear_all_rwx_ranges();
    let vh = register_guest_veh(1, rwx_wx_jit_veh as *const () as usize);
    assert_ne!(vh, 0);

    let map = LinuxVmMapping::map_with_prot(None, PAGE_SIZE, LinuxVmProt::ReadWrite)
        .expect("map rw page");
    let code_ptr = map.base_addr() as usize as *mut u8;
    // mov eax, 42; ret -> B8 2A 00 00 00 C3
    unsafe {
        ptr::copy_nonoverlapping([0xB8u8, 0x2A, 0x00, 0x00, 0x00, 0xC3].as_ptr(), code_ptr, 6);
    }
    register_rwx_range(map.base_addr(), map.base_addr() + PAGE_SIZE as u64);

    // Execute on RW page -> VEH flips to RX and returns 42.
    let jit_fn: unsafe extern "win64" fn() -> u32 =
        unsafe { std::mem::transmute(map.base_addr() as usize) };
    assert_eq!(unsafe { jit_fn() }, 42);

    // Write back to RX page -> VEH flips back to RW cleanly, then re-execute.
    unsafe {
        ptr::write_volatile(code_ptr.add(1), 0x2Bu8);
    }
    assert_eq!(unsafe { jit_fn() }, 43);

    unregister_rwx_range(map.base_addr(), map.base_addr() + PAGE_SIZE as u64);
    clear_all_rwx_ranges();
    assert_eq!(unregister_guest_veh(vh), 1);
}

#[test]
fn linux64_detect_bin_layout_root_distinguishes_toolchain_roots() {
    let base = std::env::temp_dir().join(format!("al_detect_bin_root_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);

    let go_root = base.join("go");
    let go_bin = go_root.join("bin");
    fs::create_dir_all(&go_bin).expect("mkdir go/bin");
    fs::write(go_root.join("go.env"), "GOTOOLCHAIN=auto\n").expect("write go.env");
    assert_eq!(
        detect_bin_layout_root(&go_bin).as_deref(),
        Some(go_root.as_path())
    );

    let src_pkg_root = base.join("sdk");
    let src_pkg_bin = src_pkg_root.join("bin");
    fs::create_dir_all(&src_pkg_bin).expect("mkdir sdk/bin");
    fs::create_dir_all(src_pkg_root.join("src")).expect("mkdir sdk/src");
    fs::create_dir_all(src_pkg_root.join("pkg")).expect("mkdir sdk/pkg");
    assert_eq!(
        detect_bin_layout_root(&src_pkg_bin).as_deref(),
        Some(src_pkg_root.as_path())
    );

    let share_root = base.join("portable_tool");
    let share_bin = share_root.join("bin");
    fs::create_dir_all(&share_bin).expect("mkdir portable_tool/bin");
    fs::create_dir_all(share_root.join("share")).expect("mkdir portable_tool/share");
    assert_eq!(
        detect_bin_layout_root(&share_bin).as_deref(),
        Some(share_root.as_path())
    );

    let plain_bin = base.join("plain").join("bin");
    fs::create_dir_all(&plain_bin).expect("mkdir plain/bin");
    assert_eq!(detect_bin_layout_root(&plain_bin), None);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn linux64_dll_tls_block_copies_template_and_zero_fills_tail() {
    let tmpl = crate::linux_abi::GuestStaticTlsTemplate {
        tls_index: 1,
        template_data: vec![0xDE, 0xAD, 0xBE, 0xEF],
        zero_fill_bytes: 12,
        alignment: 32,
    };
    let block = DllTlsBlock::allocate(&tmpl).expect("allocate DllTlsBlock");
    let addr = block.addr();
    assert_eq!(addr % 32, 0);
    let slice = unsafe { std::slice::from_raw_parts(addr as usize as *const u8, 16) };
    assert_eq!(&slice[0..4], &[0xDE, 0xAD, 0xBE, 0xEF]);
    assert!(slice[4..16].iter().all(|&b| b == 0));
}

#[test]
fn linux64_cli_batch8_hooks_stack_alloc_and_pipes() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _sig_lock = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }
    let dir = std::env::temp_dir().join(format!("al_cli8_hooks_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let (low, high) = cli8_hook_current_thread_stack_limits();
    assert!(high > low);

    assert!(cli8_hook_is_named_pipe_handle(STD_OUTPUT_SENTINEL as usize));
    assert!(!cli8_hook_is_named_pipe_handle(0));

    let mem = cli8_hook_local_alloc(0x40, 24);
    assert!(!mem.is_null());
    assert_eq!(cli8_hook_global_lock(mem), mem);
    assert!(cli8_hook_global_size(mem) >= 24);
    assert!(cli8_hook_local_free(mem).is_null());

    assert_eq!(cli8_hook_crt_wputenv("AL_TEST_CLI8", Some("hello_cli8")), 0);
    let wptr = cli8_hook_crt_wgetenv("AL_TEST_CLI8").expect("wgetenv hit");
    let mut len = 0usize;
    unsafe {
        while *wptr.add(len) != 0 {
            len += 1;
        }
        let s = String::from_utf16_lossy(std::slice::from_raw_parts(wptr, len));
        assert_eq!(s, "hello_cli8");
    }

    drop(_active_guard);
    drop(env);
    let _ = fs::remove_dir_all(&dir);
}

fn assert_hle_catalog_resolves(symbols: &[(&str, &str)]) {
    let mut seen = BTreeSet::new();
    for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
        assert!(
            seen.insert((dll, sym)),
            "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
        );
    }

    let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
    let counter = AtomicU64::new(0);
    for &(dll, sym) in symbols {
        assert!(
            seen.contains(&(dll, sym)),
            "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
        );
        let target = hle_target_addr_for_symbol(dll, sym)
            .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
        assert!(
            emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
            "failed to emit counter tail jump for {dll}!{sym}"
        );
    }
    arena.finalize_rx().expect("finalize RX");
}

#[test]
fn entry165_cli_batch10_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("advapi32.dll", "CredEnumerateW"),
        ("propsys.dll", "InitPropVariantFromStringAsVector"),
        ("kernel32.dll", "GetCurrentPackageFullName"),
        ("kernel32.dll", "Thread32First"),
        ("kernel32.dll", "Thread32Next"),
        ("ntdll.dll", "RtlDosPathNameToNtPathName_U_WithStatus"),
        ("ntdll.dll", "RtlFreeUnicodeString"),
    ]);
}

#[test]
fn entry168_cli_batch11_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("kernel32.dll", "ReadConsoleOutputW"),
        ("kernel32.dll", "WriteConsoleOutputW"),
        ("kernel32.dll", "ReadConsoleInputA"),
        ("pdh.dll", "PdhEnumObjectsA"),
        ("shlwapi.dll", "AssocQueryStringW"),
        ("ws2_32.dll", "WSAStringToAddressA"),
        ("ntdll.dll", "wcscat"),
        ("ucrtbase.dll", "lrint"),
        ("ucrtbase.dll", "scalbn"),
        ("msvcrt.dll", "__dllonexit"),
        ("msvcrt.dll", "__lconv_init"),
    ]);
}

#[test]
fn entry170_cli_batch12_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("kernel32.dll", "GetLargestConsoleWindowSize"),
        ("kernel32.dll", "SetConsoleScreenBufferSize"),
        ("shell32.dll", "SHGetKnownFolderItem"),
        ("iphlpapi.dll", "IcmpCreateFile"),
        ("iphlpapi.dll", "Icmp6CreateFile"),
        ("iphlpapi.dll", "IcmpCloseHandle"),
        ("iphlpapi.dll", "IcmpSendEcho"),
        ("iphlpapi.dll", "Icmp6SendEcho2"),
    ]);
}

#[test]
fn entry173_cli_batch13_and_mft_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("ntdll.dll", "memcmp"),
        ("ntdll.dll", "memcpy"),
        ("ntdll.dll", "memmove"),
        ("ntdll.dll", "memset"),
        ("ntdll.dll", "strlen"),
        ("ntdll.dll", "wcslen"),
        ("ntdll.dll", "log"),
        ("mfplat.dll", "MFTEnumEx"),
        ("mfplat.dll", "MFTEnum"),
        ("mfplat.dll", "MFCreateFile"),
        ("mfreadwrite.dll", "MFCreateSinkWriterFromURL"),
        ("mfreadwrite.dll", "MFCreateSinkWriterFromMediaSink"),
    ]);
}

#[test]
fn entry176_cli_batch14_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("advapi32.dll", "GetSecurityDescriptorLength"),
        ("kernel32.dll", "FindFirstStreamW"),
        ("kernel32.dll", "FindNextStreamW"),
        ("kernel32.dll", "GetProcessWorkingSetSizeEx"),
        ("kernel32.dll", "SetProcessWorkingSetSizeEx"),
        ("propsys.dll", "PropVariantToBSTR"),
        ("shell32.dll", "SHCreateItemFromRelativeName"),
        ("shell32.dll", "SHEmptyRecycleBinW"),
        ("shell32.dll", "SHQueryRecycleBinW"),
        ("crypt32.dll", "CryptAcquireCertificatePrivateKey"),
        ("vcruntime140.dll", "__std_terminate"),
        ("vcruntime140.dll", "__intrinsic_setjmp"),
        ("vcruntime140.dll", "longjmp"),
        ("ucrtbase.dll", "isgraph"),
        ("ucrtbase.dll", "_popen"),
        ("ucrtbase.dll", "_pclose"),
        ("ucrtbase.dll", "system"),
        ("ucrtbase.dll", "freopen"),
        ("ucrtbase.dll", "getenv_s"),
        ("ucrtbase.dll", "tmpfile"),
        ("ucrtbase.dll", "tmpnam"),
        ("ucrtbase.dll", "rename"),
    ]);
}

#[test]
fn entry176_cli_batch14_linux_crt_contracts() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _sig_lock = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }
    let dir = std::env::temp_dir().join(format!("al_cli14_crt_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    unsafe {
        // 1. getenv_s against missing & sandboxed env vars
        let mut req = 99usize;
        let mut buf = [0u8; 64];
        assert_eq!(
            hle_crt_getenv_s(
                &mut req,
                buf.as_mut_ptr(),
                buf.len(),
                c"NONEXISTENT_AL_KEY".as_ptr().cast()
            ),
            0
        );
        assert_eq!(req, 0);

        assert_eq!(cli8_hook_crt_wputenv("AL_TEST_CLI14", Some("val14")), 0);
        assert_eq!(
            hle_crt_getenv_s(
                &mut req,
                ptr::null_mut(),
                0,
                c"AL_TEST_CLI14".as_ptr().cast()
            ),
            0
        );
        assert_eq!(req, 6);
        assert_eq!(
            hle_crt_getenv_s(
                &mut req,
                buf.as_mut_ptr(),
                3,
                c"AL_TEST_CLI14".as_ptr().cast()
            ),
            34
        );
        assert_eq!(
            hle_crt_getenv_s(
                &mut req,
                buf.as_mut_ptr(),
                buf.len(),
                c"AL_TEST_CLI14".as_ptr().cast()
            ),
            0
        );
        assert_eq!(&buf[..5], b"val14");

        // 2. tmpnam & tmpfile
        let mut tname = [0u8; 260];
        let p_tname = hle_crt_tmpnam(tname.as_mut_ptr());
        assert_eq!(p_tname, tname.as_mut_ptr());
        assert!(tname[0] != 0);

        let tf = hle_crt_tmpfile();
        assert!(!tf.is_null());
        assert_eq!(hle_crt_fwrite(b"abc".as_ptr(), 1, 3, tf), 3);
        assert_eq!(hle_crt_fclose(tf), 0);

        // 3. rename & freopen inside sandboxed dir
        let src_host = dir.join("cli14_src.txt");
        let dst_host = dir.join("cli14_dst.txt");
        fs::write(&src_host, b"hello14").unwrap();
        let src_c = format!("{}\0", src_host.display());
        let dst_c = format!("{}\0", dst_host.display());
        assert_eq!(hle_crt_rename(src_c.as_ptr(), dst_c.as_ptr()), 0);
        assert!(!src_host.exists() && dst_host.exists());

        let f1 = hle_crt_fopen(dst_c.as_ptr(), c"rb".as_ptr().cast());
        assert!(!f1.is_null());
        let f2 = hle_crt_freopen(dst_c.as_ptr(), c"rb".as_ptr().cast(), f1);
        assert!(!f2.is_null());
        let mut read_buf = [0u8; 16];
        assert_eq!(hle_crt_fread(read_buf.as_mut_ptr(), 1, 7, f2), 7);
        assert_eq!(&read_buf[..7], b"hello14");
        assert_eq!(hle_crt_fclose(f2), 0);
    }

    drop(_active_guard);
    drop(env);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry185_cli_batch15_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("kernel32.dll", "GetMaximumProcessorCount"),
        ("kernel32.dll", "GetMaximumProcessorGroupCount"),
        ("kernel32.dll", "OpenSemaphoreW"),
        ("kernel32.dll", "PathCchRemoveBackslash"),
        ("kernel32.dll", "PathCchRemoveFileSpec"),
        ("advapi32.dll", "OpenSCManagerW"),
        ("advapi32.dll", "EnumServicesStatusExW"),
        ("advapi32.dll", "CloseServiceHandle"),
        ("shell32.dll", "SHEvaluateSystemCommandTemplate"),
        ("vcruntime140.dll", "__std_type_info_compare"),
        ("ucrtbase.dll", "_invalid_parameter_noinfo"),
        ("ucrtbase.dll", "_set_doserrno"),
        ("ucrtbase.dll", "wcstoul"),
        ("ucrtbase.dll", "nearbyintf"),
        ("ucrtbase.dll", "rintf"),
        ("ucrtbase.dll", "remainderf"),
        ("ucrtbase.dll", "scalbnf"),
        ("ucrtbase.dll", "ilogbf"),
        ("ucrtbase.dll", "ilogb"),
        ("ucrtbase.dll", "asinhf"),
        ("ucrtbase.dll", "acoshf"),
        ("ucrtbase.dll", "atanhf"),
        ("ucrtbase.dll", "llroundl"),
        ("ucrtbase.dll", "_fdclass"),
        ("ucrtbase.dll", "_ldclass"),
        ("ucrtbase.dll", "_fdsign"),
        ("ucrtbase.dll", "_ldsign"),
    ]);
}

#[test]
fn entry188_dwrite_hle_catalog_resolves_to_dwrite_com() {
    assert_hle_catalog_resolves(&[("dwrite.dll", "DWriteCreateFactory")]);
    assert_eq!(
        hle_target_addr_for_symbol("dwrite.dll", "DWriteCreateFactory"),
        Some(al_hle::dwrite_com::hle_dwrite_create_factory as *const () as usize as u64)
    );
}

#[test]
fn entry190_cli_batch16_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("advapi32.dll", "CreateServiceW"),
        ("advapi32.dll", "OpenServiceW"),
        ("advapi32.dll", "DeleteService"),
        ("advapi32.dll", "ChangeServiceConfig2W"),
        ("advapi32.dll", "ControlService"),
        ("advapi32.dll", "QueryServiceStatusEx"),
        ("advapi32.dll", "RegisterServiceCtrlHandlerExW"),
        ("advapi32.dll", "SetServiceStatus"),
        ("advapi32.dll", "StartServiceCtrlDispatcherW"),
        ("advapi32.dll", "CloseServiceHandle"),
        ("pdh.dll", "PdhOpenQuery"),
        ("pdh.dll", "PdhAddCounterW"),
        ("pdh.dll", "PdhGetFormattedCounterArrayW"),
        ("ncrypt.dll", "NCryptSignHash"),
    ]);
}

#[test]
fn entry191_d2d1_hle_catalog_resolves_to_d2d1_com() {
    assert_hle_catalog_resolves(&[
        ("d2d1.dll", "D2D1CreateFactory"),
        ("d2d1.dll", "D2D1MakeRotateMatrix"),
        ("d2d1.dll", "D2D1MakeSkewMatrix"),
        ("d2d1.dll", "D2D1IsMatrixInvertible"),
        ("d2d1.dll", "D2D1InvertMatrix"),
    ]);
    assert_eq!(
        hle_target_addr_for_symbol("d2d1.dll", "D2D1CreateFactory"),
        Some(al_hle::d2d1_com::hle_d2d1_create_factory as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("d2d1.dll", "D2D1MakeRotateMatrix"),
        Some(al_hle::d2d1_com::hle_d2d1_make_rotate_matrix as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("d2d1.dll", "D2D1MakeSkewMatrix"),
        Some(al_hle::d2d1_com::hle_d2d1_make_skew_matrix as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("d2d1.dll", "D2D1IsMatrixInvertible"),
        Some(al_hle::d2d1_com::hle_d2d1_is_matrix_invertible as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("d2d1.dll", "D2D1InvertMatrix"),
        Some(al_hle::d2d1_com::hle_d2d1_invert_matrix as *const () as usize as u64)
    );
}

#[test]
fn entry193_cli_batch17_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("ucrtbase.dll", "_stat64i32"),
        ("ucrtbase.dll", "_wsopen_s"),
        ("ucrtbase.dll", "abs"),
        ("kernel32.dll", "WTSGetActiveConsoleSessionId"),
        ("advapi32.dll", "CreateProcessAsUserW"),
        ("wtsapi32.dll", "WTSQueryUserToken"),
    ]);
}

#[test]
fn entry195_cli_batch18_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("psapi.dll", "EnumProcessModules"),
        ("user32.dll", "FindWindowW"),
        ("ucrtbase.dll", "__stdio_common_vfwprintf"),
    ]);
}

#[test]
fn entry197_xaudio2_and_x3daudio_hle_catalog_resolves_to_xaudio2_com() {
    assert_hle_catalog_resolves(&[
        ("xaudio2_9.dll", "XAudio2Create"),
        ("xaudio2_9.dll", "XAudio2CreateWithVersionInfo"),
        ("xaudio2_9.dll", "CreateAudioReverb"),
        ("xaudio2_9.dll", "CreateAudioVolumeMeter"),
        ("xaudio2_9.dll", "X3DAudioInitialize"),
        ("xaudio2_9.dll", "X3DAudioCalculate"),
        ("xaudio2_8.dll", "XAudio2Create"),
        ("xaudio2_8.dll", "XAudio2CreateWithVersionInfo"),
        ("xaudio2_8.dll", "CreateAudioReverb"),
        ("xaudio2_8.dll", "CreateAudioVolumeMeter"),
        ("xaudio2_8.dll", "X3DAudioInitialize"),
        ("xaudio2_8.dll", "X3DAudioCalculate"),
        ("xaudio2_9redist.dll", "XAudio2Create"),
        ("xaudio2_9redist.dll", "XAudio2CreateWithVersionInfo"),
        ("xaudio2_9redist.dll", "CreateAudioReverb"),
        ("xaudio2_9redist.dll", "CreateAudioVolumeMeter"),
        ("xaudio2_9redist.dll", "X3DAudioInitialize"),
        ("xaudio2_9redist.dll", "X3DAudioCalculate"),
        ("x3daudio1_7.dll", "X3DAudioInitialize"),
        ("x3daudio1_7.dll", "X3DAudioCalculate"),
    ]);

    for dll in ["xaudio2_9.dll", "xaudio2_8.dll", "xaudio2_9redist.dll"] {
        assert_eq!(
            hle_target_addr_for_symbol(dll, "XAudio2Create"),
            Some(al_hle::xaudio2_com::hle_xaudio2_create as *const () as usize as u64)
        );
        assert_eq!(
            hle_target_addr_for_symbol(dll, "XAudio2CreateWithVersionInfo"),
            Some(
                al_hle::xaudio2_com::hle_xaudio2_create_with_version_info as *const () as usize
                    as u64
            )
        );
        assert_eq!(
            hle_target_addr_for_symbol(dll, "CreateAudioReverb"),
            Some(al_hle::xaudio2_com::hle_create_audio_reverb as *const () as usize as u64)
        );
        assert_eq!(
            hle_target_addr_for_symbol(dll, "CreateAudioVolumeMeter"),
            Some(al_hle::xaudio2_com::hle_create_audio_volume_meter as *const () as usize as u64)
        );
        assert_eq!(
            hle_target_addr_for_symbol(dll, "X3DAudioInitialize"),
            Some(al_hle::xaudio2_com::hle_x3daudio_initialize as *const () as usize as u64)
        );
        assert_eq!(
            hle_target_addr_for_symbol(dll, "X3DAudioCalculate"),
            Some(al_hle::xaudio2_com::hle_x3daudio_calculate as *const () as usize as u64)
        );
    }

    assert_eq!(
        hle_target_addr_for_symbol("x3daudio1_7.dll", "X3DAudioInitialize"),
        Some(al_hle::xaudio2_com::hle_x3daudio_initialize as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("x3daudio1_7.dll", "X3DAudioCalculate"),
        Some(al_hle::xaudio2_com::hle_x3daudio_calculate as *const () as usize as u64)
    );
}

#[test]
fn entry197_cli_batch19_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[("advapi32.dll", "RegSetKeyValueW")]);
}

#[test]
fn entry201_cli_batch20_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("kernel32.dll", "lstrcmpA"),
        ("kernel32.dll", "GetConsoleScreenBufferInfoEx"),
        ("kernel32.dll", "OpenJobObjectW"),
        ("ntdll.dll", "NtOpenProcess"),
        ("netapi32.dll", "NetLocalGroupEnum"),
        ("iphlpapi.dll", "GetIpForwardTable2"),
        ("iphlpapi.dll", "GetExtendedTcpTable"),
        ("iphlpapi.dll", "GetExtendedUdpTable"),
        ("advapi32.dll", "CryptImportKey"),
    ]);
}

#[test]
fn entry215_cli_batch21_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("ntdll.dll", "LdrFindEntryForAddress"),
        ("ntdll.dll", "LdrRegisterDllNotification"),
        ("kernel32.dll", "QueryFullProcessImageNameA"),
        ("kernel32.dll", "ProcessIdToSessionId"),
        ("ucrtbase.dll", "_wunlink"),
        ("ucrtbase.dll", "wcschr"),
        ("ucrtbase.dll", "_wutime64"),
    ]);
}

#[test]
fn entry226_cli_batch22_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("ntdll.dll", "RtlInitUnicodeString"),
        ("ntdll.dll", "NtCreateKeyedEvent"),
        ("ntdll.dll", "NtWaitForKeyedEvent"),
        ("ucrtbase.dll", "wcscat"),
        ("ucrtbase.dll", "iswspace"),
        ("ucrtbase.dll", "_invalid_parameter_noinfo_noreturn"),
        ("kernel32.dll", "GetCurrentConsoleFont"),
        ("kernel32.dll", "SystemTimeToTzSpecificLocalTimeEx"),
        ("kernel32.dll", "TzSpecificLocalTimeToSystemTimeEx"),
        ("kernel32.dll", "GetSystemFirmwareTable"),
        ("kernel32.dll", "GetComputerNameExA"),
        ("advapi32.dll", "IsValidAcl"),
        ("advapi32.dll", "GetUserNameA"),
        ("combase.dll", "RoOriginateErrorW"),
        ("iphlpapi.dll", "GetIpForwardTable"),
        ("user32.dll", "IsDialogMessageW"),
    ]);
}

#[test]
fn entry239_cli_batch23_hle_catalog_resolves_all_exports_and_thunks() {
    assert_hle_catalog_resolves(&[
        ("ucrtbase.dll", "llabs"),
        ("ucrtbase.dll", "qsort_s"),
        ("ucrtbase.dll", "_rotl"),
        ("ucrtbase.dll", "_rotr"),
        ("ucrtbase.dll", "_byteswap_uint64"),
        ("ucrtbase.dll", "_wcsdup"),
        ("ucrtbase.dll", "_ftime64"),
        ("ucrtbase.dll", "_invoke_watson"),
        ("ucrtbase.dll", "_dtest"),
        ("advapi32.dll", "SetNamedSecurityInfoW"),
        (
            "advapi32.dll",
            "ConvertSecurityDescriptorToStringSecurityDescriptorW",
        ),
        ("kernel32.dll", "GetApplicationUserModelId"),
        ("kernel32.dll", "GetPackageFullName"),
        ("kernel32.dll", "GetPackageFamilyName"),
        ("shlwapi.dll", "SHCreateStreamOnFileW"),
        ("gdi32.dll", "GetObjectA"),
        ("user32.dll", "DrawTextA"),
    ]);
}

#[test]
fn entry203_oleaut32_hle_catalog_resolves_to_oleaut32_com_and_preserves_existing() {
    assert_hle_catalog_resolves(&[
        // Existing 11 exports stay intact.
        ("oleaut32.dll", "SysAllocString"),
        ("oleaut32.dll", "SysAllocStringLen"),
        ("oleaut32.dll", "SysFreeString"),
        ("oleaut32.dll", "SysStringLen"),
        ("oleaut32.dll", "VariantInit"),
        ("oleaut32.dll", "VariantClear"),
        ("oleaut32.dll", "SafeArrayCreateVector"),
        ("oleaut32.dll", "SafeArrayPutElement"),
        ("oleaut32.dll", "SafeArrayDestroy"),
        ("oleaut32.dll", "GetErrorInfo"),
        ("oleaut32.dll", "SetErrorInfo"),
        // Entry #203 exports routed to oleaut32_com.
        ("oleaut32.dll", "SysAllocStringByteLen"),
        ("oleaut32.dll", "SysReAllocString"),
        ("oleaut32.dll", "SysReAllocStringLen"),
        ("oleaut32.dll", "SysStringByteLen"),
        ("oleaut32.dll", "SafeArrayCreate"),
        ("oleaut32.dll", "SafeArrayCreateEx"),
        ("oleaut32.dll", "SafeArrayCopy"),
        ("oleaut32.dll", "SafeArrayGetDim"),
        ("oleaut32.dll", "SafeArrayGetElemsize"),
        ("oleaut32.dll", "SafeArrayGetLBound"),
        ("oleaut32.dll", "SafeArrayGetUBound"),
        ("oleaut32.dll", "SafeArrayLock"),
        ("oleaut32.dll", "SafeArrayUnlock"),
        ("oleaut32.dll", "SafeArrayAccessData"),
        ("oleaut32.dll", "SafeArrayUnaccessData"),
        ("oleaut32.dll", "SafeArrayGetElement"),
        ("oleaut32.dll", "SafeArrayRedim"),
        ("oleaut32.dll", "SafeArrayGetVartype"),
        ("oleaut32.dll", "VariantCopy"),
        ("oleaut32.dll", "VariantCopyInd"),
        ("oleaut32.dll", "VariantChangeType"),
        ("oleaut32.dll", "VariantChangeTypeEx"),
        ("oleaut32.dll", "VariantCompare"),
        ("oleaut32.dll", "SystemTimeToVariantTime"),
        ("oleaut32.dll", "VariantTimeToSystemTime"),
        ("oleaut32.dll", "DosDateTimeToVariantTime"),
        ("oleaut32.dll", "VariantTimeToDosDateTime"),
        ("oleaut32.dll", "CreateErrorInfo"),
    ]);

    assert_eq!(
        hle_target_addr_for_symbol("oleaut32.dll", "SysAllocStringByteLen"),
        Some(al_hle::oleaut32_com::hle_sys_alloc_string_byte_len as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("oleaut32.dll", "SafeArrayCreate"),
        Some(al_hle::oleaut32_com::hle_safe_array_create as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("oleaut32.dll", "SafeArrayRedim"),
        Some(al_hle::oleaut32_com::hle_safe_array_redim as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("oleaut32.dll", "VariantChangeType"),
        Some(al_hle::oleaut32_com::hle_variant_change_type as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("oleaut32.dll", "SystemTimeToVariantTime"),
        Some(al_hle::oleaut32_com::hle_system_time_to_variant_time as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("oleaut32.dll", "CreateErrorInfo"),
        Some(al_hle::oleaut32_com::hle_create_error_info as *const () as usize as u64)
    );
}

#[test]
fn entry209_linux_3d_bringup_raise_exception_and_time_exports() {
    // Continuable thread-naming and debug-print exceptions return cleanly.
    assert!(is_continuable_debug_exception(MS_VC_EXCEPTION, 0));
    assert!(is_continuable_debug_exception(DBG_PRINTEXCEPTION_C, 0));
    assert!(is_continuable_debug_exception(DBG_RIPEXCEPTION, 0));
    assert!(is_continuable_debug_exception(DBG_PRINTEXCEPTION_WIDE_C, 0));
    assert!(!is_continuable_debug_exception(MS_VC_EXCEPTION, 0x1));
    assert!(!is_continuable_debug_exception(0xC000_0005, 0));
    assert!(!is_continuable_debug_exception(0x2047_4343, 0));
    assert!(!is_continuable_debug_exception(0xE06D_7363, 0));

    // Must return without terminating the thread (e.g. SDL3 WIN_SetThreadName).
    unsafe {
        hle_raise_exception(MS_VC_EXCEPTION, 0, 0, ptr::null());
        hle_raise_exception(DBG_PRINTEXCEPTION_C, 0, 0, ptr::null());
    }

    // System time adjustment & sandboxed SetSystemTime symbols resolve cleanly.
    assert_eq!(
        hle_target_addr_for_symbol("kernel32.dll", "GetSystemTimeAdjustment"),
        Some(hle_get_system_time_adjustment as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("kernel32.dll", "SetSystemTime"),
        Some(hle_set_system_time as *const () as usize as u64)
    );
    assert!(hle_target_addr_for_symbol("msvcrt.dll", "_wtoi").is_some());

    let mut adj = 0u32;
    let mut inc = 0u32;
    let mut disabled = 0i32;
    unsafe {
        assert_eq!(
            hle_get_system_time_adjustment(ptr::null_mut(), &mut inc, &mut disabled),
            0
        );
        assert_eq!(
            hle_get_system_time_adjustment(&mut adj, &mut inc, &mut disabled),
            1
        );
        assert!(adj > 0 && inc > 0 && disabled == 1);
        assert_eq!(hle_set_system_time(ptr::null()), 0);
    }
}

/// Builds a synthetic PE64 DLL combining:
/// - Split writable sections: `.didat` (`0x5000`) holds delay IAT, `.data` (`0x6000`) holds `phmod`,
///   TLS `AddressOfIndex` (`0x6010`), TLS callback event ring index (`0x6018`) and log (`0x6020`).
/// - Two delay-load imports from `mod_a.dll!FwdToB` (chained forwarder -> `mod_b.dll` -> `mod_c.dll.#22`)
///   and `mod_c.dll.#22` (direct ordinal).
/// - Unsorted `.pdata` entries covering both TLS callbacks and an interior helper range.
/// - Relocated `.tls` directory with 2 real x86-64 callbacks recording `(cb_id << 8) | reason`.
fn build_entry321_live_dll_pe64() -> Vec<u8> {
    use al_loader::{
        IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
        IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
        IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
        IMAGE_ORDINAL_FLAG64,
    };

    let write_u16 = |buf: &mut [u8], off: usize, val: u16| {
        buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
    };
    let write_u32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };
    let write_u64 = |buf: &mut [u8], off: usize, val: u64| {
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    };

    let preferred_base: u64 = 0x0000_0001_8000_0000;
    let mut img = vec![0u8; 0x1000];

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let pe_off = 0x80usize;
    write_u32(&mut img, 0x3C, pe_off as u32);
    write_u32(&mut img, pe_off, IMAGE_NT_SIGNATURE);

    let coff_off = pe_off + 4;
    write_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff_off + 2, 6);
    write_u16(&mut img, coff_off + 16, 240);
    write_u16(&mut img, coff_off + 18, 0x2022); // EXECUTABLE | LARGE_ADDRESS_AWARE | DLL

    let opt_off = coff_off + 20;
    write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt_off + 4, 0x200);
    write_u32(&mut img, opt_off + 16, 0x1000); // DllMain @ 0x1000
    write_u64(&mut img, opt_off + 24, preferred_base);
    write_u32(&mut img, opt_off + 32, 0x1000);
    write_u32(&mut img, opt_off + 36, 0x200);
    write_u32(&mut img, opt_off + 56, 0x7000);
    write_u32(&mut img, opt_off + 60, 0x400);
    write_u16(&mut img, opt_off + 68, 3);
    write_u32(&mut img, opt_off + 108, 16);

    let dd_off = opt_off + 112;
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8,
        0x3000,
    );
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4,
        36,
    );
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8,
        0x4000,
    );
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4,
        12,
    );
    write_u32(&mut img, dd_off + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x2100);
    write_u32(&mut img, dd_off + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);
    // 3 * 32 bytes: mod_a.dll, mod_c.dll, null terminator
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8,
        0x2000,
    );
    write_u32(
        &mut img,
        dd_off + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        96,
    );

    let sec_base = opt_off + 240;
    let sections = [
        (
            *b".text\0\0\0",
            0x200u32,
            0x1000u32,
            0x200u32,
            0x400u32,
            0x6000_0020u32,
        ),
        (*b".rdata\0\0", 0x200, 0x2000, 0x200, 0x600, 0x4000_0040),
        (*b".pdata\0\0", 36, 0x3000, 0x200, 0x800, 0x4000_0040),
        (*b".reloc\0\0", 12, 0x4000, 0x200, 0xA00, 0x4200_0040),
        (*b".didat\0\0", 0x200, 0x5000, 0x200, 0xC00, 0xC000_0040),
        (*b".data\0\0\0", 0x200, 0x6000, 0x200, 0xE00, 0xC000_0040),
    ];
    for (i, (name, vsize, va, rsize, ptr, chars)) in sections.iter().enumerate() {
        let off = sec_base + i * 40;
        img[off..off + 8].copy_from_slice(name);
        write_u32(&mut img, off + 8, *vsize);
        write_u32(&mut img, off + 12, *va);
        write_u32(&mut img, off + 16, *rsize);
        write_u32(&mut img, off + 20, *ptr);
        write_u32(&mut img, off + 36, *chars);
    }

    // .text (raw 0x400, RVA 0x1000)
    img[0x400..0x600].fill(0xCC);
    // DllMain @ 0x1000: mov eax, 1; ret
    img[0x400..0x406].copy_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);

    // Helper emitting a TLS callback at `cb_rva` that appends `(cb_id << 8) | edx` (u32)
    // to log at RVA `0x6020` using counter at RVA `0x6018`.
    let emit_tls_cb = |buf: &mut [u8], cb_rva: u32, cb_id: u32| {
        let off = 0x400 + (cb_rva as usize - 0x1000);
        let mut c = Vec::new();
        // mov eax, dword ptr [rip + disp(0x6018)]
        let disp_cnt = (0x6018i32) - ((cb_rva as i32) + 6);
        c.extend_from_slice(&[0x8B, 0x05]);
        c.extend_from_slice(&disp_cnt.to_le_bytes());
        // cmp eax, 16; jae done
        c.extend_from_slice(&[0x83, 0xF8, 0x10, 0x73, 0x1A]);
        // lea r8, [rip + disp(0x6020)]
        let cur = cb_rva as i32 + c.len() as i32;
        let disp_log = 0x6020i32 - (cur + 7);
        c.extend_from_slice(&[0x4C, 0x8D, 0x05]);
        c.extend_from_slice(&disp_log.to_le_bytes());
        // mov r9d, edx; or r9d, (cb_id << 8)
        c.extend_from_slice(&[0x41, 0x89, 0xD1]);
        c.extend_from_slice(&[0x41, 0x81, 0xC9]);
        c.extend_from_slice(&(cb_id << 8).to_le_bytes());
        // mov dword ptr [r8 + rax*4], r9d
        c.extend_from_slice(&[0x45, 0x89, 0x0C, 0x80]);
        // inc eax; mov dword ptr [rip + disp(0x6018)], eax
        c.extend_from_slice(&[0xFF, 0xC0]);
        let cur2 = cb_rva as i32 + c.len() as i32;
        let disp_cnt2 = 0x6018i32 - (cur2 + 6);
        c.extend_from_slice(&[0x89, 0x05]);
        c.extend_from_slice(&disp_cnt2.to_le_bytes());
        // ret
        c.push(0xC3);
        // Patch jae rel8 target to `ret`
        let ret_pos = c.len() - 1;
        c[10] = (ret_pos - 11) as u8;
        buf[off..off + c.len()].copy_from_slice(&c);
    };
    emit_tls_cb(&mut img, 0x1040, 1);
    emit_tls_cb(&mut img, 0x1080, 2);

    // .rdata (raw 0x600, RVA 0x2000): delay-import descriptor 0 (mod_a.dll!FwdToB)
    write_u32(&mut img, 0x600, 1);
    write_u32(&mut img, 0x604, 0x2080); // "mod_a.dll"
    write_u32(&mut img, 0x608, 0x6000); // phmod in .data
    write_u32(&mut img, 0x60C, 0x5000); // pIAT in .didat
    write_u32(&mut img, 0x610, 0x20A0); // pINT

    // delay-import descriptor 1 (mod_c.dll!#22)
    write_u32(&mut img, 0x620, 1);
    write_u32(&mut img, 0x624, 0x2090); // "mod_c.dll"
    write_u32(&mut img, 0x628, 0x6008); // phmod in .data
    write_u32(&mut img, 0x62C, 0x5010); // pIAT in .didat
    write_u32(&mut img, 0x630, 0x20B0); // pINT
                                        // descriptor 2 (0x640..0x660) is zero terminator

    img[0x680..0x68A].copy_from_slice(b"mod_a.dll\0");
    img[0x690..0x69A].copy_from_slice(b"mod_c.dll\0");
    write_u64(&mut img, 0x6A0, 0x20C0); // FwdToB hint/name RVA
    write_u64(&mut img, 0x6A8, 0);
    write_u64(&mut img, 0x6B0, IMAGE_ORDINAL_FLAG64 | 22); // ordinal #22
    write_u64(&mut img, 0x6B8, 0);
    write_u16(&mut img, 0x6C0, 0);
    img[0x6C2..0x6C9].copy_from_slice(b"FwdToB\0");

    // IMAGE_TLS_DIRECTORY64 @ RVA 0x2100 (raw 0x700)
    write_u64(&mut img, 0x700, preferred_base + 0x2140);
    write_u64(&mut img, 0x708, preferred_base + 0x2148);
    write_u64(&mut img, 0x710, preferred_base + 0x6010); // AddressOfIndex
    write_u64(&mut img, 0x718, preferred_base + 0x2160); // AddressOfCallBacks
    write_u32(&mut img, 0x720, 8);
    write_u32(&mut img, 0x724, 0x0050_0000);
    write_u64(&mut img, 0x740, 0xCAFE_BABE_1234_5678);
    write_u64(&mut img, 0x760, preferred_base + 0x1040);
    write_u64(&mut img, 0x768, preferred_base + 0x1080);
    write_u64(&mut img, 0x770, 0);

    // .pdata (raw 0x800): intentionally unsorted
    let rf_entries = [
        (0x1080u32, 0x10C0u32, 0x2200u32),
        (0x1000u32, 0x1010u32, 0x2210u32),
        (0x1040u32, 0x107Fu32, 0x2220u32),
    ];
    for (idx, (b, e, u)) in rf_entries.iter().enumerate() {
        write_u32(&mut img, 0x800 + idx * 12, *b);
        write_u32(&mut img, 0x800 + idx * 12 + 4, *e);
        write_u32(&mut img, 0x800 + idx * 12 + 8, *u);
    }

    // .reloc (raw 0xA00): relocate TLS AddressOfCallBacks (0x2118) and cb[0] (0x2160)
    write_u32(&mut img, 0xA00, 0x2000);
    write_u32(&mut img, 0xA04, 12);
    write_u16(&mut img, 0xA08, (10u16 << 12) | 0x118);
    write_u16(&mut img, 0xA0A, (10u16 << 12) | 0x160);

    // .data (raw 0xE00): sentinel TLS index
    write_u32(&mut img, 0xE10, 0xFFFF_FFFF);

    img
}

#[test]
fn entry321_live_autoload_delayload_pdata_and_tls_lifecycle() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry321_live_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    write_three_test_dlls(&dir);
    fs::write(
        dir.join("entry321_host.dll"),
        build_entry321_live_dll_pe64(),
    )
    .expect("write entry321_host.dll");

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "entry321-live",
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
    let async_io = Arc::new(AsyncIoManager::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
    vfs.mount_root("T:\\", &dir).expect("mount T:\\");
    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let d3d12_com = D3D12ComBridge::new(
        caps,
        budget,
        None,
        Some(Arc::clone(&threading)),
        recorder.clone(),
    )
    .expect("d3d12 bridge");
    let dstorage_com = DStorageComBridge::new(
        Arc::clone(&vfs),
        Some(Arc::clone(&threading)),
        Some(Arc::clone(&d3d12_com)),
        recorder.clone(),
    );
    let input_runtime = Arc::new(InputRuntime::new());
    let audio_input_com = AudioInputComBridge::new(recorder.clone(), Arc::clone(&input_runtime));
    let peb = GuestPeb::new(
        0x1_4000_0000,
        r"T:\host_probe.exe",
        "host_probe.exe",
        PROCESS_HEAP_HANDLE,
    );
    let _teb = GuestTeb::install_with_context(Some(Arc::clone(&peb)), None).expect("install TEB");
    let exe_c = Pin::new(b"T:\\host_probe.exe\0".to_vec().into_boxed_slice());
    let exe_w = Pin::new(to_wide_z(r"T:\host_probe.exe").into_boxed_slice());
    let cmdline_a = Pin::new(b"host_probe.exe\0".to_vec().into_boxed_slice());
    let cmdline_w = Pin::new(to_wide_z("host_probe.exe").into_boxed_slice());
    let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
    let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
    let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
    let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
    let crt_data = build_crt_data(&CrtDataInit {
        cmdline_a: &cmdline_a,
        cmdline_w: &cmdline_w,
        exe_cstr: &exe_c,
        exe_wstr: &exe_w,
        argc: 1,
        argv_ptrs: &argv_ptrs,
        argv_w_ptrs: &argv_w_ptrs,
        env_ptrs_a: &env_ptrs_a,
        env_ptrs_w: &env_ptrs_w,
    });
    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();

    let env = Arc::new(LinuxExecEnv {
        recorder,
        live_gpu: false,
        guest_base: 0x1_4000_0000,
        guest_size: 0x1000,
        guest_entry_va: 0x1_4000_1000,
        guest_sections: Vec::new(),
        guest_exe_path: dir.join("host_probe.exe").to_string_lossy().into_owned(),
        peb,
        tls_template: None,
        tls_callback_vas: Vec::new(),
        cmdline_a,
        cmdline_w,
        _exe_w: exe_w,
        argv_cstrs: vec![exe_c],
        _argv_wstrs: Vec::new(),
        argv_ptrs: Mutex::new(argv_ptrs),
        argv_w_ptrs: Mutex::new(argv_w_ptrs),
        _env_cstrs: Vec::new(),
        _env_wstrs: Vec::new(),
        _env_ptrs_a: env_ptrs_a,
        _env_ptrs_w: env_ptrs_w,
        env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
        env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
        crt_data,
        next_handle,
        sys_services: Arc::new(SysServicesRuntime::new(
            Arc::new(AtomicU64::new(0x8000_0000)),
            Arc::clone(&threading),
        )),
        threading,
        async_io,
        vfs,
        sandbox_c_root: None,
        guest_cwd: Mutex::new("T:\\".to_owned()),
        windows: Arc::new(WindowRuntime::new()),
        winsock: Arc::new(WinsockSandbox::new()),
        d3d12_com,
        dstorage_com,
        audio_input_com,
        input_runtime,
        vmem_regions: Mutex::new(BTreeMap::new()),
        file_mappings: Mutex::new(BTreeMap::new()),
        mapped_views: Mutex::new(BTreeMap::new()),
        crt_fds: Mutex::new(BTreeMap::new()),
        crt_streams: Mutex::new(BTreeMap::new()),
        crt_stdin: Mutex::new(CrtStdinState::default()),
        next_wait_reg: AtomicU64::new(0x7800_0001),
        wait_regs: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        conpty_bridges: Mutex::new(BTreeMap::new()),
        conpty_children: Mutex::new(BTreeMap::new()),
        conpty_child_threads: Mutex::new(BTreeSet::new()),
        iocp_file_keys: Mutex::new(BTreeMap::new()),
        toolhelp_snapshots: Mutex::new(BTreeMap::new()),
        stack_guarantee: AtomicU32::new(0x2000),
        find_handles: Mutex::new(BTreeMap::new()),
        crit_secs: Mutex::new(BTreeMap::new()),
        window_classes: Mutex::new(BTreeMap::new()),
        atom_to_wndproc: Mutex::new(BTreeMap::new()),
        hwnd_procs: Mutex::new(BTreeMap::new()),
        window_long_ptrs: Mutex::new(BTreeMap::new()),
        dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
        getenv_cache: Mutex::new(BTreeMap::new()),
        wgetenv_cache: Mutex::new(BTreeMap::new()),
        named_events: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        pointer_lock: None,
        next_class_atom: AtomicU32::new(0xC001),
        suspended_threads: Mutex::new(BTreeMap::new()),
        thread_os_tids: Mutex::new(BTreeMap::new()),
        fiber_contexts: Mutex::new(BTreeMap::new()),
        named_semaphores: Mutex::new(BTreeMap::new()),
        next_tp_work: AtomicU64::new(0xC900_0001),
        tp_works: Mutex::new(BTreeMap::new()),
        terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
        active_workers: (Mutex::new(0), Condvar::new()),
        seh_dispatch: Arc::new(SehDispatcher::new()),
        hle_thunks: Mutex::new(BTreeMap::new()),
        synthetic_hmods: Mutex::new(synthetic_hmods),
        hmod_to_canonical: Mutex::new(hmod_to_canonical),
        plugins: None,
        plugin_provided_imports: AtomicUsize::new(0),
        next_plugin_hmod: AtomicU64::new(0x0000_7FFE_5000_0000),
        loaded_guest_modules: Mutex::new(BTreeMap::new()),
        loading_guest_dlls: Mutex::new(BTreeSet::new()),
        last_dll_load_error: Mutex::new(None),
        last_delay_load_error: Mutex::new(None),
        next_dll_tls_index: AtomicU32::new(1),
        dll_tls_templates: Mutex::new(Vec::new()),
        guest_veh_handles: Mutex::new(Vec::new()),
        guest_onexit_callbacks: Mutex::new(Vec::new()),
        thread_local_atexit_cb: Mutex::new(0),
        guest_signal_handlers: Mutex::new(BTreeMap::new()),
        counters: Mutex::new(Vec::new()),
        rand_seed: AtomicU32::new(1),
        dynamic_load_library_calls: AtomicU64::new(0),
        dynamic_get_proc_address_calls: AtomicU64::new(0),
        guest_exited: AtomicBool::new(false),
        guest_exit_code: AtomicU32::new(0),
        exit_via: Mutex::new("EntryReturn".to_owned()),
    });

    assert_eq!(
        hle_target_addr_for(&env, "kernel32.dll", "ResolveDelayLoadedAPI"),
        Some(hle_resolve_delay_loaded_api as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for(&env, "kernelbase.dll", "ResolveDelayLoadedAPI"),
        Some(hle_resolve_delay_loaded_api as *const () as usize as u64)
    );

    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    unsafe {
        // 1. Load entry321_host.dll (mod_a, mod_b, mod_c are NOT loaded yet!).
        let h_host = hle_load_library_a(c"entry321_host.dll".as_ptr().cast());
        assert!(!h_host.is_null());
        let host_base = h_host as usize as u64;

        // Verify TLS index allocation & DLL_PROCESS_ATTACH callback order [0x101, 0x201].
        assert_eq!(*((host_base + 0x6010) as usize as *const u32), 1);
        let cnt_attach = *((host_base + 0x6018) as usize as *const u32);
        assert_eq!(cnt_attach, 2);
        let log_ptr = (host_base + 0x6020) as usize as *const u32;
        assert_eq!([*log_ptr, *log_ptr.add(1)], [0x101, 0x201]);

        // Verify .pdata RtlLookupFunctionEntry hits unsorted sidecar DLL entries.
        let mut found_base = 0u64;
        let rf_ptr =
            hle_rtl_lookup_function_entry(host_base + 0x1055, &mut found_base, ptr::null_mut());
        assert!(!rf_ptr.is_null());
        assert_eq!(found_base, host_base);
        assert_eq!((*rf_ptr).begin_address, 0x1040);
        assert_eq!((*rf_ptr).end_address, 0x107F);
        assert!(hle_rtl_lookup_function_entry(
            host_base + 0x107F,
            &mut found_base,
            ptr::null_mut()
        )
        .is_null());

        // 2. Resolve delay-loaded chained forwarder mod_a.dll!FwdToB (auto-loads mod_a, mod_b, mod_c!).
        let p_delay_fwd = hle_resolve_delay_loaded_api(
            h_host,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            (host_base + 0x5000) as usize as *mut c_void,
            0,
        );
        assert!(!p_delay_fwd.is_null());
        assert_eq!(
            *((host_base + 0x5000) as usize as *const u64),
            p_delay_fwd as usize as u64
        );
        assert_ne!(*((host_base + 0x6000) as usize as *const u64), 0); // phmod cached!
        let f_fwd: unsafe extern "win64" fn(u32) -> u32 = std::mem::transmute(p_delay_fwd);
        assert_eq!(f_fwd(7), 21);

        // 3. Resolve delay-loaded ordinal import mod_c.dll.#22.
        let p_delay_ord = hle_resolve_delay_loaded_api(
            h_host,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            (host_base + 0x5010) as usize as *mut c_void,
            0,
        );
        assert_eq!(p_delay_ord, p_delay_fwd);
        assert_ne!(*((host_base + 0x6008) as usize as *const u64), 0);

        // 4. Verify TwoHopCycle and MissingDll fail cleanly even with autoload enabled.
        let h_a = hle_get_module_handle_a(c"mod_a.dll".as_ptr().cast());
        assert!(!h_a.is_null());
        for bad_sym in [c"TwoHopCycle", c"MissingDll"] {
            set_last_error(0);
            assert!(hle_get_proc_address(h_a, bad_sym.as_ptr().cast()).is_null());
            assert_eq!(get_last_error(), ERROR_PROC_NOT_FOUND);
        }

        // 5. Verify thread detach TLS callbacks run in order [0x103, 0x203].
        env.run_all_tls_thread_detach();
        assert_eq!(*((host_base + 0x6018) as usize as *const u32), 4);
        assert_eq!([*log_ptr.add(2), *log_ptr.add(3)], [0x103, 0x203]);

        // 6. Unload host DLL: removes .pdata entry, removes from dll_tls_templates, runs detach [0x100, 0x200].
        // Record callback pointers before free (note: we verify template removal & pdata unregister).
        assert_eq!(hle_free_library(h_host), 1);
        assert!(hle_rtl_lookup_function_entry(
            host_base + 0x1055,
            &mut found_base,
            ptr::null_mut()
        )
        .is_null());
        assert!(env
            .dll_tls_templates
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .all(|(_, _, base)| *base != host_base));

        // Clean up auto-loaded sidecar DLLs.
        let h_b = hle_get_module_handle_a(c"mod_b.dll".as_ptr().cast());
        let h_c = hle_get_module_handle_a(c"mod_c.dll".as_ptr().cast());
        assert_eq!(hle_free_library(h_a), 1);
        if !h_b.is_null() {
            assert_eq!(hle_free_library(h_b), 1);
        }
        if !h_c.is_null() {
            assert_eq!(hle_free_library(h_c), 1);
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn adjust_window_rect_family_matches_client_rect_only_model() {
    let mut r1 = [0, 0, 800, 450];
    let mut r2 = [0, 0, 800, 450];
    let mut r3 = [0, 0, 800, 450];
    unsafe {
        assert_eq!(hle_adjust_window_rect(&mut r1, 0x00CF_0000, 0), 1);
        assert_eq!(hle_adjust_window_rect_ex(&mut r2, 0x00CF_0000, 0, 0), 1);
        assert_eq!(
            hle_adjust_window_rect_ex_for_dpi(&mut r3, 0x00CF_0000, 0, 0, 96),
            1
        );
        assert_eq!(
            hle_adjust_window_rect_ex_for_dpi(ptr::null_mut(), 0, 0, 0, 96),
            0
        );
    }
    assert_eq!(r1, [0, 0, 800, 450]);
    assert_eq!(r2, [0, 0, 800, 450]);
    assert_eq!(r3, [0, 0, 800, 450]);
    assert_eq!(
        hle_target_addr_for_symbol("user32.dll", "AdjustWindowRectExForDpi"),
        Some(hle_adjust_window_rect_ex_for_dpi as *const () as usize as u64)
    );
}

#[test]
fn entry475_multibyte_utf8_strict_and_latin1_roundtrip() {
    const CP_UTF8: u32 = 65001;
    const CP_ISO_8859_1: u32 = 28591;
    const MB_ERR_INVALID_CHARS: u32 = 0x0000_0008;
    const WC_ERR_INVALID_CHARS: u32 = 0x0000_0080;
    const ERROR_NO_UNICODE_TRANSLATION: u32 = 1113;

    unsafe {
        let bad_u8 = [b'A', 0xFF, 0xFE, b'B'];
        let mut wbuf = [0u16; 16];
        set_last_error(0);
        assert_eq!(
            hle_multi_byte_to_wide_char(
                CP_UTF8,
                MB_ERR_INVALID_CHARS,
                bad_u8.as_ptr(),
                bad_u8.len() as i32,
                wbuf.as_mut_ptr(),
                wbuf.len() as i32,
            ),
            0
        );
        assert_eq!(hle_get_last_error(), ERROR_NO_UNICODE_TRANSLATION);

        let unpaired_utf16 = [b'A' as u16, 0xD800u16, b'B' as u16];
        let mut u8buf = [0u8; 16];
        set_last_error(0);
        assert_eq!(
            hle_wide_char_to_multi_byte(
                CP_UTF8,
                WC_ERR_INVALID_CHARS,
                unpaired_utf16.as_ptr(),
                unpaired_utf16.len() as i32,
                u8buf.as_mut_ptr(),
                u8buf.len() as i32,
                ptr::null(),
                ptr::null_mut(),
            ),
            0
        );
        assert_eq!(hle_get_last_error(), ERROR_NO_UNICODE_TRANSLATION);

        let latin1 = [b'c', b'a', b'f', 0xE9, b' ', 0xA3, b' ', 0xF1];
        let wlen = hle_multi_byte_to_wide_char(
            CP_ISO_8859_1,
            0,
            latin1.as_ptr(),
            latin1.len() as i32,
            wbuf.as_mut_ptr(),
            wbuf.len() as i32,
        );
        assert_eq!(wlen, 8);
        assert_eq!(
            &wbuf[..8],
            &[
                b'c' as u16,
                b'a' as u16,
                b'f' as u16,
                0x00E9,
                b' ' as u16,
                0x00A3,
                b' ' as u16,
                0x00F1
            ]
        );

        let mut used_def: i32 = -1;
        let blen = hle_wide_char_to_multi_byte(
            CP_ISO_8859_1,
            0,
            wbuf.as_ptr(),
            8,
            u8buf.as_mut_ptr(),
            u8buf.len() as i32,
            ptr::null(),
            &mut used_def,
        );
        assert_eq!(blen, 8);
        assert_eq!(&u8buf[..8], &latin1);
        assert_eq!(used_def, 0);

        let euro = [0x20ACu16];
        let elen = hle_wide_char_to_multi_byte(
            CP_ISO_8859_1,
            0,
            euro.as_ptr(),
            1,
            u8buf.as_mut_ptr(),
            u8buf.len() as i32,
            ptr::null(),
            &mut used_def,
        );
        assert_eq!(elen, 1);
        assert_eq!(u8buf[0], b'?');
        assert_eq!(used_def, 1);
    }
}

#[test]
fn entry527_get_file_information_by_handle_returns_stable_file_index() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry527_file_id_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let path_a = dir.join("alpha.bin");
    let path_b = dir.join("beta.bin");
    fs::write(&path_a, b"zstd identity verification payload").unwrap();
    fs::write(&path_b, b"distinct file content").unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let open_read = |name: &str| {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            hle_create_file_w(
                wide.as_ptr(),
                0x8000_0000, // GENERIC_READ
                7,           // FILE_SHARE_READ | WRITE | DELETE
                ptr::null_mut(),
                3, // OPEN_EXISTING
                0x80,
                ptr::null_mut(),
            )
        }
    };

    let h_a1 = open_read("alpha.bin");
    let h_a2 = open_read("alpha.bin");
    let h_b = open_read("beta.bin");
    assert_ne!(h_a1, INVALID_HANDLE_VAL);
    assert_ne!(h_a2, INVALID_HANDLE_VAL);
    assert_ne!(h_b, INVALID_HANDLE_VAL);
    assert_ne!(h_a1, h_a2);

    let read_id = |h: *mut c_void| -> (u32, u32, u32) {
        let mut info = [0u8; 52];
        let ok = unsafe { hle_get_file_information_by_handle(h, info.as_mut_ptr()) };
        assert_eq!(ok, 1);
        let vol = u32::from_le_bytes(info[28..32].try_into().unwrap());
        let idx_hi = u32::from_le_bytes(info[44..48].try_into().unwrap());
        let idx_lo = u32::from_le_bytes(info[48..52].try_into().unwrap());
        (vol, idx_hi, idx_lo)
    };

    let id_a1 = read_id(h_a1);
    let id_a2 = read_id(h_a2);
    let id_b = read_id(h_b);

    assert_eq!(id_a1, id_a2, "same file opened twice must share identity");
    assert_ne!(id_a1, id_b, "distinct files must have distinct file index");

    unsafe {
        let _ = hle_close_handle(h_a1);
        let _ = hle_close_handle(h_a2);
        let _ = hle_close_handle(h_b);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry530_create_io_completion_port_accepts_live_winsock_socket() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry530_iocp_sock_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let port = unsafe { hle_create_io_completion_port(INVALID_HANDLE_VAL, ptr::null_mut(), 0, 1) };
    assert!(!port.is_null(), "IOCP creation must succeed");

    // Live Winsock socket handle must associate with the IOCP port.
    env.winsock
        .wsa_startup(0x0202, &env.recorder)
        .expect("wsa_startup must succeed");
    let sock = env.winsock.socket(2, 1, 0, &env.recorder);
    assert_ne!(sock, u64::MAX);
    let assoc = unsafe {
        hle_create_io_completion_port(sock as usize as *mut c_void, port, sock as usize, 0)
    };
    assert_eq!(
        assoc, port,
        "CreateIoCompletionPort must accept live Winsock socket handle"
    );

    // Bogus non-socket handle must still fail with ERROR_INVALID_HANDLE (6).
    let bad = unsafe { hle_create_io_completion_port(0xDEAD_BEEFusize as *mut c_void, port, 0, 0) };
    assert!(bad.is_null());
    assert_eq!(get_last_error(), ERROR_INVALID_HANDLE);

    let _ = env.winsock.closesocket(sock, &env.recorder);
    let _ = env.winsock.wsa_cleanup(&env.recorder);
    unsafe {
        let _ = hle_close_handle(port);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry534_cancel_io_ex_and_pipe_symbol_lookup() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry534_sock_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    env.winsock
        .wsa_startup(0x0202, &env.recorder)
        .expect("wsa_startup must succeed");
    let sock = env.winsock.socket(2, 1, 0, &env.recorder);
    assert_ne!(sock, u64::MAX);

    // CancelIoEx must accept live Winsock socket handles and reject bogus ones.
    assert_eq!(
        unsafe { hle_cancel_io_ex(sock as usize as *mut c_void, ptr::null()) },
        1
    );
    assert_eq!(
        unsafe { hle_cancel_io_ex(0xDEAD_BEEFusize as *mut c_void, ptr::null()) },
        0
    );
    assert_eq!(get_last_error(), ERROR_INVALID_HANDLE);

    // _pipe must resolve via the PE64 symbol table for both ucrtbase.dll and msvcrt.dll.
    assert!(hle_target_addr_for_symbol("ucrtbase.dll", "_pipe").is_some());
    assert!(hle_target_addr_for_symbol("msvcrt.dll", "_pipe").is_some());

    let _ = env.winsock.closesocket(sock, &env.recorder);
    let _ = env.winsock.wsa_cleanup(&env.recorder);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry539_from_app_mapping_and_wsa_accept() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry539_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    // 1. All three Wave 49 imports must resolve cleanly in the PE64 symbol table.
    assert!(hle_target_addr_for_symbol("kernel32.dll", "CreateFileMappingFromApp").is_some());
    assert!(hle_target_addr_for_symbol("kernel32.dll", "MapViewOfFileFromApp").is_some());
    assert!(hle_target_addr_for_symbol("ws2_32.dll", "WSAAccept").is_some());

    // 2. CreateFileMappingFromApp + MapViewOfFileFromApp anonymous roundtrip.
    unsafe {
        let hmap = hle_create_file_mapping_from_app(
            INVALID_HANDLE_VAL,
            ptr::null_mut(),
            PAGE_READWRITE,
            65536,
            ptr::null(),
        );
        assert!(!hmap.is_null());
        let view = hle_map_view_of_file_from_app(hmap, 0x0002 | 0x0004, 0, 65536);
        assert!(!view.is_null());
        let bytes = std::slice::from_raw_parts_mut(view as *mut u8, 16);
        bytes.copy_from_slice(b"Wave49MappingOK!");
        assert_eq!(&bytes[..], b"Wave49MappingOK!");
        assert_eq!(hle_unmap_view_of_file(view), 1);
        assert_eq!(hle_close_handle(hmap), 1);

        // Invalid mapping handle must fail cleanly.
        assert!(
            hle_map_view_of_file_from_app(0xDEAD_BEEFusize as *mut c_void, 0x0004, 0, 4096)
                .is_null()
        );
    }

    // 3. WSAAccept over loopback with null condition, CF_ACCEPT, and CF_REJECT.
    unsafe extern "win64" fn cond_accept(
        caller_id: *const symbol_table::WsaBufEntry539,
        _caller_data: *const symbol_table::WsaBufEntry539,
        _sqos: *mut c_void,
        _gqos: *mut c_void,
        _callee_id: *const symbol_table::WsaBufEntry539,
        _callee_data: *const symbol_table::WsaBufEntry539,
        _g: *mut u32,
        data: usize,
    ) -> i32 {
        assert!(!caller_id.is_null() && (*caller_id).len >= 16);
        data as i32
    }

    env.winsock
        .wsa_startup(0x0202, &env.recorder)
        .expect("wsa_startup");
    let listener = env.winsock.socket(2, 1, 0, &env.recorder);
    assert_ne!(listener, u64::MAX);
    let bind_addr = al_hle::winsock_sandbox::SandboxSockAddr::ipv4([127, 0, 0, 1], 0);
    assert_eq!(env.winsock.bind(listener, bind_addr, &env.recorder), 0);
    assert_eq!(env.winsock.listen(listener, 4, &env.recorder), 0);
    let bound = env.winsock.bound_addr(listener).expect("bound addr");

    // Null condition (CF_ACCEPT default)
    let c1 = env.winsock.socket(2, 1, 0, &env.recorder);
    assert_eq!(env.winsock.connect(c1, bound, &env.recorder), 0);
    let mut sa_buf = [0u8; 32];
    let mut sa_len = sa_buf.len() as i32;
    let a1 = unsafe {
        symbol_table::hle_ws2_wsa_accept_entry539(
            listener as usize,
            sa_buf.as_mut_ptr(),
            &mut sa_len,
            0,
            0,
        )
    };
    assert_ne!(a1, INVALID_SOCKET as usize);
    let _ = env.winsock.closesocket(a1 as u64, &env.recorder);
    let _ = env.winsock.closesocket(c1, &env.recorder);

    // Explicit CF_REJECT (1) must close accepted socket and set WSAECONNREFUSED (10061).
    let c2 = env.winsock.socket(2, 1, 0, &env.recorder);
    assert_eq!(env.winsock.connect(c2, bound, &env.recorder), 0);
    let a2 = unsafe {
        symbol_table::hle_ws2_wsa_accept_entry539(
            listener as usize,
            ptr::null_mut(),
            ptr::null_mut(),
            cond_accept as *const () as usize,
            1,
        )
    };
    assert_eq!(a2, INVALID_SOCKET as usize);
    assert_eq!(env.winsock.get_last_error(), 10061);
    let _ = env.winsock.closesocket(c2, &env.recorder);

    // Explicit CF_ACCEPT (0) succeeds with peer sockaddr populated into scratch.
    let c3 = env.winsock.socket(2, 1, 0, &env.recorder);
    assert_eq!(env.winsock.connect(c3, bound, &env.recorder), 0);
    let a3 = unsafe {
        symbol_table::hle_ws2_wsa_accept_entry539(
            listener as usize,
            ptr::null_mut(),
            ptr::null_mut(),
            cond_accept as *const () as usize,
            0,
        )
    };
    assert_ne!(a3, INVALID_SOCKET as usize);
    let _ = env.winsock.closesocket(a3 as u64, &env.recorder);
    let _ = env.winsock.closesocket(c3, &env.recorder);

    let _ = env.winsock.closesocket(listener, &env.recorder);
    let _ = env.winsock.wsa_cleanup(&env.recorder);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry559_multithread_guest_exit_unblocks_wsa_poll_worker() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry559_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    let os_ext = al_hle::win64_os_ext::default_os_ext();
    os_ext.attach_winsock(Arc::clone(&env.winsock));
    os_ext
        .cli_batch_ext
        .attach_runtime_hooks(LINUX_CLI_BATCH_EXT_HOOKS);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    env.winsock
        .wsa_startup(0x0202, &env.recorder)
        .expect("wsa_startup");
    let listener = env.winsock.socket(2, 1, 0, &env.recorder);
    assert_ne!(listener, u64::MAX);
    let bind_addr = al_hle::winsock_sandbox::SandboxSockAddr::ipv4([127, 0, 0, 1], 0);
    assert_eq!(env.winsock.bind(listener, bind_addr, &env.recorder), 0);
    assert_eq!(env.winsock.listen(listener, 4, &env.recorder), 0);

    unsafe extern "win64" fn worker_poll_loop(sock: u64) -> u32 {
        let mut pfd = al_hle::win64_os_ext::cli_batch_ext::WsaPollFd {
            fd: sock,
            events: al_hle::winsock_sandbox::POLLIN,
            revents: 0,
        };
        loop {
            let _ = al_hle::win64_os_ext::cli_batch_ext::hle_ws2_wsa_poll(&mut pfd, 1, -1);
        }
    }

    let worker_env = Arc::clone(&env);
    let worker_started = Arc::new(AtomicBool::new(false));
    let started_flag = Arc::clone(&worker_started);
    let jh = std::thread::spawn(move || {
        let _worker_teb = GuestTeb::install().expect("install worker GuestTeb");
        let _worker_guard = GuestThreadGuard::enter(&worker_env.input_runtime, false);
        started_flag.store(true, Ordering::Release);
        unsafe { call_win64_with_exit_guard(worker_poll_loop as *const () as u64, listener) }
    });

    while !worker_started.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(30));

    let exit_start = Instant::now();
    assert!(env.begin_exit(0, "EntryReturn"));
    env.wake_all_for_process_exit();

    let outcome = jh.join().expect("worker thread must join cleanly");
    assert_eq!(outcome, GuestCallOutcome::ExitedViaJump(0));
    assert!(
        exit_start.elapsed() < Duration::from_millis(500),
        "multithread WSAPoll exit took too long: {:?}",
        exit_start.elapsed()
    );

    // Ensure cli_batch_ext RwLock was cleanly released before teardown.
    os_ext.detach_runtime_hooks();
    let _ = env.winsock.closesocket(listener, &env.recorder);
    let _ = env.winsock.wsa_cleanup(&env.recorder);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn edit_control_sel_and_replace_utf16() {
    assert_eq!(normalize_edit_sel(11, 6, 11), (6, 11));
    assert_eq!(normalize_edit_sel(11, 11, 6), (6, 11));
    assert_eq!(normalize_edit_sel(11, 0, -1), (0, 11));
    assert_eq!(normalize_edit_sel(11, -1, 5), (11, 11));
    assert_eq!(normalize_edit_sel(11, 2, 99), (2, 11));

    let (s, caret) = edit_replace_sel_utf16("Hello World", 6, 11, "AnotherLayer");
    assert_eq!(s, "Hello AnotherLayer");
    assert_eq!(caret, 18);

    let (s2, caret2) = edit_replace_sel_utf16(&s, 0, 5, "Hi");
    assert_eq!(s2, "Hi AnotherLayer");
    assert_eq!(caret2, 2);

    let (s3, caret3) = edit_replace_sel_utf16(&s2, caret2, caret2, "!");
    assert_eq!(s3, "Hi! AnotherLayer");
    assert_eq!(caret3, 3);
}

#[test]
fn treeview_tvm_getcount_and_deleteitem() {
    let dir = std::env::temp_dir().join(format!(
        "al-entry581-tv-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let _ = fs::create_dir_all(&dir);
    let env = build_unit_test_exec_env(&dir);
    let hwnd_val = 0x5456_5810_u64;
    let hwnd = hwnd_val as *mut c_void;
    let text_utf16 = |s: &str| -> Vec<u16> { s.encode_utf16().chain(Some(0)).collect() };

    let make_insert = |parent: usize, text_ptr: usize| -> [u8; 64] {
        let mut buf = [0u8; 64];
        buf[0..8].copy_from_slice(&parent.to_le_bytes());
        buf[40..48].copy_from_slice(&text_ptr.to_le_bytes());
        buf
    };

    let root_text = text_utf16("Root");
    let child_a_text = text_utf16("ChildA");
    let child_b_text = text_utf16("ChildB");
    let root_ins = make_insert(0xFFFF_0000, root_text.as_ptr() as usize);

    unsafe {
        // Empty control reports 0
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x1105, 0, 0, true),
            0
        );

        let root_h =
            dispatch_builtin_control_message(&env, hwnd, 0x1132, 0, root_ins.as_ptr() as i64, true)
                as usize;
        assert!(root_h >= 0x5456_0001);

        let child_a_ins = make_insert(root_h, child_a_text.as_ptr() as usize);
        let child_a_h = dispatch_builtin_control_message(
            &env,
            hwnd,
            0x1132,
            0,
            child_a_ins.as_ptr() as i64,
            true,
        ) as usize;
        assert!(child_a_h > root_h);

        let child_b_ins = make_insert(child_a_h, child_b_text.as_ptr() as usize);
        let _child_b_h = dispatch_builtin_control_message(
            &env,
            hwnd,
            0x1132,
            0,
            child_b_ins.as_ptr() as i64,
            true,
        ) as usize;

        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x1105, 0, 0, true),
            3
        );

        // Deleting ChildA removes ChildA and its descendant ChildB
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x1101, 0, child_a_h as i64, true),
            1
        );
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x1105, 0, 0, true),
            1
        );

        // Deleting TVI_ROOT clears all remaining items
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x1101, 0, 0xFFFF_0000, true),
            1
        );
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x1105, 0, 0, true),
            0
        );
    }

    linux_treeview_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&hwnd_val);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn statusbar_multipart_parts_and_text_a_w() {
    let dir = std::env::temp_dir().join(format!(
        "al-entry100-sb-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let _ = fs::create_dir_all(&dir);
    let env = build_unit_test_exec_env(&dir);
    let hwnd_val = env
        .windows
        .create_window_ex(
            true,
            CreateWindowDesc {
                class_name: "msctls_statusbar32".to_owned(),
                width: 640,
                ..CreateWindowDesc::default()
            },
            &env.recorder,
        )
        .expect("create statusbar");
    let hwnd = hwnd_val as *mut c_void;
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(Some(0)).collect() };
    let mut got_rights = [-1i32; 4];

    unsafe {
        // SB_SETPARTS / SB_GETPARTS
        let rights = [120i32, 320, -1];
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x0404, 3, rights.as_ptr() as i64, true),
            1
        );
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                hwnd,
                0x0406,
                4,
                got_rights.as_mut_ptr() as i64,
                true
            ),
            3
        );
        assert_eq!(got_rights, [120, 320, -1, -1]);

        // SB_SETTEXTW / SB_GETTEXTW / SB_GETTEXTLENGTHW (including SBT_NOBORDERS)
        let ready = wide("Ready");
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x040B, 0, ready.as_ptr() as i64, true),
            1
        );
        let items = wide("Items: 3");
        // SBT_NOBORDERS (0x0100) is in the high byte of the low word (bits 8..15).
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                hwnd,
                0x040B,
                0x0100u64 | 1,
                items.as_ptr() as i64,
                true
            ),
            1
        );
        let mut wbuf = vec![0u16; 32];
        let ret = dispatch_builtin_control_message(
            &env,
            hwnd,
            0x040D,
            (32u64 << 16) | 1,
            wbuf.as_mut_ptr() as i64,
            true,
        );
        assert_eq!(ret & 0xFFFF, 8);
        assert_eq!(ret >> 16, 0x0100);
        assert_eq!(String::from_utf16_lossy(&wbuf[..8]), "Items: 3");
        assert_eq!(wbuf[8], 0);
        // Normal Win32 callers pass only the part index (high word 0):
        // SB_GETTEXTW must still write the full null-terminated string.
        let mut plain_wbuf = vec![0u16; 32];
        let plain_ret = dispatch_builtin_control_message(
            &env,
            hwnd,
            0x040D,
            1,
            plain_wbuf.as_mut_ptr() as i64,
            true,
        );
        assert_eq!(plain_ret & 0xFFFF, 8);
        assert_eq!(plain_ret >> 16, 0x0100);
        assert_eq!(String::from_utf16_lossy(&plain_wbuf[..8]), "Items: 3");
        assert_eq!(plain_wbuf[8], 0);
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x040C, 0, 0, true),
            5
        );
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x040C, 1, 0, true),
            (0x0100 << 16) | 8
        );

        // SB_SETTEXTA / SB_GETTEXTA / SB_GETTEXTLENGTHA
        let ansi = b"OK\0";
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x0401, 2, ansi.as_ptr() as i64, false),
            1
        );
        let mut abuf = [0u8; 16];
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                hwnd,
                0x0402,
                (16u64 << 16) | 2,
                abuf.as_mut_ptr() as i64,
                false
            ),
            2
        );
        assert_eq!(&abuf[..2], b"OK");
        assert_eq!(abuf[2], 0);
        // SB_GETTEXTA with only the part index in wParam also writes full text.
        let mut plain_abuf = [0u8; 16];
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                hwnd,
                0x0402,
                2,
                plain_abuf.as_mut_ptr() as i64,
                false
            ),
            2
        );
        assert_eq!(&plain_abuf[..2], b"OK");
        assert_eq!(plain_abuf[2], 0);
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x0403, 2, 0, false),
            2
        );

        // Reducing the part count truncates stale part text.
        let fewer = [200i32, -1];
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x0404, 2, fewer.as_ptr() as i64, true),
            1
        );
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                hwnd,
                0x0406,
                4,
                got_rights.as_mut_ptr() as i64,
                true
            ),
            2
        );
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x040C, 2, 0, true),
            0
        );

        // SB_SIMPLE text uses part index 0xFF.
        let simple = wide("Loading");
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                hwnd,
                0x040B,
                0xFF,
                simple.as_ptr() as i64,
                true
            ),
            1
        );
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x040C, 0xFF, 0, true),
            7
        );
        let mut simple_buf = vec![0u16; 32];
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                hwnd,
                0x040D,
                0xFF,
                simple_buf.as_mut_ptr() as i64,
                true
            ),
            7
        );
        assert_eq!(String::from_utf16_lossy(&simple_buf[..7]), "Loading");
        assert_eq!(simple_buf[7], 0);
    }

    linux_statusbar_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&hwnd_val);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn listview_set_get_subitem_text_delete_and_next_item() {
    let dir = std::env::temp_dir().join(format!(
        "al-entry100-lv-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let _ = fs::create_dir_all(&dir);
    let env = build_unit_test_exec_env(&dir);
    let hwnd_val = env
        .windows
        .create_window_ex(
            true,
            CreateWindowDesc {
                class_name: "SysListView32".to_owned(),
                ..CreateWindowDesc::default()
            },
            &env.recorder,
        )
        .expect("create listview");
    let hwnd = hwnd_val as *mut c_void;
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(Some(0)).collect() };
    let lvitem = |item: i32, sub: i32, text_ptr: usize, cch_max: i32| -> [u8; 64] {
        let mut buf = [0u8; 64];
        buf[0..4].copy_from_slice(&0x0001u32.to_le_bytes()); // LVIF_TEXT
        buf[4..8].copy_from_slice(&item.to_le_bytes());
        buf[8..12].copy_from_slice(&sub.to_le_bytes());
        buf[24..32].copy_from_slice(&(text_ptr as u64).to_le_bytes());
        buf[32..36].copy_from_slice(&cch_max.to_le_bytes());
        buf
    };

    unsafe {
        let alpha = wide("Alpha");
        let beta = wide("Beta");
        let ins_alpha = lvitem(-1, 0, alpha.as_ptr() as usize, 0);
        let ins_beta = lvitem(-1, 0, beta.as_ptr() as usize, 0);
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                hwnd,
                0x104D,
                0,
                ins_alpha.as_ptr() as i64,
                true
            ),
            0
        );
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x104D, 0, ins_beta.as_ptr() as i64, true),
            1
        );

        // LVM_SETITEMTEXTW / LVM_GETITEMTEXTW on subitem 1
        let sub_a = wide("SubA");
        let set_sub = lvitem(0, 1, sub_a.as_ptr() as usize, 0);
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x1074, 0, set_sub.as_ptr() as i64, true),
            1
        );
        let mut wbuf = vec![0u16; 32];
        let get_sub = lvitem(0, 1, wbuf.as_mut_ptr() as usize, 32);
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x1073, 0, get_sub.as_ptr() as i64, true),
            4
        );
        assert_eq!(String::from_utf16_lossy(&wbuf[..4]), "SubA");
        assert_eq!(wbuf[4], 0);

        // LVM_GETITEMTEXTA on column 0 returns characters copied (excluding NUL).
        let mut abuf = [0u8; 16];
        let get_a = lvitem(0, 0, abuf.as_mut_ptr() as usize, 16);
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x102D, 0, get_a.as_ptr() as i64, false),
            5
        );
        assert_eq!(&abuf[..5], b"Alpha");
        assert_eq!(abuf[5], 0);

        // Truncated buffer capacity: only cch_max - 1 characters are copied.
        let mut short_buf = [0u8; 16];
        let get_short = lvitem(0, 0, short_buf.as_mut_ptr() as usize, 3);
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                hwnd,
                0x102D,
                0,
                get_short.as_ptr() as i64,
                false
            ),
            2
        );
        assert_eq!(&short_buf[..2], b"Al");
        assert_eq!(short_buf[2], 0);

        // LVM_SETITEM (LVIF_STATE) + LVM_GETNEXTITEM (LVNI_SELECTED)
        let mut set_state = [0u8; 64];
        set_state[0..4].copy_from_slice(&0x0008u32.to_le_bytes()); // LVIF_STATE
        set_state[4..8].copy_from_slice(&1i32.to_le_bytes());
        set_state[12..16].copy_from_slice(&0x0002u32.to_le_bytes()); // LVIS_SELECTED
        set_state[16..20].copy_from_slice(&0x0002u32.to_le_bytes());
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                hwnd,
                0x104C,
                0,
                set_state.as_ptr() as i64,
                true
            ),
            1
        );
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x100C, u64::MAX, 0x0002, true),
            1
        );

        // LVM_DELETEITEM shifts remaining rows and their item state.
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x1008, 0, 0, true),
            1
        );
        let mut wbuf2 = vec![0u16; 32];
        let get_beta = lvitem(0, 0, wbuf2.as_mut_ptr() as usize, 32);
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x1073, 0, get_beta.as_ptr() as i64, true),
            4
        );
        assert_eq!(String::from_utf16_lossy(&wbuf2[..4]), "Beta");
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x100C, u64::MAX, 0x0002, true),
            0
        );

        // LVM_DELETEALLITEMS clears the control.
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x1009, 0, 0, true),
            1
        );
        assert_eq!(
            dispatch_builtin_control_message(&env, hwnd, 0x100C, u64::MAX, 0, true),
            -1
        );
    }

    linux_listview_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&hwnd_val);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry601_guest_env_sanitizes_host_posix_pwd_and_defaults_user_dirs() {
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    let dir = std::env::temp_dir().join(format!("al_entry601_env_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    let env = build_unit_test_exec_env(&dir);
    let expected_cwd = current_guest_cwd(&env);
    assert!(
        !expected_cwd.starts_with('/'),
        "guest cwd must be a Windows path, got {expected_cwd}"
    );

    // 1. Deterministic sanitization checks (independent of host env).
    assert_eq!(
        sanitize_host_env_fallback(
            &env,
            "PWD",
            Some("/mnt/c/Users/Androtim/Documents/My Games/CopGame".to_owned()),
        ),
        Some(expected_cwd.clone())
    );
    assert_eq!(
        sanitize_host_env_fallback(&env, "pwd", Some("/home/runner/work".to_owned())),
        Some(expected_cwd.clone())
    );
    assert_eq!(
        sanitize_host_env_fallback(&env, "PWD", Some(r"C:\work\proj".to_owned())),
        Some(r"C:\work\proj".to_owned())
    );
    assert_eq!(sanitize_host_env_fallback(&env, "PWD", None), None);

    // 2. Fallback defaults provide valid Windows user/temp directories even if unseeded,
    //    while resolve_guest_env_var preserves values already seeded into sys_services.
    for (name, expected) in [
        ("APPDATA", DEFAULT_GUEST_APPDATA),
        ("LOCALAPPDATA", DEFAULT_GUEST_LOCALAPPDATA),
        ("USERPROFILE", DEFAULT_GUEST_USERPROFILE),
        ("HOMEDRIVE", DEFAULT_GUEST_HOMEDRIVE),
        ("HOMEPATH", DEFAULT_GUEST_HOMEPATH),
        ("TEMP", DEFAULT_GUEST_TEMP),
        ("TMP", DEFAULT_GUEST_TEMP),
    ] {
        assert_eq!(
            sanitize_host_env_fallback(&env, name, Some("/tmp/host_posix".to_owned())).as_deref(),
            Some(expected),
            "unexpected sanitized fallback for {name}"
        );
        let resolved = resolve_guest_env_var(&env, name, true)
            .unwrap_or_else(|| panic!("missing resolved env var {name}"));
        assert!(
            !resolved.starts_with('/'),
            "{name} leaked POSIX path: {resolved}"
        );
    }

    // 3. Win32 HLE entrypoints (W & A) never leak POSIX PWD and respect SetEnvironmentVariableW.
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let read_env_w = |key: &str| -> Option<String> {
        let k = to_wide_z(key);
        let mut buf = vec![0u16; 512];
        let n = unsafe { hle_get_environment_variable_w(k.as_ptr(), buf.as_mut_ptr(), 512) };
        if n == 0 {
            return None;
        }
        Some(String::from_utf16_lossy(&buf[..n as usize]))
    };
    let read_env_a = |key: &str| -> Option<String> {
        let mut k = key.as_bytes().to_vec();
        k.push(0);
        let mut buf = vec![0u8; 512];
        let n = unsafe { hle_get_environment_variable_a(k.as_ptr(), buf.as_mut_ptr(), 512) };
        if n == 0 {
            return None;
        }
        Some(String::from_utf8_lossy(&buf[..n as usize]).into_owned())
    };

    if let Some(pwd_w) = read_env_w("PWD") {
        assert!(!pwd_w.starts_with('/'), "PWD leaked POSIX path: {pwd_w}");
    }
    if let Some(pwd_a) = read_env_a("PWD") {
        assert!(!pwd_a.starts_with('/'), "PWD leaked POSIX path: {pwd_a}");
    }
    assert_eq!(
        read_env_w("LOCALAPPDATA").as_deref(),
        Some(DEFAULT_GUEST_LOCALAPPDATA)
    );
    let temp_a = read_env_a("TEMP").expect("TEMP should be set");
    assert!(
        temp_a.starts_with("C:\\"),
        "TEMP should be a Windows path, got {temp_a}"
    );

    // Explicit guest override via SetEnvironmentVariableW wins over defaults and host fallback.
    let pwd_k = to_wide_z("PWD");
    let pwd_v = to_wide_z(r"T:\custom\dir");
    assert_eq!(
        unsafe { hle_set_environment_variable_w(pwd_k.as_ptr(), pwd_v.as_ptr()) },
        1
    );
    assert_eq!(read_env_w("PWD").as_deref(), Some(r"T:\custom\dir"));
    assert_eq!(read_env_a("PWD").as_deref(), Some(r"T:\custom\dir"));

    let local_k = to_wide_z("LOCALAPPDATA");
    let local_v = to_wide_z(r"D:\custom\local");
    assert_eq!(
        unsafe { hle_set_environment_variable_w(local_k.as_ptr(), local_v.as_ptr()) },
        1
    );
    assert_eq!(
        read_env_w("LOCALAPPDATA").as_deref(),
        Some(r"D:\custom\local")
    );

    let _ = fs::remove_dir_all(&dir);
}

fn build_file_rename_info_buf(flags_or_replace: u32, root_dir: u64, name: &str) -> Vec<u8> {
    let units: Vec<u16> = name.encode_utf16().collect();
    let name_bytes = units.len() * 2;
    let mut buf = Vec::with_capacity(20 + name_bytes);
    buf.extend_from_slice(&flags_or_replace.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&root_dir.to_le_bytes());
    buf.extend_from_slice(&(name_bytes as u32).to_le_bytes());
    for u in units {
        buf.extend_from_slice(&u.to_le_bytes());
    }
    buf
}

#[test]
fn entry606_set_file_info_rename_and_disposition() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry606_rename_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("sub")).unwrap();
    fs::create_dir_all(dir.join("nonempty_dir")).unwrap();
    fs::write(dir.join("nonempty_dir").join("keep.txt"), b"keep").unwrap();
    fs::create_dir_all(dir.join("empty_dir")).unwrap();
    fs::create_dir_all(dir.join("src_dir")).unwrap();
    fs::write(dir.join("temp.a"), b"archive-bytes").unwrap();
    fs::write(dir.join("existing.a"), b"old-bytes").unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let open_path = |name: &str, access: u32, flags: u32| {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            hle_create_file_w(
                wide.as_ptr(),
                access,
                7,
                ptr::null_mut(),
                3, // OPEN_EXISTING
                flags,
                ptr::null_mut(),
            )
        }
    };

    let h_file = open_path("temp.a", 0xC000_0000, 0x80);
    assert_ne!(h_file, INVALID_HANDLE_VAL);
    let h_root = open_path("sub", 0x8000_0000, FILE_FLAG_BACKUP_SEMANTICS);
    assert_ne!(h_root, INVALID_HANDLE_VAL);

    // Reject collision when ReplaceIfExists = 0.
    let collide = build_file_rename_info_buf(0, 0, "existing.a");
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(
                h_file,
                FILE_INFO_RENAME,
                collide.as_ptr(),
                collide.len() as u32,
            )
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_ALREADY_EXISTS);

    // Reject parent traversal and trailing-space dot escapes.
    for bad in [r"..\escape.a", r".. \escape.a", r"sub\..\..\escape.a"] {
        let bad_buf = build_file_rename_info_buf(1, 0, bad);
        assert_eq!(
            unsafe {
                hle_set_file_information_by_handle(
                    h_file,
                    FILE_INFO_RENAME,
                    bad_buf.as_ptr(),
                    bad_buf.len() as u32,
                )
            },
            0
        );
        assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);
    }

    // Reject short buffer and missing parent.
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(h_file, FILE_INFO_RENAME, collide.as_ptr(), 12)
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
    let missing_parent = build_file_rename_info_buf(1, 0, r"no_such_dir\out.a");
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(
                h_file,
                FILE_INFO_RENAME,
                missing_parent.as_ptr(),
                missing_parent.len() as u32,
            )
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_PATH_NOT_FOUND);

    // Reject overwriting directory with file.
    let over_dir = build_file_rename_info_buf(1, 0, "empty_dir");
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(
                h_file,
                FILE_INFO_RENAME,
                over_dir.as_ptr(),
                over_dir.len() as u32,
            )
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    // Class 3 overwrite succeeds and updates open handle path.
    let replace = build_file_rename_info_buf(1, 0, "existing.a");
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(
                h_file,
                FILE_INFO_RENAME,
                replace.as_ptr(),
                replace.len() as u32,
            )
        },
        1
    );
    assert!(!dir.join("temp.a").exists());
    assert_eq!(fs::read(dir.join("existing.a")).unwrap(), b"archive-bytes");

    // Self-rename is a no-op returning success.
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(
                h_file,
                FILE_INFO_RENAME,
                replace.as_ptr(),
                replace.len() as u32,
            )
        },
        1
    );

    // Class 22 (FileRenameInfoEx) with RootDirectory handle-relative target and Zig flags (0x43).
    let rel_escape = build_file_rename_info_buf(0x43, h_root as usize as u64, r"..\out.a");
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(
                h_file,
                FILE_INFO_RENAME_EX,
                rel_escape.as_ptr(),
                rel_escape.len() as u32,
            )
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    let rel_ok = build_file_rename_info_buf(0x43, h_root as usize as u64, "compiler_rt.lib");
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(
                h_file,
                FILE_INFO_RENAME_EX,
                rel_ok.as_ptr(),
                rel_ok.len() as u32,
            )
        },
        1
    );
    assert!(dir.join("sub").join("compiler_rt.lib").exists());
    assert!(!dir.join("existing.a").exists());

    // Class 22 without REPLACE_IF_EXISTS (0x42) fails on collision.
    fs::write(dir.join("sub").join("taken.lib"), b"taken").unwrap();
    let no_replace = build_file_rename_info_buf(0x42, h_root as usize as u64, "taken.lib");
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(
                h_file,
                FILE_INFO_RENAME_EX,
                no_replace.as_ptr(),
                no_replace.len() as u32,
            )
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_ALREADY_EXISTS);

    // Directory rename over non-empty directory fails with ERROR_DIR_NOT_EMPTY.
    let h_src_dir = open_path("src_dir", 0x8000_0000, FILE_FLAG_BACKUP_SEMANTICS);
    assert_ne!(h_src_dir, INVALID_HANDLE_VAL);
    let over_nonempty = build_file_rename_info_buf(1, 0, "nonempty_dir");
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(
                h_src_dir,
                FILE_INFO_RENAME,
                over_nonempty.as_ptr(),
                over_nonempty.len() as u32,
            )
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_DIR_NOT_EMPTY);

    // FileDispositionInfoEx (21) must only delete when DELETE bit (0x1) is set.
    let posix_only: u32 = 0x2;
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(
                h_file,
                FILE_INFO_DISPOSITION_EX,
                (&posix_only as *const u32).cast::<u8>(),
                4,
            )
        },
        1
    );
    let short_disp: u8 = 1;
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(h_file, FILE_INFO_DISPOSITION_EX, &short_disp, 1)
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
    unsafe {
        assert_eq!(hle_close_handle(h_file), 1);
    }
    assert!(dir.join("sub").join("compiler_rt.lib").exists());

    // Delete via FileDispositionInfoEx with DELETE | POSIX_SEMANTICS (0x3).
    let h_del = open_path(r"sub\compiler_rt.lib", 0xC000_0000, 0x80);
    assert_ne!(h_del, INVALID_HANDLE_VAL);
    let del_flags: u32 = 0x3;
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(
                h_del,
                FILE_INFO_DISPOSITION_EX,
                (&del_flags as *const u32).cast::<u8>(),
                4,
            )
        },
        1
    );
    unsafe {
        assert_eq!(hle_close_handle(h_del), 1);
    }
    assert!(!dir.join("sub").join("compiler_rt.lib").exists());

    // Delete empty directory on close via FileDispositionInfo (4).
    let h_empty = open_path("empty_dir", 0x8000_0000, FILE_FLAG_BACKUP_SEMANTICS);
    assert_ne!(h_empty, INVALID_HANDLE_VAL);
    let del_one: u8 = 1;
    assert_eq!(
        unsafe { hle_set_file_information_by_handle(h_empty, FILE_INFO_DISPOSITION, &del_one, 1) },
        1
    );
    unsafe {
        assert_eq!(hle_close_handle(h_empty), 1);
        assert_eq!(hle_close_handle(h_src_dir), 1);
        assert_eq!(hle_close_handle(h_root), 1);
    }
    assert!(!dir.join("empty_dir").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry606_nt_set_information_file_position_and_rename() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry606_ntpos_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    assert_eq!(
        resolve_linux_hle_target(&env, "ntdll.dll", "NtSetInformationFile"),
        Some(hle_nt_set_information_file as *const () as usize as u64)
    );

    let wide: Vec<u16> = "out.elf".encode_utf16().chain(std::iter::once(0)).collect();
    let h = unsafe {
        hle_create_file_w(
            wide.as_ptr(),
            0xC000_0000,
            7,
            ptr::null_mut(),
            2, // CREATE_ALWAYS
            0x80,
            ptr::null_mut(),
        )
    };
    assert_ne!(h, INVALID_HANDLE_VAL);

    // Write payload at offset 16 (leaving zero gap at offset 0..16, mirroring ELF section writes).
    let mut iosb = [0u64; 2];
    let payload = b"section-bytes";
    let off16: i64 = 16;
    assert_eq!(
        unsafe {
            hle_nt_write_file(
                h,
                ptr::null_mut(),
                ptr::null(),
                ptr::null_mut(),
                &mut iosb,
                payload.as_ptr(),
                payload.len() as u32,
                &off16,
                ptr::null(),
            )
        },
        STATUS_SUCCESS
    );

    // Advance stream cursor via NtSetInformationFile(FilePositionInformation = 14) to 0 and write ELF header.
    let seek_to_64: i64 = 64;
    assert_eq!(
        unsafe {
            hle_nt_set_information_file(
                h,
                &mut iosb,
                (&seek_to_64 as *const i64).cast::<u8>(),
                8,
                NT_FILE_POSITION_INFORMATION,
            )
        },
        STATUS_SUCCESS
    );
    let seek_to_0: i64 = 0;
    assert_eq!(
        unsafe {
            hle_nt_set_information_file(
                h,
                &mut iosb,
                (&seek_to_0 as *const i64).cast::<u8>(),
                8,
                NT_FILE_POSITION_INFORMATION,
            )
        },
        STATUS_SUCCESS
    );
    let elf_hdr = b"\x7FELF\x02\x01\x01\x00";
    assert_eq!(
        unsafe {
            hle_nt_write_file(
                h,
                ptr::null_mut(),
                ptr::null(),
                ptr::null_mut(),
                &mut iosb,
                elf_hdr.as_ptr(),
                elf_hdr.len() as u32,
                ptr::null(),
                ptr::null(),
            )
        },
        STATUS_SUCCESS
    );

    // Reject negative offset and short buffer.
    let neg: i64 = -4;
    assert_eq!(
        unsafe {
            hle_nt_set_information_file(
                h,
                &mut iosb,
                (&neg as *const i64).cast::<u8>(),
                8,
                NT_FILE_POSITION_INFORMATION,
            )
        },
        STATUS_INVALID_PARAMETER_NT
    );
    assert_eq!(
        unsafe {
            hle_nt_set_information_file(
                h,
                &mut iosb,
                (&seek_to_0 as *const i64).cast::<u8>(),
                4,
                NT_FILE_POSITION_INFORMATION,
            )
        },
        STATUS_INFO_LENGTH_MISMATCH_NT
    );

    // Rename via NtSetInformationFile(FileRenameInformationEx = 65) and verify handle path updates.
    let ren = build_file_rename_info_buf(0x43, 0, "hello_linux");
    assert_eq!(
        unsafe {
            hle_nt_set_information_file(
                h,
                &mut iosb,
                ren.as_ptr(),
                ren.len() as u32,
                NT_FILE_RENAME_INFORMATION_EX,
            )
        },
        STATUS_SUCCESS
    );
    unsafe {
        assert_eq!(hle_close_handle(h), 1);
    }
    let data = fs::read(dir.join("hello_linux")).unwrap();
    assert_eq!(&data[0..8], elf_hdr);
    assert_eq!(&data[16..16 + payload.len()], payload);
    assert!(!dir.join("out.elf").exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry612_create_file_already_exists_set_file_time_and_truncate() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry612_filetime_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let open_w = |name: &str, access: u32, disposition: u32| {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            hle_create_file_w(
                wide.as_ptr(),
                access,
                7,
                ptr::null_mut(),
                disposition,
                0x80,
                ptr::null_mut(),
            )
        }
    };

    // Sentinel timestamps must decode to None instead of bogus far-future dates.
    assert_eq!(filetime_100ns_to_system_time(0), None);
    assert_eq!(filetime_100ns_to_system_time(u64::MAX), None);
    assert_eq!(filetime_100ns_to_system_time(u64::MAX - 1), None);

    // OPEN_ALWAYS (4) creating a brand-new file sets LastError = 0.
    set_last_error(99);
    let h_new = open_w("fresh.py", 0xC000_0000, 4);
    assert_ne!(h_new, INVALID_HANDLE_VAL);
    assert_eq!(get_last_error(), 0);
    unsafe {
        assert_eq!(hle_close_handle(h_new), 1);
    }

    // Seed file with longer content and verify OPEN_ALWAYS (4) sets ERROR_ALREADY_EXISTS (183)
    // without truncating yet.
    fs::write(dir.join("fresh.py"), b"0123456789abcdef_stale_tail").unwrap();
    let h_open = open_w("fresh.py", 0xC000_0000, 4);
    assert_ne!(h_open, INVALID_HANDLE_VAL);
    assert_eq!(get_last_error(), ERROR_ALREADY_EXISTS);
    assert_eq!(
        fs::read(dir.join("fresh.py")).unwrap(),
        b"0123456789abcdef_stale_tail"
    );

    // Exact ruff.exe sequence: SetFileTime with u64::MAX and u64::MAX - 1 sentinels
    // must succeed without updating mtime and must preserve ERROR_ALREADY_EXISTS.
    let mtime_before = fs::metadata(dir.join("fresh.py"))
        .unwrap()
        .modified()
        .unwrap();
    for sentinel in [u64::MAX, u64::MAX - 1] {
        assert_eq!(
            unsafe { hle_set_file_time(h_open, ptr::null(), ptr::null(), &sentinel) },
            1
        );
        assert_eq!(get_last_error(), ERROR_ALREADY_EXISTS);
    }
    let mtime_after_sentinel = fs::metadata(dir.join("fresh.py"))
        .unwrap()
        .modified()
        .unwrap();
    assert_eq!(mtime_before, mtime_after_sentinel);

    // Real SetFileTime update must also preserve LastError on success.
    let valid_ft =
        system_time_to_filetime_100ns(Some(UNIX_EPOCH + Duration::from_secs(1_700_000_000)));
    set_last_error(ERROR_ALREADY_EXISTS);
    assert_eq!(
        unsafe { hle_set_file_time(h_open, ptr::null(), ptr::null(), &valid_ft) },
        1
    );
    assert_eq!(get_last_error(), ERROR_ALREADY_EXISTS);
    let mtime_updated = fs::metadata(dir.join("fresh.py"))
        .unwrap()
        .modified()
        .unwrap();
    assert_eq!(
        mtime_updated,
        UNIX_EPOCH + Duration::from_secs(1_700_000_000)
    );

    // Shrink-in-place via FileAllocationInfo (5) to 0 bytes.
    let zero_len: u64 = 0;
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(h_open, 5, zero_len.to_le_bytes().as_ptr(), 8)
        },
        1
    );
    assert_eq!(fs::read(dir.join("fresh.py")).unwrap().len(), 0);
    unsafe {
        assert_eq!(hle_close_handle(h_open), 1);
    }

    // Shrink-in-place via FileEndOfFileInfo (6) to a shorter non-zero length.
    fs::write(dir.join("fresh.py"), b"short_payload_plus_extra_bytes").unwrap();
    let h_eof = open_w("fresh.py", 0xC000_0000, 4);
    assert_ne!(h_eof, INVALID_HANDLE_VAL);
    assert_eq!(get_last_error(), ERROR_ALREADY_EXISTS);
    let shorter_len: u64 = 13;
    assert_eq!(
        unsafe {
            hle_set_file_information_by_handle(h_eof, 6, shorter_len.to_le_bytes().as_ptr(), 8)
        },
        1
    );
    assert_eq!(fs::read(dir.join("fresh.py")).unwrap(), b"short_payload");
    unsafe {
        assert_eq!(hle_close_handle(h_eof), 1);
    }

    // CREATE_ALWAYS (2) on a new file sets LastError = 0; on an existing file it truncates
    // and sets ERROR_ALREADY_EXISTS (183).
    set_last_error(99);
    let h_ca_new = open_w("created.py", 0xC000_0000, 2);
    assert_ne!(h_ca_new, INVALID_HANDLE_VAL);
    assert_eq!(get_last_error(), 0);
    unsafe {
        assert_eq!(hle_close_handle(h_ca_new), 1);
    }

    fs::write(dir.join("created.py"), b"old_longer_content").unwrap();
    let h_ca_existing = open_w("created.py", 0xC000_0000, 2);
    assert_ne!(h_ca_existing, INVALID_HANDLE_VAL);
    assert_eq!(get_last_error(), ERROR_ALREADY_EXISTS);
    assert_eq!(fs::read(dir.join("created.py")).unwrap().len(), 0);
    unsafe {
        assert_eq!(hle_close_handle(h_ca_existing), 1);
    }

    // OPEN_EXISTING (3) on an existing file clears LastError to 0.
    set_last_error(ERROR_ALREADY_EXISTS);
    let h_oe = open_w("created.py", 0x8000_0000, 3);
    assert_ne!(h_oe, INVALID_HANDLE_VAL);
    assert_eq!(get_last_error(), 0);
    unsafe {
        assert_eq!(hle_close_handle(h_oe), 1);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry621_preserve_last_error_across_io_success() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry621_lasterror_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let open_w = |name: &str, access: u32, disposition: u32| {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            hle_create_file_w(
                wide.as_ptr(),
                access,
                7,
                ptr::null_mut(),
                disposition,
                0x80,
                ptr::null_mut(),
            )
        }
    };

    // 1. GetStdHandle / GetFileType / WriteFile(stdout, stderr) / FlushFileBuffers(stdout, stderr)
    //    / WriteConsoleA / WriteConsoleW must preserve ERROR_ACCESS_DENIED (5).
    for std_id in [-11i32, -12i32] {
        set_last_error(ERROR_ACCESS_DENIED);
        let h_std = unsafe { hle_get_std_handle(std_id) };
        assert_ne!(h_std, INVALID_HANDLE_VAL);
        assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);
        assert_ne!(unsafe { hle_get_file_type(h_std) }, 0);
        assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

        let mut written = 99u32;
        assert_eq!(
            unsafe { hle_write_file(h_std, b"".as_ptr(), 0, &mut written, ptr::null_mut()) },
            1
        );
        assert_eq!(written, 0);
        assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

        assert_eq!(unsafe { hle_flush_file_buffers(h_std) }, 1);
        assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

        written = 99;
        assert_eq!(
            unsafe { hle_write_console_a(h_std, b"".as_ptr(), 0, &mut written, ptr::null_mut()) },
            1
        );
        assert_eq!(written, 0);
        assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

        written = 99;
        assert_eq!(
            unsafe { hle_write_console_w(h_std, [].as_ptr(), 0, &mut written, ptr::null_mut()) },
            1
        );
        assert_eq!(written, 0);
        assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);
    }

    // 2. Host file WriteFile / FlushFileBuffers / SetFilePointerEx / SetFilePointer / ReadFile
    //    / ReadFileEx / CloseHandle must preserve ERROR_ACCESS_DENIED, while SetFilePointer with
    //    non-null lpDistanceToMoveHigh clears LastError to 0.
    let h_file = open_w("io_test.txt", 0xC000_0000, 2);
    assert_ne!(h_file, INVALID_HANDLE_VAL);

    let payload = b"entry621-lasterror";
    let mut n = 0u32;
    set_last_error(ERROR_ACCESS_DENIED);
    assert_eq!(
        unsafe {
            hle_write_file(
                h_file,
                payload.as_ptr(),
                payload.len() as u32,
                &mut n,
                ptr::null_mut(),
            )
        },
        1
    );
    assert_eq!(n as usize, payload.len());
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    assert_eq!(unsafe { hle_flush_file_buffers(h_file) }, 1);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    let mut new_pos = -1i64;
    assert_eq!(
        unsafe { hle_set_file_pointer_ex(h_file, 0, &mut new_pos, 0) },
        1
    );
    assert_eq!(new_pos, 0);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    assert_eq!(
        unsafe { hle_set_file_pointer(h_file, 0, ptr::null_mut(), 0) },
        0
    );
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    let mut dist_high = 0i32;
    assert_eq!(
        unsafe { hle_set_file_pointer(h_file, 0, &mut dist_high, 0) },
        0
    );
    assert_eq!(dist_high, 0);
    assert_eq!(get_last_error(), 0);

    let mut read_buf = vec![0u8; payload.len()];
    set_last_error(ERROR_ACCESS_DENIED);
    assert_eq!(
        unsafe {
            hle_read_file(
                h_file,
                read_buf.as_mut_ptr(),
                read_buf.len() as u32,
                &mut n,
                ptr::null_mut(),
            )
        },
        1
    );
    assert_eq!(n as usize, payload.len());
    assert_eq!(&read_buf, payload);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    static EX_CB_ERR: AtomicU32 = AtomicU32::new(u32::MAX);
    static EX_CB_BYTES: AtomicU32 = AtomicU32::new(0);
    unsafe extern "win64" fn completion_cb(err: u32, bytes: u32, _ov: *mut c_void) {
        EX_CB_ERR.store(err, Ordering::Relaxed);
        EX_CB_BYTES.store(bytes, Ordering::Relaxed);
    }
    let mut ov = [0u64; 4];
    let mut read_ex_buf = vec![0u8; payload.len()];
    set_last_error(ERROR_ACCESS_DENIED);
    assert_eq!(
        unsafe {
            hle_read_file_ex(
                h_file,
                read_ex_buf.as_mut_ptr(),
                read_ex_buf.len() as u32,
                ov.as_mut_ptr().cast::<c_void>(),
                completion_cb as *const c_void,
            )
        },
        1
    );
    assert_eq!(EX_CB_ERR.load(Ordering::Relaxed), 0);
    assert_eq!(EX_CB_BYTES.load(Ordering::Relaxed) as usize, payload.len());
    assert_eq!(&read_ex_buf, payload);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    assert_eq!(unsafe { hle_close_handle(h_file) }, 1);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    // 3. Named pipe WriteFile / ReadFile / CloseHandle must preserve ERROR_ACCESS_DENIED.
    let pipe_name: Vec<u16> = format!(r"\\.\pipe\al_entry621_{}", std::process::id())
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let h_srv = unsafe {
        hle_create_named_pipe_w(pipe_name.as_ptr(), 3, 0, 1, 4096, 4096, 0, ptr::null_mut())
    };
    assert_ne!(h_srv, INVALID_HANDLE_VAL);
    let h_cli = unsafe {
        hle_create_file_w(
            pipe_name.as_ptr(),
            0xC000_0000,
            0,
            ptr::null_mut(),
            3,
            0x80,
            ptr::null_mut(),
        )
    };
    assert_ne!(h_cli, INVALID_HANDLE_VAL);

    set_last_error(ERROR_ACCESS_DENIED);
    assert_eq!(
        unsafe { hle_write_file(h_cli, b"pipe".as_ptr(), 4, &mut n, ptr::null_mut(),) },
        1
    );
    assert_eq!(n, 4);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    let mut pipe_buf = [0u8; 4];
    assert_eq!(
        unsafe { hle_read_file(h_srv, pipe_buf.as_mut_ptr(), 4, &mut n, ptr::null_mut()) },
        1
    );
    assert_eq!(n, 4);
    assert_eq!(&pipe_buf, b"pipe");
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    assert_eq!(unsafe { hle_close_handle(h_cli) }, 1);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(unsafe { hle_close_handle(h_srv) }, 1);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    // 4. Anonymous pipe WriteFile / ReadFile / CloseHandle must preserve ERROR_ACCESS_DENIED.
    let (h_rd_u64, h_wr_u64) = gb3_hook_create_pipe_handles().expect("create anon pipe");
    let h_rd = h_rd_u64 as usize as *mut c_void;
    let h_wr = h_wr_u64 as usize as *mut c_void;
    set_last_error(ERROR_ACCESS_DENIED);
    assert_eq!(
        unsafe { hle_write_file(h_wr, b"anon".as_ptr(), 4, &mut n, ptr::null_mut()) },
        1
    );
    assert_eq!(n, 4);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    let mut anon_buf = [0u8; 4];
    assert_eq!(
        unsafe { hle_read_file(h_rd, anon_buf.as_mut_ptr(), 4, &mut n, ptr::null_mut()) },
        1
    );
    assert_eq!(n, 4);
    assert_eq!(&anon_buf, b"anon");
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    assert_eq!(unsafe { hle_close_handle(h_wr) }, 1);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(unsafe { hle_close_handle(h_rd) }, 1);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    // 5. Threading handle CloseHandle must preserve ERROR_ACCESS_DENIED.
    let h_ev = unsafe { hle_create_event_w(ptr::null_mut(), 1, 0, ptr::null()) };
    assert!(!h_ev.is_null());
    set_last_error(ERROR_ACCESS_DENIED);
    assert_eq!(unsafe { hle_close_handle(h_ev) }, 1);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry624_sandboxed_createprocess_validation_and_handle_lifecycle() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::bgfx_wgpu_100::set_runtime_hooks(None);
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry624_cp_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;
    al_hle::win64_os_ext::bgfx_wgpu_100::set_runtime_hooks(Some(&LINUX_BGFX_WGPU_HOOKS));

    // 1. resolve_linux_hle_target routes CreateProcessA/W for kernel32.dll and kernelbase.dll.
    assert_eq!(
        resolve_linux_hle_target(&env, "kernel32.dll", "CreateProcessA"),
        Some(hle_create_process_a as *const () as usize as u64)
    );
    assert_eq!(
        resolve_linux_hle_target(&env, "kernel32.dll", "CreateProcessW"),
        Some(hle_create_process_w as *const () as usize as u64)
    );
    assert_eq!(
        resolve_linux_hle_target(&env, "kernelbase.dll", "CreateProcessA"),
        Some(hle_create_process_a as *const () as usize as u64)
    );
    assert_eq!(
        resolve_linux_hle_target(&env, "kernelbase.dll", "CreateProcessW"),
        Some(hle_create_process_w as *const () as usize as u64)
    );

    // 2. Depth guard boundary checks.
    assert_eq!(check_child_process_depth(0), Ok(1));
    assert_eq!(
        check_child_process_depth(MAX_CHILD_PROCESS_DEPTH - 1),
        Ok(MAX_CHILD_PROCESS_DEPTH)
    );
    assert_eq!(
        check_child_process_depth(MAX_CHILD_PROCESS_DEPTH),
        Err(ERROR_ACCESS_DENIED)
    );
    assert_eq!(check_child_process_depth(99), Err(ERROR_ACCESS_DENIED));

    // 3. Build minimal valid PE32+ (AMD64 + 0x20b) and PE32 (x86 + 0x10b) files in sandbox.
    let make_pe = |machine: u16, opt_magic: u16| -> Vec<u8> {
        let mut buf = vec![0u8; 128];
        buf[0] = b'M';
        buf[1] = b'Z';
        buf[0x3c..0x40].copy_from_slice(&64u32.to_le_bytes());
        buf[64..68].copy_from_slice(b"PE\0\0");
        buf[68..70].copy_from_slice(&machine.to_le_bytes());
        buf[84..86].copy_from_slice(&24u16.to_le_bytes()); // SizeOfOptionalHeader
        buf[88..90].copy_from_slice(&opt_magic.to_le_bytes());
        buf
    };
    let pe64_path = dir.join("child_tool.exe");
    fs::write(&pe64_path, make_pe(0x8664, 0x020b)).unwrap();
    let pe32_path = dir.join("child32.exe");
    fs::write(&pe32_path, make_pe(0x014c, 0x010b)).unwrap();
    let txt_path = dir.join("not_pe.txt");
    fs::write(&txt_path, b"hello world").unwrap();
    let elf_path = dir.join("not_pe.elf");
    fs::write(&elf_path, b"\x7fELF\x02\x01\x01\x00").unwrap();

    // 4. Positive resolution & command-line tokenization.
    let (resolved, args) = resolve_sandboxed_pe64_target(
        &env,
        None,
        Some(r#""T:\child_tool.exe" --flag "hello world" -o=out.bin"#),
    )
    .expect("valid sandboxed PE32+ should resolve");
    assert_eq!(resolved, fs::canonicalize(&pe64_path).unwrap());
    assert_eq!(args, vec!["--flag", "hello world", "-o=out.bin"]);

    // Case-insensitive match inside sandbox.
    let (resolved_ci, args_ci) = resolve_sandboxed_pe64_target(
        &env,
        Some(r"T:\CHILD_TOOL.EXE"),
        Some(r#""T:\CHILD_TOOL.EXE" arg1 "arg two""#),
    )
    .expect("case-insensitive sandboxed PE32+ should resolve");
    assert_eq!(resolved_ci, fs::canonicalize(&pe64_path).unwrap());
    assert_eq!(args_ci, vec!["arg1", "arg two"]);

    // Quoting helper for --guest-args preserves spaces, quotes, and backslashes.
    let formatted = format_al_run_guest_args(&[
        "build-exe".to_owned(),
        r"D:\My Dir\hello.zig".to_owned(),
        "it's \"quoted\"".to_owned(),
        String::new(),
    ]);
    assert!(formatted.contains("'D:\\My Dir\\hello.zig'"));
    assert!(formatted.contains("''"));
    assert!(formatted.contains("'\\''"));

    // 5. Sandbox escape and non-PE32+ rejections (all return ERROR_ACCESS_DENIED = 5).
    for denied_cmd in [
        "/bin/sh -c id",
        r"..\escape.exe",
        r"..\..\Windows\System32\cmd.exe",
        r"\\server\share\tool.exe",
        r"\\?\UNC\server\share\tool.exe",
        "echo STAMP out/gen.stamp",
        r"T:\not_pe.txt",
        r"T:\not_pe.elf",
        r"T:\child32.exe",
        r"T:\missing_tool.exe",
    ] {
        assert_eq!(
            resolve_sandboxed_pe64_target(&env, None, Some(denied_cmd)),
            Err(ERROR_ACCESS_DENIED),
            "expected ERROR_ACCESS_DENIED for `{denied_cmd}`"
        );
    }

    // CreateProcessW / CreateProcessA on denied targets zero PROCESS_INFORMATION and set LastError=5.
    let mut pi = [0xAAu8; PROCESS_INFORMATION_BYTES];
    let mut echo_w = to_wide_z("echo STAMP out/gen.stamp");
    let ok_w = unsafe {
        hle_create_process_w(
            ptr::null(),
            echo_w.as_mut_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            0,
            ptr::null_mut(),
            ptr::null(),
            ptr::null_mut(),
            pi.as_mut_ptr().cast::<c_void>(),
        )
    };
    assert_eq!(ok_w, 0);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);
    assert!(pi.iter().all(|&b| b == 0));

    let mut pi_a = [0xBBu8; PROCESS_INFORMATION_BYTES];
    let mut sh_a = b"/bin/sh -c echo\0".to_vec();
    let ok_a = unsafe {
        hle_create_process_a(
            ptr::null(),
            sh_a.as_mut_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            0,
            ptr::null_mut(),
            ptr::null(),
            ptr::null_mut(),
            pi_a.as_mut_ptr().cast::<c_void>(),
        )
    };
    assert_eq!(ok_a, 0);
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);
    assert!(pi_a.iter().all(|&b| b == 0));

    // 6. Real child handle lifecycle: WaitForSingleObject -> GetExitCodeProcess -> CloseHandle.
    let child = std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg("exit 42")
        .spawn()
        .expect("spawn exit-42 child");
    let h_proc = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let h_thr = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.conpty_children
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h_proc,
            Arc::new(Mutex::new(ConPtyChildState {
                pid: child.id(),
                child: Some(child),
                exit_code: None,
                io_pump: None,
            })),
        );
    env.conpty_child_threads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h_thr);
    assert_eq!(
        unsafe { hle_wait_for_single_object(h_proc as usize as *mut c_void, 5000) },
        0
    );
    let mut exit_code = 0u32;
    assert_eq!(
        unsafe {
            al_hle::win64_os_ext::bgfx_wgpu_100::hle_get_exit_code_process(
                h_proc as usize as *mut c_void,
                &mut exit_code,
            )
        },
        1
    );
    assert_eq!(exit_code, 42);
    assert_eq!(
        unsafe { hle_close_handle(h_thr as usize as *mut c_void) },
        1
    );
    assert_eq!(
        unsafe { hle_close_handle(h_proc as usize as *mut c_void) },
        1
    );
    // Exited handle should be removed from table on CloseHandle.
    assert!(!env
        .conpty_children
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h_proc));

    // 7. WaitForMultipleObjects with child process handle.
    let child2 = std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg("exit 7")
        .spawn()
        .expect("spawn exit-7 child");
    let h_proc2 = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let h_thr2 = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.conpty_children
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h_proc2,
            Arc::new(Mutex::new(ConPtyChildState {
                pid: child2.id(),
                child: Some(child2),
                exit_code: None,
                io_pump: None,
            })),
        );
    env.conpty_child_threads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h_thr2);
    let hs = [h_proc2 as usize as *mut c_void];
    assert_eq!(
        unsafe { hle_wait_for_multiple_objects(1, hs.as_ptr(), 1, 5000) },
        0
    );
    assert_eq!(
        unsafe {
            al_hle::win64_os_ext::bgfx_wgpu_100::hle_get_exit_code_process(
                h_proc2 as usize as *mut c_void,
                &mut exit_code,
            )
        },
        1
    );
    assert_eq!(exit_code, 7);
    assert_eq!(
        unsafe { hle_close_handle(h_proc2 as usize as *mut c_void) },
        1
    );

    // 8. NT anonymous pipe creation idiom used by Zig 0.17.1 stdlib:
    //    NtOpenFile(\Device\Null), NtOpenFile(\Device\NamedPipe\),
    //    NtCreateNamedPipeFile(RootDirectory, NULL), NtOpenFile(server_h, NULL).
    #[repr(C)]
    struct TestUnicodeString {
        length: u16,
        max_length: u16,
        _pad: u32,
        buffer: *const u16,
    }
    #[repr(C)]
    struct TestObjectAttributes {
        length: u32,
        _pad: u32,
        root_directory: *mut c_void,
        object_name: *const TestUnicodeString,
        attributes: u32,
        _pad2: u32,
        sec_desc: *mut c_void,
        sec_qos: *mut c_void,
    }
    let nul_w: Vec<u16> = r"\Device\Null".encode_utf16().collect();
    let nul_us = TestUnicodeString {
        length: (nul_w.len() * 2) as u16,
        max_length: (nul_w.len() * 2) as u16,
        _pad: 0,
        buffer: nul_w.as_ptr(),
    };
    let nul_oa = TestObjectAttributes {
        length: std::mem::size_of::<TestObjectAttributes>() as u32,
        _pad: 0,
        root_directory: ptr::null_mut(),
        object_name: &nul_us,
        attributes: 0,
        _pad2: 0,
        sec_desc: ptr::null_mut(),
        sec_qos: ptr::null_mut(),
    };
    let mut iosb = [0u64; 2];
    let mut h_nul: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            hle_nt_open_file(
                &mut h_nul,
                0x0010_0003,
                (&raw const nul_oa).cast::<c_void>(),
                &mut iosb,
                7,
                0x20,
            )
        },
        STATUS_SUCCESS
    );
    assert!(!h_nul.is_null());
    assert_eq!(unsafe { hle_close_handle(h_nul) }, 1);

    let pipe_dev_w: Vec<u16> = r"\Device\NamedPipe\".encode_utf16().collect();
    let pipe_dev_us = TestUnicodeString {
        length: (pipe_dev_w.len() * 2) as u16,
        max_length: (pipe_dev_w.len() * 2) as u16,
        _pad: 0,
        buffer: pipe_dev_w.as_ptr(),
    };
    let pipe_dev_oa = TestObjectAttributes {
        length: std::mem::size_of::<TestObjectAttributes>() as u32,
        _pad: 0,
        root_directory: ptr::null_mut(),
        object_name: &pipe_dev_us,
        attributes: 0,
        _pad2: 0,
        sec_desc: ptr::null_mut(),
        sec_qos: ptr::null_mut(),
    };
    let mut h_pipe_dev: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            hle_nt_open_file(
                &mut h_pipe_dev,
                0x0010_0000,
                (&raw const pipe_dev_oa).cast::<c_void>(),
                &mut iosb,
                7,
                0x20,
            )
        },
        STATUS_SUCCESS
    );
    let srv_oa = TestObjectAttributes {
        length: std::mem::size_of::<TestObjectAttributes>() as u32,
        _pad: 0,
        root_directory: h_pipe_dev,
        object_name: ptr::null(),
        attributes: 0,
        _pad2: 0,
        sec_desc: ptr::null_mut(),
        sec_qos: ptr::null_mut(),
    };
    let mut h_srv: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            hle_nt_create_named_pipe_file(
                &mut h_srv,
                0x0010_0181, // READ_DATA
                (&raw const srv_oa).cast::<c_void>(),
                &mut iosb,
                3,
                2,
                0,
                0,
                0,
                0,
                1,
                4096,
                0,
                ptr::null(),
            )
        },
        STATUS_SUCCESS
    );
    let cli_oa = TestObjectAttributes {
        length: std::mem::size_of::<TestObjectAttributes>() as u32,
        _pad: 0,
        root_directory: h_srv,
        object_name: ptr::null(),
        attributes: 0,
        _pad2: 0,
        sec_desc: ptr::null_mut(),
        sec_qos: ptr::null_mut(),
    };
    let mut h_cli: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            hle_nt_open_file(
                &mut h_cli,
                0x0010_0182, // WRITE_DATA
                (&raw const cli_oa).cast::<c_void>(),
                &mut iosb,
                3,
                0x20,
            )
        },
        STATUS_SUCCESS
    );
    let mut written = 0u32;
    assert_eq!(
        unsafe { hle_write_file(h_cli, b"zig".as_ptr(), 3, &mut written, ptr::null_mut()) },
        1
    );
    assert_eq!(written, 3);
    let mut buf = [0u8; 3];
    let mut read_n = 0u32;
    assert_eq!(
        unsafe { hle_read_file(h_srv, buf.as_mut_ptr(), 3, &mut read_n, ptr::null_mut()) },
        1
    );
    assert_eq!(read_n, 3);
    assert_eq!(&buf, b"zig");
    assert_eq!(unsafe { hle_close_handle(h_cli) }, 1);
    // Reading closed anonymous pipe via NtReadFile must report STATUS_PIPE_BROKEN (0xC000_014B).
    assert_eq!(
        unsafe {
            hle_nt_read_file(
                h_srv,
                ptr::null_mut(),
                ptr::null(),
                ptr::null_mut(),
                &mut iosb,
                buf.as_mut_ptr(),
                buf.len() as u32,
                ptr::null(),
                ptr::null(),
            )
        },
        0xC000_014Bu32 as i32
    );
    assert_eq!(unsafe { hle_close_handle(h_srv) }, 1);
    assert_eq!(unsafe { hle_close_handle(h_pipe_dev) }, 1);

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[test]
fn entry664_nt_open_file_device_cng_and_ksecdd_csprng_lifecycle() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry664_cng_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;
    al_hle::win64_os_ext::uv_ext::set_runtime_hooks(Some(&LINUX_UV_EXT_HOOKS));
    let _uv_guard = LinuxUvExtHooksGuard;

    #[repr(C)]
    struct TestUnicodeString {
        length: u16,
        max_length: u16,
        _pad: u32,
        buffer: *const u16,
    }
    #[repr(C)]
    struct TestObjectAttributes {
        length: u32,
        _pad: u32,
        root_directory: *mut c_void,
        object_name: *const TestUnicodeString,
        attributes: u32,
        _pad2: u32,
        sec_desc: *mut c_void,
        sec_qos: *mut c_void,
    }

    const IOCTL_KSEC_RNG: u32 = 0x0039_0004;
    const IOCTL_KSEC_RANDOM_FILL_BUFFER: u32 = 0x0039_0008;
    const STATUS_INVALID_HANDLE_NT: i32 = 0xC000_0008u32 as i32;

    for (path, ioctl) in [
        (r"\Device\CNG", IOCTL_KSEC_RANDOM_FILL_BUFFER),
        (r"\device\ksecdd", IOCTL_KSEC_RNG),
        ("/Device/cng", IOCTL_KSEC_RANDOM_FILL_BUFFER),
    ] {
        let path_w: Vec<u16> = path.encode_utf16().collect();
        let us = TestUnicodeString {
            length: (path_w.len() * 2) as u16,
            max_length: (path_w.len() * 2) as u16,
            _pad: 0,
            buffer: path_w.as_ptr(),
        };
        let oa = TestObjectAttributes {
            length: std::mem::size_of::<TestObjectAttributes>() as u32,
            _pad: 0,
            root_directory: ptr::null_mut(),
            object_name: &us,
            attributes: 0,
            _pad2: 0,
            sec_desc: ptr::null_mut(),
            sec_qos: ptr::null_mut(),
        };
        let mut iosb = [0u64; 2];
        let mut h_cng: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_nt_open_file(
                    &mut h_cng,
                    0x0010_0001,
                    (&raw const oa).cast::<c_void>(),
                    &mut iosb,
                    7,
                    0x20,
                )
            },
            STATUS_SUCCESS,
            "NtOpenFile({path}) failed"
        );
        assert!(!h_cng.is_null());
        assert_eq!(iosb[1], 1); // FILE_OPENED

        let mut buf = [0u8; 32];
        let mut ioctl_iosb = [0usize; 2];
        let st = unsafe {
            al_hle::win64_os_ext::uv_ext::hle_nt_device_io_control_file(
                h_cng,
                ptr::null_mut(),
                ptr::null(),
                ptr::null_mut(),
                (&raw mut ioctl_iosb).cast(),
                ioctl,
                ptr::null(),
                0,
                buf.as_mut_ptr().cast::<c_void>(),
                buf.len() as u32,
            )
        };
        assert_eq!(st, STATUS_SUCCESS, "IOCTL failed for {path}");
        assert_eq!(ioctl_iosb[1], buf.len());
        assert!(
            buf.iter().any(|&b| b != 0),
            "CSPRNG buffer remained all zeros for {path}"
        );

        assert_eq!(unsafe { hle_close_handle(h_cng) }, 1);
        let st_after_close = unsafe {
            al_hle::win64_os_ext::uv_ext::hle_nt_device_io_control_file(
                h_cng,
                ptr::null_mut(),
                ptr::null(),
                ptr::null_mut(),
                (&raw mut ioctl_iosb).cast(),
                ioctl,
                ptr::null(),
                0,
                buf.as_mut_ptr().cast::<c_void>(),
                buf.len() as u32,
            )
        };
        assert_eq!(st_after_close, STATUS_INVALID_HANDLE_NT);
    }

    // Also verify NtCreateFile hook routes \Device\CNG cleanly.
    let h_create =
        uv_hook_open_file_handle(r"\Device\CNG", 0x0010_0001, 3).expect("NtCreateFile hook");
    assert_ne!(h_create, 0);
    assert!(uv_hook_is_known_file_handle(h_create));
    assert_eq!(unsafe { hle_close_handle(h_create as *mut c_void) }, 1);
    assert!(!uv_hook_is_known_file_handle(h_create));

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[test]
fn entry631_named_pipe_overlapped_connect_iocp_and_broken_pipe() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry631_pipe_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    // 1. resolve_linux_hle_target routes ConnectNamedPipe to runtime handler.
    assert_eq!(
        resolve_linux_hle_target(&env, "kernel32.dll", "ConnectNamedPipe"),
        Some(hle_connect_named_pipe as *const () as usize as u64)
    );
    assert_eq!(
        resolve_linux_hle_target(&env, "kernelbase.dll", "ConnectNamedPipe"),
        Some(hle_connect_named_pipe as *const () as usize as u64)
    );

    // 2. al_hook_create_named_pipe marks created handle as a server handle.
    let hook_name = format!(r"\\.\pipe\al_entry631_hook_{}", std::process::id());
    let hook_h = al_hook_create_named_pipe(&hook_name).expect("hook pipe created");
    {
        let pipe = env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hook_h)
            .cloned()
            .expect("hook pipe in env");
        assert!(pipe.is_server_handle(hook_h));
    }
    assert_eq!(
        unsafe { hle_close_handle(hook_h as usize as *mut c_void) },
        1
    );

    // 3. Create IOCP + named pipe (Ninja's Subprocess::SetupPipe sequence).
    let ioport =
        unsafe { hle_create_io_completion_port(INVALID_HANDLE_VAL, ptr::null_mut(), 0, 1) };
    assert!(!ioport.is_null());

    let pipe_name = format!("\\\\.\\pipe\\al_entry631_ninja_{}\0", std::process::id());
    let h_srv = unsafe {
        hle_create_named_pipe_a(
            pipe_name.as_ptr(),
            0x0000_0001 | 0x4000_0000, // PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED
            0,
            255,
            0,
            0,
            u32::MAX,
            ptr::null_mut(),
        )
    };
    assert_ne!(h_srv, INVALID_HANDLE_VAL);
    let key_val = 0x1234usize;
    let assoc = unsafe { hle_create_io_completion_port(h_srv, ioport, key_val, 0) };
    assert_eq!(assoc, ioport);

    // Overlapped ConnectNamedPipe before client connects must return ERROR_IO_PENDING (997).
    let mut ov_connect = [0u64; 4];
    set_last_error(0);
    assert_eq!(
        unsafe { hle_connect_named_pipe(h_srv, ov_connect.as_mut_ptr().cast::<c_void>()) },
        0
    );
    assert_eq!(get_last_error(), 997); // ERROR_IO_PENDING
    assert_eq!(ov_connect[0] & 0xFFFF_FFFF, 0x0000_0103); // STATUS_PENDING

    // Opening client handle with GENERIC_WRITE must complete ConnectNamedPipe via IOCP.
    let h_cli = unsafe {
        hle_create_file_a(
            pipe_name.as_ptr(),
            0x4000_0000, // GENERIC_WRITE
            0,
            ptr::null_mut(),
            3, // OPEN_EXISTING
            0,
            ptr::null_mut(),
        )
    };
    assert_ne!(h_cli, INVALID_HANDLE_VAL);

    let mut bytes = 0u32;
    let mut out_key = 0usize;
    let mut out_ov: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            hle_get_queued_completion_status(ioport, &mut bytes, &mut out_key, &mut out_ov, 100)
        },
        1
    );
    assert_eq!(bytes, 0);
    assert_eq!(out_key, key_val);
    assert_eq!(out_ov, ov_connect.as_mut_ptr().cast::<c_void>());
    assert_eq!(ov_connect[0], 0);

    // Calling overlapped ConnectNamedPipe again while connected returns ERROR_PIPE_CONNECTED (535).
    let mut ov_connect2 = [0u64; 4];
    assert_eq!(
        unsafe { hle_connect_named_pipe(h_srv, ov_connect2.as_mut_ptr().cast::<c_void>()) },
        0
    );
    assert_eq!(get_last_error(), 535); // ERROR_PIPE_CONNECTED
    assert_eq!(
        unsafe {
            hle_get_queued_completion_status(ioport, &mut bytes, &mut out_key, &mut out_ov, 100)
        },
        1
    );
    assert_eq!(out_ov, ov_connect2.as_mut_ptr().cast::<c_void>());

    // DuplicateHandle preserves server and writer tracking.
    let mut h_srv_dup: *mut c_void = ptr::null_mut();
    let mut h_cli_dup: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            hle_duplicate_handle(
                ptr::null_mut(),
                h_srv,
                ptr::null_mut(),
                &mut h_srv_dup,
                0,
                0,
                2,
            )
        },
        1
    );
    assert_eq!(
        unsafe {
            hle_duplicate_handle(
                ptr::null_mut(),
                h_cli,
                ptr::null_mut(),
                &mut h_cli_dup,
                0,
                0,
                2,
            )
        },
        1
    );
    {
        let pipe = env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(h_srv as usize as u64))
            .cloned()
            .expect("pipe present");
        assert!(pipe.is_server_handle(h_srv_dup as usize as u64));
        assert!(!pipe.is_client_writers_broken(h_srv as usize as u64));
    }

    // 4. Overlapped ReadFile pending -> completed by client write.
    let mut read_buf = [0u8; 32];
    let mut ov_read = [0u64; 4];
    assert_eq!(
        unsafe {
            hle_read_file(
                h_srv,
                read_buf.as_mut_ptr(),
                read_buf.len() as u32,
                &mut bytes,
                ov_read.as_mut_ptr().cast::<c_void>(),
            )
        },
        0
    );
    assert_eq!(get_last_error(), 997); // ERROR_IO_PENDING

    let mut written = 0u32;
    assert_eq!(
        unsafe {
            hle_write_file(
                h_cli,
                b"ninja-ok".as_ptr(),
                8,
                &mut written,
                ptr::null_mut(),
            )
        },
        1
    );
    assert_eq!(written, 8);
    assert_eq!(
        unsafe {
            hle_get_queued_completion_status(ioport, &mut bytes, &mut out_key, &mut out_ov, 100)
        },
        1
    );
    assert_eq!(bytes, 8);
    assert_eq!(out_ov, ov_read.as_mut_ptr().cast::<c_void>());
    assert_eq!(&read_buf[..8], b"ninja-ok");

    // 5. Pending overlapped ReadFile survives closing original client while duplicate is open.
    let mut ov_eof = [0u64; 4];
    assert_eq!(
        unsafe {
            hle_read_file(
                h_srv,
                read_buf.as_mut_ptr(),
                read_buf.len() as u32,
                &mut bytes,
                ov_eof.as_mut_ptr().cast::<c_void>(),
            )
        },
        0
    );
    assert_eq!(get_last_error(), 997);
    assert_eq!(unsafe { hle_close_handle(h_cli) }, 1);
    assert_eq!(
        unsafe {
            hle_get_queued_completion_status(ioport, &mut bytes, &mut out_key, &mut out_ov, 30)
        },
        0
    );
    assert_eq!(get_last_error(), WAIT_TIMEOUT_ERR);

    // Closing last writer completes pending ReadFile with STATUS_PIPE_BROKEN -> ERROR_BROKEN_PIPE.
    assert_eq!(unsafe { hle_close_handle(h_cli_dup) }, 1);
    assert_eq!(
        unsafe {
            hle_get_queued_completion_status(ioport, &mut bytes, &mut out_key, &mut out_ov, 100)
        },
        1
    );
    assert_eq!(out_ov, ov_eof.as_mut_ptr().cast::<c_void>());
    assert_eq!(ov_eof[0] & 0xFFFF_FFFF, 0xC000_014B);
    let mut ov_bytes = 99u32;
    assert_eq!(
        unsafe {
            hle_get_overlapped_result(
                h_srv,
                ov_eof.as_mut_ptr().cast::<c_void>(),
                &mut ov_bytes,
                0,
            )
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_BROKEN_PIPE);
    assert_eq!(ov_bytes, 0);

    // 6. Immediate ReadFile on broken pipe returns ERROR_BROKEN_PIPE without posting stray IOCP packet.
    let mut ov_after = [0u64; 4];
    assert_eq!(
        unsafe {
            hle_read_file(
                h_srv,
                read_buf.as_mut_ptr(),
                read_buf.len() as u32,
                &mut bytes,
                ov_after.as_mut_ptr().cast::<c_void>(),
            )
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_BROKEN_PIPE);
    assert_eq!(
        unsafe {
            hle_get_queued_completion_status(ioport, &mut bytes, &mut out_key, &mut out_ov, 20)
        },
        0
    );
    assert_eq!(get_last_error(), WAIT_TIMEOUT_ERR);

    // Sync ReadFile also returns ERROR_BROKEN_PIPE.
    assert_eq!(
        unsafe {
            hle_read_file(
                h_srv,
                read_buf.as_mut_ptr(),
                read_buf.len() as u32,
                &mut bytes,
                ptr::null_mut(),
            )
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_BROKEN_PIPE);

    // 7. DisconnectNamedPipe resets connection/writer state for reuse.
    assert_eq!(unsafe { hle_disconnect_named_pipe(h_srv) }, 1);
    let mut ov_reuse = [0u64; 4];
    assert_eq!(
        unsafe { hle_connect_named_pipe(h_srv, ov_reuse.as_mut_ptr().cast::<c_void>()) },
        0
    );
    assert_eq!(get_last_error(), 997);

    assert_eq!(unsafe { hle_close_handle(h_srv_dup) }, 1);
    assert_eq!(unsafe { hle_close_handle(h_srv) }, 1);

    // 8. Re-creating a named pipe with the same name after closing the last server handle
    // must return a fresh unconnected instance (not ERROR_PIPE_CONNECTED).
    let h_srv_new = unsafe {
        hle_create_named_pipe_a(
            pipe_name.as_ptr(),
            0x0000_0001 | 0x4000_0000,
            0,
            255,
            0,
            0,
            u32::MAX,
            ptr::null_mut(),
        )
    };
    assert_ne!(h_srv_new, INVALID_HANDLE_VAL);
    let mut ov_fresh = [0u64; 4];
    assert_eq!(
        unsafe { hle_connect_named_pipe(h_srv_new, ov_fresh.as_mut_ptr().cast::<c_void>()) },
        0
    );
    assert_eq!(get_last_error(), 997); // ERROR_IO_PENDING
    assert_eq!(unsafe { hle_close_handle(h_srv_new) }, 1);
    assert_eq!(unsafe { hle_close_handle(ioport) }, 1);

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[test]
fn entry641_parse_proc_maps_mbi_reports_contiguous_free_regions() {
    let maps = "\
00400000-00410000 r-xp 00000000 08:00 1 /app
7fff40000000-7fff40010000 ---p 00000000 00:00 0
7fff80000000-7fff80100000 rw-p 00000000 00:00 0
ffffffffff600000-ffffffffff601000 --xp 00000000 00:00 0 [vsyscall]
";
    // Free gap between 0x0041_0000 and 0x7fff_4000_0000 reports the full span, not one page.
    let mbi_gap = parse_proc_maps_mbi(maps, 0x0041_0000, GUEST_MAX_USER_ADDR).unwrap();
    assert_eq!(mbi_gap.base_address, 0x0041_0000);
    assert_eq!(mbi_gap.state, MEM_FREE);
    assert_eq!(mbi_gap.protect, PAGE_NOACCESS);
    assert_eq!(mbi_gap.allocation_base, 0);
    assert_eq!(
        mbi_gap.region_size,
        (0x7fff_4000_0000u64 - 0x0041_0000u64) as usize
    );

    // Free gap before a higher mapping starts at page_addr and ends at the mapping start.
    let mbi_mid = parse_proc_maps_mbi(maps, 0x7fff_5000_0000, GUEST_MAX_USER_ADDR).unwrap();
    assert_eq!(mbi_mid.state, MEM_FREE);
    assert_eq!(
        mbi_mid.region_size,
        (0x7fff_8000_0000u64 - 0x7fff_5000_0000u64) as usize
    );

    // Free gap above the last user mapping is capped at GUEST_MAX_USER_ADDR (ignores [vsyscall]).
    let mbi_tail = parse_proc_maps_mbi(maps, 0x7fff_9000_0000, GUEST_MAX_USER_ADDR).unwrap();
    assert_eq!(mbi_tail.state, MEM_FREE);
    assert_eq!(
        mbi_tail.region_size,
        (GUEST_MAX_USER_ADDR - 0x7fff_9000_0000) as usize
    );

    // Reserved (---p) and committed (rw-p) regions remain accurately reported.
    let mbi_res = parse_proc_maps_mbi(maps, 0x7fff_4000_2000, GUEST_MAX_USER_ADDR).unwrap();
    assert_eq!(mbi_res.state, MEM_RESERVE);
    assert_eq!(mbi_res.allocation_base, 0x7fff_4000_0000);
    assert_eq!(mbi_res.region_size, 0xE000);

    let mbi_rw = parse_proc_maps_mbi(maps, 0x7fff_8001_0000, GUEST_MAX_USER_ADDR).unwrap();
    assert_eq!(mbi_rw.state, MEM_COMMIT);
    assert_eq!(mbi_rw.protect, PAGE_READWRITE);
    assert_eq!(mbi_rw.region_size, 0xF_0000);

    // Addresses at or above max_user_addr return None.
    assert!(parse_proc_maps_mbi(maps, GUEST_MAX_USER_ADDR, GUEST_MAX_USER_ADDR).is_none());
}

#[cfg(target_os = "linux")]
#[test]
fn entry641_move_file_with_progress_w_routed_and_replaces_in_place() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir =
        std::env::temp_dir().join(format!("al_entry641_move_progress_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    for dll in ["kernel32.dll", "kernelbase.dll"] {
        let target = resolve_linux_hle_target(&env, dll, "MoveFileWithProgressW");
        assert_eq!(
            target,
            Some(hle_move_file_with_progress_w as *const () as usize as u64)
        );
    }

    let tmp_path = dir.join("bundle.7z.tmp");
    let dst_path = dir.join("bundle.7z");
    fs::write(&tmp_path, b"new-archive-bytes").unwrap();
    fs::write(&dst_path, b"old-archive-bytes").unwrap();

    let src_rel = tmp_path.to_string_lossy().into_owned();
    let dst_rel = dst_path.to_string_lossy().into_owned();
    let src_w: Vec<u16> = src_rel.encode_utf16().chain(std::iter::once(0)).collect();
    let dst_w: Vec<u16> = dst_rel.encode_utf16().chain(std::iter::once(0)).collect();

    // Without MOVEFILE_REPLACE_EXISTING (0x1), colliding destination fails with ERROR_ALREADY_EXISTS.
    assert_eq!(
        unsafe {
            hle_move_file_with_progress_w(
                src_w.as_ptr(),
                dst_w.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                0,
            )
        },
        0
    );
    assert_eq!(get_last_error(), ERROR_ALREADY_EXISTS);
    assert_eq!(fs::read(&dst_path).unwrap(), b"old-archive-bytes");

    // With MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED (0x3), rename replaces in place.
    assert_eq!(
        unsafe {
            hle_move_file_with_progress_w(
                src_w.as_ptr(),
                dst_w.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                MOVEFILE_REPLACE_EXISTING_FLAG | MOVEFILE_COPY_ALLOWED_FLAG,
            )
        },
        1
    );
    assert_eq!(get_last_error(), 0);
    assert!(!tmp_path.exists());
    assert_eq!(fs::read(&dst_path).unwrap(), b"new-archive-bytes");

    // Move onto a deleted destination with flags=0 also succeeds (7z DeleteFileW + MoveFileWithProgressW path).
    fs::write(&tmp_path, b"updated-archive-bytes").unwrap();
    fs::remove_file(&dst_path).unwrap();
    assert_eq!(
        unsafe {
            hle_move_file_with_progress_w(
                src_w.as_ptr(),
                dst_w.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                0,
            )
        },
        1
    );
    assert_eq!(get_last_error(), 0);
    assert!(!tmp_path.exists());
    assert_eq!(fs::read(&dst_path).unwrap(), b"updated-archive-bytes");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn crt_stdin_state_reads_ungetc_eof_interrupted_and_error() {
    struct MockReader {
        chunks: VecDeque<std::io::Result<Vec<u8>>>,
    }
    impl Read for MockReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            match self.chunks.pop_front() {
                Some(Ok(data)) => {
                    let n = data.len().min(buf.len());
                    buf[..n].copy_from_slice(&data[..n]);
                    if n < data.len() {
                        self.chunks.push_front(Ok(data[n..].to_vec()));
                    }
                    Ok(n)
                }
                Some(Err(e)) => Err(e),
                None => Ok(0),
            }
        }
    }

    let state = Mutex::new(CrtStdinState::default());
    let mut reader = MockReader {
        chunks: VecDeque::from([
            Err(std::io::Error::from(std::io::ErrorKind::Interrupted)),
            Ok(b"hello".to_vec()),
            Ok(b"!".to_vec()),
        ]),
    };

    // Reads through Interrupted and returns the first positive chunk without blocking.
    let mut buf = [0u8; 16];
    assert_eq!(read_crt_stdin_from(&state, &mut reader, &mut buf), 5);
    assert_eq!(&buf[..5], b"hello");
    assert!(!state.lock().unwrap().eof);

    // LIFO ungetc bytes are drained before hitting the underlying reader again.
    state.lock().unwrap().unget_buf.extend_from_slice(b"XY");
    let mut small = [0u8; 3];
    assert_eq!(read_crt_stdin_from(&state, &mut reader, &mut small), 3);
    assert_eq!(&small, b"YX!");
    assert!(!state.lock().unwrap().eof);

    // Empty read sets EOF and latches it.
    assert_eq!(read_crt_stdin_from(&state, &mut reader, &mut buf), 0);
    assert!(state.lock().unwrap().eof);
    assert!(!state.lock().unwrap().err);

    // Error sets err flag cleanly.
    let err_state = Mutex::new(CrtStdinState::default());
    let mut err_reader = MockReader {
        chunks: VecDeque::from([Err(std::io::Error::other("boom"))]),
    };
    assert_eq!(
        read_crt_stdin_from(&err_state, &mut err_reader, &mut buf),
        0
    );
    assert!(err_state.lock().unwrap().err);
    assert!(!err_state.lock().unwrap().eof);
}

#[test]
fn register_wait_for_single_object_signals_timeout_and_unregister_ex() {
    use std::sync::atomic::{AtomicU32, AtomicU8};

    struct WaitCtx {
        calls: AtomicU32,
        last_fired: AtomicU8,
    }
    unsafe extern "win64" fn wait_cb(ctx: *mut c_void, timer_or_wait_fired: u8) {
        let state = &*(ctx.cast::<WaitCtx>());
        state
            .last_fired
            .store(timer_or_wait_fired, Ordering::Release);
        state.calls.fetch_add(1, Ordering::AcqRel);
    }

    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let dir = std::env::temp_dir().join(format!("al_entry650_reg_wait_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    for dll in ["kernel32.dll", "kernelbase.dll"] {
        assert_eq!(
            resolve_linux_hle_target(&env, dll, "RegisterWaitForSingleObject"),
            Some(hle_register_wait_for_single_object as *const () as usize as u64)
        );
        assert_eq!(
            resolve_linux_hle_target(&env, dll, "UnregisterWait"),
            Some(hle_unregister_wait as *const () as usize as u64)
        );
        assert_eq!(
            resolve_linux_hle_target(&env, dll, "UnregisterWaitEx"),
            Some(hle_unregister_wait_ex as *const () as usize as u64)
        );
    }

    // Signaled event invokes callback with timer_or_wait_fired = 0 (WT_EXECUTEONLYONCE = 0x8).
    let ev_sig = env.threading.create_event(true, false, &env.recorder);
    let ctx_sig = WaitCtx {
        calls: AtomicU32::new(0),
        last_fired: AtomicU8::new(0xFF),
    };
    let mut wh_sig: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            hle_register_wait_for_single_object(
                &mut wh_sig,
                ev_sig as usize as *mut c_void,
                wait_cb as *const () as *const c_void,
                (&raw const ctx_sig).cast_mut().cast(),
                u32::MAX,
                0x0000_0008,
            )
        },
        1
    );
    assert!(!wh_sig.is_null());
    assert!(env.threading.set_event(ev_sig, &env.recorder));
    let deadline = Instant::now() + Duration::from_secs(2);
    while ctx_sig.calls.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(ctx_sig.calls.load(Ordering::Acquire), 1);
    assert_eq!(ctx_sig.last_fired.load(Ordering::Acquire), 0);
    assert_eq!(
        unsafe { hle_unregister_wait_ex(wh_sig, usize::MAX as *mut c_void) },
        1
    );

    // Unsignaled event with short timeout invokes callback with timer_or_wait_fired = 1.
    let ev_to = env.threading.create_event(true, false, &env.recorder);
    let ctx_to = WaitCtx {
        calls: AtomicU32::new(0),
        last_fired: AtomicU8::new(0xFF),
    };
    let mut wh_to: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            hle_register_wait_for_single_object(
                &mut wh_to,
                ev_to as usize as *mut c_void,
                wait_cb as *const () as *const c_void,
                (&raw const ctx_to).cast_mut().cast(),
                30,
                0x0000_0008,
            )
        },
        1
    );
    let deadline = Instant::now() + Duration::from_secs(2);
    while ctx_to.calls.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(ctx_to.calls.load(Ordering::Acquire), 1);
    assert_eq!(ctx_to.last_fired.load(Ordering::Acquire), 1);
    assert_eq!(unsafe { hle_unregister_wait(wh_to) }, 1);
    assert_eq!(unsafe { hle_unregister_wait(wh_to) }, 0);
    assert_eq!(get_last_error(), ERROR_INVALID_HANDLE);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn kuser_shared_data_is_read_only_and_advances_clocks_monotonically() {
    let guard = map_kuser_shared_data().expect("map KUSER_SHARED_DATA at 0x7FFE0000");
    let ro = 0x7FFE_0000usize as *const u8;

    let perms = crate::linux_abi::proc_maps_perms_for(0x7FFE_0000)
        .expect("read /proc/self/maps")
        .expect("0x7FFE0000 mapped");
    assert!(
        perms.starts_with("r--"),
        "KUSER_SHARED_DATA must be read-only to guest, got {perms}"
    );

    let read_ksystem_time = |offset: usize| -> u64 {
        loop {
            // SAFETY: `0x7FFE0000` is mapped readable for the lifetime of `guard`.
            let h1 = unsafe {
                (*AtomicI32::from_ptr(ro.add(offset + 4).cast_mut().cast())).load(Ordering::Acquire)
            };
            let lo = unsafe {
                (*AtomicU32::from_ptr(ro.add(offset).cast_mut().cast())).load(Ordering::Acquire)
            };
            let h2 = unsafe {
                (*AtomicI32::from_ptr(ro.add(offset + 8).cast_mut().cast())).load(Ordering::Acquire)
            };
            if h1 == h2 {
                return (u64::from(h1 as u32) << 32) | u64::from(lo);
            }
        }
    };

    let int_t0 = read_ksystem_time(0x0008);
    let sys_t0 = read_ksystem_time(0x0014);
    let tick_t0 = read_ksystem_time(0x0320);
    assert!(int_t0 >= 10_000_000);
    assert!(sys_t0 > 116_444_736_000_000_000);
    assert!(tick_t0 >= 64);

    std::thread::sleep(Duration::from_millis(40));

    let int_t1 = read_ksystem_time(0x0008);
    let sys_t1 = read_ksystem_time(0x0014);
    let tick_t1 = read_ksystem_time(0x0320);
    assert!(
        int_t1 > int_t0 + 100_000,
        "InterruptTime did not advance: {int_t0} -> {int_t1}"
    );
    assert!(
        sys_t1 > sys_t0 + 100_000,
        "SystemTime did not advance: {sys_t0} -> {sys_t1}"
    );
    assert!(
        tick_t1 > tick_t0,
        "TickCountQuad did not advance: {tick_t0} -> {tick_t1}"
    );

    drop(guard);
    assert_eq!(
        crate::linux_abi::proc_maps_perms_for(0x7FFE_0000).expect("read /proc/self/maps"),
        None,
        "KUSER_SHARED_DATA should be unmapped on drop"
    );
}

#[test]
fn parse_proc_maps_safe_guest_heap_prot_accepts_anon_and_heap_only() {
    let maps = "\
00400000-00410000 r-xp 00000000 08:02 100 /usr/bin/al-run
55f3a1200000-55f3a1221000 rw-p 00000000 00:00 0                          [heap]
786764000000-786764010000 rw-p 00000000 00:00 0
786764010000-786764014000 r-xp 00000000 00:00 0
786764014000-786764015000 ---p 00000000 00:00 0
786764015000-786764016000 rwxp 00000000 00:00 0
786764016000-786764017000 rw-s 00000000 00:00 0
7ffc12340000-7ffc12361000 rw-p 00000000 00:00 0                          [stack]
7ffc123ff000-7ffc12400000 r-xp 00000000 00:00 0                          [vdso]
";
    // Safe anonymous and [heap] mappings succeed and report old Win32 protection.
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(
            maps,
            0x55f3_a120_0000,
            0x55f3_a120_2000,
            GUEST_MAX_USER_ADDR,
        ),
        Some(PAGE_READWRITE)
    );
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(
            maps,
            0x7867_6400_e000,
            0x7867_6401_2000,
            GUEST_MAX_USER_ADDR,
        ),
        Some(PAGE_READWRITE)
    );
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(
            maps,
            0x7867_6401_0000,
            0x7867_6401_1000,
            GUEST_MAX_USER_ADDR,
        ),
        Some(0x20)
    );
    // Reject file-backed host code, guard pages, pre-existing RWX, shared mappings, stack, vdso,
    // gaps, null page, and KUSER_SHARED_DATA.
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(maps, 0x0040_0000, 0x0040_1000, GUEST_MAX_USER_ADDR),
        None
    );
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(
            maps,
            0x7867_6401_4000,
            0x7867_6401_5000,
            GUEST_MAX_USER_ADDR,
        ),
        None
    );
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(
            maps,
            0x7867_6401_5000,
            0x7867_6401_6000,
            GUEST_MAX_USER_ADDR,
        ),
        None
    );
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(
            maps,
            0x7867_6401_6000,
            0x7867_6401_7000,
            GUEST_MAX_USER_ADDR,
        ),
        None
    );
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(
            maps,
            0x7ffc_1234_0000,
            0x7ffc_1234_1000,
            GUEST_MAX_USER_ADDR,
        ),
        None
    );
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(
            maps,
            0x7ffc_123f_f000,
            0x7ffc_1240_0000,
            GUEST_MAX_USER_ADDR,
        ),
        None
    );
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(maps, 0x0, 0x1000, GUEST_MAX_USER_ADDR),
        None
    );
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(
            "7ffd0000-7fff0000 rw-p 00000000 00:00 0\n",
            0x7FFE_0000,
            0x7FFE_1000,
            GUEST_MAX_USER_ADDR,
        ),
        None
    );
    assert_eq!(
        parse_proc_maps_safe_guest_heap_prot(
            maps,
            0x7867_6400_f000,
            0x7867_6401_5000,
            GUEST_MAX_USER_ADDR,
        ),
        None
    );
}

#[test]
fn overlaps_guest_heap_alloc_matches_interior_and_page_aligned_spans() {
    let shards: Vec<Mutex<BTreeMap<usize, HeapAllocEntry>>> = (0..HEAP_ALLOC_SHARDS)
        .map(|_| Mutex::new(BTreeMap::new()))
        .collect();
    let layout = Layout::from_size_align(128, 16).expect("valid layout");
    let raw = unsafe { alloc(layout) };
    let nn = NonNull::new(raw).expect("alloc non-null");
    let addr = raw as usize;
    let addr_u64 = addr as u64;
    shards[heap_shard_index(addr)]
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            addr,
            HeapAllocEntry {
                ptr: nn,
                layout,
                requested_size: 128,
            },
        );

    let page_start = addr_u64 & !((PAGE_SIZE - 1) as u64);
    let page_end = addr_u64
        .saturating_add(128)
        .next_multiple_of(PAGE_SIZE as u64);

    assert!(overlaps_guest_heap_alloc(&shards, page_start, page_end));
    assert!(overlaps_guest_heap_alloc(&shards, addr_u64, addr_u64 + 16));
    assert!(overlaps_guest_heap_alloc(
        &shards,
        addr_u64 + 64,
        addr_u64 + 128
    ));
    assert!(!overlaps_guest_heap_alloc(&shards, 0x1000, 0x2000));
    assert!(!overlaps_guest_heap_alloc(
        &shards,
        addr_u64 + 128,
        addr_u64 + 256
    ));

    let removed = shards[heap_shard_index(addr)]
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&addr)
        .expect("entry present");
    unsafe { dealloc(removed.ptr.as_ptr(), removed.layout) };
    assert!(!overlaps_guest_heap_alloc(&shards, addr_u64, addr_u64 + 16));
}

#[test]
fn parse_pe64_main_stack_size_honors_and_clamps_reserve() {
    let make_pe = |magic: u16, reserve: u64| {
        let mut buf = vec![0u8; 0x200];
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        buf[0x80..0x84].copy_from_slice(b"PE\0\0");
        let opt = 0x80 + 24;
        buf[opt..opt + 2].copy_from_slice(&magic.to_le_bytes());
        buf[opt + 72..opt + 80].copy_from_slice(&reserve.to_le_bytes());
        buf
    };

    assert_eq!(
        parse_pe64_main_stack_size(&make_pe(0x020b, 4 * 1024 * 1024)),
        4 * 1024 * 1024
    );
    // Clamps small PE reserve up to 2 MiB host minimum.
    assert_eq!(
        parse_pe64_main_stack_size(&make_pe(0x020b, 512 * 1024)),
        2 * 1024 * 1024
    );
    // Clamps huge PE reserve down to 64 MiB safety ceiling.
    assert_eq!(
        parse_pe64_main_stack_size(&make_pe(0x020b, 512 * 1024 * 1024)),
        64 * 1024 * 1024
    );
    // Non-PE32+ or truncated inputs fall back safely to 2 MiB.
    assert_eq!(
        parse_pe64_main_stack_size(&make_pe(0x010b, 8 * 1024 * 1024)),
        2 * 1024 * 1024
    );
    assert_eq!(parse_pe64_main_stack_size(b"bad"), 2 * 1024 * 1024);
}

#[test]
fn teb_deallocation_stack_and_pthread_bounds_match_current_thread() {
    let _teb = GuestTeb::install().expect("install GuestTeb");
    let marker = 0u8;
    let sp = &raw const marker as usize as u64;

    let (low, high) =
        current_pthread_stack_bounds().expect("pthread_getattr_np returns stack bounds");
    assert!(
        low < sp && sp < high,
        "sp=0x{sp:x} not in [0x{low:x}, 0x{high:x})"
    );

    unsafe { ensure_current_teb_deallocation_stack() };
    let teb = unsafe { active_guest_teb_words() }.expect("active TEB words");
    let stack_base = unsafe { *teb.add(1) };
    let stack_limit = unsafe { *teb.add(2) };
    let dealloc_stack = unsafe { *teb.add(TEB_DEALLOCATION_STACK_WORD) };
    assert_eq!(stack_base, high);
    assert_eq!(stack_limit, low);
    assert_eq!(dealloc_stack, low);
    assert!(dealloc_stack > 0 && dealloc_stack < sp && sp < stack_base);
}

#[test]
fn win64_fprintf_and_printf_thunks_preserve_stack_varargs() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }
    let dir = std::env::temp_dir().join(format!("al_w64_fprintf_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let env = build_unit_test_exec_env(&dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let out_host = dir.join("fprintf_out.txt");
    let out_c = std::ffi::CString::new(out_host.to_str().unwrap()).unwrap();

    unsafe {
        // Verify symbol table routes msvcrt/ucrtbase fprintf & printf to the thunks.
        assert_eq!(
            hle_target_addr_for_symbol("msvcrt.dll", "fprintf"),
            Some(al_win64_fprintf_thunk as *const () as usize as u64)
        );
        assert_eq!(
            hle_target_addr_for_symbol("ucrtbase.dll", "fprintf"),
            Some(al_win64_fprintf_thunk as *const () as usize as u64)
        );
        assert_eq!(
            hle_target_addr_for_symbol("msvcrt.dll", "printf"),
            Some(al_win64_printf_thunk as *const () as usize as u64)
        );
        assert_eq!(
            hle_target_addr_for_symbol("ucrtbase.dll", "printf"),
            Some(al_win64_printf_thunk as *const () as usize as u64)
        );

        let stream = hle_crt_fopen(out_c.as_ptr().cast(), c"wb".as_ptr().cast());
        assert!(!stream.is_null());

        type Win64Fprintf0 = unsafe extern "win64" fn(*mut c_void, *const u8) -> i32;
        type Win64Fprintf6 =
            unsafe extern "win64" fn(*mut c_void, *const u8, u64, u64, u64, u64, u64, u64) -> i32;

        let fp0: Win64Fprintf0 = std::mem::transmute(al_win64_fprintf_thunk as *const () as usize);
        let fp6: Win64Fprintf6 = std::mem::transmute(al_win64_fprintf_thunk as *const () as usize);

        let n0 = fp0(stream, c"header\n".as_ptr().cast());
        assert_eq!(n0, 7);

        let n6 = fp6(
            stream,
            c"*** %s v%s %d-bit %s, by %s #%llu ***\n".as_ptr().cast(),
            c"lz4".as_ptr() as usize as u64,
            c"1.11.1".as_ptr() as usize as u64,
            64u64,
            c"multithread".as_ptr() as usize as u64,
            c"Yann Collet".as_ptr() as usize as u64,
            0x1_0000_0005u64,
        );
        let expected =
            "header\n*** lz4 v1.11.1 64-bit multithread, by Yann Collet #4294967301 ***\n";
        assert_eq!(n6 as usize, expected.len() - 7);
        assert_eq!(hle_crt_fclose(stream), 0);

        let content = fs::read_to_string(&out_host).expect("read fprintf output");
        assert_eq!(content, expected);

        // Also smoke-test al_win64_printf_thunk with 5 varargs (2 beyond r9).
        type Win64Printf5 = unsafe extern "win64" fn(*const u8, u64, u64, u64, u64, u64) -> i32;
        let pr5: Win64Printf5 = std::mem::transmute(al_win64_printf_thunk as *const () as usize);
        let pn = pr5(
            c"%s-%d-%x-%s-%llu\n".as_ptr().cast(),
            c"ok".as_ptr() as usize as u64,
            12u64,
            0xabu64,
            c"tail".as_ptr() as usize as u64,
            9_000_000_001u64,
        );
        assert_eq!(pn, "ok-12-ab-tail-9000000001\n".len() as i32);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry676_set_file_attributes_and_posix_rename() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _teb = GuestTeb::install().expect("install GuestTeb");
    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let pid = std::process::id();
    let vfs_dir = std::env::temp_dir().join(format!("al_entry676_vfs_{pid}"));
    let ext_dir = std::env::temp_dir().join(format!("al_entry676_ext_{pid}"));
    let _ = fs::remove_dir_all(&vfs_dir);
    let _ = fs::remove_dir_all(&ext_dir);
    fs::create_dir_all(&vfs_dir).unwrap();
    fs::create_dir_all(&ext_dir).unwrap();
    let vfs_file = vfs_dir.join("mounted.txt");
    let ext_file = ext_dir.join("unmapped.txt");
    let ext_renamed = ext_dir.join("renamed.txt");
    let ext_moved = ext_dir.join("moved.txt");
    fs::write(&vfs_file, b"mounted").unwrap();
    fs::write(&ext_file, b"unmapped").unwrap();

    let env = build_unit_test_exec_env(&vfs_dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let to_wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    let to_cstr = |s: &str| -> Vec<u8> { s.bytes().chain(std::iter::once(0)).collect() };

    let ext_verbatim = format!(r"\\?\{}", ext_file.to_string_lossy().replace('/', "\\"));
    let ext_renamed_verbatim = format!(r"\\?\{}", ext_renamed.to_string_lossy().replace('/', "\\"));
    let ext_moved_verbatim = format!(r"\\?\{}", ext_moved.to_string_lossy().replace('/', "\\"));

    // Verify symbol table routes both SetFileAttributesW and SetFileAttributesA to al-runtime.
    assert_eq!(
        hle_target_addr_for_symbol("kernel32.dll", "SetFileAttributesW"),
        Some(hle_set_file_attributes_w as *const () as usize as u64)
    );
    assert_eq!(
        hle_target_addr_for_symbol("kernel32.dll", "SetFileAttributesA"),
        Some(hle_set_file_attributes_a as *const () as usize as u64)
    );

    unsafe {
        // Mounted Win32 path: toggle readonly on and back off via SetFileAttributesW.
        let w_vfs = to_wide("mounted.txt");
        assert_eq!(hle_set_file_attributes_w(w_vfs.as_ptr(), 0x1), 1);
        assert_eq!(get_last_error(), 0);
        assert!(fs::metadata(&vfs_file).unwrap().permissions().readonly());
        assert_eq!(hle_set_file_attributes_w(w_vfs.as_ptr(), 0x80), 1);
        assert_eq!(get_last_error(), 0);
        assert!(!fs::metadata(&vfs_file).unwrap().permissions().readonly());

        // Unmapped host POSIX path in `\\?\\...` verbatim form (the exact sd.exe cross-dir case).
        let w_ext = to_wide(&ext_verbatim);
        assert_eq!(hle_set_file_attributes_w(w_ext.as_ptr(), 0x1), 1);
        assert_eq!(get_last_error(), 0);
        assert!(fs::metadata(&ext_file).unwrap().permissions().readonly());
        assert_eq!(hle_set_file_attributes_w(w_ext.as_ptr(), 0x80), 1);
        assert_eq!(get_last_error(), 0);
        assert!(!fs::metadata(&ext_file).unwrap().permissions().readonly());

        // ANSI variant also works on unmapped host POSIX paths.
        let a_ext = to_cstr(&ext_file.to_string_lossy());
        assert_eq!(hle_set_file_attributes_a(a_ext.as_ptr(), 0x80), 1);
        assert_eq!(get_last_error(), 0);

        // Missing file returns ERROR_FILE_NOT_FOUND.
        let w_missing = to_wide("does_not_exist.txt");
        assert_eq!(hle_set_file_attributes_w(w_missing.as_ptr(), 0x80), 0);
        assert_eq!(get_last_error(), ERROR_FILE_NOT_FOUND);

        // Traversal, UNC, and unmounted drives must still be rejected with ERROR_ACCESS_DENIED.
        for bad in [
            r"..\..\etc\passwd",
            r"\\server\share\file.txt",
            r"Z:\unmounted\file.txt",
        ] {
            let w_bad = to_wide(bad);
            assert_eq!(hle_set_file_attributes_w(w_bad.as_ptr(), 0x80), 0, "{bad}");
            assert_eq!(get_last_error(), ERROR_ACCESS_DENIED, "{bad}");
        }

        // Empty path and null pointer return ERROR_INVALID_PARAMETER.
        let w_empty = to_wide("   ");
        assert_eq!(hle_set_file_attributes_w(w_empty.as_ptr(), 0x80), 0);
        assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(hle_set_file_attributes_w(ptr::null(), 0x80), 0);
        assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);

        // Unmapped `\\?\\...` cross-dir MoveFileExW replace works end-to-end.
        fs::write(&ext_moved, b"stale").unwrap();
        let w_moved = to_wide(&ext_moved_verbatim);
        assert_eq!(hle_move_file_ex_w(w_ext.as_ptr(), w_moved.as_ptr(), 0x1), 1);
        assert_eq!(get_last_error(), 0);
        assert!(!ext_file.exists());
        assert_eq!(fs::read(&ext_moved).unwrap(), b"unmapped");

        // Unmapped `\\?\\...` SetFileInformationByHandle(FileRenameInfoEx) works end-to-end.
        let h = hle_create_file_w(
            w_moved.as_ptr(),
            0xC000_0000,
            7,
            ptr::null_mut(),
            3,
            0x80,
            ptr::null_mut(),
        );
        assert_ne!(h, INVALID_HANDLE_VAL);
        let ren_buf = build_file_rename_info_buf(0x1, 0, &ext_renamed_verbatim);
        assert_eq!(
            hle_set_file_information_by_handle(
                h,
                FILE_INFO_RENAME_EX,
                ren_buf.as_ptr(),
                ren_buf.len() as u32
            ),
            1
        );
        assert_eq!(get_last_error(), 0);
        assert_eq!(hle_close_handle(h), 1);
        assert!(!ext_moved.exists());
        assert_eq!(fs::read(&ext_renamed).unwrap(), b"unmapped");
    }

    let _ = fs::remove_dir_all(&vfs_dir);
    let _ = fs::remove_dir_all(&ext_dir);
}

#[test]
fn backslash_posix_paths_and_sandboxed_subdir_child_targets() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let ws_dir = std::env::temp_dir().join(format!("al_e680_ws_{stamp}"));
    let bin_dir = ws_dir.join("bin");
    let fix_dir = ws_dir.join("fixtures");
    let tools_dir = fix_dir.join("tools");
    let ext_dir = std::env::temp_dir().join(format!("al_e680_ext_{stamp}"));
    fs::create_dir_all(&bin_dir).unwrap();
    fs::create_dir_all(&tools_dir).unwrap();
    fs::create_dir_all(&ext_dir).unwrap();

    // 1. Pure helper checks.
    assert_eq!(
        normalize_backslash_posix_path(r"\tmp\.yq-inplace-123"),
        Ok("/tmp/.yq-inplace-123".to_owned())
    );
    assert_eq!(
        normalize_backslash_posix_path(r"\mnt\d\proj\out\.yq-inplace-456"),
        Ok("/mnt/d/proj/out/.yq-inplace-456".to_owned())
    );
    assert!(normalize_backslash_posix_path(r"\\server\share\file").is_err());
    assert!(normalize_backslash_posix_path(r"//server/share/file").is_err());
    assert!(normalize_backslash_posix_path(r"relative\file.yaml").is_err());
    assert!(normalize_backslash_posix_path(r"\tmp\..\..\etc\passwd").is_err());

    // 2. Adaptive path resolution with D:\ mounted at ws_dir and T:\ at bin_dir.
    let env = build_unit_test_exec_env(&bin_dir);
    env.vfs.mount_root("D:\\", &ws_dir).unwrap();
    env.vfs.set_guest_cwd("D:\\");
    *env.guest_cwd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = "D:\\".to_owned();

    // Go-converted backslash POSIX path whose parent exists outside D:\.
    let ext_existing = ext_dir.join("sample.yaml");
    fs::write(&ext_existing, b"a: 1\n").unwrap();
    let ext_tmp_bs = ext_dir
        .join(".yq-inplace-999")
        .to_string_lossy()
        .replace('/', "\\");
    let ext_existing_bs = ext_existing.to_string_lossy().replace('/', "\\");
    assert_eq!(
        resolve_linux_path(&env, &ext_existing_bs),
        ext_existing,
        "existing backslash-converted POSIX path must resolve to host POSIX path"
    );
    assert_eq!(
        resolve_linux_path(&env, &ext_tmp_bs),
        ext_dir.join(".yq-inplace-999"),
        "sibling temp backslash-converted POSIX path must resolve via existing host parent"
    );
    assert_eq!(
        guest_full_path_str(&env, &ext_tmp_bs),
        ext_dir.join(".yq-inplace-999").to_string_lossy().as_ref(),
        "GetFullPathName must preserve resolved POSIX path instead of prefixing D:\\"
    );

    // Genuine Win32 rooted path under D:\ stays on D:\ (even if same leaf exists elsewhere).
    let win_local = ws_dir.join("fixtures");
    assert_eq!(
        resolve_linux_path(&env, r"\fixtures\new_file.txt"),
        win_local.join("new_file.txt")
    );

    // Traversal, UNC, and unmounted drives remain strictly rejected.
    for bad in [
        r"\tmp\..\..\etc\passwd",
        r"\\server\share\file",
        "//server/share/file",
        r"\\?\UNC\server\share\file",
        r"Z:\missing\file.yaml",
    ] {
        assert_eq!(
            resolve_linux_path(&env, bad),
            Path::new(INVALID_GUEST_HOST_PATH),
            "expected INVALID_GUEST_HOST_PATH for {bad:?}"
        );
    }

    // 3. Sandboxed PE32+ child resolution across Win32 -C subdir, POSIX -C subdir, and direct POSIX target.
    let make_pe64 = || -> Vec<u8> {
        let mut buf = vec![0u8; 128];
        buf[0] = b'M';
        buf[1] = b'Z';
        buf[0x3c..0x40].copy_from_slice(&64u32.to_le_bytes());
        buf[64..68].copy_from_slice(b"PE\0\0");
        buf[68..70].copy_from_slice(&0x8664u16.to_le_bytes());
        buf[84..86].copy_from_slice(&24u16.to_le_bytes());
        buf[88..90].copy_from_slice(&0x020bu16.to_le_bytes());
        buf
    };
    let tool_pe = tools_dir.join("lua54.exe");
    fs::write(&tool_pe, make_pe64()).unwrap();
    let ext_pe = ext_dir.join("outside.exe");
    fs::write(&ext_pe, make_pe64()).unwrap();
    let symlink_escape = tools_dir.join("escape_link.exe");
    let _ = std::os::unix::fs::symlink(&ext_pe, &symlink_escape);

    // Relative -C fixtures -> guest CWD is D:\fixtures (inside D:\ workspace root).
    set_guest_cwd(&env, "fixtures").expect("set guest cwd to D:\\fixtures");
    let (resolved_rel, rel_args) =
        resolve_sandboxed_pe64_target(&env, None, Some(r"tools\lua54.exe gen.lua"))
            .expect("relative tool inside D:\\fixtures should resolve");
    assert_eq!(resolved_rel, fs::canonicalize(&tool_pe).unwrap());
    assert_eq!(rel_args, vec!["gen.lua"]);
    assert_eq!(
        resolve_sandboxed_child_cwd(&env, None).unwrap(),
        fs::canonicalize(&fix_dir).unwrap()
    );

    // Absolute POSIX -C <ws_dir>/fixtures -> guest CWD is POSIX path inside D:\.
    let fix_posix = fix_dir.to_string_lossy().into_owned();
    set_guest_cwd(&env, &fix_posix).expect("set guest cwd to POSIX fixtures");
    let (resolved_posix_cwd, posix_args) =
        resolve_sandboxed_pe64_target(&env, None, Some(r"tools\lua54.exe gen.lua"))
            .expect("relative tool inside POSIX guest cwd within D:\\ should resolve");
    assert_eq!(resolved_posix_cwd, fs::canonicalize(&tool_pe).unwrap());
    assert_eq!(posix_args, vec!["gen.lua"]);
    assert_eq!(
        resolve_sandboxed_child_cwd(&env, None).unwrap(),
        fs::canonicalize(&fix_dir).unwrap()
    );

    // Direct POSIX target inside D:\ is allowed.
    let tool_posix = tool_pe.to_string_lossy().into_owned();
    let (resolved_direct, _) =
        resolve_sandboxed_pe64_target(&env, None, Some(&format!("\"{tool_posix}\" arg1")))
            .expect("direct POSIX PE32+ target inside D:\\ should resolve");
    assert_eq!(resolved_direct, fs::canonicalize(&tool_pe).unwrap());

    // Outside-root binaries, symlinks escaping root, traversals, and UNC remain denied.
    let ext_posix = ext_pe.to_string_lossy().into_owned();
    let ext_bs = ext_posix.replace('/', "\\");
    let traversal_posix = format!("{fix_posix}/../ext/outside.exe");
    for denied in [
        ext_posix.as_str(),
        ext_bs.as_str(),
        "/bin/sh -c id",
        traversal_posix.as_str(),
        r"..\outside.exe",
        r"tools\escape_link.exe",
        r"\\server\share\tool.exe",
        r"\\?\UNC\server\share\tool.exe",
    ] {
        assert_eq!(
            resolve_sandboxed_pe64_target(&env, None, Some(denied)),
            Err(ERROR_ACCESS_DENIED),
            "expected ERROR_ACCESS_DENIED for {denied:?}"
        );
    }

    let _ = fs::remove_dir_all(&ws_dir);
    let _ = fs::remove_dir_all(&ext_dir);
}

#[test]
fn entry684_extended_peb_env_block_preserves_seeded_appdata_and_overrides() {
    let dir = std::env::temp_dir().join(format!("al_entry684_peb_env_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");

    let parse_env_block = |ptr_u16: *const u16, byte_len: usize| -> Vec<(String, String)> {
        assert!(byte_len >= 4 && byte_len % 2 == 0);
        let units = unsafe { std::slice::from_raw_parts(ptr_u16, byte_len / 2) };
        assert_eq!(units[units.len() - 1], 0);
        assert_eq!(units[units.len() - 2], 0);
        let mut out = Vec::new();
        let mut i = 0;
        while i < units.len() && units[i] != 0 {
            let start = i;
            while i < units.len() && units[i] != 0 {
                i += 1;
            }
            let s = String::from_utf16_lossy(&units[start..i]);
            let (k, v) = s.split_once('=').expect("KEY=VALUE entry");
            out.push((k.to_owned(), v.to_owned()));
            i += 1;
        }
        out
    };

    // Case 1: Empty `env_block_w` still seeds default Windows paths including LOCALAPPDATA/APPDATA.
    let env_empty = build_unit_test_exec_env(&dir);
    let peb = GuestPeb::new(0x1_4000_0000, r"T:\zig.exe", "zig.exe", PROCESS_HEAP_HANDLE);
    let _guard = unsafe { install_extended_peb_params(&peb, &env_empty) };
    let peb_ptr = peb.address() as usize as *const u8;
    let params =
        unsafe { ptr::read_unaligned(peb_ptr.add(0x20).cast::<u64>()) } as usize as *const u8;
    assert!(!params.is_null());
    let env_ptr =
        unsafe { ptr::read_unaligned(params.add(0x80).cast::<u64>()) } as usize as *const u16;
    let env_bytes = unsafe { ptr::read_unaligned(params.add(0x03F0).cast::<u64>()) } as usize;
    let entries = parse_env_block(env_ptr, env_bytes);
    let find = |name: &str| {
        entries
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    };
    assert_eq!(find("LOCALAPPDATA"), Some(DEFAULT_GUEST_LOCALAPPDATA));
    assert_eq!(find("APPDATA"), Some(DEFAULT_GUEST_APPDATA));
    // Bare `build_unit_test_exec_env` inherits `sys_services`'s default `C:\Temp`;
    // `build_extended_peb_env_block` must preserve live `sys_services` values.
    assert_eq!(
        find("TEMP"),
        env_empty
            .sys_services
            .peek_sandbox_env_var("TEMP")
            .as_deref()
    );
    assert_eq!(
        find("TMP"),
        env_empty
            .sys_services
            .peek_sandbox_env_var("TMP")
            .as_deref()
    );
    assert_eq!(find("SystemRoot"), Some(r"C:\Windows"));
    assert_eq!(find("windir"), Some(r"C:\Windows"));

    // Case 2: Populated `env_block_w` is preserved verbatim, with live `sys_services` overrides
    // taking precedence without duplicating keys.
    let mut env_seeded = build_unit_test_exec_env(&dir);
    let mut block_w = Vec::new();
    for pair in [
        ("APPDATA", DEFAULT_GUEST_APPDATA),
        ("LOCALAPPDATA", DEFAULT_GUEST_LOCALAPPDATA),
        ("TEMP", DEFAULT_GUEST_TEMP),
        ("TMP", DEFAULT_GUEST_TEMP),
        ("NUMBER_OF_PROCESSORS", "8"),
        ("PROCESSOR_ARCHITECTURE", "AMD64"),
        ("AL_TEST_SEEDED", "entry684"),
        ("PATH", r"C:\Windows\System32;C:\Windows;T:\"),
    ] {
        block_w.extend(format!("{}={}", pair.0, pair.1).encode_utf16());
        block_w.push(0);
    }
    block_w.push(0);
    {
        let env_mut = Arc::get_mut(&mut env_seeded).expect("unique Arc");
        env_mut.env_block_w = Pin::new(block_w.into_boxed_slice());
        env_mut
            .sys_services
            .set_sandbox_env_var("LOCALAPPDATA", r"D:\custom\local");
        env_mut
            .sys_services
            .set_sandbox_env_var("NUMBER_OF_PROCESSORS", "8");
        env_mut
            .sys_services
            .set_sandbox_env_var("TEMP", DEFAULT_GUEST_TEMP);
        env_mut
            .sys_services
            .set_sandbox_env_var("TMP", DEFAULT_GUEST_TEMP);
        env_mut
            .sys_services
            .set_sandbox_env_var("HOME", DEFAULT_GUEST_USERPROFILE);
    }
    let seeded_units = build_extended_peb_env_block(&env_seeded);
    let seeded_entries = parse_env_block(seeded_units.as_ptr(), seeded_units.len() * 2);
    let count_key = |name: &str| {
        seeded_entries
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case(name))
            .count()
    };
    let find_seeded = |name: &str| {
        seeded_entries
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    };
    assert_eq!(count_key("LOCALAPPDATA"), 1);
    assert_eq!(find_seeded("LOCALAPPDATA"), Some(r"D:\custom\local"));
    assert_eq!(find_seeded("APPDATA"), Some(DEFAULT_GUEST_APPDATA));
    assert_eq!(find_seeded("TEMP"), Some(DEFAULT_GUEST_TEMP));
    assert_eq!(find_seeded("TMP"), Some(DEFAULT_GUEST_TEMP));
    assert_eq!(find_seeded("NUMBER_OF_PROCESSORS"), Some("8"));
    assert_eq!(find_seeded("PROCESSOR_ARCHITECTURE"), Some("AMD64"));
    assert_eq!(find_seeded("AL_TEST_SEEDED"), Some("entry684"));
    assert_eq!(
        find_seeded("PATH"),
        Some(r"C:\Windows\System32;C:\Windows;T:\")
    );
    assert_eq!(find_seeded("HOME"), Some(DEFAULT_GUEST_USERPROFILE));
    for (_, val) in &seeded_entries {
        assert!(!val.starts_with('/'), "PEB env leaked POSIX path: {val}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entry684_create_process_reads_long_cmdlines_and_fails_closed_on_overflow() {
    let mut long_cmd = String::from(r#""T:\zig.exe" clang -cc1 "#);
    for i in 0..160 {
        long_cmd.push_str(&format!(r"-isystem T:\lib\libc\include\dir_{i:03} "));
    }
    assert!(
        long_cmd.len() > 2048 && long_cmd.len() < MAX_CREATE_PROCESS_STR_LEN,
        "test cmdline len={} must exceed legacy 2048-unit read_wstr limit",
        long_cmd.len()
    );

    let wide_cmd = to_wide_z(&long_cmd);
    let parsed_w = unsafe { read_wstr_bounded(wide_cmd.as_ptr(), MAX_CREATE_PROCESS_STR_LEN) };
    assert_eq!(parsed_w.as_deref(), Some(long_cmd.as_str()));

    let mut c_cmd = long_cmd.as_bytes().to_vec();
    c_cmd.push(0);
    let parsed_a = unsafe { read_cstr_bounded(c_cmd.as_ptr(), MAX_CREATE_PROCESS_STR_LEN) };
    assert_eq!(parsed_a.as_deref(), Some(long_cmd.as_str()));

    // Oversized command line (> MAX_CREATE_PROCESS_STR_LEN) fails closed without spawning.
    let mut over_w = vec![b'a' as u16; MAX_CREATE_PROCESS_STR_LEN + 16];
    over_w.push(0);
    assert_eq!(
        unsafe { read_wstr_bounded(over_w.as_ptr(), MAX_CREATE_PROCESS_STR_LEN) },
        None
    );

    let mut proc_info = [0xAAu8; PROCESS_INFORMATION_BYTES];
    let rc = unsafe {
        hle_create_process_w(
            ptr::null(),
            over_w.as_mut_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            0,
            ptr::null_mut(),
            ptr::null(),
            ptr::null_mut(),
            proc_info.as_mut_ptr().cast(),
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(proc_info, [0u8; PROCESS_INFORMATION_BYTES]);
    assert_eq!(unsafe { hle_get_last_error() }, ERROR_ACCESS_DENIED);
}

#[test]
fn entry684_validate_shared_sandbox_c_root_accepts_temp_child_and_rejects_escapes() {
    let valid = std::env::temp_dir().join(format!("al_win_c_entry684_{}", std::process::id()));
    let _ = fs::remove_dir_all(&valid);
    fs::create_dir_all(&valid).expect("mkdir valid");

    let valid_s = valid.to_string_lossy().into_owned();
    assert_eq!(
        validate_shared_sandbox_c_root(&valid_s),
        Some(fs::canonicalize(&valid).unwrap())
    );

    let wrong_prefix = std::env::temp_dir().join(format!("other_entry684_{}", std::process::id()));
    let _ = fs::remove_dir_all(&wrong_prefix);
    fs::create_dir_all(&wrong_prefix).expect("mkdir wrong_prefix");
    let wrong_s = wrong_prefix.to_string_lossy().into_owned();
    assert_eq!(validate_shared_sandbox_c_root(&wrong_s), None);

    assert_eq!(validate_shared_sandbox_c_root(""), None);
    assert_eq!(
        validate_shared_sandbox_c_root("relative/al_win_c_1_0"),
        None
    );
    assert_eq!(validate_shared_sandbox_c_root("/etc"), None);
    assert_eq!(
        validate_shared_sandbox_c_root(&format!("{valid_s}\0bad")),
        None
    );

    let _ = fs::remove_dir_all(&valid);
    let _ = fs::remove_dir_all(&wrong_prefix);
}

#[test]
fn entry688_close_handle_keeps_child_thread_handle_valid_after_process_close() {
    let h_proc = 0x5000_0015u64;
    let h_thr = 0x5000_0016u64;
    let mut children = BTreeMap::new();
    let mut child_threads = BTreeSet::new();
    children.insert(
        h_proc,
        Arc::new(Mutex::new(ConPtyChildState {
            child: None,
            pid: 4242,
            exit_code: Some(0),
            io_pump: None,
        })),
    );
    child_threads.insert(h_thr);

    assert!(close_conpty_child_handle(
        &mut children,
        &mut child_threads,
        h_proc
    ));
    assert!(children.is_empty());
    // Closing hProcess first must leave hThread valid to close once.
    assert!(close_conpty_child_handle(
        &mut children,
        &mut child_threads,
        h_thr
    ));
    // Double-closing either handle must return false.
    assert!(!close_conpty_child_handle(
        &mut children,
        &mut child_threads,
        h_thr
    ));
    assert!(!close_conpty_child_handle(
        &mut children,
        &mut child_threads,
        h_proc
    ));

    // Also verify closing hThread before hProcess works cleanly.
    let h_proc2 = 0x5000_0025u64;
    let h_thr2 = 0x5000_0026u64;
    children.insert(
        h_proc2,
        Arc::new(Mutex::new(ConPtyChildState {
            child: None,
            pid: 4243,
            exit_code: Some(7),
            io_pump: None,
        })),
    );
    child_threads.insert(h_thr2);
    assert!(close_conpty_child_handle(
        &mut children,
        &mut child_threads,
        h_thr2
    ));
    assert!(close_conpty_child_handle(
        &mut children,
        &mut child_threads,
        h_proc2
    ));
    assert!(children.is_empty());
    assert!(child_threads.is_empty());
}

#[test]
fn entry688_fill_child_process_basic_info_writes_exit_status_and_pids() {
    let mut small = [0xAAu8; 47];
    assert!(!fill_child_process_basic_info(&mut small, 0, 123, 456));

    let mut info = [0xFFu8; 48];
    assert!(fill_child_process_basic_info(&mut info, 0, 257070, 257056));
    assert_eq!(i32::from_le_bytes(info[0..4].try_into().unwrap()), 0);
    assert_eq!(u64::from_le_bytes(info[8..16].try_into().unwrap()), 0);
    assert_eq!(u64::from_le_bytes(info[32..40].try_into().unwrap()), 257070);
    assert_eq!(u64::from_le_bytes(info[40..48].try_into().unwrap()), 257056);

    assert!(fill_child_process_basic_info(&mut info, 259, 99, 100));
    assert_eq!(i32::from_le_bytes(info[0..4].try_into().unwrap()), 259);
}

#[test]
fn entry688_split_win32_child_args_handles_over_1024_args_and_fails_closed() {
    let mut cmd = String::from(r#""T:\zig.exe" clang fixtures/mingw_getsp.S"#);
    let mut expected_count = 3usize;
    for i in 0..320 {
        cmd.push_str(&format!(" -Xclang -target-feature -Xclang +f{i}"));
        expected_count += 4;
    }
    assert!(expected_count > 1024 && expected_count < MAX_CREATE_PROCESS_ARGS);
    let parsed = split_win32_child_args(&cmd).expect("parse >1024 args");
    assert_eq!(parsed.len(), expected_count);
    assert_eq!(parsed[0], r"T:\zig.exe");
    assert_eq!(parsed.last().map(String::as_str), Some("+f319"));

    // Quote/backslash escaping matches Win32 CommandLineToArgvW conventions.
    let quoted = split_win32_child_args(r#"app.exe "a b\"c" d\\"#).expect("parse quoted");
    assert_eq!(quoted, vec!["app.exe", r#"a b"c"#, r"d\\"]);

    // Exceeding MAX_CREATE_PROCESS_ARGS or embedding NUL fails closed.
    let too_many = "a ".repeat(MAX_CREATE_PROCESS_ARGS + 1);
    assert_eq!(split_win32_child_args(&too_many), Err(ERROR_ACCESS_DENIED));
    assert_eq!(split_win32_child_args("a\0b"), Err(ERROR_ACCESS_DENIED));
    assert_eq!(
        split_win32_child_args(&"x".repeat(MAX_CREATE_PROCESS_STR_LEN + 1)),
        Err(ERROR_ACCESS_DENIED)
    );
}

#[test]
fn entry698_msvcp140_vbtable_and_locale_id_data_exports_bypass_thunks() {
    const DATA_EXPORTS: &[&str] = &[
        "??_8?$basic_ostream@DU?$char_traits@D@std@@@std@@7B@",
        "?_Id_cnt@id@locale@std@@0HA",
        "?id@?$codecvt@DDU_Mbstatet@@@std@@2V0locale@2@A",
        "?id@?$ctype@D@std@@2V0locale@2@A",
        "?id@?$collate@D@std@@2V0locale@2@A",
        "?id@?$numpunct@D@std@@2V0locale@2@A",
        "?id@?$numpunct@_W@std@@2V0locale@2@A",
        "?cout@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A",
        "?cerr@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A",
        "?cin@std@@3V?$basic_istream@DU?$char_traits@D@std@@@1@A",
        "?_BADOFF@std@@3_JB",
    ];
    for sym in DATA_EXPORTS {
        assert!(
            is_msvcp_data_export("msvcp140.dll", sym),
            "msvcp140.dll!{sym} must be classified as a data export"
        );
        assert!(
            !is_msvcp_data_export("kernel32.dll", sym),
            "non-msvcp140 DLL must not match is_msvcp_data_export for {sym}"
        );
    }
    assert!(is_msvcp_data_export(
        "msvcp140.dll",
        "??_7?$basic_ostream@DU?$char_traits@D@std@@@std@@6B@"
    ));
    assert!(is_msvcp_data_export(
        "msvcp140.dll",
        "?id@?$num_put@DV?$ostreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@2V0locale@2@A"
    ));
    assert!(is_msvcp_data_export(
        "msvcp140.dll",
        "?clog@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A"
    ));
    for func_sym in [
        "??0_Lockit@std@@QEAA@H@Z",
        "?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ",
        "?clear@ios_base@std@@QEAAXH@Z",
        "_Mbrtowc",
        "_Mtx_init_in_situ",
    ] {
        assert!(
            !is_msvcp_data_export("msvcp140.dll", func_sym),
            "function export msvcp140.dll!{func_sym} must not be classified as data"
        );
    }

    let temp_dir =
        std::env::temp_dir().join(format!("al_entry698_msvcp_data_{}", std::process::id()));
    let _ = fs::create_dir_all(&temp_dir);
    let env = build_unit_test_exec_env(&temp_dir);
    let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
    let before_counters = env
        .counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();

    for sym in DATA_EXPORTS {
        let expected = hle_target_addr_for_symbol("msvcp140.dll", sym)
            .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol for {sym}"));
        let (resolved, is_data) =
            resolve_import_address_for_linux(&env, "MSVCP140.dll", sym, &mut arena, false)
                .unwrap_or_else(|e| {
                    panic!("resolve_import_address_for_linux failed for {sym}: {e}")
                });
        assert!(is_data, "msvcp140.dll!{sym} must bind with is_data=true");
        assert_eq!(
            resolved, expected,
            "msvcp140.dll!{sym} must bind raw data pointer without a thunk"
        );
    }

    let after_counters = env
        .counters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();
    assert_eq!(
        before_counters, after_counters,
        "data exports must not allocate counter tail-jump thunks"
    );

    // Dereferencing the resolved basic_ostream vbtable yields MSVC x64 offsets [0, 0x10].
    let (vb_addr, vb_is_data) = resolve_import_address_for_linux(
        &env,
        "msvcp140.dll",
        "??_8?$basic_ostream@DU?$char_traits@D@std@@@std@@7B@",
        &mut arena,
        false,
    )
    .expect("resolve ostream vbtable");
    assert!(vb_is_data);
    let vb_ptr = vb_addr as usize as *const i32;
    let offsets = unsafe {
        [
            ptr::read_unaligned(vb_ptr),
            ptr::read_unaligned(vb_ptr.add(1)),
        ]
    };
    assert_eq!(offsets, [0, 0x10]);

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn entry698_msvc_openmode_mapping_and_rtti_dynamic_cast() {
    assert_eq!(msvc_openmode_to_fopen_mode(0x01), Some("r"));
    assert_eq!(msvc_openmode_to_fopen_mode(0x01 | 0x20), Some("rb"));
    assert_eq!(msvc_openmode_to_fopen_mode(0x02), Some("w"));
    assert_eq!(msvc_openmode_to_fopen_mode(0x02 | 0x10 | 0x20), Some("wb"));
    assert_eq!(msvc_openmode_to_fopen_mode(0x02 | 0x80 | 0x20), Some("wbx"));
    assert_eq!(msvc_openmode_to_fopen_mode(0x02 | 0x08 | 0x20), Some("ab"));
    assert_eq!(msvc_openmode_to_fopen_mode(0x01 | 0x02 | 0x20), Some("r+b"));
    assert_eq!(
        msvc_openmode_to_fopen_mode(0x01 | 0x02 | 0x10 | 0x20),
        Some("w+b")
    );
    assert_eq!(msvc_openmode_to_fopen_mode(0x01 | 0x08 | 0x20), Some("a+b"));
    assert_eq!(msvc_openmode_to_fopen_mode(0), None);

    // Synthetic MSVC x64 rev-1 RTTI layout inside a single contiguous buffer acting as a guest image.
    // Layout offsets:
    //   0x000: vtable[-1] = COL addr, vtable[0] = dummy fn
    //   0x040: CompleteObjectLocator (24 bytes)
    //   0x080: ClassHierarchyDescriptor (16 bytes)
    //   0x0C0: BaseClassArray (2 u32 RVAs)
    //   0x100: BCD[0] (Derived, mdisp=0, pdisp=-1)
    //   0x120: BCD[1] (Base,    mdisp=16, pdisp=-1)
    //   0x160: TypeDescriptor Derived
    //   0x1B0: TypeDescriptor Base
    //   0x200: TypeDescriptor Unrelated
    let mut img = vec![0u8; 0x300];
    let base = img.as_mut_ptr() as usize as u64;
    let ranges = [(base, img.len() as u64)];

    let write_u32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };
    let write_i32 = |buf: &mut [u8], off: usize, val: i32| {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };
    let write_u64 = |buf: &mut [u8], off: usize, val: u64| {
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    };
    let write_td = |buf: &mut [u8], off: usize, name: &[u8]| {
        buf[off + 0x10..off + 0x10 + name.len()].copy_from_slice(name);
    };

    write_u64(&mut img, 0x000, base + 0x040); // vtable[-1] -> COL
    write_u32(&mut img, 0x040, 1); // sig = COL_SIG_REV1
    write_u32(&mut img, 0x044, 0x10); // offset = 0x10 (subobject pointer sits 0x10 into Derived)
    write_u32(&mut img, 0x048, 0); // cdOffset = 0
    write_u32(&mut img, 0x04C, 0x160); // pTypeDescriptor
    write_u32(&mut img, 0x050, 0x080); // pClassDescriptor
    write_u32(&mut img, 0x054, 0x040); // pSelf

    write_u32(&mut img, 0x088, 2); // numBaseClasses
    write_u32(&mut img, 0x08C, 0x0C0); // pBaseClassArray

    write_u32(&mut img, 0x0C0, 0x100); // BCA[0] -> BCD Derived
    write_u32(&mut img, 0x0C4, 0x120); // BCA[1] -> BCD Base

    write_u32(&mut img, 0x100, 0x160); // BCD[0].pTypeDescriptor = Derived
    write_i32(&mut img, 0x108, 0); // mdisp
    write_i32(&mut img, 0x10C, -1); // pdisp
    write_i32(&mut img, 0x110, 0); // vdisp
    write_u32(&mut img, 0x114, 0); // attributes

    write_u32(&mut img, 0x120, 0x1B0); // BCD[1].pTypeDescriptor = Base
    write_i32(&mut img, 0x128, 0x10); // mdisp
    write_i32(&mut img, 0x12C, -1); // pdisp
    write_i32(&mut img, 0x130, 0); // vdisp
    write_u32(&mut img, 0x134, 0); // attributes

    write_td(&mut img, 0x160, b".?AVDerived@@\0");
    write_td(&mut img, 0x1B0, b".?AVBase@@\0");
    write_td(&mut img, 0x200, b".?AVUnrelated@@\0");

    let mut obj = [0u64; 8];
    obj[2] = base + 0x008; // vtable pointer at Base subobject (+0x10)
    let complete = obj.as_ptr() as usize as u64;
    let base_subobj = complete + 0x10;

    unsafe {
        // Downcast Base* -> Derived* adjusts back by COL.offset (0x10).
        assert_eq!(
            msvc_rtti_dynamic_cast_addr(base_subobj, 0, base + 0x1B0, base + 0x160, &ranges),
            complete
        );
        // Upcast Base* -> Base* stays at Base subobject (+0x10).
        assert_eq!(
            msvc_rtti_dynamic_cast_addr(base_subobj, 0, base + 0x1B0, base + 0x1B0, &ranges),
            base_subobj
        );
        // Cast to unrelated type fails cleanly with 0.
        assert_eq!(
            msvc_rtti_dynamic_cast_addr(base_subobj, 0, base + 0x1B0, base + 0x200, &ranges),
            0
        );
        // Null input returns 0 cleanly.
        assert_eq!(
            msvc_rtti_dynamic_cast_addr(0, 0, base + 0x1B0, base + 0x160, &ranges),
            0
        );
    }
}

#[test]
fn entry704_cxx_eh_funcinfo_tryblock_catchable_matching_and_catch_object() {
    use crate::seh_dispatch::SafeGuestMemory;
    use crate::seh_unwind::GuestMemoryMap;

    let img_base: u64 = 0x0000_0001_4000_0000;
    let stack_base: u64 = 0x0000_0000_0020_0000;
    let mut img = vec![0u8; 0x2000];
    let stack = vec![0u8; 0x1000];

    let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let put_i32 = |buf: &mut [u8], off: usize, v: i32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let put_td = |buf: &mut [u8], off: usize, name: &[u8]| {
        buf[off + 16..off + 16 + name.len()].copy_from_slice(name);
    };

    // HandlerData slot at RVA 0x0100 -> FuncInfo at RVA 0x0200.
    put_u32(&mut img, 0x0100, 0x0200);

    // FuncInfo at RVA 0x0200 (magic 0x19930522, maxState=4, 2 try blocks, 4 IP2State entries).
    put_u32(&mut img, 0x0200, cxx_eh::EH_MAGIC_NUMBER3);
    put_i32(&mut img, 0x0204, 4); // max_state
    put_u32(&mut img, 0x0208, 0x0300); // disp_unwind_map
    put_u32(&mut img, 0x020C, 2); // n_try_blocks
    put_u32(&mut img, 0x0210, 0x0340); // disp_try_block_map
    put_u32(&mut img, 0x0214, 4); // n_ip_map_entries
    put_u32(&mut img, 0x0218, 0x0380); // disp_ip_to_state_map
    put_i32(&mut img, 0x021C, 0x48); // disp_unwind_help
    put_u32(&mut img, 0x0220, 0); // disp_es_type_list
    put_i32(&mut img, 0x0224, 1); // eh_flags

    // UnwindMap[0..4] at RVA 0x0300: 3 -> 2 -> 0 -> -1, 1 -> 0.
    put_i32(&mut img, 0x0300, -1);
    put_u32(&mut img, 0x0304, 0x1010);
    put_i32(&mut img, 0x0308, 0);
    put_u32(&mut img, 0x030C, 0x1020);
    put_i32(&mut img, 0x0310, 0);
    put_u32(&mut img, 0x0314, 0x1030);
    put_i32(&mut img, 0x0318, 2);
    put_u32(&mut img, 0x031C, 0x1040);

    // TryBlockMap[0] (inner: tryLow=2, tryHigh=3, catchHigh=3, 2 catches at 0x0400)
    put_i32(&mut img, 0x0340, 2);
    put_i32(&mut img, 0x0344, 3);
    put_i32(&mut img, 0x0348, 3);
    put_i32(&mut img, 0x034C, 2);
    put_u32(&mut img, 0x0350, 0x0400);

    // TryBlockMap[1] (outer: tryLow=0, tryHigh=3, catchHigh=3, 1 catch-all at 0x0440)
    put_i32(&mut img, 0x0354, 0);
    put_i32(&mut img, 0x0358, 3);
    put_i32(&mut img, 0x035C, 3);
    put_i32(&mut img, 0x0360, 1);
    put_u32(&mut img, 0x0364, 0x0440);

    // IPtoStateMap[0..4] at RVA 0x0380
    put_u32(&mut img, 0x0380, 0x0500);
    put_i32(&mut img, 0x0384, -1);
    put_u32(&mut img, 0x0388, 0x0520);
    put_i32(&mut img, 0x038C, 0);
    put_u32(&mut img, 0x0390, 0x0540);
    put_i32(&mut img, 0x0394, 2);
    put_u32(&mut img, 0x0398, 0x0560);
    put_i32(&mut img, 0x039C, 3);

    // Inner Handler[0]: catch (const different_format& e) -> dispCatchObj = 0x80
    put_u32(
        &mut img,
        0x0400,
        cxx_eh::HT_IS_CONST | cxx_eh::HT_IS_REFERENCE,
    );
    put_u32(&mut img, 0x0404, 0x0600); // TD different_format
    put_i32(&mut img, 0x0408, 0x80); // disp_catch_obj
    put_u32(&mut img, 0x040C, 0x1100); // disp_of_handler
    put_u32(&mut img, 0x0410, 0x60); // disp_frame

    // Inner Handler[1]: catch (const std::exception& e) -> dispCatchObj = 0x88
    put_u32(
        &mut img,
        0x0414,
        cxx_eh::HT_IS_CONST | cxx_eh::HT_IS_REFERENCE,
    );
    put_u32(&mut img, 0x0418, 0x0660); // TD std::exception
    put_i32(&mut img, 0x041C, 0x88);
    put_u32(&mut img, 0x0420, 0x1140);
    put_u32(&mut img, 0x0424, 0x60);

    // Outer Handler[0]: catch (...)
    put_u32(&mut img, 0x0440, cxx_eh::HT_IS_STD_DOT_DOT);
    put_u32(&mut img, 0x0444, 0);
    put_i32(&mut img, 0x0448, 0);
    put_u32(&mut img, 0x044C, 0x1180);
    put_u32(&mut img, 0x0450, 0x60);

    // TypeDescriptors at 0x0600, 0x0660, 0x06C0
    put_td(&mut img, 0x0600, b".?AVdifferent_format@ImageInput@@\0");
    put_td(&mut img, 0x0660, b".?AVexception@std@@\0");
    put_td(&mut img, 0x06C0, b".?AVunrelated_error@@\0");

    // ThrowInfo #1 (0x0700): different_format deriving from std::exception (mdisp=0x10)
    put_u32(&mut img, 0x0700, 0); // attributes
    put_u32(&mut img, 0x0704, 0x1200); // pmfn_unwind
    put_u32(&mut img, 0x0708, 0);
    put_u32(&mut img, 0x070C, 0x0720); // CatchableTypeArray

    // CatchableTypeArray #1 at 0x0720: [0x0740, 0x0760]
    put_i32(&mut img, 0x0720, 2);
    put_u32(&mut img, 0x0724, 0x0740);
    put_u32(&mut img, 0x0728, 0x0760);

    // CatchableType[0] at 0x0740: different_format (mdisp=0, pdisp=-1)
    put_u32(&mut img, 0x0740, 0);
    put_u32(&mut img, 0x0744, 0x0600);
    put_i32(&mut img, 0x0748, 0);
    put_i32(&mut img, 0x074C, -1);
    put_i32(&mut img, 0x0750, 0);
    put_i32(&mut img, 0x0754, 0x20);
    put_u32(&mut img, 0x0758, 0x1300); // copy ctor

    // CatchableType[1] at 0x0760: std::exception (mdisp=0x10, pdisp=-1)
    put_u32(&mut img, 0x0760, 0);
    put_u32(&mut img, 0x0764, 0x0660);
    put_i32(&mut img, 0x0768, 0x10);
    put_i32(&mut img, 0x076C, -1);
    put_i32(&mut img, 0x0770, 0);
    put_i32(&mut img, 0x0774, 0x18);
    put_u32(&mut img, 0x0778, 0);

    // ThrowInfo #2 (0x0800): only std::exception (tests base-class handler match)
    put_u32(&mut img, 0x0800, 0);
    put_u32(&mut img, 0x0804, 0);
    put_u32(&mut img, 0x0808, 0);
    put_u32(&mut img, 0x080C, 0x0820);
    put_i32(&mut img, 0x0820, 1);
    put_u32(&mut img, 0x0824, 0x0760);

    // ThrowInfo #3 (0x0840): unrelated_error (falls through inner try to outer catch(...))
    put_u32(&mut img, 0x0840, 0);
    put_u32(&mut img, 0x0844, 0);
    put_u32(&mut img, 0x0848, 0);
    put_u32(&mut img, 0x084C, 0x0860);
    put_i32(&mut img, 0x0860, 1);
    put_u32(&mut img, 0x0864, 0x0880);
    put_u32(&mut img, 0x0880, 0);
    put_u32(&mut img, 0x0884, 0x06C0);
    put_i32(&mut img, 0x0888, 0);
    put_i32(&mut img, 0x088C, -1);
    put_i32(&mut img, 0x0890, 0);
    put_i32(&mut img, 0x0894, 0x08);
    put_u32(&mut img, 0x0898, 0);

    let mut map = GuestMemoryMap::new();
    map.map_region(img_base, img.len());
    assert!(map.write_bytes(img_base, &img));
    map.map_region(stack_base, stack.len());
    assert!(map.write_bytes(stack_base, &stack));
    let mem = SafeGuestMemory::new(map);

    let fi = cxx_eh::parse_func_info(&mem, img_base, img_base + 0x0100).expect("valid FuncInfo");
    assert_eq!(fi.magic_number, cxx_eh::EH_MAGIC_NUMBER3);
    assert_eq!(fi.max_state, 4);
    assert_eq!(fi.n_try_blocks, 2);

    // IP -> state lookup
    assert_eq!(
        cxx_eh::state_from_control_pc(&mem, img_base, &fi, img_base + 0x0510),
        Some(-1)
    );
    assert_eq!(
        cxx_eh::state_from_control_pc(&mem, img_base, &fi, img_base + 0x0550),
        Some(2)
    );
    assert_eq!(
        cxx_eh::state_from_control_pc(&mem, img_base, &fi, img_base + 0x0570),
        Some(3)
    );

    // Unwind action planning from state 3 down to tryLow-1 (= 1) stops at state 0 without unwinding state 0.
    let steps = cxx_eh::plan_unwind_actions(&mem, img_base, &fi, 3, 1);
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0].from_state, 3);
    assert_eq!(steps[0].to_state, 2);
    assert_eq!(steps[0].action_rva, 0x1040);
    assert_eq!(steps[1].from_state, 2);
    assert_eq!(steps[1].to_state, 0);
    assert_eq!(steps[1].action_rva, 0x1030);

    // Exact match: different_format hits inner Handler[0].
    let ti1 = cxx_eh::parse_throw_info(&mem, img_base + 0x0700).expect("ti1");
    let m1 = cxx_eh::find_matching_handler(&mem, img_base, &fi, 3, img_base, &ti1).expect("match1");
    assert_eq!(m1.handler.disp_of_handler, 0x1100);
    assert_eq!(
        cxx_eh::primary_thrown_type_name(&mem, img_base, &ti1).as_deref(),
        Some(".?AVdifferent_format@ImageInput@@")
    );

    // Base-class match: std::exception hits inner Handler[1] with mdisp=0x10 pointer adjustment.
    let ti2 = cxx_eh::parse_throw_info(&mem, img_base + 0x0800).expect("ti2");
    let m2 = cxx_eh::find_matching_handler(&mem, img_base, &fi, 3, img_base, &ti2).expect("match2");
    assert_eq!(m2.handler.disp_of_handler, 0x1140);
    let exc_obj = stack_base + 0x200;
    let establisher = stack_base + 0x400;
    assert!(cxx_eh::build_catch_object(
        &mem,
        establisher,
        &m2.handler,
        m2.catchable.as_ref(),
        exc_obj,
        img_base,
        |_, _, _, _| unreachable!("catch by ref does not invoke copy ctor"),
    ));
    let mut ref_bytes = [0u8; 8];
    assert!(mem.read_bytes(establisher + 0x88, &mut ref_bytes));
    assert_eq!(u64::from_le_bytes(ref_bytes), exc_obj + 0x10);

    // Catch-all match: unrelated_error misses inner try and hits outer catch(...).
    let ti3 = cxx_eh::parse_throw_info(&mem, img_base + 0x0840).expect("ti3");
    let m3 = cxx_eh::find_matching_handler(&mem, img_base, &fi, 3, img_base, &ti3).expect("match3");
    assert_eq!(m3.handler.disp_of_handler, 0x1180);
    assert!(m3.catchable.is_none());

    // State 0 is outside inner try (2..=3) and inside outer try (0..=3) -> hits catch(...).
    let m_outer =
        cxx_eh::find_matching_handler(&mem, img_base, &fi, 0, img_base, &ti1).expect("outer");
    assert_eq!(m_outer.handler.disp_of_handler, 0x1180);

    // Copy-constructor invocation path for catch-by-value.
    let mut copy_ctor_called = None;
    let val_handler = cxx_eh::HandlerType {
        adjectives: 0,
        disp_type: 0x0600,
        disp_catch_obj: 0x90,
        disp_of_handler: 0x1100,
        disp_frame: 0,
    };
    assert!(cxx_eh::build_catch_object(
        &mem,
        establisher,
        &val_handler,
        m1.catchable.as_ref(),
        exc_obj,
        img_base,
        |ctor_va, dst, src, has_vbase| {
            copy_ctor_called = Some((ctor_va, dst, src, has_vbase));
            true
        },
    ));
    assert_eq!(
        copy_ctor_called,
        Some((img_base + 0x1300, establisher + 0x90, exc_obj, false))
    );
}

#[test]
fn entry704_cxx_eh_rejects_malformed_metadata_and_cycles() {
    use crate::seh_dispatch::SafeGuestMemory;
    use crate::seh_unwind::GuestMemoryMap;

    let img_base: u64 = 0x0000_0001_4000_0000;
    let mut img = vec![0u8; 0x1000];
    let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let put_i32 = |buf: &mut [u8], off: usize, v: i32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };

    // Bad magic FuncInfo at 0x0200.
    put_u32(&mut img, 0x0100, 0x0200);
    put_u32(&mut img, 0x0200, 0xDEAD_BEEF);

    // Excessive max_state FuncInfo at 0x0240.
    put_u32(&mut img, 0x0104, 0x0240);
    put_u32(&mut img, 0x0240, cxx_eh::EH_MAGIC_NUMBER3);
    put_i32(&mut img, 0x0244, cxx_eh::MAX_FUNC_STATES + 1);

    // Cyclic UnwindMap FuncInfo at 0x0280 (state 1 -> state 1 self-cycle).
    put_u32(&mut img, 0x0108, 0x0280);
    put_u32(&mut img, 0x0280, cxx_eh::EH_MAGIC_NUMBER3);
    put_i32(&mut img, 0x0284, 2);
    put_u32(&mut img, 0x0288, 0x0300);
    put_i32(&mut img, 0x0308, 1); // UnwindMap[1].to_state = 1 (cycle!)
    put_u32(&mut img, 0x030C, 0x1000);

    // Unterminated TypeDescriptor at 0x0400 (all non-zero bytes until end of region).
    for b in &mut img[0x0410..] {
        *b = b'A';
    }

    let mut map = GuestMemoryMap::new();
    map.map_region(img_base, img.len());
    assert!(map.write_bytes(img_base, &img));
    let mem = SafeGuestMemory::new(map);

    assert!(cxx_eh::parse_func_info(&mem, img_base, img_base + 0x0100).is_none());
    assert!(cxx_eh::parse_func_info(&mem, img_base, img_base + 0x0104).is_none());
    assert!(cxx_eh::parse_func_info(&mem, img_base, img_base + 0xF000).is_none());
    assert!(cxx_eh::read_type_descriptor_name(&mem, img_base, 0x0400).is_none());

    let fi_cycle = cxx_eh::parse_func_info(&mem, img_base, img_base + 0x0108).expect("valid hdr");
    assert!(cxx_eh::plan_unwind_actions(&mem, img_base, &fi_cycle, 1, -1).is_empty());

    // Qualifier and CT_BY_REFERENCE_ONLY mismatch checks.
    let handler_val_nonconst = cxx_eh::HandlerType {
        adjectives: 0,
        disp_type: 0x0500,
        disp_catch_obj: 0,
        disp_of_handler: 0x1000,
        disp_frame: 0,
    };
    let ti_const = cxx_eh::ThrowInfo {
        attributes: cxx_eh::TI_IS_CONST,
        pmfn_unwind: 0,
        p_forward_compat: 0,
        p_catchable_type_array: 0,
    };
    let ct_ref_only = cxx_eh::CatchableType {
        properties: cxx_eh::CT_BY_REFERENCE_ONLY,
        p_type: 0x0500,
        this_displacement: cxx_eh::Pmd {
            mdisp: 0,
            pdisp: -1,
            vdisp: 0,
        },
        size_or_offset: 8,
        copy_function: 0,
    };
    assert!(!cxx_eh::type_matches(
        &mem,
        img_base,
        &handler_val_nonconst,
        img_base,
        &ti_const,
        &ct_ref_only
    ));
}

#[test]
fn entry704_pdata_xdata_virtual_unwind_covers_alloc_push_save_fpreg_and_chain() {
    use crate::seh_unwind::{
        virtual_unwind_step, GuestMemoryMap, UnwindContext, UNW_FLAG_CHAININFO, UWOP_ALLOC_LARGE,
        UWOP_ALLOC_SMALL, UWOP_PUSH_NONVOL, UWOP_SAVE_NONVOL, UWOP_SET_FPREG,
    };
    use al_loader::RuntimeFunction;

    let img_base: u64 = 0x0000_0001_4000_0000;
    let stack_base: u64 = 0x0000_0000_0030_0000;
    let mut img = vec![0u8; 0x2000];
    let mut stack = vec![0u8; 0x2000];

    // Parent UNWIND_INFO at RVA 0x0400: 4 code slots:
    //   SAVE_NONVOL RSI (reg 6) at offset 2*8=0x10 (2 slots),
    //   ALLOC_SMALL (4+1)*8=0x28 (1 slot),
    //   PUSH_NONVOL RBX (reg 3) (1 slot).
    let parent_info: [u8; 12] = [
        1,                           // version=1, flags=0
        12,                          // size_of_prolog
        4,                           // count_of_codes
        0,                           // frame_register=0, frame_offset=0
        10,                          // code_offset
        UWOP_SAVE_NONVOL | (6 << 4), // RSI
        2,                           // slot offset lo = 2 (0x10)
        0,                           // slot offset hi
        6,                           // code_offset
        UWOP_ALLOC_SMALL | (4 << 4), // 0x28 bytes
        2,                           // code_offset
        UWOP_PUSH_NONVOL | (3 << 4), // RBX
    ];
    img[0x0400..0x0400 + parent_info.len()].copy_from_slice(&parent_info);

    // Chained child UNWIND_INFO at RVA 0x0500: 3 code slots (padded to 4):
    //   SET_FPREG (RBP=5, frame_offset=1 -> RBP=RSP+0x10) (1 slot),
    //   ALLOC_LARGE 0x20*8=0x100 (2 slots),
    //   + 1 padding slot,
    //   + chained RUNTIME_FUNCTION (0x1000..0x1100, unwind 0x0400).
    let mut child_info = vec![
        1 | (UNW_FLAG_CHAININFO << 3), // version=1, flags=CHAININFO
        16,                            // size_of_prolog
        3,                             // count_of_codes
        5 | (1 << 4),                  // frame_register=RBP(5), frame_offset=1
        14,                            // code_offset
        UWOP_SET_FPREG,                // op=SET_FPREG, info=0
        8,                             // code_offset
        UWOP_ALLOC_LARGE,              // op=ALLOC_LARGE, info=0 (scaled by 8)
        0x20,                          // size/8 lo = 0x20 (0x100 bytes)
        0x00,                          // size/8 hi
        0x00,                          // padding slot to even count
        0x00,
    ];
    child_info.extend_from_slice(&0x1000u32.to_le_bytes());
    child_info.extend_from_slice(&0x1100u32.to_le_bytes());
    child_info.extend_from_slice(&0x0400u32.to_le_bytes());
    img[0x0500..0x0500 + child_info.len()].copy_from_slice(&child_info);

    let put_u64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    // UWOP_SAVE_NONVOL reads relative to the frame's current RSP / establisher base (`stack_base + 0x200`
    // in parent after child unwind? No, `seh_unwind` resolves SAVE_NONVOL relative to `frame_base` = `0x100`).
    put_u64(&mut stack, 0x110, 0xDEAD_1111_0000_0001);
    put_u64(&mut stack, 0x228, 0xBEEF_2222_0000_0002);
    put_u64(&mut stack, 0x230, img_base + 0x1900);

    let mut map = GuestMemoryMap::new();
    map.map_region(img_base, img.len());
    assert!(map.write_bytes(img_base, &img));
    map.map_region(stack_base, stack.len());
    assert!(map.write_bytes(stack_base, &stack));

    let mut ctx = UnwindContext {
        rip: img_base + 0x1240,
        rsp: stack_base + 0x0E0, // intentionally lower than RBP - 0x10 to test SET_FPREG recovery
        rbp: stack_base + 0x110,
        ..Default::default()
    };
    let rf = RuntimeFunction {
        begin_rva: 0x1200,
        end_rva: 0x1280,
        unwind_info_rva: 0x0500,
    };
    let step = virtual_unwind_step(&map, img_base, rf, &mut ctx).expect("chained unwind step");
    assert_eq!(step.establisher_frame, stack_base + 0x100);
    assert_eq!(ctx.rsi, 0xDEAD_1111_0000_0001);
    assert_eq!(ctx.rbx, 0xBEEF_2222_0000_0002);
    assert_eq!(ctx.rip, img_base + 0x1900);
    assert_eq!(ctx.rsp, stack_base + 0x238);
}

#[test]
fn entry717_io_err_to_win32_for_path_distinguishes_file_vs_path_not_found() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("al_entry717_err_{stamp}"));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let not_found = std::io::Error::new(std::io::ErrorKind::NotFound, "missing");
    let existing_parent_child = root.join("missing_leaf.txt");
    let missing_parent_child = root.join("no_such_dir").join("nested").join("leaf.txt");

    assert_eq!(
        io_err_to_win32_for_path(&not_found, &existing_parent_child),
        ERROR_FILE_NOT_FOUND
    );
    assert_eq!(
        io_err_to_win32_for_path(&not_found, &missing_parent_child),
        ERROR_PATH_NOT_FOUND
    );
    assert_eq!(
        io_err_to_win32_for_path(&not_found, Path::new("bare_relative_missing.txt")),
        ERROR_FILE_NOT_FOUND
    );

    let denied = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
    assert_eq!(
        io_err_to_win32_for_path(&denied, &missing_parent_child),
        ERROR_ACCESS_DENIED
    );
    let exists = std::io::Error::new(std::io::ErrorKind::AlreadyExists, "exists");
    assert_eq!(
        io_err_to_win32_for_path(&exists, &existing_parent_child),
        ERROR_ALREADY_EXISTS
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn entry717_win32_file_apis_report_error_path_not_found_and_drive_root_find_first() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let vfs_dir = std::env::temp_dir().join(format!("al_entry717_vfs_{stamp}"));
    let _ = fs::remove_dir_all(&vfs_dir);
    fs::create_dir_all(&vfs_dir).unwrap();

    let env = build_unit_test_exec_env(&vfs_dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;

    let to_wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };

    unsafe {
        // CreateFileW (CREATE_NEW) in a missing nested subdirectory returns ERROR_PATH_NOT_FOUND (3).
        let w_nested = to_wide(r"\\?\T:\fixtures\cmake\sample.json");
        let h_nested = hle_create_file_w(
            w_nested.as_ptr(),
            0x4000_0000,
            0,
            ptr::null_mut(),
            1, // CREATE_NEW
            0x80,
            ptr::null_mut(),
        );
        assert_eq!(h_nested, INVALID_HANDLE_VAL);
        assert_eq!(get_last_error(), ERROR_PATH_NOT_FOUND);

        // CreateFileW (OPEN_EXISTING) for missing leaf in existing root returns ERROR_FILE_NOT_FOUND (2).
        let w_missing_leaf = to_wide(r"\\?\T:\only_leaf_missing.txt");
        let h_leaf = hle_create_file_w(
            w_missing_leaf.as_ptr(),
            0x8000_0000,
            7,
            ptr::null_mut(),
            3, // OPEN_EXISTING
            0x80,
            ptr::null_mut(),
        );
        assert_eq!(h_leaf, INVALID_HANDLE_VAL);
        assert_eq!(get_last_error(), ERROR_FILE_NOT_FOUND);

        // GetFileAttributesW / GetFileAttributesExW / DeleteFileW / CreateDirectoryW distinguish 2 vs 3.
        assert_eq!(hle_get_file_attributes_w(w_nested.as_ptr()), u32::MAX);
        assert_eq!(get_last_error(), ERROR_PATH_NOT_FOUND);
        assert_eq!(hle_get_file_attributes_w(w_missing_leaf.as_ptr()), u32::MAX);
        assert_eq!(get_last_error(), ERROR_FILE_NOT_FOUND);

        let mut attrs_ex = [0u8; 36];
        assert_eq!(
            hle_get_file_attributes_ex_w(w_nested.as_ptr(), 0, attrs_ex.as_mut_ptr()),
            0
        );
        assert_eq!(get_last_error(), ERROR_PATH_NOT_FOUND);
        assert_eq!(
            hle_get_file_attributes_ex_w(w_missing_leaf.as_ptr(), 0, attrs_ex.as_mut_ptr()),
            0
        );
        assert_eq!(get_last_error(), ERROR_FILE_NOT_FOUND);

        assert_eq!(hle_delete_file_w(w_nested.as_ptr()), 0);
        assert_eq!(get_last_error(), ERROR_PATH_NOT_FOUND);
        assert_eq!(hle_delete_file_w(w_missing_leaf.as_ptr()), 0);
        assert_eq!(get_last_error(), ERROR_FILE_NOT_FOUND);

        let w_missing_dir = to_wide(r"\\?\T:\fixtures\cmake");
        assert_eq!(
            hle_create_directory_w(w_missing_dir.as_ptr(), ptr::null_mut()),
            0
        );
        assert_eq!(get_last_error(), ERROR_PATH_NOT_FOUND);

        // FindFirstFileW: missing parent -> ERROR_PATH_NOT_FOUND (3), missing leaf -> ERROR_FILE_NOT_FOUND (2),
        // and bare drive root `\\?\T:` -> succeeds with FILE_ATTRIBUTE_DIRECTORY (used by libarchive create_dir).
        let mut find_data = [0u8; 592];
        let w_find_missing_parent = to_wide(r"\\?\T:\fixtures\cmake\*");
        assert_eq!(
            hle_find_first_file_w(w_find_missing_parent.as_ptr(), find_data.as_mut_ptr()),
            INVALID_HANDLE_VAL
        );
        assert_eq!(get_last_error(), ERROR_PATH_NOT_FOUND);

        let w_find_missing_leaf = to_wide(r"\\?\T:\fixtures");
        assert_eq!(
            hle_find_first_file_w(w_find_missing_leaf.as_ptr(), find_data.as_mut_ptr()),
            INVALID_HANDLE_VAL
        );
        assert_eq!(get_last_error(), ERROR_FILE_NOT_FOUND);

        let w_find_drive = to_wide(r"\\?\T:");
        let h_find_drive = hle_find_first_file_w(w_find_drive.as_ptr(), find_data.as_mut_ptr());
        assert_ne!(h_find_drive, INVALID_HANDLE_VAL);
        let attrs = u32::from_le_bytes(find_data[0..4].try_into().unwrap());
        assert_ne!(attrs & FILE_ATTRIBUTE_DIRECTORY, 0);
        assert_eq!(hle_find_close(h_find_drive), 1);
    }

    let _ = fs::remove_dir_all(&vfs_dir);
}

#[test]
fn entry717_begin_paint_populates_rc_paint_and_set_window_pos_updates_dialog_controls() {
    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    struct ActiveEnvGuard;
    impl Drop for ActiveEnvGuard {
        fn drop(&mut self) {
            linux_dialogs()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
            al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
            *ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let vfs_dir = std::env::temp_dir().join(format!("al_entry717_gui_{stamp}"));
    let _ = fs::remove_dir_all(&vfs_dir);
    fs::create_dir_all(&vfs_dir).unwrap();

    let env = build_unit_test_exec_env(&vfs_dir);
    *ACTIVE_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
    let _active_guard = ActiveEnvGuard;
    let _guest_guard = GuestThreadGuard::enter(&env.input_runtime, true);

    let hwnd = env
        .windows
        .create_window_for_class(
            true,
            true,
            CreateWindowDesc {
                ex_style: 0,
                class_name: "PuTTY".to_owned(),
                title: "PuTTY".to_owned(),
                style: 0x10CF_0000,
                x: 0,
                y: 0,
                width: 642,
                height: 386,
            },
            &env.recorder,
        )
        .unwrap();

    al_hle::win64_os_ext::default_os_ext()
        .godot_user32_final_n_z
        .attach_windows(Arc::clone(&env.windows));

    // BeginPaint must populate PAINTSTRUCT.fErase and PAINTSTRUCT.rcPaint with the window client rect.
    let mut ps = [0u8; 72];
    unsafe {
        let hdc = hle_begin_paint(hwnd as usize as *mut c_void, ps.as_mut_ptr());
        assert!(!hdc.is_null());
        let ps_hdc = ptr::read_unaligned(ps.as_ptr().cast::<usize>());
        let f_erase = ptr::read_unaligned(ps.as_ptr().add(8).cast::<i32>());
        let rc_left = ptr::read_unaligned(ps.as_ptr().add(12).cast::<i32>());
        let rc_top = ptr::read_unaligned(ps.as_ptr().add(16).cast::<i32>());
        let rc_right = ptr::read_unaligned(ps.as_ptr().add(20).cast::<i32>());
        let rc_bottom = ptr::read_unaligned(ps.as_ptr().add(24).cast::<i32>());
        assert_eq!(ps_hdc, hdc as usize);
        assert_eq!(f_erase, 1);
        assert_eq!((rc_left, rc_top, rc_right, rc_bottom), (0, 0, 642, 386));
        assert_eq!(hle_end_paint(hwnd as usize as *mut c_void, ps.as_ptr()), 1);
    }

    // SetWindowPos must propagate dynamic control repositioning and dialog resize into linux_dialogs().
    let dlg_hwnd = 0x1000_7717u64;
    let ctrl_hwnd = 0x1000_7718u64;
    linux_dialogs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            dlg_hwnd,
            LinuxDialogRecord {
                title: "PuTTY Configuration".to_owned(),
                width: 525,
                height: 441,
                hdc: 0,
                controls: vec![LinuxDialogControl {
                    id: 1049,
                    hwnd: ctrl_hwnd,
                    class_name: "BUTTON".to_owned(),
                    default_text: "&SSH".to_owned(),
                    style: 0x5003_4009,
                    x: 220,
                    y: 150,
                    w: 52,
                    h: 16,
                }],
            },
        );

    unsafe {
        // Move control with SWP_NOSIZE (0x01) | SWP_NOZORDER (0x04) | SWP_NOACTIVATE (0x10) = 0x15.
        assert_eq!(
            hle_set_window_pos(
                ctrl_hwnd as usize as *mut c_void,
                ptr::null_mut(),
                220,
                190,
                0,
                0,
                0x15,
            ),
            1
        );
        // Resize dialog with SWP_NOMOVE (0x02) | SWP_NOZORDER (0x04) = 0x06.
        assert_eq!(
            hle_set_window_pos(
                dlg_hwnd as usize as *mut c_void,
                ptr::null_mut(),
                0,
                0,
                560,
                500,
                0x06,
            ),
            1
        );
    }

    let dlgs = linux_dialogs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rec = dlgs.get(&dlg_hwnd).expect("dialog record present");
    assert_eq!((rec.width, rec.height), (560, 500));
    assert_eq!(
        (
            rec.controls[0].x,
            rec.controls[0].y,
            rec.controls[0].w,
            rec.controls[0].h
        ),
        (220, 190, 52, 16)
    );
    drop(dlgs);

    let _ = fs::remove_dir_all(&vfs_dir);
}

#[test]
fn entry894_comctl32_statusbar_listview_hardening_and_1mib_fuzz() {
    let vfs_dir = std::env::temp_dir().join(format!("al_entry894_comctl_{}", std::process::id()));
    let _ = fs::remove_dir_all(&vfs_dir);
    fs::create_dir_all(&vfs_dir).unwrap();

    let env = build_unit_test_exec_env(&vfs_dir);

    let sb_hwnd = env
        .windows
        .create_window_for_class(
            true,
            true,
            CreateWindowDesc {
                ex_style: 0,
                class_name: "msctls_statusbar32".to_owned(),
                title: String::new(),
                style: 0x5000_0000,
                x: 0,
                y: 0,
                width: 400,
                height: 24,
            },
            &env.recorder,
        )
        .unwrap();

    let lv_hwnd = env
        .windows
        .create_window_for_class(
            true,
            true,
            CreateWindowDesc {
                ex_style: 0,
                class_name: "SysListView32".to_owned(),
                title: String::new(),
                style: 0x5000_1001, // LVS_OWNERDATA | LVS_REPORT
                x: 0,
                y: 0,
                width: 400,
                height: 200,
            },
            &env.recorder,
        )
        .unwrap();

    unsafe {
        // 1. StatusBar must reject non-canonical high lparam pointers without crashing.
        let bogus_lparams: &[i64] = &[
            0,
            0x10,
            -1,
            i64::MIN,
            0x0001_0000_0000_0000,
            0x7FFF_FFFF_FFFF_FFFF,
        ];
        for &bad_lp in bogus_lparams {
            let _ = dispatch_builtin_control_message(
                &env,
                sb_hwnd as usize as *mut c_void,
                0x0404, // SB_SETPARTS
                4,
                bad_lp,
                true,
            );
            let _ = dispatch_builtin_control_message(
                &env,
                sb_hwnd as usize as *mut c_void,
                0x0406, // SB_GETPARTS
                4,
                bad_lp,
                true,
            );
            let _ = dispatch_builtin_control_message(
                &env,
                sb_hwnd as usize as *mut c_void,
                0x0407, // SB_GETBORDERS
                0,
                bad_lp,
                true,
            );
            let _ = dispatch_builtin_control_message(
                &env,
                sb_hwnd as usize as *mut c_void,
                0x040A, // SB_GETRECT
                0,
                bad_lp,
                true,
            );
            // SBT_OWNERDRAW (0x1000): lparam is a cookie, never dereferenced as string.
            let _ = dispatch_builtin_control_message(
                &env,
                sb_hwnd as usize as *mut c_void,
                0x040B, // SB_SETTEXTW
                0x1000,
                0x123456,
                true,
            );
        }

        // 2. Virtual ListView with 1_000_000 items: LVM_GETNEXTITEM must be O(item_states.len()),
        // not a 1_000_000-iteration linear scan under mutex.
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                lv_hwnd as usize as *mut c_void,
                0x102F, // LVM_SETITEMCOUNT
                1_000_000,
                0,
                true,
            ),
            1
        );
        let mut lvi = [0u8; 64];
        ptr::write_unaligned(lvi.as_mut_ptr().add(12).cast::<u32>(), 0x0002); // LVIS_SELECTED
        ptr::write_unaligned(lvi.as_mut_ptr().add(16).cast::<u32>(), 0x0002);
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                lv_hwnd as usize as *mut c_void,
                0x102B, // LVM_SETITEMSTATE
                999_999,
                lvi.as_ptr() as usize as i64,
                true,
            ),
            1
        );
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                lv_hwnd as usize as *mut c_void,
                0x100C, // LVM_GETNEXTITEM
                u64::MAX,
                0x0002, // LVNI_SELECTED
                true,
            ),
            999_999
        );
        // Clearing state to 0 must evict the entry from item_states.
        ptr::write_unaligned(lvi.as_mut_ptr().add(12).cast::<u32>(), 0);
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                lv_hwnd as usize as *mut c_void,
                0x102B,
                999_999,
                lvi.as_ptr() as usize as i64,
                true,
            ),
            1
        );
        assert_eq!(
            dispatch_builtin_control_message(
                &env,
                lv_hwnd as usize as *mut c_void,
                0x100C,
                u64::MAX,
                0x0002,
                true,
            ),
            -1
        );
    }

    // 3. 1,000-case COMCTL32 StatusBar + ListView fuzz on a tight 1 MiB stack.
    let env_fuzz = Arc::clone(&env);
    std::thread::Builder::new()
        .name("entry894-comctl-fuzz".to_owned())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let mut x = 0xE894_1020_C0C1_3232u64;
            let mut next = || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            };
            let sb_msgs: &[u32] = &[
                0x0401, 0x0402, 0x0403, 0x0404, 0x0406, 0x0407, 0x040A, 0x040B, 0x040C, 0x040D,
            ];
            let lv_msgs: &[u32] = &[
                0x1005, 0x1006, 0x1007, 0x1008, 0x1009, 0x100C, 0x101B, 0x101C, 0x102B, 0x102C,
                0x102D, 0x102E, 0x102F, 0x104B, 0x104C, 0x104D, 0x1073, 0x1074,
            ];
            let bogus_lps: &[i64] = &[0, 0x100, -1, i64::MIN, 0x0001_0000_0000_0000, i64::MAX];
            let mut scratch_text_w = [b'O' as u16, b'K' as u16, 0u16];
            let mut scratch_buf_w = [0u16; 32];
            let mut scratch_parts = [0i32; 32];
            scratch_parts[0] = 100;
            scratch_parts[1] = 200;
            scratch_parts[2] = 300;
            scratch_parts[3] = -1;
            let mut scratch_lv = [0u8; 64];

            for i in 0..1_000usize {
                let is_sb = (i & 1) == 0;
                unsafe {
                    if is_sb {
                        let msg = sb_msgs[(next() as usize) % sb_msgs.len()];
                        let wp = next();
                        let lp = match (next() as usize) % 4 {
                            0 => bogus_lps[(next() as usize) % bogus_lps.len()],
                            1 => scratch_text_w.as_mut_ptr() as usize as i64,
                            2 => scratch_buf_w.as_mut_ptr() as usize as i64,
                            _ => scratch_parts.as_mut_ptr() as usize as i64,
                        };
                        let _ = dispatch_builtin_control_message(
                            &env_fuzz,
                            sb_hwnd as usize as *mut c_void,
                            msg,
                            wp,
                            lp,
                            (next() & 1) != 0,
                        );
                    } else {
                        let msg = lv_msgs[(next() as usize) % lv_msgs.len()];
                        let wp = next();
                        let lp = if (next() & 1) == 0 {
                            bogus_lps[(next() as usize) % bogus_lps.len()]
                        } else {
                            ptr::write_unaligned(
                                scratch_lv.as_mut_ptr().cast::<u32>(),
                                (next() & 0xF) as u32,
                            );
                            ptr::write_unaligned(
                                scratch_lv.as_mut_ptr().add(4).cast::<i32>(),
                                (next() % 16) as i32,
                            );
                            ptr::write_unaligned(
                                scratch_lv.as_mut_ptr().add(8).cast::<i32>(),
                                (next() % 8) as i32,
                            );
                            ptr::write_unaligned(
                                scratch_lv.as_mut_ptr().add(12).cast::<u32>(),
                                (next() & 0xF) as u32,
                            );
                            ptr::write_unaligned(
                                scratch_lv.as_mut_ptr().add(16).cast::<u32>(),
                                (next() & 0xF) as u32,
                            );
                            ptr::write_unaligned(
                                scratch_lv.as_mut_ptr().add(24).cast::<usize>(),
                                scratch_buf_w.as_mut_ptr() as usize,
                            );
                            ptr::write_unaligned(scratch_lv.as_mut_ptr().add(32).cast::<i32>(), 16);
                            scratch_lv.as_mut_ptr() as usize as i64
                        };
                        let _ = dispatch_builtin_control_message(
                            &env_fuzz,
                            lv_hwnd as usize as *mut c_void,
                            msg,
                            wp,
                            lp,
                            (next() & 1) != 0,
                        );
                    }
                }
            }
        })
        .expect("spawn comctl fuzz thread")
        .join()
        .expect("comctl fuzz thread panicked");

    let _ = fs::remove_dir_all(&vfs_dir);
}

#[test]
fn dll_tls_thread_detach_skips_uninstalled_slots() {
    let mut slots = [0u64; 64];
    slots[0] = 0x1234_5000;
    slots[7] = 0x5678_9000;
    unsafe {
        assert!(dll_tls_slot_is_installed(0, slots.as_ptr()));
        assert!(!dll_tls_slot_is_installed(1, slots.as_ptr()));
        assert!(dll_tls_slot_is_installed(7, slots.as_ptr()));
        assert!(!dll_tls_slot_is_installed(64, slots.as_ptr()));
        assert!(!dll_tls_slot_is_installed(0, ptr::null()));
    }
}
