//! Entry #926: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-hle` Audio DSP/DSound/ALSA, OLE/Shell/BCrypt/CRT wide-string & formatting,
//! and guest VirtualAlloc/VirtualProtect/VirtualQuery bounds.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::audio_apu::{
    soft_limit_sample, AudioApuRuntime, AudioMixerEngine, MixerVoiceDesc, MixerVoicePcm,
    StereoPcmRingBuffer, XApuCommand, MAX_APU_ALIGNMENT, MAX_MIXER_RING_FRAMES, MAX_MIXER_VOICES,
    MAX_XDSP_STREAMS,
};
use al_hle::audio_dsound::{
    hle_direct_sound_capture_create, hle_direct_sound_create, hle_direct_sound_enumerate_a,
    hle_direct_sound_enumerate_w, hle_get_device_id, live_com_object_count, DSERR_INVALIDPARAM,
    DS_OK, IID_IDIRECTSOUND8, MAX_DSOUND_FX_COUNT,
};
use al_hle::bcrypt_crypt32::{
    aes_cfb_decrypt, aes_cfb_encrypt, decode_der_oid, decode_key_data_blob, dpapi_protect,
    dpapi_unprotect, encode_der_oid, encode_key_data_blob, encode_spki_der, hash_public_key_info,
    parse_der_tlv, HmacMd5, Md5, ParsedX509Cert, CALG_MD5, CALG_SHA1, CALG_SHA_256,
};
use al_hle::d3d12_com::{Guid, E_INVALIDARG, E_POINTER, IID_IUNKNOWN, S_OK};
use al_hle::vmem::{
    GuestVmemManager, MemAddressRequirements, MemExtendedParameter, MEM_COALESCE_PLACEHOLDERS,
    MEM_COMMIT, MEM_DECOMMIT, MEM_FREE, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
};
use al_hle::win64_os_ext::bcrypt::bcrypt_crypto::AesKey;
use al_hle::win64_os_ext::bgfx_wgpu_100::CrtTm;
use al_hle::win64_os_ext::ole32::{
    hle_co_create_guid, hle_co_create_instance, hle_string_from_guid2, ComRuntimeState,
    MAX_TASK_MEM_ALLOC_BYTES,
};
use al_hle::win64_os_ext::shell32::{
    hle_command_line_to_argv_w, hle_drag_query_file_a, hle_extract_icon_ex_w,
    hle_path_find_extension_w, hle_path_remove_file_spec_w, hle_sh_get_file_info_w,
    hle_sh_get_folder_path_a, hle_sh_get_folder_path_w, hle_sh_get_known_folder_path,
    hle_sh_get_special_folder_path_a, hle_sh_get_special_folder_path_w, hle_shell_execute_ex_w,
    parse_command_line_w, path_find_extension_offset, path_remove_file_spec_units,
    ShellExecuteInfoW, ShellSandboxState, MAX_CMDLINE_ARGV_COUNT, MAX_CMDLINE_CHARS,
};
use al_hle::win64_os_ext::ucrt_cli_ext::{
    format_ucrt_printf_safe, hle_crt_localtime64_s, hle_crt_mbrtowc, hle_crt_mbsrtowcs,
    hle_crt_mkgmtime64, hle_crt_mktime64, hle_crt_stdio_common_vsprintf,
    hle_crt_stdio_common_vsscanf, hle_crt_strspn, hle_crt_strtok, hle_crt_wcrtomb, hle_crt_wcsnlen,
    hle_get_computer_name_ex_w, normalize_tm_to_unix_secs, unix_secs_to_utc_tm, SafePrintfArg,
    MAX_PRINTF_OUTPUT_BYTES,
};
use std::ffi::c_void;
use std::ptr;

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

fn make_recorder(tag: &str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        tag,
        "AnotherLayer",
        "entry926",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

const BOGUS_PTRS: &[usize] = &[
    0,
    0x10,
    0x1000,
    0xFFFF,
    0x0000_8000_0000_0000,
    0xDEAD_BEEF_DEAD_BEEF,
    usize::MAX,
];

#[cfg(target_arch = "x86_64")]
type FnIUnknownQi = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type FnIUnknownQi = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;

#[cfg(target_arch = "x86_64")]
type FnIUnknownRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type FnIUnknownRelease = unsafe extern "system" fn(*mut c_void) -> u32;

#[cfg(target_arch = "x86_64")]
type FnDsCreateBuf =
    unsafe extern "win64" fn(*mut c_void, *const c_void, *mut *mut c_void, *mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type FnDsCreateBuf =
    unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void, *mut c_void) -> i32;

#[cfg(target_arch = "x86_64")]
type FnDsbSetFx = unsafe extern "win64" fn(*mut c_void, u32, *const c_void, *mut u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type FnDsbSetFx = unsafe extern "system" fn(*mut c_void, u32, *const c_void, *mut u32) -> i32;

unsafe fn com_vtbl_slot(obj: *mut c_void, slot: usize) -> *const c_void {
    let vtbl = *(obj as *const *const *const c_void);
    *vtbl.add(slot)
}

#[test]
fn ole32_oom_caps_noncanonical_ptrs_and_propvariant_vector_bounds() {
    run_on_1mib_stack("entry926-ole32-hardening", || unsafe {
        let com = ComRuntimeState::new();

        // 1. OOM allocation bombs must return null without aborting.
        assert!(com
            .task_mem_alloc(MAX_TASK_MEM_ALLOC_BYTES + 1, None)
            .is_null());
        assert!(com.task_mem_alloc(usize::MAX / 2, None).is_null());
        assert!(com.task_mem_alloc(usize::MAX, None).is_null());
        assert_eq!(com.active_alloc_count(), 0);

        // Realloc bomb must fail cleanly while keeping the existing allocation valid.
        let small = com.task_mem_alloc(64, None);
        assert!(!small.is_null());
        assert!(com
            .task_mem_realloc(small, MAX_TASK_MEM_ALLOC_BYTES + 1, None)
            .is_null());
        assert!(com.is_tracked_ptr(small));
        assert_eq!(com.task_mem_size(small), Some(64));
        com.task_mem_free(small, None);
        assert_eq!(com.active_alloc_count(), 0);

        // 2. Non-canonical 64-bit pointers must be rejected safely across COM exports.
        let mut valid_out: *mut c_void = ptr::null_mut();
        let valid_guid = IID_IUNKNOWN;
        let mut wide_buf = [0u16; 64];
        for &raw in BOGUS_PTRS {
            if raw != 0 {
                assert_eq!(
                    com.prop_variant_clear(raw as *mut c_void, None),
                    E_INVALIDARG
                );
            } else {
                assert_eq!(com.prop_variant_clear(ptr::null_mut(), None), S_OK);
            }
            assert_eq!(
                com.ro_get_activation_factory(
                    raw as *mut c_void,
                    &valid_guid,
                    &mut valid_out,
                    None
                ),
                E_INVALIDARG
            );
            assert_ne!(
                com.ro_get_activation_factory(
                    &valid_guid as *const Guid as *mut c_void,
                    &valid_guid,
                    raw as *mut *mut c_void,
                    None
                ),
                S_OK
            );
            assert_eq!(
                com.co_increment_mta_usage(raw as *mut *mut c_void, None),
                E_INVALIDARG
            );
            assert_eq!(hle_co_create_guid(raw as *mut Guid), E_INVALIDARG);
            assert_eq!(
                hle_string_from_guid2(raw as *const Guid, wide_buf.as_mut_ptr(), 64),
                0
            );
            assert_eq!(hle_string_from_guid2(&valid_guid, raw as *mut u16, 64), 0);
            assert_ne!(
                hle_co_create_instance(
                    &valid_guid,
                    ptr::null_mut(),
                    1,
                    &valid_guid,
                    raw as *mut *mut c_void
                ),
                S_OK
            );
        }

        // 3. VT_VECTOR_LPWSTR with crafted c_elems = 65_536 against a 16-byte tracked array
        // must clamp to the tracked array's element capacity (2 pointers) and never OOB-read.
        let vec_arr = com.task_mem_alloc(16, None).cast::<*mut c_void>();
        assert!(!vec_arr.is_null());
        let s0 = com.alloc_wide_string("hello", None).cast::<c_void>();
        let s1 = com.alloc_wide_string("world", None).cast::<c_void>();
        ptr::write_unaligned(vec_arr, s0);
        ptr::write_unaligned(vec_arr.add(1), s1);

        let mut propvar = [0u8; 24];
        propvar[0..2].copy_from_slice(&0x101Fu16.to_le_bytes()); // VT_VECTOR | VT_LPWSTR
        propvar[8..12].copy_from_slice(&65_536u32.to_le_bytes()); // crafted oversized count
        propvar[16..24].copy_from_slice(&(vec_arr as usize as u64).to_le_bytes());
        assert_eq!(
            com.prop_variant_clear(propvar.as_mut_ptr().cast::<c_void>(), None),
            S_OK
        );
        assert_eq!(com.active_alloc_count(), 0);
        assert_eq!(propvar, [0u8; 24]);

        // VT_VECTOR_LPWSTR with non-canonical p_elems must not crash.
        let mut bad_pvar = [0u8; 24];
        bad_pvar[0..2].copy_from_slice(&0x101Fu16.to_le_bytes());
        bad_pvar[8..12].copy_from_slice(&8u32.to_le_bytes());
        bad_pvar[16..24].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
        assert_eq!(
            com.prop_variant_clear(bad_pvar.as_mut_ptr().cast::<c_void>(), None),
            S_OK
        );
    });
}

#[test]
fn shell32_noncanonical_ptrs_cmdline_caps_and_path_bounds() {
    run_on_1mib_stack("entry926-shell32-hardening", || unsafe {
        let valid_guid = IID_IUNKNOWN;
        for &raw in BOGUS_PTRS {
            assert_eq!(
                hle_sh_get_known_folder_path(&valid_guid, 0, ptr::null_mut(), raw as *mut *mut u16),
                E_INVALIDARG
            );
            assert_eq!(
                hle_sh_get_folder_path_w(ptr::null_mut(), 0, ptr::null_mut(), 0, raw as *mut u16),
                E_INVALIDARG
            );
            assert_eq!(
                hle_sh_get_folder_path_a(ptr::null_mut(), 0, ptr::null_mut(), 0, raw as *mut u8),
                E_INVALIDARG
            );
            assert_eq!(
                hle_sh_get_special_folder_path_w(ptr::null_mut(), raw as *mut u16, 0, 0),
                0
            );
            assert_eq!(
                hle_sh_get_special_folder_path_a(ptr::null_mut(), raw as *mut u8, 0, 0),
                0
            );
            assert!(hle_command_line_to_argv_w(raw as *const u16, raw as *mut i32).is_null());
            assert_eq!(hle_path_remove_file_spec_w(raw as *mut u16), 0);
            assert!(hle_path_find_extension_w(raw as *const u16).is_null());
            assert_eq!(
                hle_drag_query_file_a(ptr::null_mut(), 0, raw as *mut u8, 16),
                0
            );
            assert_eq!(
                hle_extract_icon_ex_w(
                    raw as *const u16,
                    0,
                    raw as *mut *mut c_void,
                    raw as *mut *mut c_void,
                    4
                ),
                0
            );
            assert_eq!(
                hle_sh_get_file_info_w(raw as *const u16, 0, raw as *mut _, 1024, 0),
                0
            );
            assert_eq!(hle_shell_execute_ex_w(raw as *mut ShellExecuteInfoW), 0);
        }

        // Token and character flood bounds in parse_command_line_w.
        let token_flood = "a ".repeat(MAX_CMDLINE_ARGV_COUNT + 500);
        let parsed = parse_command_line_w(&token_flood);
        assert!(parsed.len() <= MAX_CMDLINE_ARGV_COUNT);

        let char_flood = "x".repeat(MAX_CMDLINE_CHARS + 4096);
        let parsed_long = parse_command_line_w(&char_flood);
        assert_eq!(parsed_long.len(), 1);
        assert_eq!(parsed_long[0].len(), MAX_CMDLINE_CHARS);

        // Path traversal / UNC / NUL rejection.
        let shell = ShellSandboxState::new();
        assert!(!shell.path_file_exists(r"\\evil-server\share\file.txt", None));
        assert!(!shell.path_file_exists("C:\\Windows\\..\\System32", None));
        assert!(!shell.path_file_exists("C:\\Windows\0bad", None));
        assert!(!shell.path_is_directory(r"\\evil-server\share"));
    });
}

#[test]
fn ucrt_noncanonical_ptrs_printf_oom_cap_and_time_overflow_bounds() {
    run_on_1mib_stack("entry926-ucrt-hardening", || unsafe {
        let mut dummy_u32 = 16u32;
        let mut dummy_u16 = [0u16; 8];
        let mut dummy_tm = CrtTm {
            tm_sec: 0,
            tm_min: 0,
            tm_hour: 0,
            tm_mday: 1,
            tm_mon: 0,
            tm_year: 70,
            tm_wday: 0,
            tm_yday: 0,
            tm_isdst: 0,
        };
        let dummy_time = 0i64;
        for &raw in BOGUS_PTRS {
            assert_eq!(
                hle_get_computer_name_ex_w(0, raw as *mut u16, raw as *mut u32),
                0
            );
            let _ = hle_crt_mbrtowc(raw as *mut u16, raw as *const u8, 4, raw as *mut u64);
            let _ = hle_crt_mbsrtowcs(raw as *mut u16, raw as *mut *const u8, 8, raw as *mut u64);
            let _ = hle_crt_wcrtomb(raw as *mut u8, b'A' as u16, raw as *mut u64);
            assert_eq!(
                hle_crt_stdio_common_vsprintf(
                    0,
                    raw as *mut u8,
                    16,
                    raw as *const u8,
                    ptr::null_mut(),
                    raw as *const u64
                ),
                -1
            );
            assert_eq!(
                hle_crt_stdio_common_vsscanf(
                    0,
                    raw as *const u8,
                    16,
                    raw as *const u8,
                    ptr::null_mut(),
                    raw as *const u64
                ),
                -1
            );
            assert_eq!(hle_crt_strspn(raw as *const u8, raw as *const u8), 0);
            assert!(hle_crt_strtok(raw as *mut u8, raw as *const u8).is_null());
            assert_eq!(hle_crt_wcsnlen(raw as *const u16, 128), 0);
            assert_ne!(hle_crt_localtime64_s(raw as *mut CrtTm, &dummy_time), 0);
            assert_ne!(hle_crt_localtime64_s(&mut dummy_tm, raw as *const i64), 0);
            assert_eq!(hle_crt_mkgmtime64(raw as *mut CrtTm), -1);
            assert_eq!(hle_crt_mktime64(raw as *mut CrtTm), -1);
            let _ = hle_get_computer_name_ex_w(0, dummy_u16.as_mut_ptr(), &mut dummy_u32);
        }

        // Printf output OOM bomb must be strictly capped at MAX_PRINTF_OUTPUT_BYTES (1 MiB).
        let bomb_fmt = "%65536d".repeat(32);
        let args = vec![SafePrintfArg::Scalar(7); 32];
        let out = format_ucrt_printf_safe(&bomb_fmt, &args);
        assert!(out.len() <= MAX_PRINTF_OUTPUT_BYTES);

        // Extreme CRT time values must never panic or overflow.
        assert!(unix_secs_to_utc_tm(i64::MIN).is_none());
        assert!(unix_secs_to_utc_tm(-1).is_none());
        assert!(unix_secs_to_utc_tm(i64::MAX).is_none());
        for extreme in [i32::MIN, -1_000_000, 0, 1_000_000, i32::MAX] {
            let mut tm = CrtTm {
                tm_sec: extreme,
                tm_min: extreme,
                tm_hour: extreme,
                tm_mday: extreme,
                tm_mon: extreme,
                tm_year: extreme,
                tm_wday: 0,
                tm_yday: 0,
                tm_isdst: 0,
            };
            let _ = normalize_tm_to_unix_secs(&mut tm);
        }
    });
}

#[test]
fn audio_apu_dsound_and_alsa_hardening_bounds() {
    run_on_1mib_stack("entry926-audio-hardening", || unsafe {
        let rec = make_recorder("entry926-audio");

        // 1. StereoPcmRingBuffer extreme capacity clamping and non-finite PCM sanitization.
        let ring0 = StereoPcmRingBuffer::new(0);
        assert_eq!(ring0.capacity_frames(), 1);
        let ring_max = StereoPcmRingBuffer::new(usize::MAX);
        assert_eq!(ring_max.capacity_frames(), MAX_MIXER_RING_FRAMES);

        let pushed = ring0.push_stereo_frames(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0]);
        assert_eq!(pushed, 1);
        assert_eq!(ring0.overrun_count(), 1);
        let mut out = [99.0f32; 4];
        let popped = ring0.pop_stereo_frames(&mut out);
        assert_eq!(popped, 1);
        assert!(out.iter().all(|v| v.is_finite() && *v == 0.0));

        // Soft limiter bounds across extreme floats.
        for x in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1e30,
            -1.0,
            -0.85,
            0.0,
            0.85,
            1.0,
            1e30,
        ] {
            let (y, _) = soft_limit_sample(x);
            assert!(y.is_finite() && (-1.0..=1.0).contains(&y));
        }

        // 2. AudioApuRuntime heap / alignment / stream limits.
        let mut apu = AudioApuRuntime::new();
        assert!(apu.apu_create_heap(1024, 0, &rec).is_err());
        assert!(apu.apu_create_heap(2048, 1024, &rec).is_err());
        assert!(apu.apu_alloc(64, 64, 0, &rec).is_err());
        apu.apu_create_heap(4096, 65_536, &rec).unwrap();
        assert!(apu.apu_alloc(0, 64, 0, &rec).is_err());
        assert!(apu.apu_alloc(64, MAX_APU_ALIGNMENT + 1, 0, &rec).is_err());
        assert!(apu.apu_alloc(u32::MAX, 64, 0, &rec).is_err());
        let alloc = apu.apu_alloc(256, 64, 0, &rec).unwrap();
        assert!(apu.apu_is_virtual_address_valid(alloc.virtual_addr, &rec));
        assert_eq!(
            apu.apu_map_virtual_address(alloc.virtual_addr, &rec)
                .unwrap(),
            alloc.apu_addr
        );
        assert_eq!(
            apu.apu_map_apu_address(alloc.apu_addr, &rec).unwrap(),
            alloc.virtual_addr
        );
        apu.apu_free(alloc.virtual_addr, &rec).unwrap();

        assert!(apu.xdsp_connect(0, &rec).is_err());
        assert!(apu.xdsp_connect(MAX_XDSP_STREAMS + 1, &rec).is_err());

        // 3. DirectSound COM bogus/non-canonical pointers & refcount leak check.
        let live_before = live_com_object_count();
        for &raw in BOGUS_PTRS {
            assert_eq!(
                hle_direct_sound_create(ptr::null(), raw as *mut *mut c_void, ptr::null_mut()),
                E_POINTER
            );
            assert_eq!(
                hle_direct_sound_capture_create(
                    ptr::null(),
                    raw as *mut *mut c_void,
                    ptr::null_mut()
                ),
                E_POINTER
            );
            assert_ne!(
                hle_get_device_id(raw as *const Guid, raw as *mut Guid),
                DS_OK
            );
        }
        assert_eq!(
            hle_direct_sound_enumerate_w(None, ptr::null_mut()),
            DSERR_INVALIDPARAM
        );
        assert_eq!(
            hle_direct_sound_enumerate_a(None, ptr::null_mut()),
            DSERR_INVALIDPARAM
        );

        let mut ds: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_direct_sound_create(ptr::null(), &mut ds, ptr::null_mut()),
            DS_OK
        );
        assert!(!ds.is_null());
        let qi: FnIUnknownQi = std::mem::transmute(com_vtbl_slot(ds, 0));
        let release: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(ds, 2));
        let create_buf: FnDsCreateBuf = std::mem::transmute(com_vtbl_slot(ds, 3));

        // QI with bogus ppv / riid must fail cleanly.
        assert_eq!(qi(ds, &IID_IDIRECTSOUND8, ptr::null_mut()), E_POINTER);
        let mut qi_out = ptr::null_mut();
        assert_eq!(
            qi(ds, 0xDEAD_BEEF_DEAD_BEEFusize as *const Guid, &mut qi_out),
            E_INVALIDARG
        );

        // CreateSoundBuffer with bogus desc pointer must fail cleanly.
        let mut buf_out = ptr::null_mut();
        assert_eq!(
            create_buf(
                ds,
                0xDEAD_BEEF_DEAD_BEEFusize as *const c_void,
                &mut buf_out,
                ptr::null_mut()
            ),
            DSERR_INVALIDPARAM
        );

        // Create primary buffer then test SetFX with oversized count > MAX_DSOUND_FX_COUNT.
        #[repr(C)]
        struct MinDsBufferDesc {
            dw_size: u32,
            dw_flags: u32,
            dw_buffer_bytes: u32,
            dw_reserved: u32,
            lpwfx_format: *const c_void,
        }
        let primary_desc = MinDsBufferDesc {
            dw_size: std::mem::size_of::<MinDsBufferDesc>() as u32,
            dw_flags: 1, // DSBCAPS_PRIMARYBUFFER
            dw_buffer_bytes: 0,
            dw_reserved: 0,
            lpwfx_format: ptr::null(),
        };
        assert_eq!(
            create_buf(
                ds,
                (&primary_desc as *const MinDsBufferDesc).cast::<c_void>(),
                &mut buf_out,
                ptr::null_mut()
            ),
            DS_OK
        );
        let set_fx: FnDsbSetFx = std::mem::transmute(com_vtbl_slot(buf_out, 21));
        assert_eq!(
            set_fx(
                buf_out,
                MAX_DSOUND_FX_COUNT + 1,
                ptr::null(),
                ptr::null_mut()
            ),
            DSERR_INVALIDPARAM
        );
        assert_eq!(release(buf_out), 0);
        assert_eq!(release(ds), 0);
        assert_eq!(live_com_object_count(), live_before);
    });
}

#[test]
fn vmem_wraparound_misaligned_and_commit_bomb_bounds() {
    run_on_1mib_stack("entry926-vmem-hardening", || {
        let vm = GuestVmemManager::new();

        // 1. Address wraparound and zero-size / huge-size commit bombs.
        assert!(vm
            .virtual_alloc(None, 0, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            .is_err());
        assert!(vm
            .virtual_alloc(None, u64::MAX, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            .is_err());
        assert!(vm
            .virtual_alloc(
                Some(u64::MAX - 0xFFF),
                0x2000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE
            )
            .is_err());
        assert!(vm
            .virtual_alloc(None, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE)
            .is_err());

        // 2. VirtualProtect wraparound & zero/uncommitted bounds.
        assert!(vm.virtual_protect(0, 4096, PAGE_READONLY).is_err());
        assert!(vm.virtual_protect(0x10000, 0, PAGE_READONLY).is_err());
        assert!(vm
            .virtual_protect(u64::MAX - 16, 4096, PAGE_READONLY)
            .is_err());
        assert!(vm
            .virtual_protect(0x10000, u64::MAX, PAGE_READONLY)
            .is_err());

        // 3. Valid allocation + misaligned VirtualProtect + VirtualQuery + VirtualFree bounds.
        let base = vm
            .virtual_alloc(None, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            .unwrap();
        let old = vm.virtual_protect(base + 17, 100, PAGE_READONLY).unwrap();
        assert_eq!(old, PAGE_READWRITE);
        assert!(vm
            .virtual_protect(base, 4096, PAGE_EXECUTE_READWRITE)
            .is_err());

        let mbi = vm.virtual_query(base + 17).unwrap();
        assert_eq!(mbi.base_address, base);
        assert_eq!(mbi.protect, PAGE_READONLY);

        let free_mbi = vm.virtual_query(u64::MAX - 16).unwrap();
        assert_eq!(free_mbi.state, MEM_FREE);

        assert!(vm.virtual_free(base, 4096, MEM_RELEASE).is_err());
        assert!(vm.virtual_free(base, 0, MEM_DECOMMIT).is_err());
        assert!(vm.virtual_free(base, 0, MEM_RELEASE).is_ok());

        // 4. Placeholder alignment / split / replace bounds.
        assert!(vm
            .virtual_alloc2(
                None,
                4096,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                &[]
            )
            .is_err());
        let ph = vm
            .virtual_alloc2(
                None,
                131_072,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                &[MemExtendedParameter::AddressRequirements(
                    MemAddressRequirements::default(),
                )],
            )
            .unwrap();
        assert!(vm
            .virtual_free(ph, 65_536, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)
            .is_ok());
        assert!(vm
            .virtual_free(ph, 131_072, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)
            .is_ok());
        let replaced = vm
            .virtual_alloc2(
                Some(ph),
                131_072,
                MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_COMMIT,
                PAGE_READWRITE | PAGE_GUARD,
                &[],
            )
            .unwrap();
        assert_eq!(replaced, ph);
        assert!(vm.virtual_free(ph, 0, MEM_RELEASE).is_ok());
    });
}

#[test]
fn fuzz_1000_cases_bcrypt_der_crt_shell_audio_vmem_on_1mib_stack() {
    run_on_1mib_stack("entry926-hle-fuzz-1000", || {
        let mut rng = XorShift64(0xE926_0926_CAFE_BABE);
        let aes_key = AesKey::new(&[0x42u8; 32]).expect("valid AES-256 key");
        let master = [0xA5u8; 32];
        let rec = make_recorder("entry926-fuzz");
        let mut mixer = AudioMixerEngine::new(256);
        let mut apu = AudioApuRuntime::new();
        apu.apu_create_heap(4096, 1024 * 1024, &rec).unwrap();
        let xapu = apu.xapu_connect(&rec);
        let vm = GuestVmemManager::new();
        let mut live_vmem: Vec<u64> = Vec::new();

        const FMT_BYTES: &[u8] = b"%d%u%x%X%o%p%s%S%c%f%e%g%n%08lld%-12.4f%*.3s%% abc123\"\\";

        for case in 0..1_000u64 {
            // A. BCrypt / DPAPI / ASN.1 DER / X.509 fuzzing.
            let len = rng.next_usize(96);
            let mut blob = vec![0u8; len];
            for b in &mut blob {
                *b = rng.next_u32() as u8;
            }
            let _ = decode_key_data_blob(&blob);
            let _ = parse_der_tlv(&blob);
            let _ = decode_der_oid(&blob);
            let _ = ParsedX509Cert::parse(&blob);
            let _ = dpapi_unprotect(&master, &blob, b"ent");

            let fb = rng.next_usize(20);
            let mut iv = [case as u8; 16];
            let enc = aes_cfb_encrypt(&aes_key, &mut iv, &blob, fb);
            if (1..=16).contains(&fb) {
                let ct = enc.unwrap();
                let mut iv2 = [case as u8; 16];
                let pt = aes_cfb_decrypt(&aes_key, &mut iv2, &ct, fb).unwrap();
                assert_eq!(pt, blob);
            } else {
                assert!(enc.is_err());
            }

            if case % 25 == 0 {
                let mut md5 = Md5::new();
                md5.update(&blob);
                let _ = md5.finalize();
                let _ = HmacMd5::mac(&blob, b"msg");
                let kblob = encode_key_data_blob(&[0x11u8; 16]);
                assert_eq!(decode_key_data_blob(&kblob).unwrap().len(), 16);
                let env = dpapi_protect(&master, &blob, &[b'd' as u16], b"e", 0).unwrap();
                let dec = dpapi_unprotect(&master, &env, b"e").unwrap();
                assert_eq!(dec.plaintext, blob);
                if let Some(oid_der) = encode_der_oid("1.2.840.113549.1.1.1") {
                    assert!(parse_der_tlv(&oid_der).is_some());
                }
                if let Some(spki) = encode_spki_der("1.2.840.113549.1.1.1", &[], &blob, 0) {
                    assert!(hash_public_key_info(CALG_MD5, &spki).is_some());
                    assert!(hash_public_key_info(CALG_SHA1, &spki).is_some());
                    assert!(hash_public_key_info(CALG_SHA_256, &spki).is_some());
                }
            }

            // B. CRT printf / Shell command-line & path fuzzing.
            let flen = rng.next_usize(48);
            let mut fmt = String::with_capacity(flen);
            for _ in 0..flen {
                fmt.push(FMT_BYTES[rng.next_usize(FMT_BYTES.len())] as char);
            }
            let args = [
                SafePrintfArg::Scalar(rng.next_u64()),
                SafePrintfArg::Str("fuzz".to_owned()),
                SafePrintfArg::WStr(vec![b'w' as u16, 0xD800, b'z' as u16]),
                SafePrintfArg::Null,
            ];
            let formatted = format_ucrt_printf_safe(&fmt, &args);
            assert!(formatted.len() <= MAX_PRINTF_OUTPUT_BYTES);

            let argv = parse_command_line_w(&fmt);
            assert!(argv.len() <= MAX_CMDLINE_ARGV_COUNT);
            let mut units: Vec<u16> = fmt.encode_utf16().collect();
            let _ = path_find_extension_offset(&units);
            let _ = path_remove_file_spec_units(&mut units);

            // C. Audio mixer & APU fuzzing.
            if case % 10 == 0 && mixer.stats().active_voices < MAX_MIXER_VOICES {
                let _ = mixer.submit_voice(MixerVoiceDesc {
                    pcm: MixerVoicePcm::Mono(vec![
                        f32::from_bits(rng.next_u32()),
                        0.5,
                        -0.5,
                        f32::NAN,
                    ]),
                    gain: f32::from_bits(rng.next_u32()),
                    pan: f32::from_bits(rng.next_u32()),
                    looping: false,
                });
            }
            let mix_stats = mixer.mix_frames(16, None);
            assert!(mix_stats.peak_abs.is_finite() && mix_stats.peak_abs <= 1.0);
            let mut drain = [0.0f32; 32];
            let _ = mixer.read_output_frames(&mut drain);
            assert!(drain.iter().all(|s| s.is_finite()));

            let _ = apu.xapu_enqueue_command(
                xapu,
                XApuCommand {
                    opcode: rng.next_u32(),
                    command_id: case,
                    payload_bytes: rng.next_u32() % 4096,
                },
                &rec,
            );
            let _ = apu.xapu_dequeue_result(xapu, &rec);

            // D. GuestVmemManager alloc/protect/query/free fuzzing.
            match rng.next_usize(4) {
                0 if live_vmem.len() < 16 => {
                    let sz = (rng.next_u64() % 16_384).max(1);
                    let prot = match rng.next_usize(4) {
                        0 => PAGE_READWRITE,
                        1 => PAGE_READONLY,
                        2 => PAGE_EXECUTE_READ,
                        _ => PAGE_EXECUTE_READWRITE,
                    };
                    if let Ok(base) = vm.virtual_alloc(None, sz, MEM_RESERVE | MEM_COMMIT, prot) {
                        live_vmem.push(base);
                    }
                }
                1 if !live_vmem.is_empty() => {
                    let idx = rng.next_usize(live_vmem.len());
                    let base = live_vmem[idx];
                    let _ = vm.virtual_protect(base, 4096, PAGE_READONLY);
                    let _ = vm.virtual_query(base + (rng.next_u64() % 4096));
                }
                2 if !live_vmem.is_empty() => {
                    let idx = rng.next_usize(live_vmem.len());
                    let base = live_vmem.swap_remove(idx);
                    let _ = vm.virtual_free(base, 0, MEM_RELEASE);
                }
                _ => {
                    let _ = vm.virtual_query(rng.next_u64());
                }
            }
        }

        for base in live_vmem {
            let _ = vm.virtual_free(base, 0, MEM_RELEASE);
        }
    });
}

#[cfg(target_os = "linux")]
#[test]
fn fuzz_1000_cases_alsa_state_machine_on_1mib_stack() {
    use al_hle::audio_alsa::{
        execute_alsa_write_with, sanitize_stereo_f32_chunk, MAX_ALSA_WRITE_SAMPLES,
    };
    use std::ffi::{c_int, c_long};

    run_on_1mib_stack("entry926-alsa-fuzz-1000", || {
        let mut rng = XorShift64(0xA15A_0926_55AA_1234);
        let mut written = 0u64;
        let mut underruns = 0u64;

        for _ in 0..1_000u64 {
            let count = rng.next_usize(64);
            let mut buf = Vec::with_capacity(count);
            for _ in 0..count {
                buf.push(f32::from_bits(rng.next_u32()));
            }
            let sanitized = sanitize_stereo_f32_chunk(&buf);
            if count % 2 != 0 {
                assert!(sanitized.is_err());
                continue;
            }
            let clean = sanitized.unwrap();
            assert!(clean.len() <= MAX_ALSA_WRITE_SAMPLES);
            assert!(clean
                .iter()
                .all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));

            let mode = rng.next_usize(5);
            let _ = execute_alsa_write_with(
                &buf,
                &mut written,
                &mut underruns,
                |_s, frames| match mode {
                    0 => frames as c_long,
                    1 => -11, // -EAGAIN
                    2 => -32, // -EPIPE
                    3 => c_long::MIN,
                    _ => c_long::MAX,
                },
                |code: c_int| if code == -32 { 0 } else { -1 },
            );
        }
    });
}
