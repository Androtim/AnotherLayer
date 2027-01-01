//! Entry #889 (M13/M15): Deep hardening regression tests and 2x 1,000-case
//! deterministic fuzz harnesses running on a tight 1 MiB thread stack for
//! `al-hle` DirectStorage, MediaFoundation containers/audio, Direct2D, and
//! XInput/GameInput surfaces.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::audio_input_com::xinput_to_gameinput_gamepad;
use al_hle::d2d1_com::{D2d1Matrix3x2F, D2d1Point2F};
use al_hle::dstorage_com::{
    decode_gdeflate_stream, dstorage_get_factory_com, DStorageComBridge, GDeflateStreamHeader,
    IID_IDSTORAGE_FACTORY,
};
use al_hle::input::{
    normalize_thumbstick_circular, normalize_trigger, XInputGamepad, XInputVibration,
};
use al_hle::mfplat_aac::{
    extract_mp4_aac_configs, is_adts_aac_bytes, parse_aac_user_data, parse_adts_aac,
    AudioSpecificConfig,
};
use al_hle::mfplat_adpcm::{
    alaw_to_pcm16, decode_ima_adpcm_block, decode_ms_adpcm_block, mulaw_to_pcm16,
    MS_ADPCM_STANDARD_COEFS,
};
use al_hle::mfplat_avi::{is_avi_bytes, parse_avi};
use al_hle::mfplat_demux::{is_mp4_bytes, is_y4m_bytes, parse_mp4, parse_y4m};
use al_hle::mfplat_ebml::{is_ebml_bytes, parse_ebml};
use al_hle::mfplat_ogg_flac::{
    is_flac_bytes, is_ogg_bytes, ogg_page_crc32, parse_flac, parse_flac_streaminfo, parse_ogg,
};
use al_hle::vfs::VfsRouter;
use al_hle::win64_os_ext::xinput_ext::{
    XInputExtState, BATTERY_DEVTYPE_GAMEPAD, ERROR_INVALID_PARAMETER, XINPUT_BATTERY_INFORMATION,
    XINPUT_CAPABILITIES, XINPUT_KEYSTROKE, XINPUT_STATE, XINPUT_VIBRATION,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

const STACK_SIZE_1_MIB: usize = 1024 * 1024;

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        match self.next_u64() % 16 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => f32::MAX,
            6 => f32::MIN,
            7 => 1e-30,
            _ => {
                let raw = (self.next_u64() & 0xFFFF) as f32 / 65535.0;
                (raw - 0.5) * 720.0
            }
        }
    }

    fn fill_bytes(&mut self, out: &mut [u8]) {
        for b in out.iter_mut() {
            *b = (self.next_u64() & 0xFF) as u8;
        }
    }
}

fn build_ogg_page(serial: u32, seq: u32, flags: u8, granule: u64, payload: &[u8]) -> Vec<u8> {
    let mut segs = Vec::new();
    let mut rem = payload.len();
    while rem >= 255 {
        segs.push(255u8);
        rem -= 255;
    }
    segs.push(rem as u8);

    let mut page = Vec::with_capacity(27 + segs.len() + payload.len());
    page.extend_from_slice(b"OggS");
    page.push(0);
    page.push(flags);
    page.extend_from_slice(&granule.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&seq.to_le_bytes());
    page.extend_from_slice(&0u32.to_le_bytes());
    page.push(segs.len() as u8);
    page.extend_from_slice(&segs);
    page.extend_from_slice(payload);
    let crc = ogg_page_crc32(&page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    page
}

#[test]
fn regression_xinput_ext_rejects_non_canonical_and_kernel_guest_pointers() {
    let state = XInputExtState::new();
    state.set_connected(0, true);
    state.set_audio_device_ids(0, Some("render-dev"), Some("capture-dev"));

    let bad_addrs: &[usize] = &[
        0x0,
        0x1000,
        0xFFFF,
        usize::MAX,
        usize::MAX - 7,
        #[cfg(target_arch = "x86_64")]
        0x0000_7FFF_FFFF_FFFF,
        #[cfg(target_arch = "x86_64")]
        0x0000_8000_0000_0000,
        #[cfg(target_arch = "x86_64")]
        0xFFFF_8000_0000_0000,
    ];

    for &addr in bad_addrs {
        unsafe {
            assert_eq!(
                state.get_state(0, addr as *mut XINPUT_STATE),
                ERROR_INVALID_PARAMETER,
                "get_state accepted invalid addr 0x{addr:x}"
            );
            assert_eq!(
                state.set_state(0, addr as *const XINPUT_VIBRATION),
                ERROR_INVALID_PARAMETER,
                "set_state accepted invalid addr 0x{addr:x}"
            );
            assert_eq!(
                state.get_capabilities(0, 0, addr as *mut XINPUT_CAPABILITIES),
                ERROR_INVALID_PARAMETER,
                "get_capabilities accepted invalid addr 0x{addr:x}"
            );
            assert_eq!(
                state.get_battery_information(
                    0,
                    BATTERY_DEVTYPE_GAMEPAD,
                    addr as *mut XINPUT_BATTERY_INFORMATION,
                ),
                ERROR_INVALID_PARAMETER,
                "get_battery_information accepted invalid addr 0x{addr:x}"
            );
            assert_eq!(
                state.get_keystroke(0, 0, addr as *mut XINPUT_KEYSTROKE),
                ERROR_INVALID_PARAMETER,
                "get_keystroke accepted invalid addr 0x{addr:x}"
            );
            // Null pRenderDeviceId with valid pRenderCount is a valid Win32 size query;
            // non-null invalid/kernel addresses must be rejected.
            if addr != 0 {
                let mut count = 32u32;
                assert_eq!(
                    state.get_audio_device_ids(
                        0,
                        addr as *mut u16,
                        &raw mut count,
                        ptr::null_mut(),
                        ptr::null_mut(),
                    ),
                    ERROR_INVALID_PARAMETER,
                    "get_audio_device_ids accepted invalid render buffer 0x{addr:x}"
                );
            }
        }
    }
}

#[test]
fn regression_ogg_opus_huge_granule_saturates_duration_without_wrapping() {
    // Valid OpusHead (19 bytes): version=1, channels=2, pre_skip=0, rate=48000.
    let mut opus_head = Vec::with_capacity(19);
    opus_head.extend_from_slice(b"OpusHead");
    opus_head.push(1);
    opus_head.push(2);
    opus_head.extend_from_slice(&0u16.to_le_bytes());
    opus_head.extend_from_slice(&48_000u32.to_le_bytes());
    opus_head.extend_from_slice(&0i16.to_le_bytes());
    opus_head.push(0);

    let opus_tags = b"OpusTags\x04\x00\x00\x00test\x00\x00\x00\x00";
    // Minimal 1-byte Opus TOC packet with huge granule (u64::MAX - 1).
    let audio_pkt = [0x08u8, 0x00];

    let mut ogg = Vec::new();
    ogg.extend_from_slice(&build_ogg_page(1, 0, 0x02, 0, &opus_head));
    ogg.extend_from_slice(&build_ogg_page(1, 1, 0x00, 0, opus_tags));
    ogg.extend_from_slice(&build_ogg_page(1, 2, 0x04, u64::MAX - 1, &audio_pkt));

    let parsed = parse_ogg(&ogg).expect("valid Ogg Opus stream");
    assert_eq!(
        parsed.duration_100ns,
        u64::MAX,
        "huge Opus granule must saturate to u64::MAX instead of wrapping"
    );
}

#[test]
fn regression_d2d1_matrix_is_invertible_matches_invert_for_nan_and_overflow() {
    let nan_dx = D2d1Matrix3x2F {
        m11: 1.0,
        m12: 0.0,
        m21: 0.0,
        m22: 1.0,
        dx: f32::NAN,
        dy: 0.0,
    };
    assert_eq!(nan_dx.is_invertible(), nan_dx.invert().is_some());
    assert!(!nan_dx.is_invertible());

    let inf_dy = D2d1Matrix3x2F {
        m11: 1.0,
        m12: 0.0,
        m21: 0.0,
        m22: 1.0,
        dx: 0.0,
        dy: f32::INFINITY,
    };
    assert_eq!(inf_dy.is_invertible(), inf_dy.invert().is_some());
    assert!(!inf_dy.is_invertible());

    let overflow_scale = D2d1Matrix3x2F {
        m11: 1e-11,
        m12: 0.0,
        m21: 0.0,
        m22: 1.0,
        dx: 1e35,
        dy: 0.0,
    };
    assert_eq!(
        overflow_scale.is_invertible(),
        overflow_scale.invert().is_some()
    );
    assert!(!overflow_scale.is_invertible());
}

#[test]
fn regression_dstorage_gdeflate_and_factory_pointer_guards() {
    // Crafted 4096-tile GDeflate header claiming 256 MiB with only 16 bytes of input.
    let mut bomb = [0u8; 16];
    bomb[0] = 0x04;
    bomb[1] = 0xFB;
    bomb[2..4].copy_from_slice(&4096u16.to_le_bytes());
    assert!(GDeflateStreamHeader::parse(&bomb).is_ok());
    assert!(decode_gdeflate_stream(&bomb, 0).is_err());

    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry889-dstorage",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x1000))));
    let bridge = DStorageComBridge::new(vfs, None, None, rec);
    unsafe {
        assert_ne!(
            dstorage_get_factory_com(&bridge, &IID_IDSTORAGE_FACTORY, ptr::null_mut()),
            0
        );
        let mut out: *mut c_void = ptr::null_mut();
        assert_ne!(
            dstorage_get_factory_com(&bridge, usize::MAX as *const _, &raw mut out),
            0
        );
        assert!(out.is_null());
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn fuzz_1000_dstorage_gdeflate_and_mfplat_containers_on_1mib_stack() {
    let handle = std::thread::Builder::new()
        .name("entry889-hle-containers-fuzz".to_owned())
        .stack_size(STACK_SIZE_1_MIB)
        .spawn(|| {
            let mut rng = SplitMix64::new(0x8890_0001_CAFE_BEEF);
            let mut buf = Vec::with_capacity(512);
            let mut pcm_out = Vec::with_capacity(1024);

            for case in 0..1_000usize {
                let len = (rng.next_u64() as usize) % 384;
                buf.resize(len, 0);
                rng.fill_bytes(&mut buf);

                // Inject container magics periodically to reach deeper parser paths.
                if len >= 16 {
                    match case % 8 {
                        0 => {
                            buf[0] = 0x04;
                            buf[1] = 0xFB;
                        }
                        1 => {
                            buf[4..8].copy_from_slice(b"ftyp");
                        }
                        2 => {
                            buf[0..10].copy_from_slice(b"YUV4MPEG2 ");
                        }
                        3 => {
                            buf[0..4].copy_from_slice(b"RIFF");
                            buf[8..12].copy_from_slice(b"AVI ");
                        }
                        4 => {
                            buf[0..4].copy_from_slice(&[0x1A, 0x45, 0xDF, 0xA3]);
                        }
                        5 => {
                            buf[0..4].copy_from_slice(b"OggS");
                            buf[4] = 0;
                        }
                        6 => {
                            buf[0..4].copy_from_slice(b"fLaC");
                        }
                        _ => {
                            buf[0] = 0xFF;
                            buf[1] = 0xF1;
                        }
                    }
                }

                let expected = (rng.next_u64() & 0xFFFF) as u32;
                let _ = GDeflateStreamHeader::parse(&buf);
                let _ = decode_gdeflate_stream(&buf, expected);

                let _ = is_mp4_bytes(&buf);
                let _ = parse_mp4(&buf);
                let _ = is_y4m_bytes(&buf);
                let _ = parse_y4m(&buf);
                let _ = is_avi_bytes(&buf);
                let _ = parse_avi(&buf);
                let _ = is_ebml_bytes(&buf);
                let _ = parse_ebml(&buf);
                let _ = is_ogg_bytes(&buf);
                let _ = parse_ogg(&buf);
                let _ = is_flac_bytes(&buf);
                let _ = parse_flac(&buf);
                let _ = parse_flac_streaminfo(&buf);
                let _ = is_adts_aac_bytes(&buf);
                let _ = parse_adts_aac(&buf);
                let _ = AudioSpecificConfig::parse(&buf);
                let _ = parse_aac_user_data(&buf);
                let _ = extract_mp4_aac_configs(&buf);

                pcm_out.clear();
                let ch = ((rng.next_u64() % 3) + 1) as u16;
                let spb = (rng.next_u64() as usize) % 256;
                let _ =
                    decode_ms_adpcm_block(&buf, ch, spb, &MS_ADPCM_STANDARD_COEFS, &mut pcm_out);
                pcm_out.clear();
                let _ = decode_ima_adpcm_block(&buf, ch, spb, &mut pcm_out);
                if let Some(&b) = buf.first() {
                    let _ = alaw_to_pcm16(b);
                    let _ = mulaw_to_pcm16(b);
                }
            }
        })
        .expect("spawn 1 MiB stack thread");

    handle
        .join()
        .expect("1 MiB stack container fuzzer panicked");
}

#[test]
fn fuzz_1000_d2d1_matrix_input_xinput_abi_on_1mib_stack() {
    let handle = std::thread::Builder::new()
        .name("entry889-hle-d2d1-input-fuzz".to_owned())
        .stack_size(STACK_SIZE_1_MIB)
        .spawn(|| {
            let mut rng = SplitMix64::new(0x8890_0002_DEAD_C0DE);
            let xinput = XInputExtState::new();
            xinput.set_connected(0, true);

            for _ in 0..1_000usize {
                // Direct2D matrix math & invertibility consistency.
                let m = D2d1Matrix3x2F {
                    m11: rng.next_f32(),
                    m12: rng.next_f32(),
                    m21: rng.next_f32(),
                    m22: rng.next_f32(),
                    dx: rng.next_f32(),
                    dy: rng.next_f32(),
                };
                assert_eq!(m.is_invertible(), m.invert().is_some());
                let pt = D2d1Point2F {
                    x: rng.next_f32(),
                    y: rng.next_f32(),
                };
                let _ = m.transform_point(pt);
                let rot = D2d1Matrix3x2F::rotation(rng.next_f32(), pt);
                assert_eq!(rot.is_invertible(), rot.invert().is_some());
                let skew = D2d1Matrix3x2F::skew(rng.next_f32(), rng.next_f32(), pt);
                assert_eq!(skew.is_invertible(), skew.invert().is_some());
                let prod = m.multiply(&rot);
                assert_eq!(prod.is_invertible(), prod.invert().is_some());

                // XInput / GameInput math & normalization.
                let rx = rng.next_u64() as i16;
                let ry = rng.next_u64() as i16;
                let dz = rng.next_u64() as i16;
                let stick = normalize_thumbstick_circular(rx, ry, dz);
                assert!(stick.x.is_finite() && stick.y.is_finite() && stick.magnitude.is_finite());
                assert!((0.0..=1.0).contains(&stick.magnitude));

                let trig = normalize_trigger(rng.next_u64() as u8, rng.next_u64() as u8);
                assert!(trig.is_finite() && (0.0..=1.0).contains(&trig));

                let vib = XInputVibration::from_normalized_clamped(rng.next_f32(), rng.next_f32());
                let _ = vib.left_motor_speed;

                let gp = XInputGamepad {
                    buttons: rng.next_u64() as u16,
                    left_trigger: rng.next_u64() as u8,
                    right_trigger: rng.next_u64() as u8,
                    thumb_lx: rx,
                    thumb_ly: ry,
                    thumb_rx: rng.next_u64() as i16,
                    thumb_ry: rng.next_u64() as i16,
                };
                let gi = xinput_to_gameinput_gamepad(&gp);
                assert!(gi.left_trigger.is_finite() && gi.right_trigger.is_finite());

                // XInput ABI pointer validation with hostile low/high addresses.
                let slot = (rng.next_u64() % 8) as u32;
                let bad_addr: usize = match rng.next_u64() % 4 {
                    0 => 0,
                    1 => (rng.next_u64() as usize) & 0xFFFF,
                    2 => usize::MAX - ((rng.next_u64() as usize) & 0xFF),
                    _ => {
                        #[cfg(target_arch = "x86_64")]
                        {
                            0xFFFF_8000_0000_0000usize | ((rng.next_u64() as usize) & 0xFFFF)
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            0x1234
                        }
                    }
                };
                unsafe {
                    assert_eq!(
                        xinput.get_state(slot, bad_addr as *mut XINPUT_STATE),
                        ERROR_INVALID_PARAMETER
                    );
                    assert_eq!(
                        xinput.set_state(slot, bad_addr as *const XINPUT_VIBRATION),
                        ERROR_INVALID_PARAMETER
                    );
                }
            }
        })
        .expect("spawn 1 MiB stack thread");

    handle
        .join()
        .expect("1 MiB stack d2d1/input fuzzer panicked");
}
