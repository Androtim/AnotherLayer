//! Entry #836: M13 deep security/stability regression tests and 4x 1,000-case
//! deterministic fuzz harnesses for `al-core` (`crash_report`, `hash`, `lib`),
//! `evdev` / `evdev_device` / `evdev_map`, `input_win32`, and `audio_alsa` / `AudioSink`.

use al_core::{
    build_info, sanitize_crash_text, sanitize_path_or_label, sha256, sha256_hex, AlError,
    CompiledShaderHashEntry, CrashDiagnosticBundle, ErrorKind, FaultContext, FlightRecorder,
    HardwareProbeSummary, HostCpuFeatures, ProvenanceMetadata, RunKind, SubsystemDomain,
    TelemetryEvent, TelemetryValue, MAX_CRASH_BUNDLE_EVENTS, MAX_CRASH_BUNDLE_SHADERS,
    MAX_CRASH_EVENT_FIELDS, MAX_CRASH_LABEL_BYTES, MAX_CRASH_TEXT_BYTES,
};
use al_hle::audio_wasapi::{AudioSink, CaptureAudioSink, WASAPI_CHANNELS};
use al_hle::evdev::{
    parse_input_events, EvdevGamepadState, EvdevGamepadTracker, LinuxInputEvent,
    LINUX_INPUT_EVENT_BYTES, MAX_INPUT_EVENTS_PER_PARSE,
};
use al_hle::evdev_device::{
    capability_has_bit, is_gamepad, parse_capability_bitmap, EvdevStreamDecoder,
    MAX_CAPABILITY_BITMAP_WORDS,
};
use al_hle::evdev_map::{evdev_to_xinput, AxisRange, EvdevAxisRanges, EvdevCalibration};
use al_hle::input::{
    InputRuntime, XInputGamepad, XInputVibration, ERROR_DEVICE_NOT_CONNECTED, ERROR_SUCCESS,
    XINPUT_MAX_SLOTS,
};
use al_hle::input_win32::Win32XInputPoller;
use std::collections::BTreeMap;

/// Deterministic xorshift64* PRNG for reproducible fuzz harnesses.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_u16(&mut self) -> u16 {
        (self.next_u64() >> 48) as u16
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    fn next_i32(&mut self) -> i32 {
        self.next_u32() as i32
    }

    fn next_i16(&mut self) -> i16 {
        self.next_u16() as i16
    }

    fn range_usize(&mut self, max_exclusive: usize) -> usize {
        if max_exclusive == 0 {
            return 0;
        }
        (self.next_u64() as usize) % max_exclusive
    }

    fn fuzz_string(&mut self, max_len: usize) -> String {
        const POOL: &[char] = &[
            'a',
            'Z',
            '0',
            '9',
            '/',
            '\\',
            ':',
            '"',
            '\'',
            '\n',
            '\r',
            '\t',
            '\0',
            '\x07',
            '\x1f',
            '\x7f',
            ' ',
            '=',
            '{',
            '}',
            '[',
            ']',
            '<',
            '>',
            '\u{00e9}',
            '\u{2028}',
            '\u{2029}',
            '\u{1f680}',
        ];
        let len = self.range_usize(max_len.saturating_add(1));
        let mut s = String::with_capacity(len);
        match self.range_usize(5) {
            0 => s.push_str("C:\\Users\\alice\\AppData\\Local\\"),
            1 => s.push_str("/home/bob/.config/"),
            2 => s.push_str("\\\\server\\share\\"),
            3 => s.push_str("file:///Users/carol/"),
            _ => {}
        }
        for _ in 0..len {
            let idx = self.range_usize(POOL.len());
            s.push(POOL[idx]);
        }
        s
    }

    fn fuzz_f32(&mut self) -> f32 {
        match self.range_usize(10) {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            4 => 0.0,
            5 => f32::MAX,
            6 => f32::MIN,
            7 => f32::MIN_POSITIVE / 2.0,
            _ => f32::from_bits(self.next_u32()),
        }
    }

    fn fuzz_f64(&mut self) -> f64 {
        match self.range_usize(8) {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => -0.0,
            4 => 0.0,
            5 => 1.5,
            6 => -0.5,
            _ => f64::from_bits(self.next_u64()),
        }
    }
}

fn test_recorder(run_id: &str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        run_id,
        "AnotherLayer",
        "entry836-test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

#[test]
fn regression_al_core_crash_report_and_hash_hardening() {
    // 1. Core metadata & error formatting sanity.
    let info = build_info();
    assert_eq!(info.crate_name, "al-core");
    let err = AlError::new(ErrorKind::BudgetExhausted, "entry836", "cap reached");
    assert_eq!(err.kind(), ErrorKind::BudgetExhausted);
    assert!(err.to_string().contains("cap reached"));

    // 2. Zero-alloc SHA-256 FIPS 180-4 vectors and block boundary checks.
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(sha256(b"abc").len(), 32);

    // 3. Path/text truncation on multi-byte UTF-8 and control-char stripping.
    let huge_utf8 = "\u{1f680}".repeat(MAX_CRASH_TEXT_BYTES);
    let clean_text = sanitize_crash_text(&huge_utf8);
    assert!(clean_text.len() <= MAX_CRASH_TEXT_BYTES);

    let huge_label = format!("/home/alice/{}", "\u{00e9}".repeat(MAX_CRASH_LABEL_BYTES));
    let clean_label = sanitize_path_or_label(&huge_label);
    assert!(clean_label.len() <= MAX_CRASH_LABEL_BYTES);
    assert!(!clean_label.contains("alice"));

    let with_ctrl = "ok\0\x07\x1f\x7fend";
    let stripped = sanitize_crash_text(with_ctrl);
    assert_eq!(stripped, "okend");

    // 4. Bundle caps (events, shaders, fields) + non-finite floats + JSON escaping.
    let rec = test_recorder("C:\\Users\\alice\\run");
    let mut snap = rec.snapshot(16);
    snap.memory.pressure_0_1 = f64::NAN;
    for i in 0..(MAX_CRASH_BUNDLE_EVENTS + 32) {
        let mut fields = BTreeMap::new();
        for f in 0..(MAX_CRASH_EVENT_FIELDS + 10) {
            fields.insert(
                format!("k{f}"),
                if f == 0 {
                    TelemetryValue::F64(f64::INFINITY)
                } else {
                    TelemetryValue::U64(f as u64)
                },
            );
        }
        snap.recent_events.push(TelemetryEvent {
            seq: i as u64,
            timestamp_ns: i as u64,
            thread_tag: 1,
            domain: SubsystemDomain::Hle,
            kind: "ev".to_owned(),
            duration_us: None,
            message: format!("msg {i} \u{2028}\u{2029}\x7f"),
            fields,
        });
    }

    let shaders: Vec<_> = (0..(MAX_CRASH_BUNDLE_SHADERS + 20))
        .map(|i| CompiledShaderHashEntry {
            shader_name: format!("D:\\Users\\bob\\shader_{i}.spv"),
            stage: "Compute".to_owned(),
            key_sha256: "00".to_owned(),
            spirv_sha256: "11".to_owned(),
            cache_hit: i % 2 == 0,
            elapsed_us: i as u64,
        })
        .collect();

    let fault = FaultContext::new(
        0xC000_0005,
        "FAULT\x00\u{2028}",
        0x1000,
        0x10,
        0x1000,
        "C:\\Users\\alice\\mod.dll",
        1,
        "desc \"quoted\" \\ \u{2029}",
    );

    let bundle = CrashDiagnosticBundle::builder(&snap, fault)
        .with_hardware_probe(HardwareProbeSummary::default())
        .with_shader_hashes(shaders)
        .with_max_events(usize::MAX)
        .build();

    assert_eq!(bundle.recent_events.len(), MAX_CRASH_BUNDLE_EVENTS);
    assert_eq!(bundle.last_compiled_shaders.len(), MAX_CRASH_BUNDLE_SHADERS);
    assert_eq!(bundle.recent_events[0].fields.len(), MAX_CRASH_EVENT_FIELDS);
    assert_eq!(bundle.pressure_0_1, 0.0);

    let json = bundle.to_json();
    assert!(!json.contains("alice"));
    assert!(!json.contains("bob"));
    assert!(!json.contains('\u{2028}'));
    assert!(!json.contains('\u{2029}'));
    assert!(!json.contains('\x7f'));
    assert!(!json.contains("NaN"));
    assert!(!json.contains("inf"));
}

#[test]
fn regression_evdev_parsing_bitmaps_calibration_and_mapping() {
    // 1. Oversized input event buffer rejected cleanly.
    let too_many = vec![0u8; (MAX_INPUT_EVENTS_PER_PARSE + 1) * LINUX_INPUT_EVENT_BYTES];
    assert!(parse_input_events(&too_many).is_err());

    // 2. Oversized capability bitmap and signed tokens rejected cleanly.
    let huge_caps = "0 ".repeat(MAX_CAPABILITY_BITMAP_WORDS + 1);
    assert!(parse_capability_bitmap(&huge_caps).is_err());
    assert!(parse_capability_bitmap("+1").is_err());
    assert!(parse_capability_bitmap("-1").is_err());
    assert!(parse_capability_bitmap("0x10").is_err());

    // 3. Stream decoder handles fragmented chunks without growing unboundedly.
    let mut dec = EvdevStreamDecoder::new();
    let mut raw = vec![0u8; LINUX_INPUT_EVENT_BYTES * 3];
    raw[16..18].copy_from_slice(&1u16.to_le_bytes());
    let mut total = 0usize;
    for byte in &raw {
        total += dec.push(&[*byte]).len();
        assert!(dec.pending_bytes() < LINUX_INPUT_EVENT_BYTES);
    }
    assert_eq!(total, 3);
    assert_eq!(dec.pending_bytes(), 0);

    // 4. AxisRange extreme bounds, inverted ranges, and i32::MIN negation safety.
    let extreme = AxisRange {
        min: i32::MIN,
        max: i32::MAX,
    };
    assert!(extreme.is_valid());
    assert_eq!(extreme.map_stick(i32::MIN, false), i16::MIN);
    assert_eq!(extreme.map_stick(i32::MIN, true), i16::MAX);
    assert_eq!(extreme.map_stick(i32::MAX, false), i16::MAX);
    assert_eq!(extreme.map_stick(i32::MAX, true), i16::MIN);
    assert_eq!(extreme.map_trigger(i32::MIN), 0);
    assert_eq!(extreme.map_trigger(i32::MAX), 255);

    let inverted = AxisRange {
        min: i32::MAX,
        max: i32::MIN,
    };
    assert!(!inverted.is_valid());
    assert_eq!(inverted.map_stick(0, true), 0);
    assert_eq!(inverted.map_trigger(100), 0);

    let flat = AxisRange { min: 42, max: 42 };
    assert!(!flat.is_valid());
    assert_eq!(flat.map_stick(42, false), 0);
    assert_eq!(flat.map_trigger(42), 0);
}

#[test]
fn regression_input_win32_poller_rumble_and_slot_bounds() {
    let rec = test_recorder("entry836-win32-input");
    let runtime = InputRuntime::new();
    let poller = Win32XInputPoller::stub();

    // Out-of-range user indices must fail cleanly.
    assert_eq!(
        poller.forward_rumble(&runtime, XINPUT_MAX_SLOTS as u32),
        Err(ERROR_DEVICE_NOT_CONNECTED)
    );
    assert_eq!(
        poller.forward_rumble(&runtime, u32::MAX),
        Err(ERROR_DEVICE_NOT_CONNECTED)
    );

    // Failed rumble write must not poison the rumble cache: next poll must retry.
    let mut attempts = 0usize;
    let s1 = poller.poll_with_ops(
        &runtime,
        |slot| {
            if slot == 0 {
                Ok(XInputGamepad {
                    thumb_lx: i16::MIN,
                    thumb_ly: i16::MAX,
                    ..XInputGamepad::default()
                })
            } else {
                Err(ERROR_DEVICE_NOT_CONNECTED)
            }
        },
        |_slot, _vib| {
            attempts += 1;
            ERROR_DEVICE_NOT_CONNECTED
        },
    );
    assert_eq!(s1.connected_slots, 1);
    assert_eq!(s1.rumble_updates, 0);
    assert_eq!(attempts, 1);

    let s2 = poller.poll_with_ops(
        &runtime,
        |slot| {
            if slot == 0 {
                Ok(XInputGamepad::default())
            } else {
                Err(ERROR_DEVICE_NOT_CONNECTED)
            }
        },
        |_slot, _vib| {
            attempts += 1;
            ERROR_SUCCESS
        },
    );
    assert_eq!(s2.rumble_updates, 1);
    assert_eq!(attempts, 2);

    // Subsequent poll with unchanged vibration must not re-send.
    let s3 = poller.poll_with_ops(
        &runtime,
        |slot| {
            if slot == 0 {
                Ok(XInputGamepad::default())
            } else {
                Err(ERROR_DEVICE_NOT_CONNECTED)
            }
        },
        |_slot, _vib| {
            attempts += 1;
            ERROR_SUCCESS
        },
    );
    assert_eq!(s3.rumble_updates, 0);
    assert_eq!(attempts, 2);
    assert_eq!(rec.snapshot(8).rows_lost, 0);
}

#[test]
fn regression_audio_alsa_and_sink_hardening() {
    // Cross-platform AudioSink contract checks on CaptureAudioSink.
    let mut sink = CaptureAudioSink::new(0);
    assert_eq!(sink.channels(), WASAPI_CHANNELS);
    assert!(sink.write_stereo_f32(&[0.5]).is_err());
    assert_eq!(sink.write_stereo_f32(&[]).unwrap(), 0);
    // Capacity 0 clamps to 1 frame, so writing 2 frames accepts 1 and records 1 overrun.
    let written = sink
        .write_stereo_f32(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0])
        .unwrap();
    assert_eq!(written, 1);
    assert!(sink.overrun_count() >= 1);
    assert!(sink.peak_abs().is_finite());

    let mut sink8 = CaptureAudioSink::new(8);
    let written8 = sink8
        .write_stereo_f32(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0])
        .unwrap();
    assert_eq!(written8, 2);
    assert!(sink8.peak_abs().is_finite());

    #[cfg(target_os = "linux")]
    {
        use al_hle::audio_alsa::{
            execute_alsa_write_with, sanitize_stereo_f32_chunk, MAX_ALSA_WRITE_SAMPLES,
        };
        assert!(sanitize_stereo_f32_chunk(&[1.0]).is_err());
        assert!(sanitize_stereo_f32_chunk(&[]).unwrap().is_empty());
        let clean = sanitize_stereo_f32_chunk(&[
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            2.0,
            -2.0,
        ])
        .unwrap();
        assert_eq!(clean, vec![0.0, 0.0, 0.0, 0.0, 1.0, -1.0]);
        assert!(clean[3].is_sign_positive());

        let oversized = vec![0.1f32; MAX_ALSA_WRITE_SAMPLES + 64];
        assert_eq!(
            sanitize_stereo_f32_chunk(&oversized).unwrap().len(),
            MAX_ALSA_WRITE_SAMPLES
        );

        let mut frames_written = u64::MAX - 1;
        let mut underruns = u64::MAX;
        let got = execute_alsa_write_with(
            &[0.1, -0.1, 0.2, -0.2],
            &mut frames_written,
            &mut underruns,
            |_, _| 1_000_000,
            |_| 0,
        )
        .unwrap();
        assert_eq!(got, 2);
        assert_eq!(frames_written, u64::MAX);
    }
}

#[test]
fn fuzz_1000_al_core_crash_report_and_hash() {
    let mut rng = Rng::new(0x0836_C0DE_0001);
    for case in 0..1_000usize {
        let len = rng.range_usize(256);
        let mut bytes = vec![0u8; len];
        for b in &mut bytes {
            *b = rng.next_u8();
        }
        let digest = sha256(&bytes);
        let hex = sha256_hex(&bytes);
        assert_eq!(digest.len(), 32);
        assert_eq!(hex.len(), 64);
        assert!(hex.bytes().all(|b| b.is_ascii_hexdigit()));

        let raw_text = rng.fuzz_string(180);
        let clean_text = sanitize_crash_text(&raw_text);
        assert!(clean_text.len() <= MAX_CRASH_TEXT_BYTES);

        let raw_label = rng.fuzz_string(96);
        let clean_label = sanitize_path_or_label(&raw_label);
        assert!(clean_label.len() <= MAX_CRASH_LABEL_BYTES);

        let rec = test_recorder(&raw_label);
        let mut snap = rec.snapshot(8);
        snap.memory.pressure_0_1 = rng.fuzz_f64();
        let mut fields = BTreeMap::new();
        fields.insert(rng.fuzz_string(24), TelemetryValue::F64(rng.fuzz_f64()));
        fields.insert(
            rng.fuzz_string(24),
            TelemetryValue::Str(rng.fuzz_string(64)),
        );
        snap.recent_events.push(TelemetryEvent {
            seq: case as u64,
            timestamp_ns: rng.next_u64(),
            thread_tag: rng.next_u64(),
            domain: SubsystemDomain::Rhi,
            kind: rng.fuzz_string(32),
            duration_us: (case % 2 == 0).then(|| rng.next_u64()),
            message: raw_text,
            fields,
        });

        let fault = FaultContext::new(
            rng.next_u32(),
            rng.fuzz_string(32),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            raw_label,
            rng.next_u64(),
            rng.fuzz_string(80),
        );
        let bundle = CrashDiagnosticBundle::builder(&snap, fault)
            .with_max_events(rng.range_usize(16))
            .build();
        let json = bundle.to_json();
        assert!(json.starts_with('{') && json.ends_with("}\n"));
        assert!(!json.contains('\u{2028}'));
        assert!(!json.contains('\u{2029}'));
    }
}

#[test]
fn fuzz_1000_evdev_bitmaps_stream_and_mapping() {
    let mut rng = Rng::new(0x0836_E0DE_0002);
    let mut decoder = EvdevStreamDecoder::new();
    let mut tracker = EvdevGamepadTracker::new();

    for _ in 0..1_000usize {
        // Fuzz capability bitmaps and gamepad classifier.
        let word_count = rng.range_usize(12);
        let mut cap_text = String::new();
        for w in 0..word_count {
            if w > 0 {
                cap_text.push(' ');
            }
            if rng.range_usize(10) == 0 {
                cap_text.push_str(&rng.fuzz_string(8));
            } else {
                cap_text.push_str(&format!("{:x}", rng.next_u64()));
            }
        }
        if let Ok(key_words) = parse_capability_bitmap(&cap_text) {
            let abs_words = [rng.next_u64(), rng.next_u64()];
            let _ = capability_has_bit(&key_words, rng.next_u16());
            let _ = is_gamepad(&key_words, &abs_words);
        }

        // Fuzz raw input_event parsing and stream decoder framing.
        let byte_len = rng.range_usize(LINUX_INPUT_EVENT_BYTES * 4 + 17);
        let mut chunk = vec![0u8; byte_len];
        for b in &mut chunk {
            *b = rng.next_u8();
        }
        let _ = parse_input_events(&chunk);
        for ev in decoder.push(&chunk) {
            let _ = tracker.apply(&ev);
        }
        assert!(decoder.pending_bytes() < LINUX_INPUT_EVENT_BYTES);

        // Also feed synthetic structured events directly.
        let ev = LinuxInputEvent {
            time_sec: rng.next_u64() as i64,
            time_usec: rng.next_u64() as i64,
            event_type: rng.next_u16() % 5,
            code: rng.next_u16(),
            value: rng.next_i32(),
        };
        let _ = tracker.apply(&ev);

        // Fuzz AxisRange normalization and XInput mapping.
        let ranges = EvdevAxisRanges {
            stick: AxisRange {
                min: rng.next_i32(),
                max: rng.next_i32(),
            },
            trigger: AxisRange {
                min: rng.next_i32(),
                max: rng.next_i32(),
            },
        };
        let _ = ranges
            .stick
            .map_stick(rng.next_i32(), rng.next_u8() & 1 == 1);
        let _ = ranges.trigger.map_trigger(rng.next_i32());

        let state = EvdevGamepadState {
            buttons: rng.next_u16(),
            left_x: rng.next_i32(),
            left_y: rng.next_i32(),
            right_x: rng.next_i32(),
            right_y: rng.next_i32(),
            left_trigger: rng.next_i32(),
            right_trigger: rng.next_i32(),
            hat_x: rng.next_i32(),
            hat_y: rng.next_i32(),
        };
        let _ = evdev_to_xinput(&state, &ranges);
        let _ = EvdevCalibration::default().map(&tracker.state());
    }
}

#[test]
fn fuzz_1000_input_win32_poller_and_rumble() {
    let mut rng = Rng::new(0x0836_1132_0003);
    let rec = test_recorder("entry836-fuzz-win32-input");
    let runtime = InputRuntime::new();
    let poller = Win32XInputPoller::stub();

    for _ in 0..1_000usize {
        // Randomly update target vibration on in-range and out-of-range slots.
        let target_slot = match rng.range_usize(6) {
            0..=3 => rng.range_usize(XINPUT_MAX_SLOTS) as u32,
            4 => XINPUT_MAX_SLOTS as u32,
            _ => u32::MAX,
        };
        let _ = runtime.xinput_set_state(target_slot, rng.next_u32(), rng.next_u32(), &rec);
        let _ = poller.forward_rumble(&runtime, target_slot);

        let connected_bits = rng.next_u8();
        let rumble_ok_bits = rng.next_u8();
        let gp_template = XInputGamepad {
            buttons: rng.next_u16(),
            left_trigger: rng.next_u8(),
            right_trigger: rng.next_u8(),
            thumb_lx: rng.next_i16(),
            thumb_ly: rng.next_i16(),
            thumb_rx: rng.next_i16(),
            thumb_ry: rng.next_i16(),
        };

        let summary = poller.poll_with_ops(
            &runtime,
            |slot| {
                if (connected_bits >> slot) & 1 != 0 {
                    Ok(gp_template)
                } else {
                    Err(ERROR_DEVICE_NOT_CONNECTED)
                }
            },
            |slot, _vib: XInputVibration| {
                if (rumble_ok_bits >> slot) & 1 != 0 {
                    ERROR_SUCCESS
                } else {
                    ERROR_DEVICE_NOT_CONNECTED
                }
            },
        );
        assert!(summary.connected_slots <= XINPUT_MAX_SLOTS);
        assert!(summary.updated_slots <= summary.connected_slots);
        assert!(summary.rumble_updates <= summary.connected_slots);
        let _ = runtime.xinput_get_state(target_slot, &rec);
    }
}

#[test]
fn fuzz_1000_audio_alsa_and_stereo_sink() {
    let mut rng = Rng::new(0x0836_A15A_0004);
    let mut sink = CaptureAudioSink::new(512);
    #[cfg(target_os = "linux")]
    let mut alsa_frames: u64 = 0;
    #[cfg(target_os = "linux")]
    let mut alsa_underruns: u64 = 0;

    for _ in 0..1_000usize {
        let len = rng.range_usize(129);
        let mut samples = Vec::with_capacity(len);
        for _ in 0..len {
            samples.push(rng.fuzz_f32());
        }
        let sink_res = sink.write_stereo_f32(&samples);
        if len % WASAPI_CHANNELS != 0 {
            assert!(sink_res.is_err());
        } else {
            assert!(sink_res.is_ok());
        }
        assert!(sink.peak_abs().is_finite());

        #[cfg(target_os = "linux")]
        {
            use al_hle::audio_alsa::execute_alsa_write_with;
            use std::ffi::{c_int, c_long};

            let mode = rng.range_usize(6);
            let mut attempt = 0usize;
            let res = execute_alsa_write_with(
                &samples,
                &mut alsa_frames,
                &mut alsa_underruns,
                |clean, frames| {
                    assert!(clean
                        .iter()
                        .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
                    attempt += 1;
                    match mode {
                        0 => frames as c_long,
                        1 => (frames / 2) as c_long,
                        2 => -11,                 // -EAGAIN
                        3 if attempt == 1 => -32, // -EPIPE then succeed
                        3 => frames as c_long,
                        4 => c_long::MIN,
                        _ => (frames as c_long).saturating_add(1000),
                    }
                },
                |_err_code: c_int| {
                    if mode == 4 {
                        -1
                    } else {
                        0
                    }
                },
            );
            if len % WASAPI_CHANNELS != 0 {
                assert!(res.is_err());
            } else if let Ok(written) = res {
                assert!(written <= len / WASAPI_CHANNELS);
            }
        }
    }
}
