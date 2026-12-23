//! Entry #774 M13 hardening regression tests and 3x 1,000-case deterministic fuzz harnesses
//! covering `external_exec`, `linux_abi`, `full_com_boot`, and `d3d12_com_boot`.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_loader::Pe64Image;
use al_runtime::d3d12_com_boot::{build_d3d12_com_guest_pe64, D3d12ComReport, D3d12ComRunOutput};
use al_runtime::external_exec::{
    find_exec_slack_rva, inspect_external_pe64_bytes, is_linux_hle_supported_symbol,
    parse_guest_args_string, sanitize_vmem_protect,
};
use al_runtime::full_com_boot::{build_full_com_dxbc_guest_pe64, FullComReport, FullComRunOutput};
use std::path::Path;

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

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    fn gen_bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        let mut buf = Vec::with_capacity(len);
        while buf.len() < len {
            let v = self.next_u64().to_le_bytes();
            let take = (len - buf.len()).min(8);
            buf.extend_from_slice(&v[..take]);
        }
        buf
    }

    fn gen_adversarial_string(&mut self, max_len: usize) -> String {
        const ALPHABET: &[u8] = b"abcXYZ0123456789\"'\\\n\r\t\x00\x01\x1f/ :;,.!@#%^&*()[]{}<>-_=+";
        let len = self.next_usize(max_len + 1);
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            let b = ALPHABET[self.next_usize(ALPHABET.len())];
            out.push(b as char);
        }
        out
    }

    fn mutate_bytes(&mut self, base: &[u8]) -> Vec<u8> {
        let mut buf = base.to_vec();
        let ops = 1 + self.next_usize(12);
        for _ in 0..ops {
            match self.next_usize(5) {
                0 if !buf.is_empty() => {
                    let idx = self.next_usize(buf.len());
                    buf[idx] ^= (1u8) << (self.next_usize(8));
                }
                1 if !buf.is_empty() => {
                    let idx = self.next_usize(buf.len());
                    buf[idx] = self.next_u32() as u8;
                }
                2 if buf.len() >= 4 => {
                    let idx = self.next_usize(buf.len() - 3);
                    let interesting = [
                        0u32,
                        1,
                        0xFFFF,
                        0x7FFF_FFFF,
                        0x8000_0000,
                        0xFFFF_F000,
                        u32::MAX,
                    ];
                    let val = interesting[self.next_usize(interesting.len())];
                    buf[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
                }
                3 if !buf.is_empty() => {
                    let new_len = self.next_usize(buf.len());
                    buf.truncate(new_len);
                }
                _ => {
                    let extra = self.gen_bytes(64);
                    buf.extend_from_slice(&extra);
                }
            }
        }
        buf
    }
}

fn make_test_snapshot() -> al_core::TelemetrySnapshot {
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry774-fuzz",
        "AnotherLayer",
        "0.1.0",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    rec.snapshot(8)
}

fn make_full_com_output(
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    device_name: String,
    ssim: f64,
    rms: f32,
) -> FullComRunOutput {
    FullComRunOutput {
        report: FullComReport {
            live_gpu: false,
            gpu_device_name: device_name.clone(),
            guest_abi: "abi\"\\\n\t\x07".to_owned(),
            exit_code: 0,
            preferred_base: 0x1_4000_0000,
            actual_base: 0x1_4001_0000,
            reloc_delta: 0x1_0000,
            relocs_applied: 1,
            wx_violations: 0,
            d3d12_live_com_objects: 0,
            d3d12_total_com_created: 15,
            d3d12_total_com_released: 15,
            audio_input_live_com_objects: 0,
            audio_input_total_com_created: 5,
            audio_input_total_com_released: 5,
            dxbc_shaders_lowered: 4,
            dxbc_cache_misses: 2,
            dxbc_cache_hits: 2,
            draws_executed: 1,
            barriers_translated: 2,
            present_count: 1,
            width,
            height,
            ssim,
            validation_errors: 0,
            depth_inversions: 0,
            gpu_time_us: 100,
            framebuffer_fnv1a_hex: "dead\"beef".to_owned(),
            audio_sample_rate_hz: 48_000,
            audio_samples_played: 480,
            audio_underruns: 0,
            audio_rms_left: rms,
            audio_rms_right: rms,
            audio_peak_abs: rms,
            gameinput_kind: 1,
            gameinput_buttons: 0,
            gameinput_right_trigger: rms,
            gameinput_right_thumb_y: rms,
            gameinput_ordinal_1_resolved: true,
            rows_lost: 0,
            wall_time_us: 10,
            vk_api_version: "1.4\"0".to_owned(),
            vk_vendor_id: 0x10DE,
            vk_device_id: 0x2803,
            vk_luid_hex: "00\\11".to_owned(),
            shader_wave_mode: "Wave32\n".to_owned(),
            host_os: "test\ros".to_owned(),
            queried_vram_budget_bytes: 0,
            d3d12_device_name: Some(device_name),
            d3d12_luid_hex: Some("aa\"bb".to_owned()),
            d3d12_shader_model: Some("6.7\t".to_owned()),
            d3d12_dxr_tier: Some(3),
            d3d12_budget_bytes: 0,
            d3d12_usage_bytes: 0,
        },
        snapshot: make_test_snapshot(),
        framebuffer_rgba8: rgba,
    }
}

fn make_d3d12_com_output(device_name: String, ssim: f64, render_ms: f64) -> D3d12ComRunOutput {
    D3d12ComRunOutput {
        report: D3d12ComReport {
            exit_code: 0,
            reloc_delta: 0,
            relocs_applied: 1,
            total_bound_imports: 8,
            adapter_name: device_name.clone(),
            dedicated_vram_bytes: 0,
            queried_vram_budget_bytes: 0,
            live_com_objects: 0,
            total_com_created: 15,
            total_com_released: 15,
            draws_executed: 1,
            barriers_translated: 2,
            command_lists_executed: 1,
            present_count: 1,
            resize_count: 1,
            fence_signals: 1,
            width: 1280,
            height: 720,
            gpu_device_name: device_name.clone(),
            vk_api_version: "1.4.0".to_owned(),
            vk_luid_hex: "0011223344556677".to_owned(),
            shader_wave_mode: "Wave32".to_owned(),
            validation_errors: 0,
            gpu_ssim: ssim,
            render_time_ms: render_ms,
            wx_violations: 0,
            total_hle_events: 0,
            rows_lost: 0,
            host_os: "test".to_owned(),
            guest_abi: "test".to_owned(),
            live_gpu_backed: false,
            png_saved_path: Some("C:\\tmp\\\"out\".png".to_owned()),
        },
        snapshot: make_test_snapshot(),
        rgba8: Vec::new(),
        d3d12_device_name: Some(device_name),
        d3d12_luid_hex: None,
        d3d12_shader_model: None,
        d3d12_dxr_tier: None,
        d3d12_budget_bytes: 0,
        d3d12_usage_bytes: 0,
        vk_vendor_id: 0x10DE,
        vk_device_id: 0x2803,
    }
}

#[test]
fn regression_external_exec_sanitize_vmem_protect_strips_rwx_and_wcx_with_modifiers() {
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
    const PAGE_GUARD: u32 = 0x100;
    const PAGE_NOCACHE: u32 = 0x200;
    const PAGE_WRITECOMBINE: u32 = 0x400;

    assert_eq!(
        sanitize_vmem_protect(PAGE_EXECUTE_READWRITE),
        PAGE_READWRITE
    );
    assert_eq!(
        sanitize_vmem_protect(PAGE_EXECUTE_WRITECOPY),
        PAGE_READWRITE
    );
    assert_eq!(
        sanitize_vmem_protect(PAGE_EXECUTE_READWRITE | PAGE_GUARD),
        PAGE_READWRITE | PAGE_GUARD
    );
    assert_eq!(
        sanitize_vmem_protect(PAGE_EXECUTE_WRITECOPY | PAGE_NOCACHE | PAGE_WRITECOMBINE),
        PAGE_READWRITE | PAGE_NOCACHE | PAGE_WRITECOMBINE
    );
    assert_eq!(sanitize_vmem_protect(PAGE_EXECUTE_READ), PAGE_EXECUTE_READ);
    assert_eq!(
        sanitize_vmem_protect(PAGE_READONLY | PAGE_GUARD),
        PAGE_READONLY | PAGE_GUARD
    );
}

#[test]
fn regression_external_exec_find_exec_slack_rva_handles_bounds_and_alignment() {
    let pe_bytes = build_d3d12_com_guest_pe64();
    let pe = Pe64Image::parse(&pe_bytes).expect("valid synthetic PE64");

    // Empty and truncated mapped buffers must return None without panicking.
    assert_eq!(find_exec_slack_rva(&pe, &[]), None);
    assert_eq!(find_exec_slack_rva(&pe, &[0u8; 0x100]), None);
    assert_eq!(find_exec_slack_rva(&pe, &[0u8; 0x1040]), None);

    // Full mapped buffer with 256-byte 0xCC cave in `.text` yields a 16-byte aligned RVA.
    let mut mapped = vec![0x90u8; pe.optional.size_of_image as usize];
    for b in &mut mapped[0x1200..0x1300] {
        *b = 0xCC;
    }
    let slack = find_exec_slack_rva(&pe, &mapped).expect("aligned slack cave");
    assert_eq!(slack % 16, 0);
    assert!(slack >= 0x1200 && slack + 96 <= 0x1300);
}

#[test]
fn regression_com_boot_trace_json_escapes_strings_and_sanitizes_nonfinite_floats() {
    let full = make_full_com_output(
        2,
        2,
        vec![0u8; 16],
        "Evil \"GPU\" \\ \n\t\x01".to_owned(),
        f64::NAN,
        f32::INFINITY,
    );
    let full_json = full.to_trace_json();
    assert!(!full_json.contains("NaN"), "JSON must not contain NaN");
    assert!(!full_json.contains("inf"), "JSON must not contain inf");
    assert!(full_json.contains(r#"Evil \"GPU\" \\ "#) || full_json.contains(r#"\"GPU\""#));
    assert!(!full_json.contains('\x01'));

    let d3d = make_d3d12_com_output(
        "Adapter \"X\" \\ \n".to_owned(),
        f64::NEG_INFINITY,
        f64::NAN,
    );
    let d3d_json = d3d.to_trace_json();
    assert!(!d3d_json.contains("NaN"));
    assert!(!d3d_json.contains("inf"));
    assert!(d3d_json.contains(r#"\"X\""#));
}

#[test]
fn regression_full_com_write_png_validates_dimensions_and_buffer_len() {
    let bad_zero = make_full_com_output(0, 0, Vec::new(), "sim".to_owned(), 1.0, 0.5);
    assert!(bad_zero
        .write_png(Path::new("should_not_be_created.png"))
        .is_err());

    let bad_overflow =
        make_full_com_output(u32::MAX, u32::MAX, vec![0u8; 4], "sim".to_owned(), 1.0, 0.5);
    assert!(bad_overflow
        .write_png(Path::new("should_not_be_created.png"))
        .is_err());

    let bad_mismatch = make_full_com_output(4, 4, vec![0u8; 8], "sim".to_owned(), 1.0, 0.5);
    assert!(bad_mismatch
        .write_png(Path::new("should_not_be_created.png"))
        .is_err());

    let good = make_full_com_output(2, 2, vec![255u8; 16], "sim".to_owned(), 1.0, 0.5);
    let out_path = std::env::temp_dir().join(format!(
        "entry774_full_com_write_png_{}.png",
        std::process::id()
    ));
    good.write_png(&out_path).expect("valid 2x2 PNG write");
    let png_bytes = std::fs::read(&out_path).expect("read written PNG");
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    let _ = std::fs::remove_file(&out_path);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn regression_linux_abi_overflow_and_bounds_guards_no_panic() {
    use al_loader::{ImageTlsDirectory64, StaticTlsPlan};
    use al_runtime::linux_abi::{
        count_rwx_mappings_in_maps_text, linux_mprotect_range, parse_proc_maps_perms_in_text,
        register_guard_pages, unregister_guard_pages, GuestPeb, GuestStaticTlsTemplate, GuestTeb,
        LinuxVmMapping, LinuxVmProt,
    };

    // Previously panicked in `next_multiple_of(PAGE_SIZE)` for ranges near usize::MAX / u64::MAX.
    assert!(linux_mprotect_range(u64::MAX - 16, 16, LinuxVmProt::ReadOnly).is_err());
    assert!(linux_mprotect_range(u64::MAX - 4095, 1, LinuxVmProt::ReadOnly).is_err());
    assert!(register_guard_pages(u64::MAX - 16, 16, LinuxVmProt::ReadWrite).is_err());
    assert!(register_guard_pages(0x1000_0000, 4096 * 5000, LinuxVmProt::ReadWrite).is_err());
    unregister_guard_pages(u64::MAX - 16, 16);
    unregister_guard_pages(u64::MAX, usize::MAX);

    // `map_shared_fd_aligned` rejects negative/overflowing offset and invalid fd.
    assert!(
        LinuxVmMapping::map_shared_fd_aligned(None, -1, 0, 4096, 4096, LinuxVmProt::ReadOnly)
            .is_err()
    );
    assert!(LinuxVmMapping::map_shared_fd_aligned(
        None,
        3,
        u64::MAX - 4095,
        4096,
        4096,
        LinuxVmProt::ReadOnly
    )
    .is_err());
    assert!(LinuxVmMapping::create_anon_shared_file(usize::MAX).is_err());

    // `GuestPeb::new` caps oversized UTF-16 strings while preserving `Length + 2 == MaximumLength`.
    let huge = "A".repeat(100_000);
    let peb = GuestPeb::new(0x1_4000_0000, &huge, &huge, 0x1000);
    let params_ptr = peb.process_parameters_address() as usize
        as *const al_runtime::linux_abi::RtlUserProcessParameters64;
    let params = unsafe { &*params_ptr };
    assert_eq!(params.image_path_name.length, 65_532);
    assert_eq!(params.image_path_name.maximum_length, 65_534);
    assert_eq!(params.command_line.length, 65_532);
    assert_eq!(params.command_line.maximum_length, 65_534);

    // Oversized static TLS zero-fill is cleanly rejected instead of attempting a 4 GiB alloc.
    let huge_tls_plan = StaticTlsPlan {
        directory: ImageTlsDirectory64 {
            start_address_of_raw_data: 0,
            end_address_of_raw_data: 0,
            address_of_index: 0,
            address_of_callbacks: 0,
            size_of_zero_fill: u32::MAX,
            characteristics: 0,
        },
        template_data: vec![1, 2, 3, 4],
        zero_fill_bytes: u32::MAX,
        index_rva: None,
        callback_vas: Vec::new(),
        callback_rvas: Vec::new(),
    };
    let tmpl = GuestStaticTlsTemplate::from_plan(&huge_tls_plan, 0);
    assert!(GuestTeb::install_with_context(None, Some(&tmpl)).is_err());

    // Malformed inverted `/proc/self/maps` ranges are ignored safely.
    let weird_maps = "2000-1000 rwxp 00000000 00:00 0\n3000-4000 rwxp 00000000 00:00 0\n";
    assert_eq!(
        count_rwx_mappings_in_maps_text(weird_maps, &[(0x1500, 0x100)]),
        0
    );
    assert_eq!(
        count_rwx_mappings_in_maps_text(weird_maps, &[(0x3000, 0x1000)]),
        1
    );
    assert_eq!(parse_proc_maps_perms_in_text(weird_maps, 0x1500), None);
    assert_eq!(
        parse_proc_maps_perms_in_text(weird_maps, 0x3500).as_deref(),
        Some("rwxp")
    );
}

#[test]
fn fuzz_1000_external_exec_pe64_inspect_args_and_wx_helpers() {
    let mut rng = SplitMix64::new(0xE774_0001_5EED_CAFE);
    let seed_a = build_d3d12_com_guest_pe64();
    let seed_b = build_full_com_dxbc_guest_pe64();

    for case in 0..1000usize {
        let pe_bytes = match case % 4 {
            0 => rng.mutate_bytes(&seed_a),
            1 => rng.mutate_bytes(&seed_b),
            2 => rng.gen_bytes(512),
            _ => {
                let mut m = rng.mutate_bytes(&seed_a);
                m.truncate(rng.next_usize(m.len().min(4096) + 1));
                m
            }
        };
        let bin_name = rng.gen_adversarial_string(64);
        let passthrough = (rng.next_u32() & 1) != 0;

        if let Ok(insp) = inspect_external_pe64_bytes(&pe_bytes, &bin_name, passthrough) {
            let summary = insp.format_summary();
            let json = insp.to_json();
            let _missing = insp.missing_import_summary();
            assert!(summary.contains("AnotherLayer External PE64 Compatibility Audit"));
            assert!(json.starts_with('{') && json.trim_end().ends_with('}'));
        }

        if let Ok(pe) = Pe64Image::parse(&pe_bytes) {
            let mapped = rng.gen_bytes(256);
            let _ = find_exec_slack_rva(&pe, &mapped);
        }

        let raw_args = rng.gen_adversarial_string(128);
        let parsed = parse_guest_args_string(&raw_args);
        assert!(parsed.len() <= raw_args.len() + 1);

        let prot = rng.next_u32();
        let clean = sanitize_vmem_protect(prot);
        let base = clean & 0xFF;
        assert_ne!(base, 0x40, "RWX must never survive sanitize_vmem_protect");
        assert_ne!(base, 0x80, "WCX must never survive sanitize_vmem_protect");

        let dll = rng.gen_adversarial_string(32);
        let sym = rng.gen_adversarial_string(32);
        let _ = is_linux_hle_supported_symbol(&dll, &sym);
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn fuzz_1000_linux_abi_vm_guard_peb_and_maps_parser() {
    use al_loader::{ImageTlsDirectory64, StaticTlsPlan};
    use al_runtime::linux_abi::{
        count_rwx_mappings_in_maps_text, linux_mprotect_range, parse_proc_maps_perms_in_text,
        register_guard_pages, unregister_guard_pages, GuestPeb, GuestStaticTlsTemplate,
        LinuxVmMapping, LinuxVmProt,
    };

    let mut rng = SplitMix64::new(0xE774_0002_11AA_BEEF);
    for case in 0..1000usize {
        let win_prot = rng.next_u32();
        let (vm_prot, _has_guard) = LinuxVmProt::from_win32_wx(win_prot);
        let posix = vm_prot.to_posix();
        assert_ne!(posix & 0x6, 0x6, "LinuxVmProt must never grant W+X");

        // Fuzz `/proc/self/maps` parsers with adversarial lines and extreme ranges.
        let maps_line = if case % 3 == 0 {
            format!(
                "{:x}-{:x} {} 00000000 00:00 0 [fuzz]\n",
                rng.next_u64(),
                rng.next_u64(),
                ["r--p", "rw-p", "r-xp", "rwxp", "---p", "bad"][rng.next_usize(6)]
            )
        } else {
            rng.gen_adversarial_string(160)
        };
        let ranges = [
            (rng.next_u64(), rng.next_u64() as usize),
            (
                u64::MAX - rng.next_u64() % 8192,
                (rng.next_u32() as usize) % 16384,
            ),
        ];
        let _ = count_rwx_mappings_in_maps_text(&maps_line, &ranges);
        let _ = parse_proc_maps_perms_in_text(&maps_line, rng.next_u64());

        // Fuzz `GuestPeb::new` with adversarial strings.
        if case % 10 == 0 {
            let img_path = rng.gen_adversarial_string(256);
            let cmdline = rng.gen_adversarial_string(256);
            let peb = GuestPeb::new(rng.next_u64(), &img_path, &cmdline, rng.next_u64());
            let params_ptr = peb.process_parameters_address() as usize
                as *const al_runtime::linux_abi::RtlUserProcessParameters64;
            let params = unsafe { &*params_ptr };
            assert!(params.image_path_name.length < params.image_path_name.maximum_length);
            assert!(params.command_line.length < params.command_line.maximum_length);
        }

        // Fuzz `GuestStaticTlsTemplate::from_plan` alignment decoding.
        let plan = StaticTlsPlan {
            directory: ImageTlsDirectory64 {
                start_address_of_raw_data: rng.next_u64(),
                end_address_of_raw_data: rng.next_u64(),
                address_of_index: rng.next_u64(),
                address_of_callbacks: rng.next_u64(),
                size_of_zero_fill: rng.next_u32(),
                characteristics: rng.next_u32(),
            },
            template_data: Vec::new(),
            zero_fill_bytes: rng.next_u32(),
            index_rva: None,
            callback_vas: Vec::new(),
            callback_rvas: Vec::new(),
        };
        let tmpl = GuestStaticTlsTemplate::from_plan(&plan, rng.next_u32());
        assert!(tmpl.alignment.is_power_of_two());
        assert!((16..=4096).contains(&tmpl.alignment));

        // Fuzz overflow/invalid guards on VM and guard-page helpers.
        let high_addr = u64::MAX - (rng.next_u64() % 8192);
        let size = 1 + (rng.next_usize(16_384));
        unregister_guard_pages(high_addr, size);
        let _ = linux_mprotect_range(high_addr, size, vm_prot);
        let _ = register_guard_pages(high_addr, size, vm_prot);
        let _ =
            LinuxVmMapping::map_shared_fd_aligned(None, -1, rng.next_u64(), size, 4096, vm_prot);
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
#[test]
fn fuzz_1000_linux_abi_vm_guard_peb_and_maps_parser() {
    // On non-Linux hosts `linux_abi` is cfg-gated out; exercise 1,000 adversarial cases across
    // the shared Win64 ABI protection sanitizer, Linux HLE table lookup, and diagnostics parsers.
    use al_runtime::diagnostics::{
        pe_arch_diagnostic, redact_and_sanitize_diagnostic, validate_cli_path,
    };

    let mut rng = SplitMix64::new(0xE774_0002_11AA_BEEF);
    for _ in 0..1000usize {
        let prot = rng.next_u32();
        let clean = sanitize_vmem_protect(prot);
        assert_ne!(clean & 0xFF, 0x40);
        assert_ne!(clean & 0xFF, 0x80);

        let raw = rng.gen_bytes(256);
        let _ = pe_arch_diagnostic(&raw);

        let txt = rng.gen_adversarial_string(128);
        let _ = redact_and_sanitize_diagnostic(&txt);
        let _ = validate_cli_path("--exec", &txt);
        let _ = is_linux_hle_supported_symbol("kernel32.dll", &txt);
    }
}

#[test]
fn fuzz_1000_com_boot_pe64_mutations_and_trace_json() {
    let mut rng = SplitMix64::new(0xE774_0003_C0DE_1234);
    let full_seed = build_full_com_dxbc_guest_pe64();
    let d3d_seed = build_d3d12_com_guest_pe64();

    // Baseline seeds must always parse cleanly.
    assert!(Pe64Image::parse(&full_seed).is_ok());
    assert!(Pe64Image::parse(&d3d_seed).is_ok());

    let floats_64 = [
        0.0f64,
        1.0,
        -1.0,
        0.999999,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let floats_32 = [
        0.0f32,
        0.75,
        -0.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];

    for case in 0..1000usize {
        let mutated = if case % 2 == 0 {
            rng.mutate_bytes(&full_seed)
        } else {
            rng.mutate_bytes(&d3d_seed)
        };
        let _ = Pe64Image::parse(&mutated);
        let _ = inspect_external_pe64_bytes(&mutated, "com_boot_fuzz.exe", (case & 1) == 0);

        let dev_name = rng.gen_adversarial_string(64);
        let ssim = floats_64[rng.next_usize(floats_64.len())];
        let rms = floats_32[rng.next_usize(floats_32.len())];
        let w = [0u32, 1, 2, u32::MAX][rng.next_usize(4)];
        let h = [0u32, 1, 2, u32::MAX][rng.next_usize(4)];

        let full_out = make_full_com_output(w, h, Vec::new(), dev_name.clone(), ssim, rms);
        let full_json = full_out.to_trace_json();
        assert!(full_json.starts_with('{') && full_json.trim_end().ends_with('}'));
        assert!(!full_json.contains("NaN"));
        assert!(!full_json.contains("inf"));
        assert!(full_out
            .write_png(Path::new("entry774_never_written.png"))
            .is_err());

        let render_ms = floats_64[rng.next_usize(floats_64.len())];
        let d3d_out = make_d3d12_com_output(dev_name, ssim, render_ms);
        let d3d_json = d3d_out.to_trace_json();
        assert!(d3d_json.starts_with('{') && d3d_json.trim_end().ends_with('}'));
        assert!(!d3d_json.contains("NaN"));
        assert!(!d3d_json.contains("inf"));
    }
}
