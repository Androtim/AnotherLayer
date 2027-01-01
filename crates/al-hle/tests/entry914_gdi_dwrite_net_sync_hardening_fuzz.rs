//! Entry #914: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-hle` GDI/GDI+/DirectWrite and Async-IO/WinHTTP/Winsock/WebSocket/Sync paths.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::async_io::{AsyncIoManager, IoCompletionPortHandle, MAX_OVERLAPPED_READ_BYTES};
use al_hle::d3d12_com::{Guid, E_INVALIDARG, E_POINTER, IID_IUNKNOWN, S_OK};
use al_hle::dwrite_com::{
    analyze_sfnt_header, hle_dwrite_create_factory, live_dwrite_com_object_count, parse_sfnt_font,
    IID_IDWRITE_FACTORY,
};
use al_hle::threading::ThreadingRuntime;
use al_hle::vfs::VfsRouter;
use al_hle::websocket::{self, Decoder as WsDecoder, Encoder as WsEncoder};
use al_hle::win64_os_ext::gdi_framebuffer::{
    encode_png_rgb_from_xrgb, encode_ppm_from_xrgb, parse_dib_info, GdiFramebufferStore,
};
use al_hle::win64_os_ext::gdi_raster::{
    draw_edge, draw_focus_rect, draw_frame_control, draw_line, draw_text_in_rect, BDR_RAISEDOUTER,
    BF_BOTTOM, BF_LEFT, BF_RIGHT, BF_TOP, CLR_BLACK, CLR_WHITE, DFCS_BUTTONCHECK, DFC_BUTTON,
    DT_CENTER,
};
use al_hle::win64_os_ext::gdiplus_vec::{
    hle_gdip_add_path_beziers, hle_gdip_add_path_polygon, hle_gdip_create_from_hdc,
    hle_gdip_create_matrix2, hle_gdip_create_path, hle_gdip_create_pen1,
    hle_gdip_create_solid_fill, hle_gdip_delete_brush, hle_gdip_delete_graphics,
    hle_gdip_delete_matrix, hle_gdip_delete_path, hle_gdip_delete_pen, hle_gdip_draw_path,
    hle_gdip_fill_path, hle_gdip_get_matrix_elements, hle_gdip_rotate_world_transform,
    hle_gdip_scale_world_transform, hle_gdip_set_clip_rect, hle_gdip_set_world_transform,
    hle_gdip_translate_world_transform, GpPointF,
};
use al_hle::win64_os_ext::winhttp_ext::{
    parse_http11_response_bytes, parse_utf16_url, WinHttpState, URL_COMPONENTSW,
    WINHTTP_ACCESS_TYPE_NO_PROXY,
};
use al_hle::winsock_sandbox::{
    parse_sockaddr_un_path, write_sockaddr_un_path, SandboxSockAddr, WinsockSandbox, AF_INET,
    AF_UNIX, INVALID_SOCKET, IPPROTO_TCP, SOCKET_ERROR, SOCK_STREAM, WINSOCK_VERSION_2_2,
    WSAEHOSTUNREACH,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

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

    fn next_i32(&mut self) -> i32 {
        self.next_u32() as i32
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
        "entry914",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

#[cfg(target_arch = "x86_64")]
type FnIUnknownQi = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type FnIUnknownQi = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;

#[cfg(target_arch = "x86_64")]
type FnIUnknownAddRef = unsafe extern "win64" fn(*mut c_void) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type FnIUnknownAddRef = unsafe extern "system" fn(*mut c_void) -> u32;

#[cfg(target_arch = "x86_64")]
type FnIUnknownRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type FnIUnknownRelease = unsafe extern "system" fn(*mut c_void) -> u32;

unsafe fn com_vtbl_slot(obj: *mut c_void, slot: usize) -> *const c_void {
    let vtbl = *(obj as *const *const *const c_void);
    *vtbl.add(slot)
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

#[test]
fn gdi_dib_and_gdiplus_noncanonical_pointers_and_bounds_safe() {
    run_on_1mib_stack("entry914-gdi-gdiplus-hardening", || unsafe {
        // 1. parse_dib_info must reject null, low, and non-canonical 64-bit pointers without SIGSEGV.
        for &raw in BOGUS_PTRS {
            assert!(parse_dib_info(raw as *const u8, 0).is_none());
        }

        // 2. GDI framebuffer extreme extents and encoder bounds.
        let store = GdiFramebufferStore::global();
        let hdc = 0x7700_9141usize;
        store.clear_dc(hdc);
        store.ensure_surface_size(hdc, 16, 16);
        let _ = store.fill_rect(hdc, i32::MIN, i32::MIN, i32::MAX, i32::MAX, CLR_WHITE);
        let _ = store.blit_dib_bits(
            hdc,
            i32::MIN,
            i32::MIN,
            i32::MAX,
            i32::MAX,
            -5,
            -5,
            4,
            4,
            32,
            true,
            16,
            0,
            4,
            &[0u8; 64],
            &[],
            None,
            4,
            4,
        );
        draw_line(
            store,
            hdc,
            i32::MIN,
            i32::MIN,
            i32::MAX,
            i32::MAX,
            CLR_BLACK,
        );
        draw_focus_rect(store, hdc, i32::MIN, i32::MIN, i32::MAX, i32::MAX);
        draw_edge(
            store,
            hdc,
            i32::MIN,
            i32::MIN,
            i32::MAX,
            i32::MAX,
            BDR_RAISEDOUTER,
            BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
        );
        draw_frame_control(
            store,
            hdc,
            0,
            0,
            16,
            16,
            DFC_BUTTON,
            DFCS_BUTTONCHECK | 0x0400,
        );
        let _ = draw_text_in_rect(
            store,
            hdc,
            "&Hello\nWorld",
            i32::MIN,
            0,
            i32::MAX,
            16,
            DT_CENTER,
            CLR_BLACK,
            CLR_WHITE,
            true,
        );
        assert!(encode_png_rgb_from_xrgb(0, 16, &[]).is_empty());
        assert!(encode_png_rgb_from_xrgb(100_000, 100_000, &[]).is_empty());
        assert!(encode_ppm_from_xrgb(100_000, 100_000, &[]).is_empty());
        store.clear_dc(hdc);

        // 3. GDI+ non-canonical pointers, NaN/Inf transforms/clips, and double-delete safety.
        for &raw in BOGUS_PTRS {
            assert_ne!(
                hle_gdip_create_from_hdc(hdc as *mut c_void, raw as *mut *mut c_void),
                0
            );
            assert_ne!(hle_gdip_create_path(0, raw as *mut *mut c_void), 0);
            assert_ne!(
                hle_gdip_create_pen1(0xFF00_0000, 1.0, 0, raw as *mut *mut c_void),
                0
            );
        }

        let mut gfx: *mut c_void = ptr::null_mut();
        assert_eq!(hle_gdip_create_from_hdc(hdc as *mut c_void, &mut gfx), 0);
        assert!(!gfx.is_null());

        // Non-finite clip and transform parameters must be rejected cleanly.
        assert_ne!(hle_gdip_set_clip_rect(gfx, f32::NAN, 0.0, 10.0, 10.0, 0), 0);
        assert_ne!(
            hle_gdip_set_clip_rect(gfx, 0.0, 0.0, f32::INFINITY, 10.0, 0),
            0
        );
        assert_ne!(hle_gdip_translate_world_transform(gfx, f32::NAN, 1.0, 0), 0);
        assert_ne!(hle_gdip_rotate_world_transform(gfx, f32::INFINITY, 0), 0);
        assert_ne!(hle_gdip_scale_world_transform(gfx, 1.0, f32::NAN, 0), 0);

        let mut mat: *mut c_void = ptr::null_mut();
        assert_ne!(
            hle_gdip_create_matrix2(f32::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, &mut mat),
            0
        );
        assert_eq!(
            hle_gdip_create_matrix2(1.0, 0.0, 0.0, 1.0, 2.0, 3.0, &mut mat),
            0
        );
        for &raw in BOGUS_PTRS {
            assert_ne!(hle_gdip_get_matrix_elements(mat, raw as *mut f32), 0);
        }
        assert_eq!(hle_gdip_set_world_transform(gfx, mat), 0);

        let mut path: *mut c_void = ptr::null_mut();
        assert_eq!(hle_gdip_create_path(0, &mut path), 0);
        for &raw in BOGUS_PTRS {
            assert_ne!(
                hle_gdip_add_path_polygon(path, raw as *const GpPointF, 4),
                0
            );
            assert_ne!(
                hle_gdip_add_path_beziers(path, raw as *const GpPointF, 4),
                0
            );
        }
        let mut pen: *mut c_void = ptr::null_mut();
        assert_ne!(hle_gdip_create_pen1(0xFFFF_0000, f32::NAN, 0, &mut pen), 0);
        assert_eq!(hle_gdip_create_pen1(0xFFFF_0000, 2.0, 0, &mut pen), 0);
        let mut brush: *mut c_void = ptr::null_mut();
        assert_eq!(hle_gdip_create_solid_fill(0xFF00_FF00, &mut brush), 0);

        // Delete & double-delete must never panic.
        assert_eq!(hle_gdip_delete_brush(brush), 0);
        assert_ne!(hle_gdip_delete_brush(brush), 0);
        assert_eq!(hle_gdip_delete_pen(pen), 0);
        assert_ne!(hle_gdip_delete_pen(pen), 0);
        assert_eq!(hle_gdip_delete_path(path), 0);
        assert_ne!(hle_gdip_delete_path(path), 0);
        assert_eq!(hle_gdip_delete_matrix(mat), 0);
        assert_ne!(hle_gdip_delete_matrix(mat), 0);
        assert_eq!(hle_gdip_delete_graphics(gfx), 0);
        assert_ne!(hle_gdip_delete_graphics(gfx), 0);
        store.clear_dc(hdc);
    });
}

#[test]
fn dwrite_com_double_release_sfnt_malformed_and_glyph_bounds_safe() {
    run_on_1mib_stack("entry914-dwrite-hardening", || unsafe {
        for &raw in BOGUS_PTRS {
            let hr = hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, raw as *mut *mut c_void);
            assert!(hr == E_POINTER || hr == E_INVALIDARG);
            let mut out: *mut c_void = ptr::null_mut();
            let hr2 = hle_dwrite_create_factory(0, raw as *const Guid, &mut out);
            assert!(hr2 == E_POINTER || hr2 == E_INVALIDARG);
            assert!(out.is_null());
        }

        let before = live_dwrite_com_object_count();
        let mut factory: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut factory),
            S_OK
        );
        assert!(!factory.is_null());
        assert_eq!(live_dwrite_com_object_count(), before + 1);

        let qi: FnIUnknownQi = std::mem::transmute(com_vtbl_slot(factory, 0));
        let add_ref: FnIUnknownAddRef = std::mem::transmute(com_vtbl_slot(factory, 1));
        let release: FnIUnknownRelease = std::mem::transmute(com_vtbl_slot(factory, 2));

        assert_eq!(release(factory), 0);
        assert_eq!(live_dwrite_com_object_count(), before);

        // Double-Release and post-free QI/AddRef must safely return 0 / E_INVALIDARG.
        assert_eq!(release(factory), 0);
        assert_eq!(add_ref(factory), 0);
        let mut unk: *mut c_void = ptr::null_mut();
        assert_eq!(qi(factory, &IID_IUNKNOWN, &mut unk), E_INVALIDARG);
        assert!(unk.is_null());

        // Malformed SFNT / TTC headers must return Err cleanly.
        assert!(analyze_sfnt_header(&[]).is_err());
        assert!(analyze_sfnt_header(b"ttcf\x00\x01\x00\x00\xFF\xFF\xFF\xFF").is_err());
        assert!(parse_sfnt_font(Arc::new(vec![0u8; 32]), 0).is_err());
    });
}

#[test]
fn winhttp_async_io_winsock_and_sync_oom_and_pointer_guards() {
    run_on_1mib_stack("entry914-net-sync-hardening", || unsafe {
        let rec = make_recorder("entry914-net-sync");

        // 1. WinHTTP non-canonical pointers and 4 GiB body OOM bomb guards.
        let wh = WinHttpState::new();
        for &raw in BOGUS_PTRS {
            if raw != 0 {
                assert_eq!(
                    wh.open(
                        raw as *const u16,
                        WINHTTP_ACCESS_TYPE_NO_PROXY,
                        ptr::null(),
                        ptr::null(),
                        0
                    ),
                    0
                );
                let mut url_len = 128u32;
                let mut comp = URL_COMPONENTSW::default();
                assert_eq!(wh.crack_url(raw as *const u16, 0, 0, &mut comp), 0);
                assert_eq!(wh.create_url(&comp, 0, raw as *mut u16, &mut url_len), 0);
            }
        }

        let sess = wh.open(
            ptr::null(),
            WINHTTP_ACCESS_TYPE_NO_PROXY,
            ptr::null(),
            ptr::null(),
            0,
        );
        assert_ne!(sess, 0);
        let host: Vec<u16> = "127.0.0.1\0".encode_utf16().collect();
        let conn = wh.connect(sess, host.as_ptr(), 8080, 0);
        assert_ne!(conn, 0);
        let req = wh.open_request(
            conn,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
        );
        assert_ne!(req, 0);

        // 4 GiB optional body / write chunk OOM bombs must fail cleanly before allocation.
        let dummy = [0u8; 4];
        assert_eq!(
            wh.send_request(
                req,
                ptr::null(),
                0,
                dummy.as_ptr().cast(),
                u32::MAX,
                u32::MAX,
                0
            ),
            0
        );
        let mut written = 0u32;
        assert_eq!(
            wh.write_data(req, dummy.as_ptr().cast(), u32::MAX, &mut written),
            0
        );
        assert_eq!(wh.close_handle(req), 1);
        assert_eq!(wh.close_handle(conn), 1);
        assert_eq!(wh.close_handle(sess), 1);

        // 2. AsyncIoManager oversized read and offset overflow rejected cleanly.
        let next_h = Arc::new(AtomicU64::new(0x1000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_h)));
        let vfs = VfsRouter::new(Arc::clone(&next_h));
        let async_io = AsyncIoManager::with_workers(next_h, Arc::clone(&threading), 1);
        assert!(async_io
            .read_file_overlapped(
                &vfs,
                al_hle::vfs::VfsHandle(999),
                0,
                MAX_OVERLAPPED_READ_BYTES + 1,
                0,
                None,
                &rec,
            )
            .is_err());
        assert!(async_io
            .read_file_overlapped(
                &vfs,
                al_hle::vfs::VfsHandle(999),
                u64::MAX,
                16,
                0,
                None,
                &rec,
            )
            .is_err());
        assert!(async_io
            .get_queued_completion_status(IoCompletionPortHandle(0), 0, &rec)
            .is_err());
        async_io.signal_process_exit();

        // 3. WinsockSandbox external address jail and malformed sockaddr checks.
        let ws = WinsockSandbox::new();
        assert!(ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).is_ok());
        let sock = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_ne!(sock, INVALID_SOCKET);
        assert_eq!(
            ws.bind(sock, SandboxSockAddr::ipv4([8, 8, 8, 8], 443), &rec),
            SOCKET_ERROR
        );
        assert_eq!(ws.get_last_error(), WSAEHOSTUNREACH);
        assert!(SandboxSockAddr::from_sockaddr_bytes(&[2, 0]).is_err());
        assert!(parse_sockaddr_un_path(&[1]).is_none());
        let unix_sock = ws.socket(AF_UNIX, SOCK_STREAM, 0, &rec);
        assert_ne!(unix_sock, INVALID_SOCKET);
        let huge_path = "a".repeat(256);
        assert_eq!(ws.bind_unix_path(unix_sock, &huge_path, &rec), SOCKET_ERROR);
        assert_eq!(ws.closesocket(unix_sock, &rec), 0);
        assert_eq!(ws.closesocket(sock, &rec), 0);
        assert_eq!(ws.wsa_cleanup(&rec), 0);

        // 4. WebSocket handshake and frame limit guards.
        assert!(websocket::validate_upgrade(200, &[], "key", &[]).is_err());
        let mut dec = WsDecoder::default();
        // Masked server frame (illegal per RFC 6455) must error.
        let mut bad_frame: &[u8] = &[0x81, 0x80, 0, 0, 0, 0];
        assert!(dec.consume(&mut bad_frame).is_err());
        let mut enc = WsEncoder::default();
        assert!(enc.close(Some(1005), b"").is_err());
    });
}

#[test]
fn fuzz_gdi_gdiplus_dwrite_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry914-gdi-dwrite-fuzz", || unsafe {
        let mut rng = XorShift64(0xE914_6D64_6977_0001);
        let store = GdiFramebufferStore::global();
        let hdc = 0x7700_9142usize;
        store.clear_dc(hdc);
        store.ensure_surface_size(hdc, 32, 32);

        let mut gfx: *mut c_void = ptr::null_mut();
        assert_eq!(hle_gdip_create_from_hdc(hdc as *mut c_void, &mut gfx), 0);
        let mut pen: *mut c_void = ptr::null_mut();
        assert_eq!(hle_gdip_create_pen1(0xFF22_4488, 1.5, 0, &mut pen), 0);
        let mut brush: *mut c_void = ptr::null_mut();
        assert_eq!(hle_gdip_create_solid_fill(0x8044_88CC, &mut brush), 0);

        for case in 0..1_000usize {
            match case % 4 {
                0 => {
                    let x0 = (rng.next_i32() % 64) - 16;
                    let y0 = (rng.next_i32() % 64) - 16;
                    let x1 = (rng.next_i32() % 64) - 16;
                    let y1 = (rng.next_i32() % 64) - 16;
                    let clr = rng.next_u32() & 0x00FF_FFFF;
                    let _ = store.fill_rect(hdc, x0, y0, x1, y1, clr);
                    draw_line(store, hdc, x0, y0, x1, y1, clr);
                    draw_focus_rect(store, hdc, x0, y0, x1, y1);
                    if case % 40 == 0 {
                        let (_, _, px) = store.snapshot(hdc).unwrap_or((1, 1, vec![0]));
                        let png = encode_png_rgb_from_xrgb(8, 8, &px);
                        assert!(png.starts_with(&[137, 80, 78, 71]));
                    }
                }
                1 => {
                    let mut path: *mut c_void = ptr::null_mut();
                    if hle_gdip_create_path((case & 1) as i32, &mut path) == 0 {
                        let pts = [
                            GpPointF {
                                x: (rng.next_u32() % 40) as f32 - 4.0,
                                y: (rng.next_u32() % 40) as f32 - 4.0,
                            },
                            GpPointF {
                                x: (rng.next_u32() % 40) as f32 - 4.0,
                                y: (rng.next_u32() % 40) as f32 - 4.0,
                            },
                            GpPointF {
                                x: (rng.next_u32() % 40) as f32 - 4.0,
                                y: (rng.next_u32() % 40) as f32 - 4.0,
                            },
                            GpPointF {
                                x: (rng.next_u32() % 40) as f32 - 4.0,
                                y: (rng.next_u32() % 40) as f32 - 4.0,
                            },
                        ];
                        if (case & 2) == 0 {
                            let _ = hle_gdip_add_path_polygon(path, pts.as_ptr(), 3);
                        } else {
                            let _ = hle_gdip_add_path_beziers(path, pts.as_ptr(), 4);
                        }
                        let _ = hle_gdip_fill_path(gfx, brush, path);
                        let _ = hle_gdip_draw_path(gfx, pen, path);
                        let _ = hle_gdip_delete_path(path);
                    }
                }
                2 => {
                    // Fuzz SFNT binary parser with random headers and tables.
                    let len = rng.next_usize(128);
                    let mut data = vec![0u8; len];
                    for b in &mut data {
                        *b = rng.next_u32() as u8;
                    }
                    if len >= 4 {
                        match case % 12 {
                            0 => data[0..4].copy_from_slice(&[0x00, 0x01, 0x00, 0x00]),
                            4 => data[0..4].copy_from_slice(b"OTTO"),
                            8 => data[0..4].copy_from_slice(b"ttcf"),
                            _ => {}
                        }
                    }
                    let _ = analyze_sfnt_header(&data);
                    let _ = parse_sfnt_font(Arc::new(data), rng.next_u32() % 4);
                }
                _ => {
                    // Fuzz parse_dib_info with valid stack buffers containing arbitrary header values.
                    let mut hdr = [0u8; 64];
                    for b in &mut hdr {
                        *b = rng.next_u32() as u8;
                    }
                    let bi_size = [0u32, 12, 40, 52, 108, 4096, u32::MAX][rng.next_usize(7)];
                    hdr[0..4].copy_from_slice(&bi_size.to_le_bytes());
                    let _ = parse_dib_info(hdr.as_ptr(), rng.next_u32() % 3);
                }
            }
        }

        assert_eq!(hle_gdip_delete_brush(brush), 0);
        assert_eq!(hle_gdip_delete_pen(pen), 0);
        assert_eq!(hle_gdip_delete_graphics(gfx), 0);
        store.clear_dc(hdc);
    });
}

#[test]
fn fuzz_winhttp_websocket_winsock_sync_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry914-net-sync-fuzz", || {
        let mut rng = XorShift64(0xE914_6E65_7473_0002);
        let rec = make_recorder("entry914-net-sync-fuzz");
        let ws = WinsockSandbox::new();
        assert!(ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).is_ok());
        let threading = ThreadingRuntime::default();

        for case in 0..1_000usize {
            match case % 5 {
                0 => {
                    // Fuzz WinHTTP UTF-16 URL parser.
                    let len = rng.next_usize(96);
                    let mut units = Vec::with_capacity(len);
                    let prefix = match case % 3 {
                        0 => "http://",
                        1 => "https://",
                        _ => "",
                    };
                    units.extend(prefix.encode_utf16());
                    for _ in 0..len {
                        let ch = match rng.next_usize(12) {
                            0 => b':' as u16,
                            1 => b'/' as u16,
                            2 => b'?' as u16,
                            3 => b'#' as u16,
                            4 => b'@' as u16,
                            5 => b'[' as u16,
                            6 => b']' as u16,
                            7 => b'0' as u16 + (rng.next_u32() % 10) as u16,
                            _ => (0x20 + (rng.next_u32() % 95)) as u16,
                        };
                        units.push(ch);
                    }
                    let _ = parse_utf16_url(&units, rng.next_u32());
                }
                1 => {
                    // Fuzz WinHTTP HTTP/1.1 response parser.
                    let mut raw = Vec::with_capacity(128);
                    if (case & 1) == 0 {
                        raw.extend_from_slice(b"HTTP/1.1 200 OK\r\n");
                    }
                    let extra = rng.next_usize(96);
                    for _ in 0..extra {
                        raw.push(rng.next_u32() as u8);
                    }
                    let _ = parse_http11_response_bytes(&raw, (case & 2) != 0);
                }
                2 => {
                    // Fuzz WebSocket RFC 6455 frame decoder.
                    let len = rng.next_usize(64);
                    let mut frame = vec![0u8; len];
                    for b in &mut frame {
                        *b = rng.next_u32() as u8;
                    }
                    let mut dec = WsDecoder::default();
                    let mut slice = frame.as_slice();
                    let _ = dec.consume(&mut slice);
                }
                3 => {
                    // Fuzz Winsock sockaddr parsing and AF_UNIX serialization.
                    let len = rng.next_usize(36);
                    let mut bytes = vec![0u8; len];
                    for b in &mut bytes {
                        *b = rng.next_u32() as u8;
                    }
                    let _ = SandboxSockAddr::from_sockaddr_bytes(&bytes);
                    let _ = parse_sockaddr_un_path(&bytes);
                    let mut out = [0u8; 32];
                    let _ = write_sockaddr_un_path(&mut out, "/tmp/al-fuzz-sock");
                }
                _ => {
                    // Fuzz ThreadingRuntime TLS / event lifecycle.
                    let slot = threading.tls_alloc(&rec);
                    if slot != al_hle::TLS_OUT_OF_INDEXES {
                        let v = rng.next_u64();
                        assert!(threading.tls_set_value(slot, v, &rec));
                        assert_eq!(threading.tls_get_value(slot, &rec), v);
                        assert!(threading.tls_free(slot, &rec));
                    }
                }
            }
        }

        assert_eq!(ws.wsa_cleanup(&rec), 0);
    });
}
