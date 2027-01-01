//! Entry #938: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-hle` WinSock sandbox, WinINet URL/HTTP/1.1 & pointer validation,
//! WinTrust/ImageHlp PE checksum & pointer validation, `AudioInputComBridge`,
//! and `WindowRuntime` / raw-mouse input handling.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::audio_input_com::{
    xinput_to_gameinput_gamepad, AudioInputComBridge, AudioInputComObject, GameInputGamepadState,
    WaveFormatEx, XAudio2Buffer, XAudio2VoiceDetails, XAudio2VoiceState, GAMEINPUT_KIND_GAMEPAD,
};
use al_hle::d3d12_com::Guid;
use al_hle::input::{InputRuntime, XInputGamepad};
use al_hle::win64_os_ext::wininet_ext::{
    parse_http11_response_bytes, parse_url_a, parse_url_w, WinInetState,
    ERROR_INTERNET_CANNOT_CONNECT, ERROR_INTERNET_INVALID_URL, ERROR_INTERNET_UNRECOGNIZED_SCHEME,
    ICU_REJECT_USERPWD, INTERNET_OPEN_TYPE_DIRECT, INTERNET_SERVICE_HTTP, URL_COMPONENTSA,
    URL_COMPONENTSW,
};
use al_hle::win64_os_ext::wintrust_ext::{
    compute_pe_checksum, find_pe_checksum_location, WinTrustState, ERROR_BAD_FORMAT,
    TRUST_E_NOSIGNATURE,
};
const ERROR_INVALID_PARAMETER: u32 = 87;
use al_hle::window::{
    CreateWindowDesc, WindowRuntime, CW_USEDEFAULT, PM_REMOVE, SW_HIDE, SW_MINIMIZE, SW_RESTORE,
    SW_SHOW, WM_COPYDATA, WM_INPUT,
};
use al_hle::winsock_sandbox::{
    parse_sockaddr_un_path, write_sockaddr_un_path, SandboxSockAddr, WinsockSandbox, AF_INET,
    AF_INET6, AF_UNIX, AF_UNSPEC, MAX_POLL_FDS, MAX_SOCKOPT_BYTES, MAX_UDP_DATAGRAM_BYTES,
    SOCKET_ERROR, SOCK_DGRAM, SOCK_STREAM, WINSOCK_VERSION_2_2, WSAEAFNOSUPPORT, WSAEHOSTUNREACH,
    WSAEINVAL, WSAEMSGSIZE, WSA_SUCCESS,
};
use std::ffi::c_void;
use std::mem;
use std::ptr;
use std::sync::Arc;
use std::time::Duration;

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
        "entry938",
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
    0x0000_7FFF_FFFF_FFFD,
    0x0000_8000_0000_0000,
    0xDEAD_BEEF_DEAD_BEEF,
    usize::MAX,
];

const NONCANONICAL_ONLY: &[usize] = &[
    0,
    0x10,
    0xFFFF,
    0x0000_8000_0000_0000,
    0xDEAD_BEEF_DEAD_BEEF,
    usize::MAX,
];

unsafe fn vslot<F: Copy>(obj: *mut AudioInputComObject, idx: usize) -> F {
    let vtbl = (*obj).lp_vtbl;
    mem::transmute_copy(&*vtbl.add(idx))
}

#[cfg(target_arch = "x86_64")]
macro_rules! com_abi_fn {
    ($name:ident, ($($arg:ty),*) -> $ret:ty) => {
        type $name = unsafe extern "win64" fn($($arg),*) -> $ret;
    };
    ($name:ident, ($($arg:ty),*)) => {
        type $name = unsafe extern "win64" fn($($arg),*);
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! com_abi_fn {
    ($name:ident, ($($arg:ty),*) -> $ret:ty) => {
        type $name = unsafe extern "system" fn($($arg),*) -> $ret;
    };
    ($name:ident, ($($arg:ty),*)) => {
        type $name = unsafe extern "system" fn($($arg),*);
    };
}

com_abi_fn!(FnComAddRef, (*mut c_void) -> u32);
com_abi_fn!(FnComRelease, (*mut c_void) -> u32);
com_abi_fn!(FnXa2CreateSourceVoice, (*mut c_void, *mut *mut c_void, *const WaveFormatEx, u32, f32, *mut c_void, *const c_void, *const c_void) -> i32);
com_abi_fn!(FnVoiceGetDetails, (*mut c_void, *mut XAudio2VoiceDetails));
com_abi_fn!(FnVoiceSetVolume, (*mut c_void, f32, u32) -> i32);
com_abi_fn!(FnVoiceGetVolume, (*mut c_void, *mut f32));
com_abi_fn!(FnSvSubmitBuffer, (*mut c_void, *const XAudio2Buffer, *const c_void) -> i32);
com_abi_fn!(FnSvGetState, (*mut c_void, *mut XAudio2VoiceState, u32));
com_abi_fn!(FnGiGetCurrentReading, (*mut c_void, u32, *mut c_void, *mut *mut c_void) -> i32);
com_abi_fn!(FnGirGetGamepadState, (*mut c_void, *mut GameInputGamepadState) -> u8);

fn build_minimal_pe64() -> Vec<u8> {
    let mut pe = vec![0u8; 0x200];
    pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
    pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes()); // e_lfanew = 0x80
    pe[0x80..0x84].copy_from_slice(&0x0000_4550u32.to_le_bytes()); // PE\0\0
    pe[0x80 + 4 + 16..0x80 + 4 + 18].copy_from_slice(&0xF0u16.to_le_bytes()); // SizeOfOptionalHeader
    pe[0x80 + 24..0x80 + 26].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+
    pe
}

#[test]
fn winsock_sandbox_malformed_sockaddr_unix_and_1000_case_fuzzer_1mib_stack() {
    run_on_1mib_stack("entry938-winsock-fuzz-1000", || {
        let rec = make_recorder("entry938-winsock");
        let wsa = WinsockSandbox::new();
        assert!(wsa.wsa_startup(WINSOCK_VERSION_2_2, &rec).is_ok());

        // 1. Truncated / unknown-family sockaddr bytes.
        for len in 0..8 {
            assert_eq!(
                SandboxSockAddr::from_sockaddr_bytes(&vec![0u8; len]),
                Err(WSAEINVAL)
            );
        }
        let mut bad_fam = [0u8; 28];
        bad_fam[0..2].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(
            SandboxSockAddr::from_sockaddr_bytes(&bad_fam),
            Err(WSAEAFNOSUPPORT)
        );
        let mut short_v6 = [0u8; 23];
        short_v6[0..2].copy_from_slice(&(AF_INET6 as u16).to_le_bytes());
        assert_eq!(
            SandboxSockAddr::from_sockaddr_bytes(&short_v6),
            Err(WSAEINVAL)
        );

        // 2. AF_UNIX sockaddr_un edge cases.
        assert_eq!(parse_sockaddr_un_path(&[]), None);
        assert_eq!(parse_sockaddr_un_path(&[1]), None);
        let mut tiny_out = [0u8; 1];
        assert_eq!(write_sockaddr_un_path(&mut tiny_out, "abc"), None);
        let mut exact2 = [0u8; 2];
        assert_eq!(write_sockaddr_un_path(&mut exact2, "abc"), Some(2));

        // 3. External address blocking & resource cap checks.
        let s_tcp = wsa.socket(AF_INET, SOCK_STREAM, 0, &rec);
        assert_eq!(
            wsa.bind(s_tcp, SandboxSockAddr::ipv4([8, 8, 8, 8], 8080), &rec),
            SOCKET_ERROR
        );
        assert_eq!(wsa.get_last_error(), WSAEHOSTUNREACH);
        assert_eq!(
            wsa.connect(s_tcp, SandboxSockAddr::ipv4([1, 1, 1, 1], 443), &rec),
            SOCKET_ERROR
        );
        assert_eq!(wsa.get_last_error(), WSAEHOSTUNREACH);

        let s_v6 = wsa.socket(AF_INET6, SOCK_STREAM, 0, &rec);
        let mut mapped_ext = [0u8; 16];
        mapped_ext[10] = 0xff;
        mapped_ext[11] = 0xff;
        mapped_ext[12..16].copy_from_slice(&[8, 8, 4, 4]);
        assert_eq!(
            wsa.connect(s_v6, SandboxSockAddr::ipv6(mapped_ext, 443), &rec),
            SOCKET_ERROR
        );
        assert_eq!(wsa.get_last_error(), WSAEHOSTUNREACH);

        let huge_opt = vec![0xAAu8; MAX_SOCKOPT_BYTES + 1];
        assert_eq!(
            wsa.set_sock_opt(s_tcp, 0xFFFF, 1, &huge_opt, &rec),
            SOCKET_ERROR
        );
        assert_eq!(wsa.get_last_error(), WSAEINVAL);

        let s_udp = wsa.socket(AF_INET, SOCK_DGRAM, 0, &rec);
        let huge_dgram = vec![0x55u8; MAX_UDP_DATAGRAM_BYTES + 1];
        assert_eq!(
            wsa.sendto(
                s_udp,
                &huge_dgram,
                SandboxSockAddr::ipv4([127, 0, 0, 1], 9999),
                &rec
            ),
            SOCKET_ERROR
        );
        assert_eq!(wsa.get_last_error(), WSAEMSGSIZE);

        let too_many_fds = vec![s_tcp; MAX_POLL_FDS + 1];
        assert_eq!(
            wsa.select(&too_many_fds, &[], &[], Some(Duration::ZERO), &rec),
            Err(WSAEINVAL)
        );
        let mut too_many_poll = vec![(s_tcp, 0i16, 0i16); MAX_POLL_FDS + 1];
        assert_eq!(wsa.poll(&mut too_many_poll, 0, &rec), Err(WSAEINVAL));

        let long_host = "a".repeat(300);
        assert_eq!(
            wsa.getaddrinfo(Some(&long_host), Some("80"), AF_UNSPEC, SOCK_STREAM, &rec),
            Err(WSAEHOSTUNREACH)
        );
        assert_eq!(
            wsa.getaddrinfo(
                Some("localhost"),
                Some("bad\0svc"),
                AF_UNSPEC,
                SOCK_STREAM,
                &rec
            ),
            Err(WSAEINVAL)
        );

        let s_unix = wsa.socket(AF_UNIX, SOCK_STREAM, 0, &rec);
        assert_eq!(wsa.bind_unix_path(s_unix, "bad\0path", &rec), SOCKET_ERROR);
        assert_eq!(wsa.get_last_error(), WSAEINVAL);
        assert_eq!(
            wsa.bind_unix_path(s_unix, &"x".repeat(200), &rec),
            SOCKET_ERROR
        );
        assert_eq!(wsa.get_last_error(), WSAEINVAL);

        // 4. 1,000-case deterministic fuzzer over sockaddr, AF_UNIX, and getaddrinfo.
        let mut rng = XorShift64(0xE938_50C4_1234_5678);
        let mut raw = Vec::with_capacity(140);
        let mut out_buf = [0u8; 128];
        for case in 0..1000usize {
            let len = rng.next_usize(136);
            raw.clear();
            for _ in 0..len {
                raw.push(rng.next_u32() as u8);
            }
            if case % 4 == 0 && raw.len() >= 2 {
                let fam = match case % 3 {
                    0 => AF_INET as u16,
                    1 => AF_INET6 as u16,
                    _ => AF_UNIX as u16,
                };
                raw[0..2].copy_from_slice(&fam.to_le_bytes());
            }
            let _ = SandboxSockAddr::from_sockaddr_bytes(&raw);
            if let Some(path) = parse_sockaddr_un_path(&raw) {
                let cap = rng.next_usize(out_buf.len() + 1);
                let _ = write_sockaddr_un_path(&mut out_buf[..cap], &path);
                let _ = wsa.connect_unix_path(s_unix, &path, &rec);
            }
            if case % 5 == 0 {
                let host = String::from_utf8_lossy(&raw[..raw.len().min(64)]);
                let svc = if case % 2 == 0 {
                    Some("80")
                } else {
                    Some("http")
                };
                let _ = wsa.getaddrinfo(Some(&host), svc, AF_UNSPEC, SOCK_STREAM, &rec);
            }
        }

        assert_eq!(wsa.closesocket(s_tcp, &rec), WSA_SUCCESS);
        assert_eq!(wsa.closesocket(s_v6, &rec), WSA_SUCCESS);
        assert_eq!(wsa.closesocket(s_udp, &rec), WSA_SUCCESS);
        assert_eq!(wsa.closesocket(s_unix, &rec), WSA_SUCCESS);
        assert_eq!(wsa.wsa_cleanup(&rec), WSA_SUCCESS);
    });
}

#[test]
fn wininet_noncanonical_ptrs_url_http11_and_1000_case_fuzzer_1mib_stack() {
    run_on_1mib_stack("entry938-wininet-fuzz-1000", || unsafe {
        let inet = WinInetState::new();
        let agent = b"AnotherLayerTest/1.0\0";
        let host = b"localhost\0";
        let verb = b"GET\0";
        let path = b"/status\0";

        let h_sess = inet.open_a(
            agent.as_ptr(),
            INTERNET_OPEN_TYPE_DIRECT,
            ptr::null(),
            ptr::null(),
            0,
        );
        assert_ne!(h_sess, 0);
        let h_conn = inet.connect_a(
            h_sess,
            host.as_ptr(),
            80,
            ptr::null(),
            ptr::null(),
            INTERNET_SERVICE_HTTP,
            0,
            0,
        );
        assert_ne!(h_conn, 0);
        let h_req = inet.open_request_a(
            h_conn,
            verb.as_ptr(),
            path.as_ptr(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            0,
        );
        assert_ne!(h_req, 0);

        // 1. Non-canonical & low pointers must fail cleanly without dereferencing.
        let mut dummy_len: u32 = 16;
        for &raw in NONCANONICAL_ONLY {
            if raw != 0 {
                assert_eq!(inet.get_connected_state(raw as *mut u32, 0), 0);
                assert_eq!(inet.check_connection_a(raw as *const u8, 0, 0), 0);
                assert_eq!(inet.check_connection_w(raw as *const u16, 0, 0), 0);
                assert_eq!(
                    inet.open_a(raw as *const u8, 0, ptr::null(), ptr::null(), 0),
                    0
                );
                assert_eq!(
                    inet.open_w(raw as *const u16, 0, ptr::null(), ptr::null(), 0),
                    0
                );
            }
            assert_eq!(
                inet.connect_a(
                    h_sess,
                    raw as *const u8,
                    80,
                    ptr::null(),
                    ptr::null(),
                    INTERNET_SERVICE_HTTP,
                    0,
                    0
                ),
                0
            );
            assert_eq!(
                inet.open_url_a(h_sess, raw as *const u8, ptr::null(), 0, 0, 0),
                0
            );
            assert_eq!(
                inet.add_request_headers_a(h_req, raw as *const u8, 16, 0),
                0
            );
            assert_eq!(
                inet.send_request_a(h_req, ptr::null(), 0, raw as *const c_void, 64),
                0
            );
            assert_eq!(
                inet.query_info_a(
                    h_req,
                    19,
                    raw as *mut c_void,
                    &mut dummy_len,
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(
                inet.query_info_a(h_req, 19, ptr::null_mut(), raw as *mut u32, ptr::null_mut()),
                0
            );
            assert_eq!(inet.query_data_available(h_req, raw as *mut u32, 0, 0), 0);
            assert_eq!(
                inet.read_file(h_req, raw as *mut c_void, 64, &mut dummy_len),
                0
            );
            assert_eq!(inet.set_option_a(h_sess, 2, raw as *const c_void, 4), 0);
            assert_eq!(
                inet.query_option_a(h_sess, 2, raw as *mut c_void, &mut dummy_len),
                0
            );
            assert_eq!(
                inet.crack_url_a(raw as *const u8, 0, 0, raw as *mut URL_COMPONENTSA),
                0
            );
            assert_eq!(
                inet.crack_url_w(raw as *const u16, 0, 0, raw as *mut URL_COMPONENTSW),
                0
            );
        }

        // Near-boundary length wrap check.
        let near_top = 0x0000_7FFF_FFFF_FFF0usize;
        assert_eq!(
            inet.set_option_a(h_sess, 2, near_top as *const c_void, 64),
            0
        );
        assert_eq!(
            inet.read_file(h_req, near_top as *mut c_void, 64, &mut dummy_len),
            0
        );
        assert_eq!(
            inet.send_request_a(h_req, ptr::null(), 0, ptr::null(), 0),
            0
        );
        assert_eq!(inet.last_error(), ERROR_INTERNET_CANNOT_CONNECT);

        // 2. Hostile URL & HTTP/1.1 response parser inputs.
        assert_eq!(parse_url_a(b"", 0), Err(ERROR_INTERNET_INVALID_URL));
        assert_eq!(
            parse_url_a(b"ftp://example.com/", 0),
            Err(ERROR_INTERNET_UNRECOGNIZED_SCHEME)
        );
        assert_eq!(
            parse_url_a(b"http://host:99999999999/", 0),
            Err(ERROR_INTERNET_INVALID_URL)
        );
        assert_eq!(
            parse_url_a(b"http://[::1/path", 0),
            Err(ERROR_INTERNET_INVALID_URL)
        );
        assert_eq!(
            parse_url_a(b"https://user:pass@localhost/", ICU_REJECT_USERPWD),
            Err(ERROR_INTERNET_INVALID_URL)
        );

        assert!(parse_http11_response_bytes(b"").is_err());
        assert!(parse_http11_response_bytes(
            b"HTTP/1.1 200 OK\r\nContent-Length: 99999999999999999999\r\n\r\n"
        )
        .is_err());
        assert!(parse_http11_response_bytes(
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\nhello"
        )
        .is_err());
        assert!(parse_http11_response_bytes(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n"
        )
        .is_err());
        assert!(parse_http11_response_bytes(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nFFFFFFF\r\nabc"
        )
        .is_err());
        assert_eq!(
            parse_http11_response_bytes(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\ntest")
                .unwrap(),
            (200, 1, 4)
        );

        // 3. 1,000-case deterministic fuzzer over URL A/W and HTTP/1.1 response parsers.
        let mut rng = XorShift64(0xE938_1AE7_9876_5432);
        let mut bytes = Vec::with_capacity(256);
        let mut wide = Vec::with_capacity(256);
        for case in 0..1000usize {
            let len = rng.next_usize(200);
            bytes.clear();
            if case % 3 == 0 {
                bytes.extend_from_slice(b"https://");
            } else if case % 3 == 1 {
                bytes.extend_from_slice(b"HTTP/1.1 200 OK\r\n");
            }
            for _ in 0..len {
                bytes.push(rng.next_u32() as u8);
            }
            let flags = if case % 2 == 0 { 0 } else { ICU_REJECT_USERPWD };
            let _ = parse_url_a(&bytes, flags);
            wide.clear();
            wide.extend(bytes.iter().map(|&b| u16::from(b)));
            let _ = parse_url_w(&wide, flags);
            let _ = parse_http11_response_bytes(&bytes);
        }

        assert_eq!(inet.close_handle(h_req), 1);
        assert_eq!(inet.close_handle(h_conn), 1);
        assert_eq!(inet.close_handle(h_sess), 1);
    });
}

#[test]
fn wintrust_noncanonical_ptrs_pe_checksum_and_1000_case_fuzzer_1mib_stack() {
    run_on_1mib_stack("entry938-wintrust-fuzz-1000", || unsafe {
        let wt = WinTrustState::new();
        let mut valid_guid = Guid::new(0, 0, 0, [0; 8]);
        let mut dummy_u32 = 0u32;
        let mut dummy_hdr = 0u32;
        let mut dummy_cat: *mut c_void = ptr::null_mut();

        // 1. Non-canonical & low pointers must be rejected safely.
        for &raw in NONCANONICAL_ONLY {
            assert_ne!(
                wt.win_verify_trust(
                    ptr::null_mut(),
                    raw as *mut Guid,
                    &mut dummy_u32 as *mut u32 as *mut c_void
                ),
                TRUST_E_NOSIGNATURE as i32
            );
            assert_ne!(
                wt.win_verify_trust_ex(ptr::null_mut(), &mut valid_guid, raw as *mut c_void),
                TRUST_E_NOSIGNATURE as i32
            );
            assert!(wt
                .wt_helper_get_prov_signer_from_chain(raw as *mut c_void, 0, 0, 0)
                .is_null());
            assert!(wt
                .wt_helper_get_prov_cert_from_chain(raw as *mut c_void, 0)
                .is_null());
            assert_eq!(
                wt.crypt_cat_admin_acquire_context(raw as *mut *mut c_void, ptr::null(), 0),
                0
            );
            if raw != 0 {
                assert_eq!(
                    wt.crypt_cat_admin_acquire_context2(
                        &mut dummy_cat,
                        raw as *const Guid,
                        ptr::null(),
                        ptr::null(),
                        0
                    ),
                    0
                );
            }
            assert!(wt
                .check_sum_mapped_file(raw as *const c_void, 64, &mut dummy_hdr, &mut dummy_u32)
                .is_null());
            assert!(wt.image_nt_header(raw as *const c_void).is_null());
            assert_eq!(wt.make_sure_directory_path_exists(raw as *const u8), 0);
        }

        // Near-boundary wrap check on CheckSumMappedFile and ImageNtHeader.
        let near_top = 0x0000_7FFF_FFFF_FFE0usize;
        assert!(wt
            .check_sum_mapped_file(
                near_top as *const c_void,
                64,
                &mut dummy_hdr,
                &mut dummy_u32
            )
            .is_null());
        assert_eq!(wt.last_error(), ERROR_INVALID_PARAMETER);
        assert!(wt.image_nt_header(near_top as *const c_void).is_null());
        assert_eq!(wt.last_error(), ERROR_BAD_FORMAT);

        // 2. Valid PE64 roundtrip + adversarial PE checksum inputs.
        let valid_pe = build_minimal_pe64();
        let loc = find_pe_checksum_location(&valid_pe).expect("valid PE64 location");
        assert_eq!(loc.0, 0x80);
        let res = compute_pe_checksum(&valid_pe);
        assert_eq!(res.nt_offset, Some(0x80));
        assert_ne!(res.check_sum, 0);

        let nt_ptr = wt.check_sum_mapped_file(
            valid_pe.as_ptr().cast(),
            valid_pe.len() as u32,
            &mut dummy_hdr,
            &mut dummy_u32,
        );
        assert!(!nt_ptr.is_null());
        assert_eq!(dummy_u32, res.check_sum);

        // Odd e_lfanew (unaligned checksum offset path) must not panic.
        let mut odd_pe = vec![0u8; 0x200];
        odd_pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
        odd_pe[0x3C..0x40].copy_from_slice(&0x41u32.to_le_bytes());
        odd_pe[0x41..0x45].copy_from_slice(&0x0000_4550u32.to_le_bytes());
        odd_pe[0x41 + 20..0x41 + 22].copy_from_slice(&0xF0u16.to_le_bytes());
        odd_pe[0x41 + 24..0x41 + 26].copy_from_slice(&0x020Bu16.to_le_bytes());
        let odd_res = compute_pe_checksum(&odd_pe);
        assert_eq!(odd_res.nt_offset, Some(0x41));

        // 3. 1,000-case deterministic fuzzer over PE checksum locator and calculator.
        let mut rng = XorShift64(0xE938_5E00_CAFE_BABE);
        let mut buf = Vec::with_capacity(512);
        for case in 0..1000usize {
            let len = rng.next_usize(384);
            buf.clear();
            for _ in 0..len {
                buf.push(rng.next_u32() as u8);
            }
            if case % 3 == 0 && buf.len() >= 0x40 {
                buf[0] = b'M';
                buf[1] = b'Z';
                let lfanew = match case % 4 {
                    0 => 0x40u32,
                    1 => 0x41u32,
                    2 => u32::MAX,
                    _ => rng.next_u32() % 256,
                };
                buf[0x3C..0x40].copy_from_slice(&lfanew.to_le_bytes());
            }
            let _ = find_pe_checksum_location(&buf);
            let _ = compute_pe_checksum(&buf);
        }
    });
}

#[test]
fn audio_input_com_and_window_rawmouse_hardening_1000_case_fuzzer_1mib_stack() {
    run_on_1mib_stack("entry938-audio-input-window-fuzz-1000", || unsafe {
        let rec = make_recorder("entry938-audio-window");
        let input = Arc::new(InputRuntime::new());
        let bridge =
            AudioInputComBridge::with_hardware_polling(rec.clone(), Arc::clone(&input), false);

        let xa2 = bridge.alloc_xaudio2_com();
        assert!(!xa2.is_null());
        let f_addref: FnComAddRef = vslot(xa2, 1);
        let f_rel: FnComRelease = vslot(xa2, 2);
        let f_create_sv: FnXa2CreateSourceVoice = vslot(xa2, 5);

        let valid_fmt = WaveFormatEx {
            format_tag: 1,
            channels: 2,
            samples_per_sec: 48_000,
            avg_bytes_per_sec: 192_000,
            block_align: 4,
            bits_per_sample: 16,
            cb_size: 0,
        };
        let mut sv_void: *mut c_void = ptr::null_mut();
        assert_eq!(
            f_create_sv(
                xa2.cast(),
                &mut sv_void,
                &valid_fmt,
                0,
                2.0,
                ptr::null_mut(),
                ptr::null(),
                ptr::null()
            ),
            0
        );
        let sv = sv_void.cast::<AudioInputComObject>();
        let f_sv_details: FnVoiceGetDetails = vslot(sv, 0);
        let f_sv_set_vol: FnVoiceSetVolume = vslot(sv, 12);
        let f_sv_get_vol: FnVoiceGetVolume = vslot(sv, 13);
        let f_sv_submit: FnSvSubmitBuffer = vslot(sv, 21);
        let f_sv_state: FnSvGetState = vslot(sv, 25);

        let gi = bridge.alloc_game_input_com();
        assert!(!gi.is_null());
        let f_gi_read: FnGiGetCurrentReading = vslot(gi, 4);
        let mut reading_void: *mut c_void = ptr::null_mut();
        let _ = input.set_connected(0, true);
        assert_eq!(
            f_gi_read(
                gi.cast(),
                GAMEINPUT_KIND_GAMEPAD,
                ptr::null_mut(),
                &mut reading_void
            ),
            0
        );
        let reading = reading_void.cast::<AudioInputComObject>();
        let f_gir_gp: FnGirGetGamepadState = vslot(reading, 11);

        // 1. Bogus/non-canonical pointers on AudioInputComBridge vtables must never crash.
        for &raw in BOGUS_PTRS {
            assert_eq!(f_addref(raw as *mut c_void), 0);
            assert_eq!(f_rel(raw as *mut c_void), 0);
            assert_ne!(
                f_create_sv(
                    xa2.cast(),
                    raw as *mut *mut c_void,
                    &valid_fmt,
                    0,
                    2.0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null()
                ),
                0
            );
            assert_ne!(
                f_create_sv(
                    xa2.cast(),
                    &mut sv_void,
                    raw as *const WaveFormatEx,
                    0,
                    2.0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null()
                ),
                0
            );
            f_sv_details(sv.cast(), raw as *mut XAudio2VoiceDetails);
            f_sv_get_vol(sv.cast(), raw as *mut f32);
            f_sv_state(sv.cast(), raw as *mut XAudio2VoiceState, 0);
            assert_ne!(
                f_sv_submit(sv.cast(), raw as *const XAudio2Buffer, ptr::null()),
                0
            );
            let bad_buf = XAudio2Buffer {
                audio_bytes: u32::MAX,
                p_audio_data: raw as u64,
                ..Default::default()
            };
            assert_ne!(f_sv_submit(sv.cast(), &bad_buf, ptr::null()), 0);
            assert_ne!(
                f_gi_read(
                    gi.cast(),
                    GAMEINPUT_KIND_GAMEPAD,
                    ptr::null_mut(),
                    raw as *mut *mut c_void
                ),
                0
            );
            assert_eq!(
                f_gir_gp(reading.cast(), raw as *mut GameInputGamepadState),
                0
            );
        }

        // NaN/Inf volumes and extreme formats rejected/clamped safely.
        assert_eq!(f_sv_set_vol(sv.cast(), f32::NAN, 0), 0);
        assert_eq!(f_sv_set_vol(sv.cast(), f32::INFINITY, 0), 0);
        assert_eq!(f_sv_set_vol(sv.cast(), f32::NEG_INFINITY, 0), 0);

        let bad_fmt = WaveFormatEx {
            format_tag: 99,
            channels: 16,
            samples_per_sec: u32::MAX,
            ..Default::default()
        };
        assert_ne!(
            f_create_sv(
                xa2.cast(),
                &mut sv_void,
                &bad_fmt,
                0,
                1.0,
                ptr::null_mut(),
                ptr::null(),
                ptr::null()
            ),
            0
        );

        // 2. WindowRuntime + RawMouse hostile inputs & 1,000-case deterministic fuzzer.
        let win_rt = WindowRuntime::new();
        let huge_title = "🚀".repeat(2000);
        let hwnd = win_rt
            .create_window_ex(
                true,
                CreateWindowDesc {
                    ex_style: u32::MAX,
                    class_name: "Ω".repeat(200),
                    title: huge_title,
                    style: 0x1000_0000,
                    x: CW_USEDEFAULT,
                    y: i32::MIN,
                    width: i32::MAX,
                    height: -500,
                },
                &rec,
            )
            .expect("create clamped window");
        let st = win_rt.window_state(hwnd).expect("window state");
        assert!(st.width <= 16_384);
        assert_eq!(st.height, 0);
        assert!(!win_rt.post_message(hwnd, WM_COPYDATA, 0, 0));
        assert!(!win_rt.post_message(hwnd, WM_INPUT, 0, 0x5241u64 << 48));

        win_rt.raw_pointer_focus(hwnd, true);
        win_rt.post_relative_motion(hwnd, i32::MAX, i32::MIN);
        assert!(win_rt.resize_window(hwnd, u32::MAX, 0, &rec).is_ok());

        let mut rng = XorShift64(0xE938_A0D1_0000_7777);
        for case in 0..1000usize {
            let gp = XInputGamepad {
                buttons: rng.next_u32() as u16,
                left_trigger: rng.next_u32() as u8,
                right_trigger: rng.next_u32() as u8,
                thumb_lx: rng.next_u32() as i16,
                thumb_ly: rng.next_u32() as i16,
                thumb_rx: rng.next_u32() as i16,
                thumb_ry: rng.next_u32() as i16,
            };
            let gi_state = xinput_to_gameinput_gamepad(&gp);
            assert!(gi_state.left_thumbstick_x.is_finite());
            assert!(gi_state.right_thumbstick_y.is_finite());

            match case % 6 {
                0 => {
                    let dx = rng.next_u32() as i32;
                    let dy = rng.next_u32() as i32;
                    win_rt.post_relative_motion(hwnd, dx, dy);
                }
                1 => {
                    let msg = match case % 9 {
                        0 => 0x0200,
                        1 => 0x0201,
                        2 => 0x0202,
                        3 => 0x0204,
                        4 => 0x0205,
                        5 => 0x0207,
                        6 => 0x0208,
                        7 => 0x020a,
                        _ => 0x020e,
                    };
                    let _ = win_rt.route_mouse_message(hwnd, msg, rng.next_u32());
                }
                2 => {
                    let _ = win_rt.post_mouse_wheel(
                        hwnd,
                        case % 2 == 0,
                        rng.next_u32() as i16,
                        rng.next_u32() as u16,
                        rng.next_u32() as i16,
                        rng.next_u32() as i16,
                    );
                }
                3 => {
                    let cmd = match case % 4 {
                        0 => SW_SHOW,
                        1 => SW_MINIMIZE,
                        2 => SW_RESTORE,
                        _ => SW_HIDE,
                    };
                    let _ = win_rt.show_window(hwnd, cmd, &rec);
                }
                4 => {
                    let _ = win_rt.post_dpi_changed(
                        hwnd,
                        rng.next_u32() as u16,
                        rng.next_u32() as u16,
                        rng.next_u64(),
                    );
                }
                _ => {
                    let _ = win_rt.peek_message_a(hwnd, 0, 0, PM_REMOVE, &rec);
                }
            }
        }

        assert!(win_rt.destroy_window(hwnd, &rec));
        assert!(!win_rt.destroy_window(hwnd, &rec));

        // Clean up COM objects (zero leaks).
        let f_sv_destroy: unsafe extern "win64" fn(*mut c_void) = vslot(sv, 18);
        f_sv_destroy(sv.cast());
        assert_eq!(f_rel(reading.cast()), 0);
        assert_eq!(f_rel(gi.cast()), 0);
        assert_eq!(f_rel(xa2.cast()), 0);
        assert_eq!(bridge.stats().live_com_objects, 0);
    });
}
