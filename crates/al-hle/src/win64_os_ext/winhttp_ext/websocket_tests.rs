use super::super::{lock_global_os_ext_for_test, lookup_win64_os_export};
use super::upgrade_tests::{
    accept_retry_connection, header_values, request_accept, switching_protocols, tls_peer, wide,
    Peer, PeerIo, SERVER_TIMEOUT,
};
use super::*;
use crate::tls13::test_support::{LoopbackTlsServer, TestCaAndLeaf};
use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::collections::VecDeque;
use std::net::{IpAddr, Ipv4Addr, TcpListener};
use std::sync::{mpsc, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

// Spec: https://learn.microsoft.com/en-us/windows/win32/winhttp/error-messages
const TIMEOUT: u32 = 12002;
const CANCELLED: u32 = 12017;
const CONNECTION_ERROR: u32 = 12030;
const INVALID_SERVER_RESPONSE: u32 = 12152;
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/system-error-codes--4000-5999-
const INVALID_OPERATION: u32 = 4317;
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/ne-winhttp-winhttp_web_socket_buffer_type
const BINARY: u32 = 0;
const BINARY_FRAGMENT: u32 = 1;
const TEXT: u32 = 2;
const TEXT_FRAGMENT: u32 = 3;
const CLOSE: u32 = 4;
const SENTINEL: u32 = u32::MAX;
// Spec: https://learn.microsoft.com/en-us/windows/win32/winhttp/option-flags
// Numeric option IDs are ABI assumptions pending a native Windows probe.
const CLOSE_TIMEOUT_OPTION: u32 = 115;
const CONTEXT_OPTION: u32 = 45;
const CONTEXT: usize = usize::MAX - 0x8765;
// Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.7
const HI: &[u8] = b"\x81\x02Hi";
// Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-7.4.1
const NORMAL_CLOSURE: u16 = 1000;
const NO_STATUS: u16 = 1005;

#[cfg(target_arch = "x86_64")]
macro_rules! win_fn {
    (($($arg:ty),*) -> $ret:ty) => { unsafe extern "win64" fn($($arg),*) -> $ret };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! win_fn {
    (($($arg:ty),*) -> $ret:ty) => { unsafe extern "system" fn($($arg),*) -> $ret };
}

macro_rules! exports {
    ($name:ident { $($field:ident : ($($arg:ty),*) -> $ret:ty = $symbol:literal;)* }) => {
        #[derive(Clone, Copy)]
        struct $name { $($field: win_fn!(($($arg),*) -> $ret),)* }

        impl $name {
            fn resolve() -> Self {
                Self {
                    $($field: {
                        let address = lookup_win64_os_export("winhttp.dll", $symbol)
                            .unwrap_or_else(|| panic!("missing WinHTTP export {}", $symbol));
                        // SAFETY: Each export's signature is declared according to its WinHTTP reference.
                        unsafe { std::mem::transmute::<usize, win_fn!(($($arg),*) -> $ret)>(address as usize) }
                    },)*
                }
            }
        }
    };
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/
exports! { Http {
    open: (*const u16, u32, *const u16, *const u16, u32) -> usize = "WinHttpOpen";
    connect: (usize, *const u16, u16, u32) -> usize = "WinHttpConnect";
    open_request: (usize, *const u16, *const u16, *const u16, *const u16, *const *const u16, u32) -> usize = "WinHttpOpenRequest";
    set_timeouts: (usize, i32, i32, i32, i32) -> i32 = "WinHttpSetTimeouts";
    set_option: (usize, u32, *const c_void, u32) -> i32 = "WinHttpSetOption";
    query_option: (usize, u32, *mut c_void, *mut u32) -> i32 = "WinHttpQueryOption";
    add_request_headers: (usize, *const u16, u32, u32) -> i32 = "WinHttpAddRequestHeaders";
    send_request: (usize, *const u16, u32, *const c_void, u32, u32, usize) -> i32 = "WinHttpSendRequest";
    receive_response: (usize, *mut c_void) -> i32 = "WinHttpReceiveResponse";
    query_headers: (usize, u32, *const u16, *mut c_void, *mut u32, *mut u32) -> i32 = "WinHttpQueryHeaders";
    read_data: (usize, *mut c_void, u32, *mut u32) -> i32 = "WinHttpReadData";
    close_handle: (usize) -> i32 = "WinHttpCloseHandle";
} }

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketcompleteupgrade
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketsend
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketreceive
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketshutdown
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketclose
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketqueryclosestatus
exports! { Ws {
    complete: (usize, usize) -> usize = "WinHttpWebSocketCompleteUpgrade";
    send: (usize, u32, *const c_void, u32) -> u32 = "WinHttpWebSocketSend";
    receive: (usize, *mut c_void, u32, *mut u32, *mut u32) -> u32 = "WinHttpWebSocketReceive";
    shutdown: (usize, u16, *const c_void, u32) -> u32 = "WinHttpWebSocketShutdown";
    close: (usize, u16, *const c_void, u32) -> u32 = "WinHttpWebSocketClose";
    query: (usize, *mut u16, *mut c_void, u32, *mut u32) -> u32 = "WinHttpWebSocketQueryCloseStatus";
} }

fn state() -> &'static WinHttpState {
    &default_os_ext().winhttp_ext
}

struct Global {
    _guard: MutexGuard<'static, ()>,
}

impl Global {
    fn acquire() -> Self {
        let _guard = lock_global_os_ext_for_test();
        state().detach_runtime_hooks();
        Self { _guard }
    }
}

impl Drop for Global {
    fn drop(&mut self) {
        state().detach_runtime_hooks();
    }
}

struct Request {
    session: usize,
    connection: usize,
    request: usize,
}

impl Http {
    fn request(self, port: u16, secure: bool) -> Request {
        self.request_with_session_flags(port, secure, 0)
    }

    fn request_with_session_flags(self, port: u16, secure: bool, session_flags: u32) -> Request {
        let host = wide("127.0.0.1");
        let target = wide("/websocket");
        let flags = if secure { WINHTTP_FLAG_SECURE } else { 0 };
        // SAFETY: Host and target are readable NUL-terminated UTF-16. The other strings are optional.
        unsafe {
            let session = (self.open)(
                ptr::null(),
                WINHTTP_ACCESS_TYPE_NO_PROXY,
                ptr::null(),
                ptr::null(),
                session_flags,
            );
            assert_ne!(session, 0);
            let connection = (self.connect)(session, host.as_ptr(), port, 0);
            assert_ne!(connection, 0);
            let request = (self.open_request)(
                connection,
                ptr::null(),
                target.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                flags,
            );
            assert_ne!(request, 0);
            assert_eq!((self.set_timeouts)(request, 2000, 2000, 2000, 2000), 1);
            assert_eq!(
                (self.set_option)(
                    request,
                    WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET,
                    ptr::null(),
                    0
                ),
                1
            );
            Request {
                session,
                connection,
                request,
            }
        }
    }

    fn exchange(self, request: usize) {
        assert_eq!(
            self.send(request, None),
            1,
            "send request: {}",
            state().last_error()
        );
        assert_eq!(self.receive_status(request), 101);
    }

    fn add_headers(self, request: usize, headers: &str, flags: u32) -> i32 {
        let headers = wide(headers);
        // SAFETY: The header block is readable and NUL-terminated.
        unsafe { (self.add_request_headers)(request, headers.as_ptr(), u32::MAX, flags) }
    }

    fn send(self, request: usize, headers: Option<&str>) -> i32 {
        let headers = headers.map(wide);
        let (header_ptr, len) = headers.as_ref().map_or((ptr::null(), 0), |header| {
            (header.as_ptr(), header.len() as u32 - 1)
        });
        // SAFETY: The optional headers are readable and there is no request body.
        unsafe { (self.send_request)(request, header_ptr, len, ptr::null(), 0, 0, 0) }
    }

    fn receive_status(self, request: usize) -> u32 {
        let mut status = 0u32;
        let mut size = 4;
        // SAFETY: The reserved pointer is NULL and both status outputs are writable.
        unsafe {
            assert_eq!((self.receive_response)(request, ptr::null_mut()), 1);
            assert_eq!(
                (self.query_headers)(
                    request,
                    WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                    ptr::null(),
                    (&raw mut status).cast(),
                    &mut size,
                    ptr::null_mut()
                ),
                1
            );
        }
        assert_eq!(size, 4);
        status
    }

    fn response_header(self, request: usize, name: &str) -> String {
        let name = wide(name);
        let mut value = [0u16; 16];
        let mut size = size_of_val(&value) as u32;
        // SAFETY: The name is NUL-terminated and the value and size outputs are writable.
        let result = unsafe {
            (self.query_headers)(
                request,
                WINHTTP_QUERY_CUSTOM,
                name.as_ptr(),
                value.as_mut_ptr().cast(),
                &mut size,
                ptr::null_mut(),
            )
        };
        assert_eq!(result, 1, "query response header: {}", state().last_error());
        String::from_utf16(&value[..size as usize / size_of::<u16>()]).unwrap()
    }

    fn read_body(self, request: usize, data: &mut [u8]) -> u32 {
        let mut read = SENTINEL;
        // SAFETY: The data slice and byte-count output are writable.
        let result = unsafe {
            (self.read_data)(
                request,
                data.as_mut_ptr().cast(),
                data.len() as u32,
                &mut read,
            )
        };
        assert_eq!(result, 1, "read response body: {}", state().last_error());
        read
    }

    fn release(self, handle: usize) {
        // SAFETY: The argument is an opaque handle value and never a pointer.
        assert_eq!(unsafe { (self.close_handle)(handle) }, 1);
    }

    fn release_parent_handles(self, request: Request) {
        self.release(request.request);
        self.release(request.connection);
        self.release(request.session);
    }
}

impl Ws {
    fn upgrade(self, request: usize) -> usize {
        // SAFETY: These ABI arguments are opaque integer values.
        let socket = unsafe { (self.complete)(request, CONTEXT) };
        assert_ne!(socket, 0, "complete upgrade: {}", state().last_error());
        assert_ne!(socket, request);
        socket
    }

    fn send_data(self, socket: usize, ty: u32, data: &[u8]) -> u32 {
        // SAFETY: The payload is readable and NULL is supplied only for size zero.
        unsafe { (self.send)(socket, ty, read_ptr(data), data.len() as u32) }
    }

    fn receive_data(self, socket: usize, data: &mut [u8]) -> (u32, u32, u32) {
        let mut count = SENTINEL;
        let mut ty = SENTINEL;
        // SAFETY: All three outputs are writable for the supplied lengths.
        let error = unsafe {
            (self.receive)(
                socket,
                data.as_mut_ptr().cast(),
                data.len() as u32,
                &mut count,
                &mut ty,
            )
        };
        (error, count, ty)
    }

    fn expect(self, socket: usize, size: usize, ty: u32, expected: &[u8]) {
        let mut data = vec![0xA5; size];
        assert_eq!(
            self.receive_data(socket, &mut data),
            (0, expected.len() as u32, ty)
        );
        assert_eq!(&data[..expected.len()], expected);
        assert!(data[expected.len()..].iter().all(|&b| b == 0xA5));
    }

    fn expect_receive_error(self, socket: usize, error: u32) {
        let mut buffer = [0xA5; 8];
        assert_eq!(
            self.receive_data(socket, &mut buffer),
            (error, SENTINEL, SENTINEL)
        );
        assert_eq!(buffer, [0xA5; 8]);
    }

    fn end(self, socket: usize, status: u16, reason: &[u8], shutdown: bool) -> u32 {
        let call = if shutdown { self.shutdown } else { self.close };
        // SAFETY: The reason is readable and NULL is supplied only for size zero.
        unsafe { call(socket, status, read_ptr(reason), reason.len() as u32) }
    }

    fn query_reason(self, socket: usize, reason: &mut [u8]) -> (u32, u16, u32) {
        let mut status = u16::MAX;
        let mut size = SENTINEL;
        let buffer = if reason.is_empty() {
            ptr::null_mut()
        } else {
            reason.as_mut_ptr().cast()
        };
        // SAFETY: Each output is writable for the supplied length and NULL is allowed for size zero.
        let error =
            unsafe { (self.query)(socket, &mut status, buffer, reason.len() as u32, &mut size) };
        (error, status, size)
    }
}

fn read_ptr(bytes: &[u8]) -> *const c_void {
    if bytes.is_empty() {
        ptr::null()
    } else {
        bytes.as_ptr().cast()
    }
}

// Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.2
// Read only the short frames scripted below. Retain surplus stream bytes between frames.
struct Wire {
    io: PeerIo,
    pending: VecDeque<u8>,
}

impl Wire {
    fn take(&mut self, count: usize) -> Vec<u8> {
        let bytes = self.take_until_eof(count);
        assert_eq!(bytes.len(), count, "EOF before masked client frame");
        bytes
    }

    fn take_until_eof(&mut self, count: usize) -> Vec<u8> {
        let deadline = Instant::now() + SERVER_TIMEOUT;
        while self.pending.len() < count {
            let bytes = self.io.read_app(deadline);
            if bytes.is_empty() {
                break;
            }
            self.pending.extend(bytes);
        }
        let available = count.min(self.pending.len());
        self.pending.drain(..available).collect()
    }

    fn expect_frame(&mut self, first: u8, expected: &[u8]) {
        assert!(expected.len() <= 125);
        assert_eq!(self.take(2), [first, 0x80 | expected.len() as u8]);
        let mask = self.take(4);
        let mut payload = self.take(expected.len());
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte ^= mask[i % 4];
        }
        assert_eq!(payload, expected);
    }

    fn send(&mut self, data: &[u8]) {
        self.io.send(data);
    }

    fn eof(mut self) {
        assert!(self.pending.is_empty(), "unexpected extra frame bytes");
        self.io.expect_eof();
    }
}

fn peer(
    secure: bool,
    first_frame: &'static [u8],
    script: impl FnOnce(Wire) + Send + 'static,
) -> Peer {
    let tls = secure.then(|| {
        let (trust, server) = tls_peer();
        state().enable_loopback_tls(trust);
        server
    });
    Peer::start(tls, move |mut io| {
        let request = io.read_request();
        let mut reply = switching_protocols(&request_accept(&request)).into_bytes();
        reply.extend_from_slice(b"\r\n");
        reply.extend_from_slice(first_frame);
        io.send(&reply);
        script(Wire {
            io,
            pending: VecDeque::new(),
        });
    })
}

fn upgrade(http: Http, ws: Ws, port: u16, secure: bool) -> usize {
    let request = http.request(port, secure);
    http.exchange(request.request);
    let handle = ws.upgrade(request.request);
    http.release_parent_handles(request);
    handle
}

#[test]
fn aeg_f1_win64_add_if_new_preserves_the_only_offer() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    for secure in [false, true] {
        for selected in ["one", "two"] {
            let tls = secure.then(|| {
                let (trust, server) = tls_peer();
                state().enable_loopback_tls(trust);
                server
            });
            let server = Peer::start(tls, move |mut io| {
                let request = io.read_request();
                assert_eq!(header_values(&request, "Sec-WebSocket-Protocol"), ["one"]);
                let mut reply = format!(
                    "{}Sec-WebSocket-Protocol: {selected}\r\n\r\n",
                    switching_protocols(&request_accept(&request)),
                )
                .into_bytes();
                if selected == "one" {
                    reply.extend_from_slice(HI);
                }
                io.send(&reply);
                io.expect_eof();
            });
            let request = http.request(server.address.port(), secure);
            let handle = request.request;
            assert_eq!(
                http.add_headers(
                    handle,
                    "Sec-WebSocket-Protocol: one\r\n",
                    WINHTTP_ADDREQ_FLAG_ADD
                ),
                1
            );
            let duplicate = http.add_headers(
                handle,
                "sec-websocket-protocol: two\r\n",
                WINHTTP_ADDREQ_FLAG_ADD_IF_NEW,
            );
            // The mapping to 87 is the local WinHTTP compatibility assumption.
            assert_eq!(
                (duplicate, state().last_error()),
                (0, ERROR_INVALID_PARAMETER)
            );
            http.exchange(handle);
            if selected == "one" {
                let socket = ws.upgrade(handle);
                ws.expect(socket, 2, TEXT, b"Hi");
                http.release(socket);
            } else {
                // SAFETY: CompleteUpgrade takes opaque integer values.
                let socket = unsafe { (ws.complete)(handle, CONTEXT) };
                assert_eq!(
                    (socket, state().last_error()),
                    (0, ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
                );
                assert_win64_retry_blocked(http, handle, ERROR_WINHTTP_INCORRECT_HANDLE_STATE);
            }
            http.release_parent_handles(request);
            server.finish();
            assert_eq!(state().open_handle_count(), 0);
        }
    }
}

fn assert_win64_retry_blocked(http: Http, request: usize, error: u32) {
    let result = http.send(request, Some("X-Attempt: forbidden\r\n"));
    assert_eq!((result, state().last_error()), (0, error));
}

#[derive(Clone, Copy)]
enum Win64RetryRead {
    UntilZero,
    Exact,
    Empty204,
}

#[test]
fn aeg_f2_win64_retries_same_request_after_refusal() {
    let _global = Global::acquire();
    for secure in [false, true] {
        for read in [
            Win64RetryRead::UntilZero,
            Win64RetryRead::Exact,
            Win64RetryRead::Empty204,
        ] {
            check_win64_retry(secure, read);
        }
    }
}

fn check_win64_retry(secure: bool, read: Win64RetryRead) {
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let (first_tls, second_tls) = if secure {
        let chain = TestCaAndLeaf::new("localhost", &[IpAddr::V4(Ipv4Addr::LOCALHOST)], 0x67);
        let first = LoopbackTlsServer::new(
            chain.leaf_priv,
            chain.leaf_cert.clone(),
            vec![chain.root_cert.clone()],
        );
        let second =
            LoopbackTlsServer::new(chain.leaf_priv, chain.leaf_cert, vec![chain.root_cert]);
        state().enable_loopback_tls(chain.trust_store);
        (Some(first), Some(second))
    } else {
        (None, None)
    };
    let request = http.request(listener.local_addr().unwrap().port(), secure);
    let handle = request.request;
    assert_eq!(
        http.add_headers(handle, "X-Keep: stays\r\n", WINHTTP_ADDREQ_FLAG_ADD),
        1
    );
    let empty = matches!(read, Win64RetryRead::Empty204);
    let incorrect = ERROR_WINHTTP_INCORRECT_HANDLE_STATE;
    thread::scope(|scope| {
        let (seen, first_request) = mpsc::channel();
        let (release, respond) = mpsc::channel();
        let server = scope.spawn(move || {
            let mut first = accept_retry_connection(&listener).expect("first Win64 request");
            first.tls = first_tls;
            let first_head = first.read_request();
            request_accept(&first_head);
            assert!(first_head.starts_with("GET /websocket HTTP/1.1\r\n"));
            assert_eq!(header_values(&first_head, "X-Keep"), ["stays"]);
            assert_eq!(header_values(&first_head, "X-Attempt"), ["first"]);
            assert_eq!(header_values(&first_head, "X-First-Only"), ["yes"]);
            seen.send(()).unwrap();
            respond.recv_timeout(SERVER_TIMEOUT).unwrap();
            // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-6.3
            if empty {
                first.send(b"HTTP/1.1 204 No Content\r\nX-Reply: first\r\n\r\n");
            } else {
                first.send(
                    b"HTTP/1.1 403 Forbidden\r\nX-Reply: first\r\nContent-Length: 3\r\n\r\nno!",
                );
            }
            first.expect_eof();

            let mut second = accept_retry_connection(&listener).expect("second Win64 request");
            second.tls = second_tls;
            let second_head = second.read_request();
            let accept = request_accept(&second_head);
            assert!(second_head.starts_with("GET /websocket HTTP/1.1\r\n"));
            assert_ne!(
                header_values(&first_head, "Sec-WebSocket-Key"),
                header_values(&second_head, "Sec-WebSocket-Key")
            );
            assert_eq!(header_values(&second_head, "X-Keep"), ["stays"]);
            assert_eq!(header_values(&second_head, "X-Attempt"), ["second"]);
            assert!(header_values(&second_head, "X-First-Only").is_empty());
            let mut response =
                format!("{}X-Reply: second\r\n\r\n", switching_protocols(&accept)).into_bytes();
            response.extend_from_slice(HI);
            second.send(&response);
            second.expect_eof();
        });

        let send =
            scope.spawn(|| http.send(handle, Some("X-Attempt: first\r\nX-First-Only: yes\r\n")));
        first_request.recv_timeout(SERVER_TIMEOUT).unwrap();
        assert_win64_retry_blocked(http, handle, incorrect);
        release.send(()).unwrap();
        assert_eq!(send.join().unwrap(), 1);
        assert_win64_retry_blocked(http, handle, incorrect);
        assert_eq!(http.receive_status(handle), if empty { 204 } else { 403 });
        assert_eq!(http.response_header(handle, "X-Reply"), "first");
        if !empty {
            let mut body = [0; 3];
            assert_eq!(http.read_body(handle, &mut body[..1]), 1);
            assert_win64_retry_blocked(http, handle, incorrect);
            assert_eq!(http.read_body(handle, &mut body[1..]), 2);
            assert_eq!(&body, b"no!");
            if matches!(read, Win64RetryRead::UntilZero) {
                assert_eq!(http.read_body(handle, &mut body), 0);
            }
        }

        let retry = http.send(handle, Some("X-Attempt: second\r\n"));
        assert_eq!((retry, state().last_error()), (1, ERROR_SUCCESS));
        assert_eq!(http.receive_status(handle), 101);
        assert_eq!(http.response_header(handle, "X-Reply"), "second");
        assert_win64_retry_blocked(http, handle, incorrect);
        let socket = ws.upgrade(handle);
        // SAFETY: CompleteUpgrade takes opaque integer values.
        let repeated = unsafe { (ws.complete)(handle, CONTEXT) };
        assert_eq!((repeated, state().last_error()), (0, incorrect));
        http.release_parent_handles(request);
        assert_win64_retry_blocked(http, handle, ERROR_INVALID_HANDLE);
        ws.expect(socket, 2, TEXT, b"Hi");
        http.release(socket);
        server.join().unwrap();
    });
    assert_eq!(state().open_handle_count(), 0);
}

#[test]
fn ws_live_upgrade() {
    let _global = Global::acquire();
    let http = Http::resolve();
    let server = peer(false, HI, Wire::eof);
    let request = http.request(server.address.port(), false);
    http.exchange(request.request);

    let ws = Ws::resolve();
    let socket = ws.upgrade(request.request);
    http.release_parent_handles(request);
    let mut context = 0usize;
    let mut size = size_of::<usize>() as u32;
    // SAFETY: Both outputs are writable for their supplied sizes.
    assert_eq!(
        unsafe {
            (http.query_option)(socket, CONTEXT_OPTION, (&raw mut context).cast(), &mut size)
        },
        1
    );
    assert_eq!((context, size), (CONTEXT, size_of::<usize>() as u32));
    ws.expect(socket, 1, TEXT_FRAGMENT, b"H");
    ws.expect(socket, 1, TEXT, b"i");
    http.release(socket);
    server.finish();
    assert_eq!(state().open_handle_count(), 0);
}

#[test]
fn ws_recorder_correlates_two_upgrades_without_confidential_values() {
    const OUTBOUND: &str = "synthetic-websocket-outbound-content";
    const INBOUND: &str = "synthetic-websocket-inbound-content";
    const SENT_REASON: &str = "synthetic-websocket-local-reason";
    const PEER_REASON: &str = "synthetic-websocket-peer-reason";
    const HEADER_VALUE: &str = "synthetic-websocket-header-value";
    const COMPLETE: &str = "WinHttpWebSocketCompleteUpgrade";

    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let recorder = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
        "winhttp-websocket-recorder-test",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    )));
    state().attach_recorder(Arc::clone(&recorder));

    let mut sockets = Vec::new();
    let mut expected = Vec::new();
    for _ in 0..2 {
        let server = Peer::start(None, |mut io| {
            let request = io.read_request();
            let mut handshake = switching_protocols(&request_accept(&request));
            handshake.push_str(&format!("X-Probe: {HEADER_VALUE}\r\n\r\n"));
            let mut response = handshake.into_bytes();
            // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.2
            response.extend([0x81, INBOUND.len() as u8]);
            response.extend_from_slice(INBOUND.as_bytes());
            io.send(&response);
            let mut wire = Wire {
                io,
                pending: VecDeque::new(),
            };
            wire.expect_frame(0x81, OUTBOUND.as_bytes());
            let mut close_payload = b"\x03\xE8".to_vec();
            close_payload.extend_from_slice(SENT_REASON.as_bytes());
            wire.expect_frame(0x88, &close_payload);
            let mut reply = vec![0x88, (2 + PEER_REASON.len()) as u8, 0x03, 0xE8];
            reply.extend_from_slice(PEER_REASON.as_bytes());
            wire.send(&reply);
            wire.eof();
        });

        let request = http.request(server.address.port(), false);
        http.exchange(request.request);
        let id = request.request;
        let socket = ws.upgrade(id);
        expected.push((
            COMPLETE.to_owned(),
            format!("{COMPLETE}(request=0x{id:x}) -> socket=0x{socket:x}"),
            0,
        ));
        // SAFETY: CompleteUpgrade takes opaque integer values.
        assert_eq!(unsafe { (ws.complete)(id, CONTEXT) }, 0);
        let error = ERROR_WINHTTP_INCORRECT_HANDLE_STATE;
        assert_eq!(state().last_error(), error);
        expected.push((
            COMPLETE.to_owned(),
            format!("{COMPLETE}(request=0x{id:x}) -> {error}"),
            error,
        ));
        http.release_parent_handles(request);
        sockets.push((socket, server));
    }
    assert_eq!(state().open_handle_count(), 2);
    assert_ne!(sockets[0].0, sockets[1].0);

    for (socket, server) in sockets {
        assert_eq!(
            ws.query_reason(socket, &mut []),
            (INVALID_OPERATION, u16::MAX, SENTINEL)
        );
        assert_eq!(ws.send_data(socket, TEXT, OUTBOUND.as_bytes()), 0);
        ws.expect(socket, INBOUND.len(), TEXT, INBOUND.as_bytes());
        assert_eq!(
            ws.end(socket, NORMAL_CLOSURE, SENT_REASON.as_bytes(), true),
            0
        );
        ws.expect(socket, 1, CLOSE, b"");
        let mut reason = [0; PEER_REASON.len()];
        assert_eq!(
            ws.query_reason(socket, &mut reason),
            (0, NORMAL_CLOSURE, PEER_REASON.len() as u32)
        );
        assert_eq!(reason.as_slice(), PEER_REASON.as_bytes());
        assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
        http.release(socket);
        assert_eq!(
            ws.send_data(socket, TEXT, OUTBOUND.as_bytes()),
            ERROR_INVALID_HANDLE
        );
        ws.expect_receive_error(socket, ERROR_INVALID_HANDLE);
        assert_eq!(
            ws.end(socket, NORMAL_CLOSURE, SENT_REASON.as_bytes(), true),
            ERROR_INVALID_HANDLE
        );
        assert_eq!(
            ws.end(socket, NORMAL_CLOSURE, SENT_REASON.as_bytes(), false),
            ERROR_INVALID_HANDLE
        );
        assert_eq!(
            ws.query_reason(socket, &mut reason),
            (ERROR_INVALID_HANDLE, u16::MAX, SENTINEL)
        );
        server.finish();

        for (operation, code) in [
            ("QueryCloseStatus", INVALID_OPERATION),
            ("Send", 0),
            ("Receive", 0),
            ("Shutdown", 0),
            ("Receive", 0),
            ("QueryCloseStatus", 0),
            ("Close", 0),
            ("Send", ERROR_INVALID_HANDLE),
            ("Receive", ERROR_INVALID_HANDLE),
            ("Shutdown", ERROR_INVALID_HANDLE),
            ("Close", ERROR_INVALID_HANDLE),
            ("QueryCloseStatus", ERROR_INVALID_HANDLE),
        ] {
            let symbol = format!("WinHttpWebSocket{operation}");
            let message = format!("{symbol}(socket=0x{socket:x}) -> {code}");
            expected.push((symbol, message, code));
        }
    }
    assert_eq!(state().open_handle_count(), 0);

    let events = recorder.events();
    let context_hex = format!("{CONTEXT:x}");
    let context_decimal = CONTEXT.to_string();
    for line in events.iter().map(|event| event.to_json_line()) {
        for secret in [
            OUTBOUND,
            INBOUND,
            SENT_REASON,
            PEER_REASON,
            HEADER_VALUE,
            &context_hex,
            &context_decimal,
        ] {
            assert!(
                !line.contains(secret),
                "confidential content recorded in {line}"
            );
        }
    }

    let actual: Vec<_> = events
        .iter()
        .filter(|event| {
            event.kind == "hle.winhttp"
                && matches!(event.fields.get("symbol"),
            Some(TelemetryValue::Str(symbol)) if symbol.starts_with("WinHttpWebSocket"))
        })
        .collect();
    assert_eq!(actual.len(), expected.len());
    for (event, (symbol, message, code)) in actual.into_iter().zip(expected) {
        assert_eq!(event.message, message);
        assert_eq!(
            event.fields.get("symbol"),
            Some(&TelemetryValue::Str(symbol))
        );
        assert_eq!(
            event.fields.get("error_code"),
            Some(&TelemetryValue::U64(code.into()))
        );
    }
}

fn data_and_local_shutdown(secure: bool) {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let server = peer(secure, HI, |mut wire| {
        wire.expect_frame(0x01, b"\xC3");
        wire.expect_frame(0x80, b"\xA9");
        wire.expect_frame(0x82, b"\x00\xFF\x00");
        wire.expect_frame(0x81, b"");
        wire.send(b"\x01\x01\xC3\x89\x02ok");
        wire.expect_frame(0x8A, b"ok");
        // The continuation spans three TLS records; the final record carries more frames.
        wire.send(b"\x80");
        wire.send(b"\x01");
        wire.send(b"\xA9\x82\x03\x00\xFF\x00\x82\x00");

        wire.expect_frame(0x02, b"\x00\xFF");
        wire.send(b"\x89\x01s\x02\x02\x00\xFF");
        wire.expect_frame(0x8A, b"s");
        wire.expect_frame(0x80, b"\x00");
        wire.send(b"\x89\x01\x00\x80\x01\x00");
        wire.expect_frame(0x8A, b"\x00");

        let mut close = vec![0x03, 0xE8];
        close.extend([b'X'; 123]);
        wire.expect_frame(0x88, &close);
        wire.send(b"\x88\x04\x03\xE9\xC3\xA9");
        wire.eof();
    });
    let socket = upgrade(http, ws, server.address.port(), secure);
    assert_eq!(state().open_handle_count(), 1);
    ws.expect(socket, 1, TEXT_FRAGMENT, b"H");
    ws.expect(socket, 1, TEXT, b"i");

    assert_eq!(ws.send_data(socket, TEXT_FRAGMENT, b"\xC3"), 0);
    assert_eq!(
        ws.send_data(socket, BINARY, b"wrong type"),
        ERROR_INVALID_PARAMETER
    );
    assert_eq!(ws.send_data(socket, TEXT, b"\xA9"), 0);
    assert_eq!(ws.send_data(socket, BINARY, b"\x00\xFF\x00"), 0);
    assert_eq!(ws.send_data(socket, TEXT, b""), 0);
    ws.expect(socket, 8, TEXT_FRAGMENT, b"\xC3");
    ws.expect(socket, 8, TEXT, b"\xA9");
    ws.expect(socket, 1, BINARY_FRAGMENT, b"\x00");
    ws.expect(socket, 8, BINARY, b"\xFF\x00");
    ws.expect(socket, 8, BINARY, b"");

    assert_eq!(ws.send_data(socket, BINARY_FRAGMENT, b"\x00\xFF"), 0);
    ws.expect(socket, 8, BINARY_FRAGMENT, b"\x00\xFF");
    assert_eq!(ws.send_data(socket, BINARY, b"\x00"), 0);
    ws.expect(socket, 8, BINARY, b"\x00");

    let mut reason = [0xA5; 2];
    assert_eq!(
        ws.query_reason(socket, &mut reason),
        (INVALID_OPERATION, u16::MAX, SENTINEL)
    );
    assert_eq!(reason, [0xA5; 2]);
    assert_eq!(
        ws.end(socket, NORMAL_CLOSURE, b"\xFF", false),
        ERROR_INVALID_PARAMETER
    );
    assert_eq!(ws.end(socket, 1006, b"", false), ERROR_INVALID_PARAMETER);
    assert_eq!(ws.end(socket, NORMAL_CLOSURE, &[b'X'; 123], true), 0);
    assert_eq!(
        ws.send_data(socket, TEXT, b"after shutdown"),
        INVALID_OPERATION
    );
    ws.expect(socket, 8, CLOSE, b"");
    assert_eq!(
        ws.query_reason(socket, &mut []),
        (ERROR_INSUFFICIENT_BUFFER, u16::MAX, 2)
    );
    assert_eq!(
        ws.query_reason(socket, &mut reason[..1]),
        (ERROR_INSUFFICIENT_BUFFER, u16::MAX, 2)
    );
    assert_eq!(reason, [0xA5; 2]);
    assert_eq!(ws.query_reason(socket, &mut reason), (0, 1001, 2));
    assert_eq!(reason, *b"\xC3\xA9");
    assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
    assert_eq!(ws.query_reason(socket, &mut reason), (0, 1001, 2));
    assert_eq!(state().open_handle_count(), 1);
    http.release(socket);
    ws.expect_receive_error(socket, ERROR_INVALID_HANDLE);
    server.finish();
    assert_eq!(state().open_handle_count(), 0);
}

#[test]
fn ws_fragmented_data_shutdown_then_close() {
    data_and_local_shutdown(false);
}

#[test]
fn wss_fragmented_data_shutdown_then_close() {
    data_and_local_shutdown(true);
}

fn check_shutdown_reason(secure: bool, reason: &[u8], shutdown: impl FnOnce(Ws, usize)) {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.5.1
    let mut client_close = NORMAL_CLOSURE.to_be_bytes().to_vec();
    client_close.extend_from_slice(reason);
    let server = peer(secure, b"", move |mut wire| {
        wire.expect_frame(0x88, &client_close);
        wire.send(b"\x88\x04\x03\xE9ok");
        wire.eof();
    });
    let socket = upgrade(http, ws, server.address.port(), secure);
    assert_eq!(state().open_handle_count(), 1);
    shutdown(ws, socket);
    assert_eq!(state().open_handle_count(), 1);
    ws.expect(socket, 8, CLOSE, b"");
    let mut peer_reason = [0; 2];
    assert_eq!(ws.query_reason(socket, &mut peer_reason), (0, 1001, 2));
    assert_eq!(peer_reason, *b"ok");
    assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
    server.finish();
    assert_eq!(state().open_handle_count(), 1);
    http.release(socket);
    ws.expect_receive_error(socket, ERROR_INVALID_HANDLE);
    assert_eq!(state().open_handle_count(), 0);
}

#[test]
fn aeg_f4_shutdown_accepts_valid_reason_boundaries() {
    for secure in [false, true] {
        for reason in [&[][..], &[b'X'; 123][..]] {
            check_shutdown_reason(secure, reason, |ws, socket| {
                assert_eq!(ws.end(socket, NORMAL_CLOSURE, reason, true), 0);
            });
        }
    }
}

#[test]
fn aeg_f4_local_invalid_shutdown_length_allows_immediate_retry() {
    // This records AnotherLayer's local parameter validation pending a native Windows comparison.
    let reason = [b'X'; 124];
    for secure in [false, true] {
        check_shutdown_reason(secure, &reason[..123], |ws, socket| {
            let invalid = ws.end(socket, NORMAL_CLOSURE, &reason, true);
            let retry = ws.end(socket, NORMAL_CLOSURE, &reason[..123], true);
            assert_eq!(
                (invalid, retry),
                (ERROR_INVALID_PARAMETER, 0),
                "TLS={secure}"
            );
        });
    }
}

fn shutdown_drains_tls_alert(staged_alert_bytes: Option<usize>) {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let (sent_records, records_ready) = mpsc::channel();
    let (sent_alert, alert_ready) = mpsc::channel();
    let server = peer(true, b"", move |mut wire| {
        wire.expect_frame(0x88, b"\x03\xE8");
        // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.2
        let (mut frames, alert) = wire
            .io
            .encode_tls_shutdown(b"\x89\x01p\x81\x02Hi\x88\x02\x03\xE8");
        let (staged, rest) = alert.split_at(staged_alert_bytes.unwrap_or(alert.len()));
        frames.extend_from_slice(staged);
        wire.io.send_wire(&frames);
        sent_records.send(frames.len()).unwrap();

        wire.expect_frame(0x8A, b"p");
        if !rest.is_empty() {
            // Gate the rest of the alert on the actual Pong so the first batch is decoded alone.
            wire.io.send_wire(rest);
        }
        sent_alert.send(()).unwrap();
        assert!(
            wire.pending.is_empty(),
            "unexpected bytes after masked Pong"
        );
        wire.io.expect_eof();
        assert!(
            wire.io.tls_close_notify_received(),
            "missing client TLS close_notify"
        );
    });
    let socket = upgrade(http, ws, server.address.port(), true);
    assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", true), 0);
    let encrypted_len = records_ready.recv_timeout(SERVER_TIMEOUT).unwrap();
    // TCP read boundaries are unspecified. Stage the exact encrypted batch from the actual
    // loopback socket to control how much of the alert the first TLS decoder input contains.
    let client = state().websocket(socket).unwrap();
    client
        .buffer_tls_records_for_test(encrypted_len, SERVER_TIMEOUT)
        .unwrap();

    ws.expect(socket, 2, TEXT, b"Hi");
    ws.expect(socket, 2, CLOSE, b"");
    alert_ready.recv_timeout(SERVER_TIMEOUT).unwrap();
    assert_eq!(
        client.tls_close_notify_received_for_test(),
        staged_alert_bytes.is_none()
    );
    assert_eq!(ws.query_reason(socket, &mut []), (0, NORMAL_CLOSURE, 0));
    assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
    assert!(client.tls_close_notify_received_for_test());
    assert_eq!(ws.query_reason(socket, &mut []), (0, NORMAL_CLOSURE, 0));
    drop(client);
    http.release(socket);
    server.finish();
    assert_eq!(state().open_handle_count(), 0);
}

#[test]
fn wss_shutdown_drains_coalesced_tls_alert() {
    shutdown_drains_tls_alert(None);
}

#[test]
fn wss_shutdown_drains_split_tls_alert() {
    shutdown_drains_tls_alert(Some(0));
}

#[test]
fn wss_shutdown_drains_fragmented_tls_alert() {
    // Stage the five-byte TLS record header and one byte of ciphertext.
    shutdown_drains_tls_alert(Some(6));
}

#[test]
fn wss_shutdown_drains_without_peer_tls_alert() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let server = peer(true, b"", |mut wire| {
        wire.expect_frame(0x88, b"\x03\xE8");
        wire.send(b"\x88\x02\x03\xE8");
        wire.io.expect_eof();
        assert!(wire.io.tls_close_notify_received());
    });
    let request = http.request(server.address.port(), true);
    // SAFETY: The request handle is live and no guest pointers are passed.
    assert_eq!(
        unsafe { (http.set_timeouts)(request.request, 0, 0, 0, 0) },
        1
    );
    http.exchange(request.request);
    let socket = ws.upgrade(request.request);
    http.release_parent_handles(request);
    assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", true), 0);
    ws.expect(socket, 2, CLOSE, b"");
    configure_close_timeout(http, socket, Some(0));
    let started = Instant::now();
    assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(!state()
        .websocket(socket)
        .unwrap()
        .tls_close_notify_received_for_test());
    http.release(socket);
    server.finish();
}

#[test]
fn wss_close_drains_peer_tcp_half_close() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let (half_closed, wait_for_half_close) = mpsc::channel();
    let server = peer(true, b"", move |mut wire| {
        wire.expect_frame(0x88, b"\x03\xE8");
        wire.send(b"\x88\x02\x03\xE8");
        wire.io.shutdown_write();
        half_closed.send(()).unwrap();
        assert!(
            wire.pending.is_empty(),
            "unexpected bytes after masked Close"
        );
        wire.io.expect_eof();
        // The loopback TLS decoder rejects duplicate client alerts.
        assert!(wire.io.tls_close_notify_received());
    });
    let socket = upgrade(http, ws, server.address.port(), true);
    assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", true), 0);
    ws.expect(socket, 2, CLOSE, b"");
    wait_for_half_close.recv_timeout(SERVER_TIMEOUT).unwrap();

    assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
    assert!(state()
        .websocket(socket)
        .unwrap()
        .tls_socket_eof_received_for_test());
    assert_eq!(ws.query_reason(socket, &mut []), (0, NORMAL_CLOSURE, 0));
    server.finish();
    http.release(socket);
    assert_eq!(state().open_handle_count(), 0);
}

#[test]
fn wss_release_cancels_active_close_tls_drain() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let server = peer(true, b"", |mut wire| {
        wire.expect_frame(0x88, b"\x03\xE8");
        wire.send(b"\x88\x02\x03\xE8");
        assert!(
            wire.pending.is_empty(),
            "unexpected bytes after masked Close"
        );
        wire.io.expect_eof();
        assert!(!wire.io.tls_close_notify_received());
    });
    let socket = upgrade(http, ws, server.address.port(), true);
    let client = Arc::downgrade(&state().websocket(socket).unwrap());
    assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", true), 0);
    ws.expect(socket, 2, CLOSE, b"");

    let (entered, wait_for_drain) = mpsc::channel();
    let (release, wait_for_release) = mpsc::channel();
    thread::scope(|scope| {
        let close = scope.spawn(move || {
            transport::before_next_socket_read_for_test(move || {
                entered.send(()).unwrap();
                wait_for_release.recv_timeout(SERVER_TIMEOUT).unwrap();
                Ok(())
            });
            ws.end(socket, NORMAL_CLOSURE, b"", false)
        });
        // Receive already consumed the peer Close. The next socket read is the TLS drain.
        let draining = wait_for_drain.recv_timeout(SERVER_TIMEOUT);
        http.release(socket);
        let released = release.send(());
        assert_eq!(draining, Ok(()));
        released.unwrap();
        assert_eq!(close.join().unwrap(), CANCELLED);
    });
    ws.expect_receive_error(socket, ERROR_INVALID_HANDLE);
    assert!(client.upgrade().is_none());
    server.finish();
    assert_eq!(state().open_handle_count(), 0);
}

#[test]
fn ws_peer_close_with_maximum_reason_and_wss_empty_close() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    for (secure, status, reason) in [
        (false, NORMAL_CLOSURE, &[b'x'; 123][..]),
        (true, NO_STATUS, &[][..]),
    ] {
        let server = peer(secure, b"", move |mut wire| {
            let close = if reason.is_empty() {
                vec![0x88, 0]
            } else {
                let mut frame = vec![0x88, 125, 0x03, 0xE8];
                frame.extend(reason);
                frame
            };
            wire.send(&close);
            wire.expect_frame(0x88, &close[2..]);
            wire.eof();
        });
        let socket = upgrade(http, ws, server.address.port(), secure);
        ws.expect(socket, 4, CLOSE, b"");
        let mut data = vec![0; reason.len()];
        assert_eq!(
            ws.query_reason(socket, &mut data),
            (0, status, reason.len() as u32)
        );
        assert_eq!(data, reason);
        assert_eq!(ws.end(socket, status, reason, false), 0);
        http.release(socket);
        server.finish();
        assert_eq!(state().open_handle_count(), 0);
    }
}

#[test]
fn ws_bad_parameters_handles_and_states_leave_outputs_intact() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let server = peer(false, HI, Wire::eof);
    let request = http.request(server.address.port(), false);

    let timeout = 250u32;
    let mut value = SENTINEL;
    let mut size = 4;
    // SAFETY: The timeout pointer and both query outputs refer to valid DWORDs.
    unsafe {
        assert_eq!(
            (http.set_option)(
                request.request,
                CLOSE_TIMEOUT_OPTION,
                (&raw const timeout).cast(),
                4
            ),
            0
        );
        assert_eq!(state().last_error(), ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        assert_eq!(
            (http.query_option)(
                request.session,
                CLOSE_TIMEOUT_OPTION,
                (&raw mut value).cast(),
                &mut size
            ),
            0
        );
        assert_eq!(state().last_error(), ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    }
    assert_eq!((value, size), (SENTINEL, 4));

    // SAFETY: CompleteUpgrade takes opaque integer values.
    assert_eq!(unsafe { (ws.complete)(request.session, CONTEXT) }, 0);
    assert_eq!(state().last_error(), ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    assert_eq!(unsafe { (ws.complete)(request.request, CONTEXT) }, 0);
    assert_eq!(state().last_error(), ERROR_WINHTTP_INCORRECT_HANDLE_STATE);
    ws.expect_receive_error(request.request, ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    assert_eq!(
        ws.send_data(request.connection, BINARY, b"wrong handle"),
        ERROR_WINHTTP_INCORRECT_HANDLE_TYPE
    );
    assert_eq!(
        ws.end(request.session, NORMAL_CLOSURE, b"", false),
        ERROR_WINHTTP_INCORRECT_HANDLE_TYPE
    );
    assert_eq!(
        ws.end(request.session, NORMAL_CLOSURE, b"", true),
        ERROR_WINHTTP_INCORRECT_HANDLE_TYPE
    );
    assert_eq!(
        ws.query_reason(request.request, &mut []),
        (ERROR_WINHTTP_INCORRECT_HANDLE_TYPE, u16::MAX, SENTINEL)
    );
    http.exchange(request.request);
    let socket = ws.upgrade(request.request);
    assert_eq!(unsafe { (ws.complete)(request.request, CONTEXT) }, 0);
    assert_eq!(state().last_error(), ERROR_WINHTTP_INCORRECT_HANDLE_STATE);
    http.release_parent_handles(request);

    assert_eq!(ws.send_data(socket, CLOSE, b""), ERROR_INVALID_PARAMETER);
    assert_eq!(ws.send_data(socket, SENTINEL, b""), ERROR_INVALID_PARAMETER);
    // SAFETY: Invalid NULL buffer is intentionally rejected before any access.
    assert_eq!(
        unsafe { (ws.send)(socket, BINARY, ptr::null(), 1) },
        ERROR_INVALID_PARAMETER
    );
    let mut buffer = [0xA5; 4];
    let mut kind = SENTINEL;
    // SAFETY: Outputs other than the intentionally NULL count are valid.
    let result = unsafe {
        (ws.receive)(
            socket,
            buffer.as_mut_ptr().cast(),
            4,
            ptr::null_mut(),
            &mut kind,
        )
    };
    assert_eq!(
        (result, kind, buffer),
        (ERROR_INVALID_PARAMETER, SENTINEL, [0xA5; 4])
    );
    ws.expect(socket, 4, TEXT, b"Hi");
    http.release(socket);
    assert_eq!(ws.send_data(socket, BINARY, b""), ERROR_INVALID_HANDLE);
    assert_eq!(
        ws.end(socket, NORMAL_CLOSURE, b"", true),
        ERROR_INVALID_HANDLE
    );
    assert_eq!(
        ws.end(socket, NORMAL_CLOSURE, b"", false),
        ERROR_INVALID_HANDLE
    );
    assert_eq!(
        ws.query_reason(socket, &mut []),
        (ERROR_INVALID_HANDLE, u16::MAX, SENTINEL)
    );
    server.finish();
    assert_eq!(state().open_handle_count(), 0);
}

#[test]
fn ws_releasing_request_before_complete_upgrade_aborts_transport() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let server = peer(false, b"", Wire::eof);
    let request = http.request(server.address.port(), false);
    http.exchange(request.request);
    let stale = request.request;
    http.release_parent_handles(request);
    // SAFETY: CompleteUpgrade takes opaque integer values.
    assert_eq!(unsafe { (ws.complete)(stale, CONTEXT) }, 0);
    assert_eq!(state().last_error(), ERROR_INVALID_HANDLE);
    server.finish();
    assert_eq!(state().open_handle_count(), 0);
}

#[test]
fn ws_early_eof_and_invalid_server_reply_preserve_receive_outputs() {
    const RECEIVE: &str = "WinHttpWebSocketReceive";
    const CLOSE_CALL: &str = "WinHttpWebSocketClose";
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let recorder = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
        "winhttp-websocket-rejected-frame-test",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    )));
    state().attach_recorder(Arc::clone(&recorder));

    let mut expected = Vec::new();
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-7.4.1
    for (first_frame, error, close_payload, category) in [
        (
            &b"\xC1\x00"[..],
            INVALID_SERVER_RESPONSE,
            Some(&b"\x03\xEA"[..]),
            Some("invalid_frame"),
        ),
        (
            &b"\x81\x01\xFF"[..],
            INVALID_SERVER_RESPONSE,
            Some(&b"\x03\xEF"[..]),
            Some("invalid_utf8"),
        ),
        // A 64-bit length of 1 MiB + 1 exceeds the frame limit without a payload allocation.
        (
            &b"\x82\x7F\x00\x00\x00\x00\x00\x10\x00\x01"[..],
            INVALID_SERVER_RESPONSE,
            Some(&b"\x03\xF1"[..]),
            Some("size_limit"),
        ),
        (&b"\x82\x03\xFF"[..], CONNECTION_ERROR, None, None),
    ] {
        let server = peer(false, first_frame, move |mut wire| {
            if let Some(payload) = close_payload {
                wire.expect_frame(0x88, payload);
                wire.eof();
            }
        });
        let socket = upgrade(http, ws, server.address.port(), false);
        ws.expect_receive_error(socket, error);
        server.finish();
        http.release(socket);
        assert_eq!(state().open_handle_count(), 0);
        expected.push((RECEIVE, socket, error, category));
    }

    let server = peer(false, b"", |mut wire| {
        wire.expect_frame(0x88, b"\x03\xE8private reason");
        wire.send(b"\xC1\x00");
        wire.eof();
    });
    let socket = upgrade(http, ws, server.address.port(), false);
    assert_eq!(
        ws.end(socket, NORMAL_CLOSURE, b"private reason", false),
        INVALID_SERVER_RESPONSE
    );
    server.finish();
    http.release(socket);
    assert_eq!(state().open_handle_count(), 0);
    expected.push((
        CLOSE_CALL,
        socket,
        INVALID_SERVER_RESPONSE,
        Some("invalid_frame"),
    ));

    let events = recorder.events();
    let actual: Vec<_> = events
        .iter()
        .filter(|event| {
            event.kind == "hle.winhttp"
                && matches!(
                    event.fields.get("symbol"),
                    Some(TelemetryValue::Str(symbol)) if matches!(symbol.as_str(), RECEIVE | CLOSE_CALL)
                )
        })
        .collect();
    assert_eq!(actual.len(), expected.len());
    for (event, (symbol, socket, code, category)) in actual.into_iter().zip(expected) {
        assert_eq!(
            event.message,
            format!("{symbol}(socket=0x{socket:x}) -> {code}")
        );
        let mut fields = BTreeMap::from([
            ("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned())),
            ("error_code".to_owned(), TelemetryValue::U64(code.into())),
        ]);
        if let Some(category) = category {
            fields.insert(
                "protocol_failure".to_owned(),
                TelemetryValue::Str(category.to_owned()),
            );
        }
        // Only fixed metadata is allowed. No message bytes, headers or close reasons.
        assert_eq!(event.fields, fields);
    }
}

#[test]
fn aeg_f3_shutdown_ignores_zero_close_timeout() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let mut observations = Vec::new();
    for secure in [false, true] {
        for close_ms in [None, Some(0u32)] {
            let (wire_seen, observation) = mpsc::channel();
            let server = peer(secure, b"", move |mut wire| {
                let first = wire.io.read_app(Instant::now() + SERVER_TIMEOUT);
                if first.is_empty() {
                    wire_seen.send(false).unwrap();
                    return;
                }
                wire.pending.extend(first);
                wire.expect_frame(0x88, b"\x03\xE8");
                wire_seen.send(true).unwrap();
                wire.send(b"\x88\x02\x03\xE8");
                wire.eof();
            });
            let socket = upgrade(http, ws, server.address.port(), secure);
            let set = close_ms.map(|value| {
                // SAFETY: The option receives one readable DWORD.
                unsafe {
                    (http.set_option)(socket, CLOSE_TIMEOUT_OPTION, (&raw const value).cast(), 4)
                }
            });
            let mut configured = SENTINEL;
            let mut size = 4;
            // SAFETY: Both query outputs refer to writable DWORDs.
            let query = unsafe {
                (http.query_option)(
                    socket,
                    CLOSE_TIMEOUT_OPTION,
                    (&raw mut configured).cast(),
                    &mut size,
                )
            };
            let shutdown = ws.end(socket, NORMAL_CLOSURE, b"", true);
            // Observe the connection before handle release can produce EOF itself.
            let saw_close = observation.recv_timeout(SERVER_TIMEOUT);
            eprintln!(
                "AEG-F3 secure={secure} close_ms={close_ms:?} set={set:?} \
                 query=({query}, {configured}, {size}) shutdown={shutdown} \
                 masked_close={saw_close:?} (false means EOF before any frame)"
            );
            if shutdown == 0 && saw_close == Ok(true) {
                ws.expect(socket, 8, CLOSE, b"");
                assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
            }
            http.release(socket);
            server.finish();
            assert_eq!(state().open_handle_count(), 0);
            observations.push((
                secure,
                close_ms,
                set,
                (query, configured, size),
                shutdown,
                saw_close,
            ));
        }
    }

    for (secure, close_ms, set, option, shutdown, saw_close) in observations {
        assert_eq!(set, close_ms.map(|_| 1), "secure={secure}");
        assert_eq!(option, (1, close_ms.unwrap_or(10_000), 4));
        assert_eq!(
            (shutdown, saw_close),
            (0, Ok(true)),
            "secure={secure}, close timeout={close_ms:?}"
        );
    }
}

#[test]
fn aeg_f3_shutdown_keeps_receive_open_at_each_close_timeout() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    for secure in [false, true] {
        for close_ms in [None, Some(0), Some(5), Some(80)] {
            let (send_reply, reply_allowed) = mpsc::channel();
            let server = peer(secure, b"", move |mut wire| {
                wire.expect_frame(0x88, b"\x03\xE8");
                reply_allowed.recv_timeout(SERVER_TIMEOUT).unwrap();
                wire.send(b"\x81\x02Hi\x88\x04\x03\xE9ok");
                wire.eof();
            });
            let socket = upgrade(http, ws, server.address.port(), secure);
            configure_close_timeout(http, socket, close_ms);
            if let Some(ms) = close_ms.filter(|ms| *ms != 0) {
                // Force the write to outlast the Close option without exhausting its send budget.
                transport::before_next_wire_write_for_test(move || {
                    let until = Instant::now() + Duration::from_millis(ms.into());
                    while let Some(wait) = until.checked_duration_since(Instant::now()) {
                        thread::park_timeout(wait);
                    }
                });
            }
            assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", true), 0);
            assert_eq!(
                ws.send_data(socket, TEXT, b"after shutdown"),
                INVALID_OPERATION
            );
            send_reply.send(()).unwrap();
            ws.expect(socket, 2, TEXT, b"Hi");
            ws.expect(socket, 8, CLOSE, b"");
            let mut reason = [0; 2];
            assert_eq!(ws.query_reason(socket, &mut reason), (0, 1001, 2));
            assert_eq!(reason, *b"ok");
            assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
            server.finish();
            assert_eq!(state().open_handle_count(), 1);
            http.release(socket);
            ws.expect_receive_error(socket, ERROR_INVALID_HANDLE);
            assert_eq!(state().open_handle_count(), 0);
        }
    }
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/winhttp/option-flags#winhttp_option_web_socket_close_timeout
fn configure_close_timeout(http: Http, socket: usize, close_ms: Option<u32>) {
    let mut configured = SENTINEL;
    let mut size = 4;
    // SAFETY: The timeout and query outputs refer to valid DWORDs.
    unsafe {
        if let Some(value) = close_ms {
            assert_eq!(
                (http.set_option)(socket, CLOSE_TIMEOUT_OPTION, (&raw const value).cast(), 4),
                1
            );
        }
        assert_eq!(
            (http.query_option)(
                socket,
                CLOSE_TIMEOUT_OPTION,
                (&raw mut configured).cast(),
                &mut size,
            ),
            1
        );
    }
    assert_eq!((configured, size), (close_ms.unwrap_or(10_000), 4));
}

#[test]
fn aeg_f3_close_accepts_peer_close_at_each_timeout() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    const REPLY: &[u8] = b"\x88\x04\x03\xE9ok";
    for secure in [false, true] {
        for close_ms in [None, Some(0), Some(5), Some(80)] {
            let first = if close_ms.is_some() { REPLY } else { b"" };
            let server = peer(secure, first, move |mut wire| {
                wire.expect_frame(0x88, b"\x03\xE8");
                if close_ms.is_none() {
                    wire.send(REPLY);
                }
                wire.eof();
            });
            let socket = upgrade(http, ws, server.address.port(), secure);
            if close_ms.is_some() {
                // The peer Close is already observed, even when the wait budget is zero.
                ws.expect(socket, 8, CLOSE, b"");
            }
            configure_close_timeout(http, socket, close_ms);
            assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
            let mut reason = [0; 2];
            assert_eq!(ws.query_reason(socket, &mut reason), (0, 1001, 2));
            assert_eq!(reason, *b"ok");
            server.finish();
            http.release(socket);
            assert_eq!(state().open_handle_count(), 0);
        }
    }
}

#[test]
fn aeg_f3_close_sends_before_timing_out_with_silent_peer() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    for secure in [false, true] {
        for close_ms in [0, 5, 80] {
            let server = peer(secure, b"", |mut wire| {
                wire.expect_frame(0x88, b"\x03\xE8");
                wire.eof();
            });
            let socket = upgrade(http, ws, server.address.port(), secure);
            configure_close_timeout(http, socket, Some(close_ms));
            // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketclose
            let started = Instant::now();
            assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), TIMEOUT);
            assert!(started.elapsed() >= Duration::from_millis(close_ms.into()));
            server.finish();
            assert_eq!(
                ws.query_reason(socket, &mut []),
                (INVALID_OPERATION, u16::MAX, SENTINEL)
            );
            assert_eq!(state().open_handle_count(), 1);
            http.release(socket);
            assert_eq!(state().open_handle_count(), 0);
        }
    }
}

#[test]
fn aeg_f3_shutdown_writer_uses_finite_request_send_timeout() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    // Within the transport's existing 100–30000 ms clamp for finite socket timeouts.
    let send_ms = 200;
    let receive_ms = 4000;
    let limit = Duration::from_millis(1500);
    for secure in [false, true] {
        let server = peer(secure, b"", Wire::eof);
        let request = http.request(server.address.port(), secure);
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpsettimeouts
        // SAFETY: SetTimeouts takes an opaque request handle and integer timeouts.
        assert_eq!(
            unsafe { (http.set_timeouts)(request.request, 2000, 2000, send_ms, receive_ms) },
            1
        );
        http.exchange(request.request);
        let socket = ws.upgrade(request.request);
        http.release_parent_handles(request);
        configure_close_timeout(http, socket, Some(0));
        let internal = state().websocket(socket).unwrap();
        let (sent, result) = mpsc::channel();
        thread::scope(|scope| {
            let writer = internal.hold_transport_writer_for_test();
            scope.spawn(move || {
                let started = Instant::now();
                let code = ws.end(socket, NORMAL_CLOSURE, b"", true);
                sent.send((code, started.elapsed())).unwrap();
            });
            let while_blocked = result.recv_timeout(limit);
            drop(writer);
            eprintln!("Shutdown with held writer: TLS={secure} outcome={while_blocked:?}");
            let (code, elapsed) = while_blocked.expect("shutdown must finish while writer is held");
            assert_eq!(code, TIMEOUT);
            assert!(
                (Duration::from_millis(send_ms as u64)..limit).contains(&elapsed),
                "{elapsed:?}"
            );
        });
        server.finish();
        http.release(socket);
        assert_eq!(state().open_handle_count(), 0);
    }
}

#[test]
fn aeg_f3_release_cancels_an_active_shutdown_write() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    for secure in [false, true] {
        let server = peer(secure, b"", Wire::eof);
        let socket = upgrade(http, ws, server.address.port(), secure);
        configure_close_timeout(http, socket, Some(0));
        let (entered, wait_for_write) = mpsc::channel();
        let (release, wait_for_release) = mpsc::channel();
        thread::scope(|scope| {
            let shutdown = scope.spawn(move || {
                transport::before_next_wire_write_for_test(move || {
                    entered.send(()).unwrap();
                    wait_for_release.recv_timeout(SERVER_TIMEOUT).unwrap();
                });
                ws.end(socket, NORMAL_CLOSURE, b"", true)
            });
            let blocked = wait_for_write.recv_timeout(SERVER_TIMEOUT);
            http.release(socket);
            let released = release.send(());
            assert_eq!(blocked, Ok(()));
            released.unwrap();
            assert_eq!(shutdown.join().unwrap(), CANCELLED);
        });
        server.finish();
        ws.expect_receive_error(socket, ERROR_INVALID_HANDLE);
        assert_eq!(state().open_handle_count(), 0);
    }
}

#[test]
fn ws_close_timeout_honors_option_and_frees_transport() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let server = peer(false, b"", |mut wire| {
        wire.expect_frame(0x88, b"\x03\xE8");
        // Do not respond to the frame. The client must close the transport on its deadline.
        wire.eof();
    });
    let socket = upgrade(http, ws, server.address.port(), false);
    let close_ms = 80u32;
    let mut value = SENTINEL;
    let mut size = 4;
    // SAFETY: The timeout pointer and both query outputs refer to valid DWORDs.
    unsafe {
        assert_eq!(
            (http.query_option)(
                socket,
                CLOSE_TIMEOUT_OPTION,
                (&raw mut value).cast(),
                &mut size
            ),
            1
        );
        assert_eq!((value, size), (10_000, 4));
        assert_eq!(
            (http.set_option)(
                socket,
                CLOSE_TIMEOUT_OPTION,
                (&raw const close_ms).cast(),
                4
            ),
            1
        );
        assert_eq!(
            (http.query_option)(
                socket,
                CLOSE_TIMEOUT_OPTION,
                (&raw mut value).cast(),
                &mut size
            ),
            1
        );
    }
    assert_eq!((value, size), (close_ms, 4));
    let before = Instant::now();
    assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), TIMEOUT);
    let elapsed = before.elapsed();
    assert!(
        elapsed >= Duration::from_millis(close_ms.into()),
        "{elapsed:?}"
    );
    assert!(elapsed < SERVER_TIMEOUT, "{elapsed:?}");
    server.finish();
    assert_eq!(
        ws.query_reason(socket, &mut []),
        (INVALID_OPERATION, u16::MAX, SENTINEL)
    );
    assert_eq!(state().open_handle_count(), 1);
    http.release(socket);
    assert_eq!(state().open_handle_count(), 0);
}

#[derive(Clone, Copy)]
enum Pending {
    Duplex,
    Close,
    CloseTimeout,
    Release,
    Reset,
    Detach,
}

fn pending_receive(secure: bool, action: Pending) {
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let (ready, pending) = mpsc::channel();
    let peer = peer(secure, b"", move |mut wire| {
        wire.send(b"\x89\x01p");
        wire.expect_frame(0x8A, b"p");
        ready.send(()).unwrap();
        match action {
            Pending::Duplex => {
                wire.expect_frame(0x82, b"\xAC\x00");
                wire.send(b"\x82\x03\xFF\x00\x01");
            }
            Pending::Close => {
                wire.expect_frame(0x88, b"\x03\xE8");
                wire.send(b"\x88\x02\x03\xE8");
            }
            Pending::CloseTimeout => wire.expect_frame(0x88, b"\x03\xE8"),
            Pending::Release | Pending::Reset | Pending::Detach => {}
        }
        wire.eof();
    });
    let socket = upgrade(http, ws, peer.address.port(), secure);
    let (result, completed) = mpsc::channel();
    thread::scope(|scope| {
        scope.spawn(move || {
            let mut buffer = [0xA5; 4];
            let out = ws.receive_data(socket, &mut buffer);
            result.send((out, buffer)).unwrap();
        });
        // Only the active Receive processes Ping. The peer sends no app data before our action.
        pending.recv_timeout(SERVER_TIMEOUT).unwrap();
        ws.expect_receive_error(socket, INVALID_OPERATION);

        match action {
            Pending::Duplex => {
                let other = self::peer(false, HI, Wire::eof);
                let other_socket = upgrade(http, ws, other.address.port(), false);
                assert_ne!(other_socket, socket);
                ws.expect(other_socket, 3, TEXT, b"Hi");
                http.release(other_socket);
                other.finish();
                assert_eq!(ws.send_data(socket, BINARY, b"\xAC\x00"), 0);
            }
            Pending::Close => assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0),
            Pending::CloseTimeout => {
                let timeout = 5u32;
                // SAFETY: The timeout pointer refers to a readable DWORD.
                assert_eq!(
                    unsafe {
                        (http.set_option)(
                            socket,
                            CLOSE_TIMEOUT_OPTION,
                            (&raw const timeout).cast(),
                            4,
                        )
                    },
                    1
                );
                assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), TIMEOUT);
            }
            Pending::Release => http.release(socket),
            Pending::Reset => state().reset(),
            Pending::Detach => state().detach_runtime_hooks(),
        }

        let (out, buffer) = completed.recv_timeout(SERVER_TIMEOUT).unwrap();
        if matches!(action, Pending::Duplex) {
            assert_eq!(out, (0, 3, BINARY));
            assert_eq!(buffer, [0xFF, 0x00, 0x01, 0xA5]);
            http.release(socket);
        } else {
            assert_eq!(out, (CANCELLED, SENTINEL, SENTINEL));
            assert_eq!(buffer, [0xA5; 4]);
            if matches!(action, Pending::Close) {
                assert_eq!(ws.query_reason(socket, &mut []), (0, NORMAL_CLOSURE, 0));
                http.release(socket);
            } else if matches!(action, Pending::CloseTimeout) {
                assert_eq!(
                    ws.query_reason(socket, &mut []),
                    (INVALID_OPERATION, u16::MAX, SENTINEL)
                );
                http.release(socket);
            }
        }
        ws.expect_receive_error(socket, ERROR_INVALID_HANDLE);
    });
    peer.finish();
    assert_eq!(state().open_handle_count(), 0);
}

#[test]
fn ws_and_wss_receive_pending_allows_send_and_other_handle() {
    let _global = Global::acquire();
    pending_receive(false, Pending::Duplex);
    pending_receive(true, Pending::Duplex);
}

#[cfg(any(windows, target_os = "linux"))]
#[test]
fn ws_and_wss_receive_retries_poll_expiry_and_returns_socket_timeout() {
    use std::io;

    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    for secure in [false, true] {
        let (poll_retried, wait_for_retry) = mpsc::channel();
        let (socket_timed_out, wait_for_timeout) = mpsc::channel();
        let server = peer(secure, b"", move |mut wire| {
            wait_for_retry.recv_timeout(SERVER_TIMEOUT).unwrap();
            wire.send(HI);
            wait_for_timeout.recv_timeout(SERVER_TIMEOUT).unwrap();
            wire.send(HI);
            wire.eof();
        });
        let socket = upgrade(http, ws, server.address.port(), secure);

        transport::before_next_socket_read_for_test(move || {
            // The peer stays quiet for the first poll and sends after a retry.
            transport::before_next_socket_read_for_test(move || {
                poll_retried.send(()).unwrap();
                Ok(())
            });
            Ok(())
        });
        ws.expect(socket, 3, TEXT, b"Hi");

        transport::before_next_socket_read_for_test(move || {
            // WSAETIMEDOUT on Windows and ETIMEDOUT on Linux.
            let raw_timeout = if cfg!(windows) { 10060 } else { 110 };
            let timeout = io::Error::from_raw_os_error(raw_timeout);
            assert_eq!(timeout.kind(), io::ErrorKind::TimedOut);
            socket_timed_out.send(()).unwrap();
            Err(timeout)
        });
        ws.expect_receive_error(socket, TIMEOUT);
        ws.expect(socket, 3, TEXT, b"Hi");
        http.release(socket);
        server.finish();
        assert_eq!(state().open_handle_count(), 0);
    }
}

#[test]
fn wss_receive_progresses_during_application_write() {
    receive_during_application_write(true, false);
}

#[test]
fn ws_control_during_write() {
    receive_during_application_write(false, true);
}

#[test]
fn wss_control_during_write() {
    receive_during_application_write(true, true);
}

#[test]
fn pr3_review1_f1_ws_queued_pong_outlives_receive() {
    queued_pong_outlives_receive(false);
}

#[test]
fn pr3_review1_f1_wss_queued_pong_outlives_receive() {
    queued_pong_outlives_receive(true);
}

// Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.2
fn matches_masked_short_frame(wire: &[u8], opcode: u8, payload: &[u8]) -> bool {
    wire.len() == 6 + payload.len()
        && wire[..2] == [opcode, 0x80 | payload.len() as u8]
        && wire[6..]
            .iter()
            .zip(payload)
            .enumerate()
            .all(|(index, (encoded, expected))| encoded ^ wire[2 + index % 4] == *expected)
}

fn queued_pong_outlives_receive(secure: bool) {
    const SEND_MS: i32 = 2000;
    const RECEIVE_MS: i32 = 200;
    const PAUSE: Duration = Duration::from_millis(300);
    const OUTBOUND: &[u8] = b"\x00client\xFF";
    const PING: &[u8] = b"p";
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let (writing, writer_ready) = mpsc::channel();
    let (offered, peer_ready) = mpsc::channel();
    let (observed, wire_frames) = mpsc::channel();
    let server = peer(secure, b"", move |mut wire| {
        writer_ready.recv_timeout(SERVER_TIMEOUT).unwrap();
        // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.5.2
        wire.send(b"\x89\x01p\x81\x02Hi");
        offered.send(()).unwrap();
        let app = wire.take_until_eof(6 + OUTBOUND.len());
        let pong = wire.take_until_eof(6 + PING.len());
        let seen = matches_masked_short_frame(&app, 0x82, OUTBOUND)
            && matches_masked_short_frame(&pong, 0x8A, PING);
        observed.send((app, pong)).unwrap();
        if seen {
            wire.expect_frame(0x82, b"next");
            wire.send(b"\x81\x02ok");
        }
        wire.eof();
    });
    let request = http.request(server.address.port(), secure);
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpsettimeouts
    // SAFETY: The timeout arguments and request handle are passed by value.
    assert_eq!(
        unsafe { (http.set_timeouts)(request.request, 2000, 2000, SEND_MS, RECEIVE_MS) },
        1
    );
    http.exchange(request.request);
    let socket = ws.upgrade(request.request);
    http.release_parent_handles(request);
    let (release, resume) = mpsc::channel();
    let (sent, outcome) = mpsc::channel();
    let (receive, stayed_parked, send, raw) = thread::scope(|scope| {
        scope.spawn(move || {
            transport::before_next_wire_write_for_test(move || {
                writing.send(()).unwrap();
                resume.recv_timeout(SERVER_TIMEOUT).unwrap();
            });
            let started = Instant::now();
            let code = ws.send_data(socket, BINARY, OUTBOUND);
            sent.send((code, started.elapsed())).unwrap();
        });
        peer_ready.recv_timeout(SERVER_TIMEOUT).unwrap();
        let mut text = [0xA5; 2];
        let receive = (ws.receive_data(socket, &mut text), text);
        // Keep the writer parked past the original receive deadline even after Receive returned.
        let early = outcome.recv_timeout(PAUSE);
        let stayed_parked = early == Err(mpsc::RecvTimeoutError::Timeout);
        let _ = release.send(());
        let send = if stayed_parked {
            outcome.recv_timeout(SERVER_TIMEOUT)
        } else {
            early
        };
        (
            receive,
            stayed_parked,
            send,
            wire_frames.recv_timeout(SERVER_TIMEOUT),
        )
    });
    eprintln!(
        "queued Pong: TLS={secure} receive={receive:?} stayed_parked={stayed_parked} \
         send={send:?} wire_app_and_pong={raw:02x?} (empty Pong means EOF)"
    );
    if matches!(send, Ok((0, _)))
        && raw.as_ref().is_ok_and(|(app, pong)| {
            matches_masked_short_frame(app, 0x82, OUTBOUND)
                && matches_masked_short_frame(pong, 0x8A, PING)
        })
    {
        assert_eq!(ws.send_data(socket, BINARY, b"next"), 0);
        ws.expect(socket, 2, TEXT, b"ok");
    }
    http.release(socket);
    server.finish();
    assert_eq!(state().open_handle_count(), 0);
    assert_eq!(receive, ((0, 2, TEXT), *b"Hi"));
    assert!(stayed_parked);
    let (send, elapsed) = send.unwrap();
    let (app, pong) = raw.unwrap();
    assert!(
        matches_masked_short_frame(&app, 0x82, OUTBOUND),
        "{app:02x?}"
    );
    assert!(
        elapsed < Duration::from_millis(SEND_MS as u64),
        "{elapsed:?}"
    );
    assert_eq!(
        (send, matches_masked_short_frame(&pong, 0x8A, PING)),
        (0, true)
    );
}

fn receive_during_application_write(secure: bool, ping: bool) {
    const OUTBOUND: &[u8] = b"\x00client\xFF";
    const OBSERVATION: Duration = Duration::from_millis(500);

    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let (writer_at_socket, wait_for_writer) = mpsc::channel();
    let (peer_sent, wait_for_peer) = mpsc::channel();
    let server = peer(secure, b"", move |mut wire| {
        wait_for_writer.recv_timeout(SERVER_TIMEOUT).unwrap();
        if ping {
            wire.send(b"\x89\x01p\x82\x03\xFF\x00\x01");
        } else {
            wire.send(b"\x82\x03\xFF\x00\x01");
        }
        peer_sent.send(()).unwrap();
        wire.expect_frame(0x82, OUTBOUND);
        if ping {
            wire.expect_frame(0x8A, b"p");
        }
        wire.eof();
    });
    let socket = upgrade(http, ws, server.address.port(), secure);
    let (release_writer, wait_for_release) = mpsc::channel();
    let (received, wait_for_receive) = mpsc::channel();
    let (peer_ready, during_write, released, sent) = thread::scope(|scope| {
        let send = scope.spawn(move || {
            transport::before_next_wire_write_for_test(move || {
                // The application write owns the wire and has not reached TCP.
                writer_at_socket.send(()).unwrap();
                wait_for_release.recv_timeout(SERVER_TIMEOUT).unwrap();
            });
            ws.send_data(socket, BINARY, OUTBOUND)
        });
        let peer_ready = wait_for_peer.recv_timeout(SERVER_TIMEOUT);
        scope.spawn(move || {
            let mut buffer = [0xA5; 4];
            let outputs = ws.receive_data(socket, &mut buffer);
            received.send((outputs, buffer)).unwrap();
        });

        let during_write = wait_for_receive.recv_timeout(OBSERVATION);
        let released = release_writer.send(());
        (peer_ready, during_write, released, send.join())
    });
    http.release(socket);
    server.finish();
    assert_eq!(state().open_handle_count(), 0);

    assert_eq!(peer_ready, Ok(()));
    assert_eq!(released, Ok(()));
    assert_eq!(sent.unwrap(), 0);
    assert_eq!(
        during_write,
        Ok(((0, 3, BINARY), [0xFF, 0x00, 0x01, 0xA5])),
        "Receive must deliver the peer frame while Send waits to write"
    );
}

#[test]
fn ws_and_wss_control_during_write_overflow_returns_connection_error() {
    const OBSERVATION: Duration = Duration::from_secs(1);
    const RECEIVE: &str = "WinHttpWebSocketReceive";
    const SEND: &str = "WinHttpWebSocketSend";

    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let recorder = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
        "winhttp-websocket-control-overflow-test",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    )));
    state().attach_recorder(Arc::clone(&recorder));

    let mut expected = Vec::new();
    for secure in [false, true] {
        let (writer_at_socket, wait_for_writer) = mpsc::channel();
        let (peer_eof, wait_for_eof) = mpsc::channel();
        let server = peer(secure, b"", move |mut wire| {
            wait_for_writer.recv_timeout(SERVER_TIMEOUT).unwrap();
            wire.send(&b"\x89\x01p".repeat(17));
            wire.eof();
            peer_eof.send(()).unwrap();
        });
        let socket = upgrade(http, ws, server.address.port(), secure);
        let (release_writer, wait_for_release) = mpsc::channel();
        let (received, wait_for_receive) = mpsc::channel();
        let (receive, peer_closed, released, sent) = thread::scope(|scope| {
            let send = scope.spawn(move || {
                transport::before_next_wire_write_for_test(move || {
                    writer_at_socket.send(()).unwrap();
                    wait_for_release.recv_timeout(SERVER_TIMEOUT).unwrap();
                });
                ws.send_data(socket, BINARY, b"blocked")
            });
            scope.spawn(move || {
                let mut buffer = [0xA5; 4];
                let outputs = ws.receive_data(socket, &mut buffer);
                received.send((outputs, buffer)).unwrap();
            });

            let receive = wait_for_receive.recv_timeout(OBSERVATION);
            let peer_closed = wait_for_eof.recv_timeout(OBSERVATION);
            let released = release_writer.send(());
            (receive, peer_closed, released, send.join())
        });
        http.release(socket);
        server.finish();
        assert_eq!(state().open_handle_count(), 0);

        assert_eq!(
            receive,
            Ok(((CONNECTION_ERROR, SENTINEL, SENTINEL), [0xA5; 4])),
            "overflow during gated Send (TLS={secure})"
        );
        assert_eq!(peer_closed, Ok(()), "peer EOF before Send resumes");
        released.unwrap();
        assert_eq!(sent.unwrap(), CONNECTION_ERROR);
        // Receive returns before releasing Send, so its event must come first.
        expected.extend([(RECEIVE, socket), (SEND, socket)]);
    }

    let events = recorder.events();
    let actual: Vec<_> = events
        .iter()
        .filter(|event| {
            event.kind == "hle.winhttp"
                && matches!(
                    event.fields.get("symbol"),
                    Some(TelemetryValue::Str(symbol)) if matches!(symbol.as_str(), RECEIVE | SEND)
                )
        })
        .collect();
    assert_eq!(actual.len(), expected.len());
    for (event, (symbol, socket)) in actual.into_iter().zip(expected) {
        assert_eq!(
            event.message,
            format!("{symbol}(socket=0x{socket:x}) -> {CONNECTION_ERROR}")
        );
        let mut fields = BTreeMap::from([
            ("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned())),
            (
                "error_code".to_owned(),
                TelemetryValue::U64(CONNECTION_ERROR.into()),
            ),
        ]);
        if symbol == RECEIVE {
            fields.insert(
                "transport_failure".to_owned(),
                TelemetryValue::Str("control_queue_full".to_owned()),
            );
        }
        assert_eq!(event.fields, fields, "{symbol} on socket 0x{socket:x}");
    }
}

#[test]
fn wss_tls_control_during_write_keeps_overflow_cause_after_send_failure() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let server = peer(true, b"", Wire::eof);
    let socket = upgrade(http, ws, server.address.port(), true);
    let internal = state().websocket(socket).unwrap();
    let outcomes = internal.classify_pending_control_overflow_for_test();
    http.release(socket);
    server.finish();
    assert_eq!(state().open_handle_count(), 0);

    assert_eq!(
        outcomes,
        [
            (
                CONNECTION_ERROR,
                Some(("transport_failure", "control_queue_full"))
            ),
            (CANCELLED, None),
        ]
    );
}

#[test]
fn ws_and_wss_close_interrupts_receive() {
    let _global = Global::acquire();
    pending_receive(false, Pending::Close);
    pending_receive(true, Pending::Close);
    pending_receive(false, Pending::CloseTimeout);
}

#[test]
fn ws_and_wss_release_reset_and_detach_abort_pending_receive() {
    let _global = Global::acquire();
    pending_receive(false, Pending::Release);
    pending_receive(true, Pending::Reset);
    pending_receive(true, Pending::Detach);
}

#[test]
fn ws_async_upgrade_is_rejected_before_connecting() {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpopen
    const ASYNC: u32 = 0x1000_0000;
    // Spec: https://learn.microsoft.com/en-us/windows/win32/debug/system-error-codes--0-499-
    const NOT_SUPPORTED: u32 = 50;
    let _global = Global::acquire();
    let http = Http::resolve();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let request =
        http.request_with_session_flags(listener.local_addr().unwrap().port(), false, ASYNC);
    // SAFETY: The optional headers and body are absent.
    assert_eq!(
        unsafe { (http.send_request)(request.request, ptr::null(), 0, ptr::null(), 0, 0, 0) },
        0
    );
    assert_eq!(state().last_error(), NOT_SUPPORTED);
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    http.release_parent_handles(request);
    assert_eq!(state().open_handle_count(), 0);
}

#[test]
fn pr3_review2_f1_recorder_distinguishes_blocked_send() {
    const DATA: &str = "synthetic-websocket-diagnostic-body";
    let _global = Global::acquire();
    let recorder = diagnostic_recorder();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let mut cases = Vec::new();
    for secure in [false, true] {
        let server = peer(secure, b"", |mut wire| {
            wire.expect_frame(0x82, DATA.as_bytes());
            wire.expect_frame(0x88, b"\x03\xE8");
            wire.send(b"\x88\x02\x03\xE9");
            wire.eof();
        });
        let socket = upgrade(http, ws, server.address.port(), secure);
        let internal = state().websocket(socket).unwrap();
        let pending = thread::scope(|scope| {
            let writer = internal.hold_transport_writer_for_test();
            let started = internal.observe_send_for_test();
            let first = scope.spawn(|| ws.send_data(socket, BINARY, DATA.as_bytes()));
            started.recv_timeout(SERVER_TIMEOUT).unwrap();
            let (attempted, result) = mpsc::channel();
            scope.spawn(move || {
                attempted
                    .send(ws.send_data(socket, BINARY, DATA.as_bytes()))
                    .unwrap();
            });
            let pending = result.recv_timeout(SERVER_TIMEOUT);
            drop(writer);
            assert_eq!(first.join().unwrap(), 0);
            pending.unwrap()
        });
        cases.push((secure, socket, pending, "send_busy"));
        assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", true), 0);
        let local = ws.send_data(socket, BINARY, DATA.as_bytes());
        cases.push((secure, socket, local, "local_close"));
        ws.expect(socket, 1, CLOSE, b"");
        assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
        server.finish();
        http.release(socket);

        let server = peer(secure, b"\x88\x02\x03\xE9", |mut wire| {
            wire.expect_frame(0x88, b"\x03\xE8");
            wire.eof();
        });
        let socket = upgrade(http, ws, server.address.port(), secure);
        ws.expect(socket, 1, CLOSE, b"");
        let remote = ws.send_data(socket, BINARY, DATA.as_bytes());
        cases.push((secure, socket, remote, "peer_close"));
        assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
        server.finish();
        http.release(socket);
        assert_eq!(state().open_handle_count(), 0);
    }

    assert_ws_diagnostics(
        &recorder,
        "WinHttpWebSocketSend",
        INVALID_OPERATION,
        "cause",
        &cases,
    );
    assert!(recorder
        .events()
        .iter()
        .all(|event| !event.to_json_line().contains(DATA)));
}

#[derive(Clone, Copy)]
enum CloseTimeoutPhase {
    CloseWrite,
    PeerWait,
    TlsFinish,
}

#[test]
fn pr3_review2_f2_recorder_distinguishes_close_timeout_phase() {
    use CloseTimeoutPhase::{CloseWrite, PeerWait, TlsFinish};

    const REASON: &str = "synthetic-websocket-diagnostic-reason";
    let _global = Global::acquire();
    let recorder = diagnostic_recorder();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let mut cases = Vec::new();
    for (secure, phase) in [
        (false, CloseWrite),
        (false, PeerWait),
        (true, CloseWrite),
        (true, PeerWait),
        (true, TlsFinish),
    ] {
        let server = peer(secure, b"", move |mut wire| {
            if !matches!(phase, CloseWrite) {
                let mut payload = NORMAL_CLOSURE.to_be_bytes().to_vec();
                payload.extend_from_slice(REASON.as_bytes());
                wire.expect_frame(0x88, &payload);
            }
            if matches!(phase, TlsFinish) {
                wire.send(b"\x88\x02\x03\xE9");
            }
            wire.eof();
        });
        let request = http.request(server.address.port(), secure);
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpsettimeouts
        // SAFETY: The timeout fields and opaque request handle are passed by value.
        assert_eq!(
            unsafe { (http.set_timeouts)(request.request, 2000, 2000, 200, 2000) },
            1
        );
        http.exchange(request.request);
        let socket = ws.upgrade(request.request);
        http.release_parent_handles(request);
        configure_close_timeout(http, socket, Some(5));
        if matches!(phase, TlsFinish) {
            assert_eq!(ws.end(socket, NORMAL_CLOSURE, REASON.as_bytes(), true), 0);
            ws.expect(socket, 1, CLOSE, b"");
            assert_eq!(ws.query_reason(socket, &mut []), (0, 1001, 0));
        }
        let result = if matches!(phase, PeerWait) {
            ws.end(socket, NORMAL_CLOSURE, REASON.as_bytes(), false)
        } else {
            let internal = state().websocket(socket).unwrap();
            let (closed, outcome) = mpsc::channel();
            thread::scope(|scope| {
                let writer = internal.hold_transport_writer_for_test();
                scope.spawn(move || {
                    let code = ws.end(socket, NORMAL_CLOSURE, REASON.as_bytes(), false);
                    closed.send(code).unwrap();
                });
                let result = outcome.recv_timeout(SERVER_TIMEOUT);
                drop(writer);
                result.unwrap()
            })
        };
        let category = match phase {
            CloseWrite => "close_write",
            PeerWait => "peer_wait",
            TlsFinish => "tls_finish",
        };
        cases.push((secure, socket, result, category));
        server.finish();
        http.release(socket);
        assert_eq!(state().open_handle_count(), 0);
    }

    assert_ws_diagnostics(&recorder, "WinHttpWebSocketClose", TIMEOUT, "phase", &cases);
    assert!(recorder
        .events()
        .iter()
        .all(|event| !event.to_json_line().contains(REASON)));
}

fn diagnostic_recorder() -> Arc<FlightRecorder> {
    let recorder = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
        "winhttp-websocket-diagnostic-test",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    )));
    state().attach_recorder(Arc::clone(&recorder));
    recorder
}

fn assert_ws_diagnostics(
    recorder: &FlightRecorder,
    symbol: &str,
    code: u32,
    field: &str,
    cases: &[(bool, usize, u32, &str)],
) {
    let symbol_field = TelemetryValue::Str(symbol.to_owned());
    let success = TelemetryValue::U64(0);
    let events = recorder.events();
    let observed: Vec<_> = events
        .iter()
        .filter(|event| {
            event.kind == "hle.winhttp"
                && event.fields.get("symbol") == Some(&symbol_field)
                && event.fields.get("error_code") != Some(&success)
        })
        .collect();
    for (index, (secure, socket, result, category)) in cases.iter().enumerate() {
        let event = observed.get(index);
        eprintln!(
            "{symbol} TLS={secure} socket=0x{socket:x} result={result} expected_{field}={category} \
             recorded_error={:?} recorded_{field}={:?}",
            event.and_then(|event| event.fields.get("error_code")),
            event.and_then(|event| event.fields.get(field))
        );
    }
    assert_eq!(observed.len(), cases.len());
    for (event, (secure, socket, result, category)) in observed.iter().zip(cases) {
        assert_eq!(*result, code, "TLS={secure}, {field}={category}");
        assert_eq!(
            event.message,
            format!("{symbol}(socket=0x{socket:x}) -> {code}")
        );
        let fields = BTreeMap::from([
            ("symbol".to_owned(), symbol_field.clone()),
            ("error_code".to_owned(), TelemetryValue::U64(code.into())),
            (
                field.to_owned(),
                TelemetryValue::Str((*category).to_owned()),
            ),
        ]);
        assert_eq!(event.fields, fields, "TLS={secure}, {field}={category}");
    }
}

#[test]
fn ws_pending_send_rejects_another_send_and_close() {
    let _global = Global::acquire();
    let (http, ws) = (Http::resolve(), Ws::resolve());
    let server = peer(false, b"", |mut wire| {
        wire.expect_frame(0x82, b"\x00first\xFF");
        wire.expect_frame(0x88, b"\x03\xE8");
        wire.send(b"\x88\x02\x03\xE8");
        wire.eof();
    });
    let socket = upgrade(http, ws, server.address.port(), false);
    let internal = state().websocket(socket).unwrap();
    let (sent, first) = mpsc::channel();
    let (raced, competing) = mpsc::channel();
    thread::scope(|scope| {
        // Stall the first real ABI Send after it acquires its direction but before socket I/O.
        let writer = internal.hold_transport_writer_for_test();
        let started = internal.observe_send_for_test();
        scope.spawn(move || {
            sent.send(ws.send_data(socket, BINARY, b"\x00first\xFF"))
                .unwrap()
        });
        started.recv_timeout(SERVER_TIMEOUT).unwrap();
        scope.spawn(move || {
            let second_send = ws.send_data(socket, TEXT, b"second");
            let close = ws.end(socket, NORMAL_CLOSURE, b"", false);
            raced.send((second_send, close)).unwrap();
        });
        assert_eq!(
            competing.recv_timeout(SERVER_TIMEOUT).unwrap(),
            (INVALID_OPERATION, INVALID_OPERATION)
        );
        drop(writer);
        assert_eq!(first.recv_timeout(SERVER_TIMEOUT).unwrap(), 0);
    });

    assert_eq!(ws.end(socket, NORMAL_CLOSURE, b"", false), 0);
    http.release(socket);
    server.finish();
    assert_eq!(state().open_handle_count(), 0);
}
