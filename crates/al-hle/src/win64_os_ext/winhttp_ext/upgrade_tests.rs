use super::*;
use crate::tls13::test_support::{LoopbackTlsServer, TestCaAndLeaf};
use crate::win64_os_ext::{bcrypt::Sha1, crypt32_ext};
use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const CLIENT_TIMEOUT_MS: i32 = 1500;
pub(super) const SERVER_TIMEOUT: Duration = Duration::from_secs(5);
// Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.2
const HI: &[u8] = b"\x81\x02Hi";
const NEXT: &[u8] = b"\x82\x03\x00\x01\x00";
// Test-only masked binary frame. The first mask byte transforms 0x21 into 0x33.
const CLIENT_FRAME: &[u8] = b"\x82\x81\x12\x34\x56\x78\x33";

pub(super) struct Peer {
    pub(super) address: SocketAddr,
    done: mpsc::Receiver<()>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Peer {
    pub(super) fn start(
        tls: Option<LoopbackTlsServer>,
        serve: impl FnOnce(PeerIo) + Send + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (done_sender, done) = mpsc::channel();
        let thread = thread::spawn(move || {
            let _done = done_sender;
            let (socket, _) = listener.accept().unwrap();
            drop(listener);
            socket.set_read_timeout(Some(SERVER_TIMEOUT)).unwrap();
            socket.set_write_timeout(Some(SERVER_TIMEOUT)).unwrap();
            serve(PeerIo { socket, tls });
        });
        Self {
            address,
            done,
            thread: Some(thread),
        }
    }

    pub(super) fn finish(mut self) {
        assert_eq!(
            self.done.recv_timeout(SERVER_TIMEOUT),
            Err(mpsc::RecvTimeoutError::Disconnected),
            "loopback peer did not finish"
        );
        self.thread.take().unwrap().join().unwrap();
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            // Wake accept if the client assertion failed before opening its socket.
            let _ = TcpStream::connect_timeout(&self.address, SERVER_TIMEOUT);
            if self.done.recv_timeout(SERVER_TIMEOUT) == Err(mpsc::RecvTimeoutError::Disconnected) {
                let _ = thread.join();
            }
        }
    }
}

pub(super) struct PeerIo {
    socket: TcpStream,
    pub(super) tls: Option<LoopbackTlsServer>,
}

impl PeerIo {
    pub(super) fn read_app(&mut self, deadline: Instant) -> Vec<u8> {
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(!remaining.is_zero(), "loopback peer read timed out");
            self.socket.set_read_timeout(Some(remaining)).unwrap();
            let mut buffer = [0; 4096];
            let count = self.socket.read(&mut buffer).unwrap();
            if count == 0 {
                return Vec::new();
            }
            if let Some(tls) = &mut self.tls {
                let (records, data) = tls.process_client_bytes(&buffer[..count]);
                self.socket.write_all(&records).unwrap();
                if !data.is_empty() {
                    return data;
                }
            } else {
                return buffer[..count].to_vec();
            }
        }
    }

    pub(super) fn read_request(&mut self) -> String {
        let deadline = Instant::now() + SERVER_TIMEOUT;
        let mut bytes = Vec::new();
        while !bytes.ends_with(b"\r\n\r\n") {
            let data = self.read_app(deadline);
            assert!(!data.is_empty(), "EOF before request headers");
            bytes.extend_from_slice(&data);
            assert!(bytes.len() <= 32 * 1024, "oversized request");
        }
        String::from_utf8(bytes).unwrap()
    }

    pub(super) fn send(&mut self, data: &[u8]) {
        if let Some(tls) = &mut self.tls {
            self.socket.write_all(&tls.send_app_data(data)).unwrap();
        } else {
            self.socket.write_all(data).unwrap();
        }
    }

    pub(super) fn encode_tls_shutdown(&mut self, app: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let tls = self.tls.as_mut().expect("TLS loopback peer");
        (tls.send_app_data(app), tls.send_close_notify())
    }

    pub(super) fn send_wire(&mut self, records: &[u8]) {
        self.socket.write_all(records).unwrap();
    }

    pub(super) fn shutdown_write(&self) {
        self.socket.shutdown(std::net::Shutdown::Write).unwrap();
    }

    pub(super) fn tls_close_notify_received(&self) -> bool {
        self.tls
            .as_ref()
            .expect("TLS loopback peer")
            .close_notify_received
    }

    fn expect_bytes(&mut self, expected: &[u8]) {
        let deadline = Instant::now() + SERVER_TIMEOUT;
        let mut bytes = Vec::new();
        while bytes.len() < expected.len() {
            let data = self.read_app(deadline);
            assert!(!data.is_empty(), "EOF before client data");
            bytes.extend_from_slice(&data);
        }
        assert_eq!(bytes, expected);
    }

    pub(super) fn expect_eof(&mut self) {
        assert!(self.read_app(Instant::now() + SERVER_TIMEOUT).is_empty());
    }
}

pub(super) fn tls_peer() -> (Tls13TrustStore, LoopbackTlsServer) {
    let chain = TestCaAndLeaf::new("localhost", &[IpAddr::V4(Ipv4Addr::LOCALHOST)], 0x67);
    let server = LoopbackTlsServer::new(chain.leaf_priv, chain.leaf_cert, vec![chain.root_cert]);
    (chain.trust_store, server)
}

pub(super) fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

fn client_request(state: &WinHttpState, port: u16, secure: bool) -> (usize, usize, usize) {
    client_request_to_host(state, "127.0.0.1", port, secure)
}

fn client_request_to_host(
    state: &WinHttpState,
    host: &str,
    port: u16,
    secure: bool,
) -> (usize, usize, usize) {
    client_request_to_target(state, host, port, secure, "/test")
}

fn client_request_to_target(
    state: &WinHttpState,
    host: &str,
    port: u16,
    secure: bool,
    target: &str,
) -> (usize, usize, usize) {
    let host = wide(host);
    let path = wide(target);
    let flags = if secure { WINHTTP_FLAG_SECURE } else { 0 };
    // SAFETY: Host and path are readable, NUL-terminated UTF-16. The other pointers are optional.
    let (session, connection, request) = unsafe {
        let session = state.open(
            ptr::null(),
            WINHTTP_ACCESS_TYPE_NO_PROXY,
            ptr::null(),
            ptr::null(),
            0,
        );
        let connection = state.connect(session, host.as_ptr(), port, 0);
        let request = state.open_request(
            connection,
            ptr::null(),
            path.as_ptr(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            flags,
        );
        (session, connection, request)
    };
    assert_ne!(request, 0);
    assert_eq!(
        state.set_timeouts(
            request,
            CLIENT_TIMEOUT_MS,
            CLIENT_TIMEOUT_MS,
            CLIENT_TIMEOUT_MS,
            CLIENT_TIMEOUT_MS,
        ),
        1
    );
    (session, connection, request)
}

fn set_upgrade(state: &WinHttpState, request: usize) {
    assert!(try_set_upgrade(state, request));
}

fn try_set_upgrade(state: &WinHttpState, request: usize) -> bool {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/winhttp/option-flags
    // SAFETY: The upgrade option takes a null buffer and size zero.
    (unsafe {
        state.set_option(
            request,
            WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET,
            ptr::null(),
            0,
        )
    }) == 1
}

fn send_request(state: &WinHttpState, request: usize, headers: &str) -> i32 {
    let headers = wide(headers);
    // SAFETY: The header is NUL-terminated UTF-16. No request body is supplied.
    unsafe { state.send_request(request, headers.as_ptr(), u32::MAX, ptr::null(), 0, 0, 0) }
}

fn add_fields(state: &WinHttpState, request: usize, fields: &str, flags: u32) -> i32 {
    let fields = wide(fields);
    // SAFETY: The fields are a readable, NUL-terminated UTF-16 string.
    unsafe { state.add_request_headers(request, fields.as_ptr(), u32::MAX, flags) }
}

fn query_status(state: &WinHttpState, request: usize) -> u32 {
    let mut status = 0u32;
    let mut size = 4;
    // SAFETY: The status and length outputs each point to a writable u32.
    assert_eq!(
        unsafe {
            state.query_headers(
                request,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                ptr::null(),
                (&raw mut status).cast(),
                &mut size,
                ptr::null_mut(),
            )
        },
        1
    );
    assert_eq!(size, 4);
    status
}

fn query_header(
    state: &WinHttpState,
    request: usize,
    info_level: u32,
    name: Option<&str>,
) -> Option<String> {
    let name = name.map(wide);
    let name_ptr = name.as_ref().map_or(ptr::null(), |name| name.as_ptr());
    let mut buffer = [0u16; 64];
    let mut size = size_of_val(&buffer) as u32;
    // SAFETY: If supplied, the name is NUL-terminated. Outputs have the stated sizes.
    let result = unsafe {
        state.query_headers(
            request,
            info_level,
            name_ptr,
            buffer.as_mut_ptr().cast(),
            &mut size,
            ptr::null_mut(),
        )
    };
    if result == 0 {
        assert_eq!(state.last_error(), ERROR_WINHTTP_HEADER_NOT_FOUND);
        return None;
    }
    Some(String::from_utf16(&buffer[..size as usize / 2]).unwrap())
}

fn assert_query_header(state: &WinHttpState, request: usize, name: &str, expected: &str) {
    assert_eq!(
        query_header(state, request, WINHTTP_QUERY_CUSTOM, Some(name)).as_deref(),
        Some(expected)
    );
}

#[test]
fn winhttp_round7_f1_custom_query_does_not_match_a_truncated_field_name() {
    let field = "x".repeat(MAX_WSTRING_UNITS);
    let reply = format!("HTTP/1.1 403 Forbidden\r\n{field}: first\r\nContent-Length: 0\r\n\r\n");
    let peer = Peer::start(None, move |mut io| {
        request_accept(&io.read_request());
        io.send(reply.as_bytes());
        io.expect_eof();
    });
    let state = WinHttpState::new();
    let (session, connection, request) = client_request(&state, peer.address.port(), false);
    set_upgrade(&state, request);
    assert_eq!(send_request(&state, request, ""), 1);
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    assert_eq!(query_status(&state, request), 403);
    assert_query_header(&state, request, &field, "first");

    let longer = wide(&format!("{field}y"));
    let sentinel = [0xA5A5u16; 16];
    let mut buffer = sentinel;
    let mut size = size_of_val(&buffer) as u32;
    let mut index = 0u32;
    // SAFETY: The name is readable and NUL-terminated, and the outputs are writable.
    let result = unsafe {
        state.query_headers(
            request,
            WINHTTP_QUERY_CUSTOM,
            longer.as_ptr(),
            buffer.as_mut_ptr().cast(),
            &mut size,
            &mut index,
        )
    };
    let error = state.last_error();
    for handle in [request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
    peer.finish();
    assert_eq!(
        (result, error, buffer, size, index),
        (
            0,
            ERROR_INVALID_PARAMETER,
            sentinel,
            size_of_val(&sentinel) as u32,
            0
        )
    );
}

pub(super) fn header_values<'a>(head: &'a str, field: &str) -> Vec<&'a str> {
    head.lines()
        .filter_map(|line| line.split_once(':'))
        .filter(|(name, _)| name.eq_ignore_ascii_case(field))
        .map(|(_, value)| value.trim())
        .collect()
}

pub(super) fn request_accept(head: &str) -> String {
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-4.1
    assert!(head.starts_with("GET "));
    let upgrade = header_values(head, "Upgrade");
    assert_eq!(upgrade.len(), 1);
    assert!(upgrade[0].eq_ignore_ascii_case("websocket"));
    let connection = header_values(head, "Connection");
    assert_eq!(connection.len(), 1);
    assert!(connection[0].eq_ignore_ascii_case("Upgrade"));
    assert_eq!(header_values(head, "Sec-WebSocket-Version"), ["13"]);
    let key = header_values(head, "Sec-WebSocket-Key");
    assert_eq!(key.len(), 1);
    let decoded = crypt32_ext::decode_base64_str(key[0]).unwrap();
    assert_eq!(decoded.len(), 16);
    assert_eq!(crypt32_ext::encode_base64_bytes(&decoded), key[0]);
    let mut sha1 = Sha1::new();
    sha1.update(key[0].as_bytes());
    sha1.update(b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    crypt32_ext::encode_base64_bytes(&sha1.finalize())
}

pub(super) fn switching_protocols(accept: &str) -> String {
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-4.2.2
    format!(
        "HTTP/1.1 101 Switching Protocols\r\nConnection: keep-alive, UpGrAdE\r\nUpgrade: WebSocket\r\nSec-WebSocket-Accept: {accept}\r\n"
    )
}

fn read_exact(transport: &Transport, mut buffer: &mut [u8]) {
    while !buffer.is_empty() {
        let count = transport.read(buffer).unwrap();
        assert_ne!(count, 0);
        buffer = &mut buffer[count..];
    }
}

#[derive(Clone, Copy)]
enum FirstFrame {
    Coalesced,
    Split,
    AfterEarlyHints,
    AfterOpaqueEarlyHints,
    WithOpaqueField,
}

fn exchange(secure: bool, placement: FirstFrame) {
    let state = WinHttpState::new();
    let tls = if secure {
        let (trust, server) = tls_peer();
        state.enable_loopback_tls(trust);
        Some(server)
    } else {
        None
    };
    let (client_ready, wait_for_client) = mpsc::channel();
    let peer = Peer::start(tls, move |mut io| {
        let request = io.read_request();
        assert!(request.starts_with("GET /test HTTP/1.1\r\n"));
        let accept = request_accept(&request);
        assert_eq!(header_values(&request, "X-Added"), ["added"]);
        assert_eq!(header_values(&request, "X-Sent"), ["sent"]);
        assert_eq!(
            header_values(&request, "Sec-WebSocket-Protocol"),
            ["al.first, al.second"]
        );
        // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-15.2
        let mut wire = match placement {
            FirstFrame::AfterEarlyHints => {
                b"HTTP/1.1 103 Early Hints\r\nLink: </test>; rel=preload\r\n\r\n".to_vec()
            }
            // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.5
            FirstFrame::AfterOpaqueEarlyHints => {
                b"HTTP/1.1 103 Early Hints\r\nX-Name: Andr\xe9\r\n\r\n".to_vec()
            }
            _ => Vec::new(),
        };
        wire.extend_from_slice(switching_protocols(&accept).as_bytes());
        // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.5
        if matches!(placement, FirstFrame::WithOpaqueField) {
            wire.extend_from_slice(b"X-Name: Andr\xe9\r\n");
        }
        wire.extend_from_slice(b"Sec-WebSocket-Protocol: al.second\r\n\r\n");
        // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-6.3
        match placement {
            FirstFrame::Coalesced
            | FirstFrame::AfterEarlyHints
            | FirstFrame::AfterOpaqueEarlyHints
            | FirstFrame::WithOpaqueField => {
                wire.extend_from_slice(HI);
                io.send(&wire);
            }
            FirstFrame::Split => {
                let split = wire.len() - 1;
                io.send(&wire[..split]);
                io.send(&wire[split..]);
                wait_for_client.recv_timeout(SERVER_TIMEOUT).unwrap();
                io.send(HI);
            }
        }
        io.expect_bytes(CLIENT_FRAME);
        io.send(NEXT);
        if let Some(tls) = &mut io.tls {
            io.socket.write_all(&tls.send_close_notify()).unwrap();
            wait_for_client.recv_timeout(SERVER_TIMEOUT).unwrap();
        }
    });

    let (session, connection, request) = client_request(&state, peer.address.port(), secure);
    set_upgrade(&state, request);
    let headers = wide("X-Added: added\r\nSec-WebSocket-Protocol: al.first, al.second\r\n");
    // SAFETY: The headers are a readable, NUL-terminated UTF-16 string.
    assert_eq!(
        unsafe {
            state.add_request_headers(request, headers.as_ptr(), u32::MAX, WINHTTP_ADDREQ_FLAG_ADD)
        },
        1
    );
    assert_eq!(
        send_request(&state, request, "X-Sent: sent\r\n"),
        1,
        "WinHTTP error {}",
        state.last_error()
    );
    assert_eq!(
        state.take_upgrade(request).err(),
        Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
    );
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    assert_eq!(query_status(&state, request), 101);
    assert_query_header(&state, request, "Sec-WebSocket-Protocol", "al.second");
    if matches!(placement, FirstFrame::WithOpaqueField) {
        assert_query_header(&state, request, "X-Name", "André");
    }
    if matches!(placement, FirstFrame::AfterOpaqueEarlyHints) {
        assert_eq!(
            query_header(&state, request, WINHTTP_QUERY_CUSTOM, Some("X-Name")),
            None
        );
    }
    let transport = state.take_upgrade(request).unwrap();
    assert_eq!(
        state.take_upgrade(request).err(),
        Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
    );
    assert_eq!(state.close_handle(request), 1);
    assert_eq!(
        state.take_upgrade(request).err(),
        Some(ERROR_INVALID_HANDLE)
    );
    if matches!(placement, FirstFrame::Split) {
        client_ready.send(()).unwrap();
    }

    let mut first = [0; HI.len()];
    read_exact(&transport, &mut first);
    assert_eq!(first, HI);

    thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut next = [0; NEXT.len()];
            read_exact(&transport, &mut next);
            assert_eq!(next, NEXT);
        });
        let deadline = Instant::now() + Duration::from_millis(CLIENT_TIMEOUT_MS as u64);
        while !transport.is_read_pending() {
            assert!(Instant::now() < deadline, "client reader did not start");
            thread::yield_now();
        }
        assert_eq!(state.open_handle_count(), 2);
        transport.write_all(CLIENT_FRAME).unwrap();
        reader.join().unwrap();
    });
    if secure {
        assert_eq!(transport.read(&mut [0]).unwrap(), 0);
        client_ready.send(()).unwrap();
    }
    assert_eq!(state.close_handle(connection), 1);
    assert_eq!(state.close_handle(session), 1);
    assert_eq!(state.open_handle_count(), 0);
    peer.finish();
}

#[test]
fn ws_coalesced_open_peer_returns_101_without_waiting_for_eof() {
    exchange(false, FirstFrame::Coalesced);
}

#[test]
fn ws_split_last_lf_and_first_frame() {
    exchange(false, FirstFrame::Split);
}

#[test]
fn wss_coalesced_header_and_first_frame_in_one_record() {
    exchange(true, FirstFrame::Coalesced);
}

#[test]
fn wss_split_last_lf_and_first_frame_across_records() {
    exchange(true, FirstFrame::Split);
}

#[test]
fn ws_early_hints_then_upgrade_keeps_peer_open() {
    exchange(false, FirstFrame::AfterEarlyHints);
}

#[test]
fn ws_opaque_early_hints_preserves_final_upgrade_and_first_frame() {
    exchange(false, FirstFrame::AfterOpaqueEarlyHints);
}

#[test]
fn ws_opaque_response_field_keeps_header_and_first_frame() {
    exchange(false, FirstFrame::WithOpaqueField);
}

fn invalid_upgrade_reply(case: &str, accept: &str) -> String {
    let mut response = switching_protocols(accept);
    match case {
        "missing accept" => {
            response = response.replace(&format!("Sec-WebSocket-Accept: {accept}\r\n"), "")
        }
        "duplicate accept" => response.push_str(&format!("sec-websocket-accept: {accept}\r\n")),
        "invalid accept" => {
            let different = if accept.starts_with('A') { 'B' } else { 'A' };
            response = response.replace(accept, &format!("{different}{}", &accept[1..]));
        }
        "connection" => {
            response = response.replace("keep-alive, UpGrAdE", "keep-alive, NopeUpgrade")
        }
        "upgrade" => {
            response = response.replace("\r\nUpgrade: WebSocket\r\n", "\r\nUpgrade: h2c\r\n")
        }
        "protocol" => response.push_str("Sec-WebSocket-Protocol: unsupported\r\n"),
        // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-8.6
        "content length" => response.push_str("Content-Length: 0\r\n"),
        // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-6.1
        "transfer encoding" => response.push_str("Transfer-Encoding: chunked\r\n"),
        "both framing fields" => {
            response.push_str("Content-Length: 0\r\nTransfer-Encoding: chunked\r\n")
        }
        _ => unreachable!(),
    }
    response
}

#[test]
fn winhttp_round1_f4_bad_upgrade_fixture_preserves_accept() {
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-4.2.2
    let accept = "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=";
    let valid = switching_protocols(accept);
    let invalid = invalid_upgrade_reply("upgrade", accept);
    assert_eq!(
        invalid,
        valid.replace("\r\nUpgrade: WebSocket\r\n", "\r\nUpgrade: h2c\r\n")
    );
}

#[test]
fn invalid_upgrade_replies_keep_status_but_drop_socket() {
    for case in [
        "missing accept",
        "duplicate accept",
        "invalid accept",
        "connection",
        "upgrade",
        "protocol",
        "content length",
        "transfer encoding",
        "both framing fields",
    ] {
        let peer = Peer::start(None, move |mut io| {
            let accept = request_accept(&io.read_request());
            let mut response = invalid_upgrade_reply(case, &accept);
            response.push_str("\r\n");
            io.send(response.as_bytes());
            io.expect_eof();
        });
        let state = WinHttpState::new();
        let (_, _, request) = client_request(&state, peer.address.port(), false);
        set_upgrade(&state, request);
        assert_eq!(send_request(&state, request, ""), 1, "{case}");
        assert_eq!(
            state.receive_response(request, ptr::null_mut()),
            1,
            "{case}"
        );
        assert_eq!(query_status(&state, request), 101, "{case}");
        if matches!(case, "content length" | "both framing fields") {
            assert_query_header(&state, request, "Content-Length", "0");
        }
        if matches!(case, "transfer encoding" | "both framing fields") {
            assert_query_header(&state, request, "Transfer-Encoding", "chunked");
        }
        assert_eq!(
            state.take_upgrade(request).err(),
            Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE),
            "{case}"
        );
        peer.finish();
    }
}

#[test]
fn closing_request_before_takeover_drops_socket() {
    let peer = Peer::start(None, |mut io| {
        let accept = request_accept(&io.read_request());
        io.send(format!("{}\r\n", switching_protocols(&accept)).as_bytes());
        io.expect_eof();
    });
    let state = WinHttpState::new();
    let (_, _, request) = client_request(&state, peer.address.port(), false);
    set_upgrade(&state, request);
    assert_eq!(send_request(&state, request, ""), 1);
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    assert_eq!(state.close_handle(request), 1);
    assert_eq!(
        state.take_upgrade(request).err(),
        Some(ERROR_INVALID_HANDLE)
    );
    peer.finish();
}

#[test]
fn conflicting_request_headers_and_body_never_connect() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let state = WinHttpState::new();

    let (_, _, request) = client_request(&state, port, false);
    set_upgrade(&state, request);
    let key = wide("Sec-WebSocket-Key: app-supplied-key\r\n");
    // SAFETY: The headers are a readable, NUL-terminated UTF-16 string.
    assert_eq!(
        unsafe {
            state.add_request_headers(request, key.as_ptr(), u32::MAX, WINHTTP_ADDREQ_FLAG_ADD)
        },
        1
    );
    assert_eq!(send_request(&state, request, ""), 0);
    assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

    let (_, _, request) = client_request(&state, port, false);
    set_upgrade(&state, request);
    assert_eq!(send_request(&state, request, "Connection: close\r\n"), 0);
    assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

    let (_, _, request) = client_request(&state, port, false);
    set_upgrade(&state, request);
    let body = [0x21u8];
    // SAFETY: The optional body is readable for one byte. There are no explicit headers.
    assert_eq!(
        unsafe { state.send_request(request, ptr::null(), 0, body.as_ptr().cast(), 1, 1, 0) },
        0
    );
    assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
}

#[derive(Clone, Copy, Debug)]
enum OversizeSource {
    Send,
    AddBeforeUpgrade,
    AddAfterUpgrade,
}

fn oversized_upgrade_headers(source: OversizeSource, nul_terminated: bool) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let state = WinHttpState::new();
    let (_, _, request) = client_request(&state, listener.local_addr().unwrap().port(), false);
    let padding = "a".repeat(MAX_WSTRING_UNITS - "X-Pad: \r\n".len());
    let headers = wide(&format!("X-Pad: {padding}\r\nX-End: yes\r\n"));
    let length = if nul_terminated {
        u32::MAX
    } else {
        (headers.len() - 1) as u32
    };

    let denied = match source {
        OversizeSource::Send => {
            set_upgrade(&state, request);
            // SAFETY: The UTF-16 buffer is readable for the supplied length and NUL-terminated.
            (unsafe { state.send_request(request, headers.as_ptr(), length, ptr::null(), 0, 0, 0) })
                == 0
        }
        OversizeSource::AddBeforeUpgrade | OversizeSource::AddAfterUpgrade => {
            let upgrade_first = matches!(source, OversizeSource::AddAfterUpgrade);
            if upgrade_first {
                set_upgrade(&state, request);
            }
            // SAFETY: The UTF-16 buffer is readable for the supplied length and NUL-terminated.
            let added = unsafe {
                state.add_request_headers(
                    request,
                    headers.as_ptr(),
                    length,
                    WINHTTP_ADDREQ_FLAG_ADD,
                )
            };
            added == 0
                || (!upgrade_first && !try_set_upgrade(&state, request))
                || send_request(&state, request, "") == 0
        }
    };
    assert!(
        matches!(listener.accept(), Err(error) if error.kind() == io::ErrorKind::WouldBlock),
        "{source:?}, NUL-terminated={nul_terminated}: oversized headers reached the network"
    );
    assert!(denied, "{source:?}, NUL-terminated={nul_terminated}");
}

#[test]
fn oversized_upgrade_headers_via_send_never_connect() {
    for nul_terminated in [false, true] {
        oversized_upgrade_headers(OversizeSource::Send, nul_terminated);
    }
}

#[test]
fn oversized_upgrade_headers_via_add_before_or_after_option_never_connect() {
    for source in [
        OversizeSource::AddBeforeUpgrade,
        OversizeSource::AddAfterUpgrade,
    ] {
        for nul_terminated in [false, true] {
            oversized_upgrade_headers(source, nul_terminated);
        }
    }
}

#[test]
fn winhttp_round2_f1_incomplete_add_if_new_leaves_original_offer_usable() {
    let padding = "a".repeat(MAX_WSTRING_UNITS - "X-Pad: \r\n".len());
    let headers = wide(&format!(
        "X-Pad: {padding}\r\nsec-websocket-protocol: two\r\n"
    ));
    let mut observations = Vec::new();
    for option_first in [false, true] {
        for length in [(headers.len() - 1) as u32, u32::MAX] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let state = WinHttpState::new();
            let (session, connection, request) =
                client_request(&state, listener.local_addr().unwrap().port(), false);
            if option_first {
                set_upgrade(&state, request);
            }
            assert_eq!(
                add_fields(
                    &state,
                    request,
                    "Sec-WebSocket-Protocol: one\r\n",
                    WINHTTP_ADDREQ_FLAG_ADD
                ),
                1
            );
            let original = state.request_headers(request);
            // SAFETY: The buffer is readable for the supplied length and NUL-terminated.
            let add = unsafe {
                state.add_request_headers(
                    request,
                    headers.as_ptr(),
                    length,
                    WINHTTP_ADDREQ_FLAG_ADD_IF_NEW,
                )
            };
            let add_error = state.last_error();
            let unchanged = state.request_headers(request) == original;
            if !option_first {
                set_upgrade(&state, request);
            }
            let (send, send_error, clean_get) = thread::scope(|scope| {
                let peer = scope.spawn(|| {
                    let Some(mut io) = accept_retry_connection(&listener) else {
                        return false;
                    };
                    let head = io.read_request();
                    let accept = request_accept(&head);
                    assert!(head.starts_with("GET /test HTTP/1.1\r\n"));
                    assert_eq!(header_values(&head, "Sec-WebSocket-Protocol"), ["one"]);
                    assert!(header_values(&head, "X-Pad").is_empty());
                    io.send(
                        format!(
                            "{}Sec-WebSocket-Protocol: one\r\n\r\n",
                            switching_protocols(&accept)
                        )
                        .as_bytes(),
                    );
                    io.expect_eof();
                    true
                });
                let send = send_request(&state, request, "");
                let send_error = state.last_error();
                if send == 1 {
                    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
                    drop(state.take_upgrade(request).unwrap());
                }
                for handle in [request, connection, session] {
                    assert_eq!(state.close_handle(handle), 1);
                }
                (send, send_error, peer.join().unwrap())
            });
            observations.push((
                option_first,
                length,
                (add, add_error, unchanged, send, send_error, clean_get),
            ));
        }
    }
    assert!(
        observations.iter().all(|(_, _, result)| *result == (0, ERROR_INVALID_PARAMETER, true, 1, ERROR_SUCCESS, true)),
        "option before adds, length, and (add result/error, unchanged fields, send result/error, clean GET): {observations:?}"
    );
}

#[test]
fn upgrade_with_whitespace_in_authority_never_connects() {
    assert_invalid_generated_host_never_connects("127.0.0.1 ");
}

#[test]
fn upgrade_with_bracketed_ipv4_in_generated_host_never_connects() {
    assert_invalid_generated_host_never_connects("[127.0.0.1]");
}

fn assert_invalid_generated_host_never_connects(host: &str) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let state = WinHttpState::new();
    let (_, _, request) =
        client_request_to_host(&state, host, listener.local_addr().unwrap().port(), false);
    let denied = !try_set_upgrade(&state, request) || send_request(&state, request, "") == 0;
    assert!(
        matches!(listener.accept(), Err(error) if error.kind() == io::ErrorKind::WouldBlock),
        "invalid generated Host reached the socket: {host:?}"
    );
    assert!(denied);
}

#[test]
fn normal_http_200_and_refused_upgrade_403_have_readable_bodies() {
    for (upgrade, status, interim) in [(false, 200, false), (false, 200, true), (true, 403, false)]
    {
        let peer = Peer::start(None, move |mut io| {
            let request = io.read_request();
            if upgrade {
                request_accept(&request);
            } else {
                assert!(request.starts_with("GET /test HTTP/1.1\r\n"));
                assert!(header_values(&request, "Upgrade").is_empty());
                assert!(header_values(&request, "Sec-WebSocket-Key").is_empty());
            }
            if interim {
                io.send(b"HTTP/1.1 100 Continue\r\n\r\n");
            }
            let reason = if upgrade { "Forbidden" } else { "OK" };
            io.send(
                format!("HTTP/1.1 {status} {reason}\r\nContent-Length: 3\r\n\r\nhey").as_bytes(),
            );
            io.expect_eof();
        });
        let state = WinHttpState::new();
        let (_, _, request) = client_request(&state, peer.address.port(), false);
        if upgrade {
            set_upgrade(&state, request);
        }
        assert_eq!(send_request(&state, request, ""), 1);
        assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
        assert_eq!(query_status(&state, request), status);
        let mut bytes = 0;
        let mut body = [0; 3];
        // SAFETY: The body and byte count point to writable buffers of the stated sizes.
        assert_eq!(
            unsafe { state.read_data(request, body.as_mut_ptr().cast(), 3, &mut bytes) },
            1
        );
        assert_eq!(bytes, 3);
        assert_eq!(&body, b"hey");
        assert_eq!(
            state.take_upgrade(request).err(),
            Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
        );
        peer.finish();
    }
}

#[test]
fn upgrade_refusal_preserves_opaque_and_utf8_fields() {
    for (reason, name, expected_reason, expected_name) in [
        (
            b"Forbidden".as_slice(),
            b"Andr\xe9\xa0".as_slice(),
            "Forbidden",
            "André\u{a0}",
        ),
        (b"Refus\xe9", b"Andr\xe9", "Refusé", "André"),
        (b"Refus\xc3\xa9", b"Andr\xc3\xa9", "Refusé", "André"),
        // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.6.3
        (
            b"Refus\xc3\xa9",
            b"Andr\xc3\xa9\xc2\xa0",
            "Refusé",
            "André\u{a0}",
        ),
    ] {
        let peer = Peer::start(None, move |mut io| {
            request_accept(&io.read_request());
            io.send(
                &[
                    b"HTTP/1.1 403 ".as_slice(),
                    reason,
                    b"\r\nX-Name: \t",
                    name,
                    b"\t\r\nContent-Length: 3\r\n\r\nhey",
                ]
                .concat(),
            );
            io.expect_eof();
        });
        let state = WinHttpState::new();
        let (_, _, request) = client_request(&state, peer.address.port(), false);
        set_upgrade(&state, request);
        assert_eq!(send_request(&state, request, ""), 1);
        assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
        assert_eq!(query_status(&state, request), 403);
        assert_eq!(
            query_header(&state, request, WINHTTP_QUERY_STATUS_TEXT, None).as_deref(),
            Some(expected_reason)
        );
        assert_query_header(&state, request, "X-Name", expected_name);

        let mut bytes = 0;
        let mut body = [0; 3];
        // SAFETY: The body and byte count point to writable buffers of the stated sizes.
        assert_eq!(
            unsafe { state.read_data(request, body.as_mut_ptr().cast(), 3, &mut bytes) },
            1
        );
        assert_eq!(bytes, 3);
        assert_eq!(&body, b"hey");
        assert_eq!(
            state.take_upgrade(request).err(),
            Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
        );
        peer.finish();
    }
}

#[test]
fn wss_requires_tls_opt_in_and_trusted_peer() {
    let unused_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    unused_listener.set_nonblocking(true).unwrap();
    let state = WinHttpState::new();
    let (_, _, request) =
        client_request(&state, unused_listener.local_addr().unwrap().port(), true);
    set_upgrade(&state, request);
    assert_eq!(send_request(&state, request, ""), 0);
    assert_eq!(state.last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
    assert_eq!(
        unused_listener.accept().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );

    let (_, server) = tls_peer();
    let peer = Peer::start(Some(server), |mut io| io.expect_eof());
    state.enable_loopback_tls(Tls13TrustStore::empty());
    let (_, _, request) = client_request(&state, peer.address.port(), true);
    set_upgrade(&state, request);
    assert_eq!(send_request(&state, request, ""), 0);
    assert_eq!(state.last_error(), ERROR_WINHTTP_SECURE_FAILURE);
    peer.finish();
}

#[test]
fn replacing_subprotocol_updates_wire_offer_and_selection() {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpaddrequestheaders
    let (observed, offers) = mpsc::channel();
    let peer = Peer::start(None, move |mut io| {
        let request = io.read_request();
        let accept = request_accept(&request);
        observed
            .send(header_values(&request, "Sec-WebSocket-Protocol").join(", "))
            .unwrap();
        io.send(
            format!(
                "{}Sec-WebSocket-Protocol: old\r\n\r\n",
                switching_protocols(&accept)
            )
            .as_bytes(),
        );
        io.expect_eof();
    });
    let state = WinHttpState::new();
    let (_, _, request) = client_request(&state, peer.address.port(), false);
    set_upgrade(&state, request);
    for (field, modifier) in [
        ("Sec-WebSocket-Protocol: old\r\n", WINHTTP_ADDREQ_FLAG_ADD),
        (
            "sec-websocket-protocol: new\r\n",
            WINHTTP_ADDREQ_FLAG_REPLACE,
        ),
    ] {
        let header = wide(field);
        // SAFETY: Each header is a readable, NUL-terminated UTF-16 string.
        assert_eq!(
            unsafe { state.add_request_headers(request, header.as_ptr(), u32::MAX, modifier) },
            1
        );
    }
    assert_eq!(send_request(&state, request, ""), 1);
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    assert_eq!(query_status(&state, request), 101);
    let result = state.take_upgrade(request).err();
    let wire = offers.recv_timeout(SERVER_TIMEOUT).unwrap();
    peer.finish();
    assert_eq!(
        (wire.as_str(), result),
        ("new", Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE))
    );
}

fn check_aeg_f1_subprotocol_selection(selected: &'static str, expected_upgrade: Option<u32>) {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpaddrequestheaders
    // Assumptions: ADD_IF_NEW is 0x10000000 and a duplicate reports ERROR_INVALID_PARAMETER.
    const ADD_IF_NEW: u32 = 0x1000_0000;

    let (observed, offers) = mpsc::channel();
    let peer = Peer::start(None, move |mut io| {
        let head = io.read_request();
        let accept = request_accept(&head);
        let protocols = header_values(&head, "Sec-WebSocket-Protocol")
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        observed.send(protocols).unwrap();
        io.send(
            format!(
                "{}Sec-WebSocket-Protocol: {selected}\r\n\r\n",
                switching_protocols(&accept)
            )
            .as_bytes(),
        );
        io.expect_eof();
    });
    let state = WinHttpState::new();
    let (session, connection, request) = client_request(&state, peer.address.port(), false);
    set_upgrade(&state, request);
    let original = wide("Sec-WebSocket-Protocol: one\r\n");
    let duplicate = wide("sec-websocket-protocol: two\r\n");
    // SAFETY: Both headers are readable, NUL-terminated UTF-16 strings.
    let duplicate_result = unsafe {
        assert_eq!(
            state.add_request_headers(
                request,
                original.as_ptr(),
                u32::MAX,
                WINHTTP_ADDREQ_FLAG_ADD
            ),
            1
        );
        state.add_request_headers(request, duplicate.as_ptr(), u32::MAX, ADD_IF_NEW)
    };
    let duplicate_error = state.last_error();

    // Exercise the actual upgrade even if the duplicate was erroneously accepted.
    assert_eq!(send_request(&state, request, ""), 1);
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    assert_eq!(query_status(&state, request), 101);
    assert_query_header(&state, request, "Sec-WebSocket-Protocol", selected);
    let upgrade_error = state.take_upgrade(request).err();
    let wire = offers.recv_timeout(SERVER_TIMEOUT).unwrap();
    for handle in [request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
    assert_eq!(state.open_handle_count(), 0);
    peer.finish();

    assert_eq!(
        (duplicate_result, duplicate_error, wire, upgrade_error),
        (
            0,
            ERROR_INVALID_PARAMETER,
            vec!["one".to_owned()],
            expected_upgrade
        ),
        "server selected {selected}; results are (ADD_IF_NEW, LastError, wire offers, upgrade error)"
    );
}

#[test]
fn winhttp_aeg_f1_add_if_new_rejects_unoffered_selection() {
    check_aeg_f1_subprotocol_selection("two", Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE));
}

#[test]
fn winhttp_aeg_f1_add_if_new_retains_offered_selection() {
    check_aeg_f1_subprotocol_selection("one", None);
}

#[test]
fn winhttp_aeg_f1_header_modifiers_apply_to_http_and_upgrade_requests() {
    for upgrade in [false, true] {
        let peer = Peer::start(None, move |mut io| {
            let head = io.read_request();
            assert!(head.starts_with("GET /test HTTP/1.1\r\n"));
            assert_eq!(
                header_values(&head, "X-Comma"),
                ["one, three", "two", "four"]
            );
            assert_eq!(header_values(&head, "X-Semicolon"), ["a=1; c=3", "b=2"]);
            assert_eq!(header_values(&head, "X-Replace"), ["new"]);
            assert_eq!(header_values(&head, "X-Readded"), ["fresh"]);
            assert_eq!(header_values(&head, "X-Added"), ["new"]);
            assert_eq!(header_values(&head, "X-Empty"), [""]);
            for name in ["X-Remove", "X-Missing", "X-Rolled-Back"] {
                assert!(header_values(&head, name).is_empty(), "{name}");
            }
            if upgrade {
                // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-4.1
                assert_eq!(
                    header_values(&head, "Sec-WebSocket-Protocol"),
                    ["one, three, two, four"]
                );
                let accept = request_accept(&head);
                io.send(
                    format!(
                        "{}Sec-WebSocket-Protocol: four\r\n\r\n",
                        switching_protocols(&accept)
                    )
                    .as_bytes(),
                );
            } else {
                assert!(header_values(&head, "Upgrade").is_empty());
                assert!(header_values(&head, "Sec-WebSocket-Key").is_empty());
                io.send(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
            }
            io.expect_eof();
        });
        let state = WinHttpState::new();
        let (session, connection, request) = client_request(&state, peer.address.port(), false);
        assert_eq!(
            add_fields(
                &state,
                request,
                "X-Comma: one\r\nX-Comma: two\r\nX-Semicolon: a=1\r\nX-Semicolon: b=2\r\n\
                 X-Replace: old\r\nX-Remove: old\r\nX-Readded: old\r\nX-Empty:\r\n",
                WINHTTP_ADDREQ_FLAG_ADD
            ),
            1
        );
        assert_eq!(
            add_fields(
                &state,
                request,
                "X-Rolled-Back: rejected\r\nx-empty: duplicate\r\n",
                WINHTTP_ADDREQ_FLAG_ADD_IF_NEW
            ),
            0
        );
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
        if upgrade {
            assert_eq!(
                add_fields(
                    &state,
                    request,
                    "Sec-WebSocket-Protocol: one\r\nSec-WebSocket-Protocol: two\r\n",
                    WINHTTP_ADDREQ_FLAG_ADD
                ),
                1
            );
            set_upgrade(&state, request);
            assert_eq!(
                add_fields(
                    &state,
                    request,
                    "Sec-WebSocket-Protocol: three\r\n",
                    WINHTTP_ADDREQ_FLAG_COALESCE_WITH_COMMA
                ),
                1
            );
        }
        for (fields, flags) in [
            (
                "x-comma: three\r\n",
                WINHTTP_ADDREQ_FLAG_COALESCE_WITH_COMMA,
            ),
            (
                "x-semicolon: c=3\r\n",
                WINHTTP_ADDREQ_FLAG_COALESCE_WITH_SEMICOLON,
            ),
            (
                "x-replace: new\r\nx-remove: \t\r\nx-readded:\r\nX-Missing: ignored\r\n",
                WINHTTP_ADDREQ_FLAG_REPLACE,
            ),
            (
                "X-Added: new\r\n",
                WINHTTP_ADDREQ_FLAG_REPLACE | WINHTTP_ADDREQ_FLAG_ADD,
            ),
            ("X-Readded: fresh\r\n", WINHTTP_ADDREQ_FLAG_ADD_IF_NEW),
        ] {
            assert_eq!(add_fields(&state, request, fields, flags), 1);
        }
        let send = if upgrade {
            "X-Comma: four\r\nSec-WebSocket-Protocol: four\r\n"
        } else {
            "X-Comma: four\r\n"
        };
        assert_eq!(send_request(&state, request, send), 1);
        assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
        assert_eq!(
            query_status(&state, request),
            if upgrade { 101 } else { 200 }
        );
        if upgrade {
            drop(state.take_upgrade(request).unwrap());
        } else {
            let mut body = [0; 2];
            let mut count = 0;
            // SAFETY: Both outputs are writable for their advertised sizes.
            assert_eq!(
                unsafe { state.read_data(request, body.as_mut_ptr().cast(), 2, &mut count) },
                1
            );
            assert_eq!((body, count), (*b"ok", 2));
        }
        for handle in [request, connection, session] {
            assert_eq!(state.close_handle(handle), 1);
        }
        peer.finish();
    }
}

#[test]
fn winhttp_aeg_f1_invalid_effective_protocol_tokens_never_connect() {
    const FIRST: &str = "synthetic-r7-first";
    const SECOND: &str = "synthetic-r7-second";
    let invalid = "invalid WebSocket subprotocol token";
    let mut mismatches = Vec::new();
    for (fields, modifier, send, reason) in [
        (
            SECOND,
            WINHTTP_ADDREQ_FLAG_COALESCE_WITH_SEMICOLON,
            "",
            invalid,
        ),
        (
            "synthetic-r7-second words",
            WINHTTP_ADDREQ_FLAG_ADD,
            "",
            invalid,
        ),
        ("synthetic-r7-second,", WINHTTP_ADDREQ_FLAG_ADD, "", invalid),
        (
            SECOND,
            WINHTTP_ADDREQ_FLAG_ADD,
            "Sec-WebSocket-Protocol: synthetic-r7-first\r\n",
            "duplicate WebSocket subprotocol token",
        ),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let (state, recorder) = recording_state();
        let (session, connection, request) =
            client_request(&state, listener.local_addr().unwrap().port(), false);
        set_upgrade(&state, request);
        assert_eq!(
            add_fields(
                &state,
                request,
                &format!("Sec-WebSocket-Protocol: {FIRST}\r\n"),
                WINHTTP_ADDREQ_FLAG_ADD
            ),
            1
        );
        assert_eq!(
            add_fields(
                &state,
                request,
                &format!("sec-websocket-protocol: {fields}\r\n"),
                modifier
            ),
            1
        );
        let result = send_request(&state, request, send);
        let error = state.last_error();
        assert!(
            matches!(listener.accept(), Err(error) if error.kind() == io::ErrorKind::WouldBlock),
            "invalid protocol reached the network: {fields:?} / {send:?}"
        );
        assert_eq!((result, error), (0, ERROR_INVALID_PARAMETER));
        for handle in [request, connection, session] {
            assert_eq!(state.close_handle(handle), 1);
        }
        let events = recorder.events();
        let observed: Vec<_> = events
            .iter()
            .filter(|event| matches!(event.fields.get("symbol"), Some(TelemetryValue::Str(symbol)) if symbol == "WinHttpSendRequest"))
            .map(|event| event.message.as_str())
            .collect();
        let expected =
            format!("WinHttpSendRequest(0x{request:x}) -> {ERROR_INVALID_PARAMETER} ({reason})");
        for event in &events {
            let line = event.to_json_line();
            assert!(
                !line.contains(FIRST) && !line.contains(SECOND),
                "recorder exposed a subprotocol offer"
            );
        }
        if observed != [expected.as_str()] {
            mismatches.push((
                observed.into_iter().map(str::to_owned).collect::<Vec<_>>(),
                expected,
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "observed and expected protocol diagnostics: {mismatches:?}"
    );
}

pub(super) fn accept_retry_connection(listener: &TcpListener) -> Option<PeerIo> {
    accept_test_connection(listener, || false)
}

fn accept_test_connection(listener: &TcpListener, finished: impl Fn() -> bool) -> Option<PeerIo> {
    let deadline = Instant::now() + SERVER_TIMEOUT;
    loop {
        match listener.accept() {
            Ok((socket, _)) => {
                socket.set_nonblocking(false).unwrap();
                socket.set_read_timeout(Some(SERVER_TIMEOUT)).unwrap();
                socket.set_write_timeout(Some(SERVER_TIMEOUT)).unwrap();
                return Some(PeerIo { socket, tls: None });
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                if finished() || Instant::now() >= deadline {
                    return None;
                }
                thread::park_timeout(Duration::from_millis(5));
            }
            Err(error) => panic!("retry peer could not accept: {error}"),
        }
    }
}

#[test]
fn winhttp_round5_f1_rejects_overlong_add_and_replace_without_poisoning_get() {
    let padding = "a".repeat(MAX_WSTRING_UNITS - "X-Original: edited\r\nX-Pad: \r\n".len());
    let exact = format!("X-Original: edited\r\nX-Pad: {padding}\r\n");
    let oversized = wide(&format!("{exact}X-Tail: dropped\r\n"));
    let exact = wide(&exact);
    let mut failures = Vec::new();
    for modifier in [WINHTTP_ADDREQ_FLAG_ADD, WINHTTP_ADDREQ_FLAG_REPLACE] {
        for (upgrade_first, complete) in [
            (None, false),
            (Some(false), false),
            (Some(true), false),
            (Some(true), true),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let state = WinHttpState::new();
            let (session, connection, request) =
                client_request(&state, listener.local_addr().unwrap().port(), false);
            if upgrade_first == Some(true) {
                set_upgrade(&state, request);
            }
            assert_eq!(
                add_fields(
                    &state,
                    request,
                    "X-Original: fresh\r\n",
                    WINHTTP_ADDREQ_FLAG_ADD
                ),
                1
            );
            let original = state.request_headers(request);
            let input = if complete { &exact } else { &oversized };
            // SAFETY: The buffer is readable for the supplied explicit length.
            let add = unsafe {
                state.add_request_headers(
                    request,
                    input.as_ptr(),
                    (input.len() - 1) as u32,
                    modifier,
                )
            };
            let add_error = state.last_error();
            let changed = state.request_headers(request) != original;
            if upgrade_first == Some(false) {
                set_upgrade(&state, request);
            }
            let send_finished = std::sync::atomic::AtomicBool::new(false);
            let (send, send_error, wire) = thread::scope(|scope| {
                use std::sync::atomic::Ordering;

                let peer = scope.spawn(|| {
                    let mut io = accept_test_connection(&listener, || {
                        send_finished.load(Ordering::Acquire)
                    })?;
                    let head = io.read_request();
                    assert!(head.starts_with("GET /test HTTP/1.1\r\n"));
                    let originals = header_values(&head, "X-Original");
                    let original_only = originals == ["fresh"];
                    let edited = originals.contains(&"edited");
                    let pad_len = header_values(&head, "X-Pad")
                        .first()
                        .map(|value| value.len());
                    assert!(header_values(&head, "X-Tail").is_empty());
                    if upgrade_first.is_some() {
                        let accept = request_accept(&head);
                        io.send(format!("{}\r\n", switching_protocols(&accept)).as_bytes());
                    } else {
                        assert!(header_values(&head, "Upgrade").is_empty());
                        io.send(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
                    }
                    io.expect_eof();
                    Some((original_only, edited, pad_len))
                });
                let send = send_request(&state, request, "");
                let send_error = state.last_error();
                send_finished.store(true, Ordering::Release);
                if send == 1 {
                    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
                    assert_eq!(
                        query_status(&state, request),
                        if upgrade_first.is_some() { 101 } else { 200 }
                    );
                    if upgrade_first.is_some() {
                        drop(state.take_upgrade(request).unwrap());
                    }
                }
                for handle in [request, connection, session] {
                    assert_eq!(state.close_handle(handle), 1);
                }
                (send, send_error, peer.join().unwrap())
            });
            let observed = (add, add_error, changed, send, send_error, wire);
            let expected = if complete {
                let pad_len = (modifier == WINHTTP_ADDREQ_FLAG_ADD).then_some(padding.len());
                (
                    1,
                    ERROR_SUCCESS,
                    true,
                    1,
                    ERROR_SUCCESS,
                    Some((false, true, pad_len)),
                )
            } else {
                (
                    0,
                    ERROR_INVALID_PARAMETER,
                    false,
                    1,
                    ERROR_SUCCESS,
                    Some((true, false, None)),
                )
            };
            if observed != expected {
                failures.push((modifier, upgrade_first, complete, observed, expected));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "modifier, option order, exact bound, observed and expected (add result/error, changed fields, send result/error, original only/edited/padding length): {failures:?}"
    );
}

#[test]
fn winhttp_round6_f1_rejects_malformed_add_block_and_keeps_original_offer() {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpaddrequestheaders#remarks
    use std::sync::atomic::{AtomicBool, Ordering};

    let mut failures = Vec::new();
    for (case, field) in [
        ("invalid name", "Bad Name: value\r\n"),
        ("missing colon", "Bad-Name\r\n"),
        ("control in value", "Bad-Value: value\u{1}\r\n"),
    ] {
        for option_first in [false, true] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let state = WinHttpState::new();
            let (session, connection, request) =
                client_request(&state, listener.local_addr().unwrap().port(), false);
            assert_eq!(
                add_fields(
                    &state,
                    request,
                    "Sec-WebSocket-Protocol: one\r\n",
                    WINHTTP_ADDREQ_FLAG_ADD
                ),
                1
            );
            if option_first {
                set_upgrade(&state, request);
            }
            let original = state.request_headers(request);
            let add = add_fields(
                &state,
                request,
                &format!("X-Trace: prefix\r\n{field}"),
                WINHTTP_ADDREQ_FLAG_ADD_IF_NEW,
            );
            let add_error = state.last_error();
            let unchanged = state.request_headers(request) == original;
            if !option_first {
                set_upgrade(&state, request);
            }
            let finished = AtomicBool::new(false);
            let (send, send_error, clean_get) = thread::scope(|scope| {
                let peer = scope.spawn(|| {
                    let Some(mut io) =
                        accept_test_connection(&listener, || finished.load(Ordering::Acquire))
                    else {
                        return false;
                    };
                    let head = io.read_request();
                    let accept = request_accept(&head);
                    let clean = head.starts_with("GET /test HTTP/1.1\r\n")
                        && header_values(&head, "Sec-WebSocket-Protocol") == ["one"]
                        && !head.contains("X-Trace:")
                        && !head.contains(field);
                    io.send(
                        format!(
                            "{}Sec-WebSocket-Protocol: one\r\n\r\n",
                            switching_protocols(&accept)
                        )
                        .as_bytes(),
                    );
                    io.expect_eof();
                    clean
                });
                let send = send_request(&state, request, "");
                let error = state.last_error();
                finished.store(true, Ordering::Release);
                if send == 1 {
                    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
                    drop(state.take_upgrade(request).unwrap());
                }
                for handle in [request, connection, session] {
                    assert_eq!(state.close_handle(handle), 1);
                }
                (send, error, peer.join().unwrap())
            });
            let observed = (add, add_error, unchanged, send, send_error, clean_get);
            if observed != (0, ERROR_INVALID_PARAMETER, true, 1, ERROR_SUCCESS, true) {
                failures.push((case, option_first, observed));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "invalid case, option first, and (add result/error, unchanged fields, send result/error, clean GET): {failures:?}"
    );
}

#[test]
fn winhttp_round6_f2_validates_direct_http_headers_before_connecting_or_writing() {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpsendrequest#remarks
    use std::io::BufRead;
    use std::sync::atomic::{AtomicBool, Ordering};

    let padding = "a".repeat(MAX_WSTRING_UNITS - "X-Pad: \r\n".len());
    let prefix = format!("X-Pad: {padding}\r\n");
    let oversized = wide(&format!("{prefix}X-End: dropped\r\n"));
    let exact = wide(&prefix);
    let malformed = wide("X-Trace: prefix\r\nBad Name: value\r\n");
    let mut failures = Vec::new();
    for deferred in [false, true] {
        for (case, input, nul, valid) in [
            ("overlong explicit", &oversized, false, false),
            ("overlong NUL", &oversized, true, false),
            ("exact explicit", &exact, false, true),
            ("exact NUL", &exact, true, true),
            ("malformed", &malformed, true, false),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let state = WinHttpState::new();
            let (session, connection, get) =
                client_request(&state, listener.local_addr().unwrap().port(), false);
            let request = if deferred {
                let verb = wide("POST");
                let path = wide("/test");
                // SAFETY: Verb and path are readable, NUL-terminated UTF-16.
                let post = unsafe {
                    state.open_request(
                        connection,
                        verb.as_ptr(),
                        path.as_ptr(),
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        0,
                    )
                };
                assert_ne!(post, 0);
                assert_eq!(
                    state.set_timeouts(
                        post,
                        CLIENT_TIMEOUT_MS,
                        CLIENT_TIMEOUT_MS,
                        CLIENT_TIMEOUT_MS,
                        CLIENT_TIMEOUT_MS
                    ),
                    1
                );
                assert_eq!(state.close_handle(get), 1);
                post
            } else {
                get
            };
            let finished = AtomicBool::new(false);
            let (sent, written, wire) = thread::scope(|scope| {
                let peer = scope.spawn(|| {
                    let mut io =
                        accept_test_connection(&listener, || finished.load(Ordering::Acquire))?;
                    let mut reader = io::BufReader::new(&mut io.socket);
                    let mut head = String::new();
                    while !head.ends_with("\r\n\r\n") {
                        assert_ne!(reader.read_line(&mut head).unwrap(), 0);
                        assert!(head.len() <= 32 * 1024);
                    }
                    assert!(head.starts_with(if deferred {
                        "POST /test HTTP/1.1\r\n"
                    } else {
                        "GET /test HTTP/1.1\r\n"
                    }));
                    if deferred {
                        let mut body = [0];
                        reader.read_exact(&mut body).unwrap();
                        assert_eq!(&body, b"x");
                    }
                    let pad_len = header_values(&head, "X-Pad")
                        .first()
                        .map(|value| value.len());
                    let extra = head.contains("X-End:")
                        || head.contains("X-Trace:")
                        || head.contains("Bad Name:");
                    io.send(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
                    io.expect_eof();
                    Some((pad_len, extra))
                });
                let len = if nul {
                    u32::MAX
                } else {
                    (input.len() - 1) as u32
                };
                // SAFETY: The entire header buffer is readable. There is no optional body.
                let send = unsafe {
                    state.send_request(
                        request,
                        input.as_ptr(),
                        len,
                        ptr::null(),
                        0,
                        u32::from(deferred),
                        0,
                    )
                };
                let sent = (send, state.last_error());
                let written = deferred.then(|| {
                    // SAFETY: The one-byte body is readable and the byte count output is optional.
                    let result = unsafe {
                        state.write_data(request, b"x".as_ptr().cast(), 1, ptr::null_mut())
                    };
                    (result, state.last_error())
                });
                if send == 1 {
                    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
                    assert_eq!(query_status(&state, request), 200);
                }
                finished.store(true, Ordering::Release);
                for handle in [request, connection, session] {
                    assert_eq!(state.close_handle(handle), 1);
                }
                (sent, written, peer.join().unwrap())
            });
            let expected = if valid {
                (
                    (1, ERROR_SUCCESS),
                    deferred.then_some((1, ERROR_SUCCESS)),
                    Some((Some(padding.len()), false)),
                )
            } else {
                (
                    (0, ERROR_INVALID_PARAMETER),
                    deferred.then_some((0, ERROR_WINHTTP_INCORRECT_HANDLE_STATE)),
                    None,
                )
            };
            if (sent, written, wire) != expected {
                failures.push((case, deferred, sent, written, wire, expected));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "case, deferred body, SendRequest result/error, WriteData result/error, wire (padding/extra fields), and expected: {failures:?}"
    );
}

#[derive(Clone, Copy)]
enum RetryRead {
    UntilZero,
    Exact,
    Empty204,
    TransferEncoding(&'static str),
}

fn read_http_body(state: &WinHttpState, request: usize, body: &mut [u8]) -> u32 {
    let mut count = u32::MAX;
    // SAFETY: Each read has a writable body slice and DWORD output.
    assert_eq!(
        unsafe {
            state.read_data(
                request,
                body.as_mut_ptr().cast(),
                body.len() as u32,
                &mut count,
            )
        },
        1
    );
    count
}

fn assert_retry_rejected(state: &WinHttpState, request: usize, expected: u32, stage: &str) {
    let result = send_request(state, request, "X-Attempt: forbidden\r\n");
    assert_eq!((result, state.last_error()), (0, expected), "{stage}");
}

fn retry_upgrade_after_response(read: RetryRead, secure: bool) {
    let empty = matches!(read, RetryRead::Empty204);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let state = WinHttpState::new();
    let (first_tls, second_tls) = if secure {
        let chain = TestCaAndLeaf::new("localhost", &[IpAddr::V4(Ipv4Addr::LOCALHOST)], 0x67);
        let first = LoopbackTlsServer::new(
            chain.leaf_priv,
            chain.leaf_cert.clone(),
            vec![chain.root_cert.clone()],
        );
        let second =
            LoopbackTlsServer::new(chain.leaf_priv, chain.leaf_cert, vec![chain.root_cert]);
        state.enable_loopback_tls(chain.trust_store);
        (Some(first), Some(second))
    } else {
        (None, None)
    };
    let (session, connection, request) = client_request(&state, port, secure);
    set_upgrade(&state, request);
    assert_eq!(
        add_fields(
            &state,
            request,
            "X-Persistent: stays\r\n",
            WINHTTP_ADDREQ_FLAG_ADD
        ),
        1
    );
    thread::scope(|scope| {
        let server = scope.spawn(|| {
            let mut first =
                accept_retry_connection(&listener).expect("first request did not connect");
            first.tls = first_tls;
            let head = first.read_request();
            assert!(head.starts_with("GET /test HTTP/1.1\r\n"));
            assert_eq!(header_values(&head, "X-Attempt"), ["first"]);
            assert_eq!(header_values(&head, "X-Persistent"), ["stays"]);
            assert_eq!(header_values(&head, "Sec-WebSocket-Protocol"), ["first"]);
            request_accept(&head);
            let first_key = header_values(&head, "Sec-WebSocket-Key")[0];
            // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-6.3
            match read {
                RetryRead::Empty204 => first.send(
                    b"HTTP/1.1 204 No Content\r\nX-Refusal: first\r\nConnection: close\r\n\r\n",
                ),
                RetryRead::TransferEncoding(fields) => first.send(
                    format!("HTTP/1.1 403 Forbidden\r\nX-Refusal: first\r\n{fields}\r\n3\r\nno!\r\n0\r\n\r\n")
                        .as_bytes(),
                ),
                _ => first.send(
                    b"HTTP/1.1 403 Forbidden\r\nX-Refusal: first\r\nConnection: close\r\nContent-Length: 3\r\n\r\nno!",
                ),
            }
            first.expect_eof();
            let Some(mut second) = accept_retry_connection(&listener) else {
                return false;
            };
            second.tls = second_tls;
            let head = second.read_request();
            assert!(head.starts_with("GET /test HTTP/1.1\r\n"));
            assert_eq!(header_values(&head, "X-Attempt"), ["second"]);
            assert_eq!(header_values(&head, "X-Persistent"), ["stays"]);
            assert!(header_values(&head, "X-First-Only").is_empty());
            assert_eq!(header_values(&head, "Sec-WebSocket-Protocol"), ["second"]);
            let accept = request_accept(&head);
            assert_ne!(header_values(&head, "Sec-WebSocket-Key"), [first_key]);
            let mut response = format!(
                "{}X-Retry: second\r\nSec-WebSocket-Protocol: second\r\n\r\n",
                switching_protocols(&accept)
            ).into_bytes();
            response.extend_from_slice(HI);
            second.send(&response);
            second.expect_eof();
            true
        });

        assert_eq!(
            send_request(
                &state,
                request,
                "X-Attempt: first\r\nX-First-Only: once\r\nSec-WebSocket-Protocol: first\r\n",
            ),
            1
        );
        assert_retry_rejected(
            &state,
            request,
            ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
            "before ReceiveResponse",
        );
        assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
        assert_eq!(query_status(&state, request), if empty { 204 } else { 403 });
        assert_query_header(&state, request, "X-Refusal", "first");
        let mut body = [0; 3];
        match read {
            RetryRead::UntilZero | RetryRead::TransferEncoding(_) => {
                assert_eq!(read_http_body(&state, request, &mut body), 3);
                assert_eq!(&body, b"no!");
                assert_eq!(read_http_body(&state, request, &mut body), 0);
            }
            RetryRead::Exact => {
                assert_eq!(read_http_body(&state, request, &mut body[..1]), 1);
                assert_retry_rejected(
                    &state,
                    request,
                    ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
                    "partial body",
                );
                assert_eq!(read_http_body(&state, request, &mut body[1..]), 2);
                assert_eq!(&body, b"no!");
            }
            RetryRead::Empty204 => {}
        }

        let retry = send_request(
            &state,
            request,
            "X-Attempt: second\r\nSec-WebSocket-Protocol: second\r\n",
        );
        let retry_error = state.last_error();
        if retry == 1 {
            assert_eq!(
                query_header(&state, request, WINHTTP_QUERY_STATUS_CODE, None),
                None
            );
            assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
            assert_eq!(query_status(&state, request), 101);
            assert_query_header(&state, request, "X-Retry", "second");
            assert_eq!(
                query_header(&state, request, WINHTTP_QUERY_CUSTOM, Some("X-Refusal")),
                None
            );
            let transport = state.take_upgrade(request).unwrap();
            let mut frame = [0; 4];
            read_exact(&transport, &mut frame);
            assert_eq!(frame, HI);
            assert_eq!(
                state.take_upgrade(request).err(),
                Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
            );
        }
        for handle in [request, connection, session] {
            assert_eq!(state.close_handle(handle), 1);
        }
        assert_eq!(state.open_handle_count(), 0);
        let second_seen = server.join().unwrap();
        assert_eq!(
            (retry, retry_error, second_seen),
            (1, ERROR_SUCCESS, true),
            "retry results are (SendRequest, LastError, second request seen by peer)"
        );
    });
}

#[test]
fn winhttp_aeg_f2_retries_same_request_after_draining_403() {
    retry_upgrade_after_response(RetryRead::UntilZero, false);
}

#[test]
fn winhttp_round3_f2_retries_after_chunked_refusal_with_trailing_comma() {
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.6.1.2
    retry_upgrade_after_response(
        RetryRead::TransferEncoding("Transfer-Encoding: chunked,\r\n"),
        false,
    );
}

#[test]
fn winhttp_round3_f2_retries_after_chunked_refusal_with_trailing_empty_field() {
    retry_upgrade_after_response(
        RetryRead::TransferEncoding("Transfer-Encoding: chunked\r\nTransfer-Encoding: \t\r\n"),
        false,
    );
}

#[test]
fn winhttp_aeg_f2_retries_after_exact_read_or_bodyless_204() {
    for read in [RetryRead::Exact, RetryRead::Empty204] {
        retry_upgrade_after_response(read, false);
    }
}

#[test]
fn winhttp_round4_f2_retries_same_wss_request_after_exact_403_read() {
    retry_upgrade_after_response(RetryRead::Exact, true);
}

#[test]
fn winhttp_aeg_f2_rejects_retry_while_exchange_is_active() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let state = WinHttpState::new();
    let (session, connection, request) =
        client_request(&state, listener.local_addr().unwrap().port(), false);
    set_upgrade(&state, request);
    let (observed, get_seen) = mpsc::channel();
    let (resume, wait_for_client) = mpsc::channel();
    thread::scope(|scope| {
        let listener = &listener;
        let peer = scope.spawn(move || {
            let mut io = accept_retry_connection(listener).unwrap();
            let head = io.read_request();
            assert!(head.starts_with("GET /test HTTP/1.1\r\n"));
            request_accept(&head);
            observed.send(()).unwrap();
            wait_for_client.recv_timeout(SERVER_TIMEOUT).unwrap();
            io.send(b"HTTP/1.1 204 No Content\r\n\r\n");
            io.expect_eof();
        });
        let send = scope.spawn(|| send_request(&state, request, ""));
        get_seen.recv_timeout(SERVER_TIMEOUT).unwrap();
        assert_retry_rejected(
            &state,
            request,
            ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
            "while exchanging",
        );
        resume.send(()).unwrap();
        assert_eq!(send.join().unwrap(), 1);
        assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
        assert_eq!(query_status(&state, request), 204);
        peer.join().unwrap();
    });
    assert!(matches!(listener.accept(), Err(error) if error.kind() == io::ErrorKind::WouldBlock));
    for handle in [request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
}

#[test]
fn winhttp_aeg_f2_rejects_retry_after_any_101_or_close_round5() {
    let mut traces = Vec::new();
    for valid in [true, false] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let (state, recorder) = recording_state();
        let (session, connection, request) =
            client_request(&state, listener.local_addr().unwrap().port(), false);
        set_upgrade(&state, request);
        thread::scope(|scope| {
            let peer = scope.spawn(|| {
                let mut io = accept_retry_connection(&listener).unwrap();
                let head = io.read_request();
                assert!(head.starts_with("GET /test HTTP/1.1\r\n"));
                let accept = request_accept(&head);
                let accept = if valid { &accept } else { "wrong-accept" };
                io.send(format!("{}\r\n", switching_protocols(accept)).as_bytes());
                io.expect_eof();
            });
            assert_eq!(send_request(&state, request, ""), 1);
            assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
            assert_eq!(query_status(&state, request), 101);
            assert_retry_rejected(
                &state,
                request,
                ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
                "after 101",
            );
            let upgrade = state.take_upgrade(request);
            if valid {
                let transport = upgrade.unwrap();
                assert_eq!(
                    state.take_upgrade(request).err(),
                    Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
                );
                assert_retry_rejected(
                    &state,
                    request,
                    ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
                    "after taking upgrade",
                );
                drop(transport);
            } else {
                assert_eq!(upgrade.err(), Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE));
            }
            assert_eq!(state.close_handle(request), 1);
            assert_retry_rejected(&state, request, ERROR_INVALID_HANDLE, "after close");
            peer.join().unwrap();
        });
        assert!(
            matches!(listener.accept(), Err(error) if error.kind() == io::ErrorKind::WouldBlock)
        );
        for handle in [connection, session] {
            assert_eq!(state.close_handle(handle), 1);
        }
        let expected_count = if valid { 2 } else { 1 };
        let reason = if valid {
            "request already switched protocols"
        } else {
            "upgrade rejected after 101, open a new request"
        };
        let expected = vec![
            format!("WinHttpSendRequest(0x{request:x}) -> {ERROR_WINHTTP_INCORRECT_HANDLE_STATE} ({reason})");
            expected_count
        ];
        let observed: Vec<_> = recorder
            .events()
            .into_iter()
            .filter(|event| {
                event.kind == "hle.winhttp"
                    && matches!(event.fields.get("symbol"), Some(TelemetryValue::Str(symbol)) if symbol == "WinHttpSendRequest")
                    && event.fields.get("error_code") == Some(&TelemetryValue::U64(u64::from(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)))
            })
            .map(|event| event.message)
            .collect();
        if observed != expected {
            traces.push((valid, observed, expected));
        }
    }
    assert!(
        traces.is_empty(),
        "valid 101, observed and expected traces: {traces:?}"
    );
}

#[test]
fn winhttp_aeg_f2_refused_ws_upgrade_requires_a_complete_bounded_body() {
    let peer = Peer::start(None, |mut io| {
        let head = io.read_request();
        assert!(head.starts_with("GET /test HTTP/1.1\r\n"));
        request_accept(&head);
        // Declare one byte above the 64 MiB response cap and wait for rejection.
        io.send(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 67108865\r\n\r\n");
        io.expect_eof();
    });
    let state = WinHttpState::new();
    let (session, connection, request) = client_request(&state, peer.address.port(), false);
    set_upgrade(&state, request);
    let send = send_request(&state, request, "");
    let error = state.last_error();
    assert_eq!(state.receive_response(request, ptr::null_mut()), 0);
    for handle in [request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
    peer.finish();
    assert_eq!((send, error), (0, ERROR_WINHTTP_CANNOT_CONNECT));
}

fn round1_refusal(
    secure: bool,
    reply: Vec<u8>,
    eof_after_reply: bool,
) -> Result<(u32, String, Vec<u8>), u32> {
    let end = if eof_after_reply {
        RefusalEnd::Clean
    } else {
        RefusalEnd::Open
    };
    observe_refusal(secure, reply, end)
}

#[derive(Clone, Copy)]
enum RefusalEnd {
    Open,
    Clean,
    BareFin,
    PartialTlsRecord,
}

fn observe_refusal(
    secure: bool,
    reply: Vec<u8>,
    end: RefusalEnd,
) -> Result<(u32, String, Vec<u8>), u32> {
    let state = WinHttpState::new();
    let tls = secure.then(|| {
        let (trust, server) = tls_peer();
        state.enable_loopback_tls(trust);
        server
    });
    let peer = Peer::start(tls, move |mut io| {
        let head = io.read_request();
        assert!(head.starts_with("GET /test HTTP/1.1\r\n"));
        request_accept(&head);
        io.send(&reply);
        match end {
            RefusalEnd::Clean => {
                if let Some(tls) = &mut io.tls {
                    io.socket.write_all(&tls.send_close_notify()).unwrap();
                }
            }
            RefusalEnd::PartialTlsRecord => {
                let record = io.tls.as_mut().unwrap().send_app_data(b"o!");
                io.socket.write_all(&record[..record.len() - 1]).unwrap();
            }
            _ => {}
        }
        if !matches!(end, RefusalEnd::Open) {
            io.socket.shutdown(std::net::Shutdown::Write).unwrap();
        }
        io.expect_eof();
    });
    let (session, connection, request) = client_request(&state, peer.address.port(), secure);
    set_upgrade(&state, request);
    let sent = send_request(&state, request, "");
    let send_error = state.last_error();
    let received = state.receive_response(request, ptr::null_mut());
    let result = if sent == 0 {
        assert_eq!(
            (received, state.last_error()),
            (0, ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
        );
        assert_eq!(
            query_header(&state, request, WINHTTP_QUERY_STATUS_CODE, None),
            None
        );
        Err(send_error)
    } else {
        assert_eq!(received, 1);
        let status = query_status(&state, request);
        let length = query_header(&state, request, WINHTTP_QUERY_CONTENT_LENGTH, None).unwrap();
        let mut body = [0; 3];
        let count = read_http_body(&state, request, &mut body);
        Ok((status, length, body[..count as usize].to_vec()))
    };
    assert_eq!(
        state.take_upgrade(request).err(),
        Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
    );
    for handle in [request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
    peer.finish();
    result
}

#[test]
fn winhttp_round3_f1_close_delimited_wss_refusal_requires_close_notify() {
    // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-9.8
    let complete = b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\nno!";
    let clean = observe_refusal(true, complete.to_vec(), RefusalEnd::Clean);
    let bare = observe_refusal(true, complete.to_vec(), RefusalEnd::BareFin);
    let partial = observe_refusal(
        true,
        complete[..complete.len() - 2].to_vec(),
        RefusalEnd::PartialTlsRecord,
    );
    assert_eq!(clean, Ok((403, "3".to_owned(), b"no!".to_vec())));
    assert!(
        bare.is_err() && partial.is_err(),
        "bare FIN: {bare:?}, partial record: {partial:?}"
    );
}

#[test]
fn winhttp_round3_f1_wss_self_delimited_refusal_and_upgrade_leave_peer_open() {
    assert_eq!(
        observe_refusal(
            true,
            b"HTTP/1.1 403 Forbidden\r\nContent-Length: 3\r\n\r\nno!".to_vec(),
            RefusalEnd::Open,
        ),
        Ok((403, "3".to_owned(), b"no!".to_vec())),
    );
    exchange(true, FirstFrame::Coalesced);
}

#[test]
fn winhttp_round1_f1_rejects_conflicting_content_lengths_in_either_order() {
    // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-6.3
    let mut conflicting = Vec::new();
    for secure in [false, true] {
        for (first, second) in [(3, 0), (0, 3)] {
            let reply = format!(
                "HTTP/1.1 403 Forbidden\r\nContent-Length: {first}\r\ncOnTeNt-LeNgTh: {second}\r\n\r\nno!"
            );
            conflicting.push((
                secure,
                first,
                second,
                round1_refusal(secure, reply.into_bytes(), false),
            ));
        }
    }
    assert!(
        conflicting
            .iter()
            .all(|(_, _, _, result)| *result == Err(ERROR_WINHTTP_CANNOT_CONNECT)),
        "TLS, first length, second length, and API result: {conflicting:?}"
    );
}

#[test]
fn winhttp_round1_f1_accepts_consistent_content_length_fields_and_lists() {
    let mut replies = Vec::new();
    for secure in [false, true] {
        for (fields, length) in [
            ("Content-Length: 3\r\nContent-Length: 3\r\n", "3"),
            ("Content-Length: 3, 3\r\n", "3, 3"),
        ] {
            let reply = format!("HTTP/1.1 403 Forbidden\r\n{fields}\r\nno!");
            let observed = round1_refusal(secure, reply.into_bytes(), false);
            replies.push((
                secure,
                fields,
                observed,
                Ok((403, length.to_owned(), b"no!".to_vec())),
            ));
        }
    }
    assert!(
        replies
            .iter()
            .all(|(_, _, observed, expected)| observed == expected),
        "TLS, length fields, API result, and expected result: {replies:?}"
    );
}

#[test]
fn winhttp_round1_f2_rejects_duplicate_of_nbsp_field_before_and_after_option() {
    let mut observations = Vec::new();
    for option_first in [false, true] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let state = WinHttpState::new();
        let (session, connection, request) =
            client_request(&state, listener.local_addr().unwrap().port(), false);
        if option_first {
            set_upgrade(&state, request);
        }
        assert_eq!(
            add_fields(&state, request, "X-Label: old\r\n", WINHTTP_ADDREQ_FLAG_ADD),
            1
        );
        assert_eq!(
            add_fields(
                &state,
                request,
                "X-Label: \u{00a0}\r\n",
                WINHTTP_ADDREQ_FLAG_REPLACE
            ),
            1
        );
        let before = state.request_headers(request);
        let add = add_fields(
            &state,
            request,
            "x-label: new\r\n",
            WINHTTP_ADDREQ_FLAG_ADD_IF_NEW,
        );
        let add_error = state.last_error();
        let unchanged = state.request_headers(request) == before;
        if !option_first {
            set_upgrade(&state, request);
        }
        let (send, send_error, wire) = thread::scope(|scope| {
            let peer = scope.spawn(|| {
                let mut io = accept_retry_connection(&listener)?;
                let head = io.read_request();
                let accept = request_accept(&head);
                let values = head
                    .split("\r\n")
                    .filter_map(|line| line.split_once(':'))
                    .filter(|(name, _)| name.eq_ignore_ascii_case("X-Label"))
                    .map(|(_, value)| value.as_bytes().to_vec())
                    .collect::<Vec<_>>();
                io.send(format!("{}\r\n", switching_protocols(&accept)).as_bytes());
                io.expect_eof();
                Some(values)
            });
            let send = send_request(&state, request, "");
            let send_error = state.last_error();
            if send == 1 {
                assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
                assert_eq!(query_status(&state, request), 101);
                drop(state.take_upgrade(request).unwrap());
            }
            for handle in [request, connection, session] {
                assert_eq!(state.close_handle(handle), 1);
            }
            (send, send_error, peer.join().unwrap())
        });
        observations.push((
            option_first,
            add,
            add_error,
            unchanged,
            send,
            send_error,
            wire,
        ));
    }
    let expected_wire = Some(vec![b" \xc2\xa0".to_vec()]);
    assert_eq!(
        observations,
        [false, true].map(|option_first| {
            (option_first, 0, ERROR_INVALID_PARAMETER, true, 1, ERROR_SUCCESS, expected_wire.clone())
        }),
        "option before adds, AddRequestHeaders result/error, unchanged fields, SendRequest result/error, raw field values"
    );
}

#[test]
fn winhttp_round1_f3_rejects_eof_before_response_head_terminator() {
    // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-2.1
    let incomplete: [&[u8]; 3] = [
        b"HTTP/1.1 204 No Content\r\nX-Refusal: first\r\n",
        b"HTTP/1.1 403 Forbidden\r\n",
        b"HTTP/1.1 403 Forbidden",
    ];
    let mut truncated = Vec::new();
    for secure in [false, true] {
        for reply in incomplete {
            truncated.push((secure, reply, round1_refusal(secure, reply.to_vec(), true)));
        }
        assert_eq!(
            round1_refusal(
                secure,
                b"HTTP/1.1 204 No Content\r\nX-Refusal: first\r\n\r\n".to_vec(),
                false,
            ),
            Ok((204, "0".to_owned(), Vec::new()))
        );
    }
    assert!(
        truncated
            .iter()
            .all(|(_, _, result)| *result == Err(ERROR_WINHTTP_CANNOT_CONNECT)),
        "TLS, incomplete reply, and API result: {truncated:?}"
    );
}

#[test]
fn winhttp_round1_f5_reports_original_implicit_length_after_partial_read() {
    let peer = Peer::start(None, |mut io| {
        let head = io.read_request();
        assert!(head.starts_with("GET /test HTTP/1.1\r\n"));
        assert!(header_values(&head, "Upgrade").is_empty());
        io.send(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\nno!");
        io.socket.shutdown(std::net::Shutdown::Write).unwrap();
        io.expect_eof();
    });
    let state = WinHttpState::new();
    let (session, connection, request) = client_request(&state, peer.address.port(), false);
    assert_eq!(send_request(&state, request, ""), 1);
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    let mut body = [0; 3];
    assert_eq!(read_http_body(&state, request, &mut body[..1]), 1);
    assert_eq!(query_status(&state, request), 200);
    assert_eq!(
        query_header(&state, request, WINHTTP_QUERY_CONTENT_LENGTH, None).as_deref(),
        Some("3")
    );
    assert_eq!(read_http_body(&state, request, &mut body[1..]), 2);
    assert_eq!(&body, b"no!");
    assert_eq!(read_http_body(&state, request, &mut body), 0);
    for handle in [request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
    peer.finish();
}

#[test]
fn winhttp_round2_f2_enumerates_content_lengths_to_exhaustion() {
    let mut mismatches = Vec::new();
    for (status, declared, body) in [
        ("403 Forbidden", 1, "no!"),
        ("403 Forbidden", 2, "no!"),
        ("403 Forbidden", 0, "no!"),
        ("101 Switching Protocols", 0, ""),
        ("101 Switching Protocols", 1, ""),
    ] {
        let peer = Peer::start(None, move |mut io| {
            let accept = request_accept(&io.read_request());
            let mut response = if body.is_empty() {
                switching_protocols(&accept)
            } else {
                format!("HTTP/1.1 {status}\r\n")
            };
            for _ in 0..declared {
                response.push_str(&format!("Content-Length: {}\r\n", body.len()));
            }
            response.push_str("\r\n");
            response.push_str(body);
            io.send(response.as_bytes());
            if !body.is_empty() && declared == 0 {
                io.socket.shutdown(std::net::Shutdown::Write).unwrap();
            }
            io.expect_eof();
        });
        let state = WinHttpState::new();
        let (session, connection, request) = client_request(&state, peer.address.port(), false);
        set_upgrade(&state, request);
        assert_eq!(send_request(&state, request, ""), 1);
        assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
        assert_eq!(
            query_status(&state, request),
            if body.is_empty() { 101 } else { 403 }
        );
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpqueryheaders
        // WinHTTP advances the index on each match. Treat a synthesized length as one match.
        let count = if body.is_empty() {
            declared
        } else {
            declared.max(1)
        };
        let mut index = 0u32;
        for expected_start in 0..=count + 1 {
            let start = index;
            let mut value = u32::MAX;
            let mut size = size_of_val(&value) as u32;
            // SAFETY: Each output points to a writable DWORD.
            let result = unsafe {
                state.query_headers(
                    request,
                    WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER,
                    ptr::null(),
                    (&raw mut value).cast(),
                    &mut size,
                    &mut index,
                )
            };
            let observed = (start, result, state.last_error(), index, value);
            let expected = if expected_start < count {
                (
                    expected_start,
                    1,
                    ERROR_SUCCESS,
                    expected_start + 1,
                    body.len() as u32,
                )
            } else {
                (
                    expected_start,
                    0,
                    ERROR_WINHTTP_HEADER_NOT_FOUND,
                    expected_start,
                    u32::MAX,
                )
            };
            if observed != expected {
                mismatches.push((status, declared, observed, expected));
            }
            // Keep the probe bounded even if a success returns the same index forever.
            if expected_start >= count {
                index = expected_start + 1;
            }
        }
        if !body.is_empty() {
            let mut output = [0; 3];
            assert_eq!(read_http_body(&state, request, &mut output), 3);
            assert_eq!(&output, body.as_bytes());
        }
        for handle in [request, connection, session] {
            assert_eq!(state.close_handle(handle), 1);
        }
        peer.finish();
    }
    assert!(
        mismatches.is_empty(),
        "status, declared count, observed and expected (start, result, error, next, value): {mismatches:?}"
    );
}

#[test]
fn winhttp_round3_f3_numeric_combined_length_advances_once_and_preserves_raw() {
    let peer = Peer::start(None, |mut io| {
        request_accept(&io.read_request());
        io.send(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 3, 3\r\n\r\nno!");
        io.expect_eof();
    });
    let state = WinHttpState::new();
    let (session, connection, request) = client_request(&state, peer.address.port(), false);
    set_upgrade(&state, request);
    assert_eq!(send_request(&state, request, ""), 1);
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    assert_eq!(query_status(&state, request), 403);
    let mut index = 0;
    let [first, exhausted] = [(), ()].map(|()| {
        let mut number = u32::MAX;
        let mut size = size_of_val(&number) as u32;
        // SAFETY: Each output points to a writable DWORD.
        let result = unsafe {
            state.query_headers(
                request,
                WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER,
                ptr::null(),
                (&raw mut number).cast(),
                &mut size,
                &mut index,
            )
        };
        (result, state.last_error(), index, number)
    });
    assert_eq!(
        query_header(&state, request, WINHTTP_QUERY_CONTENT_LENGTH, None).as_deref(),
        Some("3, 3")
    );
    let mut body = [0; 3];
    assert_eq!(read_http_body(&state, request, &mut body), 3);
    assert_eq!(&body, b"no!");
    for handle in [request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
    peer.finish();
    assert_eq!(first, (1, ERROR_SUCCESS, 1, 3));
    assert_eq!(exhausted, (0, ERROR_WINHTTP_HEADER_NOT_FOUND, 1, u32::MAX));
}

#[test]
fn winhttp_round3_f4_accepted_header_operations_keep_rollback_and_removal() {
    let peer = Peer::start(None, |mut io| {
        let head = io.read_request();
        let accept = request_accept(&head);
        assert_eq!(header_values(&head, "X-One"), ["fresh"]);
        assert_eq!(header_values(&head, "X-Two"), ["original"]);
        assert_eq!(header_values(&head, "X-Third"), ["after rollback"]);
        io.send(format!("{}\r\n", switching_protocols(&accept)).as_bytes());
        io.expect_eof();
    });
    let state = WinHttpState::new();
    let (session, connection, request) = client_request(&state, peer.address.port(), false);
    set_upgrade(&state, request);
    for field in ["X-One: original\r\n", "X-Two: original\r\n"] {
        assert_eq!(
            add_fields(&state, request, field, WINHTTP_ADDREQ_FLAG_ADD_IF_NEW),
            1
        );
    }
    let before = state.request_headers(request);
    assert_eq!(
        add_fields(
            &state,
            request,
            "X-Third: rolled back\r\nx-two: conflict\r\n",
            WINHTTP_ADDREQ_FLAG_ADD_IF_NEW
        ),
        0
    );
    assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
    assert_eq!(state.request_headers(request), before);
    for (fields, flags) in [
        ("x-one:\r\n", WINHTTP_ADDREQ_FLAG_REPLACE),
        (
            "X-One: fresh\r\nX-Third: after rollback\r\n",
            WINHTTP_ADDREQ_FLAG_ADD_IF_NEW,
        ),
    ] {
        assert_eq!(add_fields(&state, request, fields, flags), 1);
    }
    assert_eq!(send_request(&state, request, ""), 1);
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    drop(state.take_upgrade(request).unwrap());
    for handle in [request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
    peer.finish();
}

#[test]
fn upgrade_target_limit_preserves_exact_target_and_rejects_longer() {
    let suffix = "?room=2%23local";
    let target = format!(
        "/{}{suffix}",
        "a".repeat(MAX_WSTRING_UNITS - 1 - suffix.len())
    );
    let expected_request = format!("GET {target} HTTP/1.1\r\n");
    let peer = Peer::start(None, move |mut io| {
        let request = io.read_request();
        assert!(request.starts_with(&expected_request));
        let accept = request_accept(&request);
        io.send(format!("{}\r\n", switching_protocols(&accept)).as_bytes());
        io.expect_eof();
    });
    let state = WinHttpState::new();
    let (_, _, request) =
        client_request_to_target(&state, "127.0.0.1", peer.address.port(), false, &target);
    set_upgrade(&state, request);
    assert_eq!(send_request(&state, request, ""), 1);
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    drop(state.take_upgrade(request).unwrap());
    peer.finish();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let overlong = format!("{target}?view=grid");
    for (target, invalid_part) in [
        (overlong.as_str(), "overlong target"),
        ("/chat?room=2#local", "fragment delimiter"),
    ] {
        let (_, _, request) = client_request_to_target(
            &state,
            "127.0.0.1",
            listener.local_addr().unwrap().port(),
            false,
            target,
        );
        let denied = !try_set_upgrade(&state, request) || send_request(&state, request, "") == 0;
        assert!(
            matches!(listener.accept(), Err(error) if error.kind() == io::ErrorKind::WouldBlock),
            "{invalid_part} reached the network"
        );
        assert!(denied, "{invalid_part} was accepted");
    }
}

#[test]
fn upgrade_content_length_queries_distinguish_absent_and_explicit() {
    for content_length in [Some("0"), None] {
        let peer = Peer::start(None, move |mut io| {
            let accept = request_accept(&io.read_request());
            let mut response = switching_protocols(&accept);
            if let Some(value) = content_length {
                response.push_str(&format!("Content-Length: {value}\r\n"));
            }
            response.push_str("\r\n");
            io.send(response.as_bytes());
            io.expect_eof();
        });
        let state = WinHttpState::new();
        let (_, _, request) = client_request(&state, peer.address.port(), false);
        set_upgrade(&state, request);
        assert_eq!(send_request(&state, request, ""), 1);
        assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
        assert_eq!(query_status(&state, request), 101);
        assert_eq!(
            query_header(
                &state,
                request,
                WINHTTP_QUERY_CUSTOM,
                Some("Content-Length")
            )
            .as_deref(),
            content_length
        );
        assert_eq!(
            query_header(&state, request, WINHTTP_QUERY_CONTENT_LENGTH, None).as_deref(),
            content_length
        );
        assert_eq!(
            state.take_upgrade(request).is_ok(),
            content_length.is_none()
        );
        assert_eq!(state.close_handle(request), 1);
        peer.finish();
    }
}

fn recording_state() -> (WinHttpState, Arc<FlightRecorder>) {
    let state = WinHttpState::new();
    let recorder = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
        "winhttp-upgrade-recorder-test",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    )));
    state.attach_recorder(Arc::clone(&recorder));
    (state, recorder)
}

#[test]
fn winhttp_round5_f3_header_failure_traces_identify_request_and_modifier() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (state, recorder) = recording_state();
    let (first_session, first_connection, first) = client_request(&state, port, false);
    let (second_session, second_connection, second) = client_request(&state, port, false);
    assert_ne!(first, second);
    let name = "X-Round5-Private";
    let value = "synthetic-r5-private-value";
    let oversized_name = "X-Round5-Private-Oversize";
    assert_eq!(
        add_fields(
            &state,
            first,
            &format!("{name}: original\r\n"),
            WINHTTP_ADDREQ_FLAG_ADD
        ),
        1
    );
    let duplicate = WINHTTP_ADDREQ_FLAG_ADD_IF_NEW;
    let oversized = WINHTTP_ADDREQ_FLAG_ADD_IF_NEW | WINHTTP_ADDREQ_FLAG_ADD;
    assert_eq!(
        add_fields(&state, first, &format!("{name}: {value}\r\n"), duplicate),
        0
    );
    assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
    let padding = "q".repeat(MAX_WSTRING_UNITS);
    assert_eq!(
        add_fields(
            &state,
            second,
            &format!("{oversized_name}: {value}{padding}\r\n"),
            oversized
        ),
        0
    );
    assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
    for handle in [
        first,
        second,
        first_connection,
        second_connection,
        first_session,
        second_session,
    ] {
        assert_eq!(state.close_handle(handle), 1);
    }

    let events = recorder.events();
    for event in &events {
        let line = event.to_json_line();
        for marker in [name, value, oversized_name] {
            assert!(!line.contains(marker), "recorder exposed a private input");
        }
    }
    let messages: Vec<_> = events
        .iter()
        .filter(|event| {
            event.kind == "hle.winhttp"
                && matches!(event.fields.get("symbol"), Some(TelemetryValue::Str(symbol)) if symbol == "WinHttpAddRequestHeaders")
                && event.fields.get("error_code") == Some(&TelemetryValue::U64(u64::from(ERROR_INVALID_PARAMETER)))
        })
        .map(|event| event.message.as_str())
        .collect();
    assert_eq!(
        messages,
        [
            (first, duplicate, "request header already exists"),
            (second, oversized, "incomplete request headers"),
        ]
        .map(|(request, modifier, reason)| format!(
            "WinHttpAddRequestHeaders(0x{request:x}, mod=0x{modifier:x}) -> {ERROR_INVALID_PARAMETER} ({reason})"
        )),
    );
}

#[test]
fn winhttp_round2_f3_reports_distinct_private_retry_reasons() {
    const REQUEST_MARKER: &str = "synthetic-r2-private-request";
    const RESPONSE_MARKER: &str = "synthetic-r2-private-response";
    let (state, recorder) = recording_state();
    let (seen, first_get) = mpsc::channel();
    let (release, reply_allowed) = mpsc::channel();
    let refused = Peer::start(None, move |mut io| {
        let head = io.read_request();
        request_accept(&head);
        assert_eq!(header_values(&head, "X-Private"), [REQUEST_MARKER]);
        seen.send(()).unwrap();
        reply_allowed.recv_timeout(SERVER_TIMEOUT).unwrap();
        io.send(
            format!("HTTP/1.1 403 {RESPONSE_MARKER}\r\nContent-Length: 3\r\n\r\nno!").as_bytes(),
        );
        io.expect_eof();
    });
    let (session, connection, request) = client_request(&state, refused.address.port(), false);
    set_upgrade(&state, request);
    let incorrect_state = ERROR_WINHTTP_INCORRECT_HANDLE_STATE;
    thread::scope(|scope| {
        let send = scope
            .spawn(|| send_request(&state, request, &format!("X-Private: {REQUEST_MARKER}\r\n")));
        first_get.recv_timeout(SERVER_TIMEOUT).unwrap();
        assert_retry_rejected(&state, request, incorrect_state, "active exchange");
        release.send(()).unwrap();
        assert_eq!(send.join().unwrap(), 1);
    });
    assert_retry_rejected(&state, request, incorrect_state, "awaiting response");
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    assert_eq!(query_status(&state, request), 403);
    assert_eq!(read_http_body(&state, request, &mut [0]), 1);
    assert_retry_rejected(&state, request, incorrect_state, "unread body");
    for handle in [request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
    refused.finish();

    let switched = Peer::start(None, |mut io| {
        let accept = request_accept(&io.read_request());
        io.send(format!("{}\r\n", switching_protocols(&accept)).as_bytes());
        io.expect_eof();
    });
    let (session, connection, switched_request) =
        client_request(&state, switched.address.port(), false);
    set_upgrade(&state, switched_request);
    assert_eq!(send_request(&state, switched_request, ""), 1);
    assert_eq!(state.receive_response(switched_request, ptr::null_mut()), 1);
    assert_eq!(query_status(&state, switched_request), 101);
    assert_retry_rejected(&state, switched_request, incorrect_state, "after 101");
    drop(state.take_upgrade(switched_request).unwrap());
    for handle in [switched_request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
    switched.finish();

    let events = recorder.events();
    for event in &events {
        let line = event.to_json_line();
        for marker in [REQUEST_MARKER, RESPONSE_MARKER, "X-Attempt"] {
            assert!(!line.contains(marker), "recorder exposed {marker}");
        }
    }
    let messages: Vec<_> = events
        .iter()
        .filter(|event| {
            event.kind == "hle.winhttp"
                && matches!(event.fields.get("symbol"), Some(TelemetryValue::Str(symbol)) if symbol == "WinHttpSendRequest")
                && event.fields.get("error_code") == Some(&TelemetryValue::U64(u64::from(incorrect_state)))
        })
        .map(|event| event.message.as_str())
        .collect();
    assert_eq!(
        messages,
        [
            (request, "request exchange in progress"),
            (request, "receive response before retrying"),
            (request, "read remaining response body before retrying"),
            (switched_request, "request already switched protocols"),
        ]
        .map(|(handle, detail)| format!(
            "WinHttpSendRequest(0x{handle:x}) -> {incorrect_state} ({detail})"
        ))
    );
}

#[test]
fn upgrade_recorder_distinguishes_rejections_from_consumed_upgrade() {
    const PRIVATE_REQUEST: &str = "synthetic-request-value";
    const PRIVATE_RESPONSE: &str = "synthetic-response-value";
    for (wire_header, expected) in [
        ("", None),
        (
            "Transfer-Encoding: chunked\r\n",
            Some("upgrade rejected: forbidden framing"),
        ),
        (
            "Sec-WebSocket-Accept: synthetic-response-value\r\n",
            Some("upgrade rejected: invalid handshake"),
        ),
    ] {
        let peer = Peer::start(None, move |mut io| {
            let request = io.read_request();
            let accept = request_accept(&request);
            let mut response = switching_protocols(&accept);
            response.push_str(wire_header);
            response.push_str(&format!("X-Probe: {PRIVATE_RESPONSE}\r\n\r\n"));
            io.send(response.as_bytes());
            io.expect_eof();
        });
        let (state, recorder) = recording_state();
        let (_, _, request) = client_request(&state, peer.address.port(), false);
        set_upgrade(&state, request);
        assert_eq!(
            send_request(&state, request, &format!("X-Probe: {PRIVATE_REQUEST}\r\n")),
            1
        );
        assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
        assert_eq!(query_status(&state, request), 101);
        assert_eq!(state.take_upgrade(request).is_ok(), expected.is_none());
        assert_eq!(
            state.take_upgrade(request).err(),
            Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
        );
        assert_eq!(state.close_handle(request), 1);
        peer.finish();

        let events = recorder.events();
        let rejected = events.iter().find(|event| {
            event.kind == "hle.winhttp" && event.message.contains("upgrade rejected:")
        });
        assert_eq!(
            rejected.and_then(|event| event
                .message
                .split_once("upgrade rejected: ")
                .map(|(_, reason)| reason)),
            expected.and_then(|detail| detail.strip_prefix("upgrade rejected: ")),
        );
        assert!(events.iter().any(|event| event.kind == "hle.winhttp"));
        for event in events {
            let line = event.to_json_line();
            assert!(!line.contains(PRIVATE_REQUEST));
            assert!(!line.contains(PRIVATE_RESPONSE));
        }
    }
}

#[test]
fn upgrade_recorder_keeps_numeric_header_queries_private() {
    const PRIVATE_CUSTOM: &str = "synthetic-custom-number-failure-aaf631";
    const PRIVATE_RAW: &str = "synthetic-raw-head-value-864dea";
    const PRIVATE_NUMBER: u32 = 3_927_635_401;
    const PRIVATE_MISSING_NAME: &str = "X-Unlisted-Synthetic-Name-28ff95";
    let peer = Peer::start(None, move |mut io| {
        let accept = request_accept(&io.read_request());
        let mut response = switching_protocols(&accept);
        response.push_str(&format!(
            "X-Text: {PRIVATE_CUSTOM}\r\nX-Raw: {PRIVATE_RAW}\r\nX-Number: {PRIVATE_NUMBER}\r\n\r\n"
        ));
        io.send(response.as_bytes());
        io.expect_eof();
    });
    let (state, recorder) = recording_state();
    let (session, connection, request) = client_request(&state, peer.address.port(), false);
    set_upgrade(&state, request);
    assert_eq!(send_request(&state, request, ""), 1);
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    assert_eq!(query_status(&state, request), 101);

    for (query, header, error, expected) in [
        (
            WINHTTP_QUERY_CUSTOM,
            Some("X-Text"),
            ERROR_INVALID_PARAMETER,
            None,
        ),
        (
            WINHTTP_QUERY_RAW_HEADERS,
            None,
            ERROR_INVALID_PARAMETER,
            None,
        ),
        (
            WINHTTP_QUERY_RAW_HEADERS_CRLF,
            None,
            ERROR_INVALID_PARAMETER,
            None,
        ),
        (
            WINHTTP_QUERY_CUSTOM,
            Some("X-Number"),
            ERROR_SUCCESS,
            Some(PRIVATE_NUMBER),
        ),
        (
            WINHTTP_QUERY_CUSTOM,
            Some(PRIVATE_MISSING_NAME),
            ERROR_WINHTTP_HEADER_NOT_FOUND,
            None,
        ),
    ] {
        let header = header.map(wide);
        let name = header.as_ref().map_or(ptr::null(), |name| name.as_ptr());
        let mut output = [0xA5A5_A5A5u32; 2];
        let mut length = size_of_val(&output) as u32;
        let mut index = 0u32;
        // SAFETY: The optional name is NUL-terminated and the writable outputs match their sizes.
        let result = unsafe {
            state.query_headers(
                request,
                query | WINHTTP_QUERY_FLAG_NUMBER,
                name,
                output.as_mut_ptr().cast(),
                &mut length,
                &mut index,
            )
        };
        assert_eq!(result, i32::from(expected.is_some()), "query {query}");
        assert_eq!(state.last_error(), error, "query {query}");
        assert_eq!(output, [expected.unwrap_or(0xA5A5_A5A5), 0xA5A5_A5A5]);
        assert_eq!(length, if expected.is_some() { 4 } else { 8 });
        assert_eq!(index, u32::from(expected.is_some()));
    }
    for handle in [request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
    peer.finish();
    assert_eq!(state.open_handle_count(), 0);

    let markers = [
        PRIVATE_CUSTOM,
        PRIVATE_RAW,
        &PRIVATE_NUMBER.to_string(),
        PRIVATE_MISSING_NAME,
    ];
    let events = recorder.events();
    let queries: Vec<_> = events
        .iter()
        .filter(|event| {
            event.kind == "hle.winhttp"
                && matches!(event.fields.get("symbol"),
            Some(TelemetryValue::Str(symbol)) if symbol == "WinHttpQueryHeaders")
        })
        .collect();
    let expected = [
        (WINHTTP_QUERY_STATUS_CODE, ERROR_SUCCESS),
        (WINHTTP_QUERY_CUSTOM, ERROR_INVALID_PARAMETER),
        (WINHTTP_QUERY_RAW_HEADERS, ERROR_INVALID_PARAMETER),
        (WINHTTP_QUERY_RAW_HEADERS_CRLF, ERROR_INVALID_PARAMETER),
        (WINHTTP_QUERY_CUSTOM, ERROR_SUCCESS),
        (WINHTTP_QUERY_CUSTOM, ERROR_WINHTTP_HEADER_NOT_FOUND),
    ];
    assert_eq!(queries.len(), expected.len());
    for (event, (query, error)) in queries.into_iter().zip(expected) {
        assert_eq!(
            event.fields.get("error_code"),
            Some(&TelemetryValue::U64(u64::from(error)))
        );
        let outcome = if error == ERROR_SUCCESS {
            "TRUE".to_owned()
        } else {
            error.to_string()
        };
        assert_eq!(
            event.message,
            format!("WinHttpQueryHeaders(0x{request:x}, id={query}) -> {outcome}")
        );
    }
    let leaks: Vec<_> = events
        .iter()
        .map(|event| event.to_json_line())
        .filter(|event| markers.iter().any(|marker| event.contains(*marker)))
        .collect();
    assert!(
        leaks.is_empty(),
        "synthetic header data in serialized events: {leaks:#?}"
    );
}

#[test]
fn winhttp_upgrade_response_timeout_differs_from_ordinary_http() {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/winhttp/error-messages
    for (upgrade, expected_error) in [(false, ERROR_WINHTTP_CANNOT_CONNECT), (true, 12002)] {
        let (got_request, request_seen) = mpsc::channel();
        let (release, timeout_finished) = mpsc::channel();
        let peer = Peer::start(None, move |mut io| {
            let request = io.read_request();
            assert!(request.starts_with("GET /test HTTP/1.1\r\n"));
            assert_eq!(
                header_values(&request, "Upgrade"),
                if upgrade { vec!["websocket"] } else { vec![] }
            );
            got_request.send(()).unwrap();
            // The caller must time out while the peer is still withholding its response.
            timeout_finished.recv_timeout(SERVER_TIMEOUT).unwrap();
            io.expect_eof();
        });

        let state = WinHttpState::new();
        let (session, connection, request) = client_request(&state, peer.address.port(), false);
        assert_eq!(
            state.set_timeouts(
                request,
                CLIENT_TIMEOUT_MS,
                CLIENT_TIMEOUT_MS,
                CLIENT_TIMEOUT_MS,
                200
            ),
            1
        );
        if upgrade {
            set_upgrade(&state, request);
        }
        let (completed, outcome) = mpsc::channel();
        let (result, error) = thread::scope(|scope| {
            let state = &state;
            scope.spawn(move || {
                let sent = send_request(state, request, "");
                completed.send((sent, state.last_error())).unwrap();
            });
            request_seen.recv_timeout(SERVER_TIMEOUT).unwrap();
            let final_status = outcome.recv_timeout(SERVER_TIMEOUT).unwrap();
            release.send(()).unwrap();
            final_status
        });
        assert_eq!(
            state.take_upgrade(request).err(),
            Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
        );
        for handle in [request, connection, session] {
            assert_eq!(state.close_handle(handle), 1);
        }
        peer.finish();
        assert_eq!(state.open_handle_count(), 0);
        assert_eq!((result, error), (0, expected_error), "upgrade={upgrade}");
    }
}

#[derive(Clone, Copy, Debug)]
enum CancelUpgrade {
    Close,
    Reset,
    Detach,
}

#[test]
fn winhttp_upgrade_close_cancels_unbounded_send() {
    assert_unbounded_upgrade_send_is_cancelled(CancelUpgrade::Close);
}

#[test]
fn winhttp_upgrade_reset_cancels_unbounded_send() {
    assert_unbounded_upgrade_send_is_cancelled(CancelUpgrade::Reset);
}

#[test]
fn winhttp_upgrade_detach_cancels_unbounded_send() {
    assert_unbounded_upgrade_send_is_cancelled(CancelUpgrade::Detach);
}

fn assert_unbounded_upgrade_send_is_cancelled(action: CancelUpgrade) {
    let mut missing_eof = Vec::new();
    for (secure, timeout) in [(false, 0), (false, -1), (true, 0), (true, -1)] {
        let (ready, request_seen) = mpsc::channel();
        let (cancelled, observe_eof) = mpsc::channel();
        let (peer_result, eof) = mpsc::channel();
        let peer = Peer::start(None, move |mut io| {
            if secure {
                // Spec: https://www.rfc-editor.org/rfc/rfc8446.html#section-5.1
                let mut header = [0; 5];
                io.socket.read_exact(&mut header).unwrap();
                assert_eq!(header[0], 0x16);
                let length = usize::from(u16::from_be_bytes([header[3], header[4]]));
                assert!((1..=16_384).contains(&length));
                let mut hello = vec![0; length];
                io.socket.read_exact(&mut hello).unwrap();
                assert_eq!(hello[0], 1); // ClientHello
            } else {
                request_accept(&io.read_request());
            }
            ready.send(()).unwrap();
            observe_eof.recv_timeout(SERVER_TIMEOUT).unwrap();
            io.socket
                .set_read_timeout(Some(Duration::from_millis(500)))
                .unwrap();
            let closed = match io.socket.read(&mut [0]) {
                Ok(0) => true,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    // Release the blocked client even when cancellation is broken.
                    io.socket.shutdown(std::net::Shutdown::Both).unwrap();
                    false
                }
                result => panic!("expected client EOF, got {result:?}"),
            };
            peer_result.send(closed).unwrap();
        });
        let state = WinHttpState::new();
        if secure {
            state.enable_loopback_tls(tls_peer().0);
        }
        let (session, connection, request) = client_request(&state, peer.address.port(), secure);
        set_upgrade(&state, request);
        assert_eq!(
            state.set_timeouts(
                request,
                CLIENT_TIMEOUT_MS,
                CLIENT_TIMEOUT_MS,
                CLIENT_TIMEOUT_MS,
                timeout,
            ),
            1
        );
        let (completed, outcome) = mpsc::channel();
        thread::scope(|scope| {
            let state = &state;
            scope.spawn(move || {
                completed.send(send_request(state, request, "")).unwrap();
            });
            request_seen.recv_timeout(SERVER_TIMEOUT).unwrap();
            match action {
                CancelUpgrade::Close => assert_eq!(state.close_handle(request), 1),
                CancelUpgrade::Reset => state.reset(),
                CancelUpgrade::Detach => state.detach_runtime_hooks(),
            };
            cancelled.send(()).unwrap();
            if !eof.recv_timeout(SERVER_TIMEOUT).unwrap() {
                missing_eof.push((secure, timeout));
            }
            assert_eq!(outcome.recv_timeout(SERVER_TIMEOUT).unwrap(), 0);
        });
        assert_eq!(
            state.take_upgrade(request).err(),
            Some(ERROR_INVALID_HANDLE)
        );
        if matches!(action, CancelUpgrade::Close) {
            assert_eq!(state.close_handle(connection), 1);
            assert_eq!(state.close_handle(session), 1);
        }
        assert_eq!(state.open_handle_count(), 0);
        peer.finish();
    }
    assert!(
        missing_eof.is_empty(),
        "{action:?} needed peer rescue for {missing_eof:?}"
    );
}

#[test]
fn winhttp_upgrade_close_and_reset_cancel_before_socket_registration() {
    for action in [CancelUpgrade::Close, CancelUpgrade::Reset] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let state = WinHttpState::new();
        state.enable_loopback_tls(tls_peer().0);
        let (session, connection, request) =
            client_request(&state, listener.local_addr().unwrap().port(), true);
        set_upgrade(&state, request);
        thread::scope(|scope| {
            // Gate the TLS trust lookup after SendRequest leaves the handle table.
            let trust = state.loopback_tls_policy.write().unwrap();
            let sender = scope.spawn(|| send_request(&state, request, ""));
            let deadline = Instant::now() + SERVER_TIMEOUT;
            loop {
                let table = state.handles.lock().unwrap();
                if matches!(
                    table.entries.get(&request),
                    Some(HandleEntry::Request(req)) if matches!(req.state, RequestState::Exchanging(_))
                ) {
                    break;
                }
                drop(table);
                assert!(Instant::now() < deadline, "sender did not enter Exchanging");
                thread::yield_now();
            }
            match action {
                CancelUpgrade::Close => assert_eq!(state.close_handle(request), 1),
                CancelUpgrade::Reset => state.reset(),
                CancelUpgrade::Detach => unreachable!(),
            }
            drop(trust);
            assert_eq!(sender.join().unwrap(), 0);
        });
        assert!(
            matches!(listener.accept(), Err(error) if error.kind() == io::ErrorKind::WouldBlock),
            "cancelled request opened a socket after {action:?}"
        );
        assert_eq!(
            state.take_upgrade(request).err(),
            Some(ERROR_INVALID_HANDLE)
        );
        if matches!(action, CancelUpgrade::Close) {
            assert_eq!(state.close_handle(connection), 1);
            assert_eq!(state.close_handle(session), 1);
        }
        assert_eq!(state.open_handle_count(), 0);
    }
}

#[test]
fn upgrade_recorder_omits_request_target_agent_and_fields() {
    const PATH: &str = "/socket-synthetic-94936";
    const TICKET: &str = "synthetic-ticket-bad807";
    const AGENT: &str = "synthetic-agent-e80741";
    const FIELD: &str = "synthetic-request-field-8bc068";
    const RESPONSE: &str = "synthetic-response-field-3a1977";

    for accepted in [true, false] {
        let peer = Peer::start(None, move |mut io| {
            let request = io.read_request();
            assert!(request.starts_with(&format!("GET {PATH}?ticket={TICKET} HTTP/1.1\r\n")));
            assert_eq!(header_values(&request, "User-Agent"), [AGENT]);
            assert_eq!(header_values(&request, "X-Request"), [FIELD]);
            let mut accept = request_accept(&request);
            if !accepted {
                accept.push_str("bad");
            }
            io.send(
                format!(
                    "{}X-Probe: {RESPONSE}\r\n\r\n",
                    switching_protocols(&accept)
                )
                .as_bytes(),
            );
            io.expect_eof();
        });
        let (state, recorder) = recording_state();
        let agent = wide(AGENT);
        let host = wide("127.0.0.1");
        let target = wide(&format!("{PATH}?ticket={TICKET}"));
        // SAFETY: The supplied UTF-16 strings are NUL-terminated. Other pointers are optional.
        let (session, connection, request) = unsafe {
            let session = state.open(
                agent.as_ptr(),
                WINHTTP_ACCESS_TYPE_NO_PROXY,
                ptr::null(),
                ptr::null(),
                0,
            );
            let connection = state.connect(session, host.as_ptr(), peer.address.port(), 0);
            let request = state.open_request(
                connection,
                ptr::null(),
                target.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
            );
            (session, connection, request)
        };
        assert_ne!(request, 0);
        assert_eq!(state.session_user_agent(session).as_deref(), Some(AGENT));
        assert_eq!(
            state.set_timeouts(
                request,
                CLIENT_TIMEOUT_MS,
                CLIENT_TIMEOUT_MS,
                CLIENT_TIMEOUT_MS,
                CLIENT_TIMEOUT_MS
            ),
            1
        );
        set_upgrade(&state, request);
        assert_eq!(
            send_request(&state, request, &format!("X-Request: {FIELD}\r\n")),
            1
        );
        assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
        assert_eq!(query_status(&state, request), 101);
        assert_query_header(&state, request, "X-Probe", RESPONSE);
        assert_eq!(state.take_upgrade(request).is_ok(), accepted);
        for handle in [request, connection, session] {
            assert_eq!(state.close_handle(handle), 1);
        }
        assert_eq!(state.open_handle_count(), 0);
        peer.finish();

        let events = recorder.events();
        for (symbol, handle) in [
            ("WinHttpOpen", session),
            ("WinHttpConnect", connection),
            ("WinHttpOpenRequest", request),
        ] {
            assert!(
                events.iter().any(|event| {
                    event.kind == "hle.winhttp"
                        && event.fields.get("symbol")
                            == Some(&TelemetryValue::Str(symbol.to_owned()))
                        && event.fields.get("error_code") == Some(&TelemetryValue::U64(0))
                        && event.message.ends_with(&format!("-> 0x{handle:x}"))
                }),
                "missing success event for {symbol}"
            );
        }
        assert_eq!(
            events
                .iter()
                .any(|event| event.message.contains("upgrade rejected:")),
            !accepted
        );
        let lines: Vec<_> = events.iter().map(|event| event.to_json_line()).collect();
        let exposed: Vec<_> = [PATH, TICKET, AGENT, FIELD, RESPONSE]
            .into_iter()
            .filter(|marker| lines.iter().any(|line| line.contains(marker)))
            .collect();
        assert!(
            exposed.is_empty(),
            "accepted={accepted}, markers in serialized events: {exposed:?}"
        );
    }
}

#[test]
fn upgrade_refusal_preserves_body_with_opaque_chunk_metadata() {
    for chunk_size in [b"3".as_slice(), b"3;note=\"Andr\xe9\""] {
        let peer = Peer::start(None, move |mut io| {
            request_accept(&io.read_request());
            io.send(
                &[
                    b"HTTP/1.1 403 Forbidden\r\nTransfer-Encoding: chunked\r\nTrailer: X-Name\r\n\r\n".as_slice(),
                    chunk_size,
                    b"\r\nhey\r\n0\r\nX-Name: Andr\xe9\r\n\r\n",
                ]
                .concat(),
            );
            io.expect_eof();
        });
        let state = WinHttpState::new();
        let (_, _, request) = client_request(&state, peer.address.port(), false);
        set_upgrade(&state, request);
        assert_eq!(send_request(&state, request, ""), 1);
        assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
        assert_eq!(query_status(&state, request), 403);
        assert_eq!(
            query_header(&state, request, WINHTTP_QUERY_CUSTOM, Some("X-Name")),
            None
        );
        let mut bytes = 0;
        let mut body = [0; 3];
        // SAFETY: The body and byte count point to writable buffers of the stated sizes.
        assert_eq!(
            unsafe { state.read_data(request, body.as_mut_ptr().cast(), 3, &mut bytes) },
            1
        );
        assert_eq!(bytes, 3);
        assert_eq!(&body, b"hey");
        assert_eq!(
            state.take_upgrade(request).err(),
            Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
        );
        peer.finish();
    }
}

#[test]
fn upgrade_recorder_reports_option_and_receive_states() {
    const PRIVATE_RESPONSE: &str = "synthetic-r7-private-response";
    const PRIVATE_MISSING: &str = "X-Round7-Private-Missing";
    let (got_request, request_seen) = mpsc::channel();
    let (release, response_allowed) = mpsc::channel();
    let peer = Peer::start(None, move |mut io| {
        let accept = request_accept(&io.read_request());
        got_request.send(()).unwrap();
        response_allowed.recv_timeout(SERVER_TIMEOUT).unwrap();
        io.send(
            format!(
                "{}X-Trace: {PRIVATE_RESPONSE}\r\n\r\n",
                switching_protocols(&accept)
            )
            .as_bytes(),
        );
        io.expect_eof();
    });
    let (state, recorder) = recording_state();
    let (session, connection, request) = client_request(&state, peer.address.port(), false);
    set_upgrade(&state, request);
    assert_eq!(state.last_error(), ERROR_SUCCESS);
    assert_eq!(state.receive_response(request, ptr::null_mut()), 0);
    assert_eq!(state.last_error(), ERROR_WINHTTP_INCORRECT_HANDLE_STATE);
    thread::scope(|scope| {
        let sender = scope.spawn(|| send_request(&state, request, ""));
        request_seen.recv_timeout(SERVER_TIMEOUT).unwrap();
        assert_eq!(
            query_header(&state, request, WINHTTP_QUERY_STATUS_CODE, None),
            None
        );
        let receive = state.receive_response(request, ptr::null_mut());
        let error = state.last_error();
        release.send(()).unwrap();
        assert_eq!((receive, error), (0, ERROR_WINHTTP_INCORRECT_HANDLE_STATE));
        assert_eq!(sender.join().unwrap(), 1);
    });
    assert_eq!(
        query_header(&state, request, WINHTTP_QUERY_STATUS_CODE, None),
        None
    );
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    assert_eq!(
        query_header(&state, request, WINHTTP_QUERY_CUSTOM, Some(PRIVATE_MISSING)),
        None
    );
    assert_eq!(state.receive_response(request, ptr::null_mut()), 0);
    assert_eq!(state.last_error(), ERROR_WINHTTP_INCORRECT_HANDLE_STATE);
    for handle in [request, connection, session] {
        assert_eq!(state.close_handle(handle), 1);
    }
    peer.finish();

    let events = recorder.events();
    let details: Vec<_> = events
        .iter()
        .filter(|event| {
            event.kind == "hle.winhttp"
                && matches!(
                    event.fields.get("symbol"),
                    Some(TelemetryValue::Str(symbol))
                        if matches!(symbol.as_str(), "WinHttpSetOption" | "WinHttpReceiveResponse")
                )
        })
        .map(|event| event.message.as_str())
        .collect();
    let option = format!("WinHttpSetOption(0x{request:x}, opt=114) -> TRUE");
    let receive = format!("WinHttpReceiveResponse(0x{request:x})");
    let incorrect_state = ERROR_WINHTTP_INCORRECT_HANDLE_STATE;
    assert_eq!(
        details,
        [
            option,
            format!("{receive} -> {incorrect_state} (request is not sent)"),
            format!("{receive} -> {incorrect_state} (request exchange in progress)"),
            format!("{receive} -> TRUE"),
            format!("{receive} -> {incorrect_state} (response already received)"),
        ]
    );
    let queries: Vec<_> = events
        .iter()
        .filter(|event| matches!(event.fields.get("symbol"), Some(TelemetryValue::Str(symbol)) if symbol == "WinHttpQueryHeaders"))
        .map(|event| event.message.as_str())
        .collect();
    for event in &events {
        let line = event.to_json_line();
        assert!(
            !line.contains(PRIVATE_RESPONSE) && !line.contains(PRIVATE_MISSING),
            "recorder exposed a guest field"
        );
    }
    let status = format!("WinHttpQueryHeaders(0x{request:x}, id={WINHTTP_QUERY_STATUS_CODE}) -> {ERROR_WINHTTP_HEADER_NOT_FOUND}");
    assert_eq!(
        queries,
        [
            format!("{status} (request exchange in progress)"),
            format!("{status} (call ReceiveResponse before querying headers)"),
            format!("WinHttpQueryHeaders(0x{request:x}, id={WINHTTP_QUERY_CUSTOM}) -> {ERROR_WINHTTP_HEADER_NOT_FOUND}"),
        ]
    );
}

fn bodyless_upgrade_refusal(wire: &'static [u8], status: u32, length: Option<&str>) {
    // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-6.3
    let peer = Peer::start(None, move |mut io| {
        request_accept(&io.read_request());
        io.send(wire);
        io.expect_eof();
    });
    let state = WinHttpState::new();
    let (_, _, request) = client_request(&state, peer.address.port(), false);
    set_upgrade(&state, request);
    assert_eq!(send_request(&state, request, ""), 1);
    assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
    assert_eq!(query_status(&state, request), status);
    if let Some(length) = length {
        assert_query_header(&state, request, "Content-Length", length);
    }
    let mut available = u32::MAX;
    // SAFETY: The output is a writable u32.
    assert_eq!(
        unsafe { state.query_data_available(request, &mut available) },
        1
    );
    assert_eq!(available, 0);
    assert_eq!(
        state.take_upgrade(request).err(),
        Some(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
    );
    peer.finish();
}

#[test]
fn upgrade_refusal_204_finishes_with_peer_open() {
    bodyless_upgrade_refusal(b"HTTP/1.1 204 No Content\r\n\r\n", 204, None);
}

#[test]
fn upgrade_refusal_304_retains_length_metadata_with_no_body() {
    bodyless_upgrade_refusal(
        b"HTTP/1.1 304 Not Modified\r\nContent-Length: 42\r\n\r\n",
        304,
        Some("42"),
    );
}

fn send_with_host(state: &WinHttpState, request: usize, host: &str, via_add: bool) -> i32 {
    let field = format!("hOSt: {host}\r\n");
    if via_add {
        let added = wide(&field);
        // SAFETY: The header is a readable, NUL-terminated UTF-16 string.
        if unsafe {
            state.add_request_headers(request, added.as_ptr(), u32::MAX, WINHTTP_ADDREQ_FLAG_ADD)
        } == 0
        {
            return 0;
        }
        send_request(state, request, "")
    } else {
        send_request(state, request, &field)
    }
}

#[test]
fn upgrade_host_override_validates_authority_before_connecting() {
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-7.2
    for (host, via_add) in [("[::1]:8080", true), ("service.invalid:8080", false)] {
        let peer = Peer::start(None, move |mut io| {
            let request = io.read_request();
            assert_eq!(header_values(&request, "Host"), [host]);
            let accept = request_accept(&request);
            io.send(format!("{}\r\n", switching_protocols(&accept)).as_bytes());
            io.expect_eof();
        });
        let state = WinHttpState::new();
        let (_, _, request) = client_request(&state, peer.address.port(), false);
        set_upgrade(&state, request);
        assert_eq!(send_with_host(&state, request, host, via_add), 1);
        assert_eq!(state.receive_response(request, ptr::null_mut()), 1);
        drop(state.take_upgrade(request).unwrap());
        peer.finish();
    }

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let state = WinHttpState::new();
    for host in ["service.invalid/path", "service.invalid:abc"] {
        for via_add in [true, false] {
            let (_, _, request) =
                client_request(&state, listener.local_addr().unwrap().port(), false);
            set_upgrade(&state, request);
            let result = send_with_host(&state, request, host, via_add);
            assert!(
                matches!(listener.accept(), Err(error) if error.kind() == io::ErrorKind::WouldBlock),
                "malformed Host reached the socket: {host}, via AddRequestHeaders={via_add}"
            );
            assert_eq!(result, 0);
        }
    }
}
