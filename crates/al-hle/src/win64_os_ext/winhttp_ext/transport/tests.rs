use super::*;
use crate::tls13::test_support::{LoopbackTlsServer, TestCaAndLeaf};

const UPGRADE_HEAD: &[u8] = b"HTTP/1.1 101 Switching Protocols\r\n\
    Connection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n";
const FIRST_FRAME: &[u8] = b"\x81\x02Hi";

#[test]
fn winhttp_upgrade_head_at_each_http_split() {
    let wire = [UPGRADE_HEAD, FIRST_FRAME].concat();
    for split in 1..=wire.len() {
        // Chain returns the first slice on the first read, even when the buffer is larger.
        let mut reader = BufReader::new(wire[..split].chain(&wire[split..]));
        let response = parse_http11_response(&mut reader, None, false).unwrap();
        assert_eq!(response.status_code, 101);
        assert!(response.body.is_empty());
        let buffered_end = if split < UPGRADE_HEAD.len() {
            wire.len()
        } else {
            split
        };
        assert_eq!(reader.buffer(), &wire[UPGRADE_HEAD.len()..buffered_end]);
        let mut rest = Vec::new();
        reader.read_to_end(&mut rest).unwrap();
        assert_eq!(rest, FIRST_FRAME, "split at byte {split}");
    }
}

#[test]
fn winhttp_upgrade_head_rejects_bad_terminators_and_enforces_budget() {
    for head in [
        b"HTTP/1.1 101 Switching\r\nUpgrade: websocket\r\n\r\r\n".as_slice(),
        b"HTTP/1.1 101 Switching\r\nUpgrade: websocket\r\r\n\r\n",
        b"HTTP/1.1 101 Switching\r\nUpgrade: websocket\r\n",
    ] {
        assert!(parse_http11_response(&mut Cursor::new(head), None, false).is_err());
    }
    let status = b"HTTP/1.1 101 Switching\r\nHeader:";
    let oversized = Cursor::new(status).chain(io::repeat(b'a'));
    let mut reader = BufReader::new(oversized);
    assert!(parse_http11_response(&mut reader, None, false).is_err());
}

fn connected_tls_pair() -> (Tls13Client, LoopbackTlsServer) {
    let cert = TestCaAndLeaf::new("localhost", &[], 77);
    let mut server = LoopbackTlsServer::new(cert.leaf_priv, cert.leaf_cert, vec![cert.root_cert]);
    let mut config = Tls13ClientConfig::new("localhost");
    config.trust_store = cert.trust_store;
    let mut client = Tls13Client::new(config);
    let (server_hello, _) = server.process_client_bytes(&client.build_client_hello().unwrap());
    receive_tls(&mut client, &server_hello, |records| {
        let (out, app) = server.process_client_bytes(records);
        assert!(out.is_empty() && app.is_empty());
        Ok(())
    })
    .unwrap();

    (client, server)
}

#[test]
fn winhttp_upgrade_tls_record_tail_survives_http_head() {
    let (mut client, mut server) = connected_tls_pair();
    let data = [UPGRADE_HEAD, &FIRST_FRAME[..1]].concat();
    for split in [1, 4, 5, 6, 12] {
        let mut opening = server.send_app_data(&data);
        let next = server.send_app_data(&FIRST_FRAME[1..]);
        opening.extend_from_slice(&next[..split]);
        let out =
            receive_tls(&mut client, &opening, |_| panic!("unexpected TLS response")).unwrap();
        let mut reader = BufReader::new(out.app_data.as_slice());
        assert_eq!(
            parse_http11_response(&mut reader, None, false)
                .unwrap()
                .status_code,
            101
        );
        assert_eq!(reader.buffer(), &FIRST_FRAME[..1]);
        let out = receive_tls(&mut client, &next[split..], |_| {
            panic!("unexpected TLS response")
        })
        .unwrap();
        assert_eq!(out.app_data, FIRST_FRAME[1..]);
    }

    let alert = server.send_close_notify();
    let out = receive_tls(&mut client, &alert, |_| panic!("unexpected TLS response")).unwrap();
    assert!(out.close_notify_received);
}

#[test]
fn winhttp_upgrade_tls_peer_close_keeps_local_reply_open() {
    assert_tls_peer_close_keeps_local_reply_open(&[]);
    // An invalid TLS record after close_notify must be ignored.
    assert_tls_peer_close_keeps_local_reply_open(b"\xff\x03\x03\x00\x00");
}

fn assert_tls_peer_close_keeps_local_reply_open(trailing: &[u8]) {
    use std::net::TcpListener;

    let timeout = Duration::from_secs(2);
    let (client, mut server) = connected_tls_pair();
    let mut records = server.send_app_data(UPGRADE_HEAD);
    records.extend_from_slice(&server.send_app_data(FIRST_FRAME));
    records.extend_from_slice(&server.send_close_notify());
    records.extend_from_slice(trailing);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut socket = TcpStream::connect_timeout(&listener.local_addr().unwrap(), timeout).unwrap();
    let (mut peer, _) = listener.accept().unwrap();
    socket.set_read_timeout(Some(timeout)).unwrap();
    peer.set_read_timeout(Some(timeout)).unwrap();
    peer.set_write_timeout(Some(timeout)).unwrap();
    peer.write_all(&records).unwrap();

    // Preload the full input so TCP segmentation cannot hide the bug.
    let mut encrypted = vec![0; records.len()];
    socket.read_exact(&mut encrypted).unwrap();
    let mut transport = Transport {
        socket,
        reader: Mutex::new(ReadState {
            encrypted,
            ..ReadState::default()
        }),
        writer: Mutex::new(Some(Box::new(client))),
        terminated: Arc::default(),
        receive_timeout: Some(timeout),
        send_timeout: Some(timeout),
        secure: true,
        websocket_upgrade: true,
    };
    let mut reader = BufReader::new(&transport);
    let response = parse_http11_response(&mut reader, None, false).unwrap();
    assert_eq!(response.status_code, 101);
    assert_eq!(reader.buffer(), FIRST_FRAME);
    let prefix = reader.buffer().to_vec();
    transport.preserve_prefix(prefix);

    let mut frame = [0; FIRST_FRAME.len()];
    (&transport).read_exact(&mut frame).unwrap();
    assert_eq!(&frame, FIRST_FRAME);
    assert_eq!(transport.read(&mut frame).unwrap(), 0);

    let reply = b"\x88\x80\x12\x34\x56\x78";
    transport
        .write_all(reply)
        .expect("client can still send its WebSocket close");
    transport.finish_tls().unwrap();
    transport.shutdown().unwrap();

    let mut wire_reply = Vec::new();
    peer.read_to_end(&mut wire_reply).unwrap();
    let (out, app) = server.process_client_bytes(&wire_reply);
    assert!(out.is_empty());
    assert_eq!(app, reply);
    assert!(server.close_notify_received);
}

fn round3_loopback_transport(
    secure: bool,
    timeout: Duration,
) -> (Transport, TcpStream, Option<LoopbackTlsServer>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let socket = TcpStream::connect_timeout(&listener.local_addr().unwrap(), timeout).unwrap();
    let (peer, _) = listener.accept().unwrap();
    peer.set_read_timeout(Some(timeout)).unwrap();
    peer.set_write_timeout(Some(timeout)).unwrap();
    let (client, server) = if secure {
        let (client, server) = connected_tls_pair();
        (Some(Box::new(client)), Some(server))
    } else {
        (None, None)
    };
    (
        Transport {
            socket,
            reader: Mutex::new(ReadState::default()),
            writer: Mutex::new(client),
            terminated: Arc::default(),
            receive_timeout: Some(timeout),
            send_timeout: Some(timeout),
            secure,
            websocket_upgrade: true,
        },
        peer,
        server,
    )
}

#[test]
fn winhttp_round6_f3_takeover_preserves_both_plaintext_buffers() {
    let (mut transport, mut peer, mut tls) =
        round3_loopback_transport(true, Duration::from_secs(2));
    let tls = tls.as_mut().unwrap();
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.2
    let mut frame = vec![0x82, 96];
    frame.extend((0u8..96).map(|byte| byte.wrapping_mul(17)));
    let opening = [UPGRADE_HEAD, frame.as_slice()].concat();
    peer.write_all(&tls.send_app_data(&opening)).unwrap();

    let prefix = {
        let mut reader = BufReader::with_capacity(32, &transport);
        let response = parse_http11_response(&mut reader, None, false).unwrap();
        assert_eq!(response.status_code, 101);
        let prefix = reader.buffer();
        assert!(!prefix.is_empty());
        assert_eq!(prefix, &frame[..prefix.len()]);
        let state = transport.reader.lock().unwrap();
        let pending = &state.pending.get_ref()[state.pending.position() as usize..];
        assert!(!pending.is_empty());
        assert_eq!(pending, &frame[prefix.len()..]);
        prefix.to_vec()
    };
    transport.preserve_prefix(prefix);
    peer.write_all(&tls.send_app_data(FIRST_FRAME)).unwrap();
    let mut received = vec![0; frame.len()];
    (&transport).read_exact(&mut received).unwrap();
    assert_eq!(received, frame);
    let mut next = [0; FIRST_FRAME.len()];
    (&transport).read_exact(&mut next).unwrap();
    assert_eq!(&next, FIRST_FRAME);
}

#[test]
fn winhttp_round3_f5_failed_write_releases_pending_reader_and_leaves_other_transport_live() {
    for secure in [false, true] {
        let timeout = Duration::from_secs(3);
        let (broken, _open_peer, _) = round3_loopback_transport(secure, timeout);
        let (healthy, mut peer, mut tls) = round3_loopback_transport(secure, timeout);
        let deadline = Instant::now() + timeout;
        std::thread::scope(|scope| {
            let read = scope.spawn(|| broken.read_until(&mut [0], Some(deadline)));
            while !broken.is_read_pending() {
                assert!(
                    Instant::now() < deadline,
                    "reader did not start, TLS={secure}"
                );
                std::thread::yield_now();
            }
            broken.socket.shutdown(Shutdown::Write).unwrap();
            assert!(
                broken.is_read_pending(),
                "write half-close ended the read, TLS={secure}"
            );

            // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.2
            let sent = b"\x82\x81\x12\x34\x56\x78\x33";
            let write_error = broken.write_all(sent).unwrap_err();
            assert!(
                broken.terminated.load(Ordering::Acquire),
                "write failure did not mark the transport terminated, TLS={secure}"
            );
            assert!(
                !is_socket_timeout(&write_error),
                "{write_error:?}, TLS={secure}"
            );

            healthy.write_all(sent).unwrap();
            if let Some(tls) = &mut tls {
                // Spec: https://www.rfc-editor.org/rfc/rfc8446.html#section-5.2
                let mut header = [0; 5];
                peer.read_exact(&mut header).unwrap();
                let length = usize::from(u16::from_be_bytes([header[3], header[4]]));
                let mut record = header.to_vec();
                record.resize(5 + length, 0);
                peer.read_exact(&mut record[5..]).unwrap();
                let (out, app) = tls.process_client_bytes(&record);
                assert!(out.is_empty());
                assert_eq!(app, sent);
                peer.write_all(&tls.send_app_data(FIRST_FRAME)).unwrap();
            } else {
                let mut received = [0; 7];
                peer.read_exact(&mut received).unwrap();
                assert_eq!(&received, sent);
                peer.write_all(FIRST_FRAME).unwrap();
            }
            let mut received = [0; 4];
            (&healthy).read_exact(&mut received).unwrap();
            assert_eq!(&received, FIRST_FRAME);
            match read.join().unwrap() {
                Ok(0) => {}
                Err(error) if !is_socket_timeout(&error) => {}
                result => {
                    panic!("write failure did not end the pending read, TLS={secure}: {result:?}")
                }
            }
        });
    }
}

#[test]
fn winhttp_pending_read_observes_termination_without_socket_shutdown() {
    let timeout = Duration::from_secs(3);
    for (secure, unlimited) in [(false, false), (false, true), (true, false), (true, true)] {
        let (mut transport, peer, _) = round3_loopback_transport(secure, timeout);
        if unlimited {
            transport.receive_timeout = None;
        }
        let transport = &transport;
        std::thread::scope(move |scope| {
            // Keep the peer open until the check finishes, even if it fails.
            let _peer = peer;
            let (send, receive) = std::sync::mpsc::channel();
            scope.spawn(move || {
                let _ = send.send(transport.read(&mut [0]));
            });
            wait_for_socket_read(transport, timeout);
            assert!(matches!(
                receive.recv_timeout(READ_CANCEL_INTERVAL * 3),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ));
            // Model a shutdown that leaves recv pending by publishing only its state.
            transport.terminated.store(true, Ordering::Release);
            let error = receive
                .recv_timeout(Duration::from_secs(1))
                .expect("reader did not observe termination")
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::ConnectionAborted);
        });
    }
}

#[test]
fn winhttp_pending_read_waits_for_delayed_data_across_socket_timeouts() {
    let timeout = Duration::from_secs(3);
    for secure in [false, true] {
        let (transport, peer, tls) = round3_loopback_transport(secure, timeout);
        let transport = &transport;
        std::thread::scope(move |scope| {
            let mut peer = peer;
            let (send, receive) = std::sync::mpsc::channel();
            scope.spawn(move || {
                let mut received = [0; FIRST_FRAME.len()];
                let mut stream = transport;
                let result = stream.read_exact(&mut received).map(|()| received);
                let _ = send.send(result);
            });
            wait_for_socket_read(transport, timeout);
            assert!(matches!(
                receive.recv_timeout(READ_CANCEL_INTERVAL * 3),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ));
            if let Some(mut tls) = tls {
                peer.write_all(&tls.send_app_data(FIRST_FRAME)).unwrap();
            } else {
                peer.write_all(FIRST_FRAME).unwrap();
            }
            let received = receive.recv_timeout(timeout).unwrap().unwrap();
            assert_eq!(&received, FIRST_FRAME);
        });
    }
}

fn wait_for_socket_read(transport: &Transport, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while !transport.is_read_pending() {
        assert!(Instant::now() < deadline, "reader did not start");
        std::thread::yield_now();
    }
}

#[test]
fn winhttp_pending_read_respects_receive_timeout_and_explicit_deadline() {
    let limit = READ_CANCEL_INTERVAL * 4;
    let timeout = Duration::from_secs(3);
    for secure in [false, true] {
        for explicit in [false, true] {
            let (mut transport, peer, _) = round3_loopback_transport(secure, timeout);
            if !explicit {
                transport.receive_timeout = Some(limit);
            }
            let transport = &transport;
            std::thread::scope(move |scope| {
                let _peer = peer;
                let (send, receive) = std::sync::mpsc::channel();
                scope.spawn(move || {
                    let start = Instant::now();
                    let deadline = explicit.then_some(start + limit);
                    let result = transport.read_until(&mut [0], deadline);
                    let _ = send.send((result, start.elapsed()));
                });
                let (result, elapsed) = receive.recv_timeout(timeout).expect("read did not expire");
                let error = result.unwrap_err();
                assert!(is_socket_timeout(&error), "{error:?}");
                assert!(elapsed >= limit);
            });
        }
    }
}

#[test]
fn winhttp_https_oversized_content_length_is_rejected() {
    let count = MAX_BODY_BYTES as u64 + 1;
    let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {count}\r\n\r\n");
    let body = io::repeat(b'x').take(count);
    let mut reader = BufReader::new(head.as_bytes().chain(body));
    assert!(parse_http11_response(&mut reader, Some(MAX_BODY_BYTES as u64), false).is_err());
}

#[test]
fn winhttp_round1_f1_rejects_malformed_and_ambiguous_framing() {
    for fields in [
        "Content-Length: 3, 0\r\n",
        "Content-Length: 3,\r\n",
        "Content-Length: +3\r\n",
        "Content-Length: 3\u{00a0}\r\n",
        "Content-Length: 3\r\nTransfer-Encoding: chunked\r\n",
    ] {
        let wire = format!("HTTP/1.1 403 Forbidden\r\n{fields}\r\n3\r\nno!\r\n0\r\n\r\n");
        assert!(
            parse_http11_response(&mut Cursor::new(wire.as_bytes()), None, false).is_err(),
            "accepted framing {fields:?}"
        );
    }
}

#[test]
fn winhttp_interim_100_exposes_only_final_200() {
    let wire = b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK";
    let response = parse_http11_response(&mut Cursor::new(wire), None, false).unwrap();
    assert_eq!(response.status_code, 200);
    assert_eq!(response.body, b"OK");
}

#[test]
fn winhttp_interim_heads_share_the_header_budget() {
    let interim = b"HTTP/1.1 103 Early Hints\r\n\r\n";
    let mut wire = interim.repeat(MAX_HEADER_BYTES as usize / interim.len() + 1);
    wire.extend_from_slice(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK");
    assert!(parse_http11_response(&mut Cursor::new(wire), None, false).is_err());
}

#[test]
fn winhttp_https_budget_includes_headers_and_chunk_metadata() {
    for wire in [
        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK".as_slice(),
        b"HTTP/1.1 200 OK\r\n\r\nOK",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2;x=y\r\nOK\r\n0\r\nX-End: yes\r\n\r\n",
    ] {
        let wire_size = wire.len() as u64;
        for budget in [wire_size, wire_size + 1] {
            let response = parse_http11_response(&mut Cursor::new(wire), Some(budget), false).unwrap();
            assert_eq!(response.body, b"OK");
        }
        let error = parse_http11_response(&mut Cursor::new(wire), Some(wire_size - 1), false).unwrap_err();
        assert_eq!(error.to_string(), "response exceeded size cap");
    }
}

#[test]
fn winhttp_chunk_metadata_streams_with_small_buffers() {
    let prefix = b"0003;note=\"";
    let suffix = b"Andr\xe9\"\r\nhey\r\n0\r\nX-Name: Andr\xe9\r\n\r\n";
    let extension_len = 128 * 1024;
    let wire_len = prefix.len() as u64 + extension_len + suffix.len() as u64;
    let make_wire = || {
        prefix
            .as_slice()
            .chain(io::repeat(b'a').take(extension_len))
            .chain(suffix.as_slice())
    };
    for capacity in [1, 2, 7] {
        for budget in [None, Some(wire_len)] {
            let mut reader = BufReader::with_capacity(capacity, make_wire());
            assert_eq!(read_chunked_body(&mut reader, budget).unwrap(), b"hey");
        }
        let mut reader = BufReader::with_capacity(capacity, make_wire());
        let error = read_chunked_body(&mut reader, Some(wire_len - 1)).unwrap_err();
        assert_eq!(error.to_string(), "response exceeded size cap");

        for malformed in ["Q\r\n", &format!("{:x}0\r\n", usize::MAX)] {
            let mut reader = BufReader::with_capacity(capacity, malformed.as_bytes());
            let error = read_chunked_body(&mut reader, Some(malformed.len() as u64)).unwrap_err();
            assert_eq!(error.to_string(), "bad chunk size");
        }
    }
}

#[test]
fn winhttp_chunk_size_rejects_leading_plus() {
    for (wire, expected) in [
        (b"3\r\nhey\r\n0\r\n\r\n".as_slice(), b"hey".as_slice()),
        (b"0\r\n\r\n", b""),
        (b" 3;note=a+b\r\nhey\r\n0\r\n\r\n", b"hey"),
    ] {
        for budget in [None, Some(wire.len() as u64)] {
            let mut reader = BufReader::with_capacity(1, wire);
            assert_eq!(read_chunked_body(&mut reader, budget).unwrap(), expected);
        }
    }

    for wire in [
        b"+3\r\nhey\r\n0\r\n\r\n".as_slice(),
        b"+0\r\n\r\n",
        b" +3\r\nhey\r\n0\r\n\r\n",
    ] {
        for budget in [None, Some(wire.len() as u64)] {
            let mut reader = BufReader::with_capacity(1, wire);
            let result = read_chunked_body(&mut reader, budget);
            let error = result.expect_err("accepted a chunk size with a leading plus");
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert_eq!(error.to_string(), "bad chunk size");
        }
    }
}

#[test]
fn winhttp_https_budget_stops_at_upgrade_head() {
    let wire = [UPGRADE_HEAD, FIRST_FRAME].concat();
    let mut reader = BufReader::new(wire.as_slice());
    let response =
        parse_http11_response(&mut reader, Some(UPGRADE_HEAD.len() as u64), false).unwrap();
    assert_eq!(response.status_code, 101);
    assert_eq!(reader.buffer(), FIRST_FRAME);
}

#[test]
fn winhttp_upgrade_header_string_can_fill_its_guest_budget() {
    let mut units = vec![b'x' as u16; MAX_WSTRING_UNITS];
    units.push(0);
    // SAFETY: the slice owns exactly the supplied prefix and an accessible terminator.
    let check = |units: &[u16], count| unsafe {
        read_len_or_nul_wstr_with_limit(units.as_ptr(), count, true)
    };
    for count in [MAX_WSTRING_UNITS as u32, u32::MAX] {
        let (headers, complete) = check(&units, count);
        assert!(complete);
        assert_eq!(headers.len(), MAX_WSTRING_UNITS);
    }
    units[MAX_WSTRING_UNITS] = b'y' as u16;
    units.push(0);
    assert!(!check(&units, u32::MAX).1);
    assert!(!check(&units, MAX_WSTRING_UNITS as u32 + 1).1);
    assert!(!check(&[b'x' as u16, 0, b'y' as u16], 3).1);
}

#[test]
fn winhttp_head_response_preserves_content_length_without_reading_body() {
    let head = b"HTTP/1.1 200 OK\r\nContent-Length: 42\r\n\r\n";
    let wire = [head.as_slice(), b"unread"].concat();
    let mut reader = Cursor::new(wire);
    let response = parse_http11_response(&mut reader, Some(head.len() as u64), true).unwrap();
    assert_eq!(response.status_code, 200);
    assert_eq!(response.headers, [("Content-Length".into(), "42".into())]);
    assert!(response.body.is_empty());
    assert_eq!(reader.position(), head.len() as u64);
}

#[test]
fn winhttp_upgrade_reason_and_field_octets_are_preserved() {
    let wire = b"HTTP/1.1 101 Andr\xe9\r\nX-Opaque: \xc3\xa9\xff\r\n\r\n";
    let response = parse_http11_response(&mut Cursor::new(wire), None, false).unwrap();
    assert_eq!(response.status_text, "André");
    let bytes: Vec<_> = response.headers[0]
        .1
        .chars()
        .map(|ch| u8::try_from(ch as u32).unwrap())
        .collect();
    assert_eq!(bytes, [0xc3, 0xa9, 0xff]);
}

#[test]
fn winhttp_upgrade_host_authority_accepts_uri_host_syntax() {
    for value in [
        "virtual.example",
        "virtual%21.example:123",
        "[::1]",
        "[vF.a:b!]:9",
        "virtual.example:",
    ] {
        assert!(valid_upgrade_authority(value), "{value}");
    }
    for value in [
        "",
        ":80",
        "host:abc",
        "host/%20",
        "host:%20",
        "bad%1",
        "[::1",
        "[v.a]",
        "[::1]trail",
        "::1",
    ] {
        assert!(!valid_upgrade_authority(value), "{value}");
    }
}
