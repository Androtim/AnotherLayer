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
        let response = parse_http11_response(&mut reader).unwrap();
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
        assert!(parse_http11_response(&mut Cursor::new(head)).is_err());
    }
    let status = b"HTTP/1.1 101 Switching\r\nHeader:";
    let oversized = Cursor::new(status).chain(io::repeat(b'a'));
    let mut reader = BufReader::new(oversized);
    assert!(parse_http11_response(&mut reader).is_err());
}

#[test]
fn winhttp_upgrade_tls_record_tail_survives_http_head() {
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

    let data = [UPGRADE_HEAD, &FIRST_FRAME[..1]].concat();
    for split in [1, 4, 5, 6, 12] {
        let mut opening = server.send_app_data(&data);
        let next = server.send_app_data(&FIRST_FRAME[1..]);
        opening.extend_from_slice(&next[..split]);
        let out =
            receive_tls(&mut client, &opening, |_| panic!("unexpected TLS response")).unwrap();
        let mut reader = BufReader::new(out.app_data.as_slice());
        assert_eq!(parse_http11_response(&mut reader).unwrap().status_code, 101);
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
