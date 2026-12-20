use super::{
    accept_value, client_key, mask_frame, validate_upgrade, DataKind, Decoder, Encoder, Error,
    Frame, Opcode, MAX_FRAME_LEN,
};

#[test]
fn websocket_rfc_handshake_and_split_hello() {
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-4.1
    assert_eq!(
        accept_value("dGhlIHNhbXBsZSBub25jZQ=="),
        "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
    );

    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.7
    let wire = b"\x81\x05Hello";
    for split in 0..wire.len() {
        let mut decoder = Decoder::default();
        let (mut leading, mut trailing) = wire.split_at(split);
        assert_eq!(decoder.consume(&mut leading), Ok(None));
        assert!(leading.is_empty());
        assert_eq!(
            decoder.consume(&mut trailing),
            Ok(Some(Frame::Data {
                kind: DataKind::Text,
                fin: true,
                payload: b"Hello".to_vec(),
            })),
        );
        assert!(trailing.is_empty());
    }
}

fn headers(values: &[(&str, &str)]) -> Vec<(String, String)> {
    values
        .iter()
        .map(|&(name, value)| (name.to_owned(), value.to_owned()))
        .collect()
}

#[test]
fn websocket_upgrade_headers_and_protocols() {
    const KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";
    const ACCEPT: &str = "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=";
    let base = [
        ("upGrade", " WebSocket\t"),
        ("CONNECTION", "keep-alive"),
        ("Connection", " , UpGrAdE , \t"),
        ("SEC-WEBSOCKET-ACCEPT", " s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\t"),
    ];
    let valid = headers(&base);
    assert_eq!(validate_upgrade(101, &valid, KEY, &[]), Ok(None));
    let mut selected = valid.clone();
    selected.extend(headers(&[("sEc-WebSocket-Protocol", "\tchat ")]));
    assert_eq!(
        validate_upgrade(101, &selected, KEY, &["chat", "CHAT"]),
        Ok(Some("chat"))
    );
    assert_eq!(
        validate_upgrade(101, &selected, KEY, &["CHAT"]),
        Err(Error::InvalidHandshake)
    );
    assert_eq!(
        validate_upgrade(200, &valid, KEY, &[]),
        Err(Error::InvalidHandshake)
    );
    for missing in [0, 2, 3] {
        let mut removed = valid.clone();
        removed.remove(missing);
        assert_eq!(
            validate_upgrade(101, &removed, KEY, &[]),
            Err(Error::InvalidHandshake)
        );
    }
    for (index, replacement) in [
        (0, "websocket, another"),
        (0, "\u{a0}websocket"),
        (2, "not-upgrade"),
        (2, "upgrade, close"),
        (2, "upgrade, invalid token"),
        (3, "S3pPLMBiTxaQ9kYGzzhZRbK+xOo="),
        (3, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r"),
    ] {
        let mut changed = valid.clone();
        changed[index].1 = replacement.to_owned();
        assert_eq!(
            validate_upgrade(101, &changed, KEY, &[]),
            Err(Error::InvalidHandshake),
            "replacement {replacement:?}"
        );
    }
    for extra in [
        vec![("upgrade", "websocket")],
        vec![("sec-websocket-accept", ACCEPT)],
        vec![("sec-websocket-extensions", "permessage-deflate")],
        vec![("sec-websocket-extensions", "")],
        vec![("sec-websocket-protocol", "unoffered")],
        vec![("sec-websocket-protocol", "chat, other")],
        vec![("sec-websocket-protocol", "")],
        vec![
            ("sec-websocket-protocol", "chat"),
            ("sec-websocket-protocol", "chat"),
        ],
    ] {
        let mut changed = valid.clone();
        changed.extend(headers(&extra));
        assert_eq!(
            validate_upgrade(101, &changed, KEY, &["chat", "other"]),
            Err(Error::InvalidHandshake),
            "extra fields {extra:?}"
        );
    }
    let key = client_key().unwrap();
    let raw = crate::win64_os_ext::crypt32_ext::decode_base64_str(&key).unwrap();
    assert_eq!(raw.len(), 16);
    assert_ne!(key, client_key().unwrap());
}

#[test]
fn websocket_upgrade_ignores_only_empty_list_members() {
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.6.1.2
    let base = headers(&[
        ("Connection", "Upgrade"),
        ("Sec-WebSocket-Accept", "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="),
    ]);
    for (field_lines, expected) in [
        (&["WebSocket,"][..], Ok(None)),
        (&[",WebSocket"][..], Ok(None)),
        (&[" , \tWebSocket\t, , "][..], Ok(None)),
        (&[",", "WebSocket", " , "][..], Ok(None)),
        (&[" , \t, "][..], Err(Error::InvalidHandshake)),
        (&["websocket, websocket"][..], Err(Error::InvalidHandshake)),
        (
            &["websocket,", ", WebSocket"][..],
            Err(Error::InvalidHandshake),
        ),
        (&[", websocket, h2c, "][..], Err(Error::InvalidHandshake)),
        (&[", websocket, \u{a0}"][..], Err(Error::InvalidHandshake)),
    ] {
        let mut response = base.clone();
        response.extend(
            field_lines
                .iter()
                .map(|&line| ("Upgrade".to_owned(), line.to_owned())),
        );
        assert_eq!(
            validate_upgrade(101, &response, "dGhlIHNhbXBsZSBub25jZQ==", &[]),
            expected,
            "Upgrade fields {field_lines:?}"
        );
    }
}

#[test]
fn websocket_masked_hello_vector() {
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.7
    let mask = [0x37, 0xfa, 0x21, 0x3d];
    assert_eq!(
        mask_frame(Opcode::Text, true, b"Hello", mask).unwrap(),
        b"\x81\x85\x37\xfa\x21\x3d\x7f\x9f\x4d\x51\x58"
    );
    let mut encoder = Encoder::default();
    let masks: Vec<_> = (0..4)
        .map(|_| {
            let encoded = encoder.data(DataKind::Text, true, b"Hello").unwrap();
            assert_eq!(&encoded[..2], &[0x81, 0x85]);
            assert_eq!(unmask(&encoded, 2), b"Hello");
            [encoded[2], encoded[3], encoded[4], encoded[5]]
        })
        .collect();
    assert!(masks.iter().any(|mask| mask != &masks[0]));
}

fn unmask(wire: &[u8], header_len: usize) -> Vec<u8> {
    let (header, payload) = wire.split_at(header_len + 4);
    assert_ne!(header[1] & 0x80, 0);
    payload
        .iter()
        .zip(header[header_len..].iter().cycle())
        .map(|(byte, mask)| byte ^ mask)
        .collect()
}

#[test]
fn websocket_length_boundaries_and_ext_header_splits() {
    for (len, header) in [
        (0, &b"\x82\x00"[..]),
        (1, &b"\x82\x01"[..]),
        (125, &b"\x82\x7d"[..]),
        (126, &b"\x82\x7e\x00\x7e"[..]),
        (65535, &b"\x82\x7e\xff\xff"[..]),
        (65536, &b"\x82\x7f\x00\x00\x00\x00\x00\x01\x00\x00"[..]),
    ] {
        let payload = vec![0xa7; len];
        let wire = Encoder::default()
            .data(DataKind::Binary, true, &payload)
            .unwrap();
        assert_eq!(wire[0], header[0]);
        assert_eq!(wire[1], header[1] | 0x80);
        assert_eq!(&wire[2..header.len()], &header[2..]);
        assert_eq!(unmask(&wire, header.len()), payload);

        let mut server_wire = header.to_vec();
        server_wire.extend_from_slice(&payload);
        // Deliver even the extended headers byte by byte.
        let mut decoder = Decoder::default();
        for index in 0..server_wire.len() - 1 {
            assert_eq!(decoder.consume(&mut &server_wire[index..=index]), Ok(None));
        }
        let mut final_byte = &server_wire[server_wire.len() - 1..];
        assert_eq!(
            decoder.consume(&mut final_byte),
            Ok(Some(Frame::Data {
                kind: DataKind::Binary,
                fin: true,
                payload,
            }))
        );
    }
}

#[test]
fn websocket_fragmented_utf8_and_control_frames() {
    // The UTF-8 bytes for U+1F642 are spread across three frames.
    let mut wire = &b"\x01\x01\xf0\x89\x02\0!\x00\x01\x9f\x8a\x01?\x80\x02\x99\x82\x81\x00"[..];
    let mut decoder = Decoder::default();
    let mut encoder = Encoder::default();
    let first = encoder.data(DataKind::Text, false, &[0xf0]).unwrap();
    assert_eq!(&first[..2], &[0x01, 0x81]);
    assert_eq!(unmask(&first, 2), [0xf0]);
    for expected in [
        Frame::Data {
            kind: DataKind::Text,
            fin: false,
            payload: vec![0xf0],
        },
        Frame::Ping(vec![0, b'!']),
        Frame::Data {
            kind: DataKind::Text,
            fin: false,
            payload: vec![0x9f],
        },
        Frame::Pong(vec![b'?']),
        Frame::Data {
            kind: DataKind::Text,
            fin: true,
            payload: vec![0x99, 0x82],
        },
        Frame::Data {
            kind: DataKind::Text,
            fin: true,
            payload: vec![],
        },
    ] {
        let got = decoder.consume(&mut wire).unwrap().unwrap();
        if let Frame::Ping(payload) = &got {
            let pong = encoder.pong(payload).unwrap();
            assert_eq!(&pong[..2], &[0x8a, 0x82]);
            assert_eq!(unmask(&pong, 2), [0, b'!']);
        }
        assert_eq!(got, expected);
    }
    let next = encoder.data(DataKind::Text, false, &[0x9f]).unwrap();
    assert_eq!(&next[..2], &[0x00, 0x81]);
    assert_eq!(unmask(&next, 2), [0x9f]);
    let end = encoder.data(DataKind::Text, true, &[0x99, 0x82]).unwrap();
    assert_eq!(&end[..2], &[0x80, 0x82]);
    assert_eq!(unmask(&end, 2), [0x99, 0x82]);
    assert!(wire.is_empty());
}

#[test]
fn websocket_invalid_headers_before_payload_allocation() {
    for (wire, expected) in [
        (&b"\x81\x80"[..], Error::InvalidFrame), // server mask
        (&b"\xc1\x00"[..], Error::InvalidFrame), // RSV
        (&b"\x83\x00"[..], Error::InvalidFrame), // reserved opcode
        (&b"\x8f\x00"[..], Error::InvalidFrame), // reserved control opcode
        (&b"\x09\x00"[..], Error::InvalidFrame), // fragmented Ping
        (&b"\x89\x7e"[..], Error::InvalidFrame), // control exceeds 125
        (&b"\x80\x00"[..], Error::InvalidFrame), // stray continuation
        (&b"\x82\x7e\x00\x7d"[..], Error::InvalidFrame),
        (
            &b"\x82\x7f\x00\x00\x00\x00\x00\x00\xff\xff"[..],
            Error::InvalidFrame,
        ),
        (
            &b"\x82\x7f\x80\x00\x00\x00\x00\x00\x00\x00"[..],
            Error::InvalidFrame,
        ),
        (
            &b"\x82\x7f\x00\x00\x00\x00\x00\x10\x00\x01"[..],
            Error::Limit,
        ),
        (
            &b"\x82\x7f\x7f\xff\xff\xff\xff\xff\xff\xff"[..],
            Error::Limit,
        ),
    ] {
        let mut input = wire;
        let mut decoder = Decoder::default();
        assert_eq!(decoder.consume(&mut input), Err(expected), "{wire:?}");
        assert_eq!(decoder.payload.capacity(), 0, "{wire:?}");
        assert_eq!(decoder.consume(&mut &b"\x81\x00"[..]), Err(Error::Closed));
    }
}

#[test]
fn websocket_invalid_fragment_transitions_and_utf8() {
    for head in [0x81, 0x82, 0x01, 0x02] {
        let mut decoder = Decoder::default();
        decoder.consume(&mut &b"\x01\x00"[..]).unwrap();
        assert_eq!(
            decoder.consume(&mut &[head, 0][..]),
            Err(Error::InvalidFrame)
        );
    }
    for mut suffix in [&b"\x80\x00"[..], &b"\x80\x01x"[..]] {
        let mut decoder = Decoder::default();
        decoder.consume(&mut &b"\x01\x01\xe2"[..]).unwrap();
        assert_eq!(decoder.consume(&mut suffix), Err(Error::InvalidUtf8));
    }
    assert_eq!(
        Decoder::default().consume(&mut &b"\x81\x02\xc0\x80"[..]),
        Err(Error::InvalidUtf8)
    );

    let mut encoder = Encoder::default();
    encoder.data(DataKind::Text, false, &[0xe2]).unwrap();
    assert_eq!(
        encoder.data(DataKind::Binary, true, &[]),
        Err(Error::InvalidFrame)
    );
    assert_eq!(
        encoder.data(DataKind::Text, true, &[]),
        Err(Error::InvalidUtf8)
    );
    assert_eq!(
        encoder.data(DataKind::Text, true, b"x"),
        Err(Error::InvalidUtf8)
    );
    assert_eq!(
        unmask(
            &encoder.data(DataKind::Text, true, &[0x82, 0xac]).unwrap(),
            2
        ),
        [0x82, 0xac]
    );
}

#[test]
fn websocket_fragment_message_limit_is_checked_before_payload() {
    let mut decoder = Decoder::default();
    let mut encoder = Encoder::default();
    let payload = vec![0; MAX_FRAME_LEN];
    // Independent wire header for a 1 MiB non-final binary fragment.
    let mut wire = b"\x02\x7f\x00\x00\x00\x00\x00\x10\x00\x00".to_vec();
    wire.extend_from_slice(&payload);
    for _ in 0..16 {
        let received = decoder.consume(&mut wire.as_slice()).unwrap();
        assert!(matches!(received, Some(Frame::Data { fin: false, .. })));
        encoder.data(DataKind::Binary, false, &payload).unwrap();
        wire[0] = 0;
    }
    assert_eq!(decoder.consume(&mut &b"\x80\x01"[..]), Err(Error::Limit));
    assert_eq!(decoder.payload.capacity(), 0);
    assert_eq!(
        encoder.data(DataKind::Binary, true, b"x"),
        Err(Error::Limit)
    );
    assert!(encoder.data(DataKind::Binary, true, b"").is_ok());
}

#[test]
fn websocket_close_validation_and_send_state() {
    let mut decoder = Decoder::default();
    let mut wire = &b"\x01\x01\xe2\x88\x05\x03\xe8\xe2\x82\xac\x80\x00"[..];
    assert!(matches!(
        decoder.consume(&mut wire),
        Ok(Some(Frame::Data { fin: false, .. }))
    ));
    assert_eq!(
        decoder.consume(&mut wire),
        Ok(Some(Frame::Close {
            code: Some(1000),
            reason: "€".to_owned()
        }))
    );
    assert_eq!(wire, b"\x80\x00");
    assert_eq!(decoder.consume(&mut wire), Err(Error::Closed));
    assert_eq!(
        Decoder::default().consume(&mut &b"\x88\x00"[..]),
        Ok(Some(Frame::Close {
            code: None,
            reason: String::new()
        }))
    );
    for (mut wire, expected) in [
        (&b"\x88\x01\x03"[..], Error::InvalidFrame),
        (&b"\x88\x03\x03\xe8\xff"[..], Error::InvalidUtf8),
        (&b"\x88\x02\x03\xf2"[..], Error::InvalidFrame), // server cannot use 1010
    ] {
        assert_eq!(Decoder::default().consume(&mut wire), Err(expected));
    }
    let mut encoder = Encoder::default();
    for code in [999u16, 1004, 1005, 1006, 1015, 2000, 5000] {
        let [hi, lo] = code.to_be_bytes();
        assert_eq!(
            Decoder::default().consume(&mut &[0x88, 2, hi, lo][..]),
            Err(Error::InvalidFrame)
        );
        assert_eq!(encoder.close(Some(code), &[]), Err(Error::InvalidFrame));
    }
    assert_eq!(encoder.close(Some(1000), &[0xc0]), Err(Error::InvalidUtf8));
    assert_eq!(encoder.close(None, b"reason"), Err(Error::InvalidFrame));
    assert_eq!(
        encoder.close(Some(1000), &[b'x'; 124]),
        Err(Error::InvalidFrame)
    );
    assert_eq!(encoder.pong(&[b'x'; 126]), Err(Error::InvalidFrame));
    let empty = Encoder::default().close(None, &[]).unwrap();
    assert_eq!(&empty[..2], &[0x88, 0x80]);
    assert_eq!(empty.len(), 6);

    encoder.data(DataKind::Text, false, &[0xe2]).unwrap();
    let close = encoder.close(Some(1010), &[b'x'; 123]).unwrap();
    assert_eq!(&close[..2], &[0x88, 0xfd]);
    let body = unmask(&close, 2);
    assert_eq!(&body[..2], &[0x03, 0xf2]);
    assert_eq!(&body[2..], &[b'x'; 123]);
    assert!(encoder.pong(b"still waiting for server close").is_ok());
    assert_eq!(encoder.close(Some(1000), &[]), Err(Error::Closed));
    assert_eq!(encoder.data(DataKind::Text, true, b""), Err(Error::Closed));
}
