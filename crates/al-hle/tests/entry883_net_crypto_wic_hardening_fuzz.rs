//! Entry #883: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-hle`
//! Image Codecs (WIC), Networking (WinHTTP/WinINet/WebSocket/Winsock), and
//! Crypto/TLS (TLS 1.3, X.509 DER/ASN.1, BCrypt/Crypt32).

use al_hle::bcrypt_crypt32::{
    decode_der_oid, dpapi_unprotect, encode_der_oid, encode_der_tlv, parse_der_tlv, ParsedX509Cert,
};
use al_hle::tls13::{
    extract_x509_spki_key, match_dns_name_rfc6125, parse_der_ecdsa_p256_sig,
    parse_x509_certificate, RecordFramer, Tls13Client, Tls13ClientConfig,
};
use al_hle::websocket::{validate_upgrade, Decoder as WsDecoder};
use al_hle::wic_com::{
    decode_image_bytes, decode_image_frames_with_dpi, DecodedImage, WicPixelFormat, WicRect,
    GUID_CONTAINER_FORMAT_PNG,
};
use al_hle::wic_encode::{encode_bmp, encode_png};
use al_hle::wic_gif::decode_gif;
use al_hle::wic_ico_tiff::{decode_ico, decode_tiff_with_dpi};
use al_hle::wic_jpeg::decode_jpeg;
use al_hle::win64_os_ext::crypt32_ext::{
    decode_base64_str, decode_crypt_string, CRYPT_STRING_BASE64, CRYPT_STRING_BASE64ANY,
    CRYPT_STRING_HEX_ANY,
};
use al_hle::win64_os_ext::winhttp_ext::{
    is_valid_host_units, parse_http11_response_bytes as winhttp_parse_http11, parse_utf16_url,
};
use al_hle::win64_os_ext::wininet_ext::{
    parse_http11_response_bytes as wininet_parse_http11, parse_url_a, parse_url_w,
};
use al_hle::winsock_sandbox::{parse_sockaddr_un_path, write_sockaddr_un_path, SandboxSockAddr};
use std::time::Instant;

const FUZZ_CASES: usize = 1_000;
const TIGHT_STACK_BYTES: usize = 1024 * 1024; // 1 MiB

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = (self.next_u64() & 0xFF) as u8;
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(TIGHT_STACK_BYTES)
        .spawn(f)
        .expect("spawn 1 MiB stack worker");
    handle.join().expect("1 MiB stack worker must not panic");
}

#[test]
fn entry883_wic_fant_scale_oversized_pixel_buffer_no_panic() {
    // Regression: DecodedImage::scale(mode=3 Fant) previously panicked with
    // copy_from_slice length mismatch when self.pixels had trailing slack bytes
    // and only one axis was downscaled.
    let mut pixels = vec![0x42u8; 8 * 8 * 4 + 37];
    for (i, b) in pixels.iter_mut().enumerate() {
        *b = (i & 0xFF) as u8;
    }
    let img = DecodedImage {
        width: 8,
        height: 8,
        format: WicPixelFormat::Rgba32,
        container: GUID_CONTAINER_FORMAT_PNG,
        pixels,
    };

    // Vertical-only Fant downscale (cur_dw == cur_sw).
    let v_scaled = img
        .scale(8, 4, 3)
        .expect("vertical-only Fant downscale with slack bytes must succeed");
    assert_eq!((v_scaled.width, v_scaled.height), (8, 4));
    assert_eq!(v_scaled.pixels.len(), 8 * 4 * 4);

    // Horizontal-only Fant downscale (cur_dh == cur_sh).
    let h_scaled = img
        .scale(4, 8, 3)
        .expect("horizontal-only Fant downscale with slack bytes must succeed");
    assert_eq!((h_scaled.width, h_scaled.height), (4, 8));
    assert_eq!(h_scaled.pixels.len(), 4 * 8 * 4);

    // Both-axes Fant downscale.
    let both = img
        .scale(4, 4, 3)
        .expect("2D Fant downscale with slack bytes must succeed");
    assert_eq!((both.width, both.height), (4, 4));
}

#[test]
fn entry883_http11_content_length_chunked_oom_and_smuggling_hardening() {
    // 1. Truncated 64 MiB Content-Length must fail fast with UnexpectedEof and zero 64 MiB alloc.
    let trunc_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 67108864\r\n\r\nhi";
    assert!(winhttp_parse_http11(trunc_cl, false).is_err());
    assert!(wininet_parse_http11(trunc_cl).is_err());

    // 2. Oversized Content-Length (> 64 MiB) must be rejected outright, not truncated.
    let huge_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 67108865\r\n\r\nhi";
    assert!(winhttp_parse_http11(huge_cl, false).is_err());
    assert!(wininet_parse_http11(huge_cl).is_err());

    // 3. Truncated 64 MiB chunked payload must fail fast without pre-allocating 64 MiB.
    let trunc_chunk = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4000000\r\nhi";
    assert!(winhttp_parse_http11(trunc_chunk, false).is_err());
    assert!(wininet_parse_http11(trunc_chunk).is_err());

    // 4. Smuggling: combined Transfer-Encoding + Content-Length and conflicting Content-Length.
    let smuggle_te_cl = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n2\r\nhi\r\n0\r\n\r\n";
    assert!(winhttp_parse_http11(smuggle_te_cl, false).is_err());
    assert!(wininet_parse_http11(smuggle_te_cl).is_err());

    let conflict_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 5\r\n\r\nhi";
    assert!(winhttp_parse_http11(conflict_cl, false).is_err());
    assert!(wininet_parse_http11(conflict_cl).is_err());

    // 5. Unbounded WinINet header block (> 64 KiB) must be rejected cleanly.
    let mut huge_head = Vec::from(&b"HTTP/1.1 200 OK\r\nX-Pad: "[..]);
    huge_head.resize(huge_head.len() + 70_000, b'A');
    huge_head.extend_from_slice(b"\r\n\r\n");
    assert!(winhttp_parse_http11(&huge_head, false).is_err());
    assert!(wininet_parse_http11(&huge_head).is_err());

    // 6. Unbounded chunk line (> 64 KiB for WinINet, > 1 MiB for WinHTTP) must be rejected cleanly.
    let mut huge_chunk_line =
        Vec::from(&b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0;"[..]);
    huge_chunk_line.resize(huge_chunk_line.len() + 70_000, b'x');
    huge_chunk_line.extend_from_slice(b"\r\n\r\n");
    assert!(wininet_parse_http11(&huge_chunk_line).is_err());

    let mut huge_winhttp_chunk_line =
        Vec::from(&b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0;"[..]);
    huge_winhttp_chunk_line.resize(huge_winhttp_chunk_line.len() + 1_100_000, b'x');
    huge_winhttp_chunk_line.extend_from_slice(b"\r\n\r\n");
    assert!(winhttp_parse_http11(&huge_winhttp_chunk_line, false).is_err());

    // 7. Valid responses still parse cleanly.
    let ok_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello";
    assert_eq!(winhttp_parse_http11(ok_cl, false).unwrap(), (200, 1, 5));
    assert_eq!(wininet_parse_http11(ok_cl).unwrap(), (200, 1, 5));

    let ok_chunked =
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n";
    assert_eq!(
        winhttp_parse_http11(ok_chunked, false).unwrap(),
        (200, 1, 5)
    );
    assert_eq!(wininet_parse_http11(ok_chunked).unwrap(), (200, 1, 5));

    // 8. URL host validation rejects DEL (0x7F) and backslash (\).
    for bad_url in ["http://evil\\host/path", "http://evil\x7fhost/path"] {
        let wide: Vec<u16> = bad_url.encode_utf16().collect();
        assert!(parse_utf16_url(&wide, 0).is_err());
        assert!(parse_url_a(bad_url.as_bytes(), 0).is_err());
        assert!(parse_url_w(&wide, 0).is_err());
    }
    assert!(!is_valid_host_units(&[b'a' as u16, 0x7F, b'b' as u16]));
    assert!(!is_valid_host_units(&[
        b'a' as u16,
        b'\\' as u16,
        b'b' as u16
    ]));
}

#[test]
fn entry883_tls13_san_dns_and_bcrypt_oid_x509_hardening() {
    // 1. RFC 6125 DNS matching must reject empty labels, control chars, and NUL.
    assert!(!match_dns_name_rfc6125("*..com", "a..com"));
    assert!(!match_dns_name_rfc6125("*.example.com", "a..example.com"));
    assert!(!match_dns_name_rfc6125(
        "a\0.example.com",
        "a\0.example.com"
    ));
    assert!(!match_dns_name_rfc6125(
        "a\x7f.example.com",
        "a\x7f.example.com"
    ));
    assert!(!match_dns_name_rfc6125(
        "a b.example.com",
        "a b.example.com"
    ));
    assert!(match_dns_name_rfc6125("*.example.com", "api.example.com"));

    // 2. encode_der_oid must reject leading '+' and > 128 arcs.
    assert!(encode_der_oid("1.2.+3").is_none());
    assert!(encode_der_oid("+1.2.3").is_none());
    let mut too_many_arcs = String::from("1.2");
    for i in 0..130 {
        too_many_arcs.push('.');
        too_many_arcs.push_str(&i.to_string());
    }
    assert!(encode_der_oid(&too_many_arcs).is_none());
    assert!(encode_der_oid("1.2.840.113549.1.1.1").is_some());

    // 3. ParsedX509Cert::parse must reject oversized DER (> 64 KiB).
    let huge_der = vec![0x30u8; 70_000];
    assert!(ParsedX509Cert::parse(&huge_der).is_none());

    // 4. ParsedX509Cert::parse must reject inverted validity (notBefore > notAfter).
    let oid_rsa = encode_der_oid("1.2.840.113549.1.1.11").unwrap();
    let mut alg_body = oid_rsa;
    alg_body.extend_from_slice(&[0x05, 0x00]);
    let alg_tlv = encode_der_tlv(0x30, &alg_body);
    let empty_name = encode_der_tlv(0x30, &[]);
    let mut inv_validity = encode_der_tlv(0x17, b"360101000000Z"); // notBefore = 2036
    inv_validity.extend_from_slice(&encode_der_tlv(0x17, b"260101000000Z")); // notAfter = 2026
    let validity_tlv = encode_der_tlv(0x30, &inv_validity);
    let spki_alg = encode_der_tlv(0x30, &encode_der_oid("1.2.840.113549.1.1.1").unwrap());
    let mut spki_body = spki_alg;
    spki_body.extend_from_slice(&encode_der_tlv(0x03, &[0x00, 0x01, 0x02]));
    let spki_tlv = encode_der_tlv(0x30, &spki_body);
    let mut tbs = encode_der_tlv(0x02, &[0x01]);
    tbs.extend_from_slice(&alg_tlv);
    tbs.extend_from_slice(&empty_name);
    tbs.extend_from_slice(&validity_tlv);
    tbs.extend_from_slice(&empty_name);
    tbs.extend_from_slice(&spki_tlv);
    let mut cert_body = encode_der_tlv(0x30, &tbs);
    cert_body.extend_from_slice(&alg_tlv);
    cert_body.extend_from_slice(&encode_der_tlv(0x03, &[0x00, 0xAA]));
    let inv_cert = encode_der_tlv(0x30, &cert_body);
    assert!(ParsedX509Cert::parse(&inv_cert).is_none());

    // 5. Crypt32 string decoders handle malformed input cleanly.
    assert!(decode_base64_str("!!!not-base64!!!").is_err());
    assert!(decode_crypt_string("!!!", CRYPT_STRING_BASE64).is_err());
}

#[test]
fn fuzz_1000_wic_png_jpeg_bmp_gif_webp_ico_tiff_tga_1mib_stack() {
    run_on_1mib_stack("entry883_wic_fuzz_1mib", || {
        let start = Instant::now();
        let mut rng = XorShift64::new(0x8830_0001_CAFE_BABEu64);
        let magics: [&[u8]; 8] = [
            b"\x89PNG\r\n\x1a\n",
            b"BM",
            &[0xFF, 0xD8, 0xFF, 0xE0],
            b"GIF89a",
            b"RIFF\x20\x00\x00\x00WEBP",
            &[0x00, 0x00, 0x01, 0x00],
            b"II\x2A\x00",
            &[0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00],
        ];
        let mut buf = Vec::with_capacity(512);

        for case in 0..FUZZ_CASES {
            let len = rng.next_usize(384);
            buf.resize(len, 0);
            rng.fill_bytes(&mut buf);

            if case % 2 == 0 {
                let prefix = magics[case % magics.len()];
                let copy_n = prefix.len().min(buf.len());
                buf[..copy_n].copy_from_slice(&prefix[..copy_n]);
            }

            let _ = decode_image_bytes(&buf);
            let _ = decode_image_frames_with_dpi(&buf);

            match case % 4 {
                0 => {
                    let _ = decode_gif(&buf);
                }
                1 => {
                    let _ = decode_jpeg(&buf);
                }
                2 => {
                    let _ = decode_ico(&buf);
                }
                _ => {
                    let _ = decode_tiff_with_dpi(&buf);
                }
            }

            // Also fuzz DecodedImage transforms & encoders with small synthetic images (including slack bytes).
            if case % 10 == 0 {
                let w = (rng.next_usize(16) + 1) as u32;
                let h = (rng.next_usize(16) + 1) as u32;
                let fmt = match case % 6 {
                    0 => WicPixelFormat::Gray8,
                    1 => WicPixelFormat::Rgb24,
                    2 => WicPixelFormat::Bgr24,
                    3 => WicPixelFormat::Rgba32,
                    4 => WicPixelFormat::Bgra32,
                    _ => WicPixelFormat::Pbgra32,
                };
                let slack = rng.next_usize(33);
                let mut px = vec![0u8; (w as usize) * (h as usize) * fmt.bytes_per_pixel() + slack];
                rng.fill_bytes(&mut px);
                let img = DecodedImage {
                    width: w,
                    height: h,
                    format: fmt,
                    container: GUID_CONTAINER_FORMAT_PNG,
                    pixels: px,
                };
                let dst_w = (rng.next_usize(16) + 1) as u32;
                let dst_h = (rng.next_usize(16) + 1) as u32;
                let mode = (rng.next_u64() % 5) as u32;
                let _ = img.scale(dst_w, dst_h, mode);
                let _ = img.flip_rotate((rng.next_u64() & 0x1F) as u32);
                let _ = img.clip(WicRect {
                    x: (rng.next_u64() as i32) % 8 - 2,
                    y: (rng.next_u64() as i32) % 8 - 2,
                    width: (rng.next_u64() as i32) % 16,
                    height: (rng.next_u64() as i32) % 16,
                });
                let _ = encode_png(&img);
                let _ = encode_bmp(&img);
            }
        }

        assert!(
            start.elapsed().as_secs_f64() < 4.0,
            "WIC 1,000-case fuzzer exceeded 4s budget: {:?}",
            start.elapsed()
        );
    });
}

#[test]
fn fuzz_1000_net_http_url_ws_tls13_x509_der_crypt32_1mib_stack() {
    run_on_1mib_stack("entry883_net_crypto_fuzz_1mib", || {
        let start = Instant::now();
        let mut rng = XorShift64::new(0x8830_0002_DEAD_BEEFu64);
        let mut buf = Vec::with_capacity(512);
        let mut un_out = [0u8; 128];

        for case in 0..FUZZ_CASES {
            let len = rng.next_usize(384);
            buf.resize(len, 0);
            rng.fill_bytes(&mut buf);

            // 1. HTTP/1.1 response & chunked parsers (WinHTTP + WinINet)
            if case % 3 == 0 {
                let mut http_buf = Vec::from(&b"HTTP/1.1 200 OK\r\n"[..]);
                if case % 6 == 0 {
                    http_buf.extend_from_slice(b"Transfer-Encoding: chunked\r\n\r\n");
                } else {
                    http_buf.extend_from_slice(b"Content-Length: 99999999\r\n\r\n");
                }
                http_buf.extend_from_slice(&buf);
                let _ = winhttp_parse_http11(&http_buf, case % 9 == 0);
                let _ = wininet_parse_http11(&http_buf);
            } else {
                let _ = winhttp_parse_http11(&buf, false);
                let _ = wininet_parse_http11(&buf);
            }

            // 2. URL parsers (WinHTTP UTF-16 + WinINet ANSI/UTF-16)
            let url_str = format!("http://{}", String::from_utf8_lossy(&buf));
            let wide: Vec<u16> = url_str.encode_utf16().collect();
            let _ = parse_utf16_url(&wide, (rng.next_u64() as u32) & 0xFFFF);
            let _ = parse_url_a(url_str.as_bytes(), (rng.next_u64() as u32) & 0xFFFF);
            let _ = parse_url_w(&wide, 0);

            // 3. WebSocket frame decoder & upgrade validator + Winsock sockaddr parsers
            let mut ws_dec = WsDecoder::default();
            let mut slice = buf.as_slice();
            for _ in 0..4 {
                match ws_dec.consume(&mut slice) {
                    Ok(Some(_)) if !slice.is_empty() => continue,
                    _ => break,
                }
            }
            if case % 8 == 0 {
                let text = String::from_utf8_lossy(&buf).into_owned();
                let hdrs = vec![
                    ("Upgrade".to_owned(), text.clone()),
                    ("Connection".to_owned(), "Upgrade".to_owned()),
                    ("Sec-WebSocket-Accept".to_owned(), text),
                ];
                let _ = validate_upgrade(101, &hdrs, "dGhlIHNhbXBsZSBub25jZQ==", &["chat"]);
            }
            let _ = SandboxSockAddr::from_sockaddr_bytes(&buf);
            let _ = parse_sockaddr_un_path(&buf);
            let _ = write_sockaddr_un_path(&mut un_out, &String::from_utf8_lossy(&buf));

            // 4. TLS 1.3 record framer, handshake state machine, X.509 DER & ECDSA parsers
            let mut framer = RecordFramer::new();
            if framer.push_bytes(&buf).is_ok() {
                let _ = framer.next_record();
            }
            let mut client = Tls13Client::new(Tls13ClientConfig::new("localhost"));
            let _ = client.build_client_hello();
            let _ = client.process_incoming_bytes(&buf);
            let _ = parse_x509_certificate(&buf);
            let _ = extract_x509_spki_key(&buf);
            let _ = parse_der_ecdsa_p256_sig(&buf);
            let text_lossy = String::from_utf8_lossy(&buf);
            let _ = match_dns_name_rfc6125(&text_lossy, "api.example.com");

            // 5. BCrypt/Crypt32 ASN.1 DER, OID, X.509, DPAPI, and Base64/Hex parsers
            let _ = parse_der_tlv(&buf);
            let _ = decode_der_oid(&buf);
            let _ = encode_der_oid(&text_lossy);
            let _ = ParsedX509Cert::parse(&buf);
            let master = [0x5Au8; 32];
            let _ = dpapi_unprotect(&master, &buf, b"ent");
            let flags = match case % 3 {
                0 => CRYPT_STRING_BASE64,
                1 => CRYPT_STRING_BASE64ANY,
                _ => CRYPT_STRING_HEX_ANY,
            };
            let _ = decode_crypt_string(&text_lossy, flags);
        }

        assert!(
            start.elapsed().as_secs_f64() < 4.0,
            "Net/Crypto 1,000-case fuzzer exceeded 4s budget: {:?}",
            start.elapsed()
        );
    });
}
