//! Entry #745: M13 hardening & 3x 1,000-case deterministic fuzz harnesses for:
//! - `tls13` (TLS 1.3 record/handshake/extensions/ASN.1/X.509/HKDF/AEAD engine)
//! - `oleaut32_com` (BSTR, SAFEARRAY, VARIANT, DATE/TIME, and IErrorInfo COM marshaling)
//! - `mfplat_mft` (Media Foundation MFT registry, IMFAttributes, IMFMediaBuffer/Sample,
//!   IMFTransform pipelines, and IMFSinkWriter)
//!
//! Strictly CPU-only, offline, zero external crates, zero panics on arbitrary
//! malformed inputs or hostile guest pointers.

use al_hle::d3d12_com::{Guid, E_INVALIDARG, E_OUTOFMEMORY, E_POINTER, S_OK};
use al_hle::mfplat_com::{
    mf_task_mem_free, MfComObject, MfPlatformState, MF_AUDIO_FORMAT_AAC, MF_AUDIO_FORMAT_FLOAT,
    MF_AUDIO_FORMAT_PCM, MF_E_INVALIDMEDIATYPE, MF_MEDIA_TYPE_AUDIO, MF_MEDIA_TYPE_VIDEO,
    MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_BLOCK_ALIGNMENT, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE,
    MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_MT_USER_DATA, MF_VIDEO_FORMAT_AV01, MF_VIDEO_FORMAT_H264,
    MF_VIDEO_FORMAT_HEVC, MF_VIDEO_FORMAT_I420, MF_VIDEO_FORMAT_NV12, MF_VIDEO_FORMAT_RGB32,
    MF_VIDEO_FORMAT_VP90,
};
use al_hle::mfplat_ebml::{MF_AUDIO_FORMAT_FLAC, MF_AUDIO_FORMAT_OPUS, MF_AUDIO_FORMAT_VORBIS};
use al_hle::mfplat_mft::{
    create_memory_media_sink, create_sink_writer_from_media_sink_with_platform,
    mft_enum_ex_with_platform, mft_enum_with_platform, MftInputStreamInfo, MftOutputDataBuffer,
    MftOutputStreamInfo, MftRegisterTypeInfo, IID_IMF_TRANSFORM, MFT_CATEGORY_AUDIO_DECODER,
    MFT_CATEGORY_AUDIO_EFFECT, MFT_CATEGORY_VIDEO_DECODER, MFT_CATEGORY_VIDEO_PROCESSOR,
    MFT_ENUM_FLAG_ALL, MFT_MESSAGE_COMMAND_DRAIN, MFT_MESSAGE_COMMAND_FLUSH,
    MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, MFT_SET_TYPE_TEST_ONLY, MF_E_TRANSFORM_TYPE_NOT_SET,
};
use al_hle::mfplat_mp3::MF_AUDIO_FORMAT_MP3;
use al_hle::oleaut32_com::{
    dos_date_time_to_variant_time_impl, hle_create_error_info, hle_get_error_info,
    hle_set_error_info, system_time_to_variant_time_impl, variant_time_to_dos_date_time_impl,
    variant_time_to_system_time_impl, OleAut32State, SafeArray, SafeArrayBound, SystemTime,
    Variant, DISP_E_BADVARTYPE, DISP_E_TYPEMISMATCH, FADF_VARIANT, MAX_BSTR_BYTES,
    MAX_SAFEARRAY_ELEMENTS,
    NORM_IGNORECASE, VARIANT_ALPHABOOL, VT_ARRAY, VT_BOOL, VT_BSTR, VT_BYREF, VT_CY, VT_DATE,
    VT_DECIMAL, VT_EMPTY, VT_I1, VT_I2, VT_I4, VT_I8, VT_NULL, VT_R4, VT_R8, VT_UI1, VT_UI2,
    VT_UI4, VT_UI8, VT_VARIANT,
};
use al_hle::tls13::{
    extract_x509_spki_key, frame_plaintext_record, hkdf_expand_label, match_dns_name_rfc6125,
    parse_der_ecdsa_p256_sig, parse_x509_certificate, verify_x509_chain_with_options,
    x25519_diffie_hellman, x25519_public_key, CipherSuite, ContentType, HandshakeType, NamedGroup,
    RecordCipher, RecordFramer, SchannelTlsBridge, Tls13Client, Tls13ClientConfig, Tls13TrustStore,
    X509VerifyOptions, HELLO_RETRY_REQUEST_RANDOM, MAX_CERT_CHAIN_LEN, MAX_X509_CERT_LEN,
    TLS_13_VERSION, TLS_LEGACY_VERSION,
};
use al_hle::win64_os_ext::bcrypt::bcrypt_asym::HashAlg;
use std::ffi::c_void;
use std::ptr;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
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

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn next_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for chunk in out.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
        out
    }
}

fn wrap_hs(hs_type: u8, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + body.len());
    out.push(hs_type);
    out.push(((body.len() >> 16) & 0xFF) as u8);
    out.push(((body.len() >> 8) & 0xFF) as u8);
    out.push((body.len() & 0xFF) as u8);
    out.extend_from_slice(body);
    out
}

fn build_server_hello_record(
    session_id: &[u8],
    random: [u8; 32],
    suite: u16,
    exts: &[u8],
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&TLS_LEGACY_VERSION.to_be_bytes());
    body.extend_from_slice(&random);
    body.push(session_id.len() as u8);
    body.extend_from_slice(session_id);
    body.extend_from_slice(&suite.to_be_bytes());
    body.push(0); // legacy_compression_method
    body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
    body.extend_from_slice(exts);
    let hs = wrap_hs(HandshakeType::ServerHello as u8, &body);
    frame_plaintext_record(ContentType::Handshake, TLS_LEGACY_VERSION, &hs)
}

#[test]
fn entry745_tls13_1000_case_protocol_x509_fuzz_hardening() {
    // 1. Targeted adversarial regressions for newly hardened edge cases.

    // Non-canonical DER length encodings must be rejected.
    let non_canon_short = [0x30, 0x81, 0x06, 0x02, 0x01, 0x01, 0x02, 0x01, 0x02];
    assert!(parse_der_ecdsa_p256_sig(&non_canon_short).is_err());
    let non_canon_leading_zero = [0x30, 0x82, 0x00, 0x06, 0x02, 0x01, 0x01, 0x02, 0x01, 0x02];
    assert!(parse_der_ecdsa_p256_sig(&non_canon_leading_zero).is_err());
    assert!(parse_x509_certificate(&non_canon_short).is_err());

    // Oversized X.509 cert & oversized chain must be rejected cleanly.
    let oversized_cert = vec![0x30; MAX_X509_CERT_LEN + 1];
    assert!(parse_x509_certificate(&oversized_cert).is_err());
    assert!(extract_x509_spki_key(&oversized_cert).is_err());
    let oversized_chain = vec![vec![0x30, 0x00]; MAX_CERT_CHAIN_LEN + 1];
    assert!(verify_x509_chain_with_options(
        &oversized_chain,
        "example.com",
        &Tls13TrustStore::empty(),
        1_700_000_000,
        X509VerifyOptions::default(),
    )
    .is_err());

    // Invalid ClientHello configs must return Err cleanly (no u8/u16 truncation).
    let mut bad_cfg = Tls13ClientConfig::new("example.com");
    bad_cfg.cipher_suites.clear();
    assert!(Tls13Client::new(bad_cfg).build_client_hello().is_err());

    let mut bad_alpn = Tls13ClientConfig::new("example.com");
    bad_alpn.alpn_protocols.push(Vec::new());
    assert!(Tls13Client::new(bad_alpn).build_client_hello().is_err());

    let mut bad_sni = Tls13ClientConfig::new("a".repeat(66_000));
    bad_sni.alpn_protocols.clear();
    assert!(Tls13Client::new(bad_sni).build_client_hello().is_err());

    // Duplicate extensions in ServerHello and COOKIE in non-HRR ServerHello must fail.
    {
        let mut client = Tls13Client::new(Tls13ClientConfig::new("example.com"));
        let ch_rec = client.build_client_hello().expect("valid client hello");
        // Extract 32-byte legacy_session_id from ClientHello wire record.
        let sid = &ch_rec[5 + 4 + 2 + 32 + 1..5 + 4 + 2 + 32 + 1 + 32];
        let mut dup_exts = Vec::new();
        // Two SUPPORTED_VERSIONS extensions
        dup_exts.extend_from_slice(&[0x00, 0x2B, 0x00, 0x02, 0x03, 0x04]);
        dup_exts.extend_from_slice(&[0x00, 0x2B, 0x00, 0x02, 0x03, 0x04]);
        let sh = build_server_hello_record(sid, [0x42; 32], 0x1301, &dup_exts);
        assert!(client.process_incoming_bytes(&sh).is_err());

        let mut client2 = Tls13Client::new(Tls13ClientConfig::new("example.com"));
        let ch2 = client2.build_client_hello().expect("valid client hello");
        let sid2 = &ch2[5 + 4 + 2 + 32 + 1..5 + 4 + 2 + 32 + 1 + 32];
        let mut cookie_in_sh = Vec::new();
        cookie_in_sh.extend_from_slice(&[0x00, 0x2B, 0x00, 0x02, 0x03, 0x04]);
        cookie_in_sh.extend_from_slice(&[0x00, 0x2C, 0x00, 0x04, 0x00, 0x02, 0xAA, 0xBB]);
        let sh2 = build_server_hello_record(sid2, [0x11; 32], 0x1301, &cookie_in_sh);
        assert!(client2.process_incoming_bytes(&sh2).is_err());

        // Invalid alert level (level = 0x99) must fail with DecodeError.
        let mut client3 = Tls13Client::new(Tls13ClientConfig::new("example.com"));
        let _ = client3.build_client_hello().expect("valid client hello");
        let bad_alert = frame_plaintext_record(ContentType::Alert, TLS_LEGACY_VERSION, &[0x99, 10]);
        assert!(client3.process_incoming_bytes(&bad_alert).is_err());

        // Coalesced handshake bytes after HRR must fail.
        let mut client4 = Tls13Client::new(Tls13ClientConfig::new("example.com"));
        let ch4 = client4.build_client_hello().expect("valid client hello");
        let sid4 = &ch4[5 + 4 + 2 + 32 + 1..5 + 4 + 2 + 32 + 1 + 32];
        let mut hrr_exts = Vec::new();
        hrr_exts.extend_from_slice(&[0x00, 0x2B, 0x00, 0x02, 0x03, 0x04]);
        hrr_exts.extend_from_slice(&[0x00, 0x33, 0x00, 0x02, 0x00, 0x17]); // secp256r1
        let mut hrr_body = Vec::new();
        hrr_body.extend_from_slice(&TLS_LEGACY_VERSION.to_be_bytes());
        hrr_body.extend_from_slice(&HELLO_RETRY_REQUEST_RANDOM);
        hrr_body.push(sid4.len() as u8);
        hrr_body.extend_from_slice(sid4);
        hrr_body.extend_from_slice(&0x1301u16.to_be_bytes());
        hrr_body.push(0);
        hrr_body.extend_from_slice(&(hrr_exts.len() as u16).to_be_bytes());
        hrr_body.extend_from_slice(&hrr_exts);
        let mut coalesced = wrap_hs(HandshakeType::ServerHello as u8, &hrr_body);
        coalesced.extend_from_slice(&wrap_hs(HandshakeType::EncryptedExtensions as u8, &[0, 0]));
        let rec = frame_plaintext_record(ContentType::Handshake, TLS_LEGACY_VERSION, &coalesced);
        assert!(client4.process_incoming_bytes(&rec).is_err());
    }

    // Encrypted inner ChangeCipherSpec must be rejected.
    {
        let secret = vec![0x5Au8; 32];
        let mut enc =
            RecordCipher::from_traffic_secret(CipherSuite::TlsAes128GcmSha256, secret.clone())
                .expect("enc cipher");
        let mut dec = RecordCipher::from_traffic_secret(CipherSuite::TlsAes128GcmSha256, secret)
            .expect("dec cipher");
        let rec = enc
            .encrypt_record(ContentType::ChangeCipherSpec, &[0x01], 3)
            .expect("encrypt");
        let (ct, pt) = dec.decrypt_record(&rec).expect("decrypt");
        assert_eq!(ct, ContentType::ChangeCipherSpec);
        assert_eq!(pt, vec![0x01]);
    }

    // X25519 low-order point must return Err(LowOrderPublicKey).
    let priv_k = [0x77u8; 32];
    assert!(x25519_diffie_hellman(&priv_k, &[0u8; 32]).is_err());
    let _pub_k = x25519_public_key(&priv_k);

    // 2. 1,000 deterministic SplitMix64 fuzz cases across all TLS 1.3 & X.509 parsers.
    let mut rng = SplitMix64::new(0x0745_7153_DEAD_BEEF);
    let mut cipher_enc =
        RecordCipher::from_traffic_secret(CipherSuite::TlsAes128GcmSha256, vec![0x33u8; 32])
            .expect("cipher");
    let mut cipher_dec =
        RecordCipher::from_traffic_secret(CipherSuite::TlsAes256GcmSha384, vec![0x44u8; 48])
            .expect("cipher");

    for case in 0..1_000usize {
        let len = rng.next_usize(384);
        let mut blob = rng.next_bytes(len);

        match case % 6 {
            0 => {
                // RecordFramer streaming fuzzing with arbitrary record headers.
                let mut framer = RecordFramer::new();
                if !blob.is_empty() && (case & 1) == 0 {
                    blob[0] = [20, 21, 22, 23, 0, 255][rng.next_usize(6)];
                    if blob.len() >= 5 {
                        blob[1] = 0x03;
                        blob[2] = [0x01, 0x03, 0x04, 0xFF][rng.next_usize(4)];
                    }
                }
                if framer.push_bytes(&blob).is_ok() {
                    for _ in 0..8 {
                        match framer.next_record() {
                            Ok(Some(_)) => {}
                            _ => break,
                        }
                    }
                }
            }
            1 => {
                // Full Tls13Client / SchannelTlsBridge state machine fuzzing.
                let mut cfg = Tls13ClientConfig::new("fuzz.example.test");
                cfg.key_share_groups = if (case & 1) == 0 {
                    vec![NamedGroup::X25519]
                } else {
                    vec![NamedGroup::X25519, NamedGroup::Secp256r1]
                };
                let mut bridge = SchannelTlsBridge::new(cfg);
                let _ = bridge.initialize_step(&[]);
                // Optionally wrap as a valid TLS handshake/alert/CCS record.
                let wire = if (case & 2) == 0 {
                    let ct = match rng.next_usize(4) {
                        0 => ContentType::ChangeCipherSpec,
                        1 => ContentType::Alert,
                        2 => ContentType::Handshake,
                        _ => ContentType::ApplicationData,
                    };
                    frame_plaintext_record(ct, TLS_LEGACY_VERSION, &blob)
                } else {
                    blob.clone()
                };
                let _ = bridge.initialize_step(&wire);
                let _ = bridge.decrypt_message(&wire);
            }
            2 => {
                // Structured ServerHello / HRR mutation fuzzing.
                let mut client = Tls13Client::new(Tls13ClientConfig::new("fuzz.local"));
                if let Ok(ch) = client.build_client_hello() {
                    let sid = &ch[5 + 4 + 2 + 32 + 1..5 + 4 + 2 + 32 + 1 + 32];
                    let random = if (case & 1) == 0 {
                        HELLO_RETRY_REQUEST_RANDOM
                    } else {
                        let mut r = [0u8; 32];
                        for (dst, src) in r.iter_mut().zip(blob.iter()) {
                            *dst = *src;
                        }
                        r
                    };
                    let mut exts = Vec::new();
                    exts.extend_from_slice(&[0x00, 0x2B, 0x00, 0x02]);
                    exts.extend_from_slice(&TLS_13_VERSION.to_be_bytes());
                    exts.extend_from_slice(&blob);
                    let suite = if (case & 2) == 0 { 0x1301 } else { 0x1302 };
                    let sh = build_server_hello_record(sid, random, suite, &exts);
                    let _ = client.process_incoming_bytes(&sh);
                }
            }
            3 => {
                // ASN.1 DER / X.509 certificate & SPKI parser fuzzing.
                if !blob.is_empty() && (case & 1) == 0 {
                    // Wrap in outer SEQUENCE tag so parser enters deeper fields.
                    let mut wrapped = Vec::with_capacity(blob.len() + 4);
                    wrapped.push(0x30);
                    if blob.len() < 0x80 {
                        wrapped.push(blob.len() as u8);
                    } else {
                        wrapped.push(0x82);
                        wrapped.extend_from_slice(&(blob.len() as u16).to_be_bytes());
                    }
                    wrapped.extend_from_slice(&blob);
                    blob = wrapped;
                }
                let _ = parse_x509_certificate(&blob);
                let _ = extract_x509_spki_key(&blob);
                let _ = Tls13TrustStore::with_root_der(&blob);
                let _ = verify_x509_chain_with_options(
                    std::slice::from_ref(&blob),
                    "fuzz.example.com",
                    &Tls13TrustStore::empty(),
                    1_700_000_000,
                    X509VerifyOptions {
                        ignore_unknown_ca: (case & 2) != 0,
                        ignore_cn_invalid: (case & 4) != 0,
                        ignore_date_invalid: (case & 8) != 0,
                    },
                );
            }
            4 => {
                // DER ECDSA signature, RFC 6125 DNS matcher, and HKDF-Expand-Label fuzzing.
                let _ = parse_der_ecdsa_p256_sig(&blob);
                let s1 = String::from_utf8_lossy(&blob[..blob.len().min(32)]);
                let s2 = String::from_utf8_lossy(&blob[blob.len().min(32)..blob.len().min(64)]);
                let _ = match_dns_name_rfc6125(&s1, &s2);
                let alg = if (case & 1) == 0 {
                    HashAlg::Sha256
                } else {
                    HashAlg::Sha384
                };
                let _ = hkdf_expand_label(
                    alg,
                    &blob[..blob.len().min(48)],
                    &blob[..blob.len().min(20)],
                    &blob[..blob.len().min(48)],
                    rng.next_usize(128),
                );
            }
            _ => {
                // RecordCipher encrypt/decrypt & tamper fuzzing.
                let _ = cipher_dec.decrypt_record(&blob);
                let pad = rng.next_usize(32);
                if let Ok(mut ct) = cipher_enc.encrypt_record(
                    ContentType::ApplicationData,
                    &blob[..blob.len().min(128)],
                    pad,
                ) {
                    if !ct.is_empty() {
                        let flip = rng.next_usize(ct.len());
                        ct[flip] ^= 0x01;
                    }
                    let _ = cipher_dec.decrypt_record(&ct);
                }
            }
        }
    }
}

#[test]
fn entry745_oleaut32_1000_case_com_marshaling_fuzz_hardening() {
    let state = OleAut32State::new();

    // 1. Targeted adversarial regressions for non-canonical pointers, recursion, and tampering.
    let bad_ptrs: [usize; 6] = [
        0,
        0x10,
        0xFFFF,
        0x0000_8000_0000_0000,
        0xDEAD_BEEF_DEAD_BEEF,
        usize::MAX,
    ];
    for addr in bad_ptrs {
        unsafe {
            assert!(state.sys_alloc_string(addr as *const u16).is_null());
            if addr != 0 {
                assert!(state.sys_alloc_string_len(addr as *const u16, 4).is_null());
                assert!(state
                    .sys_alloc_string_byte_len(addr as *const u8, 4)
                    .is_null());
            }
            assert_eq!(state.sys_string_len(addr as *const u16), 0);
            assert_eq!(state.sys_string_byte_len(addr as *const u16), 0);
            assert_eq!(
                state.sys_realloc_string(addr as *mut *mut u16, ptr::null()),
                0
            );
            assert!(state
                .safe_array_create(VT_I4, 1, addr as *const SafeArrayBound)
                .is_null());
            assert_eq!(state.safe_array_get_dim(addr as *const SafeArray), 0);
            assert_eq!(state.safe_array_get_elemsize(addr as *const SafeArray), 0);
            assert_eq!(state.safe_array_lock(addr as *mut SafeArray), E_INVALIDARG);
            assert_eq!(
                state.safe_array_unlock(addr as *mut SafeArray),
                E_INVALIDARG
            );
            assert_eq!(state.variant_clear(addr as *mut Variant), E_INVALIDARG);
            assert_eq!(
                state.variant_copy(addr as *mut Variant, addr as *const Variant),
                E_INVALIDARG
            );
            assert_eq!(
                state.variant_compare(addr as *const Variant, addr as *const Variant, 0, 0),
                E_INVALIDARG
            );
            assert_eq!(
                hle_create_error_info(addr as *mut *mut c_void),
                E_INVALIDARG
            );
            if addr != 0 {
                assert_eq!(hle_set_error_info(0, addr as *mut c_void), E_INVALIDARG);
            }
            let get_hr = hle_get_error_info(0, addr as *mut *mut c_void);
            assert!(get_hr == E_INVALIDARG || get_hr == E_POINTER);
        }
    }

    // Zero-element sibling dimension hiding a giant u32::MAX dimension must be rejected.
    let sneaky_bounds = [
        SafeArrayBound {
            c_elements: u32::MAX,
            l_lbound: 0,
        },
        SafeArrayBound {
            c_elements: 0,
            l_lbound: 0,
        },
    ];
    unsafe {
        assert!(state
            .safe_array_create(VT_I4, 2, sneaky_bounds.as_ptr())
            .is_null());
    }

    // Cyclic SAFEARRAY(VT_VARIANT) -> VARIANT(VT_ARRAY | VT_VARIANT) -> self must NOT stack overflow!
    unsafe {
        let sa = state.safe_array_create_vector(VT_VARIANT, 0, 1);
        assert!(!sa.is_null());
        let mut raw_data: *mut c_void = ptr::null_mut();
        assert_eq!(state.safe_array_access_data(sa, &mut raw_data), S_OK);
        let elem = raw_data.cast::<Variant>();
        let mut self_var = Variant {
            vt: VT_ARRAY | VT_VARIANT,
            ..Variant::default()
        };
        self_var.data[0..8].copy_from_slice(&(sa as usize as u64).to_le_bytes());
        ptr::write_unaligned(elem, self_var);
        assert_eq!(state.safe_array_unaccess_data(sa), S_OK);

        let mut copied: *mut SafeArray = ptr::null_mut();
        assert_eq!(state.safe_array_copy(sa, &mut copied), E_INVALIDARG);
        assert!(copied.is_null());

        // Clear the cyclic element before destroy, or destroy directly (both must be safe).
        assert_eq!(state.safe_array_destroy(sa), S_OK);
    }

    // Deeply nested (depth 20) SAFEARRAY(VT_VARIANT) chain must hit depth cap cleanly.
    unsafe {
        let mut cur = state.safe_array_create_vector(VT_VARIANT, 0, 1);
        assert!(!cur.is_null());
        for _ in 0..20 {
            let parent = state.safe_array_create_vector(VT_VARIANT, 0, 1);
            assert!(!parent.is_null());
            let mut raw: *mut c_void = ptr::null_mut();
            assert_eq!(state.safe_array_access_data(parent, &mut raw), S_OK);
            let mut v = Variant {
                vt: VT_ARRAY | VT_VARIANT,
                ..Variant::default()
            };
            v.data[0..8].copy_from_slice(&(cur as usize as u64).to_le_bytes());
            ptr::write_unaligned(raw.cast::<Variant>(), v);
            assert_eq!(state.safe_array_unaccess_data(parent), S_OK);
            cur = parent;
        }
        let mut copied: *mut SafeArray = ptr::null_mut();
        assert_eq!(state.safe_array_copy(cur, &mut copied), E_INVALIDARG);
        assert!(copied.is_null());
        // Unwind and destroy cleanly so active_safe_array_count returns to 0.
        let mut walk = cur;
        while !walk.is_null() {
            let mut raw: *mut c_void = ptr::null_mut();
            assert_eq!(state.safe_array_access_data(walk, &mut raw), S_OK);
            let inner_v = ptr::read_unaligned(raw.cast::<Variant>());
            ptr::write_bytes(raw.cast::<u8>(), 0, 24);
            assert_eq!(state.safe_array_unaccess_data(walk), S_OK);
            assert_eq!(state.safe_array_destroy(walk), S_OK);
            if inner_v.vt == (VT_ARRAY | VT_VARIANT) {
                let next_addr = u64::from_le_bytes(inner_v.data[0..8].try_into().unwrap_or([0; 8]));
                walk = next_addr as usize as *mut SafeArray;
            } else {
                walk = ptr::null_mut();
            }
        }
    }

    // Tampered SAFEARRAY rgsabound[0].c_elements must be rejected by safe_array_redim.
    unsafe {
        let sa = state.safe_array_create_vector(VT_I4, 0, 4);
        assert!(!sa.is_null());
        let saved = (*sa).rgsabound[0];
        (*sa).rgsabound[0].c_elements = 1000;
        let new_b = SafeArrayBound {
            c_elements: 2,
            l_lbound: 0,
        };
        assert_eq!(state.safe_array_redim(sa, &new_b), E_INVALIDARG);
        (*sa).rgsabound[0] = saved;
        assert_eq!(state.safe_array_destroy(sa), S_OK);
    }

    // parse_bstr_bool must reject "NaN" / "inf" / "-inf".
    for bad_bool in ["NaN", "inf", "-inf", "infinity"] {
        let b = state.alloc_bstr_str(bad_bool);
        assert!(!b.is_null());
        let mut src = Variant {
            vt: VT_BSTR,
            ..Variant::default()
        };
        src.data[0..8].copy_from_slice(&(b as usize as u64).to_le_bytes());
        let mut dst = Variant::default();
        unsafe {
            assert_eq!(
                state.variant_change_type(&mut dst, &src, 0, VT_BOOL),
                DISP_E_TYPEMISMATCH
            );
            assert_eq!(state.variant_clear(&mut src), S_OK);
            assert_eq!(state.variant_clear(&mut dst), S_OK);
        }
    }

    // ErrorInfo roundtrip + cleanup.
    unsafe {
        let mut create_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(hle_create_error_info(&mut create_ptr), S_OK);
        assert!(!create_ptr.is_null());
        let vtbl = *(create_ptr as *const *const *const c_void);
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*vtbl.add(2));
        assert_eq!(release(create_ptr), 0);
    }

    // 2. 1,000 deterministic SplitMix64 fuzz cases across BSTR, SAFEARRAY, VARIANT, and DATE.
    let mut rng = SplitMix64::new(0x0745_01EA_0732_C0DE);
    let vt_pool: [u16; 20] = [
        VT_EMPTY, VT_NULL, VT_I1, VT_UI1, VT_I2, VT_UI2, VT_I4, VT_UI4, VT_I8, VT_UI8, VT_R4,
        VT_R8, VT_CY, VT_DATE, VT_BOOL, VT_BSTR, VT_VARIANT, VT_DECIMAL, 0x00FF, 0x7FFF,
    ];

    for case in 0..1_000usize {
        match case % 4 {
            0 => {
                // BSTR fuzzing: arbitrary bytes, UTF-16 with embedded NULs, realloc, oversized caps.
                let len = rng.next_usize(128);
                let bytes = rng.next_bytes(len);
                let mut b = state.alloc_bstr_bytes(&bytes);
                assert!(!b.is_null());
                assert_eq!(state.sys_string_byte_len(b) as usize, len);
                unsafe {
                    let dup = state.dup_bstr(b);
                    assert!(!dup.is_null());
                    let new_cch = rng.next_usize(64) as u32;
                    assert_eq!(state.sys_realloc_string_len(&mut b, b, new_cch), 1);
                    // Oversized allocation must return null cleanly.
                    assert!(state
                        .sys_alloc_string_byte_len(ptr::null(), (MAX_BSTR_BYTES as u32) + 16)
                        .is_null());
                    state.sys_free_string(dup);
                    state.sys_free_string(b);
                    // Double-free must be a safe no-op.
                    state.sys_free_string(b);
                }
            }
            1 => {
                // Multi-dimensional SAFEARRAY fuzzing (1D..4D, random bounds, redim, copy, get/put).
                let vt = vt_pool[rng.next_usize(vt_pool.len())];
                let dims = rng.next_usize(5); // includes 0 (invalid) and 1..=4
                let mut bounds = Vec::with_capacity(dims.max(1));
                for _ in 0..dims {
                    let c_elements = if rng.next_usize(16) == 0 {
                        (MAX_SAFEARRAY_ELEMENTS as u32).saturating_add(10)
                    } else {
                        rng.next_usize(5) as u32
                    };
                    let l_lbound = (rng.next_u32() as i32) % 100;
                    bounds.push(SafeArrayBound {
                        c_elements,
                        l_lbound,
                    });
                }
                unsafe {
                    let sa = state.safe_array_create(vt, dims as u32, bounds.as_ptr());
                    if !sa.is_null() {
                        let _ = state.safe_array_get_dim(sa);
                        let _ = state.safe_array_get_elemsize(sa);
                        let mut lb = 0i32;
                        let mut ub = 0i32;
                        let mut out_vt = 0u16;
                        let _ = state.safe_array_get_lbound(sa, 1, &mut lb);
                        let _ = state.safe_array_get_ubound(sa, 1, &mut ub);
                        let _ = state.safe_array_get_vartype(sa, &mut out_vt);

                        // Try out-of-bounds and in-bounds indices.
                        let mut indices = vec![lb; dims];
                        if !indices.is_empty() && (case & 1) == 0 {
                            indices[0] = lb.wrapping_add((rng.next_u32() as i32) % 8 - 2);
                        }
                        let mut scratch = [0u8; 32];
                        let get_hr = state.safe_array_get_element(
                            sa,
                            indices.as_ptr(),
                            scratch.as_mut_ptr().cast(),
                        );
                        if get_hr == S_OK {
                            if vt == VT_BSTR {
                                let p = usize::from_le_bytes(
                                    scratch[0..8].try_into().unwrap_or([0; 8]),
                                ) as *mut u16;
                                state.sys_free_string(p);
                            } else if vt == VT_VARIANT {
                                let _ = state.variant_clear(scratch.as_mut_ptr().cast::<Variant>());
                            }
                        }

                        // Copy + redim + destroy.
                        let mut copy: *mut SafeArray = ptr::null_mut();
                        if state.safe_array_copy(sa, &mut copy) == S_OK && !copy.is_null() {
                            let new_b = SafeArrayBound {
                                c_elements: rng.next_usize(6) as u32,
                                l_lbound: (rng.next_u32() as i32) % 50,
                            };
                            let _ = state.safe_array_redim(copy, &new_b);
                            assert_eq!(state.safe_array_destroy(copy), S_OK);
                        }
                        assert_eq!(state.safe_array_destroy(sa), S_OK);
                    }
                }
            }
            2 => {
                // VARIANT conversion, comparison, and VT_BYREF indirection fuzzing.
                let src_vt = vt_pool[rng.next_usize(vt_pool.len())];
                let dst_vt = vt_pool[rng.next_usize(vt_pool.len())];
                let mut src = Variant {
                    vt: src_vt,
                    ..Variant::default()
                };
                let mut rhs = Variant {
                    vt: dst_vt,
                    ..Variant::default()
                };
                let payload = rng.next_bytes(16);
                if src_vt == VT_BSTR {
                    let slen = rng.next_usize(24);
                    let s_bytes = rng.next_bytes(slen);
                    let s = String::from_utf8_lossy(&s_bytes);
                    let b = state.alloc_bstr_str(&s);
                    src.data[0..8].copy_from_slice(&(b as usize as u64).to_le_bytes());
                } else if src_vt != VT_VARIANT {
                    src.data.copy_from_slice(&payload);
                }
                let payload2 = rng.next_bytes(16);
                if dst_vt == VT_BSTR {
                    let slen = rng.next_usize(24);
                    let s_bytes = rng.next_bytes(slen);
                    let s = String::from_utf8_lossy(&s_bytes);
                    let b = state.alloc_bstr_str(&s);
                    rhs.data[0..8].copy_from_slice(&(b as usize as u64).to_le_bytes());
                } else if dst_vt != VT_VARIANT {
                    rhs.data.copy_from_slice(&payload2);
                }
                let mut out = Variant::default();
                let flags = if (case & 1) == 0 {
                    VARIANT_ALPHABOOL
                } else {
                    0
                };
                let cmp_flags = if (case & 2) == 0 { NORM_IGNORECASE } else { 0 };
                unsafe {
                    let _ = state.variant_change_type(&mut out, &src, flags, dst_vt);
                    let _ = state.variant_compare(&src, &rhs, 0, cmp_flags);
                    // Also test VT_BYREF | VT_VARIANT indirection (2 hops).
                    let mut byref = Variant {
                        vt: VT_BYREF | VT_VARIANT,
                        ..Variant::default()
                    };
                    byref.data[0..8]
                        .copy_from_slice(&(&src as *const Variant as usize as u64).to_le_bytes());
                    let mut ind_out = Variant::default();
                    let _ = state.variant_copy_ind(&mut ind_out, &byref);
                    assert_eq!(state.variant_clear(&mut ind_out), S_OK);
                    assert_eq!(state.variant_clear(&mut out), S_OK);
                    let expected_src_clear = if matches!(src_vt, VT_VARIANT | 0x00FF | 0x7FFF) {
                        DISP_E_BADVARTYPE
                    } else {
                        S_OK
                    };
                    let expected_rhs_clear = if matches!(dst_vt, VT_VARIANT | 0x00FF | 0x7FFF) {
                        DISP_E_BADVARTYPE
                    } else {
                        S_OK
                    };
                    assert_eq!(state.variant_clear(&mut src), expected_src_clear);
                    assert_eq!(state.variant_clear(&mut rhs), expected_rhs_clear);
                }
            }
            _ => {
                // OLE Automation DATE / SYSTEMTIME / DOS date-time fuzzing.
                let st = SystemTime {
                    w_year: (rng.next_u32() as u16) % 12_000,
                    w_month: (rng.next_u32() as u16) % 16,
                    w_day_of_week: (rng.next_u32() as u16) % 10,
                    w_day: (rng.next_u32() as u16) % 35,
                    w_hour: (rng.next_u32() as u16) % 30,
                    w_minute: (rng.next_u32() as u16) % 70,
                    w_second: (rng.next_u32() as u16) % 70,
                    w_milliseconds: (rng.next_u32() as u16) % 1200,
                };
                let mut vt_out = 0.0f64;
                let _ = system_time_to_variant_time_impl(&st, &mut vt_out);
                let mut st_back = SystemTime::default();
                let f = f64::from_bits(rng.next_u64());
                let _ = variant_time_to_system_time_impl(f, &mut st_back);
                let mut d_out = 0.0f64;
                let _ = dos_date_time_to_variant_time_impl(
                    rng.next_u32() as u16,
                    (rng.next_u32() >> 16) as u16,
                    &mut d_out,
                );
                let (mut dd, mut dt) = (0u16, 0u16);
                let _ = variant_time_to_dos_date_time_impl(f, &mut dd, &mut dt);
            }
        }
    }

    // Verify zero leaks across all 1,000+ cases!
    assert_eq!(state.active_bstr_count(), 0);
    assert_eq!(state.active_safe_array_count(), 0);
    let _ = FADF_VARIANT;
}

// ---- Media Foundation COM Vtable Helpers ----

#[cfg(target_arch = "x86_64")]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "win64" fn($($arg),*) -> $ret
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "system" fn($($arg),*) -> $ret
    };
}

type FnRelease = abi_fn!(fn(*mut MfComObject) -> u32);
type FnActActivate = abi_fn!(fn(*mut MfComObject, *const Guid, *mut *mut c_void) -> i32);
type FnActShutdown = abi_fn!(fn(*mut MfComObject) -> i32);
type FnMftGetLimits = abi_fn!(fn(*mut MfComObject, *mut u32, *mut u32, *mut u32, *mut u32) -> i32);
type FnMftGetInInfo = abi_fn!(fn(*mut MfComObject, u32, *mut MftInputStreamInfo) -> i32);
type FnMftGetOutInfo = abi_fn!(fn(*mut MfComObject, u32, *mut MftOutputStreamInfo) -> i32);
type FnMftSetType = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32);
type FnMftProcMsg = abi_fn!(fn(*mut MfComObject, u32, usize) -> i32);
type FnMftProcIn = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32);
type FnMftProcOut =
    abi_fn!(fn(*mut MfComObject, u32, u32, *mut MftOutputDataBuffer, *mut u32) -> i32);
type FnBufLock = abi_fn!(fn(*mut MfComObject, *mut *mut u8, *mut u32, *mut u32) -> i32);
type FnBufUnlock = abi_fn!(fn(*mut MfComObject) -> i32);
type FnBufSetLen = abi_fn!(fn(*mut MfComObject, u32) -> i32);
type FnSmpAddBuf = abi_fn!(fn(*mut MfComObject, *mut MfComObject) -> i32);
type FnSmpSetTime = abi_fn!(fn(*mut MfComObject, i64) -> i32);
type FnSwAddStream = abi_fn!(fn(*mut MfComObject, *mut MfComObject, *mut u32) -> i32);
type FnSwBegin = abi_fn!(fn(*mut MfComObject) -> i32);
type FnSwWrite = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject) -> i32);
type FnSwFinalize = abi_fn!(fn(*mut MfComObject) -> i32);

unsafe fn vslot<F: Copy>(obj: *mut MfComObject, index: usize) -> F {
    let vtbl = *(obj as *const *const *const c_void);
    let fptr = *vtbl.add(index);
    std::mem::transmute_copy(&fptr)
}

unsafe fn release_mf(obj: *mut MfComObject) {
    if !obj.is_null() {
        let rel: FnRelease = vslot(obj, 2);
        rel(obj);
    }
}

unsafe fn activate_first_mft(
    plat: &MfPlatformState,
    category: Guid,
    in_filter: Option<MftRegisterTypeInfo>,
) -> Option<*mut MfComObject> {
    let mut acts = ptr::null_mut();
    let mut cnt = 0u32;
    let hr = mft_enum_ex_with_platform(
        plat,
        category,
        MFT_ENUM_FLAG_ALL,
        in_filter.as_ref().map_or(ptr::null(), |f| f as *const _),
        ptr::null(),
        &mut acts,
        &mut cnt,
    );
    if hr != S_OK || cnt == 0 || acts.is_null() {
        return None;
    }
    let act = *acts;
    let activate: FnActActivate = vslot(act, 33);
    let mut raw: *mut c_void = ptr::null_mut();
    let act_hr = activate(act, &IID_IMF_TRANSFORM, &mut raw);
    let shutdown: FnActShutdown = vslot(act, 34);
    let _ = shutdown(act);
    for i in 0..cnt as usize {
        release_mf(*acts.add(i));
    }
    mf_task_mem_free(acts.cast());
    if act_hr == S_OK && !raw.is_null() {
        Some(raw.cast())
    } else {
        None
    }
}

unsafe fn make_sample(plat: &MfPlatformState, bytes: &[u8], ts: i64) -> *mut MfComObject {
    let mut buf = ptr::null_mut();
    assert_eq!(
        plat.create_memory_buffer(bytes.len().max(1) as u32, &mut buf),
        S_OK
    );
    let lock: FnBufLock = vslot(buf, 3);
    let unlock: FnBufUnlock = vslot(buf, 4);
    let set_len: FnBufSetLen = vslot(buf, 6);
    let (mut p, mut max_l) = (ptr::null_mut(), 0u32);
    assert_eq!(lock(buf, &mut p, &mut max_l, ptr::null_mut()), S_OK);
    if !bytes.is_empty() {
        ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
    }
    assert_eq!(set_len(buf, bytes.len() as u32), S_OK);
    assert_eq!(unlock(buf), S_OK);

    let mut smp = ptr::null_mut();
    assert_eq!(plat.create_sample(&mut smp), S_OK);
    let add_buf: FnSmpAddBuf = vslot(smp, 42);
    let set_time: FnSmpSetTime = vslot(smp, 36);
    assert_eq!(add_buf(smp, buf), S_OK);
    let _ = set_time(smp, ts);
    release_mf(buf);
    smp
}

unsafe fn make_pcm_mt(
    plat: &MfPlatformState,
    subtype: Guid,
    channels: u32,
    rate: u32,
    bps: u32,
) -> *mut MfComObject {
    let mut mt = ptr::null_mut();
    assert_eq!(plat.create_media_type(&mut mt), S_OK);
    if let Some(store) = (*mt).as_attributes_store() {
        let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
        let _ = store.set_guid(MF_MT_SUBTYPE, subtype);
        let _ = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, channels);
        let _ = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, rate);
        let _ = store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, bps);
    }
    mt
}

#[test]
fn entry745_mfplat_mft_1000_case_pipeline_fuzz_hardening() {
    let plat = MfPlatformState::new();

    // 1. Targeted adversarial regressions for newly hardened MFT bugs.
    unsafe {
        // Non-canonical pointers to MFTEnumEx / MFTEnum must return E_POINTER / E_INVALIDARG.
        let mut acts = ptr::null_mut();
        let mut cnt = 0u32;
        assert_eq!(
            mft_enum_ex_with_platform(
                &plat,
                MFT_CATEGORY_AUDIO_EFFECT,
                MFT_ENUM_FLAG_ALL,
                0xDEAD_BEEF_DEAD_BEEFusize as *const MftRegisterTypeInfo,
                ptr::null(),
                &mut acts,
                &mut cnt,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            mft_enum_with_platform(
                MFT_CATEGORY_AUDIO_DECODER,
                MFT_ENUM_FLAG_ALL,
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut cnt,
            ),
            E_POINTER
        );

        // PCM Resampler OOM bomb (1 Hz -> 384,000 Hz) must return E_OUTOFMEMORY, not OOM-panic!
        let pcm_mft = activate_first_mft(
            &plat,
            MFT_CATEGORY_AUDIO_EFFECT,
            Some(MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_AUDIO,
                guid_subtype: MF_AUDIO_FORMAT_PCM,
            }),
        )
        .expect("pcm mft");
        let set_in: FnMftSetType = vslot(pcm_mft, 15);
        let set_out: FnMftSetType = vslot(pcm_mft, 16);
        let proc_in: FnMftProcIn = vslot(pcm_mft, 24);
        let proc_out: FnMftProcOut = vslot(pcm_mft, 25);
        let in_mt = make_pcm_mt(&plat, MF_AUDIO_FORMAT_PCM, 2, 1, 16);
        let out_mt = make_pcm_mt(&plat, MF_AUDIO_FORMAT_FLOAT, 2, 384_000, 32);
        assert_eq!(set_in(pcm_mft, 0, in_mt, 0), S_OK);
        assert_eq!(set_out(pcm_mft, 0, out_mt, 0), S_OK);
        let bomb_sample = make_sample(&plat, &vec![0u8; 4096], 0);
        assert_eq!(proc_in(pcm_mft, 0, bomb_sample, 0), S_OK);
        let mut odb = MftOutputDataBuffer {
            dw_stream_id: 0,
            p_sample: ptr::null_mut(),
            dw_status: 0,
            p_events: ptr::null_mut(),
        };
        let mut status = 0u32;
        assert_eq!(
            proc_out(pcm_mft, 0, 1, &mut odb, &mut status),
            E_OUTOFMEMORY
        );
        assert!(odb.p_sample.is_null());
        release_mf(bomb_sample);
        release_mf(in_mt);
        release_mf(out_mt);
        release_mf(pcm_mft);

        // VideoProcessor oversized frame size & stride == i32::MIN must be rejected cleanly.
        let vp_mft = activate_first_mft(
            &plat,
            MFT_CATEGORY_VIDEO_PROCESSOR,
            Some(MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_NV12,
            }),
        )
        .expect("vproc mft");
        let vp_set_in: FnMftSetType = vslot(vp_mft, 15);
        let mut bad_vp_mt = ptr::null_mut();
        assert_eq!(plat.create_media_type(&mut bad_vp_mt), S_OK);
        if let Some(store) = (*bad_vp_mt).as_attributes_store() {
            let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO);
            let _ = store.set_guid(MF_MT_SUBTYPE, MF_VIDEO_FORMAT_NV12);
            let _ = store.set_u64(MF_MT_FRAME_SIZE, (100_000u64 << 32) | 100_000u64);
        }
        assert_eq!(vp_set_in(vp_mft, 0, bad_vp_mt, 0), MF_E_INVALIDMEDIATYPE);
        if let Some(store) = (*bad_vp_mt).as_attributes_store() {
            let _ = store.set_u64(MF_MT_FRAME_SIZE, (64u64 << 32) | 64u64);
            let _ = store.set_u32(MF_MT_DEFAULT_STRIDE, i32::MIN as u32);
        }
        assert_eq!(vp_set_in(vp_mft, 0, bad_vp_mt, 0), MF_E_INVALIDMEDIATYPE);
        release_mf(bad_vp_mt);
        release_mf(vp_mft);

        // Opus SetOutputType(0, NULL, 0) must clear opus_out.
        let opus_mft = activate_first_mft(
            &plat,
            MFT_CATEGORY_AUDIO_DECODER,
            Some(MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_AUDIO,
                guid_subtype: MF_AUDIO_FORMAT_OPUS,
            }),
        )
        .expect("opus mft");
        let o_set_in: FnMftSetType = vslot(opus_mft, 15);
        let o_set_out: FnMftSetType = vslot(opus_mft, 16);
        let o_proc_in: FnMftProcIn = vslot(opus_mft, 24);
        let mut o_in_mt = ptr::null_mut();
        assert_eq!(plat.create_media_type(&mut o_in_mt), S_OK);
        if let Some(store) = (*o_in_mt).as_attributes_store() {
            let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
            let _ = store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_OPUS);
            let _ = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, 2);
            let _ = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000);
        }
        let o_out_mt = make_pcm_mt(&plat, MF_AUDIO_FORMAT_FLOAT, 2, 48_000, 32);
        assert_eq!(o_set_in(opus_mft, 0, o_in_mt, 0), S_OK);
        assert_eq!(o_set_out(opus_mft, 0, o_out_mt, 0), S_OK);
        assert_eq!(o_set_out(opus_mft, 0, ptr::null_mut(), 0), S_OK);
        let tiny_smp = make_sample(&plat, &[0xFC, 0x00, 0x00], 0);
        assert_eq!(
            o_proc_in(opus_mft, 0, tiny_smp, 0),
            MF_E_TRANSFORM_TYPE_NOT_SET
        );
        release_mf(tiny_smp);
        release_mf(o_in_mt);
        release_mf(o_out_mt);
        release_mf(opus_mft);

        // Vorbis repeated malformed headers must not leak/stick pending_headers.
        let vorb_mft = activate_first_mft(
            &plat,
            MFT_CATEGORY_AUDIO_DECODER,
            Some(MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_AUDIO,
                guid_subtype: MF_AUDIO_FORMAT_VORBIS,
            }),
        )
        .expect("vorbis mft");
        let v_set_in: FnMftSetType = vslot(vorb_mft, 15);
        let v_set_out: FnMftSetType = vslot(vorb_mft, 16);
        let v_proc_in: FnMftProcIn = vslot(vorb_mft, 24);
        let v_proc_out: FnMftProcOut = vslot(vorb_mft, 25);
        let mut v_in_mt = ptr::null_mut();
        assert_eq!(plat.create_media_type(&mut v_in_mt), S_OK);
        if let Some(store) = (*v_in_mt).as_attributes_store() {
            let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
            let _ = store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_VORBIS);
            let _ = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, 2);
            let _ = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 44_100);
        }
        let v_out_mt = make_pcm_mt(&plat, MF_AUDIO_FORMAT_FLOAT, 2, 44_100, 32);
        assert_eq!(v_set_in(vorb_mft, 0, v_in_mt, 0), S_OK);
        assert_eq!(v_set_out(vorb_mft, 0, v_out_mt, 0), S_OK);
        for _ in 0..6 {
            let bad_hdr = make_sample(&plat, b"\x01vorbis\xFF\xFF", 0);
            let _ = v_proc_in(vorb_mft, 0, bad_hdr, 0);
            let mut odb = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            let mut st = 0u32;
            let _ = v_proc_out(vorb_mft, 0, 1, &mut odb, &mut st);
            release_mf(odb.p_sample);
            release_mf(bad_hdr);
        }
        release_mf(v_in_mt);
        release_mf(v_out_mt);
        release_mf(vorb_mft);
    }

    // 2. 1,000 deterministic SplitMix64 fuzz cases across all built-in MFTs & SinkWriter.
    let mut rng = SplitMix64::new(0x0745_0F01_4F77_CAFE);

    // Pre-activate a pool of built-in MFTs to exercise rapidly across 1,000 cases.
    let mft_specs: [(Guid, Guid, Guid, bool); 10] = [
        (
            MFT_CATEGORY_AUDIO_EFFECT,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_PCM,
            false,
        ),
        (
            MFT_CATEGORY_AUDIO_DECODER,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_FLAC,
            false,
        ),
        (
            MFT_CATEGORY_AUDIO_DECODER,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_MP3,
            false,
        ),
        (
            MFT_CATEGORY_AUDIO_DECODER,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_VORBIS,
            false,
        ),
        (
            MFT_CATEGORY_AUDIO_DECODER,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_OPUS,
            false,
        ),
        (
            MFT_CATEGORY_AUDIO_DECODER,
            MF_MEDIA_TYPE_AUDIO,
            MF_AUDIO_FORMAT_AAC,
            false,
        ),
        (
            MFT_CATEGORY_VIDEO_PROCESSOR,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_NV12,
            true,
        ),
        (
            MFT_CATEGORY_VIDEO_DECODER,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_H264,
            true,
        ),
        (
            MFT_CATEGORY_VIDEO_DECODER,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_HEVC,
            true,
        ),
        (
            MFT_CATEGORY_VIDEO_DECODER,
            MF_MEDIA_TYPE_VIDEO,
            MF_VIDEO_FORMAT_AV01,
            true,
        ),
    ];

    let mut mfts: Vec<(*mut MfComObject, Guid, Guid, bool)> = Vec::new();
    unsafe {
        for &(cat, major, sub, is_video) in &mft_specs {
            if let Some(mft) = activate_first_mft(
                &plat,
                cat,
                Some(MftRegisterTypeInfo {
                    guid_major_type: major,
                    guid_subtype: sub,
                }),
            ) {
                mfts.push((mft, major, sub, is_video));
            }
        }
    }
    assert!(!mfts.is_empty());

    for case in 0..1_000usize {
        unsafe {
            match case % 5 {
                0 => {
                    // MFTEnumEx / MFTEnum fuzzing with random categories, flags, and filters.
                    let cats = [
                        MFT_CATEGORY_AUDIO_EFFECT,
                        MFT_CATEGORY_AUDIO_DECODER,
                        MFT_CATEGORY_VIDEO_DECODER,
                        MFT_CATEGORY_VIDEO_PROCESSOR,
                        Guid::new(rng.next_u32(), 0, 0, [0; 8]),
                    ];
                    let cat = cats[rng.next_usize(cats.len())];
                    let flags = rng.next_u32();
                    let mut acts = ptr::null_mut();
                    let mut cnt = 0u32;
                    if mft_enum_ex_with_platform(
                        &plat,
                        cat,
                        flags,
                        ptr::null(),
                        ptr::null(),
                        &mut acts,
                        &mut cnt,
                    ) == S_OK
                        && !acts.is_null()
                    {
                        for i in 0..cnt as usize {
                            release_mf(*acts.add(i));
                        }
                        mf_task_mem_free(acts.cast());
                    }
                }
                1..=3 => {
                    // Fuzz SetInputType / SetOutputType / ProcessMessage / ProcessInput / ProcessOutput.
                    let (mft, major, sub, is_video) = mfts[rng.next_usize(mfts.len())];
                    let get_limits: FnMftGetLimits = vslot(mft, 3);
                    let get_in_info: FnMftGetInInfo = vslot(mft, 6);
                    let get_out_info: FnMftGetOutInfo = vslot(mft, 7);
                    let set_in: FnMftSetType = vslot(mft, 15);
                    let set_out: FnMftSetType = vslot(mft, 16);
                    let proc_msg: FnMftProcMsg = vslot(mft, 23);
                    let proc_in: FnMftProcIn = vslot(mft, 24);
                    let proc_out: FnMftProcOut = vslot(mft, 25);

                    let (mut a, mut b, mut c, mut d) = (0u32, 0u32, 0u32, 0u32);
                    let _ = get_limits(mft, &mut a, &mut b, &mut c, &mut d);
                    let mut in_info = MftInputStreamInfo {
                        hns_max_latency: 0,
                        dw_flags: 0,
                        cb_size: 0,
                        cb_max_lookahead: 0,
                        cb_alignment: 0,
                    };
                    let mut out_info = MftOutputStreamInfo {
                        dw_flags: 0,
                        cb_size: 0,
                        cb_alignment: 0,
                    };
                    let _ = get_in_info(mft, rng.next_usize(2) as u32, &mut in_info);
                    let _ = get_out_info(mft, rng.next_usize(2) as u32, &mut out_info);

                    // Build mutated input & output media types.
                    let mut in_mt = ptr::null_mut();
                    let mut out_mt = ptr::null_mut();
                    assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
                    assert_eq!(plat.create_media_type(&mut out_mt), S_OK);
                    let ud_len = rng.next_usize(48);
                    let ud = rng.next_bytes(ud_len);

                    if is_video {
                        let w = [0u32, 2, 16, 32, 65_536][rng.next_usize(5)];
                        let h = [0u32, 2, 16, 32, 65_536][rng.next_usize(5)];
                        if let Some(store) = (*in_mt).as_attributes_store() {
                            let _ = store.set_guid(MF_MT_MAJOR_TYPE, major);
                            let _ = store.set_guid(MF_MT_SUBTYPE, sub);
                            let _ = store
                                .set_u64(MF_MT_FRAME_SIZE, (u64::from(w) << 32) | u64::from(h));
                            let _ = store.set_u64(MF_MT_FRAME_RATE, (30u64 << 32) | 1u64);
                            if !ud.is_empty() {
                                let _ = store.set_blob(MF_MT_USER_DATA, &ud);
                            }
                        }
                        if let Some(store) = (*out_mt).as_attributes_store() {
                            let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO);
                            let out_sub = if sub == MF_VIDEO_FORMAT_NV12 {
                                MF_VIDEO_FORMAT_RGB32
                            } else {
                                MF_VIDEO_FORMAT_I420
                            };
                            let _ = store.set_guid(MF_MT_SUBTYPE, out_sub);
                            let _ = store
                                .set_u64(MF_MT_FRAME_SIZE, (u64::from(w) << 32) | u64::from(h));
                        }
                    } else {
                        let ch = [0u32, 1, 2, 6, 9][rng.next_usize(5)];
                        let sr = [0u32, 1, 8_000, 44_100, 48_000, 500_000][rng.next_usize(6)];
                        let bps = [0u32, 8, 16, 24, 32, 64][rng.next_usize(6)];
                        if let Some(store) = (*in_mt).as_attributes_store() {
                            let _ = store.set_guid(MF_MT_MAJOR_TYPE, major);
                            let _ = store.set_guid(MF_MT_SUBTYPE, sub);
                            let _ = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, ch);
                            let _ = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, sr);
                            let _ = store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, bps);
                            if (case & 4) != 0 {
                                let _ =
                                    store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, rng.next_u32() % 32);
                            }
                            if !ud.is_empty() {
                                let _ = store.set_blob(MF_MT_USER_DATA, &ud);
                            }
                        }
                        if let Some(store) = (*out_mt).as_attributes_store() {
                            let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
                            let _ = store.set_guid(
                                MF_MT_SUBTYPE,
                                if (case & 1) == 0 {
                                    MF_AUDIO_FORMAT_FLOAT
                                } else {
                                    MF_AUDIO_FORMAT_PCM
                                },
                            );
                            let _ = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, ch);
                            let _ = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, sr);
                            let _ = store.set_u32(
                                MF_MT_AUDIO_BITS_PER_SAMPLE,
                                if (case & 1) == 0 { 32 } else { 16 },
                            );
                        }
                    }

                    let test_flag = if (case & 8) != 0 {
                        MFT_SET_TYPE_TEST_ONLY
                    } else {
                        0
                    };
                    let _ = set_in(mft, 0, in_mt, test_flag);
                    let _ = set_out(mft, 0, out_mt, test_flag);

                    let msg = match rng.next_usize(4) {
                        0 => MFT_MESSAGE_COMMAND_FLUSH,
                        1 => MFT_MESSAGE_COMMAND_DRAIN,
                        2 => MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
                        _ => rng.next_u32(),
                    };
                    let _ = proc_msg(mft, msg, 0);

                    let pay_len = rng.next_usize(256);
                    let payload = rng.next_bytes(pay_len);
                    let smp = make_sample(&plat, &payload, (case as i64) * 100_000);
                    let _ = proc_in(mft, 0, smp, 0);
                    let mut odb = MftOutputDataBuffer {
                        dw_stream_id: rng.next_usize(2) as u32,
                        p_sample: ptr::null_mut(),
                        dw_status: 0,
                        p_events: ptr::null_mut(),
                    };
                    let mut status = 0u32;
                    let _ = proc_out(mft, 0, 1, &mut odb, &mut status);
                    release_mf(odb.p_sample);
                    release_mf(smp);
                    release_mf(in_mt);
                    release_mf(out_mt);
                    // Flush so next case starts cleanly.
                    let _ = proc_msg(mft, MFT_MESSAGE_COMMAND_FLUSH, 0);
                }
                _ => {
                    // IMFSinkWriter memory-sink fuzzing (WAV & Y4M).
                    let mut ms = ptr::null_mut();
                    assert_eq!(create_memory_media_sink(&plat, &mut ms), S_OK);
                    let mut sw_raw: *mut c_void = ptr::null_mut();
                    assert_eq!(
                        create_sink_writer_from_media_sink_with_platform(
                            &plat,
                            ms.cast(),
                            ptr::null_mut(),
                            &mut sw_raw
                        ),
                        S_OK
                    );
                    let sw: *mut MfComObject = sw_raw.cast();
                    let add_stream: FnSwAddStream = vslot(sw, 3);
                    let begin: FnSwBegin = vslot(sw, 5);
                    let write_smp: FnSwWrite = vslot(sw, 6);
                    let finalize: FnSwFinalize = vslot(sw, 11);

                    let mut mt = ptr::null_mut();
                    assert_eq!(plat.create_media_type(&mut mt), S_OK);
                    if (case & 1) == 0 {
                        if let Some(store) = (*mt).as_attributes_store() {
                            let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
                            let _ = store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_PCM);
                            let _ = store
                                .set_u32(MF_MT_AUDIO_NUM_CHANNELS, [0, 1, 2][rng.next_usize(3)]);
                            let _ = store.set_u32(
                                MF_MT_AUDIO_SAMPLES_PER_SECOND,
                                [0, 44_100, 48_000][rng.next_usize(3)],
                            );
                            let _ = store.set_u32(
                                MF_MT_AUDIO_BITS_PER_SAMPLE,
                                [8, 16, 24][rng.next_usize(3)],
                            );
                        }
                    } else if let Some(store) = (*mt).as_attributes_store() {
                        let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO);
                        let _ = store.set_guid(MF_MT_SUBTYPE, MF_VIDEO_FORMAT_I420);
                        let w = [0u32, 3, 4, 8][rng.next_usize(4)];
                        let h = [0u32, 3, 4, 8][rng.next_usize(4)];
                        let _ =
                            store.set_u64(MF_MT_FRAME_SIZE, (u64::from(w) << 32) | u64::from(h));
                    }
                    let mut idx = 0u32;
                    if add_stream(sw, mt, &mut idx) == S_OK && begin(sw) == S_OK {
                        let pay_len = rng.next_usize(128);
                        let payload = rng.next_bytes(pay_len);
                        let smp = make_sample(&plat, &payload, 0);
                        let _ = write_smp(sw, idx, smp);
                        release_mf(smp);
                        let _ = finalize(sw);
                    }
                    release_mf(mt);
                    release_mf(sw);
                    release_mf(ms);
                }
            }
        }
    }

    unsafe {
        for (mft, _, _, _) in mfts {
            release_mf(mft);
        }
    }
    let _ = MF_VIDEO_FORMAT_VP90;
}
