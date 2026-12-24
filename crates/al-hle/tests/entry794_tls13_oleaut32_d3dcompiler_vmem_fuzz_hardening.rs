//! Entry #794: M13 hardening regression tests + 4x 1,000-case deterministic fuzz harnesses
//! for `tls13`, `oleaut32_com`, `d3dcompiler_com`, and `vmem`.

use al_core::ErrorKind;
use al_hle::d3d12_com::{E_INVALIDARG, S_OK};
use al_hle::d3dcompiler_com::{
    build_dxbc_container_md5, get_dxbc_blob_part_bytes, parse_dxbc_view, strip_dxbc_shader_bytes,
    verify_dxbc_md5, D3DCreateBlob, D3DGetBlobPart, D3DReflect, D3DStripShader, D3dBlobComObject,
    D3dShaderDesc, D3dSignatureParameterDesc, ShaderReflectionComObject,
    D3DCOMPILER_STRIP_DEBUG_INFO, D3DCOMPILER_STRIP_PRIVATE_DATA,
    D3DCOMPILER_STRIP_REFLECTION_DATA, D3DCOMPILER_STRIP_ROOT_SIGNATURE,
    D3DCOMPILER_STRIP_TEST_BLOBS, D3D_BLOB_ALL_SIGNATURE_BLOB, D3D_BLOB_DEBUG_INFO,
    D3D_BLOB_INPUT_AND_OUTPUT_SIGNATURE_BLOB, D3D_BLOB_INPUT_SIGNATURE_BLOB,
    D3D_BLOB_OUTPUT_SIGNATURE_BLOB, D3D_BLOB_PDB, D3D_BLOB_PRIVATE_DATA, D3D_BLOB_ROOT_SIGNATURE,
    IID_ID3D11_SHADER_REFLECTION, IID_ID3D12_SHADER_REFLECTION,
};
use al_hle::oleaut32_com::{
    dos_date_time_to_variant_time_impl, system_time_to_variant_time_impl,
    variant_time_to_dos_date_time_impl, variant_time_to_system_time_impl, OleAut32State, SafeArray,
    SafeArrayBound, SystemTime, Variant, DISP_E_BADVARTYPE, FADF_HAVEVARTYPE, LOCALE_USER_DEFAULT,
    VT_ARRAY, VT_BOOL, VT_BSTR, VT_BYREF, VT_CY, VT_DATE, VT_EMPTY, VT_I2, VT_I4, VT_I8, VT_NULL,
    VT_R4, VT_R8, VT_UI1, VT_UI4, VT_UI8, VT_VARIANT,
};
use al_hle::tls13::{
    extract_x509_spki_key, frame_plaintext_record, parse_der_ecdsa_p256_sig,
    parse_x509_certificate, verify_x509_chain, CipherSuite, ContentType, NamedGroup, RecordCipher,
    RecordFramer, SchannelTlsBridge, Tls13Client, Tls13ClientConfig, Tls13ClientState, Tls13Error,
    Tls13TrustStore, TLS_LEGACY_VERSION,
};
use al_hle::vmem::{
    GuestVmemManager, MemAddressRequirements, MemExtendedParameter, DEFAULT_PROCESS_HEAP,
    GUEST_ALLOC_GRANULARITY, GUEST_PAGE_SIZE, HEAP_ZERO_MEMORY, MAX_VIRTUAL_ALLOC_BYTES,
    MEM_COALESCE_PLACEHOLDERS, MEM_COMMIT, MEM_DECOMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE,
};
use std::ffi::c_void;
use std::ptr;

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

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = (self.next_u64() & 0xFF) as u8;
        }
    }
}

fn der_tlv(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + body.len());
    out.push(tag);
    let len = body.len();
    if len < 0x80 {
        out.push(len as u8);
    } else if len <= 0xFF {
        out.push(0x81);
        out.push(len as u8);
    } else {
        out.push(0x82);
        out.push(((len >> 8) & 0xFF) as u8);
        out.push((len & 0xFF) as u8);
    }
    out.extend_from_slice(body);
    out
}

fn build_minimal_x509_with_tbs_tail(extra_tbs_tail: &[u8]) -> Vec<u8> {
    // Minimal X.509 v3 cert with EC P-256 SPKI and optional extra TBSCertificate tail bytes.
    let version = der_tlv(0xA0, &der_tlv(0x02, &[2]));
    let serial = der_tlv(0x02, &[1]);
    let sig_alg = der_tlv(
        0x30,
        &der_tlv(0x06, &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02]),
    );
    let cn_atv = der_tlv(
        0x30,
        &[
            der_tlv(0x06, &[0x55, 0x04, 0x03]),
            der_tlv(0x0C, b"example.test"),
        ]
        .concat(),
    );
    let name = der_tlv(0x30, &der_tlv(0x31, &cn_atv));
    let validity = der_tlv(
        0x30,
        &[
            der_tlv(0x17, b"250101000000Z"),
            der_tlv(0x17, b"350101000000Z"),
        ]
        .concat(),
    );
    let spki_alg = der_tlv(
        0x30,
        &[
            der_tlv(0x06, &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01]),
            der_tlv(0x06, &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07]),
        ]
        .concat(),
    );
    let mut pub_point = vec![0x00, 0x04];
    pub_point.extend_from_slice(&[0x11u8; 64]);
    let spki = der_tlv(0x30, &[spki_alg, der_tlv(0x03, &pub_point)].concat());

    let mut tbs_inner = Vec::new();
    tbs_inner.extend_from_slice(&version);
    tbs_inner.extend_from_slice(&serial);
    tbs_inner.extend_from_slice(&sig_alg);
    tbs_inner.extend_from_slice(&name);
    tbs_inner.extend_from_slice(&validity);
    tbs_inner.extend_from_slice(&name);
    tbs_inner.extend_from_slice(&spki);
    tbs_inner.extend_from_slice(extra_tbs_tail);
    let tbs = der_tlv(0x30, &tbs_inner);

    let sig_bits = der_tlv(
        0x03,
        &[0x00, 0x30, 0x06, 0x02, 0x01, 0x01, 0x02, 0x01, 0x01],
    );
    der_tlv(0x30, &[tbs, sig_alg, sig_bits].concat())
}

fn build_valid_dxbc_fixture() -> Vec<u8> {
    // Minimal valid ISGN (1 param: POSITION0), OSGN (1 param: SV_Position0), RDEF (1 CB, 1 RB),
    // STAT (116 bytes), and SHEX (SM5.0 with 1 dcl_temps + 1 ret).
    let mut isgn = Vec::new();
    isgn.extend_from_slice(&1u32.to_le_bytes()); // elem_count
    isgn.extend_from_slice(&8u32.to_le_bytes()); // header_off
    let isgn_name_off = 8u32 + 24u32;
    isgn.extend_from_slice(&isgn_name_off.to_le_bytes());
    isgn.extend_from_slice(&0u32.to_le_bytes()); // semantic_index
    isgn.extend_from_slice(&0u32.to_le_bytes()); // sys_val
    isgn.extend_from_slice(&3u32.to_le_bytes()); // float32
    isgn.extend_from_slice(&0u32.to_le_bytes()); // register
    isgn.extend_from_slice(&[0x0F, 0x0F, 0, 0]);
    isgn.extend_from_slice(b"POSITION\0");

    let mut osgn = Vec::new();
    osgn.extend_from_slice(&1u32.to_le_bytes());
    osgn.extend_from_slice(&8u32.to_le_bytes());
    let osgn_name_off = 8u32 + 24u32;
    osgn.extend_from_slice(&osgn_name_off.to_le_bytes());
    osgn.extend_from_slice(&0u32.to_le_bytes());
    osgn.extend_from_slice(&1u32.to_le_bytes()); // SV_Position
    osgn.extend_from_slice(&3u32.to_le_bytes());
    osgn.extend_from_slice(&0u32.to_le_bytes());
    osgn.extend_from_slice(&[0x0F, 0x00, 0, 0]);
    osgn.extend_from_slice(b"SV_Position\0");

    // RDEF header (28 bytes) + 1 CB (24 bytes at off 28) + 1 RB (32 bytes at off 52) + strings at 84
    let mut rdef = Vec::new();
    let cb_off = 28u32;
    let rb_off = 28u32 + 24u32;
    let str_base = rb_off + 32u32;
    let creator_off = str_base;
    let cb_name_off = creator_off + 12; // "entry794_cc\0"
    let rb_name_off = cb_name_off + 9; // "cbParams\0"
    rdef.extend_from_slice(&1u32.to_le_bytes()); // cb_count
    rdef.extend_from_slice(&cb_off.to_le_bytes());
    rdef.extend_from_slice(&1u32.to_le_bytes()); // rb_count
    rdef.extend_from_slice(&rb_off.to_le_bytes());
    rdef.extend_from_slice(&0xFFFE_0500u32.to_le_bytes()); // vs_5_0
    rdef.extend_from_slice(&0u32.to_le_bytes()); // flags
    rdef.extend_from_slice(&creator_off.to_le_bytes());
    // CB entry (24 bytes)
    rdef.extend_from_slice(&cb_name_off.to_le_bytes());
    rdef.extend_from_slice(&0u32.to_le_bytes()); // buffer_type
    rdef.extend_from_slice(&2u32.to_le_bytes()); // variables
    rdef.extend_from_slice(&0u32.to_le_bytes()); // var_offset
    rdef.extend_from_slice(&64u32.to_le_bytes()); // size
    rdef.extend_from_slice(&0u32.to_le_bytes()); // flags
                                                 // RB entry (32 bytes)
    rdef.extend_from_slice(&rb_name_off.to_le_bytes());
    rdef.extend_from_slice(&0u32.to_le_bytes()); // input_type (CBUFFER)
    rdef.extend_from_slice(&0u32.to_le_bytes()); // return_type
    rdef.extend_from_slice(&0u32.to_le_bytes()); // dimension
    rdef.extend_from_slice(&0u32.to_le_bytes()); // num_samples
    rdef.extend_from_slice(&0u32.to_le_bytes()); // bind_point
    rdef.extend_from_slice(&1u32.to_le_bytes()); // bind_count
    rdef.extend_from_slice(&0u32.to_le_bytes()); // flags
                                                 // Strings
    rdef.extend_from_slice(b"entry794_cc\0");
    rdef.extend_from_slice(b"cbParams\0");
    rdef.extend_from_slice(b"g_FrameCB\0");

    let mut stat = vec![0u8; 116];
    stat[0..4].copy_from_slice(&2u32.to_le_bytes());
    stat[4..8].copy_from_slice(&4u32.to_le_bytes());

    let mut shex = Vec::new();
    shex.extend_from_slice(&0x0001_0050u32.to_le_bytes()); // vs_5_0
    shex.extend_from_slice(&5u32.to_le_bytes()); // 5 dwords total
    shex.extend_from_slice(&((2u32 << 24) | 0x68u32).to_le_bytes()); // dcl_temps (2 dwords)
    shex.extend_from_slice(&4u32.to_le_bytes());
    shex.extend_from_slice(&((1u32 << 24) | 0x3Eu32).to_le_bytes()); // ret (1 dword)

    let priv_data = b"entry794_private_payload";
    build_dxbc_container_md5(
        1,
        0,
        &[
            (b"ISGN", &isgn),
            (b"OSGN", &osgn),
            (b"RDEF", &rdef),
            (b"STAT", &stat),
            (b"SHEX", &shex),
            (b"PRIV", priv_data),
        ],
    )
    .expect("valid DXBC fixture builds")
}

// ============================================================================
// Targeted Regression Tests (All Real Bugs Fixed in Entry #794)
// ============================================================================

#[test]
fn entry794_tls13_client_hello_length_bounds_and_bridge_retry() {
    // 1. Oversized cipher_suites list (>256) rejected without silent u16 truncation.
    let mut cfg = Tls13ClientConfig::new("example.test");
    cfg.cipher_suites = vec![CipherSuite::TlsAes128GcmSha256; 300];
    let mut client = Tls13Client::new(cfg);
    assert_eq!(
        client.build_client_hello(),
        Err(Tls13Error::InvalidParameter)
    );

    // 2. Oversized key_share_groups list (>16) rejected cleanly.
    let mut cfg2 = Tls13ClientConfig::new("example.test");
    cfg2.key_share_groups = vec![NamedGroup::X25519; 20];
    let mut client2 = Tls13Client::new(cfg2);
    assert_eq!(
        client2.build_client_hello(),
        Err(Tls13Error::InvalidParameter)
    );

    // 3. Oversized alpn_protocols list (>64) rejected cleanly.
    let mut cfg3 = Tls13ClientConfig::new("example.test");
    cfg3.alpn_protocols = vec![b"h2".to_vec(); 70];
    let mut client3 = Tls13Client::new(cfg3);
    assert_eq!(
        client3.build_client_hello(),
        Err(Tls13Error::InvalidParameter)
    );

    // 4. SchannelTlsBridge::initialize_step does not latch `started = true` on failed ClientHello.
    let mut bad_cfg = Tls13ClientConfig::new("example.test");
    bad_cfg.cipher_suites.clear();
    let mut bridge = SchannelTlsBridge::new(bad_cfg);
    assert_eq!(
        bridge.initialize_step(&[]).unwrap_err(),
        Tls13Error::InvalidParameter
    );
    // Calling initialize_step again still attempts build_client_hello (InvalidParameter),
    // rather than falling through to process_incoming_bytes on an Initial client.
    assert_eq!(
        bridge
            .initialize_step(&[0x16, 0x03, 0x03, 0x00, 0x01, 0x00])
            .unwrap_err(),
        Tls13Error::InvalidParameter
    );
    assert_eq!(bridge.client().state(), Tls13ClientState::Initial);
}

#[test]
fn entry794_tls13_closed_client_ignores_trailing_bytes_without_buffer_growth() {
    let mut client = Tls13Client::new(Tls13ClientConfig::new("example.test"));
    let _ch = client.build_client_hello().expect("ClientHello");
    // Send a plaintext CloseNotify alert to transition to Closed.
    let alert_rec = frame_plaintext_record(ContentType::Alert, TLS_LEGACY_VERSION, &[1, 0]);
    let out = client
        .process_incoming_bytes(&alert_rec)
        .expect("CloseNotify accepted");
    assert!(out.close_notify_received);
    assert_eq!(client.state(), Tls13ClientState::Closed);

    // Repeatedly feeding large garbage chunks after Closed must NOT accumulate in RecordFramer
    // or trip BufferLimitExceeded.
    let chunk = vec![0xAAu8; 64 * 1024];
    for _ in 0..16 {
        let res = client
            .process_incoming_bytes(&chunk)
            .expect("Closed client ignores trailing bytes");
        assert!(res.app_data.is_empty());
        assert!(res.outbound_records.is_empty());
    }
}

#[test]
fn entry794_tls13_x509_rejects_duplicate_extensions_wrapper() {
    let valid_cert = build_minimal_x509_with_tbs_tail(&[]);
    assert!(parse_x509_certificate(&valid_cert).is_ok());

    let empty_exts = der_tlv(0xA3, &der_tlv(0x30, &[]));
    let mut dup_tail = Vec::new();
    dup_tail.extend_from_slice(&empty_exts);
    dup_tail.extend_from_slice(&empty_exts);
    let dup_cert = build_minimal_x509_with_tbs_tail(&dup_tail);
    assert_eq!(
        parse_x509_certificate(&dup_cert).unwrap_err(),
        Tls13Error::InvalidCertificate("duplicate X.509 extensions block")
    );
}

#[test]
fn entry794_oleaut32_untracked_safearray_no_oob_prefix_or_huge_copy() {
    let state = OleAut32State::new();
    let mut backing = [0u8; 32];

    // 1. Untracked stack SafeArray with FADF_HAVEVARTYPE must NOT read `psa - 4`.
    let untracked = SafeArray {
        c_dims: 1,
        f_features: FADF_HAVEVARTYPE,
        cb_elements: 4,
        c_locks: 0,
        pv_data: backing.as_mut_ptr().cast::<c_void>(),
        rgsabound: [SafeArrayBound {
            c_elements: 4,
            l_lbound: 0,
        }],
    };
    let mut vt = 0u16;
    let hr = unsafe { state.safe_array_get_vartype(&untracked, &mut vt) };
    assert_eq!(hr, E_INVALIDARG);

    // 2. Untracked SafeArray with hostile huge cb_elements must be rejected before copy_nonoverlapping.
    let mut huge_elem = SafeArray {
        c_dims: 1,
        f_features: 0,
        cb_elements: 0x1000_0000,
        c_locks: 0,
        pv_data: backing.as_mut_ptr().cast::<c_void>(),
        rgsabound: [SafeArrayBound {
            c_elements: 1,
            l_lbound: 0,
        }],
    };
    let idx = [0i32];
    let mut dst_buf = [0u8; 16];
    let hr_get = unsafe {
        state.safe_array_get_element(&huge_elem, idx.as_ptr(), dst_buf.as_mut_ptr().cast())
    };
    assert_eq!(hr_get, E_INVALIDARG);
    let hr_put = unsafe {
        state.safe_array_put_element(&mut huge_elem, idx.as_ptr(), dst_buf.as_ptr().cast())
    };
    assert_eq!(hr_put, E_INVALIDARG);
}

#[test]
fn entry794_oleaut32_invalid_vartype_rejected_and_nested_depth_capped() {
    let state = OleAut32State::new();

    // 1. Invalid VARTYPE values must return DISP_E_BADVARTYPE in clear, copy, and self-copy.
    let bad_vts = [
        0xFFFFu16,
        0x00FFu16,
        VT_ARRAY | VT_EMPTY,
        VT_ARRAY | VT_NULL,
        VT_VARIANT,     // bare VT_VARIANT without VT_BYREF or VT_ARRAY is invalid
        0x1000 | VT_I4, // VT_VECTOR not supported as VARIANT type
        0x8000 | VT_I4, // VT_RESERVED
        VT_BYREF | VT_EMPTY,
    ];
    for bad_vt in bad_vts {
        let mut src = Variant {
            vt: bad_vt,
            ..Variant::default()
        };
        let mut dst = Variant::default();
        assert_eq!(
            unsafe { state.variant_copy(&mut dst, &src) },
            DISP_E_BADVARTYPE,
            "variant_copy should reject bad vt 0x{bad_vt:04x}"
        );
        assert_eq!(
            unsafe { state.variant_copy(&mut src, &src) },
            DISP_E_BADVARTYPE,
            "aliased variant_copy should reject bad vt 0x{bad_vt:04x}"
        );
        assert_eq!(
            unsafe { state.variant_clear(&mut src) },
            DISP_E_BADVARTYPE,
            "variant_clear should reject bad vt 0x{bad_vt:04x}"
        );
    }

    // 2. VT_BYREF | VT_BSTR pointing to an invalid non-null guest pointer returns E_INVALIDARG.
    let bad_bstr_ptr: *const u16 = 0x1234 as *const u16;
    let mut byref_v = Variant {
        vt: VT_BYREF | VT_BSTR,
        ..Variant::default()
    };
    byref_v.data[0..8].copy_from_slice(&((&raw const bad_bstr_ptr) as usize as u64).to_le_bytes());
    let mut out_v = Variant::default();
    assert_eq!(
        unsafe { state.variant_copy_ind(&mut out_v, &byref_v) },
        E_INVALIDARG
    );

    // 3. Deeply nested SAFEARRAY(VT_VARIANT) > MAX_VARIANT_NEST_DEPTH (16) does not stack overflow.
    let mut cur_psa = state.safe_array_create_vector(VT_VARIANT, 0, 1);
    assert!(!cur_psa.is_null());
    for _ in 0..20 {
        let outer = state.safe_array_create_vector(VT_VARIANT, 0, 1);
        assert!(!outer.is_null());
        // Write cur_psa directly into outer[0] without going through variant_copy so we can build depth > 16.
        let mut raw_data: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { state.safe_array_access_data(outer, &mut raw_data) },
            S_OK
        );
        let mut elem = Variant {
            vt: VT_ARRAY | VT_VARIANT,
            ..Variant::default()
        };
        elem.data[0..8].copy_from_slice(&(cur_psa as usize as u64).to_le_bytes());
        unsafe { ptr::write_unaligned(raw_data.cast::<Variant>(), elem) };
        assert_eq!(unsafe { state.safe_array_unaccess_data(outer) }, S_OK);
        cur_psa = outer;
    }
    let mut copied: *mut SafeArray = ptr::null_mut();
    assert_eq!(
        unsafe { state.safe_array_copy(cur_psa, &mut copied) },
        E_INVALIDARG
    );
    assert!(copied.is_null());
    // Destroy the outer chain cleanly (depth cap stops deep recursion without panic).
    let _ = unsafe { state.safe_array_destroy(cur_psa) };
}

#[test]
fn entry794_d3dcompiler_overlapping_chunks_and_malformed_dxil_rdef_rejected() {
    // 1. Overlapping chunks with trailing slack space (passes cumulative_chunk_span but overlaps).
    let mut container = Vec::new();
    container.extend_from_slice(b"DXBC");
    container.extend_from_slice(&[0u8; 16]);
    container.extend_from_slice(&1u16.to_le_bytes());
    container.extend_from_slice(&0u16.to_le_bytes());
    let total_size = 128u32;
    container.extend_from_slice(&total_size.to_le_bytes());
    container.extend_from_slice(&2u32.to_le_bytes()); // 2 chunks
                                                      // Chunk 0 at offset 40, size 16 -> [40..64)
                                                      // Chunk 1 at offset 48, size 16 -> [48..72) (overlaps chunk 0!)
    container.extend_from_slice(&40u32.to_le_bytes());
    container.extend_from_slice(&48u32.to_le_bytes());
    container.resize(128, 0);
    container[40..44].copy_from_slice(b"PRIV");
    container[44..48].copy_from_slice(&16u32.to_le_bytes());
    container[48..52].copy_from_slice(b"STAT");
    container[52..56].copy_from_slice(&16u32.to_le_bytes());
    assert_eq!(parse_dxbc_view(&container).unwrap_err(), E_INVALIDARG);

    // 2. Truncated DXIL chunk (< 24 bytes) rejected by D3DReflect.
    let bad_dxil_short = build_dxbc_container_md5(1, 0, &[(b"DXIL", &[0u8; 12])]).unwrap();
    let mut refl: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        D3DReflect(
            bad_dxil_short.as_ptr().cast(),
            bad_dxil_short.len(),
            &IID_ID3D12_SHADER_REFLECTION,
            &mut refl,
        )
    };
    assert_eq!(hr, E_INVALIDARG);
    assert!(refl.is_null());

    // 3. DXIL chunk with OOB bitcode_offset + bitcode_size rejected by D3DReflect.
    let mut bad_dxil_oob = vec![0u8; 24];
    bad_dxil_oob[8..12].copy_from_slice(b"DXIL");
    bad_dxil_oob[16..20].copy_from_slice(&16u32.to_le_bytes());
    bad_dxil_oob[20..24].copy_from_slice(&1024u32.to_le_bytes());
    let bad_dxil_oob_bc = build_dxbc_container_md5(1, 0, &[(b"DXIL", &bad_dxil_oob)]).unwrap();
    let hr2 = unsafe {
        D3DReflect(
            bad_dxil_oob_bc.as_ptr().cast(),
            bad_dxil_oob_bc.len(),
            &IID_ID3D12_SHADER_REFLECTION,
            &mut refl,
        )
    };
    assert_eq!(hr2, E_INVALIDARG);

    // 4. RDEF chunk with out-of-bounds creator_offset rejected by D3DReflect.
    let mut bad_rdef = vec![0u8; 28];
    bad_rdef[24..28].copy_from_slice(&999u32.to_le_bytes());
    let bad_rdef_bc = build_dxbc_container_md5(1, 0, &[(b"RDEF", &bad_rdef)]).unwrap();
    let hr3 = unsafe {
        D3DReflect(
            bad_rdef_bc.as_ptr().cast(),
            bad_rdef_bc.len(),
            &IID_ID3D12_SHADER_REFLECTION,
            &mut refl,
        )
    };
    assert_eq!(hr3, E_INVALIDARG);
}

#[test]
fn entry794_vmem_commit_max_protect_decommit_guards_and_unmap_flags() {
    let vmem = GuestVmemManager::new();

    // 1. MEM_COMMIT on SEC_RESERVE | PAGE_READONLY mapping must reject PAGE_READWRITE.
    let ro_map = vmem
        .create_file_mapping2(SEC_RESERVE | PAGE_READONLY, GUEST_ALLOC_GRANULARITY, &[])
        .expect("create RO mapping");
    let ro_view = vmem
        .map_view_of_file3(
            ro_map,
            None,
            0,
            GUEST_ALLOC_GRANULARITY,
            0,
            PAGE_READONLY,
            &[],
        )
        .expect("map RO view");
    let err_ro = vmem
        .virtual_alloc(Some(ro_view), GUEST_PAGE_SIZE, MEM_COMMIT, PAGE_READWRITE)
        .expect_err("cannot commit RO mapping as RW");
    assert_eq!(err_ro.kind(), ErrorKind::InvalidInput);

    // 2. MEM_COMMIT on SEC_RESERVE | PAGE_EXECUTE_READ mapping must reject PAGE_READWRITE as W^X PolicyViolation.
    let rx_map = vmem
        .create_file_mapping2(
            SEC_RESERVE | PAGE_EXECUTE_READ,
            GUEST_ALLOC_GRANULARITY,
            &[],
        )
        .expect("create RX mapping");
    let rx_view = vmem
        .map_view_of_file3(
            rx_map,
            None,
            0,
            GUEST_ALLOC_GRANULARITY,
            0,
            PAGE_EXECUTE_READ,
            &[],
        )
        .expect("map RX view");
    let before_wx = vmem.stats().rwx_rejections;
    let err_rx = vmem
        .virtual_alloc(Some(rx_view), GUEST_PAGE_SIZE, MEM_COMMIT, PAGE_READWRITE)
        .expect_err("cannot commit RX mapping as RW");
    assert_eq!(err_rx.kind(), ErrorKind::PolicyViolation);
    assert_eq!(vmem.stats().rwx_rejections, before_wx + 1);

    // 3. VirtualFree(MEM_DECOMMIT) must reject mapped file views and active heap slabs.
    assert!(vmem
        .virtual_free(ro_view, GUEST_PAGE_SIZE, MEM_DECOMMIT)
        .is_err());
    let heap_ptr = vmem
        .heap_alloc(DEFAULT_PROCESS_HEAP, HEAP_ZERO_MEMORY, 64)
        .expect("heap alloc");
    assert!(vmem
        .virtual_free(heap_ptr, GUEST_PAGE_SIZE, MEM_DECOMMIT)
        .is_err());
    assert!(vmem.heap_free(DEFAULT_PROCESS_HEAP, 0, heap_ptr).is_ok());

    // 4. UnmapViewOfFile with unknown flags must fail WITHOUT removing the view from mapped_views.
    assert!(vmem.unmap_view_of_file(ro_view, 0x1234).is_err());
    // Subsequent valid unmap must still succeed!
    assert!(vmem.unmap_view_of_file(ro_view, 0).is_ok());
    assert!(vmem.unmap_view_of_file(rx_view, 0).is_ok());

    // 5. MEM_COALESCE_PLACEHOLDERS exceeding MAX_VIRTUAL_ALLOC_BYTES rejected cleanly.
    let huge_coalesce = vmem.virtual_free(
        0x0000_0200_1000_0000,
        MAX_VIRTUAL_ALLOC_BYTES + GUEST_ALLOC_GRANULARITY,
        MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
    );
    assert!(huge_coalesce.is_err());
}

// ============================================================================
// 4x 1,000-Case Deterministic Fuzz Harnesses
// ============================================================================

#[test]
fn entry794_fuzz_1000_tls13_records_handshake_x509() {
    let mut rng = XorShift64::new(0x7940_0001_544C_5331);
    let base_cert = build_minimal_x509_with_tbs_tail(&[]);
    let empty_store = Tls13TrustStore::empty();
    let mut record_ok = 0usize;
    let mut cert_ok = 0usize;
    let mut client_err = 0usize;

    for case_idx in 0..1000usize {
        let mode = case_idx % 5;
        match mode {
            0 => {
                // RecordFramer streaming arbitrary/hostile record headers & fragmented chunks.
                let mut framer = RecordFramer::new();
                let len = rng.next_usize(512);
                let mut buf = vec![0u8; len];
                rng.fill_bytes(&mut buf);
                if len >= 5 && (case_idx % 2 == 0) {
                    buf[0] = [20u8, 21, 22, 23][rng.next_usize(4)];
                    buf[1] = 0x03;
                    buf[2] = 0x03;
                    let frag = (len - 5) as u16;
                    buf[3..5].copy_from_slice(&frag.to_be_bytes());
                }
                let _ = framer.push_bytes(&buf);
                while let Ok(Some(_)) = framer.next_record() {
                    record_ok += 1;
                }
            }
            1 => {
                // RecordCipher AEAD decrypt fuzzing over mutated ciphertext/headers.
                let secret = vec![(case_idx & 0xFF) as u8; 32];
                let mut cipher =
                    RecordCipher::from_traffic_secret(CipherSuite::TlsAes128GcmSha256, secret)
                        .expect("cipher");
                let ct_len = rng.next_usize(128);
                let mut rec = vec![0u8; ct_len];
                rng.fill_bytes(&mut rec);
                if ct_len >= 22 {
                    rec[0] = ContentType::ApplicationData as u8;
                    rec[1..3].copy_from_slice(&TLS_LEGACY_VERSION.to_be_bytes());
                    let frag = (ct_len - 5) as u16;
                    rec[3..5].copy_from_slice(&frag.to_be_bytes());
                }
                let _ = cipher.decrypt_record(&rec);
            }
            2 => {
                // X.509 DER & ECDSA signature parser fuzzing (mutated valid cert + random DER).
                let mut cert = base_cert.clone();
                let flips = 1 + rng.next_usize(6);
                for _ in 0..flips {
                    let pos = rng.next_usize(cert.len());
                    cert[pos] ^= (1u8 << rng.next_usize(8)).wrapping_add(rng.next_u32() as u8);
                }
                if rng.next_usize(4) == 0 {
                    let cut = rng.next_usize(cert.len());
                    cert.truncate(cut);
                }
                if parse_x509_certificate(&cert).is_ok() {
                    cert_ok += 1;
                }
                let _ = extract_x509_spki_key(&cert);
                let _ = verify_x509_chain(&[cert], "example.test", &empty_store, 1_750_000_000);
                let mut sig = vec![0u8; rng.next_usize(96)];
                rng.fill_bytes(&mut sig);
                let _ = parse_der_ecdsa_p256_sig(&sig);
            }
            3 => {
                // Tls13Client state machine fuzzing with framed handshake/alert/CCS records.
                let mut client = Tls13Client::new(Tls13ClientConfig::new("example.test"));
                let _ = client.build_client_hello();
                let body_len = rng.next_usize(256);
                let mut body = vec![0u8; body_len];
                rng.fill_bytes(&mut body);
                let ct = match rng.next_usize(4) {
                    0 => ContentType::Handshake,
                    1 => ContentType::Alert,
                    2 => ContentType::ChangeCipherSpec,
                    _ => ContentType::ApplicationData,
                };
                let rec = frame_plaintext_record(ct, TLS_LEGACY_VERSION, &body);
                if client.process_incoming_bytes(&rec).is_err() {
                    client_err += 1;
                }
            }
            _ => {
                // SchannelTlsBridge token pump fuzzing with random input tokens.
                let mut bridge = SchannelTlsBridge::new(Tls13ClientConfig::new("example.test"));
                let _ = bridge.initialize_step(&[]);
                let mut tok = vec![0u8; rng.next_usize(192)];
                rng.fill_bytes(&mut tok);
                if bridge.initialize_step(&tok).is_err() {
                    client_err += 1;
                }
            }
        }
    }
    eprintln!(
        "entry794_fuzz_1000_tls13: 1000/1000 ok (record_ok={record_ok}, cert_ok={cert_ok}, client_err={client_err})"
    );
}

#[test]
fn entry794_fuzz_1000_oleaut32_variant_safearray_bstr() {
    let mut rng = XorShift64::new(0x7940_0002_4F4C_4532);
    let state = OleAut32State::new();
    let vts = [
        VT_EMPTY, VT_NULL, VT_I2, VT_I4, VT_R4, VT_R8, VT_CY, VT_DATE, VT_BSTR, VT_BOOL, VT_UI1,
        VT_UI4, VT_I8, VT_UI8, 0x00FF, 0xFFFF,
    ];
    let mut ok_ops = 0usize;

    for case_idx in 0..1000usize {
        match case_idx % 4 {
            0 => {
                // BSTR alloc, len, dup, realloc, free lifecycle.
                let len = rng.next_usize(128);
                let mut raw = vec![0u8; len];
                rng.fill_bytes(&mut raw);
                let mut bstr = state.alloc_bstr_bytes(&raw);
                if !bstr.is_null() {
                    assert_eq!(state.sys_string_byte_len(bstr) as usize, len);
                    let dup = unsafe { state.dup_bstr(bstr) };
                    if !dup.is_null() {
                        state.sys_free_string(dup);
                    }
                    let new_cch = rng.next_usize(64) as u32;
                    let _ = unsafe { state.sys_realloc_string_len(&mut bstr, bstr, new_cch) };
                    state.sys_free_string(bstr);
                    ok_ops += 1;
                }
            }
            1 => {
                // Multi-dimensional SAFEARRAY create (including overflow bounds), query, copy, redim, destroy.
                let dims = 1 + rng.next_usize(4);
                let mut bounds = Vec::with_capacity(dims);
                for _ in 0..dims {
                    let c_elements = if rng.next_usize(8) == 0 {
                        u32::MAX / 2
                    } else {
                        rng.next_usize(6) as u32
                    };
                    let l_lbound = (rng.next_u32() as i32) % 16;
                    bounds.push(SafeArrayBound {
                        c_elements,
                        l_lbound,
                    });
                }
                let vt = vts[rng.next_usize(vts.len())];
                let psa = unsafe { state.safe_array_create(vt, dims as u32, bounds.as_ptr()) };
                if !psa.is_null() {
                    let mut lb = 0i32;
                    let mut ub = 0i32;
                    let _ = unsafe { state.safe_array_get_lbound(psa, 1, &mut lb) };
                    let _ = unsafe { state.safe_array_get_ubound(psa, 1, &mut ub) };
                    let mut copy: *mut SafeArray = ptr::null_mut();
                    if unsafe { state.safe_array_copy(psa, &mut copy) } == S_OK && !copy.is_null() {
                        let _ = unsafe { state.safe_array_destroy(copy) };
                    }
                    let new_b = SafeArrayBound {
                        c_elements: rng.next_usize(8) as u32,
                        l_lbound: 0,
                    };
                    let _ = unsafe { state.safe_array_redim(psa, &new_b) };
                    assert_eq!(unsafe { state.safe_array_destroy(psa) }, S_OK);
                    ok_ops += 1;
                }
            }
            2 => {
                // VARIANT copy, change_type, compare, clear across valid + invalid VARTYPEs.
                let src_vt = vts[rng.next_usize(vts.len())];
                let dst_vt = vts[rng.next_usize(vts.len())];
                let mut src = Variant {
                    vt: src_vt,
                    ..Variant::default()
                };
                if src_vt == VT_BSTR {
                    let s = if rng.next_usize(2) == 0 {
                        "42.25"
                    } else {
                        "not-a-num"
                    };
                    let b = state.alloc_bstr_str(s);
                    src.data[0..8].copy_from_slice(&(b as usize as u64).to_le_bytes());
                } else {
                    rng.fill_bytes(&mut src.data);
                }
                let mut dst = Variant::default();
                let _ = unsafe { state.variant_copy(&mut dst, &src) };
                let _ = unsafe { state.variant_clear(&mut dst) };
                let _ = unsafe { state.variant_change_type(&mut dst, &src, 0, dst_vt) };
                let _ = unsafe { state.variant_compare(&src, &dst, LOCALE_USER_DEFAULT, 0) };
                let _ = unsafe { state.variant_clear(&mut dst) };
                let _ = unsafe { state.variant_clear(&mut src) };
                ok_ops += 1;
            }
            _ => {
                // OLE Automation DATE / SystemTime / DosDateTime conversions.
                let st = SystemTime {
                    w_year: (rng.next_u32() % 11_000) as u16,
                    w_month: (rng.next_u32() % 16) as u16,
                    w_day_of_week: 0,
                    w_day: (rng.next_u32() % 35) as u16,
                    w_hour: (rng.next_u32() % 28) as u16,
                    w_minute: (rng.next_u32() % 65) as u16,
                    w_second: (rng.next_u32() % 65) as u16,
                    w_milliseconds: (rng.next_u32() % 1200) as u16,
                };
                let mut vt_date = 0.0f64;
                if system_time_to_variant_time_impl(&st, &mut vt_date) != 0 {
                    let mut rt = SystemTime::default();
                    let _ = variant_time_to_system_time_impl(vt_date, &mut rt);
                    let mut dd = 0u16;
                    let mut dt = 0u16;
                    let _ = variant_time_to_dos_date_time_impl(vt_date, &mut dd, &mut dt);
                    ok_ops += 1;
                }
                let mut dd_date = 0.0f64;
                let _ = dos_date_time_to_variant_time_impl(
                    rng.next_u32() as u16,
                    rng.next_u32() as u16,
                    &mut dd_date,
                );
            }
        }
    }
    assert_eq!(state.active_bstr_count(), 0);
    assert_eq!(state.active_safe_array_count(), 0);
    eprintln!("entry794_fuzz_1000_oleaut32: 1000/1000 ok (ok_ops={ok_ops}, leaks=0)");
}

#[test]
fn entry794_fuzz_1000_d3dcompiler_blob_reflect_strip_parts() {
    let mut rng = XorShift64::new(0x7940_0003_4458_4243);
    let base_dxbc = build_valid_dxbc_fixture();
    let parts = [
        D3D_BLOB_INPUT_SIGNATURE_BLOB,
        D3D_BLOB_OUTPUT_SIGNATURE_BLOB,
        D3D_BLOB_INPUT_AND_OUTPUT_SIGNATURE_BLOB,
        D3D_BLOB_ALL_SIGNATURE_BLOB,
        D3D_BLOB_DEBUG_INFO,
        D3D_BLOB_PDB,
        D3D_BLOB_PRIVATE_DATA,
        D3D_BLOB_ROOT_SIGNATURE,
        0xDEAD,
    ];
    let strip_masks = [
        0u32,
        D3DCOMPILER_STRIP_REFLECTION_DATA,
        D3DCOMPILER_STRIP_DEBUG_INFO,
        D3DCOMPILER_STRIP_TEST_BLOBS,
        D3DCOMPILER_STRIP_PRIVATE_DATA,
        D3DCOMPILER_STRIP_ROOT_SIGNATURE,
        D3DCOMPILER_STRIP_REFLECTION_DATA | D3DCOMPILER_STRIP_PRIVATE_DATA,
        0xFFFF_0000,
    ];
    let mut view_ok = 0usize;
    let mut reflect_ok = 0usize;
    let mut strip_ok = 0usize;

    for case_idx in 0..1000usize {
        let mut buf = if case_idx % 4 == 0 {
            let mut rand_buf = vec![0u8; rng.next_usize(384)];
            rng.fill_bytes(&mut rand_buf);
            if rand_buf.len() >= 4 && case_idx % 8 == 0 {
                rand_buf[0..4].copy_from_slice(b"DXBC");
            }
            rand_buf
        } else {
            let mut mutated = base_dxbc.clone();
            let flips = if case_idx == 1 {
                0
            } else {
                1 + rng.next_usize(8)
            };
            for _ in 0..flips {
                let pos = rng.next_usize(mutated.len());
                mutated[pos] ^= (rng.next_u32() & 0xFF) as u8;
            }
            if rng.next_usize(5) == 0 {
                let cut = rng.next_usize(mutated.len());
                mutated.truncate(cut);
            }
            mutated
        };

        if parse_dxbc_view(&buf).is_ok() {
            view_ok += 1;
        }
        let _ = verify_dxbc_md5(&buf);

        let part = parts[rng.next_usize(parts.len())];
        let _ = get_dxbc_blob_part_bytes(&buf, part, 0);

        let mask = strip_masks[rng.next_usize(strip_masks.len())];
        if strip_dxbc_shader_bytes(&buf, mask).is_ok() {
            strip_ok += 1;
        }

        // Exercise Win64 COM exports D3DReflect, D3DStripShader, D3DGetBlobPart, D3DCreateBlob.
        let iid = if case_idx % 2 == 0 {
            &IID_ID3D12_SHADER_REFLECTION
        } else {
            &IID_ID3D11_SHADER_REFLECTION
        };
        let mut refl_ptr: *mut c_void = ptr::null_mut();
        if !buf.is_empty()
            && unsafe { D3DReflect(buf.as_ptr().cast(), buf.len(), iid, &mut refl_ptr) } == S_OK
            && !refl_ptr.is_null()
        {
            reflect_ok += 1;
            let obj = refl_ptr.cast::<ShaderReflectionComObject>();
            unsafe {
                let vtbl = (*obj).lp_vtbl;
                let get_desc: unsafe extern "win64" fn(
                    *mut ShaderReflectionComObject,
                    *mut D3dShaderDesc,
                ) -> i32 = std::mem::transmute(*vtbl.add(3));
                let get_in: unsafe extern "win64" fn(
                    *mut ShaderReflectionComObject,
                    u32,
                    *mut D3dSignatureParameterDesc,
                ) -> i32 = std::mem::transmute(*vtbl.add(7));
                let release: unsafe extern "win64" fn(*mut ShaderReflectionComObject) -> u32 =
                    std::mem::transmute(*vtbl.add(2));
                let mut desc = std::mem::zeroed::<D3dShaderDesc>();
                let _ = get_desc(obj, &mut desc);
                let mut sig = std::mem::zeroed::<D3dSignatureParameterDesc>();
                let _ = get_in(obj, 0, &mut sig);
                assert_eq!(release(obj), 0);
            }
        }

        if case_idx % 10 == 0 && !buf.is_empty() {
            let mut blob: *mut D3dBlobComObject = ptr::null_mut();
            let hr = unsafe { D3DStripShader(buf.as_ptr().cast(), buf.len(), mask, &mut blob) };
            if hr == S_OK && !blob.is_null() {
                unsafe {
                    let release: unsafe extern "win64" fn(*mut D3dBlobComObject) -> u32 =
                        std::mem::transmute(*(*blob).lp_vtbl.add(2));
                    assert_eq!(release(blob), 0);
                }
            }
            let mut part_blob: *mut D3dBlobComObject = ptr::null_mut();
            let hr2 =
                unsafe { D3DGetBlobPart(buf.as_ptr().cast(), buf.len(), part, 0, &mut part_blob) };
            if hr2 == S_OK && !part_blob.is_null() {
                unsafe {
                    let release: unsafe extern "win64" fn(*mut D3dBlobComObject) -> u32 =
                        std::mem::transmute(*(*part_blob).lp_vtbl.add(2));
                    assert_eq!(release(part_blob), 0);
                }
            }
            let mut created: *mut D3dBlobComObject = ptr::null_mut();
            if unsafe { D3DCreateBlob(rng.next_usize(256), &mut created) } == S_OK
                && !created.is_null()
            {
                unsafe {
                    let release: unsafe extern "win64" fn(*mut D3dBlobComObject) -> u32 =
                        std::mem::transmute(*(*created).lp_vtbl.add(2));
                    assert_eq!(release(created), 0);
                }
            }
        }
        buf.clear();
    }
    eprintln!(
        "entry794_fuzz_1000_d3dcompiler: 1000/1000 ok (view_ok={view_ok}, reflect_ok={reflect_ok}, strip_ok={strip_ok})"
    );
}

#[test]
fn entry794_fuzz_1000_vmem_alloc_protect_query_free_remap() {
    let mut rng = XorShift64::new(0x7940_0004_564D_454D);
    let vmem = GuestVmemManager::new();
    let prots = [
        PAGE_NOACCESS,
        PAGE_READONLY,
        PAGE_READWRITE,
        PAGE_EXECUTE_READ,
        PAGE_EXECUTE_READWRITE,
        PAGE_READWRITE | PAGE_GUARD,
        0xDEAD_BEEF,
    ];
    let mut live_regions: Vec<(u64, u64)> = Vec::new();
    let mut live_placeholders: Vec<(u64, u64)> = Vec::new();
    let mut live_mappings = Vec::new();
    let mut live_views: Vec<u64> = Vec::new();
    let mut live_heap_ptrs: Vec<u64> = Vec::new();
    let mut ok_ops = 0usize;

    for case_idx in 0..1000usize {
        match case_idx % 10 {
            0 => {
                // VirtualAlloc (normal, 0-size, unaligned, overflow, huge cap).
                let size = match rng.next_usize(6) {
                    0 => 0,
                    1 => 13,
                    2 => GUEST_PAGE_SIZE * (1 + rng.next_usize(8) as u64),
                    3 => GUEST_ALLOC_GRANULARITY,
                    4 => MAX_VIRTUAL_ALLOC_BYTES + GUEST_PAGE_SIZE,
                    _ => u64::MAX - 7,
                };
                let prot = prots[rng.next_usize(prots.len())];
                let flags = [
                    MEM_RESERVE | MEM_COMMIT,
                    MEM_RESERVE,
                    MEM_COMMIT,
                    MEM_RELEASE,
                ][rng.next_usize(4)];
                let addr = if rng.next_usize(4) == 0 {
                    Some(u64::MAX - 0x100)
                } else {
                    None
                };
                if let Ok(base) = vmem.virtual_alloc(addr, size, flags, prot) {
                    if live_regions.len() < 32 {
                        live_regions.push((base, size.max(GUEST_PAGE_SIZE)));
                    } else {
                        let _ = vmem.virtual_free(base, 0, MEM_RELEASE);
                    }
                    ok_ops += 1;
                }
            }
            1 => {
                // VirtualAlloc2 placeholder reserve + optional split.
                let span = GUEST_ALLOC_GRANULARITY * (1 + rng.next_usize(3) as u64);
                let req = [MemExtendedParameter::AddressRequirements(
                    MemAddressRequirements {
                        lowest_starting_address: 0,
                        highest_ending_address: 0,
                        alignment: GUEST_ALLOC_GRANULARITY,
                    },
                )];
                if let Ok(base) = vmem.virtual_alloc2(
                    None,
                    span,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    &req,
                ) {
                    if span >= GUEST_ALLOC_GRANULARITY * 2 && rng.next_usize(2) == 0 {
                        let _ = vmem.virtual_free(
                            base,
                            GUEST_ALLOC_GRANULARITY,
                            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                        );
                        live_placeholders.push((base, GUEST_ALLOC_GRANULARITY));
                        live_placeholders.push((
                            base + GUEST_ALLOC_GRANULARITY,
                            span - GUEST_ALLOC_GRANULARITY,
                        ));
                    } else {
                        live_placeholders.push((base, span));
                    }
                    ok_ops += 1;
                }
            }
            2 => {
                // VirtualProtect on live region or hostile address+size wraparound.
                let prot = prots[rng.next_usize(prots.len())];
                if let Some(&(base, _)) = live_regions.first() {
                    let sz = if rng.next_usize(5) == 0 {
                        u64::MAX
                    } else {
                        GUEST_PAGE_SIZE
                    };
                    if vmem.virtual_protect(base, sz, prot).is_ok() {
                        ok_ops += 1;
                    }
                } else {
                    let _ = vmem.virtual_protect(0, 0, prot);
                }
            }
            3 => {
                // VirtualQuery on live, free, and boundary addresses.
                let addr = if let Some(&(base, _)) = live_regions.last() {
                    base.wrapping_add(rng.next_u64() % 0x4000)
                } else {
                    rng.next_u64()
                };
                if vmem.virtual_query(addr).is_ok() {
                    ok_ops += 1;
                }
            }
            4 => {
                // Fault-aware guest read/write across live regions and invalid addresses.
                if let Some(&(base, _)) = live_regions.first() {
                    let payload = [0x5Au8; 64];
                    let _ = vmem.write_guest_bytes_fault_aware(base, &payload);
                    let _ = vmem.read_guest_bytes_fault_aware(base, 64);
                    ok_ops += 1;
                }
                let _ =
                    vmem.write_guest_bytes_fault_aware(u64::MAX - 8, &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
                let _ = vmem.read_guest_bytes_fault_aware(u64::MAX - 8, 16);
            }
            5 => {
                // CreateFileMapping2 + MapViewOfFile3 (including placeholder replace).
                let sec = if rng.next_usize(2) == 0 {
                    SEC_COMMIT | PAGE_READWRITE
                } else {
                    SEC_RESERVE | PAGE_READONLY
                };
                if live_mappings.len() < 8 {
                    if let Ok(h) = vmem.create_file_mapping2(sec, GUEST_ALLOC_GRANULARITY, &[]) {
                        live_mappings.push(h);
                        let view_prot = if (sec & PAGE_READONLY) != 0 {
                            PAGE_READONLY
                        } else {
                            PAGE_READWRITE
                        };
                        let mapped = if let Some((ph_base, ph_sz)) = live_placeholders.pop() {
                            if ph_sz == GUEST_ALLOC_GRANULARITY {
                                vmem.map_view_of_file3(
                                    h,
                                    Some(ph_base),
                                    0,
                                    GUEST_ALLOC_GRANULARITY,
                                    MEM_REPLACE_PLACEHOLDER,
                                    view_prot,
                                    &[],
                                )
                            } else {
                                let _ = vmem.virtual_free(ph_base, 0, MEM_RELEASE);
                                vmem.map_view_of_file3(
                                    h,
                                    None,
                                    0,
                                    GUEST_ALLOC_GRANULARITY,
                                    0,
                                    view_prot,
                                    &[],
                                )
                            }
                        } else {
                            vmem.map_view_of_file3(
                                h,
                                None,
                                0,
                                GUEST_ALLOC_GRANULARITY,
                                0,
                                view_prot,
                                &[],
                            )
                        };
                        if let Ok(v) = mapped {
                            live_views.push(v);
                            ok_ops += 1;
                        }
                    }
                }
            }
            6 => {
                // UnmapViewOfFile (both normal and MEM_PRESERVE_PLACEHOLDER + invalid flags).
                if let Some(v) = live_views.pop() {
                    let _ = vmem.unmap_view_of_file(v, 0x8000); // invalid flag rejected
                    if rng.next_usize(2) == 0 {
                        if vmem.unmap_view_of_file(v, MEM_PRESERVE_PLACEHOLDER).is_ok() {
                            live_placeholders.push((v, GUEST_ALLOC_GRANULARITY));
                            ok_ops += 1;
                        }
                    } else if vmem.unmap_view_of_file(v, 0).is_ok() {
                        ok_ops += 1;
                    }
                }
                if live_mappings.len() > 4 {
                    if let Some(h) = live_mappings.pop() {
                        let _ = vmem.close_file_mapping(h);
                    }
                }
            }
            7 => {
                // VirtualFree (MEM_DECOMMIT or MEM_RELEASE) on live regions.
                if let Some((base, _)) = live_regions.pop() {
                    if rng.next_usize(3) == 0 {
                        let _ = vmem.virtual_free(base, GUEST_PAGE_SIZE, MEM_DECOMMIT);
                    }
                    if vmem.virtual_free(base, 0, MEM_RELEASE).is_ok() {
                        ok_ops += 1;
                    }
                }
            }
            8 => {
                // HeapAlloc / HeapReAlloc / HeapFree on default process heap.
                let sz = 1 + (rng.next_usize(512) as u64);
                if let Ok(p) = vmem.heap_alloc(DEFAULT_PROCESS_HEAP, HEAP_ZERO_MEMORY, sz) {
                    if live_heap_ptrs.len() < 16 {
                        live_heap_ptrs.push(p);
                    } else if let Ok(p2) =
                        vmem.heap_realloc(DEFAULT_PROCESS_HEAP, HEAP_ZERO_MEMORY, p, sz * 2)
                    {
                        let _ = vmem.heap_free(DEFAULT_PROCESS_HEAP, 0, p2);
                    }
                    ok_ops += 1;
                }
            }
            _ => {
                // Clean up a heap pointer or placeholder.
                if let Some(p) = live_heap_ptrs.pop() {
                    let _ = vmem.heap_free(DEFAULT_PROCESS_HEAP, 0, p);
                    ok_ops += 1;
                }
                if live_placeholders.len() > 8 {
                    if let Some((ph, _)) = live_placeholders.pop() {
                        let _ = vmem.virtual_free(ph, 0, MEM_RELEASE);
                    }
                }
            }
        }
    }

    // Drain remaining resources cleanly.
    for v in live_views {
        let _ = vmem.unmap_view_of_file(v, 0);
    }
    for h in live_mappings {
        let _ = vmem.close_file_mapping(h);
    }
    for (r, _) in live_regions {
        let _ = vmem.virtual_free(r, 0, MEM_RELEASE);
    }
    for (ph, _) in live_placeholders {
        let _ = vmem.virtual_free(ph, 0, MEM_RELEASE);
    }
    for p in live_heap_ptrs {
        let _ = vmem.heap_free(DEFAULT_PROCESS_HEAP, 0, p);
    }

    eprintln!("entry794_fuzz_1000_vmem: 1000/1000 ok (ok_ops={ok_ops})");
}
