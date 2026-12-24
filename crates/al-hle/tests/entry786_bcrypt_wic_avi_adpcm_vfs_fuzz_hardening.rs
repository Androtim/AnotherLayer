//! Entry #786: M13 Hardening regression tests and 4x 1,000-case deterministic fuzz harnesses
//! for BCrypt/Crypt32/ASN.1, WIC ICO/TIFF/JPEG decoders, AVI/ADPCM media parsers, and VFS sandbox.

use al_core::{ErrorKind, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::bcrypt_crypt32::{
    aes_cfb_decrypt, aes_cfb_encrypt, decode_der_oid, decode_key_data_blob, dpapi_protect,
    dpapi_unprotect, encode_der_oid, encode_der_tlv, encode_key_data_blob, hash_public_key_info,
    parse_der_tlv, HmacMd5, Md5, ParsedX509Cert, CALG_MD5, CALG_SHA1, CALG_SHA_256,
    CERT_NAME_ATTR_TYPE, CERT_NAME_EMAIL_TYPE, CERT_NAME_ISSUER_FLAG, CERT_NAME_RDN_TYPE,
    CERT_NAME_SIMPLE_DISPLAY_TYPE, MAX_DPAPI_PAYLOAD_BYTES,
};
use al_hle::d3d12_com::E_OUTOFMEMORY;
use al_hle::mfplat_adpcm::{
    alaw_to_pcm16, decode_ima_adpcm_block, decode_ms_adpcm_block, mulaw_to_pcm16, pcm16_to_alaw,
    pcm16_to_mulaw, CompressedWavCodec, CompressedWavOutputFormat, ParsedCompressedWav,
    MS_ADPCM_STANDARD_COEFS, WAVE_FORMAT_ALAW, WAVE_FORMAT_IMA_ADPCM, WAVE_FORMAT_MS_ADPCM,
    WAVE_FORMAT_MULAW,
};
use al_hle::mfplat_avi::{is_avi_bytes, parse_avi};
use al_hle::vfs::{
    is_reserved_win32_device_name, matches_win32_wildcard, normalize_mount_prefix,
    pack_dir_info_entries, split_guest_dir_and_pattern, DirInfoLayout, VfsDirEntry, VfsRouter,
    MAX_VFS_PATH_LEN,
};
use al_hle::wic_com::{decode_image_frames_with_dpi, WicPixelFormat, WINCODEC_ERR_BADIMAGE};
use al_hle::wic_ico_tiff::{decode_ico, decode_tiff_with_dpi};
use al_hle::wic_jpeg::decode_jpeg;
use al_hle::win64_os_ext::bcrypt::bcrypt_crypto::{AesKey, CryptoError};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// Deterministic SplitMix64 PRNG so every fuzz harness is 100% reproducible.
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }

    fn mutate_bytes(&mut self, base: &[u8], max_len: usize) -> Vec<u8> {
        let mut out = base.to_vec();
        let op = self.next_usize(6);
        match op {
            0 if !out.is_empty() => {
                // Flip 1..=8 random bytes.
                let flips = 1 + self.next_usize(8);
                for _ in 0..flips {
                    let idx = self.next_usize(out.len());
                    out[idx] ^= (self.next_u64() & 0xFF) as u8;
                }
            }
            1 if !out.is_empty() => {
                // Truncate to a random prefix.
                let cut = self.next_usize(out.len());
                out.truncate(cut);
            }
            2 => {
                // Overwrite a short slice with extreme bytes (0x00 or 0xFF).
                if !out.is_empty() {
                    let start = self.next_usize(out.len());
                    let len = (1 + self.next_usize(16)).min(out.len() - start);
                    let fill = if (self.next_u64() & 1) == 0 {
                        0xFF
                    } else {
                        0x00
                    };
                    out[start..start + len].fill(fill);
                }
            }
            3 => {
                // Append random trailing bytes.
                let add = 1 + self.next_usize(32);
                let mut extra = vec![0u8; add];
                self.fill_bytes(&mut extra);
                out.extend_from_slice(&extra);
            }
            4 if out.len() > 2 => {
                // Splice out a random middle chunk.
                let a = self.next_usize(out.len() - 1);
                let b = a + 1 + self.next_usize(out.len() - a - 1);
                out.drain(a..b);
            }
            _ => {
                // Pure random buffer.
                let len = self.next_usize(max_len.max(1));
                out.resize(len, 0);
                self.fill_bytes(&mut out);
            }
        }
        if out.len() > max_len {
            out.truncate(max_len);
        }
        out
    }
}

fn test_recorder() -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        "entry786-fuzz",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

fn make_temp_sandbox(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "al_entry786_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("create temp sandbox");
    dir
}

fn riff_chunk(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len() + (payload.len() & 1));
    out.extend_from_slice(id);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if (payload.len() & 1) != 0 {
        out.push(0);
    }
    out
}

fn riff_list(list_type: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(4 + body.len());
    payload.extend_from_slice(list_type);
    payload.extend_from_slice(body);
    riff_chunk(b"LIST", &payload)
}

// ============================================================================
// Targeted Regression Tests for Every Concrete Bug Fixed
// ============================================================================

#[test]
fn regression_bcrypt_oid_base128_overflow_and_dpapi_description_cap() {
    // 1. Base-128 OID subidentifier > 64 bits previously wrapped silently via checked_shl(7).
    let mut overflow_oid = vec![0x2Au8]; // 1.2
    overflow_oid.extend_from_slice(&[0xFF; 10]); // 70 bits of 1s
    overflow_oid.push(0x7F);
    assert!(
        decode_der_oid(&overflow_oid).is_none(),
        "OID arc overflowing u64 must be rejected"
    );

    // 2. Excessively many OID arcs (> 128) must be rejected cleanly.
    let huge_arcs = vec![0x01u8; 200];
    assert!(
        decode_der_oid(&huge_arcs).is_none(),
        "OID with >128 arcs must be rejected"
    );

    // 3. Valid 64-bit boundary OID still decodes cleanly.
    let valid_oid_tlv = encode_der_oid("2.999.18446744073709551615").expect("encode max u64 arc");
    let tlv = parse_der_tlv(&valid_oid_tlv).expect("parse OID TLV");
    assert_eq!(
        decode_der_oid(tlv.value).as_deref(),
        Some("2.999.18446744073709551615")
    );

    // 4. DPAPI unprotect rejects forged header where descr_len + pt_len > MAX_DPAPI_PAYLOAD_BYTES.
    let master = [0x33u8; 32];
    let mut forged = vec![0u8; 52];
    forged[0..8].copy_from_slice(b"ALDPAPI1");
    forged[8..12].copy_from_slice(&1u32.to_le_bytes());
    let huge_descr = (MAX_DPAPI_PAYLOAD_BYTES as u32) + 2;
    forged[28..32].copy_from_slice(&huge_descr.to_le_bytes());
    forged[32..36].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        dpapi_unprotect(&master, &forged, b""),
        Err(CryptoError::InvalidInputLength)
    );

    // 5. X.509 explicit [0] version wrapper with trailing garbage is rejected.
    let mut bad_ver = encode_der_tlv(0x02, &[2]);
    bad_ver.extend_from_slice(&encode_der_tlv(0x02, &[99]));
    let bad_cert = encode_der_tlv(0x30, &encode_der_tlv(0x30, &encode_der_tlv(0xA0, &bad_ver)));
    assert!(ParsedX509Cert::parse(&bad_cert).is_none());
}

#[test]
fn regression_tiff_lzw_full_table_and_tile_amplification_bomb() {
    // 1. Tile-overhang / shared-offset decompression amplification bomb:
    //    16384x1 RGB image (64 KiB output) with 1024 tiles of 16x16384 (2 MiB each -> 2 GiB total
    //    decompression) all pointing to the same tiny PackBits stream.
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II\x2a\x00");
    tiff.extend_from_slice(&0u32.to_le_bytes()); // IFD offset patched below

    // Minimal PackBits payload (not even reached once budget guard trips).
    let tile_data_off = tiff.len() as u32;
    tiff.extend_from_slice(&[0x81u8, 0x00]); // repeat 0x00 x 128

    let tile_count = 1024usize;
    let offsets_off = tiff.len() as u32;
    for _ in 0..tile_count {
        tiff.extend_from_slice(&tile_data_off.to_le_bytes());
    }
    let counts_off = tiff.len() as u32;
    for _ in 0..tile_count {
        tiff.extend_from_slice(&2u32.to_le_bytes());
    }
    let bps_off = tiff.len() as u32;
    for _ in 0..4 {
        tiff.extend_from_slice(&16u16.to_le_bytes());
    }

    let ifd_off = tiff.len() as u32;
    tiff[4..8].copy_from_slice(&ifd_off.to_le_bytes());

    let entries: Vec<(u16, u16, u32, [u8; 4])> = vec![
        (256, 4, 1, 16384u32.to_le_bytes()), // ImageWidth = 16384
        (257, 4, 1, 1u32.to_le_bytes()),     // ImageLength = 1
        (258, 3, 4, bps_off.to_le_bytes()),  // BitsPerSample = [16,16,16,16]
        (259, 3, 1, [0x05, 0x80, 0, 0]),     // Compression = PackBits (32773)
        (262, 3, 1, [2, 0, 0, 0]),           // Photometric = RGB
        (277, 3, 1, [4, 0, 0, 0]),           // SamplesPerPixel = 4
        (322, 4, 1, 16u32.to_le_bytes()),    // TileWidth = 16
        (323, 4, 1, 16384u32.to_le_bytes()), // TileLength = 16384
        (324, 4, tile_count as u32, offsets_off.to_le_bytes()),
        (325, 4, tile_count as u32, counts_off.to_le_bytes()),
    ];
    tiff.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ftype, count, val) in entries {
        tiff.extend_from_slice(&tag.to_le_bytes());
        tiff.extend_from_slice(&ftype.to_le_bytes());
        tiff.extend_from_slice(&count.to_le_bytes());
        tiff.extend_from_slice(&val);
    }
    tiff.extend_from_slice(&0u32.to_le_bytes());

    let err = decode_tiff_with_dpi(&tiff).unwrap_err();
    assert_eq!(
        err, E_OUTOFMEMORY,
        "tile overhang decompression bomb must fail fast with E_OUTOFMEMORY"
    );

    // 2. LZW full-table code 4095 must return BADIMAGE instead of setting prev_code = Some(4095).
    //    Emit CLEAR (256), then 3838 literal codes (filling next_code from 258 up to 4095),
    //    then code 4095 (12-bit 0xFFF), then EOI (257).
    let mut bit_buf = 0u32;
    let mut bit_cnt = 0u8;
    let mut lzw_stream = Vec::new();
    let mut push_code = |code: u16, width: u8| {
        bit_buf = (bit_buf << width) | u32::from(code);
        bit_cnt += width;
        while bit_cnt >= 8 {
            bit_cnt -= 8;
            lzw_stream.push(((bit_buf >> bit_cnt) & 0xFF) as u8);
        }
    };
    let mut code_width = 9u8;
    let mut next_code = 258u16;
    push_code(256, code_width); // CLEAR
    push_code(0, code_width); // first literal (prev_code = 0)
    while next_code < 4095 {
        push_code(next_code & 0xFF, code_width);
        next_code += 1;
        if matches!(next_code, 511 | 1023 | 2047) {
            code_width += 1;
        }
    }
    // Now next_code == 4095 and code_width == 12. Send invalid code 4095.
    push_code(4095, 12);
    push_code(257, 12);
    if bit_cnt > 0 {
        lzw_stream.push(((bit_buf << (8 - bit_cnt)) & 0xFF) as u8);
    }

    let mut lzw_tiff = Vec::new();
    lzw_tiff.extend_from_slice(b"II\x2a\x00");
    lzw_tiff.extend_from_slice(&0u32.to_le_bytes());
    let strip_off = lzw_tiff.len() as u32;
    lzw_tiff.extend_from_slice(&lzw_stream);
    if lzw_tiff.len() % 2 == 1 {
        lzw_tiff.push(0);
    }
    let ifd_off = lzw_tiff.len() as u32;
    lzw_tiff[4..8].copy_from_slice(&ifd_off.to_le_bytes());
    let lzw_entries: Vec<(u16, u16, u32, [u8; 4])> = vec![
        (256, 4, 1, 5000u32.to_le_bytes()), // ImageWidth = 5000 (needs > 3838 bytes)
        (257, 4, 1, 1u32.to_le_bytes()),    // ImageLength = 1
        (258, 3, 1, [8, 0, 0, 0]),          // BitsPerSample = 8
        (259, 3, 1, [5, 0, 0, 0]),          // Compression = LZW
        (262, 3, 1, [1, 0, 0, 0]),          // Photometric = BlackIsZero
        (273, 4, 1, strip_off.to_le_bytes()),
        (277, 3, 1, [1, 0, 0, 0]),
        (278, 4, 1, 1u32.to_le_bytes()),
        (279, 4, 1, (lzw_stream.len() as u32).to_le_bytes()),
    ];
    lzw_tiff.extend_from_slice(&(lzw_entries.len() as u16).to_le_bytes());
    for (tag, ftype, count, val) in lzw_entries {
        lzw_tiff.extend_from_slice(&tag.to_le_bytes());
        lzw_tiff.extend_from_slice(&ftype.to_le_bytes());
        lzw_tiff.extend_from_slice(&count.to_le_bytes());
        lzw_tiff.extend_from_slice(&val);
    }
    lzw_tiff.extend_from_slice(&0u32.to_le_bytes());

    let err = decode_tiff_with_dpi(&lzw_tiff).unwrap_err();
    assert_eq!(
        err, WINCODEC_ERR_BADIMAGE,
        "LZW code 4095 at full dictionary must return BADIMAGE"
    );
}

#[test]
fn regression_jpeg_baseline_16bit_dqt_dc_overflow_no_panic() {
    // Construct a 136x8 (17 MCUs) grayscale SOF0 JPEG with 16-bit DQT (qtable[0] = 65535)
    // where each MCU adds DC diff = +2047 (17 * 2047 * 65535 = 2,280,552,465 > i32::MAX).
    // Previously panicked in debug builds with `attempt to multiply with overflow`.
    let mut jpeg = Vec::new();
    jpeg.extend_from_slice(&[0xFF, 0xD8]); // SOI
                                           // 16-bit DQT (pq=1, tq=0) with qtable[0..64] = 65535
    jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x83, 0x10]);
    for _ in 0..64 {
        jpeg.extend_from_slice(&65535u16.to_be_bytes());
    }
    // SOF0: 136x8, 1 component
    jpeg.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x88, 0x01, 0x01, 0x11, 0x00,
    ]);
    // DHT DC0: 1 code of len 1 (`0` -> ssss = 11)
    jpeg.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11,
    ]);
    // DHT AC0: 1 code of len 1 (`0` -> EOB = 0x00)
    jpeg.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x10, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    // SOS
    jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
    // Entropy: 17 MCUs, each = `0` (DC ssss=11) + 11x `1` (+2047) + `0` (AC EOB) = 13 bits.
    let mut bit_buf = 0u32;
    let mut bit_cnt = 0u8;
    for _ in 0..17 {
        // 13 bits: 0_11111111111_0 = 0x0FFE
        bit_buf = (bit_buf << 13) | 0x0FFE;
        bit_cnt += 13;
        while bit_cnt >= 8 {
            bit_cnt -= 8;
            let b = ((bit_buf >> bit_cnt) & 0xFF) as u8;
            jpeg.push(b);
            if b == 0xFF {
                jpeg.push(0x00); // byte stuffing
            }
        }
    }
    if bit_cnt > 0 {
        let b = ((bit_buf << (8 - bit_cnt)) & 0xFF) as u8;
        jpeg.push(b);
        if b == 0xFF {
            jpeg.push(0x00);
        }
    }
    jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI

    let img = decode_jpeg(&jpeg).expect("16-bit DQT DC overflow must saturate cleanly");
    assert_eq!((img.width, img.height), (136, 8));
    assert_eq!(img.format, WicPixelFormat::Gray8);
    assert_eq!(img.pixels[0], 255);
    assert_eq!(img.pixels[135], 255);
}

#[test]
fn regression_avi_excessive_movi_lists_and_duration_saturation() {
    // 1. Construct an AVI with 100 empty LIST movi chunks to verify the MAX_AVI_MOVI_LISTS cap
    //    rejects quadratic idx1 amplification cleanly.
    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&33_333u32.to_le_bytes());
    avih[16..20].copy_from_slice(&1u32.to_le_bytes());
    avih[24..28].copy_from_slice(&1u32.to_le_bytes());
    avih[32..36].copy_from_slice(&16u32.to_le_bytes());
    avih[36..40].copy_from_slice(&16u32.to_le_bytes());

    let mut strh = vec![0u8; 56];
    strh[0..4].copy_from_slice(b"vids");
    strh[4..8].copy_from_slice(b"H264");
    strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    strh[24..28].copy_from_slice(&30u32.to_le_bytes());
    strh[32..36].copy_from_slice(&1u32.to_le_bytes());

    let mut strf = vec![0u8; 40];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&16i32.to_le_bytes());
    strf[8..12].copy_from_slice(&16i32.to_le_bytes());
    strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    strf[14..16].copy_from_slice(&24u16.to_le_bytes());
    strf[16..20].copy_from_slice(b"H264");

    let mut strl_body = riff_chunk(b"strh", &strh);
    strl_body.extend_from_slice(&riff_chunk(b"strf", &strf));
    let mut hdrl_body = riff_chunk(b"avih", &avih);
    hdrl_body.extend_from_slice(&riff_list(b"strl", &strl_body));

    let mut body = riff_list(b"hdrl", &hdrl_body);
    for _ in 0..100 {
        body.extend_from_slice(&riff_list(b"movi", &[]));
    }
    let mut avi = Vec::new();
    avi.extend_from_slice(b"RIFF");
    avi.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
    avi.extend_from_slice(b"AVI ");
    avi.extend_from_slice(&body);
    assert!(parse_avi(&avi).is_err(), ">64 LIST movi chunks must fail");

    // 2. Extreme scale/frames duration saturates to u64::MAX instead of wrapping.
    let mut strh_ext = strh;
    strh_ext[20..24].copy_from_slice(&u32::MAX.to_le_bytes()); // scale = u32::MAX
    strh_ext[24..28].copy_from_slice(&1u32.to_le_bytes()); // rate = 1
    strh_ext[32..36].copy_from_slice(&u32::MAX.to_le_bytes()); // length = u32::MAX
    let mut strl_ext = riff_chunk(b"strh", &strh_ext);
    strl_ext.extend_from_slice(&riff_chunk(b"strf", &strf));
    let mut hdrl_ext = riff_chunk(b"avih", &avih);
    hdrl_ext.extend_from_slice(&riff_list(b"strl", &strl_ext));
    let mut body_ext = riff_list(b"hdrl", &hdrl_ext);
    body_ext.extend_from_slice(&riff_list(b"movi", &[]));
    let mut avi_ext = Vec::new();
    avi_ext.extend_from_slice(b"RIFF");
    avi_ext.extend_from_slice(&((4 + body_ext.len()) as u32).to_le_bytes());
    avi_ext.extend_from_slice(b"AVI ");
    avi_ext.extend_from_slice(&body_ext);

    let parsed = parse_avi(&avi_ext).expect("extreme duration AVI parses safely");
    assert_eq!(parsed.duration_100ns, u64::MAX);
}

#[test]
fn regression_adpcm_fact_single_tail_frame_and_mutated_fields_no_panic() {
    // 1. Two-block MS-ADPCM stream with samples_per_block = 6 and fact_samples = Some(7)
    //    leaves exactly 1 frame in block 1. Previously failed with MF_E_INVALIDMEDIATYPE.
    let block_align: u16 = 9; // 7-byte mono header + 2 payload bytes = 6 frames
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&WAVE_FORMAT_MS_ADPCM.to_le_bytes());
    fmt.extend_from_slice(&1u16.to_le_bytes()); // mono
    fmt.extend_from_slice(&8_000u32.to_le_bytes());
    fmt.extend_from_slice(&4_000u32.to_le_bytes());
    fmt.extend_from_slice(&block_align.to_le_bytes());
    fmt.extend_from_slice(&4u16.to_le_bytes());
    fmt.extend_from_slice(&32u16.to_le_bytes());
    fmt.extend_from_slice(&6u16.to_le_bytes()); // wSamplesPerBlock = 6
    fmt.extend_from_slice(&7u16.to_le_bytes());
    for &(c1, c2) in &MS_ADPCM_STANDARD_COEFS {
        fmt.extend_from_slice(&c1.to_le_bytes());
        fmt.extend_from_slice(&c2.to_le_bytes());
    }
    let b0 = [0u8, 16, 0, 200, 0, 100, 0, 0x00, 0x00];
    let b1 = [0u8, 16, 0, 0x90, 0x01, 0x2C, 0x01, 0x00, 0x00]; // samp1=400, samp2=300
    let mut data = Vec::new();
    data.extend_from_slice(&b0);
    data.extend_from_slice(&b1);

    let parsed = ParsedCompressedWav::parse_chunks(WAVE_FORMAT_MS_ADPCM, &fmt, &data, Some(7))
        .expect("parse MS-ADPCM with fact=7");
    let c0 = parsed
        .read_decoded_chunk(0, 1, CompressedWavOutputFormat::Pcm16)
        .expect("block 0")
        .expect("some block 0");
    assert_eq!(c0.data.len(), 12); // 6 frames * 2 bytes
    let c1 = parsed
        .read_decoded_chunk(1, 1, CompressedWavOutputFormat::Pcm16)
        .expect("block 1 with 1 remaining frame must succeed")
        .expect("some block 1");
    assert_eq!(c1.data.len(), 2); // 1 frame * 2 bytes (iSamp2 = 300)
    assert_eq!(i16::from_le_bytes([c1.data[0], c1.data[1]]), 300);

    // 2. Forged wSamplesPerBlock = 65535 on a 9-byte MS-ADPCM block is clamped to physical max (6).
    let mut fmt_inflated = fmt.clone();
    fmt_inflated[18..20].copy_from_slice(&u16::MAX.to_le_bytes());
    let clamped =
        ParsedCompressedWav::parse_chunks(WAVE_FORMAT_MS_ADPCM, &fmt_inflated, &data, None)
            .expect("clamped MS-ADPCM");
    assert_eq!(clamped.codec.samples_per_block(), 6);
    assert_eq!(clamped.total_frames, 12);

    // 3. Mutated public fields (sample_rate=0, channels=0, samples_per_block=0, huge cursor)
    //    never panic with divide-by-zero or overflow.
    let mut bad = parsed;
    bad.sample_rate = 0;
    assert_eq!(bad.duration_100ns(), 0);
    assert_eq!(bad.sample_timestamp_100ns(0), None);
    assert!(bad
        .read_decoded_chunk(0, 1, CompressedWavOutputFormat::Pcm16)
        .is_err());
    bad.sample_rate = 8000;
    bad.channels = 0;
    assert!(bad
        .read_decoded_chunk(0, 1, CompressedWavOutputFormat::Pcm16)
        .is_err());
    bad.channels = 1;
    bad.codec = CompressedWavCodec::ImaAdpcm {
        samples_per_block: 0,
    };
    assert_eq!(bad.seek_cursor(1_000_000), bad.num_blocks);
    bad.num_blocks = usize::MAX;
    bad.codec = CompressedWavCodec::ImaAdpcm {
        samples_per_block: 1024,
    };
    assert_eq!(bad.sample_timestamp_100ns(usize::MAX - 1), None);
    assert!(bad
        .read_decoded_chunk(usize::MAX - 1, 1, CompressedWavOutputFormat::Pcm16)
        .is_err());
}

#[test]
fn regression_vfs_nt_namespace_console_devices_wildcard_and_huge_read() {
    let sandbox = make_temp_sandbox("regression");
    fs::write(sandbox.join("hello.txt"), b"0123456789ABCDEF").expect("write sample");

    let vfs = VfsRouter::default();
    vfs.mount_root("T:\\", &sandbox).expect("mount T:");
    vfs.mount_root("/content", &sandbox)
        .expect("mount /content");

    // 1. NT object-manager / device prefixes and console device names rejected.
    for bad in [
        r"\?\C:\Windows\win.ini",
        r"\??\C:\Windows\win.ini",
        r"/?/C:/Windows/win.ini",
        r"/??/C:/Windows/win.ini",
        r"\Device\HarddiskVolume1\Windows\win.ini",
        r"\DosDevices\C:\Windows\win.ini",
        r"\Global??\C:\Windows\win.ini",
        r"T:\CONIN$",
        r"T:\CONOUT$.txt",
        r"T:\conin$ .",
    ] {
        let err = vfs.resolve_guest_path(bad).unwrap_err();
        assert_eq!(
            err.kind(),
            ErrorKind::PolicyViolation,
            "expected PolicyViolation for {bad}"
        );
    }

    // 2. NT namespace mount prefixes and ADS mount prefixes rejected.
    for bad_mount in [r"\??", r"\?", "/Device/foo", "/content:ads"] {
        assert!(
            normalize_mount_prefix(bad_mount).is_err(),
            "mount prefix {bad_mount} must be rejected"
        );
    }

    // 3. split_guest_dir_and_pattern rejects traversal, ADS, and oversized patterns.
    for bad_pat in [r"T:\dir\..", r"T:\dir\...", r"T:\dir\file.txt:stream"] {
        let err = split_guest_dir_and_pattern(bad_pat).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);
    }
    let giant = format!("T:\\{}", "a".repeat(MAX_VFS_PATH_LEN + 1));
    assert_eq!(
        split_guest_dir_and_pattern(&giant).unwrap_err().kind(),
        ErrorKind::PolicyViolation
    );

    // 4. Huge read_file / read_file_at request (usize::MAX) does not OOM.
    let rec = test_recorder();
    let h = vfs
        .create_file("T:\\hello.txt", true, &rec)
        .expect("open hello.txt");
    let full = vfs
        .read_file(h, usize::MAX, &rec)
        .expect("read_file(usize::MAX) bounded by file size");
    assert_eq!(full, b"0123456789ABCDEF");
    let at = vfs
        .read_file_at(h, 10, usize::MAX, &rec)
        .expect("read_file_at(usize::MAX) bounded by remaining bytes");
    assert_eq!(at, b"ABCDEF");
    let past_eof = vfs
        .read_file_at(h, 9999, usize::MAX, &rec)
        .expect("read past EOF returns empty");
    assert!(past_eof.is_empty());
    assert!(vfs.close_handle(h, &rec));

    let _ = fs::remove_dir_all(&sandbox);
}

// ============================================================================
// 4x 1,000-Case Deterministic Fuzz Harnesses
// ============================================================================

#[test]
fn fuzz_1000_bcrypt_crypt32_der_x509_dpapi_and_blobs() {
    let mut rng = SplitMix64::new(0x0786_B001_CAFE_BABE);
    let master_key = [0xA5u8; 32];
    let aes_key = AesKey::new(&master_key).expect("valid AES-256 key");
    let valid_blob = encode_key_data_blob(&master_key);
    let valid_dpapi =
        dpapi_protect(&master_key, b"hello-dpapi", &[0x0041, 0x0042], b"ent", 1).expect("protect");
    let valid_oid = encode_der_oid("1.2.840.113549.1.1.11").expect("oid");

    let seeds: [&[u8]; 3] = [&valid_blob, &valid_dpapi, &valid_oid];
    let mut parsed_certs = 0usize;
    let mut parsed_tlvs = 0usize;

    for i in 0..1_000usize {
        let base = seeds[i % seeds.len()];
        let buf = rng.mutate_bytes(base, 512);

        // ASN.1 DER TLV + OID + X.509 certificate parser
        if let Some(tlv) = parse_der_tlv(&buf) {
            parsed_tlvs += 1;
            let _ = decode_der_oid(tlv.value);
        }
        let _ = decode_der_oid(&buf);
        if let Some(cert) = ParsedX509Cert::parse(&buf) {
            parsed_certs += 1;
            let _ = cert.format_name_string(CERT_NAME_SIMPLE_DISPLAY_TYPE, 0, None);
            let _ = cert.format_name_string(CERT_NAME_RDN_TYPE, CERT_NAME_ISSUER_FLAG, None);
            let _ = cert.format_name_string(CERT_NAME_EMAIL_TYPE, 0, None);
            let _ = cert.format_name_string(CERT_NAME_ATTR_TYPE, 0, Some("2.5.4.3"));
            let _ = hash_public_key_info(CALG_SHA_256, &cert.spki_der);
        }

        // KeyDataBlob + DPAPI envelope + hashing + AES-CFB
        let _ = decode_key_data_blob(&buf);
        let _ = dpapi_unprotect(&master_key, &buf, b"ent");
        let _ = hash_public_key_info([0, CALG_MD5, CALG_SHA1, CALG_SHA_256, 0xFFFF][i % 5], &buf);

        let mut md5 = Md5::new();
        md5.update(&buf);
        let _ = md5.finalize();
        let _ = HmacMd5::mac(&buf[..buf.len().min(80)], &buf);

        let mut iv = [0x11u8; 16];
        let fb = i % 18; // exercises invalid 0 and 17 as well as valid 1..=16
        if let Ok(ct) = aes_cfb_encrypt(&aes_key, &mut iv, &buf[..buf.len().min(64)], fb) {
            let mut iv_dec = [0x11u8; 16];
            let pt = aes_cfb_decrypt(&aes_key, &mut iv_dec, &ct, fb).expect("CFB round-trip");
            assert_eq!(pt, &buf[..buf.len().min(64)]);
        }
    }

    assert!(parsed_tlvs > 0, "fuzz harness should exercise TLV decoding");
    let _ = parsed_certs;
}

#[test]
fn fuzz_1000_wic_ico_tiff_and_jpeg_decoders() {
    let mut rng = SplitMix64::new(0x0786_C002_DEAD_BEEF);

    // Seed 1: minimal 1x1 32-bit DIB ICO
    let mut dib = vec![0u8; 40];
    dib[0..4].copy_from_slice(&40u32.to_le_bytes());
    dib[4..8].copy_from_slice(&1i32.to_le_bytes());
    dib[8..12].copy_from_slice(&2i32.to_le_bytes());
    dib[12..14].copy_from_slice(&1u16.to_le_bytes());
    dib[14..16].copy_from_slice(&32u16.to_le_bytes());
    dib.extend_from_slice(&[0x10, 0x20, 0x30, 0xFF]); // XOR pixel
    dib.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]); // AND mask
    let mut seed_ico = vec![0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 32, 0];
    seed_ico.extend_from_slice(&(dib.len() as u32).to_le_bytes());
    seed_ico.extend_from_slice(&22u32.to_le_bytes());
    seed_ico.extend_from_slice(&dib);

    // Seed 2: minimal 2x2 uncompressed LE TIFF
    let mut seed_tiff = Vec::new();
    seed_tiff.extend_from_slice(b"II\x2a\x00");
    seed_tiff.extend_from_slice(&12u32.to_le_bytes()); // IFD at offset 12
    seed_tiff.extend_from_slice(&[10, 20, 30, 40]); // 4 gray pixels at offset 8
    let tiff_entries: [(u16, u16, u32, [u8; 4]); 8] = [
        (256, 4, 1, 2u32.to_le_bytes()),
        (257, 4, 1, 2u32.to_le_bytes()),
        (258, 3, 1, [8, 0, 0, 0]),
        (259, 3, 1, [1, 0, 0, 0]),
        (262, 3, 1, [1, 0, 0, 0]),
        (273, 4, 1, 8u32.to_le_bytes()),
        (277, 3, 1, [1, 0, 0, 0]),
        (279, 4, 1, 4u32.to_le_bytes()),
    ];
    seed_tiff.extend_from_slice(&(tiff_entries.len() as u16).to_le_bytes());
    for (t, ft, c, v) in tiff_entries {
        seed_tiff.extend_from_slice(&t.to_le_bytes());
        seed_tiff.extend_from_slice(&ft.to_le_bytes());
        seed_tiff.extend_from_slice(&c.to_le_bytes());
        seed_tiff.extend_from_slice(&v);
    }
    seed_tiff.extend_from_slice(&0u32.to_le_bytes());

    // Seed 3: minimal 8x8 grayscale baseline JPEG
    let mut seed_jpeg = Vec::new();
    seed_jpeg.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00]);
    seed_jpeg.extend_from_slice(&[1u8; 64]);
    seed_jpeg.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
    ]);
    seed_jpeg.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    seed_jpeg.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x10, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    seed_jpeg.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x00, 0xFF, 0xD9,
    ]);

    // Sanity-check all three valid seeds decode cleanly.
    assert!(decode_ico(&seed_ico).is_ok());
    assert!(decode_tiff_with_dpi(&seed_tiff).is_ok());
    assert!(decode_jpeg(&seed_jpeg).is_ok());

    let seeds: [&[u8]; 3] = [&seed_ico, &seed_tiff, &seed_jpeg];
    for i in 0..1_000usize {
        let base = seeds[i % seeds.len()];
        let mut buf = rng.mutate_bytes(base, 2048);

        // Occasionally force BE TIFF or progressive SOF2 headers to widen coverage.
        if i % 11 == 0 && buf.len() >= 4 {
            buf[0..4].copy_from_slice(b"MM\x00\x2a");
        } else if i % 13 == 0 && buf.len() >= 2 {
            buf[0..2].copy_from_slice(&[0xFF, 0xD8]);
            for w in buf.windows(2).enumerate() {
                if w.1 == [0xFF, 0xC0] {
                    let idx = w.0 + 1;
                    buf[idx] = 0xC2;
                    break;
                }
            }
        }

        let _ = decode_ico(&buf);
        let _ = decode_tiff_with_dpi(&buf);
        let _ = decode_jpeg(&buf);
        let _ = decode_image_frames_with_dpi(&buf);
    }
}

#[test]
fn fuzz_1000_mfplat_avi_and_adpcm_parsers_and_decoders() {
    let mut rng = SplitMix64::new(0x0786_D003_FACE_FEED);

    // Seed AVI with 1 video stream + 1 MS-ADPCM audio stream.
    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&100_000u32.to_le_bytes());
    avih[16..20].copy_from_slice(&2u32.to_le_bytes());
    avih[24..28].copy_from_slice(&2u32.to_le_bytes());
    avih[32..36].copy_from_slice(&16u32.to_le_bytes());
    avih[36..40].copy_from_slice(&16u32.to_le_bytes());

    let mut vstrh = vec![0u8; 56];
    vstrh[0..4].copy_from_slice(b"vids");
    vstrh[4..8].copy_from_slice(b"H264");
    vstrh[20..24].copy_from_slice(&1u32.to_le_bytes());
    vstrh[24..28].copy_from_slice(&10u32.to_le_bytes());
    let mut vstrf = vec![0u8; 40];
    vstrf[0..4].copy_from_slice(&40u32.to_le_bytes());
    vstrf[4..8].copy_from_slice(&16i32.to_le_bytes());
    vstrf[8..12].copy_from_slice(&16i32.to_le_bytes());
    vstrf[12..14].copy_from_slice(&1u16.to_le_bytes());
    vstrf[14..16].copy_from_slice(&24u16.to_le_bytes());
    vstrf[16..20].copy_from_slice(b"H264");

    let mut astrh = vec![0u8; 56];
    astrh[0..4].copy_from_slice(b"auds");
    astrh[20..24].copy_from_slice(&1u32.to_le_bytes());
    astrh[24..28].copy_from_slice(&8000u32.to_le_bytes());
    let mut astrf = Vec::new();
    astrf.extend_from_slice(&WAVE_FORMAT_MULAW.to_le_bytes());
    astrf.extend_from_slice(&1u16.to_le_bytes());
    astrf.extend_from_slice(&8000u32.to_le_bytes());
    astrf.extend_from_slice(&8000u32.to_le_bytes());
    astrf.extend_from_slice(&1u16.to_le_bytes());
    astrf.extend_from_slice(&8u16.to_le_bytes());

    let mut strl0 = riff_chunk(b"strh", &vstrh);
    strl0.extend_from_slice(&riff_chunk(b"strf", &vstrf));
    let mut strl1 = riff_chunk(b"strh", &astrh);
    strl1.extend_from_slice(&riff_chunk(b"strf", &astrf));
    let mut hdrl = riff_chunk(b"avih", &avih);
    hdrl.extend_from_slice(&riff_list(b"strl", &strl0));
    hdrl.extend_from_slice(&riff_list(b"strl", &strl1));

    let mut movi_body = riff_chunk(b"00dc", b"\x00\x00\x00\x01\x65key");
    movi_body.extend_from_slice(&riff_chunk(b"01wb", &[0xFF, 0x80, 0x00, 0x7F]));
    let mut avi_body = riff_list(b"hdrl", &hdrl);
    avi_body.extend_from_slice(&riff_list(b"movi", &movi_body));
    let mut seed_avi = Vec::new();
    seed_avi.extend_from_slice(b"RIFF");
    seed_avi.extend_from_slice(&((4 + avi_body.len()) as u32).to_le_bytes());
    seed_avi.extend_from_slice(b"AVI ");
    seed_avi.extend_from_slice(&avi_body);
    assert!(is_avi_bytes(&seed_avi));
    assert!(parse_avi(&seed_avi).is_ok());

    let tags = [
        WAVE_FORMAT_MS_ADPCM,
        WAVE_FORMAT_ALAW,
        WAVE_FORMAT_MULAW,
        WAVE_FORMAT_IMA_ADPCM,
        0x0001,
        0xFFFF,
    ];

    for i in 0..1_000usize {
        let avi_buf = rng.mutate_bytes(&seed_avi, 2048);
        if let Ok(parsed) = parse_avi(&avi_buf) {
            for s in &parsed.streams {
                let _ = s.duration_100ns();
                let _ = s.seek_cursor((rng.next_u64() as i64).wrapping_sub(1_000_000));
                let _ = s.sample_timestamp_100ns(rng.next_usize(8));
            }
        }

        // Fuzz compressed WAV chunk parser + block decoders directly.
        let mut fmt_buf = vec![0u8; rng.next_usize(128)];
        rng.fill_bytes(&mut fmt_buf);
        let mut data_buf = vec![0u8; rng.next_usize(256)];
        rng.fill_bytes(&mut data_buf);
        let tag = tags[i % tags.len()];
        let fact = if i % 3 == 0 {
            Some((rng.next_u64() & 0xFFFF) as u32)
        } else {
            None
        };
        if let Ok(cwav) = ParsedCompressedWav::parse_chunks(tag, &fmt_buf, &data_buf, fact) {
            let _ = cwav.duration_100ns();
            let cur = cwav.seek_cursor(rng.next_u64() as i64);
            let _ = cwav.sample_timestamp_100ns(cur);
            let out_fmt = if i % 2 == 0 {
                CompressedWavOutputFormat::Pcm16
            } else {
                CompressedWavOutputFormat::Float32
            };
            let _ = cwav.read_decoded_chunk(0, 64, out_fmt);
            let _ = cwav.read_decoded_chunk(cur, 64, out_fmt);
        }

        let ch = (i % 4) as u16; // exercises 0, 1, 2, 3
        let spb = rng.next_usize(512);
        let mut pcm_out = Vec::new();
        let _ = decode_ms_adpcm_block(&data_buf, ch, spb, &MS_ADPCM_STANDARD_COEFS, &mut pcm_out);
        pcm_out.clear();
        let _ = decode_ima_adpcm_block(&data_buf, ch, spb, &mut pcm_out);

        let b = (i & 0xFF) as u8;
        let _ = pcm16_to_alaw(alaw_to_pcm16(b));
        let _ = pcm16_to_mulaw(mulaw_to_pcm16(b));
    }
}

#[test]
fn fuzz_1000_vfs_path_normalization_sandbox_and_dir_packing() {
    let mut rng = SplitMix64::new(0x0786_E004_1234_5678);
    let sandbox = make_temp_sandbox("fuzz");
    let canonical_sandbox = fs::canonicalize(&sandbox).expect("canonical sandbox");
    let sub = sandbox.join("assets");
    fs::create_dir_all(&sub).expect("create assets");
    fs::write(sub.join("ok.bin"), b"payload").expect("write ok.bin");

    let vfs = VfsRouter::default();
    vfs.mount_root("T:\\", &sandbox).expect("mount T:");
    vfs.mount_root("/content", &sandbox)
        .expect("mount /content");
    vfs.set_guest_cwd(r"T:\assets");

    let prefixes = [
        "T:\\",
        "t:/",
        "/content/",
        "\\\\?\\T:\\",
        "\\??\\T:\\",
        "\\?\\T:\\",
        "/?/T:/",
        "/??/T:/",
        "\\\\.\\",
        "\\\\server\\share\\",
        "/\\server\\share\\",
        "\\Device\\HarddiskVolume1\\",
        "\\DosDevices\\T:\\",
        "C:\\Windows\\",
        "",
    ];
    let segments = [
        "assets",
        "ok.bin",
        "..",
        "...",
        ".. ",
        " ..",
        ".",
        "CON",
        "nul.txt",
        "COM1",
        "LPT9.dat",
        "CONIN$",
        "CONOUT$",
        "file:ads",
        "sub:stream",
        "a\0b",
        "日本語",
        "*.bin",
        "a?b*",
        "",
    ];
    let seps = ["\\", "/", "\\/", "/\\", "//"];

    let layouts = [
        DirInfoLayout::Names,
        DirInfoLayout::Directory,
        DirInfoLayout::FullDirectory,
        DirInfoLayout::BothDirectory,
        DirInfoLayout::IdBothDirectory,
        DirInfoLayout::IdFullDirectory,
        DirInfoLayout::IdExtdDirectory,
    ];

    let mut allowed_count = 0usize;
    let mut denied_count = 0usize;

    for i in 0..1_000usize {
        let mut path = String::from(prefixes[rng.next_usize(prefixes.len())]);
        let seg_count = 1 + rng.next_usize(6);
        for s in 0..seg_count {
            if s > 0 {
                path.push_str(seps[rng.next_usize(seps.len())]);
            }
            path.push_str(segments[rng.next_usize(segments.len())]);
        }

        match vfs.resolve_guest_path(&path) {
            Ok((root, target)) => {
                allowed_count += 1;
                assert_eq!(root, canonical_sandbox);
                assert!(
                    target.starts_with(&canonical_sandbox),
                    "SANDBOX ESCAPE DETECTED for `{path}` -> `{}`",
                    target.display()
                );
            }
            Err(_) => {
                denied_count += 1;
            }
        }

        let _ = split_guest_dir_and_pattern(&path);
        let _ = normalize_mount_prefix(&path);
        let _ = is_reserved_win32_device_name(&path);
        let _ = matches_win32_wildcard(segments[i % segments.len()], &path);

        // Fuzz directory info packing with varying buffer sizes and UTF-8 names.
        let entries = [
            VfsDirEntry {
                file_name: path.chars().take(32).collect(),
                file_size: i as u64,
                allocation_size: 4096,
                file_attributes: 0x20,
                creation_time_100ns: 0,
                last_access_time_100ns: 0,
                last_write_time_100ns: 0,
                ea_size: 0,
                file_id: i as u64,
            },
            VfsDirEntry {
                file_name: "ok.bin".to_owned(),
                file_size: 7,
                allocation_size: 4096,
                file_attributes: 0x20,
                creation_time_100ns: 0,
                last_access_time_100ns: 0,
                last_write_time_100ns: 0,
                ea_size: 0,
                file_id: 2,
            },
        ];
        let mut out_buf = vec![0u8; rng.next_usize(384)];
        let _ = pack_dir_info_entries(
            &entries,
            i % 3,
            layouts[i % layouts.len()],
            (i & 1) == 0,
            &mut out_buf,
        );
    }

    assert!(allowed_count > 0 && denied_count > 0);
    let _ = fs::remove_dir_all(&sandbox);
}
