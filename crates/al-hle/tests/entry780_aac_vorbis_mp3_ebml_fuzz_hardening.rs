//! Entry #780: M13 hardening & 4x 1,000-case deterministic fuzz harnesses for:
//! - AAC-LC (`mfplat_aac`): AudioSpecificConfig, ADTS framing, MP4 `esds`, raw_data_block decoder
//! - Vorbis I (`mfplat_vorbis`): ID/Comment/Setup headers, Xiph header blobs, codebook/floor/residue/IMDCT decoder
//! - MP3 (`mfplat_mp3`): ID3v2/ID3v1 framing, MPEG-1/2/2.5 headers, Xing/VBRI VBR headers, Layer III decoder
//! - MKV/WebM EBML (`mfplat_ebml`): VINT IDs/sizes, Segment/Tracks/Clusters, SimpleBlock/BlockGroup lacing
//!
//! Strictly CPU-only, offline, zero external crates, zero panics and bounded execution
//! on arbitrary malformed bitstreams, hostile headers, or corrupt container configs.

use al_hle::mfplat_aac::{
    aac_imdct, build_aac_window, decode_adts_aac_frame, extract_mp4_aac_configs, is_adts_aac_bytes,
    parse_aac_user_data, parse_adts_aac, AacDecoder, AacOutputFormat, AdtsFrameHeader,
    AudioSpecificConfig,
};
use al_hle::mfplat_ebml::{is_ebml_bytes, parse_ebml, read_ebml_id, read_ebml_size};
use al_hle::mfplat_mp3::{
    decode_parsed_mp3_frame, is_mp3_bytes, parse_mp3, parse_vbr_header, skip_id3v2_tags,
    strip_id3v1_end, Mp3Decoder, Mp3FrameHeader, Mp3OutputFormat, MpegVersion,
};
use al_hle::mfplat_vorbis::{
    pack_vorbis_xiph_headers, parse_vorbis_comment_header, parse_vorbis_id_header,
    unpack_vorbis_headers_blob, vorbis_float32_unpack, vorbis_imdct, vorbis_lookup1_values,
    vorbis_render_line, vorbis_render_point, VorbisDecoder, VorbisHeaders, VorbisOutputFormat,
};
use std::sync::Arc;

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

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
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
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        out
    }

    fn next_bytes_range(&mut self, min_len: usize, span: usize) -> Vec<u8> {
        let len = min_len + self.next_usize(span);
        self.next_bytes(len)
    }

    fn mutate_in_place(&mut self, buf: &mut Vec<u8>) {
        if buf.is_empty() {
            return;
        }
        let ops = 1 + self.next_usize(6);
        for _ in 0..ops {
            match self.next_usize(5) {
                0 => {
                    let idx = self.next_usize(buf.len());
                    buf[idx] ^= 1u8 << self.next_usize(8);
                }
                1 => {
                    let idx = self.next_usize(buf.len());
                    buf[idx] = self.next_u8();
                }
                2 => {
                    let idx = self.next_usize(buf.len());
                    buf[idx] = if self.next_u8() & 1 == 0 { 0x00 } else { 0xFF };
                }
                3 if buf.len() > 2 => {
                    let new_len = 1 + self.next_usize(buf.len() - 1);
                    buf.truncate(new_len);
                }
                _ => {
                    let extra = self.next_bytes_range(1, 16);
                    buf.extend_from_slice(&extra);
                }
            }
        }
    }
}

// ============================================================================
// Helpers for building valid minimal seed containers/bitstreams
// ============================================================================

struct LsbBitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl LsbBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn push_bits(&mut self, mut val: u64, mut count: u32) {
        while count > 0 {
            let take = (8 - self.bits).min(count as u8);
            let mask = if take == 8 { 0xFF } else { (1u8 << take) - 1 };
            self.cur |= ((val as u8) & mask) << self.bits;
            self.bits += take;
            val >>= take;
            count -= u32::from(take);
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

struct MsbBitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl MsbBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn push_bits(&mut self, val: u64, count: u32) {
        for i in (0..count).rev() {
            let bit = ((val >> i) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

fn build_minimal_vorbis_headers(channels: u8, sample_rate: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    // 1. ID header
    let mut id = Vec::with_capacity(30);
    id.extend_from_slice(b"\x01vorbis");
    id.extend_from_slice(&0u32.to_le_bytes()); // version
    id.push(channels);
    id.extend_from_slice(&sample_rate.to_le_bytes());
    id.extend_from_slice(&0i32.to_le_bytes());
    id.extend_from_slice(&128_000i32.to_le_bytes());
    id.extend_from_slice(&0i32.to_le_bytes());
    id.push((11 << 4) | 8); // blocksize_0 = 256, blocksize_1 = 2048
    id.push(1); // framing

    // 2. Comment header
    let mut comment = Vec::new();
    comment.extend_from_slice(b"\x03vorbis");
    let vendor = b"al-fuzz";
    comment.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    comment.extend_from_slice(vendor);
    comment.extend_from_slice(&0u32.to_le_bytes()); // 0 user comments
    comment.push(1); // framing

    // 3. Setup header: 1 trivial codebook (dim=1, entries=2, lens=[1,1], lookup_type=0),
    //    1 time domain, 1 Floor1, 1 Residue0, 1 Mapping0, 1 Mode0.
    let mut bw = LsbBitWriter::new();
    for &b in b"\x05vorbis" {
        bw.push_bits(u64::from(b), 8);
    }
    bw.push_bits(0, 8); // codebook_count - 1 = 0 (1 codebook)
    bw.push_bits(0x564342, 24); // sync
    bw.push_bits(1, 16); // dimensions = 1
    bw.push_bits(2, 24); // entries = 2
    bw.push_bits(0, 1); // unordered
    bw.push_bits(0, 1); // non-sparse
    bw.push_bits(0, 5); // len 1 for entry 0
    bw.push_bits(0, 5); // len 1 for entry 1
    bw.push_bits(0, 4); // lookup_type = 0

    bw.push_bits(0, 6); // time_count - 1 = 0
    bw.push_bits(0, 16); // time[0] = 0

    bw.push_bits(0, 6); // floor_count - 1 = 0
    bw.push_bits(1, 16); // floor_type = 1
    bw.push_bits(1, 5); // partitions = 1
    bw.push_bits(0, 4); // partition_class[0] = 0
    bw.push_bits(0, 3); // class_dim[0] = 1
    bw.push_bits(0, 2); // class_subs[0] = 0
    bw.push_bits(0, 8); // class_subbooks[0][0] = 0
    bw.push_bits(0, 2); // multiplier - 1 = 0 (1)
    bw.push_bits(4, 4); // rangebits = 4
    bw.push_bits(8, 4); // x_list[2] = 8

    bw.push_bits(0, 6); // residue_count - 1 = 0
    bw.push_bits(0, 16); // residue_type = 0
    bw.push_bits(0, 24); // begin = 0
    bw.push_bits(16, 24); // end = 16
    bw.push_bits(15, 24); // partition_size - 1 = 15 (16)
    bw.push_bits(0, 6); // classifications - 1 = 0 (1)
    bw.push_bits(0, 8); // classbook = 0
    bw.push_bits(0, 3); // cascade[0] low = 0
    bw.push_bits(0, 1); // cascade[0] has_high = 0

    bw.push_bits(0, 6); // mapping_count - 1 = 0
    bw.push_bits(0, 16); // mapping_type = 0
    bw.push_bits(0, 1); // submaps_flag = 0 (1 submap)
    bw.push_bits(0, 1); // coupling_flag = 0 (0 steps)
    bw.push_bits(0, 2); // reserved = 0
    bw.push_bits(0, 8); // time = 0
    bw.push_bits(0, 8); // floor = 0
    bw.push_bits(0, 8); // residue = 0

    bw.push_bits(0, 6); // mode_count - 1 = 0
    bw.push_bits(0, 1); // blockflag = 0
    bw.push_bits(0, 16); // windowtype = 0
    bw.push_bits(0, 16); // transformtype = 0
    bw.push_bits(0, 8); // mapping = 0
    bw.push_bits(1, 1); // framing = 1

    (id, comment, bw.finish())
}

fn ebml_vint_size(val: usize) -> Vec<u8> {
    if val < 0x7F {
        vec![0x80 | (val as u8)]
    } else if val < 0x3FFF {
        vec![0x40 | ((val >> 8) as u8), (val & 0xFF) as u8]
    } else {
        vec![
            0x20 | ((val >> 16) as u8),
            ((val >> 8) & 0xFF) as u8,
            (val & 0xFF) as u8,
        ]
    }
}

fn ebml_elem(id: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(id.len() + 4 + payload.len());
    out.extend_from_slice(id);
    out.extend_from_slice(&ebml_vint_size(payload.len()));
    out.extend_from_slice(payload);
    out
}

fn build_minimal_ebml(doc_type: &[u8], track_type: u8, codec_id: &[u8], block: &[u8]) -> Vec<u8> {
    let hdr_payload = ebml_elem(&[0x42, 0x82], doc_type);
    let ebml_hdr = ebml_elem(&[0x1A, 0x45, 0xDF, 0xA3], &hdr_payload);

    let mut track_entry = Vec::new();
    track_entry.extend_from_slice(&ebml_elem(&[0xD7], &[1])); // TrackNumber = 1
    track_entry.extend_from_slice(&ebml_elem(&[0x83], &[track_type])); // TrackType
    track_entry.extend_from_slice(&ebml_elem(&[0x86], codec_id)); // CodecID
    if track_type == 1 {
        let mut video = Vec::new();
        video.extend_from_slice(&ebml_elem(&[0xB0], &16u16.to_be_bytes())); // PixelWidth
        video.extend_from_slice(&ebml_elem(&[0xBA], &16u16.to_be_bytes())); // PixelHeight
        track_entry.extend_from_slice(&ebml_elem(&[0xE0], &video));
    } else {
        let mut audio = Vec::new();
        audio.extend_from_slice(&ebml_elem(&[0xB5], &48_000.0f32.to_be_bytes())); // SamplingFrequency
        audio.extend_from_slice(&ebml_elem(&[0x9F], &[2])); // Channels
        track_entry.extend_from_slice(&ebml_elem(&[0xE1], &audio));
    }
    let tracks = ebml_elem(&[0x16, 0x54, 0xAE, 0x6B], &ebml_elem(&[0xAE], &track_entry));

    let mut cluster_payload = Vec::new();
    cluster_payload.extend_from_slice(&ebml_elem(&[0xE7], &[0])); // Cluster Timestamp = 0
    cluster_payload.extend_from_slice(block);
    let cluster = ebml_elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster_payload);

    let mut seg_payload = Vec::new();
    seg_payload.extend_from_slice(&tracks);
    seg_payload.extend_from_slice(&cluster);
    let segment = ebml_elem(&[0x18, 0x53, 0x80, 0x67], &seg_payload);

    let mut out = Vec::new();
    out.extend_from_slice(&ebml_hdr);
    out.extend_from_slice(&segment);
    out
}

fn build_adts_frame(sr_idx: u8, ch_cfg: u8, raw_payload: &[u8]) -> Vec<u8> {
    let frame_len = 7 + raw_payload.len();
    let mut out = Vec::with_capacity(frame_len);
    out.push(0xFF);
    out.push(0xF1); // MPEG-4, Layer 0, no CRC
    out.push(((1u8) << 6) | ((sr_idx & 0x0F) << 2) | ((ch_cfg >> 2) & 0x01));
    out.push(((ch_cfg & 0x03) << 6) | (((frame_len >> 11) as u8) & 0x03));
    out.push(((frame_len >> 3) & 0xFF) as u8);
    out.push((((frame_len & 0x07) as u8) << 5) | 0x1F);
    out.push(0xFC);
    out.extend_from_slice(raw_payload);
    out
}

fn build_mp3_frame_seed(rng: &mut SplitMix64) -> Vec<u8> {
    // Valid MPEG-1 Layer III 128 kbps 44.1 kHz stereo frame header: FF FB 90 00 (417 bytes)
    let mut frame = vec![0xFF, 0xFB, 0x90, 0x00];
    let body = rng.next_bytes(413);
    frame.extend_from_slice(&body);
    frame
}

// ============================================================================
// Targeted Regression Tests for Every Bug Fixed in Entry #780
// ============================================================================

#[test]
fn regression_aac_section_data_zero_len_and_escape_storm_bounded() {
    let asc = AudioSpecificConfig::from_params(48_000, 1).expect("valid ASC");
    let mut dec = AacDecoder::new(asc);

    // Build an SCE + ICS header with max_sfb = 10, followed by 32 KiB of 0x00
    // (zero-length section loop) and 32 KiB of 0xFF (escape-value loop).
    for fill in [0x00u8, 0xFFu8] {
        let mut bw = MsbBitWriter::new();
        bw.push_bits(0, 3); // ID_SCE
        bw.push_bits(0, 4); // element_instance_tag
        bw.push_bits(128, 8); // global_gain
        bw.push_bits(0, 1); // ics_reserved_bit
        bw.push_bits(0, 2); // ONLY_LONG_SEQUENCE
        bw.push_bits(0, 1); // window_shape
        bw.push_bits(10, 6); // max_sfb = 10
        bw.push_bits(0, 1); // predictor_data_present = 0
        let mut payload = bw.finish();
        payload.resize(32_768, fill);
        assert!(
            dec.decode_raw_data_block_f64(&payload).is_err(),
            "hostile section_data (fill=0x{fill:02x}) must fail cleanly"
        );
    }
}

#[test]
fn regression_aac_window_and_config_bounds() {
    // Oversized / edge window lengths must never OOM or produce NaN.
    assert!(build_aac_window(0, 0).is_empty());
    assert!(build_aac_window(0, 1).is_empty());
    assert!(build_aac_window(usize::MAX, 0).is_empty());
    assert!(build_aac_window(10_000_000, 1).is_empty());
    let w1 = build_aac_window(1, 1);
    assert_eq!(w1.len(), 1);
    assert!(w1[0].is_finite());

    // >24-bit sample rate must be rejected rather than silently truncated.
    assert!(AudioSpecificConfig::from_params(0x0100_0001, 2).is_err());

    // Caller-mutated AudioSpecificConfig with channels = u16::MAX must not OOM or panic.
    let mut bad_cfg = AudioSpecificConfig::from_params(48_000, 2).expect("valid ASC");
    bad_cfg.channels = u16::MAX;
    let mut dec = AacDecoder::new(bad_cfg);
    assert!(dec.decode_raw_data_block_f64(&[0xE0, 0x00]).is_err());
}

#[test]
fn regression_vorbis_lookup1_values_and_render_line_bounded() {
    // Extreme dimensions must terminate in O(1) rather than hanging.
    assert_eq!(vorbis_lookup1_values(0, usize::MAX), 0);
    assert_eq!(vorbis_lookup1_values(1, usize::MAX), 1);
    assert_eq!(vorbis_lookup1_values(16, usize::MAX), 1);
    assert_eq!(vorbis_lookup1_values(usize::MAX, 1), usize::MAX);
    assert_eq!(vorbis_lookup1_values(16, 4), 2);

    // Extreme negative x0 must fast-forward in O(1) and not spin 2.14B times.
    let mut buf = [0i32; 8];
    vorbis_render_line(i32::MIN, 0, 8, 100, &mut buf);

    // Verify fast-forward matches step-by-step math for negative x0.
    let mut buf_exact = [0i32; 5];
    vorbis_render_line(-5, 0, 5, 10, &mut buf_exact);
    assert_eq!(buf_exact, [5, 6, 7, 8, 9]);

    let mut buf_neg_slope = [0i32; 4];
    vorbis_render_line(-4, 100, 4, 20, &mut buf_neg_slope);
    assert_eq!(buf_neg_slope, [60, 50, 40, 30]);
}

#[test]
fn regression_vorbis_codebook_amplification_and_mutated_headers() {
    let (id, comment, _) = build_minimal_vorbis_headers(2, 48_000);

    // Oversized ID header (> 4 MiB MAX_VORBIS_HEADER_BYTES) must be rejected before copying.
    let mut huge_id = id.clone();
    huge_id.resize(4 * 1024 * 1024 + 1, 0);
    assert!(parse_vorbis_id_header(&huge_id).is_err());

    // Craft a tiny setup packet requesting 16 ordered codebooks of 65,536 entries each
    // (would exceed MAX_TOTAL_HUFF_NODES = 512,000 -> ~2.1M nodes without global cap).
    let mut bw = LsbBitWriter::new();
    for &b in b"\x05vorbis" {
        bw.push_bits(u64::from(b), 8);
    }
    bw.push_bits(15, 8); // 16 codebooks
    for _ in 0..16 {
        bw.push_bits(0x564342, 24); // sync
        bw.push_bits(1, 16); // dimensions = 1
        bw.push_bits(65_536, 24); // entries = 65536
        bw.push_bits(1, 1); // ordered = true
        bw.push_bits(15, 5); // cur_len = 16
        bw.push_bits(65_536, 17); // number = 65536
        bw.push_bits(0, 4); // lookup_type = 0
    }
    let hostile_setup = bw.finish();
    assert!(
        VorbisHeaders::parse(&id, &comment, &hostile_setup).is_err(),
        "codebook node amplification must be rejected by global Huffman node cap"
    );

    // unpack_vorbis_headers_blob with overflowing u32::MAX - 4 length prefix must not panic.
    let mut bad_blob = vec![0u8; 32];
    bad_blob[0..4].copy_from_slice(&(u32::MAX - 4).to_le_bytes());
    assert!(unpack_vorbis_headers_blob(&bad_blob).is_err());

    // Mutated public fields on VorbisHeaders must return Err cleanly, not panic.
    let (id2, comment2, setup2) = build_minimal_vorbis_headers(2, 48_000);
    let mut parsed = VorbisHeaders::parse(&id2, &comment2, &setup2).expect("valid minimal vorbis");
    parsed.id.channels = 200;
    parsed.id.blocksize_0 = 0;
    let mut dec = VorbisDecoder::new(Arc::new(parsed));
    assert!(dec.decode_packet_f64(&[0x00, 0x00, 0x00]).is_err());
}

#[test]
fn regression_mp3_parse_vbr_header_overflow_guard() {
    let mut frame = vec![0u8; 64];
    frame[36..40].copy_from_slice(b"Xing");
    frame[40..44].copy_from_slice(&0x0000_0003u32.to_be_bytes());

    for bad_side_info in [usize::MAX, usize::MAX - 1, usize::MAX - 4, usize::MAX - 12] {
        let hdr = Mp3FrameHeader {
            version: MpegVersion::Mpeg1,
            bitrate_kbps: 128,
            sample_rate: 44_100,
            padding: false,
            channel_mode: 0,
            mode_ext: 0,
            crc_protected: true,
            channels: 2,
            side_info_bytes: bad_side_info,
            samples_per_frame: 1152,
            frame_bytes: 417,
        };
        assert_eq!(parse_vbr_header(&frame, &hdr), None);
    }
}

#[test]
fn regression_ebml_zero_byte_fixed_lacing_and_header_caps() {
    // 7-byte SimpleBlock with fixed-size lacing (flags = 0x04) and 256 zero-byte frames (0xFF).
    let zero_fixed_lacing_block = vec![0xA3, 0x85, 0x81, 0x00, 0x00, 0x04, 0xFF];
    let mkv_zero_lace = build_minimal_ebml(b"matroska", 2, b"A_OPUS", &zero_fixed_lacing_block);
    assert!(
        parse_ebml(&mkv_zero_lace).is_err(),
        "0-byte fixed-size lacing must be rejected to prevent 1,460x heap amplification"
    );

    // Oversized DocType (> 64 bytes) must be rejected cleanly.
    let long_doctype = vec![b'a'; 128];
    let normal_block = vec![0xA3, 0x85, 0x81, 0x00, 0x00, 0x80, 0xAA];
    let mkv_long_doc = build_minimal_ebml(&long_doctype, 2, b"A_OPUS", &normal_block);
    assert!(parse_ebml(&mkv_long_doc).is_err());

    // Oversized CodecID (> 256 bytes) must be rejected cleanly.
    let long_codec = vec![b'A'; 300];
    let mkv_long_codec = build_minimal_ebml(b"matroska", 2, &long_codec, &normal_block);
    assert!(parse_ebml(&mkv_long_codec).is_err());

    // BlockGroup with DiscardPadding on a video track must succeed without wasting memory.
    let mut bg_payload = Vec::new();
    bg_payload.extend_from_slice(&ebml_elem(&[0xA1], &[0x81, 0x00, 0x00, 0x80, 0x11, 0x22]));
    bg_payload.extend_from_slice(&ebml_elem(&[0x75, 0xA2], &1_000_000i32.to_be_bytes()));
    let bg = ebml_elem(&[0xA0], &bg_payload);
    let mkv_video_bg = build_minimal_ebml(b"webm", 1, b"V_VP9", &bg);
    let parsed = parse_ebml(&mkv_video_bg).expect("valid video BlockGroup");
    assert_eq!(parsed.streams.len(), 1);
    assert_eq!(parsed.streams[0].samples().len(), 1);
}

// ============================================================================
// Harness 1: AAC-LC 1,000-Case Deterministic Fuzz Harness
// ============================================================================

#[test]
fn fuzz_1000_aac_adts_asc_esds_and_raw_block_decoder() {
    let mut rng = SplitMix64::new(0x0780_AAC1_CAFE_0001);
    let default_asc = AudioSpecificConfig::from_params(48_000, 2).expect("valid ASC");

    for case in 0..1_000usize {
        match case % 5 {
            0 => {
                // Arbitrary / mutated ASC & MF_MT_USER_DATA blobs
                let blob = rng.next_bytes_range(0, 64);
                let _ = AudioSpecificConfig::parse(&blob);
                let _ = parse_aac_user_data(&blob);
                let sr = rng.next_u32();
                let ch = rng.next_u16() % 10;
                let _ = AudioSpecificConfig::from_params(sr, ch);
            }
            1 => {
                // Mutated ADTS streams + frame decode
                let payload = rng.next_bytes_range(0, 128);
                let sr_idx = rng.next_u8() % 16;
                let ch_cfg = rng.next_u8() % 8;
                let mut stream = build_adts_frame(sr_idx, ch_cfg, &payload);
                if case % 2 == 0 {
                    stream.extend_from_slice(&build_adts_frame(sr_idx, ch_cfg, &payload));
                }
                rng.mutate_in_place(&mut stream);
                let _ = AdtsFrameHeader::parse(&stream);
                let _ = is_adts_aac_bytes(&stream);
                if let Ok(parsed) = parse_adts_aac(&stream) {
                    let mut cache = None;
                    let fmt = if case % 2 == 0 {
                        AacOutputFormat::Pcm16
                    } else {
                        AacOutputFormat::Float32
                    };
                    let _ = decode_adts_aac_frame(&parsed, 0, fmt, &mut cache);
                }
            }
            2 => {
                // Raw AAC-LC raw_data_block fuzzing on 1..=6 channel decoders
                let ch = 1 + (rng.next_u16() % 6);
                let sr = [48_000, 44_100, 24_000, 16_000, 8_000][rng.next_usize(5)];
                let cfg = AudioSpecificConfig::from_params(sr, ch).unwrap_or(default_asc.clone());
                let mut dec = AacDecoder::new(cfg);
                let block = rng.next_bytes_range(0, 256);
                let _ = dec.decode_raw_data_block_f64(&block);
                let _ = dec.decode_raw_data_block_f32(&block);
                let _ = dec.decode_raw_data_block_bytes(&block, AacOutputFormat::Pcm16);
            }
            3 => {
                // MP4 esds box walker fuzzing
                let mut blob = rng.next_bytes_range(0, 256);
                if blob.len() >= 16 {
                    blob[4..8].copy_from_slice(b"moov");
                    blob[12..16].copy_from_slice(b"esds");
                }
                let _ = extract_mp4_aac_configs(&blob);
            }
            _ => {
                // Window & IMDCT edge cases
                let n = [0, 1, 2, 7, 16, 64, 256, 2048, 4096, 8192][rng.next_usize(10)];
                let shape = rng.next_u8() & 1;
                let win = build_aac_window(n, shape);
                assert!(win.iter().all(|v| v.is_finite()));
                let spec_len = [0, 1, 3, 4, 16, 128][rng.next_usize(6)];
                let spec: Vec<f64> = (0..spec_len)
                    .map(|_| f64::from(rng.next_u16() as i16) / 1024.0)
                    .collect();
                let out = aac_imdct(&spec);
                assert!(out.iter().all(|v| v.is_finite()));
            }
        }
    }
}

// ============================================================================
// Harness 2: Vorbis I 1,000-Case Deterministic Fuzz Harness
// ============================================================================

#[test]
fn fuzz_1000_vorbis_headers_unpack_and_packet_decoder() {
    let mut rng = SplitMix64::new(0x0780_B04B_1500_0002);
    let (seed_id, seed_comment, seed_setup) = build_minimal_vorbis_headers(2, 48_000);
    let valid_headers = Arc::new(
        VorbisHeaders::parse(&seed_id, &seed_comment, &seed_setup).expect("valid seed headers"),
    );

    for case in 0..1_000usize {
        match case % 5 {
            0 => {
                // Mutated ID / Comment / Setup headers
                let mut id = seed_id.clone();
                let mut cm = seed_comment.clone();
                let mut su = seed_setup.clone();
                rng.mutate_in_place(&mut id);
                rng.mutate_in_place(&mut cm);
                rng.mutate_in_place(&mut su);
                let _ = parse_vorbis_id_header(&id);
                let _ = parse_vorbis_comment_header(&cm);
                let _ = VorbisHeaders::parse(&id, &cm, &su);
            }
            1 => {
                // Xiph & 3x u32-LE packed header blobs
                let mut blob = if case % 2 == 0 {
                    pack_vorbis_xiph_headers(&seed_id, &seed_comment, &seed_setup)
                        .unwrap_or_default()
                } else {
                    rng.next_bytes_range(0, 192)
                };
                rng.mutate_in_place(&mut blob);
                let _ = unpack_vorbis_headers_blob(&blob);
            }
            2 => {
                // Mutated audio packets against valid headers
                let mut dec = VorbisDecoder::new(valid_headers.clone());
                let pkt1 = rng.next_bytes_range(0, 128);
                let pkt2 = rng.next_bytes_range(0, 128);
                let _ = dec.decode_packet_f64(&pkt1);
                let _ = dec.decode_packet_bytes(&pkt2, VorbisOutputFormat::Pcm16);
                dec.reset();
                let _ = dec.decode_packet_bytes(&pkt1, VorbisOutputFormat::Float32);
            }
            3 => {
                // Pure random bytes into all 3 header parsers
                let b0 = rng.next_bytes_range(0, 96);
                let b1 = rng.next_bytes_range(0, 96);
                let b2 = rng.next_bytes_range(0, 128);
                let _ = VorbisHeaders::parse(&b0, &b1, &b2);
            }
            _ => {
                // Public DSP & math helpers with adversarial extremes
                let entries = [0, 1, 2, 16, 65_536, usize::MAX][rng.next_usize(6)];
                let dims = [0, 1, 2, 8, 65_535, usize::MAX][rng.next_usize(6)];
                let _ = vorbis_lookup1_values(entries, dims);
                let _ = vorbis_float32_unpack(rng.next_u32());
                let x0 = rng.next_u32() as i32;
                let y0 = rng.next_u32() as i32;
                let x1 = rng.next_u32() as i32;
                let y1 = rng.next_u32() as i32;
                let x = rng.next_u32() as i32;
                let _ = vorbis_render_point(x0, y0, x1, y1, x);
                let mut line = [0i32; 32];
                vorbis_render_line(x0, y0, x1, y1, &mut line);
                let spec_len = [0, 1, 4, 32, 128][rng.next_usize(5)];
                let spec: Vec<f64> = (0..spec_len)
                    .map(|_| f64::from(rng.next_u16() as i16) / 1024.0)
                    .collect();
                let _ = vorbis_imdct(&spec);
            }
        }
    }
}

// ============================================================================
// Harness 3: MP3 1,000-Case Deterministic Fuzz Harness
// ============================================================================

#[test]
fn fuzz_1000_mp3_frames_id3_vbr_and_decoder() {
    let mut rng = SplitMix64::new(0x0780_3933_FEED_0003);

    for case in 0..1_000usize {
        match case % 4 {
            0 => {
                // Mutated single & multi-frame MP3 streams
                let mut stream = build_mp3_frame_seed(&mut rng);
                if case % 2 == 0 {
                    stream.extend_from_slice(&build_mp3_frame_seed(&mut rng));
                }
                rng.mutate_in_place(&mut stream);
                let _ = is_mp3_bytes(&stream);
                let start = skip_id3v2_tags(&stream);
                let _ = strip_id3v1_end(&stream, start);
                if let Some(hdr) = Mp3FrameHeader::parse(&stream) {
                    let _ = parse_vbr_header(&stream, &hdr);
                }
                if let Ok(parsed) = parse_mp3(&stream) {
                    let mut cache = None;
                    let fmt = if case % 2 == 0 {
                        Mp3OutputFormat::Pcm16
                    } else {
                        Mp3OutputFormat::Float32
                    };
                    let _ = decode_parsed_mp3_frame(&parsed, 0, fmt, &mut cache);
                }
            }
            1 => {
                // Direct Mp3Decoder frame fuzzing (including bit reservoir across 2 frames)
                let mut dec = Mp3Decoder::new();
                let mut f1 = build_mp3_frame_seed(&mut rng);
                let mut f2 = build_mp3_frame_seed(&mut rng);
                rng.mutate_in_place(&mut f1);
                rng.mutate_in_place(&mut f2);
                let _ = dec.decode_frame_f64(&f1);
                let _ = dec.decode_frame_bytes(&f2, Mp3OutputFormat::Pcm16);
                dec.reset();
                let _ = dec.decode_frame_bytes(&f1, Mp3OutputFormat::Float32);
            }
            2 => {
                // Hostile ID3v2 headers + trailing ID3v1 tags
                let mut buf = b"ID3".to_vec();
                buf.extend_from_slice(&rng.next_bytes_range(0, 128));
                if case % 3 == 0 {
                    buf.extend_from_slice(b"TAG");
                    buf.extend_from_slice(&rng.next_bytes(125));
                }
                let start = skip_id3v2_tags(&buf);
                let _ = strip_id3v1_end(&buf, start);
                let _ = parse_mp3(&buf);
            }
            _ => {
                // Pure random bytes + adversarial VBR header structs
                let raw = rng.next_bytes_range(0, 256);
                let _ = is_mp3_bytes(&raw);
                let _ = parse_mp3(&raw);
                let hostile_hdr = Mp3FrameHeader {
                    version: MpegVersion::Mpeg1,
                    bitrate_kbps: 128,
                    sample_rate: 44_100,
                    padding: false,
                    channel_mode: 0,
                    mode_ext: 0,
                    crc_protected: rng.next_u8() & 1 != 0,
                    channels: 2,
                    side_info_bytes: rng.next_u64() as usize,
                    samples_per_frame: 1152,
                    frame_bytes: 417,
                };
                let _ = parse_vbr_header(&raw, &hostile_hdr);
            }
        }
    }
}

// ============================================================================
// Harness 4: MKV / WebM EBML 1,000-Case Deterministic Fuzz Harness
// ============================================================================

#[test]
fn fuzz_1000_ebml_mkv_webm_vint_and_lacing_parser() {
    let mut rng = SplitMix64::new(0x0780_EB31_BEEF_0004);
    let codecs: &[(&[u8], u8, &[u8])] = &[
        (b"matroska", 2, b"A_OPUS"),
        (b"webm", 2, b"A_VORBIS"),
        (b"matroska", 2, b"A_AAC"),
        (b"matroska", 2, b"A_MPEG/L3"),
        (b"webm", 1, b"V_VP9"),
        (b"matroska", 1, b"V_MPEG4/ISO/AVC"),
    ];

    for case in 0..1_000usize {
        match case % 4 {
            0 => {
                // Mutated structured Matroska/WebM containers with SimpleBlocks & lacing
                let (doc, tt, codec) = codecs[rng.next_usize(codecs.len())];
                let flags = (rng.next_u8() & 0x86) | (rng.next_u8() & 0x06);
                let mut sb_payload = vec![0x81, rng.next_u8(), rng.next_u8(), flags];
                sb_payload.extend_from_slice(&rng.next_bytes_range(0, 64));
                let sb = ebml_elem(&[0xA3], &sb_payload);
                let mut mkv = build_minimal_ebml(doc, tt, codec, &sb);
                rng.mutate_in_place(&mut mkv);
                let _ = is_ebml_bytes(&mkv);
                let _ = parse_ebml(&mkv);
            }
            1 => {
                // Mutated BlockGroup with BlockDuration, ReferenceBlock, DiscardPadding
                let (doc, tt, codec) = codecs[rng.next_usize(codecs.len())];
                let mut bg_payload = Vec::new();
                let mut blk = vec![0x81, 0x00, 0x00, rng.next_u8()];
                blk.extend_from_slice(&rng.next_bytes_range(0, 32));
                bg_payload.extend_from_slice(&ebml_elem(&[0xA1], &blk));
                bg_payload.extend_from_slice(&ebml_elem(&[0x9B], &rng.next_bytes_range(1, 8)));
                bg_payload
                    .extend_from_slice(&ebml_elem(&[0x75, 0xA2], &rng.next_bytes_range(1, 8)));
                let bg = ebml_elem(&[0xA0], &bg_payload);
                let mut mkv = build_minimal_ebml(doc, tt, codec, &bg);
                rng.mutate_in_place(&mut mkv);
                let _ = parse_ebml(&mkv);
            }
            2 => {
                // VINT ID & VINT size parser fuzzing at arbitrary offsets
                let raw = rng.next_bytes_range(0, 48);
                let pos = rng.next_usize(raw.len().saturating_add(4));
                let _ = read_ebml_id(&raw, pos);
                let _ = read_ebml_size(&raw, pos);
            }
            _ => {
                // Pure random bytes & truncated EBML headers
                let mut raw = rng.next_bytes_range(0, 256);
                if case % 8 == 3 && raw.len() >= 4 {
                    raw[0..4].copy_from_slice(&[0x1A, 0x45, 0xDF, 0xA3]);
                }
                let _ = is_ebml_bytes(&raw);
                let _ = parse_ebml(&raw);
            }
        }
    }
}
