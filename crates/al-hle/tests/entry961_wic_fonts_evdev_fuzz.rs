//! Entry #961: M13/M15 deep hardening & 1 MiB stack fuzzing for `al-hle`
//! WIC/image decoders (PNG/JPEG/WebP/GIF/BMP/TGA/ICO/TIFF + transforms/encoders),
//! DirectWrite/SFNT/TrueType font & glyph parsers, and evdev/HID/XInput input parsers.
//!
//! Strictly CPU-only, offline, zero external crates, zero panics or stack overflows
//! on 1,200+ deterministic malformed/adversarial inputs executing on explicit
//! 1 MiB worker thread stacks (`RUST_MIN_STACK` unset).

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d3d12_com::Guid;
use al_hle::dwrite_com::{analyze_sfnt_header, parse_sfnt_font};
use al_hle::evdev::{
    parse_input_events, EvdevGamepadTracker, LinuxInputEvent, ABS_HAT0X, ABS_HAT0Y, ABS_RX, ABS_RY,
    ABS_RZ, ABS_X, ABS_Y, ABS_Z, BTN_DPAD_DOWN, BTN_DPAD_LEFT, BTN_DPAD_RIGHT, BTN_DPAD_UP,
    BTN_EAST, BTN_NORTH, BTN_SOUTH, BTN_START, BTN_WEST, EV_ABS, EV_KEY, EV_SYN,
    LINUX_INPUT_EVENT_BYTES, SYN_REPORT,
};
use al_hle::evdev_device::{
    capability_has_bit, is_gamepad, parse_capability_bitmap, EvdevStreamDecoder,
};
use al_hle::evdev_map::{evdev_to_xinput, AxisRange, EvdevAxisRanges, EvdevCalibration};
use al_hle::input::{
    normalize_thumbstick_circular, normalize_trigger, InputRuntime, XInputGamepad, XInputVibration,
    ERROR_DEVICE_NOT_CONNECTED, ERROR_SUCCESS,
};
use al_hle::input_win32::Win32XInputPoller;
use al_hle::wic_com::{
    decode_image_bytes, decode_image_frames, decode_image_frames_with_dpi, DecodedImage,
    WicPixelFormat, WicRect, GUID_CONTAINER_FORMAT_PNG,
};
use al_hle::wic_encode::{encode_bmp, encode_png};
use al_hle::wic_gif::decode_gif;
use al_hle::wic_ico_tiff::{decode_ico, decode_tiff_with_dpi};
use al_hle::wic_jpeg::decode_jpeg;
use al_shader::crc32_ieee;
use std::sync::Arc;

const FUZZ_CASES: usize = 1_200;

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

    fn next_usize(&mut self, max_exclusive: usize) -> usize {
        if max_exclusive == 0 {
            0
        } else {
            (self.next_u64() as usize) % max_exclusive
        }
    }

    fn fill_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_u8());
        }
        out
    }

    fn mutate_bytes(&mut self, src: &[u8]) -> Vec<u8> {
        let mut out = src.to_vec();
        if out.is_empty() {
            return out;
        }
        let flips = 1 + self.next_usize(6);
        for _ in 0..flips {
            let idx = self.next_usize(out.len());
            match self.next_usize(5) {
                0 => out[idx] ^= 1u8 << self.next_usize(8),
                1 => out[idx] = self.next_u8(),
                2 => out[idx] = 0xFF,
                3 => out[idx] = 0x00,
                _ => {
                    let end = (idx + 1 + self.next_usize(4)).min(out.len());
                    for b in &mut out[idx..end] {
                        *b = self.next_u8();
                    }
                }
            }
        }
        if self.next_usize(4) == 0 && out.len() > 2 {
            let cut = 1 + self.next_usize(out.len() - 1);
            out.truncate(cut);
        }
        out
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
}

fn test_recorder() -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        "entry961-hle-fuzz",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

fn push_png_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(ctype);
    out.extend_from_slice(payload);
    let crc = crc32_ieee(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn make_seed_png(rng: &mut SplitMix64) -> Vec<u8> {
    let w = (1 + rng.next_usize(12)) as u32;
    let h = (1 + rng.next_usize(12)) as u32;
    let bit_depth = if rng.next_usize(3) == 0 { 16u8 } else { 8u8 };
    let color_type = match rng.next_usize(5) {
        0 => 0u8,
        1 => 2u8,
        2 => {
            if bit_depth == 8 {
                3u8
            } else {
                6u8
            }
        }
        3 => 4u8,
        _ => 6u8,
    };
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    if color_type == 3 {
        let pal_entries = 1 + rng.next_usize(16);
        let pal = rng.fill_bytes(pal_entries * 3);
        push_png_chunk(&mut png, b"PLTE", &pal);
        if rng.next_usize(2) == 0 {
            let trns = rng.fill_bytes(pal_entries);
            push_png_chunk(&mut png, b"tRNS", &trns);
        }
    }
    let idat_len = 8 + rng.next_usize(64);
    let mut idat = vec![0x78, 0x01];
    idat.extend_from_slice(&rng.fill_bytes(idat_len));
    push_png_chunk(&mut png, b"IDAT", &idat);
    push_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn make_seed_jpeg(rng: &mut SplitMix64) -> Vec<u8> {
    let progressive = rng.next_usize(2) == 0;
    let w = (1 + rng.next_usize(24)) as u16;
    let h = (1 + rng.next_usize(24)) as u16;
    let ncomp = if rng.next_usize(3) == 0 { 1u8 } else { 3u8 };
    let mut out = vec![0xFF, 0xD8];
    // DQT
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    for _ in 0..64 {
        out.push(1 + (rng.next_u8() % 32));
    }
    // SOF0 or SOF2
    out.push(0xFF);
    out.push(if progressive { 0xC2 } else { 0xC0 });
    let sof_len = 8u16 + u16::from(ncomp) * 3;
    out.extend_from_slice(&sof_len.to_be_bytes());
    out.push(8);
    out.extend_from_slice(&h.to_be_bytes());
    out.extend_from_slice(&w.to_be_bytes());
    out.push(ncomp);
    for c in 0..ncomp {
        out.push(c + 1);
        out.push(if c == 0 && rng.next_usize(2) == 0 {
            0x22
        } else {
            0x11
        });
        out.push(0);
    }
    // Minimal DC & AC DHT (1 symbol each)
    for tc in [0x00u8, 0x10u8] {
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, tc]);
        out.push(1);
        out.extend_from_slice(&[0u8; 15]);
        out.push(rng.next_u8() & 0x0F);
    }
    // SOS
    let sos_len = 6u16 + u16::from(ncomp) * 2;
    out.extend_from_slice(&[0xFF, 0xDA]);
    out.extend_from_slice(&sos_len.to_be_bytes());
    out.push(ncomp);
    for c in 0..ncomp {
        out.push(c + 1);
        out.push(0x00);
    }
    let ss = if progressive { rng.next_u8() % 64 } else { 0 };
    let se = if progressive {
        ss.max(rng.next_u8() % 64)
    } else {
        63
    };
    let ahal = if progressive { rng.next_u8() } else { 0 };
    out.extend_from_slice(&[ss, se, ahal]);
    let ent_len = 8 + rng.next_usize(64);
    out.extend_from_slice(&rng.fill_bytes(ent_len));
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn make_seed_webp(rng: &mut SplitMix64) -> Vec<u8> {
    let mut payload = Vec::new();
    let chunk_tag: [u8; 4] = match rng.next_usize(3) {
        0 => {
            // VP8L lossless
            payload.push(0x2F);
            let w = (rng.next_u32() % 32) & 0x3FFF;
            let h = (rng.next_u32() % 32) & 0x3FFF;
            let alpha = rng.next_u32() & 1;
            let hdr = w | (h << 14) | (alpha << 28);
            payload.extend_from_slice(&hdr.to_le_bytes());
            let body_len = 8 + rng.next_usize(80);
            payload.extend_from_slice(&rng.fill_bytes(body_len));
            *b"VP8L"
        }
        1 => {
            // VP8 lossy keyframe
            let first_part = 12 + rng.next_usize(32);
            let tag = ((first_part as u32) << 5) | ((rng.next_u32() & 3) << 1);
            payload.push((tag & 0xFF) as u8);
            payload.push(((tag >> 8) & 0xFF) as u8);
            payload.push(((tag >> 16) & 0xFF) as u8);
            payload.extend_from_slice(&[0x9D, 0x01, 0x2A]);
            let w = (1 + rng.next_u16() % 32) & 0x3FFF;
            let h = (1 + rng.next_u16() % 32) & 0x3FFF;
            payload.extend_from_slice(&w.to_le_bytes());
            payload.extend_from_slice(&h.to_le_bytes());
            let tail_len = first_part + 16 + rng.next_usize(64);
            payload.extend_from_slice(&rng.fill_bytes(tail_len));
            *b"VP8 "
        }
        _ => {
            // VP8X extended container
            payload.push(rng.next_u8());
            payload.extend_from_slice(&[0, 0, 0]);
            let w_m1 = rng.next_u32() % 32;
            let h_m1 = rng.next_u32() % 32;
            payload.extend_from_slice(&w_m1.to_le_bytes()[..3]);
            payload.extend_from_slice(&h_m1.to_le_bytes()[..3]);
            *b"VP8X"
        }
    };
    let mut riff = b"RIFF".to_vec();
    let chunk_padded = payload.len() + (payload.len() & 1);
    let riff_size = (4 + 8 + chunk_padded) as u32;
    riff.extend_from_slice(&riff_size.to_le_bytes());
    riff.extend_from_slice(b"WEBP");
    riff.extend_from_slice(&chunk_tag);
    riff.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    riff.extend_from_slice(&payload);
    if (payload.len() & 1) != 0 {
        riff.push(0);
    }
    riff
}

fn make_seed_gif(rng: &mut SplitMix64) -> Vec<u8> {
    let mut out = if rng.next_usize(2) == 0 {
        b"GIF89a".to_vec()
    } else {
        b"GIF87a".to_vec()
    };
    let w = 1 + (rng.next_u16() % 16);
    let h = 1 + (rng.next_u16() % 16);
    out.extend_from_slice(&w.to_le_bytes());
    out.extend_from_slice(&h.to_le_bytes());
    let gct_bits = rng.next_u8() & 0x03;
    out.push(0x80 | gct_bits);
    out.push(0);
    out.push(0);
    let gct_count = 1usize << (usize::from(gct_bits) + 1);
    out.extend_from_slice(&rng.fill_bytes(gct_count * 3));
    // GCE
    out.extend_from_slice(&[
        0x21,
        0xF9,
        0x04,
        rng.next_u8(),
        0x01,
        0x00,
        rng.next_u8(),
        0x00,
    ]);
    // Image descriptor
    out.push(0x2C);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&w.to_le_bytes());
    out.extend_from_slice(&h.to_le_bytes());
    out.push(if rng.next_usize(2) == 0 { 0x40 } else { 0x00 }); // interlaced toggle
    let min_code = 2 + (rng.next_u8() % 7);
    out.push(min_code);
    let sub_len = 4 + rng.next_usize(24);
    out.push(sub_len as u8);
    out.extend_from_slice(&rng.fill_bytes(sub_len));
    out.push(0x00);
    out.push(0x3B);
    out
}

fn make_seed_tiff(rng: &mut SplitMix64) -> Vec<u8> {
    let le = rng.next_usize(2) == 0;
    let put_u16 = |buf: &mut Vec<u8>, v: u16| {
        if le {
            buf.extend_from_slice(&v.to_le_bytes());
        } else {
            buf.extend_from_slice(&v.to_be_bytes());
        }
    };
    let put_u32 = |buf: &mut Vec<u8>, v: u32| {
        if le {
            buf.extend_from_slice(&v.to_le_bytes());
        } else {
            buf.extend_from_slice(&v.to_be_bytes());
        }
    };
    let mut out = if le {
        b"II\x2a\x00".to_vec()
    } else {
        b"MM\x00\x2a".to_vec()
    };
    put_u32(&mut out, 8); // IFD0 offset
    let w = 1 + (rng.next_u32() % 16);
    let h = 1 + (rng.next_u32() % 16);
    let comp = match rng.next_usize(5) {
        0 => 1u32,
        1 => 5,
        2 => 8,
        3 => 32773,
        _ => 32946,
    };
    let bps = match rng.next_usize(4) {
        0 => 1u32,
        1 => 4,
        2 => 8,
        _ => 16,
    };
    let pred = if rng.next_usize(2) == 0 { 1u32 } else { 2u32 };
    let entries: [(u16, u16, u32, u32); 8] = [
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 1, bps),
        (259, 3, 1, comp),
        (262, 3, 1, 1), // BlackIsZero
        (273, 4, 1, 114),
        (277, 3, 1, 1),
        (317, 3, 1, pred),
    ];
    put_u16(&mut out, entries.len() as u16);
    for (tag, ty, cnt, val) in entries {
        put_u16(&mut out, tag);
        put_u16(&mut out, ty);
        put_u32(&mut out, cnt);
        if ty == 3 && !le {
            put_u16(&mut out, val as u16);
            put_u16(&mut out, 0);
        } else {
            put_u32(&mut out, val);
        }
    }
    // Next IFD offset: occasionally point back to 8 (cycle test) or 0
    put_u32(&mut out, if rng.next_usize(4) == 0 { 8 } else { 0 });
    let strip_len = 8 + rng.next_usize(64);
    out.extend_from_slice(&rng.fill_bytes(strip_len));
    out
}

fn make_seed_ico(rng: &mut SplitMix64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(1u16 + (rng.next_u16() % 2)).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    // Directory entry (16 bytes)
    let w = 1 + (rng.next_u8() % 8);
    let h = 1 + (rng.next_u8() % 8);
    let dib_len = 40 + 64 + rng.next_usize(64);
    out.extend_from_slice(&[w, h, 0, 0, 1, 0, 32, 0]);
    out.extend_from_slice(&(dib_len as u32).to_le_bytes());
    out.extend_from_slice(&22u32.to_le_bytes());
    // DIB header
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(i32::from(w)).to_le_bytes());
    out.extend_from_slice(&(i32::from(h) * 2).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    let bpp = match rng.next_usize(5) {
        0 => 1u16,
        1 => 4,
        2 => 8,
        3 => 24,
        _ => 32,
    };
    out.extend_from_slice(&bpp.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&rng.fill_bytes(dib_len - 20));
    out
}

fn make_seed_sfnt(rng: &mut SplitMix64) -> Vec<u8> {
    let mut head = vec![0u8; 54];
    let upm: u16 = match rng.next_usize(4) {
        0 => 16,
        1 => 1000,
        2 => 2048,
        _ => 16384,
    };
    head[18..20].copy_from_slice(&upm.to_be_bytes());
    let loc_fmt: i16 = if rng.next_usize(2) == 0 { 0 } else { 1 };
    head[50..52].copy_from_slice(&loc_fmt.to_be_bytes());

    let num_glyphs: u16 = 2 + (rng.next_u16() % 8);
    let mut maxp = vec![0u8; 6];
    maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());

    let mut hhea = vec![0u8; 36];
    hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
    hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
    hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

    let hmtx = rng.fill_bytes(usize::from(num_glyphs) * 4);
    let name_len = 16 + rng.next_usize(48);
    let name = rng.fill_bytes(name_len);
    let cmap_len = 24 + rng.next_usize(64);
    let cmap = rng.fill_bytes(cmap_len);
    let loca = rng.fill_bytes((usize::from(num_glyphs) + 1) * if loc_fmt == 0 { 2 } else { 4 });
    let glyf_len = 16 + rng.next_usize(64);
    let glyf = rng.fill_bytes(glyf_len);

    let tables: [([u8; 4], &[u8]); 7] = [
        (*b"cmap", &cmap),
        (*b"glyf", &glyf),
        (*b"head", &head),
        (*b"hhea", &hhea),
        (*b"hmtx", &hmtx),
        (*b"loca", &loca),
        (*b"maxp", &maxp),
    ];
    let mut sfnt = Vec::new();
    sfnt.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]);
    sfnt.extend_from_slice(&(tables.len() as u16).to_be_bytes());
    sfnt.extend_from_slice(&[0u8; 6]);
    let mut offset = 12 + tables.len() * 16;
    for (tag, data) in &tables {
        sfnt.extend_from_slice(tag);
        sfnt.extend_from_slice(&0u32.to_be_bytes());
        sfnt.extend_from_slice(&(offset as u32).to_be_bytes());
        sfnt.extend_from_slice(&(data.len() as u32).to_be_bytes());
        offset += data.len();
    }
    for (_, data) in &tables {
        sfnt.extend_from_slice(data);
    }
    let _ = name;
    sfnt
}

#[test]
fn entry961_wic_fonts_evdev_1mib_stack_fuzz_1200_cases() {
    run_on_1mib_stack("entry961-hle-1mib-fuzz", || {
        let mut rng = SplitMix64::new(0x0961_A1B2_C3D4_E5F6);
        let rec = test_recorder();
        let input_rt = InputRuntime::new();
        let poller = Win32XInputPoller::stub();
        let mut evdev_decoder = EvdevStreamDecoder::new();
        let mut tracker = EvdevGamepadTracker::new();

        for case_idx in 0..FUZZ_CASES {
            match case_idx % 8 {
                // 0: PNG + BMP/TGA + generic WIC dispatcher
                0 => {
                    let seed = make_seed_png(&mut rng);
                    let mutated = rng.mutate_bytes(&seed);
                    let _ = decode_image_frames_with_dpi(&mutated);
                    let _ = decode_image_frames(&mutated);
                    let _ = decode_image_bytes(&mutated);

                    // Mutated BMP header with edge dimensions (including i32::MIN height)
                    let mut bmp = vec![0u8; 66 + rng.next_usize(32)];
                    bmp[0..2].copy_from_slice(b"BM");
                    let bi_size = if rng.next_usize(3) == 0 {
                        40u32
                    } else {
                        rng.next_u32()
                    };
                    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
                    bmp[14..18].copy_from_slice(&bi_size.to_le_bytes());
                    let h = if rng.next_usize(4) == 0 {
                        i32::MIN
                    } else {
                        (rng.next_u32() as i32).clamp(-16, 16)
                    };
                    bmp[18..22].copy_from_slice(&((rng.next_u32() % 16) as i32).to_le_bytes());
                    bmp[22..26].copy_from_slice(&h.to_le_bytes());
                    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
                    bmp[28..30].copy_from_slice(
                        &(if rng.next_usize(2) == 0 { 24u16 } else { 32u16 }).to_le_bytes(),
                    );
                    bmp[30..34].copy_from_slice(
                        &(if rng.next_usize(2) == 0 { 3u32 } else { 0u32 }).to_le_bytes(),
                    );
                    let _ = decode_image_bytes(&bmp);
                }
                // 1: JPEG baseline & progressive
                1 => {
                    let seed = make_seed_jpeg(&mut rng);
                    let mutated = rng.mutate_bytes(&seed);
                    let _ = decode_jpeg(&mutated);
                    let _ = decode_image_bytes(&mutated);
                }
                // 2: WebP (VP8L lossless + VP8 lossy + VP8X) via WIC decoder dispatch
                2 => {
                    let seed = make_seed_webp(&mut rng);
                    let mutated = rng.mutate_bytes(&seed);
                    let _ = decode_image_frames_with_dpi(&mutated);
                    let _ = decode_image_frames(&mutated);
                    let _ = decode_image_bytes(&mutated);
                }
                // 3: GIF87a / GIF89a
                3 => {
                    let seed = make_seed_gif(&mut rng);
                    let mutated = rng.mutate_bytes(&seed);
                    let _ = decode_gif(&mutated);
                    let _ = decode_image_frames(&mutated);
                }
                // 4: ICO/CUR & TIFF (II/MM, LZW/Deflate/PackBits/Predictor)
                4 => {
                    let ico = make_seed_ico(&mut rng);
                    let ico_mut = rng.mutate_bytes(&ico);
                    let _ = decode_ico(&ico_mut);

                    let tiff = make_seed_tiff(&mut rng);
                    let tiff_mut = rng.mutate_bytes(&tiff);
                    let _ = decode_tiff_with_dpi(&tiff_mut);
                }
                // 5: DecodedImage transforms (convert, scale, clip, flip_rotate, copy_pixels, encode)
                5 => {
                    let w = 1 + (rng.next_u32() % 17);
                    let h = 1 + (rng.next_u32() % 17);
                    let fmt = match rng.next_usize(6) {
                        0 => WicPixelFormat::Gray8,
                        1 => WicPixelFormat::Rgb24,
                        2 => WicPixelFormat::Bgr24,
                        3 => WicPixelFormat::Rgba32,
                        4 => WicPixelFormat::Bgra32,
                        _ => WicPixelFormat::Pbgra32,
                    };
                    let bpp = fmt.bytes_per_pixel();
                    let img = DecodedImage {
                        width: w,
                        height: h,
                        format: fmt,
                        container: GUID_CONTAINER_FORMAT_PNG,
                        pixels: rng.fill_bytes((w as usize) * (h as usize) * bpp),
                    };
                    let dst_fmt = match rng.next_usize(6) {
                        0 => WicPixelFormat::Gray8,
                        1 => WicPixelFormat::Rgb24,
                        2 => WicPixelFormat::Bgr24,
                        3 => WicPixelFormat::Rgba32,
                        4 => WicPixelFormat::Bgra32,
                        _ => WicPixelFormat::Pbgra32,
                    };
                    let _ = img.convert(dst_fmt);
                    let dw = rng.next_u32() % 20;
                    let dh = rng.next_u32() % 20;
                    let _ = img.scale(dw, dh, rng.next_u32() % 6);
                    let rect = WicRect {
                        x: (rng.next_u32() as i32).clamp(-4, 20),
                        y: (rng.next_u32() as i32).clamp(-4, 20),
                        width: (rng.next_u32() as i32).clamp(-4, 20),
                        height: (rng.next_u32() as i32).clamp(-4, 20),
                    };
                    let _ = img.clip(rect);
                    let _ = img.flip_rotate(rng.next_u32() & 0x3F);
                    let mut dst = vec![0u8; 256];
                    let _ = img.copy_pixels(Some(rect), rng.next_u32() % 128, &mut dst);
                    if let Ok(png_bytes) = encode_png(&img) {
                        let _ = decode_image_bytes(&png_bytes);
                    }
                    if let Ok(bmp_bytes) = encode_bmp(&img) {
                        let _ = decode_image_bytes(&bmp_bytes);
                    }
                    // Also test truncated pixel buffer rejection
                    let bad_img = DecodedImage {
                        width: 64,
                        height: 64,
                        format: WicPixelFormat::Rgba32,
                        container: Guid::new(0, 0, 0, [0; 8]),
                        pixels: vec![0u8; 16],
                    };
                    let _ = bad_img.convert(WicPixelFormat::Bgra32);
                    let _ = bad_img.scale(16, 16, 3);
                    let _ = bad_img.flip_rotate(1);
                    let _ = encode_png(&bad_img);
                    let _ = encode_bmp(&bad_img);
                }
                // 6: DirectWrite SFNT / TrueType cmap / hmtx / glyf / loca parser
                6 => {
                    let sfnt = make_seed_sfnt(&mut rng);
                    let sfnt_mut = rng.mutate_bytes(&sfnt);
                    let _ = analyze_sfnt_header(&sfnt_mut);
                    if let Ok(font) = parse_sfnt_font(Arc::new(sfnt_mut), 0) {
                        let cp = match rng.next_usize(4) {
                            0 => rng.next_u32() % 128,
                            1 => 0xFFFF,
                            2 => 0x10_FFFF,
                            _ => u32::MAX,
                        };
                        let gid = font.glyph_index(cp);
                        let _ = font.h_metric(gid);
                        let _ = font.char_for_glyph(gid);
                        let outline = font.glyph_outline(gid, Some('A'));
                        let _ = outline.is_empty();
                        let _ = font.glyph_outline(u16::MAX, None);
                    }
                    // Also fuzz raw random SFNT/TTC bytes
                    let raw_len = rng.next_usize(128);
                    let raw_sfnt = rng.fill_bytes(raw_len);
                    let _ = analyze_sfnt_header(&raw_sfnt);
                    let _ = parse_sfnt_font(Arc::new(raw_sfnt), rng.next_u32() % 4);
                }
                // 7: evdev / sysfs capability bitmap / axis mapping / XInput / Win32XInputPoller
                _ => {
                    let raw_len = rng.next_usize(LINUX_INPUT_EVENT_BYTES * 6 + 7);
                    let raw = rng.fill_bytes(raw_len);
                    let _ = parse_input_events(&raw);
                    let decoded = evdev_decoder.push(&raw);
                    for ev in &decoded {
                        let _ = tracker.apply(ev);
                    }
                    let ev = LinuxInputEvent {
                        time_sec: rng.next_u64() as i64,
                        time_usec: rng.next_u64() as i64,
                        event_type: match rng.next_usize(4) {
                            0 => EV_KEY,
                            1 => EV_ABS,
                            2 => EV_SYN,
                            _ => rng.next_u16(),
                        },
                        code: match rng.next_usize(12) {
                            0 => BTN_SOUTH,
                            1 => BTN_EAST,
                            2 => BTN_NORTH,
                            3 => BTN_WEST,
                            4 => BTN_START,
                            5 => BTN_DPAD_UP,
                            6 => BTN_DPAD_DOWN,
                            7 => BTN_DPAD_LEFT,
                            8 => BTN_DPAD_RIGHT,
                            9 => ABS_X,
                            10 => ABS_Y,
                            _ => match rng.next_usize(6) {
                                0 => ABS_Z,
                                1 => ABS_RX,
                                2 => ABS_RY,
                                3 => ABS_RZ,
                                4 => ABS_HAT0X,
                                _ => ABS_HAT0Y,
                            },
                        },
                        value: match rng.next_usize(4) {
                            0 => i32::MIN,
                            1 => i32::MAX,
                            2 => 0,
                            _ => rng.next_u32() as i32,
                        },
                    };
                    let _ = tracker.apply(&ev);
                    let _ = tracker.apply(&LinuxInputEvent {
                        time_sec: 0,
                        time_usec: 0,
                        event_type: EV_SYN,
                        code: SYN_REPORT,
                        value: 0,
                    });

                    let range = AxisRange {
                        min: if rng.next_usize(4) == 0 {
                            i32::MIN
                        } else {
                            rng.next_u32() as i32
                        },
                        max: if rng.next_usize(4) == 0 {
                            i32::MAX
                        } else {
                            rng.next_u32() as i32
                        },
                    };
                    let _ = range.is_valid();
                    let _ = range.map_stick(rng.next_u32() as i32, rng.next_usize(2) == 0);
                    let _ = range.map_trigger(rng.next_u32() as i32);
                    let pad = evdev_to_xinput(
                        &tracker.state(),
                        &EvdevAxisRanges {
                            stick: range,
                            trigger: range,
                        },
                    );
                    let cal = EvdevCalibration::default();
                    let _ = cal.map(&tracker.state());
                    let _ = format!("{cal}");

                    // Capability bitmap fuzzing
                    let cap_str = match rng.next_usize(4) {
                        0 => format!(
                            "{:x} {:x} {:x}",
                            rng.next_u64(),
                            rng.next_u64(),
                            rng.next_u64()
                        ),
                        1 => "not_hex_zz 1234".to_owned(),
                        2 => "ffffffffffffffff ".repeat(16),
                        _ => String::new(),
                    };
                    if let Ok(words) = parse_capability_bitmap(&cap_str) {
                        let _ = capability_has_bit(&words, rng.next_u16());
                        let _ = is_gamepad(&words, &words);
                    }

                    // InputRuntime & Win32XInputPoller fuzzing
                    let _ = normalize_thumbstick_circular(
                        rng.next_u16() as i16,
                        rng.next_u16() as i16,
                        rng.next_u16() as i16,
                    );
                    let _ = normalize_trigger(rng.next_u8(), rng.next_u8());
                    let _ = XInputVibration::from_u32_clamped(rng.next_u32(), rng.next_u32());
                    let _ = XInputVibration::from_normalized_clamped(
                        if rng.next_usize(4) == 0 {
                            f32::NAN
                        } else {
                            f32::INFINITY
                        },
                        -1.5,
                    );
                    let slot = rng.next_u32() % 6;
                    let _ = input_rt.set_connected(slot, rng.next_usize(2) == 0);
                    let _ = input_rt.push_input(slot, pad);
                    let _ = input_rt.xinput_get_state(slot, &rec);
                    let _ = input_rt.xinput_set_state(slot, rng.next_u32(), rng.next_u32(), &rec);
                    let _ = poller.poll_with_ops(
                        &input_rt,
                        |s| {
                            if s == 0 {
                                Ok(XInputGamepad {
                                    buttons: pad.buttons,
                                    left_trigger: pad.left_trigger,
                                    right_trigger: pad.right_trigger,
                                    thumb_lx: pad.thumb_lx,
                                    thumb_ly: pad.thumb_ly,
                                    thumb_rx: pad.thumb_rx,
                                    thumb_ry: pad.thumb_ry,
                                })
                            } else {
                                Err(ERROR_DEVICE_NOT_CONNECTED)
                            }
                        },
                        |_, _| ERROR_SUCCESS,
                    );
                }
            }
        }
    });
}
