//! Pure-Rust ISO BMFF (`.mp4`) and `YUV4MPEG2` (`.y4m`) container demuxers
//! for Media Foundation `IMFSourceReader`.
//!
//! Written strictly from public specifications (ISO/IEC 14496-12 and
//! YUV4MPEG2) using Rust `std` only.

use crate::d3d12_com::{Guid, E_OUTOFMEMORY, S_OK};
use crate::mfplat_com::{
    MfAttributesStore, MF_AUDIO_FORMAT_AAC, MF_AUDIO_FORMAT_PCM, MF_E_UNSUPPORTED_BYTESTREAM_TYPE,
    MF_MAX_BUFFER_BYTES, MF_MEDIA_TYPE_AUDIO, MF_MEDIA_TYPE_VIDEO, MF_MT_ALL_SAMPLES_INDEPENDENT,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_COMPRESSED,
    MF_MT_DEFAULT_STRIDE, MF_MT_FIXED_SIZE_SAMPLES, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE,
    MF_MT_INTERLACE_MODE, MF_MT_MAJOR_TYPE, MF_MT_PIXEL_ASPECT_RATIO, MF_MT_SAMPLE_SIZE,
    MF_MT_SUBTYPE, MF_VIDEO_FORMAT_AV01, MF_VIDEO_FORMAT_H264, MF_VIDEO_FORMAT_HEVC,
    MF_VIDEO_FORMAT_I420, MF_VIDEO_FORMAT_VP90,
};
use std::collections::BTreeSet;
use std::sync::Arc;

const MAX_BOX_DEPTH: usize = 16;
const MAX_MP4_SAMPLES_PER_TRACK: usize = 1_000_000;
const MAX_Y4M_HEADER_BYTES: usize = 4096;
const MAX_Y4M_FRAME_HEADER_BYTES: usize = 1024;
const MF_VIDEO_INTERLACE_PROGRESSIVE: u32 = 2;

/// Single demuxed sample record referencing a slice in the container buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DemuxedSample {
    pub offset: usize,
    pub size: usize,
    pub timestamp_100ns: i64,
    pub duration_100ns: i64,
    pub is_keyframe: bool,
}

/// Parsed stream metadata and sample table inside an MP4 container.
#[derive(Debug, Clone)]
pub enum DemuxStreamInfo {
    Video {
        codec_fourcc: [u8; 4],
        subtype: Guid,
        width: u32,
        height: u32,
        fps_num: u32,
        fps_den: u32,
        duration_100ns: u64,
        samples: Vec<DemuxedSample>,
        hvcc: Option<Vec<u8>>,
        av1c: Option<Vec<u8>>,
        vpcc: Option<Vec<u8>>,
        ctts_offsets_100ns: Vec<i64>,
    },
    Audio {
        codec_fourcc: [u8; 4],
        subtype: Guid,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        duration_100ns: u64,
        samples: Vec<DemuxedSample>,
    },
}

impl DemuxStreamInfo {
    /// Returns `true` if this stream carries video samples.
    #[must_use]
    pub const fn is_video(&self) -> bool {
        matches!(self, Self::Video { .. })
    }

    /// Returns `true` if this stream carries audio samples.
    #[must_use]
    pub const fn is_audio(&self) -> bool {
        matches!(self, Self::Audio { .. })
    }

    /// Major media type GUID (`MFMediaType_Video` or `MFMediaType_Audio`).
    #[must_use]
    pub const fn major_type(&self) -> Guid {
        match self {
            Self::Video { .. } => MF_MEDIA_TYPE_VIDEO,
            Self::Audio { .. } => MF_MEDIA_TYPE_AUDIO,
        }
    }

    /// Native Media Foundation subtype GUID for this stream.
    #[must_use]
    pub const fn subtype(&self) -> Guid {
        match self {
            Self::Video { subtype, .. } | Self::Audio { subtype, .. } => *subtype,
        }
    }

    /// Stream duration in 100-nanosecond units.
    #[must_use]
    pub const fn duration_100ns(&self) -> u64 {
        match self {
            Self::Video { duration_100ns, .. } | Self::Audio { duration_100ns, .. } => {
                *duration_100ns
            }
        }
    }

    /// Demuxed sample table in decoding/presentation order.
    #[must_use]
    pub fn samples(&self) -> &[DemuxedSample] {
        match self {
            Self::Video { samples, .. } | Self::Audio { samples, .. } => samples,
        }
    }

    /// Returns the presentation timestamp (PTS = DTS + `ctts` offset) in 100ns units for `idx`.
    #[must_use]
    pub fn sample_pts_100ns(&self, idx: usize) -> Option<i64> {
        let smp = self.samples().get(idx)?;
        let ctts_off = match self {
            Self::Video {
                ctts_offsets_100ns, ..
            } => ctts_offsets_100ns.get(idx).copied().unwrap_or(0),
            Self::Audio { .. } => 0,
        };
        Some(smp.timestamp_100ns.saturating_add(ctts_off))
    }

    /// Returns the raw `hvcC` configuration payload if this is an MP4 HEVC video stream.
    #[must_use]
    pub fn hvcc_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Video { hvcc, .. } => hvcc.as_deref(),
            Self::Audio { .. } => None,
        }
    }

    /// Returns the raw `av1C` configuration payload if this is an MP4 AV1 video stream.
    #[must_use]
    pub fn av1c_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Video { av1c, .. } => av1c.as_deref(),
            Self::Audio { .. } => None,
        }
    }

    /// Returns the raw `vpcC` configuration payload if this is an MP4 VP9 video stream.
    #[must_use]
    pub fn vpcc_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Video { vpcc, .. } => vpcc.as_deref(),
            Self::Audio { .. } => None,
        }
    }

    /// Populates an `IMFAttributes` / `IMFMediaType` store with this stream's native format.
    pub fn populate_media_type(&self, store: &MfAttributesStore) -> i32 {
        match *self {
            Self::Video {
                subtype,
                width,
                height,
                fps_num,
                fps_den,
                ..
            } => {
                let frame_size = (u64::from(width) << 32) | u64::from(height);
                let frame_rate = (u64::from(fps_num) << 32) | u64::from(fps_den);
                let par = (1u64 << 32) | 1u64;
                for result in [
                    store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
                    store.set_guid(MF_MT_SUBTYPE, subtype),
                    store.set_u64(MF_MT_FRAME_SIZE, frame_size),
                    store.set_u64(MF_MT_FRAME_RATE, frame_rate),
                    store.set_u64(MF_MT_PIXEL_ASPECT_RATIO, par),
                    store.set_u32(MF_MT_INTERLACE_MODE, MF_VIDEO_INTERLACE_PROGRESSIVE),
                    store.set_u32(MF_MT_COMPRESSED, 1),
                    store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 0),
                    store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 0),
                ] {
                    if result != S_OK {
                        return result;
                    }
                }
                S_OK
            }
            Self::Audio {
                subtype,
                channels,
                sample_rate,
                ..
            } => {
                let compressed = u32::from(subtype != MF_AUDIO_FORMAT_PCM);
                for result in [
                    store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                    store.set_guid(MF_MT_SUBTYPE, subtype),
                    store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(channels)),
                    store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate),
                    store.set_u32(MF_MT_COMPRESSED, compressed),
                    store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
                    store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 0),
                ] {
                    if result != S_OK {
                        return result;
                    }
                }
                S_OK
            }
        }
    }
}

/// Parsed ISO BMFF (`.mp4`) container ready for sample extraction.
#[derive(Debug, Clone)]
pub struct ParsedMp4 {
    pub data: Arc<Vec<u8>>,
    pub movie_duration_100ns: u64,
    pub streams: Vec<DemuxStreamInfo>,
}

/// Parsed uncompressed `YUV4MPEG2` (`.y4m`) planar 4:2:0 (`I420`) video stream.
#[derive(Debug, Clone)]
pub struct ParsedY4m {
    pub data: Arc<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub frame_bytes: usize,
    pub frame_offsets: Vec<usize>,
}

impl ParsedY4m {
    /// Total stream duration in 100-nanosecond units.
    #[must_use]
    pub fn duration_100ns(&self) -> u64 {
        ticks_to_100ns(
            self.frame_offsets.len() as u64 * u64::from(self.fps_den),
            u64::from(self.fps_num),
        )
    }

    /// Timestamp in 100-nanosecond units for frame `frame_index`.
    #[must_use]
    pub fn frame_timestamp_100ns(&self, frame_index: usize) -> i64 {
        ticks_to_100ns(
            frame_index as u64 * u64::from(self.fps_den),
            u64::from(self.fps_num),
        ) as i64
    }

    /// Duration in 100-nanosecond units of a single frame.
    #[must_use]
    pub fn frame_duration_100ns(&self) -> i64 {
        ticks_to_100ns(u64::from(self.fps_den), u64::from(self.fps_num)) as i64
    }

    /// Populates an `IMFAttributes` / `IMFMediaType` store with `MFVideoFormat_I420`.
    pub fn populate_media_type(&self, store: &MfAttributesStore) -> i32 {
        let frame_size = (u64::from(self.width) << 32) | u64::from(self.height);
        let frame_rate = (u64::from(self.fps_num) << 32) | u64::from(self.fps_den);
        let par = (1u64 << 32) | 1u64;
        for result in [
            store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
            store.set_guid(MF_MT_SUBTYPE, MF_VIDEO_FORMAT_I420),
            store.set_u64(MF_MT_FRAME_SIZE, frame_size),
            store.set_u64(MF_MT_FRAME_RATE, frame_rate),
            store.set_u64(MF_MT_PIXEL_ASPECT_RATIO, par),
            store.set_u32(MF_MT_INTERLACE_MODE, MF_VIDEO_INTERLACE_PROGRESSIVE),
            store.set_u32(MF_MT_DEFAULT_STRIDE, self.width),
            store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
            store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 1),
            store.set_u32(MF_MT_COMPRESSED, 0),
            store.set_u32(MF_MT_SAMPLE_SIZE, self.frame_bytes as u32),
        ] {
            if result != S_OK {
                return result;
            }
        }
        S_OK
    }
}

/// Returns `true` when `bytes` begins with an ISO BMFF `ftyp` box signature.
#[must_use]
pub fn is_mp4_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && &bytes[4..8] == b"ftyp"
}

/// Returns `true` when `bytes` begins with the `YUV4MPEG2 ` stream signature.
#[must_use]
pub fn is_y4m_bytes(bytes: &[u8]) -> bool {
    bytes.starts_with(b"YUV4MPEG2 ")
}

#[inline]
fn ticks_to_100ns(ticks: u64, timescale: u64) -> u64 {
    if timescale == 0 {
        return 0;
    }
    ((u128::from(ticks) * 10_000_000u128) / u128::from(timescale)) as u64
}

#[inline]
fn signed_ticks_to_100ns(ticks: i64, timescale: u64) -> i64 {
    if timescale == 0 {
        return 0;
    }
    ((i128::from(ticks) * 10_000_000i128) / i128::from(timescale)) as i64
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn read_u16_be(slice: &[u8], off: usize) -> Result<u16, i32> {
    let bytes = slice
        .get(off..off + 2)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
}

fn read_u32_be(slice: &[u8], off: usize) -> Result<u32, i32> {
    let bytes = slice
        .get(off..off + 4)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn read_u64_be(slice: &[u8], off: usize) -> Result<u64, i32> {
    let bytes = slice
        .get(off..off + 8)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    Ok(u64::from_be_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
}

fn read_fourcc(slice: &[u8], off: usize) -> Result<[u8; 4], i32> {
    let bytes = slice
        .get(off..off + 4)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    Ok([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[derive(Debug, Clone, Copy)]
struct BoxSlice<'a> {
    box_type: [u8; 4],
    payload: &'a [u8],
}

fn parse_boxes<'a>(container: &'a [u8], depth: usize) -> Result<Vec<BoxSlice<'a>>, i32> {
    if depth > MAX_BOX_DEPTH {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut boxes = Vec::new();
    let mut pos = 0usize;
    while pos < container.len() {
        let rem = container.len() - pos;
        if rem < 8 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let size32 = read_u32_be(container, pos)?;
        let box_type = read_fourcc(container, pos + 4)?;
        let (hdr_len, total_size) = if size32 == 1 {
            if rem < 16 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let size64 = read_u64_be(container, pos + 8)?;
            let sz = usize::try_from(size64).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            (16usize, sz)
        } else if size32 == 0 {
            (8usize, rem)
        } else {
            (8usize, size32 as usize)
        };
        if total_size < hdr_len {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let end = pos
            .checked_add(total_size)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if end > container.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        boxes.push(BoxSlice {
            box_type,
            payload: &container[pos + hdr_len..end],
        });
        pos = end;
    }
    Ok(boxes)
}

fn find_box<'a>(boxes: &'a [BoxSlice<'a>], tag: &[u8; 4]) -> Option<&'a [u8]> {
    boxes.iter().find(|b| &b.box_type == tag).map(|b| b.payload)
}

fn fourcc_guid(fourcc: [u8; 4]) -> Guid {
    Guid::new(
        u32::from_le_bytes(fourcc),
        0x0000,
        0x0010,
        [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
    )
}

fn map_video_subtype(fourcc: [u8; 4]) -> Guid {
    match &fourcc {
        b"avc1" | b"avc3" => MF_VIDEO_FORMAT_H264,
        b"hvc1" | b"hev1" => MF_VIDEO_FORMAT_HEVC,
        b"vp09" => MF_VIDEO_FORMAT_VP90,
        b"av01" => MF_VIDEO_FORMAT_AV01,
        _ => fourcc_guid(fourcc),
    }
}

fn map_audio_subtype(fourcc: [u8; 4]) -> Guid {
    match &fourcc {
        b"mp4a" => MF_AUDIO_FORMAT_AAC,
        b"lpcm" | b"sowt" | b"twos" => MF_AUDIO_FORMAT_PCM,
        _ => fourcc_guid(fourcc),
    }
}

fn parse_mvhd(payload: &[u8]) -> Result<(u32, u64), i32> {
    if payload.len() < 4 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let version = payload[0];
    match version {
        0 => {
            if payload.len() < 20 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let timescale = read_u32_be(payload, 12)?;
            let duration = u64::from(read_u32_be(payload, 16)?);
            Ok((timescale, duration))
        }
        1 => {
            if payload.len() < 32 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let timescale = read_u32_be(payload, 20)?;
            let duration = read_u64_be(payload, 24)?;
            Ok((timescale, duration))
        }
        _ => Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    }
}

fn parse_tkhd_dimensions(payload: &[u8]) -> Result<(u32, u32), i32> {
    if payload.len() < 4 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let version = payload[0];
    let (w_off, h_off) = match version {
        0 => (76usize, 80usize),
        1 => (88usize, 92usize),
        _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    };
    if payload.len() < h_off + 4 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let w = read_u32_be(payload, w_off)? >> 16;
    let h = read_u32_be(payload, h_off)? >> 16;
    Ok((w, h))
}

fn parse_mdhd(payload: &[u8]) -> Result<(u32, u64), i32> {
    let (timescale, duration) = parse_mvhd(payload)?;
    if timescale == 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok((timescale, duration))
}

fn parse_hdlr(payload: &[u8]) -> Result<[u8; 4], i32> {
    if payload.len() < 12 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    read_fourcc(payload, 8)
}

#[derive(Debug, Clone)]
enum SampleEntryMeta {
    Video {
        fourcc: [u8; 4],
        width: u32,
        height: u32,
        hvcc: Option<Vec<u8>>,
        av1c: Option<Vec<u8>>,
        vpcc: Option<Vec<u8>>,
    },
    Audio {
        fourcc: [u8; 4],
        channels: u16,
        bits_per_sample: u16,
        sample_rate: u32,
    },
}

fn find_child_box_payload<'a>(data: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let box_type = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let (hdr, total) = if size32 == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let s64 = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            let Ok(sz) = usize::try_from(s64) else {
                break;
            };
            (16usize, sz)
        } else if size32 == 0 {
            (8usize, data.len() - pos)
        } else {
            (8usize, size32 as usize)
        };
        if total < hdr {
            break;
        }
        let Some(end) = pos.checked_add(total) else {
            break;
        };
        if end > data.len() {
            break;
        }
        let payload = &data[pos + hdr..end];
        if &box_type == tag {
            return Some(payload);
        }
        pos = end;
    }
    None
}

fn parse_stsd(payload: &[u8], handler: [u8; 4]) -> Result<SampleEntryMeta, i32> {
    if payload.len() < 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let entry_count = read_u32_be(payload, 4)?;
    if entry_count == 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let entry_slice = &payload[8..];
    if entry_slice.len() < 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let entry_size = read_u32_be(entry_slice, 0)? as usize;
    let fourcc = read_fourcc(entry_slice, 4)?;
    if entry_size < 16 || entry_size > entry_slice.len() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let entry = &entry_slice[..entry_size];
    match &handler {
        b"vide" => {
            if entry.len() < 36 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let width = u32::from(read_u16_be(entry, 32)?);
            let height = u32::from(read_u16_be(entry, 34)?);
            // ISO/IEC 14496-15: VisualSampleEntry has 8-byte box header + 78 fixed bytes.
            let hvcc = if matches!(&fourcc, b"hvc1" | b"hev1") && entry.len() > 86 {
                find_child_box_payload(&entry[86..], b"hvcC").map(<[u8]>::to_vec)
            } else {
                None
            };
            let av1c = if &fourcc == b"av01" && entry.len() > 86 {
                find_child_box_payload(&entry[86..], b"av1C").map(<[u8]>::to_vec)
            } else {
                None
            };
            let vpcc = if &fourcc == b"vp09" && entry.len() > 86 {
                find_child_box_payload(&entry[86..], b"vpcC").map(<[u8]>::to_vec)
            } else {
                None
            };
            Ok(SampleEntryMeta::Video {
                fourcc,
                width,
                height,
                hvcc,
                av1c,
                vpcc,
            })
        }
        b"soun" => {
            if entry.len() < 36 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let channels = read_u16_be(entry, 24)?;
            let bits_per_sample = read_u16_be(entry, 26)?;
            let sample_rate = read_u32_be(entry, 32)? >> 16;
            if channels == 0 || sample_rate == 0 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            Ok(SampleEntryMeta::Audio {
                fourcc,
                channels,
                bits_per_sample,
                sample_rate,
            })
        }
        _ => Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    }
}

fn parse_stts(payload: &[u8]) -> Result<Vec<(u32, u32)>, i32> {
    if payload.len() < 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let count = read_u32_be(payload, 4)? as usize;
    let needed = count
        .checked_mul(8)
        .and_then(|n| n.checked_add(8))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if needed > payload.len() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let base = 8 + i * 8;
        let sample_count = read_u32_be(payload, base)?;
        let sample_delta = read_u32_be(payload, base + 4)?;
        entries.push((sample_count, sample_delta));
    }
    Ok(entries)
}

fn parse_ctts(payload: &[u8]) -> Result<Vec<(u32, i64)>, i32> {
    if payload.len() < 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let version = payload[0];
    let count = read_u32_be(payload, 4)? as usize;
    let needed = count
        .checked_mul(8)
        .and_then(|n| n.checked_add(8))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if needed > payload.len() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let base = 8 + i * 8;
        let sample_count = read_u32_be(payload, base)?;
        let sample_offset = match version {
            0 => i64::from(read_u32_be(payload, base + 4)?),
            1 => i64::from(read_u32_be(payload, base + 4)? as i32),
            _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
        };
        entries.push((sample_count, sample_offset));
    }
    Ok(entries)
}

fn parse_stsz(payload: &[u8]) -> Result<Vec<usize>, i32> {
    if payload.len() < 12 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let fixed_size = read_u32_be(payload, 4)? as usize;
    let sample_count = read_u32_be(payload, 8)? as usize;
    if sample_count > MAX_MP4_SAMPLES_PER_TRACK {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    if fixed_size != 0 {
        return Ok(vec![fixed_size; sample_count]);
    }
    let needed = sample_count
        .checked_mul(4)
        .and_then(|n| n.checked_add(12))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if needed > payload.len() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut sizes = Vec::with_capacity(sample_count);
    for i in 0..sample_count {
        sizes.push(read_u32_be(payload, 12 + i * 4)? as usize);
    }
    Ok(sizes)
}

#[derive(Debug, Clone, Copy)]
struct StscRun {
    first_chunk: u32,
    samples_per_chunk: u32,
}

fn parse_stsc(payload: &[u8]) -> Result<Vec<StscRun>, i32> {
    if payload.len() < 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let count = read_u32_be(payload, 4)? as usize;
    if count == 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let needed = count
        .checked_mul(12)
        .and_then(|n| n.checked_add(8))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if needed > payload.len() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut runs = Vec::with_capacity(count);
    let mut prev_first = 0u32;
    for i in 0..count {
        let base = 8 + i * 12;
        let first_chunk = read_u32_be(payload, base)?;
        let samples_per_chunk = read_u32_be(payload, base + 4)?;
        if first_chunk == 0 || first_chunk <= prev_first {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        prev_first = first_chunk;
        runs.push(StscRun {
            first_chunk,
            samples_per_chunk,
        });
    }
    Ok(runs)
}

fn parse_chunk_offsets(stco: Option<&[u8]>, co64: Option<&[u8]>) -> Result<Vec<u64>, i32> {
    if let Some(payload) = stco {
        if payload.len() < 8 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let count = read_u32_be(payload, 4)? as usize;
        let needed = count
            .checked_mul(4)
            .and_then(|n| n.checked_add(8))
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if needed > payload.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut offsets = Vec::with_capacity(count);
        for i in 0..count {
            offsets.push(u64::from(read_u32_be(payload, 8 + i * 4)?));
        }
        return Ok(offsets);
    }
    if let Some(payload) = co64 {
        if payload.len() < 8 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let count = read_u32_be(payload, 4)? as usize;
        let needed = count
            .checked_mul(8)
            .and_then(|n| n.checked_add(8))
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if needed > payload.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut offsets = Vec::with_capacity(count);
        for i in 0..count {
            offsets.push(read_u64_be(payload, 8 + i * 8)?);
        }
        return Ok(offsets);
    }
    Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

fn parse_stss(payload: &[u8]) -> Result<BTreeSet<u32>, i32> {
    if payload.len() < 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let count = read_u32_be(payload, 4)? as usize;
    let needed = count
        .checked_mul(4)
        .and_then(|n| n.checked_add(8))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if needed > payload.len() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut sync = BTreeSet::new();
    for i in 0..count {
        sync.insert(read_u32_be(payload, 8 + i * 4)?);
    }
    Ok(sync)
}

fn compute_fps_ratio(
    stts: &[(u32, u32)],
    timescale: u32,
    total_ticks: u64,
    count: usize,
) -> (u32, u32) {
    if stts.len() == 1 && stts[0].1 > 0 {
        let num = u64::from(timescale);
        let den = u64::from(stts[0].1);
        let g = gcd_u64(num, den);
        let rn = (num / g).clamp(1, u64::from(u32::MAX)) as u32;
        let rd = (den / g).clamp(1, u64::from(u32::MAX)) as u32;
        return (rn, rd);
    }
    if count > 0 && total_ticks > 0 {
        let num = (count as u64).saturating_mul(u64::from(timescale));
        let g = gcd_u64(num, total_ticks);
        let rn = (num / g).clamp(1, u64::from(u32::MAX)) as u32;
        let rd = (total_ticks / g).clamp(1, u64::from(u32::MAX)) as u32;
        return (rn, rd);
    }
    (30, 1)
}

fn parse_trak(
    trak_payload: &[u8],
    file_len: usize,
    depth: usize,
) -> Result<Option<DemuxStreamInfo>, i32> {
    let trak_boxes = parse_boxes(trak_payload, depth)?;
    let (tkhd_w, tkhd_h) = match find_box(&trak_boxes, b"tkhd") {
        Some(p) => parse_tkhd_dimensions(p)?,
        None => (0, 0),
    };
    let mdia_payload = find_box(&trak_boxes, b"mdia").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let mdia_boxes = parse_boxes(mdia_payload, depth + 1)?;
    let mdhd_payload = find_box(&mdia_boxes, b"mdhd").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let (mdhd_timescale, _mdhd_duration) = parse_mdhd(mdhd_payload)?;
    let hdlr_payload = find_box(&mdia_boxes, b"hdlr").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let handler = parse_hdlr(hdlr_payload)?;
    if &handler != b"vide" && &handler != b"soun" {
        return Ok(None);
    }

    let minf_payload = find_box(&mdia_boxes, b"minf").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let minf_boxes = parse_boxes(minf_payload, depth + 2)?;
    let stbl_payload = find_box(&minf_boxes, b"stbl").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let stbl_boxes = parse_boxes(stbl_payload, depth + 3)?;

    let stsd_payload = find_box(&stbl_boxes, b"stsd").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let sample_meta = parse_stsd(stsd_payload, handler)?;

    let stts_payload = find_box(&stbl_boxes, b"stts").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let stts = parse_stts(stts_payload)?;

    let stsz_payload = find_box(&stbl_boxes, b"stsz").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let sample_sizes = parse_stsz(stsz_payload)?;

    let stsc_payload = find_box(&stbl_boxes, b"stsc").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let stsc = parse_stsc(stsc_payload)?;

    let chunk_offsets = parse_chunk_offsets(
        find_box(&stbl_boxes, b"stco"),
        find_box(&stbl_boxes, b"co64"),
    )?;
    let sync_samples = match find_box(&stbl_boxes, b"stss") {
        Some(p) => Some(parse_stss(p)?),
        None => None,
    };
    let ctts_runs = match find_box(&stbl_boxes, b"ctts") {
        Some(p) => Some(parse_ctts(p)?),
        None => None,
    };

    let total_samples = sample_sizes.len();
    let stts_total: usize = stts
        .iter()
        .try_fold(0usize, |acc, &(cnt, _)| acc.checked_add(cnt as usize))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if stts_total < total_samples {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut samples = Vec::with_capacity(total_samples);
    let mut sample_idx = 0usize;
    let mut stsc_idx = 0usize;
    let mut stts_idx = 0usize;
    let mut stts_rem = stts.first().map_or(0, |&(cnt, _)| cnt);
    let mut dts_ticks = 0u64;

    for (c_idx, &chunk_off_u64) in chunk_offsets.iter().enumerate() {
        if sample_idx >= total_samples {
            break;
        }
        let chunk_num = u32::try_from(c_idx + 1).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        while stsc_idx + 1 < stsc.len() && stsc[stsc_idx + 1].first_chunk <= chunk_num {
            stsc_idx += 1;
        }
        if stsc[stsc_idx].first_chunk > chunk_num {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut cur_offset =
            usize::try_from(chunk_off_u64).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        for _ in 0..stsc[stsc_idx].samples_per_chunk {
            if sample_idx >= total_samples {
                break;
            }
            while stts_rem == 0 {
                stts_idx += 1;
                if stts_idx >= stts.len() {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                stts_rem = stts[stts_idx].0;
            }
            let delta = u64::from(stts[stts_idx].1);
            stts_rem -= 1;

            let size = sample_sizes[sample_idx];
            let end_offset = cur_offset
                .checked_add(size)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            if end_offset > file_len {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }

            let one_based = (sample_idx + 1) as u32;
            let is_keyframe = match &sync_samples {
                Some(sync_set) => sync_set.contains(&one_based),
                None => true,
            };

            samples.push(DemuxedSample {
                offset: cur_offset,
                size,
                timestamp_100ns: ticks_to_100ns(dts_ticks, u64::from(mdhd_timescale)) as i64,
                duration_100ns: ticks_to_100ns(delta, u64::from(mdhd_timescale)) as i64,
                is_keyframe,
            });
            dts_ticks = dts_ticks
                .checked_add(delta)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            cur_offset = end_offset;
            sample_idx += 1;
        }
    }

    if sample_idx != total_samples {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let duration_100ns = ticks_to_100ns(dts_ticks, u64::from(mdhd_timescale));
    let stream = match sample_meta {
        SampleEntryMeta::Video {
            fourcc,
            width,
            height,
            hvcc,
            av1c,
            vpcc,
        } => {
            let final_w = if width > 0 { width } else { tkhd_w };
            let final_h = if height > 0 { height } else { tkhd_h };
            if final_w == 0 || final_h == 0 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let (fps_num, fps_den) =
                compute_fps_ratio(&stts, mdhd_timescale, dts_ticks, samples.len());
            let mut ctts_offsets_100ns = Vec::new();
            if let Some(runs) = ctts_runs {
                ctts_offsets_100ns.reserve(samples.len());
                for (cnt, off_ticks) in runs {
                    let off_100ns = signed_ticks_to_100ns(off_ticks, u64::from(mdhd_timescale));
                    let take = (cnt as usize).min(samples.len() - ctts_offsets_100ns.len());
                    ctts_offsets_100ns.extend(std::iter::repeat(off_100ns).take(take));
                    if ctts_offsets_100ns.len() >= samples.len() {
                        break;
                    }
                }
            }
            DemuxStreamInfo::Video {
                codec_fourcc: fourcc,
                subtype: map_video_subtype(fourcc),
                width: final_w,
                height: final_h,
                fps_num,
                fps_den,
                duration_100ns,
                samples,
                hvcc,
                av1c,
                vpcc,
                ctts_offsets_100ns,
            }
        }
        SampleEntryMeta::Audio {
            fourcc,
            channels,
            bits_per_sample,
            sample_rate,
        } => DemuxStreamInfo::Audio {
            codec_fourcc: fourcc,
            subtype: map_audio_subtype(fourcc),
            channels,
            sample_rate,
            bits_per_sample,
            duration_100ns,
            samples,
        },
    };
    Ok(Some(stream))
}

/// Parses an ISO BMFF (`.mp4`) container from `bytes`.
pub fn parse_mp4(bytes: &[u8]) -> Result<ParsedMp4, i32> {
    if bytes.len() > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    let top_boxes = parse_boxes(bytes, 0)?;
    let ftyp = find_box(&top_boxes, b"ftyp").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if ftyp.len() < 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let moov_payload = find_box(&top_boxes, b"moov").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let moov_boxes = parse_boxes(moov_payload, 1)?;
    let mvhd_payload = find_box(&moov_boxes, b"mvhd").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let (movie_timescale, movie_duration_ticks) = parse_mvhd(mvhd_payload)?;

    let mut streams = Vec::new();
    for b in &moov_boxes {
        if &b.box_type == b"trak" {
            if let Some(stream) = parse_trak(b.payload, bytes.len(), 2)? {
                streams.push(stream);
            }
        }
    }
    if streams.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut movie_duration_100ns = ticks_to_100ns(movie_duration_ticks, u64::from(movie_timescale));
    if movie_duration_100ns == 0 {
        movie_duration_100ns = streams
            .iter()
            .map(DemuxStreamInfo::duration_100ns)
            .max()
            .unwrap_or(0);
    }

    Ok(ParsedMp4 {
        data: Arc::new(bytes.to_vec()),
        movie_duration_100ns,
        streams,
    })
}

/// Parses an uncompressed `YUV4MPEG2` (`.y4m`) planar 4:2:0 (`I420`) video stream.
pub fn parse_y4m(bytes: &[u8]) -> Result<ParsedY4m, i32> {
    if bytes.len() > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if !is_y4m_bytes(bytes) {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let header_scan_limit = bytes.len().min(MAX_Y4M_HEADER_BYTES);
    let header_end = bytes[..header_scan_limit]
        .iter()
        .position(|&b| b == b'\n')
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let header_str = std::str::from_utf8(&bytes["YUV4MPEG2 ".len()..header_end])
        .map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;

    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut fps: (u32, u32) = (25, 1);
    let mut supported_420 = true;

    for token in header_str.split(' ') {
        if token.is_empty() {
            continue;
        }
        let (tag, val) = token.split_at(1);
        match tag {
            "W" => {
                let w = val
                    .parse::<u32>()
                    .map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                width = Some(w);
            }
            "H" => {
                let h = val
                    .parse::<u32>()
                    .map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                height = Some(h);
            }
            "F" => {
                let (num_s, den_s) = val
                    .split_once(':')
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let num = num_s
                    .parse::<u32>()
                    .map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let den = den_s
                    .parse::<u32>()
                    .map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                if num == 0 || den == 0 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                fps = (num, den);
            }
            "C" => {
                supported_420 = matches!(val, "420" | "420jpeg" | "420paldv" | "420mpeg2");
                if !supported_420 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
            }
            "I" | "A" | "X" => {}
            _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
        }
    }

    let w = width.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let h = height.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if !supported_420 || w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let luma_bytes = (w as usize)
        .checked_mul(h as usize)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let frame_bytes = luma_bytes
        .checked_mul(3)
        .map(|n| n / 2)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if frame_bytes == 0 || frame_bytes > MF_MAX_BUFFER_BYTES {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut frame_offsets = Vec::new();
    let mut pos = header_end + 1;
    while pos < bytes.len() {
        if !bytes[pos..].starts_with(b"FRAME") {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let after_kw = pos + "FRAME".len();
        if after_kw >= bytes.len() || (bytes[after_kw] != b'\n' && bytes[after_kw] != b' ') {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let scan_end = bytes.len().min(pos + MAX_Y4M_FRAME_HEADER_BYTES);
        let rel_nl = bytes[pos..scan_end]
            .iter()
            .position(|&b| b == b'\n')
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let data_start = pos + rel_nl + 1;
        let data_end = data_start
            .checked_add(frame_bytes)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if data_end > bytes.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        frame_offsets.push(data_start);
        pos = data_end;
    }

    if frame_offsets.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    Ok(ParsedY4m {
        data: Arc::new(bytes.to_vec()),
        width: w,
        height: h,
        fps_num: fps.0,
        fps_den: fps.1,
        frame_bytes,
        frame_offsets,
    })
}
