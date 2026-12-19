//! Pure-Rust Media Foundation Phase 5 (`IMFTransform` / `MFTEnumEx` / `MFTEnum`
//! software transform registry, built-in PCM Converter/Resampler MFT, built-in
//! FLAC Decoder MFT, `IMFSinkWriter` for uncompressed RIFF/WAVE and YUV4MPEG2,
//! `IMFMediaSink`, and `MFCreateFile` sandboxed `IMFByteStream` support).
//!
//! Written strictly from public Microsoft Media Foundation COM ABI specifications
//! (`mfapi.h`, `mftransform.h`, `mfidl.h`, `mfreadwrite.h`, `mferror.h`) using Rust `std` only.

use crate::d3d12_com::{
    Guid, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, IID_IUNKNOWN,
    S_OK,
};
use crate::mfplat_aac::{
    encode_aac_pcm_f64, parse_aac_user_data, AacDecoder, AacOutputFormat, AdtsFrameHeader,
    AudioSpecificConfig, MF_AUDIO_FORMAT_RAW_AAC1,
};
use crate::mfplat_com::{
    alloc_mf_com, co_task_alloc, com_query_interface_raw, com_vtable_slot, default_mf_platform,
    init_attrs_vtable, init_out_ptr, is_valid_guest_mut_ptr, is_valid_guest_ptr,
    read_guest_byte_stream, read_guid_arg, read_wstr_bounded, strip_file_url_prefix, valid_mf_obj,
    ComUnknownRef, MfAttributesStore, MfByteStreamState, MfComObject, MfComPayload, MfComTracker,
    MfMediaBufferState, MfPlatformState, MfSampleState, HRESULT_FILE_NOT_FOUND,
    MF_AUDIO_FORMAT_AAC, MF_AUDIO_FORMAT_FLOAT, MF_AUDIO_FORMAT_PCM, MF_E_BUFFERTOOSMALL,
    MF_E_INVALIDMEDIATYPE, MF_E_INVALIDREQUEST, MF_E_INVALIDSTREAMNUMBER, MF_E_NO_MORE_TYPES,
    MF_E_SHUTDOWN, MF_E_TOPO_CODEC_NOT_FOUND, MF_E_UNSUPPORTED_BYTESTREAM_TYPE,
    MF_E_UNSUPPORTED_SERVICE, MF_MAX_BUFFER_BYTES, MF_MEDIA_TYPE_AUDIO, MF_MEDIA_TYPE_VIDEO,
    MF_MT_ALL_SAMPLES_INDEPENDENT, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_BITS_PER_SAMPLE,
    MF_MT_AUDIO_BLOCK_ALIGNMENT, MF_MT_AUDIO_CHANNEL_MASK, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_COMPRESSED, MF_MT_FIXED_SIZE_SAMPLES, MF_MT_FRAME_RATE,
    MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE, MF_MT_SAMPLE_SIZE, MF_MT_SUBTYPE, MF_MT_USER_DATA,
    MF_VIDEO_FORMAT_AV01, MF_VIDEO_FORMAT_H264, MF_VIDEO_FORMAT_HEVC, MF_VIDEO_FORMAT_I420,
    MF_VIDEO_FORMAT_NV12, MF_VIDEO_FORMAT_RGB32, MF_VIDEO_FORMAT_VP90,
};
use crate::mfplat_ebml::mfplat_av1::{self, Av1Av1CConfig, Av1Decoder};
use crate::mfplat_ebml::{
    MF_AUDIO_FORMAT_FLAC, MF_AUDIO_FORMAT_OPUS, MF_AUDIO_FORMAT_VORBIS, MF_VIDEO_FORMAT_VP80,
};
use crate::mfplat_h264::mfplat_hevc::{HevcDecoder, HvccConfig};
use crate::mfplat_h264::{
    populate_h264_output_media_type, AvccConfig, H264Decoder, H264OutputFormat,
    MF_VIDEO_FORMAT_ARGB32,
};
use crate::mfplat_mp3::{
    encode_pcm_f64, skip_id3v2_tags, strip_id3v1_end, Mp3Decoder, Mp3FrameHeader, Mp3OutputFormat,
    MF_AUDIO_FORMAT_MP3,
};
use crate::mfplat_ogg_flac::{
    decode_flac_frame, parse_flac, parse_flac_streaminfo, FlacStreamInfo, MF_VIDEO_FORMAT_THEORA,
};
use crate::mfplat_vorbis::{
    encode_vorbis_pcm_f64, unpack_vorbis_headers_blob, VorbisDecoder, VorbisHeaders,
    VorbisOutputFormat,
};
use crate::vfs::VfsRouter;
use crate::win64_os_ext::default_os_ext;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::mem::size_of;
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex};

const ZERO_GUID: Guid = Guid::new(0, 0, 0, [0; 8]);

// ---- COM IIDs & MFT/SinkWriter Constants ----

/// `IMFActivate` (`7fee9e9a-4a89-47a6-899c-b6a53a70fb67`).
pub const IID_IMF_ACTIVATE: Guid = Guid::new(
    0x7fee_9e9a,
    0x4a89,
    0x47a6,
    [0x89, 0x9c, 0xb6, 0xa5, 0x3a, 0x70, 0xfb, 0x67],
);

/// `IMFTransform` (`bf94c121-5b05-4e6f-8000-ba598961414d`).
pub const IID_IMF_TRANSFORM: Guid = Guid::new(
    0xbf94_c121,
    0x5b05,
    0x4e6f,
    [0x80, 0x00, 0xba, 0x59, 0x89, 0x61, 0x41, 0x4d],
);

/// `IMFSinkWriter` (`3137f1cd-fe5e-4805-a5d8-fb477448cb3d`).
pub const IID_IMF_SINK_WRITER: Guid = Guid::new(
    0x3137_f1cd,
    0xfe5e,
    0x4805,
    [0xa5, 0xd8, 0xfb, 0x47, 0x74, 0x48, 0xcb, 0x3d],
);

/// `IMFMediaSink` (`6ef2a660-47c0-4666-b13d-cbb717f2fa2c`).
pub const IID_IMF_MEDIA_SINK: Guid = Guid::new(
    0x6ef2_a660,
    0x47c0,
    0x4666,
    [0xb1, 0x3d, 0xcb, 0xb7, 0x17, 0xf2, 0xfa, 0x2c],
);

// MFT Category GUIDs (`mfapi.h`).
pub const MFT_CATEGORY_VIDEO_DECODER: Guid = Guid::new(
    0xd6c0_2d4b,
    0x6833,
    0x45b4,
    [0x97, 0x1a, 0x05, 0xa4, 0xb0, 0x4b, 0xab, 0x91],
);
pub const MFT_CATEGORY_VIDEO_ENCODER: Guid = Guid::new(
    0xf79e_ac7d,
    0xe545,
    0x4387,
    [0xbd, 0xee, 0xd6, 0x47, 0xd7, 0xbd, 0xe4, 0x2a],
);
pub const MFT_CATEGORY_VIDEO_EFFECT: Guid = Guid::new(
    0x12e1_7c21,
    0x532c,
    0x4a6e,
    [0x8a, 0x1c, 0x40, 0x82, 0x5a, 0x73, 0x63, 0x97],
);
pub const MFT_CATEGORY_AUDIO_DECODER: Guid = Guid::new(
    0x9ea7_3fb4,
    0xef7a,
    0x4559,
    [0x8d, 0x5d, 0x71, 0x9d, 0x8f, 0x04, 0x26, 0xc7],
);
pub const MFT_CATEGORY_AUDIO_ENCODER: Guid = Guid::new(
    0x91c6_4bd0,
    0xf91e,
    0x4d8c,
    [0x92, 0x76, 0xdb, 0x24, 0x82, 0x79, 0xd9, 0x75],
);
pub const MFT_CATEGORY_AUDIO_EFFECT: Guid = Guid::new(
    0x1106_4c48,
    0x3648,
    0x4ed0,
    [0x93, 0x2e, 0x05, 0xce, 0x8a, 0xc8, 0x11, 0xb7],
);

// MFT Attribute GUIDs (`mfapi.h`).
pub const MFT_FRIENDLY_NAME_ATTRIBUTE: Guid = Guid::new(
    0x314f_fbae,
    0x5b41,
    0x4c95,
    [0x9c, 0x19, 0x4e, 0x7d, 0x58, 0x6f, 0xac, 0xe3],
);
pub const MFT_TRANSFORM_CLSID_ATTRIBUTE: Guid = Guid::new(
    0x6821_c42b,
    0x65a4,
    0x4e82,
    [0x99, 0xbc, 0x9a, 0x88, 0x20, 0x5e, 0xcd, 0x0c],
);
pub const MFT_INPUT_TYPES_ATTRIBUTES: Guid = Guid::new(
    0x4276_c9b1,
    0x759d,
    0x4bf3,
    [0x9c, 0xd0, 0x0d, 0x72, 0x3d, 0x13, 0x8f, 0x96],
);
pub const MFT_OUTPUT_TYPES_ATTRIBUTES: Guid = Guid::new(
    0x8eae_8cf3,
    0xa44f,
    0x4306,
    [0xba, 0x5c, 0xbf, 0x5d, 0xda, 0x24, 0x28, 0x18],
);
pub const MF_TRANSFORM_CATEGORY_ATTRIBUTE: Guid = Guid::new(
    0xceab_ba49,
    0x506d,
    0x4757,
    [0xa6, 0xff, 0x66, 0xc1, 0x84, 0x98, 0x7e, 0x4e],
);
pub const MF_TRANSFORM_FLAGS_ATTRIBUTE: Guid = Guid::new(
    0x9359_bb7e,
    0x6275,
    0x46c4,
    [0xa0, 0x25, 0x1c, 0x01, 0xe4, 0x5f, 0x1a, 0x86],
);

/// Built-in CLSID for AnotherLayer PCM Audio Converter / Resampler MFT.
pub const CLSID_AL_PCM_CONVERTER_MFT: Guid = Guid::new(
    0x414c_4d46,
    0x5043,
    0x4d31,
    [0x80, 0x00, 0x41, 0x4c, 0x50, 0x43, 0x4d, 0x01],
);

/// Built-in CLSID for AnotherLayer FLAC Audio Decoder MFT.
pub const CLSID_AL_FLAC_DECODER_MFT: Guid = Guid::new(
    0x414c_4d46,
    0x464c,
    0x4143,
    [0x80, 0x00, 0x41, 0x4c, 0x46, 0x4c, 0x41, 0x01],
);

/// Built-in CLSID for AnotherLayer MP3 Audio Decoder MFT.
pub const CLSID_AL_MP3_DECODER_MFT: Guid = Guid::new(
    0x414c_4d46,
    0x4d50,
    0x3331,
    [0x80, 0x00, 0x41, 0x4c, 0x4d, 0x50, 0x33, 0x01],
);

/// Built-in CLSID for AnotherLayer Vorbis Audio Decoder MFT.
pub const CLSID_AL_VORBIS_DECODER_MFT: Guid = Guid::new(
    0x414c_4d46,
    0x564f,
    0x5242,
    [0x80, 0x00, 0x41, 0x4c, 0x56, 0x4f, 0x52, 0x01],
);

/// Built-in CLSID for AnotherLayer Opus Audio Decoder MFT.
pub const CLSID_AL_OPUS_DECODER_MFT: Guid = Guid::new(
    0x414c_4d46,
    0x4f50,
    0x5553,
    [0x80, 0x00, 0x41, 0x4c, 0x4f, 0x50, 0x55, 0x01],
);

/// Built-in CLSID for AnotherLayer AAC-LC Audio Decoder MFT.
pub const CLSID_AL_AAC_DECODER_MFT: Guid = Guid::new(
    0x414c_4d46,
    0x4141,
    0x434c,
    [0x80, 0x00, 0x41, 0x4c, 0x41, 0x41, 0x43, 0x01],
);

/// Built-in CLSID for AnotherLayer H.264 Constrained Baseline Video Decoder MFT.
pub const CLSID_AL_H264_DECODER_MFT: Guid = Guid::new(
    0x414c_4d46,
    0x4832,
    0x3634,
    [0x80, 0x00, 0x41, 0x4c, 0x48, 0x32, 0x36, 0x34],
);

/// Windows Media Foundation video subtype for MP4 `hvc1` HEVC (`FCC('hvc1')`).
pub const MF_VIDEO_FORMAT_HVC1: Guid = Guid::new(
    0x3163_7668,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// Built-in CLSID for AnotherLayer HEVC / H.265 Main Profile Video Decoder MFT.
pub const CLSID_AL_HEVC_DECODER_MFT: Guid = Guid::new(
    0x414c_4d46,
    0x4845,
    0x5643,
    [0x80, 0x00, 0x41, 0x4c, 0x48, 0x45, 0x56, 0x43],
);

/// Alias for `MFVideoFormat_AV01` (`FCC('AV01')`).
pub const MF_VIDEO_FORMAT_AV1: Guid = MF_VIDEO_FORMAT_AV01;

/// Built-in CLSID for AnotherLayer AV1 Main Profile Video Decoder MFT.
pub const CLSID_AL_AV1_DECODER_MFT: Guid = Guid::new(
    0x414c_4d46,
    0x4156,
    0x3031,
    [0x80, 0x00, 0x41, 0x4c, 0x41, 0x56, 0x30, 0x31],
);

// MFT Enum Flags (`mfapi.h`).
pub const MFT_ENUM_FLAG_SYNCMFT: u32 = 0x0000_0001;
pub const MFT_ENUM_FLAG_ASYNCMFT: u32 = 0x0000_0002;
pub const MFT_ENUM_FLAG_HARDWARE: u32 = 0x0000_0004;
pub const MFT_ENUM_FLAG_FIELDOFUSE: u32 = 0x0000_0008;
pub const MFT_ENUM_FLAG_LOCALMFT: u32 = 0x0000_0010;
pub const MFT_ENUM_FLAG_TRANSCODE_ONLY: u32 = 0x0000_0020;
pub const MFT_ENUM_FLAG_SORTANDFILTER: u32 = 0x0000_0040;
pub const MFT_ENUM_FLAG_ALL: u32 = 0x0000_003F;

// MFT Method Flags & Status (`mftransform.h`).
pub const MFT_SET_TYPE_TEST_ONLY: u32 = 0x0000_0001;
pub const MFT_INPUT_STATUS_ACCEPT_DATA: u32 = 0x0000_0001;
pub const MFT_OUTPUT_STATUS_SAMPLE_READY: u32 = 0x0000_0001;
pub const MFT_OUTPUT_STREAM_PROVIDES_SAMPLES: u32 = 0x0000_0100;
pub const MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES: u32 = 0x0000_0200;

pub const MFT_MESSAGE_COMMAND_FLUSH: u32 = 0x0000_0000;
pub const MFT_MESSAGE_COMMAND_DRAIN: u32 = 0x0000_0001;
pub const MFT_MESSAGE_NOTIFY_BEGIN_STREAMING: u32 = 0x1000_0000;
pub const MFT_MESSAGE_NOTIFY_END_STREAMING: u32 = 0x1000_0001;
pub const MFT_MESSAGE_NOTIFY_END_OF_STREAM: u32 = 0x1000_0002;
pub const MFT_MESSAGE_NOTIFY_START_OF_STREAM: u32 = 0x1000_0003;

// MFT / SinkWriter HRESULTs (`mferror.h`).
pub const MF_E_NOTACCEPTING: i32 = 0xC00D_36B5u32 as i32;
pub const MF_E_TRANSFORM_TYPE_NOT_SET: i32 = 0xC00D_6D60u32 as i32;
pub const MF_E_TRANSFORM_NEED_MORE_INPUT: i32 = 0xC00D_6D72u32 as i32;

/// Wildcard stream index for `IMFSinkWriter::Flush` / `GetStatistics`.
pub const MF_SINK_WRITER_ALL_STREAMS: u32 = 0xFFFF_FFFE;
/// Wildcard invalid stream index.
pub const MF_SINK_WRITER_INVALID_STREAM_INDEX: u32 = 0xFFFF_FFFF;

// `MFCreateFile` constants (`mfidl.h`).
pub const MF_ACCESSMODE_READ: u32 = 1;
pub const MF_ACCESSMODE_WRITE: u32 = 2;
pub const MF_ACCESSMODE_READWRITE: u32 = 3;
pub const MF_OPENMODE_FAIL_IF_NOT_EXIST: u32 = 0;
pub const MF_OPENMODE_FAIL_IF_EXIST: u32 = 1;
pub const MF_OPENMODE_RESET_IF_EXIST: u32 = 2;
pub const MF_OPENMODE_APPEND_IF_EXIST: u32 = 3;
pub const MF_OPENMODE_DELETE_IF_EXIST: u32 = 4;

// ---- Win64 ABI Structures ----

/// `MFT_REGISTER_TYPE_INFO` (`mfobjects.h`, 32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MftRegisterTypeInfo {
    pub guid_major_type: Guid,
    pub guid_subtype: Guid,
}

const _: () = assert!(size_of::<MftRegisterTypeInfo>() == 32);

/// `MFT_INPUT_STREAM_INFO` (`mftransform.h`, 24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MftInputStreamInfo {
    pub hns_max_latency: i64,
    pub dw_flags: u32,
    pub cb_size: u32,
    pub cb_max_lookahead: u32,
    pub cb_alignment: u32,
}

const _: () = assert!(size_of::<MftInputStreamInfo>() == 24);

/// `MFT_OUTPUT_STREAM_INFO` (`mftransform.h`, 12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MftOutputStreamInfo {
    pub dw_flags: u32,
    pub cb_size: u32,
    pub cb_alignment: u32,
}

const _: () = assert!(size_of::<MftOutputStreamInfo>() == 12);

/// `MFT_OUTPUT_DATA_BUFFER` (`mftransform.h`, 32 bytes on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MftOutputDataBuffer {
    pub dw_stream_id: u32,
    pub p_sample: *mut MfComObject,
    pub dw_status: u32,
    pub p_events: *mut c_void,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<MftOutputDataBuffer>() == 32);

/// `MF_SINK_WRITER_STATISTICS` (`mfreadwrite.h`, 112 bytes on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MfSinkWriterStatistics {
    pub cb: u32,
    pub ll_last_timestamp_received: i64,
    pub ll_last_timestamp_encoded: i64,
    pub ll_last_timestamp_processed: i64,
    pub ll_last_stream_tick_received: i64,
    pub qw_byte_count_queued: u64,
    pub qw_num_samples_received: u64,
    pub qw_num_samples_encoded: u64,
    pub qw_num_samples_processed: u64,
    pub qw_num_stream_ticks_received: u64,
    pub dw_byte_count_queued: u32,
    pub qw_byte_count_processed: u64,
    pub dw_num_outstanding_sink_sample_requests: u32,
    pub dw_average_sample_rate_received: u32,
    pub dw_average_sample_rate_encoded: u32,
    pub dw_average_sample_rate_processed: u32,
}

const _: () = assert!(size_of::<MfSinkWriterStatistics>() == 112);

// ---- Calling Convention Macros ----

macro_rules! mft_com_fn {
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty => $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret {
            // SAFETY: Dispatches validated Win64 COM arguments into internal handler.
            unsafe { $body($($arg),*) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) -> $ret {
            // SAFETY: Dispatches validated system ABI COM arguments into internal handler.
            unsafe { $body($($arg),*) }
        }
    };
}

macro_rules! mft_pub_abi_fn {
    ($(#[$meta:meta])* $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- PCM Format Description & Pure-Rust Converter / Resampler ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PcmSampleEncoding {
    U8,
    I16,
    I24,
    I32,
    F32,
}

impl PcmSampleEncoding {
    const fn bytes_per_sample(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::I16 => 2,
            Self::I24 => 3,
            Self::I32 | Self::F32 => 4,
        }
    }

    const fn bits_per_sample(self) -> u16 {
        match self {
            Self::U8 => 8,
            Self::I16 => 16,
            Self::I24 => 24,
            Self::I32 | Self::F32 => 32,
        }
    }

    const fn subtype(self) -> Guid {
        match self {
            Self::F32 => MF_AUDIO_FORMAT_FLOAT,
            Self::U8 | Self::I16 | Self::I24 | Self::I32 => MF_AUDIO_FORMAT_PCM,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PcmAudioFormat {
    encoding: PcmSampleEncoding,
    channels: u16,
    sample_rate: u32,
}

impl PcmAudioFormat {
    const fn block_align(self) -> usize {
        self.channels as usize * self.encoding.bytes_per_sample()
    }

    const fn avg_bytes_per_sec(self) -> u32 {
        self.sample_rate.saturating_mul(self.block_align() as u32)
    }

    fn channel_mask(self) -> u32 {
        match self.channels {
            1 => 0x4,
            2 => 0x3,
            4 => 0x33,
            6 => 0x3F,
            8 => 0x63F,
            _ => 0,
        }
    }

    fn from_media_type(store: &MfAttributesStore) -> Result<Self, i32> {
        let major = store
            .get_guid(MF_MT_MAJOR_TYPE)
            .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
        if major != MF_MEDIA_TYPE_AUDIO {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        let subtype = store
            .get_guid(MF_MT_SUBTYPE)
            .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
        if is_compressed_audio_subtype(subtype) {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }
        let bps = store
            .get_u32(MF_MT_AUDIO_BITS_PER_SAMPLE)
            .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
        let encoding = if subtype == MF_AUDIO_FORMAT_PCM {
            match bps {
                8 => PcmSampleEncoding::U8,
                16 => PcmSampleEncoding::I16,
                24 => PcmSampleEncoding::I24,
                32 => PcmSampleEncoding::I32,
                _ => return Err(MF_E_INVALIDMEDIATYPE),
            }
        } else if subtype == MF_AUDIO_FORMAT_FLOAT {
            if bps != 32 {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
            PcmSampleEncoding::F32
        } else {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        };
        let channels_u32 = store
            .get_u32(MF_MT_AUDIO_NUM_CHANNELS)
            .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
        let channels = u16::try_from(channels_u32).map_err(|_| MF_E_INVALIDMEDIATYPE)?;
        if channels == 0 || channels > 8 {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        let sample_rate = store
            .get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND)
            .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
        if sample_rate == 0 || sample_rate > 384_000 {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        let fmt = Self {
            encoding,
            channels,
            sample_rate,
        };
        if let Ok(align) = store.get_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT) {
            if align != 0 && align as usize != fmt.block_align() {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        Ok(fmt)
    }

    fn populate_media_type(self, store: &MfAttributesStore) -> i32 {
        let block_align = self.block_align() as u32;
        for hr in [
            store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
            store.set_guid(MF_MT_SUBTYPE, self.encoding.subtype()),
            store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(self.channels)),
            store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, self.sample_rate),
            store.set_u32(
                MF_MT_AUDIO_BITS_PER_SAMPLE,
                u32::from(self.encoding.bits_per_sample()),
            ),
            store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, block_align),
            store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, self.avg_bytes_per_sec()),
            store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
            store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 1),
            store.set_u32(MF_MT_COMPRESSED, 0),
            store.set_u32(MF_MT_SAMPLE_SIZE, block_align),
        ] {
            if hr != S_OK {
                return hr;
            }
        }
        let mask = self.channel_mask();
        if mask != 0 {
            let hr = store.set_u32(MF_MT_AUDIO_CHANNEL_MASK, mask);
            if hr != S_OK {
                return hr;
            }
        }
        S_OK
    }
}

fn is_compressed_audio_subtype(subtype: Guid) -> bool {
    subtype == MF_AUDIO_FORMAT_AAC
        || subtype == MF_AUDIO_FORMAT_OPUS
        || subtype == MF_AUDIO_FORMAT_VORBIS
        || subtype == MF_AUDIO_FORMAT_FLAC
}

fn is_compressed_video_subtype(subtype: Guid) -> bool {
    subtype == MF_VIDEO_FORMAT_H264
        || subtype == MF_VIDEO_FORMAT_HEVC
        || subtype == MF_VIDEO_FORMAT_AV01
        || subtype == MF_VIDEO_FORMAT_VP90
        || subtype == MF_VIDEO_FORMAT_VP80
        || subtype == MF_VIDEO_FORMAT_THEORA
}

fn decode_pcm_to_f32(src: &[u8], encoding: PcmSampleEncoding) -> Result<Vec<f32>, i32> {
    let bps = encoding.bytes_per_sample();
    if src.len() % bps != 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let count = src.len() / bps;
    let mut out = Vec::with_capacity(count);
    match encoding {
        PcmSampleEncoding::U8 => {
            for &b in src {
                out.push((f32::from(b) - 128.0) / 128.0);
            }
        }
        PcmSampleEncoding::I16 => {
            for c in src.chunks_exact(2) {
                let v = i16::from_le_bytes([c[0], c[1]]);
                out.push(f32::from(v) / 32768.0);
            }
        }
        PcmSampleEncoding::I24 => {
            for c in src.chunks_exact(3) {
                let sign_ext = if (c[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                let v = i32::from_le_bytes([c[0], c[1], c[2], sign_ext]);
                out.push((f64::from(v) / 8_388_608.0) as f32);
            }
        }
        PcmSampleEncoding::I32 => {
            for c in src.chunks_exact(4) {
                let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.push((f64::from(v) / 2_147_483_648.0) as f32);
            }
        }
        PcmSampleEncoding::F32 => {
            for c in src.chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.push(if v.is_finite() { v } else { 0.0 });
            }
        }
    }
    Ok(out)
}

fn encode_f32_to_pcm(samples: &[f32], encoding: PcmSampleEncoding) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * encoding.bytes_per_sample());
    match encoding {
        PcmSampleEncoding::U8 => {
            for &s in samples {
                let clamped = s.clamp(-1.0, 1.0);
                let q = (clamped * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8;
                out.push(q);
            }
        }
        PcmSampleEncoding::I16 => {
            for &s in samples {
                let clamped = s.clamp(-1.0, 1.0);
                let q = (f64::from(clamped) * 32768.0)
                    .round()
                    .clamp(-32768.0, 32767.0) as i16;
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
        PcmSampleEncoding::I24 => {
            for &s in samples {
                let clamped = s.clamp(-1.0, 1.0);
                let q = (f64::from(clamped) * 8_388_608.0)
                    .round()
                    .clamp(-8_388_608.0, 8_388_607.0) as i32;
                let le = q.to_le_bytes();
                out.extend_from_slice(&le[..3]);
            }
        }
        PcmSampleEncoding::I32 => {
            for &s in samples {
                let clamped = s.clamp(-1.0, 1.0);
                let q = (f64::from(clamped) * 2_147_483_648.0)
                    .round()
                    .clamp(-2_147_483_648.0, 2_147_483_647.0) as i32;
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
        PcmSampleEncoding::F32 => {
            for &s in samples {
                let clean = if s.is_finite() { s } else { 0.0 };
                out.extend_from_slice(&clean.to_le_bytes());
            }
        }
    }
    out
}

fn remix_channels_f32(samples: &[f32], in_ch: usize, out_ch: usize) -> Vec<f32> {
    if in_ch == out_ch {
        return samples.to_vec();
    }
    let frames = samples.len() / in_ch;
    let mut out = Vec::with_capacity(frames * out_ch);
    for f in 0..frames {
        let frame = &samples[f * in_ch..(f + 1) * in_ch];
        if in_ch == 1 && out_ch == 2 {
            out.push(frame[0]);
            out.push(frame[0]);
        } else if out_ch == 1 {
            let sum: f32 = frame.iter().copied().sum();
            out.push(sum / (in_ch as f32));
        } else if in_ch == 1 {
            for _ in 0..out_ch {
                out.push(frame[0]);
            }
        } else {
            for ch in 0..out_ch {
                out.push(frame.get(ch).copied().unwrap_or(0.0));
            }
        }
    }
    out
}

fn resample_linear_f32(samples: &[f32], channels: usize, in_rate: u32, out_rate: u32) -> Vec<f32> {
    if in_rate == out_rate || samples.is_empty() {
        return samples.to_vec();
    }
    let in_frames = samples.len() / channels;
    if in_frames == 0 {
        return Vec::new();
    }
    let out_frames =
        ((in_frames as u128 * u128::from(out_rate)) / u128::from(in_rate)).max(1) as usize;
    let mut out = Vec::with_capacity(out_frames * channels);
    for o in 0..out_frames {
        let pos = (o as f64) * (f64::from(in_rate) / f64::from(out_rate));
        let idx0 = (pos.floor() as usize).min(in_frames - 1);
        let idx1 = (idx0 + 1).min(in_frames - 1);
        let frac = (pos - (idx0 as f64)) as f32;
        for ch in 0..channels {
            let s0 = samples[idx0 * channels + ch];
            let s1 = samples[idx1 * channels + ch];
            out.push(s0 + (s1 - s0) * frac);
        }
    }
    out
}

fn convert_pcm_bytes(
    src: &[u8],
    src_fmt: PcmAudioFormat,
    dst_fmt: PcmAudioFormat,
) -> Result<Vec<u8>, i32> {
    if src.len() % src_fmt.block_align() != 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    if src_fmt == dst_fmt {
        return Ok(src.to_vec());
    }
    let f32_in = decode_pcm_to_f32(src, src_fmt.encoding)?;
    let remixed = remix_channels_f32(
        &f32_in,
        src_fmt.channels as usize,
        dst_fmt.channels as usize,
    );
    let resampled = resample_linear_f32(
        &remixed,
        dst_fmt.channels as usize,
        src_fmt.sample_rate,
        dst_fmt.sample_rate,
    );
    Ok(encode_f32_to_pcm(&resampled, dst_fmt.encoding))
}

// ---- MFT Registry & `IMFActivate` State ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinMftKind {
    PcmConverter,
    FlacDecoder,
    Mp3Decoder,
    VorbisDecoder,
    OpusDecoder,
    AacDecoder,
    H264Decoder,
    HevcDecoder,
    Av1Decoder,
}

#[derive(Debug, Clone)]
struct RegisteredMftEntry {
    kind: BuiltinMftKind,
    clsid: Guid,
    category: Guid,
    flags: u32,
    friendly_name: &'static str,
    input_types: &'static [MftRegisterTypeInfo],
    output_types: &'static [MftRegisterTypeInfo],
}

const PCM_MFT_TYPES: &[MftRegisterTypeInfo] = &[
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_AUDIO,
        guid_subtype: MF_AUDIO_FORMAT_PCM,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_AUDIO,
        guid_subtype: MF_AUDIO_FORMAT_FLOAT,
    },
];

const FLAC_DEC_INPUT_TYPES: &[MftRegisterTypeInfo] = &[MftRegisterTypeInfo {
    guid_major_type: MF_MEDIA_TYPE_AUDIO,
    guid_subtype: MF_AUDIO_FORMAT_FLAC,
}];

const MP3_DEC_INPUT_TYPES: &[MftRegisterTypeInfo] = &[MftRegisterTypeInfo {
    guid_major_type: MF_MEDIA_TYPE_AUDIO,
    guid_subtype: MF_AUDIO_FORMAT_MP3,
}];

const VORBIS_DEC_INPUT_TYPES: &[MftRegisterTypeInfo] = &[MftRegisterTypeInfo {
    guid_major_type: MF_MEDIA_TYPE_AUDIO,
    guid_subtype: MF_AUDIO_FORMAT_VORBIS,
}];

const OPUS_DEC_INPUT_TYPES: &[MftRegisterTypeInfo] = &[MftRegisterTypeInfo {
    guid_major_type: MF_MEDIA_TYPE_AUDIO,
    guid_subtype: MF_AUDIO_FORMAT_OPUS,
}];

const AAC_DEC_INPUT_TYPES: &[MftRegisterTypeInfo] = &[
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_AUDIO,
        guid_subtype: MF_AUDIO_FORMAT_AAC,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_AUDIO,
        guid_subtype: MF_AUDIO_FORMAT_RAW_AAC1,
    },
];

const H264_DEC_INPUT_TYPES: &[MftRegisterTypeInfo] = &[MftRegisterTypeInfo {
    guid_major_type: MF_MEDIA_TYPE_VIDEO,
    guid_subtype: MF_VIDEO_FORMAT_H264,
}];

const HEVC_DEC_INPUT_TYPES: &[MftRegisterTypeInfo] = &[
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_HEVC,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_HVC1,
    },
];

const AV1_DEC_INPUT_TYPES: &[MftRegisterTypeInfo] = &[MftRegisterTypeInfo {
    guid_major_type: MF_MEDIA_TYPE_VIDEO,
    guid_subtype: MF_VIDEO_FORMAT_AV01,
}];

const H264_DEC_OUTPUT_TYPES: &[MftRegisterTypeInfo] = &[
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_NV12,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_I420,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_RGB32,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_ARGB32,
    },
];

const BUILTIN_MFTS: &[RegisteredMftEntry] = &[
    RegisteredMftEntry {
        kind: BuiltinMftKind::PcmConverter,
        clsid: CLSID_AL_PCM_CONVERTER_MFT,
        category: MFT_CATEGORY_AUDIO_EFFECT,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer PCM Audio Converter/Resampler MFT",
        input_types: PCM_MFT_TYPES,
        output_types: PCM_MFT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::FlacDecoder,
        clsid: CLSID_AL_FLAC_DECODER_MFT,
        category: MFT_CATEGORY_AUDIO_DECODER,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer FLAC Audio Decoder MFT",
        input_types: FLAC_DEC_INPUT_TYPES,
        output_types: PCM_MFT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::Mp3Decoder,
        clsid: CLSID_AL_MP3_DECODER_MFT,
        category: MFT_CATEGORY_AUDIO_DECODER,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer MP3 Audio Decoder MFT",
        input_types: MP3_DEC_INPUT_TYPES,
        output_types: PCM_MFT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::VorbisDecoder,
        clsid: CLSID_AL_VORBIS_DECODER_MFT,
        category: MFT_CATEGORY_AUDIO_DECODER,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer Vorbis Audio Decoder MFT",
        input_types: VORBIS_DEC_INPUT_TYPES,
        output_types: PCM_MFT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::OpusDecoder,
        clsid: CLSID_AL_OPUS_DECODER_MFT,
        category: MFT_CATEGORY_AUDIO_DECODER,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer Opus Audio Decoder MFT",
        input_types: OPUS_DEC_INPUT_TYPES,
        output_types: PCM_MFT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::AacDecoder,
        clsid: CLSID_AL_AAC_DECODER_MFT,
        category: MFT_CATEGORY_AUDIO_DECODER,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer AAC-LC Audio Decoder MFT",
        input_types: AAC_DEC_INPUT_TYPES,
        output_types: PCM_MFT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::H264Decoder,
        clsid: CLSID_AL_H264_DECODER_MFT,
        category: MFT_CATEGORY_VIDEO_DECODER,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer H.264 Baseline Video Decoder MFT",
        input_types: H264_DEC_INPUT_TYPES,
        output_types: H264_DEC_OUTPUT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::HevcDecoder,
        clsid: CLSID_AL_HEVC_DECODER_MFT,
        category: MFT_CATEGORY_VIDEO_DECODER,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer HEVC Main Profile Video Decoder MFT",
        input_types: HEVC_DEC_INPUT_TYPES,
        output_types: H264_DEC_OUTPUT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::Av1Decoder,
        clsid: CLSID_AL_AV1_DECODER_MFT,
        category: MFT_CATEGORY_VIDEO_DECODER,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer AV1 Main Profile Video Decoder MFT",
        input_types: AV1_DEC_INPUT_TYPES,
        output_types: H264_DEC_OUTPUT_TYPES,
    },
];

fn matches_type_filter(
    supported: &[MftRegisterTypeInfo],
    filter: Option<&MftRegisterTypeInfo>,
) -> bool {
    let Some(req) = filter else {
        return true;
    };
    supported.iter().any(|t| {
        (req.guid_major_type == ZERO_GUID || t.guid_major_type == req.guid_major_type)
            && (req.guid_subtype == ZERO_GUID || t.guid_subtype == req.guid_subtype)
    })
}

fn serialize_type_info_blob(types: &[MftRegisterTypeInfo]) -> Vec<u8> {
    let mut out = Vec::with_capacity(types.len() * 32);
    for t in types {
        for g in [t.guid_major_type, t.guid_subtype] {
            out.extend_from_slice(&g.data1.to_le_bytes());
            out.extend_from_slice(&g.data2.to_le_bytes());
            out.extend_from_slice(&g.data3.to_le_bytes());
            out.extend_from_slice(&g.data4);
        }
    }
    out
}

fn matching_builtin_mfts(
    category: Guid,
    flags: u32,
    input_filter: Option<&MftRegisterTypeInfo>,
    output_filter: Option<&MftRegisterTypeInfo>,
) -> Vec<&'static RegisteredMftEntry> {
    let effective_flags = if flags == 0 { MFT_ENUM_FLAG_ALL } else { flags };
    BUILTIN_MFTS
        .iter()
        .filter(|entry| category == ZERO_GUID || entry.category == category)
        .filter(|entry| (entry.flags & effective_flags) != 0)
        .filter(|entry| matches_type_filter(entry.input_types, input_filter))
        .filter(|entry| matches_type_filter(entry.output_types, output_filter))
        .collect()
}

/// Thread-safe `IMFActivate` state backing `MFTEnumEx`.
#[derive(Debug)]
pub struct MfActivateState {
    kind: BuiltinMftKind,
    attrs: Arc<MfAttributesStore>,
    activated: Mutex<Option<ComUnknownRef>>,
    tracker: Option<Arc<MfComTracker>>,
}

impl MfActivateState {
    fn new(entry: &RegisteredMftEntry, tracker: Option<Arc<MfComTracker>>) -> Self {
        let attrs = Arc::new(MfAttributesStore::new());
        let _ = attrs.set_str(MFT_FRIENDLY_NAME_ATTRIBUTE, entry.friendly_name);
        let _ = attrs.set_guid(MFT_TRANSFORM_CLSID_ATTRIBUTE, entry.clsid);
        let _ = attrs.set_guid(MF_TRANSFORM_CATEGORY_ATTRIBUTE, entry.category);
        let _ = attrs.set_u32(MF_TRANSFORM_FLAGS_ATTRIBUTE, entry.flags);
        let _ = attrs.set_blob(
            MFT_INPUT_TYPES_ATTRIBUTES,
            &serialize_type_info_blob(entry.input_types),
        );
        let _ = attrs.set_blob(
            MFT_OUTPUT_TYPES_ATTRIBUTES,
            &serialize_type_info_blob(entry.output_types),
        );
        Self {
            kind: entry.kind,
            attrs,
            activated: Mutex::new(None),
            tracker,
        }
    }

    pub(crate) fn attributes(&self) -> &Arc<MfAttributesStore> {
        &self.attrs
    }

    pub(crate) fn clear_all_forced(&self) {
        self.attrs.delete_all_forced();
        let old = self
            .activated
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        drop(old);
    }
}

// ---- `IMFTransform` State (PCM Converter + FLAC Decoder) ----

#[derive(Debug, Clone)]
struct FlacMftInputFormat {
    stream_info: Option<FlacStreamInfo>,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
}

#[derive(Debug, Clone, Copy)]
struct Mp3MftInputFormat {
    channels: u16,
    sample_rate: u32,
}

#[derive(Debug, Clone)]
struct VorbisMftInputFormat {
    channels: u16,
    sample_rate: u32,
    user_data: Option<Vec<u8>>,
}

#[derive(Debug, Default)]
struct VorbisMftState {
    pending_headers: Vec<Vec<u8>>,
    decoder: Option<VorbisDecoder>,
}

#[derive(Debug)]
struct QueuedMftSample {
    bytes: Vec<u8>,
    timestamp_100ns: i64,
    duration_100ns: i64,
}

#[derive(Debug, Clone)]
struct AacMftInputFormat {
    subtype: Guid,
    channels: u16,
    sample_rate: u32,
    config: Option<AudioSpecificConfig>,
    user_data: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
struct H264MftInputFormat {
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    avcc: Option<AvccConfig>,
    user_data: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
struct HevcMftInputFormat {
    subtype: Guid,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    hvcc: Option<HvccConfig>,
    user_data: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
struct Av1MftInputFormat {
    subtype: Guid,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    av1c: Option<Av1Av1CConfig>,
    user_data: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
struct OpusMftInputFormat {
    channels: u16,
    pre_skip: u16,
    user_data: Option<Vec<u8>>,
}

#[derive(Debug)]
struct TransformInner {
    pcm_in: Option<PcmAudioFormat>,
    pcm_out: Option<PcmAudioFormat>,
    flac_in: Option<FlacMftInputFormat>,
    flac_out: Option<PcmAudioFormat>,
    mp3_in: Option<Mp3MftInputFormat>,
    mp3_out: Option<PcmAudioFormat>,
    mp3_decoder: Mp3Decoder,
    vorbis_in: Option<VorbisMftInputFormat>,
    vorbis_out: Option<PcmAudioFormat>,
    vorbis_state: VorbisMftState,
    opus_in: Option<OpusMftInputFormat>,
    opus_out: Option<PcmAudioFormat>,
    opus_decoder: Option<crate::mfplat_com::mfplat_opus::OpusDecoder>,
    opus_pre_skip_rem: usize,
    aac_in: Option<AacMftInputFormat>,
    aac_out: Option<PcmAudioFormat>,
    aac_decoder: Option<AacDecoder>,
    h264_in: Option<H264MftInputFormat>,
    h264_out: Option<H264OutputFormat>,
    h264_decoder: Option<H264Decoder>,
    hevc_in: Option<HevcMftInputFormat>,
    hevc_out: Option<H264OutputFormat>,
    hevc_decoder: Option<HevcDecoder>,
    hevc_pending: VecDeque<(Vec<u8>, i64, i64)>,
    hevc_last_ts: i64,
    av1_in: Option<Av1MftInputFormat>,
    av1_out: Option<H264OutputFormat>,
    av1_decoder: Option<Av1Decoder>,
    av1_pending: VecDeque<(Vec<u8>, i64, i64)>,
    av1_last_ts: i64,
    queued: Option<QueuedMftSample>,
}

/// Thread-safe `IMFTransform` state supporting built-in PCM format conversion /
/// resampling, native FLAC decoding, native MP3 decoding, and native Vorbis decoding.
#[derive(Debug)]
pub struct MfTransformState {
    kind: BuiltinMftKind,
    attrs: Arc<MfAttributesStore>,
    in_attrs: Arc<MfAttributesStore>,
    out_attrs: Arc<MfAttributesStore>,
    inner: Mutex<TransformInner>,
    tracker: Option<Arc<MfComTracker>>,
}

impl MfTransformState {
    fn new(kind: BuiltinMftKind, tracker: Option<Arc<MfComTracker>>) -> Self {
        Self {
            kind,
            attrs: Arc::new(MfAttributesStore::new()),
            in_attrs: Arc::new(MfAttributesStore::new()),
            out_attrs: Arc::new(MfAttributesStore::new()),
            inner: Mutex::new(TransformInner {
                pcm_in: None,
                pcm_out: None,
                flac_in: None,
                flac_out: None,
                mp3_in: None,
                mp3_out: None,
                mp3_decoder: Mp3Decoder::new(),
                vorbis_in: None,
                vorbis_out: None,
                vorbis_state: VorbisMftState::default(),
                opus_in: None,
                opus_out: None,
                opus_decoder: None,
                opus_pre_skip_rem: 0,
                aac_in: None,
                aac_out: None,
                aac_decoder: None,
                h264_in: None,
                h264_out: None,
                h264_decoder: None,
                hevc_in: None,
                hevc_out: None,
                hevc_decoder: None,
                hevc_pending: VecDeque::new(),
                hevc_last_ts: 0,
                av1_in: None,
                av1_out: None,
                av1_decoder: None,
                av1_pending: VecDeque::new(),
                av1_last_ts: 0,
                queued: None,
            }),
            tracker,
        }
    }

    pub(crate) fn clear_all_forced(&self) {
        self.attrs.delete_all_forced();
        self.in_attrs.delete_all_forced();
        self.out_attrs.delete_all_forced();
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.queued = None;
        guard.mp3_decoder.reset();
        guard.vorbis_state.pending_headers.clear();
        if let Some(dec) = &mut guard.vorbis_state.decoder {
            dec.reset();
        }
        if let Some(dec) = &mut guard.opus_decoder {
            dec.reset();
            guard.opus_pre_skip_rem = usize::from(dec.pre_skip);
        }
        if let Some(dec) = &mut guard.aac_decoder {
            dec.reset();
        }
        if let Some(dec) = &mut guard.h264_decoder {
            dec.reset();
        }
        if let Some(dec) = &mut guard.hevc_decoder {
            dec.reset();
        }
        guard.hevc_pending.clear();
        guard.hevc_last_ts = 0;
        if let Some(dec) = &mut guard.av1_decoder {
            dec.reset();
        }
        guard.av1_pending.clear();
        guard.av1_last_ts = 0;
    }
}

fn parse_h264_input_media_type(
    store: &MfAttributesStore,
) -> Result<(H264MftInputFormat, Option<H264Decoder>), i32> {
    if store.get_guid(MF_MT_MAJOR_TYPE)? != MF_MEDIA_TYPE_VIDEO {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    if store.get_guid(MF_MT_SUBTYPE)? != MF_VIDEO_FORMAT_H264 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let (mut width, mut height) = match store.get_u64(MF_MT_FRAME_SIZE) {
        Ok(sz) => ((sz >> 32) as u32, (sz & 0xFFFF_FFFF) as u32),
        Err(_) => (0, 0),
    };
    let (mut fps_num, mut fps_den) = match store.get_u64(MF_MT_FRAME_RATE) {
        Ok(fr) => ((fr >> 32) as u32, (fr & 0xFFFF_FFFF) as u32),
        Err(_) => (30, 1),
    };
    if fps_num == 0 {
        fps_num = 30;
    }
    if fps_den == 0 {
        fps_den = 1;
    }
    let user_data = store.get_blob(MF_MT_USER_DATA).ok();
    let (avcc, dec) = if let Some(ref ud) = user_data {
        if ud.first() == Some(&1) && ud.len() >= 7 {
            let cfg = AvccConfig::parse(ud)?;
            let d = H264Decoder::new_from_avcc(&cfg)?;
            if let Some(sps) = d.sps(0) {
                if width == 0 {
                    width = sps.display_width;
                }
                if height == 0 {
                    height = sps.display_height;
                }
                if sps.fps_num > 0 && sps.fps_den > 0 {
                    fps_num = sps.fps_num;
                    fps_den = sps.fps_den;
                }
            }
            (Some(cfg), Some(d))
        } else {
            (None, Some(H264Decoder::new()))
        }
    } else {
        (None, Some(H264Decoder::new()))
    };
    Ok((
        H264MftInputFormat {
            width,
            height,
            fps_num,
            fps_den,
            avcc,
            user_data,
        },
        dec,
    ))
}

fn decode_h264_mft_packet(
    bytes: &[u8],
    dec_opt: &mut Option<H264Decoder>,
    in_fmt: &H264MftInputFormat,
    out_fmt: H264OutputFormat,
) -> Result<(Vec<u8>, i64), i32> {
    if dec_opt.is_none() {
        *dec_opt = Some(if let Some(cfg) = &in_fmt.avcc {
            H264Decoder::new_from_avcc(cfg)?
        } else {
            H264Decoder::new()
        });
    }
    let dec = dec_opt.as_mut().expect("initialized above");
    let frame = if let Some(cfg) = &in_fmt.avcc {
        dec.decode_avcc_au(bytes, cfg.nal_length_size)?
    } else {
        dec.decode_annex_b_au(bytes)?
    }
    .ok_or(MF_E_TOPO_CODEC_NOT_FOUND)?;
    let out = frame.encode_as(out_fmt)?;
    let dur = ((u128::from(in_fmt.fps_den.max(1)) * 10_000_000u128)
        / u128::from(in_fmt.fps_num.max(1))) as i64;
    Ok((out, dur))
}

fn parse_hevc_input_media_type(
    store: &MfAttributesStore,
) -> Result<(HevcMftInputFormat, Option<HevcDecoder>), i32> {
    if store.get_guid(MF_MT_MAJOR_TYPE)? != MF_MEDIA_TYPE_VIDEO {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let subtype = store.get_guid(MF_MT_SUBTYPE)?;
    if subtype != MF_VIDEO_FORMAT_HEVC && subtype != MF_VIDEO_FORMAT_HVC1 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let (mut width, mut height) = match store.get_u64(MF_MT_FRAME_SIZE) {
        Ok(sz) => ((sz >> 32) as u32, (sz & 0xFFFF_FFFF) as u32),
        Err(_) => (0, 0),
    };
    let (mut fps_num, mut fps_den) = match store.get_u64(MF_MT_FRAME_RATE) {
        Ok(fr) => ((fr >> 32) as u32, (fr & 0xFFFF_FFFF) as u32),
        Err(_) => (30, 1),
    };
    if fps_num == 0 {
        fps_num = 30;
    }
    if fps_den == 0 {
        fps_den = 1;
    }
    let user_data = store.get_blob(MF_MT_USER_DATA).ok();
    let (hvcc, dec) = if let Some(ref ud) = user_data {
        if ud.first() == Some(&1) && ud.len() >= 23 {
            let cfg = HvccConfig::parse(ud)?;
            let mut d = HevcDecoder::new();
            d.configure_hvcc(&cfg)?;
            if let Some(sps) = d.first_sps() {
                let (cw, ch) = sps.cropped_dimensions();
                if width == 0 {
                    width = cw;
                }
                if height == 0 {
                    height = ch;
                }
            }
            (Some(cfg), Some(d))
        } else {
            (None, Some(HevcDecoder::new()))
        }
    } else {
        (None, Some(HevcDecoder::new()))
    };
    Ok((
        HevcMftInputFormat {
            subtype,
            width,
            height,
            fps_num,
            fps_den,
            hvcc,
            user_data,
        },
        dec,
    ))
}

fn hevc_default_dur(in_fmt: &HevcMftInputFormat) -> i64 {
    ((u128::from(in_fmt.fps_den.max(1)) * 10_000_000u128) / u128::from(in_fmt.fps_num.max(1)))
        as i64
}

fn decode_hevc_mft_packet(
    bytes: &[u8],
    dec_opt: &mut Option<HevcDecoder>,
    in_fmt: &HevcMftInputFormat,
    out_fmt: H264OutputFormat,
    ts: i64,
    in_dur: i64,
) -> Result<Vec<(Vec<u8>, i64, i64)>, i32> {
    if dec_opt.is_none() {
        let mut d = HevcDecoder::new();
        if let Some(cfg) = &in_fmt.hvcc {
            d.configure_hvcc(cfg)?;
        }
        *dec_opt = Some(d);
    }
    let dec = dec_opt.as_mut().expect("initialized above");
    let frames = if in_fmt.hvcc.is_some() {
        dec.decode_mp4_sample(bytes)?
    } else {
        dec.decode_annex_b_au(bytes)?
    };
    let dur = if in_dur > 0 {
        in_dur
    } else {
        hevc_default_dur(in_fmt)
    };
    let mut out = Vec::with_capacity(frames.len());
    for (idx, frame) in frames.into_iter().enumerate() {
        let encoded = frame.encode_as(out_fmt)?;
        out.push((
            encoded,
            ts.saturating_add(dur.saturating_mul(idx as i64)),
            dur,
        ));
    }
    Ok(out)
}

fn parse_av1_input_media_type(
    store: &MfAttributesStore,
) -> Result<(Av1MftInputFormat, Option<Av1Decoder>), i32> {
    if store.get_guid(MF_MT_MAJOR_TYPE)? != MF_MEDIA_TYPE_VIDEO {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let subtype = store.get_guid(MF_MT_SUBTYPE)?;
    if subtype != MF_VIDEO_FORMAT_AV01 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let (mut width, mut height) = match store.get_u64(MF_MT_FRAME_SIZE) {
        Ok(sz) => ((sz >> 32) as u32, (sz & 0xFFFF_FFFF) as u32),
        Err(_) => (0, 0),
    };
    let (mut fps_num, mut fps_den) = match store.get_u64(MF_MT_FRAME_RATE) {
        Ok(fr) => ((fr >> 32) as u32, (fr & 0xFFFF_FFFF) as u32),
        Err(_) => (30, 1),
    };
    if fps_num == 0 {
        fps_num = 30;
    }
    if fps_den == 0 {
        fps_den = 1;
    }
    let user_data = store.get_blob(MF_MT_USER_DATA).ok();
    let (av1c, dec) = if let Some(ref ud) = user_data {
        if ud.len() >= 4 && (ud[0] & 0x80) != 0 && (ud[0] & 0x7F) == 1 {
            let cfg = mfplat_av1::parse_av1c_config(ud)?;
            let mut d = Av1Decoder::new();
            if !cfg.config_obus.is_empty() {
                d.set_config_obus(&cfg.config_obus)?;
            }
            if let Some(seq) = d.sequence_header() {
                if width == 0 {
                    width = seq.max_frame_width;
                }
                if height == 0 {
                    height = seq.max_frame_height;
                }
            }
            (Some(cfg), Some(d))
        } else {
            (None, Some(Av1Decoder::new()))
        }
    } else {
        (None, Some(Av1Decoder::new()))
    };
    Ok((
        Av1MftInputFormat {
            subtype,
            width,
            height,
            fps_num,
            fps_den,
            av1c,
            user_data,
        },
        dec,
    ))
}

fn av1_default_dur(in_fmt: &Av1MftInputFormat) -> i64 {
    ((u128::from(in_fmt.fps_den.max(1)) * 10_000_000u128) / u128::from(in_fmt.fps_num.max(1)))
        as i64
}

fn decode_av1_mft_packet(
    bytes: &[u8],
    dec_opt: &mut Option<Av1Decoder>,
    in_fmt: &Av1MftInputFormat,
    out_fmt: H264OutputFormat,
    ts: i64,
    in_dur: i64,
) -> Result<Vec<(Vec<u8>, i64, i64)>, i32> {
    if dec_opt.is_none() {
        let mut d = Av1Decoder::new();
        if let Some(cfg) = &in_fmt.av1c {
            if !cfg.config_obus.is_empty() {
                d.set_config_obus(&cfg.config_obus)?;
            }
        }
        *dec_opt = Some(d);
    }
    let dec = dec_opt.as_mut().expect("initialized above");
    let frames = dec.decode_temporal_unit(bytes)?;
    let dur = if in_dur > 0 {
        in_dur
    } else {
        av1_default_dur(in_fmt)
    };
    let mut out = Vec::with_capacity(frames.len());
    for (idx, frame) in frames.into_iter().enumerate() {
        let encoded = frame.encode_as(out_fmt)?;
        out.push((
            encoded,
            ts.saturating_add(dur.saturating_mul(idx as i64)),
            dur,
        ));
    }
    Ok(out)
}

fn parse_aac_input_media_type(
    store: &MfAttributesStore,
) -> Result<(AacMftInputFormat, Option<AacDecoder>), i32> {
    let major = store
        .get_guid(MF_MT_MAJOR_TYPE)
        .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
    if major != MF_MEDIA_TYPE_AUDIO {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let subtype = store
        .get_guid(MF_MT_SUBTYPE)
        .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
    if subtype != MF_AUDIO_FORMAT_AAC && subtype != MF_AUDIO_FORMAT_RAW_AAC1 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let mut parsed_cfg = None;
    let mut user_data = None;
    if let Ok(blob) = store.get_blob(MF_MT_USER_DATA) {
        if !blob.is_empty() {
            let (_payload_type, asc) = parse_aac_user_data(&blob)?;
            parsed_cfg = Some(asc);
            user_data = Some(blob);
        }
    }
    let channels = match store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
        Ok(c) => u16::try_from(c).map_err(|_| MF_E_INVALIDMEDIATYPE)?,
        Err(_) => parsed_cfg.as_ref().map_or(2, |c| c.channels),
    };
    let sample_rate = store
        .get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND)
        .ok()
        .or_else(|| parsed_cfg.as_ref().map(|c| c.sample_rate))
        .unwrap_or(48_000);
    if channels == 0 || channels > 6 || sample_rate == 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let config = match parsed_cfg {
        Some(c) => Some(c),
        None => AudioSpecificConfig::from_params(sample_rate, channels).ok(),
    };
    let dec = config.clone().map(AacDecoder::new);
    Ok((
        AacMftInputFormat {
            subtype,
            channels,
            sample_rate,
            config,
            user_data,
        },
        dec,
    ))
}

fn decode_aac_mft_packet(
    bytes: &[u8],
    dec_opt: &mut Option<AacDecoder>,
    in_fmt: &AacMftInputFormat,
    out_fmt: PcmAudioFormat,
) -> Result<(Vec<u8>, i64), i32> {
    if bytes.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut all_f64 = Vec::new();
    let mut active_rate = in_fmt.sample_rate;
    let mut active_ch = in_fmt.channels;

    // Handle ADTS-framed samples (one or more ADTS frames) or raw AAC raw_data_block.
    if bytes.len() >= 7 && bytes[0] == 0xFF && (bytes[1] & 0xF6) == 0xF0 {
        if let Ok(first_hdr) = AdtsFrameHeader::parse(bytes) {
            if first_hdr.frame_length <= bytes.len() {
                let mut pos = 0usize;
                while pos + 7 <= bytes.len() {
                    let hdr = AdtsFrameHeader::parse(&bytes[pos..])?;
                    let frame_end = pos.saturating_add(hdr.frame_length);
                    if frame_end > bytes.len() {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    let cfg = hdr.to_audio_specific_config()?;
                    active_rate = cfg.sample_rate;
                    active_ch = cfg.channels;
                    let need_reinit = dec_opt.as_ref().map_or(true, |d| {
                        d.config().sample_rate != cfg.sample_rate
                            || d.config().channels != cfg.channels
                    });
                    if need_reinit {
                        *dec_opt = Some(AacDecoder::new(cfg));
                    }
                    let dec = dec_opt.as_mut().expect("initialized");
                    let raw = &bytes[pos + hdr.header_bytes..frame_end];
                    let samples = dec.decode_raw_data_block_f64(raw)?;
                    all_f64.extend_from_slice(&samples);
                    pos = frame_end;
                }
            }
        }
    }

    if all_f64.is_empty() {
        if dec_opt.is_none() {
            let cfg = match &in_fmt.config {
                Some(c) => c.clone(),
                None => AudioSpecificConfig::from_params(in_fmt.sample_rate, in_fmt.channels)?,
            };
            *dec_opt = Some(AacDecoder::new(cfg));
        }
        let dec = dec_opt.as_mut().expect("initialized");
        active_rate = dec.config().sample_rate;
        active_ch = dec.config().channels;
        all_f64 = dec.decode_raw_data_block_f64(bytes)?;
    }

    let f32_bytes = encode_aac_pcm_f64(&all_f64, AacOutputFormat::Float32);
    let src_fmt = PcmAudioFormat {
        encoding: PcmSampleEncoding::F32,
        channels: active_ch,
        sample_rate: active_rate,
    };
    let converted = convert_pcm_bytes(&f32_bytes, src_fmt, out_fmt)?;
    let frames = all_f64.len() / usize::from(active_ch).max(1);
    let dur = ((frames as u128 * 10_000_000u128) / u128::from(out_fmt.sample_rate)) as i64;
    Ok((converted, dur))
}

fn parse_vorbis_input_media_type(
    store: &MfAttributesStore,
) -> Result<(VorbisMftInputFormat, Option<VorbisDecoder>), i32> {
    let major = store
        .get_guid(MF_MT_MAJOR_TYPE)
        .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
    if major != MF_MEDIA_TYPE_AUDIO {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let subtype = store
        .get_guid(MF_MT_SUBTYPE)
        .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
    if subtype != MF_AUDIO_FORMAT_VORBIS {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let mut parsed_headers = None;
    let mut user_data = None;
    if let Ok(blob) = store.get_blob(MF_MT_USER_DATA) {
        if !blob.is_empty() {
            let (id_pkt, cmt_pkt, setup_pkt) = unpack_vorbis_headers_blob(&blob)?;
            let hdrs = Arc::new(VorbisHeaders::parse(&id_pkt, &cmt_pkt, &setup_pkt)?);
            parsed_headers = Some(hdrs);
            user_data = Some(blob);
        }
    }
    let channels = match store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
        Ok(c) => u16::try_from(c).map_err(|_| MF_E_INVALIDMEDIATYPE)?,
        Err(_) => parsed_headers.as_ref().map_or(2, |h| h.id.channels),
    };
    let sample_rate = store
        .get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND)
        .ok()
        .or_else(|| parsed_headers.as_ref().map(|h| h.id.sample_rate))
        .unwrap_or(44_100);
    if channels == 0 || channels > 8 || sample_rate == 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let dec = parsed_headers.map(VorbisDecoder::new);
    Ok((
        VorbisMftInputFormat {
            channels,
            sample_rate,
            user_data,
        },
        dec,
    ))
}

fn decode_vorbis_mft_packet(
    bytes: &[u8],
    state: &mut VorbisMftState,
    in_fmt: &VorbisMftInputFormat,
    out_fmt: PcmAudioFormat,
) -> Result<(Vec<u8>, i64), i32> {
    if state.decoder.is_none()
        && (bytes.starts_with(b"\x01vorbis")
            || bytes.starts_with(b"\x03vorbis")
            || bytes.starts_with(b"\x05vorbis"))
    {
        state.pending_headers.push(bytes.to_vec());
        if state.pending_headers.len() == 3 {
            let hdrs = Arc::new(VorbisHeaders::parse(
                &state.pending_headers[0],
                &state.pending_headers[1],
                &state.pending_headers[2],
            )?);
            state.decoder = Some(VorbisDecoder::new(hdrs));
            state.pending_headers.clear();
        }
        return Err(MF_E_TRANSFORM_NEED_MORE_INPUT);
    }

    let dec = state
        .decoder
        .as_mut()
        .ok_or(MF_E_TRANSFORM_NEED_MORE_INPUT)?;
    let samples_f64 = dec.decode_packet_f64(bytes)?;
    if samples_f64.is_empty() {
        return Err(MF_E_TRANSFORM_NEED_MORE_INPUT);
    }
    let f32_bytes = encode_vorbis_pcm_f64(&samples_f64, VorbisOutputFormat::Float32);
    let src_fmt = PcmAudioFormat {
        encoding: PcmSampleEncoding::F32,
        channels: dec.headers().id.channels,
        sample_rate: dec.headers().id.sample_rate,
    };
    let converted = convert_pcm_bytes(&f32_bytes, src_fmt, out_fmt)?;
    let frames = samples_f64.len() / usize::from(in_fmt.channels).max(1);
    let dur = ((frames as u128 * 10_000_000u128) / u128::from(out_fmt.sample_rate)) as i64;
    Ok((converted, dur))
}

fn parse_mp3_input_media_type(store: &MfAttributesStore) -> Result<Mp3MftInputFormat, i32> {
    let major = store
        .get_guid(MF_MT_MAJOR_TYPE)
        .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
    if major != MF_MEDIA_TYPE_AUDIO {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let subtype = store
        .get_guid(MF_MT_SUBTYPE)
        .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
    if subtype != MF_AUDIO_FORMAT_MP3 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let channels = match store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
        Ok(c) => u16::try_from(c).map_err(|_| MF_E_INVALIDMEDIATYPE)?,
        Err(_) => 2,
    };
    let sample_rate = store
        .get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND)
        .unwrap_or(44_100);
    if !matches!(channels, 1 | 2) || sample_rate == 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    Ok(Mp3MftInputFormat {
        channels,
        sample_rate,
    })
}

fn decode_mp3_bytes_to_pcm(
    bytes: &[u8],
    dec: &mut Mp3Decoder,
    in_fmt: Mp3MftInputFormat,
    out_fmt: PcmAudioFormat,
) -> Result<(Vec<u8>, i64), i32> {
    let start = skip_id3v2_tags(bytes);
    let end = strip_id3v1_end(bytes, start);
    let mut pos = start;
    let mut all_f64: Vec<f64> = Vec::new();
    let mut total_dur = 0i64;
    let mut dec_ch = in_fmt.channels;
    let mut dec_rate = in_fmt.sample_rate;

    while pos.saturating_add(4) <= end {
        if bytes[pos] == 0xFF && (bytes[pos + 1] & 0xE0) == 0xE0 {
            if let Some(hdr) = Mp3FrameHeader::parse(&bytes[pos..end]) {
                let frame_end = pos.saturating_add(hdr.frame_bytes);
                if frame_end <= end {
                    let (_, samples) = dec.decode_frame_f64(&bytes[pos..frame_end])?;
                    dec_ch = hdr.channels;
                    dec_rate = hdr.sample_rate;
                    all_f64.extend_from_slice(&samples);
                    let dur = ((hdr.samples_per_frame as u128 * 10_000_000u128)
                        / u128::from(hdr.sample_rate)) as i64;
                    total_dur = total_dur.saturating_add(dur);
                    pos = frame_end;
                    continue;
                }
            }
        }
        pos += 1;
    }

    if all_f64.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let raw_i16 = encode_pcm_f64(&all_f64, Mp3OutputFormat::Pcm16);
    let src_fmt = PcmAudioFormat {
        encoding: PcmSampleEncoding::I16,
        channels: dec_ch,
        sample_rate: dec_rate,
    };
    let converted = convert_pcm_bytes(&raw_i16, src_fmt, out_fmt)?;
    Ok((converted, total_dur))
}

fn parse_flac_input_media_type(store: &MfAttributesStore) -> Result<FlacMftInputFormat, i32> {
    let major = store
        .get_guid(MF_MT_MAJOR_TYPE)
        .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
    if major != MF_MEDIA_TYPE_AUDIO {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let subtype = store
        .get_guid(MF_MT_SUBTYPE)
        .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
    if subtype != MF_AUDIO_FORMAT_FLAC {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let mut stream_info = None;
    if let Ok(blob) = store.get_blob(MF_MT_USER_DATA) {
        let si_slice = if blob.starts_with(b"fLaC") && blob.len() >= 42 {
            &blob[8..42]
        } else {
            blob.as_slice()
        };
        if si_slice.len() >= 34 {
            stream_info = Some(parse_flac_streaminfo(&si_slice[..34])?);
        }
    }
    let channels = match store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
        Ok(c) => u16::try_from(c).map_err(|_| MF_E_INVALIDMEDIATYPE)?,
        Err(_) => stream_info.map_or(2, |si| si.channels),
    };
    let sample_rate = store
        .get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND)
        .ok()
        .or_else(|| stream_info.map(|si| si.sample_rate))
        .unwrap_or(48_000);
    let bits_per_sample = match store.get_u32(MF_MT_AUDIO_BITS_PER_SAMPLE) {
        Ok(b) => u16::try_from(b).map_err(|_| MF_E_INVALIDMEDIATYPE)?,
        Err(_) => stream_info.map_or(16, |si| si.bits_per_sample),
    };
    if channels == 0 || channels > 8 || sample_rate == 0 || bits_per_sample == 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    Ok(FlacMftInputFormat {
        stream_info,
        channels,
        sample_rate,
        bits_per_sample,
    })
}

const STANDARD_PCM_PRESETS: &[PcmAudioFormat] = &[
    PcmAudioFormat {
        encoding: PcmSampleEncoding::F32,
        channels: 2,
        sample_rate: 48_000,
    },
    PcmAudioFormat {
        encoding: PcmSampleEncoding::I16,
        channels: 2,
        sample_rate: 48_000,
    },
    PcmAudioFormat {
        encoding: PcmSampleEncoding::I16,
        channels: 1,
        sample_rate: 48_000,
    },
    PcmAudioFormat {
        encoding: PcmSampleEncoding::I24,
        channels: 2,
        sample_rate: 48_000,
    },
    PcmAudioFormat {
        encoding: PcmSampleEncoding::I32,
        channels: 2,
        sample_rate: 48_000,
    },
    PcmAudioFormat {
        encoding: PcmSampleEncoding::U8,
        channels: 2,
        sample_rate: 48_000,
    },
    PcmAudioFormat {
        encoding: PcmSampleEncoding::F32,
        channels: 1,
        sample_rate: 48_000,
    },
];

fn decode_flac_bytes_to_pcm(
    bytes: &[u8],
    in_fmt: &FlacMftInputFormat,
    out_fmt: PcmAudioFormat,
) -> Result<(Vec<u8>, i64), i32> {
    if bytes.starts_with(b"fLaC") {
        let parsed = parse_flac(bytes)?;
        let src_fmt = PcmAudioFormat {
            encoding: PcmSampleEncoding::I32,
            channels: parsed.info.channels,
            sample_rate: parsed.info.sample_rate,
        };
        let src_bps = u32::from(parsed.info.bits_per_sample);
        let mut raw_i32_bytes = Vec::with_capacity(parsed.total_decoded_samples as usize * 4);
        for frame in &parsed.frames {
            for &s in &frame.interleaved_i32 {
                let v32 = if src_bps < 32 {
                    (i64::from(s) << (32 - src_bps)).clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                        as i32
                } else {
                    s
                };
                raw_i32_bytes.extend_from_slice(&v32.to_le_bytes());
            }
        }
        let converted = convert_pcm_bytes(&raw_i32_bytes, src_fmt, out_fmt)?;
        return Ok((converted, parsed.duration_100ns as i64));
    }

    let info = in_fmt.stream_info.unwrap_or(FlacStreamInfo {
        min_block_size: 16,
        max_block_size: 65535,
        min_frame_size: 0,
        max_frame_size: 0,
        sample_rate: in_fmt.sample_rate,
        channels: in_fmt.channels,
        bits_per_sample: in_fmt.bits_per_sample,
        total_samples: 0,
    });
    let mut pos = 0usize;
    let mut running_sample = 0u64;
    let mut raw_i32_bytes = Vec::new();
    let mut total_dur = 0i64;
    while pos < bytes.len() {
        let (frame, consumed) = decode_flac_frame(bytes, pos, &info, running_sample)?;
        running_sample = running_sample.saturating_add(frame.sample_count as u64);
        total_dur = total_dur.saturating_add(frame.duration_100ns);
        let src_bps = u32::from(info.bits_per_sample);
        for &s in &frame.interleaved_i32 {
            let v32 = if src_bps < 32 {
                (i64::from(s) << (32 - src_bps)).clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                    as i32
            } else {
                s
            };
            raw_i32_bytes.extend_from_slice(&v32.to_le_bytes());
        }
        pos += consumed;
    }
    let src_fmt = PcmAudioFormat {
        encoding: PcmSampleEncoding::I32,
        channels: info.channels,
        sample_rate: info.sample_rate,
    };
    let converted = convert_pcm_bytes(&raw_i32_bytes, src_fmt, out_fmt)?;
    Ok((converted, total_dur))
}

// ---- `IMFMediaSink` & `IMFSinkWriter` State ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SinkContainerKind {
    Auto,
    Wav,
    Y4m,
}

#[derive(Debug, Clone)]
enum SinkTarget {
    VfsFile(PathBuf),
    ByteStream(Arc<MfByteStreamState>),
    MemorySink(Arc<MfMediaSinkState>),
}

#[derive(Debug, Clone)]
enum SinkStreamConfig {
    Audio {
        target: PcmAudioFormat,
        input: Option<PcmAudioFormat>,
    },
    VideoI420 {
        width: u32,
        height: u32,
        fps_num: u32,
        fps_den: u32,
        frame_bytes: usize,
    },
}

/// Thread-safe `IMFMediaSink` state supporting uncompressed WAV and Y4M output.
#[derive(Debug)]
pub struct MfMediaSinkState {
    kind: SinkContainerKind,
    target_path: Option<PathBuf>,
    finalized_bytes: Mutex<Option<Vec<u8>>>,
    shutdown: Mutex<bool>,
}

impl MfMediaSinkState {
    /// Creates an in-memory `IMFMediaSink` (auto-detecting WAV or Y4M from `AddStream`).
    #[must_use]
    pub fn new_memory() -> Self {
        Self {
            kind: SinkContainerKind::Auto,
            target_path: None,
            finalized_bytes: Mutex::new(None),
            shutdown: Mutex::new(false),
        }
    }

    /// Snapshot of finalized container bytes written to this sink, if finalized.
    #[must_use]
    pub fn finalized_bytes(&self) -> Option<Vec<u8>> {
        self.finalized_bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn clear_all_forced(&self) {
        *self
            .shutdown
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
    }

    fn write_finalized(&self, bytes: Vec<u8>) -> i32 {
        if *self
            .shutdown
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return MF_E_SHUTDOWN;
        }
        if let Some(path) = &self.target_path {
            if std::fs::write(path, &bytes).is_err() {
                return E_FAIL;
            }
        }
        *self
            .finalized_bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(bytes);
        S_OK
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SinkWriterPhase {
    Configuring,
    Writing,
    Finalized,
}

#[derive(Debug)]
struct SinkWriterInner {
    container: SinkContainerKind,
    phase: SinkWriterPhase,
    stream: Option<SinkStreamConfig>,
    payload_bytes: Vec<u8>,
    frame_count: u64,
    stats: MfSinkWriterStatistics,
}

/// Thread-safe `IMFSinkWriter` state writing valid RIFF/WAVE (`.wav`) and `YUV4MPEG2` (`.y4m`).
#[derive(Debug)]
pub struct MfSinkWriterState {
    target: SinkTarget,
    media_sink_ref: Mutex<Option<ComUnknownRef>>,
    inner: Mutex<SinkWriterInner>,
}

impl MfSinkWriterState {
    fn new(
        container: SinkContainerKind,
        target: SinkTarget,
        media_sink_ref: Option<ComUnknownRef>,
    ) -> Self {
        Self {
            target,
            media_sink_ref: Mutex::new(media_sink_ref),
            inner: Mutex::new(SinkWriterInner {
                container,
                phase: SinkWriterPhase::Configuring,
                stream: None,
                payload_bytes: Vec::new(),
                frame_count: 0,
                stats: MfSinkWriterStatistics {
                    cb: size_of::<MfSinkWriterStatistics>() as u32,
                    ..Default::default()
                },
            }),
        }
    }

    pub(crate) fn clear_all_forced(&self) {
        let old = self
            .media_sink_ref
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        drop(old);
    }
}

fn build_wav_container(fmt: PcmAudioFormat, pcm_payload: &[u8]) -> Result<Vec<u8>, i32> {
    let data_len = u32::try_from(pcm_payload.len()).map_err(|_| E_OUTOFMEMORY)?;
    let riff_size = data_len.checked_add(36).ok_or(E_OUTOFMEMORY)?;
    let format_tag: u16 = match fmt.encoding {
        PcmSampleEncoding::F32 => 3,
        _ => 1,
    };
    let mut out = Vec::with_capacity(44 + pcm_payload.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&format_tag.to_le_bytes());
    out.extend_from_slice(&fmt.channels.to_le_bytes());
    out.extend_from_slice(&fmt.sample_rate.to_le_bytes());
    out.extend_from_slice(&fmt.avg_bytes_per_sec().to_le_bytes());
    out.extend_from_slice(&(fmt.block_align() as u16).to_le_bytes());
    out.extend_from_slice(&fmt.encoding.bits_per_sample().to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm_payload);
    Ok(out)
}

fn build_y4m_container(
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    frames_payload: &[u8],
) -> Result<Vec<u8>, i32> {
    let header = format!("YUV4MPEG2 W{width} H{height} F{fps_num}:{fps_den} Ip A1:1 C420jpeg\n");
    let total = header.len().saturating_add(frames_payload.len());
    if total > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(frames_payload);
    Ok(out)
}

fn parse_video_i420_type(store: &MfAttributesStore) -> Result<(u32, u32, u32, u32, usize), i32> {
    let major = store
        .get_guid(MF_MT_MAJOR_TYPE)
        .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
    if major != MF_MEDIA_TYPE_VIDEO {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let subtype = store
        .get_guid(MF_MT_SUBTYPE)
        .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
    if is_compressed_video_subtype(subtype) {
        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    }
    if subtype != MF_VIDEO_FORMAT_I420 {
        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    }
    if store.get_u32(MF_MT_COMPRESSED).ok() == Some(1) {
        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    }
    let frame_size = store
        .get_u64(MF_MT_FRAME_SIZE)
        .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
    let width = (frame_size >> 32) as u32;
    let height = (frame_size & 0xFFFF_FFFF) as u32;
    if width == 0 || height == 0 || (width & 1) != 0 || (height & 1) != 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let frame_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|y| y.checked_mul(3))
        .map(|v| v / 2)
        .ok_or(E_OUTOFMEMORY)?;
    if frame_bytes > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    let (fps_num, fps_den) = match store.get_u64(MF_MT_FRAME_RATE) {
        Ok(rate) => {
            let n = (rate >> 32) as u32;
            let d = (rate & 0xFFFF_FFFF) as u32;
            if n == 0 || d == 0 {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
            (n, d)
        }
        Err(_) => (30, 1),
    };
    Ok((width, height, fps_num, fps_den, frame_bytes))
}

unsafe fn extract_sample_bytes(sample_ptr: *mut MfComObject) -> Result<(Vec<u8>, i64, i64), i32> {
    let Some(obj) = (unsafe { valid_mf_obj(sample_ptr) }) else {
        return Err(E_INVALIDARG);
    };
    let Some(sample) = obj.as_sample() else {
        return Err(E_INVALIDARG);
    };
    let ts = sample.sample_time().unwrap_or(0);
    let dur = sample.sample_duration().unwrap_or(0);
    let bufs = sample.snapshot_buffers();
    if bufs.is_empty() {
        return Ok((Vec::new(), ts, dur));
    }
    let mut out = Vec::new();
    for buf_ref in &bufs {
        let Some(buf_obj) = (unsafe { valid_mf_obj(buf_ref.as_ptr().cast()) }) else {
            return Err(E_INVALIDARG);
        };
        let Some(buf) = buf_obj.as_media_buffer() else {
            return Err(E_NOINTERFACE);
        };
        let chunk = buf.read_bytes();
        if out.len().saturating_add(chunk.len()) > MF_MAX_BUFFER_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        out.extend_from_slice(&chunk);
    }
    Ok((out, ts, dur))
}

unsafe fn write_sample_bytes(sample_ptr: *mut MfComObject, bytes: &[u8], ts: i64, dur: i64) -> i32 {
    let Some(obj) = (unsafe { valid_mf_obj(sample_ptr) }) else {
        return E_INVALIDARG;
    };
    let Some(sample) = obj.as_sample() else {
        return E_INVALIDARG;
    };
    sample.set_sample_time(ts);
    if dur > 0 {
        sample.set_sample_duration(dur);
    }
    let bufs = sample.snapshot_buffers();
    if let Some(first) = bufs.first() {
        if let Some(buf_obj) = unsafe { valid_mf_obj(first.as_ptr().cast()) } {
            if let Some(buf) = buf_obj.as_media_buffer() {
                return buf.write_bytes(bytes);
            }
        }
    }
    E_INVALIDARG
}

// ---- COM `IUnknown` Dispatch Wrappers ----

mft_com_fn!(mft_qi(this: *mut MfComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => mft_qi_impl);
mft_com_fn!(mft_ar(this: *mut MfComObject) -> u32 => mft_ar_impl);
mft_com_fn!(mft_rl(this: *mut MfComObject) -> u32 => mft_rl_impl);

unsafe fn mft_qi_impl(this: *mut MfComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    unsafe { crate::mfplat_com::mf_qi_forward(this, riid, ppv) }
}
unsafe fn mft_ar_impl(this: *mut MfComObject) -> u32 {
    unsafe { crate::mfplat_com::mf_ar_forward(this) }
}
unsafe fn mft_rl_impl(this: *mut MfComObject) -> u32 {
    unsafe { crate::mfplat_com::mf_release_impl(this) }
}

// ---- `IMFActivate` Method Implementations (Slots 33..=35) ----

unsafe fn activate_of<'a>(this: *mut MfComObject) -> Result<&'a Arc<MfActivateState>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    match obj.payload() {
        MfComPayload::Activate(a) => Ok(a),
        _ => Err(E_NOINTERFACE),
    }
}

unsafe fn mf_act_activate_object_impl(
    this: *mut MfComObject,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(ppv) }.is_err() {
        return E_POINTER;
    }
    let Ok(act) = (unsafe { activate_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(iid) = (unsafe { read_guid_arg(riid) }) else {
        return E_INVALIDARG;
    };
    if iid != IID_IUNKNOWN && iid != IID_IMF_TRANSFORM {
        return E_NOINTERFACE;
    }
    let mut guard = act
        .activated
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing) = guard.as_ref() {
        return existing.query_interface(&iid, ppv);
    }
    let state = Arc::new(MfTransformState::new(act.kind, act.tracker.clone()));
    let obj = alloc_mf_com(MfComPayload::Transform(state), act.tracker.clone());
    let Ok(owned) = ComUnknownRef::from_owned(obj.cast()) else {
        return E_FAIL;
    };
    let hr = owned.query_interface(&iid, ppv);
    if hr == S_OK {
        *guard = Some(owned);
    }
    hr
}

unsafe fn mf_act_shutdown_object_impl(this: *mut MfComObject) -> i32 {
    let Ok(act) = (unsafe { activate_of(this) }) else {
        return E_INVALIDARG;
    };
    let old = act
        .activated
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    drop(old);
    S_OK
}

unsafe fn mf_act_detach_object_impl(this: *mut MfComObject) -> i32 {
    let Ok(act) = (unsafe { activate_of(this) }) else {
        return E_INVALIDARG;
    };
    let old = act
        .activated
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    std::mem::forget(old);
    S_OK
}

// ---- `IMFTransform` Method Implementations (Slots 3..=25) ----

unsafe fn transform_of<'a>(this: *mut MfComObject) -> Result<&'a Arc<MfTransformState>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    match obj.payload() {
        MfComPayload::Transform(t) => Ok(t),
        _ => Err(E_NOINTERFACE),
    }
}

unsafe fn mf_mft_get_stream_limits_impl(
    this: *mut MfComObject,
    pdw_in_min: *mut u32,
    pdw_in_max: *mut u32,
    pdw_out_min: *mut u32,
    pdw_out_max: *mut u32,
) -> i32 {
    if unsafe { transform_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    for p in [pdw_in_min, pdw_in_max, pdw_out_min, pdw_out_max] {
        if !is_valid_guest_mut_ptr(p) {
            return E_POINTER;
        }
        unsafe { ptr::write_unaligned(p, 1) };
    }
    S_OK
}

unsafe fn mf_mft_get_stream_count_impl(
    this: *mut MfComObject,
    pc_in: *mut u32,
    pc_out: *mut u32,
) -> i32 {
    if unsafe { transform_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    if !is_valid_guest_mut_ptr(pc_in) || !is_valid_guest_mut_ptr(pc_out) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(pc_in, 1);
        ptr::write_unaligned(pc_out, 1);
    }
    S_OK
}

unsafe fn mf_mft_get_stream_ids_impl(
    this: *mut MfComObject,
    dw_in_size: u32,
    pdw_in_ids: *mut u32,
    dw_out_size: u32,
    pdw_out_ids: *mut u32,
) -> i32 {
    if unsafe { transform_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    if dw_in_size == 0 || dw_out_size == 0 {
        return MF_E_BUFFERTOOSMALL;
    }
    if !is_valid_guest_mut_ptr(pdw_in_ids) || !is_valid_guest_mut_ptr(pdw_out_ids) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(pdw_in_ids, 0);
        ptr::write_unaligned(pdw_out_ids, 0);
    }
    S_OK
}

unsafe fn mf_mft_get_input_stream_info_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    p_info: *mut MftInputStreamInfo,
) -> i32 {
    if unsafe { transform_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    if !is_valid_guest_mut_ptr(p_info) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(
            p_info,
            MftInputStreamInfo {
                hns_max_latency: 0,
                dw_flags: 0,
                cb_size: 0,
                cb_max_lookahead: 0,
                cb_alignment: 0,
            },
        );
    }
    S_OK
}

unsafe fn mf_mft_get_output_stream_info_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    p_info: *mut MftOutputStreamInfo,
) -> i32 {
    if unsafe { transform_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    if !is_valid_guest_mut_ptr(p_info) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(
            p_info,
            MftOutputStreamInfo {
                dw_flags: MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES,
                cb_size: 0,
                cb_alignment: 0,
            },
        );
    }
    S_OK
}

unsafe fn mf_mft_get_attributes_impl(
    this: *mut MfComObject,
    pp_attrs: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_attrs) }.is_err() {
        return E_POINTER;
    }
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    let obj = alloc_mf_com(
        MfComPayload::Attributes(Arc::clone(&mft.attrs)),
        mft.tracker.clone(),
    );
    unsafe { ptr::write_unaligned(pp_attrs, obj) };
    S_OK
}

unsafe fn mf_mft_get_input_stream_attributes_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    pp_attrs: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_attrs) }.is_err() {
        return E_POINTER;
    }
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let obj = alloc_mf_com(
        MfComPayload::Attributes(Arc::clone(&mft.in_attrs)),
        mft.tracker.clone(),
    );
    unsafe { ptr::write_unaligned(pp_attrs, obj) };
    S_OK
}

unsafe fn mf_mft_get_output_stream_attributes_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    pp_attrs: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_attrs) }.is_err() {
        return E_POINTER;
    }
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let obj = alloc_mf_com(
        MfComPayload::Attributes(Arc::clone(&mft.out_attrs)),
        mft.tracker.clone(),
    );
    unsafe { ptr::write_unaligned(pp_attrs, obj) };
    S_OK
}

unsafe fn mf_mft_delete_input_stream_impl(_this: *mut MfComObject, _dw_stream_id: u32) -> i32 {
    E_NOTIMPL
}

unsafe fn mf_mft_add_input_streams_impl(
    _this: *mut MfComObject,
    _c_streams: u32,
    _adw_stream_ids: *const u32,
) -> i32 {
    E_NOTIMPL
}

unsafe fn mf_mft_get_input_available_type_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    dw_type_index: u32,
    pp_type: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_type) }.is_err() {
        return E_POINTER;
    }
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let store = Arc::new(MfAttributesStore::new());
    match mft.kind {
        BuiltinMftKind::PcmConverter => {
            let Some(&preset) = STANDARD_PCM_PRESETS.get(dw_type_index as usize) else {
                return MF_E_NO_MORE_TYPES;
            };
            let hr = preset.populate_media_type(&store);
            if hr != S_OK {
                return hr;
            }
        }
        BuiltinMftKind::FlacDecoder => {
            if dw_type_index != 0 {
                return MF_E_NO_MORE_TYPES;
            }
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_FLAC),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::Mp3Decoder => {
            if dw_type_index != 0 {
                return MF_E_NO_MORE_TYPES;
            }
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_MP3),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::VorbisDecoder => {
            if dw_type_index != 0 {
                return MF_E_NO_MORE_TYPES;
            }
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_VORBIS),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::OpusDecoder => {
            if dw_type_index != 0 {
                return MF_E_NO_MORE_TYPES;
            }
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_OPUS),
                store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::AacDecoder => {
            let subtype = match dw_type_index {
                0 => MF_AUDIO_FORMAT_AAC,
                1 => MF_AUDIO_FORMAT_RAW_AAC1,
                _ => return MF_E_NO_MORE_TYPES,
            };
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                store.set_guid(MF_MT_SUBTYPE, subtype),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::H264Decoder => {
            if dw_type_index != 0 {
                return MF_E_NO_MORE_TYPES;
            }
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
                store.set_guid(MF_MT_SUBTYPE, MF_VIDEO_FORMAT_H264),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::HevcDecoder => {
            let subtype = match dw_type_index {
                0 => MF_VIDEO_FORMAT_HEVC,
                1 => MF_VIDEO_FORMAT_HVC1,
                _ => return MF_E_NO_MORE_TYPES,
            };
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
                store.set_guid(MF_MT_SUBTYPE, subtype),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::Av1Decoder => {
            if dw_type_index != 0 {
                return MF_E_NO_MORE_TYPES;
            }
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
                store.set_guid(MF_MT_SUBTYPE, MF_VIDEO_FORMAT_AV01),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
        }
    }
    let obj = alloc_mf_com(MfComPayload::MediaType(store), mft.tracker.clone());
    unsafe { ptr::write_unaligned(pp_type, obj) };
    S_OK
}

unsafe fn mf_mft_get_output_available_type_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    dw_type_index: u32,
    pp_type: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_type) }.is_err() {
        return E_POINTER;
    }
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let store = Arc::new(MfAttributesStore::new());
    match mft.kind {
        BuiltinMftKind::PcmConverter => {
            let Some(&preset) = STANDARD_PCM_PRESETS.get(dw_type_index as usize) else {
                return MF_E_NO_MORE_TYPES;
            };
            let hr = preset.populate_media_type(&store);
            if hr != S_OK {
                return hr;
            }
        }
        BuiltinMftKind::FlacDecoder => {
            let flac_in = {
                let guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.flac_in.clone()
            };
            let Some(in_fmt) = flac_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let candidates = [
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::I16,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::F32,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::I32,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
            ];
            let Some(&fmt) = candidates.get(dw_type_index as usize) else {
                return MF_E_NO_MORE_TYPES;
            };
            let hr = fmt.populate_media_type(&store);
            if hr != S_OK {
                return hr;
            }
        }
        BuiltinMftKind::Mp3Decoder => {
            let mp3_in = {
                let guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.mp3_in
            };
            let Some(in_fmt) = mp3_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let candidates = [
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::I16,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::F32,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::I32,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
            ];
            let Some(&fmt) = candidates.get(dw_type_index as usize) else {
                return MF_E_NO_MORE_TYPES;
            };
            let hr = fmt.populate_media_type(&store);
            if hr != S_OK {
                return hr;
            }
        }
        BuiltinMftKind::VorbisDecoder => {
            let vorbis_in = {
                let guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.vorbis_in.clone()
            };
            let Some(in_fmt) = vorbis_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let candidates = [
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::I16,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::F32,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::I32,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
            ];
            let Some(&fmt) = candidates.get(dw_type_index as usize) else {
                return MF_E_NO_MORE_TYPES;
            };
            let hr = fmt.populate_media_type(&store);
            if hr != S_OK {
                return hr;
            }
        }
        BuiltinMftKind::OpusDecoder => {
            let opus_in = {
                let guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.opus_in.clone()
            };
            let Some(in_fmt) = opus_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let candidates = [
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::I16,
                    channels: in_fmt.channels,
                    sample_rate: 48_000,
                },
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::F32,
                    channels: in_fmt.channels,
                    sample_rate: 48_000,
                },
            ];
            let Some(&fmt) = candidates.get(dw_type_index as usize) else {
                return MF_E_NO_MORE_TYPES;
            };
            let hr = fmt.populate_media_type(&store);
            if hr != S_OK {
                return hr;
            }
        }
        BuiltinMftKind::AacDecoder => {
            let aac_in = {
                let guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.aac_in.clone()
            };
            let Some(in_fmt) = aac_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let candidates = [
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::I16,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::F32,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::I32,
                    channels: in_fmt.channels,
                    sample_rate: in_fmt.sample_rate,
                },
            ];
            let Some(&fmt) = candidates.get(dw_type_index as usize) else {
                return MF_E_NO_MORE_TYPES;
            };
            let hr = fmt.populate_media_type(&store);
            if hr != S_OK {
                return hr;
            }
        }
        BuiltinMftKind::H264Decoder | BuiltinMftKind::HevcDecoder | BuiltinMftKind::Av1Decoder => {
            let vid_in = {
                let guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if mft.kind == BuiltinMftKind::H264Decoder {
                    guard
                        .h264_in
                        .as_ref()
                        .map(|f| (f.width, f.height, f.fps_num, f.fps_den))
                } else if mft.kind == BuiltinMftKind::HevcDecoder {
                    guard
                        .hevc_in
                        .as_ref()
                        .map(|f| (f.width, f.height, f.fps_num, f.fps_den))
                } else {
                    guard
                        .av1_in
                        .as_ref()
                        .map(|f| (f.width, f.height, f.fps_num, f.fps_den))
                }
            };
            let Some((width, height, fps_num, fps_den)) = vid_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let candidates = [
                H264OutputFormat::Nv12,
                H264OutputFormat::I420,
                H264OutputFormat::Rgb32,
                H264OutputFormat::Argb32,
            ];
            let Some(&out_fmt) = candidates.get(dw_type_index as usize) else {
                return MF_E_NO_MORE_TYPES;
            };
            let hr = populate_h264_output_media_type(
                &store, width, height, fps_num, fps_den, out_fmt, None,
            );
            if hr != S_OK {
                return hr;
            }
        }
    }
    let obj = alloc_mf_com(MfComPayload::MediaType(store), mft.tracker.clone());
    unsafe { ptr::write_unaligned(pp_type, obj) };
    S_OK
}

unsafe fn mf_mft_set_input_type_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    p_type: *mut MfComObject,
    dw_flags: u32,
) -> i32 {
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let test_only = (dw_flags & MFT_SET_TYPE_TEST_ONLY) != 0;
    if p_type.is_null() {
        if !test_only {
            let mut guard = mft
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.pcm_in = None;
            guard.flac_in = None;
            guard.mp3_in = None;
            guard.mp3_decoder.reset();
            guard.vorbis_in = None;
            guard.vorbis_state = VorbisMftState::default();
            guard.aac_in = None;
            guard.aac_decoder = None;
            guard.h264_in = None;
            guard.h264_decoder = None;
            guard.queued = None;
        }
        return S_OK;
    }
    let Some(type_obj) = (unsafe { valid_mf_obj(p_type) }) else {
        return E_INVALIDARG;
    };
    let Some(store) = type_obj.as_attributes_store() else {
        return E_INVALIDARG;
    };
    match mft.kind {
        BuiltinMftKind::PcmConverter => {
            let fmt = match PcmAudioFormat::from_media_type(store) {
                Ok(f) => f,
                Err(hr) => return hr,
            };
            if !test_only {
                mft.inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .pcm_in = Some(fmt);
            }
        }
        BuiltinMftKind::FlacDecoder => {
            let fmt = match parse_flac_input_media_type(store) {
                Ok(f) => f,
                Err(hr) => return hr,
            };
            if !test_only {
                mft.inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .flac_in = Some(fmt);
            }
        }
        BuiltinMftKind::Mp3Decoder => {
            let fmt = match parse_mp3_input_media_type(store) {
                Ok(f) => f,
                Err(hr) => return hr,
            };
            if !test_only {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.mp3_in = Some(fmt);
                guard.mp3_decoder.reset();
            }
        }
        BuiltinMftKind::VorbisDecoder => {
            let (fmt, dec) = match parse_vorbis_input_media_type(store) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            if !test_only {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.vorbis_in = Some(fmt);
                guard.vorbis_state = VorbisMftState {
                    pending_headers: Vec::new(),
                    decoder: dec,
                };
            }
        }
        BuiltinMftKind::OpusDecoder => {
            let major = store
                .get_guid(MF_MT_MAJOR_TYPE)
                .unwrap_or(MF_MEDIA_TYPE_AUDIO);
            let subtype = store.get_guid(MF_MT_SUBTYPE).unwrap_or(ZERO_GUID);
            if major != MF_MEDIA_TYPE_AUDIO || subtype != MF_AUDIO_FORMAT_OPUS {
                return MF_E_INVALIDMEDIATYPE;
            }
            let user_data = store
                .get_blob(MF_MT_USER_DATA)
                .ok()
                .filter(|b| !b.is_empty());
            let parsed_head = user_data
                .as_deref()
                .and_then(|b| crate::mfplat_com::mfplat_opus::parse_opus_head(b).ok());
            let channels = match store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
                Ok(c) if (1..=8).contains(&c) => c as u16,
                Ok(_) => return MF_E_INVALIDMEDIATYPE,
                Err(_) => parsed_head.as_ref().map_or(2, |h| u16::from(h.channels)),
            };
            if let Ok(sr) = store.get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND) {
                if sr != 48_000 && sr != 0 {
                    return MF_E_INVALIDMEDIATYPE;
                }
            }
            let pre_skip = parsed_head.as_ref().map_or(0, |h| h.pre_skip);
            let gain_q8 = parsed_head.as_ref().map_or(0, |h| h.output_gain_q8);
            if !test_only {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.opus_in = Some(OpusMftInputFormat {
                    channels,
                    pre_skip,
                    user_data,
                });
                guard.opus_decoder = Some(crate::mfplat_com::mfplat_opus::OpusDecoder::new(
                    channels, pre_skip, gain_q8,
                ));
                guard.opus_pre_skip_rem = usize::from(pre_skip);
            }
        }
        BuiltinMftKind::AacDecoder => {
            let (fmt, dec) = match parse_aac_input_media_type(store) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            if !test_only {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.aac_in = Some(fmt);
                guard.aac_decoder = dec;
            }
        }
        BuiltinMftKind::H264Decoder => {
            let (fmt, dec) = match parse_h264_input_media_type(store) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            if !test_only {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.h264_in = Some(fmt);
                guard.h264_decoder = dec;
            }
        }
        BuiltinMftKind::HevcDecoder => {
            let (fmt, dec) = match parse_hevc_input_media_type(store) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            if !test_only {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.hevc_in = Some(fmt);
                guard.hevc_decoder = dec;
                guard.hevc_pending.clear();
                guard.hevc_last_ts = 0;
            }
        }
        BuiltinMftKind::Av1Decoder => {
            let (fmt, dec) = match parse_av1_input_media_type(store) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            if !test_only {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.av1_in = Some(fmt);
                guard.av1_decoder = dec;
                guard.av1_pending.clear();
                guard.av1_last_ts = 0;
            }
        }
    }
    S_OK
}

unsafe fn mf_mft_set_output_type_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    p_type: *mut MfComObject,
    dw_flags: u32,
) -> i32 {
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let test_only = (dw_flags & MFT_SET_TYPE_TEST_ONLY) != 0;
    if p_type.is_null() {
        if !test_only {
            let mut guard = mft
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.pcm_out = None;
            guard.flac_out = None;
            guard.mp3_out = None;
            guard.vorbis_out = None;
            guard.aac_out = None;
            guard.h264_out = None;
            guard.hevc_out = None;
            guard.av1_out = None;
        }
        return S_OK;
    }
    let Some(type_obj) = (unsafe { valid_mf_obj(p_type) }) else {
        return E_INVALIDARG;
    };
    let Some(store) = type_obj.as_attributes_store() else {
        return E_INVALIDARG;
    };
    if matches!(
        mft.kind,
        BuiltinMftKind::H264Decoder | BuiltinMftKind::HevcDecoder | BuiltinMftKind::Av1Decoder
    ) {
        let mut guard = mft
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dims = if mft.kind == BuiltinMftKind::H264Decoder {
            guard.h264_in.as_ref().map(|f| (f.width, f.height))
        } else if mft.kind == BuiltinMftKind::HevcDecoder {
            guard.hevc_in.as_ref().map(|f| (f.width, f.height))
        } else {
            guard.av1_in.as_ref().map(|f| (f.width, f.height))
        };
        let Some((width, height)) = dims else {
            return MF_E_TRANSFORM_TYPE_NOT_SET;
        };
        let out_fmt = match H264OutputFormat::validate_media_type(store, width, height) {
            Ok(f) if f != H264OutputFormat::NativeH264 => f,
            Ok(_) => return MF_E_INVALIDMEDIATYPE,
            Err(hr) => return hr,
        };
        if !test_only {
            if mft.kind == BuiltinMftKind::H264Decoder {
                guard.h264_out = Some(out_fmt);
            } else if mft.kind == BuiltinMftKind::HevcDecoder {
                guard.hevc_out = Some(out_fmt);
            } else {
                guard.av1_out = Some(out_fmt);
            }
        }
        return S_OK;
    }
    let fmt = match PcmAudioFormat::from_media_type(store) {
        Ok(f) => f,
        Err(hr) => return hr,
    };
    let mut guard = mft
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match mft.kind {
        BuiltinMftKind::PcmConverter => {
            if !test_only {
                guard.pcm_out = Some(fmt);
            }
        }
        BuiltinMftKind::FlacDecoder => {
            let Some(in_fmt) = &guard.flac_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            if fmt.channels != in_fmt.channels || fmt.sample_rate != in_fmt.sample_rate {
                return MF_E_INVALIDMEDIATYPE;
            }
            if !test_only {
                guard.flac_out = Some(fmt);
            }
        }
        BuiltinMftKind::Mp3Decoder => {
            let Some(in_fmt) = &guard.mp3_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            if fmt.channels != in_fmt.channels || fmt.sample_rate != in_fmt.sample_rate {
                return MF_E_INVALIDMEDIATYPE;
            }
            if !test_only {
                guard.mp3_out = Some(fmt);
            }
        }
        BuiltinMftKind::VorbisDecoder => {
            let Some(in_fmt) = &guard.vorbis_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            if fmt.channels != in_fmt.channels || fmt.sample_rate != in_fmt.sample_rate {
                return MF_E_INVALIDMEDIATYPE;
            }
            if !test_only {
                guard.vorbis_out = Some(fmt);
            }
        }
        BuiltinMftKind::OpusDecoder => {
            let Some(in_fmt) = &guard.opus_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            if fmt.channels != in_fmt.channels || fmt.sample_rate != 48_000 {
                return MF_E_INVALIDMEDIATYPE;
            }
            if !test_only {
                guard.opus_out = Some(fmt);
            }
        }
        BuiltinMftKind::AacDecoder => {
            let Some(in_fmt) = &guard.aac_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            if fmt.channels != in_fmt.channels || fmt.sample_rate != in_fmt.sample_rate {
                return MF_E_INVALIDMEDIATYPE;
            }
            if !test_only {
                guard.aac_out = Some(fmt);
            }
        }
        BuiltinMftKind::H264Decoder | BuiltinMftKind::HevcDecoder | BuiltinMftKind::Av1Decoder => {
            return MF_E_INVALIDMEDIATYPE;
        }
    }
    S_OK
}

unsafe fn mf_mft_get_input_current_type_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    pp_type: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_type) }.is_err() {
        return E_POINTER;
    }
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let store = Arc::new(MfAttributesStore::new());
    let guard = mft
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match mft.kind {
        BuiltinMftKind::PcmConverter => {
            let Some(fmt) = guard.pcm_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let hr = fmt.populate_media_type(&store);
            if hr != S_OK {
                return hr;
            }
        }
        BuiltinMftKind::FlacDecoder => {
            let Some(fmt) = &guard.flac_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_FLAC),
                store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(fmt.channels)),
                store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, fmt.sample_rate),
                store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, u32::from(fmt.bits_per_sample)),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::Mp3Decoder => {
            let Some(fmt) = &guard.mp3_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_MP3),
                store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(fmt.channels)),
                store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, fmt.sample_rate),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::VorbisDecoder => {
            let Some(fmt) = &guard.vorbis_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_VORBIS),
                store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(fmt.channels)),
                store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, fmt.sample_rate),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
            if let Some(blob) = &fmt.user_data {
                let hr = store.set_blob(MF_MT_USER_DATA, blob);
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::OpusDecoder => {
            let Some(fmt) = &guard.opus_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_OPUS),
                store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(fmt.channels)),
                store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
            if let Some(blob) = &fmt.user_data {
                let hr = store.set_blob(MF_MT_USER_DATA, blob);
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::AacDecoder => {
            let Some(fmt) = &guard.aac_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                store.set_guid(MF_MT_SUBTYPE, fmt.subtype),
                store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(fmt.channels)),
                store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, fmt.sample_rate),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
            if let Some(blob) = &fmt.user_data {
                let hr = store.set_blob(MF_MT_USER_DATA, blob);
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::H264Decoder => {
            let Some(fmt) = &guard.h264_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let hr = populate_h264_output_media_type(
                &store,
                fmt.width,
                fmt.height,
                fmt.fps_num,
                fmt.fps_den,
                H264OutputFormat::NativeH264,
                fmt.user_data.as_deref(),
            );
            if hr != S_OK {
                return hr;
            }
        }
        BuiltinMftKind::HevcDecoder => {
            let Some(fmt) = &guard.hevc_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let mut hrs = vec![
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
                store.set_guid(MF_MT_SUBTYPE, fmt.subtype),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ];
            if fmt.width > 0 && fmt.height > 0 {
                hrs.push(store.set_u64(
                    MF_MT_FRAME_SIZE,
                    (u64::from(fmt.width) << 32) | u64::from(fmt.height),
                ));
            }
            if fmt.fps_num > 0 && fmt.fps_den > 0 {
                hrs.push(store.set_u64(
                    MF_MT_FRAME_RATE,
                    (u64::from(fmt.fps_num) << 32) | u64::from(fmt.fps_den),
                ));
            }
            if let Some(ud) = &fmt.user_data {
                hrs.push(store.set_blob(MF_MT_USER_DATA, ud));
            }
            for hr in hrs {
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::Av1Decoder => {
            let Some(fmt) = &guard.av1_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let mut hrs = vec![
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
                store.set_guid(MF_MT_SUBTYPE, fmt.subtype),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ];
            if fmt.width > 0 && fmt.height > 0 {
                hrs.push(store.set_u64(
                    MF_MT_FRAME_SIZE,
                    (u64::from(fmt.width) << 32) | u64::from(fmt.height),
                ));
            }
            if fmt.fps_num > 0 && fmt.fps_den > 0 {
                hrs.push(store.set_u64(
                    MF_MT_FRAME_RATE,
                    (u64::from(fmt.fps_num) << 32) | u64::from(fmt.fps_den),
                ));
            }
            if let Some(ud) = &fmt.user_data {
                hrs.push(store.set_blob(MF_MT_USER_DATA, ud));
            }
            for hr in hrs {
                if hr != S_OK {
                    return hr;
                }
            }
        }
    }
    let obj = alloc_mf_com(MfComPayload::MediaType(store), mft.tracker.clone());
    unsafe { ptr::write_unaligned(pp_type, obj) };
    S_OK
}

unsafe fn mf_mft_get_output_current_type_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    pp_type: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_type) }.is_err() {
        return E_POINTER;
    }
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let fmt_opt = {
        let guard = mft
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(
            mft.kind,
            BuiltinMftKind::H264Decoder | BuiltinMftKind::HevcDecoder | BuiltinMftKind::Av1Decoder
        ) {
            let cur = if mft.kind == BuiltinMftKind::H264Decoder {
                guard
                    .h264_in
                    .as_ref()
                    .zip(guard.h264_out)
                    .map(|(f, o)| (f.width, f.height, f.fps_num, f.fps_den, o))
            } else if mft.kind == BuiltinMftKind::HevcDecoder {
                guard
                    .hevc_in
                    .as_ref()
                    .zip(guard.hevc_out)
                    .map(|(f, o)| (f.width, f.height, f.fps_num, f.fps_den, o))
            } else {
                guard
                    .av1_in
                    .as_ref()
                    .zip(guard.av1_out)
                    .map(|(f, o)| (f.width, f.height, f.fps_num, f.fps_den, o))
            };
            let Some((width, height, fps_num, fps_den, out_fmt)) = cur else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            drop(guard);
            let store = Arc::new(MfAttributesStore::new());
            let hr = populate_h264_output_media_type(
                &store, width, height, fps_num, fps_den, out_fmt, None,
            );
            if hr != S_OK {
                return hr;
            }
            let obj = alloc_mf_com(MfComPayload::MediaType(store), mft.tracker.clone());
            unsafe { ptr::write_unaligned(pp_type, obj) };
            return S_OK;
        }
        match mft.kind {
            BuiltinMftKind::PcmConverter => guard.pcm_out,
            BuiltinMftKind::FlacDecoder => guard.flac_out,
            BuiltinMftKind::Mp3Decoder => guard.mp3_out,
            BuiltinMftKind::VorbisDecoder => guard.vorbis_out,
            BuiltinMftKind::OpusDecoder => guard.opus_out,
            BuiltinMftKind::AacDecoder => guard.aac_out,
            BuiltinMftKind::H264Decoder
            | BuiltinMftKind::HevcDecoder
            | BuiltinMftKind::Av1Decoder => None,
        }
    };
    let Some(fmt) = fmt_opt else {
        return MF_E_TRANSFORM_TYPE_NOT_SET;
    };
    let store = Arc::new(MfAttributesStore::new());
    let hr = fmt.populate_media_type(&store);
    if hr != S_OK {
        return hr;
    }
    let obj = alloc_mf_com(MfComPayload::MediaType(store), mft.tracker.clone());
    unsafe { ptr::write_unaligned(pp_type, obj) };
    S_OK
}

unsafe fn mf_mft_get_input_status_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    pdw_flags: *mut u32,
) -> i32 {
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    if !is_valid_guest_mut_ptr(pdw_flags) {
        return E_POINTER;
    }
    let guard = mft
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let flags = if guard.queued.is_none() {
        MFT_INPUT_STATUS_ACCEPT_DATA
    } else {
        0
    };
    unsafe { ptr::write_unaligned(pdw_flags, flags) };
    S_OK
}

unsafe fn mf_mft_get_output_status_impl(this: *mut MfComObject, pdw_flags: *mut u32) -> i32 {
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_mut_ptr(pdw_flags) {
        return E_POINTER;
    }
    let guard = mft
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let flags = if guard.queued.is_some()
        || !guard.hevc_pending.is_empty()
        || !guard.av1_pending.is_empty()
    {
        MFT_OUTPUT_STATUS_SAMPLE_READY
    } else {
        0
    };
    unsafe { ptr::write_unaligned(pdw_flags, flags) };
    S_OK
}

unsafe fn mf_mft_set_output_bounds_impl(this: *mut MfComObject, _lower: i64, _upper: i64) -> i32 {
    if unsafe { transform_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    S_OK
}

unsafe fn mf_mft_process_event_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    _p_event: *mut c_void,
) -> i32 {
    if unsafe { transform_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    S_OK
}

unsafe fn mf_mft_process_message_impl(
    this: *mut MfComObject,
    e_message: u32,
    _ul_param: usize,
) -> i32 {
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    match e_message {
        MFT_MESSAGE_COMMAND_FLUSH => {
            let mut guard = mft
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.queued = None;
            guard.mp3_decoder.reset();
            guard.vorbis_state.pending_headers.clear();
            if let Some(dec) = &mut guard.vorbis_state.decoder {
                dec.reset();
            }
            if let Some(dec) = &mut guard.aac_decoder {
                dec.reset();
            }
            if let Some(dec) = &mut guard.h264_decoder {
                dec.reset();
            }
            if let Some(dec) = &mut guard.hevc_decoder {
                dec.reset();
            }
            guard.hevc_pending.clear();
            guard.hevc_last_ts = 0;
            if let Some(dec) = &mut guard.av1_decoder {
                dec.reset();
            }
            guard.av1_pending.clear();
            guard.av1_last_ts = 0;
            S_OK
        }
        MFT_MESSAGE_COMMAND_DRAIN => {
            if mft.kind == BuiltinMftKind::HevcDecoder {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let (Some(in_fmt), Some(out_fmt)) = (guard.hevc_in.clone(), guard.hevc_out) {
                    if let Some(queued) = guard.queued.take() {
                        match decode_hevc_mft_packet(
                            &queued.bytes,
                            &mut guard.hevc_decoder,
                            &in_fmt,
                            out_fmt,
                            queued.timestamp_100ns,
                            queued.duration_100ns,
                        ) {
                            Ok(frames) => {
                                for f in frames {
                                    guard.hevc_last_ts = f.1.saturating_add(f.2);
                                    guard.hevc_pending.push_back(f);
                                }
                            }
                            Err(hr) => return hr,
                        }
                    }
                    if let Some(dec) = &mut guard.hevc_decoder {
                        dec.flush();
                        let remaining = dec.take_frames();
                        let dur = hevc_default_dur(&in_fmt);
                        let mut ts = guard.hevc_last_ts;
                        for frame in remaining {
                            let encoded = match frame.encode_as(out_fmt) {
                                Ok(b) => b,
                                Err(hr) => return hr,
                            };
                            guard.hevc_pending.push_back((encoded, ts, dur));
                            ts = ts.saturating_add(dur);
                        }
                        guard.hevc_last_ts = ts;
                    }
                }
            }
            S_OK
        }
        MFT_MESSAGE_NOTIFY_BEGIN_STREAMING
        | MFT_MESSAGE_NOTIFY_END_STREAMING
        | MFT_MESSAGE_NOTIFY_START_OF_STREAM
        | MFT_MESSAGE_NOTIFY_END_OF_STREAM => S_OK,
        _ => S_OK,
    }
}

unsafe fn mf_mft_process_input_impl(
    this: *mut MfComObject,
    dw_stream_id: u32,
    p_sample: *mut MfComObject,
    _dw_flags: u32,
) -> i32 {
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let (bytes, ts, dur) = match unsafe { extract_sample_bytes(p_sample) } {
        Ok(v) => v,
        Err(hr) => return hr,
    };
    let mut guard = mft
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let types_set = match mft.kind {
        BuiltinMftKind::PcmConverter => guard.pcm_in.is_some() && guard.pcm_out.is_some(),
        BuiltinMftKind::FlacDecoder => guard.flac_in.is_some() && guard.flac_out.is_some(),
        BuiltinMftKind::Mp3Decoder => guard.mp3_in.is_some() && guard.mp3_out.is_some(),
        BuiltinMftKind::VorbisDecoder => guard.vorbis_in.is_some() && guard.vorbis_out.is_some(),
        BuiltinMftKind::OpusDecoder => guard.opus_in.is_some() && guard.opus_out.is_some(),
        BuiltinMftKind::AacDecoder => guard.aac_in.is_some() && guard.aac_out.is_some(),
        BuiltinMftKind::H264Decoder => guard.h264_in.is_some() && guard.h264_out.is_some(),
        BuiltinMftKind::HevcDecoder => guard.hevc_in.is_some() && guard.hevc_out.is_some(),
        BuiltinMftKind::Av1Decoder => guard.av1_in.is_some() && guard.av1_out.is_some(),
    };
    if !types_set {
        return MF_E_TRANSFORM_TYPE_NOT_SET;
    }
    if guard.queued.is_some() {
        return MF_E_NOTACCEPTING;
    }
    guard.queued = Some(QueuedMftSample {
        bytes,
        timestamp_100ns: ts,
        duration_100ns: dur,
    });
    S_OK
}

unsafe fn mf_mft_process_output_impl(
    this: *mut MfComObject,
    _dw_flags: u32,
    c_output_buffer_count: u32,
    p_output_samples: *mut MftOutputDataBuffer,
    pdw_status: *mut u32,
) -> i32 {
    let Ok(mft) = (unsafe { transform_of(this) }) else {
        return E_INVALIDARG;
    };
    if c_output_buffer_count == 0 {
        return E_INVALIDARG;
    }
    if !is_valid_guest_mut_ptr(p_output_samples) {
        return E_POINTER;
    }
    if !pdw_status.is_null() && !is_valid_guest_mut_ptr(pdw_status) {
        return E_POINTER;
    }
    if !pdw_status.is_null() {
        unsafe { ptr::write_unaligned(pdw_status, 0) };
    }
    let mut out_desc = unsafe { ptr::read_unaligned(p_output_samples) };
    if out_desc.dw_stream_id != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }

    let (converted_bytes, ts, dur) = {
        let mut guard = mft
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let types_set = match mft.kind {
            BuiltinMftKind::PcmConverter => guard.pcm_in.is_some() && guard.pcm_out.is_some(),
            BuiltinMftKind::FlacDecoder => guard.flac_in.is_some() && guard.flac_out.is_some(),
            BuiltinMftKind::Mp3Decoder => guard.mp3_in.is_some() && guard.mp3_out.is_some(),
            BuiltinMftKind::VorbisDecoder => {
                guard.vorbis_in.is_some() && guard.vorbis_out.is_some()
            }
            BuiltinMftKind::OpusDecoder => guard.opus_in.is_some() && guard.opus_out.is_some(),
            BuiltinMftKind::AacDecoder => guard.aac_in.is_some() && guard.aac_out.is_some(),
            BuiltinMftKind::H264Decoder => guard.h264_in.is_some() && guard.h264_out.is_some(),
            BuiltinMftKind::HevcDecoder => guard.hevc_in.is_some() && guard.hevc_out.is_some(),
            BuiltinMftKind::Av1Decoder => guard.av1_in.is_some() && guard.av1_out.is_some(),
        };
        if !types_set {
            return MF_E_TRANSFORM_TYPE_NOT_SET;
        }
        if mft.kind == BuiltinMftKind::Av1Decoder {
            if let Some(frame) = guard.av1_pending.pop_front() {
                frame
            } else {
                let Some(queued) = guard.queued.take() else {
                    return MF_E_TRANSFORM_NEED_MORE_INPUT;
                };
                let in_fmt = guard.av1_in.clone().expect("checked above");
                let out_fmt = guard.av1_out.expect("checked above");
                match decode_av1_mft_packet(
                    &queued.bytes,
                    &mut guard.av1_decoder,
                    &in_fmt,
                    out_fmt,
                    queued.timestamp_100ns,
                    queued.duration_100ns,
                ) {
                    Ok(frames) => {
                        for f in frames {
                            guard.av1_last_ts = f.1.saturating_add(f.2);
                            guard.av1_pending.push_back(f);
                        }
                    }
                    Err(hr) => return hr,
                }
                match guard.av1_pending.pop_front() {
                    Some(frame) => frame,
                    None => return MF_E_TRANSFORM_NEED_MORE_INPUT,
                }
            }
        } else if mft.kind == BuiltinMftKind::HevcDecoder {
            if let Some(frame) = guard.hevc_pending.pop_front() {
                frame
            } else {
                let Some(queued) = guard.queued.take() else {
                    return MF_E_TRANSFORM_NEED_MORE_INPUT;
                };
                let in_fmt = guard.hevc_in.clone().expect("checked above");
                let out_fmt = guard.hevc_out.expect("checked above");
                match decode_hevc_mft_packet(
                    &queued.bytes,
                    &mut guard.hevc_decoder,
                    &in_fmt,
                    out_fmt,
                    queued.timestamp_100ns,
                    queued.duration_100ns,
                ) {
                    Ok(frames) => {
                        for f in frames {
                            guard.hevc_last_ts = f.1.saturating_add(f.2);
                            guard.hevc_pending.push_back(f);
                        }
                    }
                    Err(hr) => return hr,
                }
                match guard.hevc_pending.pop_front() {
                    Some(frame) => frame,
                    None => return MF_E_TRANSFORM_NEED_MORE_INPUT,
                }
            }
        } else {
            let Some(queued) = guard.queued.take() else {
                return MF_E_TRANSFORM_NEED_MORE_INPUT;
            };
            match mft.kind {
                BuiltinMftKind::PcmConverter => {
                    let src_fmt = guard.pcm_in.expect("checked above");
                    let dst_fmt = guard.pcm_out.expect("checked above");
                    match convert_pcm_bytes(&queued.bytes, src_fmt, dst_fmt) {
                        Ok(out) => {
                            let out_frames = out.len() / dst_fmt.block_align().max(1);
                            let computed_dur = if queued.duration_100ns > 0 {
                                queued.duration_100ns
                            } else {
                                ((out_frames as u128 * 10_000_000u128)
                                    / u128::from(dst_fmt.sample_rate))
                                    as i64
                            };
                            (out, queued.timestamp_100ns, computed_dur)
                        }
                        Err(hr) => return hr,
                    }
                }
                BuiltinMftKind::FlacDecoder => {
                    let in_fmt = guard.flac_in.clone().expect("checked above");
                    let out_fmt = guard.flac_out.expect("checked above");
                    match decode_flac_bytes_to_pcm(&queued.bytes, &in_fmt, out_fmt) {
                        Ok((out, dec_dur)) => {
                            let dur = if queued.duration_100ns > 0 {
                                queued.duration_100ns
                            } else {
                                dec_dur
                            };
                            (out, queued.timestamp_100ns, dur)
                        }
                        Err(hr) => return hr,
                    }
                }
                BuiltinMftKind::Mp3Decoder => {
                    let in_fmt = guard.mp3_in.expect("checked above");
                    let out_fmt = guard.mp3_out.expect("checked above");
                    match decode_mp3_bytes_to_pcm(
                        &queued.bytes,
                        &mut guard.mp3_decoder,
                        in_fmt,
                        out_fmt,
                    ) {
                        Ok((out, dec_dur)) => {
                            let dur = if queued.duration_100ns > 0 {
                                queued.duration_100ns
                            } else {
                                dec_dur
                            };
                            (out, queued.timestamp_100ns, dur)
                        }
                        Err(hr) => return hr,
                    }
                }
                BuiltinMftKind::VorbisDecoder => {
                    let in_fmt = guard.vorbis_in.clone().expect("checked above");
                    let out_fmt = guard.vorbis_out.expect("checked above");
                    match decode_vorbis_mft_packet(
                        &queued.bytes,
                        &mut guard.vorbis_state,
                        &in_fmt,
                        out_fmt,
                    ) {
                        Ok((out, dec_dur)) => {
                            let dur = if queued.duration_100ns > 0 {
                                queued.duration_100ns
                            } else {
                                dec_dur
                            };
                            (out, queued.timestamp_100ns, dur)
                        }
                        Err(hr) => return hr,
                    }
                }
                BuiltinMftKind::OpusDecoder => {
                    let in_fmt = guard.opus_in.clone().expect("checked above");
                    let out_fmt = guard.opus_out.expect("checked above");
                    let dec = guard.opus_decoder.get_or_insert_with(|| {
                        crate::mfplat_com::mfplat_opus::OpusDecoder::new(
                            in_fmt.channels,
                            in_fmt.pre_skip,
                            0,
                        )
                    });
                    match dec.decode_packet(&queued.bytes) {
                        Ok(pcm) => {
                            let ch = dec.channels as usize;
                            let total_frames = pcm.len() / ch;
                            let skip = guard.opus_pre_skip_rem.min(total_frames);
                            guard.opus_pre_skip_rem -= skip;
                            let sliced = &pcm[skip * ch..];
                            let out_enc = match out_fmt.encoding {
                                PcmSampleEncoding::F32 => {
                                    crate::mfplat_com::mfplat_opus::OpusOutputFormat::Float32
                                }
                                _ => crate::mfplat_com::mfplat_opus::OpusOutputFormat::Pcm16,
                            };
                            let bytes =
                                crate::mfplat_com::mfplat_opus::encode_opus_pcm(sliced, out_enc);
                            let out_frames = sliced.len() / ch;
                            let dec_dur =
                                ((out_frames as u128 * 10_000_000u128) / 48_000u128) as i64;
                            let dur = if queued.duration_100ns > 0 {
                                queued.duration_100ns
                            } else {
                                dec_dur
                            };
                            (bytes, queued.timestamp_100ns, dur)
                        }
                        Err(hr) => return hr,
                    }
                }
                BuiltinMftKind::AacDecoder => {
                    let in_fmt = guard.aac_in.clone().expect("checked above");
                    let out_fmt = guard.aac_out.expect("checked above");
                    match decode_aac_mft_packet(
                        &queued.bytes,
                        &mut guard.aac_decoder,
                        &in_fmt,
                        out_fmt,
                    ) {
                        Ok((out, dec_dur)) => {
                            let dur = if queued.duration_100ns > 0 {
                                queued.duration_100ns
                            } else {
                                dec_dur
                            };
                            (out, queued.timestamp_100ns, dur)
                        }
                        Err(hr) => return hr,
                    }
                }
                BuiltinMftKind::H264Decoder => {
                    let in_fmt = guard.h264_in.clone().expect("checked above");
                    let out_fmt = guard.h264_out.expect("checked above");
                    match decode_h264_mft_packet(
                        &queued.bytes,
                        &mut guard.h264_decoder,
                        &in_fmt,
                        out_fmt,
                    ) {
                        Ok((out, dec_dur)) => {
                            let dur = if queued.duration_100ns > 0 {
                                queued.duration_100ns
                            } else {
                                dec_dur
                            };
                            (out, queued.timestamp_100ns, dur)
                        }
                        Err(hr) => return hr,
                    }
                }
                BuiltinMftKind::HevcDecoder | BuiltinMftKind::Av1Decoder => {
                    unreachable!("handled above")
                }
            }
        }
    };

    if out_desc.p_sample.is_null() {
        let Ok(buf_state) = MfMediaBufferState::new(converted_bytes.len(), 16) else {
            return E_OUTOFMEMORY;
        };
        let hr = buf_state.write_bytes(&converted_bytes);
        if hr != S_OK {
            return hr;
        }
        let buf_obj = alloc_mf_com(
            MfComPayload::MediaBuffer(Arc::new(buf_state)),
            mft.tracker.clone(),
        );
        let smp_state = Arc::new(MfSampleState::new());
        smp_state.set_sample_time(ts);
        if dur > 0 {
            smp_state.set_sample_duration(dur);
        }
        let smp_obj = alloc_mf_com(MfComPayload::Sample(smp_state), mft.tracker.clone());
        let add_hr = unsafe {
            let add_fn: crate::mfplat_com::MfSampleAddBufFn =
                std::mem::transmute(com_vtable_slot(smp_obj.cast(), 42).unwrap_or(ptr::null()));
            add_fn(smp_obj, buf_obj)
        };
        unsafe { crate::mfplat_com::mf_release_impl(buf_obj) };
        if add_hr != S_OK {
            unsafe { crate::mfplat_com::mf_release_impl(smp_obj) };
            return add_hr;
        }
        out_desc.p_sample = smp_obj;
        out_desc.dw_status = 0;
        unsafe { ptr::write_unaligned(p_output_samples, out_desc) };
        return S_OK;
    }

    let hr = unsafe { write_sample_bytes(out_desc.p_sample, &converted_bytes, ts, dur) };
    if hr != S_OK {
        return hr;
    }
    out_desc.dw_status = 0;
    unsafe { ptr::write_unaligned(p_output_samples, out_desc) };
    S_OK
}

// ---- `IMFMediaSink` Method Implementations (Slots 3..=11) ----

unsafe fn media_sink_of<'a>(this: *mut MfComObject) -> Result<&'a Arc<MfMediaSinkState>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    match obj.payload() {
        MfComPayload::MediaSink(ms) => Ok(ms),
        _ => Err(E_NOINTERFACE),
    }
}

unsafe fn mf_ms_get_characteristics_impl(this: *mut MfComObject, pdw: *mut u32) -> i32 {
    if unsafe { media_sink_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    if !is_valid_guest_mut_ptr(pdw) {
        return E_POINTER;
    }
    // MEDIASINK_FIXED_STREAMS (0x1) | MEDIASINK_RATELESS (0x8)
    unsafe { ptr::write_unaligned(pdw, 0x0000_0009) };
    S_OK
}

unsafe fn mf_ms_add_stream_sink_impl(
    _this: *mut MfComObject,
    _id: u32,
    _pmt: *mut MfComObject,
    pp: *mut *mut c_void,
) -> i32 {
    if !pp.is_null() && is_valid_guest_mut_ptr(pp) {
        unsafe { ptr::write_unaligned(pp, ptr::null_mut()) };
    }
    E_NOTIMPL
}

unsafe fn mf_ms_remove_stream_sink_impl(_this: *mut MfComObject, _id: u32) -> i32 {
    E_NOTIMPL
}

unsafe fn mf_ms_get_stream_sink_count_impl(this: *mut MfComObject, pc: *mut u32) -> i32 {
    if unsafe { media_sink_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    if !is_valid_guest_mut_ptr(pc) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pc, 1) };
    S_OK
}

unsafe fn mf_ms_get_stream_sink_by_index_impl(
    _this: *mut MfComObject,
    _idx: u32,
    pp: *mut *mut c_void,
) -> i32 {
    if !pp.is_null() && is_valid_guest_mut_ptr(pp) {
        unsafe { ptr::write_unaligned(pp, ptr::null_mut()) };
    }
    E_NOTIMPL
}

unsafe fn mf_ms_get_stream_sink_by_id_impl(
    _this: *mut MfComObject,
    _id: u32,
    pp: *mut *mut c_void,
) -> i32 {
    if !pp.is_null() && is_valid_guest_mut_ptr(pp) {
        unsafe { ptr::write_unaligned(pp, ptr::null_mut()) };
    }
    E_NOTIMPL
}

unsafe fn mf_ms_set_presentation_clock_impl(this: *mut MfComObject, _p_clock: *mut c_void) -> i32 {
    if unsafe { media_sink_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    S_OK
}

unsafe fn mf_ms_get_presentation_clock_impl(
    _this: *mut MfComObject,
    pp_clock: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_clock) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_clock, ptr::null_mut()) };
    MF_E_NOT_FOUND_OR_NO_CLOCK
}

const MF_E_NOT_FOUND_OR_NO_CLOCK: i32 = 0xC00D_36D5u32 as i32;

unsafe fn mf_ms_shutdown_impl(this: *mut MfComObject) -> i32 {
    let Ok(ms) = (unsafe { media_sink_of(this) }) else {
        return E_INVALIDARG;
    };
    ms.clear_all_forced();
    S_OK
}

// ---- `IMFSinkWriter` Method Implementations (Slots 3..=13) ----

unsafe fn sink_writer_of<'a>(this: *mut MfComObject) -> Result<&'a Arc<MfSinkWriterState>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    match obj.payload() {
        MfComPayload::SinkWriter(sw) => Ok(sw),
        _ => Err(E_NOINTERFACE),
    }
}

unsafe fn mf_sw_add_stream_impl(
    this: *mut MfComObject,
    p_target_mt: *mut MfComObject,
    pdw_stream_index: *mut u32,
) -> i32 {
    let Ok(sw) = (unsafe { sink_writer_of(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_mut_ptr(pdw_stream_index) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pdw_stream_index, MF_SINK_WRITER_INVALID_STREAM_INDEX) };
    let Some(mt_obj) = (unsafe { valid_mf_obj(p_target_mt) }) else {
        return E_INVALIDARG;
    };
    let Some(store) = mt_obj.as_attributes_store() else {
        return E_INVALIDARG;
    };

    let mut guard = sw
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.phase != SinkWriterPhase::Configuring || guard.stream.is_some() {
        return MF_E_INVALIDREQUEST;
    }

    let major = match store.get_guid(MF_MT_MAJOR_TYPE) {
        Ok(g) => g,
        Err(_) => return MF_E_INVALIDMEDIATYPE,
    };
    if store.get_u32(MF_MT_COMPRESSED).ok() == Some(1) {
        return MF_E_TOPO_CODEC_NOT_FOUND;
    }

    if major == MF_MEDIA_TYPE_AUDIO {
        if guard.container == SinkContainerKind::Y4m {
            return MF_E_INVALIDMEDIATYPE;
        }
        let fmt = match PcmAudioFormat::from_media_type(store) {
            Ok(f) => f,
            Err(hr) => return hr,
        };
        guard.container = SinkContainerKind::Wav;
        guard.stream = Some(SinkStreamConfig::Audio {
            target: fmt,
            input: None,
        });
    } else if major == MF_MEDIA_TYPE_VIDEO {
        if guard.container == SinkContainerKind::Wav {
            return MF_E_INVALIDMEDIATYPE;
        }
        let (width, height, fps_num, fps_den, frame_bytes) = match parse_video_i420_type(store) {
            Ok(v) => v,
            Err(hr) => return hr,
        };
        guard.container = SinkContainerKind::Y4m;
        guard.stream = Some(SinkStreamConfig::VideoI420 {
            width,
            height,
            fps_num,
            fps_den,
            frame_bytes,
        });
    } else {
        return MF_E_INVALIDMEDIATYPE;
    }

    unsafe { ptr::write_unaligned(pdw_stream_index, 0) };
    S_OK
}

unsafe fn mf_sw_set_input_media_type_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    p_input_mt: *mut MfComObject,
    _p_encoding_params: *mut MfComObject,
) -> i32 {
    let Ok(sw) = (unsafe { sink_writer_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_index != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let Some(mt_obj) = (unsafe { valid_mf_obj(p_input_mt) }) else {
        return E_INVALIDARG;
    };
    let Some(store) = mt_obj.as_attributes_store() else {
        return E_INVALIDARG;
    };
    if store.get_u32(MF_MT_COMPRESSED).ok() == Some(1) {
        return MF_E_TOPO_CODEC_NOT_FOUND;
    }

    let mut guard = sw
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.phase == SinkWriterPhase::Finalized {
        return MF_E_INVALIDREQUEST;
    }
    let Some(stream) = guard.stream.as_mut() else {
        return MF_E_INVALIDSTREAMNUMBER;
    };
    match stream {
        SinkStreamConfig::Audio { input, .. } => {
            let in_fmt = match PcmAudioFormat::from_media_type(store) {
                Ok(f) => f,
                Err(hr) => return hr,
            };
            *input = Some(in_fmt);
        }
        SinkStreamConfig::VideoI420 { width, height, .. } => {
            let (in_w, in_h, _, _, _) = match parse_video_i420_type(store) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            if in_w != *width || in_h != *height {
                return MF_E_INVALIDMEDIATYPE;
            }
        }
    }
    S_OK
}

unsafe fn mf_sw_begin_writing_impl(this: *mut MfComObject) -> i32 {
    let Ok(sw) = (unsafe { sink_writer_of(this) }) else {
        return E_INVALIDARG;
    };
    let mut guard = sw
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.phase != SinkWriterPhase::Configuring || guard.stream.is_none() {
        return MF_E_INVALIDREQUEST;
    }
    guard.phase = SinkWriterPhase::Writing;
    S_OK
}

unsafe fn mf_sw_write_sample_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    p_sample: *mut MfComObject,
) -> i32 {
    let Ok(sw) = (unsafe { sink_writer_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_index != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let (raw_bytes, ts, _dur) = match unsafe { extract_sample_bytes(p_sample) } {
        Ok(v) => v,
        Err(hr) => return hr,
    };
    let mut guard = sw
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.phase != SinkWriterPhase::Writing {
        return MF_E_INVALIDREQUEST;
    }
    let Some(stream) = guard.stream.clone() else {
        return MF_E_INVALIDSTREAMNUMBER;
    };
    let in_len = raw_bytes.len() as u64;
    match stream {
        SinkStreamConfig::Audio { target, input } => {
            let src_fmt = input.unwrap_or(target);
            let encoded = match convert_pcm_bytes(&raw_bytes, src_fmt, target) {
                Ok(b) => b,
                Err(hr) => return hr,
            };
            if guard.payload_bytes.len().saturating_add(encoded.len()) > MF_MAX_BUFFER_BYTES {
                return E_OUTOFMEMORY;
            }
            guard.payload_bytes.extend_from_slice(&encoded);
            guard.stats.qw_byte_count_processed = guard
                .stats
                .qw_byte_count_processed
                .saturating_add(encoded.len() as u64);
            guard.stats.dw_average_sample_rate_received = src_fmt.avg_bytes_per_sec();
            guard.stats.dw_average_sample_rate_encoded = target.avg_bytes_per_sec();
            guard.stats.dw_average_sample_rate_processed = target.avg_bytes_per_sec();
        }
        SinkStreamConfig::VideoI420 { frame_bytes, .. } => {
            if raw_bytes.len() != frame_bytes {
                return MF_E_INVALIDMEDIATYPE;
            }
            let needed = 6usize.saturating_add(frame_bytes);
            if guard.payload_bytes.len().saturating_add(needed) > MF_MAX_BUFFER_BYTES {
                return E_OUTOFMEMORY;
            }
            guard.payload_bytes.extend_from_slice(b"FRAME\n");
            guard.payload_bytes.extend_from_slice(&raw_bytes);
            guard.frame_count = guard.frame_count.saturating_add(1);
            guard.stats.qw_byte_count_processed = guard
                .stats
                .qw_byte_count_processed
                .saturating_add(frame_bytes as u64);
        }
    }
    guard.stats.ll_last_timestamp_received = ts;
    guard.stats.ll_last_timestamp_encoded = ts;
    guard.stats.ll_last_timestamp_processed = ts;
    guard.stats.qw_byte_count_queued = guard.stats.qw_byte_count_queued.saturating_add(in_len);
    guard.stats.qw_num_samples_received = guard.stats.qw_num_samples_received.saturating_add(1);
    guard.stats.qw_num_samples_encoded = guard.stats.qw_num_samples_encoded.saturating_add(1);
    guard.stats.qw_num_samples_processed = guard.stats.qw_num_samples_processed.saturating_add(1);
    S_OK
}

unsafe fn mf_sw_send_stream_tick_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    ll_timestamp: i64,
) -> i32 {
    let Ok(sw) = (unsafe { sink_writer_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_index != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let mut guard = sw
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.phase != SinkWriterPhase::Writing {
        return MF_E_INVALIDREQUEST;
    }
    guard.stats.ll_last_stream_tick_received = ll_timestamp;
    guard.stats.qw_num_stream_ticks_received =
        guard.stats.qw_num_stream_ticks_received.saturating_add(1);
    S_OK
}

unsafe fn mf_sw_place_marker_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    _pv_context: *mut c_void,
) -> i32 {
    let Ok(sw) = (unsafe { sink_writer_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_index != 0 {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let guard = sw
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.phase != SinkWriterPhase::Writing {
        return MF_E_INVALIDREQUEST;
    }
    S_OK
}

unsafe fn mf_sw_notify_end_of_segment_impl(this: *mut MfComObject, dw_stream_index: u32) -> i32 {
    let Ok(sw) = (unsafe { sink_writer_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_index != 0 && dw_stream_index != MF_SINK_WRITER_ALL_STREAMS {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let guard = sw
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.phase == SinkWriterPhase::Finalized {
        return MF_E_INVALIDREQUEST;
    }
    S_OK
}

unsafe fn mf_sw_flush_impl(this: *mut MfComObject, dw_stream_index: u32) -> i32 {
    let Ok(sw) = (unsafe { sink_writer_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_index != 0 && dw_stream_index != MF_SINK_WRITER_ALL_STREAMS {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    let guard = sw
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.phase == SinkWriterPhase::Finalized {
        return MF_E_INVALIDREQUEST;
    }
    S_OK
}

unsafe fn mf_sw_finalize_impl(this: *mut MfComObject) -> i32 {
    let Ok(sw) = (unsafe { sink_writer_of(this) }) else {
        return E_INVALIDARG;
    };
    let container_bytes = {
        let mut guard = sw
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.phase != SinkWriterPhase::Writing {
            return MF_E_INVALIDREQUEST;
        }
        let Some(stream) = guard.stream.clone() else {
            return MF_E_INVALIDREQUEST;
        };
        let bytes = match stream {
            SinkStreamConfig::Audio { target, .. } => {
                match build_wav_container(target, &guard.payload_bytes) {
                    Ok(b) => b,
                    Err(hr) => return hr,
                }
            }
            SinkStreamConfig::VideoI420 {
                width,
                height,
                fps_num,
                fps_den,
                ..
            } => match build_y4m_container(width, height, fps_num, fps_den, &guard.payload_bytes) {
                Ok(b) => b,
                Err(hr) => return hr,
            },
        };
        guard.phase = SinkWriterPhase::Finalized;
        bytes
    };

    match &sw.target {
        SinkTarget::VfsFile(host_path) => {
            if std::fs::write(host_path, &container_bytes).is_err() {
                return E_FAIL;
            }
            S_OK
        }
        SinkTarget::ByteStream(bs) => bs.write_all_and_flush(&container_bytes),
        SinkTarget::MemorySink(ms) => ms.write_finalized(container_bytes),
    }
}

unsafe fn mf_sw_get_service_for_stream_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    _guid_service: *const Guid,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(ppv) }.is_err() {
        return E_POINTER;
    }
    if unsafe { sink_writer_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    if dw_stream_index != 0 && dw_stream_index != MF_SINK_WRITER_ALL_STREAMS {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    MF_E_UNSUPPORTED_SERVICE
}

unsafe fn mf_sw_get_statistics_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    p_stats: *mut MfSinkWriterStatistics,
) -> i32 {
    let Ok(sw) = (unsafe { sink_writer_of(this) }) else {
        return E_INVALIDARG;
    };
    if dw_stream_index != 0 && dw_stream_index != MF_SINK_WRITER_ALL_STREAMS {
        return MF_E_INVALIDSTREAMNUMBER;
    }
    if !is_valid_guest_mut_ptr(p_stats) {
        return E_POINTER;
    }
    let incoming = unsafe { ptr::read_unaligned(p_stats) };
    if incoming.cb < size_of::<MfSinkWriterStatistics>() as u32 {
        return E_INVALIDARG;
    }
    let guard = sw
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut snapshot = guard.stats;
    snapshot.cb = size_of::<MfSinkWriterStatistics>() as u32;
    unsafe { ptr::write_unaligned(p_stats, snapshot) };
    S_OK
}

// ---- Vtable Instances ----

mft_com_fn!(mf_act_activate(this: *mut MfComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => mf_act_activate_object_impl);
mft_com_fn!(mf_act_shutdown(this: *mut MfComObject) -> i32 => mf_act_shutdown_object_impl);
mft_com_fn!(mf_act_detach(this: *mut MfComObject) -> i32 => mf_act_detach_object_impl);

mft_com_fn!(mf_mft_get_stream_limits(this: *mut MfComObject, a: *mut u32, b: *mut u32, c: *mut u32, d: *mut u32) -> i32 => mf_mft_get_stream_limits_impl);
mft_com_fn!(mf_mft_get_stream_count(this: *mut MfComObject, a: *mut u32, b: *mut u32) -> i32 => mf_mft_get_stream_count_impl);
mft_com_fn!(mf_mft_get_stream_ids(this: *mut MfComObject, a: u32, b: *mut u32, c: u32, d: *mut u32) -> i32 => mf_mft_get_stream_ids_impl);
mft_com_fn!(mf_mft_get_in_info(this: *mut MfComObject, id: u32, p: *mut MftInputStreamInfo) -> i32 => mf_mft_get_input_stream_info_impl);
mft_com_fn!(mf_mft_get_out_info(this: *mut MfComObject, id: u32, p: *mut MftOutputStreamInfo) -> i32 => mf_mft_get_output_stream_info_impl);
mft_com_fn!(mf_mft_get_attrs(this: *mut MfComObject, pp: *mut *mut MfComObject) -> i32 => mf_mft_get_attributes_impl);
mft_com_fn!(mf_mft_get_in_attrs(this: *mut MfComObject, id: u32, pp: *mut *mut MfComObject) -> i32 => mf_mft_get_input_stream_attributes_impl);
mft_com_fn!(mf_mft_get_out_attrs(this: *mut MfComObject, id: u32, pp: *mut *mut MfComObject) -> i32 => mf_mft_get_output_stream_attributes_impl);
mft_com_fn!(mf_mft_del_in(this: *mut MfComObject, id: u32) -> i32 => mf_mft_delete_input_stream_impl);
mft_com_fn!(mf_mft_add_in(this: *mut MfComObject, c: u32, p: *const u32) -> i32 => mf_mft_add_input_streams_impl);
mft_com_fn!(mf_mft_get_in_avail(this: *mut MfComObject, id: u32, idx: u32, pp: *mut *mut MfComObject) -> i32 => mf_mft_get_input_available_type_impl);
mft_com_fn!(mf_mft_get_out_avail(this: *mut MfComObject, id: u32, idx: u32, pp: *mut *mut MfComObject) -> i32 => mf_mft_get_output_available_type_impl);
mft_com_fn!(mf_mft_set_in(this: *mut MfComObject, id: u32, p: *mut MfComObject, f: u32) -> i32 => mf_mft_set_input_type_impl);
mft_com_fn!(mf_mft_set_out(this: *mut MfComObject, id: u32, p: *mut MfComObject, f: u32) -> i32 => mf_mft_set_output_type_impl);
mft_com_fn!(mf_mft_get_in_cur(this: *mut MfComObject, id: u32, pp: *mut *mut MfComObject) -> i32 => mf_mft_get_input_current_type_impl);
mft_com_fn!(mf_mft_get_out_cur(this: *mut MfComObject, id: u32, pp: *mut *mut MfComObject) -> i32 => mf_mft_get_output_current_type_impl);
mft_com_fn!(mf_mft_get_in_stat(this: *mut MfComObject, id: u32, p: *mut u32) -> i32 => mf_mft_get_input_status_impl);
mft_com_fn!(mf_mft_get_out_stat(this: *mut MfComObject, p: *mut u32) -> i32 => mf_mft_get_output_status_impl);
mft_com_fn!(mf_mft_set_bounds(this: *mut MfComObject, l: i64, u: i64) -> i32 => mf_mft_set_output_bounds_impl);
mft_com_fn!(mf_mft_proc_event(this: *mut MfComObject, id: u32, ev: *mut c_void) -> i32 => mf_mft_process_event_impl);
mft_com_fn!(mf_mft_proc_msg(this: *mut MfComObject, msg: u32, p: usize) -> i32 => mf_mft_process_message_impl);
mft_com_fn!(mf_mft_proc_in(this: *mut MfComObject, id: u32, s: *mut MfComObject, f: u32) -> i32 => mf_mft_process_input_impl);
mft_com_fn!(mf_mft_proc_out(this: *mut MfComObject, f: u32, c: u32, s: *mut MftOutputDataBuffer, st: *mut u32) -> i32 => mf_mft_process_output_impl);

mft_com_fn!(mf_ms_get_chars(this: *mut MfComObject, p: *mut u32) -> i32 => mf_ms_get_characteristics_impl);
mft_com_fn!(mf_ms_add_sink(this: *mut MfComObject, id: u32, mt: *mut MfComObject, pp: *mut *mut c_void) -> i32 => mf_ms_add_stream_sink_impl);
mft_com_fn!(mf_ms_rem_sink(this: *mut MfComObject, id: u32) -> i32 => mf_ms_remove_stream_sink_impl);
mft_com_fn!(mf_ms_get_cnt(this: *mut MfComObject, p: *mut u32) -> i32 => mf_ms_get_stream_sink_count_impl);
mft_com_fn!(mf_ms_get_idx(this: *mut MfComObject, idx: u32, pp: *mut *mut c_void) -> i32 => mf_ms_get_stream_sink_by_index_impl);
mft_com_fn!(mf_ms_get_id(this: *mut MfComObject, id: u32, pp: *mut *mut c_void) -> i32 => mf_ms_get_stream_sink_by_id_impl);
mft_com_fn!(mf_ms_set_clk(this: *mut MfComObject, clk: *mut c_void) -> i32 => mf_ms_set_presentation_clock_impl);
mft_com_fn!(mf_ms_get_clk(this: *mut MfComObject, pp: *mut *mut c_void) -> i32 => mf_ms_get_presentation_clock_impl);
mft_com_fn!(mf_ms_shutdown(this: *mut MfComObject) -> i32 => mf_ms_shutdown_impl);

mft_com_fn!(mf_sw_add_stream(this: *mut MfComObject, mt: *mut MfComObject, idx: *mut u32) -> i32 => mf_sw_add_stream_impl);
mft_com_fn!(mf_sw_set_in_mt(this: *mut MfComObject, idx: u32, mt: *mut MfComObject, enc: *mut MfComObject) -> i32 => mf_sw_set_input_media_type_impl);
mft_com_fn!(mf_sw_begin(this: *mut MfComObject) -> i32 => mf_sw_begin_writing_impl);
mft_com_fn!(mf_sw_write(this: *mut MfComObject, idx: u32, s: *mut MfComObject) -> i32 => mf_sw_write_sample_impl);
mft_com_fn!(mf_sw_tick(this: *mut MfComObject, idx: u32, ts: i64) -> i32 => mf_sw_send_stream_tick_impl);
mft_com_fn!(mf_sw_marker(this: *mut MfComObject, idx: u32, ctx: *mut c_void) -> i32 => mf_sw_place_marker_impl);
mft_com_fn!(mf_sw_eos(this: *mut MfComObject, idx: u32) -> i32 => mf_sw_notify_end_of_segment_impl);
mft_com_fn!(mf_sw_flush(this: *mut MfComObject, idx: u32) -> i32 => mf_sw_flush_impl);
mft_com_fn!(mf_sw_finalize(this: *mut MfComObject) -> i32 => mf_sw_finalize_impl);
mft_com_fn!(mf_sw_get_svc(this: *mut MfComObject, idx: u32, gs: *const Guid, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => mf_sw_get_service_for_stream_impl);
mft_com_fn!(mf_sw_get_stats(this: *mut MfComObject, idx: u32, ps: *mut MfSinkWriterStatistics) -> i32 => mf_sw_get_statistics_impl);

#[repr(transparent)]
struct MftVTable<const N: usize>([*const c_void; N]);
unsafe impl<const N: usize> Sync for MftVTable<N> {}

static VTBL_IMF_ACTIVATE: MftVTable<36> = {
    let mut t = init_attrs_vtable::<36>();
    t[33] = mf_act_activate as *const () as *const c_void;
    t[34] = mf_act_shutdown as *const () as *const c_void;
    t[35] = mf_act_detach as *const () as *const c_void;
    MftVTable(t)
};

static VTBL_IMF_TRANSFORM: MftVTable<26> = MftVTable([
    mft_qi as *const () as *const c_void,
    mft_ar as *const () as *const c_void,
    mft_rl as *const () as *const c_void,
    mf_mft_get_stream_limits as *const () as *const c_void,
    mf_mft_get_stream_count as *const () as *const c_void,
    mf_mft_get_stream_ids as *const () as *const c_void,
    mf_mft_get_in_info as *const () as *const c_void,
    mf_mft_get_out_info as *const () as *const c_void,
    mf_mft_get_attrs as *const () as *const c_void,
    mf_mft_get_in_attrs as *const () as *const c_void,
    mf_mft_get_out_attrs as *const () as *const c_void,
    mf_mft_del_in as *const () as *const c_void,
    mf_mft_add_in as *const () as *const c_void,
    mf_mft_get_in_avail as *const () as *const c_void,
    mf_mft_get_out_avail as *const () as *const c_void,
    mf_mft_set_in as *const () as *const c_void,
    mf_mft_set_out as *const () as *const c_void,
    mf_mft_get_in_cur as *const () as *const c_void,
    mf_mft_get_out_cur as *const () as *const c_void,
    mf_mft_get_in_stat as *const () as *const c_void,
    mf_mft_get_out_stat as *const () as *const c_void,
    mf_mft_set_bounds as *const () as *const c_void,
    mf_mft_proc_event as *const () as *const c_void,
    mf_mft_proc_msg as *const () as *const c_void,
    mf_mft_proc_in as *const () as *const c_void,
    mf_mft_proc_out as *const () as *const c_void,
]);

static VTBL_IMF_MEDIA_SINK: MftVTable<12> = MftVTable([
    mft_qi as *const () as *const c_void,
    mft_ar as *const () as *const c_void,
    mft_rl as *const () as *const c_void,
    mf_ms_get_chars as *const () as *const c_void,
    mf_ms_add_sink as *const () as *const c_void,
    mf_ms_rem_sink as *const () as *const c_void,
    mf_ms_get_cnt as *const () as *const c_void,
    mf_ms_get_idx as *const () as *const c_void,
    mf_ms_get_id as *const () as *const c_void,
    mf_ms_set_clk as *const () as *const c_void,
    mf_ms_get_clk as *const () as *const c_void,
    mf_ms_shutdown as *const () as *const c_void,
]);

static VTBL_IMF_SINK_WRITER: MftVTable<14> = MftVTable([
    mft_qi as *const () as *const c_void,
    mft_ar as *const () as *const c_void,
    mft_rl as *const () as *const c_void,
    mf_sw_add_stream as *const () as *const c_void,
    mf_sw_set_in_mt as *const () as *const c_void,
    mf_sw_begin as *const () as *const c_void,
    mf_sw_write as *const () as *const c_void,
    mf_sw_tick as *const () as *const c_void,
    mf_sw_marker as *const () as *const c_void,
    mf_sw_eos as *const () as *const c_void,
    mf_sw_flush as *const () as *const c_void,
    mf_sw_finalize as *const () as *const c_void,
    mf_sw_get_svc as *const () as *const c_void,
    mf_sw_get_stats as *const () as *const c_void,
]);

pub(crate) fn vtbl_imf_activate() -> *const *const c_void {
    VTBL_IMF_ACTIVATE.0.as_ptr()
}

pub(crate) fn vtbl_imf_transform() -> *const *const c_void {
    VTBL_IMF_TRANSFORM.0.as_ptr()
}

pub(crate) fn vtbl_imf_media_sink() -> *const *const c_void {
    VTBL_IMF_MEDIA_SINK.0.as_ptr()
}

pub(crate) fn vtbl_imf_sink_writer() -> *const *const c_void {
    VTBL_IMF_SINK_WRITER.0.as_ptr()
}

// ---- Platform-Scoped Public Implementations & Win64 ABI Exports ----

unsafe fn read_type_info_opt(
    ptr_info: *const MftRegisterTypeInfo,
) -> Result<Option<MftRegisterTypeInfo>, i32> {
    if ptr_info.is_null() {
        return Ok(None);
    }
    if !is_valid_guest_ptr(ptr_info) {
        return Err(E_INVALIDARG);
    }
    Ok(Some(unsafe { ptr::read_unaligned(ptr_info) }))
}

/// Enumerates built-in software Media Foundation transforms as `IMFActivate` objects.
///
/// # Safety
/// `ppp_mft_activate` and `pnum_mft_activate` must be writable when non-null.
pub unsafe fn mft_enum_ex_with_platform(
    platform: &MfPlatformState,
    guid_category: Guid,
    flags: u32,
    p_input_type: *const MftRegisterTypeInfo,
    p_output_type: *const MftRegisterTypeInfo,
    ppp_mft_activate: *mut *mut *mut MfComObject,
    pnum_mft_activate: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(ppp_mft_activate) || !is_valid_guest_mut_ptr(pnum_mft_activate) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(ppp_mft_activate, ptr::null_mut());
        ptr::write_unaligned(pnum_mft_activate, 0);
    }
    let in_filter = match unsafe { read_type_info_opt(p_input_type) } {
        Ok(v) => v,
        Err(hr) => return hr,
    };
    let out_filter = match unsafe { read_type_info_opt(p_output_type) } {
        Ok(v) => v,
        Err(hr) => return hr,
    };
    let matches = matching_builtin_mfts(
        guid_category,
        flags,
        in_filter.as_ref(),
        out_filter.as_ref(),
    );
    if matches.is_empty() {
        return S_OK;
    }
    let Some(byte_len) = matches.len().checked_mul(size_of::<*mut MfComObject>()) else {
        return E_OUTOFMEMORY;
    };
    let raw_arr = co_task_alloc(byte_len).cast::<*mut MfComObject>();
    if raw_arr.is_null() {
        return E_OUTOFMEMORY;
    }
    let tracker = platform.tracker_arc();
    for (i, entry) in matches.iter().enumerate() {
        let state = Arc::new(MfActivateState::new(entry, Some(Arc::clone(&tracker))));
        let act_obj = alloc_mf_com(MfComPayload::Activate(state), Some(Arc::clone(&tracker)));
        unsafe { ptr::write_unaligned(raw_arr.add(i), act_obj) };
    }
    unsafe {
        ptr::write_unaligned(ppp_mft_activate, raw_arr);
        ptr::write_unaligned(pnum_mft_activate, matches.len() as u32);
    }
    S_OK
}

/// Enumerates built-in software Media Foundation transform CLSIDs (`MFTEnum`).
///
/// # Safety
/// `ppclsid_mft` and `pc_mfts` must be writable when non-null.
pub unsafe fn mft_enum_with_platform(
    guid_category: Guid,
    flags: u32,
    p_input_type: *const MftRegisterTypeInfo,
    p_output_type: *const MftRegisterTypeInfo,
    _p_attributes: *mut MfComObject,
    ppclsid_mft: *mut *mut Guid,
    pc_mfts: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(ppclsid_mft) || !is_valid_guest_mut_ptr(pc_mfts) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(ppclsid_mft, ptr::null_mut());
        ptr::write_unaligned(pc_mfts, 0);
    }
    let in_filter = match unsafe { read_type_info_opt(p_input_type) } {
        Ok(v) => v,
        Err(hr) => return hr,
    };
    let out_filter = match unsafe { read_type_info_opt(p_output_type) } {
        Ok(v) => v,
        Err(hr) => return hr,
    };
    let matches = matching_builtin_mfts(
        guid_category,
        flags,
        in_filter.as_ref(),
        out_filter.as_ref(),
    );
    if matches.is_empty() {
        return S_OK;
    }
    let Some(byte_len) = matches.len().checked_mul(size_of::<Guid>()) else {
        return E_OUTOFMEMORY;
    };
    let raw_arr = co_task_alloc(byte_len).cast::<Guid>();
    if raw_arr.is_null() {
        return E_OUTOFMEMORY;
    }
    for (i, entry) in matches.iter().enumerate() {
        unsafe { ptr::write_unaligned(raw_arr.add(i), entry.clsid) };
    }
    unsafe {
        ptr::write_unaligned(ppclsid_mft, raw_arr);
        ptr::write_unaligned(pc_mfts, matches.len() as u32);
    }
    S_OK
}

/// Opens a sandboxed VFS file as an `IMFByteStream` (`MFCreateFile`).
///
/// # Safety
/// `pp_byte_stream` must be writable when non-null.
pub unsafe fn create_file_with_platform(
    platform: &MfPlatformState,
    vfs: Option<&VfsRouter>,
    access_mode: u32,
    open_mode: u32,
    _file_flags: u32,
    pwsz_file_url: *const u16,
    pp_byte_stream: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_byte_stream) }.is_err() {
        return E_POINTER;
    }
    let Ok(units) = (unsafe { read_wstr_bounded(pwsz_file_url, 4096) }) else {
        return E_INVALIDARG;
    };
    if units.is_empty() {
        return E_INVALIDARG;
    }
    let url = String::from_utf16_lossy(&units);
    let Some(guest_path) = strip_file_url_prefix(&url) else {
        return MF_E_UNSUPPORTED_BYTESTREAM_TYPE;
    };
    let Some(vfs_router) = vfs else {
        return MF_E_UNSUPPORTED_BYTESTREAM_TYPE;
    };
    let Ok((_, host_path)) = vfs_router.resolve_guest_path(guest_path) else {
        return MF_E_UNSUPPORTED_BYTESTREAM_TYPE;
    };
    let writable = match access_mode {
        MF_ACCESSMODE_READ => false,
        MF_ACCESSMODE_WRITE | MF_ACCESSMODE_READWRITE => true,
        _ => return E_INVALIDARG,
    };
    let exists = host_path.exists();
    match open_mode {
        MF_OPENMODE_FAIL_IF_NOT_EXIST if !exists => return HRESULT_FILE_NOT_FOUND,
        MF_OPENMODE_FAIL_IF_EXIST if exists => return E_FAIL,
        MF_OPENMODE_DELETE_IF_EXIST if exists => {
            if std::fs::remove_file(&host_path).is_err() {
                return E_FAIL;
            }
        }
        0..=4 => {}
        _ => return E_INVALIDARG,
    }
    let initial_data = if exists
        && open_mode != MF_OPENMODE_RESET_IF_EXIST
        && open_mode != MF_OPENMODE_DELETE_IF_EXIST
    {
        let Ok(meta) = std::fs::metadata(&host_path) else {
            return HRESULT_FILE_NOT_FOUND;
        };
        if meta.len() > MF_MAX_BUFFER_BYTES as u64 {
            return E_OUTOFMEMORY;
        }
        let Ok(bytes) = std::fs::read(&host_path) else {
            return HRESULT_FILE_NOT_FOUND;
        };
        bytes
    } else {
        Vec::new()
    };
    let bs = if writable {
        MfByteStreamState::new_writable(initial_data, Some(host_path))
    } else {
        MfByteStreamState::new(initial_data)
    };
    let obj = alloc_mf_com(
        MfComPayload::ByteStream(Arc::new(bs)),
        Some(platform.tracker_arc()),
    );
    unsafe { ptr::write_unaligned(pp_byte_stream, obj.cast()) };
    S_OK
}

fn container_kind_from_url(guest_path: &str) -> Option<SinkContainerKind> {
    let lower = guest_path.to_ascii_lowercase();
    if lower.ends_with(".wav") {
        Some(SinkContainerKind::Wav)
    } else if lower.ends_with(".y4m") {
        Some(SinkContainerKind::Y4m)
    } else {
        None
    }
}

/// Creates an `IMFSinkWriter` targeting a sandboxed VFS URL and/or `IMFByteStream`
/// (`mfreadwrite.dll!MFCreateSinkWriterFromURL`).
///
/// # Safety
/// `pp_sink_writer` must be writable when non-null.
pub unsafe fn create_sink_writer_from_url_with_platform(
    platform: &MfPlatformState,
    vfs: Option<&VfsRouter>,
    pwsz_output_url: *const u16,
    p_byte_stream: *mut c_void,
    _p_attributes: *mut MfComObject,
    pp_sink_writer: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_sink_writer) }.is_err() {
        return E_POINTER;
    }

    let mut url_kind = SinkContainerKind::Auto;
    let mut url_host_path: Option<PathBuf> = None;

    if !pwsz_output_url.is_null() {
        let Ok(units) = (unsafe { read_wstr_bounded(pwsz_output_url, 4096) }) else {
            return E_INVALIDARG;
        };
        if units.is_empty() {
            return E_INVALIDARG;
        }
        let url = String::from_utf16_lossy(&units);
        let Some(guest_path) = strip_file_url_prefix(&url) else {
            return MF_E_UNSUPPORTED_BYTESTREAM_TYPE;
        };
        let Some(vfs_router) = vfs else {
            return MF_E_UNSUPPORTED_BYTESTREAM_TYPE;
        };
        let Ok((_, host_path)) = vfs_router.resolve_guest_path(guest_path) else {
            return MF_E_UNSUPPORTED_BYTESTREAM_TYPE;
        };
        let Some(kind) = container_kind_from_url(guest_path) else {
            return MF_E_TOPO_CODEC_NOT_FOUND;
        };
        url_kind = kind;
        url_host_path = Some(host_path);
    }

    let target = if !p_byte_stream.is_null() {
        let Some(bs_obj) = (unsafe { valid_mf_obj(p_byte_stream.cast()) }) else {
            return E_INVALIDARG;
        };
        let MfComPayload::ByteStream(bs) = bs_obj.payload() else {
            return E_NOINTERFACE;
        };
        if !bs.is_writable() {
            return MF_E_INVALIDREQUEST;
        }
        SinkTarget::ByteStream(Arc::clone(bs))
    } else if let Some(host_path) = url_host_path {
        SinkTarget::VfsFile(host_path)
    } else {
        return E_INVALIDARG;
    };

    let state = Arc::new(MfSinkWriterState::new(url_kind, target, None));
    let obj = alloc_mf_com(
        MfComPayload::SinkWriter(state),
        Some(platform.tracker_arc()),
    );
    unsafe { ptr::write_unaligned(pp_sink_writer, obj.cast()) };
    S_OK
}

/// Creates an `IMFSinkWriter` wrapping an `IMFMediaSink`
/// (`mfreadwrite.dll!MFCreateSinkWriterFromMediaSink`).
///
/// # Safety
/// `pp_sink_writer` must be writable when non-null.
pub unsafe fn create_sink_writer_from_media_sink_with_platform(
    platform: &MfPlatformState,
    p_media_sink: *mut c_void,
    _p_attributes: *mut MfComObject,
    pp_sink_writer: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_sink_writer) }.is_err() {
        return E_POINTER;
    }
    if !is_valid_guest_mut_ptr(p_media_sink) {
        return E_INVALIDARG;
    }
    let Some(ms_obj) = (unsafe { valid_mf_obj(p_media_sink.cast()) }) else {
        return E_NOINTERFACE;
    };
    let MfComPayload::MediaSink(ms) = ms_obj.payload() else {
        return E_NOINTERFACE;
    };
    let Ok(sink_ref) = (unsafe { ComUnknownRef::from_borrowed(p_media_sink) }) else {
        return E_INVALIDARG;
    };
    let state = Arc::new(MfSinkWriterState::new(
        ms.kind,
        SinkTarget::MemorySink(Arc::clone(ms)),
        Some(sink_ref),
    ));
    let obj = alloc_mf_com(
        MfComPayload::SinkWriter(state),
        Some(platform.tracker_arc()),
    );
    unsafe { ptr::write_unaligned(pp_sink_writer, obj.cast()) };
    S_OK
}

/// Allocates an in-memory `IMFMediaSink` COM object tracked by `platform`.
///
/// # Safety
/// `pp_media_sink` must be writable when non-null.
pub unsafe fn create_memory_media_sink(
    platform: &MfPlatformState,
    pp_media_sink: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_media_sink) }.is_err() {
        return E_POINTER;
    }
    let ms = Arc::new(MfMediaSinkState::new_memory());
    let obj = alloc_mf_com(MfComPayload::MediaSink(ms), Some(platform.tracker_arc()));
    unsafe { ptr::write_unaligned(pp_media_sink, obj) };
    S_OK
}

mft_pub_abi_fn!(
    /// Enumerates Media Foundation transforms (`mfplat.dll!MFTEnumEx`).
    ///
    /// # Safety
    /// Out pointers must be writable when non-null.
    #[allow(non_snake_case)]
    MFTEnumEx(
        guid_category: Guid,
        flags: u32,
        p_input_type: *const MftRegisterTypeInfo,
        p_output_type: *const MftRegisterTypeInfo,
        ppp_mft_activate: *mut *mut *mut MfComObject,
        pnum_mft_activate: *mut u32,
    ) -> i32 {
        unsafe {
            mft_enum_ex_with_platform(
                default_mf_platform(),
                guid_category,
                flags,
                p_input_type,
                p_output_type,
                ppp_mft_activate,
                pnum_mft_activate,
            )
        }
    }
);

mft_pub_abi_fn!(
    /// Enumerates Media Foundation transform CLSIDs (`mfplat.dll!MFTEnum`).
    ///
    /// # Safety
    /// Out pointers must be writable when non-null.
    #[allow(non_snake_case)]
    MFTEnum(
        guid_category: Guid,
        flags: u32,
        p_input_type: *const MftRegisterTypeInfo,
        p_output_type: *const MftRegisterTypeInfo,
        p_attributes: *mut MfComObject,
        ppclsid_mft: *mut *mut Guid,
        pc_mfts: *mut u32,
    ) -> i32 {
        unsafe {
            mft_enum_with_platform(
                guid_category,
                flags,
                p_input_type,
                p_output_type,
                p_attributes,
                ppclsid_mft,
                pc_mfts,
            )
        }
    }
);

mft_pub_abi_fn!(
    /// Opens a sandboxed VFS file as an `IMFByteStream` (`mfplat.dll!MFCreateFile`).
    ///
    /// # Safety
    /// `pp_byte_stream` must be writable when non-null.
    #[allow(non_snake_case)]
    MFCreateFile(
        access_mode: u32,
        open_mode: u32,
        file_flags: u32,
        pwsz_file_url: *const u16,
        pp_byte_stream: *mut *mut c_void,
    ) -> i32 {
        let vfs = default_os_ext().mfplat.vfs();
        unsafe {
            create_file_with_platform(
                default_mf_platform(),
                vfs.as_deref(),
                access_mode,
                open_mode,
                file_flags,
                pwsz_file_url,
                pp_byte_stream,
            )
        }
    }
);

mft_pub_abi_fn!(
    /// Creates an `IMFSinkWriter` from a VFS URL and/or `IMFByteStream`
    /// (`mfreadwrite.dll!MFCreateSinkWriterFromURL`).
    ///
    /// # Safety
    /// `pp_sink_writer` must be writable when non-null.
    #[allow(non_snake_case)]
    MFCreateSinkWriterFromURL(
        pwsz_output_url: *const u16,
        p_byte_stream: *mut c_void,
        p_attributes: *mut MfComObject,
        pp_sink_writer: *mut *mut c_void,
    ) -> i32 {
        let vfs = default_os_ext().mfplat.vfs();
        unsafe {
            create_sink_writer_from_url_with_platform(
                default_mf_platform(),
                vfs.as_deref(),
                pwsz_output_url,
                p_byte_stream,
                p_attributes,
                pp_sink_writer,
            )
        }
    }
);

mft_pub_abi_fn!(
    /// Creates an `IMFSinkWriter` from an `IMFMediaSink`
    /// (`mfreadwrite.dll!MFCreateSinkWriterFromMediaSink`).
    ///
    /// # Safety
    /// `pp_sink_writer` must be writable when non-null.
    #[allow(non_snake_case)]
    MFCreateSinkWriterFromMediaSink(
        p_media_sink: *mut c_void,
        p_attributes: *mut MfComObject,
        pp_sink_writer: *mut *mut c_void,
    ) -> i32 {
        unsafe {
            create_sink_writer_from_media_sink_with_platform(
                default_mf_platform(),
                p_media_sink,
                p_attributes,
                pp_sink_writer,
            )
        }
    }
);

// Helper used by `mfplat_com` cleanup & unit tests.
pub(crate) fn _unused_placeholder_check() -> bool {
    let _ = read_guest_byte_stream as unsafe fn(*mut c_void) -> Result<Vec<u8>, i32>;
    let _ = com_query_interface_raw as unsafe fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mfplat_com::{
        create_source_reader_from_byte_stream_with_platform,
        create_source_reader_from_url_with_platform, mf_task_mem_free,
        MF_SOURCE_READERF_ENDOFSTREAM, MF_SOURCE_READER_FIRST_AUDIO_STREAM,
        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
    };

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    unsafe fn vslot<T: Copy>(obj: *mut MfComObject, index: usize) -> T {
        let p = *(*obj).lp_vtbl.add(index);
        std::mem::transmute_copy(&p)
    }

    type FnRelease = abi_fn!(fn(*mut MfComObject) -> u32);
    type FnGetGuid = abi_fn!(fn(*mut MfComObject, *const Guid, *mut Guid) -> i32);
    type FnGetU64 = abi_fn!(fn(*mut MfComObject, *const Guid, *mut u64) -> i32);
    type FnSetGuid = abi_fn!(fn(*mut MfComObject, *const Guid, *const Guid) -> i32);
    type FnSetU32 = abi_fn!(fn(*mut MfComObject, *const Guid, u32) -> i32);
    type FnSetU64 = abi_fn!(fn(*mut MfComObject, *const Guid, u64) -> i32);
    type FnSetBlob = abi_fn!(fn(*mut MfComObject, *const Guid, *const u8, u32) -> i32);
    type FnGetStrLen = abi_fn!(fn(*mut MfComObject, *const Guid, *mut u32) -> i32);
    type FnGetStr = abi_fn!(fn(*mut MfComObject, *const Guid, *mut u16, u32, *mut u32) -> i32);
    type FnBufLock = abi_fn!(fn(*mut MfComObject, *mut *mut u8, *mut u32, *mut u32) -> i32);
    type FnBufUnlock = abi_fn!(fn(*mut MfComObject) -> i32);
    type FnBufSetLen = abi_fn!(fn(*mut MfComObject, u32) -> i32);
    type FnSmpAddBuf = abi_fn!(fn(*mut MfComObject, *mut MfComObject) -> i32);
    type FnSmpSetTime = abi_fn!(fn(*mut MfComObject, i64) -> i32);
    type FnSmpSetDur = abi_fn!(fn(*mut MfComObject, i64) -> i32);
    type FnSmpContig = abi_fn!(fn(*mut MfComObject, *mut *mut MfComObject) -> i32);

    type FnActActivate = abi_fn!(fn(*mut MfComObject, *const Guid, *mut *mut c_void) -> i32);
    type FnActShutdown = abi_fn!(fn(*mut MfComObject) -> i32);
    type FnMftGetLimits =
        abi_fn!(fn(*mut MfComObject, *mut u32, *mut u32, *mut u32, *mut u32) -> i32);
    type FnMftGetCount = abi_fn!(fn(*mut MfComObject, *mut u32, *mut u32) -> i32);
    type FnMftSetType = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32);
    type FnMftGetType = abi_fn!(fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32);
    type FnMftAvailType = abi_fn!(fn(*mut MfComObject, u32, u32, *mut *mut MfComObject) -> i32);
    type FnMftProcMsg = abi_fn!(fn(*mut MfComObject, u32, usize) -> i32);
    type FnMftProcIn = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32);
    type FnMftProcOut =
        abi_fn!(fn(*mut MfComObject, u32, u32, *mut MftOutputDataBuffer, *mut u32) -> i32);

    type FnSwAddStream = abi_fn!(fn(*mut MfComObject, *mut MfComObject, *mut u32) -> i32);
    type FnSwSetIn = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, *mut MfComObject) -> i32);
    type FnSwBegin = abi_fn!(fn(*mut MfComObject) -> i32);
    type FnSwWrite = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject) -> i32);
    type FnSwTick = abi_fn!(fn(*mut MfComObject, u32, i64) -> i32);
    type FnSwMarker = abi_fn!(fn(*mut MfComObject, u32, *mut c_void) -> i32);
    type FnSwFlush = abi_fn!(fn(*mut MfComObject, u32) -> i32);
    type FnSwFinalize = abi_fn!(fn(*mut MfComObject) -> i32);
    type FnSwStats = abi_fn!(fn(*mut MfComObject, u32, *mut MfSinkWriterStatistics) -> i32);

    type FnSrGetCurMt = abi_fn!(fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32);
    type FnSrReadSample = abi_fn!(
        fn(*mut MfComObject, u32, u32, *mut u32, *mut u32, *mut i64, *mut *mut MfComObject) -> i32
    );

    fn temp_test_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "al_mft_test_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    unsafe fn make_sample_with_bytes(
        platform: &MfPlatformState,
        bytes: &[u8],
        ts: i64,
    ) -> *mut MfComObject {
        let mut buf = ptr::null_mut();
        assert_eq!(
            platform.create_memory_buffer(bytes.len().max(1) as u32, &mut buf),
            S_OK
        );
        let buf_lock: FnBufLock = vslot(buf, 3);
        let buf_unlock: FnBufUnlock = vslot(buf, 4);
        let buf_set_len: FnBufSetLen = vslot(buf, 6);
        let mut p = ptr::null_mut();
        let mut max_len = 0;
        assert_eq!(buf_lock(buf, &mut p, &mut max_len, ptr::null_mut()), S_OK);
        if !bytes.is_empty() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
        }
        assert_eq!(buf_set_len(buf, bytes.len() as u32), S_OK);
        assert_eq!(buf_unlock(buf), S_OK);

        let mut smp = ptr::null_mut();
        assert_eq!(platform.create_sample(&mut smp), S_OK);
        let smp_add: FnSmpAddBuf = vslot(smp, 42);
        let smp_time: FnSmpSetTime = vslot(smp, 36);
        let smp_dur: FnSmpSetDur = vslot(smp, 38);
        assert_eq!(smp_add(smp, buf), S_OK);
        smp_time(smp, ts);
        smp_dur(smp, 100_000);
        let buf_rel: FnRelease = vslot(buf, 2);
        buf_rel(buf);
        smp
    }

    unsafe fn read_sample_bytes(smp: *mut MfComObject) -> Vec<u8> {
        let smp_contig: FnSmpContig = vslot(smp, 41);
        let mut buf = ptr::null_mut();
        assert_eq!(smp_contig(smp, &mut buf), S_OK);
        let buf_lock: FnBufLock = vslot(buf, 3);
        let buf_unlock: FnBufUnlock = vslot(buf, 4);
        let buf_rel: FnRelease = vslot(buf, 2);
        let mut p = ptr::null_mut();
        let mut cur_len = 0;
        assert_eq!(buf_lock(buf, &mut p, ptr::null_mut(), &mut cur_len), S_OK);
        let out = if cur_len == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(p, cur_len as usize).to_vec()
        };
        assert_eq!(buf_unlock(buf), S_OK);
        buf_rel(buf);
        out
    }

    fn crc8_flac(data: &[u8]) -> u8 {
        let mut crc = 0u8;
        for &b in data {
            crc ^= b;
            for _ in 0..8 {
                crc = if (crc & 0x80) != 0 {
                    (crc << 1) ^ 0x07
                } else {
                    crc << 1
                };
            }
        }
        crc
    }

    fn crc16_flac(data: &[u8]) -> u16 {
        let mut crc = 0u16;
        for &b in data {
            crc ^= u16::from(b) << 8;
            for _ in 0..8 {
                crc = if (crc & 0x8000) != 0 {
                    (crc << 1) ^ 0x8005
                } else {
                    crc << 1
                };
            }
        }
        crc
    }

    fn build_minimal_constant_flac(sample_rate: u32, channels: u16, sample_val: i16) -> Vec<u8> {
        // 192-sample constant 16-bit FLAC stream at 48000 Hz, 1 or 2 channels.
        let mut out = Vec::new();
        out.extend_from_slice(b"fLaC");
        // STREAMINFO (last=1, type=0, len=34)
        out.push(0x80);
        out.extend_from_slice(&[0x00, 0x00, 34]);
        let mut si = [0u8; 34];
        si[0..2].copy_from_slice(&192u16.to_be_bytes());
        si[2..4].copy_from_slice(&192u16.to_be_bytes());
        // sample_rate (20 bits) | (channels-1) (3 bits) | (bps-1) (5 bits) | total_samples (36 bits)
        let sr_bits = u64::from(sample_rate) << 44;
        let ch_bits = u64::from(channels - 1) << 41;
        let bps_bits = 15u64 << 36;
        let tot_bits = 192u64;
        let packed = sr_bits | ch_bits | bps_bits | tot_bits;
        si[10..18].copy_from_slice(&packed.to_be_bytes());
        out.extend_from_slice(&si);

        // Single FLAC frame: sync 0xFFF8, block_size=1 (192), sr_code=10 (48kHz=0xA), ch=(channels-1), bps=4 (16-bit)
        let frame_start = out.len();
        out.push(0xFF);
        out.push(0xF8);
        let sr_code: u8 = match sample_rate {
            44_100 => 0x09,
            _ => 0x0A,
        };
        out.push((0x01 << 4) | sr_code);
        out.push((((channels - 1) as u8) << 4) | (4 << 1));
        out.push(0x00); // frame index 0 (UTF-8)
        let crc8 = crc8_flac(&out[frame_start..]);
        out.push(crc8);
        // Subframes: CONSTANT (type 0b000000 << 1 = 0x00) + 16-bit big-endian sample value
        for _ in 0..channels {
            out.push(0x00);
            out.extend_from_slice(&sample_val.to_be_bytes());
        }
        let crc16 = crc16_flac(&out[frame_start..]);
        out.extend_from_slice(&crc16.to_be_bytes());
        out
    }

    #[test]
    fn mft_enum_ex_and_enum_discover_builtin_transforms_and_reject_unsupported() {
        let plat = MfPlatformState::new();
        unsafe {
            // 1. Audio effect category returns our PCM Converter/Resampler MFT.
            let mut acts: *mut *mut MfComObject = ptr::null_mut();
            let mut count = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_AUDIO_EFFECT,
                    MFT_ENUM_FLAG_ALL,
                    ptr::null(),
                    ptr::null(),
                    &mut acts,
                    &mut count,
                ),
                S_OK
            );
            assert_eq!(count, 1);
            assert!(!acts.is_null());
            let act = *acts;
            let get_guid: FnGetGuid = vslot(act, 10);
            let mut clsid = ZERO_GUID;
            assert_eq!(
                get_guid(act, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut clsid),
                S_OK
            );
            assert_eq!(clsid, CLSID_AL_PCM_CONVERTER_MFT);

            let get_str_len: FnGetStrLen = vslot(act, 11);
            let get_str: FnGetStr = vslot(act, 12);
            let mut name_len = 0;
            assert_eq!(
                get_str_len(act, &MFT_FRIENDLY_NAME_ATTRIBUTE, &mut name_len),
                S_OK
            );
            let mut buf = vec![0u16; name_len as usize + 1];
            assert_eq!(
                get_str(
                    act,
                    &MFT_FRIENDLY_NAME_ATTRIBUTE,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    ptr::null_mut()
                ),
                S_OK
            );
            let name = String::from_utf16_lossy(&buf[..name_len as usize]);
            assert!(name.contains("PCM"));

            // Activate -> IMFTransform
            let act_activate: FnActActivate = vslot(act, 33);
            let act_shutdown: FnActShutdown = vslot(act, 34);
            let mut mft_raw = ptr::null_mut();
            assert_eq!(act_activate(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
            assert!(!mft_raw.is_null());
            let mft: *mut MfComObject = mft_raw.cast();
            let mft_rel: FnRelease = vslot(mft, 2);
            assert_eq!(mft_rel(mft), 1);
            assert_eq!(act_shutdown(act), S_OK);

            let act_rel: FnRelease = vslot(act, 2);
            assert_eq!(act_rel(act), 0);
            mf_task_mem_free(acts.cast());

            // 2. Audio decoder category with FLAC filter returns FLAC decoder MFT.
            let flac_in = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_AUDIO,
                guid_subtype: MF_AUDIO_FORMAT_FLAC,
            };
            let mut flac_acts = ptr::null_mut();
            let mut flac_cnt = 0;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_AUDIO_DECODER,
                    MFT_ENUM_FLAG_SYNCMFT,
                    &flac_in,
                    ptr::null(),
                    &mut flac_acts,
                    &mut flac_cnt,
                ),
                S_OK
            );
            assert_eq!(flac_cnt, 1);
            let act_flac = *flac_acts;
            let get_guid_flac: FnGetGuid = vslot(act_flac, 10);
            assert_eq!(
                get_guid_flac(act_flac, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut clsid),
                S_OK
            );
            assert_eq!(clsid, CLSID_AL_FLAC_DECODER_MFT);
            let rel_flac: FnRelease = vslot(act_flac, 2);
            assert_eq!(rel_flac(act_flac), 0);
            mf_task_mem_free(flac_acts.cast());

            // 3. Built-in H.264, HEVC, and AV1 decoders are discovered; unsupported codecs (VP9) return empty list.
            let h264_in = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_H264,
            };
            let mut h264_acts = ptr::null_mut();
            let mut h264_cnt = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &h264_in,
                    ptr::null(),
                    &mut h264_acts,
                    &mut h264_cnt,
                ),
                S_OK
            );
            assert_eq!(h264_cnt, 1);
            let act_h264 = *h264_acts;
            let get_guid_h264: FnGetGuid = vslot(act_h264, 10);
            let mut h264_clsid = ZERO_GUID;
            assert_eq!(
                get_guid_h264(act_h264, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut h264_clsid),
                S_OK
            );
            assert_eq!(h264_clsid, CLSID_AL_H264_DECODER_MFT);
            let rel_h264: FnRelease = vslot(act_h264, 2);
            assert_eq!(rel_h264(act_h264), 0);
            mf_task_mem_free(h264_acts.cast());

            let hevc_in = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_HEVC,
            };
            let mut hevc_acts = ptr::null_mut();
            let mut hevc_cnt = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &hevc_in,
                    ptr::null(),
                    &mut hevc_acts,
                    &mut hevc_cnt,
                ),
                S_OK
            );
            assert_eq!(hevc_cnt, 1);
            let act_hevc = *hevc_acts;
            let get_guid_hevc: FnGetGuid = vslot(act_hevc, 10);
            let mut hevc_clsid = ZERO_GUID;
            assert_eq!(
                get_guid_hevc(act_hevc, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut hevc_clsid),
                S_OK
            );
            assert_eq!(hevc_clsid, CLSID_AL_HEVC_DECODER_MFT);
            let rel_hevc: FnRelease = vslot(act_hevc, 2);
            assert_eq!(rel_hevc(act_hevc), 0);
            mf_task_mem_free(hevc_acts.cast());

            let av1_in = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_AV01,
            };
            let mut av1_acts = ptr::null_mut();
            let mut av1_cnt = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &av1_in,
                    ptr::null(),
                    &mut av1_acts,
                    &mut av1_cnt,
                ),
                S_OK
            );
            assert_eq!(av1_cnt, 1);
            let act_av1 = *av1_acts;
            let get_guid_av1: FnGetGuid = vslot(act_av1, 10);
            let mut av1_clsid = ZERO_GUID;
            assert_eq!(
                get_guid_av1(act_av1, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut av1_clsid),
                S_OK
            );
            assert_eq!(av1_clsid, CLSID_AL_AV1_DECODER_MFT);
            let rel_av1: FnRelease = vslot(act_av1, 2);
            assert_eq!(rel_av1(act_av1), 0);
            mf_task_mem_free(av1_acts.cast());

            let vp9_in = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_VP90,
            };
            let mut vid_acts = 1usize as *mut *mut MfComObject;
            let mut vid_cnt = 99u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &vp9_in,
                    ptr::null(),
                    &mut vid_acts,
                    &mut vid_cnt,
                ),
                S_OK
            );
            assert_eq!(vid_cnt, 0);
            assert!(vid_acts.is_null());

            // 4. MFTEnum CLSID enumeration.
            let mut clsids: *mut Guid = ptr::null_mut();
            let mut n_clsids = 0u32;
            assert_eq!(
                mft_enum_with_platform(
                    ZERO_GUID,
                    MFT_ENUM_FLAG_ALL,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut clsids,
                    &mut n_clsids,
                ),
                S_OK
            );
            assert_eq!(n_clsids, 9);
            let clsid_slice = std::slice::from_raw_parts(clsids, n_clsids as usize);
            assert!(clsid_slice.contains(&CLSID_AL_PCM_CONVERTER_MFT));
            assert!(clsid_slice.contains(&CLSID_AL_FLAC_DECODER_MFT));
            assert!(clsid_slice.contains(&CLSID_AL_MP3_DECODER_MFT));
            assert!(clsid_slice.contains(&CLSID_AL_VORBIS_DECODER_MFT));
            assert!(clsid_slice.contains(&CLSID_AL_OPUS_DECODER_MFT));
            assert!(clsid_slice.contains(&CLSID_AL_AAC_DECODER_MFT));
            assert!(clsid_slice.contains(&CLSID_AL_H264_DECODER_MFT));
            assert!(clsid_slice.contains(&CLSID_AL_HEVC_DECODER_MFT));
            assert!(clsid_slice.contains(&CLSID_AL_AV1_DECODER_MFT));
            mf_task_mem_free(clsids.cast());
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn pcm_converter_mft_and_flac_decoder_mft_round_trip() {
        let plat = MfPlatformState::new();
        unsafe {
            // Activate PCM Converter MFT.
            let mut acts = ptr::null_mut();
            let mut count = 0;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_AUDIO_EFFECT,
                    MFT_ENUM_FLAG_ALL,
                    ptr::null(),
                    ptr::null(),
                    &mut acts,
                    &mut count,
                ),
                S_OK
            );
            let act = *acts;
            let act_activate: FnActActivate = vslot(act, 33);
            let mut mft_raw = ptr::null_mut();
            assert_eq!(act_activate(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
            let mft: *mut MfComObject = mft_raw.cast();

            let get_limits: FnMftGetLimits = vslot(mft, 3);
            let get_count: FnMftGetCount = vslot(mft, 4);
            let avail_in: FnMftAvailType = vslot(mft, 13);
            let set_in: FnMftSetType = vslot(mft, 15);
            let set_out: FnMftSetType = vslot(mft, 16);
            let get_in_cur: FnMftGetType = vslot(mft, 17);
            let get_out_cur: FnMftGetType = vslot(mft, 18);
            let proc_msg: FnMftProcMsg = vslot(mft, 23);
            let proc_in: FnMftProcIn = vslot(mft, 24);
            let proc_out: FnMftProcOut = vslot(mft, 25);

            let (mut imin, mut imax, mut omin, mut omax) = (0, 0, 0, 0);
            assert_eq!(
                get_limits(mft, &mut imin, &mut imax, &mut omin, &mut omax),
                S_OK
            );
            assert_eq!((imin, imax, omin, omax), (1, 1, 1, 1));
            let (mut cin, mut cout) = (0, 0);
            assert_eq!(get_count(mft, &mut cin, &mut cout), S_OK);
            assert_eq!((cin, cout), (1, 1));

            let mut avail_mt = ptr::null_mut();
            assert_eq!(avail_in(mft, 0, 0, &mut avail_mt), S_OK);
            let rel_mt: FnRelease = vslot(avail_mt, 2);
            rel_mt(avail_mt);
            assert_eq!(avail_in(mft, 0, 99, &mut avail_mt), MF_E_NO_MORE_TYPES);

            // Input: 16-bit mono PCM @ 24000 Hz. Output: Float32 stereo @ 48000 Hz.
            let mut in_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
            let set_guid: FnSetGuid = vslot(in_mt, 24);
            let set_u32: FnSetU32 = vslot(in_mt, 21);
            assert_eq!(
                set_guid(in_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(set_guid(in_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_PCM), S_OK);
            assert_eq!(set_u32(in_mt, &MF_MT_AUDIO_NUM_CHANNELS, 1), S_OK);
            assert_eq!(
                set_u32(in_mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, 24_000),
                S_OK
            );
            assert_eq!(set_u32(in_mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, 16), S_OK);

            let mut out_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut out_mt), S_OK);
            assert_eq!(
                set_guid(out_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(
                set_guid(out_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT),
                S_OK
            );
            assert_eq!(set_u32(out_mt, &MF_MT_AUDIO_NUM_CHANNELS, 2), S_OK);
            assert_eq!(
                set_u32(out_mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000),
                S_OK
            );
            assert_eq!(set_u32(out_mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, 32), S_OK);

            assert_eq!(set_in(mft, 0, in_mt, MFT_SET_TYPE_TEST_ONLY), S_OK);
            let mut cur_mt = ptr::null_mut();
            assert_eq!(get_in_cur(mft, 0, &mut cur_mt), MF_E_TRANSFORM_TYPE_NOT_SET);
            assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);
            assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);
            assert_eq!(get_in_cur(mft, 0, &mut cur_mt), S_OK);
            rel_mt(cur_mt);
            assert_eq!(get_out_cur(mft, 0, &mut cur_mt), S_OK);
            rel_mt(cur_mt);

            // Feed 4 mono 16-bit samples: [16384, 16384, -16384, -16384] -> 0.5, -0.5
            let mut pcm_in = Vec::new();
            for s in [16384i16, 16384, -16384, -16384] {
                pcm_in.extend_from_slice(&s.to_le_bytes());
            }
            let in_smp = make_sample_with_bytes(&plat, &pcm_in, 50_000);
            assert_eq!(proc_msg(mft, MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0), S_OK);
            assert_eq!(proc_in(mft, 0, in_smp, 0), S_OK);
            assert_eq!(proc_in(mft, 0, in_smp, 0), MF_E_NOTACCEPTING);

            let mut out_buf = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            let mut status = 0;
            assert_eq!(proc_out(mft, 0, 1, &mut out_buf, &mut status), S_OK);
            assert!(!out_buf.p_sample.is_null());
            let out_bytes = read_sample_bytes(out_buf.p_sample);
            // 4 mono @ 24k -> 8 stereo frames @ 48k -> 16 f32s = 64 bytes.
            assert_eq!(out_bytes.len(), 64);
            let f0 = f32::from_le_bytes(out_bytes[0..4].try_into().unwrap());
            let f1 = f32::from_le_bytes(out_bytes[4..8].try_into().unwrap());
            assert!((f0 - 0.5).abs() < 1e-4);
            assert!((f1 - 0.5).abs() < 1e-4);

            let smp_rel: FnRelease = vslot(in_smp, 2);
            smp_rel(in_smp);
            smp_rel(out_buf.p_sample);
            rel_mt(in_mt);
            rel_mt(out_mt);
            let mft_rel: FnRelease = vslot(mft, 2);
            mft_rel(mft);
            let act_rel: FnRelease = vslot(act, 2);
            act_rel(act);
            mf_task_mem_free(acts.cast());

            // Now test FLAC Decoder MFT with a real constant FLAC stream.
            let flac_bytes = build_minimal_constant_flac(48_000, 2, 12_345);
            let flac_filter = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_AUDIO,
                guid_subtype: MF_AUDIO_FORMAT_FLAC,
            };
            let mut flac_acts = ptr::null_mut();
            let mut flac_cnt = 0;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_AUDIO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &flac_filter,
                    ptr::null(),
                    &mut flac_acts,
                    &mut flac_cnt,
                ),
                S_OK
            );
            assert_eq!(flac_cnt, 1);
            let act_f = *flac_acts;
            let act_f_act: FnActActivate = vslot(act_f, 33);
            let mut fmft_raw = ptr::null_mut();
            assert_eq!(act_f_act(act_f, &IID_IMF_TRANSFORM, &mut fmft_raw), S_OK);
            let fmft: *mut MfComObject = fmft_raw.cast();

            let mut fin_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut fin_mt), S_OK);
            assert_eq!(
                set_guid(fin_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(
                set_guid(fin_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLAC),
                S_OK
            );
            let set_blob: FnSetBlob = vslot(fin_mt, 26);
            assert_eq!(
                set_blob(fin_mt, &MF_MT_USER_DATA, flac_bytes.as_ptr(), 42),
                S_OK
            );
            let fset_in: FnMftSetType = vslot(fmft, 15);
            let favail_out: FnMftAvailType = vslot(fmft, 14);
            let fset_out: FnMftSetType = vslot(fmft, 16);
            let fproc_in: FnMftProcIn = vslot(fmft, 24);
            let fproc_out: FnMftProcOut = vslot(fmft, 25);

            assert_eq!(fset_in(fmft, 0, fin_mt, 0), S_OK);
            let mut fout_mt = ptr::null_mut();
            assert_eq!(favail_out(fmft, 0, 0, &mut fout_mt), S_OK);
            assert_eq!(fset_out(fmft, 0, fout_mt, 0), S_OK);

            let fsmp = make_sample_with_bytes(&plat, &flac_bytes, 0);
            assert_eq!(fproc_in(fmft, 0, fsmp, 0), S_OK);
            let mut fout_buf = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            assert_eq!(fproc_out(fmft, 0, 1, &mut fout_buf, &mut status), S_OK);
            let dec_pcm = read_sample_bytes(fout_buf.p_sample);
            // 192 stereo 16-bit samples = 768 bytes, all 12_345.
            assert_eq!(dec_pcm.len(), 192 * 2 * 2);
            assert_eq!(i16::from_le_bytes([dec_pcm[0], dec_pcm[1]]), 12_345);
            assert_eq!(i16::from_le_bytes([dec_pcm[766], dec_pcm[767]]), 12_345);

            smp_rel(fsmp);
            smp_rel(fout_buf.p_sample);
            rel_mt(fin_mt);
            rel_mt(fout_mt);
            mft_rel(fmft);
            act_rel(act_f);
            mf_task_mem_free(flac_acts.cast());

            // 3. MP3 Decoder MFT enumeration, activation, and silence frame decode.
            let mp3_filter = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_AUDIO,
                guid_subtype: MF_AUDIO_FORMAT_MP3,
            };
            let mut mp3_acts = ptr::null_mut();
            let mut mp3_cnt = 0;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_AUDIO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &mp3_filter,
                    ptr::null(),
                    &mut mp3_acts,
                    &mut mp3_cnt,
                ),
                S_OK
            );
            assert_eq!(mp3_cnt, 1);
            let act_m = *mp3_acts;
            let act_m_act: FnActActivate = vslot(act_m, 33);
            let mut mmft_raw = ptr::null_mut();
            assert_eq!(act_m_act(act_m, &IID_IMF_TRANSFORM, &mut mmft_raw), S_OK);
            let mmft: *mut MfComObject = mmft_raw.cast();

            let mut min_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut min_mt), S_OK);
            assert_eq!(
                set_guid(min_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(set_guid(min_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_MP3), S_OK);
            let set_u32_m: unsafe extern "win64" fn(*mut MfComObject, *const Guid, u32) -> i32 =
                vslot(min_mt, 21);
            assert_eq!(set_u32_m(min_mt, &MF_MT_AUDIO_NUM_CHANNELS, 2), S_OK);
            assert_eq!(
                set_u32_m(min_mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, 44_100),
                S_OK
            );

            let mset_in: FnMftSetType = vslot(mmft, 15);
            let mavail_out: FnMftAvailType = vslot(mmft, 14);
            let mset_out: FnMftSetType = vslot(mmft, 16);
            let mproc_in: FnMftProcIn = vslot(mmft, 24);
            let mproc_out: FnMftProcOut = vslot(mmft, 25);

            assert_eq!(mset_in(mmft, 0, min_mt, 0), S_OK);
            let mut mout_mt = ptr::null_mut();
            assert_eq!(mavail_out(mmft, 0, 0, &mut mout_mt), S_OK);
            assert_eq!(mset_out(mmft, 0, mout_mt, 0), S_OK);

            let mut silent_mp3 = vec![0u8; 417];
            // MPEG-1 Layer III 128 kbps 44.1 kHz stereo (no CRC, 32-byte zero side info).
            silent_mp3[0..4].copy_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
            let msmp = make_sample_with_bytes(&plat, &silent_mp3, 0);
            assert_eq!(mproc_in(mmft, 0, msmp, 0), S_OK);
            let mut mout_buf = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            assert_eq!(mproc_out(mmft, 0, 1, &mut mout_buf, &mut status), S_OK);
            let mp3_pcm = read_sample_bytes(mout_buf.p_sample);
            assert_eq!(mp3_pcm.len(), 1152 * 2 * 2);

            smp_rel(msmp);
            smp_rel(mout_buf.p_sample);
            rel_mt(min_mt);
            rel_mt(mout_mt);
            mft_rel(mmft);
            act_rel(act_m);
            mf_task_mem_free(mp3_acts.cast());

            // 4. Vorbis Decoder MFT enumeration, activation, and 2-packet overlap-add decode.
            let (vid, vcmt, vsetup) =
                crate::mfplat_vorbis::tests::build_test_vorbis_headers(2, 44_100, 6, 8, true);
            let v_user_data =
                crate::mfplat_vorbis::pack_vorbis_xiph_headers(&vid, &vcmt, &vsetup).unwrap();
            let vp0 = crate::mfplat_vorbis::tests::build_test_vorbis_audio_packet(
                false, false, false, 2, false,
            );
            let vp1 = crate::mfplat_vorbis::tests::build_test_vorbis_audio_packet(
                true, false, true, 2, false,
            );

            let vorb_filter = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_AUDIO,
                guid_subtype: MF_AUDIO_FORMAT_VORBIS,
            };
            let mut vorb_acts = ptr::null_mut();
            let mut vorb_cnt = 0;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_AUDIO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &vorb_filter,
                    ptr::null(),
                    &mut vorb_acts,
                    &mut vorb_cnt,
                ),
                S_OK
            );
            assert_eq!(vorb_cnt, 1);
            let act_v = *vorb_acts;
            let get_v_clsid: FnGetGuid = vslot(act_v, 10);
            let mut v_clsid = ZERO_GUID;
            assert_eq!(
                get_v_clsid(act_v, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut v_clsid),
                S_OK
            );
            assert_eq!(v_clsid, CLSID_AL_VORBIS_DECODER_MFT);

            let act_v_act: FnActActivate = vslot(act_v, 33);
            let mut vmft_raw = ptr::null_mut();
            assert_eq!(act_v_act(act_v, &IID_IMF_TRANSFORM, &mut vmft_raw), S_OK);
            let vmft: *mut MfComObject = vmft_raw.cast();

            let mut vin_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut vin_mt), S_OK);
            assert_eq!(
                set_guid(vin_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(
                set_guid(vin_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_VORBIS),
                S_OK
            );
            let set_u32_v: FnSetU32 = vslot(vin_mt, 21);
            assert_eq!(set_u32_v(vin_mt, &MF_MT_AUDIO_NUM_CHANNELS, 2), S_OK);
            assert_eq!(
                set_u32_v(vin_mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, 44_100),
                S_OK
            );
            assert_eq!(
                set_blob(
                    vin_mt,
                    &MF_MT_USER_DATA,
                    v_user_data.as_ptr(),
                    v_user_data.len() as u32
                ),
                S_OK
            );

            let vset_in: FnMftSetType = vslot(vmft, 15);
            let vavail_out: FnMftAvailType = vslot(vmft, 14);
            let vset_out: FnMftSetType = vslot(vmft, 16);
            let vproc_msg: FnMftProcMsg = vslot(vmft, 23);
            let vproc_in: FnMftProcIn = vslot(vmft, 24);
            let vproc_out: FnMftProcOut = vslot(vmft, 25);

            assert_eq!(vset_in(vmft, 0, vin_mt, 0), S_OK);
            let mut vout_mt = ptr::null_mut();
            assert_eq!(vavail_out(vmft, 0, 0, &mut vout_mt), S_OK);
            assert_eq!(vset_out(vmft, 0, vout_mt, 0), S_OK);

            // Packet 0 primes overlap-add -> ProcessOutput needs more input.
            let vsmp0 = make_sample_with_bytes(&plat, &vp0, 0);
            assert_eq!(vproc_in(vmft, 0, vsmp0, 0), S_OK);
            let mut vout_buf = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            assert_eq!(
                vproc_out(vmft, 0, 1, &mut vout_buf, &mut status),
                MF_E_TRANSFORM_NEED_MORE_INPUT
            );

            // Packet 1 produces 80 stereo 16-bit frames (320 bytes).
            let vsmp1 = make_sample_with_bytes(&plat, &vp1, 0);
            assert_eq!(vproc_in(vmft, 0, vsmp1, 0), S_OK);
            assert_eq!(vproc_out(vmft, 0, 1, &mut vout_buf, &mut status), S_OK);
            let vorb_pcm = read_sample_bytes(vout_buf.p_sample);
            assert_eq!(vorb_pcm.len(), 80 * 2 * 2);
            assert!(vorb_pcm.iter().any(|&b| b != 0));
            assert_eq!(vproc_msg(vmft, MFT_MESSAGE_COMMAND_FLUSH, 0), S_OK);

            smp_rel(vsmp0);
            smp_rel(vsmp1);
            smp_rel(vout_buf.p_sample);
            rel_mt(vin_mt);
            rel_mt(vout_mt);
            mft_rel(vmft);
            act_rel(act_v);
            mf_task_mem_free(vorb_acts.cast());

            // 5. AAC-LC Decoder MFT enumeration, HEAACWAVEINFO + raw ASC + ADTS decode, and flush.
            let aac_blk = crate::mfplat_aac::tests::build_synthetic_aac_raw_block(
                true, false, 175, 10, 20, false,
            );
            let aac_adts = crate::mfplat_aac::tests::encode_adts_frame(3, 2, true, &aac_blk);
            let mut heaac_ud = [0u8; 14];
            heaac_ud[12] = 0x11;
            heaac_ud[13] = 0x90; // 48kHz stereo AAC-LC ASC

            let aac_filter = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_AUDIO,
                guid_subtype: MF_AUDIO_FORMAT_AAC,
            };
            let mut aac_acts = ptr::null_mut();
            let mut aac_cnt = 0;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_AUDIO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &aac_filter,
                    ptr::null(),
                    &mut aac_acts,
                    &mut aac_cnt,
                ),
                S_OK
            );
            assert_eq!(aac_cnt, 1);
            let act_a = *aac_acts;
            let get_a_clsid: FnGetGuid = vslot(act_a, 10);
            let mut a_clsid = ZERO_GUID;
            assert_eq!(
                get_a_clsid(act_a, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut a_clsid),
                S_OK
            );
            assert_eq!(a_clsid, CLSID_AL_AAC_DECODER_MFT);

            let act_a_act: FnActActivate = vslot(act_a, 33);
            let mut amft_raw = ptr::null_mut();
            assert_eq!(act_a_act(act_a, &IID_IMF_TRANSFORM, &mut amft_raw), S_OK);
            let amft: *mut MfComObject = amft_raw.cast();

            let mut ain_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut ain_mt), S_OK);
            assert_eq!(
                set_guid(ain_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(set_guid(ain_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_AAC), S_OK);
            assert_eq!(
                set_blob(
                    ain_mt,
                    &MF_MT_USER_DATA,
                    heaac_ud.as_ptr(),
                    heaac_ud.len() as u32
                ),
                S_OK
            );

            let aset_in: FnMftSetType = vslot(amft, 15);
            let aavail_out: FnMftAvailType = vslot(amft, 14);
            let aset_out: FnMftSetType = vslot(amft, 16);
            let aproc_msg: FnMftProcMsg = vslot(amft, 23);
            let aproc_in: FnMftProcIn = vslot(amft, 24);
            let aproc_out: FnMftProcOut = vslot(amft, 25);

            assert_eq!(aset_in(amft, 0, ain_mt, 0), S_OK);
            // Output type index 1 = Float32
            let mut aout_mt = ptr::null_mut();
            assert_eq!(aavail_out(amft, 0, 1, &mut aout_mt), S_OK);
            assert_eq!(aset_out(amft, 0, aout_mt, 0), S_OK);

            // Raw AAC block input
            let asmp_raw = make_sample_with_bytes(&plat, &aac_blk, 0);
            assert_eq!(aproc_in(amft, 0, asmp_raw, 0), S_OK);
            let mut aout_buf = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            assert_eq!(aproc_out(amft, 0, 1, &mut aout_buf, &mut status), S_OK);
            let aac_f32 = read_sample_bytes(aout_buf.p_sample);
            assert_eq!(aac_f32.len(), 1024 * 2 * 4);
            assert!(aac_f32.iter().any(|&b| b != 0));
            smp_rel(aout_buf.p_sample);

            // Flush & ADTS-framed input via MEDIASUBTYPE_RAW_AAC1
            assert_eq!(aproc_msg(amft, MFT_MESSAGE_COMMAND_FLUSH, 0), S_OK);
            assert_eq!(
                set_guid(ain_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_RAW_AAC1),
                S_OK
            );
            assert_eq!(aset_in(amft, 0, ain_mt, 0), S_OK);
            let mut aout_i16_mt = ptr::null_mut();
            assert_eq!(aavail_out(amft, 0, 0, &mut aout_i16_mt), S_OK);
            assert_eq!(aset_out(amft, 0, aout_i16_mt, 0), S_OK);
            rel_mt(aout_i16_mt);

            let asmp_adts = make_sample_with_bytes(&plat, &aac_adts, 0);
            assert_eq!(aproc_in(amft, 0, asmp_adts, 0), S_OK);
            aout_buf.p_sample = ptr::null_mut();
            assert_eq!(aproc_out(amft, 0, 1, &mut aout_buf, &mut status), S_OK);
            let aac_i16 = read_sample_bytes(aout_buf.p_sample);
            assert_eq!(aac_i16.len(), 1024 * 2 * 2);
            assert!(aac_i16.iter().any(|&b| b != 0));

            smp_rel(asmp_raw);
            smp_rel(asmp_adts);
            smp_rel(aout_buf.p_sample);
            rel_mt(ain_mt);
            rel_mt(aout_mt);
            mft_rel(amft);
            act_rel(act_a);
            mf_task_mem_free(aac_acts.cast());
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn sink_writer_wav_and_y4m_round_trip_and_sandbox_and_codec_rejection() {
        let dir = temp_test_dir("sink_writer");
        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root("C:\\", &dir).expect("mount C:");
        let plat = MfPlatformState::new();

        unsafe {
            // 1. Sandbox path rejection & compressed codec rejection.
            let escape_url: Vec<u16> = "C:\\..\\escape.wav\0".encode_utf16().collect();
            let mut bad_sw = ptr::null_mut();
            assert_eq!(
                create_sink_writer_from_url_with_platform(
                    &plat,
                    Some(&vfs),
                    escape_url.as_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut bad_sw,
                ),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );
            assert!(bad_sw.is_null());

            let http_url: Vec<u16> = "https://example.com/out.wav\0".encode_utf16().collect();
            assert_eq!(
                create_sink_writer_from_url_with_platform(
                    &plat,
                    Some(&vfs),
                    http_url.as_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut bad_sw,
                ),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );

            // Compressed subtype rejection (H.264 & AAC -> MF_E_TOPO_CODEC_NOT_FOUND).
            let mut mem_sink = ptr::null_mut();
            assert_eq!(create_memory_media_sink(&plat, &mut mem_sink), S_OK);
            let mut sw_comp_raw = ptr::null_mut();
            assert_eq!(
                create_sink_writer_from_media_sink_with_platform(
                    &plat,
                    mem_sink.cast(),
                    ptr::null_mut(),
                    &mut sw_comp_raw,
                ),
                S_OK
            );
            let sw_comp: *mut MfComObject = sw_comp_raw.cast();
            let mut h264_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut h264_mt), S_OK);
            let set_guid: FnSetGuid = vslot(h264_mt, 24);
            let set_u32: FnSetU32 = vslot(h264_mt, 21);
            let set_u64: FnSetU64 = vslot(h264_mt, 22);
            assert_eq!(
                set_guid(h264_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO),
                S_OK
            );
            assert_eq!(
                set_guid(h264_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_H264),
                S_OK
            );
            let sw_add: FnSwAddStream = vslot(sw_comp, 3);
            let mut idx = 0;
            assert_eq!(
                sw_add(sw_comp, h264_mt, &mut idx),
                MF_E_TOPO_CODEC_NOT_FOUND
            );
            let rel: FnRelease = vslot(h264_mt, 2);
            rel(h264_mt);
            rel(sw_comp);
            rel(mem_sink);

            // 2. Write uncompressed WAV via IMFSinkWriter (Float32 input -> PCM16 target) and read back via IMFSourceReader!
            let wav_url: Vec<u16> = "C:\\out_audio.wav\0".encode_utf16().collect();
            let mut sw_wav_raw = ptr::null_mut();
            assert_eq!(
                create_sink_writer_from_url_with_platform(
                    &plat,
                    Some(&vfs),
                    wav_url.as_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut sw_wav_raw,
                ),
                S_OK
            );
            let sw_wav: *mut MfComObject = sw_wav_raw.cast();

            let mut target_wav_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut target_wav_mt), S_OK);
            assert_eq!(
                set_guid(target_wav_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(
                set_guid(target_wav_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_PCM),
                S_OK
            );
            assert_eq!(set_u32(target_wav_mt, &MF_MT_AUDIO_NUM_CHANNELS, 2), S_OK);
            assert_eq!(
                set_u32(target_wav_mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000),
                S_OK
            );
            assert_eq!(
                set_u32(target_wav_mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, 16),
                S_OK
            );

            let mut input_f32_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut input_f32_mt), S_OK);
            assert_eq!(
                set_guid(input_f32_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(
                set_guid(input_f32_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT),
                S_OK
            );
            assert_eq!(set_u32(input_f32_mt, &MF_MT_AUDIO_NUM_CHANNELS, 2), S_OK);
            assert_eq!(
                set_u32(input_f32_mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000),
                S_OK
            );
            assert_eq!(
                set_u32(input_f32_mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, 32),
                S_OK
            );

            let add_stream: FnSwAddStream = vslot(sw_wav, 3);
            let set_in: FnSwSetIn = vslot(sw_wav, 4);
            let begin: FnSwBegin = vslot(sw_wav, 5);
            let write_smp: FnSwWrite = vslot(sw_wav, 6);
            let send_tick: FnSwTick = vslot(sw_wav, 7);
            let marker: FnSwMarker = vslot(sw_wav, 8);
            let flush: FnSwFlush = vslot(sw_wav, 10);
            let finalize: FnSwFinalize = vslot(sw_wav, 11);
            let get_stats: FnSwStats = vslot(sw_wav, 13);

            let mut sidx = 99;
            assert_eq!(add_stream(sw_wav, target_wav_mt, &mut sidx), S_OK);
            assert_eq!(sidx, 0);
            assert_eq!(set_in(sw_wav, 0, input_f32_mt, ptr::null_mut()), S_OK);
            assert_eq!(begin(sw_wav), S_OK);

            let mut f32_payload = Vec::new();
            for v in [0.5f32, -0.5f32, 0.25f32, -0.25f32] {
                f32_payload.extend_from_slice(&v.to_le_bytes());
            }
            let smp_wav = make_sample_with_bytes(&plat, &f32_payload, 10_000);
            assert_eq!(write_smp(sw_wav, 0, smp_wav), S_OK);
            assert_eq!(send_tick(sw_wav, 0, 20_000), S_OK);
            assert_eq!(marker(sw_wav, 0, ptr::null_mut()), S_OK);
            assert_eq!(flush(sw_wav, 0), S_OK);

            let mut stats = MfSinkWriterStatistics {
                cb: size_of::<MfSinkWriterStatistics>() as u32,
                ..Default::default()
            };
            assert_eq!(get_stats(sw_wav, 0, &mut stats), S_OK);
            assert_eq!(stats.qw_num_samples_received, 1);
            assert_eq!(stats.qw_num_stream_ticks_received, 1);
            assert_eq!(stats.qw_byte_count_processed, 8); // 2 stereo 16-bit frames = 8 bytes

            assert_eq!(finalize(sw_wav), S_OK);
            rel(smp_wav);
            rel(target_wav_mt);
            rel(input_f32_mt);
            rel(sw_wav);

            // Read back written WAV via BOTH MFCreateSourceReaderFromURL and MFCreateFile + MFCreateSourceReaderFromByteStream!
            let mut sr_url_raw = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &plat,
                    Some(&vfs),
                    wav_url.as_ptr(),
                    ptr::null_mut(),
                    &mut sr_url_raw,
                ),
                S_OK
            );
            let sr_url: *mut MfComObject = sr_url_raw.cast();
            let sr_read: FnSrReadSample = vslot(sr_url, 9);
            let mut act_s = 0;
            let mut flgs = 0;
            let mut ts = 0;
            let mut read_smp = ptr::null_mut();
            assert_eq!(
                sr_read(
                    sr_url,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    0,
                    &mut act_s,
                    &mut flgs,
                    &mut ts,
                    &mut read_smp
                ),
                S_OK
            );
            let decoded_wav = read_sample_bytes(read_smp);
            assert_eq!(decoded_wav.len(), 8);
            assert_eq!(i16::from_le_bytes([decoded_wav[0], decoded_wav[1]]), 16_384);
            assert_eq!(
                i16::from_le_bytes([decoded_wav[2], decoded_wav[3]]),
                -16_384
            );
            rel(read_smp);
            rel(sr_url);

            // Parity check with MFCreateFile -> MFCreateSourceReaderFromByteStream:
            let mut bs_raw = ptr::null_mut();
            assert_eq!(
                create_file_with_platform(
                    &plat,
                    Some(&vfs),
                    MF_ACCESSMODE_READ,
                    MF_OPENMODE_FAIL_IF_NOT_EXIST,
                    0,
                    wav_url.as_ptr(),
                    &mut bs_raw,
                ),
                S_OK
            );
            let mut sr_bs_raw = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_byte_stream_with_platform(
                    &plat,
                    bs_raw,
                    ptr::null_mut(),
                    &mut sr_bs_raw,
                ),
                S_OK
            );
            let sr_bs: *mut MfComObject = sr_bs_raw.cast();
            let sr_bs_read: FnSrReadSample = vslot(sr_bs, 9);
            let mut read_smp2 = ptr::null_mut();
            assert_eq!(
                sr_bs_read(
                    sr_bs,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    0,
                    &mut act_s,
                    &mut flgs,
                    &mut ts,
                    &mut read_smp2
                ),
                S_OK
            );
            assert_eq!(read_sample_bytes(read_smp2), decoded_wav);
            rel(read_smp2);
            rel(sr_bs);
            rel(bs_raw.cast());

            // 3. Write uncompressed Y4M via IMFSinkWriter and read back via IMFSourceReader!
            let y4m_url: Vec<u16> = "C:\\out_video.y4m\0".encode_utf16().collect();
            let mut sw_y4m_raw = ptr::null_mut();
            assert_eq!(
                create_sink_writer_from_url_with_platform(
                    &plat,
                    Some(&vfs),
                    y4m_url.as_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut sw_y4m_raw,
                ),
                S_OK
            );
            let sw_y4m: *mut MfComObject = sw_y4m_raw.cast();
            let mut y4m_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut y4m_mt), S_OK);
            assert_eq!(
                set_guid(y4m_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO),
                S_OK
            );
            assert_eq!(
                set_guid(y4m_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_I420),
                S_OK
            );
            assert_eq!(
                set_u64(y4m_mt, &MF_MT_FRAME_SIZE, (4u64 << 32) | 4u64),
                S_OK
            );
            assert_eq!(
                set_u64(y4m_mt, &MF_MT_FRAME_RATE, (24u64 << 32) | 1u64),
                S_OK
            );

            assert_eq!(add_stream(sw_y4m, y4m_mt, &mut sidx), S_OK);
            assert_eq!(set_in(sw_y4m, 0, y4m_mt, ptr::null_mut()), S_OK);
            assert_eq!(begin(sw_y4m), S_OK);

            let frame0 = vec![0xAAu8; 4 * 4 * 3 / 2];
            let frame1 = vec![0x55u8; 4 * 4 * 3 / 2];
            let s0 = make_sample_with_bytes(&plat, &frame0, 0);
            let s1 = make_sample_with_bytes(&plat, &frame1, 416_666);
            assert_eq!(write_smp(sw_y4m, 0, s0), S_OK);
            assert_eq!(write_smp(sw_y4m, 0, s1), S_OK);
            assert_eq!(finalize(sw_y4m), S_OK);
            rel(s0);
            rel(s1);
            rel(y4m_mt);
            rel(sw_y4m);

            let mut sr_y4m_raw = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &plat,
                    Some(&vfs),
                    y4m_url.as_ptr(),
                    ptr::null_mut(),
                    &mut sr_y4m_raw,
                ),
                S_OK
            );
            let sr_y4m: *mut MfComObject = sr_y4m_raw.cast();
            let sr_y4m_mt: FnSrGetCurMt = vslot(sr_y4m, 6);
            let mut got_mt = ptr::null_mut();
            assert_eq!(
                sr_y4m_mt(sr_y4m, MF_SOURCE_READER_FIRST_VIDEO_STREAM, &mut got_mt),
                S_OK
            );
            let get_u64: FnGetU64 = vslot(got_mt, 8);
            let mut fsz = 0;
            assert_eq!(get_u64(got_mt, &MF_MT_FRAME_SIZE, &mut fsz), S_OK);
            assert_eq!(fsz, (4u64 << 32) | 4u64);
            rel(got_mt);

            let sr_y4m_read: FnSrReadSample = vslot(sr_y4m, 9);
            let mut y_smp0 = ptr::null_mut();
            assert_eq!(
                sr_y4m_read(
                    sr_y4m,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    0,
                    &mut act_s,
                    &mut flgs,
                    &mut ts,
                    &mut y_smp0
                ),
                S_OK
            );
            assert_eq!(read_sample_bytes(y_smp0), frame0);
            rel(y_smp0);

            let mut y_smp1 = ptr::null_mut();
            assert_eq!(
                sr_y4m_read(
                    sr_y4m,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    0,
                    &mut act_s,
                    &mut flgs,
                    &mut ts,
                    &mut y_smp1
                ),
                S_OK
            );
            assert_eq!(read_sample_bytes(y_smp1), frame1);
            rel(y_smp1);

            let mut y_eos = ptr::null_mut();
            assert_eq!(
                sr_y4m_read(
                    sr_y4m,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    0,
                    &mut act_s,
                    &mut flgs,
                    &mut ts,
                    &mut y_eos
                ),
                S_OK
            );
            assert_eq!(
                flgs & MF_SOURCE_READERF_ENDOFSTREAM,
                MF_SOURCE_READERF_ENDOFSTREAM
            );
            assert!(y_eos.is_null());
            rel(sr_y4m);
        }

        assert_eq!(plat.active_object_count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pcm_8_16_24_32_float_conversions_and_sink_writer_bytestream_parity() {
        // Verify 8-bit, 16-bit, 24-bit, 32-bit PCM <-> Float32 and stereo -> mono downmix.
        let src_f32_stereo = PcmAudioFormat {
            encoding: PcmSampleEncoding::F32,
            channels: 2,
            sample_rate: 48_000,
        };
        let input_f32: Vec<u8> = [0.5f32, -0.5, 0.25, 0.75]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        for enc in [
            PcmSampleEncoding::U8,
            PcmSampleEncoding::I16,
            PcmSampleEncoding::I24,
            PcmSampleEncoding::I32,
        ] {
            let dst_fmt = PcmAudioFormat {
                encoding: enc,
                channels: 1,
                sample_rate: 48_000,
            };
            let converted = convert_pcm_bytes(&input_f32, src_f32_stereo, dst_fmt).unwrap();
            assert_eq!(converted.len(), 2 * enc.bytes_per_sample());
            let back_f32 = convert_pcm_bytes(
                &converted,
                dst_fmt,
                PcmAudioFormat {
                    encoding: PcmSampleEncoding::F32,
                    channels: 1,
                    sample_rate: 48_000,
                },
            )
            .unwrap();
            let v0 = f32::from_le_bytes(back_f32[0..4].try_into().unwrap());
            let v1 = f32::from_le_bytes(back_f32[4..8].try_into().unwrap());
            assert!(v0.abs() < 0.02, "expected mono avg ~0.0, got {v0}");
            assert!((v1 - 0.5).abs() < 0.02, "expected mono avg ~0.5, got {v1}");
        }

        // Verify SinkWriter writing into a writable IMFByteStream -> SourceReaderFromByteStream parity.
        let plat = MfPlatformState::new();
        let bs = Arc::new(MfByteStreamState::new_writable(Vec::new(), None));
        let bs_obj = alloc_mf_com(
            MfComPayload::ByteStream(Arc::clone(&bs)),
            Some(plat.tracker_arc()),
        );
        unsafe {
            let mut sw_raw = ptr::null_mut();
            assert_eq!(
                create_sink_writer_from_url_with_platform(
                    &plat,
                    None,
                    ptr::null(),
                    bs_obj.cast(),
                    ptr::null_mut(),
                    &mut sw_raw,
                ),
                S_OK
            );
            let sw: *mut MfComObject = sw_raw.cast();
            let mut mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut mt), S_OK);
            let set_guid: FnSetGuid = vslot(mt, 24);
            let set_u32: FnSetU32 = vslot(mt, 21);
            assert_eq!(set_guid(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
            assert_eq!(set_guid(mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_PCM), S_OK);
            assert_eq!(set_u32(mt, &MF_MT_AUDIO_NUM_CHANNELS, 1), S_OK);
            assert_eq!(set_u32(mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, 44_100), S_OK);
            assert_eq!(set_u32(mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, 24), S_OK);

            let add_stream: FnSwAddStream = vslot(sw, 3);
            let set_in: FnSwSetIn = vslot(sw, 4);
            let begin: FnSwBegin = vslot(sw, 5);
            let write_smp: FnSwWrite = vslot(sw, 6);
            let finalize: FnSwFinalize = vslot(sw, 11);
            let mut sidx = 0;
            assert_eq!(add_stream(sw, mt, &mut sidx), S_OK);
            assert_eq!(set_in(sw, 0, mt, ptr::null_mut()), S_OK);
            assert_eq!(begin(sw), S_OK);

            let pcm24 = vec![0x00u8, 0x00, 0x40, 0x00, 0x00, 0xC0];
            let smp = make_sample_with_bytes(&plat, &pcm24, 0);
            assert_eq!(write_smp(sw, 0, smp), S_OK);
            assert_eq!(finalize(sw), S_OK);

            let rel: FnRelease = vslot(smp, 2);
            rel(smp);
            rel(mt);
            rel(sw);

            // Now read back directly from the same IMFByteStream via MFCreateSourceReaderFromByteStream!
            let mut sr_raw = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_byte_stream_with_platform(
                    &plat,
                    bs_obj.cast(),
                    ptr::null_mut(),
                    &mut sr_raw,
                ),
                S_OK
            );
            let sr: *mut MfComObject = sr_raw.cast();
            let sr_read: FnSrReadSample = vslot(sr, 9);
            let (mut act, mut flgs, mut ts) = (0, 0, 0);
            let mut out_smp = ptr::null_mut();
            assert_eq!(
                sr_read(
                    sr,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    0,
                    &mut act,
                    &mut flgs,
                    &mut ts,
                    &mut out_smp
                ),
                S_OK
            );
            assert_eq!(read_sample_bytes(out_smp), pcm24);
            rel(out_smp);
            rel(sr);
            rel(bs_obj);
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn opus_decoder_mft_and_source_reader_end_to_end() {
        let plat = Arc::new(MfPlatformState::new());
        unsafe {
            let filter = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_AUDIO,
                guid_subtype: MF_AUDIO_FORMAT_OPUS,
            };
            let mut acts = ptr::null_mut();
            let mut cnt = 0;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_AUDIO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &filter,
                    ptr::null(),
                    &mut acts,
                    &mut cnt,
                ),
                S_OK
            );
            assert_eq!(cnt, 1);
            let act = *acts;
            let get_clsid: FnGetGuid = vslot(act, 10);
            let mut clsid = ZERO_GUID;
            assert_eq!(
                get_clsid(act, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut clsid),
                S_OK
            );
            assert_eq!(clsid, CLSID_AL_OPUS_DECODER_MFT);

            let act_activate: FnActActivate = vslot(act, 33);
            let mut mft_raw = ptr::null_mut();
            assert_eq!(act_activate(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
            let mft: *mut MfComObject = mft_raw.cast();
            let rel: FnRelease = vslot(mft, 2);

            let parsed = crate::mfplat_ogg_flac::parse_ogg(
                crate::mfplat_com::mfplat_opus::tests::CELT_FB_OPUS,
            )
            .unwrap();
            let (hdr, pkt0) = match &parsed.streams[0] {
                crate::mfplat_ogg_flac::OggStreamInfo::CompressedAudio {
                    header_data,
                    samples,
                    ..
                } => {
                    let s0 = samples[0];
                    (
                        header_data.clone(),
                        parsed.packet_arena[s0.offset..s0.offset + s0.size].to_vec(),
                    )
                }
                _ => panic!("expected Opus Ogg audio stream"),
            };

            let mut in_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
            let set_guid: FnSetGuid = vslot(in_mt, 24);
            let set_blob: FnSetBlob = vslot(in_mt, 26);
            assert_eq!(
                set_guid(in_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(set_guid(in_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_OPUS), S_OK);
            assert_eq!(
                set_blob(in_mt, &MF_MT_USER_DATA, hdr.as_ptr(), hdr.len() as u32),
                S_OK
            );

            let set_in: FnMftSetType = vslot(mft, 15);
            let avail_out: FnMftAvailType = vslot(mft, 14);
            let set_out: FnMftSetType = vslot(mft, 16);
            let proc_in: FnMftProcIn = vslot(mft, 24);
            let proc_out: FnMftProcOut = vslot(mft, 25);
            assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);

            // Output index 1 = Float32 (48 kHz mono)
            let mut out_mt = ptr::null_mut();
            assert_eq!(avail_out(mft, 0, 1, &mut out_mt), S_OK);
            assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);
            let in_smp = make_sample_with_bytes(&plat, &pkt0, 0);
            assert_eq!(proc_in(mft, 0, in_smp, 0), S_OK);
            let mut out_buf = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            let mut status = 0u32;
            assert_eq!(proc_out(mft, 0, 1, &mut out_buf, &mut status), S_OK);
            let f32_bytes = read_sample_bytes(out_buf.p_sample);
            assert_eq!(f32_bytes.len(), (960 - 312) * 4);
            assert!(f32_bytes.iter().any(|&b| b != 0));
            rel(out_buf.p_sample);
            rel(in_smp);
            rel(out_mt);
            rel(in_mt);
            rel(mft);
            rel(act);
            mf_task_mem_free(acts.cast());

            type FnSrSetCurMtLocal =
                abi_fn!(fn(*mut MfComObject, u32, *mut u32, *mut MfComObject) -> i32);

            // Verify IMFSourceReader decoded Float32 output on Ogg Opus and WebM A_OPUS
            for data in [
                crate::mfplat_com::mfplat_opus::tests::SILK_WB_OPUS,
                crate::mfplat_com::mfplat_opus::tests::WEBM_A_OPUS,
            ] {
                let mut bs = ptr::null_mut();
                assert_eq!(plat.create_memory_byte_stream(data.to_vec(), &mut bs), S_OK);
                let mut sr_raw = ptr::null_mut();
                assert_eq!(
                    create_source_reader_from_byte_stream_with_platform(
                        &plat,
                        bs.cast(),
                        ptr::null_mut(),
                        &mut sr_raw
                    ),
                    S_OK
                );
                let sr: *mut MfComObject = sr_raw.cast();
                let mut dec_mt = ptr::null_mut();
                assert_eq!(plat.create_media_type(&mut dec_mt), S_OK);
                let sg: FnSetGuid = vslot(dec_mt, 24);
                assert_eq!(sg(dec_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
                assert_eq!(sg(dec_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT), S_OK);
                let sr_set: FnSrSetCurMtLocal = vslot(sr, 7);
                let sr_read: FnSrReadSample = vslot(sr, 9);
                assert_eq!(
                    sr_set(
                        sr,
                        MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                        ptr::null_mut(),
                        dec_mt
                    ),
                    S_OK
                );
                let mut act_idx = 0u32;
                let mut flgs = 0u32;
                let mut ts = 0i64;
                let mut smp = ptr::null_mut();
                assert_eq!(
                    sr_read(
                        sr,
                        MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                        0,
                        &mut act_idx,
                        &mut flgs,
                        &mut ts,
                        &mut smp
                    ),
                    S_OK
                );
                let bytes = read_sample_bytes(smp);
                assert!(!bytes.is_empty());
                assert!(bytes.iter().any(|&b| b != 0));
                rel(smp);
                rel(dec_mt);
                rel(sr);
                rel(bs);
            }
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn hevc_decoder_mft_annex_b_and_hvcc_drain_bit_exact() {
        use crate::mfplat_h264::mfplat_hevc::{
            extract_mp4_hevc_samples, extract_mp4_hvcc_configs,
            tests::{MINI_64X64_PB, MINI_64X64_PB_HASHES, MP4_PB_160X128, MP4_PB_160X128_HASHES},
        };
        fn fnv1a64(bytes: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }

        let plat = MfPlatformState::new();
        unsafe {
            let rel = |obj: *mut MfComObject| {
                let f: FnRelease = vslot(obj, 2);
                f(obj);
            };
            let drain_outputs =
                |mft: *mut MfComObject, proc_out: FnMftProcOut, out: &mut Vec<Vec<u8>>| loop {
                    let mut obuf = MftOutputDataBuffer {
                        dw_stream_id: 0,
                        p_sample: ptr::null_mut(),
                        dw_status: 0,
                        p_events: ptr::null_mut(),
                    };
                    let mut status = 0u32;
                    let hr = proc_out(mft, 0, 1, &mut obuf, &mut status);
                    if hr == MF_E_TRANSFORM_NEED_MORE_INPUT {
                        break;
                    }
                    assert_eq!(hr, S_OK, "ProcessOutput hr=0x{hr:08X}");
                    assert!(!obuf.p_sample.is_null());
                    out.push(read_sample_bytes(obuf.p_sample));
                    rel(obuf.p_sample);
                };

            // 1. Annex B multi-frame I+P+B stream via MF_VIDEO_FORMAT_HEVC -> I420.
            let hevc_in_info = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_HEVC,
            };
            let mut acts = ptr::null_mut();
            let mut cnt = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &hevc_in_info,
                    ptr::null(),
                    &mut acts,
                    &mut cnt,
                ),
                S_OK
            );
            assert_eq!(cnt, 1);
            let act = *acts;
            let activate: FnActActivate = vslot(act, 33);
            let mut mft_raw: *mut c_void = ptr::null_mut();
            assert_eq!(activate(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
            let mft: *mut MfComObject = mft_raw.cast();
            rel(act);
            mf_task_mem_free(acts.cast());

            let set_in: FnMftSetType = vslot(mft, 15);
            let avail_out: FnMftAvailType = vslot(mft, 14);
            let set_out: FnMftSetType = vslot(mft, 16);
            let proc_msg: FnMftProcMsg = vslot(mft, 23);
            let proc_in: FnMftProcIn = vslot(mft, 24);
            let proc_out: FnMftProcOut = vslot(mft, 25);

            let mut in_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
            let sg: FnSetGuid = vslot(in_mt, 24);
            let su64: FnSetU64 = vslot(in_mt, 22);
            assert_eq!(sg(in_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sg(in_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_HEVC), S_OK);
            assert_eq!(su64(in_mt, &MF_MT_FRAME_SIZE, (64u64 << 32) | 64u64), S_OK);
            assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);
            rel(in_mt);

            // Output type index 1 is I420.
            let mut out_mt = ptr::null_mut();
            assert_eq!(avail_out(mft, 0, 1, &mut out_mt), S_OK);
            assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);
            rel(out_mt);

            let smp = make_sample_with_bytes(&plat, MINI_64X64_PB, 0);
            assert_eq!(proc_in(mft, 0, smp, 0), S_OK);
            rel(smp);
            let mut frames = Vec::new();
            drain_outputs(mft, proc_out, &mut frames);
            assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_DRAIN, 0), S_OK);
            drain_outputs(mft, proc_out, &mut frames);
            assert_eq!(frames.len(), MINI_64X64_PB_HASHES.len());
            for (i, (raw, &exp_h)) in frames.iter().zip(MINI_64X64_PB_HASHES.iter()).enumerate() {
                assert_eq!(raw.len(), 64 * 64 * 3 / 2);
                assert_eq!(fnv1a64(raw), exp_h, "annex-b frame {i}");
            }
            assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_FLUSH, 0), S_OK);
            rel(mft);

            // 2. MP4 hvc1/hvcC sample-by-sample with DPB B-frame reordering + DRAIN.
            let hvc1_in_info = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_HVC1,
            };
            let mut acts2 = ptr::null_mut();
            let mut cnt2 = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &hvc1_in_info,
                    ptr::null(),
                    &mut acts2,
                    &mut cnt2,
                ),
                S_OK
            );
            assert_eq!(cnt2, 1);
            let act2 = *acts2;
            let activate2: FnActActivate = vslot(act2, 33);
            let mut mft2_raw: *mut c_void = ptr::null_mut();
            assert_eq!(activate2(act2, &IID_IMF_TRANSFORM, &mut mft2_raw), S_OK);
            let mft2: *mut MfComObject = mft2_raw.cast();
            rel(act2);
            mf_task_mem_free(acts2.cast());

            let raw_hvcc = extract_mp4_hvcc_configs(MP4_PB_160X128);
            let (_, samples) = extract_mp4_hevc_samples(MP4_PB_160X128).unwrap();
            let set_in2: FnMftSetType = vslot(mft2, 15);
            let avail_out2: FnMftAvailType = vslot(mft2, 14);
            let set_out2: FnMftSetType = vslot(mft2, 16);
            let proc_msg2: FnMftProcMsg = vslot(mft2, 23);
            let proc_in2: FnMftProcIn = vslot(mft2, 24);
            let proc_out2: FnMftProcOut = vslot(mft2, 25);

            let mut in_mt2 = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt2), S_OK);
            let sg2: FnSetGuid = vslot(in_mt2, 24);
            let sb2: FnSetBlob = vslot(in_mt2, 26);
            assert_eq!(sg2(in_mt2, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sg2(in_mt2, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_HVC1), S_OK);
            assert_eq!(
                sb2(
                    in_mt2,
                    &MF_MT_USER_DATA,
                    raw_hvcc[0].as_ptr(),
                    raw_hvcc[0].len() as u32
                ),
                S_OK
            );
            assert_eq!(set_in2(mft2, 0, in_mt2, 0), S_OK);
            rel(in_mt2);

            let mut out_mt2 = ptr::null_mut();
            assert_eq!(avail_out2(mft2, 0, 1, &mut out_mt2), S_OK);
            assert_eq!(set_out2(mft2, 0, out_mt2, 0), S_OK);
            rel(out_mt2);

            let mut mp4_frames = Vec::new();
            for (si, s) in samples.iter().enumerate() {
                let smp_s = make_sample_with_bytes(&plat, s, (si as i64) * 333_333);
                assert_eq!(proc_in2(mft2, 0, smp_s, 0), S_OK);
                rel(smp_s);
                drain_outputs(mft2, proc_out2, &mut mp4_frames);
            }
            assert_eq!(proc_msg2(mft2, MFT_MESSAGE_COMMAND_DRAIN, 0), S_OK);
            drain_outputs(mft2, proc_out2, &mut mp4_frames);
            assert_eq!(mp4_frames.len(), MP4_PB_160X128_HASHES.len());
            for (i, (raw, &exp_h)) in mp4_frames
                .iter()
                .zip(MP4_PB_160X128_HASHES.iter())
                .enumerate()
            {
                assert_eq!(raw.len(), 160 * 128 * 3 / 2);
                assert_eq!(fnv1a64(raw), exp_h, "mp4 hvc1 frame {i}");
            }
            rel(mft2);
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn av1_decoder_mft_and_source_reader_end_to_end() {
        use crate::mfplat_com::{
            MfPropVariant, MF_SOURCE_READERF_ENDOFSTREAM, MF_SOURCE_READER_FIRST_VIDEO_STREAM,
        };
        use crate::mfplat_ebml::mfplat_av1::tests::fnv1a64;
        let plat = Arc::new(MfPlatformState::new());
        unsafe {
            // 1. Activate CLSID_AL_AV1_DECODER_MFT via MFTEnumEx for MF_VIDEO_FORMAT_AV01.
            let filter = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_AV01,
            };
            let mut acts = ptr::null_mut();
            let mut cnt = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &filter,
                    ptr::null(),
                    &mut acts,
                    &mut cnt,
                ),
                S_OK
            );
            assert_eq!(cnt, 1);
            let act = *acts;
            let get_clsid: FnGetGuid = vslot(act, 10);
            let mut clsid = ZERO_GUID;
            assert_eq!(
                get_clsid(act, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut clsid),
                S_OK
            );
            assert_eq!(clsid, CLSID_AL_AV1_DECODER_MFT);
            let act_activate: FnActActivate = vslot(act, 33);
            let act_rel: FnRelease = vslot(act, 2);

            let (ivf_bytes, w, h, nf, exp_hash) =
                crate::mfplat_ebml::mfplat_av1::tests::inter_fixture("p_64_altref.ivf");
            let mut tus = Vec::new();
            let mut pos = 32usize;
            while pos + 12 <= ivf_bytes.len() {
                let sz = u32::from_le_bytes(ivf_bytes[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 12;
                tus.push(ivf_bytes[pos..pos + sz].to_vec());
                pos += sz;
            }

            let read_sample_buf = |sample: *mut MfComObject| -> Vec<u8> {
                let get_buf: abi_fn!(fn(*mut MfComObject, *mut *mut MfComObject) -> i32) =
                    vslot(sample, 41);
                let mut buf = ptr::null_mut();
                assert_eq!(get_buf(sample, &mut buf), S_OK);
                let lock: abi_fn!(fn(*mut MfComObject, *mut *mut u8, *mut u32, *mut u32) -> i32) =
                    vslot(buf, 3);
                let unlock: abi_fn!(fn(*mut MfComObject) -> i32) = vslot(buf, 4);
                let rel: FnRelease = vslot(buf, 2);
                let (mut p, mut max_l, mut cur_l) = (ptr::null_mut(), 0u32, 0u32);
                assert_eq!(lock(buf, &mut p, &mut max_l, &mut cur_l), S_OK);
                let out = std::slice::from_raw_parts(p, cur_l as usize).to_vec();
                assert_eq!(unlock(buf), S_OK);
                rel(buf);
                out
            };

            let drain_mft =
                |mft: *mut MfComObject, proc_out: FnMftProcOut, out: &mut Vec<Vec<u8>>| loop {
                    let mut odb = MftOutputDataBuffer {
                        dw_stream_id: 0,
                        p_sample: ptr::null_mut(),
                        dw_status: 0,
                        p_events: ptr::null_mut(),
                    };
                    let mut status = 0u32;
                    let hr = proc_out(mft, 0, 1, &mut odb, &mut status);
                    if hr == MF_E_TRANSFORM_NEED_MORE_INPUT {
                        break;
                    }
                    assert_eq!(hr, S_OK);
                    assert!(!odb.p_sample.is_null());
                    out.push(read_sample_buf(odb.p_sample));
                    let rel: FnRelease = vslot(odb.p_sample, 2);
                    rel(odb.p_sample);
                };

            let mut mft_raw = ptr::null_mut();
            assert_eq!(act_activate(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
            let mft: *mut MfComObject = mft_raw.cast();
            let rel_mft: FnRelease = vslot(mft, 2);
            let set_in: FnMftSetType = vslot(mft, 15);
            let set_out: FnMftSetType = vslot(mft, 16);
            let proc_msg: FnMftProcMsg = vslot(mft, 23);
            let proc_in: FnMftProcIn = vslot(mft, 24);
            let proc_out: FnMftProcOut = vslot(mft, 25);

            let mut in_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
            let sg: FnSetGuid = vslot(in_mt, 24);
            assert_eq!(sg(in_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sg(in_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_AV01), S_OK);
            assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);
            let rel_in: FnRelease = vslot(in_mt, 2);
            rel_in(in_mt);

            let out_cases = [
                (MF_VIDEO_FORMAT_I420, (w * h * 3 / 2) as usize),
                (MF_VIDEO_FORMAT_NV12, (w * h * 3 / 2) as usize),
                (MF_VIDEO_FORMAT_RGB32, (w * h * 4) as usize),
                (MF_VIDEO_FORMAT_ARGB32, (w * h * 4) as usize),
            ];
            for (subtype, exp_frame_bytes) in out_cases {
                let mut out_mt = ptr::null_mut();
                assert_eq!(plat.create_media_type(&mut out_mt), S_OK);
                let sgo: FnSetGuid = vslot(out_mt, 24);
                assert_eq!(sgo(out_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
                assert_eq!(sgo(out_mt, &MF_MT_SUBTYPE, &subtype), S_OK);
                assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);
                let rel_o: FnRelease = vslot(out_mt, 2);
                rel_o(out_mt);

                assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_FLUSH, 0), S_OK);
                let mut frames = Vec::new();
                for (i, tu) in tus.iter().enumerate() {
                    let smp = make_sample_with_bytes(&plat, tu, (i as i64) * 333_333);
                    assert_eq!(proc_in(mft, 0, smp, 0), S_OK);
                    let rs: FnRelease = vslot(smp, 2);
                    rs(smp);
                    drain_mft(mft, proc_out, &mut frames);
                }
                assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_DRAIN, 0), S_OK);
                drain_mft(mft, proc_out, &mut frames);
                assert_eq!(frames.len(), nf, "MFT frame count for {subtype:?}");
                for f in &frames {
                    assert_eq!(f.len(), exp_frame_bytes);
                }
                if subtype == MF_VIDEO_FORMAT_I420 {
                    let mut all = Vec::new();
                    for f in &frames {
                        all.extend_from_slice(f);
                    }
                    assert_eq!(fnv1a64(&all), exp_hash, "MFT I420 hash mismatch");
                }
                if subtype == MF_VIDEO_FORMAT_ARGB32 {
                    assert_eq!(frames[0][3], 0xFF);
                }
            }
            rel_mft(mft);
            assert_eq!(act_rel(act), 0);
            mf_task_mem_free(acts.cast());

            // 2. End-to-end IMFSourceReader on MP4 (av01/av1C) and WebM (V_AV1), including seek/flush reset.
            type FnSrSetCurMt =
                abi_fn!(fn(*mut MfComObject, u32, *mut u32, *mut MfComObject) -> i32);
            type FnSrSetCurPos =
                abi_fn!(fn(*mut MfComObject, *const Guid, *const MfPropVariant) -> i32);
            type FnSrReadSample = abi_fn!(
                fn(
                    *mut MfComObject,
                    u32,
                    u32,
                    *mut u32,
                    *mut u32,
                    *mut i64,
                    *mut *mut MfComObject,
                ) -> i32
            );
            type FnSrFlush = abi_fn!(fn(*mut MfComObject, u32) -> i32);

            for fixture in ["p_160x120.mp4", "p_128_default.webm"] {
                let (bytes, fw, fh, exp_nf, exp_h) =
                    crate::mfplat_ebml::mfplat_av1::tests::inter_fixture(fixture);
                let mut sr = ptr::null_mut();
                assert_eq!(plat.create_source_reader_from_bytes(bytes, &mut sr), S_OK);
                let set_cur: FnSrSetCurMt = vslot(sr, 7);
                let set_pos: FnSrSetCurPos = vslot(sr, 8);
                let read_smp: FnSrReadSample = vslot(sr, 9);
                let flush: FnSrFlush = vslot(sr, 10);
                let rel_sr: FnRelease = vslot(sr, 2);

                let set_out_fmt = |subtype: Guid| {
                    let mut mt = ptr::null_mut();
                    assert_eq!(plat.create_media_type(&mut mt), S_OK);
                    let sgm: FnSetGuid = vslot(mt, 24);
                    assert_eq!(sgm(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
                    assert_eq!(sgm(mt, &MF_MT_SUBTYPE, &subtype), S_OK);
                    assert_eq!(
                        set_cur(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, ptr::null_mut(), mt),
                        S_OK
                    );
                    let rm: FnRelease = vslot(mt, 2);
                    rm(mt);
                };

                let read_all = || -> Vec<Vec<u8>> {
                    let mut frames = Vec::new();
                    loop {
                        let (mut actual, mut flags, mut ts) = (0u32, 0u32, 0i64);
                        let mut smp = ptr::null_mut();
                        assert_eq!(
                            read_smp(
                                sr,
                                MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                                0,
                                &mut actual,
                                &mut flags,
                                &mut ts,
                                &mut smp,
                            ),
                            S_OK
                        );
                        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0 {
                            assert!(smp.is_null());
                            break;
                        }
                        if !smp.is_null() {
                            frames.push(read_sample_buf(smp));
                            let rs: FnRelease = vslot(smp, 2);
                            rs(smp);
                        }
                    }
                    frames
                };

                set_out_fmt(MF_VIDEO_FORMAT_I420);
                let i420_frames = read_all();
                assert_eq!(i420_frames.len(), exp_nf, "{fixture} I420 frame count");
                let mut all = Vec::new();
                for f in &i420_frames {
                    assert_eq!(f.len(), (fw * fh * 3 / 2) as usize);
                    all.extend_from_slice(f);
                }
                assert_eq!(fnv1a64(&all), exp_h, "{fixture} SourceReader I420 hash");

                // Seek/flush back to 0 and verify exact frame 0 re-decode in NV12 and RGB32.
                let zero_pos = MfPropVariant {
                    vt: 20, // VT_I8
                    w_reserved1: 0,
                    w_reserved2: 0,
                    w_reserved3: 0,
                    payload: [0, 0],
                };
                assert_eq!(flush(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM), S_OK);
                assert_eq!(set_pos(sr, &ZERO_GUID, &zero_pos), S_OK);
                set_out_fmt(MF_VIDEO_FORMAT_NV12);
                let nv12_frames = read_all();
                assert_eq!(nv12_frames.len(), exp_nf, "{fixture} NV12 count after seek");
                assert_eq!(nv12_frames[0].len(), (fw * fh * 3 / 2) as usize);

                assert_eq!(set_pos(sr, &ZERO_GUID, &zero_pos), S_OK);
                set_out_fmt(MF_VIDEO_FORMAT_RGB32);
                let rgb_frames = read_all();
                assert_eq!(rgb_frames.len(), exp_nf, "{fixture} RGB32 count after seek");
                assert_eq!(rgb_frames[0].len(), (fw * fh * 4) as usize);

                rel_sr(sr);
            }
        }
        assert_eq!(plat.active_object_count(), 0);
    }
}
