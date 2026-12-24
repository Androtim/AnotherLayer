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
use crate::mfplat_com::mfplat_video_color::{
    convert_video_frame, ColorConvertOptions, NominalRange, VideoPixelFormat, YuvMatrix,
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
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_COMPRESSED, MF_MT_DEFAULT_STRIDE,
    MF_MT_FIXED_SIZE_SAMPLES, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE,
    MF_MT_SAMPLE_SIZE, MF_MT_SUBTYPE, MF_MT_USER_DATA, MF_VIDEO_FORMAT_ABGR32,
    MF_VIDEO_FORMAT_AV01, MF_VIDEO_FORMAT_AYUV, MF_VIDEO_FORMAT_H264, MF_VIDEO_FORMAT_HEVC,
    MF_VIDEO_FORMAT_I420, MF_VIDEO_FORMAT_IYUV, MF_VIDEO_FORMAT_NV12, MF_VIDEO_FORMAT_P010,
    MF_VIDEO_FORMAT_P016, MF_VIDEO_FORMAT_RGB32, MF_VIDEO_FORMAT_RGBA16F, MF_VIDEO_FORMAT_UYVY,
    MF_VIDEO_FORMAT_VP90, MF_VIDEO_FORMAT_YUY2, MF_VIDEO_FORMAT_YV12,
};
use crate::mfplat_ebml::mfplat_av1::{self, Av1Av1CConfig, Av1Decoder};
use crate::mfplat_ebml::mfplat_vp9::{self, Vp9Decoder, Vp9VpcCConfig};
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
pub const MFT_CATEGORY_VIDEO_PROCESSOR: Guid = Guid::new(
    0x302e_a3fc,
    0xaa5f,
    0x47f9,
    [0x9f, 0x7a, 0xc2, 0x18, 0x8b, 0xb1, 0x63, 0x02],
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

/// Built-in CLSID for AnotherLayer VP9 Profile 0 Video Decoder MFT.
pub const CLSID_AL_VP9_DECODER_MFT: Guid = Guid::new(
    0x414c_4d46,
    0x5650,
    0x3930,
    [0x80, 0x00, 0x41, 0x4c, 0x56, 0x50, 0x39, 0x30],
);

/// Built-in CLSID for AnotherLayer Video Processor / Color Converter MFT.
pub const CLSID_AL_VIDEO_PROCESSOR_MFT: Guid = Guid::new(
    0x414c_4d46,
    0x5650,
    0x5243,
    [0x80, 0x00, 0x41, 0x4c, 0x56, 0x50, 0x52, 0x43],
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
pub const MFT_OUTPUT_DATA_BUFFER_FORMAT_CHANGE: u32 = 0x0000_0100;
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
pub const MF_E_TRANSFORM_STREAM_CHANGE: i32 = 0xC00D_6D61u32 as i32;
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

const MAX_SAMPLE_BUFFERS: usize = 1024;
const MAX_MFT_OUTPUT_BUFFERS: u32 = 64;
const MAX_MFT_PENDING_FRAMES: usize = 64;
const MAX_SINK_WRITER_SAMPLES: u64 = 1_000_000;

fn push_bounded_pending_frame(
    queue: &mut VecDeque<(Vec<u8>, i64, i64)>,
    frame: (Vec<u8>, i64, i64),
) -> Result<(), i32> {
    if queue.len() >= MAX_MFT_PENDING_FRAMES {
        return Err(E_OUTOFMEMORY);
    }
    let current_bytes: usize = queue
        .iter()
        .fold(0usize, |acc, (b, _, _)| acc.saturating_add(b.len()));
    if current_bytes.saturating_add(frame.0.len()) > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    queue.push_back(frame);
    Ok(())
}

fn decode_pcm_to_f32(src: &[u8], encoding: PcmSampleEncoding) -> Result<Vec<f32>, i32> {
    let bps = encoding.bytes_per_sample();
    if src.len() % bps != 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let count = src.len() / bps;
    if count
        .checked_mul(size_of::<f32>())
        .map_or(true, |b| b > MF_MAX_BUFFER_BYTES)
    {
        return Err(E_OUTOFMEMORY);
    }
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

fn encode_f32_to_pcm(samples: &[f32], encoding: PcmSampleEncoding) -> Result<Vec<u8>, i32> {
    let byte_len = samples
        .len()
        .checked_mul(encoding.bytes_per_sample())
        .ok_or(E_OUTOFMEMORY)?;
    if byte_len > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    let mut out = Vec::with_capacity(byte_len);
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
    Ok(out)
}

fn remix_channels_f32(samples: &[f32], in_ch: usize, out_ch: usize) -> Result<Vec<f32>, i32> {
    if in_ch == 0 || out_ch == 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    if in_ch == out_ch {
        return Ok(samples.to_vec());
    }
    let frames = samples.len() / in_ch;
    let total_samples = frames.checked_mul(out_ch).ok_or(E_OUTOFMEMORY)?;
    if total_samples
        .checked_mul(4)
        .map_or(true, |b| b > MF_MAX_BUFFER_BYTES)
    {
        return Err(E_OUTOFMEMORY);
    }
    let mut out = Vec::with_capacity(total_samples);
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
    Ok(out)
}

fn resample_linear_f32(
    samples: &[f32],
    channels: usize,
    in_rate: u32,
    out_rate: u32,
) -> Result<Vec<f32>, i32> {
    if channels == 0 || in_rate == 0 || out_rate == 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    if in_rate == out_rate || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let in_frames = samples.len() / channels;
    if in_frames == 0 {
        return Ok(Vec::new());
    }
    let out_frames_u128 = ((in_frames as u128 * u128::from(out_rate)) / u128::from(in_rate)).max(1);
    let out_frames = usize::try_from(out_frames_u128).map_err(|_| E_OUTOFMEMORY)?;
    let total_samples = out_frames.checked_mul(channels).ok_or(E_OUTOFMEMORY)?;
    if total_samples
        .checked_mul(4)
        .map_or(true, |b| b > MF_MAX_BUFFER_BYTES)
    {
        return Err(E_OUTOFMEMORY);
    }
    let mut out = Vec::with_capacity(total_samples);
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
    Ok(out)
}

fn convert_pcm_bytes(
    src: &[u8],
    src_fmt: PcmAudioFormat,
    dst_fmt: PcmAudioFormat,
) -> Result<Vec<u8>, i32> {
    let block_align = src_fmt.block_align();
    if block_align == 0 || src.len() % block_align != 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    if src_fmt == dst_fmt {
        if src.len() > MF_MAX_BUFFER_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        return Ok(src.to_vec());
    }
    if src_fmt.sample_rate == 0 || dst_fmt.sample_rate == 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let in_frames = src.len() / block_align;
    let est_out_frames = if src_fmt.sample_rate == dst_fmt.sample_rate || in_frames == 0 {
        in_frames as u128
    } else {
        ((in_frames as u128 * u128::from(dst_fmt.sample_rate)) / u128::from(src_fmt.sample_rate))
            .max(1)
    };
    let est_out_bytes = est_out_frames.saturating_mul(dst_fmt.block_align() as u128);
    if est_out_bytes > MF_MAX_BUFFER_BYTES as u128 {
        return Err(E_OUTOFMEMORY);
    }
    let f32_in = decode_pcm_to_f32(src, src_fmt.encoding)?;
    let remixed = remix_channels_f32(
        &f32_in,
        src_fmt.channels as usize,
        dst_fmt.channels as usize,
    )?;
    let resampled = resample_linear_f32(
        &remixed,
        dst_fmt.channels as usize,
        src_fmt.sample_rate,
        dst_fmt.sample_rate,
    )?;
    encode_f32_to_pcm(&resampled, dst_fmt.encoding)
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
    Vp9Decoder,
    VideoProcessor,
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

const VP9_DEC_INPUT_TYPES: &[MftRegisterTypeInfo] = &[MftRegisterTypeInfo {
    guid_major_type: MF_MEDIA_TYPE_VIDEO,
    guid_subtype: MF_VIDEO_FORMAT_VP90,
}];

const HEVC_AV1_DEC_OUTPUT_TYPES: &[MftRegisterTypeInfo] = &[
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
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_P010,
    },
];

const VPROC_INPUT_TYPES: &[MftRegisterTypeInfo] = &[
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_NV12,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_P010,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_P016,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_YUY2,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_UYVY,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_I420,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_IYUV,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_YV12,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_AYUV,
    },
];

const VPROC_OUTPUT_TYPES: &[MftRegisterTypeInfo] = &[
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_RGB32,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_ARGB32,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_ABGR32,
    },
    MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_VIDEO,
        guid_subtype: MF_VIDEO_FORMAT_RGBA16F,
    },
];

const VPROC_OUTPUT_FORMATS: &[VideoPixelFormat] = &[
    VideoPixelFormat::Rgb32,
    VideoPixelFormat::Argb32,
    VideoPixelFormat::Abgr32,
    VideoPixelFormat::Rgba16F,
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
        friendly_name: "AnotherLayer H.264 Video Decoder MFT",
        input_types: H264_DEC_INPUT_TYPES,
        output_types: HEVC_AV1_DEC_OUTPUT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::HevcDecoder,
        clsid: CLSID_AL_HEVC_DECODER_MFT,
        category: MFT_CATEGORY_VIDEO_DECODER,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer HEVC Main/Main10 Video Decoder MFT",
        input_types: HEVC_DEC_INPUT_TYPES,
        output_types: HEVC_AV1_DEC_OUTPUT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::Av1Decoder,
        clsid: CLSID_AL_AV1_DECODER_MFT,
        category: MFT_CATEGORY_VIDEO_DECODER,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer AV1 Main 8/10-bit Video Decoder MFT",
        input_types: AV1_DEC_INPUT_TYPES,
        output_types: HEVC_AV1_DEC_OUTPUT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::Vp9Decoder,
        clsid: CLSID_AL_VP9_DECODER_MFT,
        category: MFT_CATEGORY_VIDEO_DECODER,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer VP9 Profile 0/2 Video Decoder MFT",
        input_types: VP9_DEC_INPUT_TYPES,
        output_types: HEVC_AV1_DEC_OUTPUT_TYPES,
    },
    RegisteredMftEntry {
        kind: BuiltinMftKind::VideoProcessor,
        clsid: CLSID_AL_VIDEO_PROCESSOR_MFT,
        category: MFT_CATEGORY_VIDEO_PROCESSOR,
        flags: MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
        friendly_name: "AnotherLayer Video Processor / Color Converter MFT",
        input_types: VPROC_INPUT_TYPES,
        output_types: VPROC_OUTPUT_TYPES,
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
    stride_override: Option<i32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VideoProcessorFormat {
    pixel_fmt: VideoPixelFormat,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    stride: i32,
    matrix: YuvMatrix,
    range: NominalRange,
}

impl VideoProcessorFormat {
    fn from_media_type(store: &MfAttributesStore, is_input: bool) -> Result<Self, i32> {
        let major = store
            .get_guid(MF_MT_MAJOR_TYPE)
            .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
        if major != MF_MEDIA_TYPE_VIDEO {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        let subtype = store
            .get_guid(MF_MT_SUBTYPE)
            .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
        let pixel_fmt = VideoPixelFormat::from_subtype(subtype).ok_or(MF_E_TOPO_CODEC_NOT_FOUND)?;
        if is_input && !pixel_fmt.is_yuv_input() {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        if !is_input && !pixel_fmt.is_rgb_output() {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        let frame_size = store
            .get_u64(MF_MT_FRAME_SIZE)
            .map_err(|_| MF_E_INVALIDMEDIATYPE)?;
        let width = (frame_size >> 32) as u32;
        let height = (frame_size & 0xFFFF_FFFF) as u32;
        if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        let (fps_num, fps_den) = store
            .get_u64(MF_MT_FRAME_RATE)
            .map(|r| ((r >> 32) as u32, (r & 0xFFFF_FFFF) as u32))
            .unwrap_or((30, 1));
        let stride = store
            .get_u32(MF_MT_DEFAULT_STRIDE)
            .map(|v| v as i32)
            .unwrap_or(0);
        if stride == i32::MIN {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        if stride != 0 {
            let min_row = pixel_fmt
                .min_row_bytes(width)
                .ok_or(MF_E_INVALIDMEDIATYPE)?;
            if (stride.unsigned_abs() as usize) < min_row {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        let frame_bytes = pixel_fmt
            .frame_byte_size_with_stride(width, height, stride)
            .ok_or(MF_E_INVALIDMEDIATYPE)?;
        if frame_bytes > MF_MAX_BUFFER_BYTES {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        let raw_matrix = store
            .get_u32(crate::mfplat_h264::MF_MT_YUV_MATRIX)
            .unwrap_or(0);
        let matrix = YuvMatrix::from_mf_transfer_matrix(
            raw_matrix,
            width,
            height,
            pixel_fmt.is_high_bit_depth(),
        );
        let raw_range = store
            .get_u32(crate::mfplat_h264::MF_MT_VIDEO_NOMINAL_RANGE)
            .unwrap_or(0);
        let range = NominalRange::from_mf_nominal_range(raw_range);
        Ok(Self {
            pixel_fmt,
            width,
            height,
            fps_num: fps_num.max(1),
            fps_den: fps_den.max(1),
            stride,
            matrix,
            range,
        })
    }

    fn populate_media_type(self, store: &MfAttributesStore) -> i32 {
        let frame_size = (u64::from(self.width) << 32) | u64::from(self.height);
        let frame_rate = (u64::from(self.fps_num.max(1)) << 32) | u64::from(self.fps_den.max(1));
        let default_stride = if self.stride != 0 {
            self.stride as u32
        } else {
            self.pixel_fmt.default_stride(self.width)
        };
        let sample_size = self
            .pixel_fmt
            .frame_byte_size_with_stride(self.width, self.height, self.stride)
            .unwrap_or(0) as u32;
        for hr in [
            store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
            store.set_guid(MF_MT_SUBTYPE, self.pixel_fmt.subtype_guid()),
            store.set_u64(MF_MT_FRAME_SIZE, frame_size),
            store.set_u64(MF_MT_FRAME_RATE, frame_rate),
            store.set_u32(MF_MT_DEFAULT_STRIDE, default_stride),
            store.set_u32(MF_MT_SAMPLE_SIZE, sample_size),
            store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 1),
            store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
            store.set_u32(MF_MT_COMPRESSED, 0),
            store.set_u32(
                crate::mfplat_h264::MF_MT_YUV_MATRIX,
                self.matrix.to_mf_transfer_matrix(),
            ),
            store.set_u32(
                crate::mfplat_h264::MF_MT_VIDEO_NOMINAL_RANGE,
                self.range.to_mf_nominal_range(),
            ),
        ] {
            if hr != S_OK {
                return hr;
            }
        }
        S_OK
    }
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
    colorimetry: Option<crate::mfplat_h264::VideoColorimetry>,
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
    colorimetry: Option<crate::mfplat_h264::VideoColorimetry>,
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
    colorimetry: Option<crate::mfplat_h264::VideoColorimetry>,
}

#[derive(Debug, Clone)]
struct Vp9MftInputFormat {
    subtype: Guid,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    vpcc: Option<Vp9VpcCConfig>,
    user_data: Option<Vec<u8>>,
    colorimetry: Option<crate::mfplat_h264::VideoColorimetry>,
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
    h264_pending: VecDeque<(Vec<u8>, i64, i64)>,
    h264_last_ts: i64,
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
    vp9_in: Option<Vp9MftInputFormat>,
    vp9_out: Option<H264OutputFormat>,
    vp9_decoder: Option<Vp9Decoder>,
    vp9_pending: VecDeque<(Vec<u8>, i64, i64)>,
    vp9_last_ts: i64,
    vproc_in: Option<VideoProcessorFormat>,
    vproc_out: Option<VideoProcessorFormat>,
    vproc_pending_in: Option<VideoProcessorFormat>,
    vproc_needs_out_reconfig: bool,
    draining: bool,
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
                h264_pending: VecDeque::new(),
                h264_last_ts: 0,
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
                vp9_in: None,
                vp9_out: None,
                vp9_decoder: None,
                vp9_pending: VecDeque::new(),
                vp9_last_ts: 0,
                vproc_in: None,
                vproc_out: None,
                vproc_pending_in: None,
                vproc_needs_out_reconfig: false,
                draining: false,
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
        guard.h264_pending.clear();
        guard.h264_last_ts = 0;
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
        if let Some(dec) = &mut guard.vp9_decoder {
            dec.reset();
        }
        guard.vp9_pending.clear();
        guard.vproc_pending_in = None;
        guard.vproc_needs_out_reconfig = false;
        guard.draining = false;
        guard.vp9_last_ts = 0;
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
    let colorimetry = crate::mfplat_h264::VideoColorimetry::from_media_type(store);
    Ok((
        H264MftInputFormat {
            width,
            height,
            fps_num,
            fps_den,
            avcc,
            user_data,
            colorimetry,
        },
        dec,
    ))
}

fn decode_h264_mft_packet(
    bytes: &[u8],
    dec_opt: &mut Option<H264Decoder>,
    in_fmt: &H264MftInputFormat,
    out_fmt: H264OutputFormat,
) -> Result<(Option<Vec<u8>>, i64), i32> {
    if dec_opt.is_none() {
        *dec_opt = Some(if let Some(cfg) = &in_fmt.avcc {
            H264Decoder::new_from_avcc(cfg)?
        } else {
            H264Decoder::new()
        });
    }
    let Some(dec) = dec_opt.as_mut() else {
        return Err(E_FAIL);
    };
    let frame = if let Some(cfg) = &in_fmt.avcc {
        dec.decode_avcc_au(bytes, cfg.nal_length_size)?
    } else {
        dec.decode_annex_b_au(bytes)?
    };
    let out = match frame {
        Some(f) => Some(f.encode_as_with_colorimetry(out_fmt, in_fmt.colorimetry)?),
        None => None,
    };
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
    let colorimetry = crate::mfplat_h264::VideoColorimetry::from_media_type(store);
    Ok((
        HevcMftInputFormat {
            subtype,
            width,
            height,
            fps_num,
            fps_den,
            hvcc,
            user_data,
            colorimetry,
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
    let Some(dec) = dec_opt.as_mut() else {
        return Err(E_FAIL);
    };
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
        let encoded = frame.encode_as_with_colorimetry(out_fmt, in_fmt.colorimetry)?;
        out.push((
            encoded,
            ts.saturating_add(dur.saturating_mul(idx as i64)),
            dur,
        ));
    }
    Ok(out)
}

fn parse_vp9_input_media_type(
    store: &MfAttributesStore,
) -> Result<(Vp9MftInputFormat, Option<Vp9Decoder>), i32> {
    if store.get_guid(MF_MT_MAJOR_TYPE)? != MF_MEDIA_TYPE_VIDEO {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let subtype = store.get_guid(MF_MT_SUBTYPE)?;
    if subtype != MF_VIDEO_FORMAT_VP90 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let (width, height) = match store.get_u64(MF_MT_FRAME_SIZE) {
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
    let mut dec = Vp9Decoder::new();
    let vpcc = if let Some(ref ud) = user_data {
        if ud.len() >= 12 && ud[0] == 1 {
            let cfg = mfplat_vp9::parse_vpcc_config(ud)?;
            dec.set_vpcc_config(cfg.clone());
            Some(cfg)
        } else {
            None
        }
    } else {
        None
    };
    let vpcc_color = vpcc
        .as_ref()
        .map(|cfg| crate::mfplat_h264::VideoColorimetry {
            primaries: cfg.color_primaries,
            transfer: cfg.transfer_characteristics,
            matrix: cfg.matrix_coefficients,
            full_range: cfg.full_range,
            range_specified: true,
            max_cll: 0,
            max_fall: 0,
            mastering: None,
        });
    let mt_color = crate::mfplat_h264::VideoColorimetry::from_media_type(store);
    let colorimetry = match (mt_color, vpcc_color) {
        (Some(m), Some(v)) => Some(m.merge_fallback(v)),
        (Some(m), None) => Some(m),
        (None, Some(v)) if v.has_metadata() => Some(v),
        _ => None,
    };
    Ok((
        Vp9MftInputFormat {
            subtype,
            width,
            height,
            fps_num,
            fps_den,
            vpcc,
            user_data,
            colorimetry,
        },
        Some(dec),
    ))
}

fn vp9_default_dur(in_fmt: &Vp9MftInputFormat) -> i64 {
    ((u128::from(in_fmt.fps_den.max(1)) * 10_000_000u128) / u128::from(in_fmt.fps_num.max(1)))
        as i64
}

fn decode_vp9_mft_packet(
    bytes: &[u8],
    dec_opt: &mut Option<Vp9Decoder>,
    in_fmt: &Vp9MftInputFormat,
    out_fmt: H264OutputFormat,
    ts: i64,
    in_dur: i64,
) -> Result<Vec<(Vec<u8>, i64, i64)>, i32> {
    if dec_opt.is_none() {
        let mut d = Vp9Decoder::new();
        if let Some(cfg) = &in_fmt.vpcc {
            d.set_vpcc_config(cfg.clone());
        }
        *dec_opt = Some(d);
    }
    let Some(dec) = dec_opt.as_mut() else {
        return Err(E_FAIL);
    };
    let frames = dec.decode_packet(bytes)?;
    let dur = if in_dur > 0 {
        in_dur
    } else {
        vp9_default_dur(in_fmt)
    };
    let mut out = Vec::with_capacity(frames.len());
    for (idx, frame) in frames.into_iter().enumerate() {
        let encoded = frame.encode_as_with_colorimetry(out_fmt, in_fmt.colorimetry)?;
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
            if cfg.twelve_bit {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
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
    let colorimetry = crate::mfplat_h264::VideoColorimetry::from_media_type(store);
    Ok((
        Av1MftInputFormat {
            subtype,
            width,
            height,
            fps_num,
            fps_den,
            av1c,
            user_data,
            colorimetry,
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
    let Some(dec) = dec_opt.as_mut() else {
        return Err(E_FAIL);
    };
    let frames = dec.decode_temporal_unit(bytes)?;
    let dur = if in_dur > 0 {
        in_dur
    } else {
        av1_default_dur(in_fmt)
    };
    let mut out = Vec::with_capacity(frames.len());
    for (idx, frame) in frames.into_iter().enumerate() {
        let encoded = frame.encode_as_with_colorimetry(out_fmt, in_fmt.colorimetry)?;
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
            if first_hdr.frame_length > first_hdr.header_bytes
                && first_hdr.frame_length <= bytes.len()
            {
                let mut pos = 0usize;
                while pos.saturating_add(7) <= bytes.len() {
                    let hdr = AdtsFrameHeader::parse(&bytes[pos..])?;
                    if hdr.frame_length <= hdr.header_bytes {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    let raw_start = pos
                        .checked_add(hdr.header_bytes)
                        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    let frame_end = pos
                        .checked_add(hdr.frame_length)
                        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    if frame_end > bytes.len() || raw_start > frame_end {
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
                    let Some(dec) = dec_opt.as_mut() else {
                        return Err(E_FAIL);
                    };
                    let raw = &bytes[raw_start..frame_end];
                    let samples = dec.decode_raw_data_block_f64(raw)?;
                    if all_f64.len().saturating_add(samples.len()) > MF_MAX_BUFFER_BYTES / 4 {
                        return Err(E_OUTOFMEMORY);
                    }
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
        let Some(dec) = dec_opt.as_mut() else {
            return Err(E_FAIL);
        };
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
        if bytes.len() > 1024 * 1024 {
            state.pending_headers.clear();
            return Err(E_OUTOFMEMORY);
        }
        if state.pending_headers.len() >= 3 {
            state.pending_headers.clear();
        }
        state.pending_headers.push(bytes.to_vec());
        if state.pending_headers.len() == 3 {
            let pending = std::mem::take(&mut state.pending_headers);
            let hdrs = Arc::new(VorbisHeaders::parse(&pending[0], &pending[1], &pending[2])?);
            state.decoder = Some(VorbisDecoder::new(hdrs));
        }
        return Err(MF_E_TRANSFORM_NEED_MORE_INPUT);
    }

    let dec = state
        .decoder
        .as_mut()
        .ok_or(MF_E_TRANSFORM_NEED_MORE_INPUT)?;
    if dec.headers().id.channels == 0 || dec.headers().id.sample_rate == 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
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
                if hdr.frame_bytes >= 4 && hdr.sample_rate > 0 {
                    let frame_end = pos.saturating_add(hdr.frame_bytes);
                    if frame_end <= end {
                        let (_, samples) = dec.decode_frame_f64(&bytes[pos..frame_end])?;
                        if all_f64.len().saturating_add(samples.len()) > MF_MAX_BUFFER_BYTES / 4 {
                            return Err(E_OUTOFMEMORY);
                        }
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
    if channels == 0
        || channels > 8
        || sample_rate == 0
        || sample_rate > 655_350
        || bits_per_sample == 0
        || bits_per_sample > 32
    {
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
        let src_bps = u32::from(parsed.info.bits_per_sample);
        if src_bps == 0 || src_bps > 32 || parsed.info.channels == 0 || parsed.info.sample_rate == 0
        {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        let src_fmt = PcmAudioFormat {
            encoding: PcmSampleEncoding::I32,
            channels: parsed.info.channels,
            sample_rate: parsed.info.sample_rate,
        };
        let total_bytes = usize::try_from(parsed.total_decoded_samples)
            .ok()
            .and_then(|s| s.checked_mul(4))
            .ok_or(E_OUTOFMEMORY)?;
        if total_bytes > MF_MAX_BUFFER_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        let mut raw_i32_bytes = Vec::with_capacity(total_bytes);
        for frame in &parsed.frames {
            if raw_i32_bytes
                .len()
                .saturating_add(frame.interleaved_i32.len().saturating_mul(4))
                > MF_MAX_BUFFER_BYTES
            {
                return Err(E_OUTOFMEMORY);
            }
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
    let src_bps = u32::from(info.bits_per_sample);
    if src_bps == 0 || src_bps > 32 || info.channels == 0 || info.sample_rate == 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let mut pos = 0usize;
    let mut running_sample = 0u64;
    let mut raw_i32_bytes = Vec::new();
    let mut total_dur = 0i64;
    while pos < bytes.len() {
        let (frame, consumed) = decode_flac_frame(bytes, pos, &info, running_sample)?;
        if consumed == 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        running_sample = running_sample.saturating_add(frame.sample_count as u64);
        total_dur = total_dur.saturating_add(frame.duration_100ns);
        if raw_i32_bytes
            .len()
            .saturating_add(frame.interleaved_i32.len().saturating_mul(4))
            > MF_MAX_BUFFER_BYTES
        {
            return Err(E_OUTOFMEMORY);
        }
        for &s in &frame.interleaved_i32 {
            let v32 = if src_bps < 32 {
                (i64::from(s) << (32 - src_bps)).clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                    as i32
            } else {
                s
            };
            raw_i32_bytes.extend_from_slice(&v32.to_le_bytes());
        }
        pos = pos
            .checked_add(consumed)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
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
    let total_len = 44usize
        .checked_add(pcm_payload.len())
        .ok_or(E_OUTOFMEMORY)?;
    if total_len > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    let format_tag: u16 = match fmt.encoding {
        PcmSampleEncoding::F32 => 3,
        _ => 1,
    };
    let mut out = Vec::with_capacity(total_len);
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

struct ExtractedSample {
    bytes: Vec<u8>,
    timestamp_100ns: i64,
    duration_100ns: i64,
    stride_override: Option<i32>,
    attrs: Option<Arc<MfAttributesStore>>,
}

unsafe fn extract_sample_bytes_and_attrs(
    sample_ptr: *mut MfComObject,
) -> Result<ExtractedSample, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(sample_ptr) }) else {
        return Err(E_INVALIDARG);
    };
    let Some(sample) = obj.as_sample() else {
        return Err(E_INVALIDARG);
    };
    let ts = sample.sample_time().unwrap_or(0);
    let dur = sample.sample_duration().unwrap_or(0);
    let attrs = Some(Arc::clone(sample.attributes()));
    let bufs = sample.snapshot_buffers();
    if bufs.len() > MAX_SAMPLE_BUFFERS {
        return Err(E_INVALIDARG);
    }
    if bufs.is_empty() {
        return Ok(ExtractedSample {
            bytes: Vec::new(),
            timestamp_100ns: ts,
            duration_100ns: dur,
            stride_override: None,
            attrs,
        });
    }
    let mut out = Vec::new();
    let mut stride_override = None;
    for (idx, buf_ref) in bufs.iter().enumerate() {
        let Some(buf_obj) = (unsafe { valid_mf_obj(buf_ref.as_ptr().cast()) }) else {
            return Err(E_INVALIDARG);
        };
        if idx == 0 {
            if let Some(dxgi_buf) = buf_obj.as_dxgi_buffer() {
                let pitch = dxgi_buf.pitch();
                if pitch == i32::MIN {
                    return Err(E_INVALIDARG);
                }
                if pitch != 0 {
                    stride_override = Some(if dxgi_buf.is_bottom_up() {
                        -pitch.abs()
                    } else {
                        pitch
                    });
                }
            }
        }
        let Some(buf) = buf_obj.as_media_buffer() else {
            return Err(E_NOINTERFACE);
        };
        let chunk = buf.read_bytes();
        if out.len().saturating_add(chunk.len()) > MF_MAX_BUFFER_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        out.extend_from_slice(&chunk);
    }
    Ok(ExtractedSample {
        bytes: out,
        timestamp_100ns: ts,
        duration_100ns: dur,
        stride_override,
        attrs,
    })
}

unsafe fn extract_sample_bytes(sample_ptr: *mut MfComObject) -> Result<(Vec<u8>, i64, i64), i32> {
    let extracted = unsafe { extract_sample_bytes_and_attrs(sample_ptr) }?;
    Ok((
        extracted.bytes,
        extracted.timestamp_100ns,
        extracted.duration_100ns,
    ))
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
            if let Some(dxgi_buf) = buf_obj.as_dxgi_buffer() {
                return dxgi_buf.write_contiguous_bytes(bytes);
            }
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
    }
    for p in [pdw_in_min, pdw_in_max, pdw_out_min, pdw_out_max] {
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
        BuiltinMftKind::Vp9Decoder => {
            if dw_type_index != 0 {
                return MF_E_NO_MORE_TYPES;
            }
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
                store.set_guid(MF_MT_SUBTYPE, MF_VIDEO_FORMAT_VP90),
                store.set_u32(MF_MT_COMPRESSED, 1),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
        }
        BuiltinMftKind::VideoProcessor => {
            let Some(info) = VPROC_INPUT_TYPES.get(dw_type_index as usize) else {
                return MF_E_NO_MORE_TYPES;
            };
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
                store.set_guid(MF_MT_SUBTYPE, info.guid_subtype),
                store.set_u32(MF_MT_COMPRESSED, 0),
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
        BuiltinMftKind::H264Decoder
        | BuiltinMftKind::HevcDecoder
        | BuiltinMftKind::Av1Decoder
        | BuiltinMftKind::Vp9Decoder => {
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
                } else if mft.kind == BuiltinMftKind::Av1Decoder {
                    guard
                        .av1_in
                        .as_ref()
                        .map(|f| (f.width, f.height, f.fps_num, f.fps_den))
                } else {
                    guard
                        .vp9_in
                        .as_ref()
                        .map(|f| (f.width, f.height, f.fps_num, f.fps_den))
                }
            };
            let Some((width, height, fps_num, fps_den)) = vid_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let candidates: &[H264OutputFormat] = &[
                H264OutputFormat::Nv12,
                H264OutputFormat::I420,
                H264OutputFormat::Rgb32,
                H264OutputFormat::Argb32,
                H264OutputFormat::P010,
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
        BuiltinMftKind::VideoProcessor => {
            let vproc_in = {
                let guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.vproc_pending_in.or(guard.vproc_in)
            };
            let Some(in_fmt) = vproc_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let Some(&out_pix) = VPROC_OUTPUT_FORMATS.get(dw_type_index as usize) else {
                return MF_E_NO_MORE_TYPES;
            };
            let out_fmt = VideoProcessorFormat {
                pixel_fmt: out_pix,
                width: in_fmt.width,
                height: in_fmt.height,
                fps_num: in_fmt.fps_num,
                fps_den: in_fmt.fps_den,
                stride: 0,
                matrix: in_fmt.matrix,
                range: in_fmt.range,
            };
            let hr = out_fmt.populate_media_type(&store);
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
            guard.opus_in = None;
            guard.opus_decoder = None;
            guard.h264_in = None;
            guard.h264_decoder = None;
            guard.h264_pending.clear();
            guard.hevc_in = None;
            guard.hevc_decoder = None;
            guard.hevc_pending.clear();
            guard.av1_in = None;
            guard.av1_decoder = None;
            guard.av1_pending.clear();
            guard.vp9_in = None;
            guard.vp9_decoder = None;
            guard.vp9_pending.clear();
            guard.vproc_in = None;
            guard.vproc_pending_in = None;
            guard.vproc_needs_out_reconfig = false;
            guard.draining = false;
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
            if mft.kind == BuiltinMftKind::VideoProcessor {
                let out_fmt = match VideoProcessorFormat::from_media_type(store, false) {
                    Ok(f) => f,
                    Err(hr) => return hr,
                };
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let Some(in_fmt) = guard.vproc_pending_in.or(guard.vproc_in) else {
                    return MF_E_TRANSFORM_TYPE_NOT_SET;
                };
                if out_fmt.width != in_fmt.width || out_fmt.height != in_fmt.height {
                    return MF_E_INVALIDMEDIATYPE;
                }
                if !test_only {
                    guard.vproc_out = Some(out_fmt);
                    guard.vproc_needs_out_reconfig = false;
                    if let Some(new_in) = guard.vproc_pending_in.take() {
                        guard.vproc_in = Some(new_in);
                    }
                }
                return S_OK;
            }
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
                guard.h264_pending.clear();
                guard.h264_last_ts = 0;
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
        BuiltinMftKind::Vp9Decoder => {
            let (fmt, dec) = match parse_vp9_input_media_type(store) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            if !test_only {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.vp9_in = Some(fmt);
                guard.vp9_decoder = dec;
                guard.vp9_pending.clear();
                guard.vp9_last_ts = 0;
            }
        }
        BuiltinMftKind::VideoProcessor => {
            let fmt = match VideoProcessorFormat::from_media_type(store, true) {
                Ok(f) => f,
                Err(hr) => return hr,
            };
            if !test_only {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(out) = guard.vproc_out {
                    if out.width != fmt.width || out.height != fmt.height {
                        guard.vproc_needs_out_reconfig = true;
                    }
                }
                guard.vproc_in = Some(fmt);
                guard.vproc_pending_in = None;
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
            guard.opus_out = None;
            guard.aac_out = None;
            guard.h264_out = None;
            guard.hevc_out = None;
            guard.av1_out = None;
            guard.vp9_out = None;
            guard.vproc_out = None;
            guard.vproc_needs_out_reconfig = false;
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
        BuiltinMftKind::H264Decoder
            | BuiltinMftKind::HevcDecoder
            | BuiltinMftKind::Av1Decoder
            | BuiltinMftKind::Vp9Decoder
    ) {
        let mut guard = mft
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dims = if mft.kind == BuiltinMftKind::H264Decoder {
            guard.h264_in.as_ref().map(|f| (f.width, f.height))
        } else if mft.kind == BuiltinMftKind::HevcDecoder {
            guard.hevc_in.as_ref().map(|f| (f.width, f.height))
        } else if mft.kind == BuiltinMftKind::Av1Decoder {
            guard.av1_in.as_ref().map(|f| (f.width, f.height))
        } else {
            guard.vp9_in.as_ref().map(|f| (f.width, f.height))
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
            } else if mft.kind == BuiltinMftKind::Av1Decoder {
                guard.av1_out = Some(out_fmt);
            } else {
                guard.vp9_out = Some(out_fmt);
            }
        }
        return S_OK;
    }
    if mft.kind == BuiltinMftKind::VideoProcessor {
        let out_fmt = match VideoProcessorFormat::from_media_type(store, false) {
            Ok(f) => f,
            Err(hr) => return hr,
        };
        let mut guard = mft
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(in_fmt) = guard.vproc_pending_in.or(guard.vproc_in) else {
            return MF_E_TRANSFORM_TYPE_NOT_SET;
        };
        if out_fmt.width != in_fmt.width || out_fmt.height != in_fmt.height {
            return MF_E_INVALIDMEDIATYPE;
        }
        if !test_only {
            guard.vproc_out = Some(out_fmt);
            guard.vproc_needs_out_reconfig = false;
            if let Some(new_in) = guard.vproc_pending_in.take() {
                guard.vproc_in = Some(new_in);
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
        BuiltinMftKind::H264Decoder
        | BuiltinMftKind::HevcDecoder
        | BuiltinMftKind::Av1Decoder
        | BuiltinMftKind::Vp9Decoder
        | BuiltinMftKind::VideoProcessor => {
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
        BuiltinMftKind::Vp9Decoder => {
            let Some(fmt) = &guard.vp9_in else {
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
        BuiltinMftKind::VideoProcessor => {
            let Some(fmt) = guard.vproc_in else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            let hr = fmt.populate_media_type(&store);
            if hr != S_OK {
                return hr;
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
            BuiltinMftKind::H264Decoder
                | BuiltinMftKind::HevcDecoder
                | BuiltinMftKind::Av1Decoder
                | BuiltinMftKind::Vp9Decoder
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
            } else if mft.kind == BuiltinMftKind::Av1Decoder {
                guard
                    .av1_in
                    .as_ref()
                    .zip(guard.av1_out)
                    .map(|(f, o)| (f.width, f.height, f.fps_num, f.fps_den, o))
            } else {
                guard
                    .vp9_in
                    .as_ref()
                    .zip(guard.vp9_out)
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
        if mft.kind == BuiltinMftKind::VideoProcessor {
            let Some(fmt) = guard.vproc_out else {
                return MF_E_TRANSFORM_TYPE_NOT_SET;
            };
            drop(guard);
            let store = Arc::new(MfAttributesStore::new());
            let hr = fmt.populate_media_type(&store);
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
            | BuiltinMftKind::Av1Decoder
            | BuiltinMftKind::Vp9Decoder
            | BuiltinMftKind::VideoProcessor => None,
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
    let flags = if guard.queued.is_none() && !guard.draining {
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
        || !guard.h264_pending.is_empty()
        || !guard.hevc_pending.is_empty()
        || !guard.av1_pending.is_empty()
        || !guard.vp9_pending.is_empty()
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
            guard.h264_pending.clear();
            guard.h264_last_ts = 0;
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
            if let Some(dec) = &mut guard.vp9_decoder {
                dec.reset();
            }
            guard.vp9_pending.clear();
            guard.vp9_last_ts = 0;
            guard.vproc_pending_in = None;
            guard.vproc_needs_out_reconfig = false;
            guard.draining = false;
            if let Some(dec) = &mut guard.opus_decoder {
                dec.reset();
                guard.opus_pre_skip_rem = usize::from(dec.pre_skip);
            }
            S_OK
        }
        MFT_MESSAGE_COMMAND_DRAIN => {
            {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.draining = true;
            }
            if mft.kind == BuiltinMftKind::H264Decoder {
                let mut guard = mft
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let (Some(in_fmt), Some(out_fmt)) = (guard.h264_in.clone(), guard.h264_out) {
                    let default_dur = ((u128::from(in_fmt.fps_den.max(1)) * 10_000_000u128)
                        / u128::from(in_fmt.fps_num.max(1)))
                        as i64;
                    if let Some(queued) = guard.queued.take() {
                        match decode_h264_mft_packet(
                            &queued.bytes,
                            &mut guard.h264_decoder,
                            &in_fmt,
                            out_fmt,
                        ) {
                            Ok((Some(out), dec_dur)) => {
                                let dur = if queued.duration_100ns > 0 {
                                    queued.duration_100ns
                                } else {
                                    dec_dur
                                };
                                guard.h264_last_ts = queued.timestamp_100ns.saturating_add(dur);
                                if let Err(hr) = push_bounded_pending_frame(
                                    &mut guard.h264_pending,
                                    (out, queued.timestamp_100ns, dur),
                                ) {
                                    return hr;
                                }
                            }
                            Ok((None, _)) => {}
                            Err(hr) => return hr,
                        }
                    }
                    if let Some(dec) = &mut guard.h264_decoder {
                        let remaining = dec.drain_output();
                        let mut ts = guard.h264_last_ts;
                        for frame in remaining {
                            let encoded = match frame
                                .encode_as_with_colorimetry(out_fmt, in_fmt.colorimetry)
                            {
                                Ok(b) => b,
                                Err(hr) => return hr,
                            };
                            if let Err(hr) = push_bounded_pending_frame(
                                &mut guard.h264_pending,
                                (encoded, ts, default_dur),
                            ) {
                                return hr;
                            }
                            ts = ts.saturating_add(default_dur);
                        }
                        guard.h264_last_ts = ts;
                    }
                }
                return S_OK;
            }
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
                                    if let Err(hr) =
                                        push_bounded_pending_frame(&mut guard.hevc_pending, f)
                                    {
                                        return hr;
                                    }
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
                            let encoded = match frame
                                .encode_as_with_colorimetry(out_fmt, in_fmt.colorimetry)
                            {
                                Ok(b) => b,
                                Err(hr) => return hr,
                            };
                            if let Err(hr) = push_bounded_pending_frame(
                                &mut guard.hevc_pending,
                                (encoded, ts, dur),
                            ) {
                                return hr;
                            }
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
    let extracted = match unsafe { extract_sample_bytes_and_attrs(p_sample) } {
        Ok(v) => v,
        Err(hr) => return hr,
    };
    let (bytes, ts, dur, stride_override, sample_attrs) = (
        extracted.bytes,
        extracted.timestamp_100ns,
        extracted.duration_100ns,
        extracted.stride_override,
        extracted.attrs,
    );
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
        BuiltinMftKind::Vp9Decoder => guard.vp9_in.is_some() && guard.vp9_out.is_some(),
        BuiltinMftKind::VideoProcessor => guard.vproc_in.is_some() && guard.vproc_out.is_some(),
    };
    if !types_set {
        return MF_E_TRANSFORM_TYPE_NOT_SET;
    }
    if guard.draining || guard.queued.is_some() {
        return MF_E_NOTACCEPTING;
    }
    if mft.kind == BuiltinMftKind::VideoProcessor {
        if let (Some(cur_in), Some(attrs)) = (guard.vproc_in, sample_attrs.as_ref()) {
            let mut next_in = cur_in;
            let mut changed = false;
            if let Ok(sz) = attrs.get_u64(MF_MT_FRAME_SIZE) {
                let nw = (sz >> 32) as u32;
                let nh = (sz & 0xFFFF_FFFF) as u32;
                if nw > 0
                    && nh > 0
                    && nw <= 16_384
                    && nh <= 16_384
                    && (nw != cur_in.width || nh != cur_in.height)
                {
                    next_in.width = nw;
                    next_in.height = nh;
                    changed = true;
                }
            }
            if let Ok(sub) = attrs.get_guid(MF_MT_SUBTYPE) {
                if let Some(pf) = VideoPixelFormat::from_subtype(sub) {
                    if pf.is_yuv_input() && pf != cur_in.pixel_fmt {
                        next_in.pixel_fmt = pf;
                        changed = true;
                    }
                }
            }
            if let Ok(st) = attrs.get_u32(MF_MT_DEFAULT_STRIDE) {
                let candidate_stride = st as i32;
                if candidate_stride == i32::MIN {
                    return MF_E_INVALIDMEDIATYPE;
                }
                if candidate_stride != 0 {
                    let Some(min_row) = next_in.pixel_fmt.min_row_bytes(next_in.width) else {
                        return MF_E_INVALIDMEDIATYPE;
                    };
                    if (candidate_stride.unsigned_abs() as usize) < min_row {
                        return MF_E_INVALIDMEDIATYPE;
                    }
                }
                next_in.stride = candidate_stride;
            }
            let Some(frame_bytes) = next_in.pixel_fmt.frame_byte_size_with_stride(
                next_in.width,
                next_in.height,
                next_in.stride,
            ) else {
                return MF_E_INVALIDMEDIATYPE;
            };
            if frame_bytes > MF_MAX_BUFFER_BYTES {
                return E_OUTOFMEMORY;
            }
            if let Ok(mat) = attrs.get_u32(crate::mfplat_h264::MF_MT_YUV_MATRIX) {
                next_in.matrix = YuvMatrix::from_mf_transfer_matrix(
                    mat,
                    next_in.width,
                    next_in.height,
                    next_in.pixel_fmt.is_high_bit_depth(),
                );
            }
            if let Ok(rng) = attrs.get_u32(crate::mfplat_h264::MF_MT_VIDEO_NOMINAL_RANGE) {
                next_in.range = NominalRange::from_mf_nominal_range(rng);
            }
            if changed {
                guard.vproc_pending_in = Some(next_in);
                guard.vproc_needs_out_reconfig = true;
            } else if next_in != cur_in {
                guard.vproc_in = Some(next_in);
            }
        }
    }
    guard.queued = Some(QueuedMftSample {
        bytes,
        timestamp_100ns: ts,
        duration_100ns: dur,
        stride_override,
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
    if c_output_buffer_count == 0 || c_output_buffer_count > MAX_MFT_OUTPUT_BUFFERS {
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
            BuiltinMftKind::Vp9Decoder => guard.vp9_in.is_some() && guard.vp9_out.is_some(),
            BuiltinMftKind::VideoProcessor => guard.vproc_in.is_some() && guard.vproc_out.is_some(),
        };
        if !types_set {
            return MF_E_TRANSFORM_TYPE_NOT_SET;
        }
        if mft.kind == BuiltinMftKind::VideoProcessor && guard.vproc_needs_out_reconfig {
            if let Some(new_in) = guard.vproc_pending_in {
                guard.vproc_in = Some(new_in);
            }
            out_desc.dw_status = MFT_OUTPUT_DATA_BUFFER_FORMAT_CHANGE;
            unsafe { ptr::write_unaligned(p_output_samples, out_desc) };
            return MF_E_TRANSFORM_STREAM_CHANGE;
        }
        if mft.kind == BuiltinMftKind::Av1Decoder {
            if let Some(frame) = guard.av1_pending.pop_front() {
                frame
            } else {
                let Some(queued) = guard.queued.take() else {
                    return MF_E_TRANSFORM_NEED_MORE_INPUT;
                };
                let (Some(in_fmt), Some(out_fmt)) = (guard.av1_in.clone(), guard.av1_out) else {
                    return MF_E_TRANSFORM_TYPE_NOT_SET;
                };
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
                            if let Err(hr) = push_bounded_pending_frame(&mut guard.av1_pending, f) {
                                return hr;
                            }
                        }
                    }
                    Err(hr) => return hr,
                }
                match guard.av1_pending.pop_front() {
                    Some(frame) => frame,
                    None => return MF_E_TRANSFORM_NEED_MORE_INPUT,
                }
            }
        } else if mft.kind == BuiltinMftKind::Vp9Decoder {
            if let Some(frame) = guard.vp9_pending.pop_front() {
                frame
            } else {
                let Some(queued) = guard.queued.take() else {
                    return MF_E_TRANSFORM_NEED_MORE_INPUT;
                };
                let (Some(in_fmt), Some(out_fmt)) = (guard.vp9_in.clone(), guard.vp9_out) else {
                    return MF_E_TRANSFORM_TYPE_NOT_SET;
                };
                match decode_vp9_mft_packet(
                    &queued.bytes,
                    &mut guard.vp9_decoder,
                    &in_fmt,
                    out_fmt,
                    queued.timestamp_100ns,
                    queued.duration_100ns,
                ) {
                    Ok(frames) => {
                        for f in frames {
                            guard.vp9_last_ts = f.1.saturating_add(f.2);
                            if let Err(hr) = push_bounded_pending_frame(&mut guard.vp9_pending, f) {
                                return hr;
                            }
                        }
                    }
                    Err(hr) => return hr,
                }
                match guard.vp9_pending.pop_front() {
                    Some(frame) => frame,
                    None => return MF_E_TRANSFORM_NEED_MORE_INPUT,
                }
            }
        } else if mft.kind == BuiltinMftKind::H264Decoder {
            if let Some(frame) = guard.h264_pending.pop_front() {
                frame
            } else {
                let Some(queued) = guard.queued.take() else {
                    return MF_E_TRANSFORM_NEED_MORE_INPUT;
                };
                let (Some(in_fmt), Some(out_fmt)) = (guard.h264_in.clone(), guard.h264_out) else {
                    return MF_E_TRANSFORM_TYPE_NOT_SET;
                };
                match decode_h264_mft_packet(
                    &queued.bytes,
                    &mut guard.h264_decoder,
                    &in_fmt,
                    out_fmt,
                ) {
                    Ok((Some(out), dec_dur)) => {
                        let dur = if queued.duration_100ns > 0 {
                            queued.duration_100ns
                        } else {
                            dec_dur
                        };
                        guard.h264_last_ts = queued.timestamp_100ns.saturating_add(dur);
                        (out, queued.timestamp_100ns, dur)
                    }
                    Ok((None, _)) => return MF_E_TRANSFORM_NEED_MORE_INPUT,
                    Err(hr) => return hr,
                }
            }
        } else if mft.kind == BuiltinMftKind::HevcDecoder {
            if let Some(frame) = guard.hevc_pending.pop_front() {
                frame
            } else {
                let Some(queued) = guard.queued.take() else {
                    return MF_E_TRANSFORM_NEED_MORE_INPUT;
                };
                let (Some(in_fmt), Some(out_fmt)) = (guard.hevc_in.clone(), guard.hevc_out) else {
                    return MF_E_TRANSFORM_TYPE_NOT_SET;
                };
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
                            if let Err(hr) = push_bounded_pending_frame(&mut guard.hevc_pending, f)
                            {
                                return hr;
                            }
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
                guard.draining = false;
                return MF_E_TRANSFORM_NEED_MORE_INPUT;
            };
            match mft.kind {
                BuiltinMftKind::PcmConverter => {
                    let (Some(src_fmt), Some(dst_fmt)) = (guard.pcm_in, guard.pcm_out) else {
                        return MF_E_TRANSFORM_TYPE_NOT_SET;
                    };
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
                    let (Some(in_fmt), Some(out_fmt)) = (guard.flac_in.clone(), guard.flac_out)
                    else {
                        return MF_E_TRANSFORM_TYPE_NOT_SET;
                    };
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
                    let (Some(in_fmt), Some(out_fmt)) = (guard.mp3_in, guard.mp3_out) else {
                        return MF_E_TRANSFORM_TYPE_NOT_SET;
                    };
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
                    let (Some(in_fmt), Some(out_fmt)) = (guard.vorbis_in.clone(), guard.vorbis_out)
                    else {
                        return MF_E_TRANSFORM_TYPE_NOT_SET;
                    };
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
                    let (Some(in_fmt), Some(out_fmt)) = (guard.opus_in.clone(), guard.opus_out)
                    else {
                        return MF_E_TRANSFORM_TYPE_NOT_SET;
                    };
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
                            if ch == 0 {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                            let total_frames = pcm.len() / ch;
                            let skip = guard.opus_pre_skip_rem.min(total_frames);
                            guard.opus_pre_skip_rem -= skip;
                            let skip_samples = skip.saturating_mul(ch).min(pcm.len());
                            let sliced = &pcm[skip_samples..];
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
                    let (Some(in_fmt), Some(out_fmt)) = (guard.aac_in.clone(), guard.aac_out)
                    else {
                        return MF_E_TRANSFORM_TYPE_NOT_SET;
                    };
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
                BuiltinMftKind::VideoProcessor => {
                    let (Some(in_fmt), Some(out_fmt)) = (guard.vproc_in, guard.vproc_out) else {
                        return MF_E_TRANSFORM_TYPE_NOT_SET;
                    };
                    let stride = queued.stride_override.unwrap_or(in_fmt.stride);
                    let opts = ColorConvertOptions {
                        matrix: in_fmt.matrix,
                        range: in_fmt.range,
                        upsample: crate::mfplat_com::mfplat_video_color::ChromaUpsample::Bilinear,
                        output_linear: false,
                    };
                    match convert_video_frame(
                        &queued.bytes,
                        in_fmt.width,
                        in_fmt.height,
                        in_fmt.pixel_fmt,
                        stride,
                        out_fmt.pixel_fmt,
                        opts,
                    ) {
                        Ok(out) => {
                            let default_dur = ((u128::from(in_fmt.fps_den.max(1)) * 10_000_000u128)
                                / u128::from(in_fmt.fps_num.max(1)))
                                as i64;
                            let dur = if queued.duration_100ns > 0 {
                                queued.duration_100ns
                            } else {
                                default_dur
                            };
                            (out, queued.timestamp_100ns, dur)
                        }
                        Err(err) => return err.to_hresult(),
                    }
                }
                BuiltinMftKind::H264Decoder
                | BuiltinMftKind::HevcDecoder
                | BuiltinMftKind::Av1Decoder
                | BuiltinMftKind::Vp9Decoder => {
                    return E_FAIL;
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
        let Some(add_raw) = (unsafe { com_vtable_slot(smp_obj.cast(), 42) }) else {
            unsafe {
                crate::mfplat_com::mf_release_impl(buf_obj);
                crate::mfplat_com::mf_release_impl(smp_obj);
            }
            return E_FAIL;
        };
        let add_hr = unsafe {
            let add_fn: crate::mfplat_com::MfSampleAddBufFn = std::mem::transmute(add_raw);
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
    if guard.stats.qw_num_samples_received >= MAX_SINK_WRITER_SAMPLES {
        return E_OUTOFMEMORY;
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
    if guard.stats.qw_num_samples_received >= MAX_SINK_WRITER_SAMPLES {
        return E_OUTOFMEMORY;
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
    if guard.stats.qw_num_samples_received >= MAX_SINK_WRITER_SAMPLES {
        return E_OUTOFMEMORY;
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
        guard.payload_bytes.clear();
        guard.payload_bytes.shrink_to_fit();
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

            // 3. Built-in H.264, HEVC, AV1, and VP9 decoders are discovered; unsupported codecs (VP8) return empty list.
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
            let mut vp9_acts = ptr::null_mut();
            let mut vp9_cnt = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &vp9_in,
                    ptr::null(),
                    &mut vp9_acts,
                    &mut vp9_cnt,
                ),
                S_OK
            );
            assert_eq!(vp9_cnt, 1);
            let act_vp9 = *vp9_acts;
            let get_guid_vp9: FnGetGuid = vslot(act_vp9, 10);
            let mut vp9_clsid = ZERO_GUID;
            assert_eq!(
                get_guid_vp9(act_vp9, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut vp9_clsid),
                S_OK
            );
            assert_eq!(vp9_clsid, CLSID_AL_VP9_DECODER_MFT);
            let rel_vp9: FnRelease = vslot(act_vp9, 2);
            assert_eq!(rel_vp9(act_vp9), 0);
            mf_task_mem_free(vp9_acts.cast());

            let vp8_in = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_VP80,
            };
            let mut vid_acts = 1usize as *mut *mut MfComObject;
            let mut vid_cnt = 99u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &vp8_in,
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
            assert_eq!(n_clsids, 11);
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
            assert!(clsid_slice.contains(&CLSID_AL_VP9_DECODER_MFT));
            assert!(clsid_slice.contains(&CLSID_AL_VIDEO_PROCESSOR_MFT));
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
                            frames.push(read_sample_bytes(smp));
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

    #[test]
    fn vp9_decoder_mft_and_source_reader_end_to_end() {
        use crate::mfplat_com::MfPropVariant;
        use crate::mfplat_ebml::mfplat_vp9::tests::{
            decode_hex, fnv1a64, parse_ivf_packets, INTER_ODD_ALTREF_IVF_HEX,
        };
        let plat = MfPlatformState::new();
        unsafe {
            // 1. Activate CLSID_AL_VP9_DECODER_MFT via MFTEnumEx for MF_VIDEO_FORMAT_VP90.
            let in_info = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_VP90,
            };
            let mut acts = ptr::null_mut();
            let mut cnt = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &in_info,
                    ptr::null(),
                    &mut acts,
                    &mut cnt,
                ),
                S_OK
            );
            assert_eq!(cnt, 1);
            let act = *acts;
            let get_guid: FnGetGuid = vslot(act, 10);
            let mut clsid = ZERO_GUID;
            assert_eq!(
                get_guid(act, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut clsid),
                S_OK
            );
            assert_eq!(clsid, CLSID_AL_VP9_DECODER_MFT);

            let act_fn: FnActActivate = vslot(act, 33);
            let mut mft_raw: *mut c_void = ptr::null_mut();
            assert_eq!(act_fn(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
            let mft: *mut MfComObject = mft_raw.cast();
            let set_in: FnMftSetType = vslot(mft, 15);
            let set_out: FnMftSetType = vslot(mft, 16);
            let proc_msg: FnMftProcMsg = vslot(mft, 23);
            let proc_in: FnMftProcIn = vslot(mft, 24);
            let proc_out: FnMftProcOut = vslot(mft, 25);
            let rel_mft: FnRelease = vslot(mft, 2);
            let act_rel: FnRelease = vslot(act, 2);

            // Decode inter_odd_altref.ivf packets directly through CLSID_AL_VP9_DECODER_MFT
            // (odd dimensions 170x114 + superframes + show_existing_frame).
            let ivf = decode_hex(INTER_ODD_ALTREF_IVF_HEX);
            let (w, h, pkts) = parse_ivf_packets(&ivf);
            assert_eq!((w, h), (170, 114));

            let mut in_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
            let sg: FnSetGuid = vslot(in_mt, 24);
            let su64: FnSetU64 = vslot(in_mt, 22);
            assert_eq!(sg(in_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sg(in_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_VP90), S_OK);
            assert_eq!(
                su64(
                    in_mt,
                    &MF_MT_FRAME_SIZE,
                    (u64::from(w) << 32) | u64::from(h)
                ),
                S_OK
            );
            assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);
            let rel_mt: FnRelease = vslot(in_mt, 2);
            rel_mt(in_mt);

            let mut out_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut out_mt), S_OK);
            let sgo: FnSetGuid = vslot(out_mt, 24);
            assert_eq!(sgo(out_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sgo(out_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_I420), S_OK);
            assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);
            let rel_omt: FnRelease = vslot(out_mt, 2);
            rel_omt(out_mt);

            let drain_mft =
                |mft_obj: *mut MfComObject, po: FnMftProcOut, out: &mut Vec<Vec<u8>>| loop {
                    let mut odb = MftOutputDataBuffer {
                        dw_stream_id: 0,
                        p_sample: ptr::null_mut(),
                        dw_status: 0,
                        p_events: ptr::null_mut(),
                    };
                    let mut status = 0u32;
                    let hr = po(mft_obj, 0, 1, &mut odb, &mut status);
                    if hr == MF_E_TRANSFORM_NEED_MORE_INPUT {
                        break;
                    }
                    assert_eq!(hr, S_OK);
                    assert!(!odb.p_sample.is_null());
                    out.push(read_sample_bytes(odb.p_sample));
                    let rel: FnRelease = vslot(odb.p_sample, 2);
                    rel(odb.p_sample);
                };

            let mut mft_got = Vec::with_capacity(290_700);
            let mut mft_frames = 0usize;
            let mut ts = 0i64;
            for pkt in &pkts {
                let smp = make_sample_with_bytes(&plat, pkt, ts);
                ts += 400_000;
                assert_eq!(proc_in(mft, 0, smp, 0), S_OK);
                let rs: FnRelease = vslot(smp, 2);
                rs(smp);
                let mut out_vec: Vec<Vec<u8>> = Vec::new();
                drain_mft(mft, proc_out, &mut out_vec);
                for f in out_vec {
                    mft_got.extend_from_slice(&f);
                    mft_frames += 1;
                }
            }
            assert_eq!(mft_frames, 10);
            assert_eq!(mft_got.len(), 290_700);
            assert_eq!(
                fnv1a64(&mft_got),
                0x6ffc_5be2_f349_10e8,
                "MFT I420 hash mismatch"
            );
            assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_FLUSH, 0), S_OK);

            // Also verify ARGB32 output mode on MFT.
            let mut argb_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut argb_mt), S_OK);
            let sga: FnSetGuid = vslot(argb_mt, 24);
            assert_eq!(sga(argb_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sga(argb_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_ARGB32), S_OK);
            assert_eq!(set_out(mft, 0, argb_mt, 0), S_OK);
            let rel_amt: FnRelease = vslot(argb_mt, 2);
            rel_amt(argb_mt);
            let smp0 = make_sample_with_bytes(&plat, &pkts[0], 0);
            assert_eq!(proc_in(mft, 0, smp0, 0), S_OK);
            let rs0: FnRelease = vslot(smp0, 2);
            rs0(smp0);
            let mut argb_out: Vec<Vec<u8>> = Vec::new();
            drain_mft(mft, proc_out, &mut argb_out);
            assert_eq!(argb_out.len(), 1);
            assert_eq!(argb_out[0].len(), (w * h * 4) as usize);

            rel_mft(mft);
            assert_eq!(act_rel(act), 0);
            mf_task_mem_free(acts.cast());

            // 2. End-to-end IMFSourceReader on WebM (V_VP9) and MP4 (vp09/vpcC).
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

            for (name, hex_data, fw, fh, exp_nf, exp_bytes, exp_hash) in [
                (
                    "inter_webm.webm",
                    INTER_WEBM_HEX,
                    128u32,
                    96u32,
                    12usize,
                    221_184usize,
                    0x2a5a_86cf_8dac_c73du64,
                ),
                (
                    "inter_mp4.mp4",
                    INTER_MP4_HEX,
                    128u32,
                    96u32,
                    12usize,
                    221_184usize,
                    0x2a5a_86cf_8dac_c73du64,
                ),
            ] {
                let bytes = decode_hex(hex_data);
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
                            frames.push(read_sample_bytes(smp));
                            let rs: FnRelease = vslot(smp, 2);
                            rs(smp);
                        }
                    }
                    frames
                };

                set_out_fmt(MF_VIDEO_FORMAT_I420);
                let i420_frames = read_all();
                assert_eq!(i420_frames.len(), exp_nf, "{name} I420 frame count");
                let mut all = Vec::with_capacity(exp_bytes);
                for f in &i420_frames {
                    assert_eq!(f.len(), (fw * fh * 3 / 2) as usize);
                    all.extend_from_slice(f);
                }
                assert_eq!(all.len(), exp_bytes, "{name} byte count");
                assert_eq!(fnv1a64(&all), exp_hash, "{name} SourceReader I420 hash");

                // Seek/flush back to 0 and verify NV12, RGB32, ARGB32 outputs.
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
                assert_eq!(nv12_frames.len(), exp_nf, "{name} NV12 count after seek");
                assert_eq!(nv12_frames[0].len(), (fw * fh * 3 / 2) as usize);

                assert_eq!(set_pos(sr, &ZERO_GUID, &zero_pos), S_OK);
                set_out_fmt(MF_VIDEO_FORMAT_RGB32);
                let rgb_frames = read_all();
                assert_eq!(rgb_frames.len(), exp_nf, "{name} RGB32 count after seek");
                assert_eq!(rgb_frames[0].len(), (fw * fh * 4) as usize);

                assert_eq!(set_pos(sr, &ZERO_GUID, &zero_pos), S_OK);
                set_out_fmt(MF_VIDEO_FORMAT_ARGB32);
                let argb_frames = read_all();
                assert_eq!(argb_frames.len(), exp_nf, "{name} ARGB32 count after seek");
                assert_eq!(argb_frames[0].len(), (fw * fh * 4) as usize);

                rel_sr(sr);
            }
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    const INTER_WEBM_HEX: &str = concat!(
        "1a45dfa39f4286810142f7810142f2810442f381084282847765626d428781024285810218538067010000000000",
        "2615114d9b74ba4dbb8b53ab841549a96653ac81a14dbb8b53ab841654ae6b53ac81d64dbb8c53ab841254c36753",
        "ac8201234dbb8c53ab841c53bb6b53ac8225ffec0100000000000059000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000001549a966b02ad7b1830f42404d808c4c6176663632",
        "2e332e31303057418c4c61766636322e332e313030448988407e0000000000001654ae6bc8ae010000000000003f",
        "d7810173c588ef7286aa7ad62f5a9c810022b59c83756e648881008685565f56503983810123e3838402625a00e0",
        "90b08180ba81609a810255b08455b981011254c367407f73739f63c08067c89945a387454e434f44455244878c4c",
        "61766636322e332e3130307373da63c08b63c588ef7286aa7ad62f5a67c8a545a387454e434f4445524487984c61",
        "766336322e31312e313030206c69627670782d76703967c8a145a3884455524154494f4e44879330303a30303a30",
        "302e343830303030303030001f43b6756451e78100a34b7d81000080824983420007f005f60038241c1836000600",
        "7fd59e2fcbf7b1fc7f72deafd4fabe89ee1fcaf0bebfdf4bea3d27aef57ebfd67c4fcda37d47c4ff7b44faaf444d",
        "d7d9be7f71754f93bdf81f0ce13bd2ed4bdddd783da760dfbbf77a4bae0655f7eef25a6754ca29633823109e04fb",
        "5d2000007fce0d82dc3afa6aaa3cf7a9f1f1404c8a0ffc764c92642b052af7fac1e8369d8ea7b0385d06adff70f0",
        "ab8137e56b4e5fb270d77d1b1198c4a42e339319ebd149e1a4d299600a1c6e535c1d92b028be59e1020fba8b17a6",
        "d633da3f9c0154bb35e35a2c76d3e6b6ca6f976cc80af0e1c7fb10d9001a73b7a837363f2ed57abb4725f3e32668",
        "38f5b368b7f31d80674891226bef9ffe08c3583e41bed4b21bd268755d4bdb11033d7ffeda8cab7c0ede8c9e4a48",
        "6b08b930a96221a939ee7e1cf5f6e0b692ff80307d910f0221c753fafb1cee42af6967945b0863a3a3081c0e7934",
        "9dd922e898ac2f133f870b68f3832a2396990049f8c018bfb4238bdf7f2b3a719c65dc519b22cfde8ef937638607",
        "0b0964be7c87026e7587c97b7770c14b62d62b5882ea920169de43c1d44b461614cc4df1fdc495c8491c621023be",
        "9ae7fbf06bf75027c867d6fe72bcffd77d8b47c2d89ee6347c163867d9765fd3236112cb5fa47228064c0c7c0fe8",
        "e0770e349b7d06ff86ff788b6de195580a9c62c057450e8632828ff6dff7c859e789038330d00b307e24134b5ad7",
        "edc23f1265047dd778fa459d177a72db0df472d89e1bf3c6792108d22de2afb2cd90b83e36ed8a5d6cec01f623b9",
        "01ed1d641c78f61d2f4ac7a5ad88d86faa1944a75fa9f1bf8da0021bcd1f4e7e72b8c6b93f36ef9a07b8d3a297f2",
        "f0c7751b4809014fb92ec897166d77a8b52287258d6873949dd9746b714a80ae2fc8ed2aa67a3ed53ff3ad637e62",
        "a1628c6a87009b36d25d3b76fbf05eecdef5d4ec5cb807d71927e5fa6a060da9a768e92b79a4e62c8a84f30b18ba",
        "c4fffb1fbdfaaddfce50a25120c6b3a3a9b00c27ab1f82e089a91f5e7f40f12494b6fa1deaef6ed165a1d30a17fe",
        "63fc7c23dae5c341bfcc15b1f5ca9cbeb316913bb5d090bc33f5dc27dcaf920e6536bb9618881bce5bfdf0116d0d",
        "a4d681d49ab38dae8b01d66c533b232e5f20c8769d3b42528bbcdb6011a3d9661d84d0030a90f03d006eef07c0a3",
        "4be7d1e5966cb3c9486677baeabda9d3a3264990dd8f9850bde4bdc13298c281805e5b82f6c76a6a59768ed80c84",
        "12ea13843055913e11fdadf3a54c305b35488a79b8ebccd47d902b275d1efcb528094e635c4859b9d608d1374de7",
        "f9552b85a6dd4a5bc2e0df5e334477b882c132eb56363eadab7efdcfb6f46c6effcce6547dbe7ee07ff1b8dd85e6",
        "4d1ffffee02ccd6236259849924b2abde9e856f55915bccf59fd0992c2923f3a9e75364c73190fa5f1141f6caa66",
        "79767d0044d21d8bb1852fc58be6822bb94251f4c71cae99c1bc92dc0d0bb68927156d96a66f1d8b163bb09e4335",
        "f13fb4550399c703edc3fd397bf836a951e0092ba7507ddd186dc29e64f4146cf9d8b75018ca45439f7a5c4e0973",
        "5e8e5128fba5e4be6e4137918c1679f33932ba429143791b16f4395e2ad7d987a9b41494c5ac3ced89563054ccf4",
        "f74e24a65c0a97fadbd30375e92bf2dbd1a3797c5d171422ad1dad7e73431b9137863568e7ca5e3ea7201765bf9e",
        "5712df93ccfe86ba40ed4cdf59c74b00d6c0bfd6744c008f47779690c9f862bde47ccc44a4e66811bf4ba007f000",
        "d1773b1ebac8c3048c9d41df41ea62b802d84da455d826c92c3072bd0e8a9e2a29affed6d675837e4461a41027b3",
        "95f662e68d7f84739587b700c7e67667747dd36fea50d84078a9762a0e3897fecaac429ea5f9bc091897be9c47f2",
        "bad937e8b68cb98e49cd9054c6f683679fbcec5c9996a149eb53d462a806e42f2d06fe3941a6b6802d6120d429ed",
        "67343c4f66717071acf719de4ef15d66f0cc4b881613faac376a93339ea55c6c258f0253ba3aed00310934844cf5",
        "8b923e7c4cf99b7d363355e4dea99317229402697bc9249f77d98c4993203358b2daa6355bffca684cd002528bef",
        "bfcfc3e382da5ae3875070434d6cf3abc3acbffadba857fe3f222d359dfff7907ffd563eb3a5ff6e57c563ad65ee",
        "72ee5ff34eebdfff85ba596c1854e96b31bfe31b5e7a306d419552f9a5ffefe563ffd174566d51360e7def0ba95d",
        "37a77faa93955aea438e7ab1f2357fec87d0e64ec3021fe3195ae96067ffaa66f1ea53609391886ec7f0dbdf4e0a",
        "d95ec6d6893693f3fe850daad450c85d6dd4bf137492c38b2ddfbaf9b0f1a2024986eccf67d9595bb7f9c629f9b8",
        "2cb0dd9c0eb59fd68ed3d77f8e1a2167adc8a7c5f900a01a230cfe38b31fffec0cbfe2d1edf4baacd3eb9769e22f",
        "7690f1544a73a4133ba9d8890bb469d5c997371fd7335e0b8a1842931ecb501b9509951cd0de228a38b525608454",
        "5aa618d532622b4d3f1579480ed86e48104a2a4ccbd6f645c5fc134f48ce53461c883b52fd9df80169899a4782fb",
        "a45f0f38279cf55cb9d695980d6fa668565b82fc59b9c7314501d96473ef4e7cec966dc1a17e1cbadffa46561ecf",
        "d64cde7f74f6f5ec984104b10306d7d47ffa6cdc334f33b4883672aec1f104f5132c0aaa02bc218df11bc848fc5f",
        "13b108b2b9947d97070dce8d642c3707df3b517f9440c242655ce7f990fe92914f5e8e2de695ad9117343763e09f",
        "43a7ef7fa78ac6b647ae70a1e71d6209d0f7112af24b59d74c97545e75296a2fbb2f7bccbdd361ae267ba7207d85",
        "4d54b01216bdd2439d14f2cf68a1ef49b34c523ed398f1fe12a7b7290b32e2c4b1f1512e85b3f2852eea06f403df",
        "6612f85633839000d9224a397d7aed277853388cbd8d6d66613baf42d390075f2207894e579c1dcb1d8142031e79",
        "97c6b315b8fd8a608917f5156cec9871f75b9c4c3cbd2e2a3f3afb027f31a142ef2f8daf1060300cb6da282320a4",
        "3898f34eb8c13d65af1c6d67c9244a4508326ed14b37c45973eb7c72182e7b234f6154c715afba63c1f92645abe7",
        "8729a77a38aad43adfba434b0deaa7e52dbf10991ff1c579e00225edc7e17bff60b829397bbe93b5fa0f39a1f30c",
        "581fa6da44f9d50606474e3e810c4695d305178cfe09054f8e9510ca5f03da9f84773da55a993d9eded3e2193637",
        "b7e871510df696e098bf4df23af203b3703516b7be6cc55435bf53d5945b3133256d8a92880dfbfdf4bc6fe71496",
        "5b58dddf7334fff493ca2ac410780ee32fe5e2dc3a7e3ed15c94f524ed3073c4b31270b613ef8537e59227cd4163",
        "c129659536030f51e5af758af3f6ede2feca2e5867789a5305e6dfeba39b22aa37ca0b8c9ac79a76cd9e7c6c9677",
        "9d9ad7cc9a59ce26e80f59fad795ffb0c7353ef6029f8ec4b874523144b1e5a73116e9afdca4a12298d8f092389d",
        "6b4ac852cdc176794424c830024ca6bef29243b80edba8965d05a4ed37593d873176cde064a6d10efac2a5f5ed5d",
        "ea87395b5da6d5a2f8e0658760605c9ef48f683d5a9389de0b802bf525ae071d3c16c2b0d1749f51ae04df62b760",
        "8e13200c0a64982679943b25edabf3d943f5d52b9e5e21087fdca32395249d52001e4d1fcacd91048c6004b9e5c1",
        "266cdbbcb3497cd6bc9d35783d78def94f6c824216ac608cbf9c2170dd8e3858543871ffe3347fe17b14507afb08",
        "34a52bf6445f254c43e7f97cd76f0f6e71344685a1f3d9df2d7e5c254a79c01fe86f9883cf526cc573b44d1b9732",
        "fd17ffbe879c51fffeaa8e7dd4f95b0454cfadff49fba3e5a60a7cd58b554db8284f0701a11bb3e6f2571c6f2166",
        "6e9154679918b6bbe1c9de1e0281bcfd75901394aca6ba24606f77cd6c91d4f97d3ef199ee4cc5c4d819a0471270",
        "a6bc44f0d9002ae8baa3c7d3a0006305c2f28dacedf472df906c280f052e08a3e8a8af752d829637753bb6d1adc5",
        "8352696fac341ff20a49aa05ecbe13a4c33494c32de3717fd12d116bfe961bc46bab18c3fdae255911180e756fca",
        "1d124cddba2fc0e0c75162570684da9a96f5994bbc79dc6f3e979fa0a062c23594af6a37f08148e94fe8c314b6d5",
        "edab582f6eb43cb09347ebdf3cfc00eae61a485000a341b68100280086004092f05138000014700deb80007f3e0b",
        "ec813cb70ba3d7dc2942d240b9090872c8164ade7e7d9a9f93572c44e8b3deec97715b6f05bf8f159f27000188d8",
        "849ca048f1702807aff39de8e7d10efd05f97b1a5636d840ea0f5e93e97c7e4be146baa80a0bb3f277a8a0a49a08",
        "ae7a4943165449e98d69d44d6caa7de97a8854ca8e1ddc9e56d096215c5a835fff2f99804052b7ff9f0be3fccd09",
        "2e8260901ddfc8747be068bbec7684c8db90c533c08f8d72467fe6870593fad0e7a943147499f40230479925b771",
        "770eb1eb0c338dd09c1786ffd18dc4c1a2bc2f9d93728ea613a348e559d8707a46bff61ffffb4bcf291383feeda0",
        "6fc4cbd1d2390ad222fe3e95966d751ebdd2ea303d343f1fcb57f81654f2317bb056a60598893c12924f64a5bb21",
        "208a721ca2f1992366e6b6e844113385d3f7610687bd4fee2c9b1a450209f589993ce30fa59e02306c2d39571d2f",
        "005a239a7541f444d0f03a7d2e1390227078a980ba71da6a5a9e2715ed569b19c424f4329fa4142188c289f17a30",
        "7157db7babd52bdc8f8251e94cdeeab6834001c1ccbf17b2352e26278606ce9475ac0b796c33f48c6593902d6f1b",
        "c8e0a3424381005000860040929c184cc0000a7fd8d4cf5f2ff68000007fcea848e27fade7e9f689f6736a5c18c6",
        "072cc443fc863402343454aeb0012117bd29055745c3bace6c186885337e0a70b067d889971a21ccafec7cdda4cd",
        "a40abbd72645615765803d162bfc0e631951ff0b85c9c3494ef0c176f6676f7f85c5b16dc63a10865a890328d478",
        "7450b5b8163d54c99229bb8b3a256e201d360bd16222e9d3c75eff852058d814366d81f0ac410530062c6207b18c",
        "dd2359a8c7a28a5467fe1331faac6b3acc652a939d18906b877620d57fb4015741410faf7d7c6791fa311fbc44e4",
        "fb38fc678a916a6ac415a5218a1ac05bf0ad4e6723eb4d772ad9e75bbb4d3f2ada72aee9ae52eeff124def44bd40",
        "ff845b7722b6a125a7bc37fba150c9d240fe557595398aba094c914e2bcc77527f9e5dc447af41c8b1494852cb85",
        "3f963b30075352c203fa0575c70b1e6de2ee208863e6b835018e1f4bbffc7bdd3223d3c2fbb11597ff613be5c5b5",
        "4b772d8c4838b74270bc44e89a2640fd28e1c906912d0997041f75ca285024bb7265788d2dc8a855277202cebe65",
        "55753022c80383b072eec6f0bee50571e3bfb208677a487d5ee951205ede0058c9f1950ad5510def1a3e3e89f3e6",
        "39e6e3c6cda74143bb84195e5a5b1e889bb0a68e1d947fcef56d8fb775a5b90ef97f2b276c24c620fca171b664a2",
        "b3e80797bc7e71d68a56e30ebb6ffe17376b12e98c92e4c44028f3d73bd1da374cfeeaa4d4a3703f278ee0f2ae78",
        "f9d3719dcad8aaaf973ce017402431d5fccf76229d1532502122d05f3799ca00a342118100780086004092f08138",
        "00000c7000007f4bbcea67660ce55535d966ddc08646f8897e8d7d4e55ba2c46f392cbee9c3dde2a57e273022708",
        "36d6cc96cdf3e4305d45095cf6fdfa6fa50bdf1bdae36c37ce1bbc3ce47cb17c5664df41c3d82028e9d22a5dc88d",
        "791ddb48664eaae54fbdac1bc1b74a185902f3e71accf7f1e08f9ab85cf856b0b7e4bf3ce2aca358e16a451c5b3d",
        "c3db49a991cfc41ef63acd9d826d68b2ae8544d8ac3391e30411ebf5657e672b2486cbb9aee4063201a3c73f4955",
        "49973017eb82fa7d33edbda4de6cd7085f22265e4d583fe1494dc36fb4ef0379d80c3bf51b5f2d94e0049cc973c2",
        "da1717eba19737dc40d990b5f78707dfb5b7544b55bbb939f6e6a3b45d993787bb7760d7b06cc9a9d227d02331c0",
        "418f7f3454775020af9c819e9d6c1e46beb440af292c66b9eddd90895d2044dd6c01e530334ce6a85cb338350210",
        "798a4c0e7f80487dfe9300397d22af78981debc5d0c9b8a6462c952e72185b73d5300ed4355c0745aac6f2ea649f",
        "a955d0c04d147df003ff9a60d3c80d3d85e5c5eea28effdbe159756fe7430621743c4b660cf28ea48e3f0cf5ed9f",
        "7d62453c9462e79b866557d694ec44e2838c91cd7db0c2c702db84d5db3ce53ad37a31cf108ab322e3143169a94b",
        "a4cade06e0142ac48edb52e84792dcbcf3e0cfd60963b606966e98fbead2fe6d8275d07b2c431f460bbae836ca25",
        "21b8bc61a64c2c10db96ff88a342738100a00086004092f0312c80002c78ebe83a890616003fb6007f4de1f2439a",
        "71ab14e3f61b44ec606b3254b98cd54768258e0ec41555e48c4d94b51481714cecc838bef29ca3d7b8bfe3c9e8d7",
        "bbe3c3a44cac6049457970b362110e9d759d43fbad70c9103d88b4ccc041b8d0e4f3619f03315931268fd4b278f5",
        "1439bc39f831ffee8fad0c6b6c990a0ab39a9480fb893543687ea1cdcb42be3addc7baa13a41de59b28f4d095a20",
        "88fca75232b0b0fade11eea2ead03c9728b0b9861a26e2d4f7f7a6d6c37678b7dee18e42102ae95ac5d02d6faa6c",
        "6f46f2bc492913756767e34256bcdb6a86e3bc3f4e3fd5b299632be5f12f1568a9a02a5ca46d53fe991ba7e2fc4a",
        "070c2ec1bcceec356bd90834950df66483b9abe75d3b8cc86a30e82ea6bce7ae06a35245a0b94874d5c98c0f5592",
        "f1d49b379eda7fccbb48bf3f6db6c3cd90fecde30bf4c871a7eb0ee6a98ba6852884c0bea366286bef77c85a3e09",
        "4a313c9a5b8762fa5f8b9b87a11fc418379423ffa3910c25ce49ebac52151350c2b1f9b7e69d1d649bd23163dfc6",
        "78ff193075c658d301f721b31fdcc2f13adabb391d0f37f71ca9c494146f4d18aad5b8695fe9cfaac7d7697e13c3",
        "fe3581e8bf5a1cb084156312d0a549adbcd047425742eee154a9bf1e3aa6e445af1387e27098f8b3e443c1d29de7",
        "e41e684ad80ec4409272b3ce1a54f703627f7535b7a4c85bd11b95822813f6bb33711200ee71e2b8e251d14a253a",
        "a57021061c5c99642f847978892b799f1ad58264bf682ffc07de4fc32db40b49da694b6addf27d55a482b5f31248",
        "b2a61a12d8444419a03da33f64ada9acebb439144b0db05b6aa62fcb1e1289a92fc1c35ee6f60987984487b0a341",
        "d98100c80086004092f0413800000c7000007f4bc74b94fc0e4252c15f86a3090bb629789b90233a8f747d02f20c",
        "b1c3efdf40731a4e894f4a9452786b56aedfc6a317de83a2e5737768af112b51d1ab9e89d9c2150a774f80844c87",
        "ebd79152572e11ca23776b0dd68fa4e91748a0849b430fcfe9279c18f21e91d27ec0b19bf84d5144cc5d1b7ab0c2",
        "5de983af6dc57ca6fe6ccc5054411327a3bc0d72a382ecfe934a89ac030658cdcc259d8488506c38a933e560789d",
        "afd63ba36847fc2023122fb89711b1797b1eb2be08d05152beb0e18c5504e147af99246f1211d1e06a0ffd1f2d5c",
        "79a36749369c738551a90ba9e9fd0c2f43b93b2862933be9aaec50f83738575123af7ab033ddcf807681628f4a74",
        "9bf0cc814e0dabed99ced822cc7114d732dcccff52388c1e5cd8d279cda4cc3ead5900023bdeaaa8d40343df0d07",
        "8d4194357ea9a5c5c47908a99721dfb4284c934880fec37aa5cde88fecf3b9e3dde8947a5b98477c389029edcda9",
        "d71cce0b62ed6f264d08107b0ca2bbe1d29d1b041c1d58364e418be22f88a2376e9bc8bdf6f9b71990c4c4c097d3",
        "d83c369100c10799ffe80186b69217c77a1e169e5a670069a85897e609c7343396fc9ec2c97cca0e1a2340ef36ca",
        "b8f6be1efc64af498572ebc5b440a343998100f0008600c092f0511e8000487763dac2c3f7686641293574c074bc",
        "0000007fba8406bbb2afcae1fb664bdfb3aed4737339fb3ecba3cf9cfd54cb6a80d52645b9411d6d847c2db1dac8",
        "c06c839ce79984b5653b6ea21d42c28408b308035c389837ceebe48418a752c180b61a91ba656e43295614678e93",
        "913334968669dc1ec0848a2e0af5563fd2ee97830d9aaf9016bf09f44df3237b725a7868262818711140deb57ca5",
        "31f48a75bdea38d447ad1a2b4ca4444cc582ef68bfcd681974f954f509f7b5f40c951b14e6b550441b54a762e51c",
        "618c5133fd294104eb10e15765cd2f3fc3323aa6170226f7cb17c8fc1af13399234a3fb779a70be94f24c13e7a8c",
        "67ce12a63c4ccb62351354e1adad05fd8f258cae79a518dbacd2d5811116da4285ebffa125f5c616b771a1a3b9c8",
        "027bee66ebc66a6bdf70ae8c5fdfc8878dea3d102fdd27002534e8353c9442be4ffb303cd5ef9998d341889ffa6e",
        "11a8bd9a114f1caa7e78a2be94a5564f2342b87c63e77df97e9129e170d47fabedd74baf5c9971a6032bc351bff6",
        "ea53754c0876e7a608795f2abacd37aaf267ebf0c22ac7422084482425b92f03af6b216466cd7ec04ef8fb63d1d8",
        "9056614f1acf4b1f808f4384616bcd83396c0e9718ea5f4902f54eee9702fb05f079778e6f1756e17ee2d0569929",
        "2909d7b084b56e06b1666a36f5cc83650abcee4288a9e2d7b002e167e1a302967dfa1bdfdb478b63b97fe17ee9f0",
        "7474e46fa8cdbd1701f3e15394bafceba1aa5139c17b58c8c4f898764646a4694409ef697ec0b4d166adc95b0981",
        "ac60ebb3d9796594bb368fca89f90ec2372be2b66e9c6a0b25de74352e657e0c5f5a0ca7736c7f86f8c822cf7dbd",
        "b62ed7cf6685a0ac3ad93e095bb9e7904c454a10940a3caeca8f95ba4cbeebe1fa9ff64cd9e7575fd946baec4b74",
        "e7fd66ab8521903d28e3cad14f3c7650722d72f802d458f3ab1631ad154b86fbdcecfea2390dec558dffa2d091a9",
        "5c427bf7b95d1a9d071c43375e3105f4d180966ef0d6d962300e36c76f5c40b791050904a6c8cbe53ffe084a20c2",
        "9e32841b3f44d9eb36d8fbf10812730603f09b9000ab4dbb61db931be17d6766c10df7fdb19484a24dc97968087b",
        "4a8887b10bb59afdbf5ba452ae79fb520dd0bd6cf5ef86f34ab497b0a62e2cabb13a63c70f4c7cbe44b139c158d0",
        "60582d6a669056f1ce7fe79ec7efd77eabfccc9c4ad6cefb8898dddafcb2c960cae595cfbe93668a18b4ad423463",
        "62e27c22b9af0f424f4baf6ae1008e186b00a341c38101180086004092f0513800001c776be0020060007f66f347",
        "8e1ce0845cddca8b59fbf8f1e7c027aa06af62c02a43f9e4f28f785baac7f2bcc5255a5b8cf45e756e2098588708",
        "39c20623b5097ea7ca02ab9429fb2779e4e8cc4c2890328d47870ce5c8a54ad523c46f8fe227a0fd96ba9047f15d",
        "4d13d538357c4eff922ab8813d02bc3d4eed2e3b0acfbb81ae736cba2c85bfb7b722fb7599c42388818c214b4abf",
        "1f5321d0c30941162fffb3252b34c0e92346bc718165ab740dd41c738be5cf0314ade22befe8c1545ce5e396aa84",
        "0b1475b895c841e38d414d3a73ffe61dc630aa7bae7b3adf3574727a876324f69ac9f1826cba6bef858547deb562",
        "d863a97dffad35717f6cd7229cc88ee42d4b974e4679f90744d4c461e0c63838313855a94cecfa568731cde2f3df",
        "28a496b249cf873f945f05e86428f9cda69fea907409292781cc6eb71ac9333b4ab33b35096de788dfc26277ba83",
        "54bd289ba2dbb6b8eb7c0cb5f2a52f795adbd054848bfa9acfcac46653e64e227208ef6adc2e88b1d5322ea7e93e",
        "d7369dec54c61be0d434ea3ce190be4b8acddb6a797c40971ad94cca1cc0a1e68835c65b673cd0d0216c0792b87f",
        "5a17a5a0f24df7d92dbb7630a343388101400086004092f0311e80000c7000007f6e4c90e2be8e6a647325679183",
        "08fdf2e66a0f4995f08dc56fd55723aa2d014428d63cc5496dfee577217329a23cc4adce3769ec6a835874929f9a",
        "8bd178a912a21454c95a073ffc5a774160d066e5c79953e2b3e57312067040b8d71d42381cac5309b9fb3cd06c86",
        "89935f57976fb4e2094ed43c0460ee2039b125087e8d9827bbd30f76b49c962748d9a544558a03880aea588a6e19",
        "d2305838e94bc80e2a5c217f372a2b39a69621794d343a1b6873ede6b8d05f75c89c13ce87adc9d9bad7dc82518d",
        "4b9bb525dfba563199149be3ccffef3687819e9d3e3def41b49632df7aa12a6ee675a5651a69813f7a56c4896933",
        "52e53b5077df51b1c92d9478c4bc81fa70678611edd71c56f5f83c077ef11cd25c438e89b33e9cb3e5b7e0005ead",
        "a8224e8b841a73820fe6d496f105228dc49c2aa41f6b839d09ffe7db6bcb4bdb557f1e26ab9e88a3a354a4d58e8d",
        "d9c49fe0505590fdbcb4bf8a3fa7a75bdffcf2ded52df95bf7675277b3795bd087ba503129fa7b33620eb5e00400",
        "554fe098ca8af23bcff463f820c522a55e08664228b5894d8db47c40aa050911292072276977f3e6bb0e65971c3a",
        "45e43e12fffb3bc4ddaa1dd007c89d043171a4eb0d7ec4e9eca8e0f66bde1e2b49e471893f69057b1981a35b9d43",
        "6bc7eb01ad1ce3c10ff521218cfa58a7a0a70e81194b439c1eed7c53e5f2449db25dddc8f16ded5d768c8a9e2e91",
        "158b85f85dd748c7ab697cfb47c398ea2c89a5365999e8c3ada143a893e957ce700355e80e2442ee87cdde04fc34",
        "1f59455fa9976cb5bf20fc3e18b855028b497faf7579108d0f59d2903b7f61b1d1b77476558bd5712f8060a749f0",
        "a9e7b769de9f4bdf48942c322dee1cc3e58d9f96878d30c1d86633369c63e1a1b259242f86d52d8015c1c46d83c9",
        "90bdb694f9feb5e057bfad4cf100f71e3e13835022ec5d9f7c8f31cb2cb60073d7151d816e28e83ba7565116a4ff",
        "8995dfda71e9d4e29ab67d05d24dbef3daa54d61aa4775f51efee25df4222e53c6d33d335dff9a85ab4e99a9b23c",
        "d44c59a6b78bfb97ee922035180ce881248a93216c7fa84d8f785b2e18856f6e592ecb836681b5fa0edd241a5a5d",
        "d8ccb1509dc1dbd51556b0a341d68101680086004092f05138000018705c4ddc80007f674246f612355d76757052",
        "9f540640a06e059a35d48878af0624f0a3eb2d59b1e310b1d8df1eeff8c62b3e6924d3c1947d374882372fa0451f",
        "0dbdb7f58085127cd498cc12be451a60ffbd23b5effe516a1d53fd590696b4ed43849fe58e542730a1431696104e",
        "ba76a82bd1f29ff6835a36232fdc6cf6b108d4a3367f672a4bf854e0917b1b601655eccf63c6e6c2a55e8023e3f1",
        "ca041727088d33484ed9d1d0ec893f3813050ce2b8e2566f4cbbe070b2fefa8802c13cf2b094f2f4355e6aa67186",
        "e3fa49f8f1fe712217de701935dba5f368944560aed6bbc781ffe1eb6ff419f9882c38e918b9d36d07e90956e6c6",
        "651cab05f3918f5a2dc1dcf6722b4913fb9c57dfc691a1afdddea7b1f4ad8dd727a32013a725d93f44956fd4578a",
        "cb2e2b6ec2f41ccb329f02a9440f48e92f04fb490c6f10521b2bcd21c78ba2c66c48422c9be1fa970870cce2b81f",
        "f93c57578df15c4600cfc5d9153a9d058fa5d5c5d4b722027e180c8fed91d0d33e373eedd96fbc4bdb42e8550fba",
        "d5a59d2945fd03a4e036a2b751ed24ea397e613627a2df26a16ac185a8c5983e0d1e4b8fb0136141c3b1a0f6801c",
        "cb8e4e5ab13f66e5c1a488969079aa51df044f28c6d68100a3422a81019000860040929c144cc000037000007fea",
        "b225c8b0509ddd6f383574bda02d15c60d1a610d45c2cb74585be22c0d62fa9ab6d6d075a7e8ff292961e0909aa0",
        "f49ddf689e263cf7ceb500bc6f093774a131801098a80660c5f9544bf0294c5cbd234dcd92e7f11557d18930204c",
        "a83552b232d646dc7a07ade34d08540285b20423dad0c3c74f63086e6d544a80ce8e08105cec647b9ed5ad74530e",
        "18b5b34c8f4c5dbecdd47017b9e874db9cbe0ecaf8b7fa639e7eace1ae5533cb7cc9f51b34a6581f844d89f024ac",
        "3651f9dce1376e4b1950500f03658e13e37d93734190d8a656d33d75ca09aee0cd0b7c64bc75291ea291071e333e",
        "8b3d9f70c65e90961f9ac04462c78f38a1ed1deab52391e82756bd9afb73f76f8b225d5af26c379fe398054e0b9d",
        "4ffa6223482710104fdebe65c9be4df5650197b9e32eb94e6dcbf20820de31bfc7449dd96efbe4292950518f4e54",
        "1a0c34b10b11ea96b661e2294f31515593902ad3256635a46d4f232ef983cc8c41f12ecc761a5ed2663318e9dc9b",
        "5165a3281de59b8bf1568f3397702abcc387edec44cee7c5dda9800f74965073de1996322e3baeade1a1a6047f82",
        "af8c1d0a1854a95ae077fb09fd5d6cc93ccdd59610c2ad057075c7a00340e021032d7999209030372fe659e2d53f",
        "09513ab6a5499e0cccf0f5c9122509d385d2c9273cf7a1a18b89bb7d09917669d6f4cc1504fc2f8d2c7859d01cc3",
        "3605c9b4fab003cd12c82a56b2bde9351d55403b435e2f853522ebac88a341c38101b800860040929c144e000003",
        "7000007f9a90a5abc49fbfcf86f087d8043c23fe26e82caa3f0211c843398307e624cbd6a9515f966c33bf8d8d45",
        "c6d48f84f77304ef30a2fa431d4aba027327ea286a23b34d1bd0d2d69ce82783634c68996dcd841f269f50121016",
        "a41fd2e2a00aece8128087a6f8acc049ea1f47f5f32b7ed3868acfac13e1e07692d0626ba8a88fff0b641943b3ef",
        "f4aa4e1ff700880ff564f6c7f2c7dbae9f64be4db1050b2c8a9432181edf9681298aa4e57ff2a82dc9e9ad1d9803",
        "273ea04fbb886b943c26fc60c539175daef1cb4d95728a6fd3721a2360a387653cf8fca8702062970da7ee08eb0a",
        "33f02d193afa7e2a6b4b0bcb53a6ce49f605c76976abd89bd2d9136897933b170dde153dea4a819b8e34a6416abe",
        "27e7c080694bab8fc2bf00fe154ffd81c3c210bff202d71b0d847acd71c21b184594581ae49b65b0f7a755cbeeb2",
        "4796a164a2e2c61f8c6315ce086227b1fa552aaf6686339089f440732714016db490e57cf280f039994f947b4a6a",
        "aecdd0a9013b9b9678915519365c7638eee0b62e38c6387c2e3d1455f3159f6597a99f7ae539cf11b1dc39e28b2b",
        "fd594393a900fb35a8b9876bfb482deb48571bf833c8001c53bb6b91bb8fb38100b78af78101f18201a8f08103",
    );

    const INTER_MP4_HEX: &str = concat!(
        "0000001c6674797069736f6d0000020069736f6d69736f326d7034310000000866726565000024026d6461748249",
        "83420007f005f60038241c18360006007fd59e2fcbf7b1fc7f72deafd4fabe89ee1fcaf0bebfdf4bea3d27aef57e",
        "bfd67c4fcda37d47c4ff7b44faaf444dd7d9be7f71754f93bdf81f0ce13bd2ed4bdddd783da760dfbbf77a4bae06",
        "55f7eef25a6754ca29633823109e04fb5d2000007fce0d82dc3afa6aaa3cf7a9f1f1404c8a0ffc764c92642b052a",
        "f7fac1e8369d8ea7b0385d06adff70f0ab8137e56b4e5fb270d77d1b1198c4a42e339319ebd149e1a4d299600a1c",
        "6e535c1d92b028be59e1020fba8b17a6d633da3f9c0154bb35e35a2c76d3e6b6ca6f976cc80af0e1c7fb10d9001a",
        "73b7a837363f2ed57abb4725f3e3266838f5b368b7f31d80674891226bef9ffe08c3583e41bed4b21bd268755d4b",
        "db11033d7ffeda8cab7c0ede8c9e4a486b08b930a96221a939ee7e1cf5f6e0b692ff80307d910f0221c753fafb1c",
        "ee42af6967945b0863a3a3081c0e79349dd922e898ac2f133f870b68f3832a2396990049f8c018bfb4238bdf7f2b",
        "3a719c65dc519b22cfde8ef9376386070b0964be7c87026e7587c97b7770c14b62d62b5882ea920169de43c1d44b",
        "461614cc4df1fdc495c8491c621023be9ae7fbf06bf75027c867d6fe72bcffd77d8b47c2d89ee6347c163867d976",
        "5fd3236112cb5fa47228064c0c7c0fe8e0770e349b7d06ff86ff788b6de195580a9c62c057450e8632828ff6dff7",
        "c859e789038330d00b307e24134b5ad7edc23f1265047dd778fa459d177a72db0df472d89e1bf3c6792108d22de2",
        "afb2cd90b83e36ed8a5d6cec01f623b901ed1d641c78f61d2f4ac7a5ad88d86faa1944a75fa9f1bf8da0021bcd1f",
        "4e7e72b8c6b93f36ef9a07b8d3a297f2f0c7751b4809014fb92ec897166d77a8b52287258d6873949dd9746b714a",
        "80ae2fc8ed2aa67a3ed53ff3ad637e62a1628c6a87009b36d25d3b76fbf05eecdef5d4ec5cb807d71927e5fa6a06",
        "0da9a768e92b79a4e62c8a84f30b18bac4fffb1fbdfaaddfce50a25120c6b3a3a9b00c27ab1f82e089a91f5e7f40",
        "f12494b6fa1deaef6ed165a1d30a17fe63fc7c23dae5c341bfcc15b1f5ca9cbeb316913bb5d090bc33f5dc27dcaf",
        "920e6536bb9618881bce5bfdf0116d0da4d681d49ab38dae8b01d66c533b232e5f20c8769d3b42528bbcdb6011a3",
        "d9661d84d0030a90f03d006eef07c0a34be7d1e5966cb3c9486677baeabda9d3a3264990dd8f9850bde4bdc13298",
        "c281805e5b82f6c76a6a59768ed80c8412ea13843055913e11fdadf3a54c305b35488a79b8ebccd47d902b275d1e",
        "fcb528094e635c4859b9d608d1374de7f9552b85a6dd4a5bc2e0df5e334477b882c132eb56363eadab7efdcfb6f4",
        "6c6effcce6547dbe7ee07ff1b8dd85e64d1ffffee02ccd6236259849924b2abde9e856f55915bccf59fd0992c292",
        "3f3a9e75364c73190fa5f1141f6caa6679767d0044d21d8bb1852fc58be6822bb94251f4c71cae99c1bc92dc0d0b",
        "b68927156d96a66f1d8b163bb09e4335f13fb4550399c703edc3fd397bf836a951e0092ba7507ddd186dc29e64f4",
        "146cf9d8b75018ca45439f7a5c4e09735e8e5128fba5e4be6e4137918c1679f33932ba429143791b16f4395e2ad7",
        "d987a9b41494c5ac3ced89563054ccf4f74e24a65c0a97fadbd30375e92bf2dbd1a3797c5d171422ad1dad7e7343",
        "1b9137863568e7ca5e3ea7201765bf9e5712df93ccfe86ba40ed4cdf59c74b00d6c0bfd6744c008f47779690c9f8",
        "62bde47ccc44a4e66811bf4ba007f000d1773b1ebac8c3048c9d41df41ea62b802d84da455d826c92c3072bd0e8a",
        "9e2a29affed6d675837e4461a41027b395f662e68d7f84739587b700c7e67667747dd36fea50d84078a9762a0e38",
        "97fecaac429ea5f9bc091897be9c47f2bad937e8b68cb98e49cd9054c6f683679fbcec5c9996a149eb53d462a806",
        "e42f2d06fe3941a6b6802d6120d429ed67343c4f66717071acf719de4ef15d66f0cc4b881613faac376a93339ea5",
        "5c6c258f0253ba3aed00310934844cf58b923e7c4cf99b7d363355e4dea99317229402697bc9249f77d98c499320",
        "3358b2daa6355bffca684cd002528befbfcfc3e382da5ae3875070434d6cf3abc3acbffadba857fe3f222d359dff",
        "f7907ffd563eb3a5ff6e57c563ad65ee72ee5ff34eebdfff85ba596c1854e96b31bfe31b5e7a306d419552f9a5ff",
        "efe563ffd174566d51360e7def0ba95d37a77faa93955aea438e7ab1f2357fec87d0e64ec3021fe3195ae96067ff",
        "aa66f1ea53609391886ec7f0dbdf4e0ad95ec6d6893693f3fe850daad450c85d6dd4bf137492c38b2ddfbaf9b0f1",
        "a2024986eccf67d9595bb7f9c629f9b82cb0dd9c0eb59fd68ed3d77f8e1a2167adc8a7c5f900a01a230cfe38b31f",
        "ffec0cbfe2d1edf4baacd3eb9769e22f7690f1544a73a4133ba9d8890bb469d5c997371fd7335e0b8a1842931ecb",
        "501b9509951cd0de228a38b5256084545aa618d532622b4d3f1579480ed86e48104a2a4ccbd6f645c5fc134f48ce",
        "53461c883b52fd9df80169899a4782fba45f0f38279cf55cb9d695980d6fa668565b82fc59b9c7314501d96473ef",
        "4e7cec966dc1a17e1cbadffa46561ecfd64cde7f74f6f5ec984104b10306d7d47ffa6cdc334f33b4883672aec1f1",
        "04f5132c0aaa02bc218df11bc848fc5f13b108b2b9947d97070dce8d642c3707df3b517f9440c242655ce7f990fe",
        "92914f5e8e2de695ad9117343763e09f43a7ef7fa78ac6b647ae70a1e71d6209d0f7112af24b59d74c97545e7529",
        "6a2fbb2f7bccbdd361ae267ba7207d854d54b01216bdd2439d14f2cf68a1ef49b34c523ed398f1fe12a7b7290b32",
        "e2c4b1f1512e85b3f2852eea06f403df6612f85633839000d9224a397d7aed277853388cbd8d6d66613baf42d390",
        "075f2207894e579c1dcb1d8142031e7997c6b315b8fd8a608917f5156cec9871f75b9c4c3cbd2e2a3f3afb027f31",
        "a142ef2f8daf1060300cb6da282320a43898f34eb8c13d65af1c6d67c9244a4508326ed14b37c45973eb7c72182e",
        "7b234f6154c715afba63c1f92645abe78729a77a38aad43adfba434b0deaa7e52dbf10991ff1c579e00225edc7e1",
        "7bff60b829397bbe93b5fa0f39a1f30c581fa6da44f9d50606474e3e810c4695d305178cfe09054f8e9510ca5f03",
        "da9f84773da55a993d9eded3e2193637b7e871510df696e098bf4df23af203b3703516b7be6cc55435bf53d5945b",
        "3133256d8a92880dfbfdf4bc6fe714965b58dddf7334fff493ca2ac410780ee32fe5e2dc3a7e3ed15c94f524ed30",
        "73c4b31270b613ef8537e59227cd4163c129659536030f51e5af758af3f6ede2feca2e5867789a5305e6dfeba39b",
        "22aa37ca0b8c9ac79a76cd9e7c6c96779d9ad7cc9a59ce26e80f59fad795ffb0c7353ef6029f8ec4b874523144b1",
        "e5a73116e9afdca4a12298d8f092389d6b4ac852cdc176794424c830024ca6bef29243b80edba8965d05a4ed3759",
        "3d873176cde064a6d10efac2a5f5ed5dea87395b5da6d5a2f8e0658760605c9ef48f683d5a9389de0b802bf525ae",
        "071d3c16c2b0d1749f51ae04df62b7608e13200c0a64982679943b25edabf3d943f5d52b9e5e21087fdca3239524",
        "9d52001e4d1fcacd91048c6004b9e5c1266cdbbcb3497cd6bc9d35783d78def94f6c824216ac608cbf9c2170dd8e",
        "3858543871ffe3347fe17b14507afb0834a52bf6445f254c43e7f97cd76f0f6e71344685a1f3d9df2d7e5c254a79",
        "c01fe86f9883cf526cc573b44d1b9732fd17ffbe879c51fffeaa8e7dd4f95b0454cfadff49fba3e5a60a7cd58b55",
        "4db8284f0701a11bb3e6f2571c6f21666e9154679918b6bbe1c9de1e0281bcfd75901394aca6ba24606f77cd6c91",
        "d4f97d3ef199ee4cc5c4d819a0471270a6bc44f0d9002ae8baa3c7d3a0006305c2f28dacedf472df906c280f052e",
        "08a3e8a8af752d829637753bb6d1adc58352696fac341ff20a49aa05ecbe13a4c33494c32de3717fd12d116bfe96",
        "1bc46bab18c3fdae255911180e756fca1d124cddba2fc0e0c75162570684da9a96f5994bbc79dc6f3e979fa0a062",
        "c23594af6a37f08148e94fe8c314b6d5edab582f6eb43cb09347ebdf3cfc00eae61a48500086004092f051380000",
        "14700deb80007f3e0bec813cb70ba3d7dc2942d240b9090872c8164ade7e7d9a9f93572c44e8b3deec97715b6f05",
        "bf8f159f27000188d8849ca048f1702807aff39de8e7d10efd05f97b1a5636d840ea0f5e93e97c7e4be146baa80a",
        "0bb3f277a8a0a49a08ae7a4943165449e98d69d44d6caa7de97a8854ca8e1ddc9e56d096215c5a835fff2f998040",
        "52b7ff9f0be3fccd092e8260901ddfc8747be068bbec7684c8db90c533c08f8d72467fe6870593fad0e7a9431474",
        "99f40230479925b771770eb1eb0c338dd09c1786ffd18dc4c1a2bc2f9d93728ea613a348e559d8707a46bff61fff",
        "fb4bcf291383feeda06fc4cbd1d2390ad222fe3e95966d751ebdd2ea303d343f1fcb57f81654f2317bb056a60598",
        "893c12924f64a5bb21208a721ca2f1992366e6b6e844113385d3f7610687bd4fee2c9b1a450209f589993ce30fa5",
        "9e02306c2d39571d2f005a239a7541f444d0f03a7d2e1390227078a980ba71da6a5a9e2715ed569b19c424f4329f",
        "a4142188c289f17a307157db7babd52bdc8f8251e94cdeeab6834001c1ccbf17b2352e26278606ce9475ac0b796c",
        "33f48c6593902d6f1bc8e0860040929c184cc0000a7fd8d4cf5f2ff68000007fcea848e27fade7e9f689f6736a5c",
        "18c6072cc443fc863402343454aeb0012117bd29055745c3bace6c186885337e0a70b067d889971a21ccafec7cdd",
        "a4cda40abbd72645615765803d162bfc0e631951ff0b85c9c3494ef0c176f6676f7f85c5b16dc63a10865a890328",
        "d4787450b5b8163d54c99229bb8b3a256e201d360bd16222e9d3c75eff852058d814366d81f0ac410530062c6207",
        "b18cdd2359a8c7a28a5467fe1331faac6b3acc652a939d18906b877620d57fb4015741410faf7d7c6791fa311fbc",
        "44e4fb38fc678a916a6ac415a5218a1ac05bf0ad4e6723eb4d772ad9e75bbb4d3f2ada72aee9ae52eeff124def44",
        "bd40ff845b7722b6a125a7bc37fba150c9d240fe557595398aba094c914e2bcc77527f9e5dc447af41c8b1494852",
        "cb853f963b30075352c203fa0575c70b1e6de2ee208863e6b835018e1f4bbffc7bdd3223d3c2fbb11597ff613be5",
        "c5b54b772d8c4838b74270bc44e89a2640fd28e1c906912d0997041f75ca285024bb7265788d2dc8a855277202ce",
        "be6555753022c80383b072eec6f0bee50571e3bfb208677a487d5ee951205ede0058c9f1950ad5510def1a3e3e89",
        "f3e639e6e3c6cda74143bb84195e5a5b1e889bb0a68e1d947fcef56d8fb775a5b90ef97f2b276c24c620fca171b6",
        "64a2b3e80797bc7e71d68a56e30ebb6ffe17376b12e98c92e4c44028f3d73bd1da374cfeeaa4d4a3703f278ee0f2",
        "ae78f9d3719dcad8aaaf973ce017402431d5fccf76229d1532502122d05f3799ca0086004092f0813800000c7000",
        "007f4bbcea67660ce55535d966ddc08646f8897e8d7d4e55ba2c46f392cbee9c3dde2a57e27302270836d6cc96cd",
        "f3e4305d45095cf6fdfa6fa50bdf1bdae36c37ce1bbc3ce47cb17c5664df41c3d82028e9d22a5dc88d791ddb4866",
        "4eaae54fbdac1bc1b74a185902f3e71accf7f1e08f9ab85cf856b0b7e4bf3ce2aca358e16a451c5b3dc3db49a991",
        "cfc41ef63acd9d826d68b2ae8544d8ac3391e30411ebf5657e672b2486cbb9aee4063201a3c73f495549973017eb",
        "82fa7d33edbda4de6cd7085f22265e4d583fe1494dc36fb4ef0379d80c3bf51b5f2d94e0049cc973c2da1717eba1",
        "9737dc40d990b5f78707dfb5b7544b55bbb939f6e6a3b45d993787bb7760d7b06cc9a9d227d02331c0418f7f3454",
        "775020af9c819e9d6c1e46beb440af292c66b9eddd90895d2044dd6c01e530334ce6a85cb338350210798a4c0e7f",
        "80487dfe9300397d22af78981debc5d0c9b8a6462c952e72185b73d5300ed4355c0745aac6f2ea649fa955d0c04d",
        "147df003ff9a60d3c80d3d85e5c5eea28effdbe159756fe7430621743c4b660cf28ea48e3f0cf5ed9f7d62453c94",
        "62e79b866557d694ec44e2838c91cd7db0c2c702db84d5db3ce53ad37a31cf108ab322e3143169a94ba4cade06e0",
        "142ac48edb52e84792dcbcf3e0cfd60963b606966e98fbead2fe6d8275d07b2c431f460bbae836ca2521b8bc61a6",
        "4c2c10db96ff8886004092f0312c80002c78ebe83a890616003fb6007f4de1f2439a71ab14e3f61b44ec606b3254",
        "b98cd54768258e0ec41555e48c4d94b51481714cecc838bef29ca3d7b8bfe3c9e8d7bbe3c3a44cac6049457970b3",
        "62110e9d759d43fbad70c9103d88b4ccc041b8d0e4f3619f03315931268fd4b278f51439bc39f831ffee8fad0c6b",
        "6c990a0ab39a9480fb893543687ea1cdcb42be3addc7baa13a41de59b28f4d095a2088fca75232b0b0fade11eea2",
        "ead03c9728b0b9861a26e2d4f7f7a6d6c37678b7dee18e42102ae95ac5d02d6faa6c6f46f2bc492913756767e342",
        "56bcdb6a86e3bc3f4e3fd5b299632be5f12f1568a9a02a5ca46d53fe991ba7e2fc4a070c2ec1bcceec356bd90834",
        "950df66483b9abe75d3b8cc86a30e82ea6bce7ae06a35245a0b94874d5c98c0f5592f1d49b379eda7fccbb48bf3f",
        "6db6c3cd90fecde30bf4c871a7eb0ee6a98ba6852884c0bea366286bef77c85a3e094a313c9a5b8762fa5f8b9b87",
        "a11fc418379423ffa3910c25ce49ebac52151350c2b1f9b7e69d1d649bd23163dfc678ff193075c658d301f721b3",
        "1fdcc2f13adabb391d0f37f71ca9c494146f4d18aad5b8695fe9cfaac7d7697e13c3fe3581e8bf5a1cb084156312",
        "d0a549adbcd047425742eee154a9bf1e3aa6e445af1387e27098f8b3e443c1d29de7e41e684ad80ec4409272b3ce",
        "1a54f703627f7535b7a4c85bd11b95822813f6bb33711200ee71e2b8e251d14a253aa57021061c5c99642f847978",
        "892b799f1ad58264bf682ffc07de4fc32db40b49da694b6addf27d55a482b5f31248b2a61a12d8444419a03da33f",
        "64ada9acebb439144b0db05b6aa62fcb1e1289a92fc1c35ee6f60987984487b086004092f0413800000c7000007f",
        "4bc74b94fc0e4252c15f86a3090bb629789b90233a8f747d02f20cb1c3efdf40731a4e894f4a9452786b56aedfc6",
        "a317de83a2e5737768af112b51d1ab9e89d9c2150a774f80844c87ebd79152572e11ca23776b0dd68fa4e91748a0",
        "849b430fcfe9279c18f21e91d27ec0b19bf84d5144cc5d1b7ab0c25de983af6dc57ca6fe6ccc5054411327a3bc0d",
        "72a382ecfe934a89ac030658cdcc259d8488506c38a933e560789dafd63ba36847fc2023122fb89711b1797b1eb2",
        "be08d05152beb0e18c5504e147af99246f1211d1e06a0ffd1f2d5c79a36749369c738551a90ba9e9fd0c2f43b93b",
        "2862933be9aaec50f83738575123af7ab033ddcf807681628f4a749bf0cc814e0dabed99ced822cc7114d732dccc",
        "ff52388c1e5cd8d279cda4cc3ead5900023bdeaaa8d40343df0d078d4194357ea9a5c5c47908a99721dfb4284c93",
        "4880fec37aa5cde88fecf3b9e3dde8947a5b98477c389029edcda9d71cce0b62ed6f264d08107b0ca2bbe1d29d1b",
        "041c1d58364e418be22f88a2376e9bc8bdf6f9b71990c4c4c097d3d83c369100c10799ffe80186b69217c77a1e16",
        "9e5a670069a85897e609c7343396fc9ec2c97cca0e1a2340ef36cab8f6be1efc64af498572ebc5b4408600c092f0",
        "511e8000487763dac2c3f7686641293574c074bc0000007fba8406bbb2afcae1fb664bdfb3aed4737339fb3ecba3",
        "cf9cfd54cb6a80d52645b9411d6d847c2db1dac8c06c839ce79984b5653b6ea21d42c28408b308035c389837ceeb",
        "e48418a752c180b61a91ba656e43295614678e93913334968669dc1ec0848a2e0af5563fd2ee97830d9aaf9016bf",
        "09f44df3237b725a7868262818711140deb57ca531f48a75bdea38d447ad1a2b4ca4444cc582ef68bfcd681974f9",
        "54f509f7b5f40c951b14e6b550441b54a762e51c618c5133fd294104eb10e15765cd2f3fc3323aa6170226f7cb17",
        "c8fc1af13399234a3fb779a70be94f24c13e7a8c67ce12a63c4ccb62351354e1adad05fd8f258cae79a518dbacd2",
        "d5811116da4285ebffa125f5c616b771a1a3b9c8027bee66ebc66a6bdf70ae8c5fdfc8878dea3d102fdd27002534",
        "e8353c9442be4ffb303cd5ef9998d341889ffa6e11a8bd9a114f1caa7e78a2be94a5564f2342b87c63e77df97e91",
        "29e170d47fabedd74baf5c9971a6032bc351bff6ea53754c0876e7a608795f2abacd37aaf267ebf0c22ac7422084",
        "482425b92f03af6b216466cd7ec04ef8fb63d1d89056614f1acf4b1f808f4384616bcd83396c0e9718ea5f4902f5",
        "4eee9702fb05f079778e6f1756e17ee2d05699292909d7b084b56e06b1666a36f5cc83650abcee4288a9e2d7b002",
        "e167e1a302967dfa1bdfdb478b63b97fe17ee9f07474e46fa8cdbd1701f3e15394bafceba1aa5139c17b58c8c4f8",
        "98764646a4694409ef697ec0b4d166adc95b0981ac60ebb3d9796594bb368fca89f90ec2372be2b66e9c6a0b25de",
        "74352e657e0c5f5a0ca7736c7f86f8c822cf7dbdb62ed7cf6685a0ac3ad93e095bb9e7904c454a10940a3caeca8f",
        "95ba4cbeebe1fa9ff64cd9e7575fd946baec4b74e7fd66ab8521903d28e3cad14f3c7650722d72f802d458f3ab16",
        "31ad154b86fbdcecfea2390dec558dffa2d091a95c427bf7b95d1a9d071c43375e3105f4d180966ef0d6d962300e",
        "36c76f5c40b791050904a6c8cbe53ffe084a20c29e32841b3f44d9eb36d8fbf10812730603f09b9000ab4dbb61db",
        "931be17d6766c10df7fdb19484a24dc97968087b4a8887b10bb59afdbf5ba452ae79fb520dd0bd6cf5ef86f34ab4",
        "97b0a62e2cabb13a63c70f4c7cbe44b139c158d060582d6a669056f1ce7fe79ec7efd77eabfccc9c4ad6cefb8898",
        "dddafcb2c960cae595cfbe93668a18b4ad42346362e27c22b9af0f424f4baf6ae1008e186b0086004092f0513800",
        "001c776be0020060007f66f3478e1ce0845cddca8b59fbf8f1e7c027aa06af62c02a43f9e4f28f785baac7f2bcc5",
        "255a5b8cf45e756e209858870839c20623b5097ea7ca02ab9429fb2779e4e8cc4c2890328d47870ce5c8a54ad523",
        "c46f8fe227a0fd96ba9047f15d4d13d538357c4eff922ab8813d02bc3d4eed2e3b0acfbb81ae736cba2c85bfb7b7",
        "22fb7599c42388818c214b4abf1f5321d0c30941162fffb3252b34c0e92346bc718165ab740dd41c738be5cf0314",
        "ade22befe8c1545ce5e396aa840b1475b895c841e38d414d3a73ffe61dc630aa7bae7b3adf3574727a876324f69a",
        "c9f1826cba6bef858547deb562d863a97dffad35717f6cd7229cc88ee42d4b974e4679f90744d4c461e0c6383831",
        "3855a94cecfa568731cde2f3df28a496b249cf873f945f05e86428f9cda69fea907409292781cc6eb71ac9333b4a",
        "b33b35096de788dfc26277ba8354bd289ba2dbb6b8eb7c0cb5f2a52f795adbd054848bfa9acfcac46653e64e2272",
        "08ef6adc2e88b1d5322ea7e93ed7369dec54c61be0d434ea3ce190be4b8acddb6a797c40971ad94cca1cc0a1e688",
        "35c65b673cd0d0216c0792b87f5a17a5a0f24df7d92dbb763086004092f0311e80000c7000007f6e4c90e2be8e6a",
        "64732567918308fdf2e66a0f4995f08dc56fd55723aa2d014428d63cc5496dfee577217329a23cc4adce3769ec6a",
        "835874929f9a8bd178a912a21454c95a073ffc5a774160d066e5c79953e2b3e57312067040b8d71d42381cac5309",
        "b9fb3cd06c8689935f57976fb4e2094ed43c0460ee2039b125087e8d9827bbd30f76b49c962748d9a544558a0388",
        "0aea588a6e19d2305838e94bc80e2a5c217f372a2b39a69621794d343a1b6873ede6b8d05f75c89c13ce87adc9d9",
        "bad7dc82518d4b9bb525dfba563199149be3ccffef3687819e9d3e3def41b49632df7aa12a6ee675a5651a69813f",
        "7a56c489693352e53b5077df51b1c92d9478c4bc81fa70678611edd71c56f5f83c077ef11cd25c438e89b33e9cb3",
        "e5b7e0005eada8224e8b841a73820fe6d496f105228dc49c2aa41f6b839d09ffe7db6bcb4bdb557f1e26ab9e88a3",
        "a354a4d58e8dd9c49fe0505590fdbcb4bf8a3fa7a75bdffcf2ded52df95bf7675277b3795bd087ba503129fa7b33",
        "620eb5e00400554fe098ca8af23bcff463f820c522a55e08664228b5894d8db47c40aa050911292072276977f3e6",
        "bb0e65971c3a45e43e12fffb3bc4ddaa1dd007c89d043171a4eb0d7ec4e9eca8e0f66bde1e2b49e471893f69057b",
        "1981a35b9d436bc7eb01ad1ce3c10ff521218cfa58a7a0a70e81194b439c1eed7c53e5f2449db25dddc8f16ded5d",
        "768c8a9e2e91158b85f85dd748c7ab697cfb47c398ea2c89a5365999e8c3ada143a893e957ce700355e80e2442ee",
        "87cdde04fc341f59455fa9976cb5bf20fc3e18b855028b497faf7579108d0f59d2903b7f61b1d1b77476558bd571",
        "2f8060a749f0a9e7b769de9f4bdf48942c322dee1cc3e58d9f96878d30c1d86633369c63e1a1b259242f86d52d80",
        "15c1c46d83c990bdb694f9feb5e057bfad4cf100f71e3e13835022ec5d9f7c8f31cb2cb60073d7151d816e28e83b",
        "a7565116a4ff8995dfda71e9d4e29ab67d05d24dbef3daa54d61aa4775f51efee25df4222e53c6d33d335dff9a85",
        "ab4e99a9b23cd44c59a6b78bfb97ee922035180ce881248a93216c7fa84d8f785b2e18856f6e592ecb836681b5fa",
        "0edd241a5a5dd8ccb1509dc1dbd51556b086004092f05138000018705c4ddc80007f674246f612355d767570529f",
        "540640a06e059a35d48878af0624f0a3eb2d59b1e310b1d8df1eeff8c62b3e6924d3c1947d374882372fa0451f0d",
        "bdb7f58085127cd498cc12be451a60ffbd23b5effe516a1d53fd590696b4ed43849fe58e542730a1431696104eba",
        "76a82bd1f29ff6835a36232fdc6cf6b108d4a3367f672a4bf854e0917b1b601655eccf63c6e6c2a55e8023e3f1ca",
        "041727088d33484ed9d1d0ec893f3813050ce2b8e2566f4cbbe070b2fefa8802c13cf2b094f2f4355e6aa67186e3",
        "fa49f8f1fe712217de701935dba5f368944560aed6bbc781ffe1eb6ff419f9882c38e918b9d36d07e90956e6c665",
        "1cab05f3918f5a2dc1dcf6722b4913fb9c57dfc691a1afdddea7b1f4ad8dd727a32013a725d93f44956fd4578acb",
        "2e2b6ec2f41ccb329f02a9440f48e92f04fb490c6f10521b2bcd21c78ba2c66c48422c9be1fa970870cce2b81ff9",
        "3c57578df15c4600cfc5d9153a9d058fa5d5c5d4b722027e180c8fed91d0d33e373eedd96fbc4bdb42e8550fbad5",
        "a59d2945fd03a4e036a2b751ed24ea397e613627a2df26a16ac185a8c5983e0d1e4b8fb0136141c3b1a0f6801ccb",
        "8e4e5ab13f66e5c1a488969079aa51df044f28c6d68100860040929c144cc000037000007feab225c8b0509ddd6f",
        "383574bda02d15c60d1a610d45c2cb74585be22c0d62fa9ab6d6d075a7e8ff292961e0909aa0f49ddf689e263cf7",
        "ceb500bc6f093774a131801098a80660c5f9544bf0294c5cbd234dcd92e7f11557d18930204ca83552b232d646dc",
        "7a07ade34d08540285b20423dad0c3c74f63086e6d544a80ce8e08105cec647b9ed5ad74530e18b5b34c8f4c5dbe",
        "cdd47017b9e874db9cbe0ecaf8b7fa639e7eace1ae5533cb7cc9f51b34a6581f844d89f024ac3651f9dce1376e4b",
        "1950500f03658e13e37d93734190d8a656d33d75ca09aee0cd0b7c64bc75291ea291071e333e8b3d9f70c65e9096",
        "1f9ac04462c78f38a1ed1deab52391e82756bd9afb73f76f8b225d5af26c379fe398054e0b9d4ffa622348271010",
        "4fdebe65c9be4df5650197b9e32eb94e6dcbf20820de31bfc7449dd96efbe4292950518f4e541a0c34b10b11ea96",
        "b661e2294f31515593902ad3256635a46d4f232ef983cc8c41f12ecc761a5ed2663318e9dc9b5165a3281de59b8b",
        "f1568f3397702abcc387edec44cee7c5dda9800f74965073de1996322e3baeade1a1a6047f82af8c1d0a1854a95a",
        "e077fb09fd5d6cc93ccdd59610c2ad057075c7a00340e021032d7999209030372fe659e2d53f09513ab6a5499e0c",
        "ccf0f5c9122509d385d2c9273cf7a1a18b89bb7d09917669d6f4cc1504fc2f8d2c7859d01cc33605c9b4fab003cd",
        "12c82a56b2bde9351d55403b435e2f853522ebac88860040929c144e0000037000007f9a90a5abc49fbfcf86f087",
        "d8043c23fe26e82caa3f0211c843398307e624cbd6a9515f966c33bf8d8d45c6d48f84f77304ef30a2fa431d4aba",
        "027327ea286a23b34d1bd0d2d69ce82783634c68996dcd841f269f50121016a41fd2e2a00aece8128087a6f8acc0",
        "49ea1f47f5f32b7ed3868acfac13e1e07692d0626ba8a88fff0b641943b3eff4aa4e1ff700880ff564f6c7f2c7db",
        "ae9f64be4db1050b2c8a9432181edf9681298aa4e57ff2a82dc9e9ad1d9803273ea04fbb886b943c26fc60c53917",
        "5daef1cb4d95728a6fd3721a2360a387653cf8fca8702062970da7ee08eb0a33f02d193afa7e2a6b4b0bcb53a6ce",
        "49f605c76976abd89bd2d9136897933b170dde153dea4a819b8e34a6416abe27e7c080694bab8fc2bf00fe154ffd",
        "81c3c210bff202d71b0d847acd71c21b184594581ae49b65b0f7a755cbeeb24796a164a2e2c61f8c6315ce086227",
        "b1fa552aaf6686339089f440732714016db490e57cf280f039994f947b4a6aaecdd0a9013b9b9678915519365c76",
        "38eee0b62e38c6387c2e3d1455f3159f6597a99f7ae539cf11b1dc39e28b2bfd594393a900fb35a8b9876bfb482d",
        "eb48571bf833c800000003426d6f6f760000006c6d766864000000000000000000000000000003e8000001e00001",
        "00000100000000000000000000000001000000000000000000000000000000010000000000000000000000000000",
        "40000000000000000000000000000000000000000000000000000000000000020000026d7472616b0000005c746b",
        "68640000000300000000000000000000000100000000000001e00000000000000000000000000000000000010000",
        "00000000000000000000000000010000000000000000000000000000400000000080000000600000000000246564",
        "74730000001c656c73740000000000000001000001e00000000000010000000001e56d646961000000206d646864",
        "000000000000000000000000000032000000180055c400000000002d68646c720000000000000000766964650000",
        "00000000000000000000566964656f48616e646c657200000001906d696e6600000014766d686400000001000000",
        "00000000000000002464696e660000001c6472656600000000000000010000000c75726c20000000010000015073",
        "74626c000000a8737473640000000000000001000000987670303900000000000000010000000000000000000000",
        "0000000000008000600048000000480000000000000001184c61766336322e31312e313030206c69627670782d76",
        "7039000000000000000018ffff000000147670634301000000000a8202020200000000000a6669656c0100000000",
        "107061737000000001000000010000001462747274000000000002579c0000000000000018737474730000000000",
        "0000010000000c0000020000000014737473730000000000000001000000010000001c7374736300000000000000",
        "01000000010000000c00000001000000447374737a00000000000000000000000c00000b79000001b20000023f00",
        "00020d0000026f000001d500000395000001bf00000334000001d200000226000001bf000000147374636f000000",
        "00000000010000002c0000006175647461000000596d657461000000000000002168646c7200000000000000006d",
        "6469726170706c0000000000000000000000002c696c737400000024a9746f6f0000001c64617461000000010000",
        "00004c61766636322e332e313030",
    );

    #[test]
    fn hevc_and_av1_10bit_mft_and_source_reader_p010_nv12_round_trip() {
        use crate::mfplat_com::{
            MF_SOURCE_READERF_ENDOFSTREAM, MF_SOURCE_READER_FIRST_VIDEO_STREAM,
        };
        use crate::mfplat_ebml::mfplat_av1::tests::{
            fnv1a64, AV1_10_IP_MP4_HASHES, AV1_10_IP_MP4_HEX,
        };
        use crate::mfplat_h264::mfplat_hevc::tests::{
            decode_hex_bytes, HEVC10_IPB_MP4_HASHES, HEVC10_IPB_MP4_HEX,
        };
        use crate::mfplat_h264::mfplat_hevc::{extract_mp4_hevc_samples, extract_mp4_hvcc_configs};

        let p010_to_yuv420p10le = |p010: &[u8], w: usize, h: usize| -> Vec<u8> {
            let y_cnt = w * h;
            let uv_cnt = (w / 2) * (h / 2);
            assert_eq!(p010.len(), (y_cnt + uv_cnt * 2) * 2);
            let mut y_out = Vec::with_capacity(y_cnt * 2);
            let mut u_out = Vec::with_capacity(uv_cnt * 2);
            let mut v_out = Vec::with_capacity(uv_cnt * 2);
            for i in 0..y_cnt {
                let word = u16::from_le_bytes([p010[i * 2], p010[i * 2 + 1]]);
                assert_eq!(word & 0x3F, 0, "P010 Y low 6 bits must be zero");
                y_out.extend_from_slice(&(word >> 6).to_le_bytes());
            }
            let uv_off = y_cnt * 2;
            for i in 0..uv_cnt {
                let uw = u16::from_le_bytes([p010[uv_off + i * 4], p010[uv_off + i * 4 + 1]]);
                let vw = u16::from_le_bytes([p010[uv_off + i * 4 + 2], p010[uv_off + i * 4 + 3]]);
                assert_eq!(uw & 0x3F, 0, "P010 U low 6 bits must be zero");
                assert_eq!(vw & 0x3F, 0, "P010 V low 6 bits must be zero");
                u_out.extend_from_slice(&(uw >> 6).to_le_bytes());
                v_out.extend_from_slice(&(vw >> 6).to_le_bytes());
            }
            y_out.extend_from_slice(&u_out);
            y_out.extend_from_slice(&v_out);
            y_out
        };

        let plat = Arc::new(MfPlatformState::new());
        let hevc_mp4 = decode_hex_bytes(HEVC10_IPB_MP4_HEX);
        let av1_mp4 = decode_hex_bytes(AV1_10_IP_MP4_HEX);
        let read_sr_all = |bytes: &[u8], out_subtype: Guid| -> Vec<Vec<u8>> {
            unsafe {
                let mut sr = ptr::null_mut();
                assert_eq!(
                    plat.create_source_reader_from_bytes(bytes.to_vec(), &mut sr),
                    S_OK
                );
                let set_cur: abi_fn!(fn(*mut MfComObject, u32, *mut u32, *mut MfComObject) -> i32) =
                    vslot(sr, 7);
                let read_smp: abi_fn!(
                    fn(
                        *mut MfComObject,
                        u32,
                        u32,
                        *mut u32,
                        *mut u32,
                        *mut i64,
                        *mut *mut MfComObject,
                    ) -> i32
                ) = vslot(sr, 9);
                let rel_sr: FnRelease = vslot(sr, 2);

                let mut mt = ptr::null_mut();
                assert_eq!(plat.create_media_type(&mut mt), S_OK);
                let sgm: FnSetGuid = vslot(mt, 24);
                assert_eq!(sgm(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
                assert_eq!(sgm(mt, &MF_MT_SUBTYPE, &out_subtype), S_OK);
                assert_eq!(
                    set_cur(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, ptr::null_mut(), mt),
                    S_OK
                );
                let rel_mt: FnRelease = vslot(mt, 2);
                rel_mt(mt);

                let mut out = Vec::new();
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
                        break;
                    }
                    if !smp.is_null() {
                        out.push(read_sample_bytes(smp));
                        let rs: FnRelease = vslot(smp, 2);
                        rs(smp);
                    }
                }
                rel_sr(sr);
                out
            }
        };

        // 1. IMFSourceReader P010 + NV12 + RGB32 on HEVC Main10 MP4.
        let hevc_p010 = read_sr_all(&hevc_mp4, MF_VIDEO_FORMAT_P010);
        assert_eq!(hevc_p010.len(), HEVC10_IPB_MP4_HASHES.len());
        for (i, (raw, &exp_h)) in hevc_p010
            .iter()
            .zip(HEVC10_IPB_MP4_HASHES.iter())
            .enumerate()
        {
            let p10 = p010_to_yuv420p10le(raw, 64, 64);
            assert_eq!(fnv1a64(&p10), exp_h, "hevc10 SR P010 f{i}");
        }
        let hevc_nv12 = read_sr_all(&hevc_mp4, MF_VIDEO_FORMAT_NV12);
        assert_eq!(hevc_nv12.len(), HEVC10_IPB_MP4_HASHES.len());
        assert!(hevc_nv12.iter().all(|f| f.len() == 64 * 64 * 3 / 2));
        let hevc_rgb = read_sr_all(&hevc_mp4, MF_VIDEO_FORMAT_RGB32);
        assert_eq!(hevc_rgb.len(), HEVC10_IPB_MP4_HASHES.len());
        assert!(hevc_rgb.iter().all(|f| f.len() == 64 * 64 * 4));

        // 2. IMFSourceReader P010 + NV12 + RGB32 on AV1 10-bit MP4.
        let av1_p010 = read_sr_all(&av1_mp4, MF_VIDEO_FORMAT_P010);
        assert_eq!(av1_p010.len(), AV1_10_IP_MP4_HASHES.len());
        for (i, (raw, &exp_h)) in av1_p010.iter().zip(AV1_10_IP_MP4_HASHES.iter()).enumerate() {
            let p10 = p010_to_yuv420p10le(raw, 64, 64);
            assert_eq!(fnv1a64(&p10), exp_h, "av1 10bit SR P010 f{i}");
        }
        let av1_nv12 = read_sr_all(&av1_mp4, MF_VIDEO_FORMAT_NV12);
        assert_eq!(av1_nv12.len(), AV1_10_IP_MP4_HASHES.len());
        assert!(av1_nv12.iter().all(|f| f.len() == 64 * 64 * 3 / 2));
        let av1_rgb = read_sr_all(&av1_mp4, MF_VIDEO_FORMAT_RGB32);
        assert_eq!(av1_rgb.len(), AV1_10_IP_MP4_HASHES.len());
        assert!(av1_rgb.iter().all(|f| f.len() == 64 * 64 * 4));

        // 3. Direct MFT P010 test on HEVC Main10 (output type index 4 == P010).
        unsafe {
            let raw_hvcc = extract_mp4_hvcc_configs(&hevc_mp4);
            let (_, samples) = extract_mp4_hevc_samples(&hevc_mp4).unwrap();
            let hvc1_in = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_HVC1,
            };
            let p010_out = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_P010,
            };
            let mut acts = ptr::null_mut();
            let mut cnt = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &hvc1_in,
                    &p010_out,
                    &mut acts,
                    &mut cnt,
                ),
                S_OK
            );
            assert_eq!(cnt, 1);
            let act = *acts;
            let activate: abi_fn!(fn(*mut MfComObject, *const Guid, *mut *mut c_void) -> i32) =
                vslot(act, 33);
            let mut mft_raw = ptr::null_mut();
            assert_eq!(activate(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
            let rel_act: FnRelease = vslot(act, 2);
            rel_act(act);
            mf_task_mem_free(acts.cast());

            let mft: *mut MfComObject = mft_raw.cast();
            let avail_out: abi_fn!(fn(*mut MfComObject, u32, u32, *mut *mut MfComObject) -> i32) =
                vslot(mft, 14);
            let set_in: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 15);
            let set_out: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 16);
            let proc_msg: abi_fn!(fn(*mut MfComObject, u32, usize) -> i32) = vslot(mft, 23);
            let proc_in: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 24);
            let proc_out: abi_fn!(
                fn(*mut MfComObject, u32, u32, *mut MftOutputDataBuffer, *mut u32) -> i32
            ) = vslot(mft, 25);
            let rel: FnRelease = vslot(mft, 2);

            let mut in_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
            let sg: FnSetGuid = vslot(in_mt, 24);
            let sb: FnSetBlob = vslot(in_mt, 26);
            assert_eq!(sg(in_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sg(in_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_HVC1), S_OK);
            assert_eq!(
                sb(
                    in_mt,
                    &MF_MT_USER_DATA,
                    raw_hvcc[0].as_ptr(),
                    raw_hvcc[0].len() as u32
                ),
                S_OK
            );
            assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);
            rel(in_mt);

            let mut out_mt = ptr::null_mut();
            assert_eq!(avail_out(mft, 0, 4, &mut out_mt), S_OK);
            assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);
            rel(out_mt);

            let mut mft_frames = Vec::new();
            let drain_one = |out: &mut Vec<Vec<u8>>| loop {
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
                out.push(read_sample_bytes(odb.p_sample));
                rel(odb.p_sample);
            };
            for (si, s) in samples.iter().enumerate() {
                let smp = make_sample_with_bytes(&plat, s, (si as i64) * 333_333);
                assert_eq!(proc_in(mft, 0, smp, 0), S_OK);
                rel(smp);
                drain_one(&mut mft_frames);
            }
            assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_DRAIN, 0), S_OK);
            drain_one(&mut mft_frames);
            assert_eq!(mft_frames.len(), HEVC10_IPB_MP4_HASHES.len());
            for (i, (raw, &exp_h)) in mft_frames
                .iter()
                .zip(HEVC10_IPB_MP4_HASHES.iter())
                .enumerate()
            {
                assert_eq!(
                    fnv1a64(&p010_to_yuv420p10le(raw, 64, 64)),
                    exp_h,
                    "hevc10 MFT P010 f{i}"
                );
            }
            rel(mft);
        }

        // 4. Verify MFTEnumEx discovers AV1 decoder MFT for P010 output as well.
        unsafe {
            let av1_in = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_AV01,
            };
            let p010_out = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_P010,
            };
            let mut acts = ptr::null_mut();
            let mut cnt = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &av1_in,
                    &p010_out,
                    &mut acts,
                    &mut cnt,
                ),
                S_OK
            );
            assert_eq!(cnt, 1);
            let act = *acts;
            let rel_act: FnRelease = vslot(act, 2);
            rel_act(act);
            mf_task_mem_free(acts.cast());
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn vp9_profile2_10bit_mft_and_source_reader_p010_nv12_round_trip() {
        use crate::mfplat_ebml::mfplat_vp9::tests::{
            decode_hex, fnv1a64, parse_ivf_packets, VP9_10_IP_HASHES, VP9_10_IP_IVF_HEX,
        };

        const VP9_10_IP_MP4_HEX: &str = concat!(
        "0000001c6674797069736f6d0000020069736f6d69736f326d703431000000086672656500000eff6d6461749249",
        "83420001f801fb021c120e0c180002c87cbfb3df85f8fe36efe8de8b76fa6f55e93d67aae91e93767abc59e9fa31",
        "375f6ff9feebe97ad7fe41d977d72a9c1b87de3de9ba37d6fde13bf77a6e8bbbc1b7d283e07be169a38a1c73acdf",
        "57d133261defe19bb002ce40007fc27cceab709ace26c92b6c8c40f917a18ca893eee1e164597ad91003d3ff639d",
        "ef1244968a57039787b7875b4c0e179358ed98bade99b5942b9ce85767debf907afde0e5a9b1854233cd742a196c",
        "9dbf5b9a4c4c3e48037207a82993fba8556fa41c72fdc83f24805b4e5278cd4b55143961af5f54cc08e5ff3cdc97",
        "bfcdd3f352cbbfe71b0863cb0cf50857dfae6db6355199cb5c8d00353da397284a28668bf80a2aeaf256e3c17a1d",
        "ef8bc71a6f0bcf1ea693596770d0773554b8b33a44de586bfd2a27997fe92e1525fb52eaf118bc537abccb367066",
        "6d3f1ba63c4d77196a324d4d6c8a0cbc18bedee40a6ed5504c6dbd4e36e898f91e43d5103c10e4205f114246a28c",
        "836f4230edafd1edf6654dcd6abbd791451f11ed85af0b8e2e85fe90b71afc17ffa33c09d7f1daee797ae74ba05c",
        "d999adf63da1db5f4d0366cc1adbee6c7f5229fd79d7fce9a9d55c14a8f75e6b7510b68954d307f4dd13538bff99",
        "395dc28cd60cea15b2ece3dedc4851180b46fab0c9511d96c583702dcf355c07f891fb2f5918796be6ec81dfcf05",
        "43e83badd4b2552d9e18ad6eb3e75e022a75265fd1d7698cb39355b1ce812e36d8a1dac35bf79bf7d4ec19ada02c",
        "f54f61ace8c7491a500977235ba670797807ff3184c78c4ee5b79eeba6dbb2b6c4e51455c6f910df152bbcdc746b",
        "52a6c0211a0cab4605a3cdda91767687134ccc014e3ef173fb2093e1d05f14f4245b9f8b59c8551871998ff8f321",
        "ddc824074161f09cad5d9ebbadd6c7d000794338cf6fd985ea98d32fe6004800b21b61cd61650bd4eff3ddd2f78c",
        "59cc22b31d0ca66a60dbe92e6a2ce667991e45b7e74efaa88d7e41cd761934ca5332cdb4fa2bc638337b1f977ad0",
        "1fe18ca8a259e0ec611be05df499e1034b5dc9cbfe3c976d75837417597eb732f1bc7ad5c55eb4e96f101bbcd322",
        "7ffef26ffe22611930dc02934a1794dda6a006941d5e20a60b653003d9a2c9dde6df914449fd970b06c76856bbdf",
        "90bc17bf7859f6459c1d7f73f8123b618495501b7b980195c9c0338847e07b35b3056458c313203eb7a31771921e",
        "e631446a4b51905132c6c4b10db16e5da351ec9d63806173c2c1eed18026e38e48344efdb9b7f791d948e3477c69",
        "e28290f1f9cbabaddf80b72fd6b9c2a5eae1c5c3783f63703d1336d0b18ca09f919f4ce7e43df1b84ce5ab700ce5",
        "795747a9652f88d1e988b6840e62f558edb26baa6b114c61df957cf95dde5cbe443b723de019cf03b2ddf43f798f",
        "0fbfc045e40621d7e0ece2477135ab8bf68b5ea5aa812e099665b29b965c2464c20c177df53ef446a67076d0372e",
        "022db1fe5261813fbbe8ae2c6a75ed3f148f9a0e3a4cc1376cca3cf9eff4bef97521a3709448002b383a3d2e0ee7",
        "16402cf02bd1938fa1d5dff2a722df8768044bcec86b297dd7be9a435fbb0dcadbbb1ff02d2953a93dc83d85517c",
        "599f0db55c89ad13d3e64f15c50ce278b3cf869328377e407bbf2be0ddb14fd7f237804d8d88fd34d48ffeac43ad",
        "95fbc9d7cb8abb1eaa83710c683a5ab5223d1701571d70fc4a1c8bcd144a36449f82bf35325d34258d4f3fea4ac4",
        "9913a5313354239ea8900bb75e8e4d3c551ae20880c622e1e11ef011f270ad144d5b67b621e92bb78b8a22757ddd",
        "79372432de5fe63cece3653e1bd5b57d848239eddfb1a4ba3739ea54a383cfe1b30a76f3c224d0bcc475dffef550",
        "688b0b14f3b14e859236af19ea969099b260ed83c2f7b714e219129d5136f2221347c137cd3c1b0fb5cc0867d33d",
        "87618a96b40991c82d87941276c65ebf4a161d6ab68cbcbc364b3be3126debca76fec297be6b04900953976de996",
        "d5fc320fd86946f1ddbbfa79962619252afed0c3f7137dad27d404f6f70f4195530eaa5703d7fd67eaaa47441cac",
        "5cae4daebffac2060363a75c2b1aeb5fa608f3ff16d535fec2d5a3edd3075ba9d9adb2c332489c2276b851c9c013",
        "378d9ea9a6f138c08a7b17171c6761ab4ea6b23ad98d342209832e174b0daa6e905096c203fe435ad9e761ff91e0",
        "e8d9f2fffd8a234f3883539721c0c9faef76fd7ed60b08e720818a928c254a9f94d71aee629696ffc57756e7be83",
        "dd97c475bdf98df3c3b24620bc868e8a730878575a392413b10369c20751737a9d61577cb410c8128adfb000d61a",
        "dc5814f170f2dae97fedf3957a6d76cbdd7924fbc8f2812180a7616f3701b5fd4e2d59eca3196cb3dcf7e728deb4",
        "785712bfed8b98d330e999857d976af463e741daeb29794cab0bd0767ad6e6f334e3d84a48d3d4d340d1595352f0",
        "d04b85413e22c0e93da1b8d57db72bf45e513761894980faa7683e6081698adca906c9b13dbbb83e1069d22b50ab",
        "52d2a199134e3e21634c7b9266b4b29c292229c5e1b57c01751fb37702777b5e9e4bd736d12467de2a2a0a8646da",
        "b002eb386a0a74b581b4f4821109b739ff26566c19a4791135aa9da533b99b65c2ab7252918ff3367736a773b7df",
        "1babe627fa97b747d561c7c816968d17356638bdc620e22c17967db360ff4eb27163d75f9a69fd140bb7dfd07486",
        "fca5166346092e61bac517ae0adfca28ab28045f6a2c1d6ef850d273b93995eb020ab50845a9844bcfe4709c6410",
        "e04320749ce1fe321e1e98bfe2cbeb12774bca996712a7dd6178e9b44be9d487f5dd49a4e58837b895644450e3b5",
        "47fb632fe8bd76f4a8476f585b8fe0985198b96ff10f995fd18df3d1f6146069df2d0c1f2007ea4ac2ce34767b1f",
        "135dee7f820a1e1cd8f730428b8096004092f0512800001470cd8000007f3cfff345746c1a89a06d18ba13114a15",
        "6e9aa667980c673206e5d652877eb7abdcdd2b08abef0d5b4600d106b1968e8fe6c71e195b6310aa709ceef00de1",
        "972a947523a29f432dbe94fa1383610666e5d64a577e22f7e84710e245af15eabf6b30845227f695ce1495b4bbe5",
        "11dbc7050bc5defad20e4b644d3f3516378fd1d79daf8f75226ce2b1a6f058f625f2c0148f6e14fc03efd990d47c",
        "b9233572739d50b3b3444c144e697d8e172351a4ab41a9f37035902ed17927eb98f3f59c94e62fc1eaa38d7b43dc",
        "546c752ff8afd42b3273b6bc05a1122ce9b9686ce10131874958e6402332e5952e052715f6811878d32e79b5100f",
        "adb8a0b723fe72f7caa4a9d656f385b746cec2724f3f7876ec6c8af23dddaaaaeb3b5fc81e1c5168f3731c69b188",
        "674d0096004092f0412280000c7000007f80c2e78c3d51574cd088ce51bf3001c5a17534f4b7fbf8269cc54c9e3a",
        "f6e081c4ab3a3830b7e273aa237936a7d5e987d18704e9a9aede7460fdd3ca04130277a0278c6443118ccd7df5fa",
        "a31e864492e1f832d81e952498144bb5a5459d35930d8938e43939db4a8fd17b42ba291bdb8dfd061b079303615c",
        "d5996ac7a02c43ea90b7b4edef71c3822d4d9dfe0604fd78321c3755176e5548ddcd65475c5f0031b350217afdfa",
        "50a77114b24b5157bdc1be1289dcaffe88eb09a54b7f450867f01519376d9d9792de26fbf141fe32957c4f5ab0d4",
        "88f2020040dda2b34c96f0cd66c482822b7c8840bfc03162d80cd919c54359088fc1ac0f0985829d438cb79e93e8",
        "0e961dc02427f5b0b8842b8e2eeee1c1fc06ee795cd9c8c610939bc43a3679aa054d0b59d994d4304c5586a8eeed",
        "e01a2da5e26bb07b7c50f8af398bc163d5f16ce94e1927f1437c9f820096004092f0612800002476861ff5c09820",
        "00007fb10d88be1a5b62ff9f938926f8c0c4c3b632f4eec742988f74d0ed5c4ee5ea39fdf6c53fc4288115f58cd1",
        "69df37331af47aa598561d10d630ef9f5dcd0a10fafcacbf79780c6e54ef1ca900d1e127f946323b9701c73fedbe",
        "ea51da7a6f6524625a955bf99dcf37e847a0ebcc37e7b13ce7c52cacdf288d37d68fca25239d579191de02bfcad5",
        "c82623da9852241dc23525efc9e070711673e4a0cc1017a8bbfc385474e36b9ac084027ca04022d6d6eb8d9f235d",
        "d11c826ca5b05a64d6df214915420e8216a4a70350ff0ddbf9cebe5afd290e9eb206b50f3edb600393ecd1d0df15",
        "0096004092f0311d000040776b6f7ef34400f876b00ee6377e00007fa68eee31bb80624c2d5f1f3a95ef1631d27e",
        "e3a7f73a9760e7ae2a91a09c8b4eae5e337e4fe2976ff8d4a6df01e6544fd01b641742747f8967cfb66eae630721",
        "1b206539d142e16c4f39fb625d8d9e874e4b29884a4a5c20bf5bbda51cc701410d6cf9de1ea43026a0fe3a8fcc22",
        "741d6d047296d8a6d681ab30054fb4c257d81b16b748910be0ac6097a458a003a1f1307d552d929c0b7396a717df",
        "2bd3743174e03636e2d884d01b69cef44052ba16a90844255a1781b3c02c8197bbb1341a43db3ffbfadfa8ad426a",
        "e99b6d46f645c4e599e2e797f09db31ba0edb6fdec8d68ad1f3e1c3e8075ecd1d6649232aa0532fa09dd2d4cd4ed",
        "bfff14d5337bf3d6ac0f16546b0a9a12033455c99eaa6ef0c73f66d700d2c2b8ddbce34fa4fe02349f1b591c82d3",
        "a71fa95ed09049a9ecef68feb4cba8d6d21de851b743ed4dc822da653373c8ec236e56e9a1cb571f211b8d271dc1",
        "83ef1cb9f7ac54a54d8fb84e3931f000a0aa0e25a2cb9b8ec6bb372595fb02235a451fb532be91dbd229affe02c6",
        "9fd63fc7e52bb1e0fc65efa42a90967955229c2a40540473b29bba0e4668b4ef62439d9c384911f6f4f4ba784712",
        "50faa05c87c27324a2d0636583baa27dae0888e93d1600c06ca3af1934674d00960040929c184a0000097a6d00bf",
        "c0123f80007da682dad7678a9b8f61ffb656da063c33e182f7c22fea95f2dab04cfd87fbd6cfabb0d861a1dbc5b2",
        "eca08e073f92036fbe806c19911e828c48fd3c34772cc4ba744dd2057f1c398483bc34c2b8fdb842adb099658ab8",
        "528e140c2740cffe3a9c4d035110c0885498ca704948305334e11873f4075daea223fab15e50182c3a61f93e2564",
        "c95fbe272c87accaf2cecba35d2989b7fcbb3fe65ecda40b99bed2c2dc706d16c8626647dccd03897680bb79b2d7",
        "3190656187003ce6cfab6cbed08a7cf7e888f5980553b6aee1f5ecf66a252147e3038a89d38c39da2dc2abdab23b",
        "60960dacef60ee279a90054262b3520863057e28500679b3d43867999194a61906c2ebd51384371cb329275d16d7",
        "7159fe75e8b4d74a96f09f9a496bfe5dafa376bd54021bab519b25f668db70e6d8ba68fb70ba236550ba3887fdd7",
        "fd05d0e8861a651fe270000000032a6d6f6f760000006c6d766864000000000000000000000000000003e8000000",
        "c8000100000100000000000000000000000001000000000000000000000000000000010000000000000000000000",
        "0000004000000000000000000000000000000000000000000000000000000000000002000002557472616b000000",
        "5c746b68640000000300000000000000000000000100000000000000c80000000000000000000000000000000000",
        "01000000000000000000000000000000010000000000000000000000000000400000000040000000400000000000",
        "24656474730000001c656c73740000000000000001000000c80000000000010000000001cd6d646961000000206d",
        "64686400000000000000000000000000003c0000000c0055c400000000002d68646c720000000000000000766964",
        "65000000000000000000000000566964656f48616e646c657200000001786d696e6600000014766d686400000001",
        "00000000000000000000002464696e660000001c6472656600000000000000010000000c75726c20000000010000",
        "01387374626c000000a8737473640000000000000001000000987670303900000000000000010000000000000000",
        "0000000000000000004000400048000000480000000000000001184c61766336322e31312e313030206c69627670",
        "782d767039000000000000000018ffff000000147670634301000000020aa202020200000000000a6669656c0100",
        "00000010706173700000000100000001000000146274727400000000000256980000000000000018737474730000",
        "000000000001000000060000020000000014737473730000000000000001000000010000001c7374736300000000",
        "000000010000000100000006000000010000002c7374737a00000000000000000000000600000826000001370000",
        "015c000000f8000001eb0000015b000000147374636f00000000000000010000002c000000617564746100000059",
        "6d657461000000000000002168646c7200000000000000006d6469726170706c0000000000000000000000002c69",
        "6c737400000024a9746f6f0000001c6461746100000001000000004c61766636322e332e313030",
    );
        const VP9_10_IP_WEBM_HEX: &str = concat!(
        "1a45dfa39f4286810142f7810142f2810442f381084282847765626d428781024285810218538067010000000000",
        "10e8114d9b74ba4dbb8b53ab841549a96653ac81a14dbb8b53ab841654ae6b53ac81d64dbb8c53ab841254c36753",
        "ac8201234dbb8c53ab841c53bb6b53ac8210d2ec0100000000000059000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000001549a966b02ad7b1830f42404d808c4c6176663632",
        "2e332e31303057418c4c61766636322e332e31303044898840690000000000001654ae6bc8ae010000000000003f",
        "d7810173c588322231a21070185b9c810022b59c83756e648881008685565f56503983810123e3838401fca055e0",
        "90b08140ba81409a810255b08455b981011254c367407f73739f63c08067c89945a387454e434f44455244878c4c",
        "61766636322e332e3130307373da63c08b63c588322231a21070185b67c8a545a387454e434f4445524487984c61",
        "766336322e31312e313030206c69627670782d76703967c8a145a3884455524154494f4e44879330303a30303a30",
        "302e323030303030303030001f43b6754f24e78100a3482a81000080924983420001f801fb021c120e0c180002c8",
        "7cbfb3df85f8fe36efe8de8b76fa6f55e93d67aae91e93767abc59e9fa31375f6ff9feebe97ad7fe41d977d72a9c",
        "1b87de3de9ba37d6fde13bf77a6e8bbbc1b7d283e07be169a38a1c73acdf57d133261defe19bb002ce40007fc27c",
        "ceab709ace26c92b6c8c40f917a18ca893eee1e164597ad91003d3ff639def1244968a57039787b7875b4c0e1793",
        "58ed98bade99b5942b9ce85767debf907afde0e5a9b1854233cd742a196c9dbf5b9a4c4c3e48037207a82993fba8",
        "556fa41c72fdc83f24805b4e5278cd4b55143961af5f54cc08e5ff3cdc97bfcdd3f352cbbfe71b0863cb0cf50857",
        "dfae6db6355199cb5c8d00353da397284a28668bf80a2aeaf256e3c17a1def8bc71a6f0bcf1ea693596770d07735",
        "54b8b33a44de586bfd2a27997fe92e1525fb52eaf118bc537abccb3670666d3f1ba63c4d77196a324d4d6c8a0cbc",
        "18bedee40a6ed5504c6dbd4e36e898f91e43d5103c10e4205f114246a28c836f4230edafd1edf6654dcd6abbd791",
        "451f11ed85af0b8e2e85fe90b71afc17ffa33c09d7f1daee797ae74ba05cd999adf63da1db5f4d0366cc1adbee6c",
        "7f5229fd79d7fce9a9d55c14a8f75e6b7510b68954d307f4dd13538bff99395dc28cd60cea15b2ece3dedc485118",
        "0b46fab0c9511d96c583702dcf355c07f891fb2f5918796be6ec81dfcf0543e83badd4b2552d9e18ad6eb3e75e02",
        "2a75265fd1d7698cb39355b1ce812e36d8a1dac35bf79bf7d4ec19ada02cf54f61ace8c7491a500977235ba67079",
        "7807ff3184c78c4ee5b79eeba6dbb2b6c4e51455c6f910df152bbcdc746b52a6c0211a0cab4605a3cdda91767687",
        "134ccc014e3ef173fb2093e1d05f14f4245b9f8b59c8551871998ff8f321ddc824074161f09cad5d9ebbadd6c7d0",
        "00794338cf6fd985ea98d32fe6004800b21b61cd61650bd4eff3ddd2f78c59cc22b31d0ca66a60dbe92e6a2ce667",
        "991e45b7e74efaa88d7e41cd761934ca5332cdb4fa2bc638337b1f977ad01fe18ca8a259e0ec611be05df499e103",
        "4b5dc9cbfe3c976d75837417597eb732f1bc7ad5c55eb4e96f101bbcd3227ffef26ffe22611930dc02934a1794dd",
        "a6a006941d5e20a60b653003d9a2c9dde6df914449fd970b06c76856bbdf90bc17bf7859f6459c1d7f73f8123b61",
        "8495501b7b980195c9c0338847e07b35b3056458c313203eb7a31771921ee631446a4b51905132c6c4b10db16e5d",
        "a351ec9d63806173c2c1eed18026e38e48344efdb9b7f791d948e3477c69e28290f1f9cbabaddf80b72fd6b9c2a5",
        "eae1c5c3783f63703d1336d0b18ca09f919f4ce7e43df1b84ce5ab700ce5795747a9652f88d1e988b6840e62f558",
        "edb26baa6b114c61df957cf95dde5cbe443b723de019cf03b2ddf43f798f0fbfc045e40621d7e0ece2477135ab8b",
        "f68b5ea5aa812e099665b29b965c2464c20c177df53ef446a67076d0372e022db1fe5261813fbbe8ae2c6a75ed3f",
        "148f9a0e3a4cc1376cca3cf9eff4bef97521a3709448002b383a3d2e0ee716402cf02bd1938fa1d5dff2a722df87",
        "68044bcec86b297dd7be9a435fbb0dcadbbb1ff02d2953a93dc83d85517c599f0db55c89ad13d3e64f15c50ce278",
        "b3cf869328377e407bbf2be0ddb14fd7f237804d8d88fd34d48ffeac43ad95fbc9d7cb8abb1eaa83710c683a5ab5",
        "223d1701571d70fc4a1c8bcd144a36449f82bf35325d34258d4f3fea4ac49913a5313354239ea8900bb75e8e4d3c",
        "551ae20880c622e1e11ef011f270ad144d5b67b621e92bb78b8a22757ddd79372432de5fe63cece3653e1bd5b57d",
        "848239eddfb1a4ba3739ea54a383cfe1b30a76f3c224d0bcc475dffef550688b0b14f3b14e859236af19ea969099",
        "b260ed83c2f7b714e219129d5136f2221347c137cd3c1b0fb5cc0867d33d87618a96b40991c82d87941276c65ebf",
        "4a161d6ab68cbcbc364b3be3126debca76fec297be6b04900953976de996d5fc320fd86946f1ddbbfa7996261925",
        "2afed0c3f7137dad27d404f6f70f4195530eaa5703d7fd67eaaa47441cac5cae4daebffac2060363a75c2b1aeb5f",
        "a608f3ff16d535fec2d5a3edd3075ba9d9adb2c332489c2276b851c9c013378d9ea9a6f138c08a7b17171c6761ab",
        "4ea6b23ad98d342209832e174b0daa6e905096c203fe435ad9e761ff91e0e8d9f2fffd8a234f3883539721c0c9fa",
        "ef76fd7ed60b08e720818a928c254a9f94d71aee629696ffc57756e7be83dd97c475bdf98df3c3b24620bc868e8a",
        "730878575a392413b10369c20751737a9d61577cb410c8128adfb000d61adc5814f170f2dae97fedf3957a6d76cb",
        "dd7924fbc8f2812180a7616f3701b5fd4e2d59eca3196cb3dcf7e728deb4785712bfed8b98d330e999857d976af4",
        "63e741daeb29794cab0bd0767ad6e6f334e3d84a48d3d4d340d1595352f0d04b85413e22c0e93da1b8d57db72bf4",
        "5e513761894980faa7683e6081698adca906c9b13dbbb83e1069d22b50ab52d2a199134e3e21634c7b9266b4b29c",
        "292229c5e1b57c01751fb37702777b5e9e4bd736d12467de2a2a0a8646dab002eb386a0a74b581b4f4821109b739",
        "ff26566c19a4791135aa9da533b99b65c2ab7252918ff3367736a773b7df1babe627fa97b747d561c7c816968d17",
        "356638bdc620e22c17967db360ff4eb27163d75f9a69fd140bb7dfd07486fca5166346092e61bac517ae0adfca28",
        "ab28045f6a2c1d6ef850d273b93995eb020ab50845a9844bcfe4709c6410e04320749ce1fe321e1e98bfe2cbeb12",
        "774bca996712a7dd6178e9b44be9d487f5dd49a4e58837b895644450e3b547fb632fe8bd76f4a8476f585b8fe098",
        "5198b96ff10f995fd18df3d1f6146069df2d0c1f2007ea4ac2ce34767b1f135dee7f820a1e1cd8f730428b80a341",
        "3b8100210096004092f0512800001470cd8000007f3cfff345746c1a89a06d18ba13114a156e9aa667980c673206",
        "e5d652877eb7abdcdd2b08abef0d5b4600d106b1968e8fe6c71e195b6310aa709ceef00de1972a947523a29f432d",
        "be94fa1383610666e5d64a577e22f7e84710e245af15eabf6b30845227f695ce1495b4bbe511dbc7050bc5defad2",
        "0e4b644d3f3516378fd1d79daf8f75226ce2b1a6f058f625f2c0148f6e14fc03efd990d47cb9233572739d50b3b3",
        "444c144e697d8e172351a4ab41a9f37035902ed17927eb98f3f59c94e62fc1eaa38d7b43dc546c752ff8afd42b32",
        "73b6bc05a1122ce9b9686ce10131874958e6402332e5952e052715f6811878d32e79b5100fadb8a0b723fe72f7ca",
        "a4a9d656f385b746cec2724f3f7876ec6c8af23dddaaaaeb3b5fc81e1c5168f3731c69b188674d00a34160810043",
        "0096004092f0412280000c7000007f80c2e78c3d51574cd088ce51bf3001c5a17534f4b7fbf8269cc54c9e3af6e0",
        "81c4ab3a3830b7e273aa237936a7d5e987d18704e9a9aede7460fdd3ca04130277a0278c6443118ccd7df5faa31e",
        "864492e1f832d81e952498144bb5a5459d35930d8938e43939db4a8fd17b42ba291bdb8dfd061b079303615cd599",
        "6ac7a02c43ea90b7b4edef71c3822d4d9dfe0604fd78321c3755176e5548ddcd65475c5f0031b350217afdfa50a7",
        "7114b24b5157bdc1be1289dcaffe88eb09a54b7f450867f01519376d9d9792de26fbf141fe32957c4f5ab0d488f2",
        "020040dda2b34c96f0cd66c482822b7c8840bfc03162d80cd919c54359088fc1ac0f0985829d438cb79e93e80e96",
        "1dc02427f5b0b8842b8e2eeee1c1fc06ee795cd9c8c610939bc43a3679aa054d0b59d994d4304c5586a8eeede01a",
        "2da5e26bb07b7c50f8af398bc163d5f16ce94e1927f1437c9f8200a340fc8100640096004092f061280000247686",
        "1ff5c0982000007fb10d88be1a5b62ff9f938926f8c0c4c3b632f4eec742988f74d0ed5c4ee5ea39fdf6c53fc428",
        "8115f58cd169df37331af47aa598561d10d630ef9f5dcd0a10fafcacbf79780c6e54ef1ca900d1e127f946323b97",
        "01c73fedbeea51da7a6f6524625a955bf99dcf37e847a0ebcc37e7b13ce7c52cacdf288d37d68fca25239d579191",
        "de02bfcad5c82623da9852241dc23525efc9e070711673e4a0cc1017a8bbfc385474e36b9ac084027ca04022d6d6",
        "eb8d9f235dd11c826ca5b05a64d6df214915420e8216a4a70350ff0ddbf9cebe5afd290e9eb206b50f3edb600393",
        "ecd1d0df1500a341ef8100850096004092f0311d000040776b6f7ef34400f876b00ee6377e00007fa68eee31bb80",
        "624c2d5f1f3a95ef1631d27ee3a7f73a9760e7ae2a91a09c8b4eae5e337e4fe2976ff8d4a6df01e6544fd01b6417",
        "42747f8967cfb66eae6307211b206539d142e16c4f39fb625d8d9e874e4b29884a4a5c20bf5bbda51cc701410d6c",
        "f9de1ea43026a0fe3a8fcc22741d6d047296d8a6d681ab30054fb4c257d81b16b748910be0ac6097a458a003a1f1",
        "307d552d929c0b7396a717df2bd3743174e03636e2d884d01b69cef44052ba16a90844255a1781b3c02c8197bbb1",
        "341a43db3ffbfadfa8ad426ae99b6d46f645c4e599e2e797f09db31ba0edb6fdec8d68ad1f3e1c3e8075ecd1d664",
        "9232aa0532fa09dd2d4cd4edbfff14d5337bf3d6ac0f16546b0a9a12033455c99eaa6ef0c73f66d700d2c2b8ddbc",
        "e34fa4fe02349f1b591c82d3a71fa95ed09049a9ecef68feb4cba8d6d21de851b743ed4dc822da653373c8ec236e",
        "56e9a1cb571f211b8d271dc183ef1cb9f7ac54a54d8fb84e3931f000a0aa0e25a2cb9b8ec6bb372595fb02235a45",
        "1fb532be91dbd229affe02c69fd63fc7e52bb1e0fc65efa42a90967955229c2a40540473b29bba0e4668b4ef6243",
        "9d9c384911f6f4f4ba78471250faa05c87c27324a2d0636583baa27dae0888e93d1600c06ca3af1934674d00a341",
        "5f8100a700960040929c184a0000097a6d00bfc0123f80007da682dad7678a9b8f61ffb656da063c33e182f7c22f",
        "ea95f2dab04cfd87fbd6cfabb0d861a1dbc5b2eca08e073f92036fbe806c19911e828c48fd3c34772cc4ba744dd2",
        "057f1c398483bc34c2b8fdb842adb099658ab8528e140c2740cffe3a9c4d035110c0885498ca704948305334e118",
        "73f4075daea223fab15e50182c3a61f93e2564c95fbe272c87accaf2cecba35d2989b7fcbb3fe65ecda40b99bed2",
        "c2dc706d16c8626647dccd03897680bb79b2d73190656187003ce6cfab6cbed08a7cf7e888f5980553b6aee1f5ec",
        "f66a252147e3038a89d38c39da2dc2abdab23b60960dacef60ee279a90054262b3520863057e28500679b3d43867",
        "999194a61906c2ebd51384371cb329275d16d77159fe75e8b4d74a96f09f9a496bfe5dafa376bd54021bab519b25",
        "f668db70e6d8ba68fb70ba236550ba3887fdd7fd05d0e8861a651fe270001c53bb6b91bb8fb38100b78af78101f1",
        "8201a8f08103",
    );

        let p010_to_yuv420p10le = |p010: &[u8], w: usize, h: usize| -> Vec<u8> {
            let y_cnt = w * h;
            let uv_cnt = w.div_ceil(2) * h.div_ceil(2);
            assert_eq!(p010.len(), (y_cnt + uv_cnt * 2) * 2);
            let mut y_out = Vec::with_capacity(y_cnt * 2);
            let mut u_out = Vec::with_capacity(uv_cnt * 2);
            let mut v_out = Vec::with_capacity(uv_cnt * 2);
            for i in 0..y_cnt {
                let word = u16::from_le_bytes([p010[i * 2], p010[i * 2 + 1]]);
                assert_eq!(word & 0x3F, 0, "P010 Y low 6 bits must be zero");
                y_out.extend_from_slice(&(word >> 6).to_le_bytes());
            }
            let uv_off = y_cnt * 2;
            for i in 0..uv_cnt {
                let uw = u16::from_le_bytes([p010[uv_off + i * 4], p010[uv_off + i * 4 + 1]]);
                let vw = u16::from_le_bytes([p010[uv_off + i * 4 + 2], p010[uv_off + i * 4 + 3]]);
                assert_eq!(uw & 0x3F, 0, "P010 U low 6 bits must be zero");
                assert_eq!(vw & 0x3F, 0, "P010 V low 6 bits must be zero");
                u_out.extend_from_slice(&(uw >> 6).to_le_bytes());
                v_out.extend_from_slice(&(vw >> 6).to_le_bytes());
            }
            y_out.extend_from_slice(&u_out);
            y_out.extend_from_slice(&v_out);
            y_out
        };

        let plat = Arc::new(MfPlatformState::new());
        let vp9_mp4 = decode_hex(VP9_10_IP_MP4_HEX);
        let vp9_webm = decode_hex(VP9_10_IP_WEBM_HEX);

        let read_sr_all = |bytes: &[u8], out_subtype: Guid| -> Vec<Vec<u8>> {
            unsafe {
                let mut sr = ptr::null_mut();
                assert_eq!(
                    plat.create_source_reader_from_bytes(bytes.to_vec(), &mut sr),
                    S_OK
                );
                let set_cur: abi_fn!(fn(*mut MfComObject, u32, *mut u32, *mut MfComObject) -> i32) =
                    vslot(sr, 7);
                let read_smp: abi_fn!(
                    fn(
                        *mut MfComObject,
                        u32,
                        u32,
                        *mut u32,
                        *mut u32,
                        *mut i64,
                        *mut *mut MfComObject,
                    ) -> i32
                ) = vslot(sr, 9);
                let rel_sr: FnRelease = vslot(sr, 2);

                let mut mt = ptr::null_mut();
                assert_eq!(plat.create_media_type(&mut mt), S_OK);
                let sgm: FnSetGuid = vslot(mt, 24);
                assert_eq!(sgm(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
                assert_eq!(sgm(mt, &MF_MT_SUBTYPE, &out_subtype), S_OK);
                assert_eq!(
                    set_cur(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, ptr::null_mut(), mt),
                    S_OK
                );
                let rel_mt: FnRelease = vslot(mt, 2);
                rel_mt(mt);

                let mut out = Vec::new();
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
                        break;
                    }
                    if !smp.is_null() {
                        out.push(read_sample_bytes(smp));
                        let rs: FnRelease = vslot(smp, 2);
                        rs(smp);
                    }
                }
                rel_sr(sr);
                out
            }
        };

        // 1. IMFSourceReader P010 + NV12 + RGB32 on VP9 Profile 2 MP4 (vp09/vpcC) and WebM.
        for (label, container) in [("mp4", vp9_mp4.as_slice()), ("webm", vp9_webm.as_slice())] {
            let p010_frames = read_sr_all(container, MF_VIDEO_FORMAT_P010);
            assert_eq!(p010_frames.len(), VP9_10_IP_HASHES.len(), "{label} count");
            for (i, (raw, &exp_h)) in p010_frames.iter().zip(VP9_10_IP_HASHES.iter()).enumerate() {
                assert_eq!(
                    fnv1a64(&p010_to_yuv420p10le(raw, 64, 64)),
                    exp_h,
                    "vp9 10bit {label} SR P010 f{i}"
                );
            }
            let nv12_frames = read_sr_all(container, MF_VIDEO_FORMAT_NV12);
            assert_eq!(nv12_frames.len(), VP9_10_IP_HASHES.len());
            assert!(nv12_frames.iter().all(|f| f.len() == 64 * 64 * 3 / 2));
            let rgb_frames = read_sr_all(container, MF_VIDEO_FORMAT_RGB32);
            assert_eq!(rgb_frames.len(), VP9_10_IP_HASHES.len());
            assert!(rgb_frames.iter().all(|f| f.len() == 64 * 64 * 4));
        }

        // 2. Direct CLSID_AL_VP9_DECODER_MFT P010 test: indices 0..=3 unchanged, index 4 == P010.
        unsafe {
            let vp9_in = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_VP90,
            };
            let p010_out = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_P010,
            };
            let mut acts = ptr::null_mut();
            let mut cnt = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &vp9_in,
                    &p010_out,
                    &mut acts,
                    &mut cnt,
                ),
                S_OK
            );
            assert_eq!(cnt, 1);
            let act = *acts;
            let get_guid: FnGetGuid = vslot(act, 10);
            let mut clsid = ZERO_GUID;
            assert_eq!(
                get_guid(act, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut clsid),
                S_OK
            );
            assert_eq!(clsid, CLSID_AL_VP9_DECODER_MFT);

            let act_fn: FnActActivate = vslot(act, 33);
            let mut mft_raw: *mut c_void = ptr::null_mut();
            assert_eq!(act_fn(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
            let mft: *mut MfComObject = mft_raw.cast();
            let rel_act: FnRelease = vslot(act, 2);
            rel_act(act);
            mf_task_mem_free(acts.cast());

            let avail_out: abi_fn!(fn(*mut MfComObject, u32, u32, *mut *mut MfComObject) -> i32) =
                vslot(mft, 14);
            let set_in: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 15);
            let set_out: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 16);
            let proc_msg: abi_fn!(fn(*mut MfComObject, u32, usize) -> i32) = vslot(mft, 23);
            let proc_in: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 24);
            let proc_out: abi_fn!(
                fn(*mut MfComObject, u32, u32, *mut MftOutputDataBuffer, *mut u32) -> i32
            ) = vslot(mft, 25);
            let rel: FnRelease = vslot(mft, 2);

            let mut in_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
            let sg: FnSetGuid = vslot(in_mt, 24);
            let su64: FnSetU64 = vslot(in_mt, 22);
            assert_eq!(sg(in_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sg(in_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_VP90), S_OK);
            assert_eq!(su64(in_mt, &MF_MT_FRAME_SIZE, (64u64 << 32) | 64u64), S_OK);
            assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);
            rel(in_mt);

            let expected_subtypes = [
                MF_VIDEO_FORMAT_NV12,
                MF_VIDEO_FORMAT_I420,
                MF_VIDEO_FORMAT_RGB32,
                MF_VIDEO_FORMAT_ARGB32,
                MF_VIDEO_FORMAT_P010,
            ];
            for (idx, exp_sub) in expected_subtypes.iter().enumerate() {
                let mut mt = ptr::null_mut();
                assert_eq!(avail_out(mft, 0, idx as u32, &mut mt), S_OK);
                let gg: FnGetGuid = vslot(mt, 10);
                let mut sub = ZERO_GUID;
                assert_eq!(gg(mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
                assert_eq!(sub, *exp_sub, "output type index {idx}");
                if idx == 4 {
                    assert_eq!(set_out(mft, 0, mt, 0), S_OK);
                }
                rel(mt);
            }
            let mut extra = ptr::null_mut();
            assert_eq!(avail_out(mft, 0, 5, &mut extra), MF_E_NO_MORE_TYPES);

            let (_, _, pkts) = parse_ivf_packets(&decode_hex(VP9_10_IP_IVF_HEX));
            let mut mft_frames = Vec::new();
            let drain = |out: &mut Vec<Vec<u8>>| loop {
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
                out.push(read_sample_bytes(odb.p_sample));
                rel(odb.p_sample);
            };
            for (si, pkt) in pkts.iter().enumerate() {
                let smp = make_sample_with_bytes(&plat, pkt, (si as i64) * 333_333);
                assert_eq!(proc_in(mft, 0, smp, 0), S_OK);
                rel(smp);
                drain(&mut mft_frames);
            }
            assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_DRAIN, 0), S_OK);
            drain(&mut mft_frames);
            assert_eq!(mft_frames.len(), VP9_10_IP_HASHES.len());
            for (i, (raw, &exp_h)) in mft_frames.iter().zip(VP9_10_IP_HASHES.iter()).enumerate() {
                assert_eq!(
                    fnv1a64(&p010_to_yuv420p10le(raw, 64, 64)),
                    exp_h,
                    "vp9 10bit MFT P010 f{i}"
                );
            }
            rel(mft);
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn h264_high10_mft_and_source_reader_p010_nv12_round_trip() {
        fn decode_hex(s: &str) -> Vec<u8> {
            let b = s.as_bytes();
            let mut out = Vec::with_capacity(b.len() / 2);
            for chunk in b.chunks_exact(2) {
                let hi = (chunk[0] as char).to_digit(16).expect("hex") as u8;
                let lo = (chunk[1] as char).to_digit(16).expect("hex") as u8;
                out.push((hi << 4) | lo);
            }
            out
        }
        fn fnv1a64(data: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in data {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }
        let p010_to_yuv420p10le = |p010: &[u8], w: usize, h: usize| -> Vec<u8> {
            let y_cnt = w * h;
            let uv_cnt = w.div_ceil(2) * h.div_ceil(2);
            assert_eq!(p010.len(), (y_cnt + uv_cnt * 2) * 2);
            let mut out = Vec::with_capacity(p010.len());
            for i in 0..y_cnt {
                let word = u16::from_le_bytes([p010[i * 2], p010[i * 2 + 1]]);
                assert_eq!(word & 0x3F, 0, "P010 Y low 6 bits must be zero");
                out.extend_from_slice(&(word >> 6).to_le_bytes());
            }
            let uv_off = y_cnt * 2;
            let mut v_plane = Vec::with_capacity(uv_cnt * 2);
            for i in 0..uv_cnt {
                let uw = u16::from_le_bytes([p010[uv_off + i * 4], p010[uv_off + i * 4 + 1]]);
                let vw = u16::from_le_bytes([p010[uv_off + i * 4 + 2], p010[uv_off + i * 4 + 3]]);
                assert_eq!(uw & 0x3F, 0, "P010 U low 6 bits must be zero");
                assert_eq!(vw & 0x3F, 0, "P010 V low 6 bits must be zero");
                out.extend_from_slice(&(uw >> 6).to_le_bytes());
                v_plane.extend_from_slice(&(vw >> 6).to_le_bytes());
            }
            out.extend_from_slice(&v_plane);
            out
        };

        const H10_IPB_32_MP4_HEX: &str = concat!(
            "000000206674797069736f6d0000020069736f6d69736f32617663316d703431000003616d6f",
            "6f760000006c6d766864000000000000000000000000000003e8000000780001000001000000",
            "0000000000000000000100000000000000000000000000000001000000000000000000000000",
            "000040000000000000000000000000000000000000000000000000000000000000020000028c",
            "7472616b0000005c746b68640000000300000000000000000000000100000000000000780000",
            "0000000000000000000000000000000100000000000000000000000000000001000000000000",
            "000000000000000040000000002000000020000000000024656474730000001c656c73740000",
            "000000000001000000780001770000010000000002046d646961000000206d64686400000000",
            "000000000000000000124f800003a97e55c400000000002d68646c7200000000000000007669",
            "6465000000000000000000000000566964656f48616e646c657200000001af6d696e66000000",
            "14766d68640000000100000000000000000000002464696e660000001c647265660000000000",
            "0000010000000c75726c20000000010000016f7374626c000000bf7374736400000000000000",
            "01000000af617663310000000000000001000000000000000000000000000000000020002000",
            "4800000048000000000000000100000000000000000000000000000000000000000000000000",
            "000000000000000018ffff0000003561766343016e000affe10018676e000aa6cd9496c04400",
            "0003000400000300f03c48965801000668eae0532c8bfdfafa00000000107061737000000001",
            "0000000100000014627472740000000000012c7800012c780000003873747473000000000000",
            "00050000000100009c400000000100009c3f0000000100009c400000000100009c3f00000002",
            "00009c4000000014737473730000000000000001000000010000001c73747363000000000000",
            "00010000000100000006000000010000002c7374737a00000000000000000000000600000487",
            "0000007500000078000000a1000000a0000000ce000000147374636f00000000000000010000",
            "03910000006175647461000000596d657461000000000000002168646c720000000000000000",
            "6d6469726170706c0000000000000000000000002c696c737400000024a9746f6f0000001c64",
            "61746100000001000000004c61766636322e332e31303000000008667265650000078b6d6461",
            "7400000018676e000aa6cd9496c044000003000400000300f03c4896580000000668eae0532c",
            "8b0000027f0605ffff7bdc45e9bde6d948b7962cd820d923eeef78323634202d20636f726520",
            "3136352072333232332030343830636230202d20482e3236342f4d5045472d34204156432063",
            "6f646563202d20436f70796c65667420323030332d32303235202d20687474703a2f2f777777",
            "2e766964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a20636162",
            "61633d31207265663d32206465626c6f636b3d313a313a3020616e616c7973653d3078333a30",
            "78313133206d653d686578207375626d653d37207073793d31207073795f72643d312e30303a",
            "302e3030206d697865645f7265663d31206d655f72616e67653d3136206368726f6d615f6d65",
            "3d31207472656c6c69733d31203878386463743d312063716d3d3020646561647a6f6e653d32",
            "312c313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d3220",
            "746872656164733d31206c6f6f6b61686561645f746872656164733d3120736c696365645f74",
            "6872656164733d30206e723d3020646563696d6174653d3120696e7465726c616365643d3020",
            "626c757261795f636f6d7061743d3020636f6e73747261696e65645f696e7472613d30206266",
            "72616d65733d3220625f707972616d69643d3220625f61646170743d3120625f626961733d30",
            "206469726563743d3120776569676874623d31206f70656e5f676f703d302077656967687470",
            "3d32206b6579696e743d323530206b6579696e745f6d696e3d3235207363656e656375743d34",
            "3020696e7472615f726566726573683d302072633d637170206d62747265653d302071703d31",
            "382069705f726174696f3d312e34302070625f726174696f3d312e33302061713d3000800000",
            "01da65888400ebf8e183526c93d3cdecc43fe8d956e07f55c48a1767cc9484ea2717fd3d221d",
            "595d63bef5106ad167d21c97bf57f0504f5c9f383dc70249d40ab46dc175052750f03aeeffd2",
            "3e5b09ff3298ef67735a3eb2d8e1e7f1760a66a610b73cfe08b30c6c29593b0309af3943cfd0",
            "e479d0a1e7afcd9aefa9f72c9ddb433513bf436e3fa9c43de31d6a66b91bd8eec07b3347adef",
            "325b4f940758a9029d7578e49d33c7c6a7f5d07fe5d16626e06c5d83dc2193735662a1499b1f",
            "6732d4dfa8cd26e4068193e3f7e2f024387b84b89b162ce339560804e9942924a98ed23a8d2f",
            "9fe265995a6a68f6e704965831da1f9f6b1ca2c3b3febd8f6d1e0c2189ef50979b7c937b92a3",
            "04f68706fae904a158d1215ed9a14475fffa391b4f182a830200df280a473eb7cef50819abac",
            "64e3f0ec9073a73ba8a2c0695558b912545794ab420b6ab9f8e24b9c5821b6619bb9f022333c",
            "4be11cd2b9e751120c18fb9429503ca6d7756dbef5b834da400e8eb42b2c82840634baf2d4cd",
            "463e807268d6008ecf86bfa7e551bef0fba53831b29cb5b77e411486daa4d9d4bea750e84a6e",
            "15b22553efa547ac16dfa9c0c84120cec1dd79919064d942f4858b5ac22cdea8424fec1fa2d5",
            "7fe5547cbea10a636ef7d821dbadea8e6ee3383900000071419a226c759b12305064dd47ffd0",
            "b7932c97374e81975d31f0aa066b088028c019700d3e8ba61ef659ab39bf16b424b42ddc4c0d",
            "c35485e41271d49093a402230dd78b4dadf042e2889b6a7d5fdff2e03ce1a03d360371509f06",
            "1fde521af5f691a89ce4e37caac7d1164761282699f18000000074019e4179257ffefc45d702",
            "938f839fd5c66cffff3f97ff8149cabcd27b8ccacbec7a4913f313ea8ac686d5dfff2eb3e044",
            "1e87fb8fb8c5dd865654a7eeddec1cf394ec5f23cd06212ee7c147e2df8972b292ff1f02ca5c",
            "9c434fb3c55ce84ad877b57219e0aaf29fc1b4d7fffdf94e0bcd3017350000009d419a44183a",
            "ffc65de4695e5dbfb8be5e95d291f8149d0c740bd596413323f9069fffe7f167f02991f0e69d",
            "945d6e90f0d8002aa05d8f06f7abc6ecd20ffe2909a12a6e4855e0df88b081a3a77075d1d368",
            "3768501174f125141a7955ce78388e6c8f1d7dec91c9d525f6cf10291ae990bebdcb4a834b5b",
            "78b93217a82e5a845ed045b1cdbb3fbd6fffb0d6a335613b3767d708e78e3ae941f4421e9c20",
            "0000009c019e634495bd8feb435d1fe15ce4ffa17eb219e651cfe222e56f8bf898f89738d36f",
            "839e4cd9fffe7ec3fc0a605399a505fb4ec698964b07848524aa88a2499976b371ea82a7d31b",
            "d5e053f097adc66240a92afe0fce38e9e916f0d00dd0751bc8fd0474e35a9e03f1cae490ab3f",
            "8e10bd1cf3f18714902c6ba30e48dcb8baa34d566371f57c71783348d6aaa619301fe9f01e0e",
            "13e1137781ba8d2d000000ca419a655f843274403aff9d9acbe3cc87ca6f629fbcc3a6a9c9e8",
            "34ffff3f8b7f814c8e3934ecf06b7487874881537fec7bf289a1d505ad42090fab32ad2dca69",
            "fe62d112dee4f0eb0f690d05f482cfb3873cd1813d72b023ea975371027d71d80835eaccca6f",
            "c10291e33b40eac6c28539f5a141e8ffc73748b131d11732a2782e472bba3c21fed7ef14880a",
            "79b6d550ed9af0a94c61628276bf31bb40050bebb1f7bab5a9c2a11912d3132a8625f467c389",
            "bd8dda7ed915ee0666c1f63049c5c52a4e96d11a9acb8389",
        );
        const H10_IPB_HASHES: &[u64] = &[
            0xfb5f_eb55_fa03_5bf0,
            0x454f_0c85_fb9c_3334,
            0x9bd1_2a4c_cfc5_1119,
            0x5c6c_dc19_a1cb_7ae3,
            0xac81_8d8c_4a41_b244,
            0x7516_7706_7254_fcad,
        ];

        let plat = MfPlatformState::new();
        let h10_mp4 = decode_hex(H10_IPB_32_MP4_HEX);

        // 1. MFTEnumEx discovers CLSID_AL_H264_DECODER_MFT for P010 output, and
        // 2. Direct CLSID_AL_H264_DECODER_MFT P010 test: indices 0..=3 unchanged, index 4 == P010.
        unsafe {
            let h264_in = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_H264,
            };
            let p010_out = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_P010,
            };
            let mut acts = ptr::null_mut();
            let mut cnt = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &h264_in,
                    &p010_out,
                    &mut acts,
                    &mut cnt,
                ),
                S_OK
            );
            assert!(cnt >= 1);
            let mut mft: *mut MfComObject = ptr::null_mut();
            for &act in std::slice::from_raw_parts(acts, cnt as usize) {
                let get_guid: FnGetGuid = vslot(act, 10);
                let mut clsid = ZERO_GUID;
                if get_guid(act, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut clsid) == S_OK
                    && clsid == CLSID_AL_H264_DECODER_MFT
                    && mft.is_null()
                {
                    let act_fn: FnActActivate = vslot(act, 33);
                    let mut mft_raw: *mut c_void = ptr::null_mut();
                    assert_eq!(act_fn(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
                    mft = mft_raw.cast();
                }
                let rel_act: FnRelease = vslot(act, 2);
                rel_act(act);
            }
            mf_task_mem_free(acts.cast());
            assert!(
                !mft.is_null(),
                "H.264 decoder MFT must advertise P010 output"
            );

            let avail_out: abi_fn!(fn(*mut MfComObject, u32, u32, *mut *mut MfComObject) -> i32) =
                vslot(mft, 14);
            let set_in: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 15);
            let set_out: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 16);
            let proc_msg: abi_fn!(fn(*mut MfComObject, u32, usize) -> i32) = vslot(mft, 23);
            let proc_in: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 24);
            let proc_out: abi_fn!(
                fn(*mut MfComObject, u32, u32, *mut MftOutputDataBuffer, *mut u32) -> i32
            ) = vslot(mft, 25);
            let rel: FnRelease = vslot(mft, 2);

            let mut in_mt = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
            let sg: FnSetGuid = vslot(in_mt, 24);
            let su64: FnSetU64 = vslot(in_mt, 22);
            let sblob: FnSetBlob = vslot(in_mt, 26);
            assert_eq!(sg(in_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sg(in_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_H264), S_OK);
            assert_eq!(su64(in_mt, &MF_MT_FRAME_SIZE, (32u64 << 32) | 32), S_OK);
            assert_eq!(su64(in_mt, &MF_MT_FRAME_RATE, (30u64 << 32) | 1), S_OK);
            assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);
            rel(in_mt);

            let expected_subtypes = [
                MF_VIDEO_FORMAT_NV12,
                MF_VIDEO_FORMAT_I420,
                MF_VIDEO_FORMAT_RGB32,
                MF_VIDEO_FORMAT_ARGB32,
                MF_VIDEO_FORMAT_P010,
            ];
            for (idx, exp_sub) in expected_subtypes.iter().enumerate() {
                let mut avail = ptr::null_mut();
                assert_eq!(avail_out(mft, 0, idx as u32, &mut avail), S_OK);
                let gg: FnGetGuid = vslot(avail, 10);
                let mut got = ZERO_GUID;
                assert_eq!(gg(avail, &MF_MT_SUBTYPE, &mut got), S_OK);
                assert_eq!(got, *exp_sub, "H.264 output type index {idx}");
                rel(avail);
            }
            let mut extra = ptr::null_mut();
            assert_eq!(avail_out(mft, 0, 5, &mut extra), MF_E_NO_MORE_TYPES);

            // Feed samples from H10 MP4 through the H.264 decoder MFT (with avcC).
            let parsed = crate::mfplat_demux::parse_mp4(&h10_mp4).unwrap();
            let v_stream = &parsed.streams[0];
            let avcc = crate::mfplat_h264::extract_mp4_avcc_configs(&h10_mp4)[0]
                .clone()
                .expect("avcC");
            let mut in_mt2 = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt2), S_OK);
            assert_eq!(sg(in_mt2, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sg(in_mt2, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_H264), S_OK);
            assert_eq!(su64(in_mt2, &MF_MT_FRAME_SIZE, (32u64 << 32) | 32), S_OK);
            assert_eq!(su64(in_mt2, &MF_MT_FRAME_RATE, (30u64 << 32) | 1), S_OK);
            assert_eq!(
                sblob(in_mt2, &MF_MT_USER_DATA, avcc.as_ptr(), avcc.len() as u32),
                S_OK
            );
            assert_eq!(set_in(mft, 0, in_mt2, 0), S_OK);
            rel(in_mt2);

            let mut out_mt = ptr::null_mut();
            assert_eq!(avail_out(mft, 0, 4, &mut out_mt), S_OK);
            assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);
            rel(out_mt);

            let mut mft_frames: Vec<Vec<u8>> = Vec::new();
            let drain = |frames: &mut Vec<Vec<u8>>| loop {
                let mut ob = MftOutputDataBuffer {
                    dw_stream_id: 0,
                    p_sample: ptr::null_mut(),
                    dw_status: 0,
                    p_events: ptr::null_mut(),
                };
                let mut status = 0u32;
                let hr = proc_out(mft, 0, 1, &mut ob, &mut status);
                if hr == MF_E_TRANSFORM_NEED_MORE_INPUT {
                    break;
                }
                assert_eq!(hr, S_OK);
                let mut buf = ptr::null_mut();
                let get_b: abi_fn!(fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32) =
                    vslot(ob.p_sample, 40);
                assert_eq!(get_b(ob.p_sample, 0, &mut buf), S_OK);
                frames.push((*buf).as_media_buffer().unwrap().read_bytes());
                rel(buf);
                rel(ob.p_sample);
            };
            for s in v_stream.samples() {
                let mut smp = ptr::null_mut();
                let mut mb = ptr::null_mut();
                assert_eq!(plat.create_sample(&mut smp), S_OK);
                assert_eq!(plat.create_memory_buffer(s.size as u32, &mut mb), S_OK);
                assert_eq!(
                    (*mb)
                        .as_media_buffer()
                        .unwrap()
                        .write_bytes(&h10_mp4[s.offset..s.offset + s.size]),
                    S_OK
                );
                let add_b: abi_fn!(fn(*mut MfComObject, *mut MfComObject) -> i32) = vslot(smp, 42);
                assert_eq!(add_b(smp, mb), S_OK);
                rel(mb);
                assert_eq!(proc_in(mft, 0, smp, 0), S_OK);
                rel(smp);
                drain(&mut mft_frames);
            }
            assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_DRAIN, 0), S_OK);
            drain(&mut mft_frames);
            assert_eq!(mft_frames.len(), H10_IPB_HASHES.len());
            for (i, (raw, &exp_h)) in mft_frames.iter().zip(H10_IPB_HASHES.iter()).enumerate() {
                assert_eq!(
                    fnv1a64(&p010_to_yuv420p10le(raw, 32, 32)),
                    exp_h,
                    "h264 high10 MFT P010 f{i}"
                );
            }
            rel(mft);
        }

        // 3. IMFSourceReader P010 and NV12 round-trip on High10 MP4.
        unsafe {
            let mut sr = ptr::null_mut();
            assert_eq!(
                plat.create_source_reader_from_bytes(h10_mp4.clone(), &mut sr),
                S_OK
            );
            let rel: FnRelease = vslot(sr, 2);
            let set_cur_mt: abi_fn!(fn(*mut MfComObject, u32, *mut u32, *mut MfComObject) -> i32) =
                vslot(sr, 7);
            let read_smp: abi_fn!(
                fn(
                    *mut MfComObject,
                    u32,
                    u32,
                    *mut u32,
                    *mut u32,
                    *mut i64,
                    *mut *mut MfComObject,
                ) -> i32
            ) = vslot(sr, 9);
            let mut req = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut req), S_OK);
            let sg: FnSetGuid = vslot(req, 24);
            assert_eq!(sg(req, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sg(req, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_P010), S_OK);
            assert_eq!(
                set_cur_mt(
                    sr,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    ptr::null_mut(),
                    req
                ),
                S_OK
            );
            rel(req);

            let mut frames = Vec::new();
            loop {
                let (mut act, mut fl, mut ts) = (0u32, 0u32, 0i64);
                let mut smp = ptr::null_mut();
                assert_eq!(
                    read_smp(
                        sr,
                        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                        0,
                        &mut act,
                        &mut fl,
                        &mut ts,
                        &mut smp
                    ),
                    S_OK
                );
                if (fl & MF_SOURCE_READERF_ENDOFSTREAM) != 0 {
                    assert!(smp.is_null());
                    break;
                }
                let mut buf = ptr::null_mut();
                let get_b: abi_fn!(fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32) =
                    vslot(smp, 40);
                assert_eq!(get_b(smp, 0, &mut buf), S_OK);
                frames.push((*buf).as_media_buffer().unwrap().read_bytes());
                rel(buf);
                rel(smp);
            }
            assert_eq!(frames.len(), H10_IPB_HASHES.len());
            for (i, (raw, &exp_h)) in frames.iter().zip(H10_IPB_HASHES.iter()).enumerate() {
                assert_eq!(
                    fnv1a64(&p010_to_yuv420p10le(raw, 32, 32)),
                    exp_h,
                    "h264 high10 SR P010 f{i}"
                );
            }
            rel(sr);

            // Also verify NV12 rounded 8-bit output matches the P010 frames.
            let mut sr_nv12 = ptr::null_mut();
            assert_eq!(
                plat.create_source_reader_from_bytes(h10_mp4, &mut sr_nv12),
                S_OK
            );
            let rel_n: FnRelease = vslot(sr_nv12, 2);
            let set_cur_n: abi_fn!(fn(*mut MfComObject, u32, *mut u32, *mut MfComObject) -> i32) =
                vslot(sr_nv12, 7);
            let read_n: abi_fn!(
                fn(
                    *mut MfComObject,
                    u32,
                    u32,
                    *mut u32,
                    *mut u32,
                    *mut i64,
                    *mut *mut MfComObject,
                ) -> i32
            ) = vslot(sr_nv12, 9);
            let mut req_n = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut req_n), S_OK);
            let sg_n: FnSetGuid = vslot(req_n, 24);
            assert_eq!(sg_n(req_n, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(sg_n(req_n, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_NV12), S_OK);
            assert_eq!(
                set_cur_n(
                    sr_nv12,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    ptr::null_mut(),
                    req_n
                ),
                S_OK
            );
            rel_n(req_n);
            let mut nv12_count = 0usize;
            loop {
                let (mut act, mut fl, mut ts) = (0u32, 0u32, 0i64);
                let mut smp = ptr::null_mut();
                assert_eq!(
                    read_n(
                        sr_nv12,
                        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                        0,
                        &mut act,
                        &mut fl,
                        &mut ts,
                        &mut smp
                    ),
                    S_OK
                );
                if (fl & MF_SOURCE_READERF_ENDOFSTREAM) != 0 {
                    assert!(smp.is_null());
                    break;
                }
                let mut buf = ptr::null_mut();
                let get_b: abi_fn!(fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32) =
                    vslot(smp, 40);
                assert_eq!(get_b(smp, 0, &mut buf), S_OK);
                let nv12 = (*buf).as_media_buffer().unwrap().read_bytes();
                let expected_nv12: Vec<u8> = frames[nv12_count]
                    .chunks_exact(2)
                    .map(|c| (((u16::from_le_bytes([c[0], c[1]]) >> 6) + 2) >> 2).min(255) as u8)
                    .collect();
                assert_eq!(nv12, expected_nv12, "h264 high10 SR NV12 f{nv12_count}");
                nv12_count += 1;
                rel_n(buf);
                rel_n(smp);
            }
            assert_eq!(nv12_count, H10_IPB_HASHES.len());
            rel_n(sr_nv12);
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn video_processor_mft_formats_stream_change_flush_and_drain() {
        let plat = Arc::new(MfPlatformState::new());
        let in_filter = MftRegisterTypeInfo {
            guid_major_type: MF_MEDIA_TYPE_VIDEO,
            guid_subtype: MF_VIDEO_FORMAT_P010,
        };
        let out_filter = MftRegisterTypeInfo {
            guid_major_type: MF_MEDIA_TYPE_VIDEO,
            guid_subtype: MF_VIDEO_FORMAT_RGBA16F,
        };
        let mut acts = ptr::null_mut();
        let mut count = 0u32;
        unsafe {
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_PROCESSOR,
                    MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT,
                    &in_filter,
                    &out_filter,
                    &mut acts,
                    &mut count,
                ),
                S_OK
            );
            assert_eq!(count, 1);

            let act = *acts;
            let activate: abi_fn!(fn(*mut MfComObject, *const Guid, *mut *mut MfComObject) -> i32) =
                vslot(act, 33);
            let rel: FnRelease = vslot(act, 2);
            let mut mft = ptr::null_mut();
            assert_eq!(activate(act, &IID_IMF_TRANSFORM, &mut mft), S_OK);
            rel(act);
            mf_task_mem_free(acts.cast());

            let avail_out: abi_fn!(fn(*mut MfComObject, u32, u32, *mut *mut MfComObject) -> i32) =
                vslot(mft, 14);
            let set_in: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 15);
            let set_out: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 16);
            let in_status: abi_fn!(fn(*mut MfComObject, u32, *mut u32) -> i32) = vslot(mft, 19);
            let proc_msg: abi_fn!(fn(*mut MfComObject, u32, usize) -> i32) = vslot(mft, 23);
            let proc_in: abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32) =
                vslot(mft, 24);
            let proc_out: abi_fn!(
                fn(*mut MfComObject, u32, u32, *mut MftOutputDataBuffer, *mut u32) -> i32
            ) = vslot(mft, 25);

            // Configure 2x2 P010 BT.2020 full-range input -> RGBA16F output.
            let make_vmt = |sub: Guid, w: u32, h: u32, range: u32, mat: u32| -> *mut MfComObject {
                let mut mt = ptr::null_mut();
                assert_eq!(plat.create_media_type(&mut mt), S_OK);
                let sg: FnSetGuid = vslot(mt, 24);
                let su32: FnSetU32 = vslot(mt, 21);
                let su64: FnSetU64 = vslot(mt, 22);
                assert_eq!(sg(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
                assert_eq!(sg(mt, &MF_MT_SUBTYPE, &sub), S_OK);
                assert_eq!(
                    su64(mt, &MF_MT_FRAME_SIZE, (u64::from(w) << 32) | u64::from(h)),
                    S_OK
                );
                assert_eq!(
                    su32(mt, &crate::mfplat_h264::MF_MT_VIDEO_NOMINAL_RANGE, range),
                    S_OK
                );
                assert_eq!(su32(mt, &crate::mfplat_h264::MF_MT_YUV_MATRIX, mat), S_OK);
                mt
            };
            let in_mt = make_vmt(
                MF_VIDEO_FORMAT_P010,
                2,
                2,
                crate::mfplat_h264::MF_NOMINAL_RANGE_NORMAL,
                crate::mfplat_h264::MF_VIDEO_TRANSFER_MATRIX_BT2020_10,
            );
            let out_mt = make_vmt(
                MF_VIDEO_FORMAT_RGBA16F,
                2,
                2,
                crate::mfplat_h264::MF_NOMINAL_RANGE_NORMAL,
                crate::mfplat_h264::MF_VIDEO_TRANSFER_MATRIX_BT2020_10,
            );
            assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);
            assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);
            rel(in_mt);
            rel(out_mt);

            // Empty ProcessOutput returns MF_E_TRANSFORM_NEED_MORE_INPUT.
            let mut odb = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            let mut status = 0u32;
            assert_eq!(
                proc_out(mft, 0, 1, &mut odb, &mut status),
                MF_E_TRANSFORM_NEED_MORE_INPUT
            );

            // Pure white 2x2 P010 full-range (Y=1023<<6, U=512<<6, V=512<<6).
            let mut p010_white = Vec::with_capacity(12);
            for _ in 0..4 {
                p010_white.extend_from_slice(&(1023u16 << 6).to_le_bytes());
            }
            p010_white.extend_from_slice(&(512u16 << 6).to_le_bytes());
            p010_white.extend_from_slice(&(512u16 << 6).to_le_bytes());
            let smp = make_sample_with_bytes(&plat, &p010_white, 100);
            assert_eq!(proc_in(mft, 0, smp, 0), S_OK);
            assert_eq!(proc_out(mft, 0, 1, &mut odb, &mut status), S_OK);
            let out_bytes = read_sample_bytes(odb.p_sample);
            assert_eq!(out_bytes.len(), 2 * 2 * 8);
            for px in out_bytes.chunks_exact(8) {
                for ch in px.chunks_exact(2) {
                    let f = crate::mfplat_com::mfplat_video_color::f16_bits_to_f32(
                        u16::from_le_bytes([ch[0], ch[1]]),
                    );
                    assert!((f - 1.0).abs() < 1e-3, "expected 1.0, got {f}");
                }
            }
            rel(odb.p_sample);
            odb.p_sample = ptr::null_mut();
            rel(smp);

            // Dynamic resolution change on sample triggers MF_E_TRANSFORM_STREAM_CHANGE.
            let mut p010_4x2 = Vec::with_capacity(24);
            for _ in 0..8 {
                p010_4x2.extend_from_slice(&(0u16).to_le_bytes()); // black Y=0
            }
            for _ in 0..2 {
                p010_4x2.extend_from_slice(&(512u16 << 6).to_le_bytes());
                p010_4x2.extend_from_slice(&(512u16 << 6).to_le_bytes());
            }
            let smp_chg = make_sample_with_bytes(&plat, &p010_4x2, 200);
            let su64_s: FnSetU64 = vslot(smp_chg, 22);
            assert_eq!(
                su64_s(smp_chg, &MF_MT_FRAME_SIZE, (4u64 << 32) | 2u64),
                S_OK
            );
            assert_eq!(proc_in(mft, 0, smp_chg, 0), S_OK);
            assert_eq!(
                proc_out(mft, 0, 1, &mut odb, &mut status),
                MF_E_TRANSFORM_STREAM_CHANGE
            );
            assert_eq!(odb.dw_status, MFT_OUTPUT_DATA_BUFFER_FORMAT_CHANGE);

            // Renegotiate output type to 4x2 (index 3 == RGBA16F).
            let mut new_out_mt = ptr::null_mut();
            assert_eq!(avail_out(mft, 0, 3, &mut new_out_mt), S_OK);
            let gu64: abi_fn!(fn(*mut MfComObject, *const Guid, *mut u64) -> i32) =
                vslot(new_out_mt, 8);
            let mut new_sz = 0u64;
            assert_eq!(gu64(new_out_mt, &MF_MT_FRAME_SIZE, &mut new_sz), S_OK);
            assert_eq!(new_sz, (4u64 << 32) | 2u64);
            assert_eq!(set_out(mft, 0, new_out_mt, 0), S_OK);
            rel(new_out_mt);

            // Queued sample now succeeds at new 4x2 resolution.
            odb.dw_status = 0;
            assert_eq!(proc_out(mft, 0, 1, &mut odb, &mut status), S_OK);
            let out_4x2 = read_sample_bytes(odb.p_sample);
            assert_eq!(out_4x2.len(), 4 * 2 * 8);
            rel(odb.p_sample);
            odb.p_sample = ptr::null_mut();
            rel(smp_chg);

            // FLUSH clears queued sample without clearing configured media types.
            let smp_ok = make_sample_with_bytes(&plat, &p010_4x2, 300);
            assert_eq!(proc_in(mft, 0, smp_ok, 0), S_OK);
            let mut flags = 99u32;
            assert_eq!(in_status(mft, 0, &mut flags), S_OK);
            assert_eq!(flags, 0);
            assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_FLUSH, 0), S_OK);
            assert_eq!(in_status(mft, 0, &mut flags), S_OK);
            assert_eq!(flags, MFT_INPUT_STATUS_ACCEPT_DATA);
            assert_eq!(
                proc_out(mft, 0, 1, &mut odb, &mut status),
                MF_E_TRANSFORM_NEED_MORE_INPUT
            );

            // DRAIN rejects new input until drained back to MF_E_TRANSFORM_NEED_MORE_INPUT.
            assert_eq!(proc_in(mft, 0, smp_ok, 0), S_OK);
            assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_DRAIN, 0), S_OK);
            assert_eq!(in_status(mft, 0, &mut flags), S_OK);
            assert_eq!(flags, 0);
            assert_eq!(proc_in(mft, 0, smp_ok, 0), MF_E_NOTACCEPTING);
            assert_eq!(proc_out(mft, 0, 1, &mut odb, &mut status), S_OK);
            rel(odb.p_sample);
            odb.p_sample = ptr::null_mut();
            assert_eq!(
                proc_out(mft, 0, 1, &mut odb, &mut status),
                MF_E_TRANSFORM_NEED_MORE_INPUT
            );
            assert_eq!(in_status(mft, 0, &mut flags), S_OK);
            assert_eq!(flags, MFT_INPUT_STATUS_ACCEPT_DATA);
            assert_eq!(proc_in(mft, 0, smp_ok, 0), S_OK);

            // Verify bottom-up IMF2DBuffer input through VideoProcessorMft (YUY2 -> RGBA8).
            let yuy2_in = make_vmt(
                MF_VIDEO_FORMAT_YUY2,
                2,
                2,
                crate::mfplat_h264::MF_NOMINAL_RANGE_NORMAL,
                crate::mfplat_h264::MF_VIDEO_TRANSFER_MATRIX_BT709,
            );
            let abgr_out = make_vmt(
                MF_VIDEO_FORMAT_ABGR32,
                2,
                2,
                crate::mfplat_h264::MF_NOMINAL_RANGE_NORMAL,
                crate::mfplat_h264::MF_VIDEO_TRANSFER_MATRIX_BT709,
            );
            assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_FLUSH, 0), S_OK);
            assert_eq!(set_in(mft, 0, yuy2_in, 0), S_OK);
            assert_eq!(set_out(mft, 0, abgr_out, 0), S_OK);
            rel(yuy2_in);
            rel(abgr_out);

            // Row 0 (top): white [255], Row 1 (bottom): black [0].
            // Stored bottom-up in IMF2DBuffer with pitch=-8 (4 bytes active + 4 bytes pad).
            let yuy2_top_down: [u8; 16] = [
                255, 128, 255, 128, 0, 0, 0, 0, // row 0: white
                0, 128, 0, 128, 0, 0, 0, 0, // row 1: black
            ];
            let backing = Arc::new(MfMediaBufferState::new(16, 16).unwrap());
            let dxgi = Arc::new(crate::mfplat_com::MfDxgiBufferState::new(
                None, 0, true, 2, 2, 8, backing,
            ));
            assert_eq!(dxgi.write_contiguous_bytes(&yuy2_top_down), S_OK);
            let buf_obj = alloc_mf_com(MfComPayload::Buffer2D(dxgi), Some(plat.tracker_arc()));
            let smp_2d = alloc_mf_com(
                MfComPayload::Sample(Arc::new(MfSampleState::new())),
                Some(plat.tracker_arc()),
            );
            let add_buf: abi_fn!(fn(*mut MfComObject, *mut MfComObject) -> i32) = vslot(smp_2d, 42);
            assert_eq!(add_buf(smp_2d, buf_obj), S_OK);
            rel(buf_obj);
            assert_eq!(proc_in(mft, 0, smp_2d, 0), S_OK);
            assert_eq!(proc_out(mft, 0, 1, &mut odb, &mut status), S_OK);
            let got_rgba = read_sample_bytes(odb.p_sample);
            assert_eq!(got_rgba.len(), 2 * 2 * 4);
            assert_eq!(&got_rgba[0..4], &[255, 255, 255, 255]); // top row = white
            assert_eq!(&got_rgba[8..12], &[0, 0, 0, 255]); // bottom row = black
            rel(odb.p_sample);
            rel(smp_2d);
            rel(smp_ok);
            rel(mft);
        }
        assert_eq!(plat.active_object_count(), 0);
    }
}
