//! Pure-Rust, sandboxed Windows Media Foundation (`mfplat.dll` / `mfreadwrite.dll`)
//! COM interface implementation (`IUnknown`, `IMFAttributes`, `IMFMediaType`,
//! `IMFMediaBuffer`, `IMFSample`, `IMFByteStream`, `IMFSourceReader`) plus
//! lifecycle/factory exports and real uncompressed RIFF/WAVE PCM parsing.
//!
//! Written strictly from public Microsoft Media Foundation COM ABI specifications
//! (`mfobjects.h`, `mfapi.h`, `mfreadwrite.h`, `mferror.h`) using Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/windows/win32/medfound/microsoft-media-foundation-sdk

use crate::d3d12_com::{
    Guid, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, IID_IUNKNOWN,
    S_OK,
};
use crate::vfs::VfsRouter;
use crate::win64_os_ext::default_os_ext;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::ThreadId;

#[path = "mfplat_opus.rs"]
pub(crate) mod mfplat_opus;

const MF_COM_MAGIC: u64 = 0x414C_4D46_434F_4D01;
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ZERO_GUID: Guid = Guid::new(0, 0, 0, [0; 8]);

/// Maximum memory buffer size allowed for a single `IMFMediaBuffer` allocation (64 MiB).
pub const MF_MAX_BUFFER_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of attribute entries allowed per `IMFAttributes` store.
pub const MF_MAX_ATTRIBUTES_PER_STORE: usize = 4096;
/// Maximum UTF-16 code units allowed for a single `MF_ATTRIBUTE_STRING` value.
pub const MF_MAX_STRING_UNITS: usize = 65_536;
/// Maximum byte length allowed for a single `MF_ATTRIBUTE_BLOB` value (16 MiB).
pub const MF_MAX_BLOB_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of `IMFMediaBuffer` attachments allowed per `IMFSample`.
pub const MF_MAX_BUFFERS_PER_SAMPLE: usize = 1024;

// ---- HRESULT / Media Foundation Error Constants (`winerror.h` / `mferror.h`) ----

/// COM boolean false / non-equal success return (`S_FALSE`).
pub const S_FALSE: i32 = 1;
/// Catastrophic failure / empty sample buffer conversion error (`E_UNEXPECTED`).
pub const E_UNEXPECTED: i32 = 0x8000_FFFFu32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)` (`0x8007007A`).
pub const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;

/// Buffer is too small to hold the requested data (`0xC00D36B1`).
pub const MF_E_BUFFERTOOSMALL: i32 = 0xC00D_36B1u32 as i32;
/// Request is invalid in the object's current state (`0xC00D36B2`).
pub const MF_E_INVALIDREQUEST: i32 = 0xC00D_36B2u32 as i32;
/// Stream index is invalid (`0xC00D36B3`).
pub const MF_E_INVALIDSTREAMNUMBER: i32 = 0xC00D_36B3u32 as i32;
/// Media type is invalid (`0xC00D36B4`).
pub const MF_E_INVALIDMEDIATYPE: i32 = 0xC00D_36B4u32 as i32;
/// Object has not been initialized (`0xC00D36B6`).
pub const MF_E_NOT_INITIALIZED: i32 = 0xC00D_36B6u32 as i32;
/// Media type representation GUID is unsupported (`0xC00D36B7`).
pub const MF_E_UNSUPPORTED_REPRESENTATION: i32 = 0xC00D_36B7u32 as i32;
/// No more media types are available (`0xC00D36B9`).
pub const MF_E_NO_MORE_TYPES: i32 = 0xC00D_36B9u32 as i32;
/// Service GUID is unsupported (`0xC00D36BA`).
pub const MF_E_UNSUPPORTED_SERVICE: i32 = 0xC00D_36BAu32 as i32;
/// Attribute or media type mismatch (`0xC00D36BD`).
pub const MF_E_INVALIDTYPE: i32 = 0xC00D_36BDu32 as i32;
/// Index out of valid bounds (`0xC00D36BF`).
pub const MF_E_INVALIDINDEX: i32 = 0xC00D_36BFu32 as i32;
/// Source byte stream or container format is unsupported (`0xC00D36C4`).
pub const MF_E_UNSUPPORTED_BYTESTREAM_TYPE: i32 = 0xC00D_36C4u32 as i32;
/// Sample has no presentation timestamp assigned (`0xC00D36C8`).
pub const MF_E_NO_SAMPLE_TIMESTAMP: i32 = 0xC00D_36C8u32 as i32;
/// Sample has no duration assigned (`0xC00D36C9`).
pub const MF_E_NO_SAMPLE_DURATION: i32 = 0xC00D_36C9u32 as i32;
/// Requested item was not found (`0xC00D36D5`).
pub const MF_E_NOT_FOUND: i32 = 0xC00D_36D5u32 as i32;
/// Incompatible `MFStartup` version constant (`0xC00D36E3`).
pub const MF_E_BAD_STARTUP_VERSION: i32 = 0xC00D_36E3u32 as i32;
/// Requested attribute key was not found (`0xC00D36E6`).
pub const MF_E_ATTRIBUTENOTFOUND: i32 = 0xC00D_36E6u32 as i32;
/// Time format GUID is unsupported (`0xC00D36E8`).
pub const MF_E_UNSUPPORTED_TIME_FORMAT: i32 = 0xC00D_36E8u32 as i32;
/// End of stream reached (`0xC00D3E84`).
pub const MF_E_END_OF_STREAM: i32 = 0xC00D_3E84u32 as i32;
/// Object has already been shut down (`0xC00D3E85`).
pub const MF_E_SHUTDOWN: i32 = 0xC00D_3E85u32 as i32;
/// Suitable decoder/transform codec was not found (`0xC00D5212`).
pub const MF_E_TOPO_CODEC_NOT_FOUND: i32 = 0xC00D_5212u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)` (`0x80070002`).
pub const HRESULT_FILE_NOT_FOUND: i32 = 0x8007_0002u32 as i32;

// ---- `IMFSourceReader` Stream Index & Flag Constants (`mfreadwrite.h`) ----

pub const MF_SOURCE_READER_ALL_STREAMS: u32 = 0xFFFF_FFFE;
pub const MF_SOURCE_READER_ANY_STREAM: u32 = 0xFFFF_FFFE;
pub const MF_SOURCE_READER_FIRST_AUDIO_STREAM: u32 = 0xFFFF_FFFD;
pub const MF_SOURCE_READER_FIRST_VIDEO_STREAM: u32 = 0xFFFF_FFFC;
pub const MF_SOURCE_READER_CURRENT_TYPE_INDEX: u32 = 0xFFFF_FFFF;

pub const MF_SOURCE_READER_CONTROLF_DRAIN: u32 = 0x0000_0001;

pub const MF_SOURCE_READERF_ERROR: u32 = 0x0000_0001;
pub const MF_SOURCE_READERF_ENDOFSTREAM: u32 = 0x0000_0002;
pub const MF_SOURCE_READERF_NEWSTREAM: u32 = 0x0000_0004;
pub const MF_SOURCE_READERF_NATIVEMEDIATYPECHANGED: u32 = 0x0000_0010;
pub const MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED: u32 = 0x0000_0020;
pub const MF_SOURCE_READERF_STREAMTICK: u32 = 0x0000_0100;
pub const MF_SOURCE_READERF_ALLEFFECTSREMOVED: u32 = 0x0000_0200;

/// `IMFByteStream` capability flag: readable stream.
pub const MFBYTESTREAM_IS_READABLE: u32 = 0x0000_0001;
/// `IMFByteStream` capability flag: writable stream.
pub const MFBYTESTREAM_IS_WRITABLE: u32 = 0x0000_0002;
/// `IMFByteStream` capability flag: seekable stream.
pub const MFBYTESTREAM_IS_SEEKABLE: u32 = 0x0000_0004;

// ---- Media Foundation Version & Startup Flags (`mfapi.h`) ----

pub const MF_SDK_VERSION: u32 = 0x0002;
pub const MF_API_VERSION: u32 = 0x0070;
pub const MF_VERSION: u32 = (MF_SDK_VERSION << 16) | MF_API_VERSION;
pub const MF_VISTA_VERSION: u32 = 0x0001_0070;

pub const MFSTARTUP_FULL: u32 = 0x0;
pub const MFSTARTUP_NOSOCKET: u32 = 0x1;
pub const MFSTARTUP_LITE: u32 = MFSTARTUP_NOSOCKET;

// ---- `PROPVARIANT` (`VARENUM`) & `MF_ATTRIBUTE_TYPE` Constants ----

pub const VT_EMPTY: u16 = 0;
pub const VT_R8: u16 = 5;
pub const VT_UNKNOWN: u16 = 13;
pub const VT_UI1: u16 = 17;
pub const VT_UI4: u16 = 19;
pub const VT_I8: u16 = 20;
pub const VT_UI8: u16 = 21;
pub const VT_LPWSTR: u16 = 31;
pub const VT_CLSID: u16 = 72;
pub const VT_VECTOR: u16 = 0x1000;
pub const VT_VECTOR_UI1: u16 = VT_VECTOR | VT_UI1;

/// `MF_ATTRIBUTE_TYPE::MF_ATTRIBUTE_UINT32` (`VT_UI4`).
pub const MF_ATTRIBUTE_UINT32: u32 = VT_UI4 as u32;
/// `MF_ATTRIBUTE_TYPE::MF_ATTRIBUTE_UINT64` (`VT_UI8`).
pub const MF_ATTRIBUTE_UINT64: u32 = VT_UI8 as u32;
/// `MF_ATTRIBUTE_TYPE::MF_ATTRIBUTE_DOUBLE` (`VT_R8`).
pub const MF_ATTRIBUTE_DOUBLE: u32 = VT_R8 as u32;
/// `MF_ATTRIBUTE_TYPE::MF_ATTRIBUTE_GUID` (`VT_CLSID`).
pub const MF_ATTRIBUTE_GUID: u32 = VT_CLSID as u32;
/// `MF_ATTRIBUTE_TYPE::MF_ATTRIBUTE_STRING` (`VT_LPWSTR`).
pub const MF_ATTRIBUTE_STRING: u32 = VT_LPWSTR as u32;
/// `MF_ATTRIBUTE_TYPE::MF_ATTRIBUTE_BLOB` (`VT_VECTOR | VT_UI1`).
pub const MF_ATTRIBUTE_BLOB: u32 = VT_VECTOR_UI1 as u32;
/// `MF_ATTRIBUTE_TYPE::MF_ATTRIBUTE_IUNKNOWN` (`VT_UNKNOWN`).
pub const MF_ATTRIBUTE_IUNKNOWN: u32 = VT_UNKNOWN as u32;

/// `MF_ATTRIBUTES_MATCH_TYPE::MF_ATTRIBUTES_MATCH_OUR_ITEMS`.
pub const MF_ATTRIBUTES_MATCH_OUR_ITEMS: u32 = 0;
/// `MF_ATTRIBUTES_MATCH_TYPE::MF_ATTRIBUTES_MATCH_THEIR_ITEMS`.
pub const MF_ATTRIBUTES_MATCH_THEIR_ITEMS: u32 = 1;
/// `MF_ATTRIBUTES_MATCH_TYPE::MF_ATTRIBUTES_MATCH_ALL_ITEMS`.
pub const MF_ATTRIBUTES_MATCH_ALL_ITEMS: u32 = 2;
/// `MF_ATTRIBUTES_MATCH_TYPE::MF_ATTRIBUTES_MATCH_INTERSECTION`.
pub const MF_ATTRIBUTES_MATCH_INTERSECTION: u32 = 3;
/// `MF_ATTRIBUTES_MATCH_TYPE::MF_ATTRIBUTES_MATCH_SMALLER`.
pub const MF_ATTRIBUTES_MATCH_SMALLER: u32 = 4;

/// `IMFMediaType::IsEqual` flag: major types match.
pub const MF_MEDIATYPE_EQUAL_MAJOR_TYPES: u32 = 0x0000_0001;
/// `IMFMediaType::IsEqual` flag: subtypes match (or neither has a subtype).
pub const MF_MEDIATYPE_EQUAL_FORMAT_TYPES: u32 = 0x0000_0002;
/// `IMFMediaType::IsEqual` flag: subset format attributes match.
pub const MF_MEDIATYPE_EQUAL_FORMAT_DATA: u32 = 0x0000_0004;
/// `IMFMediaType::IsEqual` flag: user data attributes match (or neither has user data).
pub const MF_MEDIATYPE_EQUAL_FORMAT_USER_DATA: u32 = 0x0000_0008;

// ---- COM Interface Identifiers (IIDs) ----

/// `IMFAttributes` (`2cd2d921-c447-44a7-a13c-4adabfc247e3`).
pub const IID_IMF_ATTRIBUTES: Guid = Guid::new(
    0x2cd2_d921,
    0xc447,
    0x44a7,
    [0xa1, 0x3c, 0x4a, 0xda, 0xbf, 0xc2, 0x47, 0xe3],
);

/// `IMFMediaType` (`44ae0fa8-ea31-4109-8d2e-4cae4997c555`).
pub const IID_IMF_MEDIA_TYPE: Guid = Guid::new(
    0x44ae_0fa8,
    0xea31,
    0x4109,
    [0x8d, 0x2e, 0x4c, 0xae, 0x49, 0x97, 0xc5, 0x55],
);

/// `IMFMediaBuffer` (`045fa593-8799-42b8-bc8d-8968c6453507`).
pub const IID_IMF_MEDIA_BUFFER: Guid = Guid::new(
    0x045f_a593,
    0x8799,
    0x42b8,
    [0xbc, 0x8d, 0x89, 0x68, 0xc6, 0x45, 0x35, 0x07],
);

/// `IMFSample` (`c40a00f2-b93a-4d80-ae8c-5a1c634f58e4`).
pub const IID_IMF_SAMPLE: Guid = Guid::new(
    0xc40a_00f2,
    0xb93a,
    0x4d80,
    [0xae, 0x8c, 0x5a, 0x1c, 0x63, 0x4f, 0x58, 0xe4],
);

/// `IMFSourceReader` (`70ae66f2-c809-4e4f-8915-bdcb406b7993`).
pub const IID_IMF_SOURCE_READER: Guid = Guid::new(
    0x70ae_66f2,
    0xc809,
    0x4e4f,
    [0x89, 0x15, 0xbd, 0xcb, 0x40, 0x6b, 0x79, 0x93],
);

/// `IMFByteStream` (`ad4c1b00-4bf7-422f-9175-756693d9130d`).
pub const IID_IMF_BYTE_STREAM: Guid = Guid::new(
    0xad4c_1b00,
    0x4bf7,
    0x422f,
    [0x91, 0x75, 0x75, 0x66, 0x93, 0xd9, 0x13, 0x0d],
);

// ---- Standard Media Foundation Attribute & Format GUIDs (`mfapi.h`) ----

/// `MF_MT_MAJOR_TYPE` (`48eba18e-f8c9-4687-bf11-0a74c9f96a8f`).
pub const MF_MT_MAJOR_TYPE: Guid = Guid::new(
    0x48eb_a18e,
    0xf8c9,
    0x4687,
    [0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f],
);

/// `MF_MT_SUBTYPE` (`f7e34c9a-42e8-4714-b74b-cb29d72c35e5`).
pub const MF_MT_SUBTYPE: Guid = Guid::new(
    0xf7e3_4c9a,
    0x42e8,
    0x4714,
    [0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5],
);

/// `MF_MT_ALL_SAMPLES_INDEPENDENT` (`c9173739-5e56-461c-b713-46fb995cb95f`).
pub const MF_MT_ALL_SAMPLES_INDEPENDENT: Guid = Guid::new(
    0xc917_3739,
    0x5e56,
    0x461c,
    [0xb7, 0x13, 0x46, 0xfb, 0x99, 0x5c, 0xb9, 0x5f],
);

/// `MF_MT_FIXED_SIZE_SAMPLES` (`b8ebefaf-b718-4e04-b0a9-116775e3321b`).
pub const MF_MT_FIXED_SIZE_SAMPLES: Guid = Guid::new(
    0xb8eb_efaf,
    0xb718,
    0x4e04,
    [0xb0, 0xa9, 0x11, 0x67, 0x75, 0xe3, 0x32, 0x1b],
);

/// `MF_MT_COMPRESSED` (`3afd0cee-18f2-4ba5-a110-8bea502e1f92`).
pub const MF_MT_COMPRESSED: Guid = Guid::new(
    0x3afd_0cee,
    0x18f2,
    0x4ba5,
    [0xa1, 0x10, 0x8b, 0xea, 0x50, 0x2e, 0x1f, 0x92],
);

/// `MF_MT_SAMPLE_SIZE` (`dad3ab78-1990-408b-bce2-eba673dacc10`).
pub const MF_MT_SAMPLE_SIZE: Guid = Guid::new(
    0xdad3_ab78,
    0x1990,
    0x408b,
    [0xbc, 0xe2, 0xeb, 0xa6, 0x73, 0xda, 0xcc, 0x10],
);

/// `MF_MT_USER_DATA` (`b6bc765f-4c3b-40a4-bd51-2535b66fe09d`).
pub const MF_MT_USER_DATA: Guid = Guid::new(
    0xb6bc_765f,
    0x4c3b,
    0x40a4,
    [0xbd, 0x51, 0x25, 0x35, 0xb6, 0x6f, 0xe0, 0x9d],
);

/// `MF_MT_FRAME_RATE_RANGE_MIN` (`d2e7558c-dc1f-403f-9a72-d28bb1eb3b5e`).
pub const MF_MT_FRAME_RATE_RANGE_MIN: Guid = Guid::new(
    0xd2e7_558c,
    0xdc1f,
    0x403f,
    [0x9a, 0x72, 0xd2, 0x8b, 0xb1, 0xeb, 0x3b, 0x5e],
);

/// `MF_MT_FRAME_RATE_RANGE_MAX` (`e3371d41-b4cf-4a05-bd4e-20b88bb2c4d6`).
pub const MF_MT_FRAME_RATE_RANGE_MAX: Guid = Guid::new(
    0xe337_1d41,
    0xb4cf,
    0x4a05,
    [0xbd, 0x4e, 0x20, 0xb8, 0x8b, 0xb2, 0xc4, 0xd6],
);

/// `MF_MT_FRAME_SIZE` (`1652c33d-d6b2-4012-b834-72030849a37d`).
pub const MF_MT_FRAME_SIZE: Guid = Guid::new(
    0x1652_c33d,
    0xd6b2,
    0x4012,
    [0xb8, 0x34, 0x72, 0x03, 0x08, 0x49, 0xa3, 0x7d],
);

/// `MF_MT_FRAME_RATE` (`c459a2e8-3d2c-4e44-b132-fee5156c7bb0`).
pub const MF_MT_FRAME_RATE: Guid = Guid::new(
    0xc459_a2e8,
    0x3d2c,
    0x4e44,
    [0xb1, 0x32, 0xfe, 0xe5, 0x15, 0x6c, 0x7b, 0xb0],
);

/// `MF_MT_AUDIO_NUM_CHANNELS` (`37e48bf5-645e-4c5b-89de-ada9e29b696a`).
pub const MF_MT_AUDIO_NUM_CHANNELS: Guid = Guid::new(
    0x37e4_8bf5,
    0x645e,
    0x4c5b,
    [0x89, 0xde, 0xad, 0xa9, 0xe2, 0x9b, 0x69, 0x6a],
);

/// `MF_MT_AUDIO_SAMPLES_PER_SECOND` (`5faeeae7-0290-4c31-9e8a-c534f68d9dba`).
pub const MF_MT_AUDIO_SAMPLES_PER_SECOND: Guid = Guid::new(
    0x5fae_eae7,
    0x0290,
    0x4c31,
    [0x9e, 0x8a, 0xc5, 0x34, 0xf6, 0x8d, 0x9d, 0xba],
);

/// `MF_MT_AUDIO_BITS_PER_SAMPLE` (`f2deb57f-40fa-4764-aa33-ed4f2d1ff669`).
pub const MF_MT_AUDIO_BITS_PER_SAMPLE: Guid = Guid::new(
    0xf2de_b57f,
    0x40fa,
    0x4764,
    [0xaa, 0x33, 0xed, 0x4f, 0x2d, 0x1f, 0xf6, 0x69],
);

/// `MFMediaType_Default` (`81a412e6-8103-4b06-857f-1862781024ac`).
pub const MF_MEDIA_TYPE_DEFAULT: Guid = Guid::new(
    0x81a4_12e6,
    0x8103,
    0x4b06,
    [0x85, 0x7f, 0x18, 0x62, 0x78, 0x10, 0x24, 0xac],
);

/// `MFMediaType_Audio` (`73647561-0000-0010-8000-00aa00389b71`).
pub const MF_MEDIA_TYPE_AUDIO: Guid = Guid::new(
    0x7364_7561,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFMediaType_Video` (`73646976-0000-0010-8000-00aa00389b71`).
pub const MF_MEDIA_TYPE_VIDEO: Guid = Guid::new(
    0x7364_6976,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_NV12` (`3231564e-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_NV12: Guid = Guid::new(
    0x3231_564e,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_P010` (`30313050-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_P010: Guid = Guid::new(
    0x3031_3050,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_RGB32` (`00000016-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_RGB32: Guid = Guid::new(
    0x0000_0016,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFAudioFormat_PCM` (`00000001-0000-0010-8000-00aa00389b71`).
pub const MF_AUDIO_FORMAT_PCM: Guid = Guid::new(
    0x0000_0001,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFAudioFormat_Float` (`00000003-0000-0010-8000-00aa00389b71`).
pub const MF_AUDIO_FORMAT_FLOAT: Guid = Guid::new(
    0x0000_0003,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFAudioFormat_AAC` (`00001610-0000-0010-8000-00aa00389b71`).
pub const MF_AUDIO_FORMAT_AAC: Guid = Guid::new(
    0x0000_1610,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_H264` (`34363248-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_H264: Guid = Guid::new(
    0x3436_3248,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_HEVC` (`43564548-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_HEVC: Guid = Guid::new(
    0x4356_4548,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_I420` (`30323449-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_I420: Guid = Guid::new(
    0x3032_3449,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_VP90` (`30395056-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_VP90: Guid = Guid::new(
    0x3039_5056,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_AV01` (`31305641-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_AV01: Guid = Guid::new(
    0x3130_5641,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MF_MT_DEFAULT_STRIDE` (`644b4e48-1e02-4516-b0eb-c01ca9d49ac6`).
pub const MF_MT_DEFAULT_STRIDE: Guid = Guid::new(
    0x644b_4e48,
    0x1e02,
    0x4516,
    [0xb0, 0xeb, 0xc0, 0x1c, 0xa9, 0xd4, 0x9a, 0xc6],
);

/// `MF_MT_INTERLACE_MODE` (`e2724bb8-e676-4806-b4b2-a8d6efb44ccd`).
pub const MF_MT_INTERLACE_MODE: Guid = Guid::new(
    0xe272_4bb8,
    0xe676,
    0x4806,
    [0xb4, 0xb2, 0xa8, 0xd6, 0xef, 0xb4, 0x4c, 0xcd],
);

/// `MF_MT_PIXEL_ASPECT_RATIO` (`c6376a1e-8d0a-4027-be45-6d9a0a0d39b6` -> `c6376a1e-8d0a-4027-be45-6d9a0ad39bb6`).
pub const MF_MT_PIXEL_ASPECT_RATIO: Guid = Guid::new(
    0xc637_6a1e,
    0x8d0a,
    0x4027,
    [0xbe, 0x45, 0x6d, 0x9a, 0x0a, 0xd3, 0x9b, 0xb6],
);

/// `MFSampleExtension_CleanPoint` (`9cdf01d8-a0f0-43ba-b077-eaa06cbd728a`).
pub const MF_SAMPLE_EXTENSION_CLEAN_POINT: Guid = Guid::new(
    0x9cdf_01d8,
    0xa0f0,
    0x43ba,
    [0xb0, 0x77, 0xea, 0xa0, 0x6c, 0xbd, 0x72, 0x8a],
);

/// `MF_MT_AUDIO_BLOCK_ALIGNMENT` (`322de230-9eeb-43bd-ab7a-ff412251541d`).
pub const MF_MT_AUDIO_BLOCK_ALIGNMENT: Guid = Guid::new(
    0x322d_e230,
    0x9eeb,
    0x43bd,
    [0xab, 0x7a, 0xff, 0x41, 0x22, 0x51, 0x54, 0x1d],
);

/// `MF_MT_AUDIO_AVG_BYTES_PER_SECOND` (`1aab75c8-cfef-451c-ab95-ac034b8e1731`).
pub const MF_MT_AUDIO_AVG_BYTES_PER_SECOND: Guid = Guid::new(
    0x1aab_75c8,
    0xcfef,
    0x451c,
    [0xab, 0x95, 0xac, 0x03, 0x4b, 0x8e, 0x17, 0x31],
);

/// `MF_MT_AUDIO_CHANNEL_MASK` (`55fb5765-644a-4caf-8479-938983bb1588`).
pub const MF_MT_AUDIO_CHANNEL_MASK: Guid = Guid::new(
    0x55fb_5765,
    0x644a,
    0x4caf,
    [0x84, 0x79, 0x93, 0x89, 0x83, 0xbb, 0x15, 0x88],
);

/// `MF_PD_DURATION` (`6c990d33-bb8e-477a-8598-0d5d96fcd88a`).
pub const MF_PD_DURATION: Guid = Guid::new(
    0x6c99_0d33,
    0xbb8e,
    0x477a,
    [0x85, 0x98, 0x0d, 0x5d, 0x96, 0xfc, 0xd8, 0x8a],
);

/// `AM_MEDIA_TYPE_REPRESENTATION` (`e2e42ad2-132c-491e-a268-3c7c2dca181f`).
pub const AM_MEDIA_TYPE_REPRESENTATION: Guid = Guid::new(
    0xe2e4_2ad2,
    0x132c,
    0x491e,
    [0xa2, 0x68, 0x3c, 0x7c, 0x2d, 0xca, 0x18, 0x1f],
);

/// `FORMAT_MFVideoFormat` (`aed4ab2d-7326-43cb-9464-c879cab9c43d`).
pub const FORMAT_MF_VIDEO_FORMAT: Guid = Guid::new(
    0xaed4_ab2d,
    0x7326,
    0x43cb,
    [0x94, 0x64, 0xc8, 0x79, 0xca, 0xb9, 0xc4, 0x3d],
);

// ---- ABI Calling Convention Macro ----

macro_rules! mf_com_fn {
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

macro_rules! mf_pub_abi_fn {
    ($(#[$meta:meta])* $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- Win64 ABI Data Structures ----

/// Binary Win64 `PROPVARIANT` layout (`24` bytes, 8-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MfPropVariant {
    pub vt: u16,
    pub w_reserved1: u16,
    pub w_reserved2: u16,
    pub w_reserved3: u16,
    pub payload: [u64; 2],
}

const _: () = assert!(size_of::<MfPropVariant>() == 24);

impl MfPropVariant {
    /// Zeroed `VT_EMPTY` `PROPVARIANT`.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            vt: VT_EMPTY,
            w_reserved1: 0,
            w_reserved2: 0,
            w_reserved3: 0,
            payload: [0, 0],
        }
    }

    /// Constructs a `VT_UI4` (`UINT32`) `PROPVARIANT`.
    #[must_use]
    pub const fn from_u32(val: u32) -> Self {
        Self {
            vt: VT_UI4,
            w_reserved1: 0,
            w_reserved2: 0,
            w_reserved3: 0,
            payload: [val as u64, 0],
        }
    }

    /// Constructs a `VT_I8` (`INT64`) `PROPVARIANT`.
    #[must_use]
    pub const fn from_i64(val: i64) -> Self {
        Self {
            vt: VT_I8,
            w_reserved1: 0,
            w_reserved2: 0,
            w_reserved3: 0,
            payload: [val as u64, 0],
        }
    }

    /// Constructs a `VT_UI8` (`UINT64`) `PROPVARIANT`.
    #[must_use]
    pub const fn from_u64(val: u64) -> Self {
        Self {
            vt: VT_UI8,
            w_reserved1: 0,
            w_reserved2: 0,
            w_reserved3: 0,
            payload: [val, 0],
        }
    }

    /// Constructs a `VT_R8` (`double`) `PROPVARIANT`.
    #[must_use]
    pub fn from_f64(val: f64) -> Self {
        Self {
            vt: VT_R8,
            w_reserved1: 0,
            w_reserved2: 0,
            w_reserved3: 0,
            payload: [val.to_bits(), 0],
        }
    }

    fn set_word_bytes(&mut self, word_idx: usize, bytes: [u8; 8]) {
        self.payload[word_idx] = u64::from_ne_bytes(bytes);
    }

    fn set_ptr(&mut self, word_idx: usize, ptr_val: usize) {
        self.payload[word_idx] = ptr_val as u64;
    }

    fn ptr_at(&self, word_idx: usize) -> usize {
        self.payload[word_idx] as usize
    }

    fn low_u32_at_payload0(&self) -> u32 {
        let bytes = self.payload[0].to_ne_bytes();
        u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }
}

/// Binary DirectShow `AM_MEDIA_TYPE` layout (`88` bytes on 64-bit) for `GetRepresentation`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MfAmMediaType {
    pub majortype: Guid,
    pub subtype: Guid,
    pub b_fixed_size_samples: i32,
    pub b_temporal_compression: i32,
    pub l_sample_size: u32,
    pub formattype: Guid,
    pub p_unk: *mut c_void,
    pub cb_format: u32,
    pub pb_format: *mut u8,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<MfAmMediaType>() == 88);

// ---- Safe Pointer & CoTaskMem Helpers ----

#[inline]
pub(crate) fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
pub(crate) fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

pub(crate) unsafe fn init_out_ptr<T>(out: *mut *mut T) -> Result<(), i32> {
    if !is_valid_guest_mut_ptr(out) {
        return Err(E_POINTER);
    }
    // SAFETY: Caller verified `out` is a writable non-null guest pointer.
    unsafe { ptr::write_unaligned(out, ptr::null_mut()) };
    Ok(())
}

pub(crate) unsafe fn read_guid_arg(ptr: *const Guid) -> Result<Guid, i32> {
    if !is_valid_guest_ptr(ptr) {
        return Err(E_INVALIDARG);
    }
    // SAFETY: Caller verified `ptr` is readable for 16 bytes.
    Ok(unsafe { ptr::read_unaligned(ptr) })
}

pub(crate) unsafe fn read_wstr_bounded(ptr: *const u16, max_units: usize) -> Result<Vec<u16>, i32> {
    if !is_valid_guest_ptr(ptr) {
        return Err(E_INVALIDARG);
    }
    let mut units = Vec::new();
    for i in 0..=max_units {
        // SAFETY: Caller provides a NUL-terminated UTF-16LE buffer.
        let unit = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if unit == 0 {
            return Ok(units);
        }
        if units.len() >= max_units {
            return Err(E_OUTOFMEMORY);
        }
        units.push(unit);
    }
    Err(E_OUTOFMEMORY)
}

pub(crate) fn co_task_alloc(byte_len: usize) -> *mut c_void {
    default_os_ext().com.task_mem_alloc(byte_len, None)
}

/// Frees a block previously allocated via `CoTaskMem` (e.g. `GetAllocatedString`,
/// `GetAllocatedBlob`, or `GetRepresentation`).
///
/// # Safety
/// `ptr` must be null or a pointer returned from `CoTaskMem` / `GetAllocated*`.
pub unsafe fn mf_task_mem_free(ptr: *mut c_void) {
    default_os_ext().com.task_mem_free(ptr, None);
}

fn co_task_alloc_wstr(units: &[u16]) -> Result<*mut u16, i32> {
    let Some(byte_len) = units.len().checked_add(1).and_then(|n| n.checked_mul(2)) else {
        return Err(E_OUTOFMEMORY);
    };
    let raw = co_task_alloc(byte_len).cast::<u16>();
    if raw.is_null() {
        return Err(E_OUTOFMEMORY);
    }
    if !units.is_empty() {
        // SAFETY: `raw` is freshly allocated with `(units.len() + 1) * 2` bytes.
        unsafe { ptr::copy_nonoverlapping(units.as_ptr(), raw, units.len()) };
    }
    // SAFETY: Trailing NUL fits inside `(units.len() + 1) * 2` bytes.
    unsafe { ptr::write_unaligned(raw.add(units.len()), 0) };
    Ok(raw)
}

fn co_task_alloc_bytes(bytes: &[u8]) -> Result<*mut u8, i32> {
    let raw = co_task_alloc(bytes.len()).cast::<u8>();
    if raw.is_null() {
        return Err(E_OUTOFMEMORY);
    }
    if !bytes.is_empty() {
        // SAFETY: `raw` is freshly allocated with `bytes.len()` bytes.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), raw, bytes.len()) };
    }
    Ok(raw)
}

fn co_task_alloc_guid(guid: Guid) -> Result<*mut Guid, i32> {
    let raw = co_task_alloc(size_of::<Guid>()).cast::<Guid>();
    if raw.is_null() {
        return Err(E_OUTOFMEMORY);
    }
    // SAFETY: `raw` is freshly allocated with 16 bytes.
    unsafe { ptr::write_unaligned(raw, guid) };
    Ok(raw)
}

/// Clears a `MfPropVariant`, freeing tracked `CoTaskMem` payloads (`VT_LPWSTR`,
/// `VT_CLSID`, `VT_VECTOR | VT_UI1`) and releasing `VT_UNKNOWN` COM references.
///
/// # Safety
/// If non-null, `pvar` must point to a valid 24-byte writable `MfPropVariant`.
pub unsafe fn mf_prop_variant_clear(pvar: *mut MfPropVariant) -> i32 {
    if pvar.is_null() {
        return S_OK;
    }
    if !is_valid_guest_mut_ptr(pvar) {
        return E_INVALIDARG;
    }
    // SAFETY: Caller verified `pvar` is a readable/writable 24-byte `MfPropVariant`.
    let pv = unsafe { ptr::read_unaligned(pvar) };
    match pv.vt {
        VT_LPWSTR | VT_CLSID => {
            let addr = pv.ptr_at(0);
            if addr >= MIN_VALID_GUEST_PTR {
                // SAFETY: Allocated via `CoTaskMem` when written by `GetItem`.
                unsafe { mf_task_mem_free(addr as *mut c_void) };
            }
        }
        VT_VECTOR_UI1 => {
            let addr = pv.ptr_at(1);
            if addr >= MIN_VALID_GUEST_PTR {
                // SAFETY: Allocated via `CoTaskMem` when written by `GetItem`.
                unsafe { mf_task_mem_free(addr as *mut c_void) };
            }
        }
        VT_UNKNOWN => {
            let addr = pv.ptr_at(0);
            if addr >= MIN_VALID_GUEST_PTR {
                // SAFETY: `punkVal` was AddRef'd when stored into `MfPropVariant`.
                unsafe { com_release_raw(addr as *mut c_void) };
            }
        }
        _ => {}
    }
    // SAFETY: Caller verified `pvar` is writable for 24 bytes.
    unsafe { ptr::write_unaligned(pvar, MfPropVariant::empty()) };
    S_OK
}

// ---- Generic COM `IUnknown` Dispatch Helpers ----

#[cfg(target_arch = "x86_64")]
type ComQiFn = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type ComQiFn = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;

#[cfg(target_arch = "x86_64")]
type ComRefFn = unsafe extern "win64" fn(*mut c_void) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type ComRefFn = unsafe extern "system" fn(*mut c_void) -> u32;

pub(crate) unsafe fn com_vtable_slot(raw: *mut c_void, index: usize) -> Option<*const c_void> {
    if !is_valid_guest_mut_ptr(raw) {
        return None;
    }
    // SAFETY: Valid COM objects store `lpVtbl` at offset 0.
    let vtbl = unsafe { *raw.cast::<*const *const c_void>() };
    if !is_valid_guest_ptr(vtbl) {
        return None;
    }
    // SAFETY: `IUnknown` guarantees slots 0..=2 exist on valid COM vtables.
    Some(unsafe { *vtbl.add(index) })
}

pub(crate) unsafe fn com_add_ref_raw(raw: *mut c_void) -> u32 {
    let Some(slot) = (unsafe { com_vtable_slot(raw, 1) }) else {
        return 0;
    };
    // SAFETY: Vtable slot 1 is `IUnknown::AddRef`.
    let func: ComRefFn = unsafe { std::mem::transmute(slot) };
    unsafe { func(raw) }
}

pub(crate) unsafe fn com_release_raw(raw: *mut c_void) -> u32 {
    let Some(slot) = (unsafe { com_vtable_slot(raw, 2) }) else {
        return 0;
    };
    // SAFETY: Vtable slot 2 is `IUnknown::Release`.
    let func: ComRefFn = unsafe { std::mem::transmute(slot) };
    unsafe { func(raw) }
}

pub(crate) unsafe fn com_query_interface_raw(
    raw: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    let Some(slot) = (unsafe { com_vtable_slot(raw, 0) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Vtable slot 0 is `IUnknown::QueryInterface`.
    let func: ComQiFn = unsafe { std::mem::transmute(slot) };
    unsafe { func(raw, riid, ppv) }
}

#[derive(Debug)]
pub(crate) struct ComUnknownRef {
    raw: NonNull<c_void>,
}

// SAFETY: Media Foundation COM references stored in attributes/samples use MTA-safe
// atomic `AddRef`/`Release` refcounting.
unsafe impl Send for ComUnknownRef {}
// SAFETY: Shared read access only reads the pointer address or invokes atomic `IUnknown`.
unsafe impl Sync for ComUnknownRef {}

impl ComUnknownRef {
    pub(crate) unsafe fn from_borrowed(raw: *mut c_void) -> Result<Self, i32> {
        if !is_valid_guest_mut_ptr(raw) {
            return Err(E_INVALIDARG);
        }
        // SAFETY: Caller supplies a live COM pointer whose vtable slot 1 is `AddRef`.
        if unsafe { com_vtable_slot(raw, 1) }.is_none() {
            return Err(E_INVALIDARG);
        }
        let Some(nn) = NonNull::new(raw) else {
            return Err(E_INVALIDARG);
        };
        // SAFETY: `raw` has a valid COM vtable.
        unsafe { com_add_ref_raw(raw) };
        Ok(Self { raw: nn })
    }

    pub(crate) fn from_owned(raw: *mut c_void) -> Result<Self, i32> {
        NonNull::new(raw)
            .map(|raw| Self { raw })
            .ok_or(E_INVALIDARG)
    }

    pub(crate) fn as_ptr(&self) -> *mut c_void {
        self.raw.as_ptr()
    }

    pub(crate) fn query_interface(&self, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
        // SAFETY: `self.raw` holds an owned COM reference.
        unsafe { com_query_interface_raw(self.raw.as_ptr(), riid, ppv) }
    }

    fn query_canonical_unknown(&self) -> *mut c_void {
        let mut unk: *mut c_void = ptr::null_mut();
        let hr = self.query_interface(&IID_IUNKNOWN, &mut unk);
        if hr == S_OK && !unk.is_null() {
            // SAFETY: Immediately balance the refcount added by `QueryInterface`.
            unsafe { com_release_raw(unk) };
            unk
        } else {
            self.raw.as_ptr()
        }
    }
}

impl Clone for ComUnknownRef {
    fn clone(&self) -> Self {
        // SAFETY: `self.raw` is kept alive by `self`.
        unsafe { com_add_ref_raw(self.raw.as_ptr()) };
        Self { raw: self.raw }
    }
}

impl PartialEq for ComUnknownRef {
    fn eq(&self, other: &Self) -> bool {
        if self.raw == other.raw {
            return true;
        }
        self.query_canonical_unknown() == other.query_canonical_unknown()
    }
}

impl Drop for ComUnknownRef {
    fn drop(&mut self) {
        // SAFETY: Releases the COM reference owned by this `ComUnknownRef`.
        unsafe { com_release_raw(self.raw.as_ptr()) };
    }
}

// ---- Attribute Store (`IMFAttributes`) ----

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct GuidKey([u8; 16]);

impl From<Guid> for GuidKey {
    fn from(g: Guid) -> Self {
        let d1 = g.data1.to_be_bytes();
        let d2 = g.data2.to_be_bytes();
        let d3 = g.data3.to_be_bytes();
        Self([
            d1[0], d1[1], d1[2], d1[3], d2[0], d2[1], d3[0], d3[1], g.data4[0], g.data4[1],
            g.data4[2], g.data4[3], g.data4[4], g.data4[5], g.data4[6], g.data4[7],
        ])
    }
}

impl From<GuidKey> for Guid {
    fn from(k: GuidKey) -> Self {
        Self::new(
            u32::from_be_bytes([k.0[0], k.0[1], k.0[2], k.0[3]]),
            u16::from_be_bytes([k.0[4], k.0[5]]),
            u16::from_be_bytes([k.0[6], k.0[7]]),
            [
                k.0[8], k.0[9], k.0[10], k.0[11], k.0[12], k.0[13], k.0[14], k.0[15],
            ],
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
enum MfAttrValue {
    Uint32(u32),
    Uint64(u64),
    Double(f64),
    Guid(Guid),
    String(Vec<u16>),
    Blob(Vec<u8>),
    Unknown(Option<ComUnknownRef>),
}

impl MfAttrValue {
    const fn mf_attribute_type(&self) -> u32 {
        match self {
            Self::Uint32(_) => MF_ATTRIBUTE_UINT32,
            Self::Uint64(_) => MF_ATTRIBUTE_UINT64,
            Self::Double(_) => MF_ATTRIBUTE_DOUBLE,
            Self::Guid(_) => MF_ATTRIBUTE_GUID,
            Self::String(_) => MF_ATTRIBUTE_STRING,
            Self::Blob(_) => MF_ATTRIBUTE_BLOB,
            Self::Unknown(_) => MF_ATTRIBUTE_IUNKNOWN,
        }
    }

    unsafe fn from_prop_variant(pv: *const MfPropVariant) -> Result<Self, i32> {
        if !is_valid_guest_ptr(pv) {
            return Err(E_INVALIDARG);
        }
        // SAFETY: Caller verified `pv` points to a readable 24-byte `MfPropVariant`.
        let var = unsafe { ptr::read_unaligned(pv) };
        match var.vt {
            VT_UI4 => Ok(Self::Uint32(var.low_u32_at_payload0())),
            VT_UI8 => Ok(Self::Uint64(var.payload[0])),
            VT_R8 => Ok(Self::Double(f64::from_bits(var.payload[0]))),
            VT_CLSID => {
                let p = var.ptr_at(0) as *const Guid;
                // SAFETY: `read_guid_arg` checks null and minimum address bounds.
                Ok(Self::Guid(unsafe { read_guid_arg(p) }?))
            }
            VT_LPWSTR => {
                let p = var.ptr_at(0) as *const u16;
                // SAFETY: `read_wstr_bounded` checks null, min pointer, and length cap.
                Ok(Self::String(unsafe {
                    read_wstr_bounded(p, MF_MAX_STRING_UNITS)?
                }))
            }
            VT_VECTOR_UI1 => {
                let len = var.low_u32_at_payload0() as usize;
                if len > MF_MAX_BLOB_BYTES {
                    return Err(E_OUTOFMEMORY);
                }
                if len == 0 {
                    return Ok(Self::Blob(Vec::new()));
                }
                let p = var.ptr_at(1) as *const u8;
                if !is_valid_guest_ptr(p) {
                    return Err(E_INVALIDARG);
                }
                // SAFETY: Caller provided `len` readable bytes at `caub.pElems`.
                let slice = unsafe { std::slice::from_raw_parts(p, len) };
                Ok(Self::Blob(slice.to_vec()))
            }
            VT_UNKNOWN => {
                let p = var.ptr_at(0) as *mut c_void;
                if p.is_null() {
                    Ok(Self::Unknown(None))
                } else {
                    // SAFETY: `from_borrowed` validates COM vtable and calls `AddRef`.
                    Ok(Self::Unknown(Some(unsafe {
                        ComUnknownRef::from_borrowed(p)?
                    })))
                }
            }
            _ => Err(MF_E_INVALIDTYPE),
        }
    }

    fn write_prop_variant(&self, out: *mut MfPropVariant) -> Result<(), i32> {
        let mut pv = MfPropVariant::empty();
        match self {
            Self::Uint32(v) => pv = MfPropVariant::from_u32(*v),
            Self::Uint64(v) => pv = MfPropVariant::from_u64(*v),
            Self::Double(v) => pv = MfPropVariant::from_f64(*v),
            Self::Guid(g) => {
                let ptr_guid = co_task_alloc_guid(*g)?;
                pv.vt = VT_CLSID;
                pv.set_ptr(0, ptr_guid as usize);
            }
            Self::String(units) => {
                let ptr_str = co_task_alloc_wstr(units)?;
                pv.vt = VT_LPWSTR;
                pv.set_ptr(0, ptr_str as usize);
            }
            Self::Blob(bytes) => {
                pv.vt = VT_VECTOR_UI1;
                let len = u32::try_from(bytes.len()).map_err(|_| E_OUTOFMEMORY)?;
                let mut len_bytes = [0u8; 8];
                len_bytes[..4].copy_from_slice(&len.to_ne_bytes());
                pv.set_word_bytes(0, len_bytes);
                if !bytes.is_empty() {
                    let ptr_buf = co_task_alloc_bytes(bytes)?;
                    pv.set_ptr(1, ptr_buf as usize);
                }
            }
            Self::Unknown(opt_unk) => {
                pv.vt = VT_UNKNOWN;
                if let Some(unk) = opt_unk {
                    let cloned = unk.clone();
                    let raw = cloned.as_ptr();
                    std::mem::forget(cloned);
                    pv.set_ptr(0, raw as usize);
                }
            }
        }
        // SAFETY: Caller verified `out` is a writable 24-byte `MfPropVariant`.
        unsafe { ptr::write_unaligned(out, pv) };
        Ok(())
    }
}

#[derive(Debug, Default)]
struct StoreLockState {
    owner: Option<ThreadId>,
    depth: u32,
}

#[derive(Debug)]
struct StoreLock {
    state: Mutex<StoreLockState>,
    cv: Condvar,
}

impl Default for StoreLock {
    fn default() -> Self {
        Self {
            state: Mutex::new(StoreLockState::default()),
            cv: Condvar::new(),
        }
    }
}

impl StoreLock {
    fn lock_reentrant(&self) {
        let me = std::thread::current().id();
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while st.owner.is_some() && st.owner != Some(me) {
            st = self
                .cv
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        st.owner = Some(me);
        st.depth = st.depth.saturating_add(1);
    }

    fn unlock_reentrant(&self) -> i32 {
        let me = std::thread::current().id();
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.owner != Some(me) || st.depth == 0 {
            return MF_E_INVALIDREQUEST;
        }
        st.depth -= 1;
        if st.depth == 0 {
            st.owner = None;
            self.cv.notify_one();
        }
        S_OK
    }

    fn depth(&self) -> u32 {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .depth
    }

    fn enter(&self) -> StoreLockGuard<'_> {
        self.lock_reentrant();
        StoreLockGuard(self)
    }
}

struct StoreLockGuard<'a>(&'a StoreLock);

impl Drop for StoreLockGuard<'_> {
    fn drop(&mut self) {
        let _ = self.0.unlock_reentrant();
    }
}

/// Thread-safe, reentrantly lockable `IMFAttributes` backing store.
#[derive(Debug, Default)]
pub struct MfAttributesStore {
    lock: StoreLock,
    items: Mutex<BTreeMap<GuidKey, MfAttrValue>>,
}

impl MfAttributesStore {
    /// Creates an empty attribute store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current reentrant lock depth (`LockStore` / `UnlockStore`).
    #[must_use]
    pub fn lock_depth(&self) -> u32 {
        self.lock.depth()
    }

    /// Number of stored attributes.
    #[must_use]
    pub fn count(&self) -> usize {
        let _guard = self.lock.enter();
        self.items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Locks the store for exclusive access by the calling thread (`LockStore`).
    pub fn lock_store(&self) -> i32 {
        self.lock.lock_reentrant();
        S_OK
    }

    /// Releases one level of the calling thread's store lock (`UnlockStore`).
    pub fn unlock_store(&self) -> i32 {
        self.lock.unlock_reentrant()
    }

    fn set_value(&self, key: Guid, val: MfAttrValue) -> i32 {
        let prev = {
            let _guard = self.lock.enter();
            let mut map = self
                .items
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let gkey = GuidKey::from(key);
            if !map.contains_key(&gkey) && map.len() >= MF_MAX_ATTRIBUTES_PER_STORE {
                // Drop `val` outside the map lock.
                drop(map);
                drop(val);
                return E_OUTOFMEMORY;
            }
            map.insert(gkey, val)
        };
        drop(prev);
        S_OK
    }

    fn get_value_cloned(&self, key: Guid) -> Option<MfAttrValue> {
        let _guard = self.lock.enter();
        self.items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&GuidKey::from(key))
            .cloned()
    }

    fn snapshot(&self) -> BTreeMap<GuidKey, MfAttrValue> {
        let _guard = self.lock.enter();
        self.items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Sets a `UINT32` attribute (`SetUINT32`).
    pub fn set_u32(&self, key: Guid, val: u32) -> i32 {
        self.set_value(key, MfAttrValue::Uint32(val))
    }

    /// Sets a `UINT64` attribute (`SetUINT64`).
    pub fn set_u64(&self, key: Guid, val: u64) -> i32 {
        self.set_value(key, MfAttrValue::Uint64(val))
    }

    /// Sets a `DOUBLE` attribute (`SetDouble`).
    pub fn set_double(&self, key: Guid, val: f64) -> i32 {
        self.set_value(key, MfAttrValue::Double(val))
    }

    /// Sets a `GUID` attribute (`SetGUID`).
    pub fn set_guid(&self, key: Guid, val: Guid) -> i32 {
        self.set_value(key, MfAttrValue::Guid(val))
    }

    /// Sets a UTF-8 string attribute stored internally as UTF-16LE (`SetString`).
    pub fn set_str(&self, key: Guid, val: &str) -> i32 {
        let units: Vec<u16> = val.encode_utf16().collect();
        if units.len() > MF_MAX_STRING_UNITS {
            return E_OUTOFMEMORY;
        }
        self.set_value(key, MfAttrValue::String(units))
    }

    /// Sets a byte-slice blob attribute (`SetBlob`).
    pub fn set_blob(&self, key: Guid, bytes: &[u8]) -> i32 {
        if bytes.len() > MF_MAX_BLOB_BYTES {
            return E_OUTOFMEMORY;
        }
        self.set_value(key, MfAttrValue::Blob(bytes.to_vec()))
    }

    /// Reads a `UINT32` attribute (`GetUINT32`).
    pub fn get_u32(&self, key: Guid) -> Result<u32, i32> {
        match self.get_value_cloned(key) {
            Some(MfAttrValue::Uint32(v)) => Ok(v),
            Some(_) => Err(MF_E_INVALIDTYPE),
            None => Err(MF_E_ATTRIBUTENOTFOUND),
        }
    }

    /// Reads a `UINT64` attribute (`GetUINT64`).
    pub fn get_u64(&self, key: Guid) -> Result<u64, i32> {
        match self.get_value_cloned(key) {
            Some(MfAttrValue::Uint64(v)) => Ok(v),
            Some(_) => Err(MF_E_INVALIDTYPE),
            None => Err(MF_E_ATTRIBUTENOTFOUND),
        }
    }

    /// Reads a `DOUBLE` attribute (`GetDouble`).
    pub fn get_double(&self, key: Guid) -> Result<f64, i32> {
        match self.get_value_cloned(key) {
            Some(MfAttrValue::Double(v)) => Ok(v),
            Some(_) => Err(MF_E_INVALIDTYPE),
            None => Err(MF_E_ATTRIBUTENOTFOUND),
        }
    }

    /// Reads a `GUID` attribute (`GetGUID`).
    pub fn get_guid(&self, key: Guid) -> Result<Guid, i32> {
        match self.get_value_cloned(key) {
            Some(MfAttrValue::Guid(g)) => Ok(g),
            Some(_) => Err(MF_E_INVALIDTYPE),
            None => Err(MF_E_ATTRIBUTENOTFOUND),
        }
    }

    /// Reads a string attribute as a Rust `String` (`GetString`).
    pub fn get_string(&self, key: Guid) -> Result<String, i32> {
        match self.get_value_cloned(key) {
            Some(MfAttrValue::String(units)) => Ok(String::from_utf16_lossy(&units)),
            Some(_) => Err(MF_E_INVALIDTYPE),
            None => Err(MF_E_ATTRIBUTENOTFOUND),
        }
    }

    /// Reads a blob attribute as a `Vec<u8>` (`GetBlob`).
    pub fn get_blob(&self, key: Guid) -> Result<Vec<u8>, i32> {
        match self.get_value_cloned(key) {
            Some(MfAttrValue::Blob(bytes)) => Ok(bytes),
            Some(_) => Err(MF_E_INVALIDTYPE),
            None => Err(MF_E_ATTRIBUTENOTFOUND),
        }
    }

    /// Deletes `key` if present (`DeleteItem`, always returns `S_OK`).
    pub fn delete_item(&self, key: Guid) -> i32 {
        let removed = {
            let _guard = self.lock.enter();
            self.items
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&GuidKey::from(key))
        };
        drop(removed);
        S_OK
    }

    /// Deletes all attributes (`DeleteAllItems`).
    pub fn delete_all_items(&self) -> i32 {
        let old = {
            let _guard = self.lock.enter();
            let mut map = self
                .items
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *map)
        };
        drop(old);
        S_OK
    }

    pub(crate) fn delete_all_forced(&self) {
        let old = {
            let mut map = self
                .items
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *map)
        };
        drop(old);
    }

    /// Copies all items into `dest`, overwriting all existing attributes in `dest`.
    pub fn copy_all_items(&self, dest: &Self) -> i32 {
        if ptr::eq(self, dest) {
            return S_OK;
        }
        let cloned = self.snapshot();
        let old = {
            let _guard = dest.lock.enter();
            let mut map = dest
                .items
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::replace(&mut *map, cloned)
        };
        drop(old);
        S_OK
    }

    /// Compares all items against `theirs` using `MF_ATTRIBUTES_MATCH_*`.
    pub fn compare(&self, theirs: &Self, match_type: u32) -> Result<bool, i32> {
        if match_type > MF_ATTRIBUTES_MATCH_SMALLER {
            return Err(E_INVALIDARG);
        }
        if ptr::eq(self, theirs) {
            return Ok(true);
        }
        let ours_map = self.snapshot();
        let theirs_map = theirs.snapshot();
        Ok(match match_type {
            MF_ATTRIBUTES_MATCH_OUR_ITEMS => is_subset_equal(&ours_map, &theirs_map),
            MF_ATTRIBUTES_MATCH_THEIR_ITEMS => is_subset_equal(&theirs_map, &ours_map),
            MF_ATTRIBUTES_MATCH_ALL_ITEMS => {
                ours_map.len() == theirs_map.len() && is_subset_equal(&ours_map, &theirs_map)
            }
            MF_ATTRIBUTES_MATCH_INTERSECTION => ours_map
                .iter()
                .all(|(k, v)| theirs_map.get(k).map_or(true, |tv| tv == v)),
            MF_ATTRIBUTES_MATCH_SMALLER => {
                if ours_map.len() <= theirs_map.len() {
                    is_subset_equal(&ours_map, &theirs_map)
                } else {
                    is_subset_equal(&theirs_map, &ours_map)
                }
            }
            _ => return Err(E_INVALIDARG),
        })
    }

    fn is_compressed_format(&self) -> bool {
        if let Ok(indep) = self.get_u32(MF_MT_ALL_SAMPLES_INDEPENDENT) {
            return indep == 0;
        }
        if let Ok(comp) = self.get_u32(MF_MT_COMPRESSED) {
            return comp != 0;
        }
        true
    }

    fn is_equal_media_type(&self, other: &Self) -> Result<(bool, u32), i32> {
        let ours = self.snapshot();
        let theirs = other.snapshot();

        let major_key = GuidKey::from(MF_MT_MAJOR_TYPE);
        let Some(MfAttrValue::Guid(maj_a)) = ours.get(&major_key) else {
            return Err(E_INVALIDARG);
        };
        let Some(MfAttrValue::Guid(maj_b)) = theirs.get(&major_key) else {
            return Err(E_INVALIDARG);
        };

        let mut flags = 0u32;
        if maj_a == maj_b {
            flags |= MF_MEDIATYPE_EQUAL_MAJOR_TYPES;
        }

        let sub_key = GuidKey::from(MF_MT_SUBTYPE);
        match (ours.get(&sub_key), theirs.get(&sub_key)) {
            (None, None) => flags |= MF_MEDIATYPE_EQUAL_FORMAT_TYPES,
            (Some(a), Some(b)) if a == b => flags |= MF_MEDIATYPE_EQUAL_FORMAT_TYPES,
            _ => {}
        }

        let user_key = GuidKey::from(MF_MT_USER_DATA);
        match (ours.get(&user_key), theirs.get(&user_key)) {
            (None, None) => flags |= MF_MEDIATYPE_EQUAL_FORMAT_USER_DATA,
            (Some(a), Some(b)) if a == b => flags |= MF_MEDIATYPE_EQUAL_FORMAT_USER_DATA,
            _ => {}
        }

        let min_fr_key = GuidKey::from(MF_MT_FRAME_RATE_RANGE_MIN);
        let max_fr_key = GuidKey::from(MF_MT_FRAME_RATE_RANGE_MAX);
        let is_excluded = |k: &GuidKey| *k == user_key || *k == min_fr_key || *k == max_fr_key;
        let ours_count = ours.keys().filter(|k| !is_excluded(k)).count();
        let theirs_count = theirs.keys().filter(|k| !is_excluded(k)).count();
        let (smaller, larger) = if ours_count <= theirs_count {
            (&ours, &theirs)
        } else {
            (&theirs, &ours)
        };
        let format_data_equal = smaller
            .iter()
            .filter(|(k, _)| !is_excluded(k))
            .all(|(k, v)| larger.get(k) == Some(v));
        if format_data_equal {
            flags |= MF_MEDIATYPE_EQUAL_FORMAT_DATA;
        }

        let all_equal = flags
            == (MF_MEDIATYPE_EQUAL_MAJOR_TYPES
                | MF_MEDIATYPE_EQUAL_FORMAT_TYPES
                | MF_MEDIATYPE_EQUAL_FORMAT_DATA
                | MF_MEDIATYPE_EQUAL_FORMAT_USER_DATA);
        Ok((all_equal, flags))
    }
}

fn is_subset_equal(
    subset: &BTreeMap<GuidKey, MfAttrValue>,
    superset: &BTreeMap<GuidKey, MfAttrValue>,
) -> bool {
    subset.iter().all(|(k, v)| superset.get(k) == Some(v))
}

// ---- Media Buffer State (`IMFMediaBuffer`) ----

#[derive(Debug, Default)]
struct MediaBufferInner {
    current_len: usize,
    lock_count: u32,
}

/// Thread-safe bounded heap buffer backing `IMFMediaBuffer`.
#[derive(Debug)]
pub struct MfMediaBufferState {
    ptr: NonNull<u8>,
    layout: std::alloc::Layout,
    max_len: usize,
    inner: Mutex<MediaBufferInner>,
}

// SAFETY: Heap allocation is exclusively owned by `MfMediaBufferState` and
// synchronized through `inner` until dropped.
unsafe impl Send for MfMediaBufferState {}
// SAFETY: Shared access synchronizes metadata/byte copies via `inner`.
unsafe impl Sync for MfMediaBufferState {}

impl Drop for MfMediaBufferState {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` in `MfMediaBufferState::new`.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

impl MfMediaBufferState {
    /// Allocates a bounded zero-initialized buffer of `max_len` bytes with `alignment`.
    pub fn new(max_len: usize, alignment: usize) -> Result<Self, i32> {
        if max_len > MF_MAX_BUFFER_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        if !alignment.is_power_of_two() {
            return Err(E_INVALIDARG);
        }
        let alloc_bytes = max_len.max(1);
        let align = alignment.clamp(16, 8192);
        let layout = std::alloc::Layout::from_size_align(alloc_bytes, align).map_err(|_| E_FAIL)?;
        // SAFETY: `alloc_bytes >= 1` and `align` is a valid power of two.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(E_OUTOFMEMORY);
        };
        Ok(Self {
            ptr,
            layout,
            max_len,
            inner: Mutex::new(MediaBufferInner::default()),
        })
    }

    /// Maximum capacity in bytes (`GetMaxLength`).
    #[must_use]
    pub const fn max_length(&self) -> usize {
        self.max_len
    }

    /// Current valid data length in bytes (`GetCurrentLength`).
    #[must_use]
    pub fn current_length(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .current_len
    }

    /// Active `Lock` nesting depth.
    #[must_use]
    pub fn lock_count(&self) -> u32 {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .lock_count
    }

    /// Updates valid data length (`SetCurrentLength`), failing with `E_INVALIDARG` if out of bounds.
    pub fn set_current_length(&self, len: usize) -> i32 {
        if len > self.max_len {
            return E_INVALIDARG;
        }
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .current_len = len;
        S_OK
    }

    /// Locks the buffer and returns `(raw_ptr, max_len, current_len)`.
    pub fn lock(&self) -> Result<(*mut u8, u32, u32), i32> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.lock_count = guard.lock_count.checked_add(1).ok_or(MF_E_INVALIDREQUEST)?;
        Ok((
            self.ptr.as_ptr(),
            self.max_len as u32,
            guard.current_len as u32,
        ))
    }

    /// Releases one lock count, returning `MF_E_INVALIDREQUEST` if not locked.
    pub fn unlock(&self) -> i32 {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.lock_count == 0 {
            return MF_E_INVALIDREQUEST;
        }
        guard.lock_count -= 1;
        S_OK
    }

    /// Writes `src` into the buffer and updates `current_length` atomically.
    pub fn write_bytes(&self, src: &[u8]) -> i32 {
        if src.len() > self.max_len {
            return MF_E_BUFFERTOOSMALL;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !src.is_empty() {
            // SAFETY: `src.len() <= self.max_len` and `self.ptr` does not overlap `src`.
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr(), src.len()) };
        }
        guard.current_len = src.len();
        S_OK
    }

    /// Copies the currently valid bytes (`0..current_length`) into a `Vec<u8>`.
    #[must_use]
    pub fn read_bytes(&self) -> Vec<u8> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.current_len == 0 {
            return Vec::new();
        }
        let mut out = vec![0u8; guard.current_len];
        // SAFETY: `guard.current_len <= self.max_len` is enforced by `set_current_length`.
        unsafe { ptr::copy_nonoverlapping(self.ptr.as_ptr(), out.as_mut_ptr(), guard.current_len) };
        out
    }
}

// ---- Sample State (`IMFSample`) ----

#[derive(Debug, Default)]
struct MfSampleInner {
    sample_flags: u32,
    sample_time: Option<i64>,
    sample_duration: Option<i64>,
    buffers: Vec<ComUnknownRef>,
}

/// Thread-safe `IMFSample` state combining inherited `IMFAttributes` and media buffers.
#[derive(Debug)]
pub struct MfSampleState {
    attrs: Arc<MfAttributesStore>,
    inner: Mutex<MfSampleInner>,
}

impl Default for MfSampleState {
    fn default() -> Self {
        Self::new()
    }
}

impl MfSampleState {
    /// Creates an empty media sample with no timestamp, duration, or buffers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attrs: Arc::new(MfAttributesStore::new()),
            inner: Mutex::new(MfSampleInner::default()),
        }
    }

    /// Shared handle to the sample's inherited `IMFAttributes` store.
    #[must_use]
    pub fn attributes(&self) -> &Arc<MfAttributesStore> {
        &self.attrs
    }

    /// Returns sample flags (`GetSampleFlags`).
    #[must_use]
    pub fn sample_flags(&self) -> u32 {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sample_flags
    }

    /// Sets sample flags (`SetSampleFlags`).
    pub fn set_sample_flags(&self, flags: u32) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sample_flags = flags;
    }

    /// Gets sample timestamp in 100ns units (`GetSampleTime`), or `MF_E_NO_SAMPLE_TIMESTAMP`.
    pub fn sample_time(&self) -> Result<i64, i32> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sample_time
            .ok_or(MF_E_NO_SAMPLE_TIMESTAMP)
    }

    /// Sets sample timestamp in 100ns units (`SetSampleTime`).
    pub fn set_sample_time(&self, time_100ns: i64) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sample_time = Some(time_100ns);
    }

    /// Gets sample duration in 100ns units (`GetSampleDuration`), or `MF_E_NO_SAMPLE_DURATION`.
    pub fn sample_duration(&self) -> Result<i64, i32> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sample_duration
            .ok_or(MF_E_NO_SAMPLE_DURATION)
    }

    /// Sets sample duration in 100ns units (`SetSampleDuration`).
    pub fn set_sample_duration(&self, duration_100ns: i64) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sample_duration = Some(duration_100ns);
    }

    /// Current attached buffer count (`GetBufferCount`).
    #[must_use]
    pub fn buffer_count(&self) -> u32 {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .buffers
            .len() as u32
    }

    pub(crate) fn snapshot_buffers(&self) -> Vec<ComUnknownRef> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .buffers
            .clone()
    }

    pub(crate) fn clear_all_forced(&self) {
        self.attrs.delete_all_forced();
        let old_bufs = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut guard.buffers)
        };
        drop(old_bufs);
    }
}

// ---- Platform Lifecycle State (`MFStartup` / `MFShutdown` / `MFLockPlatform`) ----

#[derive(Debug, Default)]
pub(crate) struct MfComTracker {
    live_objects: Mutex<BTreeSet<usize>>,
}

impl MfComTracker {
    fn insert(&self, addr: usize) {
        self.live_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(addr);
    }

    fn remove(&self, addr: usize) {
        self.live_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&addr);
    }

    fn len(&self) -> usize {
        self.live_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    fn reset_all(&self) {
        // Pass 1: break nested `ComUnknownRef` edges (including cycles) while holding
        // temporary refcounts so child releases never observe dangling parent/child boxes.
        let mut visited = BTreeSet::new();
        loop {
            let candidate = {
                let guard = self
                    .live_objects
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut found = None;
                for &addr in &*guard {
                    if !visited.insert(addr) {
                        continue;
                    }
                    // SAFETY: `addr` is registered in `live_objects` under lock, so its
                    // `Drop` cannot finish deallocation until this lock is released.
                    let obj = unsafe { &*(addr as *const MfComObject) };
                    if obj.try_bump_ref() {
                        found = Some(addr);
                        break;
                    }
                }
                found
            };
            let Some(addr) = candidate else {
                break;
            };
            let ptr = addr as *mut MfComObject;
            // SAFETY: Temporary refcount bump above keeps `ptr` alive across clearing.
            unsafe {
                match &(*ptr).payload {
                    MfComPayload::Attributes(store) | MfComPayload::MediaType(store) => {
                        store.delete_all_forced();
                    }
                    MfComPayload::Sample(sample) => sample.clear_all_forced(),
                    MfComPayload::Activate(act) => act.clear_all_forced(),
                    MfComPayload::Transform(mft) => mft.clear_all_forced(),
                    MfComPayload::SinkWriter(sw) => sw.clear_all_forced(),
                    MfComPayload::MediaSink(ms) => ms.clear_all_forced(),
                    MfComPayload::MediaBuffer(_)
                    | MfComPayload::ByteStream(_)
                    | MfComPayload::SourceReader(_) => {}
                }
                mf_release_impl(ptr);
            }
        }

        // Pass 2: drop any remaining leaked objects whose guest refcounts never reached zero.
        loop {
            enum PopAction {
                Yield,
                DropPtr(usize),
            }
            let action = {
                let mut guard = self
                    .live_objects
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let Some(&addr) = guard.iter().next() else {
                    break;
                };
                // SAFETY: `addr` is still in `live_objects` under lock.
                let obj = unsafe { &*(addr as *const MfComObject) };
                if obj.ref_count.load(Ordering::Acquire) == 0 {
                    PopAction::Yield
                } else {
                    guard.remove(&addr);
                    PopAction::DropPtr(addr)
                }
            };
            match action {
                PopAction::Yield => std::thread::yield_now(),
                PopAction::DropPtr(addr) => {
                    // SAFETY: All nested `ComUnknownRef` edges were cleared in Pass 1 and
                    // `addr` has not been dropped yet.
                    unsafe { drop(Box::from_raw(addr as *mut MfComObject)) };
                }
            }
        }
    }
}

/// Thread-safe Media Foundation platform startup and lock reference counter.
#[derive(Debug, Default)]
pub struct MfPlatformState {
    startup_refs: AtomicU32,
    platform_locks: AtomicU32,
    last_version: AtomicU32,
    tracker: OnceLock<Arc<MfComTracker>>,
}

impl Drop for MfPlatformState {
    fn drop(&mut self) {
        self.reset();
    }
}

impl MfPlatformState {
    /// Creates an isolated platform lifecycle tracker.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            startup_refs: AtomicU32::new(0),
            platform_locks: AtomicU32::new(0),
            last_version: AtomicU32::new(0),
            tracker: OnceLock::new(),
        }
    }

    pub(crate) fn tracker_arc(&self) -> Arc<MfComTracker> {
        Arc::clone(
            self.tracker
                .get_or_init(|| Arc::new(MfComTracker::default())),
        )
    }

    /// Number of currently live Media Foundation COM objects allocated through this platform state.
    #[must_use]
    pub fn active_object_count(&self) -> usize {
        self.tracker.get().map_or(0, |t| t.len())
    }

    /// Resets lifecycle counters and deterministically drops any remaining tracked COM objects.
    pub fn reset(&self) {
        self.startup_refs.store(0, Ordering::Release);
        self.platform_locks.store(0, Ordering::Release);
        self.last_version.store(0, Ordering::Release);
        if let Some(tracker) = self.tracker.get() {
            tracker.reset_all();
        }
    }

    /// Current active `MFStartup` reference count.
    #[must_use]
    pub fn startup_ref_count(&self) -> u32 {
        self.startup_refs.load(Ordering::Acquire)
    }

    /// Current active `MFLockPlatform` lock count.
    #[must_use]
    pub fn platform_lock_count(&self) -> u32 {
        self.platform_locks.load(Ordering::Acquire)
    }

    /// Most recent version accepted by `MFStartup`.
    #[must_use]
    pub fn last_version(&self) -> u32 {
        self.last_version.load(Ordering::Acquire)
    }

    /// Validates `version` (`MF_VERSION`, `MF_VISTA_VERSION`, or `MF_API_VERSION`) and
    /// increments the startup refcount (`MFStartup`).
    pub fn startup(&self, version: u32, _flags: u32) -> i32 {
        let api = version & 0xFFFF;
        let sdk = version >> 16;
        if api != MF_API_VERSION || sdk > MF_SDK_VERSION {
            return MF_E_BAD_STARTUP_VERSION;
        }
        self.startup_refs.fetch_add(1, Ordering::AcqRel);
        self.last_version.store(version, Ordering::Release);
        S_OK
    }

    /// Saturating decrement of the startup refcount (`MFShutdown`).
    pub fn shutdown(&self) -> i32 {
        saturating_dec(&self.startup_refs);
        S_OK
    }

    /// Increments the platform lock counter (`MFLockPlatform`).
    pub fn lock_platform(&self) -> i32 {
        self.platform_locks.fetch_add(1, Ordering::AcqRel);
        S_OK
    }

    /// Saturating decrement of the platform lock counter (`MFUnlockPlatform`).
    pub fn unlock_platform(&self) -> i32 {
        saturating_dec(&self.platform_locks);
        S_OK
    }

    /// Allocates a standalone `IMFAttributes` COM object tracked by this platform state.
    ///
    /// # Safety
    /// `pp_mf_attributes` must be a valid writable pointer (`E_POINTER` if null).
    pub unsafe fn create_attributes(
        &self,
        pp_mf_attributes: *mut *mut MfComObject,
        _c_initial_size: u32,
    ) -> i32 {
        if unsafe { init_out_ptr(pp_mf_attributes) }.is_err() {
            return E_POINTER;
        }
        let obj = alloc_mf_com(
            MfComPayload::Attributes(Arc::new(MfAttributesStore::new())),
            Some(self.tracker_arc()),
        );
        // SAFETY: `pp_mf_attributes` was verified writable above.
        unsafe { ptr::write_unaligned(pp_mf_attributes, obj) };
        S_OK
    }

    /// Allocates an `IMFMediaType` COM object tracked by this platform state.
    ///
    /// # Safety
    /// `pp_mf_type` must be a valid writable pointer (`E_POINTER` if null).
    pub unsafe fn create_media_type(&self, pp_mf_type: *mut *mut MfComObject) -> i32 {
        if unsafe { init_out_ptr(pp_mf_type) }.is_err() {
            return E_POINTER;
        }
        let obj = alloc_mf_com(
            MfComPayload::MediaType(Arc::new(MfAttributesStore::new())),
            Some(self.tracker_arc()),
        );
        // SAFETY: `pp_mf_type` was verified writable above.
        unsafe { ptr::write_unaligned(pp_mf_type, obj) };
        S_OK
    }

    /// Allocates an aligned bounded `IMFMediaBuffer` COM object tracked by this platform state.
    ///
    /// # Safety
    /// `pp_buffer` must be a valid writable pointer (`E_POINTER` if null).
    pub unsafe fn create_aligned_memory_buffer(
        &self,
        cb_max_length: u32,
        cb_alignment: u32,
        pp_buffer: *mut *mut MfComObject,
    ) -> i32 {
        if unsafe { init_out_ptr(pp_buffer) }.is_err() {
            return E_POINTER;
        }
        let align = match parse_mf_alignment(cb_alignment) {
            Ok(a) => a,
            Err(hr) => return hr,
        };
        let state = match MfMediaBufferState::new(cb_max_length as usize, align) {
            Ok(s) => s,
            Err(hr) => return hr,
        };
        let obj = alloc_mf_com(
            MfComPayload::MediaBuffer(Arc::new(state)),
            Some(self.tracker_arc()),
        );
        // SAFETY: `pp_buffer` was verified writable above.
        unsafe { ptr::write_unaligned(pp_buffer, obj) };
        S_OK
    }

    /// Allocates a bounded `IMFMediaBuffer` COM object tracked by this platform state.
    ///
    /// # Safety
    /// `pp_buffer` must be a valid writable pointer (`E_POINTER` if null).
    pub unsafe fn create_memory_buffer(
        &self,
        cb_max_length: u32,
        pp_buffer: *mut *mut MfComObject,
    ) -> i32 {
        // SAFETY: Forwards validated pointers to `create_aligned_memory_buffer`.
        unsafe { self.create_aligned_memory_buffer(cb_max_length, 0, pp_buffer) }
    }

    /// Allocates an `IMFSample` COM object tracked by this platform state.
    ///
    /// # Safety
    /// `pp_sample` must be a valid writable pointer (`E_POINTER` if null).
    pub unsafe fn create_sample(&self, pp_sample: *mut *mut MfComObject) -> i32 {
        if unsafe { init_out_ptr(pp_sample) }.is_err() {
            return E_POINTER;
        }
        let obj = alloc_mf_com(
            MfComPayload::Sample(Arc::new(MfSampleState::new())),
            Some(self.tracker_arc()),
        );
        // SAFETY: `pp_sample` was verified writable above.
        unsafe { ptr::write_unaligned(pp_sample, obj) };
        S_OK
    }

    /// Allocates an in-memory `IMFByteStream` COM object tracked by this platform state.
    ///
    /// # Safety
    /// `pp_byte_stream` must be a valid writable pointer (`E_POINTER` if null).
    pub unsafe fn create_memory_byte_stream(
        &self,
        data: Vec<u8>,
        pp_byte_stream: *mut *mut MfComObject,
    ) -> i32 {
        if unsafe { init_out_ptr(pp_byte_stream) }.is_err() {
            return E_POINTER;
        }
        if data.len() > MF_MAX_BUFFER_BYTES {
            return E_OUTOFMEMORY;
        }
        let obj = alloc_mf_com(
            MfComPayload::ByteStream(Arc::new(MfByteStreamState::new(data))),
            Some(self.tracker_arc()),
        );
        // SAFETY: `pp_byte_stream` was verified writable above.
        unsafe { ptr::write_unaligned(pp_byte_stream, obj) };
        S_OK
    }

    /// Allocates an `IMFSourceReader` from raw container bytes (RIFF/WAVE PCM) tracked by
    /// this platform state.
    ///
    /// # Safety
    /// `pp_source_reader` must be a valid writable pointer (`E_POINTER` if null).
    pub unsafe fn create_source_reader_from_bytes(
        &self,
        bytes: Vec<u8>,
        pp_source_reader: *mut *mut MfComObject,
    ) -> i32 {
        if unsafe { init_out_ptr(pp_source_reader) }.is_err() {
            return E_POINTER;
        }
        let source = match parse_media_source_bytes(&bytes) {
            Ok(s) => s,
            Err(hr) => return hr,
        };
        let tracker = self.tracker_arc();
        let reader = Arc::new(MfSourceReaderState::new(source, Some(Arc::clone(&tracker))));
        let obj = alloc_mf_com(MfComPayload::SourceReader(reader), Some(tracker));
        // SAFETY: `pp_source_reader` was verified writable above.
        unsafe { ptr::write_unaligned(pp_source_reader, obj) };
        S_OK
    }
}

// ---- `IMFByteStream` & RIFF/WAVE PCM `IMFSourceReader` State ----

#[derive(Debug)]
struct ByteStreamInner {
    data: Vec<u8>,
    pos: usize,
    closed: bool,
    writable: bool,
    host_path: Option<std::path::PathBuf>,
}

/// Thread-safe in-memory `IMFByteStream` state for `MFCreateSourceReaderFromByteStream`
/// and `MFCreateFile`.
#[derive(Debug)]
pub struct MfByteStreamState {
    inner: Mutex<ByteStreamInner>,
}

impl MfByteStreamState {
    /// Creates a readable, seekable in-memory byte stream over `data`.
    #[must_use]
    pub fn new(data: Vec<u8>) -> Self {
        Self {
            inner: Mutex::new(ByteStreamInner {
                data,
                pos: 0,
                closed: false,
                writable: false,
                host_path: None,
            }),
        }
    }

    /// Creates a readable, writable, seekable byte stream optionally backed by a VFS host path.
    #[must_use]
    pub fn new_writable(data: Vec<u8>, host_path: Option<std::path::PathBuf>) -> Self {
        Self {
            inner: Mutex::new(ByteStreamInner {
                data,
                pos: 0,
                closed: false,
                writable: true,
                host_path,
            }),
        }
    }

    fn is_closed(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .closed
    }

    pub(crate) fn is_writable(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .writable
    }

    pub(crate) fn flush_to_backing(&self) -> i32 {
        let (path_opt, bytes) = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.closed {
                return MF_E_INVALIDREQUEST;
            }
            (guard.host_path.clone(), guard.data.clone())
        };
        if let Some(path) = path_opt {
            if std::fs::write(&path, &bytes).is_err() {
                return E_FAIL;
            }
        }
        S_OK
    }

    pub(crate) fn write_all_and_flush(&self, bytes: &[u8]) -> i32 {
        if bytes.len() > MF_MAX_BUFFER_BYTES {
            return E_OUTOFMEMORY;
        }
        let path_opt = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.closed || !guard.writable {
                return MF_E_INVALIDREQUEST;
            }
            guard.data.clear();
            guard.data.extend_from_slice(bytes);
            guard.pos = guard.data.len();
            guard.host_path.clone()
        };
        if let Some(path) = path_opt {
            if std::fs::write(&path, bytes).is_err() {
                return E_FAIL;
            }
        }
        S_OK
    }

    pub(crate) fn clone_bytes(&self) -> Vec<u8> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .data
            .clone()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WavSampleFormat {
    Pcm,
    IeeeFloat,
}

impl WavSampleFormat {
    const fn subtype_guid(self) -> Guid {
        match self {
            Self::Pcm => MF_AUDIO_FORMAT_PCM,
            Self::IeeeFloat => MF_AUDIO_FORMAT_FLOAT,
        }
    }
}

#[derive(Debug, Clone)]
struct ParsedWavPcm {
    format: WavSampleFormat,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    block_align: u16,
    avg_bytes_per_sec: u32,
    pcm_data: Arc<Vec<u8>>,
    total_frames: usize,
}

impl ParsedWavPcm {
    fn channel_mask(&self) -> u32 {
        match self.channels {
            1 => 0x0000_0004, // SPEAKER_FRONT_CENTER
            2 => 0x0000_0003, // SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT
            4 => 0x0000_0033, // quad
            6 => 0x0000_003F, // 5.1
            8 => 0x0000_063F, // 7.1
            _ => 0,
        }
    }

    fn duration_100ns(&self) -> u64 {
        if self.sample_rate == 0 {
            return 0;
        }
        ((self.total_frames as u128 * 10_000_000u128) / (self.sample_rate as u128)) as u64
    }

    fn populate_media_type(&self, store: &MfAttributesStore) -> i32 {
        let mut hr = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
        if hr != S_OK {
            return hr;
        }
        hr = store.set_guid(MF_MT_SUBTYPE, self.format.subtype_guid());
        if hr != S_OK {
            return hr;
        }
        hr = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(self.channels));
        if hr != S_OK {
            return hr;
        }
        hr = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, self.sample_rate);
        if hr != S_OK {
            return hr;
        }
        hr = store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, u32::from(self.bits_per_sample));
        if hr != S_OK {
            return hr;
        }
        hr = store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, u32::from(self.block_align));
        if hr != S_OK {
            return hr;
        }
        hr = store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, self.avg_bytes_per_sec);
        if hr != S_OK {
            return hr;
        }
        let mask = self.channel_mask();
        if mask != 0 {
            hr = store.set_u32(MF_MT_AUDIO_CHANNEL_MASK, mask);
            if hr != S_OK {
                return hr;
            }
        }
        hr = store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1);
        if hr != S_OK {
            return hr;
        }
        hr = store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 1);
        if hr != S_OK {
            return hr;
        }
        store.set_u32(MF_MT_SAMPLE_SIZE, u32::from(self.block_align))
    }
}

fn is_compressed_media_signature(bytes: &[u8]) -> bool {
    if bytes.len() >= 4
        && (bytes[0..4] == [0x30, 0x26, 0xB2, 0x75] || bytes[0..4] == [0x00, 0x00, 0x00, 0x01])
    {
        return true;
    }
    if bytes.len() >= 3 && (&bytes[0..3] == b"ID3" || bytes[0..3] == [0x00, 0x00, 0x01]) {
        return true;
    }
    if bytes.len() >= 2
        && ((bytes[0] == 0xFF && (bytes[1] & 0xF6) == 0xF0)
            || (bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0))
    {
        return true;
    }
    false
}

#[derive(Debug, Clone)]
enum ParsedMediaSource {
    Wav(ParsedWavPcm),
    CompressedWav(crate::mfplat_adpcm::ParsedCompressedWav),
    Mp4(crate::mfplat_demux::ParsedMp4),
    Y4m(crate::mfplat_demux::ParsedY4m),
    Ebml(crate::mfplat_ebml::ParsedEbml),
    Flac(crate::mfplat_ogg_flac::ParsedFlac),
    Ogg(crate::mfplat_ogg_flac::ParsedOgg),
    Avi(crate::mfplat_avi::ParsedAvi),
    Mp3(crate::mfplat_mp3::ParsedMp3),
    AdtsAac(crate::mfplat_aac::ParsedAdtsAac),
    AnnexBH264(crate::mfplat_h264::ParsedAnnexBH264),
}

fn parse_guid_le(slice: &[u8]) -> Guid {
    let data1 = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
    let data2 = u16::from_le_bytes([slice[4], slice[5]]);
    let data3 = u16::from_le_bytes([slice[6], slice[7]]);
    let mut data4 = [0u8; 8];
    data4.copy_from_slice(&slice[8..16]);
    Guid::new(data1, data2, data3, data4)
}

fn parse_media_source_bytes(bytes: &[u8]) -> Result<ParsedMediaSource, i32> {
    if bytes.len() > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let mut fmt_parsed: Option<(WavSampleFormat, u16, u32, u32, u16, u16)> = None;
        let mut compressed_fmt: Option<(u16, Vec<u8>)> = None;
        let mut fact_samples: Option<u32> = None;
        let mut data_range: Option<(usize, usize)> = None;
        let mut pos = 12usize;

        while pos.saturating_add(8) <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_size = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let data_start = pos + 8;
            let data_end = data_start
                .checked_add(chunk_size)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;

            if chunk_id == b"fmt " {
                if data_end > bytes.len() || chunk_size < 16 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let fmt = &bytes[data_start..data_end];
                let format_tag = u16::from_le_bytes([fmt[0], fmt[1]]);
                let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
                let sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
                let avg_bytes_per_sec = u32::from_le_bytes([fmt[8], fmt[9], fmt[10], fmt[11]]);
                let block_align = u16::from_le_bytes([fmt[12], fmt[13]]);
                let bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);

                let compressed_tag = match format_tag {
                    crate::mfplat_adpcm::WAVE_FORMAT_MS_ADPCM
                    | crate::mfplat_adpcm::WAVE_FORMAT_ALAW
                    | crate::mfplat_adpcm::WAVE_FORMAT_MULAW
                    | crate::mfplat_adpcm::WAVE_FORMAT_IMA_ADPCM => Some(format_tag),
                    0xFFFE if chunk_size >= 40 => {
                        let subformat = parse_guid_le(&fmt[24..40]);
                        if subformat == crate::mfplat_adpcm::MF_AUDIO_FORMAT_MS_ADPCM {
                            Some(crate::mfplat_adpcm::WAVE_FORMAT_MS_ADPCM)
                        } else if subformat == crate::mfplat_adpcm::MF_AUDIO_FORMAT_ALAW {
                            Some(crate::mfplat_adpcm::WAVE_FORMAT_ALAW)
                        } else if subformat == crate::mfplat_adpcm::MF_AUDIO_FORMAT_MULAW {
                            Some(crate::mfplat_adpcm::WAVE_FORMAT_MULAW)
                        } else if subformat == crate::mfplat_adpcm::MF_AUDIO_FORMAT_IMA_ADPCM {
                            Some(crate::mfplat_adpcm::WAVE_FORMAT_IMA_ADPCM)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                if let Some(tag) = compressed_tag {
                    compressed_fmt = Some((tag, fmt.to_vec()));
                    fmt_parsed = None;
                } else {
                    let sample_format = match format_tag {
                        1 => WavSampleFormat::Pcm,
                        3 => WavSampleFormat::IeeeFloat,
                        0xFFFE => {
                            if chunk_size < 40 {
                                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                            }
                            let subformat = parse_guid_le(&fmt[24..40]);
                            if subformat == MF_AUDIO_FORMAT_PCM {
                                WavSampleFormat::Pcm
                            } else if subformat == MF_AUDIO_FORMAT_FLOAT {
                                WavSampleFormat::IeeeFloat
                            } else {
                                return Err(MF_E_TOPO_CODEC_NOT_FOUND);
                            }
                        }
                        _ => return Err(MF_E_TOPO_CODEC_NOT_FOUND),
                    };

                    let valid_bits = match sample_format {
                        WavSampleFormat::Pcm => matches!(bits_per_sample, 8 | 16 | 24 | 32),
                        WavSampleFormat::IeeeFloat => bits_per_sample == 32,
                    };
                    if !valid_bits {
                        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
                    }
                    if !(1..=8).contains(&channels) || sample_rate == 0 {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                    let expected_align = channels.saturating_mul(bits_per_sample / 8);
                    if block_align == 0 || block_align != expected_align {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                    let computed_avg = if avg_bytes_per_sec > 0 {
                        avg_bytes_per_sec
                    } else {
                        sample_rate.saturating_mul(u32::from(block_align))
                    };
                    fmt_parsed = Some((
                        sample_format,
                        channels,
                        sample_rate,
                        computed_avg,
                        block_align,
                        bits_per_sample,
                    ));
                    compressed_fmt = None;
                }
            } else if chunk_id == b"fact" {
                if chunk_size >= 4 && data_end <= bytes.len() {
                    fact_samples = Some(u32::from_le_bytes([
                        bytes[data_start],
                        bytes[data_start + 1],
                        bytes[data_start + 2],
                        bytes[data_start + 3],
                    ]));
                }
            } else if chunk_id == b"data" {
                let clamped_end = data_end.min(bytes.len());
                data_range = Some((data_start, clamped_end));
            }

            let padded = chunk_size
                .checked_add(chunk_size & 1)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            pos = data_start
                .checked_add(padded)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        }

        if let Some((tag, fmt_bytes)) = compressed_fmt {
            let Some((data_start, data_end)) = data_range else {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            };
            let parsed = crate::mfplat_adpcm::ParsedCompressedWav::parse_chunks(
                tag,
                &fmt_bytes,
                &bytes[data_start..data_end],
                fact_samples,
            )?;
            return Ok(ParsedMediaSource::CompressedWav(parsed));
        }

        let Some((format, channels, sample_rate, avg_bytes_per_sec, block_align, bits_per_sample)) =
            fmt_parsed
        else {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        };
        let Some((data_start, data_end)) = data_range else {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        };

        let raw_len = data_end.saturating_sub(data_start);
        let align_usize = block_align as usize;
        let total_frames = raw_len / align_usize;
        let aligned_bytes = total_frames * align_usize;
        let pcm_data = Arc::new(bytes[data_start..data_start + aligned_bytes].to_vec());

        return Ok(ParsedMediaSource::Wav(ParsedWavPcm {
            format,
            channels,
            sample_rate,
            bits_per_sample,
            block_align,
            avg_bytes_per_sec,
            pcm_data,
            total_frames,
        }));
    }

    if crate::mfplat_demux::is_mp4_bytes(bytes) {
        return crate::mfplat_demux::parse_mp4(bytes).map(ParsedMediaSource::Mp4);
    }

    if crate::mfplat_demux::is_y4m_bytes(bytes) {
        return crate::mfplat_demux::parse_y4m(bytes).map(ParsedMediaSource::Y4m);
    }

    if crate::mfplat_ebml::is_ebml_bytes(bytes) {
        return crate::mfplat_ebml::parse_ebml(bytes).map(ParsedMediaSource::Ebml);
    }

    if crate::mfplat_ogg_flac::is_flac_bytes(bytes) {
        return crate::mfplat_ogg_flac::parse_flac(bytes).map(ParsedMediaSource::Flac);
    }

    if crate::mfplat_ogg_flac::is_ogg_bytes(bytes) {
        return crate::mfplat_ogg_flac::parse_ogg(bytes).map(ParsedMediaSource::Ogg);
    }

    if crate::mfplat_avi::is_avi_bytes(bytes) {
        return crate::mfplat_avi::parse_avi(bytes).map(ParsedMediaSource::Avi);
    }

    if crate::mfplat_mp3::is_mp3_bytes(bytes) {
        return crate::mfplat_mp3::parse_mp3(bytes).map(ParsedMediaSource::Mp3);
    }

    if crate::mfplat_aac::is_adts_aac_bytes(bytes) {
        return crate::mfplat_aac::parse_adts_aac(bytes).map(ParsedMediaSource::AdtsAac);
    }

    if crate::mfplat_h264::is_annex_b_h264_bytes(bytes) {
        return crate::mfplat_h264::parse_annex_b_h264(bytes).map(ParsedMediaSource::AnnexBH264);
    }

    if is_compressed_media_signature(bytes) {
        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    }
    Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

#[derive(Debug)]
struct HevcStreamState {
    decoded_fmt: Option<crate::mfplat_h264::H264OutputFormat>,
    native_subtype: Guid,
    config: Option<Result<crate::mfplat_h264::mfplat_hevc::HvccConfig, i32>>,
    raw_hvcc: Option<Vec<u8>>,
    decoder: Option<crate::mfplat_h264::mfplat_hevc::HevcDecoder>,
    pending: std::collections::VecDeque<(Vec<u8>, i64, i64, bool)>,
    pts_pool: Vec<(i64, i64, bool)>,
    flushed: bool,
}

impl HevcStreamState {
    fn reset_decoder(&mut self) {
        self.decoder = None;
        self.pending.clear();
        self.pts_pool.clear();
        self.flushed = false;
    }

    fn has_pending_output(&self) -> bool {
        self.decoded_fmt.is_some()
            && (!self.pending.is_empty() || (self.decoder.is_some() && !self.flushed))
    }

    fn next_pending_timestamp(&self) -> Option<i64> {
        if let Some(front) = self.pending.front() {
            return Some(front.1);
        }
        if self.decoder.is_some() && !self.flushed {
            return self.pts_pool.iter().map(|entry| entry.0).min();
        }
        None
    }

    fn pop_min_pts(&mut self, fallback_ts: i64, fallback_dur: i64) -> (i64, i64, bool) {
        if let Some((min_idx, _)) = self
            .pts_pool
            .iter()
            .enumerate()
            .min_by_key(|(_, entry)| entry.0)
        {
            self.pts_pool.swap_remove(min_idx)
        } else {
            (fallback_ts, fallback_dur, false)
        }
    }

    fn push_decoded_frames(
        &mut self,
        frames: Vec<crate::mfplat_h264::mfplat_hevc::DecodedVideoFrame>,
        fmt: crate::mfplat_h264::H264OutputFormat,
        fallback_ts: i64,
        fallback_dur: i64,
    ) -> Result<(), i32> {
        for frame in frames {
            let encoded = frame.encode_as(fmt)?;
            let (pts, dur, is_key) = self.pop_min_pts(fallback_ts, fallback_dur);
            self.pending.push_back((encoded, pts, dur, is_key));
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Vp9StreamState {
    decoded_fmt: Option<crate::mfplat_h264::H264OutputFormat>,
    raw_vpcc: Option<Vec<u8>>,
    decoder: Option<crate::mfplat_ebml::mfplat_vp9::Vp9Decoder>,
    pending: std::collections::VecDeque<(Vec<u8>, i64, i64, bool)>,
}

impl Vp9StreamState {
    fn reset_decoder(&mut self) {
        self.decoder = None;
        self.pending.clear();
    }

    fn has_pending_output(&self) -> bool {
        self.decoded_fmt.is_some() && !self.pending.is_empty()
    }

    fn next_pending_timestamp(&self) -> Option<i64> {
        self.pending.front().map(|f| f.1)
    }

    fn push_decoded_frames(
        &mut self,
        frames: Vec<crate::mfplat_h264::DecodedVideoFrame>,
        fmt: crate::mfplat_h264::H264OutputFormat,
        ts: i64,
        dur: i64,
        is_key: bool,
    ) -> Result<(), i32> {
        for (i, frame) in frames.into_iter().enumerate() {
            let encoded = frame.encode_as(fmt)?;
            self.pending.push_back((
                encoded,
                ts.saturating_add(dur.saturating_mul(i as i64)),
                dur,
                is_key && i == 0,
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Av1StreamState {
    decoded_fmt: Option<crate::mfplat_h264::H264OutputFormat>,
    raw_av1c: Option<Vec<u8>>,
    decoder: Option<crate::mfplat_ebml::mfplat_av1::Av1Decoder>,
    pending: std::collections::VecDeque<(Vec<u8>, i64, i64, bool)>,
}

impl Av1StreamState {
    fn reset_decoder(&mut self) {
        self.decoder = None;
        self.pending.clear();
    }

    fn has_pending_output(&self) -> bool {
        self.decoded_fmt.is_some() && !self.pending.is_empty()
    }

    fn next_pending_timestamp(&self) -> Option<i64> {
        self.pending.front().map(|f| f.1)
    }

    fn push_decoded_frames(
        &mut self,
        frames: Vec<crate::mfplat_h264::DecodedVideoFrame>,
        fmt: crate::mfplat_h264::H264OutputFormat,
        ts: i64,
        dur: i64,
        is_key: bool,
    ) -> Result<(), i32> {
        for (i, frame) in frames.into_iter().enumerate() {
            let encoded = frame.encode_as(fmt)?;
            self.pending.push_back((
                encoded,
                ts.saturating_add(dur.saturating_mul(i as i64)),
                dur,
                is_key && i == 0,
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
struct StreamCursor {
    selected: bool,
    cursor: usize,
    chunk_frames: usize,
    flac_fmt: Option<crate::mfplat_ogg_flac::FlacOutputFormat>,
    compressed_wav_fmt: Option<crate::mfplat_adpcm::CompressedWavOutputFormat>,
    mp3_fmt: Option<crate::mfplat_mp3::Mp3OutputFormat>,
    mp3_decoder: Option<(usize, crate::mfplat_mp3::Mp3Decoder)>,
    vorbis_fmt: Option<crate::mfplat_vorbis::VorbisOutputFormat>,
    vorbis_decoder: Option<(usize, crate::mfplat_vorbis::VorbisDecoder)>,
    aac_fmt: Option<crate::mfplat_aac::AacOutputFormat>,
    aac_config: Option<Result<crate::mfplat_aac::AudioSpecificConfig, i32>>,
    aac_decoder: Option<(usize, crate::mfplat_aac::AacDecoder)>,
    h264_fmt: Option<crate::mfplat_h264::H264OutputFormat>,
    h264_config: Option<Result<crate::mfplat_h264::AvccConfig, i32>>,
    h264_decoder: Option<crate::mfplat_h264::H264Decoder>,
    hevc: Option<Box<HevcStreamState>>,
    av1: Option<Box<Av1StreamState>>,
    vp9: Option<Box<Vp9StreamState>>,
    opus_fmt: Option<mfplat_opus::OpusOutputFormat>,
    opus_decoder: Option<mfplat_opus::OpusDecoderState>,
}

#[derive(Debug)]
struct SourceReaderInner {
    streams: Vec<StreamCursor>,
}

/// Thread-safe `IMFSourceReader` state supporting WAV PCM, `YUV4MPEG2` (`.y4m`),
/// and ISO BMFF (`.mp4`) containers.
#[derive(Debug)]
pub struct MfSourceReaderState {
    source: ParsedMediaSource,
    tracker: Option<Arc<MfComTracker>>,
    inner: Mutex<SourceReaderInner>,
}

impl MfSourceReaderState {
    fn new(source: ParsedMediaSource, tracker: Option<Arc<MfComTracker>>) -> Self {
        let streams = match &source {
            ParsedMediaSource::Wav(wav) => vec![StreamCursor {
                selected: true,
                cursor: 0,
                chunk_frames: ((wav.sample_rate as usize) / 50).clamp(1, 16_384),
                flac_fmt: None,
                compressed_wav_fmt: None,
                mp3_fmt: None,
                mp3_decoder: None,
                vorbis_fmt: None,
                vorbis_decoder: None,
                aac_fmt: None,
                aac_config: None,
                aac_decoder: None,
                h264_fmt: None,
                h264_config: None,
                h264_decoder: None,
                hevc: None,
                av1: None,
                vp9: None,
                opus_fmt: None,
                opus_decoder: None,
            }],
            ParsedMediaSource::CompressedWav(cw) => vec![StreamCursor {
                selected: true,
                cursor: 0,
                chunk_frames: ((cw.sample_rate as usize) / 50).clamp(1, 16_384),
                flac_fmt: None,
                compressed_wav_fmt: Some(crate::mfplat_adpcm::CompressedWavOutputFormat::Pcm16),
                mp3_fmt: None,
                mp3_decoder: None,
                vorbis_fmt: None,
                vorbis_decoder: None,
                aac_fmt: None,
                aac_config: None,
                aac_decoder: None,
                h264_fmt: None,
                h264_config: None,
                h264_decoder: None,
                hevc: None,
                av1: None,
                vp9: None,
                opus_fmt: None,
                opus_decoder: None,
            }],
            ParsedMediaSource::Y4m(_) => vec![StreamCursor {
                selected: true,
                cursor: 0,
                chunk_frames: 1,
                flac_fmt: None,
                compressed_wav_fmt: None,
                mp3_fmt: None,
                mp3_decoder: None,
                vorbis_fmt: None,
                vorbis_decoder: None,
                aac_fmt: None,
                aac_config: None,
                aac_decoder: None,
                h264_fmt: None,
                h264_config: None,
                h264_decoder: None,
                hevc: None,
                av1: None,
                vp9: None,
                opus_fmt: None,
                opus_decoder: None,
            }],
            ParsedMediaSource::Mp4(mp4) => {
                let mp4_aac_configs = crate::mfplat_aac::extract_mp4_aac_configs(&mp4.data);
                let mp4_avcc_configs = crate::mfplat_h264::extract_mp4_avcc_configs(&mp4.data);
                mp4.streams
                    .iter()
                    .enumerate()
                    .map(|(idx, st)| {
                        let (aac_fmt, aac_config) = match *st {
                            crate::mfplat_demux::DemuxStreamInfo::Audio {
                                subtype,
                                channels,
                                sample_rate,
                                ..
                            } if subtype == MF_AUDIO_FORMAT_AAC => {
                                let cfg = match mp4_aac_configs.get(idx).and_then(|c| c.as_ref()) {
                                    Some(raw) => crate::mfplat_aac::AudioSpecificConfig::parse(raw),
                                    None => crate::mfplat_aac::AudioSpecificConfig::from_params(
                                        sample_rate,
                                        channels,
                                    ),
                                };
                                (
                                    Some(crate::mfplat_aac::AacOutputFormat::NativeAac),
                                    Some(cfg),
                                )
                            }
                            _ => (None, None),
                        };
                        let (h264_fmt, h264_config) = match *st {
                            crate::mfplat_demux::DemuxStreamInfo::Video { subtype, .. }
                                if subtype == MF_VIDEO_FORMAT_H264 =>
                            {
                                let cfg = mp4_avcc_configs
                                    .get(idx)
                                    .and_then(|c| c.as_ref())
                                    .map(|raw| crate::mfplat_h264::AvccConfig::parse(raw));
                                (Some(crate::mfplat_h264::H264OutputFormat::NativeH264), cfg)
                            }
                            _ => (None, None),
                        };
                        let hevc = match st {
                            crate::mfplat_demux::DemuxStreamInfo::Video {
                                subtype, hvcc, ..
                            } if *subtype == MF_VIDEO_FORMAT_HEVC => {
                                let config = hvcc
                                    .as_deref()
                                    .map(crate::mfplat_h264::mfplat_hevc::HvccConfig::parse);
                                Some(Box::new(HevcStreamState {
                                    decoded_fmt: None,
                                    native_subtype: MF_VIDEO_FORMAT_HEVC,
                                    config,
                                    raw_hvcc: hvcc.clone(),
                                    decoder: None,
                                    pending: std::collections::VecDeque::new(),
                                    pts_pool: Vec::new(),
                                    flushed: false,
                                }))
                            }
                            _ => None,
                        };
                        let av1 = match st {
                            crate::mfplat_demux::DemuxStreamInfo::Video {
                                subtype, av1c, ..
                            } if *subtype == MF_VIDEO_FORMAT_AV01 => {
                                Some(Box::new(Av1StreamState {
                                    decoded_fmt: None,
                                    raw_av1c: av1c.clone(),
                                    decoder: None,
                                    pending: std::collections::VecDeque::new(),
                                }))
                            }
                            _ => None,
                        };
                        let vp9 = match st {
                            crate::mfplat_demux::DemuxStreamInfo::Video {
                                subtype, vpcc, ..
                            } if *subtype == MF_VIDEO_FORMAT_VP90 => {
                                Some(Box::new(Vp9StreamState {
                                    decoded_fmt: None,
                                    raw_vpcc: vpcc.clone(),
                                    decoder: None,
                                    pending: std::collections::VecDeque::new(),
                                }))
                            }
                            _ => None,
                        };
                        StreamCursor {
                            selected: true,
                            cursor: 0,
                            chunk_frames: 1,
                            flac_fmt: None,
                            compressed_wav_fmt: None,
                            mp3_fmt: None,
                            mp3_decoder: None,
                            vorbis_fmt: None,
                            vorbis_decoder: None,
                            aac_fmt,
                            aac_config,
                            aac_decoder: None,
                            h264_fmt,
                            h264_config,
                            h264_decoder: None,
                            hevc,
                            av1,
                            vp9,
                            opus_fmt: None,
                            opus_decoder: None,
                        }
                    })
                    .collect()
            }
            ParsedMediaSource::Ebml(ebml) => ebml
                .streams
                .iter()
                .map(|st| StreamCursor {
                    selected: true,
                    cursor: 0,
                    chunk_frames: 1,
                    flac_fmt: None,
                    compressed_wav_fmt: None,
                    mp3_fmt: None,
                    mp3_decoder: None,
                    vorbis_fmt: None,
                    vorbis_decoder: None,
                    aac_fmt: None,
                    aac_config: None,
                    aac_decoder: None,
                    h264_fmt: None,
                    h264_config: None,
                    h264_decoder: None,
                    hevc: None,
                    av1: match st {
                        crate::mfplat_ebml::EbmlStreamInfo::Video {
                            subtype,
                            codec_private,
                            ..
                        } if *subtype == MF_VIDEO_FORMAT_AV01 => Some(Box::new(Av1StreamState {
                            decoded_fmt: None,
                            raw_av1c: if codec_private.is_empty() {
                                None
                            } else {
                                Some(codec_private.clone())
                            },
                            decoder: None,
                            pending: std::collections::VecDeque::new(),
                        })),
                        _ => None,
                    },
                    vp9: match st {
                        crate::mfplat_ebml::EbmlStreamInfo::Video {
                            subtype,
                            codec_private,
                            ..
                        } if *subtype == MF_VIDEO_FORMAT_VP90 => Some(Box::new(Vp9StreamState {
                            decoded_fmt: None,
                            raw_vpcc: if codec_private.is_empty() {
                                None
                            } else {
                                Some(codec_private.clone())
                            },
                            decoder: None,
                            pending: std::collections::VecDeque::new(),
                        })),
                        _ => None,
                    },
                    opus_fmt: if st.subtype() == crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS {
                        Some(mfplat_opus::OpusOutputFormat::NativeOpus)
                    } else {
                        None
                    },
                    opus_decoder: None,
                })
                .collect(),
            ParsedMediaSource::Flac(flac) => vec![StreamCursor {
                selected: true,
                cursor: 0,
                chunk_frames: 1,
                flac_fmt: Some(crate::mfplat_ogg_flac::FlacOutputFormat::default_for_bps(
                    flac.info.bits_per_sample,
                )),
                compressed_wav_fmt: None,
                mp3_fmt: None,
                mp3_decoder: None,
                vorbis_fmt: None,
                vorbis_decoder: None,
                aac_fmt: None,
                aac_config: None,
                aac_decoder: None,
                h264_fmt: None,
                h264_config: None,
                h264_decoder: None,
                hevc: None,
                av1: None,
                vp9: None,
                opus_fmt: None,
                opus_decoder: None,
            }],
            ParsedMediaSource::Ogg(ogg) => ogg
                .streams
                .iter()
                .map(|st| StreamCursor {
                    selected: true,
                    cursor: 0,
                    chunk_frames: 1,
                    flac_fmt: match st {
                        crate::mfplat_ogg_flac::OggStreamInfo::FlacAudio { flac, .. } => {
                            Some(crate::mfplat_ogg_flac::FlacOutputFormat::default_for_bps(
                                flac.info.bits_per_sample,
                            ))
                        }
                        _ => None,
                    },
                    compressed_wav_fmt: None,
                    mp3_fmt: None,
                    mp3_decoder: None,
                    vorbis_fmt: match st {
                        crate::mfplat_ogg_flac::OggStreamInfo::VorbisAudio { .. } => {
                            Some(crate::mfplat_vorbis::VorbisOutputFormat::Pcm16)
                        }
                        _ => None,
                    },
                    vorbis_decoder: None,
                    aac_fmt: None,
                    aac_config: None,
                    aac_decoder: None,
                    h264_fmt: None,
                    h264_config: None,
                    h264_decoder: None,
                    hevc: None,
                    av1: None,
                    vp9: None,
                    opus_fmt: match st {
                        crate::mfplat_ogg_flac::OggStreamInfo::CompressedAudio {
                            subtype, ..
                        } if *subtype == crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS => {
                            Some(mfplat_opus::OpusOutputFormat::NativeOpus)
                        }
                        _ => None,
                    },
                    opus_decoder: None,
                })
                .collect(),
            ParsedMediaSource::Avi(avi) => avi
                .streams
                .iter()
                .map(|st| StreamCursor {
                    selected: true,
                    cursor: 0,
                    chunk_frames: st.default_chunk_frames(),
                    flac_fmt: None,
                    compressed_wav_fmt: if matches!(
                        st,
                        crate::mfplat_avi::AviStreamInfo::CompressedWavAudio { .. }
                    ) {
                        Some(crate::mfplat_adpcm::CompressedWavOutputFormat::Pcm16)
                    } else {
                        None
                    },
                    mp3_fmt: None,
                    mp3_decoder: None,
                    vorbis_fmt: None,
                    vorbis_decoder: None,
                    aac_fmt: None,
                    aac_config: None,
                    aac_decoder: None,
                    h264_fmt: None,
                    h264_config: None,
                    h264_decoder: None,
                    hevc: None,
                    av1: None,
                    vp9: None,
                    opus_fmt: None,
                    opus_decoder: None,
                })
                .collect(),
            ParsedMediaSource::Mp3(_) => vec![StreamCursor {
                selected: true,
                cursor: 0,
                chunk_frames: 1,
                flac_fmt: None,
                compressed_wav_fmt: None,
                mp3_fmt: Some(crate::mfplat_mp3::Mp3OutputFormat::Pcm16),
                mp3_decoder: None,
                vorbis_fmt: None,
                vorbis_decoder: None,
                aac_fmt: None,
                aac_config: None,
                aac_decoder: None,
                h264_fmt: None,
                h264_config: None,
                h264_decoder: None,
                hevc: None,
                av1: None,
                vp9: None,
                opus_fmt: None,
                opus_decoder: None,
            }],
            ParsedMediaSource::AdtsAac(aac) => vec![StreamCursor {
                selected: true,
                cursor: 0,
                chunk_frames: 1,
                flac_fmt: None,
                compressed_wav_fmt: None,
                mp3_fmt: None,
                mp3_decoder: None,
                vorbis_fmt: None,
                vorbis_decoder: None,
                aac_fmt: Some(crate::mfplat_aac::AacOutputFormat::Pcm16),
                aac_config: Some(Ok(aac.config.clone())),
                aac_decoder: None,
                h264_fmt: None,
                h264_config: None,
                h264_decoder: None,
                hevc: None,
                av1: None,
                vp9: None,
                opus_fmt: None,
                opus_decoder: None,
            }],
            ParsedMediaSource::AnnexBH264(_) => vec![StreamCursor {
                selected: true,
                cursor: 0,
                chunk_frames: 1,
                flac_fmt: None,
                compressed_wav_fmt: None,
                mp3_fmt: None,
                mp3_decoder: None,
                vorbis_fmt: None,
                vorbis_decoder: None,
                aac_fmt: None,
                aac_config: None,
                aac_decoder: None,
                h264_fmt: Some(crate::mfplat_h264::H264OutputFormat::NativeH264),
                h264_config: None,
                h264_decoder: None,
                hevc: None,
                av1: None,
                vp9: None,
                opus_fmt: None,
                opus_decoder: None,
            }],
        };
        Self {
            source,
            tracker,
            inner: Mutex::new(SourceReaderInner { streams }),
        }
    }

    fn resolve_stream_index(&self, dw_stream_index: u32) -> Result<usize, i32> {
        match &self.source {
            ParsedMediaSource::Wav(_) | ParsedMediaSource::CompressedWav(_) => {
                if dw_stream_index == 0 || dw_stream_index == MF_SOURCE_READER_FIRST_AUDIO_STREAM {
                    Ok(0)
                } else {
                    Err(MF_E_INVALIDSTREAMNUMBER)
                }
            }
            ParsedMediaSource::Y4m(_) => {
                if dw_stream_index == 0 || dw_stream_index == MF_SOURCE_READER_FIRST_VIDEO_STREAM {
                    Ok(0)
                } else {
                    Err(MF_E_INVALIDSTREAMNUMBER)
                }
            }
            ParsedMediaSource::Mp4(mp4) => {
                if dw_stream_index == MF_SOURCE_READER_FIRST_AUDIO_STREAM {
                    mp4.streams
                        .iter()
                        .position(crate::mfplat_demux::DemuxStreamInfo::is_audio)
                        .ok_or(MF_E_INVALIDSTREAMNUMBER)
                } else if dw_stream_index == MF_SOURCE_READER_FIRST_VIDEO_STREAM {
                    mp4.streams
                        .iter()
                        .position(crate::mfplat_demux::DemuxStreamInfo::is_video)
                        .ok_or(MF_E_INVALIDSTREAMNUMBER)
                } else if let Some(stream) = mp4.streams.get(dw_stream_index as usize) {
                    let _ = stream;
                    Ok(dw_stream_index as usize)
                } else {
                    Err(MF_E_INVALIDSTREAMNUMBER)
                }
            }
            ParsedMediaSource::Ebml(ebml) => {
                if dw_stream_index == MF_SOURCE_READER_FIRST_AUDIO_STREAM {
                    ebml.streams
                        .iter()
                        .position(crate::mfplat_ebml::EbmlStreamInfo::is_audio)
                        .ok_or(MF_E_INVALIDSTREAMNUMBER)
                } else if dw_stream_index == MF_SOURCE_READER_FIRST_VIDEO_STREAM {
                    ebml.streams
                        .iter()
                        .position(crate::mfplat_ebml::EbmlStreamInfo::is_video)
                        .ok_or(MF_E_INVALIDSTREAMNUMBER)
                } else if let Some(stream) = ebml.streams.get(dw_stream_index as usize) {
                    let _ = stream;
                    Ok(dw_stream_index as usize)
                } else {
                    Err(MF_E_INVALIDSTREAMNUMBER)
                }
            }
            ParsedMediaSource::Flac(_) => {
                if dw_stream_index == 0 || dw_stream_index == MF_SOURCE_READER_FIRST_AUDIO_STREAM {
                    Ok(0)
                } else {
                    Err(MF_E_INVALIDSTREAMNUMBER)
                }
            }
            ParsedMediaSource::Ogg(ogg) => {
                if dw_stream_index == MF_SOURCE_READER_FIRST_AUDIO_STREAM {
                    ogg.streams
                        .iter()
                        .position(crate::mfplat_ogg_flac::OggStreamInfo::is_audio)
                        .ok_or(MF_E_INVALIDSTREAMNUMBER)
                } else if dw_stream_index == MF_SOURCE_READER_FIRST_VIDEO_STREAM {
                    ogg.streams
                        .iter()
                        .position(crate::mfplat_ogg_flac::OggStreamInfo::is_video)
                        .ok_or(MF_E_INVALIDSTREAMNUMBER)
                } else if ogg.streams.get(dw_stream_index as usize).is_some() {
                    Ok(dw_stream_index as usize)
                } else {
                    Err(MF_E_INVALIDSTREAMNUMBER)
                }
            }
            ParsedMediaSource::Avi(avi) => {
                if dw_stream_index == MF_SOURCE_READER_FIRST_AUDIO_STREAM {
                    avi.streams
                        .iter()
                        .position(crate::mfplat_avi::AviStreamInfo::is_audio)
                        .ok_or(MF_E_INVALIDSTREAMNUMBER)
                } else if dw_stream_index == MF_SOURCE_READER_FIRST_VIDEO_STREAM {
                    avi.streams
                        .iter()
                        .position(crate::mfplat_avi::AviStreamInfo::is_video)
                        .ok_or(MF_E_INVALIDSTREAMNUMBER)
                } else if avi.streams.get(dw_stream_index as usize).is_some() {
                    Ok(dw_stream_index as usize)
                } else {
                    Err(MF_E_INVALIDSTREAMNUMBER)
                }
            }
            ParsedMediaSource::Mp3(_) | ParsedMediaSource::AdtsAac(_) => {
                if dw_stream_index == 0 || dw_stream_index == MF_SOURCE_READER_FIRST_AUDIO_STREAM {
                    Ok(0)
                } else {
                    Err(MF_E_INVALIDSTREAMNUMBER)
                }
            }
            ParsedMediaSource::AnnexBH264(_) => {
                if dw_stream_index == 0 || dw_stream_index == MF_SOURCE_READER_FIRST_VIDEO_STREAM {
                    Ok(0)
                } else {
                    Err(MF_E_INVALIDSTREAMNUMBER)
                }
            }
        }
    }

    fn container_duration_100ns(&self) -> u64 {
        match &self.source {
            ParsedMediaSource::Wav(wav) => wav.duration_100ns(),
            ParsedMediaSource::CompressedWav(cw) => cw.duration_100ns(),
            ParsedMediaSource::Y4m(y4m) => y4m.duration_100ns(),
            ParsedMediaSource::Mp4(mp4) => mp4.movie_duration_100ns,
            ParsedMediaSource::Ebml(ebml) => ebml.duration_100ns,
            ParsedMediaSource::Flac(flac) => flac.duration_100ns,
            ParsedMediaSource::Ogg(ogg) => ogg.duration_100ns,
            ParsedMediaSource::Avi(avi) => avi.duration_100ns,
            ParsedMediaSource::Mp3(mp3) => mp3.duration_100ns,
            ParsedMediaSource::AdtsAac(aac) => aac.duration_100ns,
            ParsedMediaSource::AnnexBH264(h264) => h264.duration_100ns,
        }
    }

    fn stream_duration_100ns(&self, stream_idx: usize) -> u64 {
        match &self.source {
            ParsedMediaSource::Wav(wav) => wav.duration_100ns(),
            ParsedMediaSource::CompressedWav(cw) => cw.duration_100ns(),
            ParsedMediaSource::Y4m(y4m) => y4m.duration_100ns(),
            ParsedMediaSource::Mp4(mp4) => {
                let dur = mp4.streams[stream_idx].duration_100ns();
                if dur > 0 {
                    dur
                } else {
                    mp4.movie_duration_100ns
                }
            }
            ParsedMediaSource::Ebml(ebml) => {
                let dur = ebml.streams[stream_idx].duration_100ns();
                if dur > 0 {
                    dur
                } else {
                    ebml.duration_100ns
                }
            }
            ParsedMediaSource::Flac(flac) => flac.duration_100ns,
            ParsedMediaSource::Ogg(ogg) => {
                let dur = ogg.streams[stream_idx].duration_100ns();
                if dur > 0 {
                    dur
                } else {
                    ogg.duration_100ns
                }
            }
            ParsedMediaSource::Avi(avi) => {
                let dur = avi.streams[stream_idx].duration_100ns();
                if dur > 0 {
                    dur
                } else {
                    avi.duration_100ns
                }
            }
            ParsedMediaSource::Mp3(mp3) => mp3.duration_100ns,
            ParsedMediaSource::AdtsAac(aac) => aac.duration_100ns,
            ParsedMediaSource::AnnexBH264(h264) => h264.duration_100ns,
        }
    }

    fn build_media_type(
        &self,
        stream_idx: usize,
        use_current: bool,
    ) -> Result<*mut MfComObject, i32> {
        let store = Arc::new(MfAttributesStore::new());
        let (
            current_flac_fmt,
            current_cwav_fmt,
            current_mp3_fmt,
            current_vorbis_fmt,
            current_aac_fmt,
            aac_user_data,
            current_h264_fmt,
            h264_user_data,
            hevc_media_info,
            av1_media_info,
            vp9_media_info,
            current_opus_fmt,
        ) = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let asc_bytes = guard.streams[stream_idx]
                .aac_config
                .as_ref()
                .and_then(|res| res.as_ref().ok())
                .map(|c| c.raw_asc.clone());
            let avcc_bytes = guard.streams[stream_idx]
                .h264_config
                .as_ref()
                .and_then(|res| res.as_ref().ok())
                .map(|c| c.raw.clone());
            let hevc_info = guard.streams[stream_idx].hevc.as_ref().map(|h| {
                if use_current {
                    (h.decoded_fmt, h.native_subtype, h.raw_hvcc.clone())
                } else {
                    (None, MF_VIDEO_FORMAT_HEVC, h.raw_hvcc.clone())
                }
            });
            let av1_info = guard.streams[stream_idx].av1.as_ref().map(|a| {
                if use_current {
                    (a.decoded_fmt, a.raw_av1c.clone())
                } else {
                    (None, a.raw_av1c.clone())
                }
            });
            let vp9_info = guard.streams[stream_idx].vp9.as_ref().map(|v| {
                if use_current {
                    (v.decoded_fmt, v.raw_vpcc.clone())
                } else {
                    (None, v.raw_vpcc.clone())
                }
            });
            if use_current {
                (
                    guard.streams[stream_idx].flac_fmt,
                    guard.streams[stream_idx].compressed_wav_fmt,
                    guard.streams[stream_idx].mp3_fmt,
                    guard.streams[stream_idx].vorbis_fmt,
                    guard.streams[stream_idx].aac_fmt,
                    asc_bytes,
                    guard.streams[stream_idx].h264_fmt,
                    avcc_bytes,
                    hevc_info,
                    av1_info,
                    vp9_info,
                    guard.streams[stream_idx].opus_fmt,
                )
            } else {
                (
                    None, None, None, None, None, asc_bytes, None, avcc_bytes, hevc_info, av1_info,
                    vp9_info, None,
                )
            }
        };
        let hr = match &self.source {
            ParsedMediaSource::Wav(wav) => wav.populate_media_type(&store),
            ParsedMediaSource::CompressedWav(cw) => {
                if use_current {
                    cw.populate_output_media_type(&store, current_cwav_fmt.unwrap_or_default())
                } else {
                    cw.populate_native_media_type(&store)
                }
            }
            ParsedMediaSource::Y4m(y4m) => y4m.populate_media_type(&store),
            ParsedMediaSource::Mp4(mp4) => {
                let st = &mp4.streams[stream_idx];
                match *st {
                    crate::mfplat_demux::DemuxStreamInfo::Audio {
                        subtype,
                        channels,
                        sample_rate,
                        ..
                    } if subtype == MF_AUDIO_FORMAT_AAC => {
                        let fmt = if use_current {
                            current_aac_fmt.unwrap_or(crate::mfplat_aac::AacOutputFormat::NativeAac)
                        } else {
                            crate::mfplat_aac::AacOutputFormat::NativeAac
                        };
                        if fmt == crate::mfplat_aac::AacOutputFormat::NativeAac {
                            let base_hr = st.populate_media_type(&store);
                            if base_hr == S_OK {
                                if let Some(blob) = &aac_user_data {
                                    store.set_blob(MF_MT_USER_DATA, blob)
                                } else {
                                    S_OK
                                }
                            } else {
                                base_hr
                            }
                        } else {
                            crate::mfplat_aac::populate_aac_output_media_type(
                                &store,
                                channels,
                                sample_rate,
                                fmt,
                                None,
                            )
                        }
                    }
                    crate::mfplat_demux::DemuxStreamInfo::Video {
                        subtype,
                        width,
                        height,
                        fps_num,
                        fps_den,
                        ..
                    } if subtype == MF_VIDEO_FORMAT_H264 => {
                        let fmt = if use_current {
                            current_h264_fmt
                                .unwrap_or(crate::mfplat_h264::H264OutputFormat::NativeH264)
                        } else {
                            crate::mfplat_h264::H264OutputFormat::NativeH264
                        };
                        crate::mfplat_h264::populate_h264_output_media_type(
                            &store,
                            width,
                            height,
                            fps_num,
                            fps_den,
                            fmt,
                            if fmt == crate::mfplat_h264::H264OutputFormat::NativeH264 {
                                h264_user_data.as_deref()
                            } else {
                                None
                            },
                        )
                    }
                    crate::mfplat_demux::DemuxStreamInfo::Video {
                        subtype,
                        width,
                        height,
                        fps_num,
                        fps_den,
                        ..
                    } if subtype == MF_VIDEO_FORMAT_HEVC => {
                        let (decoded_fmt, native_sub, raw_hvcc) =
                            hevc_media_info.unwrap_or((None, MF_VIDEO_FORMAT_HEVC, None));
                        if let Some(fmt) = decoded_fmt {
                            crate::mfplat_h264::populate_h264_output_media_type(
                                &store, width, height, fps_num, fps_den, fmt, None,
                            )
                        } else {
                            let mut hr = st.populate_media_type(&store);
                            if hr == S_OK && native_sub != MF_VIDEO_FORMAT_HEVC {
                                hr = store.set_guid(MF_MT_SUBTYPE, native_sub);
                            }
                            if hr == S_OK {
                                if let Some(blob) = raw_hvcc.as_deref() {
                                    if !blob.is_empty() {
                                        hr = store.set_blob(MF_MT_USER_DATA, blob);
                                    }
                                }
                            }
                            hr
                        }
                    }
                    crate::mfplat_demux::DemuxStreamInfo::Video {
                        subtype,
                        width,
                        height,
                        fps_num,
                        fps_den,
                        ..
                    } if subtype == MF_VIDEO_FORMAT_AV01 => {
                        let (decoded_fmt, raw_av1c) = av1_media_info.unwrap_or((None, None));
                        if let Some(fmt) = decoded_fmt {
                            crate::mfplat_h264::populate_h264_output_media_type(
                                &store, width, height, fps_num, fps_den, fmt, None,
                            )
                        } else {
                            let mut hr = st.populate_media_type(&store);
                            if hr == S_OK {
                                if let Some(blob) = raw_av1c.as_deref() {
                                    if !blob.is_empty() {
                                        hr = store.set_blob(MF_MT_USER_DATA, blob);
                                    }
                                }
                            }
                            hr
                        }
                    }
                    crate::mfplat_demux::DemuxStreamInfo::Video {
                        subtype,
                        width,
                        height,
                        fps_num,
                        fps_den,
                        ..
                    } if subtype == MF_VIDEO_FORMAT_VP90 => {
                        let (decoded_fmt, raw_vpcc) = vp9_media_info.unwrap_or((None, None));
                        if let Some(fmt) = decoded_fmt {
                            crate::mfplat_h264::populate_h264_output_media_type(
                                &store, width, height, fps_num, fps_den, fmt, None,
                            )
                        } else {
                            let mut hr = st.populate_media_type(&store);
                            if hr == S_OK {
                                if let Some(blob) = raw_vpcc.as_deref() {
                                    if !blob.is_empty() {
                                        hr = store.set_blob(MF_MT_USER_DATA, blob);
                                    }
                                }
                            }
                            hr
                        }
                    }
                    _ => st.populate_media_type(&store),
                }
            }
            ParsedMediaSource::Ebml(ebml) => {
                let st = &ebml.streams[stream_idx];
                match st {
                    crate::mfplat_ebml::EbmlStreamInfo::Audio {
                        subtype,
                        channels,
                        codec_private,
                        ..
                    } if *subtype == crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS => {
                        let fmt = if use_current {
                            current_opus_fmt.unwrap_or(mfplat_opus::OpusOutputFormat::NativeOpus)
                        } else {
                            mfplat_opus::OpusOutputFormat::NativeOpus
                        };
                        fmt.populate_media_type(&store, *channels, codec_private)
                    }
                    crate::mfplat_ebml::EbmlStreamInfo::Video {
                        subtype,
                        width,
                        height,
                        fps_num,
                        fps_den,
                        ..
                    } if *subtype == MF_VIDEO_FORMAT_AV01 => {
                        let (decoded_fmt, raw_av1c) = av1_media_info.unwrap_or((None, None));
                        if let Some(fmt) = decoded_fmt {
                            crate::mfplat_h264::populate_h264_output_media_type(
                                &store, *width, *height, *fps_num, *fps_den, fmt, None,
                            )
                        } else {
                            let mut hr = st.populate_media_type(&store);
                            if hr == S_OK {
                                if let Some(blob) = raw_av1c.as_deref() {
                                    if !blob.is_empty() {
                                        hr = store.set_blob(MF_MT_USER_DATA, blob);
                                    }
                                }
                            }
                            hr
                        }
                    }
                    crate::mfplat_ebml::EbmlStreamInfo::Video {
                        subtype,
                        width,
                        height,
                        fps_num,
                        fps_den,
                        ..
                    } if *subtype == MF_VIDEO_FORMAT_VP90 => {
                        let (decoded_fmt, raw_vpcc) = vp9_media_info.unwrap_or((None, None));
                        if let Some(fmt) = decoded_fmt {
                            crate::mfplat_h264::populate_h264_output_media_type(
                                &store, *width, *height, *fps_num, *fps_den, fmt, None,
                            )
                        } else {
                            let mut hr = st.populate_media_type(&store);
                            if hr == S_OK {
                                if let Some(blob) = raw_vpcc.as_deref() {
                                    if !blob.is_empty() {
                                        hr = store.set_blob(MF_MT_USER_DATA, blob);
                                    }
                                }
                            }
                            hr
                        }
                    }
                    _ => st.populate_media_type(&store),
                }
            }
            ParsedMediaSource::Flac(flac) => {
                let fmt = current_flac_fmt.unwrap_or_else(|| {
                    crate::mfplat_ogg_flac::FlacOutputFormat::default_for_bps(
                        flac.info.bits_per_sample,
                    )
                });
                flac.populate_media_type(&store, fmt)
            }
            ParsedMediaSource::Ogg(ogg) => {
                let st = &ogg.streams[stream_idx];
                if let crate::mfplat_ogg_flac::OggStreamInfo::CompressedAudio {
                    subtype,
                    channels,
                    header_data,
                    ..
                } = st
                {
                    if *subtype == crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS {
                        let fmt = if use_current {
                            current_opus_fmt.unwrap_or(mfplat_opus::OpusOutputFormat::NativeOpus)
                        } else {
                            mfplat_opus::OpusOutputFormat::NativeOpus
                        };
                        let hr = fmt.populate_media_type(&store, *channels, header_data);
                        if hr != S_OK {
                            return Err(hr);
                        }
                        return Ok(alloc_mf_com(
                            MfComPayload::MediaType(store),
                            self.tracker.clone(),
                        ));
                    }
                }
                let fmt =
                    current_flac_fmt.unwrap_or(crate::mfplat_ogg_flac::FlacOutputFormat::Pcm16);
                let vorbis_fmt = if use_current {
                    current_vorbis_fmt.unwrap_or(crate::mfplat_vorbis::VorbisOutputFormat::Pcm16)
                } else {
                    crate::mfplat_vorbis::VorbisOutputFormat::NativeVorbis
                };
                st.populate_media_type(&store, fmt, vorbis_fmt)
            }
            ParsedMediaSource::Avi(avi) => avi.streams[stream_idx].populate_media_type(
                &store,
                use_current,
                current_cwav_fmt.unwrap_or_default(),
            ),
            ParsedMediaSource::Mp3(mp3) => {
                mp3.populate_media_type(&store, current_mp3_fmt.unwrap_or_default())
            }
            ParsedMediaSource::AdtsAac(aac) => {
                let fmt = if use_current {
                    current_aac_fmt.unwrap_or(crate::mfplat_aac::AacOutputFormat::Pcm16)
                } else {
                    crate::mfplat_aac::AacOutputFormat::NativeAac
                };
                aac.populate_media_type(&store, fmt)
            }
            ParsedMediaSource::AnnexBH264(h264) => {
                let fmt = if use_current {
                    current_h264_fmt.unwrap_or(crate::mfplat_h264::H264OutputFormat::NativeH264)
                } else {
                    crate::mfplat_h264::H264OutputFormat::NativeH264
                };
                h264.populate_media_type(&store, fmt)
            }
        };
        if hr != S_OK {
            return Err(hr);
        }
        Ok(alloc_mf_com(
            MfComPayload::MediaType(store),
            self.tracker.clone(),
        ))
    }

    fn validate_set_media_type(&self, stream_idx: usize, store: &MfAttributesStore) -> i32 {
        match &self.source {
            ParsedMediaSource::Wav(wav) => {
                if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
                    if major != MF_MEDIA_TYPE_AUDIO {
                        return MF_E_INVALIDMEDIATYPE;
                    }
                }
                if let Ok(subtype) = store.get_guid(MF_MT_SUBTYPE) {
                    if subtype != wav.format.subtype_guid() {
                        return MF_E_TOPO_CODEC_NOT_FOUND;
                    }
                }
                if let Ok(ch) = store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
                    if ch != u32::from(wav.channels) {
                        return MF_E_INVALIDMEDIATYPE;
                    }
                }
                if let Ok(rate) = store.get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND) {
                    if rate != wav.sample_rate {
                        return MF_E_INVALIDMEDIATYPE;
                    }
                }
                if let Ok(bits) = store.get_u32(MF_MT_AUDIO_BITS_PER_SAMPLE) {
                    if bits != u32::from(wav.bits_per_sample) {
                        return MF_E_INVALIDMEDIATYPE;
                    }
                }
                S_OK
            }
            ParsedMediaSource::CompressedWav(cw) => {
                match crate::mfplat_adpcm::CompressedWavOutputFormat::validate_media_type(
                    store,
                    cw.channels,
                    cw.sample_rate,
                ) {
                    Ok(fmt) => {
                        self.inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .streams[stream_idx]
                            .compressed_wav_fmt = Some(fmt);
                        S_OK
                    }
                    Err(hr) => hr,
                }
            }
            ParsedMediaSource::Y4m(y4m) => {
                if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
                    if major != MF_MEDIA_TYPE_VIDEO {
                        return MF_E_INVALIDMEDIATYPE;
                    }
                }
                if let Ok(subtype) = store.get_guid(MF_MT_SUBTYPE) {
                    if subtype != MF_VIDEO_FORMAT_I420 {
                        return MF_E_TOPO_CODEC_NOT_FOUND;
                    }
                }
                if let Ok(sz) = store.get_u64(MF_MT_FRAME_SIZE) {
                    let expected = (u64::from(y4m.width) << 32) | u64::from(y4m.height);
                    if sz != expected {
                        return MF_E_INVALIDMEDIATYPE;
                    }
                }
                S_OK
            }
            ParsedMediaSource::Mp4(mp4) => {
                let stream = &mp4.streams[stream_idx];
                if let crate::mfplat_demux::DemuxStreamInfo::Audio {
                    subtype,
                    channels,
                    sample_rate,
                    ..
                } = *stream
                {
                    if subtype == MF_AUDIO_FORMAT_AAC {
                        let fmt = crate::mfplat_aac::AacOutputFormat::validate_media_type(
                            store,
                            channels,
                            sample_rate,
                        );
                        return match fmt {
                            Ok(f) => {
                                let mut g = self
                                    .inner
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if f != crate::mfplat_aac::AacOutputFormat::NativeAac {
                                    if let Some(Err(hr)) = g.streams[stream_idx].aac_config {
                                        return hr;
                                    }
                                    if g.streams[stream_idx].aac_config.is_none() {
                                        return MF_E_TOPO_CODEC_NOT_FOUND;
                                    }
                                }
                                g.streams[stream_idx].aac_fmt = Some(f);
                                g.streams[stream_idx].aac_decoder = None;
                                S_OK
                            }
                            Err(hr) => hr,
                        };
                    }
                }
                if let crate::mfplat_demux::DemuxStreamInfo::Video {
                    subtype,
                    width,
                    height,
                    ..
                } = *stream
                {
                    if subtype == MF_VIDEO_FORMAT_HEVC {
                        if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
                            if major != MF_MEDIA_TYPE_VIDEO {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                        }
                        if width > 0 && height > 0 {
                            if let Ok(sz) = store.get_u64(MF_MT_FRAME_SIZE) {
                                let expected = (u64::from(width) << 32) | u64::from(height);
                                if sz != expected {
                                    return MF_E_INVALIDMEDIATYPE;
                                }
                            }
                        }
                        let req_sub = store
                            .get_guid(MF_MT_SUBTYPE)
                            .unwrap_or(MF_VIDEO_FORMAT_NV12);
                        let (decoded_fmt, native_sub) = if req_sub == MF_VIDEO_FORMAT_HEVC
                            || req_sub == crate::mfplat_mft::MF_VIDEO_FORMAT_HVC1
                        {
                            (None, req_sub)
                        } else if let Some(f) =
                            crate::mfplat_h264::H264OutputFormat::from_subtype(req_sub)
                        {
                            if f == crate::mfplat_h264::H264OutputFormat::NativeH264 {
                                return MF_E_TOPO_CODEC_NOT_FOUND;
                            }
                            (Some(f), MF_VIDEO_FORMAT_HEVC)
                        } else {
                            return MF_E_TOPO_CODEC_NOT_FOUND;
                        };
                        let mut g = self
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let Some(hevc) = g.streams[stream_idx].hevc.as_deref_mut() else {
                            return MF_E_TOPO_CODEC_NOT_FOUND;
                        };
                        if decoded_fmt.is_some() {
                            if let Some(Err(hr)) = hevc.config {
                                return hr;
                            }
                            if hevc.config.is_none() {
                                return MF_E_TOPO_CODEC_NOT_FOUND;
                            }
                        }
                        hevc.decoded_fmt = decoded_fmt;
                        hevc.native_subtype = native_sub;
                        hevc.reset_decoder();
                        return S_OK;
                    }
                    if subtype == MF_VIDEO_FORMAT_AV01 {
                        if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
                            if major != MF_MEDIA_TYPE_VIDEO {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                        }
                        if width > 0 && height > 0 {
                            if let Ok(sz) = store.get_u64(MF_MT_FRAME_SIZE) {
                                let expected = (u64::from(width) << 32) | u64::from(height);
                                if sz != expected {
                                    return MF_E_INVALIDMEDIATYPE;
                                }
                            }
                        }
                        let req_sub = store
                            .get_guid(MF_MT_SUBTYPE)
                            .unwrap_or(MF_VIDEO_FORMAT_NV12);
                        let decoded_fmt = if req_sub == MF_VIDEO_FORMAT_AV01 {
                            None
                        } else if let Some(f) =
                            crate::mfplat_h264::H264OutputFormat::from_subtype(req_sub)
                        {
                            if f == crate::mfplat_h264::H264OutputFormat::NativeH264 {
                                return MF_E_TOPO_CODEC_NOT_FOUND;
                            }
                            Some(f)
                        } else {
                            return MF_E_TOPO_CODEC_NOT_FOUND;
                        };
                        let mut g = self
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let Some(av1) = g.streams[stream_idx].av1.as_deref_mut() else {
                            return MF_E_TOPO_CODEC_NOT_FOUND;
                        };
                        av1.decoded_fmt = decoded_fmt;
                        av1.reset_decoder();
                        return S_OK;
                    }
                    if subtype == MF_VIDEO_FORMAT_VP90 {
                        if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
                            if major != MF_MEDIA_TYPE_VIDEO {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                        }
                        if width > 0 && height > 0 {
                            if let Ok(sz) = store.get_u64(MF_MT_FRAME_SIZE) {
                                let expected = (u64::from(width) << 32) | u64::from(height);
                                if sz != expected {
                                    return MF_E_INVALIDMEDIATYPE;
                                }
                            }
                        }
                        let req_sub = store
                            .get_guid(MF_MT_SUBTYPE)
                            .unwrap_or(MF_VIDEO_FORMAT_NV12);
                        let decoded_fmt = if req_sub == MF_VIDEO_FORMAT_VP90 {
                            None
                        } else if let Some(f) =
                            crate::mfplat_h264::H264OutputFormat::from_subtype(req_sub)
                        {
                            if f == crate::mfplat_h264::H264OutputFormat::NativeH264 {
                                return MF_E_TOPO_CODEC_NOT_FOUND;
                            }
                            Some(f)
                        } else {
                            return MF_E_TOPO_CODEC_NOT_FOUND;
                        };
                        let mut g = self
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let Some(vp9) = g.streams[stream_idx].vp9.as_deref_mut() else {
                            return MF_E_TOPO_CODEC_NOT_FOUND;
                        };
                        vp9.decoded_fmt = decoded_fmt;
                        vp9.reset_decoder();
                        return S_OK;
                    }
                    if subtype == MF_VIDEO_FORMAT_H264 {
                        let fmt = crate::mfplat_h264::H264OutputFormat::validate_media_type(
                            store, width, height,
                        );
                        return match fmt {
                            Ok(f) => {
                                let mut g = self
                                    .inner
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if f != crate::mfplat_h264::H264OutputFormat::NativeH264 {
                                    if let Some(Err(hr)) = g.streams[stream_idx].h264_config {
                                        return hr;
                                    }
                                    if g.streams[stream_idx].h264_config.is_none() {
                                        return MF_E_TOPO_CODEC_NOT_FOUND;
                                    }
                                }
                                g.streams[stream_idx].h264_fmt = Some(f);
                                g.streams[stream_idx].h264_decoder = None;
                                S_OK
                            }
                            Err(hr) => hr,
                        };
                    }
                }
                if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
                    if major != stream.major_type() {
                        return MF_E_INVALIDMEDIATYPE;
                    }
                }
                if let Ok(subtype) = store.get_guid(MF_MT_SUBTYPE) {
                    if subtype != stream.subtype() {
                        return MF_E_TOPO_CODEC_NOT_FOUND;
                    }
                }
                match *stream {
                    crate::mfplat_demux::DemuxStreamInfo::Video { width, height, .. } => {
                        if let Ok(sz) = store.get_u64(MF_MT_FRAME_SIZE) {
                            let expected = (u64::from(width) << 32) | u64::from(height);
                            if sz != expected {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                        }
                    }
                    crate::mfplat_demux::DemuxStreamInfo::Audio {
                        channels,
                        sample_rate,
                        ..
                    } => {
                        if let Ok(ch) = store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
                            if ch != u32::from(channels) {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                        }
                        if let Ok(rate) = store.get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND) {
                            if rate != sample_rate {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                        }
                    }
                }
                S_OK
            }
            ParsedMediaSource::Ebml(ebml) => {
                let stream = &ebml.streams[stream_idx];
                if let crate::mfplat_ebml::EbmlStreamInfo::Audio {
                    subtype, channels, ..
                } = *stream
                {
                    if subtype == crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS {
                        return match mfplat_opus::OpusOutputFormat::validate_media_type(
                            store, channels,
                        ) {
                            Ok(fmt) => {
                                let mut g = self
                                    .inner
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                g.streams[stream_idx].opus_fmt = Some(fmt);
                                g.streams[stream_idx].opus_decoder = None;
                                S_OK
                            }
                            Err(hr) => hr,
                        };
                    }
                }
                if let crate::mfplat_ebml::EbmlStreamInfo::Video {
                    subtype,
                    width,
                    height,
                    ..
                } = *stream
                {
                    if subtype == MF_VIDEO_FORMAT_AV01 {
                        if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
                            if major != MF_MEDIA_TYPE_VIDEO {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                        }
                        if width > 0 && height > 0 {
                            if let Ok(sz) = store.get_u64(MF_MT_FRAME_SIZE) {
                                let expected = (u64::from(width) << 32) | u64::from(height);
                                if sz != expected {
                                    return MF_E_INVALIDMEDIATYPE;
                                }
                            }
                        }
                        let req_sub = store
                            .get_guid(MF_MT_SUBTYPE)
                            .unwrap_or(MF_VIDEO_FORMAT_NV12);
                        let decoded_fmt = if req_sub == MF_VIDEO_FORMAT_AV01 {
                            None
                        } else if let Some(f) =
                            crate::mfplat_h264::H264OutputFormat::from_subtype(req_sub)
                        {
                            if f == crate::mfplat_h264::H264OutputFormat::NativeH264 {
                                return MF_E_TOPO_CODEC_NOT_FOUND;
                            }
                            Some(f)
                        } else {
                            return MF_E_TOPO_CODEC_NOT_FOUND;
                        };
                        let mut g = self
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let Some(av1) = g.streams[stream_idx].av1.as_deref_mut() else {
                            return MF_E_TOPO_CODEC_NOT_FOUND;
                        };
                        av1.decoded_fmt = decoded_fmt;
                        av1.reset_decoder();
                        return S_OK;
                    }
                    if subtype == MF_VIDEO_FORMAT_VP90 {
                        if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
                            if major != MF_MEDIA_TYPE_VIDEO {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                        }
                        if width > 0 && height > 0 {
                            if let Ok(sz) = store.get_u64(MF_MT_FRAME_SIZE) {
                                let expected = (u64::from(width) << 32) | u64::from(height);
                                if sz != expected {
                                    return MF_E_INVALIDMEDIATYPE;
                                }
                            }
                        }
                        let req_sub = store
                            .get_guid(MF_MT_SUBTYPE)
                            .unwrap_or(MF_VIDEO_FORMAT_NV12);
                        let decoded_fmt = if req_sub == MF_VIDEO_FORMAT_VP90 {
                            None
                        } else if let Some(f) =
                            crate::mfplat_h264::H264OutputFormat::from_subtype(req_sub)
                        {
                            if f == crate::mfplat_h264::H264OutputFormat::NativeH264 {
                                return MF_E_TOPO_CODEC_NOT_FOUND;
                            }
                            Some(f)
                        } else {
                            return MF_E_TOPO_CODEC_NOT_FOUND;
                        };
                        let mut g = self
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let Some(vp9) = g.streams[stream_idx].vp9.as_deref_mut() else {
                            return MF_E_TOPO_CODEC_NOT_FOUND;
                        };
                        vp9.decoded_fmt = decoded_fmt;
                        vp9.reset_decoder();
                        return S_OK;
                    }
                }
                if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
                    if major != stream.major_type() {
                        return MF_E_INVALIDMEDIATYPE;
                    }
                }
                if let Ok(subtype) = store.get_guid(MF_MT_SUBTYPE) {
                    if subtype != stream.subtype() {
                        return MF_E_TOPO_CODEC_NOT_FOUND;
                    }
                }
                match *stream {
                    crate::mfplat_ebml::EbmlStreamInfo::Video { width, height, .. } => {
                        if let Ok(sz) = store.get_u64(MF_MT_FRAME_SIZE) {
                            let expected = (u64::from(width) << 32) | u64::from(height);
                            if sz != expected {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                        }
                    }
                    crate::mfplat_ebml::EbmlStreamInfo::Audio {
                        channels,
                        sample_rate,
                        bits_per_sample,
                        ..
                    } => {
                        if let Ok(ch) = store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
                            if ch != u32::from(channels) {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                        }
                        if let Ok(rate) = store.get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND) {
                            if rate != sample_rate {
                                return MF_E_INVALIDMEDIATYPE;
                            }
                        }
                        if bits_per_sample > 0 {
                            if let Ok(bits) = store.get_u32(MF_MT_AUDIO_BITS_PER_SAMPLE) {
                                if bits != u32::from(bits_per_sample) {
                                    return MF_E_INVALIDMEDIATYPE;
                                }
                            }
                        }
                    }
                }
                S_OK
            }
            ParsedMediaSource::Flac(flac) => {
                match crate::mfplat_ogg_flac::FlacOutputFormat::validate_media_type(
                    store,
                    flac.info.channels,
                    flac.info.sample_rate,
                ) {
                    Ok(fmt) => {
                        self.inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .streams[stream_idx]
                            .flac_fmt = Some(fmt);
                        S_OK
                    }
                    Err(hr) => hr,
                }
            }
            ParsedMediaSource::Ogg(ogg) => {
                if let crate::mfplat_ogg_flac::OggStreamInfo::CompressedAudio {
                    subtype,
                    channels,
                    ..
                } = &ogg.streams[stream_idx]
                {
                    if *subtype == crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS {
                        return match mfplat_opus::OpusOutputFormat::validate_media_type(
                            store, *channels,
                        ) {
                            Ok(fmt) => {
                                let mut g = self
                                    .inner
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                g.streams[stream_idx].opus_fmt = Some(fmt);
                                g.streams[stream_idx].opus_decoder = None;
                                S_OK
                            }
                            Err(hr) => hr,
                        };
                    }
                }
                match ogg.streams[stream_idx].validate_set_media_type(store) {
                    Ok(crate::mfplat_ogg_flac::OggMediaTypeUpdate::None) => S_OK,
                    Ok(crate::mfplat_ogg_flac::OggMediaTypeUpdate::Flac(fmt)) => {
                        self.inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .streams[stream_idx]
                            .flac_fmt = Some(fmt);
                        S_OK
                    }
                    Ok(crate::mfplat_ogg_flac::OggMediaTypeUpdate::Vorbis(fmt)) => {
                        let mut g = self
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g.streams[stream_idx].vorbis_fmt = Some(fmt);
                        g.streams[stream_idx].vorbis_decoder = None;
                        S_OK
                    }
                    Err(hr) => hr,
                }
            }
            ParsedMediaSource::Avi(avi) => {
                match avi.streams[stream_idx].validate_set_media_type(store) {
                    Ok(maybe_fmt) => {
                        if let Some(fmt) = maybe_fmt {
                            self.inner
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .streams[stream_idx]
                                .compressed_wav_fmt = Some(fmt);
                        }
                        S_OK
                    }
                    Err(hr) => hr,
                }
            }
            ParsedMediaSource::Mp3(mp3) => {
                match crate::mfplat_mp3::Mp3OutputFormat::validate_media_type(
                    store,
                    mp3.channels,
                    mp3.sample_rate,
                ) {
                    Ok(fmt) => {
                        self.inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .streams[stream_idx]
                            .mp3_fmt = Some(fmt);
                        S_OK
                    }
                    Err(hr) => hr,
                }
            }
            ParsedMediaSource::AdtsAac(aac) => {
                match crate::mfplat_aac::AacOutputFormat::validate_media_type(
                    store,
                    aac.config.channels,
                    aac.config.sample_rate,
                ) {
                    Ok(fmt) => {
                        let mut g = self
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g.streams[stream_idx].aac_fmt = Some(fmt);
                        g.streams[stream_idx].aac_decoder = None;
                        S_OK
                    }
                    Err(hr) => hr,
                }
            }
            ParsedMediaSource::AnnexBH264(h264) => {
                match crate::mfplat_h264::H264OutputFormat::validate_media_type(
                    store,
                    h264.width,
                    h264.height,
                ) {
                    Ok(fmt) => {
                        let mut g = self
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g.streams[stream_idx].h264_fmt = Some(fmt);
                        g.streams[stream_idx].h264_decoder = None;
                        S_OK
                    }
                    Err(hr) => hr,
                }
            }
        }
    }

    fn seek_to_100ns(&self, pos_100ns: i64) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &self.source {
            ParsedMediaSource::Wav(wav) => {
                let target_frame =
                    ((pos_100ns as u128 * u128::from(wav.sample_rate)) / 10_000_000u128) as usize;
                guard.streams[0].cursor = target_frame.min(wav.total_frames);
            }
            ParsedMediaSource::CompressedWav(cw) => {
                guard.streams[0].cursor = cw.seek_cursor(pos_100ns);
            }
            ParsedMediaSource::Y4m(y4m) => {
                if y4m.frame_offsets.is_empty() || (pos_100ns as u64) >= y4m.duration_100ns() {
                    guard.streams[0].cursor = y4m.frame_offsets.len();
                } else {
                    let count = y4m.frame_offsets.len();
                    let mut lo = 0usize;
                    let mut hi = count;
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        if y4m.frame_timestamp_100ns(mid) <= pos_100ns {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    guard.streams[0].cursor = lo.saturating_sub(1);
                }
            }
            ParsedMediaSource::Mp4(mp4) => {
                for (idx, stream) in mp4.streams.iter().enumerate() {
                    let samples = stream.samples();
                    let dur = self.stream_duration_100ns(idx);
                    let target = if samples.is_empty() || (dur > 0 && (pos_100ns as u64) >= dur) {
                        samples.len()
                    } else if pos_100ns == 0 {
                        0
                    } else {
                        samples
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(_, s)| s.is_keyframe && s.timestamp_100ns <= pos_100ns)
                            .map_or(0, |(i, _)| i)
                    };
                    guard.streams[idx].cursor = target;
                    guard.streams[idx].aac_decoder = None;
                    guard.streams[idx].h264_decoder = None;
                    if let Some(hevc) = guard.streams[idx].hevc.as_deref_mut() {
                        hevc.reset_decoder();
                    }
                    if let Some(av1) = guard.streams[idx].av1.as_deref_mut() {
                        av1.reset_decoder();
                    }
                    if let Some(vp9) = guard.streams[idx].vp9.as_deref_mut() {
                        vp9.reset_decoder();
                    }
                }
            }
            ParsedMediaSource::Ebml(ebml) => {
                for (idx, stream) in ebml.streams.iter().enumerate() {
                    let samples = stream.samples();
                    let dur = self.stream_duration_100ns(idx);
                    let target = if samples.is_empty() || (dur > 0 && (pos_100ns as u64) >= dur) {
                        samples.len()
                    } else if pos_100ns == 0 {
                        0
                    } else {
                        samples
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(_, s)| s.is_keyframe && s.timestamp_100ns <= pos_100ns)
                            .map_or(0, |(i, _)| i)
                    };
                    guard.streams[idx].cursor = target;
                    guard.streams[idx].aac_decoder = None;
                    guard.streams[idx].opus_decoder = None;
                    if let Some(av1) = guard.streams[idx].av1.as_deref_mut() {
                        av1.reset_decoder();
                    }
                    if let Some(vp9) = guard.streams[idx].vp9.as_deref_mut() {
                        vp9.reset_decoder();
                    }
                }
            }
            ParsedMediaSource::Flac(flac) => {
                guard.streams[0].cursor = flac.seek_frame(pos_100ns);
            }
            ParsedMediaSource::Ogg(ogg) => {
                for (idx, stream) in ogg.streams.iter().enumerate() {
                    guard.streams[idx].cursor = stream.seek_cursor(pos_100ns);
                    guard.streams[idx].vorbis_decoder = None;
                    guard.streams[idx].opus_decoder = None;
                }
            }
            ParsedMediaSource::Avi(avi) => {
                for (idx, stream) in avi.streams.iter().enumerate() {
                    guard.streams[idx].cursor = stream.seek_cursor(pos_100ns);
                }
            }
            ParsedMediaSource::Mp3(mp3) => {
                guard.streams[0].cursor = mp3.seek_frame(pos_100ns);
                guard.streams[0].mp3_decoder = None;
            }
            ParsedMediaSource::AdtsAac(aac) => {
                guard.streams[0].cursor = aac.seek_frame(pos_100ns);
                guard.streams[0].aac_decoder = None;
            }
            ParsedMediaSource::AnnexBH264(h264) => {
                guard.streams[0].cursor = h264.seek_frame(pos_100ns);
                guard.streams[0].h264_decoder = None;
            }
        }
    }

    fn next_sample_timestamp(&self, stream_idx: usize, cursor: usize) -> Option<i64> {
        match &self.source {
            ParsedMediaSource::Wav(wav) => {
                if cursor >= wav.total_frames {
                    None
                } else {
                    Some(((cursor as u128 * 10_000_000u128) / u128::from(wav.sample_rate)) as i64)
                }
            }
            ParsedMediaSource::CompressedWav(cw) => cw.sample_timestamp_100ns(cursor),
            ParsedMediaSource::Y4m(y4m) => {
                if cursor >= y4m.frame_offsets.len() {
                    None
                } else {
                    Some(y4m.frame_timestamp_100ns(cursor))
                }
            }
            ParsedMediaSource::Mp4(mp4) => mp4.streams[stream_idx]
                .samples()
                .get(cursor)
                .map(|s| s.timestamp_100ns),
            ParsedMediaSource::Ebml(ebml) => ebml.streams[stream_idx]
                .samples()
                .get(cursor)
                .map(|s| s.timestamp_100ns),
            ParsedMediaSource::Flac(flac) => flac.frames.get(cursor).map(|f| f.timestamp_100ns),
            ParsedMediaSource::Ogg(ogg) => ogg.streams[stream_idx].sample_timestamp_100ns(cursor),
            ParsedMediaSource::Avi(avi) => avi.streams[stream_idx].sample_timestamp_100ns(cursor),
            ParsedMediaSource::Mp3(mp3) => mp3.frames.get(cursor).map(|f| f.timestamp_100ns),
            ParsedMediaSource::AdtsAac(aac) => aac.frames.get(cursor).map(|f| f.timestamp_100ns),
            ParsedMediaSource::AnnexBH264(h264) => {
                h264.access_units.get(cursor).map(|a| a.timestamp_100ns)
            }
        }
    }
}

fn saturating_dec(counter: &AtomicU32) -> u32 {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        let next = cur.saturating_sub(1);
        match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return next,
            Err(actual) => cur = actual,
        }
    }
}

/// Process-wide Media Foundation lifecycle state used by Win64 ABI exports.
#[must_use]
pub fn default_mf_platform() -> &'static MfPlatformState {
    default_os_ext().mfplat.platform()
}

// ---- Win64 COM Object Wrapper ----

#[derive(Clone)]
pub(crate) enum MfComPayload {
    Attributes(Arc<MfAttributesStore>),
    MediaType(Arc<MfAttributesStore>),
    MediaBuffer(Arc<MfMediaBufferState>),
    Sample(Arc<MfSampleState>),
    ByteStream(Arc<MfByteStreamState>),
    SourceReader(Arc<MfSourceReaderState>),
    Activate(Arc<crate::mfplat_mft::MfActivateState>),
    Transform(Arc<crate::mfplat_mft::MfTransformState>),
    SinkWriter(Arc<crate::mfplat_mft::MfSinkWriterState>),
    MediaSink(Arc<crate::mfplat_mft::MfMediaSinkState>),
}

/// Binary Win64 COM object wrapper for Media Foundation interfaces whose first field is `lpVtbl`.
#[repr(C)]
pub struct MfComObject {
    pub lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    payload: MfComPayload,
    tracker: Option<Arc<MfComTracker>>,
}

impl std::fmt::Debug for MfComObject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MfComObject")
            .field("ref_count", &self.ref_count.load(Ordering::Relaxed))
            .finish()
    }
}

impl MfComObject {
    /// Current `IUnknown` reference count (diagnostic helper for tests).
    #[must_use]
    pub fn current_ref_count(&self) -> u32 {
        self.ref_count.load(Ordering::Acquire)
    }

    /// Borrows the underlying [`MfAttributesStore`] for `IMFAttributes`, `IMFMediaType`, `IMFSample`, or `IMFActivate`.
    #[must_use]
    pub fn as_attributes_store(&self) -> Option<&Arc<MfAttributesStore>> {
        match &self.payload {
            MfComPayload::Attributes(s) | MfComPayload::MediaType(s) => Some(s),
            MfComPayload::Sample(s) => Some(s.attributes()),
            MfComPayload::Activate(a) => Some(a.attributes()),
            MfComPayload::MediaBuffer(_)
            | MfComPayload::ByteStream(_)
            | MfComPayload::SourceReader(_)
            | MfComPayload::Transform(_)
            | MfComPayload::SinkWriter(_)
            | MfComPayload::MediaSink(_) => None,
        }
    }

    pub(crate) fn payload(&self) -> &MfComPayload {
        &self.payload
    }

    /// Borrows the underlying [`MfMediaBufferState`] for `IMFMediaBuffer`.
    #[must_use]
    pub fn as_media_buffer(&self) -> Option<&Arc<MfMediaBufferState>> {
        match &self.payload {
            MfComPayload::MediaBuffer(b) => Some(b),
            _ => None,
        }
    }

    /// Borrows the underlying [`MfSampleState`] for `IMFSample`.
    #[must_use]
    pub fn as_sample(&self) -> Option<&Arc<MfSampleState>> {
        match &self.payload {
            MfComPayload::Sample(s) => Some(s),
            _ => None,
        }
    }

    fn try_bump_ref(&self) -> bool {
        let mut cur = self.ref_count.load(Ordering::Acquire);
        while cur > 0 {
            match self.ref_count.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
        false
    }
}

impl Drop for MfComObject {
    fn drop(&mut self) {
        self.magic = 0;
        if let Some(reg) = self.tracker.take() {
            reg.remove(self as *const Self as usize);
        }
    }
}

fn vtable_for_payload(payload: &MfComPayload) -> *const *const c_void {
    match payload {
        MfComPayload::Attributes(_) => VTBL_IMF_ATTRIBUTES.0.as_ptr(),
        MfComPayload::MediaType(_) => VTBL_IMF_MEDIA_TYPE.0.as_ptr(),
        MfComPayload::MediaBuffer(_) => VTBL_IMF_MEDIA_BUFFER.0.as_ptr(),
        MfComPayload::Sample(_) => VTBL_IMF_SAMPLE.0.as_ptr(),
        MfComPayload::ByteStream(_) => VTBL_IMF_BYTE_STREAM.0.as_ptr(),
        MfComPayload::SourceReader(_) => VTBL_IMF_SOURCE_READER.0.as_ptr(),
        MfComPayload::Activate(_) => crate::mfplat_mft::vtbl_imf_activate(),
        MfComPayload::Transform(_) => crate::mfplat_mft::vtbl_imf_transform(),
        MfComPayload::SinkWriter(_) => crate::mfplat_mft::vtbl_imf_sink_writer(),
        MfComPayload::MediaSink(_) => crate::mfplat_mft::vtbl_imf_media_sink(),
    }
}

pub(crate) fn alloc_mf_com(
    payload: MfComPayload,
    tracker: Option<Arc<MfComTracker>>,
) -> *mut MfComObject {
    let lp_vtbl = vtable_for_payload(&payload);
    let ptr = Box::into_raw(Box::new(MfComObject {
        lp_vtbl,
        magic: MF_COM_MAGIC,
        ref_count: AtomicU32::new(1),
        payload,
        tracker: tracker.clone(),
    }));
    if let Some(reg) = tracker {
        reg.insert(ptr as usize);
    }
    ptr
}

pub(crate) unsafe fn valid_mf_obj<'a>(ptr: *mut MfComObject) -> Option<&'a MfComObject> {
    if !is_valid_guest_mut_ptr(ptr) {
        return None;
    }
    if (ptr as usize) % std::mem::align_of::<MfComObject>() != 0 {
        return None;
    }
    // SAFETY: Caller verified non-null, aligned address above minimum guard page.
    let obj = unsafe { &*ptr };
    (obj.magic == MF_COM_MAGIC).then_some(obj)
}

fn supports_mf_iid(payload: &MfComPayload, iid: &Guid) -> bool {
    if *iid == IID_IUNKNOWN {
        return true;
    }
    match payload {
        MfComPayload::Attributes(_) => *iid == IID_IMF_ATTRIBUTES,
        MfComPayload::MediaType(_) => *iid == IID_IMF_ATTRIBUTES || *iid == IID_IMF_MEDIA_TYPE,
        MfComPayload::MediaBuffer(_) => *iid == IID_IMF_MEDIA_BUFFER,
        MfComPayload::Sample(_) => *iid == IID_IMF_ATTRIBUTES || *iid == IID_IMF_SAMPLE,
        MfComPayload::ByteStream(_) => *iid == IID_IMF_BYTE_STREAM,
        MfComPayload::SourceReader(_) => *iid == IID_IMF_SOURCE_READER,
        MfComPayload::Activate(_) => {
            *iid == IID_IMF_ATTRIBUTES || *iid == crate::mfplat_mft::IID_IMF_ACTIVATE
        }
        MfComPayload::Transform(_) => *iid == crate::mfplat_mft::IID_IMF_TRANSFORM,
        MfComPayload::SinkWriter(_) => *iid == crate::mfplat_mft::IID_IMF_SINK_WRITER,
        MfComPayload::MediaSink(_) => *iid == crate::mfplat_mft::IID_IMF_MEDIA_SINK,
    }
}

// ---- `IUnknown` Method Implementations ----

unsafe fn mf_qi_impl(this: *mut MfComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if unsafe { init_out_ptr(ppv) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(iid) = (unsafe { read_guid_arg(riid) }) else {
        return E_INVALIDARG;
    };
    if supports_mf_iid(&obj.payload, &iid) {
        obj.ref_count.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `ppv` was validated writable by `init_out_ptr`.
        unsafe { ptr::write_unaligned(ppv, this.cast()) };
        return S_OK;
    }
    E_NOINTERFACE
}

unsafe fn mf_add_ref_impl(this: *mut MfComObject) -> u32 {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return 0;
    };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

pub(crate) unsafe fn mf_release_impl(this: *mut MfComObject) -> u32 {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return 0;
    };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: Refcount hit zero; `this` was allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(this)) };
        return 0;
    }
    prev.saturating_sub(1)
}

// ---- `IMFAttributes` Method Implementations (Slots 3..=32) ----

unsafe fn store_of<'a>(this: *mut MfComObject) -> Result<&'a Arc<MfAttributesStore>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    obj.as_attributes_store().ok_or(E_NOINTERFACE)
}

unsafe fn mf_attr_get_item_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    p_value: *mut MfPropVariant,
) -> i32 {
    if !p_value.is_null() {
        if !is_valid_guest_mut_ptr(p_value) {
            return E_POINTER;
        }
        // SAFETY: `p_value` was validated writable for 24 bytes.
        unsafe { ptr::write_unaligned(p_value, MfPropVariant::empty()) };
    }
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    let Some(val) = store.get_value_cloned(key) else {
        return MF_E_ATTRIBUTENOTFOUND;
    };
    if p_value.is_null() {
        return S_OK;
    }
    match val.write_prop_variant(p_value) {
        Ok(()) => S_OK,
        Err(hr) => hr,
    }
}

unsafe fn mf_attr_get_item_type_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    p_type: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(p_type) {
        return E_POINTER;
    }
    // SAFETY: Caller verified `p_type` is writable.
    unsafe { ptr::write_unaligned(p_type, 0) };
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    let Some(val) = store.get_value_cloned(key) else {
        return MF_E_ATTRIBUTENOTFOUND;
    };
    // SAFETY: Caller verified `p_type` is writable.
    unsafe { ptr::write_unaligned(p_type, val.mf_attribute_type()) };
    S_OK
}

unsafe fn mf_attr_compare_item_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    value: *const MfPropVariant,
    pb_result: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pb_result) {
        return E_POINTER;
    }
    // SAFETY: `pb_result` is writable.
    unsafe { ptr::write_unaligned(pb_result, 0) };
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_ptr(value) {
        return E_INVALIDARG;
    }
    let Some(stored) = store.get_value_cloned(key) else {
        return S_OK;
    };
    let Ok(rhs) = (unsafe { MfAttrValue::from_prop_variant(value) }) else {
        return S_OK;
    };
    if stored == rhs {
        // SAFETY: `pb_result` is writable.
        unsafe { ptr::write_unaligned(pb_result, 1) };
    }
    S_OK
}

unsafe fn mf_attr_compare_impl(
    this: *mut MfComObject,
    p_theirs: *mut MfComObject,
    match_type: u32,
    pb_result: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pb_result) {
        return E_POINTER;
    }
    // SAFETY: `pb_result` is writable.
    unsafe { ptr::write_unaligned(pb_result, 0) };
    let Ok(ours) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(theirs) = (unsafe { store_of(p_theirs) }) else {
        return E_INVALIDARG;
    };
    match ours.compare(theirs, match_type) {
        Ok(matched) => {
            // SAFETY: `pb_result` is writable.
            unsafe { ptr::write_unaligned(pb_result, i32::from(matched)) };
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe fn mf_attr_get_typed<T: Copy>(
    this: *mut MfComObject,
    guid_key: *const Guid,
    out_ptr: *mut T,
    getter: impl FnOnce(&MfAttributesStore, Guid) -> Result<T, i32>,
) -> i32 {
    if !is_valid_guest_mut_ptr(out_ptr) {
        return E_POINTER;
    }
    let store = match unsafe { store_of(this) } {
        Ok(s) => s,
        Err(hr) => return hr,
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    match getter(store, key) {
        Ok(val) => {
            // SAFETY: `out_ptr` was validated writable for `size_of::<T>()` bytes.
            unsafe { ptr::write_unaligned(out_ptr, val) };
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe fn mf_attr_get_u32_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    pun_value: *mut u32,
) -> i32 {
    unsafe { mf_attr_get_typed(this, guid_key, pun_value, MfAttributesStore::get_u32) }
}

unsafe fn mf_attr_get_u64_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    pun_value: *mut u64,
) -> i32 {
    unsafe { mf_attr_get_typed(this, guid_key, pun_value, MfAttributesStore::get_u64) }
}

unsafe fn mf_attr_get_double_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    pf_value: *mut f64,
) -> i32 {
    unsafe { mf_attr_get_typed(this, guid_key, pf_value, MfAttributesStore::get_double) }
}

unsafe fn mf_attr_get_guid_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    pguid_value: *mut Guid,
) -> i32 {
    unsafe { mf_attr_get_typed(this, guid_key, pguid_value, MfAttributesStore::get_guid) }
}

unsafe fn mf_attr_get_string_length_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    pcch_length: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pcch_length) {
        return E_POINTER;
    }
    // SAFETY: `pcch_length` is writable.
    unsafe { ptr::write_unaligned(pcch_length, 0) };
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    match store.get_value_cloned(key) {
        Some(MfAttrValue::String(units)) => {
            // SAFETY: `pcch_length` is writable.
            unsafe { ptr::write_unaligned(pcch_length, units.len() as u32) };
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe fn mf_attr_get_string_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    pwsz_value: *mut u16,
    cch_buf_size: u32,
    pcch_length: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pwsz_value) {
        return E_POINTER;
    }
    if !pcch_length.is_null() && !is_valid_guest_mut_ptr(pcch_length) {
        return E_POINTER;
    }
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    let units = match store.get_value_cloned(key) {
        Some(MfAttrValue::String(u)) => u,
        Some(_) => return MF_E_INVALIDTYPE,
        None => return MF_E_ATTRIBUTENOTFOUND,
    };
    let char_len = units.len();
    if !pcch_length.is_null() {
        // SAFETY: `pcch_length` was verified non-null and writable above.
        unsafe { ptr::write_unaligned(pcch_length, char_len as u32) };
    }
    if (cch_buf_size as usize) < char_len + 1 {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    if !units.is_empty() {
        // SAFETY: `cch_buf_size >= char_len + 1` ensures writable buffer capacity.
        unsafe { ptr::copy_nonoverlapping(units.as_ptr(), pwsz_value, char_len) };
    }
    // SAFETY: Trailing NUL fits within `cch_buf_size`.
    unsafe { ptr::write_unaligned(pwsz_value.add(char_len), 0) };
    S_OK
}

unsafe fn mf_attr_get_allocated_string_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    ppwsz_value: *mut *mut u16,
    pcch_length: *mut u32,
) -> i32 {
    if unsafe { init_out_ptr(ppwsz_value) }.is_err() {
        return E_POINTER;
    }
    if !is_valid_guest_mut_ptr(pcch_length) {
        return E_POINTER;
    }
    // SAFETY: `pcch_length` is writable.
    unsafe { ptr::write_unaligned(pcch_length, 0) };
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    let units = match store.get_value_cloned(key) {
        Some(MfAttrValue::String(u)) => u,
        Some(_) => return MF_E_INVALIDTYPE,
        None => return MF_E_ATTRIBUTENOTFOUND,
    };
    let raw = match co_task_alloc_wstr(&units) {
        Ok(p) => p,
        Err(hr) => return hr,
    };
    // SAFETY: Both output pointers were verified writable above.
    unsafe {
        ptr::write_unaligned(ppwsz_value, raw);
        ptr::write_unaligned(pcch_length, units.len() as u32);
    }
    S_OK
}

unsafe fn mf_attr_get_blob_size_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    pcb_blob_size: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pcb_blob_size) {
        return E_POINTER;
    }
    // SAFETY: `pcb_blob_size` is writable.
    unsafe { ptr::write_unaligned(pcb_blob_size, 0) };
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    match store.get_value_cloned(key) {
        Some(MfAttrValue::Blob(bytes)) => {
            // SAFETY: `pcb_blob_size` is writable.
            unsafe { ptr::write_unaligned(pcb_blob_size, bytes.len() as u32) };
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe fn mf_attr_get_blob_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    p_buf: *mut u8,
    cb_buf_size: u32,
    pcb_blob_size: *mut u32,
) -> i32 {
    if !pcb_blob_size.is_null() && !is_valid_guest_mut_ptr(pcb_blob_size) {
        return E_POINTER;
    }
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    let bytes = match store.get_value_cloned(key) {
        Some(MfAttrValue::Blob(b)) => b,
        Some(_) => return MF_E_INVALIDTYPE,
        None => return MF_E_ATTRIBUTENOTFOUND,
    };
    if !pcb_blob_size.is_null() {
        // SAFETY: `pcb_blob_size` was verified non-null and writable.
        unsafe { ptr::write_unaligned(pcb_blob_size, bytes.len() as u32) };
    }
    if (cb_buf_size as usize) < bytes.len() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    if !bytes.is_empty() {
        if !is_valid_guest_mut_ptr(p_buf) {
            return E_POINTER;
        }
        // SAFETY: `cb_buf_size >= bytes.len()` and `p_buf` is valid writable guest memory.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), p_buf, bytes.len()) };
    }
    S_OK
}

unsafe fn mf_attr_get_allocated_blob_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    pp_buf: *mut *mut u8,
    pcb_size: *mut u32,
) -> i32 {
    if unsafe { init_out_ptr(pp_buf) }.is_err() {
        return E_POINTER;
    }
    if !is_valid_guest_mut_ptr(pcb_size) {
        return E_POINTER;
    }
    // SAFETY: `pcb_size` is writable.
    unsafe { ptr::write_unaligned(pcb_size, 0) };
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    let bytes = match store.get_value_cloned(key) {
        Some(MfAttrValue::Blob(b)) => b,
        Some(_) => return MF_E_INVALIDTYPE,
        None => return MF_E_ATTRIBUTENOTFOUND,
    };
    let raw = match co_task_alloc_bytes(&bytes) {
        Ok(p) => p,
        Err(hr) => return hr,
    };
    // SAFETY: Both output pointers were verified writable above.
    unsafe {
        ptr::write_unaligned(pp_buf, raw);
        ptr::write_unaligned(pcb_size, bytes.len() as u32);
    }
    S_OK
}

unsafe fn mf_attr_get_unknown_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(ppv) }.is_err() {
        return E_POINTER;
    }
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_ptr(riid) {
        return E_INVALIDARG;
    }
    match store.get_value_cloned(key) {
        Some(MfAttrValue::Unknown(Some(unk))) => unk.query_interface(riid, ppv),
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe fn mf_attr_set_item_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    value: *const MfPropVariant,
) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    let val = match unsafe { MfAttrValue::from_prop_variant(value) } {
        Ok(v) => v,
        Err(hr) => return hr,
    };
    store.set_value(key, val)
}

unsafe fn mf_attr_delete_item_impl(this: *mut MfComObject, guid_key: *const Guid) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    store.delete_item(key)
}

unsafe fn mf_attr_delete_all_items_impl(this: *mut MfComObject) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    store.delete_all_items()
}

unsafe fn mf_attr_set_u32_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    un_value: u32,
) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    store.set_u32(key, un_value)
}

unsafe fn mf_attr_set_u64_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    un_value: u64,
) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    store.set_u64(key, un_value)
}

unsafe fn mf_attr_set_double_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    f_value: f64,
) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    store.set_double(key, f_value)
}

unsafe fn mf_attr_set_guid_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    guid_value: *const Guid,
) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    let Ok(val) = (unsafe { read_guid_arg(guid_value) }) else {
        return E_INVALIDARG;
    };
    store.set_guid(key, val)
}

unsafe fn mf_attr_set_string_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    wsz_value: *const u16,
) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    let units = match unsafe { read_wstr_bounded(wsz_value, MF_MAX_STRING_UNITS) } {
        Ok(u) => u,
        Err(hr) => return hr,
    };
    store.set_value(key, MfAttrValue::String(units))
}

unsafe fn mf_attr_set_blob_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    p_buf: *const u8,
    cb_buf_size: u32,
) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    let len = cb_buf_size as usize;
    if len > MF_MAX_BLOB_BYTES {
        return E_OUTOFMEMORY;
    }
    if len == 0 {
        return store.set_value(key, MfAttrValue::Blob(Vec::new()));
    }
    if !is_valid_guest_ptr(p_buf) {
        return E_INVALIDARG;
    }
    // SAFETY: Caller passed `len` readable bytes at `p_buf`.
    let slice = unsafe { std::slice::from_raw_parts(p_buf, len) };
    store.set_blob(key, slice)
}

unsafe fn mf_attr_set_unknown_impl(
    this: *mut MfComObject,
    guid_key: *const Guid,
    p_unknown: *mut c_void,
) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid_key) }) else {
        return E_INVALIDARG;
    };
    if p_unknown.is_null() {
        return store.set_value(key, MfAttrValue::Unknown(None));
    }
    let unk = match unsafe { ComUnknownRef::from_borrowed(p_unknown) } {
        Ok(u) => u,
        Err(hr) => return hr,
    };
    store.set_value(key, MfAttrValue::Unknown(Some(unk)))
}

unsafe fn mf_attr_lock_store_impl(this: *mut MfComObject) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    store.lock_store()
}

unsafe fn mf_attr_unlock_store_impl(this: *mut MfComObject) -> i32 {
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    store.unlock_store()
}

unsafe fn mf_attr_get_count_impl(this: *mut MfComObject, pc_items: *mut u32) -> i32 {
    if !is_valid_guest_mut_ptr(pc_items) {
        return E_POINTER;
    }
    // SAFETY: `pc_items` is writable.
    unsafe { ptr::write_unaligned(pc_items, 0) };
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: `pc_items` is writable.
    unsafe { ptr::write_unaligned(pc_items, store.count() as u32) };
    S_OK
}

unsafe fn mf_attr_get_item_by_index_impl(
    this: *mut MfComObject,
    un_index: u32,
    pguid_key: *mut Guid,
    p_value: *mut MfPropVariant,
) -> i32 {
    if !is_valid_guest_mut_ptr(pguid_key) {
        return E_POINTER;
    }
    if !p_value.is_null() {
        if !is_valid_guest_mut_ptr(p_value) {
            return E_POINTER;
        }
        // SAFETY: `p_value` is writable for 24 bytes.
        unsafe { ptr::write_unaligned(p_value, MfPropVariant::empty()) };
    }
    let Ok(store) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    let entry = {
        let _guard = store.lock.enter();
        let map = store
            .items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.iter()
            .nth(un_index as usize)
            .map(|(k, v)| (Guid::from(*k), v.clone()))
    };
    let Some((key, val)) = entry else {
        return E_INVALIDARG;
    };
    // SAFETY: `pguid_key` is writable for 16 bytes.
    unsafe { ptr::write_unaligned(pguid_key, key) };
    if !p_value.is_null() {
        if let Err(hr) = val.write_prop_variant(p_value) {
            return hr;
        }
    }
    S_OK
}

unsafe fn mf_attr_copy_all_items_impl(this: *mut MfComObject, p_dest: *mut MfComObject) -> i32 {
    let Ok(src) = (unsafe { store_of(this) }) else {
        return E_INVALIDARG;
    };
    if p_dest.is_null() {
        return E_POINTER;
    }
    let Ok(dst) = (unsafe { store_of(p_dest) }) else {
        return E_INVALIDARG;
    };
    src.copy_all_items(dst)
}

// ---- `IMFMediaType` Method Implementations (Slots 33..=37) ----

unsafe fn media_type_store_of<'a>(
    this: *mut MfComObject,
) -> Result<&'a Arc<MfAttributesStore>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    match &obj.payload {
        MfComPayload::MediaType(s) => Ok(s),
        _ => Err(E_NOINTERFACE),
    }
}

unsafe fn mf_mt_get_major_type_impl(this: *mut MfComObject, pguid_major_type: *mut Guid) -> i32 {
    if !is_valid_guest_mut_ptr(pguid_major_type) {
        return E_POINTER;
    }
    let Ok(store) = (unsafe { media_type_store_of(this) }) else {
        return E_INVALIDARG;
    };
    match store.get_guid(MF_MT_MAJOR_TYPE) {
        Ok(g) => {
            // SAFETY: `pguid_major_type` is writable for 16 bytes.
            unsafe { ptr::write_unaligned(pguid_major_type, g) };
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe fn mf_mt_is_compressed_format_impl(this: *mut MfComObject, pf_compressed: *mut i32) -> i32 {
    if !is_valid_guest_mut_ptr(pf_compressed) {
        return E_POINTER;
    }
    let Ok(store) = (unsafe { media_type_store_of(this) }) else {
        return E_INVALIDARG;
    };
    let compressed = i32::from(store.is_compressed_format());
    // SAFETY: `pf_compressed` is writable.
    unsafe { ptr::write_unaligned(pf_compressed, compressed) };
    S_OK
}

unsafe fn mf_mt_is_equal_impl(
    this: *mut MfComObject,
    p_media_type: *mut MfComObject,
    pdw_flags: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pdw_flags) {
        return E_POINTER;
    }
    // SAFETY: `pdw_flags` is writable.
    unsafe { ptr::write_unaligned(pdw_flags, 0) };
    let Ok(ours) = (unsafe { media_type_store_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(theirs) = (unsafe { media_type_store_of(p_media_type) }) else {
        return E_INVALIDARG;
    };
    match ours.is_equal_media_type(theirs) {
        Ok((equal, flags)) => {
            // SAFETY: `pdw_flags` is writable.
            unsafe { ptr::write_unaligned(pdw_flags, flags) };
            if equal {
                S_OK
            } else {
                S_FALSE
            }
        }
        Err(hr) => hr,
    }
}

unsafe fn mf_mt_get_representation_impl(
    this: *mut MfComObject,
    guid_representation: Guid,
    ppv_representation: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(ppv_representation) }.is_err() {
        return E_POINTER;
    }
    let Ok(store) = (unsafe { media_type_store_of(this) }) else {
        return E_INVALIDARG;
    };
    if guid_representation != AM_MEDIA_TYPE_REPRESENTATION {
        return MF_E_UNSUPPORTED_REPRESENTATION;
    }
    let Ok(majortype) = store.get_guid(MF_MT_MAJOR_TYPE) else {
        return MF_E_ATTRIBUTENOTFOUND;
    };
    let subtype = store.get_guid(MF_MT_SUBTYPE).unwrap_or(ZERO_GUID);
    let fixed_size = store.get_u32(MF_MT_FIXED_SIZE_SAMPLES).unwrap_or(1) != 0;
    let temporal_compression = store.is_compressed_format();
    let sample_size = store.get_u32(MF_MT_SAMPLE_SIZE).unwrap_or(0);
    let amt = MfAmMediaType {
        majortype,
        subtype,
        b_fixed_size_samples: i32::from(fixed_size),
        b_temporal_compression: i32::from(temporal_compression),
        l_sample_size: sample_size,
        formattype: ZERO_GUID,
        p_unk: ptr::null_mut(),
        cb_format: 0,
        pb_format: ptr::null_mut(),
    };
    let raw = co_task_alloc(size_of::<MfAmMediaType>()).cast::<MfAmMediaType>();
    if raw.is_null() {
        return E_OUTOFMEMORY;
    }
    // SAFETY: `raw` was just allocated for `size_of::<MfAmMediaType>()` bytes.
    unsafe {
        ptr::write_unaligned(raw, amt);
        ptr::write_unaligned(ppv_representation, raw.cast());
    }
    S_OK
}

unsafe fn mf_mt_free_representation_impl(
    this: *mut MfComObject,
    guid_representation: Guid,
    pv_representation: *mut c_void,
) -> i32 {
    if unsafe { media_type_store_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    if guid_representation != AM_MEDIA_TYPE_REPRESENTATION {
        return MF_E_UNSUPPORTED_REPRESENTATION;
    }
    if pv_representation.is_null() {
        return S_OK;
    }
    if !is_valid_guest_mut_ptr(pv_representation) {
        return E_INVALIDARG;
    }
    // SAFETY: `pv_representation` was allocated as `MfAmMediaType` by `GetRepresentation`.
    let amt = unsafe { ptr::read_unaligned(pv_representation.cast::<MfAmMediaType>()) };
    if is_valid_guest_mut_ptr(amt.pb_format) {
        // SAFETY: `pb_format` is a `CoTaskMem` block if non-null.
        unsafe { mf_task_mem_free(amt.pb_format.cast()) };
    }
    if is_valid_guest_mut_ptr(amt.p_unk) {
        // SAFETY: `p_unk` holds an `AddRef`d COM reference if non-null.
        unsafe { com_release_raw(amt.p_unk) };
    }
    // SAFETY: `pv_representation` was allocated via `CoTaskMem`.
    unsafe { mf_task_mem_free(pv_representation) };
    S_OK
}

// ---- `IMFMediaBuffer` Method Implementations (Slots 3..=7) ----

unsafe fn media_buffer_of<'a>(this: *mut MfComObject) -> Result<&'a Arc<MfMediaBufferState>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    obj.as_media_buffer().ok_or(E_NOINTERFACE)
}

unsafe fn mf_buf_lock_impl(
    this: *mut MfComObject,
    ppb_buffer: *mut *mut u8,
    pcb_max_length: *mut u32,
    pcb_current_length: *mut u32,
) -> i32 {
    if unsafe { init_out_ptr(ppb_buffer) }.is_err() {
        return E_POINTER;
    }
    if !pcb_max_length.is_null() && !is_valid_guest_mut_ptr(pcb_max_length) {
        return E_POINTER;
    }
    if !pcb_current_length.is_null() && !is_valid_guest_mut_ptr(pcb_current_length) {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { media_buffer_of(this) }) else {
        return E_INVALIDARG;
    };
    let (raw, max_len, cur_len) = match buf.lock() {
        Ok(tuple) => tuple,
        Err(hr) => return hr,
    };
    // SAFETY: Output pointers were verified writable above.
    unsafe {
        ptr::write_unaligned(ppb_buffer, raw);
        if !pcb_max_length.is_null() {
            ptr::write_unaligned(pcb_max_length, max_len);
        }
        if !pcb_current_length.is_null() {
            ptr::write_unaligned(pcb_current_length, cur_len);
        }
    }
    S_OK
}

unsafe fn mf_buf_unlock_impl(this: *mut MfComObject) -> i32 {
    let Ok(buf) = (unsafe { media_buffer_of(this) }) else {
        return E_INVALIDARG;
    };
    buf.unlock()
}

unsafe fn mf_buf_get_current_length_impl(
    this: *mut MfComObject,
    pcb_current_length: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pcb_current_length) {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { media_buffer_of(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: `pcb_current_length` is writable.
    unsafe { ptr::write_unaligned(pcb_current_length, buf.current_length() as u32) };
    S_OK
}

unsafe fn mf_buf_set_current_length_impl(this: *mut MfComObject, cb_current_length: u32) -> i32 {
    let Ok(buf) = (unsafe { media_buffer_of(this) }) else {
        return E_INVALIDARG;
    };
    buf.set_current_length(cb_current_length as usize)
}

unsafe fn mf_buf_get_max_length_impl(this: *mut MfComObject, pcb_max_length: *mut u32) -> i32 {
    if !is_valid_guest_mut_ptr(pcb_max_length) {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { media_buffer_of(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: `pcb_max_length` is writable.
    unsafe { ptr::write_unaligned(pcb_max_length, buf.max_length() as u32) };
    S_OK
}

// ---- `IMFSample` Method Implementations (Slots 33..=46) ----

unsafe fn sample_of<'a>(this: *mut MfComObject) -> Result<&'a Arc<MfSampleState>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    obj.as_sample().ok_or(E_NOINTERFACE)
}

unsafe fn read_buffer_current_len(buf_ref: &ComUnknownRef) -> Result<u32, i32> {
    let raw = buf_ref.as_ptr().cast::<MfComObject>();
    if let Some(obj) = unsafe { valid_mf_obj(raw) } {
        if let Some(buf) = obj.as_media_buffer() {
            return Ok(buf.current_length() as u32);
        }
    }
    // External COM `IMFMediaBuffer`: dispatch slot 5 (`GetCurrentLength`).
    let Some(slot) = (unsafe { com_vtable_slot(buf_ref.as_ptr(), 5) }) else {
        return Err(E_INVALIDARG);
    };
    #[cfg(target_arch = "x86_64")]
    type FnGetLen = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnGetLen = unsafe extern "system" fn(*mut c_void, *mut u32) -> i32;
    // SAFETY: Slot 5 on `IMFMediaBuffer` is `GetCurrentLength`.
    let func: FnGetLen = unsafe { std::mem::transmute(slot) };
    let mut len = 0u32;
    let hr = unsafe { func(buf_ref.as_ptr(), &mut len) };
    if hr == S_OK {
        Ok(len)
    } else {
        Err(hr)
    }
}

unsafe fn append_buffer_bytes(buf_ref: &ComUnknownRef, out: &mut Vec<u8>) -> Result<(), i32> {
    let raw = buf_ref.as_ptr().cast::<MfComObject>();
    if let Some(obj) = unsafe { valid_mf_obj(raw) } {
        if let Some(buf) = obj.as_media_buffer() {
            let chunk = buf.read_bytes();
            let total = out.len().saturating_add(chunk.len());
            if total > MF_MAX_BUFFER_BYTES {
                return Err(E_OUTOFMEMORY);
            }
            out.extend_from_slice(&chunk);
            return Ok(());
        }
    }
    // External COM `IMFMediaBuffer`: dispatch slot 3 (`Lock`) and slot 4 (`Unlock`).
    let Some(slot_lock) = (unsafe { com_vtable_slot(buf_ref.as_ptr(), 3) }) else {
        return Err(E_INVALIDARG);
    };
    let Some(slot_unlock) = (unsafe { com_vtable_slot(buf_ref.as_ptr(), 4) }) else {
        return Err(E_INVALIDARG);
    };
    #[cfg(target_arch = "x86_64")]
    type FnLock = unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32, *mut u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnLock = unsafe extern "system" fn(*mut c_void, *mut *mut u8, *mut u32, *mut u32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnUnlock = unsafe extern "win64" fn(*mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnUnlock = unsafe extern "system" fn(*mut c_void) -> i32;

    // SAFETY: Slots 3 and 4 on `IMFMediaBuffer` are `Lock` and `Unlock`.
    let f_lock: FnLock = unsafe { std::mem::transmute(slot_lock) };
    // SAFETY: Slot 4 on `IMFMediaBuffer` is `Unlock`.
    let f_unlock: FnUnlock = unsafe { std::mem::transmute(slot_unlock) };
    let mut ptr_data: *mut u8 = ptr::null_mut();
    let mut max_len = 0u32;
    let mut cur_len = 0u32;
    let hr = unsafe { f_lock(buf_ref.as_ptr(), &mut ptr_data, &mut max_len, &mut cur_len) };
    if hr != S_OK {
        return Err(hr);
    }
    let res = if cur_len == 0 {
        Ok(())
    } else if out.len().saturating_add(cur_len as usize) > MF_MAX_BUFFER_BYTES {
        Err(E_OUTOFMEMORY)
    } else if !is_valid_guest_ptr(ptr_data) {
        Err(E_POINTER)
    } else {
        // SAFETY: `Lock` guarantees `cur_len` readable bytes at `ptr_data` until `Unlock`.
        let slice = unsafe { std::slice::from_raw_parts(ptr_data, cur_len as usize) };
        out.extend_from_slice(slice);
        Ok(())
    };
    let _ = unsafe { f_unlock(buf_ref.as_ptr()) };
    res
}

unsafe fn write_bytes_to_com_buffer(p_dest: *mut MfComObject, data: &[u8]) -> i32 {
    if let Some(obj) = unsafe { valid_mf_obj(p_dest) } {
        let Some(buf) = obj.as_media_buffer() else {
            return E_NOINTERFACE;
        };
        return buf.write_bytes(data);
    }
    let raw = p_dest.cast::<c_void>();
    let Some(slot_lock) = (unsafe { com_vtable_slot(raw, 3) }) else {
        return E_INVALIDARG;
    };
    let Some(slot_unlock) = (unsafe { com_vtable_slot(raw, 4) }) else {
        return E_INVALIDARG;
    };
    let Some(slot_set_len) = (unsafe { com_vtable_slot(raw, 6) }) else {
        return E_INVALIDARG;
    };
    #[cfg(target_arch = "x86_64")]
    type FnLock = unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32, *mut u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnLock = unsafe extern "system" fn(*mut c_void, *mut *mut u8, *mut u32, *mut u32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnUnlock = unsafe extern "win64" fn(*mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnUnlock = unsafe extern "system" fn(*mut c_void) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnSetLen = unsafe extern "win64" fn(*mut c_void, u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnSetLen = unsafe extern "system" fn(*mut c_void, u32) -> i32;

    // SAFETY: Slots 3, 4, 6 on `IMFMediaBuffer` are `Lock`, `Unlock`, `SetCurrentLength`.
    let f_lock: FnLock = unsafe { std::mem::transmute(slot_lock) };
    // SAFETY: Slot 4 on `IMFMediaBuffer` is `Unlock`.
    let f_unlock: FnUnlock = unsafe { std::mem::transmute(slot_unlock) };
    // SAFETY: Slot 6 on `IMFMediaBuffer` is `SetCurrentLength`.
    let f_set_len: FnSetLen = unsafe { std::mem::transmute(slot_set_len) };

    let mut ptr_data: *mut u8 = ptr::null_mut();
    let mut max_len = 0u32;
    let mut cur_len = 0u32;
    let hr = unsafe { f_lock(raw, &mut ptr_data, &mut max_len, &mut cur_len) };
    if hr != S_OK {
        return hr;
    }
    let copy_hr = if (max_len as usize) < data.len() {
        Err(MF_E_BUFFERTOOSMALL)
    } else if !data.is_empty() {
        if !is_valid_guest_mut_ptr(ptr_data) {
            Err(E_POINTER)
        } else {
            // SAFETY: `max_len >= data.len()` and `ptr_data` is writable until `Unlock`.
            unsafe { ptr::copy_nonoverlapping(data.as_ptr(), ptr_data, data.len()) };
            Ok(())
        }
    } else {
        Ok(())
    };
    let _ = unsafe { f_unlock(raw) };
    if let Err(err_hr) = copy_hr {
        return err_hr;
    }
    unsafe { f_set_len(raw, data.len() as u32) }
}

unsafe fn mf_sample_get_val<T: Copy>(
    this: *mut MfComObject,
    out_ptr: *mut T,
    getter: impl FnOnce(&MfSampleState) -> Result<T, i32>,
) -> i32 {
    if !is_valid_guest_mut_ptr(out_ptr) {
        return E_POINTER;
    }
    let sample = match unsafe { sample_of(this) } {
        Ok(s) => s,
        Err(hr) => return hr,
    };
    match getter(sample) {
        Ok(val) => {
            // SAFETY: `out_ptr` was validated writable for `size_of::<T>()` bytes.
            unsafe { ptr::write_unaligned(out_ptr, val) };
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe fn mf_sample_get_flags_impl(this: *mut MfComObject, pdw_sample_flags: *mut u32) -> i32 {
    unsafe { mf_sample_get_val(this, pdw_sample_flags, |s| Ok(s.sample_flags())) }
}

unsafe fn mf_sample_set_flags_impl(this: *mut MfComObject, dw_sample_flags: u32) -> i32 {
    let Ok(sample) = (unsafe { sample_of(this) }) else {
        return E_INVALIDARG;
    };
    sample.set_sample_flags(dw_sample_flags);
    S_OK
}

unsafe fn mf_sample_get_time_impl(this: *mut MfComObject, phns_sample_time: *mut i64) -> i32 {
    unsafe { mf_sample_get_val(this, phns_sample_time, MfSampleState::sample_time) }
}

unsafe fn mf_sample_set_time_impl(this: *mut MfComObject, hns_sample_time: i64) -> i32 {
    let Ok(sample) = (unsafe { sample_of(this) }) else {
        return E_INVALIDARG;
    };
    sample.set_sample_time(hns_sample_time);
    S_OK
}

unsafe fn mf_sample_get_duration_impl(
    this: *mut MfComObject,
    phns_sample_duration: *mut i64,
) -> i32 {
    unsafe { mf_sample_get_val(this, phns_sample_duration, MfSampleState::sample_duration) }
}

unsafe fn mf_sample_set_duration_impl(this: *mut MfComObject, hns_sample_duration: i64) -> i32 {
    let Ok(sample) = (unsafe { sample_of(this) }) else {
        return E_INVALIDARG;
    };
    sample.set_sample_duration(hns_sample_duration);
    S_OK
}

unsafe fn mf_sample_get_buffer_count_impl(
    this: *mut MfComObject,
    pdw_buffer_count: *mut u32,
) -> i32 {
    unsafe { mf_sample_get_val(this, pdw_buffer_count, |s| Ok(s.buffer_count())) }
}

unsafe fn mf_sample_get_buffer_by_index_impl(
    this: *mut MfComObject,
    dw_index: u32,
    pp_buffer: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_buffer) }.is_err() {
        return E_POINTER;
    }
    let Ok(sample) = (unsafe { sample_of(this) }) else {
        return E_INVALIDARG;
    };
    let cloned = {
        let guard = sample
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.buffers.get(dw_index as usize).cloned()
    };
    let Some(buf_ref) = cloned else {
        return E_INVALIDARG;
    };
    let raw = buf_ref.as_ptr().cast::<MfComObject>();
    std::mem::forget(buf_ref);
    // SAFETY: `pp_buffer` was verified writable above.
    unsafe { ptr::write_unaligned(pp_buffer, raw) };
    S_OK
}

unsafe fn mf_sample_convert_to_contiguous_buffer_impl(
    this: *mut MfComObject,
    pp_buffer: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_buffer) }.is_err() {
        return E_POINTER;
    }
    let Ok(sample) = (unsafe { sample_of(this) }) else {
        return E_INVALIDARG;
    };
    let bufs = sample.snapshot_buffers();
    if bufs.is_empty() {
        return E_UNEXPECTED;
    }
    if bufs.len() == 1 {
        let single = bufs.into_iter().next().expect("single buffer");
        let raw = single.as_ptr().cast::<MfComObject>();
        std::mem::forget(single);
        // SAFETY: `pp_buffer` was verified writable above.
        unsafe { ptr::write_unaligned(pp_buffer, raw) };
        return S_OK;
    }
    let mut merged = Vec::new();
    for buf_ref in &bufs {
        if let Err(hr) = unsafe { append_buffer_bytes(buf_ref, &mut merged) } {
            return hr;
        }
    }
    let Ok(state) = MfMediaBufferState::new(merged.len(), 16) else {
        return E_OUTOFMEMORY;
    };
    let hr = state.write_bytes(&merged);
    if hr != S_OK {
        return hr;
    }
    let obj_tracker = unsafe { valid_mf_obj(this) }.and_then(|o| o.tracker.clone());
    let new_obj = alloc_mf_com(MfComPayload::MediaBuffer(Arc::new(state)), obj_tracker);
    let Ok(stored_ref) = ComUnknownRef::from_owned(new_obj.cast()) else {
        return E_FAIL;
    };
    // AddRef once for the caller's out-pointer; `stored_ref` stays inside the sample.
    let out_ref = stored_ref.clone();
    let old_bufs = {
        let mut guard = sample
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::replace(&mut guard.buffers, vec![stored_ref])
    };
    drop(old_bufs);
    drop(bufs);
    let raw_out = out_ref.as_ptr().cast::<MfComObject>();
    std::mem::forget(out_ref);
    // SAFETY: `pp_buffer` was verified writable above.
    unsafe { ptr::write_unaligned(pp_buffer, raw_out) };
    S_OK
}

unsafe fn mf_sample_add_buffer_impl(this: *mut MfComObject, p_buffer: *mut MfComObject) -> i32 {
    let Ok(sample) = (unsafe { sample_of(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_mut_ptr(p_buffer) {
        return E_INVALIDARG;
    }
    let mut buf_iface: *mut c_void = ptr::null_mut();
    let qi_hr =
        unsafe { com_query_interface_raw(p_buffer.cast(), &IID_IMF_MEDIA_BUFFER, &mut buf_iface) };
    if qi_hr != S_OK {
        return qi_hr;
    }
    let Ok(buf_ref) = ComUnknownRef::from_owned(buf_iface) else {
        return E_NOINTERFACE;
    };
    let mut guard = sample
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.buffers.len() >= MF_MAX_BUFFERS_PER_SAMPLE {
        drop(guard);
        drop(buf_ref);
        return E_OUTOFMEMORY;
    }
    guard.buffers.push(buf_ref);
    S_OK
}

unsafe fn mf_sample_remove_buffer_by_index_impl(this: *mut MfComObject, dw_index: u32) -> i32 {
    let Ok(sample) = (unsafe { sample_of(this) }) else {
        return E_INVALIDARG;
    };
    let removed = {
        let mut guard = sample
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let idx = dw_index as usize;
        if idx >= guard.buffers.len() {
            return E_INVALIDARG;
        }
        guard.buffers.remove(idx)
    };
    drop(removed);
    S_OK
}

unsafe fn mf_sample_remove_all_buffers_impl(this: *mut MfComObject) -> i32 {
    let Ok(sample) = (unsafe { sample_of(this) }) else {
        return E_INVALIDARG;
    };
    let removed = {
        let mut guard = sample
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut guard.buffers)
    };
    drop(removed);
    S_OK
}

unsafe fn mf_sample_get_total_length_impl(
    this: *mut MfComObject,
    pcb_total_length: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pcb_total_length) {
        return E_POINTER;
    }
    // SAFETY: `pcb_total_length` is writable.
    unsafe { ptr::write_unaligned(pcb_total_length, 0) };
    let Ok(sample) = (unsafe { sample_of(this) }) else {
        return E_INVALIDARG;
    };
    let bufs = sample.snapshot_buffers();
    let mut total = 0u32;
    for buf_ref in &bufs {
        let len = match unsafe { read_buffer_current_len(buf_ref) } {
            Ok(n) => n,
            Err(hr) => return hr,
        };
        let Some(next) = total.checked_add(len) else {
            return E_OUTOFMEMORY;
        };
        total = next;
    }
    // SAFETY: `pcb_total_length` is writable.
    unsafe { ptr::write_unaligned(pcb_total_length, total) };
    S_OK
}

unsafe fn mf_sample_copy_to_buffer_impl(this: *mut MfComObject, p_buffer: *mut MfComObject) -> i32 {
    let Ok(sample) = (unsafe { sample_of(this) }) else {
        return E_INVALIDARG;
    };
    if p_buffer.is_null() {
        return E_POINTER;
    }
    if !is_valid_guest_mut_ptr(p_buffer) {
        return E_INVALIDARG;
    }
    let bufs = sample.snapshot_buffers();
    let mut merged = Vec::new();
    for buf_ref in &bufs {
        if let Err(hr) = unsafe { append_buffer_bytes(buf_ref, &mut merged) } {
            return hr;
        }
    }
    unsafe { write_bytes_to_com_buffer(p_buffer, &merged) }
}

// ---- `IMFByteStream` Method Implementations (Slots 3..=17) ----

unsafe fn byte_stream_of<'a>(this: *mut MfComObject) -> Result<&'a Arc<MfByteStreamState>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    match &obj.payload {
        MfComPayload::ByteStream(bs) => Ok(bs),
        _ => Err(E_NOINTERFACE),
    }
}

unsafe fn mf_bs_get_caps_impl(this: *mut MfComObject, pdw_caps: *mut u32) -> i32 {
    if !is_valid_guest_mut_ptr(pdw_caps) {
        return E_POINTER;
    }
    let Ok(bs) = (unsafe { byte_stream_of(this) }) else {
        return E_INVALIDARG;
    };
    let caps = if bs.is_closed() {
        0
    } else if bs.is_writable() {
        MFBYTESTREAM_IS_READABLE | MFBYTESTREAM_IS_WRITABLE | MFBYTESTREAM_IS_SEEKABLE
    } else {
        MFBYTESTREAM_IS_READABLE | MFBYTESTREAM_IS_SEEKABLE
    };
    // SAFETY: `pdw_caps` was validated writable above.
    unsafe { ptr::write_unaligned(pdw_caps, caps) };
    S_OK
}

unsafe fn mf_bs_get_length_impl(this: *mut MfComObject, pqw_length: *mut u64) -> i32 {
    if !is_valid_guest_mut_ptr(pqw_length) {
        return E_POINTER;
    }
    let Ok(bs) = (unsafe { byte_stream_of(this) }) else {
        return E_INVALIDARG;
    };
    let len = bs
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .data
        .len() as u64;
    // SAFETY: `pqw_length` was validated writable above.
    unsafe { ptr::write_unaligned(pqw_length, len) };
    S_OK
}

unsafe fn mf_bs_set_length_impl(this: *mut MfComObject, qw_length: u64) -> i32 {
    let Ok(bs) = (unsafe { byte_stream_of(this) }) else {
        return E_INVALIDARG;
    };
    let mut guard = bs
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.closed || !guard.writable {
        return MF_E_INVALIDREQUEST;
    }
    let Ok(new_len) = usize::try_from(qw_length) else {
        return E_OUTOFMEMORY;
    };
    if new_len > MF_MAX_BUFFER_BYTES {
        return E_OUTOFMEMORY;
    }
    guard.data.resize(new_len, 0);
    if guard.pos > new_len {
        guard.pos = new_len;
    }
    S_OK
}

unsafe fn mf_bs_get_pos_impl(this: *mut MfComObject, pqw_pos: *mut u64) -> i32 {
    if !is_valid_guest_mut_ptr(pqw_pos) {
        return E_POINTER;
    }
    let Ok(bs) = (unsafe { byte_stream_of(this) }) else {
        return E_INVALIDARG;
    };
    let pos = bs
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pos as u64;
    // SAFETY: `pqw_pos` was validated writable above.
    unsafe { ptr::write_unaligned(pqw_pos, pos) };
    S_OK
}

unsafe fn mf_bs_set_pos_impl(this: *mut MfComObject, qw_pos: u64) -> i32 {
    let Ok(bs) = (unsafe { byte_stream_of(this) }) else {
        return E_INVALIDARG;
    };
    let mut guard = bs
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.closed {
        return MF_E_INVALIDREQUEST;
    }
    guard.pos = (qw_pos as usize).min(guard.data.len());
    S_OK
}

unsafe fn mf_bs_is_eos_impl(this: *mut MfComObject, pf_eos: *mut i32) -> i32 {
    if !is_valid_guest_mut_ptr(pf_eos) {
        return E_POINTER;
    }
    let Ok(bs) = (unsafe { byte_stream_of(this) }) else {
        return E_INVALIDARG;
    };
    let guard = bs
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let eos = i32::from(guard.pos >= guard.data.len());
    // SAFETY: `pf_eos` was validated writable above.
    unsafe { ptr::write_unaligned(pf_eos, eos) };
    S_OK
}

unsafe fn mf_bs_read_impl(this: *mut MfComObject, pb: *mut u8, cb: u32, pcb_read: *mut u32) -> i32 {
    if !pcb_read.is_null() && !is_valid_guest_mut_ptr(pcb_read) {
        return E_POINTER;
    }
    if !pcb_read.is_null() {
        // SAFETY: `pcb_read` was validated writable above.
        unsafe { ptr::write_unaligned(pcb_read, 0) };
    }
    if cb > 0 && !is_valid_guest_mut_ptr(pb) {
        return E_POINTER;
    }
    let Ok(bs) = (unsafe { byte_stream_of(this) }) else {
        return E_INVALIDARG;
    };
    let mut guard = bs
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.closed {
        return MF_E_INVALIDREQUEST;
    }
    let avail = guard.data.len().saturating_sub(guard.pos);
    let to_copy = avail.min(cb as usize);
    if to_copy > 0 {
        // SAFETY: `pb` is non-null guest pointer and `to_copy <= avail`.
        unsafe { ptr::copy_nonoverlapping(guard.data.as_ptr().add(guard.pos), pb, to_copy) };
        guard.pos += to_copy;
    }
    if !pcb_read.is_null() {
        // SAFETY: `pcb_read` was validated writable above.
        unsafe { ptr::write_unaligned(pcb_read, to_copy as u32) };
    }
    S_OK
}

unsafe fn mf_bs_not_impl_4(
    _this: *mut MfComObject,
    _a: *mut c_void,
    _b: u32,
    _c: *mut c_void,
    _d: *mut c_void,
) -> i32 {
    E_NOTIMPL
}

unsafe fn mf_bs_not_impl_2(_this: *mut MfComObject, _a: *mut c_void, _b: *mut u32) -> i32 {
    E_NOTIMPL
}

unsafe fn mf_bs_write_impl(
    this: *mut MfComObject,
    pb: *const u8,
    cb: u32,
    pcb_written: *mut u32,
) -> i32 {
    if !pcb_written.is_null() && !is_valid_guest_mut_ptr(pcb_written) {
        return E_POINTER;
    }
    if !pcb_written.is_null() {
        // SAFETY: `pcb_written` was validated writable above.
        unsafe { ptr::write_unaligned(pcb_written, 0) };
    }
    if cb > 0 && !is_valid_guest_ptr(pb) {
        return E_POINTER;
    }
    let Ok(bs) = (unsafe { byte_stream_of(this) }) else {
        return E_INVALIDARG;
    };
    let mut guard = bs
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.closed || !guard.writable {
        return MF_E_INVALIDREQUEST;
    }
    let end = guard.pos.saturating_add(cb as usize);
    if end > MF_MAX_BUFFER_BYTES {
        return E_OUTOFMEMORY;
    }
    if end > guard.data.len() {
        guard.data.resize(end, 0);
    }
    if cb > 0 {
        let slice = unsafe { std::slice::from_raw_parts(pb, cb as usize) };
        let start = guard.pos;
        guard.data[start..end].copy_from_slice(slice);
        guard.pos = end;
    }
    if !pcb_written.is_null() {
        // SAFETY: `pcb_written` was validated writable above.
        unsafe { ptr::write_unaligned(pcb_written, cb) };
    }
    S_OK
}

unsafe fn mf_bs_seek_impl(
    this: *mut MfComObject,
    seek_origin: u32,
    ll_offset: i64,
    _dw_flags: u32,
    pqw_pos: *mut u64,
) -> i32 {
    if !pqw_pos.is_null() && !is_valid_guest_mut_ptr(pqw_pos) {
        return E_POINTER;
    }
    let Ok(bs) = (unsafe { byte_stream_of(this) }) else {
        return E_INVALIDARG;
    };
    let mut guard = bs
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.closed {
        return MF_E_INVALIDREQUEST;
    }
    let base: i128 = match seek_origin {
        0 => 0,                 // msoBegin
        1 => guard.pos as i128, // msoCurrent
        _ => return E_INVALIDARG,
    };
    let target = base + i128::from(ll_offset);
    if target < 0 || target > (guard.data.len() as i128) {
        return E_INVALIDARG;
    }
    guard.pos = target as usize;
    if !pqw_pos.is_null() {
        // SAFETY: `pqw_pos` was validated writable above.
        unsafe { ptr::write_unaligned(pqw_pos, guard.pos as u64) };
    }
    S_OK
}

unsafe fn mf_bs_flush_impl(this: *mut MfComObject) -> i32 {
    let Ok(bs) = (unsafe { byte_stream_of(this) }) else {
        return E_INVALIDARG;
    };
    bs.flush_to_backing()
}

unsafe fn mf_bs_close_impl(this: *mut MfComObject) -> i32 {
    let Ok(bs) = (unsafe { byte_stream_of(this) }) else {
        return E_INVALIDARG;
    };
    let _ = bs.flush_to_backing();
    bs.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .closed = true;
    S_OK
}

// ---- `IMFSourceReader` Method Implementations (Slots 3..=12) ----

unsafe fn source_reader_of<'a>(
    this: *mut MfComObject,
) -> Result<&'a Arc<MfSourceReaderState>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    match &obj.payload {
        MfComPayload::SourceReader(sr) => Ok(sr),
        _ => Err(E_NOINTERFACE),
    }
}

unsafe fn mf_sr_get_stream_selection_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    pf_selected: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pf_selected) {
        return E_POINTER;
    }
    let Ok(sr) = (unsafe { source_reader_of(this) }) else {
        return E_INVALIDARG;
    };
    let stream_idx = match sr.resolve_stream_index(dw_stream_index) {
        Ok(idx) => idx,
        Err(hr) => return hr,
    };
    let selected = sr
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .streams[stream_idx]
        .selected;
    // SAFETY: `pf_selected` was validated writable above.
    unsafe { ptr::write_unaligned(pf_selected, i32::from(selected)) };
    S_OK
}

unsafe fn mf_sr_set_stream_selection_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    f_selected: i32,
) -> i32 {
    let Ok(sr) = (unsafe { source_reader_of(this) }) else {
        return E_INVALIDARG;
    };
    let selected = f_selected != 0;
    if dw_stream_index == MF_SOURCE_READER_ALL_STREAMS {
        let mut guard = sr
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for st in &mut guard.streams {
            st.selected = selected;
        }
        return S_OK;
    }
    let stream_idx = match sr.resolve_stream_index(dw_stream_index) {
        Ok(idx) => idx,
        Err(hr) => return hr,
    };
    sr.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .streams[stream_idx]
        .selected = selected;
    S_OK
}

unsafe fn mf_sr_get_native_media_type_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    dw_media_type_index: u32,
    pp_media_type: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_media_type) }.is_err() {
        return E_POINTER;
    }
    let Ok(sr) = (unsafe { source_reader_of(this) }) else {
        return E_INVALIDARG;
    };
    let stream_idx = match sr.resolve_stream_index(dw_stream_index) {
        Ok(idx) => idx,
        Err(hr) => return hr,
    };
    if dw_media_type_index != 0 {
        return MF_E_NO_MORE_TYPES;
    }
    match sr.build_media_type(stream_idx, false) {
        Ok(mt) => {
            // SAFETY: `pp_media_type` was validated writable above.
            unsafe { ptr::write_unaligned(pp_media_type, mt) };
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe fn mf_sr_get_current_media_type_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    pp_media_type: *mut *mut MfComObject,
) -> i32 {
    if unsafe { init_out_ptr(pp_media_type) }.is_err() {
        return E_POINTER;
    }
    let Ok(sr) = (unsafe { source_reader_of(this) }) else {
        return E_INVALIDARG;
    };
    let stream_idx = match sr.resolve_stream_index(dw_stream_index) {
        Ok(idx) => idx,
        Err(hr) => return hr,
    };
    match sr.build_media_type(stream_idx, true) {
        Ok(mt) => {
            // SAFETY: `pp_media_type` was validated writable above.
            unsafe { ptr::write_unaligned(pp_media_type, mt) };
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe fn mf_sr_set_current_media_type_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    _pdw_reserved: *mut u32,
    p_media_type: *mut MfComObject,
) -> i32 {
    let Ok(sr) = (unsafe { source_reader_of(this) }) else {
        return E_INVALIDARG;
    };
    let stream_idx = match sr.resolve_stream_index(dw_stream_index) {
        Ok(idx) => idx,
        Err(hr) => return hr,
    };
    if p_media_type.is_null() {
        return E_POINTER;
    }
    let Ok(store) = (unsafe { store_of(p_media_type) }) else {
        return E_INVALIDARG;
    };
    sr.validate_set_media_type(stream_idx, store)
}

unsafe fn mf_sr_set_current_position_impl(
    this: *mut MfComObject,
    guid_time_format: *const Guid,
    var_position: *const MfPropVariant,
) -> i32 {
    let Ok(sr) = (unsafe { source_reader_of(this) }) else {
        return E_INVALIDARG;
    };
    if !guid_time_format.is_null() {
        let Ok(fmt_guid) = (unsafe { read_guid_arg(guid_time_format) }) else {
            return E_INVALIDARG;
        };
        if fmt_guid != ZERO_GUID {
            return MF_E_UNSUPPORTED_TIME_FORMAT;
        }
    }
    if !is_valid_guest_ptr(var_position) {
        return E_POINTER;
    }
    // SAFETY: `var_position` was validated readable for 24 bytes above.
    let pv = unsafe { ptr::read_unaligned(var_position) };
    let pos_100ns: i64 = match pv.vt {
        VT_I8 => pv.payload[0] as i64,
        VT_UI8 => {
            if pv.payload[0] > i64::MAX as u64 {
                return E_INVALIDARG;
            }
            pv.payload[0] as i64
        }
        _ => return E_INVALIDARG,
    };
    if pos_100ns < 0 {
        return E_INVALIDARG;
    }
    sr.seek_to_100ns(pos_100ns);
    S_OK
}

unsafe fn mf_sr_read_sample_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    dw_control_flags: u32,
    pdw_actual_stream_index: *mut u32,
    pdw_stream_flags: *mut u32,
    pll_timestamp: *mut i64,
    pp_sample: *mut *mut MfComObject,
) -> i32 {
    if !pdw_actual_stream_index.is_null() && !is_valid_guest_mut_ptr(pdw_actual_stream_index) {
        return E_POINTER;
    }
    if !pdw_stream_flags.is_null() && !is_valid_guest_mut_ptr(pdw_stream_flags) {
        return E_POINTER;
    }
    if !pll_timestamp.is_null() && !is_valid_guest_mut_ptr(pll_timestamp) {
        return E_POINTER;
    }
    if !pp_sample.is_null() && unsafe { init_out_ptr(pp_sample) }.is_err() {
        return E_POINTER;
    }
    let Ok(sr) = (unsafe { source_reader_of(this) }) else {
        return E_INVALIDARG;
    };
    let any_stream = dw_stream_index == MF_SOURCE_READER_ANY_STREAM;
    let fixed_stream_idx = if any_stream {
        None
    } else {
        match sr.resolve_stream_index(dw_stream_index) {
            Ok(idx) => Some(idx),
            Err(hr) => return hr,
        }
    };

    let mut guard = sr
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let stream_idx = if let Some(idx) = fixed_stream_idx {
        if !guard.streams[idx].selected {
            return MF_E_INVALIDREQUEST;
        }
        idx
    } else {
        let mut first_selected: Option<usize> = None;
        let mut best: Option<(usize, i64)> = None;
        for (idx, st) in guard.streams.iter().enumerate() {
            if !st.selected {
                continue;
            }
            if first_selected.is_none() {
                first_selected = Some(idx);
            }
            if let Some(ts) = sr
                .next_sample_timestamp(idx, st.cursor)
                .or_else(|| {
                    st.hevc
                        .as_deref()
                        .and_then(HevcStreamState::next_pending_timestamp)
                })
                .or_else(|| {
                    st.av1
                        .as_deref()
                        .and_then(Av1StreamState::next_pending_timestamp)
                })
                .or_else(|| {
                    st.vp9
                        .as_deref()
                        .and_then(Vp9StreamState::next_pending_timestamp)
                })
            {
                if best.map_or(true, |(_, best_ts)| ts < best_ts) {
                    best = Some((idx, ts));
                }
            }
        }
        let Some(first_sel) = first_selected else {
            return MF_E_INVALIDREQUEST;
        };
        if (dw_control_flags & MF_SOURCE_READER_CONTROLF_DRAIN) != 0 {
            first_sel
        } else if let Some((idx, _)) = best {
            idx
        } else {
            if !pdw_actual_stream_index.is_null() {
                // SAFETY: Validated writable above.
                unsafe { ptr::write_unaligned(pdw_actual_stream_index, first_sel as u32) };
            }
            if !pdw_stream_flags.is_null() {
                // SAFETY: Validated writable above.
                unsafe { ptr::write_unaligned(pdw_stream_flags, MF_SOURCE_READERF_ENDOFSTREAM) };
            }
            if !pll_timestamp.is_null() {
                // SAFETY: Validated writable above.
                unsafe { ptr::write_unaligned(pll_timestamp, 0) };
            }
            return S_OK;
        }
    };

    let cursor = guard.streams[stream_idx].cursor;
    let is_drain = (dw_control_flags & MF_SOURCE_READER_CONTROLF_DRAIN) != 0;
    let hevc_has_pending = guard.streams[stream_idx]
        .hevc
        .as_deref()
        .is_some_and(HevcStreamState::has_pending_output);
    let av1_has_pending = guard.streams[stream_idx]
        .av1
        .as_deref()
        .is_some_and(Av1StreamState::has_pending_output);
    let vp9_has_pending = guard.streams[stream_idx]
        .vp9
        .as_deref()
        .is_some_and(Vp9StreamState::has_pending_output);
    let is_eos = if hevc_has_pending || av1_has_pending || vp9_has_pending {
        false
    } else {
        is_drain || sr.next_sample_timestamp(stream_idx, cursor).is_none()
    };
    if is_eos {
        if !pdw_actual_stream_index.is_null() {
            // SAFETY: Validated writable above.
            unsafe { ptr::write_unaligned(pdw_actual_stream_index, stream_idx as u32) };
        }
        if !pdw_stream_flags.is_null() {
            // SAFETY: Validated writable above.
            unsafe { ptr::write_unaligned(pdw_stream_flags, MF_SOURCE_READERF_ENDOFSTREAM) };
        }
        if !pll_timestamp.is_null() {
            // SAFETY: Validated writable above.
            unsafe { ptr::write_unaligned(pll_timestamp, 0) };
        }
        return S_OK;
    }

    let (slice, timestamp_100ns, duration_100ns, clean_point, next_cursor): (
        std::borrow::Cow<'_, [u8]>,
        i64,
        i64,
        Option<bool>,
        usize,
    ) = match &sr.source {
        ParsedMediaSource::Wav(wav) => {
            let remaining_frames = wav.total_frames.saturating_sub(cursor);
            let chunk_frames = remaining_frames.min(guard.streams[stream_idx].chunk_frames);
            let align = wav.block_align as usize;
            let byte_start = cursor * align;
            let byte_len = chunk_frames * align;
            let ts = ((cursor as u128 * 10_000_000u128) / u128::from(wav.sample_rate)) as i64;
            let dur =
                ((chunk_frames as u128 * 10_000_000u128) / u128::from(wav.sample_rate)) as i64;
            (
                std::borrow::Cow::Borrowed(&wav.pcm_data[byte_start..byte_start + byte_len]),
                ts,
                dur,
                None,
                cursor + chunk_frames,
            )
        }
        ParsedMediaSource::CompressedWav(cw) => {
            let out_fmt = guard.streams[stream_idx]
                .compressed_wav_fmt
                .unwrap_or_default();
            match cw.read_decoded_chunk(cursor, guard.streams[stream_idx].chunk_frames, out_fmt) {
                Ok(Some(chunk)) => (
                    std::borrow::Cow::Owned(chunk.data),
                    chunk.timestamp_100ns,
                    chunk.duration_100ns,
                    None,
                    chunk.next_cursor,
                ),
                Ok(None) => return MF_E_END_OF_STREAM,
                Err(hr) => return hr,
            }
        }
        ParsedMediaSource::Y4m(y4m) => {
            let offset = y4m.frame_offsets[cursor];
            let ts = y4m.frame_timestamp_100ns(cursor);
            let dur = y4m.frame_duration_100ns();
            (
                std::borrow::Cow::Borrowed(&y4m.data[offset..offset + y4m.frame_bytes]),
                ts,
                dur,
                Some(true),
                cursor + 1,
            )
        }
        ParsedMediaSource::Mp4(mp4) => {
            let stream = &mp4.streams[stream_idx];
            if let Some(vp9_fmt) = guard.streams[stream_idx]
                .vp9
                .as_deref()
                .and_then(|v| v.decoded_fmt)
            {
                let samples = stream.samples();
                let mut cur = cursor;
                let popped = {
                    let vp9 = guard.streams[stream_idx]
                        .vp9
                        .as_deref_mut()
                        .expect("vp9 state initialized");
                    loop {
                        if let Some(ready) = vp9.pending.pop_front() {
                            break Some(ready);
                        }
                        if cur < samples.len() && !is_drain {
                            let s = samples[cur];
                            let pts_100ns =
                                stream.sample_pts_100ns(cur).unwrap_or(s.timestamp_100ns);
                            if vp9.decoder.is_none() {
                                let mut dec = crate::mfplat_ebml::mfplat_vp9::Vp9Decoder::new();
                                if let Some(raw) = vp9.raw_vpcc.as_deref() {
                                    if let Ok(cfg) =
                                        crate::mfplat_ebml::mfplat_vp9::parse_vpcc_config(raw)
                                    {
                                        dec.set_vpcc_config(cfg);
                                    }
                                }
                                vp9.decoder = Some(dec);
                            }
                            let dec = vp9.decoder.as_mut().expect("initialized above");
                            let frames =
                                match dec.decode_packet(&mp4.data[s.offset..s.offset + s.size]) {
                                    Ok(f) => f,
                                    Err(hr) => return hr,
                                };
                            cur += 1;
                            if let Err(hr) = vp9.push_decoded_frames(
                                frames,
                                vp9_fmt,
                                pts_100ns,
                                s.duration_100ns,
                                s.is_keyframe,
                            ) {
                                return hr;
                            }
                        } else {
                            break None;
                        }
                    }
                };
                if let Some((bytes, ts, dur, is_key)) = popped {
                    (std::borrow::Cow::Owned(bytes), ts, dur, Some(is_key), cur)
                } else {
                    guard.streams[stream_idx].cursor = cur;
                    drop(guard);
                    if !pdw_actual_stream_index.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pdw_actual_stream_index, stream_idx as u32) };
                    }
                    if !pdw_stream_flags.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe {
                            ptr::write_unaligned(pdw_stream_flags, MF_SOURCE_READERF_ENDOFSTREAM)
                        };
                    }
                    if !pll_timestamp.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pll_timestamp, 0) };
                    }
                    return S_OK;
                }
            } else if let Some(av1_fmt) = guard.streams[stream_idx]
                .av1
                .as_deref()
                .and_then(|a| a.decoded_fmt)
            {
                let samples = stream.samples();
                let mut cur = cursor;
                let popped = {
                    let av1 = guard.streams[stream_idx]
                        .av1
                        .as_deref_mut()
                        .expect("av1 state initialized");
                    loop {
                        if let Some(ready) = av1.pending.pop_front() {
                            break Some(ready);
                        }
                        if cur < samples.len() && !is_drain {
                            let s = samples[cur];
                            let pts_100ns =
                                stream.sample_pts_100ns(cur).unwrap_or(s.timestamp_100ns);
                            if av1.decoder.is_none() {
                                let mut dec = crate::mfplat_ebml::mfplat_av1::Av1Decoder::new();
                                if let Some(raw) = av1.raw_av1c.as_deref() {
                                    if let Ok(cfg) =
                                        crate::mfplat_ebml::mfplat_av1::parse_av1c_config(raw)
                                    {
                                        if !cfg.config_obus.is_empty() {
                                            if let Err(hr) = dec.set_config_obus(&cfg.config_obus) {
                                                return hr;
                                            }
                                        }
                                    }
                                }
                                av1.decoder = Some(dec);
                            }
                            let dec = av1.decoder.as_mut().expect("initialized above");
                            let frames = match dec
                                .decode_temporal_unit(&mp4.data[s.offset..s.offset + s.size])
                            {
                                Ok(f) => f,
                                Err(hr) => return hr,
                            };
                            cur += 1;
                            if let Err(hr) = av1.push_decoded_frames(
                                frames,
                                av1_fmt,
                                pts_100ns,
                                s.duration_100ns,
                                s.is_keyframe,
                            ) {
                                return hr;
                            }
                        } else {
                            break None;
                        }
                    }
                };
                if let Some((bytes, ts, dur, is_key)) = popped {
                    (std::borrow::Cow::Owned(bytes), ts, dur, Some(is_key), cur)
                } else {
                    guard.streams[stream_idx].cursor = cur;
                    drop(guard);
                    if !pdw_actual_stream_index.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pdw_actual_stream_index, stream_idx as u32) };
                    }
                    if !pdw_stream_flags.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe {
                            ptr::write_unaligned(pdw_stream_flags, MF_SOURCE_READERF_ENDOFSTREAM)
                        };
                    }
                    if !pll_timestamp.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pll_timestamp, 0) };
                    }
                    if !pp_sample.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pp_sample, ptr::null_mut()) };
                    }
                    return S_OK;
                }
            } else if let Some(hevc_fmt) = guard.streams[stream_idx]
                .hevc
                .as_deref()
                .and_then(|h| h.decoded_fmt)
            {
                let samples = stream.samples();
                let mut cur = cursor;
                let popped = {
                    let hevc = guard.streams[stream_idx]
                        .hevc
                        .as_deref_mut()
                        .expect("hevc state initialized");
                    loop {
                        if let Some(ready) = hevc.pending.pop_front() {
                            break Some(ready);
                        }
                        if cur < samples.len() && !is_drain {
                            let s = samples[cur];
                            let pts_100ns =
                                stream.sample_pts_100ns(cur).unwrap_or(s.timestamp_100ns);
                            if hevc.decoder.is_none() {
                                let cfg = match &hevc.config {
                                    Some(Ok(c)) => c,
                                    Some(Err(hr)) => return *hr,
                                    None => return MF_E_TOPO_CODEC_NOT_FOUND,
                                };
                                let mut dec = crate::mfplat_h264::mfplat_hevc::HevcDecoder::new();
                                if let Err(hr) = dec.configure_hvcc(cfg) {
                                    return hr;
                                }
                                hevc.decoder = Some(dec);
                                hevc.flushed = false;
                            }
                            hevc.pts_pool
                                .push((pts_100ns, s.duration_100ns, s.is_keyframe));
                            let dec = hevc.decoder.as_mut().expect("initialized above");
                            let frames = match dec
                                .decode_mp4_sample(&mp4.data[s.offset..s.offset + s.size])
                            {
                                Ok(f) => f,
                                Err(hr) => return hr,
                            };
                            cur += 1;
                            if let Err(hr) = hevc.push_decoded_frames(
                                frames,
                                hevc_fmt,
                                pts_100ns,
                                s.duration_100ns,
                            ) {
                                return hr;
                            }
                        } else if !hevc.flushed {
                            hevc.flushed = true;
                            if let Some(dec) = hevc.decoder.as_mut() {
                                dec.flush();
                                let frames = dec.take_frames();
                                if let Err(hr) = hevc.push_decoded_frames(frames, hevc_fmt, 0, 0) {
                                    return hr;
                                }
                            }
                        } else {
                            break None;
                        }
                    }
                };
                if let Some((bytes, ts, dur, is_key)) = popped {
                    (std::borrow::Cow::Owned(bytes), ts, dur, Some(is_key), cur)
                } else {
                    guard.streams[stream_idx].cursor = cur;
                    drop(guard);
                    if !pdw_actual_stream_index.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pdw_actual_stream_index, stream_idx as u32) };
                    }
                    if !pdw_stream_flags.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe {
                            ptr::write_unaligned(pdw_stream_flags, MF_SOURCE_READERF_ENDOFSTREAM)
                        };
                    }
                    if !pll_timestamp.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pll_timestamp, 0) };
                    }
                    return S_OK;
                }
            } else {
                let smp = stream.samples()[cursor];
                let out_fmt = guard.streams[stream_idx].aac_fmt;
                if let (crate::mfplat_demux::DemuxStreamInfo::Audio { subtype, .. }, Some(fmt)) =
                    (stream, out_fmt)
                {
                    if *subtype == MF_AUDIO_FORMAT_AAC
                        && fmt != crate::mfplat_aac::AacOutputFormat::NativeAac
                    {
                        let asc = match &guard.streams[stream_idx].aac_config {
                            Some(Ok(cfg)) => cfg.clone(),
                            Some(Err(hr)) => return *hr,
                            None => return MF_E_TOPO_CODEC_NOT_FOUND,
                        };
                        let pcm_bytes = match crate::mfplat_aac::decode_mp4_aac_sample(
                            &mp4.data,
                            stream.samples(),
                            cursor,
                            &asc,
                            fmt,
                            &mut guard.streams[stream_idx].aac_decoder,
                        ) {
                            Ok(b) => b,
                            Err(hr) => return hr,
                        };
                        (
                            std::borrow::Cow::Owned(pcm_bytes),
                            smp.timestamp_100ns,
                            smp.duration_100ns,
                            Some(true),
                            cursor + 1,
                        )
                    } else {
                        (
                            std::borrow::Cow::Borrowed(
                                &mp4.data[smp.offset..smp.offset + smp.size],
                            ),
                            smp.timestamp_100ns,
                            smp.duration_100ns,
                            Some(smp.is_keyframe),
                            cursor + 1,
                        )
                    }
                } else if let (
                    crate::mfplat_demux::DemuxStreamInfo::Video { subtype, .. },
                    Some(h264_fmt),
                ) = (stream, guard.streams[stream_idx].h264_fmt)
                {
                    if *subtype == MF_VIDEO_FORMAT_H264
                        && h264_fmt != crate::mfplat_h264::H264OutputFormat::NativeH264
                    {
                        let avcc = match &guard.streams[stream_idx].h264_config {
                            Some(Ok(cfg)) => cfg.clone(),
                            Some(Err(hr)) => return *hr,
                            None => return MF_E_TOPO_CODEC_NOT_FOUND,
                        };
                        let decoded_bytes = match crate::mfplat_h264::decode_mp4_h264_sample(
                            &mp4.data[smp.offset..smp.offset + smp.size],
                            &avcc,
                            h264_fmt,
                            &mut guard.streams[stream_idx].h264_decoder,
                        ) {
                            Ok(b) => b,
                            Err(hr) => return hr,
                        };
                        (
                            std::borrow::Cow::Owned(decoded_bytes),
                            smp.timestamp_100ns,
                            smp.duration_100ns,
                            Some(smp.is_keyframe),
                            cursor + 1,
                        )
                    } else {
                        (
                            std::borrow::Cow::Borrowed(
                                &mp4.data[smp.offset..smp.offset + smp.size],
                            ),
                            smp.timestamp_100ns,
                            smp.duration_100ns,
                            Some(smp.is_keyframe),
                            cursor + 1,
                        )
                    }
                } else if let crate::mfplat_demux::DemuxStreamInfo::Video { subtype, .. } = stream {
                    let ts = if *subtype == MF_VIDEO_FORMAT_HEVC {
                        stream
                            .sample_pts_100ns(cursor)
                            .unwrap_or(smp.timestamp_100ns)
                    } else {
                        smp.timestamp_100ns
                    };
                    (
                        std::borrow::Cow::Borrowed(&mp4.data[smp.offset..smp.offset + smp.size]),
                        ts,
                        smp.duration_100ns,
                        Some(smp.is_keyframe),
                        cursor + 1,
                    )
                } else {
                    (
                        std::borrow::Cow::Borrowed(&mp4.data[smp.offset..smp.offset + smp.size]),
                        smp.timestamp_100ns,
                        smp.duration_100ns,
                        Some(smp.is_keyframe),
                        cursor + 1,
                    )
                }
            }
        }
        ParsedMediaSource::Ebml(ebml) => match &ebml.streams[stream_idx] {
            crate::mfplat_ebml::EbmlStreamInfo::Audio {
                subtype,
                channels,
                codec_private,
                codec_delay_ns,
                sample_discard_padding_ns,
                samples,
                ..
            } if *subtype == crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS => {
                let out_fmt = guard.streams[stream_idx]
                    .opus_fmt
                    .unwrap_or(mfplat_opus::OpusOutputFormat::NativeOpus);
                if out_fmt == mfplat_opus::OpusOutputFormat::NativeOpus {
                    let smp = samples[cursor];
                    (
                        std::borrow::Cow::Borrowed(&ebml.data[smp.offset..smp.offset + smp.size]),
                        smp.timestamp_100ns,
                        smp.duration_100ns,
                        Some(smp.is_keyframe),
                        cursor + 1,
                    )
                } else {
                    let pre_skip_hint =
                        mfplat_opus::codec_delay_ns_to_pre_skip_u16(*codec_delay_ns);
                    match mfplat_opus::decode_demuxed_opus_sample_with_discard(
                        &ebml.data,
                        samples,
                        sample_discard_padding_ns,
                        cursor,
                        codec_private,
                        *channels,
                        pre_skip_hint,
                        None,
                        out_fmt,
                        &mut guard.streams[stream_idx].opus_decoder,
                    ) {
                        Ok((bytes, ts, dur, next_cur)) => (
                            std::borrow::Cow::Owned(bytes),
                            ts,
                            dur,
                            Some(true),
                            next_cur,
                        ),
                        Err(hr) => {
                            let _ = hr;
                            guard.streams[stream_idx].cursor = samples.len();
                            if !pdw_actual_stream_index.is_null() {
                                // SAFETY: Validated writable above.
                                unsafe {
                                    ptr::write_unaligned(pdw_actual_stream_index, stream_idx as u32)
                                };
                            }
                            if !pdw_stream_flags.is_null() {
                                // SAFETY: Validated writable above.
                                unsafe {
                                    ptr::write_unaligned(
                                        pdw_stream_flags,
                                        MF_SOURCE_READERF_ENDOFSTREAM,
                                    )
                                };
                            }
                            if !pll_timestamp.is_null() {
                                // SAFETY: Validated writable above.
                                unsafe { ptr::write_unaligned(pll_timestamp, 0) };
                            }
                            if !pp_sample.is_null() {
                                // SAFETY: Validated writable above.
                                unsafe { ptr::write_unaligned(pp_sample, ptr::null_mut()) };
                            }
                            return S_OK;
                        }
                    }
                }
            }
            crate::mfplat_ebml::EbmlStreamInfo::Video {
                subtype, samples, ..
            } if *subtype == MF_VIDEO_FORMAT_VP90
                && guard.streams[stream_idx]
                    .vp9
                    .as_deref()
                    .and_then(|v| v.decoded_fmt)
                    .is_some() =>
            {
                let vp9_fmt = guard.streams[stream_idx]
                    .vp9
                    .as_deref()
                    .and_then(|v| v.decoded_fmt)
                    .expect("checked above");
                let mut cur = cursor;
                let popped = {
                    let vp9 = guard.streams[stream_idx]
                        .vp9
                        .as_deref_mut()
                        .expect("vp9 state initialized");
                    loop {
                        if let Some(ready) = vp9.pending.pop_front() {
                            break Some(ready);
                        }
                        if cur < samples.len() && !is_drain {
                            let s = samples[cur];
                            if vp9.decoder.is_none() {
                                let mut dec = crate::mfplat_ebml::mfplat_vp9::Vp9Decoder::new();
                                if let Some(raw) = vp9.raw_vpcc.as_deref() {
                                    if let Ok(cfg) =
                                        crate::mfplat_ebml::mfplat_vp9::parse_vpcc_config(raw)
                                    {
                                        dec.set_vpcc_config(cfg);
                                    }
                                }
                                vp9.decoder = Some(dec);
                            }
                            let dec = vp9.decoder.as_mut().expect("initialized above");
                            let frames =
                                match dec.decode_packet(&ebml.data[s.offset..s.offset + s.size]) {
                                    Ok(f) => f,
                                    Err(hr) => return hr,
                                };
                            cur += 1;
                            if let Err(hr) = vp9.push_decoded_frames(
                                frames,
                                vp9_fmt,
                                s.timestamp_100ns,
                                s.duration_100ns,
                                s.is_keyframe,
                            ) {
                                return hr;
                            }
                        } else {
                            break None;
                        }
                    }
                };
                if let Some((bytes, ts, dur, is_key)) = popped {
                    (std::borrow::Cow::Owned(bytes), ts, dur, Some(is_key), cur)
                } else {
                    guard.streams[stream_idx].cursor = cur;
                    drop(guard);
                    if !pdw_actual_stream_index.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pdw_actual_stream_index, stream_idx as u32) };
                    }
                    if !pdw_stream_flags.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe {
                            ptr::write_unaligned(pdw_stream_flags, MF_SOURCE_READERF_ENDOFSTREAM)
                        };
                    }
                    if !pll_timestamp.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pll_timestamp, 0) };
                    }
                    return S_OK;
                }
            }
            crate::mfplat_ebml::EbmlStreamInfo::Video {
                subtype, samples, ..
            } if *subtype == MF_VIDEO_FORMAT_AV01
                && guard.streams[stream_idx]
                    .av1
                    .as_deref()
                    .and_then(|a| a.decoded_fmt)
                    .is_some() =>
            {
                let av1_fmt = guard.streams[stream_idx]
                    .av1
                    .as_deref()
                    .and_then(|a| a.decoded_fmt)
                    .expect("checked above");
                let mut cur = cursor;
                let popped = {
                    let av1 = guard.streams[stream_idx]
                        .av1
                        .as_deref_mut()
                        .expect("av1 state initialized");
                    loop {
                        if let Some(ready) = av1.pending.pop_front() {
                            break Some(ready);
                        }
                        if cur < samples.len() && !is_drain {
                            let s = samples[cur];
                            if av1.decoder.is_none() {
                                let mut dec = crate::mfplat_ebml::mfplat_av1::Av1Decoder::new();
                                if let Some(raw) = av1.raw_av1c.as_deref() {
                                    if let Ok(cfg) =
                                        crate::mfplat_ebml::mfplat_av1::parse_av1c_config(raw)
                                    {
                                        if !cfg.config_obus.is_empty() {
                                            if let Err(hr) = dec.set_config_obus(&cfg.config_obus) {
                                                return hr;
                                            }
                                        }
                                    }
                                }
                                av1.decoder = Some(dec);
                            }
                            let dec = av1.decoder.as_mut().expect("initialized above");
                            let frames = match dec
                                .decode_temporal_unit(&ebml.data[s.offset..s.offset + s.size])
                            {
                                Ok(f) => f,
                                Err(hr) => return hr,
                            };
                            cur += 1;
                            if let Err(hr) = av1.push_decoded_frames(
                                frames,
                                av1_fmt,
                                s.timestamp_100ns,
                                s.duration_100ns,
                                s.is_keyframe,
                            ) {
                                return hr;
                            }
                        } else {
                            break None;
                        }
                    }
                };
                if let Some((bytes, ts, dur, is_key)) = popped {
                    (std::borrow::Cow::Owned(bytes), ts, dur, Some(is_key), cur)
                } else {
                    guard.streams[stream_idx].cursor = cur;
                    drop(guard);
                    if !pdw_actual_stream_index.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pdw_actual_stream_index, stream_idx as u32) };
                    }
                    if !pdw_stream_flags.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe {
                            ptr::write_unaligned(pdw_stream_flags, MF_SOURCE_READERF_ENDOFSTREAM)
                        };
                    }
                    if !pll_timestamp.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pll_timestamp, 0) };
                    }
                    if !pp_sample.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pp_sample, ptr::null_mut()) };
                    }
                    return S_OK;
                }
            }
            st => {
                let smp = st.samples()[cursor];
                (
                    std::borrow::Cow::Borrowed(&ebml.data[smp.offset..smp.offset + smp.size]),
                    smp.timestamp_100ns,
                    smp.duration_100ns,
                    Some(smp.is_keyframe),
                    cursor + 1,
                )
            }
        },
        ParsedMediaSource::Flac(flac) => {
            let fmt = guard.streams[stream_idx].flac_fmt.unwrap_or_else(|| {
                crate::mfplat_ogg_flac::FlacOutputFormat::default_for_bps(flac.info.bits_per_sample)
            });
            let frame = &flac.frames[cursor];
            (
                std::borrow::Cow::Owned(flac.encode_frame_bytes(cursor, fmt)),
                frame.timestamp_100ns,
                frame.duration_100ns,
                Some(true),
                cursor + 1,
            )
        }
        ParsedMediaSource::Ogg(ogg) => match &ogg.streams[stream_idx] {
            crate::mfplat_ogg_flac::OggStreamInfo::CompressedAudio {
                subtype,
                channels,
                pre_skip,
                header_data,
                duration_100ns,
                samples,
                ..
            } if *subtype == crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS => {
                let out_fmt = guard.streams[stream_idx]
                    .opus_fmt
                    .unwrap_or(mfplat_opus::OpusOutputFormat::NativeOpus);
                if out_fmt == mfplat_opus::OpusOutputFormat::NativeOpus {
                    let smp = samples[cursor];
                    (
                        std::borrow::Cow::Borrowed(
                            &ogg.packet_arena[smp.offset..smp.offset + smp.size],
                        ),
                        smp.timestamp_100ns,
                        smp.duration_100ns,
                        Some(smp.is_keyframe),
                        cursor + 1,
                    )
                } else {
                    let max_frames = (*duration_100ns > 0)
                        .then(|| mfplat_opus::ogg_duration_100ns_to_samples_48k(*duration_100ns));
                    match mfplat_opus::decode_demuxed_opus_sample(
                        &ogg.packet_arena,
                        samples,
                        cursor,
                        header_data,
                        *channels,
                        *pre_skip,
                        max_frames,
                        out_fmt,
                        &mut guard.streams[stream_idx].opus_decoder,
                    ) {
                        Ok((bytes, ts, dur, next_cur)) => (
                            std::borrow::Cow::Owned(bytes),
                            ts,
                            dur,
                            Some(true),
                            next_cur,
                        ),
                        Err(hr) => {
                            let _ = hr;
                            guard.streams[stream_idx].cursor = samples.len();
                            if !pdw_actual_stream_index.is_null() {
                                // SAFETY: Validated writable above.
                                unsafe {
                                    ptr::write_unaligned(pdw_actual_stream_index, stream_idx as u32)
                                };
                            }
                            if !pdw_stream_flags.is_null() {
                                // SAFETY: Validated writable above.
                                unsafe {
                                    ptr::write_unaligned(
                                        pdw_stream_flags,
                                        MF_SOURCE_READERF_ENDOFSTREAM,
                                    )
                                };
                            }
                            if !pll_timestamp.is_null() {
                                // SAFETY: Validated writable above.
                                unsafe { ptr::write_unaligned(pll_timestamp, 0) };
                            }
                            if !pp_sample.is_null() {
                                // SAFETY: Validated writable above.
                                unsafe { ptr::write_unaligned(pp_sample, ptr::null_mut()) };
                            }
                            return S_OK;
                        }
                    }
                }
            }
            crate::mfplat_ogg_flac::OggStreamInfo::CompressedAudio { samples, .. }
            | crate::mfplat_ogg_flac::OggStreamInfo::CompressedVideo { samples, .. } => {
                let smp = samples[cursor];
                (
                    std::borrow::Cow::Borrowed(
                        &ogg.packet_arena[smp.offset..smp.offset + smp.size],
                    ),
                    smp.timestamp_100ns,
                    smp.duration_100ns,
                    Some(smp.is_keyframe),
                    cursor + 1,
                )
            }
            crate::mfplat_ogg_flac::OggStreamInfo::FlacAudio { flac, .. } => {
                let fmt = guard.streams[stream_idx].flac_fmt.unwrap_or_else(|| {
                    crate::mfplat_ogg_flac::FlacOutputFormat::default_for_bps(
                        flac.info.bits_per_sample,
                    )
                });
                let frame = &flac.frames[cursor];
                (
                    std::borrow::Cow::Owned(flac.encode_frame_bytes(cursor, fmt)),
                    frame.timestamp_100ns,
                    frame.duration_100ns,
                    Some(true),
                    cursor + 1,
                )
            }
            crate::mfplat_ogg_flac::OggStreamInfo::VorbisAudio {
                headers, samples, ..
            } => {
                let out_fmt = guard.streams[stream_idx]
                    .vorbis_fmt
                    .unwrap_or(crate::mfplat_vorbis::VorbisOutputFormat::Pcm16);
                match crate::mfplat_vorbis::decode_ogg_vorbis_sample(
                    headers,
                    &ogg.packet_arena,
                    samples,
                    cursor,
                    out_fmt,
                    &mut guard.streams[stream_idx].vorbis_decoder,
                ) {
                    Ok((bytes, ts, dur, next_cur)) => (
                        std::borrow::Cow::Owned(bytes),
                        ts,
                        dur,
                        Some(true),
                        next_cur,
                    ),
                    Err(hr) if hr == MF_E_END_OF_STREAM => {
                        guard.streams[stream_idx].cursor = samples.len();
                        if !pdw_actual_stream_index.is_null() {
                            // SAFETY: Validated writable above.
                            unsafe {
                                ptr::write_unaligned(pdw_actual_stream_index, stream_idx as u32)
                            };
                        }
                        if !pdw_stream_flags.is_null() {
                            // SAFETY: Validated writable above.
                            unsafe {
                                ptr::write_unaligned(
                                    pdw_stream_flags,
                                    MF_SOURCE_READERF_ENDOFSTREAM,
                                )
                            };
                        }
                        if !pll_timestamp.is_null() {
                            // SAFETY: Validated writable above.
                            unsafe { ptr::write_unaligned(pll_timestamp, 0) };
                        }
                        return S_OK;
                    }
                    Err(hr) => return hr,
                }
            }
        },
        ParsedMediaSource::Avi(avi) => match &avi.streams[stream_idx] {
            crate::mfplat_avi::AviStreamInfo::Video { samples, .. }
            | crate::mfplat_avi::AviStreamInfo::PcmAudio { samples, .. }
            | crate::mfplat_avi::AviStreamInfo::CompressedAudio { samples, .. } => {
                let smp = samples[cursor];
                (
                    std::borrow::Cow::Borrowed(&avi.data[smp.offset..smp.offset + smp.size]),
                    smp.timestamp_100ns,
                    smp.duration_100ns,
                    Some(smp.is_keyframe),
                    cursor + 1,
                )
            }
            crate::mfplat_avi::AviStreamInfo::CompressedWavAudio { decoded, .. } => {
                let out_fmt = guard.streams[stream_idx]
                    .compressed_wav_fmt
                    .unwrap_or_default();
                let chunk_frames = guard.streams[stream_idx].chunk_frames;
                match decoded.read_decoded_chunk(cursor, chunk_frames, out_fmt) {
                    Ok(Some(chunk)) => (
                        std::borrow::Cow::Owned(chunk.data),
                        chunk.timestamp_100ns,
                        chunk.duration_100ns,
                        None,
                        chunk.next_cursor,
                    ),
                    Ok(None) => return MF_E_END_OF_STREAM,
                    Err(hr) => return hr,
                }
            }
        },
        ParsedMediaSource::Mp3(mp3) => {
            let out_fmt = guard.streams[stream_idx].mp3_fmt.unwrap_or_default();
            let frame_meta = mp3.frames[cursor];
            let pcm_bytes = match crate::mfplat_mp3::decode_parsed_mp3_frame(
                mp3,
                cursor,
                out_fmt,
                &mut guard.streams[stream_idx].mp3_decoder,
            ) {
                Ok(b) => b,
                Err(hr) => return hr,
            };
            (
                std::borrow::Cow::Owned(pcm_bytes),
                frame_meta.timestamp_100ns,
                frame_meta.duration_100ns,
                Some(true),
                cursor + 1,
            )
        }
        ParsedMediaSource::AdtsAac(aac) => {
            let out_fmt = guard.streams[stream_idx].aac_fmt.unwrap_or_default();
            let frame_meta = aac.frames[cursor];
            let pcm_bytes = match crate::mfplat_aac::decode_adts_aac_frame(
                aac,
                cursor,
                out_fmt,
                &mut guard.streams[stream_idx].aac_decoder,
            ) {
                Ok(b) => b,
                Err(hr) => return hr,
            };
            (
                std::borrow::Cow::Owned(pcm_bytes),
                frame_meta.timestamp_100ns,
                frame_meta.duration_100ns,
                Some(true),
                cursor + 1,
            )
        }
        ParsedMediaSource::AnnexBH264(h264) => {
            let out_fmt = guard.streams[stream_idx]
                .h264_fmt
                .unwrap_or(crate::mfplat_h264::H264OutputFormat::NativeH264);
            let au_meta = h264.access_units[cursor];
            let frame_bytes = match crate::mfplat_h264::decode_annex_b_h264_frame(
                h264,
                cursor,
                out_fmt,
                &mut guard.streams[stream_idx].h264_decoder,
            ) {
                Ok(b) => b,
                Err(hr) => return hr,
            };
            (
                std::borrow::Cow::Owned(frame_bytes),
                au_meta.timestamp_100ns,
                au_meta.duration_100ns,
                Some(au_meta.is_keyframe),
                cursor + 1,
            )
        }
    };

    if !pp_sample.is_null() {
        let buf_state = match MfMediaBufferState::new(slice.len(), 16) {
            Ok(b) => b,
            Err(hr) => return hr,
        };
        let write_hr = buf_state.write_bytes(slice.as_ref());
        if write_hr != S_OK {
            return write_hr;
        }
        let buf_obj = alloc_mf_com(
            MfComPayload::MediaBuffer(Arc::new(buf_state)),
            sr.tracker.clone(),
        );
        let Ok(buf_ref) = ComUnknownRef::from_owned(buf_obj.cast()) else {
            return E_FAIL;
        };
        let sample_state = Arc::new(MfSampleState::new());
        sample_state.set_sample_time(timestamp_100ns);
        sample_state.set_sample_duration(duration_100ns);
        sample_state.set_sample_flags(0);
        if let Some(is_clean) = clean_point {
            let attr_hr = sample_state
                .attributes()
                .set_u32(MF_SAMPLE_EXTENSION_CLEAN_POINT, u32::from(is_clean));
            if attr_hr != S_OK {
                return attr_hr;
            }
        }
        {
            let mut s_guard = sample_state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            s_guard.buffers.push(buf_ref);
        }
        let sample_obj = alloc_mf_com(MfComPayload::Sample(sample_state), sr.tracker.clone());
        // SAFETY: `pp_sample` was validated writable above.
        unsafe { ptr::write_unaligned(pp_sample, sample_obj) };
    }

    guard.streams[stream_idx].cursor = next_cursor;
    drop(guard);

    if !pdw_actual_stream_index.is_null() {
        // SAFETY: Validated writable above.
        unsafe { ptr::write_unaligned(pdw_actual_stream_index, stream_idx as u32) };
    }
    if !pdw_stream_flags.is_null() {
        // SAFETY: Validated writable above.
        unsafe { ptr::write_unaligned(pdw_stream_flags, 0) };
    }
    if !pll_timestamp.is_null() {
        // SAFETY: Validated writable above.
        unsafe { ptr::write_unaligned(pll_timestamp, timestamp_100ns) };
    }
    S_OK
}

unsafe fn mf_sr_flush_impl(this: *mut MfComObject, dw_stream_index: u32) -> i32 {
    let Ok(sr) = (unsafe { source_reader_of(this) }) else {
        return E_INVALIDARG;
    };
    let mut guard = sr
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if dw_stream_index == MF_SOURCE_READER_ALL_STREAMS {
        for st in &mut guard.streams {
            if let Some(hevc) = st.hevc.as_deref_mut() {
                hevc.reset_decoder();
            }
            if let Some(av1) = st.av1.as_deref_mut() {
                av1.reset_decoder();
            }
            if let Some(vp9) = st.vp9.as_deref_mut() {
                vp9.reset_decoder();
            }
        }
        return S_OK;
    }
    let Ok(idx) = sr.resolve_stream_index(dw_stream_index) else {
        return MF_E_INVALIDSTREAMNUMBER;
    };
    if let Some(hevc) = guard.streams[idx].hevc.as_deref_mut() {
        hevc.reset_decoder();
    }
    if let Some(av1) = guard.streams[idx].av1.as_deref_mut() {
        av1.reset_decoder();
    }
    if let Some(vp9) = guard.streams[idx].vp9.as_deref_mut() {
        vp9.reset_decoder();
    }
    S_OK
}

unsafe fn mf_sr_get_service_for_stream_impl(
    this: *mut MfComObject,
    _dw_stream_index: u32,
    _guid_service: *const Guid,
    _riid: *const Guid,
    ppv_object: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(ppv_object) }.is_err() {
        return E_POINTER;
    }
    if unsafe { source_reader_of(this) }.is_err() {
        return E_INVALIDARG;
    }
    MF_E_UNSUPPORTED_SERVICE
}

unsafe fn mf_sr_get_presentation_attribute_impl(
    this: *mut MfComObject,
    dw_stream_index: u32,
    guid_attribute: *const Guid,
    pvar_attribute: *mut MfPropVariant,
) -> i32 {
    if !is_valid_guest_mut_ptr(pvar_attribute) {
        return E_POINTER;
    }
    // SAFETY: `pvar_attribute` was validated writable above.
    unsafe { ptr::write_unaligned(pvar_attribute, MfPropVariant::empty()) };
    let Ok(sr) = (unsafe { source_reader_of(this) }) else {
        return E_INVALIDARG;
    };
    let duration_100ns = if dw_stream_index == MF_SOURCE_READER_ALL_STREAMS {
        sr.container_duration_100ns()
    } else {
        match sr.resolve_stream_index(dw_stream_index) {
            Ok(idx) => sr.stream_duration_100ns(idx),
            Err(hr) => return hr,
        }
    };
    let Ok(attr) = (unsafe { read_guid_arg(guid_attribute) }) else {
        return E_INVALIDARG;
    };
    if attr == MF_PD_DURATION {
        // SAFETY: `pvar_attribute` was validated writable above.
        unsafe {
            ptr::write_unaligned(pvar_attribute, MfPropVariant::from_u64(duration_100ns));
        }
        return S_OK;
    }
    MF_E_ATTRIBUTENOTFOUND
}

// ---- Win64 ABI VTable Thunks & Static VTables ----

#[cfg(target_arch = "x86_64")]
pub(crate) type MfSampleAddBufFn =
    unsafe extern "win64" fn(*mut MfComObject, *mut MfComObject) -> i32;
#[cfg(not(target_arch = "x86_64"))]
pub(crate) type MfSampleAddBufFn =
    unsafe extern "system" fn(*mut MfComObject, *mut MfComObject) -> i32;

pub(crate) unsafe fn mf_qi_forward(
    this: *mut MfComObject,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    unsafe { mf_qi_impl(this, riid, ppv) }
}

pub(crate) unsafe fn mf_ar_forward(this: *mut MfComObject) -> u32 {
    unsafe { mf_add_ref_impl(this) }
}

mf_com_fn!(mf_qi(this: *mut MfComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => mf_qi_impl);
mf_com_fn!(mf_ar(this: *mut MfComObject) -> u32 => mf_add_ref_impl);
mf_com_fn!(mf_rl(this: *mut MfComObject) -> u32 => mf_release_impl);

mf_com_fn!(mf_attr_get_item(this: *mut MfComObject, k: *const Guid, pv: *mut MfPropVariant) -> i32 => mf_attr_get_item_impl);
mf_com_fn!(mf_attr_get_item_type(this: *mut MfComObject, k: *const Guid, pt: *mut u32) -> i32 => mf_attr_get_item_type_impl);
mf_com_fn!(mf_attr_compare_item(this: *mut MfComObject, k: *const Guid, v: *const MfPropVariant, pb: *mut i32) -> i32 => mf_attr_compare_item_impl);
mf_com_fn!(mf_attr_compare(this: *mut MfComObject, theirs: *mut MfComObject, mt: u32, pb: *mut i32) -> i32 => mf_attr_compare_impl);
mf_com_fn!(mf_attr_get_u32(this: *mut MfComObject, k: *const Guid, pu: *mut u32) -> i32 => mf_attr_get_u32_impl);
mf_com_fn!(mf_attr_get_u64(this: *mut MfComObject, k: *const Guid, pu: *mut u64) -> i32 => mf_attr_get_u64_impl);
mf_com_fn!(mf_attr_get_double(this: *mut MfComObject, k: *const Guid, pf: *mut f64) -> i32 => mf_attr_get_double_impl);
mf_com_fn!(mf_attr_get_guid(this: *mut MfComObject, k: *const Guid, pg: *mut Guid) -> i32 => mf_attr_get_guid_impl);
mf_com_fn!(mf_attr_get_str_len(this: *mut MfComObject, k: *const Guid, pc: *mut u32) -> i32 => mf_attr_get_string_length_impl);
mf_com_fn!(mf_attr_get_str(this: *mut MfComObject, k: *const Guid, pw: *mut u16, cch: u32, pc: *mut u32) -> i32 => mf_attr_get_string_impl);
mf_com_fn!(mf_attr_get_alloc_str(this: *mut MfComObject, k: *const Guid, ppw: *mut *mut u16, pc: *mut u32) -> i32 => mf_attr_get_allocated_string_impl);
mf_com_fn!(mf_attr_get_blob_sz(this: *mut MfComObject, k: *const Guid, pc: *mut u32) -> i32 => mf_attr_get_blob_size_impl);
mf_com_fn!(mf_attr_get_blob(this: *mut MfComObject, k: *const Guid, pb: *mut u8, cb: u32, pc: *mut u32) -> i32 => mf_attr_get_blob_impl);
mf_com_fn!(mf_attr_get_alloc_blob(this: *mut MfComObject, k: *const Guid, ppb: *mut *mut u8, pc: *mut u32) -> i32 => mf_attr_get_allocated_blob_impl);
mf_com_fn!(mf_attr_get_unk(this: *mut MfComObject, k: *const Guid, r: *const Guid, ppv: *mut *mut c_void) -> i32 => mf_attr_get_unknown_impl);
mf_com_fn!(mf_attr_set_item(this: *mut MfComObject, k: *const Guid, v: *const MfPropVariant) -> i32 => mf_attr_set_item_impl);
mf_com_fn!(mf_attr_del_item(this: *mut MfComObject, k: *const Guid) -> i32 => mf_attr_delete_item_impl);
mf_com_fn!(mf_attr_del_all(this: *mut MfComObject) -> i32 => mf_attr_delete_all_items_impl);
mf_com_fn!(mf_attr_set_u32(this: *mut MfComObject, k: *const Guid, v: u32) -> i32 => mf_attr_set_u32_impl);
mf_com_fn!(mf_attr_set_u64(this: *mut MfComObject, k: *const Guid, v: u64) -> i32 => mf_attr_set_u64_impl);
mf_com_fn!(mf_attr_set_double(this: *mut MfComObject, k: *const Guid, v: f64) -> i32 => mf_attr_set_double_impl);
mf_com_fn!(mf_attr_set_guid(this: *mut MfComObject, k: *const Guid, v: *const Guid) -> i32 => mf_attr_set_guid_impl);
mf_com_fn!(mf_attr_set_str(this: *mut MfComObject, k: *const Guid, v: *const u16) -> i32 => mf_attr_set_string_impl);
mf_com_fn!(mf_attr_set_blob(this: *mut MfComObject, k: *const Guid, pb: *const u8, cb: u32) -> i32 => mf_attr_set_blob_impl);
mf_com_fn!(mf_attr_set_unk(this: *mut MfComObject, k: *const Guid, pu: *mut c_void) -> i32 => mf_attr_set_unknown_impl);
mf_com_fn!(mf_attr_lock(this: *mut MfComObject) -> i32 => mf_attr_lock_store_impl);
mf_com_fn!(mf_attr_unlock(this: *mut MfComObject) -> i32 => mf_attr_unlock_store_impl);
mf_com_fn!(mf_attr_get_count(this: *mut MfComObject, pc: *mut u32) -> i32 => mf_attr_get_count_impl);
mf_com_fn!(mf_attr_get_by_idx(this: *mut MfComObject, idx: u32, pg: *mut Guid, pv: *mut MfPropVariant) -> i32 => mf_attr_get_item_by_index_impl);
mf_com_fn!(mf_attr_copy_all(this: *mut MfComObject, dest: *mut MfComObject) -> i32 => mf_attr_copy_all_items_impl);

mf_com_fn!(mf_mt_get_major_type(this: *mut MfComObject, pg: *mut Guid) -> i32 => mf_mt_get_major_type_impl);
mf_com_fn!(mf_mt_is_compressed(this: *mut MfComObject, pf: *mut i32) -> i32 => mf_mt_is_compressed_format_impl);
mf_com_fn!(mf_mt_is_equal(this: *mut MfComObject, mt: *mut MfComObject, pf: *mut u32) -> i32 => mf_mt_is_equal_impl);
mf_com_fn!(mf_mt_get_repr(this: *mut MfComObject, g: Guid, ppv: *mut *mut c_void) -> i32 => mf_mt_get_representation_impl);
mf_com_fn!(mf_mt_free_repr(this: *mut MfComObject, g: Guid, pv: *mut c_void) -> i32 => mf_mt_free_representation_impl);

mf_com_fn!(mf_buf_lock(this: *mut MfComObject, ppb: *mut *mut u8, pmax: *mut u32, pcur: *mut u32) -> i32 => mf_buf_lock_impl);
mf_com_fn!(mf_buf_unlock(this: *mut MfComObject) -> i32 => mf_buf_unlock_impl);
mf_com_fn!(mf_buf_get_cur_len(this: *mut MfComObject, pcur: *mut u32) -> i32 => mf_buf_get_current_length_impl);
mf_com_fn!(mf_buf_set_cur_len(this: *mut MfComObject, cur: u32) -> i32 => mf_buf_set_current_length_impl);
mf_com_fn!(mf_buf_get_max_len(this: *mut MfComObject, pmax: *mut u32) -> i32 => mf_buf_get_max_length_impl);

mf_com_fn!(mf_smp_get_flags(this: *mut MfComObject, pf: *mut u32) -> i32 => mf_sample_get_flags_impl);
mf_com_fn!(mf_smp_set_flags(this: *mut MfComObject, f: u32) -> i32 => mf_sample_set_flags_impl);
mf_com_fn!(mf_smp_get_time(this: *mut MfComObject, pt: *mut i64) -> i32 => mf_sample_get_time_impl);
mf_com_fn!(mf_smp_set_time(this: *mut MfComObject, t: i64) -> i32 => mf_sample_set_time_impl);
mf_com_fn!(mf_smp_get_dur(this: *mut MfComObject, pd: *mut i64) -> i32 => mf_sample_get_duration_impl);
mf_com_fn!(mf_smp_set_dur(this: *mut MfComObject, d: i64) -> i32 => mf_sample_set_duration_impl);
mf_com_fn!(mf_smp_get_buf_cnt(this: *mut MfComObject, pc: *mut u32) -> i32 => mf_sample_get_buffer_count_impl);
mf_com_fn!(mf_smp_get_buf_idx(this: *mut MfComObject, idx: u32, ppb: *mut *mut MfComObject) -> i32 => mf_sample_get_buffer_by_index_impl);
mf_com_fn!(mf_smp_to_contig(this: *mut MfComObject, ppb: *mut *mut MfComObject) -> i32 => mf_sample_convert_to_contiguous_buffer_impl);
mf_com_fn!(mf_smp_add_buf(this: *mut MfComObject, pb: *mut MfComObject) -> i32 => mf_sample_add_buffer_impl);
mf_com_fn!(mf_smp_rem_buf_idx(this: *mut MfComObject, idx: u32) -> i32 => mf_sample_remove_buffer_by_index_impl);
mf_com_fn!(mf_smp_rem_all(this: *mut MfComObject) -> i32 => mf_sample_remove_all_buffers_impl);
mf_com_fn!(mf_smp_get_tot_len(this: *mut MfComObject, ptot: *mut u32) -> i32 => mf_sample_get_total_length_impl);
mf_com_fn!(mf_smp_copy_to_buf(this: *mut MfComObject, pb: *mut MfComObject) -> i32 => mf_sample_copy_to_buffer_impl);

mf_com_fn!(mf_bs_get_caps(this: *mut MfComObject, pdw: *mut u32) -> i32 => mf_bs_get_caps_impl);
mf_com_fn!(mf_bs_get_len(this: *mut MfComObject, pqw: *mut u64) -> i32 => mf_bs_get_length_impl);
mf_com_fn!(mf_bs_set_len(this: *mut MfComObject, qw: u64) -> i32 => mf_bs_set_length_impl);
mf_com_fn!(mf_bs_get_pos(this: *mut MfComObject, pqw: *mut u64) -> i32 => mf_bs_get_pos_impl);
mf_com_fn!(mf_bs_set_pos(this: *mut MfComObject, qw: u64) -> i32 => mf_bs_set_pos_impl);
mf_com_fn!(mf_bs_is_eos(this: *mut MfComObject, pf: *mut i32) -> i32 => mf_bs_is_eos_impl);
mf_com_fn!(mf_bs_read(this: *mut MfComObject, pb: *mut u8, cb: u32, pcb: *mut u32) -> i32 => mf_bs_read_impl);
mf_com_fn!(mf_bs_begin_read(this: *mut MfComObject, pb: *mut c_void, cb: u32, pcb: *mut c_void, ps: *mut c_void) -> i32 => mf_bs_not_impl_4);
mf_com_fn!(mf_bs_end_read(this: *mut MfComObject, pr: *mut c_void, pcb: *mut u32) -> i32 => mf_bs_not_impl_2);
mf_com_fn!(mf_bs_write(this: *mut MfComObject, pb: *const u8, cb: u32, pcb: *mut u32) -> i32 => mf_bs_write_impl);
mf_com_fn!(mf_bs_begin_write(this: *mut MfComObject, pb: *mut c_void, cb: u32, pcb: *mut c_void, ps: *mut c_void) -> i32 => mf_bs_not_impl_4);
mf_com_fn!(mf_bs_end_write(this: *mut MfComObject, pr: *mut c_void, pcb: *mut u32) -> i32 => mf_bs_not_impl_2);
mf_com_fn!(mf_bs_seek(this: *mut MfComObject, org: u32, off: i64, flg: u32, pqw: *mut u64) -> i32 => mf_bs_seek_impl);
mf_com_fn!(mf_bs_flush(this: *mut MfComObject) -> i32 => mf_bs_flush_impl);
mf_com_fn!(mf_bs_close(this: *mut MfComObject) -> i32 => mf_bs_close_impl);

mf_com_fn!(mf_sr_get_stream_sel(this: *mut MfComObject, idx: u32, pf: *mut i32) -> i32 => mf_sr_get_stream_selection_impl);
mf_com_fn!(mf_sr_set_stream_sel(this: *mut MfComObject, idx: u32, f: i32) -> i32 => mf_sr_set_stream_selection_impl);
mf_com_fn!(mf_sr_get_native_mt(this: *mut MfComObject, idx: u32, mti: u32, ppmt: *mut *mut MfComObject) -> i32 => mf_sr_get_native_media_type_impl);
mf_com_fn!(mf_sr_get_cur_mt(this: *mut MfComObject, idx: u32, ppmt: *mut *mut MfComObject) -> i32 => mf_sr_get_current_media_type_impl);
mf_com_fn!(mf_sr_set_cur_mt(this: *mut MfComObject, idx: u32, pres: *mut u32, pmt: *mut MfComObject) -> i32 => mf_sr_set_current_media_type_impl);
mf_com_fn!(mf_sr_set_cur_pos(this: *mut MfComObject, gfmt: *const Guid, pv: *const MfPropVariant) -> i32 => mf_sr_set_current_position_impl);
mf_com_fn!(mf_sr_read_sample(this: *mut MfComObject, idx: u32, flg: u32, pact: *mut u32, pflgs: *mut u32, pts: *mut i64, ppsmp: *mut *mut MfComObject) -> i32 => mf_sr_read_sample_impl);
mf_com_fn!(mf_sr_flush(this: *mut MfComObject, idx: u32) -> i32 => mf_sr_flush_impl);
mf_com_fn!(mf_sr_get_svc(this: *mut MfComObject, idx: u32, gsvc: *const Guid, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => mf_sr_get_service_for_stream_impl);
mf_com_fn!(mf_sr_get_pres_attr(this: *mut MfComObject, idx: u32, gattr: *const Guid, pvar: *mut MfPropVariant) -> i32 => mf_sr_get_presentation_attribute_impl);

#[repr(transparent)]
struct MfVTable<const N: usize>([*const c_void; N]);

// SAFETY: Static vtables hold immutable function pointers safe to share across threads.
unsafe impl<const N: usize> Sync for MfVTable<N> {}

pub(crate) const fn init_attrs_vtable<const N: usize>() -> [*const c_void; N] {
    let mut t = [ptr::null(); N];
    t[0] = mf_qi as *const () as *const c_void;
    t[1] = mf_ar as *const () as *const c_void;
    t[2] = mf_rl as *const () as *const c_void;
    t[3] = mf_attr_get_item as *const () as *const c_void;
    t[4] = mf_attr_get_item_type as *const () as *const c_void;
    t[5] = mf_attr_compare_item as *const () as *const c_void;
    t[6] = mf_attr_compare as *const () as *const c_void;
    t[7] = mf_attr_get_u32 as *const () as *const c_void;
    t[8] = mf_attr_get_u64 as *const () as *const c_void;
    t[9] = mf_attr_get_double as *const () as *const c_void;
    t[10] = mf_attr_get_guid as *const () as *const c_void;
    t[11] = mf_attr_get_str_len as *const () as *const c_void;
    t[12] = mf_attr_get_str as *const () as *const c_void;
    t[13] = mf_attr_get_alloc_str as *const () as *const c_void;
    t[14] = mf_attr_get_blob_sz as *const () as *const c_void;
    t[15] = mf_attr_get_blob as *const () as *const c_void;
    t[16] = mf_attr_get_alloc_blob as *const () as *const c_void;
    t[17] = mf_attr_get_unk as *const () as *const c_void;
    t[18] = mf_attr_set_item as *const () as *const c_void;
    t[19] = mf_attr_del_item as *const () as *const c_void;
    t[20] = mf_attr_del_all as *const () as *const c_void;
    t[21] = mf_attr_set_u32 as *const () as *const c_void;
    t[22] = mf_attr_set_u64 as *const () as *const c_void;
    t[23] = mf_attr_set_double as *const () as *const c_void;
    t[24] = mf_attr_set_guid as *const () as *const c_void;
    t[25] = mf_attr_set_str as *const () as *const c_void;
    t[26] = mf_attr_set_blob as *const () as *const c_void;
    t[27] = mf_attr_set_unk as *const () as *const c_void;
    t[28] = mf_attr_lock as *const () as *const c_void;
    t[29] = mf_attr_unlock as *const () as *const c_void;
    t[30] = mf_attr_get_count as *const () as *const c_void;
    t[31] = mf_attr_get_by_idx as *const () as *const c_void;
    t[32] = mf_attr_copy_all as *const () as *const c_void;
    t
}

static VTBL_IMF_ATTRIBUTES: MfVTable<33> = MfVTable(init_attrs_vtable::<33>());

static VTBL_IMF_MEDIA_TYPE: MfVTable<38> = {
    let mut t = init_attrs_vtable::<38>();
    t[33] = mf_mt_get_major_type as *const () as *const c_void;
    t[34] = mf_mt_is_compressed as *const () as *const c_void;
    t[35] = mf_mt_is_equal as *const () as *const c_void;
    t[36] = mf_mt_get_repr as *const () as *const c_void;
    t[37] = mf_mt_free_repr as *const () as *const c_void;
    MfVTable(t)
};

static VTBL_IMF_MEDIA_BUFFER: MfVTable<8> = MfVTable([
    mf_qi as *const () as *const c_void,
    mf_ar as *const () as *const c_void,
    mf_rl as *const () as *const c_void,
    mf_buf_lock as *const () as *const c_void,
    mf_buf_unlock as *const () as *const c_void,
    mf_buf_get_cur_len as *const () as *const c_void,
    mf_buf_set_cur_len as *const () as *const c_void,
    mf_buf_get_max_len as *const () as *const c_void,
]);

static VTBL_IMF_SAMPLE: MfVTable<47> = {
    let mut t = init_attrs_vtable::<47>();
    t[33] = mf_smp_get_flags as *const () as *const c_void;
    t[34] = mf_smp_set_flags as *const () as *const c_void;
    t[35] = mf_smp_get_time as *const () as *const c_void;
    t[36] = mf_smp_set_time as *const () as *const c_void;
    t[37] = mf_smp_get_dur as *const () as *const c_void;
    t[38] = mf_smp_set_dur as *const () as *const c_void;
    t[39] = mf_smp_get_buf_cnt as *const () as *const c_void;
    t[40] = mf_smp_get_buf_idx as *const () as *const c_void;
    t[41] = mf_smp_to_contig as *const () as *const c_void;
    t[42] = mf_smp_add_buf as *const () as *const c_void;
    t[43] = mf_smp_rem_buf_idx as *const () as *const c_void;
    t[44] = mf_smp_rem_all as *const () as *const c_void;
    t[45] = mf_smp_get_tot_len as *const () as *const c_void;
    t[46] = mf_smp_copy_to_buf as *const () as *const c_void;
    MfVTable(t)
};

static VTBL_IMF_BYTE_STREAM: MfVTable<18> = MfVTable([
    mf_qi as *const () as *const c_void,
    mf_ar as *const () as *const c_void,
    mf_rl as *const () as *const c_void,
    mf_bs_get_caps as *const () as *const c_void,
    mf_bs_get_len as *const () as *const c_void,
    mf_bs_set_len as *const () as *const c_void,
    mf_bs_get_pos as *const () as *const c_void,
    mf_bs_set_pos as *const () as *const c_void,
    mf_bs_is_eos as *const () as *const c_void,
    mf_bs_read as *const () as *const c_void,
    mf_bs_begin_read as *const () as *const c_void,
    mf_bs_end_read as *const () as *const c_void,
    mf_bs_write as *const () as *const c_void,
    mf_bs_begin_write as *const () as *const c_void,
    mf_bs_end_write as *const () as *const c_void,
    mf_bs_seek as *const () as *const c_void,
    mf_bs_flush as *const () as *const c_void,
    mf_bs_close as *const () as *const c_void,
]);

static VTBL_IMF_SOURCE_READER: MfVTable<13> = MfVTable([
    mf_qi as *const () as *const c_void,
    mf_ar as *const () as *const c_void,
    mf_rl as *const () as *const c_void,
    mf_sr_get_stream_sel as *const () as *const c_void,
    mf_sr_set_stream_sel as *const () as *const c_void,
    mf_sr_get_native_mt as *const () as *const c_void,
    mf_sr_get_cur_mt as *const () as *const c_void,
    mf_sr_set_cur_mt as *const () as *const c_void,
    mf_sr_set_cur_pos as *const () as *const c_void,
    mf_sr_read_sample as *const () as *const c_void,
    mf_sr_flush as *const () as *const c_void,
    mf_sr_get_svc as *const () as *const c_void,
    mf_sr_get_pres_attr as *const () as *const c_void,
]);

// ---- Factory, Lifecycle & SourceReader Implementations ----

mf_pub_abi_fn!(
    /// Initializes Media Foundation (`MFStartup`).
    ///
    /// # Safety
    /// Follows Win64 ABI contract; no raw pointer dereferences occur.
    mf_startup(version: u32, dw_flags: u32) -> i32 {
        default_mf_platform().startup(version, dw_flags)
    }
);

mf_pub_abi_fn!(
    /// Shuts down Media Foundation (`MFShutdown`).
    ///
    /// # Safety
    /// Follows Win64 ABI contract; no raw pointer dereferences occur.
    mf_shutdown() -> i32 {
        default_mf_platform().shutdown()
    }
);

mf_pub_abi_fn!(
    /// Acquires a platform lock (`MFLockPlatform`).
    ///
    /// # Safety
    /// Follows Win64 ABI contract; no raw pointer dereferences occur.
    mf_lock_platform() -> i32 {
        default_mf_platform().lock_platform()
    }
);

mf_pub_abi_fn!(
    /// Releases a platform lock (`MFUnlockPlatform`).
    ///
    /// # Safety
    /// Follows Win64 ABI contract; no raw pointer dereferences occur.
    mf_unlock_platform() -> i32 {
        default_mf_platform().unlock_platform()
    }
);

mf_pub_abi_fn!(
    /// Allocates a standalone `IMFAttributes` COM object (`MFCreateAttributes`).
    ///
    /// # Safety
    /// `pp_mf_attributes` must be a valid writable pointer (`E_POINTER` if null).
    mf_create_attributes(
        pp_mf_attributes: *mut *mut MfComObject,
        c_initial_size: u32,
    ) -> i32 {
        // SAFETY: Caller satisfies `pp_mf_attributes` validity contract.
        unsafe { default_mf_platform().create_attributes(pp_mf_attributes, c_initial_size) }
    }
);

mf_pub_abi_fn!(
    /// Allocates an `IMFMediaType` COM object (`MFCreateMediaType`).
    ///
    /// # Safety
    /// `pp_mf_type` must be a valid writable pointer (`E_POINTER` if null).
    mf_create_media_type(pp_mf_type: *mut *mut MfComObject) -> i32 {
        // SAFETY: Caller satisfies `pp_mf_type` validity contract.
        unsafe { default_mf_platform().create_media_type(pp_mf_type) }
    }
);

fn parse_mf_alignment(cb_alignment: u32) -> Result<usize, i32> {
    if cb_alignment == 0 {
        return Ok(16);
    }
    let plus_one = cb_alignment.checked_add(1);
    if let Some(p1) = plus_one {
        if p1.is_power_of_two() {
            return Ok((p1 as usize).clamp(16, 8192));
        }
    }
    if cb_alignment.is_power_of_two() {
        return Ok((cb_alignment as usize).clamp(16, 8192));
    }
    Err(E_INVALIDARG)
}

mf_pub_abi_fn!(
    /// Allocates an aligned bounded `IMFMediaBuffer` COM object (`MFCreateAlignedMemoryBuffer`).
    ///
    /// # Safety
    /// `pp_buffer` must be a valid writable pointer (`E_POINTER` if null).
    mf_create_aligned_memory_buffer(
        cb_max_length: u32,
        cb_alignment: u32,
        pp_buffer: *mut *mut MfComObject,
    ) -> i32 {
        // SAFETY: Caller satisfies `pp_buffer` validity contract.
        unsafe {
            default_mf_platform().create_aligned_memory_buffer(cb_max_length, cb_alignment, pp_buffer)
        }
    }
);

mf_pub_abi_fn!(
    /// Allocates a bounded `IMFMediaBuffer` COM object (`MFCreateMemoryBuffer`).
    ///
    /// # Safety
    /// `pp_buffer` must be a valid writable pointer (`E_POINTER` if null).
    mf_create_memory_buffer(cb_max_length: u32, pp_buffer: *mut *mut MfComObject) -> i32 {
        // SAFETY: Caller satisfies `pp_buffer` validity contract.
        unsafe { default_mf_platform().create_memory_buffer(cb_max_length, pp_buffer) }
    }
);

mf_pub_abi_fn!(
    /// Allocates an `IMFSample` COM object (`MFCreateSample`).
    ///
    /// # Safety
    /// `pp_sample` must be a valid writable pointer (`E_POINTER` if null).
    mf_create_sample(pp_sample: *mut *mut MfComObject) -> i32 {
        // SAFETY: Caller satisfies `pp_sample` validity contract.
        unsafe { default_mf_platform().create_sample(pp_sample) }
    }
);

pub(crate) unsafe fn read_guest_byte_stream(p_byte_stream: *mut c_void) -> Result<Vec<u8>, i32> {
    if !is_valid_guest_mut_ptr(p_byte_stream) {
        return Err(E_INVALIDARG);
    }
    if let Some(obj) = unsafe { valid_mf_obj(p_byte_stream.cast()) } {
        return match &obj.payload {
            MfComPayload::ByteStream(bs) => {
                if bs.is_closed() {
                    Err(MF_E_INVALIDREQUEST)
                } else {
                    Ok(bs.clone_bytes())
                }
            }
            _ => Err(E_NOINTERFACE),
        };
    }
    // External COM `IMFByteStream`: verify vtable pointer is valid first.
    let Some(read_slot) = (unsafe { com_vtable_slot(p_byte_stream, 9) }) else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };
    if !is_valid_guest_ptr(read_slot) {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    #[cfg(target_arch = "x86_64")]
    type FnBsSetPos = unsafe extern "win64" fn(*mut c_void, u64) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnBsSetPos = unsafe extern "system" fn(*mut c_void, u64) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnBsRead = unsafe extern "win64" fn(*mut c_void, *mut u8, u32, *mut u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnBsRead = unsafe extern "system" fn(*mut c_void, *mut u8, u32, *mut u32) -> i32;

    if let Some(set_pos_slot) = unsafe { com_vtable_slot(p_byte_stream, 7) } {
        if is_valid_guest_ptr(set_pos_slot) {
            // SAFETY: Slot 7 on `IMFByteStream` is `SetCurrentPosition`.
            let set_pos_fn: FnBsSetPos = unsafe { std::mem::transmute(set_pos_slot) };
            let _ = unsafe { set_pos_fn(p_byte_stream, 0) };
        }
    }

    // SAFETY: Slot 9 on `IMFByteStream` is `Read`.
    let read_fn: FnBsRead = unsafe { std::mem::transmute(read_slot) };
    let mut out = Vec::new();
    let mut chunk = vec![0u8; 65_536];
    loop {
        let mut bytes_read = 0u32;
        let hr = unsafe {
            read_fn(
                p_byte_stream,
                chunk.as_mut_ptr(),
                chunk.len() as u32,
                &mut bytes_read,
            )
        };
        if hr < 0 {
            return Err(hr);
        }
        if bytes_read == 0 {
            break;
        }
        let n = (bytes_read as usize).min(chunk.len());
        if out.len().saturating_add(n) > MF_MAX_BUFFER_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        out.extend_from_slice(&chunk[..n]);
        if hr == S_FALSE {
            break;
        }
    }
    Ok(out)
}

pub(crate) fn strip_file_url_prefix(url: &str) -> Option<&str> {
    let lower = url.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") || lower.starts_with("rtsp://")
    {
        return None;
    }
    if lower.starts_with("file://localhost/") {
        return Some(&url["file://localhost/".len()..]);
    }
    if lower.starts_with("file:///") {
        return Some(&url["file:///".len()..]);
    }
    Some(url)
}

/// Resolves `pwsz_url` against `vfs` (when mounted) and creates a real `IMFSourceReader`
/// for uncompressed RIFF/WAVE PCM streams.
///
/// # Safety
/// `pp_source_reader` must be writable when non-null.
pub unsafe fn create_source_reader_from_url_with_platform(
    platform: &MfPlatformState,
    vfs: Option<&VfsRouter>,
    pwsz_url: *const u16,
    _p_attributes: *mut MfComObject,
    pp_source_reader: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_source_reader) }.is_err() {
        return E_POINTER;
    }
    let Ok(units) = (unsafe { read_wstr_bounded(pwsz_url, 4096) }) else {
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
    let Ok(meta) = std::fs::metadata(&host_path) else {
        return HRESULT_FILE_NOT_FOUND;
    };
    if meta.len() > MF_MAX_BUFFER_BYTES as u64 {
        return E_OUTOFMEMORY;
    }
    let Ok(bytes) = std::fs::read(&host_path) else {
        return HRESULT_FILE_NOT_FOUND;
    };
    // SAFETY: `pp_source_reader` was validated writable above.
    unsafe { platform.create_source_reader_from_bytes(bytes, pp_source_reader.cast()) }
}

/// Reads from `p_byte_stream` via COM `IMFByteStream` and creates a real `IMFSourceReader`
/// for uncompressed RIFF/WAVE PCM streams.
///
/// # Safety
/// `pp_source_reader` must be writable when non-null.
pub unsafe fn create_source_reader_from_byte_stream_with_platform(
    platform: &MfPlatformState,
    p_byte_stream: *mut c_void,
    _p_attributes: *mut MfComObject,
    pp_source_reader: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_source_reader) }.is_err() {
        return E_POINTER;
    }
    let bytes = match unsafe { read_guest_byte_stream(p_byte_stream) } {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    // SAFETY: `pp_source_reader` was validated writable above.
    unsafe { platform.create_source_reader_from_bytes(bytes, pp_source_reader.cast()) }
}

mf_pub_abi_fn!(
    /// Creates an `IMFSourceReader` from a VFS URL (`mfreadwrite.dll!MFCreateSourceReaderFromURL`).
    ///
    /// # Safety
    /// `pp_source_reader` must be writable when non-null.
    #[allow(non_snake_case)]
    MFCreateSourceReaderFromURL(
        pwsz_url: *const u16,
        p_attributes: *mut MfComObject,
        pp_source_reader: *mut *mut c_void,
    ) -> i32 {
        let vfs = default_os_ext().mfplat.vfs();
        // SAFETY: Forwards validated pointers to `create_source_reader_from_url_with_platform`.
        unsafe {
            create_source_reader_from_url_with_platform(
                default_mf_platform(),
                vfs.as_deref(),
                pwsz_url,
                p_attributes,
                pp_source_reader,
            )
        }
    }
);

mf_pub_abi_fn!(
    /// Creates an `IMFSourceReader` from an `IMFByteStream` (`mfreadwrite.dll!MFCreateSourceReaderFromByteStream`).
    ///
    /// # Safety
    /// `pp_source_reader` must be writable when non-null.
    #[allow(non_snake_case)]
    MFCreateSourceReaderFromByteStream(
        p_byte_stream: *mut c_void,
        p_attributes: *mut MfComObject,
        pp_source_reader: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: Forwards validated pointers to `create_source_reader_from_byte_stream_with_platform`.
        unsafe {
            create_source_reader_from_byte_stream_with_platform(
                default_mf_platform(),
                p_byte_stream,
                p_attributes,
                pp_source_reader,
            )
        }
    }
);

/// Looks up exported `mfplat.dll` function addresses implemented by this module.
#[must_use]
pub fn lookup_mfplat_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "MFStartup" => mf_startup as *const () as usize,
        "MFShutdown" => mf_shutdown as *const () as usize,
        "MFLockPlatform" => mf_lock_platform as *const () as usize,
        "MFUnlockPlatform" => mf_unlock_platform as *const () as usize,
        "MFCreateAttributes" => mf_create_attributes as *const () as usize,
        "MFCreateMediaType" => mf_create_media_type as *const () as usize,
        "MFCreateMemoryBuffer" => mf_create_memory_buffer as *const () as usize,
        "MFCreateAlignedMemoryBuffer" => mf_create_aligned_memory_buffer as *const () as usize,
        "MFCreateSample" => mf_create_sample as *const () as usize,
        "MFTEnumEx" => crate::mfplat_mft::MFTEnumEx as *const () as usize,
        "MFTEnum" => crate::mfplat_mft::MFTEnum as *const () as usize,
        "MFCreateFile" => crate::mfplat_mft::MFCreateFile as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Looks up exported `mfreadwrite.dll` function addresses implemented by this module.
#[must_use]
pub fn lookup_mfreadwrite_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "MFCreateSourceReaderFromURL" => MFCreateSourceReaderFromURL as *const () as usize,
        "MFCreateSourceReaderFromByteStream" => {
            MFCreateSourceReaderFromByteStream as *const () as usize
        }
        "MFCreateSinkWriterFromURL" => {
            crate::mfplat_mft::MFCreateSinkWriterFromURL as *const () as usize
        }
        "MFCreateSinkWriterFromMediaSink" => {
            crate::mfplat_mft::MFCreateSinkWriterFromMediaSink as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
pub(crate) static MF_GLOBAL_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    unsafe fn vslot<T: Copy>(obj: *mut MfComObject, index: usize) -> T {
        let p = *(*obj).lp_vtbl.add(index);
        std::mem::transmute_copy(&p)
    }

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    type FnQi = abi_fn!(fn(*mut MfComObject, *const Guid, *mut *mut c_void) -> i32);
    type FnAddRef = abi_fn!(fn(*mut MfComObject) -> u32);
    type FnRelease = abi_fn!(fn(*mut MfComObject) -> u32);
    type FnGetItem = abi_fn!(fn(*mut MfComObject, *const Guid, *mut MfPropVariant) -> i32);
    type FnGetItemType = abi_fn!(fn(*mut MfComObject, *const Guid, *mut u32) -> i32);
    type FnCompareItem =
        abi_fn!(fn(*mut MfComObject, *const Guid, *const MfPropVariant, *mut i32) -> i32);
    type FnCompare = abi_fn!(fn(*mut MfComObject, *mut MfComObject, u32, *mut i32) -> i32);
    type FnGetU32 = abi_fn!(fn(*mut MfComObject, *const Guid, *mut u32) -> i32);
    type FnGetU64 = abi_fn!(fn(*mut MfComObject, *const Guid, *mut u64) -> i32);
    type FnGetDouble = abi_fn!(fn(*mut MfComObject, *const Guid, *mut f64) -> i32);
    type FnGetGuid = abi_fn!(fn(*mut MfComObject, *const Guid, *mut Guid) -> i32);
    type FnGetStrLen = abi_fn!(fn(*mut MfComObject, *const Guid, *mut u32) -> i32);
    type FnGetStr = abi_fn!(fn(*mut MfComObject, *const Guid, *mut u16, u32, *mut u32) -> i32);
    type FnGetAllocStr = abi_fn!(fn(*mut MfComObject, *const Guid, *mut *mut u16, *mut u32) -> i32);
    type FnGetBlobSz = abi_fn!(fn(*mut MfComObject, *const Guid, *mut u32) -> i32);
    type FnGetBlob = abi_fn!(fn(*mut MfComObject, *const Guid, *mut u8, u32, *mut u32) -> i32);
    type FnGetAllocBlob = abi_fn!(fn(*mut MfComObject, *const Guid, *mut *mut u8, *mut u32) -> i32);
    type FnGetUnk =
        abi_fn!(fn(*mut MfComObject, *const Guid, *const Guid, *mut *mut c_void) -> i32);
    type FnSetItem = abi_fn!(fn(*mut MfComObject, *const Guid, *const MfPropVariant) -> i32);
    type FnDeleteItem = abi_fn!(fn(*mut MfComObject, *const Guid) -> i32);
    type FnDeleteAll = abi_fn!(fn(*mut MfComObject) -> i32);
    type FnSetU32 = abi_fn!(fn(*mut MfComObject, *const Guid, u32) -> i32);
    type FnSetU64 = abi_fn!(fn(*mut MfComObject, *const Guid, u64) -> i32);
    type FnSetDouble = abi_fn!(fn(*mut MfComObject, *const Guid, f64) -> i32);
    type FnSetGuid = abi_fn!(fn(*mut MfComObject, *const Guid, *const Guid) -> i32);
    type FnSetStr = abi_fn!(fn(*mut MfComObject, *const Guid, *const u16) -> i32);
    type FnSetBlob = abi_fn!(fn(*mut MfComObject, *const Guid, *const u8, u32) -> i32);
    type FnSetUnk = abi_fn!(fn(*mut MfComObject, *const Guid, *mut c_void) -> i32);
    type FnLockStore = abi_fn!(fn(*mut MfComObject) -> i32);
    type FnGetCount = abi_fn!(fn(*mut MfComObject, *mut u32) -> i32);
    type FnGetItemIdx = abi_fn!(fn(*mut MfComObject, u32, *mut Guid, *mut MfPropVariant) -> i32);
    type FnCopyAll = abi_fn!(fn(*mut MfComObject, *mut MfComObject) -> i32);

    type FnGetMajor = abi_fn!(fn(*mut MfComObject, *mut Guid) -> i32);
    type FnIsCompressed = abi_fn!(fn(*mut MfComObject, *mut i32) -> i32);
    type FnIsEqual = abi_fn!(fn(*mut MfComObject, *mut MfComObject, *mut u32) -> i32);
    type FnGetRepr = abi_fn!(fn(*mut MfComObject, Guid, *mut *mut c_void) -> i32);
    type FnFreeRepr = abi_fn!(fn(*mut MfComObject, Guid, *mut c_void) -> i32);

    type FnBufLock = abi_fn!(fn(*mut MfComObject, *mut *mut u8, *mut u32, *mut u32) -> i32);
    type FnBufUnlock = abi_fn!(fn(*mut MfComObject) -> i32);
    type FnBufGetLen = abi_fn!(fn(*mut MfComObject, *mut u32) -> i32);
    type FnBufSetLen = abi_fn!(fn(*mut MfComObject, u32) -> i32);

    type FnSmpGetFlags = abi_fn!(fn(*mut MfComObject, *mut u32) -> i32);
    type FnSmpSetFlags = abi_fn!(fn(*mut MfComObject, u32) -> i32);
    type FnSmpGetTime = abi_fn!(fn(*mut MfComObject, *mut i64) -> i32);
    type FnSmpSetTime = abi_fn!(fn(*mut MfComObject, i64) -> i32);
    type FnSmpGetBufCnt = abi_fn!(fn(*mut MfComObject, *mut u32) -> i32);
    type FnSmpGetBufIdx = abi_fn!(fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32);

    type FnSrGetSel = abi_fn!(fn(*mut MfComObject, u32, *mut i32) -> i32);
    type FnSrSetSel = abi_fn!(fn(*mut MfComObject, u32, i32) -> i32);
    type FnSrGetNativeMt = abi_fn!(fn(*mut MfComObject, u32, u32, *mut *mut MfComObject) -> i32);
    type FnSrGetCurMt = abi_fn!(fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32);
    type FnSrSetCurMt = abi_fn!(fn(*mut MfComObject, u32, *mut u32, *mut MfComObject) -> i32);
    type FnSrSetCurPos = abi_fn!(fn(*mut MfComObject, *const Guid, *const MfPropVariant) -> i32);
    type FnSrReadSample = abi_fn!(
        fn(*mut MfComObject, u32, u32, *mut u32, *mut u32, *mut i64, *mut *mut MfComObject) -> i32
    );
    type FnSrFlush = abi_fn!(fn(*mut MfComObject, u32) -> i32);
    type FnSrGetPresAttr =
        abi_fn!(fn(*mut MfComObject, u32, *const Guid, *mut MfPropVariant) -> i32);
    type FnSmpToContig = abi_fn!(fn(*mut MfComObject, *mut *mut MfComObject) -> i32);
    type FnSmpAddBuf = abi_fn!(fn(*mut MfComObject, *mut MfComObject) -> i32);
    type FnSmpRemBufIdx = abi_fn!(fn(*mut MfComObject, u32) -> i32);
    type FnSmpRemAll = abi_fn!(fn(*mut MfComObject) -> i32);
    type FnSmpGetTotLen = abi_fn!(fn(*mut MfComObject, *mut u32) -> i32);
    type FnSmpCopyToBuf = abi_fn!(fn(*mut MfComObject, *mut MfComObject) -> i32);

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    const TEST_KEY_A: Guid = Guid::new(0x1111_2222, 0x3333, 0x4444, [1, 2, 3, 4, 5, 6, 7, 8]);
    const TEST_KEY_B: Guid = Guid::new(0x2222_3333, 0x4444, 0x5555, [8, 7, 6, 5, 4, 3, 2, 1]);
    const TEST_KEY_C: Guid = Guid::new(0x3333_4444, 0x5555, 0x6666, [9, 9, 8, 8, 7, 7, 6, 6]);
    const TEST_KEY_D: Guid = Guid::new(0x4444_5555, 0x6666, 0x7777, [0, 1, 0, 2, 0, 3, 0, 4]);
    const TEST_KEY_E: Guid = Guid::new(
        0x5555_6666,
        0x7777,
        0x8888,
        [0xA, 0xB, 0xC, 0xD, 0xE, 0xF, 1, 2],
    );
    const TEST_KEY_F: Guid = Guid::new(
        0x6666_7777,
        0x8888,
        0x9999,
        [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88],
    );
    const TEST_KEY_G: Guid = Guid::new(
        0x7777_8888,
        0x9999,
        0xAAAA,
        [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0, 1],
    );

    #[test]
    fn lifecycle_and_source_reader_phase2_stubs() {
        let plat = MfPlatformState::new();
        assert_eq!(plat.startup(0xDEAD_BEEF, 0), MF_E_BAD_STARTUP_VERSION);
        assert_eq!(plat.startup_ref_count(), 0);
        assert_eq!(plat.startup(MF_VISTA_VERSION, MFSTARTUP_FULL), S_OK);
        assert_eq!(plat.startup(MF_VERSION, MFSTARTUP_LITE), S_OK);
        assert_eq!(plat.startup_ref_count(), 2);
        assert_eq!(plat.last_version(), MF_VERSION);
        assert_eq!(plat.lock_platform(), S_OK);
        assert_eq!(plat.platform_lock_count(), 1);
        assert_eq!(plat.unlock_platform(), S_OK);
        assert_eq!(plat.unlock_platform(), S_OK);
        assert_eq!(plat.platform_lock_count(), 0);
        assert_eq!(plat.shutdown(), S_OK);
        assert_eq!(plat.shutdown(), S_OK);
        assert_eq!(plat.shutdown(), S_OK);
        assert_eq!(plat.startup_ref_count(), 0);

        // Also check process-wide ABI entrypoints and export table lookup.
        assert!(lookup_mfplat_export("MFStartup").is_some());
        assert!(lookup_mfplat_export("MFCreateAttributes").is_some());
        assert!(lookup_mfplat_export("MFCreateMediaType").is_some());
        assert!(lookup_mfplat_export("MFCreateMemoryBuffer").is_some());
        assert!(lookup_mfplat_export("MFCreateAlignedMemoryBuffer").is_some());
        assert!(lookup_mfplat_export("MFCreateSample").is_some());
        assert!(lookup_mfreadwrite_export("MFCreateSourceReaderFromURL").is_some());
        assert!(lookup_mfreadwrite_export("MFCreateSourceReaderFromByteStream").is_some());

        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _global_guard = MF_GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe {
            assert_eq!(mf_startup(MF_VERSION, MFSTARTUP_FULL), S_OK);
            assert_eq!(mf_lock_platform(), S_OK);
            assert_eq!(mf_unlock_platform(), S_OK);
            assert_eq!(mf_shutdown(), S_OK);

            // Null out-ptr and deterministic Phase 2 SourceReader stubs.
            assert_eq!(
                MFCreateSourceReaderFromURL(ptr::null(), ptr::null_mut(), ptr::null_mut()),
                E_POINTER
            );
            let url = wide_z("vfs://video/intro.mp4");
            let mut reader = 1usize as *mut c_void;
            assert_eq!(
                MFCreateSourceReaderFromURL(url.as_ptr(), ptr::null_mut(), &mut reader),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );
            assert!(reader.is_null());

            let mut reader2 = 1usize as *mut c_void;
            let mut dummy_stream = 0u64;
            assert_eq!(
                MFCreateSourceReaderFromByteStream(
                    (&mut dummy_stream as *mut u64).cast(),
                    ptr::null_mut(),
                    &mut reader2
                ),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );
            assert!(reader2.is_null());

            let mut reader3 = 1usize as *mut c_void;
            assert_eq!(
                MFCreateSourceReaderFromByteStream(ptr::null_mut(), ptr::null_mut(), &mut reader3),
                E_INVALIDARG
            );
            assert!(reader3.is_null());
        }
    }

    #[test]
    fn com_iunknown_qi_and_refcounting_across_interfaces() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _global_guard = MF_GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe {
            let mut attrs = ptr::null_mut();
            assert_eq!(mf_create_attributes(&mut attrs, 4), S_OK);
            assert_eq!((*attrs).current_ref_count(), 1);

            let qi: FnQi = vslot(attrs, 0);
            let add_ref: FnAddRef = vslot(attrs, 1);
            let release: FnRelease = vslot(attrs, 2);

            let mut out = ptr::null_mut();
            assert_eq!(qi(attrs, &IID_IUNKNOWN, &mut out), S_OK);
            assert_eq!(out, attrs.cast());
            assert_eq!((*attrs).current_ref_count(), 2);

            assert_eq!(qi(attrs, &IID_IMF_ATTRIBUTES, &mut out), S_OK);
            assert_eq!(add_ref(attrs), 4);

            // Attributes object does not expose IMFMediaType or IMFSample.
            let mut bogus = 1usize as *mut c_void;
            assert_eq!(qi(attrs, &IID_IMF_MEDIA_TYPE, &mut bogus), E_NOINTERFACE);
            assert!(bogus.is_null());
            assert_eq!(qi(attrs, &IID_IMF_SAMPLE, &mut bogus), E_NOINTERFACE);
            assert!(bogus.is_null());
            assert_eq!(qi(attrs, &IID_IMF_ATTRIBUTES, ptr::null_mut()), E_POINTER);

            assert_eq!(release(attrs), 3);
            assert_eq!(release(attrs), 2);
            assert_eq!(release(attrs), 1);
            assert_eq!(release(attrs), 0);

            // MediaType inherits IUnknown + IMFAttributes + IMFMediaType.
            let mut mt = ptr::null_mut();
            assert_eq!(mf_create_media_type(&mut mt), S_OK);
            let mt_qi: FnQi = vslot(mt, 0);
            let mt_rel: FnRelease = vslot(mt, 2);
            assert_eq!(mt_qi(mt, &IID_IMF_ATTRIBUTES, &mut out), S_OK);
            assert_eq!(mt_qi(mt, &IID_IMF_MEDIA_TYPE, &mut out), S_OK);
            assert_eq!(mt_qi(mt, &IID_IMF_SAMPLE, &mut out), E_NOINTERFACE);
            assert!(out.is_null());
            assert_eq!(mt_rel(mt), 2);
            assert_eq!(mt_rel(mt), 1);
            assert_eq!(mt_rel(mt), 0);

            // Sample inherits IUnknown + IMFAttributes + IMFSample.
            let mut smp = ptr::null_mut();
            assert_eq!(mf_create_sample(&mut smp), S_OK);
            let smp_qi: FnQi = vslot(smp, 0);
            let smp_rel: FnRelease = vslot(smp, 2);
            assert_eq!(smp_qi(smp, &IID_IMF_ATTRIBUTES, &mut out), S_OK);
            assert_eq!(smp_qi(smp, &IID_IMF_SAMPLE, &mut out), S_OK);
            assert_eq!(smp_qi(smp, &IID_IMF_MEDIA_BUFFER, &mut out), E_NOINTERFACE);
            assert_eq!(smp_rel(smp), 2);
            assert_eq!(smp_rel(smp), 1);
            assert_eq!(smp_rel(smp), 0);
        }
    }

    #[test]
    fn attributes_all_seven_types_compare_lock_and_copy() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _global_guard = MF_GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe {
            let mut attrs = ptr::null_mut();
            assert_eq!(mf_create_attributes(&mut attrs, 8), S_OK);
            let mut dest = ptr::null_mut();
            assert_eq!(mf_create_attributes(&mut dest, 2), S_OK);
            let mut child_buf = ptr::null_mut();
            assert_eq!(mf_create_memory_buffer(64, &mut child_buf), S_OK);

            let get_item: FnGetItem = vslot(attrs, 3);
            let get_type: FnGetItemType = vslot(attrs, 4);
            let cmp_item: FnCompareItem = vslot(attrs, 5);
            let cmp_all: FnCompare = vslot(attrs, 6);
            let get_u32: FnGetU32 = vslot(attrs, 7);
            let get_u64: FnGetU64 = vslot(attrs, 8);
            let get_dbl: FnGetDouble = vslot(attrs, 9);
            let get_guid: FnGetGuid = vslot(attrs, 10);
            let get_slen: FnGetStrLen = vslot(attrs, 11);
            let get_str: FnGetStr = vslot(attrs, 12);
            let get_astr: FnGetAllocStr = vslot(attrs, 13);
            let get_bsz: FnGetBlobSz = vslot(attrs, 14);
            let get_blob: FnGetBlob = vslot(attrs, 15);
            let get_ablob: FnGetAllocBlob = vslot(attrs, 16);
            let get_unk: FnGetUnk = vslot(attrs, 17);
            let set_item: FnSetItem = vslot(attrs, 18);
            let del_item: FnDeleteItem = vslot(attrs, 19);
            let del_all: FnDeleteAll = vslot(attrs, 20);
            let set_u32: FnSetU32 = vslot(attrs, 21);
            let set_u64: FnSetU64 = vslot(attrs, 22);
            let set_dbl: FnSetDouble = vslot(attrs, 23);
            let set_guid: FnSetGuid = vslot(attrs, 24);
            let set_str: FnSetStr = vslot(attrs, 25);
            let set_blob: FnSetBlob = vslot(attrs, 26);
            let set_unk: FnSetUnk = vslot(attrs, 27);
            let lock_store: FnLockStore = vslot(attrs, 28);
            let unlock_store: FnLockStore = vslot(attrs, 29);
            let get_cnt: FnGetCount = vslot(attrs, 30);
            let get_idx: FnGetItemIdx = vslot(attrs, 31);
            let copy_all: FnCopyAll = vslot(attrs, 32);
            let rel: FnRelease = vslot(attrs, 2);

            // Populate all 7 MF_ATTRIBUTE_TYPE values.
            assert_eq!(set_u32(attrs, &TEST_KEY_A, 42), S_OK);
            assert_eq!(set_u64(attrs, &TEST_KEY_B, 0x0123_4567_89AB_CDEF), S_OK);
            assert_eq!(set_dbl(attrs, &TEST_KEY_C, 29.97), S_OK);
            assert_eq!(set_guid(attrs, &TEST_KEY_D, &MF_MEDIA_TYPE_VIDEO), S_OK);
            let label = wide_z("AnotherLayer MF");
            assert_eq!(set_str(attrs, &TEST_KEY_E, label.as_ptr()), S_OK);
            let blob_bytes = [0xDEu8, 0xAD, 0xBE, 0xEF, 0x01];
            assert_eq!(
                set_blob(
                    attrs,
                    &TEST_KEY_F,
                    blob_bytes.as_ptr(),
                    blob_bytes.len() as u32
                ),
                S_OK
            );
            assert_eq!(set_unk(attrs, &TEST_KEY_G, child_buf.cast()), S_OK);
            assert_eq!((*child_buf).current_ref_count(), 2);

            let mut count = 0u32;
            assert_eq!(get_cnt(attrs, &mut count), S_OK);
            assert_eq!(count, 7);

            // Verify GetItemType across all 7 types.
            for (k, expected_ty) in [
                (&TEST_KEY_A, MF_ATTRIBUTE_UINT32),
                (&TEST_KEY_B, MF_ATTRIBUTE_UINT64),
                (&TEST_KEY_C, MF_ATTRIBUTE_DOUBLE),
                (&TEST_KEY_D, MF_ATTRIBUTE_GUID),
                (&TEST_KEY_E, MF_ATTRIBUTE_STRING),
                (&TEST_KEY_F, MF_ATTRIBUTE_BLOB),
                (&TEST_KEY_G, MF_ATTRIBUTE_IUNKNOWN),
            ] {
                let mut ty = 0u32;
                assert_eq!(get_type(attrs, k, &mut ty), S_OK);
                assert_eq!(ty, expected_ty);
            }

            // Read back and verify type mismatch / missing key errors.
            let mut u32_out = 0u32;
            assert_eq!(get_u32(attrs, &TEST_KEY_A, &mut u32_out), S_OK);
            assert_eq!(u32_out, 42);
            assert_eq!(get_u64(attrs, &TEST_KEY_A, &mut 0), MF_E_INVALIDTYPE);
            assert_eq!(
                get_u32(attrs, &MF_MT_SAMPLE_SIZE, &mut u32_out),
                MF_E_ATTRIBUTENOTFOUND
            );

            let mut u64_out = 0u64;
            assert_eq!(get_u64(attrs, &TEST_KEY_B, &mut u64_out), S_OK);
            assert_eq!(u64_out, 0x0123_4567_89AB_CDEF);

            let mut dbl_out = 0.0f64;
            assert_eq!(get_dbl(attrs, &TEST_KEY_C, &mut dbl_out), S_OK);
            assert!((dbl_out - 29.97).abs() < 1e-12);

            let mut guid_out = ZERO_GUID;
            assert_eq!(get_guid(attrs, &TEST_KEY_D, &mut guid_out), S_OK);
            assert_eq!(guid_out, MF_MEDIA_TYPE_VIDEO);

            // String length, insufficient buffer, sufficient buffer, and GetAllocatedString.
            let mut slen = 0u32;
            assert_eq!(get_slen(attrs, &TEST_KEY_E, &mut slen), S_OK);
            assert_eq!(slen, 15);
            let mut small_str = [0u16; 8];
            assert_eq!(
                get_str(attrs, &TEST_KEY_E, small_str.as_mut_ptr(), 8, &mut slen),
                E_NOT_SUFFICIENT_BUFFER
            );
            let mut exact_str = [0u16; 16];
            assert_eq!(
                get_str(attrs, &TEST_KEY_E, exact_str.as_mut_ptr(), 16, &mut slen),
                S_OK
            );
            assert_eq!(exact_str[..16], label[..16]);

            let mut alloc_str: *mut u16 = ptr::null_mut();
            assert_eq!(
                get_astr(attrs, &TEST_KEY_E, &mut alloc_str, &mut slen),
                S_OK
            );
            assert_eq!(slen, 15);
            assert_eq!(std::slice::from_raw_parts(alloc_str, 16), &label[..]);
            mf_task_mem_free(alloc_str.cast());

            // Blob size, insufficient buffer, sufficient buffer, and GetAllocatedBlob.
            let mut bsz = 0u32;
            assert_eq!(get_bsz(attrs, &TEST_KEY_F, &mut bsz), S_OK);
            assert_eq!(bsz, 5);
            let mut small_blob = [0u8; 2];
            assert_eq!(
                get_blob(attrs, &TEST_KEY_F, small_blob.as_mut_ptr(), 2, &mut bsz),
                E_NOT_SUFFICIENT_BUFFER
            );
            let mut exact_blob = [0u8; 5];
            assert_eq!(
                get_blob(attrs, &TEST_KEY_F, exact_blob.as_mut_ptr(), 5, &mut bsz),
                S_OK
            );
            assert_eq!(exact_blob, blob_bytes);

            let mut alloc_blob: *mut u8 = ptr::null_mut();
            assert_eq!(
                get_ablob(attrs, &TEST_KEY_F, &mut alloc_blob, &mut bsz),
                S_OK
            );
            assert_eq!(bsz, 5);
            assert_eq!(std::slice::from_raw_parts(alloc_blob, 5), &blob_bytes);
            mf_task_mem_free(alloc_blob.cast());

            // Unknown retrieval via QueryInterface.
            let mut unk_out = ptr::null_mut();
            assert_eq!(
                get_unk(attrs, &TEST_KEY_G, &IID_IMF_MEDIA_BUFFER, &mut unk_out),
                S_OK
            );
            assert_eq!(unk_out, child_buf.cast());
            assert_eq!((*child_buf).current_ref_count(), 3);
            let buf_rel: FnRelease = vslot(child_buf, 2);
            assert_eq!(buf_rel(unk_out.cast()), 2);

            // GetItem existence check (NULL pv) + PROPVARIANT round-trip + SetItem.
            assert_eq!(get_item(attrs, &TEST_KEY_A, ptr::null_mut()), S_OK);
            assert_eq!(
                get_item(attrs, &MF_MT_SUBTYPE, ptr::null_mut()),
                MF_E_ATTRIBUTENOTFOUND
            );
            let mut pv = MfPropVariant::empty();
            assert_eq!(get_item(attrs, &TEST_KEY_E, &mut pv), S_OK);
            assert_eq!(pv.vt, VT_LPWSTR);
            assert_eq!(set_item(dest, &TEST_KEY_E, &pv), S_OK);
            assert_eq!(mf_prop_variant_clear(&mut pv), S_OK);
            assert_eq!(pv.vt, VT_EMPTY);

            let bad_pv = MfPropVariant::empty();
            assert_eq!(set_item(dest, &TEST_KEY_A, &bad_pv), MF_E_INVALIDTYPE);

            // CompareItem + Compare modes (all 5 match types + invalid match type).
            let mut eq_flag = 0i32;
            let pv42 = MfPropVariant::from_u32(42);
            assert_eq!(cmp_item(attrs, &TEST_KEY_A, &pv42, &mut eq_flag), S_OK);
            assert_eq!(eq_flag, 1);
            let pv99 = MfPropVariant::from_u32(99);
            assert_eq!(cmp_item(attrs, &TEST_KEY_A, &pv99, &mut eq_flag), S_OK);
            assert_eq!(eq_flag, 0);

            assert_eq!(
                cmp_all(attrs, dest, MF_ATTRIBUTES_MATCH_THEIR_ITEMS, &mut eq_flag),
                S_OK
            );
            assert_eq!(eq_flag, 1);
            assert_eq!(
                cmp_all(attrs, dest, MF_ATTRIBUTES_MATCH_OUR_ITEMS, &mut eq_flag),
                S_OK
            );
            assert_eq!(eq_flag, 0);
            assert_eq!(
                cmp_all(attrs, dest, MF_ATTRIBUTES_MATCH_ALL_ITEMS, &mut eq_flag),
                S_OK
            );
            assert_eq!(eq_flag, 0);
            assert_eq!(
                cmp_all(attrs, dest, MF_ATTRIBUTES_MATCH_INTERSECTION, &mut eq_flag),
                S_OK
            );
            assert_eq!(eq_flag, 1);
            assert_eq!(
                cmp_all(attrs, dest, MF_ATTRIBUTES_MATCH_SMALLER, &mut eq_flag),
                S_OK
            );
            assert_eq!(eq_flag, 1);
            assert_eq!(cmp_all(attrs, dest, 99, &mut eq_flag), E_INVALIDARG);

            // SetItem round-trip for VT_CLSID, VT_VECTOR | VT_UI1, VT_UNKNOWN, and SetUnknown(NULL).
            for k in [&TEST_KEY_D, &TEST_KEY_F, &TEST_KEY_G] {
                let mut item_pv = MfPropVariant::empty();
                assert_eq!(get_item(attrs, k, &mut item_pv), S_OK);
                assert_eq!(set_item(dest, k, &item_pv), S_OK);
                assert_eq!(mf_prop_variant_clear(&mut item_pv), S_OK);
            }
            assert_eq!(set_unk(dest, &TEST_KEY_G, ptr::null_mut()), S_OK);
            let mut null_ty = 0u32;
            assert_eq!(get_type(dest, &TEST_KEY_G, &mut null_ty), S_OK);
            assert_eq!(null_ty, MF_ATTRIBUTE_IUNKNOWN);
            let mut null_unk_out = 1usize as *mut c_void;
            assert_eq!(
                get_unk(dest, &TEST_KEY_G, &IID_IUNKNOWN, &mut null_unk_out),
                MF_E_INVALIDTYPE
            );
            assert!(null_unk_out.is_null());

            // Reentrant LockStore + GetItemByIndex + UnlockStore (must not deadlock).
            assert_eq!(lock_store(attrs), S_OK);
            assert_eq!(lock_store(attrs), S_OK);
            assert_eq!((*attrs).as_attributes_store().unwrap().lock_depth(), 2);

            let mut enum_key = ZERO_GUID;
            let mut enum_pv = MfPropVariant::empty();
            assert_eq!(get_idx(attrs, 0, &mut enum_key, &mut enum_pv), S_OK);
            assert_eq!(enum_key, TEST_KEY_A);
            assert_eq!(enum_pv.vt, VT_UI4);
            assert_eq!(mf_prop_variant_clear(&mut enum_pv), S_OK);
            assert_eq!(
                get_idx(attrs, 99, &mut enum_key, ptr::null_mut()),
                E_INVALIDARG
            );

            assert_eq!(unlock_store(attrs), S_OK);
            assert_eq!(unlock_store(attrs), S_OK);
            assert_eq!(unlock_store(attrs), MF_E_INVALIDREQUEST);

            // CopyAllItems overwrites destination cleanly and retains independent refcount.
            assert_eq!(copy_all(attrs, dest), S_OK);
            assert_eq!((*child_buf).current_ref_count(), 3);
            assert_eq!(
                cmp_all(attrs, dest, MF_ATTRIBUTES_MATCH_ALL_ITEMS, &mut eq_flag),
                S_OK
            );
            assert_eq!(eq_flag, 1);

            // DeleteItem (present + absent) and DeleteAllItems release Unknown references.
            assert_eq!(del_item(attrs, &MF_MT_SUBTYPE), S_OK);
            assert_eq!(del_item(attrs, &TEST_KEY_G), S_OK);
            assert_eq!((*child_buf).current_ref_count(), 2);
            assert_eq!(del_all(attrs), S_OK);
            assert_eq!(get_cnt(attrs, &mut count), S_OK);
            assert_eq!(count, 0);

            assert_eq!(rel(dest), 0);
            assert_eq!((*child_buf).current_ref_count(), 1);
            assert_eq!(buf_rel(child_buf), 0);
            assert_eq!(rel(attrs), 0);
        }
    }

    #[test]
    fn media_type_major_type_compression_equality_and_representation() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _global_guard = MF_GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe {
            let mut mt1 = ptr::null_mut();
            let mut mt2 = ptr::null_mut();
            assert_eq!(mf_create_media_type(&mut mt1), S_OK);
            assert_eq!(mf_create_media_type(&mut mt2), S_OK);

            let set_guid: FnSetGuid = vslot(mt1, 24);
            let set_u32: FnSetU32 = vslot(mt1, 21);
            let set_blob: FnSetBlob = vslot(mt1, 26);
            let get_major: FnGetMajor = vslot(mt1, 33);
            let is_comp: FnIsCompressed = vslot(mt1, 34);
            let is_eq: FnIsEqual = vslot(mt1, 35);
            let get_repr: FnGetRepr = vslot(mt1, 36);
            let free_repr: FnFreeRepr = vslot(mt1, 37);
            let rel: FnRelease = vslot(mt1, 2);

            // Missing major type yields MF_E_ATTRIBUTENOTFOUND / E_INVALIDARG on IsEqual.
            let mut maj = ZERO_GUID;
            assert_eq!(get_major(mt1, &mut maj), MF_E_ATTRIBUTENOTFOUND);
            let mut eq_flags = 0u32;
            assert_eq!(is_eq(mt1, mt2, &mut eq_flags), E_INVALIDARG);
            let mut compressed_default = 0i32;
            assert_eq!(is_comp(mt1, &mut compressed_default), S_OK);
            assert_eq!(compressed_default, 1);

            assert_eq!(set_guid(mt1, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(set_guid(mt1, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_NV12), S_OK);
            assert_eq!(set_u32(mt1, &MF_MT_ALL_SAMPLES_INDEPENDENT, 1), S_OK);
            assert_eq!(set_u32(mt1, &MF_MT_FIXED_SIZE_SAMPLES, 1), S_OK);
            assert_eq!(set_u32(mt1, &MF_MT_SAMPLE_SIZE, 1920 * 1080 * 3 / 2), S_OK);

            assert_eq!(get_major(mt1, &mut maj), S_OK);
            assert_eq!(maj, MF_MEDIA_TYPE_VIDEO);

            let mut compressed = 1i32;
            assert_eq!(is_comp(mt1, &mut compressed), S_OK);
            assert_eq!(compressed, 0);

            // Clone via CopyAllItems -> equal with all 4 flags set.
            let copy_all: FnCopyAll = vslot(mt1, 32);
            assert_eq!(copy_all(mt1, mt2), S_OK);
            assert_eq!(is_eq(mt1, mt2, &mut eq_flags), S_OK);
            assert_eq!(
                eq_flags,
                MF_MEDIATYPE_EQUAL_MAJOR_TYPES
                    | MF_MEDIATYPE_EQUAL_FORMAT_TYPES
                    | MF_MEDIATYPE_EQUAL_FORMAT_DATA
                    | MF_MEDIATYPE_EQUAL_FORMAT_USER_DATA
            );

            // Differing user data yields S_FALSE with FORMAT_DATA still equal; frame rate range is ignored.
            let ud = [1u8, 2, 3];
            assert_eq!(set_blob(mt1, &MF_MT_USER_DATA, ud.as_ptr(), 3), S_OK);
            let set_u64: FnSetU64 = vslot(mt1, 22);
            assert_eq!(set_u64(mt1, &MF_MT_FRAME_RATE_RANGE_MIN, 30), S_OK);
            assert_eq!(is_eq(mt1, mt2, &mut eq_flags), S_FALSE);
            assert_eq!(
                eq_flags,
                MF_MEDIATYPE_EQUAL_MAJOR_TYPES
                    | MF_MEDIATYPE_EQUAL_FORMAT_TYPES
                    | MF_MEDIATYPE_EQUAL_FORMAT_DATA
            );

            // Different major type (audio vs video) clears MAJOR_TYPES and FORMAT_TYPES flags.
            let set_guid2: FnSetGuid = vslot(mt2, 24);
            assert_eq!(
                set_guid2(mt2, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(set_guid2(mt2, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_PCM), S_OK);
            assert_eq!(is_eq(mt1, mt2, &mut eq_flags), S_FALSE);
            assert_eq!(eq_flags & MF_MEDIATYPE_EQUAL_MAJOR_TYPES, 0);
            assert_eq!(eq_flags & MF_MEDIATYPE_EQUAL_FORMAT_TYPES, 0);

            // AM_MEDIA_TYPE representation round-trip + unsupported representation GUID check.
            let mut repr_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                get_repr(mt1, FORMAT_MF_VIDEO_FORMAT, &mut repr_ptr),
                MF_E_UNSUPPORTED_REPRESENTATION
            );
            assert!(repr_ptr.is_null());
            assert_eq!(
                get_repr(mt1, AM_MEDIA_TYPE_REPRESENTATION, &mut repr_ptr),
                S_OK
            );
            assert!(!repr_ptr.is_null());
            let amt = ptr::read_unaligned(repr_ptr.cast::<MfAmMediaType>());
            assert_eq!(amt.majortype, MF_MEDIA_TYPE_VIDEO);
            assert_eq!(amt.subtype, MF_VIDEO_FORMAT_NV12);
            assert_eq!(amt.b_fixed_size_samples, 1);
            assert_eq!(amt.b_temporal_compression, 0);
            assert_eq!(amt.l_sample_size, 1920 * 1080 * 3 / 2);
            assert_eq!(free_repr(mt1, AM_MEDIA_TYPE_REPRESENTATION, repr_ptr), S_OK);

            assert_eq!(rel(mt2), 0);
            assert_eq!(rel(mt1), 0);
        }
    }

    #[test]
    fn media_buffer_lock_unlock_bounds_and_alignment() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _global_guard = MF_GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe {
            // Bounded max size enforcement (> 64 MiB rejected cleanly).
            let mut huge = 1usize as *mut MfComObject;
            assert_eq!(
                mf_create_memory_buffer((MF_MAX_BUFFER_BYTES + 1) as u32, &mut huge),
                E_OUTOFMEMORY
            );
            assert!(huge.is_null());
            assert_eq!(mf_create_memory_buffer(64, ptr::null_mut()), E_POINTER);

            // Bad alignment rejected cleanly.
            let mut bad_align = 1usize as *mut MfComObject;
            assert_eq!(
                mf_create_aligned_memory_buffer(128, 777, &mut bad_align),
                E_INVALIDARG
            );
            assert!(bad_align.is_null());

            // 4096-byte alignment mask (MF_4096_BYTE_ALIGNMENT = 0xFFF).
            let mut buf = ptr::null_mut();
            assert_eq!(mf_create_aligned_memory_buffer(256, 0x0FFF, &mut buf), S_OK);
            let lock: FnBufLock = vslot(buf, 3);
            let unlock: FnBufUnlock = vslot(buf, 4);
            let get_cur: FnBufGetLen = vslot(buf, 5);
            let set_cur: FnBufSetLen = vslot(buf, 6);
            let get_max: FnBufGetLen = vslot(buf, 7);
            let rel: FnRelease = vslot(buf, 2);

            let mut max_len = 0u32;
            let mut cur_len = 99u32;
            assert_eq!(get_max(buf, &mut max_len), S_OK);
            assert_eq!(get_cur(buf, &mut cur_len), S_OK);
            assert_eq!(max_len, 256);
            assert_eq!(cur_len, 0);

            // Unbalanced unlock returns MF_E_INVALIDREQUEST.
            assert_eq!(unlock(buf), MF_E_INVALIDREQUEST);

            let mut data_ptr: *mut u8 = ptr::null_mut();
            assert_eq!(lock(buf, &mut data_ptr, &mut max_len, &mut cur_len), S_OK);
            assert_eq!((data_ptr as usize) % 4096, 0);
            assert_eq!(max_len, 256);
            assert_eq!(cur_len, 0);

            let pattern = [0xAAu8, 0xBB, 0xCC, 0xDD];
            ptr::copy_nonoverlapping(pattern.as_ptr(), data_ptr, pattern.len());
            assert_eq!(set_cur(buf, 257), E_INVALIDARG);
            assert_eq!(set_cur(buf, 4), S_OK);
            assert_eq!(unlock(buf), S_OK);

            // Optional out-pointers in Lock may be NULL.
            let mut data_ptr2: *mut u8 = ptr::null_mut();
            assert_eq!(
                lock(buf, &mut data_ptr2, ptr::null_mut(), ptr::null_mut()),
                S_OK
            );
            assert_eq!(std::slice::from_raw_parts(data_ptr2, 4), &pattern);
            assert_eq!(unlock(buf), S_OK);

            assert_eq!(rel(buf), 0);
        }
    }

    #[test]
    fn sample_metadata_buffers_contiguous_merge_and_copy_to_buffer() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _global_guard = MF_GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe {
            let mut smp = ptr::null_mut();
            assert_eq!(mf_create_sample(&mut smp), S_OK);

            let get_flags: FnSmpGetFlags = vslot(smp, 33);
            let set_flags: FnSmpSetFlags = vslot(smp, 34);
            let get_time: FnSmpGetTime = vslot(smp, 35);
            let set_time: FnSmpSetTime = vslot(smp, 36);
            let get_dur: FnSmpGetTime = vslot(smp, 37);
            let set_dur: FnSmpSetTime = vslot(smp, 38);
            let get_cnt: FnSmpGetBufCnt = vslot(smp, 39);
            let get_idx: FnSmpGetBufIdx = vslot(smp, 40);
            let to_contig: FnSmpToContig = vslot(smp, 41);
            let add_buf: FnSmpAddBuf = vslot(smp, 42);
            let rem_idx: FnSmpRemBufIdx = vslot(smp, 43);
            let rem_all: FnSmpRemAll = vslot(smp, 44);
            let get_tot: FnSmpGetTotLen = vslot(smp, 45);
            let copy_to: FnSmpCopyToBuf = vslot(smp, 46);
            let smp_rel: FnRelease = vslot(smp, 2);

            // Empty sample edge cases.
            let mut ts = 0i64;
            let mut dur = 0i64;
            assert_eq!(get_time(smp, &mut ts), MF_E_NO_SAMPLE_TIMESTAMP);
            assert_eq!(get_dur(smp, &mut dur), MF_E_NO_SAMPLE_DURATION);
            let mut contig_empty: *mut MfComObject = 1usize as *mut MfComObject;
            assert_eq!(to_contig(smp, &mut contig_empty), E_UNEXPECTED);
            assert!(contig_empty.is_null());

            assert_eq!(set_flags(smp, 0x0001_0002), S_OK);
            let mut flags = 0u32;
            assert_eq!(get_flags(smp, &mut flags), S_OK);
            assert_eq!(flags, 0x0001_0002);

            assert_eq!(set_time(smp, 333_333), S_OK);
            assert_eq!(set_dur(smp, 166_667), S_OK);
            assert_eq!(get_time(smp, &mut ts), S_OK);
            assert_eq!(get_dur(smp, &mut dur), S_OK);
            assert_eq!(ts, 333_333);
            assert_eq!(dur, 166_667);

            // Build 3 buffers and attach them.
            let mut b1 = ptr::null_mut();
            let mut b2 = ptr::null_mut();
            let mut b3 = ptr::null_mut();
            assert_eq!(mf_create_memory_buffer(8, &mut b1), S_OK);
            assert_eq!(mf_create_memory_buffer(8, &mut b2), S_OK);
            assert_eq!(mf_create_memory_buffer(8, &mut b3), S_OK);
            (*b1).as_media_buffer().unwrap().write_bytes(&[1, 2, 3]);
            (*b2).as_media_buffer().unwrap().write_bytes(&[4, 5]);
            (*b3).as_media_buffer().unwrap().write_bytes(&[6, 7, 8, 9]);

            assert_eq!(add_buf(smp, b1), S_OK);
            assert_eq!(add_buf(smp, b2), S_OK);
            assert_eq!(add_buf(smp, b3), S_OK);
            // Non-buffer COM object rejected cleanly.
            let mut attr_only = ptr::null_mut();
            assert_eq!(mf_create_attributes(&mut attr_only, 1), S_OK);
            assert_eq!(add_buf(smp, attr_only), E_NOINTERFACE);
            let attr_rel: FnRelease = vslot(attr_only, 2);
            assert_eq!(attr_rel(attr_only), 0);

            // Drop caller refs so sample solely owns b1, b2, b3.
            let b_rel: FnRelease = vslot(b1, 2);
            assert_eq!(b_rel(b1), 1);
            assert_eq!(b_rel(b2), 1);
            assert_eq!(b_rel(b3), 1);

            let mut cnt = 0u32;
            let mut tot = 0u32;
            assert_eq!(get_cnt(smp, &mut cnt), S_OK);
            assert_eq!(cnt, 3);
            assert_eq!(get_tot(smp, &mut tot), S_OK);
            assert_eq!(tot, 9);

            // CopyToBuffer: too small vs exact.
            let mut small_dst = ptr::null_mut();
            assert_eq!(mf_create_memory_buffer(4, &mut small_dst), S_OK);
            assert_eq!(copy_to(smp, small_dst), MF_E_BUFFERTOOSMALL);
            assert_eq!(b_rel(small_dst), 0);

            let mut big_dst = ptr::null_mut();
            assert_eq!(mf_create_memory_buffer(16, &mut big_dst), S_OK);
            assert_eq!(copy_to(smp, big_dst), S_OK);
            assert_eq!(
                (*big_dst).as_media_buffer().unwrap().read_bytes(),
                vec![1, 2, 3, 4, 5, 6, 7, 8, 9]
            );
            assert_eq!(b_rel(big_dst), 0);

            // ConvertToContiguousBuffer merges all 3 buffers into 1.
            let mut contig = ptr::null_mut();
            assert_eq!(to_contig(smp, &mut contig), S_OK);
            assert_eq!(get_cnt(smp, &mut cnt), S_OK);
            assert_eq!(cnt, 1);
            assert_eq!(
                (*contig).as_media_buffer().unwrap().read_bytes(),
                vec![1, 2, 3, 4, 5, 6, 7, 8, 9]
            );
            // Single-buffer ConvertToContiguousBuffer returns the existing buffer directly (AddRef'd).
            let mut single_contig = ptr::null_mut();
            assert_eq!(to_contig(smp, &mut single_contig), S_OK);
            assert_eq!(single_contig, contig);
            assert_eq!(b_rel(single_contig), 2);

            let mut fetched = ptr::null_mut();
            assert_eq!(get_idx(smp, 0, &mut fetched), S_OK);
            assert_eq!(fetched, contig);
            assert_eq!(get_idx(smp, 1, &mut fetched), E_INVALIDARG);
            assert!(fetched.is_null());
            assert_eq!(b_rel(contig), 2);
            assert_eq!(b_rel(contig), 1); // still owned by sample

            // Inherited IMFAttributes work directly on IMFSample vtable slots 3..=32.
            let smp_set_u32: FnSetU32 = vslot(smp, 21);
            let smp_get_u32: FnGetU32 = vslot(smp, 7);
            assert_eq!(smp_set_u32(smp, &TEST_KEY_A, 1234), S_OK);
            let mut smp_attr = 0u32;
            assert_eq!(smp_get_u32(smp, &TEST_KEY_A, &mut smp_attr), S_OK);
            assert_eq!(smp_attr, 1234);

            // Null-pointer safety checks across IMFAttributes/IMFMediaBuffer/IMFSample.
            assert_eq!(get_flags(smp, ptr::null_mut()), E_POINTER);
            assert_eq!(get_time(smp, ptr::null_mut()), E_POINTER);
            assert_eq!(get_cnt(smp, ptr::null_mut()), E_POINTER);
            assert_eq!(get_tot(smp, ptr::null_mut()), E_POINTER);
            assert_eq!(copy_to(smp, ptr::null_mut()), E_POINTER);
            assert_eq!(mf_create_media_type(ptr::null_mut()), E_POINTER);
            assert_eq!(mf_create_sample(ptr::null_mut()), E_POINTER);
            assert_eq!(mf_create_attributes(ptr::null_mut(), 0), E_POINTER);

            // RemoveBufferByIndex / RemoveAllBuffers.
            assert_eq!(rem_idx(smp, 5), E_INVALIDARG);
            assert_eq!(rem_idx(smp, 0), S_OK);
            assert_eq!(get_cnt(smp, &mut cnt), S_OK);
            assert_eq!(cnt, 0);
            assert_eq!(rem_all(smp), S_OK);
            assert_eq!(smp_rel(smp), 0);
        }
    }

    #[test]
    fn concurrent_lock_store_blocks_other_thread_until_unlocked() {
        let store = Arc::new(MfAttributesStore::new());
        assert_eq!(store.lock_store(), S_OK);
        assert_eq!(store.set_u32(TEST_KEY_A, 1), S_OK);

        let worker_done = Arc::new(AtomicBool::new(false));
        let store_clone = Arc::clone(&store);
        let done_clone = Arc::clone(&worker_done);
        let handle = std::thread::spawn(move || {
            assert_eq!(store_clone.set_u32(TEST_KEY_A, 2), S_OK);
            done_clone.store(true, Ordering::Release);
        });

        std::thread::sleep(std::time::Duration::from_millis(25));
        assert!(!worker_done.load(Ordering::Acquire));
        assert_eq!(store.get_u32(TEST_KEY_A), Ok(1));
        assert_eq!(store.unlock_store(), S_OK);

        handle.join().expect("worker join");
        assert!(worker_done.load(Ordering::Acquire));
        assert_eq!(store.get_u32(TEST_KEY_A), Ok(2));
    }

    fn build_synthetic_wav(
        format_tag: u16,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        pcm_payload: &[u8],
    ) -> Vec<u8> {
        let block_align = channels * (bits_per_sample / 8);
        let avg_bytes_per_sec = sample_rate * u32::from(block_align);
        let fmt_chunk_size = 16u32;
        let data_chunk_size = pcm_payload.len() as u32;
        let riff_size = 4 + (8 + fmt_chunk_size) + (8 + data_chunk_size);
        let mut wav = Vec::with_capacity((riff_size + 8) as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&riff_size.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&fmt_chunk_size.to_le_bytes());
        wav.extend_from_slice(&format_tag.to_le_bytes());
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&avg_bytes_per_sec.to_le_bytes());
        wav.extend_from_slice(&block_align.to_le_bytes());
        wav.extend_from_slice(&bits_per_sample.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_chunk_size.to_le_bytes());
        wav.extend_from_slice(pcm_payload);
        wav
    }

    struct GlobalMfResetGuard;
    impl Drop for GlobalMfResetGuard {
        fn drop(&mut self) {
            default_os_ext().mfplat.reset();
        }
    }

    #[test]
    fn source_reader_wav_pcm_16bit_stereo_48khz_read_to_eof_and_seek() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _global_guard = MF_GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _reset_guard = GlobalMfResetGuard;
        let initial_objects = default_mf_platform().active_object_count();

        // 2400 frames at 48 kHz, 16-bit stereo = 9600 bytes (50 ms).
        let total_frames = 2400usize;
        let mut expected_pcm = Vec::with_capacity(total_frames * 4);
        for f in 0..total_frames {
            let l = ((f as i32 * 37) % 32760) as i16;
            let r = (-(f as i32 * 23) % 32760) as i16;
            expected_pcm.extend_from_slice(&l.to_le_bytes());
            expected_pcm.extend_from_slice(&r.to_le_bytes());
        }
        let wav = build_synthetic_wav(1, 2, 48_000, 16, &expected_pcm);

        unsafe {
            let mut bs: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                default_mf_platform().create_memory_byte_stream(wav, &mut bs),
                S_OK
            );
            assert!(!bs.is_null());

            let mut reader_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                MFCreateSourceReaderFromByteStream(bs.cast(), ptr::null_mut(), &mut reader_raw),
                S_OK
            );
            assert!(!reader_raw.is_null());
            let reader = reader_raw.cast::<MfComObject>();

            let qi: FnQi = vslot(reader, 0);
            let rel: FnRelease = vslot(reader, 2);
            let get_sel: FnSrGetSel = vslot(reader, 3);
            let set_sel: FnSrSetSel = vslot(reader, 4);
            let get_native: FnSrGetNativeMt = vslot(reader, 5);
            let get_cur: FnSrGetCurMt = vslot(reader, 6);
            let set_cur: FnSrSetCurMt = vslot(reader, 7);
            let set_pos: FnSrSetCurPos = vslot(reader, 8);
            let read_sample: FnSrReadSample = vslot(reader, 9);
            let flush: FnSrFlush = vslot(reader, 10);
            let get_pres_attr: FnSrGetPresAttr = vslot(reader, 12);

            let mut qi_sr = ptr::null_mut();
            assert_eq!(qi(reader, &IID_IMF_SOURCE_READER, &mut qi_sr), S_OK);
            assert_eq!(rel(qi_sr.cast()), 1);

            let mut selected = 0i32;
            assert_eq!(
                get_sel(reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, &mut selected),
                S_OK
            );
            assert_eq!(selected, 1);

            // Inspect native and current media types.
            let mut native_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_native(
                    reader,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    0,
                    &mut native_mt
                ),
                S_OK
            );
            let mt_get_guid: FnGetGuid = vslot(native_mt, 10);
            let mt_get_u32: FnGetU32 = vslot(native_mt, 7);
            let mt_rel: FnRelease = vslot(native_mt, 2);
            let mut major = ZERO_GUID;
            let mut subtype = ZERO_GUID;
            let mut ch = 0u32;
            let mut rate = 0u32;
            let mut bits = 0u32;
            let mut align = 0u32;
            assert_eq!(mt_get_guid(native_mt, &MF_MT_MAJOR_TYPE, &mut major), S_OK);
            assert_eq!(mt_get_guid(native_mt, &MF_MT_SUBTYPE, &mut subtype), S_OK);
            assert_eq!(
                mt_get_u32(native_mt, &MF_MT_AUDIO_NUM_CHANNELS, &mut ch),
                S_OK
            );
            assert_eq!(
                mt_get_u32(native_mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, &mut rate),
                S_OK
            );
            assert_eq!(
                mt_get_u32(native_mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, &mut bits),
                S_OK
            );
            assert_eq!(
                mt_get_u32(native_mt, &MF_MT_AUDIO_BLOCK_ALIGNMENT, &mut align),
                S_OK
            );
            assert_eq!(major, MF_MEDIA_TYPE_AUDIO);
            assert_eq!(subtype, MF_AUDIO_FORMAT_PCM);
            assert_eq!(ch, 2);
            assert_eq!(rate, 48_000);
            assert_eq!(bits, 16);
            assert_eq!(align, 4);

            let mut no_more_mt: *mut MfComObject = 1usize as *mut MfComObject;
            assert_eq!(
                get_native(
                    reader,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    1,
                    &mut no_more_mt
                ),
                MF_E_NO_MORE_TYPES
            );
            assert!(no_more_mt.is_null());

            let mut cur_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_cur(reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, &mut cur_mt),
                S_OK
            );
            assert_eq!(
                set_cur(
                    reader,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    ptr::null_mut(),
                    cur_mt
                ),
                S_OK
            );
            assert_eq!(mt_rel(cur_mt), 0);
            assert_eq!(mt_rel(native_mt), 0);

            // Unsupported compressed codecs on SetCurrentMediaType return MF_E_TOPO_CODEC_NOT_FOUND.
            for codec in [
                MF_VIDEO_FORMAT_H264,
                MF_VIDEO_FORMAT_HEVC,
                MF_AUDIO_FORMAT_AAC,
            ] {
                let mut bad_mt: *mut MfComObject = ptr::null_mut();
                assert_eq!(mf_create_media_type(&mut bad_mt), S_OK);
                let set_g: FnSetGuid = vslot(bad_mt, 24);
                assert_eq!(set_g(bad_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
                assert_eq!(set_g(bad_mt, &MF_MT_SUBTYPE, &codec), S_OK);
                assert_eq!(
                    set_cur(
                        reader,
                        MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                        ptr::null_mut(),
                        bad_mt
                    ),
                    MF_E_TOPO_CODEC_NOT_FOUND
                );
                assert_eq!(mt_rel(bad_mt), 0);
            }

            // Presentation duration = 50 ms = 500,000 (100ns units).
            let mut dur_pv = MfPropVariant::empty();
            assert_eq!(get_pres_attr(reader, 0, &MF_PD_DURATION, &mut dur_pv), S_OK);
            assert_eq!(dur_pv.vt, VT_UI8);
            assert_eq!(dur_pv.payload[0], 500_000);

            // Read all samples until MF_SOURCE_READERF_ENDOFSTREAM.
            let mut collected = Vec::new();
            let mut timestamps = Vec::new();
            let mut durations = Vec::new();
            loop {
                let mut actual_stream = 99u32;
                let mut flags = 0u32;
                let mut ts = -1i64;
                let mut smp: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_sample(
                        reader,
                        MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                        0,
                        &mut actual_stream,
                        &mut flags,
                        &mut ts,
                        &mut smp,
                    ),
                    S_OK
                );
                assert_eq!(actual_stream, 0);
                if (flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0 {
                    assert!(smp.is_null());
                    break;
                }
                assert!(!smp.is_null());
                let smp_get_dur: FnSmpGetTime = vslot(smp, 37);
                let smp_to_contig: FnSmpToContig = vslot(smp, 41);
                let smp_rel: FnRelease = vslot(smp, 2);
                let mut dur = 0i64;
                assert_eq!(smp_get_dur(smp, &mut dur), S_OK);
                timestamps.push(ts);
                durations.push(dur);

                let mut buf: *mut MfComObject = ptr::null_mut();
                assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
                let buf_lock: FnBufLock = vslot(buf, 3);
                let buf_unlock: FnBufUnlock = vslot(buf, 4);
                let buf_rel: FnRelease = vslot(buf, 2);
                let mut raw_ptr: *mut u8 = ptr::null_mut();
                let mut max_len = 0u32;
                let mut cur_len = 0u32;
                assert_eq!(
                    buf_lock(buf, &mut raw_ptr, &mut max_len, &mut cur_len),
                    S_OK
                );
                collected.extend_from_slice(std::slice::from_raw_parts(raw_ptr, cur_len as usize));
                assert_eq!(buf_unlock(buf), S_OK);
                assert_eq!(buf_rel(buf), 1);
                assert_eq!(smp_rel(smp), 0);
            }
            assert_eq!(collected, expected_pcm);
            assert_eq!(timestamps, vec![0, 200_000, 400_000]);
            assert_eq!(durations, vec![200_000, 200_000, 100_000]);

            // Seek back to 20 ms (frame 960, byte 3840) and verify sample bytes + timestamp.
            let seek_pv = MfPropVariant::from_i64(200_000);
            assert_eq!(set_pos(reader, &ZERO_GUID, &seek_pv), S_OK);
            let mut flags = 0u32;
            let mut ts = -1i64;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_sample(
                    reader,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    0,
                    ptr::null_mut(),
                    &mut flags,
                    &mut ts,
                    &mut smp,
                ),
                S_OK
            );
            assert_eq!(flags, 0);
            assert_eq!(ts, 200_000);
            let smp_to_contig: FnSmpToContig = vslot(smp, 41);
            let smp_rel: FnRelease = vslot(smp, 2);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
            assert_eq!(
                (*buf).as_media_buffer().unwrap().read_bytes(),
                expected_pcm[3840..7680]
            );
            let buf_rel: FnRelease = vslot(buf, 2);
            assert_eq!(buf_rel(buf), 1);
            assert_eq!(smp_rel(smp), 0);

            // Deselected stream rejects ReadSample until re-selected, Flush succeeds.
            assert_eq!(set_sel(reader, 0, 0), S_OK);
            assert_eq!(
                read_sample(reader, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp,),
                MF_E_INVALIDREQUEST
            );
            assert_eq!(set_sel(reader, MF_SOURCE_READER_ALL_STREAMS, 1), S_OK);
            assert_eq!(flush(reader, MF_SOURCE_READER_ALL_STREAMS), S_OK);

            // Release all COM objects cleanly to refcount 0.
            let bs_rel: FnRelease = vslot(bs, 2);
            assert_eq!(bs_rel(bs), 0);
            assert_eq!(rel(reader), 0);
            assert_eq!(default_mf_platform().active_object_count(), initial_objects);
        }
    }

    #[test]
    fn source_reader_wav_variants_url_and_codec_not_found() {
        let platform = MfPlatformState::new();

        // 8-bit mono, 24-bit stereo, 32-bit PCM mono, 32-bit IEEE float stereo.
        for &(tag, ch, rate, bits, sample_bytes) in &[
            (1u16, 1u16, 22_050u32, 8u16, &[0x80u8, 0x90, 0x70, 0x80][..]),
            (1, 2, 44_100, 24, &[1, 2, 3, 4, 5, 6][..]),
            (1, 1, 48_000, 32, &[0, 1, 2, 3, 4, 5, 6, 7][..]),
            (3, 2, 48_000, 32, &[0, 0, 0x80, 0x3F, 0, 0, 0x80, 0xBF][..]),
        ] {
            let wav = build_synthetic_wav(tag, ch, rate, bits, sample_bytes);
            unsafe {
                let mut sr: *mut MfComObject = ptr::null_mut();
                assert_eq!(platform.create_source_reader_from_bytes(wav, &mut sr), S_OK);
                assert!(!sr.is_null());
                let read_sample: FnSrReadSample = vslot(sr, 9);
                let rel: FnRelease = vslot(sr, 2);
                let mut flags = 0u32;
                let mut smp: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_sample(
                        sr,
                        0,
                        0,
                        ptr::null_mut(),
                        &mut flags,
                        ptr::null_mut(),
                        &mut smp
                    ),
                    S_OK
                );
                assert_eq!(flags, 0);
                let smp_to_contig: FnSmpToContig = vslot(smp, 41);
                let smp_rel: FnRelease = vslot(smp, 2);
                let mut buf: *mut MfComObject = ptr::null_mut();
                assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
                assert_eq!((*buf).as_media_buffer().unwrap().read_bytes(), sample_bytes);
                let buf_rel: FnRelease = vslot(buf, 2);
                assert_eq!(buf_rel(buf), 1);
                assert_eq!(smp_rel(smp), 0);
                assert_eq!(rel(sr), 0);
            }
        }

        // Raw compressed elementary streams return MF_E_TOPO_CODEC_NOT_FOUND (0xC00D5212).
        let compressed_samples: &[&[u8]] = &[
            b"\x00\x00\x00\x01\x67\x42\x00\x1e", // Annex-B H.264 SPS
            b"\xFF\xF1\x50\x80\x02\x1F\xFC",     // ADTS AAC
        ];
        for bytes in compressed_samples {
            unsafe {
                let mut sr: *mut MfComObject = 1usize as *mut MfComObject;
                assert_eq!(
                    platform.create_source_reader_from_bytes((*bytes).to_vec(), &mut sr),
                    MF_E_TOPO_CODEC_NOT_FOUND
                );
                assert!(sr.is_null());
            }
        }
        // Bare ftyp-only MP4 header without moov is malformed/incomplete.
        unsafe {
            let mut sr: *mut MfComObject = 1usize as *mut MfComObject;
            assert_eq!(
                platform.create_source_reader_from_bytes(
                    b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom".to_vec(),
                    &mut sr
                ),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );
            assert!(sr.is_null());
        }
        // Compressed WAV wFormatTag (AAC 0x1610, MP3 0x0055).
        for bad_tag in [0x1610u16, 0x0055u16] {
            let wav = build_synthetic_wav(bad_tag, 2, 48_000, 16, &[0u8; 16]);
            unsafe {
                let mut sr: *mut MfComObject = 1usize as *mut MfComObject;
                assert_eq!(
                    platform.create_source_reader_from_bytes(wav, &mut sr),
                    MF_E_TOPO_CODEC_NOT_FOUND
                );
                assert!(sr.is_null());
            }
        }

        // MFCreateSourceReaderFromURL via mounted VfsRouter reads WAV, rejects bare ftyp,
        // and opens valid moov MP4 (returning MF_E_TOPO_CODEC_NOT_FOUND on decode request).
        let tmp_dir = std::env::temp_dir().join(format!(
            "al_mf_vfs_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let wav_path = tmp_dir.join("tone.wav");
        let bad_mp4_path = tmp_dir.join("clip.mp4");
        let good_mp4_path = tmp_dir.join("valid.mp4");
        let pcm = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        std::fs::write(&wav_path, build_synthetic_wav(1, 2, 48_000, 16, &pcm)).expect("write wav");
        std::fs::write(&bad_mp4_path, b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00")
            .expect("write bad mp4");
        let valid_mp4 = build_synthetic_mp4(
            1000,
            1000,
            &[Mp4TestTrack::video(
                *b"avc1",
                320,
                240,
                30,
                1,
                &[(b"\x00\x00\x00\x02\x65\x88", true)],
            )],
            false,
        );
        std::fs::write(&good_mp4_path, valid_mp4).expect("write valid mp4");

        let vfs = VfsRouter::default();
        vfs.mount_root("T:\\", &tmp_dir).expect("mount T:\\");

        unsafe {
            let wav_url = wide_z("file:///T:/tone.wav");
            let mut sr_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &platform,
                    Some(&vfs),
                    wav_url.as_ptr(),
                    ptr::null_mut(),
                    &mut sr_raw,
                ),
                S_OK
            );
            let sr = sr_raw.cast::<MfComObject>();
            let rel: FnRelease = vslot(sr, 2);
            assert_eq!(rel(sr), 0);

            let bad_mp4_url = wide_z("T:\\clip.mp4");
            let mut bad_sr: *mut c_void = 1usize as *mut c_void;
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &platform,
                    Some(&vfs),
                    bad_mp4_url.as_ptr(),
                    ptr::null_mut(),
                    &mut bad_sr,
                ),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );
            assert!(bad_sr.is_null());

            let good_mp4_url = wide_z("T:\\valid.mp4");
            let mut good_sr_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &platform,
                    Some(&vfs),
                    good_mp4_url.as_ptr(),
                    ptr::null_mut(),
                    &mut good_sr_raw,
                ),
                S_OK
            );
            let good_sr = good_sr_raw.cast::<MfComObject>();
            let set_cur: FnSrSetCurMt = vslot(good_sr, 7);
            let rel_sr: FnRelease = vslot(good_sr, 2);
            let mut dec_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_media_type(&mut dec_mt), S_OK);
            let set_g: FnSetGuid = vslot(dec_mt, 24);
            let rel_mt: FnRelease = vslot(dec_mt, 2);
            assert_eq!(set_g(dec_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(set_g(dec_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_NV12), S_OK);
            assert_eq!(
                set_cur(
                    good_sr,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    ptr::null_mut(),
                    dec_mt
                ),
                MF_E_TOPO_CODEC_NOT_FOUND
            );
            assert_eq!(rel_mt(dec_mt), 0);
            assert_eq!(rel_sr(good_sr), 0);
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
        assert_eq!(platform.active_object_count(), 0);
    }

    struct Mp4TestTrack<'a> {
        handler: [u8; 4],
        fourcc: [u8; 4],
        width: u16,
        height: u16,
        channels: u16,
        bits: u16,
        sample_rate: u32,
        timescale: u32,
        sample_delta: u32,
        samples: &'a [(&'a [u8], bool)],
    }

    impl<'a> Mp4TestTrack<'a> {
        fn video(
            fourcc: [u8; 4],
            width: u16,
            height: u16,
            timescale: u32,
            sample_delta: u32,
            samples: &'a [(&'a [u8], bool)],
        ) -> Self {
            Self {
                handler: *b"vide",
                fourcc,
                width,
                height,
                channels: 0,
                bits: 0,
                sample_rate: 0,
                timescale,
                sample_delta,
                samples,
            }
        }

        fn audio(
            fourcc: [u8; 4],
            channels: u16,
            bits: u16,
            sample_rate: u32,
            sample_delta: u32,
            samples: &'a [(&'a [u8], bool)],
        ) -> Self {
            Self {
                handler: *b"soun",
                fourcc,
                width: 0,
                height: 0,
                channels,
                bits,
                sample_rate,
                timescale: sample_rate,
                sample_delta,
                samples,
            }
        }
    }

    fn mp4_box(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let len = (8 + payload.len()) as u32;
        let mut out = Vec::with_capacity(len as usize);
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        out
    }

    fn build_synthetic_mp4(
        movie_timescale: u32,
        movie_duration: u32,
        tracks: &[Mp4TestTrack<'_>],
        use_co64: bool,
    ) -> Vec<u8> {
        let mut ftyp_payload = Vec::new();
        ftyp_payload.extend_from_slice(b"isom");
        ftyp_payload.extend_from_slice(&0x200u32.to_be_bytes());
        ftyp_payload.extend_from_slice(b"isommp42");
        let ftyp = mp4_box(b"ftyp", &ftyp_payload);

        let mut mdat_payload = Vec::new();
        let mut track_chunk_offsets: Vec<u64> = Vec::with_capacity(tracks.len());
        for trk in tracks {
            track_chunk_offsets.push(0); // patched once moov size is known
            for &(bytes, _) in trk.samples {
                mdat_payload.extend_from_slice(bytes);
            }
        }
        let mdat = mp4_box(b"mdat", &mdat_payload);

        let build_moov = |base_mdat_data_offset: u64| -> Vec<u8> {
            let mut moov_inner = Vec::new();
            let mut mvhd_payload = vec![0u8; 100];
            mvhd_payload[12..16].copy_from_slice(&movie_timescale.to_be_bytes());
            mvhd_payload[16..20].copy_from_slice(&movie_duration.to_be_bytes());
            moov_inner.extend_from_slice(&mp4_box(b"mvhd", &mvhd_payload));

            let mut running_rel_offset = 0u64;
            for (idx, trk) in tracks.iter().enumerate() {
                let track_offset = base_mdat_data_offset + running_rel_offset;
                for &(bytes, _) in trk.samples {
                    running_rel_offset += bytes.len() as u64;
                }

                let mut tkhd_payload = vec![0u8; 84];
                tkhd_payload[12..16].copy_from_slice(&((idx as u32) + 1).to_be_bytes());
                tkhd_payload[76..80].copy_from_slice(&(u32::from(trk.width) << 16).to_be_bytes());
                tkhd_payload[80..84].copy_from_slice(&(u32::from(trk.height) << 16).to_be_bytes());
                let tkhd = mp4_box(b"tkhd", &tkhd_payload);

                let total_ticks = (trk.samples.len() as u32) * trk.sample_delta;
                let mut mdhd_payload = vec![0u8; 24];
                mdhd_payload[12..16].copy_from_slice(&trk.timescale.to_be_bytes());
                mdhd_payload[16..20].copy_from_slice(&total_ticks.to_be_bytes());
                let mdhd = mp4_box(b"mdhd", &mdhd_payload);

                let mut hdlr_payload = vec![0u8; 24];
                hdlr_payload[8..12].copy_from_slice(&trk.handler);
                let hdlr = mp4_box(b"hdlr", &hdlr_payload);

                let entry = if &trk.handler == b"vide" {
                    let mut e = [0u8; 78];
                    e[32..34].copy_from_slice(&trk.width.to_be_bytes());
                    e[34..36].copy_from_slice(&trk.height.to_be_bytes());
                    mp4_box(&trk.fourcc, &e[8..])
                } else {
                    let mut e = [0u8; 36];
                    e[24..26].copy_from_slice(&trk.channels.to_be_bytes());
                    e[26..28].copy_from_slice(&trk.bits.to_be_bytes());
                    e[32..36].copy_from_slice(&(trk.sample_rate << 16).to_be_bytes());
                    mp4_box(&trk.fourcc, &e[8..])
                };
                let mut stsd_payload = vec![0u8; 8];
                stsd_payload[4..8].copy_from_slice(&1u32.to_be_bytes());
                stsd_payload.extend_from_slice(&entry);
                let stsd = mp4_box(b"stsd", &stsd_payload);

                let mut stts_payload = vec![0u8; 16];
                stts_payload[4..8].copy_from_slice(&1u32.to_be_bytes());
                stts_payload[8..12].copy_from_slice(&(trk.samples.len() as u32).to_be_bytes());
                stts_payload[12..16].copy_from_slice(&trk.sample_delta.to_be_bytes());
                let stts = mp4_box(b"stts", &stts_payload);

                let mut stsz_payload = vec![0u8; 12 + trk.samples.len() * 4];
                stsz_payload[8..12].copy_from_slice(&(trk.samples.len() as u32).to_be_bytes());
                for (si, &(bytes, _)) in trk.samples.iter().enumerate() {
                    stsz_payload[12 + si * 4..16 + si * 4]
                        .copy_from_slice(&(bytes.len() as u32).to_be_bytes());
                }
                let stsz = mp4_box(b"stsz", &stsz_payload);

                let mut stsc_payload = vec![0u8; 20];
                stsc_payload[4..8].copy_from_slice(&1u32.to_be_bytes());
                stsc_payload[8..12].copy_from_slice(&1u32.to_be_bytes());
                stsc_payload[12..16].copy_from_slice(&(trk.samples.len() as u32).to_be_bytes());
                stsc_payload[16..20].copy_from_slice(&1u32.to_be_bytes());
                let stsc = mp4_box(b"stsc", &stsc_payload);

                let chunk_box = if use_co64 {
                    let mut p = vec![0u8; 16];
                    p[4..8].copy_from_slice(&1u32.to_be_bytes());
                    p[8..16].copy_from_slice(&track_offset.to_be_bytes());
                    mp4_box(b"co64", &p)
                } else {
                    let mut p = vec![0u8; 12];
                    p[4..8].copy_from_slice(&1u32.to_be_bytes());
                    p[8..12].copy_from_slice(&(track_offset as u32).to_be_bytes());
                    mp4_box(b"stco", &p)
                };

                let mut stbl_inner = Vec::new();
                stbl_inner.extend_from_slice(&stsd);
                stbl_inner.extend_from_slice(&stts);
                stbl_inner.extend_from_slice(&stsz);
                stbl_inner.extend_from_slice(&stsc);
                stbl_inner.extend_from_slice(&chunk_box);

                if &trk.handler == b"vide" {
                    let sync_indices: Vec<u32> = trk
                        .samples
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &(_, kf))| kf.then_some((i + 1) as u32))
                        .collect();
                    let mut stss_payload = vec![0u8; 8 + sync_indices.len() * 4];
                    stss_payload[4..8].copy_from_slice(&(sync_indices.len() as u32).to_be_bytes());
                    for (si, &idx1) in sync_indices.iter().enumerate() {
                        stss_payload[8 + si * 4..12 + si * 4].copy_from_slice(&idx1.to_be_bytes());
                    }
                    stbl_inner.extend_from_slice(&mp4_box(b"stss", &stss_payload));
                }

                let stbl = mp4_box(b"stbl", &stbl_inner);
                let minf = mp4_box(b"minf", &stbl);
                let mut mdia_inner = Vec::new();
                mdia_inner.extend_from_slice(&mdhd);
                mdia_inner.extend_from_slice(&hdlr);
                mdia_inner.extend_from_slice(&minf);
                let mdia = mp4_box(b"mdia", &mdia_inner);

                let mut trak_inner = Vec::new();
                trak_inner.extend_from_slice(&tkhd);
                trak_inner.extend_from_slice(&mdia);
                moov_inner.extend_from_slice(&mp4_box(b"trak", &trak_inner));
            }

            mp4_box(b"moov", &moov_inner)
        };

        let probe_moov = build_moov(0);
        let mdat_data_offset = (ftyp.len() + probe_moov.len() + 8) as u64;
        let moov = build_moov(mdat_data_offset);

        let mut file = Vec::with_capacity(ftyp.len() + moov.len() + mdat.len());
        file.extend_from_slice(&ftyp);
        file.extend_from_slice(&moov);
        file.extend_from_slice(&mdat);
        file
    }

    #[test]
    fn source_reader_mp4_demux_video_audio_clean_point_and_seek() {
        let platform = MfPlatformState::new();
        let v0 = b"\x00\x00\x00\x04\x65\x88\x84\x21";
        let v1 = b"\x00\x00\x00\x03\x41\x9a\x22";
        let v2 = b"\x00\x00\x00\x04\x65\x88\x84\x99";
        let a0 = b"\x21\x10\x04\x60";
        let a1 = b"\x21\x10\x05\x70";
        // Video: 30000/1001 fps (timescale 30000, delta 1001), 3 frames (~100.1 ms).
        // Audio: 48000 Hz stereo AAC, 1024 samples/frame, 2 frames.
        let mp4 = build_synthetic_mp4(
            1000,
            100,
            &[
                Mp4TestTrack::video(
                    *b"avc1",
                    1280,
                    720,
                    30_000,
                    1001,
                    &[(v0, true), (v1, false), (v2, true)],
                ),
                Mp4TestTrack::audio(*b"mp4a", 2, 16, 48_000, 1024, &[(a0, true), (a1, true)]),
            ],
            false,
        );

        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_source_reader_from_bytes(mp4, &mut sr), S_OK);
            assert!(!sr.is_null());

            let get_nat: FnSrGetNativeMt = vslot(sr, 5);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let set_pos: FnSrSetCurPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let get_pres: FnSrGetPresAttr = vslot(sr, 12);
            let rel_sr: FnRelease = vslot(sr, 2);

            // Presentation duration = 100 ms = 1_000_000 (100ns units).
            let mut dur_pv = MfPropVariant::empty();
            assert_eq!(
                get_pres(
                    sr,
                    MF_SOURCE_READER_ALL_STREAMS,
                    &MF_PD_DURATION,
                    &mut dur_pv
                ),
                S_OK
            );
            assert_eq!(dur_pv.vt, VT_UI8);
            assert_eq!(dur_pv.payload[0], 1_000_000);

            // Native video media type: H.264, 1280x720, 30000/1001 fps.
            let mut v_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_nat(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &mut v_mt),
                S_OK
            );
            let mt_get_g: FnGetGuid = vslot(v_mt, 10);
            let mt_get_u64: FnGetU64 = vslot(v_mt, 8);
            let rel_mt: FnRelease = vslot(v_mt, 2);
            let mut guid = ZERO_GUID;
            assert_eq!(mt_get_g(v_mt, &MF_MT_MAJOR_TYPE, &mut guid), S_OK);
            assert_eq!(guid, MF_MEDIA_TYPE_VIDEO);
            assert_eq!(mt_get_g(v_mt, &MF_MT_SUBTYPE, &mut guid), S_OK);
            assert_eq!(guid, MF_VIDEO_FORMAT_H264);
            let mut packed = 0u64;
            assert_eq!(mt_get_u64(v_mt, &MF_MT_FRAME_SIZE, &mut packed), S_OK);
            assert_eq!(packed, (1280u64 << 32) | 720u64);
            assert_eq!(mt_get_u64(v_mt, &MF_MT_FRAME_RATE, &mut packed), S_OK);
            assert_eq!(packed, (30_000u64 << 32) | 1001u64);

            // Requesting matching compressed subtype succeeds; uncompressed decode returns MF_E_TOPO_CODEC_NOT_FOUND.
            assert_eq!(
                set_cur(
                    sr,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    ptr::null_mut(),
                    v_mt
                ),
                S_OK
            );
            assert_eq!(rel_mt(v_mt), 0);

            for bad_sub in [MF_VIDEO_FORMAT_NV12, MF_VIDEO_FORMAT_RGB32] {
                let mut dec_mt: *mut MfComObject = ptr::null_mut();
                assert_eq!(platform.create_media_type(&mut dec_mt), S_OK);
                let set_g: FnSetGuid = vslot(dec_mt, 24);
                assert_eq!(set_g(dec_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
                assert_eq!(set_g(dec_mt, &MF_MT_SUBTYPE, &bad_sub), S_OK);
                assert_eq!(
                    set_cur(
                        sr,
                        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                        ptr::null_mut(),
                        dec_mt
                    ),
                    MF_E_TOPO_CODEC_NOT_FOUND
                );
                assert_eq!(rel_mt(dec_mt), 0);
            }

            // Native audio media type: AAC, 2ch, 48kHz; PCM decode is supported (S_OK),
            // unsupported subtype returns MF_E_TOPO_CODEC_NOT_FOUND, then restore native AAC passthrough.
            let mut a_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_nat(sr, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, &mut a_mt),
                S_OK
            );
            let mt_get_u32: FnGetU32 = vslot(a_mt, 7);
            assert_eq!(mt_get_g(a_mt, &MF_MT_SUBTYPE, &mut guid), S_OK);
            assert_eq!(guid, MF_AUDIO_FORMAT_AAC);
            let mut ch = 0u32;
            let mut rate = 0u32;
            assert_eq!(mt_get_u32(a_mt, &MF_MT_AUDIO_NUM_CHANNELS, &mut ch), S_OK);
            assert_eq!(ch, 2);
            assert_eq!(
                mt_get_u32(a_mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, &mut rate),
                S_OK
            );
            assert_eq!(rate, 48_000);

            let mut pcm_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_media_type(&mut pcm_mt), S_OK);
            let set_g: FnSetGuid = vslot(pcm_mt, 24);
            assert_eq!(set_g(pcm_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
            assert_eq!(set_g(pcm_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_PCM), S_OK);
            assert_eq!(
                set_cur(
                    sr,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    ptr::null_mut(),
                    pcm_mt
                ),
                S_OK
            );
            assert_eq!(rel_mt(pcm_mt), 0);

            let mut bad_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_media_type(&mut bad_mt), S_OK);
            let set_g_bad: FnSetGuid = vslot(bad_mt, 24);
            assert_eq!(
                set_g_bad(bad_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(
                set_g_bad(
                    bad_mt,
                    &MF_MT_SUBTYPE,
                    &crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS
                ),
                S_OK
            );
            assert_eq!(
                set_cur(
                    sr,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    ptr::null_mut(),
                    bad_mt
                ),
                MF_E_TOPO_CODEC_NOT_FOUND
            );
            assert_eq!(rel_mt(bad_mt), 0);

            assert_eq!(
                set_cur(
                    sr,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    ptr::null_mut(),
                    a_mt
                ),
                S_OK
            );
            assert_eq!(rel_mt(a_mt), 0);

            // Read all 3 video samples and verify bytes, timestamps, durations, CleanPoint flags.
            let expected_v: &[(&[u8], i64, u32)] =
                &[(v0, 0, 1), (v1, 333_666, 0), (v2, 667_333, 1)];
            for &(exp_bytes, exp_ts, exp_clean) in expected_v {
                let mut actual = 99u32;
                let mut flags = 0u32;
                let mut ts = -1i64;
                let mut smp: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(
                        sr,
                        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                        0,
                        &mut actual,
                        &mut flags,
                        &mut ts,
                        &mut smp
                    ),
                    S_OK
                );
                assert_eq!(actual, 0);
                assert_eq!(flags, 0);
                assert_eq!(ts, exp_ts);
                let smp_get_u32: FnGetU32 = vslot(smp, 7);
                let smp_get_dur: FnSmpGetTime = vslot(smp, 37);
                let smp_to_contig: FnSmpToContig = vslot(smp, 41);
                let rel_smp: FnRelease = vslot(smp, 2);
                let mut clean = u32::MAX;
                assert_eq!(
                    smp_get_u32(smp, &MF_SAMPLE_EXTENSION_CLEAN_POINT, &mut clean),
                    S_OK
                );
                assert_eq!(clean, exp_clean);
                let mut dur = 0i64;
                assert_eq!(smp_get_dur(smp, &mut dur), S_OK);
                assert_eq!(dur, 333_666);
                let mut buf: *mut MfComObject = ptr::null_mut();
                assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
                assert_eq!((*buf).as_media_buffer().unwrap().read_bytes(), exp_bytes);
                let rel_buf: FnRelease = vslot(buf, 2);
                assert_eq!(rel_buf(buf), 1);
                assert_eq!(rel_smp(smp), 0);
            }
            // Video EOS.
            let mut flags = 0u32;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(
                    sr,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    0,
                    ptr::null_mut(),
                    &mut flags,
                    ptr::null_mut(),
                    &mut smp
                ),
                S_OK
            );
            assert_eq!(flags, MF_SOURCE_READERF_ENDOFSTREAM);
            assert!(smp.is_null());

            // Seek to 500_000 (50ms -> between v1 at 33.3ms and v2 at 66.7ms): snaps back to sync sample v0 (ts=0)!
            let seek1 = MfPropVariant::from_i64(500_000);
            assert_eq!(set_pos(sr, &ZERO_GUID, &seek1), S_OK);
            let mut ts = -1i64;
            assert_eq!(
                read_smp(
                    sr,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    0,
                    ptr::null_mut(),
                    &mut flags,
                    &mut ts,
                    &mut smp
                ),
                S_OK
            );
            assert_eq!(ts, 0);
            let rel_smp: FnRelease = vslot(smp, 2);
            assert_eq!(rel_smp(smp), 0);

            // Seek to 700_000 (70ms): lands on sync sample v2 (ts=667_333)!
            let seek2 = MfPropVariant::from_i64(700_000);
            assert_eq!(set_pos(sr, &ZERO_GUID, &seek2), S_OK);
            assert_eq!(
                read_smp(
                    sr,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    0,
                    ptr::null_mut(),
                    &mut flags,
                    &mut ts,
                    &mut smp
                ),
                S_OK
            );
            assert_eq!(ts, 667_333);
            assert_eq!(rel_smp(smp), 0);

            // Seek to 0 and test ANY_STREAM interleaved reading across video + audio.
            let seek0 = MfPropVariant::from_i64(0);
            assert_eq!(set_pos(sr, &ZERO_GUID, &seek0), S_OK);
            let mut actual_streams = Vec::new();
            loop {
                let mut actual = 99u32;
                let mut fl = 0u32;
                let mut s: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(
                        sr,
                        MF_SOURCE_READER_ANY_STREAM,
                        0,
                        &mut actual,
                        &mut fl,
                        ptr::null_mut(),
                        &mut s
                    ),
                    S_OK
                );
                if (fl & MF_SOURCE_READERF_ENDOFSTREAM) != 0 {
                    assert!(s.is_null());
                    break;
                }
                actual_streams.push(actual);
                assert_eq!(rel_smp(s), 0);
            }
            // Audio timestamps: 0, 213_333; Video timestamps: 0, 333_666, 667_333.
            assert_eq!(actual_streams, vec![0, 1, 1, 0, 0]);

            assert_eq!(rel_sr(sr), 0);
        }
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn source_reader_mp4_codec_variants_and_co64() {
        let platform = MfPlatformState::new();
        for &(fourcc, expected_subtype, use_co64) in &[
            (*b"hvc1", MF_VIDEO_FORMAT_HEVC, true),
            (*b"hev1", MF_VIDEO_FORMAT_HEVC, false),
            (*b"vp09", MF_VIDEO_FORMAT_VP90, true),
            (*b"av01", MF_VIDEO_FORMAT_AV01, false),
        ] {
            let mp4 = build_synthetic_mp4(
                1000,
                50,
                &[Mp4TestTrack::video(
                    fourcc,
                    640,
                    360,
                    24,
                    1,
                    &[(b"\xAA\xBB\xCC", true)],
                )],
                use_co64,
            );
            unsafe {
                let mut sr: *mut MfComObject = ptr::null_mut();
                assert_eq!(platform.create_source_reader_from_bytes(mp4, &mut sr), S_OK);
                let get_nat: FnSrGetNativeMt = vslot(sr, 5);
                let rel_sr: FnRelease = vslot(sr, 2);
                let mut mt: *mut MfComObject = ptr::null_mut();
                assert_eq!(get_nat(sr, 0, 0, &mut mt), S_OK);
                let mt_get_g: FnGetGuid = vslot(mt, 10);
                let rel_mt: FnRelease = vslot(mt, 2);
                let mut sub = ZERO_GUID;
                assert_eq!(mt_get_g(mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
                assert_eq!(sub, expected_subtype);
                assert_eq!(rel_mt(mt), 0);
                assert_eq!(rel_sr(sr), 0);
            }
        }
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn source_reader_mp4_hevc_hvc1_dpb_reorder_and_seek() {
        use crate::mfplat_h264::mfplat_hevc::tests::{MP4_PB_160X128, MP4_PB_160X128_HASHES};
        use crate::mfplat_mft::MF_VIDEO_FORMAT_HVC1;

        fn fnv1a64(bytes: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }

        let tmp_dir = std::env::temp_dir().join(format!(
            "al_hevc_sr_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let mp4_path = tmp_dir.join("pb_160x128.mp4");
        std::fs::write(&mp4_path, MP4_PB_160X128).expect("write hevc mp4");

        let vfs = VfsRouter::default();
        vfs.mount_root("H:\\", &tmp_dir).expect("mount H:\\");

        let platform = MfPlatformState::new();
        unsafe {
            let url = wide_z("file:///H:/pb_160x128.mp4");
            let mut sr_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &platform,
                    Some(&vfs),
                    url.as_ptr(),
                    ptr::null_mut(),
                    &mut sr_raw,
                ),
                S_OK
            );
            let sr = sr_raw.cast::<MfComObject>();
            let get_nat: FnSrGetNativeMt = vslot(sr, 5);
            let get_cur: FnSrGetCurMt = vslot(sr, 6);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let set_pos: FnSrSetCurPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let flush: FnSrFlush = vslot(sr, 10);
            let rel_sr: FnRelease = vslot(sr, 2);

            let read_buf = |sample: *mut MfComObject| -> Vec<u8> {
                let get_buf: abi_fn!(fn(*mut MfComObject, *mut *mut MfComObject) -> i32) =
                    vslot(sample, 41);
                let mut buf: *mut MfComObject = ptr::null_mut();
                assert_eq!(get_buf(sample, &mut buf), S_OK);
                let lock: abi_fn!(fn(*mut MfComObject, *mut *mut u8, *mut u32, *mut u32) -> i32) =
                    vslot(buf, 3);
                let unlock: abi_fn!(fn(*mut MfComObject) -> i32) = vslot(buf, 4);
                let rel: FnRelease = vslot(buf, 2);
                let mut p = ptr::null_mut();
                let mut max_len = 0u32;
                let mut cur_len = 0u32;
                assert_eq!(lock(buf, &mut p, &mut max_len, &mut cur_len), S_OK);
                let out = std::slice::from_raw_parts(p, cur_len as usize).to_vec();
                assert_eq!(unlock(buf), S_OK);
                // Sample still holds one reference to `buf`; it drops to 0 when `sample` is released.
                assert_eq!(rel(buf), 1);
                out
            };

            let drain_all = |sr: *mut MfComObject| -> (Vec<Vec<u8>>, Vec<i64>) {
                let mut frames = Vec::new();
                let mut timestamps = Vec::new();
                loop {
                    let mut actual = 0u32;
                    let mut flags = 0u32;
                    let mut ts = 0i64;
                    let mut sample: *mut MfComObject = ptr::null_mut();
                    assert_eq!(
                        read_smp(
                            sr,
                            MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                            0,
                            &mut actual,
                            &mut flags,
                            &mut ts,
                            &mut sample,
                        ),
                        S_OK
                    );
                    if (flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0 {
                        assert!(sample.is_null());
                        break;
                    }
                    assert_eq!(actual, 0);
                    assert!(!sample.is_null());
                    frames.push(read_buf(sample));
                    timestamps.push(ts);
                    let rel_s: FnRelease = vslot(sample, 2);
                    assert_eq!(rel_s(sample), 0);
                }
                (frames, timestamps)
            };

            let make_mt = |subtype: &Guid| -> *mut MfComObject {
                let mut mt: *mut MfComObject = ptr::null_mut();
                assert_eq!(platform.create_media_type(&mut mt), S_OK);
                let set_g: FnSetGuid = vslot(mt, 24);
                assert_eq!(set_g(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
                assert_eq!(set_g(mt, &MF_MT_SUBTYPE, subtype), S_OK);
                mt
            };

            // 1. Native media type reports MFVideoFormat_HEVC with hvcC user data and 160x128 dims.
            let mut nat_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_nat(sr, 0, 0, &mut nat_mt), S_OK);
            let mt_get_g: FnGetGuid = vslot(nat_mt, 10);
            let mt_get_u64: FnGetU64 = vslot(nat_mt, 8);
            let mt_get_blob_sz: FnGetBlobSz = vslot(nat_mt, 14);
            let rel_mt: FnRelease = vslot(nat_mt, 2);
            let mut sub = ZERO_GUID;
            assert_eq!(mt_get_g(nat_mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_VIDEO_FORMAT_HEVC);
            let mut frame_sz = 0u64;
            assert_eq!(mt_get_u64(nat_mt, &MF_MT_FRAME_SIZE, &mut frame_sz), S_OK);
            assert_eq!(frame_sz, (160u64 << 32) | 128u64);
            let mut ud_len = 0u32;
            assert_eq!(mt_get_blob_sz(nat_mt, &MF_MT_USER_DATA, &mut ud_len), S_OK);
            assert!(
                ud_len >= 23,
                "expected hvcC in MF_MT_USER_DATA, got {ud_len}"
            );
            assert_eq!(rel_mt(nat_mt), 0);

            // 2. Native HVC1 subtype round-trip via SetCurrentMediaType / GetCurrentMediaType.
            let hvc1_mt = make_mt(&MF_VIDEO_FORMAT_HVC1);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), hvc1_mt), S_OK);
            assert_eq!(rel_mt(hvc1_mt), 0);
            let mut cur_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_cur(sr, 0, &mut cur_mt), S_OK);
            assert_eq!(mt_get_g(cur_mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_VIDEO_FORMAT_HVC1);
            assert_eq!(rel_mt(cur_mt), 0);

            // 3. Decoded I420: exact DPB reordering + EOF drain matches ffmpeg hashes bit-exact.
            let i420_mt = make_mt(&MF_VIDEO_FORMAT_I420);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), i420_mt), S_OK);
            assert_eq!(rel_mt(i420_mt), 0);
            let (i420_frames, i420_ts) = drain_all(sr);
            assert_eq!(i420_frames.len(), MP4_PB_160X128_HASHES.len());
            for (i, (frame, &exp_hash)) in i420_frames
                .iter()
                .zip(MP4_PB_160X128_HASHES.iter())
                .enumerate()
            {
                assert_eq!(frame.len(), 160 * 128 * 3 / 2);
                assert_eq!(fnv1a64(frame), exp_hash, "I420 frame {i} hash mismatch");
                if i > 0 {
                    assert!(
                        i420_ts[i] >= i420_ts[i - 1],
                        "PTS out of order at {i}: {:?}",
                        i420_ts
                    );
                }
            }

            // 4. Seek back to 0 + decoded NV12: exact chroma interleaving of bit-exact I420.
            let nv12_mt = make_mt(&MF_VIDEO_FORMAT_NV12);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), nv12_mt), S_OK);
            assert_eq!(rel_mt(nv12_mt), 0);
            let pos0 = MfPropVariant::from_i64(0);
            assert_eq!(set_pos(sr, &ZERO_GUID, &pos0), S_OK);
            let (nv12_frames, nv12_ts) = drain_all(sr);
            assert_eq!(nv12_frames.len(), MP4_PB_160X128_HASHES.len());
            assert_eq!(nv12_ts, i420_ts);
            let y_len = 160 * 128;
            let uv_len = (160 / 2) * (128 / 2);
            for (i, (nv12, i420)) in nv12_frames.iter().zip(i420_frames.iter()).enumerate() {
                assert_eq!(nv12.len(), y_len + uv_len * 2);
                assert_eq!(&nv12[..y_len], &i420[..y_len], "NV12 Y mismatch frame {i}");
                for j in 0..uv_len {
                    assert_eq!(nv12[y_len + j * 2], i420[y_len + j], "NV12 U mismatch");
                    assert_eq!(
                        nv12[y_len + j * 2 + 1],
                        i420[y_len + uv_len + j],
                        "NV12 V mismatch"
                    );
                }
            }

            // 5. Flush + seek + decoded RGB32 & ARGB32 frame counts and dimensions.
            assert_eq!(flush(sr, 0), S_OK);
            let rgb32_mt = make_mt(&MF_VIDEO_FORMAT_RGB32);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), rgb32_mt), S_OK);
            assert_eq!(rel_mt(rgb32_mt), 0);
            assert_eq!(set_pos(sr, &ZERO_GUID, &pos0), S_OK);
            let (rgb_frames, rgb_ts) = drain_all(sr);
            assert_eq!(rgb_frames.len(), MP4_PB_160X128_HASHES.len());
            assert_eq!(rgb_ts, i420_ts);
            for f in &rgb_frames {
                assert_eq!(f.len(), 160 * 128 * 4);
            }

            assert_eq!(rel_sr(sr), 0);
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn source_reader_y4m_uncompressed_i420_and_malformed_bounds() {
        let platform = MfPlatformState::new();
        // 4x4 I420 frame = 4*4*3/2 = 24 bytes per frame, 2 frames at 30/1 fps.
        let frame0: Vec<u8> = (0..24u8).collect();
        let frame1: Vec<u8> = (100..124u8).collect();
        let mut y4m = Vec::new();
        y4m.extend_from_slice(b"YUV4MPEG2 W4 H4 F30:1 Ip A1:1 C420\n");
        y4m.extend_from_slice(b"FRAME\n");
        y4m.extend_from_slice(&frame0);
        y4m.extend_from_slice(b"FRAME\n");
        y4m.extend_from_slice(&frame1);

        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_source_reader_from_bytes(y4m, &mut sr), S_OK);
            let get_nat: FnSrGetNativeMt = vslot(sr, 5);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let set_pos: FnSrSetCurPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let get_pres: FnSrGetPresAttr = vslot(sr, 12);
            let rel_sr: FnRelease = vslot(sr, 2);

            let mut mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_nat(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &mut mt),
                S_OK
            );
            let mt_get_g: FnGetGuid = vslot(mt, 10);
            let mt_get_u64: FnGetU64 = vslot(mt, 8);
            let mt_get_u32: FnGetU32 = vslot(mt, 7);
            let rel_mt: FnRelease = vslot(mt, 2);
            let mut sub = ZERO_GUID;
            assert_eq!(mt_get_g(mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_VIDEO_FORMAT_I420);
            let mut sz = 0u64;
            assert_eq!(mt_get_u64(mt, &MF_MT_FRAME_SIZE, &mut sz), S_OK);
            assert_eq!(sz, (4u64 << 32) | 4u64);
            let mut stride = 0u32;
            assert_eq!(mt_get_u32(mt, &MF_MT_DEFAULT_STRIDE, &mut stride), S_OK);
            assert_eq!(stride, 4);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), mt), S_OK);
            assert_eq!(rel_mt(mt), 0);

            let mut dur_pv = MfPropVariant::empty();
            assert_eq!(get_pres(sr, 0, &MF_PD_DURATION, &mut dur_pv), S_OK);
            assert_eq!(dur_pv.payload[0], 666_666);

            for (expected, exp_ts) in [(&frame0, 0i64), (&frame1, 333_333i64)] {
                let mut flags = 0u32;
                let mut ts = -1i64;
                let mut smp: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                    S_OK
                );
                assert_eq!(flags, 0);
                assert_eq!(ts, exp_ts);
                let smp_to_contig: FnSmpToContig = vslot(smp, 41);
                let rel_smp: FnRelease = vslot(smp, 2);
                let mut buf: *mut MfComObject = ptr::null_mut();
                assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
                assert_eq!((*buf).as_media_buffer().unwrap().read_bytes(), *expected);
                let rel_buf: FnRelease = vslot(buf, 2);
                assert_eq!(rel_buf(buf), 1);
                assert_eq!(rel_smp(smp), 0);
            }
            let mut flags = 0u32;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(
                    sr,
                    0,
                    0,
                    ptr::null_mut(),
                    &mut flags,
                    ptr::null_mut(),
                    &mut smp
                ),
                S_OK
            );
            assert_eq!(flags, MF_SOURCE_READERF_ENDOFSTREAM);
            assert!(smp.is_null());

            // Seek to frame 1 (333_333) and verify frame1 bytes.
            let seek_pv = MfPropVariant::from_i64(333_333);
            assert_eq!(set_pos(sr, &ZERO_GUID, &seek_pv), S_OK);
            let mut ts = -1i64;
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            assert_eq!(ts, 333_333);
            let smp_to_contig: FnSmpToContig = vslot(smp, 41);
            let rel_smp: FnRelease = vslot(smp, 2);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
            assert_eq!((*buf).as_media_buffer().unwrap().read_bytes(), frame1);
            let rel_buf: FnRelease = vslot(buf, 2);
            assert_eq!(rel_buf(buf), 1);
            assert_eq!(rel_smp(smp), 0);
            assert_eq!(rel_sr(sr), 0);
        }

        // Malformed MP4 & Y4M bounds checks must fail cleanly without leaks or panics.
        let malformed_containers: &[&[u8]] = &[
            b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00", // truncated ftyp
            b"\x00\x00\x00\x10ftypisom\x00\x00\x02\x00\xFF\xFF\xFF\xFFmoov", // oversized moov
            b"YUV4MPEG2 W4 H4 F30:1 C444\nFRAME\n123456", // unsupported Y4M chroma
            b"YUV4MPEG2 W4 H4 F30:1 C420\nFRAME\nshort", // truncated Y4M frame
            b"YUV4MPEG2 W4 H4 F0:1 C420\nFRAME\n",       // invalid Y4M fps
        ];
        for bad in malformed_containers {
            unsafe {
                let mut sr: *mut MfComObject = 1usize as *mut MfComObject;
                assert_eq!(
                    platform.create_source_reader_from_bytes((*bad).to_vec(), &mut sr),
                    MF_E_UNSUPPORTED_BYTESTREAM_TYPE
                );
                assert!(sr.is_null());
            }
        }
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn source_reader_decodes_flac_and_demuxes_ogg_via_vfs() {
        use crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS;
        use crate::mfplat_ogg_flac::{flac_crc16, flac_crc8, ogg_page_crc32};

        let platform = MfPlatformState::new();
        platform.startup(MF_VERSION, MFSTARTUP_FULL);

        // Build 2-frame mono 16-bit 48kHz FLAC (16 samples per frame, CONSTANT values 120 and -240).
        let mut si = [0u8; 34];
        si[0..2].copy_from_slice(&16u16.to_be_bytes());
        si[2..4].copy_from_slice(&16u16.to_be_bytes());
        let packed = (48_000u64 << 44) | (15u64 << 36) | 32u64;
        si[10..18].copy_from_slice(&packed.to_be_bytes());

        let build_const_frame = |frame_idx: u8, val: i16| -> Vec<u8> {
            let mut f = vec![0xFF, 0xF8, 0x6A, 0x08, frame_idx, 15]; // bs=16 (code 6 => 15), sr=48k (0xA), ch=1 (0), bps=16 (4<<1=8)
            let c8 = flac_crc8(&f);
            f.push(c8);
            // Subframe header: 0 pad, 000000 CONSTANT, 0 no wasted => byte 0x00, followed by 16-bit sample BE
            f.push(0x00);
            f.extend_from_slice(&val.to_be_bytes());
            let c16 = flac_crc16(&f);
            f.extend_from_slice(&c16.to_be_bytes());
            f
        };

        let mut flac_bytes = Vec::new();
        flac_bytes.extend_from_slice(b"fLaC");
        flac_bytes.push(0x80);
        flac_bytes.extend_from_slice(&[0x00, 0x00, 34]);
        flac_bytes.extend_from_slice(&si);
        flac_bytes.extend_from_slice(&build_const_frame(0, 120));
        flac_bytes.extend_from_slice(&build_const_frame(1, -240));

        // Mount VFS directory and verify sandboxed VFS URL opening + traversal rejection.
        let tmp_dir = std::env::temp_dir().join(format!(
            "al_mf_ogg_flac_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        std::fs::write(tmp_dir.join("tone.flac"), &flac_bytes).expect("write flac");

        let vfs = VfsRouter::default();
        vfs.mount_root("T:\\", &tmp_dir).expect("mount T:\\");

        unsafe {
            let bad_url = wide_z("T:\\..\\outside.flac");
            let mut bad_sr: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &platform,
                    Some(&vfs),
                    bad_url.as_ptr(),
                    ptr::null_mut(),
                    &mut bad_sr,
                ),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );
            assert!(bad_sr.is_null());

            let flac_url = wide_z("file:///T:/tone.flac");
            let mut sr_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &platform,
                    Some(&vfs),
                    flac_url.as_ptr(),
                    ptr::null_mut(),
                    &mut sr_raw,
                ),
                S_OK
            );
            let sr = sr_raw.cast::<MfComObject>();
            let get_nat: FnSrGetNativeMt = vslot(sr, 5);
            let get_cur: FnSrGetCurMt = vslot(sr, 6);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let set_pos: FnSrSetCurPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel_sr: FnRelease = vslot(sr, 2);

            let mut nat_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_nat(sr, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, &mut nat_mt),
                S_OK
            );
            let mt_get_g: FnGetGuid = vslot(nat_mt, 10);
            let mt_get_u32: FnGetU32 = vslot(nat_mt, 7);
            let rel_mt: FnRelease = vslot(nat_mt, 2);
            let mut guid = ZERO_GUID;
            assert_eq!(mt_get_g(nat_mt, &MF_MT_SUBTYPE, &mut guid), S_OK);
            assert_eq!(guid, MF_AUDIO_FORMAT_PCM);
            let mut bps = 0u32;
            assert_eq!(
                mt_get_u32(nat_mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, &mut bps),
                S_OK
            );
            assert_eq!(bps, 16);
            assert_eq!(rel_mt(nat_mt), 0);

            // Read frame 0 as PCM16
            let mut flags = 0u32;
            let mut ts = -1i64;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            assert_eq!(flags, 0);
            assert_eq!(ts, 0);
            let smp_to_contig: FnSmpToContig = vslot(smp, 41);
            let rel_smp: FnRelease = vslot(smp, 2);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
            let bytes_f0 = (*buf).as_media_buffer().unwrap().read_bytes();
            assert_eq!(bytes_f0.len(), 32);
            assert_eq!(&bytes_f0[0..2], &120i16.to_le_bytes());
            let rel_buf: FnRelease = vslot(buf, 2);
            assert_eq!(rel_buf(buf), 1);
            assert_eq!(rel_smp(smp), 0);

            // Switch current media type to Float32, seek to frame 1, and read float samples.
            let mut f_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_media_type(&mut f_mt), S_OK);
            let set_g: FnSetGuid = vslot(f_mt, 24);
            let set_u32: FnSetU32 = vslot(f_mt, 21);
            assert_eq!(set_g(f_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
            assert_eq!(set_g(f_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT), S_OK);
            assert_eq!(set_u32(f_mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, 32), S_OK);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), f_mt), S_OK);
            assert_eq!(rel_mt(f_mt), 0);

            let mut cur_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_cur(sr, 0, &mut cur_mt), S_OK);
            assert_eq!(mt_get_g(cur_mt, &MF_MT_SUBTYPE, &mut guid), S_OK);
            assert_eq!(guid, MF_AUDIO_FORMAT_FLOAT);
            assert_eq!(rel_mt(cur_mt), 0);

            let seek_f1 = MfPropVariant::from_i64(3_334);
            assert_eq!(set_pos(sr, &ZERO_GUID, &seek_f1), S_OK);
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            assert_eq!(ts, 3_333);
            let smp_to_contig: FnSmpToContig = vslot(smp, 41);
            let rel_smp: FnRelease = vslot(smp, 2);
            let mut buf2: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf2), S_OK);
            let bytes_f1 = (*buf2).as_media_buffer().unwrap().read_bytes();
            assert_eq!(bytes_f1.len(), 64);
            let s0 = f32::from_le_bytes(bytes_f1[0..4].try_into().unwrap());
            assert!((s0 - (-240.0 / 32768.0)).abs() < 1e-6);
            let rel_buf2: FnRelease = vslot(buf2, 2);
            assert_eq!(rel_buf2(buf2), 1);
            assert_eq!(rel_smp(smp), 0);
            assert_eq!(rel_sr(sr), 0);
        }

        // Verify Ogg Opus passthrough + MF_E_TOPO_CODEC_NOT_FOUND on PCM decode request.
        let make_ogg_page = |flags: u8, gran: u64, serial: u32, seq: u32, pkt: &[u8]| -> Vec<u8> {
            let mut p = Vec::with_capacity(28 + pkt.len());
            p.extend_from_slice(b"OggS");
            p.push(0);
            p.push(flags);
            p.extend_from_slice(&gran.to_le_bytes());
            p.extend_from_slice(&serial.to_le_bytes());
            p.extend_from_slice(&seq.to_le_bytes());
            p.extend_from_slice(&0u32.to_le_bytes());
            p.push(1);
            p.push(pkt.len() as u8);
            p.extend_from_slice(pkt);
            let crc = ogg_page_crc32(&p);
            p[22..26].copy_from_slice(&crc.to_le_bytes());
            p
        };
        let mut opus_head = vec![0u8; 19];
        opus_head[0..8].copy_from_slice(b"OpusHead");
        opus_head[8] = 1;
        opus_head[9] = 2;
        opus_head[12..16].copy_from_slice(&48_000u32.to_le_bytes());
        let mut ogg_bytes = Vec::new();
        ogg_bytes.extend_from_slice(&make_ogg_page(0x02, 0, 42, 0, &opus_head));
        ogg_bytes.extend_from_slice(&make_ogg_page(
            0x00,
            0,
            42,
            1,
            b"OpusTags\x00\x00\x00\x00\x00\x00\x00\x00",
        ));
        ogg_bytes.extend_from_slice(&make_ogg_page(0x04, 960, 42, 2, &[0xF8, 0xAA, 0xBB]));

        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                platform.create_source_reader_from_bytes(ogg_bytes, &mut sr),
                S_OK
            );
            let get_nat: FnSrGetNativeMt = vslot(sr, 5);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel_sr: FnRelease = vslot(sr, 2);

            let mut mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_nat(sr, 0, 0, &mut mt), S_OK);
            let mt_get_g: FnGetGuid = vslot(mt, 10);
            let rel_mt: FnRelease = vslot(mt, 2);
            let mut sub = ZERO_GUID;
            assert_eq!(mt_get_g(mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_AUDIO_FORMAT_OPUS);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), mt), S_OK);
            assert_eq!(rel_mt(mt), 0);

            // Requesting PCM decode on Opus now succeeds, and switching back to native passthrough still works.
            let mut dec_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_media_type(&mut dec_mt), S_OK);
            let set_g: FnSetGuid = vslot(dec_mt, 24);
            assert_eq!(set_g(dec_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
            assert_eq!(set_g(dec_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_PCM), S_OK);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), dec_mt), S_OK);
            assert_eq!(set_g(dec_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_OPUS), S_OK);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), dec_mt), S_OK);
            assert_eq!(rel_mt(dec_mt), 0);

            let mut flags = 0u32;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(
                    sr,
                    0,
                    0,
                    ptr::null_mut(),
                    &mut flags,
                    ptr::null_mut(),
                    &mut smp
                ),
                S_OK
            );
            let smp_to_contig: FnSmpToContig = vslot(smp, 41);
            let rel_smp: FnRelease = vslot(smp, 2);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
            assert_eq!(
                (*buf).as_media_buffer().unwrap().read_bytes(),
                [0xF8, 0xAA, 0xBB]
            );
            let rel_buf: FnRelease = vslot(buf, 2);
            assert_eq!(rel_buf(buf), 1);
            assert_eq!(rel_smp(smp), 0);
            assert_eq!(rel_sr(sr), 0);
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn source_reader_decodes_ogg_vorbis_with_passthrough_pcm16_float32_and_seek_preroll() {
        use crate::mfplat_ebml::MF_AUDIO_FORMAT_VORBIS;
        use crate::mfplat_ogg_flac::ogg_page_crc32;
        use crate::mfplat_vorbis::tests::{
            build_test_vorbis_audio_packet, build_test_vorbis_headers,
        };

        let make_ogg_page = |flags: u8, gran: u64, serial: u32, seq: u32, pkt: &[u8]| -> Vec<u8> {
            let mut p = Vec::with_capacity(28 + pkt.len());
            p.extend_from_slice(b"OggS");
            p.push(0);
            p.push(flags);
            p.extend_from_slice(&gran.to_le_bytes());
            p.extend_from_slice(&serial.to_le_bytes());
            p.extend_from_slice(&seq.to_le_bytes());
            p.extend_from_slice(&0u32.to_le_bytes());
            p.push(1);
            p.push(pkt.len() as u8);
            p.extend_from_slice(pkt);
            let crc = ogg_page_crc32(&p);
            p[22..26].copy_from_slice(&crc.to_le_bytes());
            p
        };

        let (id, cmt, setup) = build_test_vorbis_headers(2, 44_100, 6, 8, true);
        // 4 audio packets: p0 (short 64, primes), p1 (long 256 -> 80 frames), p2 (long 256 -> 128 frames), p3 (short 64 -> 80 frames)
        let p0 = build_test_vorbis_audio_packet(false, false, false, 2, false);
        let p1 = build_test_vorbis_audio_packet(true, false, true, 2, false);
        let p2 = build_test_vorbis_audio_packet(true, true, false, 2, false);
        let p3 = build_test_vorbis_audio_packet(false, false, false, 2, false);

        let mut ogg_bytes = Vec::new();
        ogg_bytes.extend_from_slice(&make_ogg_page(0x02, 0, 77, 0, &id));
        ogg_bytes.extend_from_slice(&make_ogg_page(0x00, 0, 77, 1, &cmt));
        ogg_bytes.extend_from_slice(&make_ogg_page(0x00, 0, 77, 2, &setup));
        ogg_bytes.extend_from_slice(&make_ogg_page(0x00, 0, 77, 3, &p0));
        ogg_bytes.extend_from_slice(&make_ogg_page(0x00, 80, 77, 4, &p1));
        ogg_bytes.extend_from_slice(&make_ogg_page(0x00, 208, 77, 5, &p2));
        ogg_bytes.extend_from_slice(&make_ogg_page(0x04, 288, 77, 6, &p3));

        let platform = MfPlatformState::new();
        platform.startup(MF_VERSION, MFSTARTUP_FULL);

        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                platform.create_source_reader_from_bytes(ogg_bytes, &mut sr),
                S_OK
            );
            let get_nat: FnSrGetNativeMt = vslot(sr, 5);
            let get_cur: FnSrGetCurMt = vslot(sr, 6);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let set_pos: FnSrSetCurPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel_sr: FnRelease = vslot(sr, 2);

            // 1. Native type is MFAudioFormat_Vorbis with MF_MT_USER_DATA
            let mut nat_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_nat(sr, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, &mut nat_mt),
                S_OK
            );
            let mt_get_g: FnGetGuid = vslot(nat_mt, 10);
            let mt_get_u32: FnGetU32 = vslot(nat_mt, 7);
            let rel_mt: FnRelease = vslot(nat_mt, 2);
            let mut sub = ZERO_GUID;
            assert_eq!(mt_get_g(nat_mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_AUDIO_FORMAT_VORBIS);
            let mut ch = 0u32;
            assert_eq!(mt_get_u32(nat_mt, &MF_MT_AUDIO_NUM_CHANNELS, &mut ch), S_OK);
            assert_eq!(ch, 2);
            let user_data = (*nat_mt)
                .as_attributes_store()
                .unwrap()
                .get_blob(MF_MT_USER_DATA)
                .expect("vorbis user data");
            assert!(!user_data.is_empty());

            // 2. Default current type is decoded PCM16
            let mut cur_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_cur(sr, 0, &mut cur_mt), S_OK);
            assert_eq!(mt_get_g(cur_mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_AUDIO_FORMAT_PCM);
            assert_eq!(rel_mt(cur_mt), 0);

            // Read packet 1 (after priming packet 0) in PCM16: 80 stereo frames = 320 bytes
            let mut flags = 0u32;
            let mut ts = -1i64;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            assert_eq!(flags, 0);
            assert_eq!(ts, 0);
            let smp_to_contig: FnSmpToContig = vslot(smp, 41);
            let rel_smp: FnRelease = vslot(smp, 2);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
            let pcm16_p1 = (*buf).as_media_buffer().unwrap().read_bytes();
            assert_eq!(pcm16_p1.len(), 80 * 2 * 2);
            let rel_buf: FnRelease = vslot(buf, 2);
            assert_eq!(rel_buf(buf), 1);
            assert_eq!(rel_smp(smp), 0);

            // Read packet 2 sequentially in PCM16 (save for seek pre-roll verification)
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            let expected_ts_p2 = ts;
            let mut buf2: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf2), S_OK);
            let pcm16_p2_seq = (*buf2).as_media_buffer().unwrap().read_bytes();
            assert_eq!(pcm16_p2_seq.len(), 128 * 2 * 2);
            assert_eq!(rel_buf(buf2), 1);
            assert_eq!(rel_smp(smp), 0);

            // 3. Seek back to packet 2's timestamp and verify pre-roll yields identical PCM16 bytes
            let seek_p2 = MfPropVariant::from_i64(expected_ts_p2 + 1_000);
            assert_eq!(set_pos(sr, &ZERO_GUID, &seek_p2), S_OK);
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            assert_eq!(ts, expected_ts_p2);
            let mut buf_seek: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf_seek), S_OK);
            let pcm16_p2_seek = (*buf_seek).as_media_buffer().unwrap().read_bytes();
            assert_eq!(pcm16_p2_seek, pcm16_p2_seq);
            assert_eq!(rel_buf(buf_seek), 1);
            assert_eq!(rel_smp(smp), 0);

            // 4. Switch to Float32 and read packet 3 (80 stereo f32 frames = 640 bytes)
            let mut f_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_media_type(&mut f_mt), S_OK);
            let set_g: FnSetGuid = vslot(f_mt, 24);
            let set_u32: FnSetU32 = vslot(f_mt, 21);
            assert_eq!(set_g(f_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
            assert_eq!(set_g(f_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT), S_OK);
            assert_eq!(set_u32(f_mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, 32), S_OK);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), f_mt), S_OK);
            assert_eq!(rel_mt(f_mt), 0);

            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            let mut buf_f32: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf_f32), S_OK);
            let f32_p3 = (*buf_f32).as_media_buffer().unwrap().read_bytes();
            assert_eq!(f32_p3.len(), 80 * 2 * 4);
            assert_eq!(rel_buf(buf_f32), 1);
            assert_eq!(rel_smp(smp), 0);

            // 5. Switch to native MFAudioFormat_Vorbis passthrough, seek to 0, read raw packet 0
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), nat_mt), S_OK);
            assert_eq!(rel_mt(nat_mt), 0);
            let seek_zero = MfPropVariant::from_i64(0);
            assert_eq!(set_pos(sr, &ZERO_GUID, &seek_zero), S_OK);
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            let mut buf_raw: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf_raw), S_OK);
            assert_eq!((*buf_raw).as_media_buffer().unwrap().read_bytes(), p0);
            assert_eq!(rel_buf(buf_raw), 1);
            assert_eq!(rel_smp(smp), 0);
            assert_eq!(rel_sr(sr), 0);
        }

        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn source_reader_adts_and_mp4_aac_lc_decode_passthrough_and_seek() {
        let platform = MfPlatformState::new();
        let blk0 = crate::mfplat_aac::tests::build_synthetic_aac_raw_block(
            true, false, 175, 10, 20, false,
        );
        let blk1 = crate::mfplat_aac::tests::build_synthetic_aac_raw_block(
            true, false, 175, 10, 22, false,
        );
        let blk2 = crate::mfplat_aac::tests::build_synthetic_aac_raw_block(
            true, false, 175, 10, 24, false,
        );

        // 1. Raw ADTS .aac (48kHz stereo, 3 frames)
        let f0 = crate::mfplat_aac::tests::encode_adts_frame(3, 2, true, &blk0);
        let f1 = crate::mfplat_aac::tests::encode_adts_frame(3, 2, true, &blk1);
        let f2 = crate::mfplat_aac::tests::encode_adts_frame(3, 2, true, &blk2);
        let mut adts_bytes = Vec::new();
        adts_bytes.extend_from_slice(&f0);
        adts_bytes.extend_from_slice(&f1);
        adts_bytes.extend_from_slice(&f2);

        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                platform.create_source_reader_from_bytes(adts_bytes, &mut sr),
                S_OK
            );
            let get_nat: FnSrGetNativeMt = vslot(sr, 5);
            let get_cur: FnSrGetCurMt = vslot(sr, 6);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let set_pos: FnSrSetCurPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel_sr: FnRelease = vslot(sr, 2);

            let mut nat_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_nat(sr, 0, 0, &mut nat_mt), S_OK);
            let mt_get_g: FnGetGuid = vslot(nat_mt, 10);
            let rel_mt: FnRelease = vslot(nat_mt, 2);
            let mut sub = ZERO_GUID;
            assert_eq!(mt_get_g(nat_mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_AUDIO_FORMAT_AAC);

            let mut cur_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_cur(sr, 0, &mut cur_mt), S_OK);
            assert_eq!(mt_get_g(cur_mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_AUDIO_FORMAT_PCM);
            assert_eq!(rel_mt(cur_mt), 0);

            // Read frame 0 and frame 1 in PCM16 (1024 stereo frames = 4096 bytes each)
            let mut flags = 0u32;
            let mut ts = -1i64;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            assert_eq!(ts, 0);
            let smp_to_contig: FnSmpToContig = vslot(smp, 41);
            let rel_smp: FnRelease = vslot(smp, 2);
            let mut buf0: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf0), S_OK);
            let pcm_f0 = (*buf0).as_media_buffer().unwrap().read_bytes();
            assert_eq!(pcm_f0.len(), 1024 * 2 * 2);
            assert!(pcm_f0.iter().any(|&b| b != 0));
            let rel_buf: FnRelease = vslot(buf0, 2);
            assert_eq!(rel_buf(buf0), 1);
            assert_eq!(rel_smp(smp), 0);

            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            let ts_f1 = ts;
            let mut buf1: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf1), S_OK);
            let pcm_f1_seq = (*buf1).as_media_buffer().unwrap().read_bytes();
            assert_eq!(pcm_f1_seq.len(), 1024 * 2 * 2);
            assert_eq!(rel_buf(buf1), 1);
            assert_eq!(rel_smp(smp), 0);

            // Seek back to frame 1 -> pre-roll must produce identical PCM16 bytes!
            let pv_seek = MfPropVariant::from_i64(ts_f1);
            assert_eq!(set_pos(sr, &ZERO_GUID, &pv_seek), S_OK);
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            assert_eq!(ts, ts_f1);
            let mut buf1_seek: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf1_seek), S_OK);
            assert_eq!(
                (*buf1_seek).as_media_buffer().unwrap().read_bytes(),
                pcm_f1_seq
            );
            assert_eq!(rel_buf(buf1_seek), 1);
            assert_eq!(rel_smp(smp), 0);

            // Switch to Float32 for frame 2 (1024 * 2 * 4 = 8192 bytes)
            let mut f_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_media_type(&mut f_mt), S_OK);
            let set_g: FnSetGuid = vslot(f_mt, 24);
            let set_u32: FnSetU32 = vslot(f_mt, 21);
            assert_eq!(set_g(f_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
            assert_eq!(set_g(f_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT), S_OK);
            assert_eq!(set_u32(f_mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, 32), S_OK);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), f_mt), S_OK);
            assert_eq!(rel_mt(f_mt), 0);

            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            let mut buf2_f32: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf2_f32), S_OK);
            assert_eq!(
                (*buf2_f32).as_media_buffer().unwrap().read_bytes().len(),
                1024 * 2 * 4
            );
            assert_eq!(rel_buf(buf2_f32), 1);
            assert_eq!(rel_smp(smp), 0);

            // Switch to NativeAac passthrough, seek to 0, verify raw ADTS frame 0
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), nat_mt), S_OK);
            assert_eq!(rel_mt(nat_mt), 0);
            let pv_zero = MfPropVariant::from_i64(0);
            assert_eq!(set_pos(sr, &ZERO_GUID, &pv_zero), S_OK);
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            let mut buf_raw: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf_raw), S_OK);
            assert_eq!((*buf_raw).as_media_buffer().unwrap().read_bytes(), f0);
            assert_eq!(rel_buf(buf_raw), 1);
            assert_eq!(rel_smp(smp), 0);
            assert_eq!(rel_sr(sr), 0);
        }

        // 2. MP4 mp4a (AAC-LC) track decoded to PCM16 via SetCurrentMediaType
        let mp4 = build_synthetic_mp4(
            48_000,
            2048,
            &[Mp4TestTrack::audio(
                *b"mp4a",
                2,
                16,
                48_000,
                1024,
                &[(&blk0, true), (&blk1, true)],
            )],
            false,
        );
        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_source_reader_from_bytes(mp4, &mut sr), S_OK);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let get_cur: FnSrGetCurMt = vslot(sr, 6);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel_sr: FnRelease = vslot(sr, 2);

            let mut pcm_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_media_type(&mut pcm_mt), S_OK);
            let set_g: FnSetGuid = vslot(pcm_mt, 24);
            assert_eq!(set_g(pcm_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
            assert_eq!(set_g(pcm_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_PCM), S_OK);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), pcm_mt), S_OK);
            let rel_mt: FnRelease = vslot(pcm_mt, 2);
            assert_eq!(rel_mt(pcm_mt), 0);

            let mut cur_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_cur(sr, 0, &mut cur_mt), S_OK);
            let mt_get_g: FnGetGuid = vslot(cur_mt, 10);
            let mut sub = ZERO_GUID;
            assert_eq!(mt_get_g(cur_mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_AUDIO_FORMAT_PCM);
            assert_eq!(rel_mt(cur_mt), 0);

            let mut flags = 0u32;
            let mut ts = -1i64;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            let smp_to_contig: FnSmpToContig = vslot(smp, 41);
            let rel_smp: FnRelease = vslot(smp, 2);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
            let mp4_pcm = (*buf).as_media_buffer().unwrap().read_bytes();
            assert_eq!(mp4_pcm.len(), 1024 * 2 * 2);
            assert!(mp4_pcm.iter().any(|&b| b != 0));
            let rel_buf: FnRelease = vslot(buf, 2);
            assert_eq!(rel_buf(buf), 1);
            assert_eq!(rel_smp(smp), 0);
            assert_eq!(rel_sr(sr), 0);
        }

        assert_eq!(platform.active_object_count(), 0);
    }
}
