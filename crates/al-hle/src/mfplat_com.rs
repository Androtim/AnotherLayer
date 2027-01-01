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

#[path = "mfplat_video_color.rs"]
pub mod mfplat_video_color;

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
/// `MF_SOURCE_READER_MEDIASOURCE` (`0xFFFFFFFF`, `mfreadwrite.h`).
pub const MF_SOURCE_READER_MEDIASOURCE: u32 = 0xFFFF_FFFF;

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

/// `MF_E_DXGI_DEVICE_NOT_INITIALIZED` (`0x80041000`).
pub const MF_E_DXGI_DEVICE_NOT_INITIALIZED: i32 = 0x8004_1000u32 as i32;
/// `MF_E_DXGI_NEW_VIDEO_DEVICE` (`0x80041001`).
pub const MF_E_DXGI_NEW_VIDEO_DEVICE: i32 = 0x8004_1001u32 as i32;
/// `MF_E_DXGI_VIDEO_DEVICE_LOCKED` (`0x80041002`).
pub const MF_E_DXGI_VIDEO_DEVICE_LOCKED: i32 = 0x8004_1002u32 as i32;
/// `E_HANDLE` (`0x80070006`).
pub const E_HANDLE: i32 = 0x8007_0006u32 as i32;
/// `WAIT_TIMEOUT` as HRESULT (`0x80070102`).
pub const HRESULT_WAIT_TIMEOUT: i32 = 0x8007_0102u32 as i32;

/// `IMFByteStream` (`ad4c1b00-4bf7-422f-9175-756693d9130d`).
pub const IID_IMF_BYTE_STREAM: Guid = Guid::new(
    0xad4c_1b00,
    0x4bf7,
    0x422f,
    [0x91, 0x75, 0x75, 0x66, 0x93, 0xd9, 0x13, 0x0d],
);

/// `IMFDXGIDeviceManager` (`eb533d5d-2db6-40f8-97a9-494692014f07`).
pub const IID_IMF_DXGI_DEVICE_MANAGER: Guid = Guid::new(
    0xeb53_3d5d,
    0x2db6,
    0x40f8,
    [0x97, 0xa9, 0x49, 0x46, 0x92, 0x01, 0x4f, 0x07],
);

/// `IMFDXGIBuffer` (`e7174cfa-1c9e-48b1-8866-626226bfc258`).
pub const IID_IMF_DXGI_BUFFER: Guid = Guid::new(
    0xe717_4cfa,
    0x1c9e,
    0x48b1,
    [0x88, 0x66, 0x62, 0x62, 0x26, 0xbf, 0xc2, 0x58],
);

/// `IMF2DBuffer` (`7dc9d5f9-9ed9-44ec-9bbf-0600bb589fbb`).
pub const IID_IMF_2D_BUFFER: Guid = Guid::new(
    0x7dc9_d5f9,
    0x9ed9,
    0x44ec,
    [0x9b, 0xbf, 0x06, 0x00, 0xbb, 0x58, 0x9f, 0xbb],
);

/// `MF_SOURCE_READER_D3D_MANAGER` (`ec822da2-e1e9-4b29-a0d8-563c719f5269`).
pub const MF_SOURCE_READER_D3D_MANAGER: Guid = Guid::new(
    0xec82_2da2,
    0xe1e9,
    0x4b29,
    [0xa0, 0xd8, 0x56, 0x3c, 0x71, 0x9f, 0x52, 0x69],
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

/// `MFVideoFormat_P016` (`36313050-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_P016: Guid = Guid::new(
    0x3631_3050,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_YUY2` (`32595559-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_YUY2: Guid = Guid::new(
    0x3259_5559,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_UYVY` (`59565955-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_UYVY: Guid = Guid::new(
    0x5956_5955,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_IYUV` (`56555949-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_IYUV: Guid = Guid::new(
    0x5655_5949,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_YV12` (`32315659-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_YV12: Guid = Guid::new(
    0x3231_5659,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_AYUV` (`56555941-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_AYUV: Guid = Guid::new(
    0x5655_5941,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_ABGR32` (`D3DFMT_A8B8G8R8` = `0x20`, LE `[R, G, B, A]`).
pub const MF_VIDEO_FORMAT_ABGR32: Guid = Guid::new(
    0x0000_0020,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_A16B16G16R16F` (`D3DFMT_A16B16G16R16F` = `0x71`, LE `[f16 R, G, B, A]`).
pub const MF_VIDEO_FORMAT_RGBA16F: Guid = Guid::new(
    0x0000_0071,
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

#[cfg(target_pointer_width = "64")]
#[inline]
fn is_canonical_addr(addr: usize) -> bool {
    addr <= 0x0000_7FFF_FFFF_FFFF
}

#[cfg(not(target_pointer_width = "64"))]
#[inline]
fn is_canonical_addr(_addr: usize) -> bool {
    true
}

#[inline]
pub(crate) fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    let addr = ptr as usize;
    !ptr.is_null() && addr >= MIN_VALID_GUEST_PTR && is_canonical_addr(addr)
}

#[inline]
pub(crate) fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    let addr = ptr as usize;
    !ptr.is_null() && addr >= MIN_VALID_GUEST_PTR && is_canonical_addr(addr)
}

#[inline]
pub(crate) fn is_valid_slice_range<T>(ptr: *const T, count: usize) -> bool {
    if count == 0 {
        return true;
    }
    let addr = ptr as usize;
    if ptr.is_null() || addr < MIN_VALID_GUEST_PTR || !is_canonical_addr(addr) {
        return false;
    }
    let Some(byte_len) = count.checked_mul(size_of::<T>()) else {
        return false;
    };
    if byte_len > isize::MAX as usize {
        return false;
    }
    let Some(last) = addr.checked_add(byte_len.saturating_sub(1)) else {
        return false;
    };
    is_canonical_addr(last)
}

#[inline]
pub(crate) fn is_valid_mut_slice_range<T>(ptr: *mut T, count: usize) -> bool {
    is_valid_slice_range(ptr.cast_const(), count)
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
    let base = ptr as usize;
    let mut units = Vec::new();
    for i in 0..=max_units {
        let Some(addr) = i.checked_mul(2).and_then(|off| base.checked_add(off)) else {
            return Err(E_INVALIDARG);
        };
        let p = addr as *const u16;
        if !is_valid_slice_range(p, 1) {
            return Err(E_INVALIDARG);
        }
        // SAFETY: Caller provides a NUL-terminated UTF-16LE buffer within canonical bounds.
        let unit = unsafe { ptr::read_unaligned(p) };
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
            if addr >= MIN_VALID_GUEST_PTR && is_canonical_addr(addr) {
                // SAFETY: Allocated via `CoTaskMem` when written by `GetItem`.
                unsafe { mf_task_mem_free(addr as *mut c_void) };
            }
        }
        VT_VECTOR_UI1 => {
            let addr = pv.ptr_at(1);
            if addr >= MIN_VALID_GUEST_PTR && is_canonical_addr(addr) {
                // SAFETY: Allocated via `CoTaskMem` when written by `GetItem`.
                unsafe { mf_task_mem_free(addr as *mut c_void) };
            }
        }
        VT_UNKNOWN => {
            let addr = pv.ptr_at(0);
            if addr >= MIN_VALID_GUEST_PTR && is_canonical_addr(addr) {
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
    let needed = index.checked_add(1)?;
    if !is_valid_slice_range(vtbl, needed) {
        return None;
    }
    // SAFETY: `vtbl` range covers `index` slots within canonical user-space bounds.
    let slot = unsafe { *vtbl.add(index) };
    if !is_valid_guest_ptr(slot) {
        return None;
    }
    Some(slot)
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
                if !is_valid_slice_range(p, len) {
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
                    MfComPayload::DxgiSurfaceBuffer(buf)
                    | MfComPayload::DxgiBuffer(buf)
                    | MfComPayload::Buffer2D(buf) => {
                        buf.unknowns
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .clear();
                    }
                    MfComPayload::DxgiDeviceManager(mgr) => {
                        let mut g = mgr
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g.device = None;
                        g.handles.clear();
                        g.locked_by = None;
                        g.lock_depth = 0;
                        mgr.lock_cv.notify_all();
                    }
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
                    let removed = live_mf_objects()
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .remove(&addr);
                    if removed {
                        // SAFETY: All nested `ComUnknownRef` edges were cleared in Pass 1 and
                        // `addr` was still live in `live_mf_objects` until removed above.
                        let mut boxed = unsafe { Box::from_raw(addr as *mut MfComObject) };
                        boxed.magic = 0;
                        drop(boxed);
                    }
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
        saturating_inc(&self.startup_refs);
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
        saturating_inc(&self.platform_locks);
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

    /// Allocates an `IMFSourceReader` from raw container bytes with an optional
    /// `IMFDXGIDeviceManager` bound via `MF_SOURCE_READER_D3D_MANAGER`.
    ///
    /// # Safety
    /// `pp_source_reader` must be a valid writable pointer (`E_POINTER` if null).
    pub unsafe fn create_source_reader_from_bytes_with_d3d_manager(
        &self,
        bytes: Vec<u8>,
        d3d_manager: Option<Arc<MfDxgiDeviceManagerState>>,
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
        let reader = Arc::new(MfSourceReaderState::new_with_d3d_manager(
            source,
            Some(Arc::clone(&tracker)),
            d3d_manager,
        ));
        let obj = alloc_mf_com(MfComPayload::SourceReader(reader), Some(tracker));
        // SAFETY: `pp_source_reader` was verified writable above.
        unsafe { ptr::write_unaligned(pp_source_reader, obj) };
        S_OK
    }

    /// Allocates an `IMFDXGIDeviceManager` COM object tracked by this platform state.
    ///
    /// # Safety
    /// `p_reset_token` and `pp_device_manager` must be writable pointers (`E_POINTER` if null).
    pub unsafe fn create_dxgi_device_manager(
        &self,
        p_reset_token: *mut u32,
        pp_device_manager: *mut *mut MfComObject,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(p_reset_token) {
            return E_POINTER;
        }
        if unsafe { init_out_ptr(pp_device_manager) }.is_err() {
            return E_POINTER;
        }
        let mgr = Arc::new(MfDxgiDeviceManagerState::new());
        let token = mgr.reset_token();
        let tracker = self.tracker_arc();
        let obj = alloc_mf_com(MfComPayload::DxgiDeviceManager(mgr), Some(tracker));
        // SAFETY: Both output pointers were validated writable above.
        unsafe {
            ptr::write_unaligned(p_reset_token, token);
            ptr::write_unaligned(pp_device_manager, obj);
        }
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
        // SAFETY: Forwards validated pointers with no D3D manager attached.
        unsafe {
            self.create_source_reader_from_bytes_with_d3d_manager(bytes, None, pp_source_reader)
        }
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
    colorimetry: Option<crate::mfplat_h264::VideoColorimetry>,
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
            let encoded = frame.encode_as_with_colorimetry(fmt, self.colorimetry)?;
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
    colorimetry: Option<crate::mfplat_h264::VideoColorimetry>,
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
            let encoded = frame.encode_as_with_colorimetry(fmt, self.colorimetry)?;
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
    colorimetry: Option<crate::mfplat_h264::VideoColorimetry>,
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
            let encoded = frame.encode_as_with_colorimetry(fmt, self.colorimetry)?;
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
struct H264StreamState {
    decoder: crate::mfplat_h264::H264Decoder,
    colorimetry: Option<crate::mfplat_h264::VideoColorimetry>,
    pending: std::collections::VecDeque<(Vec<u8>, i64, i64, bool)>,
    pts_pool: Vec<(i64, i64, bool)>,
    flushed: bool,
}

impl H264StreamState {
    fn new(decoder: crate::mfplat_h264::H264Decoder) -> Self {
        Self {
            decoder,
            colorimetry: None,
            pending: std::collections::VecDeque::new(),
            pts_pool: Vec::new(),
            flushed: false,
        }
    }

    fn has_pending_output(&self) -> bool {
        !self.pending.is_empty() || !self.flushed
    }

    fn next_pending_timestamp(&self) -> Option<i64> {
        if let Some(front) = self.pending.front() {
            return Some(front.1);
        }
        if !self.flushed {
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

    fn push_decoded_frame(
        &mut self,
        frame: crate::mfplat_h264::DecodedVideoFrame,
        fmt: crate::mfplat_h264::H264OutputFormat,
        fallback_ts: i64,
        fallback_dur: i64,
    ) -> Result<(), i32> {
        let encoded = frame.encode_as_with_colorimetry(fmt, self.colorimetry)?;
        let (pts, dur, is_key) = self.pop_min_pts(fallback_ts, fallback_dur);
        self.pending.push_back((encoded, pts, dur, is_key));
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
    h264_decoder: Option<H264StreamState>,
    hevc: Option<Box<HevcStreamState>>,
    av1: Option<Box<Av1StreamState>>,
    vp9: Option<Box<Vp9StreamState>>,
    opus_fmt: Option<mfplat_opus::OpusOutputFormat>,
    opus_decoder: Option<mfplat_opus::OpusDecoderState>,
}

impl StreamCursor {
    fn reset_decoders(&mut self) {
        self.mp3_decoder = None;
        self.vorbis_decoder = None;
        self.aac_decoder = None;
        self.h264_decoder = None;
        self.opus_decoder = None;
        if let Some(hevc) = self.hevc.as_deref_mut() {
            hevc.reset_decoder();
        }
        if let Some(av1) = self.av1.as_deref_mut() {
            av1.reset_decoder();
        }
        if let Some(vp9) = self.vp9.as_deref_mut() {
            vp9.reset_decoder();
        }
    }

    fn buffered_front_timestamp(&self) -> Option<i64> {
        self.h264_decoder
            .as_ref()
            .and_then(|h| h.pending.front().map(|f| f.1))
            .or_else(|| {
                self.hevc
                    .as_deref()
                    .and_then(|h| h.pending.front().map(|f| f.1))
            })
            .or_else(|| {
                self.av1
                    .as_deref()
                    .and_then(Av1StreamState::next_pending_timestamp)
            })
            .or_else(|| {
                self.vp9
                    .as_deref()
                    .and_then(Vp9StreamState::next_pending_timestamp)
            })
    }

    fn next_pending_timestamp(&self) -> Option<i64> {
        self.h264_decoder
            .as_ref()
            .and_then(H264StreamState::next_pending_timestamp)
            .or_else(|| {
                self.hevc
                    .as_deref()
                    .and_then(HevcStreamState::next_pending_timestamp)
            })
            .or_else(|| {
                self.av1
                    .as_deref()
                    .and_then(Av1StreamState::next_pending_timestamp)
            })
            .or_else(|| {
                self.vp9
                    .as_deref()
                    .and_then(Vp9StreamState::next_pending_timestamp)
            })
    }
}

#[derive(Debug)]
struct SourceReaderInner {
    streams: Vec<StreamCursor>,
}

// ---- `IMFDXGIDeviceManager` & `IMFDXGIBuffer` / `IMF2DBuffer` State ----

static NEXT_DXGI_RESET_TOKEN: AtomicU32 = AtomicU32::new(1);

#[derive(Debug)]
struct DxgiDeviceManagerInner {
    device: Option<ComUnknownRef>,
    generation: u64,
    handles: std::collections::HashMap<usize, u64>,
    next_handle: usize,
    locked_by: Option<usize>,
    lock_depth: u32,
}

impl Default for DxgiDeviceManagerInner {
    fn default() -> Self {
        Self {
            device: None,
            generation: 0,
            handles: std::collections::HashMap::new(),
            next_handle: 0x444D_0001,
            locked_by: None,
            lock_depth: 0,
        }
    }
}

/// Thread-safe `IMFDXGIDeviceManager` state holding a refcounted Direct3D device
/// and generation-tagged device handles.
#[derive(Debug)]
pub struct MfDxgiDeviceManagerState {
    reset_token: u32,
    inner: Mutex<DxgiDeviceManagerInner>,
    lock_cv: std::sync::Condvar,
}

impl MfDxgiDeviceManagerState {
    /// Creates an unbound device manager with a unique non-zero reset token.
    #[must_use]
    pub fn new() -> Self {
        let mut tok = NEXT_DXGI_RESET_TOKEN.fetch_add(1, Ordering::Relaxed);
        if tok == 0 {
            tok = NEXT_DXGI_RESET_TOKEN.fetch_add(1, Ordering::Relaxed).max(1);
        }
        Self {
            reset_token: tok,
            inner: Mutex::new(DxgiDeviceManagerInner::default()),
            lock_cv: std::sync::Condvar::new(),
        }
    }

    /// Returns the reset token required by `ResetDevice`.
    #[must_use]
    pub const fn reset_token(&self) -> u32 {
        self.reset_token
    }

    /// Returns a cloned refcounted handle to the currently bound device, if any.
    fn current_device(&self) -> Option<ComUnknownRef> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .device
            .clone()
    }

    /// Binds or replaces the underlying D3D device (`ResetDevice`).
    fn reset_device(&self, device: Option<ComUnknownRef>, reset_token: u32) -> i32 {
        if reset_token != self.reset_token {
            return E_INVALIDARG;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.device = device;
        guard.generation = guard.generation.wrapping_add(1).max(1);
        guard.locked_by = None;
        guard.lock_depth = 0;
        self.lock_cv.notify_all();
        S_OK
    }

    /// Opens a generation-tagged device handle (`OpenDeviceHandle`).
    fn open_device_handle(&self) -> Result<usize, i32> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.device.is_none() {
            return Err(MF_E_DXGI_DEVICE_NOT_INITIALIZED);
        }
        let h = guard.next_handle;
        guard.next_handle = guard.next_handle.wrapping_add(1).max(0x444D_0001);
        let generation = guard.generation;
        guard.handles.insert(h, generation);
        Ok(h)
    }

    /// Closes a previously opened device handle (`CloseDeviceHandle`).
    fn close_device_handle(&self, handle: usize) -> i32 {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.handles.remove(&handle).is_none() {
            return E_HANDLE;
        }
        if guard.locked_by == Some(handle) {
            guard.locked_by = None;
            guard.lock_depth = 0;
            self.lock_cv.notify_all();
        }
        S_OK
    }

    /// Validates whether `handle` matches the current device generation (`TestDevice`).
    fn test_device(&self, handle: usize) -> i32 {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(&h_gen) = guard.handles.get(&handle) else {
            return E_HANDLE;
        };
        if guard.device.is_none() {
            return MF_E_DXGI_DEVICE_NOT_INITIALIZED;
        }
        if h_gen != guard.generation {
            return MF_E_DXGI_NEW_VIDEO_DEVICE;
        }
        S_OK
    }

    /// Acquires exclusive ownership of the bound device (`LockDevice`).
    fn lock_device(
        &self,
        handle: usize,
        riid: *const Guid,
        pp_unk_device: *mut *mut c_void,
        block: bool,
    ) -> i32 {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let acquired = loop {
            let Some(&h_gen) = guard.handles.get(&handle) else {
                return E_HANDLE;
            };
            if guard.device.is_none() {
                return MF_E_DXGI_DEVICE_NOT_INITIALIZED;
            }
            if h_gen != guard.generation {
                return MF_E_DXGI_NEW_VIDEO_DEVICE;
            }
            match guard.locked_by {
                None => {
                    guard.locked_by = Some(handle);
                    guard.lock_depth = 1;
                    break true;
                }
                Some(owner) if owner == handle => {
                    let Some(next) = guard.lock_depth.checked_add(1) else {
                        return MF_E_INVALIDREQUEST;
                    };
                    guard.lock_depth = next;
                    break true;
                }
                Some(_) if !block => return MF_E_DXGI_VIDEO_DEVICE_LOCKED,
                Some(_) => {
                    let (g, timeout) = self
                        .lock_cv
                        .wait_timeout(guard, std::time::Duration::from_secs(5))
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard = g;
                    if timeout.timed_out() && guard.locked_by.is_some_and(|o| o != handle) {
                        return HRESULT_WAIT_TIMEOUT;
                    }
                }
            }
        };
        if !acquired {
            return MF_E_DXGI_VIDEO_DEVICE_LOCKED;
        }
        let dev = guard.device.clone();
        drop(guard);
        let Some(dev) = dev else {
            let _ = self.unlock_device(handle);
            return MF_E_DXGI_DEVICE_NOT_INITIALIZED;
        };
        let hr = dev.query_interface(riid, pp_unk_device);
        if hr != S_OK {
            let _ = self.unlock_device(handle);
        }
        hr
    }

    /// Releases one lock level held by `handle` (`UnlockDevice`).
    fn unlock_device(&self, handle: usize) -> i32 {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.handles.contains_key(&handle) {
            return E_HANDLE;
        }
        if guard.locked_by != Some(handle) || guard.lock_depth == 0 {
            return E_INVALIDARG;
        }
        guard.lock_depth -= 1;
        if guard.lock_depth == 0 {
            guard.locked_by = None;
            self.lock_cv.notify_all();
        }
        S_OK
    }

    /// Queries a video service interface from the bound device (`GetVideoService`).
    fn get_video_service(
        &self,
        handle: usize,
        riid: *const Guid,
        pp_service: *mut *mut c_void,
    ) -> i32 {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(&h_gen) = guard.handles.get(&handle) else {
            return E_HANDLE;
        };
        let Some(dev) = guard.device.clone() else {
            return MF_E_DXGI_DEVICE_NOT_INITIALIZED;
        };
        if h_gen != guard.generation {
            return MF_E_DXGI_NEW_VIDEO_DEVICE;
        }
        drop(guard);
        dev.query_interface(riid, pp_service)
    }
}

impl Default for MfDxgiDeviceManagerState {
    fn default() -> Self {
        Self::new()
    }
}

/// Thread-safe `IMFDXGIBuffer` + `IMF2DBuffer` + `IMFMediaBuffer` backing a DXGI
/// surface with CPU-accessible 2D pitch readback.
#[derive(Debug)]
pub struct MfDxgiBufferState {
    resource: Option<ComUnknownRef>,
    subresource_index: u32,
    bottom_up_when_linear: bool,
    width: u32,
    height: u32,
    pitch: i32,
    backing: Arc<MfMediaBufferState>,
    unknowns: Mutex<std::collections::HashMap<GuidKey, ComUnknownRef>>,
}

impl MfDxgiBufferState {
    /// Creates a new DXGI surface buffer wrapper backed by `backing`.
    #[must_use]
    pub(crate) fn new(
        resource: Option<ComUnknownRef>,
        subresource_index: u32,
        bottom_up_when_linear: bool,
        width: u32,
        height: u32,
        pitch: i32,
        backing: Arc<MfMediaBufferState>,
    ) -> Self {
        Self {
            resource,
            subresource_index,
            bottom_up_when_linear,
            width,
            height,
            pitch,
            backing,
            unknowns: Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// Borrows the underlying `IMFMediaBuffer` backing store.
    #[must_use]
    pub fn backing(&self) -> &Arc<MfMediaBufferState> {
        &self.backing
    }

    /// Returns the subresource index passed at creation.
    #[must_use]
    pub const fn subresource_index(&self) -> u32 {
        self.subresource_index
    }

    /// Returns the configured signed row pitch (`lPitch < 0` indicates bottom-up).
    #[must_use]
    pub(crate) const fn pitch(&self) -> i32 {
        self.pitch
    }

    /// Returns `true` when linear scanlines are stored bottom-up (`lPitch < 0`).
    #[must_use]
    pub(crate) const fn is_bottom_up(&self) -> bool {
        self.bottom_up_when_linear || self.pitch < 0
    }

    /// Computes `(scanline0_ptr, signed_pitch)` for `IMF2DBuffer`.
    fn scanline0_and_pitch(&self) -> (*mut u8, i32) {
        let base = self.backing.ptr.as_ptr();
        let abs_pitch = self.pitch.unsigned_abs() as usize;
        let clamped_neg_pitch = -(abs_pitch.min(i32::MAX as usize) as i32);
        if self.is_bottom_up() && self.height > 1 && abs_pitch > 0 {
            let last_row_off = abs_pitch
                .saturating_mul((self.height - 1) as usize)
                .min(self.backing.max_len.saturating_sub(abs_pitch));
            // SAFETY: `last_row_off` is strictly clamped within the backing allocation.
            let scan0 = unsafe { base.add(last_row_off) };
            (scan0, clamped_neg_pitch)
        } else if self.pitch < 0 {
            (base, clamped_neg_pitch)
        } else {
            (base, self.pitch)
        }
    }

    /// Returns whether the 2D layout is tightly packed top-down with no row padding.
    fn is_contiguous(&self) -> bool {
        let expected = self.backing.current_length();
        let abs_pitch = self.pitch.unsigned_abs() as usize;
        if self.height == 0 || abs_pitch == 0 {
            return expected == 0;
        }
        if self.is_bottom_up() {
            return false;
        }
        let luma = abs_pitch.saturating_mul(self.height as usize);
        let yuv420 = luma.saturating_add(luma / 2);
        luma == expected || yuv420 == expected || (self.width == 0 && luma >= expected)
    }

    /// Reads the buffer into a top-down contiguous `Vec<u8>`, flipping rows when
    /// the backing buffer uses bottom-up negative pitch (`lPitch < 0`).
    pub(crate) fn read_contiguous_bytes(&self) -> Vec<u8> {
        let bytes = self.backing.read_bytes();
        let abs_pitch = self.pitch.unsigned_abs() as usize;
        let h = self.height as usize;
        if self.is_bottom_up() && h > 1 && abs_pitch > 0 {
            if let Some(total) = abs_pitch.checked_mul(h) {
                if bytes.len() >= total {
                    let mut out = vec![0u8; bytes.len()];
                    for row in 0..h {
                        let src_row = (h - 1 - row) * abs_pitch;
                        let dst_row = row * abs_pitch;
                        out[dst_row..dst_row + abs_pitch]
                            .copy_from_slice(&bytes[src_row..src_row + abs_pitch]);
                    }
                    if bytes.len() > total {
                        out[total..].copy_from_slice(&bytes[total..]);
                    }
                    return out;
                }
            }
        }
        bytes
    }

    /// Writes a top-down contiguous slice into the backing buffer, flipping rows
    /// when the backing buffer uses bottom-up negative pitch (`lPitch < 0`).
    pub(crate) fn write_contiguous_bytes(&self, src: &[u8]) -> i32 {
        if src.len() > self.backing.max_length() {
            return E_INVALIDARG;
        }
        let abs_pitch = self.pitch.unsigned_abs() as usize;
        let h = self.height as usize;
        if self.is_bottom_up() && h > 1 && abs_pitch > 0 {
            if let Some(total) = abs_pitch.checked_mul(h) {
                if src.len() >= total {
                    let mut flipped = vec![0u8; src.len()];
                    for row in 0..h {
                        let src_row = row * abs_pitch;
                        let dst_row = (h - 1 - row) * abs_pitch;
                        flipped[dst_row..dst_row + abs_pitch]
                            .copy_from_slice(&src[src_row..src_row + abs_pitch]);
                    }
                    if src.len() > total {
                        flipped[total..].copy_from_slice(&src[total..]);
                    }
                    return self.backing.write_bytes(&flipped);
                }
            }
        }
        self.backing.write_bytes(src)
    }

    /// Returns `(width, height)` metadata stored on this 2D surface buffer.
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// Thread-safe `IMFSourceReader` state supporting WAV PCM, `YUV4MPEG2` (`.y4m`),
/// and ISO BMFF (`.mp4`) containers.
#[derive(Debug)]
pub struct MfSourceReaderState {
    source: ParsedMediaSource,
    tracker: Option<Arc<MfComTracker>>,
    d3d_manager: Option<Arc<MfDxgiDeviceManagerState>>,
    inner: Mutex<SourceReaderInner>,
}

impl MfSourceReaderState {
    fn new_with_d3d_manager(
        source: ParsedMediaSource,
        tracker: Option<Arc<MfComTracker>>,
        d3d_manager: Option<Arc<MfDxgiDeviceManagerState>>,
    ) -> Self {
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
                let mp4_colorimetry = crate::mfplat_h264::extract_mp4_video_colorimetry(&mp4.data);
                mp4.streams
                    .iter()
                    .enumerate()
                    .map(|(idx, st)| {
                        let stream_color = mp4_colorimetry.get(idx).copied().flatten();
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
                                    colorimetry: stream_color,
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
                                    colorimetry: stream_color,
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
                                let vpcc_color = vpcc
                                    .as_deref()
                                    .and_then(|raw| {
                                        crate::mfplat_ebml::mfplat_vp9::parse_vpcc_config(raw).ok()
                                    })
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
                                let colorimetry = match (stream_color, vpcc_color) {
                                    (Some(c), Some(v)) => Some(c.merge_fallback(v)),
                                    (Some(c), None) => Some(c),
                                    (None, Some(v)) if v.has_metadata() => Some(v),
                                    _ => None,
                                };
                                Some(Box::new(Vp9StreamState {
                                    decoded_fmt: None,
                                    raw_vpcc: vpcc.clone(),
                                    colorimetry,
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
                            colorimetry,
                            ..
                        } if *subtype == MF_VIDEO_FORMAT_AV01 => Some(Box::new(Av1StreamState {
                            decoded_fmt: None,
                            raw_av1c: if codec_private.is_empty() {
                                None
                            } else {
                                Some(codec_private.clone())
                            },
                            colorimetry: *colorimetry,
                            decoder: None,
                            pending: std::collections::VecDeque::new(),
                        })),
                        _ => None,
                    },
                    vp9: match st {
                        crate::mfplat_ebml::EbmlStreamInfo::Video {
                            subtype,
                            codec_private,
                            colorimetry,
                            ..
                        } if *subtype == MF_VIDEO_FORMAT_VP90 => {
                            let vpcc_color = if codec_private.is_empty() {
                                None
                            } else {
                                crate::mfplat_ebml::mfplat_vp9::parse_vpcc_config(codec_private)
                                    .ok()
                                    .map(|cfg| crate::mfplat_h264::VideoColorimetry {
                                        primaries: cfg.color_primaries,
                                        transfer: cfg.transfer_characteristics,
                                        matrix: cfg.matrix_coefficients,
                                        full_range: cfg.full_range,
                                        range_specified: true,
                                        max_cll: 0,
                                        max_fall: 0,
                                        mastering: None,
                                    })
                            };
                            let merged = match (*colorimetry, vpcc_color) {
                                (Some(c), Some(v)) => Some(c.merge_fallback(v)),
                                (Some(c), None) => Some(c),
                                (None, Some(v)) if v.has_metadata() => Some(v),
                                _ => None,
                            };
                            Some(Box::new(Vp9StreamState {
                                decoded_fmt: None,
                                raw_vpcc: if codec_private.is_empty() {
                                    None
                                } else {
                                    Some(codec_private.clone())
                                },
                                colorimetry: merged,
                                decoder: None,
                                pending: std::collections::VecDeque::new(),
                            }))
                        }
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
            d3d_manager,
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
                    (
                        h.decoded_fmt,
                        h.native_subtype,
                        h.raw_hvcc.clone(),
                        h.colorimetry,
                    )
                } else {
                    (
                        None,
                        MF_VIDEO_FORMAT_HEVC,
                        h.raw_hvcc.clone(),
                        h.colorimetry,
                    )
                }
            });
            let av1_info = guard.streams[stream_idx].av1.as_ref().map(|a| {
                if use_current {
                    (a.decoded_fmt, a.raw_av1c.clone(), a.colorimetry)
                } else {
                    (None, a.raw_av1c.clone(), a.colorimetry)
                }
            });
            let vp9_info = guard.streams[stream_idx].vp9.as_ref().map(|v| {
                if use_current {
                    (v.decoded_fmt, v.raw_vpcc.clone(), v.colorimetry)
                } else {
                    (None, v.raw_vpcc.clone(), v.colorimetry)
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
            ParsedMediaSource::Y4m(y4m) => {
                let hr = y4m.populate_media_type(&store);
                if hr == S_OK && use_current {
                    if let Some(fmt) = current_h264_fmt {
                        if fmt != crate::mfplat_h264::H264OutputFormat::I420 {
                            let _ = store.set_guid(MF_MT_SUBTYPE, fmt.subtype_guid());
                            let stride = fmt.default_stride(y4m.width);
                            let _ = store.set_u32(MF_MT_DEFAULT_STRIDE, stride);
                            if let Some(sz) = fmt.frame_byte_size(y4m.width, y4m.height) {
                                let _ = store.set_u32(MF_MT_SAMPLE_SIZE, sz as u32);
                            }
                        }
                    }
                }
                hr
            }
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
                        let mut hr = crate::mfplat_h264::populate_h264_output_media_type(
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
                        );
                        if hr == S_OK {
                            if let Some(c) =
                                crate::mfplat_h264::extract_mp4_video_colorimetry(&mp4.data)
                                    .get(stream_idx)
                                    .copied()
                                    .flatten()
                            {
                                let out_c = if matches!(
                                    fmt,
                                    crate::mfplat_h264::H264OutputFormat::Rgb32
                                        | crate::mfplat_h264::H264OutputFormat::Argb32
                                ) && (c.is_hdr()
                                    || c.is_bt2020_matrix()
                                    || c.is_bt2020_primaries())
                                {
                                    crate::mfplat_h264::VideoColorimetry::sdr_bt709_full_range()
                                } else {
                                    c
                                };
                                hr = out_c.populate_media_type(&store);
                            }
                        }
                        hr
                    }
                    crate::mfplat_demux::DemuxStreamInfo::Video {
                        subtype,
                        width,
                        height,
                        fps_num,
                        fps_den,
                        ..
                    } if subtype == MF_VIDEO_FORMAT_HEVC => {
                        let (decoded_fmt, native_sub, raw_hvcc, colorimetry) =
                            hevc_media_info.unwrap_or((None, MF_VIDEO_FORMAT_HEVC, None, None));
                        if let Some(fmt) = decoded_fmt {
                            let mut hr = crate::mfplat_h264::populate_h264_output_media_type(
                                &store, width, height, fps_num, fps_den, fmt, None,
                            );
                            if hr == S_OK {
                                if let Some(c) = colorimetry {
                                    let out_c = if matches!(
                                        fmt,
                                        crate::mfplat_h264::H264OutputFormat::Rgb32
                                            | crate::mfplat_h264::H264OutputFormat::Argb32
                                    ) && (c.is_hdr()
                                        || c.is_bt2020_matrix()
                                        || c.is_bt2020_primaries())
                                    {
                                        crate::mfplat_h264::VideoColorimetry::sdr_bt709_full_range()
                                    } else {
                                        c
                                    };
                                    hr = out_c.populate_media_type(&store);
                                }
                            }
                            hr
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
                            if hr == S_OK {
                                if let Some(c) = colorimetry {
                                    hr = c.populate_media_type(&store);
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
                        let (decoded_fmt, raw_av1c, colorimetry) =
                            av1_media_info.unwrap_or((None, None, None));
                        if let Some(fmt) = decoded_fmt {
                            let mut hr = crate::mfplat_h264::populate_h264_output_media_type(
                                &store, width, height, fps_num, fps_den, fmt, None,
                            );
                            if hr == S_OK {
                                if let Some(c) = colorimetry {
                                    let out_c = if matches!(
                                        fmt,
                                        crate::mfplat_h264::H264OutputFormat::Rgb32
                                            | crate::mfplat_h264::H264OutputFormat::Argb32
                                    ) && (c.is_hdr()
                                        || c.is_bt2020_matrix()
                                        || c.is_bt2020_primaries())
                                    {
                                        crate::mfplat_h264::VideoColorimetry::sdr_bt709_full_range()
                                    } else {
                                        c
                                    };
                                    hr = out_c.populate_media_type(&store);
                                }
                            }
                            hr
                        } else {
                            let mut hr = st.populate_media_type(&store);
                            if hr == S_OK {
                                if let Some(blob) = raw_av1c.as_deref() {
                                    if !blob.is_empty() {
                                        hr = store.set_blob(MF_MT_USER_DATA, blob);
                                    }
                                }
                            }
                            if hr == S_OK {
                                if let Some(c) = colorimetry {
                                    hr = c.populate_media_type(&store);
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
                        let (decoded_fmt, raw_vpcc, colorimetry) =
                            vp9_media_info.unwrap_or((None, None, None));
                        if let Some(fmt) = decoded_fmt {
                            let mut hr = crate::mfplat_h264::populate_h264_output_media_type(
                                &store, width, height, fps_num, fps_den, fmt, None,
                            );
                            if hr == S_OK {
                                if let Some(c) = colorimetry {
                                    let out_c = if matches!(
                                        fmt,
                                        crate::mfplat_h264::H264OutputFormat::Rgb32
                                            | crate::mfplat_h264::H264OutputFormat::Argb32
                                    ) && (c.is_hdr()
                                        || c.is_bt2020_matrix()
                                        || c.is_bt2020_primaries())
                                    {
                                        crate::mfplat_h264::VideoColorimetry::sdr_bt709_full_range()
                                    } else {
                                        c
                                    };
                                    hr = out_c.populate_media_type(&store);
                                }
                            }
                            hr
                        } else {
                            let mut hr = st.populate_media_type(&store);
                            if hr == S_OK {
                                if let Some(blob) = raw_vpcc.as_deref() {
                                    if !blob.is_empty() {
                                        hr = store.set_blob(MF_MT_USER_DATA, blob);
                                    }
                                }
                            }
                            if hr == S_OK {
                                if let Some(c) = colorimetry {
                                    hr = c.populate_media_type(&store);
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
                        let (decoded_fmt, raw_av1c, colorimetry) =
                            av1_media_info.unwrap_or((None, None, None));
                        if let Some(fmt) = decoded_fmt {
                            let mut hr = crate::mfplat_h264::populate_h264_output_media_type(
                                &store, *width, *height, *fps_num, *fps_den, fmt, None,
                            );
                            if hr == S_OK {
                                if let Some(c) = colorimetry {
                                    let out_c = if matches!(
                                        fmt,
                                        crate::mfplat_h264::H264OutputFormat::Rgb32
                                            | crate::mfplat_h264::H264OutputFormat::Argb32
                                    ) && (c.is_hdr()
                                        || c.is_bt2020_matrix()
                                        || c.is_bt2020_primaries())
                                    {
                                        crate::mfplat_h264::VideoColorimetry::sdr_bt709_full_range()
                                    } else {
                                        c
                                    };
                                    hr = out_c.populate_media_type(&store);
                                }
                            }
                            hr
                        } else {
                            let mut hr = st.populate_media_type(&store);
                            if hr == S_OK {
                                if let Some(blob) = raw_av1c.as_deref() {
                                    if !blob.is_empty() {
                                        hr = store.set_blob(MF_MT_USER_DATA, blob);
                                    }
                                }
                            }
                            if hr == S_OK {
                                if let Some(c) = colorimetry {
                                    hr = c.populate_media_type(&store);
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
                        let (decoded_fmt, raw_vpcc, colorimetry) =
                            vp9_media_info.unwrap_or((None, None, None));
                        if let Some(fmt) = decoded_fmt {
                            let mut hr = crate::mfplat_h264::populate_h264_output_media_type(
                                &store, *width, *height, *fps_num, *fps_den, fmt, None,
                            );
                            if hr == S_OK {
                                if let Some(c) = colorimetry {
                                    let out_c = if matches!(
                                        fmt,
                                        crate::mfplat_h264::H264OutputFormat::Rgb32
                                            | crate::mfplat_h264::H264OutputFormat::Argb32
                                    ) && (c.is_hdr()
                                        || c.is_bt2020_matrix()
                                        || c.is_bt2020_primaries())
                                    {
                                        crate::mfplat_h264::VideoColorimetry::sdr_bt709_full_range()
                                    } else {
                                        c
                                    };
                                    hr = out_c.populate_media_type(&store);
                                }
                            }
                            hr
                        } else {
                            let mut hr = st.populate_media_type(&store);
                            if hr == S_OK {
                                if let Some(blob) = raw_vpcc.as_deref() {
                                    if !blob.is_empty() {
                                        hr = store.set_blob(MF_MT_USER_DATA, blob);
                                    }
                                }
                            }
                            if hr == S_OK {
                                if let Some(c) = colorimetry {
                                    hr = c.populate_media_type(&store);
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
                let mut selected_fmt = crate::mfplat_h264::H264OutputFormat::I420;
                if let Ok(subtype) = store.get_guid(MF_MT_SUBTYPE) {
                    match crate::mfplat_h264::H264OutputFormat::from_subtype(subtype) {
                        Some(
                            fmt @ (crate::mfplat_h264::H264OutputFormat::I420
                            | crate::mfplat_h264::H264OutputFormat::Nv12
                            | crate::mfplat_h264::H264OutputFormat::Rgb32
                            | crate::mfplat_h264::H264OutputFormat::Argb32),
                        ) => {
                            selected_fmt = fmt;
                        }
                        _ => return MF_E_TOPO_CODEC_NOT_FOUND,
                    }
                }
                if let Ok(sz) = store.get_u64(MF_MT_FRAME_SIZE) {
                    let expected = (u64::from(y4m.width) << 32) | u64::from(y4m.height);
                    if sz != expected {
                        return MF_E_INVALIDMEDIATYPE;
                    }
                }
                self.inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .streams[stream_idx]
                    .h264_fmt = Some(selected_fmt);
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
        let pos_100ns = pos_100ns.max(0);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &self.source {
            ParsedMediaSource::Wav(wav) => {
                let target_frame = ((pos_100ns as u128 * u128::from(wav.sample_rate))
                    / 10_000_000u128)
                    .min(wav.total_frames as u128) as usize;
                guard.streams[0].cursor = target_frame;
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
                    guard.streams[idx].reset_decoders();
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
                    guard.streams[idx].reset_decoders();
                }
            }
            ParsedMediaSource::Flac(flac) => {
                guard.streams[0].cursor = flac.seek_frame(pos_100ns);
            }
            ParsedMediaSource::Ogg(ogg) => {
                for (idx, stream) in ogg.streams.iter().enumerate() {
                    guard.streams[idx].cursor = stream.seek_cursor(pos_100ns);
                    guard.streams[idx].reset_decoders();
                }
            }
            ParsedMediaSource::Avi(avi) => {
                for (idx, stream) in avi.streams.iter().enumerate() {
                    guard.streams[idx].cursor = stream.seek_cursor(pos_100ns);
                }
            }
            ParsedMediaSource::Mp3(mp3) => {
                guard.streams[0].cursor = mp3.seek_frame(pos_100ns);
                guard.streams[0].reset_decoders();
            }
            ParsedMediaSource::AdtsAac(aac) => {
                guard.streams[0].cursor = aac.seek_frame(pos_100ns);
                guard.streams[0].reset_decoders();
            }
            ParsedMediaSource::AnnexBH264(h264) => {
                guard.streams[0].cursor = h264.seek_frame(pos_100ns);
                guard.streams[0].reset_decoders();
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
    DxgiSurfaceBuffer(Arc<MfDxgiBufferState>),
    DxgiBuffer(Arc<MfDxgiBufferState>),
    Buffer2D(Arc<MfDxgiBufferState>),
    DxgiDeviceManager(Arc<MfDxgiDeviceManagerState>),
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
            | MfComPayload::DxgiSurfaceBuffer(_)
            | MfComPayload::DxgiBuffer(_)
            | MfComPayload::Buffer2D(_)
            | MfComPayload::DxgiDeviceManager(_)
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

    /// Borrows the underlying [`MfMediaBufferState`] for `IMFMediaBuffer` or DXGI surface buffer.
    #[must_use]
    pub fn as_media_buffer(&self) -> Option<&Arc<MfMediaBufferState>> {
        match &self.payload {
            MfComPayload::MediaBuffer(b) => Some(b),
            MfComPayload::DxgiSurfaceBuffer(b)
            | MfComPayload::DxgiBuffer(b)
            | MfComPayload::Buffer2D(b) => Some(b.backing()),
            _ => None,
        }
    }

    /// Borrows the underlying [`MfDxgiBufferState`] for `IMFDXGIBuffer` / `IMF2DBuffer`.
    #[must_use]
    pub fn as_dxgi_buffer(&self) -> Option<&Arc<MfDxgiBufferState>> {
        match &self.payload {
            MfComPayload::DxgiSurfaceBuffer(b)
            | MfComPayload::DxgiBuffer(b)
            | MfComPayload::Buffer2D(b) => Some(b),
            _ => None,
        }
    }

    /// Borrows the underlying [`MfDxgiDeviceManagerState`] for `IMFDXGIDeviceManager`.
    #[must_use]
    pub fn as_dxgi_device_manager(&self) -> Option<&Arc<MfDxgiDeviceManagerState>> {
        match &self.payload {
            MfComPayload::DxgiDeviceManager(m) => Some(m),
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

fn live_mf_objects() -> &'static Mutex<std::collections::HashSet<usize>> {
    static LIVE: OnceLock<Mutex<std::collections::HashSet<usize>>> = OnceLock::new();
    LIVE.get_or_init(|| Mutex::new(std::collections::HashSet::new()))
}

fn saturating_inc(counter: &AtomicU32) -> u32 {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        if cur == u32::MAX {
            return u32::MAX;
        }
        let next = cur + 1;
        match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return next,
            Err(observed) => cur = observed,
        }
    }
}

fn add_ref_saturating(rc: &AtomicU32) -> u32 {
    let mut cur = rc.load(Ordering::Relaxed);
    loop {
        if cur == 0 {
            return 0;
        }
        if cur == u32::MAX {
            return u32::MAX;
        }
        let next = cur + 1;
        match rc.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(observed) => cur = observed,
        }
    }
}

impl Drop for MfComObject {
    fn drop(&mut self) {
        self.magic = 0;
        let addr = self as *const Self as usize;
        live_mf_objects()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&addr);
        if let Some(reg) = self.tracker.take() {
            reg.remove(addr);
        }
    }
}

fn vtable_for_payload(payload: &MfComPayload) -> *const *const c_void {
    match payload {
        MfComPayload::Attributes(_) => VTBL_IMF_ATTRIBUTES.0.as_ptr(),
        MfComPayload::MediaType(_) => VTBL_IMF_MEDIA_TYPE.0.as_ptr(),
        MfComPayload::MediaBuffer(_) | MfComPayload::DxgiSurfaceBuffer(_) => {
            VTBL_IMF_MEDIA_BUFFER.0.as_ptr()
        }
        MfComPayload::DxgiBuffer(_) => VTBL_IMF_DXGI_BUFFER.0.as_ptr(),
        MfComPayload::Buffer2D(_) => VTBL_IMF_2D_BUFFER.0.as_ptr(),
        MfComPayload::DxgiDeviceManager(_) => VTBL_IMF_DXGI_DEVICE_MANAGER.0.as_ptr(),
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
    live_mf_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(ptr as usize);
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
    let is_live = live_mf_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&(ptr as usize));
    if !is_live {
        return None;
    }
    // SAFETY: Caller verified non-null, aligned, live `MfComObject` address.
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
        MfComPayload::DxgiSurfaceBuffer(_)
        | MfComPayload::DxgiBuffer(_)
        | MfComPayload::Buffer2D(_) => {
            *iid == IID_IMF_MEDIA_BUFFER || *iid == IID_IMF_DXGI_BUFFER || *iid == IID_IMF_2D_BUFFER
        }
        MfComPayload::DxgiDeviceManager(_) => *iid == IID_IMF_DXGI_DEVICE_MANAGER,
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
    if let Some(dxgi_buf) = obj.as_dxgi_buffer() {
        let target_payload = if iid == IID_IMF_DXGI_BUFFER
            && !matches!(obj.payload, MfComPayload::DxgiBuffer(_))
        {
            Some(MfComPayload::DxgiBuffer(Arc::clone(dxgi_buf)))
        } else if iid == IID_IMF_2D_BUFFER && !matches!(obj.payload, MfComPayload::Buffer2D(_)) {
            Some(MfComPayload::Buffer2D(Arc::clone(dxgi_buf)))
        } else if iid == IID_IMF_MEDIA_BUFFER
            && !matches!(obj.payload, MfComPayload::DxgiSurfaceBuffer(_))
        {
            Some(MfComPayload::DxgiSurfaceBuffer(Arc::clone(dxgi_buf)))
        } else {
            None
        };
        if let Some(payload) = target_payload {
            let view = alloc_mf_com(payload, obj.tracker.clone());
            // SAFETY: `ppv` was validated writable by `init_out_ptr`.
            unsafe { ptr::write_unaligned(ppv, view.cast()) };
            return S_OK;
        }
    }
    if supports_mf_iid(&obj.payload, &iid) {
        add_ref_saturating(&obj.ref_count);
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
    add_ref_saturating(&obj.ref_count)
}

pub(crate) unsafe fn mf_release_impl(this: *mut MfComObject) -> u32 {
    let next = {
        let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
            return 0;
        };
        let mut cur = obj.ref_count.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return 0;
            }
            let next = cur - 1;
            match obj.ref_count.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break next,
                Err(observed) => cur = observed,
            }
        }
    };
    if next == 0 {
        let removed = live_mf_objects()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(this as usize));
        if removed {
            // SAFETY: Refcount hit zero and this thread won removal from `live_mf_objects`.
            let mut boxed = unsafe { Box::from_raw(this) };
            boxed.magic = 0;
            drop(boxed);
        }
    }
    next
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
    if !is_valid_mut_slice_range(pwsz_value, char_len + 1) {
        return E_POINTER;
    }
    if !units.is_empty() {
        // SAFETY: `cch_buf_size >= char_len + 1` ensures writable buffer capacity; byte copy avoids u16 alignment UB.
        unsafe {
            ptr::copy_nonoverlapping(
                units.as_ptr().cast::<u8>(),
                pwsz_value.cast::<u8>(),
                char_len * 2,
            );
        }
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
        if !is_valid_mut_slice_range(p_buf, bytes.len()) {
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
    if !is_valid_slice_range(p_buf, len) {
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
    } else if !is_valid_slice_range(ptr_data, cur_len as usize) {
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
        if !is_valid_mut_slice_range(ptr_data, data.len()) {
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
    if guard.closed {
        return MF_E_INVALIDREQUEST;
    }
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
    if cb > 0 && !is_valid_mut_slice_range(pb, cb as usize) {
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
    if cb > 0 && !is_valid_slice_range(pb, cb as usize) {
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
        let mut best_pending: Option<(usize, i64)> = None;
        for (idx, st) in guard.streams.iter().enumerate() {
            if !st.selected {
                continue;
            }
            if first_selected.is_none() {
                first_selected = Some(idx);
            }
            if let Some(pts) = st.next_pending_timestamp() {
                if best_pending.map_or(true, |(_, best_ts)| pts < best_ts) {
                    best_pending = Some((idx, pts));
                }
            }
            let cand_ts = match (
                st.buffered_front_timestamp(),
                sr.next_sample_timestamp(idx, st.cursor),
            ) {
                (Some(p), Some(s)) => Some(p.min(s)),
                (Some(p), None) => Some(p),
                (None, Some(s)) => Some(s),
                (None, None) => st.next_pending_timestamp(),
            };
            if let Some(ts) = cand_ts {
                if best.map_or(true, |(_, best_ts)| ts < best_ts) {
                    best = Some((idx, ts));
                }
            }
        }
        let Some(first_sel) = first_selected else {
            return MF_E_INVALIDREQUEST;
        };
        if (dw_control_flags & MF_SOURCE_READER_CONTROLF_DRAIN) != 0 {
            best_pending.map_or(first_sel, |(idx, _)| idx)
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
    let h264_has_pending = guard.streams[stream_idx]
        .h264_fmt
        .is_some_and(|f| f != crate::mfplat_h264::H264OutputFormat::NativeH264)
        && guard.streams[stream_idx]
            .h264_decoder
            .as_ref()
            .is_some_and(H264StreamState::has_pending_output);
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
    let is_eos = if h264_has_pending || hevc_has_pending || av1_has_pending || vp9_has_pending {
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
            let raw = &y4m.data[offset..offset + y4m.frame_bytes];
            let out_fmt = guard.streams[stream_idx].h264_fmt;
            let payload = match out_fmt {
                Some(
                    fmt @ (crate::mfplat_h264::H264OutputFormat::Nv12
                    | crate::mfplat_h264::H264OutputFormat::Rgb32
                    | crate::mfplat_h264::H264OutputFormat::Argb32),
                ) => {
                    let y_len = (y4m.width as usize).saturating_mul(y4m.height as usize);
                    let uv_len =
                        ((y4m.width as usize) / 2).saturating_mul((y4m.height as usize) / 2);
                    if raw.len() >= y_len + uv_len * 2 {
                        let frame = crate::mfplat_h264::DecodedVideoFrame {
                            width: y4m.width,
                            height: y4m.height,
                            y: raw[..y_len].to_vec(),
                            u: raw[y_len..y_len + uv_len].to_vec(),
                            v: raw[y_len + uv_len..y_len + uv_len * 2].to_vec(),
                            full_range: false,
                            matrix_coefficients: 6,
                            bit_depth: 8,
                            y16: None,
                            u16: None,
                            v16: None,
                        };
                        let bytes = match fmt {
                            crate::mfplat_h264::H264OutputFormat::Nv12 => frame.to_nv12(),
                            _ => frame.to_bgra32(),
                        };
                        std::borrow::Cow::Owned(bytes)
                    } else {
                        std::borrow::Cow::Borrowed(raw)
                    }
                }
                _ => std::borrow::Cow::Borrowed(raw),
            };
            (payload, ts, dur, Some(true), cursor + 1)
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
                    if !pp_sample.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pp_sample, ptr::null_mut()) };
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
            } else if let Some((h264_fmt, h264_cfg)) = match stream {
                crate::mfplat_demux::DemuxStreamInfo::Video { subtype, .. }
                    if *subtype == MF_VIDEO_FORMAT_H264 =>
                {
                    guard.streams[stream_idx]
                        .h264_fmt
                        .filter(|f| *f != crate::mfplat_h264::H264OutputFormat::NativeH264)
                        .map(|f| (f, guard.streams[stream_idx].h264_config.clone()))
                }
                _ => None,
            } {
                let avcc = match h264_cfg {
                    Some(Ok(cfg)) => cfg,
                    Some(Err(hr)) => return hr,
                    None => return MF_E_TOPO_CODEC_NOT_FOUND,
                };
                let samples = stream.samples();
                let mut cur = cursor;
                let popped = {
                    let h264_slot = &mut guard.streams[stream_idx].h264_decoder;
                    loop {
                        if let Some(st) = h264_slot.as_mut() {
                            if let Some(ready) = st.pending.pop_front() {
                                break Some(ready);
                            }
                        }
                        if cur < samples.len() && !is_drain {
                            let s = samples[cur];
                            let pts_100ns =
                                stream.sample_pts_100ns(cur).unwrap_or(s.timestamp_100ns);
                            if h264_slot.is_none() {
                                let dec =
                                    match crate::mfplat_h264::H264Decoder::new_from_avcc(&avcc) {
                                        Ok(d) => d,
                                        Err(hr) => return hr,
                                    };
                                let mut state = H264StreamState::new(dec);
                                state.colorimetry =
                                    crate::mfplat_h264::extract_mp4_video_colorimetry(&mp4.data)
                                        .get(stream_idx)
                                        .copied()
                                        .flatten();
                                *h264_slot = Some(state);
                            }
                            let st = h264_slot.as_mut().expect("initialized above");
                            st.pts_pool
                                .push((pts_100ns, s.duration_100ns, s.is_keyframe));
                            let frame = match st.decoder.decode_avcc_au(
                                &mp4.data[s.offset..s.offset + s.size],
                                avcc.nal_length_size,
                            ) {
                                Ok(f) => f,
                                Err(hr) => return hr,
                            };
                            cur += 1;
                            if let Some(frame) = frame {
                                if let Err(hr) = st.push_decoded_frame(
                                    frame,
                                    h264_fmt,
                                    pts_100ns,
                                    s.duration_100ns,
                                ) {
                                    return hr;
                                }
                            }
                        } else if let Some(st) = h264_slot.as_mut() {
                            if !st.flushed {
                                st.flushed = true;
                                for frame in st.decoder.drain_output() {
                                    if let Err(hr) = st.push_decoded_frame(frame, h264_fmt, 0, 0) {
                                        return hr;
                                    }
                                }
                            } else {
                                break None;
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
                    Some(_h264_fmt),
                ) = (stream, guard.streams[stream_idx].h264_fmt)
                {
                    let ts = if *subtype == MF_VIDEO_FORMAT_H264 {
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
                        Ok((bytes, ts, dur, next_cur)) => {
                            // Mid-stream Opus seeks reset the decoder, which can re-trigger
                            // pre-skip trimming and zero out `ts`; restore the packet timestamp.
                            let fixed_ts = if ts == 0 && cursor > 0 {
                                samples
                                    .get(next_cur.saturating_sub(1))
                                    .map_or(ts, |s| s.timestamp_100ns)
                            } else {
                                ts
                            };
                            (
                                std::borrow::Cow::Owned(bytes),
                                fixed_ts,
                                dur,
                                Some(true),
                                next_cur,
                            )
                        }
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
                    if !pp_sample.is_null() {
                        // SAFETY: Validated writable above.
                        unsafe { ptr::write_unaligned(pp_sample, ptr::null_mut()) };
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
                        Ok((bytes, ts, dur, next_cur)) => {
                            // Mid-stream Opus seeks reset the decoder, which can re-trigger
                            // pre-skip trimming and zero out `ts`; restore the packet timestamp.
                            let fixed_ts = if ts == 0 && cursor > 0 {
                                samples
                                    .get(next_cur.saturating_sub(1))
                                    .map_or(ts, |s| s.timestamp_100ns)
                            } else {
                                ts
                            };
                            (
                                std::borrow::Cow::Owned(bytes),
                                fixed_ts,
                                dur,
                                Some(true),
                                next_cur,
                            )
                        }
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
            if out_fmt == crate::mfplat_h264::H264OutputFormat::NativeH264 {
                let au_meta = h264.access_units[cursor];
                let slice = &h264.data[au_meta.offset..au_meta.offset + au_meta.size];
                (
                    std::borrow::Cow::Borrowed(slice),
                    au_meta.timestamp_100ns,
                    au_meta.duration_100ns,
                    Some(au_meta.is_keyframe),
                    cursor + 1,
                )
            } else {
                let mut cur = cursor;
                let popped = {
                    let h264_slot = &mut guard.streams[stream_idx].h264_decoder;
                    loop {
                        if let Some(st) = h264_slot.as_mut() {
                            if let Some(ready) = st.pending.pop_front() {
                                break Some(ready);
                            }
                        }
                        if cur < h264.access_units.len() && !is_drain {
                            let au_meta = h264.access_units[cur];
                            let slice = &h264.data[au_meta.offset..au_meta.offset + au_meta.size];
                            let st = h264_slot.get_or_insert_with(|| {
                                H264StreamState::new(crate::mfplat_h264::H264Decoder::new())
                            });
                            st.pts_pool.push((
                                au_meta.timestamp_100ns,
                                au_meta.duration_100ns,
                                au_meta.is_keyframe,
                            ));
                            let frame = match st.decoder.decode_annex_b_au(slice) {
                                Ok(f) => f,
                                Err(hr) => return hr,
                            };
                            cur += 1;
                            if let Some(frame) = frame {
                                if let Err(hr) = st.push_decoded_frame(
                                    frame,
                                    out_fmt,
                                    au_meta.timestamp_100ns,
                                    au_meta.duration_100ns,
                                ) {
                                    return hr;
                                }
                            }
                        } else if let Some(st) = h264_slot.as_mut() {
                            if !st.flushed {
                                st.flushed = true;
                                for frame in st.decoder.drain_output() {
                                    if let Err(hr) = st.push_decoded_frame(frame, out_fmt, 0, 0) {
                                        return hr;
                                    }
                                }
                            } else {
                                break None;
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
        let buf_obj = if let Some(mgr) = sr.d3d_manager.as_ref() {
            let st = &guard.streams[stream_idx];
            let video_layout: Option<(u32, u32, i32)> = match &sr.source {
                ParsedMediaSource::Y4m(y4m) => {
                    let pitch = st
                        .h264_fmt
                        .map_or(y4m.width as i32, |f| f.default_stride(y4m.width) as i32)
                        .max(1);
                    Some((y4m.width, y4m.height, pitch))
                }
                ParsedMediaSource::Mp4(mp4) => {
                    let s = &mp4.streams[stream_idx];
                    if s.is_video() {
                        let (w, h) = match s {
                            crate::mfplat_demux::DemuxStreamInfo::Video {
                                width, height, ..
                            } => (*width, *height),
                            _ => (0, 0),
                        };
                        let fmt = st
                            .h264_fmt
                            .or_else(|| st.hevc.as_deref().and_then(|x| x.decoded_fmt))
                            .or_else(|| st.av1.as_deref().and_then(|x| x.decoded_fmt))
                            .or_else(|| st.vp9.as_deref().and_then(|x| x.decoded_fmt));
                        let pitch = fmt
                            .map_or(slice.len() as i32, |f| f.default_stride(w) as i32)
                            .max(1);
                        Some((w, h, pitch))
                    } else {
                        None
                    }
                }
                ParsedMediaSource::Ebml(ebml) => {
                    let s = &ebml.streams[stream_idx];
                    if s.is_video() {
                        let (w, h) = match s {
                            crate::mfplat_ebml::EbmlStreamInfo::Video { width, height, .. } => {
                                (*width, *height)
                            }
                            _ => (0, 0),
                        };
                        let fmt = st
                            .h264_fmt
                            .or_else(|| st.hevc.as_deref().and_then(|x| x.decoded_fmt))
                            .or_else(|| st.av1.as_deref().and_then(|x| x.decoded_fmt))
                            .or_else(|| st.vp9.as_deref().and_then(|x| x.decoded_fmt));
                        let pitch = fmt
                            .map_or(slice.len() as i32, |f| f.default_stride(w) as i32)
                            .max(1);
                        Some((w, h, pitch))
                    } else {
                        None
                    }
                }
                ParsedMediaSource::Avi(avi) => match &avi.streams[stream_idx] {
                    crate::mfplat_avi::AviStreamInfo::Video { width, height, .. } => {
                        Some((*width, *height, slice.len().max(1) as i32))
                    }
                    _ => None,
                },
                ParsedMediaSource::AnnexBH264(h264) => {
                    let pitch = st
                        .h264_fmt
                        .map_or(slice.len() as i32, |f| f.default_stride(h264.width) as i32)
                        .max(1);
                    Some((h264.width, h264.height, pitch))
                }
                _ => None,
            };
            if let Some((w, h, pitch)) = video_layout {
                let dxgi_buf = Arc::new(MfDxgiBufferState::new(
                    mgr.current_device(),
                    0,
                    false,
                    w,
                    h,
                    pitch,
                    Arc::new(buf_state),
                ));
                alloc_mf_com(
                    MfComPayload::DxgiSurfaceBuffer(dxgi_buf),
                    sr.tracker.clone(),
                )
            } else {
                alloc_mf_com(
                    MfComPayload::MediaBuffer(Arc::new(buf_state)),
                    sr.tracker.clone(),
                )
            }
        } else {
            alloc_mf_com(
                MfComPayload::MediaBuffer(Arc::new(buf_state)),
                sr.tracker.clone(),
            )
        };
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
            st.reset_decoders();
        }
        return S_OK;
    }
    let Ok(idx) = sr.resolve_stream_index(dw_stream_index) else {
        return MF_E_INVALIDSTREAMNUMBER;
    };
    guard.streams[idx].reset_decoders();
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
    let duration_100ns = if dw_stream_index == MF_SOURCE_READER_ALL_STREAMS
        || dw_stream_index == MF_SOURCE_READER_MEDIASOURCE
    {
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

// ---- `IMFDXGIDeviceManager`, `IMFDXGIBuffer`, `IMF2DBuffer` COM Methods ----

unsafe fn dxgi_mgr_of<'a>(
    this: *mut MfComObject,
) -> Result<&'a Arc<MfDxgiDeviceManagerState>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    obj.as_dxgi_device_manager().ok_or(E_NOINTERFACE)
}

unsafe fn dxgi_buf_of<'a>(this: *mut MfComObject) -> Result<&'a Arc<MfDxgiBufferState>, i32> {
    let Some(obj) = (unsafe { valid_mf_obj(this) }) else {
        return Err(E_INVALIDARG);
    };
    obj.as_dxgi_buffer().ok_or(E_NOINTERFACE)
}

unsafe fn mf_dxgimgr_close_handle_impl(this: *mut MfComObject, h_device: *mut c_void) -> i32 {
    let Ok(mgr) = (unsafe { dxgi_mgr_of(this) }) else {
        return E_INVALIDARG;
    };
    mgr.close_device_handle(h_device as usize)
}

unsafe fn mf_dxgimgr_get_video_service_impl(
    this: *mut MfComObject,
    h_device: *mut c_void,
    riid: *const Guid,
    pp_service: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_service) }.is_err() {
        return E_POINTER;
    }
    let Ok(mgr) = (unsafe { dxgi_mgr_of(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_ptr(riid) {
        return E_INVALIDARG;
    }
    mgr.get_video_service(h_device as usize, riid, pp_service)
}

unsafe fn mf_dxgimgr_lock_device_impl(
    this: *mut MfComObject,
    h_device: *mut c_void,
    riid: *const Guid,
    pp_unk_device: *mut *mut c_void,
    f_block: i32,
) -> i32 {
    if unsafe { init_out_ptr(pp_unk_device) }.is_err() {
        return E_POINTER;
    }
    let Ok(mgr) = (unsafe { dxgi_mgr_of(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_ptr(riid) {
        return E_INVALIDARG;
    }
    mgr.lock_device(h_device as usize, riid, pp_unk_device, f_block != 0)
}

unsafe fn mf_dxgimgr_open_handle_impl(this: *mut MfComObject, ph_device: *mut *mut c_void) -> i32 {
    if unsafe { init_out_ptr(ph_device) }.is_err() {
        return E_POINTER;
    }
    let Ok(mgr) = (unsafe { dxgi_mgr_of(this) }) else {
        return E_INVALIDARG;
    };
    match mgr.open_device_handle() {
        Ok(h) => {
            // SAFETY: `ph_device` was validated writable above.
            unsafe { ptr::write_unaligned(ph_device, h as *mut c_void) };
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe fn mf_dxgimgr_reset_device_impl(
    this: *mut MfComObject,
    p_unk_device: *mut c_void,
    reset_token: u32,
) -> i32 {
    let Ok(mgr) = (unsafe { dxgi_mgr_of(this) }) else {
        return E_INVALIDARG;
    };
    let dev = if p_unk_device.is_null() {
        None
    } else {
        match unsafe { ComUnknownRef::from_borrowed(p_unk_device) } {
            Ok(r) => Some(r),
            Err(hr) => return hr,
        }
    };
    mgr.reset_device(dev, reset_token)
}

unsafe fn mf_dxgimgr_test_device_impl(this: *mut MfComObject, h_device: *mut c_void) -> i32 {
    let Ok(mgr) = (unsafe { dxgi_mgr_of(this) }) else {
        return E_INVALIDARG;
    };
    mgr.test_device(h_device as usize)
}

unsafe fn mf_dxgimgr_unlock_device_impl(
    this: *mut MfComObject,
    h_device: *mut c_void,
    _f_save_state: i32,
) -> i32 {
    let Ok(mgr) = (unsafe { dxgi_mgr_of(this) }) else {
        return E_INVALIDARG;
    };
    mgr.unlock_device(h_device as usize)
}

unsafe fn mf_dxgibuf_get_resource_impl(
    this: *mut MfComObject,
    riid: *const Guid,
    ppv_object: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(ppv_object) }.is_err() {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { dxgi_buf_of(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_ptr(riid) {
        return E_INVALIDARG;
    }
    let Some(res) = buf.resource.as_ref() else {
        return E_NOINTERFACE;
    };
    res.query_interface(riid, ppv_object)
}

unsafe fn mf_dxgibuf_get_subresource_index_impl(
    this: *mut MfComObject,
    pu_subresource: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pu_subresource) {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { dxgi_buf_of(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: `pu_subresource` was validated writable above.
    unsafe { ptr::write_unaligned(pu_subresource, buf.subresource_index) };
    S_OK
}

unsafe fn mf_dxgibuf_get_unknown_impl(
    this: *mut MfComObject,
    guid: *const Guid,
    riid: *const Guid,
    ppv_object: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(ppv_object) }.is_err() {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { dxgi_buf_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_ptr(riid) {
        return E_INVALIDARG;
    }
    let unk = buf
        .unknowns
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&GuidKey::from(key))
        .cloned();
    let Some(unk) = unk else {
        return MF_E_NOT_FOUND;
    };
    unk.query_interface(riid, ppv_object)
}

unsafe fn mf_dxgibuf_set_unknown_impl(
    this: *mut MfComObject,
    guid: *const Guid,
    p_unk_data: *mut c_void,
) -> i32 {
    let Ok(buf) = (unsafe { dxgi_buf_of(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(key) = (unsafe { read_guid_arg(guid) }) else {
        return E_INVALIDARG;
    };
    let key = GuidKey::from(key);
    let prev = {
        let mut guard = buf
            .unknowns
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if p_unk_data.is_null() {
            guard.remove(&key)
        } else {
            if !guard.contains_key(&key) && guard.len() >= MF_MAX_ATTRIBUTES_PER_STORE {
                return E_OUTOFMEMORY;
            }
            drop(guard);
            let unk = match unsafe { ComUnknownRef::from_borrowed(p_unk_data) } {
                Ok(u) => u,
                Err(hr) => return hr,
            };
            let mut guard = buf
                .unknowns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !guard.contains_key(&key) && guard.len() >= MF_MAX_ATTRIBUTES_PER_STORE {
                drop(guard);
                drop(unk);
                return E_OUTOFMEMORY;
            }
            guard.insert(key, unk)
        }
    };
    drop(prev);
    S_OK
}

unsafe fn mf_buf2d_lock2d_impl(
    this: *mut MfComObject,
    ppb_scanline0: *mut *mut u8,
    pl_pitch: *mut i32,
) -> i32 {
    if unsafe { init_out_ptr(ppb_scanline0) }.is_err() {
        return E_POINTER;
    }
    if !is_valid_guest_mut_ptr(pl_pitch) {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { dxgi_buf_of(this) }) else {
        return E_INVALIDARG;
    };
    if let Err(hr) = buf.backing.lock() {
        return hr;
    }
    let (scan0, pitch) = buf.scanline0_and_pitch();
    // SAFETY: Both output pointers were validated writable above.
    unsafe {
        ptr::write_unaligned(ppb_scanline0, scan0);
        ptr::write_unaligned(pl_pitch, pitch);
    }
    S_OK
}

unsafe fn mf_buf2d_unlock2d_impl(this: *mut MfComObject) -> i32 {
    let Ok(buf) = (unsafe { dxgi_buf_of(this) }) else {
        return E_INVALIDARG;
    };
    buf.backing.unlock()
}

unsafe fn mf_buf2d_get_scanline0_and_pitch_impl(
    this: *mut MfComObject,
    pb_scanline0: *mut *mut u8,
    pl_pitch: *mut i32,
) -> i32 {
    if unsafe { init_out_ptr(pb_scanline0) }.is_err() {
        return E_POINTER;
    }
    if !is_valid_guest_mut_ptr(pl_pitch) {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { dxgi_buf_of(this) }) else {
        return E_INVALIDARG;
    };
    let (scan0, pitch) = buf.scanline0_and_pitch();
    // SAFETY: Both output pointers were validated writable above.
    unsafe {
        ptr::write_unaligned(pb_scanline0, scan0);
        ptr::write_unaligned(pl_pitch, pitch);
    }
    S_OK
}

unsafe fn mf_buf2d_is_contiguous_impl(this: *mut MfComObject, pf_is_contiguous: *mut i32) -> i32 {
    if !is_valid_guest_mut_ptr(pf_is_contiguous) {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { dxgi_buf_of(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Output pointer was validated writable above.
    unsafe { ptr::write_unaligned(pf_is_contiguous, i32::from(buf.is_contiguous())) };
    S_OK
}

unsafe fn mf_buf2d_get_contiguous_length_impl(this: *mut MfComObject, pcb_length: *mut u32) -> i32 {
    if !is_valid_guest_mut_ptr(pcb_length) {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { dxgi_buf_of(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Output pointer was validated writable above.
    unsafe { ptr::write_unaligned(pcb_length, buf.backing.current_length() as u32) };
    S_OK
}

unsafe fn mf_buf2d_contiguous_copy_to_impl(
    this: *mut MfComObject,
    pb_dest: *mut u8,
    cb_dest: u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pb_dest) {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { dxgi_buf_of(this) }) else {
        return E_INVALIDARG;
    };
    let bytes = buf.read_contiguous_bytes();
    if bytes.len() > cb_dest as usize {
        return MF_E_BUFFERTOOSMALL;
    }
    if !bytes.is_empty() {
        if !is_valid_mut_slice_range(pb_dest, bytes.len()) {
            return E_POINTER;
        }
        // SAFETY: `pb_dest` is non-null and `cb_dest >= bytes.len()`.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), pb_dest, bytes.len()) };
    }
    S_OK
}

unsafe fn mf_buf2d_contiguous_copy_from_impl(
    this: *mut MfComObject,
    pb_src: *const u8,
    cb_src: u32,
) -> i32 {
    if !is_valid_guest_ptr(pb_src) {
        return E_POINTER;
    }
    let Ok(buf) = (unsafe { dxgi_buf_of(this) }) else {
        return E_INVALIDARG;
    };
    let len = cb_src as usize;
    if len > buf.backing.max_length() {
        return E_INVALIDARG;
    }
    if len == 0 {
        return buf.write_contiguous_bytes(&[]);
    }
    if !is_valid_slice_range(pb_src, len) {
        return E_POINTER;
    }
    // SAFETY: `pb_src` is valid for `len` bytes per caller contract.
    let src = unsafe { std::slice::from_raw_parts(pb_src, len) };
    buf.write_contiguous_bytes(src)
}

mf_com_fn!(mf_dxgimgr_close_handle(this: *mut MfComObject, h: *mut c_void) -> i32 => mf_dxgimgr_close_handle_impl);
mf_com_fn!(mf_dxgimgr_get_video_service(this: *mut MfComObject, h: *mut c_void, r: *const Guid, p: *mut *mut c_void) -> i32 => mf_dxgimgr_get_video_service_impl);
mf_com_fn!(mf_dxgimgr_lock_device(this: *mut MfComObject, h: *mut c_void, r: *const Guid, p: *mut *mut c_void, b: i32) -> i32 => mf_dxgimgr_lock_device_impl);
mf_com_fn!(mf_dxgimgr_open_handle(this: *mut MfComObject, p: *mut *mut c_void) -> i32 => mf_dxgimgr_open_handle_impl);
mf_com_fn!(mf_dxgimgr_reset_device(this: *mut MfComObject, d: *mut c_void, t: u32) -> i32 => mf_dxgimgr_reset_device_impl);
mf_com_fn!(mf_dxgimgr_test_device(this: *mut MfComObject, h: *mut c_void) -> i32 => mf_dxgimgr_test_device_impl);
mf_com_fn!(mf_dxgimgr_unlock_device(this: *mut MfComObject, h: *mut c_void, s: i32) -> i32 => mf_dxgimgr_unlock_device_impl);

mf_com_fn!(mf_dxgibuf_get_resource(this: *mut MfComObject, r: *const Guid, p: *mut *mut c_void) -> i32 => mf_dxgibuf_get_resource_impl);
mf_com_fn!(mf_dxgibuf_get_subresource_index(this: *mut MfComObject, p: *mut u32) -> i32 => mf_dxgibuf_get_subresource_index_impl);
mf_com_fn!(mf_dxgibuf_get_unknown(this: *mut MfComObject, g: *const Guid, r: *const Guid, p: *mut *mut c_void) -> i32 => mf_dxgibuf_get_unknown_impl);
mf_com_fn!(mf_dxgibuf_set_unknown(this: *mut MfComObject, g: *const Guid, u: *mut c_void) -> i32 => mf_dxgibuf_set_unknown_impl);

mf_com_fn!(mf_buf2d_lock2d(this: *mut MfComObject, p: *mut *mut u8, l: *mut i32) -> i32 => mf_buf2d_lock2d_impl);
mf_com_fn!(mf_buf2d_unlock2d(this: *mut MfComObject) -> i32 => mf_buf2d_unlock2d_impl);
mf_com_fn!(mf_buf2d_get_scanline0_and_pitch(this: *mut MfComObject, p: *mut *mut u8, l: *mut i32) -> i32 => mf_buf2d_get_scanline0_and_pitch_impl);
mf_com_fn!(mf_buf2d_is_contiguous(this: *mut MfComObject, p: *mut i32) -> i32 => mf_buf2d_is_contiguous_impl);
mf_com_fn!(mf_buf2d_get_contiguous_length(this: *mut MfComObject, p: *mut u32) -> i32 => mf_buf2d_get_contiguous_length_impl);
mf_com_fn!(mf_buf2d_contiguous_copy_to(this: *mut MfComObject, p: *mut u8, c: u32) -> i32 => mf_buf2d_contiguous_copy_to_impl);
mf_com_fn!(mf_buf2d_contiguous_copy_from(this: *mut MfComObject, p: *const u8, c: u32) -> i32 => mf_buf2d_contiguous_copy_from_impl);

static VTBL_IMF_DXGI_DEVICE_MANAGER: MfVTable<10> = MfVTable([
    mf_qi as *const () as *const c_void,
    mf_ar as *const () as *const c_void,
    mf_rl as *const () as *const c_void,
    mf_dxgimgr_close_handle as *const () as *const c_void,
    mf_dxgimgr_get_video_service as *const () as *const c_void,
    mf_dxgimgr_lock_device as *const () as *const c_void,
    mf_dxgimgr_open_handle as *const () as *const c_void,
    mf_dxgimgr_reset_device as *const () as *const c_void,
    mf_dxgimgr_test_device as *const () as *const c_void,
    mf_dxgimgr_unlock_device as *const () as *const c_void,
]);

static VTBL_IMF_DXGI_BUFFER: MfVTable<7> = MfVTable([
    mf_qi as *const () as *const c_void,
    mf_ar as *const () as *const c_void,
    mf_rl as *const () as *const c_void,
    mf_dxgibuf_get_resource as *const () as *const c_void,
    mf_dxgibuf_get_subresource_index as *const () as *const c_void,
    mf_dxgibuf_get_unknown as *const () as *const c_void,
    mf_dxgibuf_set_unknown as *const () as *const c_void,
]);

static VTBL_IMF_2D_BUFFER: MfVTable<10> = MfVTable([
    mf_qi as *const () as *const c_void,
    mf_ar as *const () as *const c_void,
    mf_rl as *const () as *const c_void,
    mf_buf2d_lock2d as *const () as *const c_void,
    mf_buf2d_unlock2d as *const () as *const c_void,
    mf_buf2d_get_scanline0_and_pitch as *const () as *const c_void,
    mf_buf2d_is_contiguous as *const () as *const c_void,
    mf_buf2d_get_contiguous_length as *const () as *const c_void,
    mf_buf2d_contiguous_copy_to as *const () as *const c_void,
    mf_buf2d_contiguous_copy_from as *const () as *const c_void,
]);

unsafe fn extract_d3d_manager(
    p_attributes: *mut MfComObject,
) -> Option<Arc<MfDxgiDeviceManagerState>> {
    let obj = unsafe { valid_mf_obj(p_attributes) }?;
    let store = obj.as_attributes_store()?;
    let Some(MfAttrValue::Unknown(Some(unk))) =
        store.get_value_cloned(MF_SOURCE_READER_D3D_MANAGER)
    else {
        return None;
    };
    let mut mgr_ptr: *mut c_void = ptr::null_mut();
    if unk.query_interface(&IID_IMF_DXGI_DEVICE_MANAGER, &mut mgr_ptr) != S_OK || mgr_ptr.is_null()
    {
        return None;
    }
    let res =
        unsafe { valid_mf_obj(mgr_ptr.cast()) }.and_then(|o| o.as_dxgi_device_manager().cloned());
    // SAFETY: Balance the `QueryInterface` refcount acquired above.
    unsafe { com_release_raw(mgr_ptr) };
    res
}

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
    p_attributes: *mut MfComObject,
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
    let resolved = vfs_router.resolve_guest_path(guest_path).or_else(|e| {
        let norm = guest_path.replace('/', "\\");
        let bytes = norm.as_bytes();
        let has_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
        let is_rooted = norm.starts_with('\\');
        let has_parent = norm.split('\\').any(|seg| seg == "..");
        if has_drive || is_rooted || has_parent || norm.is_empty() {
            return Err(e);
        }
        vfs_router
            .resolve_guest_path(&format!("D:\\{norm}"))
            .or_else(|_| vfs_router.resolve_guest_path(&format!("T:\\{norm}")))
    });
    let Ok((_, host_path)) = resolved else {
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
    let d3d_manager = unsafe { extract_d3d_manager(p_attributes) };
    // SAFETY: `pp_source_reader` was validated writable above.
    unsafe {
        platform.create_source_reader_from_bytes_with_d3d_manager(
            bytes,
            d3d_manager,
            pp_source_reader.cast(),
        )
    }
}

/// Reads from `p_byte_stream` via COM `IMFByteStream` and creates a real `IMFSourceReader`
/// for uncompressed RIFF/WAVE PCM streams.
///
/// # Safety
/// `pp_source_reader` must be writable when non-null.
pub unsafe fn create_source_reader_from_byte_stream_with_platform(
    platform: &MfPlatformState,
    p_byte_stream: *mut c_void,
    p_attributes: *mut MfComObject,
    pp_source_reader: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_source_reader) }.is_err() {
        return E_POINTER;
    }
    let bytes = match unsafe { read_guest_byte_stream(p_byte_stream) } {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    let d3d_manager = unsafe { extract_d3d_manager(p_attributes) };
    // SAFETY: `pp_source_reader` was validated writable above.
    unsafe {
        platform.create_source_reader_from_bytes_with_d3d_manager(
            bytes,
            d3d_manager,
            pp_source_reader.cast(),
        )
    }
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

mf_pub_abi_fn!(
    /// Creates an `IMFDXGIDeviceManager` COM object (`mfplat.dll!MFCreateDXGIDeviceManager`).
    ///
    /// # Safety
    /// `p_reset_token` and `pp_device_manager` must be writable pointers (`E_POINTER` if null).
    #[allow(non_snake_case)]
    MFCreateDXGIDeviceManager(
        p_reset_token: *mut u32,
        pp_device_manager: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: Forwards validated pointers into platform helper.
        unsafe {
            default_mf_platform()
                .create_dxgi_device_manager(p_reset_token, pp_device_manager.cast())
        }
    }
);

mf_pub_abi_fn!(
    /// Creates an `IMFMediaBuffer` implementing `IMFDXGIBuffer` and `IMF2DBuffer`
    /// (`mfplat.dll!MFCreateDXGISurfaceBuffer`).
    ///
    /// # Safety
    /// `riid` must be readable and `pp_buffer` must be writable (`E_POINTER` if null).
    #[allow(non_snake_case)]
    MFCreateDXGISurfaceBuffer(
        riid: *const Guid,
        p_unk_surface: *mut c_void,
        u_subresource_index: u32,
        f_bottom_up_when_linear: i32,
        pp_buffer: *mut *mut c_void,
    ) -> i32 {
        if unsafe { init_out_ptr(pp_buffer) }.is_err() {
            return E_POINTER;
        }
        if !is_valid_guest_ptr(riid) {
            return E_INVALIDARG;
        }
        let resource = if p_unk_surface.is_null() {
            None
        } else {
            let mut queried: *mut c_void = ptr::null_mut();
            // SAFETY: Caller supplies a live COM pointer supporting `QueryInterface`.
            let hr = unsafe { com_query_interface_raw(p_unk_surface, riid, &mut queried) };
            if hr != S_OK || queried.is_null() {
                return hr;
            }
            match ComUnknownRef::from_owned(queried) {
                Ok(r) => Some(r),
                Err(e) => return e,
            }
        };
        let backing = match MfMediaBufferState::new(0, 16) {
            Ok(b) => Arc::new(b),
            Err(hr) => return hr,
        };
        let dxgi_buf = Arc::new(MfDxgiBufferState::new(
            resource,
            u_subresource_index,
            f_bottom_up_when_linear != 0,
            0,
            0,
            0,
            backing,
        ));
        let tracker = default_mf_platform().tracker_arc();
        let obj = alloc_mf_com(MfComPayload::DxgiSurfaceBuffer(dxgi_buf), Some(tracker));
        // SAFETY: `pp_buffer` was validated writable above.
        unsafe { ptr::write_unaligned(pp_buffer, obj.cast()) };
        S_OK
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
        "MFCreateDXGIDeviceManager" => MFCreateDXGIDeviceManager as *const () as usize,
        "MFCreateDXGISurfaceBuffer" => MFCreateDXGISurfaceBuffer as *const () as usize,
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

            // Standard Win32 callers pass MF_SOURCE_READER_MEDIASOURCE (0xFFFF_FFFF).
            let mut dur_ms_pv = MfPropVariant::empty();
            assert_eq!(
                get_pres(
                    sr,
                    MF_SOURCE_READER_MEDIASOURCE,
                    &MF_PD_DURATION,
                    &mut dur_ms_pv
                ),
                S_OK
            );
            assert_eq!(dur_ms_pv.vt, VT_UI8);
            assert_eq!(dur_ms_pv.payload[0], 1_000_000);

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

    #[test]
    fn source_reader_multitrack_av_sync_and_seek_stress() {
        use crate::mfplat_ebml::mfplat_vp9::tests::decode_hex;

        const AV_H264_AAC_MP4_HEX: &str = concat!(
        "000000206674797069736f6d0000020069736f6d69736f32617663316d7034310000000866726565000019696d64",
        "6174de02004c61766336322e31312e313030000268a359a1288d35874a995f6f8a711e697b92243c2249fffeae48",
        "1374c37362b4f5b36d748babb83b668efc37b8b056ca9ad3252255cdb519ccb44a44a4489929128181819103031b",
        "366c1819122446cd9b368912296596cdc012a2e237044aa9c8d64d8d708cf6d15748ce5d056c8cd392aa1c069929",
        "c9a26b9296ae0000026c0605ffff68dc45e9bde6d948b7962cd820d923eeef78323634202d20636f726520313635",
        "2072333232332030343830636230202d20482e3236342f4d5045472d342041564320636f646563202d20436f7079",
        "6c65667420323030332d32303235202d20687474703a2f2f7777772e766964656f6c616e2e6f72672f783236342e",
        "68746d6c202d206f7074696f6e733a2063616261633d30207265663d33206465626c6f636b3d313a303a3020616e",
        "616c7973653d3078313a3078313131206d653d686578207375626d653d37207073793d31207073795f72643d312e",
        "30303a302e3030206d697865645f7265663d31206d655f72616e67653d3136206368726f6d615f6d653d31207472",
        "656c6c69733d31203878386463743d302063716d3d3020646561647a6f6e653d32312c313120666173745f70736b",
        "69703d31206368726f6d615f71705f6f66667365743d2d3220746872656164733d32206c6f6f6b61686561645f74",
        "6872656164733d3120736c696365645f746872656164733d30206e723d3020646563696d6174653d3120696e7465",
        "726c616365643d3020626c757261795f636f6d7061743d3020636f6e73747261696e65645f696e7472613d302062",
        "6672616d65733d3020776569676874703d30206b6579696e743d36206b6579696e745f6d696e3d34207363656e65",
        "6375743d3020696e7472615f726566726573683d302072635f6c6f6f6b61686561643d362072633d637266206d62",
        "747265653d31206372663d33322e302071636f6d703d302e36302071706d696e3d302071706d61783d3639207170",
        "737465703d342069705f726174696f3d312e34302061713d313a312e303000800000027665888419c31803049e35",
        "015bac1ce8e4018f5cf9f616c484cb636e7ff0ddb7bff85256b59e58ce50ecb15ef61e9dd07a273c765919ca1d96",
        "041318a18386804d9c443829b3a66f0888ac8920118e98a56be8394572e88aca22a023fc453e1d3d53bff0ebdc8f",
        "809bfdf70577b41e93eed139e77af62fedd461bd71ba41e8def752fc14d0084248e36178f644e5adefb139e7bc9e",
        "ba79e78316dfce47ef6193aa66f6b9bc547ff880007388dfffc863d77abed06c99446fffebc9f79a5dbcb5971e32",
        "6c76a37d23cd8a546fa3def651e93df66e73cef5ec5ffba8400020064238034dc14a9a150ae71371143455072cdf",
        "384c3639c33b4c3d9b15946771be7111a08abbb51c8bf0efa1377afb8e766760267ef7063fc53c488def754e3a2b",
        "59dd7fc8dd61e89cf3bd7adce5676581a8e104a8582c559643696d78d1fbce04f914345419734c912b7e543d872a",
        "6f857466f44b6cf1a2a80044400218ec354f9fbfc1d028841cf7085689cc4b9e4e6e63c70fad02d3f6c3ba06062f",
        "72fe7ec7bb80627f0d06b69e3ebe5ccf5700c022217bdbbfd6dfad6efd3e11c2815fe703e60593f8fb9e3ed32952",
        "1ce1b218601f0e38d86bdf0a965bc0104300704879e15d4796c09aa4d0314b30962a032d026380403fe8364f0df9",
        "fc210260e1c69a9da240c38fb61f33396409573fff90b58ebfe06b2e09b3e973a840a90203e6367505672e66411e",
        "d794acbccff98e0100f8557f26cefcddf9a28461b15b972a1325eb9e86672c32a4a7942055a2ed91827f7614cc3a",
        "99094984a4f8a7c1d130299c2bac2a6611233c507e20058ff6f80ec3978459b9fae11364105d53acd7047c3d9dcf",
        "c30ff05b9fe02c0e0046174a684c8ea2c0c809c4b9c0013494dac95d964bab25d414e9bfdfceadb5ab9ff6f1fbf9",
        "d6b8d5ebffe2f5fbf9d6b8d5ebffec5fe3ceb5ad6ac6d4ecdbae79e60d65b2cf70a2f7fb28183740fa50afa503e9",
        "f4d6603e9f4fa5007d3e9f4d607d3e9f4d741801f4fa7d3599b006b9eb458b549fcdb748843133e5133e5133e5f2",
        "88983e5f2e31307cbe5c4983e5f2f94511003e5f2f9718a2005973d67024242424242424242424242424e70136f1",
        "8afac64fe3fa7ebd71c79d4e26a69abb91bf725aad2a07fe1b4bee7c7c666ddf7f703e33019f40193e00cfee07c6",
        "630cfee01fc5807000000052419a383b9fb1278bf2fff2ab35843f38a01a03703df73c0e5f73bd42fe19793c4d9a",
        "5f0ca5d7332e417979ede3a7aff00e3eb74d777fd611fcf0020010f7dcf872fb9ff0d49e2c55fcc5fdfd79ebe792",
        "67fc0104318a425d639effe3ffe2ffcbfdffcdd5cd5571cfc77198efd7771b8954228a25af418d145145145dc228",
        "81451211544fd6b7420a8ea270e001063191a2ad108752ae7fe9ffd7fdbff6ff37572a56954e2b1d95293774a802",
        "4242628db52824242528484ccbd846debe53236b0a65bcd2dd1b5ef0e90da4f800000039419a540ee6b42738592a",
        "f6ae438a45abf71c0fd27dfc83a7c0ab8be1fd07be50d4cd8e8f1dff0b3d7efe9435869ee80bfa9a50021f9ae726",
        "7f0104319164cd128752ce7fbfff5fe7ffd3f0d4aaba95d654b3beeb2376a5006061dde8cf71ab2f6b606247e69d",
        "53ec51e73ce0f3a90b4032229c2bd32eabf8f8cf2e56d069c00000002b419a6077f9e12fc0da03a32cb9020d2513",
        "bc1595cf99eff9e29f96620f4df3bfcf6fe04b7c748f264aa75000fa319942dd118752df7fdfffaff3ffe9f59e76",
        "906b24e6debc6b9bac92a81ad3bafb82c3aed0c9508cacbb5ebd7af34fd3e9992e1396bd6d73d7ae4b129273c118",
        "fc0f028870010031ace50d10874621d18894fe9ff8ff3fe3e2e49745d5e253c0cba525502ca2ce1f58090d8fadb7",
        "f4d550b2a3f5451d1474d1d06a0c639b5815991ad458196150615b0366e3cf3857329d962d660e722c40e0000000",
        "6b419a8077aaf3c2778a1801833354300c681f0e14f3fff3d7f71ee65fc147d178b8faa55d4129457def6fcf63fa",
        "89ecbff85b97fc3bf5f41c14a7c4b5e32bf7e109e6ffe1eaef2fe14f98b5acbe19feaf97f97c3462b674edfc669e",
        "bbc3586d93b7e694cd7800a5f7afac7f010431a8e50d10874621d2a57f1ffe1ff97f8bb5cab6bc7d7bf99b8efbac",
        "894a5004204a257459693e59fd4f0af4e0d1451451451114409112032240400acb33220940715e85ce1b4bab8654",
        "5afc0000003c419aa077fae52841091bac45471cb5ba8711f5e7afe11e4dbacc283b1617470357c93cc859fc6b80",
        "8e9f3a7b5de1aa486177d2bf01bbc79ef6d9708e010631ace8913e88c3a210e99e77fc7fe9ff5fdfd8bd51ae6d57",
        "96edd3bbdee4a00c2b130b13b4cc4a05f53b4db1fb846a212121213aa42426eddbb9530938e094a4b23294c97463",
        "be1ebc53f0eca2b520e000fc31ace50d1287506156ff6ffa7d7fedc53512d5aacd553ca5eeea92a80544cde99bd1",
        "b5fe979387f980a069e79e79e79d4a9cf39e757aae652a7f55025f04002b3a07343bad1d610834dc5fb97b700000",
        "0314658882047c4222a00c08434e1c001efe880097a5c795f68362646457f7ff3063d73cafb138c575ab9f571694",
        "7bd1eccf1e8f3cb5971e7e73e3b2c5e28cfd5819400e11c2060069db78f9287538a9e1c1d8e4c44aa8b9001b2d16",
        "424cbfd6985a9b7d25072072c61b67c36a5115011fdd87f04b6aaa237fff5ff804de7afacf7bcd47a537fb6cd8e9",
        "d9ed98e995293985e95d1bdeea6e72a3b2c001094324b9bb9e423796d9cb37ce27dcfce27a3a3c74f0b3e8f378e3",
        "ff9c40eb37ce3ae2a22c37061e200009e44d8af7ffd812f49c795f6481b1321914fe47d72fd0a70e9eeb39d6a3be",
        "814a9877a37d205ae614a8df48e9a9f2e6df6a3cfebcf3de9bbff750300014019062f40d37014a9a1482b9c41710",
        "a51b5330345371efc36bd4dae6a39c85b6cc3709b9f3237ef111b08a9be85fe0b2ba021eb9f5f6eed8df7ff4063d",
        "73d5f690f77df7b951d1bdeea5f1d15adef79a8f3cb5971e6cd9e767b63cd94d1be8210708085e4c1625623b1414",
        "c75e3938f7e092e22868ab74751a3168cfca87b072a79bca65d7fbe5056678d154003e001180b97cfcfefc5ae0e8",
        "0283813dc3738448dc5587ec1e9481ae9702e8a67ebd8e7ff1fffe064c21a08777465e36fe64cbb0efd617c23be2",
        "5eb0052f3fc55f2f7fff088b8183006afdff7fe7ec71eee9ec63fc3d06ff29376f038670920417e35ae1d7f1ce58",
        "f9b2587ae18601c3d8d361af7c0f3132f06248385fc27123b42aab01fc3c027f23c5e264b1a2c5408003a0f02c70",
        "0c03c7a1c6f0d9e5f102a78402c4703d8a457d10f215c33b56c12140e5fdf86210d2c2c778319975408eb202493c",
        "c0d9b92f0eee4f0c201290304288c2f3b02b397e4179e0cb3af023fe7fc3887001e1e3f9b15f2c4d44bbe1e70802",
        "e1450dba8753c530b5f809e81c9e01bf77dfffb07ff861e0b8b17c204885038a2266e7892c072335cf07010118ff",
        "8061e0b7060920e12486141a9a1c88d702bb9dc0e223dcff9fc0761c311d8804f5e4668b67ae1131e082e73606df",
        "f83e94c312dbcf2f480f2dc8263807f4376f1091ae55384926100013021413a74246aae7e7dff4cb0bef8370d49c",
        "42b59d10138d73e000fe31ace8913e88c3a350e8c43a127f4ffe3fdbfea8b896df15894f3d6b76aaa55001c44ed1",
        "073314887ef6b523e761ac2c0c0c0c0d181ddaac19951b0ad69cb34b2dca2a392b3c31d68f864108e22710458959",
        "3e9d3800000046419a383b8ba60c386fd21d4265cac5a8573e3fc23fa3c3527a97c9c4acf73f305088cbfbef3068",
        "95c3517f333ff12fe5dffde1661af0d3c95f83e94ae5bd70066b697d7b77fc00fc31ace4c3268943a939fe3fedfe",
        "ff5f52af48d66abbf6e74f3bac95925500c74f3c2f780abdb7430f8abafbc165451451451451418c6598dd0d5073",
        "dea44aed1c6d3dac3fbd970a758538010631ace50d11874c21d138cfcfff5ffaffb754d488df1cea64775deedbb6",
        "5501464a992b51bcdac3d51680a3ca48ed7f2f97cbe597e5f2f97ca2cbf2e3354aff0882100b13a940e7152a0a78",
        "7e1fe2eaad9f584ad39f0000002f419a540eff5ca297cc1c20e3bd7d7f8ddeea7afe17b8f9ba835077c874a479f0",
        "495b67a697e7cbe4bf9ebf55f9cfc000f631ace50d108746a1d188742f19f6ffb7efff9157acbbaad73a8dbdb5ae",
        "f4991bc0998512144a2cb2d6b2b7cb3b90fc62892f3cf3df4798f31e78c94ac40c4843062779601fc9201174e943",
        "3151c446662ad0509e1e7c010231ace8913e8843a211e84468fcffe9fbffcf097117df152aade1adf372eb0d834c",
        "46814dc8cfb7efbc9c19380ace81d57860616bc5af0c19667616196bdd46f534516285e7da12482b7205763a6ea8",
        "856b352c9c40959b21026a0e00000045419a60772af84515e45c2010ebc10fac181b02aca9615414b2ac5b5ee969",
        "8c4dfda979f89fcd6083debefc21d7f93d6b47f0d6e7857f0d619f27a7e408f9c8be9d58efd7e0010231a8e8c126",
        "8843a95d7edffd7fe7feb56f6e64b99aae7ebc63c2e6edb92aa038f20b58fe876c31ec3e53a2e46b172cba0f4999",
        "963965965971945e356596593225f4fffe0852839bac283800000056419a8077379ce5202fdc75af22c9ce3088eb",
        "e13693cbffd860a1df4f0c5e7244272d1d8bbb63d34c576c3f0c9f1105fe1bf5df456bf000fade95bd47c08fd286",
        "d71386a1b924da0fafe3f15e963f391be4bff32dbff8010631a8e8834e84c3a310e8cc4eb7fb7ff5ff9ffc9aaeb9",
        "96ab98b23aeb7159080204a5252943a315cbf95ddf4d5ca992e89d127264b34cd4d346db6da8ced6b2168d1194d6",
        "ac7f7e73ad7171f077ca27395a36997ba9a9b1159ef259adc0010631ace50d098b52eb3f3ffd3fc7fcf12b52adc7",
        "7d39eab6eef3f6abac92a805192b130b999f6ec73f6c9300a8ea16bd9cdf2f94fcca9e77e78767ca747ca7876314",
        "751f52150cd2ec5ab13714bcf39314243800000063419aa077f8739e150f6d3dd471c4afc8be114577ea5bf04c7c",
        "b93e3ed4b84021d658219c71c48302533fa3f00afe9f1fbc950c431e9e341e2a83bbef63ffe7d0cc559bf084f37c",
        "fd670935a4abefc21d7f93d6b23f3c82013f3a10f49b08d021bbf06000fa31ace50d10874621d188742adff5feff",
        "7ffcae9764bcab447a5f3b9354a50190b27b7a6f991c704ba51e5253bd025e79e792f3cf3cc625e796e3000e0064",
        "a50182617b9d7a50904eee70accad9e7ed4e0000033965888411f1088ab830217e1c001eff0025e971e57da0d899",
        "0c8aff8fec63dbc93dc07a84686b553df11891faed7b33c7a3cf2d65c79f9b1d3b3db1e6c52a37d0100004e19040",
        "4032eea2cf990573f476ffef4e6e45243a900472c8881dfd6b70a5328c725127dc61b67c36a5115011fdd87f04b6",
        "aa9b1beffe5ff804de7afacf7bce8f4a6ff6fcd8e9d9ed98e995293985e95d1bdeea6e72a3b2c0010d1b12e6ee79",
        "08de5c1cb37ce27dcfce27a3a3c74f0b3e8f378e3ff9c40eb37ce3ae2a22c37061e200009e44d8af7ffd812f49c7",
        "95f6481b1321914fe47d72fd0a70e9eeb39d6a3be814a9877a37d205ae614a8df469d4e5bc9b5d9fd79e7bd42ef1",
        "c5420001401904bf069b80a54d0a415ce20b88528da9b4e88cdfbc1b5ea6d7351ce42db661b84dcef46fbf223611",
        "537d0bfc16574043d73ebedddb1beffe80c7ae7abec041bee0fbdca8e6f7bdd4bda47bdaf7bcd479e5acb8f366cf",
        "3b3db1e6ca68df4078384011f970589588ec50531d78e4e3df824b88a1a2add1d468c5a33f2a1ec1ca9c6b65ee3d",
        "f8a0accf1a2a8007c2018f2f9f9fc32f7c65dc673c1d507022c9aee7afc64482b9c83cb0964f8043e03a057eff0a",
        "f20915ffbf1e9f3fc4071fa1a53c01ff77dfa87bde4e0600c018283527bfe5f3caf825ef0b18c3ffd02bfca47e0f",
        "98490205f8d6dcfabf1fe91315ce0311c30fb1a230d7bde0c44c8b57f030e8396dda055560f63dbf23dd84c93199",
        "62a096b9df00c03e3a1c6f0dfb32f49d989765521097470065fa9b05029fba6e88080ff29e0055fdd3b8f3175f7f",
        "4e031112081ba2b970e0c872476948d3a65a72c8fe6a882ccb012cd07beed424100bb040842c2b372c3a472cfe22",
        "49b089ece154ef417c1124a3d71c03007908a80bf1a65386cf68783f2bcb187d88d81582000282b5c56e5b774608",
        "b9782391b9e00d95c9c8f94f318bd3b56b4e64da843f0c3c3b15fae120b0a1008a8513b73c4d80f112e783820663",
        "fe0180705b83049070842638506a3488c9702bb9fb03a22dcfe256f01d8724778feab40c427deadfeb48fae105ca",
        "40809477784bfb3d6767e03d52f679d4b20363f8c4305e10263d9f1575c91c5282000404286ed03cd55c11fe0c16",
        "d7e7effebecdd35b268c809c6b9dd5735a349c00fe31ace50d12075257f5fff0ff9ffcb355a2d262b43cb4dcaa95",
        "300041d22768370b63eaaad80fae745b2e8e8fd7eba7a7d7a6b350b5d7432339c54a0175a828d88beff694a49e56",
        "0ebe00f631a8e91d09874462d20859cff4ffe9ffb7d7e225ae66a9a4d9e93732d46032b895c4ae8af2e39a72cf1a",
        "59cb965965965452cb2ca6d4fef999558ab395d9f22daf2e52f51164e5b38b1cf3cf8383be5617b1034714bf656b",
        "2ba5cfb55c0000002d419a383b8b7b6895b10b3d005fc0a643f6db2fe427868a023fd4cf58b077b456be08f6b33e",
        "59c42fc8a8abdfc0010631ace8933e8443aa719fb7fe9ff3fe3c964bebdf8e78f8f7c76b246ed4a030a992a66933",
        "16737daed33c7efd1a884848484a538bc0e6455a38554e638d638efc9f9ef8ca7c16a56912d37000000043419a54",
        "04397c1114f8fc522f0c75920b7af0a31640f7bc989105974ebc3b6961086e4fe6beb0ca267efc29d64fae5c3560",
        "370e4d4fbf0cb95ee9029390e3fe6bc3557e00f831a8e8525e8843a320e8c44defe7ffe2fe7ff2ea9aeb0956cd4a",
        "7aeab713139d03230a9854ceff16ffb879a44991b2f5ebd7b537329f9a73cfcd3abd428e73ad8025a583d98a1c47",
        "5d7c632bb42d9c4f5990d14270ecb554e92b70010231ace50d088b4223d2baeff6ff8fc7fe7517138adeb25e53c2",
        "a9ac14a006a06340c66621ab0894be7af1b2d60ddfdffbfdfefbfbf4b8f7efbfbf93cce58b13dec2c66eff301328",
        "719a6e2b342340a137556c449cdd95bf00000046419a6021cde84bb7843d84108482534c0b5f87f97fd1cc6051cf",
        "3d5fde3a18d6b0dfb8a9035af2be18044ac015a4d3ba6b7cd7e08a5331981f5b487e113918f84bf9d5ce1fe00100",
        "31a8e4913e8843a210e9442bcfedffa7fe5fbf16b925d65a5ee9e375894180239cac5f0915acbf2efeb787543ca8",
        "a28a28a17451450ba285b622aec68a6de174a82f08c6416b111322700000002c419a8025cd5a12466949fafc2320",
        "24107ee95b7e129e51005dc3796c09770ed1eee6243e8b16fc9e9393e338010631accc52668843a310e8c44eb3f6",
        "ffd3fdbf5f8b9aa493be12f677e9bb4c94a028c956965d46ea976d101fca681a0501d9d9e676e3f2891145978a1f",
        "40e200a94a3771388094a10aa61ebdb1174fcf2952d73393f7f556672ab8012651ad88bd50874277e7ff4ff1e57a",
        "939912e4b91dd16b5a7de083c1d6cb40ecfe0101b5b961f1fe8ffb3f75e8fa6e2eeb5b192343434342410078787a",
        "e00000770f0f7700007b43cfaec0000770f0f7b04686db11700000005f419aa02dcbe7280bee235fc9e1b21fdffc",
        "06fdc0f22b9fc39e6e97c09bf7bdf804775ace6abebe50e79bafe046bad8162ed2e8eeebe19bfdfe81b5e1e4573f",
        "bc3589f89f0096c2573ffdc81adc3f8cd70b283fe8a113f2037f7b71e432bd9c013695a6c975647ab25b5876eff1",
        "e78be38bd7ff5fb7d75ad71abd7edfd3f5eb57a71a08ee5a06d588446580981194427e239be40730f9101f21f2e2",
        "07cb9be5f2007cb987cbe5c401f2e69fe5f2e3992551cf80d268a2e8e87f8e87f8e87f8e83fc74e83fc7e3d2d206",
        "042319b6db6db6f8011881b470000007646d6f6f760000006c6d766864000000000000000000000000000003e800",
        "00025800010000010000000000000000000000000100000000000000000000000000000001000000000000000000",
        "00000000004000000000000000000000000000000000000000000000000000000000000003000002e27472616b00",
        "00005c746b6864000000030000000000000000000000010000000000000258000000000000000000000000000000",
        "00000100000000000000000000000000000001000000000000000000000000000040000000004000000040000000",
        "000024656474730000001c656c737400000000000000010000025800000000000100000000025a6d646961000000",
        "206d64686400000000000000000000000000003c000000240055c400000000002d68646c72000000000000000076",
        "696465000000000000000000000000566964656f48616e646c657200000002056d696e6600000014766d68640000",
        "000100000000000000000000002464696e660000001c6472656600000000000000010000000c75726c2000000001",
        "000001c57374626c000000b9737473640000000000000001000000a9617663310000000000000001000000000000",
        "00000000000000000000004000400048000000480000000000000001154c61766336322e31312e313030206c6962",
        "78323634000000000000000000000018ffff0000002f617663430142c00affe100176742c00ad90426c044000003",
        "000400000300f03c48992001000568cb8192c8000000107061737000000001000000010000001462747274000000",
        "000000cf4a000000000000001873747473000000000000000100000012000002000000001c737473730000000000",
        "00000300000001000000070000000d0000001c737473630000000000000001000000010000000100000001000000",
        "5c7374737a000000000000000000000012000004ea000000560000003d0000002f0000006f000000400000031800",
        "00004a00000033000000490000005a000000670000033d00000031000000470000004a0000003000000063000000",
        "587374636f0000000000000012000000be0000068000000750000007d30000089d0000095a00000a3c00000dab00",
        "000e9800000f800000101600001123000011dc000015c3000016410000173e000017d4000018b7000003ad747261",
        "6b0000005c746b686400000003000000000000000000000002000000000000025800000000000000000000000101",
        "00000000010000000000000000000000000000000100000000000000000000000000004000000000000000000000",
        "0000000024656474730000001c656c73740000000000000001000002580000040000010000000003256d64696100",
        "0000206d6468640000000000000000000000000000bb800000748055c400000000002d68646c7200000000000000",
        "00736f756e000000000000000000000000536f756e6448616e646c657200000002d06d696e6600000010736d6864",
        "00000000000000000000002464696e660000001c6472656600000000000000010000000c75726c20000000010000",
        "02947374626c0000007e7374736400000000000000010000006e6d70346100000000000000010000000000000000",
        "0001001000000000bb80000000000036657364730000000003808080250002000480808017401500000000007e97",
        "00007e970580808005118856e50006808080010200000014627472740000000000007e9700007e97000000207374",
        "747300000000000000020000001d000004000000000100000080000000d073747363000000000000001000000001",
        "00000001000000010000000200000002000000010000000400000001000000010000000500000002000000010000",
        "00060000000100000001000000070000000200000001000000080000000100000001000000090000000200000001",
        "0000000b00000001000000010000000c00000002000000010000000d00000001000000010000000e000000020000",
        "00010000000f00000001000000010000001000000002000000010000001100000001000000010000001200000002",
        "000000010000008c7374737a00000000000000000000001e0000008e0000009f000000390000003a000000400000",
        "004600000047000000540000004e0000005200000050000000570000004c00000057000000580000005d0000004d",
        "0000005f00000054000000520000004b0000005f0000004d0000005d000000590000004c0000005c000000570000",
        "0072000000050000005c7374636f000000000000001300000030000005a8000006d60000078d000008020000090c",
        "0000099a00000d5400000df500000ecb00000fc9000010700000118a00001519000015f400001688000017880000",
        "18040000191a0000001a7367706401000000726f6c6c0000000200000001ffff0000001c7362677000000000726f",
        "6c6c000000010000001e000000010000006175647461000000596d657461000000000000002168646c7200000000",
        "000000006d6469726170706c0000000000000000000000002c696c737400000024a9746f6f0000001c6461746100",
        "000001000000004c61766636322e332e313030",
    );
        const AV_HEVC_AAC_MP4_HEX: &str = concat!(
        "0000001c6674797069736f6d0000020069736f6d69736f326d7034310000000866726565000015856d6461740000",
        "029a2801af0c60d128a35620396e625647951ef9eb5f2bfe0b69342a0746fed89806bceafa98de1f5981564b8188",
        "ca70982d2e993c4474bb064ff471ad53a69b9f977b2571846a55315cad0672989253053f7e969eba6f82966cf61f",
        "29318035577112c791428e91521b28d4822ad277c0d31decf78234acd017294b2efdf692e82ecf7471aa3e05bc77",
        "aefd6d594f0011e29dfe3b8ba3e752b7b9414f5fdb74a7ea43a6529a11896eba0888c312ff06dc73c6e3fbbf8e93",
        "94fad3aac2077c0543ac28eb16aeb8a0ad8dd3d2ba1f0929bb360033f5a9b7e5833c7ee2bf979b88e10d7e1e4962",
        "aeba9fa4141e66e8a3090bab2e30f17480303bde8b76df355a0028f018aa6fab2ef793b4e20fe8d977b707874eab",
        "a97ab485cf543beaabde6c85ea20163cb7498fd64d282d67fb122a09df6a1032aca91dc324c4281caa7f6cad0b07",
        "563d2d139c4d3863840cf024171b579b1b4b554cb1f0b601772e6dea623980d5bc068d4ba75576b7764e8b00cb2a",
        "88f273b8a596d22146688e06a1e318b105e05522333d373c8d2f7c322152876518e9789d9d1915f78b19d5fea8d7",
        "d2bedb9bc89bc6dd4af7f7a978aff24b01935b99f18c7664a9432bd8935841d8463f745f3525f1c9c86306e49e7e",
        "e8799cb4899e6b22b16950318dfad107689a8acf68c6c7da13e39e9b8e1e247683ba319edf5ea058c7e8eb3ab001",
        "2b08ed155273a6a8afd43f753e9bc613a8601c828163502954d2e7ad6385eedccf4b125c9567b7ec08ac19cd9a15",
        "6f602a313c9bc5a3dbc5bf4c1b5a2a48a7e9370c522bbd6ac27161ee1dbecf8547b75246c41f0bd382870ca49a26",
        "611ab1fd2f327c0f0ca321675504431a5ba9c4f35b8c0e132b823ffa4fb741c3f37a4be1ea8d8583ba271fb11c3b",
        "0f586711f204de3b18347691b18fc650ec17c04e3c13b23f000000300201d0115784461840c2e62cbfbefa606e40",
        "7fdccbc049a5c8bb5e9eb80589a90d2ae493e2a4f9a3e8f6a44bc4ac5456de02004c61766336322e31312e313030",
        "000270a353d11a6b0e95f1cfe936fbefd9aa5ee4890ef8927ffc7724824a37fc5fd5e35e04a4b77e872ff28bc24e",
        "4180ba75696cd55315cf2fcc55193448c48c48464a14a06060606060606366c1819122446cd9b368912296596c5a",
        "e4a5ab01a84a6908cf2e05488ca5515548c84d8d4c8ca2129e0c7b3494a3563449473f0000000f0001e024bf861c",
        "c0f8e43d269a7c40013094dac95d4274d94eac975653a78ff4f3ab6debf1c7ffd8e7f9f3c5f1c5ebffedf8fe7cf1",
        "c71ad6bffef77fcf9d6b8d5f01b98f445a74bcf0d730fc085eb045c6eb52d72b531b099818256e0ca09696e0d284",
        "84ccb060609095bb83031209092ab7706360c121212f7cfc83e54ba18208ca23285138a27501451cd381ae8f94e0",
        "6ed7f29e7007d376bf97ca1007d3e8643e18a366c181940c0c0c0c0c0cc8303037011cf18afac7edefe3dfe7ebdb",
        "af6e9c5ea5e97776ec8b344ab077dfc87f3874688727c6609f7843ff0d84f6e80ffc00ee801ff830cfef09fe3370",
        "000000500201d021d57d4430618ca5441085e87ae4be459fffccfd37f2b85fe3adf029c0554a129d2becee559aca",
        "a7e07fdcc502e1850989af68e1f9fb5998276aa97d39133dbaf608c3af8e0717c96a9903765c0108319142dd108b",
        "4a21d115dfffdbfebfbfffbb5779ed257afae7cbc70edada52558024272b2caab121257e08b6231e09174f592224",
        "4925602804c163800102319982cd5a715fff67ff4fdfffb5f1ed7526bd7b7bf9e6674f0a452ae819d9e691b60501",
        "c78800a0a0d0e8f4ba0dadd16f87abe087b25ac9709931220470e6cae0000000140001e066b5fd461c40fac79a9a",
        "7dfcffef460a7b00fe318b1a1216a07cfffdcfebfbfffadf1aaf6eff1cfafade715cdbcee0a95780f3ce94ec37af",
        "ebf5d53c227071694ddc1be474a426d6031bb943b08f0809404208192e823293d9e1c0000003232a01ac184a2270",
        "a6c90a954bf61d60945e77116a7a18343d3ff45571f069ec53d7ffe86be83311e2efefe9019e7b7e1878cb42f3e2",
        "2375eb95ab4acbdacfc19496a94c1d5cd6ee80d03ff371cd4deb46ab5cf0a2ecc62c6434af97fa35c73070d12e97",
        "89e772d5a25abb28b38551a2ec74ac38801f9bfdc9a5f81e9f7c27e9c05bb802b2ca9e3d9252b2bb0dc6a03db065",
        "8264b520a7bd41af04faa3daf79f88ec68ff34ec92c3335940d05b04fc117c915c9021dc5f22339585fec55f32e6",
        "3bc2cad8a73d46feeddd628723f1b47b3e267980fbaf7eab570641668d1260dd653ae15127450e70eab10b2bbeb8",
        "921efb39e4eb29b0a401302f01e1f6397c8100d384697b7f9b61af4c9979d71be92ba0bd3aeef609977c28d1d950",
        "5011d13c7633adcff76c5741678cadab7792433d2c55f81de454b6d9f8ed5cee17b280adb5f44247946ce66ad50b",
        "b3c5e6e91f9f2ca6b3578441a1492dbd20fb8e6959fe9fa5058066e74834029b87d20738594c5c5bd9bb9738127d",
        "1c460f40d3bf92fe35dfd703429759fd74b293d209a4734ed1824402c812bb2d91da8330b7f2548c524247110ff4",
        "372523e61f0891985a9bef8c702331a0082b76caf5dfd7c8392a2c913001f6d600f625aa3998f77cd6d3371f66b8",
        "af9747d2c98cff1fb9b04f008f0c3e39c2152713f034bb310b0e8a1e4912311ffc8dd3b19d78a3461859f02c0c90",
        "832d2d9bd41978e949f9f3d19d5d173fae041a1b48f22cc7f69711f3d7c202ec998adafc91b79858ee82900c792b",
        "d8fe882fbd14d38fb02a93f678bc1395edc681c6faa11caa3ec0406092f63a6aa7910ead6efd7ef3e2d7df46ede7",
        "3cdeed6c58f6550d3211a2b2a122f5914f065eec65093c850884996237fa50f1339dc94f1f2c96b04febfd0eb52f",
        "a9db4a6f465efa0bf1d79b06e11545c94b83ab29363027c45f5521e5ee8ff0cfd1068cfe8100743c3930239030e6",
        "712794f6867918b36bd0fff4dd5adf635d449b27e5e2d6f67e29cc68939925666ccaf29f606883f6d8a28d7d4ef8",
        "b8f011fef6d59e768fbd057be18bf9dddfb3a86c336e478ea29077ec7d1bf525167cc11b1469da9c57f65652a989",
        "8f0789339d66559d5e7e26eeffc00104319982bd38874421d093dfff4fe3fc7ff7d6ae249f9fa9b90f1ba2515341",
        "d9d9d8083972e9a42da6ba6ba6b67a6e676f762f3e27f3d5bd7521aabcf91440dd0f6d49030213b11b69e0010231",
        "9096528e9843a2467fc7fe9ff3ff7d35ab5e675bbd66f872f19532694018181b009e458f3dc171abce9e8b8c5fe8",
        "b2a32e5e67c6c114c1801d53f31e1e688624731c71983c6cad293683a8482ca423572e000000141001e0a22d57f7",
        "1871fb0ff7aa69f7e9f28c14f600f631909634292f4623d336effa7fdbf7ff9fadf52e47bfd66faaf0f795d052e8",
        "47681f785d404af360ea1285ffc30303abea953125294d1806cf3b93a1f20130d0b8cf0830182319349481805ace",
        "5c0000004d0201d0495f844618c0bcf92ceaab8e9a45511a1975ebf5bfa47d60cb7a892568edaf0f52ae2085812e",
        "7ee0fdf3ff8b270288e1cd9de59f576fbff05fcd623c13d9d6283fcb72d81e3d93b4e2aa010231909636292f4221",
        "d08874a22d08f7ff8f7ff3fe9d4d52e57bfc55e9e1e5a952aa4928048484d815f7d6b71f8b977d7aeba6ba6ba4a6",
        "767759aeff30ea429ca1900e7ed5f5a6e252fa42401c304558863b17b45dcd729418b801043198963448a34c21d2",
        "0d7fe9fb7f3fef7abbc935ebcfbfc6b2b6efa265b59033b3b3b4c13751d2f968743cf03f29f94e8909d521272d85",
        "a856266668c6c4992cd9281a25f78d9149e544b4dc000000140201e10497e18690fed0b01cff41ffc3f91df43700",
        "f231887646212849aa784fff6fe3f7ffe65719e79bd7bfc64637f0f95e426f435d1418c614bd7fca5be97f2e9d59",
        "ceb3ac2e85d0dda2065dbc368750909b4ddb83d24d78b73a8ab9f5f549c0000000110001e0e4fffa2c3880fec501",
        "b8e646acce010031909636292f4441d4aa7dbfd7edff9f1f8efeecd5efdfe0d653cae55f315ade80303035a1c87f",
        "ef465a00108f952475d35d3952e673ae2e27a9014a241ce76c49dc0467518f08b87130e09e010231909652768445",
        "a210e8843a110e8592bff1f9ff4ff78d5d5ddfbfb7af375b7975e238a848018181a1091732ca84971b346678e9ef",
        "97cb8e5f9714553711c788b9f138078e792422a848c3f509bcfe48e3b048bb7d64bcf79933a104a2578000000354",
        "2a01ac304b49c288c910b807b1b6d149622acd9ee42730dd0ca06b7da8503a7a7f93c1d027f920e70f0a25bc206f",
        "39b2ebed78c2b5a81bfcd8b4dbc6ff5ab890c8c26906fea7bd7f2dabbbd4a75a545ba5dfc4830117fffecfb6033d",
        "906b75bec3c74dd8f0d551c91847d75ef8cfcf38af32ed22bf6d16bf80cdea69d9c895ab2495736ec846d455500f",
        "834dcdb1c57088a2d3d10d0c6bba97fc5046dd6db3c6eb650f9225e9d35849948433372c5b15d32466116b4c87c0",
        "faf96f41fff3923cbc802b2de37ee376eb6cae82bdd3c60e4b37c16e555680e9ed15623732b7686f7ba3da3fd4e6",
        "0c7e07e25dedb18b62eed2e10d53a4c316fc2e2457a169514c29ddd401dac5cdea6a4f4614b8871f9f0a51cfbda0",
        "afac1d23f93fb0822f1eb5d5d49c53c2ad3760410ec10cf95ecee966d5ea3e8e2f754d02d93043f90b6aa724998d",
        "ef4005c0e0a4962e94dfb9accac60df4ee854bbdb9474657934eaa4aecaa473ada57a719c45362efe524553fab7a",
        "7c69ddb74add09b8004e712297b9a15da5789aaef9c4baf2af7a07a3d8ee04e0670854fb806e17026db9eee1bd61",
        "0b3a4b864802c8ca180d7b92206b259d2938ad0111c847d60d9393bf93426c0f5b63124fd10694c3cf71f2a22491",
        "1f87c0e1678b3ebc42a452612039ae0dd9103839c6eeca51c65a9fbdd14a44133e8b1854fd9d8678d0950df25705",
        "d95c84e402eaf5a638674aaf79ca10393679793c00d2d6dc5d39ce542aff191ac499615c172a5d0fb8ec2bdd2a3a",
        "39872f8980c037c2adad7ae064440a02b4084a6644e694d959500b4b58259fa77797cf367fcde8f516d79ed95746",
        "93215a11a93b4e0e1d08cae7113e67005cd87076c03ddd84f390826b219442b22c102b54eef59adb66ced79e590c",
        "3521db98ffec9223b76071f84e0312942516b1611a7d1e50335afb8b25b7bc6da63cef73fd901b3f6752ac27467c",
        "046d587bf7740fb6956d0cd5c8dfa0a58c91ee0358a451eb7ae291ae93f77a139316eb4ea4ad4917222ab35c357e",
        "d00a8bf7e88f7e7ffd086cf2f91112fa771527ba57bfa7d31f8af21169b3ef60f383e95786344fd142048ed6f522",
        "0d52b47e6e10ffedb1cf5ac2fdad95ba0cc825ae4c7576adc8d265a7c6afddd46c24abdc118d86d67bdc45e169fc",
        "e314e224bca17155bc88544e395bd425e9a26a2d48c420d000fe31889634589f4821d20858e7f4ffe3fc7fdf5ad5",
        "6aeebd79f138bf9e8f1a54abaa08628b02ee814239568502ee0fe47a0fe4667639544658a5492a0b26ccf3253054",
        "ec9ce5ad107b48152b9a968ab15a6e7d3801003198963450a34242d108b422238effedfa7fcfe35be3aa92f7c6e4",
        "acbc795c149419d8a972da1f58ae09dfbff89dff4ffa6eddbbb6ddb5ab6db6995a96f8f6572cbd3036e899284a28",
        "c90b5a31bdd433006baa094aeee8b5031597c4e948a3cf382e8cce8e000000141201e16225d7f7186bfe80043ebe",
        "de9fc3be86e001043190963420b34223d08874622d0aa77fdffaff9fe6f5a71757f3f5e3ceab6ef9ceaad3150048",
        "484d817d646e7796caf2242424aa59b63d5c233d734ed112b396d5886e906622120a26ea9d171019e2593e17e000",
        "0000141001e146fffd22c388fec025a7dc0fff71724bf000fe3188905221ab4821d108748cacff5ffe3f7fff3d78",
        "d6b538f5bf6f5f12a9e77b845406ea2891df3c3d2fc4eb895f128a2868d45114f2a68e26a138cd0ec305f8b27674",
        "f1297bde68b848aa91af00fe3190965439334241d1a8742aadff7ff5fe7ff2ebbeb57cf5c7bfb732b8ee48b79d52",
        "001875eefc2770fbf9ea422d9a053417af5edbb32d8d8f42cd6d5c71d91a1047f9bc6220861447238480b9d5b43e",
        "08e9a9f6018c23efa18c049f35a7d549b56ad84349b2adc0000000110201d0697e10c61840c28249d0e2dc88ee01",
        "04319944812e8843a954affebfd3f7ffd6f5c49acebf3f7f9fa731e37cd4a0ab0ececec15879f97d7d204cecedf2",
        "872c3b0fc66a84fcc188cb90a531579cee7350a049c00000005a0201d081dff511061840b181fc96fc31e43d506b",
        "885c391e059ba89179a217cda4148b479251fdbe426fdeaede55a93b7e598727a7e21d2ce70627e5b7e4680fde4e",
        "7cbd7e4051c312159670b4d65b6af1077d2488ca62caad47010031a8e91d5baa7ff1ff8faffdb5af8ba7b6f72a5d",
        "2de4bc152a004224a24a0541fae01dd7923b1965ff2a2fb5835e96f2a5061a894788678e0e894cc169ec96f15943",
        "a7b1e9adfd3b3800fe3188766420ab4241d088750aa9ff6fdbf7ff6f3cfb57c7af3cfae3cf7a63cbacc454a903cf",
        "30d50094013a0ac504aa05cc91b02323a8c5edb95a2f5a587e125e247656176c7ed896d1288b5311ccc04bc3c000",
        "0000120201e1e697fd461a40fea101fb7cb9d585c001043190963628b748261ebfafe7ebfefc6fda66b59f6fc7bf",
        "b54db1e151d22ac048484d81d8d3b0ac70e9b2efaf1ad9f1767b1d1f64ff961f5eb97a938ce44b2d7d314385a319",
        "4e615220e9394b0928adc7823084ecc369c0fbd3a43e33ba80837c8e000000160001e1c6fffd22c398fee4602187",
        "dc5f5fff4471f2300102318896517e9443a51dfe9ff8f8ffef79c6a56b75f1f3e4f56f14cae2d4b1f4d7ad056861",
        "b93f6d2c172f5db366cfefc384648c627b1312d1c24dd3f8493409951c201c00f83188764628b754c3fedff1fedf",
        "f39af8de7175cf1aeee923d376a2904e79cc7384fe3d2fb2a5623cdb9c2c2e59c1d010175230966bbcff9a9f2fac",
        "a54461aab2942903b9913fd75719700000002e0201d088bf5fdc43018630bdb2706a8f8701244030888dcb56dded",
        "a8fef97c72ff5e9dce22c656fec6bf2b77051001043190965439af4222d0887442154dffd3edfe3fcf9aeb772373",
        "bf6d666b263c649080181897b436ad721f5cee45ccd130a2d4df46d4dd85eae3a51ca1d5e57b9820259b0d95de60",
        "5f04b091ebaf3d3962acab2634fb65ce0afebcfafb59d04ac83b5f8321a0230e0fcf8001043198963628bf4621d0",
        "88c6bfedff1fedfefd56916f5e79e8ad739ecf19549b81d9d9d8642f1151df14225e0a6d5349348cece8e9a6b487",
        "9f4eac0d0ad4a412a4473e7489d60f6ca8014578d8d51a230648de116bd29e09aa55594045c0012851a0c92d2887",
        "4422d0bd6e6ffa7e3f159c79b934d69772dc92d3ab4c019d40031519151c082d773a4000000a8c3c3db700005387",
        "87bb880061c3c3d6e2001870f0fcdc40030e5c3db7bcf6d0d2267b0ba76aaee00138958ec8f564b6bb25d591e9cf",
        "efe78b9ad5fffc5dffa79eb5d35f53ffa7afbf1c5f1abd7f5ffc79bbb972045e0ea3c31eb986261bcff97ba7fcbf",
        "9cff961f70882208c4044007ee635145141a8a1cb42923df56faaaaaaaaaaaaaaaaaa74da410000c27f13f89fc4f",
        "e3fc43f8ff10fe3fc43f8ff1fe207f1fe3fc40e0011881b470000011876d6f6f760000006c6d7668640000000000",
        "00000000000000000003e80000025800010000010000000000000000000000000100000000000000000000000000",
        "00000100000000000000000000000000004000000000000000000000000000000000000000000000000000000000",
        "00000300000d197472616b0000005c746b6864000000030000000000000000000000010000000000000258000000",
        "00000000000000000000000000000100000000000000000000000000000001000000000000000000000000000040",
        "000000004000000040000000000024656474730000001c656c737400000000000000010000025800000400000100",
        "0000000c916d646961000000206d64686400000000000000000000000000003c000000260055c400000000002d68",
        "646c72000000000000000076696465000000000000000000000000566964656f48616e646c65720000000c3c6d69",
        "6e6600000014766d68640000000100000000000000000000002464696e660000001c647265660000000000000001",
        "0000000c75726c200000000100000bfc7374626c00000a2a73747364000000000000000100000a1a686576310000",
        "00000000000100000000000000000000000000000000004000400048000000480000000000000001154c61766336",
        "322e31312e313030206c696278323635000000000000000000000018ffff00000996687663430101600000009000",
        "000000001ef000fcfdf8f800000f04200001001840010c01ffff01600000030090000003000003001e9590092100",
        "01002842010101600000030090000003000003001ea020810596564924caf0168080000003008000000f04220001",
        "00074401c172b42240270001091c4e0105ffffffffffffffffff172ca2de09b51747dbbb55a4fe7fc2fc4e783236",
        "3520286275696c642032313529202d20342e312b3231312d3965353531613939343a5b57696e646f77735d5b4743",
        "432031352e322e305d5b3634206269745d20386269742b31306269742b3132626974202d20482e3236352f484556",
        "4320636f646563202d20436f7079726967687420323031332d3230313820286329204d756c7469636f7265776172",
        "652c20496e63202d20687474703a2f2f783236352e6f7267202d206f7074696f6e733a2063707569643d31313131",
        "303339206672616d652d746872656164733d31206e756d612d706f6f6c733d3234206e6f2d777070206e6f2d706d",
        "6f6465206e6f2d706d65206e6f2d70736e72206e6f2d7373696d206c6f672d6c6576656c3d302062697464657074",
        "683d3820696e7075742d6373703d31206670733d33302f3120696e7075742d7265733d363478363420696e746572",
        "6c6163653d3020746f74616c2d6672616d65733d30206c6576656c2d6964633d3020686967682d746965723d3120",
        "7568642d62643d30207265663d33206e6f2d616c6c6f772d6e6f6e2d636f6e666f726d616e6365206e6f2d726570",
        "6561742d6865616465727320616e6e657862206e6f2d617564206e6f2d656f62206e6f2d656f73206e6f2d687264",
        "20696e666f20686173683d302074656d706f72616c2d6c61796572733d30206f70656e2d676f70206d696e2d6b65",
        "79696e743d36206b6579696e743d3620676f702d6c6f6f6b61686561643d3020626672616d65733d3220622d6164",
        "6170743d3220622d707972616d696420626672616d652d626961733d302072632d6c6f6f6b61686561643d323020",
        "6c6f6f6b61686561642d736c696365733d30207363656e656375743d30206e6f2d686973742d7363656e65637574",
        "207261646c3d30206e6f2d73706c696365206e6f2d696e7472612d72656672657368206374753d3634206d696e2d",
        "63752d73697a653d38206e6f2d72656374206e6f2d616d70206d61782d74752d73697a653d33322074752d696e74",
        "65722d64657074683d312074752d696e7472612d64657074683d31206c696d69742d74753d302072646f712d6c65",
        "76656c3d302064796e616d69632d72643d302e3030206e6f2d7373696d2d7264207369676e68696465206e6f2d74",
        "736b6970206e722d696e7472613d30206e722d696e7465723d30206e6f2d636f6e73747261696e65642d696e7472",
        "61207374726f6e672d696e7472612d736d6f6f7468696e67206d61782d6d657267653d33206c696d69742d726566",
        "733d31206e6f2d6c696d69742d6d6f646573206d653d31207375626d653d32206d6572616e67653d35372074656d",
        "706f72616c2d6d7670206e6f2d6672616d652d647570206e6f2d686d652077656967687470206e6f2d7765696768",
        "7462206e6f2d616e616c797a652d7372632d70696373206465626c6f636b3d303a302073616f206e6f2d73616f2d",
        "6e6f6e2d6465626c6f636b2072643d332073656c6563746976652d73616f3d34206561726c792d736b6970207273",
        "6b6970206e6f2d666173742d696e747261206e6f2d74736b69702d66617374206e6f2d63752d6c6f73736c657373",
        "20622d696e747261206e6f2d73706c697472642d736b697020726470656e616c74793d30207073792d72643d322e",
        "3030207073792d72646f713d302e3030206e6f2d72642d726566696e65206e6f2d6c6f73736c6573732063627170",
        "6f6666733d3020637271706f6666733d302072633d637266206372663d33322e302071636f6d703d302e36302071",
        "70737465703d342073746174732d77726974653d302073746174732d726561643d30206970726174696f3d312e34",
        "30207062726174696f3d312e33302061712d6d6f64653d322061712d737472656e6774683d312e30302063757472",
        "6565207a6f6e652d636f756e743d30206e6f2d7374726963742d6362722071672d73697a653d3332206e6f2d7263",
        "2d677261696e2071706d61783d36392071706d696e3d30206e6f2d636f6e73742d766276207361723d31206f7665",
        "727363616e3d3020766964656f666f726d61743d352072616e67653d3020636f6c6f727072696d3d32207472616e",
        "736665723d3220636f6c6f726d61747269783d32206368726f6d616c6f633d3020646973706c61792d77696e646f",
        "773d3020636c6c3d302c30206d696e2d6c756d613d30206d61782d6c756d613d323535206c6f67322d6d61782d70",
        "6f632d6c73623d38207675692d74696d696e672d696e666f207675692d6872642d696e666f20736c696365733d31",
        "206e6f2d6f70742d71702d707073206e6f2d6f70742d7265662d6c6973742d6c656e6774682d707073206e6f2d6d",
        "756c74692d706173732d6f70742d727073207363656e656375742d626961733d302e3035206e6f2d6f70742d6375",
        "2d64656c74612d7170206e6f2d61712d6d6f74696f6e206e6f2d6864723130206e6f2d68647231302d6f7074206e",
        "6f2d6468647231302d6f7074206e6f2d6964722d7265636f766572792d73656920616e616c797369732d72657573",
        "652d6c6576656c3d3020616e616c797369732d736176652d72657573652d6c6576656c3d3020616e616c79736973",
        "2d6c6f61642d72657573652d6c6576656c3d30207363616c652d666163746f723d3020726566696e652d696e7472",
        "613d3020726566696e652d696e7465723d3020726566696e652d6d763d3120726566696e652d6374752d64697374",
        "6f7274696f6e3d30206e6f2d6c696d69742d73616f206374752d696e666f3d30206e6f2d6c6f77706173732d6463",
        "7420726566696e652d616e616c797369732d747970653d3020636f70792d7069633d31206d61782d617573697a65",
        "2d666163746f723d312e30206e6f2d64796e616d69632d726566696e65206e6f2d73696e676c652d736569206e6f",
        "2d686576632d6171206e6f2d737674206e6f2d6669656c642071702d61646170746174696f6e2d72616e67653d31",
        "2e3030207363656e656375742d61776172652d71703d30636f6e666f726d616e63652d77696e646f772d6f666673",
        "6574732072696768743d3020626f74746f6d3d30206465636f6465722d6d61782d726174653d30206e6f2d766276",
        "2d6c6976652d6d756c74692d70617373206e6f2d6d63737466206e6f2d73627263206e6f2d6672616d652d726380",
        "0000000a6669656c0100000000107061737000000001000000010000001462747274000000000000983d00000000",
        "0000001873747473000000000000000100000012000002000000001c737473730000000000000003000000010000",
        "00060000000b0000001e7364747000000000201018101820181010182010181010101810000000a0637474730000",
        "00000000001200000001000004000000000100000600000000010000020000000001000006000000000100000200",
        "00000001000006000000000100000200000000010000080000000001000004000000000100000000000000010000",
        "08000000000100000400000000010000000000000001000004000000000100000800000000010000040000000001",
        "00000000000000010000040000000028737473630000000000000002000000010000000200000001000000020000",
        "0001000000010000005c7374737a0000000000000000000000120000029e00000034000000130000005400000018",
        "0000032700000018000000510000001800000015000003580000001800000018000000150000005e000000160000",
        "001a00000032000000547374636f00000000000000110000002c0000038d0000047e00000553000005b50000097b",
        "000009e300000add00000b4200000c060000101a0000108700001158000011b2000012af00001328000013d30000",
        "03997472616b0000005c746b68640000000300000000000000000000000200000000000002580000000000000000",
        "00000001010000000001000000000000000000000000000000010000000000000000000000000000400000000000",
        "00000000000000000024656474730000001c656c7374000000000000000100000258000004000001000000000311",
        "6d646961000000206d6468640000000000000000000000000000bb800000748055c400000000002d68646c720000",
        "000000000000736f756e000000000000000000000000536f756e6448616e646c657200000002bc6d696e66000000",
        "10736d686400000000000000000000002464696e660000001c6472656600000000000000010000000c75726c2000",
        "000001000002807374626c0000007e7374736400000000000000010000006e6d7034610000000000000001000000",
        "00000000000001001000000000bb8000000000003665736473000000000380808025000200048080801740150000",
        "00000081a9000081a90580808005118856e500068080800102000000146274727400000000000081a9000081a900",
        "0000207374747300000000000000020000001d000004000000000100000080000000c47374736300000000000000",
        "0f000000010000000100000001000000020000000200000001000000040000000100000001000000050000000200",
        "00000100000006000000010000000100000007000000020000000100000008000000010000000100000009000000",
        "02000000010000000b00000001000000010000000c00000002000000010000000d00000001000000010000000e00",
        "000002000000010000000f0000000100000001000000100000000200000001000000110000000500000001000000",
        "8c7374737a00000000000000000000001e0000008f000000a30000003b0000003e000000430000004a0000004b00",
        "000054000000500000005b0000004e0000004d0000004e000000610000005500000067000000550000004f000000",
        "6a000000450000004b0000005400000063000000450000004c0000006c0000005f000000560000007e0000000500",
        "0000547374636f0000000000000011000002fe000003a0000004d20000056b000008dc0000099300000a3400000a",
        "f500000b5700000f5e000010320000109f0000116d00001210000012c500001342000014050000001a7367706401",
        "000000726f6c6c0000000200000001ffff0000001c7362677000000000726f6c6c000000010000001e0000000100",
        "00006175647461000000596d657461000000000000002168646c7200000000000000006d6469726170706c000000",
        "0000000000000000002c696c737400000024a9746f6f0000001c6461746100000001000000004c61766636322e33",
        "2e313030",
    );
        const AV_VP9_10_OPUS_WEBM_HEX: &str = concat!(
        "1a45dfa39f4286810142f7810142f2810442f381084282847765626d428781044285810218538067010000000000",
        "2a03114d9b74ba4dbb8b53ab841549a96653ac81a14dbb8b53ab841654ae6b53ac81d64dbb8c53ab841254c36753",
        "ac8201894dbb8c53ab841c53bb6b53ac8229c9ec0100000000000059000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000001549a966b02ad7b1830f42404d808c4c6176663632",
        "2e332e31303057418c4c61766636322e332e31303044898840830000000000001654ae6b40adae01000000000000",
        "3fd7810173c588c21f9e7b671a95609c810022b59c83756e648881008685565f56503983810123e3838401fca055",
        "e090b08140ba81409a810255b08455b98101ae010000000000005cd7810273c58867898b6b67bf457d9c810022b5",
        "9c83756e648881008686415f4f50555356aa83632ea056bb8404c4b400838102e1919f8101b58840e77000000000",
        "006264811063a2934f707573486561640101380180bb00000000001254c36740d973739f63c08067c89945a38745",
        "4e434f44455244878c4c61766636322e332e3130307373da63c08b63c588c21f9e7b671a956067c8a545a387454e",
        "434f4445524487984c61766336322e31312e313030206c69627670782d76703967c8a145a3884455524154494f4e",
        "44879330303a30303a30302e363030303030303030007373d763c08b63c58867898b6b67bf457d67c8a245a38745",
        "4e434f4445524487954c61766336322e31312e313030206c69626f70757367c8a145a3884455524154494f4e4487",
        "9330303a30303a30302e363038303030303030001f43b67558f1e78100a3e3820000807881a75d6c9e99ac000008",
        "0ae05ad5119c443115057b3de67e1cb8f90d59595f21d0ba3aa58e75383c1a181fb9faf16ad9f5d570914f0b381a",
        "fe9843b0b543aaf0596be2f4350e0d0065c40d12e1e1726c418d329138b2c8489480e5a5ea04a345f48100008092",
        "4983420001f801fb021c120e0c380001687cb0fabfc557ddfbc26ea5dadfbc25737b844d7dd1f3fb8b87cc0e0730",
        "fe075ae06e537bef7dfae778196700007fd237c1f1eaa8659e45a70fb10a12411886dccfce3c6af9ab0e40785049",
        "467a60733940a447eba8202f6d7b5e261926ecc6a6c658c4e9ae828868f00d769bcec8da94073d7006d5e2d3fa73",
        "78b6832c8acfc75591342fa302d0110bb4df6d21ffe7e6b361c14427802284ea8dd568ebf689837b2774bd160e15",
        "6b2ada84f3552ac74d9b979727ffa0e4bc3edd091fc44793ffbfdd5c59b2d5f97ffd620c13af594e95ab7933cb1e",
        "968250ce6e84a4432e8f09e0ab3494f18ae2d881d0e3bc6d41c0d4108ede218c45d0474703815fdad2638c29d60d",
        "446fd9b20b6b1bb7dc87084d62fc3696c4c0610e5ba7c7fc2e123f11ea8fe4ce14992477254af106b7ec4a88e4c0",
        "41c3a7f0ead2443a55a3f192d2ba7d24fd24a4aeb4feedcb700919441eb84c2166381f0750d78aaa075170a73b58",
        "8862c28f97c2f4f14e95dfa5b66a6de5ef9d624e6bb20f41b600882ed36cdea80d907dd1296f220815f8a4927ccb",
        "f6a80e3ffbcdaf3c4daa9b69a156268e0ebf3ccefec6489559a83a66b97d999fea0b943f57b81a06472835d2984f",
        "19c239a4341b429c27463af8a09c3e690d2a198e071515e9341075515a6a9199a3388df20534080aa2abde85b75c",
        "4a081f7ebea89f8b955293bfb21032acec25774e596a092f60266a6360c9c5dae17a38dea5ec954ece8f4f0cdb51",
        "4d5ffeda8f6de5f1fcf9ae9570a6bbb8c9c127ebef2a03126f149bdd0bb592842de4b0d9526070fede17a00410f2",
        "550fffb4b14f95ffa24f7e3ddf58ffece1029e1aec3b73ffffd1b0470bd3814cf13bacbee2de96ce15c5f7ab6c35",
        "cb4fa35e20b9a94bc5c42e1118f9c614f9259e1cd0ef91e524176cd5966184b836ad99f101001afb09a215f94296",
        "d67cd866a9b8a9203c2ba1ba2ec8f6050f538635570b4c388226304c914628496e9eaa83e73b84dd93e7bc87fc6e",
        "c10378d2b0db7ca3d1cdbac78cf2f3f89fe4e96754f8208c62da5fd308187ab47c87bc6f941423cad434bda42e1a",
        "26ae79d71aa7684e80fa581433e7100dd00a76d89f10a3c1c102b0912d8ca9c67b08a1947b9bb2a67fe60e6e0ed4",
        "2374576b7c194e23dfc48c98f0de466039dc4c99e158ffeb093f968f40757752f4dffc62ddf4edf7f2fbfff1d96c",
        "8f239afda3f63e28c73e1af3db72dd998ddf175818fdf2e9c6a99e9f9709942ee2ac5178082ce206d6c8b9b70056",
        "4ae792fe30c43ceef388cdc486bfdc1bce01ba15e0a677c7cc8b250a861bf5c20f816c50f2bc2acadc0435471a21",
        "2d274e4babc9c075e02217a1c9f361d27166cda547f3a2b84dfd625adc14b71f5e97da729cf5b0a03f2f2c392fdf",
        "029783c496c2dd0c0c9104f9dc9d96cfc15d803ee0cc76825ff947610d3f8903bbdb11dd5d0764e1d14780508914",
        "5ec68e90ea6d0d3ede3b32578f06268eeddbfa8107f8fe12ebf0f6026fd2b97ae28438aad8226ab34ee0456d96e6",
        "4dfc5bf7d4a377bfbbd19adc14b7c8e509cfc0c1d920148592940f9771db33c61cfc970cf184fc9b78f11ec272c0",
        "11cc2d941817fe0d278b0e737f5eb7107a77f1a8a1b80fcf74e0883a3ee60071e6004eb745763580224a4461b898",
        "f74f12d0e3ccf9642672cd6341a0b4f3def0907561e384645692562e9f14fa9d9278dedffb58ba2861d15f611f88",
        "f4586e698f9d8e94b68ec5cd2430e26290dc6e7c075befe5cc743db6c60aa6dc8b873c9606c51788c33a324ca4b1",
        "06539d504b151999b776fb7358624c1001ae10bb82b070e609db00a9ea805ecb670dc55e671e15af376cec637e21",
        "f4040ae71baa8b49e5706490461325f9510ce983f679086af56a3640897ac3e648db60dbc002dded7c68e6e1e915",
        "de7a8c67272e88bacbbf8aa8587e0e5b39b774ff731fc8de9a0d9b0a6625569855a8c71ba731e6d562f2934327fe",
        "61b292eda5faf07073cb3480f04c11a0fcdb32ecc2f19667f0882b4f079f0944dbdef4e9577bf1a29b95f9c36751",
        "1154bf0b4294ecb75103caf2ffcd6385804897a881edab4990e621e371924a3fc4bb21cb21a221cf5493e7132400",
        "00a3c682001580789f6701e7fc954d4eaa18a719dfe55c59dffb6ea13365f5a8a5490de45777878f0a42d0924691",
        "fd1fd43b703ff7d597a83856825225700bba963c1c0f4f41f789bda340a78100210096004092f0a14800000c7000",
        "007ee2e5839bb5dc7776cf764ea35182bc44606d2421569ab4b04f7a6f3d5e631829bb30478dee210acc1ad7580b",
        "0c4f85183a5988a3e74fe32c64932e8d3426d439044cfb5ccaf31de325f547a3f98f6ec2a737ccd6c1894db2ab92",
        "12cb5d26fb8d9e0bfba81cb743fd5d54e154a380c7b5565e19fc33a600544aebd728e038f95098dc19f668b76c16",
        "1e8c59c433a71d4942571a3350a3bf82002980789ab2df759cfc4b3a457e285a7287c683883b1c472a1628181344",
        "01ffba0f93c2b1e175d8a3fc94d16c4e8171b6f32023a79ff5d6e7f72cdd7c05a3bc82003d80789ab2df759cfc45",
        "edd7339f1363df1013d90fefc0b7a178bc2768b989bf68afc88af0d90732a3c8a1e9d51e26c7dfc50ead776f594b",
        "134ca340b281004300960040929c3050e000037000007f3e4d7b05e37520567cac165f18c2f9b383ca3837abf1eb",
        "27fdd8d5a7c7437ab63b33ed1c37ffc1368b62d2b58340afb6d50b52e19dec982382360d2f660bfd357ebff0d0c1",
        "c832263ac23671a4aedd15c087b7965f1374bed1c0aec63519f6b52cf287cd5534a8c7a5ce6b5cd16ef39ed2cb96",
        "1629f249d8dde04672f29fa0a398555475be708adce1d9b703b8c883692a126d480661fc1dd543ac7084339320a3",
        "bf82005180789ab2df759cfc4933bf4af7252368a68d200175769bed3be7a525aa12043feeebef464c9689205858",
        "7f67f75fbf38defc5697f829a76bf649e504a3c282006580789a8de092bfbbbb40251f6024f5a3e0e9101804e5fd",
        "111327adff70170e95c0976eb67d8fcaf643b3e89224ba4ddb1b310bf9c2414b6ad51b0af2b5154da34089810064",
        "0096004092f0514800000c7000007f827cf1ffffc7b4342e8af543ccb7fd606def6e4c09b7cc379c24727ecf4ddb",
        "58be1bfe225a4b9c87a18b6537288b8177a8962a508ac3d70fbb5907e8aea24dd3654c4f01877b0a0526c7967b67",
        "25cf666f896dea7589fa07d5fcb14fffbe6ad30b67e689c3511aa8c025095a60c2ae3d0e4ffd03fa8f64a3cc8200",
        "7980789a3a9f732dd22def5ea006da13ad2293d1df7d502da10828dab0f4032ce9d3fa3386a1074f80951371c4ae",
        "4ae6a3c1f6a088193ee590c3e40c8c4f6875b9363c1c0ff7894f4104a3410e8100850096004092f0513e00001c76",
        "865ff8e000007fbb9662a0f98102e36a012a34ea136c77b6fe4f8d1a13bfd60af72a39b396c17cf24b0b8452b864",
        "f121fae0adf0dd2d0771b379558d2dc62af629afd2f4959f764411713de51a6ba39e8e22645c9788c5b1575e0e15",
        "14bb2dc545ba8f97f50fb3e83ffd2661024defbd5baadb01b565942e90b5dcd865dbd94699bedb4fd075c5d90d33",
        "38f36071834a093ed935784df2cff16b12564a8936931614e6d31c720e912544be1a6a2c606ca2d425f6f9ef3a1d",
        "760525241a5ae7a07d6d647b4f092adda9f5da473f7e6cc7417615c0e53f6a6feed514413ace518692f5e1e35d12",
        "55d67adc81842e8cabe14c7cc7fe7b54b9f41880bb4576d000a3c682008d80789a3a9f759cfc4b3a458191814e4b",
        "217b01fb86a9e98f4f07cb8f0dd50a20e9ccace7169624e36d2efc52e73f8f760a8b310fbc172756196adff5d6e7",
        "f72cdd7c04a3c98200a180789a3a9f759cfc45edc7cb25ca30b7dc225a13cbacb8b492a81aabb9324ce5d33b593c",
        "478d6e942bc9eb322f2887f5dcc5f655d6ee3aef7e807ccd76150ead774b136f590da340918100a70096004092f0",
        "b14800000c7000007fb85a1ac607fdcc2a87cc5dd57b70b9b345f7de35e7f5cab8b452c30844db95675164e2cf09",
        "5061a5cdbcf2493aebf26c25de8dc9fd064e9277c41142d2f9053dae03af9c308a0e861a894e5540d7fed2068351",
        "2445438cc12c055f7eb72537412db7adda5d93d02e9fc49086ccffda6f39e1da9b74a49f1f20c27322c73e00a3b0",
        "8200b5804899c25f732dd2310ec6e4c423ccae864ab640b3e22fe2b27ab77d37be34000a9651026af72e559abdbd",
        "12c8a3b48200c9804899c25f759cfc49313270b47d6a16cd4cff3db374c2cff6cf32bf2a922e70dcd8e320224839",
        "38601050a36987918840a346088100c880924983420001f801fb031c120e0c380001c07cbf93f3fcdfc5f741eb7f",
        "4def6f4ef4de979af4efaddd31b7bb51643df0d02fdff43f1bf5f4af59d13a56e7dcbe9ba3e88f577640cac0007f",
        "c93e1193c7d5057239bc79920a47ae3546c0fefcbb70bec8f7a52884f2d522535df1b9c3d743a948bf612946fa61",
        "23c835a62d9bfd57a4ca4c47003bfcb935403cf23f45e546944a801f9be9620833002e1fac86611561f7e3ce4833",
        "49da17b227469bea12f2da1f31b100cf4a422be99241aec5075499f300e5fd497314252489a1a7d066e468acc632",
        "659a9b4723af07549064a5f622b0a5d6955a12771754e4f017862d47d616c824388ccd20f5b9f038fd3148b2077a",
        "3d3051133b756d03c655431be2463ac0246cf840aeebe4fc084f551d18f5e71f8e36faa6f0fffbc1a9e73a25a20d",
        "3b46380b992452243e31b57d323cce2772edc369cc9f478e9c848e38e858849f97894381b9d4280f8346074bf7ee",
        "55f3a2a9e41ff97ad28294c9aa619969f80a7a69631a489845ce87ea12459052ade7ae2e76595102a3cf4315edca",
        "a9a76992e9184d8a17f58f8dce5ed4cb0fff70257a917dc31a750b3811703a341793898621d033b0b5287a207d62",
        "c6f29939d9f576da619d7bf5aae04e60dec4b5f5367031f9f94b65c090e4de9f2b1d55d09c3a5cb982a3770e8001",
        "58435cbc14fb8a73290f24438477dca81c9fc7b1b641c747612a972554764cf057f25a0b5df4136e4a2ced58112e",
        "5f95b52bde247edd5efb4b48e375fa5ea65c5854ee7b272d69c56f70fd74fc6d8e4ef134f8133b4e6eded960006e",
        "1e2a0439c2ace73880b2a832fc9b25bd697e0c7b6cffefe40fed05edce2fb2bfe63ffc73d1ecea6c191f7ffff46c",
        "11c2f4e0533c4eeb2fb8b7a5b3857143853db4e4aa980349d130b4dd3d9f117f6f0967a495fff9864053f89c7f51",
        "5c42e493ccd7e7fccf109facf41097341f232d522d1f83bad8d8bfcb999b108bc0b88de3114f7f97c94d8905aecf",
        "e4c2ebf24bdf5466d0f0bd8bf8054420d02e7e493d3ecff44fc8ee249ac10ad6893cbcfe2da7069b788545c0aae1",
        "024291a8e49c5bb90a156d5f438947ee24485ce2566222ca9fc4039cba6e534b017420824a60c6f00176f8dab0dc",
        "dc4b62fa67f066afee7b0166a4a5df64976bae9e6019faa92f39aa4077e9392ce7e83dabb915d66f7ff41c97c3cf",
        "8850fa2eb8bffd4b6e47321d3617fff1d96c8f239afda3f63e28c73e1af40b7e01f88fd679ca7786f34dd27d5858",
        "02dfa72fc301d65da8c9a4a1c7ba5e5caa616fae7ae1ea7c5fdd1b8f22ed8d2bbb1429b4d9ae02cc2b1e0002d542",
        "08bf02748cf36572fa54ca9266189f6449e2c20fdc278f791c571d73d7883316a8092a38874ee4ecf252099ae77e",
        "663c3b2c7a1bcd622b03c784eefa29b1cdc8a1170f44810a7b8579562efdc1a557113b735b7ec3c90f99a8a4715c",
        "12de20c5f9c03a6a9f8450f1b1f0752001e52bd917876bd8c226469091cd257d64bcab319b6c5097388a723ce53a",
        "6f524a893b6f85e263ede0f5b700bf2bde458f2f103ea1c721c4fc57543f12554037b908d5b59f28939c76cb1188",
        "58f0fe320bf82be5ffdf4bd0ec950f869abd0d65574c3b914dd6ff4322ecfca9c773be34dd5e478f0141a5e9ca78",
        "fd50559b96e7ab3b8d7c51306a6bfd71c5340b85787e59bcd6a2c76c3e7f79a1a1d6c2e9e81ba32c90b353d0cfd1",
        "248bbdf67af5200445d1c65ad7e83c13f1122e4789c4ec6a7c0424747406e852edea5dbec77c7ca7c7017e25c7d4",
        "61152d8fe794c02860e201820e6c2f3c4f9bfac19bb4fab36bb7bb13427cb46ae50aefe57174ba88a54dc954bca6",
        "46e3929c654c171dfa917b7d659a9ccec25ac6fcd6cfadb9af8097094261940eeef2ae9c19406f1e5c18b3a5e8a3",
        "d612c5a6c9802a067fa6c57f058791e0a7a2bc94787b01262be873a844a76fdb935129272d26e5a33072f6426ed8",
        "dd4f0582721cd0a229740a34ed7cd39c49da97b04a29cbc0d43046b9e9a2a69ad5c01ff0bdb723a3d6a0956c0fe4",
        "b5ce7609e38a94eb24ce492ea115a1245ddd6faf19a913610ce7fb5e21d94b4c05765f1e65ffb2798db8bf9241e5",
        "60f4e6628147ddd37f8665e375a1df301261d8eac9152c5805544f9bb3c075c57be7d281a78900a3b78200dd8048",
        "99c25f732dd2314a227a1f57fd88a7782659eda0a426a2e69fab6ad2abe774d9eba6b96b9ce4e8879332022f6d54",
        "f592ae80a340a28100e90096004092f1514800000c7000007f1f0d089066e5e86c9d7a4828bdc6adb9013aa26853",
        "f68f10672697ea08a93382765bf92aa1e5de71181b70bce8b78fa5d7d10694c01f0a7935fcd4d296189a6d68f38e",
        "fc2b959ffb1340efc57919895475c7a975a701c222f0f705090b798250a9728836173ad252ef623f5a6ea33dddb8",
        "17342e8b35dcd12e751062a315e417976c7074a48d40529a0217039dd38c00a3b68200f18048994a1f732dd2333a",
        "38727df41b61a6f0e77da6c499ceee0e7ec591e1e583461fc6e3a389b390641aa0b8b150be2d858c5ca3b2820105",
        "8048994a1f732dd23149106b387cf86c65cbc5d7a40e1cdd954472a0de331ca56e27ef8ce1d708b906dfdb9d80a3",
        "81a3413081010b0096004092f0a13380000c7000007f4fffe982e4076827654afb1e5a1a3fa6bb1be0ced83db270",
        "b3f0343cf25e0becc55395476ddce46ba88fc88c2956039a5303926d823f810ae653ec615222c86dbc66f7db6503",
        "3fe580fb32618bb31537270cab798224807e10e29c2d6a529cbbb1f908ef598896ef2f7b743eb378117c75fc3ab9",
        "1ab11775012b11e92ade43b37f57ad114c70064c2a4e2ad8acb5bf3dbe7bd0979c35455b7684fcb80fc748786178",
        "d41255081542b454202fff32f6a4ab4cbdf438f318a3b77f2e037a5e482dd9960fec28767c02c435ec161643c434",
        "d1eac3138fae41029bd0e7068656f290d1d8401396479e9078fe286f98474398d3808fee04d956dbf64a6a9c0537",
        "5a60c98a1b86682428b117b2673536bde837afe331cae6c1245f6b7e75dae800a3b98201198048994a1f732dd231",
        "33b29e4f85a94faec7715d0db2ccd32883cb3fe5c181bbce39a0d1a8833a604fb78567f76bd33d1b552b7fde30a3",
        "b882012d8048994a1f759cfc493132751918e58cbe99fc4c34f83f76af7c893be6ebd36f8bd62e35e01a5c95972f",
        "aa9b1c2975b673dc052fa0a3409b81012c0096004092f07148000014702cb000007f1f2c7aa253a16bf830addd31",
        "841df136328cdd9c473f0c3067d42869487e25aa21c7ff1d0fedbea230841f9367daf909f1e97d65791b79e8298e",
        "592c9e4173d179e4214eaa19cae7a8b3dccbd0983f4586a00913b33d721a277a44ff1639e7fe9eeaa73945b6a901",
        "a5a6271bb2f1916ebd7d71e136c3757b476a1b86daa020f967c06cb738308ea3b48201418048994a1f732dd22def",
        "4d3595333c6df058247adba6d57ad74e41466538740dd305015ad1658cfe39754aabac27b5cd48a340e281014d00",
        "96004092f0d14380000c7000007f1f484111a4328fca70ee4672e5ed1b704d23947cf3549a1caf264defa44cd3d7",
        "f77e4d1bbc1495d04bacea1e74b121ca2361fe931be5ce51f6f3e7d2fd5c4b343900de5dee306c9c936bb28cfb04",
        "2681014d9f2ea3f389ab9b40bef12a0d9f5f2d590716c10e7ad5099b438e9717238a84210bebd74ac709d41bb0a9",
        "f3be1c53778777983f6896c15a24ff70ff90c6980ec18fbab4626ae4893abd4896c5d74027a04e6018849f63b143",
        "f7b2e0631f4911987b9936b4a21e459c1d2589ef4fbe8268abf0a1a4cf7f2ff535258844ae50a3d3820155804899",
        "4a1f732dd233551bf4d0f9b48d2cf7bb106ba20e3971857a7cd7e2fad4d642dfc72e7ed7f29d789dfb396f6b6198",
        "80650ba4ed8878386f46de14c3696d4046cf5f0f9a2458751efb8db5bf9da3a3d482016980b8ac7dbae2cfc841c5",
        "05df849e8b82e36d0a63b6750aab01cd001fd8bb8349f6da4303714d77c5ef14dd246965547691823051eac27bb2",
        "f03b9cfe5acdbe61c72a4424eb615647d463c45391eee321eea340b581016f0096004092f0d14800000c7000007d",
        "d45fc49c819e2482a00238dc006b598a5c8d7392cbef2dd0baa1fcaee5d2d491ae06f9984af1f45152370243a509",
        "af869ea76223244815fd301387e775208c79f385b7a9fc705f736600c9517ed88ba2d5ef1a1194ce2532336f1e6f",
        "2b0df5f493375e7e30853832d1c4880fc9ed5d559154f6f694c130d8fefca8e120a2a0d60082d377e735cc53a2dc",
        "c6b5625608a425e523ba248f0539762ff8ddbd4c7ed30408e0a3d282017d80b8b1a1f28756398bc9a8432d708637",
        "cf48da042ba06425417ab44b9dbab5ab4d4a6bd093553f6cb8677402c6545f1ab0148b01c0733b3431fccc82a4f7",
        "9515d6a5b9a689b556c927b8313260d9ee1f43b6754e64e7820191a3d282000080b8b066f13f6a48e5e05cd4ca74",
        "97a5ab3c350e42b683c4cb595167a4eaaa859cbcb9585e3fb0cb4a3f721f561c3e6fcf2304de89dc3cd98d2b2d5a",
        "2da142093d69607fe37f69997118a6f8c4e7eea3469681ffff80924983420001f801fb021c120e0c380001c87cb0",
        "fa9fc7f1ac75c037edd4bc77759d760e066ebddb10bf7fd07adf51eb7d5fcaec3db3f57c9f57e9fd2746f4deafd3",
        "e85f5389fd482264007fc93e0be86a0dd263d9ec2b6df991afb2350b62f897d43a7f6d78710ef060986fd2f12ba2",
        "03a4949fb3faa3f55049e339cb2643b609f3d177240ae83d519cb8d85c48d043287157c5ba25fba39294b4c624f6",
        "49cb4448051649910b5644c42aa49874243667a5863494ed1eb5d42e97d1a4712eb1750fcee64e9aa0f114983290",
        "91b2604ca8894e1b9bd2a71e5b0d686ed7d8fc73fb71e9f71bfdc5fe57f491ae130c1ccffffd76007a33d47a8a18",
        "7c57a35d0c275873690f57ed270dc3c1073b7f79cde51304ca094c556201cc3d83f8f3379b3753967dc0d14b27ef",
        "aba904efcf2343e326abbec1c38f9e0e91b6962c4430c83a0a5ebf416ab0f90aaa2a8634209736409d27f6ada443",
        "cca681d8e643470c0c551788cfd6f3c4d2ac7c644bd294be7aca510cd1140b3f151496e688f1af27af85129ff816",
        "3587d853266f989eb6d611ab7502e09e98327d8d51ddea4f4dcc4c4f2aa7339e4cf180a25006a5f22859a8bd8055",
        "9f822610798efc74ba918c66cea71634354b2d1f7c472b3f471803823ce833bfc338c98ff0fae73bd1423954cc8c",
        "f019303fe2c8818ec2e65430751e798135894c36814650dadbb0e7fcb66b4938e14f2f8c76f5e089f838ef932bc8",
        "027a22fbf2a415c8d6f0c368e20a077b1699a2f2a6ffb1679f9bcdc0aac5788205bc85cc338d8725d96334b988d7",
        "b047b8f8ab89739f01df6af2ed5dcc3b764e8673d343d232ed1fa609ab3862648833e16d1650b2b418dfd95c3d85",
        "74788e5bbe3bf7dbaf7849dc7a9d90fd394b72fff7f207f682f6e717d95ff31ffe39e8f675360c8fbffffa3608e1",
        "7a70299e277597dc5bd2d9c2b85ef96c82eb87e89d8c30c2be14cb06471bea9ede8a835e2cb2b50b66f5de1b8d88",
        "38935ea87dfc23073961447b06b32b7b04a3431cc7d0adf093460a13923da37a789ff408137a90f584ddd34082d2",
        "f810f68beb63c34fded3676c2681864510564a01ac956b0b2bcbc2a14d970ce9b74a658991275a9b365bec7f1078",
        "0dd0f71100e37ca0a11e2a4cea724e04dd83f0fc0fa00da7d63c240a3d5898ef849831bd5e4f7faf3ff0719fc9a2",
        "8c7d352331c6aae85c659656026dde99df52b2d58b23a95925d243b94943a2c1a0e24b2cdeffe8392f879f10a1f4",
        "5d717ffa96dc8e643a6c2fffe3b2d91e4735fb47ec7c518e7c35e7e4ea721b22a64a307be0a6d294f900409be87f",
        "ff4fbfb682965153f169b67e5e3a38313515f1d5b85c0a0d119ed3f8034c2b0c6f9fe1a52773121c47cf7dd6fca9",
        "a68d0c46e7e7c66071709fabbb68e9126f113c4ea2eed9126487357bbcd40e6bb66e0f9b7db8250b11059a0486dc",
        "d7692cbd8115179e611ad2333ff625c26edabf5127be154bf2a779d0f671cc36f360a8adf67da7045960629d466c",
        "b65ec883fb55f8043eac5df5797182c38c3acbf34ea9af0470915a023ce0f283251850d32e93c4854cb9bdf6dc8d",
        "35811cb3460d849ef6fc40db84bc7cc3da7b31d873230d40a6b78909c2b15ac6747d7b44d2ebccb5fcad8e40f687",
        "7198a728bfee22f2c0b42ec39dcd4206d25c178a9fd1fdea1e7feaab8fe34884ebe1f962c9c05a75e40e0f395bad",
        "fe865f51409ea912148742f092829ce3ada7e97d6b50735313696caeb06878dde3eacd7201a8275f9290fb08a377",
        "a9f413ae3f32b67bbd0adb26a3b9ff22039981857a23279444aec673bcbc60b68331eb75a3b58867ef1024bd2636",
        "a2e5bbfd5013fe9ceff87419ffa50aaa68afd91a5b57d0357c1704ab5b6809668ad02cc7b1a91b4e8b4f12b18580",
        "fcf503f929eb4f0f7f34f2a97a3e2e456fcec11dbdc97f996e42a8add973e65187df7174c0bf129053922465bec0",
        "ab38dc5a7b0df1111bf8754848d302af4128876bb80ed6d18b784a5304b0fa7f09d8ceaf9b55a0b6c9c2e80d2e22",
        "15a9848194e13b144b4d82be98073b8c27a5076b3a0502544739e37680bf66a2e4a8bace249449a7ab6a73ffc32b",
        "d9be088aa7d6cfc5da38a6b10fa462b7e5ca6dedbeea4acbea205a474e1b9d35e368915255cfeae50d43209a877f",
        "9b427495006a64b7dbda0cdd0d994258a83a4d9ec61cd5c0d1ef3f09608df8b354600ebf66567a0dc4d43aa88cb1",
        "72d2ca227929795084c76d1eaa83ae3cf5f2a3f49a09862489582aea8a8b1040ed3ebb7f123740513a42baefb42b",
        "32ca7cf4b0aa35800f3470b1eb42dbc3a843c09beecc0c4129115d17baffe83130080db53280751aca5a5c66ddb0",
        "0b97f5f83800a3d282001480b8afe91a1c8f8d37ed3db7149acc2aa62e6f2560d38d2eee2e7144ad19ef18c14ea3",
        "446c17312ca69a9b46b6d7a31847c15b4a3af23cc02ce2dd7de55a7347016b2c4fc6be0af9170d90d7f6f3eea340",
        "828100200096004092f0014800000c0000007b5ba2929420382611639ba235bab5880b4ff92e76521886e45d63c0",
        "73182b35f0285d26a5c7c4b2c753b69b70f70ed5257e02ee3e6606df2b3554e21c4096393b983ae3ca8b97ec745e",
        "99216b2a9e8a069fefd7669370e2149fe3234f65ec3126efc3eb714cd3e983e63d84f7841e2c80a3d282002880b8",
        "b04dcf364646ba6f62b8692507cbf8fb93b4c4b620ef3f5fdb27efa53eca01a1aeb53436dd2749f12574a426b2a7",
        "efdcb9cbe3602465dc6edf68de1f8976cfbda4b2418a5f7da93b52b438abeea3d282003c80b8aca7b5a92985ede7",
        "c6b48ef92b87bc27aee85fd1283c3290549f4c05917ba1565f18d21d619e9231a42a1b2d21c6be1526f35ac48c34",
        "b9b98bb2b979124cbe7f606fb8ada9d975e11008588feea340c381004200960040929c3850e000037000007fe717",
        "805037263ecff0209f22f3da007ca1ec12951e76beb14aa2f595e348122c87777e44a9f85cf849dbd74395124982",
        "861a048546b49eb1c3f3f11dc6e544ac74e334b8e417b276c3de506f0b806eedec74f11dc808a6727e8e28d9731c",
        "dd9b13a9b71db5ab66affb5830cfd08b97ac4e59cf496f8b82b8b7cfc179578c3c3447d71687eacbe43860ef04bf",
        "f7fda8ba6032d5c63cf7e222ba700a2e564cbb682fa734dcd829d0aa6ccb7a0e48e88bd880a3d282005080b8afe9",
        "18c0986a5389a199f44a6d18e5a2c62c487a1c353553b6af41c3bc9c1e681c3d322306d6feda01632a2fb8f3dfb4",
        "7001c0733b3414fcc892a4f79515d6a5b9a689b556c920d5a13bd43beea3d482006480b8b066f13f6a48e5e05cd4",
        "ca7497a48f0709a00fa30b3567564d5aa27395f039a3c26c3a87655cd09922f9b36438416d88e4609bd13b8491cb",
        "d9d893e31faaf50f0cb2c0ffb0ded332e238a6f8c4e7eea3408c8100630096004092f1214800000c7000007f1e6d",
        "23835065f5f8502dc20cb2f0ee1c146399e44002ce10ed1410cd6d3eefd94618713de49e7f8faf3bc27e7fc48401",
        "d66808b9d16e508e0700bfa57a8d6d6b15e5fd91066f92238f45f8cd6048dfee370ca2de88f7758adac3f466a20e",
        "b9648ff371ef4afcea00d901d183f259ed4a0db30926cc44bf2617f4a3d582007880b8afe91a1c8f8d37ed3db714",
        "9acc2aa5e1bd08542a13d3995b764bd8a0f515db88b4fcfcb1bf205f7c2e3ce673b5942426a4d46818fea9548265",
        "380bce36e7de55a68799e8f6df0d6db22e0d90d7f6f3eea341358100840096004092f0713380000c7000007dae80",
        "9f968641f0a38aed397f91d560bec494a45973f1c25ffad9149f91c1d96b402914180970b46da9d132f4de337da7",
        "059ad75d5da8e319c994af20265f63cfefaeaa9971fc4d90d91dea63009c7813662b05946bf3f32391b76f71cba9",
        "94e96205d5d9f83c63f270671c65ff12e2f69978d32dffe66f4c6c0f2fdd5d3462b1333456fa7655636b5a38638e",
        "ef43140d002b765f2413eb6ae80b6e4a6ebbb4452ae9cdc508a948c98dd84470a83e4eb9ba447582b2a9dfc65005",
        "82f8f868723d7555194a31fdbaa2b9176d2cf61452e465cfe66960fdd9237940e1af5c736a5d983e0eda69985127",
        "71c258d07e7e1c81f7bea448ddd176c3b9482ef8d9661a58741f0a1026732ee43f2444d29d1316d8301800fcc5ba",
        "707fc0b9f5e4a3e1be5dd1b000a3d582008c80b8b04dcf364646ba6f62b8692507cc2229b38008ab3f1157ae2a3f",
        "aaba485323886935d8724ebf6f3fea2c4ae7cbef5c3fee3a48cab1f62590731390ed01a3fb06ed9f56c8ea8314be",
        "fb527b52b4392beea3d68200a080b8aca7b5a92985ede7c6b48ef92b878add0883090d90d2992dd0e45226c13473",
        "e4db515efd05a868cd1bbc414941e3273aa35a43e139971c56ed181b1df4d608b88d32f8198fae8597b032ebd110",
        "08588feea340d48100a60096004092f1114800000c7000007f1e35f40c371510bfe0ea86065cd9bc1d2118b1d863",
        "186f214a4c2c6608403de24219f142a5dbc559b911751aa105b22b16142e058e9efa11504caef9495b009e5dcc96",
        "62fe50a71b3188b3a03cd00ab2efe506a66d8839e477c0dd51cd2b1f261d84655c787fdcf5a252a5bcaaa9b69308",
        "3dac038b7a7432cf177fd63064126e9849db9b5a5ed9a2c7398f72bc51d76cc3ee87d2ba8af03fc3b9e7b57bf197",
        "060db7a7eea7c2799a81f7bed494671753f473e20be9b85fbaaacb2372e7c810885000a3d78200b480b8afe918c0",
        "986a5389a199f44a6d179c5968b3de90c3b4b43b6988e205ef98eb64b9fcd848cd643ce8c204c105f5a091695b80",
        "0688dc1c86dcca14d94b7da96730dd924951beb9647e76d0a4832b426fb43beea04082a1f98200c800d8b5379ae4",
        "d5d700d5ef347615e2715eba7f2fa82b5173c1417ab5f9697bfe49999c22653f7e0b7db342cf4314a71c4d6afc7c",
        "08e3090448a6c5607a5afef151014407413fcaea328b38c138a7c9f0d79e8e884770bef910a4a7afba38537f2783",
        "b3694f73b79207724697e98c95b0a918fee590ac75a28400cdfe601c53bb6bb5bb8fb38100b78af78101f1820268",
        "f08168bb90b381c8b78bf78101f1820268f0820c84bb90b3820190b78af78101f1821b5ff08158",
    );
        const AV_AV1_OPUS_WEBM_HEX: &str = concat!(
        "1a45dfa39f4286810142f7810142f2810442f381084282847765626d428781044285810218538067010000000000",
        "1cf4114d9b74ba4dbb8b53ab841549a96653ac81a14dbb8b53ab841654ae6b53ac81d64dbb8c53ab841254c36753",
        "ac82037a4dbb8c53ab841c53bb6b53ac821cb9ec0100000000000059000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000001549a966b02ad7b1830f42404d808c4c6176663632",
        "2e332e31303057418c4c61766636322e332e31303044898840830000000000001654ae6b429eae01000000000002",
        "30d7810173c58868ba7124d8d197f59c810022b59c83756e648881008685565f41563183810123e3838401fca055",
        "e090b08140ba81409a810255b08455b9810163a29081000c000a0a00000002afff9b5f2008ec01000000000001d5",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000ae010000000000005cd7810273c588009b89b9fce3e6839c810022b59c83756e6488810086",
        "86415f4f50555356aa83632ea056bb8404c4b400838102e1919f8101b58840e77000000000006264811063a2934f",
        "707573486561640101380180bb00000000001254c36740d973739f63c08067c89945a387454e434f44455244878c",
        "4c61766636322e332e3130307373da63c08b63c58868ba7124d8d197f567c8a545a387454e434f4445524487984c",
        "61766336322e31312e313030206c6962616f6d2d61763167c8a145a3884455524154494f4e44879330303a30303a",
        "30302e363030303030303030007373d763c08b63c588009b89b9fce3e68367c8a245a387454e434f444552448795",
        "4c61766336322e31312e313030206c69626f70757367c8a145a3884455524154494f4e44879330303a30303a3030",
        "2e363038303030303030001f43b675585ae78100a3e3820000807881a75d6c9e99ac0000080ae05ad5119c443115",
        "057b3de67e1cb8f90d59595f21d0ba3aa58e75383c1a181fb9faf16ad9f5d570914f0b381afe9843b0b543aaf059",
        "6be2f4350e0d0065c40d12e1e1726c418d329138b2c8489480e5a5ea04a3426c810000800a0a00000002afff9b5f",
        "200832d9041400302016594a0a020adb71c1221428a83c3dbccacc8cad31763d881a047d372f417e890657097d3e",
        "09a32c0aba2cfc7cf20cef9c7d20358fd01d522340aec053d582debceecad7d2a7fd2c3c58c684392b31950b3ab2",
        "a196dc09c53694ec3c3189f50b2501bfc832db1c50251e76b253c4adbb503e8175ba5d55a4ed030e7d1871dca0f7",
        "0f26f5b62d9cc761e02f9ab888f655dd62ea6f8ff18be2f774529b1284fb5fbb9953f793816da0fbee3e78420bce",
        "7c5c31e5603fef156a0965ed2380225f9dcc6a42ad1a8d2090cc2d6e2586a68e740e4f70070666e7763da5e0a26b",
        "ca7fc82cf5201a3526e2729eacf1b12100548855381ec525fb15d89aaf1b090490fdb8ad8a80ef9b8872ce479315",
        "266417eec81c5cdbbb34c07f36a8031632e4f4a2cac3976adc254c95753b1afd92239899c556c07aefd3ad63b754",
        "6bb8b749361543bfb15377213f8b0c60059f45c9386e7e06980e475bf3467949b3562d6015a5756b314a1c5c11da",
        "47a859d63c5f8774966b3664fd52e2e9f1337317fc144b4c431727137d464ab830b7410131eea9037f8affb73a5e",
        "b6bd3db7f6fd14699feef84fa2151984697f81eb31ea91bf9fee140c49171df001982e377127c001155f57df2fa0",
        "e9b8b9341b1cc145dc80273e7ae37861ec5244ecff7a6cf31e1d24041fea752f300dfcc0f2854a945865d8cfe57c",
        "04b8a9d5e6ddf4873fb7e0e314cdb2c3d4032f883f659b135739fbd72be173d733a717167e8750a0dce017025f06",
        "1e91cbcf83be4548d05150ccb4de27965e8c1cdb379043953e036ac48bfc04e8e0bd4c05d40d1e3f1499fa942d1c",
        "1333981044c73170a3c682001580789f6701e7fc954d4eaa18a719dfe55c59dffb6ea13365f5a8a5490de4577787",
        "8f0a42d0924691fd1fd43b703ff7d597a83856825225700bba963c1c0f4f41f789bda341a18100210032c8012102",
        "f020000001b1e01658c50a2cb08000dd8a8812b64e0efc9802dd5b9d3f905f19b1a69a8eafe84b05c6525bb2e897",
        "a57bb62a3cd8af2983c1b03bcb663f864624f883fb057759824d2ae2cb9ec989481340f5c3be1a323a408ddc3347",
        "54105ffbb942483a465f9a4b8f6e46f05081e3c35c0006e173bccba2acf7e5fe7e5ef7463d283389b8192e013d05",
        "31ca622c637ef001943ddf70f5c3ae841ee9effef4b8a772173ecc7db338c54560f4a6ec3bc90388a46398f8eda5",
        "c307ef9e2018aff469dc89d2e488327b29017040000041b2c00618c70a2c09c000db2ce26bb9e4886a4f6a2b9321",
        "5e9ff977e5907dd46fa56e70579b2b9a8e379b542262de69ec66637e07a014e83983082a1362543423f83f1ff9ad",
        "946afe3e1e9de1a27ece18d88350ee0182fab6d03f8a6e8ac7ecb2c08a9b318503f688ed7de4aface149ee4b22b9",
        "b032533201e10000408367c01c7392145c138000d0b7493715ed0d6dca6ae0bea57b124f2fc7970a480df56c6114",
        "eed6388a896b4e46e073e2f02f0d8780eca38226f362b01f1b059a65af80c0f2a282ca270ef31e40a3bf82002980",
        "789ab2df759cfc4b3a457e285a7287c683883b1c472a162818134401ffba0f93c2b1e175d8a3fc94d16c4e8171b6",
        "f32023a79ff5d6e7f72cdd7c05a3bc82003d80789ab2df759cfc45edd7339f1363df1013d90fefc0b7a178bc2768",
        "b989bf68afc88af0d90732a3c8a1e9d51e26c7dfc50ead776f594b134ca387810043001a01a8a3bf82005180789a",
        "b2df759cfc4933bf4af7252368a68d200175769bed3be7a525aa12043feeebef464c96892058587f67f75fbf38de",
        "fc5697f829a76bf649e504a3c282006580789a8de092bfbbbb40251f6024f5a3e0e9101804e5fd111327adff7017",
        "0e95c0976eb67d8fcaf643b3e89224ba4ddb1b310bf9c2414b6ad51b0af2b5154da3e981006400326332032204c0",
        "008367c01c718e1459738000ddb1319e991610619d5b9fba7aac4f56d5d41f25d015d083d2a7869c05cf5a75c8b6",
        "bd37a39b3db72696019091de0bd8b83dd755bedae71db9a4faf9c667118d2c2b4edd47a935e1e700856639196d61",
        "681da3cc82007980789a3a9f732dd22def5ea006da13ad2293d1df7d502da10828dab0f4032ce9d3fa3386a1074f",
        "80951371c4ae4ae6a3c1f6a088193ee590c3e40c8c4f6875b9363c1c0ff7894f4104a3da81008500325432040408",
        "9800836800000140173800d88ecbdb2c8a1db663f497f110fb9d311b6624ec847b325e3d43862ebe7d68a09066aa",
        "f3614c20298d83ede6c456d40511b98e60e03d1de5aca5a19f9b9362199eb3288c9aa3c682008d80789a3a9f759c",
        "fc4b3a458191814e4b217b01fb86a9e98f4f07cb8f0dd50a20e9ccace7169624e36d2efc52e73f8f760a8b310fbc",
        "172756196adff5d6e7f72cdd7c04a3c98200a180789a3a9f759cfc45edc7cb25ca30b7dc225a13cbacb8b492a81a",
        "abb9324ce5d33b593c478d6e942bc9eb322f2887f5dcc5f655d6ee3aef7e807ccd76150ead774b136f590da39681",
        "00a70032103205000b10608368000001400010008da3b08200b5804899c25f732dd2310ec6e4c423ccae864ab640",
        "b3e22fe2b27ab77d37be34000a9651026af72e559abdbd12c8a3b48200c9804899c25f759cfc49313270b47d6a16",
        "cd4cff3db374c2cff6cf32bf2a922e70dcd8e32022483938601050a36987918840a3428a8100c8800a0a00000002",
        "afff9b5f200832f70414002fc00c31c609020adb71a443c1871fab6a24351c2b326e07ef995f5eb43c18d3892f3e",
        "7499461c0bb4d31eaf78299b39ae51f12e090d1490900796f3b72b2345271248acb7b25204e8f501e57f42539057",
        "037e33257f5761840cb04f88a84b2801b55cc67398122baa1ed6e43aade3cd2b046b66641e3cfcdf5826f2df3fea",
        "b592f6d8f6b41d0bde04e9d1769c4b6cd41166c5b8f31dd7d045f11dcdf8929fc44861ad408d06668206f50764b4",
        "e3da59397cc36fb468d258d04e49b1b6e299e1e594fa563bcd2090d6d1eb89055684f331532c413fc74069933a5d",
        "28dc80e7a4e520c3f6dcf9016efe47e26571be7e91694dddce8dd4e7ed8560263cb88fd5ca85fb58c8c4ed970260",
        "d2685ee525d311b0d41ea5125d80384b5918e8fa33113df4a5354c58509a5d371d1ff776a4e05668a45634d171fb",
        "9fcb38fe7c47bec3bb6721132f928fe78d255dc525dd1ff398e9cdf7d0844e5e68feb9ecc6ad0603d4df31ac526d",
        "0b92e8140906056e3105d082f2563cea786acf8a2ffe65b6ca2730faa7062e121b68b5bd32db7a37c05630f05809",
        "a5040e414989b609631b0b70d787d56b413846c5a3f21eda92fa76790e94ac1f3dca382e4a69b8be304880e1735f",
        "c90ebf49f7fc0d43af4c02ca0f7b44ba1141348ea572698c9054b905c4b04c8d548f663d328e8d1ae5a91bd8c3c5",
        "d536258e24cb4b8aa2a1ebff8951d8f7e16ac12601c0caa748cb0eca6c534e6272cc01c78bea9c943e20fd5d23d7",
        "b029ad2c3a3ab68f7a8430294a69151963dd263ae819317de606394be540ef674ee903f34f24549e547c3ebf8f8e",
        "c293976dd1c7cb6e78253eec2e54af2a814bb81f6f3faada75c7443e4e1d334a3bc0845f8a3db8543ecca3b78200",
        "dd804899c25f732dd2314a227a1f57fd88a7782659eda0a426a2e69fab6ad2abe774d9eba6b96b9ce4e887933202",
        "2f6d54f592ae80a341a08100e90032ba012902f020000001b3401c71440a02ba8000d8b95e8fdf917e2d6319a7c9",
        "d235d8f81a3429bd6c253835ca36552857646dcef9ea5fa5fde7cb1e4eb0a8a63e2bce4854a522abbe30a355f1df",
        "83e8d0f58ab9cab41e5220482803f444ed9773bece2ba40e0161a6f743e2a6249d76bc69a94e61f8a858e411bd8b",
        "8d10bb7d2089745a19e00aa365655213b77d70b2f2ca93924d6eba81ac47a6bc325c41be6f628653e60e7a0c02aa",
        "5a6487690bebad63cfd2fe872d7195b5ef411232800129017040000041b3401c70c60a02034000d0ac6c5924cc57",
        "f310597c4cadb70c15df8ac3ce30292f0c0250a19d037547260378a59999b093a0de0602683d431772671713e7f6",
        "24acaf2fa8c93377735caa7fa19459b2d43f9fa2ff2153749129d6f6541d7c74d9edd9fb34218432d6f5e17306af",
        "3e31b70da6905a4b4c4162d4325a3201e10000408368001862981404138000d0b9410209345164f0cff09720d7ad",
        "b48c05a4f90a8c8c5adad80052eb5f802c0f361370b44ebb85b00aede8d4ce0758e8fba43d7cab674146f3870f92",
        "c28991926923a4877db4b140a3b68200f18048994a1f732dd2333a38727df41b61a6f0e77da6c499ceee0e7ec591",
        "e1e583461fc6e3a389b390641aa0b8b150be2d858c5ca3b28201058048994a1f732dd23149106b387cf86c65cbc5",
        "d7a40e1cdd954472a0de331ca56e27ef8ce1d708b906dfdb9d80a381a38781010b001a01a8a3b98201198048994a",
        "1f732dd23133b29e4f85a94faec7715d0db2ccd32883cb3fe5c181bbce39a0d1a8833a604fb78567f76bd33d1b55",
        "2b7fde30a3b882012d8048994a1f759cfc493132751918e58cbe99fc4c34f83f76af7c893be6ebd36f8bd62e35e0",
        "1a5c95972faa9b1c2975b673dc052fa0a3f881012c00327232032204c00083664018629b1405638000db22c1dcce",
        "e710537c64849335f836a616154e85e5e1a3939ccb6fcf4a6cef5fce0cdfa5c2108f01982215a0aec93abf285844",
        "cb3ee0ce4585b6b9fea0cee0600147097b24e4786212a6d096e4eb45da6851a85149bbdafb84d13c3d3a934a40fc",
        "a3b48201418048994a1f732dd22def4d3595333c6df058247adba6d57ad74e41466538740dd305015ad1658cfe39",
        "754aabac27b5cd48a3e581014d00325f32040408980083680038e2921400138000c92c7da41428a74322b1372b53",
        "91d4f6a601898f8400ce1857406d60b30524469f90568961b78d2acce5e14ae066aaacea8f4d30713ee602bf76c2",
        "9fa68325d80231edb78ae316253492b264fea0a3d38201558048994a1f732dd233551bf4d0f9b48d2cf7bb106ba2",
        "0e3971857a7cd7e2fad4d642dfc72e7ed7f29d789dfb396f6b619880650ba4ed8878386f46de14c3696d4046cf5f",
        "0f9a2458751efb8db5bf9da3a3d482016980b8ac7dbae2cfc841c505df849e8b82e36d0a63b6750aab01cd001fd8",
        "bb8349f6da4303714d77c5ef14dd246965547691823051eac27bb2f03b9cfe5acdbe61c72a4424eb615647d463c4",
        "5391eee321eea38781016f001a0198a3d282017d80b8b1a1f28756398bc9a8432d708637cf48da042ba06425417a",
        "b44b9dbab5ab4d4a6bd093553f6cb8677402c6545f1ab0148b01c0733b3431fccc82a4f79515d6a5b9a689b556c9",
        "27b8313260d9eea3d282019180b8b066f13f6a48e5e05cd4ca7497a5ab3c350e42b683c4cb595167a4eaaa859cbc",
        "b9585e3fb0cb4a3f721f561c3e6fcf2304de89dc3cd98d2b2d5a2da142093d69607fe37f69997118a6f8c4e7eea3",
        "4270810190800a0a00000002afff9b5f200832dd0414002fa00820a609020adb717d87d7dbee1c7f50a0d5773085",
        "89caa234e7a737a1771f35ff161f30dec69ced5f89f0cef5017ded298e4e148cd27613087dbfbba2ec41e85bc626",
        "a4d271dfee29188b1929b9170d88c5590c4ba1d5d443860b26b36498c02b4e8606c10cc89ed09d59b7853c60a286",
        "bfae38b07f76f84e9c6c9014794e90767917f774c74e829c6bcd3cad607ac8f105f05ffc4cad8ace4848677b93aa",
        "5731e34c28377a278419ddab68dfd87be7d28bd1fde6a9fb7bfd86e4b03e9510a7849d65f1af875735b7960117be",
        "69cc791747d26e9db4a89c7a29611d8e71fc1de0c16410eb0c322d5ff644f0404f0a0d5baf194e073a7eb36fd3c0",
        "3a597bc65089ca4ad6988d7ec39517dbc2cae386f7f5eab24b3971c8db75d1cf00410e4ca632c86483de93adf732",
        "3e2d8247829c81fbe358d3b4d74cd59f51306b443a60ee173a4ef117d5e542da7a050f491ad25dbb1ccbdab7d637",
        "10054d793a64e19c3d5e23e451b913d359c2ba7fcfd5c659b599e191f8f8a2142bc120e9a26169390f51986578d0",
        "b7c384097902140a07476f7ea77a9d4e19922a432a79049630d58b125bbc6e5f1421891b2a71770bff5b36ff8391",
        "35baf21ae867c0a4575f271b68c0b66fe08b7ade534f39535312c824fbbdd733fcf6a69389375f50783ce2196f8f",
        "d4a67a455f02313b5119ff89e0a173ffaafdd9a7b7cfafefd9c00abdd1f7f330eae800e5cb47cdb43b700103c8c1",
        "03bd9f7e0a516f592fb2d5ec77ad183ccb6459ce912e29d2f2f984863134e9aecc6b8633a86e3a5b549c13a324ea",
        "3acedb160757397b1ca7b262621c890063557c24a20374aa33428bc0a3d28201a580b8afe91a1c8f8d37ed3db714",
        "9acc2aa62e6f2560d38d2eee2e7144ad19ef18c14ea3446c17312ca69a9b46b6d7a31847c15b4a3af23cc02ce2dd",
        "7de55a7347016b2c4fc6be0af9170d90d7f6f3eea341b38101b10032d4012102f020000001b2e01041a80a2eba80",
        "00dd6df61c0acc1fbdcfa4e3bdcb3d87d82781be4a8cdecc9e3cc82a0438f83a763ba6c274f0721667a16f8a0bae",
        "86527a37c15ca180da8394c12baf6ef6158f5ebe8edf24b663f4e0d760c151a65f806d5253c29ffbfa2b8a89f502",
        "241a73e43c79fe5c3fbfd11ae0151ff55bba63d70b3f9c68678e40e2a263f7cc83a18877f7a331d006dd2a9226c4",
        "d3b4192abf663c9fa7a2c793cfbd1c2f018368fe2fd694dd5f6f1df51cc7d4eebb5777cdf88a5e96003ddcdbe05a",
        "bb4c311f73bd85ab207355c5327729017040000041b3201862260a0001c000db45433d093b4498e5aecd86501c6e",
        "15a51870e05f6da47f0267bf5c62e4bef75979dede96f9fb616da0db15c437504f360c488d732114b4dbeeef82ca",
        "d9e1772d066040d5bb519fdf995cfa510184c49b8c2bda61dc84bfc788be41aeeb30637edc7b8a8df2325d3201e1",
        "000040836780000140572800cffe53012c826e4c9cf5540ba991cc75555f17a5454d033cd87fcf5845660de5c3f7",
        "3157e152852ab625eb8041ef00c6ec075c72ae12b15fedc8a8ac63726bc1e7a285589078f5228b63cf777bc0a3d2",
        "8201b980b8b04dcf364646ba6f62b8692507cbf8fb93b4c4b620ef3f5fdb27efa53eca01a1aeb53436dd2749f125",
        "74a426b2a7efdcb9cbe3602465dc6edf68de1f8976cfbda4b2418a5f7da93b52b438abeea3d28201cd80b8aca7b5",
        "a92985ede7c6b48ef92b87bc27aee85fd1283c3290549f4c05917ba1565f18d21d619e9231a42a1b2d21c6be1526",
        "f35ac48c34b9b98bb2b979124cbe7f606fb8ada9d975e11008588feea3878101d3001a01a8a3d28201e180b8afe9",
        "18c0986a5389a199f44a6d18e5a2c62c487a1c353553b6af41c3bc9c1e681c3d322306d6feda01632a2fb8f3dfb4",
        "7001c0733b3414fcc892a4f79515d6a5b9a689b556c920d5a13bd43beea3d48201f580b8b066f13f6a48e5e05cd4",
        "ca7497a48f0709a00fa30b3567564d5aa27395f039a3c26c3a87655cd09922f9b36438416d88e4609bd13b8491cb",
        "d9d893e31faaf50f0cb2c0ffb0ded332e238a6f8c4e7eea3eb8101f400326532032204c00083678041044c140573",
        "8000dad3200382f667b71b63165fc20d743adfeb9e1b955e0e616ebfb9f18aae1f21f784634a737ce4fa8518dd69",
        "1ea86f9c160a1aac0dd49d6ec1c8b15aab95feaae76aa13ffdcd6075df7605c4f452c71676fd5160a3d582020980",
        "b8afe91a1c8f8d37ed3db7149acc2aa5e1bd08542a13d3995b764bd8a0f515db88b4fcfcb1bf205f7c2e3ce673b5",
        "942426a4d46818fea9548265380bce36e7de55a68799e8f6df0d6db22e0d90d7f6f3eea3d8810215003252320404",
        "0898008368002083481400138000db02417eb4ca5def031930482e3c70f2c8114356719a29d4c69db0629da07080",
        "7c7a681c56041ba6f008b7212632136fba28ab0936e68f0ab1798022683fec5280a3d582021d80b8b04dcf364646",
        "ba6f62b8692507cc2229b38008ab3f1157ae2a3faaba485323886935d8724ebf6f3fea2c4ae7cbef5c3fee3a48ca",
        "b1f62590731390ed01a3fb06ed9f56c8ea8314befb527b52b4392beea3d682023180b8aca7b5a92985ede7c6b48e",
        "f92b878add0883090d90d2992dd0e45226c13473e4db515efd05a868cd1bbc414941e3273aa35a43e139971c56ed",
        "181b1df4d608b88d32f8198fae8597b032ebd11008588feea3978102370032113205000b10608368000001400010",
        "008e80a3d782024580b8afe918c0986a5389a199f44a6d179c5968b3de90c3b4b43b6988e205ef98eb64b9fcd848",
        "cd643ce8c204c105f5a091695b800688dc1c86dcca14d94b7da96730dd924951beb9647e76d0a4832b426fb43bee",
        "a04082a1f982025900d8b5379ae4d5d700d5ef347615e2715eba7f2fa82b5173c1417ab5f9697bfe49999c22653f",
        "7e0b7db342cf4314a71c4d6afc7c08e3090448a6c5607a5afef151014407413fcaea328b38c138a7c9f0d79e8e88",
        "4770bef910a4a7afba38537f2783b3694f73b79207724697e98c95b0a918fee590ac75a28400cdfe601c53bb6bb6",
        "bb8fb38100b78af78101f1820459f08168bb90b381c8b78bf78101f1820459f08207f8bb91b3820190b78bf78101",
        "f1820459f0820fbe",
    );
        const AV_VP9_VORBIS_WEBM_HEX: &str = concat!(
        "1a45dfa39f4286810142f7810142f2810442f381084282847765626d428781024285810218538067010000000000",
        "329b114d9b74ba4dbb8b53ab841549a96653ac81a14dbb8b53ab841654ae6b53ac81d64dbb8c53ab841254c36753",
        "ac820da84dbb8c53ab841c53bb6b53ac823261ec0100000000000059000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000001549a966b02ad7b1830f42404d808c4c6176663632",
        "2e332e31303057418c4c61766636322e332e3130304489884082d800000000001654ae6b4cccae01000000000000",
        "3fd7810173c5884c828d70163c55239c810022b59c83756e648881008685565f56503983810123e3838401fca055",
        "e090b08140ba81409a810255b08455b98101ae0100000000000c7bd7810273c588c5438cf126c3c6459c810022b5",
        "9c83756e648881008688415f564f52424953838102e1919f8101b58840e77000000000006264812063a24c3c021e",
        "5d01766f72626973000000000180bb00000000000060ea000000000000b80103766f726269733400000058697068",
        "2e4f7267206c6962566f72626973204920323032303037303420285265647563696e6720456e7669726f6e6d656e",
        "74290100000015000000656e636f6465723d4c61766336322e31312e3130300105766f726269731f424356010000",
        "010018635429469952d24a8919739431469962924a89a5841642489d731453a939d79c6bacb9b52084101a535029",
        "0599528e526919639029059952104b492574123a279d63105b49c1d6986b8b41b61c840d9a524c29c494528a4208",
        "19538c29c594524a420725740e3ae61c538e4a2841b89c73abb59696638ba974924ae724644c42482985924a07a5",
        "534e42483596d652291d7352526a41e820841042b620840d82d0905500000100c040101ab20a00500000108aa118",
        "8a028486ac020032000004a0288ee2288e233992634916101ab20a00000200100000c07014499114c9b1244bd22c",
        "4bd34451557dd5365555f6755dd7755dd77520346415000001004048a799a51a20c20c6418080d59050020000000",
        "4628c210034243560100000100006228398826b4e67c738e836639682ac5e6747022d5e6496e2ae6e69c73ce3927",
        "9b73c638e79c738a7266316826b4e69c73128366296826b4e69c739ec4e6416baab4e69c73c639a783714618e79c",
        "739ab4e6416a36d6e69c7316b4a6396a2ec5e69c7322e5e6496d2ed5e69c73ce39e79c73ce39e79c73aa17a77370",
        "4e38e79c73a2f6e65a6e4217e79c733e19a77b734238e79c73ce39e79c73ce39e79c7382d0905500001000004118",
        "368671a720489fa38118458869c8a407dda3c324680c720aa947a3a39152ea209454c649299d2034641500000800",
        "0021841452482185145248218514528821861862c829a79c820a2aa9a4a28a32ca2cb3cc32cb2cb3cc32ebb0b3ce",
        "3aec30c410430cadb4124b4db5d55863adb9e79c6b0ed25a69adb5d64a29a594524a29080d590500800000100819",
        "64904146218514528821a69c72ca29a8a0024243560100800000020000003cc97344477444477444477444477444",
        "c7733c47944449944449b44ccbd44c4f1555d5955d5bd665ddf66d611776ddf775dff775e3d78561599665599665",
        "5996655996655996655982d09055000008000080104208218514524821a51863cc31e7a093504220346415000008",
        "0020000000c0511cc57124477224c9922c4993344bb33ccdd33c4df44451144dd35445577445ddb445d9944dd774",
        "4dd9745559b55d59b66dd9d66d5f966ddff77ddff77ddff77ddff77ddff7751d080d590500480000e8488ea4488a",
        "a4488ee338922401a121ab00001900000100288aa3388ee34892244996a4499ee559a2666aa6677aaaa802a121ab",
        "0000400000010000000000289ae229a6e229a2e239a2234aa2655aa2a66aae289bb2ebbaaeebbaaeebbaaeebbaae",
        "ebbaaeebbaaeebbaaeebbaaeebbaaeebbaaeebbaaeebba2e101ab20a00900000d0911cc9911c49911449911cc901",
        "42435601003200000200700cc79014c9b12c4bd33ccdd33c4df4444ff44c4f155dd1054243560100800000020000",
        "0000003024c3522c4773344994544bb5544db5544b15554f55555555555555555555555555555555555555555555",
        "5555555555555555555555354dd3344d2034642500000400c0628dc1e520212525e5de10c210939e312621b55e21",
        "049192de310615839e32a20c72de42e310831e080d59110044010000c620c71073c83947a9931239e7a874941ae7",
        "1ca58e526729c59862cd2895d852ac8d738e5247ada394622c2d7694528da9c6020000021c0000022c8442435604",
        "0051000084314829a414628c39a79c438c29e798738631e61c738e39e7a074522ae79c744e4ac418738e39a79c73",
        "523a2795734e4a27a100008000070080000ba1d0901501409c008041923c4ff2345194344f144553745d51345dd7",
        "f23cd5f44c53553dd1545553556dd9545559963ccf343dd35455cf3455d5545559365555964555d56dd37575db74",
        "55dd966ddbf75d5b167651556ddd545ddb3755d7f65dd9f67d59d67563f23c55f54cd3753dd37465d5756d5b755d",
        "5df74c53964dd79565d3756ddb95655d7765d9f735d3745dd35565d9745dd9766557b75d59f67dd37585df95655f",
        "57655918765df7855bd795e5745ddd576557375659f67d5bd785e1d67561993c4f553dd3745dcf345d57755d5f57",
        "5dd7d635d39465d3756dd9545d597665d9f75d57d675cf3465d9745ddb365d57965d59f67d579675dd745d5f5765",
        "59f85557f67559d795e1d66de1375dd7f75559f685579675e1d67561b9755d183e55f57d537685e17465dfd785df",
        "596e5d3896d1757d61956de1586559397ee15896ddf79565745d5f586dd918565916865ff89de5f67de378755d19",
        "6edde7ccbaef0cc7efa4fbcad3d56d63997ddd59665f778ee1183abff0e3a9aaaf9bae2b0ca72c0bbfedebc6b3fb",
        "beb28caeebfbaa2c0bbf2adbc2b1ebbef3fcbeb02ca3ecfac26acbc2b0dab631dcbe6e2cbf701ccb6bebca31ebbe",
        "51b6757c5f780ac3f374755d79665dc7f67574e347387eca000080010700800013ca40a1212b02803801008f2489",
        "a26459a2285996288aa6e8baa268baaea469a6a9699e695a9a679aa669aab2299aae2c699a695a9e669a9aa799a6",
        "689aae6b9aa6ac8aa629cba66acab2699ab2ecbab26dbbae6cdba269cab2699ab26c9aa62cbbb2abdbaeeceabaa4",
        "59a6a9799e696a9e679aa66acab2699aaeab799e6a7a9e68aa9e28aaaa6aaaaaadaaaa2c5b9e679a9ae8a9a6278a",
        "aa6aaaa6ad9aaa2acba6aadab269aab66caaaa6dbbaaecfab26debba69aab26daaa62d9baa6adbaeeceab22cdbba",
        "2f699a696a9e679a9ae799a6699ab26c9aaa2b5b9ea79a9e28aaaae689a66aaaaa2c9ba6aaca96e799aa278aaaea",
        "899e6b9aaa2acba66adaaa699ab66caaaa2d9ba62acbae6dfbbeebcab26eaaaa6c9baa6aeba66acab26ccbbeefca",
        "aaee8aa629cba6aadab269aab22ddbb2efcbb2acfba269cab269aab26daaaa2ecbb26d1bb36cfbba689ab26daaa6",
        "2d9baa2adbb22dfbba2cdbbaefcaae6fabaaacebb22dfbbaeefaae70ebba30bcb26cfbaaacfaba2bdbba6feb32db",
        "f67d44d3946553356ddb5455597665d9f665dbf67dd1346d5b55555b364dd5b66559f67d59b66d61344dd9365555",
        "d64dd5b46d59966d61b665e17665d9b7655bf675d795755fd77de3d765dde6bab2edcbb2adfbaaabfab6eefbc270",
        "ebaef00a0000187000000830a10c141ab21200880200008c618c31088d52ce3907a151ca39e72064ce41082195cc",
        "39082194923907a1949432e72094925208a194945a0b219494526b0500001438000004d8a029b13840a1212b0180",
        "54000083e35896e799a26adab263499e278aaaa9aab6ed4896e789a269aaaa6d5b9e278aa6a9aaaeebeb9ae789a2",
        "69aaaaebeaba689aa6a9aaaeebbaba2e9aa2a9aaaaebbab2ae9ba6aaaaae2bbbb2eceba6aaaaaaebcaae2cfbc2aa",
        "baae2bcbb26debc2b0aaaeebcab26cdbb66fdcbaaeebbeeffbc291adebba2efcc2310c470100e0090e00400536ac",
        "8e705234165868c84a002003008030062183104206218490524a21a59412000030e0000010604219283464250010",
        "030000100121831042082184104208218410420821841042e79c73ce39e79c73ce0900d88f7000907a3031318585",
        "86ac0400520100006394528a31e720448c39c61874124a8a18738e3107a5a45439072184545acbad720e420829b5",
        "545be69c94d6628c39c6cc392929c55673cea194d462acb9e69a3b29add59a6bcdb996d66acd35e75c732eadc59a",
        "6bce35e7dc72cc35e79c73ce39c69c73ce39e79c730100380d0e00a00736ac8e705234165868c84a002015008040",
        "4629c69c730e3a841463ce390721844821c69c730e42081563ce39071d84102ac61c730e42082164ce3907218410",
        "42c89c830e3a082184d041072184104228a5731042082184124a08218410420821840e4208218410420821841042",
        "08a19412420821845042282514000058e000001060c3ea08274563818586ac0400800000208725a89433619063d0",
        "63439072d44c8310534e74a69893da4cc514640e44279d44865a50b697cc0200002008000830010406080abe1002",
        "620c0040102233444261152c30288306877900f00011211100242628d22e2ea0cb00177471d78110821084201607",
        "5040020e4eb8e189373ce10627e814953a08000000000003007800003828808888e62a2c2e30323436383a3c0200",
        "0000004005003e00008e0f2022a2b90a8b0b8c0c8d0d8e0e8f000000000000000000202020000000000010000000",
        "20201254c36740db73739f63c08067c89945a387454e434f44455244878c4c61766636322e332e3130307373da63",
        "c08b63c5884c828d70163c552367c8a545a387454e434f4445524487984c61766336322e31312e313030206c6962",
        "7670782d76703967c8a145a3884455524154494f4e44879330303a30303a30302e363033303030303030007373d9",
        "63c08b63c588c5438cf126c3c64567c8a445a387454e434f4445524487974c61766336322e31312e313030206c69",
        "62766f7262697367c8a145a3884455524154494f4e44879330303a30303a30302e363033303030303030001f43b6",
        "75570ae78100a3a18200008074e7fb6fcffaaf1298e490165b6c2fbe181f8d8f46a3d168341a8d0600a345fe8100",
        "0380824983420003f003f60638241c18660002f07cb0fbe67f1748bdef06e07beb7a5d7bd373a8fff244d7dd1f0f",
        "b97d776974731be051d969bd37eefd735c0cb200007fd239ba3a00ee58ce61a48d7efab2bd13c3fe66e11d748f73",
        "756b23870d9cd563b605bede7717b2b9b50d33f5798eac97b9fcafe691e3e41e9b3156f5806edab2bf2135452b9a",
        "ffcc5a3a18f3ec8a63973be746b7988cb9bd2d4d94cf8d80fa35e34656e4704685725212cc351477166fc611317a",
        "73cb58056b863bc42fdc6918146261764addf7ffe8392f0fb74247f111e4ffeff757166cb57e5fff588304ebd653",
        "a56ade4cf2c7a5a15a639ef3577825cf329db2bd726d0cc045f5f6d9a6ba9289f72fedb0460e76bf8f39f9fe85e2",
        "447419e44f8fc815db3487691e16ee2e8601df4c9edac350f499630078705b4b74c50576c8799678bcd50c697949",
        "dcec799372210cb6b179cbc47f3244af921cdbfebeb0343d668f89d331f615d74a21ce30aabd94bebb73de651d12",
        "4a982572a43f69d855baa6fd0abc170158363ecb09a078f495e83f61ba86682b86cc60df65aa3d60a85ec9ad5f92",
        "cd86db3aa375cdd7447110da2e4dea9cbe2841dfa7c2c84a6e3291e78c12eb4f47fb4cebf1c9eed1775b7fa33212",
        "cec64127f0aa08a8a0f050a425613e9560797b74e0cbf8c3f100a2579dc761bddcb989a5a548f940113e5cb68660",
        "98d24ad360459137426c3ef8a1c4035b35573da8418d0b6c3b106dbd426b0071e7ce54431c7d6845edcd147c1369",
        "6cc1ba94e80c726ffb6a338346a9e221867fc9edfb89d671050e4a39eea8abc23fbfb8e619a1100d8edfa1623d15",
        "68c9c9e05e5f7c36fff5b47bf12dedadbfa767e63ffb1aae68d85b7cf21ffff46c11c2f4e0533b26eebfab06aa43",
        "54b79e82796cd666f53a7a57b0ac145a794ca9f38c29f25a01acc4759176f851d1de7498325e57bc27d6720d53cc",
        "f685c6e3c296d35ed857a1863df20dd4c14d62b588d77134a078bd331b097a945578a5c538ee874a32b340f6f507",
        "faba0fa3e466f2109cda2206c2a4b56b77572fdb2733b2016fc76cc1a3b998845e679959ba518e7be4a7c56ee9a9",
        "18cfc7e7326600e5e0a389f89fbea29ceb617e9d32caf6d17ad5c293e25b91c3e6584896c5f4e33bfa1c93b8ad25",
        "f9c7fa4983f34b380c944cc59b5a23148dc5bfd592746dca5c143c8cad5d1ffef4957b11f605b391ef6dffc62ddf",
        "4edf7f2fbffebb741feda27fca0eafd3dac6ab04d001aefb0a8880550e252d77effb6fd7b3297a6beed02661e70d",
        "8daea6be66d58e68ed48c12973dba4443cfb028c09c8330da3d8619ec9cd1b961897c1b273476a62015b3fa44000",
        "9c54da346daf9e6d01f05ea3a89f05620fcebf74d9aea2aad27f1241f8f1c1613009ae0f2e6094343b434693745d",
        "ba7e6085730e09eb1521d7ff959e4131ae6222b65becb0cb4e10aa6ab6bbff3b892fa71199525ab3aaa8ccf0cab8",
        "20634cf7a96a805c2fa4fa527b301a683a9b4350aed673d13d6187062b75326f603d7f4c863d9093e2bd00298380",
        "e5c3af2658f5969d1c0015273db361939d1ecbb3ad8fa993e0468ea98b752bf8993fb1b0be9920c1af6fe969087d",
        "ef6a86c36109f69ae7dada7acc87e3b87b682411f05395ebd3588c00c9e4eeff48a9af64bdbb9ce9cbdb97ec7708",
        "dcb15d8ea3171bcb4a1e219b1b0146fde6528bd83dbc786a4a4864657cefd9e7b46098247fa2f1d968eb78ae8bc8",
        "68d8a3a2d8383a9475afae439481c5412b549833ea2545609cd93c9c7eec0f9ab1c14fcfc91f33fdc63e1ed79f89",
        "fb457f57ebf854d5d1c92395eadd3a538bbab855e344bab0530c27c9ccccbb2918d52e3b94ac399d8c60cb9ef36e",
        "e61992dafb03ce35cba24ee6945b025b9c4069ed95a55c4b6a4f87ce8e51d7ea208a77fb8724d0de43267c57392f",
        "68e4349016ef6be347370f48aef3d40c56d5d73b40bfcc31f72c20195288ff4bac01496c56562b830ea27c855c0d",
        "c5da8156dcdef9c3d47796978bdd99ff1bb214d6201a933dcb2e10f9e8321c28d28bc396df79f85be1ff05e6cfea",
        "dd156ac15d9edcbdfa4dc1c4212ccd36ad06ba124bceef66a07a1844beaa12a9b6170216da16f077b4f887648607",
        "51747799f3169ac0b524f9c63d40a3bb820003801a39de0e5e05f0e7d95d6ff8a68a9ae21900608c010000000000",
        "00008015dc170179bef38c11000088c73ff9b3e6f8968b1301bbbe7e3aa3aa82000f801e393ead9b00dcdeddc780",
        "7714f950533c29000000000000000000621b00102a98bd2b250000a340a38100240086004092f0714800000c7000",
        "007ee2e5839bb5dc77768d0609a6fad3201f29cc84e842ea6ad2c13de9bcf578f03b3060a3378d644d6806e1b8e9",
        "7f6641c64b505074702180792c64932e8d2bdfff0217a4e13fb61f7100ae81d8313fec728378f3896651dd63117f",
        "29115b972e15b269ec639aa37bf31adcf54fe4d31871aa5b56dcb553d13b7ad88d55829f36ac620aafd78dabf680",
        "ea90c9707c106fe800a3a8820024801e393eed9b00d2dfddc78477fc0dd4144f0a0000000000000000007b000001",
        "b7c2670000a3aa82003a801e393e839b0032dfddaf0def2877a8299e14000000000000000000ebbb0200d1865fd7",
        "460100a340a18100460086004092f0b14380000c7000007fdddce3fb02400a4b5ece85cc3466df3d3ed857932959",
        "063b83a45b7734e45f83de1f5d3772b1766a84f596a9a6ae7f73614220da6d61404097c2e8ab08a03719919721df",
        "cd585276806c64e3d7fc518d60703a474fbccf4f177a090437effe155044a1a847454cf9a5c046889bc297ed7167",
        "c9c0e7ce422b9ebbf8d2c45b39e98d993e73a4891f10cba93182cc9e58a3aa82004f803e39de5a3701a43fbbd784",
        "7714b7434df1a4000000000000000000e8ef0080cb2e4a0df30000a3a9820064801e393eed9b00dcdfddc78477fc",
        "2750533c290000000000000000004c0000f5ca3fcd6c0000a3408c8100670086004092f0b14800000c7000007f82",
        "7cf1ffffc7b4342e8af543ccb7fd606def6e4c09b7cc33f3d0f20c77a47f51e1bcd8d3f1b22b36d3c18730e33935",
        "c7e7dd7c1fc838b145e1330941d255c226a4b33bd4c9f90a72b93eea224a52509ee88059dcc61f6e4ddc840f7df0",
        "3a1fec6ecef94088d90a77f9d3b6311f3da148c0ca8b5a43fba5cd6c90a3a882007a801e393e839b00329fdde786",
        "77faa8299e14800000000000000000c40c00008513a5820400a3410e8100880086004092f0713e0000287714f10c",
        "9ea3f34000007f3f82cf831536b7b6cd151e592c989f0b0301f0247099781a73697834a6ce7d1b2cc8be5e04e515",
        "a73bdba09ec793b81832e021e4af739585a8280f56c79d49c7501aea265d96cfb7b954724406609ee9c44adf1337",
        "fee818aa0f0cffa4817eb66b196e80e811f3abf1acc4b311b47afde7eb3bfd14408d1c5d5b630811684a02ba0177",
        "857d266b37a4b079c848f25c66367198a37a8b68e3a537d5c486694bea58f5c9eb64ac8ce4ad71eed1181fb6446b",
        "58cec975de65abf32f7707acb1047ce5288a01b6dade43021cc30de01275622c9324c8614ef9eb81b20573191eab",
        "d2f08323808f9907d5405680ad0f253aadb67367d3a0a3a682008f801e393ead9b00dcdedde78077fc2750535c0d",
        "f0f0bf03000000000000007883262f00a3a98200a4803e39deda370174bebb5f1bde514ed4144f0a000000000000",
        "000080fb6f00203a3877621300a340a08100aa0086004092f09148000014702cb000007fbe8a373b7cbd07fbdf1b",
        "df2b316094c3944fa868c32ae4e1b89890c7fdc8b72bc2dd8c24db8718f2016d29d95badae5aa3fe4fc7150169c3",
        "d388e929266d0c4fc6fcfcd7e0c5fba295270aed7a47328762cbe2c5c9b05a2bac1934a66c3b8109309b3f0d9c6a",
        "45fbbbbedf499c96a790a03b536e9493e3e41740ffe5380b2974deffbfc3ab0d636a6567d7a0a3a78200ba801e39",
        "3ead9b00d4deddc78077fc37a0a6b81ae0fa7f0300000000000000f02ef4f00000a346078100cb80824983420003",
        "f003f60238241c18660003107cb0fadfc7f1bd7dd6af4ef4de979af4efaddd3277e95ddf0d02fe1fd1fc3f23f6f4",
        "7f59a2b74ee5e8fd1374fabbb200007fc3cc5fe728f54e0f4aa1236b5914e79ef7aaf8404e04aec7cb82c9012535",
        "e4cf0564ca6db573a0a54cfb716ce3c735f0dc150daa87d525be2127bb04354c83d94d5c8067924f2ce79ce68d56",
        "40e9d4be65a9d853d3763ff5de4833493fdf4af77a05edf2077bcd9730b375509ff72908758f1b0013dd348146fe",
        "4a690b060e4e14b7d167d4112ac466e23821b24065f296d5f13f32b6b9f553a5f2b9c452d6f3d0612b329022407f",
        "e874323f65be0d1a9c4c603d29e7d1a0d2de8b33800f0f3b0e664285c8b97f345b38dd20fe485ead9a098adc1df4",
        "1cd3a80960b6b0760a8a378fc242ea7e62109d20b959f307658bf11d6706835115316105088614858caa44f8ed07",
        "c80f066f8275f4ff9af808c7e35185f9eec0d919c311bd5e9734d9552f99ced8fbbec95af16b21d1613fd4afa873",
        "ac42956f3aabd903b8dca3f09b0c2671775c570c4b2bd2a73e9c463e2c97c544fa849fcfd88cf568379605c8917a",
        "fece4e07b9b5fa18effd5cf7be81e6c0a601778721c1092cb3b2c569e068ec1d2d2330b1b34b08b3c0342017bb28",
        "0eeec5d4aef59cf9d864ce4da464e9e46c33c97c23943df7f61f9c408db55d95194f005574c9f2278285c391c053",
        "bd1b69f82245add248ee25512e0aba487e8441221a723fc8db8e70e55c3ef6fd262ab6086d7c83f454b611a054f1",
        "10c33fe4ef0e0f8535edcd9f4aebcec4758a3399fec56b4d4fb6d0066f3dff5eed7e05e5f7c36fff5b47bf12deda",
        "dbfa767e63ffb1aae68d85b7cf21ffff46c11c2f4e0533b26eebfab06aa4354b66077bd156af84c4e0308dffc9aa",
        "eb3d40a8929083dbacd790ba7be7c0365a53310eb237fe27c08e11802491866ce51ba8ca6e9168fb32910d72607c",
        "08f05008757a4aca9928dde647e011c6f7ba68105a5ef196c45bc6120dacfb3b157922a0856911c4fb69d7ff4872",
        "067dbdb8b635f9dddbdb1117476d1e1874abca0be63523d15494968767b06fd3d39ed380dbabe60b66ef044e5e72",
        "e9b94d2bfa7c5bbe872735ca8c3432c020c97804ebff99209d9a056f7ef35576033791fe13ca65a33b61862a9298",
        "19f72437ca1d2377c2b76aa5d7ff41c97c3cf8850fa2eb8bffd4b6e47321d3617ffebb741feda27fca0eafd3dac6",
        "ab04cdf1a3425ed78752f29e8c428bf91123098171bda67d02679a7d73c35f8b0f6113e534e90ce5420c9ee662b8",
        "2282ad20478e5cc55c049aef1a8deec00146058cf3afee911bb8f437548ba8ba571a5a421a65960827cf98257789",
        "d6724bf75fc3952eb32afd0e023e1d4ca747ed5f6a72d08ed3d93548805bb0fa4f229410208932f2dfe1e8012b91",
        "f2f26d286780465a843ba77ebab4553ac061eba8703c092806bcbed8a035207bab0e4e0ccae01921a59d9b9e60bd",
        "7a1f15d2f5504ff95db29926d17971af14a429c84bbd4b40d427faecf9fc194e622ca1a92519ef2ca57bad70ad05",
        "a065400dc658673b3fda13aafca24ce5bdd3c1ecbea714b3e1fdb6c1fff55c796b0402f2af39bce441552e5ba39b",
        "7c7f08c5d84f1374943e305d975dd12803d69596f37515c2f787afff96c005dd0172b663afef73d5d10e96f319cd",
        "d68cb4b83490bf0ac2f16c0292546ef00e4180fa5797d22821f1483bf66abec019aba19d5b4cbe347aed0aabd9b7",
        "b64bf75e95159cca38c9e40b162f8528735d1cbf388cf5b264448d65511de580414be3635872fc0de2b1cbbc25c8",
        "7bfba5c0489dffbd95225c95b7c3d2e0ca4853d56160299330ceb3ed5bd684124a1d63ee4bfa25f4c6c2752931c6",
        "31cbf1ce9d22c0ee66694e5acff6e2885fd52b3d7dd05a207cf8402768400cd9a59cefb39c63cf364f27293bdeba",
        "281109a0d52c799ff7ae61ef4a84ebf1ec5606ff4ec39d7ec161d66c3eee241eed6504e08c65bc6c191712847bdb",
        "1fd014321df91026b48995fb69b1d2ee9ad41dcdcb9b00acda6759699f922cfd3ba45eec206b22df1bd0ff7e50e0",
        "76e2de3c566a82c397ed5bfa1e077506a7592e709d8300e4e3346bb400804ddab7a07894b8ca32c288fa53c9c28b",
        "4feb189f9ba579a3403e59c613f000a3a88200cf801e393e839b0032dfdde7867794444df1a4000c000000000000",
        "00905301000818f86b5400a3a98200e4801e393ead9b00dcdedde78077fc03a8299e14000000000000000000ab1d",
        "0040e1939b650000a340a38100ec0086004092f1014800000c7000007ee3a7a31549403b7fc6f7d4e49467386707",
        "e6dc02d0e258c42fe53b8de1dbfb83b3ee17db16505e44aa48ba1c1efab07496c34a600768fce3f37a3a6e5532b7",
        "390df4e5b932aba50f885d22161ce7bd1357eb739f5c6a8c634820c1ec3a23fe2312654b455bfbebf4e8b41798bf",
        "bc85ba4070c66a936cd2389eb4dea98e4ac0edfc7cb72ec04bdf20f3158111dcadaf5000a3a98200fa803e39de5a",
        "3701a43fbb8f09ef28ce434df1a4000000000000000000e85f00808b8e805f0000a3413881010e0086004092f0b1",
        "3300000c7000007f4c47f070473e031d24fd6a0c42f449a65fe20448a9c115d1af8dfb5eaf994a84ab0b3f30c315",
        "1c4cc42d4a2040a344844c52a4c1403810ae653ec6152337880ed48195772ca92f4b6a1a88630f1a80d5956cbc76",
        "69b39061606f212c2bf5171ec2cbe3b6ea18577cc8d9edf578c873a98f5e7f9575fd8fc8477acc44b7797bdba1f5",
        "9c213a58f94937d89e4bebc70f3b7802b0e7e863a5d767cd4f493b38f87f7675a37eb030554bd438289ec58af529",
        "c1d17ae58377c421938cc057b40e126c919ee9860742b773c3de9c8a99a84e8fb7a88d2494c0b598599288425dee",
        "ba94aa252747b3e03e42a66f8c3870fe8f6b93a14e1ddefe77568ef291beb221165625db55af0d5606ab439825a0",
        "03e3a879184bd9482e26c2a198ab9fe2cae622fb5bdd851b1800a3aa82010f803e39de5a5701a4bfbbd7847714e7",
        "434df1a400000000000000000058470040f491e05b130000a3a9820124801e393ead9b00dc9edde7807714eba1a6",
        "7852000000000000000000d80100420537a5940000a3409e81012f0086004092f06148000014702cb000007ee393",
        "5f20740aeffe8295fdbf9dbe26c6519bae00c1567df01ddd07271410434a3d5188d00ccf943548eb1ee1a40e0b8c",
        "c422bde3402c51d9ec7c71c57d41a0df2e1b5e3475f74053b39ac184f0931915388638baf1db33d721a277a44ff1",
        "639e7fe9eeaa75a2ed7a44baf12950da18634e5afd0cd40957af707762d2daee4d2983514fc3853eb34a6680a3a9",
        "82013a801e393ead9b00dcdeddc78077ee076a8a2705000000000000000040ee010084b25f635a0100a3a682014f",
        "801e393eed9b00d29fddc78477fc2750535c0df0fccf01000000000000002a82f50d00a340d78101500086004092",
        "f0d14380000c7000007ee4706b4623e9d46cd9fa3c60fd643b68f9bda5f837402525d4eb042c128fe714395a1315",
        "7eb7e86c92889b0ded1e4e1ea87715a433cc29b14ea390113a6bd155c174d6683c4de1ba27c41c6af1385ec18a27",
        "aa490a12dca91fcb8d7fe0b150a70bb1276a521237ede1b555fd0ef92420db2724500ae7e77bbb08be20c7ab4134",
        "5ed5b140959f37384038374f007ab932c91b44d4980ecc7950fb75b5ab6f91610d8a12c3c57ed55fc9d98e7a9bcb",
        "36ba0722f315813aa3586adefb2ca153ace4c58ba91d34a3aa820164803e39deda370174bebb5f1bde51ee50533c",
        "29000000000000000000ce7f06005c84db170f0000a340b08101720086004092f0714800000c7000007dac989578",
        "8096f465677a0a7dd29e0990367679fbc2ca032709f01a0b1572a5a13f7663d4291cc0c89167419a3eab479478ff",
        "af9b2d7bd0bc5b16f3c6b5fb9427ced6d8451b3d5854edc1501d401785317033894c8cdbc79bcac37d7d24cdd5d7",
        "1a1a926698b6e86894eac2f14773304c40e5fe1aad81344fc8376dd7adac5afe03ce45b90965ea80c12f007fbae5",
        "66ec9b1e5d640907a03854ad61c4fa00a3a982017a801e393ead9b00d49eddc78077fc2750533c29000000000000",
        "000000d67100207ae5c6931a001f43b6754cc2e782018fa3a9820000801e393ead9b00d4dedd63c03b8afd50533c",
        "29000000000000000000a201000859606a511200a3469f81000480824983420003f003f60638241c18660003707c",
        "b17a9fc7f1a8077531bfbdbc7bd22d760dfa9ed7347cfee2f5dda783520d1de971efc0eaf777775d1f69d5f81ef7",
        "ddce753befb000007fc3d04cc8cb925b4790dc324ed180d388220ba9f4809633e71315c1bac7e2e4a76a6e74359f",
        "0561b7f623e1517b9d0c4cd210e7d7080aad1fb81aefdbce1b1661834d733a5185bd009b927f3570d84e35e9e0eb",
        "4e5cf2c87ffe7f38379b06bf00badd69aa8a209aeb949a85d4815ad99e8d1361d97d353c1a3a4259f5f2e60a414b",
        "bd06982091c10946cc69f3e12bf03f4fd16fb7135f6b4fdc5fddcc42d76970a5477fffd76007a33d479605d7c57a",
        "35d0c27471c5718988b8ae9fe36df0df22f55a0df1bf12ed8bf3e39ca20fb03de9538bbd2adae004ffd490cfb679",
        "370a82e19e8b591ced6cc92fa737eb7c7794bd4c9e4ab4017b6fd05ab18c3b3999e249f313c1a473015a0f8fd0df",
        "91ca4fefcd88997e4fef469c199d262b02a77d9d1a089bd83c17425ef1bdb6c5d357e794e997c761637bb742c966",
        "4360a1f9754bc933832bcccd66ee8bceaa4ebbf135051e217f8df28cc5bebfbab3350406c4b17a18a3e54ee3e1d1",
        "37b8df3edd6705aa3dada1b3ce8995ca0fcaaf301d228bd54116af009b4eea464aad92b9c7234426fe94965eafab",
        "3163a75a7da309b79887eb05f980c0c5bdf5b4ac366a2ed3d4e6297bfc6920e14e3fd198c5e59201d4cee93b9fdf",
        "6ae673130d083d782818d9684ff33f53b69217befea2eb58044f97bd14241f2d0ae5605eb44e59021f033f9ad838",
        "9dc1e86d9a2dbfcd7cba1ca082947ddd387528d627728abfe75bb13809737f774c9c4cae5fd40b188950bc781b9f",
        "afc3faa27639d61dd6824799cc80982fe38c3dd80ca5c17ffbf903fb417a1fd7e06df58ffe5a3da8874687abefff",
        "fd1b0470bd3814cec9bbafeac1aa90d52de7a09fb773155300c91e713ea49bfdca09904abd987a796a5fc8e5278a",
        "0985a66c766d3681f269f032347c3244bd2c05f1e1ec056abf1e82e26ffd64698cc70b332c7defa32524ff790f22",
        "3910443e2dbfab74c7ae947096835b3e6f0624eb061a3d7e2baedd56bbf5e14c12259838a1d047f556a9af055bd6",
        "1d5b8f5d057741642a8c119f78debd05a857f44bffadc5d71a73cfe36e459df44995b125f8709ba3c32eb820cce0",
        "5ada884817c228928cf17a79180f5bddc49693f15a90e0ddb4e8114b769ce24b6dd0cbc2e5bcd8f3ca66bd00158f",
        "feb093f968f40757752f4dffc62ddf4edf7f2fbffebb741feda27fca0eafd3dac6ab04cfcaeb1761286b8df4d829",
        "bd2c042fedc1b93be37fff4fbfacd85cca3ab466e4c0684d2365ccb3a3fde44657811ed037f548aed7697a092e37",
        "e3ecc9a7ef4e87aaa53000602926ec602a90c45e83a68ab54c11f7c5b65036f6254e5694d83a2cd1be6fc68e58ec",
        "110d4a39479a4a1a6ed68ac2a5efafba0f693584e8d0de877c9f1c7c6ad5d06900b782776aa61a84569b46efbf20",
        "272ef7135c0c4162b802c0a4c3bf925355f80459cbffa0a0b82dadfb1266139550b9060daa8ea3821341dc7b9bdf",
        "9569197dcf1640a6b22cdf32c62b3b7a660a52dcc131ed056cabfa3592b8cc7b4d6abd5c125cad235a6a9c10cd9b",
        "d9595288f7fdf5b4f4c5ca8ad845537fd995e58169531429cf020da4b82f163ce5f13ebdffbe7e2b1800432a177c",
        "ba66ee890e18c9d4e663a484f3a0d2c92b25774cbad89e3f4ef0f95b640619b73754a234c89a6724427a043aef41",
        "68057a62b6216ae589445e616d54b36874b9b226d4a89da738b3769640e751935fd2a8961026184a0240ca5dea89",
        "130d45a3acca1c75eb6139399c51fb6091d160d0844f3fd285861342f392450de01cdfe121429807fb671addc785",
        "7d701649517dbde59d20084a209025db623009e9a996ea76127c3a103cce7fd870ce9e937098cad5bd84cf9c1c84",
        "692a332d30383f4b73537940ed31b0d9e87ddf61923c311cb5aaeb20265d1cb838ed8ef2dce6d2f1dd436bf977bf",
        "edef6d46db6ff67ea55f892c872a6b666f55f3ac4b9ddf08076dc64d1888b83307e450a0b4de93e7def9e525cc1d",
        "b7dd8db83b96971b23ccf87293722b506d04abc8c248c492d79388353b04c80662b7f08565587fdddd14b4fa5276",
        "196c966f27516dfabd96e9d12ee5ed4dfb7acb956d34a85303a4d9ec67430827c9ebfcee0e06268301a4ce7cd263",
        "6aee41b6aa079ae3568d060eba6da0a4792cec6a4a446658eb4838d74c1aa3812ed82181c5668f53e08a446e791f",
        "947d582357df61a3c2d96602dcaa411d34794edd0c03626fb321e94946d7ceee539a38fd4703ee8e15f958c23d97",
        "b29d2b0354689e455f4104ce22c2dce0a3a9820015801e393eed9b00d29fddc78477fc0ba8299e14000000000000",
        "000000fd0100e01278f6be0700a340848100250086004092f0014800000c7000007a159773115de62f61c80b5eb6",
        "1bebce48e5579b87038c092ac6d59dae7ffedc7b09a348ad4d280022037018815ba04d29a88ee7036e0ec7f92801",
        "e23dda2f68f2f0ce3052c07692a6af6e9ed43d2f938d235152a4f7c6d816df567c723b83d3850e5b3620f1a707ea",
        "72b31d90722395b24d80a3aa82002b803e39deda570174bebb5f1bde516ea8299e14000000000000000000f75f03",
        "00d1c1f9239b0000a3a6820040801e393eed9b00d29fddc78477fc37a0a6b81ae0fa7f010000000000000078072b",
        "0f00a340c88100470086004092f0e14380000c7000007f763191c12bda95c30fb7ee6154f34dec1d5aa9cc88cac1",
        "eaa9a5c26ab2cba0781c02b3f8d1ff89d5e509ffe398009f0c67e7419b4c3459c61d35590d484b163f80e6384129",
        "2ce3258490836be4c80e21d2bfa51fb94010164426b983b3278942f0fed0c6d1536e3b6b56cd533d2f3691ec365e",
        "175b2536086af4deee4d0051a6fc7669554af0613ae67352421e6bbb85aa3a53b6110e6710f991118598457e4dfa",
        "68ce4d14c00516faed00bedaa29629ebd72f70d000a3a9820055801e393eadab00dcdeddc78077fc09d4144f0a00",
        "00000000000000809c00002a940d27020a00a340878100680086004092f0f14800000c7000007ee3b9c960af005f",
        "d52b4bf1750e624855fc31b11a32c37213005aa347422a7008f0a127febfe1573e9af5c7295bdd1339e5327e1bdc",
        "72dd08ae191edf3516426ad3257a1b8fff35b8826a03527d8653620cd5927642faf76bf3fc4346ba0c235420b742",
        "7d4533befcb4209b148dfdc1d0fe1deaef00a3a882006b801e393ead9b00dcdedde7807714fd50533c2900000000",
        "00000000008c010054f0bc6c1500a3aa820080801e393eed9b00d2dfddc7847714e7434df1a40000000000000000",
        "00e8d700804b60f09f250000a341328100890086004092f0613300000c7000007dac6aa6439ab09c1dc74c56a311",
        "f7cfcd8793bf35cdfcf76c6448b297260d9048867f6ca0bc8a6b9ff219b3f2cdad19477e112afa3b203bb5098d4e",
        "fbec7a0004795f63a58fce393aa505999e79d8d4c933b35cb0a51b3e3f21e7db577c310a5282c17b7f15c81bbe8d",
        "3ac4a9154ec0659c49250048721957d2ac1f88eb63693ce1e4133733d8b71c8a70d8f7272c3db0cc92ca9a17919d",
        "2d526cb6e04f2606885abc9fb2780e772a0f93ae6e911d60acaa77f194169a46d2abaff1ca6fc310314c6c5ac600",
        "3d5057e9ee660a2d92761a55a81ac199164f327772d66209f39b420cde254cbf3c175a22f2aaee374793bd6791e8",
        "dbc7bcf281eb189d4052d5d624ff90adf8d8746d6df318305d434a1825c5c44b7a77d23a947e920ba480680920a3",
        "a9820095803e39de5a3701a43fbbd7847714e7a1a67852000000000000000000ac570020bae8d2790c00a340d781",
        "00ab0086004092f0a14800000c7000007ee41a73cf8297657ecab4fe5723b466c0759aa4d60fc685a964050e8f0c",
        "01369a100d05e286f0bc97e509530f07ae350c60e9a9730ebe82dc215182da4e07290e32ac7ba37b9e887575674e",
        "c6c1d4270b7b4c9d89578c76e8cf5345c6a7321fe2b7608b5fbbe6b11fc02bb1fdd5915682468068f92e0575ab1d",
        "56ab250d8bcd369ad930dd03dfb33e5bdafe3b3eb0b36c03374d31f4eb43a72670541f180421120df2f879ad845a",
        "6e8b089081cdabda47b33c30ebcf6beb4b21e5889ed64846a86f38c2e940a3c28200ab807e39be65affcf7bdfb75",
        "c3378f464d11122e00004056000000006681b8b29a56bcbf7ab687f3de57f83141051ae2e0dcc06416b86a60d150",
        "0258003c3a00a340948200c0803e771d37fa12749cbbdfdff0849ae2a547623c9e4c588a246105beffdf71e67d23",
        "a5487bfefb7fafdfbd3c19cece9f3f5f35a4cd1b36a1ded000af6f6fb2acafebebdb9bb7acafdbcbe6a6ae7ab576",
        "d7f3f696d2ebebc5e7ed2da5d7d78b797b4b617dbd98b7b714d6d68b797d4b616dbd98e72d85b5f5629e378fb575",
        "9bf39602eb0aaf1eac1703e7044601aa7480061c53bb6bb5bb8fb38103b78af78101f1820e89f08126bb90b381cb",
        "b78bf78101f1820e89f0820b70bb90b3820193b78af78101f1822599f0812f",
    );

        let platform = Arc::new(MfPlatformState::new());
        struct ClipSpec<'a> {
            name: &'a str,
            hex: &'a str,
            vid_fmt: Guid,
            aud_fmt: Option<Guid>,
            seeks: &'a [i64],
            exp_full_v: usize,
            max_seek_av_delta: i64,
        }
        let clips = [
            ClipSpec {
                name: "mp4_h264_aac",
                hex: AV_H264_AAC_MP4_HEX,
                vid_fmt: MF_VIDEO_FORMAT_NV12,
                aud_fmt: Some(MF_AUDIO_FORMAT_PCM),
                seeks: &[2_000_000, 4_000_000, 0, 4_000_000, 2_000_000, 0],
                exp_full_v: 18,
                max_seek_av_delta: 250_000,
            },
            ClipSpec {
                name: "mp4_hevc_bframes_aac",
                hex: AV_HEVC_AAC_MP4_HEX,
                vid_fmt: MF_VIDEO_FORMAT_NV12,
                aud_fmt: Some(MF_AUDIO_FORMAT_PCM),
                seeks: &[2_000_000, 4_000_000, 0, 4_000_000, 2_000_000, 0],
                exp_full_v: 18,
                // Accounts for unparsed MP4 `elst` offset (+2-frame ctts shift, 66.7ms).
                max_seek_av_delta: 750_000,
            },
            ClipSpec {
                name: "webm_vp9_10bit_opus",
                hex: AV_VP9_10_OPUS_WEBM_HEX,
                vid_fmt: MF_VIDEO_FORMAT_P010,
                aud_fmt: Some(MF_AUDIO_FORMAT_PCM),
                seeks: &[2_000_000, 4_000_000, 0, 4_000_000, 2_000_000, 0],
                exp_full_v: 18,
                max_seek_av_delta: 250_000,
            },
            ClipSpec {
                name: "webm_av1_opus",
                hex: AV_AV1_OPUS_WEBM_HEX,
                vid_fmt: MF_VIDEO_FORMAT_NV12,
                aud_fmt: Some(MF_AUDIO_FORMAT_PCM),
                seeks: &[2_000_000, 4_000_000, 0, 4_000_000, 2_000_000, 0],
                exp_full_v: 18,
                max_seek_av_delta: 250_000,
            },
            ClipSpec {
                name: "webm_vp9_vorbis",
                hex: AV_VP9_VORBIS_WEBM_HEX,
                vid_fmt: MF_VIDEO_FORMAT_NV12,
                aud_fmt: None,
                seeks: &[2_030_000, 4_030_000, 0, 4_030_000, 2_030_000, 0],
                exp_full_v: 18,
                max_seek_av_delta: 250_000,
            },
        ];

        for clip in &clips {
            let bytes = decode_hex(clip.hex);
            unsafe {
                let mut sr: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    platform.create_source_reader_from_bytes(bytes, &mut sr),
                    S_OK
                );
                let set_sel: abi_fn!(fn(*mut MfComObject, u32, i32) -> i32) = vslot(sr, 4);
                let set_cur: FnSrSetCurMt = vslot(sr, 7);
                let set_pos: abi_fn!(
                    fn(*mut MfComObject, *const Guid, *const MfPropVariant) -> i32
                ) = vslot(sr, 8);
                let read_smp: FnSrReadSample = vslot(sr, 9);
                let flush: abi_fn!(fn(*mut MfComObject, u32) -> i32) = vslot(sr, 10);
                let rel_sr: FnRelease = vslot(sr, 2);

                assert_eq!(set_sel(sr, MF_SOURCE_READER_ALL_STREAMS, 1), S_OK);

                let mut vmt: *mut MfComObject = ptr::null_mut();
                assert_eq!(platform.create_media_type(&mut vmt), S_OK);
                let sg: FnSetGuid = vslot(vmt, 24);
                let rel_mt: FnRelease = vslot(vmt, 2);
                assert_eq!(sg(vmt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
                assert_eq!(sg(vmt, &MF_MT_SUBTYPE, &clip.vid_fmt), S_OK);
                assert_eq!(
                    set_cur(
                        sr,
                        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                        ptr::null_mut(),
                        vmt
                    ),
                    S_OK
                );
                rel_mt(vmt);

                if let Some(afmt) = clip.aud_fmt {
                    let mut amt: *mut MfComObject = ptr::null_mut();
                    assert_eq!(platform.create_media_type(&mut amt), S_OK);
                    let sg: FnSetGuid = vslot(amt, 24);
                    assert_eq!(sg(amt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
                    assert_eq!(sg(amt, &MF_MT_SUBTYPE, &afmt), S_OK);
                    assert_eq!(
                        set_cur(
                            sr,
                            MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                            ptr::null_mut(),
                            amt
                        ),
                        S_OK
                    );
                    rel_mt(amt);
                }

                let drain_interleaved = |tag: &str| -> (Vec<i64>, Vec<i64>) {
                    let mut v_ts = Vec::new();
                    let mut a_ts = Vec::new();
                    let mut steps = 0usize;
                    loop {
                        steps += 1;
                        assert!(
                            steps < 500,
                            "{} {tag}: drain loop exceeded bound",
                            clip.name
                        );
                        let (mut actual, mut flags, mut ts) = (0u32, 0u32, 0i64);
                        let mut smp: *mut MfComObject = ptr::null_mut();
                        assert_eq!(
                            read_smp(
                                sr,
                                MF_SOURCE_READER_ANY_STREAM,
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
                            if actual == 0 {
                                v_ts.push(ts);
                            } else {
                                a_ts.push(ts);
                            }
                            let rel_smp: FnRelease = vslot(smp, 2);
                            rel_smp(smp);
                        }
                    }
                    // Verify strict non-decreasing HNS timestamp monotonicity per track.
                    for w in v_ts.windows(2) {
                        assert!(
                            w[1] >= w[0],
                            "{} {tag}: video PTS regressed {} -> {}",
                            clip.name,
                            w[0],
                            w[1]
                        );
                    }
                    for w in a_ts.windows(2) {
                        assert!(
                            w[1] >= w[0],
                            "{} {tag}: audio PTS regressed {} -> {}",
                            clip.name,
                            w[0],
                            w[1]
                        );
                    }
                    (v_ts, a_ts)
                };

                let (init_v, init_a) = drain_interleaved("initial");
                assert_eq!(
                    init_v.len(),
                    clip.exp_full_v,
                    "{} initial v count",
                    clip.name
                );
                assert!(!init_a.is_empty(), "{} initial a count", clip.name);

                // Drain control flag on ANY_STREAM reaches clean EOS after both tracks end.
                let (mut da, mut df, mut dts) = (0u32, 0u32, 0i64);
                let mut dsmp: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(
                        sr,
                        MF_SOURCE_READER_ANY_STREAM,
                        MF_SOURCE_READER_CONTROLF_DRAIN,
                        &mut da,
                        &mut df,
                        &mut dts,
                        &mut dsmp,
                    ),
                    S_OK
                );
                assert_ne!(df & MF_SOURCE_READERF_ENDOFSTREAM, 0);
                assert!(dsmp.is_null());

                let mut seen_by_pos: std::collections::HashMap<i64, (Vec<i64>, Vec<i64>)> =
                    std::collections::HashMap::new();
                for &seek_pos in clip.seeks {
                    let pv = MfPropVariant {
                        vt: VT_I8,
                        w_reserved1: 0,
                        w_reserved2: 0,
                        w_reserved3: 0,
                        payload: [seek_pos as u64, 0],
                    };
                    assert_eq!(set_pos(sr, &ZERO_GUID, &pv), S_OK);
                    let (v_ts, a_ts) = drain_interleaved(&format!("seek@{seek_pos}"));
                    assert!(
                        !v_ts.is_empty(),
                        "{} seek@{seek_pos} empty video",
                        clip.name
                    );
                    assert!(
                        !a_ts.is_empty(),
                        "{} seek@{seek_pos} empty audio",
                        clip.name
                    );
                    if seek_pos == 0 {
                        assert_eq!(v_ts, init_v, "{} seek@0 video mismatch", clip.name);
                        assert_eq!(a_ts, init_a, "{} seek@0 audio mismatch", clip.name);
                    } else {
                        let delta = (v_ts[0] - a_ts[0]).abs();
                        assert!(
                            delta <= clip.max_seek_av_delta,
                            "{} seek@{seek_pos} A/V delta {delta} > {}",
                            clip.name,
                            clip.max_seek_av_delta
                        );
                    }
                    if let Some((prev_v, prev_a)) = seen_by_pos.get(&seek_pos) {
                        assert_eq!(&v_ts, prev_v, "{} repeat seek@{seek_pos} v", clip.name);
                        assert_eq!(&a_ts, prev_a, "{} repeat seek@{seek_pos} a", clip.name);
                    } else {
                        seen_by_pos.insert(seek_pos, (v_ts, a_ts));
                    }
                }
                assert_eq!(flush(sr, MF_SOURCE_READER_ALL_STREAMS), S_OK);
                rel_sr(sr);
            }
        }
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn dxgi_device_manager_and_dxgi_buffer_source_reader_round_trip() {
        assert!(lookup_mfplat_export("MFCreateDXGIDeviceManager").is_some());
        assert!(lookup_mfplat_export("MFCreateDXGISurfaceBuffer").is_some());

        let platform = MfPlatformState::new();
        unsafe {
            // Stand-in D3D device & extra metadata object (reusing tracked IMFAttributes COM objects).
            let mut fake_dev: *mut MfComObject = ptr::null_mut();
            let mut fake_dev2: *mut MfComObject = ptr::null_mut();
            let mut meta_unk: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_attributes(&mut fake_dev, 0), S_OK);
            assert_eq!(platform.create_attributes(&mut fake_dev2, 0), S_OK);
            assert_eq!(platform.create_attributes(&mut meta_unk, 0), S_OK);

            // 1. MFCreateDXGIDeviceManager -> ResetDevice -> Open/Test/Lock/Unlock/GetVideoService/Close.
            let mut reset_token = 0u32;
            let mut mgr: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                platform.create_dxgi_device_manager(&mut reset_token, &mut mgr),
                S_OK
            );
            assert_ne!(reset_token, 0);

            let m_vt = (*mgr).lp_vtbl;
            let close_h: abi_fn!(fn(*mut MfComObject, *mut c_void) -> i32) =
                std::mem::transmute(*m_vt.add(3));
            let get_svc: abi_fn!(
                fn(*mut MfComObject, *mut c_void, *const Guid, *mut *mut c_void) -> i32
            ) = std::mem::transmute(*m_vt.add(4));
            let lock_dev: abi_fn!(
                fn(*mut MfComObject, *mut c_void, *const Guid, *mut *mut c_void, i32) -> i32
            ) = std::mem::transmute(*m_vt.add(5));
            let open_h: abi_fn!(fn(*mut MfComObject, *mut *mut c_void) -> i32) =
                std::mem::transmute(*m_vt.add(6));
            let reset_dev: abi_fn!(fn(*mut MfComObject, *mut c_void, u32) -> i32) =
                std::mem::transmute(*m_vt.add(7));
            let test_dev: abi_fn!(fn(*mut MfComObject, *mut c_void) -> i32) =
                std::mem::transmute(*m_vt.add(8));
            let unlock_dev: abi_fn!(fn(*mut MfComObject, *mut c_void, i32) -> i32) =
                std::mem::transmute(*m_vt.add(9));

            // Uninitialized handle open fails cleanly.
            let mut h1: *mut c_void = ptr::null_mut();
            assert_eq!(open_h(mgr, &mut h1), MF_E_DXGI_DEVICE_NOT_INITIALIZED);
            // Wrong reset token rejected.
            assert_eq!(
                reset_dev(mgr, fake_dev.cast(), reset_token.wrapping_add(1)),
                E_INVALIDARG
            );
            // Valid reset succeeds.
            assert_eq!(reset_dev(mgr, fake_dev.cast(), reset_token), S_OK);
            assert_eq!(open_h(mgr, &mut h1), S_OK);
            let mut h2: *mut c_void = ptr::null_mut();
            assert_eq!(open_h(mgr, &mut h2), S_OK);
            assert_eq!(test_dev(mgr, h1), S_OK);

            // Lock h1, verify non-blocking h2 contention returns MF_E_DXGI_VIDEO_DEVICE_LOCKED.
            let mut locked_dev: *mut c_void = ptr::null_mut();
            assert_eq!(
                lock_dev(mgr, h1, &IID_IMF_ATTRIBUTES, &mut locked_dev, 0),
                S_OK
            );
            assert_eq!(locked_dev, fake_dev.cast());
            let mut contended: *mut c_void = ptr::null_mut();
            assert_eq!(
                lock_dev(mgr, h2, &IID_IMF_ATTRIBUTES, &mut contended, 0),
                MF_E_DXGI_VIDEO_DEVICE_LOCKED
            );
            assert!(contended.is_null());
            assert_eq!(unlock_dev(mgr, h1, 0), S_OK);
            com_release_raw(locked_dev);

            // GetVideoService queries bound device.
            let mut svc: *mut c_void = ptr::null_mut();
            assert_eq!(get_svc(mgr, h1, &IID_IMF_ATTRIBUTES, &mut svc), S_OK);
            assert_eq!(svc, fake_dev.cast());
            com_release_raw(svc);

            // ResetDevice invalidates stale handle h1/h2.
            assert_eq!(reset_dev(mgr, fake_dev2.cast(), reset_token), S_OK);
            assert_eq!(test_dev(mgr, h1), MF_E_DXGI_NEW_VIDEO_DEVICE);
            assert_eq!(close_h(mgr, h1), S_OK);
            assert_eq!(close_h(mgr, h1), E_HANDLE);
            assert_eq!(close_h(mgr, h2), S_OK);

            // 2. MFCreateDXGISurfaceBuffer -> QI(IID_IMF_DXGI_BUFFER) & QI(IID_IMF_2D_BUFFER).
            let mut surf_buf: *mut c_void = ptr::null_mut();
            assert_eq!(
                MFCreateDXGISurfaceBuffer(
                    &IID_IMF_ATTRIBUTES,
                    fake_dev2.cast(),
                    7,
                    0,
                    &mut surf_buf
                ),
                S_OK
            );
            let mut dxgi_if: *mut c_void = ptr::null_mut();
            assert_eq!(
                com_query_interface_raw(surf_buf, &IID_IMF_DXGI_BUFFER, &mut dxgi_if),
                S_OK
            );
            let db_vt = (*(dxgi_if as *mut MfComObject)).lp_vtbl;
            let get_res: abi_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
                std::mem::transmute(*db_vt.add(3));
            let get_sub: abi_fn!(fn(*mut c_void, *mut u32) -> i32) =
                std::mem::transmute(*db_vt.add(4));
            let get_unk: abi_fn!(
                fn(*mut c_void, *const Guid, *const Guid, *mut *mut c_void) -> i32
            ) = std::mem::transmute(*db_vt.add(5));
            let set_unk: abi_fn!(fn(*mut c_void, *const Guid, *mut c_void) -> i32) =
                std::mem::transmute(*db_vt.add(6));

            let mut sub_idx = 0u32;
            assert_eq!(get_sub(dxgi_if, &mut sub_idx), S_OK);
            assert_eq!(sub_idx, 7);
            let mut got_res: *mut c_void = ptr::null_mut();
            assert_eq!(get_res(dxgi_if, &IID_IMF_ATTRIBUTES, &mut got_res), S_OK);
            assert_eq!(got_res, fake_dev2.cast());
            com_release_raw(got_res);

            let custom_guid = Guid::new(0x1111_2222, 0x3333, 0x4444, [1, 2, 3, 4, 5, 6, 7, 8]);
            assert_eq!(set_unk(dxgi_if, &custom_guid, meta_unk.cast()), S_OK);
            let mut got_unk: *mut c_void = ptr::null_mut();
            assert_eq!(
                get_unk(dxgi_if, &custom_guid, &IID_IMF_ATTRIBUTES, &mut got_unk),
                S_OK
            );
            assert_eq!(got_unk, meta_unk.cast());
            com_release_raw(got_unk);
            assert_eq!(set_unk(dxgi_if, &custom_guid, ptr::null_mut()), S_OK);
            assert_eq!(
                get_unk(dxgi_if, &custom_guid, &IID_IMF_ATTRIBUTES, &mut got_unk),
                MF_E_NOT_FOUND
            );
            com_release_raw(dxgi_if);
            com_release_raw(surf_buf);

            // 3. IMFSourceReader configured with MF_SOURCE_READER_D3D_MANAGER yields DXGI buffers.
            let mut y4m = b"YUV4MPEG2 W4 H4 F30:1 Ip A1:1 C420\nFRAME\n".to_vec();
            let frame_data: Vec<u8> = (0..24u8)
                .map(|i| i.wrapping_mul(9).wrapping_add(5))
                .collect();
            y4m.extend_from_slice(&frame_data);

            let bs_obj = alloc_mf_com(
                MfComPayload::ByteStream(Arc::new(MfByteStreamState::new(y4m))),
                Some(platform.tracker_arc()),
            );
            let mut sr_attrs: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_attributes(&mut sr_attrs, 1), S_OK);
            let mgr_ref = ComUnknownRef::from_borrowed(mgr.cast()).unwrap();
            assert_eq!(
                (*sr_attrs).as_attributes_store().unwrap().set_value(
                    MF_SOURCE_READER_D3D_MANAGER,
                    MfAttrValue::Unknown(Some(mgr_ref))
                ),
                S_OK
            );
            let mut sr_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_byte_stream_with_platform(
                    &platform,
                    bs_obj.cast(),
                    sr_attrs,
                    &mut sr_raw,
                ),
                S_OK
            );
            mf_release_impl(bs_obj);
            mf_release_impl(sr_attrs);
            let sr = sr_raw as *mut MfComObject;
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
            ) = std::mem::transmute(*(*sr).lp_vtbl.add(9));
            let (mut act, mut fl, mut ts) = (0u32, 0u32, 0i64);
            let mut smp: *mut MfComObject = ptr::null_mut();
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
            assert_eq!(fl & MF_SOURCE_READERF_ENDOFSTREAM, 0);
            let mut buf: *mut MfComObject = ptr::null_mut();
            let get_b: abi_fn!(fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32) =
                std::mem::transmute(*(*smp).lp_vtbl.add(40));
            assert_eq!(get_b(smp, 0, &mut buf), S_OK);

            // QueryInterface(IID_IMF_DXGI_BUFFER) returns bound device (fake_dev2).
            let mut s_dxgi: *mut c_void = ptr::null_mut();
            assert_eq!(
                com_query_interface_raw(buf.cast(), &IID_IMF_DXGI_BUFFER, &mut s_dxgi),
                S_OK
            );
            let s_get_res: abi_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
                std::mem::transmute(*(*(s_dxgi as *mut MfComObject)).lp_vtbl.add(3));
            let mut res_out: *mut c_void = ptr::null_mut();
            assert_eq!(s_get_res(s_dxgi, &IID_IMF_ATTRIBUTES, &mut res_out), S_OK);
            assert_eq!(res_out, fake_dev2.cast());
            com_release_raw(res_out);
            com_release_raw(s_dxgi);

            // QueryInterface(IID_IMF_2D_BUFFER) -> Lock2D / GetContiguousLength / ContiguousCopyTo / Unlock2D.
            let mut b2d: *mut c_void = ptr::null_mut();
            assert_eq!(
                com_query_interface_raw(buf.cast(), &IID_IMF_2D_BUFFER, &mut b2d),
                S_OK
            );
            let b2_vt = (*(b2d as *mut MfComObject)).lp_vtbl;
            let lock2d: abi_fn!(fn(*mut c_void, *mut *mut u8, *mut i32) -> i32) =
                std::mem::transmute(*b2_vt.add(3));
            let unlock2d: abi_fn!(fn(*mut c_void) -> i32) = std::mem::transmute(*b2_vt.add(4));
            let is_contig: abi_fn!(fn(*mut c_void, *mut i32) -> i32) =
                std::mem::transmute(*b2_vt.add(6));
            let get_clen: abi_fn!(fn(*mut c_void, *mut u32) -> i32) =
                std::mem::transmute(*b2_vt.add(7));
            let copy_to: abi_fn!(fn(*mut c_void, *mut u8, u32) -> i32) =
                std::mem::transmute(*b2_vt.add(8));

            let mut scan0: *mut u8 = ptr::null_mut();
            let mut pitch = 0i32;
            assert_eq!(lock2d(b2d, &mut scan0, &mut pitch), S_OK);
            assert_eq!(pitch, 4);
            let mut contig = 0i32;
            assert_eq!(is_contig(b2d, &mut contig), S_OK);
            assert_eq!(contig, 1);
            let mut clen = 0u32;
            assert_eq!(get_clen(b2d, &mut clen), S_OK);
            assert_eq!(clen as usize, frame_data.len());
            let mut copied = vec![0u8; frame_data.len()];
            assert_eq!(copy_to(b2d, copied.as_mut_ptr(), copied.len() as u32), S_OK);
            assert_eq!(copied, frame_data);
            assert_eq!(unlock2d(b2d), S_OK);
            com_release_raw(b2d);

            mf_release_impl(buf);
            mf_release_impl(smp);
            mf_release_impl(sr);
            mf_release_impl(mgr);
            mf_release_impl(meta_unk);
            mf_release_impl(fake_dev2);
            mf_release_impl(fake_dev);
        }
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn hdr10_hevc_av1_vp9_source_reader_p010_and_rgb32_tonemap() {
        const HDR10_HEVC_MP4_HEX: &str = "0000001c6674797069736f6d0000020069736f6d69736f326d7034310000000866726565000000546d646174000000094e01900403e80190800000001e4e01891833c286c41d4c0bb884d03e803d13404200989680000003003280000000192801af1d80f7205e77d8f48eed76bac39383599ecef5c661bc000003a36d6f6f760000006c6d766864000000000000000000000000000003e8000000320001000001000000000000000000000000010000000000000000000000000000000100000000000000000000000000004000000000000000000000000000000000000000000000000000000000000002000002ce7472616b0000005c746b686400000003000000000000000000000001000000000000003200000000000000000000000000000000000100000000000000000000000000000001000000000000000000000000000040000000004000000040000000000024656474730000001c656c73740000000000000001000000320000000000010000000002466d646961000000206d646864000000000000000000000000000028000000020055c400000000002d68646c72000000000000000076696465000000000000000000000000566964656f48616e646c657200000001f16d696e6600000014766d68640000000100000000000000000000002464696e660000001c6472656600000000000000010000000c75726c2000000001000001b17374626c0000014d7374736400000000000000010000013d68766331000000000000000100000000000000000000000000000000004000400048000000480000000000000001154c61766336322e31312e313030206c696278323635000000000000000000000018ffff000000a6687663430102200000009000000000001ef000fcfdfafa00000f04a00001001840010c01ffff02200000030090000003000003001e928090a10001002b42010102200000030090000003000003001ea0208104d964a924caf016a122012080000003008000000a04a2000100074401c172b4224027000200094e01900403e8019080001e4e01891833c286c41d4c0bb884d03e803d134042009896800000030032800000000a6669656c010000000013636f6c726e636c78000900100009000000001070617370000000010000000100000014627472740000000000002f80000000000000001873747473000000000000000100000001000002000000001c737473630000000000000001000000010000000100000001000000147374737a000000000000004c00000001000000147374636f00000000000000010000002c0000006175647461000000596d657461000000000000002168646c7200000000000000006d6469726170706c0000000000000000000000002c696c737400000024a9746f6f0000001c6461746100000001000000004c61766636322e332e313030";
        const HDR10_AV1_MP4_HEX: &str = "000000206674797069736f6d0000020069736f6d6176303169736f326d7034310000000866726565000000326d6461740a0d00000002afff9b5f2a1220120832191000b8000002400000248134ad4aa8fdb367f9132e1080df38000003186d6f6f760000006c6d766864000000000000000000000000000003e8000000320001000001000000000000000000000000010000000000000000000000000000000100000000000000000000000000004000000000000000000000000000000000000000000000000000000000000002000002437472616b0000005c746b686400000003000000000000000000000001000000000000003200000000000000000000000000000000000100000000000000000000000000000001000000000000000000000000000040000000004000000040000000000024656474730000001c656c73740000000000000001000000320000000000010000000001bb6d646961000000206d646864000000000000000000000000000028000000020055c400000000002d68646c72000000000000000076696465000000000000000000000000566964656f48616e646c657200000001666d696e6600000014766d68640000000100000000000000000000002464696e660000001c6472656600000000000000010000000c75726c2000000001000001267374626c000000c2737473640000000000000001000000b261763031000000000000000100000000000000000000000000000000004000400048000000480000000000000001184c61766336322e31312e313030206c6962616f6d2d617631000000000000000018ffff0000001b6176314381004c000a0d00000002afff9b5f2a122012080000000a6669656c010000000013636f6c726e636c78000900100009000000001070617370000000010000000100000014627472740000000000001a40000000000000001873747473000000000000000100000001000002000000001c737473630000000000000001000000010000000100000001000000147374737a000000000000002a00000001000000147374636f0000000000000001000000300000006175647461000000596d657461000000000000002168646c7200000000000000006d6469726170706c0000000000000000000000002c696c737400000024a9746f6f0000001c6461746100000001000000004c61766636322e332e313030";
        const HDR10_VP9_WEBM_HEX: &str = "1a45dfa39f4286810142f7810142f2810442f381084282847765626d428781024285810218538067010000000000022b114d9b74ba4dbb8b53ab841549a96653ac81a14dbb8b53ab841654ae6b53ac81d64dbb8c53ab841254c36753ac82012f4dbb8c53ab841c53bb6b53ac820215ec010000000000005900000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001549a966b02ad7b1830f42404d808c4c61766636322e332e31303057418c4c61766636322e332e31303044898840490000000000001654ae6bd4ae010000000000004bd7810173c588ea7ba045b344adb29c810022b59c83756e648881008685565f56503983810123e3838402faf080e09cb08140ba81409a810255b09055ba811055b1810955bb810955b981011254c367407f73739f63c08067c89945a387454e434f44455244878c4c61766636322e332e3130307373da63c08b63c588ea7ba045b344adb267c8a545a387454e434f4445524487984c61766336322e31312e313030206c69627670782d76703967c8a145a3884455524154494f4e44879330303a30303a30302e303530303030303030001f43b675dce78100a3d781000080924983425001f801fb041c120e0c2300001860000028a7ffff5c6b9f7008891ffedd80cbffb557bc9031254193ec275e2a56bfffde40bfb804448fff6ec065ffdaabde481892a0c9f613af152ac02800036f801c53bb6b91bb8fb38100b78af78101f18201b4f08103";

        let decode_hex = |hex: &str| -> Vec<u8> {
            let b = hex.as_bytes();
            (0..b.len())
                .step_by(2)
                .map(|i| {
                    u8::from_str_radix(std::str::from_utf8(&b[i..i + 2]).unwrap(), 16).unwrap()
                })
                .collect()
        };

        let platform = Arc::new(MfPlatformState::new());
        let clips = [
            ("hevc_mp4", HDR10_HEVC_MP4_HEX),
            ("av1_mp4", HDR10_AV1_MP4_HEX),
            ("vp9_webm", HDR10_VP9_WEBM_HEX),
        ];

        for (label, hex) in clips {
            let raw = decode_hex(hex);
            // SAFETY: Valid COM objects created in-process for test verification.
            unsafe {
                let mut bs: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    platform.create_memory_byte_stream(raw, &mut bs),
                    S_OK,
                    "{label}"
                );
                let mut sr_raw: *mut c_void = ptr::null_mut();
                assert_eq!(
                    create_source_reader_from_byte_stream_with_platform(
                        &platform,
                        bs.cast(),
                        ptr::null_mut(),
                        &mut sr_raw
                    ),
                    S_OK,
                    "{label}: create source reader"
                );
                let sr = sr_raw.cast::<MfComObject>();
                let get_nat: extern "win64" fn(
                    *mut MfComObject,
                    u32,
                    u32,
                    *mut *mut MfComObject,
                ) -> i32 = vslot(sr, 5);
                let get_cur: extern "win64" fn(
                    *mut MfComObject,
                    u32,
                    *mut *mut MfComObject,
                ) -> i32 = vslot(sr, 6);
                let set_cur: extern "win64" fn(
                    *mut MfComObject,
                    u32,
                    *mut u32,
                    *mut MfComObject,
                ) -> i32 = vslot(sr, 7);
                let read_smp: extern "win64" fn(
                    *mut MfComObject,
                    u32,
                    u32,
                    *mut u32,
                    *mut u32,
                    *mut i64,
                    *mut *mut MfComObject,
                ) -> i32 = vslot(sr, 9);
                let set_pos: extern "win64" fn(
                    *mut MfComObject,
                    *const Guid,
                    *const MfPropVariant,
                ) -> i32 = vslot(sr, 8);

                // 1. Native media type exposes HDR10 BT.2020 / PQ ST.2084 / limited range.
                let mut nat_mt: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    get_nat(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &mut nat_mt),
                    S_OK,
                    "{label}"
                );
                let get_u32: extern "win64" fn(*mut MfComObject, *const Guid, *mut u32) -> i32 =
                    vslot(nat_mt, 7);
                let mut prim = 0u32;
                let mut tf = 0u32;
                let mut mat = 0u32;
                let mut range = 0u32;
                assert_eq!(
                    get_u32(
                        nat_mt,
                        &crate::mfplat_h264::MF_MT_VIDEO_PRIMARIES,
                        &mut prim
                    ),
                    S_OK,
                    "{label}"
                );
                assert_eq!(
                    get_u32(
                        nat_mt,
                        &crate::mfplat_h264::MF_MT_TRANSFER_FUNCTION,
                        &mut tf
                    ),
                    S_OK,
                    "{label}"
                );
                assert_eq!(
                    get_u32(nat_mt, &crate::mfplat_h264::MF_MT_YUV_MATRIX, &mut mat),
                    S_OK,
                    "{label}"
                );
                assert_eq!(
                    get_u32(
                        nat_mt,
                        &crate::mfplat_h264::MF_MT_VIDEO_NOMINAL_RANGE,
                        &mut range
                    ),
                    S_OK,
                    "{label}"
                );
                assert_eq!(
                    prim,
                    crate::mfplat_h264::MF_VIDEO_PRIMARIES_BT2020,
                    "{label}"
                );
                assert_eq!(tf, crate::mfplat_h264::MF_VIDEO_TRANS_FUNC_2084, "{label}");
                assert_eq!(
                    mat,
                    crate::mfplat_h264::MF_VIDEO_TRANSFER_MATRIX_BT2020_10,
                    "{label}"
                );
                assert_eq!(range, crate::mfplat_h264::MF_NOMINAL_RANGE_WIDE, "{label}");
                mf_release_impl(nat_mt);

                // Helper to read one decoded frame in requested subtype.
                let read_one = |subtype: Guid| -> (Vec<u8>, u32, u32, u32, u32) {
                    let mut req_mt: *mut MfComObject = ptr::null_mut();
                    assert_eq!(platform.create_media_type(&mut req_mt), S_OK);
                    let set_g: extern "win64" fn(
                        *mut MfComObject,
                        *const Guid,
                        *const Guid,
                    ) -> i32 = vslot(req_mt, 24);
                    assert_eq!(set_g(req_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
                    assert_eq!(set_g(req_mt, &MF_MT_SUBTYPE, &subtype), S_OK);
                    let seek0 = MfPropVariant::from_i64(0);
                    assert_eq!(set_pos(sr, &ZERO_GUID, &seek0), S_OK);
                    assert_eq!(
                        set_cur(
                            sr,
                            MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                            ptr::null_mut(),
                            req_mt
                        ),
                        S_OK,
                        "{label}"
                    );
                    mf_release_impl(req_mt);

                    let mut cur_mt: *mut MfComObject = ptr::null_mut();
                    assert_eq!(
                        get_cur(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, &mut cur_mt),
                        S_OK
                    );
                    let cur_u32: extern "win64" fn(*mut MfComObject, *const Guid, *mut u32) -> i32 =
                        vslot(cur_mt, 7);
                    let (mut cp, mut ct, mut cm, mut cr) = (0u32, 0u32, 0u32, 0u32);
                    assert_eq!(
                        cur_u32(cur_mt, &crate::mfplat_h264::MF_MT_VIDEO_PRIMARIES, &mut cp),
                        S_OK
                    );
                    assert_eq!(
                        cur_u32(
                            cur_mt,
                            &crate::mfplat_h264::MF_MT_TRANSFER_FUNCTION,
                            &mut ct
                        ),
                        S_OK
                    );
                    assert_eq!(
                        cur_u32(cur_mt, &crate::mfplat_h264::MF_MT_YUV_MATRIX, &mut cm),
                        S_OK
                    );
                    assert_eq!(
                        cur_u32(
                            cur_mt,
                            &crate::mfplat_h264::MF_MT_VIDEO_NOMINAL_RANGE,
                            &mut cr
                        ),
                        S_OK
                    );
                    mf_release_impl(cur_mt);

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
                        S_OK,
                        "{label}"
                    );
                    assert!(!smp.is_null(), "{label}: expected decoded sample");
                    let convert: extern "win64" fn(*mut MfComObject, *mut *mut MfComObject) -> i32 =
                        vslot(smp, 41);
                    let mut buf: *mut MfComObject = ptr::null_mut();
                    assert_eq!(convert(smp, &mut buf), S_OK);
                    let lock: extern "win64" fn(
                        *mut MfComObject,
                        *mut *mut u8,
                        *mut u32,
                        *mut u32,
                    ) -> i32 = vslot(buf, 3);
                    let unlock: extern "win64" fn(*mut MfComObject) -> i32 = vslot(buf, 4);
                    let mut p: *mut u8 = ptr::null_mut();
                    let mut cur_len = 0u32;
                    assert_eq!(lock(buf, &mut p, ptr::null_mut(), &mut cur_len), S_OK);
                    let bytes = std::slice::from_raw_parts(p, cur_len as usize).to_vec();
                    assert_eq!(unlock(buf), S_OK);
                    mf_release_impl(buf);
                    mf_release_impl(smp);
                    (bytes, cp, ct, cm, cr)
                };

                // 2. P010 passthrough stays untouched (10-bit shifted left by 6, low 6 bits zero) with HDR10 attrs.
                let (p010, p_prim, p_tf, p_mat, p_rng) = read_one(MF_VIDEO_FORMAT_P010);
                assert_eq!(
                    p_prim,
                    crate::mfplat_h264::MF_VIDEO_PRIMARIES_BT2020,
                    "{label}"
                );
                assert_eq!(
                    p_tf,
                    crate::mfplat_h264::MF_VIDEO_TRANS_FUNC_2084,
                    "{label}"
                );
                assert_eq!(
                    p_mat,
                    crate::mfplat_h264::MF_VIDEO_TRANSFER_MATRIX_BT2020_10,
                    "{label}"
                );
                assert_eq!(p_rng, crate::mfplat_h264::MF_NOMINAL_RANGE_WIDE, "{label}");
                assert_eq!(p010.len(), 64 * 64 * 3, "{label}");
                for i in 0..(64 * 64) {
                    let word = u16::from_le_bytes([p010[i * 2], p010[i * 2 + 1]]);
                    assert_eq!(word & 0x3F, 0, "{label}: P010 low 6 bits must be 0");
                }
                let y_left = u16::from_le_bytes([p010[0], p010[1]]) >> 6;
                let y_right = u16::from_le_bytes([p010[63 * 2], p010[63 * 2 + 1]]) >> 6;
                assert!(
                    y_right > y_left + 500,
                    "{label}: P010 ramp missing ({y_left} -> {y_right})"
                );

                // 3. RGB32 tone-mapped SDR exposes BT.709/sRGB full-range attrs, non-washed-out monotonic ramp.
                let (bgra, r_prim, r_tf, r_mat, r_rng) = read_one(MF_VIDEO_FORMAT_RGB32);
                assert_eq!(
                    r_prim,
                    crate::mfplat_h264::MF_VIDEO_PRIMARIES_BT709,
                    "{label}"
                );
                assert_eq!(
                    r_tf,
                    crate::mfplat_h264::MF_VIDEO_TRANS_FUNC_SRGB,
                    "{label}"
                );
                assert_eq!(
                    r_mat,
                    crate::mfplat_h264::MF_VIDEO_TRANSFER_MATRIX_BT709,
                    "{label}"
                );
                assert_eq!(
                    r_rng,
                    crate::mfplat_h264::MF_NOMINAL_RANGE_NORMAL,
                    "{label}"
                );
                assert_eq!(bgra.len(), 64 * 64 * 4, "{label}");
                let row_off = 32 * 64 * 4;
                let dark = bgra[row_off + 2];
                let mid = bgra[row_off + 32 * 4 + 2];
                let bright = bgra[row_off + 63 * 4 + 2];
                assert_eq!(bgra[row_off + 3], 0xFF);
                assert!(
                    dark < 20,
                    "{label}: dark end should not be washed out, got {dark}"
                );
                assert!(
                    bright > 200,
                    "{label}: bright end should reach strong SDR white, got {bright}"
                );
                assert!(
                    dark < mid && mid < bright,
                    "{label}: tone-mapped luminance not monotonic: {dark}, {mid}, {bright}"
                );

                mf_release_impl(sr);
                mf_release_impl(bs);
            }
        }
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn bytestream_closed_eos_and_standalone_2dbuffer() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let platform = MfPlatformState::new();
        assert_eq!(platform.startup(0x0002_0070, 0), S_OK);
        unsafe {
            // 1. IMFByteStream position, read, EOF, and closed-stream semantics.
            let mut bs: *mut MfComObject = ptr::null_mut();
            let payload = b"YUV4MPEG2 W4 H4\n".to_vec();
            assert_eq!(
                platform.create_memory_byte_stream(payload.clone(), &mut bs),
                S_OK
            );
            let bs_vt = (*bs).lp_vtbl;
            let get_caps: abi_fn!(fn(*mut MfComObject, *mut u32) -> i32) =
                std::mem::transmute(*bs_vt.add(3));
            let get_len: abi_fn!(fn(*mut MfComObject, *mut u64) -> i32) =
                std::mem::transmute(*bs_vt.add(4));
            let get_pos: abi_fn!(fn(*mut MfComObject, *mut u64) -> i32) =
                std::mem::transmute(*bs_vt.add(6));
            let set_pos: abi_fn!(fn(*mut MfComObject, u64) -> i32) =
                std::mem::transmute(*bs_vt.add(7));
            let is_eos: abi_fn!(fn(*mut MfComObject, *mut i32) -> i32) =
                std::mem::transmute(*bs_vt.add(8));
            let read: abi_fn!(fn(*mut MfComObject, *mut u8, u32, *mut u32) -> i32) =
                std::mem::transmute(*bs_vt.add(9));
            let seek: abi_fn!(fn(*mut MfComObject, u32, i64, u32, *mut u64) -> i32) =
                std::mem::transmute(*bs_vt.add(15));
            let close: abi_fn!(fn(*mut MfComObject) -> i32) = std::mem::transmute(*bs_vt.add(17));

            let mut caps = 0u32;
            assert_eq!(get_caps(bs, &mut caps), S_OK);
            assert_eq!(caps, MFBYTESTREAM_IS_READABLE | MFBYTESTREAM_IS_SEEKABLE);

            let mut len = 0u64;
            assert_eq!(get_len(bs, &mut len), S_OK);
            assert_eq!(len, payload.len() as u64);

            let mut eos = 1i32;
            assert_eq!(is_eos(bs, &mut eos), S_OK);
            assert_eq!(eos, 0);

            let mut buf = [0u8; 9];
            let mut got = 0u32;
            assert_eq!(read(bs, buf.as_mut_ptr(), 9, &mut got), S_OK);
            assert_eq!(got, 9);
            assert_eq!(&buf, b"YUV4MPEG2");

            let mut pos = 0u64;
            assert_eq!(get_pos(bs, &mut pos), S_OK);
            assert_eq!(pos, 9);

            assert_eq!(set_pos(bs, len), S_OK);
            assert_eq!(is_eos(bs, &mut eos), S_OK);
            assert_eq!(eos, 1);

            assert_eq!(close(bs), S_OK);
            assert_eq!(get_caps(bs, &mut caps), S_OK);
            assert_eq!(caps, 0);
            assert_eq!(is_eos(bs, &mut eos), MF_E_INVALIDREQUEST);
            assert_eq!(read(bs, buf.as_mut_ptr(), 4, &mut got), MF_E_INVALIDREQUEST);
            assert_eq!(seek(bs, 0, 0, 0, &mut pos), MF_E_INVALIDREQUEST);
            mf_release_impl(bs);

            // 2. Standalone MFCreateDXGISurfaceBuffer(IID_IUNKNOWN, null, ...) -> QI(IID_IMF_2D_BUFFER).
            let before = default_mf_platform().active_object_count();
            let mut surf: *mut c_void = ptr::null_mut();
            assert_eq!(
                MFCreateDXGISurfaceBuffer(&IID_IUNKNOWN, ptr::null_mut(), 0, 0, &mut surf),
                S_OK
            );
            let mut b2d: *mut c_void = ptr::null_mut();
            assert_eq!(
                com_query_interface_raw(surf, &IID_IMF_2D_BUFFER, &mut b2d),
                S_OK
            );
            let b2_vt = (*(b2d as *mut MfComObject)).lp_vtbl;
            let lock2d: abi_fn!(fn(*mut c_void, *mut *mut u8, *mut i32) -> i32) =
                std::mem::transmute(*b2_vt.add(3));
            let unlock2d: abi_fn!(fn(*mut c_void) -> i32) = std::mem::transmute(*b2_vt.add(4));
            let is_contig: abi_fn!(fn(*mut c_void, *mut i32) -> i32) =
                std::mem::transmute(*b2_vt.add(6));
            let get_clen: abi_fn!(fn(*mut c_void, *mut u32) -> i32) =
                std::mem::transmute(*b2_vt.add(7));

            let mut scan0: *mut u8 = ptr::null_mut();
            let mut pitch = -1i32;
            assert_eq!(lock2d(b2d, &mut scan0, &mut pitch), S_OK);
            assert!(!scan0.is_null());
            assert_eq!(pitch, 0);
            let mut contig = 0i32;
            assert_eq!(is_contig(b2d, &mut contig), S_OK);
            assert_eq!(contig, 1);
            let mut clen = 99u32;
            assert_eq!(get_clen(b2d, &mut clen), S_OK);
            assert_eq!(clen, 0);
            assert_eq!(unlock2d(b2d), S_OK);

            com_release_raw(b2d);
            com_release_raw(surf);
            assert_eq!(default_mf_platform().active_object_count(), before);
        }
        assert_eq!(platform.shutdown(), S_OK);
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn imf2d_buffer_negative_bottom_up_stride_contract() {
        let width = 3u32;
        let height = 4u32;
        let pitch = 16i32; // padded beyond width * 4 = 12 bytes
        let total = (pitch as usize) * (height as usize);
        let top_down: Vec<u8> = (0..total as u8).collect();

        let backing = Arc::new(MfMediaBufferState::new(total, 16).unwrap());
        let state = Arc::new(MfDxgiBufferState::new(
            None, 0, true, width, height, pitch, backing,
        ));
        let plat = MfPlatformState::new();
        let tracker = plat.tracker_arc();
        let b2d = alloc_mf_com(MfComPayload::Buffer2D(state), Some(tracker));

        unsafe {
            let vt = (*b2d).lp_vtbl;
            let lock2d: abi_fn!(fn(*mut MfComObject, *mut *mut u8, *mut i32) -> i32) =
                std::mem::transmute(*vt.add(3));
            let unlock2d: abi_fn!(fn(*mut MfComObject) -> i32) = std::mem::transmute(*vt.add(4));
            let get_scan: abi_fn!(fn(*mut MfComObject, *mut *mut u8, *mut i32) -> i32) =
                std::mem::transmute(*vt.add(5));
            let is_contig: abi_fn!(fn(*mut MfComObject, *mut i32) -> i32) =
                std::mem::transmute(*vt.add(6));
            let copy_to: abi_fn!(fn(*mut MfComObject, *mut u8, u32) -> i32) =
                std::mem::transmute(*vt.add(8));
            let copy_from: abi_fn!(fn(*mut MfComObject, *const u8, u32) -> i32) =
                std::mem::transmute(*vt.add(9));

            // IsContiguous must be FALSE for bottom-up buffers.
            let mut contig = 1i32;
            assert_eq!(is_contig(b2d, &mut contig), S_OK);
            assert_eq!(contig, 0);

            // Unlock2D before Lock2D returns MF_E_INVALIDREQUEST.
            assert_eq!(unlock2d(b2d), MF_E_INVALIDREQUEST);

            // Write top-down rows via ContiguousCopyFrom -> stored bottom-up.
            assert_eq!(
                copy_from(b2d, top_down.as_ptr(), top_down.len() as u32),
                S_OK
            );

            // Lock2D returns scanline0 pointing to the LAST memory row and negative pitch.
            let mut scan0: *mut u8 = ptr::null_mut();
            let mut l_pitch = 0i32;
            assert_eq!(lock2d(b2d, &mut scan0, &mut l_pitch), S_OK);
            assert_eq!(l_pitch, -pitch);

            let mut scan0_q: *mut u8 = ptr::null_mut();
            let mut l_pitch_q = 0i32;
            assert_eq!(get_scan(b2d, &mut scan0_q, &mut l_pitch_q), S_OK);
            assert_eq!(scan0_q, scan0);
            assert_eq!(l_pitch_q, -pitch);

            for row in 0..height as isize {
                let row_ptr = scan0.offset(row * l_pitch as isize);
                let got_row = std::slice::from_raw_parts(row_ptr, pitch as usize);
                let exp_off = (row as usize) * (pitch as usize);
                assert_eq!(got_row, &top_down[exp_off..exp_off + pitch as usize]);
            }
            assert_eq!(unlock2d(b2d), S_OK);

            // ContiguousCopyTo returns exact top-down rows again.
            let mut roundtrip = vec![0u8; top_down.len()];
            assert_eq!(
                copy_to(b2d, roundtrip.as_mut_ptr(), roundtrip.len() as u32),
                S_OK
            );
            assert_eq!(roundtrip, top_down);

            // Buffer too small returns MF_E_BUFFERTOOSMALL.
            let mut small = [0u8; 4];
            assert_eq!(
                copy_to(b2d, small.as_mut_ptr(), small.len() as u32),
                MF_E_BUFFERTOOSMALL
            );

            // Explicit negative pitch at construction behaves identically.
            let backing2 = Arc::new(MfMediaBufferState::new(total, 16).unwrap());
            let state2 = Arc::new(MfDxgiBufferState::new(
                None, 0, false, width, height, -pitch, backing2,
            ));
            let b2d2 = alloc_mf_com(MfComPayload::Buffer2D(state2), Some(plat.tracker_arc()));
            let mut scan2: *mut u8 = ptr::null_mut();
            let mut pitch2 = 0i32;
            assert_eq!(lock2d(b2d2, &mut scan2, &mut pitch2), S_OK);
            assert_eq!(pitch2, -pitch);
            assert_eq!(unlock2d(b2d2), S_OK);
            mf_release_impl(b2d2);

            mf_release_impl(b2d);
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    fn xorshift64_mf(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn hardening_edge_cases_mf_com_pointers_and_overflows() {
        let plat = MfPlatformState::new();
        let bad_ptrs: &[usize] = &[
            0,
            1,
            0x100,
            0xFFFF,
            0xDEAD_BEEF_DEAD_BEEF,
            0x8000_0000_0000_0000,
            usize::MAX,
        ];

        // Non-canonical and low pointers must be rejected by guest pointer validators.
        for &addr in bad_ptrs {
            assert!(!is_valid_guest_ptr(addr as *const u8));
            assert!(!is_valid_guest_mut_ptr(addr as *mut u8));
        }

        // MfDxgiBufferState with pitch == i32::MIN must not panic on negation.
        let backing = Arc::new(MfMediaBufferState::new(64, 16).unwrap());
        let state = Arc::new(MfDxgiBufferState::new(
            None,
            0,
            true,
            4,
            4,
            i32::MIN,
            backing,
        ));
        let (_scan0, pitch) = state.scanline0_and_pitch();
        assert_eq!(pitch, -i32::MAX);
        assert_eq!(state.write_contiguous_bytes(&[0u8; 65]), E_INVALIDARG);
        assert_eq!(state.write_contiguous_bytes(&[1u8; 16]), S_OK);
        let _ = state.read_contiguous_bytes();

        // IMFMediaBuffer bounds & lock underflow checks.
        assert!(MfMediaBufferState::new(MF_MAX_BUFFER_BYTES + 1, 16).is_err());
        assert!(MfMediaBufferState::new(16, 3).is_err());
        let buf_state = Arc::new(MfMediaBufferState::new(32, 16).unwrap());
        let buf_obj = alloc_mf_com(
            MfComPayload::MediaBuffer(buf_state.clone()),
            Some(plat.tracker_arc()),
        );
        assert_eq!(buf_state.unlock(), MF_E_INVALIDREQUEST);
        assert_eq!(buf_state.set_current_length(33), E_INVALIDARG);
        assert_eq!(buf_state.write_bytes(&[0u8; 33]), MF_E_BUFFERTOOSMALL);
        for &addr in bad_ptrs {
            unsafe {
                let hr_lock = mf_buf_lock_impl(
                    buf_obj,
                    addr as *mut *mut u8,
                    ptr::null_mut(),
                    ptr::null_mut(),
                );
                assert_eq!(hr_lock, E_POINTER);
                let hr_cur = mf_buf_get_current_length_impl(buf_obj, addr as *mut u32);
                assert_eq!(hr_cur, E_POINTER);
                let hr_max = mf_buf_get_max_length_impl(buf_obj, addr as *mut u32);
                assert_eq!(hr_max, E_POINTER);
            }
        }

        // IMFSample out-of-range indices and bad pointers.
        let sample_obj = alloc_mf_com(
            MfComPayload::Sample(Arc::new(MfSampleState::new())),
            Some(plat.tracker_arc()),
        );
        unsafe {
            let mut out_buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                mf_sample_get_buffer_by_index_impl(sample_obj, 0, &mut out_buf),
                E_INVALIDARG
            );
            assert_eq!(
                mf_sample_get_buffer_by_index_impl(sample_obj, u32::MAX, &mut out_buf),
                E_INVALIDARG
            );
            assert_eq!(
                mf_sample_remove_buffer_by_index_impl(sample_obj, 0),
                E_INVALIDARG
            );
            assert_eq!(
                mf_sample_remove_buffer_by_index_impl(sample_obj, u32::MAX),
                E_INVALIDARG
            );
            assert_eq!(
                mf_sample_add_buffer_impl(sample_obj, ptr::null_mut()),
                E_INVALIDARG
            );
            assert_eq!(
                mf_sample_add_buffer_impl(
                    sample_obj,
                    0xDEAD_BEEF_DEAD_BEEFusize as *mut MfComObject
                ),
                E_INVALIDARG
            );
            assert_eq!(
                mf_sample_copy_to_buffer_impl(sample_obj, ptr::null_mut()),
                E_POINTER
            );
            assert_eq!(
                mf_sample_copy_to_buffer_impl(
                    sample_obj,
                    0xDEAD_BEEF_DEAD_BEEFusize as *mut MfComObject
                ),
                E_INVALIDARG
            );
            assert_eq!(
                mf_sample_convert_to_contiguous_buffer_impl(sample_obj, &mut out_buf),
                E_UNEXPECTED
            );
        }

        // IMFSourceReader negative seek and invalid stream indices / pointers.
        let pcm = vec![0u8; 480 * 4];
        let wav = build_synthetic_wav(1, 2, 48_000, 16, &pcm);
        let parsed = parse_media_source_bytes(&wav).unwrap();
        let sr_state = Arc::new(MfSourceReaderState::new_with_d3d_manager(
            parsed,
            Some(plat.tracker_arc()),
            None,
        ));
        // Direct seek_to_100ns with negative/extreme values must not panic.
        sr_state.seek_to_100ns(i64::MIN);
        sr_state.seek_to_100ns(-1);
        sr_state.seek_to_100ns(i64::MAX);
        assert_eq!(
            sr_state.resolve_stream_index(1),
            Err(MF_E_INVALIDSTREAMNUMBER)
        );
        assert_eq!(
            sr_state.resolve_stream_index(u32::MAX),
            Err(MF_E_INVALIDSTREAMNUMBER)
        );
        let sr_obj = alloc_mf_com(
            MfComPayload::SourceReader(sr_state),
            Some(plat.tracker_arc()),
        );
        unsafe {
            let neg_pv = MfPropVariant::from_i64(-100);
            assert_eq!(
                mf_sr_set_current_position_impl(sr_obj, ptr::null(), &neg_pv),
                E_INVALIDARG
            );
            let big_u64 = MfPropVariant::from_u64(u64::MAX);
            assert_eq!(
                mf_sr_set_current_position_impl(sr_obj, ptr::null(), &big_u64),
                E_INVALIDARG
            );
            let bad_vt = MfPropVariant::from_u32(5);
            assert_eq!(
                mf_sr_set_current_position_impl(sr_obj, ptr::null(), &bad_vt),
                E_INVALIDARG
            );
            let bad_fmt = Guid::new(1, 2, 3, [4; 8]);
            let ok_pv = MfPropVariant::from_i64(0);
            assert_eq!(
                mf_sr_set_current_position_impl(sr_obj, &bad_fmt, &ok_pv),
                MF_E_UNSUPPORTED_TIME_FORMAT
            );
            assert_eq!(
                mf_sr_set_current_position_impl(
                    sr_obj,
                    ptr::null(),
                    0xDEAD_BEEF_DEAD_BEEFusize as *const MfPropVariant
                ),
                E_POINTER
            );
            assert_eq!(
                mf_sr_set_current_media_type_impl(sr_obj, 0, ptr::null_mut(), ptr::null_mut()),
                E_POINTER
            );
        }

        // Cleanup.
        unsafe {
            mf_release_impl(sr_obj);
            mf_release_impl(sample_obj);
            mf_release_impl(buf_obj);
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn fuzz_mf_com_1000_cases_no_panics() {
        let mut rng = 0x5EED_0714_C0F0_0001u64;
        let plat = MfPlatformState::new();
        let pcm = vec![0u8; 240 * 4];
        let wav = build_synthetic_wav(1, 2, 48_000, 16, &pcm);
        let parsed = parse_media_source_bytes(&wav).unwrap();
        let sr_state = Arc::new(MfSourceReaderState::new_with_d3d_manager(
            parsed,
            Some(plat.tracker_arc()),
            None,
        ));
        let sr_obj = alloc_mf_com(
            MfComPayload::SourceReader(sr_state.clone()),
            Some(plat.tracker_arc()),
        );
        let buf_state = Arc::new(MfMediaBufferState::new(128, 16).unwrap());
        let buf_obj = alloc_mf_com(
            MfComPayload::MediaBuffer(buf_state.clone()),
            Some(plat.tracker_arc()),
        );
        let b2d_state = Arc::new(MfDxgiBufferState::new(
            None,
            0,
            true,
            8,
            4,
            -32,
            Arc::new(MfMediaBufferState::new(128, 16).unwrap()),
        ));
        let b2d_obj = alloc_mf_com(
            MfComPayload::Buffer2D(b2d_state.clone()),
            Some(plat.tracker_arc()),
        );
        let sample_obj = alloc_mf_com(
            MfComPayload::Sample(Arc::new(MfSampleState::new())),
            Some(plat.tracker_arc()),
        );
        let mt_obj = alloc_mf_com(
            MfComPayload::MediaType(Arc::new(MfAttributesStore::new())),
            Some(plat.tracker_arc()),
        );

        let bad_ptrs: &[usize] = &[0, 0x42, 0xDEAD_BEEF_DEAD_BEEF, usize::MAX];

        for _ in 0..1000usize {
            let r = xorshift64_mf(&mut rng);
            let op = r % 10;
            let bad = bad_ptrs[((r >> 8) as usize) % bad_ptrs.len()];
            match op {
                0 => {
                    let pos = (xorshift64_mf(&mut rng) as i64).wrapping_sub(i64::MAX / 2);
                    sr_state.seek_to_100ns(pos);
                }
                1 => {
                    let idx = xorshift64_mf(&mut rng) as u32;
                    let _ = sr_state.resolve_stream_index(idx);
                }
                2 => {
                    let new_len = (xorshift64_mf(&mut rng) as usize) % 256;
                    let _ = buf_state.set_current_length(new_len);
                }
                3 => {
                    if (r & 0x10) != 0 {
                        let _ = buf_state.lock();
                    } else {
                        let _ = buf_state.unlock();
                    }
                }
                4 => {
                    let n = (xorshift64_mf(&mut rng) as usize) % 160;
                    let data = vec![r as u8; n];
                    let _ = buf_state.write_bytes(&data);
                    let _ = b2d_state.write_contiguous_bytes(&data);
                    let _ = b2d_state.read_contiguous_bytes();
                }
                5 => unsafe {
                    let _ = mf_sample_get_total_length_impl(sample_obj, bad as *mut u32);
                    let _ = mf_sample_remove_buffer_by_index_impl(sample_obj, r as u32);
                    let _ = mf_sample_add_buffer_impl(sample_obj, bad as *mut MfComObject);
                },
                6 => unsafe {
                    let _ = mf_buf2d_lock2d_impl(b2d_obj, bad as *mut *mut u8, bad as *mut i32);
                    let _ = mf_buf2d_contiguous_copy_to_impl(b2d_obj, bad as *mut u8, r as u32);
                    let _ = mf_buf2d_contiguous_copy_from_impl(b2d_obj, bad as *const u8, r as u32);
                },
                7 => unsafe {
                    let mut out_mt: *mut MfComObject = ptr::null_mut();
                    let _ = mf_sr_get_native_media_type_impl(
                        sr_obj,
                        r as u32,
                        (r >> 32) as u32,
                        &mut out_mt,
                    );
                    if !out_mt.is_null() {
                        mf_release_impl(out_mt);
                    }
                },
                8 => unsafe {
                    let mut flags = 0u32;
                    let _ = mf_mt_is_equal_impl(mt_obj, bad as *mut MfComObject, &mut flags);
                    let _ = mf_mt_get_major_type_impl(mt_obj, bad as *mut Guid);
                },
                _ => unsafe {
                    let pv = MfPropVariant::from_i64(r as i64);
                    let _ = mf_sr_set_current_position_impl(sr_obj, ptr::null(), &pv);
                },
            }
        }

        unsafe {
            mf_release_impl(mt_obj);
            mf_release_impl(sample_obj);
            mf_release_impl(b2d_obj);
            mf_release_impl(buf_obj);
            mf_release_impl(sr_obj);
        }
        assert_eq!(plat.active_object_count(), 0);
    }
}
