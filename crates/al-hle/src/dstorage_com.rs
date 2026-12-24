//! Real Win64 COM `lpVtbl` bridge for DirectStorage (`dstorage.dll`), backed by
//! [`VfsRouter`] sandboxed file I/O, [`AsyncWorkerPool`] concurrent streaming threads,
//! [`ThreadingRuntime`] events, and [`D3D12ComBridge`] GPU resource uploads & fence signals.
// Specs:
// - Microsoft DirectStorage (`dstorage.h`): `DStorageGetFactory`, `IDStorageFactory`,
//   `IDStorageQueue`, `IDStorageQueue1`, `IDStorageFile`, `IDStorageStatusArray`

use crate::d3d12_com::{
    D3D12ComBridge, Guid, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, IID_IUNKNOWN, S_OK,
};
use crate::threading::{AsyncWorkerPool, ThreadingRuntime};
use crate::vfs::{VfsHandle, VfsRouter};
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

const COM_MAGIC: u32 = 0x4453_544F; // "DSTO"
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;

/// `IDStorageFactory` (`6924ea0c-c3cd-4826-b10a-f64f4ed927c1`).
pub const IID_IDSTORAGE_FACTORY: Guid = Guid {
    data1: 0x6924_ea0c,
    data2: 0xc3cd,
    data3: 0x4826,
    data4: [0xb1, 0x0a, 0xf6, 0x4f, 0x4e, 0xd9, 0x27, 0xc1],
};

/// `IDStorageQueue` (`cfdbd83f-9e06-4fda-8ea5-69042137f49b`).
pub const IID_IDSTORAGE_QUEUE: Guid = Guid {
    data1: 0xcfdb_d83f,
    data2: 0x9e06,
    data3: 0x4fda,
    data4: [0x8e, 0xa5, 0x69, 0x04, 0x21, 0x37, 0xf4, 0x9b],
};

/// `IDStorageQueue1` (`dd2f482c-5eff-41e8-9c9e-d2374b278128`).
pub const IID_IDSTORAGE_QUEUE1: Guid = Guid {
    data1: 0xdd2f_482c,
    data2: 0x5eff,
    data3: 0x41e8,
    data4: [0x9c, 0x9e, 0xd2, 0x37, 0x4b, 0x27, 0x81, 0x28],
};

/// `IDStorageFile` (`5de95e7b-955a-4868-a73c-243b29f4b8da`).
pub const IID_IDSTORAGE_FILE: Guid = Guid {
    data1: 0x5de9_5e7b,
    data2: 0x955a,
    data3: 0x4868,
    data4: [0xa7, 0x3c, 0x24, 0x3b, 0x29, 0xf4, 0xb8, 0xda],
};

/// `IDStorageStatusArray` (`82397587-7cd5-453b-a02e-31379bd64656`).
pub const IID_IDSTORAGE_STATUS_ARRAY: Guid = Guid {
    data1: 0x8239_7587,
    data2: 0x7cd5,
    data3: 0x453b,
    data4: [0xa0, 0x2e, 0x31, 0x37, 0x9b, 0xd6, 0x46, 0x56],
};

pub const DSTORAGE_REQUEST_SOURCE_FILE: u64 = 0;
pub const DSTORAGE_REQUEST_SOURCE_MEMORY: u64 = 1;

pub const DSTORAGE_REQUEST_DESTINATION_MEMORY: u64 = 0;
pub const DSTORAGE_REQUEST_DESTINATION_BUFFER: u64 = 1;
pub const DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION: u64 = 2;

pub const DSTORAGE_COMPRESSION_FORMAT_NONE: u8 = 0;
pub const DSTORAGE_COMPRESSION_FORMAT_GDEFLATE: u8 = 1;

/// Maximum queue capacity per DirectStorage `dstorage.h` (`DSTORAGE_MAX_QUEUE_CAPACITY`).
pub const DSTORAGE_MAX_QUEUE_CAPACITY: u16 = 8192;
/// Maximum status array capacity allowed by this runtime.
pub const DSTORAGE_MAX_STATUS_ARRAY_CAPACITY: u32 = 65536;
/// Maximum single request payload size (128 MiB) to guard against OOM/integer overflow.
pub const MAX_DSTORAGE_REQUEST_BYTES: usize = 128 * 1024 * 1024;
/// Maximum configurable staging buffer size (256 MiB).
pub const MAX_DSTORAGE_STAGING_BUFFER_BYTES: u32 = 256 * 1024 * 1024;
/// Maximum live DirectStorage queues per bridge.
pub const MAX_DSTORAGE_QUEUES: usize = 256;
/// Maximum live DirectStorage status arrays per bridge.
pub const MAX_DSTORAGE_STATUS_ARRAYS: usize = 1024;
/// Maximum live DirectStorage open files per bridge.
pub const MAX_DSTORAGE_OPEN_FILES: usize = 4096;
/// Maximum queued batches awaiting worker execution per queue.
pub const MAX_DSTORAGE_SUBMITTED_BATCHES: usize = 256;

const GDEFLATE_ID: u8 = 0x04;
const GDEFLATE_MAGIC: u8 = GDEFLATE_ID ^ 0xFF;
const GDEFLATE_TILE_SIZE: usize = 65_536;
const MAX_GDEFLATE_TILES: usize = 4096;

/// Parsed 8-byte GDeflate tile-stream header (`TileStreamHeader`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GDeflateStreamHeader {
    pub id: u8,
    pub magic: u8,
    pub num_tiles: u16,
    pub tile_size_idx: u8,
    pub last_tile_size: u32,
}

impl GDeflateStreamHeader {
    /// Parses and validates an 8-byte GDeflate tile-stream header.
    pub fn parse(input: &[u8]) -> Result<Self, i32> {
        if input.len() < 8 {
            return Err(E_INVALIDARG);
        }
        let id = input[0];
        let magic = input[1];
        if id != GDEFLATE_ID || magic != GDEFLATE_MAGIC {
            return Err(E_INVALIDARG);
        }
        let num_tiles = u16::from_le_bytes([input[2], input[3]]);
        if num_tiles == 0 || usize::from(num_tiles) > MAX_GDEFLATE_TILES {
            return Err(E_INVALIDARG);
        }
        let flags = u32::from_le_bytes([input[4], input[5], input[6], input[7]]);
        let tile_size_idx = (flags & 0x03) as u8;
        let reserved_lo = (flags >> 2) & 0x03;
        let last_tile_size = (flags >> 4) & 0x0003_FFFF;
        let reserved_hi = flags >> 22;
        if tile_size_idx != 0 || reserved_lo != 0 || reserved_hi != 0 {
            return Err(E_INVALIDARG);
        }
        let tile_size = GDEFLATE_TILE_SIZE as u32;
        if last_tile_size > tile_size {
            return Err(E_INVALIDARG);
        }
        Ok(Self {
            id,
            magic,
            num_tiles,
            tile_size_idx,
            last_tile_size,
        })
    }

    /// Computes total uncompressed output size with strict overflow and anti-OOM guards.
    pub fn total_uncompressed_size(self) -> Result<usize, i32> {
        let n = usize::from(self.num_tiles);
        if n == 0
            || n > MAX_GDEFLATE_TILES
            || self.tile_size_idx != 0
            || self.last_tile_size > GDEFLATE_TILE_SIZE as u32
        {
            return Err(E_INVALIDARG);
        }
        let full_tiles = n - 1;
        let last_len = if self.last_tile_size == 0 {
            GDEFLATE_TILE_SIZE
        } else {
            self.last_tile_size as usize
        };
        let total = full_tiles
            .checked_mul(GDEFLATE_TILE_SIZE)
            .and_then(|v| v.checked_add(last_len))
            .ok_or(E_INVALIDARG)?;
        if total > MAX_DSTORAGE_REQUEST_BYTES {
            return Err(E_INVALIDARG);
        }
        Ok(total)
    }
}

/// Validates and decodes a GDeflate tile stream.
///
/// Stored (uncompressed) tiles are decoded directly. Valid 32-lane Huffman-compressed
/// tiles return `E_NOTIMPL` after full header, offset table, truncation, and size checks.
pub fn decode_gdeflate_stream(
    input: &[u8],
    expected_uncompressed_size: u32,
) -> Result<Vec<u8>, i32> {
    let header = GDeflateStreamHeader::parse(input)?;
    let total_out = header.total_uncompressed_size()?;
    if expected_uncompressed_size != 0 && expected_uncompressed_size as usize != total_out {
        return Err(E_INVALIDARG);
    }

    // Guard against absurdly oversized inputs before allocating the tile offset table.
    let max_gdeflate_input = MAX_DSTORAGE_REQUEST_BYTES
        .saturating_add(8)
        .saturating_add(MAX_GDEFLATE_TILES * 4);
    if input.len() > max_gdeflate_input {
        return Err(E_INVALIDARG);
    }

    let n = usize::from(header.num_tiles);
    let table_bytes = n.checked_mul(4).ok_or(E_INVALIDARG)?;
    let data_start = 8usize.checked_add(table_bytes).ok_or(E_INVALIDARG)?;
    if data_start > input.len() {
        return Err(E_INVALIDARG);
    }

    // Pass 1: validate the entire offset table and every tile length BEFORE allocating `out`
    // so a small malformed or compressed stream cannot trigger a 128 MiB pre-allocation bomb.
    let mut offsets = Vec::with_capacity(n);
    for i in 0..n {
        let base = 8 + i * 4;
        let off = u32::from_le_bytes([
            input[base],
            input[base + 1],
            input[base + 2],
            input[base + 3],
        ]) as usize;
        if i == 0 && off != 0 {
            return Err(E_INVALIDARG);
        }
        if i > 0 && off < offsets[i - 1] {
            return Err(E_INVALIDARG);
        }
        let abs_off = data_start.checked_add(off).ok_or(E_INVALIDARG)?;
        if abs_off > input.len() {
            return Err(E_INVALIDARG);
        }
        offsets.push(off);
    }

    for i in 0..n {
        let start = data_start.checked_add(offsets[i]).ok_or(E_INVALIDARG)?;
        let end = if i + 1 < n {
            data_start.checked_add(offsets[i + 1]).ok_or(E_INVALIDARG)?
        } else {
            input.len()
        };
        if end < start || end > input.len() {
            return Err(E_INVALIDARG);
        }
        let tile_in_len = end - start;
        let tile_out_len = if i + 1 < n || header.last_tile_size == 0 {
            GDEFLATE_TILE_SIZE
        } else {
            header.last_tile_size as usize
        };
        if tile_in_len == 0 || tile_in_len > tile_out_len {
            return Err(E_INVALIDARG);
        }
        if tile_in_len < tile_out_len {
            return Err(E_NOTIMPL);
        }
    }

    // Pass 2: all tiles are validated stored tiles (1:1 with input bytes), safe to allocate.
    let mut out = Vec::with_capacity(total_out);
    for i in 0..n {
        let start = data_start + offsets[i];
        let end = if i + 1 < n {
            data_start + offsets[i + 1]
        } else {
            input.len()
        };
        out.extend_from_slice(&input[start..end]);
    }

    if out.len() != total_out {
        return Err(E_FAIL);
    }
    Ok(out)
}

/// Win64 `DSTORAGE_QUEUE_DESC` matching `dstorage.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DStorageQueueDesc {
    pub source_type: u64,
    pub capacity: u16,
    pub priority: i8,
    pub _pad: [u8; 5],
    pub name: u64,
    pub device: u64,
}

/// Win64 `DSTORAGE_QUEUE_INFO` matching `dstorage.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DStorageQueueInfo {
    pub desc: DStorageQueueDesc,
    pub empty_slot_count: u32,
    pub request_count_until_auto_submit: u32,
}

/// Win64 `DSTORAGE_REQUEST_OPTIONS` (`dstorage.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DStorageRequestOptions {
    /// Low byte: `CompressionFormat: u8`; byte 1: `GaclTransformType: u8`.
    pub compression_and_reserved: u64,
    /// Bit 0: `SourceType`; bits 1..=7: `DestinationType`.
    pub source_and_dest_flags: u64,
}

impl DStorageRequestOptions {
    #[must_use]
    pub fn compression_format(self) -> u8 {
        (self.compression_and_reserved & 0xFF) as u8
    }

    #[must_use]
    pub fn source_type(self) -> u64 {
        self.source_and_dest_flags & 0x1
    }

    #[must_use]
    pub fn destination_type(self) -> u64 {
        (self.source_and_dest_flags >> 1) & 0x7F
    }
}

/// Win64 `DSTORAGE_SOURCE_FILE` matching `dstorage.h` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DStorageSourceFile {
    pub source: u64,
    pub offset: u64,
    pub size: u32,
    pub _pad: u32,
}

/// Win64 `DSTORAGE_SOURCE_MEMORY` matching `dstorage.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DStorageSourceMemory {
    pub source: u64,
    pub size: u32,
    pub _pad: u32,
}

/// Win64 `DSTORAGE_DESTINATION_MEMORY` matching `dstorage.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DStorageDestinationMemory {
    pub buffer: u64,
    pub size: u32,
    pub _pad: u32,
}

/// Win64 `DSTORAGE_DESTINATION_BUFFER` matching `dstorage.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DStorageDestinationBuffer {
    pub resource: u64,
    pub offset: u64,
    pub size: u32,
    pub _pad: u32,
}

/// Win64 `DSTORAGE_DESTINATION_TEXTURE_REGION` matching `dstorage.h` (40 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DStorageDestinationTextureRegion {
    pub resource: u64,
    pub subresource_index: u32,
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
    pub _pad: u32,
}

/// Raw 104-byte Win64 `DSTORAGE_REQUEST` binary image matching `dstorage.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DStorageRequestRaw {
    pub options: DStorageRequestOptions,
    pub source_words: [u64; 3],
    pub destination_words: [u64; 5],
    pub uncompressed_size: u32,
    pub _pad: u32,
    pub cancellation_tag: u64,
    pub name: u64,
}

/// Win32 `BY_HANDLE_FILE_INFORMATION` returned by `IDStorageFile::GetFileInformation`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Win32ByHandleFileInformation {
    pub file_attributes: u32,
    pub creation_time_low: u32,
    pub creation_time_high: u32,
    pub last_access_time_low: u32,
    pub last_access_time_high: u32,
    pub last_write_time_low: u32,
    pub last_write_time_high: u32,
    pub volume_serial_number: u32,
    pub file_size_high: u32,
    pub file_size_low: u32,
    pub number_of_links: u32,
    pub file_index_high: u32,
    pub file_index_low: u32,
}

/// Win64 `DSTORAGE_ERROR_RECORD` written by `IDStorageQueue::RetrieveErrorRecord` (904 bytes).
// Spec: Microsoft DirectStorage SDK `dstorage.h` (`DSTORAGE_ERROR_RECORD` +
// `DSTORAGE_ERROR_FIRST_FAILURE` + `DSTORAGE_ERROR_PARAMETERS_REQUEST`, MAX_PATH = 260).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DStorageErrorRecord {
    pub failure_count: u32,
    pub _pad: u32,
    pub first_failure_hresult: i32,
    pub first_failure_command_type: u32,
    pub filename: [u16; 260],
    pub request_name: [u8; 260],
    pub _pad_req: u32,
    pub failed_request: DStorageRequestRaw,
}

const _: () = assert!(std::mem::size_of::<DStorageErrorRecord>() == 904);

impl Default for DStorageErrorRecord {
    fn default() -> Self {
        Self {
            failure_count: 0,
            _pad: 0,
            first_failure_hresult: S_OK,
            first_failure_command_type: 0,
            filename: [0; 260],
            request_name: [0; 260],
            _pad_req: 0,
            failed_request: DStorageRequestRaw::default(),
        }
    }
}

/// Telemetry counters exposed for DirectStorage unit verification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DStorageComStats {
    pub live_com_objects: u64,
    pub total_com_created: u64,
    pub total_com_released: u64,
    pub files_opened: u64,
    pub requests_submitted: u64,
    pub bytes_streamed: u64,
    pub fence_signals: u64,
    pub error_count: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DStorageComKind {
    Factory,
    Queue,
    File,
    StatusArray,
}

/// Guest-addressable DirectStorage COM object whose first field is `lpVtbl`.
#[repr(C)]
pub struct DStorageComObject {
    vtable: *const *const c_void,
    magic: u32,
    kind: DStorageComKind,
    id: u64,
    ref_count: AtomicU32,
    bridge: Arc<DStorageComBridge>,
}

#[derive(Debug, Clone)]
struct OpenFileEntry {
    vfs_handle: VfsHandle,
    guest_path: String,
    size_bytes: u64,
    file_attributes: u32,
    creation_time_100ns: u64,
    last_write_time_100ns: u64,
    closed: bool,
}

#[derive(Debug)]
struct StatusArrayEntry {
    slots: Vec<AtomicSlotState>,
}

#[derive(Debug)]
struct AtomicSlotState {
    completed: AtomicBool,
    hresult: Mutex<i32>,
}

impl AtomicSlotState {
    fn new() -> Self {
        Self {
            completed: AtomicBool::new(false),
            hresult: Mutex::new(S_OK),
        }
    }
}

#[derive(Debug, Clone)]
enum QueuedSource {
    File {
        file_id: u64,
        offset: u64,
        size: u32,
    },
    Memory(Vec<u8>),
    InvalidFilePtr,
}

#[derive(Debug, Clone)]
enum QueuedDest {
    Memory { addr: usize, size: u32 },
    Buffer { res_id: u64, offset: u64, size: u32 },
    TextureRegion { res_id: u64 },
    Invalid,
}

#[derive(Debug, Clone)]
enum QueuedCommand {
    Request {
        raw: DStorageRequestRaw,
        compression: u8,
        source: QueuedSource,
        dest: QueuedDest,
    },
    Signal {
        fence_id: u64,
        value: u64,
    },
    Status {
        array_id: u64,
        index: u32,
    },
    SetEvent {
        event_handle: u64,
    },
}

#[derive(Debug)]
struct QueueState {
    desc: DStorageQueueDesc,
    pending: VecDeque<QueuedCommand>,
    submitted_batches: VecDeque<Vec<QueuedCommand>>,
    worker_active: bool,
    pending_status_hr: i32,
    in_flight: usize,
    closed: bool,
    error_event_handle: u64,
    error_count: u32,
    first_error: Option<(i32, u32, DStorageRequestRaw, Option<String>)>,
}

#[derive(Debug)]
struct QueueSlot {
    state: Mutex<QueueState>,
    worker_done_cv: Condvar,
    closed: AtomicBool,
}

impl QueueSlot {
    fn new(state: QueueState) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(state),
            worker_done_cv: Condvar::new(),
            closed: AtomicBool::new(false),
        })
    }

    /// Marks the queue closed, drops unexecuted commands, and waits for any
    /// active worker thread on this queue to exit so guest destination memory
    /// is never written after `Close()` or final `Release()`.
    fn close_and_drain(&self, take_error_event: bool) -> u64 {
        self.closed.store(true, Ordering::Release);
        let mut q = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.closed = true;
        q.pending.clear();
        q.submitted_batches.clear();
        while q.worker_active {
            q = self
                .worker_done_cv
                .wait(q)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        q.in_flight = 0;
        if take_error_event {
            let h = q.error_event_handle;
            q.error_event_handle = 0;
            h
        } else {
            0
        }
    }
}

#[derive(Debug, Default)]
struct BridgeState {
    next_id: u64,
    debug_flags: u32,
    staging_buffer_size: u32,
    files: BTreeMap<u64, Arc<Mutex<OpenFileEntry>>>,
    status_arrays: BTreeMap<u64, Arc<StatusArrayEntry>>,
    queues: BTreeMap<u64, Arc<QueueSlot>>,
}

/// Shared worker context cloned into async queue tasks without holding `AsyncWorkerPool`,
/// preventing self-join `EDEADLK` if the bridge is dropped while a worker thread is active.
struct DStorageWorkerCtx {
    vfs: Arc<VfsRouter>,
    threading: Option<Arc<ThreadingRuntime>>,
    d3d12: Option<Arc<D3D12ComBridge>>,
    recorder: FlightRecorder,
    state: Arc<Mutex<BridgeState>>,
    bytes_streamed: Arc<AtomicU64>,
    fence_signals: Arc<AtomicU64>,
    error_count: Arc<AtomicU64>,
}

/// Stateful host DirectStorage COM runtime backed by VFS + worker threads + D3D12 fences.
pub struct DStorageComBridge {
    vfs: Arc<VfsRouter>,
    threading: Option<Arc<ThreadingRuntime>>,
    d3d12: Option<Arc<D3D12ComBridge>>,
    recorder: FlightRecorder,
    worker_pool: AsyncWorkerPool,
    state: Arc<Mutex<BridgeState>>,
    live_com_objects: AtomicU64,
    total_com_created: AtomicU64,
    total_com_released: AtomicU64,
    files_opened: AtomicU64,
    requests_submitted: AtomicU64,
    bytes_streamed: Arc<AtomicU64>,
    fence_signals: Arc<AtomicU64>,
    error_count: Arc<AtomicU64>,
}

impl DStorageComBridge {
    /// Creates a DirectStorage COM bridge bound to `vfs`, optional `threading` event runtime,
    /// and optional `d3d12` COM bridge for GPU buffer uploads and fence signaling.
    #[must_use]
    pub fn new(
        vfs: Arc<VfsRouter>,
        threading: Option<Arc<ThreadingRuntime>>,
        d3d12: Option<Arc<D3D12ComBridge>>,
        recorder: FlightRecorder,
    ) -> Arc<Self> {
        Arc::new(Self {
            vfs,
            threading,
            d3d12,
            recorder,
            worker_pool: AsyncWorkerPool::new(4),
            state: Arc::new(Mutex::new(BridgeState {
                next_id: 1,
                staging_buffer_size: 32 * 1024 * 1024,
                ..BridgeState::default()
            })),
            live_com_objects: AtomicU64::new(0),
            total_com_created: AtomicU64::new(0),
            total_com_released: AtomicU64::new(0),
            files_opened: AtomicU64::new(0),
            requests_submitted: AtomicU64::new(0),
            bytes_streamed: Arc::new(AtomicU64::new(0)),
            fence_signals: Arc::new(AtomicU64::new(0)),
            error_count: Arc::new(AtomicU64::new(0)),
        })
    }

    fn worker_ctx(&self) -> DStorageWorkerCtx {
        DStorageWorkerCtx {
            vfs: Arc::clone(&self.vfs),
            threading: self.threading.clone(),
            d3d12: self.d3d12.clone(),
            recorder: self.recorder.clone(),
            state: Arc::clone(&self.state),
            bytes_streamed: Arc::clone(&self.bytes_streamed),
            fence_signals: Arc::clone(&self.fence_signals),
            error_count: Arc::clone(&self.error_count),
        }
    }

    /// Creates an `IDStorageFactory` COM interface (`DStorageGetFactory`).
    #[must_use]
    pub fn create_factory(self: &Arc<Self>) -> *mut DStorageComObject {
        self.recorder.record_hle_call(
            "dstorage.dll",
            "DStorageGetFactory",
            HleCallDisposition::Handled,
        );
        self.alloc_com_object(DStorageComKind::Factory, VTBL_DSTORAGE_FACTORY.0.as_ptr())
    }

    /// Returns count of live un-released DirectStorage COM interfaces (`0` = zero leaks).
    #[must_use]
    pub fn leaked_com_object_count(&self) -> u64 {
        self.live_com_objects.load(Ordering::Relaxed)
    }

    /// Returns a snapshot of runtime DirectStorage COM metrics.
    #[must_use]
    pub fn stats(&self) -> DStorageComStats {
        DStorageComStats {
            live_com_objects: self.live_com_objects.load(Ordering::Relaxed),
            total_com_created: self.total_com_created.load(Ordering::Relaxed),
            total_com_released: self.total_com_released.load(Ordering::Relaxed),
            files_opened: self.files_opened.load(Ordering::Relaxed),
            requests_submitted: self.requests_submitted.load(Ordering::Relaxed),
            bytes_streamed: self.bytes_streamed.load(Ordering::Relaxed),
            fence_signals: self.fence_signals.load(Ordering::Relaxed),
            error_count: self.error_count.load(Ordering::Relaxed),
        }
    }

    fn alloc_id(&self) -> u64 {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = st.next_id;
        st.next_id = st.next_id.wrapping_add(1).max(1);
        id
    }

    fn alloc_com_object(
        self: &Arc<Self>,
        kind: DStorageComKind,
        vtable: *const *const c_void,
    ) -> *mut DStorageComObject {
        let id = self.alloc_id();
        self.alloc_com_object_with_id(kind, vtable, id)
    }

    fn alloc_com_object_with_id(
        self: &Arc<Self>,
        kind: DStorageComKind,
        vtable: *const *const c_void,
        id: u64,
    ) -> *mut DStorageComObject {
        self.live_com_objects.fetch_add(1, Ordering::Relaxed);
        self.total_com_created.fetch_add(1, Ordering::Relaxed);
        Box::into_raw(Box::new(DStorageComObject {
            vtable,
            magic: COM_MAGIC,
            kind,
            id,
            ref_count: AtomicU32::new(1),
            bridge: Arc::clone(self),
        }))
    }
}

/// Entrypoint implementing Win32 `DStorageGetFactory(REFIID riid, void** ppv)`.
///
/// # Safety
/// `riid` (when non-null) and `ppv` must point to valid readable/writable guest memory.
pub unsafe fn dstorage_get_factory_com(
    bridge: &Arc<DStorageComBridge>,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr_for(ppv) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppv, ptr::null_mut());
    if !riid.is_null() {
        if !is_valid_ptr_for(riid) {
            return E_INVALIDARG;
        }
        let g = ptr::read_unaligned(riid);
        if g != IID_IUNKNOWN && g != IID_IDSTORAGE_FACTORY {
            return E_NOINTERFACE;
        }
    }
    let obj = bridge.create_factory();
    ptr::write_unaligned(ppv, obj.cast::<c_void>());
    S_OK
}

struct ComVTable<const N: usize>([*const c_void; N]);
unsafe impl<const N: usize> Sync for ComVTable<N> {}

const MIN_VALID_GUEST_PTR: usize = 0x10000;
#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;

#[inline]
fn is_valid_guest_addr(addr: usize) -> bool {
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

#[inline]
fn is_valid_guest_range(addr: usize, len: usize) -> bool {
    is_valid_guest_addr(addr)
        && addr
            .checked_add(len)
            .is_some_and(|end| end <= MAX_VALID_GUEST_PTR)
}

#[inline]
fn is_valid_ptr<T>(ptr: *const T) -> bool {
    is_valid_guest_addr(ptr as usize)
}

#[cfg(test)]
#[inline]
fn is_valid_mut_ptr<T>(ptr: *mut T) -> bool {
    is_valid_guest_addr(ptr as usize)
}

#[inline]
fn is_valid_ptr_for<T>(ptr: *const T) -> bool {
    is_valid_guest_range(ptr as usize, std::mem::size_of::<T>())
}

#[inline]
fn is_valid_mut_ptr_for<T>(ptr: *mut T) -> bool {
    is_valid_guest_range(ptr as usize, std::mem::size_of::<T>())
}

fn saturating_add_ref(counter: &AtomicU32) -> u32 {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        if cur == u32::MAX {
            return u32::MAX;
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return cur + 1,
            Err(next) => cur = next,
        }
    }
}

unsafe fn valid_obj<'a>(ptr: *mut DStorageComObject) -> Option<&'a DStorageComObject> {
    if !is_valid_mut_ptr_for(ptr) || !ptr.is_aligned() {
        return None;
    }
    let magic = ptr::read_unaligned(ptr::addr_of!((*ptr).magic));
    if magic != COM_MAGIC {
        return None;
    }
    Some(&*ptr)
}

unsafe fn read_utf16_cstr(ptr: *const u16) -> String {
    if !is_valid_ptr_for(ptr) {
        return String::new();
    }
    let max_units = ((MAX_VALID_GUEST_PTR.saturating_sub(ptr as usize)) / 2).min(4096);
    let mut len = 0usize;
    while len < max_units && ptr::read_unaligned(ptr.add(len)) != 0 {
        len += 1;
    }
    let mut words = Vec::with_capacity(len);
    for i in 0..len {
        words.push(ptr::read_unaligned(ptr.add(i)));
    }
    String::from_utf16_lossy(&words)
}

unsafe fn read_utf8_cstr(ptr: *const u8, max_len: usize) -> String {
    if !is_valid_ptr_for(ptr) {
        return String::new();
    }
    let bounded_len = max_len.min(MAX_VALID_GUEST_PTR.saturating_sub(ptr as usize));
    let mut bytes = Vec::new();
    for i in 0..bounded_len {
        let b = ptr::read_unaligned(ptr.add(i));
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

macro_rules! win64_abi_fn {
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

win64_abi_fn!(ds_qi(this: *mut DStorageComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr_for(ppv) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppv, ptr::null_mut());
    let Some(obj) = valid_obj(this) else {
        return E_POINTER;
    };
    if !is_valid_ptr_for(riid) {
        return E_INVALIDARG;
    }
    let g = ptr::read_unaligned(riid);
    let ok = g == IID_IUNKNOWN
        || match obj.kind {
            DStorageComKind::Factory => g == IID_IDSTORAGE_FACTORY,
            DStorageComKind::Queue => g == IID_IDSTORAGE_QUEUE || g == IID_IDSTORAGE_QUEUE1,
            DStorageComKind::File => g == IID_IDSTORAGE_FILE,
            DStorageComKind::StatusArray => g == IID_IDSTORAGE_STATUS_ARRAY,
        };
    if ok {
        saturating_add_ref(&obj.ref_count);
        ptr::write_unaligned(ppv, this.cast::<c_void>());
        S_OK
    } else {
        E_NOINTERFACE
    }
});

win64_abi_fn!(ds_add_ref(this: *mut DStorageComObject) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    saturating_add_ref(&obj.ref_count)
});

win64_abi_fn!(ds_release(this: *mut DStorageComObject) -> u32 {
    let prev = {
        let Some(obj) = valid_obj(this) else {
            return 0;
        };
        let mut cur = obj.ref_count.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return 0;
            }
            match obj
                .ref_count
                .compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break cur,
                Err(next) => cur = next,
            }
        }
    };
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        let mut boxed = Box::from_raw(this);
        boxed.magic = 0;
        match boxed.kind {
            DStorageComKind::File => {
                let removed = boxed
                    .bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .files
                    .remove(&boxed.id);
                if let Some(entry_arc) = removed {
                    let mut g = entry_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !g.closed {
                        g.closed = true;
                        let h = g.vfs_handle;
                        drop(g);
                        let _ = boxed.bridge.vfs.close_handle(h, &boxed.bridge.recorder);
                    }
                }
            }
            DStorageComKind::Queue => {
                let removed = boxed
                    .bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .queues
                    .remove(&boxed.id);
                if let Some(q_slot) = removed {
                    let ev = q_slot.close_and_drain(true);
                    if ev != 0 {
                        if let Some(thr) = &boxed.bridge.threading {
                            let _ = thr.close_handle(ev, &boxed.bridge.recorder);
                        }
                    }
                }
            }
            DStorageComKind::StatusArray => {
                boxed
                    .bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .status_arrays
                    .remove(&boxed.id);
            }
            DStorageComKind::Factory => {}
        }
        boxed.bridge.live_com_objects.fetch_sub(1, Ordering::Relaxed);
        boxed.bridge.total_com_released.fetch_add(1, Ordering::Relaxed);
        0
    } else {
        prev.saturating_sub(1)
    }
});

win64_abi_fn!(ds_factory_create_queue(
    this: *mut DStorageComObject,
    desc_ptr: *const DStorageQueueDesc,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr_for(ppv) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppv, ptr::null_mut());
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != DStorageComKind::Factory || !is_valid_ptr_for(desc_ptr) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr_for(riid) {
            return E_INVALIDARG;
        }
        let g = ptr::read_unaligned(riid);
        if g != IID_IUNKNOWN && g != IID_IDSTORAGE_QUEUE && g != IID_IDSTORAGE_QUEUE1 {
            return E_NOINTERFACE;
        }
    }
    let desc = ptr::read_unaligned(desc_ptr);
    if desc.capacity == 0
        || desc.capacity > DSTORAGE_MAX_QUEUE_CAPACITY
        || desc.source_type > DSTORAGE_REQUEST_SOURCE_MEMORY
    {
        return E_INVALIDARG;
    }
    let q_name = read_utf8_cstr(desc.name as usize as *const u8, 256);
    {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.queues.len() >= MAX_DSTORAGE_QUEUES {
            return crate::d3d12_com::E_OUTOFMEMORY;
        }
    }
    let err_ev = match &obj.bridge.threading {
        Some(thr) => thr.create_event(true, false, &obj.bridge.recorder),
        None => obj.bridge.alloc_id() | 0x4556_0000,
    };
    let id = obj.bridge.alloc_id();
    let q_state = QueueSlot::new(QueueState {
        desc,
        pending: VecDeque::with_capacity(desc.capacity as usize),
        submitted_batches: VecDeque::new(),
        worker_active: false,
        pending_status_hr: S_OK,
        in_flight: 0,
        closed: false,
        error_event_handle: err_ev,
        error_count: 0,
        first_error: None,
    });
    obj.bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queues
        .insert(id, q_state);
    obj.bridge.recorder.record_hle_call(
        "dstorage.dll",
        "IDStorageFactory::CreateQueue",
        HleCallDisposition::Handled,
    );
    if !q_name.is_empty() {
        let mut fields = BTreeMap::new();
        fields.insert("queue_name".to_owned(), TelemetryValue::Str(q_name));
        obj.bridge.recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.dstorage_create_queue",
            None,
            format!("IDStorageFactory::CreateQueue -> id={id}"),
            fields,
        );
    }
    let com = obj
        .bridge
        .alloc_com_object_with_id(DStorageComKind::Queue, VTBL_DSTORAGE_QUEUE.0.as_ptr(), id);
    ptr::write_unaligned(ppv, com.cast::<c_void>());
    S_OK
});

win64_abi_fn!(ds_factory_create_status_array(
    this: *mut DStorageComObject,
    capacity: u32,
    _name: *const u8,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr_for(ppv) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppv, ptr::null_mut());
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != DStorageComKind::Factory
        || capacity == 0
        || capacity > DSTORAGE_MAX_STATUS_ARRAY_CAPACITY
    {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr_for(riid) {
            return E_INVALIDARG;
        }
        let g = ptr::read_unaligned(riid);
        if g != IID_IUNKNOWN && g != IID_IDSTORAGE_STATUS_ARRAY {
            return E_NOINTERFACE;
        }
    }
    let id = obj.bridge.alloc_id();
    {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.status_arrays.len() >= MAX_DSTORAGE_STATUS_ARRAYS {
            return crate::d3d12_com::E_OUTOFMEMORY;
        }
    }
    let slots = (0..capacity).map(|_| AtomicSlotState::new()).collect();
    obj.bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .status_arrays
        .insert(id, Arc::new(StatusArrayEntry { slots }));
    obj.bridge.recorder.record_hle_call(
        "dstorage.dll",
        "IDStorageFactory::CreateStatusArray",
        HleCallDisposition::Handled,
    );
    let com = obj.bridge.alloc_com_object_with_id(
        DStorageComKind::StatusArray,
        VTBL_DSTORAGE_STATUS_ARRAY.0.as_ptr(),
        id,
    );
    ptr::write_unaligned(ppv, com.cast::<c_void>());
    S_OK
});

win64_abi_fn!(ds_factory_open_file(
    this: *mut DStorageComObject,
    path_ptr: *const u16,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr_for(ppv) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppv, ptr::null_mut());
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != DStorageComKind::Factory || !is_valid_ptr_for(path_ptr) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr_for(riid) {
            return E_INVALIDARG;
        }
        let g = ptr::read_unaligned(riid);
        if g != IID_IUNKNOWN && g != IID_IDSTORAGE_FILE {
            return E_NOINTERFACE;
        }
    }
    let guest_path = read_utf16_cstr(path_ptr);
    if guest_path.is_empty() {
        return E_INVALIDARG;
    }
    {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.files.len() >= MAX_DSTORAGE_OPEN_FILES {
            return crate::d3d12_com::E_OUTOFMEMORY;
        }
    }
    let Ok(vfs_handle) = obj.bridge.vfs.create_file(&guest_path, true, &obj.bridge.recorder) else {
        return 0x8007_0002u32 as i32; // ERROR_FILE_NOT_FOUND
    };
    let size_bytes = obj
        .bridge
        .vfs
        .get_file_size_ex(vfs_handle, &obj.bridge.recorder)
        .unwrap_or(0);
    let attrs = obj
        .bridge
        .vfs
        .get_file_attributes_ex(&guest_path, true, &obj.bridge.recorder)
        .ok();
    let id = obj.bridge.alloc_id();
    let entry = Arc::new(Mutex::new(OpenFileEntry {
        vfs_handle,
        guest_path,
        size_bytes,
        file_attributes: attrs.map_or(crate::vfs::FILE_ATTRIBUTE_ARCHIVE, |a| a.file_attributes),
        creation_time_100ns: attrs.map_or(0, |a| a.creation_time_100ns),
        last_write_time_100ns: attrs.map_or(0, |a| a.last_write_time_100ns),
        closed: false,
    }));
    obj.bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .files
        .insert(id, entry);
    obj.bridge.files_opened.fetch_add(1, Ordering::Relaxed);
    obj.bridge.recorder.record_hle_call(
        "dstorage.dll",
        "IDStorageFactory::OpenFile",
        HleCallDisposition::Handled,
    );
    let com = obj
        .bridge
        .alloc_com_object_with_id(DStorageComKind::File, VTBL_DSTORAGE_FILE.0.as_ptr(), id);
    ptr::write_unaligned(ppv, com.cast::<c_void>());
    S_OK
});

win64_abi_fn!(ds_factory_set_debug_flags(this: *mut DStorageComObject, flags: u32) -> () {
    if let Some(obj) = valid_obj(this) {
        if obj.kind == DStorageComKind::Factory {
            obj.bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .debug_flags = flags;
        }
    }
});

win64_abi_fn!(ds_factory_set_staging_size(this: *mut DStorageComObject, size: u32) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != DStorageComKind::Factory
        || size == 0
        || size > MAX_DSTORAGE_STAGING_BUFFER_BYTES
    {
        return E_INVALIDARG;
    }
    obj.bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .staging_buffer_size = size;
    S_OK
});

win64_abi_fn!(ds_file_close(this: *mut DStorageComObject) -> () {
    if let Some(obj) = valid_obj(this) {
        if obj.kind == DStorageComKind::File {
            let entry = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .files
                .get(&obj.id)
                .cloned();
            if let Some(f) = entry {
                let mut g = f.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if !g.closed {
                    g.closed = true;
                    let _ = obj.bridge.vfs.close_handle(g.vfs_handle, &obj.bridge.recorder);
                }
            }
        }
    }
});

win64_abi_fn!(ds_file_get_info(
    this: *mut DStorageComObject,
    info_ptr: *mut Win32ByHandleFileInformation,
) -> i32 {
    if !is_valid_mut_ptr_for(info_ptr) {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != DStorageComKind::File {
        return E_INVALIDARG;
    }
    let entry = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .files
        .get(&obj.id)
        .cloned();
    let Some(f) = entry else {
        return E_FAIL;
    };
    let g = f.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if g.closed {
        return E_FAIL;
    }
    let info = Win32ByHandleFileInformation {
        file_attributes: g.file_attributes,
        creation_time_low: g.creation_time_100ns as u32,
        creation_time_high: (g.creation_time_100ns >> 32) as u32,
        last_access_time_low: g.last_write_time_100ns as u32,
        last_access_time_high: (g.last_write_time_100ns >> 32) as u32,
        last_write_time_low: g.last_write_time_100ns as u32,
        last_write_time_high: (g.last_write_time_100ns >> 32) as u32,
        volume_serial_number: 0x414C_4453,
        file_size_high: (g.size_bytes >> 32) as u32,
        file_size_low: g.size_bytes as u32,
        number_of_links: 1,
        file_index_high: (obj.id >> 32) as u32,
        file_index_low: obj.id as u32,
    };
    ptr::write_unaligned(info_ptr, info);
    S_OK
});

win64_abi_fn!(ds_status_is_complete(this: *mut DStorageComObject, index: u32) -> bool {
    let Some(obj) = valid_obj(this) else {
        return false;
    };
    if obj.kind != DStorageComKind::StatusArray {
        return false;
    }
    let arr = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .status_arrays
        .get(&obj.id)
        .cloned();
    arr.and_then(|a| a.slots.get(index as usize).map(|s| s.completed.load(Ordering::Acquire)))
        .unwrap_or(false)
});

win64_abi_fn!(ds_status_get_hresult(this: *mut DStorageComObject, index: u32) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != DStorageComKind::StatusArray {
        return E_INVALIDARG;
    }
    let arr = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .status_arrays
        .get(&obj.id)
        .cloned();
    arr.and_then(|a| {
        a.slots
            .get(index as usize)
            .map(|s| *s.hresult.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
    })
    .unwrap_or(E_INVALIDARG)
});

fn parse_queued_request(raw: &DStorageRequestRaw) -> QueuedCommand {
    let src_ty = raw.options.source_type();
    let dst_ty = raw.options.destination_type();
    let comp = raw.options.compression_format();

    let source = if src_ty == DSTORAGE_REQUEST_SOURCE_MEMORY {
        let src_ptr = raw.source_words[0] as usize as *const u8;
        let src_size = (raw.source_words[1] & 0xFFFF_FFFF) as u32;
        let size_usize = src_size as usize;
        if size_usize > MAX_DSTORAGE_REQUEST_BYTES
            || !is_valid_ptr(src_ptr)
            || (src_ptr as usize)
                .checked_add(size_usize)
                .map_or(true, |end| end > MAX_VALID_GUEST_PTR)
        {
            QueuedSource::InvalidFilePtr
        } else {
            let bytes = unsafe { std::slice::from_raw_parts(src_ptr, size_usize) }.to_vec();
            QueuedSource::Memory(bytes)
        }
    } else {
        let file_ptr = raw.source_words[0] as usize as *mut DStorageComObject;
        let offset = raw.source_words[1];
        let size = (raw.source_words[2] & 0xFFFF_FFFF) as u32;
        match unsafe { valid_obj(file_ptr) } {
            Some(fobj) if fobj.kind == DStorageComKind::File => QueuedSource::File {
                file_id: fobj.id,
                offset,
                size,
            },
            _ => QueuedSource::InvalidFilePtr,
        }
    };

    let dest = match dst_ty {
        DSTORAGE_REQUEST_DESTINATION_MEMORY => {
            let addr = raw.destination_words[0] as usize;
            let size = (raw.destination_words[1] & 0xFFFF_FFFF) as u32;
            let size_usize = size as usize;
            if size_usize > MAX_DSTORAGE_REQUEST_BYTES
                || !is_valid_guest_addr(addr)
                || addr
                    .checked_add(size_usize)
                    .map_or(true, |end| end > MAX_VALID_GUEST_PTR)
            {
                QueuedDest::Invalid
            } else {
                QueuedDest::Memory { addr, size }
            }
        }
        DSTORAGE_REQUEST_DESTINATION_BUFFER => {
            let res_ptr = raw.destination_words[0] as usize as *mut c_void;
            let offset = raw.destination_words[1];
            let size = (raw.destination_words[2] & 0xFFFF_FFFF) as u32;
            if (size as usize) > MAX_DSTORAGE_REQUEST_BYTES
                || offset.checked_add(u64::from(size)).is_none()
            {
                QueuedDest::Invalid
            } else {
                match D3D12ComBridge::resolve_com_resource_id(res_ptr) {
                    Some(res_id) => QueuedDest::Buffer {
                        res_id,
                        offset,
                        size,
                    },
                    None => QueuedDest::Invalid,
                }
            }
        }
        DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION => {
            let res_ptr = raw.destination_words[0] as usize as *mut c_void;
            let left = (raw.destination_words[1] >> 32) as u32;
            let top = (raw.destination_words[2] & 0xFFFF_FFFF) as u32;
            let front = (raw.destination_words[2] >> 32) as u32;
            let right = (raw.destination_words[3] & 0xFFFF_FFFF) as u32;
            let bottom = (raw.destination_words[3] >> 32) as u32;
            let back = (raw.destination_words[4] & 0xFFFF_FFFF) as u32;
            if right < left || bottom < top || back < front {
                QueuedDest::Invalid
            } else {
                match D3D12ComBridge::resolve_com_resource_id(res_ptr) {
                    Some(res_id) => QueuedDest::TextureRegion { res_id },
                    None => QueuedDest::Invalid,
                }
            }
        }
        _ => QueuedDest::Invalid,
    };

    QueuedCommand::Request {
        raw: *raw,
        compression: comp,
        source,
        dest,
    }
}

fn dispatch_queue_batch(bridge: &Arc<DStorageComBridge>, queue_id: u64, q_slot: Arc<QueueSlot>) {
    struct WorkerActiveGuard {
        q_slot: Arc<QueueSlot>,
        cleared: bool,
    }

    impl Drop for WorkerActiveGuard {
        fn drop(&mut self) {
            if !self.cleared {
                let mut q = self
                    .q_slot
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                q.worker_active = false;
                self.q_slot.worker_done_cv.notify_all();
            }
        }
    }

    // Spec: DirectStorage `IDStorageQueue` commands (including `EnqueueStatus`, `EnqueueSignal`,
    // and `EnqueueSetEvent`) must execute in strict FIFO submission order per queue, and errors
    // from an earlier auto-submitted batch must propagate to the next `EnqueueStatus` entry.
    let (batch_count, capacity, should_spawn) = {
        let mut q = q_slot
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if q.closed || q.pending.is_empty() {
            return;
        }
        if q.submitted_batches.len() >= MAX_DSTORAGE_SUBMITTED_BATCHES {
            q.pending.clear();
            q.error_count = q.error_count.saturating_add(1);
            if q.pending_status_hr == S_OK {
                q.pending_status_hr = crate::d3d12_com::E_OUTOFMEMORY;
            }
            return;
        }
        let batch: Vec<QueuedCommand> = q.pending.drain(..).collect();
        let count = batch.len();
        q.in_flight = q.in_flight.saturating_add(count);
        q.submitted_batches.push_back(batch);
        let spawn = !q.worker_active;
        if spawn {
            q.worker_active = true;
        }
        (count, q.desc.capacity, spawn)
    };
    bridge
        .requests_submitted
        .fetch_add(batch_count as u64, Ordering::Relaxed);
    if !should_spawn {
        return;
    }
    let b = bridge.worker_ctx();
    bridge.worker_pool.submit(Box::new(move || {
        let mut guard = WorkerActiveGuard {
            q_slot: Arc::clone(&q_slot),
            cleared: false,
        };
        loop {
            let batch = {
                let mut q = q_slot
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if q.closed || q_slot.closed.load(Ordering::Acquire) {
                    q.submitted_batches.clear();
                    q.in_flight = 0;
                    q.worker_active = false;
                    q_slot.worker_done_cv.notify_all();
                    guard.cleared = true;
                    return;
                }
                match q.submitted_batches.pop_front() {
                    Some(next) => next,
                    None => {
                        q.worker_active = false;
                        q_slot.worker_done_cv.notify_all();
                        guard.cleared = true;
                        return;
                    }
                }
            };
            let cur_count = batch.len();
            let mut streamed_bytes = 0u64;
            for cmd in &batch {
                if q_slot.closed.load(Ordering::Acquire) {
                    break;
                }
                match cmd {
                    QueuedCommand::Request {
                        raw,
                        compression,
                        source,
                        dest,
                    } => {
                        let res = execute_dstorage_request(
                            &b,
                            *compression,
                            raw.uncompressed_size,
                            source,
                            dest,
                        );
                        match res {
                            Ok(n) => {
                                streamed_bytes = streamed_bytes.saturating_add(n as u64);
                                b.bytes_streamed.fetch_add(n as u64, Ordering::Relaxed);
                            }
                            Err(hr) => {
                                let failed_filename = match source {
                                    QueuedSource::File { file_id, .. } => b
                                        .state
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                                        .files
                                        .get(file_id)
                                        .cloned()
                                        .map(|f| {
                                            f.lock()
                                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                                .guest_path
                                                .clone()
                                        }),
                                    _ => None,
                                };
                                b.error_count.fetch_add(1, Ordering::Relaxed);
                                let mut q = q_slot
                                    .state
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if q.pending_status_hr == S_OK {
                                    q.pending_status_hr = hr;
                                }
                                q.error_count = q.error_count.saturating_add(1);
                                if q.first_error.is_none() {
                                    q.first_error = Some((hr, 0, *raw, failed_filename));
                                }
                                let ev = q.error_event_handle;
                                drop(q);
                                if ev != 0 {
                                    if let Some(thr) = &b.threading {
                                        let _ = thr.set_event(ev, &b.recorder);
                                    }
                                }
                            }
                        }
                    }
                    QueuedCommand::Signal { fence_id, value } => {
                        if let Some(d3d12) = &b.d3d12 {
                            let _ = d3d12.signal_fence_by_id(*fence_id, *value);
                            b.fence_signals.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    QueuedCommand::Status { array_id, index } => {
                        let arr = b
                            .state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .status_arrays
                            .get(array_id)
                            .cloned();
                        if let Some(a) = arr {
                            if let Some(slot) = a.slots.get(*index as usize) {
                                let status_hr = {
                                    let mut q = q_slot
                                        .state
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    let hr = q.pending_status_hr;
                                    q.pending_status_hr = S_OK;
                                    hr
                                };
                                *slot
                                    .hresult
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner) = status_hr;
                                slot.completed.store(true, Ordering::Release);
                            }
                        }
                    }
                    QueuedCommand::SetEvent { event_handle } => {
                        if let Some(thr) = &b.threading {
                            let _ = thr.set_event(*event_handle, &b.recorder);
                        }
                    }
                }
            }
            let mut q = q_slot
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.in_flight = q.in_flight.saturating_sub(cur_count);
            drop(q);

            let mut fields = BTreeMap::new();
            fields.insert("queue_id".to_owned(), TelemetryValue::U64(queue_id));
            fields.insert("commands".to_owned(), TelemetryValue::U64(cur_count as u64));
            fields.insert(
                "bytes_streamed".to_owned(),
                TelemetryValue::U64(streamed_bytes),
            );
            fields.insert(
                "capacity".to_owned(),
                TelemetryValue::U64(u64::from(capacity)),
            );
            b.recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.dstorage_submit",
                None,
                format!(
                    "IDStorageQueue::Submit(q={queue_id}, cmds={cur_count}, bytes={streamed_bytes})"
                ),
                fields,
            );
        }
    }));
}

fn execute_dstorage_request(
    bridge: &DStorageWorkerCtx,
    compression: u8,
    uncompressed_size: u32,
    source: &QueuedSource,
    dest: &QueuedDest,
) -> Result<usize, i32> {
    if compression != DSTORAGE_COMPRESSION_FORMAT_NONE
        && compression != DSTORAGE_COMPRESSION_FORMAT_GDEFLATE
    {
        return Err(E_NOTIMPL);
    }
    let raw_payload: Vec<u8> = match source {
        QueuedSource::InvalidFilePtr => return Err(E_INVALIDARG),
        QueuedSource::Memory(bytes) => bytes.clone(),
        QueuedSource::File {
            file_id,
            offset,
            size,
        } => {
            if (*size as usize) > MAX_DSTORAGE_REQUEST_BYTES {
                return Err(E_INVALIDARG);
            }
            let file_arc = bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .files
                .get(file_id)
                .cloned()
                .ok_or(E_INVALIDARG)?;
            let (vfs_handle, closed, file_size) = {
                let g = file_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = &g.guest_path;
                (g.vfs_handle, g.closed, g.size_bytes)
            };
            if closed
                || offset
                    .checked_add(u64::from(*size))
                    .map_or(true, |end| end > file_size)
            {
                return Err(E_INVALIDARG);
            }
            let data = bridge
                .vfs
                .read_file_at(vfs_handle, *offset, *size as usize, &bridge.recorder)
                .map_err(|_| E_FAIL)?;
            if data.len() < *size as usize {
                return Err(0x8007_0026u32 as i32); // ERROR_HANDLE_EOF
            }
            data
        }
    };

    let payload = if compression == DSTORAGE_COMPRESSION_FORMAT_GDEFLATE {
        decode_gdeflate_stream(&raw_payload, uncompressed_size)?
    } else {
        if uncompressed_size != 0 && uncompressed_size as usize != raw_payload.len() {
            return Err(E_INVALIDARG);
        }
        raw_payload
    };

    match dest {
        QueuedDest::Invalid => Err(E_INVALIDARG),
        QueuedDest::Memory { addr, size } => {
            if payload.len() > *size as usize {
                return Err(E_INVALIDARG);
            }
            let copy_len = payload.len();
            if copy_len > 0 {
                if !is_valid_guest_range(*addr, copy_len) {
                    return Err(E_INVALIDARG);
                }
                unsafe {
                    ptr::copy_nonoverlapping(payload.as_ptr(), (*addr) as *mut u8, copy_len);
                }
            }
            Ok(copy_len)
        }
        QueuedDest::Buffer {
            res_id,
            offset,
            size,
        } => {
            if payload.len() > *size as usize {
                return Err(E_INVALIDARG);
            }
            let d3d12 = bridge.d3d12.as_ref().ok_or(E_FAIL)?;
            let copy_len = payload.len();
            d3d12
                .write_resource_region_and_upload(*res_id, *offset, &payload[..copy_len])
                .map_err(|_| E_FAIL)?;
            Ok(copy_len)
        }
        QueuedDest::TextureRegion { res_id } => {
            let d3d12 = bridge.d3d12.as_ref().ok_or(E_FAIL)?;
            d3d12
                .write_resource_region_and_upload(*res_id, 0, &payload)
                .map_err(|_| E_FAIL)?;
            Ok(payload.len())
        }
    }
}

fn push_cmd_and_maybe_autosubmit(obj: &DStorageComObject, cmd: QueuedCommand) {
    let q_slot = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queues
        .get(&obj.id)
        .cloned();
    let Some(q_slot) = q_slot else {
        return;
    };
    let (flush_cmd, should_submit) = {
        let mut q = q_slot
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if q.closed {
            return;
        }
        let cap = q.desc.capacity as usize;
        if q.pending.len() >= cap {
            (Some(cmd), false)
        } else {
            q.pending.push_back(cmd);
            let half = (cap / 2).max(1);
            let submit = (cap >= 2 && q.pending.len() >= half) || q.pending.len() >= cap;
            (None, submit)
        }
    };
    if let Some(cmd) = flush_cmd {
        dispatch_queue_batch(&obj.bridge, obj.id, Arc::clone(&q_slot));
        let submit_after = {
            let mut q = q_slot
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if q.closed {
                return;
            }
            let cap = q.desc.capacity as usize;
            q.pending.push_back(cmd);
            let half = (cap / 2).max(1);
            (cap >= 2 && q.pending.len() >= half) || q.pending.len() >= cap
        };
        if submit_after {
            dispatch_queue_batch(&obj.bridge, obj.id, q_slot);
        }
    } else if should_submit {
        dispatch_queue_batch(&obj.bridge, obj.id, q_slot);
    }
}

win64_abi_fn!(ds_queue_enqueue_request(
    this: *mut DStorageComObject,
    req_ptr: *const DStorageRequestRaw,
) -> () {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if obj.kind != DStorageComKind::Queue || !is_valid_ptr_for(req_ptr) {
        return;
    }
    let raw = ptr::read_unaligned(req_ptr);
    let cmd = parse_queued_request(&raw);
    push_cmd_and_maybe_autosubmit(obj, cmd);
});

win64_abi_fn!(ds_queue_enqueue_signal(
    this: *mut DStorageComObject,
    fence_ptr: *mut c_void,
    value: u64,
) -> () {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if obj.kind != DStorageComKind::Queue {
        return;
    }
    if let Some(fence_id) = D3D12ComBridge::resolve_com_fence_id(fence_ptr) {
        push_cmd_and_maybe_autosubmit(obj, QueuedCommand::Signal { fence_id, value });
    }
});

win64_abi_fn!(ds_queue_enqueue_status(
    this: *mut DStorageComObject,
    status_ptr: *mut DStorageComObject,
    index: u32,
) -> () {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if obj.kind != DStorageComKind::Queue {
        return;
    }
    if let Some(st_obj) = valid_obj(status_ptr) {
        if st_obj.kind == DStorageComKind::StatusArray {
            let valid_idx = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .status_arrays
                .get(&st_obj.id)
                .is_some_and(|a| (index as usize) < a.slots.len());
            if valid_idx {
                push_cmd_and_maybe_autosubmit(
                    obj,
                    QueuedCommand::Status {
                        array_id: st_obj.id,
                        index,
                    },
                );
            }
        }
    }
});

win64_abi_fn!(ds_queue_enqueue_set_event(
    this: *mut DStorageComObject,
    event_handle: u64,
) -> () {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if obj.kind != DStorageComKind::Queue || event_handle == 0 {
        return;
    }
    push_cmd_and_maybe_autosubmit(obj, QueuedCommand::SetEvent { event_handle });
});

win64_abi_fn!(ds_queue_submit(this: *mut DStorageComObject) -> () {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if obj.kind != DStorageComKind::Queue {
        return;
    }
    obj.bridge.recorder.record_hle_call(
        "dstorage.dll",
        "IDStorageQueue::Submit",
        HleCallDisposition::Handled,
    );
    let q_arc = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queues
        .get(&obj.id)
        .cloned();
    if let Some(q_arc) = q_arc {
        dispatch_queue_batch(&obj.bridge, obj.id, q_arc);
    }
});

win64_abi_fn!(ds_queue_cancel_with_tag(
    this: *mut DStorageComObject,
    mask: u64,
    value: u64,
) -> () {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if obj.kind != DStorageComKind::Queue {
        return;
    }
    let q_arc = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queues
        .get(&obj.id)
        .cloned();
    if let Some(q_slot) = q_arc {
        let mut q = q_slot
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.pending.retain(|cmd| match cmd {
            QueuedCommand::Request { raw, .. } => (raw.cancellation_tag & mask) != (value & mask),
            _ => true,
        });
    }
});

win64_abi_fn!(ds_queue_close(this: *mut DStorageComObject) -> () {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if obj.kind != DStorageComKind::Queue {
        return;
    }
    let q_slot = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queues
        .get(&obj.id)
        .cloned();
    if let Some(q_slot) = q_slot {
        let _ = q_slot.close_and_drain(false);
    }
});

win64_abi_fn!(ds_queue_get_error_event(this: *mut DStorageComObject) -> u64 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    if obj.kind != DStorageComKind::Queue {
        return 0;
    }
    let q_slot = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queues
        .get(&obj.id)
        .cloned();
    q_slot
        .map(|q| {
            q.state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .error_event_handle
        })
        .unwrap_or(0)
});

win64_abi_fn!(ds_queue_retrieve_error_record(
    this: *mut DStorageComObject,
    record_ptr: *mut DStorageErrorRecord,
) -> () {
    if !is_valid_mut_ptr_for(record_ptr) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if obj.kind != DStorageComKind::Queue {
        return;
    }
    let q_slot = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queues
        .get(&obj.id)
        .cloned();
    if let Some(q_slot) = q_slot {
        let mut q = q_slot
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (hr, cmd_ty, req, fname) = q
            .first_error
            .take()
            .unwrap_or((S_OK, 0, DStorageRequestRaw::default(), None));
        let mut rec = DStorageErrorRecord {
            failure_count: q.error_count,
            _pad: 0,
            first_failure_hresult: hr,
            first_failure_command_type: cmd_ty,
            filename: [0; 260],
            request_name: [0; 260],
            _pad_req: 0,
            failed_request: req,
        };
        if let Some(path) = fname {
            for (dst, ch) in rec.filename[..259].iter_mut().zip(path.encode_utf16()) {
                *dst = ch;
            }
        }
        ptr::write_unaligned(record_ptr, rec);
        q.error_count = 0;
        let ev = q.error_event_handle;
        drop(q);
        if ev != 0 {
            if let Some(thr) = &obj.bridge.threading {
                let _ = thr.reset_event(ev, &obj.bridge.recorder);
            }
        }
    }
});

win64_abi_fn!(ds_queue_query(
    this: *mut DStorageComObject,
    info_ptr: *mut DStorageQueueInfo,
) -> () {
    if !is_valid_mut_ptr_for(info_ptr) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if obj.kind != DStorageComKind::Queue {
        return;
    }
    let q_slot = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queues
        .get(&obj.id)
        .cloned();
    if let Some(q_slot) = q_slot {
        let q = q_slot
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let used = q.pending.len().saturating_add(q.in_flight);
        let empty = (q.desc.capacity as usize).saturating_sub(used) as u32;
        let half = ((q.desc.capacity as usize) / 2).max(1);
        let info = DStorageQueueInfo {
            desc: q.desc,
            empty_slot_count: empty,
            request_count_until_auto_submit: half.saturating_sub(q.pending.len()) as u32,
        };
        ptr::write_unaligned(info_ptr, info);
    }
});

// Spec: Microsoft DirectStorage SDK `dstorage.h` `IDStorageFactory` vtable:
// 0: QueryInterface, 1: AddRef, 2: Release, 3: CreateQueue,
// 4: OpenFile, 5: CreateStatusArray, 6: SetDebugFlags, 7: SetStagingBufferSize.
static VTBL_DSTORAGE_FACTORY: ComVTable<8> = ComVTable([
    ds_qi as *const () as *const c_void,
    ds_add_ref as *const () as *const c_void,
    ds_release as *const () as *const c_void,
    ds_factory_create_queue as *const () as *const c_void,
    ds_factory_open_file as *const () as *const c_void,
    ds_factory_create_status_array as *const () as *const c_void,
    ds_factory_set_debug_flags as *const () as *const c_void,
    ds_factory_set_staging_size as *const () as *const c_void,
]);

// Spec: Microsoft DirectStorage SDK `dstorage.h` `IDStorageQueue` / `IDStorageQueue1` vtable:
// 0: QueryInterface, 1: AddRef, 2: Release, 3: EnqueueRequest,
// 4: EnqueueStatus, 5: EnqueueSignal, 6: Submit, 7: CancelRequestsWithTag,
// 8: Close, 9: GetErrorEvent, 10: RetrieveErrorRecord, 11: Query, 12: EnqueueSetEvent.
static VTBL_DSTORAGE_QUEUE: ComVTable<13> = ComVTable([
    ds_qi as *const () as *const c_void,
    ds_add_ref as *const () as *const c_void,
    ds_release as *const () as *const c_void,
    ds_queue_enqueue_request as *const () as *const c_void,
    ds_queue_enqueue_status as *const () as *const c_void,
    ds_queue_enqueue_signal as *const () as *const c_void,
    ds_queue_submit as *const () as *const c_void,
    ds_queue_cancel_with_tag as *const () as *const c_void,
    ds_queue_close as *const () as *const c_void,
    ds_queue_get_error_event as *const () as *const c_void,
    ds_queue_retrieve_error_record as *const () as *const c_void,
    ds_queue_query as *const () as *const c_void,
    ds_queue_enqueue_set_event as *const () as *const c_void,
]);

static VTBL_DSTORAGE_FILE: ComVTable<5> = ComVTable([
    ds_qi as *const () as *const c_void,
    ds_add_ref as *const () as *const c_void,
    ds_release as *const () as *const c_void,
    ds_file_close as *const () as *const c_void,
    ds_file_get_info as *const () as *const c_void,
]);

static VTBL_DSTORAGE_STATUS_ARRAY: ComVTable<5> = ComVTable([
    ds_qi as *const () as *const c_void,
    ds_add_ref as *const () as *const c_void,
    ds_release as *const () as *const c_void,
    ds_status_is_complete as *const () as *const c_void,
    ds_status_get_hresult as *const () as *const c_void,
]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12_com::{
        D3d12HeapProperties, D3d12ResourceDesc, DxgiSampleDesc, GuestComObject,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COMMON, IID_ID3D12_FENCE,
        IID_ID3D12_RESOURCE,
    };
    use crate::runtime::SimulatedRhiDevice;
    use crate::threading::WAIT_OBJECT_0;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_rhi::GraphicsDevice;
    use std::time::{Duration, Instant};

    unsafe fn vslot<T: Copy>(obj: *mut DStorageComObject, idx: usize) -> T {
        let vt = (*obj).vtable;
        ptr::read(vt.add(idx) as *const T)
    }

    unsafe fn d3d_vslot<T: Copy>(obj: *mut GuestComObject, idx: usize) -> T {
        let vt = *(obj as *const *const *const c_void);
        ptr::read(vt.add(idx) as *const T)
    }

    fn recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "dstorage-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn dstorage_streams_file_to_memory_d3d12_buffer_fence_and_captures_errors() {
        let temp_dir = std::env::temp_dir().join(format!(
            "al_dstorage_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&temp_dir).unwrap();
        let payload: Vec<u8> = (0..1024u32).map(|i| ((i * 17 + 5) & 0xFF) as u8).collect();
        std::fs::write(temp_dir.join("chunk.bin"), &payload).unwrap();

        let rec = recorder();
        let next_h = Arc::new(AtomicU64::new(0x1000));
        let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_h)));
        vfs.mount_root("D:\\", &temp_dir).unwrap();
        let thr = Arc::new(ThreadingRuntime::new(next_h));
        let sim = SimulatedRhiDevice::vulkan_baseline(
            "AnotherLayer DStorage Sim",
            4 * 1024 * 1024 * 1024,
        );
        let d3d12 = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            None,
            Some(Arc::clone(&thr)),
            rec.clone(),
        )
        .unwrap();
        let ds = DStorageComBridge::new(
            vfs,
            Some(Arc::clone(&thr)),
            Some(Arc::clone(&d3d12)),
            rec.clone(),
        );

        unsafe {
            #[cfg(target_arch = "x86_64")]
            type AbiRel = unsafe extern "win64" fn(*mut DStorageComObject) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRel = unsafe extern "system" fn(*mut DStorageComObject) -> u32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateQ = unsafe extern "win64" fn(
                *mut DStorageComObject,
                *const DStorageQueueDesc,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateQ = unsafe extern "system" fn(
                *mut DStorageComObject,
                *const DStorageQueueDesc,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateStatus = unsafe extern "win64" fn(
                *mut DStorageComObject,
                u32,
                *const u8,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateStatus = unsafe extern "system" fn(
                *mut DStorageComObject,
                u32,
                *const u8,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiOpenFile = unsafe extern "win64" fn(
                *mut DStorageComObject,
                *const u16,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiOpenFile = unsafe extern "system" fn(
                *mut DStorageComObject,
                *const u16,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;

            let mut factory_raw = ptr::null_mut();
            assert_eq!(
                dstorage_get_factory_com(&ds, &IID_IDSTORAGE_FACTORY, &mut factory_raw),
                S_OK
            );
            let factory = factory_raw.cast::<DStorageComObject>();
            let f_rel: AbiRel = vslot(factory, 2);

            let q_desc = DStorageQueueDesc {
                source_type: DSTORAGE_REQUEST_SOURCE_FILE,
                capacity: 32,
                priority: 0,
                _pad: [0; 5],
                name: 0,
                device: 0,
            };
            let mut q_raw = ptr::null_mut();
            let f_create_q: AbiCreateQ = vslot(factory, 3);
            assert_eq!(
                f_create_q(factory, &q_desc, &IID_IDSTORAGE_QUEUE1, &mut q_raw),
                S_OK
            );
            let queue = q_raw.cast::<DStorageComObject>();

            let mut st_raw = ptr::null_mut();
            let f_create_st: AbiCreateStatus = vslot(factory, 5);
            assert_eq!(
                f_create_st(
                    factory,
                    4,
                    ptr::null(),
                    &IID_IDSTORAGE_STATUS_ARRAY,
                    &mut st_raw
                ),
                S_OK
            );
            let status = st_raw.cast::<DStorageComObject>();

            let path_w: Vec<u16> = "D:\\chunk.bin\0".encode_utf16().collect();
            let mut file_raw = ptr::null_mut();
            let f_open: AbiOpenFile = vslot(factory, 4);
            assert_eq!(
                f_open(factory, path_w.as_ptr(), &IID_IDSTORAGE_FILE, &mut file_raw),
                S_OK
            );
            let file = file_raw.cast::<DStorageComObject>();

            #[cfg(target_arch = "x86_64")]
            type AbiFileInfo = unsafe extern "win64" fn(
                *mut DStorageComObject,
                *mut Win32ByHandleFileInformation,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiFileInfo = unsafe extern "system" fn(
                *mut DStorageComObject,
                *mut Win32ByHandleFileInformation,
            ) -> i32;
            let f_info: AbiFileInfo = vslot(file, 4);
            let mut fi = Win32ByHandleFileInformation::default();
            assert_eq!(f_info(file, &mut fi), S_OK);
            assert_eq!(fi.file_size_low, 1024);

            // Create D3D12 destination resource & fence
            let dev = d3d12.create_d3d12_device();
            #[cfg(target_arch = "x86_64")]
            type AbiD3dRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiD3dRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateRes = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12HeapProperties,
                u32,
                *const D3d12ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateRes = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12HeapProperties,
                u32,
                *const D3d12ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateFence = unsafe extern "win64" fn(
                *mut GuestComObject,
                u64,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateFence = unsafe extern "system" fn(
                *mut GuestComObject,
                u64,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiFenceCompleted = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiFenceCompleted = unsafe extern "system" fn(*mut GuestComObject) -> u64;

            let f_d3d_rel: AbiD3dRel = d3d_vslot(dev, 2);
            let f_create_res: AbiCreateRes = d3d_vslot(dev, 27);
            let f_create_fence: AbiCreateFence = d3d_vslot(dev, 36);
            let mut gpu_buf = ptr::null_mut();
            let buf_desc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                alignment: 0,
                width: 1024,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 0,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                layout: 1,
                flags: 0,
            };
            assert_eq!(
                f_create_res(
                    dev,
                    &D3d12HeapProperties {
                        kind: 2,
                        ..Default::default()
                    },
                    0,
                    &buf_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut gpu_buf,
                ),
                S_OK
            );
            let mut fence = ptr::null_mut();
            assert_eq!(
                f_create_fence(dev, 0, 0, &IID_ID3D12_FENCE, &mut fence),
                S_OK
            );
            let f_fence_val: AbiFenceCompleted = d3d_vslot(fence, 8);

            // Enqueue File -> Memory, File -> D3D12 Buffer, Status, Signal, SetEvent
            let mut dst_mem = vec![0u8; 256];
            let req_mem = DStorageRequestRaw {
                options: DStorageRequestOptions {
                    compression_and_reserved: 0,
                    source_and_dest_flags: DSTORAGE_REQUEST_SOURCE_FILE
                        | (DSTORAGE_REQUEST_DESTINATION_MEMORY << 1),
                },
                source_words: [file as usize as u64, 128, 256],
                destination_words: [dst_mem.as_mut_ptr() as usize as u64, 256, 0, 0, 0],
                uncompressed_size: 256,
                ..Default::default()
            };
            let req_gpu = DStorageRequestRaw {
                options: DStorageRequestOptions {
                    compression_and_reserved: 0,
                    source_and_dest_flags: DSTORAGE_REQUEST_SOURCE_FILE
                        | (DSTORAGE_REQUEST_DESTINATION_BUFFER << 1),
                },
                source_words: [file as usize as u64, 0, 512],
                destination_words: [gpu_buf as usize as u64, 64, 512, 0, 0],
                uncompressed_size: 512,
                ..Default::default()
            };

            #[cfg(target_arch = "x86_64")]
            type AbiEnqReq =
                unsafe extern "win64" fn(*mut DStorageComObject, *const DStorageRequestRaw);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiEnqReq =
                unsafe extern "system" fn(*mut DStorageComObject, *const DStorageRequestRaw);
            #[cfg(target_arch = "x86_64")]
            type AbiEnqSig = unsafe extern "win64" fn(*mut DStorageComObject, *mut c_void, u64);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiEnqSig = unsafe extern "system" fn(*mut DStorageComObject, *mut c_void, u64);
            #[cfg(target_arch = "x86_64")]
            type AbiEnqSt =
                unsafe extern "win64" fn(*mut DStorageComObject, *mut DStorageComObject, u32);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiEnqSt =
                unsafe extern "system" fn(*mut DStorageComObject, *mut DStorageComObject, u32);
            #[cfg(target_arch = "x86_64")]
            type AbiSubmit = unsafe extern "win64" fn(*mut DStorageComObject);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiSubmit = unsafe extern "system" fn(*mut DStorageComObject);
            #[cfg(target_arch = "x86_64")]
            type AbiEnqEv = unsafe extern "win64" fn(*mut DStorageComObject, u64);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiEnqEv = unsafe extern "system" fn(*mut DStorageComObject, u64);
            #[cfg(target_arch = "x86_64")]
            type AbiIsComp = unsafe extern "win64" fn(*mut DStorageComObject, u32) -> bool;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiIsComp = unsafe extern "system" fn(*mut DStorageComObject, u32) -> bool;
            #[cfg(target_arch = "x86_64")]
            type AbiGetHr = unsafe extern "win64" fn(*mut DStorageComObject, u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiGetHr = unsafe extern "system" fn(*mut DStorageComObject, u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiErrEv = unsafe extern "win64" fn(*mut DStorageComObject) -> u64;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiErrEv = unsafe extern "system" fn(*mut DStorageComObject) -> u64;
            #[cfg(target_arch = "x86_64")]
            type AbiErrRec =
                unsafe extern "win64" fn(*mut DStorageComObject, *mut DStorageErrorRecord);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiErrRec =
                unsafe extern "system" fn(*mut DStorageComObject, *mut DStorageErrorRecord);

            let done_ev = thr.create_event(true, false, &rec);
            let f_enq_req: AbiEnqReq = vslot(queue, 3);
            let f_enq_st: AbiEnqSt = vslot(queue, 4);
            let f_enq_sig: AbiEnqSig = vslot(queue, 5);
            let f_submit: AbiSubmit = vslot(queue, 6);
            let f_err_ev: AbiErrEv = vslot(queue, 9);
            let f_err_rec: AbiErrRec = vslot(queue, 10);
            let f_enq_ev: AbiEnqEv = vslot(queue, 12);
            let f_st_comp: AbiIsComp = vslot(status, 3);
            let f_st_hr: AbiGetHr = vslot(status, 4);

            let wait_status = |idx: u32| {
                let deadline = Instant::now() + Duration::from_secs(5);
                while !f_st_comp(status, idx) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
            };

            f_enq_req(queue, &req_mem);
            f_enq_req(queue, &req_gpu);
            f_enq_st(queue, status, 0);
            f_enq_sig(queue, fence.cast::<c_void>(), 42);
            f_enq_ev(queue, done_ev);
            f_submit(queue);

            assert_eq!(
                thr.wait_for_single_object(done_ev, 5_000, &rec),
                WAIT_OBJECT_0
            );
            wait_status(0);
            assert!(f_st_comp(status, 0));
            assert_eq!(f_st_hr(status, 0), S_OK);
            assert_eq!(dst_mem, payload[128..384]);
            assert_eq!(f_fence_val(fence), 42);

            // Verify out-of-range read signals error event and populates RetrieveErrorRecord.
            let bad_req = DStorageRequestRaw {
                options: DStorageRequestOptions {
                    compression_and_reserved: 0,
                    source_and_dest_flags: DSTORAGE_REQUEST_SOURCE_FILE
                        | (DSTORAGE_REQUEST_DESTINATION_MEMORY << 1),
                },
                source_words: [file as usize as u64, 900, 512],
                destination_words: [dst_mem.as_mut_ptr() as usize as u64, 256, 0, 0, 0],
                ..Default::default()
            };
            f_enq_req(queue, &bad_req);
            f_enq_st(queue, status, 1);
            f_submit(queue);

            let err_ev = f_err_ev(queue);
            assert_eq!(
                thr.wait_for_single_object(err_ev, 5_000, &rec),
                WAIT_OBJECT_0
            );
            // `err_ev` is signaled as soon as the failing request executes, before the
            // trailing `QueuedCommand::Status` entry completes on the worker thread.
            wait_status(1);
            let mut err_rec = DStorageErrorRecord::default();
            assert_eq!(std::mem::size_of::<DStorageErrorRecord>(), 904);
            f_err_rec(queue, &mut err_rec);
            assert_eq!(err_rec.failure_count, 1);
            assert_ne!(err_rec.first_failure_hresult, S_OK);
            let nul_pos = err_rec
                .filename
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(err_rec.filename.len());
            assert_eq!(
                String::from_utf16_lossy(&err_rec.filename[..nul_pos]),
                "D:\\chunk.bin"
            );
            assert!(f_st_comp(status, 1));
            assert_ne!(f_st_hr(status, 1), S_OK);

            // Cross-batch error propagation: failing request in batch 1 must be visible to
            // a Status entry submitted separately in batch 2.
            f_enq_req(queue, &bad_req);
            f_submit(queue);
            f_enq_st(queue, status, 2);
            f_submit(queue);
            wait_status(2);
            assert!(f_st_comp(status, 2));
            assert_ne!(f_st_hr(status, 2), S_OK);

            for o in [gpu_buf, fence, dev] {
                f_d3d_rel(o);
            }
            for o in [file, status, queue, factory] {
                f_rel(o);
            }
        }
        assert_eq!(d3d12.leaked_com_object_count(), 0);
        assert_eq!(ds.leaked_com_object_count(), 0);
        {
            let guard = ds
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(guard.files.is_empty(), "released files must be removed");
            assert!(guard.queues.is_empty(), "released queues must be removed");
            assert!(
                guard.status_arrays.is_empty(),
                "released status arrays must be removed"
            );
        }
        let st = ds.stats();
        assert_eq!(st.files_opened, 1);
        assert!(st.bytes_streamed >= 768);
        assert_eq!(st.fence_signals, 1);
        assert_eq!(st.error_count, 2);
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn non_canonical_high_guest_ptrs_rejected() {
        let low = 0x0000_0000_0000_1000usize as *mut DStorageComObject;
        let high_non_canon = 0x645f_3fa8_0000_0000usize as *mut DStorageComObject;
        let kernel_hi = 0xFFFF_8000_0000_0000usize as *mut DStorageComObject;
        for bad in [ptr::null_mut(), low, high_non_canon, kernel_hi] {
            assert!(!is_valid_ptr(bad.cast_const()));
            assert!(!is_valid_mut_ptr(bad));
            unsafe {
                assert!(valid_obj(bad).is_none());
                assert!(read_utf16_cstr(bad.cast::<u16>()).is_empty());
                assert!(read_utf8_cstr(bad.cast::<u8>(), 64).is_empty());
            }
        }
    }

    fn build_gdeflate_stored_stream(tiles: &[&[u8]]) -> Vec<u8> {
        let num_tiles = tiles.len() as u16;
        let last_len = tiles.last().map_or(0, |t| t.len());
        let last_field = if last_len == GDEFLATE_TILE_SIZE {
            0u32
        } else {
            last_len as u32
        };
        let flags = last_field << 4;
        let mut out = Vec::new();
        out.push(GDEFLATE_ID);
        out.push(GDEFLATE_MAGIC);
        out.extend_from_slice(&num_tiles.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        let mut off = 0u32;
        for t in tiles {
            out.extend_from_slice(&off.to_le_bytes());
            off += t.len() as u32;
        }
        for t in tiles {
            out.extend_from_slice(t);
        }
        out
    }

    #[test]
    fn dstorage_validation_limits_memory_source_and_gdeflate_tiles() {
        let rec = recorder();
        let next_h = Arc::new(AtomicU64::new(0x2000));
        let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_h)));
        let thr = Arc::new(ThreadingRuntime::new(next_h));
        let ds = DStorageComBridge::new(vfs, Some(Arc::clone(&thr)), None, rec.clone());

        // Single-tile stored GDeflate decode.
        let single_payload: Vec<u8> = (0..1234usize)
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let single_stream = build_gdeflate_stored_stream(&[&single_payload]);
        let decoded = decode_gdeflate_stream(&single_stream, single_payload.len() as u32).unwrap();
        assert_eq!(decoded, single_payload);

        // Multi-tile stored GDeflate batch (64 KiB full tile + 513-byte tail tile).
        let tile0: Vec<u8> = (0..GDEFLATE_TILE_SIZE).map(|i| (i & 0xFF) as u8).collect();
        let tile1: Vec<u8> = (0..513usize).map(|i| ((i ^ 0xA5) & 0xFF) as u8).collect();
        let multi_stream = build_gdeflate_stored_stream(&[&tile0, &tile1]);
        let expected_len = (GDEFLATE_TILE_SIZE + 513) as u32;
        let decoded_multi = decode_gdeflate_stream(&multi_stream, expected_len).unwrap();
        assert_eq!(decoded_multi.len(), expected_len as usize);
        assert_eq!(&decoded_multi[..GDEFLATE_TILE_SIZE], tile0.as_slice());
        assert_eq!(&decoded_multi[GDEFLATE_TILE_SIZE..], tile1.as_slice());

        // Decompression size mismatch rejected.
        assert_eq!(
            decode_gdeflate_stream(&single_stream, single_payload.len() as u32 + 1),
            Err(E_INVALIDARG)
        );
        // Corrupt header/magic rejected.
        let mut bad_magic = single_stream.clone();
        bad_magic[1] = 0x00;
        assert_eq!(decode_gdeflate_stream(&bad_magic, 0), Err(E_INVALIDARG));
        // Zero tiles rejected.
        let mut zero_tiles = single_stream.clone();
        zero_tiles[2..4].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(decode_gdeflate_stream(&zero_tiles, 0), Err(E_INVALIDARG));
        // Truncated tile offset table rejected.
        assert_eq!(
            decode_gdeflate_stream(&single_stream[..10], 0),
            Err(E_INVALIDARG)
        );
        // Oversized tile (> uncompressed tile size) rejected.
        let mut oversized = single_stream.clone();
        oversized.push(0x99);
        assert_eq!(decode_gdeflate_stream(&oversized, 0), Err(E_INVALIDARG));
        // Compressed (shorter-than-tile) payload returns E_NOTIMPL cleanly.
        assert_eq!(
            decode_gdeflate_stream(&single_stream[..single_stream.len() - 1], 0),
            Err(E_NOTIMPL)
        );
        // Non-monotonic offsets rejected.
        let mut bad_off = multi_stream.clone();
        bad_off[12..16].copy_from_slice(&0u32.to_le_bytes());
        bad_off[8..12].copy_from_slice(&16u32.to_le_bytes());
        assert_eq!(decode_gdeflate_stream(&bad_off, 0), Err(E_INVALIDARG));
        // Oversized declared output rejected (num_tiles=4096 -> 256 MiB > 128 MiB cap).
        let huge_hdr = GDeflateStreamHeader {
            id: GDEFLATE_ID,
            magic: GDEFLATE_MAGIC,
            num_tiles: 4096,
            tile_size_idx: 0,
            last_tile_size: 0,
        };
        assert_eq!(huge_hdr.total_uncompressed_size(), Err(E_INVALIDARG));

        unsafe {
            #[cfg(target_arch = "x86_64")]
            type AbiRel = unsafe extern "win64" fn(*mut DStorageComObject) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRel = unsafe extern "system" fn(*mut DStorageComObject) -> u32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateQ = unsafe extern "win64" fn(
                *mut DStorageComObject,
                *const DStorageQueueDesc,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateQ = unsafe extern "system" fn(
                *mut DStorageComObject,
                *const DStorageQueueDesc,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateStatus = unsafe extern "win64" fn(
                *mut DStorageComObject,
                u32,
                *const u8,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateStatus = unsafe extern "system" fn(
                *mut DStorageComObject,
                u32,
                *const u8,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiEnqReq =
                unsafe extern "win64" fn(*mut DStorageComObject, *const DStorageRequestRaw);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiEnqReq =
                unsafe extern "system" fn(*mut DStorageComObject, *const DStorageRequestRaw);
            #[cfg(target_arch = "x86_64")]
            type AbiEnqSt =
                unsafe extern "win64" fn(*mut DStorageComObject, *mut DStorageComObject, u32);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiEnqSt =
                unsafe extern "system" fn(*mut DStorageComObject, *mut DStorageComObject, u32);
            #[cfg(target_arch = "x86_64")]
            type AbiSubmit = unsafe extern "win64" fn(*mut DStorageComObject);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiSubmit = unsafe extern "system" fn(*mut DStorageComObject);
            #[cfg(target_arch = "x86_64")]
            type AbiIsComp = unsafe extern "win64" fn(*mut DStorageComObject, u32) -> bool;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiIsComp = unsafe extern "system" fn(*mut DStorageComObject, u32) -> bool;
            #[cfg(target_arch = "x86_64")]
            type AbiGetHr = unsafe extern "win64" fn(*mut DStorageComObject, u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiGetHr = unsafe extern "system" fn(*mut DStorageComObject, u32) -> i32;

            let mut factory_raw = ptr::null_mut();
            assert_eq!(
                dstorage_get_factory_com(&ds, &IID_IDSTORAGE_FACTORY, &mut factory_raw),
                S_OK
            );
            let factory = factory_raw.cast::<DStorageComObject>();
            let f_rel: AbiRel = vslot(factory, 2);
            let f_create_q: AbiCreateQ = vslot(factory, 3);
            let f_create_st: AbiCreateStatus = vslot(factory, 5);

            // Queue & StatusArray capacity limits enforced.
            let mut out = ptr::null_mut();
            let bad_q_zero = DStorageQueueDesc {
                capacity: 0,
                ..Default::default()
            };
            assert_eq!(
                f_create_q(factory, &bad_q_zero, &IID_IDSTORAGE_QUEUE, &mut out),
                E_INVALIDARG
            );
            let bad_q_huge = DStorageQueueDesc {
                capacity: DSTORAGE_MAX_QUEUE_CAPACITY + 1,
                ..Default::default()
            };
            assert_eq!(
                f_create_q(factory, &bad_q_huge, &IID_IDSTORAGE_QUEUE, &mut out),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_st(
                    factory,
                    0,
                    ptr::null(),
                    &IID_IDSTORAGE_STATUS_ARRAY,
                    &mut out
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_st(
                    factory,
                    DSTORAGE_MAX_STATUS_ARRAY_CAPACITY + 1,
                    ptr::null(),
                    &IID_IDSTORAGE_STATUS_ARRAY,
                    &mut out
                ),
                E_INVALIDARG
            );

            // Memory -> Memory GDeflate stored stream through queue.
            let ok_q_desc = DStorageQueueDesc {
                source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
                capacity: 16,
                ..Default::default()
            };
            let mut q_raw = ptr::null_mut();
            assert_eq!(
                f_create_q(factory, &ok_q_desc, &IID_IDSTORAGE_QUEUE1, &mut q_raw),
                S_OK
            );
            let queue = q_raw.cast::<DStorageComObject>();
            let mut st_raw = ptr::null_mut();
            assert_eq!(
                f_create_st(
                    factory,
                    4,
                    ptr::null(),
                    &IID_IDSTORAGE_STATUS_ARRAY,
                    &mut st_raw
                ),
                S_OK
            );
            let status = st_raw.cast::<DStorageComObject>();

            let f_enq_req: AbiEnqReq = vslot(queue, 3);
            let f_enq_st: AbiEnqSt = vslot(queue, 4);
            let f_submit: AbiSubmit = vslot(queue, 6);
            let f_st_comp: AbiIsComp = vslot(status, 3);
            let f_st_hr: AbiGetHr = vslot(status, 4);

            let mut dst = vec![0u8; single_payload.len()];
            let req = DStorageRequestRaw {
                options: DStorageRequestOptions {
                    compression_and_reserved: u64::from(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE),
                    source_and_dest_flags: DSTORAGE_REQUEST_SOURCE_MEMORY
                        | (DSTORAGE_REQUEST_DESTINATION_MEMORY << 1),
                },
                source_words: [
                    single_stream.as_ptr() as usize as u64,
                    single_stream.len() as u64,
                    0,
                ],
                destination_words: [dst.as_mut_ptr() as usize as u64, dst.len() as u64, 0, 0, 0],
                uncompressed_size: single_payload.len() as u32,
                ..Default::default()
            };
            f_enq_req(queue, &req);
            f_enq_st(queue, status, 0);
            f_submit(queue);

            let deadline = Instant::now() + Duration::from_secs(5);
            while !f_st_comp(status, 0) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(f_st_comp(status, 0));
            assert_eq!(f_st_hr(status, 0), S_OK);
            assert_eq!(dst, single_payload);

            // Oversized memory source rejected cleanly (no OOM/panic).
            let bad_mem_req = DStorageRequestRaw {
                options: DStorageRequestOptions {
                    compression_and_reserved: 0,
                    source_and_dest_flags: DSTORAGE_REQUEST_SOURCE_MEMORY
                        | (DSTORAGE_REQUEST_DESTINATION_MEMORY << 1),
                },
                source_words: [single_stream.as_ptr() as usize as u64, u32::MAX as u64, 0],
                destination_words: [dst.as_mut_ptr() as usize as u64, dst.len() as u64, 0, 0, 0],
                ..Default::default()
            };
            f_enq_req(queue, &bad_mem_req);
            f_enq_st(queue, status, 1);
            f_submit(queue);
            let deadline2 = Instant::now() + Duration::from_secs(5);
            while !f_st_comp(status, 1) && Instant::now() < deadline2 {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(f_st_comp(status, 1));
            assert_eq!(f_st_hr(status, 1), E_INVALIDARG);

            for o in [status, queue, factory] {
                f_rel(o);
            }
        }
        assert_eq!(ds.leaked_com_object_count(), 0);
    }

    #[test]
    fn dstorage_fuzz_1000_malformed_gdeflate_and_requests_no_panics() {
        let rec = recorder();
        let next_h = Arc::new(AtomicU64::new(0x3000));
        let vfs = Arc::new(VfsRouter::new(next_h));
        let ds = DStorageComBridge::new(vfs, None, None, rec);

        let mut seed: u64 = 0x5EED_0686_D570_u64;
        let next = |s: &mut u64| -> u64 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };

        for i in 0..1000u32 {
            let r = next(&mut seed);
            let len = (r as usize) % 96;
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                buf.push((next(&mut seed) & 0xFF) as u8);
            }
            // Bias 25% of cases to carry the valid GDeflate magic prefix.
            if i % 4 == 0 && buf.len() >= 2 {
                buf[0] = GDEFLATE_ID;
                buf[1] = GDEFLATE_MAGIC;
            }
            let expected_sz = if i % 3 == 0 { 0 } else { (r >> 16) as u32 };
            let _ = decode_gdeflate_stream(&buf, expected_sz);

            let raw = DStorageRequestRaw {
                options: DStorageRequestOptions {
                    compression_and_reserved: next(&mut seed),
                    source_and_dest_flags: next(&mut seed),
                },
                source_words: [
                    if i % 2 == 0 { 0 } else { next(&mut seed) },
                    next(&mut seed),
                    next(&mut seed),
                ],
                destination_words: [
                    if i % 2 == 0 { 0 } else { next(&mut seed) },
                    next(&mut seed),
                    next(&mut seed),
                    next(&mut seed),
                    next(&mut seed),
                ],
                uncompressed_size: expected_sz,
                ..Default::default()
            };
            let cmd = parse_queued_request(&raw);
            if let QueuedCommand::Request {
                compression,
                source,
                dest,
                raw,
            } = cmd
            {
                let ctx = ds.worker_ctx();
                let _ = execute_dstorage_request(
                    &ctx,
                    compression,
                    raw.uncompressed_size,
                    &source,
                    &dest,
                );
            }
        }
        assert_eq!(ds.leaked_com_object_count(), 0);
    }
}
