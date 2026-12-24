//! From-scratch stateful HLE runtime context, core Win64/GDK shims,
//! RHI device/queue bootstrap bridge, and dynamic dispatch table.
// Spec: https://learn.microsoft.com/en-us/gaming/gdk/_content/gc/reference/system/xmem/xmem
// Spec: https://learn.microsoft.com/en-us/gaming/gdk/_content/gc/reference/system/xsystem/xsystem
// Spec: https://learn.microsoft.com/en-us/gaming/gdk/_content/gc/reference/system/xasync/xasync
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-d3d12createdevice
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dstorage/nf-dstorage-dstoragegetfactory

use crate::async_io::{
    AsyncIoManager, IoCompletionPortHandle, OverlappedRequestId, OverlappedResult,
    QueuedCompletionStatus,
};
use crate::audio_apu::{
    AcpHalHandle, AcpShapeContextPool, ApuAllocation, AudioApuRuntime, XApuCommand,
    XApuConnectionHandle, XApuResult, XDspConnectionHandle,
};
use crate::audio_input_com::AudioInputComBridge;
use crate::bvh_builder::{
    BvhBatchedBuildDesc, BvhBuilderHandle, BvhBuilderRuntime, BvhCopyMode, BvhPrebuildInfo,
    BvhPrebuildInputs,
};
use crate::d3d12_com::D3D12ComBridge;
use crate::fidelityfx::{
    FfxContextHandle, FfxCreateContextDesc, FfxDispatchDesc, FfxQueryRequest, FfxQueryResult,
    FfxRuntime,
};
use crate::input::{
    GameInputReading, InputRuntime, XInputCapabilities, XInputState, XInputVibration,
};
use crate::loader_hle::{bcrypt_gen_random_vec, DynamicModuleRegistry, ProcLookup};
use crate::resolver::{classify_import, resolve_import_symbol_name, ImportResolution};
use crate::sys_services::{
    GuestSystemInfo, LogicalProcessorInfoEx, LogicalProcessorRelation, ProcessorNumber,
    StorageContainerHandle, StorageProviderHandle, SysServicesRuntime,
};
use crate::threading::{AsyncWorkerPool, InitOnceBeginResult, ThreadingRuntime, INFINITE};
use crate::veh::{
    GuestContextRecord, VehDispatchResult, VehHandle, VehManager, EXCEPTION_CONTINUE_EXECUTION,
    EXCEPTION_CONTINUE_SEARCH,
};
use crate::vfs::{
    SeekOrigin, VfsFileAttributeData, VfsFindData, VfsFindHandle, VfsHandle, VfsRouter,
    MAX_VFS_PATH_LEN,
};
use crate::video_bridge::{
    BinkFrameBuffersInfo, BinkHandle, BinkOpenOptions, BinkPlatformInfo, VideoBridgeRuntime,
};
use crate::vmem::{
    GuestVmemManager, HeapHandle, MemoryBasicInformation, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
    PAGE_READWRITE,
};
use crate::window::{CreateWindowDesc, WindowMessage, WindowRuntime, PM_REMOVE, SW_SHOW};
use crate::winsock_sandbox::{
    SandboxAddrInfo, SandboxSockAddr, WinsockSandbox, WsaDataInfo, WSA_SUCCESS,
};
use crate::xg_layout::{
    XgComputerHandle, XgLayoutRuntime, XgSwizzleMode, XgTextureDesc, XgTextureLayout,
};
use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, HostCpuFeatures, SubsystemDomain,
    TelemetryMemoryClass, TelemetryValue,
};
use al_loader::{ImportSymbol, RuntimeFunction};
use al_rhi::{
    AdaptiveBudgetConfig, AdaptiveVramController, BackendKind, CommandQueueDesc,
    CommandQueueHandle, CommandQueueKind, D3D12Capabilities, FenceHandle, GraphicsDevice,
    MemoryBudgetSnapshot, RhiCapabilities, VulkanCapabilities,
};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Maximum alignment permitted for `XMemAlloc` (1 GiB).
pub const MAX_XMEM_ALIGNMENT: u64 = 1u64 << 30;
/// Canonical user-mode 48-bit VA base for `XMemAlloc` reservations.
const XMEM_VA_BASE: u64 = 0x0000_0100_0000_0000;
/// Canonical user-mode 48-bit VA ceiling for `XMemAlloc` reservations.
pub const MAX_XMEM_VA: u64 = 0x0000_7FFF_FFFF_0000;
/// Maximum simultaneous `XMemAlloc` table entries.
pub const MAX_XMEM_ALLOCATIONS: usize = 65_536;
/// Maximum simultaneous `XTaskQueue` handles tracked by `HleRuntimeContext`.
pub const MAX_TASK_QUEUES: usize = 1_024;
/// Maximum pending work items per `XTaskQueue`.
pub const MAX_PENDING_TASKS_PER_QUEUE: usize = 4_096;
/// Maximum simultaneous tracked `XAsyncBlock` entries.
pub const MAX_ASYNC_BLOCKS: usize = 16_384;
/// Maximum payload or read length for `XAsync` / `ReadFile` dispatch (64 MiB).
pub const MAX_XASYNC_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;
/// Maximum single `BCryptGenRandom` request length via dispatch (16 MiB).
pub const MAX_DISPATCH_RANDOM_BYTES: usize = 16 * 1024 * 1024;
/// Maximum simultaneous DXGI factories tracked by `HleRuntimeContext`.
pub const MAX_DXGI_FACTORIES: usize = 1_024;
/// Maximum simultaneous D3D12 devices tracked by `HleRuntimeContext`.
pub const MAX_D3D12_DEVICES: usize = 1_024;
/// Maximum simultaneous D3D12 command queues tracked by `HleRuntimeContext`.
pub const MAX_D3D12_QUEUES: usize = 4_096;
/// Maximum simultaneous DirectStorage queues tracked by `HleRuntimeContext`.
pub const MAX_DSTORAGE_QUEUES: usize = 4_096;
/// Safe upper horizon (10 years) for checked `Instant` deadline arithmetic.
const MAX_WAIT_HORIZON: Duration = Duration::from_secs(10 * 365 * 24 * 3600);

fn checked_deadline_ms(timeout_ms: u32) -> Option<Instant> {
    if timeout_ms == INFINITE {
        None
    } else {
        let now = Instant::now();
        let dur = Duration::from_millis(u64::from(timeout_ms));
        Some(
            now.checked_add(dur)
                .or_else(|| now.checked_add(MAX_WAIT_HORIZON))
                .unwrap_or(now),
        )
    }
}

/// Defense-in-depth guest path sanitizer enforced at the `HleDispatchTable` boundary before
/// forwarding any path query or file open to `VfsRouter`.
///
/// Rejects empty/oversized paths, embedded NUL or ASCII control bytes, UNC/Win32 device
/// prefixes (`\\`, `//`, `\/`, `/\`, `\??\`), drive-relative paths (`C:foo`), `..` traversal
/// segments (including trailing dots/spaces), and alternate data streams (`:`).
pub fn validate_sandbox_guest_path(path: &str) -> Result<(), AlError> {
    if path.is_empty() || path.len() > MAX_VFS_PATH_LEN {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::runtime",
            format!(
                "guest path length {} outside allowed range 1..={MAX_VFS_PATH_LEN}",
                path.len()
            ),
        ));
    }
    if path.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::runtime",
            "guest path containing NUL or control characters rejected",
        ));
    }
    if path.starts_with("\\\\")
        || path.starts_with("//")
        || path.starts_with("\\/")
        || path.starts_with("/\\")
        || path.starts_with("\\??\\")
        || path.starts_with("/??/")
    {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::runtime",
            "UNC or Win32 device namespace path rejected",
        ));
    }
    let normalized = path.replace('\\', "/");
    if normalized.starts_with("//") || normalized.starts_with("/??/") {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::runtime",
            "mixed-slash UNC or NT device namespace path rejected",
        ));
    }
    let bytes = normalized.as_bytes();
    let rest = if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        if bytes.len() == 2 || bytes[2] != b'/' {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::runtime",
                "drive-relative guest path rejected",
            ));
        }
        &normalized[2..]
    } else {
        normalized.as_str()
    };
    for seg in rest.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        let trimmed = seg.trim_end_matches([' ', '.']);
        if trimmed.is_empty() || seg.trim_matches(['.', ' ']).is_empty() || seg.trim() == ".." {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::runtime",
                "path traversal segment rejected",
            ));
        }
        if seg.contains(':') {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::runtime",
                "colon or alternate data stream segment rejected",
            ));
        }
    }
    Ok(())
}

/// Target console/host profile reported by `XSystem` capability shims.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XSystemDeviceType {
    Unknown,
    Pc,
    XboxOne,
    XboxOneS,
    XboxOneX,
    XboxScarlettLockhart,
    XboxScarlettAnaconda,
}

impl XSystemDeviceType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::Pc => "Pc",
            Self::XboxOne => "XboxOne",
            Self::XboxOneS => "XboxOneS",
            Self::XboxOneX => "XboxOneX",
            Self::XboxScarlettLockhart => "XboxScarlettLockhart",
            Self::XboxScarlettAnaconda => "XboxScarlettAnaconda",
        }
    }
}

/// Runtime info returned by `XSystemGetRuntimeInfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XSystemRuntimeInfo {
    pub os_version_major: u16,
    pub os_version_minor: u16,
    pub os_build: u16,
    pub os_revision: u16,
    pub device_type: XSystemDeviceType,
    pub host_cpu: HostCpuFeatures,
}

/// Live title memory status returned by `XMemQueryTitleMemory`.
/// Derived dynamically from live RHI/host budget snapshots (never hardcoded tier cliffs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XMemTitleMemoryStatus {
    pub total_budget_bytes: u64,
    pub available_bytes: u64,
    pub allocated_title_bytes: u64,
    pub external_used_bytes: u64,
    pub budget_clamp_ratio: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XMemAllocation {
    pub addr: u64,
    pub size: u64,
    pub alignment: u64,
    pub tag: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct XTaskQueueHandle(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct XAsyncBlockId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XAsyncStatus {
    Pending,
    Completed(i32),
    Canceled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct XTaskWorkItem {
    async_id: Option<XAsyncBlockId>,
    hresult: i32,
    payload: Vec<u8>,
    label: String,
}

#[derive(Debug, Clone, Default)]
struct XTaskQueueState {
    pending: VecDeque<XTaskWorkItem>,
    dispatched_count: u64,
}

#[derive(Debug, Clone)]
struct XAsyncBlockState {
    status: XAsyncStatus,
    result_payload: Vec<u8>,
    consumed: bool,
}

type SharedAsyncBlock = Arc<(Mutex<XAsyncBlockState>, Condvar)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DxgiFactoryHandle(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct D3D12DeviceHandle(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct D3D12CommandQueueHandle(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DStorageFactoryHandle(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DStorageQueueHandle(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DStorageSourceType {
    File,
    Memory,
}

impl DStorageSourceType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Memory => "memory",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DStorageQueueStatus {
    pub handle: DStorageQueueHandle,
    pub source_type: DStorageSourceType,
    pub capacity: u32,
    pub submitted_requests: u64,
    pub error_count: u32,
    pub completion_fence: Option<FenceHandle>,
}

/// Configuration for `HleRuntimeContext` (zero global state).
#[derive(Debug, Clone)]
pub struct HleRuntimeConfig {
    pub device_type: XSystemDeviceType,
    pub host_cpu: HostCpuFeatures,
    pub fallback_host_budget_bytes: u64,
    pub adaptive_budget: AdaptiveBudgetConfig,
}

impl Default for HleRuntimeConfig {
    fn default() -> Self {
        Self {
            device_type: XSystemDeviceType::XboxScarlettAnaconda,
            host_cpu: HostCpuFeatures {
                sse4_2: true,
                avx: true,
                avx2: true,
                xsave: true,
                sse4a_supported: false,
                clzero_supported: false,
            },
            fallback_host_budget_bytes: 8 * 1024 * 1024 * 1024,
            adaptive_budget: AdaptiveBudgetConfig::default(),
        }
    }
}

/// Type alias for `HleRuntimeContext`.
pub type HleRuntime = HleRuntimeContext;

/// Stateful, pure-Rust HLE runtime context managing `XMem`, `XSystem`, `XAsync`/`XTaskQueue`,
/// `DXGI`/`D3D12` RHI bridge handles, `DStorage` queues, `W^X` VMem/Heap, and Win32 boot state.
pub struct HleRuntimeContext {
    config: HleRuntimeConfig,
    vram_ctrl: AdaptiveVramController,
    next_va: u64,
    allocations: BTreeMap<u64, XMemAllocation>,
    allocated_bytes: u64,
    next_handle_id: Arc<AtomicU64>,
    task_queues: BTreeMap<XTaskQueueHandle, XTaskQueueState>,
    async_blocks: Arc<Mutex<BTreeMap<XAsyncBlockId, SharedAsyncBlock>>>,
    dxgi_factories: BTreeMap<DxgiFactoryHandle, BackendKind>,
    d3d12_devices: BTreeMap<D3D12DeviceHandle, BackendKind>,
    d3d12_queues: BTreeMap<D3D12CommandQueueHandle, CommandQueueHandle>,
    dstorage_factories: BTreeMap<DStorageFactoryHandle, bool>,
    dstorage_queues: BTreeMap<DStorageQueueHandle, DStorageQueueStatus>,
    pub vfs: Arc<VfsRouter>,
    pub threading: Arc<ThreadingRuntime>,
    pub async_pool: Arc<AsyncWorkerPool>,
    pub bvh_builder: BvhBuilderRuntime,
    pub xg_layout: XgLayoutRuntime,
    pub fidelityfx: FfxRuntime,
    pub audio_apu: AudioApuRuntime,
    pub video_bridge: VideoBridgeRuntime,
    pub input: Arc<InputRuntime>,
    pub window: Arc<WindowRuntime>,
    pub sys_services: Arc<SysServicesRuntime>,
    pub vmem: Arc<GuestVmemManager>,
    pub async_io: Arc<AsyncIoManager>,
    pub veh: Arc<VehManager>,
    pub winsock: Arc<WinsockSandbox>,
    pub dynamic_loader: Arc<DynamicModuleRegistry>,
    d3d12_com: Option<Arc<D3D12ComBridge>>,
    audio_input_com: Option<Arc<AudioInputComBridge>>,
}

impl HleRuntimeContext {
    /// Constructs a new isolated `HleRuntimeContext` with validated adaptive VRAM parameters.
    pub fn new(config: HleRuntimeConfig) -> Result<Self, AlError> {
        let vram_ctrl = AdaptiveVramController::new(config.adaptive_budget)?;
        let next_handle_id = Arc::new(AtomicU64::new(1));
        let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_handle_id)));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle_id)));
        let async_pool = Arc::new(AsyncWorkerPool::new(4));
        let input = Arc::new(InputRuntime::new());
        let window = Arc::new(WindowRuntime::new());
        let sys_services = Arc::new(SysServicesRuntime::new(
            Arc::clone(&next_handle_id),
            Arc::clone(&threading),
        ));
        let vmem = Arc::new(GuestVmemManager::new());
        let async_io = Arc::new(AsyncIoManager::new(
            Arc::clone(&next_handle_id),
            Arc::clone(&threading),
        ));
        let veh = Arc::new(VehManager::new(Arc::clone(&next_handle_id)));
        let winsock = Arc::new(WinsockSandbox::new());
        let dynamic_loader = Arc::new(DynamicModuleRegistry::new());
        Ok(Self {
            config,
            vram_ctrl,
            next_va: XMEM_VA_BASE,
            allocations: BTreeMap::new(),
            allocated_bytes: 0,
            next_handle_id,
            task_queues: BTreeMap::new(),
            async_blocks: Arc::new(Mutex::new(BTreeMap::new())),
            dxgi_factories: BTreeMap::new(),
            d3d12_devices: BTreeMap::new(),
            d3d12_queues: BTreeMap::new(),
            dstorage_factories: BTreeMap::new(),
            dstorage_queues: BTreeMap::new(),
            vfs,
            threading,
            async_pool,
            bvh_builder: BvhBuilderRuntime::new(),
            xg_layout: XgLayoutRuntime::new(),
            fidelityfx: FfxRuntime::new(),
            audio_apu: AudioApuRuntime::new(),
            video_bridge: VideoBridgeRuntime::new(),
            input,
            window,
            sys_services,
            vmem,
            async_io,
            veh,
            winsock,
            dynamic_loader,
            d3d12_com: None,
            audio_input_com: None,
        })
    }

    /// Attaches a [`D3D12ComBridge`] to this HLE runtime context.
    pub fn attach_d3d12_com_bridge(&mut self, bridge: Arc<D3D12ComBridge>) {
        self.d3d12_com = Some(bridge);
    }

    /// Returns the attached [`D3D12ComBridge`] if initialized.
    #[must_use]
    pub fn d3d12_com_bridge(&self) -> Option<Arc<D3D12ComBridge>> {
        self.d3d12_com.as_ref().map(Arc::clone)
    }

    /// Attaches an [`AudioInputComBridge`] to this HLE runtime context.
    pub fn attach_audio_input_com_bridge(&mut self, bridge: Arc<AudioInputComBridge>) {
        self.audio_input_com = Some(bridge);
    }

    /// Returns the attached [`AudioInputComBridge`] if initialized.
    #[must_use]
    pub fn audio_input_com_bridge(&self) -> Option<Arc<AudioInputComBridge>> {
        self.audio_input_com.as_ref().map(Arc::clone)
    }

    fn alloc_id(&mut self) -> u64 {
        self.next_handle_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Returns a cloned `Arc` to the sandboxed `VfsRouter`.
    #[must_use]
    pub fn vfs_handle(&self) -> Arc<VfsRouter> {
        Arc::clone(&self.vfs)
    }

    /// Returns a cloned `Arc` to the `ThreadingRuntime`.
    #[must_use]
    pub fn threading_handle(&self) -> Arc<ThreadingRuntime> {
        Arc::clone(&self.threading)
    }

    /// Returns a cloned `Arc` to the `W^X`-enforcing `GuestVmemManager`.
    #[must_use]
    pub fn vmem_handle(&self) -> Arc<GuestVmemManager> {
        Arc::clone(&self.vmem)
    }

    /// Returns a cloned `Arc` to the thread-pooled [`AsyncIoManager`].
    #[must_use]
    pub fn async_io_handle(&self) -> Arc<AsyncIoManager> {
        Arc::clone(&self.async_io)
    }

    /// Returns a cloned `Arc` to the thread-safe guest [`VehManager`].
    #[must_use]
    pub fn veh_handle(&self) -> Arc<VehManager> {
        Arc::clone(&self.veh)
    }

    /// Returns a cloned `Arc` to the offline-jailed [`WinsockSandbox`].
    #[must_use]
    pub fn winsock_handle(&self) -> Arc<WinsockSandbox> {
        Arc::clone(&self.winsock)
    }

    /// Returns a cloned `Arc` to the background `AsyncWorkerPool`.
    #[must_use]
    pub fn async_pool_handle(&self) -> Arc<AsyncWorkerPool> {
        Arc::clone(&self.async_pool)
    }

    /// Returns a cloned `Arc` to the `InputRuntime`.
    #[must_use]
    pub fn input_handle(&self) -> Arc<InputRuntime> {
        Arc::clone(&self.input)
    }

    /// Returns a cloned `Arc` to the `WindowRuntime`.
    #[must_use]
    pub fn window_handle(&self) -> Arc<WindowRuntime> {
        Arc::clone(&self.window)
    }

    /// Returns a cloned `Arc` to the `SysServicesRuntime`.
    #[must_use]
    pub fn sys_services_handle(&self) -> Arc<SysServicesRuntime> {
        Arc::clone(&self.sys_services)
    }

    /// Returns a cloned `Arc` to the [`DynamicModuleRegistry`].
    #[must_use]
    pub fn dynamic_loader_handle(&self) -> Arc<DynamicModuleRegistry> {
        Arc::clone(&self.dynamic_loader)
    }

    // ---- XMem Shims ----

    /// Allocates aligned guest title memory and records `HostMappedDynamic` + HLE telemetry.
    pub fn xmem_alloc(
        &mut self,
        size: u64,
        alignment: u64,
        tag: u64,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        let start = Instant::now();
        if size == 0 {
            recorder.record_runtime_error(false, "hle::xmem_alloc", "zero-byte XMemAlloc");
            return Err(AlError::invalid_input(
                "hle::xmem_alloc",
                "allocation size must be > 0",
            ));
        }
        if alignment > MAX_XMEM_ALIGNMENT {
            recorder.record_runtime_error(
                false,
                "hle::xmem_alloc",
                "XMemAlloc alignment exceeds limit",
            );
            return Err(AlError::invalid_input(
                "hle::xmem_alloc",
                format!("alignment {alignment} exceeds {MAX_XMEM_ALIGNMENT} byte limit"),
            ));
        }
        if self.allocations.len() >= MAX_XMEM_ALLOCATIONS {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::xmem_alloc",
                format!("XMemAlloc table limit ({MAX_XMEM_ALLOCATIONS}) reached"),
            ));
        }
        let align = alignment
            .max(4096)
            .checked_next_power_of_two()
            .ok_or_else(|| {
                AlError::invalid_input("hle::xmem_alloc", "alignment power-of-two overflow")
            })?;
        let addr = self.next_va.checked_add(align - 1).ok_or_else(|| {
            AlError::new(ErrorKind::BudgetExhausted, "hle::xmem_alloc", "VA overflow")
        })? & !(align - 1);
        let span = size.max(4096);
        let next_va = addr.checked_add(span).ok_or_else(|| {
            AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::xmem_alloc",
                "VA span overflow",
            )
        })?;
        if next_va > MAX_XMEM_VA {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::xmem_alloc",
                "XMemAlloc VA space exhausted",
            ));
        }
        self.next_va = next_va;
        self.allocated_bytes = self.allocated_bytes.saturating_add(size);
        self.allocations.insert(
            addr,
            XMemAllocation {
                addr,
                size,
                alignment: align,
                tag,
            },
        );

        recorder.record_memory_alloc(TelemetryMemoryClass::HostMappedDynamic, size);
        recorder.record_hle_call("xgameruntime.dll", "XMemAlloc", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("addr".to_owned(), TelemetryValue::U64(addr));
        fields.insert("size_bytes".to_owned(), TelemetryValue::U64(size));
        fields.insert("alignment".to_owned(), TelemetryValue::U64(align));
        fields.insert("tag".to_owned(), TelemetryValue::U64(tag));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xmem_alloc",
            Some(start.elapsed().as_micros() as u64),
            format!("XMemAlloc(size={size}, align={align}) -> 0x{addr:012x}"),
            fields,
        );
        Ok(addr)
    }

    /// Frees a prior `XMemAlloc` reservation.
    pub fn xmem_free(&mut self, addr: u64, recorder: &FlightRecorder) -> Result<u64, AlError> {
        let start = Instant::now();
        let Some(entry) = self.allocations.remove(&addr) else {
            recorder.record_runtime_error(
                false,
                "hle::xmem_free",
                &format!("unknown address 0x{addr:012x}"),
            );
            return Err(AlError::invalid_input(
                "hle::xmem_free",
                format!("unknown XMem allocation 0x{addr:012x}"),
            ));
        };
        self.allocated_bytes = self.allocated_bytes.saturating_sub(entry.size);
        let span = entry.size.max(4096);
        if self.allocations.is_empty() {
            self.next_va = XMEM_VA_BASE;
        } else if addr.saturating_add(span) == self.next_va {
            self.next_va = addr;
        }
        recorder.record_memory_free(TelemetryMemoryClass::HostMappedDynamic, entry.size);
        recorder.record_hle_call("xgameruntime.dll", "XMemFree", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("addr".to_owned(), TelemetryValue::U64(addr));
        fields.insert("freed_bytes".to_owned(), TelemetryValue::U64(entry.size));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xmem_free",
            Some(start.elapsed().as_micros() as u64),
            format!("XMemFree(0x{addr:012x}, {} B)", entry.size),
            fields,
        );
        Ok(entry.size)
    }

    /// Reports live title memory budget/headroom from live `GraphicsDevice::query_memory_budget`
    /// driven through `AdaptiveVramController` (zero static capacity cliffs).
    pub fn xmem_query_title_memory(
        &mut self,
        rhi_device: Option<&dyn GraphicsDevice>,
        recorder: &FlightRecorder,
    ) -> Result<XMemTitleMemoryStatus, AlError> {
        let start = Instant::now();
        let budget_snap = match rhi_device {
            Some(dev) => dev.query_memory_budget()?,
            None => MemoryBudgetSnapshot {
                used_bytes: 0,
                budget_bytes: self.config.fallback_host_budget_bytes,
                external_process_bytes: 0,
                timestamp_ns: self
                    .sys_services
                    .query_performance_counter(recorder)
                    .saturating_mul(100),
            },
        };
        let total_used = budget_snap.used_bytes.saturating_add(self.allocated_bytes);
        let combined_snap = MemoryBudgetSnapshot {
            used_bytes: total_used,
            budget_bytes: budget_snap.budget_bytes,
            external_process_bytes: budget_snap.external_process_bytes,
            timestamp_ns: budget_snap.timestamp_ns,
        };
        let actuators = self.vram_ctrl.update(&combined_snap)?;
        let effective_budget = ((combined_snap.budget_bytes as f64)
            * f64::from(actuators.reported_budget_clamp_ratio))
            as u64;
        let available_bytes = effective_budget.saturating_sub(total_used);

        recorder.record_vram_budget_sample(
            combined_snap.budget_bytes,
            total_used,
            f64::from(actuators.throttle_factor),
            f64::from(actuators.reported_budget_clamp_ratio),
        );
        recorder.record_hle_call(
            "xgameruntime.dll",
            "XMemQueryTitleMemory",
            HleCallDisposition::Handled,
        );

        let mut fields = BTreeMap::new();
        fields.insert(
            "budget_bytes".to_owned(),
            TelemetryValue::U64(effective_budget),
        );
        fields.insert(
            "available_bytes".to_owned(),
            TelemetryValue::U64(available_bytes),
        );
        fields.insert(
            "allocated_title_bytes".to_owned(),
            TelemetryValue::U64(self.allocated_bytes),
        );
        fields.insert(
            "clamp_ratio".to_owned(),
            TelemetryValue::F64(f64::from(actuators.reported_budget_clamp_ratio)),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xmem_query_title_memory",
            Some(start.elapsed().as_micros() as u64),
            format!(
                "XMemQueryTitleMemory -> available={} B / budget={} B (clamp={:.3})",
                available_bytes, effective_budget, actuators.reported_budget_clamp_ratio
            ),
            fields,
        );

        Ok(XMemTitleMemoryStatus {
            total_budget_bytes: effective_budget,
            available_bytes,
            allocated_title_bytes: self.allocated_bytes,
            external_used_bytes: budget_snap.external_process_bytes,
            budget_clamp_ratio: actuators.reported_budget_clamp_ratio,
        })
    }

    // ---- XSystem Shims ----

    /// Returns the configured logical `XSystemDeviceType`.
    pub fn xsystem_get_device_type(&self, recorder: &FlightRecorder) -> XSystemDeviceType {
        recorder.record_hle_call(
            "xgameruntime.dll",
            "XSystemGetDeviceType",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert(
            "device_type".to_owned(),
            TelemetryValue::Str(self.config.device_type.as_str().to_owned()),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xsystem_get_device_type",
            None,
            format!(
                "XSystemGetDeviceType -> {}",
                self.config.device_type.as_str()
            ),
            fields,
        );
        self.config.device_type
    }

    /// Returns runtime OS/device capability summary.
    pub fn xsystem_get_runtime_info(&self, recorder: &FlightRecorder) -> XSystemRuntimeInfo {
        recorder.record_hle_call(
            "xgameruntime.dll",
            "XSystemGetRuntimeInfo",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert(
            "device_type".to_owned(),
            TelemetryValue::Str(self.config.device_type.as_str().to_owned()),
        );
        fields.insert(
            "avx2".to_owned(),
            TelemetryValue::Bool(self.config.host_cpu.avx2),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xsystem_get_runtime_info",
            None,
            format!(
                "XSystemGetRuntimeInfo -> {} (avx2={})",
                self.config.device_type.as_str(),
                self.config.host_cpu.avx2
            ),
            fields,
        );
        XSystemRuntimeInfo {
            os_version_major: 10,
            os_version_minor: 0,
            os_build: 25398,
            os_revision: 1,
            device_type: self.config.device_type,
            host_cpu: self.config.host_cpu,
        }
    }

    // ---- XAsync & XTaskQueue State Machine ----

    fn reclaim_consumed_async_blocks_locked(
        blocks: &mut BTreeMap<XAsyncBlockId, SharedAsyncBlock>,
    ) {
        blocks.retain(|_, block| {
            let g = block
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            !g.consumed
        });
    }

    /// Creates a stateful `XTaskQueue` handle (capped at `MAX_TASK_QUEUES`).
    pub fn xtask_queue_create(&mut self, recorder: &FlightRecorder) -> XTaskQueueHandle {
        if self.task_queues.len() >= MAX_TASK_QUEUES {
            if let Some(evict_key) = self
                .task_queues
                .iter()
                .find(|(_, q)| q.pending.is_empty())
                .map(|(k, _)| *k)
            {
                self.task_queues.remove(&evict_key);
            } else {
                recorder.record_hle_call(
                    "xgameruntime.dll",
                    "XTaskQueueCreate",
                    HleCallDisposition::Handled,
                );
                return XTaskQueueHandle(0);
            }
        }
        let handle = XTaskQueueHandle(self.alloc_id());
        self.task_queues.insert(handle, XTaskQueueState::default());
        recorder.record_hle_call(
            "xgameruntime.dll",
            "XTaskQueueCreate",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert("queue_handle".to_owned(), TelemetryValue::U64(handle.0));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xtask_queue_create",
            None,
            format!("XTaskQueueCreate -> handle={}", handle.0),
            fields,
        );
        handle
    }

    /// Begins an async operation scheduled on `queue` that completes upon dispatch.
    pub fn xasync_begin(
        &mut self,
        queue: XTaskQueueHandle,
        label: impl Into<String>,
        completion_payload: Vec<u8>,
        recorder: &FlightRecorder,
    ) -> Result<XAsyncBlockId, AlError> {
        let label = label.into();
        if completion_payload.len() > MAX_XASYNC_PAYLOAD_BYTES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::xasync_begin",
                format!(
                    "XAsyncBegin payload {} exceeds {MAX_XASYNC_PAYLOAD_BYTES} byte limit",
                    completion_payload.len()
                ),
            ));
        }
        let Some(q_ref) = self.task_queues.get(&queue) else {
            return Err(AlError::invalid_input(
                "hle::xasync_begin",
                format!("invalid XTaskQueueHandle {}", queue.0),
            ));
        };
        if q_ref.pending.len() >= MAX_PENDING_TASKS_PER_QUEUE {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::xasync_begin",
                format!("XTaskQueue pending limit ({MAX_PENDING_TASKS_PER_QUEUE}) reached"),
            ));
        }
        let id = XAsyncBlockId(self.alloc_id());
        let block = Arc::new((
            Mutex::new(XAsyncBlockState {
                status: XAsyncStatus::Pending,
                result_payload: Vec::new(),
                consumed: false,
            }),
            Condvar::new(),
        ));
        {
            let mut blocks = self
                .async_blocks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if blocks.len() >= MAX_ASYNC_BLOCKS {
                Self::reclaim_consumed_async_blocks_locked(&mut blocks);
            }
            if blocks.len() >= MAX_ASYNC_BLOCKS {
                return Err(AlError::new(
                    ErrorKind::BudgetExhausted,
                    "hle::xasync_begin",
                    format!("XAsyncBlock table limit ({MAX_ASYNC_BLOCKS}) reached"),
                ));
            }
            blocks.insert(id, block);
        }
        if let Some(q) = self.task_queues.get_mut(&queue) {
            q.pending.push_back(XTaskWorkItem {
                async_id: Some(id),
                hresult: 0,
                payload: completion_payload,
                label: label.clone(),
            });
        }
        recorder.record_hle_call(
            "xgameruntime.dll",
            "XAsyncBegin",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert("async_id".to_owned(), TelemetryValue::U64(id.0));
        fields.insert("queue_handle".to_owned(), TelemetryValue::U64(queue.0));
        fields.insert("label".to_owned(), TelemetryValue::Str(label.clone()));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xasync_begin",
            None,
            format!(
                "XAsyncBegin(queue={}, label={label}) -> id={}",
                queue.0, id.0
            ),
            fields,
        );
        Ok(id)
    }

    /// Begins a real concurrent background VFS file read (`XAsyncBegin` + `AsyncWorkerPool`).
    /// Returns immediately with a `Pending` `XAsyncBlockId` while a worker thread reads the file.
    pub fn xasync_begin_file_read(
        &mut self,
        queue: XTaskQueueHandle,
        handle: VfsHandle,
        offset: u64,
        len: usize,
        recorder: &FlightRecorder,
    ) -> Result<XAsyncBlockId, AlError> {
        if !self.task_queues.contains_key(&queue) {
            return Err(AlError::invalid_input(
                "hle::xasync_begin_file_read",
                format!("invalid XTaskQueueHandle {}", queue.0),
            ));
        }
        if len > MAX_XASYNC_PAYLOAD_BYTES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::xasync_begin_file_read",
                format!("XAsyncBegin file read length {len} exceeds {MAX_XASYNC_PAYLOAD_BYTES} byte limit"),
            ));
        }
        let id = XAsyncBlockId(self.alloc_id());
        let block = Arc::new((
            Mutex::new(XAsyncBlockState {
                status: XAsyncStatus::Pending,
                result_payload: Vec::new(),
                consumed: false,
            }),
            Condvar::new(),
        ));
        {
            let mut blocks = self
                .async_blocks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if blocks.len() >= MAX_ASYNC_BLOCKS {
                Self::reclaim_consumed_async_blocks_locked(&mut blocks);
            }
            if blocks.len() >= MAX_ASYNC_BLOCKS {
                return Err(AlError::new(
                    ErrorKind::BudgetExhausted,
                    "hle::xasync_begin_file_read",
                    format!("XAsyncBlock table limit ({MAX_ASYNC_BLOCKS}) reached"),
                ));
            }
            blocks.insert(id, Arc::clone(&block));
        }

        let vfs_ref = Arc::clone(&self.vfs);
        let rec_ref = recorder.clone();
        self.async_pool.submit(Box::new(move || {
            let res = vfs_ref.read_file_at(handle, offset, len, &rec_ref);
            let (lock, cv) = &*block;
            {
                let mut g = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match res {
                    Ok(bytes) => {
                        g.result_payload = bytes;
                        g.status = XAsyncStatus::Completed(0);
                    }
                    Err(_) => {
                        g.result_payload.clear();
                        g.status = XAsyncStatus::Completed(-1);
                    }
                }
            }
            cv.notify_all();
        }));

        recorder.record_hle_call(
            "xgameruntime.dll",
            "XAsyncBegin",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert("async_id".to_owned(), TelemetryValue::U64(id.0));
        fields.insert("vfs_handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert("offset".to_owned(), TelemetryValue::U64(offset));
        fields.insert("len".to_owned(), TelemetryValue::U64(len as u64));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xasync_file_read_submitted",
            None,
            format!(
                "XAsyncBegin(file_read handle={}, off={offset}, len={len}) -> id={}",
                handle.0, id.0
            ),
            fields,
        );
        Ok(id)
    }

    /// Submits a callback directly to the concurrent `AsyncWorkerPool` (`XTaskQueueSubmitCallback`).
    pub fn xtask_queue_submit_callback(
        &mut self,
        queue: XTaskQueueHandle,
        label: impl Into<String>,
        callback: Box<dyn FnOnce() -> Vec<u8> + Send>,
        recorder: &FlightRecorder,
    ) -> Result<XAsyncBlockId, AlError> {
        let label = label.into();
        if !self.task_queues.contains_key(&queue) {
            return Err(AlError::invalid_input(
                "hle::xtask_queue_submit_callback",
                format!("invalid XTaskQueueHandle {}", queue.0),
            ));
        }
        let id = XAsyncBlockId(self.alloc_id());
        let block = Arc::new((
            Mutex::new(XAsyncBlockState {
                status: XAsyncStatus::Pending,
                result_payload: Vec::new(),
                consumed: false,
            }),
            Condvar::new(),
        ));
        {
            let mut blocks = self
                .async_blocks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if blocks.len() >= MAX_ASYNC_BLOCKS {
                Self::reclaim_consumed_async_blocks_locked(&mut blocks);
            }
            if blocks.len() >= MAX_ASYNC_BLOCKS {
                return Err(AlError::new(
                    ErrorKind::BudgetExhausted,
                    "hle::xtask_queue_submit_callback",
                    format!("XAsyncBlock table limit ({MAX_ASYNC_BLOCKS}) reached"),
                ));
            }
            blocks.insert(id, Arc::clone(&block));
        }

        self.async_pool.submit(Box::new(move || {
            struct CallbackCompletionGuard {
                block: SharedAsyncBlock,
                completed: bool,
            }
            impl Drop for CallbackCompletionGuard {
                fn drop(&mut self) {
                    if !self.completed {
                        let (lock, cv) = &*self.block;
                        let mut g = lock
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g.result_payload.clear();
                        // E_FAIL (0x80004005)
                        g.status = XAsyncStatus::Completed(0x8000_4005u32 as i32);
                        drop(g);
                        cv.notify_all();
                    }
                }
            }
            let mut guard = CallbackCompletionGuard {
                block,
                completed: false,
            };
            let payload = callback();
            let (lock, cv) = &*guard.block;
            {
                let mut g = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if payload.len() > MAX_XASYNC_PAYLOAD_BYTES {
                    g.result_payload.clear();
                    // E_OUTOFMEMORY (0x8007000E)
                    g.status = XAsyncStatus::Completed(0x8007_000Eu32 as i32);
                } else {
                    g.result_payload = payload;
                    g.status = XAsyncStatus::Completed(0);
                }
            }
            guard.completed = true;
            cv.notify_all();
        }));

        recorder.record_hle_call(
            "xgameruntime.dll",
            "XTaskQueueSubmitCallback",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert("async_id".to_owned(), TelemetryValue::U64(id.0));
        fields.insert("queue_handle".to_owned(), TelemetryValue::U64(queue.0));
        fields.insert("label".to_owned(), TelemetryValue::Str(label.clone()));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xtask_queue_submit_callback",
            None,
            format!(
                "XTaskQueueSubmitCallback(queue={}, label={label}) -> id={}",
                queue.0, id.0
            ),
            fields,
        );
        Ok(id)
    }

    /// Dispatches up to `max_items` pending work items in `queue`, transitioning attached
    /// `XAsyncBlock` state machines from `Pending` to `Completed(0)`.
    pub fn xtask_queue_dispatch(
        &mut self,
        queue: XTaskQueueHandle,
        max_items: usize,
        recorder: &FlightRecorder,
    ) -> Result<usize, AlError> {
        let start = Instant::now();
        let Some(q) = self.task_queues.get_mut(&queue) else {
            return Err(AlError::invalid_input(
                "hle::xtask_queue_dispatch",
                format!("invalid XTaskQueueHandle {}", queue.0),
            ));
        };
        let mut processed = 0usize;
        while processed < max_items {
            let Some(item) = q.pending.pop_front() else {
                break;
            };
            if let Some(async_id) = item.async_id {
                let block_opt = self
                    .async_blocks
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&async_id)
                    .cloned();
                if let Some(block) = block_opt {
                    let (lock, cv) = &*block;
                    {
                        let mut g = lock
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g.status = XAsyncStatus::Completed(item.hresult);
                        g.result_payload = item.payload;
                    }
                    cv.notify_all();
                }
            }
            q.dispatched_count = q.dispatched_count.saturating_add(1);
            processed += 1;
        }
        recorder.record_hle_call(
            "xgameruntime.dll",
            "XTaskQueueDispatch",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert("queue_handle".to_owned(), TelemetryValue::U64(queue.0));
        fields.insert(
            "dispatched".to_owned(),
            TelemetryValue::U64(processed as u64),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.xtask_queue_dispatch",
            Some(start.elapsed().as_micros() as u64),
            format!("XTaskQueueDispatch(queue={}) -> {processed} items", queue.0),
            fields,
        );
        Ok(processed)
    }

    fn lookup_async_block(&self, id: XAsyncBlockId) -> Result<SharedAsyncBlock, AlError> {
        self.async_blocks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&id)
            .cloned()
            .ok_or_else(|| {
                AlError::invalid_input("hle::xasync", format!("unknown XAsyncBlockId {}", id.0))
            })
    }

    /// Queries current status of an `XAsyncBlock`.
    pub fn xasync_get_status(
        &self,
        id: XAsyncBlockId,
        recorder: &FlightRecorder,
    ) -> Result<XAsyncStatus, AlError> {
        let block = self.lookup_async_block(id)?;
        let status = block
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .status;
        recorder.record_hle_call(
            "xgameruntime.dll",
            "XAsyncGetStatus",
            HleCallDisposition::Handled,
        );
        Ok(status)
    }

    /// Waits for an `XAsyncBlock` to leave `Pending` (supporting concurrent worker reads).
    pub fn xasync_wait(
        &self,
        id: XAsyncBlockId,
        timeout_ms: u32,
        recorder: &FlightRecorder,
    ) -> Result<XAsyncStatus, AlError> {
        let block = self.lookup_async_block(id)?;
        let (lock, cv) = &*block;
        let deadline = checked_deadline_ms(timeout_ms);
        let mut g = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while matches!(g.status, XAsyncStatus::Pending) {
            if timeout_ms == 0 {
                break;
            }
            match deadline {
                None => {
                    g = cv
                        .wait(g)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    let (ng, tr) = cv
                        .wait_timeout(g, rem)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    g = ng;
                    if tr.timed_out() {
                        break;
                    }
                }
            }
        }
        let status = g.status;
        recorder.record_hle_call(
            "xgameruntime.dll",
            "XAsyncGetStatus",
            HleCallDisposition::Handled,
        );
        Ok(status)
    }

    /// Retrieves completed result payload for an `XAsyncBlock`.
    pub fn xasync_get_result(
        &self,
        id: XAsyncBlockId,
        recorder: &FlightRecorder,
    ) -> Result<Vec<u8>, AlError> {
        let block = self.lookup_async_block(id)?;
        let mut g = block
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !matches!(g.status, XAsyncStatus::Completed(_)) {
            return Err(AlError::new(
                ErrorKind::InvalidInput,
                "hle::xasync_get_result",
                format!("XAsyncBlock {} has not completed", id.0),
            ));
        }
        g.consumed = true;
        recorder.record_hle_call(
            "xgameruntime.dll",
            "XAsyncGetResult",
            HleCallDisposition::Handled,
        );
        Ok(g.result_payload.clone())
    }

    // ---- DXGI / D3D12 Bootstrap Shims Bridged to `al-rhi::GraphicsDevice` ----

    /// Bridges `CreateDXGIFactory2` to `al-rhi`, validating baseline bindless support.
    pub fn dxgi_create_factory2(
        &mut self,
        rhi_device: &dyn GraphicsDevice,
        recorder: &FlightRecorder,
    ) -> Result<DxgiFactoryHandle, AlError> {
        let start = Instant::now();
        let caps = rhi_device.capabilities();
        if !caps.supports_baseline_bindless() {
            recorder.record_runtime_error(
                true,
                "hle::dxgi_create_factory2",
                "RHI device failed baseline bindless capability check",
            );
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "hle::dxgi_create_factory2",
                "RHI device does not satisfy AnotherLayer baseline bindless capabilities",
            ));
        }
        if self.dxgi_factories.len() >= MAX_DXGI_FACTORIES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::dxgi_create_factory2",
                format!("DXGI factory table limit ({MAX_DXGI_FACTORIES}) reached"),
            ));
        }
        let handle = DxgiFactoryHandle(self.alloc_id());
        self.dxgi_factories.insert(handle, caps.backend);
        recorder.record_hle_call(
            "dxgi.dll",
            "CreateDXGIFactory2",
            HleCallDisposition::Handled,
        );

        let mut fields = BTreeMap::new();
        fields.insert("factory_handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert(
            "device_name".to_owned(),
            TelemetryValue::Str(caps.device_name.clone()),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.dxgi_create_factory2",
            Some(start.elapsed().as_micros() as u64),
            format!(
                "CreateDXGIFactory2 -> handle={} ({})",
                handle.0, caps.device_name
            ),
            fields,
        );
        Ok(handle)
    }

    /// Bridges `D3D12CreateDevice` to `al_rhi::GraphicsDevice`, capturing live initial VRAM budget.
    pub fn d3d12_create_device(
        &mut self,
        rhi_device: &dyn GraphicsDevice,
        recorder: &FlightRecorder,
    ) -> Result<D3D12DeviceHandle, AlError> {
        let start = Instant::now();
        let caps = rhi_device.capabilities();
        if !caps.supports_baseline_bindless() {
            recorder.record_runtime_error(
                true,
                "hle::d3d12_create_device",
                "RHI device failed baseline bindless check",
            );
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "hle::d3d12_create_device",
                "RHI device missing baseline bindless support",
            ));
        }
        let snap = rhi_device.query_memory_budget()?;
        let act = self.vram_ctrl.update(&snap)?;
        recorder.record_vram_budget_sample(
            snap.budget_bytes,
            snap.used_bytes,
            f64::from(act.throttle_factor),
            f64::from(act.reported_budget_clamp_ratio),
        );

        if self.d3d12_devices.len() >= MAX_D3D12_DEVICES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::d3d12_create_device",
                format!("D3D12 device table limit ({MAX_D3D12_DEVICES}) reached"),
            ));
        }
        let handle = D3D12DeviceHandle(self.alloc_id());
        self.d3d12_devices.insert(handle, caps.backend);
        recorder.record_hle_call(
            "d3d12.dll",
            "D3D12CreateDevice",
            HleCallDisposition::Handled,
        );

        let mut fields = BTreeMap::new();
        fields.insert("device_handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert(
            "device_name".to_owned(),
            TelemetryValue::Str(caps.device_name.clone()),
        );
        fields.insert(
            "vram_budget_bytes".to_owned(),
            TelemetryValue::U64(snap.budget_bytes),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.d3d12_create_device",
            Some(start.elapsed().as_micros() as u64),
            format!(
                "D3D12CreateDevice -> handle={} via {} (budget={} MiB)",
                handle.0,
                caps.device_name,
                snap.budget_bytes / (1024 * 1024)
            ),
            fields,
        );
        Ok(handle)
    }

    /// Bridges `ID3D12Device::CreateCommandQueue` directly to `GraphicsDevice::create_command_queue`.
    pub fn d3d12_create_command_queue(
        &mut self,
        device_handle: D3D12DeviceHandle,
        kind: CommandQueueKind,
        priority: i32,
        label: impl Into<String>,
        rhi_device: &mut dyn GraphicsDevice,
        recorder: &FlightRecorder,
    ) -> Result<D3D12CommandQueueHandle, AlError> {
        let start = Instant::now();
        if !self.d3d12_devices.contains_key(&device_handle) {
            return Err(AlError::invalid_input(
                "hle::d3d12_create_command_queue",
                format!("unknown D3D12DeviceHandle {}", device_handle.0),
            ));
        }
        if self.d3d12_queues.len() >= MAX_D3D12_QUEUES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::d3d12_create_command_queue",
                format!("D3D12 command queue table limit ({MAX_D3D12_QUEUES}) reached"),
            ));
        }
        let label_str = label.into();
        let rhi_queue = rhi_device.create_command_queue(CommandQueueDesc {
            kind,
            priority,
            label: label_str.clone(),
        })?;
        let handle = D3D12CommandQueueHandle(self.alloc_id());
        self.d3d12_queues.insert(handle, rhi_queue);

        recorder.record_hle_call(
            "d3d12.dll",
            "D3D12CreateCommandQueue",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert(
            "device_handle".to_owned(),
            TelemetryValue::U64(device_handle.0),
        );
        fields.insert("queue_handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert("rhi_queue_id".to_owned(), TelemetryValue::U64(rhi_queue.0));
        fields.insert(
            "queue_kind".to_owned(),
            TelemetryValue::Str(kind.as_str().to_owned()),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.d3d12_create_command_queue",
            Some(start.elapsed().as_micros() as u64),
            format!(
                "D3D12CreateCommandQueue(kind={}, label={label_str}) -> hle={} rhi={}",
                kind.as_str(),
                handle.0,
                rhi_queue.0
            ),
            fields,
        );
        Ok(handle)
    }

    /// Bridges `ID3D12Device::CreateFence` to `GraphicsDevice::create_fence`.
    pub fn d3d12_create_fence(
        &mut self,
        device_handle: D3D12DeviceHandle,
        initial_value: u64,
        rhi_device: &mut dyn GraphicsDevice,
        recorder: &FlightRecorder,
    ) -> Result<FenceHandle, AlError> {
        if !self.d3d12_devices.contains_key(&device_handle) {
            return Err(AlError::invalid_input(
                "hle::d3d12_create_fence",
                format!("unknown D3D12DeviceHandle {}", device_handle.0),
            ));
        }
        let fence = rhi_device.create_fence(initial_value)?;
        recorder.record_hle_call("d3d12.dll", "D3D12CreateFence", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("fence_id".to_owned(), TelemetryValue::U64(fence.0));
        fields.insert(
            "initial_value".to_owned(),
            TelemetryValue::U64(initial_value),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.d3d12_create_fence",
            None,
            format!(
                "D3D12CreateFence(init={initial_value}) -> fence={}",
                fence.0
            ),
            fields,
        );
        Ok(fence)
    }

    /// Bridges `ID3D12CommandQueue::Signal` to `GraphicsDevice::signal_fence`.
    pub fn d3d12_signal_fence(
        &mut self,
        queue_handle: D3D12CommandQueueHandle,
        fence: FenceHandle,
        value: u64,
        rhi_device: &mut dyn GraphicsDevice,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        if !self.d3d12_queues.contains_key(&queue_handle) {
            return Err(AlError::invalid_input(
                "hle::d3d12_signal_fence",
                format!("unknown D3D12CommandQueueHandle {}", queue_handle.0),
            ));
        }
        rhi_device.signal_fence(fence, value)?;
        recorder.record_hle_call("d3d12.dll", "D3D12SignalFence", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert(
            "queue_handle".to_owned(),
            TelemetryValue::U64(queue_handle.0),
        );
        fields.insert("fence_id".to_owned(), TelemetryValue::U64(fence.0));
        fields.insert("value".to_owned(), TelemetryValue::U64(value));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.d3d12_signal_fence",
            None,
            format!(
                "D3D12SignalFence(queue={}, fence={}, value={value})",
                queue_handle.0, fence.0
            ),
            fields,
        );
        Ok(())
    }

    // ---- DirectStorage Minimal Queue-Creation & Status Shims ----

    /// Acquires the process-wide DirectStorage factory handle (`DStorageGetFactory`).
    pub fn dstorage_get_factory(&mut self, recorder: &FlightRecorder) -> DStorageFactoryHandle {
        let handle = if let Some(&existing) = self.dstorage_factories.keys().next() {
            existing
        } else {
            let created = DStorageFactoryHandle(self.alloc_id());
            self.dstorage_factories.insert(created, true);
            created
        };
        recorder.record_hle_call(
            "dstorage.dll",
            "DStorageGetFactory",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert("factory_handle".to_owned(), TelemetryValue::U64(handle.0));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.dstorage_get_factory",
            None,
            format!("DStorageGetFactory -> handle={}", handle.0),
            fields,
        );
        handle
    }

    /// Creates a DirectStorage queue (`IDStorageFactory::CreateQueue`), allocating a
    /// completion fence on `rhi_device` when provided.
    pub fn dstorage_create_queue(
        &mut self,
        factory: DStorageFactoryHandle,
        source_type: DStorageSourceType,
        capacity: u32,
        rhi_device: Option<&mut dyn GraphicsDevice>,
        recorder: &FlightRecorder,
    ) -> Result<DStorageQueueHandle, AlError> {
        let start = Instant::now();
        if !self.dstorage_factories.contains_key(&factory) {
            return Err(AlError::invalid_input(
                "hle::dstorage_create_queue",
                format!("unknown DStorageFactoryHandle {}", factory.0),
            ));
        }
        if capacity == 0 {
            return Err(AlError::invalid_input(
                "hle::dstorage_create_queue",
                "DirectStorage queue capacity must be > 0",
            ));
        }
        if self.dstorage_queues.len() >= MAX_DSTORAGE_QUEUES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::dstorage_create_queue",
                format!("DirectStorage queue table limit ({MAX_DSTORAGE_QUEUES}) reached"),
            ));
        }
        let completion_fence = match rhi_device {
            Some(dev) => Some(dev.create_fence(0)?),
            None => None,
        };
        let handle = DStorageQueueHandle(self.alloc_id());
        self.dstorage_queues.insert(
            handle,
            DStorageQueueStatus {
                handle,
                source_type,
                capacity,
                submitted_requests: 0,
                error_count: 0,
                completion_fence,
            },
        );
        recorder.record_hle_call(
            "dstorage.dll",
            "DStorageCreateQueue",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert("queue_handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert(
            "source_type".to_owned(),
            TelemetryValue::Str(source_type.as_str().to_owned()),
        );
        fields.insert(
            "capacity".to_owned(),
            TelemetryValue::U64(u64::from(capacity)),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.dstorage_create_queue",
            Some(start.elapsed().as_micros() as u64),
            format!(
                "DStorageCreateQueue(src={}, cap={capacity}) -> handle={}",
                source_type.as_str(),
                handle.0
            ),
            fields,
        );
        Ok(handle)
    }

    /// Queries status (`IDStorageQueue::RetrieveErrorRecord`) for a DirectStorage queue.
    pub fn dstorage_query_queue_status(
        &self,
        queue: DStorageQueueHandle,
        recorder: &FlightRecorder,
    ) -> Result<&DStorageQueueStatus, AlError> {
        let Some(status) = self.dstorage_queues.get(&queue) else {
            return Err(AlError::invalid_input(
                "hle::dstorage_query_queue_status",
                format!("unknown DStorageQueueHandle {}", queue.0),
            ));
        };
        recorder.record_hle_call(
            "dstorage.dll",
            "DStorageQueryStatus",
            HleCallDisposition::Handled,
        );
        Ok(status)
    }

    // ---- Core Win32 Boot, Threading & VFS Shims ----

    pub fn win32_tls_alloc(&self, recorder: &FlightRecorder) -> u32 {
        self.threading.tls_alloc(recorder)
    }

    pub fn win32_close_handle(&self, handle: u64, recorder: &FlightRecorder) -> bool {
        if self.vfs.close_handle(VfsHandle(handle), recorder) {
            self.async_io
                .on_vfs_handle_closed(VfsHandle(handle), recorder);
            return true;
        }
        if self
            .async_io
            .close_port(IoCompletionPortHandle(handle), recorder)
        {
            return true;
        }
        self.threading.close_handle(handle, recorder)
    }

    pub fn win32_query_performance_counter(&self, recorder: &FlightRecorder) -> u64 {
        self.sys_services.query_performance_counter(recorder)
    }

    pub fn win32_query_performance_frequency(&self, recorder: &FlightRecorder) -> u64 {
        self.sys_services.query_performance_frequency(recorder)
    }

    pub fn win32_get_tick_count64(&self, recorder: &FlightRecorder) -> u64 {
        self.sys_services.get_tick_count64(recorder)
    }

    #[must_use]
    pub const fn allocated_title_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    #[must_use]
    pub fn d3d12_queue_count(&self) -> usize {
        self.d3d12_queues.len()
    }

    #[must_use]
    pub fn dstorage_queue_count(&self) -> usize {
        self.dstorage_queues.len()
    }
}

/// Typed argument payload for `HleDispatchTable::dispatch`.
#[derive(Debug, Clone, PartialEq)]
pub enum HleCallArgs {
    None,
    Alloc {
        size: u64,
        alignment: u64,
        tag: u64,
    },
    Free {
        addr: u64,
    },
    TaskQueueDispatch {
        queue: XTaskQueueHandle,
        max_items: usize,
    },
    AsyncBegin {
        queue: XTaskQueueHandle,
        label: String,
        payload: Vec<u8>,
    },
    AsyncReadFile {
        queue: XTaskQueueHandle,
        handle: VfsHandle,
        offset: u64,
        len: usize,
    },
    TaskQueueSubmitCallback {
        queue: XTaskQueueHandle,
        label: String,
        payload: Vec<u8>,
    },
    AsyncQuery {
        async_id: XAsyncBlockId,
    },
    AsyncWait {
        async_id: XAsyncBlockId,
        timeout_ms: u32,
    },
    CreateFile {
        path: String,
    },
    ReadFile {
        handle: VfsHandle,
        max_bytes: usize,
    },
    FileHandle(VfsHandle),
    SetFilePointer {
        handle: VfsHandle,
        distance: i64,
        origin: SeekOrigin,
    },
    Handle(u64),
    TlsSlot(u32),
    TlsSet {
        slot: u32,
        value: u64,
    },
    FlsSlot(u32),
    FlsSet {
        slot: u32,
        value: u64,
    },
    CreateWaitableTimer {
        flags: u32,
    },
    SetWaitableTimer {
        handle: u64,
        due_time_100ns: i64,
        period_ms: i32,
    },
    SrwLock(u64),
    ConditionVariable(u64),
    SleepConditionVariableSrw {
        cv_addr: u64,
        lock_addr: u64,
        timeout_ms: u32,
        flags: u32,
    },
    InitOnce {
        init_once_addr: u64,
        flags: u32,
        context: u64,
    },
    SetThreadDescription {
        thread_handle: u64,
        description: String,
    },
    DebugString {
        message: String,
    },
    WaitOnAddress {
        addr: u64,
        compare_bytes: Vec<u8>,
        timeout_ms: u32,
    },
    Address(u64),
    CreateEvent {
        manual_reset: bool,
        initial_state: bool,
    },
    WaitSingle {
        handle: u64,
        timeout_ms: u32,
    },
    WaitMultiple {
        handles: Vec<u64>,
        wait_all: bool,
        timeout_ms: u32,
    },
    D3D12CreateQueue {
        device: D3D12DeviceHandle,
        kind: CommandQueueKind,
        priority: i32,
        label: String,
    },
    D3D12CreateFence {
        device: D3D12DeviceHandle,
        initial_value: u64,
    },
    D3D12SignalFence {
        queue: D3D12CommandQueueHandle,
        fence: FenceHandle,
        value: u64,
    },
    DStorageCreateQueue {
        factory: DStorageFactoryHandle,
        source_type: DStorageSourceType,
        capacity: u32,
    },
    DStorageQueryQueue {
        queue: DStorageQueueHandle,
    },
    BvhCreate {
        initial_64bit_morton: bool,
    },
    BvhPrebuild {
        handle: BvhBuilderHandle,
        inputs: BvhPrebuildInputs,
    },
    BvhBuildBatched {
        handle: BvhBuilderHandle,
        batches: Vec<BvhBatchedBuildDesc>,
    },
    BvhCopy {
        handle: BvhBuilderHandle,
        dst_gpu_va: u64,
        src_gpu_va: u64,
        mode: BvhCopyMode,
    },
    XgTexture(XgTextureDesc),
    FfxCreate(FfxCreateContextDesc),
    FfxQuery {
        context: Option<FfxContextHandle>,
        request: FfxQueryRequest,
    },
    FfxDispatch {
        context: FfxContextHandle,
        desc: FfxDispatchDesc,
    },
    FfxDestroy(FfxContextHandle),
    ApuCreateHeap {
        initial_size: u32,
        maximum_size: u32,
    },
    ApuAlloc {
        size: u32,
        alignment: u32,
        flags: u32,
    },
    ApuFree {
        virtual_addr: u64,
    },
    XApuEnqueue {
        handle: XApuConnectionHandle,
        command: XApuCommand,
    },
    XDspConnect {
        max_streams: u32,
    },
    BinkOpen(BinkOpenOptions),
    BinkHandle(BinkHandle),
    XInputSlot {
        user_index: u32,
        flags: u32,
    },
    XInputSetState {
        user_index: u32,
        left_motor: u32,
        right_motor: u32,
    },
    CreateWindowEx(CreateWindowDesc),
    ShowWindow {
        hwnd: u64,
        cmd_show: i32,
    },
    PeekMessage {
        hwnd: u64,
        msg_filter_min: u32,
        msg_filter_max: u32,
        remove_flags: u32,
    },
    ResizeWindow {
        hwnd: u64,
        width: u32,
        height: u32,
    },
    CreateSemaphore {
        initial_count: i32,
        maximum_count: i32,
    },
    ReleaseSemaphore {
        handle: u64,
        release_count: i32,
    },
    StorageInitProvider {
        user_id: u64,
        scid: String,
    },
    StorageCreateContainer {
        provider: StorageProviderHandle,
        name: String,
    },
    StorageWriteBlob {
        container: StorageContainerHandle,
        blob_name: String,
        data: Vec<u8>,
    },
    StorageReadBlob {
        container: StorageContainerHandle,
        blob_name: String,
    },
    StorageContainerHandle(StorageContainerHandle),
    StorageProviderHandle(StorageProviderHandle),
    VirtualAlloc {
        addr: u64,
        size: u64,
        alloc_type: u32,
        protect: u32,
    },
    VirtualProtect {
        addr: u64,
        size: u64,
        new_protect: u32,
    },
    VirtualFree {
        addr: u64,
        size: u64,
        free_type: u32,
    },
    VirtualQuery {
        addr: u64,
    },
    HeapCreate {
        options: u32,
        initial_size: u64,
        maximum_size: u64,
    },
    HeapAlloc {
        heap: u64,
        flags: u32,
        bytes: u64,
    },
    HeapReAlloc {
        heap: u64,
        flags: u32,
        ptr: u64,
        bytes: u64,
    },
    HeapFree {
        heap: u64,
        flags: u32,
        ptr: u64,
    },
    HeapDestroy {
        heap: u64,
    },
    CreateIoCompletionPort {
        file_handle: Option<VfsHandle>,
        existing_port: Option<IoCompletionPortHandle>,
        completion_key: u64,
        concurrent_threads: u32,
    },
    GetQueuedCompletionStatus {
        port: IoCompletionPortHandle,
        timeout_ms: u32,
    },
    GetQueuedCompletionStatusEx {
        port: IoCompletionPortHandle,
        max_entries: usize,
        timeout_ms: u32,
    },
    PostQueuedCompletionStatus {
        port: IoCompletionPortHandle,
        bytes_transferred: u32,
        completion_key: u64,
        overlapped_ptr: u64,
    },
    ReadFileOverlapped {
        handle: VfsHandle,
        offset: u64,
        max_bytes: usize,
        overlapped_ptr: u64,
        event_handle: Option<u64>,
    },
    CancelIoEx {
        handle: VfsHandle,
        overlapped_ptr: Option<u64>,
    },
    GetOverlappedResult {
        request_id: OverlappedRequestId,
        wait: bool,
        timeout_ms: u32,
    },
    AddVectoredExceptionHandler {
        first: u32,
        handler_addr: u64,
        default_disposition: i32,
    },
    RemoveVectoredExceptionHandler {
        handle: u64,
    },
    RaiseException {
        code: u32,
        flags: u32,
        args: Vec<u64>,
    },
    WsaStartup {
        requested_version: u16,
    },
    WsaSetLastError {
        error: i32,
    },
    SocketCreate {
        af: i32,
        sock_type: i32,
        protocol: i32,
    },
    SocketAddr {
        sock: u64,
        addr: SandboxSockAddr,
    },
    GetAddrInfo {
        node: Option<String>,
        service: Option<String>,
        af_hint: i32,
        sock_type_hint: i32,
    },
    ModuleName {
        name: Option<String>,
    },
    GetProcAddress {
        hmodule: u64,
        name: Option<String>,
        ordinal: Option<u16>,
    },
    ModuleHandle(Option<u64>),
    FlushInstructionCache {
        process: u64,
        base_addr: u64,
        size: usize,
    },
    ProcessorTopologyRelation(LogicalProcessorRelation),
    EnvVarName {
        name: String,
    },
    PathQuery {
        path: String,
    },
    FindHandle(VfsFindHandle),
    RandomBytesLen(usize),
    LookupFunctionEntry {
        control_pc: u64,
    },
    SetError(u32),
}

/// Typed return value emitted by `HleDispatchTable::dispatch`.
#[derive(Debug, Clone, PartialEq)]
pub enum HleCallValue {
    Unit,
    Bool(bool),
    U64(u64),
    U32(u32),
    DeviceType(XSystemDeviceType),
    RuntimeInfo(XSystemRuntimeInfo),
    TitleMemory(XMemTitleMemoryStatus),
    TaskQueue(XTaskQueueHandle),
    AsyncId(XAsyncBlockId),
    AsyncStatus(XAsyncStatus),
    VfsHandle(VfsHandle),
    Bytes(Vec<u8>),
    DxgiFactory(DxgiFactoryHandle),
    D3D12Device(D3D12DeviceHandle),
    D3D12Queue(D3D12CommandQueueHandle),
    Fence(FenceHandle),
    DStorageFactory(DStorageFactoryHandle),
    DStorageQueue(DStorageQueueHandle),
    DStorageStatus(DStorageQueueStatus),
    BvhBuilder(BvhBuilderHandle),
    BvhPrebuild(BvhPrebuildInfo),
    OptionalFence(Option<FenceHandle>),
    XgSwizzle(XgSwizzleMode),
    XgLayout(XgComputerHandle, XgTextureLayout),
    FfxContext(FfxContextHandle),
    FfxQuery(FfxQueryResult),
    ApuAlloc(ApuAllocation),
    AcpHal(AcpHalHandle),
    AcpShapePool(AcpShapeContextPool),
    XApuConnection(XApuConnectionHandle),
    XApuResult(Option<XApuResult>),
    XDspConnection(XDspConnectionHandle),
    Bink(BinkHandle),
    BinkFrameBuffers(BinkFrameBuffersInfo),
    BinkPlatform(BinkPlatformInfo),
    XInputStateResult(Result<XInputState, u32>),
    XInputVibrationResult(Result<XInputVibration, u32>),
    XInputCapabilitiesResult(Result<XInputCapabilities, u32>),
    GameInputReadingResult(Result<GameInputReading, u32>),
    WindowMessage(Option<WindowMessage>),
    I32(i32),
    StorageProvider(StorageProviderHandle),
    StorageContainer(StorageContainerHandle),
    MemoryBasicInfo(MemoryBasicInformation),
    IoCompletionPort(IoCompletionPortHandle),
    QueuedCompletion(Option<QueuedCompletionStatus>),
    QueuedCompletionBatch(Vec<QueuedCompletionStatus>),
    OverlappedRequest(OverlappedRequestId),
    OverlappedResult(OverlappedResult),
    InitOnceBegin(InitOnceBeginResult),
    ProcessorNumber(ProcessorNumber),
    WsaData(Result<WsaDataInfo, i32>),
    AddrInfoList(Result<Vec<SandboxAddrInfo>, i32>),
    ModuleResult(Result<u64, u32>),
    ModulePathResult(Result<String, u32>),
    SystemInfo(GuestSystemInfo),
    LogicalProcessorInfo(LogicalProcessorInfoEx),
    OptionalString(Option<String>),
    FileAttributes(VfsFileAttributeData),
    FindFirstResult(Option<(VfsFindHandle, VfsFindData)>),
    FindNextResult(Option<VfsFindData>),
    RuntimeFunctionEntry(Option<(u64, RuntimeFunction)>),
}

/// Outcome returned by `HleDispatchTable::dispatch`.
#[derive(Debug, Clone, PartialEq)]
pub struct HleCallOutcome {
    pub disposition: HleCallDisposition,
    pub value: HleCallValue,
}

/// Minimal HLE runtime dispatch table routing Win64 & Xbox GDK imports to
/// stateful `HleRuntimeContext` shims and `al_rhi::GraphicsDevice`.
pub struct HleDispatchTable;

impl HleDispatchTable {
    /// Dispatches a guest import `(dll, symbol)` with typed arguments against `ctx` and
    /// optional `rhi_device`, recording every call and span in `recorder` (`rows_lost == 0`).
    pub fn dispatch(
        ctx: &mut HleRuntimeContext,
        rhi_device: Option<&mut dyn GraphicsDevice>,
        dll: &str,
        symbol: &str,
        args: HleCallArgs,
        recorder: &FlightRecorder,
    ) -> Result<HleCallOutcome, AlError> {
        let symbol = resolve_import_symbol_name(dll, symbol);
        match symbol {
            "XMemAlloc" | "XMemAllocDefault" => {
                let (size, alignment, tag) = match args {
                    HleCallArgs::Alloc {
                        size,
                        alignment,
                        tag,
                    } => (size, alignment, tag),
                    _ => (4096, 4096, 0),
                };
                let addr = ctx.xmem_alloc(size, alignment, tag, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(addr),
                })
            }
            "XMemFree" | "XMemFreeDefault" => {
                let HleCallArgs::Free { addr } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "XMemFree requires HleCallArgs::Free",
                    ));
                };
                let freed = ctx.xmem_free(addr, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(freed),
                })
            }
            "VirtualAlloc" | "VirtualProtect" | "VirtualFree" | "VirtualQuery"
            | "GetProcessHeap" | "HeapCreate" | "HeapAlloc" | "HeapReAlloc" | "HeapFree"
            | "HeapDestroy" => dispatch_vmem_symbol(&ctx.vmem, dll, symbol, args, recorder),
            "XMemQueryTitleMemory" | "XMemGetVirtualMemoryInfo" => {
                let dev_ref = rhi_device.as_deref();
                let status = ctx.xmem_query_title_memory(dev_ref, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::TitleMemory(status),
                })
            }
            "XSystemGetDeviceType" => Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::DeviceType(ctx.xsystem_get_device_type(recorder)),
            }),
            "XSystemGetRuntimeInfo" => Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::RuntimeInfo(ctx.xsystem_get_runtime_info(recorder)),
            }),
            "XTaskQueueCreate" => Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::TaskQueue(ctx.xtask_queue_create(recorder)),
            }),
            "XAsyncBegin" => match args {
                HleCallArgs::AsyncBegin {
                    queue,
                    label,
                    payload,
                } => {
                    let id = ctx.xasync_begin(queue, label, payload, recorder)?;
                    Ok(HleCallOutcome {
                        disposition: HleCallDisposition::Handled,
                        value: HleCallValue::AsyncId(id),
                    })
                }
                HleCallArgs::AsyncReadFile {
                    queue,
                    handle,
                    offset,
                    len,
                } => {
                    let id = ctx.xasync_begin_file_read(queue, handle, offset, len, recorder)?;
                    Ok(HleCallOutcome {
                        disposition: HleCallDisposition::Handled,
                        value: HleCallValue::AsyncId(id),
                    })
                }
                _ => Err(AlError::invalid_input(
                    "hle::dispatch",
                    "XAsyncBegin requires HleCallArgs::AsyncBegin or HleCallArgs::AsyncReadFile",
                )),
            },
            "XTaskQueueSubmitCallback" => {
                let HleCallArgs::TaskQueueSubmitCallback {
                    queue,
                    label,
                    payload,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "XTaskQueueSubmitCallback requires HleCallArgs::TaskQueueSubmitCallback",
                    ));
                };
                if payload.len() > MAX_XASYNC_PAYLOAD_BYTES {
                    return Err(AlError::new(
                        ErrorKind::BudgetExhausted,
                        "hle::dispatch",
                        format!(
                            "XTaskQueueSubmitCallback payload {} exceeds {MAX_XASYNC_PAYLOAD_BYTES} byte limit",
                            payload.len()
                        ),
                    ));
                }
                let id = ctx.xtask_queue_submit_callback(
                    queue,
                    label,
                    Box::new(move || payload),
                    recorder,
                )?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::AsyncId(id),
                })
            }
            "XTaskQueueDispatch" => {
                let HleCallArgs::TaskQueueDispatch { queue, max_items } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "XTaskQueueDispatch requires HleCallArgs::TaskQueueDispatch",
                    ));
                };
                let count = ctx.xtask_queue_dispatch(queue, max_items, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(count as u64),
                })
            }
            "XAsyncGetStatus" => {
                let HleCallArgs::AsyncQuery { async_id } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "XAsyncGetStatus requires HleCallArgs::AsyncQuery",
                    ));
                };
                let status = ctx.xasync_get_status(async_id, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::AsyncStatus(status),
                })
            }
            "XAsyncWait" => {
                let HleCallArgs::AsyncWait {
                    async_id,
                    timeout_ms,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "XAsyncWait requires HleCallArgs::AsyncWait",
                    ));
                };
                let status = ctx.xasync_wait(async_id, timeout_ms, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::AsyncStatus(status),
                })
            }
            "XAsyncGetResult" => {
                let HleCallArgs::AsyncQuery { async_id } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "XAsyncGetResult requires HleCallArgs::AsyncQuery",
                    ));
                };
                let bytes = ctx.xasync_get_result(async_id, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bytes(bytes),
                })
            }
            "CreateDXGIFactory" | "CreateDXGIFactory1" | "CreateDXGIFactory2" => {
                let dev = rhi_device.ok_or_else(|| {
                    AlError::new(
                        ErrorKind::BackendFailure,
                        "hle::dispatch",
                        "CreateDXGIFactory2 requires attached RHI GraphicsDevice",
                    )
                })?;
                let factory = ctx.dxgi_create_factory2(dev, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::DxgiFactory(factory),
                })
            }
            "D3D12CreateDevice" | "D3D12CreateDeviceX" | "D3D12XboxCreateDevice" => {
                let dev = rhi_device.ok_or_else(|| {
                    AlError::new(
                        ErrorKind::BackendFailure,
                        "hle::dispatch",
                        "D3D12CreateDevice requires attached RHI GraphicsDevice",
                    )
                })?;
                let d3d_dev = ctx.d3d12_create_device(dev, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::D3D12Device(d3d_dev),
                })
            }
            "D3D12CreateCommandQueue" => {
                let dev = rhi_device.ok_or_else(|| {
                    AlError::new(
                        ErrorKind::BackendFailure,
                        "hle::dispatch",
                        "D3D12CreateCommandQueue requires attached RHI GraphicsDevice",
                    )
                })?;
                let HleCallArgs::D3D12CreateQueue {
                    device,
                    kind,
                    priority,
                    label,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "D3D12CreateCommandQueue requires HleCallArgs::D3D12CreateQueue",
                    ));
                };
                let q =
                    ctx.d3d12_create_command_queue(device, kind, priority, label, dev, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::D3D12Queue(q),
                })
            }
            "D3D12CreateFence" => {
                let dev = rhi_device.ok_or_else(|| {
                    AlError::new(
                        ErrorKind::BackendFailure,
                        "hle::dispatch",
                        "D3D12CreateFence requires attached RHI GraphicsDevice",
                    )
                })?;
                let HleCallArgs::D3D12CreateFence {
                    device,
                    initial_value,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "D3D12CreateFence requires HleCallArgs::D3D12CreateFence",
                    ));
                };
                let fence = ctx.d3d12_create_fence(device, initial_value, dev, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Fence(fence),
                })
            }
            "D3D12SignalFence" => {
                let dev = rhi_device.ok_or_else(|| {
                    AlError::new(
                        ErrorKind::BackendFailure,
                        "hle::dispatch",
                        "D3D12SignalFence requires attached RHI GraphicsDevice",
                    )
                })?;
                let HleCallArgs::D3D12SignalFence {
                    queue,
                    fence,
                    value,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "D3D12SignalFence requires HleCallArgs::D3D12SignalFence",
                    ));
                };
                ctx.d3d12_signal_fence(queue, fence, value, dev, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "D3D12SerializeRootSignature" | "D3D12SerializeVersionedRootSignature" => {
                recorder.record_hle_call("d3d12.dll", symbol, HleCallDisposition::Handled);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bytes(vec![b'A', b'L', b'R', b'S', 1, 0, 0, 0]),
                })
            }
            "DStorageGetFactory" => Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::DStorageFactory(ctx.dstorage_get_factory(recorder)),
            }),
            "DStorageCreateQueue" => {
                let HleCallArgs::DStorageCreateQueue {
                    factory,
                    source_type,
                    capacity,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "DStorageCreateQueue requires HleCallArgs::DStorageCreateQueue",
                    ));
                };
                let q = ctx.dstorage_create_queue(
                    factory,
                    source_type,
                    capacity,
                    rhi_device,
                    recorder,
                )?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::DStorageQueue(q),
                })
            }
            "DStorageQueryStatus" => {
                let HleCallArgs::DStorageQueryQueue { queue } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "DStorageQueryStatus requires HleCallArgs::DStorageQueryQueue",
                    ));
                };
                let status = ctx.dstorage_query_queue_status(queue, recorder)?.clone();
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::DStorageStatus(status),
                })
            }
            "TlsAlloc" => Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U32(ctx.win32_tls_alloc(recorder)),
            }),
            "TlsSetValue" => {
                let HleCallArgs::TlsSet { slot, value } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "TlsSetValue requires HleCallArgs::TlsSet",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ctx.threading.tls_set_value(slot, value, recorder)),
                })
            }
            "TlsGetValue" => {
                let HleCallArgs::TlsSlot(slot) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "TlsGetValue requires HleCallArgs::TlsSlot",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(ctx.threading.tls_get_value(slot, recorder)),
                })
            }
            "TlsFree" => {
                let HleCallArgs::TlsSlot(slot) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "TlsFree requires HleCallArgs::TlsSlot",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ctx.threading.tls_free(slot, recorder)),
                })
            }
            "FlsAlloc" => Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U32(ctx.threading.fls_alloc(None, recorder)),
            }),
            "FlsSetValue" => {
                let HleCallArgs::FlsSet { slot, value } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "FlsSetValue requires HleCallArgs::FlsSet",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ctx.threading.fls_set_value(slot, value, recorder)),
                })
            }
            "FlsGetValue" => {
                let HleCallArgs::FlsSlot(slot) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "FlsGetValue requires HleCallArgs::FlsSlot",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(ctx.threading.fls_get_value(slot, recorder)),
                })
            }
            "FlsFree" => {
                let HleCallArgs::FlsSlot(slot) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "FlsFree requires HleCallArgs::FlsSlot",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ctx.threading.fls_free(slot, recorder)),
                })
            }
            "CreateWaitableTimerW" | "CreateWaitableTimerExW" => {
                let flags = match args {
                    HleCallArgs::CreateWaitableTimer { flags } => flags,
                    _ => 0,
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(
                        ctx.threading.create_waitable_timer_ex(flags, recorder),
                    ),
                })
            }
            "SetWaitableTimer" => {
                let HleCallArgs::SetWaitableTimer {
                    handle,
                    due_time_100ns,
                    period_ms,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "SetWaitableTimer requires HleCallArgs::SetWaitableTimer",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ctx.threading.set_waitable_timer(
                        handle,
                        due_time_100ns,
                        period_ms,
                        recorder,
                    )?),
                })
            }
            "CancelWaitableTimer" => {
                let HleCallArgs::Handle(h) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "CancelWaitableTimer requires HleCallArgs::Handle",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ctx.threading.cancel_waitable_timer(h, recorder)),
                })
            }
            "GetCurrentThreadId" => Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U32(ctx.threading.get_current_thread_id(recorder)),
            }),
            "InitializeSRWLock" => {
                let HleCallArgs::SrwLock(addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "InitializeSRWLock requires HleCallArgs::SrwLock",
                    ));
                };
                ctx.threading.initialize_srw_lock(addr, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "AcquireSRWLockExclusive" => {
                let HleCallArgs::SrwLock(addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "AcquireSRWLockExclusive requires HleCallArgs::SrwLock",
                    ));
                };
                ctx.threading.acquire_srw_lock_exclusive(addr, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "ReleaseSRWLockExclusive" => {
                let HleCallArgs::SrwLock(addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ReleaseSRWLockExclusive requires HleCallArgs::SrwLock",
                    ));
                };
                ctx.threading.release_srw_lock_exclusive(addr, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "AcquireSRWLockShared" => {
                let HleCallArgs::SrwLock(addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "AcquireSRWLockShared requires HleCallArgs::SrwLock",
                    ));
                };
                ctx.threading.acquire_srw_lock_shared(addr, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "ReleaseSRWLockShared" => {
                let HleCallArgs::SrwLock(addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ReleaseSRWLockShared requires HleCallArgs::SrwLock",
                    ));
                };
                ctx.threading.release_srw_lock_shared(addr, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "TryAcquireSRWLockExclusive" => {
                let HleCallArgs::SrwLock(addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "TryAcquireSRWLockExclusive requires HleCallArgs::SrwLock",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(
                        ctx.threading.try_acquire_srw_lock_exclusive(addr, recorder),
                    ),
                })
            }
            "TryAcquireSRWLockShared" => {
                let HleCallArgs::SrwLock(addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "TryAcquireSRWLockShared requires HleCallArgs::SrwLock",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(
                        ctx.threading.try_acquire_srw_lock_shared(addr, recorder),
                    ),
                })
            }
            "InitializeConditionVariable" => {
                let HleCallArgs::ConditionVariable(cv_addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "InitializeConditionVariable requires HleCallArgs::ConditionVariable",
                    ));
                };
                ctx.threading
                    .initialize_condition_variable(cv_addr, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "SleepConditionVariableSRW" => {
                let HleCallArgs::SleepConditionVariableSrw {
                    cv_addr,
                    lock_addr,
                    timeout_ms,
                    flags,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "SleepConditionVariableSRW requires HleCallArgs::SleepConditionVariableSrw",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ctx.threading.sleep_condition_variable_srw(
                        cv_addr, lock_addr, timeout_ms, flags, recorder,
                    )),
                })
            }
            "WakeConditionVariable" => {
                let HleCallArgs::ConditionVariable(cv_addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "WakeConditionVariable requires HleCallArgs::ConditionVariable",
                    ));
                };
                ctx.threading.wake_condition_variable(cv_addr, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "WakeAllConditionVariable" => {
                let HleCallArgs::ConditionVariable(cv_addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "WakeAllConditionVariable requires HleCallArgs::ConditionVariable",
                    ));
                };
                ctx.threading.wake_all_condition_variable(cv_addr, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "InitOnceInitialize" => {
                let HleCallArgs::InitOnce { init_once_addr, .. } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "InitOnceInitialize requires HleCallArgs::InitOnce",
                    ));
                };
                ctx.threading.init_once_initialize(init_once_addr, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "InitOnceBeginInitialize" => {
                let HleCallArgs::InitOnce {
                    init_once_addr,
                    flags,
                    ..
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "InitOnceBeginInitialize requires HleCallArgs::InitOnce",
                    ));
                };
                let res =
                    ctx.threading
                        .init_once_begin_initialize(init_once_addr, flags, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::InitOnceBegin(res),
                })
            }
            "InitOnceComplete" => {
                let HleCallArgs::InitOnce {
                    init_once_addr,
                    flags,
                    context,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "InitOnceComplete requires HleCallArgs::InitOnce",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ctx.threading.init_once_complete(
                        init_once_addr,
                        flags,
                        context,
                        recorder,
                    )),
                })
            }
            "SetThreadDescription" => {
                let HleCallArgs::SetThreadDescription {
                    thread_handle,
                    description,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "SetThreadDescription requires HleCallArgs::SetThreadDescription",
                    ));
                };
                ctx.threading
                    .set_thread_description(thread_handle, description, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(true),
                })
            }
            "GetThreadDescription" => {
                let h = match args {
                    HleCallArgs::Handle(h) => h,
                    _ => u64::MAX - 1,
                };
                let desc = ctx.threading.get_thread_description(h, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::OptionalString(Some(desc)),
                })
            }
            "WaitOnAddress" => {
                let HleCallArgs::WaitOnAddress {
                    addr,
                    compare_bytes,
                    timeout_ms,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "WaitOnAddress requires HleCallArgs::WaitOnAddress",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ctx.threading.wait_on_address_vmem(
                        addr,
                        &compare_bytes,
                        timeout_ms,
                        &ctx.vmem,
                        recorder,
                    )),
                })
            }
            "WakeByAddressSingle" => {
                let HleCallArgs::Address(addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "WakeByAddressSingle requires HleCallArgs::Address",
                    ));
                };
                ctx.threading.wake_by_address_single(addr, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "WakeByAddressAll" => {
                let HleCallArgs::Address(addr) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "WakeByAddressAll requires HleCallArgs::Address",
                    ));
                };
                ctx.threading.wake_by_address_all(addr, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "CreateEventW" => {
                let (manual_reset, initial_state) = match args {
                    HleCallArgs::CreateEvent {
                        manual_reset,
                        initial_state,
                    } => (manual_reset, initial_state),
                    _ => (false, false),
                };
                let h = ctx
                    .threading
                    .create_event(manual_reset, initial_state, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(h),
                })
            }
            "SetEvent" => {
                let HleCallArgs::Handle(h) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "SetEvent requires HleCallArgs::Handle",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ctx.threading.set_event(h, recorder)),
                })
            }
            "ResetEvent" => {
                let HleCallArgs::Handle(h) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ResetEvent requires HleCallArgs::Handle",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ctx.threading.reset_event(h, recorder)),
                })
            }
            "WaitForSingleObject" => {
                let HleCallArgs::WaitSingle { handle, timeout_ms } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "WaitForSingleObject requires HleCallArgs::WaitSingle",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U32(
                        ctx.threading
                            .wait_for_single_object(handle, timeout_ms, recorder),
                    ),
                })
            }
            "WaitForMultipleObjects" => {
                let HleCallArgs::WaitMultiple {
                    handles,
                    wait_all,
                    timeout_ms,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "WaitForMultipleObjects requires HleCallArgs::WaitMultiple",
                    ));
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U32(
                        ctx.threading
                            .wait_for_multiple_objects(&handles, wait_all, timeout_ms, recorder),
                    ),
                })
            }
            "CreateFileW" | "CreateFileA" => {
                let HleCallArgs::CreateFile { path } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "CreateFileW/A requires HleCallArgs::CreateFile",
                    ));
                };
                validate_sandbox_guest_path(&path)?;
                let h = ctx
                    .vfs
                    .create_file(&path, symbol == "CreateFileW", recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::VfsHandle(h),
                })
            }
            "ReadFile" => {
                let HleCallArgs::ReadFile { handle, max_bytes } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ReadFile requires HleCallArgs::ReadFile",
                    ));
                };
                if max_bytes > MAX_XASYNC_PAYLOAD_BYTES {
                    return Err(AlError::new(
                        ErrorKind::BudgetExhausted,
                        "hle::dispatch",
                        format!("ReadFile max_bytes {max_bytes} exceeds {MAX_XASYNC_PAYLOAD_BYTES} byte limit"),
                    ));
                }
                let bytes = ctx.vfs.read_file(handle, max_bytes, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bytes(bytes),
                })
            }
            "GetFileSizeEx" => {
                let HleCallArgs::FileHandle(handle) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "GetFileSizeEx requires HleCallArgs::FileHandle",
                    ));
                };
                let sz = ctx.vfs.get_file_size_ex(handle, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(sz),
                })
            }
            "SetFilePointerEx" => {
                let HleCallArgs::SetFilePointer {
                    handle,
                    distance,
                    origin,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "SetFilePointerEx requires HleCallArgs::SetFilePointer",
                    ));
                };
                let pos = ctx
                    .vfs
                    .set_file_pointer_ex(handle, distance, origin, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(pos),
                })
            }
            "FindFirstFileW"
            | "FindFirstFileA"
            | "FindNextFileW"
            | "FindNextFileA"
            | "FindClose"
            | "GetFileAttributesExW"
            | "GetFileAttributesExA"
            | "GetFileAttributesW" => dispatch_vfs_query_symbol(&ctx.vfs, symbol, args, recorder),
            "LoadLibraryA" | "LoadLibraryW" | "LoadLibraryExA" | "LoadLibraryExW"
            | "GetModuleHandleA" | "GetModuleHandleW" | "GetProcAddress" | "FreeLibrary"
            | "GetModuleFileNameA" | "GetModuleFileNameW" | "GetLastError" | "SetLastError" => {
                dispatch_dynamic_loader_symbol(&ctx.dynamic_loader, symbol, args, recorder)
            }
            "BCryptGenRandom" => {
                let len = match args {
                    HleCallArgs::RandomBytesLen(n) => n,
                    _ => 32,
                };
                if len > MAX_DISPATCH_RANDOM_BYTES {
                    return Err(AlError::new(
                        ErrorKind::BudgetExhausted,
                        "hle::dispatch",
                        format!("BCryptGenRandom len {len} exceeds {MAX_DISPATCH_RANDOM_BYTES} byte limit"),
                    ));
                }
                let bytes = bcrypt_gen_random_vec(len, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bytes(bytes),
                })
            }
            "XAudio2Create" => {
                let id = ctx.alloc_id();
                recorder.record_hle_call(
                    "xaudio2_9.dll",
                    "XAudio2Create",
                    HleCallDisposition::Handled,
                );
                let mut fields = BTreeMap::new();
                fields.insert("xaudio2_handle".to_owned(), TelemetryValue::U64(id));
                recorder.emit_event(
                    SubsystemDomain::Hle,
                    "hle.xaudio2_create",
                    None,
                    format!("XAudio2Create() -> handle={id}"),
                    fields,
                );
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(id),
                })
            }
            "CreateIoCompletionPort"
            | "GetQueuedCompletionStatus"
            | "GetQueuedCompletionStatusEx"
            | "PostQueuedCompletionStatus"
            | "ReadFileOverlapped"
            | "ReadFileEx"
            | "CancelIoEx"
            | "CancelIo"
            | "GetOverlappedResult" => {
                dispatch_async_io_symbol(&ctx.async_io, &ctx.vfs, symbol, args, recorder)
            }
            "AddVectoredExceptionHandler" | "RemoveVectoredExceptionHandler" | "RaiseException" => {
                dispatch_veh_symbol(&ctx.veh, dll, symbol, args, recorder)
            }
            "CloseHandle" => {
                let h = match args {
                    HleCallArgs::Handle(h) => h,
                    HleCallArgs::FileHandle(fh) => fh.0,
                    _ => {
                        return Err(AlError::invalid_input(
                            "hle::dispatch",
                            "CloseHandle requires HleCallArgs::Handle or FileHandle",
                        ));
                    }
                };
                let ok = ctx.win32_close_handle(h, recorder);
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ok),
                })
            }
            "QueryPerformanceCounter"
            | "QueryPerformanceFrequency"
            | "GetTickCount64"
            | "GetSystemInfo"
            | "GetNativeSystemInfo"
            | "GetLogicalProcessorInformationEx"
            | "GetCurrentProcessorNumberEx"
            | "QueryThreadCycleTime"
            | "GetSystemTimeAsFileTime"
            | "GetSystemTimePreciseAsFileTime"
            | "IsDebuggerPresent"
            | "OutputDebugStringA"
            | "OutputDebugStringW"
            | "GetCommandLineA"
            | "GetCommandLineW"
            | "GetEnvironmentVariableA"
            | "GetEnvironmentVariableW"
            | "FlushInstructionCache"
            | "RtlLookupFunctionEntry"
            | "GetCurrentProcessId"
            | "GetCurrentProcess"
            | "GetCurrentThread"
            | "CreateSemaphoreW"
            | "ReleaseSemaphore"
            | "XUserGetId"
            | "XGameSaveInitializeProvider"
            | "XGameSaveCreateContainer"
            | "XGameSaveWriteBlobData"
            | "XGameSaveReadBlobData"
            | "XGameSaveDeleteBlob"
            | "XGameSaveCloseContainer"
            | "XGameSaveCloseProvider" => {
                dispatch_sys_services_symbol(&ctx.sys_services, symbol, args, recorder)
            }
            "GetRaytracingAccelerationStructurePrebuildInfo" => {
                let HleCallArgs::BvhPrebuild { handle, inputs } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "GetRaytracingAccelerationStructurePrebuildInfo requires HleCallArgs::BvhPrebuild",
                    ));
                };
                let info = ctx
                    .bvh_builder
                    .get_prebuild_info(handle, inputs, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::BvhPrebuild(info),
                })
            }
            "BuildRaytracingAccelerationStructureBatched2X" => {
                let HleCallArgs::BvhBuildBatched { handle, batches } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "BuildRaytracingAccelerationStructureBatched2X requires HleCallArgs::BvhBuildBatched",
                    ));
                };
                let fence = ctx
                    .bvh_builder
                    .build_batched_2x(handle, &batches, rhi_device, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::OptionalFence(fence),
                })
            }
            "CopyRaytracingAccelerationStructure" => {
                let HleCallArgs::BvhCopy {
                    handle,
                    dst_gpu_va,
                    src_gpu_va,
                    mode,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "CopyRaytracingAccelerationStructure requires HleCallArgs::BvhCopy",
                    ));
                };
                let bytes = ctx
                    .bvh_builder
                    .copy_acceleration_structure(handle, dst_gpu_va, src_gpu_va, mode, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(bytes),
                })
            }
            "XGSuggestSwizzleMode" => {
                let HleCallArgs::XgTexture(desc) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "XGSuggestSwizzleMode requires HleCallArgs::XgTexture",
                    ));
                };
                let mode = ctx.xg_layout.suggest_swizzle_mode(&desc, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::XgSwizzle(mode),
                })
            }
            "XGCreateTextureComputer" => {
                let HleCallArgs::XgTexture(desc) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "XGCreateTextureComputer requires HleCallArgs::XgTexture",
                    ));
                };
                let (h, layout) = ctx.xg_layout.create_texture_computer(&desc, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::XgLayout(h, layout),
                })
            }
            "ffxCreateContext" => {
                let HleCallArgs::FfxCreate(desc) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ffxCreateContext requires HleCallArgs::FfxCreate",
                    ));
                };
                let h = ctx.fidelityfx.create_context(desc, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::FfxContext(h),
                })
            }
            "ffxQuery" => {
                let HleCallArgs::FfxQuery { context, request } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ffxQuery requires HleCallArgs::FfxQuery",
                    ));
                };
                let res = ctx.fidelityfx.query(context, request, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::FfxQuery(res),
                })
            }
            "ffxDispatch" => {
                let HleCallArgs::FfxDispatch { context, desc } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ffxDispatch requires HleCallArgs::FfxDispatch",
                    ));
                };
                let n = ctx.fidelityfx.dispatch(context, &desc, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(n),
                })
            }
            "ffxDestroyContext" => {
                let HleCallArgs::FfxDestroy(context) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ffxDestroyContext requires HleCallArgs::FfxDestroy",
                    ));
                };
                ctx.fidelityfx.destroy_context(context, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "ApuCreateHeap" => {
                let HleCallArgs::ApuCreateHeap {
                    initial_size,
                    maximum_size,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ApuCreateHeap requires HleCallArgs::ApuCreateHeap",
                    ));
                };
                ctx.audio_apu
                    .apu_create_heap(initial_size, maximum_size, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "ApuAlloc" => {
                let HleCallArgs::ApuAlloc {
                    size,
                    alignment,
                    flags,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ApuAlloc requires HleCallArgs::ApuAlloc",
                    ));
                };
                let alloc = ctx.audio_apu.apu_alloc(size, alignment, flags, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::ApuAlloc(alloc),
                })
            }
            "ApuFree" => {
                let HleCallArgs::ApuFree { virtual_addr } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ApuFree requires HleCallArgs::ApuFree",
                    ));
                };
                ctx.audio_apu.apu_free(virtual_addr, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "AcpHalCreate" => Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::AcpHal(ctx.audio_apu.acp_hal_create(recorder)),
            }),
            "XApuConnect" => Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::XApuConnection(ctx.audio_apu.xapu_connect(recorder)),
            }),
            "XDspConnectWithMaximumStreamLimit" => {
                let HleCallArgs::XDspConnect { max_streams } = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "XDspConnectWithMaximumStreamLimit requires HleCallArgs::XDspConnect",
                    ));
                };
                let h = ctx.audio_apu.xdsp_connect(max_streams, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::XDspConnection(h),
                })
            }
            "BinkOpen" | "BinkOpenWithOptions" => {
                let opts = match args {
                    HleCallArgs::BinkOpen(o) => o,
                    _ => BinkOpenOptions::default(),
                };
                let h = ctx.video_bridge.open_with_options(opts, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bink(h),
                })
            }
            "BinkDoFrame" => {
                let HleCallArgs::BinkHandle(h) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "BinkDoFrame requires HleCallArgs::BinkHandle",
                    ));
                };
                ctx.video_bridge.do_frame(h, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "BinkNextFrame" => {
                let HleCallArgs::BinkHandle(h) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "BinkNextFrame requires HleCallArgs::BinkHandle",
                    ));
                };
                let frame = ctx.video_bridge.next_frame(h, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U32(frame),
                })
            }
            "BinkClose" => {
                let HleCallArgs::BinkHandle(h) = args else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "BinkClose requires HleCallArgs::BinkHandle",
                    ));
                };
                ctx.video_bridge.close(h, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Unit,
                })
            }
            "BinkGetPlatformInfo" => Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::BinkPlatform(ctx.video_bridge.get_platform_info(recorder)),
            }),
            "XInputGetState"
            | "XInputSetState"
            | "XInputGetCapabilities"
            | "GameInputCreate"
            | "GameInputGetCurrentReading" => {
                dispatch_input_symbol(&ctx.input, symbol, args, recorder)
            }
            "CreateWindowExA" | "CreateWindowExW" | "ShowWindow" | "DestroyWindow"
            | "PeekMessageA" | "ResizeWindow" => {
                dispatch_window_symbol(&ctx.window, symbol, args, recorder)
            }
            "WSAStartup" | "WSACleanup" | "WSAGetLastError" | "WSASetLastError" | "socket"
            | "closesocket" | "bind" | "connect" | "getaddrinfo" | "freeaddrinfo" => {
                dispatch_winsock_symbol(&ctx.winsock, symbol, args, recorder)
            }
            _ => {
                let sym = ImportSymbol::ByName {
                    hint: 0,
                    name: symbol.to_owned(),
                };
                let res = classify_import(dll, &sym);
                let disp = res.to_hle_disposition();
                recorder.record_hle_call(dll, symbol, disp);
                let mut fields = BTreeMap::new();
                fields.insert("dll".to_owned(), TelemetryValue::Str(dll.to_owned()));
                fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
                fields.insert(
                    "resolution".to_owned(),
                    TelemetryValue::Str(res.as_str().to_owned()),
                );
                recorder.emit_event(
                    SubsystemDomain::Hle,
                    match res {
                        ImportResolution::HleStubbed => "hle.stub_call",
                        ImportResolution::NativeHostForward => "hle.native_forward",
                        ImportResolution::HleImplemented => "hle.implemented_noop",
                        ImportResolution::Unsupported => "hle.unsupported_call",
                    },
                    None,
                    format!("{dll}!{symbol} -> {}", res.as_str()),
                    fields,
                );
                if disp == HleCallDisposition::Unhandled {
                    return Err(AlError::new(
                        ErrorKind::Unsupported,
                        "hle::dispatch",
                        format!("unsupported import call {dll}!{symbol}"),
                    ));
                }
                Ok(HleCallOutcome {
                    disposition: disp,
                    value: HleCallValue::Unit,
                })
            }
        }
    }

    /// Thread-safe concurrent dispatch helper for `Arc<Mutex<HleRuntimeContext>>`.
    /// Clones `VfsRouter`/`ThreadingRuntime`/`SharedAsyncBlock` handles and drops the
    /// outer mutex BEFORE performing any blocking wait (`WaitForSingleObject`,
    /// `WaitForMultipleObjects`, `AcquireSRWLockExclusive`, `XAsyncWait`) or disk I/O.
    pub fn dispatch_shared(
        ctx: &Arc<Mutex<HleRuntimeContext>>,
        rhi_device: Option<&Arc<Mutex<Option<SimulatedRhiDevice>>>>,
        dll: &str,
        symbol: &str,
        args: HleCallArgs,
        recorder: &FlightRecorder,
    ) -> Result<HleCallOutcome, AlError> {
        let symbol = resolve_import_symbol_name(dll, symbol);
        match symbol {
            "TlsAlloc"
            | "TlsSetValue"
            | "TlsGetValue"
            | "TlsFree"
            | "FlsAlloc"
            | "FlsSetValue"
            | "FlsGetValue"
            | "FlsFree"
            | "CreateWaitableTimerW"
            | "CreateWaitableTimerExW"
            | "SetWaitableTimer"
            | "CancelWaitableTimer"
            | "GetCurrentThreadId"
            | "InitializeSRWLock"
            | "AcquireSRWLockExclusive"
            | "ReleaseSRWLockExclusive"
            | "AcquireSRWLockShared"
            | "ReleaseSRWLockShared"
            | "TryAcquireSRWLockExclusive"
            | "TryAcquireSRWLockShared"
            | "InitializeConditionVariable"
            | "SleepConditionVariableSRW"
            | "WakeConditionVariable"
            | "WakeAllConditionVariable"
            | "InitOnceInitialize"
            | "InitOnceBeginInitialize"
            | "InitOnceComplete"
            | "SetThreadDescription"
            | "GetThreadDescription"
            | "WaitOnAddress"
            | "WakeByAddressSingle"
            | "WakeByAddressAll"
            | "CreateEventW"
            | "SetEvent"
            | "ResetEvent"
            | "WaitForSingleObject"
            | "WaitForMultipleObjects" => {
                let threading = {
                    ctx.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .threading_handle()
                };
                match symbol {
                    "TlsAlloc" => Ok(HleCallOutcome {
                        disposition: HleCallDisposition::Handled,
                        value: HleCallValue::U32(threading.tls_alloc(recorder)),
                    }),
                    "TlsSetValue" => {
                        let HleCallArgs::TlsSet { slot, value } = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "TlsSetValue requires HleCallArgs::TlsSet",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(
                                threading.tls_set_value(slot, value, recorder),
                            ),
                        })
                    }
                    "TlsGetValue" => {
                        let HleCallArgs::TlsSlot(slot) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "TlsGetValue requires HleCallArgs::TlsSlot",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::U64(threading.tls_get_value(slot, recorder)),
                        })
                    }
                    "TlsFree" => {
                        let HleCallArgs::TlsSlot(slot) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "TlsFree requires HleCallArgs::TlsSlot",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(threading.tls_free(slot, recorder)),
                        })
                    }
                    "FlsAlloc" => Ok(HleCallOutcome {
                        disposition: HleCallDisposition::Handled,
                        value: HleCallValue::U32(threading.fls_alloc(None, recorder)),
                    }),
                    "FlsSetValue" => {
                        let HleCallArgs::FlsSet { slot, value } = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "FlsSetValue requires HleCallArgs::FlsSet",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(
                                threading.fls_set_value(slot, value, recorder),
                            ),
                        })
                    }
                    "FlsGetValue" => {
                        let HleCallArgs::FlsSlot(slot) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "FlsGetValue requires HleCallArgs::FlsSlot",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::U64(threading.fls_get_value(slot, recorder)),
                        })
                    }
                    "FlsFree" => {
                        let HleCallArgs::FlsSlot(slot) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "FlsFree requires HleCallArgs::FlsSlot",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(threading.fls_free(slot, recorder)),
                        })
                    }
                    "CreateWaitableTimerW" | "CreateWaitableTimerExW" => {
                        let flags = match args {
                            HleCallArgs::CreateWaitableTimer { flags } => flags,
                            _ => 0,
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::U64(
                                threading.create_waitable_timer_ex(flags, recorder),
                            ),
                        })
                    }
                    "SetWaitableTimer" => {
                        let HleCallArgs::SetWaitableTimer {
                            handle,
                            due_time_100ns,
                            period_ms,
                        } = args
                        else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "SetWaitableTimer requires HleCallArgs::SetWaitableTimer",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(threading.set_waitable_timer(
                                handle,
                                due_time_100ns,
                                period_ms,
                                recorder,
                            )?),
                        })
                    }
                    "CancelWaitableTimer" => {
                        let HleCallArgs::Handle(h) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "CancelWaitableTimer requires HleCallArgs::Handle",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(threading.cancel_waitable_timer(h, recorder)),
                        })
                    }
                    "GetCurrentThreadId" => Ok(HleCallOutcome {
                        disposition: HleCallDisposition::Handled,
                        value: HleCallValue::U32(threading.get_current_thread_id(recorder)),
                    }),
                    "InitializeSRWLock" => {
                        let HleCallArgs::SrwLock(addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "InitializeSRWLock requires HleCallArgs::SrwLock",
                            ));
                        };
                        threading.initialize_srw_lock(addr, recorder);
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Unit,
                        })
                    }
                    "AcquireSRWLockExclusive" => {
                        let HleCallArgs::SrwLock(addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "AcquireSRWLockExclusive requires HleCallArgs::SrwLock",
                            ));
                        };
                        threading.acquire_srw_lock_exclusive(addr, recorder);
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Unit,
                        })
                    }
                    "ReleaseSRWLockExclusive" => {
                        let HleCallArgs::SrwLock(addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "ReleaseSRWLockExclusive requires HleCallArgs::SrwLock",
                            ));
                        };
                        threading.release_srw_lock_exclusive(addr, recorder);
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Unit,
                        })
                    }
                    "AcquireSRWLockShared" => {
                        let HleCallArgs::SrwLock(addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "AcquireSRWLockShared requires HleCallArgs::SrwLock",
                            ));
                        };
                        threading.acquire_srw_lock_shared(addr, recorder);
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Unit,
                        })
                    }
                    "ReleaseSRWLockShared" => {
                        let HleCallArgs::SrwLock(addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "ReleaseSRWLockShared requires HleCallArgs::SrwLock",
                            ));
                        };
                        threading.release_srw_lock_shared(addr, recorder);
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Unit,
                        })
                    }
                    "TryAcquireSRWLockExclusive" => {
                        let HleCallArgs::SrwLock(addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "TryAcquireSRWLockExclusive requires HleCallArgs::SrwLock",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(
                                threading.try_acquire_srw_lock_exclusive(addr, recorder),
                            ),
                        })
                    }
                    "TryAcquireSRWLockShared" => {
                        let HleCallArgs::SrwLock(addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "TryAcquireSRWLockShared requires HleCallArgs::SrwLock",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(
                                threading.try_acquire_srw_lock_shared(addr, recorder),
                            ),
                        })
                    }
                    "InitializeConditionVariable" => {
                        let HleCallArgs::ConditionVariable(cv_addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "InitializeConditionVariable requires HleCallArgs::ConditionVariable",
                            ));
                        };
                        threading.initialize_condition_variable(cv_addr, recorder);
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Unit,
                        })
                    }
                    "SleepConditionVariableSRW" => {
                        let HleCallArgs::SleepConditionVariableSrw {
                            cv_addr,
                            lock_addr,
                            timeout_ms,
                            flags,
                        } = args
                        else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "SleepConditionVariableSRW requires HleCallArgs::SleepConditionVariableSrw",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(threading.sleep_condition_variable_srw(
                                cv_addr, lock_addr, timeout_ms, flags, recorder,
                            )),
                        })
                    }
                    "WakeConditionVariable" => {
                        let HleCallArgs::ConditionVariable(cv_addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "WakeConditionVariable requires HleCallArgs::ConditionVariable",
                            ));
                        };
                        threading.wake_condition_variable(cv_addr, recorder);
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Unit,
                        })
                    }
                    "WakeAllConditionVariable" => {
                        let HleCallArgs::ConditionVariable(cv_addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "WakeAllConditionVariable requires HleCallArgs::ConditionVariable",
                            ));
                        };
                        threading.wake_all_condition_variable(cv_addr, recorder);
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Unit,
                        })
                    }
                    "InitOnceInitialize" => {
                        let HleCallArgs::InitOnce { init_once_addr, .. } = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "InitOnceInitialize requires HleCallArgs::InitOnce",
                            ));
                        };
                        threading.init_once_initialize(init_once_addr, recorder);
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Unit,
                        })
                    }
                    "InitOnceBeginInitialize" => {
                        let HleCallArgs::InitOnce {
                            init_once_addr,
                            flags,
                            ..
                        } = args
                        else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "InitOnceBeginInitialize requires HleCallArgs::InitOnce",
                            ));
                        };
                        let res = threading.init_once_begin_initialize(
                            init_once_addr,
                            flags,
                            recorder,
                        )?;
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::InitOnceBegin(res),
                        })
                    }
                    "InitOnceComplete" => {
                        let HleCallArgs::InitOnce {
                            init_once_addr,
                            flags,
                            context,
                        } = args
                        else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "InitOnceComplete requires HleCallArgs::InitOnce",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(threading.init_once_complete(
                                init_once_addr,
                                flags,
                                context,
                                recorder,
                            )),
                        })
                    }
                    "SetThreadDescription" => {
                        let HleCallArgs::SetThreadDescription {
                            thread_handle,
                            description,
                        } = args
                        else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "SetThreadDescription requires HleCallArgs::SetThreadDescription",
                            ));
                        };
                        threading.set_thread_description(thread_handle, description, recorder)?;
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(true),
                        })
                    }
                    "GetThreadDescription" => {
                        let h = match args {
                            HleCallArgs::Handle(h) => h,
                            _ => u64::MAX - 1,
                        };
                        let desc = threading.get_thread_description(h, recorder)?;
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::OptionalString(Some(desc)),
                        })
                    }
                    "WaitOnAddress" => {
                        let HleCallArgs::WaitOnAddress {
                            addr,
                            compare_bytes,
                            timeout_ms,
                        } = args
                        else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "WaitOnAddress requires HleCallArgs::WaitOnAddress",
                            ));
                        };
                        let vmem = {
                            let guard = ctx
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard.vmem.clone()
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(threading.wait_on_address_vmem(
                                addr,
                                &compare_bytes,
                                timeout_ms,
                                &vmem,
                                recorder,
                            )),
                        })
                    }
                    "WakeByAddressSingle" => {
                        let HleCallArgs::Address(addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "WakeByAddressSingle requires HleCallArgs::Address",
                            ));
                        };
                        threading.wake_by_address_single(addr, recorder);
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Unit,
                        })
                    }
                    "WakeByAddressAll" => {
                        let HleCallArgs::Address(addr) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "WakeByAddressAll requires HleCallArgs::Address",
                            ));
                        };
                        threading.wake_by_address_all(addr, recorder);
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Unit,
                        })
                    }
                    "CreateEventW" => {
                        let (manual_reset, initial_state) = match args {
                            HleCallArgs::CreateEvent {
                                manual_reset,
                                initial_state,
                            } => (manual_reset, initial_state),
                            _ => (false, false),
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::U64(threading.create_event(
                                manual_reset,
                                initial_state,
                                recorder,
                            )),
                        })
                    }
                    "SetEvent" => {
                        let HleCallArgs::Handle(h) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "SetEvent requires HleCallArgs::Handle",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(threading.set_event(h, recorder)),
                        })
                    }
                    "ResetEvent" => {
                        let HleCallArgs::Handle(h) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "ResetEvent requires HleCallArgs::Handle",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bool(threading.reset_event(h, recorder)),
                        })
                    }
                    "WaitForSingleObject" => {
                        let HleCallArgs::WaitSingle { handle, timeout_ms } = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "WaitForSingleObject requires HleCallArgs::WaitSingle",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::U32(
                                threading.wait_for_single_object(handle, timeout_ms, recorder),
                            ),
                        })
                    }
                    "WaitForMultipleObjects" => {
                        let HleCallArgs::WaitMultiple {
                            handles,
                            wait_all,
                            timeout_ms,
                        } = args
                        else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "WaitForMultipleObjects requires HleCallArgs::WaitMultiple",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::U32(threading.wait_for_multiple_objects(
                                &handles, wait_all, timeout_ms, recorder,
                            )),
                        })
                    }
                    _ => unreachable!(),
                }
            }
            "VirtualAlloc" | "VirtualProtect" | "VirtualFree" | "VirtualQuery"
            | "GetProcessHeap" | "HeapCreate" | "HeapAlloc" | "HeapReAlloc" | "HeapFree"
            | "HeapDestroy" => {
                let vmem = {
                    ctx.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .vmem_handle()
                };
                dispatch_vmem_symbol(&vmem, dll, symbol, args, recorder)
            }
            "CreateFileW" | "CreateFileA" | "ReadFile" | "GetFileSizeEx" | "SetFilePointerEx" => {
                let vfs = {
                    ctx.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .vfs_handle()
                };
                match symbol {
                    "CreateFileW" | "CreateFileA" => {
                        let HleCallArgs::CreateFile { path } = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "CreateFileW/A requires HleCallArgs::CreateFile",
                            ));
                        };
                        validate_sandbox_guest_path(&path)?;
                        let h = vfs.create_file(&path, symbol == "CreateFileW", recorder)?;
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::VfsHandle(h),
                        })
                    }
                    "ReadFile" => {
                        let HleCallArgs::ReadFile { handle, max_bytes } = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "ReadFile requires HleCallArgs::ReadFile",
                            ));
                        };
                        if max_bytes > MAX_XASYNC_PAYLOAD_BYTES {
                            return Err(AlError::new(
                                ErrorKind::BudgetExhausted,
                                "hle::dispatch_shared",
                                format!("ReadFile max_bytes {max_bytes} exceeds {MAX_XASYNC_PAYLOAD_BYTES} byte limit"),
                            ));
                        }
                        let bytes = vfs.read_file(handle, max_bytes, recorder)?;
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::Bytes(bytes),
                        })
                    }
                    "GetFileSizeEx" => {
                        let HleCallArgs::FileHandle(handle) = args else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "GetFileSizeEx requires HleCallArgs::FileHandle",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::U64(vfs.get_file_size_ex(handle, recorder)?),
                        })
                    }
                    "SetFilePointerEx" => {
                        let HleCallArgs::SetFilePointer {
                            handle,
                            distance,
                            origin,
                        } = args
                        else {
                            return Err(AlError::invalid_input(
                                "hle::dispatch_shared",
                                "SetFilePointerEx requires HleCallArgs::SetFilePointer",
                            ));
                        };
                        Ok(HleCallOutcome {
                            disposition: HleCallDisposition::Handled,
                            value: HleCallValue::U64(
                                vfs.set_file_pointer_ex(handle, distance, origin, recorder)?,
                            ),
                        })
                    }
                    _ => unreachable!(),
                }
            }
            "FindFirstFileW"
            | "FindFirstFileA"
            | "FindNextFileW"
            | "FindNextFileA"
            | "FindClose"
            | "GetFileAttributesExW"
            | "GetFileAttributesExA"
            | "GetFileAttributesW" => {
                let vfs = {
                    ctx.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .vfs_handle()
                };
                dispatch_vfs_query_symbol(&vfs, symbol, args, recorder)
            }
            "LoadLibraryA" | "LoadLibraryW" | "LoadLibraryExA" | "LoadLibraryExW"
            | "GetModuleHandleA" | "GetModuleHandleW" | "GetProcAddress" | "FreeLibrary"
            | "GetModuleFileNameA" | "GetModuleFileNameW" | "GetLastError" | "SetLastError" => {
                let loader = {
                    ctx.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .dynamic_loader_handle()
                };
                dispatch_dynamic_loader_symbol(&loader, symbol, args, recorder)
            }
            "BCryptGenRandom" => {
                let len = match args {
                    HleCallArgs::RandomBytesLen(n) => n,
                    _ => 32,
                };
                if len > MAX_DISPATCH_RANDOM_BYTES {
                    return Err(AlError::new(
                        ErrorKind::BudgetExhausted,
                        "hle::dispatch_shared",
                        format!("BCryptGenRandom len {len} exceeds {MAX_DISPATCH_RANDOM_BYTES} byte limit"),
                    ));
                }
                let bytes = bcrypt_gen_random_vec(len, recorder)?;
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bytes(bytes),
                })
            }
            "XAudio2Create" => {
                let id = {
                    ctx.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .alloc_id()
                };
                recorder.record_hle_call(
                    "xaudio2_9.dll",
                    "XAudio2Create",
                    HleCallDisposition::Handled,
                );
                let mut fields = BTreeMap::new();
                fields.insert("xaudio2_handle".to_owned(), TelemetryValue::U64(id));
                recorder.emit_event(
                    SubsystemDomain::Hle,
                    "hle.xaudio2_create",
                    None,
                    format!("XAudio2Create() -> handle={id}"),
                    fields,
                );
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::U64(id),
                })
            }
            "CreateIoCompletionPort"
            | "GetQueuedCompletionStatus"
            | "GetQueuedCompletionStatusEx"
            | "PostQueuedCompletionStatus"
            | "ReadFileOverlapped"
            | "ReadFileEx"
            | "CancelIoEx"
            | "CancelIo"
            | "GetOverlappedResult" => {
                let (async_io, vfs) = {
                    let guard = ctx
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    (guard.async_io_handle(), guard.vfs_handle())
                };
                dispatch_async_io_symbol(&async_io, &vfs, symbol, args, recorder)
            }
            "AddVectoredExceptionHandler" | "RemoveVectoredExceptionHandler" | "RaiseException" => {
                let veh = {
                    ctx.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .veh_handle()
                };
                dispatch_veh_symbol(&veh, dll, symbol, args, recorder)
            }
            "WSAStartup" | "WSACleanup" | "WSAGetLastError" | "WSASetLastError" | "socket"
            | "closesocket" | "bind" | "connect" | "getaddrinfo" | "freeaddrinfo" => {
                let winsock = {
                    ctx.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .winsock_handle()
                };
                dispatch_winsock_symbol(&winsock, symbol, args, recorder)
            }
            "CloseHandle" => {
                let h = match args {
                    HleCallArgs::Handle(h) => h,
                    HleCallArgs::FileHandle(fh) => fh.0,
                    _ => {
                        return Err(AlError::invalid_input(
                            "hle::dispatch_shared",
                            "CloseHandle requires HleCallArgs::Handle or FileHandle",
                        ));
                    }
                };
                let (vfs, threading, async_io) = {
                    let guard = ctx
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    (
                        guard.vfs_handle(),
                        guard.threading_handle(),
                        guard.async_io_handle(),
                    )
                };
                let ok = if vfs.close_handle(VfsHandle(h), recorder) {
                    async_io.on_vfs_handle_closed(VfsHandle(h), recorder);
                    true
                } else {
                    async_io.close_port(IoCompletionPortHandle(h), recorder)
                        || threading.close_handle(h, recorder)
                };
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::Bool(ok),
                })
            }
            "XInputGetState"
            | "XInputSetState"
            | "XInputGetCapabilities"
            | "GameInputCreate"
            | "GameInputGetCurrentReading" => {
                let input = {
                    ctx.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .input_handle()
                };
                dispatch_input_symbol(&input, symbol, args, recorder)
            }
            "CreateWindowExA" | "CreateWindowExW" | "ShowWindow" | "DestroyWindow"
            | "PeekMessageA" | "ResizeWindow" => {
                let window = {
                    ctx.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .window_handle()
                };
                dispatch_window_symbol(&window, symbol, args, recorder)
            }
            "QueryPerformanceCounter"
            | "QueryPerformanceFrequency"
            | "GetTickCount64"
            | "GetSystemInfo"
            | "GetNativeSystemInfo"
            | "GetLogicalProcessorInformationEx"
            | "GetCurrentProcessorNumberEx"
            | "QueryThreadCycleTime"
            | "GetSystemTimeAsFileTime"
            | "GetSystemTimePreciseAsFileTime"
            | "IsDebuggerPresent"
            | "OutputDebugStringA"
            | "OutputDebugStringW"
            | "GetCommandLineA"
            | "GetCommandLineW"
            | "GetEnvironmentVariableA"
            | "GetEnvironmentVariableW"
            | "FlushInstructionCache"
            | "RtlLookupFunctionEntry"
            | "GetCurrentProcessId"
            | "GetCurrentProcess"
            | "GetCurrentThread"
            | "CreateSemaphoreW"
            | "ReleaseSemaphore"
            | "XUserGetId"
            | "XGameSaveInitializeProvider"
            | "XGameSaveCreateContainer"
            | "XGameSaveWriteBlobData"
            | "XGameSaveReadBlobData"
            | "XGameSaveDeleteBlob"
            | "XGameSaveCloseContainer"
            | "XGameSaveCloseProvider" => {
                let sys = {
                    ctx.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .sys_services_handle()
                };
                dispatch_sys_services_symbol(&sys, symbol, args, recorder)
            }
            "XAsyncWait" => {
                let HleCallArgs::AsyncWait {
                    async_id,
                    timeout_ms,
                } = args
                else {
                    return Err(AlError::invalid_input(
                        "hle::dispatch_shared",
                        "XAsyncWait requires HleCallArgs::AsyncWait",
                    ));
                };
                let block = {
                    let guard = ctx
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard.lookup_async_block(async_id)?
                };
                let (lock, cv) = &*block;
                let deadline = checked_deadline_ms(timeout_ms);
                let mut g = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while matches!(g.status, XAsyncStatus::Pending) {
                    if timeout_ms == 0 {
                        break;
                    }
                    match deadline {
                        None => {
                            g = cv
                                .wait(g)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                        Some(dl) => {
                            let rem = dl.saturating_duration_since(Instant::now());
                            if rem.is_zero() {
                                break;
                            }
                            let (ng, tr) = cv
                                .wait_timeout(g, rem)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            g = ng;
                            if tr.timed_out() {
                                break;
                            }
                        }
                    }
                }
                let status = g.status;
                recorder.record_hle_call(
                    "xgameruntime.dll",
                    "XAsyncGetStatus",
                    HleCallDisposition::Handled,
                );
                Ok(HleCallOutcome {
                    disposition: HleCallDisposition::Handled,
                    value: HleCallValue::AsyncStatus(status),
                })
            }
            _ => {
                let mut ctx_guard = ctx
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match rhi_device {
                    Some(rhi_arc) => {
                        let mut rhi_guard = rhi_arc
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let rhi_opt = rhi_guard.as_mut().map(|d| d as &mut dyn GraphicsDevice);
                        Self::dispatch(&mut ctx_guard, rhi_opt, dll, symbol, args, recorder)
                    }
                    None => Self::dispatch(&mut ctx_guard, None, dll, symbol, args, recorder),
                }
            }
        }
    }
}

fn dispatch_winsock_symbol(
    winsock: &WinsockSandbox,
    symbol: &str,
    args: HleCallArgs,
    recorder: &FlightRecorder,
) -> Result<HleCallOutcome, AlError> {
    match symbol {
        "WSAStartup" => {
            let HleCallArgs::WsaStartup { requested_version } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch_winsock",
                    "WSAStartup requires HleCallArgs::WsaStartup",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::WsaData(winsock.wsa_startup(requested_version, recorder)),
            })
        }
        "WSACleanup" => Ok(HleCallOutcome {
            disposition: HleCallDisposition::Handled,
            value: HleCallValue::I32(winsock.wsa_cleanup(recorder)),
        }),
        "WSAGetLastError" => {
            recorder.record_hle_call("ws2_32.dll", "WSAGetLastError", HleCallDisposition::Handled);
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::I32(winsock.get_last_error()),
            })
        }
        "WSASetLastError" => {
            let HleCallArgs::WsaSetLastError { error } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch_winsock",
                    "WSASetLastError requires HleCallArgs::WsaSetLastError",
                ));
            };
            recorder.record_hle_call("ws2_32.dll", "WSASetLastError", HleCallDisposition::Handled);
            winsock.set_last_error(error);
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::Unit,
            })
        }
        "socket" => {
            let HleCallArgs::SocketCreate {
                af,
                sock_type,
                protocol,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch_winsock",
                    "socket requires HleCallArgs::SocketCreate",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U64(winsock.socket(af, sock_type, protocol, recorder)),
            })
        }
        "closesocket" => {
            let HleCallArgs::Handle(sock) = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch_winsock",
                    "closesocket requires HleCallArgs::Handle",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::I32(winsock.closesocket(sock, recorder)),
            })
        }
        "bind" => {
            let HleCallArgs::SocketAddr { sock, addr } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch_winsock",
                    "bind requires HleCallArgs::SocketAddr",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::I32(winsock.bind(sock, addr, recorder)),
            })
        }
        "connect" => {
            let HleCallArgs::SocketAddr { sock, addr } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch_winsock",
                    "connect requires HleCallArgs::SocketAddr",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::I32(winsock.connect(sock, addr, recorder)),
            })
        }
        "getaddrinfo" => {
            let HleCallArgs::GetAddrInfo {
                node,
                service,
                af_hint,
                sock_type_hint,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch_winsock",
                    "getaddrinfo requires HleCallArgs::GetAddrInfo",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::AddrInfoList(winsock.getaddrinfo(
                    node.as_deref(),
                    service.as_deref(),
                    af_hint,
                    sock_type_hint,
                    recorder,
                )),
            })
        }
        "freeaddrinfo" => {
            recorder.record_hle_call("ws2_32.dll", "freeaddrinfo", HleCallDisposition::Handled);
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::I32(WSA_SUCCESS),
            })
        }
        _ => unreachable!(),
    }
}

fn dispatch_input_symbol(
    input: &InputRuntime,
    symbol: &str,
    args: HleCallArgs,
    recorder: &FlightRecorder,
) -> Result<HleCallOutcome, AlError> {
    match symbol {
        "XInputGetState" => {
            let user_index = match args {
                HleCallArgs::XInputSlot { user_index, .. } => user_index,
                HleCallArgs::None => 0,
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "XInputGetState requires HleCallArgs::XInputSlot or None",
                    ));
                }
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::XInputStateResult(
                    input.xinput_get_state(user_index, recorder),
                ),
            })
        }
        "XInputSetState" => {
            let HleCallArgs::XInputSetState {
                user_index,
                left_motor,
                right_motor,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "XInputSetState requires HleCallArgs::XInputSetState",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::XInputVibrationResult(input.xinput_set_state(
                    user_index,
                    left_motor,
                    right_motor,
                    recorder,
                )),
            })
        }
        "XInputGetCapabilities" => {
            let (user_index, flags) = match args {
                HleCallArgs::XInputSlot { user_index, flags } => (user_index, flags),
                HleCallArgs::None => (0, 0),
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "XInputGetCapabilities requires HleCallArgs::XInputSlot or None",
                    ));
                }
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::XInputCapabilitiesResult(
                    input.xinput_get_capabilities(user_index, flags, recorder),
                ),
            })
        }
        "GameInputCreate" => {
            let handle = input.game_input_create(recorder);
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U64(handle),
            })
        }
        "GameInputGetCurrentReading" => {
            let user_index = match args {
                HleCallArgs::XInputSlot { user_index, .. } => user_index,
                HleCallArgs::None => 0,
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "GameInputGetCurrentReading requires HleCallArgs::XInputSlot or None",
                    ));
                }
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::GameInputReadingResult(
                    input.game_input_get_current_reading(user_index, recorder),
                ),
            })
        }
        _ => unreachable!(),
    }
}

fn dispatch_async_io_symbol(
    async_io: &AsyncIoManager,
    vfs: &VfsRouter,
    symbol: &str,
    args: HleCallArgs,
    recorder: &FlightRecorder,
) -> Result<HleCallOutcome, AlError> {
    match symbol {
        "CreateIoCompletionPort" => {
            let HleCallArgs::CreateIoCompletionPort {
                file_handle,
                existing_port,
                completion_key,
                concurrent_threads,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "CreateIoCompletionPort requires HleCallArgs::CreateIoCompletionPort",
                ));
            };
            let port = async_io.create_io_completion_port(
                vfs,
                file_handle,
                existing_port,
                completion_key,
                concurrent_threads,
                recorder,
            )?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::IoCompletionPort(port),
            })
        }
        "GetQueuedCompletionStatus" => {
            let HleCallArgs::GetQueuedCompletionStatus { port, timeout_ms } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "GetQueuedCompletionStatus requires HleCallArgs::GetQueuedCompletionStatus",
                ));
            };
            let pkt = async_io.get_queued_completion_status(port, timeout_ms, recorder)?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::QueuedCompletion(pkt),
            })
        }
        "GetQueuedCompletionStatusEx" => {
            let HleCallArgs::GetQueuedCompletionStatusEx {
                port,
                max_entries,
                timeout_ms,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "GetQueuedCompletionStatusEx requires HleCallArgs::GetQueuedCompletionStatusEx",
                ));
            };
            let pkts = async_io.get_queued_completion_status_ex(
                port,
                max_entries,
                timeout_ms,
                recorder,
            )?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::QueuedCompletionBatch(pkts),
            })
        }
        "PostQueuedCompletionStatus" => {
            let HleCallArgs::PostQueuedCompletionStatus {
                port,
                bytes_transferred,
                completion_key,
                overlapped_ptr,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "PostQueuedCompletionStatus requires HleCallArgs::PostQueuedCompletionStatus",
                ));
            };
            async_io.post_queued_completion_status(
                port,
                bytes_transferred,
                completion_key,
                overlapped_ptr,
                recorder,
            )?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::Bool(true),
            })
        }
        "ReadFileOverlapped" | "ReadFileEx" => {
            let HleCallArgs::ReadFileOverlapped {
                handle,
                offset,
                max_bytes,
                overlapped_ptr,
                event_handle,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "ReadFileOverlapped requires HleCallArgs::ReadFileOverlapped",
                ));
            };
            let req_id = async_io.read_file_overlapped(
                vfs,
                handle,
                offset,
                max_bytes,
                overlapped_ptr,
                event_handle,
                recorder,
            )?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::OverlappedRequest(req_id),
            })
        }
        "CancelIoEx" | "CancelIo" => {
            let HleCallArgs::CancelIoEx {
                handle,
                overlapped_ptr,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "CancelIoEx requires HleCallArgs::CancelIoEx",
                ));
            };
            let count = async_io.cancel_io_ex(handle, overlapped_ptr, recorder)?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U32(count),
            })
        }
        "GetOverlappedResult" => {
            let HleCallArgs::GetOverlappedResult {
                request_id,
                wait,
                timeout_ms,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "GetOverlappedResult requires HleCallArgs::GetOverlappedResult",
                ));
            };
            let res = async_io.get_overlapped_result(request_id, wait, timeout_ms, recorder)?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::OverlappedResult(res),
            })
        }
        _ => unreachable!(),
    }
}

fn dispatch_sys_services_symbol(
    sys: &SysServicesRuntime,
    symbol: &str,
    args: HleCallArgs,
    recorder: &FlightRecorder,
) -> Result<HleCallOutcome, AlError> {
    match symbol {
        "QueryPerformanceCounter" => Ok(HleCallOutcome {
            disposition: HleCallDisposition::Handled,
            value: HleCallValue::U64(sys.query_performance_counter(recorder)),
        }),
        "QueryPerformanceFrequency" => Ok(HleCallOutcome {
            disposition: HleCallDisposition::Handled,
            value: HleCallValue::U64(sys.query_performance_frequency(recorder)),
        }),
        "GetTickCount64" => Ok(HleCallOutcome {
            disposition: HleCallDisposition::Handled,
            value: HleCallValue::U64(sys.get_tick_count64(recorder)),
        }),
        "GetSystemInfo" | "GetNativeSystemInfo" => Ok(HleCallOutcome {
            disposition: HleCallDisposition::Handled,
            value: HleCallValue::SystemInfo(sys.get_system_info(recorder)),
        }),
        "GetLogicalProcessorInformationEx" => {
            let rel = match args {
                HleCallArgs::ProcessorTopologyRelation(r) => r,
                _ => LogicalProcessorRelation::ProcessorCore,
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::LogicalProcessorInfo(
                    sys.get_logical_processor_information_ex(rel, recorder),
                ),
            })
        }
        "GetSystemTimeAsFileTime" => Ok(HleCallOutcome {
            disposition: HleCallDisposition::Handled,
            value: HleCallValue::U64(sys.get_system_time_as_file_time(recorder)),
        }),
        "GetSystemTimePreciseAsFileTime" => Ok(HleCallOutcome {
            disposition: HleCallDisposition::Handled,
            value: HleCallValue::U64(sys.get_system_time_precise_as_file_time(recorder)),
        }),
        "GetCurrentProcessorNumberEx" => Ok(HleCallOutcome {
            disposition: HleCallDisposition::Handled,
            value: HleCallValue::ProcessorNumber(sys.get_current_processor_number_ex(recorder)),
        }),
        "QueryThreadCycleTime" => {
            let thread_handle = match args {
                HleCallArgs::Handle(h) => h,
                _ => u64::MAX - 1,
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U64(sys.query_thread_cycle_time(thread_handle, recorder)),
            })
        }
        "IsDebuggerPresent" => Ok(HleCallOutcome {
            disposition: HleCallDisposition::Handled,
            value: HleCallValue::Bool(sys.is_debugger_present(recorder)),
        }),
        "OutputDebugStringA" | "OutputDebugStringW" => {
            let msg = match args {
                HleCallArgs::DebugString { message } => message,
                _ => String::new(),
            };
            sys.output_debug_string(symbol == "OutputDebugStringW", &msg, recorder);
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::Unit,
            })
        }
        "GetCommandLineA" | "GetCommandLineW" => Ok(HleCallOutcome {
            disposition: HleCallDisposition::Handled,
            value: HleCallValue::OptionalString(Some(
                sys.get_command_line(symbol == "GetCommandLineW", recorder),
            )),
        }),
        "GetEnvironmentVariableA" | "GetEnvironmentVariableW" => {
            let HleCallArgs::EnvVarName { name } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "GetEnvironmentVariable requires HleCallArgs::EnvVarName",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::OptionalString(sys.get_environment_variable(
                    &name,
                    symbol == "GetEnvironmentVariableW",
                    recorder,
                )),
            })
        }
        "FlushInstructionCache" => {
            let (process, base_addr, size) = match args {
                HleCallArgs::FlushInstructionCache {
                    process,
                    base_addr,
                    size,
                } => (process, base_addr, size),
                _ => (u64::MAX, 0, 0),
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::Bool(
                    sys.flush_instruction_cache(process, base_addr, size, recorder),
                ),
            })
        }
        "RtlLookupFunctionEntry" => {
            let HleCallArgs::LookupFunctionEntry { control_pc } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "RtlLookupFunctionEntry requires HleCallArgs::LookupFunctionEntry",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::RuntimeFunctionEntry(
                    sys.rtl_lookup_function_entry(control_pc, recorder),
                ),
            })
        }
        "GetCurrentProcessId" => {
            recorder.record_hle_call(
                "KERNEL32.dll",
                "GetCurrentProcessId",
                HleCallDisposition::Handled,
            );
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U32(std::process::id()),
            })
        }
        "GetCurrentProcess" => {
            recorder.record_hle_call(
                "KERNEL32.dll",
                "GetCurrentProcess",
                HleCallDisposition::Handled,
            );
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U64(u64::MAX),
            })
        }
        "GetCurrentThread" => {
            recorder.record_hle_call(
                "KERNEL32.dll",
                "GetCurrentThread",
                HleCallDisposition::Handled,
            );
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U64(u64::MAX.wrapping_sub(1)),
            })
        }
        "CreateSemaphoreW" => {
            let (initial_count, maximum_count) = match args {
                HleCallArgs::CreateSemaphore {
                    initial_count,
                    maximum_count,
                } => (initial_count, maximum_count),
                _ => (0, 1),
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U64(sys.create_semaphore(
                    initial_count,
                    maximum_count,
                    recorder,
                )?),
            })
        }
        "ReleaseSemaphore" => {
            let HleCallArgs::ReleaseSemaphore {
                handle,
                release_count,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "ReleaseSemaphore requires HleCallArgs::ReleaseSemaphore",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::I32(sys.release_semaphore(handle, release_count, recorder)?),
            })
        }
        "XUserGetId" => Ok(HleCallOutcome {
            disposition: HleCallDisposition::Handled,
            value: HleCallValue::U64(sys.xuser_get_id(recorder)),
        }),
        "XGameSaveInitializeProvider" => {
            let HleCallArgs::StorageInitProvider { user_id, scid } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "XGameSaveInitializeProvider requires HleCallArgs::StorageInitProvider",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::StorageProvider(
                    sys.initialize_storage_provider(user_id, &scid, recorder)?,
                ),
            })
        }
        "XGameSaveCreateContainer" => {
            let HleCallArgs::StorageCreateContainer { provider, name } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "XGameSaveCreateContainer requires HleCallArgs::StorageCreateContainer",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::StorageContainer(
                    sys.create_container(provider, &name, recorder)?,
                ),
            })
        }
        "XGameSaveWriteBlobData" => {
            let HleCallArgs::StorageWriteBlob {
                container,
                blob_name,
                data,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "XGameSaveWriteBlobData requires HleCallArgs::StorageWriteBlob",
                ));
            };
            let written = sys.write_blob(container, &blob_name, &data, recorder)?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U64(written as u64),
            })
        }
        "XGameSaveReadBlobData" => {
            let HleCallArgs::StorageReadBlob {
                container,
                blob_name,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "XGameSaveReadBlobData requires HleCallArgs::StorageReadBlob",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::Bytes(sys.read_blob(container, &blob_name, recorder)?),
            })
        }
        "XGameSaveDeleteBlob" => {
            let HleCallArgs::StorageReadBlob {
                container,
                blob_name,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "XGameSaveDeleteBlob requires HleCallArgs::StorageReadBlob",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::Bool(sys.delete_blob(container, &blob_name, recorder)?),
            })
        }
        "XGameSaveCloseContainer" => {
            let HleCallArgs::StorageContainerHandle(container) = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "XGameSaveCloseContainer requires HleCallArgs::StorageContainerHandle",
                ));
            };
            sys.close_container(container, recorder)?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::Unit,
            })
        }
        "XGameSaveCloseProvider" => {
            let HleCallArgs::StorageProviderHandle(provider) = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "XGameSaveCloseProvider requires HleCallArgs::StorageProviderHandle",
                ));
            };
            sys.close_provider(provider, recorder)?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::Unit,
            })
        }
        _ => unreachable!(),
    }
}

fn dispatch_window_symbol(
    window: &WindowRuntime,
    symbol: &str,
    args: HleCallArgs,
    recorder: &FlightRecorder,
) -> Result<HleCallOutcome, AlError> {
    match symbol {
        "CreateWindowExA" | "CreateWindowExW" => {
            let desc = match args {
                HleCallArgs::CreateWindowEx(desc) => desc,
                HleCallArgs::None => CreateWindowDesc::default(),
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "CreateWindowExA/W requires HleCallArgs::CreateWindowEx or None",
                    ));
                }
            };
            let hwnd = window.create_window_ex(symbol == "CreateWindowExW", desc, recorder)?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::U64(hwnd),
            })
        }
        "ShowWindow" => {
            let (hwnd, cmd_show) = match args {
                HleCallArgs::ShowWindow { hwnd, cmd_show } => (hwnd, cmd_show),
                HleCallArgs::Handle(hwnd) => (hwnd, SW_SHOW),
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "ShowWindow requires HleCallArgs::ShowWindow or Handle",
                    ));
                }
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::Bool(window.show_window(hwnd, cmd_show, recorder)),
            })
        }
        "DestroyWindow" => {
            let HleCallArgs::Handle(hwnd) = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "DestroyWindow requires HleCallArgs::Handle",
                ));
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::Bool(window.destroy_window(hwnd, recorder)),
            })
        }
        "PeekMessageA" => {
            let (hwnd, msg_min, msg_max, remove_flags) = match args {
                HleCallArgs::PeekMessage {
                    hwnd,
                    msg_filter_min,
                    msg_filter_max,
                    remove_flags,
                } => (hwnd, msg_filter_min, msg_filter_max, remove_flags),
                HleCallArgs::Handle(hwnd) => (hwnd, 0, 0, PM_REMOVE),
                HleCallArgs::None => (0, 0, 0, PM_REMOVE),
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "PeekMessageA requires HleCallArgs::PeekMessage, Handle, or None",
                    ));
                }
            };
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::WindowMessage(window.peek_message_a(
                    hwnd,
                    msg_min,
                    msg_max,
                    remove_flags,
                    recorder,
                )),
            })
        }
        "ResizeWindow" => {
            let HleCallArgs::ResizeWindow {
                hwnd,
                width,
                height,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "ResizeWindow requires HleCallArgs::ResizeWindow",
                ));
            };
            let _ = window.resize_window(hwnd, width, height, recorder)?;
            Ok(HleCallOutcome {
                disposition: HleCallDisposition::Handled,
                value: HleCallValue::Bool(true),
            })
        }
        _ => unreachable!(),
    }
}

/// Simulated `GraphicsDevice` implementing the `al-rhi` trait seam for
/// M1 HLE bootstrap, device/queue creation verification, and lossless telemetry traces.
#[derive(Debug, Clone)]
pub struct SimulatedRhiDevice {
    caps: RhiCapabilities,
    budget: MemoryBudgetSnapshot,
    next_queue_id: u64,
    next_fence_id: u64,
    pub created_queues: Vec<CommandQueueDesc>,
    pub signaled_fences: Vec<(FenceHandle, u64)>,
}

impl SimulatedRhiDevice {
    /// Constructs a baseline-compliant Vulkan 1.3 simulated RHI device.
    #[must_use]
    pub fn vulkan_baseline(device_name: impl Into<String>, budget_bytes: u64) -> Self {
        Self {
            caps: RhiCapabilities {
                backend: BackendKind::Vulkan,
                device_name: device_name.into(),
                adapter_luid: [0x52, 0x45, 0x58, 0x53, 0, 0, 0, 1],
                vulkan: Some(VulkanCapabilities {
                    api_version_major: 1,
                    api_version_minor: 3,
                    descriptor_indexing: true,
                    update_after_bind: true,
                    partially_bound: true,
                    runtime_descriptor_array: true,
                    buffer_device_address: true,
                    push_descriptor: true,
                    timeline_semaphore: true,
                    memory_budget: true,
                    memory_priority: true,
                    pageable_device_local_memory: true,
                    ray_query: true,
                    ray_tracing_pipeline: true,
                    mesh_shader: true,
                    task_shader: true,
                    fragment_shading_rate: true,
                    depth_bounds: true,
                    sparse_binding: true,
                    sparse_residency_buffer: true,
                    sparse_residency_image_2d: true,
                    subgroup_size_control: true,
                    subgroup_size: 32,
                    min_subgroup_size: 32,
                    max_subgroup_size: 32,
                    push_constant_limit_bytes: 128,
                }),
                d3d12: None,
            },
            budget: MemoryBudgetSnapshot {
                used_bytes: budget_bytes / 4,
                budget_bytes,
                external_process_bytes: 0,
                timestamp_ns: 1,
            },
            next_queue_id: 1,
            next_fence_id: 1,
            created_queues: Vec::new(),
            signaled_fences: Vec::new(),
        }
    }

    /// Constructs a baseline-compliant D3D12 SM 6.6 reference simulated RHI device.
    #[must_use]
    pub fn d3d12_baseline(device_name: impl Into<String>, budget_bytes: u64) -> Self {
        Self {
            caps: RhiCapabilities {
                backend: BackendKind::D3D12,
                device_name: device_name.into(),
                adapter_luid: [0x52, 0x45, 0x58, 0x53, 0, 0, 0, 2],
                vulkan: None,
                d3d12: Some(D3D12Capabilities {
                    shader_model_major: 6,
                    shader_model_minor: 6,
                    resource_binding_tier: 3,
                    dxr_tier: 1,
                    enhanced_barriers: true,
                    gpu_upload_heap_supported: true,
                }),
            },
            budget: MemoryBudgetSnapshot {
                used_bytes: budget_bytes / 4,
                budget_bytes,
                external_process_bytes: 0,
                timestamp_ns: 1,
            },
            next_queue_id: 1,
            next_fence_id: 1,
            created_queues: Vec::new(),
            signaled_fences: Vec::new(),
        }
    }

    /// Updates live simulated VRAM usage to test closed-loop budget feedback.
    pub fn set_used_bytes(&mut self, used_bytes: u64) {
        self.budget.used_bytes = used_bytes;
    }
}

impl GraphicsDevice for SimulatedRhiDevice {
    fn backend_kind(&self) -> BackendKind {
        self.caps.backend
    }

    fn capabilities(&self) -> &RhiCapabilities {
        &self.caps
    }

    fn query_memory_budget(&self) -> Result<MemoryBudgetSnapshot, AlError> {
        Ok(self.budget)
    }

    fn create_command_queue(
        &mut self,
        desc: CommandQueueDesc,
    ) -> Result<CommandQueueHandle, AlError> {
        let id = self.next_queue_id;
        self.next_queue_id += 1;
        self.created_queues.push(desc);
        Ok(CommandQueueHandle(id))
    }

    fn create_fence(&mut self, _initial_value: u64) -> Result<FenceHandle, AlError> {
        let id = self.next_fence_id;
        self.next_fence_id += 1;
        Ok(FenceHandle(id))
    }

    fn signal_fence(&mut self, fence: FenceHandle, value: u64) -> Result<(), AlError> {
        self.signaled_fences.push((fence, value));
        Ok(())
    }
}

fn dispatch_vmem_symbol(
    vmem: &GuestVmemManager,
    dll: &str,
    symbol: &str,
    args: HleCallArgs,
    recorder: &FlightRecorder,
) -> Result<HleCallOutcome, AlError> {
    let val = match symbol {
        "VirtualAlloc" => {
            let (addr, size, alloc_type, protect) = match args {
                HleCallArgs::VirtualAlloc {
                    addr,
                    size,
                    alloc_type,
                    protect,
                } => (Some(addr), size, alloc_type, protect),
                HleCallArgs::Alloc { size, .. } => {
                    (None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                }
                _ => (None, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE),
            };
            let out = vmem.virtual_alloc(addr, size, alloc_type, protect)?;
            HleCallValue::U64(out)
        }
        "VirtualProtect" => {
            let HleCallArgs::VirtualProtect {
                addr,
                size,
                new_protect,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "VirtualProtect requires HleCallArgs::VirtualProtect",
                ));
            };
            let old = vmem.virtual_protect(addr, size, new_protect)?;
            HleCallValue::U32(old)
        }
        "VirtualFree" => {
            let (addr, size, free_type) = match args {
                HleCallArgs::VirtualFree {
                    addr,
                    size,
                    free_type,
                } => (addr, size, free_type),
                HleCallArgs::Free { addr } => (addr, 0, MEM_RELEASE),
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "VirtualFree requires HleCallArgs::VirtualFree or HleCallArgs::Free",
                    ))
                }
            };
            let freed = vmem.virtual_free(addr, size, free_type)?;
            HleCallValue::U64(freed)
        }
        "VirtualQuery" => {
            let HleCallArgs::VirtualQuery { addr } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "VirtualQuery requires HleCallArgs::VirtualQuery",
                ));
            };
            let mbi = vmem.virtual_query(addr)?;
            HleCallValue::MemoryBasicInfo(mbi)
        }
        "GetProcessHeap" => HleCallValue::U64(vmem.get_process_heap().0),
        "HeapCreate" => {
            let (options, initial_size, maximum_size) = match args {
                HleCallArgs::HeapCreate {
                    options,
                    initial_size,
                    maximum_size,
                } => (options, initial_size, maximum_size),
                _ => (0, 65_536, 0),
            };
            let handle = vmem.heap_create(options, initial_size, maximum_size)?;
            HleCallValue::U64(handle.0)
        }
        "HeapAlloc" => {
            let HleCallArgs::HeapAlloc { heap, flags, bytes } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "HeapAlloc requires HleCallArgs::HeapAlloc",
                ));
            };
            let ptr = vmem.heap_alloc(HeapHandle(heap), flags, bytes)?;
            HleCallValue::U64(ptr)
        }
        "HeapReAlloc" => {
            let HleCallArgs::HeapReAlloc {
                heap,
                flags,
                ptr,
                bytes,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "HeapReAlloc requires HleCallArgs::HeapReAlloc",
                ));
            };
            let new_ptr = vmem.heap_realloc(HeapHandle(heap), flags, ptr, bytes)?;
            HleCallValue::U64(new_ptr)
        }
        "HeapFree" => {
            let HleCallArgs::HeapFree { heap, flags, ptr } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "HeapFree requires HleCallArgs::HeapFree",
                ));
            };
            let ok = vmem.heap_free(HeapHandle(heap), flags, ptr)?;
            HleCallValue::Bool(ok)
        }
        "HeapDestroy" => {
            let HleCallArgs::HeapDestroy { heap } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch",
                    "HeapDestroy requires HleCallArgs::HeapDestroy",
                ));
            };
            let ok = vmem.heap_destroy(HeapHandle(heap))?;
            HleCallValue::Bool(ok)
        }
        _ => unreachable!(),
    };
    recorder.record_hle_call(dll, symbol, HleCallDisposition::Handled);
    Ok(HleCallOutcome {
        disposition: HleCallDisposition::Handled,
        value: val,
    })
}

fn dispatch_veh_symbol(
    veh: &VehManager,
    dll: &str,
    symbol: &str,
    args: HleCallArgs,
    recorder: &FlightRecorder,
) -> Result<HleCallOutcome, AlError> {
    let val = match symbol {
        "AddVectoredExceptionHandler" => {
            let (first, _handler_addr, default_disp) = match args {
                HleCallArgs::AddVectoredExceptionHandler {
                    first,
                    handler_addr,
                    default_disposition,
                } => (first, handler_addr, default_disposition),
                HleCallArgs::None => (0, 0, EXCEPTION_CONTINUE_SEARCH),
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "AddVectoredExceptionHandler requires HleCallArgs::AddVectoredExceptionHandler",
                    ));
                }
            };
            let handle = veh.add_vectored_exception_handler(
                first,
                Arc::new(move |_| {
                    if default_disp == EXCEPTION_CONTINUE_EXECUTION {
                        EXCEPTION_CONTINUE_EXECUTION
                    } else {
                        EXCEPTION_CONTINUE_SEARCH
                    }
                }),
            );
            HleCallValue::U64(handle.0)
        }
        "RemoveVectoredExceptionHandler" => {
            let handle = match args {
                HleCallArgs::RemoveVectoredExceptionHandler { handle }
                | HleCallArgs::Handle(handle) => VehHandle(handle),
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "RemoveVectoredExceptionHandler requires HleCallArgs::RemoveVectoredExceptionHandler or Handle",
                    ));
                }
            };
            HleCallValue::U32(veh.remove_vectored_exception_handler(handle))
        }
        "RaiseException" => {
            let (code, flags, exc_args) = match args {
                HleCallArgs::RaiseException { code, flags, args } => (code, flags, args),
                HleCallArgs::None => (0xE000_0001, 0, Vec::new()),
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch",
                        "RaiseException requires HleCallArgs::RaiseException",
                    ));
                }
            };
            let mut ctx = GuestContextRecord::default();
            let res = veh.raise_exception(code, flags, &exc_args, &mut ctx, Some(recorder))?;
            HleCallValue::I32(match res {
                VehDispatchResult::ContinueExecution { .. } => EXCEPTION_CONTINUE_EXECUTION,
                VehDispatchResult::ContinueSearch { .. }
                | VehDispatchResult::NestedRecursionGuarded { .. }
                | VehDispatchResult::NoncontinuableViolation { .. } => EXCEPTION_CONTINUE_SEARCH,
            })
        }
        _ => unreachable!(),
    };
    recorder.record_hle_call(dll, symbol, HleCallDisposition::Handled);
    Ok(HleCallOutcome {
        disposition: HleCallDisposition::Handled,
        value: val,
    })
}

fn dispatch_dynamic_loader_symbol(
    loader: &DynamicModuleRegistry,
    symbol: &str,
    args: HleCallArgs,
    recorder: &FlightRecorder,
) -> Result<HleCallOutcome, AlError> {
    let value = match symbol {
        "LoadLibraryA" | "LoadLibraryW" | "LoadLibraryExA" | "LoadLibraryExW" => {
            let HleCallArgs::ModuleName { name } = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch_loader",
                    "LoadLibrary requires HleCallArgs::ModuleName",
                ));
            };
            let wide = symbol.ends_with('W');
            HleCallValue::ModuleResult(loader.load_library(
                name.as_deref().unwrap_or(""),
                wide,
                recorder,
            ))
        }
        "GetModuleHandleA" | "GetModuleHandleW" => {
            let wide = symbol.ends_with('W');
            let name_opt = match args {
                HleCallArgs::ModuleName { name } => name,
                HleCallArgs::None => None,
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch_loader",
                        "GetModuleHandle requires HleCallArgs::ModuleName or None",
                    ));
                }
            };
            HleCallValue::ModuleResult(loader.get_module_handle(
                name_opt.as_deref(),
                wide,
                recorder,
            ))
        }
        "GetProcAddress" => {
            let HleCallArgs::GetProcAddress {
                hmodule,
                name,
                ordinal,
            } = args
            else {
                return Err(AlError::invalid_input(
                    "hle::dispatch_loader",
                    "GetProcAddress requires HleCallArgs::GetProcAddress",
                ));
            };
            let res = if let Some(ord) = ordinal {
                loader.get_proc_address(hmodule, ProcLookup::Ordinal(ord), recorder)
            } else {
                loader.get_proc_address(
                    hmodule,
                    ProcLookup::Name(name.as_deref().unwrap_or("")),
                    recorder,
                )
            };
            HleCallValue::ModuleResult(res)
        }
        "FreeLibrary" => {
            let hmod = match args {
                HleCallArgs::ModuleHandle(Some(h)) | HleCallArgs::Handle(h) => h,
                _ => 0,
            };
            HleCallValue::Bool(loader.free_library(hmod, recorder))
        }
        "GetModuleFileNameA" | "GetModuleFileNameW" => {
            let hmod = match args {
                HleCallArgs::ModuleHandle(h) => h,
                HleCallArgs::Handle(h) => Some(h),
                HleCallArgs::None => None,
                _ => None,
            };
            HleCallValue::ModulePathResult(loader.get_module_file_name(
                hmod,
                symbol.ends_with('W'),
                recorder,
            ))
        }
        "GetLastError" => {
            recorder.record_hle_call("KERNEL32.dll", "GetLastError", HleCallDisposition::Handled);
            HleCallValue::U32(loader.get_last_error())
        }
        "SetLastError" => {
            let code = match args {
                HleCallArgs::SetError(c) => c,
                _ => 0,
            };
            recorder.record_hle_call("KERNEL32.dll", "SetLastError", HleCallDisposition::Handled);
            loader.set_last_error(code);
            HleCallValue::Unit
        }
        _ => unreachable!(),
    };
    Ok(HleCallOutcome {
        disposition: HleCallDisposition::Handled,
        value,
    })
}

fn dispatch_vfs_query_symbol(
    vfs: &VfsRouter,
    symbol: &str,
    args: HleCallArgs,
    recorder: &FlightRecorder,
) -> Result<HleCallOutcome, AlError> {
    let value = match symbol {
        "FindFirstFileW" | "FindFirstFileA" => {
            let path = match args {
                HleCallArgs::PathQuery { path } | HleCallArgs::CreateFile { path } => path,
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch_vfs",
                        "FindFirstFile requires HleCallArgs::PathQuery",
                    ));
                }
            };
            validate_sandbox_guest_path(&path)?;
            HleCallValue::FindFirstResult(vfs.find_first_file(
                &path,
                symbol.ends_with('W'),
                recorder,
            )?)
        }
        "FindNextFileW" | "FindNextFileA" => {
            let HleCallArgs::FindHandle(h) = args else {
                return Err(AlError::invalid_input(
                    "hle::dispatch_vfs",
                    "FindNextFile requires HleCallArgs::FindHandle",
                ));
            };
            HleCallValue::FindNextResult(vfs.find_next_file(h, symbol.ends_with('W'), recorder)?)
        }
        "FindClose" => {
            let h = match args {
                HleCallArgs::FindHandle(fh) => fh,
                HleCallArgs::Handle(raw) => VfsFindHandle(raw),
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch_vfs",
                        "FindClose requires HleCallArgs::FindHandle",
                    ));
                }
            };
            HleCallValue::Bool(vfs.find_close(h, recorder))
        }
        "GetFileAttributesExW" | "GetFileAttributesExA" | "GetFileAttributesW" => {
            let path = match args {
                HleCallArgs::PathQuery { path } | HleCallArgs::CreateFile { path } => path,
                _ => {
                    return Err(AlError::invalid_input(
                        "hle::dispatch_vfs",
                        "GetFileAttributes requires HleCallArgs::PathQuery",
                    ));
                }
            };
            validate_sandbox_guest_path(&path)?;
            HleCallValue::FileAttributes(vfs.get_file_attributes_ex(
                &path,
                symbol.ends_with('W'),
                recorder,
            )?)
        }
        _ => unreachable!(),
    };
    Ok(HleCallOutcome {
        disposition: HleCallDisposition::Handled,
        value,
    })
}
