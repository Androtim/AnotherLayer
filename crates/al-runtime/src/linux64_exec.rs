//! Native Linux `x86_64` PE64 execution engine wired into [`super::execute_external_pe64_bytes`].
//!
//! Uses Rust's native `extern "win64"` calling convention on Linux `x86_64`, `linux_abi::GuestTeb`
//! (`gs:` TEB + minimal 64-bit PEB at `gs:[0x60]` + per-thread static TLS at `gs:[0x58]`),
//! strict `W^X` `mmap`/`mprotect`/`munmap` virtual memory, `SIGSEGV`/`SIGBUS` `PAGE_GUARD` + VEH
//! signal handling, and cross-platform `al-hle` / `al-rhi` bridges (`D3D12`, `DXGI`, `XAudio2`,
//! `GameInput`, `DirectStorage`, `USER32`/`wsi_presenter`, `KERNEL32`, `CRT`).

use super::x64_shared::{
    capture_present_png, collect_counter_stats, emit_counter_tail_jump, find_exec_slack_rva,
    format_guest_cmdline, is_direct_unwind_intrinsic, parse_ordinal_hint, read_cstr, read_wstr,
    run_tls_callbacks, sanitize_vmem_protect, to_wide_z, write_cstr_buf, write_wstr_buf,
    CounterSlot, LoopbackHostentStorage, Win64Hostent,
};
use super::{
    detect_host_cpu_features, is_known_crt_data_export, ExternalExecConfig, ExternalExecReport,
    ExternalPe64Inspection, ExternalSymbolBindingKind,
};
use crate::export_forwarder::{
    build_synthetic_hle_forward_dirs, get_module_debug_id as extract_module_debug_id,
    resolve_runtime_export, ExportLookupStart, GuestModuleExportRecord, HleExportLookup,
    ModuleDebugId, ResolvedRuntimeExport,
};
use crate::linux_abi::{
    call_win64_with_exit_guard, chkstk_stub_addr, clear_guest_veh_handlers,
    count_rwx_mappings_in_proc_maps, exit_current_guest_thread, is_guard_page_armed,
    linux_mprotect_range, register_guard_pages, register_guest_unhandled_filter,
    register_guest_veh, unregister_guard_pages, unregister_guest_veh, GuestCallOutcome, GuestPeb,
    GuestSignalBridge, GuestStaticTlsTemplate, GuestTeb, LinuxVmMapping, LinuxVmProt,
};
use crate::mapper::{ExecutableThunkArena, MappedPe64Image, PageProtection};
use crate::seh::{RuntimeFunctionEntry, SehUnwindTable};
use crate::seh_dispatch::{
    c_specific_handler_dispatch, context_bytes_to_unwind, rtl_capture_context,
    CSpecificHandlerOutcome, CaptureContextSnapshot, ExceptionDisposition, GuestMemAccess,
    HostCheckedMemory, ImagePdataGuard, ScopeFilterOutcome, ScopeTerminationOutcome, SehDispatcher,
    UnwindHandlerInvocation, Win64DispatcherContext, Win64ExceptionRecord, MAX_VALID_USER_ADDR,
    MIN_VALID_GUEST_ADDR, WIN64_CONTEXT_SIZE, WIN64_DISPATCHER_CONTEXT_SIZE,
};
use crate::seh_unwind::GuestMemReader;
use al_core::{
    build_info, AlError, ErrorKind, FlightRecorder, HleCallDisposition, ProvenanceMetadata,
    RunKind, SubsystemDomain, TelemetryValue,
};
use al_hle::win64_os_ext::xinput_ext::GuestThreadGuard;
use al_hle::{
    d3dcompiler::{
        hle_d3d_compile, hle_d3d_compile2, hle_d3d_compile_from_file, hle_d3d_create_blob,
        hle_d3d_reflect, D3dShaderMacro,
    },
    dstorage_get_factory_com, hle_d2d1_create_factory, hle_d3d11on12_create_device,
    hle_dwrite_create_factory, resolve_ordinal_symbol, AsyncIoManager, AudioInputComBridge,
    CreateWindowDesc, D3D12ComBridge, DStorageComBridge, GuestComObject, InputRuntime,
    IoCompletionPortHandle, LogicalProcessorRelation, SandboxSockAddr, SeekOrigin,
    SimulatedRhiDevice, SysServicesRuntime, ThreadingRuntime, VfsRouter, WindowRuntime,
    WinsockSandbox, AF_INET, AF_INET6, ERROR_SUCCESS, FILE_ATTRIBUTE_ARCHIVE,
    FILE_ATTRIBUTE_DIRECTORY, FLS_OUT_OF_INDEXES, INIT_ONCE_ASYNC, INIT_ONCE_INIT_FAILED,
    INVALID_SOCKET, SOCKET_ERROR, SW_MINIMIZE, SW_RESTORE, SW_SHOWMINIMIZED, TLS_OUT_OF_INDEXES,
    WAIT_FAILED, WSAEINVAL,
};
use al_loader::debug_exports::{parse_export_directory, ExportDirectory, ForwardedSymbol};
use al_loader::load_config::{parse_load_config, LoadConfig64, DEFAULT_SECURITY_COOKIE_64};
use al_loader::{
    apply_base_relocations, canonical_module_name, normalize_dll_name, parse_base_relocations,
    parse_static_tls, rewrite_amd_isa_in_mapped_image, scan_pdata_amd_isa, ImportSymbol, Pe64Image,
    TlsSlotManager,
};
use al_rhi::{
    drain_linux_virtual_hwnd_events, linux_virtual_hwnd_async_key_state,
    linux_virtual_hwnd_cursor_pos, linux_virtual_hwnd_key_down, register_linux_virtual_hwnd,
    resolve_cache_root, unregister_linux_virtual_hwnd, update_linux_virtual_hwnd_extent,
    update_linux_virtual_hwnd_title, GraphicsDevice, VirtualWindowEvent, VulkanDevice,
};
use al_shader::LocalShaderCache;
use std::alloc::{alloc, alloc_zeroed, dealloc, Layout};
use std::cell::{Cell, UnsafeCell};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::fs::{self, File, FileTimes, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PAGE_SIZE: usize = 4096;
const PROCESS_HEAP_HANDLE: u64 = 0x0000_0000_BEEF_0001;
const HLE_SYNTHETIC_HMOD_BASE: u64 = 0x0000_7FFE_4000_0000;
const STD_INPUT_SENTINEL: u64 = 0x0000_0000_0000_0010;
const STD_OUTPUT_SENTINEL: u64 = 0x0000_0000_0000_0011;
const STD_ERROR_SENTINEL: u64 = 0x0000_0000_0000_0012;
const INVALID_HANDLE_VAL: *mut c_void = (!0usize) as *mut c_void;

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_DECOMMIT: u32 = 0x4000;
const MEM_RELEASE: u32 = 0x8000;
const MEM_FREE: u32 = 0x1_0000;
const MEM_PRIVATE: u32 = 0x2_0000;
const MEM_IMAGE: u32 = 0x100_0000;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_GUARD: u32 = 0x100;

const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
const ERROR_NO_MORE_FILES: u32 = 18;
const ERROR_HANDLE_EOF: u32 = 38;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_PROC_NOT_FOUND: u32 = 127;
const ERROR_ALREADY_EXISTS: u32 = 183;
const ERROR_BAD_EXE_FORMAT: u32 = 193;
const ERROR_ENVVAR_NOT_FOUND: u32 = 203;
const ERROR_MORE_DATA: u32 = 234;
const WAIT_TIMEOUT_ERR: u32 = 258;
const STILL_ACTIVE: u32 = 259;
const ERROR_DIRECTORY: u32 = 267;
const ERROR_IO_PENDING_ERR: u32 = 997;
const ERROR_DLL_INIT_FAILED: u32 = 1114;

const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;

const DONT_RESOLVE_DLL_REFERENCES: u32 = 0x0000_0001;
const LOAD_LIBRARY_AS_DATAFILE: u32 = 0x0000_0002;
const LOAD_LIBRARY_AS_IMAGE_RESOURCE: u32 = 0x0000_0020;
const LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE: u32 = 0x0000_0040;
const IMAGE_FILE_DLL: u16 = 0x2000;

const FILE_TYPE_PIPE: u32 = 3;
const STATUS_SUCCESS: i32 = 0;
const STATUS_PENDING_NT: i32 = 0x0000_0103;
const STATUS_BUFFER_OVERFLOW_NT: i32 = 0x8000_0005u32 as i32;
const STATUS_NO_MORE_FILES_NT: i32 = 0x8000_0006u32 as i32;
const STATUS_INVALID_HANDLE_NT: i32 = 0xC000_0008u32 as i32;
const STATUS_INVALID_PARAMETER_NT: i32 = 0xC000_000Du32 as i32;
const STATUS_NO_SUCH_FILE_NT: i32 = 0xC000_000Fu32 as i32;
const STATUS_END_OF_FILE_NT: i32 = 0xC000_0011u32 as i32;
const STATUS_NOT_SUPPORTED_NT: i32 = 0xC000_00BBu32 as i32;
const STATUS_NOT_A_DIRECTORY_NT: i32 = 0xC000_0103u32 as i32;
const STATUS_UNSUCCESSFUL_NT: i32 = 0xC000_0001u32 as i32;

const WM_DESTROY: u32 = 0x0002;
const WM_CLOSE: u32 = 0x0010;
const WM_QUIT: u32 = 0x0012;
const WM_NCCREATE: u32 = 0x0081;
const WM_CREATE: u32 = 0x0001;
const WM_PAINT: u32 = 0x000F;
const WM_KEYDOWN: u32 = 0x0100;
const WM_KEYUP: u32 = 0x0101;
const WM_MOUSEWHEEL: u32 = 0x020A;
const WM_MOUSEHWHEEL: u32 = 0x020E;
const PM_REMOVE: u32 = 0x0001;
const WINDOWS_TO_UNIX_EPOCH_100NS: u64 = 116_444_736_000_000_000;

static EXEC_SERIAL_LOCK: Mutex<()> = Mutex::new(());
static ACTIVE_ENV: Mutex<Option<Arc<LinuxExecEnv>>> = Mutex::new(None);

struct ActiveGuestGuard(Arc<InputRuntime>);

impl Drop for ActiveGuestGuard {
    fn drop(&mut self) {
        self.0.shutdown_output();
        let old = ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        drop(old);
    }
}

thread_local! {
    static POSTED_QUIT: Cell<Option<u64>> = const { Cell::new(None) };
    static FLS_CALLBACKS_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static THREAD_DETACH_RAN: Cell<bool> = const { Cell::new(false) };
}

#[repr(C)]
#[derive(Default)]
struct MemoryBasicInformation {
    base_address: u64,
    allocation_base: u64,
    allocation_protect: u32,
    partition_id: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    type_: u32,
}

#[repr(C)]
struct Win64Msg {
    hwnd: u64,
    message: u32,
    _pad0: u32,
    w_param: u64,
    l_param: i64,
    time: u32,
    pt_x: i32,
    pt_y: i32,
    _pad1: u32,
}

#[repr(C)]
struct Win64CreateStruct {
    lp_create_params: u64,
    h_instance: u64,
    h_menu: u64,
    hwnd_parent: u64,
    cy: i32,
    cx: i32,
    y: i32,
    x: i32,
    style: i32,
    _pad0: u32,
    lpsz_name: u64,
    lpsz_class: u64,
    dw_ex_style: u32,
    _pad1: u32,
}

struct LinuxVmemRegion {
    mapping: LinuxVmMapping,
    alloc_protect: u32,
    per_page_committed: Vec<bool>,
    per_page_prot: Vec<LinuxVmProt>,
    per_page_guard: Vec<bool>,
}

struct LinuxFileMapping {
    max_size: usize,
    protect: LinuxVmProt,
    backing_file: Option<Arc<Mutex<LinuxOpenFile>>>,
}

struct LinuxMappedView {
    mapping: LinuxVmMapping,
    file: Option<Arc<Mutex<LinuxOpenFile>>>,
    file_offset: u64,
    view_len: usize,
    writable: bool,
}

struct LoadedGuestModule {
    base_addr: u64,
    image_size: u64,
    module_name: String,
    guest_path: String,
    sections: Vec<(u32, u32, PageProtection)>,
    entry_point_addr: Option<u64>,
    is_dll: bool,
    is_primary_exe: bool,
    dont_resolve: bool,
    ref_count: u32,
    export_record: Arc<GuestModuleExportRecord>,
    debug_id: Option<ModuleDebugId>,
    _mapped: Option<MappedPe64Image>,
    _thunk_arena: Option<ExecutableThunkArena>,
    _seh_table: Option<SehUnwindTable>,
    _pdata_guard: Option<ImagePdataGuard>,
}

struct LinuxHleLookup<'a> {
    env: &'a LinuxExecEnv,
}

impl HleExportLookup for LinuxHleLookup<'_> {
    fn has_synthetic_dll(&self, canonical_dll: &str) -> bool {
        self.env
            .synthetic_hmods
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(canonical_dll)
    }

    fn lookup_pre_emitted_thunk(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
        self.env.hle_thunk_exact_for(canonical_dll, symbol_name)
    }

    fn lookup_direct_export(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
        hle_target_addr_for(self.env, canonical_dll, symbol_name)
    }
}

fn synthetic_hle_forwarders() -> &'static BTreeMap<String, ExportDirectory> {
    static FORWARDERS: OnceLock<BTreeMap<String, ExportDirectory>> = OnceLock::new();
    FORWARDERS.get_or_init(build_synthetic_hle_forward_dirs)
}

struct CrtFdEntry {
    file: Arc<Mutex<LinuxOpenFile>>,
    win_handle: u64,
}

struct CrtStreamState {
    _iob_storage: Pin<Box<[u8; 64]>>,
    fd: i32,
    unget_buf: Vec<u8>,
    eof: bool,
    err: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CrtStat64 {
    st_dev: u32,
    st_ino: u16,
    st_mode: u16,
    st_nlink: i16,
    st_uid: i16,
    st_gid: i16,
    st_rdev: u32,
    st_size: i64,
    st_atime: i64,
    st_mtime: i64,
    st_ctime: i64,
}

const _: () = assert!(std::mem::size_of::<CrtStat64>() == 56);

struct HeapAllocEntry {
    ptr: NonNull<u8>,
    layout: Layout,
    requested_size: usize,
}

unsafe impl Send for HeapAllocEntry {}
unsafe impl Sync for HeapAllocEntry {}

struct LinuxDirEnumState {
    entries: Vec<al_hle::VfsDirEntry>,
    cursor: usize,
    pattern: Option<String>,
}

struct LinuxOpenFile {
    file: File,
    cursor: u64,
    host_path: PathBuf,
    delete_on_close: bool,
    dir_enum: Option<LinuxDirEnumState>,
}

struct LinuxPipeState {
    buffer: Mutex<VecDeque<u8>>,
}

struct LinuxToolhelpModuleEntry {
    base_addr: u64,
    base_size: u32,
    module_name: String,
    exe_path: String,
}

struct LinuxToolhelpSnapshot {
    entries: Vec<LinuxToolhelpModuleEntry>,
    cursor: usize,
}

struct LinuxFindState {
    entries: Vec<al_hle::VfsFindData>,
    cursor: usize,
}

struct ReentrantCritSecInner {
    owner_tid: u32,
    recursion: u32,
}

struct ReentrantCritSec {
    inner: Mutex<ReentrantCritSecInner>,
    cv: Condvar,
}

impl ReentrantCritSec {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(ReentrantCritSecInner {
                owner_tid: 0,
                recursion: 0,
            }),
            cv: Condvar::new(),
        })
    }

    fn enter_interruptible(&self, exiting: &AtomicBool) -> bool {
        let tid = GuestTeb::current_thread_id().max(1);
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while g.owner_tid != 0 && g.owner_tid != tid {
            if exiting.load(Ordering::Acquire) {
                return false;
            }
            g = self
                .cv
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        g.owner_tid = tid;
        g.recursion = g.recursion.saturating_add(1);
        true
    }

    fn enter(&self) {
        let tid = GuestTeb::current_thread_id().max(1);
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while g.owner_tid != 0 && g.owner_tid != tid {
            g = self
                .cv
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        g.owner_tid = tid;
        g.recursion = g.recursion.saturating_add(1);
    }

    fn wake_all(&self) {
        let _g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.cv.notify_all();
    }

    fn try_enter(&self) -> bool {
        let tid = GuestTeb::current_thread_id().max(1);
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.owner_tid == 0 || g.owner_tid == tid {
            g.owner_tid = tid;
            g.recursion = g.recursion.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn leave(&self) {
        let tid = GuestTeb::current_thread_id().max(1);
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.owner_tid == tid && g.recursion > 0 {
            g.recursion -= 1;
            if g.recursion == 0 {
                g.owner_tid = 0;
                self.cv.notify_one();
            }
        }
    }
}

struct CrtDataExports {
    commode: Box<i32>,
    fmode: Box<i32>,
    acmdln: Box<*const u8>,
    wcmdln: Box<*const u16>,
    argc: Box<i32>,
    argv: Box<*const *const u8>,
    wargv: Box<*const *const u16>,
    pgmptr: Box<*const u8>,
    wpgmptr: Box<*const u16>,
    environ: Box<*const *const u8>,
    wenviron: Box<*const *const u16>,
    iob: Box<[u8; 512]>,
    daylight: Box<i32>,
    dstbias: Box<i32>,
    timezone: Box<i32>,
    _tz_std: Pin<Box<[u8]>>,
    _tz_dst: Pin<Box<[u8]>>,
    tzname: Box<[*const u8; 2]>,
    errno_val: Box<i32>,
    doserrno_val: Box<u32>,
    _lconv_dot: Pin<Box<[u8]>>,
    _lconv_empty: Pin<Box<[u8]>>,
    lconv_buf: Pin<Box<[usize; 14]>>,
}

const HEAP_ALLOC_SHARDS: usize = 64;
const INVALID_GUEST_HOST_PATH: &str = "/__al_invalid_guest_path__";
static NEXT_SANDBOX_C_SEQ: AtomicU64 = AtomicU64::new(1);

#[inline]
fn heap_shard_index(addr: usize) -> usize {
    let mixed = addr ^ (addr >> 12) ^ (addr >> 20);
    mixed & (HEAP_ALLOC_SHARDS - 1)
}

type SuspendedResumeSignal = Arc<(Mutex<bool>, Condvar)>;

unsafe impl Send for CrtDataExports {}
unsafe impl Sync for CrtDataExports {}

struct LinuxExecEnv {
    recorder: FlightRecorder,
    live_gpu: bool,
    guest_base: u64,
    guest_size: u64,
    guest_entry_va: u64,
    guest_sections: Vec<(u32, u32, PageProtection)>,
    guest_exe_path: String,
    peb: Arc<GuestPeb>,
    tls_template: Option<GuestStaticTlsTemplate>,
    tls_callback_vas: Vec<u64>,
    cmdline_a: Pin<Box<[u8]>>,
    cmdline_w: Pin<Box<[u16]>>,
    _exe_w: Pin<Box<[u16]>>,
    argv_cstrs: Vec<Pin<Box<[u8]>>>,
    _argv_wstrs: Vec<Pin<Box<[u16]>>>,
    argv_ptrs: Mutex<Pin<Box<[usize]>>>,
    argv_w_ptrs: Mutex<Pin<Box<[usize]>>>,
    _env_cstrs: Vec<Pin<Box<[u8]>>>,
    _env_wstrs: Vec<Pin<Box<[u16]>>>,
    _env_ptrs_a: Pin<Box<[usize]>>,
    _env_ptrs_w: Pin<Box<[usize]>>,
    env_block_a: Pin<Box<[u8]>>,
    env_block_w: Pin<Box<[u16]>>,
    crt_data: CrtDataExports,
    next_handle: Arc<AtomicU64>,
    sys_services: Arc<SysServicesRuntime>,
    threading: Arc<ThreadingRuntime>,
    async_io: Arc<AsyncIoManager>,
    vfs: Arc<VfsRouter>,
    sandbox_c_root: Option<PathBuf>,
    guest_cwd: Mutex<String>,
    windows: Arc<WindowRuntime>,
    winsock: Arc<WinsockSandbox>,
    d3d12_com: Arc<D3D12ComBridge>,
    dstorage_com: Arc<DStorageComBridge>,
    audio_input_com: Arc<AudioInputComBridge>,
    input_runtime: Arc<InputRuntime>,
    vmem_regions: Mutex<BTreeMap<u64, LinuxVmemRegion>>,
    file_mappings: Mutex<BTreeMap<u64, LinuxFileMapping>>,
    mapped_views: Mutex<BTreeMap<u64, LinuxMappedView>>,
    crt_fds: Mutex<BTreeMap<i32, CrtFdEntry>>,
    crt_streams: Mutex<BTreeMap<usize, CrtStreamState>>,
    next_crt_fd: AtomicI32,
    next_luid_seq: AtomicU64,
    heap_allocs: Vec<Mutex<BTreeMap<usize, HeapAllocEntry>>>,
    custom_heaps: Mutex<BTreeSet<u64>>,
    files: Mutex<BTreeMap<u64, Arc<Mutex<LinuxOpenFile>>>>,
    named_pipes: Mutex<BTreeMap<u64, Arc<LinuxPipeState>>>,
    named_pipe_names: Mutex<BTreeMap<String, Arc<LinuxPipeState>>>,
    iocp_file_keys: Mutex<BTreeMap<u64, (IoCompletionPortHandle, u64)>>,
    toolhelp_snapshots: Mutex<BTreeMap<u64, LinuxToolhelpSnapshot>>,
    stack_guarantee: AtomicU32,
    find_handles: Mutex<BTreeMap<u64, LinuxFindState>>,
    crit_secs: Mutex<BTreeMap<u64, Arc<ReentrantCritSec>>>,
    window_classes: Mutex<BTreeMap<String, (u16, usize)>>,
    atom_to_wndproc: Mutex<BTreeMap<u16, usize>>,
    hwnd_procs: Mutex<BTreeMap<u64, usize>>,
    window_long_ptrs: Mutex<BTreeMap<(u64, i32), isize>>,
    dirty_paint_hwnds: Mutex<BTreeSet<u64>>,
    getenv_cache: Mutex<BTreeMap<String, Pin<Box<[u8]>>>>,
    tracked_hwnds: Mutex<Vec<u64>>,
    next_class_atom: AtomicU32,
    suspended_threads: Mutex<BTreeMap<u64, SuspendedResumeSignal>>,
    thread_os_tids: Mutex<BTreeMap<u64, u32>>,
    fiber_contexts: Mutex<BTreeMap<u64, Arc<LinuxFiberRuntime>>>,
    named_semaphores: Mutex<BTreeMap<String, u64>>,
    next_tp_work: AtomicU64,
    tp_works: Mutex<BTreeMap<usize, (u64, u64)>>,
    terminated_thread_exit_codes: Mutex<BTreeMap<u64, u32>>,
    active_workers: (Mutex<usize>, Condvar),
    seh_dispatch: Arc<SehDispatcher>,
    hle_thunks: Mutex<BTreeMap<(String, String), u64>>,
    synthetic_hmods: Mutex<BTreeMap<String, u64>>,
    hmod_to_canonical: Mutex<BTreeMap<u64, String>>,
    loaded_guest_modules: Mutex<BTreeMap<u64, LoadedGuestModule>>,
    loading_guest_dlls: Mutex<BTreeSet<String>>,
    guest_veh_handles: Mutex<Vec<usize>>,
    guest_onexit_callbacks: Mutex<Vec<usize>>,
    thread_local_atexit_cb: Mutex<usize>,
    guest_signal_handlers: Mutex<BTreeMap<i32, usize>>,
    counters: Mutex<Vec<CounterSlot>>,
    rand_seed: AtomicU32,
    dynamic_load_library_calls: AtomicU64,
    dynamic_get_proc_address_calls: AtomicU64,
    guest_exited: AtomicBool,
    guest_exit_code: AtomicU32,
    exit_via: Mutex<String>,
}

impl Drop for LinuxExecEnv {
    fn drop(&mut self) {
        let tracked = std::mem::take(
            &mut *self
                .tracked_hwnds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for hwnd in tracked {
            unregister_linux_virtual_hwnd(hwnd);
        }
        let regions = std::mem::take(
            &mut *self
                .vmem_regions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (base, reg) in regions {
            unregister_guard_pages(base, reg.mapping.size());
        }
        for shard in &self.heap_allocs {
            let allocs = std::mem::take(
                &mut *shard
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            for (_, entry) in allocs {
                // SAFETY: each entry was allocated with `std::alloc` using `entry.layout`.
                unsafe {
                    dealloc(entry.ptr.as_ptr(), entry.layout);
                }
            }
        }
        if let Some(ref c_root) = self.sandbox_c_root {
            let _ = fs::remove_dir_all(c_root);
        }
        clear_guest_veh_handlers();
    }
}

impl LinuxExecEnv {
    fn get_env() -> Option<Arc<Self>> {
        ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(Arc::clone)
    }

    fn heap_shard(
        &self,
        addr: usize,
    ) -> std::sync::MutexGuard<'_, BTreeMap<usize, HeapAllocEntry>> {
        self.heap_allocs[heap_shard_index(addr)]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn alloc_counter(
        &self,
        dll_name: &str,
        symbol_name: &str,
        kind: ExternalSymbolBindingKind,
    ) -> *const AtomicU64 {
        let mut list = self
            .counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let counter = Box::pin(AtomicU64::new(0));
        let ptr: *const AtomicU64 = &*counter;
        list.push(CounterSlot {
            dll_name: dll_name.to_owned(),
            symbol_name: symbol_name.to_owned(),
            kind,
            counter,
        });
        ptr
    }

    fn run_guest_onexit_callbacks(&self) {
        loop {
            let next_cb = self
                .guest_onexit_callbacks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pop();
            let Some(cb_addr) = next_cb else {
                break;
            };
            if cb_addr != 0 {
                // SAFETY: guest registered an `extern "win64" fn() -> i32` callback via `_onexit`/`atexit`.
                unsafe {
                    let f: unsafe extern "win64" fn() -> i32 = std::mem::transmute(cb_addr);
                    let _ = f();
                }
            }
        }
    }

    fn run_thread_local_atexit_callback(&self) {
        let cb = {
            let mut slot = self
                .thread_local_atexit_cb
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *slot)
        };
        if cb != 0 && !self.tls_callback_vas.contains(&(cb as u64)) {
            // SAFETY: guest registered an `extern "win64" fn(u64, u32, u64)` via `_register_thread_local_exe_atexit_callback`.
            unsafe {
                let f: unsafe extern "win64" fn(u64, u32, u64) = std::mem::transmute(cb);
                f(self.guest_base, 0, 0);
            }
        }
    }

    fn begin_exit(&self, code: u32, via: &str) -> bool {
        let is_first = !self.guest_exited.swap(true, Ordering::AcqRel);
        if is_first {
            self.guest_exit_code.store(code, Ordering::Release);
            *self
                .exit_via
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = via.to_owned();
        }
        // Every caller must see a closed output gate before invoking callbacks.
        self.input_runtime.shutdown_output();
        is_first
    }

    fn finish_main(&self, outcome: GuestCallOutcome) -> u32 {
        let _teardown_guard = PostExitTeardownGuard::enter();
        // Normal host context, including after a fault jump.
        let code = match outcome {
            GuestCallOutcome::Returned(code) => {
                if self.begin_exit(code, "EntryReturn") {
                    self.run_guest_onexit_callbacks();
                    self.run_thread_local_atexit_callback();
                    // SAFETY: The PE and its validated TLS callbacks remain mapped.
                    unsafe { run_tls_callbacks(&self.tls_callback_vas, self.guest_base, 0) };
                }
                self.wake_all_for_process_exit();
                code
            }
            GuestCallOutcome::ExitedViaJump(code) => {
                self.begin_exit(code, "SignalFault");
                self.wake_all_for_process_exit();
                code
            }
        };
        self.threading.cleanup_current_thread_tls_fls();
        code
    }

    fn wake_all_for_process_exit(&self) {
        let gates: Vec<_> = std::mem::take(
            &mut *self
                .suspended_threads
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
        .into_values()
        .collect();
        for gate in gates {
            let mut paused = gate
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *paused = false;
            gate.1.notify_all();
        }
        self.threading.signal_process_exit();
        self.async_io.signal_process_exit();
        let css: Vec<Arc<ReentrantCritSec>> = self
            .crit_secs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        for cs in css {
            cs.wake_all();
        }
    }

    fn record_exit_and_clean_env(env: Arc<Self>, code: u32, via: &str) {
        if !GuestThreadGuard::owns(&env.input_runtime) {
            return;
        }
        if env.begin_exit(code, via) {
            env.run_guest_onexit_callbacks();
            env.run_thread_local_atexit_callback();
            let cbs = env.tls_callback_vas.clone();
            let base = env.guest_base;
            // SAFETY: `cbs` are valid `PIMAGE_TLS_CALLBACK` addresses in the mapped PE64 image.
            unsafe {
                run_tls_callbacks(&cbs, base, 0);
            }
            env.wake_all_for_process_exit();
        }
    }

    fn hle_thunk_exact_for(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
        let resolved_sym = resolve_ordinal_symbol(canonical_dll, parse_ordinal_hint(symbol_name))
            .unwrap_or(symbol_name);
        self.hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(canonical_dll.to_owned(), resolved_sym.to_owned()))
            .copied()
    }

    fn snapshot_guest_export_records(&self) -> Vec<Arc<GuestModuleExportRecord>> {
        self.loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .map(|m| Arc::clone(&m.export_record))
            .collect()
    }

    fn hle_thunk_for(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
        let resolved_sym = resolve_ordinal_symbol(canonical_dll, parse_ordinal_hint(symbol_name))
            .unwrap_or(symbol_name);
        let map = self
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&addr) = map.get(&(canonical_dll.to_owned(), resolved_sym.to_owned())) {
            return Some(addr);
        }
        if canonical_dll == "kernelbase.dll" {
            return map
                .get(&("kernel32.dll".to_owned(), resolved_sym.to_owned()))
                .copied();
        }
        if canonical_dll == "wsock32.dll" {
            return map
                .get(&("ws2_32.dll".to_owned(), resolved_sym.to_owned()))
                .copied();
        }
        if canonical_dll == "vcruntime140_1.dll" {
            return map
                .get(&("vcruntime140.dll".to_owned(), resolved_sym.to_owned()))
                .copied();
        }
        if canonical_dll == "d3d12core.dll" {
            return map
                .get(&("d3d12.dll".to_owned(), resolved_sym.to_owned()))
                .copied();
        }
        None
    }
}

fn set_last_error(code: u32) {
    GuestTeb::set_current_last_error(code);
}

fn get_last_error() -> u32 {
    GuestTeb::current_last_error()
}

thread_local! {
    static IN_POST_EXIT_TEARDOWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct PostExitTeardownGuard {
    prev: bool,
}

impl PostExitTeardownGuard {
    fn enter() -> Self {
        let prev = IN_POST_EXIT_TEARDOWN.with(|c| c.replace(true));
        Self { prev }
    }
}

impl Drop for PostExitTeardownGuard {
    fn drop(&mut self) {
        IN_POST_EXIT_TEARDOWN.with(|c| c.set(self.prev));
    }
}

#[inline]
fn process_exit_code_if_exited(env: &LinuxExecEnv) -> Option<u32> {
    if IN_POST_EXIT_TEARDOWN.with(std::cell::Cell::get) {
        return None;
    }
    if env.guest_exited.load(Ordering::Acquire) {
        Some(env.guest_exit_code.load(Ordering::Acquire))
    } else {
        None
    }
}

fn io_err_to_win32(err: &std::io::Error) -> u32 {
    match err.kind() {
        std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
        std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
        std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
        _ => ERROR_INVALID_PARAMETER,
    }
}

/// Resolves case-mismatched Win32 paths on case-sensitive Linux filesystems (ext4/tmpfs)
/// while strictly refusing `..` parent traversal so security boundary checks stay intact.
fn resolve_case_insensitive_linux_path(candidate: PathBuf) -> PathBuf {
    use std::path::{Component, Path};
    if fs::symlink_metadata(&candidate).is_ok()
        || candidate
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return candidate;
    }
    let mut cur = PathBuf::new();
    let mut resolved_all = true;
    for comp in candidate.components() {
        match comp {
            Component::RootDir => cur.push(Component::RootDir),
            Component::CurDir => {}
            Component::Prefix(p) => cur.push(p.as_os_str()),
            Component::ParentDir => return candidate,
            Component::Normal(seg) => {
                if !resolved_all {
                    cur.push(seg);
                    continue;
                }
                let exact = cur.join(seg);
                if fs::symlink_metadata(&exact).is_ok() {
                    cur = exact;
                    continue;
                }
                let search_dir = if cur.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    cur.as_path()
                };
                let target = seg.to_string_lossy();
                let mut matched = None;
                if let Ok(entries) = fs::read_dir(search_dir) {
                    for entry in entries.flatten() {
                        if entry
                            .file_name()
                            .to_string_lossy()
                            .eq_ignore_ascii_case(&target)
                        {
                            matched = Some(entry.path());
                            break;
                        }
                    }
                }
                if let Some(m) = matched {
                    cur = m;
                } else {
                    cur.push(seg);
                    resolved_all = false;
                }
            }
        }
    }
    cur
}

enum NormalizedGuestPath {
    DeviceNull,
    Win32 {
        canonical: String,
        trailing_sep: bool,
    },
    Posix(String),
}

fn create_sandbox_c_root() -> std::io::Result<PathBuf> {
    let seq = NEXT_SANDBOX_C_SEQ.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!("al_win_c_{}_{}", std::process::id(), seq));
    for rel in [
        "Users/AnotherLayer/AppData/Roaming",
        "Users/AnotherLayer/AppData/Local/Temp",
        "Users/AnotherLayer/AppData/LocalLow",
        "Users/AnotherLayer/Documents",
        "Users/AnotherLayer/SavedData",
        "Users/AnotherLayer/Desktop",
        "Users/Public/Documents",
        "ProgramData",
        "Program Files",
        "Windows/System32",
        "Temp",
    ] {
        fs::create_dir_all(root.join(rel))?;
    }
    Ok(root)
}

fn split_win32_drive(path: &str) -> (char, Vec<&str>) {
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let drive = bytes[0].to_ascii_uppercase() as char;
        let parts = path[2..]
            .split(['\\', '/'])
            .filter(|seg| !seg.is_empty() && *seg != ".")
            .collect();
        (drive, parts)
    } else {
        ('C', Vec::new())
    }
}

fn push_posix_segments<'a>(parts: &mut Vec<&'a str>, raw: &'a str) -> Result<(), ()> {
    for seg in raw.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(());
                }
            }
            normal => parts.push(normal),
        }
    }
    Ok(())
}

fn normalize_guest_path(cwd: &str, raw: &str) -> Result<NormalizedGuestPath, ()> {
    let trimmed = raw.trim_end_matches('\0').trim();
    if trimmed.is_empty() {
        return Ok(if cwd.starts_with('/') {
            NormalizedGuestPath::Posix(cwd.to_owned())
        } else {
            NormalizedGuestPath::Win32 {
                canonical: cwd.to_owned(),
                trailing_sep: cwd.ends_with('\\'),
            }
        });
    }
    if trimmed.eq_ignore_ascii_case("NUL") || trimmed.eq_ignore_ascii_case("nul:") {
        return Ok(NormalizedGuestPath::DeviceNull);
    }
    let (had_nt_prefix, after_prefix) = if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix(r"\??\") {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix("//?/") {
        (true, rest)
    } else {
        (false, trimmed)
    };
    if after_prefix.starts_with(r"\\") || after_prefix.starts_with("//") {
        return Err(());
    }
    if had_nt_prefix
        && (after_prefix.starts_with("UNC\\")
            || after_prefix.starts_with("unc\\")
            || after_prefix.starts_with("UNC/")
            || after_prefix.starts_with("unc/"))
    {
        return Err(());
    }
    // Preserve explicit host POSIX paths (e.g., `--path /tmp/proj`), including when a Win64
    // runtime normalizes slashes and prepends `\\?\` (`\\?\\tmp\proj` or `//?//tmp/proj`).
    let is_explicit_posix = (!had_nt_prefix && after_prefix.starts_with('/'))
        || (had_nt_prefix && after_prefix.starts_with(['\\', '/']))
        || (cwd.starts_with('/') && after_prefix.starts_with('\\'));
    if is_explicit_posix {
        let mut posix_parts: Vec<&str> = Vec::new();
        push_posix_segments(&mut posix_parts, after_prefix)?;
        return Ok(NormalizedGuestPath::Posix(format!(
            "/{}",
            posix_parts.join("/")
        )));
    }

    let bytes = after_prefix.as_bytes();
    let has_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    if !has_drive
        && !had_nt_prefix
        && !after_prefix.starts_with(['\\', '/'])
        && cwd.starts_with('/')
    {
        let mut posix_parts: Vec<&str> = cwd
            .split('/')
            .filter(|seg| !seg.is_empty() && *seg != ".")
            .collect();
        push_posix_segments(&mut posix_parts, after_prefix)?;
        return Ok(NormalizedGuestPath::Posix(format!(
            "/{}",
            posix_parts.join("/")
        )));
    }

    let (drive, mut parts, rest): (char, Vec<&str>, &str) = if has_drive {
        let drv = bytes[0].to_ascii_uppercase() as char;
        let tail = &after_prefix[2..];
        if let Some(abs_tail) = tail.strip_prefix(['\\', '/']) {
            (drv, Vec::new(), abs_tail)
        } else if cwd.starts_with('/') {
            (drv, Vec::new(), tail)
        } else {
            let (cwd_drv, cwd_parts) = split_win32_drive(cwd);
            if cwd_drv == drv {
                (drv, cwd_parts, tail)
            } else {
                (drv, Vec::new(), tail)
            }
        }
    } else if let Some(abs_tail) = after_prefix.strip_prefix(['\\', '/']) {
        let (cwd_drv, _) = split_win32_drive(cwd);
        (cwd_drv, Vec::new(), abs_tail)
    } else {
        let (cwd_drv, cwd_parts) = split_win32_drive(cwd);
        (cwd_drv, cwd_parts, after_prefix)
    };

    let trailing_sep = (after_prefix.ends_with('\\') || after_prefix.ends_with('/'))
        && !matches!(
            rest.rsplit(['\\', '/']).find(|s| !s.is_empty()),
            Some("." | "..")
        );
    for seg in rest.split(['\\', '/']) {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(());
                }
            }
            normal => parts.push(normal),
        }
    }
    let canonical = if parts.is_empty() {
        format!("{drive}:\\")
    } else {
        format!("{drive}:\\{}", parts.join("\\"))
    };
    Ok(NormalizedGuestPath::Win32 {
        canonical,
        trailing_sep,
    })
}

fn current_guest_cwd(env: &LinuxExecEnv) -> String {
    env.guest_cwd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

fn resolve_normalized_to_host(env: &LinuxExecEnv, normalized: &NormalizedGuestPath) -> PathBuf {
    match normalized {
        NormalizedGuestPath::DeviceNull => PathBuf::from("/dev/null"),
        NormalizedGuestPath::Posix(posix) => {
            resolve_case_insensitive_linux_path(PathBuf::from(posix))
        }
        NormalizedGuestPath::Win32 { canonical, .. } => {
            if let Ok((_root, host_path)) = env.vfs.resolve_guest_path(canonical) {
                resolve_case_insensitive_linux_path(host_path)
            } else {
                PathBuf::from(INVALID_GUEST_HOST_PATH)
            }
        }
    }
}

fn resolve_linux_path(env: &LinuxExecEnv, raw: &str) -> PathBuf {
    let cwd = current_guest_cwd(env);
    match normalize_guest_path(&cwd, raw) {
        Ok(norm) => resolve_normalized_to_host(env, &norm),
        Err(()) => PathBuf::from(INVALID_GUEST_HOST_PATH),
    }
}

fn set_guest_cwd(env: &LinuxExecEnv, raw: &str) -> Result<(), u32> {
    let cwd = current_guest_cwd(env);
    let Ok(norm) = normalize_guest_path(&cwd, raw) else {
        return Err(ERROR_FILE_NOT_FOUND);
    };
    let host = resolve_normalized_to_host(env, &norm);
    if !host.is_dir() {
        return Err(ERROR_FILE_NOT_FOUND);
    }
    let next_cwd = match norm {
        NormalizedGuestPath::Win32 { canonical, .. } => canonical,
        NormalizedGuestPath::Posix(posix) => posix,
        NormalizedGuestPath::DeviceNull => return Err(ERROR_INVALID_PARAMETER),
    };
    *env.guest_cwd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = next_cwd;
    Ok(())
}

fn guest_temp_dir_str(env: Option<&LinuxExecEnv>) -> String {
    let raw = env
        .and_then(|e| {
            e.sys_services
                .peek_sandbox_env_var("TEMP")
                .or_else(|| e.sys_services.peek_sandbox_env_var("TMP"))
        })
        .unwrap_or_else(|| r"C:\Users\AnotherLayer\AppData\Local\Temp".to_owned());
    let mut normalized = raw.replace('/', "\\");
    if !normalized.ends_with('\\') {
        normalized.push('\\');
    }
    normalized
}

fn guest_full_path_str(env: &LinuxExecEnv, raw: &str) -> String {
    let cwd = current_guest_cwd(env);
    match normalize_guest_path(&cwd, raw) {
        Ok(NormalizedGuestPath::Win32 {
            mut canonical,
            trailing_sep,
        }) => {
            if trailing_sep && !canonical.ends_with('\\') {
                canonical.push('\\');
            }
            canonical
        }
        Ok(NormalizedGuestPath::Posix(posix)) => posix,
        Ok(NormalizedGuestPath::DeviceNull) => r"\\.\NUL".to_owned(),
        Err(()) => raw.to_owned(),
    }
}

fn metadata_to_win32_attrs(meta: &fs::Metadata) -> u32 {
    if meta.is_dir() {
        FILE_ATTRIBUTE_DIRECTORY
    } else {
        FILE_ATTRIBUTE_ARCHIVE
    }
}

fn system_time_to_filetime_100ns(ts: Option<SystemTime>) -> u64 {
    let dur = ts
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .unwrap_or_default();
    let ticks = (dur.as_secs().saturating_mul(10_000_000))
        .saturating_add(u64::from(dur.subsec_nanos() / 100));
    WINDOWS_TO_UNIX_EPOCH_100NS.saturating_add(ticks)
}

fn filetime_100ns_to_system_time(ft: u64) -> Option<SystemTime> {
    if ft == 0 || ft < WINDOWS_TO_UNIX_EPOCH_100NS {
        return None;
    }
    let delta_100ns = ft - WINDOWS_TO_UNIX_EPOCH_100NS;
    let secs = delta_100ns / 10_000_000;
    let nanos = ((delta_100ns % 10_000_000) * 100) as u32;
    UNIX_EPOCH.checked_add(Duration::new(secs, nanos))
}

fn wildcard_match(pattern: &str, name: &str) -> bool {
    if pattern == "*" || pattern == "*.*" {
        return true;
    }
    let pat: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let txt: Vec<char> = name.to_ascii_lowercase().chars().collect();
    let (mut pi, mut ti, mut star, mut match_ti) = (0usize, 0usize, None, 0usize);
    while ti < txt.len() {
        if pi < pat.len() && (pat[pi] == '?' || pat[pi] == txt[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == '*' {
            star = Some(pi);
            pi += 1;
            match_ti = ti;
        } else if let Some(s) = star {
            pi = s + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == '*' {
        pi += 1;
    }
    pi == pat.len()
}

// ---- Module / Loader / Process / Environment HLE Hooks ----

fn split_module_query_name(raw_name: &str) -> (&str, bool, bool) {
    let trimmed = raw_name.trim();
    let has_dir = trimmed.contains('\\')
        || trimmed.contains('/')
        || (trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':');
    let basename = trimmed.rsplit(['\\', '/']).next().unwrap_or(trimmed).trim();
    let lower = trimmed.replace('/', "\\").to_ascii_lowercase();
    let is_sys_dir = lower.starts_with(r"c:\windows\system32\")
        || lower.starts_with(r"c:\windows\syswow64\")
        || lower.starts_with(r"\windows\system32\")
        || lower.starts_with(r"windows\system32\");
    (basename, has_dir, is_sys_dir)
}

fn format_primary_guest_exe_path(env: &LinuxExecEnv) -> String {
    if env.guest_exe_path.starts_with('/') {
        let fname = Path::new(&env.guest_exe_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("guest.exe");
        format!("T:\\{fname}")
    } else if !env.guest_exe_path.contains('\\') && !env.guest_exe_path.contains(':') {
        format!("T:\\{}", env.guest_exe_path)
    } else {
        env.guest_exe_path.clone()
    }
}

fn find_loaded_guest_handle(env: &LinuxExecEnv, raw_name: &str, bump_ref: bool) -> Option<u64> {
    let trimmed = raw_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let raw_lower = trimmed.replace('/', "\\").to_ascii_lowercase();
    let (basename, has_dir, is_sys_dir) = split_module_query_name(trimmed);
    let base_lower = basename.to_ascii_lowercase();
    let norm_base = normalize_dll_name(basename);

    let mut mods = env
        .loaded_guest_modules
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let matched_base = mods
        .iter()
        .find(|(_, m)| {
            if m.guest_path.replace('/', "\\").to_ascii_lowercase() == raw_lower {
                return true;
            }
            if !has_dir || is_sys_dir {
                let m_lower = m.module_name.to_ascii_lowercase();
                if m_lower == base_lower || normalize_dll_name(&m_lower) == norm_base {
                    return true;
                }
                if let Some(ref exp) = m.export_record.exports {
                    if !exp.dll_name.is_empty()
                        && (exp.dll_name.to_ascii_lowercase() == base_lower
                            || normalize_dll_name(&exp.dll_name) == norm_base)
                    {
                        return true;
                    }
                }
            }
            false
        })
        .map(|(&base, _)| base)?;
    if bump_ref {
        if let Some(m) = mods.get_mut(&matched_base) {
            if !m.is_primary_exe {
                m.ref_count = m.ref_count.saturating_add(1);
            }
        }
    }
    Some(matched_base)
}

fn find_synthetic_hmod_handle(env: &LinuxExecEnv, raw_name: &str) -> Option<u64> {
    let (basename, has_dir, is_sys_dir) = split_module_query_name(raw_name);
    if basename.is_empty() || (has_dir && !is_sys_dir) {
        return None;
    }
    let canonical = canonical_module_name(basename);
    env.synthetic_hmods
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&canonical)
        .copied()
}

fn find_guest_module_by_address(env: &LinuxExecEnv, addr: u64, bump_ref: bool) -> Option<u64> {
    if addr >= env.guest_base && addr < env.guest_base.saturating_add(env.guest_size) {
        return Some(env.guest_base);
    }
    let mut mods = env
        .loaded_guest_modules
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let matched = mods
        .iter()
        .find(|(_, m)| addr >= m.base_addr && addr < m.base_addr.saturating_add(m.image_size))
        .map(|(&base, _)| base)?;
    if bump_ref {
        if let Some(m) = mods.get_mut(&matched) {
            if !m.is_primary_exe {
                m.ref_count = m.ref_count.saturating_add(1);
            }
        }
    }
    Some(matched)
}

/// Returns the privacy-safe CodeView [`ModuleDebugId`] (PDB basename only) for a loaded
/// guest PE64 module handle (`NULL` targets the primary guest executable).
#[allow(dead_code)]
fn get_module_debug_id(env: &LinuxExecEnv, h_module: *mut c_void) -> Option<ModuleDebugId> {
    let base = if h_module.is_null() {
        env.guest_base
    } else {
        h_module as usize as u64
    };
    env.loaded_guest_modules
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&base)
        .and_then(|m| m.debug_id.clone())
}

fn dll_file_candidates(raw_name: &str, basename: &str) -> Vec<String> {
    let trimmed = raw_name.trim();
    if let Some(stripped) = trimmed.strip_suffix('.') {
        vec![stripped.to_owned()]
    } else if !basename.contains('.') {
        vec![format!("{trimmed}.dll"), trimmed.to_owned()]
    } else {
        vec![trimmed.to_owned()]
    }
}

fn find_guest_dll_on_disk(env: &LinuxExecEnv, raw_name: &str) -> Option<(String, PathBuf)> {
    let (basename, has_dir, _) = split_module_query_name(raw_name);
    if basename.is_empty() {
        return None;
    }
    let candidates = dll_file_candidates(raw_name, basename);
    if has_dir {
        for cand in candidates {
            let host = resolve_linux_path(env, &cand);
            if host.is_file() {
                return Some((guest_full_path_str(env, &cand), host));
            }
        }
        return None;
    }

    let exe_dir = Path::new(&env.guest_exe_path)
        .parent()
        .filter(|p| p.is_dir())
        .map(PathBuf::from);
    let dll_dir = al_hle::win64_os_ext::default_os_ext()
        .bgfx_wgpu
        .dll_directory();

    for cand in candidates {
        if let Some(ref dir) = exe_dir {
            let host = resolve_case_insensitive_linux_path(dir.join(&cand));
            if host.is_file() {
                return Some((format!("T:\\{cand}"), host));
            }
        }
        let t_guest = format!("T:\\{cand}");
        let t_host = resolve_linux_path(env, &t_guest);
        if t_host.is_file() {
            return Some((guest_full_path_str(env, &t_guest), t_host));
        }
        if let Some(ref custom_dir) = dll_dir {
            let sep = if custom_dir.ends_with(['\\', '/']) {
                ""
            } else {
                "\\"
            };
            let guest = format!("{custom_dir}{sep}{cand}");
            let host = resolve_linux_path(env, &guest);
            if host.is_file() {
                return Some((guest_full_path_str(env, &guest), host));
            }
        }
        let cwd_host = resolve_linux_path(env, &cand);
        if cwd_host.is_file() {
            return Some((guest_full_path_str(env, &cand), cwd_host));
        }
        for prefix in ["D:\\", "C:\\Windows\\System32\\", "C:\\Windows\\"] {
            let guest = format!("{prefix}{cand}");
            let host = resolve_linux_path(env, &guest);
            if host.is_file() {
                return Some((guest_full_path_str(env, &guest), host));
            }
        }
    }
    None
}

fn resolve_import_address_for_linux(
    env: &LinuxExecEnv,
    desc_dll_name: &str,
    sym_name: &str,
    thunk_arena: &mut ExecutableThunkArena,
    allow_guest_load: bool,
) -> Result<(u64, bool), String> {
    let canonical = canonical_module_name(desc_dll_name);
    if is_known_crt_data_export(&canonical, sym_name) {
        if let Some(data_addr) = hle_crt_data_addr_for(env, sym_name) {
            return Ok((data_addr, true));
        }
    }
    if let Some(hle_addr) = env.hle_thunk_for(&canonical, sym_name) {
        return Ok((hle_addr, false));
    }
    if let Some(target) = hle_target_addr_for(env, &canonical, sym_name) {
        if is_direct_unwind_intrinsic(sym_name) {
            return Ok((target, false));
        }
        let ctr = env.alloc_counter(
            desc_dll_name,
            sym_name,
            ExternalSymbolBindingKind::HleIntercepted,
        );
        let addr = emit_counter_tail_jump(thunk_arena, ctr, target)
            .map_err(|e| format!("thunk emission failed for `{desc_dll_name}!{sym_name}`: {e}"))?;
        env.hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert((canonical, sym_name.to_owned()), addr);
        return Ok((addr, false));
    }

    let query = if let Some(ord_str) = sym_name.strip_prefix('#') {
        if let Ok(ord) = ord_str.trim().parse::<u16>() {
            ForwardedSymbol::Ordinal(ord)
        } else {
            ForwardedSymbol::Name(sym_name.to_owned())
        }
    } else {
        ForwardedSymbol::Name(sym_name.to_owned())
    };

    let hle_lookup = LinuxHleLookup { env };
    if hle_lookup.has_synthetic_dll(&canonical) {
        if let Ok(resolved) = resolve_runtime_export(
            ExportLookupStart::SyntheticHle(&canonical),
            &query,
            &env.snapshot_guest_export_records(),
            synthetic_hle_forwarders(),
            &hle_lookup,
        ) {
            return Ok((resolved.address(), false));
        }
    }

    let mut guest_records = env.snapshot_guest_export_records();
    let mut guest_rec = crate::export_forwarder::find_guest_module(&guest_records, desc_dll_name);
    if guest_rec.is_none() && allow_guest_load {
        let loaded = load_library_common(env, desc_dll_name, false, 0);
        if !loaded.is_null() {
            guest_records = env.snapshot_guest_export_records();
            guest_rec = crate::export_forwarder::find_guest_module(&guest_records, desc_dll_name);
        }
    }
    if let Some(rec) = guest_rec {
        if let Ok(resolved) = resolve_runtime_export(
            ExportLookupStart::Guest(rec),
            &query,
            &guest_records,
            synthetic_hle_forwarders(),
            &hle_lookup,
        ) {
            return Ok((resolved.address(), false));
        }
    }

    Err(format!("{desc_dll_name}!{sym_name}"))
}

fn bind_guest_dll_imports(
    env: &LinuxExecEnv,
    pe: &Pe64Image,
    mapped: &mut MappedPe64Image,
) -> Result<Option<ExecutableThunkArena>, u32> {
    if pe.imports.is_empty() {
        return Ok(None);
    }
    let total_iat: usize = pe.imports.iter().map(|d| d.symbols.len()).sum();
    if total_iat == 0 {
        return Ok(None);
    }
    let mut thunk_arena = ExecutableThunkArena::new(((total_iat + 8) * 48).max(4096))
        .map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
    {
        let mapped_slice = mapped.as_mut_slice().map_err(|_| ERROR_INVALID_PARAMETER)?;
        for desc in &pe.imports {
            if desc.first_thunk_rva == 0 && !desc.symbols.is_empty() {
                return Err(ERROR_BAD_EXE_FORMAT);
            }
            for (sym_idx, sym) in desc.symbols.iter().enumerate() {
                let sym_name = match sym {
                    ImportSymbol::ByName { name, .. } => name.clone(),
                    ImportSymbol::ByOrdinal(ord) => resolve_ordinal_symbol(&desc.dll_name, *ord)
                        .map_or_else(|| format!("#{ord}"), str::to_owned),
                };
                let slot_rva = desc.first_thunk_rva.saturating_add((sym_idx as u32) * 8);
                let slot_off = slot_rva as usize;
                let slot_dst = mapped_slice
                    .get_mut(slot_off..slot_off + 8)
                    .ok_or(ERROR_BAD_EXE_FORMAT)?;
                let (addr, _) = resolve_import_address_for_linux(
                    env,
                    &desc.dll_name,
                    &sym_name,
                    &mut thunk_arena,
                    true,
                )
                .map_err(|_| ERROR_PROC_NOT_FOUND)?;
                slot_dst.copy_from_slice(&addr.to_le_bytes());
            }
        }
    }
    thunk_arena
        .finalize_rx()
        .map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
    Ok(Some(thunk_arena))
}

const SECURITY_COOKIE_MASK_48: u64 = 0x0000_FFFF_FFFF_FFFF;

fn generate_security_cookie_64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let mut cookie = z & SECURITY_COOKIE_MASK_48;
    if cookie == 0 || cookie == DEFAULT_SECURITY_COOKIE_64 {
        cookie = (cookie ^ 0x0000_5A5A_A5A5_1337) & SECURITY_COOKIE_MASK_48;
    }
    cookie
}

/// Initializes a PE64 image's MSVC `/GS` `SecurityCookie` slot when present, writable,
/// within bounds, and currently holding `0` or `DEFAULT_SECURITY_COOKIE_64`.
///
/// Matches Windows `LdrpInitSecurityCookie`: writes only the 8-byte cookie slot itself
/// (preserving top 16 zero bits per MSVC x64 convention) and respects
/// `IMAGE_GUARD_SECURITY_COOKIE_UNUSED`.
fn init_security_cookie_if_default(
    pe: &Pe64Image,
    lc: &LoadConfig64,
    mapped_image: &mut [u8],
    actual_base: u64,
) -> Option<u64> {
    if !lc.uses_security_cookie() {
        return None;
    }
    let cookie_rva_u64 = lc.security_cookie_rva(pe.optional.image_base)?;
    let cookie_rva = usize::try_from(cookie_rva_u64).ok()?;
    let cookie_end = cookie_rva.checked_add(8)?;
    if cookie_end > mapped_image.len() {
        return None;
    }
    let in_writable_section = pe.sections.iter().any(|sec| {
        let sec_start = sec.virtual_address as usize;
        let sec_end = sec_start.saturating_add(sec.mapped_span() as usize);
        PageProtection::from_section_characteristics(sec.characteristics)
            == PageProtection::ReadWrite
            && cookie_rva >= sec_start
            && cookie_end <= sec_end
    });
    if !in_writable_section {
        return None;
    }

    let slot = mapped_image.get_mut(cookie_rva..cookie_end)?;
    let current = u64::from_le_bytes(slot.try_into().ok()?);
    if current != 0 && current != DEFAULT_SECURITY_COOKIE_64 {
        return None;
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u64, |d| d.as_nanos() as u64);
    let seed = actual_base
        ^ cookie_rva_u64.rotate_left(17)
        ^ u64::from(pe.coff.time_date_stamp).rotate_left(33)
        ^ u64::from(std::process::id()).rotate_left(45)
        ^ nanos;
    let new_cookie = generate_security_cookie_64(seed);
    slot.copy_from_slice(&new_cookie.to_le_bytes());
    Some(new_cookie)
}

fn init_pe64_security_cookie(
    pe: &Pe64Image,
    pe_bytes: &[u8],
    mapped: &mut MappedPe64Image,
) -> Option<u64> {
    let Ok(Some(lc)) = parse_load_config(pe, pe_bytes) else {
        return None;
    };
    let actual_base = mapped.base_addr();
    let Ok(slice) = mapped.as_mut_slice() else {
        return None;
    };
    init_security_cookie_if_default(pe, &lc, slice, actual_base)
}

fn load_guest_pe64_module(
    env: &LinuxExecEnv,
    pe_bytes: &[u8],
    guest_path: &str,
    flags: u32,
) -> Result<u64, u32> {
    let pe = Pe64Image::parse(pe_bytes).map_err(|_| ERROR_BAD_EXE_FORMAT)?;
    let mut mapped = MappedPe64Image::map_from_pe(pe_bytes, &pe, Some(&env.recorder))
        .map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
    let actual_base = mapped.base_addr();
    let is_datafile = (flags
        & (LOAD_LIBRARY_AS_DATAFILE
            | LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE
            | LOAD_LIBRARY_AS_IMAGE_RESOURCE))
        != 0;
    let dont_resolve = (flags & DONT_RESOLVE_DLL_REFERENCES) != 0;

    let reloc_table = parse_base_relocations(pe_bytes, &pe).map_err(|_| ERROR_BAD_EXE_FORMAT)?;
    {
        let slice = mapped.as_mut_slice().map_err(|_| ERROR_INVALID_PARAMETER)?;
        apply_base_relocations(
            slice,
            &reloc_table,
            pe.optional.image_base,
            actual_base,
            Some(&env.recorder),
        )
        .map_err(|_| ERROR_BAD_EXE_FORMAT)?;
    }

    if !is_datafile {
        let _ = init_pe64_security_cookie(&pe, pe_bytes, &mut mapped);
    }

    let thunk_arena = if !is_datafile && !dont_resolve {
        bind_guest_dll_imports(env, &pe, &mut mapped)?
    } else {
        None
    };

    let (seh_table, pdata_guard) = if !is_datafile {
        let pdata_scan = scan_pdata_amd_isa(pe_bytes, &pe, Some(&env.recorder))
            .map_err(|_| ERROR_BAD_EXE_FORMAT)?;
        if !pdata_scan.detected_sites.is_empty() {
            let trampoline_cursor = find_exec_slack_rva(&pe, mapped.as_slice());
            let slice = mapped.as_mut_slice().map_err(|_| ERROR_INVALID_PARAMETER)?;
            rewrite_amd_isa_in_mapped_image(
                slice,
                &pdata_scan,
                trampoline_cursor,
                Some(&env.recorder),
            )
            .map_err(|_| ERROR_BAD_EXE_FORMAT)?;
        }
        if pdata_scan.runtime_functions.is_empty() {
            (None, None)
        } else {
            let table = SehUnwindTable::register(
                actual_base,
                &pdata_scan.runtime_functions,
                Some(&env.recorder),
            )
            .map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
            let guard = env.seh_dispatch.register_image_guard(
                actual_base,
                u64::from(pe.optional.size_of_image),
                &pdata_scan.runtime_functions,
            );
            (Some(table), Some(guard))
        }
    } else {
        (None, None)
    };

    let exports = parse_export_directory(pe_bytes, &pe).map_err(|_| ERROR_BAD_EXE_FORMAT)?;
    let debug_id = extract_module_debug_id(pe_bytes, &pe);
    let sections = mapped
        .section_protections()
        .iter()
        .map(|s| (s.rva, s.mapped_bytes as u32, s.protection))
        .collect();
    mapped
        .finalize_wx_protections(Some(&env.recorder))
        .map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;

    let is_dll = (pe.coff.characteristics & IMAGE_FILE_DLL) != 0;
    let entry_point_addr = if !is_datafile && !dont_resolve && is_dll {
        mapped.entry_point_addr()
    } else {
        None
    };

    let module_name = Path::new(&guest_path.replace('\\', "/"))
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("guest.dll")
        .to_owned();
    let image_size = u64::from(pe.optional.size_of_image);
    let export_record = Arc::new(GuestModuleExportRecord {
        base_addr: actual_base,
        image_size,
        module_name: module_name.clone(),
        exports,
    });

    let has_rsrc = al_loader::resources::resource_directory(&pe).is_some();
    if has_rsrc {
        al_hle::win64_os_ext::default_os_ext()
            .kernel32_rsrc
            .register_pe_bytes(actual_base as usize, pe_bytes)
            .map_err(|_| ERROR_BAD_EXE_FORMAT)?;
    }

    env.loaded_guest_modules
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            actual_base,
            LoadedGuestModule {
                base_addr: actual_base,
                image_size,
                module_name,
                guest_path: guest_path.to_owned(),
                sections,
                entry_point_addr,
                is_dll,
                is_primary_exe: false,
                dont_resolve: is_datafile || dont_resolve,
                ref_count: 1,
                export_record,
                debug_id,
                _mapped: Some(mapped),
                _thunk_arena: thunk_arena,
                _seh_table: seh_table,
                _pdata_guard: pdata_guard,
            },
        );

    if let Some(ep) = entry_point_addr {
        // SAFETY: `ep` is the relocated, RX-finalized PE64 DLL entry point (`DllMain`).
        let ok = unsafe {
            let dll_main: unsafe extern "win64" fn(u64, u32, u64) -> i32 =
                std::mem::transmute(ep as usize);
            dll_main(actual_base, 1, 0)
        };
        if ok == 0 {
            if has_rsrc {
                al_hle::win64_os_ext::default_os_ext()
                    .kernel32_rsrc
                    .unregister_module(actual_base as usize);
            }
            env.loaded_guest_modules
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&actual_base);
            return Err(ERROR_DLL_INIT_FAILED);
        }
    }

    Ok(actual_base)
}

unsafe extern "win64" fn hle_get_module_handle_a(name: *const u8) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    if name.is_null() {
        set_last_error(0);
        return env.guest_base as usize as *mut c_void;
    }
    if let Some(s) = read_cstr(name) {
        if let Some(h) = find_loaded_guest_handle(&env, &s, false)
            .or_else(|| find_synthetic_hmod_handle(&env, &s))
        {
            set_last_error(0);
            return h as usize as *mut c_void;
        }
    }
    set_last_error(ERROR_MOD_NOT_FOUND);
    ptr::null_mut()
}

unsafe extern "win64" fn hle_get_module_handle_w(name: *const u16) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    if name.is_null() {
        set_last_error(0);
        return env.guest_base as usize as *mut c_void;
    }
    if let Some(s) = read_wstr(name) {
        if let Some(h) = find_loaded_guest_handle(&env, &s, false)
            .or_else(|| find_synthetic_hmod_handle(&env, &s))
        {
            set_last_error(0);
            return h as usize as *mut c_void;
        }
    }
    set_last_error(ERROR_MOD_NOT_FOUND);
    ptr::null_mut()
}

unsafe extern "win64" fn hle_get_module_handle_ex_a(
    flags: u32,
    name: *const u8,
    out_mod: *mut *mut c_void,
) -> i32 {
    if out_mod.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        *out_mod = ptr::null_mut();
        return 0;
    };
    let bump_ref = (flags & 0x2) == 0;
    if (flags & 0x4) != 0 {
        let addr = name as usize as u64;
        if let Some(base) = find_guest_module_by_address(&env, addr, bump_ref) {
            *out_mod = base as usize as *mut c_void;
            set_last_error(0);
            return 1;
        }
        *out_mod = ptr::null_mut();
        set_last_error(ERROR_MOD_NOT_FOUND);
        return 0;
    }
    if name.is_null() {
        *out_mod = env.guest_base as usize as *mut c_void;
        set_last_error(0);
        return 1;
    }
    if let Some(s) = read_cstr(name) {
        if let Some(h) = find_loaded_guest_handle(&env, &s, bump_ref)
            .or_else(|| find_synthetic_hmod_handle(&env, &s))
        {
            *out_mod = h as usize as *mut c_void;
            set_last_error(0);
            return 1;
        }
    }
    *out_mod = ptr::null_mut();
    set_last_error(ERROR_MOD_NOT_FOUND);
    0
}

unsafe extern "win64" fn hle_get_module_handle_ex_w(
    flags: u32,
    name: *const u16,
    out_mod: *mut *mut c_void,
) -> i32 {
    if out_mod.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        *out_mod = ptr::null_mut();
        return 0;
    };
    let bump_ref = (flags & 0x2) == 0;
    if (flags & 0x4) != 0 {
        let addr = name as usize as u64;
        if let Some(base) = find_guest_module_by_address(&env, addr, bump_ref) {
            *out_mod = base as usize as *mut c_void;
            set_last_error(0);
            return 1;
        }
        *out_mod = ptr::null_mut();
        set_last_error(ERROR_MOD_NOT_FOUND);
        return 0;
    }
    if name.is_null() {
        *out_mod = env.guest_base as usize as *mut c_void;
        set_last_error(0);
        return 1;
    }
    if let Some(s) = read_wstr(name) {
        if let Some(h) = find_loaded_guest_handle(&env, &s, bump_ref)
            .or_else(|| find_synthetic_hmod_handle(&env, &s))
        {
            *out_mod = h as usize as *mut c_void;
            set_last_error(0);
            return 1;
        }
    }
    *out_mod = ptr::null_mut();
    set_last_error(ERROR_MOD_NOT_FOUND);
    0
}

fn module_file_name_str(env: &LinuxExecEnv, h_module: *mut c_void) -> Option<String> {
    if h_module.is_null() || (h_module as usize as u64) == env.guest_base {
        Some(format_primary_guest_exe_path(env))
    } else if let Some(guest_path) = env
        .loaded_guest_modules
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_module as usize as u64))
        .map(|m| m.guest_path.clone())
    {
        Some(guest_path)
    } else {
        env.hmod_to_canonical
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(h_module as usize as u64))
            .cloned()
            .map(|canon| format!("C:\\Windows\\System32\\{canon}"))
    }
}

unsafe extern "win64" fn hle_get_module_file_name_a(
    h_module: *mut c_void,
    buf: *mut u8,
    size: u32,
) -> u32 {
    if size == 0 || buf.is_null() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let Some(text) = module_file_name_str(&env, h_module) else {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return 0;
    };
    let written = write_cstr_buf(buf, size as usize, &text);
    if text.len() >= size as usize {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return size;
    }
    set_last_error(0);
    written
}

unsafe extern "win64" fn hle_get_module_file_name_w(
    h_module: *mut c_void,
    buf: *mut u16,
    size: u32,
) -> u32 {
    if size == 0 || buf.is_null() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let Some(text) = module_file_name_str(&env, h_module) else {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return 0;
    };
    let needed = text.encode_utf16().count();
    let written = write_wstr_buf(buf, size as usize, &text);
    if needed >= size as usize {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return size;
    }
    set_last_error(0);
    written
}

fn load_library_common(env: &LinuxExecEnv, raw_name: &str, wide: bool, flags: u32) -> *mut c_void {
    env.dynamic_load_library_calls
        .fetch_add(1, Ordering::Relaxed);
    let trimmed = raw_name.trim();
    if trimmed.is_empty() {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return ptr::null_mut();
    }

    let api_sym = match (wide, flags != 0) {
        (true, true) => "LoadLibraryExW",
        (true, false) => "LoadLibraryW",
        (false, true) => "LoadLibraryExA",
        (false, false) => "LoadLibraryA",
    };

    if let Some(existing) = find_loaded_guest_handle(env, trimmed, true) {
        env.recorder
            .record_hle_call("KERNEL32.dll", api_sym, HleCallDisposition::Handled);
        set_last_error(0);
        return existing as usize as *mut c_void;
    }

    if let Some(syn) = find_synthetic_hmod_handle(env, trimmed) {
        env.recorder
            .record_hle_call("KERNEL32.dll", api_sym, HleCallDisposition::Handled);
        set_last_error(0);
        return syn as usize as *mut c_void;
    }

    if let Some((guest_path, host_path)) = find_guest_dll_on_disk(env, trimmed) {
        let guard_key = host_path.to_string_lossy().into_owned();
        {
            let mut loading = env
                .loading_guest_dlls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !loading.insert(guard_key.clone()) {
                set_last_error(ERROR_MOD_NOT_FOUND);
                return ptr::null_mut();
            }
        }
        let load_res = fs::read(&host_path)
            .map_err(|_| ERROR_MOD_NOT_FOUND)
            .and_then(|bytes| load_guest_pe64_module(env, &bytes, &guest_path, flags));
        env.loading_guest_dlls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&guard_key);
        match load_res {
            Ok(base_addr) => {
                env.recorder
                    .record_hle_call("KERNEL32.dll", api_sym, HleCallDisposition::Handled);
                set_last_error(0);
                return base_addr as usize as *mut c_void;
            }
            Err(err_code) => {
                set_last_error(err_code);
                return ptr::null_mut();
            }
        }
    }

    set_last_error(ERROR_MOD_NOT_FOUND);
    ptr::null_mut()
}

unsafe extern "win64" fn hle_load_library_a(name: *const u8) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let Some(s) = read_cstr(name) else {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return ptr::null_mut();
    };
    load_library_common(&env, &s, false, 0)
}

unsafe extern "win64" fn hle_load_library_w(name: *const u16) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let Some(s) = read_wstr(name) else {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return ptr::null_mut();
    };
    load_library_common(&env, &s, true, 0)
}

unsafe extern "win64" fn hle_load_library_ex_a(
    name: *const u8,
    _h_file: *mut c_void,
    flags: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let Some(s) = read_cstr(name) else {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return ptr::null_mut();
    };
    load_library_common(&env, &s, false, flags)
}

unsafe extern "win64" fn hle_load_library_ex_w(
    name: *const u16,
    _h_file: *mut c_void,
    flags: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let Some(s) = read_wstr(name) else {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return ptr::null_mut();
    };
    load_library_common(&env, &s, true, flags)
}

unsafe extern "win64" fn hle_free_library(h_module: *mut c_void) -> i32 {
    if h_module.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        let key = h_module as usize as u64;
        let removed = {
            let mut mods = env
                .loaded_guest_modules
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = mods.get_mut(&key) {
                if !entry.is_primary_exe {
                    if entry.ref_count > 1 {
                        entry.ref_count -= 1;
                        None
                    } else {
                        mods.remove(&key)
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(mut mod_entry) = removed {
            if mod_entry.is_dll && !mod_entry.dont_resolve {
                if let Some(ep) = mod_entry.entry_point_addr {
                    // SAFETY: `ep` is the relocated, RX-finalized PE64 DLL entry point (`DllMain`).
                    let dll_main: unsafe extern "win64" fn(u64, u32, u64) -> i32 =
                        std::mem::transmute(ep as usize);
                    let _ = dll_main(mod_entry.base_addr, 0, 0);
                }
            }
            al_hle::win64_os_ext::default_os_ext()
                .kernel32_rsrc
                .unregister_module(mod_entry.base_addr as usize);
            mod_entry._pdata_guard = None;
            mod_entry._seh_table = None;
            mod_entry._thunk_arena = None;
            mod_entry._mapped = None;
        }
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_get_proc_address(
    h_module: *mut c_void,
    proc_name: *const u8,
) -> *const c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null();
    };
    env.dynamic_get_proc_address_calls
        .fetch_add(1, Ordering::Relaxed);
    if h_module.is_null() || proc_name.is_null() {
        set_last_error(ERROR_PROC_NOT_FOUND);
        return ptr::null();
    }
    let query_sym = if (proc_name as usize) <= 0xFFFF {
        ForwardedSymbol::Ordinal(proc_name as u16)
    } else if let Some(s) = read_cstr(proc_name) {
        ForwardedSymbol::Name(s)
    } else {
        set_last_error(ERROR_PROC_NOT_FOUND);
        return ptr::null();
    };

    let hmod_key = h_module as usize as u64;
    let guest_records = env.snapshot_guest_export_records();
    let start_guest = guest_records
        .iter()
        .map(Arc::as_ref)
        .find(|rec| rec.base_addr == hmod_key);
    let syn_canon = if start_guest.is_none() {
        env.hmod_to_canonical
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hmod_key)
            .cloned()
    } else {
        None
    };

    let start = if let Some(rec) = start_guest {
        ExportLookupStart::Guest(rec)
    } else if let Some(ref canon) = syn_canon {
        ExportLookupStart::SyntheticHle(canon)
    } else {
        set_last_error(ERROR_PROC_NOT_FOUND);
        return ptr::null();
    };

    let hle_lookup = LinuxHleLookup { env: &env };
    match resolve_runtime_export(
        start,
        &query_sym,
        &guest_records,
        synthetic_hle_forwarders(),
        &hle_lookup,
    ) {
        Ok(ResolvedRuntimeExport::Guest { address, .. }) => {
            env.recorder.record_hle_call(
                "KERNEL32.dll",
                "GetProcAddress",
                HleCallDisposition::Handled,
            );
            set_last_error(0);
            address as usize as *const c_void
        }
        Ok(ResolvedRuntimeExport::SyntheticHle {
            canonical_dll,
            symbol_name,
            address,
            ..
        }) => {
            env.recorder
                .record_hle_call(&canonical_dll, &symbol_name, HleCallDisposition::Handled);
            set_last_error(0);
            address as usize as *const c_void
        }
        Err(_) => {
            set_last_error(ERROR_PROC_NOT_FOUND);
            ptr::null()
        }
    }
}

unsafe extern "win64" fn hle_get_command_line_a() -> *const u8 {
    if let Some(env) = LinuxExecEnv::get_env() {
        return env.cmdline_a.as_ptr();
    }
    c"guest.exe".as_ptr().cast::<u8>()
}

unsafe extern "win64" fn hle_get_command_line_w() -> *const u16 {
    if let Some(env) = LinuxExecEnv::get_env() {
        return env.cmdline_w.as_ptr();
    }
    ptr::null()
}

unsafe extern "win64" fn hle_get_last_error() -> u32 {
    get_last_error()
}

unsafe extern "win64" fn hle_set_last_error(err: u32) {
    set_last_error(err);
}

unsafe extern "win64" fn hle_get_current_process() -> *mut c_void {
    INVALID_HANDLE_VAL
}

unsafe extern "win64" fn hle_get_current_process_id() -> u32 {
    std::process::id()
}

unsafe extern "win64" fn hle_get_current_thread() -> *mut c_void {
    (!1usize) as *mut c_void
}

unsafe extern "win64" fn hle_get_current_thread_id() -> u32 {
    let tid = GuestTeb::current_thread_id();
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "KERNEL32.dll",
            "GetCurrentThreadId",
            HleCallDisposition::Handled,
        );
    }
    tid
}

unsafe extern "win64" fn hle_exit_process(exit_code: u32) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("KERNEL32.dll", "ExitProcess", HleCallDisposition::Handled);
        LinuxExecEnv::record_exit_and_clean_env(env, exit_code, "ExitProcess");
    }
    exit_current_guest_thread(exit_code)
}

unsafe extern "win64" fn hle_terminate_process(h_process: *mut c_void, exit_code: u32) -> i32 {
    if h_process == INVALID_HANDLE_VAL {
        if let Some(env) = LinuxExecEnv::get_env() {
            env.recorder.record_hle_call(
                "KERNEL32.dll",
                "TerminateProcess",
                HleCallDisposition::Handled,
            );
            LinuxExecEnv::record_exit_and_clean_env(env, exit_code, "TerminateProcess");
        }
        exit_current_guest_thread(exit_code);
    }
    0
}

unsafe extern "win64" fn hle_exit_thread(exit_code: u32) -> ! {
    GuestThreadGuard::stop_main_thread_output();
    if let Some((base, cbs)) = LinuxExecEnv::get_env()
        .filter(|env| GuestThreadGuard::owns(&env.input_runtime))
        .map(|env| {
            env.recorder
                .record_hle_call("KERNEL32.dll", "ExitThread", HleCallDisposition::Handled);
            (env.guest_base, env.tls_callback_vas.clone())
        })
    {
        if !THREAD_DETACH_RAN.with(|c| c.replace(true)) {
            run_tls_callbacks(&cbs, base, 3);
        }
    }
    exit_current_guest_thread(exit_code)
}

unsafe extern "win64" fn hle_open_process(
    _desired_access: u32,
    _inherit_handle: i32,
    process_id: u32,
) -> *mut c_void {
    if process_id == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    set_last_error(0);
    0x4000_0001usize as *mut c_void
}

unsafe extern "win64" fn hle_get_handle_information(
    h_object: *mut c_void,
    lpdw_flags: *mut u32,
) -> i32 {
    if h_object.is_null() || h_object == INVALID_HANDLE_VAL {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !lpdw_flags.is_null() {
        *lpdw_flags = 0;
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_get_process_affinity_mask(
    h_process: *mut c_void,
    lp_process_affinity_mask: *mut usize,
    lp_system_affinity_mask: *mut usize,
) -> i32 {
    if h_process.is_null()
        || lp_process_affinity_mask.is_null()
        || lp_system_affinity_mask.is_null()
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(64) as u32;
    let mask = if cpus >= 64 {
        usize::MAX
    } else {
        (1usize << cpus).wrapping_sub(1).max(1)
    };
    *lp_process_affinity_mask = mask;
    *lp_system_affinity_mask = mask;
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_set_process_affinity_mask(
    _h_process: *mut c_void,
    dw_process_affinity_mask: usize,
) -> i32 {
    if dw_process_affinity_mask == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(0);
    1
}

unsafe fn fill_startup_info(lp_startup_info: *mut u8, wide: bool) {
    if lp_startup_info.is_null() {
        return;
    }
    let size = 104usize;
    ptr::write_bytes(lp_startup_info, 0, size);
    // Win64 STARTUPINFOA/W: cb (u32 @ 0x00) = 104, wShowWindow (u16 @ 0x40) = 1 (SW_SHOWNORMAL).
    *lp_startup_info.cast::<u32>() = size as u32;
    *lp_startup_info.add(0x40).cast::<u16>() = 1;
    let _ = wide;
}

unsafe extern "win64" fn hle_get_startup_info_a(lp_startup_info: *mut u8) {
    fill_startup_info(lp_startup_info, false);
}

unsafe extern "win64" fn hle_get_startup_info_w(lp_startup_info: *mut u8) {
    fill_startup_info(lp_startup_info, true);
}

unsafe extern "win64" fn hle_get_environment_variable_a(
    name: *const u8,
    buf: *mut u8,
    size: u32,
) -> u32 {
    let Some(name_str) = read_cstr(name) else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let Some(val) = env
        .sys_services
        .get_environment_variable(&name_str, false, &env.recorder)
        .or_else(|| std::env::var(&name_str).ok())
    else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let needed = val.len() + 1;
    if size == 0 || buf.is_null() || (size as usize) < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return needed as u32;
    }
    let written = write_cstr_buf(buf, size as usize, &val);
    set_last_error(0);
    written
}

unsafe extern "win64" fn hle_get_environment_variable_w(
    name: *const u16,
    buf: *mut u16,
    size: u32,
) -> u32 {
    let Some(name_str) = read_wstr(name) else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let Some(val) = env
        .sys_services
        .get_environment_variable(&name_str, true, &env.recorder)
        .or_else(|| std::env::var(&name_str).ok())
    else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let needed = val.encode_utf16().count() + 1;
    if size == 0 || buf.is_null() || (size as usize) < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return needed as u32;
    }
    let written = write_wstr_buf(buf, size as usize, &val);
    set_last_error(0);
    written
}

unsafe extern "win64" fn hle_set_environment_variable_a(name: *const u8, val: *const u8) -> i32 {
    let Some(k) = read_cstr(name) else {
        return 0;
    };
    if let Some(env) = LinuxExecEnv::get_env() {
        let v = read_cstr(val).unwrap_or_default();
        env.sys_services.set_sandbox_env_var(k, v);
        return 1;
    }
    0
}

unsafe extern "win64" fn hle_set_environment_variable_w(name: *const u16, val: *const u16) -> i32 {
    let Some(k) = read_wstr(name) else {
        return 0;
    };
    if let Some(env) = LinuxExecEnv::get_env() {
        let v = read_wstr(val).unwrap_or_default();
        env.sys_services.set_sandbox_env_var(k, v);
        return 1;
    }
    0
}

unsafe extern "win64" fn hle_get_environment_strings_w() -> *const u16 {
    if let Some(env) = LinuxExecEnv::get_env() {
        return env.env_block_w.as_ptr();
    }
    ptr::null()
}

unsafe extern "win64" fn hle_free_environment_strings_w(_block: *const u16) -> i32 {
    1
}

unsafe extern "win64" fn hle_get_environment_strings_a() -> *const u8 {
    if let Some(env) = LinuxExecEnv::get_env() {
        return env.env_block_a.as_ptr();
    }
    ptr::null()
}

unsafe extern "win64" fn hle_free_environment_strings_a(_block: *const u8) -> i32 {
    1
}

// ---- Virtual Memory (`VirtualAlloc`, `VirtualAlloc2`, `VirtualFree`, `VirtualProtect`, `VirtualQuery`) ----

fn collect_contiguous_vmem_spans(
    regions: &BTreeMap<u64, LinuxVmemRegion>,
    req_start: u64,
    req_end: u64,
) -> Option<Vec<(u64, usize, usize)>> {
    if req_start >= req_end {
        return None;
    }
    let (&first_base, first_reg) = regions.range(..=req_start).next_back()?;
    let first_end = first_base.saturating_add(first_reg.mapping.size() as u64);
    if req_start >= first_end {
        return None;
    }

    let mut spans = Vec::new();
    let mut cursor = req_start;
    for (&base, reg) in regions.range(first_base..) {
        let reg_end = base.saturating_add(reg.mapping.size() as u64);
        if base > cursor {
            return None;
        }
        let seg_end = req_end.min(reg_end);
        let start_idx = ((cursor - base) as usize) / PAGE_SIZE;
        let end_idx = ((seg_end - base) as usize) / PAGE_SIZE;
        spans.push((base, start_idx, end_idx));
        cursor = seg_end;
        if cursor >= req_end {
            return Some(spans);
        }
    }
    None
}

fn vmem_alloc_impl(
    env: &LinuxExecEnv,
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    fl_protect: u32,
) -> *mut c_void {
    if dw_size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let (wx_prot, has_guard) = LinuxVmProt::from_win32_wx(fl_protect);
    let addr_u64 = lp_address as usize as u64;

    let mut regions = env
        .vmem_regions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // Committing pages inside one or more contiguous existing reservations.
    if addr_u64 != 0
        && (fl_allocation_type & MEM_RESERVE) == 0
        && (fl_allocation_type & MEM_COMMIT) != 0
    {
        let req_start = addr_u64 & !((PAGE_SIZE - 1) as u64);
        let Some(req_end) = addr_u64
            .checked_add(dw_size as u64)
            .map(|end| end.next_multiple_of(PAGE_SIZE as u64))
        else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        };
        if let Some(spans) = collect_contiguous_vmem_spans(&regions, req_start, req_end) {
            let eff_prot = if has_guard {
                LinuxVmProt::NoAccess
            } else {
                wx_prot
            };
            if linux_mprotect_range(req_start, (req_end - req_start) as usize, eff_prot).is_err() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return ptr::null_mut();
            }
            if has_guard
                && register_guard_pages(req_start, (req_end - req_start) as usize, wx_prot).is_err()
            {
                set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return ptr::null_mut();
            }
            for (base, start_idx, end_idx) in spans {
                if let Some(reg) = regions.get_mut(&base) {
                    for idx in start_idx..end_idx {
                        reg.per_page_committed[idx] = true;
                        reg.per_page_prot[idx] = wx_prot;
                        reg.per_page_guard[idx] = has_guard;
                    }
                }
            }
            set_last_error(0);
            return req_start as usize as *mut c_void;
        }
        set_last_error(487); // ERROR_INVALID_ADDRESS
        return ptr::null_mut();
    }

    let aligned_size = dw_size.next_multiple_of(PAGE_SIZE);
    let is_commit = (fl_allocation_type & MEM_COMMIT) != 0;
    let initial_prot = if !is_commit || has_guard {
        LinuxVmProt::NoAccess
    } else {
        wx_prot
    };
    let pref = (addr_u64 != 0).then_some(addr_u64);
    let Ok(mapping) =
        LinuxVmMapping::map_with_prot_aligned(pref, aligned_size, 65_536, initial_prot)
    else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    };
    let base = mapping.base_addr();
    let page_count = mapping.size() / PAGE_SIZE;
    if is_commit && has_guard && register_guard_pages(base, mapping.size(), wx_prot).is_err() {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    }
    regions.insert(
        base,
        LinuxVmemRegion {
            mapping,
            alloc_protect: sanitize_vmem_protect(fl_protect),
            per_page_committed: vec![is_commit; page_count],
            per_page_prot: vec![
                if is_commit {
                    wx_prot
                } else {
                    LinuxVmProt::NoAccess
                };
                page_count
            ],
            per_page_guard: vec![is_commit && has_guard; page_count],
        },
    );
    set_last_error(0);
    base as usize as *mut c_void
}

unsafe extern "win64" fn hle_virtual_alloc(
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    fl_protect: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", "VirtualAlloc", HleCallDisposition::Handled);
    vmem_alloc_impl(&env, lp_address, dw_size, fl_allocation_type, fl_protect)
}

unsafe extern "win64" fn hle_virtual_alloc2(
    _process: *mut c_void,
    base_addr: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
    _ext_params: *mut c_void,
    _param_count: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder.record_hle_call(
        "kernelbase.dll",
        "VirtualAlloc2",
        HleCallDisposition::Handled,
    );
    vmem_alloc_impl(&env, base_addr, size, alloc_type, protect)
}

unsafe extern "win64" fn hle_virtual_protect(
    lp_address: *mut c_void,
    dw_size: usize,
    fl_new_protect: u32,
    lpfl_old_protect: *mut u32,
) -> i32 {
    if lp_address.is_null() || dw_size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "VirtualProtect",
        HleCallDisposition::Handled,
    );
    let addr = lp_address as usize as u64;
    let (wx_prot, has_guard) = LinuxVmProt::from_win32_wx(fl_new_protect);
    let page_start = addr & !((PAGE_SIZE - 1) as u64);
    let page_end = addr
        .saturating_add(dw_size as u64)
        .next_multiple_of(PAGE_SIZE as u64);
    let span = (page_end - page_start) as usize;

    let mut old_prot = PAGE_READWRITE;
    let mut owned_by_guest = false;
    {
        let mut regions = env
            .vmem_regions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(spans) = collect_contiguous_vmem_spans(&regions, page_start, page_end) {
            owned_by_guest = true;
            if let Some(&(first_base, first_start_idx, _)) = spans.first() {
                if let Some(reg) = regions.get(&first_base) {
                    old_prot = reg.per_page_prot[first_start_idx].to_win32()
                        | if reg.per_page_guard[first_start_idx] && is_guard_page_armed(page_start)
                        {
                            PAGE_GUARD
                        } else {
                            0
                        };
                }
            }
            for (base, start_idx, end_idx) in spans {
                if let Some(reg) = regions.get_mut(&base) {
                    for idx in start_idx..end_idx {
                        reg.per_page_prot[idx] = wx_prot;
                        reg.per_page_guard[idx] = has_guard;
                    }
                }
            }
        }
    }

    if !owned_by_guest {
        let mut views = env
            .mapped_views
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((&base, view)) = views.range_mut(..=page_start).next_back() {
            let view_end = base.saturating_add(view.mapping.size() as u64);
            if page_end <= view_end {
                owned_by_guest = true;
                old_prot = if view.writable { PAGE_READWRITE } else { 0x02 };
                view.writable = wx_prot == LinuxVmProt::ReadWrite;
            }
        }
    }

    if !owned_by_guest {
        let primary_end = env
            .guest_base
            .saturating_add(env.guest_size.next_multiple_of(PAGE_SIZE as u64));
        if page_start >= env.guest_base && page_end <= primary_end {
            owned_by_guest = true;
        }
    }

    if !owned_by_guest {
        owned_by_guest = env
            .loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .any(|m| {
                let m_end = m
                    .base_addr
                    .saturating_add(m.image_size.next_multiple_of(PAGE_SIZE as u64));
                page_start >= m.base_addr && page_end <= m_end
            });
    }

    if !owned_by_guest {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    unregister_guard_pages(page_start, span);
    let rc = if has_guard {
        register_guard_pages(page_start, span, wx_prot)
    } else {
        linux_mprotect_range(page_start, span, wx_prot)
    };
    if rc.is_err() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !lpfl_old_protect.is_null() {
        *lpfl_old_protect = old_prot;
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_virtual_free(
    lp_address: *mut c_void,
    dw_size: usize,
    dw_free_type: u32,
) -> i32 {
    if lp_address.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", "VirtualFree", HleCallDisposition::Handled);
    let addr = lp_address as usize as u64;
    let mut regions = env
        .vmem_regions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if (dw_free_type & MEM_RELEASE) != 0 {
        if let Some(reg) = regions.remove(&addr) {
            unregister_guard_pages(addr, reg.mapping.size());
            set_last_error(0);
            return 1;
        }
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if (dw_free_type & MEM_DECOMMIT) != 0 && dw_size > 0 {
        let page_start = addr & !((PAGE_SIZE - 1) as u64);
        let page_end = addr
            .saturating_add(dw_size as u64)
            .next_multiple_of(PAGE_SIZE as u64);
        if let Some(spans) = collect_contiguous_vmem_spans(&regions, page_start, page_end) {
            let span = (page_end - page_start) as usize;
            unregister_guard_pages(page_start, span);
            let _ = linux_mprotect_range(page_start, span, LinuxVmProt::NoAccess);
            for (base, start_idx, end_idx) in spans {
                if let Some(reg) = regions.get_mut(&base) {
                    for idx in start_idx..end_idx {
                        reg.per_page_committed[idx] = false;
                        reg.per_page_prot[idx] = LinuxVmProt::NoAccess;
                        reg.per_page_guard[idx] = false;
                    }
                }
            }
            set_last_error(0);
            return 1;
        }
    }
    set_last_error(ERROR_INVALID_PARAMETER);
    0
}

fn query_image_section_mbi(
    base: u64,
    sections: &[(u32, u32, PageProtection)],
    page_addr: u64,
) -> MemoryBasicInformation {
    let rva = (page_addr - base) as u32;
    let mut prot = 0x02u32;
    let mut span = PAGE_SIZE;
    for &(sec_rva, sec_span, sec_prot) in sections {
        if rva >= sec_rva && rva < sec_rva.saturating_add(sec_span) {
            prot = match sec_prot {
                PageProtection::ReadOnly => 0x02,
                PageProtection::ReadWrite => 0x04,
                PageProtection::ExecuteRead => 0x20,
            };
            span = (sec_rva + sec_span - rva) as usize;
            break;
        }
    }
    MemoryBasicInformation {
        base_address: page_addr,
        allocation_base: base,
        allocation_protect: 0x02,
        partition_id: 0,
        region_size: span.max(PAGE_SIZE),
        state: MEM_COMMIT,
        protect: prot,
        type_: MEM_IMAGE,
    }
}

unsafe extern "win64" fn hle_virtual_query(
    lp_address: *const c_void,
    lp_buffer: *mut MemoryBasicInformation,
    dw_length: usize,
) -> usize {
    let mbi_sz = std::mem::size_of::<MemoryBasicInformation>();
    if lp_buffer.is_null() || dw_length < mbi_sz {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let page_addr = (lp_address as usize as u64) & !((PAGE_SIZE - 1) as u64);
    {
        let mut regions = env
            .vmem_regions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((&base, reg)) = regions.range_mut(..=page_addr).next_back() {
            let reg_end = base.saturating_add(reg.mapping.size() as u64);
            if page_addr < reg_end {
                let idx = ((page_addr - base) as usize) / PAGE_SIZE;
                let committed = reg.per_page_committed[idx];
                let prot = reg.per_page_prot[idx];
                let armed_0 = reg.per_page_guard[idx] && is_guard_page_armed(page_addr);
                if reg.per_page_guard[idx] && !armed_0 {
                    reg.per_page_guard[idx] = false;
                }
                let guard = armed_0;
                let mut run = 1usize;
                while idx + run < reg.per_page_committed.len()
                    && reg.per_page_committed[idx + run] == committed
                    && reg.per_page_prot[idx + run] == prot
                {
                    let pg_addr = base + ((idx + run) * PAGE_SIZE) as u64;
                    let g_run = reg.per_page_guard[idx + run] && is_guard_page_armed(pg_addr);
                    if reg.per_page_guard[idx + run] && !g_run {
                        reg.per_page_guard[idx + run] = false;
                    }
                    if g_run != guard {
                        break;
                    }
                    run += 1;
                }
                *lp_buffer = MemoryBasicInformation {
                    base_address: page_addr,
                    allocation_base: base,
                    allocation_protect: reg.alloc_protect,
                    partition_id: 0,
                    region_size: run * PAGE_SIZE,
                    state: if committed { MEM_COMMIT } else { MEM_RESERVE },
                    protect: if committed {
                        prot.to_win32() | if guard { PAGE_GUARD } else { 0 }
                    } else {
                        0
                    },
                    type_: MEM_PRIVATE,
                };
                set_last_error(0);
                return mbi_sz;
            }
        }
    }

    if page_addr >= env.guest_base && page_addr < env.guest_base.saturating_add(env.guest_size) {
        *lp_buffer = query_image_section_mbi(env.guest_base, &env.guest_sections, page_addr);
        set_last_error(0);
        return mbi_sz;
    }

    if let Some((base, sections)) = env
        .loaded_guest_modules
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .values()
        .find(|m| page_addr >= m.base_addr && page_addr < m.base_addr.saturating_add(m.image_size))
        .map(|m| (m.base_addr, m.sections.clone()))
    {
        *lp_buffer = query_image_section_mbi(base, &sections, page_addr);
        set_last_error(0);
        return mbi_sz;
    }

    if let Some(mbi) = query_proc_self_maps_mbi(page_addr) {
        *lp_buffer = mbi;
        set_last_error(0);
        return mbi_sz;
    }

    *lp_buffer = MemoryBasicInformation {
        base_address: page_addr,
        allocation_base: 0,
        allocation_protect: 0,
        partition_id: 0,
        region_size: PAGE_SIZE,
        state: MEM_FREE,
        protect: PAGE_NOACCESS,
        type_: 0,
    };
    set_last_error(0);
    mbi_sz
}

fn query_proc_self_maps_mbi(page_addr: u64) -> Option<MemoryBasicInformation> {
    let maps = fs::read_to_string("/proc/self/maps").ok()?;
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let range = parts.next()?;
        let perms = parts.next()?;
        let (start_s, end_s) = range.split_once('-')?;
        let start = u64::from_str_radix(start_s, 16).ok()?;
        let end = u64::from_str_radix(end_s, 16).ok()?;
        if page_addr >= start && page_addr < end {
            let r = perms.as_bytes().first() == Some(&b'r');
            let w = perms.as_bytes().get(1) == Some(&b'w');
            let x = perms.as_bytes().get(2) == Some(&b'x');
            if !r && !w && !x {
                return Some(MemoryBasicInformation {
                    base_address: page_addr,
                    allocation_base: start,
                    allocation_protect: PAGE_NOACCESS,
                    partition_id: 0,
                    region_size: (end - page_addr) as usize,
                    state: MEM_RESERVE,
                    protect: PAGE_NOACCESS,
                    type_: MEM_PRIVATE,
                });
            }
            let protect = match (x, w) {
                (true, true) => 0x40,  // PAGE_EXECUTE_READWRITE
                (true, false) => 0x20, // PAGE_EXECUTE_READ
                (false, true) => PAGE_READWRITE,
                (false, false) => 0x02, // PAGE_READONLY
            };
            return Some(MemoryBasicInformation {
                base_address: page_addr,
                allocation_base: start,
                allocation_protect: protect,
                partition_id: 0,
                region_size: (end - page_addr) as usize,
                state: MEM_COMMIT,
                protect,
                type_: MEM_PRIVATE,
            });
        }
    }
    None
}

unsafe extern "win64" fn hle_create_file_mapping2(
    file: *mut c_void,
    _sec_attrs: *mut c_void,
    _desired_access: u32,
    protect: u32,
    _alloc_attrs: u32,
    max_size: u64,
    _name: *const u16,
    _ext_params: *mut c_void,
    _param_count: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder.record_hle_call(
        "kernelbase.dll",
        "CreateFileMapping2",
        HleCallDisposition::Handled,
    );
    let (prot, _) = LinuxVmProt::from_win32_wx(protect);
    let fh = file as usize as u64;
    let backing_file = if !file.is_null() && fh != u64::MAX {
        env.files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&fh)
            .cloned()
    } else {
        None
    };
    let eff_max = if let Some(ref bf) = backing_file {
        let guard = bf.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let cur_len = guard.file.metadata().map_or(0, |m| m.len());
        let chosen = if max_size == 0 { cur_len } else { max_size };
        if chosen == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        if prot == LinuxVmProt::ReadWrite && chosen > cur_len {
            let _ = guard.file.set_len(chosen);
        }
        chosen
    } else {
        if max_size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        max_size
    };
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.file_mappings
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h,
            LinuxFileMapping {
                max_size: (eff_max as usize).next_multiple_of(PAGE_SIZE),
                protect: prot,
                backing_file,
            },
        );
    set_last_error(0);
    h as usize as *mut c_void
}

unsafe extern "win64" fn hle_create_file_mapping_w(
    file: *mut c_void,
    sec_attrs: *mut c_void,
    protect: u32,
    max_high: u32,
    max_low: u32,
    name: *const u16,
) -> *mut c_void {
    let max_size = (u64::from(max_high) << 32) | u64::from(max_low);
    hle_create_file_mapping2(
        file,
        sec_attrs,
        0,
        protect,
        0,
        max_size,
        name,
        ptr::null_mut(),
        0,
    )
}

unsafe extern "win64" fn hle_create_file_mapping_a(
    file: *mut c_void,
    sec_attrs: *mut c_void,
    protect: u32,
    max_high: u32,
    max_low: u32,
    _name: *const u8,
) -> *mut c_void {
    hle_create_file_mapping_w(file, sec_attrs, protect, max_high, max_low, ptr::null())
}

unsafe extern "win64" fn hle_map_view_of_file3(
    mapping: *mut c_void,
    _process: *mut c_void,
    base_addr: *mut c_void,
    offset: u64,
    view_size: usize,
    _alloc_type: u32,
    protect: u32,
    _ext_params: *mut c_void,
    _param_count: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder.record_hle_call(
        "kernelbase.dll",
        "MapViewOfFile3",
        HleCallDisposition::Handled,
    );
    let mapping_entry = env
        .file_mappings
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(mapping as usize as u64))
        .map(|m| (m.max_size, m.protect, m.backing_file.clone()));
    let Some((max_sz, map_prot, backing_file)) = mapping_entry else {
        set_last_error(ERROR_INVALID_HANDLE);
        return ptr::null_mut();
    };
    let req_sz = if view_size == 0 {
        max_sz.saturating_sub(offset as usize).max(PAGE_SIZE)
    } else {
        view_size
    };
    let (wx_prot, _) = LinuxVmProt::from_win32_wx(if protect == 0 {
        map_prot.to_win32()
    } else {
        protect
    });
    let Ok(vm) = LinuxVmMapping::map_with_prot_aligned(
        (!base_addr.is_null()).then_some(base_addr as usize as u64),
        req_sz,
        65_536,
        if backing_file.is_some() {
            LinuxVmProt::ReadWrite
        } else {
            wx_prot
        },
    ) else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    };
    let addr = vm.base_addr();
    if let Some(ref bf) = backing_file {
        let mut guard = bf.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let saved = guard.cursor;
        if guard.file.seek(SeekFrom::Start(offset)).is_ok() {
            let dst = std::slice::from_raw_parts_mut(addr as usize as *mut u8, req_sz);
            let mut off = 0usize;
            while off < dst.len() {
                match guard.file.read(&mut dst[off..]) {
                    Ok(0) => break,
                    Ok(n) => off += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }
        let _ = guard.file.seek(SeekFrom::Start(saved));
        if wx_prot != LinuxVmProt::ReadWrite {
            let _ = linux_mprotect_range(addr, vm.size(), wx_prot);
        }
    }
    env.mapped_views
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            addr,
            LinuxMappedView {
                mapping: vm,
                file: backing_file,
                file_offset: offset,
                view_len: req_sz,
                writable: wx_prot == LinuxVmProt::ReadWrite,
            },
        );
    set_last_error(0);
    addr as usize as *mut c_void
}

unsafe fn flush_mapped_view_slice(view: &LinuxMappedView, start_addr: usize, num_bytes: usize) {
    if !view.writable {
        return;
    }
    let Some(ref bf) = view.file else {
        return;
    };
    let base = view.mapping.base_addr() as usize;
    let rel_start = start_addr.saturating_sub(base).min(view.view_len);
    let len = if num_bytes == 0 {
        view.view_len.saturating_sub(rel_start)
    } else {
        num_bytes.min(view.view_len.saturating_sub(rel_start))
    };
    if len == 0 {
        return;
    }
    let src = std::slice::from_raw_parts((base + rel_start) as *const u8, len);
    let mut guard = bf.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let saved = guard.cursor;
    let target = view.file_offset.saturating_add(rel_start as u64);
    if guard.file.seek(SeekFrom::Start(target)).is_ok() {
        let _ = guard.file.write_all(src);
        let _ = guard.file.flush();
    }
    let _ = guard.file.seek(SeekFrom::Start(saved));
}

unsafe extern "win64" fn hle_flush_view_of_file(base_addr: *const c_void, num_bytes: usize) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "kernel32.dll",
        "FlushViewOfFile",
        HleCallDisposition::Handled,
    );
    let target = base_addr as usize;
    let views = env
        .mapped_views
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for view in views.values() {
        let start = view.mapping.base_addr() as usize;
        let end = start.saturating_add(view.mapping.size());
        if target >= start && target < end {
            flush_mapped_view_slice(view, target, num_bytes);
            set_last_error(0);
            return 1;
        }
    }
    set_last_error(ERROR_INVALID_PARAMETER);
    0
}

unsafe extern "win64" fn hle_map_view_of_file(
    mapping: *mut c_void,
    desired_access: u32,
    off_high: u32,
    off_low: u32,
    bytes_to_map: usize,
) -> *mut c_void {
    let offset = (u64::from(off_high) << 32) | u64::from(off_low);
    let prot = if (desired_access & 0x0002) != 0 {
        PAGE_READWRITE
    } else {
        0x02
    };
    hle_map_view_of_file3(
        mapping,
        INVALID_HANDLE_VAL,
        ptr::null_mut(),
        offset,
        bytes_to_map,
        0,
        prot,
        ptr::null_mut(),
        0,
    )
}

unsafe extern "win64" fn hle_unmap_view_of_file(base_addr: *const c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "kernel32.dll",
        "UnmapViewOfFile",
        HleCallDisposition::Handled,
    );
    let view = env
        .mapped_views
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(base_addr as usize as u64));
    if let Some(v) = view {
        flush_mapped_view_slice(&v, v.mapping.base_addr() as usize, v.view_len);
        drop(v);
        set_last_error(0);
        1
    } else {
        set_last_error(ERROR_INVALID_PARAMETER);
        0
    }
}

unsafe extern "win64" fn hle_unmap_view_of_file2(
    _process: *mut c_void,
    base_addr: *const c_void,
    _unmap_flags: u32,
) -> i32 {
    hle_unmap_view_of_file(base_addr)
}

// ---- Heap (`GetProcessHeap`, `HeapAlloc`, `HeapReAlloc`, `HeapFree`, `HeapSize`) ----

unsafe extern "win64" fn hle_get_process_heap() -> *mut c_void {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "KERNEL32.dll",
            "GetProcessHeap",
            HleCallDisposition::Handled,
        );
    }
    PROCESS_HEAP_HANDLE as usize as *mut c_void
}

unsafe extern "win64" fn hle_heap_create(
    options: u32,
    _initial_size: usize,
    _maximum_size: usize,
) -> *mut c_void {
    // Reject HEAP_CREATE_ENABLE_EXECUTE (W^X).
    if (options & 0x0004_0000) != 0 {
        set_last_error(ERROR_ACCESS_DENIED);
        return ptr::null_mut();
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.custom_heaps
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
    set_last_error(0);
    h as usize as *mut c_void
}

unsafe extern "win64" fn hle_heap_destroy(h_heap: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let key = h_heap as usize as u64;
    if key == PROCESS_HEAP_HANDLE {
        return 0;
    }
    let removed = env
        .custom_heaps
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&key);
    i32::from(removed)
}

fn heap_alloc_impl(env: &LinuxExecEnv, flags: u32, bytes: usize) -> *mut c_void {
    let alloc_len = bytes.max(1);
    let Ok(layout) = Layout::from_size_align(alloc_len, 16) else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    };
    let raw = if (flags & 0x08) != 0 {
        // SAFETY: `alloc_len >= 1`, 16-byte aligned.
        unsafe { alloc_zeroed(layout) }
    } else {
        // SAFETY: `alloc_len >= 1`, 16-byte aligned.
        unsafe { alloc(layout) }
    };
    let Some(ptr) = NonNull::new(raw) else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    };
    env.heap_shard(raw as usize).insert(
        raw as usize,
        HeapAllocEntry {
            ptr,
            layout,
            requested_size: bytes,
        },
    );
    // Win32 HeapAlloc preserves LastError on success so destructors do not clobber it.
    raw.cast::<c_void>()
}

unsafe extern "win64" fn hle_heap_alloc(
    _h_heap: *mut c_void,
    flags: u32,
    bytes: usize,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", "HeapAlloc", HleCallDisposition::Handled);
    heap_alloc_impl(&env, flags, bytes)
}

unsafe extern "win64" fn hle_heap_realloc(
    _h_heap: *mut c_void,
    flags: u32,
    lp_mem: *mut c_void,
    bytes: usize,
) -> *mut c_void {
    if lp_mem.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", "HeapReAlloc", HleCallDisposition::Handled);
    let old_entry = env.heap_shard(lp_mem as usize).remove(&(lp_mem as usize));
    let Some(old) = old_entry else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let new_ptr = heap_alloc_impl(&env, flags, bytes);
    if new_ptr.is_null() {
        // Put the old entry back if allocation failed.
        env.heap_shard(old.ptr.as_ptr() as usize)
            .insert(old.ptr.as_ptr() as usize, old);
        return ptr::null_mut();
    }
    let copy_len = old.requested_size.min(bytes);
    if copy_len > 0 {
        ptr::copy_nonoverlapping(old.ptr.as_ptr(), new_ptr.cast::<u8>(), copy_len);
    }
    dealloc(old.ptr.as_ptr(), old.layout);
    // Win32 HeapReAlloc preserves LastError on success.
    new_ptr
}

unsafe extern "win64" fn hle_heap_free(
    _h_heap: *mut c_void,
    _flags: u32,
    lp_mem: *mut c_void,
) -> i32 {
    if lp_mem.is_null() {
        return 1;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", "HeapFree", HleCallDisposition::Handled);
    let removed = env.heap_shard(lp_mem as usize).remove(&(lp_mem as usize));
    let Some(entry) = removed else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    dealloc(entry.ptr.as_ptr(), entry.layout);
    // Win32 HeapFree preserves LastError on success so C++ destructors between an API failure
    // and GetLastError() do not clobber the error code (e.g., ERROR_ALREADY_EXISTS).
    1
}

unsafe extern "win64" fn hle_heap_size(
    _h_heap: *mut c_void,
    _flags: u32,
    lp_mem: *const c_void,
) -> usize {
    if lp_mem.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return usize::MAX;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return usize::MAX;
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", "HeapSize", HleCallDisposition::Handled);
    let map = env.heap_shard(lp_mem as usize);
    if let Some(entry) = map.get(&(lp_mem as usize)) {
        set_last_error(0);
        entry.requested_size
    } else {
        set_last_error(ERROR_INVALID_PARAMETER);
        usize::MAX
    }
}

unsafe extern "win64" fn hle_heap_validate(
    _h_heap: *mut c_void,
    _flags: u32,
    lp_mem: *const c_void,
) -> i32 {
    if lp_mem.is_null() {
        return 1;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let valid = env
        .heap_shard(lp_mem as usize)
        .contains_key(&(lp_mem as usize));
    i32::from(valid)
}

unsafe extern "win64" fn hle_local_alloc(flags: u32, bytes: usize) -> *mut c_void {
    let zero_flag = if (flags & 0x0040) != 0 { 0x08 } else { 0 };
    hle_heap_alloc(ptr::null_mut(), zero_flag, bytes)
}

unsafe extern "win64" fn hle_local_free(h_mem: *mut c_void) -> *mut c_void {
    if hle_heap_free(ptr::null_mut(), 0, h_mem) != 0 {
        ptr::null_mut()
    } else {
        h_mem
    }
}

unsafe extern "win64" fn hle_local_realloc(
    h_mem: *mut c_void,
    bytes: usize,
    flags: u32,
) -> *mut c_void {
    let zero_flag = if (flags & 0x0040) != 0 { 0x08 } else { 0 };
    if h_mem.is_null() {
        hle_heap_alloc(ptr::null_mut(), zero_flag, bytes)
    } else {
        hle_heap_realloc(ptr::null_mut(), zero_flag, h_mem, bytes)
    }
}

unsafe extern "win64" fn hle_global_lock(h_mem: *mut c_void) -> *mut c_void {
    h_mem
}

unsafe extern "win64" fn hle_global_unlock(_h_mem: *mut c_void) -> i32 {
    1
}

// ---- Threading, Sync, TLS/FLS, Fibers, CriticalSection ----

struct WorkerActiveGuard {
    env: Arc<LinuxExecEnv>,
}

impl Drop for WorkerActiveGuard {
    fn drop(&mut self) {
        let mut count = self
            .env
            .active_workers
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *count = count.saturating_sub(1);
        if *count == 0 {
            self.env.active_workers.1.notify_all();
        }
    }
}

struct LinuxWorkerThreadArgs {
    env: Arc<LinuxExecEnv>,
    start_addr: u64,
    param: u64,
    suspended_gate: Option<Arc<(Mutex<bool>, Condvar)>>,
    tid_tx: Arc<(Mutex<Option<u32>>, Condvar)>,
}

unsafe extern "win64" fn hle_create_thread(
    _attrs: *mut c_void,
    _stack_size: usize,
    start_address: *const c_void,
    param: *mut c_void,
    creation_flags: u32,
    out_tid: *mut u32,
) -> *mut c_void {
    if start_address.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    if !GuestThreadGuard::owns(&env.input_runtime)
        || env.guest_exited.load(Ordering::Acquire)
        || env.input_runtime.output_closed()
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let suspended = (creation_flags & 0x0000_0004) != 0;
    let gate = suspended.then(|| Arc::new((Mutex::new(true), Condvar::new())));
    let tid_tx = Arc::new((Mutex::new(None), Condvar::new()));

    {
        let mut count = env
            .active_workers
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *count += 1;
    }

    let worker_args = LinuxWorkerThreadArgs {
        env: Arc::clone(&env),
        start_addr: start_address as usize as u64,
        param: param as usize as u64,
        suspended_gate: gate.clone(),
        tid_tx: Arc::clone(&tid_tx),
    };

    let Ok((handle, fallback_tid)) = env.threading.spawn_thread(
        "al-guest-worker",
        Box::new(move || {
            let _worker_guard = WorkerActiveGuard {
                env: Arc::clone(&worker_args.env),
            };
            let teb = GuestTeb::install_with_context(
                Some(Arc::clone(&worker_args.env.peb)),
                worker_args.env.tls_template.as_ref(),
            );
            let os_tid = GuestTeb::current_thread_id();
            {
                let mut g = worker_args
                    .tid_tx
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *g = Some(os_tid);
                worker_args.tid_tx.1.notify_all();
            }
            if let Some(ref gate) = worker_args.suspended_gate {
                let mut paused = gate
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while *paused {
                    paused = gate
                        .1
                        .wait(paused)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            }
            if worker_args.env.guest_exited.load(Ordering::Acquire)
                || worker_args.env.input_runtime.output_closed()
            {
                return 0;
            }
            let Ok(_teb) = teb else {
                return 1;
            };
            let _guest_thread = GuestThreadGuard::enter(&worker_args.env.input_runtime, false);
            let tls_cbs = worker_args.env.tls_callback_vas.clone();
            let base = worker_args.env.guest_base;
            THREAD_DETACH_RAN.with(|c| c.set(false));
            unsafe {
                run_tls_callbacks(&tls_cbs, base, 2);
            }
            let outcome =
                unsafe { call_win64_with_exit_guard(worker_args.start_addr, worker_args.param) };
            let _teardown_guard = PostExitTeardownGuard::enter();
            if !THREAD_DETACH_RAN.with(|c| c.replace(true)) {
                unsafe {
                    run_tls_callbacks(&tls_cbs, base, 3);
                }
            }
            worker_args.env.threading.cleanup_current_thread_tls_fls();
            match outcome {
                GuestCallOutcome::Returned(c) | GuestCallOutcome::ExitedViaJump(c) => c,
            }
        }),
        &env.recorder,
    ) else {
        let mut count = env
            .active_workers
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *count = count.saturating_sub(1);
        if *count == 0 {
            env.active_workers.1.notify_all();
        }
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    };

    if let Some(g) = gate {
        env.suspended_threads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, g);
    }

    let real_tid = {
        let mut g = tid_tx
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while g.is_none() {
            g = tid_tx
                .1
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        g.unwrap_or(fallback_tid)
    };
    env.thread_os_tids
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, real_tid);
    if !out_tid.is_null() {
        *out_tid = real_tid;
    }
    set_last_error(0);
    handle as usize as *mut c_void
}

unsafe extern "win64" fn hle_suspend_thread(_h_thread: *mut c_void) -> u32 {
    set_last_error(0);
    0
}

unsafe extern "win64" fn hle_get_thread_priority(_h_thread: *mut c_void) -> i32 {
    set_last_error(0);
    0 // THREAD_PRIORITY_NORMAL
}

unsafe extern "win64" fn hle_set_thread_priority(_h_thread: *mut c_void, _priority: i32) -> i32 {
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_get_thread_context(
    _h_thread: *mut c_void,
    lp_context: *mut u8,
) -> i32 {
    if lp_context.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_set_thread_context(
    _h_thread: *mut c_void,
    lp_context: *const u8,
) -> i32 {
    if lp_context.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_is_dbcs_lead_byte_ex(_code_page: u32, _test_char: u8) -> i32 {
    0
}

unsafe extern "win64" fn hle_resume_thread(h_thread: *mut c_void) -> u32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return u32::MAX;
    };
    let key = h_thread as usize as u64;
    if let Some(gate) = env
        .suspended_threads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&key)
    {
        let mut paused = gate
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = u32::from(*paused);
        *paused = false;
        gate.1.notify_all();
        return prev;
    }
    0
}

unsafe extern "win64" fn hle_get_thread_id(h_thread: *mut c_void) -> u32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = h_thread as usize as u64;
    let tid = env
        .thread_os_tids
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .copied()
        .or_else(|| env.threading.thread_win_tid(h))
        .unwrap_or(0);
    tid
}

unsafe extern "win64" fn hle_get_exit_code_thread(
    h_thread: *mut c_void,
    lp_exit_code: *mut u32,
) -> i32 {
    if lp_exit_code.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = h_thread as usize as u64;
    if let Some(&code) = env
        .terminated_thread_exit_codes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
    {
        *lp_exit_code = code;
        set_last_error(0);
        return 1;
    }
    if let Some(code) = env.threading.thread_exit_code(h) {
        *lp_exit_code = code;
        set_last_error(0);
        1
    } else if env.threading.thread_win_tid(h).is_some() {
        *lp_exit_code = STILL_ACTIVE;
        set_last_error(0);
        1
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

unsafe extern "win64" fn hle_create_event_w(
    _attrs: *mut c_void,
    manual_reset: i32,
    initial_state: i32,
    _name: *const u16,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let h = env
        .threading
        .create_event(manual_reset != 0, initial_state != 0, &env.recorder);
    set_last_error(0);
    h as usize as *mut c_void
}

unsafe extern "win64" fn hle_create_event_a(
    attrs: *mut c_void,
    manual_reset: i32,
    initial_state: i32,
    _name: *const u8,
) -> *mut c_void {
    hle_create_event_w(attrs, manual_reset, initial_state, ptr::null())
}

unsafe extern "win64" fn hle_set_event(h_event: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(
        env.threading
            .set_event(h_event as usize as u64, &env.recorder),
    )
}

unsafe extern "win64" fn hle_reset_event(h_event: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(
        env.threading
            .reset_event(h_event as usize as u64, &env.recorder),
    )
}

#[allow(clippy::declare_interior_mutable_const)]
const SLIST_SHARD_INIT: Mutex<()> = Mutex::new(());
static SLIST_SHARDS: [Mutex<()>; 64] = [SLIST_SHARD_INIT; 64];

#[inline]
fn slist_shard_for(head_addr: usize) -> &'static Mutex<()> {
    &SLIST_SHARDS[(head_addr >> 4) & 63]
}

unsafe extern "win64" fn hle_initialize_slist_head(list_head: *mut [u64; 2]) {
    if list_head.is_null() {
        return;
    }
    let _g = slist_shard_for(list_head as usize)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    ptr::write_unaligned(list_head, [0u64, 0u64]);
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "KERNEL32.dll",
            "InitializeSListHead",
            HleCallDisposition::Handled,
        );
    }
}

unsafe extern "win64" fn hle_interlocked_push_entry_slist(
    list_head: *mut [u64; 2],
    list_entry: *mut u64,
) -> *mut u64 {
    if list_head.is_null() || list_entry.is_null() {
        return ptr::null_mut();
    }
    let _g = slist_shard_for(list_head as usize)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let [w0, w1] = ptr::read_unaligned(list_head);
    let old_first = w1 as usize as *mut u64;
    ptr::write_unaligned(list_entry, old_first as usize as u64);
    let depth = ((w0 & 0xFFFF) as u16).wrapping_add(1);
    let seq = (w0 >> 16).wrapping_add(1);
    let new_w0 = u64::from(depth) | (seq << 16);
    ptr::write_unaligned(list_head, [new_w0, list_entry as usize as u64]);
    old_first
}

unsafe extern "win64" fn hle_interlocked_pop_entry_slist(list_head: *mut [u64; 2]) -> *mut u64 {
    if list_head.is_null() {
        return ptr::null_mut();
    }
    let _g = slist_shard_for(list_head as usize)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let [w0, w1] = ptr::read_unaligned(list_head);
    if w1 == 0 {
        return ptr::null_mut();
    }
    let first = w1 as usize as *mut u64;
    let next = ptr::read_unaligned(first);
    let depth = ((w0 & 0xFFFF) as u16).wrapping_sub(1);
    let seq = (w0 >> 16).wrapping_add(1);
    let new_w0 = u64::from(depth) | (seq << 16);
    ptr::write_unaligned(list_head, [new_w0, next]);
    first
}

unsafe extern "win64" fn hle_interlocked_flush_slist(list_head: *mut [u64; 2]) -> *mut u64 {
    if list_head.is_null() {
        return ptr::null_mut();
    }
    let _g = slist_shard_for(list_head as usize)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let [w0, w1] = ptr::read_unaligned(list_head);
    let seq = (w0 >> 16).wrapping_add(1);
    ptr::write_unaligned(list_head, [seq << 16, 0]);
    w1 as usize as *mut u64
}

unsafe extern "win64" fn hle_query_depth_slist(list_head: *const [u64; 2]) -> u16 {
    if list_head.is_null() {
        return 0;
    }
    let _g = slist_shard_for(list_head as usize)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let [w0, _] = ptr::read_unaligned(list_head);
    (w0 & 0xFFFF) as u16
}

unsafe extern "win64" fn hle_lstrlen_w(s: *const u16) -> i32 {
    if s.is_null() {
        return 0;
    }
    let mut len = 0usize;
    while *s.add(len) != 0 {
        len += 1;
    }
    i32::try_from(len).unwrap_or(i32::MAX)
}

unsafe extern "win64" fn hle_lstrlen_a(s: *const u8) -> i32 {
    if s.is_null() {
        return 0;
    }
    let mut len = 0usize;
    while *s.add(len) != 0 {
        len += 1;
    }
    i32::try_from(len).unwrap_or(i32::MAX)
}

unsafe extern "win64" fn hle_create_mutex_w(
    _attrs: *mut c_void,
    initial_owner: i32,
    name: *const u16,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let name_str = read_wstr(name);
    let (h, already_exists) =
        env.threading
            .create_mutex(initial_owner != 0, name_str.as_deref(), &env.recorder);
    set_last_error(if already_exists {
        ERROR_ALREADY_EXISTS
    } else {
        0
    });
    h as usize as *mut c_void
}

unsafe extern "win64" fn hle_create_mutex_a(
    _attrs: *mut c_void,
    initial_owner: i32,
    name: *const u8,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let name_str = read_cstr(name);
    let (h, already_exists) =
        env.threading
            .create_mutex(initial_owner != 0, name_str.as_deref(), &env.recorder);
    set_last_error(if already_exists {
        ERROR_ALREADY_EXISTS
    } else {
        0
    });
    h as usize as *mut c_void
}

unsafe extern "win64" fn hle_create_mutex_ex_w(
    attrs: *mut c_void,
    name: *const u16,
    flags: u32,
    _access: u32,
) -> *mut c_void {
    const CREATE_MUTEX_INITIAL_OWNER: u32 = 0x0000_0001;
    hle_create_mutex_w(
        attrs,
        i32::from((flags & CREATE_MUTEX_INITIAL_OWNER) != 0),
        name,
    )
}

unsafe extern "win64" fn hle_create_mutex_ex_a(
    attrs: *mut c_void,
    name: *const u8,
    flags: u32,
    _access: u32,
) -> *mut c_void {
    const CREATE_MUTEX_INITIAL_OWNER: u32 = 0x0000_0001;
    hle_create_mutex_a(
        attrs,
        i32::from((flags & CREATE_MUTEX_INITIAL_OWNER) != 0),
        name,
    )
}

unsafe extern "win64" fn hle_open_mutex_w(
    _access: u32,
    _inherit: i32,
    name: *const u16,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let Some(name_str) = read_wstr(name) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    match env.threading.open_mutex(&name_str, &env.recorder) {
        Some(h) => {
            set_last_error(0);
            h as usize as *mut c_void
        }
        None => {
            set_last_error(ERROR_FILE_NOT_FOUND);
            ptr::null_mut()
        }
    }
}

unsafe extern "win64" fn hle_open_mutex_a(
    _access: u32,
    _inherit: i32,
    name: *const u8,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let Some(name_str) = read_cstr(name) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    match env.threading.open_mutex(&name_str, &env.recorder) {
        Some(h) => {
            set_last_error(0);
            h as usize as *mut c_void
        }
        None => {
            set_last_error(ERROR_FILE_NOT_FOUND);
            ptr::null_mut()
        }
    }
}

unsafe extern "win64" fn hle_release_mutex(h_mutex: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    match env
        .threading
        .release_mutex(h_mutex as usize as u64, &env.recorder)
    {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(err) => {
            set_last_error(err);
            0
        }
    }
}

unsafe extern "win64" fn hle_create_semaphore_w(
    _attrs: *mut c_void,
    initial_count: i32,
    maximum_count: i32,
    name: *const u16,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    match env
        .threading
        .create_semaphore(initial_count, maximum_count, &env.recorder)
    {
        Ok(h) => {
            if let Some(sem_name) = read_wstr(name) {
                let key = sem_name.trim().to_owned();
                if !key.is_empty() {
                    env.named_semaphores
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .entry(key)
                        .or_insert(h);
                }
            }
            set_last_error(0);
            h as usize as *mut c_void
        }
        Err(_) => {
            set_last_error(87);
            ptr::null_mut()
        }
    }
}

unsafe extern "win64" fn hle_create_semaphore_a(
    attrs: *mut c_void,
    initial_count: i32,
    maximum_count: i32,
    name: *const u8,
) -> *mut c_void {
    if let Some(s) = read_cstr(name) {
        let mut wide: Vec<u16> = s.encode_utf16().collect();
        wide.push(0);
        return hle_create_semaphore_w(attrs, initial_count, maximum_count, wide.as_ptr());
    }
    hle_create_semaphore_w(attrs, initial_count, maximum_count, ptr::null())
}

unsafe extern "win64" fn hle_open_semaphore_a(
    _desired_access: u32,
    _inherit_handle: i32,
    name: *const u8,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "OpenSemaphoreA",
        HleCallDisposition::Handled,
    );
    let Some(sem_name) = read_cstr(name) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let key = sem_name.trim();
    if key.is_empty() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let found = env
        .named_semaphores
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(key)
        .copied();
    if let Some(h) = found {
        set_last_error(0);
        h as usize as *mut c_void
    } else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        ptr::null_mut()
    }
}

unsafe extern "win64" fn hle_cancel_synchronous_io(h_thread: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "CancelSynchronousIo",
        HleCallDisposition::Handled,
    );
    if h_thread.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(1168); // ERROR_NOT_FOUND (no pending synchronous I/O)
    0
}

unsafe extern "win64" fn hle_queue_user_work_item(
    function: *const c_void,
    context: *mut c_void,
    _flags: u32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "QueueUserWorkItem",
        HleCallDisposition::Handled,
    );
    if function.is_null()
        || !GuestThreadGuard::owns(&env.input_runtime)
        || env.guest_exited.load(Ordering::Acquire)
        || env.input_runtime.output_closed()
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let h = hle_create_thread(ptr::null_mut(), 0, function, context, 0, ptr::null_mut());
    if h.is_null() {
        return 0;
    }
    let _ = env.threading.close_handle(h as usize as u64, &env.recorder);
    set_last_error(0);
    1
}

unsafe extern "win64" fn tp_work_trampoline(pack: *mut c_void) -> u32 {
    if pack.is_null() {
        return 0;
    }
    let boxed = unsafe { Box::from_raw(pack.cast::<(u64, u64, u64)>()) };
    let (cb, ctx, work_ptr) = *boxed;
    let func: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) =
        unsafe { std::mem::transmute(cb as usize) };
    unsafe {
        func(
            ptr::null_mut(),
            ctx as usize as *mut c_void,
            work_ptr as usize as *mut c_void,
        )
    };
    0
}

unsafe extern "win64" fn hle_create_threadpool_work(
    pfnwk: *const c_void,
    pv: *mut c_void,
    _pcbe: *const c_void,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "CreateThreadpoolWork",
        HleCallDisposition::Handled,
    );
    if pfnwk.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let handle = env.next_tp_work.fetch_add(1, Ordering::Relaxed) as usize;
    env.tp_works
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, (pfnwk as usize as u64, pv as usize as u64));
    set_last_error(0);
    handle as *mut c_void
}

unsafe extern "win64" fn hle_submit_threadpool_work(pwk: *mut c_void) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "SubmitThreadpoolWork",
        HleCallDisposition::Handled,
    );
    let entry = env
        .tp_works
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(pwk as usize))
        .copied();
    let Some((cb, ctx)) = entry else {
        return;
    };
    let pack = Box::into_raw(Box::new((cb, ctx, pwk as usize as u64))).cast::<c_void>();
    let h = hle_create_thread(
        ptr::null_mut(),
        0,
        tp_work_trampoline as *const () as *const c_void,
        pack,
        0,
        ptr::null_mut(),
    );
    if h.is_null() {
        unsafe { drop(Box::from_raw(pack.cast::<(u64, u64, u64)>())) };
    } else {
        let _ = env.threading.close_handle(h as usize as u64, &env.recorder);
    }
}

unsafe extern "win64" fn hle_close_threadpool_work(pwk: *mut c_void) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "CloseThreadpoolWork",
        HleCallDisposition::Handled,
    );
    env.tp_works
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(pwk as usize));
}

unsafe extern "win64" fn hle_free_library_when_callback_returns(
    _pci: *mut c_void,
    _mod_handle: *mut c_void,
) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "KERNEL32.dll",
            "FreeLibraryWhenCallbackReturns",
            HleCallDisposition::Handled,
        );
    }
}

unsafe extern "win64" fn hle_create_semaphore_ex_w(
    attrs: *mut c_void,
    initial_count: i32,
    maximum_count: i32,
    name: *const u16,
    _flags: u32,
    _access: u32,
) -> *mut c_void {
    hle_create_semaphore_w(attrs, initial_count, maximum_count, name)
}

unsafe extern "win64" fn hle_release_semaphore(
    h_sem: *mut c_void,
    release_count: i32,
    prev_count: *mut i32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    match env
        .threading
        .release_semaphore(h_sem as usize as u64, release_count, &env.recorder)
    {
        Ok(prev) => {
            if !prev_count.is_null() {
                *prev_count = prev;
            }
            set_last_error(0);
            1
        }
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("invalid semaphore") {
                set_last_error(ERROR_INVALID_HANDLE);
            } else if msg.contains("exceeds max_count") || msg.contains("overflow") {
                set_last_error(298); // ERROR_TOO_MANY_POSTS
            } else {
                set_last_error(ERROR_INVALID_PARAMETER);
            }
            0
        }
    }
}

unsafe extern "win64" fn hle_create_waitable_timer_ex_w(
    _attrs: *mut c_void,
    _name: *const u16,
    flags: u32,
    _access: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let h = env.threading.create_waitable_timer_ex(flags, &env.recorder);
    h as usize as *mut c_void
}

unsafe extern "win64" fn hle_create_waitable_timer_w(
    attrs: *mut c_void,
    manual_reset: i32,
    name: *const u16,
) -> *mut c_void {
    hle_create_waitable_timer_ex_w(attrs, name, u32::from(manual_reset != 0), 0)
}

unsafe extern "win64" fn hle_set_waitable_timer_ex(
    timer: *mut c_void,
    due_time: *const i64,
    period: i32,
    _completion_routine: *const c_void,
    _arg: *mut c_void,
    _wake_ctx: *mut c_void,
    tolerable_delay: u32,
) -> i32 {
    let mut exited_code = None;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return 0;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            0
        } else {
            let due = if due_time.is_null() { 0 } else { *due_time };
            match env.threading.set_waitable_timer_ex(
                timer as usize as u64,
                due,
                period,
                None,
                tolerable_delay,
                &env.recorder,
            ) {
                Ok(ok) => i32::from(ok),
                Err(_) => {
                    set_last_error(6);
                    0
                }
            }
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    res
}

unsafe extern "win64" fn hle_set_waitable_timer(
    timer: *mut c_void,
    due_time: *const i64,
    period: i32,
    _completion_routine: *const c_void,
    _arg: *mut c_void,
    _resume: i32,
) -> i32 {
    hle_set_waitable_timer_ex(
        timer,
        due_time,
        period,
        ptr::null(),
        ptr::null_mut(),
        ptr::null_mut(),
        0,
    )
}

unsafe extern "win64" fn hle_cancel_waitable_timer(timer: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(
        env.threading
            .cancel_waitable_timer(timer as usize as u64, &env.recorder),
    )
}

unsafe extern "win64" fn hle_wait_for_single_object(handle: *mut c_void, timeout_ms: u32) -> u32 {
    let mut exited_code = None;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return WAIT_FAILED;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            WAIT_FAILED
        } else {
            let h = handle as usize as u64;
            if env
                .terminated_thread_exit_codes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&h)
            {
                0
            } else {
                let r = env
                    .threading
                    .wait_for_single_object(h, timeout_ms, &env.recorder);
                if let Some(code) = process_exit_code_if_exited(&env) {
                    exited_code = Some(code);
                }
                r
            }
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    res
}

unsafe extern "win64" fn hle_wait_for_multiple_objects(
    count: u32,
    handles: *const *mut c_void,
    wait_all: i32,
    timeout_ms: u32,
) -> u32 {
    if count == 0 || handles.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return WAIT_FAILED;
    }
    let mut exited_code = None;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return WAIT_FAILED;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            WAIT_FAILED
        } else {
            let hs: Vec<u64> = std::slice::from_raw_parts(handles, count as usize)
                .iter()
                .map(|&p| p as usize as u64)
                .collect();
            let r = env.threading.wait_for_multiple_objects(
                &hs,
                wait_all != 0,
                timeout_ms,
                &env.recorder,
            );
            if let Some(code) = process_exit_code_if_exited(&env) {
                exited_code = Some(code);
            }
            r
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    res
}

unsafe extern "win64" fn hle_initialize_srw_lock(lock: *mut c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.threading
            .initialize_srw_lock(lock as usize as u64, &env.recorder);
    }
}

unsafe extern "win64" fn hle_acquire_srw_lock_exclusive(lock: *mut c_void) {
    let exited_code = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            Some(code)
        } else {
            env.threading
                .acquire_srw_lock_exclusive(lock as usize as u64, &env.recorder);
            process_exit_code_if_exited(&env)
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
}

unsafe extern "win64" fn hle_try_acquire_srw_lock_exclusive(lock: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(
        env.threading
            .try_acquire_srw_lock_exclusive(lock as usize as u64, &env.recorder),
    )
}

unsafe extern "win64" fn hle_release_srw_lock_exclusive(lock: *mut c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.threading
            .release_srw_lock_exclusive(lock as usize as u64, &env.recorder);
    }
}

unsafe extern "win64" fn hle_acquire_srw_lock_shared(lock: *mut c_void) {
    let exited_code = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            Some(code)
        } else {
            env.threading
                .acquire_srw_lock_shared(lock as usize as u64, &env.recorder);
            process_exit_code_if_exited(&env)
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
}

unsafe extern "win64" fn hle_try_acquire_srw_lock_shared(lock: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(
        env.threading
            .try_acquire_srw_lock_shared(lock as usize as u64, &env.recorder),
    )
}

unsafe extern "win64" fn hle_release_srw_lock_shared(lock: *mut c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.threading
            .release_srw_lock_shared(lock as usize as u64, &env.recorder);
    }
}

unsafe extern "win64" fn hle_initialize_condition_variable(cv: *mut c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.threading
            .initialize_condition_variable(cv as usize as u64, &env.recorder);
    }
}

unsafe extern "win64" fn hle_sleep_condition_variable_srw(
    cv: *mut c_void,
    lock: *mut c_void,
    timeout_ms: u32,
    flags: u32,
) -> i32 {
    let mut exited_code = None;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return 0;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            0
        } else {
            let ok = env.threading.sleep_condition_variable_srw(
                cv as usize as u64,
                lock as usize as u64,
                timeout_ms,
                flags,
                &env.recorder,
            );
            if let Some(code) = process_exit_code_if_exited(&env) {
                exited_code = Some(code);
            }
            i32::from(ok)
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    res
}

unsafe extern "win64" fn hle_wake_condition_variable(cv: *mut c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.threading
            .wake_condition_variable(cv as usize as u64, &env.recorder);
    }
}

unsafe extern "win64" fn hle_wake_all_condition_variable(cv: *mut c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.threading
            .wake_all_condition_variable(cv as usize as u64, &env.recorder);
    }
}

unsafe extern "win64" fn hle_wait_on_address(
    address: *const c_void,
    compare_address: *const c_void,
    address_size: usize,
    timeout_ms: u32,
) -> i32 {
    if address.is_null() || compare_address.is_null() || !matches!(address_size, 1 | 2 | 4 | 8) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut exited_code = None;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return 0;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            0
        } else {
            let cmp_bytes = std::slice::from_raw_parts(compare_address.cast::<u8>(), address_size);
            let ok = env.threading.wait_on_address_with_reader(
                address as usize as u64,
                cmp_bytes,
                timeout_ms,
                |addr, dst| {
                    ptr::copy_nonoverlapping(
                        addr as usize as *const u8,
                        dst.as_mut_ptr(),
                        dst.len(),
                    );
                    true
                },
                &env.recorder,
            );
            if let Some(code) = process_exit_code_if_exited(&env) {
                exited_code = Some(code);
            }
            if ok {
                set_last_error(0);
                1
            } else {
                set_last_error(1460); // ERROR_TIMEOUT
                0
            }
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    res
}

unsafe extern "win64" fn hle_wake_by_address_single(address: *const c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.threading
            .wake_by_address_single(address as usize as u64, &env.recorder);
    }
}

unsafe extern "win64" fn hle_wake_by_address_all(address: *const c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.threading
            .wake_by_address_all(address as usize as u64, &env.recorder);
    }
}

fn get_or_init_crit_sec(env: &LinuxExecEnv, addr: u64) -> Arc<ReentrantCritSec> {
    let mut map = env
        .crit_secs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Arc::clone(map.entry(addr).or_insert_with(ReentrantCritSec::new))
}

unsafe extern "win64" fn hle_init_crit_sec(cs: *mut c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        let _ = get_or_init_crit_sec(&env, cs as usize as u64);
    }
}

unsafe extern "win64" fn hle_init_crit_sec_spin(cs: *mut c_void, _spin: u32) -> i32 {
    hle_init_crit_sec(cs);
    1
}

unsafe extern "win64" fn hle_init_crit_sec_ex(cs: *mut c_void, _spin: u32, _flags: u32) -> i32 {
    hle_init_crit_sec(cs);
    1
}

unsafe extern "win64" fn hle_enter_crit_sec(cs: *mut c_void) {
    let exited_code = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            Some(code)
        } else {
            let cs_arc = get_or_init_crit_sec(&env, cs as usize as u64);
            let _entered = cs_arc.enter_interruptible(&env.guest_exited);
            process_exit_code_if_exited(&env)
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
}

unsafe extern "win64" fn hle_try_enter_crit_sec(cs: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(get_or_init_crit_sec(&env, cs as usize as u64).try_enter())
}

unsafe extern "win64" fn hle_leave_crit_sec(cs: *mut c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        get_or_init_crit_sec(&env, cs as usize as u64).leave();
    }
}

unsafe extern "win64" fn hle_delete_crit_sec(cs: *mut c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.crit_secs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(cs as usize as u64));
    }
}

unsafe extern "win64" fn hle_sleep_condition_variable_cs(
    cv: *mut c_void,
    cs: *mut c_void,
    timeout_ms: u32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let cs_arc = get_or_init_crit_sec(&env, cs as usize as u64);
    let ok = env.threading.sleep_condition_variable_with_unlock(
        cv as usize as u64,
        timeout_ms,
        || cs_arc.leave(),
        || cs_arc.enter(),
        "SleepConditionVariableCS",
        &env.recorder,
    );
    if ok {
        set_last_error(0);
        1
    } else {
        set_last_error(1460); // ERROR_TIMEOUT
        0
    }
}

unsafe extern "win64" fn hle_init_once_initialize(once: *mut usize) {
    if !once.is_null() {
        *once = 0;
        if let Some(env) = LinuxExecEnv::get_env() {
            env.threading
                .init_once_initialize(once as usize as u64, &env.recorder);
        }
    }
}

unsafe extern "win64" fn hle_init_once_begin_initialize(
    once: *mut usize,
    flags: u32,
    pending: *mut i32,
    context: *mut *mut c_void,
) -> i32 {
    if once.is_null() || pending.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        *pending = 0;
        return 0;
    };
    let Ok(res) =
        env.threading
            .init_once_begin_initialize(once as usize as u64, flags, &env.recorder)
    else {
        *pending = 0;
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    *pending = i32::from(res.pending);
    if res.succeeded && !res.pending {
        let ctx_val = res.context as usize;
        if !context.is_null() {
            *context = ctx_val as *mut c_void;
        }
        let atomic = &*(once.cast::<std::sync::atomic::AtomicUsize>());
        atomic.store((ctx_val & !3) | 2, Ordering::Release);
    }
    i32::from(res.succeeded)
}

unsafe extern "win64" fn hle_init_once_complete(
    once: *mut usize,
    flags: u32,
    context: *mut c_void,
) -> i32 {
    if once.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let ok = env.threading.init_once_complete(
        once as usize as u64,
        flags,
        context as usize as u64,
        &env.recorder,
    );
    if ok {
        let atomic = &*(once.cast::<std::sync::atomic::AtomicUsize>());
        if (flags & INIT_ONCE_INIT_FAILED) != 0 {
            atomic.store(0, Ordering::Release);
        } else {
            atomic.store((context as usize & !3) | 2, Ordering::Release);
        }
        set_last_error(0);
    } else if (flags & INIT_ONCE_ASYNC) != 0 {
        set_last_error(ERROR_ALREADY_EXISTS);
    } else {
        set_last_error(ERROR_INVALID_PARAMETER);
    }
    i32::from(ok)
}

unsafe extern "win64" fn hle_init_once_execute_once(
    once: *mut usize,
    init_fn: *const c_void,
    param: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    let mut pending = 0i32;
    if hle_init_once_begin_initialize(once, 0, &mut pending, context) == 0 {
        return 0;
    }
    if pending != 0 {
        if init_fn.is_null() {
            let _ = hle_init_once_complete(once, INIT_ONCE_INIT_FAILED, ptr::null_mut());
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let f: unsafe extern "win64" fn(*mut usize, *mut c_void, *mut *mut c_void) -> i32 =
            std::mem::transmute(init_fn);
        let mut ctx_val = ptr::null_mut();
        let ok = f(once, param, &mut ctx_val);
        if ok != 0 {
            if hle_init_once_complete(once, 0, ctx_val) == 0 {
                return 0;
            }
            if !context.is_null() {
                *context = ctx_val;
            }
        } else {
            let _ = hle_init_once_complete(once, INIT_ONCE_INIT_FAILED, ptr::null_mut());
        }
        return ok;
    }
    1
}

unsafe extern "win64" fn hle_tls_alloc() -> u32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return TLS_OUT_OF_INDEXES;
    };
    env.threading.tls_alloc(&env.recorder)
}

unsafe extern "win64" fn hle_tls_free(slot: u32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let ok = env.threading.tls_free(slot, &env.recorder);
    if ok {
        GuestTeb::set_current_tls_slot(slot, 0);
    }
    i32::from(ok)
}

unsafe extern "win64" fn hle_tls_get_value(slot: u32) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    set_last_error(0);
    env.threading.tls_get_value(slot, &env.recorder) as usize as *mut c_void
}

unsafe extern "win64" fn hle_tls_set_value(slot: u32, val: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let ok = env
        .threading
        .tls_set_value(slot, val as usize as u64, &env.recorder);
    if ok {
        GuestTeb::set_current_tls_slot(slot, val as usize as u64);
    }
    i32::from(ok)
}

unsafe extern "win64" fn hle_fls_alloc(callback: *const c_void) -> u32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return FLS_OUT_OF_INDEXES;
    };
    let cb: Option<al_hle::FlsCallback> = (!callback.is_null()).then(|| {
        let addr = callback as usize;
        FLS_CALLBACKS_ACTIVE.with(|c| c.set(true));
        Arc::new(move |val: u64| {
            let f: unsafe extern "win64" fn(*mut c_void) = std::mem::transmute(addr);
            f(val as usize as *mut c_void);
        }) as al_hle::FlsCallback
    });
    env.threading.fls_alloc(cb, &env.recorder)
}

unsafe extern "win64" fn hle_fls_free(slot: u32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(env.threading.fls_free(slot, &env.recorder))
}

unsafe extern "win64" fn hle_fls_get_value(slot: u32) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    set_last_error(0);
    env.threading.fls_get_value(slot, &env.recorder) as usize as *mut c_void
}

unsafe extern "win64" fn hle_fls_set_value(slot: u32, val: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(
        env.threading
            .fls_set_value(slot, val as usize as u64, &env.recorder),
    )
}

unsafe extern "win64" fn hle_set_thread_description(
    h_thread: *mut c_void,
    desc_w: *const u16,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::E_FAIL;
    };
    if let Some(desc) = read_wstr(desc_w) {
        let tid_key = if h_thread.is_null() || h_thread == (!1usize) as *mut c_void {
            u64::from(GuestTeb::current_thread_id())
        } else {
            h_thread as usize as u64
        };
        let _ = env
            .threading
            .set_thread_description(tid_key, desc, &env.recorder);
        return al_hle::S_OK;
    }
    al_hle::E_FAIL
}

unsafe extern "win64" fn hle_get_thread_description(
    h_thread: *mut c_void,
    p_desc_w: *mut *mut u16,
) -> i32 {
    if p_desc_w.is_null() {
        return al_hle::E_POINTER;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::E_FAIL;
    };
    let tid_key = if h_thread.is_null() || h_thread == (!1usize) as *mut c_void {
        u64::from(GuestTeb::current_thread_id())
    } else {
        h_thread as usize as u64
    };
    let desc = env
        .threading
        .get_thread_description(tid_key, &env.recorder)
        .unwrap_or_default();
    let units = to_wide_z(&desc);
    let buf = hle_local_alloc(0x40, units.len() * 2).cast::<u16>();
    if buf.is_null() {
        return al_hle::E_FAIL;
    }
    ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
    *p_desc_w = buf;
    al_hle::S_OK
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct FiberCpuContext {
    rsp: u64,
    rbp: u64,
    rbx: u64,
    r12: u64,
    r13: u64,
    r14: u64,
    r15: u64,
    rdi: u64,
    rsi: u64,
    rip: u64,
    mxcsr: u32,
    fcw: u16,
    _pad0: u16,
    _pad1: u64,
    xmm: [[u8; 16]; 10],
}

impl Default for FiberCpuContext {
    fn default() -> Self {
        Self {
            rsp: 0,
            rbp: 0,
            rbx: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
            rdi: 0,
            rsi: 0,
            rip: 0,
            mxcsr: 0x1F80,
            fcw: 0x037F,
            _pad0: 0,
            _pad1: 0,
            xmm: [[0u8; 16]; 10],
        }
    }
}

struct LinuxFiberRuntime {
    cpu: UnsafeCell<FiberCpuContext>,
    _stack: Option<LinuxVmMapping>,
    stack_base: AtomicU64,
    stack_limit: AtomicU64,
}

unsafe impl Send for LinuxFiberRuntime {}
unsafe impl Sync for LinuxFiberRuntime {}

std::arch::global_asm!(
    ".pushsection .text,\"ax\",@progbits",
    ".globl al_fiber_swap_context",
    ".type al_fiber_swap_context, @function",
    "al_fiber_swap_context:",
    "test rdi, rdi",
    "jz .Lal_fiber_load",
    "mov rax, [rsp]",
    "lea rcx, [rsp + 8]",
    "mov [rdi + 0x00], rcx",
    "mov [rdi + 0x08], rbp",
    "mov [rdi + 0x10], rbx",
    "mov [rdi + 0x18], r12",
    "mov [rdi + 0x20], r13",
    "mov [rdi + 0x28], r14",
    "mov [rdi + 0x30], r15",
    "mov [rdi + 0x38], rdi",
    "mov [rdi + 0x40], rsi",
    "mov [rdi + 0x48], rax",
    "stmxcsr [rdi + 0x50]",
    "fnstcw [rdi + 0x54]",
    "movdqu [rdi + 0x60], xmm6",
    "movdqu [rdi + 0x70], xmm7",
    "movdqu [rdi + 0x80], xmm8",
    "movdqu [rdi + 0x90], xmm9",
    "movdqu [rdi + 0xa0], xmm10",
    "movdqu [rdi + 0xb0], xmm11",
    "movdqu [rdi + 0xc0], xmm12",
    "movdqu [rdi + 0xd0], xmm13",
    "movdqu [rdi + 0xe0], xmm14",
    "movdqu [rdi + 0xf0], xmm15",
    ".Lal_fiber_load:",
    "mov rbp, [rsi + 0x08]",
    "mov rbx, [rsi + 0x10]",
    "mov r12, [rsi + 0x18]",
    "mov r13, [rsi + 0x20]",
    "mov r14, [rsi + 0x28]",
    "mov r15, [rsi + 0x30]",
    "ldmxcsr [rsi + 0x50]",
    "fldcw [rsi + 0x54]",
    "movdqu xmm6,  [rsi + 0x60]",
    "movdqu xmm7,  [rsi + 0x70]",
    "movdqu xmm8,  [rsi + 0x80]",
    "movdqu xmm9,  [rsi + 0x90]",
    "movdqu xmm10, [rsi + 0xa0]",
    "movdqu xmm11, [rsi + 0xb0]",
    "movdqu xmm12, [rsi + 0xc0]",
    "movdqu xmm13, [rsi + 0xd0]",
    "movdqu xmm14, [rsi + 0xe0]",
    "movdqu xmm15, [rsi + 0xf0]",
    "mov rax, [rsi + 0x48]",
    "mov rdi, [rsi + 0x38]",
    "mov rsp, [rsi + 0x00]",
    "mov rsi, [rsi + 0x40]",
    "cld",
    "jmp rax",
    ".size al_fiber_swap_context, .-al_fiber_swap_context",
    ".popsection",
);

extern "C" {
    fn al_fiber_swap_context(old: *mut FiberCpuContext, new: *const FiberCpuContext);
}

unsafe extern "C" fn al_fiber_trampoline_entry(start_addr: u64, param: u64) -> ! {
    if start_addr >= MIN_VALID_GUEST_ADDR {
        let entry: unsafe extern "win64" fn(*mut c_void) = std::mem::transmute(start_addr as usize);
        entry(param as usize as *mut c_void);
    }
    exit_current_guest_thread(0);
}

unsafe fn active_guest_teb_words() -> Option<*mut u64> {
    let mut gs_base: u64 = 0;
    let rc: i64;
    std::arch::asm!(
        "syscall",
        in("rax") 158u64,    // SYS_arch_prctl
        in("rdi") 0x1004u64, // ARCH_GET_GS
        in("rsi") &mut gs_base,
        lateout("rax") rc,
        lateout("rcx") _,
        lateout("r11") _,
        options(nostack),
    );
    if rc == 0 && gs_base >= MIN_VALID_GUEST_ADDR {
        let words = gs_base as usize as *mut u64;
        // Confirm TEB.Self (offset 0x30) points back to `gs_base`.
        if *words.add(6) == gs_base {
            return Some(words);
        }
    }
    None
}

unsafe extern "win64" fn hle_convert_thread_to_fiber(param: *mut c_void) -> *mut c_void {
    hle_convert_thread_to_fiber_ex(param, 0)
}

unsafe extern "win64" fn hle_convert_thread_to_fiber_ex(
    param: *mut c_void,
    flags: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    match env
        .threading
        .convert_thread_to_fiber_ex(param as usize as u64, flags, &env.recorder)
    {
        Ok(id) => {
            let (stack_base, stack_limit) = if let Some(teb) = active_guest_teb_words() {
                (*teb.add(1), *teb.add(2))
            } else {
                (0, 0)
            };
            env.fiber_contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry(id)
                .or_insert_with(|| {
                    Arc::new(LinuxFiberRuntime {
                        cpu: UnsafeCell::new(FiberCpuContext::default()),
                        _stack: None,
                        stack_base: AtomicU64::new(stack_base),
                        stack_limit: AtomicU64::new(stack_limit),
                    })
                });
            GuestTeb::set_current_fiber_data(param as usize as u64);
            id as usize as *mut c_void
        }
        Err(_) => ptr::null_mut(),
    }
}

unsafe extern "win64" fn hle_convert_fiber_to_thread() -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let cur = env.threading.get_current_fiber(&env.recorder);
    if cur != 0 {
        let _ = env.threading.delete_fiber(cur, &env.recorder);
        env.fiber_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&cur);
    }
    GuestTeb::set_current_fiber_data(0);
    1
}

unsafe extern "win64" fn hle_create_fiber(
    stack_size: usize,
    start_addr: *const c_void,
    param: *mut c_void,
) -> *mut c_void {
    hle_create_fiber_ex(stack_size, stack_size, 0, start_addr, param)
}

unsafe extern "win64" fn hle_create_fiber_ex(
    stack_commit: usize,
    stack_reserve: usize,
    flags: u32,
    start_addr: *const c_void,
    param: *mut c_void,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let raw_stack = stack_reserve.max(stack_commit);
    let usable_bytes = if raw_stack == 0 {
        1024 * 1024
    } else {
        raw_stack.clamp(64 * 1024, 16 * 1024 * 1024)
    }
    .next_multiple_of(PAGE_SIZE);
    let total_bytes = usable_bytes + PAGE_SIZE;
    let Ok(mapping) =
        LinuxVmMapping::map_with_prot_aligned(None, total_bytes, 65_536, LinuxVmProt::ReadWrite)
    else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    };
    let map_base = mapping.base_addr();
    let _ = linux_mprotect_range(map_base, PAGE_SIZE, LinuxVmProt::NoAccess);
    let stack_limit = map_base + PAGE_SIZE as u64;
    let stack_base = map_base + total_bytes as u64;
    let rsp = stack_base - 8;
    *(rsp as usize as *mut u64) = 0;

    let id = env.threading.create_fiber_ex(
        stack_commit,
        stack_reserve,
        flags,
        start_addr as usize as u64,
        param as usize as u64,
        &env.recorder,
    );
    let ctx = FiberCpuContext {
        rsp,
        rdi: start_addr as usize as u64,
        rsi: param as usize as u64,
        rip: al_fiber_trampoline_entry as *const () as usize as u64,
        ..FiberCpuContext::default()
    };
    env.fiber_contexts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            id,
            Arc::new(LinuxFiberRuntime {
                cpu: UnsafeCell::new(ctx),
                _stack: Some(mapping),
                stack_base: AtomicU64::new(stack_base),
                stack_limit: AtomicU64::new(stack_limit),
            }),
        );
    id as usize as *mut c_void
}

unsafe extern "win64" fn hle_switch_to_fiber(fiber: *mut c_void) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    let target_id = fiber as usize as u64;
    let Ok((prev_id, _entry, param)) = env.threading.switch_to_fiber(target_id, &env.recorder)
    else {
        return;
    };
    GuestTeb::set_current_fiber_data(param);
    if prev_id == target_id {
        return;
    }
    let (old_rt, new_rt) = {
        let map = env
            .fiber_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (map.get(&prev_id).cloned(), map.get(&target_id).cloned())
    };
    let Some(new_rt) = new_rt else {
        return;
    };
    if let Some(teb) = active_guest_teb_words() {
        if let Some(old) = old_rt.as_ref() {
            if old.stack_base.load(Ordering::Relaxed) == 0 {
                old.stack_base.store(*teb.add(1), Ordering::Relaxed);
                old.stack_limit.store(*teb.add(2), Ordering::Relaxed);
            }
        }
        let nb = new_rt.stack_base.load(Ordering::Relaxed);
        let nl = new_rt.stack_limit.load(Ordering::Relaxed);
        if nb != 0 && nl != 0 {
            *teb.add(1) = nb;
            *teb.add(2) = nl;
        }
    }
    let old_ptr = old_rt.as_ref().map_or(ptr::null_mut(), |rt| rt.cpu.get());
    let new_ptr = new_rt.cpu.get().cast_const();
    al_fiber_swap_context(old_ptr, new_ptr);
}

unsafe extern "win64" fn hle_delete_fiber(fiber: *mut c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        let id = fiber as usize as u64;
        let cur = env.threading.get_current_fiber(&env.recorder);
        let _ = env.threading.delete_fiber(id, &env.recorder);
        if id != cur {
            env.fiber_contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&id);
        } else {
            exit_current_guest_thread(0);
        }
    }
}

unsafe extern "win64" fn hle_get_current_fiber() -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.threading.get_current_fiber(&env.recorder) as usize as *mut c_void
}

unsafe extern "win64" fn hle_get_fiber_data() -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.threading.get_fiber_data(&env.recorder) as usize as *mut c_void
}

// ---- File I/O (`CreateFileW`, `ReadFile`, `WriteFile`, `GetFileSizeEx`, `SetFilePointerEx`, `FindFirstFile*`) ----

unsafe extern "win64" fn hle_get_std_handle(std_id: i32) -> *mut c_void {
    al_hle::win64_os_ext::default_os_ext()
        .godot_kernel32_batch6
        .get_std_handle(std_id)
}

unsafe extern "win64" fn hle_get_file_type(h_file: *mut c_void) -> u32 {
    use std::io::IsTerminal as _;
    let h = h_file as usize as u64;
    if h == STD_INPUT_SENTINEL {
        return if std::io::stdin().is_terminal() {
            2 // FILE_TYPE_CHAR
        } else {
            FILE_TYPE_PIPE
        };
    }
    if h == STD_OUTPUT_SENTINEL {
        return if std::io::stdout().is_terminal() {
            2 // FILE_TYPE_CHAR
        } else {
            FILE_TYPE_PIPE
        };
    }
    if h == STD_ERROR_SENTINEL {
        return if std::io::stderr().is_terminal() {
            2 // FILE_TYPE_CHAR
        } else {
            FILE_TYPE_PIPE
        };
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        if env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&h)
        {
            return FILE_TYPE_PIPE;
        }
    }
    if h != 0 && h != u64::MAX {
        1 // FILE_TYPE_DISK
    } else {
        0 // FILE_TYPE_UNKNOWN
    }
}

unsafe extern "win64" fn hle_get_console_output_cp() -> u32 {
    al_hle::win64_os_ext::default_os_ext()
        .godot_kernel32_batch6
        .console_output_cp()
}

unsafe extern "win64" fn hle_alloc_console() -> i32 {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("kernel32.dll", "AllocConsole", HleCallDisposition::Handled);
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_free_console() -> i32 {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("kernel32.dll", "FreeConsole", HleCallDisposition::Handled);
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_get_console_mode(h: *mut c_void, mode: *mut u32) -> i32 {
    use std::io::IsTerminal as _;
    let handle = h as usize as u64;
    let is_pipe = (handle == STD_INPUT_SENTINEL && !std::io::stdin().is_terminal())
        || (handle == STD_OUTPUT_SENTINEL && !std::io::stdout().is_terminal())
        || (handle == STD_ERROR_SENTINEL && !std::io::stderr().is_terminal());
    if is_pipe {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !mode.is_null() {
        *mode = 0x0007;
    }
    1
}

unsafe extern "win64" fn hle_set_console_mode(_h: *mut c_void, _mode: u32) -> i32 {
    1
}

unsafe extern "win64" fn hle_write_console_a(
    h_out: *mut c_void,
    buf: *const u8,
    chars: u32,
    written: *mut u32,
    _reserved: *mut c_void,
) -> i32 {
    if buf.is_null() {
        return 0;
    }
    let slice = std::slice::from_raw_parts(buf, chars as usize);
    let h = h_out as usize as u64;
    let res = if h == STD_ERROR_SENTINEL {
        std::io::stderr().write_all(slice)
    } else {
        std::io::stdout().write_all(slice)
    };
    if res.is_ok() {
        if !written.is_null() {
            *written = chars;
        }
        1
    } else {
        0
    }
}

unsafe extern "win64" fn hle_write_console_w(
    h_out: *mut c_void,
    buf: *const u16,
    chars: u32,
    written: *mut u32,
    _reserved: *mut c_void,
) -> i32 {
    if buf.is_null() {
        return 0;
    }
    let units = std::slice::from_raw_parts(buf, chars as usize);
    let text = String::from_utf16_lossy(units);
    let h = h_out as usize as u64;
    let res = if h == STD_ERROR_SENTINEL {
        std::io::stderr().write_all(text.as_bytes())
    } else {
        std::io::stdout().write_all(text.as_bytes())
    };
    if res.is_ok() {
        if !written.is_null() {
            *written = chars;
        }
        1
    } else {
        0
    }
}

fn canonicalize_pipe_name(raw: &str) -> Option<String> {
    let norm = raw.replace('/', "\\").to_ascii_lowercase();
    norm.strip_prefix(r"\\.\pipe\")
        .or_else(|| norm.strip_prefix(r"\\?\pipe\"))
        .map(str::to_owned)
}

fn create_file_common(
    env: &LinuxExecEnv,
    raw_path: &str,
    desired_access: u32,
    creation_disposition: u32,
    sym: &str,
) -> *mut c_void {
    create_file_common_with_flags(env, raw_path, desired_access, creation_disposition, 0, sym)
}

fn create_file_common_with_flags(
    env: &LinuxExecEnv,
    raw_path: &str,
    desired_access: u32,
    creation_disposition: u32,
    flags: u32,
    sym: &str,
) -> *mut c_void {
    env.recorder
        .record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);
    if let Some(pipe_key) = canonicalize_pipe_name(raw_path) {
        let existing = env
            .named_pipe_names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&pipe_key)
            .cloned();
        if let Some(pipe) = existing {
            let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
            env.named_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(h, pipe);
            set_last_error(0);
            return h as usize as *mut c_void;
        }
        set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VAL;
    }
    let host_path = resolve_linux_path(env, raw_path);
    open_linux_host_file_handle(env, host_path, desired_access, creation_disposition, flags)
}

fn open_linux_host_file_handle(
    env: &LinuxExecEnv,
    host_path: PathBuf,
    desired_access: u32,
    creation_disposition: u32,
    flags: u32,
) -> *mut c_void {
    let is_existing_dir = host_path.is_dir();
    let want_read = (desired_access & 0x8000_0000) != 0
        || (desired_access & 0x1000_0000) != 0
        || (desired_access & 0x0001) != 0
        || desired_access == 0;
    let mut want_write = (desired_access & 0x4000_0000) != 0
        || (desired_access & 0x1000_0000) != 0
        || (desired_access & 0x0002) != 0;
    let mut want_append = (desired_access & 0x0004) != 0 && !want_write;
    if is_existing_dir && matches!(creation_disposition, 3 | 4) {
        // Linux cannot open a directory fd with O_WRONLY/O_RDWR; keep directory handles read-only.
        want_write = false;
        want_append = false;
    }

    let mut opts = OpenOptions::new();
    let need_read = want_read || want_write || (!want_write && !want_append);
    opts.read(need_read)
        .write(want_write || want_append)
        .append(want_append);

    match creation_disposition {
        1 => {
            // CREATE_NEW
            opts.write(true).create_new(true);
        }
        2 => {
            // CREATE_ALWAYS
            opts.write(true).create(true).truncate(true);
        }
        3 => {
            // OPEN_EXISTING
        }
        4 => {
            // OPEN_ALWAYS
            if !is_existing_dir {
                opts.write(true).create(true);
            }
        }
        5 => {
            // TRUNCATE_EXISTING
            opts.write(true).truncate(true);
        }
        _ => {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VAL;
        }
    }

    let delete_on_close = (flags & FILE_FLAG_DELETE_ON_CLOSE) != 0;
    let _backup_semantics = (flags & FILE_FLAG_BACKUP_SEMANTICS) != 0;
    match opts.open(&host_path) {
        Ok(file) => {
            let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
            env.files
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(
                    h,
                    Arc::new(Mutex::new(LinuxOpenFile {
                        file,
                        cursor: 0,
                        host_path,
                        delete_on_close,
                        dir_enum: None,
                    })),
                );
            set_last_error(0);
            h as usize as *mut c_void
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            INVALID_HANDLE_VAL
        }
    }
}

unsafe extern "win64" fn hle_reopen_file(
    original_file: *mut c_void,
    desired_access: u32,
    _share_mode: u32,
    flags: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_HANDLE_VAL;
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", "ReOpenFile", HleCallDisposition::Handled);
    let h = original_file as usize as u64;
    let host_path = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .map(|arc| {
            arc.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .host_path
                .clone()
        });
    let Some(host_path) = host_path else {
        set_last_error(ERROR_INVALID_HANDLE);
        return INVALID_HANDLE_VAL;
    };
    open_linux_host_file_handle(&env, host_path, desired_access, 3, flags)
}

unsafe extern "win64" fn hle_create_file_w(
    file_name: *const u16,
    desired_access: u32,
    _share_mode: u32,
    _sec_attrs: *mut c_void,
    creation_disposition: u32,
    flags: u32,
    _template: *mut c_void,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_HANDLE_VAL;
    };
    let Some(path) = read_wstr(file_name) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    };
    create_file_common_with_flags(
        &env,
        &path,
        desired_access,
        creation_disposition,
        flags,
        "CreateFileW",
    )
}

unsafe extern "win64" fn hle_create_file2(
    file_name: *const u16,
    desired_access: u32,
    _share_mode: u32,
    creation_disposition: u32,
    extended_params: *mut c_void,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_HANDLE_VAL;
    };
    let Some(path) = read_wstr(file_name) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    };
    let flags = if !extended_params.is_null() {
        let dw_size = ptr::read_unaligned(extended_params.cast::<u32>());
        if dw_size >= 12 {
            ptr::read_unaligned(extended_params.cast::<u32>().add(2))
        } else {
            0
        }
    } else {
        0
    };
    create_file_common_with_flags(
        &env,
        &path,
        desired_access,
        creation_disposition,
        flags,
        "CreateFile2",
    )
}

unsafe extern "win64" fn hle_create_file_a(
    file_name: *const u8,
    desired_access: u32,
    _share_mode: u32,
    _sec_attrs: *mut c_void,
    creation_disposition: u32,
    flags: u32,
    _template: *mut c_void,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_HANDLE_VAL;
    };
    let Some(path) = read_cstr(file_name) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    };
    create_file_common_with_flags(
        &env,
        &path,
        desired_access,
        creation_disposition,
        flags,
        "CreateFileA",
    )
}

unsafe extern "win64" fn hle_read_file(
    h_file: *mut c_void,
    buf: *mut u8,
    bytes_to_read: u32,
    bytes_read: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    if !bytes_read.is_null() {
        *bytes_read = 0;
    }
    if buf.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", "ReadFile", HleCallDisposition::Handled);
    let h = h_file as usize as u64;
    if h == STD_INPUT_SENTINEL {
        let slice = std::slice::from_raw_parts_mut(buf, bytes_to_read as usize);
        return match std::io::stdin().read(slice) {
            Ok(n) => {
                if !bytes_read.is_null() {
                    *bytes_read = n as u32;
                }
                set_last_error(0);
                1
            }
            Err(err) => {
                set_last_error(io_err_to_win32(&err));
                0
            }
        };
    }
    if let Some(pipe) = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned()
    {
        let slice = std::slice::from_raw_parts_mut(buf, bytes_to_read as usize);
        let mut pg = pipe
            .buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pg.is_empty() && bytes_to_read > 0 && !overlapped.is_null() {
            drop(pg);
            let ov_u64 = overlapped.cast::<u64>();
            *ov_u64 = u64::from(STATUS_PENDING_NT as u32);
            *ov_u64.add(1) = 0;
            set_last_error(ERROR_IO_PENDING_ERR);
            return 0;
        }
        let n = pg.len().min(slice.len());
        for slot in &mut slice[..n] {
            *slot = pg.pop_front().unwrap_or(0);
        }
        drop(pg);
        if !bytes_read.is_null() {
            *bytes_read = n as u32;
        }
        if !overlapped.is_null() {
            complete_guest_overlapped(&env, h, overlapped, n as u32);
        }
        set_last_error(0);
        return 1;
    }
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    let Some(entry) = entry else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let pos = if !overlapped.is_null() {
        let ov_u32 = overlapped.cast::<u32>();
        let low = u64::from(*ov_u32.add(4));
        let high = u64::from(*ov_u32.add(5));
        (high << 32) | low
    } else {
        guard.cursor
    };
    if let Err(err) = guard.file.seek(SeekFrom::Start(pos)) {
        set_last_error(io_err_to_win32(&err));
        return 0;
    }
    let slice = std::slice::from_raw_parts_mut(buf, bytes_to_read as usize);
    let mut total = 0usize;
    while total < slice.len() {
        match guard.file.read(&mut slice[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => {
                set_last_error(io_err_to_win32(&err));
                return 0;
            }
        }
    }
    if overlapped.is_null() {
        guard.cursor = guard.cursor.saturating_add(total as u64);
    } else if bytes_to_read > 0 && total == 0 {
        complete_guest_overlapped_status(&env, h, overlapped, 0xC000_0011, 0);
        if !bytes_read.is_null() {
            *bytes_read = 0;
        }
        set_last_error(ERROR_HANDLE_EOF);
        return 0;
    } else {
        complete_guest_overlapped(&env, h, overlapped, total as u32);
    }
    if !bytes_read.is_null() {
        *bytes_read = total as u32;
    }
    set_last_error(0);
    1
}

unsafe fn complete_guest_overlapped_status(
    env: &LinuxExecEnv,
    file_h: u64,
    overlapped: *mut c_void,
    nt_status: u64,
    bytes_transferred: u32,
) {
    let ov_u64 = overlapped.cast::<u64>();
    *ov_u64 = nt_status;
    *ov_u64.add(1) = u64::from(bytes_transferred);
    let h_ev = *ov_u64.add(3);
    if (h_ev & !1usize as u64) != 0 {
        let _ = env.threading.set_event(h_ev & !1u64, &env.recorder);
    }
    if (h_ev & 1) == 0 {
        let iocp_assoc = env
            .iocp_file_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&file_h)
            .copied();
        if let Some((port, key)) = iocp_assoc {
            let _ = env.async_io.post_queued_completion_status(
                port,
                bytes_transferred,
                key,
                overlapped as usize as u64,
                &env.recorder,
            );
        }
    }
}

unsafe fn complete_guest_overlapped(
    env: &LinuxExecEnv,
    file_h: u64,
    overlapped: *mut c_void,
    bytes_transferred: u32,
) {
    complete_guest_overlapped_status(env, file_h, overlapped, 0, bytes_transferred);
}

unsafe extern "win64" fn hle_write_file(
    h_file: *mut c_void,
    buf: *const u8,
    bytes_to_write: u32,
    bytes_written: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    if !bytes_written.is_null() {
        *bytes_written = 0;
    }
    if buf.is_null() && bytes_to_write > 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", "WriteFile", HleCallDisposition::Handled);
    let slice = if bytes_to_write == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(buf, bytes_to_write as usize)
    };
    let h = h_file as usize as u64;
    if h == STD_OUTPUT_SENTINEL || h == STD_ERROR_SENTINEL {
        let res = if h == STD_ERROR_SENTINEL {
            std::io::stderr().write_all(slice)
        } else {
            std::io::stdout().write_all(slice)
        };
        return match res {
            Ok(()) => {
                if !bytes_written.is_null() {
                    *bytes_written = bytes_to_write;
                }
                set_last_error(0);
                1
            }
            Err(err) => {
                set_last_error(io_err_to_win32(&err));
                0
            }
        };
    }
    if let Some(pipe) = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned()
    {
        let mut pg = pipe
            .buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pg.extend(slice);
        drop(pg);
        if !bytes_written.is_null() {
            *bytes_written = slice.len() as u32;
        }
        if !overlapped.is_null() {
            complete_guest_overlapped(&env, h, overlapped, slice.len() as u32);
        }
        set_last_error(0);
        return 1;
    }
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    let Some(entry) = entry else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !overlapped.is_null() {
        let ov_u32 = overlapped.cast::<u32>();
        let low = u64::from(*ov_u32.add(4));
        let high = u64::from(*ov_u32.add(5));
        let pos = (high << 32) | low;
        if let Err(err) = guard.file.seek(SeekFrom::Start(pos)) {
            set_last_error(io_err_to_win32(&err));
            return 0;
        }
    } else {
        let cur = guard.cursor;
        if let Err(err) = guard.file.seek(SeekFrom::Start(cur)) {
            set_last_error(io_err_to_win32(&err));
            return 0;
        }
    }
    if let Err(err) = guard.file.write_all(slice) {
        set_last_error(io_err_to_win32(&err));
        return 0;
    }
    if overlapped.is_null() {
        guard.cursor = guard.cursor.saturating_add(slice.len() as u64);
    } else {
        complete_guest_overlapped(&env, h, overlapped, slice.len() as u32);
    }
    if !bytes_written.is_null() {
        *bytes_written = slice.len() as u32;
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_flush_file_buffers(h_file: *mut c_void) -> i32 {
    let h = h_file as usize as u64;
    if h == STD_OUTPUT_SENTINEL {
        let _ = std::io::stdout().flush();
        return 1;
    }
    if h == STD_ERROR_SENTINEL {
        let _ = std::io::stderr().flush();
        return 1;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    let Some(entry) = entry else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    i32::from(guard.file.flush().is_ok())
}

unsafe extern "win64" fn hle_get_file_size_ex(h_file: *mut c_void, file_size: *mut i64) -> i32 {
    if file_size.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", "GetFileSizeEx", HleCallDisposition::Handled);
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_file as usize as u64))
        .cloned();
    let Some(entry) = entry else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match guard.file.metadata() {
        Ok(meta) => {
            *file_size = meta.len() as i64;
            set_last_error(0);
            1
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            0
        }
    }
}

unsafe extern "win64" fn hle_get_file_size(h_file: *mut c_void, high: *mut u32) -> u32 {
    let mut total = 0i64;
    if hle_get_file_size_ex(h_file, &mut total) == 0 {
        return u32::MAX;
    }
    if !high.is_null() {
        *high = (total as u64 >> 32) as u32;
    }
    total as u32
}

unsafe extern "win64" fn hle_set_file_pointer_ex(
    h_file: *mut c_void,
    distance: i64,
    new_pos: *mut i64,
    move_method: u32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "SetFilePointerEx",
        HleCallDisposition::Handled,
    );
    let Ok(origin) = SeekOrigin::try_from_u32(move_method) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_file as usize as u64))
        .cloned();
    let Some(entry) = entry else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let seek = match origin {
        SeekOrigin::Begin => SeekFrom::Start(distance.max(0) as u64),
        SeekOrigin::Current => SeekFrom::Start(guard.cursor.saturating_add_signed(distance)),
        SeekOrigin::End => SeekFrom::End(distance),
    };
    match guard.file.seek(seek) {
        Ok(pos) => {
            guard.cursor = pos;
            if !new_pos.is_null() {
                *new_pos = pos as i64;
            }
            set_last_error(0);
            1
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            0
        }
    }
}

unsafe extern "win64" fn hle_set_file_pointer(
    h_file: *mut c_void,
    dist_low: i32,
    dist_high: *mut i32,
    move_method: u32,
) -> u32 {
    let hi = if dist_high.is_null() {
        i64::from(dist_low >> 31)
    } else {
        i64::from(*dist_high)
    };
    let dist = (hi << 32) | i64::from(dist_low as u32);
    let mut new_pos = 0i64;
    if hle_set_file_pointer_ex(h_file, dist, &mut new_pos, move_method) == 0 {
        return u32::MAX;
    }
    if !dist_high.is_null() {
        *dist_high = ((new_pos as u64) >> 32) as i32;
    }
    new_pos as u32
}

unsafe extern "win64" fn hle_close_handle(h_obj: *mut c_void) -> i32 {
    let h = h_obj as usize as u64;
    if h == 0 || h == u64::MAX {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.iocp_file_keys
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h);
    if let Some(removed) = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h)
    {
        if Arc::strong_count(&removed) == 1 {
            let guard = removed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.delete_on_close {
                let _ = fs::remove_file(&guard.host_path);
            }
        }
        set_last_error(0);
        return 1;
    }
    if env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h)
        .is_some()
    {
        set_last_error(0);
        return 1;
    }
    if env
        .toolhelp_snapshots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h)
        .is_some()
    {
        set_last_error(0);
        return 1;
    }
    if env
        .file_mappings
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h)
        .is_some()
    {
        set_last_error(0);
        return 1;
    }
    if env
        .async_io
        .close_port(IoCompletionPortHandle(h), &env.recorder)
    {
        set_last_error(0);
        return 1;
    }
    env.suspended_threads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h);
    env.thread_os_tids
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h);
    env.terminated_thread_exit_codes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h);
    let ok = env.threading.close_handle(h, &env.recorder)
        || al_hle::win64_os_ext::default_os_ext()
            .godot_batch3
            .close_power_request_handle(h)
        || al_hle::win64_os_ext::default_os_ext()
            .api_set_ext
            .close_token_handle(h)
        || al_hle::win64_os_ext::default_os_ext()
            .cli_batch2_ext
            .close_job_handle(h);
    set_last_error(if ok { 0 } else { ERROR_INVALID_HANDLE });
    if ok {
        set_last_error(0);
        1
    } else {
        set_last_error(1460); // ERROR_TIMEOUT
        0
    }
}

unsafe extern "win64" fn hle_create_io_completion_port(
    file_handle: *mut c_void,
    existing_port: *mut c_void,
    completion_key: usize,
    concurrent_threads: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let existing =
        (!existing_port.is_null()).then_some(IoCompletionPortHandle(existing_port as usize as u64));
    let fh_u64 = file_handle as usize as u64;
    if fh_u64 != u64::MAX && fh_u64 != 0 {
        let known = env
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&fh_u64)
            || env
                .named_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&fh_u64);
        if !known {
            set_last_error(ERROR_INVALID_HANDLE);
            return ptr::null_mut();
        }
    } else if existing.is_some() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    match env.async_io.create_io_completion_port(
        &env.vfs,
        None,
        existing,
        completion_key as u64,
        concurrent_threads,
        &env.recorder,
    ) {
        Ok(port) => {
            if fh_u64 != u64::MAX && fh_u64 != 0 {
                env.iocp_file_keys
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(fh_u64, (port, completion_key as u64));
            }
            set_last_error(0);
            port.0 as usize as *mut c_void
        }
        Err(_) => {
            set_last_error(ERROR_INVALID_HANDLE);
            ptr::null_mut()
        }
    }
}

unsafe extern "win64" fn hle_post_queued_completion_status(
    port: *mut c_void,
    bytes_transferred: u32,
    completion_key: usize,
    overlapped: *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = IoCompletionPortHandle(port as usize as u64);
    match env.async_io.post_queued_completion_status(
        h,
        bytes_transferred,
        completion_key as u64,
        overlapped as usize as u64,
        &env.recorder,
    ) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(_) => {
            set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

unsafe extern "win64" fn hle_get_queued_completion_status(
    port: *mut c_void,
    lp_bytes: *mut u32,
    lp_key: *mut usize,
    lp_overlapped: *mut *mut c_void,
    timeout_ms: u32,
) -> i32 {
    if lp_bytes.is_null() || lp_key.is_null() || lp_overlapped.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    *lp_overlapped = ptr::null_mut();
    let mut exited_code = None;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return 0;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            0
        } else {
            let h = IoCompletionPortHandle(port as usize as u64);
            let r = match env
                .async_io
                .get_queued_completion_status(h, timeout_ms, &env.recorder)
            {
                Ok(Some(pkt)) => {
                    *lp_bytes = pkt.bytes_transferred;
                    *lp_key = pkt.completion_key as usize;
                    *lp_overlapped = pkt.overlapped_ptr as usize as *mut c_void;
                    set_last_error(pkt.error_code);
                    i32::from(pkt.error_code == ERROR_SUCCESS)
                }
                Ok(None) => {
                    set_last_error(WAIT_TIMEOUT_ERR);
                    0
                }
                Err(_) => {
                    set_last_error(ERROR_INVALID_HANDLE);
                    0
                }
            };
            if let Some(code) = process_exit_code_if_exited(&env) {
                exited_code = Some(code);
            }
            r
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    res
}

unsafe extern "win64" fn hle_get_queued_completion_status_ex(
    port: *mut c_void,
    entries_ptr: *mut u8,
    count: u32,
    num_entries_removed: *mut u32,
    timeout_ms: u32,
    _alertable: i32,
) -> i32 {
    if entries_ptr.is_null() || num_entries_removed.is_null() || count == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    *num_entries_removed = 0;
    let mut exited_code = None;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return 0;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            0
        } else {
            let h = IoCompletionPortHandle(port as usize as u64);
            let r = match env.async_io.get_queued_completion_status_ex(
                h,
                count as usize,
                timeout_ms,
                &env.recorder,
            ) {
                Ok(pkts) if !pkts.is_empty() => {
                    let out_slice = std::slice::from_raw_parts_mut(entries_ptr, pkts.len() * 32);
                    out_slice.fill(0);
                    for (idx, pkt) in pkts.iter().enumerate() {
                        let off = idx * 32;
                        out_slice[off..off + 8].copy_from_slice(&pkt.completion_key.to_le_bytes());
                        out_slice[off + 8..off + 16]
                            .copy_from_slice(&pkt.overlapped_ptr.to_le_bytes());
                        out_slice[off + 16..off + 24]
                            .copy_from_slice(&u64::from(pkt.error_code).to_le_bytes());
                        out_slice[off + 24..off + 28]
                            .copy_from_slice(&pkt.bytes_transferred.to_le_bytes());
                    }
                    *num_entries_removed = pkts.len() as u32;
                    set_last_error(0);
                    1
                }
                Ok(_) => {
                    set_last_error(WAIT_TIMEOUT_ERR);
                    0
                }
                Err(_) => {
                    set_last_error(ERROR_INVALID_HANDLE);
                    0
                }
            };
            if let Some(code) = process_exit_code_if_exited(&env) {
                exited_code = Some(code);
            }
            r
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    res
}

unsafe extern "win64" fn hle_get_overlapped_result(
    _h_file: *mut c_void,
    overlapped: *mut c_void,
    bytes_transferred: *mut u32,
    wait: i32,
) -> i32 {
    if overlapped.is_null() || bytes_transferred.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ov_u64 = overlapped.cast::<u64>();
    let mut internal = *ov_u64;
    if wait != 0 && (internal & 0xFFFF_FFFF) == STATUS_PENDING_NT as u64 {
        let h_ev = *ov_u64.add(3) & !1u64;
        if h_ev != 0 {
            if let Some(env) = LinuxExecEnv::get_env() {
                let _ = env
                    .threading
                    .wait_for_single_object(h_ev, 5_000, &env.recorder);
            }
        }
        internal = *ov_u64;
    }
    *bytes_transferred = (*ov_u64.add(1)) as u32;
    if (internal & 0xFFFF_FFFF) == STATUS_PENDING_NT as u64 {
        set_last_error(ERROR_IO_PENDING_ERR);
        0
    } else if (internal & 0xFFFF_FFFF) == 0xC000_0120 {
        set_last_error(995); // ERROR_OPERATION_ABORTED
        0
    } else if internal != 0 {
        set_last_error(ERROR_HANDLE_EOF);
        0
    } else {
        set_last_error(0);
        1
    }
}

unsafe extern "win64" fn hle_cancel_io(h_file: *mut c_void) -> i32 {
    hle_cancel_io_ex(h_file, ptr::null())
}

unsafe extern "win64" fn hle_cancel_io_ex(h_file: *mut c_void, overlapped: *const c_void) -> i32 {
    let h = h_file as usize as u64;
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let valid = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h)
        || env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&h);
    if !valid {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !overlapped.is_null() {
        let ov_u64 = overlapped as *mut u64;
        if (*ov_u64 & 0xFFFF_FFFF) == STATUS_PENDING_NT as u64 {
            complete_guest_overlapped_status(&env, h, overlapped as *mut c_void, 0xC000_0120, 0);
        }
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_read_file_ex(
    h_file: *mut c_void,
    buf: *mut u8,
    bytes_to_read: u32,
    overlapped: *mut c_void,
    completion_routine: *const c_void,
) -> i32 {
    if overlapped.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut transferred = 0u32;
    let ok = hle_read_file(h_file, buf, bytes_to_read, &mut transferred, overlapped);
    if ok == 0 {
        return 0;
    }
    let err = get_last_error();
    if !completion_routine.is_null() {
        let cb: unsafe extern "win64" fn(u32, u32, *mut c_void) =
            std::mem::transmute(completion_routine);
        cb(err, transferred, overlapped);
    }
    1
}

unsafe extern "win64" fn hle_create_named_pipe_w(
    name: *const u16,
    _open_mode: u32,
    _pipe_mode: u32,
    _max_instances: u32,
    _out_buf: u32,
    _in_buf: u32,
    _default_timeout: u32,
    _sec_attrs: *mut c_void,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_HANDLE_VAL;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "CreateNamedPipeW",
        HleCallDisposition::Handled,
    );
    let pipe = if let Some(raw_name) = read_wstr(name) {
        let key = canonicalize_pipe_name(&raw_name)
            .unwrap_or_else(|| raw_name.replace('/', "\\").to_ascii_lowercase());
        let mut by_name = env
            .named_pipe_names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(by_name.entry(key).or_insert_with(|| {
            Arc::new(LinuxPipeState {
                buffer: Mutex::new(VecDeque::new()),
            })
        }))
    } else {
        Arc::new(LinuxPipeState {
            buffer: Mutex::new(VecDeque::new()),
        })
    };
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, pipe);
    set_last_error(0);
    h as usize as *mut c_void
}

unsafe extern "win64" fn hle_disconnect_named_pipe(named_pipe: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "DisconnectNamedPipe",
        HleCallDisposition::Handled,
    );
    let h = named_pipe as usize as u64;
    let pipe = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    if let Some(pipe) = pipe {
        pipe.buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        set_last_error(0);
        1
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

unsafe extern "win64" fn hle_create_named_pipe_a(
    name: *const u8,
    open_mode: u32,
    pipe_mode: u32,
    max_instances: u32,
    out_buf: u32,
    in_buf: u32,
    default_timeout: u32,
    sec_attrs: *mut c_void,
) -> *mut c_void {
    if let Some(s) = read_cstr(name) {
        let mut wide: Vec<u16> = s.encode_utf16().collect();
        wide.push(0);
        return hle_create_named_pipe_w(
            wide.as_ptr(),
            open_mode,
            pipe_mode,
            max_instances,
            out_buf,
            in_buf,
            default_timeout,
            sec_attrs,
        );
    }
    hle_create_named_pipe_w(
        ptr::null(),
        open_mode,
        pipe_mode,
        max_instances,
        out_buf,
        in_buf,
        default_timeout,
        sec_attrs,
    )
}

unsafe extern "win64" fn hle_get_named_pipe_server_process_id(
    pipe: *mut c_void,
    server_pid: *mut u32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "GetNamedPipeServerProcessId",
        HleCallDisposition::Handled,
    );
    let h = pipe as usize as u64;
    let valid = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h)
        || env
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&h);
    if !valid {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if server_pid.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    *server_pid = std::process::id();
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_get_named_pipe_client_process_id(
    pipe: *mut c_void,
    client_pid: *mut u32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "GetNamedPipeClientProcessId",
        HleCallDisposition::Handled,
    );
    let h = pipe as usize as u64;
    let valid = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h)
        || env
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&h);
    if !valid {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if client_pid.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    *client_pid = std::process::id();
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_get_named_pipe_handle_state_a(
    pipe: *mut c_void,
    state: *mut u32,
    cur_instances: *mut u32,
    max_collection_count: *mut u32,
    collect_data_timeout: *mut u32,
    user_name: *mut u8,
    max_user_name_size: u32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "GetNamedPipeHandleStateA",
        HleCallDisposition::Handled,
    );
    let h = pipe as usize as u64;
    let valid = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h)
        || env
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&h);
    if !valid {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !state.is_null() {
        *state = 0;
    }
    if !cur_instances.is_null() {
        *cur_instances = 1;
    }
    if !max_collection_count.is_null() {
        *max_collection_count = 0;
    }
    if !collect_data_timeout.is_null() {
        *collect_data_timeout = 0;
    }
    if !user_name.is_null() && max_user_name_size > 0 {
        let label = b"sandbox";
        let cap = max_user_name_size as usize;
        let take = label.len().min(cap - 1);
        ptr::write_bytes(user_name, 0, cap);
        if take > 0 {
            ptr::copy_nonoverlapping(label.as_ptr(), user_name, take);
        }
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_duplicate_handle(
    _src_proc: *mut c_void,
    src_handle: *mut c_void,
    _dst_proc: *mut c_void,
    dst_handle: *mut *mut c_void,
    _desired_access: u32,
    _inherit: i32,
    options: u32,
) -> i32 {
    if dst_handle.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = src_handle as usize as u64;
    if matches!(
        h,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL | u64::MAX
    ) || h == u64::MAX - 1
    {
        *dst_handle = src_handle;
        set_last_error(0);
        return 1;
    }
    let dup_file = {
        let mut files = env
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        files.get(&h).cloned().map(|arc| {
            let dup = env.next_handle.fetch_add(1, Ordering::Relaxed);
            files.insert(dup, arc);
            dup
        })
    };
    let new_h = if let Some(dup) = dup_file {
        dup
    } else {
        let dup_pipe = {
            let mut pipes = env
                .named_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pipes.get(&h).cloned().map(|arc| {
                let dup = env.next_handle.fetch_add(1, Ordering::Relaxed);
                pipes.insert(dup, arc);
                dup
            })
        };
        if let Some(dup) = dup_pipe {
            dup
        } else if let Some(dup_sync) = env.threading.duplicate_handle(h, &env.recorder) {
            dup_sync
        } else {
            set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
    };
    *dst_handle = new_h as usize as *mut c_void;
    if (options & 1) != 0 {
        let _ = hle_close_handle(src_handle);
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_get_file_information_by_handle(
    h_file: *mut c_void,
    out_info: *mut u8,
) -> i32 {
    if out_info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = h_file as usize as u64;
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    let Some(entry) = entry else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Ok(meta) = guard.file.metadata() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let buf = std::slice::from_raw_parts_mut(out_info, 52);
    buf.fill(0);
    buf[0..4].copy_from_slice(&metadata_to_win32_attrs(&meta).to_le_bytes());
    let ct = system_time_to_filetime_100ns(meta.created().ok());
    let at = system_time_to_filetime_100ns(meta.accessed().ok());
    let wt = system_time_to_filetime_100ns(meta.modified().ok());
    buf[4..12].copy_from_slice(&ct.to_le_bytes());
    buf[12..20].copy_from_slice(&at.to_le_bytes());
    buf[20..28].copy_from_slice(&wt.to_le_bytes());
    buf[28..32].copy_from_slice(&0x414C_4653u32.to_le_bytes()); // volume serial "ALFS"
    buf[32..36].copy_from_slice(&((meta.len() >> 32) as u32).to_le_bytes());
    buf[36..40].copy_from_slice(&(meta.len() as u32).to_le_bytes());
    buf[40..44].copy_from_slice(&1u32.to_le_bytes()); // nNumberOfLinks
    buf[48..52].copy_from_slice(&(h as u32).to_le_bytes());
    set_last_error(0);
    1
}

fn host_file_id_u64(meta: &fs::Metadata, fallback: u64) -> u64 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let _ = fallback;
        meta.ino()
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        fallback
    }
}

fn query_dir_handle_entries(
    guard: &mut LinuxOpenFile,
    layout: al_hle::DirInfoLayout,
    restart: bool,
    single_entry: bool,
    pattern: Option<&str>,
    out_buf: &mut [u8],
) -> Result<(usize, bool), u32> {
    let Ok(meta) = guard.file.metadata() else {
        return Err(ERROR_INVALID_HANDLE);
    };
    if !meta.is_dir() {
        return Err(ERROR_DIRECTORY);
    }

    let need_refresh = restart
        || guard.dir_enum.is_none()
        || pattern.is_some_and(|p| {
            guard
                .dir_enum
                .as_ref()
                .is_some_and(|st| st.pattern.as_deref() != Some(p))
        });

    let is_initial_scan = guard.dir_enum.is_none() || restart;
    if need_refresh {
        let entries = al_hle::enumerate_host_dir_entries(&guard.host_path, pattern)
            .map_err(|e| io_err_to_win32(&e))?;
        guard.dir_enum = Some(LinuxDirEnumState {
            entries,
            cursor: 0,
            pattern: pattern.map(str::to_owned),
        });
    }

    let state = guard.dir_enum.as_mut().ok_or(ERROR_INVALID_HANDLE)?;
    match al_hle::pack_dir_info_entries(&state.entries, state.cursor, layout, single_entry, out_buf)
    {
        al_hle::DirPackResult::Written {
            bytes_written,
            entries_consumed,
        } => {
            state.cursor += entries_consumed;
            Ok((bytes_written, is_initial_scan))
        }
        al_hle::DirPackResult::BufferTooSmall => Err(ERROR_MORE_DATA),
        al_hle::DirPackResult::NoMoreFiles => {
            if is_initial_scan && pattern.is_some() && state.entries.is_empty() {
                Err(ERROR_FILE_NOT_FOUND)
            } else {
                Err(ERROR_NO_MORE_FILES)
            }
        }
    }
}

unsafe extern "win64" fn hle_get_file_information_by_handle_ex(
    h_file: *mut c_void,
    info_class: u32,
    out_info: *mut u8,
    buf_size: u32,
) -> i32 {
    if out_info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = h_file as usize as u64;
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    let Some(entry) = entry else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Ok(meta) = guard.file.metadata() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    match info_class {
        0 => {
            // FileBasicInfo (40 bytes)
            if (buf_size as usize) < 40 {
                set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            let buf = std::slice::from_raw_parts_mut(out_info, 40);
            buf.fill(0);
            let ct = system_time_to_filetime_100ns(meta.created().ok());
            let at = system_time_to_filetime_100ns(meta.accessed().ok());
            let wt = system_time_to_filetime_100ns(meta.modified().ok());
            buf[0..8].copy_from_slice(&ct.to_le_bytes());
            buf[8..16].copy_from_slice(&at.to_le_bytes());
            buf[16..24].copy_from_slice(&wt.to_le_bytes());
            buf[24..32].copy_from_slice(&wt.to_le_bytes());
            buf[32..36].copy_from_slice(&metadata_to_win32_attrs(&meta).to_le_bytes());
            set_last_error(0);
            1
        }
        1 => {
            // FileStandardInfo (24 bytes)
            if (buf_size as usize) < 24 {
                set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            let buf = std::slice::from_raw_parts_mut(out_info, 24);
            buf.fill(0);
            let len = meta.len();
            let alloc_sz = len.div_ceil(4096).saturating_mul(4096);
            buf[0..8].copy_from_slice(&alloc_sz.to_le_bytes());
            buf[8..16].copy_from_slice(&len.to_le_bytes());
            buf[16..20].copy_from_slice(&1u32.to_le_bytes());
            buf[20] = u8::from(guard.delete_on_close);
            buf[21] = u8::from(meta.is_dir());
            set_last_error(0);
            1
        }
        2 | 24 => {
            // FileNameInfo / FileNormalizedNameInfo (4 + UTF-16LE bytes)
            let name = guard.host_path.to_string_lossy();
            let wide: Vec<u16> = name.encode_utf16().collect();
            let byte_len = wide.len() * 2;
            if (buf_size as usize) < 4 + byte_len {
                set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            let buf = std::slice::from_raw_parts_mut(out_info, 4 + byte_len);
            buf[0..4].copy_from_slice(&(byte_len as u32).to_le_bytes());
            for (i, u) in wide.iter().enumerate() {
                buf[4 + i * 2..6 + i * 2].copy_from_slice(&u.to_le_bytes());
            }
            set_last_error(0);
            1
        }
        9 => {
            // FileAttributeTagInfo (8 bytes)
            if (buf_size as usize) < 8 {
                set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            let buf = std::slice::from_raw_parts_mut(out_info, 8);
            buf.fill(0);
            let sym_meta = fs::symlink_metadata(&guard.host_path).ok();
            let is_symlink = sym_meta
                .as_ref()
                .is_some_and(|m| m.file_type().is_symlink());
            let mut attrs = metadata_to_win32_attrs(&meta);
            if is_symlink {
                attrs |= al_hle::FILE_ATTRIBUTE_REPARSE_POINT;
                buf[4..8].copy_from_slice(&al_hle::IO_REPARSE_TAG_SYMLINK.to_le_bytes());
            }
            buf[0..4].copy_from_slice(&attrs.to_le_bytes());
            set_last_error(0);
            1
        }
        10 | 11 | 14 | 15 | 19 | 20 => {
            // FileIdBothDirectoryInfo (10) / FileIdBothDirectoryRestartInfo (11)
            // FileFullDirectoryInfo (14) / FileFullDirectoryRestartInfo (15)
            // FileIdExtdDirectoryInfo (19) / FileIdExtdDirectoryRestartInfo (20)
            let (layout, restart) = match info_class {
                10 => (al_hle::DirInfoLayout::IdBothDirectory, false),
                11 => (al_hle::DirInfoLayout::IdBothDirectory, true),
                14 => (al_hle::DirInfoLayout::FullDirectory, false),
                15 => (al_hle::DirInfoLayout::FullDirectory, true),
                19 => (al_hle::DirInfoLayout::IdExtdDirectory, false),
                20 => (al_hle::DirInfoLayout::IdExtdDirectory, true),
                _ => unreachable!(),
            };
            let out_slice = std::slice::from_raw_parts_mut(out_info, buf_size as usize);
            match query_dir_handle_entries(&mut guard, layout, restart, false, None, out_slice) {
                Ok(_) => {
                    set_last_error(0);
                    1
                }
                Err(err) => {
                    set_last_error(if err == ERROR_DIRECTORY {
                        ERROR_INVALID_PARAMETER
                    } else {
                        err
                    });
                    0
                }
            }
        }
        18 => {
            // FileIdInfo (24 bytes: VolumeSerialNumber u64 + FileId [u8; 16])
            if (buf_size as usize) < 24 {
                set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            let buf = std::slice::from_raw_parts_mut(out_info, 24);
            buf.fill(0);
            buf[0..8].copy_from_slice(&0x414C_4653u64.to_le_bytes());
            let fid = host_file_id_u64(&meta, h);
            buf[8..16].copy_from_slice(&fid.to_le_bytes());
            set_last_error(0);
            1
        }
        _ => {
            set_last_error(ERROR_NOT_SUPPORTED);
            0
        }
    }
}

unsafe extern "win64" fn hle_set_file_information_by_handle(
    h_file: *mut c_void,
    info_class: u32,
    in_info: *const u8,
    buf_size: u32,
) -> i32 {
    if in_info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = h_file as usize as u64;
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    let Some(entry) = entry else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match info_class {
        0 => {
            if (buf_size as usize) < 40 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let buf = std::slice::from_raw_parts(in_info, 40);
            let at = u64::from_le_bytes(buf[8..16].try_into().unwrap_or([0; 8]));
            let wt = u64::from_le_bytes(buf[16..24].try_into().unwrap_or([0; 8]));
            let mut times = FileTimes::new();
            if let Some(st) = filetime_100ns_to_system_time(at) {
                times = times.set_accessed(st);
            }
            if let Some(st) = filetime_100ns_to_system_time(wt) {
                times = times.set_modified(st);
            }
            let _ = guard.file.set_times(times);
            set_last_error(0);
            1
        }
        4 | 21 => {
            // FileDispositionInfo (1+ byte) / FileDispositionInfoEx (DWORD flags)
            let buf = std::slice::from_raw_parts(in_info, buf_size as usize);
            guard.delete_on_close = buf.first().copied().unwrap_or(0) != 0;
            set_last_error(0);
            1
        }
        5 | 6 => {
            // FileAllocationInfo / FileEndOfFileInfo (8 bytes)
            if (buf_size as usize) < 8 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let new_len = u64::from_le_bytes(
                std::slice::from_raw_parts(in_info, 8)
                    .try_into()
                    .unwrap_or([0; 8]),
            );
            match guard.file.set_len(new_len) {
                Ok(()) => {
                    set_last_error(0);
                    1
                }
                Err(err) => {
                    set_last_error(io_err_to_win32(&err));
                    0
                }
            }
        }
        _ => {
            set_last_error(0);
            1
        }
    }
}

unsafe extern "win64" fn hle_set_file_time(
    h_file: *mut c_void,
    _creation_time: *const u64,
    last_access_time: *const u64,
    last_write_time: *const u64,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_file as usize as u64))
        .cloned();
    let Some(entry) = entry else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut times = FileTimes::new();
    if !last_access_time.is_null() {
        if let Some(st) = filetime_100ns_to_system_time(*last_access_time) {
            times = times.set_accessed(st);
        }
    }
    if !last_write_time.is_null() {
        if let Some(st) = filetime_100ns_to_system_time(*last_write_time) {
            times = times.set_modified(st);
        }
    }
    match guard.file.set_times(times) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            0
        }
    }
}

unsafe extern "win64" fn hle_get_file_attributes_w(path: *const u16) -> u32 {
    let Some(raw) = read_wstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return u32::MAX;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return u32::MAX;
    };
    let p = resolve_linux_path(&env, &raw);
    match fs::metadata(&p) {
        Ok(m) => {
            set_last_error(0);
            metadata_to_win32_attrs(&m)
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            u32::MAX
        }
    }
}

unsafe extern "win64" fn hle_get_file_attributes_a(path: *const u8) -> u32 {
    let Some(raw) = read_cstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return u32::MAX;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return u32::MAX;
    };
    let p = resolve_linux_path(&env, &raw);
    match fs::metadata(&p) {
        Ok(m) => {
            set_last_error(0);
            metadata_to_win32_attrs(&m)
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            u32::MAX
        }
    }
}

unsafe extern "win64" fn hle_get_file_attributes_ex_w(
    path: *const u16,
    info_level: u32,
    out_info: *mut u8,
) -> i32 {
    if info_level != 0 || out_info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(raw) = read_wstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let p = resolve_linux_path(&env, &raw);
    match fs::metadata(&p) {
        Ok(m) => {
            let buf = std::slice::from_raw_parts_mut(out_info, 36);
            buf.fill(0);
            buf[0..4].copy_from_slice(&metadata_to_win32_attrs(&m).to_le_bytes());
            let ct = system_time_to_filetime_100ns(m.created().ok());
            let wt = system_time_to_filetime_100ns(m.modified().ok());
            buf[4..12].copy_from_slice(&ct.to_le_bytes());
            buf[12..20].copy_from_slice(&wt.to_le_bytes());
            buf[20..28].copy_from_slice(&wt.to_le_bytes());
            buf[28..32].copy_from_slice(&((m.len() >> 32) as u32).to_le_bytes());
            buf[32..36].copy_from_slice(&(m.len() as u32).to_le_bytes());
            set_last_error(0);
            1
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            0
        }
    }
}

unsafe extern "win64" fn hle_get_file_attributes_ex_a(
    path: *const u8,
    info_level: u32,
    out_info: *mut u8,
) -> i32 {
    let Some(raw) = read_cstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let w = to_wide_z(&raw);
    hle_get_file_attributes_ex_w(w.as_ptr(), info_level, out_info)
}

unsafe extern "win64" fn hle_get_compressed_file_size_w(
    path: *const u16,
    file_size_high: *mut u32,
) -> u32 {
    let Some(raw) = read_wstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return u32::MAX;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return u32::MAX;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "GetCompressedFileSizeW",
        HleCallDisposition::Handled,
    );
    let p = resolve_linux_path(&env, &raw);
    match fs::metadata(&p) {
        Ok(m) => {
            let len = m.len();
            if !file_size_high.is_null() {
                *file_size_high = (len >> 32) as u32;
            }
            set_last_error(0);
            len as u32
        }
        Err(err) => {
            if !file_size_high.is_null() {
                *file_size_high = 0;
            }
            set_last_error(io_err_to_win32(&err));
            u32::MAX
        }
    }
}

unsafe fn write_find_data_a(dst: *mut u8, entry: &al_hle::VfsFindData) {
    let buf = std::slice::from_raw_parts_mut(dst, 320);
    buf.fill(0);
    buf[0..4].copy_from_slice(&entry.file_attributes.to_le_bytes());
    buf[4..12].copy_from_slice(&entry.creation_time_100ns.to_le_bytes());
    buf[12..20].copy_from_slice(&entry.last_write_time_100ns.to_le_bytes());
    buf[20..28].copy_from_slice(&entry.last_write_time_100ns.to_le_bytes());
    buf[28..32].copy_from_slice(&((entry.file_size >> 32) as u32).to_le_bytes());
    buf[32..36].copy_from_slice(&(entry.file_size as u32).to_le_bytes());
    let name_bytes = entry.file_name.as_bytes();
    let n = name_bytes.len().min(259);
    buf[0x2C..0x2C + n].copy_from_slice(&name_bytes[..n]);
}

unsafe fn write_find_data_w(dst: *mut u8, entry: &al_hle::VfsFindData) {
    let buf = std::slice::from_raw_parts_mut(dst, 592);
    buf.fill(0);
    buf[0..4].copy_from_slice(&entry.file_attributes.to_le_bytes());
    buf[4..12].copy_from_slice(&entry.creation_time_100ns.to_le_bytes());
    buf[12..20].copy_from_slice(&entry.last_write_time_100ns.to_le_bytes());
    buf[20..28].copy_from_slice(&entry.last_write_time_100ns.to_le_bytes());
    buf[28..32].copy_from_slice(&((entry.file_size >> 32) as u32).to_le_bytes());
    buf[32..36].copy_from_slice(&(entry.file_size as u32).to_le_bytes());
    let wide: Vec<u16> = entry.file_name.encode_utf16().collect();
    let n = wide.len().min(259);
    for (i, unit) in wide[..n].iter().enumerate() {
        let off = 0x2C + i * 2;
        buf[off..off + 2].copy_from_slice(&unit.to_le_bytes());
    }
}

fn enumerate_pattern_entries(
    env: &LinuxExecEnv,
    raw_pattern: &str,
) -> Result<Vec<al_hle::VfsFindData>, u32> {
    let norm = raw_pattern.replace('\\', "/");
    let (dir_owned, file_pat) = match norm.rsplit_once('/') {
        Some((d, f)) => {
            let dir = if d.is_empty() {
                "/".to_owned()
            } else if d.ends_with(':') {
                format!("{d}/")
            } else {
                d.to_owned()
            };
            (dir, f)
        }
        None => (".".to_owned(), norm.as_str()),
    };
    let host_dir = resolve_linux_path(env, &dir_owned);
    let mut matches = Vec::new();
    if file_pat == "." {
        if let Ok(meta) = fs::metadata(&host_dir) {
            if meta.is_dir() {
                matches.push(al_hle::VfsFindData {
                    file_name: ".".to_owned(),
                    file_size: 0,
                    file_attributes: metadata_to_win32_attrs(&meta),
                    creation_time_100ns: system_time_to_filetime_100ns(meta.created().ok()),
                    last_write_time_100ns: system_time_to_filetime_100ns(meta.modified().ok()),
                });
                return Ok(matches);
            }
        }
    }
    let rd = fs::read_dir(&host_dir).map_err(|e| io_err_to_win32(&e))?;
    for entry in rd.flatten() {
        let file_name = entry.file_name().to_string_lossy().into_owned();
        if !wildcard_match(file_pat, &file_name) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        matches.push(al_hle::VfsFindData {
            file_name,
            file_size: meta.len(),
            file_attributes: metadata_to_win32_attrs(&meta),
            creation_time_100ns: system_time_to_filetime_100ns(meta.created().ok()),
            last_write_time_100ns: system_time_to_filetime_100ns(meta.modified().ok()),
        });
    }
    matches.sort_by(|a, b| a.file_name.cmp(&b.file_name));
    Ok(matches)
}

unsafe extern "win64" fn hle_find_first_file_w(
    pattern_w: *const u16,
    find_data_w: *mut u8,
) -> *mut c_void {
    if find_data_w.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_HANDLE_VAL;
    };
    let Some(pat) = read_wstr(pattern_w) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "FindFirstFileW",
        HleCallDisposition::Handled,
    );
    let entries = match enumerate_pattern_entries(&env, &pat) {
        Ok(list) => list,
        Err(err) => {
            set_last_error(err);
            return INVALID_HANDLE_VAL;
        }
    };
    let Some(first) = entries.first() else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VAL;
    };
    write_find_data_w(find_data_w, first);
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, LinuxFindState { entries, cursor: 1 });
    set_last_error(0);
    h as usize as *mut c_void
}

unsafe extern "win64" fn hle_find_first_file_a(
    pattern_a: *const u8,
    find_data_a: *mut u8,
) -> *mut c_void {
    if find_data_a.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_HANDLE_VAL;
    };
    let Some(pat) = read_cstr(pattern_a) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "FindFirstFileA",
        HleCallDisposition::Handled,
    );
    let entries = match enumerate_pattern_entries(&env, &pat) {
        Ok(list) => list,
        Err(err) => {
            set_last_error(err);
            return INVALID_HANDLE_VAL;
        }
    };
    let Some(first) = entries.first() else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VAL;
    };
    write_find_data_a(find_data_a, first);
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, LinuxFindState { entries, cursor: 1 });
    set_last_error(0);
    h as usize as *mut c_void
}

unsafe extern "win64" fn hle_find_first_file_ex_w(
    pattern_w: *const u16,
    _info_level: u32,
    find_data_w: *mut u8,
    search_op: u32,
    _filter: *mut c_void,
    _flags: u32,
) -> *mut c_void {
    if find_data_w.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_HANDLE_VAL;
    };
    let Some(pat) = read_wstr(pattern_w) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "FindFirstFileExW",
        HleCallDisposition::Handled,
    );
    let mut entries = match enumerate_pattern_entries(&env, &pat) {
        Ok(list) => list,
        Err(err) => {
            set_last_error(err);
            return INVALID_HANDLE_VAL;
        }
    };
    if search_op == 1 {
        // FindExSearchLimitToDirectories
        entries.retain(|e| (e.file_attributes & FILE_ATTRIBUTE_DIRECTORY) != 0);
    }
    let Some(first) = entries.first() else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VAL;
    };
    write_find_data_w(find_data_w, first);
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, LinuxFindState { entries, cursor: 1 });
    set_last_error(0);
    h as usize as *mut c_void
}

unsafe extern "win64" fn hle_find_first_file_ex_a(
    pattern_a: *const u8,
    _info_level: u32,
    find_data_a: *mut u8,
    search_op: u32,
    _filter: *mut c_void,
    _flags: u32,
) -> *mut c_void {
    if find_data_a.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_HANDLE_VAL;
    };
    let Some(pat) = read_cstr(pattern_a) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "FindFirstFileExA",
        HleCallDisposition::Handled,
    );
    let mut entries = match enumerate_pattern_entries(&env, &pat) {
        Ok(list) => list,
        Err(err) => {
            set_last_error(err);
            return INVALID_HANDLE_VAL;
        }
    };
    if search_op == 1 {
        entries.retain(|e| (e.file_attributes & FILE_ATTRIBUTE_DIRECTORY) != 0);
    }
    let Some(first) = entries.first() else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VAL;
    };
    write_find_data_a(find_data_a, first);
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, LinuxFindState { entries, cursor: 1 });
    set_last_error(0);
    h as usize as *mut c_void
}

unsafe extern "win64" fn hle_find_next_file_w(h_find: *mut c_void, find_data_w: *mut u8) -> i32 {
    if find_data_w.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let mut map = env
        .find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(st) = map.get_mut(&(h_find as usize as u64)) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if st.cursor >= st.entries.len() {
        set_last_error(ERROR_NO_MORE_FILES);
        return 0;
    }
    let entry = &st.entries[st.cursor];
    st.cursor += 1;
    write_find_data_w(find_data_w, entry);
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_find_next_file_a(h_find: *mut c_void, find_data_a: *mut u8) -> i32 {
    if find_data_a.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let mut map = env
        .find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(st) = map.get_mut(&(h_find as usize as u64)) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if st.cursor >= st.entries.len() {
        set_last_error(ERROR_NO_MORE_FILES);
        return 0;
    }
    let entry = &st.entries[st.cursor];
    st.cursor += 1;
    write_find_data_a(find_data_a, entry);
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_find_close(h_find: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let removed = env
        .find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(h_find as usize as u64))
        .is_some();
    i32::from(removed)
}

unsafe extern "win64" fn hle_get_current_directory_w(len: u32, buf: *mut u16) -> u32 {
    let cwd = LinuxExecEnv::get_env()
        .map(|env| current_guest_cwd(&env))
        .unwrap_or_else(|| "D:\\".to_owned());
    let needed = cwd.encode_utf16().count();
    if len == 0 || buf.is_null() || (len as usize) <= needed {
        return (needed + 1) as u32;
    }
    write_wstr_buf(buf, len as usize, &cwd)
}

unsafe extern "win64" fn hle_get_current_directory_a(len: u32, buf: *mut u8) -> u32 {
    let cwd = LinuxExecEnv::get_env()
        .map(|env| current_guest_cwd(&env))
        .unwrap_or_else(|| "D:\\".to_owned());
    if len == 0 || buf.is_null() || (len as usize) <= cwd.len() {
        return (cwd.len() + 1) as u32;
    }
    write_cstr_buf(buf, len as usize, &cwd)
}

unsafe extern "win64" fn hle_set_current_directory_w(path: *const u16) -> i32 {
    let Some(raw) = read_wstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    match set_guest_cwd(&env, &raw) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(code) => {
            set_last_error(code);
            0
        }
    }
}

unsafe extern "win64" fn hle_set_current_directory_a(path: *const u8) -> i32 {
    let Some(raw) = read_cstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    match set_guest_cwd(&env, &raw) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(code) => {
            set_last_error(code);
            0
        }
    }
}

unsafe extern "win64" fn hle_get_full_path_name_w(
    file_name: *const u16,
    buf_len: u32,
    buf: *mut u16,
    file_part: *mut *mut u16,
) -> u32 {
    let Some(raw) = read_wstr(file_name) else {
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let s = guest_full_path_str(&env, &raw);
    let needed = s.encode_utf16().count();
    if buf_len == 0 || buf.is_null() || (buf_len as usize) <= needed {
        return (needed + 1) as u32;
    }
    let written = write_wstr_buf(buf, buf_len as usize, &s);
    if !file_part.is_null() {
        *file_part = ptr::null_mut();
        for i in (0..written as usize).rev() {
            let ch = *buf.add(i);
            if ch == b'/' as u16 || ch == b'\\' as u16 {
                if i + 1 < written as usize {
                    *file_part = buf.add(i + 1);
                }
                break;
            }
        }
    }
    written
}

unsafe extern "win64" fn hle_get_full_path_name_a(
    file_name: *const u8,
    buf_len: u32,
    buf: *mut u8,
    file_part: *mut *mut u8,
) -> u32 {
    let Some(raw) = read_cstr(file_name) else {
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let s = guest_full_path_str(&env, &raw);
    if buf_len == 0 || buf.is_null() || (buf_len as usize) <= s.len() {
        return (s.len() + 1) as u32;
    }
    let written = write_cstr_buf(buf, buf_len as usize, &s);
    if !file_part.is_null() {
        *file_part = ptr::null_mut();
        for i in (0..written as usize).rev() {
            let ch = *buf.add(i);
            if ch == b'/' || ch == b'\\' {
                if i + 1 < written as usize {
                    *file_part = buf.add(i + 1);
                }
                break;
            }
        }
    }
    written
}

unsafe extern "win64" fn hle_get_temp_path_w(len: u32, buf: *mut u16) -> u32 {
    let env = LinuxExecEnv::get_env();
    let tmp = guest_temp_dir_str(env.as_deref());
    let needed = tmp.encode_utf16().count();
    if len == 0 || buf.is_null() || (len as usize) <= needed {
        return (needed + 1) as u32;
    }
    write_wstr_buf(buf, len as usize, &tmp)
}

unsafe extern "win64" fn hle_get_temp_path_a(len: u32, buf: *mut u8) -> u32 {
    let env = LinuxExecEnv::get_env();
    let tmp = guest_temp_dir_str(env.as_deref());
    if len == 0 || buf.is_null() || (len as usize) <= tmp.len() {
        return (tmp.len() + 1) as u32;
    }
    write_cstr_buf(buf, len as usize, &tmp)
}

unsafe extern "win64" fn hle_delete_file_w(path: *const u16) -> i32 {
    let Some(raw) = read_wstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    match fs::remove_file(resolve_linux_path(&env, &raw)) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            0
        }
    }
}

unsafe extern "win64" fn hle_delete_file_a(path: *const u8) -> i32 {
    let Some(raw) = read_cstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    match fs::remove_file(resolve_linux_path(&env, &raw)) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            0
        }
    }
}

unsafe extern "win64" fn hle_remove_directory_w(path: *const u16) -> i32 {
    let Some(raw) = read_wstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    match fs::remove_dir(resolve_linux_path(&env, &raw)) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            0
        }
    }
}

unsafe extern "win64" fn hle_remove_directory_a(path: *const u8) -> i32 {
    let Some(raw) = read_cstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    match fs::remove_dir(resolve_linux_path(&env, &raw)) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            0
        }
    }
}

unsafe extern "win64" fn hle_create_directory_w(path: *const u16, _sec: *mut c_void) -> i32 {
    let Some(raw) = read_wstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    match fs::create_dir(resolve_linux_path(&env, &raw)) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            0
        }
    }
}

unsafe extern "win64" fn hle_create_directory_a(path: *const u8, _sec: *mut c_void) -> i32 {
    let Some(raw) = read_cstr(path) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    match fs::create_dir(resolve_linux_path(&env, &raw)) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            0
        }
    }
}

const MOVEFILE_REPLACE_EXISTING_FLAG: u32 = 0x1;
const MOVEFILE_COPY_ALLOWED_FLAG: u32 = 0x2;
const MOVEFILE_DELAY_UNTIL_REBOOT_FLAG: u32 = 0x4;
const MOVEFILE_VALID_FLAGS_MASK: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20;
const REPLACEFILE_VALID_FLAGS_MASK: u32 = 0x1 | 0x2 | 0x4;

fn rename_or_copy_replace(src: &Path, dst: &Path, allow_copy: bool) -> std::io::Result<()> {
    match fs::rename(src, dst) {
        Ok(()) => Ok(()),
        Err(_err) if allow_copy && src.is_file() => {
            fs::copy(src, dst)?;
            fs::remove_file(src)?;
            Ok(())
        }
        Err(err) => Err(err),
    }
}

fn move_host_path(src_host: &Path, dst_host: Option<&Path>, flags: u32) -> Result<(), u32> {
    if (flags & !MOVEFILE_VALID_FLAGS_MASK) != 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if src_host == Path::new(INVALID_GUEST_HOST_PATH) {
        return Err(ERROR_ACCESS_DENIED);
    }
    let Some(dst) = dst_host else {
        if (flags & MOVEFILE_DELAY_UNTIL_REBOOT_FLAG) == 0 {
            return Err(ERROR_INVALID_PARAMETER);
        }
        return if src_host.exists() {
            Ok(())
        } else {
            Err(ERROR_FILE_NOT_FOUND)
        };
    };
    if dst == Path::new(INVALID_GUEST_HOST_PATH) {
        return Err(ERROR_ACCESS_DENIED);
    }
    if !src_host.exists() {
        return Err(ERROR_FILE_NOT_FOUND);
    }
    let replace_existing = (flags & MOVEFILE_REPLACE_EXISTING_FLAG) != 0;
    if !replace_existing && dst.exists() {
        return Err(ERROR_ALREADY_EXISTS);
    }
    let allow_copy = (flags & MOVEFILE_COPY_ALLOWED_FLAG) != 0;
    rename_or_copy_replace(src_host, dst, allow_copy).map_err(|err| io_err_to_win32(&err))
}

fn replace_host_file(
    replaced_host: &Path,
    replacement_host: &Path,
    backup_host: Option<&Path>,
    flags: u32,
) -> Result<(), u32> {
    if (flags & !REPLACEFILE_VALID_FLAGS_MASK) != 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if replaced_host == Path::new(INVALID_GUEST_HOST_PATH)
        || replacement_host == Path::new(INVALID_GUEST_HOST_PATH)
        || backup_host.is_some_and(|b| b == Path::new(INVALID_GUEST_HOST_PATH))
    {
        return Err(ERROR_ACCESS_DENIED);
    }
    let replaced_meta = fs::metadata(replaced_host).map_err(|err| io_err_to_win32(&err))?;
    let replacement_meta = fs::metadata(replacement_host).map_err(|err| io_err_to_win32(&err))?;
    if replaced_meta.is_dir() || replacement_meta.is_dir() {
        return Err(ERROR_ACCESS_DENIED);
    }
    if let Some(backup) = backup_host {
        if !backup.parent().is_some_and(Path::exists) {
            return Err(ERROR_PATH_NOT_FOUND);
        }
        fs::copy(replaced_host, backup).map_err(|err| io_err_to_win32(&err))?;
    }
    rename_or_copy_replace(replacement_host, replaced_host, true)
        .map_err(|err| io_err_to_win32(&err))
}

unsafe fn move_file_impl(
    env: &LinuxExecEnv,
    api_name: &'static str,
    src_raw: Option<String>,
    dst_ptr_is_null: bool,
    dst_raw: Option<String>,
    flags: u32,
) -> i32 {
    env.recorder
        .record_hle_call("KERNEL32.dll", api_name, HleCallDisposition::Handled);
    let Some(src) = src_raw.filter(|s| !s.trim().is_empty()) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let dst = if dst_ptr_is_null {
        None
    } else {
        let Some(d) = dst_raw.filter(|s| !s.trim().is_empty()) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        Some(resolve_linux_path(env, &d))
    };
    let src_host = resolve_linux_path(env, &src);
    match move_host_path(&src_host, dst.as_deref(), flags) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(code) => {
            set_last_error(code);
            0
        }
    }
}

unsafe extern "win64" fn hle_move_file_w(src: *const u16, dst: *const u16) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    if dst.is_null() {
        env.recorder
            .record_hle_call("KERNEL32.dll", "MoveFileW", HleCallDisposition::Handled);
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    move_file_impl(&env, "MoveFileW", read_wstr(src), false, read_wstr(dst), 0)
}

unsafe extern "win64" fn hle_move_file_a(src: *const u8, dst: *const u8) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    if dst.is_null() {
        env.recorder
            .record_hle_call("KERNEL32.dll", "MoveFileA", HleCallDisposition::Handled);
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    move_file_impl(&env, "MoveFileA", read_cstr(src), false, read_cstr(dst), 0)
}

unsafe extern "win64" fn hle_move_file_ex_w(src: *const u16, dst: *const u16, flags: u32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    move_file_impl(
        &env,
        "MoveFileExW",
        read_wstr(src),
        dst.is_null(),
        if dst.is_null() { None } else { read_wstr(dst) },
        flags,
    )
}

unsafe extern "win64" fn hle_move_file_ex_a(src: *const u8, dst: *const u8, flags: u32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    move_file_impl(
        &env,
        "MoveFileExA",
        read_cstr(src),
        dst.is_null(),
        if dst.is_null() { None } else { read_cstr(dst) },
        flags,
    )
}

unsafe extern "win64" fn hle_replace_file_w(
    replaced: *const u16,
    replacement: *const u16,
    backup: *const u16,
    flags: u32,
    exclude: *mut c_void,
    reserved: *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", "ReplaceFileW", HleCallDisposition::Handled);
    if !exclude.is_null() || !reserved.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(replaced_raw) = read_wstr(replaced).filter(|s| !s.trim().is_empty()) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(replacement_raw) = read_wstr(replacement).filter(|s| !s.trim().is_empty()) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let backup_host = if backup.is_null() {
        None
    } else {
        let Some(b_raw) = read_wstr(backup).filter(|s| !s.trim().is_empty()) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        Some(resolve_linux_path(&env, &b_raw))
    };
    let replaced_host = resolve_linux_path(&env, &replaced_raw);
    let replacement_host = resolve_linux_path(&env, &replacement_raw);
    match replace_host_file(
        &replaced_host,
        &replacement_host,
        backup_host.as_deref(),
        flags,
    ) {
        Ok(()) => {
            set_last_error(0);
            1
        }
        Err(code) => {
            set_last_error(code);
            0
        }
    }
}

// ---- Timing, System Info, Codepage, RNG, VEH ----

unsafe extern "win64" fn hle_query_performance_counter(out: *mut i64) -> i32 {
    if out.is_null() {
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    *out = env.sys_services.query_performance_counter(&env.recorder) as i64;
    1
}

unsafe extern "win64" fn hle_query_performance_frequency(out: *mut i64) -> i32 {
    if out.is_null() {
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        *out = 10_000_000;
        return 1;
    };
    *out = env.sys_services.query_performance_frequency(&env.recorder) as i64;
    1
}

unsafe extern "win64" fn hle_get_tick_count64() -> u64 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 1;
    };
    env.sys_services.get_tick_count64(&env.recorder)
}

unsafe extern "win64" fn hle_get_tick_count() -> u32 {
    hle_get_tick_count64() as u32
}

unsafe extern "win64" fn hle_sleep(ms: u32) {
    let exited_code = {
        if let Some(env) = LinuxExecEnv::get_env() {
            if let Some(code) = process_exit_code_if_exited(&env) {
                Some(code)
            } else {
                env.threading.sleep_interruptible(ms);
                process_exit_code_if_exited(&env)
            }
        } else {
            if ms == 0 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_millis(u64::from(ms)));
            }
            None
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
}

unsafe extern "win64" fn hle_sleep_ex(ms: u32, _alertable: i32) -> u32 {
    hle_sleep(ms);
    0
}

unsafe extern "win64" fn hle_switch_to_thread() -> i32 {
    let exited_code = {
        if let Some(env) = LinuxExecEnv::get_env() {
            if let Some(code) = process_exit_code_if_exited(&env) {
                Some(code)
            } else {
                let _ = env.threading.switch_to_thread(&env.recorder);
                process_exit_code_if_exited(&env)
            }
        } else {
            std::thread::yield_now();
            None
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    1
}

unsafe extern "win64" fn hle_get_system_time_as_file_time(out: *mut [u32; 2]) {
    if out.is_null() {
        return;
    }
    let ft = if let Some(env) = LinuxExecEnv::get_env() {
        env.sys_services.get_system_time_as_file_time(&env.recorder)
    } else {
        system_time_to_filetime_100ns(Some(SystemTime::now()))
    };
    *out = [ft as u32, (ft >> 32) as u32];
}

unsafe extern "win64" fn hle_get_system_info(out: *mut [u8; 48]) {
    if out.is_null() {
        return;
    }
    let info = if let Some(env) = LinuxExecEnv::get_env() {
        env.sys_services.get_system_info(&env.recorder)
    } else {
        al_hle::GuestSystemInfo::host_default()
    };
    *out = info.to_win64_bytes();
}

unsafe extern "win64" fn hle_get_logical_processor_info_ex(
    relationship: u32,
    buf: *mut u8,
    returned_len: *mut u32,
) -> i32 {
    if returned_len.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let rel = match relationship {
        0 => LogicalProcessorRelation::ProcessorCore,
        1 => LogicalProcessorRelation::NumaNode,
        2 => LogicalProcessorRelation::Cache,
        3 => LogicalProcessorRelation::ProcessorPackage,
        4 => LogicalProcessorRelation::Group,
        _ => LogicalProcessorRelation::All,
    };
    let bytes = env
        .sys_services
        .get_logical_processor_information_ex(rel, &env.recorder)
        .to_win64_bytes();
    let cap = *returned_len as usize;
    *returned_len = bytes.len() as u32;
    if buf.is_null() || cap < bytes.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_get_current_processor_number_ex(proc_num: *mut [u8; 4]) {
    if proc_num.is_null() {
        return;
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        *proc_num = env
            .sys_services
            .get_current_processor_number_ex(&env.recorder)
            .to_win64_bytes();
    } else {
        *proc_num = [0; 4];
    }
}

unsafe extern "win64" fn hle_is_processor_feature_present(feature: u32) -> i32 {
    // Spec: Windows SDK `winnt.h` `PF_*` processor feature IDs.
    let ok = match feature {
        6 => std::is_x86_feature_detected!("sse"), // PF_XMMI_INSTRUCTIONS_AVAILABLE
        10 => std::is_x86_feature_detected!("sse2"), // PF_XMMI64_INSTRUCTIONS_AVAILABLE
        12 => true,                                // PF_NX_ENABLED (always on x86_64 Linux)
        13 => std::is_x86_feature_detected!("sse3"), // PF_SSE3_INSTRUCTIONS_AVAILABLE
        14 => std::is_x86_feature_detected!("cmpxchg16b"), // PF_COMPARE_EXCHANGE128
        17 => std::is_x86_feature_detected!("xsave"), // PF_XSAVE_ENABLED
        23 => true,                                // PF_FASTFAIL_AVAILABLE
        36 => std::is_x86_feature_detected!("ssse3"), // PF_SSSE3_INSTRUCTIONS_AVAILABLE
        37 => std::is_x86_feature_detected!("sse4.1"), // PF_SSE4_1_INSTRUCTIONS_AVAILABLE
        38 => std::is_x86_feature_detected!("sse4.2"), // PF_SSE4_2_INSTRUCTIONS_AVAILABLE
        39 => std::is_x86_feature_detected!("avx"), // PF_AVX_INSTRUCTIONS_AVAILABLE
        40 => std::is_x86_feature_detected!("avx2"), // PF_AVX2_INSTRUCTIONS_AVAILABLE
        41 => std::is_x86_feature_detected!("avx512f"), // PF_AVX512F_INSTRUCTIONS_AVAILABLE
        _ => false,
    };
    i32::from(ok)
}

unsafe extern "win64" fn hle_rtl_get_version(ver: *mut u8) -> i32 {
    if ver.is_null() {
        return al_hle::NTSTATUS_INVALID_PARAMETER as i32;
    }
    let size = u32::from_le_bytes(std::slice::from_raw_parts(ver, 4).try_into().unwrap());
    if size >= 20 {
        let out = std::slice::from_raw_parts_mut(ver, size.min(284) as usize);
        out[4..8].copy_from_slice(&10u32.to_le_bytes());
        out[8..12].copy_from_slice(&0u32.to_le_bytes());
        out[12..16].copy_from_slice(&19045u32.to_le_bytes());
        out[16..20].copy_from_slice(&2u32.to_le_bytes());
    }
    0
}

unsafe extern "win64" fn hle_get_version_ex_w(ver: *mut u8) -> i32 {
    i32::from(hle_rtl_get_version(ver) == 0)
}

unsafe extern "win64" fn hle_get_version_ex_a(ver: *mut u8) -> i32 {
    i32::from(hle_rtl_get_version(ver) == 0)
}

unsafe extern "win64" fn hle_flush_instruction_cache(
    _proc: *mut c_void,
    _base: *const c_void,
    _size: usize,
) -> i32 {
    1
}

unsafe extern "win64" fn hle_is_debugger_present() -> i32 {
    0
}

unsafe extern "win64" fn hle_check_remote_debugger_present(
    _proc: *mut c_void,
    present: *mut i32,
) -> i32 {
    if !present.is_null() {
        *present = 0;
    }
    1
}

unsafe extern "win64" fn hle_output_debug_string_a(s: *const u8) {
    if let (Some(env), Some(msg)) = (LinuxExecEnv::get_env(), read_cstr(s)) {
        env.sys_services
            .output_debug_string(false, &msg, &env.recorder);
    }
}
unsafe extern "win64" fn hle_output_debug_string_w(s: *const u16) {
    if let (Some(env), Some(msg)) = (LinuxExecEnv::get_env(), read_wstr(s)) {
        env.sys_services
            .output_debug_string(true, &msg, &env.recorder);
    }
}

unsafe extern "win64" fn hle_get_system_time_precise_as_file_time(out: *mut [u32; 2]) {
    if out.is_null() {
        return;
    }
    let ft = if let Some(env) = LinuxExecEnv::get_env() {
        env.sys_services
            .get_system_time_precise_as_file_time(&env.recorder)
    } else {
        system_time_to_filetime_100ns(Some(SystemTime::now()))
    };
    *out = [ft as u32, (ft >> 32) as u32];
}

unsafe extern "win64" fn hle_query_thread_cycle_time(
    h_thread: *mut c_void,
    cycle_time: *mut u64,
) -> i32 {
    if cycle_time.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    *cycle_time = env
        .sys_services
        .query_thread_cycle_time(h_thread as usize as u64, &env.recorder);
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_is_thread_a_fiber() -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(env.threading.get_current_fiber(&env.recorder) != 0)
}

unsafe extern "win64" fn hle_set_thread_stack_guarantee(stack_size: *mut u32) -> i32 {
    if stack_size.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let requested = *stack_size;
    if let Some(env) = LinuxExecEnv::get_env() {
        let prev = if requested > 0 {
            env.stack_guarantee.swap(requested, Ordering::AcqRel)
        } else {
            env.stack_guarantee.load(Ordering::Acquire)
        };
        *stack_size = prev;
    } else {
        *stack_size = 0x2000;
    }
    set_last_error(0);
    1
}

fn format_message_text(message_id: u32) -> String {
    match message_id {
        0 => "The operation completed successfully.".to_owned(),
        2 => "The system cannot find the file specified.".to_owned(),
        5 => "Access is denied.".to_owned(),
        6 => "The handle is invalid.".to_owned(),
        8 => "Not enough memory resources are available to process this command.".to_owned(),
        18 => "There are no more files.".to_owned(),
        38 => "Reached the end of the file.".to_owned(),
        50 => "The request is not supported.".to_owned(),
        87 => "The parameter is incorrect.".to_owned(),
        122 => "The data area passed to a system call is too small.".to_owned(),
        126 => "The specified module could not be found.".to_owned(),
        127 => "The specified procedure could not be found.".to_owned(),
        183 => "Cannot create a file when that file already exists.".to_owned(),
        258 => "The wait operation timed out.".to_owned(),
        997 => "Overlapped I/O operation is in progress.".to_owned(),
        _ => format!("Win32 error 0x{message_id:08X}."),
    }
}

unsafe extern "win64" fn hle_format_message_w(
    flags: u32,
    _source: *const c_void,
    message_id: u32,
    _language_id: u32,
    buffer: *mut u16,
    size: u32,
    _arguments: *const c_void,
) -> u32 {
    if buffer.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let msg = format_message_text(message_id);
    let wide = to_wide_z(&msg);
    let chars_no_nul = (wide.len() - 1) as u32;
    if (flags & 0x0100) != 0 {
        // FORMAT_MESSAGE_ALLOCATE_BUFFER: `buffer` is `LPWSTR*`
        let byte_len = wide.len().saturating_mul(2);
        let mem = hle_local_alloc(0x40, byte_len).cast::<u16>();
        if mem.is_null() {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        }
        ptr::copy_nonoverlapping(wide.as_ptr(), mem, wide.len());
        *(buffer.cast::<u64>()) = mem as usize as u64;
        set_last_error(0);
        return chars_no_nul;
    }
    if size == 0 || (size as usize) < wide.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    ptr::copy_nonoverlapping(wide.as_ptr(), buffer, wide.len());
    set_last_error(0);
    chars_no_nul
}

unsafe extern "win64" fn hle_format_message_a(
    flags: u32,
    _source: *const c_void,
    message_id: u32,
    _language_id: u32,
    buffer: *mut u8,
    size: u32,
    _arguments: *const c_void,
) -> u32 {
    if buffer.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let msg = format_message_text(message_id);
    let bytes = msg.as_bytes();
    let chars_no_nul = bytes.len() as u32;
    if (flags & 0x0100) != 0 {
        let mem = hle_local_alloc(0x40, bytes.len() + 1).cast::<u8>();
        if mem.is_null() {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        }
        ptr::copy_nonoverlapping(bytes.as_ptr(), mem, bytes.len());
        *mem.add(bytes.len()) = 0;
        *(buffer.cast::<u64>()) = mem as usize as u64;
        set_last_error(0);
        return chars_no_nul;
    }
    if size == 0 || (size as usize) < bytes.len() + 1 {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let written = write_cstr_buf(buffer, size as usize, &msg);
    set_last_error(0);
    written
}

unsafe extern "win64" fn hle_create_toolhelp32_snapshot(
    _flags: u32,
    _th32_pid: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_HANDLE_VAL;
    };
    let mut entries = Vec::new();
    let main_name = Path::new(&env.guest_exe_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("guest.exe")
        .to_owned();
    entries.push(LinuxToolhelpModuleEntry {
        base_addr: env.guest_base,
        base_size: env.guest_size as u32,
        module_name: main_name,
        exe_path: env.guest_exe_path.clone(),
    });
    {
        let mods = env
            .loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for m in mods.values() {
            if !m.is_primary_exe {
                entries.push(LinuxToolhelpModuleEntry {
                    base_addr: m.base_addr,
                    base_size: m.image_size as u32,
                    module_name: m.module_name.clone(),
                    exe_path: m.guest_path.clone(),
                });
            }
        }
    }
    let syn = env
        .synthetic_hmods
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (dll, &base) in syn.iter() {
        entries.push(LinuxToolhelpModuleEntry {
            base_addr: base,
            base_size: 0x10000,
            module_name: dll.clone(),
            exe_path: format!("C:\\Windows\\System32\\{dll}"),
        });
    }
    drop(syn);
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.toolhelp_snapshots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, LinuxToolhelpSnapshot { entries, cursor: 0 });
    set_last_error(0);
    h as usize as *mut c_void
}

unsafe fn write_module_entry32w(
    lpme: *mut u8,
    entry: &LinuxToolhelpModuleEntry,
    module_id: u32,
    pid: u32,
) -> i32 {
    if lpme.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let dw_size = u32::from_le_bytes(ptr::read_unaligned(lpme.cast::<[u8; 4]>()));
    if dw_size < 1080 {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let out = std::slice::from_raw_parts_mut(lpme, 1080);
    out.fill(0);
    out[0..4].copy_from_slice(&1080u32.to_le_bytes());
    out[4..8].copy_from_slice(&module_id.to_le_bytes());
    out[8..12].copy_from_slice(&pid.to_le_bytes());
    out[12..16].copy_from_slice(&0xFFFFu32.to_le_bytes());
    out[16..20].copy_from_slice(&0xFFFFu32.to_le_bytes());
    out[24..32].copy_from_slice(&entry.base_addr.to_le_bytes());
    out[32..36].copy_from_slice(&entry.base_size.to_le_bytes());
    out[40..48].copy_from_slice(&entry.base_addr.to_le_bytes());
    let mod_w: Vec<u16> = entry.module_name.encode_utf16().take(255).collect();
    for (i, u) in mod_w.iter().enumerate() {
        out[48 + i * 2..50 + i * 2].copy_from_slice(&u.to_le_bytes());
    }
    let exe_w: Vec<u16> = entry.exe_path.encode_utf16().take(259).collect();
    for (i, u) in exe_w.iter().enumerate() {
        out[560 + i * 2..562 + i * 2].copy_from_slice(&u.to_le_bytes());
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_module32_first_w(snapshot: *mut c_void, lpme: *mut u8) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = snapshot as usize as u64;
    let mut snaps = env
        .toolhelp_snapshots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(snap) = snaps.get_mut(&h) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    snap.cursor = 0;
    if let Some(first) = snap.entries.first() {
        let ok = write_module_entry32w(lpme, first, 1, std::process::id());
        if ok != 0 {
            snap.cursor = 1;
        }
        ok
    } else {
        set_last_error(ERROR_NO_MORE_FILES);
        0
    }
}

unsafe extern "win64" fn hle_module32_next_w(snapshot: *mut c_void, lpme: *mut u8) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = snapshot as usize as u64;
    let mut snaps = env
        .toolhelp_snapshots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(snap) = snaps.get_mut(&h) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let idx = snap.cursor;
    if let Some(entry) = snap.entries.get(idx) {
        let ok = write_module_entry32w(lpme, entry, (idx + 1) as u32, std::process::id());
        if ok != 0 {
            snap.cursor += 1;
        }
        ok
    } else {
        set_last_error(ERROR_NO_MORE_FILES);
        0
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn hle_nt_read_file(
    file_handle: *mut c_void,
    event: *mut c_void,
    _apc_routine: *const c_void,
    _apc_context: *mut c_void,
    io_status_block: *mut [u64; 2],
    buffer: *mut u8,
    length: u32,
    byte_offset: *const i64,
    _key: *const u32,
) -> i32 {
    if io_status_block.is_null() || buffer.is_null() {
        return STATUS_INVALID_PARAMETER_NT;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return STATUS_UNSUCCESSFUL_NT;
    };
    let mut ov = [0u64; 4]; // 32-byte synthetic OVERLAPPED
    let use_ov = !byte_offset.is_null() && *byte_offset >= 0;
    if use_ov {
        ov[2] = *byte_offset as u64;
    }
    let mut n_read = 0u32;
    let ok = hle_read_file(
        file_handle,
        buffer,
        length,
        &mut n_read,
        if use_ov {
            ov.as_mut_ptr().cast::<c_void>()
        } else {
            ptr::null_mut()
        },
    );
    if ok == 0 {
        let err = get_last_error();
        let st = match err {
            ERROR_INVALID_HANDLE => STATUS_INVALID_HANDLE_NT,
            ERROR_HANDLE_EOF => STATUS_END_OF_FILE_NT,
            _ => STATUS_UNSUCCESSFUL_NT,
        };
        *io_status_block = [st as i64 as u64, 0];
        return st;
    }
    if n_read == 0 && length > 0 {
        *io_status_block = [STATUS_END_OF_FILE_NT as i64 as u64, 0];
        return STATUS_END_OF_FILE_NT;
    }
    *io_status_block = [0, u64::from(n_read)];
    if !event.is_null() {
        let _ = env
            .threading
            .set_event(event as usize as u64, &env.recorder);
    }
    STATUS_SUCCESS
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn hle_nt_write_file(
    file_handle: *mut c_void,
    event: *mut c_void,
    _apc_routine: *const c_void,
    _apc_context: *mut c_void,
    io_status_block: *mut [u64; 2],
    buffer: *const u8,
    length: u32,
    byte_offset: *const i64,
    _key: *const u32,
) -> i32 {
    if io_status_block.is_null() || (buffer.is_null() && length > 0) {
        return STATUS_INVALID_PARAMETER_NT;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return STATUS_UNSUCCESSFUL_NT;
    };
    let mut ov = [0u64; 4];
    let use_ov = !byte_offset.is_null() && *byte_offset >= 0;
    if use_ov {
        ov[2] = *byte_offset as u64;
    }
    let mut n_written = 0u32;
    let ok = hle_write_file(
        file_handle,
        buffer,
        length,
        &mut n_written,
        if use_ov {
            ov.as_mut_ptr().cast::<c_void>()
        } else {
            ptr::null_mut()
        },
    );
    if ok == 0 {
        let st = match get_last_error() {
            ERROR_INVALID_HANDLE => STATUS_INVALID_HANDLE_NT,
            _ => STATUS_UNSUCCESSFUL_NT,
        };
        *io_status_block = [st as i64 as u64, 0];
        return st;
    }
    *io_status_block = [0, u64::from(n_written)];
    if !event.is_null() {
        let _ = env
            .threading
            .set_event(event as usize as u64, &env.recorder);
    }
    STATUS_SUCCESS
}

fn read_unicode_string_opt(unicode_str: *const u8) -> Option<String> {
    if unicode_str.is_null() {
        return None;
    }
    // SAFETY: Caller supplies a Win32 UNICODE_STRING { Length: u16, MaximumLength: u16, Buffer: *const u16 }.
    unsafe {
        let len_bytes = ptr::read_unaligned(unicode_str.cast::<u16>()) as usize;
        let buf_ptr = ptr::read_unaligned(unicode_str.add(8).cast::<usize>()) as *const u16;
        if len_bytes == 0 || buf_ptr.is_null() {
            return None;
        }
        let units = std::slice::from_raw_parts(buf_ptr, len_bytes / 2);
        Some(String::from_utf16_lossy(units))
    }
}

fn nt_dir_layout_from_class(file_info_class: u32) -> Option<al_hle::DirInfoLayout> {
    match file_info_class {
        1 => Some(al_hle::DirInfoLayout::Directory),
        2 => Some(al_hle::DirInfoLayout::FullDirectory),
        3 => Some(al_hle::DirInfoLayout::BothDirectory),
        12 => Some(al_hle::DirInfoLayout::Names),
        37 => Some(al_hle::DirInfoLayout::IdBothDirectory),
        38 => Some(al_hle::DirInfoLayout::IdFullDirectory),
        60 => Some(al_hle::DirInfoLayout::IdExtdDirectory),
        _ => None,
    }
}

unsafe extern "win64" fn hle_nt_query_directory_file(
    h_file: *mut c_void,
    event: *mut c_void,
    _apc_routine: *mut c_void,
    _apc_context: *mut c_void,
    io_status_block: *mut [u64; 2],
    file_information: *mut u8,
    length: u32,
    file_info_class: u32,
    return_single_entry: u8,
    file_name: *const u8,
    restart_scan: u8,
) -> i32 {
    if io_status_block.is_null() || file_information.is_null() || length == 0 {
        return STATUS_INVALID_PARAMETER_NT;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        *io_status_block = [STATUS_UNSUCCESSFUL_NT as i64 as u64, 0];
        return STATUS_UNSUCCESSFUL_NT;
    };
    env.recorder.record_hle_call(
        "ntdll.dll",
        "NtQueryDirectoryFile",
        HleCallDisposition::Handled,
    );
    let Some(layout) = nt_dir_layout_from_class(file_info_class) else {
        *io_status_block = [STATUS_NOT_SUPPORTED_NT as i64 as u64, 0];
        return STATUS_NOT_SUPPORTED_NT;
    };
    let h = h_file as usize as u64;
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    let Some(entry) = entry else {
        *io_status_block = [STATUS_INVALID_HANDLE_NT as i64 as u64, 0];
        return STATUS_INVALID_HANDLE_NT;
    };
    let pattern = read_unicode_string_opt(file_name);
    let mut guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out_slice = std::slice::from_raw_parts_mut(file_information, length as usize);
    let status = match query_dir_handle_entries(
        &mut guard,
        layout,
        restart_scan != 0,
        return_single_entry != 0,
        pattern.as_deref(),
        out_slice,
    ) {
        Ok((bytes_written, _)) => {
            *io_status_block = [0, bytes_written as u64];
            STATUS_SUCCESS
        }
        Err(ERROR_NO_MORE_FILES) => {
            *io_status_block = [STATUS_NO_MORE_FILES_NT as i64 as u64, 0];
            STATUS_NO_MORE_FILES_NT
        }
        Err(ERROR_FILE_NOT_FOUND) => {
            *io_status_block = [STATUS_NO_SUCH_FILE_NT as i64 as u64, 0];
            STATUS_NO_SUCH_FILE_NT
        }
        Err(ERROR_MORE_DATA) => {
            *io_status_block = [STATUS_BUFFER_OVERFLOW_NT as i64 as u64, 0];
            STATUS_BUFFER_OVERFLOW_NT
        }
        Err(ERROR_DIRECTORY) => {
            *io_status_block = [STATUS_NOT_A_DIRECTORY_NT as i64 as u64, 0];
            STATUS_NOT_A_DIRECTORY_NT
        }
        Err(ERROR_INVALID_HANDLE) => {
            *io_status_block = [STATUS_INVALID_HANDLE_NT as i64 as u64, 0];
            STATUS_INVALID_HANDLE_NT
        }
        Err(_) => {
            *io_status_block = [STATUS_UNSUCCESSFUL_NT as i64 as u64, 0];
            STATUS_UNSUCCESSFUL_NT
        }
    };
    if !event.is_null() {
        let _ = env
            .threading
            .set_event(event as usize as u64, &env.recorder);
    }
    status
}

unsafe extern "win64" fn hle_nt_query_directory_file_ex(
    h_file: *mut c_void,
    event: *mut c_void,
    apc_routine: *mut c_void,
    apc_context: *mut c_void,
    io_status_block: *mut [u64; 2],
    file_information: *mut u8,
    length: u32,
    file_info_class: u32,
    query_flags: u32,
    file_name: *const u8,
) -> i32 {
    // SL_RESTART_SCAN = 0x01, SL_RETURN_SINGLE_ENTRY = 0x02
    let restart_scan = u8::from((query_flags & 0x01) != 0);
    let return_single_entry = u8::from((query_flags & 0x02) != 0);
    hle_nt_query_directory_file(
        h_file,
        event,
        apc_routine,
        apc_context,
        io_status_block,
        file_information,
        length,
        file_info_class,
        return_single_entry,
        file_name,
        restart_scan,
    )
}

unsafe extern "win64" fn hle_rtl_nt_status_to_dos_error(status: i32) -> u32 {
    match status as u32 {
        0 => 0,
        0x0000_0103 => ERROR_IO_PENDING_ERR, // STATUS_PENDING
        0x8000_0005 => ERROR_MORE_DATA,      // STATUS_BUFFER_OVERFLOW
        0x8000_0006 => ERROR_NO_MORE_FILES,  // STATUS_NO_MORE_FILES
        0xC000_0004 => ERROR_INSUFFICIENT_BUFFER,
        0xC000_0005 | 0xC000_0022 => ERROR_ACCESS_DENIED,
        0xC000_0008 => ERROR_INVALID_HANDLE,
        0xC000_000D => ERROR_INVALID_PARAMETER,
        0xC000_000F | 0xC000_0034 => ERROR_FILE_NOT_FOUND,
        0xC000_0011 => ERROR_HANDLE_EOF,
        0xC000_0035 => ERROR_ALREADY_EXISTS,
        0xC000_00BB => ERROR_NOT_SUPPORTED,
        0xC000_0103 => ERROR_DIRECTORY,
        other => other & 0xFFFF,
    }
}

unsafe extern "win64" fn hle_encode_pointer(ptr_val: *mut c_void) -> *mut c_void {
    ((ptr_val as usize) ^ 0x5A5A_5A5A_5A5A_5A5A) as *mut c_void
}

unsafe extern "win64" fn hle_decode_pointer(ptr_val: *mut c_void) -> *mut c_void {
    ((ptr_val as usize) ^ 0x5A5A_5A5A_5A5A_5A5A) as *mut c_void
}

unsafe extern "win64" fn hle_multi_byte_to_wide_char(
    _code_page: u32,
    _flags: u32,
    mb_str: *const u8,
    mb_len: i32,
    wc_str: *mut u16,
    wc_len: i32,
) -> i32 {
    if mb_str.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let bytes: Vec<u8> = if mb_len < 0 {
        let mut v = Vec::new();
        for i in 0..65_536 {
            let b = *mb_str.add(i);
            v.push(b);
            if b == 0 {
                break;
            }
        }
        v
    } else {
        std::slice::from_raw_parts(mb_str, mb_len as usize).to_vec()
    };
    let text = String::from_utf8_lossy(&bytes);
    let units: Vec<u16> = text.encode_utf16().collect();
    if wc_len == 0 || wc_str.is_null() {
        return units.len() as i32;
    }
    if (wc_len as usize) < units.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    ptr::copy_nonoverlapping(units.as_ptr(), wc_str, units.len());
    units.len() as i32
}

unsafe extern "win64" fn hle_wide_char_to_multi_byte(
    _code_page: u32,
    _flags: u32,
    wc_str: *const u16,
    wc_len: i32,
    mb_str: *mut u8,
    mb_len: i32,
    _default_char: *const u8,
    _used_default: *mut i32,
) -> i32 {
    if wc_str.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let units: Vec<u16> = if wc_len < 0 {
        let mut v = Vec::new();
        for i in 0..65_536 {
            let u = *wc_str.add(i);
            v.push(u);
            if u == 0 {
                break;
            }
        }
        v
    } else {
        std::slice::from_raw_parts(wc_str, wc_len as usize).to_vec()
    };
    let text = String::from_utf16_lossy(&units);
    let bytes = text.as_bytes();
    if mb_len == 0 || mb_str.is_null() {
        return bytes.len() as i32;
    }
    if (mb_len as usize) < bytes.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    ptr::copy_nonoverlapping(bytes.as_ptr(), mb_str, bytes.len());
    bytes.len() as i32
}

unsafe extern "win64" fn hle_get_acp() -> u32 {
    65001
}

unsafe extern "win64" fn hle_get_oemcp() -> u32 {
    65001
}

unsafe extern "win64" fn hle_is_valid_code_page(_cp: u32) -> i32 {
    1
}

unsafe extern "win64" fn hle_get_cp_info(_cp: u32, cp_info: *mut u8) -> i32 {
    if cp_info.is_null() {
        return 0;
    }
    let slice = std::slice::from_raw_parts_mut(cp_info, 20);
    slice.fill(0);
    slice[0..4].copy_from_slice(&4u32.to_le_bytes()); // MaxCharSize
    slice[4] = b'?';
    1
}

unsafe extern "win64" fn hle_is_valid_locale_name(_name: *const u16) -> i32 {
    1
}

fn parse_linux_exec_spans(maps: &str) -> Vec<(u64, u64)> {
    let mut spans: Vec<(u64, u64)> = Vec::new();
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else {
            continue;
        };
        let Some(perms) = parts.next() else {
            continue;
        };
        if perms.as_bytes().get(2) != Some(&b'x') {
            continue;
        }
        if matches!(parts.clone().last(), Some("[vvar]" | "[vsyscall]")) {
            continue;
        }
        let Some((low_s, high_s)) = range.split_once('-') else {
            continue;
        };
        let (Ok(low), Ok(high)) = (
            u64::from_str_radix(low_s, 16),
            u64::from_str_radix(high_s, 16),
        ) else {
            continue;
        };
        let start = low.max(MIN_VALID_GUEST_ADDR);
        let end = high.min(MAX_VALID_USER_ADDR);
        if start < end {
            spans.push((start, end));
        }
    }
    spans.sort_by_key(|&(s, e)| (s, e));
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        if let Some(last) = merged.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        merged.push((start, end));
    }
    merged
}

struct LinuxExecMem {
    state: std::cell::OnceCell<(HostCheckedMemory, Vec<(u64, u64)>)>,
}

impl LinuxExecMem {
    fn new() -> Self {
        Self {
            state: std::cell::OnceCell::new(),
        }
    }

    fn init_state() -> (HostCheckedMemory, Vec<(u64, u64)>) {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        let mem = HostCheckedMemory::parse_proc_maps_str(&maps);
        let exec_spans = parse_linux_exec_spans(&maps);
        (mem, exec_spans)
    }

    fn maps(&self) -> &HostCheckedMemory {
        &self.state.get_or_init(Self::init_state).0
    }

    fn is_executable(&self, addr: u64) -> bool {
        if !(MIN_VALID_GUEST_ADDR..MAX_VALID_USER_ADDR).contains(&addr) {
            return false;
        }
        let spans = &self.state.get_or_init(Self::init_state).1;
        let idx = spans.partition_point(|&(start, _)| start <= addr);
        idx > 0 && addr < spans[idx - 1].1
    }
}

impl crate::seh_unwind::GuestMemReader for LinuxExecMem {
    fn read_bytes(&self, addr: u64, dst: &mut [u8]) -> bool {
        self.maps().read_bytes(addr, dst)
    }
}

impl GuestMemAccess for LinuxExecMem {
    fn can_write(&self, addr: u64, len: usize) -> bool {
        self.maps().can_write(addr, len)
    }

    fn write_bytes(&self, addr: u64, src: &[u8]) -> bool {
        self.maps().write_bytes(addr, src)
    }
}

#[cfg(test)]
thread_local! {
    static TEST_SEH_DISPATCHER: std::cell::RefCell<Option<Arc<SehDispatcher>>> =
        const { std::cell::RefCell::new(None) };
}

fn active_seh_dispatcher() -> Option<Arc<SehDispatcher>> {
    if let Some(env) = LinuxExecEnv::get_env() {
        return Some(Arc::clone(&env.seh_dispatch));
    }
    #[cfg(test)]
    if let Some(disp) = TEST_SEH_DISPATCHER.with(|c| c.borrow().clone()) {
        return Some(disp);
    }
    None
}

#[repr(C, align(16))]
struct CapturedRegisters {
    gpr: [u64; 16],
    rip: u64,
    eflags: u32,
    mxcsr: u32,
    seg_cs: u16,
    seg_ds: u16,
    seg_es: u16,
    seg_fs: u16,
    seg_gs: u16,
    seg_ss: u16,
    _pad: u32,
    xmm: [u128; 16],
}

const _: () = {
    assert!(std::mem::size_of::<CapturedRegisters>() == 0x1A0);
    assert!(std::mem::offset_of!(CapturedRegisters, gpr) == 0x00);
    assert!(std::mem::offset_of!(CapturedRegisters, rip) == 0x80);
    assert!(std::mem::offset_of!(CapturedRegisters, eflags) == 0x88);
    assert!(std::mem::offset_of!(CapturedRegisters, mxcsr) == 0x8C);
    assert!(std::mem::offset_of!(CapturedRegisters, seg_cs) == 0x90);
    assert!(std::mem::offset_of!(CapturedRegisters, seg_ss) == 0x9A);
    assert!(std::mem::offset_of!(CapturedRegisters, xmm) == 0xA0);
};

impl CapturedRegisters {
    fn to_snapshot(&self) -> CaptureContextSnapshot {
        let mut unwind = crate::seh_unwind::UnwindContext {
            rip: self.rip,
            eflags: self.eflags,
            ..Default::default()
        };
        for (reg, &val) in self.gpr.iter().enumerate() {
            let _ = unwind.set_gp(reg as u8, val);
        }
        for reg in 6..=15u8 {
            let _ = unwind.set_xmm(reg, self.xmm[usize::from(reg)]);
        }
        let mut snap = CaptureContextSnapshot::from_unwind_context(unwind);
        snap.xmm0 = self.xmm[0];
        snap.xmm1 = self.xmm[1];
        snap.xmm2 = self.xmm[2];
        snap.xmm3 = self.xmm[3];
        snap.xmm4 = self.xmm[4];
        snap.xmm5 = self.xmm[5];
        snap.mxcsr = self.mxcsr;
        if self.seg_cs != 0 {
            snap.seg_cs = self.seg_cs;
        }
        if self.seg_ds != 0 {
            snap.seg_ds = self.seg_ds;
        }
        if self.seg_es != 0 {
            snap.seg_es = self.seg_es;
        }
        if self.seg_fs != 0 {
            snap.seg_fs = self.seg_fs;
        }
        if self.seg_gs != 0 {
            snap.seg_gs = self.seg_gs;
        }
        if self.seg_ss != 0 {
            snap.seg_ss = self.seg_ss;
        }
        snap
    }
}

unsafe extern "win64" fn hle_rtl_capture_context_inner(
    context_record: *mut u8,
    regs: *const CapturedRegisters,
) {
    if regs.is_null() {
        return;
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "ntdll.dll",
            "RtlCaptureContext",
            HleCallDisposition::Handled,
        );
    }
    let mem = LinuxExecMem::new();
    let snap = (*regs).to_snapshot();
    let context_addr = context_record as usize as u64;
    if let Some(disp) = active_seh_dispatcher() {
        let _ = disp.rtl_capture_context(&mem, context_addr, &snap);
    } else {
        let _ = rtl_capture_context(&mem, context_addr, &snap);
    }
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "win64" fn hle_rtl_capture_context(_context_record: *mut u8) {
    core::arch::naked_asm!(
        "pushfq",
        "sub rsp, 0x1D0",
        "mov [rsp + 0x20], rax",
        "mov [rsp + 0x28], rcx",
        "mov [rsp + 0x30], rdx",
        "mov [rsp + 0x38], rbx",
        "lea rax, [rsp + 0x1E0]",
        "mov [rsp + 0x40], rax",
        "mov [rsp + 0x48], rbp",
        "mov [rsp + 0x50], rsi",
        "mov [rsp + 0x58], rdi",
        "mov [rsp + 0x60], r8",
        "mov [rsp + 0x68], r9",
        "mov [rsp + 0x70], r10",
        "mov [rsp + 0x78], r11",
        "mov [rsp + 0x80], r12",
        "mov [rsp + 0x88], r13",
        "mov [rsp + 0x90], r14",
        "mov [rsp + 0x98], r15",
        "mov rax, [rsp + 0x1D8]",
        "mov [rsp + 0xA0], rax",
        "mov eax, dword ptr [rsp + 0x1D0]",
        "mov dword ptr [rsp + 0xA8], eax",
        "stmxcsr dword ptr [rsp + 0xAC]",
        "mov eax, cs",
        "mov word ptr [rsp + 0xB0], ax",
        "mov eax, ds",
        "mov word ptr [rsp + 0xB2], ax",
        "mov eax, es",
        "mov word ptr [rsp + 0xB4], ax",
        "mov eax, fs",
        "mov word ptr [rsp + 0xB6], ax",
        "mov eax, gs",
        "mov word ptr [rsp + 0xB8], ax",
        "mov eax, ss",
        "mov word ptr [rsp + 0xBA], ax",
        "mov dword ptr [rsp + 0xBC], 0",
        "movdqu [rsp + 0xC0], xmm0",
        "movdqu [rsp + 0xD0], xmm1",
        "movdqu [rsp + 0xE0], xmm2",
        "movdqu [rsp + 0xF0], xmm3",
        "movdqu [rsp + 0x100], xmm4",
        "movdqu [rsp + 0x110], xmm5",
        "movdqu [rsp + 0x120], xmm6",
        "movdqu [rsp + 0x130], xmm7",
        "movdqu [rsp + 0x140], xmm8",
        "movdqu [rsp + 0x150], xmm9",
        "movdqu [rsp + 0x160], xmm10",
        "movdqu [rsp + 0x170], xmm11",
        "movdqu [rsp + 0x180], xmm12",
        "movdqu [rsp + 0x190], xmm13",
        "movdqu [rsp + 0x1A0], xmm14",
        "movdqu [rsp + 0x1B0], xmm15",
        "lea rdx, [rsp + 0x20]",
        "cld",
        "call {inner}",
        "add rsp, 0x1D8",
        "ret",
        inner = sym hle_rtl_capture_context_inner,
    );
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "win64" fn hle_rtl_capture_context(context_record: *mut u8) {
    let zeroed = CapturedRegisters {
        gpr: [0; 16],
        rip: 0,
        eflags: 0x0202,
        mxcsr: 0x1F80,
        seg_cs: 0x0033,
        seg_ds: 0x002B,
        seg_es: 0x002B,
        seg_fs: 0x0053,
        seg_gs: 0x002B,
        seg_ss: 0x002B,
        _pad: 0,
        xmm: [0; 16],
    };
    hle_rtl_capture_context_inner(context_record, &raw const zeroed);
}

fn invoke_unwind_language_handler(
    mem: &LinuxExecMem,
    inv: &mut UnwindHandlerInvocation<'_>,
) -> ExceptionDisposition {
    let handler_addr = inv.dispatcher.language_handler;
    if handler_addr == 0 || !mem.is_executable(handler_addr) {
        return ExceptionDisposition::ExceptionContinueSearch;
    }

    let mut exc_raw = inv.exception_record.to_bytes();
    let mut dc_raw = inv.dispatcher.to_bytes();
    let mut tmp_ctx_raw = [0u8; WIN64_CONTEXT_SIZE];
    let ctx_ptr = if inv.context_addr != 0 {
        inv.context_addr as usize as *mut u8
    } else {
        CaptureContextSnapshot::from_unwind_context(*inv.context)
            .populate_context_bytes(&mut tmp_ctx_raw);
        tmp_ctx_raw.as_mut_ptr()
    };

    // SAFETY: `handler_addr` was verified executable via `/proc/self/maps`; `exc_raw`,
    // `dc_raw`, and `ctx_ptr` point to valid 152/80/1232-byte Win64 ABI structs.
    let raw_disp = unsafe {
        let handler_fn: unsafe extern "win64" fn(*mut u8, u64, *mut u8, *mut u8) -> i32 =
            std::mem::transmute(handler_addr as usize);
        handler_fn(
            exc_raw.as_mut_ptr(),
            inv.establisher_frame,
            ctx_ptr,
            dc_raw.as_mut_ptr(),
        )
    };

    *inv.exception_record = Win64ExceptionRecord::from_bytes(&exc_raw);
    let prev_fn_entry = inv.dispatcher.function_entry;
    let mut updated_dc = Win64DispatcherContext::from_bytes(&dc_raw);
    if updated_dc.function_entry_addr == inv.dispatcher.function_entry_addr
        && updated_dc.control_pc == inv.dispatcher.control_pc
        && updated_dc.image_base == inv.dispatcher.image_base
    {
        updated_dc.function_entry = prev_fn_entry;
    }
    *inv.dispatcher = updated_dc;

    if inv.context_addr == 0 || mem.read_bytes(inv.context_addr, &mut tmp_ctx_raw) {
        *inv.context = context_bytes_to_unwind(&tmp_ctx_raw);
    }

    match raw_disp {
        0 => ExceptionDisposition::ExceptionContinueExecution,
        1 => ExceptionDisposition::ExceptionContinueSearch,
        2 => ExceptionDisposition::ExceptionNestedException,
        3 => ExceptionDisposition::ExceptionCollidedUnwind,
        _ => ExceptionDisposition::ExceptionContinueExecution,
    }
}

unsafe extern "win64" fn hle_rtl_unwind_inner(
    target_frame: u64,
    target_ip: u64,
    exception_record: *mut u8,
    return_value: u64,
    regs: *const CapturedRegisters,
) {
    if regs.is_null() {
        return;
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("ntdll.dll", "RtlUnwind", HleCallDisposition::Handled);
    }
    let Some(disp) = active_seh_dispatcher() else {
        return;
    };
    let mem = LinuxExecMem::new();
    let snap = (*regs).to_snapshot();
    let _ = disp.rtl_unwind(
        &mem,
        target_frame,
        target_ip,
        exception_record as usize as u64,
        return_value,
        &snap,
        |inv| invoke_unwind_language_handler(&mem, inv),
    );
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "win64" fn hle_rtl_unwind(
    _target_frame: u64,
    _target_ip: u64,
    _exception_record: *mut u8,
    _return_value: u64,
) {
    core::arch::naked_asm!(
        "pushfq",
        "sub rsp, 0x1E0",
        "mov [rsp + 0x30], rax",
        "mov [rsp + 0x38], rcx",
        "mov [rsp + 0x40], rdx",
        "mov [rsp + 0x48], rbx",
        "lea rax, [rsp + 0x1F0]",
        "mov [rsp + 0x50], rax",
        "mov [rsp + 0x58], rbp",
        "mov [rsp + 0x60], rsi",
        "mov [rsp + 0x68], rdi",
        "mov [rsp + 0x70], r8",
        "mov [rsp + 0x78], r9",
        "mov [rsp + 0x80], r10",
        "mov [rsp + 0x88], r11",
        "mov [rsp + 0x90], r12",
        "mov [rsp + 0x98], r13",
        "mov [rsp + 0xA0], r14",
        "mov [rsp + 0xA8], r15",
        "mov rax, [rsp + 0x1E8]",
        "mov [rsp + 0xB0], rax",
        "mov eax, dword ptr [rsp + 0x1E0]",
        "mov dword ptr [rsp + 0xB8], eax",
        "stmxcsr dword ptr [rsp + 0xBC]",
        "mov eax, cs",
        "mov word ptr [rsp + 0xC0], ax",
        "mov eax, ds",
        "mov word ptr [rsp + 0xC2], ax",
        "mov eax, es",
        "mov word ptr [rsp + 0xC4], ax",
        "mov eax, fs",
        "mov word ptr [rsp + 0xC6], ax",
        "mov eax, gs",
        "mov word ptr [rsp + 0xC8], ax",
        "mov eax, ss",
        "mov word ptr [rsp + 0xCA], ax",
        "mov dword ptr [rsp + 0xCC], 0",
        "movdqu [rsp + 0xD0], xmm0",
        "movdqu [rsp + 0xE0], xmm1",
        "movdqu [rsp + 0xF0], xmm2",
        "movdqu [rsp + 0x100], xmm3",
        "movdqu [rsp + 0x110], xmm4",
        "movdqu [rsp + 0x120], xmm5",
        "movdqu [rsp + 0x130], xmm6",
        "movdqu [rsp + 0x140], xmm7",
        "movdqu [rsp + 0x150], xmm8",
        "movdqu [rsp + 0x160], xmm9",
        "movdqu [rsp + 0x170], xmm10",
        "movdqu [rsp + 0x180], xmm11",
        "movdqu [rsp + 0x190], xmm12",
        "movdqu [rsp + 0x1A0], xmm13",
        "movdqu [rsp + 0x1B0], xmm14",
        "movdqu [rsp + 0x1C0], xmm15",
        "lea rax, [rsp + 0x30]",
        "mov [rsp + 0x20], rax",
        "cld",
        "call {inner}",
        "add rsp, 0x1E8",
        "ret",
        inner = sym hle_rtl_unwind_inner,
    );
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "win64" fn hle_rtl_unwind(
    target_frame: u64,
    target_ip: u64,
    exception_record: *mut u8,
    return_value: u64,
) {
    let zeroed = CapturedRegisters {
        gpr: [0; 16],
        rip: 0,
        eflags: 0x0202,
        mxcsr: 0x1F80,
        seg_cs: 0x0033,
        seg_ds: 0x002B,
        seg_es: 0x002B,
        seg_fs: 0x0053,
        seg_gs: 0x002B,
        seg_ss: 0x002B,
        _pad: 0,
        xmm: [0; 16],
    };
    hle_rtl_unwind_inner(
        target_frame,
        target_ip,
        exception_record,
        return_value,
        &raw const zeroed,
    );
}

unsafe extern "win64" fn hle_rtl_unwind_ex(
    target_frame: u64,
    target_ip: u64,
    exception_record: *mut u8,
    return_value: u64,
    context_record: *mut u8,
    history_table: *mut u8,
) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("ntdll.dll", "RtlUnwindEx", HleCallDisposition::Handled);
    }
    let Some(disp) = active_seh_dispatcher() else {
        return;
    };
    let mem = LinuxExecMem::new();
    let _ = disp.rtl_unwind_ex(
        &mem,
        target_frame,
        target_ip,
        exception_record as usize as u64,
        return_value,
        context_record as usize as u64,
        history_table as usize as u64,
        |inv| invoke_unwind_language_handler(&mem, inv),
    );
}

unsafe extern "win64" fn hle_c_specific_handler(
    exception_record: *mut u8,
    establisher_frame: u64,
    context_record: *mut u8,
    dispatcher_context: *mut u8,
) -> i32 {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "ntdll.dll",
            "__C_specific_handler",
            HleCallDisposition::Handled,
        );
    }
    let continue_search = ExceptionDisposition::ExceptionContinueSearch as i32;
    let mem = LinuxExecMem::new();

    let exc_addr = exception_record as usize as u64;
    let ctx_addr = context_record as usize as u64;
    let dc_addr = dispatcher_context as usize as u64;

    let Some(exc_rec) = Win64ExceptionRecord::read_from_guest(&mem, exc_addr) else {
        return continue_search;
    };
    if dc_addr == 0 || !mem.can_write(dc_addr, WIN64_DISPATCHER_CONTEXT_SIZE) {
        return continue_search;
    }
    let mut dc_raw = [0u8; WIN64_DISPATCHER_CONTEXT_SIZE];
    if !mem.read_bytes(dc_addr, &mut dc_raw) {
        return continue_search;
    }
    if ctx_addr == 0 || !mem.can_write(ctx_addr, WIN64_CONTEXT_SIZE) {
        return continue_search;
    }

    let mut dc = Win64DispatcherContext::from_bytes(&dc_raw);
    #[repr(C)]
    struct LocalExceptionPointers {
        exception_record: u64,
        context_record: u64,
    }

    let disp_opt = active_seh_dispatcher();
    let on_filter = |filter_va: u64, frame: u64, _idx: u32, _entry| -> ScopeFilterOutcome {
        if !mem.is_executable(filter_va) {
            return ScopeFilterOutcome::ContinueSearch;
        }
        let mut ptrs = LocalExceptionPointers {
            exception_record: exc_addr,
            context_record: ctx_addr,
        };
        let filter_fn: unsafe extern "win64" fn(*mut LocalExceptionPointers, u64) -> i32 =
            std::mem::transmute(filter_va as usize);
        ScopeFilterOutcome::from_filter_code(filter_fn(&raw mut ptrs, frame))
    };
    let on_termination =
        |term_va: u64, abnormal: bool, frame: u64, _idx: u32, _entry| -> ScopeTerminationOutcome {
            if mem.is_executable(term_va) {
                let term_fn: unsafe extern "win64" fn(u8, u64) =
                    std::mem::transmute(term_va as usize);
                term_fn(u8::from(abnormal), frame);
            }
            ScopeTerminationOutcome::Completed
        };

    let outcome = if let Some(ref disp) = disp_opt {
        disp.c_specific_handler_dispatch(
            &mem,
            &exc_rec,
            establisher_frame,
            &mut dc,
            on_filter,
            on_termination,
        )
    } else {
        c_specific_handler_dispatch(
            &mem,
            &exc_rec,
            establisher_frame,
            &mut dc,
            on_filter,
            on_termination,
        )
    };

    let _ = mem.write_bytes(dc_addr + 0x48, &dc.scope_index.to_le_bytes());

    match outcome {
        CSpecificHandlerOutcome::Disposition(d) => d as i32,
        CSpecificHandlerOutcome::ExecuteHandler { jump_target_va, .. } => {
            let Some(disp) = disp_opt else {
                return continue_search;
            };
            let report = disp.rtl_unwind_ex(
                &mem,
                establisher_frame,
                jump_target_va,
                exc_addr,
                u64::from(exc_rec.exception_code),
                ctx_addr,
                dc.history_table,
                |inv| invoke_unwind_language_handler(&mem, inv),
            );
            if report.target_reached {
                ExceptionDisposition::ExceptionContinueExecution as i32
            } else {
                continue_search
            }
        }
    }
}

unsafe extern "win64" fn hle_rtl_add_function_table(
    function_table: *mut RuntimeFunctionEntry,
    entry_count: u32,
    base_address: u64,
) -> u8 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "ntdll.dll",
        "RtlAddFunctionTable",
        HleCallDisposition::Handled,
    );
    let mem = LinuxExecMem::new();
    u8::from(env.seh_dispatch.rtl_add_function_table(
        &mem,
        function_table as usize as u64,
        entry_count,
        base_address,
    ))
}

unsafe extern "win64" fn hle_rtl_delete_function_table(
    function_table: *mut RuntimeFunctionEntry,
) -> u8 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "ntdll.dll",
        "RtlDeleteFunctionTable",
        HleCallDisposition::Handled,
    );
    u8::from(
        env.seh_dispatch
            .rtl_delete_function_table(function_table as usize as u64),
    )
}

unsafe extern "win64" fn hle_rtl_lookup_function_entry(
    control_pc: u64,
    image_base: *mut u64,
    _history_table: *mut c_void,
) -> *const RuntimeFunctionEntry {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null();
    };
    env.recorder.record_hle_call(
        "ntdll.dll",
        "RtlLookupFunctionEntry",
        HleCallDisposition::Handled,
    );
    let mem = LinuxExecMem::new();
    env.seh_dispatch
        .rtl_lookup_function_entry(&mem, control_pc, image_base as usize as u64)
}

unsafe extern "win64" fn hle_rtl_virtual_unwind(
    handler_type: u32,
    image_base: u64,
    control_pc: u64,
    function_entry: *const RuntimeFunctionEntry,
    context_record: *mut u8,
    handler_data: *mut u64,
    establisher_frame: *mut u64,
    _context_pointers: *mut c_void,
) -> u64 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder
        .record_hle_call("ntdll.dll", "RtlVirtualUnwind", HleCallDisposition::Handled);
    let mem = LinuxExecMem::new();
    env.seh_dispatch.rtl_virtual_unwind(
        &mem,
        handler_type,
        image_base,
        control_pc,
        function_entry as usize as u64,
        context_record as usize as u64,
        handler_data as usize as u64,
        establisher_frame as usize as u64,
    )
}

unsafe extern "win64" fn hle_add_vectored_exception_handler(
    first: u32,
    handler: *const c_void,
) -> *mut c_void {
    let h = register_guest_veh(first, handler as usize);
    if h != 0 {
        if let Some(env) = LinuxExecEnv::get_env() {
            env.guest_veh_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(h);
        }
    }
    h as *mut c_void
}

unsafe extern "win64" fn hle_remove_vectored_exception_handler(handle: *mut c_void) -> u32 {
    let h = handle as usize;
    if let Some(env) = LinuxExecEnv::get_env() {
        env.guest_veh_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|&x| x != h);
    }
    unregister_guest_veh(h)
}

unsafe extern "win64" fn hle_set_unhandled_exception_filter(
    filter: *const c_void,
) -> *const c_void {
    register_guest_unhandled_filter(filter as usize) as *const c_void
}

unsafe extern "win64" fn hle_raise_exception(
    code: u32,
    _flags: u32,
    _num_args: u32,
    _args: *const usize,
) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        LinuxExecEnv::record_exit_and_clean_env(env, code, "RaiseException");
    }
    exit_current_guest_thread(code)
}

unsafe extern "win64" fn hle_bcrypt_gen_random(
    _h_algorithm: *mut c_void,
    pb_buffer: *mut u8,
    cb_buffer: u32,
    _dw_flags: u32,
) -> i32 {
    if pb_buffer.is_null() {
        return 0xC000_000Du32 as i32;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0xC000_0001u32 as i32;
    };
    let slice = std::slice::from_raw_parts_mut(pb_buffer, cb_buffer as usize);
    match al_hle::bcrypt_gen_random(slice, &env.recorder) {
        Ok(status) => status as i32,
        Err(_) => 0xC000_000Du32 as i32,
    }
}

unsafe extern "win64" fn hle_process_prng(pb_data: *mut u8, cb_data: usize) -> i32 {
    if pb_data.is_null() {
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let slice = std::slice::from_raw_parts_mut(pb_data, cb_data);
    i32::from(al_hle::bcrypt_gen_random(slice, &env.recorder).is_ok())
}

// ---- USER32 / GDI32 Window & Input Bridge (`wsi_presenter` + `WindowRuntime`) ----

fn post_virtual_mouse_message(
    windows: &WindowRuntime,
    geometry: &al_hle::win64_os_ext::godot_batch3::GodotBatch3State,
    hwnd: u64,
    message: u32,
    wparam: u32,
    (x, y): (i32, i32),
) {
    // Wheel messages carry screen coordinates. Use the same origin as ScreenToClient.
    let (x, y) = match message {
        WM_MOUSEWHEEL | WM_MOUSEHWHEEL => geometry
            .window_rect_for(hwnd)
            .map_or((x, y), |[left, top, ..]| {
                (x.saturating_add(left), y.saturating_add(top))
            }),
        _ => (x, y),
    };
    let lparam = u64::from(x as u16) | (u64::from(y as u16) << 16);
    let _ = windows.post_message(hwnd, message, u64::from(wparam), lparam);
}

fn pump_virtual_hwnd_events(env: &LinuxExecEnv) {
    env.d3d12_com.poll_swapchain_events();
    let hwnds: Vec<u64> = env
        .tracked_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    for hwnd in hwnds {
        for ev in drain_linux_virtual_hwnd_events(hwnd) {
            match ev {
                VirtualWindowEvent::CloseRequested => {
                    let _ = env.windows.post_message(hwnd, WM_CLOSE, 0, 0);
                }
                VirtualWindowEvent::Resized { width, height } => {
                    let _ = env
                        .windows
                        .resize_window(hwnd, width, height, &env.recorder);
                }
                VirtualWindowEvent::Mouse {
                    message,
                    wparam,
                    x,
                    y,
                } => {
                    post_virtual_mouse_message(
                        &env.windows,
                        &al_hle::win64_os_ext::default_os_ext().godot_batch3,
                        hwnd,
                        message,
                        wparam,
                        (x, y),
                    );
                }
                VirtualWindowEvent::Key {
                    vkey,
                    scan_code,
                    down,
                } => {
                    let msg_id = if down { WM_KEYDOWN } else { WM_KEYUP };
                    let lparam = 1u64
                        | (u64::from(scan_code) << 16)
                        | if down { 0 } else { (1u64 << 30) | (1u64 << 31) };
                    let _ = env
                        .windows
                        .post_message(hwnd, msg_id, u64::from(vkey), lparam);
                }
            }
        }
    }
}

unsafe fn register_class_common(env: &LinuxExecEnv, class_name: String, wndproc: usize) -> u16 {
    let key = class_name.to_ascii_lowercase();
    let atom = env.next_class_atom.fetch_add(1, Ordering::Relaxed) as u16;
    env.window_classes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key, (atom, wndproc));
    env.atom_to_wndproc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(atom, wndproc);
    atom
}

unsafe extern "win64" fn hle_register_class_ex_w(lpwcx: *const u8) -> u16 {
    if lpwcx.is_null() {
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let wndproc = ptr::read_unaligned(lpwcx.add(0x08).cast::<usize>());
    let cls_ptr = ptr::read_unaligned(lpwcx.add(0x40).cast::<*const u16>());
    let Some(name) = read_wstr(cls_ptr) else {
        return 0;
    };
    env.recorder.record_hle_call(
        "user32.dll",
        "RegisterClassExW",
        HleCallDisposition::Handled,
    );
    register_class_common(&env, name, wndproc)
}

unsafe extern "win64" fn hle_register_class_ex_a(lpwcx: *const u8) -> u16 {
    if lpwcx.is_null() {
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let wndproc = ptr::read_unaligned(lpwcx.add(0x08).cast::<usize>());
    let cls_ptr = ptr::read_unaligned(lpwcx.add(0x40).cast::<*const u8>());
    let Some(name) = read_cstr(cls_ptr) else {
        return 0;
    };
    env.recorder.record_hle_call(
        "user32.dll",
        "RegisterClassExA",
        HleCallDisposition::Handled,
    );
    register_class_common(&env, name, wndproc)
}

unsafe extern "win64" fn hle_unregister_class_w(_name: *const u16, _h_inst: *mut c_void) -> i32 {
    1
}

unsafe extern "win64" fn hle_unregister_class_a(_name: *const u8, _h_inst: *mut c_void) -> i32 {
    1
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_window_common(
    env: &LinuxExecEnv,
    is_wide: bool,
    ex_style: u32,
    class_key_or_atom: Result<String, u16>,
    title: String,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    h_parent: *mut c_void,
    h_menu: *mut c_void,
    h_instance: *mut c_void,
    lp_param: *mut c_void,
    raw_name_ptr: u64,
    raw_class_ptr: u64,
) -> *mut c_void {
    let (class_name, wndproc) = match class_key_or_atom {
        Ok(name) => {
            let wp = env
                .window_classes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&name.to_ascii_lowercase())
                .map_or(0, |&(_, p)| p);
            (name, wp)
        }
        Err(atom) => {
            let wp = env
                .atom_to_wndproc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&atom)
                .copied()
                .unwrap_or(0);
            (format!("atom#{atom}"), wp)
        }
    };
    let desc = CreateWindowDesc {
        ex_style,
        class_name,
        title: title.clone(),
        style,
        x,
        y,
        width,
        height,
    };
    let Ok(hwnd) = env.windows.create_window_ex(is_wide, desc, &env.recorder) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let state = env.windows.window_state(hwnd);
    let eff_x = state.as_ref().map_or(0, |s| s.x);
    let eff_y = state.as_ref().map_or(0, |s| s.y);
    let eff_w = state.as_ref().map_or(1280, |s| s.width);
    let eff_h = state.as_ref().map_or(720, |s| s.height);
    let eff_visible = state
        .as_ref()
        .map_or((style & 0x1000_0000) != 0, |s| s.visible);
    env.hwnd_procs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(hwnd, wndproc);
    env.tracked_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(hwnd);
    register_linux_virtual_hwnd(hwnd, &title, eff_w, eff_h, env.live_gpu);
    al_hle::win64_os_ext::default_os_ext()
        .engine_ui
        .note_window_created(hwnd);
    al_hle::win64_os_ext::default_os_ext()
        .godot_user32_final_n_z
        .note_window_created(
            hwnd,
            eff_x,
            eff_y,
            eff_w as i32,
            eff_h as i32,
            eff_visible,
            h_parent as usize as u64,
        );
    if !h_parent.is_null() {
        al_hle::win64_os_ext::default_os_ext()
            .godot_user32_batch6
            .note_window_parent(hwnd, h_parent as usize as u64);
    }
    al_hle::win64_os_ext::default_os_ext()
        .godot_user32_final_a_m
        .note_window_created(
            hwnd,
            h_parent as usize as u64,
            h_menu as usize as u64,
            style,
        );

    if wndproc != 0 {
        let mut cs = Win64CreateStruct {
            lp_create_params: lp_param as usize as u64,
            h_instance: h_instance as usize as u64,
            h_menu: h_menu as usize as u64,
            hwnd_parent: h_parent as usize as u64,
            cy: eff_h as i32,
            cx: eff_w as i32,
            y,
            x,
            style: style as i32,
            _pad0: 0,
            lpsz_name: raw_name_ptr,
            lpsz_class: raw_class_ptr,
            dw_ex_style: ex_style,
            _pad1: 0,
        };
        let proc_fn: unsafe extern "win64" fn(u64, u32, u64, i64) -> isize =
            std::mem::transmute(wndproc);
        let _ = proc_fn(hwnd, WM_NCCREATE, 0, (&raw mut cs) as usize as i64);
        let _ = proc_fn(hwnd, WM_CREATE, 0, (&raw mut cs) as usize as i64);
        // Drain synthetic `WM_CREATE` (`lParam == 0`) so guest loops never see a duplicate
        // `WM_CREATE` with a null `CREATESTRUCT*` after synchronous delivery above.
        let _ = env
            .windows
            .peek_message_a(hwnd, WM_CREATE, WM_CREATE, PM_REMOVE, &env.recorder);
    }
    if (style & 0x1000_0000) != 0 {
        // WS_VISIBLE
        env.dirty_paint_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd);
    }
    set_last_error(0);
    hwnd as usize as *mut c_void
}

unsafe extern "win64" fn hle_create_window_ex_w(
    ex_style: u32,
    class_name: *const u16,
    window_name: *const u16,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    h_parent: *mut c_void,
    h_menu: *mut c_void,
    h_instance: *mut c_void,
    lp_param: *mut c_void,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let cls = if (class_name as usize) <= 0xFFFF {
        Err(class_name as usize as u16)
    } else {
        Ok(read_wstr(class_name).unwrap_or_default())
    };
    let title = read_wstr(window_name).unwrap_or_else(|| "AnotherLayer".to_owned());
    create_window_common(
        &env,
        true,
        ex_style,
        cls,
        title,
        style,
        x,
        y,
        width,
        height,
        h_parent,
        h_menu,
        h_instance,
        lp_param,
        window_name as usize as u64,
        class_name as usize as u64,
    )
}

unsafe extern "win64" fn hle_create_window_ex_a(
    ex_style: u32,
    class_name: *const u8,
    window_name: *const u8,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    h_parent: *mut c_void,
    h_menu: *mut c_void,
    h_instance: *mut c_void,
    lp_param: *mut c_void,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let cls = if (class_name as usize) <= 0xFFFF {
        Err(class_name as usize as u16)
    } else {
        Ok(read_cstr(class_name).unwrap_or_default())
    };
    let title = read_cstr(window_name).unwrap_or_else(|| "AnotherLayer".to_owned());
    create_window_common(
        &env,
        false,
        ex_style,
        cls,
        title,
        style,
        x,
        y,
        width,
        height,
        h_parent,
        h_menu,
        h_instance,
        lp_param,
        window_name as usize as u64,
        class_name as usize as u64,
    )
}

unsafe extern "win64" fn hle_destroy_window(hwnd: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = hwnd as usize as u64;
    let wndproc = env
        .hwnd_procs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h)
        .unwrap_or(0);
    if wndproc != 0 {
        let proc_fn: unsafe extern "win64" fn(u64, u32, u64, i64) -> isize =
            std::mem::transmute(wndproc);
        let _ = proc_fn(h, WM_DESTROY, 0, 0);
    }
    env.window_long_ptrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|&(win_h, _), _| win_h != h);
    env.dirty_paint_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h);
    env.tracked_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|&x| x != h);
    unregister_linux_virtual_hwnd(h);
    al_hle::win64_os_ext::default_os_ext()
        .engine_ui
        .note_window_destroyed(h);
    al_hle::win64_os_ext::default_os_ext()
        .godot_batch3
        .note_window_destroyed(h);
    al_hle::win64_os_ext::default_os_ext()
        .godot_user32_batch6
        .note_window_destroyed(h);
    al_hle::win64_os_ext::default_os_ext()
        .godot_user32_final_a_m
        .note_window_destroyed(h);
    al_hle::win64_os_ext::default_os_ext()
        .godot_user32_final_n_z
        .note_window_destroyed(h);
    i32::from(env.windows.destroy_window(h, &env.recorder))
}

unsafe extern "win64" fn hle_is_window(hwnd: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(
        env.windows
            .window_state(hwnd as usize as u64)
            .is_some_and(|w| !w.destroyed),
    )
}

unsafe extern "win64" fn hle_show_window(hwnd: *mut c_void, cmd_show: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = hwnd as usize as u64;
    let prev_visible = env.windows.show_window(h, cmd_show, &env.recorder);
    if env.windows.window_state(h).is_some() {
        al_hle::win64_os_ext::default_os_ext()
            .godot_user32_final_n_z
            .note_window_visibility(h, cmd_show != 0);
        if cmd_show == SW_MINIMIZE || cmd_show == SW_SHOWMINIMIZED {
            update_linux_virtual_hwnd_extent(h, 0, 0);
            env.dirty_paint_hwnds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&h);
        } else {
            if cmd_show == SW_RESTORE {
                if let Some(st) = env.windows.window_state(h) {
                    if st.width > 0 && st.height > 0 {
                        update_linux_virtual_hwnd_extent(h, st.width, st.height);
                    }
                }
            }
            if cmd_show != 0 {
                // SW_HIDE == 0; any show command makes the client update region dirty for WM_PAINT.
                env.dirty_paint_hwnds
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(h);
            } else {
                env.dirty_paint_hwnds
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&h);
            }
        }
    }
    i32::from(prev_visible)
}

unsafe extern "win64" fn hle_update_window(_hwnd: *mut c_void) -> i32 {
    1
}

unsafe extern "win64" fn hle_set_window_text_w(hwnd: *mut c_void, text: *const u16) -> i32 {
    if let Some(title) = read_wstr(text) {
        let h = hwnd as usize as u64;
        update_linux_virtual_hwnd_title(h, &title);
        al_hle::win64_os_ext::default_os_ext()
            .godot_user32_batch6
            .note_window_text(h, &title);
    }
    1
}

unsafe extern "win64" fn hle_set_window_text_a(hwnd: *mut c_void, text: *const u8) -> i32 {
    if let Some(title) = read_cstr(text) {
        let h = hwnd as usize as u64;
        update_linux_virtual_hwnd_title(h, &title);
        al_hle::win64_os_ext::default_os_ext()
            .godot_user32_batch6
            .note_window_text(h, &title);
    }
    1
}

unsafe extern "win64" fn hle_peek_message_w(
    lp_msg: *mut Win64Msg,
    hwnd: *mut c_void,
    msg_filter_min: u32,
    msg_filter_max: u32,
    remove_msg: u32,
) -> i32 {
    if lp_msg.is_null() {
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    pump_virtual_hwnd_events(&env);

    if let Some(msg) = env.windows.peek_message_a(
        hwnd as usize as u64,
        msg_filter_min,
        msg_filter_max,
        remove_msg,
        &env.recorder,
    ) {
        al_hle::win64_os_ext::default_os_ext()
            .godot_user32_batch6
            .note_message_time(Some(msg.time_ms as i32));
        *lp_msg = Win64Msg {
            hwnd: msg.hwnd,
            message: msg.message,
            _pad0: 0,
            w_param: msg.wparam,
            l_param: msg.lparam as i64,
            time: msg.time_ms,
            pt_x: 0,
            pt_y: 0,
            _pad1: 0,
        };
        return 1;
    }

    if hwnd.is_null() {
        if let Some(tmsg) = al_hle::win64_os_ext::default_os_ext()
            .godot_user32_final_n_z
            .pop_thread_message(
                GuestTeb::current_thread_id(),
                msg_filter_min,
                msg_filter_max,
                (remove_msg & PM_REMOVE) != 0,
            )
        {
            al_hle::win64_os_ext::default_os_ext()
                .godot_user32_batch6
                .note_message_time(Some(tmsg.time_ms as i32));
            *lp_msg = Win64Msg {
                hwnd: 0,
                message: tmsg.message,
                _pad0: 0,
                w_param: tmsg.w_param as u64,
                l_param: tmsg.l_param as i64,
                time: tmsg.time_ms,
                pt_x: 0,
                pt_y: 0,
                _pad1: 0,
            };
            return 1;
        }
    }

    let quit_code = POSTED_QUIT.with(Cell::get);
    if let Some(code) = quit_code {
        let range_max = if msg_filter_max == 0 {
            u32::MAX
        } else {
            msg_filter_max
        };
        let in_range = (msg_filter_min == 0 && msg_filter_max == 0)
            || (WM_QUIT >= msg_filter_min && WM_QUIT <= range_max);
        if in_range {
            if (remove_msg & PM_REMOVE) != 0 {
                POSTED_QUIT.with(|c| c.set(None));
            }
            *lp_msg = Win64Msg {
                hwnd: 0,
                message: WM_QUIT,
                _pad0: 0,
                w_param: code,
                l_param: 0,
                time: 0,
                pt_x: 0,
                pt_y: 0,
                _pad1: 0,
            };
            return 1;
        }
    }
    let range_max = if msg_filter_max == 0 {
        u32::MAX
    } else {
        msg_filter_max
    };
    let paint_in_range = (msg_filter_min == 0 && msg_filter_max == 0)
        || (WM_PAINT >= msg_filter_min && WM_PAINT <= range_max);
    if paint_in_range && !env.guest_exited.load(Ordering::Acquire) {
        let req_hwnd = hwnd as usize as u64;
        let dirty_hwnd = env
            .dirty_paint_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .copied()
            .find(|&h| req_hwnd == 0 || req_hwnd == h);
        if let Some(target_hwnd) = dirty_hwnd {
            *lp_msg = Win64Msg {
                hwnd: target_hwnd,
                message: WM_PAINT,
                _pad0: 0,
                w_param: 0,
                l_param: 0,
                time: 0,
                pt_x: 0,
                pt_y: 0,
                _pad1: 0,
            };
            return 1;
        }
    }
    0
}

unsafe extern "win64" fn hle_peek_message_a(
    lp_msg: *mut Win64Msg,
    hwnd: *mut c_void,
    msg_filter_min: u32,
    msg_filter_max: u32,
    remove_msg: u32,
) -> i32 {
    hle_peek_message_w(lp_msg, hwnd, msg_filter_min, msg_filter_max, remove_msg)
}

unsafe extern "win64" fn hle_get_message_w(
    lp_msg: *mut Win64Msg,
    hwnd: *mut c_void,
    msg_filter_min: u32,
    msg_filter_max: u32,
) -> i32 {
    loop {
        if hle_peek_message_w(lp_msg, hwnd, msg_filter_min, msg_filter_max, PM_REMOVE) != 0 {
            return i32::from((*lp_msg).message != WM_QUIT);
        }
        if LinuxExecEnv::get_env().is_some_and(|e| e.guest_exited.load(Ordering::Acquire)) {
            return 0;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

unsafe extern "win64" fn hle_get_message_a(
    lp_msg: *mut Win64Msg,
    hwnd: *mut c_void,
    msg_filter_min: u32,
    msg_filter_max: u32,
) -> i32 {
    hle_get_message_w(lp_msg, hwnd, msg_filter_min, msg_filter_max)
}

unsafe extern "win64" fn hle_translate_message(_lp_msg: *const Win64Msg) -> i32 {
    0
}

unsafe extern "win64" fn hle_def_window_proc_w(
    hwnd: *mut c_void,
    msg: u32,
    _wparam: u64,
    _lparam: i64,
) -> isize {
    if msg == WM_CLOSE {
        let _ = hle_destroy_window(hwnd);
        return 0;
    }
    if msg == WM_PAINT {
        if let Some(env) = LinuxExecEnv::get_env() {
            env.dirty_paint_hwnds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&(hwnd as usize as u64));
        }
    }
    0
}

unsafe extern "win64" fn hle_def_window_proc_a(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
) -> isize {
    hle_def_window_proc_w(hwnd, msg, wparam, lparam)
}

unsafe extern "win64" fn hle_dispatch_message_w(lp_msg: *const Win64Msg) -> isize {
    if lp_msg.is_null() {
        return 0;
    }
    let msg = ptr::read_unaligned(lp_msg);
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "user32.dll",
        "DispatchMessageW",
        HleCallDisposition::Handled,
    );
    let wndproc = env
        .hwnd_procs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&msg.hwnd)
        .copied()
        .unwrap_or(0);
    if wndproc != 0 {
        let proc_fn: unsafe extern "win64" fn(u64, u32, u64, i64) -> isize =
            std::mem::transmute(wndproc);
        proc_fn(msg.hwnd, msg.message, msg.w_param, msg.l_param)
    } else {
        hle_def_window_proc_w(
            msg.hwnd as usize as *mut c_void,
            msg.message,
            msg.w_param,
            msg.l_param,
        )
    }
}

unsafe extern "win64" fn hle_dispatch_message_a(lp_msg: *const Win64Msg) -> isize {
    hle_dispatch_message_w(lp_msg)
}

unsafe extern "win64" fn hle_post_quit_message(exit_code: i32) {
    POSTED_QUIT.with(|c| c.set(Some(exit_code as u64)));
}

unsafe extern "win64" fn hle_post_message_w(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(
        env.windows
            .post_message(hwnd as usize as u64, msg, wparam, lparam as u64),
    )
}

unsafe extern "win64" fn hle_send_message_w(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
) -> isize {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = hwnd as usize as u64;
    let wndproc = env
        .hwnd_procs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .copied()
        .unwrap_or(0);
    if wndproc != 0 {
        let proc_fn: unsafe extern "win64" fn(u64, u32, u64, i64) -> isize =
            std::mem::transmute(wndproc);
        proc_fn(h, msg, wparam, lparam)
    } else {
        hle_def_window_proc_w(hwnd, msg, wparam, lparam)
    }
}

unsafe extern "win64" fn hle_get_client_rect(hwnd: *mut c_void, rect: *mut [i32; 4]) -> i32 {
    if rect.is_null() {
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = hwnd as usize as u64;
    let win_state = env.windows.window_state(h);
    if win_state
        .as_ref()
        .is_some_and(|st| st.show_cmd == SW_MINIMIZE || st.show_cmd == SW_SHOWMINIMIZED)
    {
        *rect = [0, 0, 0, 0];
        return 1;
    }
    if let Some((w, h_px)) = al_rhi::query_external_hwnd_client_extent(h) {
        *rect = [0, 0, w as i32, h_px as i32];
        return 1;
    }
    if let Some(st) = win_state {
        *rect = [0, 0, st.width as i32, st.height as i32];
        return 1;
    }
    0
}

unsafe extern "win64" fn hle_get_window_rect(hwnd: *mut c_void, rect: *mut [i32; 4]) -> i32 {
    if hle_get_client_rect(hwnd, rect) == 0 {
        return 0;
    }
    if let Some(tracked) = al_hle::win64_os_ext::default_os_ext()
        .godot_batch3
        .window_rect_for(hwnd as usize as u64)
    {
        let client = *rect;
        *rect = [
            tracked[0],
            tracked[1],
            tracked[0].saturating_add(client[2]),
            tracked[1].saturating_add(client[3]),
        ];
    }
    1
}

unsafe extern "win64" fn hle_adjust_window_rect(
    rect: *mut [i32; 4],
    _style: u32,
    _menu: i32,
) -> i32 {
    if rect.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_adjust_window_rect_ex(
    rect: *mut [i32; 4],
    _style: u32,
    _menu: i32,
    _ex_style: u32,
) -> i32 {
    if rect.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_set_window_long_ptr_w(
    hwnd: *mut c_void,
    index: i32,
    new_val: isize,
) -> isize {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = hwnd as usize as u64;
    if env.windows.window_state(h).is_none() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    env.recorder.record_hle_call(
        "user32.dll",
        "SetWindowLongPtrW",
        HleCallDisposition::Handled,
    );
    let mut map = env
        .window_long_ptrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prev = map.insert((h, index), new_val).unwrap_or(0);
    set_last_error(0);
    prev
}

unsafe extern "win64" fn hle_get_window_long_ptr_w(hwnd: *mut c_void, index: i32) -> isize {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = hwnd as usize as u64;
    let Some(win_st) = env.windows.window_state(h) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    env.recorder.record_hle_call(
        "user32.dll",
        "GetWindowLongPtrW",
        HleCallDisposition::Handled,
    );
    let map = env
        .window_long_ptrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&v) = map.get(&(h, index)) {
        set_last_error(0);
        return v;
    }
    set_last_error(0);
    match index {
        -16 => win_st.style as isize,    // GWL_STYLE
        -20 => win_st.ex_style as isize, // GWL_EXSTYLE
        _ => 0,
    }
}

unsafe extern "win64" fn hle_set_window_pos(
    hwnd: *mut c_void,
    _after: *mut c_void,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    flags: u32,
) -> i32 {
    let h = hwnd as usize as u64;
    al_hle::win64_os_ext::default_os_ext()
        .godot_batch3
        .note_window_pos(h, x, y, cx, cy, flags);
    al_hle::win64_os_ext::default_os_ext()
        .godot_user32_final_n_z
        .note_window_pos(h, x, y, cx, cy, flags);
    if (flags & 0x0001) == 0 && cx > 0 && cy > 0 {
        update_linux_virtual_hwnd_extent(h, cx as u32, cy as u32);
        if let Some(env) = LinuxExecEnv::get_env() {
            let _ = env
                .windows
                .resize_window(h, cx as u32, cy as u32, &env.recorder);
        }
    }
    1
}

unsafe extern "win64" fn hle_move_window(
    hwnd: *mut c_void,
    _x: i32,
    _y: i32,
    w: i32,
    h: i32,
    _repaint: i32,
) -> i32 {
    hle_set_window_pos(hwnd, ptr::null_mut(), 0, 0, w, h, 0)
}

unsafe extern "win64" fn hle_get_async_key_state(vkey: i32) -> i16 {
    if let Some(env) = LinuxExecEnv::get_env() {
        pump_virtual_hwnd_events(&env);
    }
    u16::try_from(vkey).map_or(0, |vk| linux_virtual_hwnd_async_key_state(None, vk))
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getkeystate
unsafe extern "win64" fn hle_get_key_state(vkey: i32) -> i16 {
    if let Some(env) = LinuxExecEnv::get_env() {
        pump_virtual_hwnd_events(&env);
    }
    // The low bit is for toggle state, not the async recent-press bit.
    if u16::try_from(vkey).is_ok_and(|vk| linux_virtual_hwnd_key_down(None, vk)) {
        i16::MIN
    } else {
        0
    }
}

unsafe extern "win64" fn hle_get_cursor_pos(pt: *mut [i32; 2]) -> i32 {
    if !pt.is_null() {
        let (x, y) = linux_virtual_hwnd_cursor_pos();
        *pt = [x, y];
    }
    1
}

unsafe extern "win64" fn hle_screen_to_client(hwnd: *mut c_void, pt: *mut [i32; 2]) -> i32 {
    al_hle::win64_os_ext::godot_batch3::hle_screen_to_client(hwnd, pt)
}

unsafe extern "win64" fn hle_set_cursor(h_cur: *mut c_void) -> *mut c_void {
    al_hle::win64_os_ext::godot_batch3::hle_set_cursor(h_cur)
}

unsafe extern "win64" fn hle_load_cursor_w(inst: *mut c_void, name: *const u16) -> *mut c_void {
    al_hle::win64_os_ext::godot_batch3::hle_load_cursor_w(inst, name)
}

unsafe extern "win64" fn hle_load_icon_w(_inst: *mut c_void, _name: *const u16) -> *mut c_void {
    0x0001_0002usize as *mut c_void
}

unsafe extern "win64" fn hle_show_cursor(show: i32) -> i32 {
    al_hle::win64_os_ext::godot_batch3::hle_show_cursor(show)
}

unsafe extern "win64" fn hle_message_box_w(
    _hwnd: *mut c_void,
    text: *const u16,
    caption: *const u16,
    _u_type: u32,
) -> i32 {
    let title = read_wstr(caption).unwrap_or_default();
    let msg = read_wstr(text).unwrap_or_default();
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("user32.dll", "MessageBoxW", HleCallDisposition::Handled);
    }
    if !title.is_empty() || !msg.is_empty() {
        eprintln!("[AnotherLayer MessageBoxW] {title}: {msg}");
    }
    1 // IDOK
}

unsafe extern "win64" fn hle_message_box_a(
    _hwnd: *mut c_void,
    text: *const u8,
    caption: *const u8,
    _u_type: u32,
) -> i32 {
    let title = read_cstr(caption).unwrap_or_default();
    let msg = read_cstr(text).unwrap_or_default();
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("user32.dll", "MessageBoxA", HleCallDisposition::Handled);
    }
    if !title.is_empty() || !msg.is_empty() {
        eprintln!("[AnotherLayer MessageBoxA] {title}: {msg}");
    }
    1 // IDOK
}

unsafe extern "win64" fn hle_set_process_dpi_aware() -> i32 {
    al_hle::win64_os_ext::default_os_ext()
        .godot_user32_batch6
        .set_process_dpi_aware(true);
    1
}

unsafe extern "win64" fn hle_set_process_dpi_awareness_context(_ctx: isize) -> i32 {
    al_hle::win64_os_ext::default_os_ext()
        .godot_user32_batch6
        .set_process_dpi_aware(true);
    1
}

unsafe extern "win64" fn hle_get_dpi_for_window(_hwnd: *mut c_void) -> u32 {
    96
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WinDevModeW {
    dm_device_name: [u16; 32],
    dm_spec_version: u16,
    dm_driver_version: u16,
    dm_size: u16,
    dm_driver_extra: u16,
    dm_fields: u32,
    dm_position_and_orient: [u32; 4],
    dm_color_to_collate: [i16; 5],
    dm_form_name: [u16; 32],
    dm_log_pixels: u16,
    dm_bits_per_pel: u32,
    dm_pels_width: u32,
    dm_pels_height: u32,
    dm_display_flags: u32,
    dm_display_frequency: u32,
    dm_icm_and_panning: [u32; 8],
}

unsafe extern "win64" fn hle_get_system_metrics(index: i32) -> i32 {
    al_hle::win64_os_ext::godot_batch3::hle_get_system_metrics(index)
}

unsafe extern "win64" fn hle_enum_display_settings_w(
    _device_name: *const u16,
    mode_num: u32,
    dev_mode: *mut WinDevModeW,
) -> i32 {
    if dev_mode.is_null() {
        return 0;
    }
    if mode_num != 0 && mode_num != u32::MAX && mode_num != u32::MAX - 1 {
        return 0;
    }
    let mut dm: WinDevModeW = std::mem::zeroed();
    for (dst, ch) in dm.dm_device_name.iter_mut().zip("DISPLAY".encode_utf16()) {
        *dst = ch;
    }
    dm.dm_spec_version = 0x0401;
    dm.dm_driver_version = 0x0401;
    dm.dm_size = std::mem::size_of::<WinDevModeW>() as u16;
    dm.dm_fields = 0x005C_0000; // DM_BITSPERPEL | DM_PELSWIDTH | DM_PELSHEIGHT | DM_DISPLAYFREQUENCY
    dm.dm_log_pixels = 96;
    dm.dm_bits_per_pel = 32;
    dm.dm_pels_width = 1920;
    dm.dm_pels_height = 1080;
    dm.dm_display_frequency = 60;
    ptr::write_unaligned(dev_mode, dm);
    1
}

unsafe extern "win64" fn hle_is_iconic(hwnd: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let minimized = env
        .windows
        .window_state(hwnd as usize as u64)
        .is_some_and(|st| st.show_cmd == SW_SHOWMINIMIZED || st.show_cmd == SW_MINIMIZE);
    i32::from(minimized)
}

unsafe extern "win64" fn hle_system_parameters_info_w(
    ui_action: u32,
    _ui_param: u32,
    pv_param: *mut c_void,
    _f_win_ini: u32,
) -> i32 {
    match ui_action {
        0x0030 => {
            // SPI_GETWORKAREA -> RECT { 0, 0, 1920, 1080 }
            if !pv_param.is_null() {
                let rect = pv_param.cast::<i32>();
                *rect = 0;
                *rect.add(1) = 0;
                *rect.add(2) = 1920;
                *rect.add(3) = 1080;
            }
            set_last_error(0);
            1
        }
        0x000A => {
            if !pv_param.is_null() {
                *(pv_param.cast::<u32>()) = 31; // SPI_GETKEYBOARDSPEED
            }
            1
        }
        0x0016 => {
            if !pv_param.is_null() {
                *(pv_param.cast::<u32>()) = 1; // SPI_GETKEYBOARDDELAY
            }
            1
        }
        0x0062 | 0x0064 => {
            if !pv_param.is_null() {
                *(pv_param.cast::<u32>()) = 4; // SPI_GETMOUSEHOVERWIDTH/HEIGHT
            }
            1
        }
        0x0068 | 0x006C => {
            if !pv_param.is_null() {
                *(pv_param.cast::<u32>()) = 3; // SPI_GETWHEELSCROLLLINES/CHARS
            }
            1
        }
        0x200E | 0x2010 => {
            if !pv_param.is_null() {
                *(pv_param.cast::<u32>()) = 1; // SPI_GETFOCUSBORDERWIDTH/HEIGHT
            }
            1
        }
        _ => {
            set_last_error(0);
            1
        }
    }
}

unsafe extern "win64" fn hle_get_dc(hwnd: *mut c_void) -> *mut c_void {
    let h = hwnd as usize as u64;
    if h == 0 {
        return 0x0002_0001usize as *mut c_void;
    }
    al_hle::win64_os_ext::default_os_ext()
        .godot_user32_final_n_z
        .acquire_window_dc(h)
}

unsafe extern "win64" fn hle_release_dc(_hwnd: *mut c_void, hdc: *mut c_void) -> i32 {
    let _ = al_hle::win64_os_ext::default_os_ext()
        .godot_user32_final_n_z
        .release_window_dc(hdc);
    1
}

unsafe extern "win64" fn hle_begin_paint(hwnd: *mut c_void, ps: *mut u8) -> *mut c_void {
    let h = hwnd as usize as u64;
    if let Some(env) = LinuxExecEnv::get_env() {
        env.dirty_paint_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&h);
    }
    let hdc = if h == 0 {
        0x0002_0001usize as *mut c_void
    } else {
        al_hle::win64_os_ext::default_os_ext()
            .godot_user32_final_n_z
            .acquire_window_dc(h)
    };
    if !ps.is_null() {
        std::slice::from_raw_parts_mut(ps, 72).fill(0);
        ptr::write_unaligned(ps.cast::<usize>(), hdc as usize);
    }
    hdc
}

unsafe extern "win64" fn hle_end_paint(_hwnd: *mut c_void, ps: *const u8) -> i32 {
    if !ps.is_null() {
        let hdc = ptr::read_unaligned(ps.cast::<usize>()) as *mut c_void;
        let _ = al_hle::win64_os_ext::default_os_ext()
            .godot_user32_final_n_z
            .release_window_dc(hdc);
    }
    1
}

unsafe extern "win64" fn hle_get_stock_object(i: i32) -> *mut c_void {
    al_hle::win64_os_ext::godot_batch4::hle_gdi32_get_stock_object(i)
}

unsafe extern "win64" fn hle_create_solid_brush(color: u32) -> *mut c_void {
    al_hle::win64_os_ext::godot_batch4::hle_gdi32_create_solid_brush(color)
}

unsafe extern "win64" fn hle_get_device_caps(hdc: *mut c_void, index: i32) -> i32 {
    al_hle::win64_os_ext::godot_batch4::hle_gdi32_get_device_caps(hdc, index)
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn hle_gdi32_stretch_dibits(
    hdc: *mut c_void,
    _x_dest: i32,
    _y_dest: i32,
    dest_w: i32,
    dest_h: i32,
    _x_src: i32,
    _y_src: i32,
    _src_w: i32,
    src_h: i32,
    _bits: *const c_void,
    _bmi: *const c_void,
    _usage: u32,
    _rop: u32,
) -> i32 {
    if hdc.is_null() {
        return 0;
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("GDI32.dll", "StretchDIBits", HleCallDisposition::Handled);
    }
    src_h.max(dest_h).max(dest_w.min(1)).max(0)
}

// ---- XInput / D3D12 / DXGI / XAudio2 / GameInput / DirectStorage / Winsock ----

unsafe extern "win64" fn hle_create_dxgi_factory(
    _riid: *const c_void,
    pp_factory: *mut *mut c_void,
) -> i32 {
    if pp_factory.is_null() {
        return al_hle::d3d12_com::E_POINTER;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    *pp_factory = env.d3d12_com.create_dxgi_factory4().cast::<c_void>();
    0
}

unsafe extern "win64" fn hle_create_dxgi_factory2(
    _flags: u32,
    riid: *const c_void,
    pp_factory: *mut *mut c_void,
) -> i32 {
    hle_create_dxgi_factory(riid, pp_factory)
}

unsafe extern "win64" fn hle_dxgi_declare_adapter_removal_support() -> i32 {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "dxgi.dll",
            "DXGIDeclareAdapterRemovalSupport",
            HleCallDisposition::Handled,
        );
    }
    0
}

unsafe extern "win64" fn hle_d3d12_create_device(
    _p_adapter: *mut c_void,
    _min_fl: u32,
    _riid: *const c_void,
    pp_device: *mut *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    if pp_device.is_null() {
        // Microsoft D3D12CreateDevice docs: NULL `ppDevice` probes device support -> `S_FALSE` (`1`).
        return 1;
    }
    *pp_device = env.d3d12_com.create_d3d12_device().cast::<c_void>();
    0
}

unsafe extern "win64" fn hle_d3d12_xbox_create_device(
    _p_adapter: *mut c_void,
    _p_params: *const c_void,
    _riid: *const c_void,
    pp_device: *mut *mut c_void,
) -> i32 {
    if pp_device.is_null() {
        return al_hle::d3d12_com::E_POINTER;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    env.recorder.record_hle_call(
        "d3d12_x.dll",
        "D3D12XboxCreateDevice",
        HleCallDisposition::Handled,
    );
    *pp_device = env.d3d12_com.xbox_create_device().cast::<c_void>();
    0
}

unsafe extern "win64" fn hle_d3d12_serialize_root_signature(
    p_desc: *const c_void,
    version: u32,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> i32 {
    if pp_blob.is_null() {
        return al_hle::d3d12_com::E_POINTER;
    }
    if !pp_error_blob.is_null() {
        *pp_error_blob = ptr::null_mut();
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    *pp_blob = env
        .d3d12_com
        .serialize_root_signature_from_desc(p_desc, version)
        .cast::<c_void>();
    0
}

unsafe extern "win64" fn hle_d3d12_serialize_versioned_root_signature(
    p_desc: *const c_void,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> i32 {
    if pp_blob.is_null() {
        return al_hle::d3d12_com::E_POINTER;
    }
    if !pp_error_blob.is_null() {
        *pp_error_blob = ptr::null_mut();
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    *pp_blob = env
        .d3d12_com
        .serialize_versioned_root_signature_from_desc(p_desc)
        .cast::<c_void>();
    0
}

unsafe extern "win64" fn hle_d3d_compile_abi(
    p_src_data: *const u8,
    src_data_size: usize,
    p_source_name: *const u8,
    p_defines: *const D3dShaderMacro,
    p_include: *const c_void,
    p_entrypoint: *const u8,
    p_target: *const u8,
    flags1: u32,
    flags2: u32,
    pp_code: *mut *mut c_void,
    pp_error_msgs: *mut *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    hle_d3d_compile(
        p_src_data,
        src_data_size,
        p_source_name,
        p_defines,
        p_include,
        p_entrypoint,
        p_target,
        flags1,
        flags2,
        pp_code.cast::<*mut GuestComObject>(),
        pp_error_msgs.cast::<*mut GuestComObject>(),
        &env.d3d12_com,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn hle_d3d_compile2_abi(
    p_src_data: *const u8,
    src_data_size: usize,
    p_source_name: *const u8,
    p_defines: *const D3dShaderMacro,
    p_include: *const c_void,
    p_entrypoint: *const u8,
    p_target: *const u8,
    flags1: u32,
    flags2: u32,
    secondary_data_flags: u32,
    p_secondary_data: *const c_void,
    secondary_data_size: usize,
    pp_code: *mut *mut c_void,
    pp_error_msgs: *mut *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    hle_d3d_compile2(
        p_src_data,
        src_data_size,
        p_source_name,
        p_defines,
        p_include,
        p_entrypoint,
        p_target,
        flags1,
        flags2,
        secondary_data_flags,
        p_secondary_data,
        secondary_data_size,
        pp_code.cast::<*mut GuestComObject>(),
        pp_error_msgs.cast::<*mut GuestComObject>(),
        &env.d3d12_com,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn hle_d3d_compile_from_file_abi(
    p_file_name: *const u16,
    p_defines: *const D3dShaderMacro,
    p_include: *const c_void,
    p_entrypoint: *const u8,
    p_target: *const u8,
    flags1: u32,
    flags2: u32,
    pp_code: *mut *mut c_void,
    pp_error_msgs: *mut *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    hle_d3d_compile_from_file(
        p_file_name,
        p_defines,
        p_include,
        p_entrypoint,
        p_target,
        flags1,
        flags2,
        pp_code.cast::<*mut GuestComObject>(),
        pp_error_msgs.cast::<*mut GuestComObject>(),
        Some(&env.vfs),
        None,
        &env.d3d12_com,
    )
}

unsafe extern "win64" fn hle_d3d_create_blob_abi(size: usize, pp_blob: *mut *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    hle_d3d_create_blob(size, pp_blob.cast::<*mut GuestComObject>(), &env.d3d12_com)
}

unsafe extern "win64" fn hle_d3d_reflect_abi(
    p_src_data: *const u8,
    src_data_size: usize,
    p_interface: *const c_void,
    pp_reflector: *mut *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    hle_d3d_reflect(
        p_src_data,
        src_data_size,
        p_interface,
        pp_reflector,
        &env.d3d12_com,
    )
}

unsafe extern "win64" fn hle_xaudio2_create(
    pp_xa2: *mut *mut c_void,
    _flags: u32,
    _processor: u32,
) -> i32 {
    if pp_xa2.is_null() {
        return al_hle::d3d12_com::E_POINTER;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    *pp_xa2 = env.audio_input_com.alloc_xaudio2_com().cast::<c_void>();
    0
}

unsafe extern "win64" fn hle_gameinput_create(pp_gi: *mut *mut c_void) -> i32 {
    // Spec: https://learn.microsoft.com/en-us/gaming/gdk/docs/reference/input/gameinput/functions/gameinputcreate
    if !(MIN_VALID_GUEST_ADDR..=MAX_VALID_USER_ADDR - std::mem::size_of::<*mut c_void>() as u64)
        .contains(&(pp_gi as u64))
    {
        return al_hle::d3d12_com::E_POINTER;
    }
    // SAFETY: The caller provides a writable pointer slot. Clear it also on
    // failure so a retired worker cannot see a previous successful result.
    unsafe { ptr::write_unaligned(pp_gi, ptr::null_mut()) };
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    if !GuestThreadGuard::owns(&env.input_runtime) || env.input_runtime.output_closed() {
        return al_hle::d3d12_com::E_FAIL;
    }
    let object = env.audio_input_com.alloc_game_input_com();
    if object.is_null() {
        return al_hle::d3d12_com::E_FAIL;
    }
    // SAFETY: The same output slot receives the new COM reference.
    unsafe { ptr::write_unaligned(pp_gi, object.cast()) };
    0
}

unsafe extern "win64" fn hle_dstorage_get_factory(
    riid: *const al_hle::Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return al_hle::d3d12_com::E_FAIL;
    };
    dstorage_get_factory_com(&env.dstorage_com, riid, ppv)
}

unsafe extern "win64" fn hle_dstorage_set_configuration(_cfg: *const c_void) -> i32 {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "dstorage.dll",
            "DStorageSetConfiguration",
            HleCallDisposition::Handled,
        );
    }
    al_hle::S_OK
}

unsafe extern "win64" fn hle_dstorage_create_compression_codec(
    _format: u32,
    _num_threads: u32,
    _riid: *const al_hle::Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !ppv.is_null() {
        *ppv = ptr::null_mut();
    }
    0x8000_4001u32 as i32
}

unsafe fn parse_raw_sockaddr(addr: *const u8, addrlen: i32) -> Option<SandboxSockAddr> {
    if addr.is_null() || addrlen < 8 {
        return None;
    }
    let family = u16::from_le_bytes([*addr, *addr.add(1)]);
    let port = u16::from_be_bytes([*addr.add(2), *addr.add(3)]);
    if i32::from(family) == AF_INET && addrlen >= 8 {
        Some(SandboxSockAddr::ipv4(
            [*addr.add(4), *addr.add(5), *addr.add(6), *addr.add(7)],
            port,
        ))
    } else if i32::from(family) == AF_INET6 && addrlen >= 24 {
        let mut ip = [0u8; 16];
        ip.copy_from_slice(std::slice::from_raw_parts(addr.add(8), 16));
        Some(SandboxSockAddr::ipv6(ip, port))
    } else {
        None
    }
}

unsafe fn write_raw_sockaddr(addr: *mut u8, addrlen: *mut i32, sa: SandboxSockAddr) {
    if addr.is_null() || addrlen.is_null() {
        return;
    }
    match sa {
        SandboxSockAddr::V4 { ip, port } if *addrlen >= 16 => {
            std::slice::from_raw_parts_mut(addr, 16).fill(0);
            *addr = AF_INET as u8;
            *addr.add(2) = (port >> 8) as u8;
            *addr.add(3) = port as u8;
            std::slice::from_raw_parts_mut(addr.add(4), 4).copy_from_slice(&ip);
            *addrlen = 16;
        }
        SandboxSockAddr::V6 { ip, port } if *addrlen >= 28 => {
            std::slice::from_raw_parts_mut(addr, 28).fill(0);
            *addr = AF_INET6 as u8;
            *addr.add(2) = (port >> 8) as u8;
            *addr.add(3) = port as u8;
            std::slice::from_raw_parts_mut(addr.add(8), 16).copy_from_slice(&ip);
            *addrlen = 28;
        }
        _ => {}
    }
}

unsafe extern "win64" fn hle_ws2_startup(ver: u16, data: *mut u8) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    match env.winsock.wsa_startup(ver, &env.recorder) {
        Ok(info) => {
            if !data.is_null() {
                let slice = std::slice::from_raw_parts_mut(data, 408);
                slice.fill(0);
                slice[0..2].copy_from_slice(&info.version.to_le_bytes());
                slice[2..4].copy_from_slice(&info.high_version.to_le_bytes());
            }
            0
        }
        Err(err) => err,
    }
}

unsafe extern "win64" fn hle_ws2_cleanup() -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    env.winsock.wsa_cleanup(&env.recorder)
}

unsafe extern "win64" fn hle_ws2_get_last_error() -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.winsock.get_last_error()
}

unsafe extern "win64" fn hle_ws2_set_last_error(err: i32) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.winsock.set_last_error(err);
    }
}

unsafe extern "win64" fn hle_ws2_socket(af: i32, ty: i32, proto: i32) -> usize {
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_SOCKET as usize;
    };
    env.winsock.socket(af, ty, proto, &env.recorder) as usize
}

unsafe extern "win64" fn hle_ws2_closesocket(s: usize) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    env.winsock.closesocket(s as u64, &env.recorder)
}

unsafe extern "win64" fn hle_ws2_bind(s: usize, name: *const u8, namelen: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    let Some(sa) = parse_raw_sockaddr(name, namelen) else {
        env.winsock.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    };
    env.winsock.bind(s as u64, sa, &env.recorder)
}

unsafe extern "win64" fn hle_ws2_connect(s: usize, name: *const u8, namelen: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    let Some(sa) = parse_raw_sockaddr(name, namelen) else {
        env.winsock.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    };
    env.winsock.connect(s as u64, sa, &env.recorder)
}

#[repr(C)]
struct Win64FdSet {
    fd_count: u32,
    fd_array: [u64; 64],
}

#[repr(C)]
struct Win64Timeval {
    tv_sec: i32,
    tv_usec: i32,
}

unsafe fn read_fd_set(ptr_raw: *mut c_void) -> Vec<u64> {
    if ptr_raw.is_null() {
        return Vec::new();
    }
    let set = &*(ptr_raw.cast::<Win64FdSet>());
    let cnt = (set.fd_count as usize).min(64);
    set.fd_array[..cnt].to_vec()
}

unsafe fn write_fd_set(ptr_raw: *mut c_void, socks: &[u64]) {
    if ptr_raw.is_null() {
        return;
    }
    let set = &mut *(ptr_raw.cast::<Win64FdSet>());
    let cnt = socks.len().min(64);
    set.fd_count = cnt as u32;
    set.fd_array[..cnt].copy_from_slice(&socks[..cnt]);
}

unsafe extern "win64" fn hle_ws2_listen(s: usize, backlog: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    env.winsock.listen(s as u64, backlog, &env.recorder)
}

unsafe extern "win64" fn hle_ws2_accept(s: usize, addr: *mut u8, len: *mut i32) -> usize {
    let Some(env) = LinuxExecEnv::get_env() else {
        return INVALID_SOCKET as usize;
    };
    match env.winsock.accept(s as u64, &env.recorder) {
        Ok((accepted, peer)) => {
            write_raw_sockaddr(addr, len, peer);
            accepted as usize
        }
        Err(_) => INVALID_SOCKET as usize,
    }
}

unsafe extern "win64" fn hle_ws2_getsockname(s: usize, addr: *mut u8, addrlen: *mut i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    let Some(sa) = env.winsock.bound_addr(s as u64) else {
        return SOCKET_ERROR;
    };
    write_raw_sockaddr(addr, addrlen, sa);
    0
}

unsafe extern "win64" fn hle_ws2_ioctlsocket(s: usize, cmd: i32, argp: *mut u32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    if argp.is_null() {
        env.winsock.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    }
    match env.winsock.ioctlsocket(s as u64, cmd, *argp, &env.recorder) {
        Ok(out) => {
            *argp = out;
            0
        }
        Err(_) => SOCKET_ERROR,
    }
}

unsafe extern "win64" fn hle_ws2_select(
    _nfds: i32,
    rfds: *mut c_void,
    wfds: *mut c_void,
    efds: *mut c_void,
    timeout: *const c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    let r = read_fd_set(rfds);
    let w = read_fd_set(wfds);
    let e = read_fd_set(efds);
    let tv = if timeout.is_null() {
        None
    } else {
        let t = &*(timeout.cast::<Win64Timeval>());
        let secs = u64::try_from(t.tv_sec.max(0)).unwrap_or(0);
        let usecs = u64::try_from(t.tv_usec.max(0)).unwrap_or(0);
        Some(Duration::from_secs(secs) + Duration::from_micros(usecs))
    };
    match env.winsock.select(&r, &w, &e, tv, &env.recorder) {
        Ok(ready) => {
            write_fd_set(rfds, &ready.read);
            write_fd_set(wfds, &ready.write);
            write_fd_set(efds, &ready.except);
            (ready.read.len() + ready.write.len() + ready.except.len()) as i32
        }
        Err(_) => SOCKET_ERROR,
    }
}

unsafe extern "win64" fn hle_ws2_send(s: usize, buf: *const u8, len: i32, _flags: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    if len < 0 || (len > 0 && buf.is_null()) {
        env.winsock.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    }
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(buf, len as usize)
    };
    env.winsock.send(s as u64, slice, &env.recorder)
}

unsafe extern "win64" fn hle_ws2_recv(s: usize, buf: *mut u8, len: i32, _flags: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    if len < 0 || (len > 0 && buf.is_null()) {
        env.winsock.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    }
    match env.winsock.recv(s as u64, len as usize, &env.recorder) {
        Ok(data) => {
            if !data.is_empty() {
                ptr::copy_nonoverlapping(data.as_ptr(), buf, data.len());
            }
            data.len() as i32
        }
        Err(_) => SOCKET_ERROR,
    }
}

unsafe extern "win64" fn hle_ws2_sendto(
    s: usize,
    buf: *const u8,
    len: i32,
    _flags: i32,
    to: *const u8,
    tolen: i32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    if len < 0 || (len > 0 && buf.is_null()) {
        env.winsock.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    }
    let Some(sa) = parse_raw_sockaddr(to, tolen) else {
        env.winsock.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    };
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(buf, len as usize)
    };
    env.winsock.sendto(s as u64, slice, sa, &env.recorder)
}

unsafe extern "win64" fn hle_ws2_recvfrom(
    s: usize,
    buf: *mut u8,
    len: i32,
    _flags: i32,
    from: *mut u8,
    fromlen: *mut i32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    if len < 0 || (len > 0 && buf.is_null()) {
        env.winsock.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    }
    match env.winsock.recvfrom(s as u64, len as usize, &env.recorder) {
        Ok((sa, data)) => {
            if !data.is_empty() {
                ptr::copy_nonoverlapping(data.as_ptr(), buf, data.len());
            }
            write_raw_sockaddr(from, fromlen, sa);
            data.len() as i32
        }
        Err(_) => SOCKET_ERROR,
    }
}

unsafe extern "win64" fn hle_ws2_getpeername(s: usize, addr: *mut u8, addrlen: *mut i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    let Ok(sa) = env.winsock.peer_addr(s as u64, &env.recorder) else {
        return SOCKET_ERROR;
    };
    write_raw_sockaddr(addr, addrlen, sa);
    0
}

unsafe extern "win64" fn hle_ws2_setsockopt(
    s: usize,
    level: i32,
    optname: i32,
    optval: *const u8,
    optlen: i32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    if optlen < 0 || (optlen > 0 && optval.is_null()) {
        env.winsock.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    }
    let slice = if optlen == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(optval, optlen as usize)
    };
    env.winsock
        .set_sock_opt(s as u64, level, optname, slice, &env.recorder)
}

unsafe extern "win64" fn hle_ws2_getsockopt(
    s: usize,
    level: i32,
    optname: i32,
    optval: *mut u8,
    optlen: *mut i32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    if optval.is_null() || optlen.is_null() || *optlen < 0 {
        env.winsock.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    }
    match env
        .winsock
        .get_sock_opt(s as u64, level, optname, &env.recorder)
    {
        Ok(bytes) => {
            let cap = (*optlen as usize).min(bytes.len());
            ptr::copy_nonoverlapping(bytes.as_ptr(), optval, cap);
            *optlen = cap as i32;
            0
        }
        Err(_) => SOCKET_ERROR,
    }
}

unsafe extern "win64" fn hle_ws2_shutdown(s: usize, how: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    env.winsock.shutdown(s as u64, how, &env.recorder)
}

unsafe extern "win64" fn hle_ws2_htonl(hostlong: u32) -> u32 {
    hostlong.to_be()
}

unsafe extern "win64" fn hle_ws2_ntohl(netlong: u32) -> u32 {
    u32::from_be(netlong)
}

unsafe extern "win64" fn hle_ws2_htons(hostshort: u16) -> u16 {
    hostshort.to_be()
}

unsafe extern "win64" fn hle_ws2_ntohs(netshort: u16) -> u16 {
    u16::from_be(netshort)
}

unsafe extern "win64" fn hle_ws2_inet_addr(cp: *const u8) -> u32 {
    let Some(s) = read_cstr(cp) else {
        return 0xFFFF_FFFF; // INADDR_NONE
    };
    match s.trim().parse::<Ipv4Addr>() {
        Ok(ip) => u32::from_le_bytes(ip.octets()),
        Err(_) => 0xFFFF_FFFF,
    }
}

thread_local! {
    static LINUX_INET_NTOA_BUF: UnsafeCell<[u8; 32]> = const { UnsafeCell::new([0u8; 32]) };
    static LINUX_LOOPBACK_HOSTENT: UnsafeCell<LoopbackHostentStorage> =
        UnsafeCell::new(LoopbackHostentStorage::new());
}

unsafe extern "win64" fn hle_ws2_inet_ntoa(in_addr: u32) -> *mut u8 {
    let octets = in_addr.to_le_bytes();
    let formatted = format!("{}.{}.{}.{}\0", octets[0], octets[1], octets[2], octets[3]);
    LINUX_INET_NTOA_BUF.with(|cell| {
        let buf = &mut *cell.get();
        let n = formatted.len().min(buf.len());
        buf[..n].copy_from_slice(&formatted.as_bytes()[..n]);
        buf[n.min(buf.len() - 1)] = 0;
        buf.as_mut_ptr()
    })
}

unsafe extern "win64" fn hle_ws2_wsa_fd_isset(fd: usize, set_ptr: *const c_void) -> i32 {
    if set_ptr.is_null() {
        return 0;
    }
    let set = &*(set_ptr.cast::<Win64FdSet>());
    let cnt = (set.fd_count as usize).min(64);
    i32::from(set.fd_array[..cnt].contains(&(fd as u64)))
}

unsafe extern "win64" fn hle_ws2_gethostname(name: *mut u8, namelen: i32) -> i32 {
    if name.is_null() || namelen <= 0 {
        if let Some(env) = LinuxExecEnv::get_env() {
            env.winsock.set_last_error(WSAEINVAL);
        }
        return SOCKET_ERROR;
    }
    let host = b"localhost";
    if (namelen as usize) <= host.len() {
        if let Some(env) = LinuxExecEnv::get_env() {
            env.winsock.set_last_error(10014); // WSAEFAULT
        }
        return SOCKET_ERROR;
    }
    ptr::copy_nonoverlapping(host.as_ptr(), name, host.len());
    *name.add(host.len()) = 0;
    if let Some(env) = LinuxExecEnv::get_env() {
        env.winsock.set_last_error(0);
    }
    0
}

unsafe extern "win64" fn hle_ws2_gethostbyname(name: *const u8) -> *mut Win64Hostent {
    let host = read_cstr(name).unwrap_or_default();
    let lower = host.trim().to_ascii_lowercase();
    let is_local = lower.is_empty() || lower == "localhost" || lower == "127.0.0.1";
    if let Some(env) = LinuxExecEnv::get_env() {
        if !is_local {
            env.recorder.record_hle_call(
                "ws2_32.dll",
                "gethostbyname_blocked_ext",
                HleCallDisposition::Handled,
            );
            env.winsock.set_last_error(10065); // WSAEHOSTUNREACH
            return ptr::null_mut();
        }
        env.recorder
            .record_hle_call("ws2_32.dll", "gethostbyname", HleCallDisposition::Handled);
        env.winsock.set_last_error(0);
    }
    if is_local {
        LINUX_LOOPBACK_HOSTENT.with(|cell| (*cell.get()).as_hostent_ptr())
    } else {
        ptr::null_mut()
    }
}

unsafe extern "win64" fn hle_ws2_gethostbyaddr(
    addr: *const u8,
    len: i32,
    af: i32,
) -> *mut Win64Hostent {
    let is_local = af == AF_INET
        && len == 4
        && !addr.is_null()
        && std::slice::from_raw_parts(addr, 4)[0] == 127;
    if let Some(env) = LinuxExecEnv::get_env() {
        if !is_local {
            env.recorder.record_hle_call(
                "ws2_32.dll",
                "gethostbyaddr_blocked_ext",
                HleCallDisposition::Handled,
            );
            env.winsock.set_last_error(10065);
            return ptr::null_mut();
        }
        env.recorder
            .record_hle_call("ws2_32.dll", "gethostbyaddr", HleCallDisposition::Handled);
        env.winsock.set_last_error(0);
    }
    if is_local {
        LINUX_LOOPBACK_HOSTENT.with(|cell| (*cell.get()).as_hostent_ptr())
    } else {
        ptr::null_mut()
    }
}

// ---- CRT / Advapi32 / Ole32 / Shell32 HLE Hooks ----

unsafe extern "win64" fn hle_crt_exit(code: i32) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("ucrtbase.dll", "exit", HleCallDisposition::Handled);
        LinuxExecEnv::record_exit_and_clean_env(env, code as u32, "crt_exit");
    }
    exit_current_guest_thread(code as u32)
}

unsafe extern "win64" fn hle_crt_underscore_exit(code: i32) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("ucrtbase.dll", "_exit", HleCallDisposition::Handled);
        LinuxExecEnv::record_exit_and_clean_env(env, code as u32, "crt_exit");
    }
    exit_current_guest_thread(code as u32)
}

unsafe extern "win64" fn hle_crt_abort() -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("ucrtbase.dll", "abort", HleCallDisposition::Handled);
        LinuxExecEnv::record_exit_and_clean_env(env, 3, "crt_abort");
    }
    exit_current_guest_thread(3)
}

unsafe extern "win64" fn hle_crt_wassert(_msg: *const u16, _file: *const u16, _line: u32) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("msvcrt.dll", "_wassert", HleCallDisposition::Handled);
        LinuxExecEnv::record_exit_and_clean_env(env, 3, "crt_wassert");
    }
    exit_current_guest_thread(3)
}

unsafe extern "win64" fn hle_crt_amsg_exit(rterrnum: i32) -> ! {
    let code = rterrnum.max(1) as u32;
    if let Some(env) = LinuxExecEnv::get_env() {
        LinuxExecEnv::record_exit_and_clean_env(env, code, "crt_amsg_exit");
    }
    exit_current_guest_thread(code)
}

unsafe extern "win64" fn hle_crt_onexit(func: *const c_void) -> *const c_void {
    if func.is_null() {
        return ptr::null();
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        env.guest_onexit_callbacks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(func as usize);
        return func;
    }
    ptr::null()
}

unsafe extern "win64" fn hle_crt_atexit(func: *const c_void) -> i32 {
    if hle_crt_onexit(func).is_null() {
        -1
    } else {
        0
    }
}

unsafe extern "win64" fn hle_crt_cexit() {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.run_guest_onexit_callbacks();
    }
}

unsafe extern "win64" fn hle_crt_register_onexit(_table: *mut c_void, func: *const c_void) -> i32 {
    hle_crt_atexit(func)
}

unsafe extern "win64" fn hle_crt_init_onexit_table(_table: *mut c_void) -> i32 {
    0
}

unsafe extern "win64" fn hle_crt_execute_onexit_table(_table: *mut c_void) -> i32 {
    hle_crt_cexit();
    0
}

unsafe extern "win64" fn hle_crt_noop_void(_arg: *const c_void) {}
unsafe extern "win64" fn hle_crt_ret_zero() -> i32 {
    0
}

unsafe extern "win64" fn hle_crt_initterm(start: *const usize, end: *const usize) {
    if start.is_null() || end.is_null() {
        return;
    }
    let mut cur = start;
    while cur < end {
        let addr = *cur;
        if addr != 0 {
            let f: unsafe extern "win64" fn() = std::mem::transmute(addr);
            f();
        }
        cur = cur.add(1);
    }
}

unsafe extern "win64" fn hle_crt_initterm_e(start: *const usize, end: *const usize) -> i32 {
    if start.is_null() || end.is_null() {
        return 0;
    }
    let mut cur = start;
    while cur < end {
        let addr = *cur;
        if addr != 0 {
            let f: unsafe extern "win64" fn() -> i32 = std::mem::transmute(addr);
            let rc = f();
            if rc != 0 {
                return rc;
            }
        }
        cur = cur.add(1);
    }
    0
}

unsafe extern "win64" fn hle_crt_getmainargs(
    argc: *mut i32,
    argv: *mut *mut *const u8,
    envp: *mut *mut *const u8,
    _do_wildcard: i32,
    _start_info: *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    if !argc.is_null() {
        *argc = env.argv_cstrs.len() as i32;
    }
    if !argv.is_null() {
        let mut guard = env
            .argv_ptrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *argv = guard.as_mut_ptr().cast::<*const u8>();
    }
    if !envp.is_null() {
        *envp = *env.crt_data.environ as *mut *const u8;
    }
    0
}

unsafe extern "win64" fn hle_crt_wgetmainargs(
    argc: *mut i32,
    wargv: *mut *mut *const u16,
    wenvp: *mut *mut *const u16,
    _do_wildcard: i32,
    _start_info: *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    if !argc.is_null() {
        *argc = env.argv_cstrs.len() as i32;
    }
    if !wargv.is_null() {
        let mut guard = env
            .argv_w_ptrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *wargv = guard.as_mut_ptr().cast::<*const u16>();
    }
    if !wenvp.is_null() {
        *wenvp = *env.crt_data.wenviron as *mut *const u16;
    }
    0
}

unsafe extern "win64" fn hle_crt_p_argc() -> *mut i32 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.argc).cast_mut()
    })
}
unsafe extern "win64" fn hle_crt_p_argv() -> *mut *const *const u8 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.argv).cast_mut()
    })
}
unsafe extern "win64" fn hle_crt_p_wargv() -> *mut *const *const u16 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.wargv).cast_mut()
    })
}
unsafe extern "win64" fn hle_crt_p_commode() -> *mut i32 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.commode).cast_mut()
    })
}
unsafe extern "win64" fn hle_crt_p_fmode() -> *mut i32 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.fmode).cast_mut()
    })
}
unsafe extern "win64" fn hle_crt_p_acmdln() -> *mut *const u8 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.acmdln).cast_mut()
    })
}
unsafe extern "win64" fn hle_crt_p_wcmdln() -> *mut *const u16 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.wcmdln).cast_mut()
    })
}
unsafe extern "win64" fn hle_crt_initial_narrow_env() -> *const *const u8 {
    LinuxExecEnv::get_env().map_or(ptr::null(), |e| *e.crt_data.environ)
}
unsafe extern "win64" fn hle_crt_initial_wide_env() -> *const *const u16 {
    LinuxExecEnv::get_env().map_or(ptr::null(), |e| *e.crt_data.wenviron)
}
unsafe extern "win64" fn hle_crt_acrt_iob_func(idx: u32) -> *mut c_void {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        e.crt_data
            .iob
            .as_ptr()
            .add((idx as usize).min(7) * 64)
            .cast_mut()
            .cast::<c_void>()
    })
}
unsafe extern "win64" fn hle_crt_iob_func() -> *mut c_void {
    hle_crt_acrt_iob_func(0)
}
unsafe extern "win64" fn hle_crt_fpreset() {}
unsafe extern "win64" fn hle_crt_errno() -> *mut i32 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.errno_val).cast_mut()
    })
}
unsafe extern "win64" fn hle_crt_doserrno() -> *mut u32 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.doserrno_val).cast_mut()
    })
}

unsafe extern "win64" fn hle_crt_signal(sig: i32, func: *const c_void) -> *const c_void {
    if let Some(env) = LinuxExecEnv::get_env() {
        let prev = env
            .guest_signal_handlers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(sig, func as usize)
            .unwrap_or(0);
        return prev as *const c_void;
    }
    ptr::null()
}

unsafe extern "win64" fn hle_crt_msize(ptr_val: *mut c_void) -> usize {
    if ptr_val.is_null() {
        if let Some(env) = LinuxExecEnv::get_env() {
            set_crt_errno(&env, 22);
        }
        return usize::MAX;
    }
    hle_heap_size(ptr::null_mut(), 0, ptr_val)
}

unsafe extern "win64" fn hle_virtual_query_ex(
    h_process: *mut c_void,
    lp_address: *const c_void,
    lp_buffer: *mut MemoryBasicInformation,
    dw_length: usize,
) -> usize {
    let h = h_process as usize;
    if h != usize::MAX && h != 0xFFFF_FFFF && h != (std::process::id() as usize) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    hle_virtual_query(lp_address, lp_buffer, dw_length)
}

unsafe extern "win64" fn hle_expand_environment_strings_w(
    lp_src: *const u16,
    lp_dst: *mut u16,
    n_size: u32,
) -> u32 {
    let Some(src) = read_wstr(lp_src) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let expanded = al_hle::win64_os_ext::cli_batch3_ext::expand_env_vars_with(&src, |key| {
        LinuxExecEnv::get_env().and_then(|env| {
            env.sys_services
                .get_environment_variable(key, true, &env.recorder)
        })
    });
    let units: Vec<u16> = expanded.encode_utf16().chain(std::iter::once(0)).collect();
    let needed = units.len() as u32;
    if lp_dst.is_null() || n_size < needed {
        set_last_error(0);
        return needed;
    }
    ptr::copy_nonoverlapping(units.as_ptr(), lp_dst, units.len());
    set_last_error(0);
    needed
}

unsafe extern "win64" fn hle_crt_malloc(size: usize) -> *mut c_void {
    hle_heap_alloc(ptr::null_mut(), 0, size)
}
unsafe extern "win64" fn hle_crt_calloc(count: usize, size: usize) -> *mut c_void {
    let Some(total) = count.checked_mul(size) else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    };
    hle_heap_alloc(ptr::null_mut(), 0x08, total)
}
unsafe extern "win64" fn hle_crt_realloc(ptr_val: *mut c_void, size: usize) -> *mut c_void {
    if ptr_val.is_null() {
        hle_crt_malloc(size)
    } else {
        hle_heap_realloc(ptr::null_mut(), 0, ptr_val, size)
    }
}
unsafe extern "win64" fn hle_crt_free(ptr_val: *mut c_void) {
    let _ = hle_heap_free(ptr::null_mut(), 0, ptr_val);
}

unsafe extern "win64" fn hle_crt_aligned_malloc(size: usize, align: usize) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let eff_align = align.max(16).next_power_of_two();
    let Ok(layout) = Layout::from_size_align(size.max(1), eff_align) else {
        return ptr::null_mut();
    };
    let raw = alloc(layout);
    let Some(ptr) = NonNull::new(raw) else {
        return ptr::null_mut();
    };
    env.heap_shard(raw as usize).insert(
        raw as usize,
        HeapAllocEntry {
            ptr,
            layout,
            requested_size: size,
        },
    );
    raw.cast::<c_void>()
}

unsafe extern "win64" fn hle_crt_memcpy(dst: *mut u8, src: *const u8, len: usize) -> *mut u8 {
    if len > 0 && !dst.is_null() && !src.is_null() {
        ptr::copy(src, dst, len);
    }
    dst
}
unsafe extern "win64" fn hle_crt_memset(dst: *mut u8, val: i32, len: usize) -> *mut u8 {
    if len > 0 && !dst.is_null() {
        ptr::write_bytes(dst, val as u8, len);
    }
    dst
}
unsafe extern "win64" fn hle_crt_memcmp(a: *const u8, b: *const u8, len: usize) -> i32 {
    if len == 0 {
        return 0;
    }
    let sa = std::slice::from_raw_parts(a, len);
    let sb = std::slice::from_raw_parts(b, len);
    match sa.cmp(sb) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}
unsafe extern "win64" fn hle_crt_strlen(s: *const u8) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut n = 0usize;
    while *s.add(n) != 0 {
        n += 1;
    }
    n
}
unsafe extern "win64" fn hle_crt_strnlen(s: *const u8, max_len: usize) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut n = 0usize;
    while n < max_len && *s.add(n) != 0 {
        n += 1;
    }
    n
}
unsafe extern "win64" fn hle_crt_strcmp(a: *const u8, b: *const u8) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = *a.add(i);
        let cb = *b.add(i);
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
        i += 1;
    }
}
unsafe extern "win64" fn hle_crt_strncmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    for i in 0..n {
        let ca = *a.add(i);
        let cb = *b.add(i);
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
    }
    0
}
unsafe extern "win64" fn hle_crt_stricmp(a: *const u8, b: *const u8) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = (*a.add(i)).to_ascii_lowercase();
        let cb = (*b.add(i)).to_ascii_lowercase();
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
        i += 1;
    }
}
unsafe extern "win64" fn hle_crt_wcslen(s: *const u16) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut n = 0usize;
    while *s.add(n) != 0 {
        n += 1;
    }
    n
}
unsafe extern "win64" fn hle_crt_wcscmp(a: *const u16, b: *const u16) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = *a.add(i);
        let cb = *b.add(i);
        if ca != cb || ca == 0 {
            return i32::from(ca != 0 && ca > cb) - i32::from(ca < cb);
        }
        i += 1;
    }
}
unsafe extern "win64" fn hle_crt_rand() -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 1;
    };
    let prev = env.rand_seed.load(Ordering::Relaxed);
    let next = prev.wrapping_mul(214_013).wrapping_add(2_531_011);
    env.rand_seed.store(next, Ordering::Relaxed);
    ((next >> 16) & 0x7FFF) as i32
}
unsafe extern "win64" fn hle_crt_srand(seed: u32) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.rand_seed.store(seed, Ordering::Relaxed);
    }
}
unsafe extern "win64" fn hle_crt_puts(s: *const u8) -> i32 {
    if let Some(txt) = read_cstr(s) {
        let _ = writeln!(std::io::stdout(), "{txt}");
    }
    0
}
unsafe extern "win64" fn hle_crt_putchar(ch: i32) -> i32 {
    let _ = std::io::stdout().write_all(&[ch as u8]);
    ch
}
unsafe extern "win64" fn hle_crt_fflush(stream: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        return 0;
    };
    if stream.is_null() {
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        let files: Vec<Arc<Mutex<LinuxOpenFile>>> = env
            .crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .map(|e| Arc::clone(&e.file))
            .collect();
        for f in files {
            let mut g = f.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = g.file.flush();
        }
        return 0;
    }
    if let Some(fd) = crt_stream_std_fd(&env, stream) {
        match fd {
            1 => {
                let _ = std::io::stdout().flush();
            }
            2 => {
                let _ = std::io::stderr().flush();
            }
            _ => {}
        }
        return 0;
    }
    let fd = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(stream as usize))
        .map(|s| s.fd);
    if let Some(fd) = fd {
        if let Some(entry_file) = env
            .crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&fd)
            .map(|e| Arc::clone(&e.file))
        {
            let mut g = entry_file
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = g.file.flush();
        }
        return 0;
    }
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    0
}
unsafe extern "win64" fn hle_crt_ceil(x: f64) -> f64 {
    x.ceil()
}
unsafe extern "win64" fn hle_crt_ceilf(x: f32) -> f32 {
    x.ceil()
}
unsafe extern "win64" fn hle_crt_floor(x: f64) -> f64 {
    x.floor()
}
unsafe extern "win64" fn hle_crt_floorf(x: f32) -> f32 {
    x.floor()
}
unsafe extern "win64" fn hle_crt_sqrt(x: f64) -> f64 {
    x.sqrt()
}
unsafe extern "win64" fn hle_crt_sqrtf(x: f32) -> f32 {
    x.sqrt()
}
unsafe extern "win64" fn hle_crt_sin(x: f64) -> f64 {
    x.sin()
}
unsafe extern "win64" fn hle_crt_sinf(x: f32) -> f32 {
    x.sin()
}
unsafe extern "win64" fn hle_crt_cos(x: f64) -> f64 {
    x.cos()
}
unsafe extern "win64" fn hle_crt_cosf(x: f32) -> f32 {
    x.cos()
}
unsafe extern "win64" fn hle_crt_tan(x: f64) -> f64 {
    x.tan()
}
unsafe extern "win64" fn hle_crt_tanf(x: f32) -> f32 {
    x.tan()
}
unsafe extern "win64" fn hle_crt_atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}
unsafe extern "win64" fn hle_crt_atan2f(y: f32, x: f32) -> f32 {
    y.atan2(x)
}
unsafe extern "win64" fn hle_crt_pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}
unsafe extern "win64" fn hle_crt_powf(x: f32, y: f32) -> f32 {
    x.powf(y)
}
unsafe extern "win64" fn hle_crt_exp(x: f64) -> f64 {
    x.exp()
}
unsafe extern "win64" fn hle_crt_expf(x: f32) -> f32 {
    x.exp()
}
unsafe extern "win64" fn hle_crt_log(x: f64) -> f64 {
    x.ln()
}
unsafe extern "win64" fn hle_crt_logf(x: f32) -> f32 {
    x.ln()
}
unsafe extern "win64" fn hle_crt_fabs(x: f64) -> f64 {
    x.abs()
}
unsafe extern "win64" fn hle_crt_fabsf(x: f32) -> f32 {
    x.abs()
}
unsafe extern "win64" fn hle_crt_ldexp(x: f64, exp: i32) -> f64 {
    if !x.is_finite() || x == 0.0 || exp == 0 {
        return x;
    }
    let mut val = x;
    let mut rem = exp;
    while rem > 512 {
        val *= (2.0f64).powi(512);
        rem -= 512;
    }
    while rem < -512 {
        val *= (2.0f64).powi(-512);
        rem += 512;
    }
    val * (2.0f64).powi(rem)
}
unsafe extern "win64" fn hle_crt_log10(x: f64) -> f64 {
    x.log10()
}
unsafe extern "win64" fn hle_crt_log10f(x: f32) -> f32 {
    x.log10()
}
unsafe extern "win64" fn hle_crt_log2(x: f64) -> f64 {
    x.log2()
}
unsafe extern "win64" fn hle_crt_log2f(x: f32) -> f32 {
    x.log2()
}
unsafe extern "win64" fn hle_crt_tanh(x: f64) -> f64 {
    x.tanh()
}
unsafe extern "win64" fn hle_crt_tanhf(x: f32) -> f32 {
    x.tanh()
}
unsafe extern "win64" fn hle_crt_fmod(x: f64, y: f64) -> f64 {
    x % y
}
unsafe extern "win64" fn hle_crt_fmodf(x: f32, y: f32) -> f32 {
    x % y
}
unsafe extern "win64" fn hle_crt_round(x: f64) -> f64 {
    x.round()
}
unsafe extern "win64" fn hle_crt_roundf(x: f32) -> f32 {
    x.round()
}
unsafe extern "win64" fn hle_crt_trunc(x: f64) -> f64 {
    x.trunc()
}
unsafe extern "win64" fn hle_crt_truncf(x: f32) -> f32 {
    x.trunc()
}
unsafe extern "win64" fn hle_crt_exp2(x: f64) -> f64 {
    x.exp2()
}
unsafe extern "win64" fn hle_crt_exp2f(x: f32) -> f32 {
    x.exp2()
}
unsafe extern "win64" fn hle_crt_cbrt(x: f64) -> f64 {
    x.cbrt()
}
unsafe extern "win64" fn hle_crt_cbrtf(x: f32) -> f32 {
    x.cbrt()
}
unsafe extern "win64" fn hle_crt_hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}
unsafe extern "win64" fn hle_crt_hypotf(x: f32, y: f32) -> f32 {
    x.hypot(y)
}

unsafe extern "win64" fn hle_crt_register_thread_local_exe_atexit_callback(cb: *const c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        *env.thread_local_atexit_cb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = cb as usize;
        env.recorder.record_hle_call(
            "ucrtbase.dll",
            "_register_thread_local_exe_atexit_callback",
            HleCallDisposition::Handled,
        );
    }
}

unsafe extern "win64" fn hle_crt_set_fmode(mode: i32) -> i32 {
    if mode != 0x4000 && mode != 0x8000 {
        if let Some(env) = LinuxExecEnv::get_env() {
            *(&raw const *env.crt_data.errno_val).cast_mut() = 22;
        }
        return 22;
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        *(&raw const *env.crt_data.fmode).cast_mut() = mode;
        env.recorder
            .record_hle_call("ucrtbase.dll", "_set_fmode", HleCallDisposition::Handled);
    }
    0
}

unsafe extern "win64" fn hle_crt_get_fmode(p_mode: *mut i32) -> i32 {
    if p_mode.is_null() {
        if let Some(env) = LinuxExecEnv::get_env() {
            *(&raw const *env.crt_data.errno_val).cast_mut() = 22;
        }
        return 22;
    }
    let val = LinuxExecEnv::get_env().map_or(0x4000, |e| *e.crt_data.fmode);
    *p_mode = val;
    0
}

thread_local! {
    static THREAD_LOCALE_MODE: Cell<i32> = const { Cell::new(2) }; // _DISABLE_PER_THREAD_LOCALE
    static TLS_CXX_EXCEPTION_STATE: UnsafeCell<[usize; 2]> = const { UnsafeCell::new([0, 0]) };
}

unsafe extern "win64" fn hle_crt_configthreadlocale(mode: i32) -> i32 {
    match mode {
        0 => THREAD_LOCALE_MODE.with(Cell::get),
        1 | 2 => {
            let prev = THREAD_LOCALE_MODE.with(|c| {
                let p = c.get();
                c.set(mode);
                p
            });
            if let Some(env) = LinuxExecEnv::get_env() {
                env.recorder.record_hle_call(
                    "ucrtbase.dll",
                    "_configthreadlocale",
                    HleCallDisposition::Handled,
                );
            }
            prev
        }
        _ => {
            if let Some(env) = LinuxExecEnv::get_env() {
                *(&raw const *env.crt_data.errno_val).cast_mut() = 22;
            }
            -1
        }
    }
}

unsafe extern "win64" fn hle_vcrt_current_exception() -> *mut *mut c_void {
    TLS_CXX_EXCEPTION_STATE.with(|cell| cell.get().cast::<*mut c_void>())
}

unsafe extern "win64" fn hle_vcrt_current_exception_context() -> *mut *mut c_void {
    TLS_CXX_EXCEPTION_STATE.with(|cell| cell.get().cast::<*mut c_void>().add(1))
}

unsafe extern "win64" fn hle_vcrt_cxx_frame_handler(
    _exc_record: *mut c_void,
    _establisher_frame: u64,
    _ctx_record: *mut c_void,
    _dispatcher_ctx: *mut c_void,
) -> i32 {
    1 // ExceptionContinueSearch
}

unsafe extern "win64" fn hle_vcrt_cxx_throw_exception(
    exc_object: *mut c_void,
    _throw_info: *const c_void,
) -> ! {
    const CXX_EXCEPTION_CODE: u32 = 0xE06D_7363; // 'msc'
    *hle_vcrt_current_exception() = exc_object;
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "vcruntime140.dll",
            "_CxxThrowException",
            HleCallDisposition::Handled,
        );
        LinuxExecEnv::record_exit_and_clean_env(env, CXX_EXCEPTION_CODE, "CxxThrowException");
    }
    exit_current_guest_thread(CXX_EXCEPTION_CODE)
}

fn set_crt_errno(env: &LinuxExecEnv, code: i32) {
    // SAFETY: `errno_val` is pinned inside `env.crt_data` for the lifetime of execution.
    unsafe {
        *(&raw const *env.crt_data.errno_val).cast_mut() = code;
    }
}

fn crt_stream_std_fd(env: &LinuxExecEnv, stream: *mut c_void) -> Option<i32> {
    let base = env.crt_data.iob.as_ptr() as usize;
    match (stream as usize).checked_sub(base) {
        Some(0) => Some(0),
        Some(48 | 64) => Some(1),
        Some(96 | 128) => Some(2),
        _ => None,
    }
}

fn crt_stream_is_stderr(env: Option<&LinuxExecEnv>, stream: *mut c_void) -> bool {
    let Some(env) = env else {
        return false;
    };
    crt_stream_std_fd(env, stream) == Some(2)
}

fn system_time_to_unix_secs(st: Result<SystemTime, std::io::Error>) -> i64 {
    st.ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn open_crt_fd_by_path(env: &LinuxExecEnv, raw_path: &str, mode_str: &str) -> Result<i32, i32> {
    let norm = raw_path
        .trim()
        .trim_start_matches(r"\\.\")
        .trim_start_matches(r"\\?\");
    let trimmed_mode = mode_str.trim_start();
    if norm.eq_ignore_ascii_case("CONOUT$") {
        return Ok(1);
    }
    if norm.eq_ignore_ascii_case("CONERR$") {
        return Ok(2);
    }
    if norm.eq_ignore_ascii_case("CONIN$") {
        return Ok(0);
    }
    if norm.eq_ignore_ascii_case("CON") {
        return Ok(if trimmed_mode.starts_with('r') { 0 } else { 1 });
    }
    let Some(base_op) = trimmed_mode
        .bytes()
        .find(|b| matches!(b, b'r' | b'w' | b'a'))
    else {
        return Err(22); // EINVAL
    };
    let plus = trimmed_mode.as_bytes().contains(&b'+');
    let excl = trimmed_mode.as_bytes().contains(&b'x');
    let mut opts = OpenOptions::new();
    match base_op {
        b'r' => {
            opts.read(true).write(plus);
        }
        b'w' => {
            opts.read(plus).write(true);
            if excl {
                opts.create_new(true);
            } else {
                opts.create(true).truncate(true);
            }
        }
        b'a' => {
            opts.read(plus).write(true).append(true);
            if excl {
                opts.create_new(true);
            } else {
                opts.create(true);
            }
        }
        _ => return Err(22),
    }
    let host_path = if norm.eq_ignore_ascii_case("NUL") {
        PathBuf::from("/dev/null")
    } else {
        resolve_linux_path(env, raw_path)
    };
    let mut file = opts.open(&host_path).map_err(|err| match err.kind() {
        std::io::ErrorKind::NotFound => 2,          // ENOENT
        std::io::ErrorKind::PermissionDenied => 13, // EACCES
        std::io::ErrorKind::AlreadyExists => 17,    // EEXIST
        _ => 22,                                    // EINVAL
    })?;
    let init_cursor = if base_op == b'a' {
        file.seek(SeekFrom::End(0)).unwrap_or(0)
    } else {
        0
    };
    let win_handle = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let open_arc = Arc::new(Mutex::new(LinuxOpenFile {
        file,
        cursor: init_cursor,
        host_path,
        delete_on_close: false,
        dir_enum: None,
    }));
    env.files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(win_handle, Arc::clone(&open_arc));
    let fd = env.next_crt_fd.fetch_add(1, Ordering::Relaxed);
    env.crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            fd,
            CrtFdEntry {
                file: open_arc,
                win_handle,
            },
        );
    Ok(fd)
}

unsafe fn alloc_crt_stream_for_fd(env: &LinuxExecEnv, fd: i32) -> *mut c_void {
    if matches!(fd, 0..=2) {
        return hle_crt_acrt_iob_func(fd as u32);
    }
    let mut iob = Box::pin([0u8; 64]);
    let ptr_val = iob.as_mut_ptr() as usize;
    env.crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            ptr_val,
            CrtStreamState {
                _iob_storage: iob,
                fd,
                unget_buf: Vec::new(),
                eof: false,
                err: false,
            },
        );
    ptr_val as *mut c_void
}

unsafe fn format_crt_printf_with_reader<F>(fmt: &str, mut next_arg: F) -> String
where
    F: FnMut() -> Option<u64>,
{
    use std::fmt::Write as _;
    let bytes = fmt.as_bytes();
    let mut out = String::with_capacity(fmt.len() + 32);
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }
        // Skip flags, width, precision
        while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0') {
            i += 1;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        // Spec: Windows x64 is LLP64 — `long` (`%ld`/`%lu`/`%lx`) is 32-bit, whereas
        // `long long` (`%ll*`), `size_t` (`%z*`), `ptrdiff_t` (`%t*`), and `%I64*` are 64-bit.
        let mut is_64 = false;
        if bytes.get(i..i + 3) == Some(b"I64") {
            is_64 = true;
            i += 3;
        } else {
            let mut l_count = 0usize;
            while i < bytes.len() && matches!(bytes[i], b'l' | b'h' | b'z' | b't') {
                match bytes[i] {
                    b'l' => l_count += 1,
                    b'z' | b't' => is_64 = true,
                    _ => {}
                }
                i += 1;
            }
            if l_count >= 2 {
                is_64 = true;
            }
        }
        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;
        let arg = next_arg().unwrap_or(0);
        match spec {
            b'd' | b'i' => {
                if is_64 {
                    let _ = write!(out, "{}", arg as i64);
                } else {
                    let _ = write!(out, "{}", arg as i32);
                }
            }
            b'u' => {
                if is_64 {
                    let _ = write!(out, "{arg}");
                } else {
                    let _ = write!(out, "{}", arg as u32);
                }
            }
            b'x' => {
                if is_64 {
                    let _ = write!(out, "{arg:x}");
                } else {
                    let _ = write!(out, "{:x}", arg as u32);
                }
            }
            b'X' => {
                if is_64 {
                    let _ = write!(out, "{arg:X}");
                } else {
                    let _ = write!(out, "{:X}", arg as u32);
                }
            }
            b'p' => {
                let _ = write!(out, "0x{arg:016x}");
            }
            b'c' => {
                out.push((arg as u8) as char);
            }
            b's' => {
                if (arg as usize) >= 0x10000 {
                    if let Some(s) = read_cstr(arg as usize as *const u8) {
                        out.push_str(&s);
                    } else {
                        out.push_str("(null)");
                    }
                } else {
                    out.push_str("(null)");
                }
            }
            b'S' => {
                if (arg as usize) >= 0x10000 {
                    if let Some(s) = read_wstr(arg as usize as *const u16) {
                        out.push_str(&s);
                    } else {
                        out.push_str("(null)");
                    }
                } else {
                    out.push_str("(null)");
                }
            }
            b'f' | b'F' | b'g' | b'G' | b'e' | b'E' => {
                let _ = write!(out, "{}", f64::from_bits(arg));
            }
            other => {
                out.push('%');
                out.push(other as char);
            }
        }
    }
    out
}

unsafe fn write_crt_stream(stream: *mut c_void, bytes: &[u8]) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return std::io::stdout().write_all(bytes).is_ok();
    };
    if let Some(std_fd) = crt_stream_std_fd(&env, stream) {
        return match std_fd {
            1 => std::io::stdout().write_all(bytes).is_ok(),
            2 => std::io::stderr().write_all(bytes).is_ok(),
            _ => false,
        };
    }
    let fd = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(stream as usize))
        .map(|s| s.fd);
    if let Some(fd) = fd {
        if let Some(file_arc) = env
            .crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&fd)
            .map(|e| Arc::clone(&e.file))
        {
            let mut g = file_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cur = g.cursor;
            if g.file.seek(SeekFrom::Start(cur)).is_ok() && g.file.write_all(bytes).is_ok() {
                g.cursor = cur.saturating_add(bytes.len() as u64);
                drop(g);
                if let Some(st) = env
                    .crt_streams
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get_mut(&(stream as usize))
                {
                    st.unget_buf.clear();
                }
                return true;
            }
            if let Some(st) = env
                .crt_streams
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_mut(&(stream as usize))
            {
                st.err = true;
            }
            return false;
        }
        return match fd {
            1 => std::io::stdout().write_all(bytes).is_ok(),
            2 => std::io::stderr().write_all(bytes).is_ok(),
            _ => false,
        };
    }
    if crt_stream_is_stderr(Some(&env), stream) {
        std::io::stderr().write_all(bytes).is_ok()
    } else {
        std::io::stdout().write_all(bytes).is_ok()
    }
}

unsafe fn read_crt_stream(env: &LinuxExecEnv, stream: *mut c_void, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    if crt_stream_std_fd(env, stream).is_some() {
        return 0;
    }
    let (mut read_len, fd) = {
        let mut streams = env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(st) = streams.get_mut(&(stream as usize)) else {
            return 0;
        };
        let mut n = 0usize;
        while n < dst.len() {
            if let Some(b) = st.unget_buf.pop() {
                dst[n] = b;
                n += 1;
            } else {
                break;
            }
        }
        (n, st.fd)
    };
    if read_len == dst.len() {
        return read_len;
    }
    let Some(file_arc) = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file))
    else {
        return read_len;
    };
    let mut g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cur = g.cursor;
    if g.file.seek(SeekFrom::Start(cur)).is_err() {
        return read_len;
    }
    let mut hit_eof = false;
    while read_len < dst.len() {
        match g.file.read(&mut dst[read_len..]) {
            Ok(0) => {
                hit_eof = true;
                break;
            }
            Ok(n) => {
                read_len += n;
                g.cursor = g.cursor.saturating_add(n as u64);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                if let Some(st) = env
                    .crt_streams
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get_mut(&(stream as usize))
                {
                    st.err = true;
                }
                break;
            }
        }
    }
    drop(g);
    if hit_eof {
        if let Some(st) = env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&(stream as usize))
        {
            st.eof = true;
        }
    }
    read_len
}

unsafe extern "win64" fn hle_crt_vfprintf(
    stream: *mut c_void,
    fmt: *const u8,
    ap: *const u64,
) -> i32 {
    let Some(fmt_str) = read_cstr(fmt) else {
        return -1;
    };
    let mut idx = 0usize;
    let formatted = format_crt_printf_with_reader(&fmt_str, || {
        if ap.is_null() || (ap as usize) < 0x10000 {
            return None;
        }
        let val = *ap.add(idx);
        idx += 1;
        Some(val)
    });
    if write_crt_stream(stream, formatted.as_bytes()) {
        formatted.len() as i32
    } else {
        -1
    }
}

unsafe extern "win64" fn hle_crt_fprintf(
    stream: *mut c_void,
    fmt: *const u8,
    a2: u64,
    a3: u64,
) -> i32 {
    let Some(fmt_str) = read_cstr(fmt) else {
        return -1;
    };
    let args = [a2, a3];
    let mut idx = 0usize;
    let formatted = format_crt_printf_with_reader(&fmt_str, || {
        let v = args.get(idx).copied();
        idx += 1;
        v
    });
    if write_crt_stream(stream, formatted.as_bytes()) {
        formatted.len() as i32
    } else {
        -1
    }
}

unsafe extern "win64" fn hle_crt_fwrite(
    ptr_data: *const u8,
    size: usize,
    nmemb: usize,
    stream: *mut c_void,
) -> usize {
    if ptr_data.is_null() || size == 0 || nmemb == 0 {
        return 0;
    }
    let Some(total) = size.checked_mul(nmemb) else {
        return 0;
    };
    let slice = std::slice::from_raw_parts(ptr_data, total);
    if write_crt_stream(stream, slice) {
        nmemb
    } else {
        0
    }
}

unsafe extern "win64" fn hle_crt_printf(fmt: *const u8, a1: u64, a2: u64, a3: u64) -> i32 {
    let Some(fmt_str) = read_cstr(fmt) else {
        return -1;
    };
    let args = [a1, a2, a3];
    let mut idx = 0usize;
    let formatted = format_crt_printf_with_reader(&fmt_str, || {
        let v = args.get(idx).copied();
        idx += 1;
        v
    });
    if std::io::stdout().write_all(formatted.as_bytes()).is_ok() {
        formatted.len() as i32
    } else {
        -1
    }
}

unsafe extern "win64" fn hle_crt_vsnprintf(
    buf: *mut u8,
    count: usize,
    fmt: *const u8,
    ap: *const u64,
) -> i32 {
    let Some(fmt_str) = read_cstr(fmt) else {
        return -1;
    };
    let mut idx = 0usize;
    let formatted = format_crt_printf_with_reader(&fmt_str, || {
        if ap.is_null() || (ap as usize) < 0x10000 {
            return None;
        }
        let val = *ap.add(idx);
        idx += 1;
        Some(val)
    });
    let bytes = formatted.as_bytes();
    if !buf.is_null() && count > 0 {
        let copy_len = bytes.len().min(count);
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf, copy_len);
        if copy_len < count {
            *buf.add(copy_len) = 0;
        }
    }
    if bytes.len() <= count {
        bytes.len() as i32
    } else {
        -1
    }
}

unsafe extern "win64" fn hle_crt_vscprintf(fmt: *const u8, ap: *const u64) -> i32 {
    let Some(fmt_str) = read_cstr(fmt) else {
        return -1;
    };
    let mut idx = 0usize;
    let formatted = format_crt_printf_with_reader(&fmt_str, || {
        if ap.is_null() || (ap as usize) < 0x10000 {
            return None;
        }
        let val = *ap.add(idx);
        idx += 1;
        Some(val)
    });
    formatted.len() as i32
}

unsafe extern "win64" fn hle_crt_vswprintf_s(
    buf: *mut u16,
    count: usize,
    fmt: *const u16,
    ap: *const u64,
) -> i32 {
    if buf.is_null() || count == 0 || fmt.is_null() {
        return -1;
    }
    let Some(fmt_str) = read_wstr(fmt) else {
        *buf = 0;
        return -1;
    };
    let mut idx = 0usize;
    let formatted = format_crt_printf_with_reader(&fmt_str, || {
        if ap.is_null() || (ap as usize) < 0x10000 {
            return None;
        }
        let val = *ap.add(idx);
        idx += 1;
        Some(val)
    });
    let units: Vec<u16> = formatted.encode_utf16().collect();
    if units.len() >= count {
        let copy_len = count.saturating_sub(1);
        ptr::copy_nonoverlapping(units.as_ptr(), buf, copy_len);
        *buf.add(copy_len) = 0;
        return -1;
    }
    ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
    *buf.add(units.len()) = 0;
    units.len() as i32
}

unsafe extern "win64" fn hle_crt_fputc(ch: i32, stream: *mut c_void) -> i32 {
    let byte = [ch as u8];
    if write_crt_stream(stream, &byte) {
        ch & 0xFF
    } else {
        -1
    }
}

unsafe extern "win64" fn hle_crt_fputs(s: *const u8, stream: *mut c_void) -> i32 {
    let Some(txt) = read_cstr(s) else {
        return -1;
    };
    if write_crt_stream(stream, txt.as_bytes()) {
        0
    } else {
        -1
    }
}

unsafe extern "win64" fn hle_crt_fopen(filename: *const u8, mode: *const u8) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let (Some(path), Some(mode_s)) = (read_cstr(filename), read_cstr(mode)) else {
        set_crt_errno(&env, 22);
        return ptr::null_mut();
    };
    match open_crt_fd_by_path(&env, &path, &mode_s) {
        Ok(fd) => {
            set_crt_errno(&env, 0);
            alloc_crt_stream_for_fd(&env, fd)
        }
        Err(e) => {
            set_crt_errno(&env, e);
            ptr::null_mut()
        }
    }
}

unsafe extern "win64" fn hle_crt_wfopen(filename: *const u16, mode: *const u16) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let (Some(path), Some(mode_s)) = (read_wstr(filename), read_wstr(mode)) else {
        set_crt_errno(&env, 22);
        return ptr::null_mut();
    };
    match open_crt_fd_by_path(&env, &path, &mode_s) {
        Ok(fd) => {
            set_crt_errno(&env, 0);
            alloc_crt_stream_for_fd(&env, fd)
        }
        Err(e) => {
            set_crt_errno(&env, e);
            ptr::null_mut()
        }
    }
}

unsafe extern "win64" fn hle_crt_freopen_s(
    p_file: *mut *mut c_void,
    filename: *const u8,
    mode: *const u8,
    old_stream: *mut c_void,
) -> i32 {
    if p_file.is_null() || filename.is_null() || mode.is_null() {
        if !p_file.is_null() {
            *p_file = ptr::null_mut();
        }
        if let Some(env) = LinuxExecEnv::get_env() {
            set_crt_errno(&env, 22);
        }
        return 22;
    }
    *p_file = ptr::null_mut();
    let Some(env) = LinuxExecEnv::get_env() else {
        return 22;
    };
    let (Some(path), Some(mode_s)) = (read_cstr(filename), read_cstr(mode)) else {
        set_crt_errno(&env, 22);
        return 22;
    };
    match open_crt_fd_by_path(&env, &path, &mode_s) {
        Ok(fd) => {
            let new_stream =
                if matches!(fd, 0..=2) && crt_stream_std_fd(&env, old_stream) == Some(fd) {
                    old_stream
                } else {
                    alloc_crt_stream_for_fd(&env, fd)
                };
            if crt_stream_std_fd(&env, old_stream).is_none() && new_stream != old_stream {
                let _ = hle_crt_fclose(old_stream);
            }
            *p_file = new_stream;
            set_crt_errno(&env, 0);
            0
        }
        Err(e) => {
            set_crt_errno(&env, e);
            e
        }
    }
}

unsafe extern "win64" fn hle_crt_fdopen(fd: i32, _mode: *const u8) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    if matches!(fd, 0..=2) {
        return alloc_crt_stream_for_fd(&env, fd);
    }
    let exists = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&fd);
    if !exists {
        set_crt_errno(&env, 9); // EBADF
        return ptr::null_mut();
    }
    set_crt_errno(&env, 0);
    alloc_crt_stream_for_fd(&env, fd)
}

unsafe extern "win64" fn hle_crt_fclose(stream: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if stream.is_null() {
        return -1;
    }
    if let Some(std_fd) = crt_stream_std_fd(&env, stream) {
        match std_fd {
            1 => {
                let _ = std::io::stdout().flush();
            }
            2 => {
                let _ = std::io::stderr().flush();
            }
            _ => {}
        }
        return 0;
    }
    let removed_stream = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(stream as usize));
    let Some(st) = removed_stream else {
        set_crt_errno(&env, 9);
        return -1;
    };
    if st.fd >= 3 {
        let removed_fd = env
            .crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&st.fd);
        if let Some(entry) = removed_fd {
            let mut f = entry
                .file
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = f.file.flush();
            drop(f);
            env.files
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&entry.win_handle);
        }
    }
    0
}

unsafe extern "win64" fn hle_crt_fileno(stream: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if let Some(std_fd) = crt_stream_std_fd(&env, stream) {
        return std_fd;
    }
    if let Some(fd) = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(stream as usize))
        .map(|s| s.fd)
    {
        return fd;
    }
    set_crt_errno(&env, 22);
    -1
}

unsafe extern "win64" fn hle_crt_get_osfhandle(fd: i32) -> isize {
    match fd {
        0 => STD_INPUT_SENTINEL as isize,
        1 => STD_OUTPUT_SENTINEL as isize,
        2 => STD_ERROR_SENTINEL as isize,
        _ => {
            let Some(env) = LinuxExecEnv::get_env() else {
                return -1;
            };
            let handle_opt = env
                .crt_fds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&fd)
                .map(|e| e.win_handle);
            if let Some(h) = handle_opt {
                h as usize as isize
            } else {
                set_crt_errno(&env, 9);
                -1
            }
        }
    }
}

unsafe extern "win64" fn hle_crt_lseeki64(fd: i32, offset: i64, origin: i32) -> i64 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    let Some(file_arc) = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file))
    else {
        set_crt_errno(&env, if matches!(fd, 0..=2) { 29 } else { 9 });
        return -1;
    };
    let mut g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let seek_from = match origin {
        0 => {
            if offset < 0 {
                set_crt_errno(&env, 22);
                return -1;
            }
            SeekFrom::Start(offset as u64)
        }
        1 => {
            let Some(pos) = (g.cursor as i64).checked_add(offset) else {
                set_crt_errno(&env, 22);
                return -1;
            };
            if pos < 0 {
                set_crt_errno(&env, 22);
                return -1;
            }
            SeekFrom::Start(pos as u64)
        }
        2 => SeekFrom::End(offset),
        _ => {
            set_crt_errno(&env, 22);
            return -1;
        }
    };
    match g.file.seek(seek_from) {
        Ok(pos) => {
            g.cursor = pos;
            set_crt_errno(&env, 0);
            pos as i64
        }
        Err(_) => {
            set_crt_errno(&env, 22);
            -1
        }
    }
}

unsafe extern "win64" fn hle_crt_filelengthi64(fd: i32) -> i64 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    let Some(file_arc) = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file))
    else {
        set_crt_errno(&env, 9);
        return -1;
    };
    let g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match g.file.metadata() {
        Ok(m) => m.len() as i64,
        Err(_) => {
            set_crt_errno(&env, 9);
            -1
        }
    }
}

unsafe extern "win64" fn hle_crt_fstat64(fd: i32, buf: *mut CrtStat64) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if buf.is_null() {
        set_crt_errno(&env, 22);
        return -1;
    }
    if matches!(fd, 0..=2) {
        *buf = CrtStat64 {
            st_mode: 0x21B6, // S_IFCHR | 0o666
            st_nlink: 1,
            ..Default::default()
        };
        set_crt_errno(&env, 0);
        return 0;
    }
    let Some(file_arc) = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file))
    else {
        set_crt_errno(&env, 9);
        return -1;
    };
    let g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Ok(meta) = g.file.metadata() else {
        set_crt_errno(&env, 9);
        return -1;
    };
    let st_mode = if meta.is_dir() { 0o040755 } else { 0o100644 };
    *buf = CrtStat64 {
        st_dev: 0,
        st_ino: 0,
        st_mode,
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        st_rdev: 0,
        st_size: meta.len() as i64,
        st_atime: system_time_to_unix_secs(meta.accessed()),
        st_mtime: system_time_to_unix_secs(meta.modified()),
        st_ctime: system_time_to_unix_secs(meta.created().or_else(|_| meta.modified())),
    };
    set_crt_errno(&env, 0);
    0
}

unsafe extern "win64" fn hle_crt_fread(
    ptr_out: *mut u8,
    size: usize,
    nmemb: usize,
    stream: *mut c_void,
) -> usize {
    if ptr_out.is_null() || size == 0 || nmemb == 0 {
        return 0;
    }
    let Some(total) = size.checked_mul(nmemb) else {
        return 0;
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let dst = std::slice::from_raw_parts_mut(ptr_out, total);
    let read_bytes = read_crt_stream(&env, stream, dst);
    read_bytes / size
}

unsafe extern "win64" fn hle_crt_fgetc(stream: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    let mut byte = [0u8; 1];
    if read_crt_stream(&env, stream, &mut byte) == 1 {
        i32::from(byte[0])
    } else {
        -1
    }
}

unsafe extern "win64" fn hle_crt_ungetc(ch: i32, stream: *mut c_void) -> i32 {
    if ch == -1 {
        return -1;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    let mut streams = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(st) = streams.get_mut(&(stream as usize)) {
        st.unget_buf.push(ch as u8);
        st.eof = false;
        ch & 0xFF
    } else {
        -1
    }
}

unsafe extern "win64" fn hle_crt_fgetwc(stream: *mut c_void) -> u16 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0xFFFF;
    };
    let mut b0 = [0u8; 1];
    if read_crt_stream(&env, stream, &mut b0) != 1 {
        return 0xFFFF;
    }
    if b0[0] < 0x80 {
        return u16::from(b0[0]);
    }
    let expected = if (b0[0] & 0xE0) == 0xC0 {
        2
    } else if (b0[0] & 0xF0) == 0xE0 {
        3
    } else {
        return u16::from(b0[0]);
    };
    let mut seq = [b0[0], 0, 0];
    let extra = read_crt_stream(&env, stream, &mut seq[1..expected]);
    if extra + 1 == expected {
        if let Ok(s) = std::str::from_utf8(&seq[..expected]) {
            if let Some(ch) = s.chars().next() {
                return ch as u16;
            }
        }
    }
    u16::from(b0[0])
}

unsafe extern "win64" fn hle_crt_fputwc(wc: u16, stream: *mut c_void) -> u16 {
    let Some(ch) = char::from_u32(u32::from(wc)) else {
        return 0xFFFF;
    };
    let mut buf = [0u8; 4];
    let encoded = ch.encode_utf8(&mut buf);
    if write_crt_stream(stream, encoded.as_bytes()) {
        wc
    } else {
        0xFFFF
    }
}

unsafe extern "win64" fn hle_crt_ungetwc(wc: u16, stream: *mut c_void) -> u16 {
    if wc == 0xFFFF {
        return 0xFFFF;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0xFFFF;
    };
    let Some(ch) = char::from_u32(u32::from(wc)) else {
        return 0xFFFF;
    };
    let mut buf = [0u8; 4];
    let bytes = ch.encode_utf8(&mut buf).as_bytes();
    let mut streams = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(st) = streams.get_mut(&(stream as usize)) {
        for &b in bytes.iter().rev() {
            st.unget_buf.push(b);
        }
        st.eof = false;
        wc
    } else {
        0xFFFF
    }
}

unsafe extern "win64" fn hle_crt_fgetpos(stream: *mut c_void, pos: *mut i64) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if stream.is_null() || pos.is_null() {
        set_crt_errno(&env, 22);
        return -1;
    }
    if crt_stream_std_fd(&env, stream).is_some() {
        *pos = 0;
        return 0;
    }
    let (fd, unget_len) = {
        let streams = env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(st) = streams.get(&(stream as usize)) else {
            set_crt_errno(&env, 9);
            return -1;
        };
        (st.fd, st.unget_buf.len() as i64)
    };
    let Some(file_arc) = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file))
    else {
        set_crt_errno(&env, 9);
        return -1;
    };
    let g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *pos = (g.cursor as i64).saturating_sub(unget_len).max(0);
    set_crt_errno(&env, 0);
    0
}

unsafe extern "win64" fn hle_crt_fsetpos(stream: *mut c_void, pos: *const i64) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if stream.is_null() || pos.is_null() {
        set_crt_errno(&env, 22);
        return -1;
    }
    let target = *pos;
    if target < 0 {
        set_crt_errno(&env, 22);
        return -1;
    }
    let fd = {
        let mut streams = env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(st) = streams.get_mut(&(stream as usize)) else {
            set_crt_errno(&env, 9);
            return -1;
        };
        st.unget_buf.clear();
        st.eof = false;
        st.fd
    };
    let Some(file_arc) = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file))
    else {
        set_crt_errno(&env, 9);
        return -1;
    };
    let mut g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match g.file.seek(SeekFrom::Start(target as u64)) {
        Ok(new_pos) => {
            g.cursor = new_pos;
            set_crt_errno(&env, 0);
            0
        }
        Err(_) => {
            set_crt_errno(&env, 22);
            -1
        }
    }
}

unsafe extern "win64" fn hle_crt_setvbuf(
    stream: *mut c_void,
    _buffer: *mut u8,
    _mode: i32,
    _size: usize,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if stream.is_null() {
        return -1;
    }
    if crt_stream_std_fd(&env, stream).is_some()
        || env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&(stream as usize))
    {
        0
    } else {
        -1
    }
}

unsafe extern "win64" fn hle_crt_write(fd: i32, buf: *const u8, count: u32) -> i32 {
    if buf.is_null() {
        return -1;
    }
    let slice = std::slice::from_raw_parts(buf, count as usize);
    match fd {
        1 => {
            if std::io::stdout().write_all(slice).is_ok() {
                count as i32
            } else {
                -1
            }
        }
        2 => {
            if std::io::stderr().write_all(slice).is_ok() {
                count as i32
            } else {
                -1
            }
        }
        _ => {
            let Some(env) = LinuxExecEnv::get_env() else {
                return -1;
            };
            let Some(file_arc) = env
                .crt_fds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&fd)
                .map(|e| Arc::clone(&e.file))
            else {
                set_crt_errno(&env, 9);
                return -1;
            };
            let mut g = file_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cur = g.cursor;
            if g.file.seek(SeekFrom::Start(cur)).is_err() {
                set_crt_errno(&env, 9);
                return -1;
            }
            match g.file.write(slice) {
                Ok(n) => {
                    g.cursor = cur.saturating_add(n as u64);
                    n as i32
                }
                Err(_) => {
                    set_crt_errno(&env, 22);
                    -1
                }
            }
        }
    }
}

unsafe extern "win64" fn hle_crt_read(fd: i32, buf: *mut u8, count: u32) -> i32 {
    if fd == 0 {
        return 0;
    }
    if buf.is_null() {
        return -1;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    let Some(file_arc) = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file))
    else {
        set_crt_errno(&env, 9);
        return -1;
    };
    let mut g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cur = g.cursor;
    if g.file.seek(SeekFrom::Start(cur)).is_err() {
        set_crt_errno(&env, 9);
        return -1;
    }
    let dst = std::slice::from_raw_parts_mut(buf, count as usize);
    match g.file.read(dst) {
        Ok(n) => {
            g.cursor = cur.saturating_add(n as u64);
            n as i32
        }
        Err(_) => {
            set_crt_errno(&env, 22);
            -1
        }
    }
}

unsafe extern "win64" fn hle_crt_lc_codepage_func() -> u32 {
    0 // "C" locale
}

unsafe extern "win64" fn hle_crt_mb_cur_max_func() -> i32 {
    1
}

unsafe extern "win64" fn hle_crt_ismbblead(_c: u32) -> i32 {
    0
}

unsafe extern "win64" fn hle_crt_localeconv() -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.crt_data.lconv_buf.as_ptr() as *mut c_void
}

unsafe extern "win64" fn hle_crt_strdup(s: *const u8) -> *mut u8 {
    if s.is_null() {
        return ptr::null_mut();
    }
    let len = hle_crt_strlen(s);
    let out = hle_crt_malloc(len + 1).cast::<u8>();
    if !out.is_null() {
        ptr::copy_nonoverlapping(s, out, len + 1);
    }
    out
}

unsafe extern "win64" fn hle_crt_memchr(s: *const u8, c: i32, n: usize) -> *mut u8 {
    if s.is_null() || n == 0 {
        return ptr::null_mut();
    }
    let target = c as u8;
    for i in 0..n {
        let p = s.add(i);
        if *p == target {
            return p.cast_mut();
        }
    }
    ptr::null_mut()
}

unsafe extern "win64" fn hle_crt_strchr(s: *const u8, c: i32) -> *mut u8 {
    if s.is_null() {
        return ptr::null_mut();
    }
    let target = c as u8;
    let mut i = 0usize;
    loop {
        let p = s.add(i);
        let b = *p;
        if b == target {
            return p.cast_mut();
        }
        if b == 0 {
            return ptr::null_mut();
        }
        i += 1;
    }
}

unsafe extern "win64" fn hle_crt_wcsrchr(s: *const u16, c: u16) -> *mut u16 {
    if s.is_null() {
        return ptr::null_mut();
    }
    let mut last: *mut u16 = ptr::null_mut();
    let mut i = 0usize;
    loop {
        let p = s.add(i);
        let ch = *p;
        if ch == c {
            last = p.cast_mut();
        }
        if ch == 0 {
            return last;
        }
        i += 1;
    }
}

unsafe extern "win64" fn hle_crt_wcsnicmp(a: *const u16, b: *const u16, n: usize) -> i32 {
    if n == 0 {
        return 0;
    }
    let lower_w = |u: u16| -> u16 {
        if (b'A' as u16..=b'Z' as u16).contains(&u) {
            u + 32
        } else {
            u
        }
    };
    for i in 0..n {
        let ca = lower_w(*a.add(i));
        let cb = lower_w(*b.add(i));
        if ca != cb || ca == 0 {
            return i32::from(ca != 0 && ca > cb) - i32::from(ca < cb);
        }
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CrtTm {
    tm_sec: i32,
    tm_min: i32,
    tm_hour: i32,
    tm_mday: i32,
    tm_mon: i32,
    tm_year: i32,
    tm_wday: i32,
    tm_yday: i32,
    tm_isdst: i32,
}

static C_LOCALE_C_STR: [u8; 2] = *b"C\0";

unsafe extern "win64" fn hle_crt_setlocale(_category: i32, locale: *const u8) -> *const u8 {
    if locale.is_null() {
        return C_LOCALE_C_STR.as_ptr();
    }
    let Some(name) = read_cstr(locale) else {
        return C_LOCALE_C_STR.as_ptr();
    };
    if name.is_empty()
        || name.eq_ignore_ascii_case("C")
        || name.eq_ignore_ascii_case("POSIX")
        || name.eq_ignore_ascii_case("C.UTF-8")
    {
        C_LOCALE_C_STR.as_ptr()
    } else {
        ptr::null()
    }
}

unsafe extern "win64" fn hle_crt_towlower(c: u16) -> u16 {
    if c == 0xFFFF {
        return 0xFFFF;
    }
    if let Some(ch) = char::from_u32(u32::from(c)) {
        let mut lower = ch.to_lowercase();
        if let (Some(first), None) = (lower.next(), lower.next()) {
            if u32::from(first) <= u32::from(u16::MAX) {
                return first as u16;
            }
        }
    }
    c
}

unsafe extern "win64" fn hle_crt_towupper(c: u16) -> u16 {
    if c == 0xFFFF {
        return 0xFFFF;
    }
    if let Some(ch) = char::from_u32(u32::from(c)) {
        let mut upper = ch.to_uppercase();
        if let (Some(first), None) = (upper.next(), upper.next()) {
            if u32::from(first) <= u32::from(u16::MAX) {
                return first as u16;
            }
        }
    }
    c
}

unsafe extern "win64" fn hle_crt_iswctype(c: u16, desc: u16) -> i32 {
    if c == 0xFFFF {
        return 0;
    }
    let Some(ch) = char::from_u32(u32::from(c)) else {
        return 0;
    };
    let mut flags = 0u16;
    if ch.is_uppercase() {
        flags |= 0x0001; // _UPPER
    }
    if ch.is_lowercase() {
        flags |= 0x0002; // _LOWER
    }
    if ch.is_alphabetic() {
        flags |= 0x0100; // _ALPHA bit beyond _UPPER|_LOWER
    }
    if ch.is_ascii_digit() {
        flags |= 0x0004; // _DIGIT
    }
    if matches!(c, 0x09..=0x0D | 0x20) || ch.is_whitespace() {
        flags |= 0x0008; // _SPACE
    }
    if ch.is_ascii_punctuation() {
        flags |= 0x0010; // _PUNCT
    }
    if ch.is_control() {
        flags |= 0x0020; // _CONTROL
    }
    if matches!(c, 0x09 | 0x20) {
        flags |= 0x0040; // _BLANK
    }
    if ch.is_ascii_hexdigit() {
        flags |= 0x0080; // _HEX
    }
    i32::from((flags & desc) != 0)
}

unsafe extern "win64" fn hle_crt_strxfrm(dst: *mut u8, src: *const u8, max_count: usize) -> usize {
    if src.is_null() {
        return 0;
    }
    let len = hle_crt_strlen(src);
    if !dst.is_null() && max_count > 0 {
        let copy_len = len.min(max_count - 1);
        ptr::copy_nonoverlapping(src, dst, copy_len);
        *dst.add(copy_len) = 0;
    }
    len
}

unsafe extern "win64" fn hle_crt_wcsxfrm(
    dst: *mut u16,
    src: *const u16,
    max_count: usize,
) -> usize {
    if src.is_null() {
        return 0;
    }
    let len = hle_crt_wcslen(src);
    if !dst.is_null() && max_count > 0 {
        let copy_len = len.min(max_count - 1);
        ptr::copy_nonoverlapping(src, dst, copy_len);
        *dst.add(copy_len) = 0;
    }
    len
}

fn format_strftime_c(fmt: &str, tm: &CrtTm) -> String {
    use std::fmt::Write as _;
    const WDAYS_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const WDAYS_LONG: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    const MON_SHORT: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const MON_LONG: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let year = 1900i32.saturating_add(tm.tm_year);
    let mon_idx = (tm.tm_mon as usize).min(11);
    let wday_idx = (tm.tm_wday as usize).min(6);
    let hour24 = tm.tm_hour.clamp(0, 23);
    let hour12 = match hour24 % 12 {
        0 => 12,
        h => h,
    };
    let mut out = String::with_capacity(fmt.len());
    let mut chars = fmt.chars();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        let Some(mut spec) = chars.next() else {
            out.push('%');
            break;
        };
        if matches!(spec, 'E' | 'O' | '#') {
            if let Some(next_spec) = chars.next() {
                spec = next_spec;
            }
        }
        match spec {
            '%' => out.push('%'),
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'a' => out.push_str(WDAYS_SHORT[wday_idx]),
            'A' => out.push_str(WDAYS_LONG[wday_idx]),
            'b' | 'h' => out.push_str(MON_SHORT[mon_idx]),
            'B' => out.push_str(MON_LONG[mon_idx]),
            'Y' => {
                let _ = write!(out, "{year:04}");
            }
            'y' => {
                let _ = write!(out, "{:02}", year.rem_euclid(100));
            }
            'm' => {
                let _ = write!(out, "{:02}", tm.tm_mon.clamp(0, 11) + 1);
            }
            'd' => {
                let _ = write!(out, "{:02}", tm.tm_mday.clamp(1, 31));
            }
            'e' => {
                let _ = write!(out, "{:2}", tm.tm_mday.clamp(1, 31));
            }
            'H' => {
                let _ = write!(out, "{hour24:02}");
            }
            'I' => {
                let _ = write!(out, "{hour12:02}");
            }
            'M' => {
                let _ = write!(out, "{:02}", tm.tm_min.clamp(0, 59));
            }
            'S' => {
                let _ = write!(out, "{:02}", tm.tm_sec.clamp(0, 60));
            }
            'p' => out.push_str(if hour24 < 12 { "AM" } else { "PM" }),
            'j' => {
                let _ = write!(out, "{:03}", tm.tm_yday.clamp(0, 365) + 1);
            }
            'w' => {
                let _ = write!(out, "{wday_idx}");
            }
            'u' => {
                let _ = write!(out, "{}", if wday_idx == 0 { 7 } else { wday_idx });
            }
            'U' => {
                let _ = write!(out, "{:02}", (tm.tm_yday + 7 - wday_idx as i32).max(0) / 7);
            }
            'W' => {
                let mon_wday = if wday_idx == 0 { 6 } else { wday_idx - 1 };
                let _ = write!(out, "{:02}", (tm.tm_yday + 7 - mon_wday as i32).max(0) / 7);
            }
            'F' => {
                let _ = write!(
                    out,
                    "{year:04}-{:02}-{:02}",
                    tm.tm_mon.clamp(0, 11) + 1,
                    tm.tm_mday.clamp(1, 31)
                );
            }
            'T' | 'X' => {
                let _ = write!(
                    out,
                    "{hour24:02}:{:02}:{:02}",
                    tm.tm_min.clamp(0, 59),
                    tm.tm_sec.clamp(0, 60)
                );
            }
            'R' => {
                let _ = write!(out, "{hour24:02}:{:02}", tm.tm_min.clamp(0, 59));
            }
            'x' => {
                let _ = write!(
                    out,
                    "{:02}/{:02}/{:02}",
                    tm.tm_mon.clamp(0, 11) + 1,
                    tm.tm_mday.clamp(1, 31),
                    year.rem_euclid(100)
                );
            }
            'c' => {
                let _ = write!(
                    out,
                    "{} {} {:2} {hour24:02}:{:02}:{:02} {year:04}",
                    WDAYS_SHORT[wday_idx],
                    MON_SHORT[mon_idx],
                    tm.tm_mday.clamp(1, 31),
                    tm.tm_min.clamp(0, 59),
                    tm.tm_sec.clamp(0, 60)
                );
            }
            'Z' => out.push_str("UTC"),
            'z' => out.push_str("+0000"),
            other => {
                out.push('%');
                out.push(other);
            }
        }
    }
    out
}

unsafe extern "win64" fn hle_crt_strftime(
    dst: *mut u8,
    max_size: usize,
    fmt: *const u8,
    tm_ptr: *const CrtTm,
) -> usize {
    if dst.is_null() || max_size == 0 || fmt.is_null() || tm_ptr.is_null() {
        return 0;
    }
    let fmt_str = read_cstr(fmt).unwrap_or_default();
    let tm = ptr::read_unaligned(tm_ptr);
    let rendered = format_strftime_c(&fmt_str, &tm);
    let bytes = rendered.as_bytes();
    if bytes.len() >= max_size {
        *dst = 0;
        return 0;
    }
    ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
    *dst.add(bytes.len()) = 0;
    bytes.len()
}

unsafe extern "win64" fn hle_crt_wcsftime(
    dst: *mut u16,
    max_size: usize,
    fmt: *const u16,
    tm_ptr: *const CrtTm,
) -> usize {
    if dst.is_null() || max_size == 0 || fmt.is_null() || tm_ptr.is_null() {
        return 0;
    }
    let fmt_str = read_wstr(fmt).unwrap_or_default();
    let tm = ptr::read_unaligned(tm_ptr);
    let rendered = format_strftime_c(&fmt_str, &tm);
    let units: Vec<u16> = rendered.encode_utf16().collect();
    if units.len() >= max_size {
        *dst = 0;
        return 0;
    }
    ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len());
    *dst.add(units.len()) = 0;
    units.len()
}

unsafe extern "win64" fn hle_crt_strtoul(
    nptr: *const u8,
    endptr: *mut *const u8,
    base: i32,
) -> u32 {
    if nptr.is_null() {
        if !endptr.is_null() {
            *endptr = nptr;
        }
        return 0;
    }
    let mut i = 0usize;
    while matches!(*nptr.add(i), b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
        i += 1;
    }
    let mut neg = false;
    if *nptr.add(i) == b'-' {
        neg = true;
        i += 1;
    } else if *nptr.add(i) == b'+' {
        i += 1;
    }
    let mut radix = base;
    if radix == 0 {
        if *nptr.add(i) == b'0' {
            if matches!(*nptr.add(i + 1), b'x' | b'X') {
                radix = 16;
                i += 2;
            } else {
                radix = 8;
            }
        } else {
            radix = 10;
        }
    } else if radix == 16 && *nptr.add(i) == b'0' && matches!(*nptr.add(i + 1), b'x' | b'X') {
        i += 2;
    }
    if !(2..=36).contains(&radix) {
        if !endptr.is_null() {
            *endptr = nptr;
        }
        return 0;
    }
    let mut val = 0u64;
    let mut any = false;
    loop {
        let ch = *nptr.add(i);
        let d = match ch {
            b'0'..=b'9' => i32::from(ch - b'0'),
            b'a'..=b'z' => i32::from(ch - b'a') + 10,
            b'A'..=b'Z' => i32::from(ch - b'A') + 10,
            _ => break,
        };
        if d >= radix {
            break;
        }
        any = true;
        val = val
            .saturating_mul(radix as u64)
            .saturating_add(d as u64)
            .min(u64::from(u32::MAX));
        i += 1;
    }
    if !endptr.is_null() {
        *endptr = if any { nptr.add(i) } else { nptr };
    }
    let res = val as u32;
    if neg {
        res.wrapping_neg()
    } else {
        res
    }
}

unsafe extern "win64" fn hle_crt_strerror(errnum: i32) -> *const u8 {
    let msg: &'static [u8] = match errnum {
        0 => b"No error\0",
        2 => b"No such file or directory\0",
        12 => b"Not enough space\0",
        13 => b"Permission denied\0",
        22 => b"Invalid argument\0",
        34 => b"Result too large\0",
        _ => b"Unknown error\0",
    };
    msg.as_ptr()
}

unsafe extern "win64" fn hle_crt_getenv(name: *const u8) -> *const u8 {
    let Some(key) = read_cstr(name) else {
        return ptr::null();
    };
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null();
    };
    let val = env
        .sys_services
        .get_environment_variable(&key, false, &env.recorder)
        .or_else(|| std::env::var(&key).ok());
    let Some(v) = val else {
        return ptr::null();
    };
    let mut cache = env
        .getenv_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = cache.entry(key).or_insert_with(|| {
        let mut bytes = v.into_bytes();
        bytes.push(0);
        Pin::new(bytes.into_boxed_slice())
    });
    entry.as_ptr()
}

unsafe extern "win64" fn hle_crt_beginthreadex(
    security: *mut c_void,
    stack_size: u32,
    start_address: *const c_void,
    arglist: *mut c_void,
    initflag: u32,
    thrdaddr: *mut u32,
) -> usize {
    hle_create_thread(
        security,
        stack_size as usize,
        start_address,
        arglist,
        initflag,
        thrdaddr,
    ) as usize
}

unsafe extern "win64" fn hle_crt_endthreadex(retval: u32) -> ! {
    hle_exit_thread(retval)
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "win64" fn hle_crt_setjmp(_buf: *mut u8, _frame: *mut c_void) -> i32 {
    core::arch::naked_asm!(
        "mov [rcx + 0x00], rdx",
        "mov [rcx + 0x08], rbx",
        "lea rax, [rsp + 8]",
        "mov [rcx + 0x10], rax",
        "mov [rcx + 0x18], rbp",
        "mov [rcx + 0x20], rsi",
        "mov [rcx + 0x28], rdi",
        "mov [rcx + 0x30], r12",
        "mov [rcx + 0x38], r13",
        "mov [rcx + 0x40], r14",
        "mov [rcx + 0x48], r15",
        "mov rax, [rsp]",
        "mov [rcx + 0x50], rax",
        "stmxcsr dword ptr [rcx + 0x58]",
        "movdqu [rcx + 0x60], xmm6",
        "movdqu [rcx + 0x70], xmm7",
        "movdqu [rcx + 0x80], xmm8",
        "movdqu [rcx + 0x90], xmm9",
        "movdqu [rcx + 0xA0], xmm10",
        "movdqu [rcx + 0xB0], xmm11",
        "movdqu [rcx + 0xC0], xmm12",
        "movdqu [rcx + 0xD0], xmm13",
        "movdqu [rcx + 0xE0], xmm14",
        "movdqu [rcx + 0xF0], xmm15",
        "xor eax, eax",
        "ret",
    );
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "win64" fn hle_crt_setjmp(_buf: *mut u8, _frame: *mut c_void) -> i32 {
    0
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "win64" fn hle_crt_longjmp(_buf: *const u8, _val: i32) -> ! {
    core::arch::naked_asm!(
        "mov rbx, [rcx + 0x08]",
        "mov rsp, [rcx + 0x10]",
        "mov rbp, [rcx + 0x18]",
        "mov rsi, [rcx + 0x20]",
        "mov rdi, [rcx + 0x28]",
        "mov r12, [rcx + 0x30]",
        "mov r13, [rcx + 0x38]",
        "mov r14, [rcx + 0x40]",
        "mov r15, [rcx + 0x48]",
        "ldmxcsr dword ptr [rcx + 0x58]",
        "movdqu xmm6, [rcx + 0x60]",
        "movdqu xmm7, [rcx + 0x70]",
        "movdqu xmm8, [rcx + 0x80]",
        "movdqu xmm9, [rcx + 0x90]",
        "movdqu xmm10, [rcx + 0xA0]",
        "movdqu xmm11, [rcx + 0xB0]",
        "movdqu xmm12, [rcx + 0xC0]",
        "movdqu xmm13, [rcx + 0xD0]",
        "movdqu xmm14, [rcx + 0xE0]",
        "movdqu xmm15, [rcx + 0xF0]",
        "mov eax, edx",
        "test eax, eax",
        "jnz 2f",
        "mov eax, 1",
        "2:",
        "jmp qword ptr [rcx + 0x50]",
    );
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "win64" fn hle_crt_longjmp(_buf: *const u8, val: i32) -> ! {
    exit_current_guest_thread(val.max(1) as u32)
}

unsafe extern "win64" fn hle_advapi_reg_open_not_found(
    _hkey: *mut c_void,
    _sub: *const c_void,
    _opts: u32,
    _sam: u32,
    out_hkey: *mut *mut c_void,
) -> i32 {
    if !out_hkey.is_null() {
        *out_hkey = ptr::null_mut();
    }
    ERROR_FILE_NOT_FOUND as i32
}

unsafe extern "win64" fn hle_advapi_reg_query_not_found(
    _hkey: *mut c_void,
    _val: *const c_void,
    _res: *mut u32,
    _ty: *mut u32,
    _data: *mut u8,
    _cb: *mut u32,
) -> i32 {
    ERROR_FILE_NOT_FOUND as i32
}

unsafe extern "win64" fn hle_advapi_reg_close(_hkey: *mut c_void) -> i32 {
    0
}

unsafe extern "win64" fn hle_advapi_allocate_luid(luid: *mut u64) -> i32 {
    if luid.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let val = if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "advapi32.dll",
            "AllocateLocallyUniqueId",
            HleCallDisposition::Handled,
        );
        env.next_luid_seq.fetch_add(1, Ordering::Relaxed)
    } else {
        1
    };
    *luid = val;
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_ole_co_init_ex(_pv: *mut c_void, _coinit: u32) -> i32 {
    al_hle::S_OK
}

unsafe extern "win64" fn hle_ole_co_init(_pv: *mut c_void) -> i32 {
    al_hle::S_OK
}

unsafe extern "win64" fn hle_ole_co_uninit() {}

unsafe extern "win64" fn hle_ole_co_task_mem_alloc(cb: usize) -> *mut c_void {
    let ctx = al_hle::win64_os_ext::default_os_ext();
    let env = LinuxExecEnv::get_env();
    ctx.com
        .task_mem_alloc(cb, env.as_ref().map(|e| &e.recorder))
}

unsafe extern "win64" fn hle_ole_co_task_mem_realloc(pv: *mut c_void, cb: usize) -> *mut c_void {
    let ctx = al_hle::win64_os_ext::default_os_ext();
    let env = LinuxExecEnv::get_env();
    ctx.com
        .task_mem_realloc(pv, cb, env.as_ref().map(|e| &e.recorder))
}

unsafe extern "win64" fn hle_ole_co_task_mem_free(pv: *mut c_void) {
    if pv.is_null() {
        return;
    }
    let ctx = al_hle::win64_os_ext::default_os_ext();
    if ctx.com.is_tracked_ptr(pv) {
        let env = LinuxExecEnv::get_env();
        ctx.com.task_mem_free(pv, env.as_ref().map(|e| &e.recorder));
        return;
    }
    hle_crt_free(pv);
}

unsafe extern "win64" fn hle_ole_co_create_instance(
    _rclsid: *const c_void,
    p_unk_outer: *mut c_void,
    _dw_cls_context: u32,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return al_hle::E_POINTER;
    }
    *ppv = ptr::null_mut();
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("ole32.dll", "CoCreateInstance", HleCallDisposition::Handled);
    }
    if !p_unk_outer.is_null() {
        return 0x8004_0110u32 as i32; // CLASS_E_NOAGGREGATION
    }
    0x8004_0154u32 as i32 // REGDB_E_CLASSNOTREG
}

unsafe extern "win64" fn hle_shell_command_line_to_argv_w(
    cmd_w: *const u16,
    p_num_args: *mut i32,
) -> *mut *mut u16 {
    let raw = read_wstr(cmd_w).unwrap_or_default();
    let args = super::parse_guest_args_string(&raw);
    let count = args.len().max(1);
    let wide_args: Vec<Vec<u16>> = if args.is_empty() {
        vec![to_wide_z("guest.exe")]
    } else {
        args.into_iter().map(|s| to_wide_z(&s)).collect()
    };
    let ptr_bytes = (count + 1) * std::mem::size_of::<usize>();
    let str_units: usize = wide_args.iter().map(Vec::len).sum();
    let total_bytes = ptr_bytes + str_units * 2;
    let buf = hle_local_alloc(0x40, total_bytes).cast::<u8>();
    if buf.is_null() {
        if !p_num_args.is_null() {
            *p_num_args = 0;
        }
        return ptr::null_mut();
    }
    let ptr_table = buf.cast::<*mut u16>();
    let mut str_cur = buf.add(ptr_bytes).cast::<u16>();
    for (idx, w) in wide_args.iter().enumerate() {
        ptr::copy_nonoverlapping(w.as_ptr(), str_cur, w.len());
        *ptr_table.add(idx) = str_cur;
        str_cur = str_cur.add(w.len());
    }
    *ptr_table.add(count) = ptr::null_mut();
    if !p_num_args.is_null() {
        *p_num_args = count as i32;
    }
    ptr_table
}

// ---- Symbol Table Dispatch ----

fn hle_crt_data_addr_for(env: &LinuxExecEnv, sym_name: &str) -> Option<u64> {
    let ptr: usize = match sym_name {
        "_commode" => (&raw const *env.crt_data.commode) as usize,
        "_fmode" => (&raw const *env.crt_data.fmode) as usize,
        "_acmdln" => (&raw const *env.crt_data.acmdln) as usize,
        "_wcmdln" => (&raw const *env.crt_data.wcmdln) as usize,
        "__argc" => (&raw const *env.crt_data.argc) as usize,
        "__argv" => (&raw const *env.crt_data.argv) as usize,
        "__wargv" => (&raw const *env.crt_data.wargv) as usize,
        "_pgmptr" => (&raw const *env.crt_data.pgmptr) as usize,
        "_wpgmptr" => (&raw const *env.crt_data.wpgmptr) as usize,
        "_environ" | "__initenv" => (&raw const *env.crt_data.environ) as usize,
        "_wenviron" => (&raw const *env.crt_data.wenviron) as usize,
        "_iob" => env.crt_data.iob.as_ptr() as usize,
        "_daylight" => (&raw const *env.crt_data.daylight) as usize,
        "_dstbias" => (&raw const *env.crt_data.dstbias) as usize,
        "_timezone" => (&raw const *env.crt_data.timezone) as usize,
        "_tzname" => env.crt_data.tzname.as_ptr() as usize,
        _ => return None,
    };
    Some(ptr as u64)
}

fn hle_target_addr_for(_env: &LinuxExecEnv, canonical_dll: &str, sym_name: &str) -> Option<u64> {
    hle_target_addr_for_symbol(canonical_dll, sym_name)
}

fn hle_target_addr_for_symbol(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleA") => {
            hle_get_module_handle_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleW") => {
            hle_get_module_handle_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleExA") => {
            hle_get_module_handle_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleExW") => {
            hle_get_module_handle_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetModuleFileNameA") => {
            hle_get_module_file_name_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetModuleFileNameW") => {
            hle_get_module_file_name_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LoadLibraryA") => {
            hle_load_library_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LoadLibraryW") => {
            hle_load_library_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LoadLibraryExA") => {
            hle_load_library_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LoadLibraryExW") => {
            hle_load_library_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FreeLibrary") => {
            hle_free_library as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetProcAddress") => {
            hle_get_proc_address as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCommandLineA") => {
            hle_get_command_line_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCommandLineW") => {
            hle_get_command_line_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetEnvironmentVariableA") => {
            hle_get_environment_variable_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetEnvironmentVariableW") => {
            hle_get_environment_variable_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetEnvironmentVariableA") => {
            hle_set_environment_variable_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetEnvironmentVariableW") => {
            hle_set_environment_variable_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetEnvironmentStringsW") => {
            hle_get_environment_strings_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FreeEnvironmentStringsW") => {
            hle_free_environment_strings_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetEnvironmentStrings" | "GetEnvironmentStringsA") => {
            hle_get_environment_strings_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FreeEnvironmentStringsA") => {
            hle_free_environment_strings_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetLastError")
        | ("ntdll.dll", "RtlGetLastWin32Error") => hle_get_last_error as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "SetLastError")
        | ("ntdll.dll", "RtlSetLastWin32Error") => hle_set_last_error as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentProcess") => {
            hle_get_current_process as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentProcessId") => {
            hle_get_current_process_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentThread") => {
            hle_get_current_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentThreadId") => {
            hle_get_current_thread_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ExitProcess") => {
            hle_exit_process as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TerminateProcess") => {
            hle_terminate_process as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ExitThread") => hle_exit_thread as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "OpenProcess") => {
            hle_open_process as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetHandleInformation") => {
            hle_get_handle_information as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetProcessAffinityMask") => {
            hle_get_process_affinity_mask as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetProcessAffinityMask") => {
            hle_set_process_affinity_mask as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetStartupInfoA") => {
            hle_get_startup_info_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetStartupInfoW") => {
            hle_get_startup_info_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateThread") => {
            hle_create_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SuspendThread") => {
            hle_suspend_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ResumeThread") => {
            hle_resume_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetThreadPriority") => {
            hle_get_thread_priority as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadPriority") => {
            hle_set_thread_priority as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetThreadContext") => {
            hle_get_thread_context as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadContext") => {
            hle_set_thread_context as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "IsDBCSLeadByteEx") => {
            hle_is_dbcs_lead_byte_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetThreadId") => {
            hle_get_thread_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetExitCodeThread") => {
            hle_get_exit_code_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateEventW") => {
            hle_create_event_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateEventA") => {
            hle_create_event_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetEvent") => hle_set_event as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "ResetEvent") => hle_reset_event as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "CreateMutexW") => {
            hle_create_mutex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateMutexA") => {
            hle_create_mutex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateMutexExW") => {
            hle_create_mutex_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateMutexExA") => {
            hle_create_mutex_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "OpenMutexW") => hle_open_mutex_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "OpenMutexA") => hle_open_mutex_a as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "ReleaseMutex") => {
            hle_release_mutex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitializeSListHead")
        | ("ntdll.dll", "RtlInitializeSListHead") => {
            hle_initialize_slist_head as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InterlockedPushEntrySList")
        | ("ntdll.dll", "RtlInterlockedPushEntrySList") => {
            hle_interlocked_push_entry_slist as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InterlockedPopEntrySList")
        | ("ntdll.dll", "RtlInterlockedPopEntrySList") => {
            hle_interlocked_pop_entry_slist as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InterlockedFlushSList")
        | ("ntdll.dll", "RtlInterlockedFlushSList") => {
            hle_interlocked_flush_slist as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueryDepthSList")
        | ("ntdll.dll", "RtlQueryDepthSList") => hle_query_depth_slist as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "lstrlenW") => hle_lstrlen_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "lstrlenA") => hle_lstrlen_a as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "CreateSemaphoreW") => {
            hle_create_semaphore_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateSemaphoreA") => {
            hle_create_semaphore_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateSemaphoreExW") => {
            hle_create_semaphore_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReleaseSemaphore") => {
            hle_release_semaphore as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateWaitableTimerExW") => {
            hle_create_waitable_timer_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateWaitableTimerW") => {
            hle_create_waitable_timer_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetWaitableTimerEx") => {
            hle_set_waitable_timer_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetWaitableTimer") => {
            hle_set_waitable_timer as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CancelWaitableTimer") => {
            hle_cancel_waitable_timer as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WaitForSingleObject" | "WaitForSingleObjectEx") => {
            hle_wait_for_single_object as *const () as usize
        }
        (
            "kernel32.dll" | "kernelbase.dll",
            "WaitForMultipleObjects" | "WaitForMultipleObjectsEx",
        ) => hle_wait_for_multiple_objects as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "InitializeSRWLock")
        | ("ntdll.dll", "RtlInitializeSRWLock") => hle_initialize_srw_lock as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "AcquireSRWLockExclusive")
        | ("ntdll.dll", "RtlAcquireSRWLockExclusive") => {
            hle_acquire_srw_lock_exclusive as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TryAcquireSRWLockExclusive")
        | ("ntdll.dll", "RtlTryAcquireSRWLockExclusive") => {
            hle_try_acquire_srw_lock_exclusive as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReleaseSRWLockExclusive")
        | ("ntdll.dll", "RtlReleaseSRWLockExclusive") => {
            hle_release_srw_lock_exclusive as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "AcquireSRWLockShared")
        | ("ntdll.dll", "RtlAcquireSRWLockShared") => {
            hle_acquire_srw_lock_shared as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TryAcquireSRWLockShared")
        | ("ntdll.dll", "RtlTryAcquireSRWLockShared") => {
            hle_try_acquire_srw_lock_shared as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReleaseSRWLockShared")
        | ("ntdll.dll", "RtlReleaseSRWLockShared") => {
            hle_release_srw_lock_shared as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitializeConditionVariable")
        | ("ntdll.dll", "RtlInitializeConditionVariable") => {
            hle_initialize_condition_variable as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SleepConditionVariableSRW")
        | ("ntdll.dll", "RtlSleepConditionVariableSRW") => {
            hle_sleep_condition_variable_srw as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SleepConditionVariableCS") => {
            hle_sleep_condition_variable_cs as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WakeConditionVariable")
        | ("ntdll.dll", "RtlWakeConditionVariable") => {
            hle_wake_condition_variable as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WakeAllConditionVariable")
        | ("ntdll.dll", "RtlWakeAllConditionVariable") => {
            hle_wake_all_condition_variable as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WaitOnAddress") => {
            hle_wait_on_address as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WakeByAddressSingle") => {
            hle_wake_by_address_single as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WakeByAddressAll") => {
            hle_wake_by_address_all as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitializeCriticalSection")
        | ("ntdll.dll", "RtlInitializeCriticalSection") => hle_init_crit_sec as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "InitializeCriticalSectionAndSpinCount")
        | ("ntdll.dll", "RtlInitializeCriticalSectionAndSpinCount") => {
            hle_init_crit_sec_spin as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitializeCriticalSectionEx")
        | ("ntdll.dll", "RtlInitializeCriticalSectionEx") => {
            hle_init_crit_sec_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "EnterCriticalSection")
        | ("ntdll.dll", "RtlEnterCriticalSection") => hle_enter_crit_sec as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "TryEnterCriticalSection")
        | ("ntdll.dll", "RtlTryEnterCriticalSection") => {
            hle_try_enter_crit_sec as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LeaveCriticalSection")
        | ("ntdll.dll", "RtlLeaveCriticalSection") => hle_leave_crit_sec as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "DeleteCriticalSection")
        | ("ntdll.dll", "RtlDeleteCriticalSection") => hle_delete_crit_sec as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "InitOnceInitialize") => {
            hle_init_once_initialize as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitOnceBeginInitialize") => {
            hle_init_once_begin_initialize as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitOnceComplete") => {
            hle_init_once_complete as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitOnceExecuteOnce") => {
            hle_init_once_execute_once as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TlsAlloc") => hle_tls_alloc as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "TlsFree") => hle_tls_free as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "TlsGetValue") => {
            hle_tls_get_value as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TlsSetValue") => {
            hle_tls_set_value as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FlsAlloc") => hle_fls_alloc as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "FlsFree") => hle_fls_free as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "FlsGetValue") => {
            hle_fls_get_value as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FlsSetValue") => {
            hle_fls_set_value as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadDescription") => {
            hle_set_thread_description as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetThreadDescription") => {
            hle_get_thread_description as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ConvertThreadToFiber") => {
            hle_convert_thread_to_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ConvertThreadToFiberEx") => {
            hle_convert_thread_to_fiber_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ConvertFiberToThread") => {
            hle_convert_fiber_to_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFiber") => {
            hle_create_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFiberEx") => {
            hle_create_fiber_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SwitchToFiber") => {
            hle_switch_to_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "DeleteFiber") => {
            hle_delete_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentFiber") => {
            hle_get_current_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "IsThreadAFiber") => {
            hle_is_thread_a_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadStackGuarantee") => {
            hle_set_thread_stack_guarantee as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateToolhelp32Snapshot") => {
            hle_create_toolhelp32_snapshot as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "Module32FirstW") => {
            hle_module32_first_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "Module32NextW") => {
            hle_module32_next_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FormatMessageW") => {
            hle_format_message_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFiberData") => {
            hle_get_fiber_data as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualAlloc") => {
            hle_virtual_alloc as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualAlloc2") => {
            hle_virtual_alloc2 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualProtect") => {
            hle_virtual_protect as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualFree") => {
            hle_virtual_free as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualQuery") => {
            hle_virtual_query as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFileMapping2") => {
            hle_create_file_mapping2 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFileMappingW") => {
            hle_create_file_mapping_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFileMappingA") => {
            hle_create_file_mapping_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "MapViewOfFile3") => {
            hle_map_view_of_file3 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "MapViewOfFile") => {
            hle_map_view_of_file as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "UnmapViewOfFile") => {
            hle_unmap_view_of_file as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "UnmapViewOfFile2") => {
            hle_unmap_view_of_file2 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FlushViewOfFile") => {
            hle_flush_view_of_file as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetProcessHeap") => {
            hle_get_process_heap as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapCreate") => hle_heap_create as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "HeapDestroy") => {
            hle_heap_destroy as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapAlloc") | ("ntdll.dll", "RtlAllocateHeap") => {
            hle_heap_alloc as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapReAlloc") | ("ntdll.dll", "RtlReAllocateHeap") => {
            hle_heap_realloc as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapFree") | ("ntdll.dll", "RtlFreeHeap") => {
            hle_heap_free as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapSize") | ("ntdll.dll", "RtlSizeHeap") => {
            hle_heap_size as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapValidate") => {
            hle_heap_validate as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LocalAlloc" | "GlobalAlloc") => {
            hle_local_alloc as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LocalFree" | "GlobalFree") => {
            hle_local_free as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LocalReAlloc" | "GlobalReAlloc") => {
            hle_local_realloc as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GlobalLock") => hle_global_lock as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GlobalUnlock") => {
            hle_global_unlock as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetStdHandle") => {
            hle_get_std_handle as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileType") => {
            hle_get_file_type as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetConsoleOutputCP") => {
            hle_get_console_output_cp as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "AllocConsole") => {
            hle_alloc_console as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FreeConsole") => {
            hle_free_console as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateNamedPipeW") => {
            hle_create_named_pipe_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "DuplicateHandle") => {
            hle_duplicate_handle as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateIoCompletionPort") => {
            hle_create_io_completion_port as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "PostQueuedCompletionStatus") => {
            hle_post_queued_completion_status as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetQueuedCompletionStatus") => {
            hle_get_queued_completion_status as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetQueuedCompletionStatusEx") => {
            hle_get_queued_completion_status_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetOverlappedResult") => {
            hle_get_overlapped_result as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CancelIo") => hle_cancel_io as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "CancelIoEx") => hle_cancel_io_ex as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "ReadFileEx") => hle_read_file_ex as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetFileInformationByHandle") => {
            hle_get_file_information_by_handle as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileInformationByHandleEx") => {
            hle_get_file_information_by_handle_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetFileInformationByHandle") => {
            hle_set_file_information_by_handle as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetFileTime") => {
            hle_set_file_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "RemoveDirectoryW") => {
            hle_remove_directory_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "RemoveDirectoryA") => {
            hle_remove_directory_a as *const () as usize
        }
        ("ntdll.dll", "NtReadFile") => hle_nt_read_file as *const () as usize,
        ("ntdll.dll", "NtWriteFile") => hle_nt_write_file as *const () as usize,
        ("ntdll.dll", "NtQueryDirectoryFile") => hle_nt_query_directory_file as *const () as usize,
        ("ntdll.dll", "NtQueryDirectoryFileEx") => {
            hle_nt_query_directory_file_ex as *const () as usize
        }
        ("ntdll.dll", "RtlNtStatusToDosError") => {
            hle_rtl_nt_status_to_dos_error as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetConsoleMode") => {
            hle_get_console_mode as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetConsoleMode") => {
            hle_set_console_mode as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WriteConsoleA") => {
            hle_write_console_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WriteConsoleW") => {
            hle_write_console_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFileW") => {
            hle_create_file_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFile2") => {
            hle_create_file2 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFileA") => {
            hle_create_file_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReadFile") => hle_read_file as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "WriteFile") => hle_write_file as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "FlushFileBuffers") => {
            hle_flush_file_buffers as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileSizeEx") => {
            hle_get_file_size_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileSize") => {
            hle_get_file_size as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetFilePointerEx") => {
            hle_set_file_pointer_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetFilePointer") => {
            hle_set_file_pointer as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CloseHandle") => {
            hle_close_handle as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileAttributesW") => {
            hle_get_file_attributes_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileAttributesA") => {
            hle_get_file_attributes_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileAttributesExW") => {
            hle_get_file_attributes_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileAttributesExA") => {
            hle_get_file_attributes_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindFirstFileW") => {
            hle_find_first_file_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindFirstFileA") => {
            hle_find_first_file_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindFirstFileExW") => {
            hle_find_first_file_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindNextFileW") => {
            hle_find_next_file_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindNextFileA") => {
            hle_find_next_file_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindClose") => hle_find_close as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentDirectoryW") => {
            hle_get_current_directory_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentDirectoryA") => {
            hle_get_current_directory_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetCurrentDirectoryW") => {
            hle_set_current_directory_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetCurrentDirectoryA") => {
            hle_set_current_directory_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFullPathNameW") => {
            hle_get_full_path_name_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFullPathNameA") => {
            hle_get_full_path_name_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetTempPathW") => {
            hle_get_temp_path_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetTempPathA") => {
            hle_get_temp_path_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "DeleteFileW") => {
            hle_delete_file_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "DeleteFileA") => {
            hle_delete_file_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateDirectoryW") => {
            hle_create_directory_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateDirectoryA") => {
            hle_create_directory_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "MoveFileW") => hle_move_file_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "MoveFileA") => hle_move_file_a as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "MoveFileExW") => {
            hle_move_file_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "MoveFileExA") => {
            hle_move_file_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReplaceFileW") => {
            hle_replace_file_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueryPerformanceCounter") => {
            hle_query_performance_counter as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueryPerformanceFrequency") => {
            hle_query_performance_frequency as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetTickCount64") => {
            hle_get_tick_count64 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetTickCount") => {
            hle_get_tick_count as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "Sleep") => hle_sleep as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "SleepEx") => hle_sleep_ex as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "SwitchToThread") => {
            hle_switch_to_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetSystemTimeAsFileTime") => {
            hle_get_system_time_as_file_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetSystemTimePreciseAsFileTime") => {
            hle_get_system_time_precise_as_file_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueryThreadCycleTime") => {
            hle_query_thread_cycle_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetSystemInfo" | "GetNativeSystemInfo") => {
            hle_get_system_info as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetLogicalProcessorInformationEx") => {
            hle_get_logical_processor_info_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentProcessorNumberEx") => {
            hle_get_current_processor_number_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "IsProcessorFeaturePresent") => {
            hle_is_processor_feature_present as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetVersionExW") => {
            hle_get_version_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetVersionExA") => {
            hle_get_version_ex_a as *const () as usize
        }
        ("ntdll.dll", "RtlGetVersion") => hle_rtl_get_version as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "FlushInstructionCache") => {
            hle_flush_instruction_cache as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "IsDebuggerPresent") => {
            hle_is_debugger_present as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CheckRemoteDebuggerPresent") => {
            hle_check_remote_debugger_present as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "OutputDebugStringA") => {
            hle_output_debug_string_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "OutputDebugStringW") => {
            hle_output_debug_string_w as *const () as usize
        }
        (
            "kernel32.dll" | "kernelbase.dll" | "ntdll.dll",
            "EncodePointer" | "EncodeSystemPointer" | "RtlEncodePointer",
        ) => hle_encode_pointer as *const () as usize,
        (
            "kernel32.dll" | "kernelbase.dll" | "ntdll.dll",
            "DecodePointer" | "DecodeSystemPointer" | "RtlDecodePointer",
        ) => hle_decode_pointer as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "MultiByteToWideChar") => {
            hle_multi_byte_to_wide_char as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WideCharToMultiByte") => {
            hle_wide_char_to_multi_byte as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetACP") => hle_get_acp as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetOEMCP") => hle_get_oemcp as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "IsValidCodePage") => {
            hle_is_valid_code_page as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCPInfo") => hle_get_cp_info as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "IsValidLocaleName") => {
            hle_is_valid_locale_name as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlAddFunctionTable") => {
            hle_rtl_add_function_table as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlDeleteFunctionTable") => {
            hle_rtl_delete_function_table as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlLookupFunctionEntry") => {
            hle_rtl_lookup_function_entry as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlVirtualUnwind") => {
            hle_rtl_virtual_unwind as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "AddVectoredExceptionHandler")
        | ("ntdll.dll", "RtlAddVectoredExceptionHandler") => {
            hle_add_vectored_exception_handler as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "RemoveVectoredExceptionHandler")
        | ("ntdll.dll", "RtlRemoveVectoredExceptionHandler") => {
            hle_remove_vectored_exception_handler as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetUnhandledExceptionFilter") => {
            hle_set_unhandled_exception_filter as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "RaiseException") => {
            hle_raise_exception as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FormatMessageA") => {
            hle_format_message_a as *const () as usize
        }
        (
            "kernel32.dll" | "kernelbase.dll" | "ntdll.dll",
            "__chkstk" | "_chkstk" | "___chkstk_ms",
        ) => chkstk_stub_addr() as usize,
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlCaptureContext") => {
            hle_rtl_capture_context as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlUnwind") => {
            hle_rtl_unwind as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlUnwindEx") => {
            hle_rtl_unwind_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "__C_specific_handler") => {
            hle_c_specific_handler as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlRestoreContext") => {
            hle_crt_ret_zero as *const () as usize
        }
        // USER32 & GDI32
        ("user32.dll", "RegisterClassExW" | "RegisterClassW") => {
            hle_register_class_ex_w as *const () as usize
        }
        ("user32.dll", "RegisterClassExA" | "RegisterClassA") => {
            hle_register_class_ex_a as *const () as usize
        }
        ("user32.dll", "UnregisterClassW") => hle_unregister_class_w as *const () as usize,
        ("user32.dll", "UnregisterClassA") => hle_unregister_class_a as *const () as usize,
        ("user32.dll", "CreateWindowExW") => hle_create_window_ex_w as *const () as usize,
        ("user32.dll", "CreateWindowExA") => hle_create_window_ex_a as *const () as usize,
        ("user32.dll", "DestroyWindow") => hle_destroy_window as *const () as usize,
        ("user32.dll", "IsWindow") => hle_is_window as *const () as usize,
        ("user32.dll", "ShowWindow") => hle_show_window as *const () as usize,
        ("user32.dll", "UpdateWindow") => hle_update_window as *const () as usize,
        ("user32.dll", "SetWindowTextW") => hle_set_window_text_w as *const () as usize,
        ("user32.dll", "SetWindowTextA") => hle_set_window_text_a as *const () as usize,
        ("user32.dll", "PeekMessageW") => hle_peek_message_w as *const () as usize,
        ("user32.dll", "PeekMessageA") => hle_peek_message_a as *const () as usize,
        ("user32.dll", "GetMessageW") => hle_get_message_w as *const () as usize,
        ("user32.dll", "GetMessageA") => hle_get_message_a as *const () as usize,
        ("user32.dll", "TranslateMessage") => hle_translate_message as *const () as usize,
        ("user32.dll", "DispatchMessageW") => hle_dispatch_message_w as *const () as usize,
        ("user32.dll", "DispatchMessageA") => hle_dispatch_message_a as *const () as usize,
        ("user32.dll", "DefWindowProcW") => hle_def_window_proc_w as *const () as usize,
        ("user32.dll", "DefWindowProcA") => hle_def_window_proc_a as *const () as usize,
        ("user32.dll", "PostQuitMessage") => hle_post_quit_message as *const () as usize,
        ("user32.dll", "PostMessageW" | "PostMessageA") => hle_post_message_w as *const () as usize,
        ("user32.dll", "SendMessageW" | "SendMessageA") => hle_send_message_w as *const () as usize,
        ("user32.dll", "GetClientRect") => hle_get_client_rect as *const () as usize,
        ("user32.dll", "GetWindowRect") => hle_get_window_rect as *const () as usize,
        ("user32.dll", "AdjustWindowRect") => hle_adjust_window_rect as *const () as usize,
        ("user32.dll", "AdjustWindowRectEx") => hle_adjust_window_rect_ex as *const () as usize,
        (
            "user32.dll",
            "SetWindowLongPtrW" | "SetWindowLongPtrA" | "SetWindowLongW" | "SetWindowLongA",
        ) => hle_set_window_long_ptr_w as *const () as usize,
        (
            "user32.dll",
            "GetWindowLongPtrW" | "GetWindowLongPtrA" | "GetWindowLongW" | "GetWindowLongA",
        ) => hle_get_window_long_ptr_w as *const () as usize,
        ("user32.dll", "SetWindowPos") => hle_set_window_pos as *const () as usize,
        ("user32.dll", "MoveWindow") => hle_move_window as *const () as usize,
        ("user32.dll", "GetAsyncKeyState") => hle_get_async_key_state as *const () as usize,
        ("user32.dll", "GetKeyState") => hle_get_key_state as *const () as usize,
        ("user32.dll", "GetCursorPos") => hle_get_cursor_pos as *const () as usize,
        ("user32.dll", "ScreenToClient") => hle_screen_to_client as *const () as usize,
        ("user32.dll", "SetCursor") => hle_set_cursor as *const () as usize,
        ("user32.dll", "LoadCursorW" | "LoadCursorA") => hle_load_cursor_w as *const () as usize,
        ("user32.dll", "LoadIconW" | "LoadIconA") => hle_load_icon_w as *const () as usize,
        ("user32.dll", "ShowCursor") => hle_show_cursor as *const () as usize,
        ("user32.dll", "MessageBoxW") => hle_message_box_w as *const () as usize,
        ("user32.dll", "MessageBoxA") => hle_message_box_a as *const () as usize,
        ("user32.dll", "SetProcessDPIAware") => hle_set_process_dpi_aware as *const () as usize,
        ("user32.dll", "SetProcessDpiAwarenessContext") => {
            hle_set_process_dpi_awareness_context as *const () as usize
        }
        ("user32.dll", "GetDpiForWindow") => hle_get_dpi_for_window as *const () as usize,
        ("user32.dll", "GetSystemMetrics") => hle_get_system_metrics as *const () as usize,
        ("user32.dll", "EnumDisplaySettingsW") => hle_enum_display_settings_w as *const () as usize,
        ("user32.dll", "IsIconic") => hle_is_iconic as *const () as usize,
        ("user32.dll", "SystemParametersInfoW") => {
            hle_system_parameters_info_w as *const () as usize
        }
        ("user32.dll", "GetDC") => hle_get_dc as *const () as usize,
        ("user32.dll", "ReleaseDC") => hle_release_dc as *const () as usize,
        ("user32.dll", "BeginPaint") => hle_begin_paint as *const () as usize,
        ("user32.dll", "EndPaint") => hle_end_paint as *const () as usize,
        ("gdi32.dll", "GetStockObject") => hle_get_stock_object as *const () as usize,
        ("gdi32.dll", "CreateSolidBrush") => hle_create_solid_brush as *const () as usize,
        ("gdi32.dll", "GetDeviceCaps") => hle_get_device_caps as *const () as usize,
        ("gdi32.dll", "StretchDIBits") => hle_gdi32_stretch_dibits as *const () as usize,
        // BCrypt / Input / DX / Audio / DirectStorage
        ("bcrypt.dll", "BCryptGenRandom") => hle_bcrypt_gen_random as *const () as usize,
        ("bcryptprimitives.dll", "ProcessPrng") => hle_process_prng as *const () as usize,
        // All XInput versions use the same session-aware OS exports for static
        // imports, GetProcAddress and direct OS-extension calls.
        ("xinput1_4.dll" | "xinput1_3.dll" | "xinput9_1_0.dll", _) => {
            return al_hle::win64_os_ext::lookup_win64_os_export(canonical_dll, sym_name)
        }
        ("dxgi.dll", "CreateDXGIFactory" | "CreateDXGIFactory1") => {
            hle_create_dxgi_factory as *const () as usize
        }
        ("dxgi.dll", "CreateDXGIFactory2") => hle_create_dxgi_factory2 as *const () as usize,
        ("dxgi.dll", "DXGIDeclareAdapterRemovalSupport") => {
            hle_dxgi_declare_adapter_removal_support as *const () as usize
        }
        (
            "d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll",
            "D3D12CreateDevice" | "D3D12CreateDeviceX",
        ) => hle_d3d12_create_device as *const () as usize,
        ("d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll", "D3D12XboxCreateDevice") => {
            hle_d3d12_xbox_create_device as *const () as usize
        }
        ("d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll", "D3D12SerializeRootSignature") => {
            hle_d3d12_serialize_root_signature as *const () as usize
        }
        (
            "d3d12.dll" | "d3d12core.dll" | "d3d12_x.dll" | "d3d12_xs.dll",
            "D3D12SerializeVersionedRootSignature",
        ) => hle_d3d12_serialize_versioned_root_signature as *const () as usize,
        (
            "d3d12.dll" | "d3d12core.dll" | "d3d12_x.dll" | "d3d12_xs.dll",
            "D3D12GetInterface"
            | "D3D12GetDebugInterface"
            | "D3D12EnableExperimentalFeatures"
            | "D3D12CreateRootSignatureDeserializer"
            | "D3D12CreateVersionedRootSignatureDeserializer"
            | "D3D12SDKVersion",
        ) => {
            return al_hle::d3d12_agility::lookup_d3d12_agility_export(sym_name);
        }
        (
            "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll",
            "D3DCompile",
        ) => hle_d3d_compile_abi as *const () as usize,
        (
            "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll",
            "D3DCompile2",
        ) => hle_d3d_compile2_abi as *const () as usize,
        (
            "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll",
            "D3DCompileFromFile",
        ) => hle_d3d_compile_from_file_abi as *const () as usize,
        (
            "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll",
            "D3DCreateBlob",
        ) => hle_d3d_create_blob_abi as *const () as usize,
        (
            "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll",
            "D3DReflect",
        ) => hle_d3d_reflect_abi as *const () as usize,
        ("d3d11.dll", "D3D11On12CreateDevice") => hle_d3d11on12_create_device as *const () as usize,
        ("d2d1.dll", "D2D1CreateFactory") => hle_d2d1_create_factory as *const () as usize,
        ("dwrite.dll", "DWriteCreateFactory") => hle_dwrite_create_factory as *const () as usize,
        ("xaudio2_9.dll" | "xaudio2_9redist.dll", "XAudio2Create") => {
            hle_xaudio2_create as *const () as usize
        }
        ("gameinput.dll", "GameInputCreate") => hle_gameinput_create as *const () as usize,
        (
            "dstorage.dll" | "dstoragecore.dll" | "dstorage_x.dll" | "dstorage_xs.dll",
            "DStorageGetFactory",
        ) => hle_dstorage_get_factory as *const () as usize,
        (
            "dstorage.dll" | "dstoragecore.dll" | "dstorage_x.dll" | "dstorage_xs.dll",
            "DStorageSetConfiguration" | "DStorageSetConfiguration1",
        ) => hle_dstorage_set_configuration as *const () as usize,
        (
            "dstorage.dll" | "dstoragecore.dll" | "dstorage_x.dll" | "dstorage_xs.dll",
            "DStorageCreateCompressionCodec",
        ) => hle_dstorage_create_compression_codec as *const () as usize,
        // Winsock2
        ("ws2_32.dll" | "wsock32.dll", "WSAStartup") => hle_ws2_startup as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "WSACleanup") => hle_ws2_cleanup as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "WSAGetLastError") => {
            hle_ws2_get_last_error as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "WSASetLastError") => {
            hle_ws2_set_last_error as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "socket") => hle_ws2_socket as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "closesocket") => hle_ws2_closesocket as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "bind") => hle_ws2_bind as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "connect") => hle_ws2_connect as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "listen") => hle_ws2_listen as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "accept") => hle_ws2_accept as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "getsockname") => hle_ws2_getsockname as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "ioctlsocket") => hle_ws2_ioctlsocket as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "select") => hle_ws2_select as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "send") => hle_ws2_send as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "recv") => hle_ws2_recv as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "sendto") => hle_ws2_sendto as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "recvfrom") => hle_ws2_recvfrom as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "getpeername") => hle_ws2_getpeername as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "setsockopt") => hle_ws2_setsockopt as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "getsockopt") => hle_ws2_getsockopt as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "shutdown") => hle_ws2_shutdown as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "htonl") => hle_ws2_htonl as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "ntohl") => hle_ws2_ntohl as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "htons") => hle_ws2_htons as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "ntohs") => hle_ws2_ntohs as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "inet_addr") => hle_ws2_inet_addr as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "inet_ntoa") => hle_ws2_inet_ntoa as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "__WSAFDIsSet") => {
            hle_ws2_wsa_fd_isset as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "gethostname") => hle_ws2_gethostname as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "gethostbyname") => {
            hle_ws2_gethostbyname as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "gethostbyaddr") => {
            hle_ws2_gethostbyaddr as *const () as usize
        }
        // CRT
        ("msvcrt.dll" | "ucrtbase.dll", "exit") => hle_crt_exit as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_exit" | "_Exit") => {
            hle_crt_underscore_exit as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "abort" | "terminate") => {
            hle_crt_abort as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_wassert") => hle_crt_wassert as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_amsg_exit") => hle_crt_amsg_exit as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_onexit") => hle_crt_onexit as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "atexit" | "_crt_atexit" | "_crt_at_quick_exit") => {
            hle_crt_atexit as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_cexit" | "_c_exit") => {
            hle_crt_cexit as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_register_onexit_function") => {
            hle_crt_register_onexit as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_initialize_onexit_table") => {
            hle_crt_init_onexit_table as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_execute_onexit_table") => {
            hle_crt_execute_onexit_table as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "__getmainargs") => {
            hle_crt_getmainargs as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "__wgetmainargs") => {
            hle_crt_wgetmainargs as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_initterm") => hle_crt_initterm as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_initterm_e") => hle_crt_initterm_e as *const () as usize,
        (
            "msvcrt.dll" | "ucrtbase.dll",
            "__setusermatherr"
            | "_set_app_type"
            | "__set_app_type"
            | "_set_invalid_parameter_handler"
            | "_set_new_mode",
        ) => hle_crt_noop_void as *const () as usize,
        (
            "msvcrt.dll" | "ucrtbase.dll",
            "_configure_narrow_argv"
            | "_configure_wide_argv"
            | "_initialize_narrow_environment"
            | "_initialize_wide_environment"
            | "_seh_filter_exe",
        ) => hle_crt_ret_zero as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p___argc") => hle_crt_p_argc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p___argv") => hle_crt_p_argv as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p___wargv") => hle_crt_p_wargv as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p__commode") => hle_crt_p_commode as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p__fmode") => hle_crt_p_fmode as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p__acmdln") => hle_crt_p_acmdln as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p__wcmdln") => hle_crt_p_wcmdln as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_get_initial_narrow_environment") => {
            hle_crt_initial_narrow_env as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_get_initial_wide_environment") => {
            hle_crt_initial_wide_env as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "__acrt_iob_func") => {
            hle_crt_acrt_iob_func as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "__iob_func") => hle_crt_iob_func as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_fpreset") => hle_crt_fpreset as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_errno") => hle_crt_errno as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__doserrno") => hle_crt_doserrno as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "signal") => hle_crt_signal as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "malloc") => hle_crt_malloc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "calloc") => hle_crt_calloc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "realloc") => hle_crt_realloc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "free" | "_aligned_free") => {
            hle_crt_free as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_aligned_malloc") => {
            hle_crt_aligned_malloc as *const () as usize
        }
        (
            "msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll",
            "memcpy" | "memmove",
        ) => hle_crt_memcpy as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll", "memset") => {
            hle_crt_memset as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll", "memcmp") => {
            hle_crt_memcmp as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "strlen") => hle_crt_strlen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strnlen") => hle_crt_strnlen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strcmp") => hle_crt_strcmp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strncmp") => hle_crt_strncmp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_stricmp" | "stricmp") => {
            hle_crt_stricmp as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "wcslen") => hle_crt_wcslen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "wcscmp") => hle_crt_wcscmp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strcoll") => hle_crt_strcmp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "wcscoll") => hle_crt_wcscmp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strxfrm") => hle_crt_strxfrm as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "wcsxfrm") => hle_crt_wcsxfrm as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "setlocale") => hle_crt_setlocale as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "iswctype") => hle_crt_iswctype as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "towlower") => hle_crt_towlower as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "towupper") => hle_crt_towupper as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strftime") => hle_crt_strftime as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "wcsftime") => hle_crt_wcsftime as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "rand") => hle_crt_rand as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "srand") => hle_crt_srand as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "puts") => hle_crt_puts as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "putchar") => hle_crt_putchar as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fflush" | "_flushall") => {
            hle_crt_fflush as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "ceil") => hle_crt_ceil as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "ceilf") => hle_crt_ceilf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "floor") => hle_crt_floor as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "floorf") => hle_crt_floorf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "sqrt") => hle_crt_sqrt as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "sqrtf") => hle_crt_sqrtf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "sin") => hle_crt_sin as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "sinf") => hle_crt_sinf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "cos") => hle_crt_cos as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "cosf") => hle_crt_cosf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "tan") => hle_crt_tan as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "tanf") => hle_crt_tanf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "atan2") => hle_crt_atan2 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "atan2f") => hle_crt_atan2f as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "pow") => hle_crt_pow as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "powf") => hle_crt_powf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "exp") => hle_crt_exp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "expf") => hle_crt_expf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "log") => hle_crt_log as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "logf") => hle_crt_logf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fabs") => hle_crt_fabs as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fabsf") => hle_crt_fabsf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "ldexp") => hle_crt_ldexp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "log10") => hle_crt_log10 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "log10f") => hle_crt_log10f as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "log2") => hle_crt_log2 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "log2f") => hle_crt_log2f as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "tanh") => hle_crt_tanh as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "tanhf") => hle_crt_tanhf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fmod") => hle_crt_fmod as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fmodf") => hle_crt_fmodf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "round") => hle_crt_round as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "roundf") => hle_crt_roundf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "trunc") => hle_crt_trunc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "truncf") => hle_crt_truncf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "exp2") => hle_crt_exp2 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "exp2f") => hle_crt_exp2f as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "cbrt") => hle_crt_cbrt as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "cbrtf") => hle_crt_cbrtf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "hypot") => hle_crt_hypot as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "hypotf") => hle_crt_hypotf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_register_thread_local_exe_atexit_callback") => {
            hle_crt_register_thread_local_exe_atexit_callback as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_set_fmode") => hle_crt_set_fmode as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_get_fmode") => hle_crt_get_fmode as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_configthreadlocale") => {
            hle_crt_configthreadlocale as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "fprintf") => hle_crt_fprintf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "printf") => hle_crt_printf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "vfprintf") => hle_crt_vfprintf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_vsnprintf" | "vsnprintf") => {
            hle_crt_vsnprintf as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "vswprintf_s" | "_vsnwprintf_s") => {
            hle_crt_vswprintf_s as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_vscprintf") => hle_crt_vscprintf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fopen") => hle_crt_fopen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_wfopen") => hle_crt_wfopen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "freopen_s") => hle_crt_freopen_s as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_fdopen") => hle_crt_fdopen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fclose") => hle_crt_fclose as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_fileno") => hle_crt_fileno as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_get_osfhandle") => {
            hle_crt_get_osfhandle as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_lseeki64") => hle_crt_lseeki64 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_filelengthi64") => {
            hle_crt_filelengthi64 as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_fstat64") => hle_crt_fstat64 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fread") => hle_crt_fread as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fwrite") => hle_crt_fwrite as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fputc" | "putc") => hle_crt_fputc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fputs") => hle_crt_fputs as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fgetc" | "getc") => hle_crt_fgetc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "ungetc") => hle_crt_ungetc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fgetwc" | "getwc") => hle_crt_fgetwc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fputwc" | "putwc") => hle_crt_fputwc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "ungetwc") => hle_crt_ungetwc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fgetpos") => hle_crt_fgetpos as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fsetpos") => hle_crt_fsetpos as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "setvbuf") => hle_crt_setvbuf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_write") => hle_crt_write as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_read") => hle_crt_read as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "___lc_codepage_func") => {
            hle_crt_lc_codepage_func as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "___mb_cur_max_func") => {
            hle_crt_mb_cur_max_func as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_ismbblead") => hle_crt_ismbblead as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "localeconv") => hle_crt_localeconv as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_strdup" | "strdup") => {
            hle_crt_strdup as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "memchr") => hle_crt_memchr as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strchr") => hle_crt_strchr as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "wcsrchr") => hle_crt_wcsrchr as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_wcsnicmp" | "wcsnicmp") => {
            hle_crt_wcsnicmp as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "strtoul") => hle_crt_strtoul as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strerror") => hle_crt_strerror as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "getenv") => hle_crt_getenv as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_beginthreadex") => {
            hle_crt_beginthreadex as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_endthreadex") => {
            hle_crt_endthreadex as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_setjmp" | "__intrinsic_setjmp") => {
            hle_crt_setjmp as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "longjmp") => hle_crt_longjmp as *const () as usize,
        ("vcruntime140.dll" | "vcruntime140_1.dll", "__current_exception") => {
            hle_vcrt_current_exception as *const () as usize
        }
        ("vcruntime140.dll" | "vcruntime140_1.dll", "__current_exception_context") => {
            hle_vcrt_current_exception_context as *const () as usize
        }
        (
            "vcruntime140.dll" | "vcruntime140_1.dll",
            "__CxxFrameHandler3" | "__CxxFrameHandler4",
        ) => hle_vcrt_cxx_frame_handler as *const () as usize,
        ("vcruntime140.dll" | "vcruntime140_1.dll", "_CxxThrowException") => {
            hle_vcrt_cxx_throw_exception as *const () as usize
        }
        (
            "msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll",
            "__C_specific_handler",
        ) => hle_c_specific_handler as *const () as usize,
        (
            "msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll",
            "_purecall",
        ) => hle_crt_ret_zero as *const () as usize,
        (
            "msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll",
            "__chkstk" | "_chkstk" | "___chkstk_ms",
        ) => chkstk_stub_addr() as usize,
        // Advapi32 / Ole32 / Combase / Shell32
        ("advapi32.dll", "RegOpenKeyExW" | "RegOpenKeyExA") => {
            hle_advapi_reg_open_not_found as *const () as usize
        }
        ("advapi32.dll", "RegQueryValueExW" | "RegQueryValueExA") => {
            hle_advapi_reg_query_not_found as *const () as usize
        }
        ("advapi32.dll", "RegCloseKey") => hle_advapi_reg_close as *const () as usize,
        ("advapi32.dll", "AllocateLocallyUniqueId") => {
            hle_advapi_allocate_luid as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoInitializeEx") => hle_ole_co_init_ex as *const () as usize,
        ("ole32.dll" | "combase.dll", "CoInitialize") => hle_ole_co_init as *const () as usize,
        ("ole32.dll" | "combase.dll", "CoUninitialize") => hle_ole_co_uninit as *const () as usize,
        ("ole32.dll" | "combase.dll", "CoTaskMemAlloc") => {
            hle_ole_co_task_mem_alloc as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoTaskMemRealloc") => {
            hle_ole_co_task_mem_realloc as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoTaskMemFree") => {
            hle_ole_co_task_mem_free as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoCreateInstance") => {
            hle_ole_co_create_instance as *const () as usize
        }
        ("shell32.dll", "CommandLineToArgvW") => {
            hle_shell_command_line_to_argv_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualQueryEx") => {
            hle_virtual_query_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ExpandEnvironmentStringsW") => {
            hle_expand_environment_strings_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReOpenFile") => hle_reopen_file as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "DisconnectNamedPipe") => {
            hle_disconnect_named_pipe as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCompressedFileSizeW") => {
            hle_get_compressed_file_size_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindFirstFileExA") => {
            hle_find_first_file_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateNamedPipeA") => {
            hle_create_named_pipe_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "OpenSemaphoreA") => {
            hle_open_semaphore_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetNamedPipeServerProcessId") => {
            hle_get_named_pipe_server_process_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetNamedPipeClientProcessId") => {
            hle_get_named_pipe_client_process_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetNamedPipeHandleStateA") => {
            hle_get_named_pipe_handle_state_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CancelSynchronousIo") => {
            hle_cancel_synchronous_io as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueueUserWorkItem") => {
            hle_queue_user_work_item as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateThreadpoolWork") => {
            hle_create_threadpool_work as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SubmitThreadpoolWork") => {
            hle_submit_threadpool_work as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CloseThreadpoolWork") => {
            hle_close_threadpool_work as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FreeLibraryWhenCallbackReturns") => {
            hle_free_library_when_callback_returns as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_msize") => hle_crt_msize as *const () as usize,
        _ => return al_hle::win64_os_ext::lookup_win64_os_export(canonical_dll, sym_name),
    };
    Some(addr as u64)
}

const PRE_EMIT_HLE_CATALOG: &[(&str, &str)] = &[
    ("kernel32.dll", "GetModuleHandleA"),
    ("kernel32.dll", "GetModuleHandleW"),
    ("kernel32.dll", "GetModuleHandleExA"),
    ("kernel32.dll", "GetModuleHandleExW"),
    ("kernel32.dll", "GetModuleFileNameA"),
    ("kernel32.dll", "GetModuleFileNameW"),
    ("kernel32.dll", "LoadLibraryA"),
    ("kernel32.dll", "LoadLibraryW"),
    ("kernel32.dll", "LoadLibraryExA"),
    ("kernel32.dll", "LoadLibraryExW"),
    ("kernel32.dll", "FreeLibrary"),
    ("kernel32.dll", "GetProcAddress"),
    ("kernel32.dll", "GetCommandLineA"),
    ("kernel32.dll", "GetCommandLineW"),
    ("kernel32.dll", "GetCurrentThreadId"),
    ("kernel32.dll", "CreateThread"),
    ("kernel32.dll", "ExitThread"),
    ("kernel32.dll", "ExitProcess"),
    ("kernel32.dll", "TerminateProcess"),
    ("kernel32.dll", "GetProcessHeap"),
    ("kernel32.dll", "HeapAlloc"),
    ("kernel32.dll", "HeapReAlloc"),
    ("kernel32.dll", "HeapFree"),
    ("kernel32.dll", "HeapSize"),
    ("kernel32.dll", "VirtualAlloc"),
    ("kernel32.dll", "VirtualAlloc2"),
    ("kernel32.dll", "VirtualFree"),
    ("kernel32.dll", "VirtualProtect"),
    ("kernel32.dll", "VirtualQuery"),
    ("kernel32.dll", "QueryPerformanceCounter"),
    ("kernel32.dll", "QueryPerformanceFrequency"),
    ("kernel32.dll", "GetTickCount64"),
    ("kernel32.dll", "Sleep"),
    ("kernel32.dll", "CreateIoCompletionPort"),
    ("kernel32.dll", "PostQueuedCompletionStatus"),
    ("kernel32.dll", "GetQueuedCompletionStatus"),
    ("kernel32.dll", "GetQueuedCompletionStatusEx"),
    ("kernel32.dll", "InitOnceExecuteOnce"),
    ("kernel32.dll", "InitOnceBeginInitialize"),
    ("kernel32.dll", "InitOnceComplete"),
    ("kernel32.dll", "AcquireSRWLockExclusive"),
    ("kernel32.dll", "ReleaseSRWLockExclusive"),
    ("kernel32.dll", "SleepConditionVariableSRW"),
    ("kernel32.dll", "WakeAllConditionVariable"),
    ("kernel32.dll", "WaitOnAddress"),
    ("kernel32.dll", "WakeByAddressSingle"),
    ("kernel32.dll", "WakeByAddressAll"),
    ("kernel32.dll", "QueryThreadCycleTime"),
    ("kernel32.dll", "GetSystemTimePreciseAsFileTime"),
    ("kernel32.dll", "DuplicateHandle"),
    ("kernel32.dll", "OutputDebugStringA"),
    ("kernel32.dll", "OutputDebugStringW"),
    ("kernel32.dll", "RtlLookupFunctionEntry"),
    ("kernel32.dll", "RtlCaptureContext"),
    ("kernel32.dll", "RtlUnwind"),
    ("kernel32.dll", "RtlUnwindEx"),
    ("kernel32.dll", "__C_specific_handler"),
    ("kernelbase.dll", "RtlCaptureContext"),
    ("kernelbase.dll", "RtlUnwind"),
    ("kernelbase.dll", "RtlUnwindEx"),
    ("kernelbase.dll", "__C_specific_handler"),
    ("user32.dll", "RegisterClassExW"),
    ("user32.dll", "CreateWindowExW"),
    ("user32.dll", "ShowWindow"),
    ("user32.dll", "PeekMessageW"),
    ("user32.dll", "DispatchMessageW"),
    ("user32.dll", "GetClientRect"),
    ("user32.dll", "GetWindowLongPtrW"),
    ("user32.dll", "SetWindowLongPtrW"),
    ("user32.dll", "GetAsyncKeyState"),
    ("user32.dll", "EnumDisplaySettingsW"),
    ("kernel32.dll", "CreateFile2"),
    ("kernel32.dll", "GetStartupInfoA"),
    ("ntdll.dll", "RtlLookupFunctionEntry"),
    ("ntdll.dll", "RtlCaptureContext"),
    ("ntdll.dll", "RtlUnwind"),
    ("ntdll.dll", "RtlUnwindEx"),
    ("ntdll.dll", "__C_specific_handler"),
    ("bcrypt.dll", "BCryptGenRandom"),
    ("bcrypt.dll", "BCryptOpenAlgorithmProvider"),
    ("bcrypt.dll", "BCryptCloseAlgorithmProvider"),
    ("bcrypt.dll", "BCryptGetProperty"),
    ("bcrypt.dll", "BCryptSetProperty"),
    ("bcrypt.dll", "BCryptCreateHash"),
    ("bcrypt.dll", "BCryptHashData"),
    ("bcrypt.dll", "BCryptFinishHash"),
    ("bcrypt.dll", "BCryptDestroyHash"),
    ("bcrypt.dll", "BCryptGenerateSymmetricKey"),
    ("bcrypt.dll", "BCryptDestroyKey"),
    ("bcrypt.dll", "BCryptEncrypt"),
    ("bcrypt.dll", "BCryptDecrypt"),
    ("bcrypt.dll", "BCryptDeriveKeyPBKDF2"),
    ("xinput1_4.dll", "XInputGetState"),
    ("xinput1_4.dll", "XInputSetState"),
    ("xinput1_4.dll", "XInputGetCapabilities"),
    ("xinput1_4.dll", "XInputEnable"),
    ("xinput1_4.dll", "XInputGetBatteryInformation"),
    ("xinput1_4.dll", "XInputGetKeystroke"),
    ("xinput1_4.dll", "XInputGetAudioDeviceIds"),
    ("xinput1_3.dll", "XInputGetState"),
    ("xinput1_3.dll", "XInputSetState"),
    ("xinput1_3.dll", "XInputGetCapabilities"),
    ("xinput1_3.dll", "XInputEnable"),
    ("xinput1_3.dll", "XInputGetBatteryInformation"),
    ("xinput1_3.dll", "XInputGetKeystroke"),
    ("xinput1_3.dll", "XInputGetAudioDeviceIds"),
    ("xinput9_1_0.dll", "XInputGetState"),
    ("xinput9_1_0.dll", "XInputSetState"),
    ("xinput9_1_0.dll", "XInputGetCapabilities"),
    ("xinput9_1_0.dll", "XInputEnable"),
    ("xinput9_1_0.dll", "XInputGetBatteryInformation"),
    ("xinput9_1_0.dll", "XInputGetKeystroke"),
    ("xinput9_1_0.dll", "XInputGetAudioDeviceIds"),
    ("version.dll", "GetFileVersionInfoSizeW"),
    ("version.dll", "GetFileVersionInfoW"),
    ("version.dll", "GetFileVersionInfoSizeExW"),
    ("version.dll", "GetFileVersionInfoExW"),
    ("version.dll", "VerQueryValueW"),
    ("msvcrt.dll", "setlocale"),
    ("msvcrt.dll", "iswctype"),
    ("msvcrt.dll", "towlower"),
    ("msvcrt.dll", "towupper"),
    ("msvcrt.dll", "strcoll"),
    ("msvcrt.dll", "wcscoll"),
    ("msvcrt.dll", "strxfrm"),
    ("msvcrt.dll", "wcsxfrm"),
    ("msvcrt.dll", "strftime"),
    ("msvcrt.dll", "wcsftime"),
    ("dxgi.dll", "CreateDXGIFactory"),
    ("dxgi.dll", "CreateDXGIFactory1"),
    ("dxgi.dll", "CreateDXGIFactory2"),
    ("dxgi.dll", "DXGIDeclareAdapterRemovalSupport"),
    ("msvcrt.dll", "_wassert"),
    ("msvcrt.dll", "vswprintf_s"),
    ("d3d12.dll", "D3D12CreateDevice"),
    ("d3d12.dll", "D3D12GetInterface"),
    ("d3d12.dll", "D3D12GetDebugInterface"),
    ("d3d12.dll", "D3D12SerializeRootSignature"),
    ("d3d12.dll", "D3D12SerializeVersionedRootSignature"),
    ("d3d12.dll", "D3D12CreateRootSignatureDeserializer"),
    ("d3d12.dll", "D3D12CreateVersionedRootSignatureDeserializer"),
    ("d3d12.dll", "D3D12EnableExperimentalFeatures"),
    ("d3d12_x.dll", "D3D12XboxCreateDevice"),
    ("d3dcompiler_47.dll", "D3DCompile"),
    ("d3dcompiler_47.dll", "D3DCompile2"),
    ("d3dcompiler_47.dll", "D3DCompileFromFile"),
    ("d3dcompiler_47.dll", "D3DCreateBlob"),
    ("d3dcompiler_47.dll", "D3DGetBlobPart"),
    ("d3dcompiler_47.dll", "D3DGetInputSignatureBlob"),
    ("d3dcompiler_47.dll", "D3DGetOutputSignatureBlob"),
    ("d3dcompiler_47.dll", "D3DGetInputAndOutputSignatureBlob"),
    ("d3dcompiler_47.dll", "D3DStripShader"),
    ("d3dcompiler_47.dll", "D3DReflect"),
    ("d3dcompiler_46.dll", "D3DCompile"),
    ("d3dcompiler_46.dll", "D3DCompile2"),
    ("d3dcompiler_46.dll", "D3DCompileFromFile"),
    ("d3dcompiler_46.dll", "D3DCreateBlob"),
    ("d3dcompiler_46.dll", "D3DGetBlobPart"),
    ("d3dcompiler_46.dll", "D3DGetInputSignatureBlob"),
    ("d3dcompiler_46.dll", "D3DGetOutputSignatureBlob"),
    ("d3dcompiler_46.dll", "D3DGetInputAndOutputSignatureBlob"),
    ("d3dcompiler_46.dll", "D3DStripShader"),
    ("d3dcompiler_46.dll", "D3DReflect"),
    ("d3dcompiler_43.dll", "D3DCompile"),
    ("d3dcompiler_43.dll", "D3DCompile2"),
    ("d3dcompiler_43.dll", "D3DCompileFromFile"),
    ("d3dcompiler_43.dll", "D3DCreateBlob"),
    ("d3dcompiler_43.dll", "D3DGetBlobPart"),
    ("d3dcompiler_43.dll", "D3DGetInputSignatureBlob"),
    ("d3dcompiler_43.dll", "D3DGetOutputSignatureBlob"),
    ("d3dcompiler_43.dll", "D3DGetInputAndOutputSignatureBlob"),
    ("d3dcompiler_43.dll", "D3DStripShader"),
    ("d3dcompiler_43.dll", "D3DReflect"),
    ("d3d11.dll", "D3D11On12CreateDevice"),
    ("d2d1.dll", "D2D1CreateFactory"),
    ("dwrite.dll", "DWriteCreateFactory"),
    ("dstorage.dll", "DStorageGetFactory"),
    ("xaudio2_9.dll", "XAudio2Create"),
    ("gameinput.dll", "GameInputCreate"),
    ("kernel32.dll", "InitializeSListHead"),
    ("kernel32.dll", "InterlockedPushEntrySList"),
    ("kernel32.dll", "InterlockedPopEntrySList"),
    ("kernel32.dll", "InterlockedFlushSList"),
    ("kernel32.dll", "QueryDepthSList"),
    ("kernel32.dll", "lstrlenW"),
    ("kernel32.dll", "lstrlenA"),
    ("kernel32.dll", "CreateMutexA"),
    ("kernel32.dll", "CreateMutexW"),
    ("kernel32.dll", "OpenMutexA"),
    ("kernel32.dll", "OpenMutexW"),
    ("kernel32.dll", "ReleaseMutex"),
    ("ws2_32.dll", "WSAStartup"),
    ("ws2_32.dll", "WSACleanup"),
    ("ws2_32.dll", "WSAGetLastError"),
    ("ws2_32.dll", "WSASetLastError"),
    ("ws2_32.dll", "socket"),
    ("ws2_32.dll", "closesocket"),
    ("ws2_32.dll", "bind"),
    ("ws2_32.dll", "connect"),
    ("ws2_32.dll", "listen"),
    ("ws2_32.dll", "accept"),
    ("ws2_32.dll", "getpeername"),
    ("ws2_32.dll", "getsockname"),
    ("ws2_32.dll", "getsockopt"),
    ("ws2_32.dll", "setsockopt"),
    ("ws2_32.dll", "ioctlsocket"),
    ("ws2_32.dll", "select"),
    ("ws2_32.dll", "send"),
    ("ws2_32.dll", "recv"),
    ("ws2_32.dll", "sendto"),
    ("ws2_32.dll", "recvfrom"),
    ("ws2_32.dll", "shutdown"),
    ("ws2_32.dll", "htonl"),
    ("ws2_32.dll", "htons"),
    ("ws2_32.dll", "ntohl"),
    ("ws2_32.dll", "ntohs"),
    ("ws2_32.dll", "inet_addr"),
    ("ws2_32.dll", "inet_ntoa"),
    ("ws2_32.dll", "__WSAFDIsSet"),
    ("ws2_32.dll", "gethostname"),
    ("ws2_32.dll", "gethostbyname"),
    ("ws2_32.dll", "gethostbyaddr"),
    ("vcruntime140.dll", "__current_exception"),
    ("vcruntime140.dll", "__current_exception_context"),
    ("vcruntime140.dll", "__C_specific_handler"),
    ("vcruntime140.dll", "__CxxFrameHandler3"),
    ("vcruntime140.dll", "__CxxFrameHandler4"),
    ("vcruntime140.dll", "_CxxThrowException"),
    ("msvcrt.dll", "__C_specific_handler"),
    ("kernel32.dll", "FlushViewOfFile"),
    ("kernel32.dll", "AllocConsole"),
    ("kernel32.dll", "FreeConsole"),
    ("user32.dll", "MessageBoxW"),
    ("user32.dll", "MessageBoxA"),
    ("advapi32.dll", "AllocateLocallyUniqueId"),
    ("comdlg32.dll", "GetOpenFileNameA"),
    ("comdlg32.dll", "GetSaveFileNameA"),
    ("uiautomationcore.dll", "UiaHostProviderFromHwnd"),
    ("uiautomationcore.dll", "UiaLookupId"),
    ("uiautomationcore.dll", "UiaRaiseAutomationEvent"),
    (
        "uiautomationcore.dll",
        "UiaRaiseAutomationPropertyChangedEvent",
    ),
    ("uiautomationcore.dll", "UiaReturnRawElementProvider"),
    ("uiautomationcore.dll", "UiaGetReservedMixedAttributeValue"),
    ("uiautomationcore.dll", "UiaGetReservedNotSupportedValue"),
    ("user32.dll", "MonitorFromWindow"),
    ("user32.dll", "GetMonitorInfoW"),
    ("user32.dll", "GetMonitorInfoA"),
    ("user32.dll", "EnumDisplayMonitors"),
    ("user32.dll", "GetForegroundWindow"),
    ("user32.dll", "MsgWaitForMultipleObjects"),
    ("user32.dll", "SetTimer"),
    ("user32.dll", "KillTimer"),
    ("user32.dll", "RegisterRawInputDevices"),
    ("user32.dll", "GetRawInputData"),
    ("user32.dll", "ClientToScreen"),
    ("user32.dll", "GetWindow"),
    ("user32.dll", "SetCapture"),
    ("user32.dll", "ReleaseCapture"),
    ("user32.dll", "SetCursorPos"),
    ("user32.dll", "WaitForInputIdle"),
    ("user32.dll", "FillRect"),
    ("shcore.dll", "GetDpiForMonitor"),
    ("shcore.dll", "SetProcessDpiAwareness"),
    ("dwmapi.dll", "DwmGetWindowAttribute"),
    ("dwmapi.dll", "DwmSetWindowAttribute"),
    ("kernel32.dll", "CreateEventExA"),
    ("kernel32.dll", "VerifyVersionInfoW"),
    ("kernel32.dll", "VerSetConditionMask"),
    ("kernel32.dll", "GetEnvironmentStringsW"),
    ("kernel32.dll", "FreeEnvironmentStringsW"),
    ("kernel32.dll", "GetTimeZoneInformation"),
    ("kernel32.dll", "GetDynamicTimeZoneInformation"),
    ("kernel32.dll", "GlobalMemoryStatusEx"),
    ("kernel32.dll", "GetSystemDirectoryA"),
    ("kernel32.dll", "GetSystemDirectoryW"),
    ("kernel32.dll", "GetThreadGroupAffinity"),
    ("kernel32.dll", "VirtualUnlock"),
    ("oleaut32.dll", "SysAllocString"),
    ("oleaut32.dll", "SysFreeString"),
    ("oleaut32.dll", "SysStringLen"),
    ("oleaut32.dll", "VariantInit"),
    ("oleaut32.dll", "VariantClear"),
    ("winmm.dll", "timeGetTime"),
    ("winmm.dll", "timeBeginPeriod"),
    ("winmm.dll", "timeEndPeriod"),
    ("winmm.dll", "timeGetDevCaps"),
    ("winmm.dll", "midiInGetNumDevs"),
    ("winmm.dll", "midiInGetDevCapsA"),
    ("winmm.dll", "midiInGetErrorTextA"),
    ("winmm.dll", "midiInOpen"),
    ("winmm.dll", "midiInClose"),
    ("winmm.dll", "midiInStart"),
    ("winmm.dll", "midiInStop"),
    ("winmm.dll", "joyGetNumDevs"),
    ("winmm.dll", "joyGetPos"),
    ("winmm.dll", "joyGetPosEx"),
    ("winmm.dll", "joyGetDevCapsA"),
    ("dbghelp.dll", "ImageDirectoryEntryToData"),
    ("dbghelp.dll", "ImageDirectoryEntryToDataEx"),
    ("dbghelp.dll", "ImageRvaToVa"),
    ("dbghelp.dll", "SymInitialize"),
    ("dbghelp.dll", "SymCleanup"),
    ("dbghelp.dll", "SymGetOptions"),
    ("dbghelp.dll", "SymSetOptions"),
    ("dbghelp.dll", "SymLoadModule64"),
    ("dbghelp.dll", "SymGetModuleInfo64"),
    ("dbghelp.dll", "SymFromAddr"),
    ("dbghelp.dll", "SymGetLineFromAddr64"),
    ("dbghelp.dll", "StackWalk64"),
    ("dbghelp.dll", "MiniDumpWriteDump"),
    ("imm32.dll", "ImmGetContext"),
    ("imm32.dll", "ImmReleaseContext"),
    ("imm32.dll", "ImmAssociateContext"),
    ("imm32.dll", "ImmGetCompositionStringW"),
    ("imm32.dll", "ImmSetCompositionWindow"),
    ("imm32.dll", "ImmSetCandidateWindow"),
    ("imm32.dll", "ImmSetCompositionFontA"),
    ("imm32.dll", "ImmSetCompositionFontW"),
    ("imm32.dll", "ImmNotifyIME"),
    ("crypt32.dll", "CertOpenSystemStoreA"),
    ("crypt32.dll", "CertOpenSystemStoreW"),
    ("crypt32.dll", "CertEnumCertificatesInStore"),
    ("crypt32.dll", "CertGetCertificateContextProperty"),
    ("crypt32.dll", "CertCloseStore"),
    ("crypt32.dll", "CertFreeCertificateContext"),
    ("crypt32.dll", "CryptProtectData"),
    ("crypt32.dll", "CryptBinaryToStringA"),
    ("crypt32.dll", "CryptStringToBinaryA"),
    ("crypt32.dll", "CryptStringToBinaryW"),
    ("crypt32.dll", "CryptBinaryToStringW"),
    ("crypt32.dll", "CertGetCertificateChain"),
    ("crypt32.dll", "CertFreeCertificateChain"),
    ("crypt32.dll", "CertVerifyCertificateChainPolicy"),
    ("crypt32.dll", "CertGetNameStringA"),
    ("crypt32.dll", "CertGetNameStringW"),
    ("crypt32.dll", "CertFindCertificateInStore"),
    ("crypt32.dll", "CertDuplicateCertificateContext"),
    ("crypt32.dll", "CertCreateCertificateContext"),
    ("hid.dll", "HidD_GetHidGuid"),
    ("hid.dll", "HidD_GetAttributes"),
    ("hid.dll", "HidD_GetPreparsedData"),
    ("hid.dll", "HidD_FreePreparsedData"),
    ("hid.dll", "HidD_GetProductString"),
    ("hid.dll", "HidD_GetManufacturerString"),
    ("hid.dll", "HidD_GetSerialNumberString"),
    ("hid.dll", "HidD_GetIndexedString"),
    ("hid.dll", "HidD_GetFeature"),
    ("hid.dll", "HidD_SetFeature"),
    ("hid.dll", "HidD_GetInputReport"),
    ("hid.dll", "HidD_SetOutputReport"),
    ("hid.dll", "HidD_SetNumInputBuffers"),
    ("hid.dll", "HidP_GetCaps"),
    ("hid.dll", "HidP_GetButtonCaps"),
    ("hid.dll", "HidP_GetValueCaps"),
    ("hid.dll", "HidP_MaxDataListLength"),
    ("hid.dll", "HidP_GetData"),
    ("avrt.dll", "AvSetMmThreadCharacteristicsW"),
    ("avrt.dll", "AvSetMmThreadCharacteristicsA"),
    ("avrt.dll", "AvSetMmThreadPriority"),
    ("avrt.dll", "AvRevertMmThreadCharacteristics"),
    ("iphlpapi.dll", "GetAdaptersAddresses"),
    ("iphlpapi.dll", "GetAdaptersInfo"),
    ("iphlpapi.dll", "GetBestInterfaceEx"),
    ("iphlpapi.dll", "GetBestInterface"),
    ("uxtheme.dll", "SetWindowTheme"),
    ("uxtheme.dll", "ShouldAppsUseDarkMode"),
    ("uxtheme.dll", "AllowDarkModeForWindow"),
    ("uxtheme.dll", "OpenThemeData"),
    ("uxtheme.dll", "CloseThemeData"),
    ("uxtheme.dll", "SetPreferredAppMode"),
    ("uxtheme.dll", "RefreshImmersiveColorPolicyState"),
    ("uxtheme.dll", "FlushMenuThemes"),
    ("uxtheme.dll", "IsThemeActive"),
    ("uxtheme.dll", "IsAppThemed"),
    ("kernel32.dll", "GetFinalPathNameByHandleW"),
    ("kernel32.dll", "GetDiskFreeSpaceExW"),
    ("kernel32.dll", "K32GetProcessMemoryInfo"),
    ("kernel32.dll", "AddDllDirectory"),
    ("kernel32.dll", "RemoveDllDirectory"),
    ("kernel32.dll", "CreatePipe"),
    ("kernel32.dll", "GetLocaleInfoEx"),
    ("kernel32.dll", "GetUserDefaultLocaleName"),
    ("kernel32.dll", "MoveFileExW"),
    ("kernel32.dll", "PowerCreateRequest"),
    ("kernel32.dll", "PowerSetRequest"),
    ("kernel32.dll", "PowerClearRequest"),
    ("user32.dll", "OpenClipboard"),
    ("user32.dll", "CloseClipboard"),
    ("user32.dll", "EmptyClipboard"),
    ("user32.dll", "GetClipboardData"),
    ("user32.dll", "SetClipboardData"),
    ("user32.dll", "ClipCursor"),
    ("user32.dll", "GetKeyNameTextW"),
    ("user32.dll", "MapVirtualKeyW"),
    ("user32.dll", "ToUnicode"),
    ("user32.dll", "GetKeyboardState"),
    ("user32.dll", "FlashWindowEx"),
    ("user32.dll", "GetSystemMetricsForDpi"),
    ("msvcrt.dll", "strtod"),
    ("msvcrt.dll", "strtoull"),
    ("msvcrt.dll", "strtoll"),
    ("msvcrt.dll", "atoi"),
    ("msvcrt.dll", "atol"),
    ("msvcrt.dll", "atof"),
    ("msvcrt.dll", "sscanf"),
    ("msvcrt.dll", "toupper"),
    ("msvcrt.dll", "isspace"),
    ("msvcrt.dll", "isdigit"),
    ("msvcrt.dll", "isalpha"),
    ("msvcrt.dll", "isalnum"),
    ("msvcrt.dll", "strrchr"),
    ("msvcrt.dll", "strstr"),
    ("msvcrt.dll", "_strnicmp"),
    ("gdi32.dll", "GetDeviceCaps"),
    ("gdi32.dll", "GetObjectW"),
    ("gdi32.dll", "CreateFontIndirectW"),
    ("gdi32.dll", "CreateSolidBrush"),
    ("gdi32.dll", "GetStockObject"),
    ("gdi32.dll", "SetBkMode"),
    ("gdi32.dll", "SetTextColor"),
    ("ws2_32.dll", "WSAConnect"),
    ("ws2_32.dll", "getnameinfo"),
    ("ws2_32.dll", "inet_pton"),
    ("ws2_32.dll", "inet_ntop"),
    ("ole32.dll", "OleInitialize"),
    ("ole32.dll", "OleUninitialize"),
    ("ole32.dll", "CoTaskMemRealloc"),
    ("combase.dll", "RoGetActivationFactory"),
    ("ole32.dll", "RoGetActivationFactory"),
    ("combase.dll", "CoIncrementMTAUsage"),
    ("ole32.dll", "CoIncrementMTAUsage"),
    ("combase.dll", "CoDecrementMTAUsage"),
    ("ole32.dll", "CoDecrementMTAUsage"),
    ("ole32.dll", "RegisterDragDrop"),
    ("ole32.dll", "RevokeDragDrop"),
    ("ole32.dll", "ReleaseStgMedium"),
    ("ntdll.dll", "NtQueryInformationFile"),
    ("combase.dll", "WindowsCreateString"),
    ("combase.dll", "WindowsCreateStringReference"),
    ("combase.dll", "WindowsDeleteString"),
    ("combase.dll", "WindowsDuplicateString"),
    ("combase.dll", "WindowsGetStringRawBuffer"),
    ("combase.dll", "WindowsGetStringLen"),
    ("combase.dll", "CoCreateFreeThreadedMarshaler"),
    ("kernel32.dll", "OpenProcessToken"),
    ("advapi32.dll", "OpenProcessToken"),
    ("advapi32.dll", "GetTokenInformation"),
    ("advapi32.dll", "AdjustTokenPrivileges"),
    ("advapi32.dll", "GetSidSubAuthority"),
    ("advapi32.dll", "GetSidSubAuthorityCount"),
    ("advapi32.dll", "AllocateAndInitializeSid"),
    ("advapi32.dll", "CheckTokenMembership"),
    ("advapi32.dll", "FreeSid"),
    ("advapi32.dll", "LookupPrivilegeValueW"),
    ("advapi32.dll", "RegQueryInfoKeyW"),
    ("advapi32.dll", "RegOpenKeyW"),
    ("advapi32.dll", "GetCurrentHwProfileA"),
    ("opengl32.dll", "wglCreateContext"),
    ("opengl32.dll", "wglDeleteContext"),
    ("opengl32.dll", "wglGetCurrentContext"),
    ("opengl32.dll", "wglGetProcAddress"),
    ("opengl32.dll", "wglMakeCurrent"),
    ("msvcrt.dll", "_close"),
    ("msvcrt.dll", "_localtime64"),
    ("msvcrt.dll", "_lock"),
    ("msvcrt.dll", "_open_osfhandle"),
    ("msvcrt.dll", "_strtoi64"),
    ("msvcrt.dll", "_strtoui64"),
    ("msvcrt.dll", "_time64"),
    ("msvcrt.dll", "_unlock"),
    ("msvcrt.dll", "_wmkdir"),
    ("msvcrt.dll", "_wremove"),
    ("msvcrt.dll", "_wrmdir"),
    ("msvcrt.dll", "isprint"),
    ("msvcrt.dll", "isxdigit"),
    ("msvcrt.dll", "mbstowcs"),
    ("msvcrt.dll", "wcstombs"),
    ("ucrtbase.dll", "_seh_filter_dll"),
    ("ucrtbase.dll", "_hypot"),
    ("ucrtbase.dll", "cosh"),
    ("ucrtbase.dll", "coshf"),
    ("ucrtbase.dll", "fma"),
    ("ucrtbase.dll", "fmaf"),
    ("ucrtbase.dll", "log1p"),
    ("ucrtbase.dll", "log1pf"),
    ("ucrtbase.dll", "sinh"),
    ("ucrtbase.dll", "sinhf"),
    ("kernel32.dll", "CreateProcessA"),
    ("kernel32.dll", "CreateProcessW"),
    ("kernel32.dll", "DeleteProcThreadAttributeList"),
    ("kernel32.dll", "GetConsoleWindow"),
    ("kernel32.dll", "GetExitCodeProcess"),
    ("kernel32.dll", "GetLargePageMinimum"),
    ("kernel32.dll", "InitializeProcThreadAttributeList"),
    ("kernel32.dll", "K32EnumProcessModules"),
    ("kernel32.dll", "K32GetMappedFileNameW"),
    ("kernel32.dll", "K32GetModuleBaseNameA"),
    ("kernel32.dll", "QueryDosDeviceW"),
    ("kernel32.dll", "SetDllDirectoryA"),
    ("kernel32.dll", "SetHandleInformation"),
    ("kernel32.dll", "UpdateProcThreadAttribute"),
    ("kernel32.dll", "DisableThreadLibraryCalls"),
    ("kernel32.dll", "SetThreadErrorMode"),
    ("setupapi.dll", "SetupDiDestroyDeviceInfoList"),
    ("setupapi.dll", "SetupDiEnumDeviceInfo"),
    ("setupapi.dll", "SetupDiGetClassDevsW"),
    ("setupapi.dll", "SetupDiGetDeviceRegistryPropertyW"),
    ("oleaut32.dll", "GetErrorInfo"),
    ("oleaut32.dll", "SetErrorInfo"),
    ("user32.dll", "GetClassInfoExA"),
    ("vcruntime140.dll", "__std_type_info_destroy_list"),
    ("dwmapi.dll", "DwmEnableBlurBehindWindow"),
    ("shell32.dll", "DragAcceptFiles"),
    ("shell32.dll", "SHChangeNotify"),
    ("shell32.dll", "SHCreateItemFromParsingName"),
    ("shell32.dll", "SHFileOperationW"),
    ("shell32.dll", "SHGetPropertyStoreForWindow"),
    ("shell32.dll", "SetCurrentProcessExplicitAppUserModelID"),
    ("shell32.dll", "Shell_NotifyIconGetRect"),
    ("shell32.dll", "Shell_NotifyIconW"),
    ("shlwapi.dll", "AssocQueryStringA"),
    ("shlwapi.dll", "QISearch"),
    ("shlwapi.dll", "SHLoadIndirectString"),
    ("shlwapi.dll", "SHStrDupW"),
    ("oleaut32.dll", "SafeArrayCreateVector"),
    ("oleaut32.dll", "SafeArrayPutElement"),
    ("oleaut32.dll", "SysAllocStringLen"),
    ("kernel32.dll", "SetErrorMode"),
    ("kernel32.dll", "CompareStringOrdinal"),
    ("kernel32.dll", "GetFileTime"),
    ("kernel32.dll", "SystemTimeToFileTime"),
    ("kernel32.dll", "FileTimeToSystemTime"),
    ("kernel32.dll", "FileTimeToLocalFileTime"),
    ("kernel32.dll", "CompareFileTime"),
    ("kernel32.dll", "GetSystemTime"),
    ("kernel32.dll", "GetLocalTime"),
    ("kernel32.dll", "GetLongPathNameW"),
    ("kernel32.dll", "GetShortPathNameW"),
    ("kernel32.dll", "GetDriveTypeW"),
    ("kernel32.dll", "GetLogicalDrives"),
    ("kernel32.dll", "GetVolumeInformationW"),
    ("kernel32.dll", "SetStdHandle"),
    ("kernel32.dll", "AttachConsole"),
    ("kernel32.dll", "GetConsoleScreenBufferInfo"),
    ("kernel32.dll", "SetConsoleTextAttribute"),
    ("kernel32.dll", "SetConsoleCP"),
    ("kernel32.dll", "SetConsoleOutputCP"),
    ("kernel32.dll", "SetConsoleCtrlHandler"),
    ("kernel32.dll", "GetConsoleProcessList"),
    ("kernel32.dll", "GetCurrentProcessorNumber"),
    ("kernel32.dll", "SetThreadAffinityMask"),
    ("kernel32.dll", "SetThreadIdealProcessor"),
    ("kernel32.dll", "AreFileApisANSI"),
    ("kernel32.dll", "GlobalSize"),
    ("kernel32.dll", "SetFileAttributesW"),
    ("kernel32.dll", "GetUserDefaultUILanguage"),
    ("user32.dll", "CallWindowProcW"),
    ("user32.dll", "GetPropW"),
    ("user32.dll", "SetPropW"),
    ("user32.dll", "RemovePropW"),
    ("user32.dll", "GetMessageTime"),
    ("user32.dll", "GetMessageExtraInfo"),
    ("user32.dll", "GetDoubleClickTime"),
    ("user32.dll", "TrackMouseEvent"),
    ("user32.dll", "GetDisplayConfigBufferSizes"),
    ("user32.dll", "QueryDisplayConfig"),
    ("user32.dll", "DisplayConfigGetDeviceInfo"),
    ("user32.dll", "GetRawInputDeviceList"),
    ("user32.dll", "GetRawInputDeviceInfoA"),
    ("user32.dll", "GetRawInputDeviceInfoW"),
    ("user32.dll", "GetRawInputBuffer"),
    ("user32.dll", "DisableProcessWindowsGhosting"),
    ("user32.dll", "IsProcessDPIAware"),
    ("user32.dll", "GetWindowThreadProcessId"),
    ("user32.dll", "GetWindowTextLengthW"),
    ("user32.dll", "GetWindowTextW"),
    ("user32.dll", "IsWindowVisible"),
    ("user32.dll", "IsZoomed"),
    ("user32.dll", "SetFocus"),
    ("user32.dll", "SetForegroundWindow"),
    ("user32.dll", "GetParent"),
    ("user32.dll", "CreateCaret"),
    ("user32.dll", "SetCaretPos"),
    ("user32.dll", "DestroyCaret"),
    ("user32.dll", "CreateIconIndirect"),
    ("user32.dll", "DestroyIcon"),
    ("kernel32.dll", "ConnectNamedPipe"),
    ("kernel32.dll", "PeekNamedPipe"),
    ("kernel32.dll", "SetNamedPipeHandleState"),
    ("kernel32.dll", "DeviceIoControl"),
    ("kernel32.dll", "CopyFileExW"),
    ("kernel32.dll", "MoveFileW"),
    ("kernel32.dll", "MoveFileExA"),
    ("kernel32.dll", "ReplaceFileW"),
    ("kernel32.dll", "CreateSymbolicLinkW"),
    ("kernel32.dll", "GetTempFileNameA"),
    ("kernel32.dll", "SearchPathW"),
    ("kernel32.dll", "GetLocaleInfoW"),
    ("kernel32.dll", "LCIDToLocaleName"),
    ("kernel32.dll", "LocaleNameToLCID"),
    ("kernel32.dll", "GetUserGeoID"),
    ("kernel32.dll", "GetGeoInfoW"),
    ("kernel32.dll", "K32GetModuleFileNameExA"),
    ("kernel32.dll", "K32GetModuleFileNameExW"),
    ("kernel32.dll", "K32GetModuleInformation"),
    ("kernel32.dll", "K32GetPerformanceInfo"),
    ("kernel32.dll", "QueryFullProcessImageNameW"),
    ("kernel32.dll", "GetProcessTimes"),
    ("kernel32.dll", "GetThreadTimes"),
    ("kernel32.dll", "SetPriorityClass"),
    ("kernel32.dll", "TerminateThread"),
    ("msvcrt.dll", "_assert"),
    ("msvcrt.dll", "_chsize"),
    ("msvcrt.dll", "_fstat"),
    ("msvcrt.dll", "_getmaxstdio"),
    ("msvcrt.dll", "_getpid"),
    ("msvcrt.dll", "_gmtime64"),
    ("msvcrt.dll", "_itoa_s"),
    ("msvcrt.dll", "_memicmp"),
    ("msvcrt.dll", "_nextafter"),
    ("msvcrt.dll", "_open"),
    ("msvcrt.dll", "_set_error_mode"),
    ("msvcrt.dll", "_setmaxstdio"),
    ("msvcrt.dll", "_tzset"),
    ("msvcrt.dll", "_vsnprintf_s"),
    ("msvcrt.dll", "_wfsopen"),
    ("msvcrt.dll", "clock"),
    ("msvcrt.dll", "fwprintf"),
    ("msvcrt.dll", "perror"),
    ("msvcrt.dll", "remove"),
    ("msvcrt.dll", "rewind"),
    ("msvcrt.dll", "setbuf"),
    ("msvcrt.dll", "strcat"),
    ("msvcrt.dll", "strcspn"),
    ("msvcrt.dll", "strncat"),
    ("msvcrt.dll", "strpbrk"),
    ("msvcrt.dll", "wcscpy"),
    ("msvcrt.dll", "wcscpy_s"),
    ("msvcrt.dll", "wcstol"),
    ("gdi32.dll", "ChoosePixelFormat"),
    ("gdi32.dll", "CombineRgn"),
    ("gdi32.dll", "CreateBitmap"),
    ("gdi32.dll", "CreatePolygonRgn"),
    ("gdi32.dll", "CreateRectRgn"),
    ("gdi32.dll", "GetDIBits"),
    ("gdi32.dll", "GetPixel"),
    ("gdi32.dll", "SetDIBitsToDevice"),
    ("gdi32.dll", "SetPixelFormat"),
    ("gdi32.dll", "SwapBuffers"),
    ("ws2_32.dll", "getaddrinfo"),
    ("ws2_32.dll", "freeaddrinfo"),
    ("user32.dll", "ActivateKeyboardLayout"),
    ("user32.dll", "AllowSetForegroundWindow"),
    ("user32.dll", "AttachThreadInput"),
    ("user32.dll", "CallNextHookEx"),
    ("user32.dll", "CloseTouchInputHandle"),
    ("user32.dll", "CreateIconFromResourceEx"),
    ("user32.dll", "CreatePopupMenu"),
    ("user32.dll", "DestroyMenu"),
    ("user32.dll", "DialogBoxIndirectParamW"),
    ("user32.dll", "DrawTextW"),
    ("user32.dll", "EndDialog"),
    ("user32.dll", "EnumChildWindows"),
    ("user32.dll", "EnumWindows"),
    ("user32.dll", "GetDCEx"),
    ("user32.dll", "GetDlgItem"),
    ("user32.dll", "GetKeyboardLayout"),
    ("user32.dll", "GetKeyboardLayoutList"),
    ("user32.dll", "GetMenuItemCount"),
    ("user32.dll", "GetMenuItemInfoW"),
    ("user32.dll", "GetMenuItemRect"),
    ("user32.dll", "GetPointerPenInfo"),
    ("user32.dll", "GetPointerType"),
    ("user32.dll", "GetTouchInputInfo"),
    ("user32.dll", "GetUpdateRect"),
    ("user32.dll", "InsertMenuItemW"),
    ("user32.dll", "IsClipboardFormatAvailable"),
    ("user32.dll", "LogicalToPhysicalPointForPerMonitorDPI"),
    ("user32.dll", "MapVirtualKeyA"),
    ("user32.dll", "MapVirtualKeyExA"),
    ("user32.dll", "MessageBeep"),
    ("user32.dll", "PhysicalToLogicalPointForPerMonitorDPI"),
    ("user32.dll", "PostThreadMessageW"),
    ("user32.dll", "RegisterClipboardFormatA"),
    ("user32.dll", "RegisterDeviceNotificationW"),
    ("user32.dll", "RegisterTouchWindow"),
    ("user32.dll", "RemoveMenu"),
    ("user32.dll", "SendInput"),
    ("user32.dll", "SetMenuInfo"),
    ("user32.dll", "SetMenuItemInfoW"),
    ("user32.dll", "SetWindowDisplayAffinity"),
    ("user32.dll", "SetWindowRgn"),
    ("user32.dll", "SetWindowsHookExA"),
    ("user32.dll", "SystemParametersInfoA"),
    ("user32.dll", "ToUnicodeEx"),
    ("user32.dll", "TrackPopupMenuEx"),
    ("user32.dll", "UnhookWindowsHookEx"),
    ("user32.dll", "UnregisterDeviceNotification"),
    ("user32.dll", "WindowFromDC"),
    ("user32.dll", "WindowFromPoint"),
    ("mfplat.dll", "MFStartup"),
    ("mfplat.dll", "MFShutdown"),
    ("mfplat.dll", "MFLockPlatform"),
    ("mfplat.dll", "MFUnlockPlatform"),
    ("mfplat.dll", "MFCreateAttributes"),
    ("mfplat.dll", "MFCreateMediaType"),
    ("mfplat.dll", "MFCreateMemoryBuffer"),
    ("mfplat.dll", "MFCreateAlignedMemoryBuffer"),
    ("mfplat.dll", "MFCreateSample"),
    ("mfplat.dll", "MFCreateAsyncResult"),
    ("mfreadwrite.dll", "MFCreateSourceReaderFromURL"),
    ("mfreadwrite.dll", "MFCreateSourceReaderFromByteStream"),
    ("kernel32.dll", "FindResourceA"),
    ("kernel32.dll", "FindResourceW"),
    ("kernel32.dll", "FindResourceExA"),
    ("kernel32.dll", "FindResourceExW"),
    ("kernel32.dll", "LoadResource"),
    ("kernel32.dll", "SizeofResource"),
    ("kernel32.dll", "LockResource"),
    ("kernel32.dll", "FreeResource"),
    ("kernel32.dll", "EnumResourceNamesW"),
    ("kernelbase.dll", "FindResourceA"),
    ("kernelbase.dll", "FindResourceW"),
    ("kernelbase.dll", "FindResourceExA"),
    ("kernelbase.dll", "FindResourceExW"),
    ("kernelbase.dll", "LoadResource"),
    ("kernelbase.dll", "SizeofResource"),
    ("kernelbase.dll", "LockResource"),
    ("kernelbase.dll", "FreeResource"),
    ("kernelbase.dll", "EnumResourceNamesW"),
    ("winhttp.dll", "WinHttpCheckPlatform"),
    ("winhttp.dll", "WinHttpOpen"),
    ("winhttp.dll", "WinHttpConnect"),
    ("winhttp.dll", "WinHttpOpenRequest"),
    ("winhttp.dll", "WinHttpCloseHandle"),
    ("winhttp.dll", "WinHttpSetTimeouts"),
    ("winhttp.dll", "WinHttpSetOption"),
    ("winhttp.dll", "WinHttpQueryOption"),
    ("winhttp.dll", "WinHttpAddRequestHeaders"),
    ("winhttp.dll", "WinHttpSendRequest"),
    ("winhttp.dll", "WinHttpReceiveResponse"),
    ("winhttp.dll", "WinHttpQueryHeaders"),
    ("winhttp.dll", "WinHttpQueryDataAvailable"),
    ("winhttp.dll", "WinHttpReadData"),
    ("winhttp.dll", "WinHttpCrackUrl"),
    ("winhttp.dll", "WinHttpGetIEProxyConfigForCurrentUser"),
    ("winhttp.dll", "WinHttpGetDefaultProxyConfiguration"),
    ("wininet.dll", "InternetGetConnectedState"),
    ("wininet.dll", "InternetCheckConnectionA"),
    ("wininet.dll", "InternetCheckConnectionW"),
    ("wininet.dll", "InternetOpenA"),
    ("wininet.dll", "InternetOpenW"),
    ("wininet.dll", "InternetConnectA"),
    ("wininet.dll", "InternetConnectW"),
    ("wininet.dll", "HttpOpenRequestA"),
    ("wininet.dll", "HttpOpenRequestW"),
    ("wininet.dll", "InternetOpenUrlA"),
    ("wininet.dll", "InternetOpenUrlW"),
    ("wininet.dll", "HttpAddRequestHeadersA"),
    ("wininet.dll", "HttpAddRequestHeadersW"),
    ("wininet.dll", "HttpSendRequestA"),
    ("wininet.dll", "HttpSendRequestW"),
    ("wininet.dll", "HttpQueryInfoA"),
    ("wininet.dll", "HttpQueryInfoW"),
    ("wininet.dll", "InternetQueryDataAvailable"),
    ("wininet.dll", "InternetReadFile"),
    ("wininet.dll", "InternetSetOptionA"),
    ("wininet.dll", "InternetSetOptionW"),
    ("wininet.dll", "InternetQueryOptionA"),
    ("wininet.dll", "InternetQueryOptionW"),
    ("wininet.dll", "InternetCloseHandle"),
    ("wininet.dll", "InternetCrackUrlA"),
    ("wininet.dll", "InternetCrackUrlW"),
    ("secur32.dll", "GetUserNameExA"),
    ("secur32.dll", "GetUserNameExW"),
    ("secur32.dll", "GetComputerObjectNameA"),
    ("secur32.dll", "GetComputerObjectNameW"),
    ("secur32.dll", "AcquireCredentialsHandleA"),
    ("secur32.dll", "AcquireCredentialsHandleW"),
    ("secur32.dll", "FreeCredentialsHandle"),
    ("secur32.dll", "InitializeSecurityContextA"),
    ("secur32.dll", "InitializeSecurityContextW"),
    ("secur32.dll", "DeleteSecurityContext"),
    ("secur32.dll", "QueryContextAttributesA"),
    ("secur32.dll", "QueryContextAttributesW"),
    ("secur32.dll", "EnumerateSecurityPackagesA"),
    ("secur32.dll", "EnumerateSecurityPackagesW"),
    ("secur32.dll", "QuerySecurityPackageInfoA"),
    ("secur32.dll", "QuerySecurityPackageInfoW"),
    ("secur32.dll", "FreeContextBuffer"),
    ("sspicli.dll", "GetUserNameExA"),
    ("sspicli.dll", "GetUserNameExW"),
    ("sspicli.dll", "GetComputerObjectNameA"),
    ("sspicli.dll", "GetComputerObjectNameW"),
    ("sspicli.dll", "AcquireCredentialsHandleA"),
    ("sspicli.dll", "AcquireCredentialsHandleW"),
    ("sspicli.dll", "FreeCredentialsHandle"),
    ("sspicli.dll", "InitializeSecurityContextA"),
    ("sspicli.dll", "InitializeSecurityContextW"),
    ("sspicli.dll", "DeleteSecurityContext"),
    ("sspicli.dll", "QueryContextAttributesA"),
    ("sspicli.dll", "QueryContextAttributesW"),
    ("sspicli.dll", "EnumerateSecurityPackagesA"),
    ("sspicli.dll", "EnumerateSecurityPackagesW"),
    ("sspicli.dll", "QuerySecurityPackageInfoA"),
    ("sspicli.dll", "QuerySecurityPackageInfoW"),
    ("sspicli.dll", "FreeContextBuffer"),
    ("userenv.dll", "GetUserProfileDirectoryA"),
    ("userenv.dll", "GetUserProfileDirectoryW"),
    ("userenv.dll", "GetDefaultUserProfileDirectoryA"),
    ("userenv.dll", "GetDefaultUserProfileDirectoryW"),
    ("userenv.dll", "GetProfilesDirectoryA"),
    ("userenv.dll", "GetProfilesDirectoryW"),
    ("userenv.dll", "GetAllUsersProfileDirectoryA"),
    ("userenv.dll", "GetAllUsersProfileDirectoryW"),
    ("userenv.dll", "CreateEnvironmentBlock"),
    ("userenv.dll", "DestroyEnvironmentBlock"),
    ("netapi32.dll", "NetApiBufferAllocate"),
    ("netapi32.dll", "NetApiBufferFree"),
    ("netapi32.dll", "NetGetJoinInformation"),
    ("netapi32.dll", "NetWkstaGetInfo"),
    ("netapi32.dll", "NetUserGetInfo"),
    ("dnsapi.dll", "DnsQuery_A"),
    ("dnsapi.dll", "DnsQuery_W"),
    ("dnsapi.dll", "DnsQuery_UTF8"),
    ("dnsapi.dll", "DnsRecordListFree"),
    ("dnsapi.dll", "DnsFree"),
    ("dnsapi.dll", "DnsFlushResolverCache"),
    // Entry #127: sdl3 / raylib / wgpu-native 100% standalone HLE coverage
    ("version.dll", "GetFileVersionInfoSizeA"),
    ("version.dll", "GetFileVersionInfoA"),
    ("version.dll", "VerQueryValueA"),
    ("setupapi.dll", "SetupDiGetClassDevsA"),
    ("setupapi.dll", "SetupDiGetDeviceInstanceIdA"),
    ("setupapi.dll", "CM_Locate_DevNodeA"),
    ("setupapi.dll", "CM_Get_Parent"),
    ("setupapi.dll", "CM_Get_Device_IDA"),
    ("imm32.dll", "ImmSetCompositionStringW"),
    ("imm32.dll", "ImmGetCandidateListW"),
    ("imm32.dll", "ImmGetCompositionFontW"),
    ("imm32.dll", "ImmGetIMEFileNameA"),
    ("ole32.dll", "CLSIDFromString"),
    ("shell32.dll", "DragFinish"),
    ("shell32.dll", "DragQueryPoint"),
    ("shell32.dll", "SHBrowseForFolderW"),
    ("shell32.dll", "SHGetPathFromIDListW"),
    ("gdi32.dll", "GetPixelFormat"),
    ("gdi32.dll", "DescribePixelFormat"),
    ("gdi32.dll", "CreateDCW"),
    ("gdi32.dll", "GetDeviceGammaRamp"),
    ("gdi32.dll", "SetDeviceGammaRamp"),
    ("gdi32.dll", "GetICMProfileW"),
    ("gdi32.dll", "GetTextMetricsW"),
    ("gdi32.dll", "GetTextExtentPoint32A"),
    ("gdi32.dll", "SetPixel"),
    ("kernel32.dll", "SetThreadExecutionState"),
    ("kernel32.dll", "SetEndOfFile"),
    ("kernel32.dll", "GetStringTypeW"),
    ("kernel32.dll", "ReadConsoleW"),
    ("kernel32.dll", "LCMapStringW"),
    ("kernel32.dll", "CompareStringW"),
    ("kernel32.dll", "CompareStringA"),
    ("kernel32.dll", "UnhandledExceptionFilter"),
    ("kernel32.dll", "SystemTimeToTzSpecificLocalTime"),
    ("kernel32.dll", "RtlPcToFileHeader"),
    ("kernel32.dll", "GetLocaleInfoA"),
    ("kernel32.dll", "GetSystemPowerStatus"),
    ("kernel32.dll", "GenerateConsoleCtrlEvent"),
    ("kernel32.dll", "IsWow64Process"),
    ("kernel32.dll", "MulDiv"),
    ("kernel32.dll", "FreeLibraryAndExitThread"),
    ("user32.dll", "BringWindowToTop"),
    ("user32.dll", "ChangeDisplaySettingsExW"),
    ("user32.dll", "ChangeWindowMessageFilterEx"),
    ("user32.dll", "CheckMenuItem"),
    ("user32.dll", "CreateIconFromResource"),
    ("user32.dll", "DeleteMenu"),
    ("user32.dll", "DestroyCursor"),
    ("user32.dll", "EnableMenuItem"),
    ("user32.dll", "EnableWindow"),
    ("user32.dll", "EnumClipboardFormats"),
    ("user32.dll", "EnumDisplayDevicesW"),
    ("user32.dll", "EnumDisplaySettingsExW"),
    ("user32.dll", "FlashWindow"),
    ("user32.dll", "GetActiveWindow"),
    ("user32.dll", "GetClassInfoExW"),
    ("user32.dll", "GetClassLongPtrW"),
    ("user32.dll", "GetClipCursor"),
    ("user32.dll", "GetClipboardFormatNameA"),
    ("user32.dll", "GetClipboardSequenceNumber"),
    ("user32.dll", "GetDesktopWindow"),
    ("user32.dll", "GetFocus"),
    ("user32.dll", "GetLayeredWindowAttributes"),
    ("user32.dll", "GetMenu"),
    ("user32.dll", "GetMessagePos"),
    ("user32.dll", "GetQueueStatus"),
    ("user32.dll", "GetWindowPlacement"),
    ("user32.dll", "InsertMenuW"),
    ("user32.dll", "IntersectRect"),
    ("user32.dll", "LoadImageW"),
    ("user32.dll", "MonitorFromPoint"),
    ("user32.dll", "OffsetRect"),
    ("user32.dll", "PtInRect"),
    ("user32.dll", "RegisterClipboardFormatW"),
    ("user32.dll", "RegisterWindowMessageA"),
    ("user32.dll", "RegisterWindowMessageW"),
    ("user32.dll", "SetActiveWindow"),
    ("user32.dll", "SetLayeredWindowAttributes"),
    ("user32.dll", "SetParent"),
    ("user32.dll", "SetRect"),
    ("user32.dll", "SetRectEmpty"),
    ("user32.dll", "SetWindowPlacement"),
    ("user32.dll", "SetWindowsHookExW"),
    ("user32.dll", "TrackPopupMenu"),
    ("user32.dll", "ValidateRect"),
    ("user32.dll", "WaitMessage"),
    // Entry #128: Alacritty 100% standalone HLE coverage + Entry #126 wintrust/imagehlp
    ("kernel32.dll", "GetProcessId"),
    ("kernel32.dll", "RegisterWaitForSingleObject"),
    ("kernel32.dll", "UnregisterWait"),
    ("kernel32.dll", "ReadDirectoryChangesW"),
    ("kernel32.dll", "WriteFileEx"),
    ("kernel32.dll", "GetWindowsDirectoryW"),
    ("kernel32.dll", "CreatePseudoConsole"),
    ("kernel32.dll", "ResizePseudoConsole"),
    ("kernel32.dll", "ClosePseudoConsole"),
    ("advapi32.dll", "RevertToSelf"),
    ("advapi32.dll", "ImpersonateAnonymousToken"),
    ("ntdll.dll", "NtOpenFile"),
    ("ntdll.dll", "NtCreateNamedPipeFile"),
    ("opengl32.dll", "wglShareLists"),
    ("opengl32.dll", "wglGetCurrentDC"),
    ("user32.dll", "GetClassNameW"),
    ("user32.dll", "RedrawWindow"),
    ("user32.dll", "MonitorFromRect"),
    ("user32.dll", "MapVirtualKeyExW"),
    ("user32.dll", "MsgWaitForMultipleObjectsEx"),
    ("user32.dll", "GetSystemMenu"),
    ("user32.dll", "InvalidateRgn"),
    ("imm32.dll", "ImmAssociateContextEx"),
    ("ucrtbase.dll", "_hypotf"),
    ("wintrust.dll", "WinVerifyTrust"),
    ("wintrust.dll", "WinVerifyTrustEx"),
    ("wintrust.dll", "WTHelperProvDataFromStateData"),
    ("wintrust.dll", "WTHelperGetProvSignerFromChain"),
    ("wintrust.dll", "WTHelperGetProvCertFromChain"),
    ("wintrust.dll", "CryptCATAdminAcquireContext"),
    ("wintrust.dll", "CryptCATAdminAcquireContext2"),
    ("wintrust.dll", "CryptCATAdminReleaseContext"),
    ("wintrust.dll", "CryptCATAdminEnumCatalogFromHash"),
    ("wintrust.dll", "CryptCATAdminReleaseCatalogContext"),
    ("wintrust.dll", "CryptCATCatalogInfoFromContext"),
    ("imagehlp.dll", "CheckSumMappedFile"),
    ("imagehlp.dll", "ImageNtHeader"),
    ("imagehlp.dll", "MakeSureDirectoryPathExists"),
    // Entry #129: ripgrep + jq 100% standalone Linux HLE coverage
    ("kernel32.dll", "GetComputerNameExW"),
    ("ntdll.dll", "NtQueryVolumeInformationFile"),
    ("shlwapi.dll", "PathIsRelativeA"),
    ("ucrtbase.dll", "mbrtowc"),
    ("ucrtbase.dll", "mbsrtowcs"),
    ("ucrtbase.dll", "wcrtomb"),
    ("ucrtbase.dll", "__p__environ"),
    ("ucrtbase.dll", "__p__wenviron"),
    ("ucrtbase.dll", "_fullpath"),
    ("ucrtbase.dll", "_lock_file"),
    ("ucrtbase.dll", "_stat64"),
    ("ucrtbase.dll", "_unlock_file"),
    ("ucrtbase.dll", "_j0"),
    ("ucrtbase.dll", "_j1"),
    ("ucrtbase.dll", "_jn"),
    ("ucrtbase.dll", "_y0"),
    ("ucrtbase.dll", "_y1"),
    ("ucrtbase.dll", "_yn"),
    ("ucrtbase.dll", "acosh"),
    ("ucrtbase.dll", "asinh"),
    ("ucrtbase.dll", "atanh"),
    ("ucrtbase.dll", "erf"),
    ("ucrtbase.dll", "erfc"),
    ("ucrtbase.dll", "expm1"),
    ("ucrtbase.dll", "fdim"),
    ("ucrtbase.dll", "fmax"),
    ("ucrtbase.dll", "fmin"),
    ("ucrtbase.dll", "frexp"),
    ("ucrtbase.dll", "logb"),
    ("ucrtbase.dll", "modf"),
    ("ucrtbase.dll", "nearbyint"),
    ("ucrtbase.dll", "nextafter"),
    ("ucrtbase.dll", "remainder"),
    ("ucrtbase.dll", "tgamma"),
    ("ucrtbase.dll", "__intrinsic_setjmp"),
    ("ucrtbase.dll", "raise"),
    ("ucrtbase.dll", "__stdio_common_vfprintf"),
    ("ucrtbase.dll", "__stdio_common_vsprintf"),
    ("ucrtbase.dll", "_isatty"),
    ("ucrtbase.dll", "_setmode"),
    ("ucrtbase.dll", "clearerr"),
    ("ucrtbase.dll", "strspn"),
    ("ucrtbase.dll", "wcsnlen"),
    ("ucrtbase.dll", "__daylight"),
    ("ucrtbase.dll", "__timezone"),
    ("ucrtbase.dll", "__tzname"),
    ("ucrtbase.dll", "_localtime64_s"),
    ("ucrtbase.dll", "_mkgmtime64"),
    ("ucrtbase.dll", "_mktime64"),
    ("ucrtbase.dll", "rand_s"),
    // Entry #139: glfw3.dll, fd.exe, bat.exe, duckdb.exe 100% standalone Linux HLE coverage
    ("vcruntime140.dll", "strstr"),
    ("ucrtbase.dll", "__stdio_common_vsscanf"),
    ("ucrtbase.dll", "fmaxf"),
    ("ucrtbase.dll", "fminf"),
    ("msvcrt.dll", "strtok"),
    ("ntdll.dll", "RtlPcToFileHeader"),
    ("advapi32.dll", "IsValidSid"),
    ("advapi32.dll", "GetSidIdentifierAuthority"),
    ("advapi32.dll", "EqualSid"),
    ("advapi32.dll", "IsWellKnownSid"),
    ("advapi32.dll", "ImpersonateSelf"),
    ("advapi32.dll", "OpenThreadToken"),
    ("advapi32.dll", "MapGenericMask"),
    ("advapi32.dll", "GetNamedSecurityInfoW"),
    ("advapi32.dll", "AccessCheck"),
    ("advapi32.dll", "SystemFunction036"),
    ("kernel32.dll", "GetConsoleCP"),
    ("kernel32.dll", "GetNumberOfConsoleInputEvents"),
    ("kernel32.dll", "ReadConsoleInputW"),
    ("kernel32.dll", "CreateConsoleScreenBuffer"),
    ("kernel32.dll", "SetConsoleActiveScreenBuffer"),
    ("kernel32.dll", "SetConsoleCursorPosition"),
    ("kernel32.dll", "SetConsoleCursorInfo"),
    ("kernel32.dll", "SetConsoleWindowInfo"),
    ("kernel32.dll", "FillConsoleOutputCharacterA"),
    ("kernel32.dll", "FillConsoleOutputAttribute"),
    ("kernel32.dll", "CompareObjectHandles"),
    ("kernel32.dll", "GetPhysicallyInstalledSystemMemory"),
    ("kernel32.dll", "HeapQueryInformation"),
    ("kernel32.dll", "VirtualLock"),
    ("kernel32.dll", "GetVolumeInformationByHandleW"),
    ("kernel32.dll", "GetUserDefaultLCID"),
    ("kernel32.dll", "IsValidLocale"),
    ("kernel32.dll", "EnumSystemLocalesW"),
    ("kernel32.dll", "LCMapStringEx"),
    ("rstrtmgr.dll", "RmStartSession"),
    ("rstrtmgr.dll", "RmRegisterResources"),
    ("rstrtmgr.dll", "RmGetList"),
    ("rstrtmgr.dll", "RmEndSession"),
    ("ws2_32.dll", "WSASocketW"),
    ("ws2_32.dll", "WSAPoll"),
    // Entry #142: uv.exe 100% standalone Linux HLE coverage (29 symbols)
    ("ntdll.dll", "NtCreateFile"),
    ("ntdll.dll", "NtDeviceIoControlFile"),
    ("ntdll.dll", "NtCancelIoFileEx"),
    ("advapi32.dll", "CredWriteW"),
    ("advapi32.dll", "CredReadW"),
    ("advapi32.dll", "CredDeleteW"),
    ("advapi32.dll", "CredFree"),
    ("advapi32.dll", "RegGetValueA"),
    ("advapi32.dll", "RegDeleteTreeW"),
    ("advapi32.dll", "RegCreateKeyTransactedW"),
    ("advapi32.dll", "RegOpenKeyTransactedW"),
    ("advapi32.dll", "LookupPrivilegeValueA"),
    ("kernel32.dll", "GetConsoleCursorInfo"),
    ("kernel32.dll", "LockFileEx"),
    ("kernel32.dll", "UnlockFile"),
    ("kernel32.dll", "SetFileCompletionNotificationModes"),
    ("kernel32.dll", "CreateHardLinkW"),
    ("kernel32.dll", "UnregisterWaitEx"),
    ("kernel32.dll", "GetBinaryTypeW"),
    ("user32.dll", "SendMessageTimeoutW"),
    ("cfgmgr32.dll", "CM_Get_Device_ID_List_SizeW"),
    ("cfgmgr32.dll", "CM_Get_Device_ID_ListW"),
    ("ws2_32.dll", "WSAIoctl"),
    ("ws2_32.dll", "WSASend"),
    ("crypt32.dll", "CertOpenStore"),
    ("crypt32.dll", "CertCreateCertificateChainEngine"),
    ("crypt32.dll", "CertFreeCertificateChainEngine"),
    ("crypt32.dll", "CertSetCertificateContextProperty"),
    ("crypt32.dll", "CertAddEncodedCertificateToStore"),
    // Entry #144: ruff, zstd, hyperfine, yq, esbuild 100% standalone Linux HLE batch
    ("kernel32.dll", "ScrollConsoleScreenBufferW"),
    ("kernel32.dll", "CreateJobObjectW"),
    ("kernel32.dll", "AssignProcessToJobObject"),
    ("kernel32.dll", "QueryInformationJobObject"),
    ("kernel32.dll", "CreateWaitableTimerA"),
    ("kernel32.dll", "GetErrorMode"),
    ("kernel32.dll", "SetProcessPriorityBoost"),
    ("kernel32.dll", "WerSetFlags"),
    ("kernel32.dll", "WerGetFlags"),
    ("kernel32.dll", "AddVectoredContinueHandler"),
    ("kernel32.dll", "RemoveVectoredContinueHandler"),
    ("kernel32.dll", "RaiseFailFastException"),
    ("ntdll.dll", "RtlAddVectoredContinueHandler"),
    ("ntdll.dll", "RtlRemoveVectoredContinueHandler"),
    ("ntdll.dll", "RtlGetCurrentPeb"),
    ("msvcrt.dll", "_XcptFilter"),
    ("msvcrt.dll", "_chmod"),
    ("msvcrt.dll", "_mkdir"),
    ("msvcrt.dll", "_utime64"),
    ("msvcrt.dll", "getchar"),
    ("kernel32.dll", "Process32FirstW"),
    ("kernel32.dll", "Process32NextW"),
    ("kernel32.dll", "Process32First"),
    ("kernel32.dll", "Process32Next"),
    ("ws2_32.dll", "WSAEnumProtocolsW"),
    ("ws2_32.dll", "WSAEnumProtocolsA"),
    // Entry #145: Go Windows directory listing & NT directory query
    ("ntdll.dll", "NtQueryDirectoryFile"),
    ("ntdll.dll", "NtQueryDirectoryFileEx"),
    // Entry #147: typst, starship, delta, lazygit Win64 ABI HLE batch
    ("kernel32.dll", "GetTimeZoneInformationForYear"),
    ("kernel32.dll", "SetInformationJobObject"),
    ("kernel32.dll", "ExpandEnvironmentStringsW"),
    ("kernel32.dll", "VerifyVersionInfoA"),
    ("kernel32.dll", "UnlockFileEx"),
    ("kernel32.dll", "VirtualQueryEx"),
    ("kernel32.dll", "HeapCompact"),
    ("kernel32.dll", "GetSystemTimes"),
    ("kernel32.dll", "GetProcessIoCounters"),
    ("kernel32.dll", "ReadProcessMemory"),
    ("crypt32.dll", "CertAddCertificateContextToStore"),
    ("crypt32.dll", "CertDuplicateStore"),
    ("crypt32.dll", "CertDuplicateCertificateChain"),
    ("secur32.dll", "AcceptSecurityContext"),
    ("secur32.dll", "EncryptMessage"),
    ("secur32.dll", "DecryptMessage"),
    ("secur32.dll", "CompleteAuthToken"),
    ("secur32.dll", "LsaEnumerateLogonSessions"),
    ("secur32.dll", "LsaGetLogonSessionData"),
    ("secur32.dll", "LsaFreeReturnBuffer"),
    ("ws2_32.dll", "WSARecv"),
    ("ws2_32.dll", "WSADuplicateSocketW"),
    ("advapi32.dll", "GetUserNameW"),
    ("advapi32.dll", "CreateWellKnownSid"),
    ("advapi32.dll", "GetLengthSid"),
    ("advapi32.dll", "CopySid"),
    ("advapi32.dll", "LookupAccountSidW"),
    ("advapi32.dll", "DuplicateToken"),
    ("advapi32.dll", "DuplicateTokenEx"),
    ("advapi32.dll", "GetFileSecurityW"),
    ("advapi32.dll", "GetSecurityInfo"),
    ("advapi32.dll", "CryptAcquireContextA"),
    ("shlwapi.dll", "PathIsNetworkPathW"),
    ("setupapi.dll", "SetupDiEnumDeviceInterfaces"),
    ("setupapi.dll", "SetupDiGetDeviceInterfaceDetailW"),
    ("pdh.dll", "PdhOpenQueryA"),
    ("pdh.dll", "PdhOpenQueryW"),
    ("pdh.dll", "PdhCloseQuery"),
    ("pdh.dll", "PdhAddEnglishCounterW"),
    ("pdh.dll", "PdhRemoveCounter"),
    ("pdh.dll", "PdhCollectQueryData"),
    ("pdh.dll", "PdhGetFormattedCounterValue"),
    ("pdh.dll", "PdhEnumObjectsW"),
    ("psapi.dll", "GetModuleFileNameExW"),
    ("psapi.dll", "GetProcessMemoryInfo"),
    ("psapi.dll", "GetPerformanceInfo"),
    ("powrprof.dll", "CallNtPowerInformation"),
    ("iphlpapi.dll", "GetIfTable2"),
    ("iphlpapi.dll", "GetIfEntry2"),
    ("iphlpapi.dll", "FreeMibTable"),
    ("netapi32.dll", "NetUserEnum"),
    ("netapi32.dll", "NetUserGetLocalGroups"),
    ("ole32.dll", "CoInitializeSecurity"),
    ("ole32.dll", "CoSetProxyBlanket"),
    ("ntdll.dll", "RtlGetNtVersionNumbers"),
    ("ntdll.dll", "NtQuerySystemInformation"),
    ("ntdll.dll", "NtQueryInformationProcess"),
    ("vcruntime140.dll", "wcschr"),
    ("vcruntime140.dll", "memchr"),
    ("vcruntime140.dll", "strchr"),
    ("vcruntime140.dll", "strrchr"),
    ("ucrtbase.dll", "_wtoi64"),
    ("ucrtbase.dll", "_dsign"),
    ("ucrtbase.dll", "isupper"),
    ("ucrtbase.dll", "islower"),
    ("ucrtbase.dll", "ispunct"),
    ("ucrtbase.dll", "iscntrl"),
    ("ucrtbase.dll", "wcsncmp"),
    ("ucrtbase.dll", "_msize"),
    ("ucrtbase.dll", "_difftime64"),
    ("ucrtbase.dll", "_getdrive"),
    ("ucrtbase.dll", "_wchmod"),
    ("ucrtbase.dll", "_waccess"),
    ("ucrtbase.dll", "_chsize_s"),
    ("ucrtbase.dll", "__stdio_common_vsprintf_s"),
    ("ucrtbase.dll", "__stdio_common_vsnprintf_s"),
    ("pdh.dll", "PdhCollectQueryDataEx"),
    ("kernel32.dll", "ReOpenFile"),
    ("kernel32.dll", "RtlAddFunctionTable"),
    ("kernel32.dll", "RtlDeleteFunctionTable"),
    ("kernel32.dll", "FindFirstVolumeW"),
    ("kernel32.dll", "FindNextVolumeW"),
    ("kernel32.dll", "FindVolumeClose"),
    ("kernel32.dll", "GetVolumeNameForVolumeMountPointW"),
    ("kernel32.dll", "GetVolumePathNamesForVolumeNameW"),
    ("kernel32.dll", "GetVolumePathNameW"),
    ("kernel32.dll", "GetDiskFreeSpaceW"),
    ("kernel32.dll", "GetPriorityClass"),
    ("kernel32.dll", "GetCompressedFileSizeW"),
    ("kernel32.dll", "GetLogicalProcessorInformation"),
    ("kernel32.dll", "GetUserPreferredUILanguages"),
    ("kernel32.dll", "DisconnectNamedPipe"),
    ("iphlpapi.dll", "GetTcpTable2"),
    ("advapi32.dll", "InitializeSecurityDescriptor"),
    ("advapi32.dll", "GetSecurityDescriptorControl"),
    ("advapi32.dll", "SetSecurityDescriptorControl"),
    ("advapi32.dll", "GetSecurityDescriptorOwner"),
    ("advapi32.dll", "SetSecurityDescriptorOwner"),
    ("advapi32.dll", "GetSecurityDescriptorGroup"),
    ("advapi32.dll", "SetSecurityDescriptorGroup"),
    ("advapi32.dll", "GetSecurityDescriptorDacl"),
    ("advapi32.dll", "SetSecurityDescriptorDacl"),
    ("advapi32.dll", "GetSecurityDescriptorSacl"),
    ("advapi32.dll", "SetSecurityDescriptorSacl"),
    ("advapi32.dll", "InitializeAcl"),
    ("advapi32.dll", "GetAclInformation"),
    ("advapi32.dll", "AddAce"),
    ("advapi32.dll", "GetAce"),
    ("advapi32.dll", "GetSidLengthRequired"),
    ("advapi32.dll", "ConvertSidToStringSidW"),
    ("kernel32.dll", "TerminateJobObject"),
    ("ntdll.dll", "NtResumeProcess"),
    ("ntdll.dll", "NtSetInformationFile"),
    ("kernel32.dll", "DebugBreak"),
    ("kernel32.dll", "GetDateFormatW"),
    ("kernel32.dll", "GetTimeFormatW"),
    ("kernel32.dll", "FindFirstFileExA"),
    ("kernel32.dll", "SetFileAttributesA"),
    ("kernel32.dll", "WriteConsoleOutputA"),
    ("kernel32.dll", "GetActiveProcessorCount"),
    ("kernel32.dll", "CreateNamedPipeA"),
    ("kernel32.dll", "OpenSemaphoreA"),
    ("kernel32.dll", "CompareStringEx"),
    ("kernel32.dll", "CreateThreadpoolWork"),
    ("kernel32.dll", "SubmitThreadpoolWork"),
    ("kernel32.dll", "CloseThreadpoolWork"),
    ("kernel32.dll", "FreeLibraryWhenCallbackReturns"),
    ("kernel32.dll", "QueueUserWorkItem"),
    ("kernel32.dll", "WriteConsoleInputW"),
    ("kernel32.dll", "GetNamedPipeServerProcessId"),
    ("kernel32.dll", "GetNamedPipeClientProcessId"),
    ("kernel32.dll", "GetNamedPipeHandleStateA"),
    ("kernel32.dll", "GetCPInfoExW"),
    ("kernel32.dll", "GetVolumeInformationA"),
    ("kernel32.dll", "GetWindowsDirectoryA"),
    ("kernel32.dll", "RtlCaptureStackBackTrace"),
    ("kernel32.dll", "SearchPathA"),
    ("kernel32.dll", "CopyFileW"),
    ("kernel32.dll", "NeedCurrentDirectoryForExePathW"),
    ("kernel32.dll", "CancelSynchronousIo"),
    ("advapi32.dll", "CryptCreateHash"),
    ("advapi32.dll", "CryptHashData"),
    ("advapi32.dll", "CryptGetHashParam"),
    ("advapi32.dll", "CryptDestroyHash"),
    ("advapi32.dll", "RegEnumKeyW"),
    ("ws2_32.dll", "WSACreateEvent"),
    ("ws2_32.dll", "WSACloseEvent"),
    ("ws2_32.dll", "WSASetEvent"),
    ("ws2_32.dll", "WSAResetEvent"),
    ("ws2_32.dll", "WSAWaitForMultipleEvents"),
    ("ws2_32.dll", "WSAEventSelect"),
    ("ws2_32.dll", "WSAEnumNetworkEvents"),
    ("ws2_32.dll", "WSARecvFrom"),
    ("crypt32.dll", "PFXIsPFXBlob"),
    ("crypt32.dll", "PFXImportCertStore"),
    ("crypt32.dll", "CryptDecodeObjectEx"),
    ("crypt32.dll", "CertFindExtension"),
    ("crypt32.dll", "CryptQueryObject"),
    ("secur32.dll", "InitSecurityInterfaceW"),
    ("dbghelp.dll", "SymGetModuleBase64"),
    ("iphlpapi.dll", "if_nametoindex"),
    ("ole32.dll", "CreateBindCtx"),
    ("ole32.dll", "GetRunningObjectTable"),
    ("user32.dll", "CharPrevExA"),
    ("oleaut32.dll", "SafeArrayDestroy"),
];

fn count_linux_wx_violations(mapped: &MappedPe64Image, arena: &ExecutableThunkArena) -> u64 {
    let mut violations = 0u64;
    if !mapped.is_wx_finalized() || !arena.is_finalized() {
        violations += 1;
    }
    let ranges = [
        (mapped.base_addr(), mapped.aligned_size()),
        (arena.base_addr(), PAGE_SIZE),
    ];
    if let Ok(rwx) = count_rwx_mappings_in_proc_maps(&ranges) {
        violations += rwx;
    } else {
        violations += 1;
    }
    for sec in mapped.section_protections() {
        if sec.protection == PageProtection::ExecuteRead && sec.mapped_bytes == 0 {
            violations += 1;
        }
    }
    violations
}

struct CrtDataInit<'a> {
    cmdline_a: &'a [u8],
    cmdline_w: &'a [u16],
    exe_cstr: &'a [u8],
    exe_wstr: &'a [u16],
    argc: i32,
    argv_ptrs: &'a [usize],
    argv_w_ptrs: &'a [usize],
    env_ptrs_a: &'a [usize],
    env_ptrs_w: &'a [usize],
}

fn build_crt_data(init: &CrtDataInit<'_>) -> CrtDataExports {
    let tz_std = Pin::new(b"UTC\0".to_vec().into_boxed_slice());
    let tz_dst = Pin::new(b"UTC\0".to_vec().into_boxed_slice());
    let tzname = Box::new([tz_std.as_ptr(), tz_dst.as_ptr()]);
    let lconv_dot = Pin::new(b".\0".to_vec().into_boxed_slice());
    let lconv_empty = Pin::new(b"\0".to_vec().into_boxed_slice());
    let dot_ptr = lconv_dot.as_ptr() as usize;
    let empty_ptr = lconv_empty.as_ptr() as usize;
    // MSVCRT `struct lconv`: 10 `char*` pointers, then 8 `char` fields (= CHAR_MAX=127), zero-padded.
    let mut lconv_words = [empty_ptr; 14];
    lconv_words[0] = dot_ptr;
    lconv_words[10] = 0x7F7F_7F7F_7F7F_7F7Fu64 as usize;
    lconv_words[11] = 0;
    lconv_words[12] = 0;
    lconv_words[13] = 0;
    let lconv_buf = Pin::new(Box::new(lconv_words));
    CrtDataExports {
        commode: Box::new(0),
        fmode: Box::new(0),
        acmdln: Box::new(init.cmdline_a.as_ptr()),
        wcmdln: Box::new(init.cmdline_w.as_ptr()),
        argc: Box::new(init.argc),
        argv: Box::new(init.argv_ptrs.as_ptr().cast::<*const u8>()),
        wargv: Box::new(init.argv_w_ptrs.as_ptr().cast::<*const u16>()),
        pgmptr: Box::new(init.exe_cstr.as_ptr()),
        wpgmptr: Box::new(init.exe_wstr.as_ptr()),
        environ: Box::new(init.env_ptrs_a.as_ptr().cast::<*const u8>()),
        wenviron: Box::new(init.env_ptrs_w.as_ptr().cast::<*const u16>()),
        iob: Box::new([0u8; 512]),
        daylight: Box::new(0),
        dstbias: Box::new(0),
        timezone: Box::new(0),
        _tz_std: tz_std,
        _tz_dst: tz_dst,
        tzname,
        errno_val: Box::new(0),
        doserrno_val: Box::new(0),
        _lconv_dot: lconv_dot,
        _lconv_empty: lconv_empty,
        lconv_buf,
    }
}

fn crt_hook_fopen_path(path: &str, mode: &str) -> Result<*mut c_void, i32> {
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    let fd = open_crt_fd_by_path(&env, path, mode)?;
    set_crt_errno(&env, 0);
    // SAFETY: `fd` was just inserted into `env.crt_fds`.
    Ok(unsafe { alloc_crt_stream_for_fd(&env, fd) })
}

fn crt_hook_stream_seek(stream: *mut c_void, offset: i64, origin: i32) -> Result<i64, i32> {
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    if crt_stream_std_fd(&env, stream).is_some() {
        return Err(29);
    }
    let (fd, unget_len) = {
        let streams = env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(st) = streams.get(&(stream as usize)) else {
            return Err(9);
        };
        (st.fd, st.unget_buf.len() as i64)
    };
    let eff_offset = if origin == 1 {
        offset.checked_sub(unget_len).ok_or(22)?
    } else {
        offset
    };
    let new_pos = unsafe { hle_crt_lseeki64(fd, eff_offset, origin) };
    if new_pos < 0 {
        return Err(*env.crt_data.errno_val);
    }
    if let Some(st) = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_mut(&(stream as usize))
    {
        st.unget_buf.clear();
        st.eof = false;
    }
    Ok(new_pos)
}

fn crt_hook_stream_tell(stream: *mut c_void) -> Result<i64, i32> {
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    if crt_stream_std_fd(&env, stream).is_some() {
        return Err(29);
    }
    let mut pos = 0i64;
    if unsafe { hle_crt_fgetpos(stream, &mut pos) } == 0 {
        Ok(pos)
    } else {
        Err(*env.crt_data.errno_val)
    }
}

fn crt_hook_stream_eof(stream: *mut c_void) -> Option<i32> {
    let env = LinuxExecEnv::get_env()?;
    if crt_stream_std_fd(&env, stream).is_some() {
        return Some(0);
    }
    let res = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(stream as usize))
        .map(|st| i32::from(st.eof));
    res
}

fn crt_hook_stream_error(stream: *mut c_void) -> Option<i32> {
    let env = LinuxExecEnv::get_env()?;
    if crt_stream_std_fd(&env, stream).is_some() {
        return Some(0);
    }
    let res = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(stream as usize))
        .map(|st| i32::from(st.err));
    res
}

fn crt_hook_stream_read_byte(
    stream: *mut c_void,
) -> al_hle::win64_os_ext::crt_gdi_ext::CrtReadByte {
    use al_hle::win64_os_ext::crt_gdi_ext::CrtReadByte;
    let Some(env) = LinuxExecEnv::get_env() else {
        return CrtReadByte::UnknownStream;
    };
    if crt_stream_std_fd(&env, stream).is_some() {
        return CrtReadByte::Eof;
    }
    let known = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&(stream as usize));
    if !known {
        return CrtReadByte::UnknownStream;
    }
    let mut b = [0u8; 1];
    if unsafe { read_crt_stream(&env, stream, &mut b) } == 1 {
        return CrtReadByte::Byte(b[0]);
    }
    let is_err = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(stream as usize))
        .is_some_and(|st| st.err);
    if is_err {
        CrtReadByte::Error
    } else {
        CrtReadByte::Eof
    }
}

fn crt_hook_resolve_host_path(raw_path: &str) -> Option<PathBuf> {
    LinuxExecEnv::get_env().map(|env| resolve_linux_path(&env, raw_path))
}

fn crt_hook_malloc(size: usize) -> *mut c_void {
    unsafe { hle_crt_malloc(size) }
}

fn crt_hook_set_errno(code: i32) {
    if let Some(env) = LinuxExecEnv::get_env() {
        set_crt_errno(&env, code);
    }
}

fn crt_hook_chdir_w(raw: &str) -> Result<(), i32> {
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    set_guest_cwd(&env, raw).map_err(|_| 2)
}

fn crt_hook_getcwd_w() -> Option<String> {
    LinuxExecEnv::get_env().map(|env| current_guest_cwd(&env))
}

static LINUX_CRT_HOOKS: al_hle::win64_os_ext::crt_gdi_ext::CrtRuntimeHooks =
    al_hle::win64_os_ext::crt_gdi_ext::CrtRuntimeHooks {
        fopen_path: crt_hook_fopen_path,
        stream_seek: crt_hook_stream_seek,
        stream_tell: crt_hook_stream_tell,
        stream_eof: crt_hook_stream_eof,
        stream_error: crt_hook_stream_error,
        stream_read_byte: crt_hook_stream_read_byte,
        resolve_host_path: crt_hook_resolve_host_path,
        crt_malloc: crt_hook_malloc,
        set_errno: crt_hook_set_errno,
        set_last_error,
        chdir_w: crt_hook_chdir_w,
        getcwd_w: crt_hook_getcwd_w,
    };

struct LinuxCrtHooksGuard;
impl Drop for LinuxCrtHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::crt_gdi_ext::set_runtime_crt_hooks(None);
    }
}

fn gb3_hook_resolve_open_file_path(handle: u64) -> Option<PathBuf> {
    let env = LinuxExecEnv::get_env()?;
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle)
        .cloned()?;
    let guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Some(guard.host_path.clone())
}

fn gb3_hook_is_open_pipe_handle(handle: u64) -> bool {
    LinuxExecEnv::get_env().is_some_and(|env| {
        env.named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&handle)
    })
}

fn gb3_hook_create_pipe_handles() -> Option<(u64, u64)> {
    let env = LinuxExecEnv::get_env()?;
    let pipe = Arc::new(LinuxPipeState {
        buffer: Mutex::new(VecDeque::new()),
    });
    let r = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let w = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let mut pipes = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    pipes.insert(r, Arc::clone(&pipe));
    pipes.insert(w, pipe);
    Some((r, w))
}

fn gb3_hook_heap_alloc_size(ptr: *const c_void) -> Option<usize> {
    let env = LinuxExecEnv::get_env()?;
    let allocs = env.heap_shard(ptr as usize);
    allocs.get(&(ptr as usize)).map(|entry| entry.layout.size())
}

fn gb3_hook_poll_window_input() {
    if let Some(env) = LinuxExecEnv::get_env() {
        pump_virtual_hwnd_events(&env);
    }
}

static LINUX_GODOT_BATCH3_HOOKS: al_hle::win64_os_ext::godot_batch3::GodotBatch3RuntimeHooks =
    al_hle::win64_os_ext::godot_batch3::GodotBatch3RuntimeHooks {
        resolve_open_file_path: gb3_hook_resolve_open_file_path,
        is_open_pipe_handle: gb3_hook_is_open_pipe_handle,
        create_pipe_handles: gb3_hook_create_pipe_handles,
        heap_alloc_size: gb3_hook_heap_alloc_size,
        poll_window_input: gb3_hook_poll_window_input,
    };

struct LinuxGodotBatch3HooksGuard;
impl Drop for LinuxGodotBatch3HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_batch3::set_runtime_hooks(None);
    }
}

fn gb4_hook_winsock_connect(sock: u64, addr: SandboxSockAddr) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    env.winsock.connect(sock, addr, &env.recorder)
}

fn gb4_hook_winsock_set_last_error(err: i32) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.winsock.set_last_error(err);
    }
}

fn gb4_hook_query_open_file_info(
    handle: u64,
) -> Option<al_hle::win64_os_ext::godot_batch4::OpenFileBasicMeta> {
    let env = LinuxExecEnv::get_env()?;
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle)
        .cloned()?;
    let guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let meta = guard.file.metadata().ok()?;
    Some(al_hle::win64_os_ext::godot_batch4::OpenFileBasicMeta {
        size: meta.len(),
        cursor: guard.cursor,
        delete_on_close: guard.delete_on_close,
        is_dir: meta.is_dir(),
        created_100ns: system_time_to_filetime_100ns(meta.created().ok()),
        accessed_100ns: system_time_to_filetime_100ns(meta.accessed().ok()),
        modified_100ns: system_time_to_filetime_100ns(meta.modified().ok()),
    })
}

static LINUX_GODOT_BATCH4_HOOKS: al_hle::win64_os_ext::godot_batch4::GodotBatch4RuntimeHooks =
    al_hle::win64_os_ext::godot_batch4::GodotBatch4RuntimeHooks {
        set_errno: crt_hook_set_errno,
        winsock_connect: gb4_hook_winsock_connect,
        winsock_set_last_error: gb4_hook_winsock_set_last_error,
        query_open_file_info: gb4_hook_query_open_file_info,
    };

struct LinuxGodotBatch4HooksGuard;
impl Drop for LinuxGodotBatch4HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_batch4::set_runtime_hooks(None);
    }
}

fn bw_hook_open_osfhandle(osfhandle: isize, _flags: i32) -> Result<Option<i32>, i32> {
    if osfhandle == 0 || osfhandle == -1 {
        return Err(22);
    }
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    let h = osfhandle as usize as u64;
    let file_arc = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    if let Some(open_arc) = file_arc {
        let fd = env.next_crt_fd.fetch_add(1, Ordering::Relaxed);
        env.crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                fd,
                CrtFdEntry {
                    file: open_arc,
                    win_handle: h,
                },
            );
        return Ok(Some(fd));
    }
    if matches!(
        h,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) || env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h)
    {
        return Ok(None);
    }
    Err(9)
}

fn bw_hook_close_fd(fd: i32) -> Result<bool, i32> {
    let env = LinuxExecEnv::get_env().ok_or(9)?;
    let removed_fd = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&fd);
    let Some(entry) = removed_fd else {
        return Ok(false);
    };
    {
        let mut f = entry
            .file
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = f.file.flush();
    }
    if Arc::strong_count(&entry.file) <= 2 {
        let removed_file = env
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&entry.win_handle);
        drop(entry);
        if let Some(arc) = removed_file {
            if Arc::strong_count(&arc) == 1 {
                let g = arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if g.delete_on_close {
                    let _ = fs::remove_file(&g.host_path);
                }
            }
        }
    }
    Ok(true)
}

fn bw_hook_enum_modules() -> Vec<usize> {
    let Some(env) = LinuxExecEnv::get_env() else {
        return Vec::new();
    };
    let mut out = vec![env.guest_base as usize];
    {
        let mods = env
            .loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &base in mods.keys() {
            if base != env.guest_base {
                out.push(base as usize);
            }
        }
    }
    let hmods = env
        .hmod_to_canonical
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for &h in hmods.keys() {
        out.push(h as usize);
    }
    out
}

fn bw_hook_module_base_name(h_module: *mut c_void) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let full = module_file_name_str(&env, h_module)?;
    let base = full.rsplit(['\\', '/']).next().unwrap_or(&full);
    Some(base.to_owned())
}

fn bw_hook_mapped_file_guest_path(addr: usize) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let a = addr as u64;
    if a >= env.guest_base && a < env.guest_base.saturating_add(env.guest_size) {
        return module_file_name_str(&env, ptr::null_mut());
    }
    {
        let mods = env
            .loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for m in mods.values() {
            if a >= m.base_addr && a < m.base_addr.saturating_add(m.image_size) {
                return Some(m.guest_path.clone());
            }
        }
    }
    {
        let hmods = env
            .hmod_to_canonical
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (&base, canon) in hmods.iter() {
            if a >= base && a < base.saturating_add(0x10000) {
                return Some(format!("C:\\Windows\\System32\\{canon}"));
            }
        }
    }
    let views = env
        .mapped_views
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (&base, view) in views.iter() {
        if a >= base && a < base.saturating_add(view.view_len as u64) {
            if let Some(ref f_arc) = view.file {
                let guard = f_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let fname = guard
                    .host_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("mapped.bin");
                return Some(format!("T:\\{fname}"));
            }
        }
    }
    None
}

fn bw_hook_lookup_window_class(
    key: Result<&str, u16>,
) -> Option<al_hle::win64_os_ext::bgfx_wgpu_100::RuntimeWindowClassMeta> {
    let env = LinuxExecEnv::get_env()?;
    match key {
        Ok(name) => {
            let classes = env
                .window_classes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let &(atom, wndproc) = classes.get(&name.to_ascii_lowercase())?;
            Some(
                al_hle::win64_os_ext::bgfx_wgpu_100::RuntimeWindowClassMeta {
                    atom,
                    wndproc,
                    class_name: name.to_owned(),
                },
            )
        }
        Err(atom) => {
            let wndproc = env
                .atom_to_wndproc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&atom)
                .copied()?;
            Some(
                al_hle::win64_os_ext::bgfx_wgpu_100::RuntimeWindowClassMeta {
                    atom,
                    wndproc,
                    class_name: format!("atom#{atom}"),
                },
            )
        }
    }
}

static LINUX_BGFX_WGPU_HOOKS: al_hle::win64_os_ext::bgfx_wgpu_100::BgfxWgpuRuntimeHooks =
    al_hle::win64_os_ext::bgfx_wgpu_100::BgfxWgpuRuntimeHooks {
        set_errno: crt_hook_set_errno,
        open_osfhandle: bw_hook_open_osfhandle,
        close_fd: bw_hook_close_fd,
        enum_modules: bw_hook_enum_modules,
        module_base_name: bw_hook_module_base_name,
        mapped_file_guest_path: bw_hook_mapped_file_guest_path,
        lookup_window_class: bw_hook_lookup_window_class,
    };

struct LinuxBgfxWgpuHooksGuard;
impl Drop for LinuxBgfxWgpuHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::bgfx_wgpu_100::set_runtime_hooks(None);
    }
}

fn k32_b6_hook_query_file_times(handle: u64) -> Option<(u64, u64, u64)> {
    gb4_hook_query_open_file_info(handle)
        .map(|m| (m.created_100ns, m.accessed_100ns, m.modified_100ns))
}

fn k32_b6_hook_heap_alloc_size(ptr: *const c_void) -> Option<usize> {
    let env = LinuxExecEnv::get_env()?;
    let allocs = env.heap_shard(ptr as usize);
    allocs
        .get(&(ptr as usize))
        .map(|entry| entry.requested_size)
}

fn k32_b6_hook_current_thread_id() -> u32 {
    GuestTeb::current_thread_id()
}

fn k32_b6_hook_current_process_id() -> u32 {
    std::process::id()
}

static LINUX_GODOT_KERNEL32_BATCH6_HOOKS:
    al_hle::win64_os_ext::godot_kernel32_batch6::GodotKernel32Batch6RuntimeHooks =
    al_hle::win64_os_ext::godot_kernel32_batch6::GodotKernel32Batch6RuntimeHooks {
        query_file_times: k32_b6_hook_query_file_times,
        heap_alloc_size: k32_b6_hook_heap_alloc_size,
        current_thread_id: k32_b6_hook_current_thread_id,
        current_process_id: k32_b6_hook_current_process_id,
    };

struct LinuxGodotKernel32Batch6HooksGuard;
impl Drop for LinuxGodotKernel32Batch6HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_kernel32_batch6::set_runtime_hooks(None);
    }
}

static LINUX_GODOT_USER32_BATCH6_HOOKS:
    al_hle::win64_os_ext::godot_user32_batch6::GodotUser32Batch6RuntimeHooks =
    al_hle::win64_os_ext::godot_user32_batch6::GodotUser32Batch6RuntimeHooks {
        current_thread_id: GuestTeb::current_thread_id,
    };

struct LinuxGodotUser32Batch6HooksGuard;
impl Drop for LinuxGodotUser32Batch6HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_user32_batch6::set_runtime_hooks(None);
    }
}

fn k32_final_hook_peek_pipe(handle: u64, out: Option<&mut [u8]>) -> Option<usize> {
    let env = LinuxExecEnv::get_env()?;
    let pipe = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle)
        .cloned()?;
    let buf = pipe
        .buffer
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let avail = buf.len();
    if let Some(dst) = out {
        for (slot, &b) in dst.iter_mut().zip(buf.iter()) {
            *slot = b;
        }
    }
    Some(avail)
}

fn k32_final_hook_is_open_file_or_device_handle(handle: u64) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    matches!(
        handle,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) || env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&handle)
        || env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&handle)
}

fn k32_final_hook_complete_overlapped(
    file_handle: u64,
    overlapped: *mut c_void,
    status: u64,
    bytes: u32,
) {
    if let Some(env) = LinuxExecEnv::get_env() {
        // SAFETY: `overlapped` is a validated guest `OVERLAPPED` pointer.
        unsafe {
            complete_guest_overlapped_status(&env, file_handle, overlapped, status, bytes);
        }
    }
}

fn k32_final_hook_module_file_name(h_module: *mut c_void) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    module_file_name_str(&env, h_module)
}

fn k32_final_hook_module_info(h_module: *mut c_void) -> Option<(usize, u32, usize)> {
    let env = LinuxExecEnv::get_env()?;
    let h = h_module as usize as u64;
    if h_module.is_null() || h == env.guest_base {
        return Some((
            env.guest_base as usize,
            env.guest_size as u32,
            env.guest_entry_va as usize,
        ));
    }
    if let Some(info) = env
        .loaded_guest_modules
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .map(|m| {
            (
                m.base_addr as usize,
                m.image_size as u32,
                m.entry_point_addr.unwrap_or(m.base_addr) as usize,
            )
        })
    {
        return Some(info);
    }
    let has_syn = env
        .hmod_to_canonical
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h);
    has_syn.then_some((h as usize, 0x10000, h as usize))
}

fn k32_final_hook_is_known_thread_handle(handle: u64) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    env.threading.thread_win_tid(handle).is_some()
        || env
            .terminated_thread_exit_codes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&handle)
}

fn k32_final_hook_terminate_thread(handle: u64, exit_code: u32) -> Result<bool, u32> {
    let Some(env) = LinuxExecEnv::get_env() else {
        return Err(ERROR_INVALID_HANDLE);
    };
    let cur_tid = GuestTeb::current_thread_id();
    let is_self =
        handle == ((!1usize) as u64) || env.threading.thread_win_tid(handle) == Some(cur_tid);
    if is_self {
        GuestThreadGuard::stop_main_thread_output();
        let base = env.guest_base;
        let cbs = env.tls_callback_vas.clone();
        drop(env);
        if !THREAD_DETACH_RAN.with(|c| c.replace(true)) {
            // SAFETY: Running guest TLS thread detach callbacks before exiting current thread.
            unsafe {
                run_tls_callbacks(&cbs, base, 3);
            }
        }
        // SAFETY: Unwinds current guest thread cleanly via its exit guard.
        unsafe { exit_current_guest_thread(exit_code) }
    }
    if env.threading.thread_win_tid(handle).is_none() {
        return Err(ERROR_INVALID_HANDLE);
    }
    if let Some(gate) = env
        .suspended_threads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&handle)
    {
        let mut paused = gate
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *paused = false;
        gate.1.notify_all();
    }
    env.terminated_thread_exit_codes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, exit_code);
    Ok(true)
}

fn k32_final_hook_process_handle_thread_counts() -> (u32, u32) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return (1, 1);
    };
    let files = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();
    let pipes = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();
    let finds = env
        .find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();
    let maps = env
        .file_mappings
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();
    let workers = *env
        .active_workers
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let handle_count = (files + pipes + finds + maps + 3).min(u32::MAX as usize) as u32;
    let thread_count = (1 + workers).min(u32::MAX as usize) as u32;
    (handle_count, thread_count)
}

fn k32_final_hook_search_exe_dir() -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let full = module_file_name_str(&env, ptr::null_mut())?;
    let dir = full.rsplit_once(['\\', '/']).map_or("T:\\", |(d, _)| d);
    Some(if dir.is_empty() {
        "T:\\".to_owned()
    } else {
        dir.to_owned()
    })
}

static LINUX_GODOT_KERNEL32_FINAL_HOOKS:
    al_hle::win64_os_ext::godot_kernel32_final::GodotKernel32FinalRuntimeHooks =
    al_hle::win64_os_ext::godot_kernel32_final::GodotKernel32FinalRuntimeHooks {
        is_open_pipe_handle: gb3_hook_is_open_pipe_handle,
        peek_pipe: k32_final_hook_peek_pipe,
        is_open_file_or_device_handle: k32_final_hook_is_open_file_or_device_handle,
        complete_overlapped: k32_final_hook_complete_overlapped,
        module_file_name: k32_final_hook_module_file_name,
        module_info: k32_final_hook_module_info,
        is_known_thread_handle: k32_final_hook_is_known_thread_handle,
        terminate_thread: k32_final_hook_terminate_thread,
        process_handle_thread_counts: k32_final_hook_process_handle_thread_counts,
        search_exe_dir: k32_final_hook_search_exe_dir,
    };

struct LinuxGodotKernel32FinalHooksGuard;
impl Drop for LinuxGodotKernel32FinalHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_kernel32_final::set_runtime_hooks(None);
    }
}

fn gfinal_hook_get_errno() -> i32 {
    LinuxExecEnv::get_env().map_or(0, |env| *env.crt_data.errno_val)
}

fn gfinal_hook_open_fd_flags(raw_path: &str, oflag: i32, _pmode: i32) -> Result<i32, i32> {
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    let norm = raw_path
        .trim()
        .trim_start_matches(r"\\.\")
        .trim_start_matches(r"\\?\");
    if norm.eq_ignore_ascii_case("CONOUT$") {
        return Ok(1);
    }
    if norm.eq_ignore_ascii_case("CONERR$") {
        return Ok(2);
    }
    if norm.eq_ignore_ascii_case("CONIN$") {
        return Ok(0);
    }
    let acc = oflag & 0x0003;
    if acc == 0x0003 {
        return Err(22);
    }
    let read = acc != 0x0001;
    let write = acc == 0x0001 || acc == 0x0002;
    let append = (oflag & 0x0008) != 0;
    let creat = (oflag & 0x0100) != 0;
    let trunc = (oflag & 0x0200) != 0;
    let excl = (oflag & 0x0400) != 0;
    let delete_on_close = (oflag & 0x0040) != 0;

    let mut opts = OpenOptions::new();
    opts.read(read).write(write || append);
    if append {
        opts.append(true);
    }
    if creat && excl {
        opts.create_new(true);
    } else if creat {
        opts.create(true);
    }
    if trunc && write {
        opts.truncate(true);
    }
    let host_path = if norm.eq_ignore_ascii_case("NUL") {
        PathBuf::from("/dev/null")
    } else {
        resolve_linux_path(&env, raw_path)
    };
    let mut file = opts.open(&host_path).map_err(|err| match err.kind() {
        std::io::ErrorKind::NotFound => 2,
        std::io::ErrorKind::PermissionDenied => 13,
        std::io::ErrorKind::AlreadyExists => 17,
        _ => 22,
    })?;
    let init_cursor = if append {
        file.seek(SeekFrom::End(0)).unwrap_or(0)
    } else {
        0
    };
    let win_handle = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let open_arc = Arc::new(Mutex::new(LinuxOpenFile {
        file,
        cursor: init_cursor,
        host_path,
        delete_on_close,
        dir_enum: None,
    }));
    env.files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(win_handle, Arc::clone(&open_arc));
    let fd = env.next_crt_fd.fetch_add(1, Ordering::Relaxed);
    env.crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            fd,
            CrtFdEntry {
                file: open_arc,
                win_handle,
            },
        );
    Ok(fd)
}

fn gfinal_hook_chsize_fd(fd: i32, size: i32) -> Result<(), i32> {
    if size < 0 {
        return Err(22);
    }
    let env = LinuxExecEnv::get_env().ok_or(9)?;
    let file_arc = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file))
        .ok_or(9)?;
    let g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    g.file.set_len(size as u64).map_err(|_| 22)
}

fn gfinal_hook_fstat_fd(
    fd: i32,
) -> Result<al_hle::win64_os_ext::godot_msvcrt_gdi_final::CrtStat32, i32> {
    let env = LinuxExecEnv::get_env().ok_or(9)?;
    let file_arc = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file))
        .ok_or(9)?;
    let g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let meta = g.file.metadata().map_err(|_| 9)?;
    let st_mode = if meta.is_dir() { 0o040755 } else { 0o100644 };
    let to_i32_ts = |t: Result<SystemTime, std::io::Error>| -> i32 {
        system_time_to_unix_secs(t).clamp(0, i64::from(i32::MAX)) as i32
    };
    Ok(al_hle::win64_os_ext::godot_msvcrt_gdi_final::CrtStat32 {
        st_dev: 0,
        st_ino: 0,
        st_mode,
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        _pad0: 0,
        st_rdev: 0,
        st_size: meta.len().min(i32::MAX as u64) as i32,
        st_atime: to_i32_ts(meta.accessed()),
        st_mtime: to_i32_ts(meta.modified()),
        st_ctime: to_i32_ts(meta.created().or_else(|_| meta.modified())),
    })
}

fn gfinal_hook_stream_rewind(stream: *mut c_void) -> Result<(), i32> {
    crt_hook_stream_seek(stream, 0, 0)?;
    if let Some(env) = LinuxExecEnv::get_env() {
        if let Some(st) = env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&(stream as usize))
        {
            st.err = false;
            st.eof = false;
        }
    }
    Ok(())
}

fn gfinal_hook_stream_exists(stream: *mut c_void) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    crt_stream_std_fd(&env, stream).is_some()
        || env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&(stream as usize))
}

fn gfinal_hook_stream_write(stream: *mut c_void, bytes: &[u8]) -> bool {
    // SAFETY: `write_crt_stream` validates `stream` against `env.crt_streams` and stdio slots.
    unsafe { write_crt_stream(stream, bytes) }
}

fn gfinal_hook_assert_abort(_msg: &str, _file: &str, _line: u32) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("msvcrt.dll", "_assert", HleCallDisposition::Handled);
        LinuxExecEnv::record_exit_and_clean_env(env, 3, "crt_assert");
    }
    // SAFETY: `_assert` was invoked on an active guest thread and terminates guest execution cleanly.
    unsafe { exit_current_guest_thread(3) }
}

fn gfinal_hook_winsock_getaddrinfo(
    node: Option<&str>,
    service: Option<&str>,
    af_hint: i32,
    sock_type_hint: i32,
) -> Result<Vec<al_hle::SandboxAddrInfo>, i32> {
    let env = LinuxExecEnv::get_env().ok_or(WSAEINVAL)?;
    env.winsock
        .getaddrinfo(node, service, af_hint, sock_type_hint, &env.recorder)
}

static LINUX_GODOT_MSVCRT_GDI_FINAL_HOOKS:
    al_hle::win64_os_ext::godot_msvcrt_gdi_final::GodotMsvcrtGdiFinalRuntimeHooks =
    al_hle::win64_os_ext::godot_msvcrt_gdi_final::GodotMsvcrtGdiFinalRuntimeHooks {
        set_errno: crt_hook_set_errno,
        get_errno: gfinal_hook_get_errno,
        open_fd_flags: gfinal_hook_open_fd_flags,
        fopen_path: crt_hook_fopen_path,
        chsize_fd: gfinal_hook_chsize_fd,
        fstat_fd: gfinal_hook_fstat_fd,
        resolve_host_path: crt_hook_resolve_host_path,
        stream_rewind: gfinal_hook_stream_rewind,
        stream_exists: gfinal_hook_stream_exists,
        stream_write: gfinal_hook_stream_write,
        assert_abort: gfinal_hook_assert_abort,
        winsock_getaddrinfo: gfinal_hook_winsock_getaddrinfo,
        winsock_set_last_error: gb4_hook_winsock_set_last_error,
    };

struct LinuxGodotMsvcrtGdiFinalHooksGuard;
impl Drop for LinuxGodotMsvcrtGdiFinalHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_msvcrt_gdi_final::set_runtime_hooks(None);
    }
}

fn gu_am_hook_tracked_hwnds() -> Vec<u64> {
    LinuxExecEnv::get_env().map_or_else(Vec::new, |env| {
        env.tracked_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    })
}

fn gu_am_hook_is_dirty_paint(hwnd: u64) -> bool {
    LinuxExecEnv::get_env().is_some_and(|env| {
        env.dirty_paint_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&hwnd)
    })
}

static LINUX_GODOT_USER32_FINAL_A_M_HOOKS:
    al_hle::win64_os_ext::godot_user32_final_a_m::GodotUser32FinalAMRuntimeHooks =
    al_hle::win64_os_ext::godot_user32_final_a_m::GodotUser32FinalAMRuntimeHooks {
        current_thread_id: GuestTeb::current_thread_id,
        current_process_id: std::process::id,
        tracked_hwnds: gu_am_hook_tracked_hwnds,
        is_dirty_paint: gu_am_hook_is_dirty_paint,
    };

struct LinuxGodotUser32FinalAMHooksGuard;
impl Drop for LinuxGodotUser32FinalAMHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_user32_final_a_m::set_runtime_hooks(None);
    }
}

static LINUX_GODOT_USER32_FINAL_N_Z_HOOKS:
    al_hle::win64_os_ext::godot_user32_final_n_z::GodotUser32FinalNZRuntimeHooks =
    al_hle::win64_os_ext::godot_user32_final_n_z::GodotUser32FinalNZRuntimeHooks {
        current_thread_id: GuestTeb::current_thread_id,
    };

struct LinuxGodotUser32FinalNZHooksGuard;
impl Drop for LinuxGodotUser32FinalNZHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_user32_final_n_z::set_runtime_hooks(None);
    }
}

fn srw_hook_set_end_of_file(h_file: *mut c_void) -> Result<(), u32> {
    let Some(env) = LinuxExecEnv::get_env() else {
        return Err(ERROR_INVALID_HANDLE);
    };
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_file as usize as u64))
        .cloned();
    let Some(entry) = entry else {
        return Err(ERROR_INVALID_HANDLE);
    };
    let guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .file
        .set_len(guard.cursor)
        .map_err(|err| io_err_to_win32(&err))
}

fn srw_hook_is_console_input_handle(h: *mut c_void) -> bool {
    (h as usize as u64) == STD_INPUT_SENTINEL
}

fn srw_hook_pc_to_image_base(pc: usize) -> Option<usize> {
    let env = LinuxExecEnv::get_env()?;
    let a = pc as u64;
    if a >= env.guest_base && a < env.guest_base.saturating_add(env.guest_size) {
        return Some(env.guest_base as usize);
    }
    {
        let mods = env
            .loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for m in mods.values() {
            if a >= m.base_addr && a < m.base_addr.saturating_add(m.image_size) {
                return Some(m.base_addr as usize);
            }
        }
    }
    let hmods = env
        .hmod_to_canonical
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for &base in hmods.keys() {
        if a >= base && a < base.saturating_add(0x10000) {
            return Some(base as usize);
        }
    }
    None
}

fn srw_hook_free_library_and_exit_thread(h_module: *mut c_void, exit_code: u32) -> ! {
    GuestThreadGuard::stop_main_thread_output();
    // SAFETY: `hle_free_library` validates `h_module` against `loaded_guest_modules`.
    unsafe {
        let _ = hle_free_library(h_module);
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        let base = env.guest_base;
        let cbs = env.tls_callback_vas.clone();
        drop(env);
        if !THREAD_DETACH_RAN.with(|c| c.replace(true)) {
            // SAFETY: Running guest TLS thread detach callbacks before exiting current thread.
            unsafe {
                run_tls_callbacks(&cbs, base, 3);
            }
        }
    }
    // SAFETY: Unwinds current guest thread cleanly via its exit guard.
    unsafe { exit_current_guest_thread(exit_code) }
}

fn srw_hook_unhandled_exception_filter(_exc_info: *const c_void) -> Option<i32> {
    Some(1)
}

fn srw_hook_lookup_window_class(key: Result<&str, u16>) -> Option<(u16, usize)> {
    bw_hook_lookup_window_class(key).map(|m| (m.atom, m.wndproc))
}

fn srw_hook_is_known_window(hwnd: u64) -> bool {
    LinuxExecEnv::get_env().is_some_and(|env| {
        env.windows.window_state(hwnd).is_some()
            || env
                .tracked_hwnds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains(&hwnd)
    })
}

fn srw_hook_clear_dirty_paint(hwnd: u64) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.dirty_paint_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
    }
}

fn srw_hook_has_pending_messages() -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    if !env
        .dirty_paint_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .is_empty()
    {
        return true;
    }
    let hwnds = env
        .tracked_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    hwnds.into_iter().any(|h| {
        env.windows
            .window_state(h)
            .is_some_and(|ws| ws.pending_messages > 0)
    })
}

static LINUX_SDL3_RAYLIB_WGPU_HOOKS:
    al_hle::win64_os_ext::sdl3_raylib_wgpu::Sdl3RaylibWgpuRuntimeHooks =
    al_hle::win64_os_ext::sdl3_raylib_wgpu::Sdl3RaylibWgpuRuntimeHooks {
        set_end_of_file: srw_hook_set_end_of_file,
        is_console_input_handle: srw_hook_is_console_input_handle,
        pc_to_image_base: srw_hook_pc_to_image_base,
        free_library_and_exit_thread: srw_hook_free_library_and_exit_thread,
        unhandled_exception_filter: srw_hook_unhandled_exception_filter,
        lookup_window_class: srw_hook_lookup_window_class,
        is_known_window: srw_hook_is_known_window,
        clear_dirty_paint: srw_hook_clear_dirty_paint,
        has_pending_messages: srw_hook_has_pending_messages,
    };

struct LinuxSdl3RaylibWgpuHooksGuard;
impl Drop for LinuxSdl3RaylibWgpuHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::sdl3_raylib_wgpu::set_runtime_hooks(None);
    }
}

fn al_hook_window_class_name(hwnd: u64) -> Option<String> {
    LinuxExecEnv::get_env()
        .and_then(|env| env.windows.window_state(hwnd))
        .map(|ws| ws.class_name)
}

fn al_hook_set_dirty_paint(hwnd: u64) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.dirty_paint_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd);
    }
}

fn al_hook_write_file(
    h_file: *mut c_void,
    buf: *const u8,
    bytes_to_write: u32,
    bytes_written: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    // SAFETY: Caller supplies Win64 `WriteFile` guest buffers validated by `alacritty_ext`.
    unsafe { hle_write_file(h_file, buf, bytes_to_write, bytes_written, overlapped) }
}

fn al_hook_open_existing_file(win32_path: &str, desired_access: u32) -> Result<u64, u32> {
    let Some(env) = LinuxExecEnv::get_env() else {
        return Err(ERROR_INVALID_HANDLE);
    };
    let h = create_file_common(
        &env,
        win32_path,
        desired_access,
        3, // OPEN_EXISTING
        "NtOpenFile",
    );
    if h == INVALID_HANDLE_VAL {
        Err(get_last_error())
    } else {
        Ok(h as usize as u64)
    }
}

fn al_hook_create_named_pipe(pipe_name: &str) -> Option<u64> {
    let env = LinuxExecEnv::get_env()?;
    let key = canonicalize_pipe_name(pipe_name)
        .unwrap_or_else(|| pipe_name.replace('/', "\\").to_ascii_lowercase());
    let pipe = {
        let mut by_name = env
            .named_pipe_names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(by_name.entry(key).or_insert_with(|| {
            Arc::new(LinuxPipeState {
                buffer: Mutex::new(VecDeque::new()),
            })
        }))
    };
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, pipe);
    Some(h)
}

static LINUX_ALACRITTY_EXT_HOOKS: al_hle::win64_os_ext::alacritty_ext::AlacrittyExtRuntimeHooks =
    al_hle::win64_os_ext::alacritty_ext::AlacrittyExtRuntimeHooks {
        is_known_window: srw_hook_is_known_window,
        window_class_name: al_hook_window_class_name,
        set_dirty_paint: al_hook_set_dirty_paint,
        clear_dirty_paint: srw_hook_clear_dirty_paint,
        write_file: al_hook_write_file,
        get_last_error,
        open_existing_file: al_hook_open_existing_file,
        create_named_pipe: al_hook_create_named_pipe,
    };

struct LinuxAlacrittyExtHooksGuard;
impl Drop for LinuxAlacrittyExtHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::alacritty_ext::set_runtime_hooks(None);
    }
}

fn ucrt_hook_get_environ_ptr() -> *mut *const *const u8 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.environ).cast_mut()
    })
}

fn ucrt_hook_get_wenviron_ptr() -> *mut *const *const u16 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.wenviron).cast_mut()
    })
}

fn ucrt_hook_get_daylight_ptr() -> *mut i32 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.daylight).cast_mut()
    })
}

fn ucrt_hook_get_timezone_ptr() -> *mut i32 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.timezone).cast_mut()
    })
}

fn ucrt_hook_get_tzname_ptr() -> *mut *const u8 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| e.crt_data.tzname.as_ptr().cast_mut())
}

fn ucrt_hook_clearerr_stream(stream: *mut c_void) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    if let Some(st) = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_mut(&(stream as usize))
    {
        st.eof = false;
        st.err = false;
    };
}

fn ucrt_hook_is_valid_fd(fd: i32) -> bool {
    if matches!(fd, 0..=2) {
        return true;
    }
    LinuxExecEnv::get_env().is_some_and(|env| {
        env.crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&fd)
    })
}

fn ucrt_hook_take_signal_handler(sig: i32) -> Option<usize> {
    let env = LinuxExecEnv::get_env()?;
    let prev = env
        .guest_signal_handlers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(sig, 0);
    prev
}

fn ucrt_hook_exit_on_signal(code: u32) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("ucrtbase.dll", "raise", HleCallDisposition::Handled);
        LinuxExecEnv::record_exit_and_clean_env(env, code, "crt_raise");
    }
    // SAFETY: Terminates active guest thread cleanly after uncaught fatal signal.
    unsafe { exit_current_guest_thread(code) }
}

static LINUX_UCRT_CLI_HOOKS: al_hle::win64_os_ext::ucrt_cli_ext::UcrtCliRuntimeHooks =
    al_hle::win64_os_ext::ucrt_cli_ext::UcrtCliRuntimeHooks {
        get_environ_ptr: ucrt_hook_get_environ_ptr,
        get_wenviron_ptr: ucrt_hook_get_wenviron_ptr,
        get_daylight_ptr: ucrt_hook_get_daylight_ptr,
        get_timezone_ptr: ucrt_hook_get_timezone_ptr,
        get_tzname_ptr: ucrt_hook_get_tzname_ptr,
        write_crt_stream: gfinal_hook_stream_write,
        clearerr_stream: ucrt_hook_clearerr_stream,
        is_valid_fd: ucrt_hook_is_valid_fd,
        resolve_host_path: crt_hook_resolve_host_path,
        getcwd_w: crt_hook_getcwd_w,
        crt_malloc: crt_hook_malloc,
        set_errno: crt_hook_set_errno,
        set_last_error,
        take_signal_handler: ucrt_hook_take_signal_handler,
        exit_on_signal: ucrt_hook_exit_on_signal,
    };

struct LinuxUcrtCliHooksGuard;
impl Drop for LinuxUcrtCliHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::ucrt_cli_ext::set_runtime_hooks(None);
    }
}

fn cli_hook_local_alloc(bytes: usize) -> *mut u8 {
    unsafe { hle_local_alloc(0x0040, bytes).cast::<u8>() }
}

static LINUX_CLI_BATCH_EXT_HOOKS: al_hle::win64_os_ext::cli_batch_ext::CliBatchRuntimeHooks =
    al_hle::win64_os_ext::cli_batch_ext::CliBatchRuntimeHooks {
        alloc_local: cli_hook_local_alloc,
    };

fn uv_hook_open_file_handle(raw: &str, desired_access: u32, win32_disp: u32) -> Result<usize, u32> {
    let env = LinuxExecEnv::get_env().ok_or(ERROR_ACCESS_DENIED)?;
    let h = create_file_common(&env, raw, desired_access, win32_disp, "NtCreateFile");
    if h == INVALID_HANDLE_VAL {
        return Err(unsafe { hle_get_last_error() });
    }
    Ok(h as usize)
}

fn uv_hook_open_afd_handle() -> Result<usize, u32> {
    let env = LinuxExecEnv::get_env().ok_or(ERROR_ACCESS_DENIED)?;
    let host_path = PathBuf::from("/dev/null");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&host_path)
        .map_err(|e| io_err_to_win32(&e))?;
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h,
            Arc::new(Mutex::new(LinuxOpenFile {
                file,
                cursor: 0,
                host_path,
                delete_on_close: false,
                dir_enum: None,
            })),
        );
    Ok(h as usize)
}

fn uv_hook_is_known_file_handle(h: usize) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    let h_u64 = h as u64;
    env.files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h_u64)
        || env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&h_u64)
}

fn uv_hook_cancel_io_ex(h: usize, overlapped: *const c_void) -> Result<(), u32> {
    let ok = unsafe { hle_cancel_io_ex(h as *mut c_void, overlapped) };
    if ok != 0 {
        Ok(())
    } else {
        Err(unsafe { hle_get_last_error() })
    }
}

fn uv_hook_send_message_w(hwnd: *mut c_void, msg: u32, wparam: u64, lparam: i64) -> isize {
    unsafe { hle_send_message_w(hwnd, msg, wparam, lparam) }
}

static LINUX_UV_EXT_HOOKS: al_hle::win64_os_ext::uv_ext::UvExtRuntimeHooks =
    al_hle::win64_os_ext::uv_ext::UvExtRuntimeHooks {
        resolve_host_path: crt_hook_resolve_host_path,
        open_file_handle: uv_hook_open_file_handle,
        open_afd_handle: uv_hook_open_afd_handle,
        is_known_file_handle: uv_hook_is_known_file_handle,
        cancel_io_ex: uv_hook_cancel_io_ex,
        send_message_w: uv_hook_send_message_w,
        set_last_error,
    };

struct LinuxUvExtHooksGuard;
impl Drop for LinuxUvExtHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::uv_ext::set_runtime_hooks(None);
    }
}

fn cli2_hook_create_waitable_timer_a(manual_reset: bool) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let flags = u32::from(manual_reset);
    let h = env.threading.create_waitable_timer_ex(flags, &env.recorder);
    h as usize as *mut c_void
}

fn cli2_hook_exit_fail_fast(code: u32) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        LinuxExecEnv::record_exit_and_clean_env(env, code, "RaiseFailFastException");
    }
    // SAFETY: Terminates active guest thread cleanly after fail-fast exception.
    unsafe { exit_current_guest_thread(code) }
}

fn cli2_hook_read_stdin_byte() -> i32 {
    let mut byte = [0u8; 1];
    match std::io::stdin().read(&mut byte) {
        Ok(1) => i32::from(byte[0]),
        _ => -1,
    }
}

fn cli2_hook_get_current_peb() -> *mut c_void {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |env| {
        env.peb.address() as usize as *mut c_void
    })
}

fn cli2_hook_is_valid_toolhelp_snapshot(h: usize) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let snaps = env
        .toolhelp_snapshots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !snaps.contains_key(&(h as u64)) {
        return None;
    }
    let name = Path::new(&env.guest_exe_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("guest.exe")
        .to_owned();
    Some(name)
}

static LINUX_CLI_BATCH2_EXT_HOOKS: al_hle::win64_os_ext::cli_batch2_ext::CliBatch2RuntimeHooks =
    al_hle::win64_os_ext::cli_batch2_ext::CliBatch2RuntimeHooks {
        resolve_host_path: crt_hook_resolve_host_path,
        set_errno: crt_hook_set_errno,
        set_last_error,
        create_waitable_timer_a: cli2_hook_create_waitable_timer_a,
        exit_fail_fast: cli2_hook_exit_fail_fast,
        read_stdin_byte: cli2_hook_read_stdin_byte,
        get_current_peb: cli2_hook_get_current_peb,
        is_valid_toolhelp_snapshot: cli2_hook_is_valid_toolhelp_snapshot,
    };

struct LinuxCliBatch2ExtHooksGuard;
impl Drop for LinuxCliBatch2ExtHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::cli_batch2_ext::set_runtime_hooks(None);
    }
}

/// Maps a read-only `KUSER_SHARED_DATA` page at Windows fixed VA `0x7FFE0000`
/// for runtimes (such as Go) that read `InterruptTime` / `SystemTime` directly.
fn map_kuser_shared_data() -> Option<LinuxVmMapping> {
    const KUSER_SHARED_DATA_VA: u64 = 0x7FFE_0000;
    let mapping = LinuxVmMapping::map_with_prot(
        Some(KUSER_SHARED_DATA_VA),
        PAGE_SIZE,
        LinuxVmProt::ReadWrite,
    )
    .ok()?;
    if mapping.base_addr() != KUSER_SHARED_DATA_VA {
        return None;
    }
    let base = mapping.base_addr() as usize as *mut u8;
    let unix_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let filetime_100ns = ((unix_ns / 100) as u64).saturating_add(116_444_736_000_000_000);
    let interrupt_100ns = 10_000_000u64; // 1s monotonic baseline
                                         // SAFETY: `mapping` owns a `PAGE_SIZE` RW anonymous mapping at `0x7FFE0000`.
    unsafe {
        let write_ksystem_time = |offset: usize, val: u64| {
            let low = val as u32;
            let high = (val >> 32) as i32;
            ptr::write_unaligned(base.add(offset).cast::<u32>(), low);
            ptr::write_unaligned(base.add(offset + 4).cast::<i32>(), high);
            ptr::write_unaligned(base.add(offset + 8).cast::<i32>(), high);
        };
        ptr::write_unaligned(base.add(0x0000).cast::<u32>(), 1000);
        ptr::write_unaligned(base.add(0x0004).cast::<u32>(), 0x0FA0_0000);
        write_ksystem_time(0x0008, interrupt_100ns);
        write_ksystem_time(0x0014, filetime_100ns);
        ptr::write_unaligned(base.add(0x0264).cast::<u32>(), 1); // NtProductWinNt
        ptr::write_unaligned(base.add(0x0268), 1); // ProductTypeIsValid
        ptr::write_unaligned(base.add(0x026C).cast::<u32>(), 10); // NtMajorVersion
        ptr::write_unaligned(base.add(0x0270).cast::<u32>(), 0); // NtMinorVersion
        for feat in [3usize, 6, 10, 12, 17, 18, 20, 21, 22, 23] {
            ptr::write_unaligned(base.add(0x0274 + feat), 1);
        }
        ptr::write_unaligned(base.add(0x02D0).cast::<u32>(), 1); // ActiveProcessorCount
        write_ksystem_time(0x0320, 1000);
        ptr::write_unaligned(base.add(0x0368).cast::<u64>(), 10_000_000);
    }
    let _ = linux_mprotect_range(base as usize as u64, PAGE_SIZE, LinuxVmProt::ReadOnly);
    Some(mapping)
}

fn build_default_synthetic_hmods() -> (BTreeMap<String, u64>, BTreeMap<u64, String>) {
    let mut synthetic_hmods = BTreeMap::new();
    let mut hmod_to_canonical = BTreeMap::new();
    let mut next_syn = HLE_SYNTHETIC_HMOD_BASE;
    for dll in [
        "kernel32.dll",
        "kernelbase.dll",
        "ntdll.dll",
        "user32.dll",
        "gdi32.dll",
        "msvcrt.dll",
        "ucrtbase.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "bcrypt.dll",
        "bcryptprimitives.dll",
        "ws2_32.dll",
        "wsock32.dll",
        "advapi32.dll",
        "ole32.dll",
        "combase.dll",
        "oleaut32.dll",
        "shell32.dll",
        "shlwapi.dll",
        "shcore.dll",
        "dwmapi.dll",
        "comdlg32.dll",
        "uiautomationcore.dll",
        "winmm.dll",
        "dbghelp.dll",
        "imm32.dll",
        "crypt32.dll",
        "hid.dll",
        "avrt.dll",
        "iphlpapi.dll",
        "uxtheme.dll",
        "opengl32.dll",
        "setupapi.dll",
        "cfgmgr32.dll",
        "d3d12.dll",
        "d3d12core.dll",
        "d3d12_x.dll",
        "d3d12_xs.dll",
        "dxgi.dll",
        "d3dcompiler_47.dll",
        "d3dcompiler_46.dll",
        "d3dcompiler_43.dll",
        "d3dcompiler.dll",
        "version.dll",
        "dstorage.dll",
        "dstoragecore.dll",
        "dstorage_x.dll",
        "dstorage_xs.dll",
        "xinput1_4.dll",
        "xinput1_3.dll",
        "xinput9_1_0.dll",
        "xaudio2_9.dll",
        "xaudio2_9redist.dll",
        "gameinput.dll",
        "mfplat.dll",
        "mfreadwrite.dll",
        "winhttp.dll",
        "wininet.dll",
        "secur32.dll",
        "sspicli.dll",
        "userenv.dll",
        "netapi32.dll",
        "dnsapi.dll",
        "wintrust.dll",
        "imagehlp.dll",
        "rstrtmgr.dll",
        "pdh.dll",
        "powrprof.dll",
        "psapi.dll",
    ] {
        let h = next_syn;
        next_syn += 0x10000;
        synthetic_hmods.insert(dll.to_owned(), h);
        hmod_to_canonical.insert(h, dll.to_owned());
    }
    (synthetic_hmods, hmod_to_canonical)
}

pub(super) fn run_native_linux64(
    pe_bytes: &[u8],
    mut inspection: ExternalPe64Inspection,
    guest_exe_path: &str,
    config: &ExternalExecConfig,
) -> Result<ExternalExecReport, AlError> {
    if config.host_dx_passthrough {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "runtime::external_exec",
            "--host-dx passthrough requires Windows x86_64 host (use AnotherLayer Vulkan 1.4 translation on Linux)",
        ));
    }

    let _serial = EXEC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let wall_start = Instant::now();

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        format!("al-run-exec-{}", inspection.binary_name),
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        if config.live_gpu {
            RunKind::LiveHardware
        } else {
            RunKind::SyntheticUnitHarness
        },
    ));

    let (caps, budget, vk_dev, vk_api_version, vk_vendor_id, vk_device_id) = if config.live_gpu {
        let dev = VulkanDevice::new_best_hardware_wsi(Some(&recorder))?;
        let info = dev.adapter_info();
        let ver = info.api_version_string();
        let (vid, did) = (info.vendor_id, info.device_id);
        let caps = dev.capabilities().clone();
        let budget = dev.query_memory_budget()?;
        (caps, budget, Some(dev), ver, vid, did)
    } else {
        let sim = SimulatedRhiDevice::vulkan_baseline(
            "AnotherLayer Simulated Vulkan 1.4",
            8 * 1024 * 1024 * 1024,
        );
        (
            sim.capabilities().clone(),
            sim.query_memory_budget()?,
            None,
            "1.4.0".to_owned(),
            0x10DE,
            0x0000,
        )
    };

    let gpu_device_name = caps.device_name.clone();
    let vk_luid_hex: String = caps
        .adapter_luid
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let vk_budget_bytes = budget.budget_bytes;

    let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
    let async_io = Arc::new(AsyncIoManager::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
    let exe_dir = Path::new(guest_exe_path)
        .parent()
        .filter(|p| p.is_dir())
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok());
    if let Some(ref dir) = exe_dir {
        let _ = vfs.mount_root("T:\\", dir);
    }
    let sandbox_c_root = create_sandbox_c_root().ok();
    if let Some(ref c_root) = sandbox_c_root {
        let _ = vfs.mount_root("C:\\", c_root);
    }
    let host_cwd = std::env::current_dir()
        .ok()
        .filter(|p| p.is_dir())
        .or_else(|| exe_dir.clone());
    if let Some(ref d_root) = host_cwd {
        let _ = vfs.mount_root("D:\\", d_root);
    }
    let initial_guest_cwd = if host_cwd.is_some() {
        "D:\\".to_owned()
    } else if exe_dir.is_some() {
        "T:\\".to_owned()
    } else {
        "C:\\".to_owned()
    };
    let cache_dir = resolve_cache_root().join("alsc");
    let shader_cache = Arc::new(LocalShaderCache::new(&cache_dir)?);
    let d3d12_com = D3D12ComBridge::new(
        caps,
        budget,
        vk_dev,
        Some(Arc::clone(&threading)),
        recorder.clone(),
    )?;
    d3d12_com.attach_shader_cache(shader_cache);
    let dstorage_com = DStorageComBridge::new(
        Arc::clone(&vfs),
        Some(Arc::clone(&threading)),
        Some(Arc::clone(&d3d12_com)),
        recorder.clone(),
    );
    if config.capture_present_png.is_some() {
        let min_p = config.max_present_frames.unwrap_or(1).max(1);
        d3d12_com.set_capture_presents_from(Some(min_p));
    }
    if let Some(max_f) = config.max_present_frames {
        d3d12_com.set_auto_close_after_presents(Some(max_f.max(1)));
    }

    let input_runtime = Arc::new(InputRuntime::new());
    let audio_input_com = AudioInputComBridge::new(recorder.clone(), Arc::clone(&input_runtime));

    // 1. Parse + map PE64 via `mmap` with strict W^X, `.reloc`, `.tls`, and AMD-ISA rewrite
    let pe = Pe64Image::parse(pe_bytes)?;
    let mut mapped = MappedPe64Image::map_from_pe(pe_bytes, &pe, Some(&recorder))?;
    let actual_base = mapped.base_addr();
    let reloc_table = parse_base_relocations(pe_bytes, &pe)?;
    let reloc_report = {
        let slice = mapped.as_mut_slice()?;
        apply_base_relocations(
            slice,
            &reloc_table,
            pe.optional.image_base,
            actual_base,
            Some(&recorder),
        )?
    };
    let _ = init_pe64_security_cookie(&pe, pe_bytes, &mut mapped);

    let tls_plan = parse_static_tls(pe_bytes, &pe, Some(&recorder))?;
    let (tls_template, tls_callback_vas) = if let Some(plan) = tls_plan {
        let cb_vas: Vec<u64> = plan
            .callback_rvas
            .iter()
            .map(|&rva| actual_base.wrapping_add(u64::from(rva)))
            .collect();
        let mut tmpl = GuestStaticTlsTemplate::from_plan(&plan, 0);
        let raw_start_rva = plan
            .directory
            .start_address_of_raw_data
            .saturating_sub(pe.optional.image_base) as usize;
        let raw_end = raw_start_rva.saturating_add(tmpl.template_data.len());
        let mapped_slice = mapped.as_slice();
        if raw_end <= mapped_slice.len() {
            tmpl.template_data
                .copy_from_slice(&mapped_slice[raw_start_rva..raw_end]);
        }
        TlsSlotManager::new(plan, 0).install_index_in_image(mapped.as_mut_slice()?)?;
        (Some(tmpl), cb_vas)
    } else {
        (None, Vec::new())
    };

    let pdata_scan = scan_pdata_amd_isa(pe_bytes, &pe, Some(&recorder))?;
    let trampoline_cursor = find_exec_slack_rva(&pe, mapped.as_slice());
    let isa_rewrite_plan = {
        let slice = mapped.as_mut_slice()?;
        rewrite_amd_isa_in_mapped_image(slice, &pdata_scan, trampoline_cursor, Some(&recorder))?
    };

    // 2. Register .pdata SEH entries + create PEB (`gs:[0x60]`)
    let sys_services = Arc::new(SysServicesRuntime::new(
        Arc::clone(&next_handle),
        Arc::clone(&threading),
    ));
    sys_services.register_unwind_table(
        actual_base,
        u64::from(pe.optional.size_of_image),
        pdata_scan.runtime_functions.clone(),
    );
    let seh_table =
        SehUnwindTable::register(actual_base, &pdata_scan.runtime_functions, Some(&recorder))?;
    let seh_dispatch = Arc::new(SehDispatcher::new());
    let seh_dispatch_guard = seh_dispatch.register_image_guard(
        actual_base,
        u64::from(pe.optional.size_of_image),
        &pdata_scan.runtime_functions,
    );

    let cmdline_str = format_guest_cmdline(guest_exe_path, &config.guest_args);
    let peb = GuestPeb::new(
        actual_base,
        guest_exe_path,
        &cmdline_str,
        PROCESS_HEAP_HANDLE,
    );

    let mut cmdline_a_vec = cmdline_str.as_bytes().to_vec();
    cmdline_a_vec.push(0);
    let cmdline_a = Pin::new(cmdline_a_vec.into_boxed_slice());
    let cmdline_w = Pin::new(to_wide_z(&cmdline_str).into_boxed_slice());

    let mut exe_c = guest_exe_path.as_bytes().to_vec();
    exe_c.push(0);
    let exe_w = Pin::new(to_wide_z(guest_exe_path).into_boxed_slice());

    let mut argv_cstrs = Vec::with_capacity(1 + config.guest_args.len());
    let mut argv_wstrs = Vec::with_capacity(1 + config.guest_args.len());
    argv_cstrs.push(Pin::new(exe_c.into_boxed_slice()));
    argv_wstrs.push(Pin::new(to_wide_z(guest_exe_path).into_boxed_slice()));
    for a in &config.guest_args {
        let mut v = a.as_bytes().to_vec();
        v.push(0);
        argv_cstrs.push(Pin::new(v.into_boxed_slice()));
        argv_wstrs.push(Pin::new(to_wide_z(a).into_boxed_slice()));
    }
    let mut ptrs_a: Vec<usize> = argv_cstrs.iter().map(|s| s.as_ptr() as usize).collect();
    ptrs_a.push(0);
    let argv_ptrs = Pin::new(ptrs_a.into_boxed_slice());
    let mut ptrs_w: Vec<usize> = argv_wstrs.iter().map(|s| s.as_ptr() as usize).collect();
    ptrs_w.push(0);
    let argv_w_ptrs = Pin::new(ptrs_w.into_boxed_slice());

    let num_procs = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .to_string();
    let seeded_env: [(&str, &str); 19] = [
        ("APPDATA", r"C:\Users\AnotherLayer\AppData\Roaming"),
        ("LOCALAPPDATA", r"C:\Users\AnotherLayer\AppData\Local"),
        ("USERPROFILE", r"C:\Users\AnotherLayer"),
        ("HOMEDRIVE", "C:"),
        ("HOMEPATH", r"\Users\AnotherLayer"),
        ("TEMP", r"C:\Users\AnotherLayer\AppData\Local\Temp"),
        ("TMP", r"C:\Users\AnotherLayer\AppData\Local\Temp"),
        ("ProgramData", r"C:\ProgramData"),
        ("ALLUSERSPROFILE", r"C:\ProgramData"),
        ("ProgramFiles", r"C:\Program Files"),
        ("SystemDrive", "C:"),
        ("SystemRoot", r"C:\Windows"),
        ("windir", r"C:\Windows"),
        ("OS", "Windows_NT"),
        ("USERNAME", "AnotherLayer"),
        ("COMPUTERNAME", "ANOTHERLAYER"),
        ("PROCESSOR_ARCHITECTURE", "AMD64"),
        ("NUMBER_OF_PROCESSORS", &num_procs),
        ("PATH", r"C:\Windows\System32;C:\Windows;T:\"),
    ];
    for (k, v) in seeded_env {
        sys_services.set_sandbox_env_var(k, v);
    }
    let env_entries: Vec<String> = seeded_env.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let mut env_cstrs = Vec::with_capacity(env_entries.len());
    let mut env_wstrs = Vec::with_capacity(env_entries.len());
    let mut block_a = Vec::new();
    let mut block_w = Vec::new();
    for entry in &env_entries {
        let mut ea = entry.as_bytes().to_vec();
        ea.push(0);
        block_a.extend_from_slice(&ea);
        env_cstrs.push(Pin::new(ea.into_boxed_slice()));
        let ew = to_wide_z(entry);
        block_w.extend_from_slice(&ew);
        env_wstrs.push(Pin::new(ew.into_boxed_slice()));
    }
    block_a.push(0);
    block_w.push(0);
    let mut e_ptrs_a: Vec<usize> = env_cstrs.iter().map(|s| s.as_ptr() as usize).collect();
    e_ptrs_a.push(0);
    let env_ptrs_a = Pin::new(e_ptrs_a.into_boxed_slice());
    let mut e_ptrs_w: Vec<usize> = env_wstrs.iter().map(|s| s.as_ptr() as usize).collect();
    e_ptrs_w.push(0);
    let env_ptrs_w = Pin::new(e_ptrs_w.into_boxed_slice());

    let crt_data = build_crt_data(&CrtDataInit {
        cmdline_a: &cmdline_a,
        cmdline_w: &cmdline_w,
        exe_cstr: &argv_cstrs[0],
        exe_wstr: &exe_w,
        argc: argv_cstrs.len() as i32,
        argv_ptrs: &argv_ptrs,
        argv_w_ptrs: &argv_w_ptrs,
        env_ptrs_a: &env_ptrs_a,
        env_ptrs_w: &env_ptrs_w,
    });

    let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();

    let guest_sections: Vec<(u32, u32, PageProtection)> = mapped
        .section_protections()
        .iter()
        .map(|s| (s.rva, s.mapped_bytes as u32, s.protection))
        .collect();
    let primary_exports = parse_export_directory(pe_bytes, &pe).ok().flatten();
    let primary_debug_id = extract_module_debug_id(pe_bytes, &pe);
    let primary_mod_name = guest_exe_path
        .rsplit(['\\', '/'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("guest.exe")
        .to_owned();

    let env = Arc::new(LinuxExecEnv {
        recorder: recorder.clone(),
        live_gpu: config.live_gpu,
        guest_base: actual_base,
        guest_size: u64::from(pe.optional.size_of_image),
        guest_entry_va: actual_base.saturating_add(u64::from(pe.optional.address_of_entry_point)),
        guest_sections,
        guest_exe_path: guest_exe_path.to_owned(),
        peb: Arc::clone(&peb),
        tls_template: tls_template.clone(),
        tls_callback_vas: tls_callback_vas.clone(),
        cmdline_a,
        cmdline_w,
        _exe_w: exe_w,
        argv_cstrs,
        _argv_wstrs: argv_wstrs,
        argv_ptrs: Mutex::new(argv_ptrs),
        argv_w_ptrs: Mutex::new(argv_w_ptrs),
        _env_cstrs: env_cstrs,
        _env_wstrs: env_wstrs,
        _env_ptrs_a: env_ptrs_a,
        _env_ptrs_w: env_ptrs_w,
        env_block_a: Pin::new(block_a.into_boxed_slice()),
        env_block_w: Pin::new(block_w.into_boxed_slice()),
        crt_data,
        next_handle,
        sys_services,
        threading,
        async_io,
        vfs,
        sandbox_c_root,
        guest_cwd: Mutex::new(initial_guest_cwd),
        windows: Arc::new(WindowRuntime::new()),
        winsock: Arc::new(WinsockSandbox::new()),
        d3d12_com,
        dstorage_com,
        audio_input_com,
        input_runtime,
        vmem_regions: Mutex::new(BTreeMap::new()),
        file_mappings: Mutex::new(BTreeMap::new()),
        mapped_views: Mutex::new(BTreeMap::new()),
        crt_fds: Mutex::new(BTreeMap::new()),
        crt_streams: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        iocp_file_keys: Mutex::new(BTreeMap::new()),
        toolhelp_snapshots: Mutex::new(BTreeMap::new()),
        stack_guarantee: AtomicU32::new(0x2000),
        find_handles: Mutex::new(BTreeMap::new()),
        crit_secs: Mutex::new(BTreeMap::new()),
        window_classes: Mutex::new(BTreeMap::new()),
        atom_to_wndproc: Mutex::new(BTreeMap::new()),
        hwnd_procs: Mutex::new(BTreeMap::new()),
        window_long_ptrs: Mutex::new(BTreeMap::new()),
        dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
        getenv_cache: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        next_class_atom: AtomicU32::new(0xC001),
        suspended_threads: Mutex::new(BTreeMap::new()),
        thread_os_tids: Mutex::new(BTreeMap::new()),
        fiber_contexts: Mutex::new(BTreeMap::new()),
        named_semaphores: Mutex::new(BTreeMap::new()),
        next_tp_work: AtomicU64::new(0xC900_0001),
        tp_works: Mutex::new(BTreeMap::new()),
        terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
        active_workers: (Mutex::new(0), Condvar::new()),
        seh_dispatch: Arc::clone(&seh_dispatch),
        hle_thunks: Mutex::new(BTreeMap::new()),
        synthetic_hmods: Mutex::new(synthetic_hmods),
        hmod_to_canonical: Mutex::new(hmod_to_canonical),
        loaded_guest_modules: Mutex::new(BTreeMap::new()),
        loading_guest_dlls: Mutex::new(BTreeSet::new()),
        guest_veh_handles: Mutex::new(Vec::new()),
        guest_onexit_callbacks: Mutex::new(Vec::new()),
        thread_local_atexit_cb: Mutex::new(0),
        guest_signal_handlers: Mutex::new(BTreeMap::new()),
        counters: Mutex::new(Vec::new()),
        rand_seed: AtomicU32::new(1),
        dynamic_load_library_calls: AtomicU64::new(0),
        dynamic_get_proc_address_calls: AtomicU64::new(0),
        guest_exited: AtomicBool::new(false),
        guest_exit_code: AtomicU32::new(0),
        exit_via: Mutex::new("EntryReturn".to_owned()),
    });

    {
        let primary_guest_path = format_primary_guest_exe_path(&env);
        let primary_export_record = Arc::new(GuestModuleExportRecord {
            base_addr: env.guest_base,
            image_size: env.guest_size,
            module_name: primary_mod_name.clone(),
            exports: primary_exports,
        });
        env.loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                env.guest_base,
                LoadedGuestModule {
                    base_addr: env.guest_base,
                    image_size: env.guest_size,
                    module_name: primary_mod_name,
                    guest_path: primary_guest_path,
                    sections: env.guest_sections.clone(),
                    entry_point_addr: Some(env.guest_entry_va),
                    is_dll: false,
                    is_primary_exe: true,
                    dont_resolve: false,
                    ref_count: 1,
                    export_record: primary_export_record,
                    debug_id: primary_debug_id.clone(),
                    _mapped: None,
                    _thunk_arena: None,
                    _seh_table: None,
                    _pdata_guard: None,
                },
            );
    }

    // 3. Emit RX counter thunks and bind EVERY PE64 IAT slot directly to `extern "win64"` HLE
    let total_iat: usize = pe.imports.iter().map(|d| d.symbols.len()).sum();
    let mut thunk_arena =
        ExecutableThunkArena::new(((total_iat + PRE_EMIT_HLE_CATALOG.len() + 16) * 48).max(8192))?;
    {
        let mut thunks = env
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            if let Some(target) = hle_target_addr_for(&env, dll, sym) {
                let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                let addr = emit_counter_tail_jump(&mut thunk_arena, ctr, target)?;
                thunks.insert((dll.to_owned(), sym.to_owned()), addr);
            }
        }
    }

    let mut resolved_total = 0usize;
    let mut unresolved_list = Vec::new();
    {
        let mapped_slice = mapped.as_mut_slice()?;
        for (desc_idx, desc) in pe.imports.iter().enumerate() {
            if desc.first_thunk_rva == 0 && !desc.symbols.is_empty() {
                return Err(AlError::parse(
                    "runtime::external_exec",
                    format!("import `{}` missing FirstThunk (IAT) RVA", desc.dll_name),
                ));
            }
            for (sym_idx, sym) in desc.symbols.iter().enumerate() {
                let sym_name = match sym {
                    ImportSymbol::ByName { name, .. } => name.clone(),
                    ImportSymbol::ByOrdinal(ord) => resolve_ordinal_symbol(&desc.dll_name, *ord)
                        .map_or_else(|| format!("#{ord}"), str::to_owned),
                };
                let slot_rva = desc.first_thunk_rva.saturating_add((sym_idx as u32) * 8);
                let slot_off = slot_rva as usize;
                let slot_dst = mapped_slice
                    .get_mut(slot_off..slot_off + 8)
                    .ok_or_else(|| {
                        AlError::parse(
                            "runtime::external_exec",
                            format!("IAT slot 0x{slot_rva:08x} out of bounds"),
                        )
                    })?;

                match resolve_import_address_for_linux(
                    &env,
                    &desc.dll_name,
                    &sym_name,
                    &mut thunk_arena,
                    false,
                ) {
                    Ok((addr, is_data)) => {
                        if is_data {
                            if let Some(dll_audit) = inspection.per_dll.get_mut(desc_idx) {
                                if let Some(sb) = dll_audit.symbols.get_mut(sym_idx) {
                                    sb.kind = ExternalSymbolBindingKind::HostForwardedData;
                                }
                            }
                        }
                        slot_dst.copy_from_slice(&addr.to_le_bytes());
                        resolved_total += 1;
                    }
                    Err(missing) => {
                        unresolved_list.push(missing);
                    }
                }
            }
        }
    }

    if !unresolved_list.is_empty() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "runtime::external_exec",
            format!(
                "{} unresolved Linux PE64 imports: {}",
                unresolved_list.len(),
                unresolved_list.join(", ")
            ),
        ));
    }

    // 4. Enforce strict W^X across both thunk arena and PE64 image (`PROT_READ | PROT_EXEC` / `RO` / `RW`)
    thunk_arena.finalize_rx()?;
    mapped.finalize_wx_protections(Some(&recorder))?;
    let wx_violations = count_linux_wx_violations(&mapped, &thunk_arena);
    if wx_violations > 0 {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "runtime::external_exec",
            format!("Linux W^X verification failed with {wx_violations} violations"),
        ));
    }

    let entry_addr = mapped.entry_point_addr().ok_or_else(|| {
        AlError::invalid_input(
            "runtime::external_exec",
            "PE64 image has no AddressOfEntryPoint",
        )
    })?;

    // 5. Install ACTIVE_ENV + OS extension / CRT hooks + SIGSEGV/SIGBUS bridge + execute guest main thread with GuestTeb
    struct OsExtRuntimeGuard;
    impl Drop for OsExtRuntimeGuard {
        fn drop(&mut self) {
            let os_ext = al_hle::win64_os_ext::default_os_ext();
            os_ext.kernel32_rsrc.clear();
            os_ext.wintrust_ext.reset();
            os_ext.alacritty_ext.reset();
            os_ext.cli_batch_ext.reset();
            os_ext.cli_batch2_ext.reset();
            os_ext.uv_ext.reset();
            os_ext.detach_runtime_hooks();
        }
    }
    let os_ext = al_hle::win64_os_ext::default_os_ext();
    os_ext.kernel32_rsrc.clear();
    os_ext.winhttp_ext.reset();
    os_ext.wininet_ext.reset();
    os_ext.secur32_ext.reset();
    os_ext.userenv_net_ext.reset();
    os_ext.wintrust_ext.reset();
    os_ext.alacritty_ext.reset();
    os_ext.cli_batch_ext.reset();
    os_ext.cli_batch2_ext.reset();
    os_ext.uv_ext.reset();
    os_ext.attach_vfs(Arc::clone(&env.vfs));
    os_ext.attach_winsock(Arc::clone(&env.winsock));
    os_ext.attach_recorder(Arc::new(env.recorder.clone()));
    os_ext.attach_threading(Arc::clone(&env.threading));
    os_ext.attach_windows(Arc::clone(&env.windows));
    os_ext
        .xinput_ext
        .attach_linux_guest(Arc::clone(&env.audio_input_com), env.recorder.clone());
    os_ext.attach_last_error_setter(Some(set_last_error));
    os_ext
        .cli_batch_ext
        .attach_runtime_hooks(LINUX_CLI_BATCH_EXT_HOOKS);
    let _os_ext_guard = OsExtRuntimeGuard;
    os_ext
        .kernel32_rsrc
        .register_pe_bytes(actual_base as usize, pe_bytes)?;
    os_ext
        .kernel32_rsrc
        .set_primary_module(actual_base as usize);
    {
        let mut active = ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *active = Some(Arc::clone(&env));
    }
    let active_guest = ActiveGuestGuard(Arc::clone(&env.input_runtime));
    al_hle::win64_os_ext::crt_gdi_ext::set_runtime_crt_hooks(Some(&LINUX_CRT_HOOKS));
    let _crt_hooks_guard = LinuxCrtHooksGuard;
    al_hle::win64_os_ext::godot_batch3::set_runtime_hooks(Some(&LINUX_GODOT_BATCH3_HOOKS));
    let _gb3_hooks_guard = LinuxGodotBatch3HooksGuard;
    al_hle::win64_os_ext::godot_batch4::set_runtime_hooks(Some(&LINUX_GODOT_BATCH4_HOOKS));
    let _gb4_hooks_guard = LinuxGodotBatch4HooksGuard;
    al_hle::win64_os_ext::bgfx_wgpu_100::set_runtime_hooks(Some(&LINUX_BGFX_WGPU_HOOKS));
    let _bw_hooks_guard = LinuxBgfxWgpuHooksGuard;
    al_hle::win64_os_ext::godot_kernel32_batch6::set_runtime_hooks(Some(
        &LINUX_GODOT_KERNEL32_BATCH6_HOOKS,
    ));
    let _k32_b6_hooks_guard = LinuxGodotKernel32Batch6HooksGuard;
    al_hle::win64_os_ext::godot_user32_batch6::set_runtime_hooks(Some(
        &LINUX_GODOT_USER32_BATCH6_HOOKS,
    ));
    let _gu6_hooks_guard = LinuxGodotUser32Batch6HooksGuard;
    al_hle::win64_os_ext::godot_kernel32_final::set_runtime_hooks(Some(
        &LINUX_GODOT_KERNEL32_FINAL_HOOKS,
    ));
    let _k32_final_hooks_guard = LinuxGodotKernel32FinalHooksGuard;
    al_hle::win64_os_ext::godot_msvcrt_gdi_final::set_runtime_hooks(Some(
        &LINUX_GODOT_MSVCRT_GDI_FINAL_HOOKS,
    ));
    let _gfinal_hooks_guard = LinuxGodotMsvcrtGdiFinalHooksGuard;
    al_hle::win64_os_ext::godot_user32_final_a_m::set_runtime_hooks(Some(
        &LINUX_GODOT_USER32_FINAL_A_M_HOOKS,
    ));
    let _gu_am_hooks_guard = LinuxGodotUser32FinalAMHooksGuard;
    al_hle::win64_os_ext::godot_user32_final_n_z::set_runtime_hooks(Some(
        &LINUX_GODOT_USER32_FINAL_N_Z_HOOKS,
    ));
    let _gu_nz_hooks_guard = LinuxGodotUser32FinalNZHooksGuard;
    al_hle::win64_os_ext::sdl3_raylib_wgpu::set_runtime_hooks(Some(&LINUX_SDL3_RAYLIB_WGPU_HOOKS));
    let _srw_hooks_guard = LinuxSdl3RaylibWgpuHooksGuard;
    al_hle::win64_os_ext::alacritty_ext::set_runtime_hooks(Some(&LINUX_ALACRITTY_EXT_HOOKS));
    let _al_hooks_guard = LinuxAlacrittyExtHooksGuard;
    al_hle::win64_os_ext::ucrt_cli_ext::set_runtime_hooks(Some(&LINUX_UCRT_CLI_HOOKS));
    let _ucrt_cli_hooks_guard = LinuxUcrtCliHooksGuard;
    al_hle::win64_os_ext::uv_ext::set_runtime_hooks(Some(&LINUX_UV_EXT_HOOKS));
    let _uv_ext_hooks_guard = LinuxUvExtHooksGuard;
    al_hle::win64_os_ext::cli_batch2_ext::set_runtime_hooks(Some(&LINUX_CLI_BATCH2_EXT_HOOKS));
    let _cli_batch2_hooks_guard = LinuxCliBatch2ExtHooksGuard;
    let _kuser_shared_guard = map_kuser_shared_data();
    let _signal_bridge = GuestSignalBridge::install()?;

    let run_env = Arc::clone(&env);
    let run_peb = Arc::clone(&peb);
    let run_tls = tls_template;
    let join_res = std::thread::Builder::new()
        .name("al-linux-pe64-main".to_owned())
        .spawn(move || -> Result<u32, AlError> {
            let _guest_thread = GuestThreadGuard::enter(&run_env.input_runtime, true);
            let _teb = GuestTeb::install_with_context(Some(run_peb), run_tls.as_ref())?;
            unsafe {
                run_tls_callbacks(&run_env.tls_callback_vas, run_env.guest_base, 1);
            }
            let outcome = unsafe { call_win64_with_exit_guard(entry_addr, 0) };
            Ok(run_env.finish_main(outcome))
        });

    let thread_ret = match join_res {
        Ok(jh) => match jh.join() {
            Ok(inner) => inner,
            Err(_) => Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::external_exec",
                "Linux guest main thread panicked",
            )),
        },
        Err(err) => Err(AlError::new(
            ErrorKind::BackendFailure,
            "runtime::external_exec",
            format!("failed spawning Linux guest main thread: {err}"),
        )),
    };

    // Also covers spawn failure, failed TEB setup and a panicking main thread.
    env.input_runtime.shutdown_output();
    env.guest_exited.store(true, Ordering::Release);
    env.wake_all_for_process_exit();
    {
        let deadline = Instant::now() + Duration::from_millis(2000);
        let mut count = env
            .active_workers
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while *count > 0 {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            let (next, tr) = env
                .active_workers
                .1
                .wait_timeout(count, rem)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            count = next;
            if tr.timed_out() {
                break;
            }
        }
    }

    drop(active_guest);
    drop(_os_ext_guard);

    let thread_exit_code = thread_ret?;
    let guest_exit_code = if env.guest_exited.load(Ordering::Acquire) {
        env.guest_exit_code.load(Ordering::Acquire)
    } else {
        thread_exit_code
    };
    let exit_intercepted_via = env
        .exit_via
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();

    let (per_dll_call_counts, symbol_call_stats, host_forwarded_calls_recorded) = {
        let ctrs = env
            .counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        collect_counter_stats(&ctrs)
    };

    let mut summary_fields = BTreeMap::new();
    summary_fields.insert(
        "exit_code".to_owned(),
        TelemetryValue::U64(u64::from(guest_exit_code)),
    );
    summary_fields.insert(
        "resolved_imports".to_owned(),
        TelemetryValue::U64(resolved_total as u64),
    );
    summary_fields.insert(
        "host_forwarded_calls".to_owned(),
        TelemetryValue::U64(host_forwarded_calls_recorded),
    );
    if let Some(ref debug_id) = primary_debug_id {
        if !debug_id.pdb_basename.is_empty() {
            summary_fields.insert(
                "pdb_basename".to_owned(),
                TelemetryValue::Str(debug_id.pdb_basename.clone()),
            );
        }
        summary_fields.insert(
            "debug_guid".to_owned(),
            TelemetryValue::Str(debug_id.guid_string.clone()),
        );
    }
    recorder.emit_event(
        SubsystemDomain::Loader,
        "runtime.external_exec_complete",
        Some(wall_start.elapsed().as_micros() as u64),
        format!(
            "Executed `{}` on Linux x86_64 (exit_code={} via {}, resolved={}, wx_violations={})",
            inspection.binary_name,
            guest_exit_code,
            exit_intercepted_via,
            resolved_total,
            wx_violations
        ),
        summary_fields,
    );

    let swapchain_metrics = env.d3d12_com.last_swapchain_metrics();
    let total_com_presents = env.d3d12_com.total_present_count();
    let live_com_objects_leaked = env.d3d12_com.leaked_com_object_count();
    let cap_res = if let Some(ref png_path) = config.capture_present_png {
        capture_present_png(&env.d3d12_com, png_path)
    } else {
        Ok((None, 0, None))
    };
    let (captured_png_dimensions, captured_non_black_pixels, captured_png_sha256) = match cap_res {
        Ok(v) => v,
        Err(err) => {
            let _ = env.d3d12_com.flush_pipeline_cache();
            drop(env);
            drop(seh_dispatch_guard);
            drop(seh_table);
            drop(mapped);
            drop(thunk_arena);
            return Err(err);
        }
    };

    let snap = recorder.snapshot(128);
    let hle_calls_recorded = snap.hle.import_calls_handled + snap.hle.import_calls_stubbed;
    let rows_lost = snap.rows_lost;
    let dyn_ll = env.dynamic_load_library_calls.load(Ordering::Relaxed);
    let dyn_gpa = env.dynamic_get_proc_address_calls.load(Ordering::Relaxed);
    let tls_callbacks_executed = env.tls_callback_vas.len();
    let seh_unwind_entries = seh_table.unwind_entry_count();

    let _ = env.d3d12_com.flush_pipeline_cache();
    let d3d12_stats = env.d3d12_com.stats();
    let exec_cache_stats = env.d3d12_com.cache_stats();
    drop(env);
    drop(seh_dispatch_guard);
    drop(seh_table);
    drop(mapped);
    drop(thunk_arena);

    Ok(ExternalExecReport {
        inspection,
        native_executed: true,
        host_dx_passthrough: false,
        guest_exit_code,
        exit_intercepted_via,
        actual_base,
        preferred_base: pe.optional.image_base,
        reloc_delta: reloc_report.delta,
        relocs_applied: reloc_report.applied_total,
        wx_violations,
        tls_callbacks_executed,
        seh_unwind_entries,
        amd_isa_rewritten: isa_rewrite_plan.rewritten_inline_or_trampoline,
        hle_calls_recorded,
        host_forwarded_calls_recorded,
        dynamic_load_library_calls: dyn_ll,
        dynamic_get_proc_address_calls: dyn_gpa,
        per_dll_call_counts,
        symbol_call_stats,
        gpu_device_name,
        vk_api_version,
        vk_vendor_id,
        vk_device_id,
        vk_luid_hex,
        vk_budget_bytes,
        d3d12_device_name: None,
        d3d12_luid_hex: None,
        d3d12_shader_model: None,
        d3d12_dxr_tier: None,
        d3d12_budget_bytes: 0,
        d3d12_usage_bytes: 0,
        swapchain_metrics,
        total_com_presents,
        live_com_objects_leaked,
        captured_png_dimensions,
        captured_non_black_pixels,
        captured_png_sha256,
        dxbc_cache_hits: d3d12_stats.dxbc_cache_hits,
        dxbc_cache_misses: d3d12_stats.dxbc_cache_misses,
        exec_cache_stats,
        rows_lost,
        wall_time_us: wall_start.elapsed().as_micros() as u64,
        snapshot: snap,
    })
}

#[cfg(test)]
#[path = "linux64_exec/xinput_tests.rs"]
mod xinput_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linux_abi::{
        clear_guest_veh_handlers, guard_faults_emulated, is_guard_page_armed, register_guard_pages,
        register_guest_veh, unregister_guard_pages, unregister_guest_veh, GuestSignalBridge,
        LinuxVmMapping, LinuxVmProt, Win64ExceptionPointers,
    };
    use crate::mapper::ExecutableThunkArena;
    use al_hle::win64_os_ext::xinput_ext::XINPUT_STATE as RawXInputState;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    static LAST_VEH_CODE: AtomicU32 = AtomicU32::new(0);
    static LAST_VEH_ADDR: AtomicU64 = AtomicU64::new(0);
    static GUARD_TEST_TARGET: AtomicU64 = AtomicU64::new(0);

    unsafe extern "win64" fn test_page_guard_veh(ptrs: *mut Win64ExceptionPointers) -> i32 {
        if ptrs.is_null() {
            return 0;
        }
        let rec = &*(*ptrs).exception_record;
        if rec.exception_code == 0x8000_0001 && rec.number_parameters >= 2 {
            let addr = rec.exception_information[1];
            let target = GUARD_TEST_TARGET.load(Ordering::Acquire);
            if target != 0 && addr >= target && addr < target + PAGE_SIZE as u64 {
                LAST_VEH_CODE.store(rec.exception_code, Ordering::Release);
                LAST_VEH_ADDR.store(addr, Ordering::Release);
                return -1; // EXCEPTION_CONTINUE_EXECUTION
            }
        }
        0 // EXCEPTION_CONTINUE_SEARCH
    }

    unsafe extern "win64" fn test_av_patch_rip_and_rax_veh(
        ptrs: *mut Win64ExceptionPointers,
    ) -> i32 {
        if ptrs.is_null() {
            return 0;
        }
        let rec = &*(*ptrs).exception_record;
        let ctx = &mut *(*ptrs).context_record;
        if rec.exception_code == 0xC000_0005 {
            LAST_VEH_CODE.store(rec.exception_code, Ordering::Release);
            LAST_VEH_ADDR.store(rec.exception_information[1], Ordering::Release);
            // Patch RAX = 0xCAFE_BEEF_1234_5678 and advance RIP past 2-byte `mov eax, [rax]` (`8B 00`).
            let rip = u64::from_le_bytes(ctx.raw[0xF8..0x100].try_into().unwrap());
            ctx.raw[0x78..0x80].copy_from_slice(&0xCAFE_BEEF_1234_5678u64.to_le_bytes());
            ctx.raw[0xF8..0x100].copy_from_slice(&(rip + 2).to_le_bytes());
            return -1; // EXCEPTION_CONTINUE_EXECUTION
        }
        if rec.exception_code == 0xC000_001D {
            LAST_VEH_CODE.store(rec.exception_code, Ordering::Release);
            // Advance RIP past 2-byte `ud2` (`0F 0B`) and patch RAX = 0x5566_7788.
            let rip = u64::from_le_bytes(ctx.raw[0xF8..0x100].try_into().unwrap());
            ctx.raw[0x78..0x80].copy_from_slice(&0x0000_0000_5566_7788u64.to_le_bytes());
            ctx.raw[0xF8..0x100].copy_from_slice(&(rip + 2).to_le_bytes());
            return -1;
        }
        0
    }

    #[test]
    fn page_guard_oneshot_fault_triggers_veh_unprotects_and_resumes() {
        let _lock = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _sig = GuestSignalBridge::install().expect("install signal bridge");
        clear_guest_veh_handlers();
        LAST_VEH_CODE.store(0, Ordering::Release);
        LAST_VEH_ADDR.store(0, Ordering::Release);

        let mut map =
            LinuxVmMapping::map_with_prot_aligned(None, PAGE_SIZE, 65_536, LinuxVmProt::ReadWrite)
                .expect("64KiB aligned mapping");
        assert_eq!(map.base_addr() % 65_536, 0);
        map.as_mut_slice()[..8].copy_from_slice(&0xDEAD_C0DE_1122_3344u64.to_le_bytes());
        GUARD_TEST_TARGET.store(map.base_addr(), Ordering::Release);

        let vh = register_guest_veh(1, test_page_guard_veh as *const () as usize);
        assert_ne!(vh, 0);

        let before = guard_faults_emulated();
        register_guard_pages(map.base_addr(), PAGE_SIZE, LinuxVmProt::ReadWrite)
            .expect("arm PAGE_GUARD");
        assert!(is_guard_page_armed(map.base_addr()));

        // First read faults -> STATUS_GUARD_PAGE_VIOLATION (0x80000001) -> one-shot unprotect -> resumes!
        let val = unsafe { (map.base_addr() as usize as *const u64).read_volatile() };
        assert_eq!(val, 0xDEAD_C0DE_1122_3344);
        assert_eq!(LAST_VEH_CODE.load(Ordering::Acquire), 0x8000_0001);
        assert_eq!(LAST_VEH_ADDR.load(Ordering::Acquire), map.base_addr());
        assert!(!is_guard_page_armed(map.base_addr()));
        assert!(guard_faults_emulated() > before);

        // Second read must NOT fault (one-shot cleared).
        LAST_VEH_CODE.store(0, Ordering::Release);
        let val2 = unsafe { (map.base_addr() as usize as *const u64).read_volatile() };
        assert_eq!(val2, 0xDEAD_C0DE_1122_3344);
        assert_eq!(LAST_VEH_CODE.load(Ordering::Acquire), 0);

        assert_eq!(unregister_guest_veh(vh), 1);
        unregister_guard_pages(map.base_addr(), PAGE_SIZE);
        GUARD_TEST_TARGET.store(0, Ordering::Release);
    }

    #[test]
    fn intentional_access_violation_and_sigill_patch_rip_and_resume_via_veh() {
        let _lock = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _sig = GuestSignalBridge::install().expect("install signal bridge");
        clear_guest_veh_handlers();
        LAST_VEH_CODE.store(0, Ordering::Release);
        LAST_VEH_ADDR.store(0, Ordering::Release);

        let vh = register_guest_veh(1, test_av_patch_rip_and_rax_veh as *const () as usize);
        assert_ne!(vh, 0);

        // Test 1: xor rax, rax; mov eax, [rax] (2 bytes: 8B 00); ret
        // VEH sees EXCEPTION_ACCESS_VIOLATION (0xC0000005), patches RAX + RIP += 2 -> returns patched RAX!
        let mut av_arena = ExecutableThunkArena::new(64).expect("thunk arena");
        let av_entry = av_arena
            .emit_stub(&[0x48, 0x31, 0xC0, 0x8B, 0x00, 0xC3])
            .expect("emit AV stub");
        av_arena.finalize_rx().expect("finalize RX");
        let av_fn: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(av_entry as usize) };
        let res = av_fn();
        assert_eq!(LAST_VEH_CODE.load(Ordering::Acquire), 0xC000_0005);
        assert_eq!(LAST_VEH_ADDR.load(Ordering::Acquire), 0);
        assert_eq!(res, 0xCAFE_BEEF_1234_5678);

        // Test 2: ud2 (2 bytes: 0F 0B); ret -> SIGILL -> EXCEPTION_ILLEGAL_INSTRUCTION (0xC000001D)
        LAST_VEH_CODE.store(0, Ordering::Release);
        let mut ill_arena = ExecutableThunkArena::new(64).expect("ill arena");
        let ill_entry = ill_arena
            .emit_stub(&[0x0F, 0x0B, 0xC3])
            .expect("emit ud2 stub");
        ill_arena.finalize_rx().expect("finalize RX");
        let ill_fn: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(ill_entry as usize) };
        let ill_res = ill_fn();
        assert_eq!(LAST_VEH_CODE.load(Ordering::Acquire), 0xC000_001D);
        assert_eq!(ill_res, 0x0000_0000_5566_7788);

        assert_eq!(unregister_guest_veh(vh), 1);
    }

    #[test]
    fn case_insensitive_linux_path_resolves_mixed_case_and_keeps_parent_dir_strict() {
        let dir = std::env::temp_dir().join(format!(
            "al_case_probe_{}_{}",
            std::process::id(),
            super::resolve_case_insensitive_linux_path(PathBuf::from("/"))
                .to_string_lossy()
                .len()
        ));
        let sub = dir.join("SubDir");
        fs::create_dir_all(&sub).expect("create temp subdir");
        let file = sub.join("LayerScene.Pak");
        fs::write(&file, b"ok").expect("write probe file");

        let upper = PathBuf::from(file.to_string_lossy().to_ascii_uppercase());
        let resolved = super::resolve_case_insensitive_linux_path(upper);
        assert_eq!(fs::read(&resolved).expect("read resolved"), b"ok");

        let trav = dir
            .join("NO_SUCH_DIR")
            .join("..")
            .join("SubDir")
            .join("LayerScene.Pak");
        assert_eq!(
            super::resolve_case_insensitive_linux_path(trav.clone()),
            trav
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn slist_push_pop_flush_and_depth_follow_win64_header_layout() {
        #[repr(C, align(16))]
        struct AlignedHead([u64; 2]);
        #[repr(C, align(16))]
        struct AlignedNode([u64; 2]);

        let mut head = AlignedHead([u64::MAX, u64::MAX]);
        let mut n1 = AlignedNode([0, 0x1111]);
        let mut n2 = AlignedNode([0, 0x2222]);
        let mut n3 = AlignedNode([0, 0x3333]);

        unsafe {
            hle_initialize_slist_head(&raw mut head.0);
            assert_eq!(hle_query_depth_slist(&raw const head.0), 0);
            assert!(hle_interlocked_pop_entry_slist(&raw mut head.0).is_null());

            let prev1 = hle_interlocked_push_entry_slist(&raw mut head.0, n1.0.as_mut_ptr());
            assert!(prev1.is_null());
            assert_eq!(hle_query_depth_slist(&raw const head.0), 1);

            let prev2 = hle_interlocked_push_entry_slist(&raw mut head.0, n2.0.as_mut_ptr());
            assert_eq!(prev2, n1.0.as_mut_ptr());
            assert_eq!(hle_query_depth_slist(&raw const head.0), 2);

            let prev3 = hle_interlocked_push_entry_slist(&raw mut head.0, n3.0.as_mut_ptr());
            assert_eq!(prev3, n2.0.as_mut_ptr());
            assert_eq!(hle_query_depth_slist(&raw const head.0), 3);
            assert_eq!(head.0[0] & 0xFFFF, 3);
            assert_eq!(head.0[0] >> 16, 3);
            assert_eq!(head.0[1] as usize, n3.0.as_mut_ptr() as usize);

            assert_eq!(
                hle_interlocked_pop_entry_slist(&raw mut head.0),
                n3.0.as_mut_ptr()
            );
            assert_eq!(hle_query_depth_slist(&raw const head.0), 2);
            assert_eq!(
                hle_interlocked_pop_entry_slist(&raw mut head.0),
                n2.0.as_mut_ptr()
            );
            assert_eq!(
                hle_interlocked_pop_entry_slist(&raw mut head.0),
                n1.0.as_mut_ptr()
            );
            assert_eq!(hle_query_depth_slist(&raw const head.0), 0);
            assert!(hle_interlocked_pop_entry_slist(&raw mut head.0).is_null());

            // Flush returns entire chain LIFO-linked and resets depth to 0.
            let _ = hle_interlocked_push_entry_slist(&raw mut head.0, n1.0.as_mut_ptr());
            let _ = hle_interlocked_push_entry_slist(&raw mut head.0, n2.0.as_mut_ptr());
            let flushed = hle_interlocked_flush_slist(&raw mut head.0);
            assert_eq!(flushed, n2.0.as_mut_ptr());
            assert_eq!(n2.0[0] as usize, n1.0.as_mut_ptr() as usize);
            assert_eq!(n1.0[0], 0);
            assert_eq!(hle_query_depth_slist(&raw const head.0), 0);
            assert!(hle_interlocked_pop_entry_slist(&raw mut head.0).is_null());
        }
    }

    #[test]
    fn lstrlen_w_and_a_measure_null_terminated_lengths() {
        let wide_empty = [0u16];
        let wide_bmp = [b'A' as u16, 0x00E9, 0x2605, b'Z' as u16, 0u16];
        let ansi_empty = [0u8];
        let ansi_str = b"WS2_32.dll\0";
        unsafe {
            assert_eq!(hle_lstrlen_w(std::ptr::null()), 0);
            assert_eq!(hle_lstrlen_w(wide_empty.as_ptr()), 0);
            assert_eq!(hle_lstrlen_w(wide_bmp.as_ptr()), 4);
            assert_eq!(hle_lstrlen_a(std::ptr::null()), 0);
            assert_eq!(hle_lstrlen_a(ansi_empty.as_ptr()), 0);
            assert_eq!(hle_lstrlen_a(ansi_str.as_ptr()), 10);
        }
    }

    #[test]
    fn ucrt_math_and_vcruntime_abi_thunks_preserve_win64_float_registers_and_tls_state() {
        unsafe {
            let f_tanhf: unsafe extern "win64" fn(f32) -> f32 = hle_crt_tanhf;
            let f_tanh: unsafe extern "win64" fn(f64) -> f64 = hle_crt_tanh;
            let f_log2: unsafe extern "win64" fn(f64) -> f64 = hle_crt_log2;
            let f_log2f: unsafe extern "win64" fn(f32) -> f32 = hle_crt_log2f;
            let f_log10: unsafe extern "win64" fn(f64) -> f64 = hle_crt_log10;
            let f_log10f: unsafe extern "win64" fn(f32) -> f32 = hle_crt_log10f;
            let f_fmod: unsafe extern "win64" fn(f64, f64) -> f64 = hle_crt_fmod;
            let f_fmodf: unsafe extern "win64" fn(f32, f32) -> f32 = hle_crt_fmodf;
            let f_round: unsafe extern "win64" fn(f64) -> f64 = hle_crt_round;
            let f_roundf: unsafe extern "win64" fn(f32) -> f32 = hle_crt_roundf;
            let f_trunc: unsafe extern "win64" fn(f64) -> f64 = hle_crt_trunc;
            let f_truncf: unsafe extern "win64" fn(f32) -> f32 = hle_crt_truncf;
            let f_exp2: unsafe extern "win64" fn(f64) -> f64 = hle_crt_exp2;
            let f_exp2f: unsafe extern "win64" fn(f32) -> f32 = hle_crt_exp2f;
            let f_cbrt: unsafe extern "win64" fn(f64) -> f64 = hle_crt_cbrt;
            let f_cbrtf: unsafe extern "win64" fn(f32) -> f32 = hle_crt_cbrtf;
            let f_hypot: unsafe extern "win64" fn(f64, f64) -> f64 = hle_crt_hypot;
            let f_hypotf: unsafe extern "win64" fn(f32, f32) -> f32 = hle_crt_hypotf;

            assert!((f_tanhf(0.75) - 0.75_f32.tanh()).abs() < 1e-6);
            assert!((f_tanh(0.75) - 0.75_f64.tanh()).abs() < 1e-12);
            assert!((f_log2(8.0) - 3.0).abs() < 1e-12);
            assert!((f_log2f(32.0) - 5.0).abs() < 1e-6);
            assert!((f_log10(1000.0) - 3.0).abs() < 1e-12);
            assert!((f_log10f(100.0) - 2.0).abs() < 1e-6);
            assert!((f_fmod(7.5, 2.25) - 0.75).abs() < 1e-12);
            assert!((f_fmodf(-7.5, 2.25) - (-0.75)).abs() < 1e-6);
            assert_eq!(f_round(2.5), 3.0);
            assert_eq!(f_roundf(-2.5), -3.0);
            assert_eq!(f_trunc(-3.9), -3.0);
            assert_eq!(f_truncf(3.9), 3.0);
            assert!((f_exp2(5.0) - 32.0).abs() < 1e-12);
            assert!((f_exp2f(-2.0) - 0.25).abs() < 1e-6);
            assert!((f_cbrt(27.0) - 3.0).abs() < 1e-12);
            assert!((f_cbrtf(-8.0) - (-2.0)).abs() < 1e-6);
            assert!((f_hypot(3.0, 4.0) - 5.0).abs() < 1e-12);
            assert!((f_hypotf(5.0, 12.0) - 13.0).abs() < 1e-6);

            // _configthreadlocale transitions and invalid input validation.
            let initial = hle_crt_configthreadlocale(0);
            assert_eq!(initial, 2);
            assert_eq!(hle_crt_configthreadlocale(1), 2);
            assert_eq!(hle_crt_configthreadlocale(0), 1);
            assert_eq!(hle_crt_configthreadlocale(99), -1);
            assert_eq!(hle_crt_configthreadlocale(2), 1);

            // VCRUNTIME140 exception TLS slots and handler return value.
            let cur_exc = hle_vcrt_current_exception();
            let cur_ctx = hle_vcrt_current_exception_context();
            assert!(!cur_exc.is_null() && !cur_ctx.is_null());
            assert_ne!(cur_exc, cur_ctx);
            *cur_exc = 0x1111_2222usize as *mut std::ffi::c_void;
            *cur_ctx = 0x3333_4444usize as *mut std::ffi::c_void;
            assert_eq!(*hle_vcrt_current_exception() as usize, 0x1111_2222);
            assert_eq!(*hle_vcrt_current_exception_context() as usize, 0x3333_4444);
            *cur_exc = std::ptr::null_mut();
            *cur_ctx = std::ptr::null_mut();
            assert_eq!(
                hle_vcrt_cxx_frame_handler(
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                1
            );
        }
    }

    #[test]
    fn wayland_wheel_messages_use_screen_coordinates_and_motion_stays_local() {
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "wheel-coordinates",
            "AnotherLayer",
            build_info().crate_version,
            detect_host_cpu_features(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let windows = Arc::new(WindowRuntime::new());
        let geometry = al_hle::win64_os_ext::godot_batch3::GodotBatch3State::new();
        geometry.attach_windows(Arc::clone(&windows));
        let hwnd = windows
            .create_window_ex(
                true,
                CreateWindowDesc {
                    x: 120,
                    y: 80,
                    width: 800,
                    height: 600,
                    ..CreateWindowDesc::default()
                },
                &recorder,
            )
            .expect("create window");
        let read_point = |message| {
            post_virtual_mouse_message(&windows, &geometry, hwnd, message, 120 << 16, (111, 222));
            let msg = windows
                .peek_message_a(hwnd, message, message, PM_REMOVE, &recorder)
                .expect("posted mouse message");
            assert_eq!(msg.wparam, 120 << 16);
            [
                i32::from(msg.lparam as i16),
                i32::from((msg.lparam >> 16) as i16),
            ]
        };
        for message in [WM_MOUSEHWHEEL, WM_MOUSEWHEEL] {
            let mut point = read_point(message);
            assert_eq!(point, [231, 302]);
            // SAFETY: point is writable for the duration of ScreenToClient.
            assert_eq!(
                unsafe { geometry.screen_to_client(hwnd as *mut c_void, &mut point) },
                1
            );
            assert_eq!(point, [111, 222]);
        }
        geometry.note_window_pos(hwnd, -500, -250, 800, 600, 0);
        assert_eq!(read_point(WM_MOUSEHWHEEL), [-389, -28]);
        assert_eq!(read_point(0x0200), [111, 222]); // WM_MOUSEMOVE
    }

    #[test]
    fn win32_crt_window_and_setjmp_shims_work_correctly() {
        unsafe {
            let mut rect = [0i32, 0, 1280, 720];
            assert_eq!(hle_adjust_window_rect(&mut rect, 0x00CF_0000, 0), 1);
            assert_eq!(hle_adjust_window_rect(std::ptr::null_mut(), 0, 0), 0);

            assert_eq!(hle_crt_lc_codepage_func(), 0);
            assert_eq!(hle_crt_mb_cur_max_func(), 1);
            assert_eq!(hle_crt_ismbblead(b'A' as u32), 0);
            let msg = read_cstr(hle_crt_strerror(22)).expect("strerror(22)");
            assert!(msg.contains("Invalid argument"));

            let s = b"hello world\0";
            assert_eq!(
                hle_crt_memchr(s.as_ptr(), b'w' as i32, 11) as usize - s.as_ptr() as usize,
                6
            );
            assert_eq!(
                hle_crt_strchr(s.as_ptr(), b'o' as i32) as usize - s.as_ptr() as usize,
                4
            );
            assert!(hle_crt_strdup(std::ptr::null()).is_null());
            assert_eq!(
                hle_crt_strcmp(s.as_ptr(), c"hello world".as_ptr().cast::<u8>()),
                0
            );

            let wide_path: Vec<u16> = "T:\\assets\\shaders_VSMain.cso\0".encode_utf16().collect();
            let slash = hle_crt_wcsrchr(wide_path.as_ptr(), b'\\' as u16);
            assert!(!slash.is_null());
            assert_eq!(slash as usize - wide_path.as_ptr() as usize, 9 * 2);

            let wa: Vec<u16> = "ShaderModel\0".encode_utf16().collect();
            let wb: Vec<u16> = "shadermodel\0".encode_utf16().collect();
            assert_eq!(hle_crt_wcsnicmp(wa.as_ptr(), wb.as_ptr(), 11), 0);

            let num = b"  -0x2a_tail\0";
            let mut endp = std::ptr::null();
            let parsed = hle_crt_strtoul(num.as_ptr(), &mut endp, 0);
            assert_eq!(parsed, (-42i32) as u32);
            assert_eq!(*endp, b'_');

            let fmt = b"val=%d str=%s\0";
            let arg_str = b"ok\0";
            let ap = [49u64, arg_str.as_ptr() as usize as u64];
            let mut buf = [0u8; 32];
            assert_eq!(hle_crt_vscprintf(fmt.as_ptr(), ap.as_ptr()), 13);
            let n = hle_crt_vsnprintf(buf.as_mut_ptr(), buf.len(), fmt.as_ptr(), ap.as_ptr());
            assert_eq!(n, 13);
            assert_eq!(read_cstr(buf.as_ptr()).as_deref(), Some("val=49 str=ok"));

            #[cfg(target_arch = "x86_64")]
            {
                let mut jmp_buf = [0u8; 256];
                let mut visited = 0i32;
                let r = hle_crt_setjmp(jmp_buf.as_mut_ptr(), std::ptr::null_mut());
                if r == 0 {
                    std::ptr::write_volatile(&mut visited, 1);
                    hle_crt_longjmp(jmp_buf.as_ptr(), 99);
                } else {
                    assert_eq!(r, 99);
                    assert_eq!(std::ptr::read_volatile(&visited), 1);
                }
            }
        }
    }

    #[test]
    fn vcruntime_cxx_throw_exception_sets_tls_pointer_and_exits_via_guest_guard() {
        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _lock = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe {
            *hle_vcrt_current_exception() = std::ptr::null_mut();
            let outcome = crate::linux_abi::call_win64_with_exit_guard(
                hle_vcrt_cxx_throw_exception as *const () as usize as u64,
                0x1234_5678,
            );
            assert_eq!(
                outcome,
                crate::linux_abi::GuestCallOutcome::ExitedViaJump(0xE06D_7363)
            );
            assert_eq!(*hle_vcrt_current_exception() as usize, 0x1234_5678);
            *hle_vcrt_current_exception() = std::ptr::null_mut();
        }
    }

    #[test]
    fn dxgi_declare_adapter_removal_support_and_vswprintf_s_work() {
        unsafe {
            assert_eq!(hle_dxgi_declare_adapter_removal_support(), 0);
            assert_ne!(hle_crt_wassert as *const () as usize, 0);

            let fmt: Vec<u16> = "f=%d s=%s\0".encode_utf16().collect();
            let msg = b"al50\0";
            let ap = [50u64, msg.as_ptr() as usize as u64];
            let mut out = [0u16; 32];
            let written =
                hle_crt_vswprintf_s(out.as_mut_ptr(), out.len(), fmt.as_ptr(), ap.as_ptr());
            assert_eq!(written, 11);
            assert_eq!(read_wstr(out.as_ptr()).as_deref(), Some("f=50 s=al50"));

            let mut small = [0u16; 6];
            assert_eq!(
                hle_crt_vswprintf_s(small.as_mut_ptr(), small.len(), fmt.as_ptr(), ap.as_ptr()),
                -1
            );
            assert_eq!(small[5], 0);
        }
    }

    #[test]
    fn processor_features_and_llp64_printf_formatting_match_win64_spec() {
        unsafe {
            set_last_error(42);
            assert_eq!(hle_is_processor_feature_present(6), 1); // PF_XMMI_INSTRUCTIONS_AVAILABLE (SSE)
            assert_eq!(hle_is_processor_feature_present(10), 1); // PF_XMMI64_INSTRUCTIONS_AVAILABLE (SSE2)
            assert_eq!(hle_is_processor_feature_present(12), 1); // PF_NX_ENABLED
            assert_eq!(hle_is_processor_feature_present(23), 1); // PF_FASTFAIL_AVAILABLE
            assert_eq!(hle_is_processor_feature_present(999), 0);
            assert_eq!(get_last_error(), 42);

            let args = [
                0xDEAD_BEEF_0000_002Au64,
                0xCAFE_BABE_0000_002Au64,
                0x0000_0001_0000_0005u64,
                0x0000_0001_0000_0005u64,
                0x0000_0001_0000_0005u64,
            ];
            let mut idx = 0usize;
            let formatted = format_crt_printf_with_reader("%ld %lx %lld %zu %I64x", || {
                let v = args.get(idx).copied();
                idx += 1;
                v
            });
            assert_eq!(formatted, "42 2a 4294967301 4294967301 100000005");
        }
    }

    #[test]
    fn enum_display_settings_and_c_locale_crt_helpers_work() {
        assert_eq!(std::mem::size_of::<WinDevModeW>(), 220);
        unsafe {
            let mut dm: WinDevModeW = std::mem::zeroed();
            assert_eq!(
                hle_enum_display_settings_w(ptr::null(), u32::MAX, &mut dm),
                1
            );
            assert_eq!(dm.dm_size, 220);
            assert_eq!(dm.dm_pels_width, 1920);
            assert_eq!(dm.dm_pels_height, 1080);
            assert_eq!(dm.dm_display_frequency, 60);
            assert_eq!(hle_enum_display_settings_w(ptr::null(), 1, &mut dm), 0);

            assert_eq!(
                read_cstr(hle_crt_setlocale(0, c"C".as_ptr().cast())).as_deref(),
                Some("C")
            );
            assert_eq!(
                read_cstr(hle_crt_setlocale(0, ptr::null())).as_deref(),
                Some("C")
            );
            assert_eq!(hle_crt_towlower(u16::from(b'Z')), u16::from(b'z'));
            assert_eq!(hle_crt_towupper(u16::from(b'a')), u16::from(b'A'));
            assert_eq!(hle_crt_iswctype(u16::from(b'A'), 0x0001), 1); // _UPPER
            assert_eq!(hle_crt_iswctype(u16::from(b'7'), 0x0004), 1); // _DIGIT
            assert_eq!(hle_crt_iswctype(u16::from(b' '), 0x0008), 1); // _SPACE

            let mut dst = [0u8; 8];
            assert_eq!(
                hle_crt_strxfrm(dst.as_mut_ptr(), c"hello".as_ptr().cast(), dst.len()),
                5
            );
            assert_eq!(read_cstr(dst.as_ptr()).as_deref(), Some("hello"));

            let tm = CrtTm {
                tm_sec: 9,
                tm_min: 5,
                tm_hour: 14,
                tm_mday: 17,
                tm_mon: 11,
                tm_year: 126,
                tm_wday: 4,
                tm_yday: 350,
                tm_isdst: 0,
            };
            let mut ts = [0u8; 64];
            let n = hle_crt_strftime(
                ts.as_mut_ptr(),
                ts.len(),
                c"%Y-%m-%d %H:%M:%S".as_ptr().cast(),
                &tm,
            );
            assert_eq!(n, 19);
            assert_eq!(
                read_cstr(ts.as_ptr()).as_deref(),
                Some("2026-12-17 14:05:09")
            );

            let fmt_w: Vec<u16> = "%F %R\0".encode_utf16().collect();
            let mut ws = [0u16; 32];
            let wn = hle_crt_wcsftime(ws.as_mut_ptr(), ws.len(), fmt_w.as_ptr(), &tm);
            assert_eq!(wn, 16);
            assert_eq!(read_wstr(ws.as_ptr()).as_deref(), Some("2026-12-17 14:05"));
        }
    }

    #[test]
    fn guest_path_normalization_sandbox_c_root_and_traversal_guards() {
        assert!(matches!(
            normalize_guest_path("D:\\proj", r"\\?\C:\Users\AnotherLayer\AppData\Roaming\Godot"),
            Ok(NormalizedGuestPath::Win32 { ref canonical, trailing_sep: false })
                if canonical == r"C:\Users\AnotherLayer\AppData\Roaming\Godot"
        ));
        assert!(matches!(
            normalize_guest_path(r"D:\proj\sub", r".\assets\..\data\cfg.json"),
            Ok(NormalizedGuestPath::Win32 { ref canonical, trailing_sep: false })
                if canonical == r"D:\proj\sub\data\cfg.json"
        ));
        assert!(matches!(
            normalize_guest_path(r"C:\base", r"C:rel\file.bin"),
            Ok(NormalizedGuestPath::Win32 { ref canonical, trailing_sep: false })
                if canonical == r"C:\base\rel\file.bin"
        ));
        assert!(matches!(
            normalize_guest_path(r"D:\", "/tmp/godot_proj"),
            Ok(NormalizedGuestPath::Posix(ref p)) if p == "/tmp/godot_proj"
        ));
        assert!(matches!(
            normalize_guest_path(r"D:\", r"\\?\\tmp\godot_proj\project.godot"),
            Ok(NormalizedGuestPath::Posix(ref p)) if p == "/tmp/godot_proj/project.godot"
        ));
        assert!(matches!(
            normalize_guest_path(r"D:\", "//?//tmp/godot_proj"),
            Ok(NormalizedGuestPath::Posix(ref p)) if p == "/tmp/godot_proj"
        ));
        assert!(matches!(
            normalize_guest_path(r"D:\", "//?/C:/Users/AnotherLayer/AppData/Roaming"),
            Ok(NormalizedGuestPath::Win32 { ref canonical, trailing_sep: false })
                if canonical == r"C:\Users\AnotherLayer\AppData\Roaming"
        ));
        assert!(matches!(
            normalize_guest_path("/tmp/godot_proj", r"\tmp\godot_proj"),
            Ok(NormalizedGuestPath::Posix(ref p)) if p == "/tmp/godot_proj"
        ));
        assert!(matches!(
            normalize_guest_path("/tmp/godot_proj", "project.godot"),
            Ok(NormalizedGuestPath::Posix(ref p)) if p == "/tmp/godot_proj/project.godot"
        ));
        assert!(matches!(
            normalize_guest_path(r"D:\", "nul:"),
            Ok(NormalizedGuestPath::DeviceNull)
        ));
        assert!(normalize_guest_path(r"D:\proj", r"..\..\etc\passwd").is_err());
        assert!(normalize_guest_path(r"T:\", r"T:\..\outside").is_err());
        assert!(normalize_guest_path(r"D:\", r"\\server\share\file").is_err());
        assert!(normalize_guest_path(r"D:\", "//server/share/file").is_err());
        assert!(normalize_guest_path(r"D:\", r"\\?\UNC\server\share").is_err());
        assert!(normalize_guest_path(r"D:\", "//?/UNC/server/share").is_err());
        assert!(normalize_guest_path(r"D:\", r"\\?\\\server\share").is_err());
        assert!(normalize_guest_path(r"D:\", "/tmp/../../etc/passwd").is_err());
        assert!(normalize_guest_path(r"D:\", r"\\?\\tmp\..\..\etc\passwd").is_err());

        let c_root = create_sandbox_c_root().expect("create sandbox C root");
        let vfs = VfsRouter::new(Arc::new(AtomicU64::new(0x7100_0000)));
        vfs.mount_root("C:\\", &c_root).expect("mount C:\\");
        let (_root, roaming_host) = vfs
            .resolve_guest_path(r"C:\Users\AnotherLayer\AppData\Roaming")
            .expect("resolve roaming dir");
        assert!(roaming_host.is_dir());
        let (_root_dir, root_host) = vfs.resolve_guest_path(r"C:\").expect("resolve C:\\");
        assert!(root_host.is_dir());
        assert!(vfs.resolve_guest_path(r"C:\Users\..\..\..\secret").is_err());
        let _ = fs::remove_dir_all(&c_root);
    }

    #[test]
    fn sharded_heap_and_co_task_mem_alloc_free_stay_consistent() {
        let mut seen_shards = BTreeSet::new();
        for idx in 0..256usize {
            let synth_addr = 0x0000_7F00_0000_0000usize + idx * 0x1010;
            seen_shards.insert(heap_shard_index(synth_addr));
        }
        assert!(seen_shards.len() > 16);

        let sh_known: unsafe extern "win64" fn(*const u8, u32, *mut c_void, *mut *mut u16) -> i32 = unsafe {
            std::mem::transmute(
                al_hle::win64_os_ext::lookup_win64_os_export("shell32.dll", "SHGetKnownFolderPath")
                    .expect("SHGetKnownFolderPath") as usize,
            )
        };
        // FOLDERID_RoamingAppData ({3EB685DB-65F9-4CF6-A03A-E3EF65729F3D})
        let folder_id_roaming: [u8; 16] = [
            0xDB, 0x85, 0xB6, 0x3E, 0xF9, 0x65, 0xF6, 0x4C, 0xA0, 0x3A, 0xE3, 0xEF, 0x65, 0x72,
            0x9F, 0x3D,
        ];
        unsafe {
            let mut wide_ptr: *mut u16 = ptr::null_mut();
            let hr = sh_known(
                folder_id_roaming.as_ptr(),
                0,
                ptr::null_mut(),
                &mut wide_ptr,
            );
            assert_eq!(hr, 0);
            assert!(!wide_ptr.is_null());
            assert!(al_hle::win64_os_ext::default_os_ext()
                .com
                .is_tracked_ptr(wide_ptr.cast()));
            let p2 = hle_ole_co_task_mem_realloc(wide_ptr.cast(), 512);
            assert!(!p2.is_null());
            assert!(al_hle::win64_os_ext::default_os_ext()
                .com
                .is_tracked_ptr(p2));
            hle_ole_co_task_mem_free(p2);
            assert!(!al_hle::win64_os_ext::default_os_ext()
                .com
                .is_tracked_ptr(p2));
        }
    }

    #[test]
    fn seh_unwind_ex_thunks_catalog_lookup_capture_and_synthetic_frame() {
        use crate::seh_dispatch::{
            read_captured_context_snapshot, CScopeEntry, CScopeTable, CONTEXT_FULL,
            EXCEPTION_TARGET_UNWIND, EXCEPTION_UNWINDING, WIN64_CONTEXT_SIZE,
            WIN64_DISPATCHER_CONTEXT_SIZE, WIN64_EXCEPTION_RECORD_SIZE,
            WIN64_UNWIND_HISTORY_TABLE_SIZE,
        };
        use crate::seh_unwind::{
            UNW_FLAG_EHANDLER, UNW_FLAG_NHANDLER, UNW_FLAG_UHANDLER, UWOP_ALLOC_SMALL,
            UWOP_PUSH_NONVOL,
        };
        use al_loader::RuntimeFunction;

        // 1. Verify PRE_EMIT_HLE_CATALOG has 0 duplicates and includes all requested SEH symbols.
        let mut seen_catalog = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen_catalog.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }

        let expected_seh_pairs = [
            ("kernel32.dll", "RtlCaptureContext"),
            ("kernel32.dll", "RtlUnwind"),
            ("kernel32.dll", "RtlUnwindEx"),
            ("kernel32.dll", "__C_specific_handler"),
            ("kernelbase.dll", "RtlCaptureContext"),
            ("kernelbase.dll", "RtlUnwind"),
            ("kernelbase.dll", "RtlUnwindEx"),
            ("kernelbase.dll", "__C_specific_handler"),
            ("ntdll.dll", "RtlCaptureContext"),
            ("ntdll.dll", "RtlUnwind"),
            ("ntdll.dll", "RtlUnwindEx"),
            ("ntdll.dll", "__C_specific_handler"),
            ("vcruntime140.dll", "__C_specific_handler"),
            ("msvcrt.dll", "__C_specific_handler"),
        ];
        for &(dll, sym) in &expected_seh_pairs {
            assert!(
                seen_catalog.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            let resolved = hle_target_addr_for_symbol(dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
            assert_ne!(
                resolved, hle_crt_ret_zero as *const () as usize as u64,
                "{dll}!{sym} must not still route to hle_crt_ret_zero"
            );
        }
        assert_eq!(
            hle_target_addr_for_symbol("ucrtbase.dll", "__C_specific_handler"),
            Some(hle_c_specific_handler as *const () as usize as u64)
        );
        assert_eq!(
            hle_target_addr_for_symbol("vcruntime140_1.dll", "__C_specific_handler"),
            Some(hle_c_specific_handler as *const () as usize as u64)
        );

        let f_capture: unsafe extern "win64" fn(*mut u8) = unsafe {
            std::mem::transmute(
                hle_target_addr_for_symbol("kernel32.dll", "RtlCaptureContext").unwrap() as usize,
            )
        };
        let f_unwind: unsafe extern "win64" fn(u64, u64, *mut u8, u64) = unsafe {
            std::mem::transmute(
                hle_target_addr_for_symbol("ntdll.dll", "RtlUnwind").unwrap() as usize,
            )
        };
        let f_unwind_ex: unsafe extern "win64" fn(u64, u64, *mut u8, u64, *mut u8, *mut u8) = unsafe {
            std::mem::transmute(
                hle_target_addr_for_symbol("kernelbase.dll", "RtlUnwindEx").unwrap() as usize,
            )
        };
        let f_c_handler: unsafe extern "win64" fn(*mut u8, u64, *mut u8, *mut u8) -> i32 = unsafe {
            std::mem::transmute(
                hle_target_addr_for_symbol("vcruntime140.dll", "__C_specific_handler").unwrap()
                    as usize,
            )
        };

        // 2. Verify RtlCaptureContext rejects null, low, read-only, and truncated buffers,
        // and populates a valid 1232-byte CONTEXT_FULL buffer preserving caller registers/RIP.
        let ro_map = LinuxVmMapping::map_with_prot(None, PAGE_SIZE, LinuxVmProt::ReadOnly)
            .expect("RO mapping");
        let mut guard_map = LinuxVmMapping::map_rw(PAGE_SIZE * 2).expect("2-page mapping");
        guard_map.as_mut_slice()[..PAGE_SIZE].fill(0xBB);
        guard_map
            .protect_range(PAGE_SIZE, PAGE_SIZE, LinuxVmProt::NoAccess)
            .expect("arm guard page");
        let trunc_ctx_ptr = (guard_map.base_addr() + PAGE_SIZE as u64 - 512) as usize as *mut u8;

        unsafe {
            f_capture(ptr::null_mut());
            f_capture(0x1000usize as *mut u8);
            f_capture(ro_map.base_addr() as usize as *mut u8);
            f_capture(trunc_ctx_ptr);
        }
        assert!(guard_map.as_slice()[PAGE_SIZE - 512..PAGE_SIZE]
            .iter()
            .all(|&b| b == 0xBB));

        #[repr(C, align(16))]
        struct AlignedContext([u8; WIN64_CONTEXT_SIZE]);
        let mut ctx_buf = AlignedContext([0xAAu8; WIN64_CONTEXT_SIZE]);
        let mut probe_code = Vec::new();
        probe_code.extend_from_slice(&[0x53, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x28]);
        probe_code.extend_from_slice(&[0x48, 0xBB]);
        probe_code.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        probe_code.extend_from_slice(&[0x49, 0xBC]);
        probe_code.extend_from_slice(&0x99AA_BBCC_DDEE_FF00u64.to_le_bytes());
        probe_code.extend_from_slice(&[0xFF, 0xD2]); // call rdx (rcx = ctx_ptr)
        let call_ret_offset = probe_code.len() as u64;
        probe_code.extend_from_slice(&[0x48, 0xB8]);
        probe_code.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        probe_code.extend_from_slice(&[0x48, 0x39, 0xC3, 0x75, 0x16]);
        probe_code.extend_from_slice(&[0x48, 0xB8]);
        probe_code.extend_from_slice(&0x99AA_BBCC_DDEE_FF00u64.to_le_bytes());
        probe_code.extend_from_slice(&[0x49, 0x39, 0xC4, 0x75, 0x07]);
        probe_code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xEB, 0x02]);
        probe_code.extend_from_slice(&[0x31, 0xC0]);
        probe_code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0x41, 0x5C, 0x5B, 0xC3]);

        let mut probe_arena = ExecutableThunkArena::new(probe_code.len()).expect("probe arena");
        let probe_entry = probe_arena.emit_stub(&probe_code).expect("emit probe");
        probe_arena.finalize_rx().expect("finalize probe RX");
        let run_probe: unsafe extern "win64" fn(*mut u8, u64) -> u32 =
            unsafe { std::mem::transmute(probe_entry as usize) };
        let nonvol_ok = unsafe {
            run_probe(
                ctx_buf.0.as_mut_ptr(),
                hle_rtl_capture_context as *const () as usize as u64,
            )
        };
        assert_eq!(
            nonvol_ok, 1,
            "RtlCaptureContext must preserve Win64 nonvolatiles"
        );

        let mem_check = LinuxExecMem::new();
        let (ctx_flags, captured) =
            read_captured_context_snapshot(&mem_check, ctx_buf.0.as_ptr() as usize as u64)
                .expect("valid 1232-byte CONTEXT");
        assert_eq!(ctx_flags, CONTEXT_FULL);
        assert_eq!(captured.unwind.rip, probe_entry + call_ret_offset);
        assert_eq!(captured.unwind.rbx, 0x1122_3344_5566_7788);
        assert_eq!(captured.unwind.r12, 0x99AA_BBCC_DDEE_FF00);
        assert_ne!(captured.unwind.rsp, 0);
        assert_eq!(captured.seg_cs, 0x0033);
        assert_eq!(captured.seg_ss, 0x002B);
        assert!(ctx_buf.0[..0x30].iter().all(|&b| b == 0));

        // 3. Serialize dispatcher tests and test null/invalid pointer safety + valid synthetic frame.
        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        struct TestDispGuard;
        impl Drop for TestDispGuard {
            fn drop(&mut self) {
                TEST_SEH_DISPATCHER.with(|c| *c.borrow_mut() = None);
            }
        }
        let disp = Arc::new(SehDispatcher::new());
        TEST_SEH_DISPATCHER.with(|c| *c.borrow_mut() = Some(Arc::clone(&disp)));
        let _disp_guard = TestDispGuard;

        let mut small_rw = [0u8; 64];
        let snapshot_ctx_before = ctx_buf.0;
        unsafe {
            f_unwind(0, 0, ptr::null_mut(), 0);
            f_unwind(0, 0, trunc_ctx_ptr, 0);
            f_unwind_ex(0, 0, ptr::null_mut(), 0, ptr::null_mut(), ptr::null_mut());
            f_unwind_ex(
                0,
                0,
                ptr::null_mut(),
                0,
                ro_map.base_addr() as usize as *mut u8,
                ptr::null_mut(),
            );
            f_unwind_ex(
                0,
                0,
                small_rw.as_mut_ptr(),
                0,
                ctx_buf.0.as_mut_ptr(),
                ptr::null_mut(),
            );
            f_unwind_ex(
                0,
                0,
                ptr::null_mut(),
                0,
                ctx_buf.0.as_mut_ptr(),
                small_rw.as_mut_ptr(),
            );
        }
        assert_eq!(ctx_buf.0, snapshot_ctx_before);

        unsafe {
            assert_eq!(
                f_c_handler(ptr::null_mut(), 0, ptr::null_mut(), ptr::null_mut()),
                1
            );
            let mut exc_tmp = [0u8; WIN64_EXCEPTION_RECORD_SIZE];
            let mut dc_tmp = [0u8; WIN64_DISPATCHER_CONTEXT_SIZE];
            assert_eq!(
                f_c_handler(
                    exc_tmp.as_mut_ptr(),
                    0x10000,
                    ptr::null_mut(),
                    dc_tmp.as_mut_ptr()
                ),
                1
            );
            assert_eq!(
                f_c_handler(
                    exc_tmp.as_mut_ptr(),
                    0x10000,
                    ctx_buf.0.as_mut_ptr(),
                    ro_map.base_addr() as usize as *mut u8,
                ),
                1
            );
        }

        // 4. Valid synthetic 2-frame layout in W^X LinuxVmMapping (RX .text / RO .pdata+.rdata / RW stack+structs).
        let mut synth = LinuxVmMapping::map_rw(PAGE_SIZE * 3).expect("3-page synthetic image");
        let base = synth.base_addr();
        let ro_rva = PAGE_SIZE;
        let rw_rva = PAGE_SIZE * 2;
        let rw_base = base + rw_rva as u64;

        let finally_flag_addr = rw_base + 0x800;
        let finally_frame_addr = rw_base + 0x808;
        let filter_exc_ptr_addr = rw_base + 0x810;

        {
            let slice = synth.as_mut_slice();
            // RX stub @ 0x0100: mov rax, hle_c_specific_handler; jmp rax
            let mut s0 = vec![0x48, 0xB8];
            s0.extend_from_slice(
                &(hle_c_specific_handler as *const () as usize as u64).to_le_bytes(),
            );
            s0.extend_from_slice(&[0xFF, 0xE0]);
            slice[0x0100..0x0100 + s0.len()].copy_from_slice(&s0);

            // RX __finally @ 0x0200: records (abnormal: u8, establisher_frame: u64)
            let mut fin = vec![0x0F, 0xB6, 0xC1, 0x49, 0xB8];
            fin.extend_from_slice(&finally_flag_addr.to_le_bytes());
            fin.extend_from_slice(&[0x49, 0x89, 0x00, 0x49, 0xB8]);
            fin.extend_from_slice(&finally_frame_addr.to_le_bytes());
            fin.extend_from_slice(&[0x49, 0x89, 0x10, 0xC3]);
            slice[0x0200..0x0200 + fin.len()].copy_from_slice(&fin);

            // RX __except filter @ 0x0260: checks ExceptionPointers != null, records *exc_ptrs, returns 1
            let mut filter_code = vec![
                0x31, 0xC0, 0x48, 0x85, 0xC9, 0x74, 0x15, 0x48, 0x8B, 0x01, 0x49, 0xB8,
            ];
            filter_code.extend_from_slice(&filter_exc_ptr_addr.to_le_bytes());
            filter_code.extend_from_slice(&[0x49, 0x89, 0x00, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
            slice[0x0260..0x0260 + filter_code.len()].copy_from_slice(&filter_code);

            // RO UNWIND_INFO + SCOPE_TABLE for Frame 0 @ ro_rva (0x1000)
            let scope = CScopeTable {
                entries: vec![
                    CScopeEntry {
                        begin_address: 0x0010,
                        end_address: 0x0060,
                        handler_address: 0x0200,
                        jump_target: 0,
                    },
                    CScopeEntry {
                        begin_address: 0x0000,
                        end_address: 0x0080,
                        handler_address: 0x0260,
                        jump_target: 0x0090,
                    },
                ],
            };
            let mut uw0 = vec![
                1 | ((UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) << 3),
                8,
                2,
                0,
                8,
                UWOP_ALLOC_SMALL | (3 << 4), // 0x20 bytes
                1,
                UWOP_PUSH_NONVOL | (3 << 4), // RBX
            ];
            uw0.extend_from_slice(&0x0100u32.to_le_bytes());
            let scope_rva = ro_rva + uw0.len();
            uw0.extend_from_slice(&scope.to_bytes());
            slice[ro_rva..ro_rva + uw0.len()].copy_from_slice(&uw0);

            // RO UNWIND_INFO for Frame 1 @ ro_rva + 0x400 (0x1400)
            let uw1 = [
                1 | (UNW_FLAG_NHANDLER << 3),
                4,
                1,
                0,
                4,
                UWOP_ALLOC_SMALL | (1 << 4), // 0x10 bytes
                0,
                0,
            ];
            slice[ro_rva + 0x400..ro_rva + 0x400 + uw1.len()].copy_from_slice(&uw1);

            // Malformed SCOPE_TABLE @ ro_rva + 0x500 for negative __C_specific_handler test
            slice[ro_rva + 0x500..ro_rva + 0x504].copy_from_slice(&u32::MAX.to_le_bytes());
            let _ = scope_rva;
        }
        synth
            .protect_range(0, PAGE_SIZE, LinuxVmProt::ExecuteRead)
            .expect("RX page");
        synth
            .protect_range(ro_rva, PAGE_SIZE, LinuxVmProt::ReadOnly)
            .expect("RO page");
        synth
            .protect_range(rw_rva, PAGE_SIZE, LinuxVmProt::ReadWrite)
            .expect("RW page");

        let _pdata_guard = disp.register_image_guard(
            base,
            (PAGE_SIZE * 3) as u64,
            &[
                RuntimeFunction {
                    begin_rva: 0x0000,
                    end_rva: 0x00F0,
                    unwind_info_rva: ro_rva as u32,
                },
                RuntimeFunction {
                    begin_rva: 0x0300,
                    end_rva: 0x03F0,
                    unwind_info_rva: (ro_rva + 0x400) as u32,
                },
            ],
        );

        let rsp0 = rw_base + 0x100;
        let rsp1 = rsp0 + 0x30;
        let ctx_addr = rw_base + 0x200;
        let exc_addr = rw_base + 0x700;
        let hist_addr = rw_base + 0x880;
        let dc_addr = rw_base + 0x980;
        let frame1_rbx = 0x5566_7788_1122_3344u64;

        let fresh_mem = LinuxExecMem::new();
        assert!(fresh_mem.write_u64(rsp0 + 0x20, frame1_rbx));
        assert!(fresh_mem.write_u64(rsp0 + 0x28, base + 0x0320));
        assert!(fresh_mem.write_u64(rsp1 + 0x10, 0));

        // 4a. RtlUnwindEx unwinds Frame 0 -> Frame 1, invokes __C_specific_handler -> __finally,
        // updates CONTEXT (Rax, Rip, Rsp, Rbx), ExceptionFlags, and HistoryTable.
        let init_snap =
            CaptureContextSnapshot::from_unwind_context(crate::seh_unwind::UnwindContext {
                rip: base + 0x0020,
                rsp: rsp0,
                rbx: 0xDEAD,
                ..Default::default()
            });
        assert!(disp.rtl_capture_context(&fresh_mem, ctx_addr, &init_snap));
        let exc = Win64ExceptionRecord::new(0xC000_0005, 0, base + 0x0020, &[]);
        assert!(exc.write_to_guest(&fresh_mem, exc_addr));

        unsafe {
            f_unwind_ex(
                rsp1,
                base + 0x0380,
                exc_addr as usize as *mut u8,
                0xCAFE_1234,
                ctx_addr as usize as *mut u8,
                hist_addr as usize as *mut u8,
            );
        }

        assert_eq!(fresh_mem.read_u64(finally_flag_addr), Some(1));
        assert_eq!(fresh_mem.read_u64(finally_frame_addr), Some(rsp0));
        let (_, post_unwind_ctx) = read_captured_context_snapshot(&fresh_mem, ctx_addr).unwrap();
        assert_eq!(post_unwind_ctx.unwind.rax, 0xCAFE_1234);
        assert_eq!(post_unwind_ctx.unwind.rip, base + 0x0380);
        assert_eq!(post_unwind_ctx.unwind.rsp, rsp1);
        assert_eq!(post_unwind_ctx.unwind.rbx, frame1_rbx);
        let updated_exc = Win64ExceptionRecord::read_from_guest(&fresh_mem, exc_addr).unwrap();
        assert_eq!(
            updated_exc.exception_flags,
            EXCEPTION_UNWINDING | EXCEPTION_TARGET_UNWIND
        );
        let mut hist_raw = [0u8; WIN64_UNWIND_HISTORY_TABLE_SIZE];
        assert!(fresh_mem.read_bytes(hist_addr, &mut hist_raw));
        assert!(u32::from_le_bytes(hist_raw[0..4].try_into().unwrap()) >= 1);

        // 4b. __C_specific_handler exception pass matches executable filter -> unwinds to jump_target.
        assert!(fresh_mem.write_u64(finally_flag_addr, 0));
        assert!(fresh_mem.write_u64(finally_frame_addr, 0));
        assert!(fresh_mem.write_u64(filter_exc_ptr_addr, 0));
        assert!(disp.rtl_capture_context(&fresh_mem, ctx_addr, &init_snap));
        assert!(exc.write_to_guest(&fresh_mem, exc_addr));

        // Scope table sits immediately after handler_rva (4 + 2*2 + 4 = 12 bytes into ro_rva).
        let scope_addr = base + ro_rva as u64 + 12;
        let dc = Win64DispatcherContext {
            control_pc: base + 0x0020,
            image_base: base,
            handler_data: scope_addr,
            history_table: hist_addr,
            scope_index: 0,
            ..Default::default()
        };
        assert!(fresh_mem.write_bytes(dc_addr, &dc.to_bytes()));

        let disp_out = unsafe {
            f_c_handler(
                exc_addr as usize as *mut u8,
                rsp0,
                ctx_addr as usize as *mut u8,
                dc_addr as usize as *mut u8,
            )
        };
        assert_eq!(disp_out, 0); // ExceptionContinueExecution
        assert_eq!(fresh_mem.read_u64(filter_exc_ptr_addr), Some(exc_addr));
        assert_eq!(fresh_mem.read_u64(finally_flag_addr), Some(1));
        assert_eq!(fresh_mem.read_u64(finally_frame_addr), Some(rsp0));

        let mut dc_after_raw = [0u8; WIN64_DISPATCHER_CONTEXT_SIZE];
        assert!(fresh_mem.read_bytes(dc_addr, &mut dc_after_raw));
        let dc_after = Win64DispatcherContext::from_bytes(&dc_after_raw);
        assert_eq!(dc_after.scope_index, 2);

        let (_, post_except_ctx) = read_captured_context_snapshot(&fresh_mem, ctx_addr).unwrap();
        assert_eq!(post_except_ctx.unwind.rip, base + 0x0090);
        assert_eq!(post_except_ctx.unwind.rax, 0xC000_0005);

        // 4c. __C_specific_handler malformed SCOPE_TABLE returns ExceptionContinueSearch (1).
        let bad_dc = Win64DispatcherContext {
            control_pc: base + 0x0020,
            image_base: base,
            handler_data: base + ro_rva as u64 + 0x500,
            ..Default::default()
        };
        assert!(fresh_mem.write_bytes(dc_addr, &bad_dc.to_bytes()));
        let bad_out = unsafe {
            f_c_handler(
                exc_addr as usize as *mut u8,
                rsp0,
                ctx_addr as usize as *mut u8,
                dc_addr as usize as *mut u8,
            )
        };
        assert_eq!(bad_out, 1);

        // 4d. RtlUnwind handles a valid ExceptionRecord without crashing.
        assert!(exc.write_to_guest(&fresh_mem, exc_addr));
        unsafe {
            f_unwind(0, 0, exc_addr as usize as *mut u8, 0x77);
        }
    }

    #[test]
    fn move_and_replace_host_file_semantics_and_guards() {
        let dir = std::env::temp_dir().join(format!(
            "al_entry97_move_replace_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");

        let src = dir.join("src.tmp");
        let dst = dir.join("dst.cfg");
        let bak = dir.join("dst.bak");
        fs::write(&src, b"v1").expect("write src");

        assert_eq!(
            move_host_path(Path::new(INVALID_GUEST_HOST_PATH), Some(&dst), 0),
            Err(ERROR_ACCESS_DENIED)
        );
        assert_eq!(
            move_host_path(&src, Some(Path::new(INVALID_GUEST_HOST_PATH)), 0),
            Err(ERROR_ACCESS_DENIED)
        );

        move_host_path(&src, Some(&dst), 0).expect("move into new dst");
        assert!(!src.exists());
        assert_eq!(fs::read(&dst).expect("read dst"), b"v1");

        fs::write(&src, b"v2").expect("write src v2");
        assert_eq!(
            move_host_path(&src, Some(&dst), 0),
            Err(ERROR_ALREADY_EXISTS)
        );
        move_host_path(&src, Some(&dst), MOVEFILE_REPLACE_EXISTING_FLAG)
            .expect("replace existing dst");
        assert_eq!(fs::read(&dst).expect("read dst v2"), b"v2");

        fs::write(&src, b"v3").expect("write src v3");
        replace_host_file(&dst, &src, Some(&bak), 0).expect("replace with backup");
        assert!(!src.exists());
        assert_eq!(fs::read(&dst).expect("read dst v3"), b"v3");
        assert_eq!(fs::read(&bak).expect("read backup v2"), b"v2");

        assert_eq!(
            replace_host_file(&dir.join("missing.cfg"), &dst, None, 0),
            Err(ERROR_FILE_NOT_FOUND)
        );
        assert_eq!(move_host_path(&dst, None, 0), Err(ERROR_INVALID_PARAMETER));
        move_host_path(&dst, None, MOVEFILE_DELAY_UNTIL_REBOOT_FLAG).expect("delay until reboot");

        let _ = fs::remove_dir_all(&dir);
    }

    #[derive(Clone, Copy)]
    enum TestExportSpec<'a> {
        Gap,
        Rva(u32),
        Forward(&'a str),
    }

    fn build_test_dll_pe64(
        dll_name: &str,
        text_code: &[u8],
        ordinal_base: u32,
        specs: &[(Option<&str>, TestExportSpec<'_>)],
        pdb_path: Option<&[u8]>,
    ) -> Vec<u8> {
        use al_loader::debug_exports::{
            CODEVIEW_RSDS_SIGNATURE, IMAGE_DEBUG_DIRECTORY_SIZE, IMAGE_DEBUG_TYPE_CODEVIEW,
            IMAGE_EXPORT_DIRECTORY_SIZE,
        };
        use al_loader::{
            IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
            IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
        };

        let align_up = |v: usize, a: usize| if v == 0 { a } else { v.div_ceil(a) * a };
        let mut rdata = Vec::new();
        let rdata_va_base = 0x2000u32;
        let rdata_file_base = 0x600u32;
        let push_str = |buf: &mut Vec<u8>, s: &str| -> u32 {
            let va = rdata_va_base + buf.len() as u32;
            buf.extend_from_slice(s.as_bytes());
            buf.push(0);
            va
        };
        let align4 = |buf: &mut Vec<u8>| {
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
        };
        let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
        };
        let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };

        let exp_dir_off = rdata.len();
        let exp_dir_va = rdata_va_base + exp_dir_off as u32;
        rdata.resize(exp_dir_off + IMAGE_EXPORT_DIRECTORY_SIZE, 0);
        let dll_name_va = push_str(&mut rdata, dll_name);
        align4(&mut rdata);

        let eat_off = rdata.len();
        let eat_va = rdata_va_base + eat_off as u32;
        rdata.resize(eat_off + specs.len() * 4, 0);

        let mut named = Vec::new();
        for (idx, &(name_opt, target)) in specs.iter().enumerate() {
            let rva = match target {
                TestExportSpec::Gap => 0,
                TestExportSpec::Rva(addr) => addr,
                TestExportSpec::Forward(fwd) => push_str(&mut rdata, fwd),
            };
            write_u32(&mut rdata, eat_off + idx * 4, rva);
            if let Some(name) = name_opt {
                let sym_va = push_str(&mut rdata, name);
                named.push((sym_va, idx as u16));
            }
        }
        align4(&mut rdata);
        let exp_dir_size = (rdata_va_base + rdata.len() as u32) - exp_dir_va;

        let enpt_off = rdata.len();
        let enpt_va = rdata_va_base + enpt_off as u32;
        rdata.resize(enpt_off + named.len() * 4, 0);
        let eot_off = rdata.len();
        let eot_va = rdata_va_base + eot_off as u32;
        rdata.resize(eot_off + named.len() * 2, 0);
        for (pos, (sym_va, eat_idx)) in named.iter().enumerate() {
            write_u32(&mut rdata, enpt_off + pos * 4, *sym_va);
            write_u16(&mut rdata, eot_off + pos * 2, *eat_idx);
        }
        align4(&mut rdata);

        write_u32(&mut rdata, exp_dir_off + 12, dll_name_va);
        write_u32(&mut rdata, exp_dir_off + 16, ordinal_base);
        write_u32(&mut rdata, exp_dir_off + 20, specs.len() as u32);
        write_u32(&mut rdata, exp_dir_off + 24, named.len() as u32);
        write_u32(&mut rdata, exp_dir_off + 28, eat_va);
        write_u32(&mut rdata, exp_dir_off + 32, enpt_va);
        write_u32(&mut rdata, exp_dir_off + 36, eot_va);

        let dbg_dd = if let Some(pdb) = pdb_path {
            let mut rsds = Vec::new();
            rsds.extend_from_slice(&CODEVIEW_RSDS_SIGNATURE);
            rsds.extend_from_slice(&[
                0x81, 0x0F, 0x95, 0x63, 0xB0, 0x9A, 0x4D, 0x40, 0x85, 0xC9, 0xB5, 0xF1, 0x7E, 0x1E,
                0xB5, 0x4E,
            ]);
            rsds.extend_from_slice(&3u32.to_le_bytes());
            rsds.extend_from_slice(pdb);
            rsds.push(0);

            let rsds_va = rdata_va_base + rdata.len() as u32;
            let rsds_file = rdata_file_base + rdata.len() as u32;
            rdata.extend_from_slice(&rsds);
            align4(&mut rdata);

            let dbg_off = rdata.len();
            let dbg_va = rdata_va_base + dbg_off as u32;
            rdata.resize(dbg_off + IMAGE_DEBUG_DIRECTORY_SIZE, 0);
            write_u32(&mut rdata, dbg_off + 12, IMAGE_DEBUG_TYPE_CODEVIEW);
            write_u32(&mut rdata, dbg_off + 16, rsds.len() as u32);
            write_u32(&mut rdata, dbg_off + 20, rsds_va);
            write_u32(&mut rdata, dbg_off + 24, rsds_file);
            Some((dbg_va, IMAGE_DEBUG_DIRECTORY_SIZE as u32))
        } else {
            None
        };

        let rdata_raw_size = align_up(rdata.len(), 0x200);
        let size_of_image = align_up(0x2000 + rdata.len().max(0x200), 0x1000);
        let mut pe = vec![0u8; 0x600 + rdata_raw_size];

        write_u16(&mut pe, 0, IMAGE_DOS_SIGNATURE);
        write_u32(&mut pe, 0x3C, 0x80);
        write_u32(&mut pe, 0x80, IMAGE_NT_SIGNATURE);
        let coff = 0x84;
        write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut pe, coff + 2, 2);
        write_u16(&mut pe, coff + 16, 240);
        write_u16(&mut pe, coff + 18, 0x2022); // IMAGE_FILE_DLL

        let opt = coff + 20;
        write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut pe, opt + 4, 0x200);
        write_u64(&mut pe, opt + 24, 0x0001_8000_0000);
        write_u32(&mut pe, opt + 32, 0x1000);
        write_u32(&mut pe, opt + 36, 0x200);
        write_u32(&mut pe, opt + 56, size_of_image as u32);
        write_u32(&mut pe, opt + 60, 0x400);
        write_u16(&mut pe, opt + 68, 3);
        write_u16(&mut pe, opt + 70, 0x0140);
        write_u32(&mut pe, opt + 108, 16);

        let dd = opt + 112;
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8, exp_dir_va);
        write_u32(
            &mut pe,
            dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8 + 4,
            exp_dir_size,
        );
        if let Some((dbg_va, dbg_sz)) = dbg_dd {
            write_u32(&mut pe, dd + 6 * 8, dbg_va);
            write_u32(&mut pe, dd + 6 * 8 + 4, dbg_sz);
        }

        let sec0 = opt + 240;
        pe[sec0..sec0 + 5].copy_from_slice(b".text");
        write_u32(&mut pe, sec0 + 8, 0x200);
        write_u32(&mut pe, sec0 + 12, 0x1000);
        write_u32(&mut pe, sec0 + 16, 0x200);
        write_u32(&mut pe, sec0 + 20, 0x400);
        write_u32(&mut pe, sec0 + 36, 0x6000_0020);
        let copy_code = text_code.len().min(0x200);
        pe[0x400..0x400 + copy_code].copy_from_slice(&text_code[..copy_code]);

        let sec1 = sec0 + 40;
        pe[sec1..sec1 + 6].copy_from_slice(b".rdata");
        write_u32(&mut pe, sec1 + 8, rdata.len().max(0x200) as u32);
        write_u32(&mut pe, sec1 + 12, rdata_va_base);
        write_u32(&mut pe, sec1 + 16, rdata_raw_size as u32);
        write_u32(&mut pe, sec1 + 20, rdata_file_base);
        write_u32(&mut pe, sec1 + 36, 0x4000_0040);
        pe[0x600..0x600 + rdata.len()].copy_from_slice(&rdata);
        pe
    }

    fn build_forwarder_probe_exe_pe64() -> Vec<u8> {
        use al_loader::{
            IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
            IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
        };

        let mut img = vec![0u8; 0xA00];
        let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
        };
        let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };

        write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
        write_u32(&mut img, 0x3C, 0x80);
        write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);
        let coff = 0x84;
        write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut img, coff + 2, 2);
        write_u16(&mut img, coff + 16, 240);
        write_u16(&mut img, coff + 18, 0x0022);

        let opt = coff + 20;
        write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut img, opt + 4, 0x200);
        write_u32(&mut img, opt + 16, 0x1000);
        write_u64(&mut img, opt + 24, 0x0001_4000_0000);
        write_u32(&mut img, opt + 32, 0x1000);
        write_u32(&mut img, opt + 36, 0x200);
        write_u32(&mut img, opt + 56, 0x3000);
        write_u32(&mut img, opt + 60, 0x400);
        write_u16(&mut img, opt + 68, 3);
        write_u16(&mut img, opt + 70, 0x0140);
        write_u32(&mut img, opt + 108, 16);

        let dd = opt + 112;
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x2000);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);

        let sec0 = opt + 240;
        img[sec0..sec0 + 5].copy_from_slice(b".text");
        write_u32(&mut img, sec0 + 8, 0x200);
        write_u32(&mut img, sec0 + 12, 0x1000);
        write_u32(&mut img, sec0 + 16, 0x200);
        write_u32(&mut img, sec0 + 20, 0x400);
        write_u32(&mut img, sec0 + 36, 0x6000_0020);

        let sec1 = sec0 + 40;
        img[sec1..sec1 + 6].copy_from_slice(b".rdata");
        write_u32(&mut img, sec1 + 8, 0x400);
        write_u32(&mut img, sec1 + 12, 0x2000);
        write_u32(&mut img, sec1 + 16, 0x400);
        write_u32(&mut img, sec1 + 20, 0x600);
        write_u32(&mut img, sec1 + 36, 0x4000_0040);

        // .rdata layout (file offset 0x600 -> RVA 0x2000)
        let rdata_off = 0x600usize;
        let rdata_va = 0x2000u32;
        let syms = [
            "LoadLibraryA",
            "GetModuleHandleA",
            "GetProcAddress",
            "GetLastError",
            "ExitProcess",
        ];
        let ilt_off = 0x40usize;
        let iat_off = 0x80usize;
        let mut cursor = 0xC0usize;
        let dll_name_rva = rdata_va + cursor as u32;
        img[rdata_off + cursor..rdata_off + cursor + 13].copy_from_slice(b"KERNEL32.dll\0");
        cursor += 14;

        write_u32(&mut img, rdata_off, rdata_va + ilt_off as u32);
        write_u32(&mut img, rdata_off + 12, dll_name_rva);
        write_u32(&mut img, rdata_off + 16, rdata_va + iat_off as u32);

        let mut iat_rvas = BTreeMap::new();
        for (idx, sym) in syms.iter().enumerate() {
            if cursor % 2 != 0 {
                cursor += 1;
            }
            let hint_name_rva = rdata_va + cursor as u32;
            write_u16(&mut img, rdata_off + cursor, 0);
            cursor += 2;
            img[rdata_off + cursor..rdata_off + cursor + sym.len()].copy_from_slice(sym.as_bytes());
            img[rdata_off + cursor + sym.len()] = 0;
            cursor += sym.len() + 1;
            write_u64(
                &mut img,
                rdata_off + ilt_off + idx * 8,
                u64::from(hint_name_rva),
            );
            write_u64(
                &mut img,
                rdata_off + iat_off + idx * 8,
                u64::from(hint_name_rva),
            );
            iat_rvas.insert(*sym, rdata_va + (iat_off + idx * 8) as u32);
        }

        let mut str_rvas = BTreeMap::new();
        for s in [
            "mod_a.dll",
            "mod_b.dll",
            "mod_c.dll",
            "LocalAdd42",
            "FwdToB",
            "SelfCycle",
            "MissingDll",
            "kernel32.dll",
            "EnterCriticalSection",
        ] {
            let va = rdata_va + cursor as u32;
            img[rdata_off + cursor..rdata_off + cursor + s.len()].copy_from_slice(s.as_bytes());
            img[rdata_off + cursor + s.len()] = 0;
            cursor += s.len() + 1;
            str_rvas.insert(s, va);
        }

        // Assemble .text at file offset 0x400, RVA 0x1000
        let text_off = 0x400usize;
        let text_va = 0x1000u32;
        let mut code = Vec::new();
        let mut fails: Vec<(usize, u32)> = Vec::new();
        let emit_rip = |buf: &mut Vec<u8>, prefix: &[u8], target_rva: u32| {
            buf.extend_from_slice(prefix);
            let next_rip = text_va + buf.len() as u32 + 4;
            let disp = (target_rva as i64 - next_rip as i64) as i32;
            buf.extend_from_slice(&disp.to_le_bytes());
        };
        let emit_jcc_fail = |buf: &mut Vec<u8>, fails: &mut Vec<(usize, u32)>, cc: u8, err: u32| {
            buf.extend_from_slice(&[0x0F, cc, 0, 0, 0, 0]);
            fails.push((buf.len() - 4, err));
        };

        // push rbp; push rbx; push r12; push r13; sub rsp, 0x28
        code.extend_from_slice(&[0x55, 0x53, 0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 0x28]);

        // LoadLibraryA("mod_a.dll") -> rbx
        emit_rip(&mut code, &[0x48, 0x8D, 0x0D], str_rvas["mod_a.dll"]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["LoadLibraryA"]);
        code.extend_from_slice(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]);
        emit_jcc_fail(&mut code, &mut fails, 0x84, 1);

        // LoadLibraryA("mod_b.dll") and LoadLibraryA("mod_c.dll")
        emit_rip(&mut code, &[0x48, 0x8D, 0x0D], str_rvas["mod_b.dll"]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["LoadLibraryA"]);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        emit_jcc_fail(&mut code, &mut fails, 0x84, 2);

        emit_rip(&mut code, &[0x48, 0x8D, 0x0D], str_rvas["mod_c.dll"]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["LoadLibraryA"]);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        emit_jcc_fail(&mut code, &mut fails, 0x84, 3);

        // GetProcAddress(mod_a, "LocalAdd42")(8) -> r12d = 50
        code.extend_from_slice(&[0x48, 0x89, 0xD9]);
        emit_rip(&mut code, &[0x48, 0x8D, 0x15], str_rvas["LocalAdd42"]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetProcAddress"]);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        emit_jcc_fail(&mut code, &mut fails, 0x84, 4);
        code.extend_from_slice(&[0xB9, 8, 0, 0, 0, 0xFF, 0xD0, 0x41, 0x89, 0xC4]);

        // GetProcAddress(mod_a, "FwdToB")(7) -> r13d = 21
        code.extend_from_slice(&[0x48, 0x89, 0xD9]);
        emit_rip(&mut code, &[0x48, 0x8D, 0x15], str_rvas["FwdToB"]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetProcAddress"]);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        emit_jcc_fail(&mut code, &mut fails, 0x84, 5);
        code.extend_from_slice(&[0xB9, 7, 0, 0, 0, 0xFF, 0xD0, 0x41, 0x89, 0xC5]);

        // GetProcAddress(mod_a, "SelfCycle") -> NULL + GetLastError() == 127
        code.extend_from_slice(&[0x48, 0x89, 0xD9]);
        emit_rip(&mut code, &[0x48, 0x8D, 0x15], str_rvas["SelfCycle"]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetProcAddress"]);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        emit_jcc_fail(&mut code, &mut fails, 0x85, 6);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetLastError"]);
        code.extend_from_slice(&[0x3D, 127, 0, 0, 0]);
        emit_jcc_fail(&mut code, &mut fails, 0x85, 7);

        // GetProcAddress(mod_a, "MissingDll") -> NULL + GetLastError() == 127
        code.extend_from_slice(&[0x48, 0x89, 0xD9]);
        emit_rip(&mut code, &[0x48, 0x8D, 0x15], str_rvas["MissingDll"]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetProcAddress"]);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        emit_jcc_fail(&mut code, &mut fails, 0x85, 8);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetLastError"]);
        code.extend_from_slice(&[0x3D, 127, 0, 0, 0]);
        emit_jcc_fail(&mut code, &mut fails, 0x85, 9);

        // GetModuleHandleA("kernel32.dll") -> GetProcAddress(..., "EnterCriticalSection") != NULL
        emit_rip(&mut code, &[0x48, 0x8D, 0x0D], str_rvas["kernel32.dll"]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetModuleHandleA"]);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        emit_jcc_fail(&mut code, &mut fails, 0x84, 10);
        code.extend_from_slice(&[0x48, 0x89, 0xC1]);
        emit_rip(
            &mut code,
            &[0x48, 0x8D, 0x15],
            str_rvas["EnterCriticalSection"],
        );
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["GetProcAddress"]);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        emit_jcc_fail(&mut code, &mut fails, 0x84, 11);

        // ExitProcess(r12d + r13d) == 71
        code.extend_from_slice(&[0x44, 0x89, 0xE0, 0x44, 0x01, 0xE8, 0x89, 0xC1]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["ExitProcess"]);

        for (imm_off, err_code) in fails {
            let target_rva = text_va + code.len() as u32;
            let next_rip = text_va + (imm_off as u32) + 4;
            let disp = (target_rva as i64 - next_rip as i64) as i32;
            code[imm_off..imm_off + 4].copy_from_slice(&disp.to_le_bytes());
            code.push(0xB9);
            code.extend_from_slice(&err_code.to_le_bytes());
            emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["ExitProcess"]);
        }

        assert!(code.len() <= 0x200);
        img[text_off..text_off + code.len()].copy_from_slice(&code);
        img
    }

    fn write_three_test_dlls(dir: &Path) {
        // mod_a.dll: LocalAdd42 (x + 42), forwarders to mod_b, HLE, missing, and cycles + RSDS debug dir.
        let code_a = [0x8D, 0x41, 0x2A, 0xC3]; // lea eax, [rcx + 42]; ret
        let pe_a = build_test_dll_pe64(
            "mod_a.dll",
            &code_a,
            1,
            &[
                (Some("LocalAdd42"), TestExportSpec::Rva(0x1000)),
                (Some("FwdToB"), TestExportSpec::Forward("mod_b.MiddleToC")),
                (
                    Some("FwdToK32Crit"),
                    TestExportSpec::Forward("KERNEL32.EnterCriticalSection"),
                ),
                (
                    Some("FwdToOsExt"),
                    TestExportSpec::Forward("SHELL32.SHGetKnownFolderPath"),
                ),
                (Some("FwdToWs2Ord"), TestExportSpec::Forward("WS2_32.#115")),
                (
                    Some("FwdToApiSet"),
                    TestExportSpec::Forward("api-ms-win-core-heap-l1-1-0.HeapAlloc"),
                ),
                (
                    Some("MissingDll"),
                    TestExportSpec::Forward("missing_mod.NoFn"),
                ),
                (
                    Some("MissingSym"),
                    TestExportSpec::Forward("mod_b.NoSuchExport"),
                ),
                (
                    Some("SelfCycle"),
                    TestExportSpec::Forward("mod_a.SelfCycle"),
                ),
                (
                    Some("TwoHopCycle"),
                    TestExportSpec::Forward("mod_b.BackToA"),
                ),
            ],
            Some(br"D:\private_build\secret_user\mod_a_symbols.pdb"),
        );
        // mod_b.dll: forwards MiddleToC -> mod_c.#22, BackToA -> mod_a.TwoHopCycle
        let pe_b = build_test_dll_pe64(
            "mod_b.dll",
            &[0xC3],
            10,
            &[
                (Some("MiddleToC"), TestExportSpec::Forward("mod_c.#22")),
                (
                    Some("BackToA"),
                    TestExportSpec::Forward("mod_a.TwoHopCycle"),
                ),
            ],
            None,
        );
        // mod_c.dll: ordinal_base = 20, slot 2 (#22) = LeafMul3 (x * 3)
        let code_c = [0x8D, 0x04, 0x49, 0xC3]; // lea eax, [rcx + rcx*2]; ret
        let pe_c = build_test_dll_pe64(
            "mod_c.dll",
            &code_c,
            20,
            &[
                (None, TestExportSpec::Gap),
                (None, TestExportSpec::Gap),
                (Some("LeafMul3"), TestExportSpec::Rva(0x1000)),
            ],
            None,
        );
        fs::write(dir.join("mod_a.dll"), pe_a).expect("write mod_a.dll");
        fs::write(dir.join("mod_b.dll"), pe_b).expect("write mod_b.dll");
        fs::write(dir.join("mod_c.dll"), pe_c).expect("write mod_c.dll");
    }

    #[test]
    fn forwarder_load_library_get_proc_address_and_debug_id() {
        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        struct ActiveEnvGuard;
        impl Drop for ActiveEnvGuard {
            fn drop(&mut self) {
                *ACTIVE_ENV
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            }
        }

        let dir = std::env::temp_dir().join(format!("al_entry106_fwd_unit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        write_three_test_dlls(&dir);

        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "entry106-forwarder-unit",
            "AnotherLayer",
            build_info().crate_version,
            detect_host_cpu_features(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
        let async_io = Arc::new(AsyncIoManager::new(
            Arc::clone(&next_handle),
            Arc::clone(&threading),
        ));
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
        vfs.mount_root("T:\\", &dir).expect("mount T:\\");
        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let d3d12_com = D3D12ComBridge::new(
            caps,
            budget,
            None,
            Some(Arc::clone(&threading)),
            recorder.clone(),
        )
        .expect("d3d12 bridge");
        let dstorage_com = DStorageComBridge::new(
            Arc::clone(&vfs),
            Some(Arc::clone(&threading)),
            Some(Arc::clone(&d3d12_com)),
            recorder.clone(),
        );
        let input_runtime = Arc::new(InputRuntime::new());
        let audio_input_com =
            AudioInputComBridge::new(recorder.clone(), Arc::clone(&input_runtime));
        let peb = GuestPeb::new(
            0x1_4000_0000,
            r"T:\host_probe.exe",
            "host_probe.exe",
            PROCESS_HEAP_HANDLE,
        );
        let cmdline_a = Pin::new(b"host_probe.exe\0".to_vec().into_boxed_slice());
        let cmdline_w = Pin::new(to_wide_z("host_probe.exe").into_boxed_slice());
        let exe_c = Pin::new(b"host_probe.exe\0".to_vec().into_boxed_slice());
        let exe_w = Pin::new(to_wide_z("host_probe.exe").into_boxed_slice());
        let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
        let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
        let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
        let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
        let crt_data = build_crt_data(&CrtDataInit {
            cmdline_a: &cmdline_a,
            cmdline_w: &cmdline_w,
            exe_cstr: &exe_c,
            exe_wstr: &exe_w,
            argc: 1,
            argv_ptrs: &argv_ptrs,
            argv_w_ptrs: &argv_w_ptrs,
            env_ptrs_a: &env_ptrs_a,
            env_ptrs_w: &env_ptrs_w,
        });
        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();

        let env = Arc::new(LinuxExecEnv {
            recorder,
            live_gpu: false,
            guest_base: 0x1_4000_0000,
            guest_size: 0x4000,
            guest_entry_va: 0x1_4000_1000,
            guest_sections: Vec::new(),
            guest_exe_path: dir.join("host_probe.exe").to_string_lossy().into_owned(),
            peb,
            tls_template: None,
            tls_callback_vas: Vec::new(),
            cmdline_a,
            cmdline_w,
            _exe_w: exe_w,
            argv_cstrs: vec![exe_c],
            _argv_wstrs: Vec::new(),
            argv_ptrs: Mutex::new(argv_ptrs),
            argv_w_ptrs: Mutex::new(argv_w_ptrs),
            _env_cstrs: Vec::new(),
            _env_wstrs: Vec::new(),
            _env_ptrs_a: env_ptrs_a,
            _env_ptrs_w: env_ptrs_w,
            env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
            env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
            crt_data,
            next_handle,
            sys_services: Arc::new(SysServicesRuntime::new(
                Arc::new(AtomicU64::new(0x8000_0000)),
                Arc::clone(&threading),
            )),
            threading,
            async_io,
            vfs,
            sandbox_c_root: None,
            guest_cwd: Mutex::new("T:\\".to_owned()),
            windows: Arc::new(WindowRuntime::new()),
            winsock: Arc::new(WinsockSandbox::new()),
            d3d12_com,
            dstorage_com,
            audio_input_com,
            input_runtime,
            vmem_regions: Mutex::new(BTreeMap::new()),
            file_mappings: Mutex::new(BTreeMap::new()),
            mapped_views: Mutex::new(BTreeMap::new()),
            crt_fds: Mutex::new(BTreeMap::new()),
            crt_streams: Mutex::new(BTreeMap::new()),
            next_crt_fd: AtomicI32::new(3),
            next_luid_seq: AtomicU64::new(1),
            heap_allocs: (0..HEAP_ALLOC_SHARDS)
                .map(|_| Mutex::new(BTreeMap::new()))
                .collect(),
            custom_heaps: Mutex::new(BTreeSet::new()),
            files: Mutex::new(BTreeMap::new()),
            named_pipes: Mutex::new(BTreeMap::new()),
            named_pipe_names: Mutex::new(BTreeMap::new()),
            iocp_file_keys: Mutex::new(BTreeMap::new()),
            toolhelp_snapshots: Mutex::new(BTreeMap::new()),
            stack_guarantee: AtomicU32::new(0x2000),
            find_handles: Mutex::new(BTreeMap::new()),
            crit_secs: Mutex::new(BTreeMap::new()),
            window_classes: Mutex::new(BTreeMap::new()),
            atom_to_wndproc: Mutex::new(BTreeMap::new()),
            hwnd_procs: Mutex::new(BTreeMap::new()),
            window_long_ptrs: Mutex::new(BTreeMap::new()),
            dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
            getenv_cache: Mutex::new(BTreeMap::new()),
            tracked_hwnds: Mutex::new(Vec::new()),
            next_class_atom: AtomicU32::new(0xC001),
            suspended_threads: Mutex::new(BTreeMap::new()),
            thread_os_tids: Mutex::new(BTreeMap::new()),
            fiber_contexts: Mutex::new(BTreeMap::new()),
            named_semaphores: Mutex::new(BTreeMap::new()),
            next_tp_work: AtomicU64::new(0xC900_0001),
            tp_works: Mutex::new(BTreeMap::new()),
            terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
            active_workers: (Mutex::new(0), Condvar::new()),
            seh_dispatch: Arc::new(SehDispatcher::new()),
            hle_thunks: Mutex::new(BTreeMap::new()),
            synthetic_hmods: Mutex::new(synthetic_hmods),
            hmod_to_canonical: Mutex::new(hmod_to_canonical),
            loaded_guest_modules: Mutex::new(BTreeMap::new()),
            loading_guest_dlls: Mutex::new(BTreeSet::new()),
            guest_veh_handles: Mutex::new(Vec::new()),
            guest_onexit_callbacks: Mutex::new(Vec::new()),
            thread_local_atexit_cb: Mutex::new(0),
            guest_signal_handlers: Mutex::new(BTreeMap::new()),
            counters: Mutex::new(Vec::new()),
            rand_seed: AtomicU32::new(1),
            dynamic_load_library_calls: AtomicU64::new(0),
            dynamic_get_proc_address_calls: AtomicU64::new(0),
            guest_exited: AtomicBool::new(false),
            guest_exit_code: AtomicU32::new(0),
            exit_via: Mutex::new("EntryReturn".to_owned()),
        });

        let mut arena =
            ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
        {
            let mut thunks = env
                .hle_thunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
                if let Some(target) = hle_target_addr_for(&env, dll, sym) {
                    let ctr =
                        env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                    let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
                    thunks.insert((dll.to_owned(), sym.to_owned()), addr);
                }
            }
        }
        arena.finalize_rx().expect("finalize RX");

        *ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
        let _active_guard = ActiveEnvGuard;

        unsafe {
            let h_a = hle_load_library_a(c"mod_a.dll".as_ptr().cast());
            assert!(!h_a.is_null());
            assert_eq!(get_last_error(), 0);
            assert_eq!(hle_get_module_handle_a(c"mod_a.dll".as_ptr().cast()), h_a);

            let mod_b_w = to_wide_z("mod_b.dll");
            let h_b = hle_load_library_w(mod_b_w.as_ptr());
            assert!(!h_b.is_null());

            let h_c = hle_load_library_ex_a(c"mod_c.dll".as_ptr().cast(), ptr::null_mut(), 0);
            assert!(!h_c.is_null());

            let mut fname_buf = [0u8; 64];
            let fn_len = hle_get_module_file_name_a(h_a, fname_buf.as_mut_ptr(), 64);
            assert!(fn_len > 0);
            assert_eq!(
                read_cstr(fname_buf.as_ptr()).as_deref(),
                Some("T:\\mod_a.dll")
            );

            // Stripped PDB basename only (never full directory path)
            let dbg = get_module_debug_id(&env, h_a).expect("mod_a debug id");
            assert_eq!(dbg.pdb_basename, "mod_a_symbols.pdb");
            assert!(!dbg.pdb_basename.contains("secret_user"));

            // Local export invocation
            let p_local = hle_get_proc_address(h_a, c"LocalAdd42".as_ptr().cast());
            assert!(!p_local.is_null());
            let f_local: unsafe extern "win64" fn(u32) -> u32 = std::mem::transmute(p_local);
            assert_eq!(f_local(8), 50);

            // Multi-hop + ordinal forwarder (mod_a -> mod_b.MiddleToC -> mod_c.#22)
            let p_fwd = hle_get_proc_address(h_a, c"FwdToB".as_ptr().cast());
            assert!(!p_fwd.is_null());
            let f_fwd: unsafe extern "win64" fn(u32) -> u32 = std::mem::transmute(p_fwd);
            assert_eq!(f_fwd(7), 21);

            // Direct ordinal lookup on mod_c (#22)
            assert_eq!(hle_get_proc_address(h_c, 22usize as *const u8), p_fwd);

            // Guest -> KERNEL32.EnterCriticalSection -> NTDLL.RtlEnterCriticalSection
            let p_k32_crit = hle_get_proc_address(h_a, c"FwdToK32Crit".as_ptr().cast());
            assert_eq!(
                p_k32_crit as usize,
                hle_enter_crit_sec as *const () as usize
            );

            let h_k32 = hle_get_module_handle_a(c"kernel32.dll".as_ptr().cast());
            assert!(!h_k32.is_null());
            assert_eq!(
                hle_get_proc_address(h_k32, c"EnterCriticalSection".as_ptr().cast()) as usize,
                hle_enter_crit_sec as *const () as usize
            );

            // Guest -> win64_os_ext (SHELL32.SHGetKnownFolderPath)
            let p_os_ext = hle_get_proc_address(h_a, c"FwdToOsExt".as_ptr().cast());
            assert_eq!(
                p_os_ext as usize,
                al_hle::win64_os_ext::lookup_win64_os_export("shell32.dll", "SHGetKnownFolderPath")
                    .unwrap() as usize
            );

            // Guest -> HLE ordinal forwarder (WS2_32.#115) & API-Set (HeapAlloc)
            assert!(!hle_get_proc_address(h_a, c"FwdToWs2Ord".as_ptr().cast()).is_null());
            assert!(!hle_get_proc_address(h_a, c"FwdToApiSet".as_ptr().cast()).is_null());

            // Missing target DLL, missing target symbol, and cycles -> NULL + ERROR_PROC_NOT_FOUND
            for bad_sym in [c"MissingDll", c"MissingSym", c"SelfCycle", c"TwoHopCycle"] {
                set_last_error(0);
                assert!(
                    hle_get_proc_address(h_a, bad_sym.as_ptr().cast()).is_null(),
                    "expected NULL for {:?}",
                    bad_sym
                );
                assert_eq!(get_last_error(), ERROR_PROC_NOT_FOUND);
            }

            assert_eq!(hle_free_library(h_a), 1);
            assert!(hle_get_module_handle_a(c"mod_a.dll".as_ptr().cast()).is_null());
            assert_eq!(hle_free_library(h_b), 1);
            assert_eq!(hle_free_library(h_c), 1);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn forwarder_end_to_end_guest_pe64_native_execution_with_dlls() {
        let dir = std::env::temp_dir().join(format!("al_entry106_fwd_e2e_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp e2e dir");
        write_three_test_dlls(&dir);

        let exe_bytes = build_forwarder_probe_exe_pe64();
        let exe_path = dir.join("fwd_probe.exe");
        let exe_path_str = exe_path.to_string_lossy().into_owned();
        let cfg = ExternalExecConfig {
            live_gpu: false,
            host_dx_passthrough: false,
            ..ExternalExecConfig::default()
        };

        let rep =
            crate::execute_external_pe64_bytes(&exe_bytes, "fwd_probe.exe", &exe_path_str, &cfg)
                .expect("Linux PE64 E2E dynamic DLL forwarder execution succeeds");
        assert!(rep.native_executed);
        assert_eq!(rep.guest_exit_code, 71);
        assert_eq!(rep.exit_intercepted_via, "ExitProcess");
        assert_eq!(rep.wx_violations, 0);
        assert!(rep.dynamic_load_library_calls >= 3);
        assert!(rep.dynamic_get_proc_address_calls >= 5);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pre_emit_hle_catalog_has_no_duplicates_and_wires_os_ext_groups() {
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }

        let xinput_syms = [
            "XInputGetState",
            "XInputSetState",
            "XInputGetCapabilities",
            "XInputEnable",
            "XInputGetBatteryInformation",
            "XInputGetKeystroke",
            "XInputGetAudioDeviceIds",
        ];
        for dll in ["xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"] {
            for sym in xinput_syms {
                assert!(
                    seen.contains(&(dll, sym)),
                    "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
                );
                assert_ne!(
                    hle_target_addr_for_symbol(dll, sym).unwrap_or(0),
                    0,
                    "expected non-null target for {dll}!{sym}"
                );
            }
        }

        let d3dc_syms = [
            "D3DCompile",
            "D3DCompile2",
            "D3DCompileFromFile",
            "D3DCreateBlob",
            "D3DGetBlobPart",
            "D3DGetInputSignatureBlob",
            "D3DGetOutputSignatureBlob",
            "D3DGetInputAndOutputSignatureBlob",
            "D3DStripShader",
            "D3DReflect",
        ];
        for dll in [
            "d3dcompiler_47.dll",
            "d3dcompiler_46.dll",
            "d3dcompiler_43.dll",
        ] {
            for sym in d3dc_syms {
                assert!(
                    seen.contains(&(dll, sym)),
                    "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
                );
                assert_ne!(
                    hle_target_addr_for_symbol(dll, sym).unwrap_or(0),
                    0,
                    "expected non-null target for {dll}!{sym}"
                );
            }
        }

        for sym in [
            "GetFileVersionInfoSizeW",
            "GetFileVersionInfoW",
            "GetFileVersionInfoSizeExW",
            "GetFileVersionInfoExW",
            "VerQueryValueW",
        ] {
            assert!(
                seen.contains(&("version.dll", sym)),
                "missing (version.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert_ne!(
                hle_target_addr_for_symbol("version.dll", sym).unwrap_or(0),
                0,
                "expected non-null target for version.dll!{sym}"
            );
        }

        for sym in [
            "BCryptGenRandom",
            "BCryptOpenAlgorithmProvider",
            "BCryptCloseAlgorithmProvider",
            "BCryptGetProperty",
            "BCryptSetProperty",
            "BCryptCreateHash",
            "BCryptHashData",
            "BCryptFinishHash",
            "BCryptDestroyHash",
            "BCryptGenerateSymmetricKey",
            "BCryptDestroyKey",
            "BCryptEncrypt",
            "BCryptDecrypt",
            "BCryptDeriveKeyPBKDF2",
        ] {
            assert!(
                seen.contains(&("bcrypt.dll", sym)),
                "missing (bcrypt.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert_ne!(
                hle_target_addr_for_symbol("bcrypt.dll", sym).unwrap_or(0),
                0,
                "expected non-null target for bcrypt.dll!{sym}"
            );
        }

        for sym in [
            "FindResourceA",
            "FindResourceW",
            "FindResourceExA",
            "FindResourceExW",
            "LoadResource",
            "SizeofResource",
            "LockResource",
            "FreeResource",
            "EnumResourceNamesW",
        ] {
            for dll in ["kernel32.dll", "kernelbase.dll"] {
                assert!(
                    seen.contains(&(dll, sym)),
                    "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
                );
                assert_ne!(
                    hle_target_addr_for_symbol(dll, sym).unwrap_or(0),
                    0,
                    "expected non-null target for {dll}!{sym}"
                );
            }
        }

        let (syn_hmods, _) = build_default_synthetic_hmods();
        for dll in [
            "xinput1_4.dll",
            "xinput1_3.dll",
            "xinput9_1_0.dll",
            "d3dcompiler_47.dll",
            "d3dcompiler_46.dll",
            "d3dcompiler_43.dll",
            "d3dcompiler.dll",
            "version.dll",
            "bcrypt.dll",
        ] {
            assert!(
                syn_hmods.contains_key(dll),
                "missing {dll} in build_default_synthetic_hmods()"
            );
        }
    }

    pub(super) fn xinput_catalog_fixture(
        bridge: impl FnOnce(FlightRecorder, Arc<InputRuntime>) -> Arc<AudioInputComBridge>,
    ) -> (Arc<LinuxExecEnv>, ExecutableThunkArena) {
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "entry109-linux64-catalog-unit",
            "AnotherLayer",
            build_info().crate_version,
            detect_host_cpu_features(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
        let async_io = Arc::new(AsyncIoManager::new(
            Arc::clone(&next_handle),
            Arc::clone(&threading),
        ));
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let d3d12_com = D3D12ComBridge::new(
            caps,
            budget,
            None,
            Some(Arc::clone(&threading)),
            recorder.clone(),
        )
        .expect("d3d12 bridge");
        let dstorage_com = DStorageComBridge::new(
            Arc::clone(&vfs),
            Some(Arc::clone(&threading)),
            Some(Arc::clone(&d3d12_com)),
            recorder.clone(),
        );
        let input_runtime = Arc::new(InputRuntime::new());
        assert!(input_runtime.set_connected(0, false));
        let audio_input_com = bridge(recorder.clone(), Arc::clone(&input_runtime));
        let peb = GuestPeb::new(
            0x1_4000_0000,
            r"T:\catalog_probe.exe",
            "catalog_probe.exe",
            PROCESS_HEAP_HANDLE,
        );
        let cmdline_a = Pin::new(b"catalog_probe.exe\0".to_vec().into_boxed_slice());
        let cmdline_w = Pin::new(to_wide_z("catalog_probe.exe").into_boxed_slice());
        let exe_c = Pin::new(b"catalog_probe.exe\0".to_vec().into_boxed_slice());
        let exe_w = Pin::new(to_wide_z("catalog_probe.exe").into_boxed_slice());
        let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
        let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
        let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
        let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
        let crt_data = build_crt_data(&CrtDataInit {
            cmdline_a: &cmdline_a,
            cmdline_w: &cmdline_w,
            exe_cstr: &exe_c,
            exe_wstr: &exe_w,
            argc: 1,
            argv_ptrs: &argv_ptrs,
            argv_w_ptrs: &argv_w_ptrs,
            env_ptrs_a: &env_ptrs_a,
            env_ptrs_w: &env_ptrs_w,
        });
        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();

        let env = Arc::new(LinuxExecEnv {
            recorder,
            live_gpu: false,
            guest_base: 0x1_4000_0000,
            guest_size: 0x4000,
            guest_entry_va: 0x1_4000_1000,
            guest_sections: Vec::new(),
            guest_exe_path: r"T:\catalog_probe.exe".to_owned(),
            peb,
            tls_template: None,
            tls_callback_vas: Vec::new(),
            cmdline_a,
            cmdline_w,
            _exe_w: exe_w,
            argv_cstrs: vec![exe_c],
            _argv_wstrs: Vec::new(),
            argv_ptrs: Mutex::new(argv_ptrs),
            argv_w_ptrs: Mutex::new(argv_w_ptrs),
            _env_cstrs: Vec::new(),
            _env_wstrs: Vec::new(),
            _env_ptrs_a: env_ptrs_a,
            _env_ptrs_w: env_ptrs_w,
            env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
            env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
            crt_data,
            next_handle,
            sys_services: Arc::new(SysServicesRuntime::new(
                Arc::new(AtomicU64::new(0x8000_0000)),
                Arc::clone(&threading),
            )),
            threading,
            async_io,
            vfs,
            sandbox_c_root: None,
            guest_cwd: Mutex::new("T:\\".to_owned()),
            windows: Arc::new(WindowRuntime::new()),
            winsock: Arc::new(WinsockSandbox::new()),
            d3d12_com,
            dstorage_com,
            audio_input_com,
            input_runtime,
            vmem_regions: Mutex::new(BTreeMap::new()),
            file_mappings: Mutex::new(BTreeMap::new()),
            mapped_views: Mutex::new(BTreeMap::new()),
            crt_fds: Mutex::new(BTreeMap::new()),
            crt_streams: Mutex::new(BTreeMap::new()),
            next_crt_fd: AtomicI32::new(3),
            next_luid_seq: AtomicU64::new(1),
            heap_allocs: (0..HEAP_ALLOC_SHARDS)
                .map(|_| Mutex::new(BTreeMap::new()))
                .collect(),
            custom_heaps: Mutex::new(BTreeSet::new()),
            files: Mutex::new(BTreeMap::new()),
            named_pipes: Mutex::new(BTreeMap::new()),
            named_pipe_names: Mutex::new(BTreeMap::new()),
            iocp_file_keys: Mutex::new(BTreeMap::new()),
            toolhelp_snapshots: Mutex::new(BTreeMap::new()),
            stack_guarantee: AtomicU32::new(0x2000),
            find_handles: Mutex::new(BTreeMap::new()),
            crit_secs: Mutex::new(BTreeMap::new()),
            window_classes: Mutex::new(BTreeMap::new()),
            atom_to_wndproc: Mutex::new(BTreeMap::new()),
            hwnd_procs: Mutex::new(BTreeMap::new()),
            window_long_ptrs: Mutex::new(BTreeMap::new()),
            dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
            getenv_cache: Mutex::new(BTreeMap::new()),
            tracked_hwnds: Mutex::new(Vec::new()),
            next_class_atom: AtomicU32::new(0xC001),
            suspended_threads: Mutex::new(BTreeMap::new()),
            thread_os_tids: Mutex::new(BTreeMap::new()),
            fiber_contexts: Mutex::new(BTreeMap::new()),
            named_semaphores: Mutex::new(BTreeMap::new()),
            next_tp_work: AtomicU64::new(0xC900_0001),
            tp_works: Mutex::new(BTreeMap::new()),
            terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
            active_workers: (Mutex::new(0), Condvar::new()),
            seh_dispatch: Arc::new(SehDispatcher::new()),
            hle_thunks: Mutex::new(BTreeMap::new()),
            synthetic_hmods: Mutex::new(synthetic_hmods),
            hmod_to_canonical: Mutex::new(hmod_to_canonical),
            loaded_guest_modules: Mutex::new(BTreeMap::new()),
            loading_guest_dlls: Mutex::new(BTreeSet::new()),
            guest_veh_handles: Mutex::new(Vec::new()),
            guest_onexit_callbacks: Mutex::new(Vec::new()),
            thread_local_atexit_cb: Mutex::new(0),
            guest_signal_handlers: Mutex::new(BTreeMap::new()),
            counters: Mutex::new(Vec::new()),
            rand_seed: AtomicU32::new(1),
            dynamic_load_library_calls: AtomicU64::new(0),
            dynamic_get_proc_address_calls: AtomicU64::new(0),
            guest_exited: AtomicBool::new(false),
            guest_exit_code: AtomicU32::new(0),
            exit_via: Mutex::new("EntryReturn".to_owned()),
        });

        let mut arena =
            ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
        {
            let mut thunks = env
                .hle_thunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
                let target = hle_target_addr_for(&env, dll, sym)
                    .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
                let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
                thunks.insert((dll.to_owned(), sym.to_owned()), addr);
            }
        }
        arena.finalize_rx().expect("finalize RX");

        (env, arena)
    }

    #[test]
    fn linux64_catalog_resolves_and_invokes_xinput_d3dcompiler_version_and_bcrypt_thunks() {
        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        struct ActiveEnvGuard;
        impl Drop for ActiveEnvGuard {
            fn drop(&mut self) {
                al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
                *ACTIVE_ENV
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            }
        }

        let (env, _arena) = xinput_catalog_fixture(|recorder, input| {
            AudioInputComBridge::with_hardware_polling(recorder, input, false)
        });

        let os_ext = al_hle::win64_os_ext::default_os_ext();
        os_ext.attach_vfs(Arc::clone(&env.vfs));
        os_ext.attach_recorder(Arc::new(env.recorder.clone()));
        os_ext.attach_threading(Arc::clone(&env.threading));
        os_ext.attach_windows(Arc::clone(&env.windows));
        os_ext
            .xinput_ext
            .attach_linux_guest(Arc::clone(&env.audio_input_com), env.recorder.clone());
        let _guest_thread = GuestThreadGuard::enter(&env.input_runtime, true);
        os_ext.attach_last_error_setter(Some(set_last_error));

        *ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
        let _active_guard = ActiveEnvGuard;

        let hle_lookup = LinuxHleLookup { env: &env };
        let guests = env.snapshot_guest_export_records();
        for (dll, sym) in [
            ("xinput1_4.dll", "XInputGetState"),
            ("xinput1_3.dll", "XInputEnable"),
            ("xinput9_1_0.dll", "XInputGetState"),
            ("d3dcompiler_47.dll", "D3DReflect"),
            ("d3dcompiler_46.dll", "D3DStripShader"),
            ("d3dcompiler_43.dll", "D3DCreateBlob"),
            ("version.dll", "GetFileVersionInfoSizeW"),
            ("version.dll", "GetFileVersionInfoW"),
            ("version.dll", "VerQueryValueW"),
            ("bcrypt.dll", "BCryptOpenAlgorithmProvider"),
            ("bcrypt.dll", "BCryptHashData"),
            ("bcrypt.dll", "BCryptCloseAlgorithmProvider"),
        ] {
            let resolved = resolve_runtime_export(
                ExportLookupStart::SyntheticHle(dll),
                &ForwardedSymbol::Name(sym.to_owned()),
                &guests,
                synthetic_hle_forwarders(),
                &hle_lookup,
            )
            .unwrap_or_else(|e| panic!("resolve_runtime_export({dll}!{sym}) failed: {e:?}"));
            assert_eq!(resolved.hops(), 0);
            assert_ne!(resolved.address(), 0);
            assert_eq!(
                Some(resolved.address()),
                env.hle_thunk_exact_for(dll, sym),
                "{dll}!{sym} should resolve to pre-emitted RX thunk"
            );
        }

        unsafe {
            let h_xinput = hle_load_library_a(c"xinput1_4.dll".as_ptr().cast());
            let h_xinput13 = hle_load_library_a(c"xinput1_3.dll".as_ptr().cast());
            let h_d3dc = hle_load_library_a(c"d3dcompiler_46.dll".as_ptr().cast());
            let h_d3dc43 = hle_load_library_a(c"d3dcompiler_43.dll".as_ptr().cast());
            let h_ver = hle_load_library_a(c"version.dll".as_ptr().cast());
            let h_bcrypt = hle_load_library_a(c"bcrypt.dll".as_ptr().cast());
            assert!(
                !h_xinput.is_null()
                    && !h_xinput13.is_null()
                    && !h_d3dc.is_null()
                    && !h_d3dc43.is_null()
                    && !h_ver.is_null()
                    && !h_bcrypt.is_null()
            );

            let p_xinput_get_state =
                hle_get_proc_address(h_xinput, c"XInputGetState".as_ptr().cast());
            let p_xinput_enable = hle_get_proc_address(h_xinput13, c"XInputEnable".as_ptr().cast());
            let p_d3d_create_blob =
                hle_get_proc_address(h_d3dc43, c"D3DCreateBlob".as_ptr().cast());
            let p_d3d_strip = hle_get_proc_address(h_d3dc, c"D3DStripShader".as_ptr().cast());
            let p_ver_size =
                hle_get_proc_address(h_ver, c"GetFileVersionInfoSizeW".as_ptr().cast());
            let p_bcrypt_open =
                hle_get_proc_address(h_bcrypt, c"BCryptOpenAlgorithmProvider".as_ptr().cast());
            let p_bcrypt_close =
                hle_get_proc_address(h_bcrypt, c"BCryptCloseAlgorithmProvider".as_ptr().cast());

            assert!(!p_xinput_get_state.is_null());
            assert!(!p_xinput_enable.is_null());
            assert!(!p_d3d_create_blob.is_null());
            assert!(!p_d3d_strip.is_null());
            assert!(!p_ver_size.is_null());
            assert!(!p_bcrypt_open.is_null());
            assert!(!p_bcrypt_close.is_null());

            let f_xinput_get_state: unsafe extern "win64" fn(u32, *mut RawXInputState) -> u32 =
                std::mem::transmute(p_xinput_get_state);
            let mut xstate = RawXInputState::default();
            assert_eq!(f_xinput_get_state(0, &mut xstate), 1167);

            // Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_capabilities
            let address = hle_get_proc_address(h_xinput, c"XInputGetCapabilities".as_ptr().cast());
            assert!(!address.is_null());
            let get_caps: unsafe extern "win64" fn(u32, u32, *mut u8) -> u32 =
                std::mem::transmute(address);
            let mut buffer = [0xAAu8; 22];
            let out = buffer.as_mut_ptr().add(1);
            assert_eq!(get_caps(0, 0, out), al_hle::ERROR_DEVICE_NOT_CONNECTED);
            assert_eq!(buffer, [0xAA; 22]);
            assert!(env.input_runtime.set_connected(0, true));
            assert_eq!(get_caps(0, 0, ptr::null_mut()), ERROR_INVALID_PARAMETER);
            assert_eq!(get_caps(0, 1, out), 0);
            assert_eq!(
                buffer,
                [
                    0xAA, // leading guard
                    1, 1, 0, 0, // type, subtype, flags
                    0xFF, 0xF3, 0xFF, 0xFF, // buttons and triggers
                    0xFF, 0x7F, 0xFF, 0x7F, 0xFF, 0x7F, 0xFF, 0x7F, // sticks
                    0xFF, 0xFF, 0xFF, 0xFF, // motors
                    0xAA, // trailing guard
                ]
            );

            let f_xinput_enable: unsafe extern "win64" fn(i32) =
                std::mem::transmute(p_xinput_enable);
            f_xinput_enable(1);

            let f_bcrypt_open: unsafe extern "win64" fn(
                *mut *mut c_void,
                *const u16,
                *const u16,
                u32,
            ) -> i32 = std::mem::transmute(p_bcrypt_open);
            let f_bcrypt_close: unsafe extern "win64" fn(*mut c_void, u32) -> i32 =
                std::mem::transmute(p_bcrypt_close);
            let mut h_alg: *mut c_void = ptr::null_mut();
            let sha256_w = to_wide_z("SHA256");
            assert_eq!(
                f_bcrypt_open(&mut h_alg, sha256_w.as_ptr(), ptr::null(), 0),
                0
            );
            assert!(!h_alg.is_null());
            assert_eq!(f_bcrypt_close(h_alg, 0), 0);

            let f_create_blob: unsafe extern "win64" fn(usize, *mut *mut c_void) -> i32 =
                std::mem::transmute(p_d3d_create_blob);
            let mut blob: *mut c_void = ptr::null_mut();
            assert_eq!(f_create_blob(32, &mut blob), 0);
            assert!(!blob.is_null());
            let vtbl = *(blob as *const *const *const c_void);
            let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            assert_eq!(release(blob), 0);

            let f_ver_size: unsafe extern "win64" fn(*const u16, *mut u32) -> u32 =
                std::mem::transmute(p_ver_size);
            let missing_w = to_wide_z(r"T:\missing.dll");
            assert_eq!(f_ver_size(missing_w.as_ptr(), ptr::null_mut()), 0);
        }

        let counters = env
            .counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count_for = |dll: &str, sym: &str| -> u64 {
            counters
                .iter()
                .find(|c| c.dll_name == dll && c.symbol_name == sym)
                .map_or(0, |c| c.counter.load(Ordering::Relaxed))
        };
        assert_eq!(count_for("xinput1_4.dll", "XInputGetState"), 1);
        assert_eq!(count_for("xinput1_3.dll", "XInputEnable"), 1);
        assert_eq!(count_for("d3dcompiler_43.dll", "D3DCreateBlob"), 1);
        assert_eq!(count_for("version.dll", "GetFileVersionInfoSizeW"), 1);
        assert_eq!(count_for("bcrypt.dll", "BCryptOpenAlgorithmProvider"), 1);
        assert_eq!(count_for("bcrypt.dll", "BCryptCloseAlgorithmProvider"), 1);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn build_single_rcdata_rsrc_section(rsrc_rva: u32, res_id: u32, payload: &[u8]) -> Vec<u8> {
        let mut rsrc = Vec::with_capacity(96 + payload.len());
        let write_dir_hdr = |buf: &mut Vec<u8>| {
            buf.extend_from_slice(&[0u8; 12]);
            buf.extend_from_slice(&0u16.to_le_bytes()); // NumberOfNamedEntries
            buf.extend_from_slice(&1u16.to_le_bytes()); // NumberOfIdEntries
        };
        let write_entry = |buf: &mut Vec<u8>, id: u32, offset: u32| {
            buf.extend_from_slice(&id.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
        };
        // Root dir (0..24) -> Name dir (24..48) -> Lang dir (48..72) -> Data entry (72..88) -> Payload (88..)
        write_dir_hdr(&mut rsrc);
        write_entry(&mut rsrc, 10, 0x8000_0000 | 24); // RT_RCDATA = 10
        write_dir_hdr(&mut rsrc);
        write_entry(&mut rsrc, res_id, 0x8000_0000 | 48);
        write_dir_hdr(&mut rsrc);
        write_entry(&mut rsrc, 0x0409, 72);
        rsrc.extend_from_slice(&(rsrc_rva + 88).to_le_bytes());
        rsrc.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        rsrc.extend_from_slice(&65001u32.to_le_bytes());
        rsrc.extend_from_slice(&0u32.to_le_bytes());
        rsrc.extend_from_slice(payload);
        rsrc
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn build_minimal_dll_pe64(rsrc_payload: Option<(u32, &[u8])>) -> Vec<u8> {
        use al_loader::resources::IMAGE_DIRECTORY_ENTRY_RESOURCE;
        use al_loader::{
            IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
            IMAGE_NT_SIGNATURE,
        };

        let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
        };
        let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };

        let has_rsrc = rsrc_payload.is_some();
        let num_sections: u16 = if has_rsrc { 2 } else { 1 };
        let rsrc_bytes = rsrc_payload
            .map(|(id, data)| build_single_rcdata_rsrc_section(0x2000, id, data))
            .unwrap_or_default();
        let rsrc_raw_size = if has_rsrc {
            rsrc_bytes.len().div_ceil(0x200) * 0x200
        } else {
            0
        };
        let size_of_image = if has_rsrc { 0x3000u32 } else { 0x2000u32 };
        let mut pe = vec![0u8; 0x600 + rsrc_raw_size];

        write_u16(&mut pe, 0, IMAGE_DOS_SIGNATURE);
        write_u32(&mut pe, 0x3C, 0x80);
        write_u32(&mut pe, 0x80, IMAGE_NT_SIGNATURE);
        let coff = 0x84;
        write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut pe, coff + 2, num_sections);
        write_u16(&mut pe, coff + 16, 240);
        write_u16(&mut pe, coff + 18, 0x2022); // IMAGE_FILE_DLL

        let opt = coff + 20;
        write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut pe, opt + 4, 0x200);
        write_u32(&mut pe, opt + 16, 0x1000);
        write_u64(&mut pe, opt + 24, 0x0001_8000_0000);
        write_u32(&mut pe, opt + 32, 0x1000);
        write_u32(&mut pe, opt + 36, 0x200);
        write_u32(&mut pe, opt + 56, size_of_image);
        write_u32(&mut pe, opt + 60, 0x400);
        write_u16(&mut pe, opt + 68, 3);
        write_u16(&mut pe, opt + 70, 0x0140);
        write_u32(&mut pe, opt + 108, 16);

        if has_rsrc {
            let dd = opt + 112;
            write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8, 0x2000);
            write_u32(
                &mut pe,
                dd + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8 + 4,
                rsrc_bytes.len() as u32,
            );
        }

        let sec0 = opt + 240;
        pe[sec0..sec0 + 5].copy_from_slice(b".text");
        write_u32(&mut pe, sec0 + 8, 0x200);
        write_u32(&mut pe, sec0 + 12, 0x1000);
        write_u32(&mut pe, sec0 + 16, 0x200);
        write_u32(&mut pe, sec0 + 20, 0x400);
        write_u32(&mut pe, sec0 + 36, 0x6000_0020);
        // mov eax, 1; ret
        pe[0x400..0x406].copy_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);

        if has_rsrc {
            let sec1 = sec0 + 40;
            pe[sec1..sec1 + 5].copy_from_slice(b".rsrc");
            write_u32(&mut pe, sec1 + 8, rsrc_bytes.len().max(0x200) as u32);
            write_u32(&mut pe, sec1 + 12, 0x2000);
            write_u32(&mut pe, sec1 + 16, rsrc_raw_size as u32);
            write_u32(&mut pe, sec1 + 20, 0x600);
            write_u32(&mut pe, sec1 + 36, 0x4000_0040);
            pe[0x600..0x600 + rsrc_bytes.len()].copy_from_slice(&rsrc_bytes);
        }
        pe
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn linux64_kernel32_rsrc_resolves_thunks_and_loads_primary_and_dll_resources() {
        use al_hle::win64_os_ext::kernel32_rsrc::{ResourceDirectory, ResourceDirectoryItem};
        use al_loader::resources::ResourceId;

        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        struct ActiveEnvGuard;
        impl Drop for ActiveEnvGuard {
            fn drop(&mut self) {
                let os_ext = al_hle::win64_os_ext::default_os_ext();
                os_ext.kernel32_rsrc.clear();
                os_ext.detach_runtime_hooks();
                *ACTIVE_ENV
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            }
        }

        let rsrc_syms = [
            "FindResourceA",
            "FindResourceW",
            "FindResourceExA",
            "FindResourceExW",
            "LoadResource",
            "SizeofResource",
            "LockResource",
            "FreeResource",
            "EnumResourceNamesW",
        ];

        // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and includes all 9 resource symbols.
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }
        for sym in rsrc_syms {
            assert!(
                seen.contains(&("kernel32.dll", sym)),
                "missing (kernel32.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert!(
                seen.contains(&("kernelbase.dll", sym)),
                "missing (kernelbase.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
        }

        let dir =
            std::env::temp_dir().join(format!("al_entry110_rsrc_unit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        fs::write(
            dir.join("rsrc_mod.dll"),
            build_minimal_dll_pe64(Some((77, b"DLL_RSRC_OK"))),
        )
        .expect("write rsrc_mod.dll");
        fs::write(dir.join("no_rsrc_mod.dll"), build_minimal_dll_pe64(None))
            .expect("write no_rsrc_mod.dll");

        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "entry110-linux64-rsrc-unit",
            "AnotherLayer",
            build_info().crate_version,
            detect_host_cpu_features(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
        let async_io = Arc::new(AsyncIoManager::new(
            Arc::clone(&next_handle),
            Arc::clone(&threading),
        ));
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
        vfs.mount_root("T:\\", &dir).expect("mount T:\\");
        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let d3d12_com = D3D12ComBridge::new(
            caps,
            budget,
            None,
            Some(Arc::clone(&threading)),
            recorder.clone(),
        )
        .expect("d3d12 bridge");
        let dstorage_com = DStorageComBridge::new(
            Arc::clone(&vfs),
            Some(Arc::clone(&threading)),
            Some(Arc::clone(&d3d12_com)),
            recorder.clone(),
        );
        let input_runtime = Arc::new(InputRuntime::new());
        let audio_input_com = AudioInputComBridge::with_hardware_polling(
            recorder.clone(),
            Arc::clone(&input_runtime),
            false,
        );
        let peb = GuestPeb::new(
            0x1_4000_0000,
            r"T:\rsrc_probe.exe",
            "rsrc_probe.exe",
            PROCESS_HEAP_HANDLE,
        );
        let cmdline_a = Pin::new(b"rsrc_probe.exe\0".to_vec().into_boxed_slice());
        let cmdline_w = Pin::new(to_wide_z("rsrc_probe.exe").into_boxed_slice());
        let exe_c = Pin::new(b"rsrc_probe.exe\0".to_vec().into_boxed_slice());
        let exe_w = Pin::new(to_wide_z("rsrc_probe.exe").into_boxed_slice());
        let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
        let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
        let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
        let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
        let crt_data = build_crt_data(&CrtDataInit {
            cmdline_a: &cmdline_a,
            cmdline_w: &cmdline_w,
            exe_cstr: &exe_c,
            exe_wstr: &exe_w,
            argc: 1,
            argv_ptrs: &argv_ptrs,
            argv_w_ptrs: &argv_w_ptrs,
            env_ptrs_a: &env_ptrs_a,
            env_ptrs_w: &env_ptrs_w,
        });
        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();

        let env = Arc::new(LinuxExecEnv {
            recorder,
            live_gpu: false,
            guest_base: 0x1_4000_0000,
            guest_size: 0x4000,
            guest_entry_va: 0x1_4000_1000,
            guest_sections: Vec::new(),
            guest_exe_path: dir.join("rsrc_probe.exe").to_string_lossy().into_owned(),
            peb,
            tls_template: None,
            tls_callback_vas: Vec::new(),
            cmdline_a,
            cmdline_w,
            _exe_w: exe_w,
            argv_cstrs: vec![exe_c],
            _argv_wstrs: Vec::new(),
            argv_ptrs: Mutex::new(argv_ptrs),
            argv_w_ptrs: Mutex::new(argv_w_ptrs),
            _env_cstrs: Vec::new(),
            _env_wstrs: Vec::new(),
            _env_ptrs_a: env_ptrs_a,
            _env_ptrs_w: env_ptrs_w,
            env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
            env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
            crt_data,
            next_handle,
            sys_services: Arc::new(SysServicesRuntime::new(
                Arc::new(AtomicU64::new(0x8000_0000)),
                Arc::clone(&threading),
            )),
            threading,
            async_io,
            vfs,
            sandbox_c_root: None,
            guest_cwd: Mutex::new("T:\\".to_owned()),
            windows: Arc::new(WindowRuntime::new()),
            winsock: Arc::new(WinsockSandbox::new()),
            d3d12_com,
            dstorage_com,
            audio_input_com,
            input_runtime,
            vmem_regions: Mutex::new(BTreeMap::new()),
            file_mappings: Mutex::new(BTreeMap::new()),
            mapped_views: Mutex::new(BTreeMap::new()),
            crt_fds: Mutex::new(BTreeMap::new()),
            crt_streams: Mutex::new(BTreeMap::new()),
            next_crt_fd: AtomicI32::new(3),
            next_luid_seq: AtomicU64::new(1),
            heap_allocs: (0..HEAP_ALLOC_SHARDS)
                .map(|_| Mutex::new(BTreeMap::new()))
                .collect(),
            custom_heaps: Mutex::new(BTreeSet::new()),
            files: Mutex::new(BTreeMap::new()),
            named_pipes: Mutex::new(BTreeMap::new()),
            named_pipe_names: Mutex::new(BTreeMap::new()),
            iocp_file_keys: Mutex::new(BTreeMap::new()),
            toolhelp_snapshots: Mutex::new(BTreeMap::new()),
            stack_guarantee: AtomicU32::new(0x2000),
            find_handles: Mutex::new(BTreeMap::new()),
            crit_secs: Mutex::new(BTreeMap::new()),
            window_classes: Mutex::new(BTreeMap::new()),
            atom_to_wndproc: Mutex::new(BTreeMap::new()),
            hwnd_procs: Mutex::new(BTreeMap::new()),
            window_long_ptrs: Mutex::new(BTreeMap::new()),
            dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
            getenv_cache: Mutex::new(BTreeMap::new()),
            tracked_hwnds: Mutex::new(Vec::new()),
            next_class_atom: AtomicU32::new(0xC001),
            suspended_threads: Mutex::new(BTreeMap::new()),
            thread_os_tids: Mutex::new(BTreeMap::new()),
            fiber_contexts: Mutex::new(BTreeMap::new()),
            named_semaphores: Mutex::new(BTreeMap::new()),
            next_tp_work: AtomicU64::new(0xC900_0001),
            tp_works: Mutex::new(BTreeMap::new()),
            terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
            active_workers: (Mutex::new(0), Condvar::new()),
            seh_dispatch: Arc::new(SehDispatcher::new()),
            hle_thunks: Mutex::new(BTreeMap::new()),
            synthetic_hmods: Mutex::new(synthetic_hmods),
            hmod_to_canonical: Mutex::new(hmod_to_canonical),
            loaded_guest_modules: Mutex::new(BTreeMap::new()),
            loading_guest_dlls: Mutex::new(BTreeSet::new()),
            guest_veh_handles: Mutex::new(Vec::new()),
            guest_onexit_callbacks: Mutex::new(Vec::new()),
            thread_local_atexit_cb: Mutex::new(0),
            guest_signal_handlers: Mutex::new(BTreeMap::new()),
            counters: Mutex::new(Vec::new()),
            rand_seed: AtomicU32::new(1),
            dynamic_load_library_calls: AtomicU64::new(0),
            dynamic_get_proc_address_calls: AtomicU64::new(0),
            guest_exited: AtomicBool::new(false),
            guest_exit_code: AtomicU32::new(0),
            exit_via: Mutex::new("EntryReturn".to_owned()),
        });

        let mut arena =
            ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
        {
            let mut thunks = env
                .hle_thunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
                let target = hle_target_addr_for(&env, dll, sym)
                    .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
                let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
                thunks.insert((dll.to_owned(), sym.to_owned()), addr);
            }
        }
        arena.finalize_rx().expect("finalize RX");

        let os_ext = al_hle::win64_os_ext::default_os_ext();
        os_ext.kernel32_rsrc.clear();
        os_ext.attach_vfs(Arc::clone(&env.vfs));
        os_ext.attach_recorder(Arc::new(env.recorder.clone()));
        os_ext.attach_threading(Arc::clone(&env.threading));
        os_ext.attach_windows(Arc::clone(&env.windows));
        os_ext.attach_input(Arc::clone(&env.input_runtime));
        os_ext.attach_last_error_setter(Some(set_last_error));

        *ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
        let _active_guard = ActiveEnvGuard;

        // 2. Verify all 9 kernel32.dll resource symbols resolve to non-null RX thunks.
        let hle_lookup = LinuxHleLookup { env: &env };
        let guests = env.snapshot_guest_export_records();
        for sym in rsrc_syms {
            let resolved = resolve_runtime_export(
                ExportLookupStart::SyntheticHle("kernel32.dll"),
                &ForwardedSymbol::Name(sym.to_owned()),
                &guests,
                synthetic_hle_forwarders(),
                &hle_lookup,
            )
            .unwrap_or_else(|e| panic!("resolve_runtime_export(kernel32.dll!{sym}) failed: {e:?}"));
            assert_eq!(resolved.hops(), 0);
            assert_ne!(resolved.address(), 0);
            assert_eq!(
                Some(resolved.address()),
                env.hle_thunk_exact_for("kernel32.dll", sym),
                "kernel32.dll!{sym} should resolve to pre-emitted RX thunk"
            );
        }

        // 3. Register primary `.rsrc` and verify FindResourceW(hModule=0)/Load/Sizeof/Lock/Free.
        let primary_payload = b"HELLO_LINUX64_RSRC";
        os_ext.kernel32_rsrc.register_directory(
            env.guest_base as usize,
            ResourceDirectory::from_entries(vec![ResourceDirectoryItem {
                res_type: ResourceId::Id(10),
                res_name: ResourceId::Id(42),
                language: 0x0409,
                code_page: 65001,
                data: primary_payload.to_vec(),
            }]),
        );
        os_ext
            .kernel32_rsrc
            .set_primary_module(env.guest_base as usize);

        unsafe {
            let h_k32 = hle_load_library_a(c"kernel32.dll".as_ptr().cast());
            assert!(!h_k32.is_null());

            let p_find_w = hle_get_proc_address(h_k32, c"FindResourceW".as_ptr().cast());
            let p_load = hle_get_proc_address(h_k32, c"LoadResource".as_ptr().cast());
            let p_sizeof = hle_get_proc_address(h_k32, c"SizeofResource".as_ptr().cast());
            let p_lock = hle_get_proc_address(h_k32, c"LockResource".as_ptr().cast());
            let p_free = hle_get_proc_address(h_k32, c"FreeResource".as_ptr().cast());
            assert!(
                !p_find_w.is_null()
                    && !p_load.is_null()
                    && !p_sizeof.is_null()
                    && !p_lock.is_null()
                    && !p_free.is_null()
            );

            let find_resource_w: unsafe extern "win64" fn(usize, *const u16, *const u16) -> usize =
                std::mem::transmute(p_find_w);
            let load_resource: unsafe extern "win64" fn(usize, usize) -> usize =
                std::mem::transmute(p_load);
            let sizeof_resource: unsafe extern "win64" fn(usize, usize) -> u32 =
                std::mem::transmute(p_sizeof);
            let lock_resource: unsafe extern "win64" fn(usize) -> *const u8 =
                std::mem::transmute(p_lock);
            let free_resource: unsafe extern "win64" fn(usize) -> i32 = std::mem::transmute(p_free);

            let h_res = find_resource_w(0, 42usize as *const u16, 10usize as *const u16);
            assert_ne!(h_res, 0);
            let size = sizeof_resource(0, h_res);
            assert_eq!(size as usize, primary_payload.len());
            let h_global = load_resource(0, h_res);
            assert_ne!(h_global, 0);
            let ptr = lock_resource(h_global);
            assert!(!ptr.is_null());
            let actual = std::slice::from_raw_parts(ptr, size as usize);
            assert_eq!(actual, primary_payload);
            assert_eq!(free_resource(h_global), 0);

            // Missing resource must return 0.
            assert_eq!(
                find_resource_w(0, 999usize as *const u16, 10usize as *const u16),
                0
            );

            // 4. Dynamic guest DLL `.rsrc` registration, refcounting, and unregistration.
            let h_dll_1 = hle_load_library_a(c"rsrc_mod.dll".as_ptr().cast());
            let h_dll_2 = hle_load_library_a(c"rsrc_mod.dll".as_ptr().cast());
            assert!(!h_dll_1.is_null());
            assert_eq!(h_dll_1, h_dll_2);

            let h_dll_res = find_resource_w(
                h_dll_1 as usize,
                77usize as *const u16,
                10usize as *const u16,
            );
            assert_ne!(h_dll_res, 0);
            let dll_size = sizeof_resource(h_dll_1 as usize, h_dll_res);
            assert_eq!(dll_size as usize, b"DLL_RSRC_OK".len());
            let h_dll_global = load_resource(h_dll_1 as usize, h_dll_res);
            assert_ne!(h_dll_global, 0);
            let dll_ptr = lock_resource(h_dll_global);
            assert!(!dll_ptr.is_null());
            assert_eq!(
                std::slice::from_raw_parts(dll_ptr, dll_size as usize),
                b"DLL_RSRC_OK"
            );
            assert_eq!(free_resource(h_dll_global), 0);

            // First FreeLibrary decrements refcount from 2 to 1; .rsrc stays registered.
            assert_eq!(hle_free_library(h_dll_1), 1);
            assert_ne!(
                find_resource_w(
                    h_dll_1 as usize,
                    77usize as *const u16,
                    10usize as *const u16
                ),
                0
            );

            // Second FreeLibrary drops refcount to 0 and unregisters .rsrc.
            assert_eq!(hle_free_library(h_dll_1), 1);
            assert_eq!(
                find_resource_w(
                    h_dll_1 as usize,
                    77usize as *const u16,
                    10usize as *const u16
                ),
                0
            );

            // DLL without .rsrc loads, returns 0 for FindResourceW, and unloads cleanly.
            let h_no_rsrc = hle_load_library_a(c"no_rsrc_mod.dll".as_ptr().cast());
            assert!(!h_no_rsrc.is_null());
            assert_eq!(
                find_resource_w(
                    h_no_rsrc as usize,
                    77usize as *const u16,
                    10usize as *const u16
                ),
                0
            );
            assert_eq!(hle_free_library(h_no_rsrc), 1);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn linux64_run_native_registers_primary_rsrc_and_clears_on_exit() {
        use al_loader::resources::IMAGE_DIRECTORY_ENTRY_RESOURCE;
        use al_loader::{
            IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
            IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
        };

        let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
        };
        let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };

        let payload = b"\x11\x22\x33\x44RSRC_EXE_OK";
        let rsrc_bytes = build_single_rcdata_rsrc_section(0x3000, 101, payload);
        let rsrc_raw_size = rsrc_bytes.len().div_ceil(0x200) * 0x200;
        let mut img = vec![0u8; 0xA00 + rsrc_raw_size];

        write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
        write_u32(&mut img, 0x3C, 0x80);
        write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);
        let coff = 0x84;
        write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut img, coff + 2, 3);
        write_u16(&mut img, coff + 16, 240);
        write_u16(&mut img, coff + 18, 0x0022);

        let opt = coff + 20;
        write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut img, opt + 4, 0x200);
        write_u32(&mut img, opt + 16, 0x1000);
        write_u64(&mut img, opt + 24, 0x0001_4000_0000);
        write_u32(&mut img, opt + 32, 0x1000);
        write_u32(&mut img, opt + 36, 0x200);
        write_u32(&mut img, opt + 56, 0x4000);
        write_u32(&mut img, opt + 60, 0x400);
        write_u16(&mut img, opt + 68, 3);
        write_u16(&mut img, opt + 70, 0x0140);
        write_u32(&mut img, opt + 108, 16);

        let dd = opt + 112;
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x2000);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8, 0x3000);
        write_u32(
            &mut img,
            dd + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8 + 4,
            rsrc_bytes.len() as u32,
        );

        let sec0 = opt + 240;
        img[sec0..sec0 + 5].copy_from_slice(b".text");
        write_u32(&mut img, sec0 + 8, 0x200);
        write_u32(&mut img, sec0 + 12, 0x1000);
        write_u32(&mut img, sec0 + 16, 0x200);
        write_u32(&mut img, sec0 + 20, 0x400);
        write_u32(&mut img, sec0 + 36, 0x6000_0020);

        let sec1 = sec0 + 40;
        img[sec1..sec1 + 6].copy_from_slice(b".rdata");
        write_u32(&mut img, sec1 + 8, 0x400);
        write_u32(&mut img, sec1 + 12, 0x2000);
        write_u32(&mut img, sec1 + 16, 0x400);
        write_u32(&mut img, sec1 + 20, 0x600);
        write_u32(&mut img, sec1 + 36, 0x4000_0040);

        let sec2 = sec1 + 40;
        img[sec2..sec2 + 5].copy_from_slice(b".rsrc");
        write_u32(&mut img, sec2 + 8, rsrc_bytes.len().max(0x200) as u32);
        write_u32(&mut img, sec2 + 12, 0x3000);
        write_u32(&mut img, sec2 + 16, rsrc_raw_size as u32);
        write_u32(&mut img, sec2 + 20, 0xA00);
        write_u32(&mut img, sec2 + 36, 0x4000_0040);
        img[0xA00..0xA00 + rsrc_bytes.len()].copy_from_slice(&rsrc_bytes);

        let rdata_off = 0x600usize;
        let rdata_va = 0x2000u32;
        let syms = [
            "FindResourceW",
            "SizeofResource",
            "LoadResource",
            "LockResource",
            "FreeResource",
            "ExitProcess",
        ];
        let ilt_off = 0x40usize;
        let iat_off = 0x80usize;
        let mut cursor = 0xC0usize;
        let dll_name_rva = rdata_va + cursor as u32;
        img[rdata_off + cursor..rdata_off + cursor + 13].copy_from_slice(b"KERNEL32.dll\0");
        cursor += 14;

        write_u32(&mut img, rdata_off, rdata_va + ilt_off as u32);
        write_u32(&mut img, rdata_off + 12, dll_name_rva);
        write_u32(&mut img, rdata_off + 16, rdata_va + iat_off as u32);

        let mut iat_rvas = BTreeMap::new();
        for (idx, sym) in syms.iter().enumerate() {
            if cursor % 2 != 0 {
                cursor += 1;
            }
            let hint_name_rva = rdata_va + cursor as u32;
            write_u16(&mut img, rdata_off + cursor, 0);
            cursor += 2;
            img[rdata_off + cursor..rdata_off + cursor + sym.len()].copy_from_slice(sym.as_bytes());
            img[rdata_off + cursor + sym.len()] = 0;
            cursor += sym.len() + 1;
            write_u64(
                &mut img,
                rdata_off + ilt_off + idx * 8,
                u64::from(hint_name_rva),
            );
            write_u64(
                &mut img,
                rdata_off + iat_off + idx * 8,
                u64::from(hint_name_rva),
            );
            iat_rvas.insert(*sym, rdata_va + (iat_off + idx * 8) as u32);
        }

        let text_va = 0x1000u32;
        let mut code = Vec::new();
        let mut fails: Vec<(usize, u32)> = Vec::new();
        let emit_rip = |buf: &mut Vec<u8>, prefix: &[u8], target_rva: u32| {
            buf.extend_from_slice(prefix);
            let next_rip = text_va + buf.len() as u32 + 4;
            let disp = (target_rva as i64 - next_rip as i64) as i32;
            buf.extend_from_slice(&disp.to_le_bytes());
        };
        let emit_jcc_fail = |buf: &mut Vec<u8>, fails: &mut Vec<(usize, u32)>, cc: u8, err: u32| {
            buf.extend_from_slice(&[0x0F, cc, 0, 0, 0, 0]);
            fails.push((buf.len() - 4, err));
        };

        // push rbp; push rbx; push r12; sub rsp, 0x20
        code.extend_from_slice(&[0x55, 0x53, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x20]);

        // FindResourceW(0, 101, 10) -> rbx
        code.extend_from_slice(&[0x31, 0xC9, 0xBA, 101, 0, 0, 0, 0x41, 0xB8, 10, 0, 0, 0]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["FindResourceW"]);
        code.extend_from_slice(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]);
        emit_jcc_fail(&mut code, &mut fails, 0x84, 1);

        // SizeofResource(0, rbx) -> r12d (expect 15)
        code.extend_from_slice(&[0x31, 0xC9, 0x48, 0x89, 0xDA]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["SizeofResource"]);
        code.extend_from_slice(&[0x41, 0x89, 0xC4, 0x83, 0xF8, payload.len() as u8]);
        emit_jcc_fail(&mut code, &mut fails, 0x85, 2);

        // LoadResource(0, rbx) -> rbx
        code.extend_from_slice(&[0x31, 0xC9, 0x48, 0x89, 0xDA]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["LoadResource"]);
        code.extend_from_slice(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]);
        emit_jcc_fail(&mut code, &mut fails, 0x84, 3);

        // LockResource(rbx) -> check first 4 bytes == 0x44332211
        code.extend_from_slice(&[0x48, 0x89, 0xD9]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["LockResource"]);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        emit_jcc_fail(&mut code, &mut fails, 0x84, 4);
        code.extend_from_slice(&[0x81, 0x38, 0x11, 0x22, 0x33, 0x44]);
        emit_jcc_fail(&mut code, &mut fails, 0x85, 5);

        // FreeResource(rbx) -> expect 0
        code.extend_from_slice(&[0x48, 0x89, 0xD9]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["FreeResource"]);
        code.extend_from_slice(&[0x85, 0xC0]);
        emit_jcc_fail(&mut code, &mut fails, 0x85, 6);

        // FindResourceW(0, 999, 10) -> expect 0
        code.extend_from_slice(&[
            0x31, 0xC9, 0xBA, 0xE7, 0x03, 0x00, 0x00, 0x41, 0xB8, 10, 0, 0, 0,
        ]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["FindResourceW"]);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        emit_jcc_fail(&mut code, &mut fails, 0x85, 7);

        // ExitProcess(r12d)
        code.extend_from_slice(&[0x44, 0x89, 0xE1]);
        emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["ExitProcess"]);

        for (imm_off, err_code) in fails {
            let target_rva = text_va + code.len() as u32;
            let next_rip = text_va + (imm_off as u32) + 4;
            let disp = (target_rva as i64 - next_rip as i64) as i32;
            code[imm_off..imm_off + 4].copy_from_slice(&disp.to_le_bytes());
            code.push(0xB9);
            code.extend_from_slice(&err_code.to_le_bytes());
            emit_rip(&mut code, &[0xFF, 0x15], iat_rvas["ExitProcess"]);
        }

        assert!(code.len() <= 0x200);
        img[0x400..0x400 + code.len()].copy_from_slice(&code);

        let cfg = ExternalExecConfig {
            live_gpu: false,
            host_dx_passthrough: false,
            ..ExternalExecConfig::default()
        };
        let rep = crate::external_exec::execute_external_pe64_bytes(
            &img,
            "entry110_rsrc_e2e.exe",
            "entry110_rsrc_e2e.exe",
            &cfg,
        )
        .expect("Linux64 PE64 primary .rsrc execution succeeds");
        assert!(rep.native_executed);
        assert_eq!(rep.guest_exit_code, payload.len() as u32);
        assert_eq!(rep.wx_violations, 0);
        assert_eq!(rep.inspection.linux_unresolved_imports, 0);

        // Verify kernel32_rsrc state is cleared after run_native_linux64 exits.
        unsafe {
            assert_eq!(
                al_hle::win64_os_ext::default_os_ext()
                    .kernel32_rsrc
                    .find_resource_ex_w(0, 10usize as *const u16, 101usize as *const u16, 0),
                0
            );
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn linux64_winhttp_resolves_thunks_and_invokes_offline_lifecycle() {
        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        struct ActiveEnvGuard;
        impl Drop for ActiveEnvGuard {
            fn drop(&mut self) {
                al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
                *ACTIVE_ENV
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            }
        }

        let winhttp_syms = [
            "WinHttpCheckPlatform",
            "WinHttpOpen",
            "WinHttpConnect",
            "WinHttpOpenRequest",
            "WinHttpCloseHandle",
            "WinHttpSetTimeouts",
            "WinHttpSetOption",
            "WinHttpQueryOption",
            "WinHttpAddRequestHeaders",
            "WinHttpSendRequest",
            "WinHttpReceiveResponse",
            "WinHttpQueryHeaders",
            "WinHttpQueryDataAvailable",
            "WinHttpReadData",
            "WinHttpCrackUrl",
            "WinHttpGetIEProxyConfigForCurrentUser",
            "WinHttpGetDefaultProxyConfiguration",
        ];

        // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and resolves all winhttp.dll exports.
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }
        for sym in winhttp_syms {
            assert!(
                seen.contains(&("winhttp.dll", sym)),
                "missing (winhttp.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert_ne!(
                hle_target_addr_for_symbol("winhttp.dll", sym).unwrap_or(0),
                0,
                "expected non-null target for winhttp.dll!{sym}"
            );
        }

        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
        assert!(
            synthetic_hmods.contains_key("winhttp.dll"),
            "missing winhttp.dll in build_default_synthetic_hmods()"
        );

        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "entry112-linux64-winhttp-unit",
            "AnotherLayer",
            build_info().crate_version,
            detect_host_cpu_features(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
        let async_io = Arc::new(AsyncIoManager::new(
            Arc::clone(&next_handle),
            Arc::clone(&threading),
        ));
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let d3d12_com = D3D12ComBridge::new(
            caps,
            budget,
            None,
            Some(Arc::clone(&threading)),
            recorder.clone(),
        )
        .expect("d3d12 bridge");
        let dstorage_com = DStorageComBridge::new(
            Arc::clone(&vfs),
            Some(Arc::clone(&threading)),
            Some(Arc::clone(&d3d12_com)),
            recorder.clone(),
        );
        let input_runtime = Arc::new(InputRuntime::new());
        let audio_input_com = AudioInputComBridge::with_hardware_polling(
            recorder.clone(),
            Arc::clone(&input_runtime),
            false,
        );
        let peb = GuestPeb::new(
            0x1_4000_0000,
            r"T:\winhttp_probe.exe",
            "winhttp_probe.exe",
            PROCESS_HEAP_HANDLE,
        );
        let cmdline_a = Pin::new(b"winhttp_probe.exe\0".to_vec().into_boxed_slice());
        let cmdline_w = Pin::new(to_wide_z("winhttp_probe.exe").into_boxed_slice());
        let exe_c = Pin::new(b"winhttp_probe.exe\0".to_vec().into_boxed_slice());
        let exe_w = Pin::new(to_wide_z("winhttp_probe.exe").into_boxed_slice());
        let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
        let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
        let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
        let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
        let crt_data = build_crt_data(&CrtDataInit {
            cmdline_a: &cmdline_a,
            cmdline_w: &cmdline_w,
            exe_cstr: &exe_c,
            exe_wstr: &exe_w,
            argc: 1,
            argv_ptrs: &argv_ptrs,
            argv_w_ptrs: &argv_w_ptrs,
            env_ptrs_a: &env_ptrs_a,
            env_ptrs_w: &env_ptrs_w,
        });

        let env = Arc::new(LinuxExecEnv {
            recorder,
            live_gpu: false,
            guest_base: 0x1_4000_0000,
            guest_size: 0x4000,
            guest_entry_va: 0x1_4000_1000,
            guest_sections: Vec::new(),
            guest_exe_path: r"T:\winhttp_probe.exe".to_owned(),
            peb,
            tls_template: None,
            tls_callback_vas: Vec::new(),
            cmdline_a,
            cmdline_w,
            _exe_w: exe_w,
            argv_cstrs: vec![exe_c],
            _argv_wstrs: Vec::new(),
            argv_ptrs: Mutex::new(argv_ptrs),
            argv_w_ptrs: Mutex::new(argv_w_ptrs),
            _env_cstrs: Vec::new(),
            _env_wstrs: Vec::new(),
            _env_ptrs_a: env_ptrs_a,
            _env_ptrs_w: env_ptrs_w,
            env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
            env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
            crt_data,
            next_handle,
            sys_services: Arc::new(SysServicesRuntime::new(
                Arc::new(AtomicU64::new(0x8000_0000)),
                Arc::clone(&threading),
            )),
            threading,
            async_io,
            vfs,
            sandbox_c_root: None,
            guest_cwd: Mutex::new("T:\\".to_owned()),
            windows: Arc::new(WindowRuntime::new()),
            winsock: Arc::new(WinsockSandbox::new()),
            d3d12_com,
            dstorage_com,
            audio_input_com,
            input_runtime,
            vmem_regions: Mutex::new(BTreeMap::new()),
            file_mappings: Mutex::new(BTreeMap::new()),
            mapped_views: Mutex::new(BTreeMap::new()),
            crt_fds: Mutex::new(BTreeMap::new()),
            crt_streams: Mutex::new(BTreeMap::new()),
            next_crt_fd: AtomicI32::new(3),
            next_luid_seq: AtomicU64::new(1),
            heap_allocs: (0..HEAP_ALLOC_SHARDS)
                .map(|_| Mutex::new(BTreeMap::new()))
                .collect(),
            custom_heaps: Mutex::new(BTreeSet::new()),
            files: Mutex::new(BTreeMap::new()),
            named_pipes: Mutex::new(BTreeMap::new()),
            named_pipe_names: Mutex::new(BTreeMap::new()),
            iocp_file_keys: Mutex::new(BTreeMap::new()),
            toolhelp_snapshots: Mutex::new(BTreeMap::new()),
            stack_guarantee: AtomicU32::new(0x2000),
            find_handles: Mutex::new(BTreeMap::new()),
            crit_secs: Mutex::new(BTreeMap::new()),
            window_classes: Mutex::new(BTreeMap::new()),
            atom_to_wndproc: Mutex::new(BTreeMap::new()),
            hwnd_procs: Mutex::new(BTreeMap::new()),
            window_long_ptrs: Mutex::new(BTreeMap::new()),
            dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
            getenv_cache: Mutex::new(BTreeMap::new()),
            tracked_hwnds: Mutex::new(Vec::new()),
            next_class_atom: AtomicU32::new(0xC001),
            suspended_threads: Mutex::new(BTreeMap::new()),
            thread_os_tids: Mutex::new(BTreeMap::new()),
            fiber_contexts: Mutex::new(BTreeMap::new()),
            named_semaphores: Mutex::new(BTreeMap::new()),
            next_tp_work: AtomicU64::new(0xC900_0001),
            tp_works: Mutex::new(BTreeMap::new()),
            terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
            active_workers: (Mutex::new(0), Condvar::new()),
            seh_dispatch: Arc::new(SehDispatcher::new()),
            hle_thunks: Mutex::new(BTreeMap::new()),
            synthetic_hmods: Mutex::new(synthetic_hmods),
            hmod_to_canonical: Mutex::new(hmod_to_canonical),
            loaded_guest_modules: Mutex::new(BTreeMap::new()),
            loading_guest_dlls: Mutex::new(BTreeSet::new()),
            guest_veh_handles: Mutex::new(Vec::new()),
            guest_onexit_callbacks: Mutex::new(Vec::new()),
            thread_local_atexit_cb: Mutex::new(0),
            guest_signal_handlers: Mutex::new(BTreeMap::new()),
            counters: Mutex::new(Vec::new()),
            rand_seed: AtomicU32::new(1),
            dynamic_load_library_calls: AtomicU64::new(0),
            dynamic_get_proc_address_calls: AtomicU64::new(0),
            guest_exited: AtomicBool::new(false),
            guest_exit_code: AtomicU32::new(0),
            exit_via: Mutex::new("EntryReturn".to_owned()),
        });

        let mut arena =
            ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
        {
            let mut thunks = env
                .hle_thunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
                let target = hle_target_addr_for(&env, dll, sym)
                    .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
                let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
                thunks.insert((dll.to_owned(), sym.to_owned()), addr);
            }
        }
        arena.finalize_rx().expect("finalize RX");

        let os_ext = al_hle::win64_os_ext::default_os_ext();
        os_ext.winhttp_ext.reset();
        os_ext.attach_vfs(Arc::clone(&env.vfs));
        os_ext.attach_recorder(Arc::new(env.recorder.clone()));
        os_ext.attach_threading(Arc::clone(&env.threading));
        os_ext.attach_windows(Arc::clone(&env.windows));
        os_ext.attach_input(Arc::clone(&env.input_runtime));
        os_ext.attach_last_error_setter(Some(set_last_error));

        *ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
        let active_guard = ActiveEnvGuard;

        // 2. Verify resolve_runtime_export resolves every winhttp.dll export to a non-null RX thunk.
        let hle_lookup = LinuxHleLookup { env: &env };
        let guests = env.snapshot_guest_export_records();
        for sym in winhttp_syms {
            let resolved = resolve_runtime_export(
                ExportLookupStart::SyntheticHle("winhttp.dll"),
                &ForwardedSymbol::Name(sym.to_owned()),
                &guests,
                synthetic_hle_forwarders(),
                &hle_lookup,
            )
            .unwrap_or_else(|e| panic!("resolve_runtime_export(winhttp.dll!{sym}) failed: {e:?}"));
            assert_eq!(resolved.hops(), 0);
            assert_ne!(resolved.address(), 0);
            assert_eq!(
                Some(resolved.address()),
                env.hle_thunk_exact_for("winhttp.dll", sym),
                "winhttp.dll!{sym} should resolve to pre-emitted RX thunk"
            );
        }

        // 3. LoadLibrary/GetModuleHandle/GetProcAddress and invoke WinHTTP lifecycle through thunks.
        unsafe {
            let h_mod_load = hle_load_library_a(c"winhttp.dll".as_ptr().cast());
            let h_mod_get = hle_get_module_handle_a(c"winhttp.dll".as_ptr().cast());
            assert!(!h_mod_load.is_null());
            assert_eq!(h_mod_load, h_mod_get);

            for sym in winhttp_syms {
                let sym_c = std::ffi::CString::new(sym).expect("CString");
                let proc_ptr = hle_get_proc_address(h_mod_load, sym_c.as_ptr().cast());
                assert!(
                    !proc_ptr.is_null(),
                    "GetProcAddress(winhttp.dll, {sym}) returned null"
                );
                assert_eq!(
                    Some(proc_ptr as usize as u64),
                    env.hle_thunk_exact_for("winhttp.dll", sym)
                );
            }

            let p_check = hle_get_proc_address(h_mod_load, c"WinHttpCheckPlatform".as_ptr().cast());
            let p_open = hle_get_proc_address(h_mod_load, c"WinHttpOpen".as_ptr().cast());
            let p_connect = hle_get_proc_address(h_mod_load, c"WinHttpConnect".as_ptr().cast());
            let p_open_req =
                hle_get_proc_address(h_mod_load, c"WinHttpOpenRequest".as_ptr().cast());
            let p_send_req =
                hle_get_proc_address(h_mod_load, c"WinHttpSendRequest".as_ptr().cast());
            let p_close = hle_get_proc_address(h_mod_load, c"WinHttpCloseHandle".as_ptr().cast());

            let f_check: unsafe extern "win64" fn() -> i32 = std::mem::transmute(p_check);
            let f_open: unsafe extern "win64" fn(
                *const u16,
                u32,
                *const u16,
                *const u16,
                u32,
            ) -> usize = std::mem::transmute(p_open);
            let f_connect: unsafe extern "win64" fn(usize, *const u16, u16, u32) -> usize =
                std::mem::transmute(p_connect);
            let f_open_req: unsafe extern "win64" fn(
                usize,
                *const u16,
                *const u16,
                *const u16,
                *const u16,
                *const *const u16,
                u32,
            ) -> usize = std::mem::transmute(p_open_req);
            let f_send_req: unsafe extern "win64" fn(
                usize,
                *const u16,
                u32,
                *const c_void,
                u32,
                u32,
                usize,
            ) -> i32 = std::mem::transmute(p_send_req);
            let f_close: unsafe extern "win64" fn(usize) -> i32 = std::mem::transmute(p_close);

            assert_eq!(f_check(), 1);

            let agent_w = to_wide_z("AnotherLayerProbe/1.0");
            let host_w = to_wide_z("example.invalid");
            let verb_w = to_wide_z("GET");
            let path_w = to_wide_z("/status");

            let h_session = f_open(agent_w.as_ptr(), 1, ptr::null(), ptr::null(), 0);
            assert_ne!(h_session, 0);
            let h_connect = f_connect(h_session, host_w.as_ptr(), 443, 0);
            assert_ne!(h_connect, 0);
            let h_request = f_open_req(
                h_connect,
                verb_w.as_ptr(),
                path_w.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
            );
            assert_ne!(h_request, 0);

            assert_eq!(
                f_send_req(h_request, ptr::null(), 0, ptr::null(), 0, 0, 0),
                0
            );
            assert_eq!(hle_get_last_error(), 12029);

            assert_eq!(f_close(h_request), 1);
            assert_eq!(f_close(h_connect), 1);
            assert_eq!(f_close(h_session), 1);
            assert_eq!(os_ext.winhttp_ext.open_handle_count(), 0);

            // Open one handle without closing to confirm guard cleanup resets winhttp_ext.
            let leaked = f_open(agent_w.as_ptr(), 1, ptr::null(), ptr::null(), 0);
            assert_ne!(leaked, 0);
            assert_eq!(os_ext.winhttp_ext.open_handle_count(), 1);
        }

        let counters = env
            .counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count_for = |sym: &str| -> u64 {
            counters
                .iter()
                .find(|c| c.dll_name == "winhttp.dll" && c.symbol_name == sym)
                .map_or(0, |c| c.counter.load(Ordering::Relaxed))
        };
        assert_eq!(count_for("WinHttpCheckPlatform"), 1);
        assert_eq!(count_for("WinHttpOpen"), 2);
        assert_eq!(count_for("WinHttpConnect"), 1);
        assert_eq!(count_for("WinHttpOpenRequest"), 1);
        assert_eq!(count_for("WinHttpSendRequest"), 1);
        assert_eq!(count_for("WinHttpCloseHandle"), 3);

        drop(active_guard);
        assert_eq!(os_ext.winhttp_ext.open_handle_count(), 0);
        assert_eq!(os_ext.winhttp_ext.last_error(), 0);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn linux64_wininet_resolves_thunks_and_invokes_offline_lifecycle() {
        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        struct ActiveEnvGuard;
        impl Drop for ActiveEnvGuard {
            fn drop(&mut self) {
                al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
                *ACTIVE_ENV
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            }
        }

        let wininet_syms = [
            "InternetGetConnectedState",
            "InternetCheckConnectionA",
            "InternetCheckConnectionW",
            "InternetOpenA",
            "InternetOpenW",
            "InternetConnectA",
            "InternetConnectW",
            "HttpOpenRequestA",
            "HttpOpenRequestW",
            "InternetOpenUrlA",
            "InternetOpenUrlW",
            "HttpAddRequestHeadersA",
            "HttpAddRequestHeadersW",
            "HttpSendRequestA",
            "HttpSendRequestW",
            "HttpQueryInfoA",
            "HttpQueryInfoW",
            "InternetQueryDataAvailable",
            "InternetReadFile",
            "InternetSetOptionA",
            "InternetSetOptionW",
            "InternetQueryOptionA",
            "InternetQueryOptionW",
            "InternetCloseHandle",
            "InternetCrackUrlA",
            "InternetCrackUrlW",
        ];

        // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and resolves all wininet.dll exports.
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }
        for sym in wininet_syms {
            assert!(
                seen.contains(&("wininet.dll", sym)),
                "missing (wininet.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert_ne!(
                hle_target_addr_for_symbol("wininet.dll", sym).unwrap_or(0),
                0,
                "expected non-null target for wininet.dll!{sym}"
            );
        }

        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
        assert!(
            synthetic_hmods.contains_key("wininet.dll"),
            "missing wininet.dll in build_default_synthetic_hmods()"
        );

        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "entry114-linux64-wininet-unit",
            "AnotherLayer",
            build_info().crate_version,
            detect_host_cpu_features(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
        let async_io = Arc::new(AsyncIoManager::new(
            Arc::clone(&next_handle),
            Arc::clone(&threading),
        ));
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let d3d12_com = D3D12ComBridge::new(
            caps,
            budget,
            None,
            Some(Arc::clone(&threading)),
            recorder.clone(),
        )
        .expect("d3d12 bridge");
        let dstorage_com = DStorageComBridge::new(
            Arc::clone(&vfs),
            Some(Arc::clone(&threading)),
            Some(Arc::clone(&d3d12_com)),
            recorder.clone(),
        );
        let input_runtime = Arc::new(InputRuntime::new());
        let audio_input_com = AudioInputComBridge::with_hardware_polling(
            recorder.clone(),
            Arc::clone(&input_runtime),
            false,
        );
        let peb = GuestPeb::new(
            0x1_4000_0000,
            r"T:\wininet_probe.exe",
            "wininet_probe.exe",
            PROCESS_HEAP_HANDLE,
        );
        let cmdline_a = Pin::new(b"wininet_probe.exe\0".to_vec().into_boxed_slice());
        let cmdline_w = Pin::new(to_wide_z("wininet_probe.exe").into_boxed_slice());
        let exe_c = Pin::new(b"wininet_probe.exe\0".to_vec().into_boxed_slice());
        let exe_w = Pin::new(to_wide_z("wininet_probe.exe").into_boxed_slice());
        let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
        let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
        let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
        let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
        let crt_data = build_crt_data(&CrtDataInit {
            cmdline_a: &cmdline_a,
            cmdline_w: &cmdline_w,
            exe_cstr: &exe_c,
            exe_wstr: &exe_w,
            argc: 1,
            argv_ptrs: &argv_ptrs,
            argv_w_ptrs: &argv_w_ptrs,
            env_ptrs_a: &env_ptrs_a,
            env_ptrs_w: &env_ptrs_w,
        });

        let env = Arc::new(LinuxExecEnv {
            recorder,
            live_gpu: false,
            guest_base: 0x1_4000_0000,
            guest_size: 0x4000,
            guest_entry_va: 0x1_4000_1000,
            guest_sections: Vec::new(),
            guest_exe_path: r"T:\wininet_probe.exe".to_owned(),
            peb,
            tls_template: None,
            tls_callback_vas: Vec::new(),
            cmdline_a,
            cmdline_w,
            _exe_w: exe_w,
            argv_cstrs: vec![exe_c],
            _argv_wstrs: Vec::new(),
            argv_ptrs: Mutex::new(argv_ptrs),
            argv_w_ptrs: Mutex::new(argv_w_ptrs),
            _env_cstrs: Vec::new(),
            _env_wstrs: Vec::new(),
            _env_ptrs_a: env_ptrs_a,
            _env_ptrs_w: env_ptrs_w,
            env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
            env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
            crt_data,
            next_handle,
            sys_services: Arc::new(SysServicesRuntime::new(
                Arc::new(AtomicU64::new(0x8000_0000)),
                Arc::clone(&threading),
            )),
            threading,
            async_io,
            vfs,
            sandbox_c_root: None,
            guest_cwd: Mutex::new("T:\\".to_owned()),
            windows: Arc::new(WindowRuntime::new()),
            winsock: Arc::new(WinsockSandbox::new()),
            d3d12_com,
            dstorage_com,
            audio_input_com,
            input_runtime,
            vmem_regions: Mutex::new(BTreeMap::new()),
            file_mappings: Mutex::new(BTreeMap::new()),
            mapped_views: Mutex::new(BTreeMap::new()),
            crt_fds: Mutex::new(BTreeMap::new()),
            crt_streams: Mutex::new(BTreeMap::new()),
            next_crt_fd: AtomicI32::new(3),
            next_luid_seq: AtomicU64::new(1),
            heap_allocs: (0..HEAP_ALLOC_SHARDS)
                .map(|_| Mutex::new(BTreeMap::new()))
                .collect(),
            custom_heaps: Mutex::new(BTreeSet::new()),
            files: Mutex::new(BTreeMap::new()),
            named_pipes: Mutex::new(BTreeMap::new()),
            named_pipe_names: Mutex::new(BTreeMap::new()),
            iocp_file_keys: Mutex::new(BTreeMap::new()),
            toolhelp_snapshots: Mutex::new(BTreeMap::new()),
            stack_guarantee: AtomicU32::new(0x2000),
            find_handles: Mutex::new(BTreeMap::new()),
            crit_secs: Mutex::new(BTreeMap::new()),
            window_classes: Mutex::new(BTreeMap::new()),
            atom_to_wndproc: Mutex::new(BTreeMap::new()),
            hwnd_procs: Mutex::new(BTreeMap::new()),
            window_long_ptrs: Mutex::new(BTreeMap::new()),
            dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
            getenv_cache: Mutex::new(BTreeMap::new()),
            tracked_hwnds: Mutex::new(Vec::new()),
            next_class_atom: AtomicU32::new(0xC001),
            suspended_threads: Mutex::new(BTreeMap::new()),
            thread_os_tids: Mutex::new(BTreeMap::new()),
            fiber_contexts: Mutex::new(BTreeMap::new()),
            named_semaphores: Mutex::new(BTreeMap::new()),
            next_tp_work: AtomicU64::new(0xC900_0001),
            tp_works: Mutex::new(BTreeMap::new()),
            terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
            active_workers: (Mutex::new(0), Condvar::new()),
            seh_dispatch: Arc::new(SehDispatcher::new()),
            hle_thunks: Mutex::new(BTreeMap::new()),
            synthetic_hmods: Mutex::new(synthetic_hmods),
            hmod_to_canonical: Mutex::new(hmod_to_canonical),
            loaded_guest_modules: Mutex::new(BTreeMap::new()),
            loading_guest_dlls: Mutex::new(BTreeSet::new()),
            guest_veh_handles: Mutex::new(Vec::new()),
            guest_onexit_callbacks: Mutex::new(Vec::new()),
            thread_local_atexit_cb: Mutex::new(0),
            guest_signal_handlers: Mutex::new(BTreeMap::new()),
            counters: Mutex::new(Vec::new()),
            rand_seed: AtomicU32::new(1),
            dynamic_load_library_calls: AtomicU64::new(0),
            dynamic_get_proc_address_calls: AtomicU64::new(0),
            guest_exited: AtomicBool::new(false),
            guest_exit_code: AtomicU32::new(0),
            exit_via: Mutex::new("EntryReturn".to_owned()),
        });

        let mut arena =
            ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
        {
            let mut thunks = env
                .hle_thunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
                let target = hle_target_addr_for(&env, dll, sym)
                    .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
                let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
                thunks.insert((dll.to_owned(), sym.to_owned()), addr);
            }
        }
        arena.finalize_rx().expect("finalize RX");

        let os_ext = al_hle::win64_os_ext::default_os_ext();
        os_ext.wininet_ext.reset();
        os_ext.attach_vfs(Arc::clone(&env.vfs));
        os_ext.attach_recorder(Arc::new(env.recorder.clone()));
        os_ext.attach_threading(Arc::clone(&env.threading));
        os_ext.attach_windows(Arc::clone(&env.windows));
        os_ext.attach_input(Arc::clone(&env.input_runtime));
        os_ext.attach_last_error_setter(Some(set_last_error));

        *ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
        let active_guard = ActiveEnvGuard;

        // 2. Verify resolve_runtime_export resolves every wininet.dll export to a non-null RX thunk.
        let hle_lookup = LinuxHleLookup { env: &env };
        let guests = env.snapshot_guest_export_records();
        for sym in wininet_syms {
            let resolved = resolve_runtime_export(
                ExportLookupStart::SyntheticHle("wininet.dll"),
                &ForwardedSymbol::Name(sym.to_owned()),
                &guests,
                synthetic_hle_forwarders(),
                &hle_lookup,
            )
            .unwrap_or_else(|e| panic!("resolve_runtime_export(wininet.dll!{sym}) failed: {e:?}"));
            assert_eq!(resolved.hops(), 0);
            assert_ne!(resolved.address(), 0);
            assert_eq!(
                Some(resolved.address()),
                env.hle_thunk_exact_for("wininet.dll", sym),
                "wininet.dll!{sym} should resolve to pre-emitted RX thunk"
            );
        }

        // 3. LoadLibrary/GetModuleHandle/GetProcAddress and invoke WinINet lifecycle through thunks.
        unsafe {
            let h_mod_load = hle_load_library_a(c"wininet.dll".as_ptr().cast());
            let h_mod_get = hle_get_module_handle_a(c"wininet.dll".as_ptr().cast());
            assert!(!h_mod_load.is_null());
            assert_eq!(h_mod_load, h_mod_get);

            for sym in wininet_syms {
                let sym_c = std::ffi::CString::new(sym).expect("CString");
                let proc_ptr = hle_get_proc_address(h_mod_load, sym_c.as_ptr().cast());
                assert!(
                    !proc_ptr.is_null(),
                    "GetProcAddress(wininet.dll, {sym}) returned null"
                );
                assert_eq!(
                    Some(proc_ptr as usize as u64),
                    env.hle_thunk_exact_for("wininet.dll", sym)
                );
            }

            let p_conn_state =
                hle_get_proc_address(h_mod_load, c"InternetGetConnectedState".as_ptr().cast());
            let p_open = hle_get_proc_address(h_mod_load, c"InternetOpenW".as_ptr().cast());
            let p_connect = hle_get_proc_address(h_mod_load, c"InternetConnectW".as_ptr().cast());
            let p_open_req = hle_get_proc_address(h_mod_load, c"HttpOpenRequestW".as_ptr().cast());
            let p_send_req = hle_get_proc_address(h_mod_load, c"HttpSendRequestW".as_ptr().cast());
            let p_close = hle_get_proc_address(h_mod_load, c"InternetCloseHandle".as_ptr().cast());

            let f_conn_state: unsafe extern "win64" fn(*mut u32, u32) -> i32 =
                std::mem::transmute(p_conn_state);
            let f_open: unsafe extern "win64" fn(
                *const u16,
                u32,
                *const u16,
                *const u16,
                u32,
            ) -> usize = std::mem::transmute(p_open);
            let f_connect: unsafe extern "win64" fn(
                usize,
                *const u16,
                u16,
                *const u16,
                *const u16,
                u32,
                u32,
                usize,
            ) -> usize = std::mem::transmute(p_connect);
            let f_open_req: unsafe extern "win64" fn(
                usize,
                *const u16,
                *const u16,
                *const u16,
                *const u16,
                *const *const u16,
                u32,
                usize,
            ) -> usize = std::mem::transmute(p_open_req);
            let f_send_req: unsafe extern "win64" fn(
                usize,
                *const u16,
                u32,
                *const c_void,
                u32,
            ) -> i32 = std::mem::transmute(p_send_req);
            let f_close: unsafe extern "win64" fn(usize) -> i32 = std::mem::transmute(p_close);

            let mut conn_flags = 0xFFFF_FFFFu32;
            assert_eq!(f_conn_state(&raw mut conn_flags, 0), 0);
            assert_eq!(conn_flags, 0);

            let agent_w = to_wide_z("AnotherLayerProbe/1.0");
            let host_w = to_wide_z("example.invalid");
            let verb_w = to_wide_z("GET");
            let path_w = to_wide_z("/status");

            let h_session = f_open(agent_w.as_ptr(), 1, ptr::null(), ptr::null(), 0);
            assert_ne!(h_session, 0);
            let h_connect = f_connect(
                h_session,
                host_w.as_ptr(),
                443,
                ptr::null(),
                ptr::null(),
                3,
                0,
                0,
            );
            assert_ne!(h_connect, 0);
            let h_request = f_open_req(
                h_connect,
                verb_w.as_ptr(),
                path_w.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                0,
            );
            assert_ne!(h_request, 0);

            assert_eq!(f_send_req(h_request, ptr::null(), 0, ptr::null(), 0), 0);
            assert_eq!(hle_get_last_error(), 12029);

            assert_eq!(f_close(h_request), 1);
            assert_eq!(f_close(h_connect), 1);
            assert_eq!(f_close(h_session), 1);
            assert_eq!(os_ext.wininet_ext.open_handle_count(), 0);

            // Open one handle without closing to confirm guard cleanup resets wininet_ext.
            let leaked = f_open(agent_w.as_ptr(), 1, ptr::null(), ptr::null(), 0);
            assert_ne!(leaked, 0);
            assert_eq!(os_ext.wininet_ext.open_handle_count(), 1);
        }

        let counters = env
            .counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count_for = |sym: &str| -> u64 {
            counters
                .iter()
                .find(|c| c.dll_name == "wininet.dll" && c.symbol_name == sym)
                .map_or(0, |c| c.counter.load(Ordering::Relaxed))
        };
        assert_eq!(count_for("InternetGetConnectedState"), 1);
        assert_eq!(count_for("InternetOpenW"), 2);
        assert_eq!(count_for("InternetConnectW"), 1);
        assert_eq!(count_for("HttpOpenRequestW"), 1);
        assert_eq!(count_for("HttpSendRequestW"), 1);
        assert_eq!(count_for("InternetCloseHandle"), 3);

        drop(active_guard);
        assert_eq!(os_ext.wininet_ext.open_handle_count(), 0);
        assert_eq!(os_ext.wininet_ext.last_error(), 0);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn linux64_secur32_and_sspicli_resolve_thunks_and_invoke_offline_lifecycle() {
        use al_hle::win64_os_ext::secur32_ext::{SecHandle, NAME_DISPLAY, SEC_E_OK};

        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        struct ActiveEnvGuard;
        impl Drop for ActiveEnvGuard {
            fn drop(&mut self) {
                al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
                *ACTIVE_ENV
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            }
        }

        let secur32_syms = [
            "GetUserNameExA",
            "GetUserNameExW",
            "GetComputerObjectNameA",
            "GetComputerObjectNameW",
            "AcquireCredentialsHandleA",
            "AcquireCredentialsHandleW",
            "FreeCredentialsHandle",
            "InitializeSecurityContextA",
            "InitializeSecurityContextW",
            "DeleteSecurityContext",
            "QueryContextAttributesA",
            "QueryContextAttributesW",
            "EnumerateSecurityPackagesA",
            "EnumerateSecurityPackagesW",
            "QuerySecurityPackageInfoA",
            "QuerySecurityPackageInfoW",
            "FreeContextBuffer",
        ];

        // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and resolves all secur32/sspicli exports.
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }
        for dll in ["secur32.dll", "sspicli.dll"] {
            for sym in secur32_syms {
                assert!(
                    seen.contains(&(dll, sym)),
                    "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
                );
                assert_ne!(
                    hle_target_addr_for_symbol(dll, sym).unwrap_or(0),
                    0,
                    "expected non-null target for {dll}!{sym}"
                );
            }
        }

        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
        for dll in ["secur32.dll", "sspicli.dll"] {
            assert!(
                synthetic_hmods.contains_key(dll),
                "missing {dll} in build_default_synthetic_hmods()"
            );
        }

        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "entry116-linux64-secur32-unit",
            "AnotherLayer",
            build_info().crate_version,
            detect_host_cpu_features(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
        let async_io = Arc::new(AsyncIoManager::new(
            Arc::clone(&next_handle),
            Arc::clone(&threading),
        ));
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let d3d12_com = D3D12ComBridge::new(
            caps,
            budget,
            None,
            Some(Arc::clone(&threading)),
            recorder.clone(),
        )
        .expect("d3d12 bridge");
        let dstorage_com = DStorageComBridge::new(
            Arc::clone(&vfs),
            Some(Arc::clone(&threading)),
            Some(Arc::clone(&d3d12_com)),
            recorder.clone(),
        );
        let input_runtime = Arc::new(InputRuntime::new());
        let audio_input_com = AudioInputComBridge::with_hardware_polling(
            recorder.clone(),
            Arc::clone(&input_runtime),
            false,
        );
        let peb = GuestPeb::new(
            0x1_4000_0000,
            r"T:\secur32_probe.exe",
            "secur32_probe.exe",
            PROCESS_HEAP_HANDLE,
        );
        let cmdline_a = Pin::new(b"secur32_probe.exe\0".to_vec().into_boxed_slice());
        let cmdline_w = Pin::new(to_wide_z("secur32_probe.exe").into_boxed_slice());
        let exe_c = Pin::new(b"secur32_probe.exe\0".to_vec().into_boxed_slice());
        let exe_w = Pin::new(to_wide_z("secur32_probe.exe").into_boxed_slice());
        let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
        let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
        let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
        let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
        let crt_data = build_crt_data(&CrtDataInit {
            cmdline_a: &cmdline_a,
            cmdline_w: &cmdline_w,
            exe_cstr: &exe_c,
            exe_wstr: &exe_w,
            argc: 1,
            argv_ptrs: &argv_ptrs,
            argv_w_ptrs: &argv_w_ptrs,
            env_ptrs_a: &env_ptrs_a,
            env_ptrs_w: &env_ptrs_w,
        });

        let env = Arc::new(LinuxExecEnv {
            recorder,
            live_gpu: false,
            guest_base: 0x1_4000_0000,
            guest_size: 0x4000,
            guest_entry_va: 0x1_4000_1000,
            guest_sections: Vec::new(),
            guest_exe_path: r"T:\secur32_probe.exe".to_owned(),
            peb,
            tls_template: None,
            tls_callback_vas: Vec::new(),
            cmdline_a,
            cmdline_w,
            _exe_w: exe_w,
            argv_cstrs: vec![exe_c],
            _argv_wstrs: Vec::new(),
            argv_ptrs: Mutex::new(argv_ptrs),
            argv_w_ptrs: Mutex::new(argv_w_ptrs),
            _env_cstrs: Vec::new(),
            _env_wstrs: Vec::new(),
            _env_ptrs_a: env_ptrs_a,
            _env_ptrs_w: env_ptrs_w,
            env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
            env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
            crt_data,
            next_handle,
            sys_services: Arc::new(SysServicesRuntime::new(
                Arc::new(AtomicU64::new(0x8000_0000)),
                Arc::clone(&threading),
            )),
            threading,
            async_io,
            vfs,
            sandbox_c_root: None,
            guest_cwd: Mutex::new("T:\\".to_owned()),
            windows: Arc::new(WindowRuntime::new()),
            winsock: Arc::new(WinsockSandbox::new()),
            d3d12_com,
            dstorage_com,
            audio_input_com,
            input_runtime,
            vmem_regions: Mutex::new(BTreeMap::new()),
            file_mappings: Mutex::new(BTreeMap::new()),
            mapped_views: Mutex::new(BTreeMap::new()),
            crt_fds: Mutex::new(BTreeMap::new()),
            crt_streams: Mutex::new(BTreeMap::new()),
            next_crt_fd: AtomicI32::new(3),
            next_luid_seq: AtomicU64::new(1),
            heap_allocs: (0..HEAP_ALLOC_SHARDS)
                .map(|_| Mutex::new(BTreeMap::new()))
                .collect(),
            custom_heaps: Mutex::new(BTreeSet::new()),
            files: Mutex::new(BTreeMap::new()),
            named_pipes: Mutex::new(BTreeMap::new()),
            named_pipe_names: Mutex::new(BTreeMap::new()),
            iocp_file_keys: Mutex::new(BTreeMap::new()),
            toolhelp_snapshots: Mutex::new(BTreeMap::new()),
            stack_guarantee: AtomicU32::new(0x2000),
            find_handles: Mutex::new(BTreeMap::new()),
            crit_secs: Mutex::new(BTreeMap::new()),
            window_classes: Mutex::new(BTreeMap::new()),
            atom_to_wndproc: Mutex::new(BTreeMap::new()),
            hwnd_procs: Mutex::new(BTreeMap::new()),
            window_long_ptrs: Mutex::new(BTreeMap::new()),
            dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
            getenv_cache: Mutex::new(BTreeMap::new()),
            tracked_hwnds: Mutex::new(Vec::new()),
            next_class_atom: AtomicU32::new(0xC001),
            suspended_threads: Mutex::new(BTreeMap::new()),
            thread_os_tids: Mutex::new(BTreeMap::new()),
            fiber_contexts: Mutex::new(BTreeMap::new()),
            named_semaphores: Mutex::new(BTreeMap::new()),
            next_tp_work: AtomicU64::new(0xC900_0001),
            tp_works: Mutex::new(BTreeMap::new()),
            terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
            active_workers: (Mutex::new(0), Condvar::new()),
            seh_dispatch: Arc::new(SehDispatcher::new()),
            hle_thunks: Mutex::new(BTreeMap::new()),
            synthetic_hmods: Mutex::new(synthetic_hmods),
            hmod_to_canonical: Mutex::new(hmod_to_canonical),
            loaded_guest_modules: Mutex::new(BTreeMap::new()),
            loading_guest_dlls: Mutex::new(BTreeSet::new()),
            guest_veh_handles: Mutex::new(Vec::new()),
            guest_onexit_callbacks: Mutex::new(Vec::new()),
            thread_local_atexit_cb: Mutex::new(0),
            guest_signal_handlers: Mutex::new(BTreeMap::new()),
            counters: Mutex::new(Vec::new()),
            rand_seed: AtomicU32::new(1),
            dynamic_load_library_calls: AtomicU64::new(0),
            dynamic_get_proc_address_calls: AtomicU64::new(0),
            guest_exited: AtomicBool::new(false),
            guest_exit_code: AtomicU32::new(0),
            exit_via: Mutex::new("EntryReturn".to_owned()),
        });

        let mut arena =
            ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
        {
            let mut thunks = env
                .hle_thunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
                let target = hle_target_addr_for(&env, dll, sym)
                    .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
                let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
                thunks.insert((dll.to_owned(), sym.to_owned()), addr);
            }
        }
        arena.finalize_rx().expect("finalize RX");

        let os_ext = al_hle::win64_os_ext::default_os_ext();
        os_ext.secur32_ext.reset();
        os_ext.attach_vfs(Arc::clone(&env.vfs));
        os_ext.attach_recorder(Arc::new(env.recorder.clone()));
        os_ext.attach_threading(Arc::clone(&env.threading));
        os_ext.attach_windows(Arc::clone(&env.windows));
        os_ext.attach_input(Arc::clone(&env.input_runtime));
        os_ext.attach_last_error_setter(Some(set_last_error));

        *ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
        let active_guard = ActiveEnvGuard;

        // 2. Verify resolve_runtime_export resolves every secur32.dll and sspicli.dll export to a non-null RX thunk.
        let hle_lookup = LinuxHleLookup { env: &env };
        let guests = env.snapshot_guest_export_records();
        for dll in ["secur32.dll", "sspicli.dll"] {
            for sym in secur32_syms {
                let resolved = resolve_runtime_export(
                    ExportLookupStart::SyntheticHle(dll),
                    &ForwardedSymbol::Name(sym.to_owned()),
                    &guests,
                    synthetic_hle_forwarders(),
                    &hle_lookup,
                )
                .unwrap_or_else(|e| panic!("resolve_runtime_export({dll}!{sym}) failed: {e:?}"));
                assert_eq!(resolved.hops(), 0);
                assert_ne!(resolved.address(), 0);
                assert_eq!(
                    Some(resolved.address()),
                    env.hle_thunk_exact_for(dll, sym),
                    "{dll}!{sym} should resolve to pre-emitted RX thunk"
                );
            }
        }

        // 3. LoadLibrary/GetModuleHandle/GetProcAddress and invoke GetUserNameExW + AcquireCredentialsHandleW -> FreeCredentialsHandle.
        unsafe {
            let h_secur32_load = hle_load_library_a(c"secur32.dll".as_ptr().cast());
            let h_secur32_get = hle_get_module_handle_a(c"secur32.dll".as_ptr().cast());
            assert!(!h_secur32_load.is_null());
            assert_eq!(h_secur32_load, h_secur32_get);

            let h_sspicli_load = hle_load_library_a(c"sspicli.dll".as_ptr().cast());
            let h_sspicli_get = hle_get_module_handle_a(c"sspicli.dll".as_ptr().cast());
            assert!(!h_sspicli_load.is_null());
            assert_eq!(h_sspicli_load, h_sspicli_get);
            assert_ne!(h_secur32_load, h_sspicli_load);

            for (dll, h_mod) in [
                ("secur32.dll", h_secur32_load),
                ("sspicli.dll", h_sspicli_load),
            ] {
                for sym in secur32_syms {
                    let sym_c = std::ffi::CString::new(sym).expect("CString");
                    let proc_ptr = hle_get_proc_address(h_mod, sym_c.as_ptr().cast());
                    assert!(
                        !proc_ptr.is_null(),
                        "GetProcAddress({dll}, {sym}) returned null"
                    );
                    assert_eq!(
                        Some(proc_ptr as usize as u64),
                        env.hle_thunk_exact_for(dll, sym)
                    );
                }
            }

            let p_get_user_w =
                hle_get_proc_address(h_secur32_load, c"GetUserNameExW".as_ptr().cast());
            let p_acq_cred_w =
                hle_get_proc_address(h_secur32_load, c"AcquireCredentialsHandleW".as_ptr().cast());
            let p_free_cred =
                hle_get_proc_address(h_secur32_load, c"FreeCredentialsHandle".as_ptr().cast());
            let p_sspicli_acq_cred_w =
                hle_get_proc_address(h_sspicli_load, c"AcquireCredentialsHandleW".as_ptr().cast());

            let f_get_user_w: unsafe extern "win64" fn(u32, *mut u16, *mut u32) -> u8 =
                std::mem::transmute(p_get_user_w);
            let f_acq_cred_w: unsafe extern "win64" fn(
                *const u16,
                *const u16,
                u32,
                *const c_void,
                *const c_void,
                *const c_void,
                *const c_void,
                *mut SecHandle,
                *mut i64,
            ) -> i32 = std::mem::transmute(p_acq_cred_w);
            let f_free_cred: unsafe extern "win64" fn(*const SecHandle) -> i32 =
                std::mem::transmute(p_free_cred);
            let f_sspicli_acq_cred_w: unsafe extern "win64" fn(
                *const u16,
                *const u16,
                u32,
                *const c_void,
                *const c_void,
                *const c_void,
                *const c_void,
                *mut SecHandle,
                *mut i64,
            ) -> i32 = std::mem::transmute(p_sspicli_acq_cred_w);

            let mut name_buf = [0u16; 64];
            let mut name_len = name_buf.len() as u32;
            assert_eq!(
                f_get_user_w(NAME_DISPLAY, name_buf.as_mut_ptr(), &raw mut name_len),
                1
            );
            assert_eq!(hle_get_last_error(), 0);
            let user = String::from_utf16_lossy(&name_buf[..name_len as usize]);
            assert_eq!(user, "AnotherLayerUser");
            assert_eq!(name_buf[name_len as usize], 0);

            let pkg_w = to_wide_z("Schannel");
            let mut cred = SecHandle::default();
            let mut expiry = 0i64;
            assert_eq!(
                f_acq_cred_w(
                    ptr::null(),
                    pkg_w.as_ptr(),
                    2,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &raw mut cred,
                    &raw mut expiry,
                ),
                SEC_E_OK
            );
            assert_eq!(expiry, i64::MAX);
            assert_eq!(os_ext.secur32_ext.open_cred_count(), 1);
            assert_eq!(f_free_cred(&raw const cred), SEC_E_OK);
            assert_eq!(os_ext.secur32_ext.open_cred_count(), 0);

            // Acquire one credential handle via sspicli.dll without freeing to confirm guard cleanup resets secur32_ext.
            let mut leaked_cred = SecHandle::default();
            assert_eq!(
                f_sspicli_acq_cred_w(
                    ptr::null(),
                    pkg_w.as_ptr(),
                    2,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &raw mut leaked_cred,
                    ptr::null_mut(),
                ),
                SEC_E_OK
            );
            assert_eq!(os_ext.secur32_ext.open_cred_count(), 1);
        }

        let counters = env
            .counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count_for = |dll: &str, sym: &str| -> u64 {
            counters
                .iter()
                .find(|c| c.dll_name == dll && c.symbol_name == sym)
                .map_or(0, |c| c.counter.load(Ordering::Relaxed))
        };
        assert_eq!(count_for("secur32.dll", "GetUserNameExW"), 1);
        assert_eq!(count_for("secur32.dll", "AcquireCredentialsHandleW"), 1);
        assert_eq!(count_for("secur32.dll", "FreeCredentialsHandle"), 1);
        assert_eq!(count_for("sspicli.dll", "AcquireCredentialsHandleW"), 1);

        drop(active_guard);
        assert_eq!(os_ext.secur32_ext.open_cred_count(), 0);
        assert_eq!(os_ext.secur32_ext.last_error(), 0);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn linux64_userenv_netapi32_and_dnsapi_resolve_thunks_and_invoke_offline_lifecycle() {
        use al_hle::win64_os_ext::userenv_net_ext::{
            DNS_ERROR_RCODE_NAME_ERROR, NERR_SUCCESS, NET_SETUP_WORKGROUP_NAME,
            SANDBOX_USER_PROFILE_DIR, SANDBOX_WORKGROUP_NAME,
        };

        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        struct ActiveEnvGuard;
        impl Drop for ActiveEnvGuard {
            fn drop(&mut self) {
                al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
                *ACTIVE_ENV
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            }
        }

        let userenv_syms = [
            "GetUserProfileDirectoryA",
            "GetUserProfileDirectoryW",
            "GetDefaultUserProfileDirectoryA",
            "GetDefaultUserProfileDirectoryW",
            "GetProfilesDirectoryA",
            "GetProfilesDirectoryW",
            "GetAllUsersProfileDirectoryA",
            "GetAllUsersProfileDirectoryW",
            "CreateEnvironmentBlock",
            "DestroyEnvironmentBlock",
        ];
        let netapi32_syms = [
            "NetApiBufferAllocate",
            "NetApiBufferFree",
            "NetGetJoinInformation",
            "NetWkstaGetInfo",
            "NetUserGetInfo",
        ];
        let dnsapi_syms = [
            "DnsQuery_A",
            "DnsQuery_W",
            "DnsQuery_UTF8",
            "DnsRecordListFree",
            "DnsFree",
            "DnsFlushResolverCache",
        ];

        // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and resolves all userenv/netapi32/dnsapi exports.
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }
        for (dll, syms) in [
            ("userenv.dll", &userenv_syms[..]),
            ("netapi32.dll", &netapi32_syms[..]),
            ("dnsapi.dll", &dnsapi_syms[..]),
        ] {
            for &sym in syms {
                assert!(
                    seen.contains(&(dll, sym)),
                    "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
                );
                assert_ne!(
                    hle_target_addr_for_symbol(dll, sym).unwrap_or(0),
                    0,
                    "expected non-null target for {dll}!{sym}"
                );
            }
        }

        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
        for dll in ["userenv.dll", "netapi32.dll", "dnsapi.dll"] {
            assert!(
                synthetic_hmods.contains_key(dll),
                "missing {dll} in build_default_synthetic_hmods()"
            );
        }

        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "entry120-linux64-userenv-net-unit",
            "AnotherLayer",
            build_info().crate_version,
            detect_host_cpu_features(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
        let async_io = Arc::new(AsyncIoManager::new(
            Arc::clone(&next_handle),
            Arc::clone(&threading),
        ));
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let d3d12_com = D3D12ComBridge::new(
            caps,
            budget,
            None,
            Some(Arc::clone(&threading)),
            recorder.clone(),
        )
        .expect("d3d12 bridge");
        let dstorage_com = DStorageComBridge::new(
            Arc::clone(&vfs),
            Some(Arc::clone(&threading)),
            Some(Arc::clone(&d3d12_com)),
            recorder.clone(),
        );
        let input_runtime = Arc::new(InputRuntime::new());
        let audio_input_com = AudioInputComBridge::with_hardware_polling(
            recorder.clone(),
            Arc::clone(&input_runtime),
            false,
        );
        let peb = GuestPeb::new(
            0x1_4000_0000,
            r"T:\userenv_net_probe.exe",
            "userenv_net_probe.exe",
            PROCESS_HEAP_HANDLE,
        );
        let cmdline_a = Pin::new(b"userenv_net_probe.exe\0".to_vec().into_boxed_slice());
        let cmdline_w = Pin::new(to_wide_z("userenv_net_probe.exe").into_boxed_slice());
        let exe_c = Pin::new(b"userenv_net_probe.exe\0".to_vec().into_boxed_slice());
        let exe_w = Pin::new(to_wide_z("userenv_net_probe.exe").into_boxed_slice());
        let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
        let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
        let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
        let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
        let crt_data = build_crt_data(&CrtDataInit {
            cmdline_a: &cmdline_a,
            cmdline_w: &cmdline_w,
            exe_cstr: &exe_c,
            exe_wstr: &exe_w,
            argc: 1,
            argv_ptrs: &argv_ptrs,
            argv_w_ptrs: &argv_w_ptrs,
            env_ptrs_a: &env_ptrs_a,
            env_ptrs_w: &env_ptrs_w,
        });

        let env = Arc::new(LinuxExecEnv {
            recorder,
            live_gpu: false,
            guest_base: 0x1_4000_0000,
            guest_size: 0x4000,
            guest_entry_va: 0x1_4000_1000,
            guest_sections: Vec::new(),
            guest_exe_path: r"T:\userenv_net_probe.exe".to_owned(),
            peb,
            tls_template: None,
            tls_callback_vas: Vec::new(),
            cmdline_a,
            cmdline_w,
            _exe_w: exe_w,
            argv_cstrs: vec![exe_c],
            _argv_wstrs: Vec::new(),
            argv_ptrs: Mutex::new(argv_ptrs),
            argv_w_ptrs: Mutex::new(argv_w_ptrs),
            _env_cstrs: Vec::new(),
            _env_wstrs: Vec::new(),
            _env_ptrs_a: env_ptrs_a,
            _env_ptrs_w: env_ptrs_w,
            env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
            env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
            crt_data,
            next_handle,
            sys_services: Arc::new(SysServicesRuntime::new(
                Arc::new(AtomicU64::new(0x8000_0000)),
                Arc::clone(&threading),
            )),
            threading,
            async_io,
            vfs,
            sandbox_c_root: None,
            guest_cwd: Mutex::new("T:\\".to_owned()),
            windows: Arc::new(WindowRuntime::new()),
            winsock: Arc::new(WinsockSandbox::new()),
            d3d12_com,
            dstorage_com,
            audio_input_com,
            input_runtime,
            vmem_regions: Mutex::new(BTreeMap::new()),
            file_mappings: Mutex::new(BTreeMap::new()),
            mapped_views: Mutex::new(BTreeMap::new()),
            crt_fds: Mutex::new(BTreeMap::new()),
            crt_streams: Mutex::new(BTreeMap::new()),
            next_crt_fd: AtomicI32::new(3),
            next_luid_seq: AtomicU64::new(1),
            heap_allocs: (0..HEAP_ALLOC_SHARDS)
                .map(|_| Mutex::new(BTreeMap::new()))
                .collect(),
            custom_heaps: Mutex::new(BTreeSet::new()),
            files: Mutex::new(BTreeMap::new()),
            named_pipes: Mutex::new(BTreeMap::new()),
            named_pipe_names: Mutex::new(BTreeMap::new()),
            iocp_file_keys: Mutex::new(BTreeMap::new()),
            toolhelp_snapshots: Mutex::new(BTreeMap::new()),
            stack_guarantee: AtomicU32::new(0x2000),
            find_handles: Mutex::new(BTreeMap::new()),
            crit_secs: Mutex::new(BTreeMap::new()),
            window_classes: Mutex::new(BTreeMap::new()),
            atom_to_wndproc: Mutex::new(BTreeMap::new()),
            hwnd_procs: Mutex::new(BTreeMap::new()),
            window_long_ptrs: Mutex::new(BTreeMap::new()),
            dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
            getenv_cache: Mutex::new(BTreeMap::new()),
            tracked_hwnds: Mutex::new(Vec::new()),
            next_class_atom: AtomicU32::new(0xC001),
            suspended_threads: Mutex::new(BTreeMap::new()),
            thread_os_tids: Mutex::new(BTreeMap::new()),
            fiber_contexts: Mutex::new(BTreeMap::new()),
            named_semaphores: Mutex::new(BTreeMap::new()),
            next_tp_work: AtomicU64::new(0xC900_0001),
            tp_works: Mutex::new(BTreeMap::new()),
            terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
            active_workers: (Mutex::new(0), Condvar::new()),
            seh_dispatch: Arc::new(SehDispatcher::new()),
            hle_thunks: Mutex::new(BTreeMap::new()),
            synthetic_hmods: Mutex::new(synthetic_hmods),
            hmod_to_canonical: Mutex::new(hmod_to_canonical),
            loaded_guest_modules: Mutex::new(BTreeMap::new()),
            loading_guest_dlls: Mutex::new(BTreeSet::new()),
            guest_veh_handles: Mutex::new(Vec::new()),
            guest_onexit_callbacks: Mutex::new(Vec::new()),
            thread_local_atexit_cb: Mutex::new(0),
            guest_signal_handlers: Mutex::new(BTreeMap::new()),
            counters: Mutex::new(Vec::new()),
            rand_seed: AtomicU32::new(1),
            dynamic_load_library_calls: AtomicU64::new(0),
            dynamic_get_proc_address_calls: AtomicU64::new(0),
            guest_exited: AtomicBool::new(false),
            guest_exit_code: AtomicU32::new(0),
            exit_via: Mutex::new("EntryReturn".to_owned()),
        });

        let mut arena =
            ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
        {
            let mut thunks = env
                .hle_thunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
                let target = hle_target_addr_for(&env, dll, sym)
                    .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
                let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
                thunks.insert((dll.to_owned(), sym.to_owned()), addr);
            }
        }
        arena.finalize_rx().expect("finalize RX");

        let os_ext = al_hle::win64_os_ext::default_os_ext();
        os_ext.userenv_net_ext.reset();
        os_ext.attach_vfs(Arc::clone(&env.vfs));
        os_ext.attach_recorder(Arc::new(env.recorder.clone()));
        os_ext.attach_threading(Arc::clone(&env.threading));
        os_ext.attach_windows(Arc::clone(&env.windows));
        os_ext.attach_input(Arc::clone(&env.input_runtime));
        os_ext.attach_last_error_setter(Some(set_last_error));

        *ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
        let active_guard = ActiveEnvGuard;

        // 2. Verify resolve_runtime_export resolves every userenv/netapi32/dnsapi export to a non-null RX thunk.
        let hle_lookup = LinuxHleLookup { env: &env };
        let guests = env.snapshot_guest_export_records();
        for (dll, syms) in [
            ("userenv.dll", &userenv_syms[..]),
            ("netapi32.dll", &netapi32_syms[..]),
            ("dnsapi.dll", &dnsapi_syms[..]),
        ] {
            for &sym in syms {
                let resolved = resolve_runtime_export(
                    ExportLookupStart::SyntheticHle(dll),
                    &ForwardedSymbol::Name(sym.to_owned()),
                    &guests,
                    synthetic_hle_forwarders(),
                    &hle_lookup,
                )
                .unwrap_or_else(|e| panic!("resolve_runtime_export({dll}!{sym}) failed: {e:?}"));
                assert_eq!(resolved.hops(), 0);
                assert_ne!(resolved.address(), 0);
                assert_eq!(
                    Some(resolved.address()),
                    env.hle_thunk_exact_for(dll, sym),
                    "{dll}!{sym} should resolve to pre-emitted RX thunk"
                );
            }
        }

        // 3. LoadLibrary/GetModuleHandle/GetProcAddress and invoke GetUserProfileDirectoryW, NetGetJoinInformation + NetApiBufferFree, and DnsQuery_W.
        unsafe {
            let h_userenv_load = hle_load_library_a(c"userenv.dll".as_ptr().cast());
            let h_userenv_get = hle_get_module_handle_a(c"userenv.dll".as_ptr().cast());
            assert!(!h_userenv_load.is_null());
            assert_eq!(h_userenv_load, h_userenv_get);

            let h_netapi32_load = hle_load_library_a(c"netapi32.dll".as_ptr().cast());
            let h_netapi32_get = hle_get_module_handle_a(c"netapi32.dll".as_ptr().cast());
            assert!(!h_netapi32_load.is_null());
            assert_eq!(h_netapi32_load, h_netapi32_get);

            let h_dnsapi_load = hle_load_library_a(c"dnsapi.dll".as_ptr().cast());
            let h_dnsapi_get = hle_get_module_handle_a(c"dnsapi.dll".as_ptr().cast());
            assert!(!h_dnsapi_load.is_null());
            assert_eq!(h_dnsapi_load, h_dnsapi_get);

            assert_ne!(h_userenv_load, h_netapi32_load);
            assert_ne!(h_userenv_load, h_dnsapi_load);
            assert_ne!(h_netapi32_load, h_dnsapi_load);

            for (dll, h_mod, syms) in [
                ("userenv.dll", h_userenv_load, &userenv_syms[..]),
                ("netapi32.dll", h_netapi32_load, &netapi32_syms[..]),
                ("dnsapi.dll", h_dnsapi_load, &dnsapi_syms[..]),
            ] {
                for &sym in syms {
                    let sym_c = std::ffi::CString::new(sym).expect("CString");
                    let proc_ptr = hle_get_proc_address(h_mod, sym_c.as_ptr().cast());
                    assert!(
                        !proc_ptr.is_null(),
                        "GetProcAddress({dll}, {sym}) returned null"
                    );
                    assert_eq!(
                        Some(proc_ptr as usize as u64),
                        env.hle_thunk_exact_for(dll, sym)
                    );
                }
            }

            let p_get_prof_w =
                hle_get_proc_address(h_userenv_load, c"GetUserProfileDirectoryW".as_ptr().cast());
            let p_net_join =
                hle_get_proc_address(h_netapi32_load, c"NetGetJoinInformation".as_ptr().cast());
            let p_net_free =
                hle_get_proc_address(h_netapi32_load, c"NetApiBufferFree".as_ptr().cast());
            let p_dns_query_w = hle_get_proc_address(h_dnsapi_load, c"DnsQuery_W".as_ptr().cast());

            let f_get_prof_w: unsafe extern "win64" fn(usize, *mut u16, *mut u32) -> i32 =
                std::mem::transmute(p_get_prof_w);
            let f_net_join: unsafe extern "win64" fn(*const u16, *mut *mut u16, *mut u32) -> u32 =
                std::mem::transmute(p_net_join);
            let f_net_free: unsafe extern "win64" fn(*mut c_void) -> u32 =
                std::mem::transmute(p_net_free);
            let f_dns_query_w: unsafe extern "win64" fn(
                *const u16,
                u16,
                u32,
                *mut c_void,
                *mut *mut c_void,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(p_dns_query_w);

            // userenv.dll!GetUserProfileDirectoryW
            let mut dir_buf = [0u16; 64];
            let mut dir_len = dir_buf.len() as u32;
            assert_eq!(f_get_prof_w(0, dir_buf.as_mut_ptr(), &raw mut dir_len), 1);
            assert_eq!(hle_get_last_error(), 0);
            let expected_len = SANDBOX_USER_PROFILE_DIR.encode_utf16().count() + 1;
            assert_eq!(dir_len as usize, expected_len);
            assert_eq!(dir_buf[expected_len - 1], 0);
            let profile_dir = String::from_utf16_lossy(&dir_buf[..expected_len - 1]);
            assert_eq!(profile_dir, SANDBOX_USER_PROFILE_DIR);

            // netapi32.dll!NetGetJoinInformation + NetApiBufferFree
            let mut join_name_ptr: *mut u16 = ptr::null_mut();
            let mut join_type = 0u32;
            assert_eq!(
                f_net_join(ptr::null(), &raw mut join_name_ptr, &raw mut join_type),
                NERR_SUCCESS
            );
            assert_eq!(join_type, NET_SETUP_WORKGROUP_NAME);
            assert!(!join_name_ptr.is_null());
            assert_eq!(os_ext.userenv_net_ext.tracked_net_buffer_count(), 1);
            let mut join_units = Vec::new();
            let mut idx = 0usize;
            loop {
                let u = ptr::read_unaligned(join_name_ptr.add(idx));
                if u == 0 {
                    break;
                }
                join_units.push(u);
                idx += 1;
            }
            assert_eq!(
                String::from_utf16_lossy(&join_units),
                SANDBOX_WORKGROUP_NAME
            );
            assert_eq!(f_net_free(join_name_ptr.cast()), NERR_SUCCESS);
            assert_eq!(os_ext.userenv_net_ext.tracked_net_buffer_count(), 0);

            // dnsapi.dll!DnsQuery_W (strictly offline failure + null results)
            let host_w = to_wide_z("example.com");
            let mut dns_results: *mut c_void = 0x1234usize as *mut c_void;
            assert_eq!(
                f_dns_query_w(
                    host_w.as_ptr(),
                    1, // DNS_TYPE_A
                    0,
                    ptr::null_mut(),
                    &raw mut dns_results,
                    ptr::null_mut(),
                ),
                DNS_ERROR_RCODE_NAME_ERROR
            );
            assert!(dns_results.is_null());

            // Allocate one join buffer without freeing to confirm guard cleanup resets userenv_net_ext.
            let mut leaked_join_ptr: *mut u16 = ptr::null_mut();
            assert_eq!(
                f_net_join(ptr::null(), &raw mut leaked_join_ptr, ptr::null_mut()),
                NERR_SUCCESS
            );
            assert!(!leaked_join_ptr.is_null());
            assert_eq!(os_ext.userenv_net_ext.tracked_net_buffer_count(), 1);
        }

        let counters = env
            .counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count_for = |dll: &str, sym: &str| -> u64 {
            counters
                .iter()
                .find(|c| c.dll_name == dll && c.symbol_name == sym)
                .map_or(0, |c| c.counter.load(Ordering::Relaxed))
        };
        assert_eq!(count_for("userenv.dll", "GetUserProfileDirectoryW"), 1);
        assert_eq!(count_for("netapi32.dll", "NetGetJoinInformation"), 2);
        assert_eq!(count_for("netapi32.dll", "NetApiBufferFree"), 1);
        assert_eq!(count_for("dnsapi.dll", "DnsQuery_W"), 1);

        drop(active_guard);
        assert_eq!(os_ext.userenv_net_ext.tracked_env_block_count(), 0);
        assert_eq!(os_ext.userenv_net_ext.tracked_net_buffer_count(), 0);
        assert_eq!(os_ext.userenv_net_ext.tracked_dns_buffer_count(), 0);
        assert_eq!(os_ext.userenv_net_ext.last_error(), 0);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn linux64_catalog_resolves_and_invokes_crypt32_ext_thunks() {
        use al_hle::win64_os_ext::crypt32_ext::{CRYPT_STRING_BASE64, CRYPT_STRING_NOCRLF};

        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        struct ActiveEnvGuard;
        impl Drop for ActiveEnvGuard {
            fn drop(&mut self) {
                al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
                *ACTIVE_ENV
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            }
        }

        let crypt32_ext_syms = [
            "CryptStringToBinaryA",
            "CryptStringToBinaryW",
            "CryptBinaryToStringW",
            "CertGetCertificateChain",
            "CertFreeCertificateChain",
            "CertVerifyCertificateChainPolicy",
            "CertGetNameStringA",
            "CertGetNameStringW",
            "CertFindCertificateInStore",
            "CertDuplicateCertificateContext",
            "CertCreateCertificateContext",
        ];
        let crypt32_all_syms = [
            "CertOpenSystemStoreA",
            "CertOpenSystemStoreW",
            "CertEnumCertificatesInStore",
            "CertGetCertificateContextProperty",
            "CertCloseStore",
            "CertFreeCertificateContext",
            "CryptProtectData",
            "CryptBinaryToStringA",
            "CryptStringToBinaryA",
            "CryptStringToBinaryW",
            "CryptBinaryToStringW",
            "CertGetCertificateChain",
            "CertFreeCertificateChain",
            "CertVerifyCertificateChainPolicy",
            "CertGetNameStringA",
            "CertGetNameStringW",
            "CertFindCertificateInStore",
            "CertDuplicateCertificateContext",
            "CertCreateCertificateContext",
        ];

        // 1. Verify PRE_EMIT_HLE_CATALOG has zero duplicates and resolves all crypt32 exports.
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }
        for sym in crypt32_all_syms {
            assert!(
                seen.contains(&("crypt32.dll", sym)),
                "missing (crypt32.dll, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert_ne!(
                hle_target_addr_for_symbol("crypt32.dll", sym).unwrap_or(0),
                0,
                "expected non-null target for crypt32.dll!{sym}"
            );
        }

        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
        assert!(
            synthetic_hmods.contains_key("crypt32.dll"),
            "missing crypt32.dll in build_default_synthetic_hmods()"
        );

        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "entry125-linux64-crypt32-unit",
            "AnotherLayer",
            build_info().crate_version,
            detect_host_cpu_features(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
        let async_io = Arc::new(AsyncIoManager::new(
            Arc::clone(&next_handle),
            Arc::clone(&threading),
        ));
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let d3d12_com = D3D12ComBridge::new(
            caps,
            budget,
            None,
            Some(Arc::clone(&threading)),
            recorder.clone(),
        )
        .expect("d3d12 bridge");
        let dstorage_com = DStorageComBridge::new(
            Arc::clone(&vfs),
            Some(Arc::clone(&threading)),
            Some(Arc::clone(&d3d12_com)),
            recorder.clone(),
        );
        let input_runtime = Arc::new(InputRuntime::new());
        let audio_input_com = AudioInputComBridge::with_hardware_polling(
            recorder.clone(),
            Arc::clone(&input_runtime),
            false,
        );
        let peb = GuestPeb::new(
            0x1_4000_0000,
            r"T:\crypt32_probe.exe",
            "crypt32_probe.exe",
            PROCESS_HEAP_HANDLE,
        );
        let cmdline_a = Pin::new(b"crypt32_probe.exe\0".to_vec().into_boxed_slice());
        let cmdline_w = Pin::new(to_wide_z("crypt32_probe.exe").into_boxed_slice());
        let exe_c = Pin::new(b"crypt32_probe.exe\0".to_vec().into_boxed_slice());
        let exe_w = Pin::new(to_wide_z("crypt32_probe.exe").into_boxed_slice());
        let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
        let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
        let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
        let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
        let crt_data = build_crt_data(&CrtDataInit {
            cmdline_a: &cmdline_a,
            cmdline_w: &cmdline_w,
            exe_cstr: &exe_c,
            exe_wstr: &exe_w,
            argc: 1,
            argv_ptrs: &argv_ptrs,
            argv_w_ptrs: &argv_w_ptrs,
            env_ptrs_a: &env_ptrs_a,
            env_ptrs_w: &env_ptrs_w,
        });

        let env = Arc::new(LinuxExecEnv {
            recorder,
            live_gpu: false,
            guest_base: 0x1_4000_0000,
            guest_size: 0x4000,
            guest_entry_va: 0x1_4000_1000,
            guest_sections: Vec::new(),
            guest_exe_path: r"T:\crypt32_probe.exe".to_owned(),
            peb,
            tls_template: None,
            tls_callback_vas: Vec::new(),
            cmdline_a,
            cmdline_w,
            _exe_w: exe_w,
            argv_cstrs: vec![exe_c],
            _argv_wstrs: Vec::new(),
            argv_ptrs: Mutex::new(argv_ptrs),
            argv_w_ptrs: Mutex::new(argv_w_ptrs),
            _env_cstrs: Vec::new(),
            _env_wstrs: Vec::new(),
            _env_ptrs_a: env_ptrs_a,
            _env_ptrs_w: env_ptrs_w,
            env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
            env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
            crt_data,
            next_handle,
            sys_services: Arc::new(SysServicesRuntime::new(
                Arc::new(AtomicU64::new(0x8000_0000)),
                Arc::clone(&threading),
            )),
            threading,
            async_io,
            vfs,
            sandbox_c_root: None,
            guest_cwd: Mutex::new("T:\\".to_owned()),
            windows: Arc::new(WindowRuntime::new()),
            winsock: Arc::new(WinsockSandbox::new()),
            d3d12_com,
            dstorage_com,
            audio_input_com,
            input_runtime,
            vmem_regions: Mutex::new(BTreeMap::new()),
            file_mappings: Mutex::new(BTreeMap::new()),
            mapped_views: Mutex::new(BTreeMap::new()),
            crt_fds: Mutex::new(BTreeMap::new()),
            crt_streams: Mutex::new(BTreeMap::new()),
            next_crt_fd: AtomicI32::new(3),
            next_luid_seq: AtomicU64::new(1),
            heap_allocs: (0..HEAP_ALLOC_SHARDS)
                .map(|_| Mutex::new(BTreeMap::new()))
                .collect(),
            custom_heaps: Mutex::new(BTreeSet::new()),
            files: Mutex::new(BTreeMap::new()),
            named_pipes: Mutex::new(BTreeMap::new()),
            named_pipe_names: Mutex::new(BTreeMap::new()),
            iocp_file_keys: Mutex::new(BTreeMap::new()),
            toolhelp_snapshots: Mutex::new(BTreeMap::new()),
            stack_guarantee: AtomicU32::new(0x2000),
            find_handles: Mutex::new(BTreeMap::new()),
            crit_secs: Mutex::new(BTreeMap::new()),
            window_classes: Mutex::new(BTreeMap::new()),
            atom_to_wndproc: Mutex::new(BTreeMap::new()),
            hwnd_procs: Mutex::new(BTreeMap::new()),
            window_long_ptrs: Mutex::new(BTreeMap::new()),
            dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
            getenv_cache: Mutex::new(BTreeMap::new()),
            tracked_hwnds: Mutex::new(Vec::new()),
            next_class_atom: AtomicU32::new(0xC001),
            suspended_threads: Mutex::new(BTreeMap::new()),
            thread_os_tids: Mutex::new(BTreeMap::new()),
            fiber_contexts: Mutex::new(BTreeMap::new()),
            named_semaphores: Mutex::new(BTreeMap::new()),
            next_tp_work: AtomicU64::new(0xC900_0001),
            tp_works: Mutex::new(BTreeMap::new()),
            terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
            active_workers: (Mutex::new(0), Condvar::new()),
            seh_dispatch: Arc::new(SehDispatcher::new()),
            hle_thunks: Mutex::new(BTreeMap::new()),
            synthetic_hmods: Mutex::new(synthetic_hmods),
            hmod_to_canonical: Mutex::new(hmod_to_canonical),
            loaded_guest_modules: Mutex::new(BTreeMap::new()),
            loading_guest_dlls: Mutex::new(BTreeSet::new()),
            guest_veh_handles: Mutex::new(Vec::new()),
            guest_onexit_callbacks: Mutex::new(Vec::new()),
            thread_local_atexit_cb: Mutex::new(0),
            guest_signal_handlers: Mutex::new(BTreeMap::new()),
            counters: Mutex::new(Vec::new()),
            rand_seed: AtomicU32::new(1),
            dynamic_load_library_calls: AtomicU64::new(0),
            dynamic_get_proc_address_calls: AtomicU64::new(0),
            guest_exited: AtomicBool::new(false),
            guest_exit_code: AtomicU32::new(0),
            exit_via: Mutex::new("EntryReturn".to_owned()),
        });

        let mut arena =
            ExecutableThunkArena::new((PRE_EMIT_HLE_CATALOG.len() + 8) * 48).expect("thunk arena");
        {
            let mut thunks = env
                .hle_thunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
                let target = hle_target_addr_for(&env, dll, sym)
                    .unwrap_or_else(|| panic!("missing hle_target_addr_for({dll}, {sym})"));
                let ctr = env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                let addr = emit_counter_tail_jump(&mut arena, ctr, target).expect("emit");
                thunks.insert((dll.to_owned(), sym.to_owned()), addr);
            }
        }
        arena.finalize_rx().expect("finalize RX");

        let os_ext = al_hle::win64_os_ext::default_os_ext();
        os_ext.attach_vfs(Arc::clone(&env.vfs));
        os_ext.attach_recorder(Arc::new(env.recorder.clone()));
        os_ext.attach_threading(Arc::clone(&env.threading));
        os_ext.attach_windows(Arc::clone(&env.windows));
        os_ext.attach_input(Arc::clone(&env.input_runtime));
        os_ext.attach_last_error_setter(Some(set_last_error));

        *ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
        let active_guard = ActiveEnvGuard;

        // 2. Verify resolve_runtime_export resolves every crypt32_ext export to a non-null RX thunk.
        let hle_lookup = LinuxHleLookup { env: &env };
        let guests = env.snapshot_guest_export_records();
        for sym in crypt32_ext_syms {
            let resolved = resolve_runtime_export(
                ExportLookupStart::SyntheticHle("crypt32.dll"),
                &ForwardedSymbol::Name(sym.to_owned()),
                &guests,
                synthetic_hle_forwarders(),
                &hle_lookup,
            )
            .unwrap_or_else(|e| panic!("resolve_runtime_export(crypt32.dll!{sym}) failed: {e:?}"));
            assert_eq!(resolved.hops(), 0);
            assert_ne!(resolved.address(), 0);
            assert_eq!(
                Some(resolved.address()),
                env.hle_thunk_exact_for("crypt32.dll", sym),
                "crypt32.dll!{sym} should resolve to pre-emitted RX thunk"
            );
        }

        // 3. LoadLibrary/GetProcAddress and invoke CryptBinaryToStringA / CryptStringToBinaryA Base64 roundtrip.
        unsafe {
            let h_crypt32 = hle_load_library_a(c"crypt32.dll".as_ptr().cast());
            assert!(!h_crypt32.is_null());
            assert_eq!(
                hle_get_module_handle_a(c"crypt32.dll".as_ptr().cast()),
                h_crypt32
            );

            for sym in crypt32_all_syms {
                let sym_c = std::ffi::CString::new(sym).expect("CString");
                let proc_ptr = hle_get_proc_address(h_crypt32, sym_c.as_ptr().cast());
                assert!(
                    !proc_ptr.is_null(),
                    "GetProcAddress(crypt32.dll, {sym}) returned null"
                );
                assert_eq!(
                    Some(proc_ptr as usize as u64),
                    env.hle_thunk_exact_for("crypt32.dll", sym)
                );
            }

            let p_bin_to_str_a =
                hle_get_proc_address(h_crypt32, c"CryptBinaryToStringA".as_ptr().cast());
            let p_str_to_bin_a =
                hle_get_proc_address(h_crypt32, c"CryptStringToBinaryA".as_ptr().cast());

            let f_bin_to_str_a: unsafe extern "win64" fn(
                *const u8,
                u32,
                u32,
                *mut u8,
                *mut u32,
            ) -> i32 = std::mem::transmute(p_bin_to_str_a);
            let f_str_to_bin_a: unsafe extern "win64" fn(
                *const u8,
                u32,
                u32,
                *mut u8,
                *mut u32,
                *mut u32,
                *mut u32,
            ) -> i32 = std::mem::transmute(p_str_to_bin_a);

            let payload = b"AnotherLayer-Entry125-Crypt32-Roundtrip!";
            let mut encoded_cap = 0u32;
            assert_eq!(
                f_bin_to_str_a(
                    payload.as_ptr(),
                    payload.len() as u32,
                    CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF,
                    ptr::null_mut(),
                    &raw mut encoded_cap,
                ),
                1
            );
            assert!(encoded_cap > 1);

            let mut encoded_buf = vec![0u8; encoded_cap as usize];
            let mut encoded_len = encoded_cap;
            assert_eq!(
                f_bin_to_str_a(
                    payload.as_ptr(),
                    payload.len() as u32,
                    CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF,
                    encoded_buf.as_mut_ptr(),
                    &raw mut encoded_len,
                ),
                1
            );
            assert_eq!(encoded_len + 1, encoded_cap);
            assert_eq!(encoded_buf[encoded_len as usize], 0);

            let mut decoded_len = 0u32;
            assert_eq!(
                f_str_to_bin_a(
                    encoded_buf.as_ptr(),
                    encoded_len,
                    CRYPT_STRING_BASE64,
                    ptr::null_mut(),
                    &raw mut decoded_len,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                1
            );
            assert_eq!(decoded_len as usize, payload.len());

            let mut decoded_buf = vec![0u8; decoded_len as usize];
            assert_eq!(
                f_str_to_bin_a(
                    encoded_buf.as_ptr(),
                    encoded_len,
                    CRYPT_STRING_BASE64,
                    decoded_buf.as_mut_ptr(),
                    &raw mut decoded_len,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                1
            );
            assert_eq!(decoded_buf.as_slice(), payload);
        }

        let counters = env
            .counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count_for = |sym: &str| -> u64 {
            counters
                .iter()
                .find(|c| c.dll_name == "crypt32.dll" && c.symbol_name == sym)
                .map_or(0, |c| c.counter.load(Ordering::Relaxed))
        };
        assert_eq!(count_for("CryptBinaryToStringA"), 2);
        assert_eq!(count_for("CryptStringToBinaryA"), 2);
        drop(active_guard);
    }

    #[test]
    fn init_security_cookie_if_default_handles_default_custom_unused_readonly_and_oob() {
        use al_loader::load_config::{
            IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, IMAGE_GUARD_SECURITY_COOKIE_UNUSED,
        };
        use al_loader::{
            CoffHeader, DataDirectory, OptionalHeader64, SectionHeader, IMAGE_DOS_SIGNATURE,
            IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
        };

        const IMG_BASE: u64 = 0x0000_0001_4000_0000;
        const RDATA_RVA: u32 = 0x1000;
        const DATA_RVA: u32 = 0x2000;
        const COMPLEMENT_SENTINEL: u64 = 0xFFFF_D466_D220_5DCD;

        let make_pe = |data_characteristics: u32| Pe64Image {
            e_lfanew: 0x80,
            coff: CoffHeader {
                machine: IMAGE_FILE_MACHINE_AMD64,
                number_of_sections: 2,
                time_date_stamp: 0x1234_5678,
                pointer_to_symbol_table: 0,
                number_of_symbols: 0,
                size_of_optional_header: 240,
                characteristics: 0x0022,
            },
            optional: OptionalHeader64 {
                magic: IMAGE_NT_OPTIONAL_HDR64_MAGIC,
                major_linker_version: 14,
                minor_linker_version: 0,
                size_of_code: 0x200,
                address_of_entry_point: 0x1000,
                image_base: IMG_BASE,
                section_alignment: 0x1000,
                file_alignment: 0x200,
                size_of_image: 0x3000,
                size_of_headers: 0x400,
                subsystem: 3,
                dll_characteristics: 0,
                number_of_rva_and_sizes: 16,
                data_directories: vec![DataDirectory::default(); 16],
            },
            sections: vec![
                SectionHeader {
                    name: ".rdata".to_owned(),
                    virtual_size: 0x200,
                    virtual_address: RDATA_RVA,
                    size_of_raw_data: 0x200,
                    pointer_to_raw_data: 0x400,
                    characteristics: 0x4000_0040, // MEM_READ
                },
                SectionHeader {
                    name: ".data".to_owned(),
                    virtual_size: 0x200,
                    virtual_address: DATA_RVA,
                    size_of_raw_data: 0x200,
                    pointer_to_raw_data: 0x600,
                    characteristics: data_characteristics,
                },
            ],
            imports: Vec::new(),
            delay_imports: Vec::new(),
        };

        let make_lc = |cookie_rva: u64, guard_flags: Option<u32>| LoadConfig64 {
            size: 152,
            time_date_stamp: 0,
            major_version: 0,
            minor_version: 0,
            global_flags_clear: 0,
            global_flags_set: 0,
            critical_section_default_timeout: 0,
            decommit_free_block_threshold: 0,
            decommit_total_free_threshold: 0,
            lock_prefix_table: 0,
            maximum_allocation_size: 0,
            virtual_memory_threshold: 0,
            process_affinity_mask: 0,
            process_heap_flags: None,
            csd_version: None,
            dependent_load_flags: None,
            edit_list: None,
            security_cookie: Some(IMG_BASE + cookie_rva),
            se_handler_table: None,
            se_handler_count: None,
            guard_cf_check_function_pointer: None,
            guard_cf_dispatch_function_pointer: None,
            guard_cf_function_table: None,
            guard_cf_function_count: None,
            guard_flags,
            code_integrity: None,
            guard_address_taken_iat_entry_table: None,
            guard_address_taken_iat_entry_count: None,
            guard_long_jump_target_table: None,
            guard_long_jump_target_count: None,
            dynamic_value_reloc_table: None,
            chpe_metadata_pointer: None,
            guard_rf_failure_routine: None,
            guard_rf_failure_routine_function_pointer: None,
            dynamic_value_reloc_table_offset: None,
            dynamic_value_reloc_table_section: None,
            reserved2: None,
            guard_rf_verify_stack_pointer_function_pointer: None,
            hot_patch_table_offset: None,
            reserved3: None,
            enclave_configuration_pointer: None,
            volatile_metadata_pointer: None,
            guard_eh_continuation_table: None,
            guard_eh_continuation_count: None,
            guard_xfg_check_function_pointer: None,
            guard_xfg_dispatch_function_pointer: None,
            guard_xfg_table_dispatch_function_pointer: None,
            cast_guard_os_determined_failure_mode: None,
            guard_memcpy_function_pointer: None,
            uma_function_pointers: None,
        };

        let read_slot = |buf: &[u8], rva: usize| -> u64 {
            u64::from_le_bytes(buf[rva..rva + 8].try_into().unwrap())
        };
        let write_slot = |buf: &mut [u8], rva: usize, val: u64| {
            buf[rva..rva + 8].copy_from_slice(&val.to_le_bytes());
        };

        let pe_rw = make_pe(0xC000_0040); // MEM_READ | MEM_WRITE
        let lc_rw = make_lc(u64::from(DATA_RVA + 0x20), Some(0));

        // 1. Replaces DEFAULT_SECURITY_COOKIE_64 with non-zero, non-default, 48-bit masked cookie
        //    and leaves adjacent complement slot untouched.
        let mut mapped = vec![0u8; 0x3000];
        write_slot(
            &mut mapped,
            (DATA_RVA + 0x20) as usize,
            DEFAULT_SECURITY_COOKIE_64,
        );
        write_slot(&mut mapped, (DATA_RVA + 0x28) as usize, COMPLEMENT_SENTINEL);
        let written =
            init_security_cookie_if_default(&pe_rw, &lc_rw, &mut mapped, 0x7FFF_0000_0000)
                .expect("default cookie should be initialized");
        assert_ne!(written, 0);
        assert_ne!(written, DEFAULT_SECURITY_COOKIE_64);
        assert_eq!(written & !SECURITY_COOKIE_MASK_48, 0);
        assert_eq!(read_slot(&mapped, (DATA_RVA + 0x20) as usize), written);
        assert_eq!(
            read_slot(&mapped, (DATA_RVA + 0x28) as usize),
            COMPLEMENT_SENTINEL
        );

        // 2. Replaces 0 sentinel in writable section as well.
        let mut mapped_zero = vec![0u8; 0x3000];
        let written_zero =
            init_security_cookie_if_default(&pe_rw, &lc_rw, &mut mapped_zero, 0x7FFF_0000_0000)
                .expect("zero cookie should be initialized");
        assert_ne!(written_zero, 0);
        assert_ne!(written_zero, DEFAULT_SECURITY_COOKIE_64);
        assert_eq!(written_zero & !SECURITY_COOKIE_MASK_48, 0);
        assert_eq!(
            read_slot(&mapped_zero, (DATA_RVA + 0x20) as usize),
            written_zero
        );

        // 3. Leaves already-customized cookie untouched.
        const CUSTOM_COOKIE: u64 = 0x0000_1234_5678_9ABC;
        let mut mapped_custom = vec![0u8; 0x3000];
        write_slot(
            &mut mapped_custom,
            (DATA_RVA + 0x20) as usize,
            CUSTOM_COOKIE,
        );
        assert_eq!(
            init_security_cookie_if_default(&pe_rw, &lc_rw, &mut mapped_custom, 0x7FFF_0000_0000),
            None
        );
        assert_eq!(
            read_slot(&mapped_custom, (DATA_RVA + 0x20) as usize),
            CUSTOM_COOKIE
        );

        // 4. Respects IMAGE_GUARD_SECURITY_COOKIE_UNUSED.
        let lc_unused = make_lc(
            u64::from(DATA_RVA + 0x20),
            Some(IMAGE_GUARD_SECURITY_COOKIE_UNUSED),
        );
        let mut mapped_unused = vec![0u8; 0x3000];
        write_slot(
            &mut mapped_unused,
            (DATA_RVA + 0x20) as usize,
            DEFAULT_SECURITY_COOKIE_64,
        );
        assert_eq!(
            init_security_cookie_if_default(
                &pe_rw,
                &lc_unused,
                &mut mapped_unused,
                0x7FFF_0000_0000
            ),
            None
        );
        assert_eq!(
            read_slot(&mapped_unused, (DATA_RVA + 0x20) as usize),
            DEFAULT_SECURITY_COOKIE_64
        );

        // 5. Skips safely if slot is in a read-only section.
        let lc_ro = make_lc(u64::from(RDATA_RVA + 0x40), Some(0));
        let mut mapped_ro = vec![0u8; 0x3000];
        write_slot(
            &mut mapped_ro,
            (RDATA_RVA + 0x40) as usize,
            DEFAULT_SECURITY_COOKIE_64,
        );
        assert_eq!(
            init_security_cookie_if_default(&pe_rw, &lc_ro, &mut mapped_ro, 0x7FFF_0000_0000),
            None
        );
        assert_eq!(
            read_slot(&mapped_ro, (RDATA_RVA + 0x40) as usize),
            DEFAULT_SECURITY_COOKIE_64
        );

        // 6. Skips safely if slot is out of bounds.
        let lc_oob = make_lc(0x4000, Some(0));
        assert_eq!(
            init_security_cookie_if_default(&pe_rw, &lc_oob, &mut mapped_ro, 0x7FFF_0000_0000),
            None
        );

        // 7. End-to-end MappedPe64Image + parse_load_config via init_pe64_security_cookie.
        let mut raw_pe = vec![0u8; 0x800];
        let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
        };
        let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        write_u16(&mut raw_pe, 0, IMAGE_DOS_SIGNATURE);
        write_u32(&mut raw_pe, 0x3C, 0x80);
        write_u32(&mut raw_pe, 0x80, IMAGE_NT_SIGNATURE);
        let coff = 0x84;
        write_u16(&mut raw_pe, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut raw_pe, coff + 2, 2);
        write_u16(&mut raw_pe, coff + 16, 240);
        write_u16(&mut raw_pe, coff + 18, 0x0022);
        let opt = coff + 20;
        write_u16(&mut raw_pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut raw_pe, opt + 16, 0x1000);
        write_u64(&mut raw_pe, opt + 24, IMG_BASE);
        write_u32(&mut raw_pe, opt + 32, 0x1000);
        write_u32(&mut raw_pe, opt + 36, 0x200);
        write_u32(&mut raw_pe, opt + 56, 0x3000);
        write_u32(&mut raw_pe, opt + 60, 0x400);
        write_u16(&mut raw_pe, opt + 68, 3);
        write_u32(&mut raw_pe, opt + 108, 16);
        let dd_off = opt + 112 + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * 8;
        write_u32(&mut raw_pe, dd_off, RDATA_RVA);
        write_u32(&mut raw_pe, dd_off + 4, 152);
        let sec0 = opt + 240;
        raw_pe[sec0..sec0 + 6].copy_from_slice(b".rdata");
        write_u32(&mut raw_pe, sec0 + 8, 0x200);
        write_u32(&mut raw_pe, sec0 + 12, RDATA_RVA);
        write_u32(&mut raw_pe, sec0 + 16, 0x200);
        write_u32(&mut raw_pe, sec0 + 20, 0x400);
        write_u32(&mut raw_pe, sec0 + 36, 0x4000_0040);
        let sec1 = sec0 + 40;
        raw_pe[sec1..sec1 + 5].copy_from_slice(b".data");
        write_u32(&mut raw_pe, sec1 + 8, 0x200);
        write_u32(&mut raw_pe, sec1 + 12, DATA_RVA);
        write_u32(&mut raw_pe, sec1 + 16, 0x200);
        write_u32(&mut raw_pe, sec1 + 20, 0x600);
        write_u32(&mut raw_pe, sec1 + 36, 0xC000_0040);
        // LoadConfig64 in .rdata (file offset 0x400)
        write_u32(&mut raw_pe, 0x400, 152);
        write_u64(
            &mut raw_pe,
            0x400 + 88,
            IMG_BASE + u64::from(DATA_RVA + 0x20),
        );
        write_u32(&mut raw_pe, 0x400 + 144, 0);
        // Cookie + complement in .data (file offset 0x600)
        write_u64(&mut raw_pe, 0x620, DEFAULT_SECURITY_COOKIE_64);
        write_u64(&mut raw_pe, 0x628, COMPLEMENT_SENTINEL);

        let pe_parsed = Pe64Image::parse(&raw_pe).expect("parse synthetic PE");
        let mut mapped_pe =
            MappedPe64Image::map_from_pe(&raw_pe, &pe_parsed, None).expect("map synthetic PE");
        let mapped_cookie =
            init_pe64_security_cookie(&pe_parsed, &raw_pe, &mut mapped_pe).expect("cookie init");
        assert_ne!(mapped_cookie, 0);
        assert_ne!(mapped_cookie, DEFAULT_SECURITY_COOKIE_64);
        assert_eq!(mapped_cookie & !SECURITY_COOKIE_MASK_48, 0);
        let mapped_slice = mapped_pe.as_slice();
        assert_eq!(
            read_slot(mapped_slice, (DATA_RVA + 0x20) as usize),
            mapped_cookie
        );
        assert_eq!(
            read_slot(mapped_slice, (DATA_RVA + 0x28) as usize),
            COMPLEMENT_SENTINEL
        );
    }

    #[test]
    fn sdl3_raylib_wgpu_100_catalog_has_zero_duplicates_and_resolves_all_exports() {
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }

        let required: &[(&str, &str)] = &[
            ("version.dll", "GetFileVersionInfoSizeA"),
            ("version.dll", "GetFileVersionInfoA"),
            ("version.dll", "VerQueryValueA"),
            ("setupapi.dll", "SetupDiGetClassDevsA"),
            ("setupapi.dll", "SetupDiGetDeviceInstanceIdA"),
            ("setupapi.dll", "CM_Locate_DevNodeA"),
            ("setupapi.dll", "CM_Get_Parent"),
            ("setupapi.dll", "CM_Get_Device_IDA"),
            ("imm32.dll", "ImmSetCompositionStringW"),
            ("imm32.dll", "ImmGetCandidateListW"),
            ("imm32.dll", "ImmGetCompositionFontW"),
            ("imm32.dll", "ImmGetIMEFileNameA"),
            ("ole32.dll", "CLSIDFromString"),
            ("oleaut32.dll", "SysFreeString"),
            ("shell32.dll", "DragFinish"),
            ("shell32.dll", "DragQueryPoint"),
            ("shell32.dll", "SHBrowseForFolderW"),
            ("shell32.dll", "SHGetPathFromIDListW"),
            ("gdi32.dll", "GetPixelFormat"),
            ("gdi32.dll", "DescribePixelFormat"),
            ("gdi32.dll", "CreateDCW"),
            ("gdi32.dll", "GetDeviceGammaRamp"),
            ("gdi32.dll", "SetDeviceGammaRamp"),
            ("gdi32.dll", "GetICMProfileW"),
            ("gdi32.dll", "GetTextMetricsW"),
            ("gdi32.dll", "GetTextExtentPoint32A"),
            ("gdi32.dll", "SetPixel"),
            ("kernel32.dll", "SetThreadExecutionState"),
            ("kernel32.dll", "SetEndOfFile"),
            ("kernel32.dll", "GetStringTypeW"),
            ("kernel32.dll", "ReadConsoleW"),
            ("kernel32.dll", "LCMapStringW"),
            ("kernel32.dll", "CompareStringW"),
            ("kernel32.dll", "CompareStringA"),
            ("kernel32.dll", "UnhandledExceptionFilter"),
            ("kernel32.dll", "SystemTimeToTzSpecificLocalTime"),
            ("kernel32.dll", "RtlPcToFileHeader"),
            ("kernel32.dll", "GetLocaleInfoA"),
            ("kernel32.dll", "GetSystemPowerStatus"),
            ("kernel32.dll", "GenerateConsoleCtrlEvent"),
            ("kernel32.dll", "IsWow64Process"),
            ("kernel32.dll", "MulDiv"),
            ("kernel32.dll", "FreeLibraryAndExitThread"),
            ("user32.dll", "BringWindowToTop"),
            ("user32.dll", "ChangeDisplaySettingsExW"),
            ("user32.dll", "ChangeWindowMessageFilterEx"),
            ("user32.dll", "CheckMenuItem"),
            ("user32.dll", "CreateIconFromResource"),
            ("user32.dll", "DeleteMenu"),
            ("user32.dll", "DestroyCursor"),
            ("user32.dll", "EnableMenuItem"),
            ("user32.dll", "EnableWindow"),
            ("user32.dll", "EnumClipboardFormats"),
            ("user32.dll", "EnumDisplayDevicesW"),
            ("user32.dll", "EnumDisplaySettingsExW"),
            ("user32.dll", "FlashWindow"),
            ("user32.dll", "GetActiveWindow"),
            ("user32.dll", "GetClassInfoExW"),
            ("user32.dll", "GetClassLongPtrW"),
            ("user32.dll", "GetClipCursor"),
            ("user32.dll", "GetClipboardFormatNameA"),
            ("user32.dll", "GetClipboardSequenceNumber"),
            ("user32.dll", "GetDesktopWindow"),
            ("user32.dll", "GetFocus"),
            ("user32.dll", "GetLayeredWindowAttributes"),
            ("user32.dll", "GetMenu"),
            ("user32.dll", "GetMessagePos"),
            ("user32.dll", "GetQueueStatus"),
            ("user32.dll", "GetWindowPlacement"),
            ("user32.dll", "InsertMenuW"),
            ("user32.dll", "IntersectRect"),
            ("user32.dll", "LoadImageW"),
            ("user32.dll", "MonitorFromPoint"),
            ("user32.dll", "OffsetRect"),
            ("user32.dll", "PtInRect"),
            ("user32.dll", "RegisterClipboardFormatW"),
            ("user32.dll", "RegisterWindowMessageA"),
            ("user32.dll", "RegisterWindowMessageW"),
            ("user32.dll", "SetActiveWindow"),
            ("user32.dll", "SetLayeredWindowAttributes"),
            ("user32.dll", "SetParent"),
            ("user32.dll", "SetRect"),
            ("user32.dll", "SetRectEmpty"),
            ("user32.dll", "SetWindowPlacement"),
            ("user32.dll", "SetWindowsHookExW"),
            ("user32.dll", "TrackPopupMenu"),
            ("user32.dll", "ValidateRect"),
            ("user32.dll", "WaitMessage"),
        ];
        assert_eq!(required.len(), 88);
        for &(dll, sym) in required {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert!(
                hle_target_addr_for_symbol(dll, sym).is_some(),
                "missing hle_target_addr_for_symbol({dll}, {sym})"
            );
        }
        assert_eq!(
            resolve_ordinal_symbol("OLEAUT32.dll", 6),
            Some("SysFreeString")
        );
    }

    #[test]
    fn alacritty_100_and_wintrust_imagehlp_catalog_has_zero_duplicates_and_resolves_all_exports() {
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }

        let required: &[(&str, &str)] = &[
            ("kernel32.dll", "GetProcessId"),
            ("kernel32.dll", "RegisterWaitForSingleObject"),
            ("kernel32.dll", "UnregisterWait"),
            ("kernel32.dll", "ReadDirectoryChangesW"),
            ("kernel32.dll", "WriteFileEx"),
            ("kernel32.dll", "GetWindowsDirectoryW"),
            ("kernel32.dll", "CreatePseudoConsole"),
            ("kernel32.dll", "ResizePseudoConsole"),
            ("kernel32.dll", "ClosePseudoConsole"),
            ("advapi32.dll", "RevertToSelf"),
            ("advapi32.dll", "ImpersonateAnonymousToken"),
            ("ntdll.dll", "NtOpenFile"),
            ("ntdll.dll", "NtCreateNamedPipeFile"),
            ("opengl32.dll", "wglShareLists"),
            ("opengl32.dll", "wglGetCurrentDC"),
            ("user32.dll", "GetClassNameW"),
            ("user32.dll", "RedrawWindow"),
            ("user32.dll", "MonitorFromRect"),
            ("user32.dll", "MapVirtualKeyExW"),
            ("user32.dll", "MsgWaitForMultipleObjectsEx"),
            ("user32.dll", "GetSystemMenu"),
            ("user32.dll", "InvalidateRgn"),
            ("imm32.dll", "ImmAssociateContextEx"),
            ("ucrtbase.dll", "_hypotf"),
            ("wintrust.dll", "WinVerifyTrust"),
            ("wintrust.dll", "WinVerifyTrustEx"),
            ("wintrust.dll", "WTHelperProvDataFromStateData"),
            ("wintrust.dll", "WTHelperGetProvSignerFromChain"),
            ("wintrust.dll", "WTHelperGetProvCertFromChain"),
            ("wintrust.dll", "CryptCATAdminAcquireContext"),
            ("wintrust.dll", "CryptCATAdminAcquireContext2"),
            ("wintrust.dll", "CryptCATAdminReleaseContext"),
            ("wintrust.dll", "CryptCATAdminEnumCatalogFromHash"),
            ("wintrust.dll", "CryptCATAdminReleaseCatalogContext"),
            ("wintrust.dll", "CryptCATCatalogInfoFromContext"),
            ("imagehlp.dll", "CheckSumMappedFile"),
            ("imagehlp.dll", "ImageNtHeader"),
            ("imagehlp.dll", "MakeSureDirectoryPathExists"),
        ];
        assert_eq!(required.len(), 38);
        for &(dll, sym) in required {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert!(
                hle_target_addr_for_symbol(dll, sym).is_some(),
                "missing hle_target_addr_for_symbol({dll}, {sym})"
            );
        }

        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
        for dll in ["wintrust.dll", "imagehlp.dll"] {
            let hmod = synthetic_hmods
                .get(dll)
                .copied()
                .unwrap_or_else(|| panic!("missing {dll} in build_default_synthetic_hmods()"));
            assert_eq!(hmod_to_canonical.get(&hmod).map(String::as_str), Some(dll));
        }

        // Invoke WinVerifyTrust -> 0x800B0100 (TRUST_E_NOSIGNATURE)
        let wvt_addr = hle_target_addr_for_symbol("wintrust.dll", "WinVerifyTrust")
            .expect("WinVerifyTrust target");
        let f_wvt: unsafe extern "win64" fn(*mut c_void, *mut [u8; 16], *mut c_void) -> i32 =
            unsafe { std::mem::transmute(wvt_addr as usize) };
        let mut action = [0u8; 16];
        let mut wvt_data = [0u8; 88];
        let wvt_status = unsafe {
            f_wvt(
                ptr::null_mut(),
                &raw mut action,
                wvt_data.as_mut_ptr().cast(),
            )
        };
        assert_eq!(wvt_status, 0x800B_0100u32 as i32);

        // Invoke GetProcessId((HANDLE)-1) -> non-zero PID
        let pid_addr = hle_target_addr_for_symbol("kernel32.dll", "GetProcessId")
            .expect("GetProcessId target");
        let f_get_pid: unsafe extern "win64" fn(*mut c_void) -> u32 =
            unsafe { std::mem::transmute(pid_addr as usize) };
        let pid = unsafe { f_get_pid((-1isize) as *mut c_void) };
        assert!(pid > 0, "expected non-zero GetProcessId(-1), got {pid}");
    }

    #[test]
    fn ucrt_cli_ext_ripgrep_jq_100_catalog_has_zero_duplicates_and_resolves_all_exports() {
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }

        let required: &[(&str, &str)] = &[
            ("kernel32.dll", "GetComputerNameExW"),
            ("ntdll.dll", "NtQueryVolumeInformationFile"),
            ("shlwapi.dll", "PathIsRelativeA"),
            ("ucrtbase.dll", "mbrtowc"),
            ("ucrtbase.dll", "mbsrtowcs"),
            ("ucrtbase.dll", "wcrtomb"),
            ("ucrtbase.dll", "__p__environ"),
            ("ucrtbase.dll", "__p__wenviron"),
            ("ucrtbase.dll", "_fullpath"),
            ("ucrtbase.dll", "_lock_file"),
            ("ucrtbase.dll", "_stat64"),
            ("ucrtbase.dll", "_unlock_file"),
            ("ucrtbase.dll", "_j0"),
            ("ucrtbase.dll", "_j1"),
            ("ucrtbase.dll", "_jn"),
            ("ucrtbase.dll", "_y0"),
            ("ucrtbase.dll", "_y1"),
            ("ucrtbase.dll", "_yn"),
            ("ucrtbase.dll", "acosh"),
            ("ucrtbase.dll", "asinh"),
            ("ucrtbase.dll", "atanh"),
            ("ucrtbase.dll", "erf"),
            ("ucrtbase.dll", "erfc"),
            ("ucrtbase.dll", "expm1"),
            ("ucrtbase.dll", "fdim"),
            ("ucrtbase.dll", "fmax"),
            ("ucrtbase.dll", "fmin"),
            ("ucrtbase.dll", "frexp"),
            ("ucrtbase.dll", "logb"),
            ("ucrtbase.dll", "modf"),
            ("ucrtbase.dll", "nearbyint"),
            ("ucrtbase.dll", "nextafter"),
            ("ucrtbase.dll", "remainder"),
            ("ucrtbase.dll", "tgamma"),
            ("ucrtbase.dll", "__intrinsic_setjmp"),
            ("ucrtbase.dll", "raise"),
            ("ucrtbase.dll", "__stdio_common_vfprintf"),
            ("ucrtbase.dll", "__stdio_common_vsprintf"),
            ("ucrtbase.dll", "_isatty"),
            ("ucrtbase.dll", "_setmode"),
            ("ucrtbase.dll", "clearerr"),
            ("ucrtbase.dll", "strspn"),
            ("ucrtbase.dll", "wcsnlen"),
            ("ucrtbase.dll", "__daylight"),
            ("ucrtbase.dll", "__timezone"),
            ("ucrtbase.dll", "__tzname"),
            ("ucrtbase.dll", "_localtime64_s"),
            ("ucrtbase.dll", "_mkgmtime64"),
            ("ucrtbase.dll", "_mktime64"),
            ("ucrtbase.dll", "rand_s"),
        ];
        assert_eq!(required.len(), 50);
        for &(dll, sym) in required {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            assert!(
                hle_target_addr_for_symbol(dll, sym).is_some(),
                "missing hle_target_addr_for_symbol({dll}, {sym})"
            );
        }
    }

    #[test]
    fn win64_f64_xmm0_return_and_xmm6_15_preserved_across_hle_thunks() {
        #[unsafe(naked)]
        unsafe extern "C" fn invoke_win64_f64_thunk(
            _thunk_addr: u64,
            _arg_bits: u64,
            _expected_xmm6_15: *const u128,
            _observed_xmm6_15: *mut u128,
        ) -> u64 {
            core::arch::naked_asm!(
                "push r12",
                "sub rsp, 0x20",
                "mov r12, rcx",
                "movdqu xmm6, [rdx + 0x00]",
                "movdqu xmm7, [rdx + 0x10]",
                "movdqu xmm8, [rdx + 0x20]",
                "movdqu xmm9, [rdx + 0x30]",
                "movdqu xmm10, [rdx + 0x40]",
                "movdqu xmm11, [rdx + 0x50]",
                "movdqu xmm12, [rdx + 0x60]",
                "movdqu xmm13, [rdx + 0x70]",
                "movdqu xmm14, [rdx + 0x80]",
                "movdqu xmm15, [rdx + 0x90]",
                "movq xmm0, rsi",
                "call rdi",
                "movdqu [r12 + 0x00], xmm6",
                "movdqu [r12 + 0x10], xmm7",
                "movdqu [r12 + 0x20], xmm8",
                "movdqu [r12 + 0x30], xmm9",
                "movdqu [r12 + 0x40], xmm10",
                "movdqu [r12 + 0x50], xmm11",
                "movdqu [r12 + 0x60], xmm12",
                "movdqu [r12 + 0x70], xmm13",
                "movdqu [r12 + 0x80], xmm14",
                "movdqu [r12 + 0x90], xmm15",
                "movq rax, xmm0",
                "add rsp, 0x20",
                "pop r12",
                "ret",
            );
        }

        let cases: &[(&str, f64, f64, f64)] = &[
            ("_j0", 0.0, 1.0, 1e-15),
            ("erf", 1.0, 0.842_700_792_949_714_9, 1e-12),
            ("_j0", 0.0, 1.0, 1e-15),
            ("_j1", 1.0, 0.440_050_585_744_933_55, 1e-12),
            ("_y0", 1.0, 0.088_256_964_215_676_94, 1e-12),
            ("erfc", 2.0, 0.004_677_734_981_047_266, 1e-12),
        ];

        let counters: Vec<AtomicU64> = (0..cases.len()).map(|_| AtomicU64::new(0)).collect();
        let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
        let mut thunk_addrs = Vec::with_capacity(cases.len());
        for (idx, &(sym, _, _, _)) in cases.iter().enumerate() {
            let target = hle_target_addr_for_symbol("ucrtbase.dll", sym).unwrap_or_else(|| {
                panic!("missing hle_target_addr_for_symbol(ucrtbase.dll, {sym})")
            });
            let addr = emit_counter_tail_jump(&mut arena, &raw const counters[idx], target)
                .expect("emit counter tail jump");
            thunk_addrs.push(addr);
        }
        arena.finalize_rx().expect("finalize RX");

        let expected_xmm: [u128; 10] = [
            0x1111_2222_3333_4444_5555_6666_7777_8886,
            0x1111_2222_3333_4444_5555_6666_7777_8887,
            0x1111_2222_3333_4444_5555_6666_7777_8888,
            0x1111_2222_3333_4444_5555_6666_7777_8889,
            0x1111_2222_3333_4444_5555_6666_7777_888A,
            0x1111_2222_3333_4444_5555_6666_7777_888B,
            0x1111_2222_3333_4444_5555_6666_7777_888C,
            0x1111_2222_3333_4444_5555_6666_7777_888D,
            0x1111_2222_3333_4444_5555_6666_7777_888E,
            0x1111_2222_3333_4444_5555_6666_7777_888F,
        ];

        for (idx, &(sym, arg, want, tol)) in cases.iter().enumerate() {
            let mut observed_xmm = [0u128; 10];
            let ret_bits = unsafe {
                invoke_win64_f64_thunk(
                    thunk_addrs[idx],
                    arg.to_bits(),
                    expected_xmm.as_ptr(),
                    observed_xmm.as_mut_ptr(),
                )
            };
            let got = f64::from_bits(ret_bits);
            assert!(
                (got - want).abs() <= tol,
                "{sym}({arg}) returned {got}, expected {want} (+/- {tol})"
            );
            assert_eq!(
                observed_xmm, expected_xmm,
                "XMM6..XMM15 clobbered across Win64 HLE thunk call to {sym}"
            );
            assert_eq!(counters[idx].load(Ordering::SeqCst), 1);

            let win64_fn: unsafe extern "win64" fn(f64) -> f64 =
                unsafe { std::mem::transmute(thunk_addrs[idx] as usize) };
            let got_direct = unsafe { win64_fn(arg) };
            assert!(
                (got_direct - want).abs() <= tol,
                "extern win64 {sym}({arg}) returned {got_direct}, expected {want}"
            );
            assert_eq!(counters[idx].load(Ordering::SeqCst), 2);
        }
    }

    #[test]
    fn entry139_cli_batch_hle_catalog_resolves_all_exports_and_thunks() {
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }

        let required: &[(&str, &str)] = &[
            ("vcruntime140.dll", "strstr"),
            ("ucrtbase.dll", "__stdio_common_vsscanf"),
            ("ucrtbase.dll", "fmaxf"),
            ("ucrtbase.dll", "fminf"),
            ("msvcrt.dll", "strtok"),
            ("ntdll.dll", "RtlPcToFileHeader"),
            ("advapi32.dll", "IsValidSid"),
            ("advapi32.dll", "GetSidIdentifierAuthority"),
            ("advapi32.dll", "EqualSid"),
            ("advapi32.dll", "IsWellKnownSid"),
            ("advapi32.dll", "ImpersonateSelf"),
            ("advapi32.dll", "OpenThreadToken"),
            ("advapi32.dll", "MapGenericMask"),
            ("advapi32.dll", "GetNamedSecurityInfoW"),
            ("advapi32.dll", "AccessCheck"),
            ("kernel32.dll", "GetConsoleCP"),
            ("kernel32.dll", "GetNumberOfConsoleInputEvents"),
            ("kernel32.dll", "ReadConsoleInputW"),
            ("kernel32.dll", "CreateConsoleScreenBuffer"),
            ("kernel32.dll", "SetConsoleActiveScreenBuffer"),
            ("kernel32.dll", "SetConsoleCursorPosition"),
            ("kernel32.dll", "SetConsoleCursorInfo"),
            ("kernel32.dll", "SetConsoleWindowInfo"),
            ("kernel32.dll", "FillConsoleOutputCharacterA"),
            ("kernel32.dll", "FillConsoleOutputAttribute"),
            ("kernel32.dll", "CompareObjectHandles"),
            ("kernel32.dll", "GetPhysicallyInstalledSystemMemory"),
            ("kernel32.dll", "HeapQueryInformation"),
            ("kernel32.dll", "VirtualLock"),
            ("kernel32.dll", "GetVolumeInformationByHandleW"),
            ("kernel32.dll", "GetUserDefaultLCID"),
            ("kernel32.dll", "IsValidLocale"),
            ("kernel32.dll", "EnumSystemLocalesW"),
            ("kernel32.dll", "LCMapStringEx"),
            ("rstrtmgr.dll", "RmStartSession"),
            ("rstrtmgr.dll", "RmRegisterResources"),
            ("rstrtmgr.dll", "RmGetList"),
            ("rstrtmgr.dll", "RmEndSession"),
            ("ws2_32.dll", "WSASocketW"),
            ("ws2_32.dll", "WSAPoll"),
        ];

        let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
        let counter = AtomicU64::new(0);
        for &(dll, sym) in required {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            let target = hle_target_addr_for_symbol(dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
            assert!(
                emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
                "failed to emit counter tail jump for {dll}!{sym}"
            );
        }
        arena.finalize_rx().expect("finalize RX");

        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
        let rm_hmod = synthetic_hmods
            .get("rstrtmgr.dll")
            .copied()
            .expect("missing rstrtmgr.dll in build_default_synthetic_hmods()");
        assert_eq!(
            hmod_to_canonical.get(&rm_hmod).map(String::as_str),
            Some("rstrtmgr.dll")
        );
    }

    #[test]
    fn ucrt_rtl_gen_random_systemfunction036_resolves_via_apiset_and_advapi32() {
        let target = hle_target_addr_for_symbol("advapi32.dll", "SystemFunction036")
            .expect("SystemFunction036 must resolve in advapi32.dll");
        assert!(
            PRE_EMIT_HLE_CATALOG.contains(&("advapi32.dll", "SystemFunction036")),
            "SystemFunction036 must be in PRE_EMIT_HLE_CATALOG"
        );
        let (synthetic_hmods, _) = build_default_synthetic_hmods();
        assert!(synthetic_hmods.contains_key("advapi32.dll"));
        assert_eq!(
            canonical_module_name("api-ms-win-security-systemfunctions-l1-1-0.dll"),
            "advapi32.dll"
        );

        let rtl_gen_random: unsafe extern "win64" fn(*mut u8, u32) -> u8 =
            unsafe { std::mem::transmute(target as usize) };
        let mut buf_a = [0u8; 16];
        let mut buf_b = [0u8; 16];
        unsafe {
            assert_eq!(rtl_gen_random(buf_a.as_mut_ptr(), 16), 1);
            assert_eq!(rtl_gen_random(buf_b.as_mut_ptr(), 16), 1);
        }
        assert!(buf_a.iter().any(|&b| b != 0));
        assert_ne!(buf_a, buf_b);
    }

    #[test]
    fn entry142_uv_hle_batch_catalog_resolves_all_29_exports_and_thunks() {
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }

        let required: &[(&str, &str)] = &[
            ("ntdll.dll", "NtCreateFile"),
            ("ntdll.dll", "NtDeviceIoControlFile"),
            ("ntdll.dll", "NtCancelIoFileEx"),
            ("advapi32.dll", "CredWriteW"),
            ("advapi32.dll", "CredReadW"),
            ("advapi32.dll", "CredDeleteW"),
            ("advapi32.dll", "CredFree"),
            ("advapi32.dll", "RegGetValueA"),
            ("advapi32.dll", "RegDeleteTreeW"),
            ("advapi32.dll", "RegCreateKeyTransactedW"),
            ("advapi32.dll", "RegOpenKeyTransactedW"),
            ("advapi32.dll", "LookupPrivilegeValueA"),
            ("kernel32.dll", "GetConsoleCursorInfo"),
            ("kernel32.dll", "LockFileEx"),
            ("kernel32.dll", "UnlockFile"),
            ("kernel32.dll", "SetFileCompletionNotificationModes"),
            ("kernel32.dll", "CreateHardLinkW"),
            ("kernel32.dll", "UnregisterWaitEx"),
            ("kernel32.dll", "GetBinaryTypeW"),
            ("user32.dll", "SendMessageTimeoutW"),
            ("cfgmgr32.dll", "CM_Get_Device_ID_List_SizeW"),
            ("cfgmgr32.dll", "CM_Get_Device_ID_ListW"),
            ("ws2_32.dll", "WSAIoctl"),
            ("ws2_32.dll", "WSASend"),
            ("crypt32.dll", "CertOpenStore"),
            ("crypt32.dll", "CertCreateCertificateChainEngine"),
            ("crypt32.dll", "CertFreeCertificateChainEngine"),
            ("crypt32.dll", "CertSetCertificateContextProperty"),
            ("crypt32.dll", "CertAddEncodedCertificateToStore"),
        ];

        let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
        let counter = AtomicU64::new(0);
        for &(dll, sym) in required {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            let target = hle_target_addr_for_symbol(dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
            assert!(
                emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
                "failed to emit counter tail jump for {dll}!{sym}"
            );
        }
        arena.finalize_rx().expect("finalize RX");

        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
        for dll in [
            "ntdll.dll",
            "advapi32.dll",
            "kernel32.dll",
            "user32.dll",
            "cfgmgr32.dll",
            "ws2_32.dll",
            "crypt32.dll",
        ] {
            let h = synthetic_hmods
                .get(dll)
                .copied()
                .unwrap_or_else(|| panic!("missing {dll} in build_default_synthetic_hmods()"));
            assert_eq!(hmod_to_canonical.get(&h).map(String::as_str), Some(dll));
        }
    }

    #[test]
    fn entry144_cli_batch2_hle_catalog_resolves_all_exports_and_thunks() {
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }

        let required: &[(&str, &str)] = &[
            ("kernel32.dll", "ScrollConsoleScreenBufferW"),
            ("kernel32.dll", "CreateJobObjectW"),
            ("kernel32.dll", "AssignProcessToJobObject"),
            ("kernel32.dll", "QueryInformationJobObject"),
            ("kernel32.dll", "CreateWaitableTimerA"),
            ("kernel32.dll", "GetErrorMode"),
            ("kernel32.dll", "SetProcessPriorityBoost"),
            ("kernel32.dll", "WerSetFlags"),
            ("kernel32.dll", "WerGetFlags"),
            ("kernel32.dll", "AddVectoredContinueHandler"),
            ("kernel32.dll", "RemoveVectoredContinueHandler"),
            ("kernel32.dll", "RaiseFailFastException"),
            ("ntdll.dll", "RtlAddVectoredContinueHandler"),
            ("ntdll.dll", "RtlRemoveVectoredContinueHandler"),
            ("ntdll.dll", "RtlGetCurrentPeb"),
            ("kernel32.dll", "Process32FirstW"),
            ("kernel32.dll", "Process32NextW"),
            ("kernel32.dll", "Process32First"),
            ("kernel32.dll", "Process32Next"),
            ("ws2_32.dll", "WSAEnumProtocolsW"),
            ("ws2_32.dll", "WSAEnumProtocolsA"),
            ("msvcrt.dll", "_XcptFilter"),
            ("msvcrt.dll", "_chmod"),
            ("msvcrt.dll", "_mkdir"),
            ("msvcrt.dll", "_utime64"),
            ("msvcrt.dll", "getchar"),
        ];

        let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
        let counter = AtomicU64::new(0);
        for &(dll, sym) in required {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            let target = hle_target_addr_for_symbol(dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
            assert!(
                emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
                "failed to emit counter tail jump for {dll}!{sym}"
            );
        }
        arena.finalize_rx().expect("finalize RX");
    }

    #[test]
    fn entry145_directory_handle_info_nt_query_and_worker_exit_unwind() {
        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _sig_lock = crate::linux_abi::LINUX_SIGNAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _teb = GuestTeb::install().expect("install GuestTeb");
        struct ActiveEnvGuard;
        impl Drop for ActiveEnvGuard {
            fn drop(&mut self) {
                al_hle::win64_os_ext::default_os_ext().detach_runtime_hooks();
                *ACTIVE_ENV
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            }
        }

        let dir = std::env::temp_dir().join(format!("al_entry145_dir_unit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("sub")).unwrap();
        fs::write(dir.join("in.ts"), b"console.log(42);\n").unwrap();
        fs::write(dir.join("math.ts"), b"export const x = 1;\n").unwrap();

        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "entry145-linux64-dir-and-exit-unit",
            "AnotherLayer",
            build_info().crate_version,
            detect_host_cpu_features(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
        let async_io = Arc::new(AsyncIoManager::new(
            Arc::clone(&next_handle),
            Arc::clone(&threading),
        ));
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
        vfs.mount_root("T:\\", &dir).expect("mount T:");
        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let d3d12_com = D3D12ComBridge::new(
            caps,
            budget,
            None,
            Some(Arc::clone(&threading)),
            recorder.clone(),
        )
        .expect("d3d12 bridge");
        let dstorage_com = DStorageComBridge::new(
            Arc::clone(&vfs),
            Some(Arc::clone(&threading)),
            Some(Arc::clone(&d3d12_com)),
            recorder.clone(),
        );
        let input_runtime = Arc::new(InputRuntime::new());
        let audio_input_com = AudioInputComBridge::with_hardware_polling(
            recorder.clone(),
            Arc::clone(&input_runtime),
            false,
        );
        let peb = GuestPeb::new(
            0x1_4000_0000,
            r"T:\entry145_probe.exe",
            "entry145_probe.exe",
            PROCESS_HEAP_HANDLE,
        );
        let cmdline_a = Pin::new(b"entry145_probe.exe\0".to_vec().into_boxed_slice());
        let cmdline_w = Pin::new(to_wide_z("entry145_probe.exe").into_boxed_slice());
        let exe_c = Pin::new(b"entry145_probe.exe\0".to_vec().into_boxed_slice());
        let exe_w = Pin::new(to_wide_z("entry145_probe.exe").into_boxed_slice());
        let argv_ptrs = Pin::new(vec![exe_c.as_ptr() as usize, 0].into_boxed_slice());
        let argv_w_ptrs = Pin::new(vec![exe_w.as_ptr() as usize, 0].into_boxed_slice());
        let env_ptrs_a = Pin::new(vec![0usize].into_boxed_slice());
        let env_ptrs_w = Pin::new(vec![0usize].into_boxed_slice());
        let crt_data = build_crt_data(&CrtDataInit {
            cmdline_a: &cmdline_a,
            cmdline_w: &cmdline_w,
            exe_cstr: &exe_c,
            exe_wstr: &exe_w,
            argc: 1,
            argv_ptrs: &argv_ptrs,
            argv_w_ptrs: &argv_w_ptrs,
            env_ptrs_a: &env_ptrs_a,
            env_ptrs_w: &env_ptrs_w,
        });

        let env = Arc::new(LinuxExecEnv {
            recorder,
            live_gpu: false,
            guest_base: 0x1_4000_0000,
            guest_size: 0x4000,
            guest_entry_va: 0x1_4000_1000,
            guest_sections: Vec::new(),
            guest_exe_path: r"T:\entry145_probe.exe".to_owned(),
            peb,
            tls_template: None,
            tls_callback_vas: Vec::new(),
            cmdline_a,
            cmdline_w,
            _exe_w: exe_w,
            argv_cstrs: vec![exe_c],
            _argv_wstrs: Vec::new(),
            argv_ptrs: Mutex::new(argv_ptrs),
            argv_w_ptrs: Mutex::new(argv_w_ptrs),
            _env_cstrs: Vec::new(),
            _env_wstrs: Vec::new(),
            _env_ptrs_a: env_ptrs_a,
            _env_ptrs_w: env_ptrs_w,
            env_block_a: Pin::new(vec![0u8].into_boxed_slice()),
            env_block_w: Pin::new(vec![0u16].into_boxed_slice()),
            crt_data,
            next_handle,
            sys_services: Arc::new(SysServicesRuntime::new(
                Arc::new(AtomicU64::new(0x8000_0000)),
                Arc::clone(&threading),
            )),
            threading: Arc::clone(&threading),
            async_io,
            vfs,
            sandbox_c_root: None,
            guest_cwd: Mutex::new("T:\\".to_owned()),
            windows: Arc::new(WindowRuntime::new()),
            winsock: Arc::new(WinsockSandbox::new()),
            d3d12_com,
            dstorage_com,
            audio_input_com,
            input_runtime,
            vmem_regions: Mutex::new(BTreeMap::new()),
            file_mappings: Mutex::new(BTreeMap::new()),
            mapped_views: Mutex::new(BTreeMap::new()),
            crt_fds: Mutex::new(BTreeMap::new()),
            crt_streams: Mutex::new(BTreeMap::new()),
            next_crt_fd: AtomicI32::new(3),
            next_luid_seq: AtomicU64::new(1),
            heap_allocs: (0..HEAP_ALLOC_SHARDS)
                .map(|_| Mutex::new(BTreeMap::new()))
                .collect(),
            custom_heaps: Mutex::new(BTreeSet::new()),
            files: Mutex::new(BTreeMap::new()),
            named_pipes: Mutex::new(BTreeMap::new()),
            named_pipe_names: Mutex::new(BTreeMap::new()),
            iocp_file_keys: Mutex::new(BTreeMap::new()),
            toolhelp_snapshots: Mutex::new(BTreeMap::new()),
            stack_guarantee: AtomicU32::new(0x2000),
            find_handles: Mutex::new(BTreeMap::new()),
            crit_secs: Mutex::new(BTreeMap::new()),
            window_classes: Mutex::new(BTreeMap::new()),
            atom_to_wndproc: Mutex::new(BTreeMap::new()),
            hwnd_procs: Mutex::new(BTreeMap::new()),
            window_long_ptrs: Mutex::new(BTreeMap::new()),
            dirty_paint_hwnds: Mutex::new(BTreeSet::new()),
            getenv_cache: Mutex::new(BTreeMap::new()),
            tracked_hwnds: Mutex::new(Vec::new()),
            next_class_atom: AtomicU32::new(0xC001),
            suspended_threads: Mutex::new(BTreeMap::new()),
            thread_os_tids: Mutex::new(BTreeMap::new()),
            fiber_contexts: Mutex::new(BTreeMap::new()),
            named_semaphores: Mutex::new(BTreeMap::new()),
            next_tp_work: AtomicU64::new(0xC900_0001),
            tp_works: Mutex::new(BTreeMap::new()),
            terminated_thread_exit_codes: Mutex::new(BTreeMap::new()),
            active_workers: (Mutex::new(0), Condvar::new()),
            seh_dispatch: Arc::new(SehDispatcher::new()),
            hle_thunks: Mutex::new(BTreeMap::new()),
            synthetic_hmods: Mutex::new(synthetic_hmods),
            hmod_to_canonical: Mutex::new(hmod_to_canonical),
            loaded_guest_modules: Mutex::new(BTreeMap::new()),
            loading_guest_dlls: Mutex::new(BTreeSet::new()),
            guest_veh_handles: Mutex::new(Vec::new()),
            guest_onexit_callbacks: Mutex::new(Vec::new()),
            thread_local_atexit_cb: Mutex::new(0),
            guest_signal_handlers: Mutex::new(BTreeMap::new()),
            counters: Mutex::new(Vec::new()),
            rand_seed: AtomicU32::new(1),
            dynamic_load_library_calls: AtomicU64::new(0),
            dynamic_get_proc_address_calls: AtomicU64::new(0),
            guest_exited: AtomicBool::new(false),
            guest_exit_code: AtomicU32::new(0),
            exit_via: Mutex::new("EntryReturn".to_owned()),
        });
        *ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&env));
        let _active_guard = ActiveEnvGuard;

        // 1. Open directory handle with FILE_FLAG_BACKUP_SEMANTICS + FILE_LIST_DIRECTORY and FILE_READ_ATTRIBUTES.
        let dot_w: Vec<u16> = ".\0".encode_utf16().collect();
        let h_dir = unsafe {
            hle_create_file_w(
                dot_w.as_ptr(),
                0x0001, // FILE_LIST_DIRECTORY
                7,
                ptr::null_mut(),
                3, // OPEN_EXISTING
                FILE_FLAG_BACKUP_SEMANTICS,
                ptr::null_mut(),
            )
        };
        assert_ne!(h_dir, INVALID_HANDLE_VAL);

        let h_attr_dir = unsafe {
            hle_create_file_w(
                dot_w.as_ptr(),
                0x0080, // FILE_READ_ATTRIBUTES
                7,
                ptr::null_mut(),
                3,
                FILE_FLAG_BACKUP_SEMANTICS,
                ptr::null_mut(),
            )
        };
        assert_ne!(h_attr_dir, INVALID_HANDLE_VAL);

        let mut file_id_info = [0u8; 24];
        assert_eq!(
            unsafe {
                hle_get_file_information_by_handle_ex(
                    h_attr_dir,
                    18, // FileIdInfo
                    file_id_info.as_mut_ptr(),
                    file_id_info.len() as u32,
                )
            },
            1
        );

        // 2. Small buffer returns ERROR_MORE_DATA (234) without advancing cursor.
        let mut tiny = [0u8; 32];
        assert_eq!(
            unsafe {
                hle_get_file_information_by_handle_ex(
                    h_dir,
                    10, // FileIdBothDirectoryInfo
                    tiny.as_mut_ptr(),
                    tiny.len() as u32,
                )
            },
            0
        );
        assert_eq!(get_last_error(), ERROR_MORE_DATA);

        // 3. Read all FileIdBothDirectoryInfo entries then expect ERROR_NO_MORE_FILES (18).
        let mut buf = vec![0u8; 4096];
        assert_eq!(
            unsafe {
                hle_get_file_information_by_handle_ex(h_dir, 10, buf.as_mut_ptr(), buf.len() as u32)
            },
            1
        );
        let mut names = Vec::new();
        let mut off = 0usize;
        loop {
            let next_off = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
            let name_len = u32::from_le_bytes(buf[off + 60..off + 64].try_into().unwrap()) as usize;
            let units: Vec<u16> = buf[off + 104..off + 104 + name_len]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            names.push(String::from_utf16(&units).unwrap());
            if next_off == 0 {
                break;
            }
            off += next_off;
        }
        assert_eq!(names, vec![".", "..", "in.ts", "math.ts", "sub"]);
        assert_eq!(
            unsafe {
                hle_get_file_information_by_handle_ex(h_dir, 10, buf.as_mut_ptr(), buf.len() as u32)
            },
            0
        );
        assert_eq!(get_last_error(), ERROR_NO_MORE_FILES);

        // 4. Restart via FileFullDirectoryRestartInfo (15) and verify FileNormalizedNameInfo (24).
        assert_eq!(
            unsafe {
                hle_get_file_information_by_handle_ex(
                    h_dir,
                    15, // FileFullDirectoryRestartInfo
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                )
            },
            1
        );
        let first_full_name_len = u32::from_le_bytes(buf[60..64].try_into().unwrap()) as usize;
        assert_eq!(first_full_name_len, 2); // "."
        assert_eq!(
            unsafe {
                hle_get_file_information_by_handle_ex(
                    h_dir,
                    24, // FileNormalizedNameInfo
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                )
            },
            1
        );

        // 5. NtQueryDirectoryFile with FileIdBothDirectoryInformation (37) + wildcard filter.
        let pat_w: Vec<u16> = "*.ts".encode_utf16().collect();
        #[repr(C)]
        struct UnicodeStr {
            len: u16,
            max_len: u16,
            _pad: u32,
            buf: *const u16,
        }
        let ustr = UnicodeStr {
            len: (pat_w.len() * 2) as u16,
            max_len: (pat_w.len() * 2) as u16,
            _pad: 0,
            buf: pat_w.as_ptr(),
        };
        let mut iosb = [0u64; 2];
        let st = unsafe {
            hle_nt_query_directory_file(
                h_dir,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut iosb,
                buf.as_mut_ptr(),
                buf.len() as u32,
                37, // FileIdBothDirectoryInformation
                1,  // ReturnSingleEntry
                (&raw const ustr).cast(),
                1, // RestartScan
            )
        };
        assert_eq!(st, STATUS_SUCCESS);
        assert!(iosb[1] > 104);
        let st2 = unsafe {
            hle_nt_query_directory_file(
                h_dir,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut iosb,
                buf.as_mut_ptr(),
                buf.len() as u32,
                37,
                1,
                (&raw const ustr).cast(),
                0,
            )
        };
        assert_eq!(st2, STATUS_SUCCESS);
        let st3 = unsafe {
            hle_nt_query_directory_file(
                h_dir,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut iosb,
                buf.as_mut_ptr(),
                buf.len() as u32,
                37,
                1,
                (&raw const ustr).cast(),
                0,
            )
        };
        assert_eq!(st3, STATUS_NO_MORE_FILES_NT);

        // 6. FindFirstFileExW on "." and FindExSearchLimitToDirectories.
        let mut find_data = [0u8; 592];
        let hf_dot = unsafe {
            hle_find_first_file_ex_w(
                dot_w.as_ptr(),
                1,
                find_data.as_mut_ptr(),
                0,
                ptr::null_mut(),
                0,
            )
        };
        assert_ne!(hf_dot, INVALID_HANDLE_VAL);
        assert_eq!(unsafe { hle_find_close(hf_dot) }, 1);

        let star_w: Vec<u16> = "*\0".encode_utf16().collect();
        let hf_dirs = unsafe {
            hle_find_first_file_ex_w(
                star_w.as_ptr(),
                1,
                find_data.as_mut_ptr(),
                1,
                ptr::null_mut(),
                0,
            )
        };
        assert_ne!(hf_dirs, INVALID_HANDLE_VAL);
        assert_eq!(unsafe { hle_find_close(hf_dirs) }, 1);

        // 7. Non-directory file handle returns error on directory info query.
        let file_w: Vec<u16> = "in.ts\0".encode_utf16().collect();
        let h_file = unsafe {
            hle_create_file_w(
                file_w.as_ptr(),
                0x8000_0000,
                7,
                ptr::null_mut(),
                3,
                0,
                ptr::null_mut(),
            )
        };
        assert_ne!(h_file, INVALID_HANDLE_VAL);
        assert_eq!(
            unsafe {
                hle_get_file_information_by_handle_ex(
                    h_file,
                    10,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                )
            },
            0
        );
        assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);

        assert_eq!(unsafe { hle_close_handle(h_file) }, 1);
        assert_eq!(unsafe { hle_close_handle(h_dir) }, 1);
        assert_eq!(unsafe { hle_close_handle(h_attr_dir) }, 1);

        // 8. Worker thread calling ExitProcess wakes main thread blocked in WaitForSingleObject(..., INFINITE).
        let ev_park = threading.create_event(true, false, &env.recorder);
        let worker_env = Arc::clone(&env);
        let worker_jh = std::thread::spawn(move || {
            let _guest_thread = GuestThreadGuard::enter(&worker_env.input_runtime, false);
            std::thread::sleep(Duration::from_millis(25));
            LinuxExecEnv::record_exit_and_clean_env(worker_env, 7, "WorkerExitProcess");
        });
        unsafe extern "win64" fn parked_wait_entry(ev_raw: u64) -> u32 {
            unsafe { hle_wait_for_single_object(ev_raw as usize as *mut c_void, al_hle::INFINITE) }
        }
        let outcome = unsafe {
            call_win64_with_exit_guard(parked_wait_entry as *const () as usize as u64, ev_park)
        };
        worker_jh.join().unwrap();
        assert_eq!(outcome, GuestCallOutcome::ExitedViaJump(7));
        assert!(env.guest_exited.load(Ordering::Acquire));
        assert_eq!(env.guest_exit_code.load(Ordering::Acquire), 7);

        // 9. VirtualAlloc(MEM_COMMIT) spanning two contiguous MEM_RESERVE regions commits all pages.
        let r1 =
            unsafe { hle_virtual_alloc(ptr::null_mut(), 0x1_0000, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!r1.is_null());
        let r2_addr = (r1 as usize + 0x1_0000) as *mut c_void;
        let r2 = unsafe { hle_virtual_alloc(r2_addr, 0x1_0000, MEM_RESERVE, PAGE_READWRITE) };
        if r2 == r2_addr {
            let cross_addr = (r1 as usize + 0xE000) as *mut c_void;
            let committed =
                unsafe { hle_virtual_alloc(cross_addr, 0x4000, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed, cross_addr);
            unsafe {
                ptr::write_volatile(committed.cast::<u64>(), 0xDEAD_BEEF_CAFE_BABEu64);
                ptr::write_volatile(
                    committed.cast::<u8>().add(0x3000).cast::<u64>(),
                    0x1234_5678u64,
                );
                assert_eq!(
                    ptr::read_volatile(committed.cast::<u8>().add(0x3000).cast::<u64>()),
                    0x1234_5678u64
                );
            }
            assert_eq!(
                unsafe { hle_virtual_free(cross_addr, 0x4000, MEM_DECOMMIT) },
                1
            );
            assert_eq!(unsafe { hle_virtual_free(r2, 0, MEM_RELEASE) }, 1);
        } else if !r2.is_null() {
            assert_eq!(unsafe { hle_virtual_free(r2, 0, MEM_RELEASE) }, 1);
        }
        assert_eq!(unsafe { hle_virtual_free(r1, 0, MEM_RELEASE) }, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn entry147_typst_starship_delta_lazygit_hle_catalog_resolves_all_exports_and_thunks() {
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }

        let required: &[(&str, &str)] = &[
            ("kernel32.dll", "GetTimeZoneInformationForYear"),
            ("kernel32.dll", "SetInformationJobObject"),
            ("kernel32.dll", "ExpandEnvironmentStringsW"),
            ("kernel32.dll", "VerifyVersionInfoA"),
            ("kernel32.dll", "UnlockFileEx"),
            ("kernel32.dll", "VirtualQueryEx"),
            ("kernel32.dll", "HeapCompact"),
            ("kernel32.dll", "GetSystemTimes"),
            ("kernel32.dll", "GetProcessIoCounters"),
            ("kernel32.dll", "ReadProcessMemory"),
            ("crypt32.dll", "CertAddCertificateContextToStore"),
            ("crypt32.dll", "CertDuplicateStore"),
            ("crypt32.dll", "CertDuplicateCertificateChain"),
            ("secur32.dll", "AcceptSecurityContext"),
            ("secur32.dll", "EncryptMessage"),
            ("secur32.dll", "DecryptMessage"),
            ("secur32.dll", "CompleteAuthToken"),
            ("secur32.dll", "LsaEnumerateLogonSessions"),
            ("secur32.dll", "LsaGetLogonSessionData"),
            ("secur32.dll", "LsaFreeReturnBuffer"),
            ("ws2_32.dll", "WSARecv"),
            ("ws2_32.dll", "WSADuplicateSocketW"),
            ("advapi32.dll", "GetUserNameW"),
            ("advapi32.dll", "CreateWellKnownSid"),
            ("advapi32.dll", "GetLengthSid"),
            ("advapi32.dll", "CopySid"),
            ("advapi32.dll", "LookupAccountSidW"),
            ("advapi32.dll", "DuplicateToken"),
            ("advapi32.dll", "DuplicateTokenEx"),
            ("advapi32.dll", "GetFileSecurityW"),
            ("advapi32.dll", "GetSecurityInfo"),
            ("advapi32.dll", "CryptAcquireContextA"),
            ("shlwapi.dll", "PathIsNetworkPathW"),
            ("setupapi.dll", "SetupDiEnumDeviceInterfaces"),
            ("setupapi.dll", "SetupDiGetDeviceInterfaceDetailW"),
            ("pdh.dll", "PdhOpenQueryA"),
            ("pdh.dll", "PdhOpenQueryW"),
            ("pdh.dll", "PdhCloseQuery"),
            ("pdh.dll", "PdhAddEnglishCounterW"),
            ("pdh.dll", "PdhRemoveCounter"),
            ("pdh.dll", "PdhCollectQueryData"),
            ("pdh.dll", "PdhGetFormattedCounterValue"),
            ("pdh.dll", "PdhEnumObjectsW"),
            ("psapi.dll", "GetModuleFileNameExW"),
            ("psapi.dll", "GetProcessMemoryInfo"),
            ("psapi.dll", "GetPerformanceInfo"),
            ("powrprof.dll", "CallNtPowerInformation"),
            ("iphlpapi.dll", "GetIfTable2"),
            ("iphlpapi.dll", "GetIfEntry2"),
            ("iphlpapi.dll", "FreeMibTable"),
            ("netapi32.dll", "NetUserEnum"),
            ("netapi32.dll", "NetUserGetLocalGroups"),
            ("ole32.dll", "CoInitializeSecurity"),
            ("ole32.dll", "CoSetProxyBlanket"),
            ("ntdll.dll", "RtlGetNtVersionNumbers"),
            ("ntdll.dll", "NtQuerySystemInformation"),
            ("ntdll.dll", "NtQueryInformationProcess"),
            ("vcruntime140.dll", "wcschr"),
            ("vcruntime140.dll", "memchr"),
            ("vcruntime140.dll", "strchr"),
            ("vcruntime140.dll", "strrchr"),
            ("ucrtbase.dll", "_wtoi64"),
            ("ucrtbase.dll", "_dsign"),
            ("ucrtbase.dll", "isupper"),
            ("ucrtbase.dll", "islower"),
            ("ucrtbase.dll", "ispunct"),
            ("ucrtbase.dll", "iscntrl"),
            ("ucrtbase.dll", "wcsncmp"),
            ("ucrtbase.dll", "_msize"),
            ("ucrtbase.dll", "_difftime64"),
            ("ucrtbase.dll", "_getdrive"),
            ("ucrtbase.dll", "_wchmod"),
            ("ucrtbase.dll", "_waccess"),
            ("ucrtbase.dll", "_chsize_s"),
            ("ucrtbase.dll", "__stdio_common_vsprintf_s"),
            ("ucrtbase.dll", "__stdio_common_vsnprintf_s"),
        ];

        let mut arena = ExecutableThunkArena::new(8192).expect("thunk arena");
        let counter = AtomicU64::new(0);
        for &(dll, sym) in required {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            let target = hle_target_addr_for_symbol(dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
            assert!(
                emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
                "failed to emit counter tail jump for {dll}!{sym}"
            );
        }
        arena.finalize_rx().expect("finalize RX");

        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
        for dll in ["pdh.dll", "powrprof.dll", "psapi.dll"] {
            let h = synthetic_hmods
                .get(dll)
                .copied()
                .unwrap_or_else(|| panic!("missing {dll} in build_default_synthetic_hmods()"));
            assert_eq!(hmod_to_canonical.get(&h).map(String::as_str), Some(dll));
        }

        // Verify PostExitTeardownGuard suppresses exit-jump unwinding during teardown
        assert!(!IN_POST_EXIT_TEARDOWN.with(std::cell::Cell::get));
        {
            let _g = PostExitTeardownGuard::enter();
            assert!(IN_POST_EXIT_TEARDOWN.with(std::cell::Cell::get));
        }
        assert!(!IN_POST_EXIT_TEARDOWN.with(std::cell::Cell::get));
    }

    #[test]
    fn entry149_wasmtime_btm_nushell_hle_catalog_resolves_all_exports_and_thunks() {
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }

        let symbols: &[(&str, &str)] = &[
            ("pdh.dll", "PdhCollectQueryDataEx"),
            ("kernel32.dll", "ReOpenFile"),
            ("kernel32.dll", "RtlAddFunctionTable"),
            ("kernel32.dll", "RtlDeleteFunctionTable"),
            ("kernel32.dll", "FindFirstVolumeW"),
            ("kernel32.dll", "FindNextVolumeW"),
            ("kernel32.dll", "FindVolumeClose"),
            ("kernel32.dll", "GetVolumeNameForVolumeMountPointW"),
            ("kernel32.dll", "GetVolumePathNamesForVolumeNameW"),
            ("kernel32.dll", "GetVolumePathNameW"),
            ("kernel32.dll", "GetDiskFreeSpaceW"),
            ("kernel32.dll", "GetPriorityClass"),
            ("kernel32.dll", "GetCompressedFileSizeW"),
            ("kernel32.dll", "GetLogicalProcessorInformation"),
            ("kernel32.dll", "GetUserPreferredUILanguages"),
            ("kernel32.dll", "DisconnectNamedPipe"),
            ("iphlpapi.dll", "GetTcpTable2"),
            ("advapi32.dll", "InitializeSecurityDescriptor"),
            ("advapi32.dll", "GetSecurityDescriptorControl"),
            ("advapi32.dll", "SetSecurityDescriptorControl"),
            ("advapi32.dll", "GetSecurityDescriptorOwner"),
            ("advapi32.dll", "SetSecurityDescriptorOwner"),
            ("advapi32.dll", "GetSecurityDescriptorGroup"),
            ("advapi32.dll", "SetSecurityDescriptorGroup"),
            ("advapi32.dll", "GetSecurityDescriptorDacl"),
            ("advapi32.dll", "SetSecurityDescriptorDacl"),
            ("advapi32.dll", "GetSecurityDescriptorSacl"),
            ("advapi32.dll", "SetSecurityDescriptorSacl"),
            ("advapi32.dll", "InitializeAcl"),
            ("advapi32.dll", "GetAclInformation"),
            ("advapi32.dll", "AddAce"),
            ("advapi32.dll", "GetAce"),
            ("advapi32.dll", "GetSidLengthRequired"),
            ("advapi32.dll", "ConvertSidToStringSidW"),
        ];
        let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
        let counter = AtomicU64::new(0);
        for &(dll, sym) in symbols {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            let target = hle_target_addr_for_symbol(dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
            assert!(
                emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
                "failed to emit counter tail jump for {dll}!{sym}"
            );
        }
        arena.finalize_rx().expect("finalize RX");

        let (synthetic_hmods, hmod_to_canonical) = build_default_synthetic_hmods();
        for dll in ["kernel32.dll", "advapi32.dll", "iphlpapi.dll", "pdh.dll"] {
            let h = synthetic_hmods
                .get(dll)
                .copied()
                .unwrap_or_else(|| panic!("missing {dll} in build_default_synthetic_hmods()"));
            assert_eq!(hmod_to_canonical.get(&h).map(String::as_str), Some(dll));
        }
    }

    #[test]
    fn cooperative_win64_fibers_switch_stacks_and_resume() {
        #[repr(C)]
        struct FiberTestArg {
            main_ctx: *mut FiberCpuContext,
            child_ctx: *mut FiberCpuContext,
            result: u64,
        }

        unsafe extern "win64" fn child_fiber_fn(param: *mut c_void) {
            let arg = &mut *param.cast::<FiberTestArg>();
            let mut local_val = 19u64;
            local_val += 23;
            arg.result = local_val;
            al_fiber_swap_context(arg.child_ctx, arg.main_ctx.cast_const());
        }

        let stack_size = 64 * 1024;
        let stack =
            LinuxVmMapping::map_with_prot_aligned(None, stack_size, 65_536, LinuxVmProt::ReadWrite)
                .expect("map fiber stack");
        let stack_top = stack.base_addr() + stack_size as u64;
        let rsp = stack_top - 8;
        unsafe { *(rsp as usize as *mut u64) = 0 };

        let mut main_ctx = FiberCpuContext::default();
        let mut child_ctx = FiberCpuContext {
            rsp,
            rdi: child_fiber_fn as *const () as usize as u64,
            rsi: 0,
            rip: al_fiber_trampoline_entry as *const () as usize as u64,
            ..FiberCpuContext::default()
        };
        let mut arg = FiberTestArg {
            main_ctx: &raw mut main_ctx,
            child_ctx: &raw mut child_ctx,
            result: 0,
        };
        child_ctx.rsi = (&raw mut arg) as usize as u64;

        unsafe {
            al_fiber_swap_context(&raw mut main_ctx, &raw const child_ctx);
        }
        assert_eq!(arg.result, 42);
    }

    #[test]
    fn entry153_cli_batch5_hle_catalog_resolves_all_exports_and_thunks() {
        let mut seen = BTreeSet::new();
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            assert!(
                seen.insert((dll, sym)),
                "duplicate PRE_EMIT_HLE_CATALOG entry: {dll}!{sym}"
            );
        }

        let symbols: &[(&str, &str)] = &[
            ("kernel32.dll", "TerminateJobObject"),
            ("ntdll.dll", "NtResumeProcess"),
            ("ntdll.dll", "NtSetInformationFile"),
            ("kernel32.dll", "DebugBreak"),
            ("kernel32.dll", "GetDateFormatW"),
            ("kernel32.dll", "GetTimeFormatW"),
            ("kernel32.dll", "FindFirstFileExA"),
            ("kernel32.dll", "SetFileAttributesA"),
            ("kernel32.dll", "WriteConsoleOutputA"),
            ("kernel32.dll", "GetActiveProcessorCount"),
            ("kernel32.dll", "CreateNamedPipeA"),
            ("kernel32.dll", "OpenSemaphoreA"),
            ("kernel32.dll", "CompareStringEx"),
            ("kernel32.dll", "CreateThreadpoolWork"),
            ("kernel32.dll", "SubmitThreadpoolWork"),
            ("kernel32.dll", "CloseThreadpoolWork"),
            ("kernel32.dll", "FreeLibraryWhenCallbackReturns"),
            ("kernel32.dll", "QueueUserWorkItem"),
            ("kernel32.dll", "WriteConsoleInputW"),
            ("kernel32.dll", "GetNamedPipeServerProcessId"),
            ("kernel32.dll", "GetNamedPipeClientProcessId"),
            ("kernel32.dll", "GetNamedPipeHandleStateA"),
            ("kernel32.dll", "GetCPInfoExW"),
            ("kernel32.dll", "GetVolumeInformationA"),
            ("kernel32.dll", "GetWindowsDirectoryA"),
            ("kernel32.dll", "RtlCaptureStackBackTrace"),
            ("kernel32.dll", "SearchPathA"),
            ("kernel32.dll", "CopyFileW"),
            ("kernel32.dll", "NeedCurrentDirectoryForExePathW"),
            ("kernel32.dll", "CancelSynchronousIo"),
            ("advapi32.dll", "CryptCreateHash"),
            ("advapi32.dll", "CryptHashData"),
            ("advapi32.dll", "CryptGetHashParam"),
            ("advapi32.dll", "CryptDestroyHash"),
            ("advapi32.dll", "RegEnumKeyW"),
            ("ws2_32.dll", "WSACreateEvent"),
            ("ws2_32.dll", "WSACloseEvent"),
            ("ws2_32.dll", "WSASetEvent"),
            ("ws2_32.dll", "WSAResetEvent"),
            ("ws2_32.dll", "WSAWaitForMultipleEvents"),
            ("ws2_32.dll", "WSAEventSelect"),
            ("ws2_32.dll", "WSAEnumNetworkEvents"),
            ("ws2_32.dll", "WSARecvFrom"),
            ("crypt32.dll", "PFXIsPFXBlob"),
            ("crypt32.dll", "PFXImportCertStore"),
            ("crypt32.dll", "CryptDecodeObjectEx"),
            ("crypt32.dll", "CertFindExtension"),
            ("crypt32.dll", "CryptQueryObject"),
            ("secur32.dll", "InitSecurityInterfaceW"),
            ("dbghelp.dll", "SymGetModuleBase64"),
            ("iphlpapi.dll", "if_nametoindex"),
            ("ole32.dll", "CreateBindCtx"),
            ("ole32.dll", "GetRunningObjectTable"),
            ("user32.dll", "CharPrevExA"),
            ("oleaut32.dll", "SafeArrayDestroy"),
        ];
        assert_eq!(symbols.len(), 55);
        let mut arena = ExecutableThunkArena::new(4096).expect("thunk arena");
        let counter = AtomicU64::new(0);
        for &(dll, sym) in symbols {
            assert!(
                seen.contains(&(dll, sym)),
                "missing ({dll}, {sym}) in PRE_EMIT_HLE_CATALOG"
            );
            let target = hle_target_addr_for_symbol(dll, sym)
                .unwrap_or_else(|| panic!("missing hle_target_addr_for_symbol({dll}, {sym})"));
            assert!(
                emit_counter_tail_jump(&mut arena, &raw const counter, target).is_ok(),
                "failed to emit counter tail jump for {dll}!{sym}"
            );
        }
        arena.finalize_rx().expect("finalize RX");
    }
}
