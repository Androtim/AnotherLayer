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
use crate::diagnostics::{
    access_kind_label, linux_signal_name, redact_and_sanitize_diagnostic, win64_exception_name,
    GuestFaultDiagnostic, MissingImportSummary, PdataFunctionRange,
};
#[cfg(test)]
use crate::export_forwarder::resolve_runtime_export;
use crate::export_forwarder::{
    build_synthetic_hle_forward_dirs, get_module_debug_id as extract_module_debug_id,
    resolve_runtime_export_detailed, ExportLookupStart, ExportResolveError,
    GuestModuleExportRecord, HleExportLookup, ModuleDebugId, ResolvedRuntimeExport,
};
use crate::linux_abi::{
    call_win64_with_exit_guard, chkstk_stub_addr, clear_guest_veh_handlers,
    clear_last_unhandled_fault, count_rwx_mappings_in_proc_maps, dispatch_guest_veh_pointers,
    exit_current_guest_thread, is_guard_page_armed, linux_mprotect_range, register_guard_pages,
    register_guest_unhandled_filter, register_guest_veh, take_last_unhandled_fault,
    unregister_guard_pages, unregister_guest_veh, GuestCallOutcome, GuestPeb, GuestSignalBridge,
    GuestStaticTlsTemplate, GuestTeb, LinuxVmMapping, LinuxVmProt, Win64ExceptionPointers,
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
use crate::seh_unwind_ex::{WIN64_EXCEPTION_RECORD_SIZE, WIN64_UNWIND_HISTORY_TABLE_SIZE};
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
    INVALID_SOCKET, SOCKET_ERROR, TLS_OUT_OF_INDEXES, WAIT_FAILED, WSAEINVAL,
};
use al_loader::debug_exports::{ExportDirectory, ForwardedSymbol, MAX_EXPORT_FORWARD_DEPTH};
use al_loader::delay_imports::DelayImportDescriptor as StrictDelayImportDescriptor;
use al_loader::load_config::{parse_load_config, LoadConfig64, DEFAULT_SECURITY_COOKIE_64};
use al_loader::{
    apply_base_relocations, canonical_module_name, find_delay_import_slot, normalize_dll_name,
    parse_base_relocations, parse_static_tls_from_mapped, rewrite_amd_isa_in_mapped_image,
    scan_pdata_amd_isa, DelayImportDescriptor, DelayImportResolution, ImportSymbol, Pe64Image,
    TlsSlotManager,
};
use al_rhi::{
    linux_virtual_hwnd_cursor_pos, register_linux_virtual_hwnd, resolve_cache_root,
    unregister_linux_virtual_hwnd, update_linux_virtual_hwnd_title, GraphicsDevice,
    VirtualWindowEvent, VulkanDevice,
};
use al_shader::LocalShaderCache;
use std::alloc::{alloc, alloc_zeroed, dealloc, Layout};
use std::cell::{Cell, RefCell, UnsafeCell};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::fs::{self, File, FileTimes, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PAGE_SIZE: usize = 4096;
const PROCESS_HEAP_HANDLE: u64 = 0x0000_0000_BEEF_0001;
const HLE_SYNTHETIC_HMOD_BASE: u64 = 0x0000_7FFE_4000_0000;
const STD_INPUT_SENTINEL: u64 = 0x0000_0000_0000_0010;
const STD_OUTPUT_SENTINEL: u64 = 0x0000_0000_0000_0011;
const STD_ERROR_SENTINEL: u64 = 0x0000_0000_0000_0012;
const INVALID_HANDLE_VAL: *mut c_void = (!0usize) as *mut c_void;

const MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;
const MEM_UNMAP_WITH_PRESERVE_PLACEHOLDER: u32 = 0x0000_0001;
const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_DECOMMIT: u32 = 0x4000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
const MEM_RELEASE: u32 = 0x8000;
const MEM_FREE: u32 = 0x1_0000;
const MEM_PRIVATE: u32 = 0x2_0000;
const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
const MEM_RESET: u32 = 0x0008_0000;
const MEM_RESET_UNDO: u32 = 0x0100_0000;
const MEM_IMAGE: u32 = 0x100_0000;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_GUARD: u32 = 0x100;

const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
const ERROR_NOT_SAME_DEVICE: u32 = 17;
const ERROR_NO_MORE_FILES: u32 = 18;
const ERROR_HANDLE_EOF: u32 = 38;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_BROKEN_PIPE: u32 = 109;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_PROC_NOT_FOUND: u32 = 127;
const ERROR_DIR_NOT_EMPTY: u32 = 145;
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
const STATUS_INFO_LENGTH_MISMATCH_NT: i32 = 0xC000_0004u32 as i32;
const STATUS_ACCESS_DENIED_NT: i32 = 0xC000_0022u32 as i32;
const STATUS_OBJECT_NAME_COLLISION_NT: i32 = 0xC000_0035u32 as i32;
const STATUS_OBJECT_PATH_NOT_FOUND_NT: i32 = 0xC000_003Au32 as i32;
const STATUS_FILE_IS_A_DIRECTORY_NT: i32 = 0xC000_00BAu32 as i32;
const STATUS_DIRECTORY_NOT_EMPTY_NT: i32 = 0xC000_0101u32 as i32;

const FILE_RENAME_FLAG_REPLACE_IF_EXISTS: u32 = 0x0000_0001;
const FILE_DISPOSITION_FLAG_DELETE: u32 = 0x0000_0001;
const FILE_INFO_RENAME: u32 = 3;
const FILE_INFO_DISPOSITION: u32 = 4;
const FILE_INFO_DISPOSITION_EX: u32 = 21;
const FILE_INFO_RENAME_EX: u32 = 22;
const NT_FILE_RENAME_INFORMATION: u32 = 10;
const NT_FILE_POSITION_INFORMATION: u32 = 14;
const NT_FILE_RENAME_INFORMATION_EX: u32 = 65;

const WM_DESTROY: u32 = 0x0002;
const WM_SIZE: u32 = 0x0005;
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
        POSTED_QUIT.with(|c| c.set(None));
        self.0.shutdown_output();
        let old = ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(env) = old {
            env.guest_exited.store(true, Ordering::Release);
            env.sync_pointer_lock();
        }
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

struct LinuxVmSpan {
    base: u64,
    size: usize,
}

impl LinuxVmSpan {
    fn from_mapping(vm: LinuxVmMapping) -> Self {
        let base = vm.base_addr();
        let size = vm.size();
        std::mem::forget(vm);
        Self { base, size }
    }

    const fn base_addr(&self) -> u64 {
        self.base
    }

    const fn size(&self) -> usize {
        self.size
    }

    fn split_into_three(
        mut self,
        split_start: u64,
        split_end: u64,
    ) -> (Option<Self>, Self, Option<Self>) {
        let base = self.base;
        let end = base + self.size as u64;
        self.size = 0;
        let prefix = (split_start > base).then(|| Self {
            base,
            size: (split_start - base) as usize,
        });
        let mid = Self {
            base: split_start,
            size: (split_end - split_start) as usize,
        };
        let suffix = (split_end < end).then(|| Self {
            base: split_end,
            size: (end - split_end) as usize,
        });
        (prefix, mid, suffix)
    }

    fn merge_contiguous(mut self, mut next: Self) -> Self {
        let base = self.base;
        let size = self.size + next.size;
        self.size = 0;
        next.size = 0;
        Self { base, size }
    }
}

impl Drop for LinuxVmSpan {
    fn drop(&mut self) {
        if self.size > 0 && self.base != 0 {
            extern "C" {
                fn munmap(addr: *mut c_void, len: usize) -> i32;
            }
            // SAFETY: `[self.base, self.base + self.size)` is an exclusive sub-span
            // transferred from an active anonymous `LinuxVmMapping`.
            unsafe {
                let _ = munmap(self.base as usize as *mut c_void, self.size);
            }
        }
    }
}

#[repr(C)]
struct Win64MemExtendedParameter {
    type_and_reserved: u64,
    value: u64,
}

#[repr(C)]
struct Win64MemAddressRequirements {
    lowest_starting_address: u64,
    highest_ending_address: u64,
    alignment: usize,
}

struct LinuxVmemRegion {
    mapping: LinuxVmSpan,
    alloc_protect: u32,
    is_placeholder: bool,
    per_page_committed: Vec<bool>,
    per_page_prot: Vec<LinuxVmProt>,
    per_page_guard: Vec<bool>,
}

struct LinuxFileMapping {
    max_size: usize,
    protect: LinuxVmProt,
    backing_file: Option<Arc<Mutex<LinuxOpenFile>>>,
    shared_anon_file: Option<Arc<std::fs::File>>,
    name: Option<String>,
}

struct LinuxMappedView {
    mapping: LinuxVmSpan,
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
    delay_imports: Vec<DelayImportDescriptor>,
    delay_import_table: Vec<StrictDelayImportDescriptor>,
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
        resolve_linux_hle_target(self.env, canonical_dll, symbol_name)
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

#[derive(Default)]
struct CrtStdinState {
    unget_buf: Vec<u8>,
    eof: bool,
    err: bool,
}

struct RegisteredWaitState {
    cancelled: AtomicBool,
    done: Mutex<bool>,
    done_cv: Condvar,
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

struct ConPtyBridgeState {
    stop: Arc<AtomicBool>,
    in_pipe: Option<Arc<LinuxPipeState>>,
    out_pipe: Option<Arc<LinuxPipeState>>,
    out_writer_token: u64,
    pty: Arc<al_hle::win64_os_ext::conpty_linux::LinuxPty>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl ConPtyBridgeState {
    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(ref in_p) = self.in_pipe {
            in_p.cv.notify_all();
        }
        self.pty.close();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        if let Some(ref out_p) = self.out_pipe {
            out_p
                .write_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&self.out_writer_token);
            out_p.cv.notify_all();
        }
    }
}

struct ChildIoPump {
    stop: Arc<AtomicBool>,
    notify_pipe: Option<Arc<LinuxPipeState>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl ChildIoPump {
    fn finish(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(pipe) = self.notify_pipe.take() {
            pipe.cv.notify_all();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn close_conpty_child_handle(
    children: &mut BTreeMap<u64, Arc<Mutex<ConPtyChildState>>>,
    child_threads: &mut BTreeSet<u64>,
    h: u64,
) -> bool {
    if child_threads.remove(&h) {
        return true;
    }
    if children.contains_key(&h) {
        let can_remove = children.get(&h).is_some_and(|arc| {
            Arc::strong_count(arc) > 1
                || arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .exit_code
                    .is_some()
        });
        if can_remove {
            children.remove(&h);
        }
        return true;
    }
    false
}

struct ConPtyChildState {
    child: Option<std::process::Child>,
    pid: u32,
    exit_code: Option<u32>,
    io_pump: Option<ChildIoPump>,
}

impl ConPtyChildState {
    fn poll_exit_code(&mut self) -> u32 {
        if let Some(code) = self.exit_code {
            return code;
        }
        if let Some(ref mut child) = self.child {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let code = status.code().unwrap_or(0) as u32;
                    self.exit_code = Some(code);
                    self.child = None;
                    if let Some(mut pump) = self.io_pump.take() {
                        pump.finish();
                    }
                    return code;
                }
                Ok(None) => return 259, // STILL_ACTIVE
                Err(_) => {
                    self.exit_code = Some(1);
                    self.child = None;
                    if let Some(mut pump) = self.io_pump.take() {
                        pump.finish();
                    }
                    return 1;
                }
            }
        }
        if let Some(mut pump) = self.io_pump.take() {
            pump.finish();
        }
        self.exit_code.unwrap_or(0)
    }

    fn kill_and_reap(&mut self, forced_code: Option<u32>) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let status = child.wait().ok();
            self.exit_code =
                forced_code.or_else(|| status.and_then(|s| s.code()).map(|c| c as u32));
        } else if self.exit_code.is_none() {
            self.exit_code = forced_code;
        }
        if let Some(mut pump) = self.io_pump.take() {
            pump.finish();
        }
    }
}

struct PendingPipeRead {
    file_h: u64,
    buf_addr: usize,
    bytes_to_read: usize,
    overlapped_addr: usize,
}

struct LinuxPipeState {
    /// For anonymous pipes: sole stream. For named pipes: client -> server stream.
    buffer: Mutex<VecDeque<u8>>,
    /// For named pipes: server -> client stream.
    reply_buffer: Mutex<VecDeque<u8>>,
    is_anon: bool,
    had_client_writer: AtomicBool,
    client_connected: AtomicBool,
    write_handles: Mutex<BTreeSet<u64>>,
    server_handles: Mutex<BTreeSet<u64>>,
    pending_reads: Mutex<VecDeque<PendingPipeRead>>,
    pending_connects: Mutex<VecDeque<(u64, usize)>>,
    cv: Condvar,
}

impl LinuxPipeState {
    fn new_named() -> Self {
        Self {
            buffer: Mutex::new(VecDeque::new()),
            reply_buffer: Mutex::new(VecDeque::new()),
            is_anon: false,
            had_client_writer: AtomicBool::new(false),
            client_connected: AtomicBool::new(false),
            write_handles: Mutex::new(BTreeSet::new()),
            server_handles: Mutex::new(BTreeSet::new()),
            pending_reads: Mutex::new(VecDeque::new()),
            pending_connects: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        }
    }

    fn new_anon(write_handle: u64) -> Self {
        Self {
            buffer: Mutex::new(VecDeque::new()),
            reply_buffer: Mutex::new(VecDeque::new()),
            is_anon: true,
            had_client_writer: AtomicBool::new(true),
            client_connected: AtomicBool::new(true),
            write_handles: Mutex::new(BTreeSet::from([write_handle])),
            server_handles: Mutex::new(BTreeSet::new()),
            pending_reads: Mutex::new(VecDeque::new()),
            pending_connects: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        }
    }

    fn add_writer_handle(&self, handle: u64) {
        let mut writers = self
            .write_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        writers.insert(handle);
        self.had_client_writer.store(true, Ordering::Release);
    }

    fn remove_writer_handle(&self, handle: u64) {
        self.write_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&handle);
    }

    fn is_client_writers_broken(&self, read_handle: u64) -> bool {
        if !self.is_anon && !self.is_server_handle(read_handle) {
            return false;
        }
        let writers = self
            .write_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        writers.is_empty() && self.had_client_writer.load(Ordering::Acquire)
    }

    fn is_server_handle(&self, handle: u64) -> bool {
        !self.is_anon
            && self
                .server_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains(&handle)
    }

    fn read_buf_for(&self, handle: u64) -> &Mutex<VecDeque<u8>> {
        if self.is_anon || self.is_server_handle(handle) {
            &self.buffer
        } else {
            &self.reply_buffer
        }
    }

    fn write_buf_for(&self, handle: u64) -> &Mutex<VecDeque<u8>> {
        if self.is_anon || !self.is_server_handle(handle) {
            &self.buffer
        } else {
            &self.reply_buffer
        }
    }

    fn access_mask_for(&self, handle: u64) -> u32 {
        if !self.is_anon {
            return 0x001F_01FF;
        }
        let is_writer = self
            .write_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&handle);
        if is_writer {
            0x0012_0116
        } else {
            0x0012_0089
        }
    }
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
    mb_cur_max: Box<i32>,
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

struct DllTlsBlock {
    ptr: NonNull<u8>,
    layout: Layout,
}

unsafe impl Send for DllTlsBlock {}

impl DllTlsBlock {
    fn allocate(tmpl: &GuestStaticTlsTemplate) -> Option<Self> {
        let total_size = tmpl
            .template_data
            .len()
            .checked_add(tmpl.zero_fill_bytes as usize)?
            .max(1);
        let align = tmpl.alignment.max(16).checked_next_power_of_two()?;
        let layout = Layout::from_size_align(total_size, align).ok()?;
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)?;
        if !tmpl.template_data.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(
                    tmpl.template_data.as_ptr(),
                    ptr.as_ptr(),
                    tmpl.template_data.len(),
                );
            }
        }
        Some(Self { ptr, layout })
    }

    fn addr(&self) -> u64 {
        self.ptr.as_ptr() as usize as u64
    }
}

impl Drop for DllTlsBlock {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

thread_local! {
    static DLL_TLS_BLOCKS: RefCell<Vec<DllTlsBlock>> = const { RefCell::new(Vec::new()) };
}

unsafe fn install_dll_tls_slot_for_current_thread(tmpl: &GuestStaticTlsTemplate) {
    let idx = tmpl.tls_index as usize;
    if idx >= 64 {
        return;
    }
    let Some(teb) = (unsafe { active_guest_teb_words() }) else {
        return;
    };
    let tls_array_ptr = unsafe { *teb.add(0x58 / 8) } as usize as *mut u64;
    if tls_array_ptr.is_null() {
        return;
    }
    if let Some(block) = DllTlsBlock::allocate(tmpl) {
        let addr = block.addr();
        unsafe { *tls_array_ptr.add(idx) = addr };
        DLL_TLS_BLOCKS.with(|b| b.borrow_mut().push(block));
    }
}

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
    crt_stdin: Mutex<CrtStdinState>,
    next_wait_reg: AtomicU64,
    wait_regs: Mutex<BTreeMap<u64, Arc<RegisteredWaitState>>>,
    next_crt_fd: AtomicI32,
    next_luid_seq: AtomicU64,
    heap_allocs: Vec<Mutex<BTreeMap<usize, HeapAllocEntry>>>,
    custom_heaps: Mutex<BTreeSet<u64>>,
    files: Mutex<BTreeMap<u64, Arc<Mutex<LinuxOpenFile>>>>,
    named_pipes: Mutex<BTreeMap<u64, Arc<LinuxPipeState>>>,
    named_pipe_names: Mutex<BTreeMap<String, Arc<LinuxPipeState>>>,
    conpty_bridges: Mutex<BTreeMap<usize, ConPtyBridgeState>>,
    conpty_children: Mutex<BTreeMap<u64, Arc<Mutex<ConPtyChildState>>>>,
    /// Tracks child primary thread handles returned alongside `conpty_children`
    /// so closing `hProcess` before `hThread` keeps `CloseHandle(hThread)` valid.
    conpty_child_threads: Mutex<BTreeSet<u64>>,
    iocp_file_keys: Mutex<BTreeMap<u64, (IoCompletionPortHandle, u64)>>,
    toolhelp_snapshots: Mutex<BTreeMap<u64, LinuxToolhelpSnapshot>>,
    stack_guarantee: AtomicU32,
    find_handles: Mutex<BTreeMap<u64, LinuxFindState>>,
    crit_secs: Mutex<BTreeMap<u64, Arc<ReentrantCritSec>>>,
    window_classes: Mutex<BTreeMap<String, (u16, usize, bool)>>,
    atom_to_wndproc: Mutex<BTreeMap<u16, (usize, bool)>>,
    hwnd_procs: Mutex<BTreeMap<u64, usize>>,
    window_long_ptrs: Mutex<BTreeMap<(u64, i32), isize>>,
    dirty_paint_hwnds: Mutex<BTreeSet<u64>>,
    getenv_cache: Mutex<BTreeMap<String, Pin<Box<[u8]>>>>,
    wgetenv_cache: Mutex<BTreeMap<String, Pin<Box<[u16]>>>>,
    named_events: Mutex<BTreeMap<String, u64>>,
    tracked_hwnds: Mutex<Vec<u64>>,
    pointer_lock: Option<Mutex<Vec<u64>>>,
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
    last_dll_load_error: Mutex<Option<String>>,
    last_delay_load_error: Mutex<Option<String>>,
    next_dll_tls_index: AtomicU32,
    dll_tls_templates: Mutex<Vec<(GuestStaticTlsTemplate, Vec<u64>, u64)>>,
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
        let bridges = std::mem::take(
            &mut *self
                .conpty_bridges
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (_, mut bridge) in bridges {
            bridge.shutdown();
        }
        let children = std::mem::take(
            &mut *self
                .conpty_children
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (_, child_state) in children {
            child_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .kill_and_reap(None);
        }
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
        self.sync_pointer_lock();
        is_first
    }

    fn run_all_tls_process_detach(&self) {
        let dll_tls: Vec<(Vec<u64>, u64)> = self
            .dll_tls_templates
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .rev()
            .map(|(_, cbs, base)| (cbs.clone(), *base))
            .collect();
        // SAFETY: Loaded DLLs and the primary EXE remain mapped until after process detach.
        unsafe {
            for (cbs, dll_base) in &dll_tls {
                run_tls_callbacks(cbs, *dll_base, 0);
            }
            run_tls_callbacks(&self.tls_callback_vas, self.guest_base, 0);
        }
    }

    fn run_all_tls_thread_detach(&self) {
        let dll_tls: Vec<(Vec<u64>, u64)> = self
            .dll_tls_templates
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .rev()
            .map(|(_, cbs, base)| (cbs.clone(), *base))
            .collect();
        // SAFETY: Live loaded DLLs and the primary EXE remain mapped during thread detach.
        unsafe {
            for (cbs, dll_base) in &dll_tls {
                run_tls_callbacks(cbs, *dll_base, 3);
            }
            run_tls_callbacks(&self.tls_callback_vas, self.guest_base, 3);
        }
    }

    fn finish_main(&self, outcome: GuestCallOutcome) -> u32 {
        let _teardown_guard = PostExitTeardownGuard::enter();
        // Normal host context, including after a fault jump.
        let code = match outcome {
            GuestCallOutcome::Returned(code) => {
                if self.begin_exit(code, "EntryReturn") {
                    self.run_guest_onexit_callbacks();
                    self.run_thread_local_atexit_callback();
                    self.run_all_tls_process_detach();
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
        self.winsock.signal_process_exit();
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
            env.run_all_tls_process_detach();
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
    if let Some(code) = err.raw_os_error() {
        match code {
            18 => return ERROR_NOT_SAME_DEVICE, // EXDEV
            20 => return ERROR_DIRECTORY,       // ENOTDIR
            21 => return ERROR_ACCESS_DENIED,   // EISDIR
            39 => return ERROR_DIR_NOT_EMPTY,   // ENOTEMPTY
            _ => {}
        }
    }
    match err.kind() {
        std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
        std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
        std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
        _ => ERROR_INVALID_PARAMETER,
    }
}

fn win32_err_to_ntstatus(err: u32) -> i32 {
    match err {
        0 => STATUS_SUCCESS,
        ERROR_FILE_NOT_FOUND => STATUS_NO_SUCH_FILE_NT,
        ERROR_PATH_NOT_FOUND => STATUS_OBJECT_PATH_NOT_FOUND_NT,
        ERROR_ACCESS_DENIED => STATUS_ACCESS_DENIED_NT,
        ERROR_INVALID_HANDLE => STATUS_INVALID_HANDLE_NT,
        ERROR_NOT_SUPPORTED => STATUS_NOT_SUPPORTED_NT,
        ERROR_INVALID_PARAMETER => STATUS_INVALID_PARAMETER_NT,
        ERROR_DIR_NOT_EMPTY => STATUS_DIRECTORY_NOT_EMPTY_NT,
        ERROR_ALREADY_EXISTS => STATUS_OBJECT_NAME_COLLISION_NT,
        ERROR_DIRECTORY => STATUS_NOT_A_DIRECTORY_NT,
        _ => STATUS_UNSUCCESSFUL_NT,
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

fn strip_win32_device_prefix(trimmed: &str) -> &str {
    trimmed
        .strip_prefix(r"\\.\")
        .or_else(|| trimmed.strip_prefix(r"\\?\"))
        .or_else(|| trimmed.strip_prefix(r"\??\"))
        .or_else(|| trimmed.strip_prefix("//./"))
        .or_else(|| trimmed.strip_prefix("//?/"))
        .unwrap_or(trimmed)
}

fn is_nul_device_name(name: &str) -> bool {
    name.eq_ignore_ascii_case("NUL") || name.eq_ignore_ascii_case("nul:")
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
    if is_nul_device_name(strip_win32_device_prefix(trimmed)) {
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

fn normalize_backslash_posix_path(raw: &str) -> Result<String, ()> {
    let trimmed = raw.trim_end_matches('\0').trim();
    if trimmed.is_empty() || trimmed.starts_with(r"\\") || trimmed.starts_with("//") {
        return Err(());
    }
    if !trimmed.starts_with('\\') {
        return Err(());
    }
    let mut posix_parts: Vec<&str> = Vec::new();
    push_posix_segments(&mut posix_parts, trimmed)?;
    Ok(format!("/{}", posix_parts.join("/")))
}

fn is_single_leading_backslash_path(raw: &str) -> bool {
    let trimmed = raw.trim_end_matches('\0').trim();
    trimmed.starts_with('\\') && !trimmed.starts_with(r"\\") && !trimmed.starts_with(r"\??\")
}

fn path_exists_or_parent_is_dir(path: &Path, require_non_root_parent: bool) -> bool {
    if path.exists() {
        return true;
    }
    path.parent().is_some_and(|parent| {
        (!require_non_root_parent || parent.components().count() >= 2) && parent.is_dir()
    })
}

fn resolve_guest_path_adaptive(
    env: &LinuxExecEnv,
    raw: &str,
) -> Result<(NormalizedGuestPath, PathBuf), ()> {
    let cwd = current_guest_cwd(env);
    let norm = normalize_guest_path(&cwd, raw)?;
    let host = resolve_normalized_to_host(env, &norm);
    // Win64 runtimes such as Go's `filepath` normalize POSIX paths (`/mnt/d/...`, `/tmp/...`)
    // into single-leading-backslash form (`\mnt\d\...`, `\tmp\...`) when building sibling temp
    // filenames for atomic `-i` replacement. When the active guest CWD is a Win32 drive (`D:\`),
    // `normalize_guest_path` treats that as drive-relative (`D:\mnt\d\...`). If the Win32 target
    // and its parent do not exist on the mounted drive, fall back to the normalized host POSIX
    // path when it or its non-root parent exists (traversal `..`, UNC, and unmounted drives
    // remain strictly rejected).
    if matches!(norm, NormalizedGuestPath::Win32 { .. })
        && !cwd.starts_with('/')
        && is_single_leading_backslash_path(raw)
        && host != Path::new(INVALID_GUEST_HOST_PATH)
        && !path_exists_or_parent_is_dir(&host, false)
    {
        if let Ok(posix) = normalize_backslash_posix_path(raw) {
            let posix_norm = NormalizedGuestPath::Posix(posix);
            let posix_host = resolve_normalized_to_host(env, &posix_norm);
            if path_exists_or_parent_is_dir(&posix_host, true) {
                return Ok((posix_norm, posix_host));
            }
        }
    }
    Ok((norm, host))
}

fn resolve_linux_path(env: &LinuxExecEnv, raw: &str) -> PathBuf {
    match resolve_guest_path_adaptive(env, raw) {
        Ok((_norm, host)) => host,
        Err(()) => PathBuf::from(INVALID_GUEST_HOST_PATH),
    }
}

fn set_guest_cwd(env: &LinuxExecEnv, raw: &str) -> Result<(), u32> {
    let Ok((norm, host)) = resolve_guest_path_adaptive(env, raw) else {
        return Err(ERROR_FILE_NOT_FOUND);
    };
    if !host.is_dir() {
        return Err(ERROR_FILE_NOT_FOUND);
    }
    let next_cwd = match norm {
        NormalizedGuestPath::Win32 { canonical, .. } => canonical,
        NormalizedGuestPath::Posix(posix) => posix,
        NormalizedGuestPath::DeviceNull => return Err(ERROR_INVALID_PARAMETER),
    };
    env.vfs.set_guest_cwd(&next_cwd);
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
    match resolve_guest_path_adaptive(env, raw) {
        Ok((
            NormalizedGuestPath::Win32 {
                mut canonical,
                trailing_sep,
            },
            _,
        )) => {
            if trailing_sep && !canonical.ends_with('\\') {
                canonical.push('\\');
            }
            canonical
        }
        Ok((NormalizedGuestPath::Posix(posix), _)) => posix,
        Ok((NormalizedGuestPath::DeviceNull, _)) => r"\\.\NUL".to_owned(),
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
    // 0 means "leave unchanged"; u64::MAX and u64::MAX - 1 are Win32 sentinels
    // that disable/re-enable automatic timestamp updates without setting a date.
    if !(WINDOWS_TO_UNIX_EPOCH_100NS..u64::MAX - 1).contains(&ft) {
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

fn detect_bin_layout_root(exe_dir: &Path) -> Option<PathBuf> {
    if exe_dir.file_name().and_then(|n| n.to_str()) == Some("bin") {
        if let Some(parent) = exe_dir.parent() {
            if parent.join("go.env").is_file()
                || (parent.join("src").is_dir() && parent.join("pkg").is_dir())
                || (parent.components().count() >= 4 && parent.join("share").is_dir())
            {
                return Some(parent.to_owned());
            }
        }
    }
    None
}

fn detect_sample_parent_layout_root(exe_dir: &Path) -> Option<PathBuf> {
    let parent = exe_dir.parent()?;
    // Guard against mounting broad filesystem/temp/home roots.
    if parent.components().count() < 4 {
        return None;
    }
    if parent.join("Assets").is_dir() || parent.join("assets").is_dir() {
        return Some(parent.to_owned());
    }
    None
}

unsafe extern "win64" fn hle_dcomposition_create_device(
    _dxgi_device: *mut c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if !ppv.is_null() {
        *ppv = ptr::null_mut();
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "dcomp.dll",
            "DCompositionCreateDevice",
            HleCallDisposition::Stubbed,
        );
    }
    0x8000_4001u32 as i32 // E_NOTIMPL
}

fn format_primary_guest_exe_path(env: &LinuxExecEnv) -> String {
    if env.guest_exe_path.starts_with('/') {
        let p = Path::new(&env.guest_exe_path);
        let fname = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("guest.exe");
        if let Some(parent) = p.parent().filter(|d| detect_bin_layout_root(d).is_some()) {
            let _ = parent;
            return format!("T:\\bin\\{fname}");
        }
        if let Some(exe_dir) = p
            .parent()
            .filter(|d| detect_sample_parent_layout_root(d).is_some())
        {
            if let Some(leaf) = exe_dir.file_name().and_then(|n| n.to_str()) {
                return format!("T:\\{leaf}\\{fname}");
            }
        }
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
    let (norm_full, norm_base, has_dir, is_sys_dir) =
        crate::module_lifecycle::normalize_module_query(trimmed);
    if norm_base.is_empty() {
        return None;
    }
    let api_canon =
        al_loader::is_api_set_name(&norm_base).then(|| canonical_module_name(&norm_base));

    let mut mods = env
        .loaded_guest_modules
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let matched_base = mods
        .iter()
        .find(|(_, m)| {
            let m_full = crate::module_lifecycle::normalize_module_query(&m.guest_path).0;
            if !m_full.is_empty() && m_full == norm_full {
                return true;
            }
            if !has_dir || is_sys_dir {
                let m_norm = normalize_dll_name(&m.module_name);
                if m_norm == norm_base {
                    return true;
                }
                if api_canon.as_deref() == Some(m_norm.as_str()) {
                    return true;
                }
                if let Some(ref exp) = m.export_record.exports {
                    if !exp.dll_name.is_empty() {
                        let exp_norm = normalize_dll_name(&exp.dll_name);
                        if exp_norm == norm_base || api_canon.as_deref() == Some(exp_norm.as_str())
                        {
                            return true;
                        }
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
    resolve_import_address_for_linux_staged(
        env,
        desc_dll_name,
        sym_name,
        thunk_arena,
        allow_guest_load,
        None,
    )
}

fn resolve_export_with_guest_autoload(
    env: &LinuxExecEnv,
    start_guest_base: Option<u64>,
    start_syn_canonical: Option<&str>,
    query: &ForwardedSymbol,
    allow_guest_load: bool,
) -> Result<ResolvedRuntimeExport, ExportResolveError> {
    let hle_lookup = LinuxHleLookup { env };
    let mut attempted_loads: BTreeSet<String> = BTreeSet::new();

    for _attempt in 0..=MAX_EXPORT_FORWARD_DEPTH {
        let guest_records = env.snapshot_guest_export_records();
        let start = if let Some(base) = start_guest_base {
            let Some(rec) = guest_records
                .iter()
                .map(Arc::as_ref)
                .find(|r| r.base_addr == base)
            else {
                return Err(ExportResolveError::NotFound);
            };
            ExportLookupStart::Guest(rec)
        } else if let Some(canon) = start_syn_canonical {
            ExportLookupStart::SyntheticHle(canon)
        } else {
            return Err(ExportResolveError::NotFound);
        };

        match resolve_runtime_export_detailed(
            start,
            query,
            &guest_records,
            synthetic_hle_forwarders(),
            &hle_lookup,
        ) {
            Ok(resolved) => return Ok(resolved),
            Err(ExportResolveError::ModuleNotFound { target_dll }) if allow_guest_load => {
                let load_key = canonical_module_name(&target_dll);
                if !attempted_loads.insert(load_key) {
                    return Err(ExportResolveError::ModuleNotFound { target_dll });
                }
                let loaded = load_library_common(env, &target_dll, false, 0);
                if loaded.is_null() {
                    return Err(ExportResolveError::ModuleNotFound { target_dll });
                }
            }
            Err(err) => return Err(err),
        }
    }

    Err(ExportResolveError::DepthExceeded)
}

fn is_rw_mapped_slot(sections: &[(u32, u32, PageProtection)], image_size: u64, rva: u32) -> bool {
    let Some(end_u64) = u64::from(rva).checked_add(8) else {
        return false;
    };
    if end_u64 > image_size {
        return false;
    }
    sections.iter().any(|&(sec_rva, sec_len, prot)| {
        let sec_end = u64::from(sec_rva).saturating_add(u64::from(sec_len));
        prot == PageProtection::ReadWrite
            && u64::from(rva) >= u64::from(sec_rva)
            && end_u64 <= sec_end
    })
}

/// Resolves a single delay-load import slot (`DataDirectory[13]`, `ImgDelayDescr`) inside a
/// loaded guest PE64 module (EXE or side-by-side DLL), supporting API-Set canonicalization,
/// on-demand DLL loading, ordinal imports, and chained export forwarders.
fn resolve_guest_delay_import_slot(
    env: &LinuxExecEnv,
    module_base: u64,
    iat_slot_rva: u32,
) -> Result<DelayImportResolution, u32> {
    let (desc, slot_index, symbol, strict_entry_ok, image_size, sections) = {
        let mods = env
            .loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(mod_entry) = mods.get(&module_base) else {
            return Err(ERROR_MOD_NOT_FOUND);
        };
        if mod_entry.delay_imports.is_empty() {
            return Err(ERROR_PROC_NOT_FOUND);
        }
        let Some((desc_ref, slot_idx, sym_ref)) =
            find_delay_import_slot(&mod_entry.delay_imports, iat_slot_rva)
        else {
            return Err(ERROR_PROC_NOT_FOUND);
        };
        let strict_ok = mod_entry.delay_import_table.is_empty()
            || mod_entry
                .delay_import_table
                .iter()
                .any(|d| d.entry_by_iat_rva(iat_slot_rva).is_some());
        (
            desc_ref.clone(),
            slot_idx,
            sym_ref.clone(),
            strict_ok,
            mod_entry.image_size,
            mod_entry.sections.clone(),
        )
    };
    if !strict_entry_ok {
        return Err(ERROR_PROC_NOT_FOUND);
    }
    if !is_rw_mapped_slot(&sections, image_size, iat_slot_rva) {
        return Err(ERROR_INVALID_PARAMETER);
    }

    let query = match &symbol {
        ImportSymbol::ByName { name, .. } => ForwardedSymbol::Name(name.clone()),
        ImportSymbol::ByOrdinal(ord) => ForwardedSymbol::Ordinal(*ord),
    };
    let target_canonical = canonical_module_name(&desc.dll_name);
    let hle_lookup = LinuxHleLookup { env };

    let resolved = if hle_lookup.has_synthetic_dll(&target_canonical) {
        resolve_export_with_guest_autoload(env, None, Some(&target_canonical), &query, true)
            .ok()
            .map(|r| {
                let hmod = find_synthetic_hmod_handle(env, &target_canonical).unwrap_or(0);
                (hmod, r.address())
            })
    } else {
        let mut guest_handle = find_loaded_guest_handle(env, &desc.dll_name, false);
        if guest_handle.is_none() {
            let loaded = load_library_common(env, &desc.dll_name, false, 0);
            if !loaded.is_null() {
                guest_handle = Some(loaded as usize as u64);
            }
        }
        let Some(base) = guest_handle else {
            let sym_label = match &symbol {
                ImportSymbol::ByName { name, .. } => name.clone(),
                ImportSymbol::ByOrdinal(ord) => format!("#{ord}"),
            };
            let detail = format!("{}!{} (ERROR_MOD_NOT_FOUND)", desc.dll_name, sym_label);
            *env.last_delay_load_error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(detail);
            return Err(ERROR_MOD_NOT_FOUND);
        };
        resolve_export_with_guest_autoload(env, Some(base), None, &query, true)
            .ok()
            .map(|r| (base, r.address()))
    };

    let Some((module_handle, resolved_address)) = resolved else {
        let sym_label = match &symbol {
            ImportSymbol::ByName { name, .. } => name.clone(),
            ImportSymbol::ByOrdinal(ord) => format!("#{ord}"),
        };
        let detail = format!("{}!{} (ERROR_PROC_NOT_FOUND)", desc.dll_name, sym_label);
        *env.last_delay_load_error
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(detail);
        return Err(ERROR_PROC_NOT_FOUND);
    };

    // SAFETY: `iat_slot_rva` (8 bytes) was verified within `image_size` inside a `ReadWrite` section
    // of the live mapped module at `module_base`.
    unsafe {
        let slot_ptr = module_base.wrapping_add(u64::from(iat_slot_rva)) as usize as *mut u64;
        ptr::write_unaligned(slot_ptr, resolved_address);
    }

    if desc.module_handle_rva != 0
        && module_handle != 0
        && is_rw_mapped_slot(&sections, image_size, desc.module_handle_rva)
    {
        // SAFETY: `desc.module_handle_rva` (8 bytes) was verified within `image_size` inside a
        // `ReadWrite` section of the live mapped module at `module_base`.
        unsafe {
            let hmod_ptr =
                module_base.wrapping_add(u64::from(desc.module_handle_rva)) as usize as *mut u64;
            if ptr::read_unaligned(hmod_ptr) == 0 {
                ptr::write_unaligned(hmod_ptr, module_handle);
            }
        }
    }

    env.recorder.record_hle_call(
        &desc.dll_name,
        "ResolveDelayLoadedAPI",
        HleCallDisposition::Handled,
    );

    Ok(DelayImportResolution {
        dll_name: desc.dll_name,
        canonical_dll_name: desc.canonical_dll_name,
        symbol,
        slot_index,
        iat_slot_rva,
        module_handle_rva: desc.module_handle_rva,
        module_handle,
        resolved_address,
    })
}

unsafe extern "win64" fn hle_resolve_delay_loaded_api(
    parent_module_base: *mut c_void,
    _delayload_descriptor: *const c_void,
    _failure_dll_hook: *const c_void,
    _failure_system_hook: *const c_void,
    thunk_address: *mut c_void,
    _flags: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return ptr::null_mut();
    };
    if parent_module_base.is_null() || thunk_address.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let parent_base = parent_module_base as usize as u64;
    let thunk_va = thunk_address as usize as u64;
    let Some(iat_rva_u64) = thunk_va.checked_sub(parent_base) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let Ok(iat_slot_rva) = u32::try_from(iat_rva_u64) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    match resolve_guest_delay_import_slot(&env, parent_base, iat_slot_rva) {
        Ok(res) => {
            set_last_error(0);
            res.resolved_address as usize as *mut c_void
        }
        Err(err) => {
            set_last_error(err);
            ptr::null_mut()
        }
    }
}

/// Returns `true` when `(canonical_dll, sym_name)` is an MSVC C++ DLL data export
/// (global objects like `std::cout`/`std::cerr`, `locale::id`, `_BADOFF`) that MUST
/// be bound directly into the guest IAT without an x86 counter tail-jump thunk.
fn is_msvcp_data_export(canonical_dll: &str, sym_name: &str) -> bool {
    canonical_dll == "msvcp140.dll"
        && matches!(
            sym_name,
            "?cout@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A"
                | "?cerr@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A"
                | "?clog@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A"
                | "?cin@std@@3V?$basic_istream@DU?$char_traits@D@std@@@1@A"
                | "?id@?$ctype@D@std@@2V0locale@2@A"
                | "?id@?$collate@D@std@@2V0locale@2@A"
                | "?_BADOFF@std@@3_JB"
        )
}

fn resolve_import_address_for_linux_staged(
    env: &LinuxExecEnv,
    desc_dll_name: &str,
    sym_name: &str,
    thunk_arena: &mut ExecutableThunkArena,
    allow_guest_load: bool,
    mut staged_thunks: Option<&mut Vec<(String, String, u64)>>,
) -> Result<(u64, bool), String> {
    let canonical = canonical_module_name(desc_dll_name);
    if is_known_crt_data_export(&canonical, sym_name) {
        if let Some(data_addr) = hle_crt_data_addr_for(env, sym_name) {
            return Ok((data_addr, true));
        }
    }
    if is_msvcp_data_export(&canonical, sym_name) {
        if let Some(data_addr) = hle_target_addr_for(env, &canonical, sym_name) {
            return Ok((data_addr, true));
        }
    }
    if let Some(hle_addr) = env.hle_thunk_for(&canonical, sym_name) {
        return Ok((hle_addr, false));
    }
    if let Some(ref staged) = staged_thunks {
        if let Some((_, _, addr)) = staged
            .iter()
            .find(|(c, s, _)| c == &canonical && s == sym_name)
        {
            return Ok((*addr, false));
        }
    }
    if let Some(target) = resolve_linux_hle_target(env, &canonical, sym_name) {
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
        if let Some(ref mut staged) = staged_thunks {
            staged.push((canonical, sym_name.to_owned(), addr));
        } else {
            env.hle_thunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert((canonical, sym_name.to_owned()), addr);
        }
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
        if let Ok(resolved) = resolve_export_with_guest_autoload(
            env,
            None,
            Some(&canonical),
            &query,
            allow_guest_load,
        ) {
            return Ok((resolved.address(), false));
        }
    }

    let mut guest_records = env.snapshot_guest_export_records();
    let mut guest_rec_base =
        crate::export_forwarder::find_guest_module(&guest_records, desc_dll_name)
            .map(|r| r.base_addr);
    if guest_rec_base.is_none() && allow_guest_load {
        *env.last_dll_load_error
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let loaded = load_library_common(env, desc_dll_name, false, 0);
        if !loaded.is_null() {
            guest_records = env.snapshot_guest_export_records();
            guest_rec_base =
                crate::export_forwarder::find_guest_module(&guest_records, desc_dll_name)
                    .map(|r| r.base_addr);
        } else if let Some(detail) = env
            .last_dll_load_error
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            return Err(format!("{desc_dll_name}!{sym_name} ({detail})"));
        }
    }
    if let Some(base) = guest_rec_base {
        if let Ok(resolved) =
            resolve_export_with_guest_autoload(env, Some(base), None, &query, allow_guest_load)
        {
            return Ok((resolved.address(), false));
        }
    }

    Err(format!("{desc_dll_name}!{sym_name}"))
}

fn bind_guest_dll_imports(
    env: &LinuxExecEnv,
    pe: &Pe64Image,
    mapped: &mut MappedPe64Image,
    guest_path: &str,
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
    // Stage newly emitted thunks until finalize_rx succeeds so a failed sidecar DLL
    // never leaves dangling addresses in `env.hle_thunks`.
    let mut staged_thunks: Vec<(String, String, u64)> = Vec::new();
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
                let (addr, _) = resolve_import_address_for_linux_staged(
                    env,
                    &desc.dll_name,
                    &sym_name,
                    &mut thunk_arena,
                    true,
                    Some(&mut staged_thunks),
                )
                .map_err(|missing| {
                    let normalized_path = guest_path.replace('\\', "/");
                    let dll_base = Path::new(&normalized_path)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(guest_path);
                    *env.last_dll_load_error
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        Some(format!("while loading {dll_base}: missing {missing}"));
                    ERROR_PROC_NOT_FOUND
                })?;
                slot_dst.copy_from_slice(&addr.to_le_bytes());
            }
        }
    }
    thunk_arena
        .finalize_rx()
        .map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
    if !staged_thunks.is_empty() {
        let mut cache = env
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (canonical, sym_name, addr) in staged_thunks {
            cache.entry((canonical, sym_name)).or_insert(addr);
        }
    }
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

    let mut dll_tls_cb_vas: Vec<u64> = Vec::new();
    let mut installed_tls_entry = false;
    if !is_datafile && !dont_resolve {
        if let Ok(Some(plan)) =
            parse_static_tls_from_mapped(mapped.as_slice(), &pe, actual_base, Some(&env.recorder))
        {
            let tls_idx = env.next_dll_tls_index.fetch_add(1, Ordering::Relaxed);
            if tls_idx < 64 {
                let cb_vas: Vec<u64> = plan
                    .callback_rvas
                    .iter()
                    .map(|&rva| actual_base.wrapping_add(u64::from(rva)))
                    .collect();
                let tmpl = GuestStaticTlsTemplate::from_plan(&plan, tls_idx);
                {
                    let slice = mapped.as_mut_slice().map_err(|_| ERROR_INVALID_PARAMETER)?;
                    TlsSlotManager::new(plan, tls_idx)
                        .install_index_in_image(slice)
                        .map_err(|_| ERROR_BAD_EXE_FORMAT)?;
                }
                unsafe { install_dll_tls_slot_for_current_thread(&tmpl) };
                env.dll_tls_templates
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push((tmpl, cb_vas.clone(), actual_base));
                dll_tls_cb_vas = cb_vas;
                installed_tls_entry = true;
            } else {
                let mut fields = BTreeMap::new();
                fields.insert(
                    "tls_index".to_owned(),
                    TelemetryValue::U64(u64::from(tls_idx)),
                );
                fields.insert("base_address".to_owned(), TelemetryValue::U64(actual_base));
                env.recorder.emit_event(
                    SubsystemDomain::Loader,
                    "runtime.tls_slot_exhausted",
                    None,
                    format!(
                        "Static TLS slot limit (64) reached for {guest_path} (index={tls_idx})"
                    ),
                    fields,
                );
            }
        }
    }

    let thunk_arena = if !is_datafile && !dont_resolve {
        bind_guest_dll_imports(env, &pe, &mut mapped, guest_path)?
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

    let exports = pe
        .parse_exports(pe_bytes)
        .map_err(|_| ERROR_BAD_EXE_FORMAT)?;
    let delay_import_table = pe.parse_delay_imports_table(pe_bytes).unwrap_or_default();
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
                delay_imports: pe.delay_imports.clone(),
                delay_import_table,
                debug_id,
                _mapped: Some(mapped),
                _thunk_arena: thunk_arena,
                _seh_table: seh_table,
                _pdata_guard: pdata_guard,
            },
        );

    if !dll_tls_cb_vas.is_empty() {
        unsafe { run_tls_callbacks(&dll_tls_cb_vas, actual_base, 1) };
    }

    if let Some(ep) = entry_point_addr {
        // SAFETY: `ep` is the relocated, RX-finalized PE64 DLL entry point (`DllMain`).
        let ok = unsafe {
            let dll_main: unsafe extern "win64" fn(u64, u32, u64) -> i32 =
                std::mem::transmute(ep as usize);
            dll_main(actual_base, 1, 0)
        };
        if ok == 0 {
            if installed_tls_entry {
                env.dll_tls_templates
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .retain(|(_, _, base)| *base != actual_base);
                if !dll_tls_cb_vas.is_empty() {
                    // SAFETY: Module remains mapped until `loaded_guest_modules.remove` below.
                    unsafe { run_tls_callbacks(&dll_tls_cb_vas, actual_base, 0) };
                }
            }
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
        let guard_key = fs::canonicalize(&host_path)
            .unwrap_or_else(|_| host_path.clone())
            .to_string_lossy()
            .to_ascii_lowercase();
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
        let (found_known, removed) = {
            let mut mods = env
                .loaded_guest_modules
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = mods.get_mut(&key) {
                if !entry.is_primary_exe {
                    if entry.ref_count > 1 {
                        entry.ref_count -= 1;
                        (true, None)
                    } else {
                        (true, mods.remove(&key))
                    }
                } else {
                    (true, None)
                }
            } else {
                (false, None)
            }
        };
        if !found_known {
            let is_synthetic = env
                .hmod_to_canonical
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&key);
            if !is_synthetic && key != env.guest_base {
                set_last_error(ERROR_MOD_NOT_FOUND);
                return 0;
            }
        }
        if let Some(mut mod_entry) = removed {
            let removed_tls_cbs: Vec<u64> = {
                let mut templates = env
                    .dll_tls_templates
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut cbs = Vec::new();
                templates.retain(|(_, mod_cbs, base)| {
                    if *base == mod_entry.base_addr {
                        cbs.extend_from_slice(mod_cbs);
                        false
                    } else {
                        true
                    }
                });
                cbs
            };
            if mod_entry.is_dll && !mod_entry.dont_resolve {
                if let Some(ep) = mod_entry.entry_point_addr {
                    // SAFETY: `ep` is the relocated, RX-finalized PE64 DLL entry point (`DllMain`).
                    let dll_main: unsafe extern "win64" fn(u64, u32, u64) -> i32 =
                        std::mem::transmute(ep as usize);
                    let _ = dll_main(mod_entry.base_addr, 0, 0);
                }
                if !removed_tls_cbs.is_empty() {
                    // SAFETY: `mod_entry._mapped` is still live until dropped below.
                    run_tls_callbacks(&removed_tls_cbs, mod_entry.base_addr, 0);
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

    let (start_guest_base, start_syn_canon) = if let Some(rec) = start_guest {
        (Some(rec.base_addr), None)
    } else if let Some(ref canon) = syn_canon {
        (None, Some(canon.as_str()))
    } else {
        set_last_error(ERROR_PROC_NOT_FOUND);
        return ptr::null();
    };

    match resolve_export_with_guest_autoload(
        &env,
        start_guest_base,
        start_syn_canon,
        &query_sym,
        true,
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
    if let Some(env) = LinuxExecEnv::get_env() {
        let h = h_process as usize as u64;
        let child_state = env
            .conpty_children
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&h)
            .cloned();
        if let Some(entry) = child_state {
            env.recorder.record_hle_call(
                "KERNEL32.dll",
                "TerminateProcess",
                HleCallDisposition::Handled,
            );
            entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .kill_and_reap(Some(exit_code));
            set_last_error(0);
            return 1;
        }
    }
    0
}

unsafe extern "win64" fn hle_exit_thread(exit_code: u32) -> ! {
    GuestThreadGuard::stop_main_thread_output();
    if let Some(env) =
        LinuxExecEnv::get_env().filter(|env| GuestThreadGuard::owns(&env.input_runtime))
    {
        env.recorder
            .record_hle_call("KERNEL32.dll", "ExitThread", HleCallDisposition::Handled);
        if !THREAD_DETACH_RAN.with(|c| c.replace(true)) {
            env.run_all_tls_thread_detach();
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

const DEFAULT_GUEST_APPDATA: &str = r"C:\Users\AnotherLayer\AppData\Roaming";
const DEFAULT_GUEST_LOCALAPPDATA: &str = r"C:\Users\AnotherLayer\AppData\Local";
const DEFAULT_GUEST_USERPROFILE: &str = r"C:\Users\AnotherLayer";
const DEFAULT_GUEST_HOMEDRIVE: &str = "C:";
const DEFAULT_GUEST_HOMEPATH: &str = r"\Users\AnotherLayer";
const DEFAULT_GUEST_TEMP: &str = r"C:\Users\AnotherLayer\AppData\Local\Temp";

fn default_guest_env_var(upper_name: &str) -> Option<&'static str> {
    match upper_name {
        "APPDATA" => Some(DEFAULT_GUEST_APPDATA),
        "LOCALAPPDATA" => Some(DEFAULT_GUEST_LOCALAPPDATA),
        "USERPROFILE" => Some(DEFAULT_GUEST_USERPROFILE),
        "HOMEDRIVE" => Some(DEFAULT_GUEST_HOMEDRIVE),
        "HOMEPATH" => Some(DEFAULT_GUEST_HOMEPATH),
        "TEMP" | "TMP" => Some(DEFAULT_GUEST_TEMP),
        _ => None,
    }
}

fn sanitize_host_env_fallback(
    env: &LinuxExecEnv,
    name: &str,
    host_val: Option<String>,
) -> Option<String> {
    let upper = name.trim().to_ascii_uppercase();
    if upper == "PWD" {
        return match host_val {
            Some(v) if !v.starts_with('/') => Some(v),
            Some(_) => Some(current_guest_cwd(env)),
            None => None,
        };
    }
    if let Some(default_val) = default_guest_env_var(&upper) {
        return Some(default_val.to_owned());
    }
    host_val
}

fn resolve_guest_env_var(env: &LinuxExecEnv, name: &str, wide: bool) -> Option<String> {
    if let Some(val) = env
        .sys_services
        .get_environment_variable(name, wide, &env.recorder)
    {
        return Some(val);
    }
    sanitize_host_env_fallback(env, name, std::env::var(name).ok())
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
    let Some(val) = resolve_guest_env_var(&env, &name_str, false) else {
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
    let Some(val) = resolve_guest_env_var(&env, &name_str, true) else {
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

fn make_placeholder_region(span: LinuxVmSpan, alloc_protect: u32) -> LinuxVmemRegion {
    let page_count = span.size() / PAGE_SIZE;
    LinuxVmemRegion {
        mapping: span,
        alloc_protect,
        is_placeholder: true,
        per_page_committed: vec![false; page_count],
        per_page_prot: vec![LinuxVmProt::NoAccess; page_count],
        per_page_guard: vec![false; page_count],
    }
}

fn vmem_alloc_impl(
    env: &LinuxExecEnv,
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    fl_protect: u32,
) -> *mut c_void {
    vmem_alloc_impl_aligned(
        env,
        lp_address,
        dw_size,
        fl_allocation_type,
        fl_protect,
        65_536,
    )
}

fn vmem_alloc_impl_aligned(
    env: &LinuxExecEnv,
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    fl_protect: u32,
    align: usize,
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

    // Replacing an exact existing placeholder (`VirtualAlloc2(..., MEM_RESERVE | MEM_REPLACE_PLACEHOLDER)`).
    if (fl_allocation_type & MEM_REPLACE_PLACEHOLDER) != 0
        && (fl_allocation_type & MEM_RESERVE) != 0
    {
        let aligned_size = dw_size.next_multiple_of(PAGE_SIZE);
        if addr_u64 == 0 || (addr_u64 & ((PAGE_SIZE - 1) as u64)) != 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        let matches = regions
            .get(&addr_u64)
            .is_some_and(|reg| reg.is_placeholder && reg.mapping.size() == aligned_size);
        if !matches {
            set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        let is_commit = (fl_allocation_type & MEM_COMMIT) != 0;
        let initial_prot = if !is_commit || has_guard {
            LinuxVmProt::NoAccess
        } else {
            wx_prot
        };
        if linux_mprotect_range(addr_u64, aligned_size, initial_prot).is_err() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        if is_commit && has_guard && register_guard_pages(addr_u64, aligned_size, wx_prot).is_err()
        {
            let _ = linux_mprotect_range(addr_u64, aligned_size, LinuxVmProt::NoAccess);
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return ptr::null_mut();
        }
        if let Some(reg) = regions.get_mut(&addr_u64) {
            reg.is_placeholder = false;
            reg.alloc_protect = sanitize_vmem_protect(fl_protect);
            reg.per_page_committed.fill(is_commit);
            reg.per_page_prot.fill(if is_commit {
                wx_prot
            } else {
                LinuxVmProt::NoAccess
            });
            reg.per_page_guard.fill(is_commit && has_guard);
        }
        if is_commit && is_rwx_protect(fl_protect) {
            register_rwx_range(addr_u64, addr_u64.saturating_add(aligned_size as u64));
        }
        set_last_error(0);
        return addr_u64 as usize as *mut c_void;
    }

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
            if is_rwx_protect(fl_protect) {
                register_rwx_range(req_start, req_end);
            }
            set_last_error(0);
            return req_start as usize as *mut c_void;
        }
        set_last_error(487); // ERROR_INVALID_ADDRESS
        return ptr::null_mut();
    }

    if addr_u64 != 0
        && (fl_allocation_type & (MEM_RESERVE | MEM_COMMIT)) == 0
        && (fl_allocation_type & (MEM_RESET | MEM_RESET_UNDO)) != 0
    {
        let req_start = addr_u64 & !((PAGE_SIZE - 1) as u64);
        let Some(req_end) = addr_u64
            .checked_add(dw_size as u64)
            .map(|end| end.next_multiple_of(PAGE_SIZE as u64))
        else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        };
        if collect_contiguous_vmem_spans(&regions, req_start, req_end).is_some() {
            set_last_error(0);
            return req_start as usize as *mut c_void;
        }
        set_last_error(487); // ERROR_INVALID_ADDRESS
        return ptr::null_mut();
    }

    let aligned_size = dw_size.next_multiple_of(PAGE_SIZE);
    let is_placeholder = (fl_allocation_type & MEM_RESERVE_PLACEHOLDER) != 0;
    let is_commit = !is_placeholder && (fl_allocation_type & MEM_COMMIT) != 0;
    let initial_prot = if !is_commit || has_guard {
        LinuxVmProt::NoAccess
    } else {
        wx_prot
    };
    let pref = (addr_u64 != 0).then_some(addr_u64);
    let Ok(mapping) =
        LinuxVmMapping::map_with_prot_aligned(pref, aligned_size, align.max(65_536), initial_prot)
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
            mapping: LinuxVmSpan::from_mapping(mapping),
            alloc_protect: sanitize_vmem_protect(fl_protect),
            is_placeholder,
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
    if is_commit && is_rwx_protect(fl_protect) {
        register_rwx_range(base, base.saturating_add(aligned_size as u64));
    }
    set_last_error(0);
    base as usize as *mut c_void
}

const MAX_RWX_TRACKED_RANGES: usize = 4096;
static RWX_RANGE_STARTS: [AtomicU64; MAX_RWX_TRACKED_RANGES] =
    [const { AtomicU64::new(0) }; MAX_RWX_TRACKED_RANGES];
static RWX_RANGE_ENDS: [AtomicU64; MAX_RWX_TRACKED_RANGES] =
    [const { AtomicU64::new(0) }; MAX_RWX_TRACKED_RANGES];
static RWX_RANGE_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn is_rwx_protect(protect: u32) -> bool {
    matches!(protect & 0xFF, 0x40 | 0x80)
}

fn register_rwx_range(start: u64, end: u64) {
    if start >= end {
        return;
    }
    let n = RWX_RANGE_COUNT
        .load(Ordering::Acquire)
        .min(MAX_RWX_TRACKED_RANGES);
    for i in 0..n {
        if RWX_RANGE_STARTS[i].load(Ordering::Acquire) == 0 {
            RWX_RANGE_ENDS[i].store(end, Ordering::Release);
            RWX_RANGE_STARTS[i].store(start, Ordering::Release);
            return;
        }
    }
    let idx = RWX_RANGE_COUNT.fetch_add(1, Ordering::AcqRel);
    if idx < MAX_RWX_TRACKED_RANGES {
        RWX_RANGE_ENDS[idx].store(end, Ordering::Release);
        RWX_RANGE_STARTS[idx].store(start, Ordering::Release);
    }
}

fn unregister_rwx_range(start: u64, end: u64) {
    let n = RWX_RANGE_COUNT
        .load(Ordering::Acquire)
        .min(MAX_RWX_TRACKED_RANGES);
    for i in 0..n {
        let s = RWX_RANGE_STARTS[i].load(Ordering::Acquire);
        let e = RWX_RANGE_ENDS[i].load(Ordering::Acquire);
        if s != 0 && s >= start && e <= end {
            RWX_RANGE_STARTS[i].store(0, Ordering::Release);
            RWX_RANGE_ENDS[i].store(0, Ordering::Release);
        }
    }
}

fn clear_all_rwx_ranges() {
    let n = RWX_RANGE_COUNT
        .swap(0, Ordering::AcqRel)
        .min(MAX_RWX_TRACKED_RANGES);
    for i in 0..n {
        RWX_RANGE_STARTS[i].store(0, Ordering::Release);
        RWX_RANGE_ENDS[i].store(0, Ordering::Release);
    }
}

unsafe extern "win64" fn rwx_wx_jit_veh(ptrs: *mut Win64ExceptionPointers) -> i32 {
    const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
    const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
    if ptrs.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let rec = (*ptrs).exception_record;
    if rec.is_null() || (*rec).exception_code != EXCEPTION_ACCESS_VIOLATION {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let access_type = (*rec).exception_information[0];
    let fault_addr = (*rec).exception_information[1];
    if access_type != 8 && access_type != 1 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let fault_page = fault_addr & !((PAGE_SIZE - 1) as u64);
    if fault_page < PAGE_SIZE as u64 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let n = RWX_RANGE_COUNT
        .load(Ordering::Acquire)
        .min(MAX_RWX_TRACKED_RANGES);
    let mut tracked = false;
    for i in 0..n {
        let s = RWX_RANGE_STARTS[i].load(Ordering::Acquire);
        let e = RWX_RANGE_ENDS[i].load(Ordering::Acquire);
        if s != 0 && fault_page >= s && fault_page < e {
            tracked = true;
            break;
        }
    }
    if !tracked {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let target_prot = if access_type == 8 {
        LinuxVmProt::ExecuteRead
    } else {
        LinuxVmProt::ReadWrite
    };
    if linux_mprotect_range(fault_page, PAGE_SIZE, target_prot).is_ok() {
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        EXCEPTION_CONTINUE_SEARCH
    }
}

struct RwxVehGuard {
    handle: usize,
}
impl Drop for RwxVehGuard {
    fn drop(&mut self) {
        if self.handle != 0 {
            let _ = unregister_guest_veh(self.handle);
        }
        clear_all_rwx_ranges();
    }
}

struct ExtendedPebGuard {
    _params_buf: Box<[u8; 1024]>,
    _env_w: Box<[u16]>,
    _fast_peb_lock: Box<[u8; 48]>,
}

fn build_extended_peb_env_block(env: &LinuxExecEnv) -> Box<[u16]> {
    let mut env_pairs = Vec::new();
    let mut seen = std::collections::HashSet::new();

    // Reuse the full sandboxed `env_block_w` seeded from `seeded_env` so guests reading
    // `PEB->ProcessParameters->Environment` directly (e.g., Zig's `std.process.Environ`)
    // observe `LOCALAPPDATA`, `APPDATA`, `TEMP`, `TMP`, `PATH`, `NUMBER_OF_PROCESSORS`, etc.
    let block = &env.env_block_w;
    let mut i = 0;
    while i < block.len() && block[i] != 0 {
        let start = i;
        while i < block.len() && block[i] != 0 {
            i += 1;
        }
        let entry = String::from_utf16_lossy(&block[start..i]);
        if let Some((key, _)) = entry.split_once('=') {
            let upper = key.trim().to_ascii_uppercase();
            if !upper.is_empty() && seen.insert(upper) {
                if let Some(live_val) = env.sys_services.peek_sandbox_env_var(key) {
                    env_pairs.push(format!("{key}={live_val}"));
                } else {
                    env_pairs.push(entry);
                }
            }
        }
        i += 1;
    }

    for key in [
        "PATH",
        "SystemRoot",
        "windir",
        "TEMP",
        "TMP",
        "APPDATA",
        "LOCALAPPDATA",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "HOME",
    ] {
        let upper = key.to_ascii_uppercase();
        if seen.contains(&upper) {
            continue;
        }
        let val = env
            .sys_services
            .peek_sandbox_env_var(key)
            .or_else(|| match upper.as_str() {
                "PATH" => Some(r"C:\Windows\System32;C:\Windows;T:\".to_owned()),
                "SYSTEMROOT" | "WINDIR" => Some(r"C:\Windows".to_owned()),
                _ => default_guest_env_var(&upper).map(str::to_owned),
            });
        if let Some(v) = val {
            seen.insert(upper);
            env_pairs.push(format!("{key}={v}"));
        }
    }

    let mut env_units = Vec::new();
    for entry in env_pairs {
        env_units.extend(entry.encode_utf16());
        env_units.push(0);
    }
    if env_units.is_empty() {
        env_units.push(0);
    }
    env_units.push(0);
    env_units.into_boxed_slice()
}

unsafe fn install_extended_peb_params(peb: &GuestPeb, env: &LinuxExecEnv) -> ExtendedPebGuard {
    let peb_ptr = peb.address() as usize as *mut u8;
    let mut params_buf = Box::new([0u8; 1024]);
    let orig_params = ptr::read_unaligned(peb_ptr.add(0x20).cast::<u64>()) as usize as *const u8;
    if !orig_params.is_null() {
        ptr::copy_nonoverlapping(orig_params, params_buf.as_mut_ptr(), 0x80);
    }
    ptr::write_unaligned(params_buf.as_mut_ptr().cast::<u32>(), 1024u32);
    ptr::write_unaligned(params_buf.as_mut_ptr().add(4).cast::<u32>(), 1024u32);
    ptr::write_unaligned(
        params_buf.as_mut_ptr().add(0x20).cast::<u64>(),
        STD_INPUT_SENTINEL,
    );
    ptr::write_unaligned(
        params_buf.as_mut_ptr().add(0x28).cast::<u64>(),
        STD_OUTPUT_SENTINEL,
    );
    ptr::write_unaligned(
        params_buf.as_mut_ptr().add(0x30).cast::<u64>(),
        STD_ERROR_SENTINEL,
    );

    let env_w = build_extended_peb_env_block(env);
    ptr::write_unaligned(
        params_buf.as_mut_ptr().add(0x80).cast::<u64>(),
        env_w.as_ptr() as usize as u64,
    );
    ptr::write_unaligned(
        params_buf.as_mut_ptr().add(0x03F0).cast::<u64>(),
        (env_w.len() * 2) as u64,
    );

    let mut fast_peb_lock = Box::new([0u8; 48]);
    hle_init_crit_sec(fast_peb_lock.as_mut_ptr().cast());
    ptr::write_unaligned(
        peb_ptr.add(0x20).cast::<u64>(),
        params_buf.as_ptr() as usize as u64,
    );
    ptr::write_unaligned(
        peb_ptr.add(0x38).cast::<u64>(),
        fast_peb_lock.as_ptr() as usize as u64,
    );

    ExtendedPebGuard {
        _params_buf: params_buf,
        _env_w: env_w,
        _fast_peb_lock: fast_peb_lock,
    }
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
    ext_params: *mut c_void,
    param_count: u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder.record_hle_call(
        "kernelbase.dll",
        "VirtualAlloc2",
        HleCallDisposition::Handled,
    );
    let mut align = 65_536usize;
    if param_count > 0 && !ext_params.is_null() {
        let params = std::slice::from_raw_parts(
            ext_params.cast::<Win64MemExtendedParameter>(),
            (param_count as usize).min(16),
        );
        for p in params {
            let ty = (p.type_and_reserved & 0xFF) as u32;
            if ty == 1 && p.value != 0 {
                let req = &*(p.value as usize as *const Win64MemAddressRequirements);
                if req.alignment != 0 {
                    if !req.alignment.is_power_of_two() {
                        set_last_error(ERROR_INVALID_PARAMETER);
                        return ptr::null_mut();
                    }
                    align = align.max(req.alignment);
                }
            }
        }
    }
    vmem_alloc_impl_aligned(&env, base_addr, size, alloc_type, protect, align)
}

fn overlaps_guest_heap_alloc(
    shards: &[Mutex<BTreeMap<usize, HeapAllocEntry>>],
    page_start: u64,
    page_end: u64,
) -> bool {
    for shard in shards {
        let map = shard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((&alloc_start, entry)) = map.range(..page_end as usize).next_back() {
            let alloc_len = entry.layout.size().max(entry.requested_size);
            let alloc_end = (alloc_start as u64).saturating_add(alloc_len as u64);
            if alloc_end > page_start {
                return true;
            }
        }
    }
    false
}

fn parse_proc_maps_safe_guest_heap_prot(
    maps: &str,
    page_start: u64,
    page_end: u64,
    max_user_addr: u64,
) -> Option<u32> {
    const KUSER_SHARED_DATA_START: u64 = 0x7FFE_0000;
    const KUSER_SHARED_DATA_END: u64 = KUSER_SHARED_DATA_START + PAGE_SIZE as u64;
    if page_start < PAGE_SIZE as u64 || page_start >= page_end || page_end > max_user_addr {
        return None;
    }
    if page_start < KUSER_SHARED_DATA_END && page_end > KUSER_SHARED_DATA_START {
        return None;
    }
    let mut cursor = page_start;
    let mut first_old_prot = None;
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else {
            continue;
        };
        let Some(perms) = parts.next() else {
            continue;
        };
        let _offset = parts.next();
        let _dev = parts.next();
        let _inode = parts.next();
        let pathname = parts.next();
        let Some((start_s, end_s)) = range.split_once('-') else {
            continue;
        };
        let Ok(start) = u64::from_str_radix(start_s, 16) else {
            continue;
        };
        let Ok(end) = u64::from_str_radix(end_s, 16) else {
            continue;
        };
        if end <= cursor {
            continue;
        }
        if start > cursor {
            return None;
        }
        let is_anon_or_heap = matches!(pathname, None | Some("[heap]"));
        let p = perms.as_bytes();
        if p.len() < 4 || p[3] != b'p' || !is_anon_or_heap {
            return None;
        }
        let r = p[0] == b'r';
        let w = p[1] == b'w';
        let x = p[2] == b'x';
        if !r || (w && x) {
            return None;
        }
        let seg_prot = match (x, w) {
            (true, false) => 0x20, // PAGE_EXECUTE_READ
            (false, true) => PAGE_READWRITE,
            (false, false) => 0x02, // PAGE_READONLY
            (true, true) => return None,
        };
        if first_old_prot.is_none() {
            first_old_prot = Some(seg_prot);
        }
        cursor = end;
        if cursor >= page_end {
            return first_old_prot;
        }
    }
    None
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

    if !owned_by_guest && overlaps_guest_heap_alloc(&env.heap_allocs, page_start, page_end) {
        if let Ok(maps) = fs::read_to_string("/proc/self/maps") {
            if let Some(heap_old_prot) = parse_proc_maps_safe_guest_heap_prot(
                &maps,
                page_start,
                page_end,
                GUEST_MAX_USER_ADDR,
            ) {
                owned_by_guest = true;
                old_prot = heap_old_prot;
            }
        }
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
    if is_rwx_protect(fl_new_protect) {
        register_rwx_range(page_start, page_end);
    } else {
        unregister_rwx_range(page_start, page_end);
    }
    if !lpfl_old_protect.is_null() {
        *lpfl_old_protect = old_prot;
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_virtual_protect_ex(
    h_process: *mut c_void,
    lp_address: *mut c_void,
    dw_size: usize,
    fl_new_protect: u32,
    lpfl_old_protect: *mut u32,
) -> i32 {
    if h_process != INVALID_HANDLE_VAL && h_process as usize != std::process::id() as usize {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    hle_virtual_protect(lp_address, dw_size, fl_new_protect, lpfl_old_protect)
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
    if (dw_free_type & MEM_RELEASE) != 0 && (dw_free_type & MEM_PRESERVE_PLACEHOLDER) != 0 {
        if dw_size == 0 || (addr & ((PAGE_SIZE - 1) as u64)) != 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let split_size = dw_size.next_multiple_of(PAGE_SIZE);
        let Some(split_end) = addr.checked_add(split_size as u64) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let parent_base = regions
            .range(..=addr)
            .next_back()
            .filter(|(&base, reg)| {
                let end = base.saturating_add(reg.mapping.size() as u64);
                let is_split = reg.is_placeholder
                    && base <= addr
                    && split_end <= end
                    && split_size < reg.mapping.size();
                let is_free_to_placeholder =
                    !reg.is_placeholder && base == addr && split_size == reg.mapping.size();
                is_split || is_free_to_placeholder
            })
            .map(|(&base, _)| base);
        let Some(parent_base) = parent_base else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let parent = regions.remove(&parent_base).expect("parent exists");
        if !parent.is_placeholder {
            unregister_guard_pages(addr, split_size);
            let _ = linux_mprotect_range(addr, split_size, LinuxVmProt::NoAccess);
            regions.insert(addr, make_placeholder_region(parent.mapping, PAGE_NOACCESS));
            set_last_error(0);
            return 1;
        }
        let alloc_prot = parent.alloc_protect;
        let (prefix, mid, suffix) = parent.mapping.split_into_three(addr, split_end);
        if let Some(p) = prefix {
            regions.insert(p.base_addr(), make_placeholder_region(p, alloc_prot));
        }
        regions.insert(mid.base_addr(), make_placeholder_region(mid, alloc_prot));
        if let Some(s) = suffix {
            regions.insert(s.base_addr(), make_placeholder_region(s, alloc_prot));
        }
        set_last_error(0);
        return 1;
    }
    if (dw_free_type & MEM_RELEASE) != 0 && (dw_free_type & MEM_COALESCE_PLACEHOLDERS) != 0 {
        if dw_size == 0 || (addr & ((PAGE_SIZE - 1) as u64)) != 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let total_size = dw_size.next_multiple_of(PAGE_SIZE);
        let Some(end) = addr.checked_add(total_size as u64) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let mut keys = Vec::new();
        let mut cursor = addr;
        for (&base, reg) in regions.range(addr..) {
            if base != cursor || !reg.is_placeholder {
                break;
            }
            let reg_end = base.saturating_add(reg.mapping.size() as u64);
            if reg_end > end {
                keys.clear();
                break;
            }
            keys.push(base);
            cursor = reg_end;
            if cursor == end {
                break;
            }
        }
        if cursor != end || keys.is_empty() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let mut merged: Option<(LinuxVmSpan, u32)> = None;
        for k in keys {
            let reg = regions.remove(&k).expect("coalesced placeholder exists");
            merged = Some(match merged {
                None => (reg.mapping, reg.alloc_protect),
                Some((acc, ap)) => (acc.merge_contiguous(reg.mapping), ap),
            });
        }
        if let Some((span, alloc_prot)) = merged {
            regions.insert(addr, make_placeholder_region(span, alloc_prot));
        }
        set_last_error(0);
        return 1;
    }
    if (dw_free_type & MEM_RELEASE) != 0 {
        if let Some(reg) = regions.remove(&addr) {
            unregister_rwx_range(addr, addr.saturating_add(reg.mapping.size() as u64));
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
            unregister_rwx_range(page_start, page_end);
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

const GUEST_MAX_USER_ADDR: u64 = 0x0000_7FFF_FFFF_0000;

fn parse_proc_maps_mbi(
    maps: &str,
    page_addr: u64,
    max_user_addr: u64,
) -> Option<MemoryBasicInformation> {
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else {
            continue;
        };
        let Some(perms) = parts.next() else {
            continue;
        };
        let Some((start_s, end_s)) = range.split_once('-') else {
            continue;
        };
        let Ok(start) = u64::from_str_radix(start_s, 16) else {
            continue;
        };
        let Ok(end) = u64::from_str_radix(end_s, 16) else {
            continue;
        };
        if page_addr < start {
            if page_addr >= max_user_addr {
                return None;
            }
            let free_end = start.min(max_user_addr);
            if free_end > page_addr {
                return Some(MemoryBasicInformation {
                    base_address: page_addr,
                    allocation_base: 0,
                    allocation_protect: 0,
                    partition_id: 0,
                    region_size: (free_end - page_addr) as usize,
                    state: MEM_FREE,
                    protect: PAGE_NOACCESS,
                    type_: 0,
                });
            }
            return None;
        }
        if page_addr < end {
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
    if page_addr < max_user_addr {
        return Some(MemoryBasicInformation {
            base_address: page_addr,
            allocation_base: 0,
            allocation_protect: 0,
            partition_id: 0,
            region_size: (max_user_addr - page_addr) as usize,
            state: MEM_FREE,
            protect: PAGE_NOACCESS,
            type_: 0,
        });
    }
    None
}

fn query_proc_self_maps_mbi(page_addr: u64) -> Option<MemoryBasicInformation> {
    let maps = fs::read_to_string("/proc/self/maps").ok()?;
    parse_proc_maps_mbi(&maps, page_addr, GUEST_MAX_USER_ADDR)
}

unsafe extern "win64" fn hle_create_file_mapping2(
    file: *mut c_void,
    _sec_attrs: *mut c_void,
    _desired_access: u32,
    protect: u32,
    _alloc_attrs: u32,
    max_size: u64,
    name: *const u16,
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
    let mapping_name = read_wstr(name).filter(|s| !s.is_empty());
    let aligned_max = (eff_max as usize).next_multiple_of(PAGE_SIZE);
    let shared_anon_file = if backing_file.is_none() {
        LinuxVmMapping::create_anon_shared_file(aligned_max)
            .ok()
            .map(Arc::new)
    } else {
        None
    };
    env.file_mappings
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h,
            LinuxFileMapping {
                max_size: aligned_max,
                protect: prot,
                backing_file,
                shared_anon_file,
                name: mapping_name,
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

unsafe extern "win64" fn hle_create_file_mapping_from_app(
    file: *mut c_void,
    sec_attrs: *mut c_void,
    page_protection: u32,
    maximum_size: u64,
    name: *const u16,
) -> *mut c_void {
    hle_create_file_mapping2(
        file,
        sec_attrs,
        0,
        page_protection,
        0,
        maximum_size,
        name,
        ptr::null_mut(),
        0,
    )
}

unsafe extern "win64" fn hle_map_view_of_file3(
    mapping: *mut c_void,
    _process: *mut c_void,
    base_addr: *mut c_void,
    offset: u64,
    view_size: usize,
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
        "MapViewOfFile3",
        HleCallDisposition::Handled,
    );
    let mapping_entry = env
        .file_mappings
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(mapping as usize as u64))
        .map(|m| {
            (
                m.max_size,
                m.protect,
                m.backing_file.clone(),
                m.shared_anon_file.clone(),
            )
        });
    let Some((max_sz, map_prot, backing_file, shared_anon_file)) = mapping_entry else {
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
    let initial_prot = if backing_file.is_some() {
        LinuxVmProt::ReadWrite
    } else {
        wx_prot
    };
    let vm = if (alloc_type & MEM_REPLACE_PLACEHOLDER) != 0 {
        let req_addr = base_addr as usize as u64;
        if base_addr.is_null() || (req_addr & ((PAGE_SIZE - 1) as u64)) != 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        let aligned_req = req_sz.max(1).next_multiple_of(PAGE_SIZE);
        let mut regions = env
            .vmem_regions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let matches = regions
            .get(&req_addr)
            .is_some_and(|reg| reg.is_placeholder && reg.mapping.size() == aligned_req);
        if !matches {
            set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        let reg = regions.remove(&req_addr).expect("placeholder exists");
        if linux_mprotect_range(req_addr, reg.mapping.size(), initial_prot).is_err() {
            let _ = linux_mprotect_range(req_addr, reg.mapping.size(), LinuxVmProt::NoAccess);
            regions.insert(req_addr, reg);
            set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        reg.mapping
    } else if let Some(ref anon_file) = shared_anon_file {
        use std::os::unix::io::AsRawFd;
        let Ok(mapped) = LinuxVmMapping::map_shared_fd_aligned(
            (!base_addr.is_null()).then_some(base_addr as usize as u64),
            anon_file.as_raw_fd(),
            offset,
            req_sz,
            65_536,
            initial_prot,
        ) else {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return ptr::null_mut();
        };
        LinuxVmSpan::from_mapping(mapped)
    } else {
        let Ok(mapped) = LinuxVmMapping::map_with_prot_aligned(
            (!base_addr.is_null()).then_some(base_addr as usize as u64),
            req_sz,
            65_536,
            initial_prot,
        ) else {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return ptr::null_mut();
        };
        LinuxVmSpan::from_mapping(mapped)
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

unsafe extern "win64" fn hle_map_view_of_file_from_app(
    mapping: *mut c_void,
    desired_access: u32,
    file_offset: u64,
    bytes_to_map: usize,
) -> *mut c_void {
    let prot = if (desired_access & 0x0002) != 0 {
        PAGE_READWRITE
    } else if (desired_access & 0x0020) != 0 {
        0x20
    } else {
        0x02
    };
    hle_map_view_of_file3(
        mapping,
        INVALID_HANDLE_VAL,
        ptr::null_mut(),
        file_offset,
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
    unmap_flags: u32,
) -> i32 {
    if (unmap_flags & MEM_UNMAP_WITH_PRESERVE_PLACEHOLDER) == 0 {
        return hle_unmap_view_of_file(base_addr);
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "kernelbase.dll",
        "UnmapViewOfFile2",
        HleCallDisposition::Handled,
    );
    let view = env
        .mapped_views
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(base_addr as usize as u64));
    let Some(v) = view else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    flush_mapped_view_slice(&v, v.mapping.base_addr() as usize, v.view_len);
    let span = v.mapping;
    let base = span.base_addr();
    unregister_guard_pages(base, span.size());
    let _ = linux_mprotect_range(base, span.size(), LinuxVmProt::NoAccess);
    env.vmem_regions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(base, make_placeholder_region(span, PAGE_NOACCESS));
    set_last_error(0);
    1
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
            unsafe { ensure_current_teb_deallocation_stack() };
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
            let dll_tls: Vec<(GuestStaticTlsTemplate, Vec<u64>, u64)> = worker_args
                .env
                .dll_tls_templates
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            for (tmpl, _, _) in &dll_tls {
                unsafe { install_dll_tls_slot_for_current_thread(tmpl) };
            }
            THREAD_DETACH_RAN.with(|c| c.set(false));
            unsafe {
                run_tls_callbacks(&tls_cbs, base, 2);
                for (_, cbs, dll_base) in &dll_tls {
                    run_tls_callbacks(cbs, *dll_base, 2);
                }
            }
            let outcome =
                unsafe { call_win64_with_exit_guard(worker_args.start_addr, worker_args.param) };
            let _teardown_guard = PostExitTeardownGuard::enter();
            if !THREAD_DETACH_RAN.with(|c| c.replace(true)) {
                worker_args.env.run_all_tls_thread_detach();
            }
            DLL_TLS_BLOCKS.with(|b| b.borrow_mut().clear());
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
    name: *const u16,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let name_opt = read_wstr(name).filter(|s| !s.is_empty());
    if let Some(ref ev_name) = name_opt {
        if let Some(&existing) = env
            .named_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(ev_name)
        {
            set_last_error(ERROR_ALREADY_EXISTS);
            return existing as usize as *mut c_void;
        }
    }
    let h = env
        .threading
        .create_event(manual_reset != 0, initial_state != 0, &env.recorder);
    if let Some(ev_name) = name_opt {
        env.named_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(ev_name, h);
    }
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

unsafe extern "win64" fn hle_create_event_ex_w(
    attrs: *mut c_void,
    name: *const u16,
    flags: u32,
    _desired_access: u32,
) -> *mut c_void {
    let manual_reset = i32::from((flags & 0x1) != 0);
    let initial_state = i32::from((flags & 0x2) != 0);
    hle_create_event_w(attrs, manual_reset, initial_state, name)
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

fn signal_wasapi_event_handle(handle: u64) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    env.threading.set_event(handle, &env.recorder)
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

fn wait_single_object_once(env: &LinuxExecEnv, h: u64, timeout_ms: u32) -> u32 {
    if env
        .terminated_thread_exit_codes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h)
    {
        return 0;
    }
    let conpty_child = env
        .conpty_children
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    if let Some(child_state) = conpty_child {
        let deadline = if timeout_ms == u32::MAX {
            None
        } else {
            Some(Instant::now() + Duration::from_millis(u64::from(timeout_ms)))
        };
        loop {
            let done = child_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .poll_exit_code()
                != 259;
            if done {
                return 0;
            }
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    return WAIT_TIMEOUT_ERR;
                }
            }
            if env.guest_exited.load(Ordering::Acquire) || env.input_runtime.output_closed() {
                return WAIT_FAILED;
            }
            let sleep_ms = match deadline {
                Some(dl) => dl
                    .saturating_duration_since(Instant::now())
                    .as_millis()
                    .clamp(1, 10) as u64,
                None => 10,
            };
            std::thread::sleep(Duration::from_millis(sleep_ms));
        }
    }
    env.threading
        .wait_for_single_object(h, timeout_ms, &env.recorder)
}

unsafe extern "win64" fn hle_register_wait_for_single_object(
    ph_new_wait_object: *mut *mut c_void,
    object: *mut c_void,
    callback: *const c_void,
    context: *mut c_void,
    dw_milliseconds: u32,
    dw_flags: u32,
) -> i32 {
    const WT_EXECUTEONLYONCE: u32 = 0x0000_0008;
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "RegisterWaitForSingleObject",
        HleCallDisposition::Handled,
    );
    if ph_new_wait_object.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ptr::write_unaligned(ph_new_wait_object, ptr::null_mut());
    let obj_h = object as usize as u64;
    if object.is_null() || obj_h == u64::MAX {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if callback.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let wait_h = env.next_wait_reg.fetch_add(1, Ordering::Relaxed);
    let state = Arc::new(RegisteredWaitState {
        cancelled: AtomicBool::new(false),
        done: Mutex::new(false),
        done_cv: Condvar::new(),
    });
    env.wait_regs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(wait_h, Arc::clone(&state));
    let env_c = Arc::clone(&env);
    let state_c = Arc::clone(&state);
    let cb_addr = callback as usize;
    let ctx_addr = context as usize;
    let only_once = (dw_flags & WT_EXECUTEONLYONCE) != 0;
    let spawned = std::thread::Builder::new()
        .name("al-reg-wait".to_owned())
        .spawn(move || {
            let finish = || {
                let mut done = state_c
                    .done
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *done = true;
                state_c.done_cv.notify_all();
            };
            let _teb = match GuestTeb::install_with_context(
                Some(Arc::clone(&env_c.peb)),
                env_c.tls_template.as_ref(),
            ) {
                Ok(t) => t,
                Err(_) => {
                    finish();
                    return;
                }
            };
            unsafe { ensure_current_teb_deallocation_stack() };
            let _guest_thread = GuestThreadGuard::enter(&env_c.input_runtime, false);
            let dll_tls: Vec<(GuestStaticTlsTemplate, Vec<u64>, u64)> = env_c
                .dll_tls_templates
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            for (tmpl, _, _) in &dll_tls {
                unsafe { install_dll_tls_slot_for_current_thread(tmpl) };
            }
            let cb_fn: unsafe extern "win64" fn(*mut c_void, u8) =
                unsafe { std::mem::transmute(cb_addr) };
            'outer: loop {
                let deadline = if dw_milliseconds == u32::MAX {
                    None
                } else {
                    Some(Instant::now() + Duration::from_millis(u64::from(dw_milliseconds)))
                };
                let timer_fired = loop {
                    if state_c.cancelled.load(Ordering::Acquire)
                        || env_c.guest_exited.load(Ordering::Acquire)
                        || env_c.input_runtime.output_closed()
                    {
                        break 'outer;
                    }
                    let slice_ms = match deadline {
                        Some(dl) => {
                            let rem = dl.saturating_duration_since(Instant::now()).as_millis();
                            if rem == 0 {
                                break true;
                            }
                            rem.min(20) as u32
                        }
                        None => 20,
                    };
                    let rc = wait_single_object_once(&env_c, obj_h, slice_ms);
                    match rc {
                        0 => break false,
                        WAIT_TIMEOUT_ERR => {
                            if let Some(dl) = deadline {
                                if Instant::now() >= dl {
                                    break true;
                                }
                            }
                        }
                        _ => break 'outer,
                    }
                };
                if state_c.cancelled.load(Ordering::Acquire)
                    || env_c.guest_exited.load(Ordering::Acquire)
                    || env_c.input_runtime.output_closed()
                {
                    break;
                }
                unsafe {
                    cb_fn(ctx_addr as *mut c_void, u8::from(timer_fired));
                }
                if only_once {
                    break;
                }
            }
            finish();
        });
    if spawned.is_err() {
        env.wait_regs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&wait_h);
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ptr::write_unaligned(ph_new_wait_object, wait_h as usize as *mut c_void);
    set_last_error(0);
    1
}

fn unregister_wait_common(
    wait_handle: *mut c_void,
    completion_event: *mut c_void,
    sym: &str,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder
        .record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);
    if wait_handle.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let state_opt = env
        .wait_regs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(wait_handle as usize as u64));
    let Some(state) = state_opt else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    state.cancelled.store(true, Ordering::Release);
    let ev_h = completion_event as usize as u64;
    if ev_h == u64::MAX {
        let mut done = state
            .done
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*done {
            done = state
                .done_cv
                .wait(done)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    } else if ev_h != 0 {
        let env_c = Arc::clone(&env);
        let state_c = Arc::clone(&state);
        let _ = std::thread::Builder::new()
            .name("al-reg-wait-done".to_owned())
            .spawn(move || {
                let mut done = state_c
                    .done
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while !*done {
                    done = state_c
                        .done_cv
                        .wait(done)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                let _ = env_c.threading.set_event(ev_h, &env_c.recorder);
            });
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_unregister_wait(wait_handle: *mut c_void) -> i32 {
    unregister_wait_common(wait_handle, ptr::null_mut(), "UnregisterWait")
}

unsafe extern "win64" fn hle_unregister_wait_ex(
    wait_handle: *mut c_void,
    completion_event: *mut c_void,
) -> i32 {
    unregister_wait_common(wait_handle, completion_event, "UnregisterWaitEx")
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
            let is_terminated_thread = env
                .terminated_thread_exit_codes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&h);
            let conpty_child = if is_terminated_thread {
                None
            } else {
                env.conpty_children
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&h)
                    .cloned()
            };
            if is_terminated_thread {
                0
            } else if let Some(child_state) = conpty_child {
                let deadline = if timeout_ms == u32::MAX {
                    None
                } else {
                    Some(Instant::now() + Duration::from_millis(u64::from(timeout_ms)))
                };
                loop {
                    let done = child_state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .poll_exit_code()
                        != 259;
                    if done {
                        break 0; // WAIT_OBJECT_0
                    }
                    if let Some(dl) = deadline {
                        if Instant::now() >= dl {
                            break 258; // WAIT_TIMEOUT
                        }
                    }
                    if let Some(code) = process_exit_code_if_exited(&env) {
                        exited_code = Some(code);
                        break WAIT_FAILED;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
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
            let has_child_or_term = {
                let term = env
                    .terminated_thread_exit_codes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let children = env
                    .conpty_children
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                hs.iter()
                    .any(|h| term.contains_key(h) || children.contains_key(h))
            };
            let r = if !has_child_or_term {
                env.threading.wait_for_multiple_objects(
                    &hs,
                    wait_all != 0,
                    timeout_ms,
                    &env.recorder,
                )
            } else {
                let deadline = if timeout_ms == u32::MAX {
                    None
                } else {
                    Some(Instant::now() + Duration::from_millis(u64::from(timeout_ms)))
                };
                loop {
                    let mut all_signaled = true;
                    let mut any_idx: Option<u32> = None;
                    for (idx, &h) in hs.iter().enumerate() {
                        let signaled = if env
                            .terminated_thread_exit_codes
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .contains_key(&h)
                        {
                            true
                        } else if let Some(child_state) = env
                            .conpty_children
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .get(&h)
                            .cloned()
                        {
                            child_state
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .poll_exit_code()
                                != 259
                        } else {
                            env.threading.wait_for_single_object(h, 0, &env.recorder) == 0
                        };
                        if signaled {
                            if wait_all == 0 {
                                any_idx = Some(idx as u32);
                                break;
                            }
                        } else {
                            all_signaled = false;
                        }
                    }
                    if let Some(idx) = any_idx {
                        break idx;
                    }
                    if wait_all != 0 && all_signaled {
                        break 0; // WAIT_OBJECT_0
                    }
                    if let Some(dl) = deadline {
                        if Instant::now() >= dl {
                            break 258; // WAIT_TIMEOUT
                        }
                    }
                    if let Some(code) = process_exit_code_if_exited(&env) {
                        exited_code = Some(code);
                        break WAIT_FAILED;
                    }
                    std::thread::sleep(Duration::from_millis(10));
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

unsafe extern "win64" fn hle_init_crit_sec(cs: *mut c_void) -> i32 {
    if let Some(env) = LinuxExecEnv::get_env() {
        let _ = get_or_init_crit_sec(&env, cs as usize as u64);
    }
    0 // STATUS_SUCCESS for ntdll!RtlInitializeCriticalSection
}

unsafe extern "win64" fn hle_init_crit_sec_spin(cs: *mut c_void, _spin: u32) -> i32 {
    hle_init_crit_sec(cs);
    1
}

unsafe extern "win64" fn hle_rtl_init_crit_sec_spin(cs: *mut c_void, _spin: u32) -> i32 {
    hle_init_crit_sec(cs);
    0 // STATUS_SUCCESS
}

unsafe extern "win64" fn hle_init_crit_sec_ex(cs: *mut c_void, _spin: u32, _flags: u32) -> i32 {
    hle_init_crit_sec(cs);
    1
}

unsafe extern "win64" fn hle_rtl_init_crit_sec_ex(cs: *mut c_void, _spin: u32, _flags: u32) -> i32 {
    hle_init_crit_sec(cs);
    0 // STATUS_SUCCESS
}

unsafe extern "win64" fn hle_enter_crit_sec(cs: *mut c_void) -> i32 {
    let exited_code = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return 0;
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
    0 // STATUS_SUCCESS for ntdll!RtlEnterCriticalSection
}

unsafe extern "win64" fn hle_try_enter_crit_sec(cs: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(get_or_init_crit_sec(&env, cs as usize as u64).try_enter())
}

unsafe extern "win64" fn hle_leave_crit_sec(cs: *mut c_void) -> i32 {
    if let Some(env) = LinuxExecEnv::get_env() {
        get_or_init_crit_sec(&env, cs as usize as u64).leave();
    }
    0 // STATUS_SUCCESS for ntdll!RtlLeaveCriticalSection
}

unsafe extern "win64" fn hle_delete_crit_sec(cs: *mut c_void) -> i32 {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.crit_secs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(cs as usize as u64));
    }
    0 // STATUS_SUCCESS for ntdll!RtlDeleteCriticalSection
}

unsafe extern "win64" fn hle_sleep_condition_variable_cs(
    cv: *mut c_void,
    cs: *mut c_void,
    timeout_ms: u32,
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
            let cs_arc = get_or_init_crit_sec(&env, cs as usize as u64);
            let ok = env.threading.sleep_condition_variable_with_unlock(
                cv as usize as u64,
                timeout_ms,
                || cs_arc.leave(),
                || cs_arc.enter(),
                "SleepConditionVariableCS",
                &env.recorder,
            );
            if let Some(code) = process_exit_code_if_exited(&env) {
                exited_code = Some(code);
                0
            } else if ok {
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
    deallocation_stack: AtomicU64,
    // Inline Windows x64 `GetFiberData()` reads `*(PVOID *)__readgsqword(0x20)`.
    // Storing a stable pointer to this field in `TEB+0x20` satisfies both inline and imported callers.
    fiber_data_slot: AtomicU64,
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

/// Runs `XAudio2` playback as a guest worker, so voice callbacks have a TEB and exit waits for it.
fn spawn_xaudio2_pump(pump: al_hle::xaudio2_com::LivePump) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    *env.active_workers
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
    let worker_env = Arc::clone(&env);
    let spawned = env.threading.spawn_thread(
        "al-xaudio2-pump",
        Box::new(move || {
            let env = worker_env;
            let _worker_guard = WorkerActiveGuard {
                env: Arc::clone(&env),
            };
            let Ok(_teb) = GuestTeb::install_with_context(
                Some(Arc::clone(&env.peb)),
                env.tls_template.as_ref(),
            ) else {
                return 1;
            };
            unsafe { ensure_current_teb_deallocation_stack() };
            let _guest_thread = GuestThreadGuard::enter(&env.input_runtime, false);
            pump.run(&|| {
                env.guest_exited.load(Ordering::Acquire) || env.input_runtime.output_closed()
            });
            0
        }),
        &env.recorder,
    );
    if spawned.is_err() {
        drop(WorkerActiveGuard { env });
    }
}

unsafe extern "C" fn al_fiber_trampoline_entry(start_addr: u64, param: u64) -> ! {
    if start_addr >= MIN_VALID_GUEST_ADDR {
        let entry: unsafe extern "win64" fn(*mut c_void) = std::mem::transmute(start_addr as usize);
        entry(param as usize as *mut c_void);
    }
    exit_current_guest_thread(0);
}

/// Parses `OptionalHeader.SizeOfStackReserve` from a PE32+ image and clamps it to a safe
/// host thread stack range (at least 2 MiB, at most 64 MiB).
fn parse_pe64_main_stack_size(pe_bytes: &[u8]) -> usize {
    const MIN_MAIN_STACK: usize = 2 * 1024 * 1024;
    const MAX_MAIN_STACK: usize = 64 * 1024 * 1024;
    if pe_bytes.len() < 0x40 || pe_bytes.get(0..2) != Some(b"MZ") {
        return MIN_MAIN_STACK;
    }
    let e_lfanew = u32::from_le_bytes([
        pe_bytes[0x3c],
        pe_bytes[0x3d],
        pe_bytes[0x3e],
        pe_bytes[0x3f],
    ]) as usize;
    let opt = e_lfanew.saturating_add(24);
    if pe_bytes.get(e_lfanew..e_lfanew + 4) != Some(b"PE\0\0")
        || pe_bytes.len() < opt.saturating_add(80)
        || u16::from_le_bytes([pe_bytes[opt], pe_bytes[opt + 1]]) != 0x020b
    {
        return MIN_MAIN_STACK;
    }
    let reserve_off = opt + 72;
    let reserve = u64::from_le_bytes([
        pe_bytes[reserve_off],
        pe_bytes[reserve_off + 1],
        pe_bytes[reserve_off + 2],
        pe_bytes[reserve_off + 3],
        pe_bytes[reserve_off + 4],
        pe_bytes[reserve_off + 5],
        pe_bytes[reserve_off + 6],
        pe_bytes[reserve_off + 7],
    ]);
    let reserve_usize = usize::try_from(reserve).unwrap_or(MAX_MAIN_STACK);
    reserve_usize
        .clamp(MIN_MAIN_STACK, MAX_MAIN_STACK)
        .next_multiple_of(PAGE_SIZE)
}

/// Windows x64 `TEB.DeallocationStack` offset (immediately before `TlsSlots` at `0x1480`).
pub(crate) const TEB_DEALLOCATION_STACK_WORD: usize = 0x1478 / 8;

/// Queries the exact, unmerged stack bounds `(low, high)` of the calling Linux pthread via
/// `pthread_getattr_np` + `pthread_attr_getstack`. Unlike scanning `/proc/self/maps`, this is
/// unaffected when the kernel merges a thread stack VMA with an adjacent anonymous RW mapping.
fn current_pthread_stack_bounds() -> Option<(u64, u64)> {
    #[repr(C, align(16))]
    struct RawPthreadAttr([u64; 16]);

    extern "C" {
        fn pthread_self() -> usize;
        fn pthread_getattr_np(thread: usize, attr: *mut RawPthreadAttr) -> i32;
        fn pthread_attr_getstack(
            attr: *const RawPthreadAttr,
            stackaddr: *mut *mut c_void,
            stacksize: *mut usize,
        ) -> i32;
        fn pthread_attr_destroy(attr: *mut RawPthreadAttr) -> i32;
    }

    let mut attr = RawPthreadAttr([0u64; 16]);
    // SAFETY: `RawPthreadAttr` (128 B, 16-byte aligned) is strictly larger than glibc/musl `pthread_attr_t` (56 B).
    if unsafe { pthread_getattr_np(pthread_self(), &raw mut attr) } != 0 {
        return None;
    }
    let mut stackaddr: *mut c_void = ptr::null_mut();
    let mut stacksize: usize = 0;
    let rc =
        unsafe { pthread_attr_getstack(&raw const attr, &raw mut stackaddr, &raw mut stacksize) };
    unsafe {
        let _ = pthread_attr_destroy(&raw mut attr);
    }
    if rc != 0 || stackaddr.is_null() || stacksize == 0 {
        return None;
    }
    let low = stackaddr as usize as u64;
    let high = low.checked_add(stacksize as u64)?;
    Some((low, high))
}

/// Ensures `TEB.StackBase` (`gs:[0x08]`), `TEB.StackLimit` (`gs:[0x10]`), and
/// `TEB.DeallocationStack` (`gs:[0x1478]`) hold exact unmerged stack bounds for the calling thread.
///
/// - `pthread_getattr_np` prevents merged `/proc/self/maps` VMAs from shifting `StackBase`
///   megabytes above the real stack top (which otherwise triggers immediate V8 `RangeError` stack
///   overflows during bootstrap in `deno.exe`).
/// - Seeding `TEB.DeallocationStack` satisfies V8's `IsOnCentralStack()` check, which reads
///   `gs:[0x30] + 0x1478` directly and aborts if it is zero.
pub(crate) unsafe fn ensure_current_teb_deallocation_stack() {
    if let Some(teb) = active_guest_teb_words() {
        if let Some((low, high)) = current_pthread_stack_bounds() {
            let marker = 0u8;
            let sp = &raw const marker as usize as u64;
            if sp >= low && sp < high {
                *teb.add(1) = high;
                *teb.add(2) = low;
                *teb.add(TEB_DEALLOCATION_STACK_WORD) = low;
                return;
            }
        }
        if *teb.add(TEB_DEALLOCATION_STACK_WORD) == 0 {
            let limit = *teb.add(2);
            if limit != 0 {
                *teb.add(TEB_DEALLOCATION_STACK_WORD) = limit;
            }
        }
    }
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
            let (stack_base, stack_limit, dealloc_stack) =
                if let Some(teb) = active_guest_teb_words() {
                    let sb = *teb.add(1);
                    let sl = *teb.add(2);
                    let ds = *teb.add(TEB_DEALLOCATION_STACK_WORD);
                    (sb, sl, if ds != 0 { ds } else { sl })
                } else {
                    (0, 0, 0)
                };
            let rt = env
                .fiber_contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry(id)
                .or_insert_with(|| {
                    Arc::new(LinuxFiberRuntime {
                        cpu: UnsafeCell::new(FiberCpuContext::default()),
                        _stack: None,
                        stack_base: AtomicU64::new(stack_base),
                        stack_limit: AtomicU64::new(stack_limit),
                        deallocation_stack: AtomicU64::new(dealloc_stack),
                        fiber_data_slot: AtomicU64::new(param as usize as u64),
                    })
                })
                .clone();
            rt.fiber_data_slot
                .store(param as usize as u64, Ordering::Relaxed);
            GuestTeb::set_current_fiber_data(ptr::addr_of!(rt.fiber_data_slot) as u64);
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
                deallocation_stack: AtomicU64::new(map_base),
                fiber_data_slot: AtomicU64::new(param as usize as u64),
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
    new_rt.fiber_data_slot.store(param, Ordering::Relaxed);
    GuestTeb::set_current_fiber_data(ptr::addr_of!(new_rt.fiber_data_slot) as u64);
    if prev_id == target_id {
        return;
    }
    if let Some(teb) = active_guest_teb_words() {
        if let Some(old) = old_rt.as_ref() {
            if old.stack_base.load(Ordering::Relaxed) == 0 {
                let sl = *teb.add(2);
                let ds = *teb.add(TEB_DEALLOCATION_STACK_WORD);
                old.stack_base.store(*teb.add(1), Ordering::Relaxed);
                old.stack_limit.store(sl, Ordering::Relaxed);
                old.deallocation_stack
                    .store(if ds != 0 { ds } else { sl }, Ordering::Relaxed);
            }
        }
        let nb = new_rt.stack_base.load(Ordering::Relaxed);
        let nl = new_rt.stack_limit.load(Ordering::Relaxed);
        let nd = new_rt.deallocation_stack.load(Ordering::Relaxed);
        if nb != 0 && nl != 0 {
            *teb.add(1) = nb;
            *teb.add(2) = nl;
            *teb.add(TEB_DEALLOCATION_STACK_WORD) = if nd != 0 { nd } else { nl };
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
            // Track named-pipe client write handles so server reads observe EOF
            // (`ERROR_BROKEN_PIPE`) once the client and any spawned child writers close.
            const GENERIC_WRITE_BIT: u32 = 0x4000_0000;
            const GENERIC_ALL_BIT: u32 = 0x1000_0000;
            const FILE_WRITE_DATA_BIT: u32 = 0x0000_0002;
            if (desired_access & (GENERIC_WRITE_BIT | GENERIC_ALL_BIT | FILE_WRITE_DATA_BIT)) != 0 {
                pipe.add_writer_handle(h);
            }
            env.named_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(h, Arc::clone(&pipe));
            let server_hs: Vec<u64> = pipe
                .server_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .copied()
                .collect();
            let k32_final = &al_hle::win64_os_ext::default_os_ext().godot_kernel32_final;
            for srv_h in server_hs {
                k32_final.mark_pipe_connected(srv_h);
            }
            let connects: Vec<(u64, usize)> = {
                let mut pending = pipe
                    .pending_connects
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                pipe.client_connected.store(true, Ordering::Release);
                pending.drain(..).collect()
            };
            for (srv_h, ov_addr) in connects {
                if ov_addr != 0 {
                    // SAFETY: `ov_addr` was registered by an active overlapped `ConnectNamedPipe`.
                    unsafe { complete_guest_overlapped(env, srv_h, ov_addr as *mut c_void, 0) };
                }
            }
            pipe.cv.notify_all();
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

    let existed_before_open = matches!(creation_disposition, 2 | 4) && host_path.exists();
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
            set_last_error(if existed_before_open {
                ERROR_ALREADY_EXISTS
            } else {
                0
            });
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

fn drain_pending_pipe_reads(env: &LinuxExecEnv, pipe: &LinuxPipeState) {
    loop {
        let to_complete: Option<(PendingPipeRead, Option<Vec<u8>>)>;
        {
            let mut pending = pipe
                .pending_reads
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(front_h) = pending.front().map(|r| r.file_h) else {
                break;
            };
            let mut pg = pipe
                .read_buf_for(front_h)
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(req) = pending.front() else {
                break;
            };
            if !pg.is_empty() {
                let take = pg.len().min(req.bytes_to_read);
                let data: Vec<u8> = pg.drain(..take).collect();
                let req = pending.pop_front().expect("checked front");
                to_complete = Some((req, Some(data)));
            } else {
                if pipe.is_client_writers_broken(front_h) {
                    let req = pending.pop_front().expect("checked front");
                    to_complete = Some((req, None));
                } else {
                    break;
                }
            }
        }
        let Some((req, data_opt)) = to_complete else {
            break;
        };
        if req.overlapped_addr == 0 {
            continue;
        }
        // SAFETY: `req.buf_addr` and `req.overlapped_addr` were queued by `hle_read_file`
        // for an active overlapped pipe read and remain valid until completion or cancellation.
        unsafe {
            match data_opt {
                Some(data) => {
                    if req.buf_addr != 0 && !data.is_empty() {
                        ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            req.buf_addr as *mut u8,
                            data.len(),
                        );
                    }
                    complete_guest_overlapped(
                        env,
                        req.file_h,
                        req.overlapped_addr as *mut c_void,
                        data.len() as u32,
                    );
                }
                None => {
                    complete_guest_overlapped_status(
                        env,
                        req.file_h,
                        req.overlapped_addr as *mut c_void,
                        0xC000_014Bu64,
                        0,
                    );
                }
            }
        }
    }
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
                1
            }
            Err(err) => {
                set_last_error(io_err_to_win32(&err));
                0
            }
        };
    }
    let pipe_opt = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    if let Some(pipe) = pipe_opt {
        if pipe.is_anon {
            let mut pg = pipe
                .buffer
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if !pg.is_empty() {
                    break;
                }
                let writers_empty = pipe
                    .write_handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_empty();
                if writers_empty {
                    drop(pg);
                    if !overlapped.is_null() {
                        complete_guest_overlapped_status(&env, h, overlapped, 0xC000_014Bu64, 0);
                    }
                    set_last_error(ERROR_BROKEN_PIPE);
                    return 0;
                }
                if !overlapped.is_null() && bytes_to_read > 0 {
                    let ov_u64 = overlapped.cast::<u64>();
                    *ov_u64 = u64::from(STATUS_PENDING_NT as u32);
                    *ov_u64.add(1) = 0;
                    pipe.pending_reads
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push_back(PendingPipeRead {
                            file_h: h,
                            buf_addr: buf as usize,
                            bytes_to_read: bytes_to_read as usize,
                            overlapped_addr: overlapped as usize,
                        });
                    drop(pg);
                    set_last_error(ERROR_IO_PENDING_ERR);
                    return 0;
                }
                if let Some(code) = process_exit_code_if_exited(&env) {
                    drop(pg);
                    exit_current_guest_thread(code);
                }
                drop(pg);
                let still_open = env
                    .named_pipes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .contains_key(&h);
                if !still_open {
                    set_last_error(ERROR_INVALID_HANDLE);
                    return 0;
                }
                pg = pipe
                    .buffer
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !pg.is_empty() {
                    break;
                }
                if pipe
                    .write_handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_empty()
                {
                    continue;
                }
                let (next_pg, _) = pipe
                    .cv
                    .wait_timeout(pg, Duration::from_millis(20))
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                pg = next_pg;
            }
            let slice = std::slice::from_raw_parts_mut(buf, bytes_to_read as usize);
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
            return 1;
        }
        let slice = std::slice::from_raw_parts_mut(buf, bytes_to_read as usize);
        let read_buf = pipe.read_buf_for(h);
        if bytes_to_read > 0 && !overlapped.is_null() {
            // Lock `pending_reads` before `read_buf` to match `drain_pending_pipe_reads`
            // and avoid ABBA deadlocks under concurrent `-jN` subprocess I/O.
            let mut pending = pipe
                .pending_reads
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut pg = read_buf
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !pg.is_empty() {
                let n = pg.len().min(slice.len());
                for slot in &mut slice[..n] {
                    *slot = pg.pop_front().unwrap_or(0);
                }
                drop(pg);
                drop(pending);
                if !bytes_read.is_null() {
                    *bytes_read = n as u32;
                }
                complete_guest_overlapped(&env, h, overlapped, n as u32);
                return 1;
            }
            if pipe.is_client_writers_broken(h) {
                drop(pg);
                drop(pending);
                set_last_error(ERROR_BROKEN_PIPE);
                return 0;
            }
            let ov_u64 = overlapped.cast::<u64>();
            *ov_u64 = u64::from(STATUS_PENDING_NT as u32);
            *ov_u64.add(1) = 0;
            pending.push_back(PendingPipeRead {
                file_h: h,
                buf_addr: buf as usize,
                bytes_to_read: bytes_to_read as usize,
                overlapped_addr: overlapped as usize,
            });
            drop(pg);
            drop(pending);
            set_last_error(ERROR_IO_PENDING_ERR);
            return 0;
        }
        let mut pg = read_buf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while pg.is_empty() && bytes_to_read > 0 && overlapped.is_null() {
            if pipe.is_client_writers_broken(h) {
                drop(pg);
                set_last_error(ERROR_BROKEN_PIPE);
                return 0;
            }
            if let Some(code) = process_exit_code_if_exited(&env) {
                drop(pg);
                exit_current_guest_thread(code);
            }
            drop(pg);
            let still_open = env
                .named_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&h);
            if !still_open {
                set_last_error(ERROR_INVALID_HANDLE);
                return 0;
            }
            pg = read_buf
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !pg.is_empty() {
                break;
            }
            if pipe.is_client_writers_broken(h) {
                continue;
            }
            let (next_pg, _) = pipe
                .cv
                .wait_timeout(pg, Duration::from_millis(20))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pg = next_pg;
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
                1
            }
            Err(err) => {
                set_last_error(io_err_to_win32(&err));
                0
            }
        };
    }
    let write_pipe_opt = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    if let Some(pipe) = write_pipe_opt {
        let mut pg = pipe
            .write_buf_for(h)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pg.extend(slice);
        drop(pg);
        drain_pending_pipe_reads(&env, &pipe);
        pipe.cv.notify_all();
        if !bytes_written.is_null() {
            *bytes_written = slice.len() as u32;
        }
        if !overlapped.is_null() {
            complete_guest_overlapped(&env, h, overlapped, slice.len() as u32);
        }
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
        set_last_error(0);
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
        al_hle::win64_os_ext::default_os_ext()
            .uv_ext
            .release_handle_locks(h as usize);
        if Arc::strong_count(&removed) == 1 {
            let guard = removed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.delete_on_close {
                if guard.host_path.is_dir() {
                    let _ = fs::remove_dir(&guard.host_path);
                } else {
                    let _ = fs::remove_file(&guard.host_path);
                }
            }
        }
        return 1;
    }
    let removed_pipe = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h);
    if let Some(pipe) = removed_pipe {
        pipe.remove_writer_handle(h);
        if !pipe.is_anon {
            let no_servers_left = {
                let mut servers = pipe
                    .server_handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                servers.remove(&h);
                servers.is_empty()
            };
            if no_servers_left {
                // Match Win32 named-pipe lifetime: once the last server handle closes,
                // release the name so a subsequent CreateNamedPipe with the same name
                // gets a fresh unconnected instance instead of ERROR_PIPE_CONNECTED (535).
                env.named_pipe_names
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .retain(|_, v| !Arc::ptr_eq(v, &pipe));
            }
        }
        drain_pending_pipe_reads(&env, &pipe);
        pipe.cv.notify_all();
        pipe.pending_reads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|r| r.file_h != h);
        pipe.pending_connects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|&(srv_h, _)| srv_h != h);
        return 1;
    }
    if env
        .toolhelp_snapshots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h)
        .is_some()
    {
        return 1;
    }
    if env
        .file_mappings
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h)
        .is_some()
    {
        return 1;
    }
    if env
        .async_io
        .close_port(IoCompletionPortHandle(h), &env.recorder)
    {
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
    if close_conpty_child_handle(
        &mut env
            .conpty_children
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        &mut env
            .conpty_child_threads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        h,
    ) {
        return 1;
    }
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
    if ok {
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
        let known = matches!(
            fh_u64,
            STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
        ) || env
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&fh_u64)
            || env
                .named_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&fh_u64)
            || env.winsock.socket_family(fh_u64).is_some();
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
    } else if (internal & 0xFFFF_FFFF) == 0xC000_014B {
        set_last_error(ERROR_BROKEN_PIPE);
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
    let is_sock = env.winsock.socket_family(h).is_some();
    let valid = matches!(
        h,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) || env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h)
        || env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&h)
        || is_sock;
    if !valid {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if is_sock {
        let _ = al_hle::win64_os_ext::uv_ext::cancel_socket_io(h, overlapped);
    }
    if !overlapped.is_null() {
        if let Some(pipe) = env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&h)
            .cloned()
        {
            pipe.pending_reads
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|r| !(r.file_h == h && r.overlapped_addr == overlapped as usize));
        }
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
    if !completion_routine.is_null() {
        let cb: unsafe extern "win64" fn(u32, u32, *mut c_void) =
            std::mem::transmute(completion_routine);
        cb(0, transferred, overlapped);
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
        Arc::clone(
            by_name
                .entry(key)
                .or_insert_with(|| Arc::new(LinuxPipeState::new_named())),
        )
    } else {
        Arc::new(LinuxPipeState::new_named())
    };
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    pipe.server_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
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
        pipe.reply_buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        pipe.pending_connects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        pipe.client_connected.store(false, Ordering::Release);
        if pipe
            .write_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty()
        {
            pipe.had_client_writer.store(false, Ordering::Release);
        }
        pipe.cv.notify_all();
        al_hle::win64_os_ext::default_os_ext()
            .godot_kernel32_final
            .notify_pipe_disconnected(h);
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
                pipes.insert(dup, Arc::clone(&arc));
                (dup, arc)
            })
        };
        if let Some((dup, arc)) = dup_pipe {
            let mut writers = arc
                .write_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if writers.contains(&h) {
                writers.insert(dup);
            }
            drop(writers);
            if !arc.is_anon {
                let mut servers = arc
                    .server_handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if servers.contains(&h) {
                    servers.insert(dup);
                }
            }
            dup
        } else if let Some(dup_child) = {
            let mut children = env
                .conpty_children
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            children.get(&h).cloned().map(|arc| {
                let dup = env.next_handle.fetch_add(1, Ordering::Relaxed);
                children.insert(dup, arc);
                dup
            })
        } {
            dup_child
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
    let fid = host_file_id_u64(&meta, h);
    buf[44..48].copy_from_slice(&((fid >> 32) as u32).to_le_bytes()); // nFileIndexHigh
    buf[48..52].copy_from_slice(&(fid as u32).to_le_bytes()); // nFileIndexLow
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

fn has_parent_or_trailing_dot_escape(raw: &str) -> bool {
    raw.split(['\\', '/']).any(|seg| {
        let trimmed = seg.trim_end_matches(' ');
        trimmed == ".."
    })
}

fn resolve_relative_rename_target(base_dir: &Path, raw_name: &str) -> Result<PathBuf, u32> {
    if raw_name.is_empty()
        || raw_name.contains('\0')
        || raw_name.starts_with(['\\', '/'])
        || has_parent_or_trailing_dot_escape(raw_name)
    {
        return Err(ERROR_ACCESS_DENIED);
    }
    let bytes = raw_name.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let mut joined = base_dir.to_path_buf();
    for seg in raw_name.split(['\\', '/']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg.contains(':') {
            return Err(ERROR_INVALID_PARAMETER);
        }
        joined.push(seg);
    }
    if joined == base_dir {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let Some(parent) = joined.parent() else {
        return Err(ERROR_PATH_NOT_FOUND);
    };
    if !parent.exists() {
        return Err(ERROR_PATH_NOT_FOUND);
    }
    if let (Ok(canon_base), Ok(canon_parent)) =
        (fs::canonicalize(base_dir), fs::canonicalize(parent))
    {
        if !canon_parent.starts_with(&canon_base) {
            return Err(ERROR_ACCESS_DENIED);
        }
    }
    Ok(joined)
}

unsafe fn parse_file_rename_info(
    in_info: *const u8,
    buf_size: u32,
    is_ex: bool,
) -> Result<(bool, u64, String), (u32, i32)> {
    const HEADER_LEN: usize = 20;
    if (buf_size as usize) < HEADER_LEN {
        return Err((ERROR_INVALID_PARAMETER, STATUS_INFO_LENGTH_MISMATCH_NT));
    }
    let header = std::slice::from_raw_parts(in_info, HEADER_LEN);
    let replace_if_exists = if is_ex {
        let flags = u32::from_le_bytes(header[0..4].try_into().unwrap_or([0; 4]));
        (flags & FILE_RENAME_FLAG_REPLACE_IF_EXISTS) != 0
    } else {
        header[0] != 0
    };
    let root_directory = u64::from_le_bytes(header[8..16].try_into().unwrap_or([0; 8]));
    let file_name_length = u32::from_le_bytes(header[16..20].try_into().unwrap_or([0; 4]));
    if file_name_length < 2 || file_name_length % 2 != 0 {
        return Err((ERROR_INVALID_PARAMETER, STATUS_INVALID_PARAMETER_NT));
    }
    let Some(end_offset) = HEADER_LEN.checked_add(file_name_length as usize) else {
        return Err((ERROR_INVALID_PARAMETER, STATUS_INVALID_PARAMETER_NT));
    };
    if end_offset > buf_size as usize {
        return Err((ERROR_INVALID_PARAMETER, STATUS_INFO_LENGTH_MISMATCH_NT));
    }
    let unit_count = (file_name_length / 2) as usize;
    let name_ptr = in_info.add(HEADER_LEN);
    let mut units = Vec::with_capacity(unit_count);
    for i in 0..unit_count {
        units.push(ptr::read_unaligned(name_ptr.add(i * 2).cast::<u16>()));
    }
    let raw_name = String::from_utf16_lossy(&units);
    if raw_name.is_empty() || raw_name.contains('\0') {
        return Err((ERROR_INVALID_PARAMETER, STATUS_INVALID_PARAMETER_NT));
    }
    Ok((replace_if_exists, root_directory, raw_name))
}

fn rename_open_file_handle(
    env: &LinuxExecEnv,
    h: u64,
    entry: &Arc<Mutex<LinuxOpenFile>>,
    replace_if_exists: bool,
    root_directory: u64,
    raw_name: &str,
) -> Result<(), (u32, i32)> {
    if raw_name.is_empty() || raw_name.contains('\0') {
        return Err((ERROR_INVALID_PARAMETER, STATUS_INVALID_PARAMETER_NT));
    }
    // Resolve RootDirectory path before locking `entry` so two handles cannot deadlock.
    let root_base_dir = if root_directory != 0 && root_directory != h {
        let root_entry = env
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&root_directory)
            .cloned()
            .ok_or((ERROR_INVALID_HANDLE, STATUS_INVALID_HANDLE_NT))?;
        let rg = root_entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(rg.host_path.clone())
    } else {
        None
    };

    let mut guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let src_path = guard.host_path.clone();
    if src_path == Path::new(INVALID_GUEST_HOST_PATH) {
        return Err((ERROR_ACCESS_DENIED, STATUS_ACCESS_DENIED_NT));
    }
    let src_meta = fs::symlink_metadata(&src_path).map_err(|err| {
        let w = io_err_to_win32(&err);
        (w, win32_err_to_ntstatus(w))
    })?;

    let dst_path = if root_directory != 0 {
        let base_dir = root_base_dir.as_deref().unwrap_or(src_path.as_path());
        resolve_relative_rename_target(base_dir, raw_name)
            .map_err(|w| (w, win32_err_to_ntstatus(w)))?
    } else {
        if has_parent_or_trailing_dot_escape(raw_name) {
            return Err((ERROR_ACCESS_DENIED, STATUS_ACCESS_DENIED_NT));
        }
        let resolved = resolve_linux_path(env, raw_name);
        if resolved == Path::new(INVALID_GUEST_HOST_PATH) {
            return Err((ERROR_ACCESS_DENIED, STATUS_ACCESS_DENIED_NT));
        }
        if !resolved.parent().is_some_and(Path::exists) {
            return Err((ERROR_PATH_NOT_FOUND, STATUS_OBJECT_PATH_NOT_FOUND_NT));
        }
        resolved
    };

    if src_path == dst_path {
        return Ok(());
    }

    if let Ok(dst_meta) = fs::symlink_metadata(&dst_path) {
        if !replace_if_exists {
            return Err((ERROR_ALREADY_EXISTS, STATUS_OBJECT_NAME_COLLISION_NT));
        }
        if src_meta.is_dir() && !dst_meta.is_dir() {
            return Err((ERROR_DIRECTORY, STATUS_NOT_A_DIRECTORY_NT));
        }
        if !src_meta.is_dir() && dst_meta.is_dir() {
            return Err((ERROR_ACCESS_DENIED, STATUS_FILE_IS_A_DIRECTORY_NT));
        }
        if src_meta.is_dir()
            && dst_meta.is_dir()
            && fs::read_dir(&dst_path).is_ok_and(|mut it| it.next().is_some())
        {
            return Err((ERROR_DIR_NOT_EMPTY, STATUS_DIRECTORY_NOT_EMPTY_NT));
        }
    }

    fs::rename(&src_path, &dst_path).map_err(|err| {
        let w = io_err_to_win32(&err);
        (w, win32_err_to_ntstatus(w))
    })?;
    guard.host_path = dst_path;
    Ok(())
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
    env.recorder.record_hle_call(
        "KERNEL32.dll",
        "SetFileInformationByHandle",
        HleCallDisposition::Handled,
    );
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
    if matches!(info_class, FILE_INFO_RENAME | FILE_INFO_RENAME_EX) {
        let is_ex = info_class == FILE_INFO_RENAME_EX;
        let (replace_if_exists, root_dir, raw_name) =
            match parse_file_rename_info(in_info, buf_size, is_ex) {
                Ok(parsed) => parsed,
                Err((win_err, _)) => {
                    set_last_error(win_err);
                    return 0;
                }
            };
        return match rename_open_file_handle(
            &env,
            h,
            &entry,
            replace_if_exists,
            root_dir,
            &raw_name,
        ) {
            Ok(()) => {
                set_last_error(0);
                1
            }
            Err((win_err, _)) => {
                set_last_error(win_err);
                0
            }
        };
    }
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
            let mut has_time = false;
            if let Some(st) = filetime_100ns_to_system_time(at) {
                times = times.set_accessed(st);
                has_time = true;
            }
            if let Some(st) = filetime_100ns_to_system_time(wt) {
                times = times.set_modified(st);
                has_time = true;
            }
            if has_time {
                let _ = guard.file.set_times(times);
            }
            set_last_error(0);
            1
        }
        FILE_INFO_DISPOSITION => {
            if (buf_size as usize) < 1 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            guard.delete_on_close = ptr::read_unaligned(in_info) != 0;
            set_last_error(0);
            1
        }
        FILE_INFO_DISPOSITION_EX => {
            if (buf_size as usize) < 4 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let flags = ptr::read_unaligned(in_info.cast::<u32>());
            guard.delete_on_close = (flags & FILE_DISPOSITION_FLAG_DELETE) != 0;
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
    let mut has_time = false;
    if !last_access_time.is_null() {
        if let Some(st) = filetime_100ns_to_system_time(*last_access_time) {
            times = times.set_accessed(st);
            has_time = true;
        }
    }
    if !last_write_time.is_null() {
        if let Some(st) = filetime_100ns_to_system_time(*last_write_time) {
            times = times.set_modified(st);
            has_time = true;
        }
    }
    if !has_time {
        // Win32 SetFileTime does not clear LastError on success.
        return 1;
    }
    match guard.file.set_times(times) {
        Ok(()) => {
            // Win32 SetFileTime preserves LastError on success (e.g. ERROR_ALREADY_EXISTS
            // from CreateFileW must survive across SetFileTime).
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

fn set_file_attributes_impl(
    env: &LinuxExecEnv,
    api_name: &'static str,
    raw: &str,
    attrs: u32,
) -> i32 {
    const FILE_ATTRIBUTE_READONLY: u32 = 0x0000_0001;
    env.recorder
        .record_hle_call("KERNEL32.dll", api_name, HleCallDisposition::Handled);
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let host_path = resolve_linux_path(env, trimmed);
    if host_path == Path::new(INVALID_GUEST_HOST_PATH) {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    let meta = match fs::metadata(&host_path) {
        Ok(m) => m,
        Err(err) => {
            set_last_error(io_err_to_win32(&err));
            return 0;
        }
    };
    let mut perms = meta.permissions();
    let want_readonly = (attrs & FILE_ATTRIBUTE_READONLY) != 0;
    if perms.readonly() != want_readonly {
        perms.set_readonly(want_readonly);
        if let Err(err) = fs::set_permissions(&host_path, perms) {
            set_last_error(io_err_to_win32(&err));
            return 0;
        }
    }
    set_last_error(0);
    1
}

unsafe extern "win64" fn hle_set_file_attributes_w(path: *const u16, attrs: u32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let Some(raw) = read_wstr(path) else {
        env.recorder.record_hle_call(
            "KERNEL32.dll",
            "SetFileAttributesW",
            HleCallDisposition::Handled,
        );
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    set_file_attributes_impl(&env, "SetFileAttributesW", &raw, attrs)
}

unsafe extern "win64" fn hle_set_file_attributes_a(path: *const u8, attrs: u32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let Some(raw) = read_cstr(path) else {
        env.recorder.record_hle_call(
            "KERNEL32.dll",
            "SetFileAttributesA",
            HleCallDisposition::Handled,
        );
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    set_file_attributes_impl(&env, "SetFileAttributesA", &raw, attrs)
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
    if removed {
        return 1;
    }
    i32::from(al_hle::win64_os_ext::cli_batch14_ext::close_stream_find_handle(h_find))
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

unsafe extern "win64" fn hle_move_file_with_progress_w(
    src: *const u16,
    dst: *const u16,
    _progress_routine: *const c_void,
    _data: *mut c_void,
    flags: u32,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    move_file_impl(
        &env,
        "MoveFileWithProgressW",
        read_wstr(src),
        dst.is_null(),
        if dst.is_null() { None } else { read_wstr(dst) },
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

unsafe extern "win64" fn hle_get_system_time_adjustment(
    lp_time_adjustment: *mut u32,
    lp_time_increment: *mut u32,
    lp_time_adjustment_disabled: *mut i32,
) -> i32 {
    if lp_time_adjustment.is_null()
        || lp_time_increment.is_null()
        || lp_time_adjustment_disabled.is_null()
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Nominal 15.625 ms clock tick in 100 ns units.
    *lp_time_adjustment = 156_250;
    *lp_time_increment = 156_250;
    *lp_time_adjustment_disabled = 1;
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "kernel32.dll",
            "GetSystemTimeAdjustment",
            HleCallDisposition::Handled,
        );
    }
    1
}

unsafe extern "win64" fn hle_set_system_time(_lp_system_time: *const c_void) -> i32 {
    const ERROR_PRIVILEGE_NOT_HELD: u32 = 1314;
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("kernel32.dll", "SetSystemTime", HleCallDisposition::Handled);
    }
    set_last_error(ERROR_PRIVILEGE_NOT_HELD);
    0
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
            ERROR_BROKEN_PIPE => 0xC000_014Bu32 as i32, // STATUS_PIPE_BROKEN
            ERROR_ACCESS_DENIED => 0xC000_0022u32 as i32, // STATUS_ACCESS_DENIED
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

fn resolve_linux_hle_target(
    env: &LinuxExecEnv,
    canonical_dll: &str,
    symbol_name: &str,
) -> Option<u64> {
    if canonical_dll == "ntdll.dll" && symbol_name == "NtSetInformationFile" {
        return Some(hle_nt_set_information_file as *const () as usize as u64);
    }
    if matches!(canonical_dll, "kernel32.dll" | "kernelbase.dll") {
        match symbol_name {
            "CreateProcessA" => return Some(hle_create_process_a as *const () as usize as u64),
            "CreateProcessW" => return Some(hle_create_process_w as *const () as usize as u64),
            "ConnectNamedPipe" => return Some(hle_connect_named_pipe as *const () as usize as u64),
            "MoveFileWithProgressW" => {
                return Some(hle_move_file_with_progress_w as *const () as usize as u64);
            }
            _ => {}
        }
    }
    if canonical_dll == "ntdll.dll" {
        match symbol_name {
            "NtOpenFile" => return Some(hle_nt_open_file as *const () as usize as u64),
            "NtCreateNamedPipeFile" => {
                return Some(hle_nt_create_named_pipe_file as *const () as usize as u64);
            }
            _ => {}
        }
    }
    hle_target_addr_for(env, canonical_dll, symbol_name)
}

unsafe extern "win64" fn hle_nt_set_information_file(
    file_handle: *mut c_void,
    io_status_block: *mut [u64; 2],
    file_information: *const u8,
    length: u32,
    file_information_class: u32,
) -> i32 {
    if matches!(
        file_information_class,
        NT_FILE_POSITION_INFORMATION | NT_FILE_RENAME_INFORMATION | NT_FILE_RENAME_INFORMATION_EX
    ) {
        let Some(env) = LinuxExecEnv::get_env() else {
            return STATUS_UNSUCCESSFUL_NT;
        };
        let h = file_handle as usize as u64;
        if h == 0 || h == u64::MAX {
            env.recorder.record_hle_call(
                "ntdll.dll",
                "NtSetInformationFile",
                HleCallDisposition::Handled,
            );
            return STATUS_INVALID_HANDLE_NT;
        }
        if io_status_block.is_null() || (length > 0 && file_information.is_null()) {
            env.recorder.record_hle_call(
                "ntdll.dll",
                "NtSetInformationFile",
                HleCallDisposition::Handled,
            );
            return STATUS_INVALID_PARAMETER_NT;
        }
        let entry = env
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&h)
            .cloned();
        if file_information_class == NT_FILE_POSITION_INFORMATION {
            env.recorder.record_hle_call(
                "ntdll.dll",
                "NtSetInformationFile",
                HleCallDisposition::Handled,
            );
            let status = if length < 8 || file_information.is_null() {
                STATUS_INFO_LENGTH_MISMATCH_NT
            } else {
                let offset = ptr::read_unaligned(file_information.cast::<i64>());
                if offset < 0 {
                    STATUS_INVALID_PARAMETER_NT
                } else if let Some(entry) = entry {
                    let mut guard = entry
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    match guard.file.seek(SeekFrom::Start(offset as u64)) {
                        Ok(new_pos) => {
                            guard.cursor = new_pos;
                            STATUS_SUCCESS
                        }
                        Err(err) => win32_err_to_ntstatus(io_err_to_win32(&err)),
                    }
                } else {
                    STATUS_INVALID_HANDLE_NT
                }
            };
            *io_status_block = [status as i64 as u64, 0];
            return status;
        }
        if let Some(entry) = entry {
            env.recorder.record_hle_call(
                "ntdll.dll",
                "NtSetInformationFile",
                HleCallDisposition::Handled,
            );
            let is_ex = file_information_class == NT_FILE_RENAME_INFORMATION_EX;
            let status = match parse_file_rename_info(file_information, length, is_ex) {
                Ok((replace_if_exists, root_dir, raw_name)) => {
                    match rename_open_file_handle(
                        &env,
                        h,
                        &entry,
                        replace_if_exists,
                        root_dir,
                        &raw_name,
                    ) {
                        Ok(()) => STATUS_SUCCESS,
                        Err((_, nts)) => nts,
                    }
                }
                Err((_, nts)) => nts,
            };
            *io_status_block = [status as i64 as u64, 0];
            return status;
        }
    }
    let fallback: unsafe extern "win64" fn(*mut c_void, *mut [u64; 2], *const u8, u32, u32) -> i32 =
        std::mem::transmute(
            al_hle::win64_os_ext::uv_ext::hle_nt_set_information_file as *const () as usize,
        );
    fallback(
        file_handle,
        io_status_block,
        file_information,
        length,
        file_information_class,
    )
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
    code_page: u32,
    flags: u32,
    mb_str: *const u8,
    mb_len: i32,
    wc_str: *mut u16,
    wc_len: i32,
) -> i32 {
    const ERROR_NO_UNICODE_TRANSLATION: u32 = 1113;
    const MB_ERR_INVALID_CHARS: u32 = 0x0000_0008;
    const CP_ISO_8859_1: u32 = 28591;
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
    let units: Vec<u16> = if code_page == CP_ISO_8859_1 {
        bytes.into_iter().map(u16::from).collect()
    } else if (flags & MB_ERR_INVALID_CHARS) != 0 {
        match std::str::from_utf8(&bytes) {
            Ok(text) => text.encode_utf16().collect(),
            Err(_) => {
                set_last_error(ERROR_NO_UNICODE_TRANSLATION);
                return 0;
            }
        }
    } else {
        String::from_utf8_lossy(&bytes).encode_utf16().collect()
    };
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
    code_page: u32,
    flags: u32,
    wc_str: *const u16,
    wc_len: i32,
    mb_str: *mut u8,
    mb_len: i32,
    default_char: *const u8,
    used_default: *mut i32,
) -> i32 {
    const ERROR_NO_UNICODE_TRANSLATION: u32 = 1113;
    const WC_ERR_INVALID_CHARS: u32 = 0x0000_0080;
    const CP_ISO_8859_1: u32 = 28591;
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
    let bytes: Vec<u8> = if code_page == CP_ISO_8859_1 {
        let fallback = if default_char.is_null() {
            b'?'
        } else {
            *default_char
        };
        let mut any_default = false;
        let mut out = Vec::with_capacity(units.len());
        for res in char::decode_utf16(units.iter().copied()) {
            match res {
                Ok(ch) if u32::from(ch) <= 0xFF => out.push(ch as u8),
                Ok(_) | Err(_) => {
                    any_default = true;
                    out.push(fallback);
                }
            }
        }
        if !used_default.is_null() {
            *used_default = i32::from(any_default);
        }
        out
    } else if (flags & WC_ERR_INVALID_CHARS) != 0 {
        let mut text = String::with_capacity(units.len());
        for res in char::decode_utf16(units.iter().copied()) {
            match res {
                Ok(ch) => text.push(ch),
                Err(_) => {
                    set_last_error(ERROR_NO_UNICODE_TRANSLATION);
                    return 0;
                }
            }
        }
        text.into_bytes()
    } else {
        String::from_utf16_lossy(&units).into_bytes()
    };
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

const STATUS_LONGJUMP: u32 = 0x8000_0026;
const WIN64_JUMP_BUFFER_SIZE: usize = 0x100;

/// Extracts and validates the Win64 `_JUMP_BUFFER` pointer when `RtlUnwind` / `RtlUnwindEx`
/// is invoked for MSVC `STATUS_LONGJUMP` (e.g. `setjmpex` / `longjmp` used by embedded Lua).
fn extract_longjmp_target(mem: &LinuxExecMem, exception_record: *mut u8) -> Option<*const u8> {
    let exc_addr = exception_record as usize as u64;
    if exc_addr == 0 {
        return None;
    }
    let mut header = [0u8; 0x28];
    if !mem.read_bytes(exc_addr, &mut header) {
        return None;
    }
    let code = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    if code != STATUS_LONGJUMP {
        return None;
    }
    let num_params = u32::from_le_bytes([header[0x18], header[0x19], header[0x1A], header[0x1B]]);
    if num_params < 1 {
        return None;
    }
    let jmp_buf = u64::from_le_bytes([
        header[0x20],
        header[0x21],
        header[0x22],
        header[0x23],
        header[0x24],
        header[0x25],
        header[0x26],
        header[0x27],
    ]);
    if jmp_buf == 0 {
        return None;
    }
    let mut buf_check = [0u8; WIN64_JUMP_BUFFER_SIZE];
    if !mem.read_bytes(jmp_buf, &mut buf_check) {
        return None;
    }
    let target_rip = u64::from_le_bytes([
        buf_check[0x50],
        buf_check[0x51],
        buf_check[0x52],
        buf_check[0x53],
        buf_check[0x54],
        buf_check[0x55],
        buf_check[0x56],
        buf_check[0x57],
    ]);
    if target_rip == 0 || !mem.is_executable(target_rip) {
        return None;
    }
    Some(jmp_buf as usize as *const u8)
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
    let longjmp_target = {
        let mem = LinuxExecMem::new();
        if let Some(disp) = active_seh_dispatcher() {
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
        extract_longjmp_target(&mem, exception_record)
    };
    if let Some(jmp_buf) = longjmp_target {
        let val = if return_value == 0 {
            1
        } else {
            return_value as i32
        };
        hle_crt_longjmp(jmp_buf, val);
    }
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

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "win64" fn restore_win64_context_and_jump(
    _ctx: *const u8,
    _target_ip: u64,
    _return_value: u64,
) -> ! {
    // Win64 `CONTEXT` offsets: RBX=0x90, RSP=0x98, RBP=0xA0, RSI=0xA8, RDI=0xB0,
    // R12=0xD8, R13=0xE0, R14=0xE8, R15=0xF0, XMM6..XMM15=0x200..0x290.
    core::arch::naked_asm!(
        "mov rbx, [rcx + 0x90]",
        "mov rsp, [rcx + 0x98]",
        "mov rbp, [rcx + 0xA0]",
        "mov rsi, [rcx + 0xA8]",
        "mov rdi, [rcx + 0xB0]",
        "mov r12, [rcx + 0xD8]",
        "mov r13, [rcx + 0xE0]",
        "mov r14, [rcx + 0xE8]",
        "mov r15, [rcx + 0xF0]",
        "movdqu xmm6,  [rcx + 0x200]",
        "movdqu xmm7,  [rcx + 0x210]",
        "movdqu xmm8,  [rcx + 0x220]",
        "movdqu xmm9,  [rcx + 0x230]",
        "movdqu xmm10, [rcx + 0x240]",
        "movdqu xmm11, [rcx + 0x250]",
        "movdqu xmm12, [rcx + 0x260]",
        "movdqu xmm13, [rcx + 0x270]",
        "movdqu xmm14, [rcx + 0x280]",
        "movdqu xmm15, [rcx + 0x290]",
        "mov r10, rdx",
        "mov rdx, [rcx + 0x88]",
        "mov rax, r8",
        "jmp r10",
    );
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "win64" fn restore_win64_context_and_jump(
    _ctx: *const u8,
    _target_ip: u64,
    return_value: u64,
) -> ! {
    exit_current_guest_thread(return_value as u32)
}

thread_local! {
    /// Holds the captured guest `CONTEXT` of an in-flight `RaiseException` call so that
    /// `RtlUnwindEx` invoked from a language-specific SEH handler (e.g. LuaJIT's
    /// `lj_err_unwind_win`) begins unwinding from the guest caller of `RaiseException`
    /// rather than stalling on our host Rust `hle_raise_exception_inner` ELF frame.
    static ACTIVE_RAISE_EXCEPTION_CONTEXT: std::cell::RefCell<Option<[u8; WIN64_CONTEXT_SIZE]>> =
        const { std::cell::RefCell::new(None) };
    /// Holds the starting guest `CONTEXT` of an outer `RtlUnwindEx` call so nested
    /// collided unwinds (such as LLVM libunwind's `STATUS_GCC_UNWIND` called with an
    /// uninitialized scratch `CONTEXT` during `_Unwind_Resume`) unwind from the real
    /// guest context instead of a host Rust frame.
    static ACTIVE_UNWIND_START_CONTEXT: std::cell::RefCell<Option<[u8; WIN64_CONTEXT_SIZE]>> =
        const { std::cell::RefCell::new(None) };
}

fn has_prepopulated_win64_context(mem: &LinuxExecMem, ctx_addr: u64) -> bool {
    let mut flags_raw = [0u8; 4];
    let mut rsp_raw = [0u8; 8];
    let mut rip_raw = [0u8; 8];
    if !mem.read_bytes(ctx_addr + 0x30, &mut flags_raw)
        || !mem.read_bytes(ctx_addr + 0x98, &mut rsp_raw)
        || !mem.read_bytes(ctx_addr + 0xF8, &mut rip_raw)
    {
        return false;
    }
    let flags = u32::from_le_bytes(flags_raw);
    let rsp = u64::from_le_bytes(rsp_raw);
    let rip = u64::from_le_bytes(rip_raw);
    const CONTEXT_CONTROL_MASK: u32 = 0x0010_0001;
    (flags & CONTEXT_CONTROL_MASK) == CONTEXT_CONTROL_MASK
        && rsp != 0
        && rip != 0
        && mem.is_executable(rip)
}

unsafe extern "win64" fn hle_rtl_unwind_ex_inner(
    target_frame: u64,
    target_ip: u64,
    exception_record: *mut u8,
    return_value: u64,
    context_record: *mut u8,
    history_table: *mut u8,
    regs: *const CapturedRegisters,
) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("ntdll.dll", "RtlUnwindEx", HleCallDisposition::Handled);
    }
    let (longjmp_target, resume_ip) = {
        let mem = LinuxExecMem::new();
        let mut final_ip = target_ip;
        let mut should_jump = false;
        let ctx_addr = context_record as usize as u64;
        let exc_addr = exception_record as usize as u64;
        let hist_addr = history_table as usize as u64;
        if let Some(disp) = active_seh_dispatcher() {
            // If `RtlUnwindEx` was invoked by an SEH handler during `RaiseException` dispatch,
            // seed `context_record` from the guest exception site so unwinding walks guest
            // `.pdata` frames cleanly across our Rust `hle_raise_exception_inner` frame.
            // Keep the TLS context alive across nested/collided `RtlUnwindEx` calls (such as
            // LLVM libunwind's `STATUS_GCC_UNWIND` transfer to a C++ landing pad); the outer
            // `hle_raise_exception_inner` frame restores it on exit.
            let active_exc_ctx = ACTIVE_RAISE_EXCEPTION_CONTEXT.with(|c| *c.borrow());
            let from_raise_exception = active_exc_ctx.is_some();
            // Validate caller buffers before mutating `context_record` so invalid-pointer
            // calls leave caller memory untouched.
            let valid_ptrs = ctx_addr != 0
                && mem.can_write(ctx_addr, WIN64_CONTEXT_SIZE)
                && (exc_addr == 0 || mem.can_write(exc_addr, WIN64_EXCEPTION_RECORD_SIZE))
                && (hist_addr == 0 || mem.can_write(hist_addr, WIN64_UNWIND_HISTORY_TABLE_SIZE));
            const STATUS_GCC_UNWIND_CODE: u32 = 0x2147_4343;
            let incoming_is_gcc_unwind = exc_addr != 0
                && Win64ExceptionRecord::read_from_guest(&mem, exc_addr)
                    .is_some_and(|exc| exc.exception_code == STATUS_GCC_UNWIND_CODE);
            let prev_unwind_ctx = ACTIVE_UNWIND_START_CONTEXT.with(|c| *c.borrow());
            let mut pushed_unwind_ctx = false;
            if valid_ptrs {
                if let Some(exc_ctx) = active_exc_ctx {
                    let _ = mem.write_bytes(ctx_addr, &exc_ctx);
                    ACTIVE_UNWIND_START_CONTEXT.with(|c| {
                        *c.borrow_mut() = Some(exc_ctx);
                    });
                    pushed_unwind_ctx = true;
                } else if incoming_is_gcc_unwind && prev_unwind_ctx.is_some() {
                    if let Some(outer_ctx) = prev_unwind_ctx {
                        let _ = mem.write_bytes(ctx_addr, &outer_ctx);
                    }
                } else if has_prepopulated_win64_context(&mem, ctx_addr) {
                    let mut start_ctx = [0u8; WIN64_CONTEXT_SIZE];
                    if mem.read_bytes(ctx_addr, &mut start_ctx) {
                        ACTIVE_UNWIND_START_CONTEXT.with(|c| {
                            *c.borrow_mut() = Some(start_ctx);
                        });
                        pushed_unwind_ctx = true;
                    }
                } else if let Some(outer_ctx) = prev_unwind_ctx {
                    let _ = mem.write_bytes(ctx_addr, &outer_ctx);
                } else if !regs.is_null() {
                    let snap = (*regs).to_snapshot();
                    let _ = disp.rtl_capture_context(&mem, ctx_addr, &snap);
                    let mut start_ctx = [0u8; WIN64_CONTEXT_SIZE];
                    if mem.read_bytes(ctx_addr, &mut start_ctx) {
                        ACTIVE_UNWIND_START_CONTEXT.with(|c| {
                            *c.borrow_mut() = Some(start_ctx);
                        });
                        pushed_unwind_ctx = true;
                    }
                }
            }
            let report = disp.rtl_unwind_ex(
                &mem,
                target_frame,
                target_ip,
                exc_addr,
                return_value,
                ctx_addr,
                hist_addr,
                |inv| invoke_unwind_language_handler(&mem, inv),
            );
            if pushed_unwind_ctx {
                ACTIVE_UNWIND_START_CONTEXT.with(|c| {
                    *c.borrow_mut() = prev_unwind_ctx;
                });
            }
            if report.target_reached && report.final_context.rip != 0 {
                final_ip = report.final_context.rip;
            }
            // Per Win64 `ntdll!RtlUnwindEx`, MSVC x64 `__CxxFrameHandler3` uses
            // `STATUS_UNWIND_CONSOLIDATE` (`0x80000029`) with `ExceptionInformation[0]`
            // pointing to a consolidation callback (`_CxxCallCatchBlock`) that runs
            // the `catch` funclet and returns the real continuation IP in `rax`.
            // LLVM `libunwind` uses `STATUS_GCC_UNWIND` (`0x21474343`) to transfer control
            // to the landing pad with `RAX = return_value` and `RDX = ExceptionInformation[3]`.
            const STATUS_UNWIND_CONSOLIDATE: u32 = 0x8000_0029;
            const STATUS_GCC_UNWIND: u32 = 0x2147_4343;
            let mut is_consolidate = false;
            let mut is_gcc_unwind = false;
            if exc_addr != 0 {
                if let Some(exc) = Win64ExceptionRecord::read_from_guest(&mem, exc_addr) {
                    if exc.exception_code == STATUS_UNWIND_CONSOLIDATE && exc.number_parameters >= 1
                    {
                        is_consolidate = true;
                        let cb_va = exc.exception_information[0];
                        if cb_va != 0 && mem.is_executable(cb_va) {
                            let cb: unsafe extern "win64" fn(*mut u8) -> u64 =
                                std::mem::transmute(cb_va as usize);
                            let cont_ip = cb(exception_record);
                            if cont_ip != 0 && mem.is_executable(cont_ip) {
                                final_ip = cont_ip;
                            }
                        }
                    } else if exc.exception_code == STATUS_GCC_UNWIND {
                        is_gcc_unwind = true;
                        if exc.number_parameters >= 4 && valid_ptrs {
                            let _ = mem.write_bytes(
                                ctx_addr + 0x88,
                                &exc.exception_information[3].to_le_bytes(),
                            );
                        }
                    }
                }
            }
            should_jump =
                report.target_reached && (from_raise_exception || is_consolidate || is_gcc_unwind);
        }
        let lj = extract_longjmp_target(&mem, exception_record);
        let resume = if should_jump
            && final_ip != 0
            && ctx_addr != 0
            && mem.is_executable(final_ip)
            && mem.can_write(ctx_addr, WIN64_CONTEXT_SIZE)
        {
            Some(final_ip)
        } else {
            None
        };
        (lj, resume)
    };
    if let Some(jmp_buf) = longjmp_target {
        let val = if return_value == 0 {
            1
        } else {
            return_value as i32
        };
        hle_crt_longjmp(jmp_buf, val);
    }
    if let Some(final_ip) = resume_ip {
        ACTIVE_RAISE_EXCEPTION_CONTEXT.with(|c| {
            *c.borrow_mut() = None;
        });
        ACTIVE_UNWIND_START_CONTEXT.with(|c| {
            *c.borrow_mut() = None;
        });
        restore_win64_context_and_jump(context_record, final_ip, return_value);
    }
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "win64" fn hle_rtl_unwind_ex(
    _target_frame: u64,
    _target_ip: u64,
    _exception_record: *mut u8,
    _return_value: u64,
    _context_record: *mut u8,
    _history_table: *mut u8,
) {
    core::arch::naked_asm!(
        "pushfq",
        "sub rsp, 0x1F0",
        "mov [rsp + 0x40], rax",
        "mov [rsp + 0x48], rcx",
        "mov [rsp + 0x50], rdx",
        "mov [rsp + 0x58], rbx",
        "lea rax, [rsp + 0x200]",
        "mov [rsp + 0x60], rax",
        "mov [rsp + 0x68], rbp",
        "mov [rsp + 0x70], rsi",
        "mov [rsp + 0x78], rdi",
        "mov [rsp + 0x80], r8",
        "mov [rsp + 0x88], r9",
        "mov [rsp + 0x90], r10",
        "mov [rsp + 0x98], r11",
        "mov [rsp + 0xA0], r12",
        "mov [rsp + 0xA8], r13",
        "mov [rsp + 0xB0], r14",
        "mov [rsp + 0xB8], r15",
        "mov rax, [rsp + 0x1F8]",
        "mov [rsp + 0xC0], rax",
        "mov eax, dword ptr [rsp + 0x1F0]",
        "mov dword ptr [rsp + 0xC8], eax",
        "stmxcsr dword ptr [rsp + 0xCC]",
        "mov eax, cs",
        "mov word ptr [rsp + 0xD0], ax",
        "mov eax, ds",
        "mov word ptr [rsp + 0xD2], ax",
        "mov eax, es",
        "mov word ptr [rsp + 0xD4], ax",
        "mov eax, fs",
        "mov word ptr [rsp + 0xD6], ax",
        "mov eax, gs",
        "mov word ptr [rsp + 0xD8], ax",
        "mov eax, ss",
        "mov word ptr [rsp + 0xDA], ax",
        "mov dword ptr [rsp + 0xDC], 0",
        "movdqu [rsp + 0xE0], xmm0",
        "movdqu [rsp + 0xF0], xmm1",
        "movdqu [rsp + 0x100], xmm2",
        "movdqu [rsp + 0x110], xmm3",
        "movdqu [rsp + 0x120], xmm4",
        "movdqu [rsp + 0x130], xmm5",
        "movdqu [rsp + 0x140], xmm6",
        "movdqu [rsp + 0x150], xmm7",
        "movdqu [rsp + 0x160], xmm8",
        "movdqu [rsp + 0x170], xmm9",
        "movdqu [rsp + 0x180], xmm10",
        "movdqu [rsp + 0x190], xmm11",
        "movdqu [rsp + 0x1A0], xmm12",
        "movdqu [rsp + 0x1B0], xmm13",
        "movdqu [rsp + 0x1C0], xmm14",
        "movdqu [rsp + 0x1D0], xmm15",
        "mov rax, [rsp + 0x220]",
        "mov [rsp + 0x20], rax",
        "mov rax, [rsp + 0x228]",
        "mov [rsp + 0x28], rax",
        "lea rax, [rsp + 0x40]",
        "mov [rsp + 0x30], rax",
        "cld",
        "call {inner}",
        "add rsp, 0x1F0",
        "popfq",
        "ret",
        inner = sym hle_rtl_unwind_ex_inner,
    );
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "win64" fn hle_rtl_unwind_ex(
    target_frame: u64,
    target_ip: u64,
    exception_record: *mut u8,
    return_value: u64,
    context_record: *mut u8,
    history_table: *mut u8,
) {
    hle_rtl_unwind_ex_inner(
        target_frame,
        target_ip,
        exception_record,
        return_value,
        context_record,
        history_table,
        ptr::null(),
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

unsafe extern "win64" fn hle_rtl_add_growable_function_table(
    dynamic_table: *mut *mut c_void,
    function_table: *mut RuntimeFunctionEntry,
    entry_count: u32,
    _maximum_entry_count: u32,
    range_base: u64,
    _range_end: u64,
) -> i32 {
    if dynamic_table.is_null() {
        return STATUS_INVALID_PARAMETER_NT;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return STATUS_INVALID_PARAMETER_NT;
    };
    env.recorder.record_hle_call(
        "ntdll.dll",
        "RtlAddGrowableFunctionTable",
        HleCallDisposition::Handled,
    );
    *dynamic_table = function_table.cast::<c_void>();
    if !function_table.is_null() && entry_count > 0 {
        let mem = LinuxExecMem::new();
        let _ = env.seh_dispatch.rtl_add_function_table(
            &mem,
            function_table as usize as u64,
            entry_count,
            range_base,
        );
    }
    STATUS_SUCCESS
}

unsafe extern "win64" fn hle_rtl_grow_function_table(
    _dynamic_table: *mut c_void,
    _new_entry_count: u32,
) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "ntdll.dll",
            "RtlGrowFunctionTable",
            HleCallDisposition::Handled,
        );
    }
}

unsafe extern "win64" fn hle_rtl_delete_growable_function_table(dynamic_table: *mut c_void) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    env.recorder.record_hle_call(
        "ntdll.dll",
        "RtlDeleteGrowableFunctionTable",
        HleCallDisposition::Handled,
    );
    if !dynamic_table.is_null() {
        let _ = env
            .seh_dispatch
            .rtl_delete_function_table(dynamic_table as usize as u64);
    }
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

const MS_VC_EXCEPTION: u32 = 0x406D_1388;
const DBG_PRINTEXCEPTION_C: u32 = 0x4001_0006;
const DBG_RIPEXCEPTION: u32 = 0x4001_0007;
const DBG_PRINTEXCEPTION_WIDE_C: u32 = 0x4001_000A;

fn is_continuable_debug_exception(code: u32, flags: u32) -> bool {
    const EXCEPTION_NONCONTINUABLE: u32 = 0x1;
    (flags & EXCEPTION_NONCONTINUABLE) == 0
        && matches!(
            code,
            MS_VC_EXCEPTION | DBG_PRINTEXCEPTION_C | DBG_RIPEXCEPTION | DBG_PRINTEXCEPTION_WIDE_C
        )
}

unsafe extern "win64" fn hle_raise_exception_inner(
    code: u32,
    flags: u32,
    num_args: u32,
    args: *const usize,
    regs: *const CapturedRegisters,
) {
    // Continuable thread-naming / debug-print exceptions (for example SDL3
    // SetThreadName raising MS_VC_EXCEPTION inside __try/__except) return
    // normally when no debugger is attached instead of terminating the thread.
    if is_continuable_debug_exception(code, flags) {
        if let Some(env) = LinuxExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "RaiseException",
                HleCallDisposition::Handled,
            );
        }
        return;
    }

    // Build the EXCEPTION_RECORD once so both VEH (first pass) and .pdata SEH see it.
    let clamped = (num_args as usize).min(15);
    let mut exc_rec = Win64ExceptionRecord {
        exception_code: code,
        exception_flags: flags,
        exception_address: if !regs.is_null() { (*regs).rip } else { 0 },
        number_parameters: clamped as u32,
        ..Default::default()
    };
    if clamped > 0 && (args as usize) >= 0x10000 {
        for (i, slot) in exc_rec
            .exception_information
            .iter_mut()
            .enumerate()
            .take(clamped)
        {
            *slot = ptr::read_unaligned(args.add(i)) as u64;
        }
    }
    let mut exc_bytes = exc_rec.to_bytes();
    let mut ctx_bytes = [0u8; WIN64_CONTEXT_SIZE];
    let seh_disp = if !regs.is_null() {
        active_seh_dispatcher()
    } else {
        None
    };
    if let (Some(disp), false) = (seh_disp.as_ref(), regs.is_null()) {
        let mem = LinuxExecMem::new();
        let snap = (*regs).to_snapshot();
        let _ = disp.rtl_capture_context(&mem, ctx_bytes.as_mut_ptr() as usize as u64, &snap);
    }

    // Windows always runs Vectored Exception Handlers (VEH) before frame-based SEH.
    if dispatch_guest_veh_pointers(exc_bytes.as_mut_ptr(), ctx_bytes.as_mut_ptr()) {
        if let Some(env) = LinuxExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "RaiseException",
                HleCallDisposition::Handled,
            );
        }
        return;
    }

    // Attempt Win64 `.pdata` SEH first-pass dispatch (used by LuaJIT `0xE24C4A02`,
    // MSVC `__try`/`__except`, and Win64 structured exception handlers).
    if !regs.is_null() {
        if let Some(disp) = seh_disp {
            let mem = LinuxExecMem::new();
            let mut walk_ctx_bytes = ctx_bytes;
            let mut history_table = [0u8; 256];

            for _ in 0..64 {
                let rip = u64::from_le_bytes([
                    walk_ctx_bytes[0xF8],
                    walk_ctx_bytes[0xF9],
                    walk_ctx_bytes[0xFA],
                    walk_ctx_bytes[0xFB],
                    walk_ctx_bytes[0xFC],
                    walk_ctx_bytes[0xFD],
                    walk_ctx_bytes[0xFE],
                    walk_ctx_bytes[0xFF],
                ]);
                if rip == 0 {
                    break;
                }
                let mut image_base = 0u64;
                let rf_ptr =
                    disp.rtl_lookup_function_entry(&mem, rip, &raw mut image_base as usize as u64);
                let rf_addr = rf_ptr as usize as u64;
                if rf_addr == 0 {
                    // Leaf frame: pop return address from RSP.
                    let rsp = u64::from_le_bytes([
                        walk_ctx_bytes[0x98],
                        walk_ctx_bytes[0x99],
                        walk_ctx_bytes[0x9A],
                        walk_ctx_bytes[0x9B],
                        walk_ctx_bytes[0x9C],
                        walk_ctx_bytes[0x9D],
                        walk_ctx_bytes[0x9E],
                        walk_ctx_bytes[0x9F],
                    ]);
                    let mut ret_bytes = [0u8; 8];
                    if !mem.read_bytes(rsp, &mut ret_bytes) {
                        break;
                    }
                    let next_rip = u64::from_le_bytes(ret_bytes);
                    let next_rsp = rsp.wrapping_add(8);
                    walk_ctx_bytes[0xF8..0x100].copy_from_slice(&next_rip.to_le_bytes());
                    walk_ctx_bytes[0x98..0xA0].copy_from_slice(&next_rsp.to_le_bytes());
                    continue;
                }
                let mut handler_data = 0u64;
                let mut establisher_frame = 0u64;
                let lang_handler = disp.rtl_virtual_unwind(
                    &mem,
                    1, // UNW_FLAG_EHANDLER
                    image_base,
                    rip,
                    rf_addr,
                    walk_ctx_bytes.as_mut_ptr() as usize as u64,
                    &raw mut handler_data as usize as u64,
                    &raw mut establisher_frame as usize as u64,
                );
                if lang_handler != 0 && mem.is_executable(lang_handler) {
                    let dc = Win64DispatcherContext {
                        control_pc: rip,
                        image_base,
                        function_entry: None,
                        function_entry_addr: rf_addr,
                        establisher_frame,
                        target_ip: 0,
                        context_record_addr: ctx_bytes.as_mut_ptr() as usize as u64,
                        language_handler: lang_handler,
                        handler_data,
                        history_table: history_table.as_mut_ptr() as usize as u64,
                        scope_index: 0,
                    };
                    let mut dc_bytes = dc.to_bytes();
                    let handler_fn: unsafe extern "win64" fn(
                        *mut u8,
                        u64,
                        *mut u8,
                        *mut u8,
                    ) -> i32 = std::mem::transmute(lang_handler as usize);
                    let prev_ctx =
                        ACTIVE_RAISE_EXCEPTION_CONTEXT.with(|c| c.borrow_mut().replace(ctx_bytes));
                    let disp_res = handler_fn(
                        exc_bytes.as_mut_ptr(),
                        establisher_frame,
                        ctx_bytes.as_mut_ptr(),
                        dc_bytes.as_mut_ptr(),
                    );
                    ACTIVE_RAISE_EXCEPTION_CONTEXT.with(|c| {
                        *c.borrow_mut() = prev_ctx;
                    });
                    if disp_res == ExceptionDisposition::ExceptionContinueExecution as i32 {
                        return;
                    }
                }
            }
        }
    }

    if let Some(env) = LinuxExecEnv::get_env() {
        LinuxExecEnv::record_exit_and_clean_env(env, code, "RaiseException");
    }
    exit_current_guest_thread(code)
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "win64" fn hle_raise_exception(
    _code: u32,
    _flags: u32,
    _num_args: u32,
    _args: *const usize,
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
        "call {inner}",
        "add rsp, 0x1E0",
        "popfq",
        "ret",
        inner = sym hle_raise_exception_inner,
    );
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "win64" fn hle_raise_exception(
    code: u32,
    flags: u32,
    num_args: u32,
    args: *const usize,
) {
    hle_raise_exception_inner(code, flags, num_args, args, ptr::null());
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
    if windows.route_mouse_message(hwnd, message, wparam) {
        return;
    }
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

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-clipcursor
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-showcursor
// Project heuristic: an exact, unique screen rectangle, a hidden cursor and
// an eligible registration signal camera mode. SetCapture is independent.
fn camera_window(
    hwnds: &[u64],
    (count, clip): (i32, Option<[i32; 4]>),
    rect: impl Fn(u64) -> Option<[i32; 4]>,
) -> Option<u64> {
    let [left, top, right, bottom] = clip?;
    if count >= 0 || right <= left || bottom <= top {
        return None;
    }
    let mut matching = hwnds.iter().copied().filter(|&hwnd| rect(hwnd) == clip);
    let first = matching.next()?;
    matching.next().is_none().then_some(first)
}

impl LinuxExecEnv {
    fn sync_pointer_lock(&self) {
        let Some(gate) = &self.pointer_lock else {
            return;
        };
        // Serialize decisions across guest threads. Drop the HWND, geometry
        // and packet locks before touching the Vulkan executor.
        let mut hwnds = gate
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        hwnds.clone_from(
            &self
                .tracked_hwnds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        let geometry = &al_hle::win64_os_ext::default_os_ext().godot_batch3;
        let target = if self.guest_exited.load(Ordering::Acquire) {
            None
        } else {
            camera_window(&hwnds, geometry.cursor_state(), |h| {
                if !self.windows.mouse_source_visible(h) {
                    return None;
                }
                geometry.window_rect_for(h)
            })
            .filter(|&h| self.windows.raw_mouse_targets(h))
        };
        for &hwnd in hwnds.iter() {
            self.d3d12_com.set_pointer_lock(hwnd, Some(hwnd) == target);
        }
    }
}

fn gb3_sync_pointer_lock() {
    if let Some(env) =
        LinuxExecEnv::get_env().filter(|env| GuestThreadGuard::owns(&env.input_runtime))
    {
        env.sync_pointer_lock();
    }
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-keydown
// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-keyup
fn key_message(vkey: u16, scan_code: u16, down: bool) -> (u32, u64, u64) {
    let msg_id = if down { WM_KEYDOWN } else { WM_KEYUP };
    let generic = match vkey {
        0xa0..=0xa5 => 16 + (vkey - 0xa0) / 2,
        _ => vkey,
    };
    let lparam = 1u64
        | (u64::from(scan_code & 255) << 16)
        | (u64::from(scan_code >> 8 == 0xe0) << 24)
        | if down { 0 } else { (1u64 << 30) | (1u64 << 31) };
    (msg_id, u64::from(generic), lparam)
}

#[test]
fn keyboard_message_sides_and_make() {
    assert_eq!(key_message(0xa3, 0xe01d, true), (0x100, 17, 0x011d0001));
    assert_eq!(key_message(0xa1, 0x36, false), (0x101, 16, 0xc0360001));
    assert_eq!(key_message(13, 0xe01c, true), (0x100, 13, 0x011c0001));
}

#[cfg(test)]
fn post_keyboard(env: &LinuxExecEnv, hwnd: u64, key: al_rhi::wsi_presenter::HostKey) {
    env.windows.post_keyboard(
        hwnd,
        key,
        &al_hle::win64_os_ext::default_os_ext().godot_user32_final_a_m,
    );
}

fn pump_virtual_hwnd_events_hook() {
    if let Some(env) = LinuxExecEnv::get_env() {
        pump_virtual_hwnd_events(&env);
    }
}

fn pump_virtual_hwnd_events(env: &LinuxExecEnv) {
    if !GuestThreadGuard::owns(&env.input_runtime) || env.guest_exited.load(Ordering::Acquire) {
        return;
    }
    let _ = al_hle::win64_os_ext::default_os_ext()
        .engine_ui
        .fire_due_timers();
    env.d3d12_com.poll_swapchain_events();
    // Serialize drain and delivery across guest callers. No guest calls or
    // Wayland dispatch while the list is locked.
    let hwnds = env
        .tracked_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (hwnd, ev, profile) in al_rhi::wsi_presenter::drain_profiled_input_events(&hwnds) {
        match ev {
            VirtualWindowEvent::CloseRequested => {
                let _ = env.windows.post_message(hwnd, WM_CLOSE, 0, 0);
            }
            VirtualWindowEvent::Resized { width, height } => {
                al_hle::win64_os_ext::wgl_linux_bridge::notify_window_resized(hwnd, width, height);
                let _ = env
                    .windows
                    .resize_window(hwnd, width, height, &env.recorder);
            }
            VirtualWindowEvent::PointerFocus { focused, relative } => {
                env.windows.raw_pointer_focus(hwnd, focused && relative);
            }
            VirtualWindowEvent::RelativeMotion { dx, dy } => {
                env.windows.post_relative_motion(hwnd, dx, dy);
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
            VirtualWindowEvent::Keyboard(key) => env.windows.post_profiled_keyboard(
                hwnd,
                key,
                profile,
                &al_hle::win64_os_ext::default_os_ext().godot_user32_final_a_m,
            ),
            VirtualWindowEvent::Key {
                vkey,
                scan_code,
                down,
            } => {
                let (msg, key, bits) = key_message(vkey, scan_code, down);
                let _ = env.windows.post_message(hwnd, msg, key, bits);
            }
        }
    }
    drop(hwnds);
    for ev in al_hle::win64_os_ext::wgl_linux_bridge::drain_window_events() {
        match ev {
            al_hle::win64_os_ext::wgl_wsi_linux::WglWindowEvent::Resized {
                hwnd,
                width,
                height,
            } => {
                al_hle::win64_os_ext::wgl_linux_bridge::notify_window_resized(hwnd, width, height);
                let _ = env
                    .windows
                    .resize_window(hwnd, width, height, &env.recorder);
            }
            al_hle::win64_os_ext::wgl_wsi_linux::WglWindowEvent::CloseRequested { hwnd } => {
                let _ = env.windows.post_message(hwnd, WM_CLOSE, 0, 0);
            }
        }
    }
    env.sync_pointer_lock();
}

unsafe fn register_class_common(env: &LinuxExecEnv, class_name: String, wndproc: usize) -> u16 {
    register_class(env, class_name, wndproc, true)
}
fn register_class(env: &LinuxExecEnv, class_name: String, wndproc: usize, wide: bool) -> u16 {
    let key = class_name.to_ascii_lowercase();
    let atom = env.next_class_atom.fetch_add(1, Ordering::Relaxed) as u16;
    env.window_classes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key, (atom, wndproc, wide));
    env.atom_to_wndproc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(atom, (wndproc, wide));
    atom
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-wndclassw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-wndclassexw
// Both x64 structures place lpfnWndProc at 8 and lpszClassName at 64.
// The non-Ex style field is followed by four bytes of alignment padding.
unsafe extern "win64" fn hle_register_class_w(lpwcx: *const u8) -> u16 {
    // SAFETY: Forward the caller's Win64 WNDCLASSW record unchanged.
    unsafe { register_class_w(lpwcx, "RegisterClassW") }
}

unsafe extern "win64" fn hle_register_class_ex_w(lpwcx: *const u8) -> u16 {
    // SAFETY: Forward the caller's Win64 WNDCLASSEXW record unchanged.
    unsafe { register_class_w(lpwcx, "RegisterClassExW") }
}

unsafe fn register_class_w(lpwcx: *const u8, symbol: &str) -> u16 {
    if lpwcx.is_null() {
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    // SAFETY: The caller supplies a readable Win64 WNDCLASSW or
    // WNDCLASSEXW with a procedure at 0x08, hInstance at 0x18, menu name at 0x38,
    // and a pointer to a terminated UTF-16 class name at 0x40.
    let (wndproc, h_inst, menu_res, name) = unsafe {
        let wndproc = ptr::read_unaligned(lpwcx.add(0x08).cast::<usize>());
        let h_inst = ptr::read_unaligned(lpwcx.add(0x18).cast::<usize>());
        let menu_ptr = ptr::read_unaligned(lpwcx.add(0x38).cast::<*const u16>());
        let menu_res = if (menu_ptr as usize) == 0 {
            None
        } else if (menu_ptr as usize) <= 0xFFFF {
            Some(al_loader::resources::ResourceId::Id(
                menu_ptr as usize as u32,
            ))
        } else {
            read_wstr(menu_ptr)
                .filter(|s| !s.is_empty())
                .map(al_loader::resources::ResourceId::Name)
        };
        let cls = ptr::read_unaligned(lpwcx.add(0x40).cast::<*const u16>());
        (wndproc, h_inst, menu_res, read_wstr(cls))
    };
    let Some(name) = name else {
        return 0;
    };
    if let Some(res_id) = menu_res {
        linux_class_menus()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(name.to_ascii_lowercase(), (h_inst, res_id));
    }
    env.recorder
        .record_hle_call("user32.dll", symbol, HleCallDisposition::Handled);
    register_class_common(&env, name, wndproc)
}

unsafe extern "win64" fn hle_register_class_a(lpwcx: *const u8) -> u16 {
    // SAFETY: Forward the caller's Win64 WNDCLASSA record unchanged.
    unsafe { register_class_a(lpwcx, "RegisterClassA") }
}

unsafe extern "win64" fn hle_register_class_ex_a(lpwcx: *const u8) -> u16 {
    // SAFETY: Forward the caller's Win64 WNDCLASSEXA record unchanged.
    unsafe { register_class_a(lpwcx, "RegisterClassExA") }
}

unsafe fn register_class_a(lpwcx: *const u8, symbol: &str) -> u16 {
    if lpwcx.is_null() {
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    // SAFETY: The caller supplies a readable Win64 WNDCLASSA or
    // WNDCLASSEXA with a procedure at 0x08 and a pointer to a
    // terminated ANSI class name at 0x40. Neither read requires alignment.
    let (wndproc, name) = unsafe {
        let wndproc = ptr::read_unaligned(lpwcx.add(0x08).cast::<usize>());
        let cls = ptr::read_unaligned(lpwcx.add(0x40).cast::<*const u8>());
        (wndproc, read_cstr(cls))
    };
    let Some(name) = name else {
        return 0;
    };
    env.recorder
        .record_hle_call("user32.dll", symbol, HleCallDisposition::Handled);
    register_class(&env, name, wndproc, false)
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
    if !GuestThreadGuard::owns(&env.input_runtime) {
        return ptr::null_mut();
    }
    let (class_name, (wndproc, class_wide)) = match class_key_or_atom {
        Ok(name) => {
            let wp = env
                .window_classes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&name.to_ascii_lowercase())
                .map_or((0, is_wide), |&(_, p, wide)| (p, wide));
            (name, wp)
        }
        Err(atom) => {
            let wp = env
                .atom_to_wndproc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&atom)
                .copied()
                .unwrap_or((0, is_wide));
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
    let Ok(hwnd) = env
        .windows
        .create_window_for_class(is_wide, class_wide, desc, &env.recorder)
    else {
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
    {
        let eff_hinst = if !h_instance.is_null() {
            h_instance as isize
        } else {
            env.guest_base as usize as isize
        };
        let mut wl = env
            .window_long_ptrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        wl.entry((hwnd, -6)).or_insert(eff_hinst);
        if wndproc != 0 {
            wl.entry((hwnd, -4)).or_insert(wndproc as isize);
        }
    }
    env.tracked_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(hwnd);
    register_linux_virtual_hwnd(hwnd, &title, eff_w, eff_h, env.live_gpu);
    al_hle::win64_os_ext::wgl_linux_bridge::notify_window_created(hwnd, &title, eff_w, eff_h);
    al_rhi::wsi_presenter::set_linux_virtual_hwnd_keyboard_visible(
        hwnd,
        eff_visible && !state.as_ref().is_some_and(|st| st.minimized),
    );
    env.sync_pointer_lock();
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
    let cls_lower = state
        .as_ref()
        .map(|s| s.class_name.to_ascii_lowercase())
        .unwrap_or_default();
    if (style & 0x4000_0000) == 0 && !is_linux_dialog(hwnd) {
        // Attach explicit hMenu or inherit the window class RT_MENU resource so
        // GetMenu() and top-level GDI32 menu bar painting see the real menu.
        let mut eff_menu = h_menu as usize;
        if eff_menu == 0 {
            let class_menu = linux_class_menus()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&cls_lower)
                .cloned();
            if let Some((reg_hinst, res_id)) = class_menu {
                let try_hinst = if reg_hinst != 0 {
                    reg_hinst
                } else {
                    env.guest_base as usize
                };
                if let Some(loaded) =
                    al_hle::win64_os_ext::human_cpp_batch1::load_menu_from_rsrc(try_hinst, &res_id)
                        .or_else(|| {
                            al_hle::win64_os_ext::human_cpp_batch1::load_menu_from_rsrc(0, &res_id)
                        })
                {
                    eff_menu = loaded;
                }
            }
        }
        if eff_menu != 0 {
            al_hle::win64_os_ext::default_os_ext()
                .sdl3_raylib_wgpu
                .set_window_menu(hwnd, eff_menu);
        }
    }
    if !h_parent.is_null() {
        let p = h_parent as usize as u64;
        al_hle::win64_os_ext::default_os_ext()
            .godot_user32_batch6
            .note_window_parent(hwnd, p);
        let ctrl_id = h_menu as usize as u32;
        let cls_name = state
            .as_ref()
            .map(|s| s.class_name.clone())
            .unwrap_or_default();
        let cx = if width > 0 { width } else { eff_w as i32 };
        let cy = if height > 0 { height } else { eff_h as i32 };
        linux_child_windows()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(p)
            .or_default()
            .push(LinuxDialogControl {
                id: ctrl_id,
                hwnd,
                class_name: cls_name.clone(),
                default_text: title.clone(),
                style,
                x,
                y,
                w: cx,
                h: cy,
            });
        // If created as a child of a tracked Win32 dialog, record it so GDI32 paints it!
        if let Some(rec) = linux_dialogs()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&p)
        {
            rec.controls.push(LinuxDialogControl {
                id: ctrl_id,
                hwnd,
                class_name: cls_name.clone(),
                default_text: title.clone(),
                style,
                x,
                y,
                w: cx,
                h: cy,
            });
            al_hle::win64_os_ext::default_os_ext()
                .godot_user32_final_a_m
                .register_dialog_item(p, ctrl_id as i32, hwnd);
            al_hle::win64_os_ext::default_os_ext()
                .godot_user32_batch6
                .note_window_text(hwnd, &title);
            if al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled() {
                eprintln!(
                    "[dialog-child] parent=0x{p:x} hwnd=0x{hwnd:x} id={ctrl_id} cls={cls_name:?} text={title:?} ({x},{y} {cx}x{cy}) style=0x{style:08x}"
                );
            }
        }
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
        let nc_ret = proc_fn(hwnd, WM_NCCREATE, 0, (&raw mut cs) as usize as i64);
        let c_ret = proc_fn(hwnd, WM_CREATE, 0, (&raw mut cs) as usize as i64);
        if al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled() {
            eprintln!(
                "[win-create] hwnd=0x{hwnd:x} cls={:?} parent=0x{:x} title={title:?} ({eff_w}x{eff_h}) style=0x{style:08x} wndproc=0x{wndproc:x} nc_ret={nc_ret} c_ret={c_ret}",
                state.as_ref().map(|s| s.class_name.as_str()).unwrap_or(""),
                h_parent as usize
            );
        }
        // Drain synthetic `WM_CREATE` (`lParam == 0`) so guest loops never see a duplicate
        // `WM_CREATE` with a null `CREATESTRUCT*` after synchronous delivery above.
        let _ = env
            .windows
            .poll_message(false, hwnd, WM_CREATE, WM_CREATE, PM_REMOVE);
    } else if al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled() {
        eprintln!(
            "[win-create] hwnd=0x{hwnd:x} cls={:?} parent=0x{:x} title={title:?} ({eff_w}x{eff_h}) style=0x{style:08x} wndproc=0",
            state.as_ref().map(|s| s.class_name.as_str()).unwrap_or(""),
            h_parent as usize
        );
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
    let title = read_wstr(window_name).unwrap_or_else(|| {
        if (style & 0x4000_0000) != 0 {
            String::new()
        } else {
            "AnotherLayer".to_owned()
        }
    });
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
    let title = read_cstr(window_name).unwrap_or_else(|| {
        if (style & 0x4000_0000) != 0 {
            String::new()
        } else {
            "AnotherLayer".to_owned()
        }
    });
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

fn retire_window(env: &LinuxExecEnv, hwnd: u64) -> bool {
    // Close the registration target before clearing the registration table.
    // A concurrent registration now either fails validation or gets removed.
    let destroyed = env.windows.destroy_window(hwnd, &env.recorder);
    al_hle::win64_os_ext::default_os_ext()
        .engine_ui
        .note_window_destroyed(hwnd);
    destroyed
}

unsafe extern "win64" fn hle_destroy_window(hwnd: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let h = hwnd as usize as u64;
    if !GuestThreadGuard::owns(&env.input_runtime) {
        return 0;
    }
    env.tracked_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|&x| x != h);
    if let Some(gate) = &env.pointer_lock {
        let _guard = gate
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        env.d3d12_com.set_pointer_lock(h, false);
    }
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
    unregister_linux_virtual_hwnd(h);
    al_hle::d2d1_com::clear_hwnd_frame(h);
    al_hle::win64_os_ext::gdi_framebuffer::GdiFramebufferStore::global()
        .clear_hwnd_client_layout(h);
    al_hle::win64_os_ext::wgl_linux_bridge::notify_window_destroyed(h);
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
    let destroyed = i32::from(retire_window(&env, h));
    if wndproc != 0 {
        // Avoid duplicate WM_DESTROY after synchronous delivery above, and let guest
        // PostQuitMessage(code) take precedence over synthetic WM_QUIT(0).
        let _ = env
            .windows
            .poll_message(false, h, WM_DESTROY, WM_DESTROY, PM_REMOVE);
        if POSTED_QUIT.with(Cell::get).is_some() {
            let _ = env
                .windows
                .poll_message(false, h, WM_QUIT, WM_QUIT, PM_REMOVE);
        }
    }
    destroyed
}

unsafe extern "win64" fn hle_is_window(hwnd: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    i32::from(env.windows.is_live_window(hwnd as u64))
}

unsafe extern "win64" fn hle_show_window(hwnd: *mut c_void, cmd_show: i32) -> i32 {
    let Some(env) =
        LinuxExecEnv::get_env().filter(|env| GuestThreadGuard::owns(&env.input_runtime))
    else {
        return 0;
    };
    let h = hwnd as usize as u64;
    // Route events already collected by Present with the old visibility.
    pump_virtual_hwnd_events(&env);
    let prev_visible = env.windows.show_window(h, cmd_show, &env.recorder);
    if al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled() {
        let vis = env.windows.window_state(h).map(|s| s.visible);
        eprintln!("[win-show] hwnd=0x{h:x} cmd={cmd_show} prev={prev_visible} now={vis:?}");
    }
    if let Some(st) = env.windows.window_state(h).filter(|st| !st.destroyed) {
        al_hle::win64_os_ext::default_os_ext()
            .godot_user32_final_n_z
            .note_window_visibility(h, st.visible);
        let mut dirty = env
            .dirty_paint_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.visible && !st.minimized {
            dirty.insert(h);
        } else {
            dirty.remove(&h);
        }
    }
    env.sync_pointer_lock();
    i32::from(prev_visible)
}

unsafe extern "win64" fn hle_show_window_async(hwnd: *mut c_void, cmd_show: i32) -> i32 {
    let Some(env) =
        LinuxExecEnv::get_env().filter(|env| GuestThreadGuard::owns(&env.input_runtime))
    else {
        return 0;
    };
    let h = hwnd as usize as u64;
    if h == 0 || !env.windows.is_live_window(h) {
        return 0;
    }
    let _ = hle_show_window(hwnd, cmd_show);
    1
}

unsafe extern "win64" fn hle_update_window(hwnd: *mut c_void) -> i32 {
    let h = hwnd as usize as u64;
    if h != 0 {
        if is_linux_dialog(h) {
            paint_linux_dialog(h);
        } else {
            paint_linux_toplevel_window(h);
        }
    }
    1
}

unsafe extern "win64" fn hle_set_window_text_w(hwnd: *mut c_void, text: *const u16) -> i32 {
    if let Some(title) = read_wstr(text) {
        let h = hwnd as usize as u64;
        update_linux_virtual_hwnd_title(h, &title);
        al_hle::win64_os_ext::wgl_linux_bridge::notify_window_title(h, &title);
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
        al_hle::win64_os_ext::wgl_linux_bridge::notify_window_title(h, &title);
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
    peek_message(
        lp_msg,
        hwnd,
        msg_filter_min,
        msg_filter_max,
        remove_msg,
        true,
        true,
    )
}

unsafe fn peek_message(
    lp_msg: *mut Win64Msg,
    hwnd: *mut c_void,
    msg_filter_min: u32,
    msg_filter_max: u32,
    remove_msg: u32,
    wide: bool,
    peek: bool,
) -> i32 {
    if lp_msg.is_null() {
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    pump_virtual_hwnd_events(&env);

    let h = hwnd as usize as u64;
    let next = if peek {
        env.windows.peek_message(
            wide,
            h,
            msg_filter_min,
            msg_filter_max,
            remove_msg,
            &env.recorder,
        )
    } else {
        env.windows
            .poll_message(wide, h, msg_filter_min, msg_filter_max, remove_msg)
    };
    if let Some((msg, tag)) = next {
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
            // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-msg
            // Use lPrivate as a bounded lookup tag, never a guest or host address.
            _pad1: tag,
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
        let (invalidated, dirty_all) = al_hle::win64_os_ext::default_os_ext()
            .gui_apps_ext
            .take_invalidated_hwnds();
        if dirty_all || !invalidated.is_empty() {
            let live_hwnds: Vec<u64> = if dirty_all {
                env.hwnd_procs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .keys()
                    .copied()
                    .collect()
            } else {
                Vec::new()
            };
            let mut dirty = env
                .dirty_paint_hwnds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for h in invalidated {
                let h64 = h as u64;
                if env.windows.is_live_window(h64) {
                    dirty.insert(h64);
                }
            }
            for h64 in live_hwnds {
                if env.windows.is_live_window(h64) {
                    dirty.insert(h64);
                }
            }
        }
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
    peek_message(
        lp_msg,
        hwnd,
        msg_filter_min,
        msg_filter_max,
        remove_msg,
        false,
        true,
    )
}

unsafe extern "win64" fn hle_get_message_w(
    lp_msg: *mut Win64Msg,
    hwnd: *mut c_void,
    msg_filter_min: u32,
    msg_filter_max: u32,
) -> i32 {
    get_message(lp_msg, hwnd, msg_filter_min, msg_filter_max, true)
}

unsafe fn get_message(
    lp_msg: *mut Win64Msg,
    hwnd: *mut c_void,
    msg_filter_min: u32,
    msg_filter_max: u32,
    wide: bool,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "user32.dll",
        if wide { "GetMessageW" } else { "GetMessageA" },
        HleCallDisposition::Handled,
    );
    loop {
        if peek_message(
            lp_msg,
            hwnd,
            msg_filter_min,
            msg_filter_max,
            PM_REMOVE,
            wide,
            false,
        ) != 0
        {
            return i32::from((*lp_msg).message != WM_QUIT);
        }
        if env.guest_exited.load(Ordering::Acquire) {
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
    get_message(lp_msg, hwnd, msg_filter_min, msg_filter_max, false)
}

unsafe extern "win64" fn hle_translate_message(lp_msg: *const Win64Msg) -> i32 {
    if lp_msg.is_null() {
        return 0;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    // SAFETY: TranslateMessage takes one readable MSG and never writes through it.
    let msg = unsafe { ptr::read_unaligned(lp_msg) };
    i32::from(env.windows.translate_key(
        &al_hle::win64_os_ext::default_os_ext().godot_user32_final_a_m,
        al_hle::window::WindowMessage {
            hwnd: msg.hwnd,
            message: msg.message,
            wparam: msg.w_param,
            lparam: msg.l_param as u64,
            time_ms: msg.time,
        },
        msg._pad1,
    ))
}

unsafe extern "win64" fn hle_def_window_proc_w(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
) -> isize {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-input
    if msg == al_hle::window::WM_INPUT && wparam == 0 {
        if let Some(env) = LinuxExecEnv::get_env() {
            env.windows.finish_raw_input(hwnd as u64, lparam as u64);
        }
        return 0;
    }
    if msg == WM_SIZE {
        let w = (lparam as u32) & 0xFFFF;
        let h = ((lparam as u32) >> 16) & 0xFFFF;
        if w > 0 && h > 0 {
            al_hle::win64_os_ext::wgl_linux_bridge::notify_window_resized(hwnd as u64, w, h);
        }
    }
    if msg == 0x0047 && lparam != 0 {
        // WM_WINDOWPOSCHANGED: per Win32 DefWindowProc contract, emit WM_MOVE / WM_SIZE.
        let wp = ptr::read_unaligned(lparam as usize as *const Win64WindowPos);
        let h = hwnd as usize as u64;
        if let Some(env) = LinuxExecEnv::get_env() {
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
                if (wp.flags & 0x0002) == 0 {
                    let pos_lp = (((wp.y as u16 as u32) << 16) | (wp.x as u16 as u32)) as i64;
                    let _ = proc_fn(h, 0x0003, 0, pos_lp); // WM_MOVE
                }
                if (wp.flags & 0x0001) == 0 && wp.cx >= 0 && wp.cy >= 0 {
                    let sz_lp = (((wp.cy as u16 as u32) << 16) | (wp.cx as u16 as u32)) as i64;
                    let _ = proc_fn(h, WM_SIZE, 0, sz_lp);
                }
            }
        }
        return 0;
    }
    if msg == WM_CLOSE {
        let _ = hle_destroy_window(hwnd);
        return 0;
    }
    if msg == WM_NCCREATE {
        return 1;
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
    dispatch_message(lp_msg, true)
}

unsafe fn dispatch_message(lp_msg: *const Win64Msg, wide: bool) -> isize {
    if lp_msg.is_null() {
        return 0;
    }
    let msg = ptr::read_unaligned(lp_msg);
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "user32.dll",
        if wide {
            "DispatchMessageW"
        } else {
            "DispatchMessageA"
        },
        HleCallDisposition::Handled,
    );
    let registered = || {
        env.hwnd_procs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&msg.hwnd)
            .copied()
            .unwrap_or(0)
    };
    let wndproc = registered();
    if wndproc != 0 {
        let proc_fn: unsafe extern "win64" fn(u64, u32, u64, i64) -> isize =
            std::mem::transmute(wndproc);
        let mut out = [0; 6];
        let count = env
            .windows
            .dispatch_char(msg.hwnd, msg.message, msg.w_param, wide, &mut out);
        let mut result = 0;
        for (index, &unit) in out[..count].iter().enumerate() {
            // A callback may destroy the window or replace its procedure.
            // Neither lookup retains a guard while guest code runs.
            if index != 0 && (!env.windows.is_live_window(msg.hwnd) || registered() != wndproc) {
                break;
            }
            // SAFETY: The registered guest procedure has the Win64 WNDPROC signature.
            result = unsafe { proc_fn(msg.hwnd, msg.message, unit, msg.l_param) };
        }
        if msg.message == WM_PAINT && msg.hwnd != 0 {
            env.dirty_paint_hwnds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&msg.hwnd);
            if is_linux_dialog(msg.hwnd) {
                paint_linux_dialog(msg.hwnd);
            } else {
                paint_linux_toplevel_window(msg.hwnd);
            }
        }
        result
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
    dispatch_message(lp_msg, false)
}

unsafe extern "win64" fn hle_post_quit_message(exit_code: i32) {
    POSTED_QUIT.with(|c| c.set(Some(exit_code as u64)));
}

unsafe extern "win64" fn hle_post_message_a(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
) -> i32 {
    LinuxExecEnv::get_env().map_or(0, |env| {
        i32::from(
            env.windows
                .post_ansi(hwnd as u64, msg, wparam, lparam as u64),
        )
    })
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

unsafe fn send_message_impl(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
    wide: bool,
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
    let os_comctl = &al_hle::win64_os_ext::default_os_ext().comctl_comdlg_imm;
    if os_comctl.has_subclass(h) && !os_comctl.in_subclass_dispatch(h) {
        return os_comctl.def_subclass_proc(hwnd, msg, wparam as usize, lparam as isize);
    }
    if wndproc != 0 {
        let proc_fn: unsafe extern "win64" fn(u64, u32, u64, i64) -> isize =
            std::mem::transmute(wndproc);
        return proc_fn(h, msg, wparam, lparam);
    }
    dispatch_builtin_control_message(&env, hwnd, msg, wparam, lparam, wide)
}

fn is_builtin_control_class(class_name: &str) -> bool {
    let cl = class_name.to_ascii_lowercase();
    cl.contains("syslistview")
        || cl.contains("systreeview")
        || cl.contains("statusbar")
        || cl.contains("toolbarwindow")
        || cl.contains("rebarwindow")
        || cl.contains("comboboxex")
        || cl.contains("combobox")
        || cl.contains("listbox")
        || cl.contains("systabcontrol")
        || cl.contains("tabctrl")
        || cl.contains("msctls_updown")
        || cl.contains("sysdatetimepick")
        || cl.contains("msctls_progress")
        || cl.contains("msctls_trackbar")
        || cl.contains("sysheader")
        || cl == "edit"
        || cl == "button"
        || cl == "static"
        || cl == "scrollbar"
}

unsafe extern "win64" fn builtin_control_wndproc(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
) -> isize {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    dispatch_builtin_control_message(&env, hwnd, msg, wparam, lparam, true)
}

fn sanitize_lv_cell(raw: String) -> String {
    raw.chars()
        .map(|ch| {
            if ch == '\x1e' || ch == '\x1f' || ch == '\r' || ch == '\n' {
                ' '
            } else {
                ch
            }
        })
        .collect()
}

/// Queries a `SysListView32` parent window via `WM_NOTIFY` `LVN_GETDISPINFOW` (or
/// `LVN_GETDISPINFOA` fallback) to populate a virtual (`LVS_OWNERDATA`) or
/// `LPSTR_TEXTCALLBACK` cell on demand.
#[allow(clippy::too_many_arguments)]
unsafe fn query_listview_dispinfo_text(
    env: &LinuxExecEnv,
    lv_hwnd: u64,
    parent_hwnd: u64,
    ctrl_id: u32,
    row_idx: i32,
    sub_idx: i32,
    item_param: isize,
    prefer_wide: bool,
) -> Option<String> {
    const WM_NOTIFY: u32 = 0x004E;
    const LVN_GETDISPINFOA: u32 = (-150i32) as u32;
    const LVN_GETDISPINFOW: u32 = (-177i32) as u32;
    const LVIF_TEXT: u32 = 0x0001;
    const LVIF_PARAM: u32 = 0x0004;
    const MAX_CHARS: usize = 512;

    if parent_hwnd == 0 {
        return None;
    }
    let parent_proc = env
        .hwnd_procs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&parent_hwnd)
        .copied()
        .unwrap_or(0);
    if parent_proc == 0 || parent_proc == builtin_control_wndproc as *const () as usize {
        return None;
    }

    thread_local! {
        static IN_LV_DISPINFO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if IN_LV_DISPINFO.with(|f| f.get()) {
        return None;
    }
    struct ReentryGuard;
    impl Drop for ReentryGuard {
        fn drop(&mut self) {
            IN_LV_DISPINFO.with(|f| f.set(false));
        }
    }
    IN_LV_DISPINFO.with(|f| f.set(true));
    let _guard = ReentryGuard;

    let try_query = |use_wide: bool| -> Option<String> {
        let mut nm = [0u8; 128];
        let mut wbuf = vec![0u16; MAX_CHARS];
        let mut abuf = vec![0u8; MAX_CHARS];
        let text_ptr = if use_wide {
            wbuf.as_mut_ptr() as usize
        } else {
            abuf.as_mut_ptr() as usize
        };
        let code = if use_wide {
            LVN_GETDISPINFOW
        } else {
            LVN_GETDISPINFOA
        };
        let base = nm.as_mut_ptr();
        // Win64 NMHDR (24 bytes): hwndFrom(0..8), idFrom(8..16), code(16..20), pad(20..24)
        ptr::write_unaligned(base as *mut u64, lv_hwnd);
        ptr::write_unaligned(base.add(8) as *mut usize, ctrl_id as usize);
        ptr::write_unaligned(base.add(16) as *mut u32, code);
        // Win64 LVITEM (at offset 24): mask(24..28), iItem(28..32), iSubItem(32..36),
        // state(36..40), stateMask(40..44), pad(44..48), pszText(48..56), cchTextMax(56..60),
        // iImage(60..64), lParam(64..72).
        ptr::write_unaligned(base.add(24) as *mut u32, LVIF_TEXT | LVIF_PARAM);
        ptr::write_unaligned(base.add(28) as *mut i32, row_idx);
        ptr::write_unaligned(base.add(32) as *mut i32, sub_idx);
        ptr::write_unaligned(base.add(48) as *mut usize, text_ptr);
        ptr::write_unaligned(base.add(56) as *mut i32, MAX_CHARS as i32);
        ptr::write_unaligned(base.add(64) as *mut isize, item_param);

        let proc_fn: unsafe extern "win64" fn(u64, u32, u64, i64) -> isize =
            std::mem::transmute(parent_proc);
        let _ = proc_fn(parent_hwnd, WM_NOTIFY, ctrl_id as u64, base as usize as i64);

        let out_ptr = ptr::read_unaligned(base.add(48) as *const usize);
        if out_ptr < 0x10000 || out_ptr == usize::MAX || out_ptr > 0x0000_7FFF_FFFF_FFFF {
            return None;
        }
        let s = if use_wide {
            read_wstr(out_ptr as *const u16).unwrap_or_default()
        } else {
            read_cstr(out_ptr as *const u8).unwrap_or_default()
        };
        if al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled() {
            eprintln!(
                "[lv-disp] lv=0x{lv_hwnd:x} parent=0x{parent_hwnd:x} r={row_idx} c={sub_idx} lp=0x{:x} -> {s:?}",
                item_param as u64
            );
        }
        if s.is_empty() {
            None
        } else {
            Some(sanitize_lv_cell(s))
        }
    };

    try_query(prefer_wide)
}

unsafe fn write_guest_lv_text(dst: usize, cap: i32, text: &str, is_w: bool) {
    if dst < 0x10000 || dst == usize::MAX || dst > 0x0000_7FFF_FFFF_FFFF || cap <= 0 {
        return;
    }
    let max_n = (cap as usize).saturating_sub(1);
    if is_w {
        let u16s: Vec<u16> = text.encode_utf16().collect();
        let n = u16s.len().min(max_n);
        let out = dst as *mut u16;
        for (i, ch) in u16s.iter().take(n).enumerate() {
            ptr::write_unaligned(out.add(i), *ch);
        }
        ptr::write_unaligned(out.add(n), 0);
    } else {
        let bytes = text.as_bytes();
        let n = bytes.len().min(max_n);
        let out = dst as *mut u8;
        ptr::copy_nonoverlapping(bytes.as_ptr(), out, n);
        ptr::write_unaligned(out.add(n), 0);
    }
}

unsafe fn dispatch_builtin_control_message(
    env: &LinuxExecEnv,
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
    wide: bool,
) -> isize {
    let h = hwnd as usize as u64;
    // Built-in Win32 child control message handling (for dialogs & standard controls).
    let parent_and_id = linux_control_parent_and_id(h);
    let read_str = |ptr_raw: usize, is_w: bool| -> String {
        if ptr_raw < 0x10000 || ptr_raw == usize::MAX || ptr_raw > 0x0000_7FFF_FFFF_FFFF {
            return String::new();
        }
        if is_w {
            read_wstr(ptr_raw as *const u16).unwrap_or_default()
        } else {
            read_cstr(ptr_raw as *const u8).unwrap_or_default()
        }
    };
    if al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled() && (0x1000..0x10C0).contains(&msg)
    {
        let cls = env
            .windows
            .window_state(h)
            .map(|s| s.class_name)
            .unwrap_or_default();
        if cls.to_ascii_lowercase().contains("syslistview") {
            eprintln!(
                "[lv-msg] hwnd=0x{h:x} msg=0x{msg:04x} wp=0x{wparam:x} lp=0x{:x}",
                lparam as u64
            );
        }
    }
    match msg {
        0x000C => {
            // WM_SETTEXT
            let text = read_str(lparam as usize, wide);
            linux_edit_selections()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&h);
            al_hle::win64_os_ext::default_os_ext()
                .godot_user32_batch6
                .note_window_text(h, &text);
            if let Some((parent, id)) = parent_and_id {
                al_hle::win64_os_ext::human_cpp_batch1::set_dlg_item_text_value(
                    parent as usize,
                    id as i32,
                    text,
                );
            }
            return 1;
        }
        0x000D => {
            // WM_GETTEXT
            let cap = wparam as usize;
            let dst = lparam as usize;
            if cap == 0 || dst < 0x10000 {
                return 0;
            }
            let text = al_hle::win64_os_ext::default_os_ext()
                .godot_user32_batch6
                .window_title(h)
                .or_else(|| env.windows.window_state(h).map(|s| s.title))
                .unwrap_or_default();
            if wide {
                let u16s: Vec<u16> = text.encode_utf16().collect();
                let n = u16s.len().min(cap.saturating_sub(1));
                let out = dst as *mut u16;
                for (i, ch) in u16s.iter().take(n).enumerate() {
                    ptr::write_unaligned(out.add(i), *ch);
                }
                ptr::write_unaligned(out.add(n), 0);
                return n as isize;
            } else {
                let bytes = text.as_bytes();
                let n = bytes.len().min(cap.saturating_sub(1));
                let out = dst as *mut u8;
                ptr::copy_nonoverlapping(bytes.as_ptr(), out, n);
                ptr::write_unaligned(out.add(n), 0);
                return n as isize;
            }
        }
        0x000E => {
            // WM_GETTEXTLENGTH
            let text = al_hle::win64_os_ext::default_os_ext()
                .godot_user32_batch6
                .window_title(h)
                .or_else(|| env.windows.window_state(h).map(|s| s.title))
                .unwrap_or_default();
            return if wide {
                text.encode_utf16().count() as isize
            } else {
                text.len() as isize
            };
        }
        0x1001 => {
            // DTM_GETSYSTEMTIME (returns GDT_VALID = 0)
            let dst = lparam as usize;
            if dst >= 0x10000 {
                if let Some(st_bytes) = linux_datetime_states()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&h)
                    .copied()
                {
                    ptr::write_unaligned(dst as *mut [u16; 8], st_bytes);
                } else {
                    ptr::write_unaligned(dst as *mut [u16; 8], [2026, 12, 0, 20, 12, 0, 0, 0]);
                }
            }
            return 0;
        }
        0x1002 => {
            // DTM_SETSYSTEMTIME (GDT_VALID = 0)
            let src = lparam as usize;
            if wparam == 0 && src >= 0x10000 {
                let st_vals = ptr::read_unaligned(src as *const [u16; 8]);
                linux_datetime_states()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(h, st_vals);
                let style = env.windows.window_state(h).map_or(0u32, |s| s.style);
                let is_time = (style & 0x000F) == 0x0009; // DTS_TIMEFORMAT
                let text = if is_time {
                    format!("{:02}:{:02}:{:02}", st_vals[4], st_vals[5], st_vals[6])
                } else {
                    format!("{:04}-{:02}-{:02}", st_vals[0], st_vals[1], st_vals[3])
                };
                al_hle::win64_os_ext::default_os_ext()
                    .godot_user32_batch6
                    .note_window_text(h, &text);
            }
            return 1;
        }
        0x1005 | 0x1032 => {
            // Shared message numbers between DTM_FIRST (0x1000) and LVM_FIRST (0x1000):
            // 0x1005: DTM_SETFORMATA / LVM_GETITEMA
            // 0x1032: DTM_SETFORMATW / LVM_GETSELECTEDCOUNT
            if let Some(st) = env.windows.window_state(h) {
                let cl = st.class_name.to_ascii_lowercase();
                if cl.contains("syslistview") {
                    if msg == 0x1032 {
                        let map = linux_listview_states()
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let sel = map.get(&h).map_or(0, |lv| {
                            lv.item_states
                                .values()
                                .filter(|&&s| (s & 0x0002) != 0)
                                .count()
                        });
                        return sel as isize;
                    }
                    let raw = lparam as usize;
                    if raw >= 0x10000 && raw != usize::MAX && raw <= 0x0000_7FFF_FFFF_FFFF {
                        let mask = ptr::read_unaligned(raw as *const u32);
                        let item_idx = ptr::read_unaligned((raw + 4) as *const i32);
                        let sub_idx = ptr::read_unaligned((raw + 8) as *const i32);
                        let state_mask = ptr::read_unaligned((raw + 16) as *const u32);
                        let psz_text = ptr::read_unaligned((raw + 24) as *const usize);
                        let cch_max = ptr::read_unaligned((raw + 32) as *const i32);
                        if item_idx >= 0 && sub_idx >= 0 {
                            let is_owner_data = (st.style & 0x0000_1000) != 0;
                            let (item_state, item_lparam, stored_text, need_cb, valid) = {
                                let map = linux_listview_states()
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if let Some(lv) = map.get(&h) {
                                    let idx = item_idx as usize;
                                    let use_virt = is_owner_data
                                        || lv.owner_data
                                        || (lv.virtual_count > 0 && lv.rows.is_empty());
                                    if use_virt {
                                        let st_val = lv.item_states.get(&idx).copied().unwrap_or(0);
                                        (st_val, 0isize, None, true, idx < lv.virtual_count)
                                    } else if let Some(row) = lv.rows.get(idx) {
                                        let st_val = lv.item_states.get(&idx).copied().unwrap_or(0);
                                        let lp_val = lv.item_params.get(idx).copied().unwrap_or(0);
                                        let cell = row.get(sub_idx as usize).cloned();
                                        let is_cb = cell.is_none()
                                            || matches!(row.first(), None | Some(None));
                                        (
                                            st_val,
                                            lp_val,
                                            cell.flatten(),
                                            is_cb
                                                && lv
                                                    .item_cb_flags
                                                    .get(idx)
                                                    .copied()
                                                    .unwrap_or(false),
                                            true,
                                        )
                                    } else {
                                        (0, 0, None, false, false)
                                    }
                                } else {
                                    (0, 0, None, false, false)
                                }
                            };
                            if valid {
                                if (mask & 0x0008) != 0 {
                                    ptr::write_unaligned(
                                        (raw + 12) as *mut u32,
                                        item_state & state_mask,
                                    );
                                }
                                if (mask & 0x0004) != 0 {
                                    ptr::write_unaligned((raw + 40) as *mut isize, item_lparam);
                                }
                                if (mask & 0x0001) != 0 && psz_text >= 0x10000 && cch_max > 0 {
                                    let text = if let Some(t) = stored_text {
                                        t
                                    } else if need_cb {
                                        parent_and_id
                                            .and_then(|(parent, id)| {
                                                query_listview_dispinfo_text(
                                                    env,
                                                    h,
                                                    parent,
                                                    id,
                                                    item_idx,
                                                    sub_idx,
                                                    item_lparam,
                                                    false,
                                                )
                                            })
                                            .unwrap_or_default()
                                    } else {
                                        String::new()
                                    };
                                    write_guest_lv_text(psz_text, cch_max, &text, false);
                                }
                                return 1;
                            }
                        }
                    }
                    return 0;
                }
            }
            // DTM_SETFORMATA / DTM_SETFORMATW
            return 1;
        }
        0x00F0 => {
            // BM_GETCHECK
            if let Some((parent, id)) = parent_and_id {
                return al_hle::win64_os_ext::human_cpp_batch1::query_dlg_check_state(
                    parent as usize,
                    id as i32,
                ) as isize;
            }
            return 0;
        }
        0x00F1 => {
            // BM_SETCHECK
            if let Some((parent, id)) = parent_and_id {
                al_hle::win64_os_ext::human_cpp_batch1::set_dlg_check_value(
                    parent as usize,
                    id as i32,
                    wparam as u32,
                );
            }
            return 0;
        }
        0x00B0 => {
            // EM_GETSEL
            let cur_len = al_hle::win64_os_ext::default_os_ext()
                .godot_user32_batch6
                .window_title(h)
                .or_else(|| env.windows.window_state(h).map(|s| s.title))
                .unwrap_or_default()
                .encode_utf16()
                .count();
            let (s, e) = linux_edit_selections()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .copied()
                .unwrap_or((0, 0));
            let start = s.min(cur_len) as u32;
            let end = e.min(cur_len).max(start as usize) as u32;
            if wparam as usize >= 0x10000 {
                ptr::write_unaligned(wparam as *mut u32, start);
            }
            if lparam as usize >= 0x10000 {
                ptr::write_unaligned(lparam as *mut u32, end);
            }
            return ((end << 16) | (start & 0xFFFF)) as isize;
        }
        0x00B1 => {
            // EM_SETSEL
            let cur_len = al_hle::win64_os_ext::default_os_ext()
                .godot_user32_batch6
                .window_title(h)
                .or_else(|| env.windows.window_state(h).map(|s| s.title))
                .unwrap_or_default()
                .encode_utf16()
                .count();
            let raw_start = wparam as isize;
            let raw_end = lparam as isize;
            let sel = normalize_edit_sel(cur_len, raw_start, raw_end);
            linux_edit_selections()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(h, sel);
            return 0;
        }
        0x00C2 => {
            // EM_REPLACESEL
            let cur = al_hle::win64_os_ext::default_os_ext()
                .godot_user32_batch6
                .window_title(h)
                .or_else(|| env.windows.window_state(h).map(|s| s.title))
                .unwrap_or_default();
            let sel = linux_edit_selections()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .copied()
                .unwrap_or((0, 0));
            let repl = read_str(lparam as usize, wide);
            let (updated, caret) = edit_replace_sel_utf16(&cur, sel.0, sel.1, &repl);
            linux_edit_selections()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(h, (caret, caret));
            al_hle::win64_os_ext::default_os_ext()
                .godot_user32_batch6
                .note_window_text(h, &updated);
            if let Some((parent, id)) = parent_and_id {
                al_hle::win64_os_ext::human_cpp_batch1::set_dlg_item_text_value(
                    parent as usize,
                    id as i32,
                    updated,
                );
            }
            return 0;
        }
        0x0143 | 0x0180 => {
            // CB_ADDSTRING | LB_ADDSTRING
            let text = read_str(lparam as usize, wide);
            if let Some((parent, id)) = parent_and_id {
                return al_hle::win64_os_ext::human_cpp_batch1::push_dlg_list_item(
                    parent as usize,
                    id as i32,
                    text,
                ) as isize;
            }
            return 0;
        }
        0x0146 | 0x018B => {
            // CB_GETCOUNT | LB_GETCOUNT
            if let Some((parent, id)) = parent_and_id {
                return al_hle::win64_os_ext::human_cpp_batch1::query_dlg_list_items(
                    parent as usize,
                    id as i32,
                )
                .len() as isize;
            }
            return 0;
        }
        0x0147 | 0x0188 => {
            // CB_GETCURSEL | LB_GETCURSEL
            if let Some((parent, id)) = parent_and_id {
                return al_hle::win64_os_ext::human_cpp_batch1::query_dlg_cur_sel(
                    parent as usize,
                    id as i32,
                ) as isize;
            }
            return -1;
        }
        0x0148 | 0x0189 => {
            // CB_GETLBTEXT | LB_GETTEXT
            if let Some((parent, id)) = parent_and_id {
                let items = al_hle::win64_os_ext::human_cpp_batch1::query_dlg_list_items(
                    parent as usize,
                    id as i32,
                );
                if let Some(item) = items.get(wparam as usize) {
                    if lparam != 0 {
                        if wide {
                            let units: Vec<u16> =
                                item.encode_utf16().chain(std::iter::once(0)).collect();
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    units.as_ptr(),
                                    lparam as *mut u16,
                                    units.len(),
                                );
                            }
                            return (units.len() - 1) as isize;
                        } else {
                            let bytes = item.as_bytes();
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    bytes.as_ptr(),
                                    lparam as *mut u8,
                                    bytes.len(),
                                );
                                *(lparam as *mut u8).add(bytes.len()) = 0;
                            }
                            return bytes.len() as isize;
                        }
                    }
                    return item.encode_utf16().count() as isize;
                }
            }
            return -1;
        }
        0x0149 | 0x018A => {
            // CB_GETLBTEXTLEN | LB_GETTEXTLEN
            if let Some((parent, id)) = parent_and_id {
                let items = al_hle::win64_os_ext::human_cpp_batch1::query_dlg_list_items(
                    parent as usize,
                    id as i32,
                );
                if let Some(item) = items.get(wparam as usize) {
                    return if wide {
                        item.encode_utf16().count() as isize
                    } else {
                        item.len() as isize
                    };
                }
            }
            return -1;
        }
        0x014E | 0x0186 => {
            // CB_SETCURSEL | LB_SETCURSEL
            if let Some((parent, id)) = parent_and_id {
                al_hle::win64_os_ext::human_cpp_batch1::set_dlg_cur_sel_value(
                    parent as usize,
                    id as i32,
                    wparam as i32,
                );
            }
            return wparam as isize;
        }
        0x0400..=0x0418
            if env
                .windows
                .window_state(h)
                .is_some_and(|st| st.class_name.to_ascii_lowercase().contains("trackbar")) =>
        {
            let mut map = linux_trackbar_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let tb = map.entry(h).or_default();
            match msg {
                0x0400 => return tb.pos as isize, // TBM_GETPOS
                0x0401 => return tb.min as isize, // TBM_GETRANGEMIN
                0x0402 => return tb.max as isize, // TBM_GETRANGEMAX
                0x0405 => {
                    // TBM_SETPOS
                    let (lo, hi) = if tb.min <= tb.max {
                        (tb.min, tb.max)
                    } else {
                        (tb.max, tb.min)
                    };
                    tb.pos = (lparam as i32).clamp(lo, hi);
                    return 0;
                }
                0x0406 => {
                    // TBM_SETRANGE (LOWORD(lparam) = min, HIWORD(lparam) = max)
                    let lo = (lparam as u32 & 0xFFFF) as i16 as i32;
                    let hi = ((lparam as u32 >> 16) & 0xFFFF) as i16 as i32;
                    tb.min = lo;
                    tb.max = hi;
                    let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                    tb.pos = tb.pos.clamp(a, b);
                    return 0;
                }
                0x0407 => {
                    // TBM_SETRANGEMIN
                    tb.min = lparam as i32;
                    let (a, b) = if tb.min <= tb.max {
                        (tb.min, tb.max)
                    } else {
                        (tb.max, tb.min)
                    };
                    tb.pos = tb.pos.clamp(a, b);
                    return 0;
                }
                0x0408 => {
                    // TBM_SETRANGEMAX
                    tb.max = lparam as i32;
                    let (a, b) = if tb.min <= tb.max {
                        (tb.min, tb.max)
                    } else {
                        (tb.max, tb.min)
                    };
                    tb.pos = tb.pos.clamp(a, b);
                    return 0;
                }
                0x040A => {
                    // TBM_SETSEL
                    tb.has_sel = true;
                    tb.sel_start = (lparam as u32 & 0xFFFF) as i16 as i32;
                    tb.sel_end = ((lparam as u32 >> 16) & 0xFFFF) as i16 as i32;
                    return 0;
                }
                0x040B => {
                    tb.has_sel = true;
                    tb.sel_start = lparam as i32;
                    return 0;
                }
                0x040C => {
                    tb.has_sel = true;
                    tb.sel_end = lparam as i32;
                    return 0;
                }
                0x0410 => {
                    // TBM_GETNUMTICS
                    let span = (i64::from(tb.max) - i64::from(tb.min)).abs();
                    let freq = i64::from(tb.tic_freq.max(1));
                    return (span / freq + 1) as isize;
                }
                0x0411 => return tb.sel_start as isize, // TBM_GETSELSTART
                0x0412 => return tb.sel_end as isize,   // TBM_GETSELEND
                0x0413 => {
                    // TBM_CLEARSEL
                    tb.has_sel = false;
                    tb.sel_start = 0;
                    tb.sel_end = 0;
                    return 0;
                }
                0x0414 => {
                    // TBM_SETTICFREQ
                    tb.tic_freq = (wparam as i32).max(1);
                    return 0;
                }
                0x0415 => {
                    // TBM_SETPAGESIZE
                    let prev = tb.page_size;
                    tb.page_size = lparam as i32;
                    return prev as isize;
                }
                0x0416 => return tb.page_size as isize, // TBM_GETPAGESIZE
                0x0417 => {
                    // TBM_SETLINESIZE
                    let prev = tb.line_size;
                    tb.line_size = lparam as i32;
                    return prev as isize;
                }
                0x0418 => return tb.line_size as isize, // TBM_GETLINESIZE
                _ => return 0,
            }
        }
        0x0401..=0x0411 | 0x2001
            if env
                .windows
                .window_state(h)
                .is_some_and(|st| st.class_name.to_ascii_lowercase().contains("progress")) =>
        {
            let mut map = linux_progressbar_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let pb = map.entry(h).or_default();
            match msg {
                0x0401 => {
                    // PBM_SETRANGE
                    let prev = ((pb.max as u32 & 0xFFFF) << 16) | (pb.min as u32 & 0xFFFF);
                    pb.min = (lparam as u32 & 0xFFFF) as i32;
                    pb.max = ((lparam as u32 >> 16) & 0xFFFF) as i32;
                    let (a, b) = if pb.min <= pb.max {
                        (pb.min, pb.max)
                    } else {
                        (pb.max, pb.min)
                    };
                    pb.pos = pb.pos.clamp(a, b);
                    return prev as isize;
                }
                0x0402 => {
                    // PBM_SETPOS
                    let prev = pb.pos;
                    let (a, b) = if pb.min <= pb.max {
                        (pb.min, pb.max)
                    } else {
                        (pb.max, pb.min)
                    };
                    pb.pos = (wparam as i32).clamp(a, b);
                    return prev as isize;
                }
                0x0403 => {
                    // PBM_DELTAPOS
                    let prev = pb.pos;
                    let (a, b) = if pb.min <= pb.max {
                        (pb.min, pb.max)
                    } else {
                        (pb.max, pb.min)
                    };
                    pb.pos = pb.pos.saturating_add(wparam as i32).clamp(a, b);
                    return prev as isize;
                }
                0x0404 => {
                    // PBM_SETSTEP
                    let prev = pb.step;
                    pb.step = wparam as i32;
                    return prev as isize;
                }
                0x0405 => {
                    // PBM_STEPIT
                    let prev = pb.pos;
                    let span = (i64::from(pb.max) - i64::from(pb.min)).max(1);
                    let next = i64::from(pb.pos) + i64::from(pb.step);
                    pb.pos = if next > i64::from(pb.max) {
                        (i64::from(pb.min) + ((next - i64::from(pb.min)) % (span + 1))) as i32
                    } else {
                        next.clamp(i64::from(pb.min), i64::from(pb.max)) as i32
                    };
                    return prev as isize;
                }
                0x0406 => {
                    // PBM_SETRANGE32
                    let prev = ((pb.max as u32 & 0xFFFF) << 16) | (pb.min as u32 & 0xFFFF);
                    pb.min = wparam as i32;
                    pb.max = lparam as i32;
                    let (a, b) = if pb.min <= pb.max {
                        (pb.min, pb.max)
                    } else {
                        (pb.max, pb.min)
                    };
                    pb.pos = pb.pos.clamp(a, b);
                    return prev as isize;
                }
                0x0407 => {
                    // PBM_GETRANGE
                    if lparam >= 0x10000 {
                        ptr::write_unaligned(lparam as usize as *mut [i32; 2], [pb.min, pb.max]);
                    }
                    return if wparam != 0 { pb.min } else { pb.max } as isize;
                }
                0x0408 => return pb.pos as isize, // PBM_GETPOS
                0x0409 => {
                    // PBM_SETBARCOLOR
                    let prev = pb.bar_color;
                    pb.bar_color = lparam as u32;
                    return prev as isize;
                }
                0x040A => {
                    // PBM_SETMARQUEE
                    pb.marquee = wparam != 0;
                    return 1;
                }
                0x0410 => {
                    // PBM_SETSTATE
                    let prev = pb.state;
                    pb.state = wparam as u32;
                    return prev as isize;
                }
                0x0411 => return pb.state as isize, // PBM_GETSTATE
                0x2001 => {
                    // CCM_SETBKCOLOR / PBM_SETBKCOLOR
                    let prev = pb.bk_color;
                    pb.bk_color = lparam as u32;
                    return prev as isize;
                }
                _ => return 0,
            }
        }
        0x0401 | 0x040B => {
            // SB_SETTEXTA (0x0401) / SB_SETTEXTW (0x040B)
            let is_w = msg == 0x040B;
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("statusbar") {
                    let part_idx = (wparam & 0xFF) as usize;
                    let text = read_str(lparam as usize, is_w);
                    let mut map = linux_statusbar_states()
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let entry = map.entry(h).or_default();
                    if part_idx >= entry.parts.len() && part_idx < 32 {
                        entry.parts.resize(part_idx + 1, String::new());
                    }
                    if part_idx < entry.parts.len() {
                        entry.parts[part_idx] = text.clone();
                    }
                    let combined = entry
                        .parts
                        .iter()
                        .filter(|s| !s.is_empty())
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(" | ");
                    drop(map);
                    if !combined.is_empty() {
                        al_hle::win64_os_ext::default_os_ext()
                            .godot_user32_batch6
                            .note_window_text(h, &combined);
                    }
                    return 1;
                }
            }
        }
        0x0404 => {
            // RB_SETBARINFO (ReBar) / SB_SETPARTS (StatusBar)
            if let Some(st) = env.windows.window_state(h) {
                let cl = st.class_name.to_ascii_lowercase();
                if cl.contains("statusbar") {
                    let count = (wparam as usize).min(32);
                    let mut rights = Vec::with_capacity(count);
                    if lparam >= 0x10000 && count > 0 {
                        for i in 0..count {
                            let val = ptr::read_unaligned((lparam as usize + i * 4) as *const i32);
                            rights.push(val);
                        }
                    }
                    let mut map = linux_statusbar_states()
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let entry = map.entry(h).or_default();
                    entry.rights = rights;
                    if entry.parts.len() < count {
                        entry.parts.resize(count, String::new());
                    }
                    return 1;
                }
                if cl.contains("rebarwindow") {
                    return 1;
                }
            }
        }
        0x0406 => {
            // SB_GETPARTS
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("statusbar") {
                    let map = linux_statusbar_states()
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(entry) = map.get(&h) {
                        if !entry.rights.is_empty() {
                            let n = (wparam as usize).min(entry.rights.len());
                            if lparam >= 0x10000 {
                                for (i, &right) in entry.rights.iter().enumerate().take(n) {
                                    ptr::write_unaligned(
                                        (lparam as usize + i * 4) as *mut i32,
                                        right,
                                    );
                                }
                            }
                            return entry.rights.len() as isize;
                        }
                    }
                    if lparam >= 0x10000 {
                        ptr::write_unaligned(lparam as usize as *mut i32, -1);
                    }
                    return 1;
                }
            }
        }
        0x0407 => {
            // SB_GETBORDERS
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("statusbar") && lparam >= 0x10000 {
                    ptr::write_unaligned(lparam as usize as *mut [i32; 3], [0, 0, 2]);
                    return 1;
                }
            }
        }
        0x040A => {
            // RB_INSERTBANDW (ReBar) / SB_GETRECT (StatusBar)
            if let Some(st) = env.windows.window_state(h) {
                let cl = st.class_name.to_ascii_lowercase();
                if cl.contains("rebarwindow") {
                    return 1;
                }
                if cl.contains("statusbar") && lparam >= 0x10000 {
                    ptr::write_unaligned(
                        lparam as usize as *mut [i32; 4],
                        [0, 0, st.width.max(120) as i32, 22],
                    );
                    return 1;
                }
            }
        }
        0x040C | 0x040D => {
            // RB_GETBANDCOUNT (0x040C) / RB_GETROWCOUNT (0x040D)
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("rebarwindow") {
                    return 1;
                }
            }
        }
        0x040E | 0x041B => {
            // RB_GETROWHEIGHT (0x040E) / RB_GETBARHEIGHT (0x041B)
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("rebarwindow") {
                    return 28;
                }
            }
        }
        0x0418 => {
            // TB_BUTTONCOUNT
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("toolbarwindow") {
                    return 8;
                }
            }
        }
        0x041D => {
            // TB_GETITEMRECT
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("toolbarwindow") && lparam >= 0x10000
                {
                    let idx = wparam as i32;
                    ptr::write_unaligned(
                        lparam as usize as *mut [i32; 4],
                        [idx * 24, 0, (idx + 1) * 24, 24],
                    );
                    return 1;
                }
            }
        }
        0x0428 => {
            // TB_GETROWS
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("toolbarwindow") {
                    return 1;
                }
            }
        }
        0x043A => {
            // TB_GETBUTTONSIZE
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("toolbarwindow") {
                    return (22isize << 16) | 24;
                }
            }
        }
        0x0444 => {
            // TB_ADDBUTTONSW
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("toolbarwindow") {
                    return 1;
                }
            }
        }
        0x0453 | 0x0456 => {
            // TB_GETMAXSIZE (0x0453 = WM_USER + 83)
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("toolbarwindow") && lparam >= 0x10000
                {
                    ptr::write_unaligned(lparam as usize as *mut [i32; 2], [192, 24]);
                    return 1;
                }
            }
        }
        0x0154 => {
            // CB_GETITEMHEIGHT
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("combobox") {
                    return 20;
                }
            }
        }
        0x0465 => {
            // UDM_SETRANGE (16-bit: LOWORD(lparam) = max, HIWORD(lparam) = min)
            let mut map = linux_updown_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let st = map.entry(h).or_default();
            st.max = (lparam as u32 & 0xFFFF) as i16 as i32;
            st.min = ((lparam as u32 >> 16) & 0xFFFF) as i16 as i32;
            let (lo, hi) = if st.min <= st.max {
                (st.min, st.max)
            } else {
                (st.max, st.min)
            };
            st.pos = st.pos.clamp(lo, hi);
            return 0;
        }
        0x0466 => {
            // UDM_GETRANGE
            let map = linux_updown_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let st = map.get(&h).cloned().unwrap_or_default();
            return (((st.min as u32 & 0xFFFF) << 16) | (st.max as u32 & 0xFFFF)) as isize;
        }
        0x0467 => {
            // UDM_SETPOS
            let (prev, buddy, new_pos) = {
                let mut map = linux_updown_states()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let st = map.entry(h).or_default();
                let prev = st.pos;
                let (lo, hi) = if st.min <= st.max {
                    (st.min, st.max)
                } else {
                    (st.max, st.min)
                };
                st.pos = ((lparam as u32 & 0xFFFF) as i16 as i32).clamp(lo, hi);
                (prev, st.buddy, st.pos)
            };
            if buddy != 0 {
                al_hle::win64_os_ext::default_os_ext()
                    .godot_user32_batch6
                    .note_window_text(buddy, &new_pos.to_string());
            }
            return prev as isize;
        }
        0x0468 => {
            // UDM_GETPOS
            let map = linux_updown_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let st = map.get(&h).cloned().unwrap_or_default();
            return (st.pos as u32 & 0xFFFF) as isize;
        }
        0x0469 => {
            // UDM_SETBUDDY
            let mut map = linux_updown_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let st = map.entry(h).or_default();
            let prev = st.buddy;
            st.buddy = wparam;
            return prev as isize;
        }
        0x046A => {
            // UDM_GETBUDDY
            let map = linux_updown_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            return map.get(&h).map_or(0, |s| s.buddy) as isize;
        }
        0x046F => {
            // UDM_SETRANGE32
            let mut map = linux_updown_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let st = map.entry(h).or_default();
            st.min = wparam as i32;
            st.max = lparam as i32;
            let (lo, hi) = if st.min <= st.max {
                (st.min, st.max)
            } else {
                (st.max, st.min)
            };
            st.pos = st.pos.clamp(lo, hi);
            return 0;
        }
        0x0470 => {
            // UDM_GETRANGE32
            let map = linux_updown_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let st = map.get(&h).cloned().unwrap_or_default();
            if wparam >= 0x10000 {
                ptr::write_unaligned(wparam as usize as *mut i32, st.min);
            }
            if lparam >= 0x10000 {
                ptr::write_unaligned(lparam as usize as *mut i32, st.max);
            }
            return 0;
        }
        0x0471 => {
            // UDM_SETPOS32
            let (prev, buddy, new_pos) = {
                let mut map = linux_updown_states()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let st = map.entry(h).or_default();
                let prev = st.pos;
                let (lo, hi) = if st.min <= st.max {
                    (st.min, st.max)
                } else {
                    (st.max, st.min)
                };
                st.pos = (lparam as i32).clamp(lo, hi);
                (prev, st.buddy, st.pos)
            };
            if buddy != 0 {
                al_hle::win64_os_ext::default_os_ext()
                    .godot_user32_batch6
                    .note_window_text(buddy, &new_pos.to_string());
            }
            return prev as isize;
        }
        0x0472 => {
            // UDM_GETPOS32
            let map = linux_updown_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let st = map.get(&h).cloned().unwrap_or_default();
            if lparam >= 0x10000 {
                ptr::write_unaligned(lparam as usize as *mut i32, 0);
            }
            return st.pos as isize;
        }
        0x1304 => {
            // TCM_GETITEMCOUNT
            let map = linux_tab_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            return map.get(&h).map_or(0, |s| s.items.len() as isize);
        }
        0x1307 | 0x133E => {
            // TCM_INSERTITEMA (0x1307 = TCM_FIRST+7) / TCM_INSERTITEMW (0x133E = TCM_FIRST+62)
            let is_w = msg == 0x133E;
            let raw = lparam as usize;
            let label = if raw >= 0x10000 {
                // On Win64 TCITEM: mask(0..4), dwState(4..8), dwStateMask(8..12), pad(12..16), pszText(16..24).
                let mask = ptr::read_unaligned(raw as *const u32);
                if (mask & 0x0001) != 0 {
                    let psz_text = ptr::read_unaligned((raw + 16) as *const usize);
                    read_str(psz_text, is_w)
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            let mut map = linux_tab_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let st = map.entry(h).or_insert_with(|| LinuxTabState {
                items: Vec::new(),
                cur_sel: -1,
            });
            let idx = (wparam as usize).min(st.items.len());
            st.items.insert(idx, label);
            if st.cur_sel < 0 {
                st.cur_sel = 0;
            }
            return idx as isize;
        }
        0x1308 => {
            // TCM_DELETEITEM
            let mut map = linux_tab_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(st) = map.get_mut(&h) else {
                return 0;
            };
            let idx = wparam as usize;
            if idx >= st.items.len() {
                return 0;
            }
            st.items.remove(idx);
            if st.items.is_empty() {
                st.cur_sel = -1;
            } else if st.cur_sel >= st.items.len() as i32 {
                st.cur_sel = (st.items.len() - 1) as i32;
            }
            return 1;
        }
        0x130B => {
            // TCM_GETCURSEL
            let map = linux_tab_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            return map.get(&h).map_or(-1, |s| {
                if s.items.is_empty() {
                    -1
                } else {
                    s.cur_sel.clamp(0, (s.items.len() - 1) as i32)
                }
            }) as isize;
        }
        0x130C => {
            // TCM_SETCURSEL
            let mut map = linux_tab_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(st) = map.get_mut(&h) else {
                return -1;
            };
            let prev = st.cur_sel;
            let next = wparam as i32;
            if next >= 0 && (next as usize) < st.items.len() {
                st.cur_sel = next;
            }
            return prev as isize;
        }
        0x1328 => {
            // TCM_ADJUSTRECT
            const TAB_BAR_H: i32 = 24;
            const TAB_PAD: i32 = 4;
            let raw = lparam as usize;
            if raw >= 0x10000 {
                let mut r = ptr::read_unaligned(raw as *const [i32; 4]);
                if wparam == 0 {
                    r[0] += TAB_PAD;
                    r[1] += TAB_BAR_H;
                    r[2] -= TAB_PAD;
                    r[3] -= TAB_PAD;
                } else {
                    r[0] -= TAB_PAD;
                    r[1] -= TAB_BAR_H;
                    r[2] += TAB_PAD;
                    r[3] += TAB_PAD;
                }
                ptr::write_unaligned(raw as *mut [i32; 4], r);
            }
            return 0;
        }
        0x0055 => {
            // WM_NOTIFYFORMAT: declare Unicode notifications (NFR_UNICODE = 2) for built-in controls.
            if let Some(st) = env.windows.window_state(h) {
                if is_builtin_control_class(&st.class_name) {
                    return 2;
                }
            }
        }
        0x1004 => {
            // LVM_GETITEMCOUNT
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("syslistview") {
                    let is_owner_data = (st.style & 0x0000_1000) != 0;
                    let map = linux_listview_states()
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    return map.get(&h).map_or(0, |lv| {
                        if is_owner_data
                            || lv.owner_data
                            || (lv.virtual_count > 0 && lv.rows.is_empty())
                        {
                            lv.virtual_count as isize
                        } else {
                            lv.rows.len() as isize
                        }
                    });
                }
            }
        }
        0x104B => {
            // LVM_GETITEMW (0x104B)
            let is_w = true;
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("syslistview") {
                    let raw = lparam as usize;
                    if raw >= 0x10000 && raw != usize::MAX && raw <= 0x0000_7FFF_FFFF_FFFF {
                        let mask = ptr::read_unaligned(raw as *const u32);
                        let item_idx = ptr::read_unaligned((raw + 4) as *const i32);
                        let sub_idx = ptr::read_unaligned((raw + 8) as *const i32);
                        let state_mask = ptr::read_unaligned((raw + 16) as *const u32);
                        let psz_text = ptr::read_unaligned((raw + 24) as *const usize);
                        let cch_max = ptr::read_unaligned((raw + 32) as *const i32);
                        if item_idx >= 0 && sub_idx >= 0 {
                            let is_owner_data = (st.style & 0x0000_1000) != 0;
                            let (item_state, item_lparam, stored_text, need_cb, valid) = {
                                let map = linux_listview_states()
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if let Some(lv) = map.get(&h) {
                                    let idx = item_idx as usize;
                                    let use_virt = is_owner_data
                                        || lv.owner_data
                                        || (lv.virtual_count > 0 && lv.rows.is_empty());
                                    if use_virt {
                                        let st_val = lv.item_states.get(&idx).copied().unwrap_or(0);
                                        (st_val, 0isize, None, true, idx < lv.virtual_count)
                                    } else if let Some(row) = lv.rows.get(idx) {
                                        let st_val = lv.item_states.get(&idx).copied().unwrap_or(0);
                                        let lp_val = lv.item_params.get(idx).copied().unwrap_or(0);
                                        let cell = row.get(sub_idx as usize).cloned();
                                        let is_cb = cell.is_none()
                                            || matches!(row.first(), None | Some(None));
                                        (
                                            st_val,
                                            lp_val,
                                            cell.flatten(),
                                            is_cb
                                                && lv
                                                    .item_cb_flags
                                                    .get(idx)
                                                    .copied()
                                                    .unwrap_or(false),
                                            true,
                                        )
                                    } else {
                                        (0, 0, None, false, false)
                                    }
                                } else {
                                    (0, 0, None, false, false)
                                }
                            };
                            if valid {
                                if (mask & 0x0008) != 0 {
                                    // LVIF_STATE
                                    ptr::write_unaligned(
                                        (raw + 12) as *mut u32,
                                        item_state & state_mask,
                                    );
                                }
                                if (mask & 0x0004) != 0 {
                                    // LVIF_PARAM
                                    ptr::write_unaligned((raw + 40) as *mut isize, item_lparam);
                                }
                                if (mask & 0x0001) != 0 && psz_text >= 0x10000 && cch_max > 0 {
                                    let text = if let Some(t) = stored_text {
                                        t
                                    } else if need_cb {
                                        parent_and_id
                                            .and_then(|(parent, id)| {
                                                query_listview_dispinfo_text(
                                                    env,
                                                    h,
                                                    parent,
                                                    id,
                                                    item_idx,
                                                    sub_idx,
                                                    item_lparam,
                                                    is_w,
                                                )
                                            })
                                            .unwrap_or_default()
                                    } else {
                                        String::new()
                                    };
                                    write_guest_lv_text(psz_text, cch_max, &text, is_w);
                                }
                                return 1;
                            }
                        }
                    }
                    return 0;
                }
            }
        }
        0x1006 | 0x104C => {
            // LVM_SETITEMA (0x1006) / LVM_SETITEMW (0x104C)
            let is_w = msg == 0x104C;
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("syslistview") {
                    let raw = lparam as usize;
                    if raw >= 0x10000 && raw != usize::MAX && raw <= 0x0000_7FFF_FFFF_FFFF {
                        let mask = ptr::read_unaligned(raw as *const u32);
                        let item_idx = ptr::read_unaligned((raw + 4) as *const i32);
                        let sub_idx = ptr::read_unaligned((raw + 8) as *const i32);
                        let state = ptr::read_unaligned((raw + 12) as *const u32);
                        let state_mask = ptr::read_unaligned((raw + 16) as *const u32);
                        let psz_text = ptr::read_unaligned((raw + 24) as *const usize);
                        let item_param = ptr::read_unaligned((raw + 40) as *const isize);
                        if item_idx >= 0 {
                            let idx = item_idx as usize;
                            let mut map = linux_listview_states()
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            let lv = map.entry(h).or_default();
                            if (mask & 0x0008) != 0 {
                                let cur = lv.item_states.get(&idx).copied().unwrap_or(0);
                                lv.item_states
                                    .insert(idx, (cur & !state_mask) | (state & state_mask));
                            }
                            if (mask & 0x0004) != 0 && idx < lv.item_params.len() {
                                lv.item_params[idx] = item_param;
                            }
                            if (mask & 0x0001) != 0 && sub_idx >= 0 && (sub_idx as usize) < 64 {
                                let is_cb = psz_text == usize::MAX;
                                let text = if is_cb {
                                    None
                                } else {
                                    Some(sanitize_lv_cell(read_str(psz_text, is_w)))
                                };
                                if let Some(row) = lv.rows.get_mut(idx) {
                                    let s = sub_idx as usize;
                                    if s >= row.len() {
                                        row.resize(s + 1, None);
                                    }
                                    row[s] = text;
                                    if is_cb && idx < lv.item_cb_flags.len() {
                                        lv.item_cb_flags[idx] = true;
                                    }
                                }
                            }
                            return 1;
                        }
                    }
                    return 0;
                }
            }
        }
        0x1007 | 0x104D => {
            // LVM_INSERTITEMA (0x1007) / LVM_INSERTITEMW (0x104D)
            let is_w = msg == 0x104D;
            let raw = lparam as usize;
            if raw >= 0x10000 && raw != usize::MAX && raw <= 0x0000_7FFF_FFFF_FFFF {
                // Win64 LVITEM: mask(0..4), iItem(4..8), iSubItem(8..12),
                // state(12..16), stateMask(16..20), pad(20..24), pszText(24..32),
                // cchTextMax(32..36), iImage(36..40), lParam(40..48).
                let mask = ptr::read_unaligned(raw as *const u32);
                let req_item = ptr::read_unaligned((raw + 4) as *const i32);
                let psz_text = ptr::read_unaligned((raw + 24) as *const usize);
                let item_param = ptr::read_unaligned((raw + 40) as *const isize);
                let is_text_cb = (mask & 0x0001) != 0 && psz_text == usize::MAX;
                let text = if is_text_cb {
                    None
                } else {
                    Some(sanitize_lv_cell(read_str(psz_text, is_w)))
                };
                if al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled() {
                    eprintln!(
                        "[lv-ins-item] hwnd=0x{h:x} mask=0x{mask:x} req={req_item} psz=0x{psz_text:x} lp=0x{:x} text={text:?}",
                        item_param as u64
                    );
                }
                let mut map = linux_listview_states()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let lv = map.entry(h).or_default();
                let idx = if req_item < 0 || (req_item as usize) >= lv.rows.len() {
                    lv.rows.len()
                } else {
                    req_item as usize
                };
                if lv.rows.len() < 4096 {
                    let cols = lv.columns.len().max(1);
                    let mut row = vec![
                        if is_text_cb {
                            None
                        } else {
                            Some(String::new())
                        };
                        cols
                    ];
                    row[0] = text;
                    lv.rows.insert(idx, row);
                    lv.item_params
                        .insert(idx, if (mask & 0x0004) != 0 { item_param } else { 0 });
                    lv.item_cb_flags.insert(idx, is_text_cb);
                }
                return idx as isize;
            }
            return -1;
        }
        0x1008 => {
            // LVM_DELETEITEM
            let mut map = linux_listview_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(lv) = map.get_mut(&h) {
                let idx = wparam as usize;
                if idx < lv.rows.len() {
                    lv.rows.remove(idx);
                    if idx < lv.item_params.len() {
                        lv.item_params.remove(idx);
                    }
                    if idx < lv.item_cb_flags.len() {
                        lv.item_cb_flags.remove(idx);
                    }
                    lv.item_states.remove(&idx);
                    return 1;
                }
            }
            return 0;
        }
        0x1009 => {
            // LVM_DELETEALLITEMS
            let mut map = linux_listview_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(lv) = map.get_mut(&h) {
                lv.rows.clear();
                lv.item_params.clear();
                lv.item_cb_flags.clear();
                lv.item_states.clear();
                lv.virtual_count = 0;
            }
            return 1;
        }
        0x100C => {
            // LVM_GETNEXTITEM
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("syslistview") {
                    let start = (wparam as i32).saturating_add(1).max(0) as usize;
                    let flags = lparam as u32;
                    let map = linux_listview_states()
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(lv) = map.get(&h) {
                        let count = if (st.style & 0x0000_1000) != 0 || lv.owner_data {
                            lv.virtual_count
                        } else {
                            lv.rows.len()
                        };
                        let want_state = flags & 0x0003;
                        if want_state == 0 {
                            return if start < count { start as isize } else { -1 };
                        }
                        for idx in start..count {
                            let s = lv.item_states.get(&idx).copied().unwrap_or(0);
                            if (s & want_state) == want_state {
                                return idx as isize;
                            }
                        }
                    }
                    return -1;
                }
            }
        }
        0x1019 | 0x105F => {
            // LVM_GETCOLUMNA (0x1019) / LVM_GETCOLUMNW (0x105F)
            let is_w = msg == 0x105F;
            let raw = lparam as usize;
            if raw >= 0x10000 && raw != usize::MAX && raw <= 0x0000_7FFF_FFFF_FFFF {
                let mask = ptr::read_unaligned(raw as *const u32);
                let map = linux_listview_states()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some((cx, title)) =
                    map.get(&h).and_then(|lv| lv.columns.get(wparam as usize))
                {
                    if (mask & 0x0002) != 0 {
                        ptr::write_unaligned((raw + 8) as *mut i32, *cx);
                    }
                    if (mask & 0x0004) != 0 {
                        let psz_text = ptr::read_unaligned((raw + 16) as *const usize);
                        let cch_max = ptr::read_unaligned((raw + 24) as *const i32);
                        write_guest_lv_text(psz_text, cch_max, title, is_w);
                    }
                    return 1;
                }
            }
            return 0;
        }
        0x101D => {
            // LVM_GETCOLUMNWIDTH
            let map = linux_listview_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((cx, _)) = map.get(&h).and_then(|lv| lv.columns.get(wparam as usize)) {
                return *cx as isize;
            }
            return 0;
        }
        0x101E => {
            // LVM_SETCOLUMNWIDTH
            let new_cx = (lparam as i32).clamp(24, 800);
            let mut map = linux_listview_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(col) = map
                .get_mut(&h)
                .and_then(|lv| lv.columns.get_mut(wparam as usize))
            {
                col.0 = new_cx;
                return 1;
            }
            return 0;
        }
        0x101B | 0x1061 => {
            // LVM_INSERTCOLUMNA (0x101B) / LVM_INSERTCOLUMNW (0x1061)
            let is_w = msg == 0x1061;
            let raw = lparam as usize;
            if raw >= 0x10000 && raw != usize::MAX && raw <= 0x0000_7FFF_FFFF_FFFF {
                // Win64 LVCOLUMN: mask(0..4), fmt(4..8), cx(8..12), pad(12..16), pszText(16..24).
                let mask = ptr::read_unaligned(raw as *const u32);
                let cx = if (mask & 0x0002) != 0 {
                    ptr::read_unaligned((raw + 8) as *const i32).clamp(24, 800)
                } else {
                    110
                };
                let psz_text = ptr::read_unaligned((raw + 16) as *const usize);
                let title = if (mask & 0x0004) != 0 {
                    sanitize_lv_cell(read_str(psz_text, is_w))
                } else {
                    String::new()
                };
                if al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled() {
                    eprintln!(
                        "[lv-ins-col] hwnd=0x{h:x} idx={wparam} mask=0x{mask:x} cx={cx} psz=0x{psz_text:x} title={title:?}"
                    );
                }
                let mut map = linux_listview_states()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let lv = map.entry(h).or_default();
                let idx = (wparam as usize).min(lv.columns.len());
                if lv.columns.len() < 64 {
                    lv.columns.insert(idx, (cx, title));
                }
                return idx as isize;
            }
            return -1;
        }
        0x101C => {
            // LVM_DELETECOLUMN
            let mut map = linux_listview_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(lv) = map.get_mut(&h) {
                let idx = wparam as usize;
                if idx < lv.columns.len() {
                    lv.columns.remove(idx);
                    return 1;
                }
            }
            return 0;
        }
        0x1027 => {
            // LVM_GETTOPINDEX
            return 0;
        }
        0x1028 => {
            // LVM_GETCOUNTPERPAGE
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("syslistview") {
                    return ((st.height as i32 - 24).max(20) / 20).max(1) as isize;
                }
            }
        }
        0x102B => {
            // LVM_SETITEMSTATE
            let raw = lparam as usize;
            if raw >= 0x10000 && raw != usize::MAX && raw <= 0x0000_7FFF_FFFF_FFFF {
                let state = ptr::read_unaligned((raw + 12) as *const u32);
                let state_mask = ptr::read_unaligned((raw + 16) as *const u32);
                let target = wparam as i32;
                let mut map = linux_listview_states()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let lv = map.entry(h).or_default();
                if target < 0 {
                    let count = if lv.owner_data {
                        lv.virtual_count
                    } else {
                        lv.rows.len()
                    }
                    .min(4096);
                    for idx in 0..count {
                        let cur = lv.item_states.get(&idx).copied().unwrap_or(0);
                        lv.item_states
                            .insert(idx, (cur & !state_mask) | (state & state_mask));
                    }
                } else {
                    let idx = target as usize;
                    let cur = lv.item_states.get(&idx).copied().unwrap_or(0);
                    lv.item_states
                        .insert(idx, (cur & !state_mask) | (state & state_mask));
                }
                return 1;
            }
            return 0;
        }
        0x102C => {
            // LVM_GETITEMSTATE
            let map = linux_listview_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cur = map
                .get(&h)
                .and_then(|lv| lv.item_states.get(&(wparam as usize)))
                .copied()
                .unwrap_or(0);
            return (cur & (lparam as u32)) as isize;
        }
        0x102E | 0x1074 => {
            // LVM_SETITEMTEXTA (0x102E) / LVM_SETITEMTEXTW (0x1074)
            let is_w = msg == 0x1074;
            let raw = lparam as usize;
            if raw >= 0x10000 && raw != usize::MAX && raw <= 0x0000_7FFF_FFFF_FFFF {
                let sub = ptr::read_unaligned((raw + 8) as *const i32);
                let psz_text = ptr::read_unaligned((raw + 24) as *const usize);
                let is_cb = psz_text == usize::MAX;
                let text = if is_cb {
                    None
                } else {
                    Some(sanitize_lv_cell(read_str(psz_text, is_w)))
                };
                let mut map = linux_listview_states()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(lv) = map.get_mut(&h) {
                    let row_idx = wparam as usize;
                    if let Some(row) = lv.rows.get_mut(row_idx) {
                        if sub >= 0 && (sub as usize) < 64 {
                            let sub_idx = sub as usize;
                            if sub_idx >= row.len() {
                                row.resize(sub_idx + 1, None);
                            }
                            row[sub_idx] = text;
                            if is_cb && row_idx < lv.item_cb_flags.len() {
                                lv.item_cb_flags[row_idx] = true;
                            }
                            return 1;
                        }
                    }
                }
            }
            return 0;
        }
        0x102F => {
            // LVM_SETITEMCOUNT (virtual LVS_OWNERDATA or capacity hint)
            if let Some(st) = env.windows.window_state(h) {
                if st.class_name.to_ascii_lowercase().contains("syslistview") {
                    let count = (wparam as i32).clamp(0, 1_000_000) as usize;
                    let is_owner_data = (st.style & 0x0000_1000) != 0;
                    {
                        let mut map = linux_listview_states()
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let lv = map.entry(h).or_default();
                        if is_owner_data {
                            lv.owner_data = true;
                        }
                        lv.virtual_count = count;
                    }
                    if let Some((parent, _)) = parent_and_id {
                        env.dirty_paint_hwnds
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .insert(parent);
                    }
                    return 1;
                }
            }
        }
        0x1036 => {
            // LVM_SETEXTENDEDLISTVIEWSTYLE (wParam=mask, lParam=style)
            let mask = wparam as u32;
            let new_style = lparam as u32;
            let mut map = linux_listview_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let lv = map.entry(h).or_default();
            let old = lv.ex_style;
            lv.ex_style = if mask == 0 {
                new_style
            } else {
                (old & !mask) | (new_style & mask)
            };
            return old as isize;
        }
        0x1037 => {
            // LVM_GETEXTENDEDLISTVIEWSTYLE
            let map = linux_listview_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            return map.get(&h).map_or(0, |lv| lv.ex_style as isize);
        }
        0x101A | 0x1060 => {
            // LVM_SETCOLUMNA (0x101A) / LVM_SETCOLUMNW (0x1060)
            let is_w = msg == 0x1060;
            let raw = lparam as usize;
            if raw >= 0x10000 && raw != usize::MAX && raw <= 0x0000_7FFF_FFFF_FFFF {
                let mask = ptr::read_unaligned(raw as *const u32);
                let mut map = linux_listview_states()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(col) = map
                    .get_mut(&h)
                    .and_then(|lv| lv.columns.get_mut(wparam as usize))
                {
                    if (mask & 0x0002) != 0 {
                        col.0 = ptr::read_unaligned((raw + 8) as *const i32).clamp(24, 800);
                    }
                    if (mask & 0x0004) != 0 {
                        let psz_text = ptr::read_unaligned((raw + 16) as *const usize);
                        col.1 = sanitize_lv_cell(read_str(psz_text, is_w));
                    }
                    return 1;
                }
            }
            return 0;
        }
        0x1013 | 0x1015 | 0x102A => {
            // LVM_ENSUREVISIBLE / LVM_REDRAWITEMS / LVM_UPDATE
            return 1;
        }
        0x1014 => {
            // LVM_SETBKCOLOR / LVM_SETTEXTCOLOR handled cleanly
            return 1;
        }
        0x1100 | 0x1132 => {
            // TVM_INSERTITEMA (0x1100) / TVM_INSERTITEMW (0x1132)
            let is_w = msg == 0x1132;
            let raw = lparam as usize;
            if raw >= 0x10000 {
                // On Win64 TVINSERTSTRUCT: hParent(0..8), hInsertAfter(8..16),
                // TVITEMEX.mask(16..20), pad(20..24), hItem(24..32),
                // state(32..36), stateMask(36..40), pszText(40..48).
                let h_parent = ptr::read_unaligned(raw as *const usize);
                let psz_text = ptr::read_unaligned((raw + 40) as *const usize);
                let text = read_str(psz_text, is_w);
                if !text.is_empty() {
                    let handle = {
                        let mut map = linux_treeview_states()
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let tv = map.entry(h).or_default();
                        let next = tv.next_handle;
                        tv.next_handle = tv.next_handle.saturating_add(1);
                        if tv.items.len() < 1024 {
                            tv.items.push((next, h_parent, text.clone()));
                        }
                        next
                    };
                    if let Some((parent, id)) = parent_and_id {
                        let _ = al_hle::win64_os_ext::human_cpp_batch1::push_dlg_list_item(
                            parent as usize,
                            id as i32,
                            text,
                        );
                    }
                    return handle as isize;
                }
            }
            return 0x5456_0001isize;
        }
        0x1101 => {
            // TVM_DELETEITEM: delete all items when lparam is null or TVI_ROOT,
            // or delete the matching item handle (and its descendants).
            let raw = lparam as usize;
            let mut map = linux_treeview_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(tv) = map.get_mut(&h) else {
                return 0;
            };
            if raw == 0 || raw == 0xFFFF_0000 || raw == usize::wrapping_sub(0, 0x10000) {
                tv.items.clear();
                return 1;
            }
            let before = tv.items.len();
            let mut doomed = vec![raw];
            let mut i = 0;
            while i < doomed.len() {
                let target = doomed[i];
                for &(item_h, parent_h, _) in &tv.items {
                    if parent_h == target && !doomed.contains(&item_h) {
                        doomed.push(item_h);
                    }
                }
                i += 1;
            }
            tv.items.retain(|(item_h, _, _)| !doomed.contains(item_h));
            return if tv.items.len() != before { 1 } else { 0 };
        }
        0x1105 => {
            // TVM_GETCOUNT
            let map = linux_treeview_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            return map.get(&h).map_or(0, |tv| tv.items.len() as isize);
        }
        _ => {}
    }
    hle_def_window_proc_w(hwnd, msg, wparam, lparam)
}

unsafe extern "win64" fn hle_send_message_w(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
) -> isize {
    send_message_impl(hwnd, msg, wparam, lparam, true)
}

unsafe extern "win64" fn hle_send_message_a(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
) -> isize {
    send_message_impl(hwnd, msg, wparam, lparam, false)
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
    if win_state.as_ref().is_some_and(|st| st.minimized) {
        *rect = [0, 0, 0, 0];
        return 1;
    }
    if let Some((w, h_px)) = al_rhi::query_external_hwnd_client_extent(h) {
        *rect = [0, 0, w as i32, h_px as i32];
        return 1;
    }
    if let Some(st) = win_state {
        let cls_lower = st.class_name.to_ascii_lowercase();
        let eff_h = if cls_lower.contains("toolbarwindow") || cls_lower.contains("rebarwindow") {
            if st.height <= 2 {
                28
            } else {
                st.height
            }
        } else if cls_lower.contains("statusbar") {
            if st.height <= 2 {
                22
            } else {
                st.height
            }
        } else if cls_lower.contains("combobox") && (st.height <= 2 || st.height > 40) {
            24
        } else {
            st.height
        };
        *rect = [0, 0, st.width as i32, eff_h as i32];
        return 1;
    }
    0
}

unsafe extern "win64" fn hle_get_window_rect(hwnd: *mut c_void, rect: *mut [i32; 4]) -> i32 {
    if hle_get_client_rect(hwnd, rect) == 0 {
        return 0;
    }
    let h = hwnd as usize as u64;
    if let Some((ox, oy)) = al_hle::win64_os_ext::default_os_ext()
        .godot_batch3
        .window_screen_origin(h)
    {
        let client = *rect;
        *rect = [
            ox,
            oy,
            ox.saturating_add(client[2]),
            oy.saturating_add(client[3]),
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

/// Keeps `AdjustWindowRectExForDpi` aligned with `hle_adjust_window_rect_ex` and
/// `WindowRuntime`'s client-rect-only window model (host compositor owns chrome).
/// Without this, apps such as GLFW 3.4 and Raylib 5.5 inflate client rects by
/// fake Win32 border/caption insets (+16/+39 or +2/+25), clipping the top edge.
unsafe extern "win64" fn hle_adjust_window_rect_ex_for_dpi(
    rect: *mut [i32; 4],
    _style: u32,
    _menu: i32,
    _ex_style: u32,
    _dpi: u32,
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
    if index == -4 {
        let builtin_fn = builtin_control_wndproc as *const () as usize;
        let is_builtin = env
            .windows
            .window_state(h)
            .is_some_and(|s| is_builtin_control_class(&s.class_name));
        let mut procs = env
            .hwnd_procs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev_proc = procs.get(&h).copied().unwrap_or(0);
        if new_val as usize == builtin_fn {
            procs.remove(&h);
        } else if new_val != 0 {
            procs.insert(h, new_val as usize);
        }
        drop(procs);
        set_last_error(0);
        if prev == 0 && prev_proc == 0 && is_builtin {
            return builtin_fn as isize;
        }
        return if prev != 0 { prev } else { prev_proc as isize };
    }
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
        -4 => {
            let p = env
                .hwnd_procs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .copied()
                .unwrap_or(0);
            if p == 0 && is_builtin_control_class(&win_st.class_name) {
                builtin_control_wndproc as *const () as isize
            } else {
                p as isize
            }
        } // GWLP_WNDPROC
        -6 => env.guest_base as usize as isize, // GWLP_HINSTANCE
        -16 => win_st.style as isize,           // GWL_STYLE
        -20 => win_st.ex_style as isize,        // GWL_EXSTYLE
        _ => 0,
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win64WindowPos {
    hwnd: u64,
    hwnd_insert_after: u64,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    flags: u32,
}

unsafe extern "win64" fn hle_set_window_pos(
    hwnd: *mut c_void,
    after: *mut c_void,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    flags: u32,
) -> i32 {
    if LinuxExecEnv::get_env().is_some_and(|env| !GuestThreadGuard::owns(&env.input_runtime)) {
        return 0;
    }
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowpos
    if flags & 0x00c0 != 0 {
        gb3_hook_poll_window_input();
    }
    let h = hwnd as usize as u64;
    if al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled() {
        eprintln!("[win-pos] hwnd=0x{h:x} ({x},{y} {cx}x{cy}) flags=0x{flags:x}");
    }
    al_hle::win64_os_ext::default_os_ext()
        .godot_batch3
        .note_window_pos(h, x, y, cx, cy, flags);
    al_hle::win64_os_ext::default_os_ext()
        .godot_user32_final_n_z
        .note_window_pos(h, x, y, cx, cy, flags);
    if h != 0 && ((flags & 0x0001) == 0 || (flags & 0x0002) == 0) {
        let mut map = linux_child_windows()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for list in map.values_mut() {
            if let Some(entry) = list.iter_mut().find(|c| c.hwnd == h) {
                if (flags & 0x0002) == 0 {
                    entry.x = x;
                    entry.y = y;
                }
                if (flags & 0x0001) == 0 && cx >= 0 && cy >= 0 {
                    entry.w = cx;
                    entry.h = cy;
                }
                break;
            }
        }
    }
    if (flags & 0x0001) == 0 && cx > 0 && cy > 0 {
        if let Some(env) = LinuxExecEnv::get_env() {
            if env
                .windows
                .request_client_resize(h, cx as u32, cy as u32, &env.recorder)
            {
                al_rhi::update_linux_virtual_hwnd_extent(h, cx as u32, cy as u32);
                al_hle::win64_os_ext::wgl_linux_bridge::notify_window_resized(
                    h, cx as u32, cy as u32,
                );
            }
        }
    }
    if h != 0 && ((flags & 0x0001) == 0 || (flags & 0x0002) == 0) {
        let should_dispatch = LinuxExecEnv::get_env().is_some_and(|env| {
            env.windows.window_state(h).is_some_and(|s| !s.destroyed)
                && (env
                    .hwnd_procs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&h)
                    .copied()
                    .unwrap_or(0)
                    != 0
                    || al_hle::win64_os_ext::default_os_ext()
                        .comctl_comdlg_imm
                        .has_subclass(h))
        });
        if should_dispatch {
            thread_local! {
                static SWP_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
            }
            let depth = SWP_DEPTH.with(|d| d.get());
            if depth < 16 {
                let wp = Win64WindowPos {
                    hwnd: h,
                    hwnd_insert_after: after as usize as u64,
                    x,
                    y,
                    cx,
                    cy,
                    flags,
                };
                SWP_DEPTH.with(|d| d.set(depth + 1));
                let _ =
                    send_message_impl(hwnd, 0x0047, 0, &wp as *const Win64WindowPos as i64, true);
                SWP_DEPTH.with(|d| d.set(depth));
            }
        }
    }
    gb3_sync_pointer_lock();
    1
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-movewindow
unsafe extern "win64" fn hle_move_window(
    hwnd: *mut c_void,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    _repaint: i32,
) -> i32 {
    hle_set_window_pos(hwnd, ptr::null_mut(), x, y, w, h, 0)
}

unsafe extern "win64" fn hle_get_async_key_state(vkey: i32) -> i16 {
    let Some(env) = LinuxExecEnv::get_env().filter(|env| {
        GuestThreadGuard::owns(&env.input_runtime) && !env.guest_exited.load(Ordering::Acquire)
    }) else {
        return 0;
    };
    pump_virtual_hwnd_events(&env);
    u8::try_from(vkey).map_or(0, |vk| env.windows.async_key_state(vk))
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getkeystate
unsafe extern "win64" fn hle_get_key_state(vkey: i32) -> i16 {
    let Some(env) =
        LinuxExecEnv::get_env().filter(|env| GuestThreadGuard::owns(&env.input_runtime))
    else {
        return 0;
    };
    pump_virtual_hwnd_events(&env);
    let Ok(vk) = u8::try_from(vkey) else { return 0 };
    let state = env.windows.key_state(vk);
    ((state as i16 & 128) << 8) | i16::from(state & 1)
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

unsafe extern "win64" fn hle_load_icon_w(inst: *mut c_void, name: *const u16) -> *mut c_void {
    let raw = name as usize;
    let res_id = if raw == 0 {
        None
    } else if raw <= 0xFFFF {
        Some(al_loader::resources::ResourceId::Id(raw as u32))
    } else {
        read_wstr(name).and_then(|s| {
            al_hle::win64_os_ext::kernel32_rsrc::parse_resource_str_or_hash_id(&s).ok()
        })
    };
    if let Some(id) = res_id {
        if let Some(hicon) =
            al_hle::win64_os_ext::human_cpp_batch1::load_icon_from_rsrc(inst as usize, &id)
        {
            return hicon as *mut c_void;
        }
    }
    0x0001_0002usize as *mut c_void
}

unsafe extern "win64" fn hle_load_icon_a(inst: *mut c_void, name: *const u8) -> *mut c_void {
    let raw = name as usize;
    let res_id = if raw == 0 {
        None
    } else if raw <= 0xFFFF {
        Some(al_loader::resources::ResourceId::Id(raw as u32))
    } else {
        read_cstr(name).and_then(|s| {
            al_hle::win64_os_ext::kernel32_rsrc::parse_resource_str_or_hash_id(&s).ok()
        })
    };
    if let Some(id) = res_id {
        if let Some(hicon) =
            al_hle::win64_os_ext::human_cpp_batch1::load_icon_from_rsrc(inst as usize, &id)
        {
            return hicon as *mut c_void;
        }
    }
    0x0001_0002usize as *mut c_void
}

// =========================================================================
// Real Win32 RT_DIALOG instantiation, GDI32 painting, and modal message loop
// =========================================================================

const WM_INITDIALOG: u32 = 0x0110;
const DLG_BASE_UNIT_X: i32 = 7;
const DLG_BASE_UNIT_Y: i32 = 14;

#[derive(Clone)]
struct LinuxDialogControl {
    id: u32,
    hwnd: u64,
    class_name: String,
    default_text: String,
    style: u32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

#[derive(Clone)]
struct LinuxDialogRecord {
    title: String,
    width: u32,
    height: u32,
    hdc: usize,
    controls: Vec<LinuxDialogControl>,
}

static LINUX_DIALOGS: OnceLock<Mutex<BTreeMap<u64, LinuxDialogRecord>>> = OnceLock::new();

fn linux_dialogs() -> &'static Mutex<BTreeMap<u64, LinuxDialogRecord>> {
    LINUX_DIALOGS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn is_linux_dialog(hwnd: u64) -> bool {
    linux_dialogs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&hwnd)
}

fn linux_control_parent_and_id(child_hwnd: u64) -> Option<(u64, u32)> {
    {
        let map = linux_dialogs()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (&parent, rec) in map.iter() {
            for c in &rec.controls {
                if c.hwnd == child_hwnd {
                    return Some((parent, c.id));
                }
            }
        }
    }
    let children = linux_child_windows()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (&parent, list) in children.iter() {
        for c in list {
            if c.hwnd == child_hwnd {
                return Some((parent, c.id));
            }
        }
    }
    None
}

fn du_x(x: i16) -> i32 {
    (i32::from(x) * DLG_BASE_UNIT_X) / 4
}

fn du_y(y: i16) -> i32 {
    (i32::from(y) * DLG_BASE_UNIT_Y) / 8
}

fn dialog_or_ord_text(v: &al_loader::resource_decoders::DialogOrOrd) -> String {
    match v {
        al_loader::resource_decoders::DialogOrOrd::Name(s) => s.clone(),
        al_loader::resource_decoders::DialogOrOrd::Ordinal(ord) => format!("#{ord}"),
        al_loader::resource_decoders::DialogOrOrd::None => String::new(),
    }
}

fn dialog_control_class_name(v: &al_loader::resource_decoders::DialogOrOrd) -> String {
    if let Some(std_cls) = v.standard_control_class() {
        return std_cls.to_owned();
    }
    match v {
        al_loader::resource_decoders::DialogOrOrd::Name(s) => s.clone(),
        al_loader::resource_decoders::DialogOrOrd::Ordinal(ord) => format!("#{ord}"),
        al_loader::resource_decoders::DialogOrOrd::None => "Static".to_owned(),
    }
}

fn paint_linux_dialog(dlg_hwnd: u64) {
    let record = linux_dialogs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&dlg_hwnd)
        .cloned();
    let Some(rec) = record else {
        return;
    };
    let live_title = al_hle::win64_os_ext::default_os_ext()
        .godot_user32_batch6
        .window_title(dlg_hwnd)
        .filter(|t| !t.is_empty())
        .unwrap_or(rec.title);
    let d_usize = dlg_hwnd as usize;
    let paint_controls: Vec<al_hle::win64_os_ext::gdi_raster::DialogPaintControl> = rec
        .controls
        .iter()
        .map(|c| {
            let kind = al_hle::win64_os_ext::gdi_raster::DialogControlKind::classify(
                &c.class_name,
                c.style,
            );
            let text = match kind {
                al_hle::win64_os_ext::gdi_raster::DialogControlKind::ListBox
                | al_hle::win64_os_ext::gdi_raster::DialogControlKind::TreeView
                | al_hle::win64_os_ext::gdi_raster::DialogControlKind::ListView => {
                    let items = al_hle::win64_os_ext::human_cpp_batch1::query_dlg_list_items(
                        d_usize,
                        c.id as i32,
                    );
                    if !items.is_empty() {
                        items.join("\n")
                    } else {
                        al_hle::win64_os_ext::human_cpp_batch1::query_dlg_item_text(
                            d_usize,
                            c.id as i32,
                        )
                        .or_else(|| {
                            al_hle::win64_os_ext::default_os_ext()
                                .godot_user32_batch6
                                .window_title(c.hwnd)
                        })
                        .unwrap_or_else(|| c.default_text.clone())
                    }
                }
                al_hle::win64_os_ext::gdi_raster::DialogControlKind::ComboBox => {
                    let items = al_hle::win64_os_ext::human_cpp_batch1::query_dlg_list_items(
                        d_usize,
                        c.id as i32,
                    );
                    let sel = al_hle::win64_os_ext::human_cpp_batch1::query_dlg_cur_sel(
                        d_usize,
                        c.id as i32,
                    );
                    if let Some(item) = (sel >= 0).then(|| items.get(sel as usize)).flatten() {
                        item.clone()
                    } else {
                        al_hle::win64_os_ext::human_cpp_batch1::query_dlg_item_text(
                            d_usize,
                            c.id as i32,
                        )
                        .unwrap_or_else(|| c.default_text.clone())
                    }
                }
                al_hle::win64_os_ext::gdi_raster::DialogControlKind::ProgressBar => {
                    let pb = linux_progressbar_states()
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .get(&c.hwnd)
                        .cloned()
                        .unwrap_or_default();
                    format!(
                        "\x1d{}\x1f{}\x1f{}\x1f{}\x1f{}\x1f{}",
                        pb.pos, pb.min, pb.max, pb.bar_color, pb.bk_color, pb.state
                    )
                }
                al_hle::win64_os_ext::gdi_raster::DialogControlKind::TrackBar => {
                    let tb = linux_trackbar_states()
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .get(&c.hwnd)
                        .cloned()
                        .unwrap_or_default();
                    let vert = i32::from((c.style & 0x0002) != 0);
                    format!(
                        "\x1d{}\x1f{}\x1f{}\x1f{}\x1f{}\x1f{}\x1f{}\x1f{}",
                        tb.pos,
                        tb.min,
                        tb.max,
                        tb.tic_freq,
                        tb.sel_start,
                        tb.sel_end,
                        i32::from(tb.has_sel),
                        vert
                    )
                }
                _ => al_hle::win64_os_ext::human_cpp_batch1::query_dlg_item_text(
                    d_usize,
                    c.id as i32,
                )
                .or_else(|| {
                    al_hle::win64_os_ext::default_os_ext()
                        .godot_user32_batch6
                        .window_title(c.hwnd)
                })
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| c.default_text.clone()),
            };
            let checked =
                al_hle::win64_os_ext::human_cpp_batch1::query_dlg_check_state(d_usize, c.id as i32)
                    != 0;
            // Respect live ShowWindow(SW_HIDE/SW_SHOW) state when tracked, otherwise WS_VISIBLE.
            let visible = LinuxExecEnv::get_env()
                .and_then(|env| env.windows.window_state(c.hwnd))
                .map_or((c.style & 0x1000_0000) != 0, |s| s.visible);
            let enabled = (c.style & 0x0800_0000) == 0
                && !al_hle::win64_os_ext::default_os_ext()
                    .sdl3_raylib_wgpu
                    .is_window_disabled(c.hwnd);
            let multiline = (c.style & 0x0000_0004) != 0; // ES_MULTILINE
            al_hle::win64_os_ext::gdi_raster::DialogPaintControl {
                id: c.id,
                kind,
                text,
                x: c.x,
                y: c.y,
                w: c.w,
                h: c.h,
                checked,
                visible,
                enabled,
                multiline,
            }
        })
        .collect();

    let store = al_hle::win64_os_ext::gdi_framebuffer::GdiFramebufferStore::global();
    al_hle::win64_os_ext::gdi_raster::render_win32_dialog_surface(
        store,
        rec.hdc,
        &live_title,
        rec.width,
        rec.height,
        &paint_controls,
    );
    al_hle::win64_os_ext::gdi_framebuffer::present_and_capture_hdc(rec.hdc);
}

fn linux_create_dialog_indirect_param_w(
    h_instance: usize,
    lp_template: usize,
    hwnd_parent: usize,
    dlg_proc: usize,
    dw_init_param: isize,
) -> usize {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    if lp_template < 0x10000 {
        set_last_error(87); // ERROR_INVALID_PARAMETER
        return 0;
    }
    // Parse standard Win32 DLGTEMPLATE or DLGTEMPLATEEX header (public SDK format).
    let (style, ex_style, cx, cy) = unsafe {
        let sig = ptr::read_unaligned((lp_template + 2) as *const u16);
        if sig == 0xFFFF {
            let ex_st = ptr::read_unaligned((lp_template + 8) as *const u32);
            let st = ptr::read_unaligned((lp_template + 12) as *const u32);
            let w = ptr::read_unaligned((lp_template + 22) as *const i16);
            let h = ptr::read_unaligned((lp_template + 24) as *const i16);
            (st, ex_st, w, h)
        } else {
            let st = ptr::read_unaligned(lp_template as *const u32);
            let ex_st = ptr::read_unaligned((lp_template + 4) as *const u32);
            let w = ptr::read_unaligned((lp_template + 14) as *const i16);
            let h = ptr::read_unaligned((lp_template + 16) as *const i16);
            (st, ex_st, w, h)
        }
    };
    let cls_w: [u16; 7] = [
        b'#' as u16,
        b'3' as u16,
        b'2' as u16,
        b'7' as u16,
        b'7' as u16,
        b'0' as u16,
        0,
    ];
    let empty_w: [u16; 1] = [0];
    let eff_w = du_x(cx).max(1);
    let eff_h = du_y(cy).max(1);
    let hwnd = unsafe {
        hle_create_window_ex_w(
            ex_style,
            cls_w.as_ptr(),
            empty_w.as_ptr(),
            style,
            0,
            0,
            eff_w,
            eff_h,
            hwnd_parent as *mut c_void,
            ptr::null_mut(),
            h_instance as *mut c_void,
            ptr::null_mut(),
        )
    } as usize as u64;
    if hwnd == 0 {
        return 0;
    }
    if dlg_proc != 0 {
        env.hwnd_procs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd, dlg_proc);
        // SAFETY: Registered guest DLGPROC follows Win64 ABI (HWND, UINT, WPARAM, LPARAM) -> INT_PTR.
        unsafe {
            let proc_fn: unsafe extern "win64" fn(u64, u32, u64, i64) -> isize =
                std::mem::transmute(dlg_proc);
            const WM_INITDIALOG: u32 = 0x0110;
            let _ = proc_fn(hwnd, WM_INITDIALOG, 0, dw_init_param as i64);
        }
    }
    hwnd as usize
}

fn linux_create_dialog_param(
    h_instance: usize,
    res_name: al_loader::resources::ResourceId,
    h_wnd_parent: usize,
    dlg_proc: usize,
    init_param: isize,
    wide: bool,
) -> usize {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    let os_ext = al_hle::win64_os_ext::default_os_ext();
    let Some(tpl) = os_ext
        .kernel32_rsrc
        .load_dialog_template(h_instance, &res_name)
    else {
        set_last_error(1814); // ERROR_RESOURCE_NAME_NOT_FOUND
        return 0;
    };

    let client_w = (du_x(tpl.cx).max(160)) as u32;
    let client_h = (du_y(tpl.cy).max(100)) as u32;
    let dlg_title = if tpl.title.is_empty() {
        "Dialog".to_owned()
    } else {
        tpl.title.clone()
    };
    let initially_visible = (tpl.style & 0x1000_0000) != 0;
    let desc = CreateWindowDesc {
        ex_style: tpl.ex_style,
        class_name: "#32770".to_owned(),
        title: dlg_title.clone(),
        style: tpl.style,
        x: du_x(tpl.x).max(0),
        y: du_y(tpl.y).max(0),
        width: client_w as i32,
        height: client_h as i32,
    };
    let Ok(dlg_hwnd) = env
        .windows
        .create_window_for_class(wide, wide, desc, &env.recorder)
    else {
        return 0;
    };

    env.hwnd_procs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(dlg_hwnd, dlg_proc);
    env.tracked_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(dlg_hwnd);
    register_linux_virtual_hwnd(dlg_hwnd, &dlg_title, client_w, client_h, env.live_gpu);
    os_ext
        .godot_user32_batch6
        .note_window_text(dlg_hwnd, &dlg_title);
    os_ext
        .godot_user32_final_a_m
        .note_window_created(dlg_hwnd, h_wnd_parent as u64, 0, tpl.style);
    os_ext
        .godot_user32_final_a_m
        .begin_dialog_session(dlg_hwnd, h_wnd_parent as u64);

    let hdc = os_ext.godot_user32_final_n_z.acquire_window_dc(dlg_hwnd) as usize;
    al_hle::win64_os_ext::wgl_linux_bridge::register_dc_hwnd(hdc, dlg_hwnd);

    let mut controls = Vec::with_capacity(tpl.items.len());
    let mut first_focus_hwnd = 0u64;
    for item in &tpl.items {
        let cls = dialog_control_class_name(&item.window_class);
        let text = dialog_or_ord_text(&item.title);
        let cx = du_x(item.cx).max(4);
        let cy = du_y(item.cy).max(4);
        let c_desc = CreateWindowDesc {
            ex_style: item.ex_style,
            class_name: cls.clone(),
            title: text.clone(),
            style: item.style,
            x: du_x(item.x),
            y: du_y(item.y),
            width: cx,
            height: cy,
        };
        let Ok(child_hwnd) = env
            .windows
            .create_window_for_class(wide, wide, c_desc, &env.recorder)
        else {
            continue;
        };
        if first_focus_hwnd == 0 && (item.style & 0x0001_0000) != 0 {
            first_focus_hwnd = child_hwnd;
        }
        os_ext
            .godot_user32_batch6
            .note_window_text(child_hwnd, &text);
        os_ext
            .godot_user32_batch6
            .note_window_parent(child_hwnd, dlg_hwnd);
        os_ext.godot_user32_final_a_m.note_window_created(
            child_hwnd,
            dlg_hwnd,
            item.id as u64,
            item.style,
        );
        os_ext
            .godot_user32_final_a_m
            .register_dialog_item(dlg_hwnd, item.id as i32, child_hwnd);
        os_ext
            .godot_batch3
            .note_window_pos(child_hwnd, du_x(item.x), du_y(item.y), cx, cy, 0);
        controls.push(LinuxDialogControl {
            id: item.id,
            hwnd: child_hwnd,
            class_name: cls,
            default_text: text,
            style: item.style,
            x: du_x(item.x),
            y: du_y(item.y),
            w: cx,
            h: cy,
        });
    }

    linux_dialogs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            dlg_hwnd,
            LinuxDialogRecord {
                title: dlg_title.clone(),
                width: client_w,
                height: client_h,
                hdc,
                controls,
            },
        );

    if al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled() {
        eprintln!(
            "[dialog] created hwnd=0x{dlg_hwnd:x} res={res_name} title={dlg_title:?} {client_w}x{client_h} controls={}",
            tpl.items.len()
        );
    }

    if dlg_proc >= 0x10000 {
        let proc_fn: unsafe extern "win64" fn(u64, u32, u64, i64) -> isize =
            unsafe { std::mem::transmute(dlg_proc) };
        let _ = unsafe { proc_fn(dlg_hwnd, WM_INITDIALOG, first_focus_hwnd, init_param as i64) };
    }

    // Respect live WS_VISIBLE (or WM_INITDIALOG ShowWindow) before presenting modeless dialogs.
    let vis_after_init = env
        .windows
        .window_state(dlg_hwnd)
        .map_or(initially_visible, |s| s.visible);
    if vis_after_init {
        paint_linux_dialog(dlg_hwnd);
        env.dirty_paint_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(dlg_hwnd);
    }

    set_last_error(0);
    dlg_hwnd as usize
}

fn linux_dialog_box_param(
    h_instance: usize,
    res_name: al_loader::resources::ResourceId,
    h_wnd_parent: usize,
    dlg_proc: usize,
    init_param: isize,
    wide: bool,
) -> isize {
    let dlg_hwnd_usize = linux_create_dialog_param(
        h_instance,
        res_name,
        h_wnd_parent,
        dlg_proc,
        init_param,
        wide,
    );
    if dlg_hwnd_usize == 0 {
        return -1;
    }
    let dlg_hwnd = dlg_hwnd_usize as u64;
    if let Some(env) = LinuxExecEnv::get_env() {
        let was_vis = env
            .windows
            .window_state(dlg_hwnd)
            .is_some_and(|s| s.visible);
        if !was_vis {
            let _ = env.windows.show_window(dlg_hwnd, 5, &env.recorder);
            paint_linux_dialog(dlg_hwnd);
            env.dirty_paint_hwnds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(dlg_hwnd);
        }
    }
    let os_ext = al_hle::win64_os_ext::default_os_ext();
    let max_iters: usize = std::env::var("AL_DIALOG_MAX_ITERS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .or_else(|| {
            std::env::var("AL_MAX_FRAMES")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .map(|n| n.max(1).saturating_mul(2))
        })
        .unwrap_or(60);

    let mut msg = Win64Msg {
        hwnd: 0,
        message: 0,
        _pad0: 0,
        w_param: 0,
        l_param: 0,
        time: 0,
        pt_x: 0,
        pt_y: 0,
        _pad1: 0,
    };

    let mut iter = 0usize;
    while iter < max_iters {
        iter += 1;
        if os_ext
            .godot_user32_final_a_m
            .poll_dialog_ended(dlg_hwnd)
            .is_some()
        {
            break;
        }
        if let Some(env) = LinuxExecEnv::get_env() {
            if env.guest_exited.load(Ordering::Acquire) || !env.windows.is_live_window(dlg_hwnd) {
                break;
            }
        }
        let has_msg =
            unsafe { peek_message(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE, wide, true) };
        if has_msg != 0 {
            if msg.message == WM_QUIT {
                POSTED_QUIT.with(|c| c.set(Some(msg.w_param)));
                break;
            }
            if msg.message == WM_PAINT && msg.hwnd == dlg_hwnd {
                paint_linux_dialog(dlg_hwnd);
                if let Some(env) = LinuxExecEnv::get_env() {
                    env.dirty_paint_hwnds
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .remove(&dlg_hwnd);
                }
            }
            let _ = unsafe { dispatch_message(&msg, wide) };
        } else {
            paint_linux_dialog(dlg_hwnd);
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
    }

    let final_res = os_ext
        .godot_user32_final_a_m
        .finish_dialog_session(dlg_hwnd)
        .map_or(0, |(ended, res)| if ended { res } else { 0 });

    // Clean up dialog + child controls.
    if let Some(rec) = linux_dialogs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&dlg_hwnd)
    {
        if let Some(env) = LinuxExecEnv::get_env() {
            for ctrl in &rec.controls {
                let _ = retire_window(&env, ctrl.hwnd);
            }
            let _ = retire_window(&env, dlg_hwnd);
            env.dirty_paint_hwnds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&dlg_hwnd);
            env.hwnd_procs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&dlg_hwnd);
        }
        let _ = os_ext
            .godot_user32_final_n_z
            .release_window_dc(rec.hdc as *mut c_void);
    }
    al_hle::win64_os_ext::human_cpp_batch1::clear_dlg_state(dlg_hwnd_usize);
    os_ext
        .godot_user32_final_a_m
        .note_window_destroyed(dlg_hwnd);
    final_res
}

const LINUX_DIALOG_RUNTIME_HOOKS: al_hle::win64_os_ext::human_cpp_batch1::DialogRuntimeHooks =
    al_hle::win64_os_ext::human_cpp_batch1::DialogRuntimeHooks {
        create_dialog_param: linux_create_dialog_param,
        dialog_box_param: linux_dialog_box_param,
    };

type ClassMenuEntry = (usize, al_loader::resources::ResourceId);

fn linux_class_menus() -> &'static Mutex<std::collections::HashMap<String, ClassMenuEntry>> {
    static MAP: OnceLock<Mutex<std::collections::HashMap<String, ClassMenuEntry>>> =
        OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

#[derive(Clone, Debug, Default)]
struct LinuxTabState {
    items: Vec<String>,
    cur_sel: i32,
}

#[derive(Clone, Debug)]
struct LinuxUpDownState {
    buddy: u64,
    min: i32,
    max: i32,
    pos: i32,
}

impl Default for LinuxUpDownState {
    fn default() -> Self {
        Self {
            buddy: 0,
            min: 0,
            max: 100,
            pos: 0,
        }
    }
}

fn linux_tab_states() -> &'static Mutex<std::collections::HashMap<u64, LinuxTabState>> {
    static MAP: OnceLock<Mutex<std::collections::HashMap<u64, LinuxTabState>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

#[derive(Clone, Debug)]
struct LinuxTrackBarState {
    min: i32,
    max: i32,
    pos: i32,
    page_size: i32,
    line_size: i32,
    tic_freq: i32,
    sel_start: i32,
    sel_end: i32,
    has_sel: bool,
}

impl Default for LinuxTrackBarState {
    fn default() -> Self {
        Self {
            min: 0,
            max: 100,
            pos: 0,
            page_size: 20,
            line_size: 1,
            tic_freq: 10,
            sel_start: 0,
            sel_end: 0,
            has_sel: false,
        }
    }
}

#[derive(Clone, Debug)]
struct LinuxProgressBarState {
    min: i32,
    max: i32,
    pos: i32,
    step: i32,
    bar_color: u32,
    bk_color: u32,
    state: u32,
    marquee: bool,
}

impl Default for LinuxProgressBarState {
    fn default() -> Self {
        Self {
            min: 0,
            max: 100,
            pos: 0,
            step: 10,
            bar_color: 0xFF00_0000,
            bk_color: 0xFF00_0000,
            state: 1, // PBST_NORMAL
            marquee: false,
        }
    }
}

fn normalize_edit_sel(cur_len: usize, raw_start: isize, raw_end: isize) -> (usize, usize) {
    if raw_start == -1 {
        return (cur_len, cur_len);
    }
    let a = if raw_start < 0 {
        0
    } else {
        (raw_start as usize).min(cur_len)
    };
    let b = if raw_end == -1 {
        cur_len
    } else if raw_end < 0 {
        0
    } else {
        (raw_end as usize).min(cur_len)
    };
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn edit_replace_sel_utf16(cur: &str, start: usize, end: usize, repl: &str) -> (String, usize) {
    let mut u16s: Vec<u16> = cur.encode_utf16().collect();
    let s = start.min(u16s.len());
    let e = end.min(u16s.len()).max(s);
    let r: Vec<u16> = repl.encode_utf16().collect();
    let caret = s + r.len();
    u16s.splice(s..e, r);
    (String::from_utf16_lossy(&u16s), caret)
}

fn linux_edit_selections() -> &'static Mutex<std::collections::HashMap<u64, (usize, usize)>> {
    static MAP: OnceLock<Mutex<std::collections::HashMap<u64, (usize, usize)>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn linux_trackbar_states() -> &'static Mutex<std::collections::HashMap<u64, LinuxTrackBarState>> {
    static MAP: OnceLock<Mutex<std::collections::HashMap<u64, LinuxTrackBarState>>> =
        OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn linux_progressbar_states(
) -> &'static Mutex<std::collections::HashMap<u64, LinuxProgressBarState>> {
    static MAP: OnceLock<Mutex<std::collections::HashMap<u64, LinuxProgressBarState>>> =
        OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn linux_updown_states() -> &'static Mutex<std::collections::HashMap<u64, LinuxUpDownState>> {
    static MAP: OnceLock<Mutex<std::collections::HashMap<u64, LinuxUpDownState>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

#[derive(Default)]
struct LinuxListViewState {
    columns: Vec<(i32, String)>,
    rows: Vec<Vec<Option<String>>>,
    item_params: Vec<isize>,
    item_cb_flags: Vec<bool>,
    item_states: std::collections::HashMap<usize, u32>,
    owner_data: bool,
    virtual_count: usize,
    ex_style: u32,
}

struct LinuxTreeViewState {
    items: Vec<(usize, usize, String)>,
    next_handle: usize,
}

impl Default for LinuxTreeViewState {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            next_handle: 0x5456_0001,
        }
    }
}

#[derive(Default)]
struct LinuxStatusBarState {
    rights: Vec<i32>,
    parts: Vec<String>,
}

fn linux_listview_states() -> &'static Mutex<std::collections::HashMap<u64, LinuxListViewState>> {
    static MAP: OnceLock<Mutex<std::collections::HashMap<u64, LinuxListViewState>>> =
        OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn linux_treeview_states() -> &'static Mutex<std::collections::HashMap<u64, LinuxTreeViewState>> {
    static MAP: OnceLock<Mutex<std::collections::HashMap<u64, LinuxTreeViewState>>> =
        OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn linux_statusbar_states() -> &'static Mutex<std::collections::HashMap<u64, LinuxStatusBarState>> {
    static MAP: OnceLock<Mutex<std::collections::HashMap<u64, LinuxStatusBarState>>> =
        OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn format_treeview_lines(items: &[(usize, usize, String)]) -> String {
    let mut lines = Vec::with_capacity(items.len());
    for &(handle, parent, ref text) in items {
        let mut depth = 0usize;
        let mut cur_parent = parent;
        while cur_parent != 0 && cur_parent != 0xFFFF_0000 && depth < 8 {
            if cur_parent == handle {
                break;
            }
            if let Some(&(_, next_p, _)) = items.iter().find(|it| it.0 == cur_parent) {
                depth += 1;
                cur_parent = next_p;
            } else {
                break;
            }
        }
        let indent = "  ".repeat(depth);
        lines.push(format!("{indent}{text}"));
    }
    lines.join("\n")
}

fn linux_datetime_states() -> &'static Mutex<std::collections::HashMap<u64, [u16; 8]>> {
    static MAP: OnceLock<Mutex<std::collections::HashMap<u64, [u16; 8]>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn linux_screen_origin(hwnd: u64) -> Option<(i32, i32)> {
    if hwnd == 0 {
        return None;
    }
    let os_ext = al_hle::win64_os_ext::default_os_ext();
    let map = linux_child_windows()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut cur = hwnd;
    let mut sx = 0i32;
    let mut sy = 0i32;
    let mut found_any = false;
    for _ in 0..16 {
        let mut parent_hit: Option<(u64, i32, i32)> = None;
        for (&parent_k, list) in map.iter() {
            if let Some(c) = list.iter().find(|entry| entry.hwnd == cur) {
                parent_hit = Some((parent_k, c.x, c.y));
                break;
            }
        }
        let (dx, dy) = if let Some([l, t, _, _]) = os_ext.godot_batch3.window_rect_for(cur) {
            found_any = true;
            (l, t)
        } else if let Some((_, cx, cy)) = parent_hit {
            found_any = true;
            (cx, cy)
        } else {
            break;
        };
        sx = sx.saturating_add(dx);
        sy = sy.saturating_add(dy);
        let Some((parent_k, _, _)) = parent_hit else {
            break;
        };
        if parent_k == 0 || parent_k == cur {
            break;
        }
        cur = parent_k;
    }
    found_any.then_some((sx, sy))
}

fn linux_child_windows() -> &'static Mutex<std::collections::HashMap<u64, Vec<LinuxDialogControl>>>
{
    static MAP: OnceLock<Mutex<std::collections::HashMap<u64, Vec<LinuxDialogControl>>>> =
        OnceLock::new();
    MAP.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn linux_reparent_child(child: u64, new_parent: u64) {
    if child == 0 {
        return;
    }
    let mut map = linux_child_windows()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut found: Option<LinuxDialogControl> = None;
    let mut empty_keys = Vec::new();
    for (&parent_k, list) in map.iter_mut() {
        if let Some(idx) = list.iter().position(|c| c.hwnd == child) {
            if parent_k == new_parent {
                return;
            }
            found = Some(list.remove(idx));
            if list.is_empty() {
                empty_keys.push(parent_k);
            }
            break;
        }
    }
    for k in empty_keys {
        map.remove(&k);
    }
    if let Some(ctrl) = found {
        if new_parent != 0 {
            let bucket = map.entry(new_parent).or_default();
            if !bucket.iter().any(|c| c.hwnd == child) {
                bucket.push(ctrl);
            }
        }
    }
}

fn linux_apply_defer_window_pos(
    h_wnd: usize,
    h_wnd_insert_after: usize,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    u_flags: u32,
) {
    unsafe {
        let _ = hle_set_window_pos(
            h_wnd as *mut c_void,
            h_wnd_insert_after as *mut c_void,
            x,
            y,
            cx,
            cy,
            u_flags,
        );
    }
}

fn collect_toplevel_controls_recursive(
    root: u64,
    parent: u64,
    ox: i32,
    oy: i32,
    depth: u32,
    out: &mut Vec<al_hle::win64_os_ext::gdi_raster::DialogPaintControl>,
) {
    if depth > 6 || out.len() > 256 {
        return;
    }
    let children = linux_child_windows()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&parent)
        .cloned()
        .unwrap_or_default();
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    let os_ext = al_hle::win64_os_ext::default_os_ext();
    for c in children {
        let cls_lower = c.class_name.to_ascii_lowercase();
        if cls_lower.contains("tooltips_class") || cls_lower == "directorextension" {
            continue;
        }
        let st = env.windows.window_state(c.hwnd);
        if st.as_ref().is_some_and(|s| s.destroyed) {
            continue;
        }
        let visible = st
            .as_ref()
            .map_or((c.style & 0x1000_0000) != 0, |s| s.visible);
        if !visible {
            continue;
        }
        let parent_state = env.windows.window_state(parent);
        let parent_w = parent_state.as_ref().map_or(0i32, |s| s.width as i32);
        let parent_h = parent_state.as_ref().map_or(0i32, |s| s.height as i32);
        let kind =
            al_hle::win64_os_ext::gdi_raster::DialogControlKind::classify(&c.class_name, c.style);
        let rect = os_ext.godot_batch3.window_rect_for(c.hwnd);
        let (mut rx, mut ry, mut rw, mut rh) = if let Some([l, t, r, b]) = rect {
            (ox + l, oy + t, (r - l).max(4), (b - t).max(4))
        } else {
            (
                ox + c.x,
                oy + c.y,
                st.as_ref().map_or(c.w, |s| s.width as i32).max(4),
                st.as_ref().map_or(c.h, |s| s.height as i32).max(4),
            )
        };
        // Standard Win32 docking when apps leave chrome strips unmeasured during init.
        if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::StatusBar
            && rh <= 4
            && parent_w >= 80
            && parent_h >= 60
        {
            rx = ox;
            ry = oy + parent_h - 22;
            rw = parent_w;
            rh = 22;
        } else if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::Toolbar
            && parent == root
            && rh <= 4
            && parent_w >= 80
            && parent_h >= 60
        {
            rx = ox;
            ry = oy;
            rw = parent_w;
            rh = 28;
        } else if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::ComboBox && rh > 40 {
            rh = 24;
        }
        if parent != root && (12..=40).contains(&parent_h) && rh > parent_h {
            rh = parent_h;
        }
        if parent != root && parent_w >= 24 && rw > parent_w {
            rw = parent_w;
        }
        let has_children = linux_child_windows()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&c.hwnd)
            .is_some_and(|v| !v.is_empty());
        if has_children
            && (cls_lower.contains("content")
                || cls_lower.contains("panel")
                || cls_lower.contains("container")
                || cls_lower == "#32770")
        {
            collect_toplevel_controls_recursive(root, c.hwnd, rx, ry, depth + 1, out);
            continue;
        }
        let live_text = if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::Editor
            && cls_lower.contains("scintilla")
        {
            read_scintilla_text(&env, c.hwnd)
                .filter(|t| !t.is_empty())
                .or_else(|| {
                    os_ext
                        .godot_user32_batch6
                        .window_title(c.hwnd)
                        .filter(|t| !t.is_empty())
                })
                .unwrap_or_else(|| c.default_text.clone())
        } else if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::TabControl {
            linux_tab_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&c.hwnd)
                .filter(|s| !s.items.is_empty())
                .map(|s| {
                    let sel = s.cur_sel.clamp(0, (s.items.len() - 1) as i32);
                    format!("{sel}\x1f{}", s.items.join("\x1f"))
                })
                .unwrap_or_else(|| c.default_text.clone())
        } else if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::TreeView {
            linux_treeview_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&c.hwnd)
                .filter(|tv| !tv.items.is_empty())
                .map(|tv| format_treeview_lines(&tv.items))
                .or_else(|| {
                    let items = al_hle::win64_os_ext::human_cpp_batch1::query_dlg_list_items(
                        root as usize,
                        c.id as i32,
                    );
                    (!items.is_empty()).then(|| items.join("\n"))
                })
                .unwrap_or_else(|| c.default_text.clone())
        } else if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::ListView {
            let lv_snapshot = {
                linux_listview_states()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&c.hwnd)
                    .filter(|lv| !lv.columns.is_empty())
                    .map(|lv| {
                        let is_owner_data = (c.style & 0x0000_1000) != 0
                            || lv.owner_data
                            || (lv.virtual_count > 0 && lv.rows.is_empty());
                        let row_count = if is_owner_data {
                            lv.virtual_count
                        } else {
                            lv.rows.len()
                        };
                        (
                            lv.columns.clone(),
                            lv.rows.clone(),
                            lv.item_params.clone(),
                            lv.item_cb_flags.clone(),
                            is_owner_data,
                            row_count,
                        )
                    })
            };
            if let Some((columns, rows, item_params, cb_flags, is_owner_data, row_count)) =
                lv_snapshot
            {
                let hdr = columns
                    .iter()
                    .map(|(cx, title)| format!("{cx}={title}"))
                    .collect::<Vec<_>>()
                    .join("\x1f");
                let mut out = String::from(hdr.as_str());
                let max_vis = ((rh - 22).max(20) / 20 + 2).clamp(1, 64) as usize;
                let render_rows = row_count.min(max_vis);
                let col_count = columns.len();
                for r_idx in 0..render_rows {
                    let row_cb = is_owner_data || cb_flags.get(r_idx).copied().unwrap_or(false);
                    let row_lp = item_params.get(r_idx).copied().unwrap_or(0);
                    let mut cells = Vec::with_capacity(col_count);
                    for c_idx in 0..col_count {
                        let stored = rows
                            .get(r_idx)
                            .and_then(|r| r.get(c_idx))
                            .and_then(|v| v.clone());
                        let cell_text = if let Some(t) = stored {
                            t
                        } else if row_cb {
                            // SAFETY: Queries the parent window's registered Win64 WNDPROC
                            // using a valid stack-allocated NMLVDISPINFOW buffer.
                            unsafe {
                                query_listview_dispinfo_text(
                                    &env,
                                    c.hwnd,
                                    parent,
                                    c.id,
                                    r_idx as i32,
                                    c_idx as i32,
                                    row_lp,
                                    true,
                                )
                            }
                            .unwrap_or_default()
                        } else {
                            String::new()
                        };
                        cells.push(cell_text);
                    }
                    out.push('\x1e');
                    out.push_str(&cells.join("\x1f"));
                }
                out
            } else {
                os_ext
                    .godot_user32_batch6
                    .window_title(c.hwnd)
                    .filter(|t| !t.is_empty())
                    .unwrap_or_else(|| c.default_text.clone())
            }
        } else if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::StatusBar {
            linux_statusbar_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&c.hwnd)
                .filter(|sb| sb.parts.len() > 1 && sb.parts.iter().any(|s| !s.is_empty()))
                .map(|sb| {
                    sb.parts
                        .iter()
                        .enumerate()
                        .map(|(i, label)| {
                            let right = sb.rights.get(i).copied().unwrap_or(-1);
                            format!("{right}={label}")
                        })
                        .collect::<Vec<_>>()
                        .join("\x1f")
                })
                .unwrap_or_else(|| {
                    os_ext
                        .godot_user32_batch6
                        .window_title(c.hwnd)
                        .filter(|t| !t.is_empty())
                        .unwrap_or_else(|| c.default_text.clone())
                })
        } else if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::ListBox {
            let items = al_hle::win64_os_ext::human_cpp_batch1::query_dlg_list_items(
                parent as usize,
                c.id as i32,
            );
            let root_items = if items.is_empty() && parent != root {
                al_hle::win64_os_ext::human_cpp_batch1::query_dlg_list_items(
                    root as usize,
                    c.id as i32,
                )
            } else {
                items
            };
            if !root_items.is_empty() {
                root_items.join("\n")
            } else {
                os_ext
                    .godot_user32_batch6
                    .window_title(c.hwnd)
                    .filter(|t| !t.is_empty())
                    .unwrap_or_else(|| c.default_text.clone())
            }
        } else if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::ComboBox {
            let items = al_hle::win64_os_ext::human_cpp_batch1::query_dlg_list_items(
                parent as usize,
                c.id as i32,
            );
            let sel = al_hle::win64_os_ext::human_cpp_batch1::query_dlg_cur_sel(
                parent as usize,
                c.id as i32,
            );
            let root_items = if items.is_empty() && parent != root {
                al_hle::win64_os_ext::human_cpp_batch1::query_dlg_list_items(
                    root as usize,
                    c.id as i32,
                )
            } else {
                items
            };
            let root_sel = if sel < 0 && parent != root {
                al_hle::win64_os_ext::human_cpp_batch1::query_dlg_cur_sel(
                    root as usize,
                    c.id as i32,
                )
            } else {
                sel
            };
            if let Some(item) = (root_sel >= 0)
                .then(|| root_items.get(root_sel as usize))
                .flatten()
            {
                item.clone()
            } else {
                os_ext
                    .godot_user32_batch6
                    .window_title(c.hwnd)
                    .filter(|t| !t.is_empty())
                    .unwrap_or_else(|| c.default_text.clone())
            }
        } else if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::ProgressBar {
            let pb = linux_progressbar_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&c.hwnd)
                .cloned()
                .unwrap_or_default();
            format!(
                "\x1d{}\x1f{}\x1f{}\x1f{}\x1f{}\x1f{}",
                pb.pos, pb.min, pb.max, pb.bar_color, pb.bk_color, pb.state
            )
        } else if kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::TrackBar {
            let tb = linux_trackbar_states()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&c.hwnd)
                .cloned()
                .unwrap_or_default();
            let vert = i32::from((c.style & 0x0002) != 0);
            format!(
                "\x1d{}\x1f{}\x1f{}\x1f{}\x1f{}\x1f{}\x1f{}\x1f{}",
                tb.pos,
                tb.min,
                tb.max,
                tb.tic_freq,
                tb.sel_start,
                tb.sel_end,
                i32::from(tb.has_sel),
                vert
            )
        } else if cls_lower.contains("sysdatetimepick") {
            os_ext
                .godot_user32_batch6
                .window_title(c.hwnd)
                .filter(|t| !t.is_empty())
                .unwrap_or_else(|| {
                    if (c.style & 0x000F) == 0x0009 {
                        "12:00:00".to_owned()
                    } else {
                        "2026-12-20".to_owned()
                    }
                })
        } else {
            os_ext
                .godot_user32_batch6
                .window_title(c.hwnd)
                .filter(|t| !t.is_empty())
                .unwrap_or_else(|| c.default_text.clone())
        };
        let checked = al_hle::win64_os_ext::human_cpp_batch1::query_dlg_check_state(
            root as usize,
            c.id as i32,
        ) != 0;
        let enabled =
            (c.style & 0x0800_0000) == 0 && !os_ext.sdl3_raylib_wgpu.is_window_disabled(c.hwnd);
        out.push(al_hle::win64_os_ext::gdi_raster::DialogPaintControl {
            id: c.id,
            kind,
            text: live_text,
            x: rx,
            y: ry,
            w: rw,
            h: rh,
            checked,
            visible: true,
            enabled,
            multiline: (c.style & 0x0000_0004) != 0,
        });
        if has_children {
            collect_toplevel_controls_recursive(root, c.hwnd, rx, ry, depth + 1, out);
        }
    }
}

fn collect_visible_child_d2d_targets(
    parent: u64,
    ox: i32,
    oy: i32,
    depth: u32,
    out: &mut Vec<(u64, i32, i32, i32, i32)>,
) {
    if depth > 6 || out.len() > 64 {
        return;
    }
    let children = linux_child_windows()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&parent)
        .cloned()
        .unwrap_or_default();
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    let os_ext = al_hle::win64_os_ext::default_os_ext();
    for c in children {
        let st = env.windows.window_state(c.hwnd);
        if st.as_ref().is_some_and(|s| s.destroyed) {
            continue;
        }
        let visible = st
            .as_ref()
            .map_or((c.style & 0x1000_0000) != 0, |s| s.visible);
        if !visible {
            continue;
        }
        let rect = os_ext.godot_batch3.window_rect_for(c.hwnd);
        let (rx, ry, rw, rh) = if let Some([l, t, r, b]) = rect {
            (ox + l, oy + t, (r - l).max(0), (b - t).max(0))
        } else {
            (
                ox + c.x,
                oy + c.y,
                st.as_ref().map_or(c.w, |s| s.width as i32).max(0),
                st.as_ref().map_or(c.h, |s| s.height as i32).max(0),
            )
        };
        if rw >= 8 && rh >= 8 {
            out.push((c.hwnd, rx, ry, rw, rh));
        }
        collect_visible_child_d2d_targets(c.hwnd, rx, ry, depth + 1, out);
    }
}

fn read_scintilla_text(env: &LinuxExecEnv, hwnd: u64) -> Option<String> {
    const SCI_GETLENGTH: u32 = 2006;
    const SCI_GETTEXT: u32 = 2182;
    const MAX_PREVIEW_BYTES: usize = 16 * 1024;
    let wndproc = env
        .hwnd_procs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&hwnd)
        .copied()
        .unwrap_or(0);
    if wndproc == 0 {
        return None;
    }
    // SAFETY: Registered guest wndproc follows the Win64 WNDPROC signature, and
    // SCI_GETLENGTH / SCI_GETTEXT are standard read-only Scintilla queries.
    unsafe {
        let proc_fn: unsafe extern "win64" fn(u64, u32, u64, i64) -> isize =
            std::mem::transmute(wndproc);
        let total = proc_fn(hwnd, SCI_GETLENGTH, 0, 0);
        if total <= 0 {
            return None;
        }
        let take = (total as usize).min(MAX_PREVIEW_BYTES);
        let mut buf = vec![0u8; take + 1];
        let written = proc_fn(
            hwnd,
            SCI_GETTEXT,
            (take + 1) as u64,
            buf.as_mut_ptr() as usize as i64,
        );
        let end = if written > 0 {
            (written as usize).min(take)
        } else {
            buf.iter().position(|&b| b == 0).unwrap_or(0)
        };
        buf.truncate(end);
        // Strip trailing NUL if Scintilla included it in the count.
        if let Some(nul) = buf.iter().position(|&b| b == 0) {
            buf.truncate(nul);
        }
        let s = String::from_utf8_lossy(&buf).into_owned();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }
}

fn paint_linux_toplevel_window(hwnd: u64) {
    if hwnd == 0 || is_linux_dialog(hwnd) {
        return;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    let Some(win_st) = env.windows.window_state(hwnd) else {
        return;
    };
    if win_st.destroyed || !win_st.visible || (win_st.style & 0x4000_0000) != 0 {
        return;
    }
    if win_st.width < 120 || win_st.height < 80 {
        return;
    }
    let cls_lower = win_st.class_name.to_ascii_lowercase();
    if cls_lower == "directorextension" || cls_lower.contains("tooltips_class") {
        return;
    }
    let os_ext = al_hle::win64_os_ext::default_os_ext();
    let hdc = os_ext.godot_user32_final_n_z.acquire_window_dc(hwnd) as usize;
    if hdc == 0 {
        return;
    }
    let store = al_hle::win64_os_ext::gdi_framebuffer::GdiFramebufferStore::global();
    let d2d_toplevel = al_hle::d2d1_com::snapshot_hwnd_frame(hwnd);
    // Never overwrite a window whose pixels the guest already painted via GDI BitBlt/StretchDIBits
    // (for example `lite-xl.exe` or SDL2 software rendering), unless this window actively renders
    // its client area through a top-level Direct2D ID2D1HwndRenderTarget.
    if store.present_count(hdc) > 0 && d2d_toplevel.is_none() {
        return;
    }
    let h_menu = {
        let gui_menu = os_ext.gui_apps_ext.window_menu(hwnd as usize);
        if gui_menu != 0 {
            Some(gui_menu)
        } else {
            os_ext.sdl3_raylib_wgpu.get_window_menu(hwnd)
        }
    };
    let menu_items: Vec<String> = h_menu
        .map(|hm| {
            let loaded = al_hle::win64_os_ext::human_cpp_batch1::lookup_loaded_menu(hm)
                .map(|tpl| {
                    tpl.items
                        .into_iter()
                        .map(|it| it.text)
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            if !loaded.is_empty() {
                loaded
            } else {
                os_ext.godot_user32_final_a_m.menu_item_texts(hm)
            }
        })
        .unwrap_or_default();
    let mut controls = Vec::new();
    collect_toplevel_controls_recursive(hwnd, hwnd, 0, 0, 0, &mut controls);
    // Paint background container chrome (TabControl, GroupBox) before foreground controls
    // so sibling child controls inside tab pages / group boxes are never occluded.
    controls.sort_by_key(|c| match c.kind {
        al_hle::win64_os_ext::gdi_raster::DialogControlKind::TabControl => 0u8,
        al_hle::win64_os_ext::gdi_raster::DialogControlKind::GroupBox => 1u8,
        _ => 2u8,
    });
    // Only synthesize classic Win32 top-level chrome for windows that actually carry
    // a real menu, visible child controls, or a top-level Direct2D surface.
    if menu_items.is_empty() && controls.is_empty() && d2d_toplevel.is_none() {
        return;
    }
    let live_title = os_ext
        .godot_user32_batch6
        .window_title(hwnd)
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| {
            if win_st.title.is_empty() {
                win_st.class_name.clone()
            } else {
                win_st.title.clone()
            }
        });
    if al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled() {
        eprintln!(
            "[win-paint] hwnd=0x{hwnd:x} hdc=0x{hdc:x} presents={} menus={} ctrls={} d2d={} size={}x{} title={live_title:?}",
            store.present_count(hdc),
            menu_items.len(),
            controls.len(),
            d2d_toplevel.is_some(),
            win_st.width,
            win_st.height,
        );
    }
    al_hle::win64_os_ext::wgl_linux_bridge::register_dc_hwnd(hdc, hwnd);
    let d2d_bg = d2d_toplevel
        .as_ref()
        .map(|f| (f.width, f.height, f.to_xrgb()));
    let guest_bg = if d2d_bg.is_none() {
        store.last_hwnd_guest_frame(hwnd)
    } else {
        None
    };
    let bg_ref = d2d_bg
        .as_ref()
        .or(guest_bg.as_ref())
        .map(|(bw, bh, bpx)| (*bw, *bh, bpx.as_slice()));
    al_hle::win64_os_ext::gdi_raster::render_win32_toplevel_surface_with_bg(
        store,
        hdc,
        &live_title,
        &menu_items,
        win_st.width,
        win_st.height,
        &controls,
        bg_ref,
    );
    let cw = win_st.width.clamp(240, 2048) as i32;
    let ch = win_st.height.clamp(160, 2048) as i32;
    let menu_h = if menu_items.is_empty() {
        0
    } else {
        al_hle::win64_os_ext::gdi_raster::MENU_BAR_HEIGHT
    };
    let mut bottom_reserved = 0u32;
    for ctrl in &controls {
        if !ctrl.visible || ctrl.w <= 2 || ctrl.h <= 2 {
            continue;
        }
        let cy0 = ctrl.y.max(0);
        let cy1 = ctrl.y.saturating_add(ctrl.h).min(ch);
        if ctrl.kind == al_hle::win64_os_ext::gdi_raster::DialogControlKind::StatusBar
            && cy1 >= ch - 4
            && cy0 >= ch - 48
        {
            bottom_reserved = bottom_reserved.max((ch - cy0) as u32);
        }
    }
    store.record_hwnd_client_layout(
        hwnd,
        al_hle::win64_os_ext::gdi_framebuffer::HwndClientLayout {
            hdc,
            origin_x: al_hle::win64_os_ext::gdi_raster::DIALOG_FRAME_BORDER,
            origin_y: al_hle::win64_os_ext::gdi_raster::DIALOG_FRAME_BORDER
                + al_hle::win64_os_ext::gdi_raster::DIALOG_CAPTION_HEIGHT
                + menu_h,
            width: cw as u32,
            height: ch as u32,
            bottom_reserved,
        },
    );
    // Give visible custom-wndproc leaf child windows (e.g. Direct2D canvases) a chance
    // to paint and composite their published ID2D1HwndRenderTarget surfaces.
    let mut d2d_children = Vec::new();
    collect_visible_child_d2d_targets(hwnd, 0, 0, 0, &mut d2d_children);
    let trace = al_hle::win64_os_ext::gdi_framebuffer::gdi_trace_enabled();
    for (child_hwnd, rx, ry, rw, rh) in d2d_children {
        if al_hle::d2d1_com::snapshot_hwnd_frame(child_hwnd).is_none() {
            let has_children = linux_child_windows()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&child_hwnd)
                .is_some_and(|v| !v.is_empty());
            let child_cls = env
                .windows
                .window_state(child_hwnd)
                .map(|s| s.class_name.to_ascii_lowercase())
                .unwrap_or_default();
            let is_container =
                has_children || child_cls.contains("container") || child_cls == "#32770";
            let child_proc = env
                .hwnd_procs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&child_hwnd)
                .copied()
                .unwrap_or(0);
            if trace {
                eprintln!(
                    "[d2d-child] hwnd=0x{child_hwnd:x} cls={child_cls:?} ({rx},{ry} {rw}x{rh}) container={is_container} proc=0x{child_proc:x}"
                );
            }
            if !is_container && child_proc != 0 {
                // SAFETY: Registered guest child window procedure uses Win64 WNDPROC ABI.
                unsafe {
                    let proc_fn: unsafe extern "win64" fn(u64, u32, u64, i64) -> isize =
                        std::mem::transmute(child_proc);
                    let _ = proc_fn(child_hwnd, WM_PAINT, 0, 0);
                }
                if trace {
                    let has_frame = al_hle::d2d1_com::snapshot_hwnd_frame(child_hwnd).is_some();
                    eprintln!(
                        "[d2d-child] painted hwnd=0x{child_hwnd:x} published_frame={has_frame}"
                    );
                }
            }
        }
        if let Some(frame) = al_hle::d2d1_com::snapshot_hwnd_frame(child_hwnd) {
            let menu_h = if menu_items.is_empty() {
                0
            } else {
                al_hle::win64_os_ext::gdi_raster::MENU_BAR_HEIGHT
            };
            let client_x = al_hle::win64_os_ext::gdi_raster::DIALOG_FRAME_BORDER;
            let client_y = al_hle::win64_os_ext::gdi_raster::DIALOG_FRAME_BORDER
                + al_hle::win64_os_ext::gdi_raster::DIALOG_CAPTION_HEIGHT
                + menu_h;
            if trace {
                eprintln!(
                    "[d2d-child] blit hwnd=0x{child_hwnd:x} {}x{} bgra={} -> ({},{})",
                    frame.width,
                    frame.height,
                    frame.is_bgra,
                    client_x + rx,
                    client_y + ry
                );
            }
            store.blit_packed32_to_hdc(
                hdc,
                [client_x + rx, client_y + ry],
                [frame.width, frame.height],
                &frame.pixels,
                frame.is_bgra,
            );
        }
    }
    al_hle::win64_os_ext::gdi_framebuffer::present_and_capture_hdc(hdc);
}

struct LinuxDialogHooksGuard;
impl Drop for LinuxDialogHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::human_cpp_batch1::set_dialog_runtime_hooks(None);
        al_hle::win64_os_ext::human_cpp_batch4::set_create_dialog_indirect_hook(None);
        al_hle::win64_os_ext::human_cpp_batch1::set_defer_window_pos_hook(None);
        al_hle::win64_os_ext::godot_batch3::set_screen_origin_hook(None);
        linux_dialogs()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        linux_class_menus()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        linux_child_windows()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        linux_tab_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        linux_updown_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        linux_datetime_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        linux_listview_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        linux_treeview_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        linux_statusbar_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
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
    let os_ext = al_hle::win64_os_ext::default_os_ext();
    os_ext.godot_user32_batch6.set_process_dpi_aware(true);
    if os_ext.engine_ui.dpi_awareness() <= 0 {
        os_ext.engine_ui.set_dpi_awareness(1);
    }
    1
}

unsafe extern "win64" fn hle_set_process_dpi_awareness_context(ctx: isize) -> i32 {
    let os_ext = al_hle::win64_os_ext::default_os_ext();
    let aware = !matches!(ctx, -1 | -5);
    os_ext.godot_user32_batch6.set_process_dpi_aware(aware);
    let _ = os_ext.engine_ui.set_dpi_awareness_context(ctx);
    1
}

fn linux_accel_get_key_state(vkey: i32) -> i16 {
    // SAFETY: Mirrors Win64 HLE call on active guest thread.
    unsafe { hle_get_key_state(vkey) }
}

fn linux_accel_send_command(hwnd: usize, cmd_id: u16, wide: bool) -> isize {
    const WM_COMMAND: u32 = 0x0111;
    let wparam = u64::from(cmd_id) | (1u64 << 16); // HIWORD = 1 indicates accelerator
                                                   // SAFETY: Caller supplies a valid Win32 HWND value on the active guest thread.
    unsafe { send_message_impl(hwnd as *mut c_void, WM_COMMAND, wparam, 0, wide) }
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
        .is_some_and(|st| st.minimized);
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

fn is_linux_child_window(hwnd: u64) -> bool {
    if hwnd == 0 {
        return false;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    env.windows
        .window_state(hwnd)
        .is_some_and(|w| (w.style & 0x4000_0000) != 0)
}

unsafe extern "win64" fn hle_get_dc(hwnd: *mut c_void) -> *mut c_void {
    let h = hwnd as usize as u64;
    if h == 0 {
        return 0x0002_0001usize as *mut c_void;
    }
    al_hle::win64_os_ext::gdi_framebuffer::set_child_hwnd(h, is_linux_child_window(h));
    let hdc = al_hle::win64_os_ext::default_os_ext()
        .godot_user32_final_n_z
        .acquire_window_dc(h);
    al_hle::win64_os_ext::wgl_linux_bridge::register_dc_hwnd(hdc as usize, h);
    hdc
}

unsafe extern "win64" fn hle_release_dc(_hwnd: *mut c_void, hdc: *mut c_void) -> i32 {
    al_hle::win64_os_ext::gdi_framebuffer::present_and_capture_hdc(hdc as usize);
    al_hle::win64_os_ext::wgl_linux_bridge::release_dc(hdc as usize);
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
        al_hle::win64_os_ext::gdi_framebuffer::set_child_hwnd(h, is_linux_child_window(h));
        let dc = al_hle::win64_os_ext::default_os_ext()
            .godot_user32_final_n_z
            .acquire_window_dc(h);
        al_hle::win64_os_ext::wgl_linux_bridge::register_dc_hwnd(dc as usize, h);
        dc
    };
    if !ps.is_null() {
        std::slice::from_raw_parts_mut(ps, 72).fill(0);
        ptr::write_unaligned(ps.cast::<usize>(), hdc as usize);
    }
    hdc
}

unsafe extern "win64" fn hle_end_paint(hwnd: *mut c_void, ps: *const u8) -> i32 {
    if !ps.is_null() {
        let hdc = ptr::read_unaligned(ps.cast::<usize>());
        let hwnd_u64 = hwnd as usize as u64;
        if hwnd_u64 != 0 {
            let store = al_hle::win64_os_ext::gdi_framebuffer::GdiFramebufferStore::global();
            if let Some((w, h, pixels)) = store.snapshot(hdc) {
                let non_uniform = pixels.first().is_some_and(|&f| {
                    pixels
                        .iter()
                        .any(|&p| (p & 0x00FF_FFFF) != (f & 0x00FF_FFFF))
                });
                if non_uniform {
                    store.record_hwnd_guest_frame(hwnd_u64, w, h, &pixels);
                }
            }
        }
        al_hle::win64_os_ext::gdi_framebuffer::present_and_capture_hdc(hdc);
        let _ = al_hle::win64_os_ext::default_os_ext()
            .godot_user32_final_n_z
            .release_window_dc(hdc as *mut c_void);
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
    x_dest: i32,
    y_dest: i32,
    dest_w: i32,
    dest_h: i32,
    x_src: i32,
    y_src: i32,
    src_w: i32,
    src_h: i32,
    bits: *const c_void,
    bmi: *const c_void,
    usage: u32,
    rop: u32,
) -> i32 {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("GDI32.dll", "StretchDIBits", HleCallDisposition::Handled);
    }
    al_hle::win64_os_ext::godot_msvcrt_gdi_final::hle_gdi32_stretch_dibits(
        hdc, x_dest, y_dest, dest_w, dest_h, x_src, y_src, src_w, src_h, bits, bmi, usage, rop,
    )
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
    let peer = env.winsock.peer_socket(s as u64);
    let rc = env.winsock.closesocket(s as u64, &env.recorder);
    if rc == 0 {
        al_hle::win64_os_ext::uv_ext::on_socket_closed(&env.winsock, s as u64, peer, &env.recorder);
        env.iocp_file_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(s as u64));
    }
    rc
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
    let rc = env.winsock.connect(s as u64, sa, &env.recorder);
    if rc == 0 {
        al_hle::win64_os_ext::uv_ext::on_socket_connect_complete(
            &env.winsock,
            s as u64,
            &env.recorder,
        );
    }
    rc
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
    let mut exited_code = None;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return INVALID_SOCKET as usize;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            INVALID_SOCKET as usize
        } else {
            let out = match env.winsock.accept(s as u64, &env.recorder) {
                Ok((accepted, peer)) => {
                    write_raw_sockaddr(addr, len, peer);
                    accepted as usize
                }
                Err(_) => INVALID_SOCKET as usize,
            };
            if let Some(code) = process_exit_code_if_exited(&env) {
                exited_code = Some(code);
            }
            out
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    res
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
    let mut exited_code = None;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return SOCKET_ERROR;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            SOCKET_ERROR
        } else {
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
            let out = match env.winsock.select(&r, &w, &e, tv, &env.recorder) {
                Ok(ready) => {
                    write_fd_set(rfds, &ready.read);
                    write_fd_set(wfds, &ready.write);
                    write_fd_set(efds, &ready.except);
                    (ready.read.len() + ready.write.len() + ready.except.len()) as i32
                }
                Err(_) => SOCKET_ERROR,
            };
            if let Some(code) = process_exit_code_if_exited(&env) {
                exited_code = Some(code);
            }
            out
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    res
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
    let sent = env.winsock.send(s as u64, slice, &env.recorder);
    if sent > 0 {
        if let Some(peer) = env.winsock.peer_socket(s as u64) {
            al_hle::win64_os_ext::uv_ext::notify_socket_readable(&env.winsock, peer, &env.recorder);
        }
    }
    sent
}

unsafe extern "win64" fn hle_ws2_recv(s: usize, buf: *mut u8, len: i32, _flags: i32) -> i32 {
    let mut exited_code = None;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return SOCKET_ERROR;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            SOCKET_ERROR
        } else if len < 0 || (len > 0 && buf.is_null()) {
            env.winsock.set_last_error(WSAEINVAL);
            SOCKET_ERROR
        } else {
            let out = match env.winsock.recv(s as u64, len as usize, &env.recorder) {
                Ok(data) => {
                    if !data.is_empty() {
                        ptr::copy_nonoverlapping(data.as_ptr(), buf, data.len());
                    }
                    data.len() as i32
                }
                Err(_) => SOCKET_ERROR,
            };
            if let Some(code) = process_exit_code_if_exited(&env) {
                exited_code = Some(code);
            }
            out
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    res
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
    let mut exited_code = None;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return SOCKET_ERROR;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            SOCKET_ERROR
        } else if len < 0 || (len > 0 && buf.is_null()) {
            env.winsock.set_last_error(WSAEINVAL);
            SOCKET_ERROR
        } else {
            let out = match env.winsock.recvfrom(s as u64, len as usize, &env.recorder) {
                Ok((sa, data)) => {
                    if !data.is_empty() {
                        ptr::copy_nonoverlapping(data.as_ptr(), buf, data.len());
                    }
                    write_raw_sockaddr(from, fromlen, sa);
                    data.len() as i32
                }
                Err(_) => SOCKET_ERROR,
            };
            if let Some(code) = process_exit_code_if_exited(&env) {
                exited_code = Some(code);
            }
            out
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    res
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
    let peer = env.winsock.peer_socket(s as u64);
    let rc = env.winsock.shutdown(s as u64, how, &env.recorder);
    if rc == 0 && matches!(how, 1 | 2) {
        if let Some(p) = peer {
            al_hle::win64_os_ext::uv_ext::notify_socket_readable(&env.winsock, p, &env.recorder);
        }
    }
    rc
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
    let Some(eff_align) = align.max(16).checked_next_power_of_two() else {
        return ptr::null_mut();
    };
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

unsafe extern "win64" fn hle_crt_aligned_realloc(
    memblock: *mut c_void,
    size: usize,
    align: usize,
) -> *mut c_void {
    if memblock.is_null() {
        return hle_crt_aligned_malloc(size, align);
    }
    if size == 0 {
        hle_crt_free(memblock);
        return ptr::null_mut();
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let Some(eff_align) = align.max(16).checked_next_power_of_two() else {
        return ptr::null_mut();
    };
    let Ok(new_layout) = Layout::from_size_align(size, eff_align) else {
        return ptr::null_mut();
    };
    let old_addr = memblock as usize;
    let Some(old_requested_size) = env
        .heap_shard(old_addr)
        .get(&old_addr)
        .map(|e| e.requested_size)
    else {
        return ptr::null_mut();
    };
    let new_raw = alloc(new_layout);
    let Some(new_ptr) = NonNull::new(new_raw) else {
        return ptr::null_mut();
    };
    let copy_len = old_requested_size.min(size);
    if copy_len > 0 {
        ptr::copy_nonoverlapping(memblock.cast::<u8>(), new_raw, copy_len);
    }
    env.heap_shard(new_raw as usize).insert(
        new_raw as usize,
        HeapAllocEntry {
            ptr: new_ptr,
            layout: new_layout,
            requested_size: size,
        },
    );
    if let Some(removed) = env.heap_shard(old_addr).remove(&old_addr) {
        dealloc(removed.ptr.as_ptr(), removed.layout);
    }
    new_raw.cast::<c_void>()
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
    let norm = strip_win32_device_prefix(raw_path.trim());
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
    let host_path = if is_nul_device_name(norm) {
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

fn read_crt_stdin_from(
    state: &Mutex<CrtStdinState>,
    reader: &mut impl Read,
    dst: &mut [u8],
) -> usize {
    if dst.is_empty() {
        return 0;
    }
    let mut read_len = 0usize;
    {
        let mut st = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while read_len < dst.len() {
            if let Some(b) = st.unget_buf.pop() {
                dst[read_len] = b;
                read_len += 1;
            } else {
                break;
            }
        }
        if read_len == dst.len() || st.eof || st.err {
            return read_len;
        }
    }
    loop {
        match reader.read(&mut dst[read_len..]) {
            Ok(0) => {
                state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .eof = true;
                break;
            }
            Ok(n) => {
                read_len += n;
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .err = true;
                break;
            }
        }
    }
    read_len
}

fn read_crt_stdin_bytes(env: &LinuxExecEnv, dst: &mut [u8]) -> usize {
    let mut stdin = std::io::stdin();
    read_crt_stdin_from(&env.crt_stdin, &mut stdin, dst)
}

unsafe fn read_crt_stream(env: &LinuxExecEnv, stream: *mut c_void, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    if let Some(std_fd) = crt_stream_std_fd(env, stream) {
        return if std_fd == 0 {
            read_crt_stdin_bytes(env, dst)
        } else {
            0
        };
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

unsafe extern "win64" fn hle_crt_vprintf(fmt: *const u8, ap: *const u64) -> i32 {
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
    if std::io::stdout().write_all(formatted.as_bytes()).is_ok() {
        formatted.len() as i32
    } else {
        -1
    }
}

// Win64 variadic thunks spill register varargs into the caller-reserved 32-byte
// shadow space ([rsp+0x08..0x28]) so they sit contiguously before stack varargs
// ([rsp+0x28..]), yielding an arbitrary-length va_list without truncation.
// Reserve a fresh 40-byte call frame (32-byte shadow + 8-byte alignment) before
// calling the Rust handlers so callee home-space spills cannot clobber the va_list.
std::arch::global_asm!(
    ".pushsection .text,\"ax\",@progbits",
    ".globl al_win64_fprintf_thunk",
    ".type al_win64_fprintf_thunk, @function",
    ".cfi_startproc",
    "al_win64_fprintf_thunk:",
    "mov [rsp + 0x18], r8",
    "mov [rsp + 0x20], r9",
    "lea r8, [rsp + 0x18]",
    "sub rsp, 0x28",
    ".cfi_adjust_cfa_offset 40",
    "call {vfprintf}",
    "add rsp, 0x28",
    ".cfi_adjust_cfa_offset -40",
    "ret",
    ".cfi_endproc",
    ".size al_win64_fprintf_thunk, .-al_win64_fprintf_thunk",
    ".globl al_win64_printf_thunk",
    ".type al_win64_printf_thunk, @function",
    ".cfi_startproc",
    "al_win64_printf_thunk:",
    "mov [rsp + 0x10], rdx",
    "mov [rsp + 0x18], r8",
    "mov [rsp + 0x20], r9",
    "lea rdx, [rsp + 0x10]",
    "sub rsp, 0x28",
    ".cfi_adjust_cfa_offset 40",
    "call {vprintf}",
    "add rsp, 0x28",
    ".cfi_adjust_cfa_offset -40",
    "ret",
    ".cfi_endproc",
    ".size al_win64_printf_thunk, .-al_win64_printf_thunk",
    ".popsection",
    vfprintf = sym hle_crt_vfprintf,
    vprintf = sym hle_crt_vprintf,
);

extern "C" {
    fn al_win64_fprintf_thunk();
    fn al_win64_printf_thunk();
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

unsafe extern "win64" fn hle_crt_freopen(
    filename: *const u8,
    mode: *const u8,
    old_stream: *mut c_void,
) -> *mut c_void {
    let mut new_stream: *mut c_void = ptr::null_mut();
    let rc = hle_crt_freopen_s(&mut new_stream, filename, mode, old_stream);
    if rc == 0 {
        new_stream
    } else {
        ptr::null_mut()
    }
}

static TMPNAM_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
static TMPNAM_STATIC_BUF: Mutex<[u8; 260]> = Mutex::new([0u8; 260]);

fn sandbox_temp_file_paths(env: Option<&LinuxExecEnv>) -> (String, PathBuf) {
    let seq = TMPNAM_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = format!("al_tmp_{}_{}.tmp", std::process::id(), seq);
    let temp_dir = guest_temp_dir_str(env);
    let guest_path = format!("{}\\{fname}", temp_dir.trim_end_matches(['\\', '/']));
    if let Some(e) = env {
        let host = resolve_linux_path(e, &guest_path);
        if host != std::path::Path::new(INVALID_GUEST_HOST_PATH) {
            return (guest_path, host);
        }
    }
    let fallback = std::env::temp_dir().join(&fname);
    (fallback.to_string_lossy().into_owned(), fallback)
}

unsafe extern "win64" fn hle_crt_tmpfile() -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let (guest_path, host_path) = sandbox_temp_file_paths(Some(&env));
    if let Some(parent) = host_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match open_crt_fd_by_path(&env, &guest_path, "w+bx") {
        Ok(fd) => {
            let _ = std::fs::remove_file(&host_path);
            set_crt_errno(&env, 0);
            alloc_crt_stream_for_fd(&env, fd)
        }
        Err(e) => {
            set_crt_errno(&env, e);
            ptr::null_mut()
        }
    }
}

unsafe extern "win64" fn hle_crt_tmpnam(buf: *mut u8) -> *mut u8 {
    let env = LinuxExecEnv::get_env();
    let (candidate, _) = sandbox_temp_file_paths(env.as_deref());
    let bytes = candidate.as_bytes();
    if bytes.len() >= 260 {
        if let Some(e) = env {
            set_crt_errno(&e, 22);
        }
        return ptr::null_mut();
    }
    if !buf.is_null() && (buf as usize) >= 0x10000 {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
        *buf.add(bytes.len()) = 0;
        return buf;
    }
    let mut static_buf = TMPNAM_STATIC_BUF
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    static_buf[..bytes.len()].copy_from_slice(bytes);
    static_buf[bytes.len()] = 0;
    static_buf.as_mut_ptr()
}

unsafe extern "win64" fn hle_crt_rename(oldname: *const u8, newname: *const u8) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    let (Some(old_s), Some(new_s)) = (read_cstr(oldname), read_cstr(newname)) else {
        set_crt_errno(&env, 22);
        return -1;
    };
    let old_host = resolve_linux_path(&env, &old_s);
    let new_host = resolve_linux_path(&env, &new_s);
    match std::fs::rename(&old_host, &new_host) {
        Ok(()) => {
            set_crt_errno(&env, 0);
            0
        }
        Err(err) => {
            let code = match err.kind() {
                std::io::ErrorKind::NotFound => 2,
                std::io::ErrorKind::PermissionDenied => 13,
                std::io::ErrorKind::AlreadyExists => 17,
                _ => 22,
            };
            set_crt_errno(&env, code);
            -1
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

fn unix_secs_to_system_time(secs: i64) -> Option<SystemTime> {
    if secs >= 0 {
        UNIX_EPOCH.checked_add(std::time::Duration::from_secs(secs as u64))
    } else {
        UNIX_EPOCH.checked_sub(std::time::Duration::from_secs(secs.unsigned_abs()))
    }
}

unsafe extern "win64" fn hle_crt_futime64(fd: i32, times: *const [i64; 2]) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if matches!(fd, 0..=2) {
        set_crt_errno(&env, 9);
        return -1;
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
    let (atime, mtime) = if times.is_null() {
        let now = SystemTime::now();
        (now, now)
    } else {
        let [actime, modtime] = std::ptr::read_unaligned(times);
        let (Some(a), Some(m)) = (
            unix_secs_to_system_time(actime),
            unix_secs_to_system_time(modtime),
        ) else {
            set_crt_errno(&env, 22);
            return -1;
        };
        (a, m)
    };
    let g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ft = FileTimes::new().set_accessed(atime).set_modified(mtime);
    match g.file.set_times(ft) {
        Ok(()) => {
            set_crt_errno(&env, 0);
            0
        }
        Err(_) => {
            set_crt_errno(&env, 13);
            -1
        }
    }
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
    if crt_stream_std_fd(&env, stream) == Some(0) {
        let mut st = env
            .crt_stdin
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.unget_buf.push(ch as u8);
        st.eof = false;
        return ch & 0xFF;
    }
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
    if crt_stream_std_fd(&env, stream) == Some(0) {
        let mut st = env
            .crt_stdin
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &b in bytes.iter().rev() {
            st.unget_buf.push(b);
        }
        st.eof = false;
        return wc;
    }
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
    if buf.is_null() {
        return -1;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if fd == 0 {
        let dst = std::slice::from_raw_parts_mut(buf, count as usize);
        let n = read_crt_stdin_bytes(&env, dst);
        let is_err = n == 0
            && env
                .crt_stdin
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .err;
        return if is_err {
            set_crt_errno(&env, 22);
            -1
        } else {
            n as i32
        };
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
    let val = resolve_guest_env_var(&env, &key, false);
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

unsafe extern "win64" fn hle_crt_getenv_s(
    required_count: *mut usize,
    buffer: *mut u8,
    number_of_elements: usize,
    varname: *const u8,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 22;
    };
    if !required_count.is_null() && (required_count as usize) >= 0x10000 {
        *required_count = 0;
    }
    let Some(key) = read_cstr(varname) else {
        if !buffer.is_null() && (buffer as usize) >= 0x10000 && number_of_elements > 0 {
            *buffer = 0;
        }
        set_crt_errno(&env, 22);
        return 22;
    };
    let val = resolve_guest_env_var(&env, &key, false);
    let Some(v) = val else {
        if !buffer.is_null() && (buffer as usize) >= 0x10000 && number_of_elements > 0 {
            *buffer = 0;
        }
        set_crt_errno(&env, 0);
        return 0;
    };
    let needed = v.len() + 1;
    if !required_count.is_null() && (required_count as usize) >= 0x10000 {
        *required_count = needed;
    }
    if buffer.is_null() && number_of_elements == 0 {
        set_crt_errno(&env, 0);
        return 0;
    }
    if buffer.is_null() || (buffer as usize) < 0x10000 || number_of_elements < needed {
        if !buffer.is_null() && (buffer as usize) >= 0x10000 && number_of_elements > 0 {
            *buffer = 0;
        }
        set_crt_errno(&env, 34); // ERANGE
        return 34;
    }
    ptr::copy_nonoverlapping(v.as_bytes().as_ptr(), buffer, v.len());
    *buffer.add(v.len()) = 0;
    set_crt_errno(&env, 0);
    0
}

unsafe extern "win64" fn hle_crt_beginthread(
    start_address: *const c_void,
    stack_size: u32,
    arglist: *mut c_void,
) -> isize {
    let handle = hle_create_thread(
        std::ptr::null_mut(),
        stack_size as usize,
        start_address,
        arglist,
        0,
        std::ptr::null_mut(),
    );
    if handle.is_null() {
        -1
    } else {
        handle as isize
    }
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
    rclsid: *const c_void,
    p_unk_outer: *mut c_void,
    _dw_cls_context: u32,
    riid: *const c_void,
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
    if !rclsid.is_null() && !riid.is_null() {
        let clsid = ptr::read_unaligned(rclsid.cast::<al_hle::Guid>());
        let iid = ptr::read_unaligned(riid.cast::<al_hle::Guid>());
        if let Some(hr) = al_hle::wic_com::try_co_create_wic_factory(&clsid, p_unk_outer, &iid, ppv)
        {
            return hr;
        }
        if let Some(hr) = al_hle::win64_os_ext::gui_apps_batch7::try_co_create_drop_target_helper(
            &clsid,
            p_unk_outer,
            &iid,
            ppv,
        ) {
            return hr;
        }
        if let Some(hr) =
            al_hle::audio_wasapi::try_co_create_mmdevice_enumerator(&clsid, p_unk_outer, &iid, ppv)
        {
            return hr;
        }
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

#[path = "linux64_exec/symbol_table.rs"]
mod symbol_table;
#[cfg(test)]
use symbol_table::hle_target_addr_for_symbol;
use symbol_table::{hle_crt_data_addr_for, hle_target_addr_for, PRE_EMIT_HLE_CATALOG};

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
        mb_cur_max: Box::new(1),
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
    if let Some(std_fd) = crt_stream_std_fd(&env, stream) {
        return if std_fd == 0 {
            Some(i32::from(
                env.crt_stdin
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .eof,
            ))
        } else {
            Some(0)
        };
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
    if let Some(std_fd) = crt_stream_std_fd(&env, stream) {
        return if std_fd == 0 {
            Some(i32::from(
                env.crt_stdin
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .err,
            ))
        } else {
            Some(0)
        };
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
    if let Some(std_fd) = crt_stream_std_fd(&env, stream) {
        if std_fd != 0 {
            return CrtReadByte::Eof;
        }
        let mut b = [0u8; 1];
        if read_crt_stdin_bytes(&env, &mut b) == 1 {
            return CrtReadByte::Byte(b[0]);
        }
        let is_err = env
            .crt_stdin
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .err;
        return if is_err {
            CrtReadByte::Error
        } else {
            CrtReadByte::Eof
        };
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
    Some(
        env.vfs
            .host_to_guest_win32_path(&guard.host_path)
            .unwrap_or_else(|| guard.host_path.clone()),
    )
}

fn gb3_hook_is_open_pipe_handle(handle: u64) -> bool {
    if matches!(
        handle,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) {
        return true;
    }
    LinuxExecEnv::get_env().is_some_and(|env| {
        env.named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&handle)
    })
}

fn gb3_hook_create_pipe_handles() -> Option<(u64, u64)> {
    let env = LinuxExecEnv::get_env()?;
    let r = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let w = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let pipe = Arc::new(LinuxPipeState::new_anon(w));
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
        sync_pointer_lock: gb3_sync_pointer_lock,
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
    let file_entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle)
        .cloned();
    if let Some(entry) = file_entry {
        let guard = entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let meta = guard.file.metadata().ok()?;
        return Some(al_hle::win64_os_ext::godot_batch4::OpenFileBasicMeta {
            size: meta.len(),
            cursor: guard.cursor,
            delete_on_close: guard.delete_on_close,
            is_dir: meta.is_dir(),
            created_100ns: system_time_to_filetime_100ns(meta.created().ok()),
            accessed_100ns: system_time_to_filetime_100ns(meta.accessed().ok()),
            modified_100ns: system_time_to_filetime_100ns(meta.modified().ok()),
            access_mask: 0x0012_019F,
            mode_flags: 0x20,
        });
    }
    let pipe_entry = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle)
        .cloned();
    if let Some(pipe) = pipe_entry {
        return Some(al_hle::win64_os_ext::godot_batch4::OpenFileBasicMeta {
            access_mask: pipe.access_mask_for(handle),
            mode_flags: 0x20,
            ..Default::default()
        });
    }
    if matches!(
        handle,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) {
        let access_mask = if handle == STD_INPUT_SENTINEL {
            0x0012_0089
        } else {
            0x0012_0116
        };
        return Some(al_hle::win64_os_ext::godot_batch4::OpenFileBasicMeta {
            access_mask,
            mode_flags: 0x20,
            ..Default::default()
        });
    }
    None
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
            let &(atom, wndproc, _) = classes.get(&name.to_ascii_lowercase())?;
            Some(
                al_hle::win64_os_ext::bgfx_wgpu_100::RuntimeWindowClassMeta {
                    atom,
                    wndproc,
                    class_name: name.to_owned(),
                },
            )
        }
        Err(atom) => {
            let (wndproc, _) = env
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

fn bw_hook_spawn_conpty_process(
    req: &al_hle::win64_os_ext::bgfx_wgpu_100::ConPtySpawnRequest,
) -> Result<al_hle::win64_os_ext::bgfx_wgpu_100::ConPtySpawnResult, u32> {
    let env = LinuxExecEnv::get_env().ok_or(ERROR_INVALID_HANDLE)?;
    let pty = al_hle::win64_os_ext::default_os_ext()
        .alacritty_ext
        .pseudo_console_pty(req.hpcon)
        .ok_or(ERROR_INVALID_HANDLE)?;
    let argv = al_hle::win64_os_ext::conpty_linux::parse_win32_command_line(
        req.app_name.as_deref(),
        req.cmd_line.as_deref(),
    );
    let Some((prog, args)) = al_hle::win64_os_ext::conpty_linux::resolve_conpty_command(&argv)
    else {
        env.recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.conpty_spawn_denied",
            None,
            format!("ConPTY CreateProcessW rejected command argv={argv:?}"),
            BTreeMap::new(),
        );
        return Err(ERROR_FILE_NOT_FOUND);
    };
    let cwd_path = req
        .current_dir
        .as_deref()
        .filter(|s| s.starts_with('/'))
        .map(std::path::Path::new);
    let child = pty.spawn_child(&prog, &args, cwd_path).map_err(|err| {
        env.recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.conpty_spawn_failed",
            None,
            format!("ConPTY spawn failed for {}: {err}", prog.display()),
            BTreeMap::new(),
        );
        ERROR_ACCESS_DENIED
    })?;
    let pid = child.id();
    let h_process = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let h_thread = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.conpty_children
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h_process,
            Arc::new(Mutex::new(ConPtyChildState {
                child: Some(child),
                pid,
                exit_code: None,
                io_pump: None,
            })),
        );
    env.conpty_child_threads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h_thread);
    env.recorder.emit_event(
        SubsystemDomain::Hle,
        "hle.conpty_spawn",
        None,
        format!("ConPTY spawned {} (pid={pid})", prog.display()),
        BTreeMap::new(),
    );
    Ok(al_hle::win64_os_ext::bgfx_wgpu_100::ConPtySpawnResult {
        h_process: h_process as usize,
        h_thread: h_thread as usize,
        process_id: pid,
        thread_id: pid,
    })
}

const CHILD_PROCESS_DEPTH_ENV: &str = "AL_CHILD_DEPTH";
const SHARED_SANDBOX_C_ROOT_ENV: &str = "AL_SANDBOX_C_ROOT";
const MAX_CHILD_PROCESS_DEPTH: u32 = 16;
const STARTF_USESTDHANDLES: u32 = 0x0000_0100;
const PROCESS_INFORMATION_BYTES: usize = 24;
const STARTUPINFO_MIN_BYTES: u32 = 104;
const STARTUPINFOEX_MIN_BYTES: u32 = 112;
const PROC_THREAD_ATTR_MAGIC_AL: u64 = 0x414C_5054_414C_0001;
const PROC_THREAD_ATTR_HEADER_BYTES_AL: usize = 32;
const PROC_THREAD_ATTR_ENTRY_BYTES_AL: usize = 24;
const PROC_THREAD_ATTR_MAX_COUNT_AL: u32 = 1024;
const MAX_CREATE_PROCESS_STR_LEN: usize = 32 * 1024;

fn check_child_process_depth(current_depth: u32) -> Result<u32, u32> {
    if current_depth >= MAX_CHILD_PROCESS_DEPTH {
        Err(ERROR_ACCESS_DENIED)
    } else {
        Ok(current_depth + 1)
    }
}

fn validate_shared_sandbox_c_root(raw: &str) -> Option<PathBuf> {
    if raw.is_empty() || raw.contains('\0') {
        return None;
    }
    let path = Path::new(raw);
    if !path.is_absolute() || !path.is_dir() {
        return None;
    }
    let canon = fs::canonicalize(path).ok()?;
    let temp_canon = fs::canonicalize(std::env::temp_dir()).ok()?;
    if canon.parent() != Some(temp_canon.as_path()) {
        return None;
    }
    let leaf = canon.file_name().and_then(|n| n.to_str())?;
    if !leaf.starts_with("al_win_c_") {
        return None;
    }
    Some(canon)
}

fn current_child_process_depth() -> u32 {
    std::env::var(CHILD_PROCESS_DEPTH_ENV)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0)
}

fn format_al_run_guest_args(args: &[String]) -> String {
    let mut out = String::new();
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        if arg.is_empty() {
            out.push_str("''");
            continue;
        }
        let needs_quote = arg
            .chars()
            .any(|c| c.is_whitespace() || c == '"' || c == '\'' || c == '\\');
        if !needs_quote {
            out.push_str(arg);
            continue;
        }
        out.push('\'');
        for ch in arg.chars() {
            if ch == '\'' {
                out.push_str("'\\''");
            } else {
                out.push(ch);
            }
        }
        out.push('\'');
    }
    out
}

fn is_valid_win64_pe32_plus_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut dos = [0u8; 64];
    if f.read_exact(&mut dos).is_err() || &dos[0..2] != b"MZ" {
        return false;
    }
    let e_lfanew = u32::from_le_bytes([dos[0x3c], dos[0x3d], dos[0x3e], dos[0x3f]]) as u64;
    if e_lfanew < 64 || f.seek(SeekFrom::Start(e_lfanew)).is_err() {
        return false;
    }
    let mut hdr = [0u8; 26];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    if &hdr[0..4] != b"PE\0\0" {
        return false;
    }
    let machine = u16::from_le_bytes([hdr[4], hdr[5]]);
    let opt_size = u16::from_le_bytes([hdr[20], hdr[21]]);
    let opt_magic = u16::from_le_bytes([hdr[24], hdr[25]]);
    machine == 0x8664 && opt_size >= 2 && opt_magic == 0x020b
}

fn strip_safe_win32_device_prefix(raw: &str) -> Option<&str> {
    let after = if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest
    } else if let Some(rest) = raw.strip_prefix(r"\??\") {
        rest
    } else if let Some(rest) = raw.strip_prefix("//?/") {
        rest
    } else {
        if raw.starts_with(r"\\") || raw.starts_with("//") {
            return None;
        }
        return Some(raw);
    };
    let bytes = after.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        Some(after)
    } else {
        None
    }
}

fn has_traversal_segment(raw: &str) -> bool {
    raw.split(['\\', '/']).any(|seg| {
        let trimmed = seg.trim_end_matches(' ');
        trimmed == ".." || (trimmed.contains("..") && trimmed.trim_matches('.').is_empty())
    })
}

fn canonical_sandbox_mount_roots(env: &LinuxExecEnv) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for drive in ["T:\\", "D:\\", "C:\\"] {
        if let Ok((root, _)) = env.vfs.resolve_guest_path(drive) {
            let canon = fs::canonicalize(&root).unwrap_or(root);
            // Never treat the host filesystem root `/` as a sandbox workspace root.
            if canon.components().count() >= 2 && !roots.contains(&canon) {
                roots.push(canon);
            }
        }
    }
    roots
}

fn resolve_strict_sandbox_win32_path(env: &LinuxExecEnv, raw: &str) -> Option<(PathBuf, PathBuf)> {
    let trimmed = raw.trim_end_matches('\0').trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_CREATE_PROCESS_STR_LEN
        || trimmed.contains('\0')
        || trimmed.chars().any(char::is_control)
    {
        return None;
    }
    let stripped = strip_safe_win32_device_prefix(trimmed)?;
    if stripped.starts_with('/') || has_traversal_segment(stripped) {
        return None;
    }
    let (mount_root, host_candidate) = env.vfs.resolve_guest_path(stripped).ok()?;
    let mount_canon = fs::canonicalize(&mount_root).unwrap_or(mount_root);
    if mount_canon.components().count() < 2 {
        return None;
    }
    let resolved = if host_candidate.exists() {
        host_candidate
    } else {
        resolve_case_insensitive_linux_path(host_candidate)
    };
    let canon = fs::canonicalize(&resolved).ok()?;
    if !canon.starts_with(&mount_canon) {
        return None;
    }
    Some((mount_canon, canon))
}

fn resolve_strict_sandbox_posix_path(env: &LinuxExecEnv, raw: &str) -> Option<(PathBuf, PathBuf)> {
    let trimmed = raw.trim_end_matches('\0').trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_CREATE_PROCESS_STR_LEN
        || trimmed.contains('\0')
        || trimmed.chars().any(char::is_control)
        || trimmed.starts_with(r"\\")
        || trimmed.starts_with("//")
        || has_traversal_segment(trimmed)
        || !trimmed.starts_with('/')
    {
        return None;
    }
    let mut posix_parts: Vec<&str> = Vec::new();
    push_posix_segments(&mut posix_parts, trimmed).ok()?;
    let posix_norm = format!("/{}", posix_parts.join("/"));
    let candidate = PathBuf::from(posix_norm);
    let resolved = if candidate.exists() {
        candidate
    } else {
        resolve_case_insensitive_linux_path(candidate)
    };
    let canon = fs::canonicalize(&resolved).ok()?;
    for mount_root in canonical_sandbox_mount_roots(env) {
        if canon.starts_with(&mount_root) {
            return Some((mount_root, canon));
        }
    }
    None
}

fn resolve_strict_sandbox_path(env: &LinuxExecEnv, raw: &str) -> Option<(PathBuf, PathBuf)> {
    resolve_strict_sandbox_win32_path(env, raw)
        .or_else(|| resolve_strict_sandbox_posix_path(env, raw))
}

const MAX_CREATE_PROCESS_ARGS: usize = 4096;

/// Splits a Win32 `CreateProcessA/W` command line using standard backslash/quote
/// rules without silently truncating at ConPTY's 1024-argument cap.
/// Returns `Err(ERROR_ACCESS_DENIED)` if input exceeds `MAX_CREATE_PROCESS_STR_LEN`,
/// contains a NUL byte, or exceeds `MAX_CREATE_PROCESS_ARGS`.
fn split_win32_child_args(input: &str) -> Result<Vec<String>, u32> {
    if input.len() > MAX_CREATE_PROCESS_STR_LEN || input.contains('\0') {
        return Err(ERROR_ACCESS_DENIED);
    }
    let mut out = Vec::new();
    let mut chars = input.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        if out.len() >= MAX_CREATE_PROCESS_ARGS {
            return Err(ERROR_ACCESS_DENIED);
        }
        let mut arg = String::new();
        let mut in_quotes = false;
        let mut backslashes = 0usize;
        for ch in chars.by_ref() {
            if ch == '\\' {
                backslashes += 1;
                continue;
            }
            if ch == '"' {
                for _ in 0..(backslashes / 2) {
                    arg.push('\\');
                }
                if backslashes % 2 == 1 {
                    arg.push('"');
                } else {
                    in_quotes = !in_quotes;
                }
                backslashes = 0;
                continue;
            }
            for _ in 0..backslashes {
                arg.push('\\');
            }
            backslashes = 0;
            if !in_quotes && ch.is_whitespace() {
                break;
            }
            arg.push(ch);
        }
        for _ in 0..backslashes {
            arg.push('\\');
        }
        out.push(arg);
    }
    Ok(out)
}

fn resolve_sandboxed_pe64_target(
    env: &LinuxExecEnv,
    app_name: Option<&str>,
    cmd_line: Option<&str>,
) -> Result<(PathBuf, Vec<String>), u32> {
    if let Some(app) = app_name {
        if app.len() > MAX_CREATE_PROCESS_STR_LEN || app.contains('\0') {
            return Err(ERROR_ACCESS_DENIED);
        }
    }
    let parsed_cmd = match cmd_line {
        Some(cmd) => split_win32_child_args(cmd)?,
        None => Vec::new(),
    };
    let (target_token, child_args) = match app_name.map(str::trim).filter(|s| !s.is_empty()) {
        Some(app) => {
            let args = if parsed_cmd.len() > 1 {
                parsed_cmd[1..].to_vec()
            } else {
                Vec::new()
            };
            (app.to_owned(), args)
        }
        None => {
            let Some(first) = parsed_cmd.first() else {
                return Err(ERROR_ACCESS_DENIED);
            };
            (first.clone(), parsed_cmd[1..].to_vec())
        }
    };
    let target_trimmed = target_token.trim();
    if target_trimmed.is_empty() || target_trimmed.chars().any(char::is_control) {
        return Err(ERROR_ACCESS_DENIED);
    }
    let Some(stripped) = strip_safe_win32_device_prefix(target_trimmed) else {
        return Err(ERROR_ACCESS_DENIED);
    };
    if has_traversal_segment(stripped) {
        return Err(ERROR_ACCESS_DENIED);
    }

    let bytes = stripped.as_bytes();
    let has_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    let has_exe_ext = stripped
        .rsplit(['\\', '/'])
        .next()
        .is_some_and(|name| name.to_ascii_lowercase().ends_with(".exe"));

    let mut candidates = Vec::new();
    let push_with_exe = |out: &mut Vec<String>, base: String| {
        out.push(base.clone());
        if !has_exe_ext {
            out.push(format!("{base}.exe"));
        }
    };

    if has_drive {
        push_with_exe(&mut candidates, stripped.to_owned());
    } else if stripped.starts_with('/') {
        push_with_exe(&mut candidates, stripped.replace('\\', "/"));
    } else if stripped.starts_with('\\') {
        let cwd = current_guest_cwd(env);
        if cwd.starts_with('/') {
            push_with_exe(
                &mut candidates,
                format!("/{}", stripped.trim_start_matches('\\').replace('\\', "/")),
            );
        } else {
            let drive = if cwd.len() >= 2 && cwd.as_bytes()[1] == b':' {
                cwd.as_bytes()[0].to_ascii_uppercase() as char
            } else {
                'T'
            };
            push_with_exe(&mut candidates, format!("{drive}:{stripped}"));
            push_with_exe(
                &mut candidates,
                format!("/{}", stripped.trim_start_matches('\\').replace('\\', "/")),
            );
        }
    } else {
        let cwd = current_guest_cwd(env);
        if cwd.starts_with('/') {
            let cwd_trim = cwd.trim_end_matches('/');
            let rel_posix = stripped.replace('\\', "/");
            push_with_exe(&mut candidates, format!("{cwd_trim}/{rel_posix}"));
        } else if cwd.len() >= 2
            && cwd.as_bytes()[0].is_ascii_alphabetic()
            && cwd.as_bytes()[1] == b':'
        {
            let cwd_trim = cwd.trim_end_matches(['\\', '/']);
            push_with_exe(&mut candidates, format!("{cwd_trim}\\{stripped}"));
        }
        if let Some(pos) = env.guest_exe_path.rfind(['\\', '/']) {
            let exe_dir = &env.guest_exe_path[..pos];
            if exe_dir.starts_with('/') {
                let dir_trim = exe_dir.trim_end_matches('/');
                let rel_posix = stripped.replace('\\', "/");
                push_with_exe(&mut candidates, format!("{dir_trim}/{rel_posix}"));
            } else if exe_dir.len() >= 2
                && exe_dir.as_bytes()[0].is_ascii_alphabetic()
                && exe_dir.as_bytes()[1] == b':'
            {
                let dir_trim = exe_dir.trim_end_matches(['\\', '/']);
                push_with_exe(&mut candidates, format!("{dir_trim}\\{stripped}"));
            }
        }
        push_with_exe(&mut candidates, format!("T:\\{stripped}"));
    }

    for cand in candidates {
        let Some((_root, canon)) = resolve_strict_sandbox_path(env, &cand) else {
            continue;
        };
        if canon.is_file() && is_valid_win64_pe32_plus_file(&canon) {
            return Ok((canon, child_args));
        }
    }
    Err(ERROR_ACCESS_DENIED)
}

fn resolve_sandboxed_child_cwd(
    env: &LinuxExecEnv,
    current_dir: Option<&str>,
) -> Result<PathBuf, u32> {
    if let Some(dir) = current_dir.map(str::trim).filter(|s| !s.is_empty()) {
        let Some((_root, canon)) = resolve_strict_sandbox_path(env, dir) else {
            return Err(ERROR_ACCESS_DENIED);
        };
        if !canon.is_dir() {
            return Err(ERROR_DIRECTORY);
        }
        return Ok(canon);
    }
    let cwd = current_guest_cwd(env);
    if let Some((_root, canon)) = resolve_strict_sandbox_path(env, &cwd) {
        if canon.is_dir() {
            return Ok(canon);
        }
    }
    std::env::current_dir().map_err(|_| ERROR_ACCESS_DENIED)
}

enum ChildStdTarget {
    Inherit,
    Null,
    File(File),
    Pipe {
        pipe: Arc<LinuxPipeState>,
        is_server: bool,
        anon_writer_token: Option<u64>,
    },
}

impl ChildStdTarget {
    fn to_stdio(&self) -> std::process::Stdio {
        match self {
            Self::Inherit => std::process::Stdio::inherit(),
            Self::Null => std::process::Stdio::null(),
            Self::File(f) => f
                .try_clone()
                .map(std::process::Stdio::from)
                .unwrap_or_else(|_| std::process::Stdio::null()),
            Self::Pipe { .. } => std::process::Stdio::piped(),
        }
    }
}

fn classify_std_handle(env: &LinuxExecEnv, h: u64, is_input: bool) -> ChildStdTarget {
    if h == 0 || h == u64::MAX {
        return ChildStdTarget::Null;
    }
    if matches!(
        h,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) {
        return ChildStdTarget::Inherit;
    }
    if let Some(file_arc) = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned()
    {
        let guard = file_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        return guard
            .file
            .try_clone()
            .map(ChildStdTarget::File)
            .unwrap_or(ChildStdTarget::Null);
    }
    if let Some(pipe) = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned()
    {
        let is_server = pipe.is_server_handle(h);
        let anon_writer_token = if !is_input && (pipe.is_anon || !is_server) {
            let tok = env.next_handle.fetch_add(1, Ordering::Relaxed);
            pipe.add_writer_handle(tok);
            Some(tok)
        } else {
            None
        };
        return ChildStdTarget::Pipe {
            pipe,
            is_server,
            anon_writer_token,
        };
    }
    ChildStdTarget::Null
}

fn release_unused_pipe_writer_token(env: &LinuxExecEnv, target: &ChildStdTarget) {
    if let ChildStdTarget::Pipe {
        pipe,
        anon_writer_token: Some(tok),
        ..
    } = target
    {
        pipe.remove_writer_handle(*tok);
        drain_pending_pipe_reads(env, pipe);
        pipe.cv.notify_all();
    }
}

unsafe fn startupinfoex_has_pseudoconsole(
    dw_creation_flags: u32,
    lp_startup_info: *mut c_void,
) -> bool {
    if (dw_creation_flags & al_hle::win64_os_ext::conpty_linux::EXTENDED_STARTUPINFO_PRESENT) == 0
        || lp_startup_info.is_null()
    {
        return false;
    }
    let si_base = lp_startup_info.cast::<u8>();
    let cb = unsafe { ptr::read_unaligned(si_base.cast::<u32>()) };
    if cb < STARTUPINFOEX_MIN_BYTES {
        return false;
    }
    let attr_list = unsafe { ptr::read_unaligned(si_base.add(104).cast::<usize>()) };
    if attr_list == 0 {
        return false;
    }
    let base = attr_list as *const u8;
    let magic = unsafe { ptr::read_unaligned(base.cast::<u64>()) };
    if magic != PROC_THREAD_ATTR_MAGIC_AL {
        return false;
    }
    let count = unsafe { ptr::read_unaligned(base.add(12).cast::<u32>()) }
        .min(PROC_THREAD_ATTR_MAX_COUNT_AL);
    for idx in 0..count {
        let off =
            PROC_THREAD_ATTR_HEADER_BYTES_AL + (idx as usize) * PROC_THREAD_ATTR_ENTRY_BYTES_AL;
        let attr = unsafe { ptr::read_unaligned(base.add(off).cast::<usize>()) };
        let cb_size = unsafe { ptr::read_unaligned(base.add(off + 8).cast::<usize>()) };
        let lp_val = unsafe { ptr::read_unaligned(base.add(off + 16).cast::<usize>()) };
        if attr == al_hle::win64_os_ext::conpty_linux::PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE
            && cb_size >= 4
            && lp_val != 0
        {
            return true;
        }
    }
    false
}

unsafe fn write_process_information(
    lp_process_information: *mut c_void,
    h_proc: u64,
    h_thr: u64,
    pid: u32,
) {
    if !lp_process_information.is_null() {
        let out = lp_process_information.cast::<u8>();
        ptr::write_unaligned(out.cast::<usize>(), h_proc as usize);
        ptr::write_unaligned(out.add(8).cast::<usize>(), h_thr as usize);
        ptr::write_unaligned(out.add(16).cast::<u32>(), pid);
        ptr::write_unaligned(out.add(20).cast::<u32>(), pid);
    }
}

unsafe fn zero_process_information(lp_process_information: *mut c_void) {
    if !lp_process_information.is_null() {
        ptr::write_bytes(
            lp_process_information.cast::<u8>(),
            0,
            PROCESS_INFORMATION_BYTES,
        );
    }
}

unsafe fn spawn_sandboxed_win64_child(
    sym_name: &str,
    app_name: Option<&str>,
    cmd_line: Option<&str>,
    current_dir: Option<&str>,
    lp_startup_info: *mut c_void,
    lp_process_information: *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        zero_process_information(lp_process_information);
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let next_depth = match check_child_process_depth(current_child_process_depth()) {
        Ok(d) => d,
        Err(err) => {
            env.recorder
                .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Stubbed);
            env.recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.child_process_depth_denied",
                None,
                format!("{sym_name} rejected: child depth limit {MAX_CHILD_PROCESS_DEPTH} reached"),
                BTreeMap::new(),
            );
            zero_process_information(lp_process_information);
            set_last_error(err);
            return 0;
        }
    };
    let (child_pe, child_args) = match resolve_sandboxed_pe64_target(&env, app_name, cmd_line) {
        Ok(pair) => pair,
        Err(err) => {
            env.recorder
                .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Stubbed);
            env.recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.child_process_denied",
                None,
                format!(
                    "{sym_name} denied non-sandbox or non-PE32+ target app={app_name:?} cmd={cmd_line:?}"
                ),
                BTreeMap::new(),
            );
            zero_process_information(lp_process_information);
            set_last_error(err);
            return 0;
        }
    };
    let child_cwd = match resolve_sandboxed_child_cwd(&env, current_dir) {
        Ok(d) => d,
        Err(err) => {
            env.recorder
                .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Stubbed);
            zero_process_information(lp_process_information);
            set_last_error(err);
            return 0;
        }
    };
    let Ok(self_exe) = std::env::current_exe() else {
        env.recorder
            .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Stubbed);
        zero_process_information(lp_process_information);
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    };

    let (stdin_target, stdout_target, stderr_target) = if !lp_startup_info.is_null() {
        let si = lp_startup_info.cast::<u8>();
        let cb = ptr::read_unaligned(si.cast::<u32>());
        let dw_flags = if cb >= STARTUPINFO_MIN_BYTES {
            ptr::read_unaligned(si.add(0x3C).cast::<u32>())
        } else {
            0
        };
        if (dw_flags & STARTF_USESTDHANDLES) != 0 {
            let h_in = ptr::read_unaligned(si.add(0x50).cast::<u64>());
            let h_out = ptr::read_unaligned(si.add(0x58).cast::<u64>());
            let h_err = ptr::read_unaligned(si.add(0x60).cast::<u64>());
            (
                classify_std_handle(&env, h_in, true),
                classify_std_handle(&env, h_out, false),
                classify_std_handle(&env, h_err, false),
            )
        } else {
            (
                ChildStdTarget::Inherit,
                ChildStdTarget::Inherit,
                ChildStdTarget::Inherit,
            )
        }
    } else {
        (
            ChildStdTarget::Inherit,
            ChildStdTarget::Inherit,
            ChildStdTarget::Inherit,
        )
    };

    let mut cmd = std::process::Command::new(&self_exe);
    cmd.arg("--exec").arg(&child_pe);
    if !env.live_gpu {
        cmd.arg("--no-gpu");
    }
    if !child_args.is_empty() {
        cmd.arg("--guest-args")
            .arg(format_al_run_guest_args(&child_args));
    }
    cmd.current_dir(&child_cwd);
    cmd.env(CHILD_PROCESS_DEPTH_ENV, next_depth.to_string());
    if let Ok((c_root, _)) = env.vfs.resolve_guest_path("C:\\") {
        cmd.env(SHARED_SANDBOX_C_ROOT_ENV, c_root);
    }
    cmd.stdin(stdin_target.to_stdio());
    cmd.stdout(stdout_target.to_stdio());
    cmd.stderr(stderr_target.to_stdio());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            release_unused_pipe_writer_token(&env, &stdout_target);
            release_unused_pipe_writer_token(&env, &stderr_target);
            env.recorder
                .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Stubbed);
            env.recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.child_process_spawn_failed",
                None,
                format!(
                    "{sym_name} failed to spawn al-run for {}: {err}",
                    child_pe.display()
                ),
                BTreeMap::new(),
            );
            zero_process_information(lp_process_information);
            set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
    };

    let stop = Arc::new(AtomicBool::new(false));
    let mut notify_pipe = None;
    let mut threads = Vec::new();

    if let ChildStdTarget::Pipe {
        pipe, is_server, ..
    } = stdin_target
    {
        if let Some(mut child_in) = child.stdin.take() {
            let stop_c = Arc::clone(&stop);
            let pipe_c = Arc::clone(&pipe);
            notify_pipe = Some(Arc::clone(&pipe));
            let read_from_reply = !pipe.is_anon && !is_server;
            if let Ok(th) = std::thread::Builder::new()
                .name("al-child-stdin".to_owned())
                .spawn(move || {
                    let mut tmp = Vec::with_capacity(8192);
                    loop {
                        if stop_c.load(Ordering::Acquire) {
                            break;
                        }
                        let src = if read_from_reply {
                            &pipe_c.reply_buffer
                        } else {
                            &pipe_c.buffer
                        };
                        let mut guard = src
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if guard.is_empty() {
                            let eof = pipe_c.is_anon
                                && pipe_c
                                    .write_handles
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .is_empty();
                            if eof || stop_c.load(Ordering::Acquire) {
                                break;
                            }
                            let _ = pipe_c.cv.wait_timeout(guard, Duration::from_millis(25));
                            continue;
                        }
                        let n = guard.len().min(8192);
                        tmp.clear();
                        tmp.extend(guard.drain(..n));
                        drop(guard);
                        if child_in.write_all(&tmp).is_err() {
                            break;
                        }
                    }
                })
            {
                threads.push(th);
            }
        }
    }

    let spawn_out_pump = |env: &Arc<LinuxExecEnv>,
                          target: ChildStdTarget,
                          reader_opt: Option<Box<dyn Read + Send>>,
                          name: &'static str,
                          threads: &mut Vec<std::thread::JoinHandle<()>>| {
        if let ChildStdTarget::Pipe {
            pipe,
            is_server,
            anon_writer_token,
            ..
        } = target
        {
            if let Some(mut reader) = reader_opt {
                let env_c = Arc::clone(env);
                let pipe_thread = Arc::clone(&pipe);
                let write_to_reply = !pipe.is_anon && is_server;
                if let Ok(th) = std::thread::Builder::new()
                    .name(name.to_owned())
                    .spawn(move || {
                        let mut buf = [0u8; 8192];
                        loop {
                            match reader.read(&mut buf) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    let dst = if write_to_reply {
                                        &pipe_thread.reply_buffer
                                    } else {
                                        &pipe_thread.buffer
                                    };
                                    let mut guard = dst
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    guard.extend(&buf[..n]);
                                    drop(guard);
                                    drain_pending_pipe_reads(&env_c, &pipe_thread);
                                    pipe_thread.cv.notify_all();
                                }
                            }
                        }
                        if let Some(tok) = anon_writer_token {
                            pipe_thread.remove_writer_handle(tok);
                        }
                        drain_pending_pipe_reads(&env_c, &pipe_thread);
                        pipe_thread.cv.notify_all();
                    })
                {
                    threads.push(th);
                } else if let Some(tok) = anon_writer_token {
                    pipe.remove_writer_handle(tok);
                    drain_pending_pipe_reads(env, &pipe);
                    pipe.cv.notify_all();
                }
            } else if let Some(tok) = anon_writer_token {
                pipe.remove_writer_handle(tok);
                drain_pending_pipe_reads(env, &pipe);
                pipe.cv.notify_all();
            }
        }
    };

    let stdout_reader = child
        .stdout
        .take()
        .map(|s| Box::new(s) as Box<dyn Read + Send>);
    let stderr_reader = child
        .stderr
        .take()
        .map(|s| Box::new(s) as Box<dyn Read + Send>);
    spawn_out_pump(
        &env,
        stdout_target,
        stdout_reader,
        "al-child-stdout",
        &mut threads,
    );
    spawn_out_pump(
        &env,
        stderr_target,
        stderr_reader,
        "al-child-stderr",
        &mut threads,
    );

    let io_pump = if threads.is_empty() {
        None
    } else {
        Some(ChildIoPump {
            stop,
            notify_pipe,
            threads,
        })
    };

    let pid = child.id();
    let h_process = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let h_thread = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.conpty_children
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h_process,
            Arc::new(Mutex::new(ConPtyChildState {
                child: Some(child),
                pid,
                exit_code: None,
                io_pump,
            })),
        );
    env.conpty_child_threads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h_thread);
    env.recorder
        .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Handled);
    env.recorder.emit_event(
        SubsystemDomain::Hle,
        "hle.child_process_spawn",
        None,
        format!(
            "{sym_name} spawned sandboxed PE32+ {} (pid={pid}, depth={next_depth})",
            child_pe.display()
        ),
        BTreeMap::new(),
    );
    write_process_information(lp_process_information, h_process, h_thread, pid);
    set_last_error(ERROR_SUCCESS);
    1
}

unsafe extern "win64" fn hle_connect_named_pipe(
    h_named_pipe: *mut c_void,
    lp_overlapped: *mut c_void,
) -> i32 {
    const ERROR_PIPE_CONNECTED: u32 = 535;
    if !lp_overlapped.is_null() {
        if let Some(env) = LinuxExecEnv::get_env() {
            let h = h_named_pipe as usize as u64;
            let pipe_opt = env
                .named_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .cloned();
            if let Some(pipe) = pipe_opt {
                env.recorder.record_hle_call(
                    "KERNEL32.dll",
                    "ConnectNamedPipe",
                    HleCallDisposition::Handled,
                );
                let mut pending = pipe
                    .pending_connects
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let already_connected = pipe.client_connected.load(Ordering::Acquire)
                    || !pipe
                        .buffer
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .is_empty();
                if already_connected {
                    drop(pending);
                    al_hle::win64_os_ext::default_os_ext()
                        .godot_kernel32_final
                        .mark_pipe_connected(h);
                    // SAFETY: `lp_overlapped` is a caller-provided writable Win64 `OVERLAPPED`.
                    unsafe { complete_guest_overlapped(&env, h, lp_overlapped, 0) };
                    set_last_error(ERROR_PIPE_CONNECTED);
                    return 0;
                }
                // SAFETY: `lp_overlapped` is a caller-provided writable Win64 `OVERLAPPED`.
                unsafe {
                    let ov_u64 = lp_overlapped.cast::<u64>();
                    ptr::write_unaligned(ov_u64, u64::from(STATUS_PENDING_NT as u32));
                    ptr::write_unaligned(ov_u64.add(1), 0u64);
                }
                pending.push_back((h, lp_overlapped as usize));
                drop(pending);
                set_last_error(ERROR_IO_PENDING_ERR);
                return 0;
            }
        }
    }
    // SAFETY: forwards directly to the existing `ConnectNamedPipe` HLE handler.
    unsafe {
        al_hle::win64_os_ext::default_os_ext()
            .godot_kernel32_final
            .connect_named_pipe(h_named_pipe, lp_overlapped)
    }
}

unsafe fn read_cstr_bounded(ptr_val: *const u8, max_bytes: usize) -> Option<String> {
    if ptr_val.is_null() || (ptr_val as usize) < 0x10000 {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_bytes {
        let b = unsafe { *ptr_val.add(i) };
        if b == 0 {
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
        bytes.push(b);
    }
    None
}

unsafe fn read_wstr_bounded(ptr_val: *const u16, max_units: usize) -> Option<String> {
    if ptr_val.is_null() || (ptr_val as usize) < 0x10000 {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        let u = unsafe { *ptr_val.add(i) };
        if u == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(u);
    }
    None
}

unsafe extern "win64" fn hle_create_process_a(
    lp_application_name: *const u8,
    lp_command_line: *mut u8,
    _lp_process_attributes: *mut c_void,
    _lp_thread_attributes: *mut c_void,
    _b_inherit_handles: i32,
    _dw_creation_flags: u32,
    _lp_environment: *mut c_void,
    lp_current_directory: *const u8,
    lp_startup_info: *mut c_void,
    lp_process_information: *mut c_void,
) -> i32 {
    let app_name = read_cstr_bounded(lp_application_name, MAX_CREATE_PROCESS_STR_LEN);
    let cmd_line = read_cstr_bounded(lp_command_line.cast_const(), MAX_CREATE_PROCESS_STR_LEN);
    if !lp_command_line.is_null() && (lp_command_line as usize) >= 0x10000 && cmd_line.is_none() {
        zero_process_information(lp_process_information);
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    let current_dir = read_cstr_bounded(lp_current_directory, MAX_CREATE_PROCESS_STR_LEN);
    spawn_sandboxed_win64_child(
        "CreateProcessA",
        app_name.as_deref(),
        cmd_line.as_deref(),
        current_dir.as_deref(),
        lp_startup_info,
        lp_process_information,
    )
}

unsafe extern "win64" fn hle_create_process_w(
    lp_application_name: *const u16,
    lp_command_line: *mut u16,
    lp_process_attributes: *mut c_void,
    lp_thread_attributes: *mut c_void,
    b_inherit_handles: i32,
    dw_creation_flags: u32,
    lp_environment: *mut c_void,
    lp_current_directory: *const u16,
    lp_startup_info: *mut c_void,
    lp_process_information: *mut c_void,
) -> i32 {
    if startupinfoex_has_pseudoconsole(dw_creation_flags, lp_startup_info) {
        let conpty_fn: unsafe extern "win64" fn(
            *const u16,
            *mut u16,
            *mut c_void,
            *mut c_void,
            i32,
            u32,
            *mut c_void,
            *const u16,
            *mut c_void,
            *mut c_void,
        ) -> i32 = std::mem::transmute(
            al_hle::win64_os_ext::bgfx_wgpu_100::hle_create_process_w as *const () as usize,
        );
        return conpty_fn(
            lp_application_name,
            lp_command_line,
            lp_process_attributes,
            lp_thread_attributes,
            b_inherit_handles,
            dw_creation_flags,
            lp_environment,
            lp_current_directory,
            lp_startup_info,
            lp_process_information,
        );
    }
    let app_name = read_wstr_bounded(lp_application_name, MAX_CREATE_PROCESS_STR_LEN);
    let cmd_line = read_wstr_bounded(lp_command_line.cast_const(), MAX_CREATE_PROCESS_STR_LEN);
    if !lp_command_line.is_null() && (lp_command_line as usize) >= 0x10000 && cmd_line.is_none() {
        zero_process_information(lp_process_information);
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    let current_dir = read_wstr_bounded(lp_current_directory, MAX_CREATE_PROCESS_STR_LEN);
    spawn_sandboxed_win64_child(
        "CreateProcessW",
        app_name.as_deref(),
        cmd_line.as_deref(),
        current_dir.as_deref(),
        lp_startup_info,
        lp_process_information,
    )
}

unsafe fn read_object_attributes_root_and_name(
    object_attributes: *const c_void,
) -> (u64, Option<String>) {
    if object_attributes.is_null() {
        return (0, None);
    }
    let base = object_attributes.cast::<u8>();
    let root_dir = unsafe { ptr::read_unaligned(base.add(8).cast::<usize>()) } as u64;
    let obj_name_ptr = unsafe { ptr::read_unaligned(base.add(16).cast::<usize>()) } as *const u8;
    let name = read_unicode_string_opt(obj_name_ptr);
    (root_dir, name)
}

fn is_nt_cng_device_path(nt_path: &str) -> bool {
    let normalized = nt_path.replace('/', "\\").to_ascii_lowercase();
    normalized == r"\device\cng" || normalized == r"\device\ksecdd"
}

fn open_runtime_null_backed_handle(env: &LinuxExecEnv) -> Result<u64, u32> {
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
    Ok(h)
}

fn nt_object_path_to_win32(nt_path: &str) -> String {
    if let Some(rest) = nt_path.strip_prefix(r"\??\") {
        return rest.to_owned();
    }
    if let Some(rest) = nt_path.strip_prefix(r"\DosDevices\") {
        return rest.to_owned();
    }
    if let Some(rest) = nt_path.strip_prefix(r"\Device\NamedPipe\") {
        return format!(r"\\.\pipe\{rest}");
    }
    nt_path.to_owned()
}

unsafe extern "win64" fn hle_nt_open_file(
    file_handle: *mut *mut c_void,
    desired_access: u32,
    object_attributes: *const c_void,
    io_status_block: *mut [u64; 2],
    _share_access: u32,
    _open_options: u32,
) -> i32 {
    const NT_OBJ_NAME_INVALID: i32 = 0xC000_0033u32 as i32;
    const NT_OBJ_NAME_NOT_FOUND: i32 = 0xC000_0034u32 as i32;
    const FILE_OPENED_INFO: u64 = 1;
    const FILE_WRITE_DATA_BIT: u32 = 0x0000_0002;

    if file_handle.is_null() || object_attributes.is_null() || io_status_block.is_null() {
        return STATUS_INVALID_PARAMETER_NT;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return STATUS_UNSUCCESSFUL_NT;
    };
    env.recorder
        .record_hle_call("ntdll.dll", "NtOpenFile", HleCallDisposition::Handled);
    unsafe { ptr::write_unaligned(file_handle, ptr::null_mut()) };

    let (root_dir, name_opt) = unsafe { read_object_attributes_root_and_name(object_attributes) };
    let name_trimmed = name_opt.as_deref().unwrap_or("");

    // Windows NT idiom for opening the client end of an anonymous pipe created via
    // `NtCreateNamedPipeFile(RootDirectory = \Device\NamedPipe\, ObjectName = NULL)`.
    if name_trimmed.is_empty() && root_dir != 0 && root_dir != u64::MAX {
        let pipe_opt = env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&root_dir)
            .cloned();
        if let Some(pipe) = pipe_opt {
            let client_h = env.next_handle.fetch_add(1, Ordering::Relaxed);
            if (pipe.is_anon || !pipe.is_server_handle(client_h))
                && (desired_access & (FILE_WRITE_DATA_BIT | 0x4000_0000 | 0x1000_0000)) != 0
            {
                pipe.add_writer_handle(client_h);
            }
            let connects: Vec<(u64, usize)> = {
                let mut pending = pipe
                    .pending_connects
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                pipe.client_connected.store(true, Ordering::Release);
                pending.drain(..).collect()
            };
            for (srv_h, ov_addr) in connects {
                if ov_addr != 0 {
                    // SAFETY: `ov_addr` was registered by an active overlapped `ConnectNamedPipe`.
                    unsafe { complete_guest_overlapped(&env, srv_h, ov_addr as *mut c_void, 0) };
                }
            }
            env.named_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(client_h, pipe);
            unsafe {
                ptr::write_unaligned(file_handle, client_h as usize as *mut c_void);
                ptr::write_unaligned(
                    io_status_block,
                    [STATUS_SUCCESS as i64 as u64, FILE_OPENED_INFO],
                );
            }
            return STATUS_SUCCESS;
        }
        unsafe {
            ptr::write_unaligned(io_status_block, [NT_OBJ_NAME_INVALID as i64 as u64, 0]);
        }
        return NT_OBJ_NAME_INVALID;
    }

    if name_trimmed.is_empty() {
        unsafe {
            ptr::write_unaligned(io_status_block, [NT_OBJ_NAME_INVALID as i64 as u64, 0]);
        }
        return NT_OBJ_NAME_INVALID;
    }

    if name_trimmed.eq_ignore_ascii_case(r"\Device\Null") || is_nt_cng_device_path(name_trimmed) {
        match open_runtime_null_backed_handle(&env) {
            Ok(h) => {
                unsafe {
                    ptr::write_unaligned(file_handle, h as usize as *mut c_void);
                    ptr::write_unaligned(
                        io_status_block,
                        [STATUS_SUCCESS as i64 as u64, FILE_OPENED_INFO],
                    );
                }
                return STATUS_SUCCESS;
            }
            Err(_) => {
                unsafe {
                    ptr::write_unaligned(io_status_block, [NT_OBJ_NAME_NOT_FOUND as i64 as u64, 0]);
                }
                return NT_OBJ_NAME_NOT_FOUND;
            }
        }
    }

    if name_trimmed.eq_ignore_ascii_case(r"\Device\NamedPipe\")
        || name_trimmed.eq_ignore_ascii_case(r"\Device\NamedPipe")
    {
        let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
        env.named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(h, Arc::new(LinuxPipeState::new_named()));
        unsafe {
            ptr::write_unaligned(file_handle, h as usize as *mut c_void);
            ptr::write_unaligned(
                io_status_block,
                [STATUS_SUCCESS as i64 as u64, FILE_OPENED_INFO],
            );
        }
        return STATUS_SUCCESS;
    }

    let win32_path = nt_object_path_to_win32(name_trimmed);
    match al_hook_open_existing_file(&win32_path, desired_access) {
        Ok(h) => {
            unsafe {
                ptr::write_unaligned(file_handle, h as usize as *mut c_void);
                ptr::write_unaligned(
                    io_status_block,
                    [STATUS_SUCCESS as i64 as u64, FILE_OPENED_INFO],
                );
            }
            STATUS_SUCCESS
        }
        Err(err) => {
            let status = match err {
                ERROR_ACCESS_DENIED => 0xC000_0022u32 as i32,
                ERROR_INVALID_PARAMETER => STATUS_INVALID_PARAMETER_NT,
                _ => NT_OBJ_NAME_NOT_FOUND,
            };
            unsafe {
                ptr::write_unaligned(io_status_block, [status as i64 as u64, 0]);
            }
            status
        }
    }
}

unsafe extern "win64" fn hle_nt_create_named_pipe_file(
    file_handle: *mut *mut c_void,
    desired_access: u32,
    object_attributes: *const c_void,
    io_status_block: *mut [u64; 2],
    _share_access: u32,
    _create_disposition: u32,
    _create_options: u32,
    _named_pipe_type: u32,
    _read_mode: u32,
    _completion_mode: u32,
    _maximum_instances: u32,
    _inbound_quota: u32,
    _outbound_quota: u32,
    _default_timeout: *const i64,
) -> i32 {
    const NT_OBJ_NAME_INVALID: i32 = 0xC000_0033u32 as i32;
    const FILE_CREATED_INFO: u64 = 2;
    const FILE_WRITE_DATA_BIT: u32 = 0x0000_0002;

    if file_handle.is_null() || object_attributes.is_null() || io_status_block.is_null() {
        return STATUS_INVALID_PARAMETER_NT;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return STATUS_UNSUCCESSFUL_NT;
    };
    env.recorder.record_hle_call(
        "ntdll.dll",
        "NtCreateNamedPipeFile",
        HleCallDisposition::Handled,
    );
    unsafe { ptr::write_unaligned(file_handle, ptr::null_mut()) };

    let (root_dir, name_opt) = unsafe { read_object_attributes_root_and_name(object_attributes) };
    let name_trimmed = name_opt.as_deref().unwrap_or("");

    if name_trimmed.is_empty() && root_dir != 0 && root_dir != u64::MAX {
        let server_h = env.next_handle.fetch_add(1, Ordering::Relaxed);
        let write_handles = if (desired_access & FILE_WRITE_DATA_BIT) != 0 {
            BTreeSet::from([server_h])
        } else {
            BTreeSet::new()
        };
        let had_client_writer = AtomicBool::new(!write_handles.is_empty());
        let pipe = Arc::new(LinuxPipeState {
            buffer: Mutex::new(VecDeque::new()),
            reply_buffer: Mutex::new(VecDeque::new()),
            is_anon: true,
            had_client_writer,
            client_connected: AtomicBool::new(false),
            write_handles: Mutex::new(write_handles),
            server_handles: Mutex::new(BTreeSet::new()),
            pending_reads: Mutex::new(VecDeque::new()),
            pending_connects: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        });
        env.named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(server_h, pipe);
        unsafe {
            ptr::write_unaligned(file_handle, server_h as usize as *mut c_void);
            ptr::write_unaligned(
                io_status_block,
                [STATUS_SUCCESS as i64 as u64, FILE_CREATED_INFO],
            );
        }
        return STATUS_SUCCESS;
    }

    if name_trimmed.is_empty() {
        unsafe {
            ptr::write_unaligned(io_status_block, [NT_OBJ_NAME_INVALID as i64 as u64, 0]);
        }
        return NT_OBJ_NAME_INVALID;
    }

    let pipe_name = nt_object_path_to_win32(name_trimmed);
    let Some(h) = al_hook_create_named_pipe(&pipe_name) else {
        unsafe {
            ptr::write_unaligned(io_status_block, [STATUS_UNSUCCESSFUL_NT as i64 as u64, 0]);
        }
        return STATUS_UNSUCCESSFUL_NT;
    };
    unsafe {
        ptr::write_unaligned(file_handle, h as usize as *mut c_void);
        ptr::write_unaligned(
            io_status_block,
            [STATUS_SUCCESS as i64 as u64, FILE_CREATED_INFO],
        );
    }
    STATUS_SUCCESS
}

fn fill_child_process_basic_info(
    buf: &mut [u8],
    exit_status: u32,
    child_pid: u32,
    parent_pid: u32,
) -> bool {
    const PROCESS_BASIC_INFO_BYTES: usize = 48;
    if buf.len() < PROCESS_BASIC_INFO_BYTES {
        return false;
    }
    buf[..PROCESS_BASIC_INFO_BYTES].fill(0);
    buf[0..4].copy_from_slice(&(exit_status as i32).to_le_bytes());
    buf[32..40].copy_from_slice(&u64::from(child_pid).to_le_bytes());
    buf[40..48].copy_from_slice(&u64::from(parent_pid).to_le_bytes());
    true
}

unsafe extern "win64" fn hle_nt_query_information_process(
    process_handle: *mut c_void,
    process_information_class: u32,
    process_information: *mut u8,
    process_information_length: u32,
    return_length: *mut u32,
) -> i32 {
    const PROCESS_BASIC_INFORMATION: u32 = 0;
    const PROCESS_BASIC_INFO_BYTES: usize = 48;
    const STATUS_INFO_LENGTH_MISMATCH_NT: i32 = 0xC000_0004u32 as i32;
    if process_information_class == PROCESS_BASIC_INFORMATION {
        if let Some(env) = LinuxExecEnv::get_env() {
            let h = process_handle as usize as u64;
            let entry = env
                .conpty_children
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .cloned();
            if let Some(child_arc) = entry {
                env.recorder.record_hle_call(
                    "ntdll.dll",
                    "NtQueryInformationProcess",
                    HleCallDisposition::Handled,
                );
                if !return_length.is_null() {
                    // SAFETY: caller supplied a writable return-length pointer.
                    unsafe { ptr::write_unaligned(return_length, PROCESS_BASIC_INFO_BYTES as u32) };
                }
                if process_information.is_null()
                    || (process_information as usize) < 0x10000
                    || (process_information_length as usize) < PROCESS_BASIC_INFO_BYTES
                {
                    return STATUS_INFO_LENGTH_MISMATCH_NT;
                }
                let (exit_code, child_pid) = {
                    let mut st = child_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    (st.poll_exit_code(), st.pid)
                };
                let mut info = [0u8; PROCESS_BASIC_INFO_BYTES];
                let _ = fill_child_process_basic_info(
                    &mut info,
                    exit_code,
                    child_pid,
                    std::process::id(),
                );
                // SAFETY: validated non-null buffer with at least 48 bytes.
                unsafe {
                    ptr::copy_nonoverlapping(
                        info.as_ptr(),
                        process_information,
                        PROCESS_BASIC_INFO_BYTES,
                    );
                }
                return STATUS_SUCCESS;
            }
        }
    }
    let fallback: unsafe extern "win64" fn(*mut c_void, u32, *mut u8, u32, *mut u32) -> i32 = unsafe {
        std::mem::transmute(
            al_hle::win64_os_ext::cli_batch3_ext::hle_nt_query_information_process as *const ()
                as usize,
        )
    };
    unsafe {
        fallback(
            process_handle,
            process_information_class,
            process_information,
            process_information_length,
            return_length,
        )
    }
}

fn bw_hook_get_exit_code_process(h_process: usize) -> Option<u32> {
    let env = LinuxExecEnv::get_env()?;
    let h = h_process as u64;
    let entry = env
        .conpty_children
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned()?;
    let code = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .poll_exit_code();
    Some(code)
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
        spawn_conpty_process: Some(bw_hook_spawn_conpty_process),
        get_exit_code_process: Some(bw_hook_get_exit_code_process),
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
        .read_buf_for(handle)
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
        if !THREAD_DETACH_RAN.with(|c| c.replace(true)) {
            env.run_all_tls_thread_detach();
        }
        drop(env);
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
    let norm = strip_win32_device_prefix(raw_path.trim());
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
    let host_path = if is_nul_device_name(norm) {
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
        if !THREAD_DETACH_RAN.with(|c| c.replace(true)) {
            env.run_all_tls_thread_detach();
        }
        drop(env);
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
        al_hle::win64_os_ext::sdl3_raylib_wgpu::set_parent_hook(None);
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
        Arc::clone(
            by_name
                .entry(key)
                .or_insert_with(|| Arc::new(LinuxPipeState::new_named())),
        )
    };
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    pipe.server_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
    env.named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, pipe);
    Some(h)
}

fn al_hook_start_conpty_bridge(
    hpcon: usize,
    h_input: usize,
    h_output: usize,
    pty: Arc<al_hle::win64_os_ext::conpty_linux::LinuxPty>,
) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    let (in_pipe, out_pipe) = {
        let pipes = env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            pipes.get(&(h_input as u64)).cloned(),
            pipes.get(&(h_output as u64)).cloned(),
        )
    };
    let out_writer_token = env.next_handle.fetch_add(1, Ordering::Relaxed);
    if let Some(ref out_p) = out_pipe {
        out_p
            .write_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(out_writer_token);
    }
    let stop = Arc::new(AtomicBool::new(false));
    let mut threads = Vec::new();
    if let Some(ref in_p) = in_pipe {
        let in_p_c = Arc::clone(in_p);
        let pty_c = Arc::clone(&pty);
        let stop_c = Arc::clone(&stop);
        if let Ok(th) = std::thread::Builder::new()
            .name("al-conpty-in".to_owned())
            .spawn(move || {
                let mut scratch = Vec::new();
                while !stop_c.load(Ordering::Acquire) {
                    {
                        let mut guard = in_p_c
                            .buffer
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if guard.is_empty() {
                            let writers_empty = in_p_c.is_anon
                                && in_p_c
                                    .write_handles
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .is_empty();
                            if writers_empty {
                                break;
                            }
                            let (next, _) = in_p_c
                                .cv
                                .wait_timeout(guard, Duration::from_millis(50))
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard = next;
                        }
                        if !guard.is_empty() {
                            scratch.extend(guard.drain(..));
                        }
                    }
                    if !scratch.is_empty() {
                        let mut offset = 0usize;
                        while offset < scratch.len() && !stop_c.load(Ordering::Acquire) {
                            match pty_c.write_master(&scratch[offset..]) {
                                Ok(0) | Err(_) => {
                                    stop_c.store(true, Ordering::Release);
                                    break;
                                }
                                Ok(n) => offset += n,
                            }
                        }
                        scratch.clear();
                    }
                }
            })
        {
            threads.push(th);
        }
    }
    if let Some(ref out_p) = out_pipe {
        let out_p_c = Arc::clone(out_p);
        let pty_c = Arc::clone(&pty);
        let stop_c = Arc::clone(&stop);
        let env_weak = Arc::downgrade(&env);
        if let Ok(th) = std::thread::Builder::new()
            .name("al-conpty-out".to_owned())
            .spawn(move || {
                let mut buf = [0u8; 4096];
                while !stop_c.load(Ordering::Acquire) {
                    match pty_c.poll_readable(50) {
                        Ok(false) => continue,
                        Ok(true) => match pty_c.read_master(&mut buf) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                let mut guard = out_p_c
                                    .buffer
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                guard.extend(&buf[..n]);
                                drop(guard);
                                if let Some(env_up) = env_weak.upgrade() {
                                    drain_pending_pipe_reads(&env_up, &out_p_c);
                                }
                                out_p_c.cv.notify_all();
                            }
                        },
                        Err(_) => break,
                    }
                }
                out_p_c
                    .write_handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&out_writer_token);
                if let Some(env_up) = env_weak.upgrade() {
                    drain_pending_pipe_reads(&env_up, &out_p_c);
                }
                out_p_c.cv.notify_all();
            })
        {
            threads.push(th);
        }
    }
    env.conpty_bridges
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            hpcon,
            ConPtyBridgeState {
                stop,
                in_pipe,
                out_pipe,
                out_writer_token,
                pty,
                threads,
            },
        );
}

fn al_hook_stop_conpty_bridge(hpcon: usize) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    let removed = env
        .conpty_bridges
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&hpcon);
    if let Some(mut bridge) = removed {
        bridge.shutdown();
    }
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
        start_conpty_bridge: Some(al_hook_start_conpty_bridge),
        stop_conpty_bridge: Some(al_hook_stop_conpty_bridge),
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
    if crt_stream_std_fd(&env, stream) == Some(0) {
        let mut st = env
            .crt_stdin
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.eof = false;
        st.err = false;
        return;
    }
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

fn cli_hook_exit_if_process_exiting() {
    let exited_code = LinuxExecEnv::get_env().and_then(|env| process_exit_code_if_exited(&env));
    if let Some(code) = exited_code {
        // SAFETY: Invoked from `hle_ws2_wsa_poll` only after dropping all Rust locks and buffers.
        unsafe { exit_current_guest_thread(code) }
    }
}

static LINUX_CLI_BATCH_EXT_HOOKS: al_hle::win64_os_ext::cli_batch_ext::CliBatchRuntimeHooks =
    al_hle::win64_os_ext::cli_batch_ext::CliBatchRuntimeHooks {
        alloc_local: cli_hook_local_alloc,
        exit_if_process_exiting: Some(cli_hook_exit_if_process_exiting),
    };

fn uv_hook_open_file_handle(raw: &str, desired_access: u32, win32_disp: u32) -> Result<usize, u32> {
    let env = LinuxExecEnv::get_env().ok_or(ERROR_ACCESS_DENIED)?;
    if is_nt_cng_device_path(raw) {
        return open_runtime_null_backed_handle(&env).map(|h| h as usize);
    }
    let h = create_file_common(&env, raw, desired_access, win32_disp, "NtCreateFile");
    if h == INVALID_HANDLE_VAL {
        return Err(unsafe { hle_get_last_error() });
    }
    Ok(h as usize)
}

fn uv_hook_open_afd_handle() -> Result<usize, u32> {
    let env = LinuxExecEnv::get_env().ok_or(ERROR_ACCESS_DENIED)?;
    open_runtime_null_backed_handle(&env).map(|h| h as usize)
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

fn uv_hook_file_lock_key(h: usize) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let h_u64 = h as u64;
    let file = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h_u64)
        .cloned()?;
    let guard = file
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Some(guard.host_path.to_string_lossy().into_owned())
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

fn uv_hook_post_iocp_completion(sock: usize, overlapped: *mut c_void, nt_status: u64, bytes: u32) {
    if let Some(env) = LinuxExecEnv::get_env() {
        // SAFETY: `overlapped` points to a guest `OVERLAPPED` structure registered by Winsock.
        unsafe {
            complete_guest_overlapped_status(&env, sock as u64, overlapped, nt_status, bytes);
        }
    }
}

static LINUX_UV_EXT_HOOKS: al_hle::win64_os_ext::uv_ext::UvExtRuntimeHooks =
    al_hle::win64_os_ext::uv_ext::UvExtRuntimeHooks {
        resolve_host_path: crt_hook_resolve_host_path,
        open_file_handle: uv_hook_open_file_handle,
        open_afd_handle: uv_hook_open_afd_handle,
        is_known_file_handle: uv_hook_is_known_file_handle,
        file_lock_key: uv_hook_file_lock_key,
        cancel_io_ex: uv_hook_cancel_io_ex,
        send_message_w: uv_hook_send_message_w,
        set_last_error,
        post_iocp_completion: uv_hook_post_iocp_completion,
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

fn cli6_hook_wait_named_pipe(pipe_name: &str) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    let key = canonicalize_pipe_name(pipe_name)
        .unwrap_or_else(|| pipe_name.replace('/', "\\").to_ascii_lowercase());
    let found = env
        .named_pipe_names
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&key);
    found
}

fn cli6_hook_is_named_pipe_handle(handle: u64) -> bool {
    if matches!(
        handle,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) {
        return true;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    let found = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&handle);
    found
}

fn cli6_hook_map_view_of_file_ex(
    mapping: *mut c_void,
    desired_access: u32,
    offset_high: u32,
    offset_low: u32,
    bytes_to_map: usize,
    base_addr: *mut c_void,
) -> *mut c_void {
    let offset = (u64::from(offset_high) << 32) | u64::from(offset_low);
    let prot = if (desired_access & 0x0002) != 0 {
        PAGE_READWRITE
    } else if (desired_access & 0x0020) != 0 {
        0x20
    } else {
        0x02
    };
    unsafe {
        hle_map_view_of_file3(
            mapping,
            INVALID_HANDLE_VAL,
            base_addr,
            offset,
            bytes_to_map,
            0,
            prot,
            ptr::null_mut(),
            0,
        )
    }
}

fn cli6_hook_lookup_function_table_entry(addr_base: u64) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let mem = LinuxExecMem::new();
    let mut image_base = 0u64;
    env.seh_dispatch
        .rtl_lookup_function_entry(&mem, addr_base, (&raw mut image_base) as u64)
        .cast_mut()
        .cast::<c_void>()
}

fn cli6_hook_get_module_base_name(module_handle: u64) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let full = module_file_name_str(&env, module_handle as usize as *mut c_void)?;
    let base = full.rsplit(['\\', '/']).next().unwrap_or(&full);
    Some(base.to_owned())
}

static LINUX_CLI_BATCH6_HOOKS: al_hle::win64_os_ext::cli_batch6_ext::CliBatch6RuntimeHooks =
    al_hle::win64_os_ext::cli_batch6_ext::CliBatch6RuntimeHooks {
        wait_named_pipe: cli6_hook_wait_named_pipe,
        is_named_pipe_handle: cli6_hook_is_named_pipe_handle,
        map_view_of_file_ex: cli6_hook_map_view_of_file_ex,
        lookup_function_table_entry: cli6_hook_lookup_function_table_entry,
        get_module_base_name: cli6_hook_get_module_base_name,
    };

struct LinuxCliBatch6HooksGuard;
impl Drop for LinuxCliBatch6HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::cli_batch6_ext::set_runtime_hooks(None);
    }
}

fn cli7_hook_virtual_alloc(
    addr: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    unsafe { hle_virtual_alloc(addr, size, alloc_type, protect) }
}

fn cli7_hook_virtual_free(addr: *mut c_void, size: usize, free_type: u32) -> i32 {
    unsafe { hle_virtual_free(addr, size, free_type) }
}

fn cli7_hook_create_file_mapping_w(
    file: *mut c_void,
    sec_attrs: *mut c_void,
    protect: u32,
    max_high: u32,
    max_low: u32,
    name: *const u16,
) -> *mut c_void {
    unsafe { hle_create_file_mapping_w(file, sec_attrs, protect, max_high, max_low, name) }
}

fn cli7_hook_open_file_mapping_w(
    _desired_access: u32,
    _inherit_handle: i32,
    name: *const u16,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let Some(target) = (unsafe { read_wstr(name) }).filter(|s| !s.is_empty()) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let found = {
        let map = env
            .file_mappings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.values()
            .find(|m| {
                m.name
                    .as_deref()
                    .is_some_and(|n| n.eq_ignore_ascii_case(&target))
            })
            .map(|m| LinuxFileMapping {
                max_size: m.max_size,
                protect: m.protect,
                backing_file: m.backing_file.clone(),
                shared_anon_file: m.shared_anon_file.clone(),
                name: m.name.clone(),
            })
    };
    let Some(cloned) = found else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return ptr::null_mut();
    };
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.file_mappings
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, cloned);
    set_last_error(0);
    h as usize as *mut c_void
}

fn cli7_hook_unmap_view_of_file(base_addr: *const c_void) -> i32 {
    unsafe { hle_unmap_view_of_file(base_addr) }
}

fn cli7_hook_close_handle(handle: *mut c_void) -> i32 {
    unsafe { hle_close_handle(handle) }
}

fn cli7_hook_sleep_ms(ms: u32) {
    unsafe { hle_sleep(ms) };
}

fn cli7_hook_wait_for_single_object(handle: *mut c_void, timeout_ms: u32) -> u32 {
    unsafe { hle_wait_for_single_object(handle, timeout_ms) }
}

fn cli7_hook_load_library_w(name: *const u16) -> *mut c_void {
    unsafe { hle_load_library_w(name) }
}

fn cli7_hook_free_library(h_module: *mut c_void) -> i32 {
    unsafe { hle_free_library(h_module) }
}

fn cli7_hook_get_proc_address(h_module: *mut c_void, proc_name: *const u8) -> *const c_void {
    unsafe { hle_get_proc_address(h_module, proc_name) }
}

fn cli7_hook_create_thread(
    attrs: *mut c_void,
    stack_size: usize,
    start_addr: *const c_void,
    param: *mut c_void,
    creation_flags: u32,
    out_tid: *mut u32,
) -> *mut c_void {
    unsafe {
        hle_create_thread(
            attrs,
            stack_size,
            start_addr,
            param,
            creation_flags,
            out_tid,
        )
    }
}

fn cli7_hook_resume_thread(h_thread: *mut c_void) -> u32 {
    unsafe { hle_resume_thread(h_thread) }
}

fn cli7_hook_terminate_process(h_process: *mut c_void, exit_code: u32) -> i32 {
    unsafe { hle_terminate_process(h_process, exit_code) }
}

fn cli7_hook_exit_process(exit_code: u32) -> ! {
    unsafe { hle_exit_process(exit_code) }
}

fn cli7_hook_query_performance_counter(out: *mut i64) -> i32 {
    unsafe { hle_query_performance_counter(out) }
}

fn cli7_hook_query_performance_frequency(out: *mut i64) -> i32 {
    unsafe { hle_query_performance_frequency(out) }
}

fn cli7_hook_get_current_directory_w(len: u32, buf: *mut u16) -> u32 {
    unsafe { hle_get_current_directory_w(len, buf) }
}

fn cli7_hook_set_current_directory_w(path: *const u16) -> i32 {
    unsafe { hle_set_current_directory_w(path) }
}

fn cli7_hook_get_full_path_name_w(
    file_name: *const u16,
    buf_len: u32,
    buf: *mut u16,
    file_part: *mut *mut u16,
) -> u32 {
    unsafe { hle_get_full_path_name_w(file_name, buf_len, buf, file_part) }
}

fn cli7_hook_flush_file_buffers(h_file: *mut c_void) -> i32 {
    unsafe { hle_flush_file_buffers(h_file) }
}

fn cli7_hook_get_file_attributes_ex_w(name: *const u16, info_level: u32, info: *mut u8) -> i32 {
    unsafe { hle_get_file_attributes_ex_w(name, info_level, info) }
}

#[allow(clippy::too_many_arguments)]
fn cli7_hook_nt_query_directory_file(
    h_file: *mut c_void,
    event: *mut c_void,
    apc_routine: *mut c_void,
    apc_context: *mut c_void,
    io_status_block: *mut [u64; 2],
    file_information: *mut u8,
    length: u32,
    file_info_class: u32,
    return_single_entry: u8,
    file_name: *const u8,
    restart_scan: u8,
) -> i32 {
    unsafe {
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
}

fn cli7_hook_expand_environment_strings_w(src: *const u16, dst: *mut u16, size: u32) -> u32 {
    unsafe { hle_expand_environment_strings_w(src, dst, size) }
}

fn cli7_hook_create_empty_temp_file_w(path: *const u16) -> bool {
    let h = unsafe {
        hle_create_file_w(
            path,
            0x4000_0000, // GENERIC_WRITE
            0,
            ptr::null_mut(),
            4, // OPEN_ALWAYS
            0x80,
            ptr::null_mut(),
        )
    };
    if h == INVALID_HANDLE_VAL || h.is_null() {
        return false;
    }
    let _ = unsafe { hle_close_handle(h) };
    true
}

fn cli7_hook_current_pid() -> u32 {
    unsafe { hle_get_current_process_id() }
}

fn cli7_hook_current_tid() -> u32 {
    GuestTeb::current_thread_id()
}

static LINUX_CLI_BATCH7_HOOKS: al_hle::win64_os_ext::cli_batch7_ext::CliBatch7RuntimeHooks =
    al_hle::win64_os_ext::cli_batch7_ext::CliBatch7RuntimeHooks {
        virtual_alloc: cli7_hook_virtual_alloc,
        virtual_free: cli7_hook_virtual_free,
        create_file_mapping_w: cli7_hook_create_file_mapping_w,
        open_file_mapping_w: cli7_hook_open_file_mapping_w,
        map_view_of_file_ex: cli6_hook_map_view_of_file_ex,
        unmap_view_of_file: cli7_hook_unmap_view_of_file,
        close_handle: cli7_hook_close_handle,
        sleep_ms: cli7_hook_sleep_ms,
        wait_for_single_object: cli7_hook_wait_for_single_object,
        load_library_w: cli7_hook_load_library_w,
        free_library: cli7_hook_free_library,
        get_proc_address: cli7_hook_get_proc_address,
        create_thread: cli7_hook_create_thread,
        resume_thread: cli7_hook_resume_thread,
        terminate_process: cli7_hook_terminate_process,
        exit_process: cli7_hook_exit_process,
        query_performance_counter: cli7_hook_query_performance_counter,
        query_performance_frequency: cli7_hook_query_performance_frequency,
        get_current_directory_w: cli7_hook_get_current_directory_w,
        set_current_directory_w: cli7_hook_set_current_directory_w,
        get_full_path_name_w: cli7_hook_get_full_path_name_w,
        flush_file_buffers: cli7_hook_flush_file_buffers,
        get_file_attributes_ex_w: cli7_hook_get_file_attributes_ex_w,
        nt_query_directory_file: cli7_hook_nt_query_directory_file,
        expand_environment_strings_w: cli7_hook_expand_environment_strings_w,
        create_empty_temp_file_w: cli7_hook_create_empty_temp_file_w,
        current_pid: cli7_hook_current_pid,
        current_tid: cli7_hook_current_tid,
    };

struct LinuxCliBatch7HooksGuard;
impl Drop for LinuxCliBatch7HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::cli_batch7_ext::set_runtime_hooks(None);
    }
}

fn cli8_hook_current_thread_stack_limits() -> (usize, usize) {
    if let Some(teb) = unsafe { active_guest_teb_words() } {
        // SAFETY: `teb` points to the current thread's `GuestTeb` NT_TIB words.
        let high = unsafe { *teb.add(1) } as usize;
        let low = unsafe { *teb.add(2) } as usize;
        if high > low {
            return (low, high);
        }
    }
    let anchor = 0usize;
    let sp = (&raw const anchor as usize) & !0xFFF;
    (sp.saturating_sub(1024 * 1024), sp.saturating_add(64 * 1024))
}

fn cli8_hook_open_event_w(_access: u32, _inherit: i32, name: &str) -> Option<*mut c_void> {
    let env = LinuxExecEnv::get_env()?;
    let res = env
        .named_events
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(name)
        .copied()
        .map(|h| h as usize as *mut c_void);
    res
}

fn cli8_hook_is_named_pipe_handle(handle: usize) -> bool {
    cli6_hook_is_named_pipe_handle(handle as u64)
}

fn cli8_hook_create_directory_w(dir: &str) -> Result<(), u32> {
    let env = LinuxExecEnv::get_env().ok_or(ERROR_ACCESS_DENIED)?;
    let host = resolve_linux_path(&env, dir);
    fs::create_dir(&host).map_err(|_| ERROR_ACCESS_DENIED)
}

fn cli8_hook_wait_on_address(
    addr: *const c_void,
    cmp_addr: *const c_void,
    size: usize,
    timeout_ms: u32,
) -> bool {
    unsafe { hle_wait_on_address(addr, cmp_addr, size, timeout_ms) != 0 }
}

fn cli8_hook_wake_address_single(addr: *const c_void) {
    unsafe { hle_wake_by_address_single(addr) }
}

fn cli8_hook_wake_address_all(addr: *const c_void) {
    unsafe { hle_wake_by_address_all(addr) }
}

fn cli8_hook_local_alloc(flags: u32, bytes: usize) -> *mut c_void {
    unsafe { hle_local_alloc(flags, bytes) }
}

fn cli8_hook_local_free(ptr_val: *mut c_void) -> *mut c_void {
    unsafe { hle_local_free(ptr_val) }
}

fn cli8_hook_global_lock(ptr_val: *mut c_void) -> *mut c_void {
    unsafe { hle_global_lock(ptr_val) }
}

fn cli8_hook_global_size(ptr_val: *mut c_void) -> usize {
    let sz = unsafe { hle_heap_size(ptr::null_mut(), 0, ptr_val) };
    if sz == usize::MAX {
        0
    } else {
        sz
    }
}

fn cli8_hook_crt_open_wide(raw_path: &str, oflag: i32, _pmode: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    let acc = oflag & 0x0003;
    let create = (oflag & 0x0100) != 0;
    let trunc = (oflag & 0x0200) != 0;
    let append = (oflag & 0x0008) != 0;
    let excl = (oflag & 0x0400) != 0;
    let mode = match (acc, create, trunc, append, excl) {
        (0, false, false, false, _) => "r",
        (2, false, false, false, _) => "r+",
        (_, _, true, false, true) => "wx+",
        (_, _, true, false, false) => "w+",
        (_, _, _, true, true) => "ax+",
        (_, _, _, true, false) => "a+",
        (1, true, false, false, true) => "wx",
        (1, true, false, false, false) => "w",
        (2, true, false, false, true) => "wx+",
        (2, true, false, false, false) => "w+",
        _ => "r",
    };
    match open_crt_fd_by_path(&env, raw_path, mode) {
        Ok(fd) => {
            set_crt_errno(&env, 0);
            fd
        }
        Err(err) => {
            set_crt_errno(&env, err);
            -1
        }
    }
}

fn cli8_hook_crt_lseek(fd: i32, offset: i32, origin: i32) -> i32 {
    unsafe { hle_crt_lseeki64(fd, i64::from(offset), origin) as i32 }
}

fn cli8_hook_crt_commit(fd: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if matches!(fd, 0..=2) {
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        return 0;
    }
    let file_opt = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file));
    let Some(file_arc) = file_opt else {
        set_crt_errno(&env, 9);
        return -1;
    };
    let mut g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = g.file.flush();
    0
}

fn cli8_hook_crt_dup(fd: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    let entry_opt = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| (Arc::clone(&e.file), e.win_handle));
    let Some((file_arc, win_handle)) = entry_opt else {
        set_crt_errno(&env, 9);
        return -1;
    };
    let new_fd = env.next_crt_fd.fetch_add(1, Ordering::Relaxed);
    env.crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            new_fd,
            CrtFdEntry {
                file: file_arc,
                win_handle,
            },
        );
    new_fd
}

fn cli8_hook_crt_dup2(fd1: i32, fd2: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if fd2 < 0 {
        set_crt_errno(&env, 9);
        return -1;
    }
    let entry_opt = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd1)
        .map(|e| (Arc::clone(&e.file), e.win_handle));
    let Some((file_arc, win_handle)) = entry_opt else {
        set_crt_errno(&env, 9);
        return -1;
    };
    if fd1 != fd2 {
        env.crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                fd2,
                CrtFdEntry {
                    file: file_arc,
                    win_handle,
                },
            );
    }
    0
}

fn cli8_hook_crt_fd_exists(fd: i32) -> bool {
    LinuxExecEnv::get_env().is_some_and(|env| {
        env.crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&fd)
    })
}

fn cli8_hook_crt_wgetenv(name: &str) -> Option<*const u16> {
    let env = LinuxExecEnv::get_env()?;
    let val = resolve_guest_env_var(&env, name, true)?;
    let mut cache = env
        .wgetenv_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = cache.entry(name.to_ascii_uppercase()).or_insert_with(|| {
        let mut units: Vec<u16> = val.encode_utf16().collect();
        units.push(0);
        Pin::new(units.into_boxed_slice())
    });
    Some(entry.as_ptr())
}

fn cli8_hook_crt_wputenv(name: &str, value: Option<&str>) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    env.sys_services
        .set_sandbox_env_var(name, value.unwrap_or_default().to_owned());
    env.getenv_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(name);
    env.wgetenv_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&name.to_ascii_uppercase());
    0
}

fn cli8_hook_crt_set_errno(err: i32) {
    if let Some(env) = LinuxExecEnv::get_env() {
        set_crt_errno(&env, err);
    }
}

static LINUX_CLI_BATCH8_HOOKS: al_hle::win64_os_ext::cli_batch8_ext::CliBatch8RuntimeHooks =
    al_hle::win64_os_ext::cli_batch8_ext::CliBatch8RuntimeHooks {
        current_thread_stack_limits: cli8_hook_current_thread_stack_limits,
        open_event_w: cli8_hook_open_event_w,
        create_directory_w: cli8_hook_create_directory_w,
        is_named_pipe_handle: cli8_hook_is_named_pipe_handle,
        wait_on_address: cli8_hook_wait_on_address,
        wake_address_single: cli8_hook_wake_address_single,
        wake_address_all: cli8_hook_wake_address_all,
        local_alloc: cli8_hook_local_alloc,
        local_free: cli8_hook_local_free,
        global_lock: cli8_hook_global_lock,
        global_size: cli8_hook_global_size,
        crt_open_wide: cli8_hook_crt_open_wide,
        crt_lseek: cli8_hook_crt_lseek,
        crt_commit: cli8_hook_crt_commit,
        crt_dup: cli8_hook_crt_dup,
        crt_dup2: cli8_hook_crt_dup2,
        crt_fd_exists: cli8_hook_crt_fd_exists,
        crt_wgetenv: cli8_hook_crt_wgetenv,
        crt_wputenv: cli8_hook_crt_wputenv,
        crt_set_errno: cli8_hook_crt_set_errno,
    };

struct LinuxCliBatch8HooksGuard;
impl Drop for LinuxCliBatch8HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::cli_batch8_ext::set_runtime_hooks(None);
    }
}

/// Guard owning the guest `KUSER_SHARED_DATA` page at `0x7FFE0000`.
///
/// Uses a `memfd_create` + dual `MAP_SHARED` mapping when available so the guest
/// view at `0x7FFE0000` remains strictly read-only (`PROT_READ`) while a
/// lightweight host thread refreshes `InterruptTime`, `SystemTime`, and
/// `TickCount` every millisecond using Windows NT's seqlock store order.
struct KuserSharedDataGuard {
    _static_fallback: Option<LinuxVmMapping>,
    dual_view: Option<KuserDualView>,
    stop: Option<Arc<(Mutex<bool>, Condvar)>>,
    updater: Option<std::thread::JoinHandle<()>>,
}

struct KuserDualView {
    ro_addr: usize,
    rw_addr: usize,
    size: usize,
}

impl Drop for KuserSharedDataGuard {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let (lock, cvar) = &*stop;
            *lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.updater.take() {
            let _ = handle.join();
        }
        if let Some(view) = self.dual_view.take() {
            extern "C" {
                fn munmap(addr: *mut c_void, len: usize) -> i32;
            }
            // SAFETY: Both addresses were returned by `mmap` with length `view.size`
            // and the updater thread has already been joined above.
            unsafe {
                let _ = munmap(view.rw_addr as *mut c_void, view.size);
                let _ = munmap(view.ro_addr as *mut c_void, view.size);
            }
        }
    }
}

/// Computes current Windows FILETIME (100ns ticks since 1601-01-01 UTC).
fn current_filetime_100ns() -> u64 {
    let unix_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    ((unix_ns / 100) as u64).saturating_add(116_444_736_000_000_000)
}

/// Writes a Windows `KSYSTEM_TIME` triple using the NT lock-free seqlock order
/// (`High2Time` -> `LowPart` -> `High1Time`) so readers checking
/// `High1Time == High2Time` never observe a torn 64-bit timestamp.
///
/// # Safety
/// `base` must point to a writable, page-aligned `PAGE_SIZE` mapping and
/// `offset` must be 4-byte aligned with at least 12 bytes remaining.
unsafe fn write_ksystem_time_seqlock(base: *mut u8, offset: usize, val: u64) {
    let low = val as u32;
    let high = (val >> 32) as i32;
    (*AtomicI32::from_ptr(base.add(offset + 8).cast::<i32>())).store(high, Ordering::Release);
    (*AtomicU32::from_ptr(base.add(offset).cast::<u32>())).store(low, Ordering::Release);
    (*AtomicI32::from_ptr(base.add(offset + 4).cast::<i32>())).store(high, Ordering::Release);
}

/// Populates static fields of `KUSER_SHARED_DATA` once on creation.
///
/// # Safety
/// `base` must point to a writable, zero-initialized, page-aligned `PAGE_SIZE` mapping.
unsafe fn init_kuser_shared_data_page(base: *mut u8, start: Instant) {
    ptr::write_unaligned(base.add(0x0004).cast::<u32>(), 0x0FA0_0000); // TickCountMultiplier (15.625ms * 2^24)
    ptr::write_unaligned(base.add(0x0264).cast::<u32>(), 1); // NtProductWinNt
    ptr::write_unaligned(base.add(0x0268), 1); // ProductTypeIsValid
    ptr::write_unaligned(base.add(0x026C).cast::<u32>(), 10); // NtMajorVersion
    ptr::write_unaligned(base.add(0x0270).cast::<u32>(), 0); // NtMinorVersion
    for feat in [3usize, 6, 10, 12, 17, 18, 20, 21, 22, 23] {
        ptr::write_unaligned(base.add(0x0274 + feat), 1);
    }
    ptr::write_unaligned(base.add(0x02D0).cast::<u32>(), 1); // ActiveProcessorCount
    ptr::write_unaligned(base.add(0x0368).cast::<u64>(), 10_000_000); // QpcFrequency
    refresh_kuser_shared_data_clocks(base, start);
}

/// Refreshes live clock fields (`TickCountLowDeprecated`, `InterruptTime`,
/// `SystemTime`, and `TickCountQuad`) in `KUSER_SHARED_DATA`.
///
/// # Safety
/// `base` must point to a writable, page-aligned `PAGE_SIZE` mapping.
unsafe fn refresh_kuser_shared_data_clocks(base: *mut u8, start: Instant) {
    let elapsed_100ns = (start.elapsed().as_nanos() / 100) as u64;
    let interrupt_100ns = 10_000_000u64.saturating_add(elapsed_100ns); // 1s monotonic baseline
    let filetime_100ns = current_filetime_100ns();
    // 1 tick = 15.625ms = 156,250 * 100ns, matching TickCountMultiplier = 0x0FA0_0000.
    let ticks = interrupt_100ns / 156_250;
    (*AtomicU32::from_ptr(base.cast::<u32>())).store(ticks as u32, Ordering::Release);
    write_ksystem_time_seqlock(base, 0x0008, interrupt_100ns);
    write_ksystem_time_seqlock(base, 0x0014, filetime_100ns);
    write_ksystem_time_seqlock(base, 0x0320, ticks);
}

/// Maps a dual-view (`memfd_create` + `MAP_SHARED`) read-only `KUSER_SHARED_DATA`
/// page at `0x7FFE0000` with a live 1ms updater thread for runtimes (such as Go)
/// that read `InterruptTime` / `SystemTime` / `TickCount` directly.
fn map_kuser_shared_data_dual_view(kuser_va: u64) -> Option<KuserDualView> {
    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_SHARED: i32 = 0x01;
    const MAP_FIXED_NOREPLACE: i32 = 0x10_0000;
    const MFD_CLOEXEC: u32 = 0x0001;
    const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

    extern "C" {
        fn memfd_create(name: *const std::ffi::c_char, flags: u32) -> i32;
        fn ftruncate(fd: i32, length: i64) -> i32;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn close(fd: i32) -> i32;
    }

    let name = c"al_kuser_shared_data";
    // SAFETY: Valid NUL-terminated static C string and documented Linux flags.
    let fd = unsafe { memfd_create(name.as_ptr(), MFD_CLOEXEC) };
    if fd < 0 {
        return None;
    }
    // SAFETY: `fd` is a valid open memfd descriptor owned by this function.
    let trunc_ok = unsafe { ftruncate(fd, PAGE_SIZE as i64) } == 0;
    if !trunc_ok {
        unsafe {
            let _ = close(fd);
        }
        return None;
    }
    // SAFETY: Creating a private RW shared alias to the freshly truncated memfd.
    let rw_ptr = unsafe {
        mmap(
            ptr::null_mut(),
            PAGE_SIZE,
            PROT_READ | PROT_WRITE,
            MAP_SHARED,
            fd,
            0,
        )
    };
    if rw_ptr == MAP_FAILED || rw_ptr.is_null() {
        unsafe {
            let _ = close(fd);
        }
        return None;
    }
    // SAFETY: Mapping the same backing page read-only at the exact fixed Windows VA.
    let ro_ptr = unsafe {
        mmap(
            kuser_va as usize as *mut c_void,
            PAGE_SIZE,
            PROT_READ,
            MAP_SHARED | MAP_FIXED_NOREPLACE,
            fd,
            0,
        )
    };
    // SAFETY: Backing remains alive while either mapping is mapped.
    unsafe {
        let _ = close(fd);
    }
    if ro_ptr == MAP_FAILED || (ro_ptr as usize as u64) != kuser_va {
        unsafe {
            if ro_ptr != MAP_FAILED && !ro_ptr.is_null() {
                let _ = munmap(ro_ptr, PAGE_SIZE);
            }
            let _ = munmap(rw_ptr, PAGE_SIZE);
        }
        return None;
    }
    Some(KuserDualView {
        ro_addr: ro_ptr as usize,
        rw_addr: rw_ptr as usize,
        size: PAGE_SIZE,
    })
}

/// Maps a read-only `KUSER_SHARED_DATA` page at Windows fixed VA `0x7FFE0000`
/// for runtimes (such as Go) that read `InterruptTime` / `SystemTime` directly.
fn map_kuser_shared_data() -> Option<KuserSharedDataGuard> {
    const KUSER_SHARED_DATA_VA: u64 = 0x7FFE_0000;
    let start = Instant::now();
    if let Some(view) = map_kuser_shared_data_dual_view(KUSER_SHARED_DATA_VA) {
        // SAFETY: `view.rw_addr` is a fresh zeroed page-aligned RW mapping owned by the guard.
        unsafe {
            init_kuser_shared_data_page(view.rw_addr as *mut u8, start);
        }
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let stop_bg = Arc::clone(&stop);
        let rw_addr = view.rw_addr;
        let updater = std::thread::Builder::new()
            .name("al-kuser-clock".to_owned())
            .spawn(move || {
                let (lock, cvar) = &*stop_bg;
                let mut stopped = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while !*stopped {
                    let (guard, _) = cvar
                        .wait_timeout(stopped, Duration::from_millis(1))
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    stopped = guard;
                    if *stopped {
                        break;
                    }
                    // SAFETY: Guard stops and joins this thread before unmapping `rw_addr`.
                    unsafe {
                        refresh_kuser_shared_data_clocks(rw_addr as *mut u8, start);
                    }
                }
            })
            .ok();
        return Some(KuserSharedDataGuard {
            _static_fallback: None,
            dual_view: Some(view),
            stop: Some(stop),
            updater,
        });
    }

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
    // SAFETY: `mapping` owns a `PAGE_SIZE` RW anonymous mapping at `0x7FFE0000`.
    unsafe {
        init_kuser_shared_data_page(base, start);
    }
    let _ = linux_mprotect_range(base as usize as u64, PAGE_SIZE, LinuxVmProt::ReadOnly);
    Some(KuserSharedDataGuard {
        _static_fallback: Some(mapping),
        dual_view: None,
        stop: None,
        updater: None,
    })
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
        "msvcp140.dll",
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
        "comctl32.dll",
        "comdlg32.dll",
        "uiautomationcore.dll",
        "winmm.dll",
        "dsound.dll",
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
        "dcomp.dll",
        "dwrite.dll",
        "d2d1.dll",
        "d3d11.dll",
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
        "xaudio2_8.dll",
        "xaudio2_9redist.dll",
        "x3daudio1_7.dll",
        "gameinput.dll",
        "mfplat.dll",
        "mfreadwrite.dll",
        "windowscodecs.dll",
        "winhttp.dll",
        "wininet.dll",
        "secur32.dll",
        "sspicli.dll",
        "userenv.dll",
        "netapi32.dll",
        "dnsapi.dll",
        "normaliz.dll",
        "propsys.dll",
        "wldap32.dll",
        "wtsapi32.dll",
        "wintrust.dll",
        "imagehlp.dll",
        "rstrtmgr.dll",
        "rpcrt4.dll",
        "pdh.dll",
        "powrprof.dll",
        "psapi.dll",
        "ncrypt.dll",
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
    let sample_parent_root = exe_dir
        .as_deref()
        .and_then(detect_sample_parent_layout_root);
    if let Some(ref dir) = exe_dir {
        let mount_root = detect_bin_layout_root(dir)
            .or_else(|| sample_parent_root.clone())
            .unwrap_or_else(|| dir.clone());
        let _ = vfs.mount_root("T:\\", &mount_root);
    }
    // Reuse parent's sandboxed C:\ root when spawned as a child PE32+ process so temp/cache
    // files (e.g., `zig cc` writing `.obj` outputs under `%LOCALAPPDATA%\zig\tmp`) are shared
    // between parent and child; only the root process owns deletion on drop.
    let (mounted_c_root, sandbox_c_root) = match std::env::var(SHARED_SANDBOX_C_ROOT_ENV)
        .ok()
        .and_then(|v| validate_shared_sandbox_c_root(&v))
    {
        Some(shared) => (Some(shared), None),
        None => {
            let owned = create_sandbox_c_root().ok();
            (owned.clone(), owned)
        }
    };
    if let Some(ref c_root) = mounted_c_root {
        let _ = vfs.mount_root("C:\\", c_root);
    }
    let host_cwd = std::env::current_dir()
        .ok()
        .filter(|p| p.is_dir())
        .or_else(|| exe_dir.clone());
    let initial_guest_cwd = if let (Some(ref dir), Some(ref parent), Some(ref cwd)) =
        (&exe_dir, &sample_parent_root, &host_cwd)
    {
        if cwd == dir {
            let _ = vfs.mount_root("D:\\", parent);
            let leaf = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if leaf.is_empty() {
                "D:\\".to_owned()
            } else {
                format!("D:\\{leaf}")
            }
        } else {
            let _ = vfs.mount_root("D:\\", cwd);
            "D:\\".to_owned()
        }
    } else if let Some(ref d_root) = host_cwd {
        let _ = vfs.mount_root("D:\\", d_root);
        "D:\\".to_owned()
    } else if exe_dir.is_some() {
        "T:\\".to_owned()
    } else {
        "C:\\".to_owned()
    };
    vfs.set_guest_cwd(&initial_guest_cwd);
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
    struct WglCaptureResetGuard;
    impl Drop for WglCaptureResetGuard {
        fn drop(&mut self) {
            al_hle::win64_os_ext::wgl_linux_bridge::reset_capture_and_auto_close();
        }
    }
    al_hle::win64_os_ext::wgl_linux_bridge::configure_capture_and_auto_close(
        config.capture_present_png.clone(),
        config.max_present_frames,
    );
    let _wgl_capture_guard = WglCaptureResetGuard;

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

    let tls_plan =
        parse_static_tls_from_mapped(mapped.as_slice(), &pe, actual_base, Some(&recorder))?;
    let (tls_template, tls_callback_vas) = if let Some(plan) = tls_plan {
        let cb_vas: Vec<u64> = plan
            .callback_rvas
            .iter()
            .map(|&rva| actual_base.wrapping_add(u64::from(rva)))
            .collect();
        let tmpl = GuestStaticTlsTemplate::from_plan(&plan, 0);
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
        ("APPDATA", DEFAULT_GUEST_APPDATA),
        ("LOCALAPPDATA", DEFAULT_GUEST_LOCALAPPDATA),
        ("USERPROFILE", DEFAULT_GUEST_USERPROFILE),
        ("HOMEDRIVE", DEFAULT_GUEST_HOMEDRIVE),
        ("HOMEPATH", DEFAULT_GUEST_HOMEPATH),
        ("TEMP", DEFAULT_GUEST_TEMP),
        ("TMP", DEFAULT_GUEST_TEMP),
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
    let primary_exports = pe.parse_exports(pe_bytes).ok().flatten();
    let primary_delay_import_table = pe.parse_delay_imports_table(pe_bytes).unwrap_or_default();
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
        windows: Arc::new(WindowRuntime::for_linux_guest(&input_runtime)),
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
        crt_stdin: Mutex::new(CrtStdinState::default()),
        next_wait_reg: AtomicU64::new(0x7800_0001),
        wait_regs: Mutex::new(BTreeMap::new()),
        next_crt_fd: AtomicI32::new(3),
        next_luid_seq: AtomicU64::new(1),
        heap_allocs: (0..HEAP_ALLOC_SHARDS)
            .map(|_| Mutex::new(BTreeMap::new()))
            .collect(),
        custom_heaps: Mutex::new(BTreeSet::new()),
        files: Mutex::new(BTreeMap::new()),
        named_pipes: Mutex::new(BTreeMap::new()),
        named_pipe_names: Mutex::new(BTreeMap::new()),
        conpty_bridges: Mutex::new(BTreeMap::new()),
        conpty_children: Mutex::new(BTreeMap::new()),
        conpty_child_threads: Mutex::new(BTreeSet::new()),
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
        wgetenv_cache: Mutex::new(BTreeMap::new()),
        named_events: Mutex::new(BTreeMap::new()),
        tracked_hwnds: Mutex::new(Vec::new()),
        pointer_lock: std::env::var_os("AL_WAYLAND_POINTER_LOCK")
            .is_some_and(|value| value == "1")
            .then(Mutex::default),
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
        last_dll_load_error: Mutex::new(None),
        last_delay_load_error: Mutex::new(None),
        next_dll_tls_index: AtomicU32::new(if tls_template.is_some() { 1 } else { 0 }),
        dll_tls_templates: Mutex::new(Vec::new()),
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
                    delay_imports: pe.delay_imports.clone(),
                    delay_import_table: primary_delay_import_table,
                    debug_id: primary_debug_id.clone(),
                    _mapped: None,
                    _thunk_arena: None,
                    _seh_table: None,
                    _pdata_guard: None,
                },
            );
    }

    // 3. Emit RX counter thunks and pre-prepare entry point; primary IAT binding with
    // sidecar guest DLL loading runs inside the guest main thread once TEB/PEB/SIGSEGV bridge are live.
    let total_iat: usize = pe.imports.iter().map(|d| d.symbols.len()).sum();
    let mut thunk_arena =
        ExecutableThunkArena::new(((total_iat + PRE_EMIT_HLE_CATALOG.len() + 16) * 48).max(8192))?;
    {
        let mut thunks = env
            .hle_thunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
            if let Some(target) = resolve_linux_hle_target(&env, dll, sym) {
                if is_msvcp_data_export(dll, sym) {
                    thunks.insert((dll.to_owned(), sym.to_owned()), target);
                } else {
                    let ctr =
                        env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                    let addr = emit_counter_tail_jump(&mut thunk_arena, ctr, target)?;
                    thunks.insert((dll.to_owned(), sym.to_owned()), addr);
                }
            }
        }
    }

    let entry_addr = mapped.entry_point_addr().ok_or_else(|| {
        AlError::invalid_input(
            "runtime::external_exec",
            "PE64 image has no AddressOfEntryPoint",
        )
    })?;

    // 4. Install ACTIVE_ENV + OS extension / CRT hooks + SIGSEGV/SIGBUS bridge + execute guest main thread with GuestTeb
    struct OsExtRuntimeGuard;
    impl Drop for OsExtRuntimeGuard {
        fn drop(&mut self) {
            let os_ext = al_hle::win64_os_ext::default_os_ext();
            os_ext.kernel32_rsrc.clear();
            os_ext.reset_manifest_dpi_awareness();
            os_ext.wintrust_ext.reset();
            os_ext.alacritty_ext.reset();
            os_ext.cli_batch_ext.reset();
            os_ext.cli_batch2_ext.reset();
            os_ext.cli_batch7_ext.reset();
            os_ext.cli_batch8_ext.reset();
            os_ext.cli_batch9_ext.reset();
            os_ext.cli_batch10_ext.reset();
            os_ext.cli_batch11_ext.reset();
            os_ext.cli_batch12_ext.reset();
            os_ext.cli_batch14_ext.reset();
            os_ext.cli_batch15_ext.reset();
            os_ext.cli_batch16_ext.reset();
            os_ext.cli_batch17_ext.reset();
            os_ext.cli_batch18_ext.reset();
            os_ext.cli_batch19_ext.reset();
            os_ext.cli_batch20_ext.reset();
            os_ext.cli_batch21_ext.reset();
            os_ext.cli_batch22_ext.reset();
            os_ext.cli_batch23_ext.reset();
            os_ext.cli_batch24_ext.reset();
            os_ext.msvcp140_ext.reset();
            os_ext.uv_ext.reset();
            os_ext.detach_runtime_hooks();
        }
    }
    let os_ext = al_hle::win64_os_ext::default_os_ext();
    os_ext.kernel32_rsrc.clear();
    os_ext.reset_manifest_dpi_awareness();
    os_ext.winhttp_ext.reset();
    if let Ok(ca_path) = std::env::var("AL_WINHTTP_CA_DER") {
        let ca_path = ca_path.trim();
        if !ca_path.is_empty() {
            match std::fs::read(ca_path)
                .map_err(|e| e.to_string())
                .and_then(|der| {
                    al_hle::tls13::Tls13TrustStore::with_root_der(&der)
                        .map_err(|e| format!("{e:?}"))
                }) {
                Ok(store) => os_ext.winhttp_ext.enable_loopback_tls(store),
                Err(err) => {
                    eprintln!("[al-winhttp] failed to load AL_WINHTTP_CA_DER={ca_path}: {err}");
                    os_ext.winhttp_ext.disable_loopback_tls();
                }
            }
        } else {
            os_ext.winhttp_ext.disable_loopback_tls();
        }
    } else {
        os_ext.winhttp_ext.disable_loopback_tls();
    }
    os_ext.wininet_ext.reset();
    os_ext.secur32_ext.reset();
    os_ext.userenv_net_ext.reset();
    os_ext.wintrust_ext.reset();
    os_ext.alacritty_ext.reset();
    os_ext.cli_batch_ext.reset();
    os_ext.cli_batch2_ext.reset();
    os_ext.cli_batch7_ext.reset();
    os_ext.cli_batch8_ext.reset();
    os_ext.cli_batch9_ext.reset();
    os_ext.cli_batch10_ext.reset();
    os_ext.cli_batch11_ext.reset();
    os_ext.cli_batch12_ext.reset();
    os_ext.cli_batch14_ext.reset();
    os_ext.cli_batch15_ext.reset();
    os_ext.cli_batch16_ext.reset();
    os_ext.cli_batch17_ext.reset();
    os_ext.cli_batch18_ext.reset();
    os_ext.cli_batch19_ext.reset();
    os_ext.cli_batch20_ext.reset();
    os_ext.cli_batch21_ext.reset();
    os_ext.cli_batch22_ext.reset();
    os_ext.cli_batch23_ext.reset();
    os_ext.cli_batch24_ext.reset();
    os_ext.msvcp140_ext.reset();
    os_ext.uv_ext.reset();
    os_ext.attach_vfs(Arc::clone(&env.vfs));
    os_ext.attach_winsock(Arc::clone(&env.winsock));
    os_ext.attach_recorder(Arc::new(env.recorder.clone()));
    os_ext.attach_threading(Arc::clone(&env.threading));
    os_ext.attach_windows(Arc::clone(&env.windows));
    os_ext
        .xinput_ext
        .attach_linux_guest(Arc::clone(&env.audio_input_com), env.recorder.clone());
    al_hle::xaudio2_com::set_live_pump_host(spawn_xaudio2_pump);
    al_hle::audio_wasapi::set_event_signal_hook(Some(signal_wasapi_event_handle));
    os_ext.attach_last_error_setter(Some(set_last_error));
    os_ext
        .engine_ui
        .attach_pump_host_events_hook(Some(pump_virtual_hwnd_events_hook));
    os_ext
        .cli_batch_ext
        .attach_runtime_hooks(LINUX_CLI_BATCH_EXT_HOOKS);
    os_ext.crypt32_ext.attach_runtime_hooks(
        al_hle::win64_os_ext::crypt32_ext::Crypt32RuntimeHooks {
            local_alloc: cli8_hook_local_alloc,
            local_free: cli8_hook_local_free,
        },
    );
    let _os_ext_guard = OsExtRuntimeGuard;
    os_ext
        .kernel32_rsrc
        .register_pe_bytes(actual_base as usize, pe_bytes)?;
    os_ext
        .kernel32_rsrc
        .set_primary_module(actual_base as usize);
    if let Ok(Some(manifest)) = al_loader::extract_decoded_manifest_in_pe(pe_bytes, &pe) {
        os_ext.apply_manifest_dpi_awareness(manifest.dpi_awareness);
    }
    al_hle::win64_os_ext::human_cpp_batch1::set_accelerator_hooks(Some(
        al_hle::win64_os_ext::human_cpp_batch1::AcceleratorRuntimeHooks {
            get_key_state: linux_accel_get_key_state,
            send_command: linux_accel_send_command,
        },
    ));
    {
        let mut active = ACTIVE_ENV
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *active = Some(Arc::clone(&env));
    }
    let active_guest = ActiveGuestGuard(Arc::clone(&env.input_runtime));
    POSTED_QUIT.with(|c| c.set(None));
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
    al_hle::win64_os_ext::sdl3_raylib_wgpu::set_parent_hook(Some(linux_reparent_child));
    let _srw_hooks_guard = LinuxSdl3RaylibWgpuHooksGuard;
    al_hle::win64_os_ext::alacritty_ext::set_runtime_hooks(Some(&LINUX_ALACRITTY_EXT_HOOKS));
    let _al_hooks_guard = LinuxAlacrittyExtHooksGuard;
    al_hle::win64_os_ext::ucrt_cli_ext::set_runtime_hooks(Some(&LINUX_UCRT_CLI_HOOKS));
    let _ucrt_cli_hooks_guard = LinuxUcrtCliHooksGuard;
    al_hle::win64_os_ext::uv_ext::set_runtime_hooks(Some(&LINUX_UV_EXT_HOOKS));
    let _uv_ext_hooks_guard = LinuxUvExtHooksGuard;
    al_hle::win64_os_ext::cli_batch2_ext::set_runtime_hooks(Some(&LINUX_CLI_BATCH2_EXT_HOOKS));
    let _cli_batch2_hooks_guard = LinuxCliBatch2ExtHooksGuard;
    al_hle::win64_os_ext::cli_batch6_ext::set_runtime_hooks(Some(&LINUX_CLI_BATCH6_HOOKS));
    let _cli_batch6_hooks_guard = LinuxCliBatch6HooksGuard;
    al_hle::win64_os_ext::cli_batch7_ext::set_runtime_hooks(Some(&LINUX_CLI_BATCH7_HOOKS));
    let _cli_batch7_hooks_guard = LinuxCliBatch7HooksGuard;
    al_hle::win64_os_ext::cli_batch8_ext::set_runtime_hooks(Some(&LINUX_CLI_BATCH8_HOOKS));
    let _cli_batch8_hooks_guard = LinuxCliBatch8HooksGuard;
    al_hle::win64_os_ext::human_cpp_batch1::set_dialog_runtime_hooks(Some(
        LINUX_DIALOG_RUNTIME_HOOKS,
    ));
    al_hle::win64_os_ext::human_cpp_batch4::set_create_dialog_indirect_hook(Some(
        linux_create_dialog_indirect_param_w,
    ));
    al_hle::win64_os_ext::human_cpp_batch1::set_defer_window_pos_hook(Some(
        linux_apply_defer_window_pos,
    ));
    al_hle::win64_os_ext::godot_batch3::set_screen_origin_hook(Some(linux_screen_origin));
    let _dialog_hooks_guard = LinuxDialogHooksGuard;
    let _kuser_shared_guard = map_kuser_shared_data();
    let _extended_peb_guard = unsafe { install_extended_peb_params(&peb, &env) };
    let _signal_bridge = GuestSignalBridge::install()?;
    clear_all_rwx_ranges();
    let _rwx_veh_guard = RwxVehGuard {
        handle: register_guest_veh(1, rwx_wx_jit_veh as *const () as usize),
    };

    let run_env = Arc::clone(&env);
    let run_peb = Arc::clone(&peb);
    let run_tls = tls_template;
    let pe_imports = pe.imports.clone();
    struct GuestMainSpawnOutput {
        thread_exit_code: u32,
        resolved_total: usize,
        wx_violations: u64,
        data_slots: Vec<(usize, usize)>,
        _mapped: MappedPe64Image,
        _thunk_arena: ExecutableThunkArena,
        _sidecar_arena: Option<ExecutableThunkArena>,
    }

    let main_stack_size = parse_pe64_main_stack_size(pe_bytes);
    let join_res = std::thread::Builder::new()
        .name("al-linux-pe64-main".to_owned())
        .stack_size(main_stack_size)
        .spawn(move || -> Result<GuestMainSpawnOutput, AlError> {
            let _guest_thread = GuestThreadGuard::enter(&run_env.input_runtime, true);
            let _teb = GuestTeb::install_with_context(Some(run_peb), run_tls.as_ref())?;
            unsafe { ensure_current_teb_deallocation_stack() };
            // Ensure current-thread FLS destructors never fire during glibc `__call_tls_dtors()`
            // after `_teb` or `thunk_arena` have been dropped/unmapped (e.g., `msvcr120.dll`
            // `_freefls` calling `HeapFree` through a thunk after an early startup error or exit).
            struct GuestMainFlsGuard;
            impl Drop for GuestMainFlsGuard {
                fn drop(&mut self) {
                    al_hle::threading::disarm_current_thread_tls_fls_cleanup();
                }
            }
            let _fls_guard = GuestMainFlsGuard;

            let mut resolved_total = 0usize;
            let mut unresolved_list = Vec::new();
            let mut pending_guest_slots: Vec<(usize, usize, String, String, usize)> = Vec::new();
            let mut data_slots = Vec::new();
            {
                let mapped_slice = mapped.as_mut_slice()?;
                for (desc_idx, desc) in pe_imports.iter().enumerate() {
                    if desc.first_thunk_rva == 0 && !desc.symbols.is_empty() {
                        return Err(AlError::parse(
                            "runtime::external_exec",
                            format!("import `{}` missing FirstThunk (IAT) RVA", desc.dll_name),
                        ));
                    }
                    for (sym_idx, sym) in desc.symbols.iter().enumerate() {
                        let sym_name = match sym {
                            ImportSymbol::ByName { name, .. } => name.clone(),
                            ImportSymbol::ByOrdinal(ord) => {
                                resolve_ordinal_symbol(&desc.dll_name, *ord)
                                    .map_or_else(|| format!("#{ord}"), str::to_owned)
                            }
                        };
                        let slot_rva = desc.first_thunk_rva.saturating_add((sym_idx as u32) * 8);
                        let slot_off = slot_rva as usize;
                        let slot_dst =
                            mapped_slice
                                .get_mut(slot_off..slot_off + 8)
                                .ok_or_else(|| {
                                    AlError::parse(
                                        "runtime::external_exec",
                                        format!("IAT slot 0x{slot_rva:08x} out of bounds"),
                                    )
                                })?;

                        match resolve_import_address_for_linux(
                            &run_env,
                            &desc.dll_name,
                            &sym_name,
                            &mut thunk_arena,
                            false,
                        ) {
                            Ok((addr, is_data)) => {
                                if is_data {
                                    data_slots.push((desc_idx, sym_idx));
                                }
                                slot_dst.copy_from_slice(&addr.to_le_bytes());
                                resolved_total += 1;
                            }
                            Err(_) => {
                                pending_guest_slots.push((
                                    desc_idx,
                                    sym_idx,
                                    desc.dll_name.clone(),
                                    sym_name,
                                    slot_off,
                                ));
                            }
                        }
                    }
                }
            }
            // Finalize all primary HLE thunks to RX BEFORE loading sidecar guest DLLs whose
            // DllMain may invoke shared thunks from `env.hle_thunks`.
            thunk_arena.finalize_rx()?;

            let sidecar_arena = if !pending_guest_slots.is_empty() {
                let mut sa =
                    ExecutableThunkArena::new(((pending_guest_slots.len() + 8) * 48).max(4096))?;
                let mapped_slice = mapped.as_mut_slice()?;
                for (desc_idx, sym_idx, dll_name, sym_name, slot_off) in pending_guest_slots {
                    match resolve_import_address_for_linux(
                        &run_env, &dll_name, &sym_name, &mut sa, true,
                    ) {
                        Ok((addr, is_data)) => {
                            if is_data {
                                data_slots.push((desc_idx, sym_idx));
                            }
                            let slot_dst = mapped_slice
                                .get_mut(slot_off..slot_off + 8)
                                .ok_or_else(|| {
                                    AlError::parse(
                                        "runtime::external_exec",
                                        "IAT slot out of bounds during sidecar binding".to_owned(),
                                    )
                                })?;
                            slot_dst.copy_from_slice(&addr.to_le_bytes());
                            resolved_total += 1;
                        }
                        Err(missing) => {
                            unresolved_list.push(missing);
                        }
                    }
                }
                sa.finalize_rx()?;
                Some(sa)
            } else {
                None
            };
            if !unresolved_list.is_empty() {
                let summary = MissingImportSummary::from_raw_entries(&unresolved_list);
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "runtime::external_exec",
                    summary.format_compact(),
                ));
            }
            mapped.finalize_wx_protections(Some(&run_env.recorder))?;
            let wx_violations = count_linux_wx_violations(&mapped, &thunk_arena);
            if wx_violations > 0 {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "runtime::external_exec",
                    format!("Linux W^X verification failed with {wx_violations} violations"),
                ));
            }

            clear_last_unhandled_fault();
            unsafe {
                run_tls_callbacks(&run_env.tls_callback_vas, run_env.guest_base, 1);
            }
            let outcome = unsafe { call_win64_with_exit_guard(entry_addr, 0) };
            DLL_TLS_BLOCKS.with(|b| b.borrow_mut().clear());
            Ok(GuestMainSpawnOutput {
                thread_exit_code: run_env.finish_main(outcome),
                resolved_total,
                wx_violations,
                data_slots,
                _mapped: mapped,
                _thunk_arena: thunk_arena,
                _sidecar_arena: sidecar_arena,
            })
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
    env.sync_pointer_lock();
    env.wake_all_for_process_exit();
    let remaining_workers = {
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
        *count
    };

    drop(active_guest);
    drop(_os_ext_guard);

    let GuestMainSpawnOutput {
        thread_exit_code,
        resolved_total,
        wx_violations,
        data_slots,
        _mapped: mapped,
        _thunk_arena: thunk_arena,
        _sidecar_arena: sidecar_arena,
    } = thread_ret?;
    for (desc_idx, sym_idx) in data_slots {
        if let Some(dll_audit) = inspection.per_dll.get_mut(desc_idx) {
            if let Some(sb) = dll_audit.symbols.get_mut(sym_idx) {
                sb.kind = ExternalSymbolBindingKind::HostForwardedData;
            }
        }
    }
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

    let fault_diagnostic = if exit_intercepted_via == "SignalFault" {
        take_last_unhandled_fault().map(|raw| {
            let (module_name, module_base, module_rva, pdata_function) = {
                let mods = env
                    .loaded_guest_modules
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let matched = mods.values().find(|m| {
                    raw.rip >= m.base_addr && raw.rip < m.base_addr.saturating_add(m.image_size)
                });
                if let Some(m) = matched {
                    let rva = raw.rip.saturating_sub(m.base_addr);
                    let pdata = if m.is_primary_exe {
                        seh_table
                            .lookup_function_entry(raw.rip)
                            .map(PdataFunctionRange::from)
                    } else {
                        m._seh_table
                            .as_ref()
                            .and_then(|t| t.lookup_function_entry(raw.rip))
                            .map(PdataFunctionRange::from)
                    };
                    let clean_name = al_core::sanitize_label(&m.module_name);
                    (Some(clean_name), Some(m.base_addr), Some(rva), pdata)
                } else {
                    (None, None, None, None)
                }
            };
            let delay_load_hint = env
                .last_delay_load_error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
                .map(|s| redact_and_sanitize_diagnostic(&s));
            GuestFaultDiagnostic {
                exception_code: raw.exception_code,
                exception_name: win64_exception_name(raw.exception_code).to_owned(),
                signal_name: Some(linux_signal_name(raw.signal).to_owned()),
                access_kind: raw
                    .access_type
                    .and_then(access_kind_label)
                    .map(str::to_owned),
                module_name,
                module_base,
                module_rva,
                pdata_function,
                rip: raw.rip,
                rsp: Some(raw.rsp),
                rbp: Some(raw.rbp),
                fault_addr: Some(raw.fault_addr),
                thread_id: u32::try_from(raw.tid).ok(),
                delay_load_hint,
            }
        })
    } else {
        None
    };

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
        if total_com_presents == 0 {
            if let Some((w, h, non_black)) =
                al_hle::win64_os_ext::wgl_linux_bridge::last_captured_frame()
            {
                let sha = std::fs::read(png_path)
                    .ok()
                    .map(|bytes| al_core::sha256_hex(&bytes));
                Ok((Some((w, h)), non_black as usize, sha))
            } else if let Some((gw, gh, gxrgb)) =
                al_hle::win64_os_ext::gdi_framebuffer::GdiFramebufferStore::global()
                    .last_presented_frame()
            {
                let non_black = gxrgb.iter().filter(|&&p| (p & 0x00FF_FFFF) != 0).count();
                al_hle::win64_os_ext::gdi_framebuffer::write_capture_atomic(
                    png_path, gw, gh, &gxrgb,
                )
                .map_err(|err| {
                    al_core::AlError::new(
                        al_core::ErrorKind::Io,
                        "runtime::linux64_exec",
                        format!(
                            "failed writing GDI32 capture PNG `{}`: {err}",
                            png_path.display()
                        ),
                    )
                })?;
                let sha = std::fs::read(png_path)
                    .ok()
                    .map(|bytes| al_core::sha256_hex(&bytes));
                Ok((Some((gw, gh)), non_black, sha))
            } else if let Some(frame) = al_hle::d2d1_com::last_hwnd_frame() {
                let xrgb = frame.to_xrgb();
                let non_black = xrgb.iter().filter(|&&p| (p & 0x00FF_FFFF) != 0).count();
                al_hle::win64_os_ext::gdi_framebuffer::write_capture_atomic(
                    png_path,
                    frame.width,
                    frame.height,
                    &xrgb,
                )
                .map_err(|err| {
                    al_core::AlError::new(
                        al_core::ErrorKind::Io,
                        "runtime::linux64_exec",
                        format!(
                            "failed writing Direct2D capture PNG `{}`: {err}",
                            png_path.display()
                        ),
                    )
                })?;
                let sha = std::fs::read(png_path)
                    .ok()
                    .map(|bytes| al_core::sha256_hex(&bytes));
                Ok((Some((frame.width, frame.height)), non_black, sha))
            } else {
                capture_present_png(&env.d3d12_com, png_path)
            }
        } else {
            capture_present_png(&env.d3d12_com, png_path)
        }
    } else {
        Ok((None, 0, None))
    };
    let (captured_png_dimensions, captured_non_black_pixels, captured_png_sha256) = match cap_res {
        Ok(v) => v,
        Err(err) => {
            let _ = env.d3d12_com.flush_pipeline_cache();
            drop(env);
            if remaining_workers > 0 {
                // Keep guest code, thunks, sidecar memory, and unwind tables mapped if a
                // detached worker thread failed to park before the exit deadline.
                std::mem::forget(seh_dispatch_guard);
                std::mem::forget(seh_table);
                std::mem::forget(sidecar_arena);
                std::mem::forget(mapped);
                std::mem::forget(thunk_arena);
            } else {
                drop(seh_dispatch_guard);
                drop(seh_table);
                drop(sidecar_arena);
                drop(mapped);
                drop(thunk_arena);
            }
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
    if remaining_workers > 0 {
        // Keep guest code, thunks, sidecar memory, and unwind tables mapped if a
        // detached worker thread failed to park before the exit deadline.
        std::mem::forget(seh_dispatch_guard);
        std::mem::forget(seh_table);
        std::mem::forget(sidecar_arena);
        std::mem::forget(mapped);
        std::mem::forget(thunk_arena);
    } else {
        drop(seh_dispatch_guard);
        drop(seh_table);
        drop(sidecar_arena);
        drop(mapped);
        drop(thunk_arena);
    }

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
        fault_diagnostic,
        snapshot: snap,
    })
}

#[cfg(test)]
#[path = "linux64_exec/xinput_tests.rs"]
mod xinput_tests;

#[cfg(test)]
#[path = "linux64_exec/wsi_swapchain_tests.rs"]
mod wsi_swapchain_tests;

#[cfg(test)]
#[path = "linux64_exec/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "linux64_exec/keyboard_tests.rs"]
mod keyboard_tests;
