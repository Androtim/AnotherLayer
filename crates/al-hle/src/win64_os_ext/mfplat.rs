//! Pure-Rust Media Foundation (`mfplat.dll` / `mfreadwrite.dll`) Win64 OS extension shims
//! delegating to [`crate::mfplat_com`] for lifecycle tracking, refcounted COM objects
//! (`IMFAttributes`, `IMFMediaType`, `IMFMediaBuffer`, `IMFSample`, `IMFByteStream`,
//! `IMFSourceReader`), and RIFF/WAVE PCM decoding.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mfapi/

use super::{default_os_ext, E_NOTIMPL, E_POINTER};
use crate::d3d12_com::Guid;
use crate::mfplat_com::{self, MfComObject, MfPlatformState};
use crate::mfplat_mft::{self, MftRegisterTypeInfo};
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, RwLock};

const MFPLAT_DLL: &str = "mfplat.dll";
const MFREADWRITE_DLL: &str = "mfreadwrite.dll";
const MAX_MF_LOG_ENTRIES: usize = 128;

/// Thread-safe Media Foundation (`mfplat.dll` / `mfreadwrite.dll`) lifecycle,
/// tracked COM object ownership, and diagnostic log state.
#[derive(Debug)]
pub struct MfPlatState {
    platform: MfPlatformState,
    logs: Mutex<VecDeque<String>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
}

impl Default for MfPlatState {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for MfPlatState {
    fn drop(&mut self) {
        self.reset();
    }
}

impl MfPlatState {
    /// Creates an isolated Media Foundation lifecycle and COM tracker state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            platform: MfPlatformState::new(),
            logs: Mutex::new(VecDeque::new()),
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
        }
    }

    /// Attaches a sandboxed [`VfsRouter`] so `MFCreateSourceReaderFromURL` resolves mounted paths.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Snapshot of the attached [`VfsRouter`], if any.
    #[must_use]
    pub fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Underlying Media Foundation COM platform state.
    #[must_use]
    pub const fn platform(&self) -> &MfPlatformState {
        &self.platform
    }

    /// Attaches an optional [`FlightRecorder`] for Win64 ABI HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Detaches runtime-scoped recorder hooks when guest execution ends.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets lifecycle counters, clears logs, and deterministically frees live COM objects.
    pub fn reset(&self) {
        self.platform.reset();
        self.logs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Current active `MFStartup` reference count.
    #[must_use]
    pub fn startup_ref_count(&self) -> u32 {
        self.platform.startup_ref_count()
    }

    /// Current active `MFLockPlatform` lock count.
    #[must_use]
    pub fn platform_lock_count(&self) -> u32 {
        self.platform.platform_lock_count()
    }

    /// Most recent version accepted by `MFStartup`.
    #[must_use]
    pub fn last_version(&self) -> u32 {
        self.platform.last_version()
    }

    /// Number of currently live Media Foundation COM objects allocated through this context.
    #[must_use]
    pub fn active_object_count(&self) -> usize {
        self.platform.active_object_count()
    }

    /// Snapshot of recent `mfplat.dll` / `mfreadwrite.dll` log messages.
    #[must_use]
    pub fn recent_logs(&self) -> Vec<String> {
        self.logs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .cloned()
            .collect()
    }

    fn record_log(
        &self,
        dll: &str,
        symbol: &str,
        disposition: HleCallDisposition,
        detail: String,
        recorder: Option<&FlightRecorder>,
    ) {
        {
            let mut ring = self
                .logs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if ring.len() >= MAX_MF_LOG_ENTRIES {
                ring.pop_front();
            }
            ring.push_back(detail.clone());
        }
        let emit = |rec: &FlightRecorder| {
            rec.record_hle_call(dll, symbol, disposition);
            let mut fields = BTreeMap::new();
            fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
            rec.emit_event(
                SubsystemDomain::Hle,
                "hle.mfplat",
                None,
                detail.clone(),
                fields,
            );
        };
        if let Some(rec) = recorder {
            emit(rec);
        } else {
            let attached = self
                .attached_recorder
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if let Some(rec) = attached.as_deref() {
                emit(rec);
            }
        }
    }

    /// `MFStartup`.
    pub fn startup(&self, version: u32, flags: u32, recorder: Option<&FlightRecorder>) -> i32 {
        let hr = self.platform.startup(version, flags);
        let refs = self.platform.startup_ref_count();
        self.record_log(
            MFPLAT_DLL,
            "MFStartup",
            HleCallDisposition::Handled,
            format!(
                "MFStartup(version=0x{version:08x}, flags=0x{flags:x}) -> 0x{hr:08x} (refs={refs})"
            ),
            recorder,
        );
        hr
    }

    /// `MFShutdown`.
    pub fn shutdown(&self, recorder: Option<&FlightRecorder>) -> i32 {
        let hr = self.platform.shutdown();
        let remaining = self.platform.startup_ref_count();
        self.record_log(
            MFPLAT_DLL,
            "MFShutdown",
            HleCallDisposition::Handled,
            format!("MFShutdown() -> 0x{hr:08x} (remaining_refs={remaining})"),
            recorder,
        );
        hr
    }

    /// `MFLockPlatform`.
    pub fn lock_platform(&self, recorder: Option<&FlightRecorder>) -> i32 {
        let hr = self.platform.lock_platform();
        let locks = self.platform.platform_lock_count();
        self.record_log(
            MFPLAT_DLL,
            "MFLockPlatform",
            HleCallDisposition::Handled,
            format!("MFLockPlatform() -> 0x{hr:08x} (locks={locks})"),
            recorder,
        );
        hr
    }

    /// `MFUnlockPlatform`.
    pub fn unlock_platform(&self, recorder: Option<&FlightRecorder>) -> i32 {
        let hr = self.platform.unlock_platform();
        let remaining = self.platform.platform_lock_count();
        self.record_log(
            MFPLAT_DLL,
            "MFUnlockPlatform",
            HleCallDisposition::Handled,
            format!("MFUnlockPlatform() -> 0x{hr:08x} (remaining_locks={remaining})"),
            recorder,
        );
        hr
    }

    /// `MFCreateAttributes`.
    ///
    /// # Safety
    /// `pp_mf_attributes` must be writable when valid (`E_POINTER` if null or unmapped).
    pub unsafe fn create_attributes(
        &self,
        pp_mf_attributes: *mut *mut c_void,
        c_initial_size: u32,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: Delegates pointer validation and COM object creation to `MfPlatformState`.
        let hr = unsafe {
            self.platform
                .create_attributes(pp_mf_attributes.cast::<*mut MfComObject>(), c_initial_size)
        };
        self.record_log(
            MFPLAT_DLL,
            "MFCreateAttributes",
            HleCallDisposition::Handled,
            format!("MFCreateAttributes(initial_size={c_initial_size}) -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// `MFCreateMediaType`.
    ///
    /// # Safety
    /// `pp_mf_type` must be writable when valid (`E_POINTER` if null or unmapped).
    pub unsafe fn create_media_type(
        &self,
        pp_mf_type: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: Delegates pointer validation and COM object creation to `MfPlatformState`.
        let hr = unsafe {
            self.platform
                .create_media_type(pp_mf_type.cast::<*mut MfComObject>())
        };
        self.record_log(
            MFPLAT_DLL,
            "MFCreateMediaType",
            HleCallDisposition::Handled,
            format!("MFCreateMediaType() -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// `MFCreateMemoryBuffer`.
    ///
    /// # Safety
    /// `pp_buffer` must be writable when valid (`E_POINTER` if null or unmapped).
    pub unsafe fn create_memory_buffer(
        &self,
        cb_max_length: u32,
        pp_buffer: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: Delegates pointer validation and COM object creation to `MfPlatformState`.
        let hr = unsafe {
            self.platform
                .create_memory_buffer(cb_max_length, pp_buffer.cast::<*mut MfComObject>())
        };
        self.record_log(
            MFPLAT_DLL,
            "MFCreateMemoryBuffer",
            HleCallDisposition::Handled,
            format!("MFCreateMemoryBuffer(max_len={cb_max_length}) -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// `MFCreateAlignedMemoryBuffer`.
    ///
    /// # Safety
    /// `pp_buffer` must be writable when valid (`E_POINTER` if null or unmapped).
    pub unsafe fn create_aligned_memory_buffer(
        &self,
        cb_max_length: u32,
        cb_alignment: u32,
        pp_buffer: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: Delegates pointer validation and COM object creation to `MfPlatformState`.
        let hr = unsafe {
            self.platform.create_aligned_memory_buffer(
                cb_max_length,
                cb_alignment,
                pp_buffer.cast::<*mut MfComObject>(),
            )
        };
        self.record_log(
            MFPLAT_DLL,
            "MFCreateAlignedMemoryBuffer",
            HleCallDisposition::Handled,
            format!(
                "MFCreateAlignedMemoryBuffer(max_len={cb_max_length}, align=0x{cb_alignment:x}) -> 0x{hr:08x}"
            ),
            recorder,
        );
        hr
    }

    /// `MFCreateSample`.
    ///
    /// # Safety
    /// `pp_sample` must be writable when valid (`E_POINTER` if null or unmapped).
    pub unsafe fn create_sample(
        &self,
        pp_sample: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: Delegates pointer validation and COM object creation to `MfPlatformState`.
        let hr = unsafe {
            self.platform
                .create_sample(pp_sample.cast::<*mut MfComObject>())
        };
        self.record_log(
            MFPLAT_DLL,
            "MFCreateSample",
            HleCallDisposition::Handled,
            format!("MFCreateSample() -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// `mfreadwrite.dll!MFCreateSourceReaderFromURL`.
    ///
    /// # Safety
    /// `pp_source_reader` must be writable when non-null.
    pub unsafe fn create_source_reader_from_url(
        &self,
        pwsz_url: *const u16,
        p_attributes: *mut c_void,
        pp_source_reader: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        let vfs = self.vfs();
        // SAFETY: Delegates to `create_source_reader_from_url_with_platform` which validates pointers.
        let hr = unsafe {
            mfplat_com::create_source_reader_from_url_with_platform(
                &self.platform,
                vfs.as_deref(),
                pwsz_url,
                p_attributes.cast::<MfComObject>(),
                pp_source_reader,
            )
        };
        self.record_log(
            MFREADWRITE_DLL,
            "MFCreateSourceReaderFromURL",
            HleCallDisposition::Handled,
            format!("MFCreateSourceReaderFromURL() -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// `mfreadwrite.dll!MFCreateSourceReaderFromByteStream`.
    ///
    /// # Safety
    /// `pp_source_reader` must be writable when non-null.
    pub unsafe fn create_source_reader_from_byte_stream(
        &self,
        p_byte_stream: *mut c_void,
        p_attributes: *mut c_void,
        pp_source_reader: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: Delegates to `create_source_reader_from_byte_stream_with_platform` which validates pointers.
        let hr = unsafe {
            mfplat_com::create_source_reader_from_byte_stream_with_platform(
                &self.platform,
                p_byte_stream,
                p_attributes.cast::<MfComObject>(),
                pp_source_reader,
            )
        };
        self.record_log(
            MFREADWRITE_DLL,
            "MFCreateSourceReaderFromByteStream",
            HleCallDisposition::Handled,
            format!("MFCreateSourceReaderFromByteStream() -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// `mfplat.dll!MFTEnumEx`.
    ///
    /// # Safety
    /// Out pointers must be writable when non-null.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mft_enum_ex(
        &self,
        guid_category: Guid,
        flags: u32,
        p_input_type: *const MftRegisterTypeInfo,
        p_output_type: *const MftRegisterTypeInfo,
        ppp_mft_activate: *mut *mut *mut c_void,
        pnum_mft_activate: *mut u32,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        let hr = unsafe {
            mfplat_mft::mft_enum_ex_with_platform(
                &self.platform,
                guid_category,
                flags,
                p_input_type,
                p_output_type,
                ppp_mft_activate.cast::<*mut *mut MfComObject>(),
                pnum_mft_activate,
            )
        };
        self.record_log(
            MFPLAT_DLL,
            "MFTEnumEx",
            HleCallDisposition::Handled,
            format!("MFTEnumEx(flags=0x{flags:x}) -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// `mfplat.dll!MFTEnum`.
    ///
    /// # Safety
    /// Out pointers must be writable when non-null.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mft_enum(
        &self,
        guid_category: Guid,
        flags: u32,
        p_input_type: *const MftRegisterTypeInfo,
        p_output_type: *const MftRegisterTypeInfo,
        p_attributes: *mut c_void,
        ppclsid_mft: *mut *mut Guid,
        pc_mfts: *mut u32,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        let hr = unsafe {
            mfplat_mft::mft_enum_with_platform(
                guid_category,
                flags,
                p_input_type,
                p_output_type,
                p_attributes.cast::<MfComObject>(),
                ppclsid_mft,
                pc_mfts,
            )
        };
        self.record_log(
            MFPLAT_DLL,
            "MFTEnum",
            HleCallDisposition::Handled,
            format!("MFTEnum(flags=0x{flags:x}) -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// `mfplat.dll!MFCreateFile`.
    ///
    /// # Safety
    /// `pp_byte_stream` must be writable when non-null.
    pub unsafe fn create_file(
        &self,
        access_mode: u32,
        open_mode: u32,
        file_flags: u32,
        pwsz_file_url: *const u16,
        pp_byte_stream: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        let vfs = self.vfs();
        let hr = unsafe {
            mfplat_mft::create_file_with_platform(
                &self.platform,
                vfs.as_deref(),
                access_mode,
                open_mode,
                file_flags,
                pwsz_file_url,
                pp_byte_stream,
            )
        };
        self.record_log(
            MFPLAT_DLL,
            "MFCreateFile",
            HleCallDisposition::Handled,
            format!("MFCreateFile(access={access_mode}, open={open_mode}) -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// `mfreadwrite.dll!MFCreateSinkWriterFromURL`.
    ///
    /// # Safety
    /// `pp_sink_writer` must be writable when non-null.
    pub unsafe fn create_sink_writer_from_url(
        &self,
        pwsz_output_url: *const u16,
        p_byte_stream: *mut c_void,
        p_attributes: *mut c_void,
        pp_sink_writer: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        let vfs = self.vfs();
        let hr = unsafe {
            mfplat_mft::create_sink_writer_from_url_with_platform(
                &self.platform,
                vfs.as_deref(),
                pwsz_output_url,
                p_byte_stream,
                p_attributes.cast::<MfComObject>(),
                pp_sink_writer,
            )
        };
        self.record_log(
            MFREADWRITE_DLL,
            "MFCreateSinkWriterFromURL",
            HleCallDisposition::Handled,
            format!("MFCreateSinkWriterFromURL() -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// `mfreadwrite.dll!MFCreateSinkWriterFromMediaSink`.
    ///
    /// # Safety
    /// `pp_sink_writer` must be writable when non-null.
    pub unsafe fn create_sink_writer_from_media_sink(
        &self,
        p_media_sink: *mut c_void,
        p_attributes: *mut c_void,
        pp_sink_writer: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        let hr = unsafe {
            mfplat_mft::create_sink_writer_from_media_sink_with_platform(
                &self.platform,
                p_media_sink,
                p_attributes.cast::<MfComObject>(),
                pp_sink_writer,
            )
        };
        self.record_log(
            MFREADWRITE_DLL,
            "MFCreateSinkWriterFromMediaSink",
            HleCallDisposition::Handled,
            format!("MFCreateSinkWriterFromMediaSink() -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// Stubbed async result object creation (`MFCreateAsyncResult`).
    pub fn stub_unimpl(&self, symbol: &str, recorder: Option<&FlightRecorder>) -> i32 {
        self.record_log(
            MFPLAT_DLL,
            symbol,
            HleCallDisposition::Stubbed,
            format!("{symbol}() -> E_NOTIMPL (Media Foundation async callback queue not enabled)"),
            recorder,
        );
        E_NOTIMPL
    }
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_mf_startup(version: u32, dw_flags: u32) -> i32 {
    let ctx = default_os_ext();
    ctx.mfplat.startup(version, dw_flags, ctx.recorder())
});

win64_abi_fn!(hle_mf_shutdown() -> i32 {
    let ctx = default_os_ext();
    ctx.mfplat.shutdown(ctx.recorder())
});

win64_abi_fn!(hle_mf_lock_platform() -> i32 {
    let ctx = default_os_ext();
    ctx.mfplat.lock_platform(ctx.recorder())
});

win64_abi_fn!(hle_mf_unlock_platform() -> i32 {
    let ctx = default_os_ext();
    ctx.mfplat.unlock_platform(ctx.recorder())
});

win64_abi_fn!(hle_mf_create_attributes(
    pp_mf_attributes: *mut *mut c_void,
    c_initial_size: u32,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 out-pointer checked by `MfPlatformState::create_attributes`.
    unsafe { ctx.mfplat.create_attributes(pp_mf_attributes, c_initial_size, ctx.recorder()) }
});

win64_abi_fn!(hle_mf_create_media_type(pp_mf_type: *mut *mut c_void) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 out-pointer checked by `MfPlatformState::create_media_type`.
    unsafe { ctx.mfplat.create_media_type(pp_mf_type, ctx.recorder()) }
});

win64_abi_fn!(hle_mf_create_memory_buffer(
    cb_max_length: u32,
    pp_buffer: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 out-pointer checked by `MfPlatformState::create_memory_buffer`.
    unsafe { ctx.mfplat.create_memory_buffer(cb_max_length, pp_buffer, ctx.recorder()) }
});

win64_abi_fn!(hle_mf_create_aligned_memory_buffer(
    cb_max_length: u32,
    cb_alignment: u32,
    pp_buffer: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 out-pointer checked by `MfPlatformState::create_aligned_memory_buffer`.
    unsafe {
        ctx.mfplat
            .create_aligned_memory_buffer(cb_max_length, cb_alignment, pp_buffer, ctx.recorder())
    }
});

win64_abi_fn!(hle_mf_create_sample(pp_sample: *mut *mut c_void) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 out-pointer checked by `MfPlatformState::create_sample`.
    unsafe { ctx.mfplat.create_sample(pp_sample, ctx.recorder()) }
});

win64_abi_fn!(hle_mf_create_async_result(
    _punk_object: *mut c_void,
    _p_callback: *mut c_void,
    _punk_state: *mut c_void,
    pp_async_result: *mut *mut c_void,
) -> i32 {
    if pp_async_result.is_null() || (pp_async_result as usize) < 0x10000 {
        return E_POINTER;
    }
    unsafe { *pp_async_result = std::ptr::null_mut() };
    let ctx = default_os_ext();
    ctx.mfplat.stub_unimpl("MFCreateAsyncResult", ctx.recorder())
});

win64_abi_fn!(hle_mf_create_source_reader_from_url(
    pwsz_url: *const u16,
    p_attributes: *mut c_void,
    pp_source_reader: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Delegates pointer validation to `MfPlatState::create_source_reader_from_url`.
    unsafe {
        ctx.mfplat
            .create_source_reader_from_url(pwsz_url, p_attributes, pp_source_reader, ctx.recorder())
    }
});

win64_abi_fn!(hle_mf_create_source_reader_from_byte_stream(
    p_byte_stream: *mut c_void,
    p_attributes: *mut c_void,
    pp_source_reader: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Delegates pointer validation to `MfPlatState::create_source_reader_from_byte_stream`.
    unsafe {
        ctx.mfplat.create_source_reader_from_byte_stream(
            p_byte_stream,
            p_attributes,
            pp_source_reader,
            ctx.recorder(),
        )
    }
});

win64_abi_fn!(hle_mft_enum_ex(
    guid_category: Guid,
    flags: u32,
    p_input_type: *const MftRegisterTypeInfo,
    p_output_type: *const MftRegisterTypeInfo,
    ppp_mft_activate: *mut *mut *mut c_void,
    pnum_mft_activate: *mut u32,
) -> i32 {
    let ctx = default_os_ext();
    unsafe {
        ctx.mfplat.mft_enum_ex(
            guid_category,
            flags,
            p_input_type,
            p_output_type,
            ppp_mft_activate,
            pnum_mft_activate,
            ctx.recorder(),
        )
    }
});

win64_abi_fn!(hle_mft_enum(
    guid_category: Guid,
    flags: u32,
    p_input_type: *const MftRegisterTypeInfo,
    p_output_type: *const MftRegisterTypeInfo,
    p_attributes: *mut c_void,
    ppclsid_mft: *mut *mut Guid,
    pc_mfts: *mut u32,
) -> i32 {
    let ctx = default_os_ext();
    unsafe {
        ctx.mfplat.mft_enum(
            guid_category,
            flags,
            p_input_type,
            p_output_type,
            p_attributes,
            ppclsid_mft,
            pc_mfts,
            ctx.recorder(),
        )
    }
});

win64_abi_fn!(hle_mf_create_file(
    access_mode: u32,
    open_mode: u32,
    file_flags: u32,
    pwsz_file_url: *const u16,
    pp_byte_stream: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    unsafe {
        ctx.mfplat.create_file(
            access_mode,
            open_mode,
            file_flags,
            pwsz_file_url,
            pp_byte_stream,
            ctx.recorder(),
        )
    }
});

win64_abi_fn!(hle_mf_create_sink_writer_from_url(
    pwsz_output_url: *const u16,
    p_byte_stream: *mut c_void,
    p_attributes: *mut c_void,
    pp_sink_writer: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    unsafe {
        ctx.mfplat.create_sink_writer_from_url(
            pwsz_output_url,
            p_byte_stream,
            p_attributes,
            pp_sink_writer,
            ctx.recorder(),
        )
    }
});

win64_abi_fn!(hle_mf_create_sink_writer_from_media_sink(
    p_media_sink: *mut c_void,
    p_attributes: *mut c_void,
    pp_sink_writer: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    unsafe {
        ctx.mfplat.create_sink_writer_from_media_sink(
            p_media_sink,
            p_attributes,
            pp_sink_writer,
            ctx.recorder(),
        )
    }
});

pub(super) fn lookup_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "MFStartup" => hle_mf_startup as *const () as usize,
        "MFShutdown" => hle_mf_shutdown as *const () as usize,
        "MFLockPlatform" => hle_mf_lock_platform as *const () as usize,
        "MFUnlockPlatform" => hle_mf_unlock_platform as *const () as usize,
        "MFCreateAttributes" => hle_mf_create_attributes as *const () as usize,
        "MFCreateMediaType" => hle_mf_create_media_type as *const () as usize,
        "MFCreateMemoryBuffer" => hle_mf_create_memory_buffer as *const () as usize,
        "MFCreateAlignedMemoryBuffer" => hle_mf_create_aligned_memory_buffer as *const () as usize,
        "MFCreateSample" => hle_mf_create_sample as *const () as usize,
        "MFCreateAsyncResult" => hle_mf_create_async_result as *const () as usize,
        "MFTEnumEx" => hle_mft_enum_ex as *const () as usize,
        "MFTEnum" => hle_mft_enum as *const () as usize,
        "MFCreateFile" => hle_mf_create_file as *const () as usize,
        "MFCreateDXGIDeviceManager" => {
            return crate::mfplat_com::lookup_mfplat_export("MFCreateDXGIDeviceManager");
        }
        _ => return None,
    };
    Some(addr as u64)
}

pub(super) fn lookup_mfreadwrite_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "MFCreateSourceReaderFromURL" => hle_mf_create_source_reader_from_url as *const () as usize,
        "MFCreateSourceReaderFromByteStream" => {
            hle_mf_create_source_reader_from_byte_stream as *const () as usize
        }
        "MFCreateSinkWriterFromURL" => hle_mf_create_sink_writer_from_url as *const () as usize,
        "MFCreateSinkWriterFromMediaSink" => {
            hle_mf_create_sink_writer_from_media_sink as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::S_OK;
    use super::*;
    use crate::d3d12_com::{Guid, E_INVALIDARG, E_OUTOFMEMORY, IID_IUNKNOWN};
    use crate::mfplat_com::{
        IID_IMF_ATTRIBUTES, IID_IMF_MEDIA_BUFFER, IID_IMF_MEDIA_TYPE, IID_IMF_SAMPLE,
        MFSTARTUP_FULL, MF_E_BAD_STARTUP_VERSION, MF_E_UNSUPPORTED_BYTESTREAM_TYPE,
        MF_GLOBAL_TEST_LOCK, MF_MAX_BUFFER_BYTES, MF_MEDIA_TYPE_VIDEO, MF_MT_MAJOR_TYPE,
        MF_VERSION,
    };
    use crate::win64_os_ext::{lookup_win64_os_export, Win64OsExtContext};
    use std::ptr;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    unsafe fn vslot<T: Copy>(obj: *mut c_void, index: usize) -> T {
        let lp_vtbl = *obj.cast::<*const *const c_void>();
        let entry = *lp_vtbl.add(index);
        std::mem::transmute_copy(&entry)
    }

    type FnQi = abi_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32);
    type FnRelease = abi_fn!(fn(*mut c_void) -> u32);
    type FnSetU32 = abi_fn!(fn(*mut c_void, *const Guid, u32) -> i32);
    type FnGetU32 = abi_fn!(fn(*mut c_void, *const Guid, *mut u32) -> i32);
    type FnSetGuid = abi_fn!(fn(*mut c_void, *const Guid, *const Guid) -> i32);
    type FnGetMajor = abi_fn!(fn(*mut c_void, *mut Guid) -> i32);
    type FnBufLock = abi_fn!(fn(*mut c_void, *mut *mut u8, *mut u32, *mut u32) -> i32);
    type FnBufUnlock = abi_fn!(fn(*mut c_void) -> i32);
    type FnBufSetLen = abi_fn!(fn(*mut c_void, u32) -> i32);
    type FnSmpAddBuf = abi_fn!(fn(*mut c_void, *mut c_void) -> i32);
    type FnSmpGetTotLen = abi_fn!(fn(*mut c_void, *mut u32) -> i32);

    #[test]
    fn win64_os_ext_mfplat_round_trip_lifecycle_and_com_objects() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = MF_GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ctx = default_os_ext();
        let initial_objects = ctx.mfplat.active_object_count();

        let mf_startup: abi_fn!(fn(u32, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("mfplat.dll", "MFStartup").unwrap() as usize)
        };
        let mf_shutdown: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("mfplat.dll", "MFShutdown").unwrap() as usize)
        };
        let mf_create_attributes: abi_fn!(fn(*mut *mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfplat.dll", "MFCreateAttributes").unwrap() as usize,
            )
        };
        let mf_create_media_type: abi_fn!(fn(*mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfplat.dll", "MFCreateMediaType").unwrap() as usize,
            )
        };
        let mf_create_sample: abi_fn!(fn(*mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfplat.dll", "MFCreateSample").unwrap() as usize,
            )
        };
        let mf_create_memory_buffer: abi_fn!(fn(u32, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfplat.dll", "MFCreateMemoryBuffer").unwrap() as usize,
            )
        };
        let mf_create_aligned_buffer: abi_fn!(fn(u32, u32, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfplat.dll", "MFCreateAlignedMemoryBuffer").unwrap()
                    as usize,
            )
        };
        let mf_create_reader_url: abi_fn!(fn(*const u16, *mut c_void, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfreadwrite.dll", "MFCreateSourceReaderFromURL").unwrap()
                    as usize,
            )
        };
        let mf_create_reader_stream: abi_fn!(
            fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfreadwrite.dll", "MFCreateSourceReaderFromByteStream")
                    .unwrap() as usize,
            )
        };

        unsafe {
            assert_eq!(mf_startup(0xDEAD_BEEF, 0), MF_E_BAD_STARTUP_VERSION);
            assert_eq!(ctx.mfplat.startup_ref_count(), 0);
            assert_eq!(mf_startup(MF_VERSION, MFSTARTUP_FULL), S_OK);
            assert_eq!(ctx.mfplat.startup_ref_count(), 1);
            assert_eq!(ctx.mfplat.last_version(), MF_VERSION);

            // Null-pointer and invalid-argument safety across all exports.
            assert_eq!(mf_create_attributes(ptr::null_mut(), 4), E_POINTER);
            assert_eq!(mf_create_media_type(ptr::null_mut()), E_POINTER);
            assert_eq!(mf_create_sample(ptr::null_mut()), E_POINTER);
            assert_eq!(mf_create_memory_buffer(64, ptr::null_mut()), E_POINTER);
            assert_eq!(mf_create_aligned_buffer(64, 16, ptr::null_mut()), E_POINTER);
            assert_eq!(
                mf_create_reader_url(ptr::null(), ptr::null_mut(), ptr::null_mut()),
                E_POINTER
            );
            assert_eq!(
                mf_create_reader_stream(ptr::null_mut(), ptr::null_mut(), ptr::null_mut()),
                E_POINTER
            );

            let mut bad_buf = 1usize as *mut c_void;
            assert_eq!(
                mf_create_memory_buffer((MF_MAX_BUFFER_BYTES + 1) as u32, &mut bad_buf),
                E_OUTOFMEMORY
            );
            assert!(bad_buf.is_null());
            bad_buf = 1usize as *mut c_void;
            assert_eq!(
                mf_create_aligned_buffer(128, 777, &mut bad_buf),
                E_INVALIDARG
            );
            assert!(bad_buf.is_null());

            // Real IMFAttributes object.
            let mut attrs = ptr::null_mut();
            assert_eq!(mf_create_attributes(&mut attrs, 4), S_OK);
            assert!(!attrs.is_null());
            let attrs_qi: FnQi = vslot(attrs, 0);
            let attrs_set_u32: FnSetU32 = vslot(attrs, 21);
            let attrs_get_u32: FnGetU32 = vslot(attrs, 7);
            let attrs_rel: FnRelease = vslot(attrs, 2);
            let key = Guid::new(0x1234_5678, 0x9ABC, 0xDEF0, [1, 2, 3, 4, 5, 6, 7, 8]);
            assert_eq!(attrs_set_u32(attrs, &key, 99), S_OK);
            let mut val = 0u32;
            assert_eq!(attrs_get_u32(attrs, &key, &mut val), S_OK);
            assert_eq!(val, 99);
            let mut qi_out = ptr::null_mut();
            assert_eq!(attrs_qi(attrs, &IID_IMF_ATTRIBUTES, &mut qi_out), S_OK);
            assert_eq!(attrs_rel(qi_out), 1);

            // Real IMFMediaType object.
            let mut media_type = ptr::null_mut();
            assert_eq!(mf_create_media_type(&mut media_type), S_OK);
            assert!(!media_type.is_null());
            let mt_qi: FnQi = vslot(media_type, 0);
            let mt_set_guid: FnSetGuid = vslot(media_type, 24);
            let mt_get_major: FnGetMajor = vslot(media_type, 33);
            let mt_rel: FnRelease = vslot(media_type, 2);
            assert_eq!(
                mt_set_guid(media_type, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO),
                S_OK
            );
            let mut major = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(mt_get_major(media_type, &mut major), S_OK);
            assert_eq!(major, MF_MEDIA_TYPE_VIDEO);
            assert_eq!(mt_qi(media_type, &IID_IMF_MEDIA_TYPE, &mut qi_out), S_OK);
            assert_eq!(mt_rel(qi_out), 1);

            // Real IMFSample + IMFMediaBuffer round-trip.
            let mut sample = ptr::null_mut();
            assert_eq!(mf_create_sample(&mut sample), S_OK);
            assert!(!sample.is_null());
            let mut buffer = ptr::null_mut();
            assert_eq!(mf_create_memory_buffer(128, &mut buffer), S_OK);
            assert!(!buffer.is_null());

            let buf_qi: FnQi = vslot(buffer, 0);
            let buf_lock: FnBufLock = vslot(buffer, 3);
            let buf_unlock: FnBufUnlock = vslot(buffer, 4);
            let buf_set_len: FnBufSetLen = vslot(buffer, 6);
            let buf_rel: FnRelease = vslot(buffer, 2);
            assert_eq!(buf_qi(buffer, &IID_IMF_MEDIA_BUFFER, &mut qi_out), S_OK);
            assert_eq!(buf_rel(qi_out), 1);

            let mut data_ptr = ptr::null_mut();
            let mut max_len = 0u32;
            assert_eq!(
                buf_lock(buffer, &mut data_ptr, &mut max_len, ptr::null_mut()),
                S_OK
            );
            assert_eq!(max_len, 128);
            ptr::copy_nonoverlapping([0x10u8, 0x20, 0x30, 0x40].as_ptr(), data_ptr, 4);
            assert_eq!(buf_set_len(buffer, 4), S_OK);
            assert_eq!(buf_unlock(buffer), S_OK);

            let smp_qi: FnQi = vslot(sample, 0);
            let smp_add_buf: FnSmpAddBuf = vslot(sample, 42);
            let smp_tot_len: FnSmpGetTotLen = vslot(sample, 45);
            let smp_rel: FnRelease = vslot(sample, 2);
            assert_eq!(smp_qi(sample, &IID_IMF_SAMPLE, &mut qi_out), S_OK);
            assert_eq!(smp_rel(qi_out), 1);
            assert_eq!(smp_qi(sample, &IID_IUNKNOWN, &mut qi_out), S_OK);
            assert_eq!(smp_rel(qi_out), 1);
            assert_eq!(smp_add_buf(sample, buffer), S_OK);
            let mut total_bytes = 0u32;
            assert_eq!(smp_tot_len(sample, &mut total_bytes), S_OK);
            assert_eq!(total_bytes, 4);

            // Deterministic mfreadwrite.dll Phase 2 source reader stubs.
            let url: Vec<u16> = "vfs://media/clip.mp4\0".encode_utf16().collect();
            let mut reader = 1usize as *mut c_void;
            assert_eq!(
                mf_create_reader_url(url.as_ptr(), attrs, &mut reader),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );
            assert!(reader.is_null());

            let mut dummy_stream = 0u64;
            let mut reader2 = 1usize as *mut c_void;
            assert_eq!(
                mf_create_reader_stream(
                    (&mut dummy_stream as *mut u64).cast(),
                    attrs,
                    &mut reader2
                ),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );
            assert!(reader2.is_null());

            let mut reader3 = 1usize as *mut c_void;
            assert_eq!(
                mf_create_reader_url(ptr::null(), attrs, &mut reader3),
                E_INVALIDARG
            );
            assert!(reader3.is_null());

            // Release all COM objects cleanly.
            assert_eq!(buf_rel(buffer), 1); // still held by sample
            assert_eq!(smp_rel(sample), 0); // drops sample + last ref on buffer
            assert_eq!(mt_rel(media_type), 0);
            assert_eq!(attrs_rel(attrs), 0);
            assert_eq!(ctx.mfplat.active_object_count(), initial_objects);

            assert_eq!(mf_shutdown(), S_OK);
            assert_eq!(ctx.mfplat.startup_ref_count(), 0);
        }
    }

    #[test]
    fn context_reset_and_drop_deterministically_cleanup_leaked_mf_com_objects() {
        let ctx = Win64OsExtContext::new();
        assert_eq!(ctx.mfplat.startup(MF_VERSION, MFSTARTUP_FULL, None), S_OK);
        assert_eq!(ctx.mfplat.lock_platform(None), S_OK);

        unsafe {
            let mut attrs_a = ptr::null_mut();
            let mut attrs_b = ptr::null_mut();
            let mut sample = ptr::null_mut();
            let mut buf = ptr::null_mut();
            assert_eq!(ctx.mfplat.create_attributes(&mut attrs_a, 2, None), S_OK);
            assert_eq!(ctx.mfplat.create_attributes(&mut attrs_b, 2, None), S_OK);
            assert_eq!(ctx.mfplat.create_sample(&mut sample, None), S_OK);
            assert_eq!(ctx.mfplat.create_memory_buffer(64, &mut buf, None), S_OK);
            assert_eq!(ctx.mfplat.active_object_count(), 4);

            // Attach buffer to sample and drop caller ref on buffer, plus create a COM cycle
            // across attributes stores without releasing anything.
            let smp_add_buf: FnSmpAddBuf = vslot(sample, 42);
            let buf_rel: FnRelease = vslot(buf, 2);
            assert_eq!(smp_add_buf(sample, buf), S_OK);
            assert_eq!(buf_rel(buf), 1);

            let set_unk_a: abi_fn!(fn(*mut c_void, *const Guid, *mut c_void) -> i32) =
                vslot(attrs_a, 27);
            let set_unk_b: abi_fn!(fn(*mut c_void, *const Guid, *mut c_void) -> i32) =
                vslot(attrs_b, 27);
            let k = Guid::new(0xAAAA_BBBB, 0x1111, 0x2222, [1; 8]);
            assert_eq!(set_unk_a(attrs_a, &k, attrs_b), S_OK);
            assert_eq!(set_unk_b(attrs_b, &k, attrs_a), S_OK);
        }

        // Explicit reset clears lifecycle counts, logs, and all leaked COM objects.
        ctx.mfplat.reset();
        assert_eq!(ctx.mfplat.startup_ref_count(), 0);
        assert_eq!(ctx.mfplat.platform_lock_count(), 0);
        assert_eq!(ctx.mfplat.last_version(), 0);
        assert_eq!(ctx.mfplat.active_object_count(), 0);
        assert!(ctx.mfplat.recent_logs().is_empty());

        // Allocate again and verify Drop cleans up cleanly as well.
        unsafe {
            let mut mt = ptr::null_mut();
            assert_eq!(ctx.mfplat.create_media_type(&mut mt, None), S_OK);
            assert_eq!(ctx.mfplat.active_object_count(), 1);
        }
        drop(ctx);
    }
}
