//! Pure-Rust Media Foundation (`mfplat.dll`) lifecycle and decoder-stub shims.
//! Returns `S_OK` for platform startup/shutdown/lock lifecycle and `E_NOTIMPL`
//! cleanly (with nulled output pointers and telemetry logging) for unsupported objects.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mfapi/

use super::{default_os_ext, E_NOTIMPL, E_POINTER, S_OK};
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

const MFPLAT_DLL: &str = "mfplat.dll";
const MAX_MF_LOG_ENTRIES: usize = 128;

fn saturating_dec_atomic(counter: &AtomicU32) -> u32 {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        let next = cur.saturating_sub(1);
        match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return next,
            Err(actual) => cur = actual,
        }
    }
}

/// Thread-safe Media Foundation (`mfplat.dll`) lifecycle and stub log state.
#[derive(Debug)]
pub struct MfPlatState {
    startup_refs: AtomicU32,
    platform_locks: AtomicU32,
    last_version: AtomicU32,
    logs: Mutex<VecDeque<String>>,
}

impl Default for MfPlatState {
    fn default() -> Self {
        Self::new()
    }
}

impl MfPlatState {
    /// Creates an isolated Media Foundation lifecycle tracker.
    #[must_use]
    pub fn new() -> Self {
        Self {
            startup_refs: AtomicU32::new(0),
            platform_locks: AtomicU32::new(0),
            last_version: AtomicU32::new(0),
            logs: Mutex::new(VecDeque::new()),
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

    /// Snapshot of recent `mfplat.dll` log messages.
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
        if let Some(rec) = recorder {
            rec.record_hle_call(MFPLAT_DLL, symbol, disposition);
            let mut fields = BTreeMap::new();
            fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
            rec.emit_event(SubsystemDomain::Hle, "hle.mfplat", None, detail, fields);
        }
    }

    /// `MFStartup`.
    pub fn startup(&self, version: u32, flags: u32, recorder: Option<&FlightRecorder>) -> i32 {
        let refs = self.startup_refs.fetch_add(1, Ordering::AcqRel) + 1;
        self.last_version.store(version, Ordering::Release);
        self.record_log(
            "MFStartup",
            HleCallDisposition::Handled,
            format!("MFStartup(version=0x{version:08x}, flags=0x{flags:x}) -> S_OK (refs={refs})"),
            recorder,
        );
        S_OK
    }

    /// `MFShutdown`.
    pub fn shutdown(&self, recorder: Option<&FlightRecorder>) -> i32 {
        let remaining = saturating_dec_atomic(&self.startup_refs);
        self.record_log(
            "MFShutdown",
            HleCallDisposition::Handled,
            format!("MFShutdown() -> S_OK (remaining_refs={remaining})"),
            recorder,
        );
        S_OK
    }

    /// `MFLockPlatform`.
    pub fn lock_platform(&self, recorder: Option<&FlightRecorder>) -> i32 {
        let locks = self.platform_locks.fetch_add(1, Ordering::AcqRel) + 1;
        self.record_log(
            "MFLockPlatform",
            HleCallDisposition::Handled,
            format!("MFLockPlatform() -> S_OK (locks={locks})"),
            recorder,
        );
        S_OK
    }

    /// `MFUnlockPlatform`.
    pub fn unlock_platform(&self, recorder: Option<&FlightRecorder>) -> i32 {
        let remaining = saturating_dec_atomic(&self.platform_locks);
        self.record_log(
            "MFUnlockPlatform",
            HleCallDisposition::Handled,
            format!("MFUnlockPlatform() -> S_OK (remaining_locks={remaining})"),
            recorder,
        );
        S_OK
    }

    /// Stubbed object creation (`MFCreateAttributes`, `MFCreateMediaType`, `MFCreateAsyncResult`).
    pub fn stub_unimpl(&self, symbol: &str, recorder: Option<&FlightRecorder>) -> i32 {
        self.record_log(
            symbol,
            HleCallDisposition::Stubbed,
            format!("{symbol}() -> E_NOTIMPL (Media Foundation decoder pipeline not enabled)"),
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
    _c_initial_size: u32,
) -> i32 {
    if pp_mf_attributes.is_null() || (pp_mf_attributes as usize) < 0x10000 {
        return E_POINTER;
    }
    unsafe { *pp_mf_attributes = std::ptr::null_mut() };
    let ctx = default_os_ext();
    ctx.mfplat.stub_unimpl("MFCreateAttributes", ctx.recorder())
});

win64_abi_fn!(hle_mf_create_media_type(pp_mf_type: *mut *mut c_void) -> i32 {
    if pp_mf_type.is_null() || (pp_mf_type as usize) < 0x10000 {
        return E_POINTER;
    }
    unsafe { *pp_mf_type = std::ptr::null_mut() };
    let ctx = default_os_ext();
    ctx.mfplat.stub_unimpl("MFCreateMediaType", ctx.recorder())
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

pub(super) fn lookup_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "MFStartup" => hle_mf_startup as *const () as usize,
        "MFShutdown" => hle_mf_shutdown as *const () as usize,
        "MFLockPlatform" => hle_mf_lock_platform as *const () as usize,
        "MFUnlockPlatform" => hle_mf_unlock_platform as *const () as usize,
        "MFCreateAttributes" => hle_mf_create_attributes as *const () as usize,
        "MFCreateMediaType" => hle_mf_create_media_type as *const () as usize,
        "MFCreateAsyncResult" => hle_mf_create_async_result as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}
