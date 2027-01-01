//! From-scratch Windows API-Set & Xbox GDK DLL/import classifier and coverage auditor.
// Spec: https://learn.microsoft.com/en-us/windows/win32/apiindex/windows-apisets
// Spec: https://learn.microsoft.com/en-us/gaming/gdk/_content/gc/system/overviews/gdk-dlls

use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use al_loader::{ImportSymbol, Pe64Image};
use std::collections::BTreeMap;

/// Maximum accepted DLL name length for import classification and ordinal resolution.
const MAX_DLL_NAME_LEN: usize = 512;
/// Maximum accepted symbol name length for import classification.
const MAX_SYMBOL_NAME_LEN: usize = 4_096;
/// Maximum number of DLL import descriptors audited in a single `audit_imports` call.
const MAX_AUDIT_DLLS: usize = 4_096;
/// Maximum number of imported symbols audited per DLL descriptor.
const MAX_AUDIT_SYMBOLS_PER_DLL: usize = 65_536;
/// Maximum number of unsupported symbol names stored per DLL in `DllImportAudit`.
const MAX_UNSUPPORTED_SYMBOLS_PER_DLL: usize = 1_024;

fn truncate_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Disposition assigned to every PE32+ imported symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImportResolution {
    /// Standard Windows Win32 / UCRT / API-Set contract forwarded to native host OS or Wine.
    NativeHostForward,
    /// Implemented directly in AnotherLayer HLE runtime shims.
    HleImplemented,
    /// Deterministic stub (safe no-op / default value) for non-fatal services.
    HleStubbed,
    /// Unmapped import not yet implemented or stubbed.
    Unsupported,
}

impl ImportResolution {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeHostForward => "native_forward",
            Self::HleImplemented => "hle_implemented",
            Self::HleStubbed => "hle_stubbed",
            Self::Unsupported => "unsupported",
        }
    }

    /// Maps import classification to `FlightRecorder`'s `HleCallDisposition`.
    #[must_use]
    pub const fn to_hle_disposition(self) -> HleCallDisposition {
        match self {
            Self::NativeHostForward | Self::HleImplemented => HleCallDisposition::Handled,
            Self::HleStubbed => HleCallDisposition::Stubbed,
            Self::Unsupported => HleCallDisposition::Unhandled,
        }
    }
}

/// Per-DLL import coverage breakdown for a PE32+ binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DllImportAudit {
    pub dll_name: String,
    pub total: u64,
    pub native_forward: u64,
    pub hle_implemented: u64,
    pub hle_stubbed: u64,
    pub unsupported: u64,
    pub unsupported_symbols: Vec<String>,
}

/// Complete PE32+ import coverage audit summary.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ImportAuditReport {
    pub dll_count: usize,
    pub total_imports: u64,
    pub native_forward: u64,
    pub hle_implemented: u64,
    pub hle_stubbed: u64,
    pub unsupported: u64,
    pub per_dll: Vec<DllImportAudit>,
}

impl ImportAuditReport {
    /// Percentage of total imports handled (`native_forward + hle_implemented`) or stubbed.
    #[must_use]
    pub fn covered_ratio(&self) -> f64 {
        if self.total_imports == 0 {
            return 1.0;
        }
        let covered = self
            .native_forward
            .saturating_add(self.hle_implemented)
            .saturating_add(self.hle_stubbed)
            .min(self.total_imports);
        ((covered as f64) / (self.total_imports as f64)).clamp(0.0, 1.0)
    }
}

/// Resolves well-known PE32+ ordinal-only imports (such as `GameInput.dll` `#1` -> `GameInputCreate`
/// and standard public Windows Sockets `WS2_32.dll` `#1`..`#151` ordinals) into their canonical
/// Win32/GDK symbol names.
// Spec: https://learn.microsoft.com/en-us/windows/win32/winsock/windows-sockets-start-page-2
#[must_use]
pub fn resolve_ordinal_symbol(dll_name: &str, ordinal: u16) -> Option<&'static str> {
    if ordinal == 0 {
        return None;
    }
    let trimmed = dll_name.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_DLL_NAME_LEN || trimmed.contains('\0') {
        return None;
    }
    let dll_lower = trimmed.to_ascii_lowercase();
    let module_stem = dll_lower.strip_suffix(".dll").unwrap_or(&dll_lower);
    match (module_stem, ordinal) {
        ("gameinput", 1) => Some("GameInputCreate"),
        ("ws2_32" | "wsock32", 1) => Some("accept"),
        ("ws2_32" | "wsock32", 2) => Some("bind"),
        ("ws2_32" | "wsock32", 3) => Some("closesocket"),
        ("ws2_32" | "wsock32", 4) => Some("connect"),
        ("ws2_32" | "wsock32", 5) => Some("getpeername"),
        ("ws2_32" | "wsock32", 6) => Some("getsockname"),
        ("ws2_32" | "wsock32", 7) => Some("getsockopt"),
        ("ws2_32" | "wsock32", 8) => Some("htonl"),
        ("ws2_32" | "wsock32", 9) => Some("htons"),
        ("ws2_32" | "wsock32", 10) => Some("ioctlsocket"),
        ("ws2_32" | "wsock32", 11) => Some("inet_addr"),
        ("ws2_32" | "wsock32", 12) => Some("inet_ntoa"),
        ("ws2_32" | "wsock32", 13) => Some("listen"),
        ("ws2_32" | "wsock32", 14) => Some("ntohl"),
        ("ws2_32" | "wsock32", 15) => Some("ntohs"),
        ("ws2_32" | "wsock32", 16) => Some("recv"),
        ("ws2_32" | "wsock32", 17) => Some("recvfrom"),
        ("ws2_32" | "wsock32", 18) => Some("select"),
        ("ws2_32" | "wsock32", 19) => Some("send"),
        ("ws2_32" | "wsock32", 20) => Some("sendto"),
        ("ws2_32" | "wsock32", 21) => Some("setsockopt"),
        ("ws2_32" | "wsock32", 22) => Some("shutdown"),
        ("ws2_32" | "wsock32", 23) => Some("socket"),
        ("ws2_32" | "wsock32", 51) => Some("gethostbyaddr"),
        ("ws2_32" | "wsock32", 52) => Some("gethostbyname"),
        ("ws2_32" | "wsock32", 53) => Some("getprotobyname"),
        ("ws2_32" | "wsock32", 54) => Some("getprotobynumber"),
        ("ws2_32" | "wsock32", 55) => Some("getservbyname"),
        ("ws2_32" | "wsock32", 56) => Some("getservbyport"),
        ("ws2_32" | "wsock32", 57) => Some("gethostname"),
        ("ws2_32" | "wsock32", 111) => Some("WSAGetLastError"),
        ("ws2_32" | "wsock32", 112) => Some("WSASetLastError"),
        ("ws2_32" | "wsock32", 115) => Some("WSAStartup"),
        ("ws2_32" | "wsock32", 116) => Some("WSACleanup"),
        ("ws2_32" | "wsock32", 151) => Some("__WSAFDIsSet"),
        ("uxtheme", 104) => Some("RefreshImmersiveColorPolicyState"),
        ("uxtheme", 132) => Some("ShouldAppsUseDarkMode"),
        ("uxtheme", 133) => Some("AllowDarkModeForWindow"),
        ("uxtheme", 135) => Some("SetPreferredAppMode"),
        ("uxtheme", 136) => Some("FlushMenuThemes"),
        ("oleaut32", 2) => Some("SysAllocString"),
        ("oleaut32", 4) => Some("SysAllocStringLen"),
        ("oleaut32", 6) => Some("SysFreeString"),
        ("oleaut32", 7) => Some("SysStringLen"),
        ("oleaut32", 8) => Some("VariantInit"),
        ("oleaut32", 9) => Some("VariantClear"),
        ("oleaut32", 10) => Some("VariantCopy"),
        ("oleaut32", 16) => Some("SafeArrayDestroy"),
        ("oleaut32", 17) => Some("SafeArrayGetDim"),
        ("oleaut32", 18) => Some("SafeArrayGetElemsize"),
        ("oleaut32", 19) => Some("SafeArrayGetUBound"),
        ("oleaut32", 20) => Some("SafeArrayGetLBound"),
        ("oleaut32", 23) => Some("SafeArrayAccessData"),
        ("oleaut32", 24) => Some("SafeArrayUnaccessData"),
        ("oleaut32", 37) => Some("SafeArrayAllocData"),
        ("oleaut32", 41) => Some("SafeArrayAllocDescriptorEx"),
        ("oleaut32", 44) => Some("SafeArraySetRecordInfo"),
        ("oleaut32", 77) => Some("SafeArrayGetVartype"),
        ("oleaut32", 94) => Some("VarDateFromStr"),
        ("oleaut32", 147) => Some("VariantChangeTypeEx"),
        ("oleaut32", 149) => Some("SysStringByteLen"),
        ("oleaut32", 150) => Some("SysAllocStringByteLen"),
        ("oleaut32", 162) => Some("LoadRegTypeLib"),
        ("oleaut32", 164) => Some("QueryPathOfRegTypeLib"),
        ("oleaut32", 183) => Some("LoadTypeLibEx"),
        ("oleaut32", 185) => Some("VariantTimeToSystemTime"),
        ("oleaut32", 228) => Some("VarCyFromDec"),
        ("oleaut32", 323) => Some("GetRecordInfoFromTypeInfo"),
        ("oleaut32", 418) => Some("OleLoadPicture"),
        ("xaudio2_9redist", 1) => Some("XAudio2Create"),
        ("d2d1", 1) => Some("D2D1CreateFactory"),
        ("aclui", 1) => Some("CreateSecurityPage"),
        ("comctl32", 2) => Some("MenuHelp"),
        ("comctl32", 4) => Some("GetEffectiveClientRect"),
        ("comctl32", 6) => Some("CreateStatusWindowA"),
        ("comctl32", 8) => Some("CreateMappedBitmap"),
        ("comctl32", 17) => Some("InitCommonControls"),
        ("comctl32", 345) => Some("TaskDialogIndirect"),
        ("comctl32", 381) => Some("LoadIconWithScaleDown"),
        ("comctl32", 410) => Some("SetWindowSubclass"),
        ("comctl32", 411) => Some("GetWindowSubclass"),
        ("comctl32", 412) => Some("RemoveWindowSubclass"),
        ("comctl32", 413) => Some("DefSubclassProc"),
        ("shell32", 42) => Some("IsLFNDriveW"),
        ("shell32", 66) => Some("IsNetDrive"),
        ("shell32", 152) => Some("ILGetSize"),
        ("shell32", 155) => Some("ILFree"),
        ("shell32", 180) => Some("SHGetNewLinkInfoW"),
        ("shell32", 190) => Some("ILCreateFromPathW"),
        ("shlwapi", 157) => Some("StrCmpICA"),
        ("shlwapi", 176) => Some("IUnknown_QueryService"),
        _ => None,
    }
}

fn parse_strict_ordinal(raw: &str) -> Option<u16> {
    let digits = raw.trim();
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u16>().ok().filter(|&ord| ord > 0)
}

/// Normalizes a dispatch symbol name, mapping `#<ord>` or `<dll>#<ord>` ordinal strings
/// into canonical symbol names when known (e.g. `gameinput.dll` + `#1` -> `GameInputCreate`).
#[must_use]
pub fn resolve_import_symbol_name<'a>(dll_name: &str, symbol: &'a str) -> &'a str {
    if symbol.len() > MAX_SYMBOL_NAME_LEN || symbol.contains('\0') {
        return symbol;
    }
    if let Some(ord_str) = symbol.strip_prefix('#') {
        if let Some(ord) = parse_strict_ordinal(ord_str) {
            if let Some(resolved) = resolve_ordinal_symbol(dll_name, ord) {
                return resolved;
            }
        }
    } else if let Some((prefix, ord_str)) = symbol.split_once('#') {
        if let Some(ord) = parse_strict_ordinal(ord_str) {
            if let Some(resolved) = resolve_ordinal_symbol(prefix, ord) {
                return resolved;
            }
        }
    }
    symbol
}

/// Classifies a single PE32+ import `(dll_name, symbol)` cleanly using public API-Set,
/// Win32, DirectX, and Xbox GDK module/symbol rules.
// Spec: https://learn.microsoft.com/en-us/windows/win32/apiindex/windows-apisets
#[must_use]
pub fn classify_import(dll_name: &str, symbol: &ImportSymbol) -> ImportResolution {
    let trimmed_dll = dll_name.trim();
    if trimmed_dll.is_empty() || trimmed_dll.len() > MAX_DLL_NAME_LEN || trimmed_dll.contains('\0')
    {
        return ImportResolution::Unsupported;
    }
    let dll_lower = trimmed_dll.to_ascii_lowercase();
    let module_stem = dll_lower.strip_suffix(".dll").unwrap_or(&dll_lower);

    let sym_name = match symbol {
        ImportSymbol::ByName { name, .. } => {
            if name.is_empty() || name.len() > MAX_SYMBOL_NAME_LEN || name.contains('\0') {
                return ImportResolution::Unsupported;
            }
            Some(name.as_str())
        }
        ImportSymbol::ByOrdinal(ord) => resolve_ordinal_symbol(trimmed_dll, *ord),
    };

    // 1. Symbol-specific HLE hooks take precedence across Win32/API-Set/GDK modules.
    if let Some(name) = sym_name {
        if let Some(res) = classify_known_symbol(module_stem, name) {
            return res;
        }
    }

    // 2. Windows API-Set contracts (`api-ms-win-core-*`, `api-ms-win-crt-*`, `ext-ms-win-*`).
    if is_native_win_apiset(module_stem) || is_native_win32_dll(module_stem) {
        return ImportResolution::NativeHostForward;
    }

    // 3. Xbox GDK & DirectX runtime DLL fallback classification.
    if is_gdk_or_dx_dll(module_stem) {
        if let Some(name) = sym_name {
            return classify_gdk_symbol_by_prefix(module_stem, name);
        }
        return ImportResolution::Unsupported;
    }

    ImportResolution::Unsupported
}

fn classify_known_symbol(module_stem: &str, name: &str) -> Option<ImportResolution> {
    // Core Win32 memory/TLS/timing hooks implemented in AnotherLayer HLE runtime.
    if is_native_win_apiset(module_stem) || is_native_win32_dll(module_stem) {
        match name {
            "VirtualAlloc"
            | "VirtualAlloc2"
            | "VirtualFree"
            | "VirtualProtect"
            | "VirtualQuery"
            | "CreateFileMapping2"
            | "CreateFileMappingFromApp"
            | "MapViewOfFile3"
            | "MapViewOfFileFromApp"
            | "UnmapViewOfFile"
            | "UnmapViewOfFile2"
            | "HeapCreate"
            | "HeapAlloc"
            | "HeapReAlloc"
            | "HeapFree"
            | "HeapDestroy"
            | "TlsAlloc"
            | "TlsFree"
            | "TlsGetValue"
            | "TlsSetValue"
            | "FlsAlloc"
            | "FlsFree"
            | "FlsGetValue"
            | "FlsSetValue"
            | "CreateWaitableTimerW"
            | "CreateWaitableTimerExW"
            | "SetWaitableTimer"
            | "SetWaitableTimerEx"
            | "CancelWaitableTimer"
            | "AddVectoredExceptionHandler"
            | "RemoveVectoredExceptionHandler"
            | "RaiseException"
            | "QueryPerformanceCounter"
            | "QueryPerformanceFrequency"
            | "GetTickCount64"
            | "CreateFileW"
            | "CreateFileA"
            | "ReadFile"
            | "ReadFileEx"
            | "ReadFileOverlapped"
            | "CreateIoCompletionPort"
            | "GetQueuedCompletionStatus"
            | "GetQueuedCompletionStatusEx"
            | "PostQueuedCompletionStatus"
            | "CancelIo"
            | "CancelIoEx"
            | "GetOverlappedResult"
            | "GetFileSizeEx"
            | "SetFilePointerEx"
            | "CloseHandle"
            | "CreateThread"
            | "SetThreadDescription"
            | "GetThreadDescription"
            | "SwitchToThread"
            | "ConvertThreadToFiber"
            | "ConvertThreadToFiberEx"
            | "ConvertFiberToThread"
            | "CreateFiber"
            | "CreateFiberEx"
            | "SwitchToFiber"
            | "DeleteFiber"
            | "GetCurrentFiber"
            | "GetFiberData"
            | "WaitForSingleObject"
            | "WaitForMultipleObjects"
            | "InitializeSRWLock"
            | "AcquireSRWLockExclusive"
            | "ReleaseSRWLockExclusive"
            | "AcquireSRWLockShared"
            | "ReleaseSRWLockShared"
            | "TryAcquireSRWLockExclusive"
            | "TryAcquireSRWLockShared"
            | "InitializeConditionVariable"
            | "SleepConditionVariableSRW"
            | "SleepConditionVariableCS"
            | "WakeConditionVariable"
            | "WakeAllConditionVariable"
            | "InitializeCriticalSection"
            | "InitializeCriticalSectionAndSpinCount"
            | "InitializeCriticalSectionEx"
            | "EnterCriticalSection"
            | "TryEnterCriticalSection"
            | "LeaveCriticalSection"
            | "DeleteCriticalSection"
            | "InitOnceInitialize"
            | "InitOnceBeginInitialize"
            | "InitOnceComplete"
            | "InitOnceExecuteOnce"
            | "WaitOnAddress"
            | "WakeByAddressSingle"
            | "WakeByAddressAll"
            | "CreateEventW"
            | "CreateMutexA"
            | "CreateMutexW"
            | "CreateMutexExA"
            | "CreateMutexExW"
            | "OpenMutexA"
            | "OpenMutexW"
            | "ReleaseMutex"
            | "InitializeSListHead"
            | "InterlockedPushEntrySList"
            | "InterlockedPopEntrySList"
            | "InterlockedFlushSList"
            | "QueryDepthSList"
            | "RtlInitializeSListHead"
            | "RtlInterlockedPushEntrySList"
            | "RtlInterlockedPopEntrySList"
            | "RtlInterlockedFlushSList"
            | "RtlQueryDepthSList"
            | "lstrlenA"
            | "lstrlenW"
            | "SetEvent"
            | "ResetEvent"
            | "CreateSemaphoreW"
            | "ReleaseSemaphore"
            | "LoadLibraryA"
            | "LoadLibraryW"
            | "LoadLibraryExA"
            | "LoadLibraryExW"
            | "GetModuleHandleA"
            | "GetModuleHandleW"
            | "GetProcAddress"
            | "FreeLibrary"
            | "GetModuleFileNameA"
            | "GetModuleFileNameW"
            | "FlushInstructionCache"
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
            | "GetCurrentProcessId"
            | "GetCurrentProcess"
            | "GetCurrentThread"
            | "GetLastError"
            | "SetLastError"
            | "FindFirstFileA"
            | "FindFirstFileW"
            | "FindNextFileA"
            | "FindNextFileW"
            | "FindClose"
            | "GetFileAttributesExA"
            | "GetFileAttributesExW"
            | "GetFileAttributesW"
            | "BCryptGenRandom"
            | "RtlLookupFunctionEntry"
            | "__current_exception"
            | "__current_exception_context"
            | "__CxxFrameHandler3"
            | "__CxxFrameHandler4"
            | "_CxxThrowException" => return Some(ImportResolution::HleImplemented),
            "SetProcessDPIAware" | "SetProcessDpiAwarenessContext" => {
                return Some(ImportResolution::HleStubbed)
            }
            "XInputGetState"
            | "XInputSetState"
            | "XInputGetCapabilities"
            | "GameInputCreate"
            | "GameInputGetCurrentReading"
            | "CreateWindowExA"
            | "CreateWindowExW"
            | "ShowWindow"
            | "DestroyWindow"
            | "PeekMessageA"
            | "PeekMessageW"
            | "TranslateMessage"
            | "DispatchMessageA"
            | "PostQuitMessage"
            | "XAudio2Create"
            | "WSAStartup"
            | "WSACleanup"
            | "WSAGetLastError"
            | "WSASetLastError"
            | "socket"
            | "closesocket"
            | "bind"
            | "connect"
            | "listen"
            | "accept"
            | "WSAAccept"
            | "getpeername"
            | "getsockname"
            | "getsockopt"
            | "setsockopt"
            | "ioctlsocket"
            | "select"
            | "send"
            | "recv"
            | "sendto"
            | "recvfrom"
            | "shutdown"
            | "htonl"
            | "htons"
            | "ntohl"
            | "ntohs"
            | "inet_addr"
            | "inet_ntoa"
            | "gethostbyaddr"
            | "gethostbyname"
            | "gethostname"
            | "__WSAFDIsSet"
            | "getaddrinfo"
            | "freeaddrinfo" => return Some(ImportResolution::HleImplemented),
            _ => {
                if let Some(res) = crate::win64_os_ext::classify_win64_os_symbol(module_stem, name)
                {
                    return Some(res);
                }
            }
        }
    }

    if let Some(res) = crate::win64_os_ext::classify_win64_os_symbol(module_stem, name) {
        return Some(res);
    }

    // D3DCompiler HLSL -> DXBC HLE symbols
    if matches!(
        module_stem,
        "d3dcompiler_47" | "d3dcompiler_46" | "d3dcompiler_43" | "d3dcompiler"
    ) {
        return Some(match name {
            "D3DCompile"
            | "D3DCompile2"
            | "D3DCompileFromFile"
            | "D3DCreateBlob"
            | "D3DGetBlobPart"
            | "D3DGetInputSignatureBlob"
            | "D3DGetOutputSignatureBlob"
            | "D3DGetInputAndOutputSignatureBlob"
            | "D3DStripShader"
            | "D3DReflect" => ImportResolution::HleImplemented,
            _ if name.starts_with("D3D") => ImportResolution::HleStubbed,
            _ => ImportResolution::Unsupported,
        });
    }

    // DXGI bootstrap symbols
    if module_stem == "dxgi" {
        return Some(match name {
            "CreateDXGIFactory"
            | "CreateDXGIFactory1"
            | "CreateDXGIFactory2"
            | "DXGIDeclareAdapterRemovalSupport"
            | "DXGIGetDebugInterface1" => ImportResolution::HleImplemented,
            _ if name.starts_with("DXGI") => ImportResolution::HleStubbed,
            _ => ImportResolution::Unsupported,
        });
    }

    // D3D12 / Xbox D3D12 bootstrap symbols
    if matches!(module_stem, "d3d12" | "d3d12core" | "d3d12_x" | "d3d12_xs") {
        return Some(match name {
            "D3D12CreateDevice"
            | "D3D12CreateDeviceX"
            | "D3D12XboxCreateDevice"
            | "D3D12CreateCommandQueue"
            | "D3D12CreateFence"
            | "D3D12GetInterface"
            | "D3D12GetDebugInterface"
            | "D3D12SerializeRootSignature"
            | "D3D12SerializeVersionedRootSignature"
            | "D3D12CreateRootSignatureDeserializer"
            | "D3D12CreateVersionedRootSignatureDeserializer"
            | "D3D12EnableExperimentalFeatures" => ImportResolution::HleImplemented,
            _ if name.starts_with("D3D12") => ImportResolution::HleStubbed,
            _ => ImportResolution::Unsupported,
        });
    }

    // D3D11On12 / Direct2D / DirectWrite UI composition bootstrap symbols
    if module_stem == "d3d11" && name == "D3D11On12CreateDevice" {
        return Some(ImportResolution::HleImplemented);
    }
    if module_stem == "d2d1" && name == "D2D1CreateFactory" {
        return Some(ImportResolution::HleImplemented);
    }
    if module_stem == "dwrite" && name == "DWriteCreateFactory" {
        return Some(ImportResolution::HleImplemented);
    }

    // OpenGL WGL bootstrap symbols (stubbed cleanly when non-GL backends are active)
    if module_stem == "opengl32" {
        return Some(match name {
            "wglCreateContext"
            | "wglDeleteContext"
            | "wglGetCurrentContext"
            | "wglGetProcAddress"
            | "wglMakeCurrent" => ImportResolution::HleStubbed,
            _ if name.starts_with("wgl") || name.starts_with("gl") => ImportResolution::HleStubbed,
            _ => ImportResolution::Unsupported,
        });
    }

    // DirectStorage bootstrap symbols
    if matches!(
        module_stem,
        "dstorage" | "dstoragecore" | "dstorage_x" | "dstorage_xs"
    ) {
        return Some(match name {
            "DStorageGetFactory"
            | "DStorageCreateCompressionCodec"
            | "DStorageSetConfiguration"
            | "DStorageSetConfiguration1" => ImportResolution::HleImplemented,
            _ if name.starts_with("DStorage") => ImportResolution::HleStubbed,
            _ => ImportResolution::Unsupported,
        });
    }

    // XboxBvhBuilder (supports both unmangled and MSVC C++ mangled exports)
    if module_stem == "xboxbvhbuilder" {
        let is_bvh = name.contains("XboxBvhBuilder")
            || matches!(
                name,
                "GetRaytracingAccelerationStructurePrebuildInfo"
                    | "BuildRaytracingAccelerationStructureBatched2X"
                    | "RehydrateRaytracingAccelerationStructureBatched2X"
                    | "CopyRaytracingAccelerationStructure"
                    | "Set64BitMortonCodes"
            );
        return Some(if is_bvh {
            ImportResolution::HleImplemented
        } else {
            ImportResolution::Unsupported
        });
    }

    // XG texture layout & swizzle computer (`xg_xs.dll`)
    if matches!(module_stem, "xg_xs" | "xg_x" | "xg") {
        return Some(
            if matches!(name, "XGCreateTextureComputer" | "XGSuggestSwizzleMode")
                || name.starts_with("XG")
            {
                ImportResolution::HleImplemented
            } else {
                ImportResolution::Unsupported
            },
        );
    }

    // AMD FidelityFX Loader (`amd_fidelityfx_loader_xbox.dll`)
    if module_stem.starts_with("amd_fidelityfx") {
        return Some(
            if matches!(
                name,
                "ffxCreateContext" | "ffxDestroyContext" | "ffxDispatch" | "ffxQuery"
            ) || name.starts_with("ffx")
            {
                ImportResolution::HleImplemented
            } else {
                ImportResolution::Unsupported
            },
        );
    }

    // Xbox Audio Coprocessor / ACP HAL / DSP (`AcpHal.dll`, `xapu.dll`, `chad.dll`)
    if matches!(module_stem, "acphal" | "xapu" | "chad") {
        let implemented = matches!(
            name,
            "AcpHalCreate"
                | "AcpHalAllocateShapeContexts"
                | "AcpHalReleaseShapeContexts"
                | "ApuCreateHeap"
                | "ApuAlloc"
                | "ApuFree"
                | "ApuIsVirtualAddressValid"
                | "ApuMapVirtualAddress"
                | "ApuMapApuAddress"
                | "XApuConnect"
                | "XApuEnqueueCommand"
                | "XApuGetResultCount"
                | "XApuDequeueResult"
                | "XApuDisconnect"
                | "XDspConnectWithMaximumStreamLimit"
                | "XDspActivate"
                | "XDspSubmitCommand"
                | "XDspDeactivate"
                | "XDspDisconnect"
        ) || name.starts_with("AcpHal")
            || name.starts_with("Apu")
            || name.starts_with("XApu")
            || name.starts_with("XDsp");
        return Some(if implemented {
            ImportResolution::HleImplemented
        } else {
            ImportResolution::Unsupported
        });
    }

    // Bink2 Scarlett video bridge (`Bink2Scarlett.dll`)
    if module_stem.starts_with("bink2") {
        let implemented = matches!(
            name,
            "BinkOpen"
                | "BinkOpenWithOptions"
                | "BinkClose"
                | "BinkDoFrame"
                | "BinkDoFrameAsyncMulti"
                | "BinkDoFrameAsyncWait"
                | "BinkGetFrameBuffersInfo"
                | "BinkRegisterFrameBuffers"
                | "BinkGetKeyFrame"
                | "BinkGetPlatformInfo"
                | "BinkGoto"
                | "BinkNextFrame"
                | "BinkPause"
                | "BinkSetMemory"
                | "BinkSetOSFileCallbacks"
                | "BinkSetSoundSystem"
                | "BinkSetVolume"
                | "BinkSetWillLoop"
                | "BinkShouldSkip"
                | "BinkStartAsyncThread"
                | "BinkRequestStopAsyncThreadsMulti"
                | "BinkWaitStopAsyncThreadsMulti"
                | "BinkWait"
                | "BinkFreeGlobals"
        ) || name.starts_with("Bink");
        return Some(if implemented {
            ImportResolution::HleImplemented
        } else {
            ImportResolution::Unsupported
        });
    }

    // GDK core implemented bootstrap symbols
    match name {
        "XGameRuntimeInitialize"
        | "XGameRuntimeUninitialize"
        | "XMemAlloc"
        | "XMemAllocDefault"
        | "XMemFree"
        | "XMemFreeDefault"
        | "XMemAllocWithAttributes"
        | "XMemGetAllocationSize"
        | "XMemSetAllocationHooks"
        | "XMemQueryTitleMemory"
        | "XMemGetVirtualMemoryInfo"
        | "XSystemGetDeviceType"
        | "XSystemGetConsoleId"
        | "XSystemGetXboxLiveSandboxId"
        | "XSystemGetAppSpecificDeviceId"
        | "XSystemGetRuntimeInfo"
        | "XSystemGetAnalyticsInfo"
        | "XSystemIsHandleValid"
        | "XAsyncBegin"
        | "XAsyncSchedule"
        | "XAsyncComplete"
        | "XAsyncGetStatus"
        | "XAsyncGetResult"
        | "XAsyncGetResultSize"
        | "XAsyncCancel"
        | "XAsyncRun"
        | "XTaskQueueCreate"
        | "XTaskQueueCreateComposite"
        | "XTaskQueueCloseHandle"
        | "XTaskQueueDispatch"
        | "XTaskQueueSubmitCallback"
        | "XTaskQueueSubmitDelayedCallback"
        | "XTaskQueueTerminate"
        | "XTaskQueueGetCurrentProcessTaskQueue"
        | "XTaskQueueSetCurrentProcessTaskQueue"
        | "XUserGetId"
        | "XGameSaveInitializeProvider"
        | "XGameSaveCreateContainer"
        | "XGameSaveWriteBlobData"
        | "XGameSaveReadBlobData"
        | "XGameSaveDeleteBlob"
        | "XGameSaveCloseContainer"
        | "XGameSaveCloseProvider" => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

fn classify_gdk_symbol_by_prefix(module_stem: &str, name: &str) -> ImportResolution {
    if name.starts_with("XMem")
        || name.starts_with("XSystem")
        || name.starts_with("XAsync")
        || name.starts_with("XTaskQueue")
        || name.starts_with("D3D12")
        || name.starts_with("DStorage")
    {
        return ImportResolution::HleImplemented;
    }
    if name.starts_with("XUser")
        || name.starts_with("XGame")
        || name.starts_with("XThreadAssert")
        || name.starts_with("XStore")
        || name.starts_with("XPackage")
        || name.starts_with("XLaunch")
        || name.starts_with("XNetworking")
        || name.starts_with("XPersistent")
        || name.starts_with("Xbl")
        || name.starts_with("HC")
        || name.starts_with("PIX")
        || is_microsoft_pix_dll(module_stem)
        || module_stem.starts_with("libhttpclient")
    {
        return ImportResolution::HleStubbed;
    }
    ImportResolution::Unsupported
}

fn is_native_win_apiset(module_stem: &str) -> bool {
    al_loader::is_api_set_name(module_stem)
}

fn is_native_win32_dll(module_stem: &str) -> bool {
    matches!(
        module_stem,
        "kernel32"
            | "kernelbase"
            | "ntdll"
            | "ucrtbase"
            | "msvcrt"
            | "vcruntime140"
            | "vcruntime140_1"
            | "msvcp140"
            | "msvcp140_1"
            | "msvcp140_2"
            | "concrt140"
            | "advapi32"
            | "user32"
            | "gdi32"
            | "ole32"
            | "oleaut32"
            | "combase"
            | "rpcrt4"
            | "shell32"
            | "shlwapi"
            | "ws2_32"
            | "wsock32"
            | "iphlpapi"
            | "winhttp"
            | "bcrypt"
            | "bcryptprimitives"
            | "ncrypt"
            | "crypt32"
            | "secur32"
            | "winmm"
            | "mmdevapi"
            | "avrt"
            | "dbghelp"
            | "version"
            | "userenv"
            | "setupapi"
            | "hid"
            | "xinput1_3"
            | "xinput1_4"
            | "xinput9_1_0"
            | "xaudio2_9"
            | "xaudio2_9redist"
            | "powrprof"
            | "wtsapi32"
            | "imm32"
            | "dwmapi"
            | "uxtheme"
            | "psapi"
            | "shcore"
            | "cfgmgr32"
            | "propsys"
            | "dxcompiler"
            | "d3dcompiler_47"
            | "d3dcompiler_46"
            | "d3dcompiler_43"
            | "mfplat"
            | "mfreadwrite"
            | "windowscodecs"
            | "gameinput"
    )
}

fn is_microsoft_pix_dll(module_stem: &str) -> bool {
    matches!(module_stem, "pix" | "pix32" | "pix64")
        || module_stem.starts_with("pixeventruntime")
        || module_stem.starts_with("winpix")
}

fn is_gdk_or_dx_dll(module_stem: &str) -> bool {
    module_stem == "xgameruntime"
        || module_stem.starts_with("xgameruntime")
        || module_stem == "xcrdapi"
        || module_stem.starts_with("libhttpclient")
        || module_stem.starts_with("xmem")
        || module_stem.starts_with("xuser")
        || module_stem.starts_with("xasync")
        || module_stem.starts_with("xsystem")
        || module_stem.starts_with("xthreadassert")
        || module_stem.starts_with("xsapi")
        || module_stem.starts_with("d3d12")
        || module_stem == "dxgi"
        || module_stem.starts_with("dstorage")
        || is_microsoft_pix_dll(module_stem)
        || module_stem == "kernelx"
        || module_stem == "xboxbvhbuilder"
        || matches!(module_stem, "xg_xs" | "xg_x" | "xg")
        || module_stem.starts_with("amd_fidelityfx")
        || matches!(module_stem, "acphal" | "xapu" | "chad")
        || module_stem.starts_with("bink2")
}

/// Audits every import in `pe`, categorizing each symbol, recording per-symbol and per-DLL
/// telemetry into `recorder` with `rows_lost == 0`, and returning a complete breakdown.
pub fn audit_imports(pe: &Pe64Image, recorder: &mut FlightRecorder) -> ImportAuditReport {
    let total_dlls = pe
        .imports
        .len()
        .saturating_add(pe.delay_imports.len())
        .min(MAX_AUDIT_DLLS);
    let mut report = ImportAuditReport {
        dll_count: total_dlls,
        ..ImportAuditReport::default()
    };

    let dll_iter = pe
        .imports
        .iter()
        .map(|d| (d.dll_name.as_str(), d.symbols.as_slice()))
        .chain(
            pe.delay_imports
                .iter()
                .map(|d| (d.dll_name.as_str(), d.symbols.as_slice())),
        )
        .take(MAX_AUDIT_DLLS);

    for (dll_name, symbols) in dll_iter {
        let safe_dll_name = truncate_utf8_prefix(dll_name, MAX_DLL_NAME_LEN);
        let mut dll_audit = DllImportAudit {
            dll_name: safe_dll_name.to_owned(),
            total: 0,
            native_forward: 0,
            hle_implemented: 0,
            hle_stubbed: 0,
            unsupported: 0,
            unsupported_symbols: Vec::new(),
        };

        for sym in symbols.iter().take(MAX_AUDIT_SYMBOLS_PER_DLL) {
            let sym_label = match sym {
                ImportSymbol::ByName { name, .. } => {
                    truncate_utf8_prefix(name, MAX_SYMBOL_NAME_LEN).to_owned()
                }
                ImportSymbol::ByOrdinal(ord) => format!("#{ord}"),
            };
            let res = classify_import(dll_name, sym);
            recorder.record_hle_call(safe_dll_name, &sym_label, res.to_hle_disposition());

            dll_audit.total = dll_audit.total.saturating_add(1);
            report.total_imports = report.total_imports.saturating_add(1);
            match res {
                ImportResolution::NativeHostForward => {
                    dll_audit.native_forward = dll_audit.native_forward.saturating_add(1);
                    report.native_forward = report.native_forward.saturating_add(1);
                }
                ImportResolution::HleImplemented => {
                    dll_audit.hle_implemented = dll_audit.hle_implemented.saturating_add(1);
                    report.hle_implemented = report.hle_implemented.saturating_add(1);
                }
                ImportResolution::HleStubbed => {
                    dll_audit.hle_stubbed = dll_audit.hle_stubbed.saturating_add(1);
                    report.hle_stubbed = report.hle_stubbed.saturating_add(1);
                }
                ImportResolution::Unsupported => {
                    dll_audit.unsupported = dll_audit.unsupported.saturating_add(1);
                    report.unsupported = report.unsupported.saturating_add(1);
                    if dll_audit.unsupported_symbols.len() < MAX_UNSUPPORTED_SYMBOLS_PER_DLL {
                        dll_audit.unsupported_symbols.push(sym_label);
                    }
                }
            }
        }

        let mut fields = BTreeMap::new();
        fields.insert(
            "dll".to_owned(),
            TelemetryValue::Str(safe_dll_name.to_owned()),
        );
        fields.insert("total".to_owned(), TelemetryValue::U64(dll_audit.total));
        fields.insert(
            "native_forward".to_owned(),
            TelemetryValue::U64(dll_audit.native_forward),
        );
        fields.insert(
            "hle_implemented".to_owned(),
            TelemetryValue::U64(dll_audit.hle_implemented),
        );
        fields.insert(
            "hle_stubbed".to_owned(),
            TelemetryValue::U64(dll_audit.hle_stubbed),
        );
        fields.insert(
            "unsupported".to_owned(),
            TelemetryValue::U64(dll_audit.unsupported),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.import_audit_dll",
            None,
            format!(
                "Audited {}: total={} native={} hle={} stubbed={} unsupported={}",
                safe_dll_name,
                dll_audit.total,
                dll_audit.native_forward,
                dll_audit.hle_implemented,
                dll_audit.hle_stubbed,
                dll_audit.unsupported
            ),
            fields,
        );

        report.per_dll.push(dll_audit);
    }

    let mut summary_fields = BTreeMap::new();
    summary_fields.insert(
        "dll_count".to_owned(),
        TelemetryValue::U64(report.dll_count as u64),
    );
    summary_fields.insert(
        "total_imports".to_owned(),
        TelemetryValue::U64(report.total_imports),
    );
    summary_fields.insert(
        "native_forward".to_owned(),
        TelemetryValue::U64(report.native_forward),
    );
    summary_fields.insert(
        "hle_implemented".to_owned(),
        TelemetryValue::U64(report.hle_implemented),
    );
    summary_fields.insert(
        "hle_stubbed".to_owned(),
        TelemetryValue::U64(report.hle_stubbed),
    );
    summary_fields.insert(
        "unsupported".to_owned(),
        TelemetryValue::U64(report.unsupported),
    );
    recorder.emit_event(
        SubsystemDomain::Hle,
        "hle.import_audit_summary",
        None,
        format!(
            "Import audit complete across {} DLLs ({} imports): native_forward={}, hle_implemented={}, hle_stubbed={}, unsupported={}",
            report.dll_count,
            report.total_imports,
            report.native_forward,
            report.hle_implemented,
            report.hle_stubbed,
            report.unsupported
        ),
        summary_fields,
    );

    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_ws2_32_public_ordinals_and_classifies_them_cleanly() {
        let expected: &[(u16, &str)] = &[
            (1, "accept"),
            (2, "bind"),
            (3, "closesocket"),
            (4, "connect"),
            (5, "getpeername"),
            (6, "getsockname"),
            (7, "getsockopt"),
            (8, "htonl"),
            (9, "htons"),
            (10, "ioctlsocket"),
            (11, "inet_addr"),
            (12, "inet_ntoa"),
            (13, "listen"),
            (14, "ntohl"),
            (15, "ntohs"),
            (16, "recv"),
            (17, "recvfrom"),
            (18, "select"),
            (19, "send"),
            (20, "sendto"),
            (21, "setsockopt"),
            (22, "shutdown"),
            (23, "socket"),
            (51, "gethostbyaddr"),
            (52, "gethostbyname"),
            (57, "gethostname"),
            (111, "WSAGetLastError"),
            (112, "WSASetLastError"),
            (115, "WSAStartup"),
            (116, "WSACleanup"),
            (151, "__WSAFDIsSet"),
        ];

        for &(ord, name) in expected {
            for dll in ["WS2_32.dll", "ws2_32", "wsock32.dll"] {
                assert_eq!(
                    resolve_ordinal_symbol(dll, ord),
                    Some(name),
                    "{dll}!#{ord} should resolve to {name}"
                );
                assert_eq!(
                    classify_import(dll, &ImportSymbol::ByOrdinal(ord)),
                    ImportResolution::HleImplemented,
                    "{dll}!#{ord} should classify as HleImplemented"
                );
            }
            let hash_label = format!("#{ord}");
            assert_eq!(resolve_import_symbol_name("WS2_32.dll", &hash_label), name);
        }

        assert_eq!(resolve_ordinal_symbol("WS2_32.dll", 9999), None);
        assert_eq!(
            resolve_ordinal_symbol("GameInput.dll", 1),
            Some("GameInputCreate")
        );
        assert_eq!(
            classify_import(
                "dxgi.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "DXGIDeclareAdapterRemovalSupport".to_owned(),
                },
            ),
            ImportResolution::HleImplemented
        );
    }

    #[test]
    fn pixman_is_not_misclassified_as_microsoft_pix() {
        for (dll, sym) in [
            ("pixman-1-0.dll", "pixman_image_create_bits"),
            ("pixman.dll", "pixman_image_composite32"),
            ("pixmap.dll", "pixmap_create"),
        ] {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                ImportResolution::Unsupported,
                "{dll}!{sym} must not be classified as Microsoft PIX"
            );
        }

        for (dll, sym) in [
            ("WinPixEventRuntime.dll", "PIXBeginEvent"),
            ("WinPixEventRuntime.dll", "BeginEventOnCommandList"),
            ("WinPixEventRuntime_UAP.dll", "SetMarkerOnCommandList"),
            ("pixeventruntime.dll", "EndEventOnCommandList"),
            ("pix32.dll", "EndEventOnCommandList"),
            ("pix64.dll", "EndEventOnCommandList"),
            ("pix.dll", "PIXSetMarker"),
        ] {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                ImportResolution::HleStubbed,
                "{dll}!{sym} should still be classified as HleStubbed"
            );
        }
    }
}
