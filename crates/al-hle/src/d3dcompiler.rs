//! High-Level Emulation for `d3dcompiler_47.dll` (`46`/`43`) (`D3DCompile`, `D3DCompile2`,
//! `D3DCompileFromFile`, `D3DCreateBlob`, `D3DReflect`) backed by `al-shader`'s pure-Rust HLSL -> SM5 DXBC compiler.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3dcompiler/nf-d3dcompiler-d3dcompile

use crate::d3d12_com::{D3D12ComBridge, GuestComObject, E_FAIL, E_INVALIDARG, E_NOTIMPL, S_OK};
use crate::vfs::VfsRouter;
use al_core::{HleCallDisposition, SubsystemDomain, TelemetryValue};
use al_shader::{compile_hlsl_to_dxbc, HlslCompileOptions, HlslDefine};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const D3DCOMPILER_DLL: &str = "d3dcompiler_47.dll";
const MAX_HLSL_SOURCE_BYTES: usize = 16 * 1024 * 1024;
const MAX_BLOB_BYTES: usize = 64 * 1024 * 1024;
const MAX_MACRO_COUNT: usize = 512;

/// Win32 `HRESULT` for memory limit rejections in `D3DCreateBlob`.
pub const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;
/// Win32 `HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)` for missing HLSL files in `D3DCompileFromFile`.
pub const HRESULT_ERROR_FILE_NOT_FOUND: i32 = 0x8007_0002u32 as i32;

const MAX_WIDE_PATH_UNITS: usize = 4096;
const MAX_INCLUDE_DEPTH: usize = 16;

/// C ABI `D3D_SHADER_MACRO` layout passed to `D3DCompile` / `D3DCompile2`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3dShaderMacro {
    pub name: *const u8,
    pub definition: *const u8,
}

unsafe fn read_c_string(ptr: *const u8, max_bytes: usize) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_bytes {
        // SAFETY: Caller supplies a guest NUL-terminated ASCII/UTF-8 pointer.
        let b = unsafe { *ptr.add(i) };
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

unsafe fn read_hlsl_source(ptr: *const u8, len: usize) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    if len == 0 {
        return unsafe { read_c_string(ptr, MAX_HLSL_SOURCE_BYTES) };
    }
    let clamped = len.min(MAX_HLSL_SOURCE_BYTES);
    // SAFETY: Caller passes valid guest source buffer pointer and byte length.
    let raw = unsafe { std::slice::from_raw_parts(ptr, clamped) };
    let trimmed = match raw.iter().position(|&b| b == 0) {
        Some(pos) => &raw[..pos],
        None => raw,
    };
    Some(String::from_utf8_lossy(trimmed).into_owned())
}

unsafe fn read_defines(defines_ptr: *const D3dShaderMacro) -> Vec<HlslDefine> {
    let mut out = Vec::new();
    if defines_ptr.is_null() {
        return out;
    }
    for i in 0..MAX_MACRO_COUNT {
        // SAFETY: Null-terminated `D3D_SHADER_MACRO` array ends when `name` is null.
        let entry = unsafe { *defines_ptr.add(i) };
        if entry.name.is_null() {
            break;
        }
        let Some(name) = (unsafe { read_c_string(entry.name, 1024) }) else {
            break;
        };
        let value = unsafe { read_c_string(entry.definition, 4096) }.unwrap_or_default();
        out.push(HlslDefine { name, value });
    }
    out
}

unsafe fn alloc_error_blob(
    pp_error_msgs: *mut *mut GuestComObject,
    message: String,
    bridge: &Arc<D3D12ComBridge>,
) {
    if pp_error_msgs.is_null() {
        return;
    }
    let mut bytes = message.into_bytes();
    bytes.push(0);
    // SAFETY: `pp_error_msgs` was checked non-null; guest releases the COM blob.
    unsafe {
        *pp_error_msgs = bridge.create_blob_bytes(bytes);
    }
}

unsafe fn read_wide_cstr(ptr: *const u16, max_units: usize) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: Caller supplies a guest NUL-terminated UTF-16LE string pointer.
        let u = unsafe { *ptr.add(i) };
        if u == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(u);
    }
    None
}

fn resolve_hlsl_source_path(
    guest_path: &str,
    vfs: Option<&VfsRouter>,
    exe_path_hint: Option<&str>,
) -> Option<PathBuf> {
    if let Some(router) = vfs {
        if let Ok((_, host)) = router.resolve_guest_path(guest_path) {
            if host.is_file() {
                return Some(host);
            }
        }
    }
    let normalized = guest_path.replace('\\', "/");
    let direct = PathBuf::from(&normalized);
    if direct.is_file() {
        return Some(direct);
    }
    let raw = PathBuf::from(guest_path);
    if raw.is_file() {
        return Some(raw);
    }
    if let Some(exe) = exe_path_hint {
        if let Some(dir) = Path::new(exe).parent() {
            let trimmed = normalized.trim_start_matches("./");
            let candidate = dir.join(trimmed);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn expand_hlsl_includes(
    source: &str,
    file_dir: &Path,
    depth: usize,
    active_stack: &mut BTreeSet<PathBuf>,
    pragma_once: &mut BTreeSet<PathBuf>,
) -> String {
    if depth >= MAX_INCLUDE_DEPTH {
        return source.to_owned();
    }
    let mut out = String::with_capacity(source.len());
    for line in source.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("#include") {
            let rest = rest.trim();
            if let Some(inner) = rest.strip_prefix('"').and_then(|s| s.split('"').next()) {
                let inc_rel = inner.replace('\\', "/");
                let inc_path = file_dir.join(inc_rel);
                let canonical = inc_path.canonicalize().unwrap_or_else(|_| inc_path.clone());
                if pragma_once.contains(&canonical) || active_stack.contains(&canonical) {
                    // Already guarded by `#pragma once` or currently on the include cycle stack:
                    // omit the directive rather than emitting raw `#include` into HLSL source.
                    continue;
                }
                if inc_path.is_file() {
                    if let Ok(inc_bytes) = std::fs::read(&inc_path) {
                        if inc_bytes.len() <= MAX_HLSL_SOURCE_BYTES {
                            let inc_text = String::from_utf8_lossy(&inc_bytes);
                            if inc_text
                                .lines()
                                .any(|l| l.trim().starts_with("#pragma once"))
                            {
                                pragma_once.insert(canonical.clone());
                            }
                            active_stack.insert(canonical.clone());
                            let inc_dir = inc_path.parent().unwrap_or(file_dir);
                            out.push_str(&expand_hlsl_includes(
                                &inc_text,
                                inc_dir,
                                depth + 1,
                                active_stack,
                                pragma_once,
                            ));
                            active_stack.remove(&canonical);
                            out.push('\n');
                            continue;
                        }
                    }
                }
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Rewrites standalone legacy HLSL `sampler <ident>` declarations to `SamplerState <ident>`
/// while leaving comments, string literals, member accesses, and `sampler1D`/`2D`/`3D`/`CUBE`
/// untouched.
fn normalize_legacy_hlsl_sampler_keyword(source: &str) -> std::borrow::Cow<'_, str> {
    if !source.contains("sampler") {
        return std::borrow::Cow::Borrowed(source);
    }
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 16);
    let mut modified = false;
    let mut i = 0usize;

    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';

    while i < len {
        // Line comment
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&source[start..i]);
            continue;
        }
        // Block comment
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            out.push_str(&source[start..i]);
            continue;
        }
        // String or char literal
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                    continue;
                }
                let done = bytes[i] == quote;
                i += 1;
                if done {
                    break;
                }
            }
            out.push_str(&source[start..i]);
            continue;
        }
        // Whole-word `sampler` not preceded by `.` and followed by whitespace + ident + (`:`|`;`|`[`|`=`).
        if source[i..].starts_with("sampler") {
            let prev_ok = i == 0 || (!is_ident(bytes[i - 1]) && bytes[i - 1] != b'.');
            let after = i + 7;
            let next_ok = after < len && bytes[after].is_ascii_whitespace();
            if prev_ok && next_ok {
                let mut j = after;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let id_start = j;
                if j < len && (bytes[j].is_ascii_alphabetic() || bytes[j] == b'_') {
                    j += 1;
                    while j < len && is_ident(bytes[j]) {
                        j += 1;
                    }
                    let id_end = j;
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    let punct_ok = id_end > id_start
                        && j < len
                        && matches!(bytes[j], b';' | b':' | b'[' | b'=');
                    if punct_ok {
                        out.push_str("SamplerState");
                        i = after;
                        modified = true;
                        continue;
                    }
                }
            }
        }
        let ch = source[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }

    if modified {
        std::borrow::Cow::Owned(out)
    } else {
        std::borrow::Cow::Borrowed(source)
    }
}

struct CompileHlslArgs<'a> {
    source: &'a str,
    source_name: &'a str,
    p_defines: *const D3dShaderMacro,
    p_entrypoint: *const u8,
    p_target: *const u8,
    flags1: u32,
    pp_code: *mut *mut GuestComObject,
    pp_error_msgs: *mut *mut GuestComObject,
    hle_symbol: &'a str,
    bridge: &'a Arc<D3D12ComBridge>,
}

unsafe fn compile_hlsl_core(args: CompileHlslArgs<'_>) -> i32 {
    let CompileHlslArgs {
        source,
        source_name,
        p_defines,
        p_entrypoint,
        p_target,
        flags1,
        pp_code,
        pp_error_msgs,
        hle_symbol,
        bridge,
    } = args;
    let Some(entry_point) = (unsafe { read_c_string(p_entrypoint, 256) }) else {
        unsafe {
            alloc_error_blob(
                pp_error_msgs,
                format!("{source_name}(1,1): error X3501: pEntrypoint is null"),
                bridge,
            );
        }
        return E_INVALIDARG;
    };
    let Some(target) = (unsafe { read_c_string(p_target, 64) }) else {
        unsafe {
            alloc_error_blob(
                pp_error_msgs,
                format!("{source_name}(1,1): error X3500: pTarget is null"),
                bridge,
            );
        }
        return E_INVALIDARG;
    };
    let defines = unsafe { read_defines(p_defines) };
    // Normalize legacy HLSL `sampler <name>` declarations (used by SM4/DX11 code such as
    // official Dear ImGui `imgui_impl_dx11.cpp`) into `SamplerState <name>` before compiling.
    let normalized_source = normalize_legacy_hlsl_sampler_keyword(source);

    let res = compile_hlsl_to_dxbc(
        normalized_source.as_ref(),
        &HlslCompileOptions {
            source_name,
            entry_point: &entry_point,
            target: &target,
            defines: &defines,
            flags: flags1,
        },
    );

    let recorder = bridge.recorder();
    match res {
        Ok(dxbc) => {
            let byte_len = dxbc.len();
            // SAFETY: `pp_code` verified non-null by caller.
            unsafe {
                *pp_code = bridge.create_blob_bytes(dxbc);
            }
            recorder.record_hle_call(D3DCOMPILER_DLL, hle_symbol, HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert("entry".to_owned(), TelemetryValue::Str(entry_point.clone()));
            fields.insert("target".to_owned(), TelemetryValue::Str(target.clone()));
            fields.insert(
                "dxbc_bytes".to_owned(),
                TelemetryValue::U64(byte_len as u64),
            );
            recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.d3dcompile_ok",
                None,
                format!("{hle_symbol}({entry_point}, {target}) -> {byte_len} bytes"),
                fields,
            );
            S_OK
        }
        Err(err) => {
            let msg = err.message;
            unsafe {
                alloc_error_blob(pp_error_msgs, msg.clone(), bridge);
            }
            recorder.record_hle_call(D3DCOMPILER_DLL, hle_symbol, HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert("entry".to_owned(), TelemetryValue::Str(entry_point));
            fields.insert("target".to_owned(), TelemetryValue::Str(target));
            fields.insert("error".to_owned(), TelemetryValue::Str(msg.clone()));
            recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.d3dcompile_err",
                None,
                msg,
                fields,
            );
            E_FAIL
        }
    }
}

/// Emulates `d3dcompiler_47.dll!D3DCompile`, producing a real SM5 DXBC `ID3DBlob` or NUL-terminated error `ID3DBlob`.
///
/// # Safety
/// Pointer arguments must obey Win32 `D3DCompile` nullability and validity contracts.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hle_d3d_compile(
    p_src_data: *const u8,
    src_data_size: usize,
    p_source_name: *const u8,
    p_defines: *const D3dShaderMacro,
    _p_include: *const c_void,
    p_entrypoint: *const u8,
    p_target: *const u8,
    flags1: u32,
    _flags2: u32,
    pp_code: *mut *mut GuestComObject,
    pp_error_msgs: *mut *mut GuestComObject,
    bridge: &Arc<D3D12ComBridge>,
) -> i32 {
    if !pp_code.is_null() {
        // SAFETY: Caller passed writable `pp_code`.
        unsafe { *pp_code = std::ptr::null_mut() };
    }
    if !pp_error_msgs.is_null() {
        // SAFETY: Caller passed writable `pp_error_msgs`.
        unsafe { *pp_error_msgs = std::ptr::null_mut() };
    }
    if pp_code.is_null() {
        return E_INVALIDARG;
    }

    let Some(source) = (unsafe { read_hlsl_source(p_src_data, src_data_size) }) else {
        unsafe {
            alloc_error_blob(
                pp_error_msgs,
                "<source>(1,1): error X3500: pSrcData is null".to_owned(),
                bridge,
            );
        }
        return E_INVALIDARG;
    };
    let source_name =
        unsafe { read_c_string(p_source_name, 1024) }.unwrap_or_else(|| "<source>".to_owned());
    unsafe {
        compile_hlsl_core(CompileHlslArgs {
            source: &source,
            source_name: &source_name,
            p_defines,
            p_entrypoint,
            p_target,
            flags1,
            pp_code,
            pp_error_msgs,
            hle_symbol: "D3DCompile",
            bridge,
        })
    }
}

/// Emulates `d3dcompiler_47.dll!D3DCompileFromFile` (Win32 UTF-16LE file path + `#include` resolution).
///
/// # Safety
/// Pointer arguments must obey Win32 `D3DCompileFromFile` nullability and validity contracts.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hle_d3d_compile_from_file(
    p_file_name: *const u16,
    p_defines: *const D3dShaderMacro,
    p_include: *const c_void,
    p_entrypoint: *const u8,
    p_target: *const u8,
    flags1: u32,
    _flags2: u32,
    pp_code: *mut *mut GuestComObject,
    pp_error_msgs: *mut *mut GuestComObject,
    vfs: Option<&VfsRouter>,
    exe_path_hint: Option<&str>,
    bridge: &Arc<D3D12ComBridge>,
) -> i32 {
    if !pp_code.is_null() {
        // SAFETY: Caller passed writable `pp_code`.
        unsafe { *pp_code = std::ptr::null_mut() };
    }
    if !pp_error_msgs.is_null() {
        // SAFETY: Caller passed writable `pp_error_msgs`.
        unsafe { *pp_error_msgs = std::ptr::null_mut() };
    }
    if pp_code.is_null() {
        return E_INVALIDARG;
    }
    let Some(file_name) = (unsafe { read_wide_cstr(p_file_name, MAX_WIDE_PATH_UNITS) }) else {
        unsafe {
            alloc_error_blob(
                pp_error_msgs,
                "<file>(1,1): error X3500: pFileName is null or invalid UTF-16".to_owned(),
                bridge,
            );
        }
        return E_INVALIDARG;
    };
    let Some(host_path) = resolve_hlsl_source_path(&file_name, vfs, exe_path_hint) else {
        let msg =
            format!("{file_name}(1,1): error X1507: failed to open source file '{file_name}'");
        unsafe { alloc_error_blob(pp_error_msgs, msg, bridge) };
        bridge.recorder().record_hle_call(
            D3DCOMPILER_DLL,
            "D3DCompileFromFile",
            HleCallDisposition::Handled,
        );
        return HRESULT_ERROR_FILE_NOT_FOUND;
    };
    let Ok(bytes) = std::fs::read(&host_path) else {
        let msg =
            format!("{file_name}(1,1): error X1507: failed to read source file '{file_name}'");
        unsafe { alloc_error_blob(pp_error_msgs, msg, bridge) };
        bridge.recorder().record_hle_call(
            D3DCOMPILER_DLL,
            "D3DCompileFromFile",
            HleCallDisposition::Handled,
        );
        return HRESULT_ERROR_FILE_NOT_FOUND;
    };
    if bytes.len() > MAX_HLSL_SOURCE_BYTES {
        unsafe {
            alloc_error_blob(
                pp_error_msgs,
                format!(
                    "{file_name}(1,1): error X3500: source exceeds {MAX_HLSL_SOURCE_BYTES} bytes"
                ),
                bridge,
            );
        }
        return E_OUTOFMEMORY;
    }
    let raw_source = String::from_utf8_lossy(&bytes);
    let expanded = if !p_include.is_null() {
        let mut active_stack = BTreeSet::new();
        let mut pragma_once = BTreeSet::new();
        active_stack.insert(
            host_path
                .canonicalize()
                .unwrap_or_else(|_| host_path.clone()),
        );
        expand_hlsl_includes(
            &raw_source,
            host_path.parent().unwrap_or_else(|| Path::new(".")),
            0,
            &mut active_stack,
            &mut pragma_once,
        )
    } else {
        raw_source.into_owned()
    };
    unsafe {
        compile_hlsl_core(CompileHlslArgs {
            source: &expanded,
            source_name: &file_name,
            p_defines,
            p_entrypoint,
            p_target,
            flags1,
            pp_code,
            pp_error_msgs,
            hle_symbol: "D3DCompileFromFile",
            bridge,
        })
    }
}

/// Emulates `d3dcompiler_47.dll!D3DCompile2`.
///
/// # Safety
/// Pointer arguments must obey Win32 `D3DCompile2` nullability and validity contracts.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hle_d3d_compile2(
    p_src_data: *const u8,
    src_data_size: usize,
    p_source_name: *const u8,
    p_defines: *const D3dShaderMacro,
    p_include: *const c_void,
    p_entrypoint: *const u8,
    p_target: *const u8,
    flags1: u32,
    flags2: u32,
    _secondary_data_flags: u32,
    _p_secondary_data: *const c_void,
    _secondary_data_size: usize,
    pp_code: *mut *mut GuestComObject,
    pp_error_msgs: *mut *mut GuestComObject,
    bridge: &Arc<D3D12ComBridge>,
) -> i32 {
    unsafe {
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
            pp_code,
            pp_error_msgs,
            bridge,
        )
    }
}

/// Emulates `d3dcompiler_47.dll!D3DCreateBlob`.
///
/// # Safety
/// `pp_blob` must be a valid writable pointer or null.
pub unsafe fn hle_d3d_create_blob(
    size: usize,
    pp_blob: *mut *mut GuestComObject,
    bridge: &Arc<D3D12ComBridge>,
) -> i32 {
    if pp_blob.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Caller passed writable pointer `pp_blob`.
    unsafe { *pp_blob = std::ptr::null_mut() };
    if size > MAX_BLOB_BYTES {
        return E_OUTOFMEMORY;
    }
    let blob = bridge.create_blob_bytes(vec![0u8; size]);
    // SAFETY: Caller passed writable pointer `pp_blob`.
    unsafe { *pp_blob = blob };
    bridge.recorder().record_hle_call(
        D3DCOMPILER_DLL,
        "D3DCreateBlob",
        HleCallDisposition::Handled,
    );
    S_OK
}

/// Minimal `d3dcompiler_47.dll!D3DReflect` stub returning `E_NOTIMPL` cleanly with nulled out pointer.
///
/// # Safety
/// `pp_reflector` must be null or writable.
pub unsafe fn hle_d3d_reflect(
    _p_src_data: *const u8,
    _src_data_size: usize,
    _p_interface: *const c_void,
    pp_reflector: *mut *mut c_void,
    bridge: &Arc<D3D12ComBridge>,
) -> i32 {
    if !pp_reflector.is_null() {
        // SAFETY: Caller passed writable pointer `pp_reflector`.
        unsafe { *pp_reflector = std::ptr::null_mut() };
    }
    bridge
        .recorder()
        .record_hle_call(D3DCOMPILER_DLL, "D3DReflect", HleCallDisposition::Stubbed);
    E_NOTIMPL
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimulatedRhiDevice;
    use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_rhi::GraphicsDevice;
    use al_shader::parse_dxbc_container;

    #[cfg(target_arch = "x86_64")]
    #[repr(C)]
    struct BlobVtbl {
        _query_interface: unsafe extern "win64" fn(
            *mut GuestComObject,
            *const crate::Guid,
            *mut *mut c_void,
        ) -> i32,
        _add_ref: unsafe extern "win64" fn(*mut GuestComObject) -> u32,
        release: unsafe extern "win64" fn(*mut GuestComObject) -> u32,
        get_buffer_pointer: unsafe extern "win64" fn(*mut GuestComObject) -> *mut c_void,
        get_buffer_size: unsafe extern "win64" fn(*mut GuestComObject) -> usize,
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[repr(C)]
    struct BlobVtbl {
        _query_interface: unsafe extern "system" fn(
            *mut GuestComObject,
            *const crate::Guid,
            *mut *mut c_void,
        ) -> i32,
        _add_ref: unsafe extern "system" fn(*mut GuestComObject) -> u32,
        release: unsafe extern "system" fn(*mut GuestComObject) -> u32,
        get_buffer_pointer: unsafe extern "system" fn(*mut GuestComObject) -> *mut c_void,
        get_buffer_size: unsafe extern "system" fn(*mut GuestComObject) -> usize,
    }

    fn test_bridge() -> Arc<D3D12ComBridge> {
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3dcompiler-test",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let sim = SimulatedRhiDevice::vulkan_baseline(
            "AnotherLayer Simulated Adapter",
            8 * 1024 * 1024 * 1024,
        );
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge")
    }

    unsafe fn call_blob_ptr(blob: *mut GuestComObject) -> *const u8 {
        let vtbl = unsafe { *blob.cast::<*const BlobVtbl>() };
        unsafe { ((*vtbl).get_buffer_pointer)(blob) }.cast()
    }

    unsafe fn call_blob_size(blob: *mut GuestComObject) -> usize {
        let vtbl = unsafe { *blob.cast::<*const BlobVtbl>() };
        unsafe { ((*vtbl).get_buffer_size)(blob) }
    }

    unsafe fn call_blob_release(blob: *mut GuestComObject) -> u32 {
        let vtbl = unsafe { *blob.cast::<*const BlobVtbl>() };
        unsafe { ((*vtbl).release)(blob) }
    }

    #[test]
    fn d3d_compile_with_defines_produces_valid_dxbc_blob_and_cleans_up() {
        let bridge = test_bridge();

        let src = b"\
#ifdef RED\n\
#define COL float4(1.0f, 0.0f, 0.0f, 1.0f)\n\
#else\n\
#define COL float4(0.0f, 1.0f, 0.0f, 1.0f)\n\
#endif\n\
float4 PS_Main(float4 p : SV_Position) : SV_Target { return COL; }\n\0";
        let name = b"RED\0";
        let val = b"1\0";
        let defines = [
            D3dShaderMacro {
                name: name.as_ptr(),
                definition: val.as_ptr(),
            },
            D3dShaderMacro {
                name: std::ptr::null(),
                definition: std::ptr::null(),
            },
        ];

        let mut code_blob: *mut GuestComObject = std::ptr::null_mut();
        let mut err_blob: *mut GuestComObject = std::ptr::null_mut();
        let hr = unsafe {
            hle_d3d_compile(
                src.as_ptr(),
                src.len() - 1,
                c"shader.hlsl".as_ptr().cast::<u8>(),
                defines.as_ptr(),
                std::ptr::null(),
                c"PS_Main".as_ptr().cast::<u8>(),
                c"ps_5_0".as_ptr().cast::<u8>(),
                0,
                0,
                &mut code_blob,
                &mut err_blob,
                &bridge,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(err_blob.is_null());
        assert!(!code_blob.is_null());

        let ptr = unsafe { call_blob_ptr(code_blob) };
        let len = unsafe { call_blob_size(code_blob) };
        let dxbc = unsafe { std::slice::from_raw_parts(ptr, len) };
        let parsed = parse_dxbc_container(dxbc).expect("D3DCompile output must be valid DXBC");
        assert!(parsed.sm5_program.is_some());
        assert_eq!(unsafe { call_blob_release(code_blob) }, 0);
        assert_eq!(bridge.stats().live_com_objects, 0);
    }

    #[test]
    fn d3d_compile_invalid_hlsl_returns_error_blob_and_create_blob_works() {
        let bridge = test_bridge();

        let mut code_blob: *mut GuestComObject = std::ptr::null_mut();
        let mut err_blob: *mut GuestComObject = std::ptr::null_mut();
        let bad_src = b"float4 PS_Bad( { return 0; }";
        let hr = unsafe {
            hle_d3d_compile(
                bad_src.as_ptr(),
                bad_src.len(),
                c"bad.hlsl".as_ptr().cast::<u8>(),
                std::ptr::null(),
                std::ptr::null(),
                c"PS_Bad".as_ptr().cast::<u8>(),
                c"ps_5_0".as_ptr().cast::<u8>(),
                0,
                0,
                &mut code_blob,
                &mut err_blob,
                &bridge,
            )
        };
        assert_eq!(hr, E_FAIL);
        assert!(code_blob.is_null());
        assert!(!err_blob.is_null());
        let err_sz = unsafe { call_blob_size(err_blob) };
        let err_ptr = unsafe { call_blob_ptr(err_blob) };
        let err_slice = unsafe { std::slice::from_raw_parts(err_ptr, err_sz) };
        assert_eq!(err_slice.last(), Some(&0));
        let msg = String::from_utf8_lossy(&err_slice[..err_sz - 1]);
        assert!(msg.contains("error X"));
        assert_eq!(unsafe { call_blob_release(err_blob) }, 0);

        let mut user_blob: *mut GuestComObject = std::ptr::null_mut();
        let hr2 = unsafe { hle_d3d_create_blob(64, &mut user_blob, &bridge) };
        assert_eq!(hr2, S_OK);
        assert_eq!(unsafe { call_blob_size(user_blob) }, 64);
        assert_eq!(unsafe { call_blob_release(user_blob) }, 0);
        assert_eq!(bridge.stats().live_com_objects, 0);
    }

    #[test]
    fn d3d_compile_from_file_resolves_utf16_path_includes_and_missing_file() {
        let bridge = test_bridge();
        let dir = std::env::temp_dir().join(format!("al_d3dc_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp hlsl dir");

        let inc_path = dir.join("helper_color.hlsli");
        std::fs::write(
            &inc_path,
            b"float4 HelperTint(float4 c) { return c * float4(0.5, 0.75, 1.0, 1.0); }\n",
        )
        .expect("write include hlsli");
        let main_path = dir.join("entry.hlsl");
        std::fs::write(
            &main_path,
            b"#include \"helper_color.hlsli\"\nfloat4 PSMain(float4 col : COLOR) : SV_Target { return HelperTint(col); }\n",
        )
        .expect("write main hlsl");

        let wide_main: Vec<u16> = main_path
            .to_string_lossy()
            .encode_utf16()
            .chain(Some(0))
            .collect();
        let mut code_blob: *mut GuestComObject = std::ptr::null_mut();
        let mut err_blob: *mut GuestComObject = std::ptr::null_mut();
        let hr = unsafe {
            hle_d3d_compile_from_file(
                wide_main.as_ptr(),
                std::ptr::null(),
                1usize as *const c_void, // D3D_COMPILE_STANDARD_FILE_INCLUDE
                c"PSMain".as_ptr().cast::<u8>(),
                c"ps_5_0".as_ptr().cast::<u8>(),
                0,
                0,
                &mut code_blob,
                &mut err_blob,
                None,
                None,
                &bridge,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(err_blob.is_null());
        assert!(!code_blob.is_null());
        let ptr = unsafe { call_blob_ptr(code_blob) };
        let len = unsafe { call_blob_size(code_blob) };
        let dxbc = unsafe { std::slice::from_raw_parts(ptr, len) };
        let parsed =
            parse_dxbc_container(dxbc).expect("D3DCompileFromFile must produce valid DXBC");
        assert!(parsed.sm5_program.is_some());
        assert_eq!(unsafe { call_blob_release(code_blob) }, 0);

        let missing = dir.join("does_not_exist.hlsl");
        let wide_missing: Vec<u16> = missing
            .to_string_lossy()
            .encode_utf16()
            .chain(Some(0))
            .collect();
        let mut missing_code: *mut GuestComObject = std::ptr::null_mut();
        let mut missing_err: *mut GuestComObject = std::ptr::null_mut();
        let hr_miss = unsafe {
            hle_d3d_compile_from_file(
                wide_missing.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                c"PSMain".as_ptr().cast::<u8>(),
                c"ps_5_0".as_ptr().cast::<u8>(),
                0,
                0,
                &mut missing_code,
                &mut missing_err,
                None,
                None,
                &bridge,
            )
        };
        assert_eq!(hr_miss, HRESULT_ERROR_FILE_NOT_FOUND);
        assert!(missing_code.is_null());
        assert!(!missing_err.is_null());
        assert_eq!(unsafe { call_blob_release(missing_err) }, 0);

        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(bridge.stats().live_com_objects, 0);
    }

    #[test]
    fn expand_hlsl_includes_handles_diamond_and_pragma_once_without_raw_directives() {
        let dir = std::env::temp_dir().join(format!("al_d3dc_diamond_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("common.hlsli"),
            "#pragma once\nstatic const float K_COMMON = 1.0f;\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("a.hlsli"),
            "#include \"common.hlsli\"\nstatic const float K_A = K_COMMON;\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("b.hlsli"),
            "#include \"common.hlsli\"\nstatic const float K_B = K_COMMON;\n",
        )
        .unwrap();
        let root_src = "#include \"a.hlsli\"\n#include \"b.hlsli\"\n";
        let mut active = BTreeSet::new();
        let mut once = BTreeSet::new();
        let expanded = expand_hlsl_includes(root_src, &dir, 0, &mut active, &mut once);
        assert!(
            !expanded.contains("#include"),
            "diamond #include must not leak raw #include directives: {expanded}"
        );
        assert_eq!(
            expanded.matches("K_COMMON = 1.0f").count(),
            1,
            "#pragma once header must be emitted exactly once"
        );
        assert!(expanded.contains("K_A"));
        assert!(expanded.contains("K_B"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn normalize_legacy_hlsl_sampler_keyword_preserves_comments_and_strings() {
        let src = "\
// sampler commented;
/* sampler block : register(s0); */
sampler sampler0;
sampler s1 : register(s1);
SamplerState s2;
sampler2D s2d;
float4 main() : SV_Target { return tex.Sample(sampler0, uv); }
";
        let out = normalize_legacy_hlsl_sampler_keyword(src);
        assert!(out.contains("SamplerState sampler0;"));
        assert!(out.contains("SamplerState s1 : register(s1);"));
        assert!(out.contains("// sampler commented;"));
        assert!(out.contains("/* sampler block : register(s0); */"));
        assert!(out.contains("SamplerState s2;"));
        assert!(out.contains("sampler2D s2d;"));
        assert!(out.contains("tex.Sample(sampler0, uv)"));
    }
}
