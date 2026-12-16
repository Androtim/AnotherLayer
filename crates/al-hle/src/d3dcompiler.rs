//! High-Level Emulation for `d3dcompiler_47.dll` (`46`/`43`) (`D3DCompile`, `D3DCompile2`,
//! `D3DCreateBlob`, `D3DReflect`) backed by `al-shader`'s pure-Rust HLSL -> SM5 DXBC compiler.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3dcompiler/nf-d3dcompiler-d3dcompile

use crate::d3d12_com::{D3D12ComBridge, GuestComObject, E_FAIL, E_INVALIDARG, E_NOTIMPL, S_OK};
use al_core::{HleCallDisposition, SubsystemDomain, TelemetryValue};
use al_shader::{compile_hlsl_to_dxbc, HlslCompileOptions, HlslDefine};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Arc;

const D3DCOMPILER_DLL: &str = "d3dcompiler_47.dll";
const MAX_HLSL_SOURCE_BYTES: usize = 16 * 1024 * 1024;
const MAX_BLOB_BYTES: usize = 64 * 1024 * 1024;
const MAX_MACRO_COUNT: usize = 512;

/// Win32 `HRESULT` for memory limit rejections in `D3DCreateBlob`.
pub const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;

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

    let res = compile_hlsl_to_dxbc(
        &source,
        &HlslCompileOptions {
            source_name: &source_name,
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
            // SAFETY: `pp_code` verified non-null above.
            unsafe {
                *pp_code = bridge.create_blob_bytes(dxbc);
            }
            recorder.record_hle_call(D3DCOMPILER_DLL, "D3DCompile", HleCallDisposition::Handled);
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
                format!("D3DCompile({entry_point}, {target}) -> {byte_len} bytes"),
                fields,
            );
            S_OK
        }
        Err(err) => {
            let msg = err.message;
            unsafe {
                alloc_error_blob(pp_error_msgs, msg.clone(), bridge);
            }
            recorder.record_hle_call(D3DCOMPILER_DLL, "D3DCompile", HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert("entry".to_owned(), TelemetryValue::Str(entry_point.clone()));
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
}
