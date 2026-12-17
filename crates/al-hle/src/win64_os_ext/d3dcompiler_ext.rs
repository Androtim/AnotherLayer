//! Pure-Rust Win64 OS extension shims for `d3dcompiler_47.dll` (`46`/`43`)
//! (`D3DCreateBlob`, `D3DGetBlobPart`, signature blob extraction helpers,
//! `D3DStripShader`, and `D3DReflect`) delegating to [`crate::d3dcompiler_com`].
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3dcompiler/

use super::default_os_ext;
use crate::d3d12_com::Guid;
use crate::d3dcompiler_com::{self, D3dBlobComObject};
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, RwLock};

const D3DCOMPILER_DLL: &str = "d3dcompiler_47.dll";
const MAX_D3DC_LOG_ENTRIES: usize = 128;

/// Thread-safe `d3dcompiler_47.dll` Win64 OS extension telemetry and log state.
#[derive(Debug)]
pub struct D3dCompilerExtState {
    logs: Mutex<VecDeque<String>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
}

impl Default for D3dCompilerExtState {
    fn default() -> Self {
        Self::new()
    }
}

impl D3dCompilerExtState {
    /// Creates an isolated `d3dcompiler_ext` state container.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            logs: Mutex::new(VecDeque::new()),
            attached_recorder: RwLock::new(None),
        }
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

    /// Clears captured diagnostic logs.
    pub fn reset(&self) {
        self.logs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Snapshot of recent `d3dcompiler_47.dll` extension call logs.
    #[must_use]
    pub fn recent_logs(&self) -> Vec<String> {
        self.logs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .cloned()
            .collect()
    }

    fn record_call(&self, symbol: &str, detail: String, recorder: Option<&FlightRecorder>) {
        {
            let mut ring = self
                .logs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if ring.len() >= MAX_D3DC_LOG_ENTRIES {
                ring.pop_front();
            }
            ring.push_back(detail.clone());
        }
        let emit = |rec: &FlightRecorder| {
            rec.record_hle_call(D3DCOMPILER_DLL, symbol, HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
            rec.emit_event(
                SubsystemDomain::Hle,
                "hle.d3dcompiler",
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

    /// Delegates `D3DCreateBlob` to [`crate::d3dcompiler_com::D3DCreateBlob`].
    ///
    /// # Safety
    /// `pp_blob` must conform to Win64 COM out-pointer contracts (`E_INVALIDARG` if invalid).
    pub unsafe fn create_blob(
        &self,
        size: usize,
        pp_blob: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: `d3dcompiler_com::D3DCreateBlob` validates `pp_blob` and bounds `size`.
        let hr = unsafe {
            d3dcompiler_com::D3DCreateBlob(size, pp_blob.cast::<*mut D3dBlobComObject>())
        };
        self.record_call(
            "D3DCreateBlob",
            format!("D3DCreateBlob(size={size}) -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// Delegates `D3DGetBlobPart` to [`crate::d3dcompiler_com::D3DGetBlobPart`].
    ///
    /// # Safety
    /// `p_src_data` and `pp_part` must conform to Win64 DXBC buffer and out-pointer contracts.
    pub unsafe fn get_blob_part(
        &self,
        p_src_data: *const c_void,
        src_data_size: usize,
        part: u32,
        flags: u32,
        pp_part: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: `d3dcompiler_com::D3DGetBlobPart` validates all pointers and DXBC bounds.
        let hr = unsafe {
            d3dcompiler_com::D3DGetBlobPart(
                p_src_data,
                src_data_size,
                part,
                flags,
                pp_part.cast::<*mut D3dBlobComObject>(),
            )
        };
        self.record_call(
            "D3DGetBlobPart",
            format!(
                "D3DGetBlobPart(size={src_data_size}, part=0x{part:x}, flags=0x{flags:x}) -> 0x{hr:08x}"
            ),
            recorder,
        );
        hr
    }

    /// Delegates `D3DGetInputSignatureBlob` to [`crate::d3dcompiler_com::D3DGetInputSignatureBlob`].
    ///
    /// # Safety
    /// `p_src_data` and `pp_signature_blob` must conform to Win64 DXBC and out-pointer contracts.
    pub unsafe fn get_input_signature_blob(
        &self,
        p_src_data: *const c_void,
        src_data_size: usize,
        pp_signature_blob: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: `d3dcompiler_com::D3DGetInputSignatureBlob` validates pointers and DXBC bounds.
        let hr = unsafe {
            d3dcompiler_com::D3DGetInputSignatureBlob(
                p_src_data,
                src_data_size,
                pp_signature_blob.cast::<*mut D3dBlobComObject>(),
            )
        };
        self.record_call(
            "D3DGetInputSignatureBlob",
            format!("D3DGetInputSignatureBlob(size={src_data_size}) -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// Delegates `D3DGetOutputSignatureBlob` to [`crate::d3dcompiler_com::D3DGetOutputSignatureBlob`].
    ///
    /// # Safety
    /// `p_src_data` and `pp_signature_blob` must conform to Win64 DXBC and out-pointer contracts.
    pub unsafe fn get_output_signature_blob(
        &self,
        p_src_data: *const c_void,
        src_data_size: usize,
        pp_signature_blob: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: `d3dcompiler_com::D3DGetOutputSignatureBlob` validates pointers and DXBC bounds.
        let hr = unsafe {
            d3dcompiler_com::D3DGetOutputSignatureBlob(
                p_src_data,
                src_data_size,
                pp_signature_blob.cast::<*mut D3dBlobComObject>(),
            )
        };
        self.record_call(
            "D3DGetOutputSignatureBlob",
            format!("D3DGetOutputSignatureBlob(size={src_data_size}) -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// Delegates `D3DGetInputAndOutputSignatureBlob` to
    /// [`crate::d3dcompiler_com::D3DGetInputAndOutputSignatureBlob`].
    ///
    /// # Safety
    /// `p_src_data` and `pp_signature_blob` must conform to Win64 DXBC and out-pointer contracts.
    pub unsafe fn get_input_and_output_signature_blob(
        &self,
        p_src_data: *const c_void,
        src_data_size: usize,
        pp_signature_blob: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: `d3dcompiler_com::D3DGetInputAndOutputSignatureBlob` validates pointers and bounds.
        let hr = unsafe {
            d3dcompiler_com::D3DGetInputAndOutputSignatureBlob(
                p_src_data,
                src_data_size,
                pp_signature_blob.cast::<*mut D3dBlobComObject>(),
            )
        };
        self.record_call(
            "D3DGetInputAndOutputSignatureBlob",
            format!("D3DGetInputAndOutputSignatureBlob(size={src_data_size}) -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }

    /// Delegates `D3DStripShader` to [`crate::d3dcompiler_com::D3DStripShader`].
    ///
    /// # Safety
    /// `p_shader_bytecode` and `pp_stripped_blob` must conform to Win64 DXBC and out-pointer contracts.
    pub unsafe fn strip_shader(
        &self,
        p_shader_bytecode: *const c_void,
        bytecode_length: usize,
        u_strip_flags: u32,
        pp_stripped_blob: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: `d3dcompiler_com::D3DStripShader` validates pointers and DXBC bounds.
        let hr = unsafe {
            d3dcompiler_com::D3DStripShader(
                p_shader_bytecode,
                bytecode_length,
                u_strip_flags,
                pp_stripped_blob.cast::<*mut D3dBlobComObject>(),
            )
        };
        self.record_call(
            "D3DStripShader",
            format!(
                "D3DStripShader(size={bytecode_length}, flags=0x{u_strip_flags:x}) -> 0x{hr:08x}"
            ),
            recorder,
        );
        hr
    }

    /// Delegates `D3DReflect` to [`crate::d3dcompiler_com::D3DReflect`].
    ///
    /// # Safety
    /// `p_src_data`, `p_interface`, and `pp_reflector` must satisfy Win64 COM pointer contracts.
    pub unsafe fn reflect(
        &self,
        p_src_data: *const c_void,
        src_data_size: usize,
        p_interface: *const Guid,
        pp_reflector: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        // SAFETY: `d3dcompiler_com::D3DReflect` validates pointers, IID, and DXBC bounds.
        let hr = unsafe {
            d3dcompiler_com::D3DReflect(p_src_data, src_data_size, p_interface, pp_reflector)
        };
        self.record_call(
            "D3DReflect",
            format!("D3DReflect(size={src_data_size}) -> 0x{hr:08x}"),
            recorder,
        );
        hr
    }
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_d3d_create_blob(size: usize, pp_blob: *mut *mut c_void) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointer checked by `d3dcompiler_com::D3DCreateBlob`.
    unsafe { ctx.d3dcompiler_ext.create_blob(size, pp_blob, ctx.recorder()) }
});

win64_abi_fn!(hle_d3d_get_blob_part(
    p_src_data: *const c_void,
    src_data_size: usize,
    part: u32,
    flags: u32,
    pp_part: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers checked by `d3dcompiler_com::D3DGetBlobPart`.
    unsafe {
        ctx.d3dcompiler_ext.get_blob_part(
            p_src_data,
            src_data_size,
            part,
            flags,
            pp_part,
            ctx.recorder(),
        )
    }
});

win64_abi_fn!(hle_d3d_get_input_signature_blob(
    p_src_data: *const c_void,
    src_data_size: usize,
    pp_signature_blob: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers checked by `d3dcompiler_com::D3DGetInputSignatureBlob`.
    unsafe {
        ctx.d3dcompiler_ext.get_input_signature_blob(
            p_src_data,
            src_data_size,
            pp_signature_blob,
            ctx.recorder(),
        )
    }
});

win64_abi_fn!(hle_d3d_get_output_signature_blob(
    p_src_data: *const c_void,
    src_data_size: usize,
    pp_signature_blob: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers checked by `d3dcompiler_com::D3DGetOutputSignatureBlob`.
    unsafe {
        ctx.d3dcompiler_ext.get_output_signature_blob(
            p_src_data,
            src_data_size,
            pp_signature_blob,
            ctx.recorder(),
        )
    }
});

win64_abi_fn!(hle_d3d_get_input_and_output_signature_blob(
    p_src_data: *const c_void,
    src_data_size: usize,
    pp_signature_blob: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers checked by `D3DGetInputAndOutputSignatureBlob`.
    unsafe {
        ctx.d3dcompiler_ext.get_input_and_output_signature_blob(
            p_src_data,
            src_data_size,
            pp_signature_blob,
            ctx.recorder(),
        )
    }
});

win64_abi_fn!(hle_d3d_strip_shader(
    p_shader_bytecode: *const c_void,
    bytecode_length: usize,
    u_strip_flags: u32,
    pp_stripped_blob: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers checked by `d3dcompiler_com::D3DStripShader`.
    unsafe {
        ctx.d3dcompiler_ext.strip_shader(
            p_shader_bytecode,
            bytecode_length,
            u_strip_flags,
            pp_stripped_blob,
            ctx.recorder(),
        )
    }
});

win64_abi_fn!(hle_d3d_reflect(
    p_src_data: *const c_void,
    src_data_size: usize,
    p_interface: *const Guid,
    pp_reflector: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    // SAFETY: Caller supplies Win64 pointers checked by `d3dcompiler_com::D3DReflect`.
    unsafe {
        ctx.d3dcompiler_ext.reflect(
            p_src_data,
            src_data_size,
            p_interface,
            pp_reflector,
            ctx.recorder(),
        )
    }
});

pub(super) fn lookup_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "D3DCreateBlob" => hle_d3d_create_blob as *const () as usize,
        "D3DGetBlobPart" => hle_d3d_get_blob_part as *const () as usize,
        "D3DGetInputSignatureBlob" => hle_d3d_get_input_signature_blob as *const () as usize,
        "D3DGetOutputSignatureBlob" => hle_d3d_get_output_signature_blob as *const () as usize,
        "D3DGetInputAndOutputSignatureBlob" => {
            hle_d3d_get_input_and_output_signature_blob as *const () as usize
        }
        "D3DStripShader" => hle_d3d_strip_shader as *const () as usize,
        "D3DReflect" => hle_d3d_reflect as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::{lookup_win64_os_export, E_INVALIDARG, E_NOINTERFACE, S_OK};
    use super::*;
    use crate::d3dcompiler_com::{
        build_dxbc_container_md5, parse_dxbc_view, verify_dxbc_md5, D3dShaderDesc,
        D3DCOMPILER_STRIP_DEBUG_INFO, D3DCOMPILER_STRIP_ROOT_SIGNATURE,
        D3D_BLOB_INPUT_SIGNATURE_BLOB, D3D_BLOB_ROOT_SIGNATURE, IID_ID3D11_SHADER_REFLECTION,
        IID_ID3D12_SHADER_REFLECTION,
    };
    use crate::resolver::{classify_import, ImportResolution};
    use al_loader::ImportSymbol;
    use al_shader::{
        encode_dxbc_rdef_chunk, encode_dxbc_signature_chunk, DxbcConstantBufferDesc,
        DxbcResourceBindingDesc,
    };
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
        let vtbl = *(obj as *const *const *const c_void);
        let p = *vtbl.add(index);
        std::mem::transmute_copy(&p)
    }

    type FnRelease = abi_fn!(fn(*mut c_void) -> u32);
    type FnBlobPtr = abi_fn!(fn(*mut c_void) -> *mut c_void);
    type FnBlobSize = abi_fn!(fn(*mut c_void) -> usize);
    type FnGetShaderDesc = abi_fn!(fn(*mut c_void, *mut D3dShaderDesc) -> i32);

    fn build_synthetic_dxbc() -> Vec<u8> {
        let isgn = encode_dxbc_signature_chunk(&[
            ("POSITION", 0, 0, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x03),
        ]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 3, 0, 0x0F)]);
        let cbs = [DxbcConstantBufferDesc {
            name: "FrameCB".to_owned(),
            buffer_type: 0,
            variables: 1,
            size_bytes: 64,
            flags: 0,
        }];
        let rbs = [DxbcResourceBindingDesc {
            name: "FrameCB".to_owned(),
            shader_input_type: 0,
            return_type: 0,
            dimension: 0,
            num_samples: 0,
            bind_point: 0,
            bind_count: 1,
            flags: 0,
        }];
        let rdef = encode_dxbc_rdef_chunk(&cbs, &rbs, 1, "AnotherLayer Win64Ext Test");
        let shex_words: [u32; 4] = [0x0001_0050, 4, (1 << 24) | 0x36, (1 << 24) | 0x3E];
        let mut shex = Vec::with_capacity(16);
        for w in shex_words {
            shex.extend_from_slice(&w.to_le_bytes());
        }
        build_dxbc_container_md5(
            1,
            0,
            &[
                (b"RDEF", &rdef),
                (b"ISGN", &isgn),
                (b"OSGN", &osgn),
                (b"SHEX", &shex),
                (b"SDBG", b"DBG_INFO"),
                (b"RTS0", b"ROOT_SIG_BYTES"),
            ],
        )
        .expect("build synthetic DXBC")
    }

    #[test]
    fn resolver_and_win64_export_lookup_cover_all_7_d3dcompiler_ext_symbols() {
        let syms = [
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
            "d3dcompiler.dll",
        ] {
            for sym in syms {
                assert_eq!(
                    classify_import(
                        dll,
                        &ImportSymbol::ByName {
                            hint: 0,
                            name: sym.to_owned(),
                        },
                    ),
                    ImportResolution::HleImplemented,
                    "classification mismatch for {dll}!{sym}"
                );
                assert!(
                    lookup_win64_os_export(dll, sym).is_some(),
                    "missing lookup_win64_os_export for {dll}!{sym}"
                );
            }
            assert!(lookup_win64_os_export(dll, "NonExistentD3dSym").is_none());
        }
        for sym in ["D3DCompile", "D3DCompile2", "D3DCompileFromFile"] {
            assert_eq!(
                classify_import(
                    "d3dcompiler_47.dll",
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                ImportResolution::HleImplemented
            );
        }
    }

    #[test]
    fn win64_os_ext_d3dcompiler_round_trip_create_blob_get_part_strip_and_reflect() {
        let dxbc = build_synthetic_dxbc();

        let fn_create_blob: abi_fn!(fn(usize, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("d3dcompiler_47.dll", "D3DCreateBlob").unwrap() as usize,
            )
        };
        let fn_get_blob_part: abi_fn!(fn(*const c_void, usize, u32, u32, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("d3dcompiler_47.dll", "D3DGetBlobPart").unwrap() as usize,
            )
        };
        let fn_get_in_sig: abi_fn!(fn(*const c_void, usize, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("d3dcompiler_47.dll", "D3DGetInputSignatureBlob").unwrap()
                    as usize,
            )
        };
        let fn_get_out_sig: abi_fn!(fn(*const c_void, usize, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("d3dcompiler_47.dll", "D3DGetOutputSignatureBlob").unwrap()
                    as usize,
            )
        };
        let fn_get_io_sig: abi_fn!(fn(*const c_void, usize, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("d3dcompiler_47.dll", "D3DGetInputAndOutputSignatureBlob")
                    .unwrap() as usize,
            )
        };
        let fn_strip: abi_fn!(fn(*const c_void, usize, u32, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("d3dcompiler_47.dll", "D3DStripShader").unwrap() as usize,
            )
        };
        let fn_reflect: abi_fn!(fn(*const c_void, usize, *const Guid, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("d3dcompiler_47.dll", "D3DReflect").unwrap() as usize,
            )
        };

        unsafe {
            // 1. D3DCreateBlob round-trip + Release
            let mut blob: *mut c_void = ptr::null_mut();
            assert_eq!(fn_create_blob(64, ptr::null_mut()), E_INVALIDARG);
            assert_eq!(fn_create_blob(96, &mut blob), S_OK);
            assert!(!blob.is_null());
            let get_ptr: FnBlobPtr = vslot(blob, 3);
            let get_sz: FnBlobSize = vslot(blob, 4);
            let release: FnRelease = vslot(blob, 2);
            assert_eq!(get_sz(blob), 96);
            let slice = std::slice::from_raw_parts(get_ptr(blob).cast::<u8>(), 96);
            assert!(slice.iter().all(|&b| b == 0));
            assert_eq!(release(blob), 0);

            // 2. D3DGetBlobPart (root sig + input sig) & signature helpers
            let mut part_blob: *mut c_void = ptr::null_mut();
            assert_eq!(
                fn_get_blob_part(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    D3D_BLOB_ROOT_SIGNATURE,
                    0,
                    &mut part_blob,
                ),
                S_OK
            );
            let get_part_ptr: FnBlobPtr = vslot(part_blob, 3);
            let get_part_sz: FnBlobSize = vslot(part_blob, 4);
            let rel_part: FnRelease = vslot(part_blob, 2);
            let rts_slice = std::slice::from_raw_parts(
                get_part_ptr(part_blob).cast::<u8>(),
                get_part_sz(part_blob),
            );
            let rts_view = parse_dxbc_view(rts_slice).expect("RTS0 DXBC view");
            assert_eq!(rts_view.chunks[0].payload, b"ROOT_SIG_BYTES");
            assert_eq!(rel_part(part_blob), 0);

            let mut in_sig_blob: *mut c_void = ptr::null_mut();
            assert_eq!(
                fn_get_blob_part(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    D3D_BLOB_INPUT_SIGNATURE_BLOB,
                    0,
                    &mut in_sig_blob,
                ),
                S_OK
            );
            let rel_in_part: FnRelease = vslot(in_sig_blob, 2);
            assert_eq!(rel_in_part(in_sig_blob), 0);

            for helper in [fn_get_in_sig, fn_get_out_sig, fn_get_io_sig] {
                let mut sig_blob: *mut c_void = ptr::null_mut();
                assert_eq!(
                    helper(dxbc.as_ptr().cast(), dxbc.len(), &mut sig_blob),
                    S_OK
                );
                assert!(!sig_blob.is_null());
                let rel_sig: FnRelease = vslot(sig_blob, 2);
                assert_eq!(rel_sig(sig_blob), 0);
            }

            // 3. D3DStripShader removes requested chunks and updates MD5
            let mut stripped_blob: *mut c_void = ptr::null_mut();
            assert_eq!(
                fn_strip(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    D3DCOMPILER_STRIP_DEBUG_INFO | D3DCOMPILER_STRIP_ROOT_SIGNATURE,
                    &mut stripped_blob,
                ),
                S_OK
            );
            let get_st_ptr: FnBlobPtr = vslot(stripped_blob, 3);
            let get_st_sz: FnBlobSize = vslot(stripped_blob, 4);
            let rel_st: FnRelease = vslot(stripped_blob, 2);
            let stripped_bytes = std::slice::from_raw_parts(
                get_st_ptr(stripped_blob).cast::<u8>(),
                get_st_sz(stripped_blob),
            );
            assert!(verify_dxbc_md5(stripped_bytes));
            let stripped_view = parse_dxbc_view(stripped_bytes).expect("stripped DXBC parses");
            let fourccs: Vec<[u8; 4]> = stripped_view.chunks.iter().map(|c| c.fourcc).collect();
            assert_eq!(fourccs, vec![*b"RDEF", *b"ISGN", *b"OSGN", *b"SHEX"]);

            // 4. D3DReflect on stripped DXBC (ID3D12ShaderReflection + ID3D11ShaderReflection + unknown IID)
            let mut refl12: *mut c_void = ptr::null_mut();
            assert_eq!(
                fn_reflect(
                    stripped_bytes.as_ptr().cast(),
                    stripped_bytes.len(),
                    &IID_ID3D12_SHADER_REFLECTION,
                    &mut refl12,
                ),
                S_OK
            );
            let get_desc: FnGetShaderDesc = vslot(refl12, 3);
            let mut desc = std::mem::zeroed::<D3dShaderDesc>();
            assert_eq!(get_desc(refl12, &mut desc), S_OK);
            assert_eq!(desc.input_parameters, 2);
            assert_eq!(desc.output_parameters, 1);
            assert_eq!(desc.constant_buffers, 1);
            assert_eq!(desc.bound_resources, 1);
            assert_eq!(desc.instruction_count, 2);
            let rel_refl12: FnRelease = vslot(refl12, 2);
            assert_eq!(rel_refl12(refl12), 0);

            let mut refl11: *mut c_void = ptr::null_mut();
            assert_eq!(
                fn_reflect(
                    stripped_bytes.as_ptr().cast(),
                    stripped_bytes.len(),
                    &IID_ID3D11_SHADER_REFLECTION,
                    &mut refl11,
                ),
                S_OK
            );
            let rel_refl11: FnRelease = vslot(refl11, 2);
            assert_eq!(rel_refl11(refl11), 0);

            let bogus_iid = Guid::new(0x1234_5678, 0, 0, [0; 8]);
            let mut bad_refl: *mut c_void = 1usize as *mut c_void;
            assert_eq!(
                fn_reflect(
                    stripped_bytes.as_ptr().cast(),
                    stripped_bytes.len(),
                    &bogus_iid,
                    &mut bad_refl,
                ),
                E_NOINTERFACE
            );
            assert!(bad_refl.is_null());

            assert_eq!(rel_st(stripped_blob), 0);
        }
    }
}
