//! Runtime-only dependency: d3dcompiler_47.dll with D3DCompile support for
//! rootsig_1_0 and Shader Model 5.1. No offline SDK, headers or shader blobs.
use super::*;
use std::ffi::CStr;

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-loadlibraryexa
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExA(name: *const u8, file: *mut c_void, flags: u32) -> *mut c_void;
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3dcompiler/nf-d3dcompiler-d3dcompile
type Compile = unsafe extern "system" fn(
    *const c_void,
    usize,
    *const u8,
    *const c_void,
    *mut c_void,
    *const u8,
    *const u8,
    u32,
    u32,
    *mut *mut ComObj,
    *mut *mut ComObj,
) -> Hresult;

struct Compiler(*mut c_void);

impl Drop for Compiler {
    fn drop(&mut self) {
        // SAFETY: One successful LoadLibraryExA. No blobs outlive this owner.
        unsafe { FreeLibrary(self.0) };
    }
}

struct Blob(*mut ComObj);

impl Drop for Blob {
    fn drop(&mut self) {
        // SAFETY: One owned compiler output reference or null, accepted by com_release.
        unsafe { com_release(self.0) };
    }
}

impl Blob {
    fn bytes(&self) -> &[u8] {
        if self.0.is_null() {
            return &[];
        }
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3dcommon/nf-d3dcommon-id3d10blob-getbufferpointer
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3dcommon/nf-d3dcommon-id3d10blob-getbuffersize
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3dcommon.idl#L390-L396
        // SAFETY: ID3DBlob inherits IUnknown. Its immutable compilation output
        // covers the returned byte count and is borrowed only while self lives.
        unsafe {
            let buffer: unsafe extern "system" fn(*mut ComObj) -> *const u8 = vtbl_slot(self.0, 3);
            let length: unsafe extern "system" fn(*mut ComObj) -> usize = vtbl_slot(self.0, 4);
            let (ptr, len) = (buffer(self.0), length(self.0));
            if ptr.is_null() || len > isize::MAX as usize {
                return &[];
            }
            std::slice::from_raw_parts(ptr, len)
        }
    }
}

impl Compiler {
    fn open() -> Result<Self, AlError> {
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-loadlibraryexa
        // SAFETY: NUL-terminated library name, reserved null, SEARCH_SYSTEM32 only.
        let module = unsafe {
            LoadLibraryExA(
                c"d3dcompiler_47.dll".as_ptr().cast(),
                ptr::null_mut(),
                0x800,
            )
        };
        if module.is_null() {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12",
                "Draw oracles require system d3dcompiler_47.dll",
            ));
        }
        Ok(Self(module))
    }

    fn compile(&self, source: &str, entry: &CStr, profile: &CStr) -> Result<Vec<u8>, AlError> {
        let mut code = Blob(ptr::null_mut());
        let mut errors = Blob(ptr::null_mut());
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-getprocaddress
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3dcompiler/nf-d3dcompiler-d3dcompile
        // SAFETY: The export belongs to the live system module and matches Compile.
        // Source is length-delimited. Names are C strings, outputs are disjoint.
        let hr = unsafe {
            let address = GetProcAddress(self.0, c"D3DCompile".as_ptr().cast());
            if address.is_null() {
                return Err(failure("System D3DCompile unavailable"));
            }
            let compile = std::mem::transmute::<*mut c_void, Compile>(address);
            compile(
                source.as_ptr().cast(),
                source.len(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                entry.as_ptr().cast(),
                profile.as_ptr().cast(),
                0,
                0,
                &mut code.0,
                &mut errors.0,
            )
        };
        if hr != S_OK || code.bytes().is_empty() {
            return Err(failure(format!(
                "D3DCompile({profile:?}) failed (0x{hr:08x}): {}",
                String::from_utf8_lossy(errors.bytes()).trim_end_matches('\0')
            )));
        }
        Ok(code.bytes().to_vec())
    }
}

// Share the VS output and PS input declaration: even an unused position
// precedes the attribute so both stages agree on its register.
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-signatures
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-semantics
const INTERFACE: &str = r"
struct RasterVertex {
    float4 position : SV_Position;
    float4 attr : TEXCOORD0;
};
";

// Six independent position/attribute pairs. No dynamic cbuffer array indexing.
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3d12/using-constants-directly-in-the-root-signature
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-semantics
const VERTEX: &str = r"
cbuffer Vertices : register(b0) {
    float4 p0, a0, p1, a1, p2, a2, p3, a3, p4, a4, p5, a5;
};
RasterVertex vertex(float4 position, float4 attr) {
    RasterVertex result = { position, attr };
    return result;
}
RasterVertex vs(uint id : SV_VertexID) {
    if (id == 0) return vertex(p0, a0);
    if (id == 1) return vertex(p1, a1);
    if (id == 2) return vertex(p2, a2);
    if (id == 3) return vertex(p3, a3);
    if (id == 4) return vertex(p4, a4);
    return vertex(p5, a5);
}
";

pub(super) const GRADIENT: &str = r"
float4 ps(RasterVertex v) : SV_Target0 { return v.attr; }
";

pub(super) struct Shaders {
    pub root: Vec<u8>,
    pub vs: Vec<u8>,
    pub ps: Vec<u8>,
}

impl Shaders {
    pub(super) fn build(extra: &str, pixel: &str) -> Result<Self, AlError> {
        // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3d12/specifying-root-signatures-in-hlsl
        let definition = format!("#define Layout \"RootConstants(num32BitConstants=48, b0, visibility=SHADER_VISIBILITY_VERTEX){extra}\"\n");
        // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3d12/porting-from-direct3d-11-to-direct3d-12
        let compiler = Compiler::open()?;
        Ok(Self {
            root: compiler.compile(&definition, c"Layout", c"rootsig_1_0")?,
            vs: compiler.compile(&format!("{INTERFACE}{VERTEX}"), c"vs", c"vs_5_1")?,
            ps: compiler.compile(&format!("{INTERFACE}{pixel}"), c"ps", c"ps_5_1")?,
        })
    }
}

#[test]
fn system_compiler_accepts_gradient_and_rejects_bad_source() {
    let shaders = Shaders::build("", GRADIENT).unwrap();
    assert!(!shaders.root.is_empty() && !shaders.vs.is_empty() && !shaders.ps.is_empty());
    assert!(Compiler::open()
        .unwrap()
        .compile("", c"ps", c"ps_5_1")
        .is_err());
}
