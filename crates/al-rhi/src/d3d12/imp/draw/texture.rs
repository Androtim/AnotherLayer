use super::*;
use crate::oracle::{oracle_quad_texels, OracleTextureHandle, ORACLE_TEXTURE_SIZE as SIDE};

// The one-entry shader-visible heap maps this logical handle to its only SRV.
pub(super) const HANDLE: OracleTextureHandle = OracleTextureHandle(1);

// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3d12/specifying-root-signatures-in-hlsl
pub(super) const LAYOUT: &str = concat!(
    ", DescriptorTable(SRV(t0), visibility=SHADER_VISIBILITY_PIXEL)",
    ", StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT, addressU=TEXTURE_ADDRESS_CLAMP, ",
    "addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP, visibility=SHADER_VISIBILITY_PIXEL)"
);

// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-to-sample
pub(super) const PIXEL: &str = r"
Texture2D<float4> image : register(t0);
SamplerState nearest : register(s0);
float4 ps(float4 uv : TEXCOORD0) : SV_Target0 { return image.Sample(nearest, uv.xy); }
";

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_gpu_descriptor_handle
#[repr(C)]
struct GpuHandle {
    ptr: u64,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_heap_type
const UPLOAD: u32 = 2;
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_resource_states
const PIXEL_SHADER_RESOURCE: u32 = 0x80;
// Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L2093-L2099
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_resource_states
const GENERIC_READ: u32 =
    0x1 | 0x2 | 0x40 | PIXEL_SHADER_RESOURCE | 0x200 | D3D12_RESOURCE_STATE_COPY_SOURCE;

fn upload(buffer: *mut ComObj) -> Result<(), AlError> {
    let texels = oracle_quad_texels();
    let stride = pitch(SIDE) as usize;
    let row = SIDE as usize * 4;
    if texels.len() != row * SIDE as usize || row > stride {
        return Err(failure("Invalid RGBA8 upload footprint"));
    }
    let empty = D3d12Range { begin: 0, end: 0 };
    let mut mapped = ptr::null_mut();
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12resource-map
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12resource-unmap
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3467-L3476
    // SAFETY: Fresh UPLOAD buffer with SIDE rows of stride bytes. No CPU read,
    // unrelated source storage, no overlapping rows. The list hasn't been submitted.
    unsafe {
        let map: unsafe extern "system" fn(
            *mut ComObj,
            u32,
            *const D3d12Range,
            *mut *mut c_void,
        ) -> Hresult = vtbl_slot(buffer, 8);
        let unmap: unsafe extern "system" fn(*mut ComObj, u32, *const D3d12Range) =
            vtbl_slot(buffer, 9);
        check(map(buffer, 0, &empty, &mut mapped), "Map(UPLOAD)")?;
        if mapped.is_null() {
            unmap(buffer, 0, &empty);
            return Err(failure("Null UPLOAD mapping"));
        }
        for (y, line) in texels.chunks_exact(row).enumerate() {
            ptr::copy_nonoverlapping(line.as_ptr(), mapped.cast::<u8>().add(y * stride), row);
        }
        unmap(buffer, 0, ptr::null());
    }
    Ok(())
}

pub(super) fn bind(
    objects: &mut Objects,
    device: *mut ComObj,
    list: *mut ComObj,
) -> Result<(), AlError> {
    let bytes = u64::from(pitch(SIDE)) * u64::from(SIDE);
    let source = objects.resource(device, UPLOAD, &buffer_desc(bytes), GENERIC_READ)?;
    upload(source)?;
    let image = objects.resource(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        &texture_desc(SIDE, 0),
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    copy(list, subresource(image), footprint(source, SIDE));
    transition(
        list,
        image,
        D3D12_RESOURCE_STATE_COPY_DEST,
        PIXEL_SHADER_RESOURCE,
    );

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_descriptor_heap_type
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_descriptor_heap_flags
    let (heap, cpu) = objects.descriptor(device, 0, 1)?;
    let mut gpu = GpuHandle { ptr: 0 };
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-createshaderresourceview
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12descriptorheap-getgpudescriptorhandleforheapstart
    // Spec: https://learn.microsoft.com/en-us/windows/win32/midl/-cstruct-out
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L4049-L4117
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3543-L3550
    // SAFETY: Fully typed single-mip texture permits a default SRV. Win64
    // COM struct returns use caller storage after 'this' and return its address.
    unsafe {
        let srv: unsafe extern "system" fn(
            *mut ComObj,
            *mut ComObj,
            *const c_void,
            D3d12CpuDescriptorHandle,
        ) = vtbl_slot(device, 18);
        let start: unsafe extern "system" fn(*mut ComObj, *mut GpuHandle) -> *mut GpuHandle =
            vtbl_slot(heap, 10);
        srv(device, image, ptr::null(), cpu);
        start(heap, &mut gpu);
    }
    if gpu.ptr == 0 {
        return Err(failure("Null GPU descriptor"));
    }
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-setdescriptorheaps
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-setgraphicsrootdescriptortable
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3573-L3704
    // SAFETY: Root parameter 1 is the one-SRV table. Retain the heap, image
    // and upload buffer unchanged until this command list finishes.
    unsafe {
        let set: unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj) =
            vtbl_slot(list, 28);
        let table: unsafe extern "system" fn(*mut ComObj, u32, GpuHandle) = vtbl_slot(list, 32);
        set(list, 1, &heap);
        table(list, 1, gpu);
    }
    Ok(())
}

#[test]
fn system_compiler_accepts_quad() {
    shader::Shaders::build(LAYOUT, PIXEL).unwrap();
    assert_eq!(pitch(SIDE), 256);
}
