//! Systematic Win64 COM IID/CLSID GUID, vtable bounds, and `#[repr(C)]` struct ABI audit tests
//! (Entry #324). Reference: Windows SDK 10.0.22000.0 headers and DirectX-Headers / DirectStorage.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr;

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d2d1_com;
use al_hle::d3d11_com::{
    self, hle_d3d11_create_device, D3d11BlendDesc, D3d11Box, D3d11BufferDesc,
    D3d11DepthStencilDesc, D3d11DepthStencilViewDesc, D3d11InputElementDesc,
    D3d11MappedSubresource, D3d11RasterizerDesc, D3d11RenderTargetBlendDesc,
    D3d11RenderTargetViewDesc, D3d11SamplerDesc, D3d11ShaderResourceViewDesc, D3d11SubresourceData,
    D3d11Texture2dDesc, D3d11Texture2dDesc1, D3d11UnorderedAccessViewDesc, D3d11Viewport,
};
use al_hle::d3d11on12_d2d::{
    self, hle_d2d1_create_factory, hle_d3d11on12_create_device, D3d11D2dComObject,
};
use al_hle::d3d12_com::{
    self, D3D12ComBridge, D3d12BarrierGroup, D3d12BufferBarrier, D3d12CommandQueueDesc,
    D3d12GlobalBarrier, D3d12GraphicsPipelineStateDesc, D3d12HeapDesc, D3d12HeapProperties,
    D3d12PlacedSubresourceFootprint, D3d12ResourceBarrier, D3d12ResourceDesc, D3d12ResourceDesc1,
    D3d12TextureBarrier, DxgiAdapterDesc, DxgiAdapterDesc1, DxgiAdapterDesc2, DxgiAdapterDesc3,
    DxgiQueryVideoMemoryInfo, DxgiSwapChainDesc, DxgiSwapChainDesc1, GuestComObject, Guid,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, DXGI_FORMAT_R8G8B8A8_UNORM, E_NOTIMPL,
    IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_RESOURCE, S_OK,
};
use al_hle::d3dcompiler_com;
use al_hle::dcomp_com;
use al_hle::dstorage_com;
use al_hle::dwrite_com::{
    self, hle_dwrite_create_factory, DwriteClusterMetrics, DwriteFontMetrics, DwriteFontMetrics1,
    DwriteGlyphMetrics, DwriteHitTestMetrics, DwriteLineMetrics, DwriteTextMetrics,
};
use al_hle::mfplat_com;
use al_hle::runtime::SimulatedRhiDevice;
use al_hle::wic_com;
use al_hle::win64_os_ext::dmanip_com;
use al_hle::xaudio2_com;
use al_rhi::GraphicsDevice;

const fn uuid(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> Guid {
    Guid::new(d1, d2, d3, d4)
}

fn assert_guid(label: &str, actual: Guid, expected: Guid) {
    let actual_bytes: [u8; 16] = unsafe { std::mem::transmute(actual) };
    let expected_bytes: [u8; 16] = unsafe { std::mem::transmute(expected) };
    assert_eq!(
        actual_bytes, expected_bytes,
        "GUID byte mismatch for {label}: actual={actual_bytes:02x?}, expected={expected_bytes:02x?}"
    );
}

#[cfg(target_arch = "x86_64")]
unsafe fn vslot<T: Copy>(obj: *mut c_void, index: usize) -> T {
    let lp_vtbl = *obj.cast::<*const *const c_void>();
    let fn_ptr = *lp_vtbl.add(index);
    assert!(!fn_ptr.is_null(), "vtable slot {index} is null");
    std::mem::transmute_copy(&fn_ptr)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn vslot<T: Copy>(obj: *mut c_void, index: usize) -> T {
    let lp_vtbl = *obj.cast::<*const *const c_void>();
    let fn_ptr = *lp_vtbl.add(index);
    assert!(!fn_ptr.is_null(), "vtable slot {index} is null");
    std::mem::transmute_copy(&fn_ptr)
}

#[cfg(target_arch = "x86_64")]
type AbiQi = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiQi = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiRel = unsafe extern "win64" fn(*mut c_void) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type AbiRel = unsafe extern "system" fn(*mut c_void) -> u32;

#[cfg(target_arch = "x86_64")]
type AbiHr0 = unsafe extern "win64" fn(*mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiHr0 = unsafe extern "system" fn(*mut c_void) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiVoid0 = unsafe extern "win64" fn(*mut c_void);
#[cfg(not(target_arch = "x86_64"))]
type AbiVoid0 = unsafe extern "system" fn(*mut c_void);

#[test]
fn guid_struct_is_little_endian_16_bytes() {
    assert_eq!(size_of::<Guid>(), 16);
    let g = uuid(
        0x1122_3344,
        0x5566,
        0x7788,
        [0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01],
    );
    let expected = [
        0x44, 0x33, 0x22, 0x11, // Data1 LE
        0x66, 0x55, // Data2 LE
        0x88, 0x77, // Data3 LE
        0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01, // Data4 bytes
    ];
    let raw: [u8; 16] = unsafe { std::mem::transmute(g) };
    assert_eq!(raw, expected);
}

#[test]
fn d3d12_and_dxgi_guids_match_windows_sdk() {
    assert_guid(
        "IID_IUNKNOWN",
        d3d12_com::IID_IUNKNOWN,
        uuid(0x0000_0000, 0x0000, 0x0000, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]),
    );
    assert_guid(
        "IID_IDXGI_OBJECT",
        d3d12_com::IID_IDXGI_OBJECT,
        uuid(
            0xaec2_2fb8,
            0x76f3,
            0x4639,
            [0x9b, 0xe0, 0x28, 0xeb, 0x43, 0xa6, 0x7a, 0x2e],
        ),
    );
    assert_guid(
        "IID_IDXGI_FACTORY",
        d3d12_com::IID_IDXGI_FACTORY,
        uuid(
            0x7b71_66ec,
            0x21c7,
            0x44ae,
            [0xb2, 0x1a, 0xc9, 0xae, 0x32, 0x1a, 0xe3, 0x69],
        ),
    );
    assert_guid(
        "IID_IDXGI_FACTORY4",
        d3d12_com::IID_IDXGI_FACTORY4,
        uuid(
            0x1bc6_ea02,
            0xef36,
            0x464f,
            [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a],
        ),
    );
    assert_guid(
        "IID_IDXGI_FACTORY7",
        d3d12_com::IID_IDXGI_FACTORY7,
        uuid(
            0xa496_6eed,
            0x76db,
            0x44da,
            [0x84, 0xc1, 0xee, 0x9a, 0x7a, 0xfb, 0x20, 0xa8],
        ),
    );
    assert_guid(
        "IID_IDXGI_ADAPTER4",
        d3d12_com::IID_IDXGI_ADAPTER4,
        uuid(
            0x3c8d_99d1,
            0x4fbf,
            0x4181,
            [0xa8, 0x2c, 0xaf, 0x66, 0xbf, 0x7b, 0xd2, 0x4e],
        ),
    );
    assert_guid(
        "IID_IDXGI_SWAP_CHAIN4",
        d3d12_com::IID_IDXGI_SWAP_CHAIN4,
        uuid(
            0x3d58_5d5a,
            0xbd4a,
            0x489e,
            [0xb1, 0xf4, 0x3d, 0xbc, 0xb6, 0x45, 0x2f, 0xfb],
        ),
    );
    assert_guid(
        "IID_IDXGI_OUTPUT6",
        d3d12_com::IID_IDXGI_OUTPUT6,
        uuid(
            0x0683_46e8,
            0xaaec,
            0x4b84,
            [0xad, 0xd7, 0x13, 0x7f, 0x51, 0x3f, 0x77, 0xa1],
        ),
    );
    assert_guid(
        "IID_ID3D12_DEVICE",
        d3d12_com::IID_ID3D12_DEVICE,
        uuid(
            0x1898_19f1,
            0x1db6,
            0x4b57,
            [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
        ),
    );
    assert_guid(
        "IID_ID3D12_DEVICE10",
        d3d12_com::IID_ID3D12_DEVICE10,
        uuid(
            0x517f_8718,
            0xaa66,
            0x49f9,
            [0xb0, 0x2b, 0xa7, 0xab, 0x89, 0xc0, 0x60, 0x31],
        ),
    );
    assert_guid(
        "IID_ID3D12_GRAPHICS_COMMAND_LIST",
        d3d12_com::IID_ID3D12_GRAPHICS_COMMAND_LIST,
        uuid(
            0x5b16_0d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        ),
    );
    assert_guid(
        "IID_ID3D12_GRAPHICS_COMMAND_LIST7",
        d3d12_com::IID_ID3D12_GRAPHICS_COMMAND_LIST7,
        uuid(
            0xdd17_1223,
            0x8b61,
            0x4769,
            [0x90, 0xe3, 0x16, 0x0c, 0xcd, 0xe4, 0xe2, 0xc1],
        ),
    );
    assert_guid(
        "IID_ID3D12_GRAPHICS_COMMAND_LIST10",
        d3d12_com::IID_ID3D12_GRAPHICS_COMMAND_LIST10,
        uuid(
            0x7013_c015,
            0xd161,
            0x4b63,
            [0xa0, 0x8c, 0x23, 0x85, 0x52, 0xdd, 0x8a, 0xcc],
        ),
    );
    assert_guid(
        "IID_ID3D12_GRAPHICS_COMMAND_LIST11",
        d3d12_com::IID_ID3D12_GRAPHICS_COMMAND_LIST11,
        uuid(
            0x823a_ee5b,
            0xc932,
            0x4b15,
            [0xb4, 0xc4, 0x4a, 0x28, 0xe7, 0xc3, 0x4d, 0xea],
        ),
    );
    assert_guid(
        "IID_ID3D12_GRAPHICS_COMMAND_LIST12",
        d3d12_com::IID_ID3D12_GRAPHICS_COMMAND_LIST12,
        uuid(
            0x9524_ea5e,
            0xc1b0,
            0x4fe5,
            [0xa2, 0x03, 0xa7, 0x5a, 0xbc, 0x5d, 0x8e, 0x3a],
        ),
    );
    assert_guid(
        "IID_ID3D12_COMMAND_QUEUE",
        d3d12_com::IID_ID3D12_COMMAND_QUEUE,
        uuid(
            0x0ec8_70a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        ),
    );
    assert_guid(
        "IID_ID3D12_RESOURCE",
        d3d12_com::IID_ID3D12_RESOURCE,
        uuid(
            0x6964_42be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        ),
    );
    assert_guid(
        "IID_ID3D12_DESCRIPTOR_HEAP",
        d3d12_com::IID_ID3D12_DESCRIPTOR_HEAP,
        uuid(
            0x8efb_471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        ),
    );
    assert_guid(
        "IID_ID3D12_FENCE",
        d3d12_com::IID_ID3D12_FENCE,
        uuid(
            0x0a75_3dcf,
            0xc4d8,
            0x4b91,
            [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
        ),
    );
    assert_guid(
        "IID_ID3D12_PIPELINE_STATE",
        d3d12_com::IID_ID3D12_PIPELINE_STATE,
        uuid(
            0x765a_30f3,
            0xf624,
            0x4c6f,
            [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
        ),
    );
    assert_guid(
        "IID_ID3D12_ROOT_SIGNATURE",
        d3d12_com::IID_ID3D12_ROOT_SIGNATURE,
        uuid(
            0xc54a_6b66,
            0x72df,
            0x4ee8,
            [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
        ),
    );
}

#[test]
fn d3d11_dwrite_wic_dcomp_dmanip_d2d1_xaudio2_dstorage_mf_guids_match_sdk() {
    // Regression lock: d3d11_3.h:268 (was 29297197 instead of 4367e7bb)
    assert_guid(
        "IID_ID3D11_TEXTURE2D1",
        d3d11_com::IID_ID3D11_TEXTURE2D1,
        uuid(
            0x5121_8251,
            0x1e33,
            0x4617,
            [0x9c, 0xcb, 0x4d, 0x3a, 0x43, 0x67, 0xe7, 0xbb],
        ),
    );
    assert_guid(
        "IID_ID3D11_DEVICE",
        d3d11on12_d2d::IID_ID3D11_DEVICE,
        uuid(
            0xdb6f_6ddb,
            0xac77,
            0x4e88,
            [0x82, 0x53, 0x81, 0x9d, 0xf9, 0xbb, 0xf1, 0x40],
        ),
    );
    assert_guid(
        "IID_ID3D11_DEVICE5",
        d3d11_com::IID_ID3D11_DEVICE5,
        uuid(
            0x8ffd_e202,
            0xa0e7,
            0x45df,
            [0x9e, 0x01, 0xe8, 0x37, 0x80, 0x1b, 0x5e, 0xa0],
        ),
    );
    assert_guid(
        "IID_ID3D11_DEVICE_CONTEXT",
        d3d11on12_d2d::IID_ID3D11_DEVICE_CONTEXT,
        uuid(
            0xc0bf_a96c,
            0xe089,
            0x44fb,
            [0x8e, 0xaf, 0x26, 0xf8, 0x79, 0x61, 0x90, 0xda],
        ),
    );
    assert_guid(
        "IID_ID3D11_DEVICE_CONTEXT1",
        d3d11_com::IID_ID3D11_DEVICE_CONTEXT1,
        uuid(
            0xbb2c_6faa,
            0xb5fb,
            0x4082,
            [0x8e, 0x6b, 0x38, 0x8b, 0x8c, 0xfa, 0x90, 0xe1],
        ),
    );
    assert_guid(
        "IID_IDXGI_DEVICE4",
        d3d11_com::IID_IDXGI_DEVICE4,
        uuid(
            0x95b4_f95f,
            0xd8da,
            0x4ca4,
            [0x9e, 0xe6, 0x3b, 0x76, 0xd5, 0x96, 0x8a, 0x10],
        ),
    );
    assert_guid(
        "IID_IDXGI_SURFACE",
        d3d11on12_d2d::IID_IDXGI_SURFACE,
        uuid(
            0xcafc_b56c,
            0x6ac3,
            0x4889,
            [0xbf, 0x47, 0x9e, 0x23, 0xbb, 0xd2, 0x60, 0xec],
        ),
    );
    assert_guid(
        "IID_IDXGI_SURFACE2",
        d3d11on12_d2d::IID_IDXGI_SURFACE2,
        uuid(
            0xaba4_96dd,
            0xb617,
            0x4cb8,
            [0xa8, 0x66, 0xbc, 0x44, 0xd7, 0xeb, 0x1f, 0xa2],
        ),
    );

    // Regression lock: dwrite.h:1544 and dwrite_3.h:825
    assert_guid(
        "IID_IDWRITE_FONT_FAMILY",
        dwrite_com::IID_IDWRITE_FONT_FAMILY,
        uuid(
            0xda20_d8ef,
            0x812a,
            0x4c43,
            [0x98, 0x02, 0x62, 0xec, 0x4a, 0xbd, 0x7a, 0xdd],
        ),
    );
    assert_guid(
        "IID_IDWRITE_FONT_FAMILY1",
        dwrite_com::IID_IDWRITE_FONT_FAMILY1,
        uuid(
            0xda20_d8ef,
            0x812a,
            0x4c43,
            [0x98, 0x02, 0x62, 0xec, 0x4a, 0xbd, 0x7a, 0xdf],
        ),
    );

    // Regression lock: wincodec.h:373 and wincodec.h:392
    assert_guid(
        "CLSID_WIC_IMAGING_FACTORY2",
        wic_com::CLSID_WIC_IMAGING_FACTORY2,
        uuid(
            0x317D_06E8,
            0x5F24,
            0x433D,
            [0xBD, 0xF7, 0x79, 0xCE, 0x68, 0xD8, 0xAB, 0xC2],
        ),
    );
    assert_guid(
        "CLSID_WIC_TIFF_DECODER",
        wic_com::CLSID_WIC_TIFF_DECODER,
        uuid(
            0xB54E_85D9,
            0xFE23,
            0x499F,
            [0x8B, 0x88, 0x6A, 0xCE, 0xA7, 0x13, 0x75, 0x2B],
        ),
    );
    assert_guid(
        "CLSID_WIC_WEBP_DECODER",
        wic_com::CLSID_WIC_WEBP_DECODER,
        uuid(
            0x7693_E886,
            0x51C9,
            0x4070,
            [0x84, 0x19, 0x9F, 0x70, 0x73, 0x8E, 0xC8, 0xFA],
        ),
    );

    // DComp, DManip, D2D1, XAudio2, DirectStorage, MFPlat, D3DCompiler
    assert_guid(
        "IID_IDCOMPOSITION_DEVICE",
        dcomp_com::IID_IDCOMPOSITION_DEVICE,
        uuid(
            0xC37E_A93A,
            0xE7AA,
            0x450D,
            [0xB1, 0x6F, 0x97, 0x46, 0xCB, 0x04, 0x07, 0xF3],
        ),
    );
    assert_guid(
        "IID_IDCOMPOSITION_DESKTOP_DEVICE",
        dcomp_com::IID_IDCOMPOSITION_DESKTOP_DEVICE,
        uuid(
            0x5F46_33FE,
            0x1E08,
            0x4CB8,
            [0x8C, 0x75, 0xCE, 0x24, 0x33, 0x3F, 0x56, 0x02],
        ),
    );
    assert_guid(
        "CLSID_DIRECT_MANIPULATION_MANAGER",
        dmanip_com::CLSID_DIRECT_MANIPULATION_MANAGER,
        uuid(
            0x54E2_11B6,
            0x3650,
            0x4F75,
            [0x83, 0x34, 0xFA, 0x35, 0x95, 0x98, 0xE1, 0xC5],
        ),
    );
    assert_guid(
        "IID_ID2D1_FACTORY",
        d2d1_com::IID_ID2D1_FACTORY,
        uuid(
            0x0615_2247,
            0x6f50,
            0x465a,
            [0x92, 0x45, 0x11, 0x8b, 0xfd, 0x3b, 0x60, 0x07],
        ),
    );
    assert_guid(
        "IID_IXAUDIO2",
        xaudio2_com::IID_IXAUDIO2,
        uuid(
            0x2b02_e3cf,
            0x2e0b,
            0x4ec3,
            [0xbe, 0x45, 0x1b, 0x2a, 0x3f, 0xe7, 0x21, 0x0d],
        ),
    );
    assert_guid(
        "IID_IXAUDIO2_8",
        xaudio2_com::IID_IXAUDIO2_8,
        uuid(
            0x60d8_dac8,
            0x5aa1,
            0x4e8e,
            [0xb5, 0x97, 0x2f, 0x5e, 0x28, 0x83, 0xd4, 0x84],
        ),
    );
    assert_guid(
        "IID_IDSTORAGE_FACTORY",
        dstorage_com::IID_IDSTORAGE_FACTORY,
        uuid(
            0x6924_ea0c,
            0xc3cd,
            0x4826,
            [0xb1, 0x0a, 0xf6, 0x4f, 0x4e, 0xd9, 0x27, 0xc1],
        ),
    );
    assert_guid(
        "IID_IDSTORAGE_QUEUE1",
        dstorage_com::IID_IDSTORAGE_QUEUE1,
        uuid(
            0xdd2f_482c,
            0x5eff,
            0x41e8,
            [0x9c, 0x9e, 0xd2, 0x37, 0x4b, 0x27, 0x81, 0x28],
        ),
    );
    assert_guid(
        "IID_IDSTORAGE_FILE",
        dstorage_com::IID_IDSTORAGE_FILE,
        uuid(
            0x5de9_5e7b,
            0x955a,
            0x4868,
            [0xa7, 0x3c, 0x24, 0x3b, 0x29, 0xf4, 0xb8, 0xda],
        ),
    );
    assert_guid(
        "IID_IDSTORAGE_STATUS_ARRAY",
        dstorage_com::IID_IDSTORAGE_STATUS_ARRAY,
        uuid(
            0x8239_7587,
            0x7cd5,
            0x453b,
            [0xa0, 0x2e, 0x31, 0x37, 0x9b, 0xd6, 0x46, 0x56],
        ),
    );
    assert_guid(
        "IID_IMF_ATTRIBUTES",
        mfplat_com::IID_IMF_ATTRIBUTES,
        uuid(
            0x2cd2_d921,
            0xc447,
            0x44a7,
            [0xa1, 0x3c, 0x4a, 0xda, 0xbf, 0xc2, 0x47, 0xe3],
        ),
    );
    assert_guid(
        "IID_IMF_SOURCE_READER",
        mfplat_com::IID_IMF_SOURCE_READER,
        uuid(
            0x70ae_66f2,
            0xc809,
            0x4e4f,
            [0x89, 0x15, 0xbd, 0xcb, 0x40, 0x6b, 0x79, 0x93],
        ),
    );
    assert_guid(
        "IID_ID3D12_SHADER_REFLECTION",
        d3dcompiler_com::IID_ID3D12_SHADER_REFLECTION,
        uuid(
            0x5a58_797d,
            0xa72c,
            0x478d,
            [0x8b, 0xa2, 0xef, 0xc6, 0xb0, 0xef, 0xe8, 0x8e],
        ),
    );
    assert_guid(
        "IID_ID3D11_SHADER_REFLECTION",
        d3dcompiler_com::IID_ID3D11_SHADER_REFLECTION,
        uuid(
            0x8d53_6ca1,
            0x0cca,
            0x4956,
            [0xa8, 0x37, 0x78, 0x69, 0x63, 0x75, 0x55, 0x84],
        ),
    );
}

#[test]
fn critical_win64_struct_sizes_and_offsets_match_sdk() {
    // D3D12 & DXGI
    assert_eq!(size_of::<D3d12ResourceDesc>(), 56);
    assert_eq!(offset_of!(D3d12ResourceDesc, alignment), 8);
    assert_eq!(offset_of!(D3d12ResourceDesc, width), 16);
    assert_eq!(offset_of!(D3d12ResourceDesc, height), 24);
    assert_eq!(offset_of!(D3d12ResourceDesc, depth_or_array_size), 28);
    assert_eq!(offset_of!(D3d12ResourceDesc, mip_levels), 30);
    assert_eq!(offset_of!(D3d12ResourceDesc, format), 32);
    assert_eq!(offset_of!(D3d12ResourceDesc, sample_desc), 36);
    assert_eq!(offset_of!(D3d12ResourceDesc, layout), 44);
    assert_eq!(offset_of!(D3d12ResourceDesc, flags), 48);
    assert_eq!(size_of::<D3d12ResourceDesc1>(), 64);

    assert_eq!(size_of::<D3d12GraphicsPipelineStateDesc>(), 656);
    assert_eq!(offset_of!(D3d12GraphicsPipelineStateDesc, vs), 8);
    assert_eq!(
        offset_of!(D3d12GraphicsPipelineStateDesc, blend_state_bytes),
        120
    );
    assert_eq!(offset_of!(D3d12GraphicsPipelineStateDesc, sample_mask), 448);
    assert_eq!(
        offset_of!(D3d12GraphicsPipelineStateDesc, rasterizer_state_bytes),
        452
    );
    assert_eq!(
        offset_of!(D3d12GraphicsPipelineStateDesc, depth_stencil_state_bytes),
        496
    );
    assert_eq!(
        offset_of!(D3d12GraphicsPipelineStateDesc, input_layout),
        552
    );
    assert_eq!(offset_of!(D3d12GraphicsPipelineStateDesc, rtv_formats), 580);
    assert_eq!(offset_of!(D3d12GraphicsPipelineStateDesc, dsv_format), 612);
    assert_eq!(offset_of!(D3d12GraphicsPipelineStateDesc, sample_desc), 616);
    assert_eq!(offset_of!(D3d12GraphicsPipelineStateDesc, node_mask), 624);
    assert_eq!(offset_of!(D3d12GraphicsPipelineStateDesc, cached_pso), 632);
    assert_eq!(offset_of!(D3d12GraphicsPipelineStateDesc, flags), 648);

    assert_eq!(size_of::<D3d12HeapDesc>(), 48);
    assert_eq!(size_of::<D3d12ResourceBarrier>(), 32);
    assert_eq!(size_of::<D3d12GlobalBarrier>(), 16);
    assert_eq!(size_of::<D3d12TextureBarrier>(), 64);
    assert_eq!(size_of::<D3d12BufferBarrier>(), 40);
    assert_eq!(size_of::<D3d12BarrierGroup>(), 16);
    assert_eq!(size_of::<D3d12PlacedSubresourceFootprint>(), 32);

    assert_eq!(size_of::<DxgiSwapChainDesc>(), 72);
    assert_eq!(size_of::<DxgiSwapChainDesc1>(), 48);
    assert_eq!(size_of::<DxgiAdapterDesc>(), 304);
    assert_eq!(size_of::<DxgiAdapterDesc1>(), 312);
    assert_eq!(size_of::<DxgiAdapterDesc2>(), 320);
    assert_eq!(size_of::<DxgiAdapterDesc3>(), 320);
    assert_eq!(offset_of!(DxgiAdapterDesc3, dedicated_video_memory), 272);
    assert_eq!(offset_of!(DxgiAdapterDesc3, adapter_luid), 296);
    assert_eq!(offset_of!(DxgiAdapterDesc3, flags), 304);
    assert_eq!(
        offset_of!(DxgiAdapterDesc3, graphics_preemption_granularity),
        308
    );
    assert_eq!(
        offset_of!(DxgiAdapterDesc3, compute_preemption_granularity),
        312
    );
    assert_eq!(size_of::<DxgiQueryVideoMemoryInfo>(), 32);

    // D3D11
    assert_eq!(size_of::<D3d11BufferDesc>(), 24);
    assert_eq!(size_of::<D3d11Texture2dDesc>(), 44);
    assert_eq!(size_of::<D3d11Texture2dDesc1>(), 48);
    assert_eq!(offset_of!(D3d11Texture2dDesc1, texture_layout), 44);
    assert_eq!(size_of::<D3d11RenderTargetBlendDesc>(), 32);
    assert_eq!(size_of::<D3d11BlendDesc>(), 264);
    assert_eq!(offset_of!(D3d11BlendDesc, render_target), 8);
    assert_eq!(size_of::<D3d11RasterizerDesc>(), 40);
    assert_eq!(size_of::<D3d11DepthStencilDesc>(), 52);
    assert_eq!(offset_of!(D3d11DepthStencilDesc, front_face), 20);
    assert_eq!(offset_of!(D3d11DepthStencilDesc, back_face), 36);
    assert_eq!(size_of::<D3d11SamplerDesc>(), 52);
    assert_eq!(size_of::<D3d11InputElementDesc>(), 32);
    assert_eq!(size_of::<D3d11RenderTargetViewDesc>(), 20);
    assert_eq!(size_of::<D3d11ShaderResourceViewDesc>(), 24);
    assert_eq!(size_of::<D3d11DepthStencilViewDesc>(), 24);
    assert_eq!(size_of::<D3d11UnorderedAccessViewDesc>(), 20);
    assert_eq!(size_of::<D3d11MappedSubresource>(), 16);
    assert_eq!(size_of::<D3d11SubresourceData>(), 16);
    assert_eq!(size_of::<D3d11Viewport>(), 24);
    assert_eq!(size_of::<D3d11Box>(), 24);

    // DWrite
    assert_eq!(size_of::<DwriteFontMetrics>(), 20);
    assert_eq!(size_of::<DwriteFontMetrics1>(), 48);
    assert_eq!(offset_of!(DwriteFontMetrics1, has_typographic_metrics), 44);
    assert_eq!(size_of::<DwriteGlyphMetrics>(), 28);
    assert_eq!(size_of::<DwriteTextMetrics>(), 36);
    assert_eq!(size_of::<DwriteLineMetrics>(), 24);
    assert_eq!(size_of::<DwriteHitTestMetrics>(), 36);
    assert_eq!(size_of::<DwriteClusterMetrics>(), 8);
}

#[test]
fn d3d11_advertised_vtable_bounds_and_tex2d1_desc_are_safe() {
    let mut dev11: *mut c_void = ptr::null_mut();
    let mut ctx11: *mut c_void = ptr::null_mut();
    let mut fl = 0u32;
    let hr = unsafe {
        hle_d3d11_create_device(
            ptr::null_mut(),
            1, // D3D_DRIVER_TYPE_HARDWARE
            ptr::null_mut(),
            0,
            ptr::null(),
            0,
            7, // D3D11_SDK_VERSION
            &mut dev11,
            &mut fl,
            &mut ctx11,
        )
    };
    const DXGI_ERROR_UNSUPPORTED: i32 = 0x887A_0004u32 as i32;
    if hr == DXGI_ERROR_UNSUPPORTED {
        eprintln!(
            "skipping d3d11_advertised_vtable_bounds_and_tex2d1_desc_are_safe: no live Vulkan/D3D11 adapter (DXGI_ERROR_UNSUPPORTED)"
        );
        return;
    }
    assert_eq!(hr, S_OK);
    assert!(!dev11.is_null() && !ctx11.is_null());

    unsafe {
        let qi: AbiQi = vslot(dev11, 0);
        let rel: AbiRel = vslot(dev11, 2);

        // ID3D11Device5 highest slot is 68 (CreateFence).
        let mut dev5: *mut c_void = ptr::null_mut();
        assert_eq!(qi(dev11, &d3d11_com::IID_ID3D11_DEVICE5, &mut dev5), S_OK);
        let unreg: AbiVoid0 = vslot(dev5, 66); // ID3D11Device4::UnregisterDeviceRemoved
        unreg(dev5);
        let create_fence: AbiHr0 = vslot(dev5, 68); // ID3D11Device5::CreateFence
        assert_eq!(create_fence(dev5), E_NOTIMPL);
        rel(dev5);

        // IDXGIDevice4 highest slot is 19 (ReclaimResources1).
        let mut dxgi4: *mut c_void = ptr::null_mut();
        assert_eq!(qi(dev11, &d3d11_com::IID_IDXGI_DEVICE4, &mut dxgi4), S_OK);
        let reclaim1: AbiHr0 = vslot(dxgi4, 19);
        assert_eq!(reclaim1(dxgi4), E_NOTIMPL);
        rel(dxgi4);

        // Create Texture2D -> QI ID3D11Texture2D1 -> GetDesc1 zeroes texture_layout.
        #[cfg(target_arch = "x86_64")]
        type AbiCreateTex2d = unsafe extern "win64" fn(
            *mut c_void,
            *const D3d11Texture2dDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateTex2d = unsafe extern "system" fn(
            *mut c_void,
            *const D3d11Texture2dDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetDesc1 = unsafe extern "win64" fn(*mut c_void, *mut D3d11Texture2dDesc1);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetDesc1 = unsafe extern "system" fn(*mut c_void, *mut D3d11Texture2dDesc1);

        let desc = D3d11Texture2dDesc {
            width: 32,
            height: 16,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: d3d12_com::DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: 0,
            bind_flags: 0x08, // SRV
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let create_tex: AbiCreateTex2d = vslot(dev11, 5);
        let mut tex: *mut c_void = ptr::null_mut();
        assert_eq!(create_tex(dev11, &desc, ptr::null(), &mut tex), S_OK);

        let tex_qi: AbiQi = vslot(tex, 0);
        let mut tex1: *mut c_void = ptr::null_mut();
        assert_eq!(
            tex_qi(tex, &d3d11_com::IID_ID3D11_TEXTURE2D1, &mut tex1),
            S_OK
        );
        let get_desc1: AbiGetDesc1 = vslot(tex1, 11);
        let mut out1: D3d11Texture2dDesc1 = std::mem::transmute([0xAAu8; 48]);
        get_desc1(tex1, &mut out1);
        assert_eq!(out1.width, 32);
        assert_eq!(out1.height, 16);
        assert_eq!(out1.texture_layout, 0);

        // IDXGISurface2 highest slot is 13 (GetResource).
        let mut surf2: *mut c_void = ptr::null_mut();
        assert_eq!(
            tex_qi(tex, &d3d11on12_d2d::IID_IDXGI_SURFACE2, &mut surf2),
            S_OK
        );
        let get_res: AbiHr0 = vslot(surf2, 13);
        assert_eq!(get_res(surf2), E_NOTIMPL);

        rel(surf2);
        rel(tex1);
        rel(tex);
        rel(ctx11);
        rel(dev11);
    }
}

#[test]
fn d3d11on12_d2d_advertised_vtable_bounds_are_safe() {
    let sim = SimulatedRhiDevice::vulkan_baseline("Entry324Audit", 4 * 1024 * 1024 * 1024);
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        FlightRecorder::new(ProvenanceMetadata::new(
            "hle-entry324-audit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )),
    )
    .expect("bridge");

    unsafe {
        let dev12 = bridge.create_d3d12_device();
        #[cfg(target_arch = "x86_64")]
        type AbiCreateQ = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateQ = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateRes = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateRes = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;

        let create_q: AbiCreateQ = vslot(dev12.cast(), 8);
        let mut q12 = ptr::null_mut();
        let qd = D3d12CommandQueueDesc::default();
        assert_eq!(
            create_q(dev12, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q12),
            S_OK
        );

        let create_res: AbiCreateRes = vslot(dev12.cast(), 27);
        let hp = D3d12HeapProperties {
            kind: 1,
            ..Default::default()
        };
        let rd = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            flags: 1,
            ..Default::default()
        };
        let mut rt12 = ptr::null_mut();
        assert_eq!(
            create_res(
                dev12,
                &hp,
                0,
                &rd,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut rt12
            ),
            S_OK
        );

        let q_arr = [q12];
        let mut dev11: *mut D3d11D2dComObject = ptr::null_mut();
        let mut ctx11: *mut D3d11D2dComObject = ptr::null_mut();
        let mut fl = 0u32;
        assert_eq!(
            hle_d3d11on12_create_device(
                dev12,
                0,
                ptr::null(),
                0,
                q_arr.as_ptr(),
                1,
                0,
                &mut dev11,
                &mut ctx11,
                &mut fl,
            ),
            S_OK
        );

        let qi: AbiQi = vslot(dev11.cast(), 0);
        let rel: AbiRel = vslot(dev11.cast(), 2);

        // IDXGIDevice3 highest slot is 17 (Trim).
        let mut dxgi3: *mut c_void = ptr::null_mut();
        assert_eq!(
            qi(dev11.cast(), &d3d11on12_d2d::IID_IDXGI_DEVICE3, &mut dxgi3),
            S_OK
        );
        let trim: AbiVoid0 = vslot(dxgi3, 17);
        trim(dxgi3);

        // ID3D11On12Device wrapped IDXGISurface2 highest slot is 13 (GetResource).
        let mut on12: *mut c_void = ptr::null_mut();
        assert_eq!(
            qi(
                dev11.cast(),
                &d3d11on12_d2d::IID_ID3D11_ON_12_DEVICE,
                &mut on12
            ),
            S_OK
        );
        #[cfg(target_arch = "x86_64")]
        type AbiWrap = unsafe extern "win64" fn(
            *mut c_void,
            *mut GuestComObject,
            *const [u32; 2],
            u32,
            u32,
            *const Guid,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiWrap = unsafe extern "system" fn(
            *mut c_void,
            *mut GuestComObject,
            *const [u32; 2],
            u32,
            u32,
            *const Guid,
            *mut *mut c_void,
        ) -> i32;
        let wrap: AbiWrap = vslot(on12, 3);
        let flags11 = [0x20u32, 0];
        let mut surf2: *mut c_void = ptr::null_mut();
        assert_eq!(
            wrap(
                on12,
                rt12,
                &flags11,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                &d3d11on12_d2d::IID_IDXGI_SURFACE2,
                &mut surf2,
            ),
            S_OK
        );
        let surf_get_res: AbiHr0 = vslot(surf2, 13);
        assert_eq!(surf_get_res(surf2), E_NOTIMPL);

        // D2D1Factory3 -> Device2 (15 slots) -> DeviceContext2 (106 slots) -> Bitmap1 (16 slots).
        let mut d2d_fac: *mut D3d11D2dComObject = ptr::null_mut();
        assert_eq!(
            hle_d2d1_create_factory(
                0,
                &d3d11on12_d2d::IID_ID2D1_FACTORY3,
                ptr::null(),
                &mut d2d_fac
            ),
            S_OK
        );
        #[cfg(target_arch = "x86_64")]
        type AbiCreateD2dDev =
            unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateD2dDev =
            unsafe extern "system" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateD2dDc = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateD2dDc = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateBmp = unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateBmp = unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> i32;

        let create_d2d_dev: AbiCreateD2dDev = vslot(d2d_fac.cast(), 28);
        let mut d2d_dev: *mut c_void = ptr::null_mut();
        assert_eq!(create_d2d_dev(d2d_fac.cast(), dxgi3, &mut d2d_dev), S_OK);
        let flush_dcs: AbiVoid0 = vslot(d2d_dev, 13); // ID2D1Device2::FlushDeviceContexts
        flush_dcs(d2d_dev);

        let create_dc: AbiCreateD2dDc = vslot(d2d_dev, 12);
        let mut d2d_dc: *mut c_void = ptr::null_mut();
        assert_eq!(create_dc(d2d_dev, 0, &mut d2d_dc), S_OK);
        let draw_ink: AbiVoid0 = vslot(d2d_dc, 102); // ID2D1DeviceContext2::DrawInk
        draw_ink(d2d_dc);
        let create_xform_img: AbiHr0 = vslot(d2d_dc, 105); // CreateTransformedImageSource
        assert_eq!(create_xform_img(d2d_dc), E_NOTIMPL);

        let create_bmp: AbiCreateBmp = vslot(d2d_dc, 62);
        let mut bmp: *mut c_void = ptr::null_mut();
        assert_eq!(create_bmp(d2d_dc, surf2, ptr::null(), &mut bmp), S_OK);
        let bmp_map: AbiHr0 = vslot(bmp, 14); // ID2D1Bitmap1::Map
        assert_eq!(bmp_map(bmp), E_NOTIMPL);
        let bmp_unmap: AbiHr0 = vslot(bmp, 15); // ID2D1Bitmap1::Unmap
        assert_eq!(bmp_unmap(bmp), S_OK);

        for o in [
            bmp,
            d2d_dc,
            d2d_dev,
            d2d_fac.cast(),
            surf2,
            on12,
            dxgi3,
            ctx11.cast(),
            dev11.cast(),
        ] {
            rel(o);
        }
        let rel12: AbiRel = vslot(dev12.cast(), 2);
        for o in [rt12.cast(), q12.cast(), dev12.cast()] {
            rel12(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn dwrite_font_family_and_family1_qi_both_succeed() {
    let mut fac: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe { hle_dwrite_create_factory(0, &dwrite_com::IID_IDWRITE_FACTORY, &mut fac) },
        S_OK
    );
    unsafe {
        #[cfg(target_arch = "x86_64")]
        type AbiGetSysColl = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void, i32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetSysColl = unsafe extern "system" fn(*mut c_void, *mut *mut c_void, i32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetFamily = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetFamily = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;

        let get_coll: AbiGetSysColl = vslot(fac, 3);
        let mut coll: *mut c_void = ptr::null_mut();
        assert_eq!(get_coll(fac, &mut coll, 0), S_OK);
        let get_family: AbiGetFamily = vslot(coll, 4);
        let mut fam: *mut c_void = ptr::null_mut();
        assert_eq!(get_family(coll, 0, &mut fam), S_OK);

        let fam_qi: AbiQi = vslot(fam, 0);
        let rel: AbiRel = vslot(fac, 2);
        let mut f0: *mut c_void = ptr::null_mut();
        let mut f1: *mut c_void = ptr::null_mut();
        assert_eq!(
            fam_qi(fam, &dwrite_com::IID_IDWRITE_FONT_FAMILY, &mut f0),
            S_OK
        );
        assert_eq!(
            fam_qi(fam, &dwrite_com::IID_IDWRITE_FONT_FAMILY1, &mut f1),
            S_OK
        );
        rel(f1);
        rel(f0);
        rel(fam);
        rel(coll);
        rel(fac);
    }
}
